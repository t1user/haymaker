from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import Mock

import ib_insync as ibi
import pytest

from runtime_helpers import (
    FixtureRegistry,
    read_positions,
    replace_signal_state,
    signal_execution_state,
)
from haymaker.components import FutureRollExecutor
from haymaker.enums import ExecutionMode
from haymaker.book import (
    Book,
    FillRecord,
    FutureRollStage,
    OrderInfo,
    RollParticipant,
    RollState,
    ContractTarget,
)


def contract(con_id: int = 1) -> ibi.Future:
    return ibi.Future(
        conId=con_id,
        symbol="ES",
        exchange="CME",
        localSymbol=f"ES-{con_id}",
    )


@pytest.mark.parametrize("signal_key", [None, "alpha"])
def test_position_queries_read_owners_without_history(book, monkeypatch, signal_key):
    """Both modes read current holdings even when history is unavailable."""
    for con_id, quantity in ((1, 2), (2, 3)):
        trade_ = trade(order_id=con_id, con_id=con_id, quantity=quantity)
        book.save_order(
            order_info(
                trade_, signal_key=(f"{signal_key}-{con_id}" if signal_key else None)
            )
        )
        book.apply_fill(
            trade_, fill(trade_, exec_id=f"fill-{con_id}", quantity=quantity)
        )
    book._update_signal_state(
        signal_execution_state(
            signal_key="offset",
            execution_model_name="model",
            contract=contract(1),
            filled_quantity=-1,
        )
    )
    monkeypatch.setattr(
        book.orders, "query", Mock(side_effect=AssertionError("query read orders"))
    )
    assert book.positions.filled_quantity(contract(1)) == 1
    assert book.positions.filled_quantity(contract(2)) == 3
    assert book.positions.filled_quantity(contract(3)) == 0
    result = book.positions.by_contract()
    result.clear()
    assert book.positions.by_contract() == {contract(1): 1, contract(2): 3}


def trade(
    *,
    order_id: int = 1,
    perm_id: int | None = None,
    side: str = "BUY",
    quantity: float = 2,
    con_id: int = 1,
) -> ibi.Trade:
    return ibi.Trade(
        contract=contract(con_id),
        order=ibi.Order(
            orderId=order_id,
            permId=100 + order_id if perm_id is None else perm_id,
            action=side,
            totalQuantity=quantity,
        ),
        orderStatus=ibi.OrderStatus(
            orderId=order_id,
            status=ibi.OrderStatus.Submitted,
            remaining=quantity,
        ),
    )


def fill(
    trade_: ibi.Trade,
    *,
    exec_id: str = "exec-1",
    quantity: float = 1,
) -> ibi.Fill:
    return ibi.Fill(
        contract=trade_.contract,
        execution=ibi.Execution(
            execId=exec_id,
            orderId=trade_.order.orderId,
            permId=trade_.order.permId,
            side="BOT" if trade_.order.action == "BUY" else "SLD",
            shares=quantity,
            price=5000,
            time=datetime.now(timezone.utc),
        ),
        commissionReport=ibi.CommissionReport(
            execId=exec_id,
            commission=1,
            realizedPNL=2,
        ),
        time=datetime.now(timezone.utc),
    )


def order_info(trade_: ibi.Trade, **kwargs) -> OrderInfo:
    return OrderInfo(
        trade=trade_,
        role=kwargs.pop("role", "OPEN"),
        submitted_at=datetime.now(timezone.utc),
        execution_model_name=kwargs.pop("execution_model_name", "brackets"),
        signal_key=kwargs.pop("signal_key", "alpha"),
        position_id=kwargs.pop("position_id", "position-1"),
        params=kwargs.pop("params", {"atr": 10}),
        **kwargs,
    )


@pytest.mark.parametrize("side, quantity", [("BUY", 1), ("SELL", -1)])
def test_order_info_persists_complete_trade_identifiers_and_fill(side, quantity):
    trade_ = trade(quantity=abs(quantity))
    trade_.order.action = side
    record = FillRecord.from_fill(trade_, fill(trade_))
    info = order_info(trade_, fills=(record,))

    encoded = info.encode()

    assert "applied_fill_keys" not in encoded
    assert encoded["orderId"] == 1
    assert encoded["clientId"] == 0
    assert encoded["permId"] == 101
    assert encoded["fills"][0]["deduplication_key"] == "exec-1"
    assert encoded["trade"]["Trade"]["order"]["Order"]["permId"] == 101
    assert OrderInfo.decode(encoded).signed_total_quantity == quantity
    del encoded["signed_total_quantity"]
    assert OrderInfo.decode(encoded).signed_total_quantity == quantity


def test_restored_profit_rejection_requires_clear_execution_evidence():
    """Only a confirmed, empty rejection can leave the operational exits."""
    profit = trade(side="SELL")
    profit.orderStatus.status = ibi.OrderStatus.Cancelled
    info = order_info(
        profit,
        role="TAKE_PROFIT",
        params={"restored_bracket": True},
        rejection_code=201,
        review_reason="Retain for review",
    )
    assert not info.unsettled
    assert replace(info, rejection_code=None).unsettled
    assert replace(info, role="STOP_LOSS").unsettled
    assert replace(info, discrepancy={"orderId": info.orderId}).unsettled
    assert replace(info, required_quantity=1).unsettled

    item = fill(profit)
    record = FillRecord.from_fill(profit, item)
    assert replace(info, pending_commissions={item.execution.execId: record}).unsettled
    assert replace(info, fills=(record,)).unsettled
    profit.fills.append(item)
    assert info.unsettled


@pytest.mark.parametrize("problem", ["duplicate", "mismatched", "missing"])
def test_decode_rejects_unproven_execution_identity(problem):
    entry = trade()
    record = FillRecord.from_fill(entry, fill(entry))
    document = order_info(entry, fills=(record,)).encode()
    if problem == "duplicate":
        document["fills"].append(deepcopy(document["fills"][0]))
    elif problem == "mismatched":
        document["fills"][0]["deduplication_key"] = "other"
    else:
        document["legacy_accounted_exec_ids"] = ["other"]
    with pytest.raises(ValueError, match="identity|Unproven"):
        OrderInfo.decode(document)


@pytest.mark.parametrize("problem", ["conflict", "overfill", "nonfinite"])
def test_recovery_validates_the_whole_batch_before_accounting(book, problem):
    entry = trade(quantity=3)
    info = book.save_order(order_info(entry))
    first = fill(entry)
    assert book.apply_fill(entry, first)
    second = fill(entry, exec_id="second")
    bad = fill(entry, exec_id="third")
    if problem == "conflict":
        bad = deepcopy(first)
        bad.execution.price += 1
    elif problem == "overfill":
        bad.execution.shares = 2
    else:
        bad.execution.price = float("nan")
    previous = book.mutation_number
    with pytest.raises(ValueError):
        book.recover_terminal_executions(info, [second, bad])
    assert book.mutation_number == previous
    assert [r.deduplication_key for r in info.fills] == ["exec-1"]
    assert book.positions.filled_quantity(entry.contract) == 1


def test_rebound_callback_and_outgoing_trade_share_one_merge(
    book, order_saver, state_saver
):
    entry = trade(quantity=3)
    info = book.save_order(order_info(entry))
    first = fill(entry)
    assert book.apply_fill(entry, first)
    second = fill(entry, exec_id="second")
    second.commissionReport.execId = ""
    entry.fills.extend([first, second])
    rebound = deepcopy(entry)
    rebound.orderStatus.status = ibi.OrderStatus.Cancelled
    rebound.orderStatus.filled = 2
    conflicting = deepcopy(second)
    conflicting.execution.price += 1
    with pytest.raises(ValueError, match="Conflicting execution"):
        book.apply_fill(rebound, conflicting)
    assert info.trade is entry
    assert len(info.fills) == book.positions.filled_quantity(entry.contract) == 1
    assert book.apply_fill(rebound, second)
    assert info.trade is rebound
    for _ in range(2):
        assert [r.deduplication_key for r in info.fills] == ["exec-1", "second"]
        assert not book.apply_fill(rebound, second)
        assert not book.recover_terminal_executions(info, [first, second, second])
        assert book.positions.filled_quantity(entry.contract) == 2
        book = Book(
            order_saver=order_saver,
            state_saver=state_saver,
            restore=True,
            save_async=False,
        )
        info = book.orders.by_id(1)


def test_order_info_requires_real_order_id_when_saved(book):
    with pytest.raises(ValueError, match="orderId 0"):
        book.save_order(order_info(trade(order_id=0)))


@pytest.mark.parametrize("side", ["BUY", "SELL"])
def test_execution_totals_use_accounted_fills(book, side):
    """Recovery accounts each execution once and leaves the Trade status intact."""
    entry = trade(quantity=3)
    entry.order.action = side
    info = book.save_order(order_info(entry))
    first = fill(entry)
    first.execution.price = 100
    second = fill(entry, exec_id="exec-2", quantity=2)
    second.execution.price = 103
    book.apply_fill(entry, first)
    book.recover_terminal_executions(info, (first, second, second))
    assert info.execution_totals() == (3, 102)
    assert info.remaining_quantity == 0
    assert len(info.fills) == 2
    assert not entry.isDone()
    assert entry.orderStatus.filled == 0


def test_execution_totals_do_not_count_combo_legs_as_extra_bag_fills():
    """Aggregate executions provide the quantity and spread price."""
    entry = trade(quantity=1)
    entry.contract = ibi.Bag(symbol="ES", exchange="CME")
    combo = fill(entry)
    combo.execution.price = 5
    leg = fill(entry, exec_id="leg-exec")
    leg = ibi.Fill(contract(), leg.execution, leg.commissionReport, leg.time)
    info = order_info(
        entry, fills=tuple(FillRecord.from_fill(entry, f) for f in (combo, leg))
    )
    assert info.execution_totals() == (1, 5)
    assert len(info.fills) == 2


@pytest.mark.parametrize("quantity,price", [(0, 100), (3, 100), (1, float("nan"))])
def test_recovery_rejects_invalid_execution_values(book, quantity, price):
    """Incomplete or corrupt evidence must not become valid-looking price data."""
    entry = trade()
    execution = fill(entry, quantity=quantity)
    execution.execution.price = price
    info = book.save_order(order_info(entry))
    with pytest.raises(ValueError):
        book.recover_terminal_executions(info, (execution,))


def test_book_does_not_restore_by_default(order_saver, state_saver, monkeypatch):
    """Bare Book construction should remain storage-free for focused callers."""

    order_read = Mock(wraps=order_saver.read)
    state_read = Mock(wraps=state_saver.read)
    monkeypatch.setattr(order_saver, "read", order_read)
    monkeypatch.setattr(state_saver, "read", state_read)

    Book(
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
    )

    order_read.assert_not_called()
    state_read.assert_not_called()


def test_book_restore_failure_stops_construction(order_saver, state_saver, monkeypatch):
    """A persistence failure should prevent a partially restored Book."""

    monkeypatch.setattr(
        order_saver,
        "read",
        Mock(side_effect=RuntimeError("store failed")),
    )

    with pytest.raises(RuntimeError, match="store failed"):
        Book(
            order_saver=order_saver,
            state_saver=state_saver,
            save_async=False,
            restore=True,
        )


def test_order_lookup_uses_order_id_then_perm_id(book):
    info = book.save_order(order_info(trade()))

    assert book.orders.by_id(1) is info
    assert book.orders.by_perm_id(101) is info


@pytest.mark.parametrize("signal_key", [None, "alpha"])
def test_shared_contract_positions_follow_fills_not_targets(book, signal_key):
    """Partial fills, opposite executions and duplicate callbacks share accounting."""
    opening = trade(quantity=3)
    info = book.save_order(order_info(opening, signal_key=signal_key))
    book.update_target(
        ContractTarget(
            execution_model_name="model",
            contract=book.contract_registry.spec,
            target_quantity=10,
            target_created_at=datetime.now(timezone.utc),
        )
    )
    first = fill(opening, quantity=1)
    assert book.apply_fill(opening, first)
    assert not book.apply_fill(opening, first)
    book.save_order(info)
    assert book.positions.filled_quantity(opening.contract) == 1
    book.apply_fill(opening, fill(opening, exec_id="second", quantity=2))
    closing = trade(order_id=2, side="SELL", quantity=4)
    book.save_order(order_info(closing, signal_key=signal_key, role="CLOSE"))
    book.apply_fill(closing, fill(closing, exec_id="close", quantity=3))
    assert book.positions.filled_quantity(opening.contract) == 0
    assert book.positions.by_contract() == {}
    # Reaching zero still allows a later execution on the same Contract.
    book.apply_fill(closing, fill(closing, exec_id="short", quantity=1))
    assert book.positions.filled_quantity(opening.contract) == -1


@pytest.mark.parametrize("signal_key", [None, "alpha"])
def test_execution_owner_write_interruption_recovers_without_double_fill(
    book, order_saver, state_saver, monkeypatch, signal_key
):
    """Replay finishes an interrupted owner write exactly once."""
    opening = trade()
    book.save_order(order_info(opening, signal_key=signal_key))
    saved = state_saver.save

    def interrupted(document):
        if document.get("state_type") in {"signal_execution", "contract_execution"}:
            raise RuntimeError("interrupted owner write")
        saved(document)

    execution = fill(opening)
    monkeypatch.setattr(state_saver, "save", interrupted)
    with pytest.raises(RuntimeError, match="interrupted owner"):
        book.apply_fill(opening, execution)
    monkeypatch.setattr(state_saver, "save", saved)
    for _ in range(2):
        recovered = Book(
            order_saver=order_saver,
            state_saver=state_saver,
            save_async=False,
            restore=True,
        )
        assert recovered.positions.filled_quantity(opening.contract) == 1
        assert not recovered.apply_fill(opening, execution)
        assert recovered.positions.filled_quantity(opening.contract) == 1
    assert all(row["state_type"] != "contract_position" for row in state_saver.read())


@pytest.mark.parametrize("signal_key", [None, "alpha"])
def test_restart_needs_no_completed_orders(
    book, order_saver, state_saver, signal_key, monkeypatch
):
    opening = trade(quantity=1)
    book.save_order(order_info(opening, signal_key=signal_key))
    book.apply_fill(opening, fill(opening))
    opening.orderStatus.status = "Filled"
    book.rebind_trade(opening)
    assert not book.orders.query()
    monkeypatch.setattr(
        state_saver, "save", Mock(side_effect=AssertionError("unexpected repair"))
    )
    recovered = Book(
        order_saver=order_saver, state_saver=state_saver, restore=True, save_async=False
    )
    assert recovered.positions.by_contract() == {opening.contract: 1}
    (document,) = state_saver.read(
        {"state_type": "signal_execution" if signal_key else "contract_execution"}
    )
    assert "applied_fill_keys" not in document and "filled_quantity" not in document
    assert document["positions"][0]["filled_quantity"] == 1


def test_contract_position_restore_keeps_reconciled_position_quantity(
    book, order_saver, state_saver
):
    """A broker correction must not be undone by replaying old position fills."""
    opening = trade()
    book.save_order(order_info(opening))
    book.apply_fill(opening, fill(opening))
    book._update_signal_state(
        replace_signal_state(
            book.positions._for_signal("alpha"), filled_quantity=0, target_quantity=0
        )
    )
    recovered = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    assert recovered.positions.by_contract() == {}


def test_both_roll_endpoints_share_one_recoverable_write(
    book, order_saver, state_saver, monkeypatch
):
    """Both endpoints change in the same execution owner replacement."""
    opening = trade(quantity=2)
    book.save_order(order_info(opening, signal_key=None))
    book.apply_fill(opening, fill(opening, quantity=2))
    roll = trade(order_id=2, quantity=2)
    roll.contract = FutureRollExecutor.make_combo(contract(1), contract(2))
    book.save_order(
        order_info(
            roll,
            signal_key=None,
            role="ROLL",
            params={"old_contract": contract(1), "new_contract": contract(2)},
        )
    )
    save = state_saver.save

    def interrupt_owner(document):
        if document["state_type"] == "contract_execution":
            assert [
                (p["conId"], p["filled_quantity"]) for p in document["positions"]
            ] == [(2, 2)]
            raise RuntimeError("owner not saved")
        save(document)

    monkeypatch.setattr(state_saver, "save", interrupt_owner)
    with pytest.raises(RuntimeError, match="owner not saved"):
        book.apply_fill(roll, fill(roll, exec_id="roll-fill", quantity=2))
    monkeypatch.setattr(state_saver, "save", save)
    recovered = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    assert recovered.positions.by_contract() == {contract(2): 2}


@pytest.mark.parametrize("signal_key", ["alpha", None])
def test_execution_at_reset_is_accounted_once(
    caplog, book, signal_key, order_saver, state_saver
):
    book.publish_identity(
        mode=ExecutionMode.SIGNAL if signal_key else ExecutionMode.CONTRACT
    )
    opening = trade()
    book.save_order(order_info(opening, signal_key=signal_key))
    late = fill(opening)
    book.clear_state()
    late.execution.time = book._reset_at
    caplog.set_level("INFO")
    book.apply_fill(opening, late)
    assert read_positions(state_saver) == {1: 1}
    restored = Book(
        order_saver=order_saver, state_saver=state_saver, restore=True, save_async=False
    )
    restored.apply_fill(opening, late)
    assert restored.positions.filled_quantity(opening.contract) == 1
    assert caplog.text.count("at or before reset") == 1


def test_rebinding_and_commissions_do_not_reapply_contract_position(
    book, state_saver, monkeypatch
):
    """A sparse broker Trade and later commission retain accounted quantity."""
    opening = trade(order_id=7, perm_id=900)
    book.save_order(order_info(opening, signal_key=None))
    execution = fill(opening)
    book.apply_fill(opening, execution)
    save = Mock(wraps=state_saver.save)
    monkeypatch.setattr(state_saver, "save", save)
    rebound = trade(order_id=0, perm_id=900)
    assert book.rebind_trade(rebound) is None
    assert book.orders.by_id(7).trade is rebound
    assert not book.apply_fill(rebound, execution)
    book.update_commission(rebound, execution, execution.commissionReport)
    book.save_order(book.orders.by_id(7))
    assert book.positions.filled_quantity(opening.contract) == 1
    save.assert_not_called()
    book.apply_fill(rebound, fill(rebound, exec_id="new-id"))
    assert book.positions.filled_quantity(opening.contract) == 2


@pytest.mark.parametrize("signal_key", [None, "alpha"])
async def test_contract_position_saves_follow_evidence_on_critical_queue(
    order_saver, state_saver, monkeypatch, signal_key
):
    """DRAIN persists execution evidence before the updated owner."""
    writes = []
    save_order, save_state = order_saver.save, state_saver.save

    def record_order(document):
        """Capture the serialized evidence, not the subsequently mutable Trade."""
        writes.append(("order", deepcopy(document)))
        save_order(document)

    def record_state(document):
        """Record the ordered owner write."""
        writes.append((document["state_type"], deepcopy(document)))
        save_state(document)

    monkeypatch.setattr(order_saver, "save", record_order)
    monkeypatch.setattr(state_saver, "save", record_state)
    book = Book(
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=True,
        contract_registry=FixtureRegistry(),
    )
    opening = trade()
    book.save_order(order_info(opening, signal_key=signal_key))
    book.apply_fill(opening, fill(opening))
    assert book.positions.filled_quantity(opening.contract) == 1
    await book.close()
    kinds = [kind for kind, document in writes]
    assert kinds == (
        ["order", "contract_execution", "book", "order", "contract_execution"]
        if signal_key is None
        else ["order", "book", "order", "signal_execution"]
    )
    assert writes[-2][1]["fills"][0]["deduplication_key"] == "exec-1"
    assert writes[-1][1]["positions"][0]["filled_quantity"] == 1


def test_roll_legs_preserve_bag_movements(book, order_saver, state_saver):
    """Keep both movements through a restart between leg details."""
    opening = trade(quantity=2)
    book.save_order(order_info(opening, signal_key=None))
    book.apply_fill(opening, fill(opening, quantity=2))
    roll = trade(order_id=2, quantity=1)
    roll.contract = FutureRollExecutor.make_combo(contract(1), contract(2))
    book.save_order(
        order_info(
            roll,
            signal_key=None,
            role="ROLL",
            params={"old_contract": contract(1), "new_contract": contract(2)},
        )
    )
    book.apply_fill(roll, fill(roll, exec_id="bag"))
    assert book.positions.by_contract() == {contract(1): 1, contract(2): 1}
    old_leg = fill(roll, exec_id="old-leg")
    old_leg = old_leg._replace(
        contract=contract(1), execution=replace(old_leg.execution, side="SLD")
    )
    new_leg = fill(roll, exec_id="new-leg")._replace(contract=contract(2))
    assert book.apply_fill(roll, old_leg)
    assert book.positions.by_contract() == {contract(1): 1, contract(2): 1}
    assert not book.apply_fill(roll, old_leg)
    recovered = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    assert recovered.positions.by_contract() == book.positions.by_contract()
    assert not recovered.apply_fill(roll, old_leg)
    assert recovered.apply_fill(roll, new_leg)
    assert recovered.positions.by_contract() == book.positions.by_contract()


def test_active_order_filters_all_attribution_fields(book):
    info = book.save_order(order_info(trade()))

    assert book.orders.active(
        signal_key="alpha",
        contract=contract(),
        role="OPEN",
        execution_model_name="brackets",
    ) == (info,)
    assert book.orders.active(signal_key="other") == ()


def test_apply_fill_is_idempotent_and_updates_position(book):
    trade_ = trade()
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=trade_.contract,
            position_id="position-1",
        )
    )
    info = book.save_order(order_info(trade_))
    execution = fill(trade_)

    assert book.apply_fill(trade_, execution)
    assert not book.apply_fill(trade_, execution)
    assert book.positions._for_signal("alpha").filled_quantity == 1
    assert len(info.fills) == 1


def test_late_commission_updates_normalized_fill_evidence(book):
    trade_ = trade()
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=trade_.contract,
        )
    )
    info = book.save_order(order_info(trade_))
    execution = fill(trade_)._replace(commissionReport=ibi.CommissionReport())
    book.apply_fill(trade_, execution)
    report = ibi.CommissionReport(
        execId="exec-1",
        commission=1.25,
        realizedPNL=3.5,
    )

    assert book.update_commission(trade_, execution, report)
    assert info.fills[0].commission_report == report
    assert info.fills[0].commission_report is not report
    assert (
        info.encode()["fills"][0]["commission_report"]["CommissionReport"]["commission"]
        == 1.25
    )


@pytest.mark.parametrize("batch", [False, True])
def test_fractional_contract_fills_match_execution_totals(book, batch):
    current = trade(quantity=0.3)
    current.contract = ibi.Stock("TEST", conId=1, exchange="SMART", currency="USD")
    info = book.save_order(
        order_info(current, signal_key=None, role="TARGET_ADJUSTMENT")
    )
    fills = [fill(current, exec_id=str(size), quantity=size) for size in (0.1, 0.2)]
    if batch:
        current.orderStatus.status = "Filled"
        book.recover_terminal_executions(info, fills)
    else:
        for item in fills:
            book.apply_fill(current, item)
    assert (
        book.positions.filled_quantity(current.contract)
        == info.executed_quantity
        == 0.3
    )


@pytest.mark.parametrize(("long", "short", "net"), [(2, -1, 1), (0.3, -0.1, 0.2)])
def test_opposing_logical_positions_reconcile_to_broker_net(book, long, short, net):
    first = replace_signal_state(
        signal_execution_state(
            signal_key="long",
            execution_model_name="one",
            contract=contract(),
        ),
        filled_quantity=long,
    )
    second = replace_signal_state(
        signal_execution_state(
            signal_key="short",
            execution_model_name="two",
            contract=contract(),
        ),
        filled_quantity=short,
    )
    book._update_signal_state(first)
    book._update_signal_state(second)

    assert book.positions.filled_quantity(contract()) == net
    assert book.positions.by_contract() == {contract(): net}


def test_effective_quantity_includes_unfilled_working_order(book):
    trade_ = trade(quantity=2)
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=trade_.contract,
            filled_quantity=1,
        )
    )
    book.save_order(order_info(trade_))

    assert book.effective_quantity("alpha") == 3


def test_stop_fill_persists_blocked_direction(book):
    trade_ = trade(side="SELL", quantity=1)
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=trade_.contract,
            filled_quantity=1,
            position_id="position-1",
        )
    )
    book.save_order(order_info(trade_, role="STOP_LOSS"))

    book.apply_fill(trade_, fill(trade_))

    state = book.positions._for_signal("alpha")
    assert state.filled_quantity == 0
    assert state.blocked_direction == 1


def test_close_fill_closes_position_without_changing_block(book):
    trade_ = trade(side="SELL", quantity=1)
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=trade_.contract,
            filled_quantity=1,
            target_quantity=0,
            position_id="position-1",
            blocked_direction=1,
            protection_inputs={"atr": 10},
        )
    )
    book.save_order(order_info(trade_, role="CLOSE"))

    book.apply_fill(trade_, fill(trade_))

    state = book.positions._for_signal("alpha")
    assert state.position_id is None
    assert state.blocked_direction == 1
    assert state.protection_inputs == {}


def test_protective_fill_closes_position_and_latest_target(book):
    trade_ = trade(side="SELL", quantity=1)
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=trade_.contract,
            filled_quantity=1,
            target_quantity=1,
            position_id="position-1",
            protection_inputs={"atr": 10},
        )
    )
    book.save_order(order_info(trade_, role="TAKE_PROFIT"))

    book.apply_fill(trade_, fill(trade_))

    state = book.positions._for_signal("alpha")
    assert state.filled_quantity == 0
    assert state.target_quantity == 0
    assert state.position_id is None
    assert state.blocked_direction == 1
    assert state.protection_inputs == {}


@pytest.mark.parametrize("role", ["STOP_LOSS", "TAKE_PROFIT"])
def test_partial_protective_fill_sets_block_only_when_position_is_flat(book, role):
    trade_ = trade(side="SELL", quantity=2)
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=trade_.contract,
            filled_quantity=2,
            position_id="position-1",
        )
    )
    book.save_order(order_info(trade_, role=role))

    book.apply_fill(trade_, fill(trade_, exec_id="partial", quantity=1))

    state = book.positions._for_signal("alpha")
    assert state.filled_quantity == 1
    assert state.blocked_direction is None
    assert state.position_id == "position-1"

    book.apply_fill(trade_, fill(trade_, exec_id="complete", quantity=1))

    state = book.positions._for_signal("alpha")
    assert state.filled_quantity == 0
    assert state.blocked_direction == 1
    assert state.position_id is None


def test_first_open_fill_clears_prior_block(book):
    trade_ = trade(side="BUY", quantity=2)
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=trade_.contract,
            blocked_direction=1,
            position_id="position-2",
        )
    )
    book.save_order(order_info(trade_, role="OPEN", position_id="position-2"))

    book.apply_fill(trade_, fill(trade_, quantity=0.5))

    state = book.positions._for_signal("alpha")
    assert state.filled_quantity == 0.5
    assert state.blocked_direction is None


def test_roll_fill_preserves_block(book):
    trade_ = trade(side="SELL", quantity=1)
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=trade_.contract,
            filled_quantity=1,
            blocked_direction=1,
            position_id="position-1",
        )
    )
    book.save_order(order_info(trade_, role="ROLL"))

    book.apply_fill(trade_, fill(trade_))

    assert book.positions._for_signal("alpha").blocked_direction == 1


def test_contract_holding_survives_order_completion(order_saver, state_saver):
    first = Book(
        contract_registry=FixtureRegistry(),
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
    )
    trade_ = trade(quantity=2)
    info = order_info(
        trade_,
        signal_key=None,
        position_id=None,
        execution_model_name="serial",
        role="TARGET_ADJUSTMENT",
    )
    first.save_order(info)
    first.apply_fill(trade_, fill(trade_, quantity=2))
    trade_.orderStatus.status = ibi.OrderStatus.Filled
    first.save_order(info)

    recovered = Book(
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
        restore=True,
    )

    assert recovered.orders.active() == ()
    assert recovered.positions.filled_quantity(contract()) == 2


def test_target_state_rejects_stale_target(book):
    newer = ContractTarget(
        execution_model_name="serial",
        contract=book.contract_registry.spec,
        target_quantity=2,
        target_created_at=datetime(2026, 1, 2, tzinfo=timezone.utc),
    )
    older = replace(
        newer,
        target_quantity=1,
        target_created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    book.update_target(newer)

    assert book.update_target(older) is newer
    assert book.targets.for_contract(book.contract_registry.spec).target_quantity == 2


def test_trade_rebinding_matches_perm_id(book):
    original = trade(order_id=7, perm_id=900)
    owner = book.save_order(order_info(original))
    rebound = trade(order_id=0, perm_id=900)
    item = fill(rebound, exec_id="rebound")

    assert book.rebind_trade(rebound) is None
    assert book.orders.by_id(7) is book.orders.by_perm_id(900) is owner
    assert owner.trade is rebound
    assert book.apply_fill(rebound, item)
    assert not book.apply_fill(rebound, item)
    assert book.positions.filled_quantity(original.contract) == 1
    assert [(f.execution.orderId, f.execution.execId) for f in owner.fills] == [
        (0, "rebound")
    ]


def test_portfolio_state_is_copied_and_read_only(book):
    original = {"weights": {"ES": 1}}
    book.portfolios.save("allocation", original)
    original["other"] = 2

    state = book.portfolios.load("allocation")

    assert "other" not in state
    with pytest.raises(TypeError):
        state["new"] = 1


def test_position_position_ids_change_between_positions(book):
    first = book.create_signal_position(
        "alpha",
        "brackets",
        contract(),
        target_quantity=1,
        target_created_at=datetime.now(timezone.utc),
        protection_inputs={"atr": 10},
    )
    book.close_signal_position("alpha")
    second = book.create_signal_position(
        "alpha",
        "brackets",
        contract(),
        target_quantity=-1,
        target_created_at=datetime.now(timezone.utc),
        protection_inputs={"atr": 10},
    )

    assert first.position_id != second.position_id


def test_position_state_rejects_boolean_blocked_direction():
    with pytest.raises(ValueError, match="blocked_direction"):
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            blocked_direction=True,
        )


def test_clear_state_persists_flat_tombstones_before_restart(
    book, order_saver, state_saver
):
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=contract(),
            filled_quantity=1,
            target_quantity=1,
            target_created_at=datetime.now(timezone.utc),
            position_id="position",
            blocked_direction=1,
            protection_inputs={"atr": 10},
        )
    )
    book.update_target(
        ContractTarget(
            execution_model_name="serial",
            contract=book.contract_registry.spec,
            target_quantity=3,
            target_created_at=datetime.now(timezone.utc),
        )
    )
    book.portfolios.save("allocation", {"weights": {"ES": 1}})

    book.clear_state()

    assert book.positions._for_signal("alpha") is None
    assert book.targets.for_contract(book.contract_registry.spec) is None
    assert book.portfolios.load("allocation") is None

    recovered = Book(
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
        restore=True,
    )

    position = recovered.positions._for_signal("alpha")
    assert position.filled_quantity == 0
    assert position.target_quantity == 0
    assert position.position_id is None
    assert position.blocked_direction is None
    assert position.protection_inputs == {}
    assert recovered.targets.for_contract(book.contract_registry.spec) is None
    assert recovered.portfolios.load("allocation") == {}


@pytest.mark.parametrize("with_target", [False, True])
def test_clear_state_durably_resets_contract_holdings(
    book, order_saver, state_saver, with_target
):
    trade_ = trade(quantity=2)
    if with_target:
        book.update_target(
            ContractTarget(
                execution_model_name="serial",
                contract=book.contract_registry.spec,
                target_quantity=2,
                target_created_at=datetime.now(timezone.utc),
            )
        )
    book.save_order(
        order_info(
            trade_,
            role="TARGET_ADJUSTMENT",
            execution_model_name="serial",
            signal_key=None,
            position_id=None,
        )
    )
    execution = fill(trade_, quantity=2)
    book.apply_fill(trade_, execution)
    assert book.positions.filled_quantity(contract()) == 2

    book.clear_state()

    assert book.positions.filled_quantity(contract()) == 0
    recovered = Book(
        contract_registry=FixtureRegistry(),
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
        restore=True,
    )
    assert recovered.targets.for_contract(book.contract_registry.spec) is None
    assert recovered.positions.filled_quantity(contract()) == 0

    recovered.update_target(
        ContractTarget(
            execution_model_name="serial",
            contract=book.contract_registry.spec,
            target_quantity=1,
            target_created_at=datetime.now(timezone.utc),
        )
    )
    assert recovered.positions.filled_quantity(contract()) == 0


def test_contract_fill_after_clear_cutoff_is_accounted(book, caplog):
    caplog.set_level("INFO")
    trade_ = trade(quantity=2)
    book.update_target(
        ContractTarget(
            execution_model_name="serial",
            contract=book.contract_registry.spec,
            target_quantity=2,
            target_created_at=datetime.now(timezone.utc),
        )
    )
    book.save_order(
        order_info(
            trade_,
            role="TARGET_ADJUSTMENT",
            execution_model_name="serial",
            signal_key=None,
            position_id=None,
        )
    )
    book.clear_state()

    late_fill = fill(trade_, exec_id="late-after-clear", quantity=1)
    book.apply_fill(trade_, late_fill)
    assert "at or before" not in caplog.text

    assert book.positions.filled_quantity(contract()) == 1


def test_roll_state_round_trips_through_book_persistence(
    book, order_saver, state_saver
):
    created_at = datetime.now(timezone.utc)
    state = RollState(
        series_key="es-series",
        mode=ExecutionMode.CONTRACT,
        executor_name="contract-roll",
        old_contract=contract(1),
        new_contract=contract(2),
        participants=(
            RollParticipant(
                execution_model_name="serial",
                filled_quantity=2,
            ),
        ),
        stage=FutureRollStage.ROLL_ORDER_ACTIVE,
        roll_order_id=42,
        created_at=created_at,
        updated_at=created_at,
    )

    book.update_roll(state)
    recovered = Book(
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
        restore=True,
    )

    assert recovered.rolls.for_series("es-series") == state
    assert recovered.rolls.all(active_only=True) == (state,)


def test_corrected_decision_survives_bson_and_missing_metadata_defaults_empty(
    book, state_saver
):
    from bson import BSON
    from bson.codec_options import CodecOptions
    from haymaker.book.positions import SignalExecutionState

    now = datetime.now(timezone.utc)
    metadata = {"nested": [2**48, now, now.isoformat(), None]}
    book.create_signal_position(
        "alpha",
        "brackets",
        contract(),
        target_quantity=2,
        target_created_at=now,
        metadata=metadata,
    )
    book.correct_signal_position("alpha", 1, now)
    saved = state_saver.read({"state_key": "signal_execution:alpha"})[0]
    document = BSON.encode(saved).decode(codec_options=CodecOptions(tz_aware=True))
    assert SignalExecutionState.decode(document).target.metadata == metadata
    del document["target_metadata"]
    assert SignalExecutionState.decode(document).target.metadata == {}


def test_flat_identity_and_correction_survive_restart(
    book, order_saver, state_saver, caplog
):
    assert read_positions(state_saver) is None
    book.publish_identity(account="DU123")
    assert read_positions(state_saver) is None
    book.publish_identity(mode=ExecutionMode.SIGNAL)
    assert read_positions(state_saver) == {}
    opening = trade(quantity=3)
    book.save_order(order_info(opening))
    book.apply_fill(opening, fill(opening, quantity=2))
    late = fill(opening, exec_id="delayed")
    book.correct_signal_position("alpha", 1, datetime.now(timezone.utc))
    assert read_positions(state_saver) == {1: 1}
    with caplog.at_level("INFO"):
        book.apply_fill(opening, late)
    assert "at or before correction" in caplog.text
    opening.orderStatus.status = "Cancelled"
    book.rebind_trade(opening)
    assert not book.orders.query()
    restored = Book(
        order_saver=order_saver, state_saver=state_saver, restore=True, save_async=False
    )
    assert restored.account == "DU123"
    assert restored.execution_mode is ExecutionMode.SIGNAL
    before = restored.mutation_number
    restored.publish_identity(mode=ExecutionMode.SIGNAL, account="DU123")
    with pytest.raises(ValueError, match="mode conflict"):
        restored.publish_identity(mode=ExecutionMode.CONTRACT)
    with pytest.raises(ValueError, match="account conflict"):
        restored.publish_identity(account="DU456")
    assert restored.positions.by_contract() == {opening.contract: 2}
    assert read_positions(state_saver) == {1: 2}
    assert restored.mutation_number == before


def test_owner_membership_required_before_submission_and_after_restore(
    book, order_saver, state_saver
):
    from haymaker.contract_registry import ContractRegistry

    item = order_info(trade(), signal_key=None)
    registry = book.contract_registry
    book.contract_registry = ContractRegistry()
    with pytest.raises(KeyError, match="No registered"):
        book.save_order(item)
    assert not book.orders.query()
    book.contract_registry = registry
    book.save_order(item)
    book.apply_fill(item.trade, fill(item.trade))
    restored = Book(
        order_saver=order_saver,
        state_saver=state_saver,
        restore=True,
        save_async=False,
        contract_registry=ContractRegistry(),
    )
    with pytest.raises(KeyError, match="No registered"):
        restored.validate_ownership()
    restored.contract_registry = registry
    restored.validate_ownership()
    assert restored.positions.for_contract_spec(item.contract_spec_key) == {
        item.trade.contract: 1
    }


def test_contract_execution_rejects_duplicate_and_overlapping_holdings(
    book, state_saver, order_saver
):
    from haymaker.book.targets import ContractExecutionState
    from haymaker.contract_registry import ContractRegistry

    opening = trade()
    book.save_order(order_info(opening, signal_key=None))
    book.apply_fill(opening, fill(opening))
    [owner] = state_saver.read({"state_type": "contract_execution"})
    with pytest.raises(ValueError, match="duplicate position"):
        ContractExecutionState.decode({**owner, "positions": owner["positions"] * 2})

    with pytest.raises(ValueError, match="Missing execution model"):
        ContractExecutionState.decode({**owner, "execution_model_name": None})

    other = ibi.Contract(secType="FUT", symbol="OTHER")
    overlap = ContractExecutionState(
        execution_model_name="serial",
        contract_spec=other,
        contract_spec_key=ContractRegistry.hash_contract(other),
        positions=ContractExecutionState.decode(owner).positions,
    )
    assert ContractExecutionState.decode(overlap.encode()) == overlap
    state_saver.save(overlap.encode())
    with pytest.raises(ValueError, match="Overlapping"):
        Book(
            order_saver=order_saver,
            state_saver=state_saver,
            restore=True,
            save_async=False,
        )


@pytest.mark.parametrize("physical", [True, False])
def test_roll_price_basis_survives_transfer_retry_and_second_roll(
    book, order_saver, state_saver, physical
):
    entry = trade(quantity=1)
    book.save_order(order_info(entry))
    book.apply_fill(entry, fill(entry))
    assert book.protection.for_signal("alpha").price_adjustment == 0
    if not physical:
        book._update_signal_state(
            signal_execution_state(
                signal_key="offset",
                execution_model_name="hedge",
                position_id="offset-id",
                contract=contract(1),
                filled_quantity=-1,
            )
        )
    for old, new, spread, expected in [(1, 2, 1.25, 1.25), (2, 3, -2, -0.75)]:
        roll = RollState(
            series_key="es",
            mode=ExecutionMode.SIGNAL,
            executor_name="signal-roll",
            old_contract=contract(old),
            new_contract=contract(new),
            participants=(
                RollParticipant(
                    signal_key="alpha",
                    execution_model_name="brackets",
                    position_id="position-1",
                    filled_quantity=1,
                ),
            )
            + (
                ()
                if physical
                else (
                    RollParticipant(
                        signal_key="offset",
                        execution_model_name="hedge",
                        position_id="offset-id",
                        filled_quantity=-1,
                    ),
                )
            ),
            old_movement=-int(physical),
            new_movement=int(physical),
            stage=FutureRollStage.ROLL_FILLED,
            reference_price=spread,
        )
        roll = with_empty_brackets(roll)
        book.update_roll(roll)
        book.transfer_signal_position(roll)
        book = Book(
            order_saver=order_saver,
            state_saver=state_saver,
            save_async=False,
            restore=True,
        )
        recovered = book.rolls.for_series("es")
        book.transfer_signal_position(recovered)
        protection = book.protection.for_signal("alpha")
        assert protection.entry_price == 5000 and protection.entry_contract == contract(
            1
        )
        assert protection.price_adjustment == expected
        assert book.positions.for_signal("alpha").contract == contract(new)
        if not physical:
            recovered = book.update_roll(replace(recovered, participant_index=1))
            book.transfer_signal_position(recovered)
        book.update_roll(replace(recovered, stage=FutureRollStage.COMPLETE))
    close = trade(order_id=2, side="SELL", quantity=1, con_id=3)
    book.save_order(order_info(close, role="CLOSE"))
    book.apply_fill(close, fill(close, exec_id="closing"))
    assert book.protection.for_signal("alpha").price_adjustment is None


def with_empty_brackets(state):
    from haymaker.book.rolls import RollBrackets

    return replace(
        state,
        brackets={
            p.signal_key: RollBrackets(p, state.generation, {}, ())
            for p in state.participants
        },
    )


@pytest.fixture
def shared_bag(book, monkeypatch):
    book.publish_identity(mode=ExecutionMode.SIGNAL, account="paper")
    old, new = contract(1), contract(2)
    monkeypatch.setattr(book.contract_registry, "series_key", lambda c: "es")
    participants = []
    for key, quantity in (("long", 3), ("short", -2)):
        fields = dict(
            signal_key=key,
            position_id=key + "-id",
            execution_model_name=key + "-model",
            filled_quantity=quantity,
        )
        participants.append(RollParticipant(**fields))
        book._update_signal_state(signal_execution_state(**fields, contract=old))
    state = book.update_roll(
        RollState(
            series_key="es",
            mode=ExecutionMode.SIGNAL,
            executor_name="roller",
            old_contract=old,
            new_contract=new,
            participants=participants,
            stage=FutureRollStage.SUBMITTING_ROLL,
        )
    )
    state = book.update_roll(with_empty_brackets(state))
    combo = trade(quantity=1)
    combo.contract = FutureRollExecutor.make_combo(old, new)
    params = dict(
        roll_state_key="es",
        roll_generation=state.generation,
        old_contract=old,
        new_contract=new,
        roll_signals=[
            dict(
                signal_key=p.signal_key,
                position_id=p.position_id,
                execution_model_name=p.execution_model_name,
                filled_quantity=p.filled_quantity,
            )
            for p in participants
        ],
    )
    return state, order_info(
        combo,
        role="ROLL",
        execution_model_name="roller",
        signal_key=None,
        position_id=None,
        params=params,
    )


def test_group_order_ownership_and_report(book, shared_bag):
    from haymaker.blotter import Blotter

    state, info = shared_bag
    assert book.order_owner(info) is None
    assert state._bag_params() == info.params
    info.fills = (FillRecord.from_fill(info.trade, fill(info.trade)),)
    info.report_ready_at = datetime.now(timezone.utc)
    restored = OrderInfo.decode(info.encode())
    assert restored.params == info.params
    assert (
        restored.contract_spec_key
        is restored.signal_key
        is restored.position_id
        is None
    )
    assert (restored.orderId, restored.permId) == (1, 101)
    blotter = Blotter(save_immediately=False, saver=Mock())
    blotter.log_trade(restored)
    (row,) = blotter.blotter
    assert row["params"]["roll_signals"] == info.params["roll_signals"]
    assert row["amount"] == row["commission"] == 1
    assert len(row["fills"]) == 1
    assert book.positions.by_contract() == {state.old_contract: 1}


@pytest.mark.parametrize(
    "conflict",
    [
        "side",
        "size",
        "duplicate",
        "position",
        "generation",
        "owner",
        "endpoint",
        "model",
        "account",
        "participant",
        "manual",
        "stage",
        "mode",
    ],
)
def test_shared_order_requires_exact_reservation(
    book, shared_bag, conflict, monkeypatch
):
    state, info = shared_bag
    params = dict(info.params)
    members = params["roll_signals"]
    if conflict == "side":
        info.trade.order.action = "SELL"
    if conflict == "size":
        info.trade.order.totalQuantity = 5
    if conflict == "duplicate":
        members[1]["signal_key"] = "long"
    if conflict == "position":
        members[1]["position_id"] = "wrong"
    if conflict == "generation":
        params["roll_generation"] = "other"
    if conflict == "owner":
        info.signal_key = "long"
    if conflict == "endpoint":
        params["new_contract"] = contract(3)
    if conflict == "model":
        members[0]["execution_model_name"] = "other"
    if conflict == "account":
        info.trade.order.account = "other"
    if conflict == "participant":
        params["roll_participant"] = 0
    if conflict == "manual":
        monkeypatch.setattr(book.safety, "for_signal", lambda key: key == "short")
    if conflict == "stage":
        book.update_roll(replace(state, stage=FutureRollStage.PLANNED))
    if conflict == "mode":
        book.execution_mode = ExecutionMode.CONTRACT
    with pytest.raises(ValueError):
        book.order_owner(replace(info, params=params))
    assert not book.orders.query()


def test_shared_order_respects_each_correction(book, shared_bag):
    state, info = shared_bag
    book._update_signal_state(
        replace_signal_state(
            book.positions._for_signal("short"),
            fill_recovery_cutoff=datetime.now(timezone.utc),
        )
    )
    info.discrepancy = {"reason": "missing"}
    with pytest.raises(ValueError, match="correction"):
        book._verify_new_executions(
            info, [FillRecord.from_fill(info.trade, fill(info.trade))]
        )


def test_shared_order_after_release_accepts_late_fee(
    book, shared_bag, order_saver, state_saver
):
    state, info = shared_bag
    item = fill(info.trade)._replace(commissionReport=ibi.CommissionReport())
    info.trade.orderStatus.status = ibi.OrderStatus.Filled
    info.fills = (FillRecord.from_fill(info.trade, item),)
    book.save_order(info)
    book.update_roll(replace(state, stage=FutureRollStage.COMPLETE))
    book = Book(
        contract_registry=book.contract_registry,
        order_saver=order_saver,
        state_saver=state_saver,
        restore=True,
        save_async=False,
    )
    book.validate_ownership()
    before = book.positions.by_contract()
    book.update_commission(
        info.trade, item, ibi.CommissionReport(execId="exec-1", commission=2)
    )
    assert book.positions.by_contract() == before
    assert book.rolls.for_series("es").stage is FutureRollStage.COMPLETE
    assert book.orders.by_id(1).commission_status().wait is None


@pytest.mark.parametrize("stage", [FutureRollStage.PLANNED, FutureRollStage.BLOCKED])
def test_unfinished_roll_needs_group_movements(shared_bag, stage):
    state, _ = shared_bag
    data = replace(state, stage=stage).encode()
    assert data["old_movement"] == data["new_movement"] == 0
    data.pop("old_movement")
    with pytest.raises(ValueError, match="unfinished"):
        RollState.decode(data)
    data["old_movement"] = 0
    data["participants"][0]["requires_trade"] = True
    with pytest.raises(ValueError, match="unfinished"):
        RollState.decode(data)
    done = state._released()
    assert "old_movement" not in done.encode()
    assert RollState.decode(done.encode()) == done


@pytest.mark.parametrize("change", [{"action": "SELL"}, {"totalQuantity": 2}])
def test_shared_roll_rebind_cannot_resize(book, shared_bag, change):
    state, info = shared_bag
    book.save_order(info)
    rebound = replace(info.trade, order=replace(info.trade.order, **change))
    with pytest.raises(ValueError, match="roll order"):
        book.rebind_trade(rebound)
    assert book.orders.by_id(1).trade is info.trade
    assert book.rolls.for_series("es").net_quantity == 1


def test_execution_at_position_change_is_accounted(book, caplog):
    opening = trade()
    item = fill(opening)
    book.save_order(order_info(opening))
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=opening.contract,
            updated_at=item.execution.time,
        )
    )
    with caplog.at_level("INFO"):
        book.apply_fill(opening, item)
    assert "at or before position change" in caplog.text
    assert book.positions.filled_quantity(opening.contract) == 1


@pytest.mark.parametrize("superseded", [False, True])
def test_partial_entry_checkpoint_survives_restore(
    book, order_saver, state_saver, superseded
):
    book.publish_identity(mode=ExecutionMode.SIGNAL)
    opening = trade()
    when = datetime.now(timezone.utc).replace(microsecond=123456)
    pos = book.create_signal_position(
        "alpha", "brackets", opening.contract, target_quantity=2, target_created_at=when
    )
    info = book.save_order(
        order_info(
            opening, position_id=pos.position_id, params={"target_created_at": when}
        )
    )
    item = fill(opening)._replace(commissionReport=ibi.CommissionReport())
    book.apply_fill(opening, item)
    latest = when.replace(microsecond=123457) if superseded else when
    if superseded:
        book.update_signal_target(
            replace(book.targets.for_signal("alpha"), target_created_at=latest)
        )
    opening.orderStatus.status = "Cancelled"
    opening.orderStatus.filled = 1
    book.rebind_trade(opening)
    assert info.pending_partial_entry
    assert (book.targets.for_signal("alpha") is not None) == superseded
    order_saver.round_trip_bson()
    state_saver.round_trip_bson()
    restored = Book(
        order_saver=order_saver, state_saver=state_saver, restore=True, save_async=False
    )
    entry = restored.orders.by_id(1)
    assert entry.unsettled
    restored.session_compared()
    confirmed = Mock()
    restored.finalize_partial_entry(entry, confirmed)
    confirmed.assert_called_once_with()
    final = Book(
        order_saver=order_saver, state_saver=state_saver, restore=True, save_async=False
    )
    assert final.orders.by_id(1).partial_entry_finalized
    assert not final.orders.outstanding_adjustments()
    assert final.protection.for_signal("alpha").entry_quantity == 1
    target = final.targets.for_signal("alpha")
    if superseded:
        assert target.target_created_at == latest and target.target_quantity == 2
    else:
        assert target is None


def test_restore_status_permanent_id():
    from bson import BSON
    from bson.codec_options import CodecOptions

    current = trade(perm_id=0)
    current.orderStatus.permId = 101
    encoded = order_info(current).encode()
    document = BSON.encode(encoded).decode(codec_options=CodecOptions(tz_aware=True))
    restored = OrderInfo.decode(document)
    assert restored.permId == restored.encode()["permId"] == 101
    assert current.order.permId == restored.trade.order.permId == 0
    assert restored.trade.orderStatus.permId == 101
    current.order.permId = 202
    with pytest.raises(ValueError, match="permId"):
        OrderInfo.decode(order_info(current).encode())


@pytest.mark.parametrize("exec_id", ["exec-1", ""])
def test_mixed_clients_before_permanent_id(book, exec_id):
    opening = trade(perm_id=0)
    opening.order.clientId = 7
    info = book.save_order(order_info(opening))
    item = fill(opening, exec_id=exec_id)
    item.execution.clientId = 3
    assert book.apply_fill(opening, item)
    rebound = trade(perm_id=101)
    book.rebind_trade(rebound)
    assert (info.orderId, info.clientId, info.permId) == (1, 7, 101)
    assert not book.apply_fill(rebound, item)
    assert len(info.fills) == 1
    before = book.mutation_number
    rebound.order.clientId = 9
    book.rebind_trade(rebound, during_sync=True)
    assert book.mutation_number == before
    with pytest.raises(ValueError, match="permId"):
        book.rebind_trade(trade(perm_id=102))


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("decision", [4, 0, -4, 5])
def test_partial_stop_batch(book, sign, decision):
    exit_trade = trade(side="SELL" if sign > 0 else "BUY", quantity=4)
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=exit_trade.contract,
            filled_quantity=4 * sign,
            position_id="position-1",
            target_contract=exit_trade.contract,
            target_quantity=decision * sign,
            target_created_at=datetime.now(timezone.utc),
            target_metadata={"a": 1},
            protection_inputs={"atr": 10},
        )
    )
    info = order_info(exit_trade, role="STOP_LOSS")
    book.save_order(info)
    before = book.positions._for_signal("alpha")
    fills = [fill(exit_trade, exec_id=str(i)) for i in range(4)]
    mutation = book.mutation_number
    assert book.apply_fill(exit_trade, fills[0])
    assert not book.apply_fill(exit_trade, fills[0])
    assert book.mutation_number == mutation + 1
    assert (
        book.positions._for_signal("alpha").target_quantity
        == (3 if decision == 4 else decision) * sign
    )
    assert book.recover_terminal_executions(info, fills[:3])
    assert book.mutation_number == mutation + 2
    state = book.positions._for_signal("alpha")
    assert state.target == replace(
        before.target, target_quantity=(1 if decision == 4 else decision) * sign
    )
    assert state.position == replace(
        before.position, filled_quantity=sign, updated_at=state.position.updated_at
    )
    assert state.protection == before.protection and state.blocked_direction is None
    book.apply_fill(exit_trade, fills[3])
    flat = book.positions._for_signal("alpha")
    assert flat.blocked_direction == sign and flat.target_quantity == 0
