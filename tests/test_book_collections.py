"""Collection locality must retain coordinated accounting and recovery semantics."""

from runtime_helpers import FixtureRegistry, signal_execution_state

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, call

import ib_insync as ibi
import mongomock
import pytest

from haymaker.components import FutureRollExecutor
from haymaker.enums import ExecutionMode
from haymaker.book import (
    Book,
    RollParticipant,
    RollState,
    ContractTarget,
)
from haymaker.saver import MongoSaver
from test_book import contract, fill, order_info, trade


def test_signal_holdings_are_distinct_from_contract_net(book):
    """Source positions stay discoverable even when opposing holdings net to zero."""
    for source, quantity in (("long", 2), ("short", -2)):
        book._update_signal_state(
            signal_execution_state(
                signal_key=source,
                execution_model_name="brackets",
                contract=contract(),
                filled_quantity=quantity,
            )
        )
    sources = book.positions._signal_states()
    assert set(sources) == {"long", "short"}
    assert book.positions._for_signal("absent") is None
    assert len(book.positions.signal_positions_for_contract(contract())) == 2
    assert book.positions.filled_quantity(contract()) == 0
    assert book.positions.by_contract() == {}
    with pytest.raises(TypeError):
        sources["intruder"] = sources["long"]


def test_restoration_reads_each_physical_collection_once(
    book, order_saver, state_saver, monkeypatch
):
    """Owners decode their documents without separate whole-collection queries."""
    book._update_signal_state(
        signal_execution_state(signal_key="alpha", execution_model_name="b")
    )
    target = ContractTarget(
        contract=contract(),
        execution_model_name="serial",
        target_quantity=2,
        target_created_at=datetime.now(timezone.utc),
    )
    book.update_target(target)
    book.portfolios.save("allocation", {"weights": {"ES": 0.5}})
    order_read = Mock(wraps=order_saver.read)
    state_read = Mock(wraps=state_saver.read)
    monkeypatch.setattr(order_saver, "read", order_read)
    monkeypatch.setattr(state_saver, "read", state_read)
    recovered = Book(
        order_saver=order_saver,
        state_saver=state_saver,
        restore=True,
        save_async=False,
    )
    order_read.assert_called_once_with({})
    assert state_read.call_args_list == [
        call({"state_key": "reset_in_progress"}),
        call({"state_key": "pending_write_targets"}),
        call({}),
    ]
    assert recovered.targets.for_contract(contract()) == target
    assert recovered.positions._for_signal("alpha").filled_quantity == 0
    assert recovered.portfolios.load("allocation") == {"weights": {"ES": 0.5}}


def test_stale_target_cannot_change_accounting_cutoff(book):
    """Stale targets must leave holdings and reset boundaries intact."""
    opening = trade()
    book.save_order(order_info(opening, signal_key=None))
    book.apply_fill(opening, fill(opening))
    timestamp = datetime.now(timezone.utc)
    target = ContractTarget(
        contract=opening.contract,
        execution_model_name="serial",
        target_quantity=3,
        target_created_at=timestamp,
    )
    book.update_target(target)
    stale = replace(
        target,
        target_created_at=timestamp - timedelta(days=1),
    )
    assert book.update_target(stale) is target
    assert book.targets.for_contract(contract()) == target
    assert book.positions.filled_quantity(opening.contract) == 1


async def test_all_owners_persist_evidence_before_holdings(
    order_saver, state_saver, monkeypatch
):
    """A single ordered writer preserves cross-collection call order."""
    writes = []
    save_order = order_saver.save
    save_state = state_saver.save

    def record_order(document):
        """Record the actual backend write, not its queue submission."""
        writes.append(("order", len(document["fills"])))
        save_order(document)

    def record_state(document):
        """Observe each state owner through the same physical backend."""
        writes.append(
            (
                document["state_type"],
                (
                    document["positions"][0]["filled_quantity"]
                    if document.get("positions")
                    else None
                ),
            )
        )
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
    book.save_order(order_info(opening))
    book.apply_fill(opening, fill(opening))
    book.update_target(
        ContractTarget(
            contract=contract(),
            execution_model_name="serial",
            target_quantity=3,
            target_created_at=datetime.now(timezone.utc),
        )
    )
    book.portfolios.save("allocation", {"value": 1})
    await book.close()
    assert writes == [
        ("order", 0),
        ("order", 1),
        ("signal_execution", 1),
        ("contract_execution", None),
        ("portfolio", None),
    ]


def test_recovered_shorter_trade_log_cannot_drop_new_fill_evidence(state_saver):
    """Mongo's status priority must not suppress newer callback evidence."""
    saver = MongoSaver(
        "orders", query_key="orderId", client=mongomock.MongoClient(), tz_aware=True
    )
    book = Book(order_saver=saver, state_saver=state_saver, save_async=False)
    opening = trade()
    later = datetime.now(timezone.utc) + timedelta(seconds=5)
    opening.log.append(ibi.TradeLogEntry(later, "Submitted", "acknowledged"))
    book.save_order(order_info(opening))
    book = Book(
        order_saver=saver, state_saver=state_saver, save_async=False, restore=True
    )
    rebound = trade()  # Broker can supply no old TradeLog entries on reconnect.
    execution = fill(rebound)
    assert book.apply_fill(rebound, execution)
    report = ibi.CommissionReport(execId=execution.execution.execId, commission=2)
    assert book.update_commission(rebound, execution, report)
    recovered = Book(
        order_saver=saver, state_saver=state_saver, save_async=False, restore=True
    )
    assert recovered.positions.filled_quantity(contract()) == 1
    saved_fill = recovered.orders.by_id(rebound.order.orderId).fills[0]
    assert saved_fill.commission_report == report


@pytest.mark.parametrize("perm_id", [0, 101])
def test_in_place_trade_id_change_preserves_contribution(
    book, order_saver, state_saver, perm_id
):
    opening = trade(perm_id=perm_id)
    info = book.save_order(order_info(opening, signal_key=None))
    book.apply_fill(opening, fill(opening))
    opening.order.orderId = 22
    with pytest.raises(ValueError, match="orderId"):
        book.rebind_trade(opening)
    assert book.orders.by_id(1) is info
    assert info.orderId == 1
    assert book.orders.by_id(22) is None
    recovered = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    assert len(recovered.orders.query()) == 1
    assert recovered.positions.filled_quantity(contract()) == 1


def test_conflicting_broker_ids_fail_before_rebinding(book):
    """An orderId collision must not transfer evidence to another permanent order."""
    original = trade(perm_id=101)
    info = book.save_order(order_info(original))
    with pytest.raises(ValueError, match="identify different orders"):
        book.rebind_trade(trade(perm_id=202))
    assert book.orders.by_id(1) is info
    assert info.trade is original


def test_permanent_id_cannot_move_between_orders(book, order_saver, state_saver):
    opening = trade(perm_id=0)
    info = book.save_order(order_info(opening, signal_key=None))
    book.apply_fill(opening, fill(opening))
    other = book.save_order(order_info(trade(order_id=2, perm_id=202)))
    with pytest.raises(ValueError, match="identify different orders"):
        book.rebind_trade(trade(perm_id=202))
    assert info.permId == 0
    assert book.orders.by_perm_id(202) is other
    opening.order.permId = 101
    book.rebind_trade(opening)
    assert book.orders.by_perm_id(101) is info
    with pytest.raises(ValueError, match="orderId changed"):
        book.rebind_trade(trade(order_id=3, perm_id=101))
    recovered = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    assert recovered.positions.filled_quantity(contract()) == 1
    assert len(recovered.orders.query()) == 2


@pytest.mark.parametrize("bag_first", [False, True])
def test_signal_roll_accounts_leg_evidence_like_contract_rolls(book, bag_first):
    """BAG fallback and explicit legs describe one movement in both modes."""
    old, new = contract(1), contract(2)
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=old,
            filled_quantity=2,
        )
    )
    state = book.update_roll(
        RollState(
            series_key="es",
            mode=ExecutionMode.SIGNAL,
            executor_name="roller",
            old_contract=old,
            new_contract=new,
            participants=(
                RollParticipant(
                    signal_key="alpha",
                    execution_model_name="brackets",
                    filled_quantity=2,
                ),
            ),
        )
    )
    rolling = trade(order_id=2, perm_id=202)
    rolling.contract = FutureRollExecutor.make_combo(old, new)
    book.save_order(
        order_info(
            rolling,
            role="ROLL",
            signal_key="alpha",
            execution_model_name="roller",
            position_id=None,
            params={**state._order_params(), "old_contract": old, "new_contract": new},
        )
    )
    if bag_first:
        book.apply_fill(rolling, fill(rolling, exec_id="bag"))
        assert book.positions.by_contract() == {old: 1, new: 1}
    old_leg = fill(rolling, exec_id="old-leg")
    old_leg.execution.side = "SLD"
    book.apply_fill(rolling, old_leg._replace(contract=old))
    assert book.positions.by_contract() == {old: 1}
    new_leg = fill(rolling, exec_id="new-leg")
    book.apply_fill(rolling, new_leg._replace(contract=new))
    assert book.positions.by_contract() == {old: 1, new: 1}
