"""Broker quirks must not corrupt accounting or prematurely finish reporting."""

import asyncio
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

import ib_insync as ibi
import pytest

from helpers import wait_for_condition
from runtime_helpers import signal_execution_state
from test_book import fill, order_info, trade
from test_controller import controller_runtime, set_broker_state  # noqa: F401

from haymaker.blotter import Blotter
from haymaker.saver import CsvSaver
from haymaker.book import Book, FillRecord, OrderInfo
from haymaker.controller.controller import SyncOutcome
from haymaker.controller.sync_coordinator import SyncCoordinator
from haymaker.controller.sync_routines import OrderSync


def completed_order(original, status, quantity=ibi.util.UNSET_DOUBLE):
    wrapper = ibi.IB().wrapper
    wrapper._results["completedOrders"] = []
    order = deepcopy(original.order)
    order.orderId = 0
    order.filledQuantity = quantity
    wrapper.completedOrder(original.contract, order, ibi.OrderState(status=status))
    return wrapper._results["completedOrders"][0]


def reporting(runtime):
    blotter = Blotter(save_immediately=False, saver=Mock())
    runtime.book.blotter = blotter
    return blotter


def execution(controller, current, exec_id, quantity=1):
    item = fill(current, exec_id=exec_id, quantity=quantity)
    item.commissionReport.execId = ""
    item.commissionReport.commission = 0
    item.commissionReport.realizedPNL = 0
    current.fills.append(item)
    controller.onExecDetailsEvent(current, item)
    return item


@pytest.mark.parametrize("terminal_first", [False, True])
async def test_all_commissions_and_terminal_status_required(
    controller_runtime, terminal_first
):
    runtime, controller, _ = controller_runtime
    blotter = reporting(runtime)
    current = trade()
    runtime.book.save_order(order_info(current))
    first = execution(controller, current, "first")
    second = execution(controller, current, "second")
    if terminal_first:
        current.orderStatus.status = ibi.OrderStatus.Filled
        controller.onOrderStatusEvent(current)
    controller.onCommissionReport(
        current, first, ibi.CommissionReport(execId="first", commission=1)
    )
    assert blotter.blotter == []
    controller.onCommissionReport(
        current, second, ibi.CommissionReport(execId="second", commission=2)
    )
    if not terminal_first:
        assert blotter.blotter == []
        current.orderStatus.status = ibi.OrderStatus.Filled
        controller.onOrderStatusEvent(current)
    controller.onOrderStatusEvent(current)
    controller.onCommissionReport(current, first, first.commissionReport)
    assert len(blotter.blotter) == 1
    assert blotter.blotter[0]["commission"] == 3
    assert blotter.blotter[0]["amount"] == 2


async def test_timeout_logs_once_and_late_report_still_completes(
    controller_runtime, caplog
):
    runtime, controller, _ = controller_runtime
    controller.commission_timeout = 0.001
    blotter = reporting(runtime)
    current = trade(quantity=1)
    runtime.book.save_order(order_info(current))
    item = execution(controller, current, "late")
    current.orderStatus.status = ibi.OrderStatus.Filled
    controller.onOrderStatusEvent(current)
    controller.onOrderStatusEvent(current)
    await asyncio.sleep(0.01)
    controller.onOrderStatusEvent(current)
    await asyncio.sleep(0.01)
    count, age = controller.outstanding_commissions()
    assert count == 1 and age > 0
    assert runtime.book.outstanding_orders()["commission"][0] == 1
    assert caplog.text.count("Incomplete trade after commission timeout") == 1
    assert blotter.blotter == []
    assert not controller._trading_disabled
    assert runtime.book.positions.filled_quantity(current.contract) == 1
    controller.onCommissionReport(
        current, item, ibi.CommissionReport(execId="late", commission=1.25)
    )
    assert len(blotter.blotter) == 1
    assert not controller._commission_waits
    assert controller.outstanding_commissions() == (0, 0)
    assert runtime.book.orders.by_id(current.order.orderId) is None


async def test_report_recovery_uses_durable_commissions_without_new_ib_reports(
    controller_runtime, order_saver, state_saver, monkeypatch
):
    runtime, controller, _ = controller_runtime
    current = trade(quantity=1)
    runtime.book.save_order(order_info(current))
    item = execution(controller, current, "saved")
    controller.onCommissionReport(
        current, item, ibi.CommissionReport(execId="saved", commission=1.25)
    )
    runtime.book.rebind_trade(current)
    runtime.book = Book(
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
        restore=True,
    )
    blotter = reporting(runtime)
    monkeypatch.setattr(controller.ib, "fills", lambda: [])
    current.orderStatus.status = ibi.OrderStatus.Filled
    runtime.book.rebind_trade(current)
    coordinator = SyncCoordinator(controller)
    coordinator.recover_commissions()
    coordinator.recover_commissions()
    assert len(blotter.blotter) == 1
    assert blotter.blotter[0]["commission"] == 1.25


@pytest.mark.parametrize(
    "bad_report",
    [
        ibi.CommissionReport(),
        ibi.CommissionReport(execId="wrong"),
        ibi.CommissionReport(execId="exec-1", commission=float("nan")),
    ],
)
async def test_invalid_report_does_not_replace_valid_commission(
    controller_runtime, caplog, bad_report
):
    runtime, controller, _ = controller_runtime
    current = trade(quantity=1)
    runtime.book.save_order(order_info(current))
    item = fill(current)
    controller.onExecDetailsEvent(current, item)
    controller.onCommissionReport(current, item, bad_report)
    assert "Invalid commission report" in caplog.text
    assert runtime.book.orders.by_id(1).fills[0].commission_report.execId == "exec-1"


@pytest.mark.parametrize("reconstruct", [False, True])
async def test_mutated_ib_report_does_not_change_accepted_commission(
    controller_runtime,
    reconstruct,
):
    runtime, controller, _ = controller_runtime
    current = trade(quantity=1)
    runtime.book.save_order(order_info(current))
    item = fill(current)
    controller.onExecDetailsEvent(current, item)
    controller.onCommissionReport(current, item, item.commissionReport)
    if reconstruct:
        item = runtime.book.orders.by_id(1).fills[0].to_fill()
    item.commissionReport.execId = ""
    item.commissionReport.commission = 999
    controller.onCommissionReport(current, item, item.commissionReport)
    saved = runtime.book.orders.by_id(1).fills[0].commission_report
    assert saved.execId == "exec-1"
    assert saved.commission == 1


async def test_identity_conflict_event_disables_new_submissions(controller_runtime):
    runtime, controller, trader = controller_runtime
    current = trade(perm_id=111)
    runtime.book.save_order(order_info(current))
    current.order.permId = 222
    runtime.ib.orderStatusEvent.emit(current)
    assert controller._trading_disabled
    assert trader.trades == []


@pytest.mark.parametrize("event", ["status", "fill", "commission"])
@pytest.mark.parametrize("perm_id", [0, 111])
def test_unmatched_zero_id_is_logged_and_never_stored(
    controller_runtime, caplog, event, perm_id
):
    runtime, controller, _ = controller_runtime
    current = trade(order_id=0, perm_id=perm_id)
    item = fill(current)
    if event == "status":
        controller.onOrderStatusEvent(current)
    elif event == "fill":
        controller.onExecDetailsEvent(current, item)
    else:
        controller.onCommissionReport(current, item, item.commissionReport)
    assert runtime.book.orders.query() == ()
    if event == "commission":
        assert not caplog.records
        return
    assert any(record.levelname == "ERROR" for record in caplog.records)
    assert "orderId=0" in caplog.text


async def test_real_ib_wrapper_fallback_cannot_account_foreign_execution(
    controller_runtime, caplog
):
    runtime, controller, _ = controller_runtime
    current = trade(perm_id=222)
    current.order.clientId = 3
    runtime.book.save_order(order_info(current))
    wrapper = runtime.ib.wrapper
    wrapper.trades[(3, 1)] = current
    wrapper.permId2Trade[222] = current
    incoming = ibi.Execution(
        execId="old-trade",
        orderId=1,
        clientId=3,
        permId=111,
        time=datetime.now(timezone.utc),
        side="BOT",
        shares=1,
        price=100,
    )
    wrapper.execDetails(-1, current.contract, incoming)
    await asyncio.sleep(0)
    # This is ib_insync's real fallback, not a simulated association in Haymaker.
    assert current.fills[0].execution.permId == 111
    assert runtime.book.orders.by_id(1).fills == ()
    assert runtime.book.positions.by_contract() == {}
    assert "foreign execution" in caplog.text
    recovered = OrderSync(runtime.ib, runtime.book).run()
    assert not recovered.recovered_fills
    assert runtime.book.orders.by_id(1).executed_quantity == 0


@pytest.mark.parametrize(
    "event", ["execution", "fee", "apply_fill", "update_commission"]
)
def test_sparse_trade_cannot_override_resident_fill_identity(controller_runtime, event):
    runtime, controller, _ = controller_runtime
    current = trade(perm_id=101)
    info = runtime.book.save_order(order_info(current))
    sparse = trade(perm_id=0)
    item = fill(sparse)
    item.execution.permId = 202
    item.execution.clientId = 8
    if event == "execution":
        controller.onExecDetailsEvent(sparse, item)
    elif event == "fee":
        controller.onCommissionReport(sparse, item, item.commissionReport)
    elif event == "apply_fill":
        assert not runtime.book.apply_fill(sparse, item)
    else:
        assert not runtime.book.update_commission(sparse, item, item.commissionReport)
    assert info.trade is current
    assert not info.fills and not info.pending_commissions
    assert not runtime.book.positions.by_contract()


async def test_status_permanent_id_precedes_cached_execution_fallback(
    controller_runtime, order_saver
):
    runtime, controller, _ = controller_runtime
    current = trade(perm_id=0)
    current.order.clientId = 7
    info = runtime.book.save_order(order_info(current))
    wrapper = runtime.ib.wrapper
    wrapper.trades[7, 1] = current
    # No openOrder callback. The first permanent ID comes from orderStatus.
    wrapper.orderStatus(1, "Submitted", 0, 2, 0, 101, 0, 0, 7, "")
    wrapper.startReq(99)
    for perm_id in (202, 101):
        execution = fill(current, exec_id=str(perm_id)).execution
        execution.permId = perm_id
        execution.clientId = 8
        wrapper.execDetails(99, current.contract, execution)
    wrapper.execDetailsEnd(99)
    OrderSync(runtime.ib, runtime.book).run()
    assert [r.execution.permId for r in info.fills] == [101]
    assert runtime.book.positions.filled_quantity(current.contract) == 1
    assert runtime.book.orders.by_perm_id(101) is info
    assert OrderInfo.decode(order_saver.read({})[0]).permId == 101
    assert not controller._trading_disabled
    wrapper.orderStatus(1, "Submitted", 0, 2, 0, 202, 0, 0, 7, "")
    assert controller._trading_disabled
    assert info.permId == 101


@pytest.mark.parametrize("restart", [False, True])
def test_copied_amendment_precedes_broker_acknowledgement(
    controller, book, order_saver, state_saver, monkeypatch, restart
):
    ib = controller.ib
    send = Mock()
    monkeypatch.setattr(ib.client, "placeOrder", send)
    current = trade()
    current.order.orderRef = "original"
    info = book.save_order(order_info(current))
    ib.wrapper.clientId = 0
    ib.wrapper.trades[0, 1] = current
    amended = deepcopy(current.order)
    amended.totalQuantity = 3
    assert controller.modify(current.contract, amended) is current
    send.assert_called_once_with(1, current.contract, amended)
    assert not controller._trading_disabled
    assert info.signed_total_quantity == 3 and current.order.totalQuantity == 2
    assert info.trade_log[-1].message == "Modify"
    saved = OrderInfo.decode(order_saver.read()[0])
    assert saved.signed_total_quantity == 3 and saved.trade.order.totalQuantity == 2
    assert saved.orderRef == "original"
    assert not OrderSync(ib, book).run().is_error
    if restart:
        restored = Book(
            order_saver=order_saver,
            state_saver=state_saver,
            save_async=False,
            restore=True,
        )
        session = ibi.IB()
        session.wrapper.openOrder(
            1, current.contract, amended, ibi.OrderState(status="Submitted")
        )
        assert not OrderSync(session, restored).run().is_error
        assert restored.orders.by_id(1).trade.order.totalQuantity == 3
        assert not restored.positions.by_contract()
        return
    ib.wrapper.openOrder(
        1, current.contract, amended, ibi.OrderState(status="Submitted")
    )
    ib.wrapper.orderStatus(1, "Submitted", 0, 3, 0, 101, 0, 0, 0, "")
    assert not controller._trading_disabled and current.order.totalQuantity == 3
    assert not book.positions.by_contract()
    current.order.totalQuantity = 2
    ib.orderModifyEvent.emit(current)
    assert controller._trading_disabled and info.signed_total_quantity == 3


@pytest.mark.parametrize("role", ["OPEN", "TARGET_ADJUSTMENT"])
def test_disputed_protection_prevents_an_increase(controller, book, monkeypatch, role):
    current = trade()
    info = book.save_order(
        order_info(current, role=role, signal_key="alpha" if role == "OPEN" else None)
    )
    stop = trade(order_id=2, side="SELL")
    book.save_order(order_info(stop, role="STOP_LOSS", signal_key="beta"))
    stop.order.totalQuantity = 3
    controller.onOrderStatusEvent(stop)
    send = Mock()
    monkeypatch.setattr(controller.ib.client, "placeOrder", send)
    controller.ib.wrapper.clientId = 0
    controller.ib.wrapper.trades[0, 1] = current
    amended = deepcopy(current.order)
    amended.totalQuantity = 3
    with pytest.raises(ValueError, match="disputed"):
        controller.modify(current.contract, amended)
    send.assert_not_called()
    assert info.signed_total_quantity == 2
    amended.totalQuantity = 1
    controller.modify(current.contract, amended)
    send.assert_called_once()
    assert info.signed_total_quantity == 1 and not controller._trading_disabled


def test_local_modify_log_persists_before_ib_acknowledgement(controller_runtime):
    runtime, _, _ = controller_runtime
    current = trade()
    runtime.book.save_order(order_info(current))
    wrapper = runtime.ib.wrapper
    wrapper.trades[(0, 1)] = current
    time = datetime.now(timezone.utc)
    wrapper.lastTime = time
    current.orderStatus.permId = current.order.permId
    current.log.append(ibi.TradeLogEntry(time, "Submitted", "Modify"))
    runtime.ib.orderModifyEvent.emit(current)
    info = runtime.book.orders.by_id(1)
    assert [entry.message for entry in info.trade_log] == ["Modify"]
    wrapper.orderStatus(1, "Submitted", 0, 2, 0, current.order.permId, 0, 0, 0, "", 0)
    assert [entry.message for entry in current.log] == ["Modify", "Modified"]
    assert [entry.message for entry in info.trade_log] == ["Modify", "Modified"]


def test_terminal_fallback_recovers_offsetting_executions_even_when_net_matches(
    book, order_saver, monkeypatch
):
    broker = ibi.IB()
    opening = trade()
    opening.orderStatus.status = "Cancelled"
    opening.orderStatus.filled = 1
    closing = trade(order_id=2, perm_id=102, side="SELL", quantity=1)
    closing.orderStatus.status = "Filled"
    for current in (opening, closing):
        current.fills.append(fill(current, exec_id=str(current.order.orderId)))
        book.save_order(order_info(current, signal_key=None))

    assert book.positions.by_contract() == {}
    saves = Mock(wraps=order_saver.save)
    monkeypatch.setattr(order_saver, "save", saves)
    assert OrderSync(broker, book).run().recovered_fills
    assert not book.orders.query()
    archived = [OrderInfo.decode(row) for row in order_saver.read({"terminated": True})]
    assert {
        info.orderId: [record.execution.execId for record in info.fills]
        for info in archived
    } == {1: ["1"], 2: ["2"]}
    assert book.positions.by_contract() == {}
    saves.reset_mock()
    assert not OrderSync(broker, book).run().recovered_fills
    saves.assert_not_called()


@pytest.mark.parametrize("in_place", [False, True])
def test_reset_numbering_cannot_overwrite_persisted_identity(
    book, order_saver, state_saver, in_place
):
    original = trade(perm_id=111)
    book.save_order(order_info(original))
    book.apply_fill(original, fill(original))
    replacement = original if in_place else trade(perm_id=222)
    replacement.order.permId = 222
    with pytest.raises(ValueError, match="identify different orders"):
        book.rebind_trade(replacement)
    with pytest.raises(ValueError, match="identify different orders"):
        book.save_order(order_info(replacement))
    restored = Book(
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
        restore=True,
    )
    assert restored.orders.by_id(1).permId == 111
    assert restored.positions.filled_quantity(original.contract) == 1


async def test_blotter_filters_placeholder_and_foreign_fill_from_all_calculations(
    controller_runtime, caplog
):
    runtime, controller, _ = controller_runtime
    blotter = Blotter(save_immediately=False, saver=Mock())
    current = trade(quantity=1)
    own = fill(current)
    foreign = fill(trade(perm_id=999), exec_id="foreign", quantity=100)
    empty = ibi.Fill(
        current.contract, ibi.Execution(), ibi.CommissionReport(), own.time
    )
    current.fills = [own, foreign, empty]
    current.orderStatus.status = ibi.OrderStatus.Filled
    current.orderStatus.avgFillPrice = 999  # Also untrustworthy after contamination.
    runtime.book.blotter = blotter
    runtime.book.save_order(order_info(current))
    for item in current.fills:
        controller.onExecDetailsEvent(current, item)
    row = blotter.blotter[0]
    assert row["amount"] == 1
    assert row["commission"] == 1
    assert row["price"] == own.execution.price
    assert len(row["fills"]) == 1
    assert len(row["trade"]["Trade"]["fills"]) == 3
    assert "foreign execution" in caplog.text
    assert "empty execution" in caplog.text


@pytest.mark.parametrize("include_aggregate", [False, True])
async def test_bag_waits_for_each_leg_commission_and_ignores_empty_aggregate_report(
    include_aggregate,
    controller_runtime,
):
    runtime, controller, _ = controller_runtime
    blotter = Blotter(save_immediately=False, saver=Mock())
    current = trade(quantity=1)
    aggregate = fill(current, quantity=1)
    bag = ibi.Bag(
        symbol="ES",
        comboLegs=[
            ibi.ComboLeg(conId=1, ratio=1, action="BUY"),
            ibi.ComboLeg(conId=2, ratio=1, action="SELL"),
        ],
    )
    current.contract = bag
    aggregate = aggregate._replace(
        contract=bag, commissionReport=ibi.CommissionReport()
    )
    first = fill(trade(con_id=1), exec_id="leg-1")
    second = fill(trade(con_id=2), exec_id="leg-2")
    second.execution.side = "SLD"
    second.commissionReport.execId = ""
    current.orderStatus.status = ibi.OrderStatus.Filled
    current.fills = [aggregate, first] if include_aggregate else [first]
    runtime.book.blotter = blotter
    runtime.book.save_order(
        order_info(
            current,
            role="ROLL",
            signal_key=None,
            params={"old_contract": second.contract, "new_contract": first.contract},
        )
    )
    for item in current.fills:
        controller.onExecDetailsEvent(current, item)
    assert blotter.blotter == []  # Second leg has not arrived at all.
    current.fills.append(second)
    controller.onExecDetailsEvent(current, second)
    assert blotter.blotter == []  # Second execution exists, but has no commission.
    second.commissionReport.execId = "leg-2"
    controller.onCommissionReport(current, second, second.commissionReport)
    assert len(blotter.blotter) == 1
    assert blotter.blotter[0]["amount"] == 1
    assert blotter.blotter[0]["commission"] == 2


async def test_foreign_commission_cannot_modify_normalized_evidence(
    controller_runtime, caplog
):
    runtime, controller, _ = controller_runtime
    current = trade()
    runtime.book.save_order(order_info(current))
    own = execution(controller, current, "shared-id")
    foreign = fill(trade(perm_id=999), exec_id="shared-id")
    controller.onCommissionReport(current, foreign, foreign.commissionReport)
    assert runtime.book.orders.by_id(1).fills[0].commission_report is None
    assert not own.commissionReport.execId
    assert "foreign execution" in caplog.text


async def test_ambiguous_manual_close_does_not_guess_a_signal(controller_runtime):
    runtime, controller, trader = controller_runtime
    current = trade(order_id=-1, perm_id=999, side="SELL", quantity=2)
    for signal_key in ("alpha", "beta"):
        runtime.book._update_signal_state(
            signal_execution_state(
                signal_key=signal_key,
                execution_model_name="brackets",
                contract=current.contract,
                filled_quantity=1,
                target_quantity=1,
            )
        )
    controller._broker_account = "test"
    item = fill(current, quantity=2)
    item.execution.acctNumber = "test"
    controller.onExecDetailsEvent(current, item)
    assert controller._trading_disabled
    assert runtime.book.safety.review_reason
    assert runtime.book.orders.by_id(-1) is None
    assert trader.cancelled == []
    for signal_key in ("alpha", "beta"):
        assert runtime.book.positions._for_signal(signal_key).filled_quantity == 1
        assert runtime.book.targets.for_signal(signal_key).target_quantity == 1


@pytest.mark.parametrize("fail_enqueue", [True, False])
async def test_blotter_never_reads_or_retains_live_rows(
    controller_runtime, monkeypatch, fail_enqueue
):
    runtime, controller, _ = controller_runtime
    saver = Mock()
    saver.read.side_effect = AssertionError("live blotter read")
    runtime.book.blotter = blotter = Blotter(saver=saver)
    offer = Mock(side_effect=RuntimeError("optional output failed"))
    if fail_enqueue:
        monkeypatch.setattr(blotter._queue, "enqueue", offer)
    else:
        saver.save = offer
    current = trade(quantity=1)
    info = runtime.book.save_order(order_info(current))
    current.orderStatus.status = ibi.OrderStatus.Filled
    item = fill(current)
    runtime.ib.execDetailsEvent.emit(current, item)
    controller.onOrderStatusEvent(current)
    controller.onCommissionReport(current, item, item.commissionReport)
    if not fail_enqueue:
        assert await wait_for_condition(lambda: offer.called)
    await blotter._queue.close()
    saver.read.assert_not_called()
    offer.assert_called_once()
    assert not blotter.blotter
    assert not controller._trading_disabled
    assert info.fills[0].commission_report == item.commissionReport
    assert runtime.book.positions.filled_quantity(current.contract) == 1


@pytest.mark.parametrize(
    "terminal", [ibi.OrderStatus.Filled, ibi.OrderStatus.Cancelled]
)
async def test_successive_snapshots_retain_partial_final_and_commission_evidence(
    controller_runtime, order_saver, state_saver, terminal
):
    runtime, controller, _ = controller_runtime
    current = trade()
    runtime.book.save_order(order_info(current))
    snapshots = [deepcopy(order_saver.read({})[0])]
    current.orderStatus.status = ibi.OrderStatus.PreSubmitted
    controller.onOrderStatusEvent(current)
    snapshots.append(deepcopy(order_saver.read({})[0]))
    first = execution(controller, current, "first")
    current.orderStatus.filled = 1
    current.orderStatus.remaining = 1
    controller.onOrderStatusEvent(current)
    snapshots.append(deepcopy(order_saver.read({})[0]))
    recovered = Book(
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
        restore=True,
    )
    assert recovered.positions.filled_quantity(current.contract) == 1
    runtime.book = recovered
    recovered.on_persistence_failure(controller.disable_trading)
    assert not recovered.apply_fill(current, first)
    if terminal == ibi.OrderStatus.Filled:
        execution(controller, current, "second")
        current.orderStatus.filled = 2
        current.orderStatus.remaining = 0
    current.orderStatus.status = terminal
    controller.onOrderStatusEvent(current)
    for item in current.fills:
        controller.onCommissionReport(
            current,
            item,
            ibi.CommissionReport(execId=item.execution.execId, commission=1.25),
        )
    snapshots.append(deepcopy(order_saver.read({})[0]))
    orders = [OrderInfo.decode(snapshot) for snapshot in snapshots]
    assert [item.trade.orderStatus.status for item in orders] == [
        ibi.OrderStatus.Submitted,
        ibi.OrderStatus.PreSubmitted,
        ibi.OrderStatus.PreSubmitted,
        terminal,
    ]
    assert [len(item.fills) for item in orders] == [0, 0, 1, len(current.fills)]
    assert len(orders[-1].trade.fills) == len(current.fills)
    assert all(
        record.commission_report.commission == 1.25 for record in orders[-1].fills
    )


@pytest.mark.parametrize("quantity", [1, 2])
async def test_manual_full_close_clears_target_but_partial_close_does_not(
    controller_runtime, order_saver, state_saver, quantity
):
    runtime, controller, trader = controller_runtime
    current = trade(order_id=-1, perm_id=999, side="SELL", quantity=quantity)
    runtime.book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=current.contract,
            filled_quantity=2,
            target_quantity=2,
            position_id="position-1",
            protection_inputs={"atr": 5},
        )
    )
    protective = trade(order_id=2, perm_id=102, side="SELL")
    runtime.book.save_order(order_info(protective, role="STOP_LOSS"))
    controller._broker_account = "test"
    item = fill(current, quantity=quantity)
    item.execution.acctNumber = "test"
    controller.onExecDetailsEvent(current, item)
    state = runtime.book.positions._for_signal("alpha")
    if quantity == 1:
        assert controller._trading_disabled
        assert state.filled_quantity == 2
        assert state.target_quantity == 2
        assert trader.cancelled == []
        return
    assert not controller._trading_disabled
    assert state.filled_quantity == state.target_quantity == 0
    assert state.position_id is None
    assert state.protection_inputs == {}
    assert trader.cancelled == []
    await asyncio.sleep(0)
    assert trader.cancelled == [protective]
    runtime.book = Book(
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
        restore=True,
    )
    controller.onExecDetailsEvent(current, item)
    assert runtime.book.positions._for_signal("alpha").target_quantity == 0
    assert runtime.book.positions.filled_quantity(current.contract) == 0


@pytest.mark.parametrize("completed", [False, True])
def test_nq_zero_id_recovery_keeps_execution_ids(
    book, order_saver, state_saver, completed
):
    original = trade(order_id=81586, perm_id=1429084320, quantity=1)
    original.contract.symbol = "NQ"
    original.order.clientId = 4
    original.order.orderRef = "saved"
    book.save_order(order_info(original, signal_key=None))
    terminal = completed_order(original, "Filled")
    terminal.order.totalQuantity = 0
    terminal.order.orderRef = ""
    item = fill(terminal)
    item.execution.clientId = 4
    expected = deepcopy(item.execution)
    broker = Mock(spec=ibi.IB)
    broker.trades.return_value = [] if completed else [terminal]
    broker.openTrades.return_value = []
    broker.fills.return_value = [item]
    sync = OrderSync(broker, book).run()
    if completed:
        sync.resolve_completed_trades([terminal])
    assert sync.done == [terminal]
    assert sync.recovered_fills
    assert book.orders.by_id(81586) is None
    restored = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    assert not OrderSync(broker, restored).run().recovered_fills
    assert restored.orders.by_id(81586) is None
    info = OrderInfo.decode(order_saver.read({"orderId": 81586})[0])
    assert info.terminated
    assert info.orderId == 81586 and info.permId == original.order.permId
    assert info.orderRef == "saved"
    assert (
        (terminal.order.orderId, terminal.order.totalQuantity, terminal.order.orderRef)
        == (
            info.trade.order.orderId,
            info.trade.order.totalQuantity,
            info.trade.order.orderRef,
        )
        == (0, 0, "")
    )
    assert [record.execution for record in info.fills] == [expected]
    assert restored.positions.filled_quantity(original.contract) == 1


@pytest.mark.parametrize("completed", [False, True])
@pytest.mark.parametrize(
    "field,value",
    [("orderId", 2), ("permId", 202), ("orderRef", "other")],
)
def test_sync_conflict_leaves_cached_and_saved_trades_untouched(
    book, completed, field, value
):
    original = trade()
    original.order.orderRef = "saved"
    info = book.save_order(order_info(original))
    candidate = deepcopy(original)
    candidate.orderStatus.status = "Cancelled"
    setattr(candidate.order, field, value)
    candidate.fills.append(fill(candidate))
    fills = candidate.fills
    broker = Mock(spec=ibi.IB)
    broker.trades.return_value = [original if completed else candidate]
    broker.openTrades.return_value = broker.fills.return_value = []
    with pytest.raises(ValueError, match=field):
        sync = OrderSync(broker, book).run()
        sync.resolve_completed_trades([candidate])
    assert info.trade is original
    assert not info.fills
    assert candidate.fills is fills
    assert getattr(candidate.order, field) == value


@pytest.mark.parametrize("recover", [False, True])
async def test_fee_first_survives_restart_without_implying_quantity(
    controller_runtime, order_saver, state_saver, recover
):
    runtime, controller, _ = controller_runtime
    current = trade(quantity=1)
    info = runtime.book.save_order(order_info(current))
    item = fill(current)._replace(commissionReport=ibi.CommissionReport())
    report = ibi.CommissionReport(
        execId=item.execution.execId, commission=0, currency="USD"
    )
    runtime.ib.commissionReportEvent.emit(current, item, report)
    assert info.pending_commissions[report.execId].commission_report == report
    revision = order_saver.read({})[0]["revision"]
    runtime.ib.commissionReportEvent.emit(current, item, report)
    assert order_saver.read({})[0]["revision"] == revision
    report.commission = 99
    runtime.book = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    info = runtime.book.orders.by_id(1)
    assert not info.fills and not runtime.book.positions.by_contract()
    assert info.pending_commissions["exec-1"].commission_report.commission == 0
    current = info.trade
    if recover:
        current.orderStatus.status = ibi.OrderStatus.Filled
        runtime.book.recover_terminal_executions(info, [item])
    else:
        runtime.ib.execDetailsEvent.emit(current, item)
        current.orderStatus.status = ibi.OrderStatus.Filled
        runtime.ib.orderStatusEvent.emit(current)
    assert not info.pending_commissions
    assert runtime.book.positions.filled_quantity(current.contract) == 1
    saved = OrderInfo.decode(order_saver.read({})[0])
    assert not saved.pending_commissions
    assert saved.fills[0].commission_report.commission == 0
    assert saved.report_ready_at is not None
    assert runtime.book.blotter is None


@pytest.mark.parametrize("event", ["execDetailsEvent", "commissionReportEvent"])
@pytest.mark.parametrize("conflict", ["account", "price", "identity"])
async def test_conflict_disables_trading_before_rebind(
    controller_runtime, event, conflict
):
    runtime, controller, _ = controller_runtime
    current = trade()
    controller._broker_account = "one"
    info = runtime.book.save_order(order_info(current))
    item = fill(current)._replace(commissionReport=ibi.CommissionReport())
    runtime.ib.execDetailsEvent.emit(current, item)
    rebound = deepcopy(current)
    if conflict == "price":
        item.execution.price += 1
    elif conflict == "account":
        item.execution.acctNumber = "other"
    else:
        rebound.order.permId += 1
    args = [rebound, item]
    if event == "commissionReportEvent":
        args.append(ibi.CommissionReport(execId=item.execution.execId, commission=3))
    getattr(runtime.ib, event).emit(*args)
    assert controller._trading_disabled
    assert info.trade is current
    assert info.fills[0].commission_report is None
    assert info.fills[0].execution.price == 5000
    assert runtime.book.positions.filled_quantity(current.contract) == 1


async def test_report_round_trip_and_detached_row(
    controller_runtime, monkeypatch, order_saver, tmp_path
):
    runtime, controller, _ = controller_runtime
    ready = datetime(2026, 6, 1, 13, 30, 12, 123456, tzinfo=timezone.utc)
    monkeypatch.setattr("haymaker.book.orders.utc_now", lambda: ready)
    blotter = reporting(runtime)
    current = trade(quantity=3)
    current.order = ibi.LimitOrder("BUY", 3, 5005, orderId=1, permId=101, auxPrice=0)
    current.log.append(ibi.TradeLogEntry(ready, "Submitted", "test"))
    info = runtime.book.save_order(
        order_info(current, params={"metadata": {"levels": [1, 2]}})
    )
    first = fill(current, quantity=2)
    last = fill(current, exec_id="last")
    last.execution.price += 3
    for item in (first, last):
        current.fills.append(item)
        runtime.ib.execDetailsEvent.emit(current, item)
    assert not blotter.blotter
    current.fills[:] = [last]
    current.orderStatus.status = ibi.OrderStatus.Filled
    runtime.ib.orderStatusEvent.emit(current)
    (row,) = blotter.blotter
    saved = OrderInfo.decode(order_saver.read({})[0])
    assert row["local_time"] == ready.astimezone().replace(tzinfo=None)
    assert row["sys_time"] == ready
    assert row["last_fill_time"] == last.time
    assert row["amount"] == 3 and row["price"] == 5001
    assert row["commission"] == 2 and row["realizedPNL"] == 4
    assert row["order_price"] == 5005
    assert len(row["fills"]) == 2
    diagnostic = row["trade"]["Trade"]
    assert len(diagnostic["fills"]) == 1
    assert "LimitOrder" in diagnostic["order"]
    assert isinstance(current.order, ibi.LimitOrder)
    info.params["metadata"]["levels"].clear()
    last.execution.price = 0
    current.log.clear()
    current.order.lmtPrice = 0
    controller.check_commission_completion(saved)
    assert len(blotter.blotter) == 1
    saver = CsvSaver("reports", base_directory=str(tmp_path), use_timestamp=False)
    offline = Blotter(save_immediately=False, saver=saver)
    offline.log_trade(saved)
    assert {k: v for k, v in offline.blotter[0].items() if k != "trade"} == {
        k: v for k, v in row.items() if k != "trade"
    }
    offline.save_many()
    assert saver.read("reports")[0]["perm_id"] == str(saved.permId)


async def test_duplicate_execution_can_add_a_fee_without_moving_quantity(
    controller_runtime, order_saver
):
    runtime, controller, _ = controller_runtime
    current = trade(quantity=1)
    info = runtime.book.save_order(order_info(current))
    item = execution(controller, current, "once")
    current.orderStatus.status = ibi.OrderStatus.Filled
    runtime.ib.orderStatusEvent.emit(current)
    assert controller.outstanding_commissions()[0] == 1
    item.commissionReport.execId = "once"
    runtime.ib.execDetailsEvent.emit(current, item)
    assert controller.outstanding_commissions() == (0, 0)
    assert runtime.book.orders.by_id(current.order.orderId) is None
    saved = order_saver.read({})[0]
    assert OrderInfo.decode(saved).fills[0].commission_report == item.commissionReport
    runtime.ib.execDetailsEvent.emit(current, item)
    assert order_saver.read({})[0]["revision"] == saved["revision"]
    assert len(info.fills) == 1
    assert runtime.book.positions.filled_quantity(current.contract) == 1


@pytest.mark.parametrize(
    "problem", ["account", "side", "cross", "position", "adjustment", "offset"]
)
async def test_manual_close_rejects_unverified_exposure(controller_runtime, problem):
    runtime, controller, trader = controller_runtime
    controller.position_mismatch_policy = "correct"
    controller._broker_account = "test"
    current = trade(
        order_id=-1, perm_id=999, side="SELL", quantity=3 if problem == "cross" else 2
    )
    runtime.book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=current.contract,
            filled_quantity=3 if problem == "offset" else 2,
            target_quantity=2,
            position_id=None if problem == "position" else "position-1",
        )
    )
    if problem == "offset":
        runtime.book._update_signal_state(
            signal_execution_state(
                signal_key="beta",
                execution_model_name="brackets",
                contract=current.contract,
                filled_quantity=-1,
                target_quantity=-1,
                position_id="position-2",
            )
        )
    if problem == "adjustment":
        runtime.book.save_order(
            order_info(trade(order_id=2, side="SELL"), role="CLOSE")
        )
    item = fill(current, quantity=2)
    item.execution.acctNumber = "other" if problem == "account" else "test"
    if problem == "side":
        item.execution.side = "BOT"
    runtime.ib.execDetailsEvent.emit(current, item)
    assert controller._trading_disabled
    assert runtime.book.safety.review_reason
    assert runtime.book.positions.filled_quantity(current.contract) == 2
    assert runtime.book.targets.for_signal("alpha").target_quantity == 2
    assert not trader.cancelled


@pytest.mark.parametrize("source", ["status", "cache", "history"])
@pytest.mark.parametrize("returned", [0, 1, 2])
async def test_resident_offsetting_gaps_share_one_refresh(
    controller_runtime, monkeypatch, order_saver, state_saver, returned, source
):
    runtime, controller, _ = controller_runtime
    session = []
    executions = []
    cache = []
    for key, side in enumerate(("BUY", "SELL"), 1):
        saved = trade(order_id=key, side=side, quantity=3)
        runtime.book.save_order(order_info(saved, signal_key=None))
        if source == "status":
            # Crash after saving the cancellation but before its termination marker.
            saved.orderStatus.status = "Cancelled"
            row = order_saver.store["orders"][key]
            row.update(
                order_info(
                    saved, signal_key=None, contract_spec_key=row["contract_spec_key"]
                ).encode()
            )
            observed = deepcopy(saved)
            observed.orderStatus.filled = 1
        else:
            observed = completed_order(saved, "Cancelled", 1)
            assert observed.orderStatus.filled == 0
        session.append(observed)
        executions.append(fill(observed, exec_id=str(key)))
    runtime.book = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    history = source == "history"
    set_broker_state(controller, monkeypatch, trades=() if history else tuple(session))
    ib = runtime.ib
    ib.reqCompletedOrdersAsync.return_value = session
    monkeypatch.setattr(ib, "fills", lambda: cache)
    reads = []

    async def positions():
        accounted = sorted(row["orderId"] for row in order_saver.read() if row["fills"])
        reads.append((ib.reqExecutionsAsync.await_count, accounted))
        return []

    monkeypatch.setattr(ib, "reqPositionsAsync", AsyncMock(side_effect=positions))
    controller.sync_resync_delay = 0
    controller.sync_max_attempts = 1 if returned == 2 else 3

    async def refresh():
        assert all(not info.fills for info in runtime.book.orders.query())
        for observed in session:
            observed.orderStatus.filled = 0
            observed.order.filledQuantity = 0
        response = executions[:returned]
        if not history:
            cache.extend(response)
        return response

    ib.reqExecutionsAsync.side_effect = refresh
    assert await controller.sync() is (
        SyncOutcome.OK if returned == 2 else SyncOutcome.FAILED
    )
    ib.reqExecutionsAsync.assert_awaited_once_with()
    assert ib.reqCompletedOrdersAsync.await_count == int(history)
    assert 2 <= len(reads) <= 3
    assert reads[0] == (0, [])
    assert reads[-1] == (1, list(range(1, returned + 1)))
    restored = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    for book in (runtime.book, restored):
        assert [info.orderId for info in book.orders.query()] == list(
            range(returned + 1, 3)
        )
        assert all(
            info.required_quantity == 1 and not info.fills
            for info in book.orders.query()
        )
        assert len(order_saver.read({"terminated": True})) == returned
        assert book.positions.filled_quantity(saved.contract) == int(returned == 1)
    if returned == 2:
        before = runtime.book.mutation_number
        assert await controller.sync() is SyncOutcome.OK
        assert runtime.book.mutation_number == before
        ib.reqExecutionsAsync.assert_awaited_once_with()


@pytest.mark.parametrize("second", [False, True])
async def test_cancelled_bag_requires_balanced_leg_ratios(
    controller_runtime, monkeypatch, second, order_saver, state_saver
):
    runtime, controller, _ = controller_runtime
    current = trade()
    current.contract = ibi.Bag(
        comboLegs=[
            ibi.ComboLeg(conId=1, ratio=2, action="BUY"),
            ibi.ComboLeg(conId=2, ratio=1, action="SELL"),
        ]
    )
    current.orderStatus.status = "Cancelled"
    order_saver.save(
        {
            **order_info(current, signal_key=None, role="LIQUIDATION").encode(),
            "revision": "prior",
        }
    )
    runtime.book.publish_identity(account="test")
    runtime.book = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    info = runtime.book.orders.by_id(1)
    session = deepcopy(current)
    session.orderStatus.filled = 1
    cache = [fill(trade(), quantity=2)]
    set_broker_state(controller, monkeypatch, trades=(session,))
    monkeypatch.setattr(runtime.ib, "fills", lambda: cache)
    monkeypatch.setattr(runtime.ib, "reqPositionsAsync", AsyncMock(return_value=[]))
    controller.sync_resync_delay = 0

    async def refresh():
        session.orderStatus.filled = 0
        if second:
            cache.append(fill(trade(con_id=2, side="SELL"), exec_id="second"))
        return cache

    runtime.ib.reqExecutionsAsync.side_effect = refresh
    assert await controller.sync() is (SyncOutcome.OK if second else SyncOutcome.FAILED)
    assert info.required_quantity == 1
    assert len(info.fills) == 1 + second
    runtime.ib.reqExecutionsAsync.assert_awaited_once_with()


async def test_missing_stop_survives_retries_and_restore(
    controller_runtime, monkeypatch, order_saver, state_saver
):
    runtime, controller, trader = controller_runtime
    stops = []
    for key, signal in [(81114, "slow"), (81482, "fast")]:
        stop = trade(order_id=key, quantity=5)
        stop.contract.symbol = "MBT"
        stop.contract.localSymbol = "MBTZ6"
        runtime.book._update_signal_state(
            signal_execution_state(
                signal_key=signal,
                execution_model_name="brackets",
                contract=stop.contract,
                filled_quantity=-5,
                target_quantity=-5,
                position_id=signal,
            )
        )
        runtime.book.save_order(
            order_info(stop, role="STOP_LOSS", signal_key=signal, position_id=signal)
        )
        stops.append(stop)
    positions = [ibi.Position("test", stop.contract, -5, 100)]
    set_broker_state(
        controller, monkeypatch, open_trades=(stops[0],), positions=tuple(positions)
    )
    monkeypatch.setattr(
        runtime.ib, "reqPositionsAsync", AsyncMock(return_value=positions)
    )
    controller.position_mismatch_policy = "correct"
    controller.sync_resync_delay = 0

    async def refresh():
        assert not controller._trading_disabled
        assert (
            controller.trade(
                stop.contract,
                ibi.StopOrder("BUY", 5, 50000),
                role="STOP_LOSS",
                signal_key="fast",
                position_id="fast",
                execution_model_name="brackets",
            )
            is None
        )
        return []

    runtime.ib.reqExecutionsAsync.side_effect = refresh
    controller.verify_broker_account(tuple(runtime.ib.positions()))
    before = runtime.book.mutation_number
    assert await controller.sync() is SyncOutcome.FAILED
    assert runtime.book.mutation_number == before + 1
    runtime.ib.reqCompletedOrdersAsync.assert_awaited_once_with(apiOnly=False)
    runtime.ib.reqExecutionsAsync.assert_awaited_once_with()
    assert not trader.trades and not trader.cancelled
    restored = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    for book in (runtime.book, restored):
        info = book.orders.by_id(81482)
        assert info.active and not info.fills
        assert info.discrepancy == runtime.book.orders.by_id(81482).discrepancy
        assert info.discrepancy["signal_key"] == "fast"
        assert info.discrepancy["surviving_exit_ids"] == [81114]
        assert info.discrepancy["book_quantity"] == -10
        assert info.discrepancy["broker_quantity"] == -5
        assert book.orders.by_id(81114).active
        assert book.positions.filled_quantity(stop.contract) == -10


@pytest.mark.parametrize("during", ["positions", "completed", "executions", "brackets"])
async def test_live_fill_invalidates_snapshot(controller_runtime, monkeypatch, during):
    runtime, controller, _ = controller_runtime
    current = trade(quantity=1)
    if during == "executions":
        current.orderStatus.status = "Filled"
    info = runtime.book.save_order(order_info(current, signal_key=None))
    controller.sync_resync_delay = 0
    ib = runtime.ib
    positions = []
    set_broker_state(controller, monkeypatch)
    monkeypatch.setattr(ib, "positions", lambda: positions.copy())
    monkeypatch.setattr(
        ib,
        "openTrades",
        lambda: [current] if during == "brackets" and current.isActive() else [],
    )

    def deliver():
        current.orderStatus.status = "Filled"
        positions.append(ibi.Position("test", current.contract, 1, 100))
        ib.execDetailsEvent.emit(current, fill(current))

    async def requested():
        snapshot = positions.copy()
        if during == "positions" and not info.fills:
            deliver()
        return snapshot

    async def history(**kwargs):
        deliver()
        return []

    async def brackets(_controller):
        if not info.fills:
            deliver()
        return True

    monkeypatch.setattr(ib, "reqPositionsAsync", AsyncMock(side_effect=requested))
    if during == "completed":
        ib.reqCompletedOrdersAsync.side_effect = history
    if during == "executions":
        ib.reqExecutionsAsync.side_effect = history
    if during == "brackets":
        monkeypatch.setattr(
            "haymaker.controller.sync_coordinator.sync_brackets",
            brackets,
        )
    assert await controller.sync() is SyncOutcome.OK
    assert ib.reqPositionsAsync.await_count == 2
    assert len(info.fills) == 1
    assert runtime.book.positions.filled_quantity(current.contract) == 1


@pytest.mark.parametrize("failure", ["timeout", "account", "disconnect", "disabled"])
async def test_refresh_cannot_return_stale_success(
    controller_runtime, monkeypatch, failure
):
    runtime, controller, _ = controller_runtime
    current = trade(quantity=1)
    current.orderStatus.status = "Filled"
    info = runtime.book.save_order(order_info(current, signal_key=None))
    ib = runtime.ib
    set_broker_state(controller, monkeypatch)
    monkeypatch.setattr(ib, "managedAccounts", lambda: ["test"])
    monkeypatch.setattr(ib, "reqPositionsAsync", AsyncMock(return_value=[]))
    controller.sync_max_attempts = 1

    async def refresh():
        if failure == "timeout":
            raise asyncio.TimeoutError
        if failure == "account":
            item = fill(current)
            item.execution.acctNumber = "other"
            return [item]
        if failure == "disconnect":
            monkeypatch.setattr(ib, "isConnected", lambda: False)
        else:
            controller.disable_trading("test")
        return []

    ib.reqExecutionsAsync.side_effect = refresh
    assert await controller.sync() is (
        SyncOutcome.ABORTED if failure == "timeout" else SyncOutcome.FAILED
    )
    assert bool(runtime.restart_requests) == (failure == "timeout")
    assert not controller.broker_ready and not info.fills


async def test_coalesced_recovery_and_periodic_sync_are_write_free(
    controller_runtime, monkeypatch
):
    runtime, controller, _ = controller_runtime
    current = trade()
    runtime.book.save_order(order_info(current))
    set_broker_state(controller, monkeypatch, open_trades=(current,))
    monkeypatch.setattr(runtime.ib, "reqPositionsAsync", AsyncMock(return_value=[]))
    before = runtime.book.mutation_number
    assert await controller.sync() is SyncOutcome.OK
    controller.request_reconciliation()
    controller.request_reconciliation()
    await controller._extra_sync
    assert runtime.ib.reqPositionsAsync.await_count == 2
    runtime.ib.reqExecutionsAsync.assert_not_called()
    assert runtime.book.mutation_number == before


@pytest.mark.parametrize("completed", [True, False])
async def test_sync_zero_id_then_fee_only_wait(
    controller_runtime, monkeypatch, completed
):
    runtime, controller, _ = controller_runtime
    saved = trade(order_id=81586, perm_id=1429084320, quantity=1)
    saved.contract.symbol = "NQ"
    info = runtime.book.save_order(order_info(saved, signal_key=None))
    terminal = completed_order(saved, "Filled")
    item = fill(terminal)._replace(commissionReport=ibi.CommissionReport())
    positions = [ibi.Position("test", saved.contract, 1, 100)]
    set_broker_state(
        controller,
        monkeypatch,
        positions=tuple(positions),
        trades=() if completed else (terminal,),
        fills=(item,),
    )
    ib = runtime.ib
    monkeypatch.setattr(ib, "reqPositionsAsync", AsyncMock(return_value=positions))
    ib.reqCompletedOrdersAsync.return_value = [terminal]
    controller.sync_resync_delay = 0
    assert await controller.sync() is SyncOutcome.OK
    assert ib.reqCompletedOrdersAsync.await_count == int(completed)
    assert info.orderId == 81586 and info.fills[0].execution.orderId == 0
    assert info.required_quantity == 1
    assert controller.outstanding_commissions()[0] == 1
    before = runtime.book.mutation_number
    assert await controller.sync() is SyncOutcome.OK
    assert runtime.book.mutation_number == before
    item.commissionReport.execId = item.execution.execId
    monkeypatch.setattr(ib, "fills", lambda: [item])
    assert await controller.sync() is SyncOutcome.OK
    assert controller.outstanding_commissions() == (0, 0)
    assert runtime.book.orders.by_id(info.orderId) is None
    assert runtime.book.positions.filled_quantity(saved.contract) == 1
    assert len(info.fills) == 1
    ib.reqExecutionsAsync.assert_not_called()


async def test_retired_offsets_never_reopen_on_sync(
    controller_runtime, order_saver, state_saver, monkeypatch
):
    runtime, controller, _ = controller_runtime
    session = []
    for key, side in enumerate(("BUY", "SELL"), 1):
        saved = trade(order_id=key, side=side)
        saved.orderStatus.status = "Cancelled"
        runtime.book.save_order(order_info(saved, signal_key=None))
        saved.orderStatus.filled = 1
        saved.fills.append(fill(saved, exec_id=str(key)))
        session.append(saved)
    assert not runtime.book.orders.query()
    read = order_saver.read

    def filtered(query):
        assert query == {"terminated": False}
        return read(query)

    monkeypatch.setattr(order_saver, "read", filtered)
    runtime.book = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    for saver in (order_saver, state_saver):
        monkeypatch.setattr(
            saver, "read", Mock(side_effect=AssertionError("runtime read"))
        )
    set_broker_state(
        controller,
        monkeypatch,
        trades=tuple(session),
        fills=tuple(t.fills[0] for t in session),
    )
    monkeypatch.setattr(runtime.ib, "reqPositionsAsync", AsyncMock(return_value=[]))
    for _ in range(2):
        assert await controller.sync() is SyncOutcome.OK
        assert not runtime.book.orders.query()
    runtime.ib.reqExecutionsAsync.assert_not_awaited()
    controller.onCommissionReport(
        session[0], session[0].fills[0], session[0].fills[0].commissionReport
    )
    assert not controller._trading_disabled
    controller.onExecDetailsEvent(session[0], session[0].fills[0])
    assert controller._trading_disabled and runtime.book.safety.review_reason
    assert not runtime.book.orders.query()
    assert len(read({"terminated": True})) == 2


@pytest.mark.parametrize("invalid", [-1, 4, float("inf"), float("nan")])
def test_invalid_completed_quantity_rejected(invalid):
    with pytest.raises(ValueError):
        order_info(completed_order(trade(quantity=3), "Cancelled", invalid))


def test_unfilled_completed_cancellation_can_retire(book):
    saved = trade()
    book.save_order(order_info(saved))
    broker = Mock(spec=ibi.IB)
    broker.openTrades.return_value = broker.fills.return_value = []
    broker.trades.return_value = [completed_order(saved, "Cancelled")]
    assert not OrderSync(broker, book).run().is_error
    assert book.orders.by_id(saved.order.orderId) is None


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("status", ["Filled", "Cancelled"])
async def test_sparse_completed_client(controller_runtime, monkeypatch, cached, status):
    runtime, controller, _ = controller_runtime
    saved = trade(quantity=1 if status == "Filled" else 2)
    saved.order.clientId = 7
    saved.order.account = "test"
    info = runtime.book.save_order(order_info(saved, signal_key=None))
    wrapper = runtime.ib.wrapper

    def completed():
        wrapper._results["completedOrders"] = []
        order = deepcopy(saved.order)
        order.orderId = order.clientId = 0
        order.filledQuantity = 1
        wrapper.completedOrder(saved.contract, order, ibi.OrderState(status=status))
        return wrapper._results["completedOrders"][0]

    first = completed() if cached else None
    terminal = completed()
    item = fill(saved)._replace(commissionReport=ibi.CommissionReport())
    item.execution.clientId = 7
    if first:
        assert first is not terminal
        first.fills.append(item)
    else:
        terminal.fills.append(item)
    positions = [ibi.Position("test", saved.contract, 1, 100)]
    set_broker_state(
        controller,
        monkeypatch,
        positions=tuple(positions),
        trades=(first,) if first else (),
    )
    monkeypatch.setattr(runtime.ib.client, "clientId", 0, raising=False)
    monkeypatch.setattr(
        runtime.ib, "reqPositionsAsync", AsyncMock(return_value=positions)
    )
    runtime.ib.reqCompletedOrdersAsync.return_value = [terminal]
    controller.sync_resync_delay = 0
    assert await controller.sync() is SyncOutcome.OK
    assert runtime.ib.reqCompletedOrdersAsync.await_count == int(not cached)
    assert info.clientId == 7 and info.trade.order.clientId == 0
    assert runtime.book.orders.by_id(saved.order.orderId) is info
    assert runtime.book.orders.by_perm_id(saved.order.permId) is info
    assert [f.execution for f in info.fills] == [item.execution]
    assert info.required_quantity == 1
    assert runtime.book.positions.filled_quantity(saved.contract) == 1
    assert len(info.fills) == 1


@pytest.mark.parametrize("conflict", ["account", "orderRef"])
def test_cached_history_rejects_conflict(book, conflict):
    saved = trade()
    saved.order.clientId = 7
    saved.order.orderRef = "known"
    saved.order.account = "test"
    info = book.save_order(order_info(saved))
    first = completed_order(saved, "Cancelled")
    first.order.clientId = 0
    assert book.orders.match_trade(first) is info
    broker = ibi.IB()
    broker.wrapper.trades[first.order.permId] = first
    setattr(first.order, conflict, "other")
    with pytest.raises(ValueError):
        OrderSync(broker, book, "test")
    assert info.trade is saved
    assert first.order.clientId == first.order.orderId == 0


async def test_cached_history_fee_before_sync(
    controller_runtime, monkeypatch, order_saver
):
    runtime, controller, _ = controller_runtime
    saved = trade(quantity=1)
    saved.order.clientId = 7
    saved.order.account = "test"
    info = runtime.book.save_order(order_info(saved, signal_key=None))
    wrapper = runtime.ib.wrapper
    wrapper._results["completedOrders"] = []
    order = deepcopy(saved.order)
    order.orderId = order.clientId = 0
    order.filledQuantity = 1
    wrapper.completedOrder(saved.contract, order, ibi.OrderState(status="Filled"))
    terminal = wrapper._results["completedOrders"][0]
    execution = fill(saved).execution
    execution.clientId = 8
    execution.acctNumber = "test"
    wrapper.startReq(99)
    wrapper.execDetails(99, saved.contract, execution)
    wrapper.execDetailsEnd(99)
    wrapper.commissionReport(
        ibi.CommissionReport(execId=execution.execId, commission=2)
    )
    positions = [ibi.Position("test", saved.contract, 1, 100)]
    set_broker_state(
        controller,
        monkeypatch,
        positions=tuple(positions),
        trades=(terminal,),
        fills=tuple(terminal.fills),
    )
    monkeypatch.setattr(runtime.ib.client, "clientId", 0, raising=False)
    monkeypatch.setattr(
        runtime.ib, "reqPositionsAsync", AsyncMock(return_value=positions)
    )
    assert await controller.sync() is SyncOutcome.OK
    runtime.ib.reqCompletedOrdersAsync.assert_not_awaited()
    assert not controller._trading_disabled
    assert runtime.book.positions.filled_quantity(saved.contract) == 1
    assert info.terminated
    restored = OrderInfo.decode(order_saver.read({"orderId": 1})[0])
    (record,) = restored.fills
    assert (
        restored.clientId,
        restored.trade.order.clientId,
        record.execution.clientId,
    ) == (7, 0, 8)
    assert record.commission_report.commission == 2


@pytest.mark.parametrize("side", ["BUY", "SELL"])
@pytest.mark.parametrize("aggregate", [True, False])
def test_spread_price_is_new_minus_old(side, aggregate):
    current = trade(quantity=1)
    current.order.action = side
    current.contract = ibi.Bag(
        comboLegs=[
            ibi.ComboLeg(conId=1, ratio=1, action="BUY"),
            ibi.ComboLeg(conId=2, ratio=1, action="SELL"),
        ]
    )
    new = fill(trade(con_id=1), exec_id="new")
    old = fill(trade(con_id=2), exec_id="old")
    new.execution.side, old.execution.side = (
        ("BOT", "SLD") if side == "BUY" else ("SLD", "BOT")
    )
    new.execution.price = 98
    old.execution.price = 100
    current.fills = [new, old]
    if aggregate:
        combo = fill(current, exec_id="combo")
        combo.execution.price = -2.25
        current.fills.append(combo)
    info = order_info(
        current,
        fills=tuple(FillRecord.from_fill(current, item) for item in current.fills),
    )
    assert info.execution_totals() == (1, -2.25 if aggregate else -2)


async def test_clock_offset_after_reset(controller_runtime, caplog):
    runtime, controller, _ = controller_runtime
    current = trade()
    runtime.book.save_order(order_info(current))
    runtime.book.clear_state()
    item = fill(current)
    item.execution.time -= timedelta(hours=1)
    current.fills.append(item)
    with caplog.at_level("INFO"):
        controller.onExecDetailsEvent(current, item)
        controller.onExecDetailsEvent(current, item)
    assert caplog.text.count("at or before reset") == 1
    assert not controller._trading_disabled
    assert runtime.book.positions.filled_quantity(current.contract) == 1


@pytest.mark.parametrize("status_only", [False, True])
async def test_wrapper_pending_submission_and_acknowledgement(monkeypatch, status_only):
    from signal_execution_harness import PositionBroker

    ib = ibi.IB()
    ib.wrapper.clientId = 0
    monkeypatch.setattr(ib.client, "getReqId", lambda: 1)
    monkeypatch.setattr(ib.client, "placeOrder", Mock())
    simulated = PositionBroker()
    contract = trade().contract
    for broker in (ib, simulated):
        events = []
        broker.newOrderEvent += lambda t: events.append(
            ("new", t.orderStatus.status, t.order.permId)
        )
        broker.orderStatusEvent += lambda t: events.append(
            ("status", t.orderStatus.status, t.order.permId)
        )
        current = broker.placeOrder(contract, ibi.MarketOrder("BUY", 1))
        assert current.order.orderId == 1
        assert current.orderStatus.remaining == 0
        assert events == [("new", "PendingSubmit", 0)]
        if broker is ib:
            if not status_only:
                acknowledged = deepcopy(current.order)
                acknowledged.permId = 1001
                acknowledged.lmtPrice = 0
                ib.wrapper.openOrder(
                    1, contract, acknowledged, ibi.OrderState(status="Submitted")
                )
                assert current.order.lmtPrice == 0
            ib.wrapper.orderStatus(1, "Submitted", 0, 1, 0, 1001, 0, 0, 0, "")
        elif status_only:
            simulated.acknowledge(current, status_only=True)
        else:
            assert await wait_for_condition(
                lambda: current.orderStatus.status == "Submitted"
            )
        order_perm = 0 if status_only else 1001
        assert current.orderStatus.permId == 1001 and current.orderStatus.remaining == 1
        assert events == [
            ("new", "PendingSubmit", 0),
            ("status", "Submitted", order_perm),
        ]
        events.clear()
        broker.execDetailsEvent += lambda t, f: events.append(
            ("execution", t.orderStatus.status, len(t.fills))
        )
        current.fillEvent += lambda t, f: events.append(
            ("fill", t.orderStatus.status, len(t.fills))
        )
        current.statusEvent += lambda t: events.append(
            ("trade status", t.orderStatus.status, t.order.permId)
        )
        current.filledEvent += lambda t: events.append(
            ("filled", t.orderStatus.status, t.order.permId)
        )
        if broker is ib:
            execution = fill(current).execution
            execution.permId = 1001
            for _ in range(2):
                ib.wrapper.execDetails(-1, contract, execution)
            for _ in range(2):
                ib.wrapper.orderStatus(1, "Filled", 1, 0, 5000, 1001, 0, 5000, 0, "")
        else:
            item = simulated.execute(current, price=5000)
            simulated.execute(current, 1, price=5000, exec_id=item.execution.execId)
            simulated.report_status(current)
            simulated.report_status(current)
        assert events == [
            ("execution", "Submitted", 1),
            ("fill", "Submitted", 1),
            ("status", "Filled", order_perm),
            ("trade status", "Filled", order_perm),
            ("filled", "Filled", order_perm),
        ]
        assert not broker.openTrades()


@pytest.mark.parametrize("code", [201, 202])
async def test_wrapper_rejection_events(monkeypatch, code):
    from signal_execution_harness import PositionBroker

    ib = ibi.IB()
    ib.wrapper.clientId = 0
    monkeypatch.setattr(ib.client, "getReqId", lambda: 1)
    monkeypatch.setattr(ib.client, "placeOrder", Mock())
    simulated = PositionBroker()
    for broker in (ib, simulated):
        current = broker.placeOrder(trade().contract, ibi.MarketOrder("BUY", 1))
        if broker is ib:
            ib.wrapper.orderStatus(1, "Submitted", 0, 1, 0, 1001, 0, 0, 0, "")
        else:
            simulated.acknowledge(current)
        events = []
        broker.orderStatusEvent += lambda t: events.append(
            ("status", t.log[-1].errorCode)
        )
        current.statusEvent += lambda t: events.append("trade status")
        current.cancelledEvent += lambda t: events.append("cancelled")
        broker.errorEvent += lambda key, number, *args: events.append(
            ("error", key, number)
        )
        if broker is simulated and code == 201:
            simulated.reject(current)
        else:
            broker.wrapper.error(1, code, "rejected", "")
        if code == 201:
            assert events == [
                ("status", 201),
                "trade status",
                "cancelled",
                ("error", 1, 201),
            ]
            assert current.orderStatus.status == "Cancelled"
        else:
            assert events == [("error", 1, 202)]
            assert (
                current.orderStatus.status == "Submitted"
                and not current.log[-1].errorCode
            )


@pytest.mark.parametrize(
    "transmit, inactive",
    [(True, False), (False, False), (True, True)],
    ids=["True", "False", "inactive"],
)
async def test_local_cancellation_matches_ib(monkeypatch, transmit, inactive):
    from signal_execution_harness import PositionBroker

    ib = ibi.IB()
    ib.wrapper.clientId = 0
    monkeypatch.setattr(ib.client, "getReqId", lambda: 1)
    monkeypatch.setattr(ib.client, "placeOrder", Mock())
    monkeypatch.setattr(ib.client, "cancelOrder", Mock())
    simulated = PositionBroker()
    simulated.delay_cancellations = True
    for broker in (ib, simulated):
        current = broker.placeOrder(
            trade().contract, ibi.MarketOrder("BUY", 1, transmit=transmit)
        )
        if inactive:
            if broker is ib:
                ib.wrapper.orderStatus(1, "Inactive", 0, 1, 0, 1001, 0, 0, 0, "")
            else:
                simulated.acknowledge(current, "Inactive")
        assert broker.openTrades() == [current]
        events = []
        current.cancelEvent += lambda t: events.append("trade cancel")
        current.statusEvent += lambda t: events.append("trade status")
        broker.cancelOrderEvent += lambda t: events.append("ib cancel")
        broker.orderStatusEvent += lambda t: events.append("ib status")
        current.cancelledEvent += lambda t: events.append("cancelled")
        broker.cancelOrder(current.order)
        await asyncio.sleep(0)
        expected = ["trade cancel", "trade status", "ib cancel", "ib status"]
        if transmit and not inactive:
            assert broker.openTrades() == [current]
            assert current.orderStatus.status == "PendingCancel"
            assert events == expected
            if broker is ib:
                ib.wrapper.orderStatus(1, "Cancelled", 0, 1, 0, 1001, 0, 0, 0, "")
            else:
                simulated.confirm_cancel(current)
            expected.extend(["ib status", "trade status"])
        assert current.orderStatus.status == "Cancelled"
        assert events == [*expected, "cancelled"]
        assert not broker.openTrades()


async def test_wrapper_execution_request_updates_cache_without_live_events(monkeypatch):
    ib = ibi.IB()
    ib.wrapper.clientId = 0
    monkeypatch.setattr(ib.client, "getReqId", lambda: 1)
    monkeypatch.setattr(ib.client, "placeOrder", Mock())
    current = ib.placeOrder(trade().contract, ibi.MarketOrder("BUY", 2))
    item = fill(current)
    events = []
    ib.execDetailsEvent += lambda t, f: events.append(f)
    current.fillEvent += lambda t, f: events.append(f)
    for request in (2, 3):
        result = ib.wrapper.startReq(request)
        ib.wrapper.execDetails(request, item.contract, item.execution)
        ib.wrapper.execDetailsEnd(request)
        (received,) = await result
        assert received.execution == item.execution
        assert received.time == item.execution.time
        assert current.fills == ib.fills() == [received]
        assert not events
