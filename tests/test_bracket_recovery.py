"""Independent broker-boundary coverage for missed initial brackets."""

from runtime_helpers import replace_signal_state

import asyncio
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import Mock

import ib_insync as ibi
import pytest
from helpers import wait_for_condition
from signal_execution_harness import (
    PositionBroker,
    PositionSignalModel,
    observation,
    settle_events,
)

from haymaker.order_defaults import OrderDefaults
from haymaker.base import Pipe
from haymaker.book import Book, OrderInfo
from haymaker.blotter import Blotter
from haymaker.components import (
    AdjustableFixedTrailingStop,
    AdjustableTrailingFixedStop,
    AdjustableTrailingStop,
    TrailingStop,
    BinarySignalProcessor,
    BracketExecutionModel,
    FixedSizeAllocator,
    FixedStop,
    PortfolioWrapper,
    PositionTarget,
    SignalType,
    StandardOrderRole,
    TakeProfitAsStopMultiple,
    TargetIntent,
)
from haymaker.controller import Controller
from haymaker.controller.controller import SyncOutcome
from haymaker.controller.sync_brackets import BracketSync


@pytest.fixture
def auto_roll_futures():
    return False


@pytest.fixture
async def entry_path(atom_runtime_factory, request):
    """Build the complete signal execution pipeline with real Controller accounting."""
    broker = PositionBroker()
    runtime = atom_runtime_factory(ib=broker)
    controller = Controller(trader=runtime.trader)
    runtime.bind_controller(controller)
    contract = ibi.Future("ES", conId=101, exchange="CME", localSymbol="ESU6")
    runtime.contract_registry.details.data[contract] = Mock(
        minTick=0.25, is_open=Mock(return_value=True)
    )
    signal = PositionSignalModel("alpha", contract, SignalType.EVENT)
    defaults, options, *direction = getattr(request, "param", ({}, {}))
    runtime.order_defaults = OrderDefaults(stop=defaults, take_profit=defaults)
    model = BracketExecutionModel(
        "alpha",
        name="brackets",
        stop_order=options,
        take_profit_order=options,
        stop=FixedStop(2),
        take_profit=TakeProfitAsStopMultiple(2, 2),
    )
    pipe = Pipe(
        signal, BinarySignalProcessor(), PortfolioWrapper(FixedSizeAllocator(3)), model
    )
    signal.onData(observation(direction[0] if direction else 1))
    return runtime, broker, model, pipe


async def account_before_suspension(runtime, broker):
    """Stop after the entry write and before deferred bracket installation."""
    await broker.fill(broker.submitted[0], settle=False)
    runtime.controller.suspend_broker_work()


@pytest.fixture
def restart_entry(atom_runtime_factory, order_saver, state_saver, monkeypatch):
    """Restore a fresh graph, using executions rather than completed Trade history."""

    def restart(
        runtime,
        broker,
        *,
        save_async=False,
        stop=None,
        with_profit=True,
        cached_fills=None,
    ):
        """Detach all old model callbacks and restore the actual saved documents."""
        runtime.controller.suspend_broker_work()
        book = Book(
            auto_roll_futures=False,
            order_saver=order_saver,
            state_saver=state_saver,
            save_async=save_async,
            restore=True,
        )
        replacement = broker.restarted(cached_fills=cached_fills)
        monkeypatch.setattr(replacement, "isConnected", lambda: True)
        fresh = atom_runtime_factory(
            ib=replacement, book_=book, contract_registry=runtime.contract_registry
        )
        controller = Controller(
            trader=fresh.trader, missing_brackets="remove", sync_resync_delay=0
        )
        fresh.bind_controller(controller)
        model = BracketExecutionModel(
            "alpha",
            name="brackets",
            stop=stop or FixedStop(2),
            take_profit=TakeProfitAsStopMultiple(2, 2) if with_profit else None,
        )
        return fresh, replacement, controller, model

    return restart


@pytest.mark.parametrize("live_first_fill", [False, True])
async def test_offline_entry_recovers_weighted_price_before_remediation(
    entry_path, restart_entry, order_saver, state_saver, live_first_fill
):
    """Offline executions, persisted partial fills and repeated recovery share one path."""
    runtime, broker, _, _ = entry_path
    entry = broker.submitted[0]
    if live_first_fill:
        await broker.fill(entry, 2, price=100)
    else:
        broker.offline_fill(entry, 2, price=100)
    last = broker.offline_fill(entry, 1, price=103)
    assert len(broker.submitted) == 1
    assert len(entry.fills) == int(live_first_fill)
    assert broker.quantities[entry.contract] == 3
    order_saver.round_trip_bson()
    state_saver.round_trip_bson()
    # Earlier fills may have aged out of history but remain in Book.
    fresh, replacement, controller, model = restart_entry(
        runtime, broker, cached_fills=[last, last] if live_first_fill else None
    )
    assert await controller.run() is SyncOutcome.OK
    assert fresh.book.positions._for_signal("alpha").filled_quantity == 3
    assert len(replacement.submitted) == 3
    stop, take_profit = replacement.submitted[1:]
    assert stop.order.auxPrice == 91  # weighted entry 101 minus 2 * saved ATR 5
    assert take_profit.order.lmtPrice == 121
    assert stop.order.totalQuantity == take_profit.order.totalQuantity == 3
    assert stop.order.ocaGroup == take_profit.order.ocaGroup
    recovered = fresh.book.orders.by_id(1)
    assert fresh.book.protection.for_signal("alpha").entry_price == 101
    assert len(recovered.fills) == 2
    assert (
        recovered.position_id == fresh.book.positions._for_signal("alpha").position_id
    )
    assert fresh.book.blotter is None
    assert await controller.sync() is SyncOutcome.OK
    model.recover()
    model.ensure_brackets(recovered.trade)
    await settle_events()
    assert len(replacement.submitted) == 3


async def test_recover_after_fill_accounted_but_callback_missed(
    entry_path, restart_entry
):
    """Even an already terminal persisted entry is inspected without event replay."""
    runtime, broker, _, _ = entry_path
    await broker.fill(broker.submitted[0], price=103, settle=False)
    fresh, replacement, controller, _ = restart_entry(runtime, broker)
    assert await controller.run() is SyncOutcome.OK
    assert len(replacement.submitted) == 3
    assert replacement.submitted[1].order.auxPrice == 93
    assert fresh.book.positions._for_signal("alpha").filled_quantity == 3


async def test_fractional_execution_split_installs_full_stop(
    atom_runtime, controller, monkeypatch
):
    ib = controller.ib
    ib.wrapper.clientId = 0
    monkeypatch.setattr(ib.client, "placeOrder", Mock())
    monkeypatch.setattr(ib.client, "getReqId", Mock(side_effect=[1, 2]))
    stock = ibi.Stock("TEST", conId=789, exchange="SMART", currency="USD")
    atom_runtime.contract_registry.details.data[stock] = Mock(
        minTick=0.01, is_open=Mock(return_value=True)
    )
    model = BracketExecutionModel("alpha", name="brackets", stop=FixedStop(2))
    model.accept(
        PositionTarget(
            signal_key="alpha",
            contract=stock,
            target_quantity=0.3,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    wrapper = ib.wrapper
    wrapper.lastTime = datetime.now(timezone.utc)
    wrapper.orderStatus(1, "Submitted", 0, 0.3, 0, 101, 0, 0, 0, "")
    for shares, filled, remaining in [(0.1, 0.1, 0.2), (0.2, 0.3, 0)]:
        execution = ibi.Execution(
            orderId=1,
            permId=101,
            execId=str(filled),
            time=wrapper.lastTime,
            side="BOT",
            shares=shares,
            price=100,
        )
        wrapper.execDetails(-1, stock, execution)
        status = "Submitted" if remaining else "Filled"
        wrapper.orderStatus(1, status, filled, remaining, 100, 101, 0, 100, 0, "")
        await settle_events()
        assert atom_runtime.book.effective_quantity("alpha") == 0.3

    assert not controller._trading_disabled
    assert atom_runtime.book.positions.filled_quantity(stock) == 0.3
    assert atom_runtime.book.protection.for_signal("alpha").entry_price == 100
    _, stop = ib.trades()
    assert stop.order.orderType == "STP"
    assert stop.order.totalQuantity == 0.3
    assert stop.order.auxPrice == 90


async def test_live_duplicate_completion_uses_accounted_price(entry_path):
    """The normal path also ignores stale status prices and repeated callbacks."""
    runtime, broker, model, _ = entry_path
    entry = broker.submitted[0]
    await broker.fill(entry, 2, price=100)
    await broker.fill(entry, 1, price=103, settle=False)
    entry.orderStatus.avgFillPrice = 0
    broker.orderStatusEvent.emit(entry)
    broker.orderStatusEvent.emit(entry)
    await settle_events()
    assert len(broker.submitted) == 3
    assert broker.submitted[1].order.auxPrice == 91
    assert not runtime.controller._trading_disabled


@pytest.mark.parametrize("outcome", ["live", "restart", "unconfirmed"])
async def test_manual_close_stays_flat_until_new_target_after_restart(
    entry_path, restart_entry, outcome, monkeypatch
):
    """Cancel remaining brackets even when the stop already reduced the holding."""
    runtime, broker, model, _ = entry_path
    model.oca_type = 2
    await broker.fill(broker.submitted[0])
    stop, profit = broker.openTrades()
    await broker.fill(stop, 1)
    broker.apply_oca(stop, remaining={profit.order.orderId: 2})
    broker.deliver_oca(profit)
    held = stop.contract
    assert runtime.book.positions.filled_quantity(held) == broker.quantities[held] == 2
    manual = ibi.Trade(
        contract=held,
        order=ibi.MarketOrder("SELL", 2, orderId=-1, permId=9999),
        orderStatus=ibi.OrderStatus(status=ibi.OrderStatus.Submitted, remaining=2),
    )
    runtime.controller.verify_broker_account(tuple(broker.positions()))
    broker.register_order(manual)
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    if outcome == "live":
        await broker.fill(manual)
        await runtime.controller._extra_sync
        assert not runtime.book.safety.pending()
        assert not runtime.controller._trading_disabled
        assert broker.openTrades() == []
    else:
        broker.execute(manual)
        runtime.controller.suspend_broker_work()
        await settle_events()
        assert not broker.cancellations and not runtime.controller.accepts_targets
        assert runtime.book.positions.filled_quantity(held) == 0
    fresh, replacement, controller, recovered_model = restart_entry(runtime, broker)
    if outcome == "unconfirmed":
        replacement.delay_cancellations = True
        assert await controller.run() is SyncOutcome.FAILED
        assert len(replacement.cancellations) == 2
        assert fresh.book.safety.pending() and controller._trading_disabled
        assert fresh.book.targets.for_signal("alpha").target_quantity == 0
        return
    assert await controller.run() is SyncOutcome.OK
    recovered_model.recover()
    assert replacement.openTrades() == []
    assert replacement.positions() == []
    assert len(replacement.submitted) == 4
    state = fresh.book.positions._for_signal("alpha")
    assert state.position_id is None and not state.protection_inputs
    assert state.target_quantity == 0
    assert recovered_model.accept(
        PositionTarget(
            contract=held,
            signal_key="alpha",
            target_quantity=3,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    assert len(replacement.submitted) == 5
    assert replacement.submitted[-1].order.action == "BUY"


@pytest.mark.parametrize("terminal", [False, True])
async def test_commissions_survive_suspended_broker_work_and_restart(
    entry_path, restart_entry, order_saver, terminal
):
    """Every fill's late report persists while rolling/recovery is suspended."""
    runtime, broker, _, _ = entry_path
    trade = broker.submitted[0]
    first = await broker.fill(trade, 1)
    second = await broker.fill(trade, 2 if terminal else 1)
    runtime.controller.suspend_broker_work()
    await broker.commission(first)
    await broker.commission(second)
    fresh, _, controller, _ = restart_entry(runtime, broker)
    assert await controller.run() is SyncOutcome.OK
    assert (fresh.book.orders.by_id(trade.order.orderId) is None) == terminal
    records = OrderInfo.decode(
        order_saver.read({"orderId": trade.order.orderId})[0]
    ).fills
    assert [record.commission_report.commission for record in records] == [1.25, 1.25]


async def test_terminal_commissions_recovered_from_history_without_callbacks(
    entry_path, restart_entry, order_saver
):
    """A completed known order is still swept for late per-fill commissions."""
    runtime, broker, _, _ = entry_path
    trade = broker.submitted[0]
    await broker.fill(trade, 1)
    await broker.fill(trade, 2)
    for fill in trade.fills:
        broker.offline_commission(fill)
    fresh, _, controller, _ = restart_entry(runtime, broker)
    blotter = Blotter(save_immediately=False, saver=Mock())
    fresh.book.blotter = blotter
    assert await controller.run() is SyncOutcome.OK
    assert [
        record.commission_report.commission
        for record in OrderInfo.decode(order_saver.read({"orderId": 1})[0]).fills
    ] == [1.25, 1.25]
    assert await controller.sync() is SyncOutcome.OK
    assert len(blotter.blotter) == 1
    assert blotter.blotter[0]["commission"] == 2.5


@pytest.mark.parametrize("source", ["saved", "cache", "session", "both", "neither"])
async def test_terminal_fill_recovery_uses_available_evidence(
    entry_path, restart_entry, order_saver, source
):
    runtime, broker, _, _ = entry_path
    opening = broker.submitted[0]
    execution = broker.offline_fill(opening, 3)
    broker.offline_commission(execution)
    # Seed detached diagnostics from a previous session with no normalized fill.
    terminal = broker.record_trade(opening.order.orderId)
    (paid,) = broker.execution_records()
    if source in {"saved", "both"}:
        terminal.fills.append(paid)
    runtime.controller.onOrderStatusEvent(terminal)
    document = order_saver.read({"orderId": opening.order.orderId})[0]
    assert not document["fills"]
    cache = [paid] if source in {"cache", "both"} else []
    fresh, replacement, controller, _ = restart_entry(
        runtime, broker, cached_fills=cache
    )
    replacement.execution_history = []
    if source == "session":
        cached = replacement.submitted[0]
        cached.fills.append(paid)
        replacement.cache_trade(cached)
    if source == "neither":
        assert await controller.run() is SyncOutcome.FAILED
        assert not fresh.book.orders.by_id(opening.order.orderId).fills
        return
    assert await controller.run() is SyncOutcome.OK
    for book in (fresh.book, restart_entry(fresh, replacement)[0].book):
        assert book.orders.by_id(opening.order.orderId) is None
        (record,) = OrderInfo.decode(
            order_saver.read({"orderId": opening.order.orderId})[0]
        ).fills
        assert record.execution.execId == execution.execution.execId
        assert record.commission_report.commission == 1.25
        assert book.positions.filled_quantity(opening.contract) == 3


@pytest.mark.parametrize("winner", ["close", "take_profit"])
async def test_missing_stop_cannot_reverse_exposure(entry_path, restart_entry, winner):
    """A CLOSE or take-profit fill cancels its OCA peer without reversing exposure."""
    runtime, broker, _, _ = entry_path
    await broker.fill(broker.submitted[0])
    broker.confirm_cancel(broker.submitted[1])
    fresh, replacement, controller, _ = restart_entry(runtime, broker, save_async=True)
    assert await controller.run() is SyncOutcome.FAILED
    assert controller._trading_disabled
    take_profit, close = replacement.submitted[2:]
    assert close.order.ocaGroup == take_profit.order.ocaGroup
    winning, other = (close, take_profit) if winner == "close" else (take_profit, close)
    item = await replacement.fill(winning)
    await replacement.commission(item)
    assert other.orderStatus.status == ibi.OrderStatus.Cancelled
    assert replacement.positions() == []
    await fresh.book.close()
    cold, session, restarted, model = restart_entry(fresh, replacement)
    assert await restarted.run() is SyncOutcome.OK
    model.onStart({})
    state = cold.book.positions._for_signal("alpha")
    assert state.filled_quantity == state.target_quantity == 0
    assert state.position_id is state.target_contract is None
    assert not state.protection_inputs and not state.target_protection_inputs
    assert state.protection.entry_price is None and not state.protection.stop_installed
    assert state.blocked_direction == (1 if winner == "take_profit" else None)
    if winner == "close":
        assert state.contract is None
    assert len(session.submitted) == 4 and not session.openTrades()
    model.onData(
        PositionTarget(
            contract=close.contract,
            signal_key="alpha",
            target_quantity=-3,
            intent=TargetIntent.OPEN,
            metadata={"atr": 7},
        )
    )
    assert len(session.submitted) == 5


@pytest.mark.parametrize("cancel", [True, False])
async def test_partial_emergency_close_requires_review(
    entry_path, restart_entry, cancel
):
    runtime, broker, _, _ = entry_path
    await broker.fill(broker.submitted[0])
    for bracket_trade in broker.openTrades():
        broker.confirm_cancel(bracket_trade)
    fresh, session, controller, _ = restart_entry(runtime, broker)
    assert await controller.run() is SyncOutcome.FAILED
    close = session.submitted[-1]
    item = await session.fill(close, 1)
    await session.commission(item)
    if cancel:
        session.confirm_cancel(close)
    cold, next_session, restarted, model = restart_entry(fresh, session)
    assert await restarted.run() is SyncOutcome.FAILED
    assert cold.book.positions.for_signal("alpha").filled_quantity == 2
    assert len(next_session.submitted) == len(session.submitted)
    if not cancel:
        await next_session.fill(next_session.submitted[-1])
        assert cold.book.targets.for_signal("alpha").target_quantity == 0


@pytest.mark.parametrize("defect", ["quantity", "side", "contract"])
async def test_inadequate_stop_is_removed_and_position_closed(
    entry_path, restart_entry, defect
):
    """Malformed stop evidence must drive the configured remove policy."""
    runtime, broker, _, _ = entry_path
    await broker.fill(broker.submitted[0])
    stop = broker.submitted[1]
    if defect == "quantity":
        broker.resize(stop, 1)
    fresh, replacement, controller, _ = restart_entry(runtime, broker)
    stop = replacement.submitted[1]
    if defect == "side":
        stop.order.action = "BUY"
    elif defect == "contract":
        stop.contract = ibi.Future("NQ", conId=102, exchange="CME")
    assert await controller.run() is SyncOutcome.FAILED
    assert replacement.submitted[1].isDone()
    close = replacement.submitted[-1]
    assert close.order.orderType == "MKT"
    await replacement.fill(close)
    assert replacement.positions() == []
    assert replacement.openTrades() == []
    assert fresh.book.positions._for_signal("alpha").filled_quantity == 0


@pytest.mark.parametrize("completion", ["delayed", "fill", "timeout"])
async def test_incompatible_bracket_cancellation_boundary(
    entry_path, restart_entry, monkeypatch, completion
):
    """Wait for broker cancellation, re-read fills, and never close on timeout."""
    runtime, broker, _, _ = entry_path
    await broker.fill(broker.submitted[0])
    broker.resize(broker.submitted[1], 1)
    fresh, replacement, controller, _ = restart_entry(runtime, broker)
    controller.broker_request_timeout = 0.05
    cancel = replacement.cancelOrder
    callbacks = []

    def delayed_cancel(order, **kwargs):
        if completion == "timeout":
            return None
        if completion == "fill" and order is replacement.submitted[2].order:
            callbacks.append(
                asyncio.create_task(replacement.fill(replacement.submitted[2]))
            )
        else:
            asyncio.get_running_loop().call_soon(cancel, order)
        return None

    monkeypatch.setattr(replacement, "cancelOrder", delayed_cancel)
    outcome = await controller.run()
    await asyncio.gather(*callbacks)
    if completion == "fill":
        assert outcome is SyncOutcome.OK
        assert len(replacement.submitted) == 3
        assert fresh.book.positions._for_signal("alpha").filled_quantity == 0
    else:
        assert outcome is SyncOutcome.FAILED
        assert len(replacement.submitted) == (3 if completion == "timeout" else 4)
        if completion == "delayed":
            await replacement.fill(replacement.submitted[-1])
            assert replacement.positions() == []


@pytest.mark.parametrize(
    "surviving_role", [StandardOrderRole.STOP_LOSS, StandardOrderRole.TAKE_PROFIT]
)
async def test_recovery_between_leg_submissions(
    entry_path, restart_entry, surviving_role, order_saver
):
    """A lone stop is sufficient; a lone take-profit lends its existing OCA group."""
    runtime, broker, _, _ = entry_path
    await broker.fill(broker.submitted[0], settle=False)
    state = runtime.book.positions._for_signal("alpha")
    runtime.controller.trade(
        state.contract,
        ibi.Order(
            action="SELL",
            totalQuantity=3,
            orderType="STP",
            auxPrice=90 if surviving_role == StandardOrderRole.STOP_LOSS else 120,
            ocaGroup="existing-group",
            ocaType=1,
        ),
        role=surviving_role,
        execution_model_name="brackets",
        signal_key="alpha",
        position_id=state.position_id,
    )
    runtime.controller.suspend_broker_work()
    for item in broker.submitted[0].fills:
        await broker.commission(item)
    assert order_saver.store["orders"][1]["terminated"]
    assert runtime.book.orders.by_id(1) is None
    fresh, replacement, controller, _ = restart_entry(runtime, broker)
    assert await controller.run() is SyncOutcome.OK
    expected_count = 2 if surviving_role == StandardOrderRole.STOP_LOSS else 3
    assert len(replacement.submitted) == expected_count
    stops = fresh.book.orders.active(
        signal_key="alpha", role=StandardOrderRole.STOP_LOSS
    )
    assert len(stops) == 1
    assert stops[0].trade.order.ocaGroup == "existing-group"
    assert await controller.sync() is SyncOutcome.OK
    assert len(replacement.submitted) == expected_count


async def test_partial_entry_recovers_binding_but_not_brackets(
    entry_path, restart_entry
):
    """Install brackets only after the working entry fills completely."""
    runtime, broker, _, _ = entry_path
    broker.offline_fill(broker.submitted[0], 1)
    # Its live open Trade carries the offline partial execution on reconnect.
    fresh, replacement, controller, model = restart_entry(runtime, broker)
    trade = replacement.submitted[0]
    assert await controller.run() is SyncOutcome.OK
    assert fresh.book.positions._for_signal("alpha").filled_quantity == 1
    assert len(fresh.book.orders.by_id(1).fills) == 1
    assert await controller.sync() is SyncOutcome.OK
    assert fresh.book.positions._for_signal("alpha").filled_quantity == 1
    assert len(fresh.book.orders.by_id(1).fills) == 1
    model.recover()
    assert len(replacement.submitted) == 1
    await replacement.fill(trade)
    assert len(replacement.submitted) == 3
    assert fresh.book.positions._for_signal("alpha").filled_quantity == 3


async def test_closed_position_gets_no_new_brackets(entry_path, restart_entry):
    """An entry and its close may both complete before bracket recovery runs."""
    runtime, broker, _, _ = entry_path
    await broker.fill(broker.submitted[0], settle=False)
    state = runtime.book.positions._for_signal("alpha")
    close = runtime.controller.trade(
        state.contract,
        ibi.MarketOrder("SELL", 3),
        role=StandardOrderRole.CLOSE,
        execution_model_name="brackets",
        signal_key="alpha",
        position_id=state.position_id,
    )
    # Completed history identifies this close by permId after the disconnect.
    broker.acknowledge(close)
    broker.offline_fill(close)
    fresh, replacement, controller, _ = restart_entry(runtime, broker)
    assert await controller.run() is SyncOutcome.OK
    assert fresh.book.positions._for_signal("alpha").filled_quantity == 0
    assert len(replacement.submitted) == 2


async def test_active_close_keeps_its_own_sequencing(entry_path, restart_entry):
    """Remove policy must not submit a second close during missed-entry recovery."""
    runtime, broker, _, _ = entry_path
    await broker.fill(broker.submitted[0], settle=False)
    state = runtime.book.positions._for_signal("alpha")
    runtime.controller.trade(
        state.contract,
        ibi.MarketOrder("SELL", 3),
        role=StandardOrderRole.CLOSE,
        execution_model_name="brackets",
        signal_key="alpha",
        position_id=state.position_id,
    )
    _, replacement, controller, _ = restart_entry(runtime, broker)
    assert await controller.run() is SyncOutcome.OK
    assert len(replacement.submitted) == 2


async def test_previous_stop_is_not_recreated(entry_path, restart_entry, order_saver):
    """The configured policy handles a missing bracket after initial installation."""
    runtime, broker, _, _ = entry_path
    await broker.fill(broker.submitted[0])
    broker.confirm_cancel(broker.submitted[1])
    await settle_events()
    for item in broker.submitted[0].fills:
        await broker.commission(item)
    assert order_saver.store["orders"][1]["terminated"]
    assert runtime.book.orders.by_id(1) is None
    assert order_saver.store["orders"][2]["terminated"]
    fresh, replacement, controller, model = restart_entry(runtime, broker)
    controller.missing_brackets = "warn"
    assert await controller.run() is SyncOutcome.OK
    model.recover()
    assert len(replacement.submitted) == 3
    assert not fresh.book.orders.active(
        signal_key="alpha", role=StandardOrderRole.STOP_LOSS
    )


@pytest.mark.parametrize("missing", ["fills", "inputs"])
async def test_incomplete_evidence_fails_without_fabricated_stop(entry_path, missing):
    """Critical recovery failure is explicit even when missing_brackets is ignore."""
    runtime, broker, model, _ = entry_path
    await account_before_suspension(runtime, broker)
    if missing == "fills":
        runtime.book.orders.by_id(1).fills = ()
    else:
        state = runtime.book.positions._for_signal("alpha")
        runtime.book._update_signal_state(
            replace_signal_state(state, protection_inputs={})
        )
    with pytest.raises((RuntimeError, KeyError), match="evidence|bracket input"):
        model.recover_brackets()
    assert len(broker.submitted) == 1


async def test_controller_disables_on_entry_bracket_recovery_failure(
    entry_path, restart_entry
):
    """Ignore policy does not conceal a failed attempted initial installation."""
    runtime, broker, _, _ = entry_path
    await account_before_suspension(runtime, broker)
    state = runtime.book.positions._for_signal("alpha")
    runtime.book._update_signal_state(replace_signal_state(state, protection_inputs={}))
    fresh, replacement, controller, _ = restart_entry(runtime, broker)
    controller.missing_brackets = "ignore"
    assert await controller.run() is SyncOutcome.FAILED
    assert controller._trading_disabled
    assert fresh.book.positions._for_signal("alpha").filled_quantity == 3
    assert len(replacement.submitted) == 1


async def test_recovery_uses_held_inputs_not_pending_target(entry_path, restart_entry):
    """Keep the original position's bracket inputs when a new target arrives."""
    runtime, broker, _, _ = entry_path
    await account_before_suspension(runtime, broker)
    state = runtime.book.positions._for_signal("alpha")
    runtime.book._update_signal_state(
        replace_signal_state(state, target_protection_inputs={"atr": 99})
    )
    _, replacement, controller, _ = restart_entry(runtime, broker)
    assert await controller.run() is SyncOutcome.OK
    assert replacement.submitted[1].order.auxPrice == 90


async def test_recovery_requires_real_contract_tick(entry_path):
    """Offline repair must not price orders using the bracket leg's fallback tick."""
    runtime, broker, model, _ = entry_path
    await account_before_suspension(runtime, broker)
    runtime.contract_registry.details.clear()
    with pytest.raises(RuntimeError, match="minimum tick"):
        model.recover_brackets()
    assert len(broker.submitted) == 1


async def test_delayed_entry_callback_cannot_install_brackets_on_a_new_position(
    entry_path,
):
    """The signal key alone is not enough to authorize installing old brackets."""
    runtime, broker, model, _ = entry_path
    await account_before_suspension(runtime, broker)
    state = runtime.book.positions._for_signal("alpha")
    runtime.book._update_signal_state(
        replace_signal_state(state, position_id="new-position")
    )
    model.ensure_brackets(broker.submitted[0])
    assert len(broker.submitted) == 1


async def test_suppressed_stop_does_not_leave_only_take_profit(entry_path, monkeypatch):
    """A failed critical submission is surfaced before attempting an optional take-profit."""
    runtime, broker, model, _ = entry_path
    await account_before_suspension(runtime, broker)
    submission = Mock(return_value=None)
    monkeypatch.setattr(runtime.controller, "trade", submission)
    with pytest.raises(RuntimeError, match="stop submission was suppressed"):
        model.ensure_brackets(broker.submitted[0])
    assert submission.call_count == 1
    assert submission.call_args.kwargs["role"] == StandardOrderRole.STOP_LOSS


@pytest.mark.parametrize(
    "outcome", ["complete", "cancel", "missing_history", "stop", "offline"]
)
async def test_manual_split_across_restart(entry_path, restart_entry, outcome):
    runtime, broker, model, _ = entry_path
    entry = broker.submitted[0]
    await broker.fill(entry)
    runtime.controller.verify_broker_account(tuple(broker.positions()))
    manual = ibi.Trade(
        contract=entry.contract,
        order=ibi.MarketOrder("SELL", 3, orderId=-1, permId=9999),
        orderStatus=ibi.OrderStatus(status=ibi.OrderStatus.Submitted, remaining=3),
    )
    broker.register_order(manual)
    first = await broker.fill(manual, 2)
    broker.execDetailsEvent.emit(manual, first)
    assert runtime.book.positions.filled_quantity(entry.contract) == 1
    assert runtime.book.targets.for_signal("alpha").target_quantity == 3
    assert runtime.book.orders.by_id(-1).params["original_quantity"] == 3
    missing = outcome == "missing_history"
    if outcome == "offline" or missing:
        broker.offline_fill(manual)
    fresh, replacement, controller, recovered = restart_entry(
        runtime, broker, cached_fills=[] if missing else None
    )
    controller.position_mismatch_policy = "correct"
    if missing:
        replacement.execution_history = []
        assert await controller.run() is SyncOutcome.FAILED
        assert replacement.history_requests == 1
        assert fresh.book.positions.filled_quantity(entry.contract) == 1
        assert fresh.book.orders.by_id(-1).execution_gap()
        assert fresh.book.safety.pending() and controller._trading_disabled
        return
    assert await controller.run() is SyncOutcome.OK
    recovered.recover()
    assert len(replacement.submitted) == 4
    manual = replacement.submitted[-1]
    if outcome == "offline":
        assert not fresh.book.safety.pending()
        assert fresh.book.targets.for_signal("alpha").target_quantity == 0
        assert not replacement.openTrades()
        return
    assert not recovered.accept(
        PositionTarget(
            contract=entry.contract,
            signal_key="alpha",
            target_quantity=0,
            intent=TargetIntent.CLOSE,
        )
    )
    if outcome == "complete":
        await replacement.fill(manual)
        assert await controller.sync() is SyncOutcome.OK
        assert not fresh.book.safety.pending()
        assert fresh.book.targets.for_signal("alpha").target_quantity == 0
        assert not replacement.openTrades()
        return
    if outcome == "cancel":
        replacement.cancelOrder(manual.order)
        assert manual.orderStatus.status == "PendingCancel"
        assert await wait_for_condition(manual.isDone)
        assert fresh.book.positions.filled_quantity(entry.contract) == 1
        assert fresh.book.targets.for_signal("alpha").target_quantity == 3
        assert fresh.book.orders.by_id(-1).review_reason
    else:
        await replacement.fill(replacement.submitted[1])
        assert fresh.book.positions.filled_quantity(entry.contract) == -2
        assert (
            fresh.book.safety.review_reason == "Competing execution during manual close"
        )
    assert controller._trading_disabled
    assert fresh.book.safety.review_reason
    _, _, restarted, _ = restart_entry(fresh, replacement)
    restarted.position_mismatch_policy = "correct"
    assert await restarted.run() is SyncOutcome.FAILED


async def test_initial_brackets_without_resident_entry(
    entry_path, restart_entry, order_saver
):
    runtime, broker, _, _ = entry_path
    entry = broker.submitted[0]
    await broker.fill(entry, 1, price=100)
    assert runtime.book.protection.for_signal("alpha").entry_price is None
    await broker.fill(entry, 2, price=106, settle=False)
    runtime.controller.suspend_broker_work()
    for item in broker.submitted[0].fills:
        await broker.commission(item)
    assert order_saver.store["orders"][1]["terminated"]
    assert runtime.book.orders.by_id(1) is None
    fresh, replacement, controller, model = restart_entry(runtime, broker)
    assert await controller.run() is SyncOutcome.OK
    assert fresh.book.orders.by_id(1) is None
    protection = fresh.book.protection.for_signal("alpha")
    assert protection.entry_price == 104
    assert protection.entry_quantity == 3
    assert protection.stop_installed
    model.recover_brackets()
    _, stop, profit = replacement.submitted
    assert stop.order.auxPrice == 94
    assert profit.order.lmtPrice == 124
    assert stop.order.ocaGroup == profit.order.ocaGroup
    assert stop.order.ocaType == profit.order.ocaType


async def test_custom_trade_extraction_requires_resident_entry(
    entry_path, restart_entry, order_saver
):
    class CustomStop(FixedStop):
        @staticmethod
        def _extract_trade(trade):
            return {**FixedStop._extract_trade(trade), "order_id": trade.order.orderId}

    runtime, broker, _, _ = entry_path
    await account_before_suspension(runtime, broker)
    for item in broker.submitted[0].fills:
        await broker.commission(item)
    assert order_saver.store["orders"][1]["terminated"]
    assert runtime.book.orders.by_id(1) is None
    _, replacement, _, model = restart_entry(runtime, broker)
    model.stop = CustomStop(2)
    with pytest.raises(RuntimeError, match="requires a resident entry Trade"):
        model.recover_brackets()
    assert len(replacement.submitted) == 1


@pytest.mark.parametrize(
    "stop,missing",
    [
        (FixedStop(2), "stop"),
        (FixedStop(2), "profit"),
        (FixedStop(2), "both"),
        (TrailingStop(2), "stop"),
        (AdjustableTrailingFixedStop(2, 2, 1), "both"),
        (AdjustableFixedTrailingStop(2, 2, 1), "stop"),
        (AdjustableTrailingStop(2, 2, 1), "both"),
    ],
)
async def test_restore_original_terms_after_eviction(
    entry_path, restart_entry, stop, missing
):
    runtime, broker, model, _ = entry_path
    model.stop = stop
    (entry,) = broker.submitted
    first = await broker.fill(entry, 1, price=100)
    last = await broker.fill(entry, 2, price=100.25)
    await broker.commission(first)
    await broker.commission(last)
    assert not runtime.book.orders.by_id(1)
    assert runtime.book.protection.for_signal("alpha").entry_price == pytest.approx(
        100 + 1 / 6
    )
    original = [replace(t.order) for t in broker.submitted[1:]]
    if isinstance(stop, AdjustableTrailingStop):
        assert original[0].triggerPrice == 120.25
        assert original[0].adjustedStopPrice == 110.25
    if missing != "profit":
        # A previous trail or adjustment has already moved at IB.
        old = broker.submitted[1].order
        if old.orderType == "TRAIL":
            old.trailStopPrice = 120
        if old.adjustedOrderType:
            old.orderType = old.adjustedOrderType
        broker.confirm_cancel(broker.submitted[1])
        assert not runtime.book.orders.by_id(2)
    if missing != "stop":
        broker.confirm_cancel(broker.submitted[2])
        assert not runtime.book.orders.by_id(3)
    target = replace(
        runtime.book.targets.for_signal("alpha"),
        target_quantity=-3,
        protection_inputs={"atr": 12},
    )
    runtime.book.update_signal_target(target)
    fresh, session, controller, _ = restart_entry(
        runtime, broker, stop=stop, save_async=True
    )
    controller.missing_brackets = "restore"
    try:
        assert await controller.sync() is SyncOutcome.OK
        assert await controller.sync() is SyncOutcome.OK
        assert len(session.submitted) == (5 if missing == "both" else 4)
        assert fresh.book.targets.for_signal("alpha") == target
        assert len(session.openTrades()) == 2
        orders = fresh.book.orders.active(signal_key="alpha")
        assert (
            len({(i.trade.order.ocaGroup, i.trade.order.ocaType) for i in orders}) == 1
        )
        for info in orders:
            assert (
                info.position_id == fresh.book.positions.for_signal("alpha").position_id
            )
            assert info.execution_model_name == "brackets"
            index = int(info.role == "TAKE_PROFIT")
            order = info.trade.order
            expected = original[index]
            replaced = missing == "both" or missing == ("stop", "profit")[index]
            assert (order.orderId != expected.orderId) == replaced
            assert (order.orderRef != expected.orderRef) == replaced
            assert (order.ocaGroup != expected.ocaGroup) == (missing == "both")
            for name in (
                "action",
                "totalQuantity",
                "orderType",
                "auxPrice",
                "lmtPrice",
                "trailStopPrice",
                "triggerPrice",
                "adjustedOrderType",
                "adjustedStopPrice",
                "adjustedTrailingAmount",
                "adjustableTrailingUnit",
                "ocaType",
            ):
                assert getattr(order, name) == getattr(expected, name)
    finally:
        await fresh.book.close()
    _, cold, restarted, _ = restart_entry(fresh, session, stop=stop)
    restarted.missing_brackets = "restore"
    assert await restarted.sync() is SyncOutcome.OK
    assert len(cold.submitted) == len(session.submitted)


@pytest.mark.parametrize(
    "problem",
    [
        "no_basis",
        "no_owner",
        "pending",
        "wrong_position",
        "stop_only",
        "suppressed_profit",
    ],
)
async def test_restore_rechecks_ownership_and_evidence(
    entry_path, restart_entry, monkeypatch, problem
):
    runtime, broker, model, _ = entry_path
    if problem == "stop_only":
        model.take_profit = None
    await broker.fill(broker.submitted[0])
    stop = broker.submitted[1]
    if problem == "pending":
        broker.delay_cancellations = True
        broker.cancelOrder(stop.order)
        assert stop.orderStatus.status == "PendingCancel"
    else:
        broker.confirm_cancel(stop)
    if problem == "no_basis":
        state = runtime.book.positions._for_signal("alpha")
        runtime.book._update_signal_state(
            replace_signal_state(state, price_adjustment=None)
        )
    if problem == "wrong_position":
        info = runtime.book.orders.by_id(3)
        info.position_id = "other"
        runtime.book.save_order(info)
    if problem == "suppressed_profit":
        broker.confirm_cancel(broker.submitted[2])
    fresh, session, controller, _ = restart_entry(
        runtime, broker, with_profit=problem != "stop_only"
    )
    controller.missing_brackets = "restore"
    if problem == "no_owner":
        controller._bracket_recovery.clear()
    if problem == "suppressed_profit":
        submit = controller.trade
        failed = []

        def suppress(contract, order, **kwargs):
            if kwargs["role"] == "TAKE_PROFIT":
                failed.append(order)
                return None
            return submit(contract, order, **kwargs)

        monkeypatch.setattr(controller, "trade", suppress)
    if problem in {"stop_only", "suppressed_profit"}:
        for _ in range(2):
            assert await controller.sync() is SyncOutcome.OK
        assert len(session.openTrades()) == 1
        assert session.openTrades()[0].order.orderType == "STP"
        if problem == "suppressed_profit":
            assert len(failed) == 1
    else:
        assert not await controller.sync()
        assert len(session.submitted) == len(broker.submitted)
    assert fresh.book.positions.for_signal("alpha").filled_quantity == 3


async def test_fractional_tick_on_initial_and_restored_stop(entry_path, restart_entry):
    runtime, broker, model, _ = entry_path
    (entry,) = broker.submitted
    tick = 0.015625
    runtime.contract_registry.details[entry.contract].minTick = tick
    model.stop = AdjustableTrailingStop(2, 1, 2)
    await broker.fill(entry, price=100.015625)
    stop = broker.submitted[1]
    broker.confirm_cancel(stop)
    fresh, session, controller, _ = restart_entry(runtime, broker, stop=model.stop)
    controller.missing_brackets = "restore"
    assert await controller.sync() is SyncOutcome.OK
    assert fresh.book.protection.for_signal("alpha").entry_price == 100.015625
    (replacement,) = session.submitted[3:]
    for order in (stop.order, replacement.order):
        assert order.triggerPrice == 110.015625
        assert order.adjustedStopPrice == 90.015625
        assert order.triggerPrice % tick == order.adjustedStopPrice % tick == 0


@pytest.mark.parametrize(
    "entry_path, quantity, policy",
    [(({}, {}), 0, "ignore"), (({}, {}), 5, "restore"), (({}, {}, -1), -5, "ignore")],
    indirect=["entry_path"],
)
async def test_position_correction_adjusts_brackets(
    entry_path, restart_entry, monkeypatch, quantity, policy
):
    runtime, broker, model, _ = entry_path
    entry = broker.submitted[0]
    await broker.commission(await broker.fill(entry))
    controller = runtime.controller
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    controller.sync_resync_delay = 0
    controller.position_mismatch_policy = "correct"
    controller.missing_brackets = policy
    assert await controller.sync() is SyncOutcome.OK
    stop, profit = broker.openTrades()
    group = stop.order.ocaGroup
    broker.delay_cancellations = not quantity
    broker.quantities[entry.contract] = quantity
    before = broker.position_requests
    sync = asyncio.create_task(controller.sync())
    if not quantity:
        assert await wait_for_condition(lambda: len(broker.cancellations) == 2)
        broker.confirm_cancel(stop)
        await settle_events()
        assert not sync.done() and not controller.broker_ready
        assert runtime.book.positions.filled_quantity(entry.contract) == 3
        broker.confirm_cancel(profit)
    assert await sync is SyncOutcome.OK
    assert broker.position_requests >= before + 2
    assert runtime.book.positions.filled_quantity(entry.contract) == quantity
    assert runtime.book.targets.for_signal("alpha").target_quantity == quantity
    assert len(broker.submitted) == 3
    if not quantity:
        assert broker.cancellations == [stop, profit]
        assert not broker.openTrades() and not broker.positions()
    else:
        assert broker.openTrades() == [stop, profit]
        assert all(t.order.totalQuantity == abs(quantity) for t in (stop, profit))
    fresh, session, recovery, model = restart_entry(runtime, broker)
    assert await recovery.run() is SyncOutcome.OK
    model.recover()
    if quantity:
        stop, profit = session.openTrades()
        for trade in (stop, profit):
            info = fresh.book.orders.by_id(trade.order.orderId)
            assert (
                info.signed_working_quantity == info.signed_total_quantity == -quantity
            )
            assert trade.order.ocaGroup == group
        await session.fill(stop)
    assert not session.openTrades() and not session.positions()
    assert not fresh.book.positions.by_contract()
    assert len(session.submitted) == 3


async def test_position_correction_resizes_only_the_remainder(entry_path, monkeypatch):
    runtime, broker, _, _ = entry_path
    entry = broker.submitted[0]
    await broker.fill(entry)
    stop, profit = broker.openTrades()
    broker.confirm_cancel(profit)
    await broker.fill(stop, 1)
    controller = runtime.controller
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    controller.position_mismatch_policy = "correct"
    controller.sync_resync_delay = 0
    assert await controller.sync() is SyncOutcome.OK
    broker.quantities[entry.contract] = 4
    assert await controller.sync() is SyncOutcome.OK
    assert broker.openTrades() == [stop]
    assert stop.order.totalQuantity == 5
    assert runtime.book.orders.match_trade(stop).signed_working_quantity == -4
    await broker.fill(stop)
    assert not broker.positions() and not runtime.book.positions.by_contract()


async def test_correction_recovers_confirmed_resize_without_resending(
    entry_path, restart_entry, monkeypatch
):
    runtime, broker, _, _ = entry_path
    entry = broker.submitted[0]
    await broker.commission(await broker.fill(entry))
    controller = runtime.controller
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    controller.position_mismatch_policy = "correct"
    assert await controller.sync() is SyncOutcome.OK
    lost = asyncio.Event()
    controller.set_sync_abort_event(lost)
    broker.delay_submissions = True
    broker.quantities[entry.contract] = 4
    sync = asyncio.create_task(controller.sync())
    assert await wait_for_condition(
        lambda: all(broker.record_trade(i).order.totalQuantity == 4 for i in (2, 3))
    )
    assert all(t.order.totalQuantity == 3 for t in broker.openTrades())
    assert runtime.book.positions.filled_quantity(entry.contract) == 3
    lost.set()
    assert await sync is SyncOutcome.ABORTED

    fresh, session, recovery, _ = restart_entry(runtime, broker)
    recovery.position_mismatch_policy = "correct"
    recovery._restart_before_correction = False
    modified = []
    session.orderModifyEvent += modified.append
    assert await recovery.run() is SyncOutcome.OK
    assert not modified
    assert fresh.book.positions.filled_quantity(entry.contract) == 4
    await session.fill(session.openTrades()[0])
    assert not session.positions() and not fresh.book.positions.by_contract()


@pytest.mark.parametrize(
    "winner, reverse, restart",
    [
        (None, False, False),
        ("STP", False, False),
        ("LMT", False, True),
        ("STP", True, True),
    ],
)
async def test_oca_close_cancellation(
    entry_path, restart_entry, caplog, winner, reverse, restart
):
    runtime, broker, model, _ = entry_path
    entry = broker.submitted[0]
    await broker.fill(entry)
    brackets = broker.openTrades()
    decision = PositionTarget(
        signal_key="alpha",
        contract=entry.contract,
        target_quantity=-3 if reverse else 0,
        intent=TargetIntent.REVERSE if reverse else TargetIntent.CLOSE,
        metadata={"atr": 5},
    )
    model.onData(decision)
    close = broker.submitted[-1]
    broker.acknowledge(close)
    assert close.order.ocaGroup and all(
        t.order.ocaGroup == close.order.ocaGroup for t in brackets
    )
    close_info = runtime.book.orders.match_trade(close)
    assert close_info is not None and not close_info.is_bracket
    assert {
        info.orderId for info in runtime.book.orders.unsettled_brackets("alpha")
    } == {trade.order.orderId for trade in brackets}
    if winner is None:
        broker.confirm_cancel(close)
        await settle_events()
        assert "Unexpected cancellation of CLOSE" in caplog.text
        assert broker.openTrades() == brackets
        assert runtime.book.positions.filled_quantity(entry.contract) == 3
        assert runtime.book.targets.for_signal("alpha") is None
        return
    bracket_trade = next(t for t in brackets if t.order.orderType == winner)
    broker.hold_oca = restart
    await broker.commission(await broker.fill(bracket_trade))
    if restart:
        # The winner has retired before recovery learns about the cancellation.
        assert runtime.book.orders.by_id(bracket_trade.order.orderId) is None
        broker.apply_oca(bracket_trade)
        runtime, broker, controller, model = restart_entry(runtime, broker)
        assert await controller.run() is SyncOutcome.OK
        model.recover()
    await settle_events()
    alerts = [
        r for r in caplog.records if "Unexpected cancellation of CLOSE" in r.message
    ]
    assert [r.levelname for r in alerts] == (["ERROR"] if reverse else [])
    assert not model.accept(decision)
    assert not broker.openTrades() and not broker.positions()
    assert len(broker.submitted) == 4 and not runtime.book.positions.by_contract()
    assert runtime.book.targets.for_signal("alpha").target_quantity == 0
    if reverse:
        model.onData(
            replace(
                decision,
                intent=TargetIntent.OPEN,
                created_at=datetime.now(timezone.utc),
            )
        )
        (fresh,) = broker.openTrades()
        assert fresh.order.action == "SELL" and fresh.order.totalQuantity == 3


@pytest.mark.parametrize("role", ["STOP_LOSS", "TAKE_PROFIT"])
async def test_rejected_restoration_does_not_repeat(entry_path, restart_entry, role):
    runtime, broker, _, _ = entry_path
    await broker.fill(broker.submitted[0])
    broker.confirm_cancel(broker.submitted[1 if role == "STOP_LOSS" else 2])
    fresh, session, controller, _ = restart_entry(runtime, broker, save_async=True)
    controller.missing_brackets = "restore"
    try:
        assert await controller.sync() is SyncOutcome.OK
        trade = session.submitted[-1]
        session.reject(trade)
        assert await controller.sync() is (
            SyncOutcome.FAILED if role == "STOP_LOSS" else SyncOutcome.OK
        )
        assert len(session.submitted) == 4
        assert fresh.book.orders.by_id(4).review_reason
    finally:
        await fresh.book.close()
    restored, cold, restarted, model = restart_entry(fresh, session)
    restarted.missing_brackets = "restore"
    assert await restarted.sync() is (
        SyncOutcome.FAILED if role == "STOP_LOSS" else SyncOutcome.OK
    )
    assert len(cold.submitted) == 4
    rejected = restored.book.orders.by_id(4)
    assert rejected.review_reason and rejected.rejection_code == 201
    if role == "STOP_LOSS":
        assert restarted._trading_disabled
        return

    (stop,) = cold.openTrades()
    assert stop.order.orderType == "STP" and stop.order.ocaGroup
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=stop.contract,
            target_quantity=0,
            intent=TargetIntent.CLOSE,
        )
    )
    (close,) = cold.submitted[4:]
    assert (close.contract, close.order.action, close.order.totalQuantity) == (
        stop.contract,
        "SELL",
        3,
    )
    assert (close.order.ocaGroup, close.order.ocaType) == (
        stop.order.ocaGroup,
        stop.order.ocaType,
    )
    await cold.fill(close)
    assert stop.orderStatus.status == ibi.OrderStatus.Cancelled
    assert not cold.openTrades() and not cold.positions()
    assert not restored.book.positions.by_contract()

    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=stop.contract,
            target_quantity=3,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await cold.fill(cold.submitted[-1])
    new_stop, profit = cold.openTrades()
    assert profit.order.orderType == "LMT"
    assert profit.order.ocaGroup == new_stop.order.ocaGroup != stop.order.ocaGroup
    assert (
        restored.book.positions.for_signal("alpha").position_id != rejected.position_id
    )
    cold.confirm_cancel(profit)
    assert await restarted.sync() is SyncOutcome.OK
    (replacement,) = cold.submitted[8:]
    assert replacement.order.orderType == "LMT"
    assert replacement.order.ocaGroup == new_stop.order.ocaGroup
    assert restored.book.orders.by_id(4).review_reason == rejected.review_reason


@pytest.mark.parametrize("fill_stop", [False, True])
async def test_restore_interrupted_between_replacements(
    entry_path, restart_entry, fill_stop
):
    """Compare fresh exposure or restart with only the registered stop."""
    runtime, broker, _, _ = entry_path
    await broker.fill(broker.submitted[0])
    for trade in broker.openTrades():
        broker.confirm_cancel(trade)
    fresh, session, controller, _ = restart_entry(runtime, broker, save_async=True)
    controller.missing_brackets = "restore"
    abort = asyncio.Event()
    controller.set_sync_abort_event(abort)
    session.delay_submissions = True
    submitted = asyncio.Event()
    session.newOrderEvent += lambda trade: submitted.set()
    try:
        comparison = asyncio.create_task(controller.sync())
        await asyncio.wait_for(submitted.wait(), 2)
        stop = session.submitted[-1]
        assert fresh.book.orders.by_id(stop.order.orderId).role == "STOP_LOSS"
        if fill_stop:
            await session.fill(stop, price=90)
        else:
            abort.set()
        assert await comparison is (
            SyncOutcome.OK if fill_stop else SyncOutcome.ABORTED
        )
        assert len(session.submitted) == 4
        if fill_stop:
            assert session.position_requests >= 2
            assert fresh.book.positions.for_signal("alpha").filled_quantity == 0
    finally:
        await fresh.book.close()
    _, cold, restarted, _ = restart_entry(fresh, session)
    restarted.missing_brackets = "restore"
    if not fill_stop:
        cold.acknowledge(cold.submitted[-1])
    assert await restarted.sync() is SyncOutcome.OK
    if fill_stop:
        assert not cold.openTrades()
        assert len(cold.submitted) == 4
    else:
        stop, profit = cold.openTrades()
        assert stop.order.orderId == 4
        assert profit.order.orderType == "LMT"
        assert stop.order.ocaGroup == profit.order.ocaGroup


async def test_restart_after_unfilled_cancellation(entry_path, restart_entry):
    runtime, broker, model, pipe = entry_path
    first = broker.submitted[0]
    old = runtime.book.positions.for_signal("alpha").position_id
    model.accept(
        PositionTarget(
            signal_key="alpha",
            contract=first.contract,
            target_quantity=-3,
            intent=TargetIntent.REVERSE,
            metadata={"atr": 12},
        )
    )
    runtime.controller.suspend_broker_work()
    broker.cancelOrder(first.order)
    assert await wait_for_condition(first.isDone)
    fresh, replacement, controller, recovered = restart_entry(runtime, broker)
    assert await controller.run() is SyncOutcome.OK
    recovered.onStart({})
    assert len(replacement.submitted) == 2
    assert fresh.book.positions.for_signal("alpha").position_id != old
    assert fresh.book.protection.for_signal("alpha").protection_inputs == {"atr": 12}


@pytest.mark.parametrize("code", [109, 201, 202])
async def test_initial_stop_rejection_requires_review(entry_path, restart_entry, code):
    runtime, broker, model, pipe = entry_path
    broker.delay_submissions = code == 109
    await broker.fill(broker.submitted[0])
    stop = broker.submitted[1]
    assert broker.submitted[2].order.orderType == "LMT"
    assert runtime.book.orders.by_id(broker.submitted[2].order.orderId) is not None
    message = "YOUR ORDER IS NOT ACCEPTED" if code == 202 else "rejected"
    if code != 202:
        broker.reject(stop, code)
        assert stop.log[-1].errorCode == code and stop.isDone()
    else:
        broker.wrapper.error(stop.order.orderId, code, message, "")
        assert not stop.isDone() and not any(line.errorCode for line in stop.log)
        assert runtime.controller._trading_disabled
        broker.confirm_cancel(stop)
    assert runtime.controller._trading_disabled
    # Deliberate duplicate callback to verify single-count reporting.
    broker.errorEvent.emit(stop.order.orderId, code, message, stop.contract)
    assert runtime.book.orders.rejection_count("brackets") == 1
    info = runtime.book.orders.by_id(stop.order.orderId)
    assert info.position_id in info.review_reason
    assert runtime.book.safety.review_reason == info.review_reason
    fresh, replacement, controller, recovered = restart_entry(runtime, broker)
    controller.missing_brackets = "ignore"
    assert fresh.book.safety.review_reason == info.review_reason
    assert await controller.run() is SyncOutcome.FAILED
    assert len(replacement.submitted) == 3


async def test_initial_stop_ordinary_cancellation(entry_path):
    runtime, broker, model, pipe = entry_path
    await broker.fill(broker.submitted[0])
    stop = broker.submitted[1]
    broker.wrapper.error(stop.order.orderId, 202, "Order cancelled", "")
    assert not stop.isDone() and not any(line.errorCode for line in stop.log)
    broker.confirm_cancel(stop)
    assert stop.isDone()
    assert runtime.book.orders.rejection_count("brackets") == 0
    assert not runtime.controller._trading_disabled
    assert not runtime.book.safety.review_reason
    assert runtime.book.protection.for_signal("alpha").stop_installed


@pytest.mark.parametrize(
    "entry_path,expected",
    [
        (({}, {}), (True, "GTC")),
        (({"outsideRth": False, "tif": "DAY"}, {}), (False, "DAY")),
        (
            (
                {"outsideRth": True, "tif": "GTC"},
                {
                    "outsideRth": False,
                    "tif": "DAY",
                    "orderType": "MKT",
                    "action": "BUY",
                    "totalQuantity": 12,
                    "ocaGroup": "wrong",
                },
            ),
            (False, "DAY"),
        ),
        (
            ({"outsideRth": False, "tif": "DAY"}, {"outsideRth": True, "tif": "GTC"}),
            (True, "GTC"),
        ),
    ],
    indirect=["entry_path"],
)
@pytest.mark.parametrize("saved", [True, False])
async def test_bracket_options(entry_path, expected, saved, monkeypatch):
    runtime, broker, model, _ = entry_path
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    model.stop = TrailingStop(2)
    entry = broker.submitted[0]
    fill = await broker.fill(entry, price=100, settle=not saved)
    if saved:
        runtime.controller.suspend_broker_work()
    await broker.commission(fill)
    if saved:
        assert runtime.book.orders.by_id(1) is None
        assert await runtime.controller.run() is SyncOutcome.OK
    initial = broker.openTrades()
    for trade in initial:
        broker.confirm_cancel(trade)
    broker.delay_submissions = True
    assert not model.restore_brackets()
    (stop,) = broker.openTrades()
    broker.acknowledge(stop)
    assert model.restore_brackets()
    for pair in (initial, broker.openTrades()):
        stop, profit = [t.order for t in pair]
        assert stop.ocaGroup == profit.ocaGroup != "wrong"
        assert (stop.orderType, stop.auxPrice) == ("TRAIL", 10)
        assert (profit.orderType, profit.lmtPrice) == ("LMT", 120)
        for order in (stop, profit):
            assert (order.action, order.totalQuantity) == ("SELL", 3)
            assert (order.outsideRth, order.tif) == expected


def test_take_profit_exports():
    from haymaker import components
    from haymaker.components import execution

    for package in (components, execution):
        assert "TakeProfitAsStopMultiple" in package.__all__
        assert package.TakeProfitAsStopMultiple is TakeProfitAsStopMultiple


@pytest.mark.parametrize("filled", [False, True])
async def test_cancelled_entry_checks_cached_fills_before_release(
    entry_path, restart_entry, filled
):
    runtime, broker, _, _ = entry_path
    await settle_events()
    entry = broker.submitted[0]
    position_id = runtime.book.positions.for_signal("alpha").position_id
    if filled:
        broker.offline_fill(entry, 1, price=100)
    broker.offline_cancel(entry)
    fresh, session, controller, _ = restart_entry(runtime, broker)
    (terminal,) = await session.reqCompletedOrdersAsync(apiOnly=False)
    terminal.order.filledQuantity = 0
    assert not terminal.fills
    if filled:
        # Only the local ID ties this separate execution to the resident order.
        session.fills()[0].execution.permId = 0

    assert await controller.sync() is SyncOutcome.OK
    assert await controller.sync() is SyncOutcome.OK
    position = fresh.book.positions.for_signal("alpha")
    protection = fresh.book.protection.for_signal("alpha")
    if filled:
        assert position.position_id == position_id
        assert position.filled_quantity == protection.entry_quantity == 1
        assert protection.entry_price == 100
        _, stop, profit = session.submitted
        assert stop.order.auxPrice == 90
        assert stop.order.totalQuantity == profit.order.totalQuantity == 1
    else:
        assert position.position_id is None
        assert not protection.protection_inputs
        assert len(session.submitted) == 1


@pytest.mark.parametrize("paid", [False, True])
async def test_partial_cancellation_restart_and_late_fee(
    entry_path, restart_entry, paid, order_saver, state_saver, caplog
):
    runtime, broker, _, _ = entry_path
    entry = broker.submitted[0]
    item = await broker.fill(entry, 1)
    if paid:
        await broker.commission(item)
    # Cancellation occurs while disconnected. Only completed history knows.
    broker.offline_cancel(entry, "ApiCancelled")
    order_saver.round_trip_bson()
    state_saver.round_trip_bson()
    fresh, session, controller, model = restart_entry(runtime, broker)
    assert await controller.run() is SyncOutcome.OK
    model.recover()
    state = fresh.book.positions._for_signal("alpha")
    assert state.target is None
    assert state.filled_quantity == state.protection.entry_quantity == 1
    assert (fresh.book.orders.by_id(1) is None) == paid
    assert len(session.submitted) == 3
    assert session.submitted[1].order.totalQuantity == 1
    await session.fill(session.submitted[1])
    restored, final, again, _ = restart_entry(fresh, session)
    assert await again.run() is SyncOutcome.OK
    if not paid:
        assert restored.book.orders.by_id(1).partial_entry_finalized
        await final.commission(item)
        assert await again.sync() is SyncOutcome.OK
        assert restored.book.orders.by_id(1) is None
    assert not restored.book.positions.by_contract()
    assert not restored.book.orders.outstanding_adjustments()
    assert len(final.submitted) == 3
    alerts = [r for r in caplog.records if "Unexpected cancellation" in r.message]
    (alert,) = alerts
    assert alert.levelname == "ERROR"
    for fact in (
        "OPEN",
        "orderId=1",
        "model=brackets",
        "owner=alpha",
        "ESU6",
        "target=3",
        "filled=1",
        "open position=1",
        "Operator attention required",
    ):
        assert fact in alert.message


async def test_local_stop_send_exception_prevents_profit(entry_path, monkeypatch):
    runtime, broker, _, _ = entry_path
    send = Mock(side_effect=RuntimeError("local send failed"))
    monkeypatch.setattr(broker, "placeOrder", send)
    await broker.fill(broker.submitted[0])
    send.assert_called_once()
    assert send.call_args.args[1].orderType == "STP"
    assert runtime.controller._trading_disabled
    assert len(broker.submitted) == 1


@pytest.mark.parametrize(
    "entry_path,index",
    [(({}, {}, 1), 1), (({}, {}, -1), 2)],
    indirect=["entry_path"],
    ids=["long-stop", "short-profit"],
)
@pytest.mark.parametrize("history", ["live", "offline", "previous_session"])
async def test_partial_bracket_fill_restart(
    entry_path, restart_entry, order_saver, state_saver, index, history
):
    runtime, broker, model, _ = entry_path
    model.oca_type = 2
    await broker.fill(broker.submitted[0])
    before = runtime.book.positions._for_signal("alpha")
    sibling = broker.submitted[3 - index]
    winner = broker.submitted[index]
    assert winner.order.ocaGroup == sibling.order.ocaGroup != ""
    assert winner.order.ocaType == sibling.order.ocaType == 2
    if history == "offline":
        broker.offline_fill(winner, 1)
    else:
        await broker.fill(winner, 1)
    assert broker.apply_oca(winner, remaining={sibling.order.orderId: 2}) == [sibling]
    if history != "offline":
        broker.deliver_oca(sibling)
        assert sibling.order.totalQuantity == sibling.orderStatus.remaining == 2
    order_saver.round_trip_bson()
    state_saver.round_trip_bson()
    fresh, session, controller, model = restart_entry(
        runtime, broker, cached_fills=[] if history == "previous_session" else None
    )
    if history == "previous_session":
        assert not session.submitted[index].fills
        controller.missing_brackets = "restore"
    assert await controller.run() is SyncOutcome.OK
    model.recover()
    assert await controller.sync() is SyncOutcome.OK
    state = fresh.book.positions._for_signal("alpha")
    assert (
        state.target_quantity
        == state.filled_quantity
        == (2 if before.filled_quantity > 0 else -2)
    )
    assert state.protection == before.protection
    assert len(session.submitted) == 3 and not session.cancellations
    assert all(t.orderStatus.remaining == 2 for t in session.openTrades())


@pytest.mark.parametrize(
    "policy, sparse", [("remove", False), ("remove", True), ("ignore", False)]
)
async def test_partial_stop_after_sibling_cancel(
    entry_path, restart_entry, policy, sparse
):
    """The next session still has a working GTC stop without the earlier fill."""
    runtime, broker, _, _ = entry_path
    await broker.fill(broker.submitted[0])
    _, stop, profit = broker.submitted
    assert stop.order.ocaType == 1 and stop.order.tif == "GTC"
    await broker.fill(stop, 1)
    assert broker.apply_oca(stop) == [profit]
    broker.deliver_oca(profit)
    assert not broker.cancellations
    fresh, session, controller, model = restart_entry(runtime, broker, cached_fills=[])
    controller.missing_brackets = policy
    (stop,) = session.openTrades()
    assert not stop.fills
    assert stop.orderStatus.remaining == 2
    if sparse:
        # openOrder creates a Trade before orderStatus supplies the quantities.
        stop.orderStatus.filled = stop.orderStatus.remaining = 0
    assert await controller.run() is SyncOutcome.OK
    model.recover()
    assert await controller.sync() is SyncOutcome.OK
    assert fresh.book.orders.by_id(stop.order.orderId).signed_working_quantity == -2
    assert not BracketSync(controller).exposed_positions
    assert len(session.submitted) == 3 and not session.cancellations
    assert not stop.fills

    model.accept(
        PositionTarget(
            signal_key="alpha",
            contract=stop.contract,
            target_quantity=0,
            intent=TargetIntent.CLOSE,
        )
    )
    close = session.submitted[-1].order
    assert close.action == "SELL" and close.totalQuantity == 2
    assert close.ocaGroup == stop.order.ocaGroup and close.ocaType == 1
    last = await session.fill(stop)
    assert (last.execution.shares, last.execution.cumQty) == (2, 3)
    assert not session.openTrades() and not session.positions()
    assert not session.cancellations and len(session.submitted) == 4
    assert fresh.book.positions.filled_quantity(stop.contract) == 0


@pytest.mark.parametrize(
    "broker_net, policy", [(0, "fail"), (3, "fail"), (-3, "fail"), (-3, "correct")]
)
async def test_partial_entry_only_defers_explainable_positions(
    entry_path, monkeypatch, broker_net, policy
):
    runtime, broker, _, _ = entry_path
    controller = runtime.controller
    controller.position_mismatch_policy = policy
    controller.sync_resync_delay = 0
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    (entry,) = broker.submitted
    await broker.fill(entry, 1)
    broker.quantities[entry.contract] = broker_net
    outcome = await controller.sync()
    assert runtime.book.positions.filled_quantity(entry.contract) == 1
    if broker_net < 0:
        assert outcome is SyncOutcome.FAILED
        assert controller._trading_disabled
    else:
        assert outcome is SyncOutcome.OK
        assert controller._scheduled and controller._deadline
        broker.quantities[entry.contract] = 1
        await broker.fill(entry, 2)
        assert await wait_for_condition(lambda: broker.position_requests >= 2)
        assert not controller._trading_disabled


async def test_partial_stop_before_status(entry_path):
    runtime, broker, model, _ = entry_path
    model.take_profit = None
    await broker.fill(broker.submitted[0])
    stop = broker.submitted[1]
    broker.execute(stop, 1)
    assert runtime.book.positions.for_signal("alpha").filled_quantity == 2
    assert stop.orderStatus.remaining == 3
    findings = BracketSync(runtime.controller)
    broker.report_status(stop)
    assert not findings.exposed_positions and not findings.missing_brackets


async def test_partial_bracket_fill_oversized_sibling(entry_path, restart_entry):
    runtime, broker, model, _ = entry_path
    model.oca_type = 2
    await broker.fill(broker.submitted[0])
    _, stop, profit = broker.submitted
    await broker.fill(stop, 1)
    assert profit.order.totalQuantity == 3
    fresh, session, controller, _ = restart_entry(runtime, broker)
    controller.missing_brackets = "restore"
    assert await controller.run() is SyncOutcome.FAILED
    assert controller._trading_disabled
    assert fresh.book.targets.for_signal("alpha").target_quantity == 2
    assert len(session.submitted) == 3 and not session.cancellations


@pytest.mark.parametrize("cold", [False, True])
@pytest.mark.parametrize("net", [3, 2])
async def test_missing_entry_status_after_disconnect(
    entry_path, restart_entry, order_saver, state_saver, monkeypatch, cold, net
):
    """Executions and a matching net cannot prove a missing order's status."""
    runtime, broker, _, _ = entry_path
    runtime.book.publish_identity(
        mode=runtime.controller.execution_mode, account="test"
    )
    (entry,) = broker.submitted
    assert await wait_for_condition(lambda: entry.orderStatus.status == "Submitted")
    item = broker.execute(entry)
    assert runtime.book.positions.filled_quantity(entry.contract) == 3
    assert entry.orderStatus.status == "Submitted"
    broker.quantities[entry.contract] = net
    if cold:
        order_saver.round_trip_bson()
        state_saver.round_trip_bson()
        runtime, broker, controller, _ = restart_entry(runtime, broker)
    else:
        controller = runtime.controller
        controller.suspend_broker_work()
        broker.reconnect()
        monkeypatch.setattr(broker, "isConnected", lambda: True)
    broker.completed_orders = []
    controller.sync_resync_delay = 0
    assert not broker.trades()
    assert [f.execution.execId for f in broker.fills()] == [item.execution.execId]
    outcome = await (controller.run() if cold else controller.sync())
    assert outcome is SyncOutcome.FAILED and controller._trading_disabled
    assert not broker.openTrades() and len(broker.submitted) == 1
    owner = runtime.book.orders.by_id(entry.order.orderId)
    assert owner.trade.orderStatus.status == "Submitted"
    assert owner.discrepancy["broker_quantity"] == net
    assert owner.discrepancy["book_quantity"] == 3
    assert [f.execution.execId for f in owner.fills] == [item.execution.execId]
    assert runtime.book.positions.filled_quantity(entry.contract) == 3
