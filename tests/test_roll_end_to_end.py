"""Independent real-Controller roll scenarios, driven only at the IB boundary."""

import asyncio
import runpy
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Event

import ib_insync as ibi
import pytest
from helpers import wait_for_condition
from runtime_helpers import replace_signal_state, read_positions
from signal_execution_harness import PositionBroker, settle_events

from haymaker.async_wrappers import QueueProcessingError
from haymaker.book import Book, FutureRollStage
from haymaker.components import (
    AbstractBracketLeg,
    BracketExecutionModel,
    ExecutionRouter,
    ExecutionRule,
    RealTimeBarsStreamer,
    contract_is,
    FixedStop,
    TargetIntent,
    PositionTarget,
    SerialTargetExecutionModel,
    Signal,
    SignalType,
    StandardOrderRole,
    TakeProfitAsStopMultiple,
)
from haymaker.contract_registry import ContractRegistry
from haymaker.controller import Controller
from haymaker.controller.controller import SyncOutcome
from haymaker.controller.reset import Reset
from haymaker.details_processor import Details
from haymaker.enums import ActiveNext

EXAMPLES = Path(__file__).parents[1] / "docs/examples"
ES = ibi.Future("ES", exchange="CME")
BEFORE_MARGIN = datetime(2026, 9, 1)
IN_MARGIN = datetime(2026, 9, 11)
ROLL_DAY = datetime(2026, 9, 15)
DECEMBER_MARGIN = datetime(2026, 12, 11)


def _roll(controller):
    controller.contract_registry.today = ROLL_DAY
    controller.future_roller.roll()


async def _wait_for_roll(rolling, stage):
    runtime, _, controller, (old, _, _) = rolling
    key = runtime.contract_registry.series_key(old)
    assert await wait_for_condition(
        lambda: runtime.book.rolls.for_series(key).stage is stage
    )
    if controller._extra_sync:
        await controller._extra_sync


def apply_day_preset(broker, trade):
    if trade.order.orderType == "MKT" and not trade.order.tif:
        wrapper = broker.wrapper
        wrapper.trades[wrapper.clientId, trade.order.orderId] = trade
        wrapper.error(trade.order.orderId, 10349, "Preset applied DAY", "")


async def test_blank_market_tif_triggers_wrapper_cancellation():
    broker = PositionBroker()
    trade = broker.placeOrder(ibi.Bag(), ibi.MarketOrder("BUY", 1))
    apply_day_preset(broker, trade)
    assert trade.orderStatus.status == "Cancelled"


@pytest.fixture
def day_preset(rolling, monkeypatch):
    broker = rolling[1]
    place = broker.placeOrder

    def submit(contract, order):
        trade = place(contract, order)
        asyncio.get_running_loop().call_soon(apply_day_preset, broker, trade)
        return trade

    monkeypatch.setattr(broker, "placeOrder", submit)


@pytest.mark.parametrize(
    "unavailable", ["disconnected", "startup", "recovering", "syncing"]
)
async def test_daily_roll_defers_unavailable_state_without_persisting_block(
    rolling, monkeypatch, unavailable
):
    """Process timers cannot convert an empty outage cache into durable damage."""
    runtime, broker, controller, (old, _, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    model.onData(PositionTarget(contract=ES, target_quantity=2))
    await broker.fill(broker.submitted[-1])
    original_positions = broker.positions
    monkeypatch.setattr(broker, "positions", lambda: [])
    if unavailable == "disconnected":
        monkeypatch.setattr(broker, "isConnected", lambda: False)
        broker.disconnectedEvent.emit()
    elif unavailable == "startup":
        controller.suspend_broker_work()
    elif unavailable == "recovering":
        event = asyncio.Event()
        event.set()
        controller.set_sync_abort_event(event)
    else:
        await controller._sync_lock.acquire()
    runtime.contract_registry.today = ROLL_DAY
    controller.roll_futures()
    assert runtime.book.rolls.all() == ()
    assert len(broker.submitted) == 1
    monkeypatch.setattr(broker, "positions", original_positions)
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    if unavailable == "recovering":
        event.clear()
    if unavailable == "syncing":
        controller._sync_lock.release()
    assert await controller.sync() is SyncOutcome.OK
    controller.roll_futures()
    await controller._extra_sync
    assert isinstance(broker.submitted[-1].contract, ibi.Bag)


@pytest.mark.parametrize("close_first", [False, True])
@pytest.mark.parametrize("delivery", ["normal", "pending_cancel", "history"])
async def test_signal_roll_refreshes_after_pending_entry_or_close(
    rolling, close_first, delivery
):
    """Pending entry grows the roll; pending close removes it without a BAG."""
    runtime, broker, controller, (old, active, _) = rolling
    model = BracketExecutionModel("alpha", name="brackets", stop=FixedStop(2))
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    entry = broker.submitted[-1]
    await broker.fill(entry, 1)
    if close_first:
        await broker.fill(entry, 1)
        model.onData(
            PositionTarget(
                signal_key="alpha",
                contract=ES,
                target_quantity=0,
                intent=TargetIntent.CLOSE,
            )
        )
    pending = broker.submitted[-1]
    _roll(controller)
    await settle_events()
    key = runtime.contract_registry.series_key(old)
    assert (
        runtime.book.rolls.for_series(key).stage
        is FutureRollStage.WAITING_FOR_ACTIVE_WORK
    )
    if delivery == "history":
        controller._broker_ready = False
        broker.offline_fill(pending)
        broker.reconnect()
        assert await controller.sync() is SyncOutcome.OK
    else:
        if delivery == "pending_cancel":
            broker.delay_cancellations = True
            broker.cancelOrder(pending.order)
            broker.delay_cancellations = False
            assert pending.orderStatus.status == "PendingCancel"
        await broker.fill_with_delayed_status(pending)
    await settle_events()
    if close_first:
        assert not any(isinstance(t.contract, ibi.Bag) for t in broker.submitted)
        assert runtime.book.rolls.for_series(key).stage is FutureRollStage.COMPLETE
        assert runtime.book.positions._for_signal("alpha").filled_quantity == 0
    else:
        combo = broker.submitted[-1]
        assert isinstance(combo.contract, ibi.Bag)
        assert combo.order.totalQuantity == 2
        (stop,) = runtime.book.orders.query(role="STOP_LOSS", contract=old)
        assert stop.trade.orderStatus.status == "Cancelled"
        assert stop.orderId < combo.order.orderId
        assert stop.signed_total_quantity == -2
        await broker.fill(combo)
        assert (
            runtime.book.positions._for_signal("alpha").filled_quantity
            == broker.quantities[active]
            == 2
        )
        assert runtime.book.rolls.for_series(key).stage is FutureRollStage.COMPLETE
        assert len(runtime.book.orders.active(role="STOP_LOSS", contract=active)) == 1


@pytest.mark.parametrize("reconnect", [False, True])
async def test_waiting_entry_needs_acknowledged_brackets_before_cancellation(
    rolling, reconnect
):
    runtime, broker, controller, (old, _, _) = rolling
    model = _group_models(runtime)["alpha"]
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    (entry,) = broker.submitted
    await broker.fill(entry, 1)
    _roll(controller)
    broker.delay_submissions = broker.delay_cancellations = True
    await broker.fill(entry, 1)
    stop, profit = broker.submitted[1:]
    assert (
        runtime.book.rolls.for_signal("alpha").stage
        is FutureRollStage.WAITING_FOR_ACTIVE_WORK
    )
    broker.acknowledge(stop, "PreSubmitted")
    await settle_events()
    if reconnect:
        controller.suspend_broker_work()
        assert await controller.sync() is SyncOutcome.OK
        await settle_events()
    assert not broker.cancellations and not _spreads(broker)
    broker.acknowledge(profit)
    await settle_events()
    assert broker.cancellations == [stop, profit]
    for trade in broker.cancellations:
        broker.confirm_cancel(trade)
    await settle_events()
    (bag,) = _spreads(broker)
    assert bag.order.totalQuantity == 2 and not controller._trading_disabled


async def test_signal_roll_rejects_replaced_position_before_submission(rolling):
    """Recovery cannot use an old position's plan for a new position."""
    runtime, broker, controller, (old, _, _) = rolling
    model = BracketExecutionModel("alpha", name="brackets", stop=FixedStop(2))
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    entry = broker.submitted[-1]
    await broker.fill(entry, 1)
    _roll(controller)
    await settle_events()
    key = runtime.contract_registry.series_key(old)
    # Simulate incompatible restored position state, not a normal fill transition.
    runtime.book._update_signal_state(
        replace_signal_state(
            runtime.book.positions._for_signal("alpha"), position_id="different"
        )
    )
    await broker.fill(entry, 1)
    assert runtime.book.rolls.for_series(key).stage is FutureRollStage.BLOCKED
    assert not any(isinstance(t.contract, ibi.Bag) for t in broker.submitted)


@pytest.fixture
def rolling(atom_runtime_factory, monkeypatch):
    """Qualify a full real registry chain and install the independent broker."""
    chain = [
        ibi.Future(
            "ES",
            conId=index,
            exchange="CME",
            currency="USD",
            multiplier="50",
            localSymbol=f"ES-{index}",
            lastTradeDateOrContractMonth=expiry,
        )
        for index, expiry in enumerate(("20260918", "20261218", "20270319"), 1)
    ]
    registry = ContractRegistry(today=BEFORE_MARGIN)
    registry.register_contract_spec(ES)
    registry.reset_data(
        [
            [
                ibi.ContractDetails(contract=c, timeZoneId="UTC", minTick=0.25)
                for c in chain
            ]
        ]
    )
    monkeypatch.setattr(Details, "is_open", lambda self: True)
    broker = PositionBroker()
    broker.register_contracts(*chain)
    runtime = atom_runtime_factory(ib=broker, contract_registry=registry)
    controller = Controller(trader=runtime.trader)
    runtime.bind_controller(controller)
    controller._broker_ready = True
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    return runtime, broker, controller, chain


@pytest.mark.parametrize("auto_roll_futures", [True, False])
async def test_target_address_must_match_the_registered_declaration(
    rolling, auto_roll_futures
):
    runtime, broker, _, (old, _, _) = rolling
    runtime.contract_registry.today = IN_MARGIN
    model = SerialTargetExecutionModel(which_contract=ActiveNext.ACTIVE)
    router = ExecutionRouter([], default_model=model)
    wrong = old if auto_roll_futures else ES
    with pytest.raises(ValueError, match="contract_spec|conId"):
        router.onData(PositionTarget(contract=wrong, target_quantity=1))
    with pytest.raises((KeyError, ValueError), match="registered"):
        model.onData(
            PositionTarget(
                contract=ibi.Future("ES", exchange="CME", conId=99), target_quantity=1
            )
        )
    assert not broker.submitted and not runtime.book.targets.all()
    router.onData(
        PositionTarget(contract=ES if auto_roll_futures else old, target_quantity=1)
    )
    (trade,) = broker.openTrades()
    assert trade.contract == old
    await broker.fill(trade)
    assert runtime.book.positions.by_contract() == {old: 1}


async def test_contract_early_entry_reduces_the_oldest_holding_then_rolls(
    rolling, state_saver
):
    runtime, broker, controller, (old, active, _) = rolling
    stream = RealTimeBarsStreamer(ES, "TRADES", useRTH=False)
    details = stream.contract_details
    model = SerialTargetExecutionModel(name="serial")
    runtime.book.publish_identity(mode=controller.execution_mode)
    router = ExecutionRouter([ExecutionRule(predicate=contract_is(ES), model=model)])
    reached = []
    router.feedbackEvent += reached.append
    first = PositionTarget(contract=ES, target_quantity=4)
    router.onData(first)
    (entry,) = broker.openTrades()
    assert entry.contract == stream.contract == old
    await broker.fill(entry)
    runtime.contract_registry.today = IN_MARGIN
    increase = replace(
        first, target_quantity=6, created_at=first.created_at + timedelta(seconds=1)
    )
    router.onData(increase)
    (second,) = broker.openTrades()
    assert (second.contract, second.order.action, second.order.totalQuantity) == (
        active,
        "BUY",
        2,
    )
    assert stream.contract == old and stream.contract_details is details
    assert runtime.contract_registry.get_details(second.contract) is not details
    assert model.contract is None
    await broker.fill(second)
    _check_endpoints(rolling, state_saver, 4, 2)
    controller.future_roller.roll()
    assert not _spreads(broker)
    reduce = replace(
        increase,
        target_quantity=3,
        created_at=increase.created_at + timedelta(seconds=1),
    )
    router.onData(reduce)
    (sale,) = broker.openTrades()
    assert (sale.contract, sale.order.action, sale.order.totalQuantity) == (
        old,
        "SELL",
        3,
    )
    await broker.fill(sale)
    _check_endpoints(rolling, state_saver, 1, 2)
    decision = runtime.book.targets.for_contract(ES)
    assert await controller.verify_target_integrity(reduce, model.name)
    assert not await controller.verify_target_integrity(increase, model.name)
    _roll(controller)
    (combo,) = _spreads(broker)
    state = runtime.book.rolls.for_contract(old)
    assert state.stage is FutureRollStage.ROLL_ORDER_ACTIVE
    assert state.net_quantity == combo.order.totalQuantity == 1
    assert runtime.book.targets.for_contract(ES) == decision
    await broker.fill(combo)
    _check_endpoints(rolling, state_saver, 0, 3)
    assert runtime.book.targets.for_contract(ES) == decision
    assert reached == [first, increase, reduce]
    assert len(broker.submitted) == 4


async def test_new_entry_role_waits_for_the_original_adjustment(
    rolling, restart_runtime
):
    runtime, broker, controller, (old, active, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    original = PositionTarget(contract=ES, target_quantity=4)
    model.onData(original)
    (entry,) = broker.openTrades()
    await broker.fill(entry, 1)
    runtime.contract_registry.today = IN_MARGIN
    latest = replace(
        original,
        target_quantity=6,
        created_at=original.created_at + timedelta(seconds=1),
    )
    model.onData(latest)
    assert broker.submitted == [entry] and entry.contract == old

    runtime, broker, controller, _ = restart_runtime(rolling)
    model = SerialTargetExecutionModel(name="serial")
    reached = []
    model.targetReachedEvent += reached.append
    assert await controller.run() is SyncOutcome.OK
    model.recover()
    (pending,) = broker.openTrades()
    assert pending.contract == old and pending.order.orderId == entry.order.orderId
    await broker.fill(pending, 3)
    (increase,) = broker.openTrades()
    assert increase.contract == active and increase.order.totalQuantity == 2
    await broker.fill(increase)
    assert reached == [latest]
    assert runtime.book.positions.by_contract() == {old: 4, active: 2}
    assert len(broker.submitted) == 2


def _manual_sale(
    broker: PositionBroker, contract: ibi.Contract, quantity: int, order_id: int = -1
) -> ibi.Trade:
    trade = ibi.Trade(
        contract=contract,
        order=ibi.MarketOrder(
            "SELL", quantity, orderId=order_id, permId=10000 + order_id
        ),
        orderStatus=ibi.OrderStatus(
            status=ibi.OrderStatus.Submitted, remaining=quantity
        ),
    )
    broker.register_order(trade)
    return trade


async def test_manual_close_of_one_expiry_leaves_the_other_holding_alone(
    rolling, restart_runtime
):
    runtime, broker, controller, (old, active, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    model.onData(PositionTarget(contract=ES, target_quantity=4))
    await broker.fill(broker.submitted[-1])
    runtime.contract_registry.today = IN_MARGIN
    target = PositionTarget(contract=ES, target_quantity=6)
    model.onData(target)
    await broker.fill(broker.submitted[-1])
    controller.verify_broker_account(tuple(broker.positions()))
    manual = _manual_sale(broker, old, 4)
    await broker.fill(manual, 2)
    assert not model.accept(target)
    model.recover()
    assert runtime.book.positions.by_contract() == {old: 2, active: 2}
    await broker.fill(manual, 2)
    assert await controller.sync()
    model.recover()
    assert not runtime.book.targets.all()
    assert runtime.book.positions.by_contract() == {active: 2}
    assert len(broker.submitted) == 3 and not broker.openTrades()

    runtime, broker, controller, _ = restart_runtime(rolling)
    model = SerialTargetExecutionModel(name="serial")
    assert await controller.run() is SyncOutcome.OK
    model.recover()
    final = _manual_sale(broker, active, 2, order_id=-2)
    await broker.fill(final, 1)
    assert runtime.book.positions.by_contract() == {active: 1}
    assert not runtime.book.targets.all()
    await broker.fill(final, 1)
    assert await controller.sync() is SyncOutcome.OK
    assert runtime.book.targets.for_contract(ES).target_quantity == 0
    assert not runtime.book.positions.by_contract() and not broker.positions()
    assert len(broker.submitted) == 4 and not controller._trading_disabled


@pytest.mark.parametrize("reverse", [True, False])
async def test_short_reduction_flattens_each_expiry_before_reopening(rolling, reverse):
    runtime, broker, _, (old, active, later) = rolling
    model = SerialTargetExecutionModel()
    model.onData(PositionTarget(contract=ES, target_quantity=-4))
    await broker.fill(broker.submitted[-1])
    runtime.contract_registry.today = IN_MARGIN
    model.onData(PositionTarget(contract=ES, target_quantity=-6))
    await broker.fill(broker.submitted[-1])
    model.onData(PositionTarget(contract=ES, target_quantity=-3))
    (reduction,) = broker.openTrades()
    assert (
        reduction.contract,
        reduction.order.action,
        reduction.order.totalQuantity,
    ) == (old, "BUY", 3)
    await broker.fill(reduction)
    model.onData(PositionTarget(contract=ES, target_quantity=3))
    (close_old,) = broker.openTrades()
    assert close_old.contract == old and close_old.order.totalQuantity == 1
    await broker.fill(close_old)
    (close_new,) = broker.openTrades()
    assert close_new.contract == active and close_new.order.totalQuantity == 2
    runtime.contract_registry.today = DECEMBER_MARGIN
    model.onData(PositionTarget(contract=ES, target_quantity=2 if reverse else 0))
    assert broker.openTrades() == [close_new]
    await broker.fill_with_delayed_status(close_new)
    assert not runtime.book.positions.by_contract()
    if reverse:
        (opening,) = broker.openTrades()
        assert (
            opening.contract,
            opening.order.action,
            opening.order.totalQuantity,
        ) == (later, "BUY", 2)
        await broker.fill(opening)
        assert runtime.book.positions.by_contract() == {later: 2}
    assert not broker.openTrades()


@pytest.mark.parametrize("reject_close", [True, False])
async def test_roll_after_rejected_contract_decision(
    rolling, reject_close, restart_runtime, state_saver, caplog
):
    runtime, broker, controller, (old, active, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    runtime.book.publish_identity(mode=controller.execution_mode)
    model.onData(PositionTarget(contract=ES, target_quantity=2))
    broker.acknowledge(broker.submitted[-1])
    await broker.commission(await broker.fill(broker.submitted[-1]))
    runtime.contract_registry.today = IN_MARGIN
    if not reject_close:
        model.onData(PositionTarget(contract=ES, target_quantity=6))
        broker.acknowledge(broker.submitted[-1])
        await broker.commission(await broker.fill(broker.submitted[-1]))
        _check_endpoints(rolling, state_saver, 2, 4)
    broker.delay_submissions = True
    model.onData(PositionTarget(contract=ES, target_quantity=0 if reject_close else 10))
    (refused,) = broker.openTrades()
    assert refused.contract == (old if reject_close else active)
    broker.reject(refused)
    await settle_events()
    assert runtime.book.orders.rejection_count(model.name) == 1
    assert "Unexpected cancellation" not in caplog.text
    assert not runtime.book.targets.all() and not runtime.book.orders.query()
    rolling = restart_runtime(rolling)
    runtime, broker, controller, _ = rolling
    model = SerialTargetExecutionModel(name="serial")
    assert await controller.run() is SyncOutcome.OK
    model.recover()
    _roll(controller)
    (combo,) = _spreads(broker)
    assert combo.order.action == "BUY" and combo.order.totalQuantity == 2
    await broker.fill(combo)
    model.recover()
    _roll(controller)
    _check_endpoints(rolling, state_saver, 0, 2 if reject_close else 6)
    assert not runtime.book.targets.all()
    assert len(broker.submitted) == (3 if reject_close else 4)
    assert not broker.openTrades()


@pytest.fixture
async def waiting_roll(rolling):
    runtime, broker, controller, (old, _, _) = rolling
    model = SerialTargetExecutionModel()
    model.onData(PositionTarget(contract=ES, target_quantity=2))
    await broker.fill(broker.submitted[-1])
    model.onData(PositionTarget(contract=ES, target_quantity=3))
    (pending,) = broker.openTrades()
    broker.acknowledge(pending)
    _roll(controller)
    assert (
        runtime.book.rolls.for_contract(old).stage
        is FutureRollStage.WAITING_FOR_ACTIVE_WORK
    )
    broker.offline_fill(pending)
    return rolling


async def test_reset_liquidates_without_resuming_a_waiting_roll(
    waiting_roll, order_saver, state_saver, monkeypatch
):
    _, previous, _, (old, _, _) = waiting_roll
    broker = previous.restarted()
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    reset = Reset(broker, 1)
    run = asyncio.create_task(reset.run())
    assert await wait_for_condition(lambda: len(broker.submitted) == 3)
    close = broker.submitted[-1]
    assert (close.contract, close.order.action, close.order.totalQuantity) == (
        old,
        "SELL",
        3,
    )
    await broker.fill(close)
    await run
    assert not _spreads(broker) and not broker.positions() and not broker.openTrades()

    def restore():
        return Book(
            order_saver=order_saver,
            state_saver=state_saver,
            restore=True,
            save_async=False,
        )

    await reset.reconcile(restore())
    book = restore()
    assert not book.positions.by_contract() and not book.targets.all()
    assert not book.rolls.all(active_only=True)
    info = book.orders.match_trade(close)
    assert info.role == "LIQUIDATION" and info.contract_spec_key
    assert info.execution_model_name == SerialTargetExecutionModel.__name__
    assert info.executed_quantity == 3


async def test_startup_with_adjustment_filled_offline_and_waiting_roll(
    waiting_roll, restart_runtime
):
    runtime, broker, controller, (old, active, _) = restart_runtime(waiting_roll)
    model = SerialTargetExecutionModel()
    run = asyncio.create_task(controller.run())
    assert await wait_for_condition(lambda: len(broker.submitted) == 3)
    entry, increase, trade = broker.submitted
    assert entry.isDone() and increase.isDone()
    assert runtime.book.positions.by_contract() == {old: 3}
    assert isinstance(trade.contract, ibi.Bag) and trade.order.totalQuantity == 3
    await broker.fill(trade)
    assert await run is SyncOutcome.OK
    model.recover()
    await settle_events()
    assert runtime.book.positions.by_contract() == {active: 3}
    assert not runtime.book.rolls.all(active_only=True)
    assert not broker.openTrades() and len(broker.submitted) == 3


@pytest.mark.parametrize("auto_roll_futures", [True, False])
async def test_cancelled_adjustment_ends_the_decision(
    rolling, restart_runtime, auto_roll_futures, caplog
):
    runtime, broker, controller, (old, active, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    reached = []
    model.targetReachedEvent += reached.append
    decision = PositionTarget(
        contract=ES if auto_roll_futures else old, target_quantity=4
    )
    model.onData(decision)
    (entry,) = broker.openTrades()
    broker.acknowledge(entry)
    await broker.fill(entry, 1)
    broker.confirm_cancel(entry)
    broker.orderStatusEvent.emit(entry)
    await settle_events()
    assert not reached and not runtime.book.targets.all()
    assert runtime.book.positions.by_contract() == {old: 1}
    runtime.contract_registry.today = IN_MARGIN
    runtime, broker, controller, _ = restart_runtime(rolling)
    model = SerialTargetExecutionModel(name="serial")
    assert await controller.run() is SyncOutcome.OK
    model.recover()
    assert not broker.openTrades() and len(broker.submitted) == 1
    assert runtime.book.orders.rejection_count(model.name) == 0
    assert not await controller.verify_target_integrity(decision, model.name)
    assert not model.accept(decision)
    assert not model.accept(
        replace(
            decision,
            target_quantity=-1,
            created_at=decision.created_at - timedelta(seconds=1),
        )
    )
    assert not runtime.book.targets.all() and len(broker.submitted) == 1
    (alert,) = [r for r in caplog.records if "Unexpected cancellation" in r.message]
    assert alert.levelname == "ERROR"
    for fact in (
        "TARGET_ADJUSTMENT",
        "orderId=1",
        "model=serial",
        "ES-1",
        "target=4",
        "filled=1",
        "open position=1",
        "Operator attention required",
    ):
        assert fact in alert.message
    model.onData(
        replace(decision, created_at=decision.created_at + timedelta(seconds=1))
    )
    (new,) = broker.openTrades()
    assert new.contract == (active if auto_roll_futures else old)
    assert new.order.totalQuantity == 3
    await broker.fill(new)
    assert runtime.book.positions.by_contract() == (
        {old: 1, active: 3} if auto_roll_futures else {old: 4}
    )


@pytest.mark.parametrize("auto_roll_futures", [True, False])
async def test_cancelled_reversal_close_leaves_brackets(
    rolling, restart_runtime, auto_roll_futures, caplog
):
    runtime, broker, controller, (old, active, _) = rolling
    runtime.contract_registry.today = IN_MARGIN
    model = BracketExecutionModel(
        "alpha",
        name="brackets",
        stop=FixedStop(2),
        which_contract=ActiveNext.ACTIVE,
        oca_type=2,
    )
    opening = PositionTarget(
        signal_key="alpha",
        contract=ES if auto_roll_futures else old,
        target_quantity=2,
        intent=TargetIntent.OPEN,
        metadata={"atr": 5},
    )
    model.onData(opening)
    (entry,) = broker.openTrades()
    assert entry.contract == old
    await broker.fill(entry)
    (stop,) = broker.openTrades()
    position_id = runtime.book.positions.for_signal("alpha").position_id
    reversal = replace(
        opening,
        contract=ES if auto_roll_futures else active,
        target_quantity=-2,
        intent=TargetIntent.REVERSE,
        created_at=opening.created_at + timedelta(seconds=1),
    )
    model.onData(reversal)
    close = broker.submitted[-1]
    assert close.contract == old
    broker.acknowledge(close)
    await broker.fill(close, 1)
    for sibling in broker.apply_oca(close, remaining={stop.order.orderId: 1}):
        broker.deliver_oca(sibling)
    broker.confirm_cancel(close)
    await settle_events()
    assert broker.openTrades() == [stop] and stop.order.totalQuantity == 1
    assert runtime.book.targets.for_signal("alpha") is None
    runtime, broker, controller, _ = restart_runtime(rolling)
    model = BracketExecutionModel(
        "alpha", name="brackets", stop=FixedStop(2), oca_type=2
    )
    assert await controller.run() is SyncOutcome.OK
    model.recover()
    assert runtime.book.positions.by_contract() == {old: 1}
    assert runtime.book.positions.for_signal("alpha").position_id == position_id
    assert len(broker.submitted) == 3
    assert not model.accept(reversal)
    assert not model.accept(opening)
    assert runtime.book.targets.for_signal("alpha") is None
    (surviving_stop,) = broker.openTrades()
    assert (
        surviving_stop.order.orderId == stop.order.orderId
        and surviving_stop.order.totalQuantity == 1
    )
    (alert,) = [r for r in caplog.records if "Unexpected cancellation" in r.message]
    assert alert.levelname == "ERROR"
    for fact in (
        "CLOSE",
        "orderId=3",
        "model=brackets",
        "owner=alpha",
        "ES-1",
        "target=-2",
        "filled=1",
        "open position=1",
        "Operator attention required",
    ):
        assert fact in alert.message
    caplog.clear()
    fresh = replace(reversal, created_at=reversal.created_at + timedelta(seconds=1))
    model.onData(fresh)
    await broker.fill(broker.submitted[-1], settle=False)
    await asyncio.sleep(0)  # Controller resumes the reversal after terminal accounting.
    assert surviving_stop.orderStatus.status == "Cancelled"
    new = broker.submitted[-1]
    assert new.contract == active and new.order.action == "SELL"
    assert runtime.book.positions.for_signal("alpha").position_id != position_id
    await broker.fill(new)
    assert runtime.book.positions.by_contract() == {active: -2}
    assert await controller.verify_target_integrity(fresh, model.name)
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


@pytest.mark.parametrize("auto_roll_futures", [True, False])
async def test_rejected_close_keeps_manual_owner(
    rolling, restart_runtime, auto_roll_futures, state_saver, order_saver
):
    runtime, broker, controller, (old, _, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    runtime.book.publish_identity(mode=controller.execution_mode)
    address = ES if auto_roll_futures else old
    opening = PositionTarget(contract=address, target_quantity=2)
    model.onData(opening)
    await broker.commission(await broker.fill(broker.submitted[0]))
    close = replace(
        opening, target_quantity=0, created_at=opening.created_at + timedelta(seconds=1)
    )
    model.onData(close)
    await settle_events()
    broker.reject(broker.submitted[-1])
    await settle_events()
    order_saver.round_trip_bson()
    state_saver.round_trip_bson()
    runtime, broker, controller, _ = restart_runtime(rolling)
    model = SerialTargetExecutionModel(name="serial")
    assert await controller.run() is SyncOutcome.OK
    assert not runtime.book.orders.query()
    assert not model.accept(close) and not model.accept(opening)
    assert not runtime.book.targets.all()
    await broker.fill(_manual_sale(broker, old, 2))
    assert await controller.sync() is SyncOutcome.OK
    target = runtime.book.targets.for_contract(address)
    assert target.target_quantity == 0 and target.execution_model_name == "serial"
    assert not model.accept(close)
    assert not runtime.book.positions.by_contract() and not broker.positions()
    assert len(broker.submitted) == 3 and not controller._trading_disabled


async def test_shared_allocation_example(rolling, restart_runtime):
    runtime, broker, controller, (old, _, _) = rolling
    cls = runpy.run_path(str(EXAMPLES / "shared_allocation.py"))["SharedAllocation"]

    def compose():
        portfolio = cls()
        model = SerialTargetExecutionModel(name="es")
        router = ExecutionRouter(
            [ExecutionRule(predicate=contract_is(ES), model=model)]
        )
        portfolio.connect(router)
        model.dataEvent += lambda target, name: accepted.append(target.target_quantity)
        return portfolio

    def send(key, value):
        portfolio.onData(
            Signal(
                signal_key=key, contract=ES, value=value, signal_type=SignalType.STATE
            )
        )

    accepted = []
    portfolio = compose()
    runtime.book.publish_identity(mode=controller.execution_mode)
    portfolio.onStart({})
    send("fast", 2)
    send("slow", -1)
    (entry,) = broker.submitted
    assert (entry.order.action, entry.order.totalQuantity) == ("BUY", 2)
    broker.acknowledge(entry)
    runtime, broker, controller, _ = restart_runtime(rolling)
    portfolio = compose()
    assert await controller.run() is SyncOutcome.OK
    portfolio.onStart({})
    send("fast", 1)
    assert accepted == [2, 1, 0]
    (working,) = broker.openTrades()
    await broker.fill(working)
    (close,) = broker.openTrades()
    assert (close.contract, close.order.action, close.order.totalQuantity) == (
        old,
        "SELL",
        2,
    )
    await broker.fill(close)
    assert not runtime.book.positions.by_contract() and broker.quantities[old] == 0


@pytest.mark.parametrize("auto_roll_futures", [False])
@pytest.mark.parametrize("offline", [False, True])
async def test_two_expiries_example(
    rolling, restart_runtime, auto_roll_futures, offline
):
    runtime, broker, controller, (old, current, following) = rolling
    cls = runpy.run_path(str(EXAMPLES / "two_expiries.py"))["TwoExpiries"]

    def compose(*, with_feedback=True):
        portfolio = cls()
        model = SerialTargetExecutionModel(name="pair")
        router = ExecutionRouter([], default_model=model)
        portfolio.connect(router)
        if not with_feedback:
            router.feedbackEvent.disconnect(portfolio.onFeedback)
        return portfolio

    def rebalance(contract):
        portfolio.onData(
            Signal(
                signal_key="pair",
                contract=contract,
                value=1,
                signal_type=SignalType.EVENT,
            )
        )

    runtime.contract_registry.today = IN_MARGIN
    portfolio = compose()
    runtime.book.publish_identity(mode=controller.execution_mode)
    portfolio.onStart({})
    rebalance(old)
    for trade in broker.openTrades():
        await broker.fill(trade)
    assert runtime.book.positions.by_contract() == {old: 2, current: 4}

    runtime.contract_registry.today = ROLL_DAY
    rebalance(current)
    (close,) = broker.openTrades()
    assert (close.contract, close.order.action, close.order.totalQuantity) == (
        old,
        "SELL",
        2,
    )
    pending = runtime.book.targets.for_contract(old)
    await broker.fill(close, 1)
    rebalance(current)
    assert runtime.book.positions.filled_quantity(old) == 1
    assert runtime.book.targets.for_contract(old) == pending
    assert len(broker.submitted) == 3
    if offline:
        controller.suspend_broker_work()
        broker.offline_fill(close)
    runtime, broker, controller, _ = restart_runtime(rolling)
    portfolio = compose(with_feedback=not offline)
    released = []
    portfolio.dataEvent += released.append
    assert await controller.run() is SyncOutcome.OK
    portfolio.onStart({})
    if not offline:
        assert not released
        (close,) = broker.openTrades()
        await broker.fill(close)

    assert runtime.book.positions.filled_quantity(old) == 0
    portfolio.onFeedback(
        PositionTarget(
            contract=old, target_quantity=0, created_at=pending.target_created_at
        )
    )
    assert [t.contract for t in released] == [current, following]
    assert [
        (t.contract, t.order.action, t.order.totalQuantity) for t in broker.openTrades()
    ] == [
        (current, "SELL", 2),
        (following, "BUY", 4),
    ]
    for trade in broker.openTrades():
        await broker.fill(trade)
    assert runtime.book.positions.by_contract() == {current: 2, following: 4}
    assert broker.quantities == {old: 0, current: 2, following: 4}


@pytest.mark.parametrize("auto_roll_futures", [False])
async def test_sliced_execution_example(rolling, restart_runtime, auto_roll_futures):
    runtime, broker, controller, (old, _, _) = rolling
    cls = runpy.run_path(str(EXAMPLES / "sliced_execution.py"))["OneAtATime"]
    model = cls()
    runtime.book.publish_identity(mode=controller.execution_mode)
    accepted, reached = [], []
    model.dataEvent += lambda target, name: accepted.append(target)
    model.targetReachedEvent += reached.append
    model.onStart({})
    decision = PositionTarget(contract=old, target_quantity=2)
    model.onData(decision)
    assert accepted == [decision] and not reached
    (first,) = broker.submitted
    assert first.order.totalQuantity == 1
    broker.acknowledge(first)
    controller.suspend_broker_work()
    model.onData(PositionTarget(contract=old, target_quantity=4))
    assert accepted == [decision]

    runtime, broker, controller, _ = restart_runtime(rolling)
    model = cls()
    model.targetReachedEvent += reached.append
    assert await controller.run() is SyncOutcome.OK
    model.onStart({})
    (working,) = broker.openTrades()
    assert working.order.orderId == first.order.orderId
    await broker.fill(working)
    (second,) = broker.openTrades()
    assert not reached and second.order.totalQuantity == 1
    await broker.fill(second)
    assert reached == [decision]
    assert runtime.book.positions.by_contract() == broker.quantities == {old: 2}


@pytest.mark.parametrize("auto_roll_futures", [False])
async def test_user_managed_contract_targets_recover_independently(
    rolling, restart_runtime, auto_roll_futures, order_saver, state_saver
):
    runtime, broker, controller, (old, active, _) = rolling
    model = SerialTargetExecutionModel()
    runtime.book.publish_identity(mode=controller.execution_mode)
    model.onData(PositionTarget(contract=active, target_quantity=0))
    model.onData(PositionTarget(contract=old, target_quantity=2))
    (first,) = broker.submitted
    assert first.contract == old and first.order.totalQuantity == 2
    await broker.fill(first)
    model.onData(PositionTarget(contract=active, target_quantity=4))
    _, second = broker.submitted
    assert second.contract == active and second.order.totalQuantity == 4
    assert runtime.book.targets.for_contract(old).target_quantity == 2
    assert runtime.book.targets.for_contract(active).target_quantity == 4
    broker.acknowledge(second)
    runtime.contract_registry.today = ROLL_DAY
    with pytest.raises(ValueError, match="original setting"):
        Book(
            order_saver=order_saver,
            state_saver=state_saver,
            restore=True,
            save_async=False,
        )
    rolling = restart_runtime(rolling)
    runtime, broker, controller, _ = rolling
    model = SerialTargetExecutionModel()
    controller.future_roll_time = (14, 0)
    assert await controller.run() is SyncOutcome.OK
    model.recover()
    assert controller._future_roll_timer is None
    controller.roll_futures()
    assert not controller.roll_discovery_pending
    (pending,) = broker.openTrades()
    assert pending.contract == active and pending.order.orderId == second.order.orderId
    await broker.fill(pending)
    _check_endpoints(rolling, state_saver, 2, 4)
    model.onData(PositionTarget(contract=active, target_quantity=0))
    (close,) = broker.openTrades()
    assert (close.contract, close.order.action, close.order.totalQuantity) == (
        active,
        "SELL",
        4,
    )
    await broker.fill(close)
    controller.future_roller.roll()
    assert not runtime.book.rolls.all() and len(broker.submitted) == 3
    _check_endpoints(rolling, state_saver, 2, 0)
    assert runtime.book.targets.for_contract(old).target_quantity == 2


async def test_matching_total_does_not_hide_wrong_expiries(rolling, caplog):
    runtime, broker, controller, (old, active, _) = rolling
    model = SerialTargetExecutionModel()
    decision = PositionTarget(contract=ES, target_quantity=2)
    model.onData(decision)
    await broker.fill(broker.submitted[-1])
    assert await controller.verify_target_integrity(decision, model.name)
    broker.quantities.update({old: 1, active: 1})
    assert await controller.sync() is SyncOutcome.FAILED
    assert controller._trading_disabled
    assert "policy=fail" in caplog.text
    assert runtime.book.positions.by_contract() == {old: 2}
    assert len(broker.submitted) == 1


@pytest.mark.parametrize("restart", [False, True])
async def test_contract_decision_during_partial_roll(
    rolling, day_preset, restart, restart_runtime, state_saver, order_saver
):
    """Move six once, then reduce the new holding to the latest target."""
    runtime, broker, controller, (old, active, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    runtime.book.publish_identity(mode=controller.execution_mode)
    model.onData(PositionTarget(contract=ES, target_quantity=6))
    entry = broker.submitted[-1]
    broker.acknowledge(entry)
    await broker.commission(await broker.fill(entry))
    _roll(controller)
    await settle_events()
    (combo,) = _spreads(broker)
    assert combo.order.tif == "DAY" and combo.order.totalQuantity == 6
    key = runtime.contract_registry.series_key(old)
    assert runtime.book.orders.by_id(combo.order.orderId).contract_spec_key == key
    await broker.fill(combo, 2)
    _check_endpoints(rolling, state_saver, 4, 2)
    decision = PositionTarget(contract=ES, target_quantity=4)
    model.onData(decision)
    model.onData(
        replace(
            decision,
            target_quantity=9,
            created_at=decision.created_at - timedelta(seconds=1),
        )
    )
    assert broker.openTrades() == [combo]
    if restart:
        state_saver.round_trip_bson()
        order_saver.round_trip_bson()
        with pytest.raises(ValueError, match="original setting"):
            Book(
                state_saver=state_saver,
                order_saver=order_saver,
                restore=True,
                save_async=False,
                auto_roll_futures=False,
            )
        # Today's NEXT is now March. The saved BAG must still move to December.
        runtime.contract_registry.today = DECEMBER_MARGIN
        rolling = restart_runtime(rolling)
        runtime, broker, controller, _ = rolling
        model = SerialTargetExecutionModel(name="serial")
        assert await controller.run() is SyncOutcome.OK
        model.recover()
        (combo,) = _spreads(broker)
    notifications = []
    reached = []
    controller.future_roller.completedEvent += notifications.append
    model.targetReachedEvent += reached.append
    target = runtime.book.targets.for_contract_spec(key)
    assert (
        target.target_created_at == decision.created_at and target.target_quantity == 4
    )
    assert runtime.book.targets.all() == (target,)
    assert not controller._trading_disabled
    await broker.fill(combo, 4, settle=False)
    controller.future_roller.recover()
    await settle_events()
    assert len(notifications) == 1
    _check_endpoints(rolling, state_saver, 0, 6)
    (adjustment,) = broker.openTrades()
    assert (
        adjustment.contract,
        adjustment.order.action,
        adjustment.order.totalQuantity,
    ) == (active, "SELL", 2)
    await broker.fill(adjustment)
    _check_endpoints(rolling, state_saver, 0, 4)
    assert runtime.book.targets.for_contract(ES) == target
    assert reached == [decision]
    controller.future_roller.recover()
    model.recover()
    assert len(broker.submitted) == 3 and not broker.openTrades()
    for submitted in (combo, adjustment):
        for item in submitted.fills:
            await broker.commission(item)
        assert not len(submitted.filledEvent)
        assert not len(submitted.cancelledEvent)
    assert not runtime.book.orders.query()
    assert not runtime.book.orders._bound


@pytest.mark.parametrize("old_first", [True, False])
async def test_contract_roll_late_leg_details(rolling, state_saver, old_first):
    """Late details and duplicate evidence must not initiate an adjustment."""
    runtime, broker, controller, (old, active, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    runtime.book.publish_identity(mode=controller.execution_mode)
    model.onData(PositionTarget(contract=ES, target_quantity=2))
    await broker.fill(broker.submitted[-1])
    _check_endpoints(rolling, state_saver, 2, 0)
    _roll(controller)
    await settle_events()
    (combo,) = _spreads(broker)
    spread = broker.execute(combo, price=1.5)
    _check_endpoints(rolling, state_saver, 0, 2)
    assert await controller.sync() is SyncOutcome.OK
    await settle_events()
    assert (
        runtime.book.rolls.for_contract(active).stage
        is FutureRollStage.ROLL_ORDER_ACTIVE
    )
    assert runtime.book.targets.for_contract(ES).target_quantity == 2
    broker.report_status(combo)
    await settle_events()
    _check_endpoints(rolling, state_saver, 0, 2)
    assert runtime.book.targets.for_contract(ES).target_quantity == 2
    first, second = broker.leg_evidence(spread, 100)
    if not old_first:
        first, second = second, first
    await broker.deliver_leg(combo, first)
    model.onData(PositionTarget(contract=ES, target_quantity=2))
    await settle_events()
    assert len(broker.submitted) == 2
    _check_endpoints(rolling, state_saver, 0, 2)
    broker.execDetailsEvent.emit(combo, first)
    info = runtime.book.orders.by_id(combo.order.orderId)
    assert len(info.fills) == 2
    assert not info.execution_gap() and info.commission_status().wait == "commission"
    assert await controller.sync() is SyncOutcome.OK
    assert broker.history_requests == 0
    _check_endpoints(rolling, state_saver, 0, 2)
    await broker.deliver_leg(combo, second)
    _check_endpoints(rolling, state_saver, 0, 2)
    model.onData(PositionTarget(contract=ES, target_quantity=2))
    await broker.commission(first)
    await broker.commission(second)
    _check_endpoints(rolling, state_saver, 0, 2)
    assert len(broker.submitted) == 2 and not broker.openTrades()


@pytest.mark.parametrize("reverse_during_roll", [False, True, "back"])
async def test_signal_roll_preserves_position_and_pending_reversal(
    rolling, day_preset, reverse_during_roll, order_saver
):
    """Bracket replacement precedes continuation; pending OPEN stays distinct."""
    runtime, broker, controller, (old, active, next_) = rolling
    model = BracketExecutionModel(
        "alpha",
        name="brackets",
        stop=FixedStop(2),
        take_profit=TakeProfitAsStopMultiple(2, 2),
    )
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[-1])
    position_id = runtime.book.positions._for_signal("alpha").position_id
    _roll(controller)
    await settle_events()
    combo = broker.submitted[-1]
    assert isinstance(combo.contract, ibi.Bag)
    assert combo.order.tif == "DAY"
    assert not controller._trading_disabled
    if reverse_during_roll:
        model.onData(
            PositionTarget(
                signal_key="alpha",
                contract=ES,
                target_quantity=-2,
                intent=TargetIntent.REVERSE,
                metadata={"atr": 9},
            )
        )
    if reverse_during_roll == "back":
        assert runtime.book.signal_direction("alpha") == -1
        model.onData(
            PositionTarget(
                signal_key="alpha",
                contract=ES,
                target_quantity=2,
                intent=TargetIntent.REVERSE,
                metadata={"atr": 7},
            )
        )
        assert runtime.book.signal_direction("alpha") == 1
        reverse_during_roll = False
    broker.execute(combo)
    assert await controller.sync() is SyncOutcome.OK
    await settle_events()
    assert runtime.book.positions.filled_quantity(active) == 2
    assert runtime.book.positions.for_signal("alpha").contract == old
    assert (
        runtime.book.rolls.for_signal("alpha").stage
        is FutureRollStage.ROLL_ORDER_ACTIVE
    )
    assert broker.submitted[-1] is combo
    broker.report_status(combo)
    controller.future_roller.recover()
    await settle_events()
    state = runtime.book.positions._for_signal("alpha")
    assert state.contract == active
    assert state.protection.entry_contract == old
    assert state.protection.entry_price == 100
    assert state.protection.price_adjustment == combo.orderStatus.avgFillPrice
    assert state.position_id == position_id
    assert state.target_contract == ES
    assert state.protection_inputs == {"atr": 5}
    key = runtime.contract_registry.series_key(old)
    assert runtime.book.rolls.for_series(key).stage is FutureRollStage.COMPLETE
    stops = runtime.book.orders.active(
        signal_key="alpha", role=StandardOrderRole.STOP_LOSS
    )
    assert len(stops) == 1
    assert stops[0].trade.contract == active
    assert stops[0].position_id == position_id
    assert broker.quantities[old] == 0
    assert broker.quantities[active] == state.filled_quantity == 2
    if reverse_during_roll:
        close = broker.submitted[-1]
        assert close.contract == active
        assert (
            runtime.book.orders.by_id(close.order.orderId).role
            == StandardOrderRole.CLOSE
        )
        runtime.contract_registry.today = DECEMBER_MARGIN
        await broker.fill(close)
        opening = broker.submitted[-1]
        assert opening.contract == next_
        await broker.fill(opening)
        assert runtime.book.positions._for_signal("alpha").position_id != position_id
        assert runtime.book.positions._for_signal("alpha").filled_quantity == -2
    # Includes both original children, the BAG and copied replacement children.
    assert len(set(broker.references)) == len(broker.submitted)
    assert all(broker.references)
    assert broker.references == [
        order_saver.read({"orderId": trade.order.orderId})[0]["orderRef"]
        for trade in broker.submitted
    ]


@pytest.mark.parametrize("delivery", ["split", "history", "cancel"])
async def test_contract_roll_resumes_once_after_adjustment(
    rolling, delivery, state_saver
):
    runtime, broker, controller, (old, active, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    runtime.book.publish_identity(mode=controller.execution_mode)
    model.onData(PositionTarget(contract=ES, target_quantity=1))
    await broker.fill(broker.submitted[-1])
    runtime.contract_registry.today = IN_MARGIN
    model.onData(PositionTarget(contract=ES, target_quantity=3))
    pending = broker.submitted[-1]
    _roll(controller)
    await settle_events()
    key = runtime.contract_registry.series_key(old)
    assert (
        runtime.book.rolls.for_series(key).stage
        is FutureRollStage.WAITING_FOR_ACTIVE_WORK
    )
    if delivery == "cancel":
        broker.cancelOrder(pending.order)
    elif delivery == "history":
        controller._broker_ready = False
        broker.offline_fill(pending)
        broker.reconnect()
        assert await controller.sync() is SyncOutcome.OK
    else:
        await broker.fill_with_delayed_status(pending, 1)
        controller.future_roller.recover()
        assert (
            runtime.book.rolls.for_series(key).stage
            is FutureRollStage.WAITING_FOR_ACTIVE_WORK
        )
        assert broker.submitted[-1] is pending
        await broker.fill_with_delayed_status(pending, 1)
    await settle_events()
    controller.future_roller.recover()
    (combo,) = _spreads(broker)
    assert runtime.book.orders.by_id(combo.order.orderId).role == "ROLL"
    assert combo.order.totalQuantity == 1
    await broker.fill(combo)
    _check_endpoints(rolling, state_saver, 0, 1 if delivery == "cancel" else 3)
    assert len(broker.submitted) == 3 and not broker.openTrades()
    assert runtime.book.rolls.for_series(key).stage is FutureRollStage.COMPLETE
    if delivery == "cancel":
        assert runtime.book.targets.for_contract(ES) is None


async def test_waiting_roll_cannot_move_entry_without_initial_stop(
    rolling, monkeypatch
):
    runtime, broker, controller, (old, _, _) = rolling
    model = BracketExecutionModel("alpha", name="brackets", stop=FixedStop(2))
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    (entry,) = broker.submitted
    await broker.fill(entry, 1)
    _roll(controller)
    await settle_events()
    broker.offline_fill(entry, 1)
    broker.reconnect()
    monkeypatch.setattr(controller, "trade", lambda *args, **kwargs: None)
    controller.sync_resync_delay = 0
    assert await controller.sync() is SyncOutcome.FAILED
    assert [t.order.orderId for t in broker.submitted] == [entry.order.orderId]
    assert runtime.book.positions.filled_quantity(old) == 2


async def test_roll_after_rejected_take_profit_restoration(
    rolling, restart_runtime, state_saver
):
    def compose():
        return BracketExecutionModel(
            "alpha", stop=FixedStop(2), take_profit=TakeProfitAsStopMultiple(2, 2)
        )

    runtime, broker, controller, (old, active, following) = rolling
    model = compose()
    runtime.book.publish_identity(mode=controller.execution_mode)
    controller.sync_resync_delay = 0
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=3,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.commission(await broker.fill(broker.submitted[0]))
    position_id = runtime.book.positions.for_signal("alpha").position_id
    broker.confirm_cancel(broker.submitted[2])
    controller.missing_brackets = "restore"
    assert await controller.sync() is SyncOutcome.OK
    (replacement,) = broker.submitted[3:]
    assert replacement.order.orderType == "LMT"
    broker.reject(replacement, 201)
    assert await controller.sync() is SyncOutcome.OK

    rolling = restart_runtime(rolling)
    runtime, broker, controller, _ = rolling
    controller.missing_brackets = "restore"
    compose()
    assert await controller.run() is SyncOutcome.OK
    (stop,) = broker.openTrades()
    assert stop.contract == old and stop.order.orderType == "STP"
    assert len(broker.submitted) == 4
    _roll(controller)
    await settle_events()
    (combo,) = _spreads(broker)
    assert combo.order.action == "BUY" and combo.order.totalQuantity == 3
    await broker.commission(await broker.fill(combo, price=1.25))
    assert await controller.sync() is SyncOutcome.OK
    _check_endpoints(rolling, state_saver, 0, 3)
    assert not runtime.book.rolls.for_signal("alpha")
    assert runtime.book.positions.for_signal("alpha").position_id == position_id
    assert stop.orderStatus.status == ibi.OrderStatus.Cancelled
    (transferred,) = broker.openTrades()
    assert transferred.contract == active
    order = transferred.order
    assert (order.orderType, order.action, order.totalQuantity, order.auxPrice) == (
        "STP",
        "SELL",
        3,
        91.25,
    )
    assert runtime.book.orders.by_id(4).review_reason
    assert len(broker.submitted) == 6 and not controller._trading_disabled

    # The retained rejection must not require the old member at the next startup.
    runtime.contract_registry.reset_data(
        [
            [
                ibi.ContractDetails(contract=c, timeZoneId="UTC", minTick=0.25)
                for c in (active, following)
            ]
        ]
    )
    runtime, broker, controller, _ = restart_runtime(rolling)
    controller.missing_brackets = "restore"
    compose()
    assert await controller.run() is SyncOutcome.OK
    assert runtime.book.orders.by_id(4).review_reason
    assert len(broker.submitted) == 6
    assert [t.contract for t in broker.openTrades()] == [active]


async def test_custom_take_profit_keeps_trigger_and_blocks_unsupported_roll(rolling):
    class TouchedProfit(AbstractBracketLeg):
        def _order(self, params):
            return {
                "action": params["reverseAction"],
                "totalQuantity": params["amount"],
                "orderType": "MIT",
                "auxPrice": 120.0,
            }

    runtime, broker, controller, (old, _, _) = rolling
    model = BracketExecutionModel(
        "alpha", stop=FixedStop(2), take_profit=TouchedProfit(4)
    )
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=3,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[0])
    stop, profit = broker.openTrades()
    assert (profit.order.orderType, profit.order.auxPrice) == ("MIT", 120.0)
    assert profit.order.ocaGroup == stop.order.ocaGroup
    assert profit.order.ocaType == stop.order.ocaType
    broker.confirm_cancel(profit)
    controller.missing_brackets = "restore"
    controller.sync_resync_delay = 0
    assert await controller.sync() is SyncOutcome.OK
    (restored,) = broker.submitted[3:]
    assert (restored.order.orderType, restored.order.auxPrice) == ("MIT", 120.0)
    assert restored.order.ocaGroup == stop.order.ocaGroup
    _roll(controller)
    await settle_events()
    roll = runtime.book.rolls.for_signal("alpha")
    assert roll.stage is FutureRollStage.BLOCKED and "MIT" in roll.failure_reason
    assert not broker.cancellations and len(broker.submitted) == 4
    assert broker.openTrades() == [stop, restored]
    assert runtime.book.positions.by_contract() == {old: 3}


@pytest.mark.parametrize("spread, stop_price", [(1.32, 91.5), (-1.32, 89)])
async def test_restore_rolled_brackets_on_cold_restart(
    spread,
    stop_price,
    rolling,
    atom_runtime_factory,
    order_saver,
    state_saver,
    monkeypatch,
):
    """Rebuild both translated brackets after their original evidence has retired."""
    runtime, broker, controller, (old, active, _) = rolling

    runtime.contract_registry.details[active] = ibi.ContractDetails(
        contract=active, timeZoneId="UTC", minTick=0.5
    )

    def compose():
        return BracketExecutionModel(
            "alpha",
            name="brackets",
            stop=FixedStop(2),
            take_profit=TakeProfitAsStopMultiple(2, 2),
        )

    model = compose()
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    entry = broker.submitted[0]
    item = await broker.fill(entry, price=100.15)
    await broker.commission(item)
    _roll(controller)
    await settle_events()
    combo = broker.submitted[-1]
    item = await broker.fill(combo, price=spread)
    await broker.commission(item)
    assert runtime.book.protection.for_signal("alpha").price_adjustment == spread
    original = broker.openTrades()
    assert original[0].order.auxPrice == stop_price
    assert original[1].order.lmtPrice == stop_price + 30
    assert len(original) == 2
    for bracket_trade in original:
        assert bracket_trade.contract == active
        broker.confirm_cancel(bracket_trade)
        assert not runtime.book.orders.by_id(bracket_trade.order.orderId)
    target = replace(
        runtime.book.targets.for_signal("alpha"),
        target_quantity=-2,
        protection_inputs={"atr": 17},
    )
    runtime.book.update_signal_target(target)
    book = Book(
        order_saver=order_saver, state_saver=state_saver, restore=True, save_async=False
    )
    session = broker.restarted()
    monkeypatch.setattr(session, "isConnected", lambda: True)
    fresh = atom_runtime_factory(
        ib=session, book_=book, contract_registry=runtime.contract_registry
    )
    recovery = Controller(
        trader=fresh.trader, missing_brackets="restore", sync_resync_delay=0
    )
    fresh.bind_controller(recovery)
    compose()
    assert await recovery.sync() is SyncOutcome.OK
    assert await recovery.sync() is SyncOutcome.OK
    assert book.targets.for_signal("alpha") == target
    assert len(session.openTrades()) == 2
    for expected, restored in zip(original, session.openTrades()):
        assert restored.contract == active
        assert restored.order.auxPrice == expected.order.auxPrice
        assert restored.order.lmtPrice == expected.order.lmtPrice


async def test_restored_target_after_old_expiry_leaves_registry(
    rolling, order_saver, state_saver
):
    runtime, broker, controller, (old, active, next_) = rolling
    model = BracketExecutionModel("alpha", name="brackets", stop=FixedStop(2))
    runtime.book.publish_identity(mode=controller.execution_mode)
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    original = runtime.book.targets.for_signal("alpha")
    entry = broker.submitted[0]
    await broker.commission(await broker.fill(entry))
    _roll(controller)
    await settle_events()
    combo = broker.submitted[-1]
    await broker.commission(await broker.fill(combo))
    await _wait_for_roll(rolling, FutureRollStage.COMPLETE)
    registry = ContractRegistry(today=ROLL_DAY)
    registry.register_contract_spec(ES)
    registry.reset_data(
        [
            [
                ibi.ContractDetails(contract=c, timeZoneId="UTC", minTick=0.25)
                for c in (active, next_)
            ]
        ]
    )
    cold = Book(
        order_saver=order_saver,
        state_saver=state_saver,
        restore=True,
        save_async=False,
        contract_registry=registry,
    )
    cold.validate_ownership()
    target = cold.targets.for_signal("alpha")
    assert target == original
    assert cold.protection.for_signal("alpha").entry_contract == old
    with pytest.raises(ValueError, match="contract_spec"):
        cold.update_signal_target(replace(target, contract=old, target_quantity=-2))


async def test_signal_completion_checks_destination_policy(rolling, monkeypatch):
    runtime, broker, controller, (old, active, _) = rolling
    model = BracketExecutionModel("alpha", name="brackets", stop=FixedStop(2))
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[0])
    checks = []

    async def policy(owner):
        assert owner._sync_lock.locked()
        checks.append(owner.book.positions.for_signal("alpha").contract)
        return True

    monkeypatch.setattr("haymaker.controller.sync_coordinator.sync_brackets", policy)
    _roll(controller)
    await settle_events()
    await broker.fill(broker.submitted[-1])
    await controller._extra_sync
    assert checks == [active]


async def _open_with_brackets(broker: PositionBroker, quantity: int) -> None:
    model = BracketExecutionModel(
        "alpha",
        name="brackets",
        stop=FixedStop(2),
        take_profit=TakeProfitAsStopMultiple(2, 2),
    )
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=quantity,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[0])


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize(
    "roles", [(), ("STOP_LOSS",), ("TAKE_PROFIT",), ("STOP_LOSS", "TAKE_PROFIT")]
)
async def test_transfer_existing_brackets(rolling, roles, direction):
    runtime, broker, controller, (old, active, _) = rolling
    await _open_with_brackets(broker, direction * 2)
    position_id = runtime.book.positions.for_signal("alpha").position_id
    for trade in broker.submitted[1:]:
        if runtime.book.orders.by_id(trade.order.orderId).role not in roles:
            broker.confirm_cancel(trade)
    _roll(controller)
    await settle_events()
    spread = 1.25 * direction
    await broker.fill(broker.submitted[-1], price=spread)
    await settle_events()
    position = runtime.book.positions.for_signal("alpha")
    assert position.position_id == position_id
    assert position.contract == active and position.filled_quantity == direction * 2
    assert (
        runtime.book.rolls.for_series(runtime.contract_registry.series_key(old)).stage
        is FutureRollStage.COMPLETE
    )
    assert all(t.orderStatus.status == "Cancelled" for t in broker.submitted[1:3])
    assert len(broker.submitted) == 4 + len(roles)
    assert broker.quantities[old] == 0
    assert broker.quantities[active] == direction * 2
    brackets = broker.openTrades()
    assert (
        tuple(runtime.book.orders.by_id(t.order.orderId).role for t in brackets)
        == roles
    )
    assert len({t.order.ocaGroup for t in brackets}) == int(bool(roles))
    for trade in brackets:
        assert trade.contract == active
        assert (
            runtime.book.orders.by_id(trade.order.orderId).position_id
            == position.position_id
        )
        assert trade.order.ocaGroup and trade.order.ocaType in (1, 2, 3)
        assert trade.order.totalQuantity == 2
        if trade.order.orderType == "STP":
            assert trade.order.auxPrice == 100 - direction * 10 + spread
        else:
            assert trade.order.lmtPrice == 100 + direction * 20 + spread
    assert len(broker.references) == len(set(broker.references)) == 4 + len(roles)
    if len(brackets) == 1:
        await broker.fill(brackets[0], 1)
        target = runtime.book.targets.for_signal("alpha")
        assert target.contract == ES and target.target_quantity == direction


@pytest.mark.parametrize(
    "policy,reject",
    [
        ("ignore", ("STP", "LMT")),
        ("warn", ("STP",)),
        ("remove", ("LMT",)),
        ("remove", ("STP",)),
        ("remove", ("STP", "LMT")),
        ("restore", ("STP",)),
        ("restore", ("LMT",)),
        ("restore", ("STP", "LMT")),
    ],
)
async def test_rejected_roll_bracket(rolling, reject, policy):
    runtime, broker, controller, (old, active, _) = rolling
    await _open_with_brackets(broker, 2)
    _roll(controller)
    await settle_events()
    controller.missing_brackets = policy
    broker.delay_submissions = True
    await broker.fill(broker.submitted[-1], price=1.25)
    broker.delay_submissions = False
    replacements = {
        t.order.orderType: t for t in broker.submitted if t.contract == active
    }
    assert list(replacements) == ["STP", "LMT"]
    for role, trade in replacements.items():
        assert runtime.book.rolls.for_signal("alpha") is not None
        if role in reject:
            broker.reject(trade)
        else:
            broker.acknowledge(trade)
    await settle_events()
    assert runtime.book.rolls.for_signal("alpha") is None
    await controller._extra_sync
    assert not runtime.book.safety.review_reason
    if policy == "remove" and "STP" in reject:
        assert controller._trading_disabled
        assert broker.submitted[-1].order.orderType == "MKT"
        if "LMT" not in reject:
            assert (
                broker.submitted[-1].order.ocaGroup
                == replacements["LMT"].order.ocaGroup
            )
        return
    assert not controller._trading_disabled
    assert await controller.sync() is SyncOutcome.OK
    assert len(broker.submitted) == 6 + (len(reject) if policy == "restore" else 0)
    expected = {"STP", "LMT"}
    if policy != "restore":
        expected -= set(reject)
    assert {t.order.orderType for t in broker.openTrades()} == expected


@pytest.mark.parametrize("quantity", [1, 2])
@pytest.mark.parametrize("winner", ["STP", "LMT"])
async def test_roll_destination_bracket_before_advancement(rolling, winner, quantity):
    runtime, broker, controller, (old, active, _) = rolling
    await _open_with_brackets(broker, 2)
    _roll(controller)
    await settle_events()
    broker.delay_submissions = True
    await broker.fill(broker.submitted[-1], price=1.25)
    stop, profit = broker.submitted[-2:]
    assert stop.contract == active and stop.order.orderType == "STP"
    assert (
        profit.order.orderType == "LMT" and profit.order.ocaGroup == stop.order.ocaGroup
    )
    # The working acknowledgement schedules advancement for the next loop turn.
    bracket_trade = stop if winner == "STP" else profit
    broker.acknowledge(bracket_trade)
    await broker.fill(bracket_trade, quantity)
    await settle_events()
    assert broker.quantities[old] == runtime.book.positions.filled_quantity(old) == 0
    assert (
        broker.quantities[active]
        == runtime.book.positions.filled_quantity(active)
        == 2 - quantity
    )
    assert len(broker.submitted) == 6
    if quantity == 2:
        assert runtime.book.positions.blocked_direction("alpha") == 1
        assert runtime.book.rolls.for_signal("alpha") is None
    else:
        assert bracket_trade.remaining() == 1
        assert runtime.book.targets.for_signal("alpha").target_quantity == 2
        assert runtime.book.rolls.for_signal("alpha").stage is FutureRollStage.BLOCKED
        assert await controller.sync() is SyncOutcome.FAILED
        assert controller._trading_disabled
        assert broker.openTrades() == [stop, profit]


@pytest.mark.parametrize("auto_roll_futures", [False])
async def test_user_managed_signal_stays_on_requested_expiry(
    rolling, auto_roll_futures, restart_runtime
):
    runtime, broker, controller, (old, active, _) = rolling
    model = BracketExecutionModel("alpha", stop=FixedStop(2))
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=old,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    (entry,) = broker.openTrades()
    broker.acknowledge(entry)
    runtime.contract_registry.today = ROLL_DAY
    runtime, broker, controller, _ = restart_runtime(rolling)
    model = BracketExecutionModel("alpha", stop=FixedStop(2))
    assert await controller.run() is SyncOutcome.OK
    model.recover()
    (pending,) = broker.openTrades()
    assert pending.contract == old and pending.order.orderId == entry.order.orderId
    await broker.fill(pending)
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=active,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 7},
        )
    )
    _roll(controller)
    await settle_events()
    assert runtime.book.targets.for_signal("alpha").contract == active
    assert runtime.book.positions.for_signal("alpha").contract == old
    assert broker.openTrades()[0].contract == old
    assert not runtime.book.rolls.all()
    assert runtime.book.positions.by_contract() == broker.quantities == {old: 2}
    assert len(broker.submitted) == 2


@asynccontextmanager
async def _paused_roll_checkpoint(rolling, state_saver, monkeypatch, stage, *, fail):
    runtime, _, controller, _ = rolling
    book = runtime.book
    entered, release = Event(), Event()
    write = state_saver.replace_book

    def pause(document, expected):
        if document.get("stage") == stage and not entered.is_set():
            entered.set()
            assert release.wait(5)
            if fail:
                raise RuntimeError("interrupted checkpoint")
        write(document, expected)

    monkeypatch.setattr(state_saver, "replace_book", pause)
    book._writer.enable_async()
    try:
        _roll(controller)
        assert await wait_for_condition(entered.is_set)
        yield release
    finally:
        release.set()
        if fail:
            with pytest.raises(QueueProcessingError):
                await book.close()
        else:
            await book.close()


@pytest.mark.parametrize("change", ["none", "suspend", "flat", "failure", "generation"])
@pytest.mark.parametrize(
    "stage", [FutureRollStage.CANCELLING_BRACKETS, FutureRollStage.SUBMITTING_ROLL]
)
async def test_roll_waits_for_confirmed_intent(
    rolling, state_saver, monkeypatch, change, stage
):
    runtime, broker, controller, (old, _, _) = rolling
    model = BracketExecutionModel("alpha", stop=FixedStop(2))
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=1,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[0])
    book = runtime.book
    key = runtime.contract_registry.series_key(old)
    async with _paused_roll_checkpoint(
        rolling, state_saver, monkeypatch, stage, fail=change == "failure"
    ) as release:
        assert len(broker.submitted) == 2
        pending = book.rolls.for_series(key)
        assert pending.stage is stage
        assert len(broker.cancellations) == int(
            stage is FutureRollStage.SUBMITTING_ROLL
        )
        _roll(controller)
        controller.future_roller.recover()
        assert len(broker.submitted) == 2
        if change == "suspend":
            controller.suspend_broker_work()
        if change == "flat":
            book._update_signal_state(
                replace_signal_state(
                    book.positions._for_signal("alpha"), filled_quantity=0
                )
            )
        if change == "generation":
            book.update_roll(
                replace(
                    pending,
                    generation="new",
                    stage=FutureRollStage.PLANNED,
                    brackets={},
                )
            )
        release.set()
        if change == "failure":
            assert await wait_for_condition(lambda: controller._trading_disabled)
            assert len(broker.cancellations) == int(
                stage is FutureRollStage.SUBMITTING_ROLL
            )
        else:
            assert await wait_for_condition(
                lambda: book._writer.acknowledged >= book.mutation_number
            )
            await settle_events()
        if change == "none":
            assert await wait_for_condition(lambda: bool(_spreads(broker)))
            controller.future_roller.recover()
            assert (
                book.rolls.for_series(key).roll_order_id
                == broker.submitted[-1].order.orderId
            )
        assert len(
            [t for t in broker.submitted if isinstance(t.contract, ibi.Bag)]
        ) == int(change == "none")


def _group_models(runtime):
    models = {
        key: BracketExecutionModel(
            key,
            name=key + "-model",
            stop=FixedStop(2),
            take_profit=TakeProfitAsStopMultiple(2, 2),
        )
        for key in ("alpha", "beta", "other")
    }
    runtime.book.publish_identity(mode=runtime.controller.execution_mode)
    return models


async def _open_group(rolling, quantities=(5, -2)):
    runtime, broker, controller, (old, active, _) = rolling
    models = _group_models(runtime)
    controller.verify_broker_account(())
    controller.sync_resync_delay = 0
    for key, quantity in zip(models, (*quantities, -1)):
        if key == "other":
            runtime.contract_registry.today = IN_MARGIN
        if not quantity:
            continue
        models[key].onData(
            PositionTarget(
                signal_key=key,
                contract=ES,
                target_quantity=quantity,
                intent=TargetIntent.OPEN,
                metadata={"atr": 5},
            )
        )
        entry = broker.submitted[-1]
        item = await broker.fill(entry, price=100)
        await broker.commission(item)
    assert await controller.sync() is SyncOutcome.OK
    return models


@pytest.mark.parametrize("event", ["reconnect", "failure", "cancelled"])
async def test_roll_freeze_waits_for_durable_terms(
    rolling, state_saver, monkeypatch, event
):
    await _open_group(rolling)
    runtime, broker, controller, _ = rolling
    async with _paused_roll_checkpoint(
        rolling,
        state_saver,
        monkeypatch,
        FutureRollStage.CANCELLING_BRACKETS,
        fail=event == "failure",
    ) as release:
        if event == "cancelled":
            (stop,) = runtime.book.orders.active(signal_key="alpha", role="STOP_LOSS")
            broker.confirm_cancel(stop.trade)
        else:
            controller.suspend_broker_work()
            assert await controller.sync() is SyncOutcome.OK
        await settle_events()
        assert not broker.cancellations and not _spreads(broker)
        release.set()
        if event == "failure":
            assert await wait_for_condition(lambda: controller._trading_disabled)
            assert not broker.cancellations and not _spreads(broker)
        else:
            assert await wait_for_condition(lambda: bool(_spreads(broker)))
            assert len(broker.cancellations) == (3 if event == "cancelled" else 4)
            assert len(_spreads(broker)) == 1
            assert not controller._trading_disabled


@pytest.fixture
def restart_runtime(atom_runtime_factory, order_saver, state_saver, monkeypatch):
    def restart(rolling, *, cached_fills=None):
        runtime, broker, previous, chain = rolling
        previous.suspend_broker_work()
        session = broker.restarted(cached_fills=cached_fills)
        monkeypatch.setattr(session, "isConnected", lambda: True)
        book = Book(
            order_saver=order_saver,
            state_saver=state_saver,
            auto_roll_futures=runtime.book.auto_roll_futures,
            restore=True,
            save_async=False,
        )
        fresh = atom_runtime_factory(
            ib=session, book_=book, contract_registry=runtime.contract_registry
        )
        controller = Controller(trader=fresh.trader, sync_resync_delay=0)
        fresh.bind_controller(controller)
        book.validate_ownership()
        return fresh, session, controller, chain

    return restart


@pytest.fixture
def restart_group(restart_runtime):
    def restart(rolling, *, cached_fills=None):
        fresh = restart_runtime(rolling, cached_fills=cached_fills)
        _group_models(fresh[0])
        return fresh

    return restart


def _check_endpoints(rolling, state_saver, old_quantity, new_quantity):
    runtime, broker, _, (old, active, _) = rolling
    expected = {c: q for c, q in ((old, old_quantity), (active, new_quantity)) if q}
    assert {c: q for c, q in broker.quantities.items() if q} == expected
    assert runtime.book.positions.by_contract() == expected
    assert read_positions(state_saver) == {c.conId: q for c, q in expected.items()}


def _spreads(broker):
    return [t for t in broker.submitted if isinstance(t.contract, ibi.Bag)]


def _check_transfers(rolling, quantities, spread, ids):
    runtime, broker, _, (old, active, _) = rolling
    book = runtime.book
    groups = set()
    assert (
        book.rolls.for_series(runtime.contract_registry.series_key(old)).stage
        is FutureRollStage.COMPLETE
    )
    for key, quantity in zip(("alpha", "beta"), quantities):
        held = book.positions.for_signal(key)
        assert (held.contract, held.filled_quantity, held.position_id) == (
            active,
            quantity,
            ids[key],
        )
        basis = book.protection.for_signal(key)
        assert basis.entry_price == 100 and basis.entry_contract == old
        assert basis.price_adjustment == pytest.approx(spread)
        (stop,) = book.orders.active(signal_key=key, role="STOP_LOSS")
        (profit,) = book.orders.active(signal_key=key, role="TAKE_PROFIT")
        assert stop.signed_total_quantity == profit.signed_total_quantity == -quantity
        assert stop.trade.order.ocaGroup == profit.trade.order.ocaGroup
        groups.add(stop.trade.order.ocaGroup)
        assert (
            stop.trade.order.auxPrice
            == (90 if quantity > 0 else 110) + round(spread * 4) / 4
        )
    assert len(groups) == 2
    assert book.positions.for_signal("other").contract == active
    references = [t.order.orderRef for t in broker.submitted]
    assert all(references) and len(set(references)) == len(references)


@pytest.mark.parametrize(
    "quantities,prices,spread",
    [
        ((5, -2), (1, 1.75), 1.5),
        ((-5, 2), (-1, -1.75), -1.5),
        ((5, -2), (1, 1.25), 7 / 6),
    ],
)
async def test_group_price_and_endpoints_across_restart(
    rolling, state_saver, restart_group, quantities, prices, spread
):
    await _open_group(rolling, quantities)
    runtime, broker, controller, _ = rolling
    ids = {
        key: runtime.book.positions.for_signal(key).position_id
        for key in ("alpha", "beta")
    }
    sign = 1 if quantities[0] > 0 else -1
    _check_endpoints(rolling, state_saver, 3 * sign, -1)
    _roll(controller)
    await settle_events()
    (combo,) = _spreads(broker)
    assert (combo.order.action, combo.order.totalQuantity) == (
        "BUY" if sign > 0 else "SELL",
        3,
    )
    partial = await broker.fill(combo, 1, price=prices[0])
    first, delayed = broker.leg_evidence(partial, 100)
    await broker.deliver_leg(combo, first)
    await broker.commission(first)
    _check_endpoints(rolling, state_saver, 2 * sign, -1 + sign)
    rolling = restart_group(rolling)
    runtime, broker, controller, _ = rolling
    assert await controller.sync() is SyncOutcome.OK
    (combo,) = _spreads(broker)
    assert broker.history_requests == 0
    final = await broker.fill(combo, 2, price=prices[1])
    await settle_events()
    _check_endpoints(rolling, state_saver, 0, -1 + 3 * sign)
    _check_transfers(rolling, quantities, spread, ids)
    for item in (*broker.leg_evidence(final, 101), delayed):
        info = runtime.book.orders.by_id(combo.order.orderId)
        assert (
            not info.execution_gap() and info.commission_status().wait == "commission"
        )
        await broker.deliver_leg(combo, item)
        _check_endpoints(rolling, state_saver, 0, -1 + 3 * sign)
        await broker.commission(item)
    assert runtime.book.orders.by_id(combo.order.orderId) is None
    await controller._extra_sync
    assert not controller._trading_disabled
    rolling = restart_group(rolling)
    for _ in range(2):
        assert await rolling[2].sync() is SyncOutcome.OK
    _check_endpoints(rolling, state_saver, 0, -1 + 3 * sign)
    _check_transfers(rolling, quantities, spread, ids)
    assert len(_spreads(rolling[1])) == 1


async def test_offsetting_group_reuses_one_price_after_restart(
    rolling, state_saver, monkeypatch, restart_group
):
    from unittest.mock import Mock

    await _open_group(rolling, (3, -3))
    runtime, broker, controller, _ = rolling
    ids = {
        key: runtime.book.positions.for_signal(key).position_id
        for key in ("alpha", "beta")
    }
    quote = Mock()
    quote.return_value.marketPrice.return_value = 1.5
    monkeypatch.setattr(broker, "reqMktData", quote)
    cancel = Mock()
    monkeypatch.setattr(broker, "cancelMktData", cancel)
    async with _paused_roll_checkpoint(
        rolling,
        state_saver,
        monkeypatch,
        FutureRollStage.CANCELLING_BRACKETS,
        fail=False,
    ):
        controller.suspend_broker_work()
    assert not broker.cancellations
    rolling = restart_group(rolling)
    runtime, broker, controller, _ = rolling
    monkeypatch.setattr(broker, "reqMktData", quote)
    monkeypatch.setattr(broker, "cancelMktData", cancel)
    assert await controller.sync() is SyncOutcome.OK
    assert len(broker.cancellations) == 4
    controller.future_roller.recover()
    await _wait_for_roll(rolling, FutureRollStage.COMPLETE)
    _check_transfers(rolling, (3, -3), 1.5, ids)
    _check_endpoints(rolling, state_saver, 0, -1)
    assert not _spreads(broker) and not runtime.book.orders.query(role="ROLL")
    quote.assert_called_once()
    cancel.assert_called_once_with(quote.call_args.args[0])


@pytest.mark.parametrize("pause", ["balanced", "stop", "next"])
async def test_group_transfer_restarts_at_saved_cursor(
    rolling, restart_group, state_saver, monkeypatch, pause
):
    await _open_group(rolling)
    runtime, broker, controller, (old, active, _) = rolling
    ids = {
        key: runtime.book.positions.for_signal(key).position_id
        for key in ("alpha", "beta")
    }
    _roll(controller)
    await settle_events()
    (combo,) = _spreads(broker)
    executor = controller.future_roller.executor
    if pause == "stop":
        monkeypatch.setattr(executor, "_confirm_brackets", lambda state: None)
    elif pause == "next":
        advance = executor.advance
        monkeypatch.setattr(
            executor,
            "advance",
            lambda state: advance(state) if state.participant_index == 0 else None,
        )
    await broker.fill(combo, price=1.5, settle=pause != "balanced")
    if pause == "balanced":
        controller.suspend_broker_work()
    await broker.commission(combo.fills[0])
    _check_endpoints(rolling, state_saver, 0, 2)
    assert runtime.book.orders.by_id(combo.order.orderId) is None
    state = runtime.book.rolls.for_signal("alpha")
    assert state.participant_index == {"next": 1, "stop": 2, "balanced": 0}[pause]
    assert state.reference_price == 1.5
    assert runtime.book.positions.for_signal("alpha").contract == (
        active if pause in ("stop", "next") else old
    )
    rolling = restart_group(rolling)
    fresh, session, restarted, _ = rolling
    assert await restarted.sync() is SyncOutcome.OK
    await settle_events()
    if restarted._extra_sync:
        await restarted._extra_sync
    assert await restarted.sync() is SyncOutcome.OK
    _check_endpoints(rolling, state_saver, 0, 2)
    _check_transfers(rolling, (5, -2), 1.5, ids)
    assert len(session.submitted) == 14
    assert len(_spreads(session)) == 1


@pytest.mark.parametrize("aggregate", [True, False])
@pytest.mark.parametrize("direction", [1, -1])
async def test_group_recover_missing_leg(
    rolling, aggregate, direction, restart_group, state_saver
):
    from unittest.mock import Mock
    from haymaker.blotter import Blotter

    quantities = (5 * direction, -2 * direction)
    await _open_group(rolling, quantities)
    runtime, broker, controller, (old, active, _) = rolling
    ids = {
        key: runtime.book.positions.for_signal(key).position_id
        for key in ("alpha", "beta")
    }
    initial = sum(quantities)
    destination = -1 + sum(quantities)
    _check_endpoints(rolling, state_saver, initial, -1)
    _roll(controller)
    await settle_events()
    (combo,) = _spreads(broker)
    if aggregate:
        spread = await broker.fill(combo, price=1.5 * direction, settle=False)
        _check_endpoints(rolling, state_saver, 0, destination)
    else:
        spread = broker.offline_fill(combo, price=1.5 * direction)
        assert runtime.book.positions.by_contract() == {old: initial, active: -1}
        assert read_positions(state_saver) == {old.conId: initial, active.conId: -1}
    assert (broker.quantities[old], broker.quantities[active]) == (0, destination)
    controller.suspend_broker_work()
    first, second = broker.leg_evidence(spread, 100)
    await broker.deliver_leg(combo, first)
    assert (broker.quantities[old], broker.quantities[active]) == (0, destination)
    assert len(broker.submitted) == 10
    broker.execDetailsEvent.emit(combo, first)
    expected_active = destination if aggregate else -1
    assert runtime.book.positions.by_contract() == {active: expected_active}
    assert (broker.quantities[old], broker.quantities[active]) == (0, destination)
    assert read_positions(state_saver) == {active.conId: expected_active}
    info = runtime.book.orders.by_id(combo.order.orderId)
    assert info.execution_gap() == (not aggregate)
    assert info.commission_status().wait == ("commission" if aggregate else "execution")
    assert len(broker.submitted) == 10
    history = [spread, first] if aggregate else [first]
    rolling = restart_group(rolling, cached_fills=history)
    fresh, session, restarted, _ = rolling
    (combo,) = _spreads(session)
    restarted.position_mismatch_policy = "correct"
    fresh.book.blotter = Blotter(save_immediately=False, saver=Mock())
    assert fresh.book.positions.by_contract() == {active: expected_active}
    assert (session.quantities[old], session.quantities[active]) == (0, destination)
    assert len(session.submitted) == 10
    assert fresh.book.rolls.for_signal("alpha").participant_index == 0
    if not aggregate:
        session.execution_history = [first, second]
    assert await restarted.sync() is SyncOutcome.OK
    assert session.history_requests == (0 if aggregate else 1)
    await settle_events()
    if restarted._extra_sync:
        await restarted._extra_sync
    _check_endpoints(rolling, state_saver, 0, destination)
    _check_transfers(rolling, quantities, 1.5 * direction, ids)
    assert len(_spreads(session)) == 1 and len(session.submitted) == 14
    assert not fresh.book.blotter.blotter
    if aggregate:
        await session.deliver_leg(combo, second)
    await session.commission(first)
    _check_endpoints(rolling, state_saver, 0, destination)
    assert not fresh.book.blotter.blotter
    await session.commission(second)
    await session.commission(second)
    # A completed spread can lack a Trade in the new client's cache.
    assert await restarted.sync() is SyncOutcome.OK
    _check_endpoints(rolling, state_saver, 0, destination)
    assert len(session.submitted) == 14
    (row,) = fresh.book.blotter.blotter
    assert (row["amount"], row["price"], row["commission"]) == (3, 1.5 * direction, 2.5)
    assert len(row["params"]["roll_signals"]) == 2


async def test_group_missing_destination_detail_blocks_correction(
    rolling, restart_group, state_saver
):
    """One visible leg cannot justify a transfer or a position correction."""
    await _open_group(rolling, (5, -2))
    runtime, broker, controller, (old, active, _) = rolling
    _roll(controller)
    await settle_events()
    (combo,) = _spreads(broker)
    controller.suspend_broker_work()
    spread = broker.offline_fill(combo, price=1.5)
    first, _ = broker.leg_evidence(spread, 100)
    fresh, session, restarted, _ = restart_group(rolling, cached_fills=[first])
    restarted.position_mismatch_policy = "correct"
    session.execution_history = [first]
    assert await restarted.sync() is SyncOutcome.FAILED
    assert restarted._trading_disabled
    assert session.history_requests == 1
    assert fresh.book.orders.by_id(combo.order.orderId).execution_gap()
    assert fresh.book.rolls.for_signal("alpha").participant_index == 0
    assert fresh.book.positions.by_contract() == {active: -1}
    assert read_positions(state_saver) == {active.conId: -1}
    assert (session.quantities[old], session.quantities[active]) == (0, 2)
    assert len(_spreads(session)) == 1 and len(session.submitted) == 10


async def test_group_cancelled_partial_requires_review(
    rolling, restart_group, state_saver
):
    await _open_group(rolling)
    runtime, broker, controller, _ = rolling
    _roll(controller)
    await settle_events()
    (combo,) = _spreads(broker)
    await broker.fill(combo, 1, price=1)
    broker.cancelOrder(combo.order)
    assert await wait_for_condition(
        lambda: runtime.book.rolls.for_signal("alpha").stage is FutureRollStage.BLOCKED
    )
    assert combo.isDone()
    assert runtime.book.rolls.for_signal("alpha").stage is FutureRollStage.BLOCKED
    rolling = restart_group(rolling)
    assert await rolling[2].sync() is SyncOutcome.FAILED
    _check_endpoints(rolling, state_saver, 2, 0)
    assert len(_spreads(rolling[1])) == 1 and len(rolling[1].submitted) == 10


@pytest.mark.parametrize("expiry", ["old", "new", "partial"])
@pytest.mark.parametrize("role,sign", [("STOP_LOSS", 1), ("TAKE_PROFIT", -1)])
async def test_group_bracket_race(
    rolling, restart_group, state_saver, expiry, role, sign
):
    await _open_group(rolling, (5 * sign, -2 * sign))
    runtime, broker, controller, (old, active, _) = rolling
    broker.delay_cancellations = expiry == "old"
    broker.hold_oca = expiry == "old"
    _roll(controller)
    await settle_events()
    contract = old
    if expiry != "old":
        (combo,) = _spreads(broker)
        broker.delay_submissions = True
        await broker.fill(combo, price=1.5)
        contract = active
    state = runtime.book.rolls.for_signal("alpha")
    group = state.brackets["alpha"]
    orders = {
        key: runtime.book.orders.by_id(
            term.order_id if expiry == "old" else group.replacements[key]
        ).trade
        for key, term in group.terms.items()
    }
    winner = orders.pop(role)
    (sibling,) = orders.values()
    assert winner.contract == sibling.contract == contract
    if expiry != "old":
        for brackets in state.brackets.values():
            for i in brackets.replacements.values():
                broker.acknowledge(runtime.book.orders.by_id(i).trade)
    await broker.fill(winner, 1 if expiry == "partial" else 5)
    if controller._extra_sync:
        await controller._extra_sync
    expected = {
        "old": (-2 * sign, -1),
        "new": (0, -1 - 2 * sign),
        "partial": (0, -1 + 2 * sign),
    }[expiry]
    _check_endpoints(rolling, state_saver, *expected)
    rolling = restart_group(rolling)
    fresh, session, restarted, _ = rolling
    assert await restarted.sync() is (
        SyncOutcome.OK if expiry == "new" else SyncOutcome.FAILED
    )
    _check_endpoints(rolling, state_saver, *expected)
    assert len(_spreads(session)) == int(expiry != "old")
    if expiry == "partial":
        assert fresh.book.targets.for_signal("alpha").target_quantity == 5 * sign
        assert fresh.book.positions.for_signal("alpha").filled_quantity == 4 * sign
        assert sibling.remaining() == 5 and winner.remaining() == 4
        assert {
            info.orderId for info in fresh.book.orders.active(signal_key="alpha")
        } == {sibling.order.orderId, winner.order.orderId}
    else:
        assert fresh.book.positions.blocked_direction("alpha") == sign
        if expiry == "new":
            assert not fresh.book.orders.active(signal_key="alpha")
            (beta,) = fresh.book.orders.active(signal_key="beta", role="STOP_LOSS")
            assert (
                beta.signed_total_quantity == 2 * sign and beta.trade.contract == active
            )
        else:
            assert sibling.orderStatus.status == "PendingCancel"


@pytest.mark.parametrize("policy", ["ignore", "warn", "remove", "restore"])
async def test_group_rejected_stop_does_not_change_other_brackets(rolling, policy):
    await _open_group(rolling)
    runtime, broker, controller, (old, active, _) = rolling
    controller.missing_brackets = policy
    _roll(controller)
    await settle_events()
    broker.delay_submissions = True
    await broker.fill(_spreads(broker)[0], price=1.5)
    broker.delay_submissions = False
    batch = [
        t
        for t in broker.openTrades()
        if t.contract == active and t.orderStatus.status == "PendingSubmit"
    ]
    assert len(batch) == 4
    for trade in batch:
        if trade.order.orderType == "STP" and trade.order.totalQuantity == 5:
            broker.reject(trade)
        else:
            broker.acknowledge(trade)
    await settle_events()
    await controller._extra_sync
    (beta,) = runtime.book.orders.active(signal_key="beta", role="STOP_LOSS")
    assert beta.signed_total_quantity == 2 and beta.trade.contract == active
    alpha = runtime.book.orders.active(signal_key="alpha", role="STOP_LOSS")
    if policy == "restore":
        assert len(alpha) == 1 and alpha[0].signed_total_quantity == -5
        assert alpha[0].trade.order.auxPrice == 91.5
    else:
        assert not alpha
    assert controller._trading_disabled == (policy == "remove")
    if policy == "remove":
        assert broker.submitted[-1].order.orderType == "MKT"
        assert broker.submitted[-1].order.totalQuantity == 5
    assert len(_spreads(broker)) == 1


async def test_group_supersession_waits_for_both_bracket_transfers(
    rolling, monkeypatch
):
    models = await _open_group(rolling)
    runtime, broker, controller, (old, active, next_) = rolling
    checks = []

    async def check(owner):
        checks.append(
            tuple(
                owner.book.positions.for_signal(k).contract for k in ("alpha", "beta")
            )
        )
        return True

    monkeypatch.setattr("haymaker.controller.sync_coordinator.sync_brackets", check)
    _roll(controller)
    await settle_events()
    (combo,) = _spreads(broker)
    await broker.fill(combo, 1, price=1)
    for key, quantity, intent in (
        ("alpha", -5, TargetIntent.REVERSE),
        ("beta", -2, TargetIntent.OPEN),
    ):
        models[key].onData(
            PositionTarget(
                signal_key=key,
                contract=ES,
                target_quantity=quantity,
                intent=intent,
                metadata={"atr": 9},
            )
        )
        assert runtime.book.protection.for_signal(key).protection_inputs == {"atr": 5}
    assert len(broker.submitted) == 10 and not checks
    await broker.fill(combo, 2, price=1.75)
    assert not checks and controller.execution_in_progress
    close = broker.submitted[-1]
    assert close.contract == active and close.order.orderType == "MKT"
    assert close.order.totalQuantity == 5
    assert len(broker.submitted) == 15
    assert runtime.book.targets.for_signal("alpha").contract == ES
    assert runtime.book.targets.for_signal("beta").contract == ES
    for key in ("alpha", "beta"):
        assert runtime.book.targets.for_signal(key).protection_inputs == {"atr": 9}
        assert runtime.book.protection.for_signal(key).protection_inputs == {"atr": 5}
    runtime.contract_registry.today = DECEMBER_MARGIN
    await broker.fill(close)
    assert broker.submitted[-1].contract == next_

    await broker.fill(broker.submitted[-1])
    await controller._extra_sync
    assert checks == [(next_, active)]


async def test_group_late_callback_and_fees_belong_to_previous_generation(
    rolling, state_saver
):
    from unittest.mock import Mock
    from haymaker.blotter import Blotter

    await _open_group(rolling)
    runtime, broker, controller, (old, active, next_) = rolling
    runtime.book.blotter = Blotter(save_immediately=False, saver=Mock())
    roller = controller.future_roller
    _roll(controller)
    await settle_events()
    (first,) = _spreads(broker)
    item = await broker.fill(first, price=1.5)
    await controller._extra_sync

    runtime.contract_registry.today = datetime(2026, 12, 15)
    roller.roll()
    await settle_events()
    _, second = _spreads(broker)
    state = runtime.book.rolls.for_signal("alpha")
    assert state.roll_order_id == second.order.orderId
    assert state.reference_price is None
    broker.execDetailsEvent.emit(first, item)
    broker.orderStatusEvent.emit(first)
    await broker.commission(item)
    await broker.commission(item)
    assert runtime.book.rolls.for_signal("alpha") == state
    _check_endpoints(rolling, state_saver, 0, 2)
    item = await broker.fill(second, price=-0.5)
    await broker.commission(item)
    await controller._extra_sync
    assert runtime.book.positions.by_contract() == {next_: 2}
    assert len(_spreads(broker)) == 2
    for key in ("alpha", "beta"):
        assert runtime.book.protection.for_signal(key).price_adjustment == 1
    assert (
        runtime.book.rolls.for_series(state.series_key).stage
        is FutureRollStage.COMPLETE
    )
    assert [
        (row["order_id"], row["amount"], row["commission"])
        for row in runtime.book.blotter.blotter
    ] == [(first.order.orderId, 3, 1.25), (second.order.orderId, 2, 1.25)]


async def test_group_unregistered_checkpoint_stops_restart(
    rolling, monkeypatch, restart_group
):
    await _open_group(rolling)
    runtime, broker, controller, _ = rolling
    monkeypatch.setattr(
        controller.future_roller.executor, "_submit_roll", lambda state: None
    )
    _roll(controller)
    await settle_events()
    assert not _spreads(broker)
    assert (
        runtime.book.rolls.for_signal("alpha").stage is FutureRollStage.SUBMITTING_ROLL
    )
    fresh, session, restarted, _ = restart_group(rolling)
    assert await restarted.sync() is SyncOutcome.FAILED
    assert fresh.book.rolls.for_signal("alpha").stage is FutureRollStage.BLOCKED
    assert not _spreads(session)


async def test_group_waits_for_both_closes_then_skips_flat_signals(rolling):
    runtime, broker, controller, (old, _, _) = rolling
    models = _group_models(runtime)
    controller.verify_broker_account(())
    for key, quantity in (("alpha", 2), ("beta", -2)):
        models[key].onData(
            PositionTarget(
                signal_key=key,
                contract=ES,
                target_quantity=quantity,
                intent=TargetIntent.OPEN,
                metadata={"atr": 5},
            )
        )
        await broker.fill(broker.submitted[-1])
    closes = []
    for key in ("alpha", "beta"):
        models[key].onData(
            PositionTarget(
                signal_key=key,
                contract=ES,
                target_quantity=0,
                intent=TargetIntent.CLOSE,
            )
        )
        closes.append(broker.submitted[-1])
    _roll(controller)
    await settle_events()
    await broker.fill(closes[0])
    assert (
        runtime.book.rolls.for_signal("alpha").stage
        is FutureRollStage.WAITING_FOR_ACTIVE_WORK
    )
    assert not _spreads(broker)
    await broker.fill(closes[1])
    await controller._extra_sync
    assert not runtime.book.rolls.all(active_only=True)
    assert not runtime.book.positions.by_contract()
    assert not _spreads(broker)


@pytest.mark.parametrize("reverse", [True, False])
async def test_roll_pending_cancellations(rolling, reverse):
    from haymaker.book import RollState

    await _open_group(rolling)
    runtime, broker, controller, _ = rolling
    broker.delay_cancellations = True
    _roll(controller)
    await settle_events()
    assert not _spreads(broker)
    first, second = broker.cancellations[:2][:: -1 if reverse else 1]
    broker.confirm_cancel(first)
    await settle_events()
    controller.future_roller.recover()
    state = runtime.book.rolls.for_signal("alpha")
    assert state.brackets["alpha"].pending == (second.order.orderId,)
    assert len(broker.cancellations) == 4 and not _spreads(broker)
    assert second in broker.openTrades()
    saved = state.encode()
    assert RollState.decode(saved).encode() == saved
    del saved["brackets"][0]["oca_group"]
    with pytest.raises(ValueError, match="incomplete bracket checkpoint"):
        RollState.decode(saved)
    del saved["brackets"]
    with pytest.raises(ValueError, match="participant brackets missing"):
        RollState.decode(saved)
    broker.delay_cancellations = False
    broker.confirm_cancel(second)
    for trade in broker.cancellations[2:]:
        broker.confirm_cancel(trade)
    assert await wait_for_condition(lambda: len(_spreads(broker)) == 1)
    await broker.fill(_spreads(broker)[0], price=1)
    await settle_events()
    assert runtime.book.rolls.for_signal("alpha") is None


@pytest.mark.parametrize("outcome", ["transfer", "reject", "fill", "all_flat"])
async def test_roll_keeps_brackets_of_participant_closed_while_waiting(
    rolling, restart_group, state_saver, outcome
):
    models = await _open_group(rolling, (5, 0 if outcome == "all_flat" else -2))
    runtime, broker, controller, (old, _, _) = rolling
    models["alpha"].onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=0,
            intent=TargetIntent.CLOSE,
        )
    )
    close = broker.submitted[-1]
    _roll(controller)
    broker.delay_cancellations = True
    # Inject a failure of broker OCA so the roll must handle the surviving brackets.
    broker.hold_oca = True
    await broker.fill(close)
    assert len(broker.cancellations) == (2 if outcome == "all_flat" else 4)
    for trade in broker.cancellations:
        if runtime.book.orders.by_id(trade.order.orderId).signal_key == "beta":
            broker.confirm_cancel(trade)
    await settle_events()
    assert not _spreads(broker)
    controller.suspend_broker_work()
    rolling = restart_group(rolling)
    runtime, broker, controller, _ = rolling
    assert await controller.sync() is SyncOutcome.OK
    await settle_events()
    assert not _spreads(broker) and not broker.cancellations
    state = runtime.book.rolls.for_signal("alpha")
    assert {p.signal_key: p.filled_quantity for p in state.participants} == (
        {"alpha": 0} if outcome == "all_flat" else {"alpha": 0, "beta": -2}
    )
    first, last = runtime.book.orders.unsettled_brackets("alpha")
    broker.confirm_cancel(first.trade)
    await settle_events()
    assert not _spreads(broker)
    if outcome == "fill":
        await broker.fill(last.trade)
        assert not _spreads(broker)
        assert runtime.book.rolls.for_signal("alpha").stage is FutureRollStage.BLOCKED
        _check_endpoints(rolling, state_saver, -7, -1)
        return
    broker.confirm_cancel(last.trade)
    await settle_events()
    if outcome == "all_flat":
        assert runtime.book.rolls.for_signal("alpha") is None
        assert not _spreads(broker) and not broker.references
        _check_endpoints(rolling, state_saver, 0, -1)
        return
    (combo,) = _spreads(broker)
    assert combo.order.action == "SELL" and combo.order.totalQuantity == 2
    if outcome == "reject":
        broker.reject(combo)
        await _wait_for_roll(rolling, FutureRollStage.BLOCKED)
        state = runtime.book.rolls.for_signal("alpha")
        assert "original brackets restored" in state.failure_reason
        assert not state.brackets["alpha"].replacements
        _check_endpoints(rolling, state_saver, -2, -1)
    else:
        await broker.fill(combo, price=1)
        await settle_events()
        assert runtime.book.rolls.for_signal("alpha") is None
        _check_endpoints(rolling, state_saver, 0, -3)
    assert not runtime.book.orders.unsettled_brackets("alpha")


@pytest.mark.parametrize("phase", ["old", "new", "restore"])
async def test_roll_rejects_competing_broker_only_bracket(rolling, phase):
    await _open_group(rolling)
    runtime, broker, controller, (old, active, _) = rolling
    broker.delay_cancellations = phase == "old"
    _roll(controller)
    await settle_events()
    if phase != "old":
        (combo,) = _spreads(broker)
        broker.delay_submissions = True
        if phase == "restore":
            broker.reject(combo)
            await settle_events()
        else:
            await broker.fill(combo, price=1)
    state = runtime.book.rolls.for_signal("alpha")
    group = state.brackets["alpha"]
    oca = (
        runtime.book.orders.by_id(
            group.terms["STOP_LOSS"].order_id
        ).trade.order.ocaGroup
        if phase == "old"
        else group.oca_group
    )
    extra = broker.placeOrder(
        active if phase == "new" else old,
        ibi.StopOrder("SELL", 5, 90, ocaGroup=oca, ocaType=1),
    )
    broker.acknowledge(extra)
    if phase == "old":
        for trade in broker.cancellations:
            broker.confirm_cancel(trade)
    else:
        for brackets in state.brackets.values():
            for order_id in brackets.replacements.values():
                broker.acknowledge(runtime.book.orders.by_id(order_id).trade)
    await settle_events()
    blocked = runtime.book.rolls.for_signal("alpha")
    assert blocked.stage is FutureRollStage.BLOCKED
    assert str(extra.order.orderId) in blocked.failure_reason
    assert len(_spreads(broker)) == int(phase != "old")
    assert extra not in broker.cancellations


async def _pending_roll_brackets(rolling, rejected):
    """Acknowledge alpha's brackets while beta still holds up the batch."""
    await _open_group(rolling)
    runtime, broker, controller, _ = rolling
    _roll(controller)
    await settle_events()
    (combo,) = _spreads(broker)
    broker.delay_submissions = True
    if rejected:
        broker.reject(combo)
        await settle_events()
    else:
        await broker.fill(combo, price=1)
    state = runtime.book.rolls.for_signal("alpha")
    ids = state.brackets["alpha"].replacements
    stop = runtime.book.orders.by_id(ids["STOP_LOSS"]).trade
    profit = runtime.book.orders.by_id(ids["TAKE_PROFIT"]).trade
    broker.acknowledge(stop)
    broker.acknowledge(profit)
    await settle_events()
    return state, stop, profit


@pytest.mark.parametrize("rejected", [False, True])
async def test_full_roll_bracket_cancels_sibling_before_fill_status(
    rolling, monkeypatch, rejected
):
    runtime, broker, controller, _ = rolling
    state, stop, profit = await _pending_roll_brackets(rolling, rejected)
    requests = []
    cancel = controller.cancel

    def observe(trade):
        requests.append((trade, stop.orderStatus.status))
        return cancel(trade)

    monkeypatch.setattr(controller, "cancel", observe)
    broker.execute(stop)
    assert await wait_for_condition(lambda: bool(requests))
    broker.report_status(stop)
    await settle_events()
    assert requests == [(profit, "Submitted")]
    assert profit.orderStatus.status == "Cancelled"
    assert runtime.book.positions.blocked_direction("alpha") == 1
    for order_id in state.brackets["beta"].replacements.values():
        broker.acknowledge(runtime.book.orders.by_id(order_id).trade)
    await settle_events()
    result = runtime.book.rolls.for_series(state.series_key)
    if rejected:
        assert result.stage is FutureRollStage.BLOCKED
        assert "restored bracket filled" in result.failure_reason
    else:
        assert result.stage is FutureRollStage.COMPLETE
        assert not controller._trading_disabled


@pytest.mark.parametrize("rejected", [False, True])
async def test_roll_sibling_cancel_disconnect(
    rolling, monkeypatch, rejected, restart_group, state_saver
):
    """Inject suspension inside a local call to check the generation guard."""
    runtime, broker, controller, _ = rolling
    state, stop, profit = await _pending_roll_brackets(rolling, rejected)
    beta = state.brackets["beta"].replacements
    for order_id in beta.values():
        broker.acknowledge(runtime.book.orders.by_id(order_id).trade)
    other_winner = runtime.book.orders.by_id(beta["TAKE_PROFIT"]).trade
    requests = []
    cancel = controller.cancel

    def disconnect(trade):
        requests.append(trade)
        cancel(trade)
        controller.suspend_broker_work()
        monkeypatch.setattr(broker, "isConnected", lambda: False)

    monkeypatch.setattr(controller, "cancel", disconnect)
    broker.execute(stop)
    broker.execute(other_winner)
    assert await wait_for_condition(lambda: bool(requests))
    broker.report_status(stop)
    broker.report_status(other_winner)
    await settle_events()
    assert requests == [profit]
    assert state.generation not in controller.future_roller.executor._waits
    assert runtime.book.rolls.for_series(state.series_key).stage is state.stage
    resumed = restart_group(rolling)
    fresh, session, restarted, _ = resumed
    # The first comparison schedules a separate verification of both expiries.
    await restarted.sync()
    expected = FutureRollStage.BLOCKED if rejected else FutureRollStage.COMPLETE
    assert await wait_for_condition(
        lambda: fresh.book.rolls.for_series(state.series_key).stage is expected
    )
    assert await restarted.sync() is (
        SyncOutcome.FAILED if rejected else SyncOutcome.OK
    )
    assert restarted._trading_disabled is rejected
    _check_endpoints(resumed, state_saver, 0, -1)
    assert len(_spreads(session)) == 1
    assert len(session.submitted) == len(broker.submitted)


@pytest.mark.parametrize("policy", ["ignore", "warn", "restore", "remove"])
async def test_rejected_bag_restores_old_group(rolling, state_saver, policy):
    await _open_group(rolling)
    runtime, broker, controller, (old, _, _) = rolling
    controller.missing_brackets = policy
    _roll(controller)
    await settle_events()
    (combo,) = _spreads(broker)
    assert len(broker.cancellations) == 4
    broker.reject(combo)
    await _wait_for_roll(rolling, FutureRollStage.BLOCKED)
    state = runtime.book.rolls.for_signal("alpha")
    assert state.stage is FutureRollStage.BLOCKED
    assert "original brackets restored" in state.failure_reason
    _check_endpoints(rolling, state_saver, 3, -1)
    for key, quantity in (("alpha", 5), ("beta", -2)):
        group = state.brackets[key]
        assert group.restoring and not group.transferred
        assert set(group.replacements) == set(group.terms)
        for role, order_id in group.replacements.items():
            info = runtime.book.orders.by_id(order_id)
            assert info.active and info.trade.contract == old
            original = runtime.book.orders.by_id(group.terms[role].order_id).trade.order
            order = info.trade.order
            assert order.ocaGroup == group.oca_group != original.ocaGroup
            assert info.signed_total_quantity == -quantity
            assert (order.auxPrice, order.lmtPrice) == (
                original.auxPrice,
                original.lmtPrice,
            )
    assert len(_spreads(broker)) == 1


@pytest.mark.parametrize("rejected", [False, True])
async def test_roll_batch_waits_for_all_acknowledgements(
    rolling, monkeypatch, rejected
):
    await _open_group(rolling)
    runtime, broker, controller, (old, active, _) = rolling
    _roll(controller)
    await settle_events()
    (combo,) = _spreads(broker)
    before = len(broker.submitted)
    broker.delay_submissions = True
    if rejected:
        broker.reject(combo)
        await settle_events()
    else:
        await broker.fill(combo, price=1.5)
    batch = broker.submitted[before:]
    assert not any(t in broker.acknowledgements for t in batch)
    assert [t.order.orderType for t in batch] == ["STP", "LMT"] * 2
    assert all(
        t.order.transmit and t.contract == (old if rejected else active) for t in batch
    )
    assert len({t.order.ocaGroup for t in batch}) == 2
    controller.schedule_sync()
    controller.schedule_sync()
    assert controller.execution_in_progress
    pending = runtime.book.rolls.for_signal("alpha")
    controller.future_roller.recover()
    assert broker.submitted[before:] == batch
    gate = asyncio.Event()
    started = asyncio.Event()
    request = broker.reqPositionsAsync

    async def delayed():
        started.set()
        await gate.wait()
        return await request()

    monkeypatch.setattr(broker, "reqPositionsAsync", delayed)
    for trade in reversed(batch):
        assert not started.is_set()
        broker.acknowledge(trade, "PreSubmitted")
        await settle_events()
        assert runtime.book.rolls.for_signal("alpha") == pending
    assert await wait_for_condition(started.is_set)
    assert broker.submitted[before:] == batch
    gate.set()
    expected = FutureRollStage.BLOCKED if rejected else FutureRollStage.COMPLETE
    assert await wait_for_condition(
        lambda: runtime.book.rolls.for_series(pending.series_key).stage is expected
    )
    if controller._extra_sync:
        await controller._extra_sync
    assert broker.submitted[before:] == batch


async def test_restart_with_omitted_cancelled_bracket_size(rolling, restart_group):
    await _open_group(rolling)
    _, broker, controller, _ = rolling
    broker.delay_cancellations = True
    _roll(controller)
    assert broker.cancellations
    controller.suspend_broker_work()
    for trade in broker.cancellations:
        broker.offline_cancel(trade)
    _, session, restarted, _ = restart_group(rolling)
    completed = await session.reqCompletedOrdersAsync(apiOnly=False)
    bracket_trade = next(t for t in completed if t.orderStatus.status == "Cancelled")
    bracket_trade.order.totalQuantity = 0

    outcome = await restarted.sync()
    await settle_events()
    assert bracket_trade.order.totalQuantity == 0
    assert outcome is SyncOutcome.OK
    assert len(_spreads(session)) == 1


async def test_roll_waits_for_observed_oca_reduction(rolling):
    runtime, broker, controller, (old, active, _) = rolling
    model = _group_models(runtime)["alpha"]
    model.oca_type = 2
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=3,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[0])
    stop, profit = broker.openTrades()
    await broker.fill(stop, 1)
    broker.apply_oca(stop, remaining={profit.order.orderId: 2})
    _roll(controller)
    await settle_events()
    assert not broker.cancellations and not _spreads(broker)
    assert (
        runtime.book.rolls.for_signal("alpha").stage
        is FutureRollStage.WAITING_FOR_ACTIVE_WORK
    )
    broker.deliver_oca(profit)
    await settle_events()
    (spread,) = _spreads(broker)
    assert spread.order.totalQuantity == 2
    await broker.fill(spread, price=1)
    assert runtime.book.rolls.for_signal("alpha") is None
    assert [(t.contract, t.order.totalQuantity) for t in broker.openTrades()] == [
        (active, 2),
        (active, 2),
    ]


@pytest.mark.parametrize("another_fill", [False, True])
async def test_transfer_partial_stop_remainder_after_restart(
    rolling, restart_group, state_saver, another_fill
):
    runtime, broker, controller, (old, active, _) = rolling
    model = _group_models(runtime)["alpha"]
    model.take_profit = None
    controller.verify_broker_account(())
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=3,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[0])
    (stop,) = broker.openTrades()
    await broker.fill(stop, 1)
    assert runtime.book.positions.filled_quantity(old) == broker.quantities[old] == 2

    broker.delay_cancellations = True
    _roll(controller)
    await settle_events()
    assert broker.cancellations == [stop]
    controller.suspend_broker_work()
    state_saver.round_trip_bson()
    fresh, session, restarted, _ = restart_group(rolling, cached_fills=[])
    assert await restarted.sync() is SyncOutcome.OK
    (pending,) = session.openTrades()
    state = fresh.book.rolls.for_signal("alpha")
    term = state.brackets["alpha"].terms["STOP_LOSS"]
    assert term.executed_quantity == 1 and term.options["totalQuantity"] == 2
    if another_fill:
        await session.fill(pending, 1)
        assert fresh.book.rolls.for_signal("alpha").stage is FutureRollStage.BLOCKED
        assert fresh.book.positions.filled_quantity(old) == session.quantities[old] == 1
        assert not _spreads(session)
        return
    session.confirm_cancel(pending)
    await settle_events()
    (spread,) = _spreads(session)
    assert spread.order.totalQuantity == 2
    await session.fill(spread, price=1.5)
    (replacement,) = session.openTrades()
    assert replacement.contract == active
    assert replacement.order.totalQuantity == 2
    assert replacement.order.auxPrice == 91.5
    assert not restarted._trading_disabled
    assert fresh.book.rolls.for_signal("alpha") is None


@pytest.mark.parametrize("missing", [False, True])
async def test_restart_pending_cancel(rolling, restart_group, state_saver, missing):
    await _open_group(rolling)
    runtime, broker, controller, _ = rolling
    broker.delay_cancellations = True
    _roll(controller)
    for trade in broker.cancellations[:-1]:
        broker.confirm_cancel(trade)
        controller.schedule_sync()
        await settle_events()
    assert not _spreads(broker)
    controller.suspend_broker_work()
    rolling = restart_group(rolling)
    fresh, session, restarted, _ = rolling
    (pending,) = [
        t for t in session.openTrades() if t.orderStatus.status == "PendingCancel"
    ]
    if missing:
        session.set_cached_trades([t for t in session.trades() if t is not pending])
    result = await restarted.sync()
    await settle_events()
    assert not _spreads(session) and not session.cancellations
    _check_endpoints(rolling, state_saver, 3, -1)
    if missing:
        assert result is SyncOutcome.FAILED
        return
    assert result is SyncOutcome.OK
    session.confirm_cancel(pending)
    await settle_events()
    assert len(_spreads(session)) == 1


@pytest.mark.parametrize("rejected", [False, True])
@pytest.mark.parametrize(
    "interrupt",
    [
        "uncertain",
        "waiting",
        "bad_oca",
        "oversized",
    ],
)
async def test_recover_batch(
    rolling, restart_group, state_saver, monkeypatch, rejected, interrupt
):
    await _open_group(rolling)
    runtime, broker, controller, (old, active, _) = rolling
    _roll(controller)
    await settle_events()
    (combo,) = _spreads(broker)
    broker.delay_submissions = True
    if interrupt == "uncertain":
        submit = controller.trade

        def suspend(*args, **kwargs):
            trade = submit(*args, **kwargs)
            controller.suspend_broker_work()
            return trade

        monkeypatch.setattr(controller, "trade", suspend)
    if rejected:
        broker.reject(combo)
        await settle_events()
    else:
        await broker.fill(combo, price=1.5)
    controller.suspend_broker_work()
    batch = [t for t in broker.openTrades() if t.orderStatus.status == "PendingSubmit"]
    assert len(batch) == (1 if interrupt == "uncertain" else 4)
    rolling = restart_group(rolling)
    fresh, session, restarted, _ = rolling
    batch = [t for t in session.openTrades() if t.orderStatus.status == "PendingSubmit"]
    if interrupt == "bad_oca":
        batch[-1].order.ocaGroup = "unrelated"
    if interrupt == "oversized":
        last = batch[-1]
        submitted_size = last.order.totalQuantity
        session.resize(last, submitted_size + 1)
        assert last.order.totalQuantity == submitted_size + 1
        session.acknowledge(last)
    result = await restarted.sync()
    if interrupt == "waiting":
        assert result is SyncOutcome.OK
        restarted.schedule_sync()
        for trade in session.openTrades():
            if trade.orderStatus.status == "PendingSubmit":
                session.acknowledge(trade)
                session.acknowledge(trade)
        await settle_events()
        if restarted._extra_sync:
            await restarted._extra_sync
    else:
        assert result is SyncOutcome.FAILED
    state = fresh.book.rolls.for_series(fresh.contract_registry.series_key(old))
    assert state.stage is (
        FutureRollStage.COMPLETE
        if not rejected and interrupt == "waiting"
        else FutureRollStage.BLOCKED
    )
    assert len(session.submitted) == len(broker.submitted)
    _check_endpoints(rolling, state_saver, *((3, -1) if rejected else (0, 2)))


@pytest.mark.parametrize("outcome", ["cancel", "reject", "timeout", "fill"])
async def test_old_expiry_recovery_after_disconnect(
    rolling, restart_group, state_saver, outcome
):
    await _open_group(rolling)
    runtime, broker, controller, _ = rolling
    _roll(controller)
    await settle_events()
    controller.suspend_broker_work()
    (combo,) = _spreads(broker)
    broker.offline_cancel(combo)
    rolling = restart_group(rolling)
    fresh, session, restarted, (old, active, _) = rolling
    (combo,) = _spreads(session)
    if outcome != "cancel":
        combo.log.append(
            ibi.TradeLogEntry(
                time=datetime.now(timezone.utc),
                status="Cancelled",
                errorCode=201,
                message="rejected",
            )
        )
    session.cache_trade(combo)
    session.delay_submissions = outcome in {"timeout", "fill"}
    await restarted.sync()
    await settle_events()
    state = fresh.book.rolls.for_signal("alpha")
    if session.delay_submissions:
        assert state.stage is FutureRollStage.RESTORING
        (bag,) = _spreads(session)
        session.confirm_cancel(bag)
        restarted.schedule_sync()
        await settle_events()
        if outcome == "timeout":
            deadline = restarted.future_roller.executor._waits[state.generation][1]
            deadline._run()
        else:
            group = state.brackets["alpha"]
            stop = fresh.book.orders.by_id(group.replacements["STOP_LOSS"]).trade
            session.acknowledge(stop)
            await session.fill(stop)
            assert fresh.book.positions.blocked_direction("alpha") == 1
            assert (
                fresh.book.rolls.for_signal("alpha").stage is FutureRollStage.RESTORING
            )
            for order_id in state.brackets["beta"].replacements.values():
                session.acknowledge(fresh.book.orders.by_id(order_id).trade)
    await settle_events()
    if restarted._extra_sync:
        await restarted._extra_sync
    state = fresh.book.rolls.for_signal("alpha")
    assert state.stage is FutureRollStage.BLOCKED
    assert len(_spreads(session)) == 1
    _check_endpoints(rolling, state_saver, -2 if outcome == "fill" else 3, -1)
    assert sum(len(g.replacements) for g in state.brackets.values()) == (
        0 if outcome == "cancel" else 4
    )
    if outcome == "reject":
        assert "original brackets restored" in state.failure_reason
    if outcome == "timeout":
        assert "Unconfirmed" in state.failure_reason


async def test_roll_cancel_disconnect_stops_loop(rolling, monkeypatch, restart_group):
    """Inject suspension during the first local request and resume the rest once."""
    await _open_group(rolling)
    runtime, broker, controller, _ = rolling
    cancel = controller.cancel

    def disconnect(trade):
        cancel(trade)
        controller.suspend_broker_work()

    monkeypatch.setattr(controller, "cancel", disconnect)
    _roll(controller)
    await settle_events()
    assert len(broker.cancellations) == 1 and not _spreads(broker)
    fresh, session, restarted, _ = restart_group(rolling)
    assert await restarted.sync() is SyncOutcome.OK
    await settle_events()
    assert len(session.cancellations) == 3 and len(_spreads(session)) == 1


async def test_two_series_share_one_scheduled_comparison(rolling, monkeypatch):
    runtime, broker, controller, chain = rolling
    second = [
        ibi.Future(
            "NQ",
            conId=c.conId + 10,
            localSymbol=f"NQ-{c.conId}",
            exchange=c.exchange,
            currency=c.currency,
            multiplier="20",
            lastTradeDateOrContractMonth=c.lastTradeDateOrContractMonth,
        )
        for c in chain
    ]
    registry = runtime.contract_registry
    registry.register_contract_spec(ibi.Future("NQ", exchange="CME"))
    registry.reset_data(
        [
            [
                ibi.ContractDetails(contract=c, timeZoneId="UTC", minTick=0.25)
                for c in contracts
            ]
            for contracts in (chain, second)
        ]
    )
    broker.register_contracts(*second)
    models = _group_models(runtime)
    controller.verify_broker_account(())
    for key, contracts in zip(("alpha", "beta"), (chain, second)):
        models[key].onData(
            PositionTarget(
                signal_key=key,
                contract=registry.contract_spec_for(contracts[0]),
                target_quantity=1,
                intent=TargetIntent.OPEN,
                metadata={"atr": 5},
            )
        )
        await broker.fill(broker.submitted[-1])
    read = broker.reqPositionsAsync
    in_progress = False

    async def positions():
        nonlocal in_progress
        assert not in_progress
        in_progress = True
        await asyncio.sleep(0)
        in_progress = False
        return await read()

    monkeypatch.setattr(broker, "reqPositionsAsync", positions)
    # Keep one BAG acknowledgement from invalidating the other snapshot.
    broker.delay_submissions = True
    _roll(controller)
    controller.schedule_sync()
    assert await wait_for_condition(lambda: len(_spreads(broker)) == 2)
    first, last = _spreads(broker)
    broker.delay_submissions = False
    broker.acknowledge(first)
    broker.acknowledge(last)
    await broker.fill(first, price=1)
    await settle_events()
    assert controller.execution_in_progress and controller._scheduled
    assert broker.position_requests == 3
    await broker.fill(last, price=1)
    await settle_events()
    await controller._extra_sync
    assert broker.position_requests == 5
    assert not runtime.book.rolls.all(active_only=True)
    assert not controller._trading_disabled


async def test_partial_then_second_bracket_fill_stays_blocked(rolling, state_saver):
    await _open_group(rolling)
    runtime, broker, controller, _ = rolling
    _roll(controller)
    await settle_events()
    broker.delay_submissions = True
    await broker.fill(_spreads(broker)[0], price=1)
    state = runtime.book.rolls.for_signal("alpha")
    ids = state.brackets["alpha"].replacements
    stop = runtime.book.orders.by_id(ids["STOP_LOSS"]).trade
    broker.acknowledge(stop)
    await broker.fill(stop, 1)
    await broker.fill(stop, 1)
    assert runtime.book.rolls.for_signal("alpha").stage is FutureRollStage.BLOCKED
    assert runtime.book.targets.for_signal("alpha").target_quantity == 5
    assert stop.remaining() == 3
    _check_endpoints(rolling, state_saver, 0, 0)


@pytest.mark.parametrize("mismatch", [True, False])
async def test_roll_cache_check_preserves_superseding_adjustment(rolling, mismatch):
    runtime, broker, controller, (old, active, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    model.onData(PositionTarget(contract=ES, target_quantity=1))
    await broker.fill(broker.submitted[-1])
    runtime.contract_registry.today = IN_MARGIN
    model.onData(PositionTarget(contract=ES, target_quantity=2))
    pending = broker.submitted[-1]
    assert pending.contract == active
    model.onData(PositionTarget(contract=ES, target_quantity=4))
    generation = controller.broker_generation
    if mismatch:
        broker.quantities[old] = 0
    _roll(controller)
    broker.quantities[old] = 1
    if mismatch:
        assert controller.roll_discovery_pending
        _roll(controller)
        assert not runtime.book.rolls.all()
    assert generation == controller.broker_generation
    await broker.fill(pending)
    # A cache mismatch defers discovery until after the adjustment settles.
    # An already reserved roll finishes before execution can increase again.
    if mismatch:
        await broker.fill(broker.openTrades()[0])
        await controller._extra_sync
    (spread,) = _spreads(broker)
    await broker.fill(spread)
    if not mismatch:
        await broker.fill(broker.openTrades()[0])
    additions = [
        t for t in broker.submitted if t.contract == active and t is not pending
    ]
    assert len(additions) == 1 and additions[0].order.totalQuantity == 2
    assert runtime.book.positions.by_contract() == {active: 4}
    assert not runtime.book.orders.outstanding_adjustments()
    assert len(_spreads(broker)) == 1


@pytest.mark.parametrize("target", [0, -2])
async def test_partial_entry_gets_brackets_before_new_target_during_write(
    rolling, order_saver, monkeypatch, target
):
    runtime, broker, controller, (old, _, _) = rolling
    book = runtime.book
    controller.sync_resync_delay = 0
    model = BracketExecutionModel("alpha", stop=FixedStop(2))
    opening = PositionTarget(
        signal_key="alpha",
        contract=ES,
        target_quantity=2,
        intent=TargetIntent.OPEN,
        metadata={"atr": 5},
    )
    model.onData(opening)
    (entry,) = broker.submitted
    item = await broker.fill(entry, 1)
    await broker.commission(item)
    entered, release = Event(), Event()
    write = order_saver.replace_book

    def pause(document, expected):
        if document.get("partial_entry_finalized"):
            entered.set()
            assert release.wait(5)
        write(document, expected)

    monkeypatch.setattr(order_saver, "replace_book", pause)
    book._writer.enable_async()
    try:
        broker.cancelOrder(entry.order)
        try:
            assert await wait_for_condition(entered.is_set)
            assert not book.order_write_confirmed(entry.order.orderId)
            assert book.signal_deferred("alpha")
            model.onData(
                PositionTarget(
                    signal_key="alpha",
                    contract=ES,
                    target_quantity=target,
                    intent=TargetIntent.REVERSE if target else TargetIntent.CLOSE,
                    metadata={"atr": 9},
                )
            )
            assert book.targets.for_signal("alpha").target_quantity == target
            assert broker.submitted == [entry]
        finally:
            release.set()
            await controller._extra_sync
            await settle_events()
        assert not controller._trading_disabled
        _, stop, close = broker.submitted
        assert stop.order.orderType == "STP" and stop.order.auxPrice == 90
        assert close.order.orderType == "MKT"
        assert stop.order.totalQuantity == close.order.totalQuantity == 1
        assert stop.order.ocaGroup and stop.order.ocaGroup == close.order.ocaGroup
    finally:
        await book.close()


@pytest.mark.parametrize(
    "direction,case",
    [
        (1, "hold"),
        (-1, "hold"),
        (1, "roll"),
        (1, "reverse"),
        (1, "mismatch"),
        (1, "weighted"),
    ],
)
async def test_cancelled_partial_entry(rolling, direction, case):
    runtime, broker, controller, (old, active, _) = rolling
    model = BracketExecutionModel(
        "alpha",
        name="brackets",
        stop=FixedStop(2),
        take_profit=TakeProfitAsStopMultiple(2, 2),
    )
    size = 4 if case == "weighted" else 2
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=ES,
            target_quantity=direction * size,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    entry = broker.submitted[0]
    await broker.fill(entry, 2 if size == 4 else 1)
    if size == 4:
        await broker.fill(entry, 1, price=103)
    if case == "roll":
        _roll(controller)
    elif case == "reverse":
        model.onData(
            PositionTarget(
                signal_key="alpha",
                contract=ES,
                target_quantity=-2,
                intent=TargetIntent.REVERSE,
                metadata={"atr": 9},
            )
        )
    elif case == "mismatch":
        broker.quantities[old] = 2
    broker.cancelOrder(entry.order)
    assert entry.orderStatus.status == "PendingCancel"
    assert runtime.book.orders.outstanding_adjustments()
    assert await wait_for_condition(entry.isDone)
    assert runtime.book.orders.by_id(1).terminal
    await controller._extra_sync
    await settle_events()
    if case == "mismatch":
        assert controller._trading_disabled
        assert broker.submitted == [entry]
        return
    assert not controller._trading_disabled
    state = runtime.book.positions._for_signal("alpha")
    quantity = direction * (size - 1)
    assert state.target_quantity == (-2 if case == "reverse" else None)
    assert state.protection.entry_quantity == quantity
    assert state.protection.entry_price == (101 if size == 4 else 100)
    assert entry.order.totalQuantity == size
    assert entry.orderStatus.status == "Cancelled"
    assert runtime.book.orders.by_id(1).partial_entry_finalized
    stop, profit = broker.submitted[1:3]
    assert stop.order.orderType == "STP" and profit.order.orderType == "LMT"
    assert stop.order.totalQuantity == profit.order.totalQuantity == abs(quantity)
    assert stop.order.ocaGroup == profit.order.ocaGroup
    if case == "roll":
        assert isinstance(broker.submitted[-1].contract, ibi.Bag)
        assert broker.submitted[-1].order.totalQuantity == 1
    elif case == "reverse":
        assert broker.submitted[3].order.ocaGroup == stop.order.ocaGroup
        assert state.target.protection_inputs["atr"] == 9
    else:
        broker.orderStatusEvent.emit(entry)
        assert await controller.sync() is SyncOutcome.OK
        assert len(broker.submitted) == 3


async def test_failed_cancel_cannot_authorize_roll(rolling):
    await _open_group(rolling)
    runtime, broker, controller, _ = rolling
    broker.delay_cancellations = True
    _roll(controller)
    await settle_events()
    stop = broker.cancellations[0]
    assert stop.orderStatus.status == "PendingCancel"
    broker.wrapper.error(stop.order.orderId, 161, "Order not cancellable", "")
    await settle_events()
    assert stop.isDone() and not _spreads(broker)
    assert controller._trading_disabled
    assert runtime.book.safety.review_reason
    info = runtime.book.orders.by_id(stop.order.orderId)
    assert info.unsettled and not info.cancelled


async def test_blocked_contract_roll_reserves_both_expiries(rolling):
    runtime, broker, controller, (old, new, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    model.onData(PositionTarget(contract=ES, target_quantity=2))
    await broker.fill(broker.submitted[-1])
    _roll(controller)
    await settle_events()
    combo = broker.submitted[-1]
    await broker.fill(combo, 1, price=2)
    broker.confirm_cancel(combo)
    # Controller dispatches the settled order before the follow-up sync.
    await asyncio.sleep(0)
    (state,) = runtime.book.rolls.all()
    assert state.stage is FutureRollStage.BLOCKED
    for contract in (old, new):
        assert runtime.book.rolls.for_contract(contract) is state
        model.onData(PositionTarget(contract=ES, target_quantity=3))
    assert broker.submitted[-1] is combo
    await settle_events()
    assert controller._trading_disabled
    assert not broker.openTrades()
