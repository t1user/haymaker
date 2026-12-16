from runtime_helpers import replace_signal_state, read_positions

"""Independent real-Controller roll scenarios, driven only at the IB boundary."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone

import ib_insync as ibi
import pytest
from signal_execution_harness import PositionBroker, settle_events

from haymaker.book import Book, FutureRollStage
from haymaker.components import (
    BracketExecutionModel,
    FixedStop,
    TargetIntent,
    PositionTarget,
    SerialTargetExecutionModel,
    StandardOrderRole,
    TakeProfitAsStopMultiple,
)
from haymaker.contract_registry import ContractRegistry
from haymaker.controller import Controller
from haymaker.controller.controller import SyncOutcome
from haymaker.details_processor import Details


@pytest.mark.parametrize(
    "unavailable", ["disconnected", "startup", "recovering", "syncing"]
)
async def test_daily_roll_defers_unavailable_state_without_persisting_block(
    rolling, monkeypatch, unavailable
):
    """Process timers cannot convert an empty outage cache into durable damage."""
    runtime, broker, controller, (old, _, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    model.onData(PositionTarget(contract=old, target_quantity=2))
    await broker.fill(broker.submitted[-1])
    original_positions = broker.positions
    monkeypatch.setattr(broker, "positions", lambda: [])
    if unavailable == "disconnected":
        monkeypatch.setattr(broker, "isConnected", lambda: False)
        broker.disconnectedEvent.emit()
    elif unavailable == "startup":
        controller.suspend_broker_work()
    elif unavailable == "recovering":
        import asyncio

        event = asyncio.Event()
        event.set()
        controller.set_sync_abort_event(event)
    else:
        await controller._sync_lock.acquire()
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
@pytest.mark.parametrize("delivery", ["normal", "late", "history"])
async def test_signal_roll_refreshes_after_pending_entry_or_close(
    rolling, close_first, delivery
):
    """Pending entry grows the roll; pending close removes it without a BAG."""
    runtime, broker, controller, (old, active, _) = rolling
    model = BracketExecutionModel("alpha", name="brackets", stop=FixedStop(2))
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=old,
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
                contract=old,
                target_quantity=0,
                intent=TargetIntent.CLOSE,
            )
        )
    pending = broker.submitted[-1]
    controller.future_roller.roll()
    key = runtime.contract_registry.series_key(old)
    assert (
        runtime.book.rolls.for_series(key).stage
        is FutureRollStage.WAITING_FOR_ACTIVE_WORK
    )
    if delivery == "normal":
        await broker.fill(pending)
    else:
        controller._broker_ready = False
        item = await broker.fill(pending, withhold_execution=True)
        controller.future_roller.recover()
        assert (
            runtime.book.rolls.for_series(key).stage
            is FutureRollStage.WAITING_FOR_ACTIVE_WORK
        )
        if delivery == "history":
            pending.fills.append(item)
            assert await controller.sync() is SyncOutcome.OK
        else:
            await broker.deliver_execution(pending, item)
    await settle_events()
    if close_first:
        assert not any(isinstance(t.contract, ibi.Bag) for t in broker.submitted)
        assert runtime.book.rolls.for_series(key).stage is FutureRollStage.COMPLETE
        assert runtime.book.positions._for_signal("alpha").filled_quantity == 0
    else:
        combo = broker.submitted[-1]
        assert isinstance(combo.contract, ibi.Bag)
        assert combo.order.totalQuantity == 2
        (stop,) = runtime.book.orders.active(role="STOP_LOSS", contract=old)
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


async def test_signal_roll_rejects_replaced_position_before_submission(rolling):
    """Recovery cannot use an old position's plan for a new position."""
    runtime, broker, controller, (old, _, _) = rolling
    model = BracketExecutionModel("alpha", name="brackets", stop=FixedStop(2))
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=old,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    entry = broker.submitted[-1]
    await broker.fill(entry, 1)
    controller.future_roller.roll()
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
    now = datetime.now(timezone.utc)
    chain = [
        ibi.Future(
            "ES",
            conId=index,
            exchange="CME",
            currency="USD",
            multiplier="50",
            localSymbol=f"ES-{index}",
            lastTradeDateOrContractMonth=(now + timedelta(days=days)).strftime(
                "%Y%m%d"
            ),
        )
        for index, days in enumerate((-30, 60, 150), 1)
    ]
    registry = ContractRegistry()
    registry.register_contract_spec(ibi.Future("ES", exchange="CME"))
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


@pytest.mark.parametrize("newer_target", [False, True])
async def test_contract_roll_transfers_once_and_respects_new_explicit_target(
    rolling, newer_target, state_saver
):
    """Physical combo legs and concrete targets agree after resumed completion."""
    runtime, broker, controller, (old, active, next_) = rolling
    model = SerialTargetExecutionModel(name="serial")
    book = runtime.book
    book.publish_identity(mode=controller.execution_mode)
    key = runtime.contract_registry.contract_spec_key(old)
    for contract, quantity in ((old, 2), (active, 1)):
        model.onData(PositionTarget(contract=contract, target_quantity=quantity))
        await broker.fill(broker.submitted[-1])
    assert book.positions.quantity_for_contract_spec(key) == 3
    assert book.positions.for_contract_spec(key) == {old: 2, active: 1}
    assert read_positions(state_saver) == {old.conId: 2, active.conId: 1}
    [doc] = state_saver.read({"state_type": "contract_execution"})
    assert doc["contract_spec_key"] == key
    for field in ("positions", "targets"):
        assert [row["conId"] for row in doc[field]] == [old.conId, active.conId]
    notifications = []
    controller.future_roller.completedEvent += notifications.append
    controller.future_roller.roll()
    combo = broker.submitted[-1]
    assert isinstance(combo.contract, ibi.Bag)
    assert book.orders.by_id(combo.order.orderId).contract_spec_key == key
    if newer_target:
        model.onData(PositionTarget(contract=active, target_quantity=5))
        assert broker.submitted[-1] is combo
    await broker.fill(combo, 1)
    assert runtime.book.positions.filled_quantity(old) == broker.quantities[old] == 1
    assert notifications == []
    assert read_positions(state_saver) == {old.conId: 1, active.conId: 2}
    # Exercise recovery without the Trade's filledEvent callback.
    await broker.fill(combo, 1, notify_filled=False)
    controller.future_roller.recover()
    await settle_events()
    assert len(notifications) == 1
    assert runtime.book.targets.for_contract(old).target_quantity == 0
    assert runtime.book.targets.for_contract(active).target_quantity == (
        5 if newer_target else 3
    )
    assert book.positions.for_contract_spec(key) == {active: 3}
    assert read_positions(state_saver) == {active.conId: 3}
    if newer_target:
        adjustment = broker.submitted[-1]
        assert adjustment.contract == active
        assert adjustment.order.totalQuantity == 2
        await broker.fill(adjustment)
    assert runtime.book.positions.filled_quantity(active) == broker.quantities[active]
    assert runtime.book.positions.filled_quantity(old) == broker.quantities[old] == 0
    count = len(broker.submitted)
    controller.future_roller.recover()
    model.recover()
    assert len(broker.submitted) == count
    for submitted in broker.submitted:
        for item in submitted.fills:
            await broker.commission(submitted, item)
        assert not len(submitted.filledEvent)
        assert not len(submitted.cancelledEvent)
    assert not book.orders.query()
    assert not book.orders._bound


@pytest.mark.parametrize("reverse_during_roll", [False, True, "back"])
async def test_signal_roll_preserves_position_and_pending_reversal(
    rolling, reverse_during_roll, order_saver
):
    """Replacement protection precedes continuation; pending OPEN stays distinct."""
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
            contract=old,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[-1])
    position_id = runtime.book.positions._for_signal("alpha").position_id
    controller.future_roller.roll()
    combo = broker.submitted[-1]
    assert isinstance(combo.contract, ibi.Bag)
    if reverse_during_roll:
        model.onData(
            PositionTarget(
                signal_key="alpha",
                contract=next_,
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
                contract=old,
                target_quantity=2,
                intent=TargetIntent.REVERSE,
                metadata={"atr": 7},
            )
        )
        assert runtime.book.signal_direction("alpha") == 1
        reverse_during_roll = False
    await broker.fill(combo, notify_filled=False)
    controller.future_roller.recover()
    await settle_events()
    state = runtime.book.positions._for_signal("alpha")
    assert state.contract == active
    assert state.protection.entry_contract == old
    assert state.protection.entry_price == 100
    assert state.protection.price_adjustment == combo.orderStatus.avgFillPrice
    assert state.position_id == position_id
    assert state.target_contract == (next_ if reverse_during_roll else active)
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


@pytest.mark.parametrize("delivery", ["late", "history", "cancel"])
async def test_contract_roll_resumes_once_after_adjustment(rolling, delivery):
    runtime, broker, controller, (old, active, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    model.onData(PositionTarget(contract=old, target_quantity=1))
    await broker.fill(broker.submitted[-1])
    model.onData(PositionTarget(contract=active, target_quantity=2))
    pending = broker.submitted[-1]
    controller.future_roller.roll()
    key = runtime.contract_registry.series_key(old)
    assert (
        runtime.book.rolls.for_series(key).stage
        is FutureRollStage.WAITING_FOR_ACTIVE_WORK
    )
    controller._broker_ready = False
    if delivery == "cancel":
        broker.cancelOrder(pending.order)
    else:
        item = await broker.fill(pending, withhold_execution=True)
        controller.future_roller.recover()
        assert (
            runtime.book.rolls.for_series(key).stage
            is FutureRollStage.WAITING_FOR_ACTIVE_WORK
        )
        assert broker.submitted[-1] is pending
        if delivery == "history":
            pending.fills.append(item)
            assert await controller.sync() is SyncOutcome.OK
        else:
            await broker.deliver_execution(pending, item)
    await settle_events()
    controller.future_roller.recover()
    assert len([t for t in broker.submitted if isinstance(t.contract, ibi.Bag)]) == 1


async def test_waiting_roll_cannot_move_entry_without_initial_stop(
    rolling, monkeypatch
):
    runtime, broker, controller, (old, _, _) = rolling
    model = BracketExecutionModel("alpha", name="brackets", stop=FixedStop(2))
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=old,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    (entry,) = broker.submitted
    await broker.fill(entry, 1)
    controller.future_roller.roll()
    await broker.fill(entry, 1, notify_events=False)
    monkeypatch.setattr(controller, "trade", lambda *args, **kwargs: None)
    controller.sync_resync_delay = 0
    assert await controller.sync() is SyncOutcome.FAILED
    assert broker.submitted == [entry]
    assert runtime.book.positions.filled_quantity(old) == 2


async def test_restore_rolled_brackets_on_cold_restart(
    rolling, atom_runtime_factory, order_saver, state_saver, monkeypatch
):
    """Rebuild both translated exits after their original evidence has retired."""
    runtime, broker, controller, (old, active, _) = rolling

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
            contract=old,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    entry = broker.submitted[0]
    item = await broker.fill(entry, price=100.15)
    await broker.commission(entry, item)
    controller.future_roller.roll()
    combo = broker.submitted[-1]
    item = await broker.fill(combo, price=1.32)
    await broker.commission(combo, item)
    assert runtime.book.protection.for_signal("alpha").price_adjustment == 1.32
    original = broker.openTrades()
    assert original[0].order.auxPrice == 91.5
    assert original[1].order.lmtPrice == 121.5
    assert len(original) == 2
    for exit_trade in original:
        assert exit_trade.contract == active
        broker.cancelOrder(exit_trade.order)
        assert not runtime.book.orders.by_id(exit_trade.order.orderId)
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
            contract=old,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    original = runtime.book.targets.for_signal("alpha")
    entry = broker.submitted[0]
    await broker.commission(entry, await broker.fill(entry))
    controller.future_roller.roll()
    combo = broker.submitted[-1]
    await broker.commission(combo, await broker.fill(combo))
    await settle_events()
    registry = ContractRegistry()
    registry.register_contract_spec(ibi.Future("ES", exchange="CME"))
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
    assert target == replace(original, contract=active)
    assert cold.protection.for_signal("alpha").entry_contract == old
    cold.update_signal_target(replace(target, contract=old, target_quantity=-2))
    with pytest.raises(KeyError):
        cold.validate_ownership()


async def test_signal_completion_checks_destination_policy(rolling, monkeypatch):
    runtime, broker, controller, (old, active, _) = rolling
    model = BracketExecutionModel("alpha", name="brackets", stop=FixedStop(2))
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=old,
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
    controller.future_roller.roll()
    await broker.fill(broker.submitted[-1])
    await controller._extra_sync
    assert checks == [active]


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize(
    "roles", [(), ("STOP_LOSS",), ("TAKE_PROFIT",), ("STOP_LOSS", "TAKE_PROFIT")]
)
async def test_transfer_existing_exits(rolling, roles, direction):
    runtime, broker, controller, (old, active, _) = rolling
    model = BracketExecutionModel(
        "alpha",
        name="brackets",
        stop=FixedStop(2),
        take_profit=TakeProfitAsStopMultiple(2, 2),
    )
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=old,
            target_quantity=direction * 2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[0])
    for trade in broker.submitted[1:]:
        if runtime.book.orders.by_id(trade.order.orderId).role not in roles:
            broker.cancelOrder(trade.order)
    controller.future_roller.roll()
    spread = 1.25 * direction
    await broker.fill(broker.submitted[-1], price=spread)
    await settle_events()
    assert runtime.book.positions.for_signal("alpha").contract == active
    assert runtime.book.rolls.for_signal("alpha") is None
    assert broker.quantities[old] == 0
    assert broker.quantities[active] == direction * 2
    exits = broker.openTrades()
    assert (
        tuple(runtime.book.orders.by_id(t.order.orderId).role for t in exits) == roles
    )
    assert len({t.order.ocaGroup for t in exits}) == int(bool(roles))
    for trade in exits:
        assert trade.contract == active
        assert trade.order.ocaGroup and trade.order.ocaType in (1, 2, 3)
        assert trade.order.totalQuantity == 2
        if trade.order.orderType == "STP":
            assert trade.order.auxPrice == 100 - direction * 10 + spread
        else:
            assert trade.order.lmtPrice == 100 + direction * 20 + spread
    assert len(broker.references) == len(set(broker.references)) == 4 + len(roles)


@pytest.mark.parametrize("delayed", [True, False])
@pytest.mark.parametrize("reject", [("STP",), ("LMT",), ("STP", "LMT")])
@pytest.mark.parametrize("policy", ["ignore", "warn", "remove", "restore"])
async def test_rejected_roll_exit(rolling, monkeypatch, reject, delayed, policy):
    runtime, broker, controller, (old, active, _) = rolling
    model = BracketExecutionModel(
        "alpha",
        name="brackets",
        stop=FixedStop(2),
        take_profit=TakeProfitAsStopMultiple(2, 2),
    )
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=old,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[0])
    controller.future_roller.roll()
    controller.missing_brackets = policy
    place = broker.placeOrder

    def reject_order(trade):
        trade.orderStatus.status = ibi.OrderStatus.Cancelled
        trade.log.append(
            ibi.TradeLogEntry(
                time=datetime.now(timezone.utc),
                status="Cancelled",
                errorCode=201,
                message="rejected",
            )
        )

    def install(contract, order):
        trade = place(contract, order)
        if order.orderId <= 6 and order.orderType in reject:
            if delayed:
                trade.orderStatus.status = ibi.OrderStatus.PendingSubmit
            else:
                reject_order(trade)
        return trade

    monkeypatch.setattr(broker, "placeOrder", install)
    await broker.fill(broker.submitted[-1], price=1.25)
    for index, role in enumerate(("STP", "LMT"), 4):
        trade = broker.submitted[index]
        assert trade.order.orderType == role
        if delayed and role in reject:
            assert runtime.book.rolls.for_signal("alpha") is not None
            reject_order(trade)
            broker.orderStatusEvent.emit(trade)
            trade.statusEvent.emit(trade)
            trade.cancelledEvent.emit(trade)
            broker.errorEvent.emit(trade.order.orderId, 201, "rejected", active)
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
                == broker.submitted[5].order.ocaGroup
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
async def test_roll_destination_exit_before_advancement(rolling, monkeypatch, quantity):
    runtime, broker, controller, (old, active, _) = rolling
    model = BracketExecutionModel(
        "alpha",
        name="brackets",
        stop=FixedStop(2),
        take_profit=TakeProfitAsStopMultiple(2, 2),
    )
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=old,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[0])
    controller.future_roller.roll()
    place = broker.placeOrder

    def pending(contract, order):
        trade = place(contract, order)
        trade.orderStatus.status = ibi.OrderStatus.PendingSubmit
        return trade

    monkeypatch.setattr(broker, "placeOrder", pending)
    await broker.fill(broker.submitted[-1], price=1.25)
    stop = broker.submitted[-1]
    assert stop.contract == active and stop.order.orderType == "STP"
    # The working acknowledgement schedules advancement for the next loop turn.
    stop.orderStatus.status = ibi.OrderStatus.Submitted
    broker.orderStatusEvent.emit(stop)
    stop.statusEvent.emit(stop)
    await broker.fill(stop, quantity)
    await settle_events()
    assert broker.quantities[old] == runtime.book.positions.filled_quantity(old) == 0
    assert (
        broker.quantities[active]
        == runtime.book.positions.filled_quantity(active)
        == 2 - quantity
    )
    assert len(broker.submitted) == 5
    if quantity == 2:
        assert runtime.book.positions.blocked_direction("alpha") == 1
        assert runtime.book.rolls.for_signal("alpha") is None
    else:
        assert stop.remaining() == 1
        assert runtime.book.targets.for_signal("alpha").target_quantity == 2
        assert runtime.book.rolls.for_signal("alpha").stage is FutureRollStage.BLOCKED
        assert await controller.sync() is SyncOutcome.FAILED
        assert controller._trading_disabled
        assert broker.openTrades() == [stop]


async def test_controller_roll_opt_out_preserves_holding(rolling):
    runtime, broker, controller, (old, _, _) = rolling
    model = BracketExecutionModel("alpha", stop=FixedStop(2), auto_roll_futures=False)
    controller.set_future_roll_policies(runtime.future_roll_policies)
    runtime.future_roll_policies["alpha"] = True
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=old,
            target_quantity=2,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[0])
    controller.future_roller.roll()
    assert controller.future_roller.executor.holdings() == ()
    assert not runtime.book.rolls.all()
    assert runtime.book.positions.by_contract() == broker.quantities == {old: 2}
    assert len(broker.submitted) == 2


@pytest.mark.parametrize(
    "change", ["none", "suspend", "flat", "failure", "generation", "reset"]
)
async def test_roll_waits_for_confirmed_intent(
    rolling, state_saver, monkeypatch, change
):
    from threading import Event
    from helpers import wait_for_condition
    from haymaker.async_wrappers import QueueProcessingError

    runtime, broker, controller, (old, _, _) = rolling
    model = BracketExecutionModel("alpha", stop=FixedStop(2))
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=old,
            target_quantity=1,
            intent=TargetIntent.OPEN,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[0])
    book = runtime.book
    book._writer.enable_async()
    entered, release = Event(), Event()
    write = state_saver.replace_book
    key = runtime.contract_registry.series_key(old)

    def pause(document, expected):
        if document.get("stage") == "SUBMITTING_ROLL":
            entered.set()
            assert release.wait(5)
            if change == "failure":
                raise RuntimeError("interrupted checkpoint")
        write(document, expected)

    monkeypatch.setattr(state_saver, "replace_book", pause)
    try:
        controller.future_roller.roll()
        assert len(broker.submitted) == 2
        assert await wait_for_condition(entered.is_set)
        pending = book.rolls.for_series(key)
        assert pending.stage is FutureRollStage.SUBMITTING_ROLL
        controller.future_roller.roll()
        controller.future_roller.recover()
        assert len(broker.submitted) == 2
        if change == "suspend":
            controller.suspend_broker_work()
        if change == "flat":
            await broker.fill(broker.submitted[1])
        if change == "generation":
            book.update_roll(
                replace(pending, generation="new", stage=FutureRollStage.PLANNED)
            )
        if change == "reset":
            controller.reset = True
        release.set()
        if change == "failure":
            assert await wait_for_condition(lambda: controller._trading_disabled)
        else:
            assert await wait_for_condition(
                lambda: book._writer.acknowledged >= book.mutation_number
            )
            await settle_events()
        if change == "none":
            controller.future_roller.recover()
            assert (
                book.rolls.for_series(key).roll_order_id
                == broker.submitted[-1].order.orderId
            )
        assert len(
            [t for t in broker.submitted if isinstance(t.contract, ibi.Bag)]
        ) == int(change == "none")
    finally:
        release.set()
        if change == "failure":
            with pytest.raises(QueueProcessingError):
                await book.close()
        else:
            await book.close()
