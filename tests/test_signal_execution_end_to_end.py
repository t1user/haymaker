"""Independent signal-to-broker tests; keep the older integration suite too."""

import asyncio
from datetime import date, datetime, time, timedelta, timezone
from dataclasses import replace

import ib_insync as ibi
import pytest
from copy import deepcopy
from signal_execution_harness import (
    PositionBroker,
    PositionSignalModel,
    observation,
    settle_events,
)

from haymaker.base import Pipe
from haymaker.book import Book
from haymaker.components import (
    BinarySignalProcessor,
    BracketExecutionModel,
    FixedSizeAllocator,
    FixedStop,
    OpposingSignalPolicy,
    TargetIntent,
    PositionTarget,
    PortfolioWrapper,
    SignalType,
    StandardOrderRole,
    TakeProfitAsStopMultiple,
)
from haymaker.controller import Controller
from haymaker.controller.controller import SyncOutcome


@pytest.fixture
def position(atom_runtime_factory):
    """Compose the production signal execution path around an independent broker."""
    broker = PositionBroker()
    runtime = atom_runtime_factory(ib=broker)
    controller = Controller(trader=runtime.trader)
    runtime.bind_controller(controller)
    contract = ibi.Future("ES", conId=101, exchange="CME", localSymbol="ESU6")
    signal = PositionSignalModel("alpha", contract, SignalType.EVENT)
    processor = BinarySignalProcessor(
        opposing=OpposingSignalPolicy.REVERSE, respect_blocked_direction=True
    )
    model = BracketExecutionModel(
        "alpha",
        name="brackets",
        stop=FixedStop(2),
        take_profit=TakeProfitAsStopMultiple(2, 2),
    )
    pipe = Pipe(signal, processor, PortfolioWrapper(FixedSizeAllocator(2)), model)
    return runtime, broker, signal, model, pipe


async def test_entry_partial_fill_protection_and_commission_without_blotter(position):
    """Observe independently accounted fills and full-fill-only protection."""
    runtime, broker, signal, model, pipe = position
    signal.onData(observation(1))
    await settle_events()
    entry = broker.submitted[0]
    first = await broker.fill(entry, 1)
    assert runtime.book.positions._for_signal("alpha").filled_quantity == 1
    assert broker.quantities[entry.contract] == 1
    assert len(broker.submitted) == 1
    await broker.fill(entry, 1)
    assert len(broker.submitted) == 3
    assert runtime.book.positions._for_signal("alpha").filled_quantity == 2
    assert {
        runtime.book.orders.by_id(t.order.orderId).role for t in broker.submitted[1:]
    } == {StandardOrderRole.STOP_LOSS, StandardOrderRole.TAKE_PROFIT}
    await broker.commission(entry, first)
    info = runtime.book.orders.by_id(entry.order.orderId)
    assert info.fills[0].commission_report.commission == 1.25
    assert runtime.book.blotter is None


@pytest.mark.parametrize("liquidation", ["cancelled", "suppressed"])
async def test_failed_reset_preserves_non_flat_broker_and_durable_book(
    position, order_saver, state_saver, monkeypatch, liquidation
):
    """A failed close cannot erase holdings from independent broker or Book state."""
    runtime, broker, signal, model, pipe = position
    signal.onData(observation(1))
    entry = broker.submitted[0]
    await broker.fill(entry)
    before = runtime.book.positions._for_signal("alpha")
    controller = runtime.controller
    controller.reset = True
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    if liquidation == "cancelled":
        place_order = broker.placeOrder

        def cancel_liquidation(contract: ibi.Contract, order: ibi.Order) -> ibi.Trade:
            """Accept the market close, then deliver a broker cancellation."""
            trade = place_order(contract, order)
            asyncio.get_running_loop().call_soon(broker.cancelOrder, order)
            return trade

        monkeypatch.setattr(broker, "placeOrder", cancel_liquidation)
    else:
        monkeypatch.setattr(controller, "verify_market_open", lambda contract: False)

    assert await controller.run() is SyncOutcome.FAILED

    assert controller.reset is True
    assert controller._trading_disabled is True
    assert broker.quantities[entry.contract] == 2
    assert runtime.book.positions._for_signal("alpha") == before
    assert len(broker.submitted) == (4 if liquidation == "cancelled" else 3)
    recovered = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    assert recovered.positions._for_signal("alpha") == before
    assert (
        recovered.positions.filled_quantity(entry.contract)
        == broker.quantities[entry.contract]
    )
    assert recovered.orders.by_id(entry.order.orderId).fills


@pytest.mark.parametrize("exit_index", [1, 2])
async def test_protective_exit_oca_and_direction_block(position, exit_index):
    """Both protective exits cancel their sibling and block same-side reentry."""
    runtime, broker, signal, model, pipe = position
    signal.onData(observation(1))
    await broker.fill(broker.submitted[0])
    await broker.fill(broker.submitted[exit_index])
    assert not broker.openTrades()
    assert not broker.positions()
    assert runtime.book.positions._for_signal("alpha").blocked_direction == 1
    signal.onData(observation(1))
    await settle_events()
    assert len(broker.submitted) == 3
    signal.onData(observation(-1))
    assert runtime.book.positions._for_signal("alpha").blocked_direction == 1
    await broker.fill(broker.submitted[-1], 1)
    assert runtime.book.positions._for_signal("alpha").blocked_direction is None


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("pending_entry", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
async def test_differing_contract_exit_and_reversal(
    position, direction, pending_entry, reverse
):
    """The wrapper forwards B; execution alone closes A before opening B."""
    runtime, broker, signal, model, pipe = position
    signal.onData(observation(direction))
    entry = broker.submitted[0]
    if not pending_entry:
        await broker.fill(entry)
    original = runtime.book.positions._for_signal("alpha")
    incoming = ibi.Future("ES", conId=102, exchange="CME", localSymbol="ESZ6")
    signal.contract = incoming
    # EVENT zero is intentionally ignored; STATE zero explicitly requests flat.
    signal.signal_type = SignalType.STATE
    signal.onData(observation(-direction if reverse else 0, atr=9))
    accepted = runtime.book.positions._for_signal("alpha")
    assert accepted.contract == entry.contract
    assert accepted.target_contract == incoming
    assert accepted.protection_inputs == {"atr": 5}
    if pending_entry:
        assert len(broker.submitted) == 1
        await broker.fill(entry)
    close = next(
        t
        for t in broker.submitted
        if runtime.book.orders.by_id(t.order.orderId).role == StandardOrderRole.CLOSE
    )
    assert runtime.book.orders.by_id(entry.order.orderId).params == {
        "atr": 5,
        "metadata": {"atr": 5},
    }
    assert runtime.book.orders.by_id(close.order.orderId).params == {
        "atr": 5,
        "metadata": {"atr": 9},
    }
    assert close.contract == entry.contract
    assert close.order.ocaGroup == broker.submitted[1].order.ocaGroup
    await broker.fill(close, 1)
    assert not any(t.contract == incoming for t in broker.submitted)
    await broker.fill(close, 1)
    assert broker.quantities[entry.contract] == 0
    if reverse:
        new_entry = broker.submitted[-1]
        assert new_entry.contract == incoming
        state = runtime.book.positions._for_signal("alpha")
        assert state.position_id != original.position_id
        assert state.protection_inputs == {"atr": 9}
        await broker.fill(new_entry)
        assert broker.quantities[incoming] == -direction * 2
        assert (
            runtime.book.positions._for_signal("alpha").filled_quantity
            == -direction * 2
        )
    else:
        assert not broker.positions()
        assert not broker.openTrades()


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize(
    "close_filled, supersede", [(0, False), (1, False), (2, False), (2, True)]
)
async def test_reversal_recovers_new_contract_without_close_filled_callback(
    position,
    atom_runtime_factory,
    order_saver,
    state_saver,
    direction,
    close_filled,
    supersede,
):
    """A detached persisted snapshot resumes the opening without old events."""
    runtime, broker, signal, model, pipe = position
    signal.onData(observation(direction))
    await broker.fill(broker.submitted[0])
    incoming = ibi.Future("ES", conId=102, exchange="CME", localSymbol="ESZ6")
    model.onData(
        PositionTarget(
            contract=incoming,
            target_quantity=-direction * 2,
            signal_key="alpha",
            intent=TargetIntent.REVERSE,
            metadata={"atr": 9, "decision": "C"},
        )
    )
    decision = runtime.book.targets.for_signal("alpha")
    close_id = broker.submitted[-1].order.orderId
    if close_filled:
        await broker.fill(broker.submitted[-1], close_filled, notify_filled=False)
    assert len(broker.submitted) == 4
    # Detached documents and a new IB/Controller/model graph: no old closures.
    order_saver.store[order_saver.collection] = deepcopy(
        order_saver.store[order_saver.collection]
    )
    state_saver.store[state_saver.collection] = deepcopy(
        state_saver.store[state_saver.collection]
    )
    recovered = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    replacement = broker.restarted()
    fresh = atom_runtime_factory(ib=replacement, book_=recovered)
    controller = Controller(trader=fresh.trader)
    fresh.bind_controller(controller)
    for trade in replacement.submitted:
        recovered.rebind_trade(trade)
    resumed = BracketExecutionModel("alpha", name="brackets", stop=FixedStop(2))
    assert recovered.targets.for_signal("alpha") == decision
    assert recovered.orders.by_id(close_id).params == {
        "atr": 5,
        "metadata": {"atr": 9, "decision": "C"},
    }
    if supersede:
        resumed.onData(
            PositionTarget(
                contract=incoming,
                target_quantity=-direction * 2,
                signal_key="alpha",
                intent=TargetIntent.OPEN,
                metadata={"atr": 7, "decision": "D"},
            )
        )
        decision = recovered.targets.for_signal("alpha")
    resumed.recover()
    if close_filled < 2:
        assert len(replacement.submitted) == 4
        await replacement.fill(replacement.submitted[-1])
    assert len(replacement.submitted) == 5
    new_entry = replacement.submitted[-1]
    assert new_entry.contract == incoming
    assert recovered.targets.for_signal("alpha") == decision
    assert recovered.orders.by_id(new_entry.order.orderId).params == {
        "atr": 7 if supersede else 9,
        "metadata": dict(decision.metadata),
    }
    await replacement.fill(new_entry)
    assert recovered.positions._for_signal("alpha").filled_quantity == -direction * 2
    assert replacement.quantities[incoming] == -direction * 2


async def test_decision_round_trip_and_protection(position, order_saver, state_saver):
    runtime, broker, signal, model, pipe = position
    nested = {
        "values": [
            None,
            "None",
            "2026-01-02",
            True,
            3.5,
            b"abc",
            date.today(),
            time(12, 1),
            datetime.now(timezone.utc),
        ],
        "atr": 999,
    }
    frame = observation(1)
    frame["context"] = [nested]
    frame["sl_price"] = -10
    frame["ocaGroup"] = "unused"
    expected = {
        "atr": 5,
        "context": deepcopy(nested),
        "sl_price": -10,
        "ocaGroup": "unused",
    }
    signal.onData(frame)
    nested["values"].clear()
    accepted = runtime.book.targets.for_signal("alpha")
    accepted.metadata["context"]["values"].clear()
    entry = broker.submitted[0]
    await broker.fill(entry)
    restored = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    assert restored.targets.for_signal("alpha").metadata == expected
    assert restored.orders.by_id(entry.order.orderId).params == {
        "atr": 5,
        "metadata": expected,
    }

    def legs(trades):
        stop, profit = [trade.order for trade in trades]
        assert stop.ocaGroup == profit.ocaGroup and stop.ocaGroup not in ("", "unused")
        return (
            stop.orderType,
            stop.auxPrice,
            stop.totalQuantity,
            stop.ocaType,
            profit.ocaType,
        )

    first = legs(broker.submitted[1:])
    await broker.fill(broker.submitted[1])
    assert runtime.book.targets.for_signal("alpha").metadata == {}
    assert (
        "metadata"
        not in runtime.book.orders.by_id(broker.submitted[1].order.orderId).params
    )
    signal.signal_type = SignalType.STATE
    model.onData(
        PositionTarget(
            contract=entry.contract,
            signal_key="alpha",
            intent=TargetIntent.OPEN,
            target_quantity=2,
            metadata={"atr": 5},
        )
    )
    await broker.fill(broker.submitted[-1])
    assert legs(broker.submitted[-2:]) == first


async def test_invalid_or_stale_decision_leaves_accepted_target(position):
    runtime, broker, signal, model, pipe = position
    signal.onData(observation(1))
    await broker.fill(broker.submitted[0])
    accepted = runtime.book.targets.for_signal("alpha")
    close = PositionTarget(
        contract=accepted.contract,
        signal_key="alpha",
        target_quantity=0,
        intent=TargetIntent.CLOSE,
    )
    assert not model.accept(
        replace(close, created_at=accepted.target_created_at - timedelta(seconds=1))
    )
    for bad in [
        {1: 2},
        {"Order": {}},
        {"__date__": "x"},
        {"a\0": 1},
        object(),
        2**64,
        "x" * 2**20,
    ]:
        with pytest.raises(ValueError, match="metadata"):
            model.accept(replace(close, metadata={"nested": [bad]}))
        assert runtime.book.targets.for_signal("alpha") is accepted
        assert len(broker.submitted) == 3
    assert model.accept(close)
    assert runtime.book.orders.by_id(broker.submitted[-1].order.orderId).params == {
        "atr": 5,
        "metadata": {},
    }


async def test_split_open_and_close_protect_before_reversal(position):
    runtime, broker, signal, model, _ = position
    signal.onData(observation(1))
    (entry,) = broker.submitted
    signal.onData(observation(-1))
    opening = await broker.fill(entry, withhold_execution=True)
    assert broker.submitted == [entry]
    await broker.deliver_execution(entry, opening)
    assert [
        runtime.book.orders.by_id(t.order.orderId).role for t in broker.submitted
    ] == ["OPEN", "STOP_LOSS", "TAKE_PROFIT", "CLOSE"]
    close = broker.submitted[-1]
    closing = await broker.fill(close, withhold_execution=True)
    assert len(broker.submitted) == 4
    await broker.deliver_execution(close, closing)
    assert len(broker.submitted) == 5
    assert broker.submitted[-1].order.action == "SELL"
    assert broker.submitted[-1].order.totalQuantity == 2


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("exit_index", [1, 2])
@pytest.mark.parametrize("reverse", [False, True])
async def test_protective_gap(position, direction, exit_index, reverse):
    runtime, broker, signal, model, pipe = position
    signal.signal_type = SignalType.STATE
    signal.onData(observation(direction))
    entry = broker.submitted[0]
    await broker.fill(entry)
    exit_trade = broker.submitted[exit_index]
    fill = await broker.fill(exit_trade, withhold_execution=True)
    signal.onData(observation(-direction if reverse else 0))
    assert len(broker.submitted) == 3
    assert runtime.book.targets.for_signal("alpha").target_quantity == (
        -2 * direction if reverse else 0
    )
    await broker.deliver_execution(exit_trade, fill)
    state = runtime.book.positions._for_signal("alpha")
    assert state.blocked_direction == direction
    assert state.filled_quantity == broker.quantities[entry.contract] == 0
    assert runtime.book.targets.for_signal("alpha").target_quantity == 0
    assert len(broker.submitted) == 3


@pytest.mark.parametrize("history", [False, True])
async def test_partial_protective_gap(position, history, monkeypatch):
    runtime, broker, signal, model, pipe = position
    signal.signal_type = SignalType.STATE
    signal.onData(observation(1))
    entry = broker.submitted[0]
    await broker.fill(entry)
    stop, limit = broker.submitted[1:]
    broker.cancelOrder(limit.order)
    fill = await broker.fill(stop, 1, withhold_execution=True)
    signal.onData(observation(0))
    assert len(broker.submitted) == 3
    if history:
        monkeypatch.setattr(broker, "isConnected", lambda: True)
        async with runtime.controller._sync_lock:
            stop.fills.append(fill)
            runtime.book.apply_fill(stop, fill)
            await settle_events()
            assert len(broker.submitted) == 3
        assert await runtime.controller._sync() is SyncOutcome.OK
    else:
        await broker.deliver_execution(stop, fill)
        broker.execDetailsEvent.emit(stop, fill)
    await settle_events()
    assert len(broker.submitted) == 4
    close = broker.submitted[-1]
    assert close.order.totalQuantity == 1
    assert close.order.ocaGroup == stop.order.ocaGroup
    await broker.fill(close)
    assert broker.quantities[entry.contract] == 0
    assert runtime.book.positions.for_signal("alpha").filled_quantity == 0
