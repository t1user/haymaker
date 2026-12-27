"""Independent signal-to-broker tests; keep the older integration suite too."""

import asyncio
from datetime import date, datetime, time, timedelta, timezone
from dataclasses import replace

import ib_insync as ibi
import pytest
from copy import deepcopy
from helpers import wait_for_condition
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
    BinaryEntryExitSignalProcessor,
    Signal,
    SignalPair,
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
def auto_roll_futures():
    return False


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
    """Observe independently accounted fills and brackets installed after full entry."""
    runtime, broker, signal, model, pipe = position
    signal.onData(observation(1))
    await settle_events()
    entry = broker.submitted[0]
    first = await broker.fill(entry, 1)
    assert runtime.book.positions._for_signal("alpha").filled_quantity == 1
    assert broker.quantities[entry.contract] == 1
    assert len(broker.submitted) == 1
    broker.execute(entry, 1)
    await settle_events()
    info = runtime.book.orders.by_id(entry.order.orderId)
    assert runtime.book.positions._for_signal("alpha").filled_quantity == 2
    assert info.remaining_quantity == info.signed_working_quantity == 0
    assert not entry.isDone()
    assert runtime.book.orders.outstanding_adjustments(signal_key="alpha") == (info,)
    assert broker.submitted == [entry]
    broker.report_status(entry)
    broker.orderStatusEvent.emit(entry)
    await settle_events()
    assert len(broker.submitted) == 3
    assert runtime.book.positions._for_signal("alpha").filled_quantity == 2
    assert {
        runtime.book.orders.by_id(t.order.orderId).role for t in broker.submitted[1:]
    } == {StandardOrderRole.STOP_LOSS, StandardOrderRole.TAKE_PROFIT}
    await broker.commission(first)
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
        auto_roll_futures=False,
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
        restore=True,
    )
    assert recovered.positions._for_signal("alpha") == before
    assert (
        recovered.positions.filled_quantity(entry.contract)
        == broker.quantities[entry.contract]
    )
    assert recovered.orders.by_id(entry.order.orderId).fills


@pytest.mark.parametrize("bracket_index", [1, 2])
async def test_bracket_fill_oca_and_direction_block(position, bracket_index):
    """Both brackets cancel their sibling and block same-side reentry."""
    runtime, broker, signal, model, pipe = position
    signal.onData(observation(1))
    await broker.fill(broker.submitted[0])
    bracket_trade = broker.submitted[bracket_index]
    await broker.fill_with_delayed_status(bracket_trade, 1)
    assert runtime.book.positions.filled_quantity(bracket_trade.contract) == 1
    assert runtime.book.positions._for_signal("alpha").blocked_direction is None
    await broker.fill_with_delayed_status(bracket_trade, 1)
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
        "target_created_at": original.target_created_at,
        "target_quantity": original.target_quantity,
        "atr": 5,
        "metadata": {"atr": 5},
    }
    assert runtime.book.orders.by_id(close.order.orderId).params == {
        "target_created_at": accepted.target_created_at,
        "target_quantity": accepted.target_quantity,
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
async def test_reversal_recovers_new_contract_before_deferred_continuation(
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
    assert await wait_for_condition(
        lambda: broker.submitted[-1].orderStatus.status == "Submitted"
    )
    if close_filled:
        await broker.fill(broker.submitted[-1], close_filled, settle=False)
    runtime.controller.suspend_broker_work()
    assert len(broker.submitted) == 4
    # Detached documents and a new IB/Controller/model graph: no old closures.
    order_saver.store[order_saver.collection] = deepcopy(
        order_saver.store[order_saver.collection]
    )
    state_saver.store[state_saver.collection] = deepcopy(
        state_saver.store[state_saver.collection]
    )
    recovered = Book(
        auto_roll_futures=False,
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
        restore=True,
    )
    replacement = broker.restarted()
    fresh = atom_runtime_factory(ib=replacement, book_=recovered)
    controller = Controller(trader=fresh.trader)
    fresh.bind_controller(controller)
    for trade in replacement.trades():
        recovered.rebind_trade(trade)
    resumed = BracketExecutionModel("alpha", name="brackets", stop=FixedStop(2))
    assert recovered.targets.for_signal("alpha") == decision
    assert recovered.orders.by_id(close_id).params == {
        "target_created_at": decision.target_created_at,
        "target_quantity": decision.target_quantity,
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
        "target_created_at": decision.target_created_at,
        "target_quantity": decision.target_quantity,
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
        auto_roll_futures=False,
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
        restore=True,
    )
    assert restored.targets.for_signal("alpha").metadata == expected
    assert restored.orders.by_id(entry.order.orderId).params == {
        "target_created_at": accepted.target_created_at,
        "target_quantity": accepted.target_quantity,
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
        "target_created_at": close.created_at,
        "target_quantity": close.target_quantity,
        "atr": 5,
        "metadata": {},
    }


async def test_split_open_and_close_protect_before_reversal(position):
    runtime, broker, signal, model, _ = position
    signal.onData(observation(1))
    (entry,) = broker.submitted
    signal.onData(observation(-1))
    await broker.fill_with_delayed_status(entry, 1)
    assert broker.submitted == [entry]
    assert runtime.book.positions.filled_quantity(entry.contract) == 1
    await broker.fill_with_delayed_status(entry, 1)
    assert [
        runtime.book.orders.by_id(t.order.orderId).role for t in broker.submitted
    ] == ["OPEN", "STOP_LOSS", "TAKE_PROFIT", "CLOSE"]
    close = broker.submitted[-1]
    await broker.fill_with_delayed_status(close, 1)
    assert len(broker.submitted) == 4
    assert runtime.book.positions.filled_quantity(close.contract) == 1
    await broker.fill_with_delayed_status(close, 1)
    assert len(broker.submitted) == 5
    assert broker.submitted[-1].order.action == "SELL"
    assert broker.submitted[-1].order.totalQuantity == 2


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("filled", [0, 1, 2])
async def test_pending_reversal_flat(position, direction, filled):
    runtime, broker, signal, model, pipe = position
    signal.signal_type = SignalType.STATE
    signal.onData(observation(direction))
    await broker.fill(broker.submitted[0])
    signal.onData(observation(-direction, atr=11))
    close = broker.submitted[-1]
    async with runtime.controller._sync_lock:
        if filled:
            await broker.fill(close, filled)
        signal.onData(observation(-direction, atr=21))
        assert runtime.book.targets.for_signal("alpha").metadata["atr"] == 11
        signal.onData(observation(0))
        assert runtime.book.targets.for_signal("alpha").target_quantity == 0
    if filled < 2:
        await broker.fill(close)
    else:
        runtime.controller._resume_adjustment(close.order.orderId)
        await settle_events()
    assert len(broker.submitted) == 4
    assert broker.quantities[close.contract] == 0


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("case", ["repeat", "restore", "reverse_back", "close", "pair"])
async def test_pending_decisions(position, direction, partial, case):
    runtime, broker, signal, model, pipe = position
    signal.signal_type = SignalType.STATE
    processor = pipe[1]
    if case == "close":
        processor.opposing = OpposingSignalPolicy.CLOSE
    requests = []
    processor.dataEvent += requests.append
    signal.onData(observation(direction))
    entry = broker.submitted[0]
    if partial:
        await broker.fill(entry, 1)
    signal.onData(observation(direction, atr=21))
    assert len(requests) == 1
    if case == "restore":
        signal.onData(observation(0))
        signal.onData(observation(direction))
        await broker.fill(entry)
        assert len(broker.submitted) == 3
        assert broker.quantities[entry.contract] == direction * 2
        return
    await broker.fill(entry)
    if case == "pair":
        processor = BinaryEntryExitSignalProcessor()
        processor.connect(pipe[2])
        processor.dataEvent += requests.append

        def send(entry_value, exit_value):
            processor.onData(
                Signal(
                    signal_key="alpha",
                    contract=entry.contract,
                    signal_type=SignalType.EVENT,
                    value=SignalPair(entry=entry_value, exit=exit_value),
                    metadata={"atr": 11},
                )
            )

        send(0, -direction)
    else:
        signal.onData(observation(0 if case == "repeat" else -direction))
    close = broker.submitted[-1]
    if partial:
        await broker.fill(close, 1)
    if case == "repeat":
        signal.onData(observation(0))
        assert len(requests) == 2
    elif case == "reverse_back":
        signal.onData(observation(direction))
        assert requests[-1].intent is TargetIntent.REVERSE
    elif case == "pair":
        send(-direction, 0)
        send(0, direction)
        assert requests[-1].intent is TargetIntent.CLOSE
    else:
        signal.onData(observation(-direction))
        signal.onData(observation(0))
        assert len(requests) == 4
    assert runtime.book.protection.for_signal("alpha").protection_inputs == {"atr": 5}
    await broker.fill(close)
    if case == "reverse_back":
        await broker.fill(broker.submitted[-1])
        assert broker.quantities[entry.contract] == direction * 2
    else:
        assert len(broker.submitted) == 4
        assert broker.quantities[entry.contract] == 0


def test_suppressed_entry_can_retry(position, monkeypatch):
    runtime, broker, signal, model, pipe = position
    monkeypatch.setattr(
        runtime.controller, "verify_market_open", lambda contract: False
    )
    signal.onData(observation(1))
    assert not broker.submitted
    assert runtime.book.positions.for_signal("alpha").position_id is None
    monkeypatch.setattr(runtime.controller, "verify_market_open", lambda contract: True)
    signal.onData(observation(1, atr=12))
    assert len(broker.submitted) == 1
    assert runtime.book.protection.for_signal("alpha").protection_inputs == {"atr": 12}


@pytest.mark.parametrize("new_expiry", [False, True])
async def test_cancelled_open_gets_fresh_inputs(position, new_expiry):
    runtime, broker, signal, model, pipe = position
    signal.onData(observation(1))
    first = broker.submitted[0]
    old = runtime.book.positions.for_signal("alpha").position_id
    if new_expiry:
        signal.contract = ibi.Future(
            "ES", conId=102, exchange="CME", localSymbol="ESZ6"
        )
    signal.onData(observation(-1, atr=12))
    broker.cancelOrder(first.order)
    assert await wait_for_condition(lambda: len(broker.submitted) == 2)
    assert first.isDone()
    second = broker.submitted[1]
    held = runtime.book.positions.for_signal("alpha")
    assert held.position_id and held.position_id != old
    assert held.contract == signal.contract
    assert runtime.book.protection.for_signal("alpha").protection_inputs == {"atr": 12}
    assert runtime.book.orders.by_id(second.order.orderId).params["atr"] == 12
    model._complete_entry(first.order.orderId, old)
    await broker.fill(second, price=100)
    assert len(broker.submitted) == 4
    assert broker.submitted[2].order.auxPrice == 124


async def test_cancelled_open_to_flat_releases_identity(position):
    runtime, broker, signal, model, pipe = position
    signal.signal_type = SignalType.STATE
    signal.onData(observation(1))
    signal.onData(observation(0))
    broker.cancelOrder(broker.submitted[0].order)
    assert await wait_for_condition(broker.submitted[0].isDone)
    held = runtime.book.positions.for_signal("alpha")
    assert held.position_id is held.contract is None
    assert not runtime.book.protection.for_signal("alpha").protection_inputs
    assert len(broker.submitted) == 1


@pytest.mark.parametrize("cancel", [None, 1, 2, "both"])
async def test_close_copies_surviving_oca(position, cancel):
    runtime, broker, signal, model, pipe = position
    signal.signal_type = SignalType.STATE
    default = model.oca_type
    kind = model.oca_type = 1 if default != 1 else 3
    signal.onData(observation(1))
    await broker.fill(broker.submitted[0])
    model.oca_type = default
    group = broker.submitted[1].order.ocaGroup
    assert group
    for i, trade in enumerate(broker.submitted[1:], 1):
        assert trade.order.ocaGroup == group
        assert trade.order.ocaType == kind
        if cancel in (i, "both"):
            broker.confirm_cancel(trade)
    signal.onData(observation(0))
    close = broker.submitted[-1]
    assert len(broker.submitted) == 4
    assert close.order.ocaType == (0 if cancel == "both" else kind)
    assert close.order.ocaGroup == ("" if cancel == "both" else group)
    assert (close.order.action, close.order.totalQuantity) == ("SELL", 2)
    assert not broker.cancellations
    await broker.fill(close)
    assert not broker.cancellations
    assert not broker.openTrades()
    assert broker.quantities[close.contract] == 0
    assert runtime.book.positions.filled_quantity(close.contract) == 0


@pytest.mark.parametrize(
    "field,value",
    [("ocaGroup", ""), ("ocaType", 0), ("action", "BUY"), ("totalQuantity", 1)],
)
async def test_incompatible_bracket_blocks_regular_close(position, field, value):
    runtime, broker, signal, model, pipe = position
    signal.onData(observation(1))
    await broker.fill(broker.submitted[0])
    stop = broker.submitted[1]
    setattr(stop.order, field, value)
    with pytest.raises(RuntimeError, match="Incompatible"):
        model.accept(
            PositionTarget(
                signal_key="alpha",
                contract=stop.contract,
                target_quantity=0,
                intent=TargetIntent.CLOSE,
            )
        )
    assert len(broker.submitted) == 3


@pytest.mark.parametrize("reject", [True, False])
async def test_unfilled_entry_does_not_retry_the_same_decision(
    position, reject, caplog
):
    runtime, broker, signal, model, _ = position
    broker.delay_submissions = True
    accepted = []
    model.dataEvent += lambda target, name: accepted.append(target)
    signal.onData(observation(1))
    (first,) = broker.submitted
    if reject:
        broker.reject(first, 111)
    else:
        broker.acknowledge(first)
        broker.confirm_cancel(first)
    await settle_events()
    model.recover()
    model.onData(accepted[0])
    assert len(accepted) == 1
    assert broker.submitted == [first]
    assert runtime.book.orders.rejection_count("brackets") == int(reject)
    assert ("Unexpected cancellation of OPEN" in caplog.text) == (not reject)
    assert runtime.book.targets.for_signal("alpha") is None
    assert runtime.book.positions.for_signal("alpha").position_id is None
    signal.onData(observation(-1))
    assert len(broker.submitted) == 2 and broker.submitted[-1].order.action == "SELL"


async def test_day_preset_does_not_release_entry_before_real_submission(position):
    runtime, broker, signal, _, _ = position
    broker.delay_submissions = True
    signal.onData(observation(1))
    (first,) = broker.submitted
    broker.wrapper.error(first.order.orderId, 10349, "Preset applied DAY", "")
    await settle_events()
    assert first.isDone()
    assert runtime.book.orders.by_id(first.order.orderId).unsettled
    assert broker.submitted == [first]
    broker.acknowledge(first, status="PreSubmitted")
    await broker.fill(first)
    assert runtime.book.positions.filled_quantity(first.contract) == 2
    assert [t.order.orderType for t in broker.submitted] == ["MKT", "STP", "LMT"]


@pytest.mark.parametrize("restart", [False, True])
async def test_old_queued_bar_cannot_start_a_position(position, monkeypatch, restart):
    from haymaker.components.aggregators import BarAggregator, NoFilter

    runtime, broker, signal, model, _ = position
    controller = runtime.controller
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    assert await controller.run()
    lost = asyncio.Event()
    controller.set_sync_abort_event(lost)
    aggregator = BarAggregator(NoFilter())
    aggregator.connect(signal)
    monkeypatch.setattr(
        signal, "df", lambda bars: observation(int(bars.iloc[-1].close))
    )
    now = datetime.now(timezone.utc)
    bars = ibi.BarDataList(
        [
            ibi.BarData(date=now - timedelta(seconds=5), close=1),
            ibi.BarData(date=now, close=1),
        ]
    )
    try:
        # Capture the event before either the queue or its worker gets to run.
        pending = aggregator.onData(bars)
        controller.suspend_broker_work()
        lost.set()
        if restart:
            runtime.workload_generation += 1
            lost.clear()
            # The process timer survives while startup refreshes Contract details.
            reads = broker.position_requests
            controller._sync_timer.emit(1)
            await settle_events()
            assert broker.position_requests == reads
            assert not controller.broker_ready
            assert await controller.run()
        await pending
        await asyncio.wait_for(aggregator._queue._queue.join(), 1)
        assert not broker.submitted
        assert runtime.book.positions.for_signal("alpha") is None
        assert runtime.book.targets.for_signal("alpha") is None
        if not restart:
            lost.clear()
            assert await controller.run()
        await aggregator.onData(
            ibi.BarDataList(
                [*bars, ibi.BarData(date=now + timedelta(seconds=5), close=1)]
            )
        )
        await asyncio.wait_for(aggregator._queue._queue.join(), 1)
        assert len(broker.submitted) == 1
    finally:
        await aggregator._queue.close()


async def test_cancelled_opposite_entry_cannot_reopen_blocked_direction(
    position, order_saver, state_saver
):
    runtime, broker, signal, model, _ = position
    signal.onData(observation(1))
    await broker.fill(broker.submitted[0])
    await broker.fill(broker.submitted[1])
    signal.onData(observation(-1))
    short = broker.submitted[-1]
    await settle_events()
    signal.onData(observation(1))
    broker.confirm_cancel(short)
    await settle_events()
    assert runtime.book.positions.blocked_direction("alpha") == 1
    assert not broker.openTrades()
    state_saver.round_trip_bson()
    restored = Book(
        auto_roll_futures=False,
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
        restore=True,
    )
    assert restored.targets.for_signal("alpha").respect_blocked_direction
    model.recover()
    assert not broker.openTrades()
    signal.onData(observation(-1))
    assert broker.openTrades()[0].order.action == "SELL"
