"""Check filtered recovery, session work and release of resident orders."""

import asyncio
import gc
from copy import copy, deepcopy
import weakref
from threading import Event
from time import perf_counter_ns
from unittest.mock import AsyncMock, Mock

import ib_insync as ibi
import pytest

from helpers import wait_for_condition
from runtime_helpers import signal_execution_state
from signal_execution_harness import PositionBroker, observation, settle_events
from test_book import trade, fill, order_info
from test_signal_execution_end_to_end import position
from test_controller import controller_runtime
from test_flex_recovery import missing

from haymaker.blotter import Blotter
from haymaker.book import Book, OrderInfo
from haymaker.components import (
    BracketExecutionModel,
    FixedStop,
    TakeProfitAsStopMultiple,
)
from haymaker.controller import Controller
from haymaker.controller.controller import SyncOutcome
from haymaker.details_processor import Details
from haymaker.enums import ExecutionMode


class IndexedOrders:
    """Require a single filtered read of the unfinished orders."""

    def __init__(self, current):
        self.current = current
        self.queries = []
        self.examined = 0

    def read(self, query):
        self.queries.append(query)
        if query != {"terminated": False}:
            raise AssertionError(f"Unexpected order query {query!r}")
        assert len(self.queries) == 1
        for row in self.current:
            self.examined += 1
            yield row

    def has_orders(self):
        raise AssertionError("Unexpected order existence read")


@pytest.mark.parametrize("session_size", [0, 2000])
async def test_fixed_restore_and_clean_sync(
    book,
    order_saver,
    state_saver,
    atom_runtime_factory,
    monkeypatch,
    session_size,
):
    broker = PositionBroker()
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    book.publish_identity(mode=ExecutionMode.SIGNAL, account="test")
    for key in range(1, 5):
        stop = trade(order_id=key, con_id=key, quantity=1, side="SELL")
        signal = f"signal-{key}"
        book._update_signal_state(
            signal_execution_state(
                signal_key=signal,
                execution_model_name="brackets",
                contract=stop.contract,
                filled_quantity=1,
                target_quantity=1,
                position_id=signal,
            )
        )
        book.save_order(
            order_info(stop, role="STOP_LOSS", signal_key=signal, position_id=signal)
        )
        broker.register_order(stop)
        broker.quantities[stop.contract] = 1
    indexed = IndexedOrders(order_saver.read({"terminated": False}))
    decode = Mock(wraps=OrderInfo.decode)
    monkeypatch.setattr(OrderInfo, "decode", decode)
    state_read = Mock(wraps=state_saver.read)
    monkeypatch.setattr(state_saver, "read", state_read)
    blotter = Mock()
    blotter.read.side_effect = AssertionError("blotter read")
    restored = Book(
        order_saver=indexed,
        state_saver=state_saver,
        restore=True,
        save_async=False,
        blotter=blotter,
    )
    assert state_read.call_count == 3
    state_read.side_effect = AssertionError("sync read")
    runtime = atom_runtime_factory(ib=broker, book_=restored)
    controller = runtime.bind_controller(Controller(trader=runtime.trader))
    controller.flex_client = Mock(fetch=AsyncMock())
    historical = trade(order_id=90000)
    visited = 0

    def session():
        nonlocal visited
        for i in range(session_size):
            visited += 1
            yield fill(historical, exec_id=f"past-{i}")

    monkeypatch.setattr(broker, "fills", session)
    for _ in range(3):
        controller.suspend_broker_work()
        assert await controller.sync() is SyncOutcome.OK
    assert broker.position_requests == 3 and broker.history_requests == 0
    assert visited == 3 * session_size
    assert indexed.queries == [{"terminated": False}]
    assert indexed.examined == decode.call_count == 4
    assert restored.mutation_number == 0
    assert restored.orders.by_id(historical.order.orderId) is None
    assert len(restored.orders.query()) == 4
    assert all(not r.fills for r in restored.orders.query())
    assert len(restored._writer._revisions) == 9
    controller.flex_client.fetch.assert_not_awaited()
    assert not blotter.mock_calls


@pytest.mark.parametrize("auto_roll_futures", [False])
async def test_many_cycles_release_every_order(
    position, monkeypatch, auto_roll_futures
):
    runtime, broker, signal, model, pipe = position
    runtime.contract_registry.details[signal.contract] = ibi.ContractDetails(
        contract=signal.contract, minTick=0.25, timeZoneId="UTC"
    )
    monkeypatch.setattr(Details, "is_open", lambda self: True)
    book = runtime.book
    book.prepare_live_writes()
    controller = runtime.controller
    saver = Mock()
    saver.read.side_effect = AssertionError("unexpected reporting read")
    blotter = book.blotter = Blotter(saver=saver)
    retired = []
    try:
        for cycle in range(20):
            signal.onData(observation(1 if cycle % 2 == 0 else -1))
            entry = broker.submitted[-1]
            broker.acknowledge(entry)
            first = await broker.fill(entry)
            stop, profit = broker.submitted[-2:]
            retired.extend(
                weakref.ref(book.orders.by_id(t.order.orderId))
                for t in (entry, stop, profit)
            )
            await broker.commission(first)
            last = await broker.fill(stop)
            await broker.commission(last)
            assert await wait_for_condition(lambda: not book.orders.query(), timeout=3)
            assert not book.orders._bound and not book.orders._by_perm_id
            assert (
                not book._writer.required
                and not book._writer._queue._queue_runner.qsize()
            )
            assert book._writer.sequence == book._writer.acknowledged
            assert not controller._commission_waits and not controller._missing_fees
            assert not blotter.blotter and not book.rolls.all(active_only=True)
            assert not book.positions.by_contract()
            for current in (entry, stop, profit):
                assert not any(
                    len(event)
                    for event in (
                        current.fillEvent,
                        current.filledEvent,
                        current.cancelledEvent,
                        current.statusEvent,
                    )
                )
        await settle_events()
        gc.collect()
        assert not any(ref() is not None for ref in retired)
        assert len(broker.submitted) == 60 and len(broker.fills()) == 40
        assert await wait_for_condition(lambda: saver.save.call_count == 40)
        saver.read.assert_not_called()
    finally:
        await book.close()
        await blotter._queue.close()


async def test_submit_with_blocked_writer(
    atom_runtime_factory, order_saver, state_saver, monkeypatch
):
    entered, release = Event(), Event()
    original = order_saver.save

    def blocked(row):
        entered.set()
        assert release.wait(5)
        original(row)

    monkeypatch.setattr(order_saver, "save", blocked)
    broker = PositionBroker()
    book = Book(order_saver=order_saver, state_saver=state_saver)
    runtime = atom_runtime_factory(ib=broker, book_=book)
    controller = runtime.bind_controller(Controller(trader=runtime.trader))
    controller.flex_client = Mock(fetch=AsyncMock())
    book.blotter = Mock()
    contract = ibi.Future("ES", conId=101, exchange="CME")
    observed = []
    send = runtime.trader.trade

    def timed(*args):
        observed.append(perf_counter_ns())
        return send(*args)

    monkeypatch.setattr(runtime.trader, "trade", timed)

    def submit(signal):
        return controller.trade(
            contract,
            ibi.MarketOrder("BUY", 1),
            role="OPEN",
            signal_key=signal,
            position_id=signal,
            execution_model_name="model",
        )

    try:
        submit("first")
        assert await wait_for_condition(entered.is_set)
        start = perf_counter_ns()
        current = submit("second")
        done = perf_counter_ns()
        print(
            f"blocked writer: trader {(observed[-1]-start)/1000:.1f} us, return {(done-start)/1000:.1f} us"
        )
        assert not release.is_set() and not book.order_write_confirmed(2)
        assert book.orders.by_id(2).trade is current and len(current.filledEvent)
        controller.flex_client.fetch.assert_not_awaited()
        assert not book.blotter.mock_calls
    finally:
        release.set()
        await book.close()
    assert book.order_write_confirmed(2)


@pytest.mark.parametrize("auto_roll_futures", [False])
async def test_cancelled_sync_then_cold_restart(
    auto_roll_futures,
    position,
    monkeypatch,
    order_saver,
    state_saver,
    atom_runtime_factory,
):
    runtime, broker, signal, model, pipe = position
    controller = runtime.controller
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    signal.onData(observation(1))
    entry = broker.submitted[0]
    waiting = asyncio.Event()

    async def stalled():
        waiting.set()
        await asyncio.Future()

    monkeypatch.setattr(broker, "reqPositionsAsync", stalled)
    task = asyncio.create_task(controller.sync())
    await waiting.wait()
    item = await broker.fill(entry)
    await broker.commission(item)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not controller.broker_ready
    assert not broker.openTrades()
    assert not runtime.book.orders.by_id(1)
    fresh = broker.restarted()
    monkeypatch.setattr(fresh, "isConnected", lambda: True)
    restored = Book(
        auto_roll_futures=auto_roll_futures,
        order_saver=order_saver,
        state_saver=state_saver,
        restore=True,
        save_async=False,
    )
    new = atom_runtime_factory(ib=fresh, book_=restored)
    restarted = new.bind_controller(Controller(trader=new.trader))
    new.contract_registry.details.data[entry.contract] = Mock(
        minTick=0.25, is_open=Mock(return_value=True)
    )
    BracketExecutionModel(
        "alpha",
        name="brackets",
        stop=FixedStop(2),
        take_profit=TakeProfitAsStopMultiple(2, 2),
    )
    for _ in range(2):
        assert await restarted.sync() is SyncOutcome.OK
        assert restored.positions.filled_quantity(entry.contract) == 2
        assert len(restored.orders.active()) == len(fresh.openTrades()) == 2
        assert not restored.orders.by_id(1)
        assert not fresh.history_requests


async def test_flex_restart_before_final_ack(
    missing, monkeypatch, order_saver, state_saver, atom_runtime_factory
):
    """A resolution survives a crash between its state write and retirement."""
    controller, info = missing
    book = controller.book
    book.prepare_live_writes()
    entered, release = Event(), Event()
    detached_orders = copy(order_saver)
    detached_state = copy(state_saver)
    original = order_saver.replace_book

    def pause_marker(row, expected):
        if row["terminated"]:
            entered.set()
            assert release.wait(5)
        original(row, expected)

    monkeypatch.setattr(order_saver, "replace_book", pause_marker)
    try:
        assert await controller.sync() is SyncOutcome.OK
        assert await wait_for_condition(entered.is_set)
        assert book.orders.by_id(81482) is info
        assert not book.order_write_confirmed(81482)
        controller.flex_client.fetch.assert_awaited_once()
        controller.ib.reqExecutionsAsync.assert_awaited_once()
        detached_orders.store = detached_state.store = deepcopy(order_saver.store)
        before = Book(
            order_saver=detached_orders,
            state_saver=detached_state,
            save_async=False,
            restore=True,
        )
        recovered = before.orders.by_id(81482)
        assert recovered.terminal and not recovered.active
        assert recovered.execution_resolution["observation"]["surviving_exit_ids"] == [
            81114
        ]
        assert before.positions.filled_quantity(info.trade.contract) == -5
    finally:
        release.set()
        await book.close()
    assert info.terminated
    broker = PositionBroker()
    broker.register_order(before.orders.by_id(81114).trade)
    broker.quantities = {info.trade.contract: -5}
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    fresh = atom_runtime_factory(ib=broker, book_=before)
    restart = fresh.bind_controller(Controller(trader=fresh.trader))
    restart.flex_client = Mock(fetch=AsyncMock())
    assert await restart.sync() is SyncOutcome.OK
    assert not before.orders.by_id(81482)
    assert before.positions.filled_quantity(info.trade.contract) == -5
    assert broker.history_requests == 0
    restart.flex_client.fetch.assert_not_awaited()
