"""Crash boundaries across order evidence, signal state and aggregate contract positions."""

import asyncio
from datetime import datetime, timezone
from threading import Event
from unittest.mock import Mock

import ib_insync as ibi
import mongomock
import pytest
from helpers import wait_for_condition
from runtime_helpers import replace_signal_state, signal_execution_state
from test_book import fill, order_info, trade

from haymaker.async_wrappers import QueueDrainTimeoutError, QueueProcessingError
from haymaker.book import Book, persistence
from haymaker.book.manual import ManualClose
from haymaker.controller import Controller
from haymaker.saver import MongoSaver


def restore(order_saver, state_saver):
    """Construct a fresh Book using only the committed fake documents."""
    return Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )


def test_interrupted_signal_projection_recovers_once(
    book, order_saver, state_saver, monkeypatch
):
    """Receipt of evidence must not imply that its position update committed."""
    opening = trade()
    book._update_signal_state(
        signal_execution_state(signal_key="alpha", execution_model_name="brackets")
    )
    book.save_order(order_info(opening))
    execution = fill(opening)
    save = state_saver.save

    def fail_position(document):
        """Lose the position write after committing the execution evidence."""
        if document.get("state_type") == "signal_execution":
            raise RuntimeError("interrupted position write")
        save(document)

    monkeypatch.setattr(state_saver, "save", fail_position)
    with pytest.raises(RuntimeError, match="interrupted position"):
        book.apply_fill(opening, execution)
    monkeypatch.setattr(state_saver, "save", save)
    for _ in range(2):
        recovered = restore(order_saver, state_saver)
        assert recovered.positions._for_signal("alpha").filled_quantity == 1
        assert recovered.positions.filled_quantity(opening.contract) == 1
        assert not recovered.apply_fill(opening, execution)


def test_manual_close_target_recovers_with_interrupted_position_write(
    book, order_saver, state_saver, monkeypatch
):
    """The same durable fill both flattens exposure and suppresses the old target."""
    closing = trade(order_id=-1, side="SELL")
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=closing.contract,
            filled_quantity=2,
            target_quantity=2,
            position_id="position-1",
            protection_inputs={"atr": 5},
        )
    )
    manual = order_info(closing, role="MANUAL")
    close = ManualClose(1, -1, "alpha", "position-1", 2, "test", ())
    save = state_saver.save
    monkeypatch.setattr(state_saver, "save", Mock(side_effect=RuntimeError("crash")))
    execution = fill(closing, quantity=2)
    execution.execution.acctNumber = "test"
    with pytest.raises(RuntimeError, match="crash"):
        book.admit_manual_close(manual, close, execution)
    monkeypatch.setattr(state_saver, "save", save)
    for _ in range(2):
        recovered = restore(order_saver, state_saver)
        state = recovered.positions._for_signal("alpha")
        assert state.filled_quantity == state.target_quantity == 0
        assert state.position_id is None
        assert not state.protection_inputs
        assert not recovered.apply_fill(closing, execution)


@pytest.mark.parametrize("reset", [False, True])
def test_checkpoint_preserves_explicit_correction_and_reset(
    book, order_saver, state_saver, reset
):
    """Historical fills cannot undo a corrected or explicitly cleared position."""
    opening = trade()
    book.save_order(order_info(opening))
    book.apply_fill(opening, fill(opening))
    if reset:
        book.clear_state()
    else:
        book._update_signal_state(
            replace_signal_state(book.positions._for_signal("alpha"), filled_quantity=0)
        )
    recovered = restore(order_saver, state_saver)
    assert recovered.positions.filled_quantity(opening.contract) == 0
    assert not recovered.apply_fill(opening, fill(opening))


def test_rebound_order_is_counted_once_after_restart(book, order_saver, state_saver):
    """Repeated sparse rebinds retain one order and one execution."""
    opening = trade(order_id=7, perm_id=900)
    book.save_order(order_info(opening, signal_key=None))
    execution = fill(opening)
    book.apply_fill(opening, execution)
    for order_id in (0, 7):
        rebound = trade(order_id=order_id, perm_id=900)
        book.rebind_trade(rebound)
        book = restore(order_saver, state_saver)
        assert book.positions.filled_quantity(opening.contract) == 1
        assert len(book.orders.query()) == 1
        assert book.orders.by_perm_id(900).orderId == 7
        assert not book.apply_fill(rebound, execution)


def test_trade_log_survives_legacy_restore_rebind_and_overlap(
    book, order_saver, state_saver
):
    original = trade()
    time = datetime.now(timezone.utc)
    pending = ibi.TradeLogEntry(time, "PendingSubmit", "None")
    repeated = ibi.TradeLogEntry(time, "Submitted", "Modify")
    original.log.extend((pending, repeated, repeated))
    book.save_order(order_info(original))
    del order_saver.read({})[0]["trade_log"]

    book = restore(order_saver, state_saver)
    rebound = trade()
    rebound.log.append(repeated)
    book.rebind_trade(rebound)
    rebound.log.append(repeated)
    book.rebind_trade(rebound)
    book = restore(order_saver, state_saver)
    book.rebind_trade(trade())  # A fresh connection has no log.
    book = restore(order_saver, state_saver)
    info = book.orders.by_id(1)
    assert info.trade_log == (pending, repeated, repeated, repeated)
    assert info.trade.log == []
    assert rebound.log == [repeated, repeated]


def test_terminal_rebind_preserves_all_raw_fills_before_projection_failure(
    book, order_saver, state_saver, monkeypatch
):
    original = trade()
    original.orderStatus.status = "Filled"
    original.orderStatus.filled = 2
    original.fills.extend(
        fill(original, exec_id=exec_id) for exec_id in ("first", "second")
    )
    book.save_order(order_info(original))

    book = restore(order_saver, state_saver)
    with monkeypatch.context() as patch:
        patch.setattr(
            state_saver, "save", Mock(side_effect=RuntimeError("position write"))
        )
        with pytest.raises(RuntimeError, match="position write"):
            book.rebind_trade(trade())

    for _ in range(2):
        book = restore(order_saver, state_saver)
        records = book.orders.by_id(original.order.orderId).fills
        assert [record.execution.execId for record in records] == ["first", "second"]
        assert all(record.commission_report.commission == 1 for record in records)
        assert book.positions.filled_quantity(original.contract) == 2


def test_terminal_recovery_rejects_execution_before_correction(
    book, order_saver, state_saver
):
    original = trade()
    original.orderStatus.status = "Cancelled"
    original.orderStatus.filled = 1
    original.fills.append(fill(original))
    book.save_order(order_info(original))
    book._update_signal_state(
        signal_execution_state(
            signal_key="alpha",
            execution_model_name="brackets",
            contract=original.contract,
        )
    )
    book.correct_signal_position("alpha", 0, datetime.now(timezone.utc))
    book = restore(order_saver, state_saver)

    with pytest.raises(
        ValueError, match="predates a reset, correction or position change"
    ):
        book.recover_terminal_executions(book.orders.by_id(original.order.orderId))
    assert book.positions.filled_quantity(original.contract) == 0
    assert not book.orders.by_id(original.order.orderId).fills


def test_live_replay_and_new_fill_after_reset_keep_checkpoint(
    book, order_saver, state_saver
):
    """A cleared source cannot be resurrected by old callbacks, even after new work."""
    opening = trade()
    book.save_order(order_info(opening))
    old = fill(opening)
    book.apply_fill(opening, old)
    book.clear_state()
    assert not book.apply_fill(opening, old)
    assert book.positions._for_signal("alpha") is None
    new = fill(opening, exec_id="post-reset")
    assert book.apply_fill(opening, new)
    assert not book.apply_fill(opening, old)
    recovered = restore(order_saver, state_saver)
    assert recovered.positions._for_signal("alpha").filled_quantity == 1
    assert recovered.positions.filled_quantity(opening.contract) == 1


async def test_failed_evidence_write_stops_dependent_projections(
    order_saver, state_saver, monkeypatch
):
    """A critical queue must not skip evidence and commit a dependent contract_position."""
    save = order_saver.save

    def fail_evidence(document):
        """Allow submission evidence but reject the fill-bearing update."""
        if document["fills"]:
            raise RuntimeError("evidence unavailable")
        save(document)

    monkeypatch.setattr(order_saver, "save", fail_evidence)
    writes = Mock(wraps=state_saver.save)
    monkeypatch.setattr(state_saver, "save", writes)
    book = Book(order_saver=order_saver, state_saver=state_saver, save_async=True)
    opening = trade()
    book.save_order(order_info(opening))
    book.apply_fill(opening, fill(opening))
    with pytest.raises(QueueProcessingError):
        await book.close()
    writes.assert_not_called()


@pytest.mark.parametrize(
    "stop",
    ["before", "prepare", "order", "signal_execution", "contract_position", "clear"],
)
def test_fill_commit_boundaries(book, order_saver, state_saver, monkeypatch, stop):
    opening = trade()
    book.save_order(order_info(opening))
    record = fill(opening)
    events = []

    def boundary(step):
        events.append(step)
        if stop == step:
            raise RuntimeError("interrupted")

    def instrument(saver):
        replace = saver.replace_book

        def write(document, expected):
            if document.get("state_key") == "pending_write_targets":
                boundary("before")
            replace(document, expected)
            boundary(
                document.get(
                    "state_type", "order" if "orderId" in document else "prepare"
                )
            )

        return write

    clear = state_saver.clear_book_marker

    def remove(key, revision):
        clear(key, revision)
        boundary("clear")

    with monkeypatch.context() as patch:
        for saver in (order_saver, state_saver):
            patch.setattr(saver, "replace_book", instrument(saver))
        patch.setattr(state_saver, "clear_book_marker", remove)
        with pytest.raises(RuntimeError, match="interrupted"):
            book.apply_fill(opening, record)
    steps = [
        "before",
        "prepare",
        "order",
        "signal_execution",
        "contract_position",
        "clear",
    ]
    assert events == steps[: steps.index(stop) + 1]
    assert not book.order_write_confirmed(1)
    if stop == "before":
        assert state_saver.read({}) == []
        assert not order_saver.read({})[0]["fills"]
        recovered = restore(order_saver, state_saver)
        assert recovered.apply_fill(opening, record)
    elif stop != "clear":
        (slot,) = state_saver.read({"state_key": "pending_write_targets"})
        with monkeypatch.context() as patch:
            patch.setattr(
                state_saver, "save", Mock(side_effect=RuntimeError("second crash"))
            )
            with pytest.raises(RuntimeError, match="second crash"):
                restore(order_saver, state_saver)
        restore(order_saver, state_saver)
        for target in slot["targets"]:
            saver = order_saver if target["collection"] == "orders" else state_saver
            assert target["document"] in saver.read({})
    assert not state_saver.read({"state_key": "pending_write_targets"})
    for _ in range(2):
        recovered = restore(order_saver, state_saver)
        assert recovered.positions.filled_quantity(opening.contract) == 1
        assert recovered.order_write_confirmed(1)
        assert not recovered.apply_fill(opening, record)


@pytest.mark.parametrize("damage", ["key", "collection", "payload", "revision"])
def test_invalid_replay_preserves_pending_evidence(
    book, order_saver, state_saver, monkeypatch, damage
):
    opening = trade()
    book.save_order(order_info(opening))
    with monkeypatch.context() as patch:
        patch.setattr(order_saver, "save", Mock(side_effect=RuntimeError("crash")))
        with pytest.raises(RuntimeError, match="crash"):
            book.apply_fill(opening, fill(opening))
    (slot,) = state_saver.read({})
    if damage == "revision":
        order_saver.read({})[0]["revision"] = "foreign"
    elif damage == "payload":
        slot["targets"][-1]["document"]["filled_quantity"] = 42
    else:
        slot["targets"][-1][damage] = "unrelated"
    with pytest.raises((ValueError, RuntimeError)):
        restore(order_saver, state_saver)
    assert state_saver.read({}) == [slot]
    assert not order_saver.read({})[0]["fills"]


def test_oversized_fill_never_prepares_or_splits(
    book, order_saver, state_saver, monkeypatch
):
    opening = trade()
    book.save_order(order_info(opening))
    monkeypatch.setattr(persistence, "_MAX_BYTES", 1)
    with pytest.raises(ValueError, match="BSON limit"):
        book.apply_fill(opening, fill(opening))
    assert not order_saver.read({})[0]["fills"]
    assert not state_saver.read({})
    assert not book.order_write_confirmed(1)
    with pytest.raises(QueueProcessingError):
        book.check_writable()


@pytest.mark.parametrize("interrupt", [True, False])
def test_large_reset_marker_blocks_incomplete_startup(
    book, order_saver, state_saver, monkeypatch, interrupt
):
    for key in ("first", "second", "third"):
        book.portfolios.save(key, {"weight": 4})
    monkeypatch.setattr(persistence, "_MAX_BYTES", 400)
    save = state_saver.save

    def write(document):
        assert state_saver.read({"state_key": "reset_in_progress"})
        if interrupt and document["portfolio_key"] == "second":
            raise RuntimeError("lost reset")
        save(document)

    monkeypatch.setattr(state_saver, "save", write)
    if interrupt:
        with pytest.raises(RuntimeError, match="lost reset"):
            book.clear_state()
        with pytest.raises(RuntimeError, match="flatness"):
            restore(order_saver, state_saver)
        with pytest.raises(RuntimeError, match="flatness"):
            Book(
                order_saver=order_saver, state_saver=state_saver, save_async=False
            ).prepare_live_writes()
    else:
        book.clear_state()
        assert len(state_saver.read({})) == 3
        assert all(not row["state"] for row in state_saver.read({}))
        restore(order_saver, state_saver)


async def test_two_fills_have_distinct_snapshots_and_ordered_confirmations(
    atom_runtime_factory, order_saver, state_saver, monkeypatch
):
    book = Book(order_saver=order_saver, state_saver=state_saver)
    runtime = atom_runtime_factory(book_=book)
    runtime.bind_controller(Controller(trader=runtime.trader))
    opening = trade()
    save = order_saver.save
    started, release = [Event(), Event()], [Event(), Event()]

    def stall(document):
        if document["fills"]:
            index = len(document["fills"]) - 1
            started[index].set()
            assert release[index].wait(5)
        save(document)

    monkeypatch.setattr(order_saver, "save", stall)
    try:
        book.save_order(order_info(opening))
        runtime.ib.execDetailsEvent.emit(opening, fill(opening))
        assert book.positions.filled_quantity(opening.contract) == 1
        assert await wait_for_condition(started[0].is_set)
        opening.orderStatus.filled = 2
        runtime.ib.execDetailsEvent.emit(opening, fill(opening, exec_id="second"))
        assert book.positions.filled_quantity(opening.contract) == 2
        assert not book.order_write_confirmed(1)
        release[0].set()
        assert await wait_for_condition(started[1].is_set)
        assert book._writer.acknowledged == 2
        assert not book.order_write_confirmed(1)
        assert len(order_saver.read({})[0]["fills"]) == 1
        assert (
            state_saver.read({"state_key": "signal_execution:alpha"})[0][
                "filled_quantity"
            ]
            == 1
        )
        closing = asyncio.create_task(book.close())
        await asyncio.sleep(0)
        closing.cancel()
        await asyncio.sleep(0)
        assert not closing.done()
        release[1].set()
        with pytest.raises(asyncio.CancelledError):
            await closing
    finally:
        for event in release:
            event.set()
        await book.close()
    assert book.order_write_confirmed(1)
    assert book._writer.acknowledged == 3
    assert (
        restore(order_saver, state_saver).positions.filled_quantity(opening.contract)
        == 2
    )


async def test_failure_disables_controller_before_shutdown(
    atom_runtime_factory, order_saver, state_saver, monkeypatch
):
    book = Book(order_saver=order_saver, state_saver=state_saver)
    runtime = atom_runtime_factory(book_=book)
    controller = runtime.bind_controller(Controller(trader=runtime.trader))
    opening = trade()
    book.save_order(order_info(opening))
    monkeypatch.setattr(state_saver, "save", Mock(side_effect=RuntimeError("failed")))
    book.apply_fill(opening, fill(opening))
    book.apply_fill(opening, fill(opening, exec_id="second"))
    await asyncio.wait_for(controller.wait_for_trading_disabled(), 2)
    assert book.orders.by_id(1) is not None
    assert not book.order_write_confirmed(1)
    assert len(order_saver.read({})[0]["fills"]) == 1
    assert state_saver.read({"state_key": "pending_write_targets"})
    with pytest.raises(QueueProcessingError):
        await book.close()


async def test_drain_timeout_never_confirms_started_write(
    order_saver, state_saver, monkeypatch
):
    book = Book(order_saver=order_saver, state_saver=state_saver)
    started, release, finished = Event(), Event(), Event()

    def stall(document):
        started.set()
        release.wait(5)
        finished.set()

    monkeypatch.setattr(order_saver, "save", stall)
    book.save_order(order_info(trade()))
    try:
        assert await wait_for_condition(started.is_set)
        with pytest.raises(QueueDrainTimeoutError):
            await book._writer._queue._queue_runner.close(timeout=0.01)
    finally:
        release.set()
        assert await wait_for_condition(finished.is_set)
    assert not book.order_write_confirmed(1)
    with pytest.raises(QueueProcessingError):
        book.check_writable()


def test_mongo_replays_bson_slot_after_targets_before_clear(monkeypatch):
    client = mongomock.MongoClient()
    orders = MongoSaver("orders", "orderId", client, tz_aware=True)
    state = MongoSaver("state", "state_key", client, tz_aware=True)
    book = restore(orders, state)
    opening = trade()
    book.save_order(order_info(opening))
    with monkeypatch.context() as patch:
        patch.setattr(
            state, "clear_book_marker", Mock(side_effect=RuntimeError("crash"))
        )
        with pytest.raises(RuntimeError, match="crash"):
            book.apply_fill(opening, fill(opening))
    recovered = restore(orders, state)
    assert recovered.positions.filled_quantity(opening.contract) == 1
    assert not state.read({"state_key": "pending_write_targets"})
    assert orders.read({})[0]["submitted_at"].utcoffset().total_seconds() == 0
