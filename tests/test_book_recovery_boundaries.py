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
from test_book import fill, order_info, trade, shared_bag

from haymaker.async_wrappers import QueueDrainTimeoutError, QueueProcessingError
from haymaker.book import Book, OrderInfo, persistence
from haymaker.book.manual import ManualClose
from haymaker.controller import Controller
from haymaker.controller.sync_routines import OrderSync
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
    with pytest.raises(ValueError, match="original setting"):
        Book(
            order_saver=order_saver,
            state_saver=state_saver,
            auto_roll_futures=False,
            save_async=False,
            restore=True,
        )
    assert state_saver.read({"state_key": "pending_write_targets"})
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
    book.rebind_trade(trade())
    assert not book.positions.filled_quantity(original.contract)
    assert book.orders.by_id(original.order.orderId).execution_gap()

    book = restore(order_saver, state_saver)
    info = book.orders.by_id(original.order.orderId)
    with monkeypatch.context() as patch:
        patch.setattr(
            state_saver, "save", Mock(side_effect=RuntimeError("position write"))
        )
        with pytest.raises(RuntimeError, match="position write"):
            book.recover_terminal_executions(info)

    for _ in range(2):
        book = restore(order_saver, state_saver)
        records = book.orders.by_id(original.order.orderId).fills
        assert [record.execution.execId for record in records] == ["first", "second"]
        assert all(record.commission_report.commission == 1 for record in records)
        assert book.positions.filled_quantity(original.contract) == 2


def test_terminal_recovery_accounts_execution_before_correction(
    caplog, book, order_saver, state_saver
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

    with caplog.at_level("INFO"):
        book.recover_terminal_executions(book.orders.by_id(original.order.orderId))
    assert "at or before correction" in caplog.text
    assert book.positions.filled_quantity(original.contract) == 1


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
    assert [call.args[0]["state_type"] for call in writes.call_args_list] == ["book"]


@pytest.mark.parametrize(
    "stop",
    ["before", "prepare", "order", "signal_execution", "clear"],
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
        "clear",
    ]
    assert events == steps[: steps.index(stop) + 1]
    assert not book.order_write_confirmed(1)
    if stop == "before":
        assert list(state_saver.store["state"]) == ["book:current"]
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
    (slot,) = state_saver.read({"state_key": "pending_write_targets"})
    if damage == "revision":
        order_saver.read({})[0]["revision"] = "foreign"
    elif damage == "payload":
        slot["targets"][-1]["document"]["filled_quantity"] = 42
    else:
        slot["targets"][-1][damage] = "unrelated"
    with pytest.raises((ValueError, RuntimeError)):
        restore(order_saver, state_saver)
    assert state_saver.read({"state_key": "pending_write_targets"}) == [slot]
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
    assert list(state_saver.store["state"]) == ["book:current"]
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
        rows = state_saver.read({"state_type": "portfolio"})
        assert len(rows) == 3
        assert all(not row["state"] for row in rows)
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
            state_saver.read({"state_key": "signal_execution:alpha"})[0]["positions"][
                0
            ]["filled_quantity"]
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
    assert await wait_for_condition(lambda: book.order_write_confirmed(1))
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


@pytest.mark.parametrize("late", ["commission", "quantity"])
async def test_termination_waits_for_current_revision(
    order_saver, state_saver, monkeypatch, late
):
    """Stop the owner write and both markers on the worker side of confirmation."""
    book = Book(order_saver=order_saver, state_saver=state_saver)
    current = trade()
    info = book.save_order(order_info(current))
    assert await wait_for_condition(lambda: book.order_write_confirmed(1))
    entered = [Event() for _ in range(3)]
    release = [Event() for _ in range(3)]
    write_order = order_saver.replace_book
    write_state = state_saver.replace_book
    markers = []

    def pause(index):
        entered[index].set()
        assert release[index].wait(5)

    def state(document, expected):
        if document.get("state_type") == "signal_execution" and not entered[0].is_set():
            pause(0)
        write_state(document, expected)

    def order(document, expected):
        if document["terminated"]:
            markers.append(expected)
            pause(len(markers))
        write_order(document, expected)

    monkeypatch.setattr(order_saver, "replace_book", order)
    monkeypatch.setattr(state_saver, "replace_book", state)
    current.orderStatus.status = "Cancelled"
    current.orderStatus.filled = 1
    item = fill(current)
    try:
        book.apply_fill(current, item)
        assert await wait_for_condition(entered[0].is_set)
        assert not markers and not book.order_write_confirmed(1)
        assert book.orders.by_perm_id(101) is info
        assert info.pending_partial_entry
        book.finalize_partial_entry(info, Mock())
        release[0].set()
        assert await wait_for_condition(entered[1].is_set)
        assert restore(order_saver, state_saver).orders.by_id(1) is not None
        assert book.orders.by_id(1) is info
        if late == "commission":
            report = ibi.CommissionReport(execId=item.execution.execId, commission=3)
            assert book.update_commission(current, item, report)
            assert not book.update_commission(current, item, report)
        else:
            current.orderStatus.filled = 2
            book.rebind_trade(current)
        release[1].set()
        if late == "quantity":
            assert await wait_for_condition(lambda: book.order_write_confirmed(1))
            assert book.orders.by_id(1) is info
            assert not order_saver.read({"orderId": 1})[0]["terminated"]
            assert info.execution_gap()
            book.apply_fill(current, fill(current, exec_id="extra"))
        assert await wait_for_condition(entered[2].is_set)
        assert book.orders.by_id(1) is info
        assert book.orders.by_perm_id(101) is info
        assert not book.order_write_confirmed(1)
        assert not order_saver.read({"orderId": 1})[0]["terminated"]
    finally:
        for event in release:
            event.set()
        await book.close()
    assert len(set(markers)) == 2
    assert info.terminated
    assert not book.orders.query() and not book.orders._bound
    assert book.orders.by_perm_id(101) is None
    assert not book._writer.required and ("orders", 1) not in book._writer._revisions
    fresh = restore(order_saver, state_saver)
    assert not fresh.orders.query()
    assert fresh.positions.filled_quantity(current.contract) == (
        2 if late == "quantity" else 1
    )
    (archived,) = order_saver.read({"terminated": True})
    if late == "commission":
        assert OrderInfo.decode(archived).fills[0].commission_report == report


async def test_failed_termination_keeps_order_and_disables_trading(
    atom_runtime_factory, order_saver, state_saver, monkeypatch
):
    book = Book(order_saver=order_saver, state_saver=state_saver)
    runtime = atom_runtime_factory(book_=book)
    controller = runtime.bind_controller(Controller(trader=runtime.trader))
    write = order_saver.replace_book

    def fail_marker(document, expected):
        if document["terminated"]:
            raise RuntimeError("marker failed")
        write(document, expected)

    monkeypatch.setattr(order_saver, "replace_book", fail_marker)
    current = trade()
    current.orderStatus.status = "ApiCancelled"
    info = book.save_order(order_info(current))
    with pytest.raises(QueueProcessingError):
        await book.close()
    assert controller._trading_disabled
    assert book.orders.by_id(1) is info and not info.terminated
    fresh = restore(order_saver, state_saver)
    assert fresh.outstanding_orders()["session"][0] == 1
    monkeypatch.setattr(order_saver, "replace_book", write)
    OrderSync(ibi.IB(), fresh).run()
    assert not fresh.orders.query()
    assert not restore(order_saver, state_saver).orders.query()


def test_empty_store_can_start_without_schema_marker(order_saver, state_saver):
    assert not restore(order_saver, state_saver).orders.query()


@pytest.mark.parametrize("damage", ["missing", "old", "incomplete"])
def test_archive_requires_current_schema_marker(book, order_saver, state_saver, damage):
    current = trade()
    current.orderStatus.status = "Cancelled"
    book.save_order(order_info(current))
    assert order_saver.read({"terminated": True})
    metadata = state_saver.store["state"]["book:current"]
    if damage == "missing":
        state_saver.store["state"].clear()
    elif damage == "old":
        metadata["schema_version"] = 2
    else:
        metadata["schema_version"] = None
    with pytest.raises(ValueError, match="schema"):
        restore(order_saver, state_saver)


def test_injected_book_cannot_change_target_identity(book, order_saver, state_saver):
    book.publish_identity(account="test")
    injected = Book(
        order_saver=order_saver,
        state_saver=state_saver,
        auto_roll_futures=False,
        save_async=False,
    )
    with pytest.raises(ValueError, match="original setting"):
        injected.prepare_live_writes()


@pytest.mark.parametrize("fields", [{}, {"terminated": 0}, {"terminated": "false"}])
def test_writer_requires_boolean_termination_flag(order_saver, state_saver, fields):
    writer = persistence.PersistenceWriter(order_saver, state_saver)
    with pytest.raises(ValueError, match="Invalid Book termination flag"):
        writer.save(order_saver, {"orderId": 1, **fields})
    assert not order_saver.has_orders()


@pytest.mark.parametrize("cut", ["prepare", "order", "roll"])
@pytest.mark.parametrize("registration", [True, False])
def test_shared_spread_replays_one_order_and_one_movement(
    book, order_saver, state_saver, monkeypatch, shared_bag, cut, registration
):
    """Interrupt each replacement of the actual BAG and its group checkpoint."""
    state, info = shared_bag
    if not registration:
        book.save_order(info)

    def intercept(saver):
        write = saver.replace_book

        def persist(document, expected):
            write(document, expected)
            step = document.get(
                "state_type", "order" if "orderId" in document else "prepare"
            )
            if step == cut:
                raise RuntimeError("interrupted group write")

        return persist

    with monkeypatch.context() as patch:
        for saver in (order_saver, state_saver):
            patch.setattr(saver, "replace_book", intercept(saver))
        with pytest.raises(RuntimeError, match="interrupted group write"):
            if registration:
                book.save_order(info)
            else:
                book.apply_fill(info.trade, fill(info.trade))
    assert state_saver.read({"state_key": "pending_write_targets"})
    for _ in range(2):
        fresh = restore(order_saver, state_saver)
        saved = fresh.rolls.for_series(state.series_key)
        (spread,) = fresh.orders.query()
        assert spread.orderId == saved.roll_order_id == info.orderId
        assert spread.params["roll_signals"] == info.params["roll_signals"]
        assert len(spread.fills) == int(not registration)
        assert fresh.positions.by_contract() == {
            (state.old_contract if registration else state.new_contract): 1
        }
        assert not state_saver.read({"state_key": "pending_write_targets"})
