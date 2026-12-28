"""One-shot account actions against an independent broker ledger and disposable Book."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import ib_insync as ibi
import mongomock
import pytest
from runtime_helpers import signal_execution_state
from signal_execution_harness import PositionBroker

from haymaker.book import OrderInfo
from haymaker.book.live import LiveBookStorage
from haymaker.book.persistence import utc_now
from haymaker.config import LiveCommand, load_live_config
from haymaker.controller.reset import Reset, execute_reset, verify_flat
from haymaker.databases import MongoService
from haymaker.saver import MongoSaver

ES = ibi.Future(conId=1, symbol="ES", exchange="CME", localSymbol="ESM6")
NQ = ibi.Future(conId=2, symbol="NQ", exchange="CME", localSymbol="NQM6")


class ResetBroker(PositionBroker):
    """Simulate a single connected broker session without a socket."""

    connected = True

    def isConnected(self):
        return self.connected

    def disconnect(self):
        self.connected = False

    def fill_closes(self):
        """Fill each close after submission, with execution preceding status."""

        def deliver(trade):
            self.execute(trade)
            self.report_status(trade)

        self.newOrderEvent += lambda t: asyncio.get_running_loop().call_soon(deliver, t)


@pytest.fixture
def broker():
    return ResetBroker()


@pytest.fixture
def storage(tmp_path):
    config = load_live_config(
        LiveCommand(
            Path("strategy.py"),
            None,
            (
                ("storage.base_directory", str(tmp_path)),
                ("blotter.enabled", False),
            ),
        ),
        environ={},
    )
    mongo = MongoService()
    mongo._mongo_client = mongomock.MongoClient(tz_aware=True)
    return LiveBookStorage(config, mongo)


@pytest.fixture
def db(storage):
    return storage.mongo.mongo_client()[storage.database]


async def positions(storage, *quantities):
    book = storage.open()
    book.publish_identity(account="test")
    for key, quantity in zip(("alpha", "beta"), quantities):
        book._update_signal_state(
            signal_execution_state(
                signal_key=key,
                execution_model_name="brackets",
                contract=ES,
                filled_quantity=quantity,
                position_id=key + "-position",
                target_contract=ES,
                target_quantity=quantity,
                protection_inputs={"atr": 5},
                blocked_direction=-1,
            )
        )
    book.portfolios.save("model", {"target": 9})
    await book.close()


async def test_cancels_first_and_submits_all_closes_before_any_fill(broker):
    existing = broker.placeOrder(ES, ibi.LimitOrder("SELL", 1, 200))
    broker.acknowledge(existing)
    broker.delay_cancellations = True
    broker.quantities = {ES: 2, NQ: -3}
    reset = asyncio.create_task(Reset(broker, 1).run())
    async with asyncio.timeout(1):
        while len(broker.submitted) < 3:
            await asyncio.sleep(0)
    assert broker.global_cancels == 1
    assert broker.cancellations == [existing]
    assert not reset.done()
    _, sell, buy = broker.submitted
    assert [
        (t.contract, t.order.action, t.order.totalQuantity) for t in (sell, buy)
    ] == [(ES, "SELL", 2), (NQ, "BUY", 3)]
    for trade in (sell, buy):
        order = trade.order
        assert order.orderType == "MKT" and order.tif == "DAY" and order.outsideRth
        assert order.account == "test" and order.orderRef
        await broker.fill(trade)
    assert not reset.done()
    broker.confirm_cancel(existing)
    await reset
    assert not broker.openTrades() and not broker.positions()


async def test_fill_during_global_cancel_closes_only_the_verified_residual(broker):
    existing = broker.placeOrder(ES, ibi.LimitOrder("SELL", 1, 200))
    broker.acknowledge(existing)
    broker.delay_cancellations = True
    broker.quantities[ES] = 2

    def deliver(trade):
        if not existing.isDone():
            broker.execute(existing)
            broker.report_status(existing)
        broker.execute(trade)
        broker.report_status(trade)

    broker.newOrderEvent += lambda t: asyncio.get_running_loop().call_soon(deliver, t)
    await Reset(broker, 1).run()
    assert [(t.order.action, t.order.totalQuantity) for t in broker.submitted[1:]] == [
        ("SELL", 2),
        ("BUY", 1),
    ]
    assert not broker.positions() and not broker.openTrades()


async def test_multi_account_session_never_sends_global_cancel(broker, storage):
    broker.managedAccounts = lambda: ["test", "another"]
    with pytest.raises(RuntimeError, match="one connected account"):
        await execute_reset(broker, storage, 1)
    assert (
        not broker.global_cancels
        and not broker.submitted
        and not storage.guard.exists()
    )


@pytest.mark.parametrize(
    "failure", ["request", "orders", "unconfirmed", "partial", "reject"]
)
async def test_unverified_reset_preserves_book_and_blocks_restart(
    broker, storage, db, failure
):
    await positions(storage, 2)
    broker.quantities[ES] = 2
    if failure == "request":
        broker.reqPositionsAsync = AsyncMock(
            side_effect=[broker.positions(), TimeoutError()]
        )
    if failure == "orders":
        broker.reqAllOpenOrdersAsync = AsyncMock(side_effect=TimeoutError())
    if failure == "unconfirmed":
        trade = broker.placeOrder(ES, ibi.LimitOrder("BUY", 1, 90))
        broker.acknowledge(trade)
        broker.delay_cancellations = True
        broker.reqAllOpenOrdersAsync = AsyncMock(return_value=[])

    def settle(trade):
        if failure == "reject":
            broker.reject(trade)
        elif failure == "partial":
            broker.execute(trade, 1)
            broker.report_status(trade)
            broker.confirm_cancel(trade)
        else:
            broker.execute(trade)
            broker.report_status(trade)

    broker.newOrderEvent += lambda t: asyncio.get_running_loop().call_soon(settle, t)
    with pytest.raises((RuntimeError, TimeoutError)):
        await execute_reset(broker, storage, 0.1)
    assert len(broker.submitted) == 1 + (failure == "unconfirmed")
    assert db.state.find_one({"signal_key": "alpha"})["target_quantity"] == 2
    with pytest.raises(RuntimeError, match="--zero"):
        storage.open()


async def test_initial_request_failure_can_use_session_but_requires_fresh_confirmation(
    broker,
):
    broker.quantities[NQ] = -2
    broker.fill_closes()
    broker.reqPositionsAsync = AsyncMock(side_effect=[TimeoutError(), []])
    await Reset(broker, 1).run()
    (trade,) = broker.submitted
    assert trade.order.action == "BUY" and trade.order.totalQuantity == 2
    assert not broker.positions() and broker.reqPositionsAsync.await_count == 2


async def test_submission_failure_does_not_prevent_other_liquidations(
    broker, monkeypatch
):
    broker.quantities = {ES: 2, NQ: -1}
    broker.fill_closes()
    submit = broker.placeOrder

    def place(contract, order):
        if contract == ES:
            raise ConnectionError("send failed")
        return submit(contract, order)

    monkeypatch.setattr(broker, "placeOrder", place)
    with pytest.raises(RuntimeError, match="submit"):
        await Reset(broker, 1).run()
    assert broker.positions() == [ibi.Position("test", ES, 2, 100)]
    assert len(broker.submitted) == 1 and broker.submitted[0].contract == NQ


async def test_no_database_access_before_urgent_closes_and_no_restore_on_failure(
    broker, storage, monkeypatch
):
    broker.quantities[ES] = 2
    broker.fill_closes()
    accesses = []

    def offline():
        accesses.append((len(broker.submitted), broker.positions()))
        raise ConnectionError("synthetic outage")

    monkeypatch.setattr(storage.mongo, "mongo_client", offline)
    await execute_reset(broker, storage, 1)
    assert accesses and all(state == (1, []) for state in accesses)
    with pytest.raises(RuntimeError, match="--zero"):
        storage.open()


async def test_accounting_disagreement_never_changes_broker_size_and_requires_zero(
    broker, storage, db
):
    await positions(storage, 1)
    broker.quantities[ES] = 3
    broker.fill_closes()
    await execute_reset(broker, storage, 1)
    assert len(broker.submitted) == 1 and broker.submitted[0].order.totalQuantity == 3
    assert not broker.positions() and not broker.openTrades()
    assert db.state.find_one({"state_key": "reset_in_progress"})
    with pytest.raises(RuntimeError, match="--zero"):
        storage.open()
    # A second host without the local file must also refuse the old Book.
    storage.guard.unlink()
    with pytest.raises(RuntimeError, match="--zero"):
        storage.open()
    await execute_reset(broker, storage, 1)
    assert storage.guard.exists()
    await verify_flat(broker, 1)
    storage.archive()
    fresh = storage.open()
    assert not fresh.positions.by_signal() and not fresh.orders.query()
    await fresh.close()


async def test_single_owner_close_recovers_cancellation_and_allows_restart(
    broker, storage, db
):
    await positions(storage, 2)
    broker.quantities[ES] = 2
    stop = broker.placeOrder(ES, ibi.StopOrder("SELL", 2, 80))
    broker.acknowledge(stop)
    book = storage.open()
    book.save_order(
        OrderInfo(
            trade=stop,
            submitted_at=utc_now(),
            role="STOP_LOSS",
            execution_model_name="brackets",
            signal_key="alpha",
            position_id="alpha-position",
        )
    )
    await book.close()
    broker.fill_closes()
    await execute_reset(broker, storage, 1)
    assert stop.isDone()
    assert not broker.positions() and not broker.openTrades()
    assert db.orders.find_one({"role": "STOP_LOSS"})["terminated"]
    restarted = storage.open()
    assert not restarted.positions.by_contract()
    assert restarted.targets.for_signal("alpha").target_quantity == 0
    assert not restarted.portfolios.load("model")
    info = restarted.orders.match_trade(broker.submitted[-1])
    assert (info.signal_key, info.position_id) == ("alpha", "alpha-position")
    assert info.role == "LIQUIDATION" and info.generated_reference and info.orderRef
    assert info.execution_totals() == (2, 100)
    await restarted.close()


@pytest.mark.parametrize("other", [-1, -2, 2])
async def test_signal_allocations_use_one_price_and_only_trade_the_net(
    broker, storage, db, other
):
    await positions(storage, 2, other)
    broker.quantities[ES] = 2 + other
    broker.tickers = lambda: [ibi.Ticker(contract=ES, last=89, close=89)]

    def fill(trade):
        quantity = trade.order.totalQuantity
        broker.execute(trade, quantity / 2, price=99)
        broker.execute(trade, quantity / 2, price=103)
        broker.report_status(trade)

    broker.newOrderEvent += lambda t: asyncio.get_running_loop().call_soon(fill, t)
    await execute_reset(broker, storage, 1)
    assert not broker.positions()
    restarted = storage.open()
    assert not restarted.positions.by_contract()
    rows = [
        db.state.find_one({"signal_key": key})["reset_close"]
        for key in ("alpha", "beta")
    ]
    assert [row["quantity"] for row in rows] == [-2, -other]
    if other == -2:
        assert not broker.submitted and not restarted.orders.query()
        assert {row["price"] for row in rows} == {89}
        assert {row["price_source"] for row in rows} == {"market"}
    else:
        (trade,) = broker.submitted
        assert trade.order.action == "SELL" and trade.order.totalQuantity == 2 + other
        info = restarted.orders.match_trade(trade)
        assert info.execution_totals() == (2 + other, 101)
        assert {row["price"] for row in rows} == {101}
        assert {row["price_source"] for row in rows} == {"execution"}
        assert [p["signal_key"] for p in info.params["reset_allocations"]] == [
            "alpha",
            "beta",
        ]
    await restarted.close()


def test_zero_archives_only_the_selected_mongo_collections(storage):
    config = load_live_config(
        LiveCommand(
            Path("strategy.py"),
            None,
            (
                ("storage.base_directory", storage.config.storage.base_directory),
                ("book.state_collection_name", "owners"),
                ("book.order_collection_name", "history"),
                (
                    "blotter.saver",
                    {"type": "mongo", "options": {"collection": "reports"}},
                ),
            ),
        ),
        environ={},
    )
    storage = LiveBookStorage(config, storage.mongo)
    db = storage.mongo.mongo_client()[storage.database]
    for name in ("owners", "history", "reports", "unrelated", "state"):
        # Would break unique index creation or restoration if opened before rotation.
        db[name].insert_many([{"data": name}, {"data": name}])
    storage.archive()
    archived = [key for key in db.list_collection_names() if "_zeroed_" in key]
    assert {key.split("_zeroed_")[0] for key in archived} == {
        "owners",
        "history",
        "reports",
    }
    assert len({key.split("_zeroed_")[1] for key in archived}) == 1
    assert all(db[key].count_documents({}) == 2 for key in archived)
    assert db.unrelated.count_documents({}) == db.state.count_documents({}) == 2
    assert not storage.guard.exists()


def test_interrupted_archive_blocks_restart_and_never_overwrites_prior_data(
    storage, db, monkeypatch
):
    db.state.insert_one({"before": 1})
    db.orders.insert_one({"before": 2})
    with monkeypatch.context() as patch:
        patch.setattr(
            db.orders, "rename", Mock(side_effect=RuntimeError("interrupted"))
        )
        with pytest.raises(RuntimeError, match="interrupted"):
            storage.archive()
    with pytest.raises(RuntimeError, match="--zero"):
        storage.open()
    storage.archive()
    db.state.insert_one({"before": 3})
    storage.archive()
    assert sorted(db[k].find_one()["before"] for k in db.list_collection_names()) == [
        1,
        2,
        3,
    ]


@pytest.fixture
def command(monkeypatch, tmp_path, storage, broker):
    """Run the actual parser and action workflow with no real socket or file logging."""
    from haymaker import cli

    # The CLI owns only the queues created during this invocation.
    monkeypatch.setattr(cli.QueueRunner, "_instances", [])
    monkeypatch.setattr(cli, "setup_logging", Mock())
    monkeypatch.setattr(cli, "shutdown_logging_queue", Mock())
    monkeypatch.setattr(cli, "MongoService", lambda options: storage.mongo)
    broker.connectAsync = AsyncMock(return_value=broker)
    monkeypatch.setattr(cli, "ibi", SimpleNamespace(IB=lambda: broker))
    module = tmp_path / "strategy.py"
    module.write_text("raise AssertionError('unexpected strategy import')\n")
    args = ["-s", "storage.base_directory", str(tmp_path)]
    # The CLI owns its event loop. Leave the loop used by eventkit's
    # synchronous test fixtures in place after Runner closes its own.
    previous = asyncio.get_event_loop_policy().get_event_loop()
    try:
        yield cli, module, args
    finally:
        asyncio.set_event_loop(previous)


def test_reset_cli_exits_even_when_user_module_is_broken(command, broker, storage):
    cli, module, args = command
    cli.setup_logging.side_effect = PermissionError("test log directory unavailable")
    broker.quantities[ES] = -1
    broker.fill_closes()
    cli.main([str(module), "--reset", *args])
    broker.connectAsync.assert_awaited_once()
    assert (
        not broker.isConnected() and not broker.positions() and not broker.openTrades()
    )
    assert broker.global_cancels == 1 and len(broker.submitted) == 1
    assert storage.guard.exists()


@pytest.mark.parametrize(
    "blocked",
    [
        "position",
        "order",
        "missing_positions",
        "missing_orders",
        "multiple",
        "disconnected",
    ],
)
def test_failed_zero_never_opens_storage_or_imports_strategy(
    command, broker, db, blocked, monkeypatch, storage
):
    cli, module, args = command
    db.state.insert_one({"previous": True})
    if blocked == "position":
        broker.quantities[ES] = 2
    if blocked == "order":
        other = ibi.Trade(ES, ibi.LimitOrder("BUY", 1, 20, clientId=5))
        broker.reqAllOpenOrdersAsync = AsyncMock(return_value=[other])
    if blocked == "multiple":
        broker.managedAccounts = lambda: ["test", "second"]
    if blocked == "disconnected":
        broker.connected = False
    if blocked == "missing_positions":
        broker.reqPositionsAsync = AsyncMock(side_effect=TimeoutError())
    if blocked == "missing_orders":
        broker.reqAllOpenOrdersAsync = AsyncMock(side_effect=TimeoutError())
    mongo = Mock(side_effect=AssertionError("premature storage access"))
    monkeypatch.setattr(storage.mongo, "mongo_client", mongo)
    with pytest.raises((RuntimeError, TimeoutError)):
        cli.main([str(module), "--zero", *args])
    mongo.assert_not_called()
    assert (
        not broker.isConnected() and not broker.submitted and not broker.global_cancels
    )
    assert db.state.find_one()["previous"]


def test_zero_cli_starts_fresh_once_and_keeps_csv_history(
    command, broker, storage, db, monkeypatch, tmp_path, atom_runtime
):
    cli, module, args = command
    db.state.insert_one({"state_key": "reset_in_progress"})
    db.orders.insert_many([{"orderId": 1}, {"orderId": 1}])
    csv = tmp_path / "blotter" / "blotter.csv"
    csv.parent.mkdir()
    csv.write_text("completed trades\n")
    storage.begin_action()
    module.write_text(
        "from haymaker.base import Atom\nassert not Atom().book.orders.query()\n"
    )
    runs = []

    async def run(app):
        assert app.runtime.ib is broker and broker.isConnected()
        assert not app.runtime.book.positions.by_signal()
        assert not csv.exists()
        app.runtime.book.portfolios.save("model", {"target": 7})
        await app.runtime.close()
        runs.append("started")

    monkeypatch.setattr(cli.App, "_run", run)
    cli.main([str(module), "--zero", *args])
    broker.connectAsync.assert_awaited_once()
    assert runs == ["started"]
    assert (
        not broker.isConnected() and not broker.submitted and not broker.global_cancels
    )
    assert not storage.guard.exists()
    archived = next(csv.parent.glob("blotter_zeroed_*.csv"))
    assert archived.read_text() == "completed trades\n"
    suffix = archived.stem.removeprefix("blotter")
    assert db["orders" + suffix].count_documents({}) == 2
    assert db["state" + suffix].find_one()["state_key"] == "reset_in_progress"
    assert db.state.find_one({"portfolio_key": "model"})["state"] == {"target": 7}


async def test_missing_exchange_does_not_delay_other_closes(broker):
    """The broker's position report can omit the futures exchange."""
    missing = ibi.Future(conId=ES.conId, symbol="ES")
    broker.quantities = {missing: 2, NQ: -3}
    broker.fill_closes()
    routed = asyncio.Event()

    async def qualify(contract):
        assert contract.conId == ES.conId
        await routed.wait()
        return [ES]

    broker.qualifyContractsAsync = qualify
    run = asyncio.create_task(Reset(broker, 1).run())
    async with asyncio.timeout(1):
        while not broker.submitted:
            await asyncio.sleep(0)
    assert [t.contract for t in broker.submitted] == [NQ]
    routed.set()
    await run
    assert broker.submitted[-1].contract.exchange == "CME"
    assert not broker.positions() and not broker.openTrades()


async def test_recancels_confirmed_open_orders_only_after_closes_finish(broker):
    broker.quantities = {ES: 2}
    broker.fill_closes()
    working = ibi.Trade(
        NQ,
        ibi.LimitOrder("SELL", 1, 200, orderId=33, clientId=2),
        ibi.OrderStatus(orderId=33, status="Submitted", remaining=1),
    )
    checks = []

    async def all_orders():
        if not checks:
            assert broker.submitted[0].isDone()
            broker.register_order(working)
        checks.append(broker.openTrades())
        return broker.openTrades()

    broker.reqAllOpenOrdersAsync = all_orders
    await Reset(broker, 1).run()
    assert checks == [[working], []]
    assert broker.global_cancels == 2 and broker.cancellations == [working]
    assert not broker.openTrades() and not broker.positions()


async def test_stale_nonflat_report_never_repeats_a_filled_close(broker):
    """An earlier partial fill is no evidence of a new trade during cancellation."""
    original = broker.placeOrder(ES, ibi.LimitOrder("BUY", 3, 10))
    await broker.fill(original, 2)
    broker.fill_closes()
    broker.positions = lambda: [ibi.Position("test", ES, 2, 100)]
    with pytest.raises(RuntimeError, match="open broker positions"):
        await Reset(broker, 1).run()
    assert len(broker.submitted) == 2
    assert broker.quantities[ES] == 0


async def test_disconnected_final_snapshot_cannot_confirm_success(broker):
    broker.quantities = {NQ: -2}
    broker.fill_closes()

    async def lost():
        broker.disconnect()
        return []

    broker.reqAllOpenOrdersAsync = lost
    with pytest.raises(RuntimeError, match="connected"):
        await Reset(broker, 1).run()
    assert len(broker.submitted) == 1 and not broker.positions()


async def test_accounting_write_failure_keeps_restart_blocked(
    broker, storage, db, monkeypatch
):
    await positions(storage, 2)
    broker.quantities[ES] = 2
    broker.fill_closes()

    replace = MongoSaver.replace_book

    def fail_order(self, document, expected):
        if document.get("role") == "LIQUIDATION":
            raise RuntimeError("unavailable order store")
        replace(self, document, expected)

    monkeypatch.setattr(MongoSaver, "replace_book", fail_order)
    await execute_reset(broker, storage, 1)
    assert not broker.positions() and not broker.openTrades()
    assert db.state.find_one({"state_key": "reset_in_progress"})
    with pytest.raises(RuntimeError, match="--zero"):
        storage.open()


@pytest.mark.parametrize(
    "change,reason",
    [("disconnect", "connected account"), ("other_client", "open broker orders")],
)
async def test_broker_change_during_accounting_keeps_restart_blocked(
    broker, storage, monkeypatch, change, reason
):
    reconcile = Reset.reconcile

    async def change_session(reset, book):
        await reconcile(reset, book)
        if change == "disconnect":
            broker.disconnect()
        else:
            # Other clients' orders need a new request to be visible.
            order = ibi.Trade(ES, ibi.LimitOrder("BUY", 1, 120, clientId=5))
            broker.reqAllOpenOrdersAsync = AsyncMock(return_value=[order])
            assert not broker.openTrades()

    monkeypatch.setattr(Reset, "reconcile", change_session)
    with pytest.raises(RuntimeError, match=reason):
        await execute_reset(broker, storage, 1)
    with pytest.raises(RuntimeError, match="--zero"):
        storage.open()
