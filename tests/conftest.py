"""Shared pytest fixtures and guards for hermetic test execution.

This module does two test-harness jobs before the rest of the suite imports
Haymaker code:

1. Remove local config override env vars so pytest does not accidentally load
   a developer's live trading configuration.
2. Block real MongoDB/Arctic construction in ordinary tests so unit tests fail
   fast instead of talking to external infrastructure.

Tests that intentionally exercise a real Mongo or Arctic instance must opt in
with ``@pytest.mark.mongo``.
"""

import datetime
import logging
import os
from collections.abc import Callable
from typing import Any, cast
from unittest.mock import Mock

# Tests must not inherit local live-trading config. Keep this before importing
# haymaker modules because config is resolved at import time.
os.environ.pop("HAYMAKER_HAYMAKER_CONFIG_OVERRIDES", None)
os.environ.pop("HAYMAKER_DATALOADER_CONFIG_OVERRIDES", None)

import ib_insync as ibi
import pytest
from ib_insync import Contract, ContractDetails
from runtime_helpers import AtomRuntimeHarness, FixtureRegistry

from haymaker.base import Atom as BaseAtom
from haymaker.book import Book
from haymaker.components import Streamer as ActualStreamer
from haymaker.contract_registry import ContractRegistry
from haymaker.controller import Controller
from haymaker.datastore import (
    FrameStoreProvider,
    MarketDataStoreFactory,
    SignalFramePersistence,
)
from haymaker.saver import AbstractBaseSaver
from haymaker.trader import Trader

log = logging.getLogger(__name__)

# Keep the event-driven backtester out of default pytest collection.
collect_ignore = ["test_event_backtester.py"]


def pytest_configure(config):
    """Register custom markers used by the test suite."""
    config.addinivalue_line(
        "markers",
        "mongo: test intentionally opens a real MongoDB or Arctic connection",
    )


@pytest.fixture(autouse=True)
def block_real_mongo_access(monkeypatch, request):
    """Fail fast if an unmarked test tries to open real Mongo-backed storage.

    Usage:
        - Do nothing for ordinary unit tests. The guard applies automatically.
        - Use fakes, mocks, or ``mongomock`` when a test needs persistence
          behavior without external infrastructure.
        - Mark the test with ``@pytest.mark.mongo`` only when it is an explicit
          integration test that should be allowed to construct real Mongo or
          Arctic clients.
    """
    if request.node.get_closest_marker("mongo"):
        yield
        return

    from haymaker import databases
    from haymaker.datastore import datastore as datastore_module

    def forbidden_mongo_client(*args, **kwargs):
        """Raise when a test tries to create a real PyMongo client."""
        raise AssertionError(
            "Tests must not open a real MongoDB connection. "
            "Use mocks/mongomock or mark the test with @pytest.mark.mongo."
        )

    class ForbiddenArctic:
        """Raise when a test tries to create a real Arctic store."""

        def __init__(self, *args, **kwargs):
            raise AssertionError(
                "Tests must not open a real Arctic/Mongo store. "
                "Use a fake datastore or mark the test with @pytest.mark.mongo."
            )

    monkeypatch.setattr(databases, "MongoClient", forbidden_mongo_client)
    monkeypatch.setattr(datastore_module, "Arctic", ForbiddenArctic)
    yield


class FakeMongoSaver(AbstractBaseSaver):
    """
    It's a mock saver for testing that doesn't save to external media.

    :attr:`.store` has all the data that would have been saved.
    """

    store: dict[str, dict | list[dict]] = {}

    def __init__(self, collection: str, query_key: str | None = None) -> None:

        self.collection = collection
        self.query_key = query_key

        if self.query_key:
            self.store[self.collection] = {}
        else:
            self.store[self.collection] = []

    def has_orders(self):
        return bool(self.store[self.collection])

    def round_trip_bson(self) -> None:
        """Reproduce Mongo date precision before restoring a keyed collection."""
        from bson import BSON
        from bson.codec_options import CodecOptions

        assert self.query_key
        for document in self.read():
            self.save(BSON.encode(document).decode(CodecOptions(tz_aware=True)))

    def replace_book(self, document, expected):
        store = self.store[self.collection]
        key = document[self.query_key]
        previous = store.get(key)
        if previous is None:
            if expected is not None:
                raise RuntimeError("Missing Book revision")
        elif previous["revision"] not in (
            expected,
            document["revision"],
        ):
            raise RuntimeError("Conflicting Book revision")
        if key in ("pending_write_targets", "reset_in_progress"):
            store[key] = document
        else:
            self.save(document)

    def clear_book_marker(self, key, revision):
        store = self.store[self.collection]
        if store[key]["revision"] != revision:
            raise RuntimeError("Conflicting Book marker")
        del store[key]

    def save(self, data: dict[str, Any], /, *args: str) -> None:
        try:
            if self.query_key:
                key = data.get(self.query_key)
                self.store[self.collection][key] = data  # type: ignore
            elif not all(data.keys()):
                log.error(f"Attempt to save with wrong keys: {list(data.keys())}")
            else:
                self.store[self.collection].append(data)  # type: ignore
        except Exception:
            log.exception(Exception)
            log.debug(f"Data that caused error: {data}")
            raise

    def read(self, key: dict | None = None, /, *args) -> Any:
        s = self.store[self.collection]
        values = list(s.values()) if isinstance(s, dict) else list(s)
        if key:
            return [
                item
                for item in values
                if all(item.get(name) == value for name, value in key.items())
            ]
        return values


class FakeMongoLatestSaver(FakeMongoSaver):
    def read(self, *args):
        s = self.store[self.collection]
        try:
            return s[s.keys()[-1]]  # type: ignore
        except AttributeError:
            return s[-1]


@pytest.fixture
def order_saver():
    return FakeMongoSaver("orders", query_key="orderId")


@pytest.fixture
def state_saver():
    return FakeMongoSaver("state", query_key="state_key")


@pytest.fixture
def auto_roll_futures() -> bool:
    """Use production defaults unless a test exercises user-managed targets."""
    return True


@pytest.fixture
def book(order_saver, state_saver, auto_roll_futures):
    return Book(
        auto_roll_futures=auto_roll_futures,
        contract_registry=FixtureRegistry(),
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
    )


@pytest.fixture
def atom_runtime_factory(monkeypatch, book):
    """Create and install test runtimes for Atom-dependent tests."""

    def make(
        *,
        ib: ibi.IB | None = None,
        book_: Book | None = None,
        contract_registry: ContractRegistry | None = None,
        controller: Controller | None = None,
        frame_store_provider: FrameStoreProvider | None = None,
        market_data_store_factory: MarketDataStoreFactory | None = None,
        signal_persistence_factory: Callable[[], SignalFramePersistence] | None = None,
    ) -> AtomRuntimeHarness:
        provider = frame_store_provider
        if provider is None:
            provider = cast(FrameStoreProvider, Mock(spec=FrameStoreProvider))
        runtime = AtomRuntimeHarness(
            ib=ib or ibi.IB(),
            book=book_ or book,
            contract_registry=contract_registry or ContractRegistry(),
            controller=controller,
            frame_store_provider=provider,
            market_data_store_factory=(
                market_data_store_factory
                if market_data_store_factory is not None
                else Mock(
                    spec=MarketDataStoreFactory,
                    side_effect=RuntimeError("Market-data storage is not configured"),
                )
            ),
            signal_persistence_factory=(
                signal_persistence_factory
                if signal_persistence_factory is not None
                else Mock(
                    side_effect=RuntimeError("Signal persistence is not configured")
                )
            ),
        )
        if isinstance(runtime.book, Book):
            if (
                contract_registry is not None
                and isinstance(contract_registry, ContractRegistry)
                and contract_registry.selectors
            ):
                runtime.book.contract_registry = contract_registry
            elif runtime.book.contract_registry is None:
                runtime.book.contract_registry = FixtureRegistry()
        return runtime.install(monkeypatch)

    return make


@pytest.fixture
def contract():
    # it's a different contract than in details below
    return ibi.Contract(
        secType="FUT",
        conId=620730920,
        symbol="NQ",
        lastTradeDateOrContractMonth="20240621",
        multiplier="20",
        exchange="CME",
        currency="USD",
        localSymbol="NQM4",
        tradingClass="NQ",
    )


@pytest.fixture
def details():
    # Note: contains also ibi.Contract
    return ibi.ContractDetails(
        contract=ibi.Contract(
            secType="FUT",
            conId=603558814,
            symbol="NQ",
            lastTradeDateOrContractMonth="20240315",
            multiplier="20",
            exchange="CME",
            currency="USD",
            localSymbol="NQH4",
            tradingClass="NQ",
        ),
        marketName="NQ",
        minTick=0.25,
        orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
        validExchanges="CME,QBALGO",
        priceMagnifier=1,
        underConId=11004958,
        longName="E-mini NASDAQ 100 ",
        contractMonth="202403",
        industry="",
        category="",
        subcategory="",
        timeZoneId="US/Central",
        tradingHours="20240303:1700-20240304:1600;20240304:1700-20240305:1600;20240305:1700-20240306:1600;20240306:1700-20240307:1600;20240307:1700-20240308:1600",
        liquidHours="20240304:0830-20240304:1600;20240305:0830-20240305:1600;20240306:0830-20240306:1600;20240307:0830-20240307:1600;20240308:0830-20240308:1600",
        evRule="",
        evMultiplier=0,
        mdSizeMultiplier=1,
        aggGroup=2147483647,
        underSymbol="NQ",
        underSecType="IND",
        marketRuleIds="67,67",
        secIdList=[],
        realExpirationDate="20240315",
        lastTradeTime="08:30:00",
        stockType="",
        minSize=1.0,
        sizeIncrement=1.0,
        suggestedSizeIncrement=1.0,
        cusip="",
        ratings="",
        descAppend="",
        bondType="",
        couponType="",
        callable=False,
        putable=False,
        coupon=0,
        convertible=False,
        maturity="",
        issueDate="",
        nextOptionDate="",
        nextOptionType="",
        nextOptionPartial=False,
        notes="",
    )


@pytest.fixture
def atom_runtime(atom_runtime_factory, details):
    """Install a fresh Atom runtime for tests that use Atom services."""

    registry = ContractRegistry()
    registry.details[details.contract] = details
    return atom_runtime_factory(contract_registry=registry)


@pytest.fixture
def Atom(atom_runtime):
    """Return the base Atom class after installing test runtime services."""

    return BaseAtom


@pytest.fixture
def controller(atom_runtime):
    controller = Controller(Trader(atom_runtime.ib))
    atom_runtime.bind_controller(controller)
    return controller


@pytest.fixture
def trade():
    """
    This is an example trade as actually produced by ib_insync, it can
    be passed to objects that require a trade.
    """
    return ibi.Trade(
        contract=ibi.Future(
            conId=620731015,
            symbol="ES",
            lastTradeDateOrContractMonth="20250620",
            multiplier="50",
            exchange="CME",
            currency="USD",
            localSymbol="ESM5",
            tradingClass="ES",
        ),
        order=ibi.Order(
            orderId=55308,
            permId=1761343997,
            action="BUY",
            totalQuantity=1.0,
            orderType="MKT",
            lmtPrice=5740.75,
            auxPrice=0.0,
            tif="Day",
            algoStrategy="Adaptive",
            algoParams=[ibi.TagValue(tag="adaptivePriority", value="Normal")],
        ),
        orderStatus=ibi.OrderStatus(
            orderId=55308,
            status="Filled",
            filled=1.0,
            remaining=0.0,
            avgFillPrice=5740.5,
            permId=1761343997,
            parentId=0,
            lastFillPrice=5740.5,
            clientId=0,
            whyHeld="",
            mktCapPrice=0.0,
        ),
        fills=[
            ibi.Fill(
                contract=ibi.Future(
                    conId=620731015,
                    symbol="ES",
                    lastTradeDateOrContractMonth="20250620",
                    multiplier="50",
                    exchange="CME",
                    currency="USD",
                    localSymbol="ESM5",
                    tradingClass="ES",
                ),
                execution=ibi.Execution(
                    execId="0000e1a7.67dbf24e.01.01",
                    time=datetime.datetime(
                        2025, 3, 20, 16, 6, 5, tzinfo=datetime.timezone.utc
                    ),
                    acctNumber="DU3598515",
                    exchange="CME",
                    side="BOT",
                    shares=1.0,
                    price=5740.5,
                    permId=1761343997,
                    clientId=0,
                    orderId=55308,
                    liquidation=0,
                    cumQty=1.0,
                    avgPrice=5740.5,
                    orderRef="",
                    evRule="",
                    evMultiplier=0.0,
                    modelCode="",
                    lastLiquidity=1,
                ),
                commissionReport=ibi.CommissionReport(
                    execId="0000e1a7.67dbf24e.01.01",
                    commission=2.25,
                    currency="USD",
                    realizedPNL=0.0,
                    yield_=0.0,
                    yieldRedemptionDate=0,
                ),
                time=datetime.datetime(
                    2025, 3, 20, 16, 6, 6, 104085, tzinfo=datetime.timezone.utc
                ),
            )
        ],
        log=[
            ibi.TradeLogEntry(
                time=datetime.datetime(
                    2025, 3, 20, 16, 6, 5, 387455, tzinfo=datetime.timezone.utc
                ),
                status="PendingSubmit",
                message="",
                errorCode=0,
            ),
            ibi.TradeLogEntry(
                time=datetime.datetime(
                    2025, 3, 20, 16, 6, 6, 104085, tzinfo=datetime.timezone.utc
                ),
                status="Submitted",
                message="",
                errorCode=0,
            ),
            ibi.TradeLogEntry(
                time=datetime.datetime(
                    2025, 3, 20, 16, 6, 6, 104085, tzinfo=datetime.timezone.utc
                ),
                status="Submitted",
                message="Fill 1.0@5740.5",
                errorCode=0,
            ),
            ibi.TradeLogEntry(
                time=datetime.datetime(
                    2025, 3, 20, 16, 6, 6, 104085, tzinfo=datetime.timezone.utc
                ),
                status="Filled",
                message="",
                errorCode=0,
            ),
        ],
        advancedError="",
    )


@pytest.fixture
def details_chain():
    # Future(symbol='ES', exchange='CME') as of 20.06.2025
    return [
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=637533641,
                symbol="ES",
                lastTradeDateOrContractMonth="20250919",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESU5",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202509",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20250919",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=495512563,
                symbol="ES",
                lastTradeDateOrContractMonth="20251219",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESZ5",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202512",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20251219",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=515416632,
                symbol="ES",
                lastTradeDateOrContractMonth="20261218",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESZ6",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202612",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20261218",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=586139767,
                symbol="ES",
                lastTradeDateOrContractMonth="20271217",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESZ7",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202712",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20271217",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=620731015,
                symbol="ES",
                lastTradeDateOrContractMonth="20250620",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESM5",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202506",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:0830;20250621:CLOSED;20250622:CLOSED",
            liquidHours="20250618:1700-20250619:1200;20250620:CLOSED;20250621:CLOSED;20250622:CLOSED",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20250620",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=649180661,
                symbol="ES",
                lastTradeDateOrContractMonth="20270617",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESM7",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202706",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20270617",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=649180666,
                symbol="ES",
                lastTradeDateOrContractMonth="20280317",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESH8",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202803",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20280317",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=649180671,
                symbol="ES",
                lastTradeDateOrContractMonth="20260918",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESU6",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202609",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20260918",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=649180675,
                symbol="ES",
                lastTradeDateOrContractMonth="20280915",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESU8",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202809",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20280915",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=649180678,
                symbol="ES",
                lastTradeDateOrContractMonth="20260618",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESM6",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202606",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20260618",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=649180681,
                symbol="ES",
                lastTradeDateOrContractMonth="20270917",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESU7",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202709",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20270917",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=649180684,
                symbol="ES",
                lastTradeDateOrContractMonth="20270319",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESH7",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202703",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20270319",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=649180690,
                symbol="ES",
                lastTradeDateOrContractMonth="20280616",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESM8",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202806",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20280616",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=649180695,
                symbol="ES",
                lastTradeDateOrContractMonth="20260320",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESH6",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202603",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20260320",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=654503299,
                symbol="ES",
                lastTradeDateOrContractMonth="20281215",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESZ8",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202812",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20281215",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=672387437,
                symbol="ES",
                lastTradeDateOrContractMonth="20290316",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESH9",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202903",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20290316",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=691171642,
                symbol="ES",
                lastTradeDateOrContractMonth="20290615",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESM9",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202906",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20290615",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=711280049,
                symbol="ES",
                lastTradeDateOrContractMonth="20290921",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESU9",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202909",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20290921",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=730283071,
                symbol="ES",
                lastTradeDateOrContractMonth="20291221",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESZ9",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202912",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20291221",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=750150169,
                symbol="ES",
                lastTradeDateOrContractMonth="20300315",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESH0",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="203003",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20300315",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=770561177,
                symbol="ES",
                lastTradeDateOrContractMonth="20300621",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESM0",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="203006",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20300621",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
        ContractDetails(
            contract=Contract(
                secType="FUT",
                conId=793356200,
                symbol="ES",
                lastTradeDateOrContractMonth="20300920",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESU0",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="203009",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20300920",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        ),
    ]


@pytest.fixture
def contfuture_details_chain():
    return [
        ContractDetails(
            contract=Contract(
                secType="CONTFUT",
                conId=637533641,
                symbol="ES",
                lastTradeDateOrContractMonth="20250919",
                multiplier="50",
                exchange="CME",
                currency="USD",
                localSymbol="ESU5",
                tradingClass="ES",
            ),
            marketName="ES",
            minTick=0.25,
            orderTypes="ACTIVETIM,AD,ADJUST,ALERT,ALGO,ALLOC,AVGCOST,BASKET,BENCHPX,COND,CONDORDER,DAY,DEACT,DEACTDIS,DEACTEOD,GAT,GTC,GTD,GTT,HID,ICE,IOC,LIT,LMT,LTH,MIT,MKT,MTL,NGCOMB,NONALGO,OCA,PEGBENCH,SCALE,SCALERST,SNAPMID,SNAPMKT,SNAPREL,STP,STPLMT,TRAIL,TRAILLIT,TRAILLMT,TRAILMIT,WHATIF",
            validExchanges="CME,QBALGO",
            priceMagnifier=1,
            underConId=11004968,
            longName="E-mini S&P 500",
            contractMonth="202509",
            industry="",
            category="",
            subcategory="",
            timeZoneId="US/Central",
            tradingHours="20250618:1700-20250619:1200;20250619:1700-20250620:1600;20250621:CLOSED;20250622:1700-20250623:1600;20250623:1700-20250624:1600;20250624:1700-20250625:1600",
            liquidHours="20250618:1700-20250619:1200;20250620:0830-20250620:1600;20250621:CLOSED;20250622:CLOSED;20250623:0830-20250623:1600;20250624:0830-20250624:1600;20250624:1700-20250625:1600",
            evRule="",
            evMultiplier=0,
            mdSizeMultiplier=1,
            aggGroup=2147483647,
            underSymbol="ES",
            underSecType="IND",
            marketRuleIds="67,67",
            secIdList=[],
            realExpirationDate="20250919",
            lastTradeTime="08:30:00",
            stockType="",
            minSize=1.0,
            sizeIncrement=1.0,
            suggestedSizeIncrement=1.0,
            cusip="",
            ratings="",
            descAppend="",
            bondType="",
            couponType="",
            callable=False,
            putable=False,
            coupon=0,
            convertible=False,
            maturity="",
            issueDate="",
            nextOptionDate="",
            nextOptionType="",
            nextOptionPartial=False,
            notes="",
        )
    ]


@pytest.fixture
def Streamer():
    yield ActualStreamer
    ActualStreamer.instances = []
