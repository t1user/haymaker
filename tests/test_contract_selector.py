from datetime import UTC, datetime, timedelta
from pathlib import Path
import runpy
from unittest.mock import patch

import pytest
import pandas as pd
from contract_details_data import (  # type: ignore
    es_details_chain,
    gold_details_chain,
    nq_details_chain,
    stock_details_chain,
)
from ib_insync import ContractDetails, Future, Stock

import haymaker.contract_selector as contract_selector_module
from haymaker import misc
from haymaker.contract_selector import (
    AbstractBaseFutureWrapper,
    ContFutureSelector,
    DefaultSelector,
    FutureSelector,
    GoldComex,
    NoOffset,
    future_wrapper_factory,
    register_future_wrapper,
    selector_factory,
    utc_now_naive,
)

# this comes from CME website:
# https://www.cmegroup.com/markets/metals/precious/gold.calendar.html
gold_parameters = [
    # symbol, last trading day
    ("GCH5", "20250227"),
    ("GCJ5", "20250328"),
    ("GCK5", "20250429"),
    ("GCM5", "20250529"),
    ("GCN5", "20250627"),
    ("GCQ5", "20250730"),
    ("GCU5", "20250828"),
    ("GCV5", "20250929"),
    ("GCX5", "20251030"),
    ("GCZ5", "20251126"),
    ("GCF6", "20251230"),
    ("GCG6", "20260129"),
    ("GCH6", "20260226"),
]

# this is pulled from IB
gold_chain: list[ContractDetails] = misc.decode_tree(gold_details_chain)
gold_details_dict = {
    details.contract.localSymbol: details for details in gold_chain  # type: ignore
}
gold_contract_list = [details.contract for details in gold_chain]  # type: ignore

stock_chain: list[ContractDetails] = misc.decode_tree(stock_details_chain)


def test_utc_now_naive_uses_utc_and_removes_timezone(monkeypatch):
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz is UTC
            return cls(2026, 7, 21, 23, 30, tzinfo=UTC)

    monkeypatch.setattr(contract_selector_module, "datetime", FixedDateTime)

    assert utc_now_naive() == datetime(2026, 7, 21, 23, 30)
    assert utc_now_naive().tzinfo is None


@pytest.mark.parametrize("symbol,expected_last_trading_day", gold_parameters)
def test_last_trading_day_for_GoldComex(symbol, expected_last_trading_day):
    fut = GoldComex.from_details(gold_details_dict[symbol])
    assert fut.last_trading_day == datetime.strptime(
        expected_last_trading_day, "%Y%m%d"
    )


def test_gold_next_skips_ineligible_month():
    selector = FutureSelector.from_details(
        gold_chain, roll_margin_bdays=5, today=datetime(2025, 3, 20)
    )
    assert selector.active_contract.localSymbol == "GCJ5"
    assert selector.next_contract.localSymbol == "GCM5"


es_chain: list[ContractDetails] = misc.decode_tree(es_details_chain)
es_details_dict = {
    details.contract.localSymbol: details for details in es_chain  # type: ignore
}


def test_active_ranges_cover_each_expiry_until_its_roll_day():
    selector = FutureSelector.from_details(es_chain)
    wrappers = selector.all_contracts
    expiries = [w.contract.lastTradeDateOrContractMonth for w in wrappers]
    assert expiries == sorted(set(expiries))
    assert list(selector.date_ranges) == [w.contract for w in wrappers]
    first, *later = wrappers
    start, stop = selector.date_ranges[first.contract]
    assert stop == first.roll_day
    assert stop - start >= timedelta(days=30)
    for wrapper in later:
        start, end = selector.date_ranges[wrapper.contract]
        assert start == stop < end == wrapper.roll_day
        stop = end


def test_next_stays_on_last_expiry_inside_the_margin():
    member = es_details_dict["ESU6"]
    today = datetime(2026, 9, 11)
    selector = FutureSelector.from_details([member], today=today)
    assert selector.active_contract == selector.next_contract == member.contract
    assert selector.previous_contract == member.contract
    with pytest.raises(IndexError):
        selector.nth_contract(1)
    start, stop = selector.date_ranges_next[selector.next_contract]
    assert start <= today < stop


def test_date_ranges_next_shift_active_ranges_by_roll_margin():
    selector = FutureSelector.from_details(es_chain, roll_margin_bdays=5)
    margin = pd.offsets.BusinessDay(selector.roll_margin_bdays)

    assert list(selector.date_ranges_next) == list(selector.date_ranges)
    last = next(reversed(selector.date_ranges))
    for contract, (start, stop) in selector.date_ranges.items():
        assert selector.date_ranges_next[contract] == (
            start - margin,
            stop if contract == last else stop - margin,
        )


@pytest.mark.parametrize(
    "today,expected_symbol",
    [
        (datetime(2025, 12, 10), "ESZ5"),
        (datetime(2025, 12, 11), "ESH6"),
        (datetime(2025, 12, 12), "ESH6"),
        (datetime(2025, 12, 16), "ESH6"),
    ],
)
def test_date_ranges_next_matches_next_contract_selection(
    today: datetime, expected_symbol: str
) -> None:
    """NEXT ranges and point-in-time contract selection share one schedule."""
    selector = FutureSelector.from_details(
        es_chain,
        roll_margin_bdays=3,
        today=today,
    )

    contracts_for_date = [
        contract
        for contract, (start, stop) in selector.date_ranges_next.items()
        if start <= today < stop
    ]

    assert contracts_for_date == [selector.next_contract]
    assert selector.next_contract.localSymbol == expected_symbol


def test_date_ranges_next_counts_weekday_holiday_as_business_day() -> None:
    """Lock the accepted weekday-only calendar across New Year's Day."""
    front = Future(
        conId=1,
        symbol="TEST",
        lastTradeDateOrContractMonth="20260105",
        exchange="TEST",
        localSymbol="TESTF6",
    )
    successor = Future(
        conId=2,
        symbol="TEST",
        lastTradeDateOrContractMonth="20260205",
        exchange="TEST",
        localSymbol="TESTG6",
    )

    def selector_on(today: datetime) -> FutureSelector:
        """Build a selector at a specific point in the boundary window."""
        return FutureSelector(
            [
                NoOffset(front, roll_bdays=0),
                NoOffset(successor, roll_bdays=0),
            ],
            roll_bdays=0,
            roll_margin_bdays=3,
            today=today,
        )

    before_boundary = selector_on(datetime(2025, 12, 30))
    at_boundary = selector_on(datetime(2025, 12, 31))

    assert at_boundary.date_ranges_next[successor][0] == datetime(2025, 12, 31)
    assert before_boundary.next_contract == front
    assert at_boundary.next_contract == successor


def test_no_offset_uses_each_contract_expiry():
    for details in es_chain:
        wrapper = NoOffset.from_details(details)
        assert wrapper.last_trading_day == datetime.strptime(
            details.contract.lastTradeDateOrContractMonth, "%Y%m%d"
        )


def test_exact_maturity_is_independent_of_early_entry():
    selector = FutureSelector.from_details(
        es_chain, roll_margin_bdays=5, today=datetime(2025, 9, 10)
    )
    assert selector.active_contract.localSymbol == "ESU5"
    assert selector.next_contract.localSymbol == "ESZ5"
    assert selector.nth_contract(2).contract.localSymbol == "ESH6"
    with pytest.raises(ValueError):
        selector.nth_contract(-1)
    with pytest.raises(IndexError):
        selector.nth_contract(200)


def test_correct_selector_chosen_contfuture(contfuture_details_chain):
    # if details contain ContFuture rather than Future ContFutureSelector
    # should be picked
    selector = selector_factory(contfuture_details_chain)
    assert isinstance(selector, ContFutureSelector)


def test_selector_outside_the_margin(details_chain):
    selector = selector_factory(details_chain, today=datetime(2025, 6, 20))
    assert isinstance(selector, FutureSelector)
    assert selector.active_contract.conId == 637533641
    assert selector.nth_contract(0).last_trading_day == datetime(2025, 9, 19)
    assert selector.next_contract == selector.active_contract
    assert selector.previous_contract.localSymbol == "ESM5"


def test_roll_offset_changes_active(details_chain):
    today = datetime(2025, 9, 17)
    default = selector_factory(details_chain, today=today)
    later = selector_factory(details_chain, today=today, futures_roll_bdays=1)
    assert default.active_contract.conId == 495512563
    assert later.active_contract.conId == 637533641


def test_margin_changes_only_next(details_chain):
    today = datetime(2025, 9, 11)
    default = selector_factory(details_chain, today=today)
    later = selector_factory(details_chain, today=today, futures_roll_margin_bdays=2)
    assert default.active_contract.conId == later.active_contract.conId == 637533641
    assert default.next_contract.conId == 495512563
    assert later.next_contract == later.active_contract


def test_future_selector_requires_wrapped_contracts():
    with pytest.raises(AssertionError):
        FutureSelector(gold_contract_list)
    selector = FutureSelector(
        [GoldComex(contract) for contract in gold_contract_list],
        today=datetime(2025, 3, 20),
    )
    assert selector.active_contract.localSymbol == "GCJ5"


def test_selector_with_stock():
    selector = selector_factory(stock_chain)
    assert isinstance(selector, DefaultSelector)
    stock_contract = stock_chain[0].contract
    assert selector.active_contract == stock_contract
    assert selector.next_contract == stock_contract
    assert isinstance(stock_contract, Stock)


@pytest.mark.parametrize(
    "today,previous_id",
    [(datetime(2025, 10, 6), 691171690), (datetime(2025, 12, 16), 563947738)],
)
def test_previous_contract_follows_the_roll(today, previous_id):
    selector = FutureSelector.from_details(
        misc.decode_tree(nq_details_chain),
        roll_bdays=4,
        roll_margin_bdays=5,
        today=today,
    )
    assert selector.previous_contract.conId == previous_id


def test_register_future_wrapper(monkeypatch):
    monkeypatch.setattr(
        contract_selector_module,
        "_future_wrappers",
        contract_selector_module._future_wrappers.copy(),
    )
    today = datetime(2025, 3, 10)
    original = FutureSelector.from_details(gold_chain, today=today)
    example = Path(__file__).parents[1] / "docs/examples/gold_selection.py"
    wrapper = runpy.run_path(str(example))["MyGoldComex"]
    live = FutureSelector.from_details(gold_chain, today=today)
    historical = FutureSelector.from_contracts(gold_contract_list, today=today)
    assert original.active_contract.localSymbol == "GCJ5"
    assert live.active_contract.localSymbol == "GCM5"
    assert {w.expiry_month for w in live.all_contracts} == {6, 12}
    assert live.active_contract == historical.active_contract
    assert historical.date_ranges == live.date_ranges
    assert future_wrapper_factory(Future("MGC")) is GoldComex
    assert future_wrapper_factory(Future("ES")) is NoOffset
    with pytest.raises(ValueError):
        register_future_wrapper(" ", wrapper)
    with pytest.raises(TypeError):
        register_future_wrapper("GC", object)
    with pytest.raises(TypeError):
        register_future_wrapper("GC", AbstractBaseFutureWrapper)


def test_gold_history_example(monkeypatch):
    from haymaker.stitcher import FuturesStitcher

    examples = Path(__file__).parents[1] / "docs/examples"
    monkeypatch.syspath_prepend(str(examples))
    monkeypatch.setattr(
        contract_selector_module,
        "_future_wrappers",
        contract_selector_module._future_wrappers.copy(),
    )
    with patch.dict("sys.modules"):
        example = runpy.run_path(str(examples / "gold_history.py"))
    selector = example["selector"]
    assert selector.active_contract.localSymbol == "GCM6"
    assert selector.next_contract.localSymbol == "GCZ6"
    for name, ranges in [
        ("history", selector.date_ranges),
        ("early", selector.date_ranges_next),
    ]:
        row = example[name].inspect().iloc[0]
        assert row.roll_day == row.sync_point == ranges[selector.active_contract][1]
        assert row.roll_day == datetime(2026, 5, 18 if name == "history" else 14)
        assert (row.old_contract, row.new_contract, row.offset) == ("GCM6", "GCZ6", 40)
    assert example["prices"].close.eq(140).all()

    hours = pd.date_range("2026-04-15", "2026-06-10", freq="h", tz="US/Eastern")
    frames = {
        c: pd.DataFrame({"close": frame.close.iloc[0]}, index=hours)
        for c, frame in example["frames"].items()
    }
    roll = FuturesStitcher(frames, **example["offsets"]).inspect().iloc[0]
    assert roll.sync_point == pd.Timestamp("2026-05-15 11:00", tz="US/Eastern")
