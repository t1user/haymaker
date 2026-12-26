from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
import runpy
from typing import Type

import pytest
import pandas as pd
from contract_details_data import (  # type: ignore
    es_details_chain,
    gold_details_chain,
    nq_details_chain,
    stock_details_chain,
)
from ib_insync import Contract, ContractDetails, Future, Stock  # noqa

import haymaker.contract_selector as contract_selector_module
from haymaker import misc
from haymaker.contract_selector import (
    AbstractBaseContractSelector,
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


def test_FutureSelector_active_contract():
    selector = FutureSelector.from_details(gold_chain, today=datetime(2025, 3, 20))
    assert selector.active_contract.localSymbol == "GCJ5"


def test_FutureSelector_next_contract():
    selector = FutureSelector.from_details(
        gold_chain, roll_margin_bdays=5, today=datetime(2025, 3, 20)
    )
    # k contract is skipped because it's not liquid
    # days till roll is 3, which is smaller than roll_margin_bdays
    assert selector.next_contract.localSymbol == "GCM5"


def test_appropriate_contracts_selected():

    @dataclass
    class NoOffsetWrapperWithSchedule(NoOffset):
        active_months = [6]

    def mock_future_wrapper_factory(
        contract: Contract,
    ) -> Type[AbstractBaseFutureWrapper]:
        return NoOffsetWrapperWithSchedule

    selector = FutureSelector.from_details(
        gold_chain,
        roll_margin_bdays=5,
        today=datetime(2025, 3, 20),
        _future_wrapper_factory=mock_future_wrapper_factory,
    )
    # selecting only June (M) contracts
    assert selector.active_contract.localSymbol == "GCM5"


es_parameters = [
    # symbol, settlement date
    ("ESM5", "20250620"),
    ("ESU5", "20250919"),
    ("ESZ5", "20251219"),
    ("ESH6", "20260320"),
    ("ESM6", "20260618"),
    ("ESU6", "20260918"),
    ("ESZ6", "20261218"),
    ("ESH7", "20270319"),
    ("ESM7", "20270617"),
    ("ESU7", "20270917"),
    ("ESZ7", "20271217"),
    ("ESH8", "20280317"),
    ("ESM8", "20280616"),
    ("ESU8", "20280915"),
    ("ESZ8", "20281215"),
    ("ESH9", "20290316"),
    ("ESM9", "20290615"),
    ("ESU9", "20290921"),
    ("ESZ9", "20291221"),
    ("ESH0", "20300315"),
    ("ESM0", "20300621"),
]
es_chain: list[ContractDetails] = misc.decode_tree(es_details_chain)
es_details_dict = {
    details.contract.localSymbol: details for details in es_chain  # type: ignore
}


def test_all_contracts_sorted():
    selector = FutureSelector.from_details(es_chain)
    expiry_dates = [
        datetime.strptime(wrapper.contract.lastTradeDateOrContractMonth, "%Y%m%d")
        for wrapper in selector.all_contracts
    ]
    for earlier_date, later_date in zip(expiry_dates[:-1], expiry_dates[1:]):
        assert later_date > earlier_date


def test_date_ranges_correct_dates():
    selector = FutureSelector.from_details(es_chain)
    roll_dates = [future_wrapper.roll_day for future_wrapper in selector.all_contracts]
    date_tuples = [
        (start, stop) for start, stop in zip(roll_dates[:-1], roll_dates[1:])
    ]
    # skipping first item as difficult to generate
    date_tuples_from_ranges = [(x[0], x[1]) for x in selector.date_ranges.values()][1:]

    assert date_tuples == date_tuples_from_ranges


def test_date_ranges_correct_dates_first_date():
    # first contract date range (not tested in previous test) at least 30 days
    selector = FutureSelector.from_details(es_chain)

    first_contract = list(selector.date_ranges.keys())[0]

    assert (
        selector.date_ranges[first_contract][1]
        - selector.date_ranges[first_contract][0]
    ) >= timedelta(days=30)


def test_date_ranges_all_keys_present_and_sorted():
    selector = FutureSelector.from_details(es_chain)
    contracts_in_date_range = list(selector.date_ranges.keys())
    all_contracts = [wrapper.contract for wrapper in selector.all_contracts]
    assert contracts_in_date_range == all_contracts


def test_date_ranges_correct_dates_assigned_to_contract():
    selector = FutureSelector.from_details(es_chain)
    # testing roll dates
    roll_dates = {
        future_wrapper.contract: future_wrapper.roll_day
        for future_wrapper in selector.all_contracts
    }
    for contract, (_, roll_date) in selector.date_ranges.items():
        assert roll_dates[contract] == roll_date


def test_next_stays_on_last_expiry_inside_the_margin():
    member = es_details_dict["ESU6"]
    today = datetime(2026, 9, 11)
    selector = FutureSelector.from_details([member], today=today)
    assert selector.active_contract == selector.next_contract == member.contract
    with pytest.raises(IndexError):
        selector.nth_contract(1)
    start, stop = selector.date_ranges_next[selector.next_contract]
    assert start <= today < stop


def test_date_ranges_next_shift_active_ranges_by_roll_margin():
    selector = FutureSelector.from_details(es_chain, roll_margin_bdays=5)
    margin = pd.offsets.BusinessDay(selector.roll_margin_bdays)

    assert list(selector.date_ranges_next) == list(selector.date_ranges)
    assert selector.date_ranges_next is selector.date_ranges_next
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


@pytest.mark.parametrize("symbol,expected_last_trading_day", es_parameters)
def test_last_trading_day_for_NoOffset(symbol, expected_last_trading_day):
    fut = NoOffset.from_details(es_details_dict[symbol])
    assert fut.last_trading_day == datetime.strptime(
        expected_last_trading_day, "%Y%m%d"
    )


def test_FutureSelector_active_contract_ES():
    selector = FutureSelector.from_details(es_chain, today=datetime(2025, 9, 10))
    assert selector.active_contract.localSymbol == "ESU5"


def test_FutureSelector_next_contract_ES():
    selector = FutureSelector.from_details(
        es_chain, roll_margin_bdays=5, today=datetime(2025, 9, 10)
    )
    assert selector.next_contract.localSymbol == "ESZ5"


def test_FutureSelector_nth_contract():
    selector = FutureSelector.from_details(
        es_chain, roll_margin_bdays=5, today=datetime(2025, 9, 10)
    )
    assert selector.nth_contract(2).contract.localSymbol == "ESH6"


def test_FutureSelector_no_negative_indices():
    selector = FutureSelector.from_details(
        es_chain, roll_margin_bdays=5, today=datetime(2025, 9, 10)
    )
    with pytest.raises(ValueError):
        selector.nth_contract(-1)


def test_FutureSelector_rejects_out_of_bounds_index():
    selector = FutureSelector.from_details(
        es_chain, roll_margin_bdays=5, today=datetime(2025, 9, 10)
    )
    with pytest.raises(IndexError):
        selector.nth_contract(200)


#####################
# New Tests From Here
#####################


def test_correct_selector_chosen(details_chain):
    selector = selector_factory(details_chain)
    assert isinstance(selector, FutureSelector)


def test_correct_selector_chosen_contfuture(contfuture_details_chain):
    # if details contain ContFuture rather than Future ContFutureSelector
    # should be picked
    selector = selector_factory(contfuture_details_chain)
    assert isinstance(selector, ContFutureSelector)


def test_correct_selector_chosen_for_non_future():
    details_chain = stock_chain
    selector = selector_factory(details_chain)
    assert isinstance(selector, DefaultSelector)


def test_correct_active_contract(details_chain):
    selector = selector_factory(details_chain)
    selector.today = datetime(2025, 6, 20)
    assert selector.active_contract == Future(
        conId=637533641,
        symbol="ES",
        lastTradeDateOrContractMonth="20250919",
        multiplier="50",
        exchange="CME",
        currency="USD",
        localSymbol="ESU5",
        tradingClass="ES",
    )


def test_correct_active_contract_future_date(details_chain):
    selector = selector_factory(details_chain)
    # first contract in the chain is not active any more on this day
    selector.today = datetime(2025, 9, 17)
    assert selector.active_contract == Future(
        conId=495512563,
        symbol="ES",
        lastTradeDateOrContractMonth="20251219",
        multiplier="50",
        exchange="CME",
        currency="USD",
        localSymbol="ESZ5",
        tradingClass="ES",
    )


def test_previous_contract_no_expired_provided(details_chain):
    # if expired contracts not include in chain previous is same as
    # active
    selector = selector_factory(details_chain)
    selector.today = datetime(2025, 9, 17)
    assert selector.active_contract == Future(
        conId=495512563,
        symbol="ES",
        lastTradeDateOrContractMonth="20251219",
        multiplier="50",
        exchange="CME",
        currency="USD",
        localSymbol="ESZ5",
        tradingClass="ES",
    )


def test_set_selector_params(details_chain):
    # roll only one day before last trading day
    selector = selector_factory(details_chain, futures_roll_bdays=1)
    print(selector.roll_bdays)
    # same date as in previous test
    selector.today = datetime(2025, 9, 17)
    # exptect earlier contract to be still active
    assert selector.active_contract == Future(
        conId=637533641,
        symbol="ES",
        lastTradeDateOrContractMonth="20250919",
        multiplier="50",
        exchange="CME",
        currency="USD",
        localSymbol="ESU5",
        tradingClass="ES",
    )


def test_correct_last_trading_day(details_chain):
    selector = selector_factory(details_chain)
    selector.today = datetime(2025, 6, 20, 0, 0)
    assert selector._active_contract().last_trading_day == datetime(2025, 9, 19, 0, 0)


def test_correct_next_contract(details_chain):
    selector = selector_factory(details_chain)
    selector.today = datetime(2025, 6, 20)
    assert selector.active_contract == Future(
        conId=637533641,
        symbol="ES",
        lastTradeDateOrContractMonth="20250919",
        multiplier="50",
        exchange="CME",
        currency="USD",
        localSymbol="ESU5",
        tradingClass="ES",
    )


def test_correct_next_contract_future_date(details_chain):
    selector = selector_factory(details_chain)
    print(selector.roll_bdays, selector.roll_margin_bdays)
    # 3 days before roll date
    selector.today = datetime(2025, 9, 11)
    # next contract in the chain is `next`
    assert selector.next_contract == Future(
        conId=495512563,
        symbol="ES",
        lastTradeDateOrContractMonth="20251219",
        multiplier="50",
        exchange="CME",
        currency="USD",
        localSymbol="ESZ5",
        tradingClass="ES",
    )


def test_selector_params_for_next_contract(details_chain):
    selector = selector_factory(details_chain, futures_roll_margin_bdays=2)
    # 3 days before roll date (same as previous test)
    selector.today = datetime(2025, 9, 11)
    # next contract is still previous contract, because margin changed to 2 days
    assert selector.next_contract == Future(
        conId=637533641,
        symbol="ES",
        lastTradeDateOrContractMonth="20250919",
        multiplier="50",
        exchange="CME",
        currency="USD",
        localSymbol="ESU5",
        tradingClass="ES",
    )


def test_FutureWrapper_raises_with_futures():
    with pytest.raises(AssertionError):
        FutureSelector(gold_contract_list)


def test_FutureSelector_ok_with_future_wrappers():
    assert isinstance(
        FutureSelector([GoldComex(contract) for contract in gold_contract_list]),
        AbstractBaseContractSelector,
    )


def test_selector_with_stock():
    selector = selector_factory(stock_chain)
    stock_contract = stock_chain[0].contract
    assert selector.active_contract == stock_contract
    assert selector.next_contract == stock_contract
    assert isinstance(stock_contract, Stock)


# this is full chain including expired, unlike previous
nq_chain: list[ContractDetails] = misc.decode_tree(nq_details_chain)


def test_FuturesSelector_correct_previuos_contract():
    selector = FutureSelector.from_details(
        nq_chain, roll_bdays=4, roll_margin_bdays=5, today=datetime(2025, 10, 6)
    )
    assert selector.previous_contract == Contract(
        secType="FUT",
        conId=691171690,
        symbol="NQ",
        lastTradeDateOrContractMonth="20250919",
        multiplier="20",
        exchange="CME",
        currency="USD",
        localSymbol="NQU5",
        tradingClass="NQ",
    )


def test_FuturesSelector_correct_previuos_contract_during_active_change_over():
    # active December contract just expired, so it became previous
    selector = FutureSelector.from_details(
        nq_chain, roll_bdays=4, roll_margin_bdays=5, today=datetime(2025, 12, 16)
    )
    assert selector.previous_contract == Contract(
        secType="FUT",
        conId=563947738,
        symbol="NQ",
        lastTradeDateOrContractMonth="20251219",
        multiplier="20",
        exchange="CME",
        currency="USD",
        localSymbol="NQZ5",
        tradingClass="NQ",
    )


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
