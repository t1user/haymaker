import pickle
from dataclasses import replace
from datetime import datetime, timedelta
from math import prod
from pathlib import Path

import ib_insync as ibi
import pandas as pd
import pytest

from haymaker.contract_selector import FutureSelector
from haymaker.enums import ActiveNext
from haymaker.stitcher import FuturesStitcher, NonOverLappingDfsError


@pytest.mark.parametrize(
    "method,old,new,expected",
    [("add", 5, 7, 2), ("add", 5, 4, -1), ("mul", 0.5, 1, 2), (None, 5, 7, 0)],
)
def test_offset(method, old, new, expected):
    assert FuturesStitcher({}, method).offset(old, new) == expected


def test_invalid_adjustment():
    with pytest.raises(AssertionError):
        FuturesStitcher({}, "xxx")  # type: ignore


@pytest.mark.parametrize(
    "method,offset,prices",
    [
        ("add", 1, [3, 5, 1, 4, 3]),
        ("add", -1, [1, 3, -1, 2, 1]),
        ("mul", 2, [4, 8, 0, 6, 4]),
        ("mul", 0.5, [1.0, 2.0, 0.0, 1.5, 1.0]),
        (None, 0, [2, 4, 0, 3, 2]),
    ],
)
def test_adjust_only_price_columns(method, offset, prices):
    columns = ["open", "high", "low", "close", "average", "volume", "WAP", "barCount"]
    source = pd.DataFrame([[2, 4, 0, 3, 2, 234, 2.5, 2]], columns=columns)
    expected = pd.DataFrame([[*prices, 234, 2.5, 2]], columns=columns)
    pd.testing.assert_frame_equal(
        FuturesStitcher({}, method).adjust(source, offset), expected
    )


@pytest.mark.parametrize(
    "offsets,roll_day,next_day",
    [
        ({}, datetime(2026, 9, 15), datetime(2026, 9, 10)),
        # Neither Monday boundary should advance over the weekend.
        (
            {"roll_bdays": 4, "roll_margin_bdays": 5},
            datetime(2026, 9, 14),
            datetime(2026, 9, 7),
        ),
        (
            {"roll_bdays": 7, "roll_margin_bdays": 2},
            datetime(2026, 9, 9),
            datetime(2026, 9, 7),
        ),
    ],
)
def test_stitcher_and_live_selector_use_same_roll_dates(offsets, roll_day, next_day):
    sep = ibi.Future("ES", "20260918", conId=1, localSymbol="ESU6")
    dec = ibi.Future("ES", "20261218", conId=2, localSymbol="ESZ6")
    dates = pd.bdate_range("2026-09-01", "2026-09-18")
    history = {
        c: pd.DataFrame({"close": price}, index=dates)
        for c, price in [(sep, 100), (dec, 105)]
    }
    live = FutureSelector.from_details(
        [ibi.ContractDetails(contract=c) for c in history], today=next_day, **offsets
    )
    assert replace(live, today=next_day - timedelta(days=1)).next_contract == sep
    assert live.active_contract == sep
    assert live.next_contract == dec
    before_roll = replace(live, today=roll_day - timedelta(days=1))
    assert before_roll.active_contract == sep and not before_roll.past_contracts
    after_roll = replace(live, today=roll_day)
    assert after_roll.active_contract == dec
    assert [w.contract for w in after_roll.past_contracts] == [sep]
    assert live.nth_contract(0).roll_day == roll_day
    for role, boundary in [(ActiveNext.ACTIVE, roll_day), (ActiveNext.NEXT, next_day)]:
        standalone = FuturesStitcher(history, which_contract=role, **offsets)
        injected = FuturesStitcher(history, selector=live, which_contract=role)
        for series in (standalone, injected):
            record = series.inspect().iloc[0]
            assert (
                record.roll_day,
                record.sync_point,
                record.old_contract,
                record.new_contract,
            ) == (boundary, boundary, "ESU6", "ESZ6")
            assert (series.data.close == 105).all()


@pytest.fixture(scope="module")
def history() -> dict[ibi.Future, pd.DataFrame]:
    data = Path(__file__).parent / "data"
    with (data / "contract_list.pickle").open("rb") as file:
        contracts = pickle.load(file)
    return {
        contract: pd.read_pickle(data / f"df_{contract.localSymbol}.pickle")
        for contract in sorted(contracts, key=lambda c: c.lastTradeDateOrContractMonth)
    }


@pytest.mark.parametrize("method", ["add", "mul", None])
def test_stitched_history_accumulates_only_subsequent_rolls(history, method):
    stitcher = FuturesStitcher(history, method)
    result = stitcher.data
    assert result.index.is_monotonic_increasing and result.index.is_unique
    assert result.index[0] == pd.Timestamp("2023-03-10 05:00", tz="UTC")
    contracts = list(history)
    last = history[contracts[-1]]
    assert result.index[-1] == last.index[-1]
    assert result.close.iloc[-1] == last.close.iloc[-1]

    rolls = stitcher.inspect()
    assert isinstance(rolls, pd.DataFrame)
    assert rolls.sync_point.is_monotonic_increasing
    assert len(rolls) == len(contracts) - 1
    assert list(rolls.old_contract) == [c.localSymbol for c in contracts[:-1]]
    assert list(rolls.new_contract) == [c.localSymbol for c in contracts[1:]]
    for old, new, row in zip(contracts, contracts[1:], rolls.itertuples()):
        assert row.old_close == history[old].at[row.sync_point, "close"]
        assert row.new_close == history[new].at[row.sync_point, "close"]
        if method == "add":
            assert row.offset == row.new_close - row.old_close
        elif method == "mul":
            assert row.offset == row.new_close / row.old_close
        else:
            assert row.offset == 0

    # Sample the first contract and the two immediately before the final expiry.
    for index in (0, len(contracts) - 3, len(contracts) - 2):
        source = history[contracts[index]]
        point = result.index[0] if index == 0 else source.index[len(source) // 2]
        price = source.at[point, "close"]
        offsets = rolls.offset.iloc[index:]
        if method == "add":
            assert result.at[point, "close"] == price + offsets.sum()
        elif method == "mul":
            assert result.at[point, "close"] == price * prod(
                reversed(offsets.to_list())
            )
        else:
            assert result.at[point, "close"] == price


def test_inspect_returns_none_when_no_rolls(history):
    first = next(iter(history))
    assert FuturesStitcher({first: history[first]}).inspect() is None


def test_non_overlapping_raises_warning(history):
    source = dict(history)
    contracts = list(source)
    source[contracts[-3]] = pd.DataFrame(
        {
            "close": [1.0, 2.0],
            "open": [1.0, 2.0],
            "high": [1.0, 2.0],
            "low": [1.0, 2.0],
            "volume": [0.0, 0.0],
            "WAP": [1.0, 2.0],
            "barCount": [0, 0],
        },
        index=pd.DatetimeIndex(["2020-01-01 09:00", "2020-01-01 10:00"], tz="UTC"),
    )
    stitcher = FuturesStitcher(source, "add")
    with pytest.warns(UserWarning, match="NonOverLappingDfsError"):
        _ = stitcher.data


@pytest.fixture
def make_intraday_df():
    def _make(tz=None, start="2024-03-12 09:00", periods=48, freq="1h"):
        index = pd.date_range(start, periods=periods, freq=freq, tz=tz)
        return pd.DataFrame({"close": range(periods)}, index=index)

    return _make


@pytest.fixture
def stitcher_for_sync():
    return FuturesStitcher({})


@pytest.mark.parametrize("tz", [None, "US/Eastern"])
@pytest.mark.parametrize("hour", [11, 14])
def test_intraday_sync_on_previous_business_day(make_intraday_df, tz, hour):
    stitcher = FuturesStitcher({}, roll_hour=hour)
    data = make_intraday_df(tz=tz, start="2024-03-11 09:00")
    sync = stitcher._sync_point(data, data.copy(), datetime(2024, 3, 13))
    assert sync == pd.Timestamp("2024-03-12", tz=tz).replace(hour=hour)


@pytest.mark.parametrize("tz", [None, "US/Eastern", "UTC"])
def test_daily_sync_without_intraday_hour(stitcher_for_sync, tz):
    index = pd.bdate_range("2024-03-10", periods=5, tz=tz)
    data = pd.DataFrame({"close": range(5)}, index=index)
    sync = stitcher_for_sync._sync_point(data, data.copy(), datetime(2024, 3, 12))
    assert sync == pd.Timestamp("2024-03-12", tz=tz)


def test_default_sync_hour_is_eastern_on_utc_bars(make_intraday_df, stitcher_for_sync):
    roll_day = datetime(2024, 3, 13)
    df0 = make_intraday_df(tz="UTC", start="2024-03-12 13:00", periods=3, freq="1h")
    df1 = make_intraday_df(tz="UTC", start="2024-03-12 14:00", periods=5, freq="1h")
    sync = stitcher_for_sync._sync_point(df0, df1, roll_day)
    assert sync == pd.Timestamp("2024-03-12 15:00", tz="UTC")


@pytest.mark.parametrize("tz", [None, "UTC"])
def test_sync_point_non_overlapping_raises(make_intraday_df, stitcher_for_sync, tz):
    df0 = make_intraday_df(tz=tz, start="2024-03-10 09:00", periods=3)
    df1 = make_intraday_df(tz=tz, start="2024-03-13 09:00", periods=3)
    with pytest.raises(NonOverLappingDfsError):
        stitcher_for_sync._sync_point(df0, df1, datetime(2024, 3, 12))


def test_sync_point_present_in_df0_but_not_df1_falls_back(stitcher_for_sync):
    roll_day = datetime(2024, 3, 13)
    # roll_ts = 2024-03-12 11:00 Eastern (roll_day - 1 bday) = 15:00 UTC
    # df0 has 15:00 UTC, df1 skips it; last common point before roll_ts is 14:30
    df0 = pd.DataFrame(
        {"close": range(4)},
        index=pd.DatetimeIndex(
            [
                "2024-03-12 14:30",
                "2024-03-12 15:00",
                "2024-03-12 16:00",
                "2024-03-12 17:00",
            ],
            tz="UTC",
        ),
    )
    df1 = pd.DataFrame(
        {"close": range(4)},
        index=pd.DatetimeIndex(
            [
                "2024-03-12 14:30",
                "2024-03-12 16:00",
                "2024-03-12 17:00",
                "2024-03-12 18:00",
            ],
            tz="UTC",
        ),
    )
    sync = stitcher_for_sync._sync_point(df0, df1, roll_day)
    assert sync == pd.Timestamp("2024-03-12 14:30", tz="UTC")
    assert sync in df0.index
    assert sync in df1.index
