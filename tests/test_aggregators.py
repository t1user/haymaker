import asyncio
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock, patch

import eventkit as ev  # type: ignore
import ib_insync as ibi
import pytest
from helpers import wait_for_condition
from sample_barDataList import sample_barDataList

from haymaker.components.aggregators import (
    BarAggregator,
    CountBars,
    NoFilter,
    TickBars,
    TimeBars,
    VolumeBars,
    WrongStreamer,
)
from haymaker.base import Atom as BaseAtom
from haymaker.base import Pipe
from haymaker.components.streamers import HistoricalDataStreamer, MktDataStreamer


@pytest.mark.parametrize("bar_filter", [CountBars(2), VolumeBars(20)])
def test_grouping_filter_does_not_mutate_shared_source_bars(bar_filter):
    """Grouping filters must not modify bars shared with other consumers."""
    first = ibi.BarData(
        open=100,
        high=102,
        low=99,
        close=101,
        volume=10,
        average=100.5,
        barCount=4,
    )
    second = ibi.BarData(
        open=101,
        high=103,
        low=100,
        close=102,
        volume=10,
        average=101.5,
        barCount=5,
    )
    expected_first = replace(first)
    expected_second = replace(second)

    bar_filter.on_source(first)
    bar_filter.on_source(second)

    assert first == expected_first
    assert second == expected_second
    assert bar_filter.bars[0] is not first


def test_CountBars_calculates_volume_weighted_average():
    bar_filter = CountBars(2)

    bar_filter.on_source(
        ibi.BarData(open=100, high=101, low=99, close=100, volume=10, average=100)
    )
    bar_filter.on_source(
        ibi.BarData(open=200, high=201, low=199, close=200, volume=30, average=200)
    )

    assert bar_filter.bars[-1].average == 175


def test_TickBars_handles_threshold_overshoot_without_mutating_source():
    bar_filter = TickBars(5)
    output = Mock()
    bar_filter.connect(output)
    first = ibi.BarData(
        open=100,
        high=101,
        low=99,
        close=100,
        volume=10,
        average=100,
        barCount=3,
    )
    second = ibi.BarData(
        open=200,
        high=201,
        low=199,
        close=200,
        volume=30,
        average=200,
        barCount=3,
    )
    expected_first = replace(first)
    expected_second = replace(second)

    bar_filter.on_source(first)
    bar_filter.on_source(second)

    assert first == expected_first
    assert second == expected_second
    assert bar_filter.bars[-1].barCount == 6
    assert bar_filter.bars[-1].average == 175
    output.assert_called_once_with(bar_filter.bars)


def test_TimeBars_aggregates_periods_without_mutating_source():
    timer = ev.Event("timer")
    bar_filter = TimeBars(timer)
    output = Mock()
    bar_filter.connect(output)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    first = ibi.BarData(
        date=start,
        open=100,
        high=101,
        low=99,
        close=100,
        volume=10,
        average=100,
        barCount=2,
    )
    second = ibi.BarData(
        date=start + timedelta(seconds=30),
        open=200,
        high=201,
        low=199,
        close=200,
        volume=30,
        average=200,
        barCount=4,
    )
    third = ibi.BarData(
        date=start + timedelta(minutes=1),
        open=300,
        high=301,
        low=299,
        close=300,
        volume=20,
        average=300,
        barCount=5,
    )
    expected = [replace(bar) for bar in (first, second, third)]

    timer.emit(start)
    bar_filter.on_source(first)
    bar_filter.on_source(second)
    timer.emit(start + timedelta(minutes=1))
    bar_filter.on_source(third)
    timer.emit(start + timedelta(minutes=2))

    assert [first, second, third] == expected
    assert bar_filter.bars[0].open == 100
    assert bar_filter.bars[0].high == 201
    assert bar_filter.bars[0].low == 99
    assert bar_filter.bars[0].close == 200
    assert bar_filter.bars[0].volume == 40
    assert bar_filter.bars[0].average == 175
    assert bar_filter.bars[0].barCount == 6
    assert bar_filter.bars[1].average == 300
    assert output.call_count == 2


@pytest.mark.parametrize(
    ("filter_type", "threshold"),
    [(CountBars, 0), (VolumeBars, -1), (TickBars, 0)],
)
def test_grouping_filters_require_positive_threshold(filter_type, threshold):
    with pytest.raises(ValueError, match="must be positive"):
        filter_type(threshold)


def test_BarAggregator_rejects_TimeBars():
    with pytest.raises(TypeError, match="historical backfills"):
        BarAggregator(TimeBars(ev.Timer(60)))


def test_BarAggregator_rejects_unknown_future_adjustment():
    with pytest.raises(ValueError, match="future_adjust_type"):
        BarAggregator(NoFilter(), future_adjust_type="invalid")  # type: ignore[arg-type]


def test_onStart_receives_streamer(Atom):
    contract_spec = ibi.Future("NQ", exchange="CME")
    streamer = HistoricalDataStreamer(
        contract=contract_spec,
        durationStr="1D",
        barSizeSetting="30 secs",
        whatToShow="TRADES",
    )

    aggregator = BarAggregator(NoFilter())

    streamer += aggregator
    with patch.object(aggregator, "sync_with_streamer") as mock_sync_with_streamer:
        streamer.onStart({})
        mock_sync_with_streamer.assert_called_once()
        mock_sync_with_streamer.assert_called_with(streamer)


def test_onStart_accepts_atom_interface(Atom):
    """BarAggregator accepts arbitrary data and the named source argument."""
    streamer = HistoricalDataStreamer(
        contract=ibi.Future("NQ", exchange="CME"),
        durationStr="1D",
        barSizeSetting="30 secs",
        whatToShow="TRADES",
    )
    aggregator = BarAggregator(NoFilter())
    data = []

    with (
        patch.object(aggregator, "sync_with_streamer") as sync,
        patch.object(BaseAtom, "onStart", autospec=True) as parent_on_start,
    ):
        aggregator.onStart(data, source=streamer)

    sync.assert_called_once_with(streamer)
    parent_on_start.assert_called_once_with(aggregator, data, streamer)


def test_onStart_works_as_part_of_Pipe(Atom):
    contract_spec = ibi.Future("NQ", exchange="CME")
    streamer = HistoricalDataStreamer(
        contract=contract_spec,
        durationStr="1D",
        barSizeSetting="30 secs",
        whatToShow="TRADES",
    )
    aggregator = BarAggregator(NoFilter())

    streaming_pipe = Pipe(streamer, aggregator)

    class SourceAtom(BaseAtom):
        pass

    source_atom = SourceAtom()

    source_atom += streaming_pipe

    with patch.object(aggregator, "sync_with_streamer") as mock_sync_with_streamer:
        source_atom.onStart({})
        mock_sync_with_streamer.assert_called_once()
        mock_sync_with_streamer.assert_called_with(streamer)


def test_HistoricalDataStreamerAccepted(Atom):
    contract_spec = ibi.Future("NQ", exchange="CME")
    streamer = HistoricalDataStreamer(
        contract=contract_spec,
        durationStr="1D",
        barSizeSetting="30 secs",
        whatToShow="TRADES",
    )

    aggregator = BarAggregator(NoFilter())
    # test if no error raised
    assert aggregator.validate_source(streamer) is None


def test_wrong_streamer_fails(Atom):
    contract_spec = ibi.Future("NQ", exchange="CME")
    streamer = MktDataStreamer(contract=contract_spec, tickList="212")
    aggregator = BarAggregator(NoFilter())
    with pytest.raises(WrongStreamer):
        aggregator.validate_source(streamer)


@pytest.fixture
def source_aggregator_output():
    """
    It's a setup that allows to emit either `startEvent` or
    `dataEvent` on `source` and then check whatever Aggregator emitted
    on `output`.  Output properties: `onStart_data` and `onData_data`
    have whatever `onStart` and `onData` methods recieved.
    """

    class SourceAtom(BaseAtom):
        pass

    class OutputAtom(BaseAtom):

        def __init__(self):
            self.reset_data()
            super().__init__()

        def onStart(self, data, *args):
            self.onStart_data = data
            self.onStart_counter += 1

        def onData(self, data, *args):
            self.onData_data = data
            self.onData_counter += 1

        def reset_data(self):
            self.onStart_data = None
            self.onData_data = None
            self.onStart_counter = 0
            self.onData_counter = 0

    # using NoFilter ensures that we return the same data as supplied
    # actual filter would be a layer of complication here
    aggregator = BarAggregator(NoFilter(), future_adjust_type="add")
    source = SourceAtom()
    output = OutputAtom()

    source.pipe(aggregator, output)
    return source, aggregator, output


def test_BarAggregator_passes_onStart_signal(source_aggregator_output, Atom):
    _, aggregator, output = source_aggregator_output

    streamer = HistoricalDataStreamer(
        ibi.Future(symbol="ES", exchange="CME"), 1000, "1 min", "TRADES"
    )
    streamer += aggregator

    streamer.onStart({"test_data": True})

    assert output.onStart_data.get("test_data")


@pytest.mark.asyncio
async def test_BarAggregator__filter_empty(
    source_aggregator_output,
):
    source, aggregator, output = source_aggregator_output
    source.dataEvent.emit(sample_barDataList)

    await wait_for_condition(lambda: output.onData_data)
    assert len(output.onData_data) == len(sample_barDataList)
    for left, right in zip(output.onData_data, sample_barDataList):
        assert left == right
    assert output.onData_counter == 1


@pytest.mark.asyncio
async def test_BarAggregator__filter_not_empty_one_extra_bar(source_aggregator_output):
    source, aggregator, output = source_aggregator_output

    first_batch = sample_barDataList[:-1]

    source.dataEvent.emit(first_batch)
    await wait_for_condition(lambda: output.onData_data)

    # reset after first emit
    output.reset_data()

    # same as previous plus one extra bar
    # so only the last bar should end up in the filter
    source.dataEvent.emit(sample_barDataList)

    await wait_for_condition(lambda: output.onData_data)

    assert output.onData_counter == 1
    assert len(output.onData_data) == len(sample_barDataList)
    for left, right in zip(output.onData_data, sample_barDataList):
        assert left == right


@pytest.mark.asyncio
async def test_BarAggregator__filter_not_empty_batch_of_bars_after_restart(
    source_aggregator_output,
):
    source, aggregator, output = source_aggregator_output
    first_batch, _ = sample_barDataList[:-5], sample_barDataList[-5:]
    source.dataEvent.emit(first_batch)
    await wait_for_condition(lambda: output.onData_data)

    # reset after first emit
    output.reset_data()
    source.dataEvent.emit(sample_barDataList)
    await wait_for_condition(lambda: output.onData_data)

    assert len(output.onData_data) == len(sample_barDataList)
    for left, right in zip(output.onData_data, sample_barDataList):
        assert left == right
    assert output.onData_counter == 1


@pytest.mark.asyncio
async def test_BarAggregator__of_bars_after_restart__adjustment_required(
    source_aggregator_output,
):
    source, aggregator, output = source_aggregator_output

    adj = 5
    adjusted = ibi.BarDataList(
        [
            ibi.BarData(
                bar.date,
                bar.open + adj,
                bar.high + adj,
                bar.low + adj,
                bar.close + adj,
                bar.volume,
                bar.average + adj,
                bar.barCount,
            )
            for bar in sample_barDataList
        ]
    )

    first_batch, _ = sample_barDataList[:-5], sample_barDataList[-5:]
    # _, last_batch = adjusted[:-5], adjusted[-5:]

    source.dataEvent.emit(first_batch)
    await wait_for_condition(lambda: output.onData_data)

    # reset after first emit
    output.reset_data()

    # this should trigger adjustment
    aggregator.onContractChanged(ibi.Future(conId=5), ibi.Future(conId=6))

    adjusted_no_last_point = adjusted[:-1]
    source.dataEvent.emit(adjusted_no_last_point)
    await wait_for_condition(lambda: output.onData_data)

    assert len(output.onData_data) == len(adjusted_no_last_point)
    for left, right in zip(output.onData_data, adjusted_no_last_point):
        assert left == right
    assert output.onData_counter == 1

    # test that subsequent emits will not adjust
    output.reset_data()
    source.dataEvent.emit(adjusted)
    await wait_for_condition(lambda: output.onData_data)

    assert len(output.onData_data) == len(adjusted)
    for left, right in zip(output.onData_data, adjusted):
        assert left == right
    assert output.onData_counter == 1


@pytest.mark.asyncio
async def test_BarAggregator_disabled_future_adjustment_survives_contract_change(
    source_aggregator_output,
):
    source, aggregator, output = source_aggregator_output
    aggregator.future_adjust_type = None

    source.dataEvent.emit(sample_barDataList[:-1])
    await wait_for_condition(lambda: output.onData_counter)
    output.reset_data()

    aggregator.onContractChanged(ibi.Future(conId=5), ibi.Future(conId=6))
    source.dataEvent.emit(sample_barDataList)
    await wait_for_condition(lambda: output.onData_counter)

    assert aggregator._future_adjust_flag is False
    assert output.onData_counter == 1


@pytest.mark.asyncio
async def test_BarAggregator__of_bars_after_restart__adjustment_required_multiplication(
    source_aggregator_output,
):
    source, aggregator, output = source_aggregator_output

    aggregator.future_adjust_type = "mul"

    adj = 1.01
    adjusted = ibi.BarDataList(
        [
            ibi.BarData(
                bar.date,
                bar.open * adj,
                bar.high * adj,
                bar.low * adj,
                bar.close * adj,
                bar.volume,
                bar.average * adj,
                bar.barCount,
            )
            for bar in sample_barDataList
        ]
    )

    first_batch, _ = sample_barDataList[:-5], sample_barDataList[-5:]
    # _, last_batch = adjusted[:-5], adjusted[-5:]

    source.dataEvent.emit(first_batch)
    await wait_for_condition(lambda: output.onData_data)

    # reset after first emit
    output.reset_data()

    # this should trigger adjustment
    aggregator.onContractChanged(ibi.Future(conId=5), ibi.Future(conId=6))

    adjusted_no_last_point = adjusted[:-1]
    source.dataEvent.emit(adjusted_no_last_point)
    await wait_for_condition(lambda: output.onData_data)

    assert len(output.onData_data) == len(adjusted_no_last_point)
    for left, right in zip(output.onData_data, adjusted_no_last_point):
        assert left == right
    assert output.onData_counter == 1

    # test that subsequent emits will not adjust
    output.reset_data()
    source.dataEvent.emit(adjusted)
    await wait_for_condition(lambda: output.onData_data)

    assert len(output.onData_data) == len(adjusted)
    for left, right in zip(output.onData_data, adjusted):
        assert left == right
    assert output.onData_counter == 1


@pytest.mark.asyncio
async def test_BarAggregator_runs_backfill_if_run_first_time(source_aggregator_output):
    source, aggregator, output = source_aggregator_output

    with patch.object(aggregator, "backfill", new_callable=AsyncMock) as mock_backfill:
        source.dataEvent.emit(sample_barDataList)
        # wait for result then check if backfill was called
        await wait_for_condition(lambda: output.onData_counter)
        mock_backfill.assert_called_once()
        call_args = mock_backfill.call_args[0][0]
        # last datapoint is not being backfilled, it will be added subsequently
        assert list(call_args) == sample_barDataList[:-1]


@pytest.mark.asyncio
async def test_BarAggregator_backfill_not_run_if_not_necessary(
    source_aggregator_output,
):
    source, aggregator, output = source_aggregator_output
    first_batch, last_point = sample_barDataList[:-1], sample_barDataList[-1]
    source.dataEvent.emit(first_batch)
    await wait_for_condition(lambda: output.onData_data)

    with patch.object(aggregator, "backfill", new_callable=AsyncMock) as mock_backfill:
        output.reset_data()
        source.dataEvent.emit(last_point)
        await wait_for_condition(lambda: output.onData_data)
        mock_backfill.assert_not_called()


@pytest.mark.asyncio
async def test_BarAggregator_data_queued_during_backfill(source_aggregator_output):
    source, aggregator, output = source_aggregator_output

    print(f"{len(sample_barDataList)=}, last: {sample_barDataList[-1].date}")
    first_batch = sample_barDataList[:-5]
    with patch.object(
        aggregator, "backfill", wraps=aggregator.backfill
    ) as mock_backfill:

        # this will result with data being emitted before backfill is done
        source.dataEvent.emit(first_batch)
        for i in range(4, 0, -1):
            source.dataEvent.emit(sample_barDataList[:-i])
        source.dataEvent.emit(sample_barDataList)

        # 6 datapoints fed into aggregator
        await wait_for_condition(lambda: output.onData_counter == 6, timeout=1)
        print(output.onData_counter)
        # make sure we have correct data
        for should_be, is_ in zip(sample_barDataList, output.onData_data):
            assert should_be == is_

        # make sure we didn't backfill more than once
        assert mock_backfill.call_count == 1

        # make sure we backfilled with correct data
        # we don't backfill last bar
        mock_backfill.assert_called_once_with(first_batch[:-1])

        # make sure no additional emits from aggregator happened
        assert output.onData_counter == 6


@pytest.mark.asyncio
async def test_BarAggregator_no_duplicate_data_processed(source_aggregator_output):
    """
    If the same data is being re-emitted, we shouldn't send the same
    datapoint to the filter more than once.
    """
    source, aggregator, output = source_aggregator_output

    source.dataEvent.emit(sample_barDataList)
    source.dataEvent.emit(sample_barDataList)
    source.dataEvent.emit(sample_barDataList)

    # make sure all 3 emits were processed
    await wait_for_condition(lambda: output.onData_counter, timeout=1)
    await asyncio.sleep(0)

    assert len(output.onData_data) == len(sample_barDataList)
    assert len(aggregator.filter.bars) == len(sample_barDataList)

    for left, right in zip(output.onData_data, sample_barDataList):
        assert left == right

    # double check that the filter has what it's supposed to have
    for left, right in zip(aggregator.filter.bars, sample_barDataList):
        assert left == right


@pytest.mark.asyncio
async def test_BarAggregator_queued_items_strict_fifo_order():
    """
    Test that items queued during backfill are processed in strict FIFO order
    """

    class SourceAtom(BaseAtom):
        pass

    class OutputAtom(BaseAtom):

        def __init__(self):
            self.reset_data()
            super().__init__()

        def onStart(self, data, *args):
            self.onStart_data = data
            self.onStart_counter += 1

        def onData(self, data, *args):
            self.onData_data.append(data.copy())
            self.onData_counter += 1

        def reset_data(self):
            self.onStart_data = None
            self.onData_data = []
            self.onStart_counter = 0
            self.onData_counter = 0

    # using NoFilter ensures that we return the same data as supplied
    # actual filter would be a layer of complication here
    aggregator = BarAggregator(NoFilter(), future_adjust_type="add")
    source = SourceAtom()
    output = OutputAtom()

    source.pipe(aggregator, output)

    # Create batches with distinct non-overlapping timestamps
    batch1 = sample_barDataList[:3]
    batch2 = sample_barDataList[3:6]
    batch3 = sample_barDataList[6:9]

    async def slow_backfill(*args, **kwargs):
        # Simulate slow backfill to ensure queuing happens
        await asyncio.sleep(0.05)
        return await original_backfill(*args, **kwargs)

    original_backfill = aggregator.backfill

    with patch.object(aggregator, "backfill", side_effect=slow_backfill):
        # Emit batches in rapid succession
        source.dataEvent.emit(batch1)
        await asyncio.sleep(0.01)  # Let backfill start
        source.dataEvent.emit(batch2)
        source.dataEvent.emit(batch3)

        # Wait for all to process
        await wait_for_condition(lambda: output.onData_counter == 3, timeout=1)

    output_d = output.onData_data
    received_batch1 = output_d[0]
    received_batch2 = output_d[1]
    received_batch3 = output_d[2]

    # Verify processing happened in order: batch1, batch2, batch3
    assert len(output_d) == 3
    assert received_batch1[-1].date == batch1[-1].date
    assert received_batch2[-1].date == batch2[-1].date
    assert received_batch3[-1].date == batch3[-1].date


# =======================================================================
# LLM generated tests from here on
# =======================================================================


@pytest.mark.asyncio
async def test_BarAggregator_worker_halts_after_max_failures(
    source_aggregator_output,
):
    """
    Test that the worker stays alive for transient errors but halts
    after exceeding max_failures.
    """
    source, aggregator, output = source_aggregator_output

    # Configure threshold
    aggregator._queue.max_failures = 2

    crash_count = 0

    async def crashing_process(*args, **kwargs):
        nonlocal crash_count
        crash_count += 1
        raise RuntimeError("Simulated crash")

    # 1. First Crash: Worker should stay alive
    # Patch the reference inside the queue runner, not the aggregator
    with patch.object(
        aggregator._queue, "processing_func", side_effect=crashing_process
    ):
        source.dataEvent.emit(sample_barDataList[:1])

        # Give the loop a moment to pull from the queue and execute the mock
        await asyncio.sleep(0.1)

        assert crash_count == 1
        assert not aggregator._queue._worker_task.done()

        # 2. Second Crash: Worker should hit threshold and halt
        source.dataEvent.emit(sample_barDataList[1:2])
        await asyncio.sleep(0.1)

        assert crash_count == 2
        assert (
            aggregator._queue._worker_task.done()
        ), "Worker should halt after 2nd crash"

    # 3. Verify Reconstruction on new data
    # Now that the task is done, the NEXT put should trigger a start()
    # We need to restore a working process function first
    async def working_process(data):
        output.onData_counter += 1

    with patch.object(aggregator, "_process", side_effect=working_process):
        source.dataEvent.emit(sample_barDataList[2:3])

        # This await is key: put() happens, then the new worker processes
        await wait_for_condition(lambda: output.onData_counter > 0, timeout=1)

        assert output.onData_counter == 1
        assert (
            not aggregator._queue._worker_task.done()
        ), "Worker should have been recreated"


@pytest.mark.asyncio
async def test_BarAggregator_concurrent_backfills_blocked(source_aggregator_output):
    """
    Test that if two items are in queue, second waits for first backfill to complete
    """
    source, aggregator, output = source_aggregator_output

    backfill_call_times = []

    async def tracked_backfill(*args, **kwargs):
        backfill_call_times.append(asyncio.get_running_loop().time())
        await asyncio.sleep(0.05)  # Simulate slow backfill
        return await original_backfill(*args, **kwargs)

    original_backfill = aggregator.backfill

    with patch.object(aggregator, "backfill", side_effect=tracked_backfill):
        # Emit two batches that both trigger backfill
        source.dataEvent.emit(sample_barDataList[:5])
        source.dataEvent.emit(sample_barDataList)

        await wait_for_condition(lambda: output.onData_counter == 2, timeout=1)

    # Verify backfills happened sequentially, not concurrently
    assert len(backfill_call_times) == 2
    # Second backfill should start after first completes (0.05s delay)
    time_gap = backfill_call_times[1] - backfill_call_times[0]
    assert time_gap >= 0.04  # Allow small timing variance


@pytest.mark.asyncio
async def test_BarAggregator_single_bar_data(source_aggregator_output):
    """
    Test edge case where data_ has only one bar (data[:-1] would be empty)
    """
    source, aggregator, output = source_aggregator_output

    single_bar = ibi.BarDataList([sample_barDataList[0]])
    source.dataEvent.emit(single_bar)

    await wait_for_condition(lambda: output.onData_counter, timeout=1)

    # Should still work - backfills empty list, then emits the single bar
    assert output.onData_counter == 1
    assert len(output.onData_data) == 1
    assert output.onData_data[0] == sample_barDataList[0]


@pytest.mark.asyncio
async def test_BarAggregator_single_bar_data_after_initialization(
    source_aggregator_output,
):
    source, aggregator, output = source_aggregator_output
    first = ibi.BarDataList([sample_barDataList[0]])
    second = ibi.BarDataList([sample_barDataList[1]])

    source.dataEvent.emit(first)
    await wait_for_condition(lambda: output.onData_counter)
    output.reset_data()
    source.dataEvent.emit(second)
    await wait_for_condition(lambda: output.onData_counter)

    assert output.onData_counter == 1
    assert aggregator.filter.bars[-1] == second[-1]


@pytest.mark.asyncio
async def test_BarAggregator_empty_barDataList(source_aggregator_output):
    """
    Test edge case where empty BarDataList is emitted
    """
    source, aggregator, output = source_aggregator_output

    empty_bars = ibi.BarDataList([])
    source.dataEvent.emit(empty_bars)

    # Should handle gracefully and not crash
    await asyncio.sleep(0.1)

    # Worker task should still be running (not crashed)
    assert aggregator._queue._worker_task is not None
    assert not aggregator._queue._worker_task.done()

    # No data should have been emitted
    assert output.onData_counter == 0


@pytest.mark.asyncio
async def test_BarAggregator_out_of_order_bars_rejected(source_aggregator_output):
    """
    Test that bars arriving out of chronological order are rejected
    """
    source, aggregator, output = source_aggregator_output

    # Process normal sequence first
    source.dataEvent.emit(sample_barDataList)
    await wait_for_condition(lambda: output.onData_counter, timeout=1)

    initial_filter_length = len(aggregator.filter.bars)
    output.reset_data()

    # Try to emit an older bar
    old_bars = sample_barDataList[:-3]
    source.dataEvent.emit(old_bars)
    await asyncio.sleep(0)

    # Should not emit or add to filter
    assert output.onData_counter == 0
    assert output.onData_data is None
    assert len(aggregator.filter.bars) == initial_filter_length


@pytest.mark.asyncio
async def test_BarAggregator_duplicate_bar_rejected(source_aggregator_output):
    """
    Test that duplicate bars (same timestamp) are not processed twice
    """
    source, aggregator, output = source_aggregator_output

    source.dataEvent.emit(sample_barDataList)
    await wait_for_condition(lambda: output.onData_counter, timeout=1)

    initial_filter_length = len(aggregator.filter.bars)
    last_bar_date = aggregator._last_data_point
    output.reset_data()

    # Emit the same bars again
    duplicate = sample_barDataList
    source.dataEvent.emit(duplicate)
    await asyncio.sleep(0)

    # Should not emit or add to filter
    assert output.onData_counter == 0
    assert output.onData_data is None
    assert len(aggregator.filter.bars) == initial_filter_length
    assert aggregator._last_data_point == last_bar_date


@pytest.mark.asyncio
async def test_BarAggregator_backfill_sets_event_on_success(source_aggregator_output):
    """
    Test that backfill properly sets event on successful completion
    """
    source, aggregator, output = source_aggregator_output

    # Initially event should be set
    assert aggregator._backfill_event.is_set()

    source.dataEvent.emit(sample_barDataList)

    # During/immediately after emit, event may be cleared
    await asyncio.sleep(0.01)

    # Wait for processing to complete
    await wait_for_condition(lambda: output.onData_counter, timeout=1)

    # After successful backfill, event should be set again
    assert aggregator._backfill_event.is_set()


@pytest.mark.asyncio
async def test_BarAggregator_multiple_bars_same_timestamp_batch(
    source_aggregator_output,
):
    """
    Test handling of a batch where multiple bars have the same
    timestamp (data quality issue)
    """
    source, aggregator, output = source_aggregator_output

    # Create a batch with duplicate timestamps
    duplicate_timestamp_batch = ibi.BarDataList(
        [
            sample_barDataList[0],
            sample_barDataList[1],
            sample_barDataList[1],  # Duplicate
            sample_barDataList[2],
        ]
    )

    source.dataEvent.emit(duplicate_timestamp_batch)
    await wait_for_condition(lambda: output.onData_counter, timeout=1)

    # Should process without crashing
    # Behavior depends on filter implementation (NoFilter passes everything through)
    assert output.onData_counter == 1
    assert len(output.onData_data) == len(duplicate_timestamp_batch)


def source_bar(when, price, volume=1):
    return ibi.BarData(when, price, price, price, price, volume, price, 1)


@pytest.mark.parametrize(
    "factory",
    [NoFilter, lambda: VolumeBars(10), lambda: TickBars(2), lambda: CountBars(2)],
)
async def test_adjustment_uses_accepted_close(factory):
    start = datetime(2026, 12, 14, 16, 31, tzinfo=timezone.utc)
    cutoff = datetime(2026, 12, 15, 1, 36, 30, tzinfo=timezone.utc)
    old = ibi.BarDataList([source_bar(start, 25422), source_bar(cutoff, 25211)])
    new = ibi.BarDataList([source_bar(start, 25639), source_bar(cutoff, 25480)])
    agg = BarAggregator(factory())
    await agg._process(old)
    with pytest.raises(RuntimeError, match="non-overlapping"):
        agg.adjust_future(new[:1])
    assert agg.filter.bars[0].open == 25422
    agg.onContractChanged(ibi.Future(conId=1), ibi.Future(conId=2))
    await agg._process(new)
    await agg._process(new)
    assert agg.filter.bars[0].date == start
    assert agg.filter.bars[0].open == 25691
    assert agg.filter.bars[-1].close == 25480
    assert old[0].open == 25422 and old[-1].close == 25211


@pytest.mark.parametrize("factory", [VolumeBars, TickBars])
async def test_rejected_tail_does_not_skip_new_contract(factory):
    start = datetime.now(timezone.utc)
    times = [start + timedelta(seconds=30 * i) for i in range(3)]
    agg = BarAggregator(factory(3), "mul")
    await agg._process(
        ibi.BarDataList(
            [
                source_bar(times[0], 100),
                source_bar(times[1], 110),
                source_bar(times[2], 120, -1),
            ]
        )
    )
    agg.onContractChanged(ibi.Future(conId=1), ibi.Future(conId=2))
    new = ibi.BarDataList(
        [
            source_bar(times[0], 105),
            source_bar(times[1], 220),
            source_bar(times[2], 225),
        ]
    )
    await agg._process(new)
    await agg._process(new)
    (bar,) = agg.filter.bars
    assert (bar.open, bar.close, bar.volume) == (200, 225, 3)


@pytest.mark.parametrize(
    "factory", [lambda: CountBars(3), lambda: VolumeBars(10), lambda: TickBars(3)]
)
@pytest.mark.parametrize(
    "kind,value,first_volume",
    [("add", 10, 2), ("add", -10, 2), ("mul", 2, 2), ("add", 10, 0)],
)
async def test_adjust_unfinished_weighted_average(factory, kind, value, first_volume):
    agg = BarAggregator(factory(), kind)
    t = datetime.now(timezone.utc)
    old = ibi.BarDataList(
        [
            source_bar(t, 100, first_volume),
            source_bar(t + timedelta(seconds=30), 110, 3),
        ]
    )
    await agg._process(old)
    reference = factory()
    for bar in old:
        price = bar.close + value if kind == "add" else bar.close * value
        reference.on_source(source_bar(bar.date, price, bar.volume))
    new = source_bar(old[-1].date, price)
    agg.adjust_future(ibi.BarDataList([new]))
    assert agg.filter.bars[-1].average == reference.bars[-1].average
    last = source_bar(t + timedelta(seconds=60), 120, 7 - first_volume)
    await agg._process(ibi.BarDataList([new, last]))
    reference.on_source(last)
    assert agg.filter.bars[-1] == reference.bars[-1]
    if first_volume == 2 and kind == "add" and value == 10:
        assert agg.filter.bars[-1].average == 118


async def test_completed_and_unfinished_bars_across_two_rolls():
    agg = BarAggregator(VolumeBars(5))
    t = datetime.now(timezone.utc)
    await agg._process(
        ibi.BarDataList(
            [source_bar(t, 100, 6), source_bar(t + timedelta(seconds=30), 110, 2)]
        )
    )
    for close in (120, 115):
        agg.adjust_future(
            ibi.BarDataList([source_bar(t + timedelta(seconds=30), close)])
        )
        assert agg.filter.bars[0].average == close - 10
        assert agg.filter.bars[1].average == 2 * close
    agg.filter.on_source(source_bar(t + timedelta(seconds=60), 125, 3))
    assert agg.filter.bars[1].average == 121
