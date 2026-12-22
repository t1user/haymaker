from __future__ import annotations

import asyncio
import copy
import itertools
import logging
import math
import operator as op
from collections import deque
from collections.abc import Callable
from datetime import date, datetime
from functools import cached_property
from typing import Any, Awaitable, Literal, cast

import eventkit as ev  # type: ignore
import ib_insync as ibi

from ..async_wrappers import QueueRunner, QueueShutdownPolicy
from ..base import Atom
from .dataframe_aggregators import WrongStreamer
from .streamers import Streamer
from .streamers import HistoricalDataStreamer

log = logging.getLogger(__name__)

_counter = itertools.count().__next__


class BarAggregator(Atom):
    """Backfill and group HistoricalDataStreamer bars.

    Connect ``streamer.pipe(BarAggregator(CountBars(5)), consumer)`` to
    receive grouped bar lists. The aggregator follows the streamer's
    Contract selection at startup. A new workload discards stale queued
    input. Use :meth:`onDataBar` for filter output.

    The aggregator queues incoming ``BarDataList`` snapshots, backfills unseen
    completed bars in order, and emits only current filter output. It is
    structurally compatible with HistoricalDataStreamer. Timer-driven filters
    are not supported because historical backfills do not follow wall-clock
    boundaries.

    Args:
        filter: Count-, tick-count-, volume-, or pass-through bar operation.
        future_adjust_type: ``"add"`` or ``"mul"`` back-adjusts retained
            prices after ACTIVE changes; ``None`` disables adjustment.

    Raises:
        WrongStreamer: If connected to an incompatible built-in Streamer.

    Note:
        Retained futures history may be back-adjusted without an additional
        downstream notification. A roll matches closes at the last accepted
        source timestamp, even when the group still carries its opening date.
    """

    _compatible_with = (HistoricalDataStreamer,)

    def __init__(
        self,
        filter: CountBars | VolumeBars | TickBars | NoFilter,
        future_adjust_type: Literal["add", "mul", None] = "add",
    ) -> None:
        if isinstance(filter, TimeBars):
            raise TypeError(
                "TimeBars cannot be used with BarAggregator historical backfills"
            )
        if future_adjust_type not in ("add", "mul", None):
            raise ValueError("future_adjust_type must be 'add', 'mul', or None")
        Atom.__init__(self)
        self.filter: CountBars | VolumeBars | TickBars | NoFilter = filter
        self.filter.connect(self.onDataBar)
        self.future_adjust_type = future_adjust_type
        # if future needs to be adjusted; set by onContractChanged
        self._future_adjust_flag = False
        # reference point for last bar processed
        self._last_data_point: datetime | date | None = None
        # data queued during long backfills
        self._queue: QueueRunner = QueueRunner(
            self._process_queued,
            f"{self!s}",
            shutdown_policy=QueueShutdownPolicy.DISCARD,
        )
        # used to determine if backfill in progress
        self._backfill_event: asyncio.Event = asyncio.Event()
        # start with cleared state (will not block)
        self._backfill_event.set()

    def validate_source(self, source: Atom) -> None:
        """Reject structurally incompatible upstream streamer classes."""

        if isinstance(source, Streamer) and not isinstance(
            source, self._compatible_with
        ):
            raise WrongStreamer(
                f"Streamer {type(source).__name__} is not compatible with {self!s}"
            )

    def onStart(self, data: Any, source: Atom | None = None) -> Awaitable[None] | None:
        """Synchronize with the upstream streamer and forward startup.

        Args:
            data: Arbitrary mutable startup payload forwarded unchanged.
            source: Immediate upstream Atom. A ``HistoricalDataStreamer`` is
                required for contract synchronization.
        """
        self.sync_with_streamer(cast(Atom, source))
        return super().onStart(data, source)

    def sync_with_streamer(self, streamer: Atom) -> None:
        # sync contract with streamer
        # these 2 properties together ensure that self.contract
        # will be the same as on streamer
        """Adopt the streamer's contract specification and selection role."""
        self.which_contract = streamer.which_contract
        self.contract = streamer.contract_spec

    def onDataBar(self, bars, *args) -> None:
        """Forward the filter's bar list only after backfill.

        If overriding, preserve the backfill check by delegating to the
        base method. Otherwise historical groups can trigger live decisions.
        """
        if self._backfill_event.is_set():
            self.dataEvent.emit(bars)

    def onData(self, data: ibi.BarDataList, *args) -> Awaitable[None]:
        """Queue a completed snapshot behind any outstanding backfill."""
        return self._queue.put((self._workload_generation, data))

    async def _process_queued(self, item: tuple[int, ibi.BarDataList]) -> None:
        generation, data = item
        if generation == self._workload_generation:
            await self._process(data)

    async def _process(self, data_: ibi.BarDataList) -> None:
        """
        Pass correct data to `self.filter`.

        If there is any more new data than the last bar, then it needs
        to be backfilled (the reason may be: 1.  fresh start 2.
        restart).  If after restart contract changed, data we already
        have in the filter needs to be adjusted.  If we have just one
        new data bar (as determined comparing timestamps on the
        available data), it should be just passed to the filter.
        """

        generation = self._workload_generation
        # Guard against empty data
        if len(data_) == 0:
            log.warning(f"{self!s} received empty BarDataList, skipping")
            return

        # anything emitted after flag was set cannot be processed
        # until data in filter adjusted
        if self._future_adjust_flag:
            self.adjust_future(data_)

        last_bar = data_[-1]

        # wait for any ongoing backfill to complete
        await self._backfill_event.wait()
        if generation != self._workload_generation:
            return

        # this is a fresh start
        if len(self.filter.bars) == 0:
            await self.backfill(data_[:-1])

        # this is backfill after restart
        elif self._last_data_point:
            # we already have some data in the filter, we expect to add
            # only last few bars so its faster to iterate backwards to
            # find the new data
            accumulator: deque[ibi.BarData] = deque()
            for index in range(len(data_) - 2, -1, -1):
                bar = data_[index]
                if bar.date > self._last_data_point:
                    accumulator.appendleft(bar)
                else:
                    break

            if len(accumulator) > 0:
                await self.backfill(accumulator)

        if generation != self._workload_generation:
            return
        if self._last_data_point is None or last_bar.date > self._last_data_point:
            # always reflects last bar processed
            self._last_data_point = last_bar.date
            # regular emit of a new datapoint
            self.filter.on_source(last_bar)

    async def backfill(self, bars: deque[ibi.BarData] | list[ibi.BarData]) -> None:
        """Feed prior bars to the filter without emitting historical decisions."""
        try:
            log.debug(
                f"BACKFILL: {self!s} ({len(bars)} bars), "
                f"from: {self._last_data_point} "
                f"to: {bars[-1].date if bars else 'empty'}"
            )
        except Exception:
            pass  # don't let logging kill backfill
        try:
            self._backfill_event.clear()
            stream = ev.Sequence(bars).connect(self.filter)
            await stream.list()
            self._backfill_event.set()
        except Exception:
            # in case of error _backfill_event will stay cleared
            # disabling processing of faulty signals
            # queue will become deadlocked
            log.exception(f"{self!s} error in backfill. Queue frozen, restart system.")
            raise

    @cached_property
    def operator(self) -> Callable[[float, float], float] | None:
        return {"add": op.add, "mul": op.mul, None: None}.get(self.future_adjust_type)

    @cached_property
    def reverse_operator(self) -> Callable[[float, float], float] | None:
        return {"add": op.sub, "mul": op.truediv, None: None}.get(
            self.future_adjust_type
        )

    def adjust_future(self, bars: ibi.BarDataList) -> None:
        """Adjust retained prices at the exact source time of the last close."""

        if not self.filter.bars:
            self._future_adjust_flag = False
            return

        log.warning(f"{self!s} adjusting future.")

        old_bar = self.filter.bars[-1]
        cutoff = (
            old_bar.date
            if isinstance(self.filter, NoFilter)
            else self.filter._close_date
        )
        new_bar: ibi.BarData | None = None
        for bar_ in reversed(bars):
            if bar_.date == cutoff:
                new_bar = bar_
                break
        if new_bar is None:
            raise RuntimeError(
                f"{self!s} failed future adjustment: non-overlapping series."
            )
        reverse_operator = self.reverse_operator
        operator = self.operator
        if reverse_operator is None or operator is None:
            raise RuntimeError(f"{self!s} has no configured futures adjustment")

        value = reverse_operator(new_bar.close, old_bar.close)
        log.warning(
            f"FUTURES ADJUSTMENT | source: {cutoff} | old: {old_bar.close} | new: {new_bar.close} "
            f"| adjustment basis: {value} | operator: {operator}"
        )

        self._last_data_point = cutoff
        for index, bar in enumerate(self.filter.bars):
            if isinstance(self.filter, NoFilter):
                bar = copy.copy(bar)
                self.filter.bars[index] = bar
            for field in ("open", "high", "low", "close"):
                setattr(bar, field, operator(getattr(bar, field), value))
            # An open group still stores a price-volume sum until completion.
            weighted = (
                bar is old_bar
                and not isinstance(self.filter, NoFilter)
                and self.filter._unfinished
                and operator is op.add
            )
            bar.average = operator(
                bar.average, value * bar.volume if weighted else value
            )

        self._future_adjust_flag = False

    def onContractChanged(
        self, old_contract: ibi.Contract, new_contract: ibi.Contract
    ) -> None:
        """Schedule adjustment on the next snapshot. Pending input prevents a switch."""
        if self._queue.qsize() != 0:
            raise RuntimeError(
                f"{self!s} cannot process contract changed because there "
                f"are unprocessed items in the queue."
            )
        self._future_adjust_flag = self.future_adjust_type is not None
        super().onContractChanged(old_contract, new_contract)
        if self._future_adjust_flag:
            log.warning(f"{self!s} will back-adjust data for {old_contract}")

    @cached_property
    def _id(self) -> int:
        return _counter()

    def __str__(self):
        contract_symbol = self.contract.localSymbol if self.contract else "NoContract"
        return (
            f"{self.__class__.__name__}<{contract_symbol}><{self._id}><{self.filter}>"
        )


class CountBars(ev.Op):
    """Group a fixed number of source bars into each output BarDataList.

    Args:
        count: Positive source-bar count per completed output bar.
        source: Optional eventkit source.
        label: Diagnostic name shown in logs and representations.
    """

    __slots__ = ("_count", "bars", "label", "_close_date")

    bars: ibi.BarDataList

    def __init__(self, count: int, source: ev.Event | None = None, *, label: str = ""):
        if count <= 0:
            raise ValueError("count must be positive")
        ev.Op.__init__(self, source)
        self._count = count
        self.bars = ibi.BarDataList()
        self.label = label
        self._close_date: datetime | date | None = None

    @property
    def _unfinished(self) -> bool:
        return bool(self.bars) and self.bars[-1].barCount < self._count

    def on_source(self, new_bar: ibi.BarData, *args) -> None:
        self._close_date = new_bar.date
        if not self.bars or self.bars[-1].barCount == self._count:
            bar = copy.copy(new_bar)
            # Keep price times volume until the threshold is reached.
            bar.average = new_bar.average * new_bar.volume
            bar.barCount = 1
            self.bars.append(bar)
        else:
            bar = self.bars[-1]
            bar.high = max(bar.high, new_bar.high)
            bar.low = min(bar.low, new_bar.low)
            bar.close = new_bar.close
            bar.volume += new_bar.volume
            bar.average += new_bar.average * new_bar.volume
            bar.barCount += 1
        if bar.barCount == self._count:
            bar.average = bar.average / bar.volume if bar.volume else 0.0
            self.bars.updateEvent.emit(self.bars, True)
            self.emit(self.bars)

    def __str__(self) -> str:
        return f"CountBars({self.label})"

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(count={self._count}, "
            f"source={self._source}, label={self.label})"
        )


class VolumeBars(ev.Op):
    """Group source bars until each output reaches a volume threshold.

    Args:
        volume: Positive minimum volume per completed output bar.
        source: Optional eventkit source.
        label: Diagnostic name shown in logs and representations.

    Negative-volume or negative-bar-count source bars are ignored.
    """

    __slots__ = ("_volume", "bars", "label", "_close_date")

    bars: ibi.BarDataList

    def __init__(
        self, volume: int, source: ev.Event | None = None, *, label: str = ""
    ) -> None:
        if volume <= 0:
            raise ValueError("volume must be positive")
        ev.Op.__init__(self, source)
        self._volume = volume
        self.bars = ibi.BarDataList()
        self.label = label
        self._close_date: datetime | date | None = None

    @property
    def _unfinished(self) -> bool:
        return bool(self.bars) and self.bars[-1].volume < self._volume

    def on_source(self, new_bar: ibi.BarData, *args) -> None:
        # filter out faulty bars emitted as first daily bars
        if new_bar.volume < 0 or new_bar.barCount < 0:
            return
        self._close_date = new_bar.date
        if not self.bars or self.bars[-1].volume >= self._volume:
            bar = copy.copy(new_bar)
            bar.average = bar.average * bar.volume
            self.bars.append(bar)
        else:
            bar = self.bars[-1]
            bar.high = max(bar.high, new_bar.high)
            bar.low = min(bar.low, new_bar.low)
            bar.close = new_bar.close
            bar.volume += new_bar.volume
            bar.average += new_bar.average * new_bar.volume
            bar.barCount += new_bar.barCount
        log.log(
            5,
            f"{new_bar.date} --> accumulated volume: "
            f"{bar.volume:6.0f} /{self._volume:6.0f} += {new_bar.volume:5.0f},"
            f" --> {self.label}",
        )
        if bar.volume >= self._volume:
            bar.average = bar.average / bar.volume
            log.log(5, f"New candle for {self.label} -> {self.bars[-1]}")
            self.bars.updateEvent.emit(self.bars, True)
            self.emit(self.bars)

    def __str__(self) -> str:
        return f"VolumeBars({self.label})"

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(volume={self._volume}, "
            f"source={self._source}, label={self.label})"
        )


class TickBars(ev.Op):
    """Group source bars until each output reaches a tick-count threshold.

    Args:
        count: Positive ``barCount`` threshold per output bar.
        source: Optional eventkit source.
        label: Diagnostic name shown in logs and representations.
    """

    __slots__ = ("_count", "bars", "label", "_close_date")

    bars: ibi.BarDataList

    def __init__(
        self, count: int, source: ev.Event | None = None, *, label: str = ""
    ) -> None:
        if count <= 0:
            raise ValueError("count must be positive")
        ev.Op.__init__(self, source)
        self._count = count
        self.bars = ibi.BarDataList()
        self.label = label
        self._close_date: datetime | date | None = None

    @property
    def _unfinished(self) -> bool:
        return bool(self.bars) and self.bars[-1].barCount < self._count

    def on_source(self, new_bar: ibi.BarData, *args) -> None:
        if new_bar.volume < 0 or new_bar.barCount < 0:
            return
        self._close_date = new_bar.date
        if not self.bars or self.bars[-1].barCount >= self._count:
            bar = copy.copy(new_bar)
            bar.average = new_bar.average * new_bar.volume
            self.bars.append(bar)
        else:
            bar = self.bars[-1]
            bar.high = max(bar.high, new_bar.high)
            bar.low = min(bar.low, new_bar.low)
            bar.close = new_bar.close
            bar.volume += new_bar.volume
            bar.average += new_bar.average * new_bar.volume
            bar.barCount += new_bar.barCount
        if bar.barCount >= self._count:
            bar.average = bar.average / bar.volume if bar.volume else 0.0
            self.bars.updateEvent.emit(self.bars, True)
            self.emit(self.bars)

    def __str__(self) -> str:
        return f"TickBars({self.label})"

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(count={self._count}, "
            f"source={self._source}, label={self.label})"
        )


class TimeBars(ev.Op):
    """Aggregate source bars into periods delimited by an eventkit Timer.

    Args:
        timer: Timer whose ticks close the current output period.
        source: Optional eventkit source.
        label: Diagnostic name shown in logs and representations.

    Emits:
        One completed IB ``BarData`` at each timer tick.
    """

    __slots__ = ("_timer", "bars", "_running_price_volume", "label")

    bars: ibi.BarDataList
    _timer: ev.Timer | None

    def __init__(
        self, timer: ev.Timer, source: ev.Event | None = None, *, label: str = ""
    ) -> None:
        ev.Op.__init__(self, source)
        self._timer = timer
        self._timer.connect(self._on_timer, None, self._on_timer_done)
        self.bars = ibi.BarDataList()
        self._running_price_volume = 0.0
        self.label = label

    def on_source(self, new_bar: ibi.BarData, *args) -> None:
        if not self.bars:
            return
        bar = self.bars[-1]
        if math.isnan(bar.open):
            bar.open = new_bar.open
            bar.high = new_bar.high
            bar.low = new_bar.low
        else:
            bar.high = max(bar.high, new_bar.high)
            bar.low = min(bar.low, new_bar.low)
        self._running_price_volume += new_bar.average * new_bar.volume
        bar.close = new_bar.close
        bar.volume += new_bar.volume
        bar.average = (
            self._running_price_volume / bar.volume if bar.volume else new_bar.average
        )
        bar.barCount += new_bar.barCount

        self.bars.updateEvent.emit(self.bars, False)

    def _on_timer(self, time) -> None:
        if self.bars:
            bar = self.bars[-1]
            if math.isnan(bar.close) and len(self.bars) > 1:
                bar.open = bar.high = bar.low = bar.close = self.bars[-2].close
                bar.average = bar.close
            self.bars.updateEvent.emit(self.bars, True)
            self.emit(bar)
        self._running_price_volume = 0.0
        self.bars.append(
            ibi.BarData(
                date=time,
                open=math.nan,
                high=math.nan,
                low=math.nan,
                close=math.nan,
            )
        )

    def _on_timer_done(self, timer) -> None:
        self._timer = None
        self.set_done()

    def __str__(self) -> str:
        return f"TimeBars({self.label})"

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(timer={self._timer}, "
            f"source={self._source}, label={self.label})"
        )


class NoFilter(ev.Op):
    """Retain every source bar and emit the updated BarDataList unchanged.

    Args:
        source: Optional eventkit source.
        label: Diagnostic name shown in logs and representations.
    """

    __slots__ = ("bars", "label")

    bars: ibi.BarDataList

    def __init__(self, source: ev.Event | None = None, *, label: str = "") -> None:
        ev.Op.__init__(self, source)
        self.bars = ibi.BarDataList()
        self.label = label

    def on_source(self, new_bar: ibi.BarData, *args) -> None:
        self.bars.append(new_bar)
        log.log(5, f"New candle for {self.label} -> {self.bars[-1]}")
        self.bars.updateEvent.emit(self.bars, True)
        self.emit(self.bars)

    def __str__(self) -> str:
        return f"NoFilter({self.label})"

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(source={self._source}, label={self.label})"


__all__ = [
    "BarAggregator",
    "CountBars",
    "NoFilter",
    "TickBars",
    "TimeBars",
    "VolumeBars",
]
