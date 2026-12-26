"""Signal execution with a trend signal and a fixed stop."""

import math
from typing import Any

import ib_insync as ibi
import pandas as pd

from haymaker.enums import ActiveNext
from haymaker.components import (
    BinarySignalProcessor,
    BracketExecutionModel,
    FixedSizeAllocator,
    FixedStop,
    FuturesPandasAggregator,
    HistoricalDataStreamer,
    PandasSignalModel,
    PortfolioWrapper,
    PositionRequest,
    PositionTarget,
    SignalType,
)


class TrendModel(PandasSignalModel):
    """Compare two moving averages and retain the mean bar range for the stop."""

    def df(self, data: pd.DataFrame) -> pd.DataFrame:
        fast = data.close.rolling(20).mean()
        slow = data.close.rolling(50).mean()
        return data.assign(
            signal=(fast > slow).astype(float),
            mean_range=(data.high - data.low).rolling(20).mean(),
        )


class RangeAllocator:
    """Skip entries without a positive range. Always allow a close."""

    def target_for(self, request: PositionRequest) -> PositionTarget | None:
        if request.target_direction:
            mean_range = request.signal.metadata["mean_range"]
            if not math.isfinite(mean_range) or mean_range <= 0:
                return None
        return FixedSizeAllocator(1).target_for(request)


class MinimumDistanceStop(FixedStop):
    """Require at least four ticks between the entry and the stop."""

    def _order(self, params: dict[str, Any]) -> dict[str, Any]:
        params["sl_points"] = max(params["sl_points"], 4 * params["min_tick"])
        return super()._order(params)


contract_spec = ibi.Future("ES", exchange="CME")
signal_key = "trend.es.hourly"
streamer = HistoricalDataStreamer(
    contract_spec,
    durationStr=100,
    barSizeSetting="1 hour",
    whatToShow="TRADES",
    datastore=True,
)
streamer.which_contract = ActiveNext.ACTIVE
frames = FuturesPandasAggregator()
signals = TrendModel(
    signal_key,
    contract_spec,
    SignalType.STATE,
    metadata_fields=["mean_range"],
    persistence=True,
)
execution = BracketExecutionModel(
    signal_key,
    name="trend_es_brackets",
    which_contract=ActiveNext.NEXT,
    stop=MinimumDistanceStop(3, vol_field="mean_range"),
)
strategy = streamer.pipe(
    frames,
    signals,
    BinarySignalProcessor(respect_blocked_direction=True),
    PortfolioWrapper(RangeAllocator()),
    execution,
)
