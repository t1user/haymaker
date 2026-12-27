import ib_insync as ibi
import numpy as np
import pandas as pd

from haymaker import indicators
from haymaker.components import (
    BarAggregator,
    BinarySignalProcessor,
    BracketExecutionModel,
    FixedSizeAllocator,
    HistoricalDataStreamer,
    NoFilter,
    PandasSignalModel,
    PortfolioWrapper,
    SignalType,
    TrailingStop,
)


class EMACrossSignalModel(PandasSignalModel):
    def __init__(self, signal_key, contract):
        self.fast_lookback = 12
        self.slow_lookback = 48
        self.atr_lookback = 24
        super().__init__(signal_key, contract, SignalType.STATE)

    def df(self, df: pd.DataFrame) -> pd.DataFrame:
        fast = df["close"].ewm(self.fast_lookback).mean()
        slow = df["close"].ewm(self.slow_lookback).mean()
        return df.assign(
            fast_ema=fast,
            slow_ema=slow,
            signal=np.sign(fast - slow),
            atr=indicators.atr(df, self.atr_lookback),
        )


es_contract = ibi.ContFuture("ES", "CME")

pipe = HistoricalDataStreamer(es_contract, "10 D", "1 hour", "TRADES").pipe(
    BarAggregator(NoFilter()),
    EMACrossSignalModel(
        "ema_cross_ES",
        es_contract,
    ),
    BinarySignalProcessor(),
    PortfolioWrapper(FixedSizeAllocator(1)),
    BracketExecutionModel(
        "ema_cross_ES",
        name="ema_cross_brackets",
        stop=TrailingStop(3, vol_field="atr"),
    ),
)
