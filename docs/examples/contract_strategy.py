"""Contract execution for independent stock signals sharing a Portfolio."""

from collections.abc import Iterable

import ib_insync as ibi

from haymaker.base import Atom, Pipe
from haymaker.components import (
    ExecutionRouter,
    ExecutionRule,
    Portfolio,
    PositionTarget,
    RealTimeBarsStreamer,
    SerialTargetExecutionModel,
    Signal,
    SignalCalculation,
    SignalModel,
    SignalType,
    security_type_is,
)


class LatestBar(Atom):
    """Pass only the latest completed bar to the signal model."""

    def onData(self, bars: ibi.RealTimeBarList, *args: object) -> None:
        if bars:
            self.dataEvent.emit(bars[-1])


class UpBar(SignalModel):
    """Request a long position on an up bar and flat otherwise."""

    def calculate_signal(self, data: ibi.RealTimeBar) -> SignalCalculation:
        up = data.close > data.open_
        return SignalCalculation(value=int(up), as_of=data.time)


class StockPortfolio(Portfolio):
    """Allocate two shares per active signal, with one signal per stock."""

    def process(self, signal: Signal) -> Iterable[PositionTarget]:
        if signal.value not in (0, 1):
            raise ValueError("Expected a flat or long STATE signal")
        shares = 2 if signal.value else 0
        yield PositionTarget(contract=signal.contract, target_quantity=shares)


class WholeShares(SerialTargetExecutionModel):
    """Accept only whole-share targets and retain serial execution."""

    def accept(self, target: PositionTarget) -> bool:
        if not target.target_quantity.is_integer():
            raise ValueError("Expected a whole number of shares")
        return super().accept(target)


stocks = {"up.aapl": "AAPL", "up.msft": "MSFT"}
portfolio = StockPortfolio(
    signal_keys=stocks, supported_signal_types={SignalType.STATE}
)
execution = WholeShares(name="stock_targets")
router = ExecutionRouter(
    [ExecutionRule(predicate=security_type_is("STK"), model=execution)]
)
portfolio.connect(router)

strategies: list[Pipe] = []
for signal_key, symbol in stocks.items():
    contract = ibi.Stock(symbol, "SMART", "USD")
    streamer = RealTimeBarsStreamer(contract, "TRADES", useRTH=True)
    signals = UpBar(signal_key, contract, SignalType.STATE)
    strategies.append(streamer.pipe(LatestBar(), signals, portfolio))
