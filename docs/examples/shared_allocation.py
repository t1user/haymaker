"""Combine scalar STATE contributions in automatic contract execution."""

from collections.abc import Iterable

from haymaker.components import (
    Portfolio,
    PortfolioStateMixin,
    PositionTarget,
    Signal,
    SignalPair,
    SignalType,
)


class SharedAllocation(PortfolioStateMixin, Portfolio):
    """Replace each signal's contribution on arrival and target the sum."""

    portfolio_key = "shared_allocation"

    def __init__(self) -> None:
        super().__init__(supported_signal_types={SignalType.STATE})

    def process(self, signal: Signal) -> Iterable[PositionTarget]:
        if not self.book.auto_roll_futures or isinstance(signal.value, SignalPair):
            raise ValueError("Expected automatic rolling and a scalar STATE")

        key = self.contract_registry.contract_spec_key(signal.contract)
        allocations = dict(self.load_state() or {})
        contributions = dict(allocations.get(key, {}))
        contributions[signal.signal_key] = signal.value
        allocations[key] = contributions
        self.save_state(allocations)

        yield PositionTarget(
            contract=self.contract_registry.contract_spec_for(signal.contract),
            target_quantity=sum(contributions.values()),
        )
