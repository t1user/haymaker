"""Close the departing expiry before allocating the next pair for one series."""

from collections.abc import Iterable
from typing import Any

import ib_insync as ibi

from haymaker.base import Atom
from haymaker.contract_selector import FutureSelector
from haymaker.components import (
    Portfolio,
    PortfolioStateMixin,
    PositionTarget,
    Signal,
    SignalType,
)


class TwoExpiries(PortfolioStateMixin, Portfolio):
    """Use one positive EVENT to request the current pair of ES expiries."""

    portfolio_key = "es_pair"

    def __init__(self) -> None:
        super().__init__(
            signal_keys={"pair"}, supported_signal_types={SignalType.EVENT}
        )
        self.contract = ibi.Future("ES", exchange="CME")

    def pair(self) -> tuple[ibi.Contract, ibi.Contract]:
        selector = self.contract_selector
        if not isinstance(selector, FutureSelector):
            raise TypeError("Expected an ES futures chain")
        return selector.nth_contract(0).contract, selector.nth_contract(1).contract

    def process(self, signal: Signal) -> Iterable[PositionTarget]:
        if signal.value == 0:
            return
        if self.book.auto_roll_futures or signal.value != 1:
            raise ValueError("Expected a rebalance event for user-managed expiries")
        registry = self.contract_registry
        if registry.contract_spec_for(signal.contract) != self.contract_spec:
            raise ValueError("Expected an ES signal")
        state = self.load_state() or {}
        if "pending" in state:
            return  # Keep the original close and pair while the close settles.

        current, following = self.pair()
        old = state.get("current")
        if old is None or old.conId == current.conId:
            self.save_state({"current": current})
            yield PositionTarget(contract=current, target_quantity=2)
            yield PositionTarget(contract=following, target_quantity=4)
            return

        close = PositionTarget(contract=old, target_quantity=0)
        self.save_state(
            {
                "current": old,
                "quantity": close.target_quantity,
                "created_at": close.created_at,
                "pending": [current.conId, following.conId],
            }
        )
        yield close

    def onFeedback(self, target: PositionTarget, *args: object) -> None:
        self.release_pair(target)

    def onStart(self, data: Any, source: Atom | None = None) -> None:
        super().onStart(data, source)  # Let the Router recover first.
        self.release_pair()  # Feedback may have been missed.

    def release_pair(self, target: PositionTarget | None = None) -> None:
        state = self.load_state() or {}
        if "pending" not in state:
            return
        old = state["current"]
        quantity, created = state["quantity"], state["created_at"]
        if target is not None and (
            target.contract.conId != old.conId
            or target.target_quantity != quantity
            or target.created_at != created
        ):
            return

        latest = self.book.targets.for_contract(old)
        if (
            latest is None
            or latest.target_created_at != created
            or latest.target_quantity != quantity
        ):
            raise RuntimeError("The saved close no longer matches Book")
        if self.book.orders.adjustments_for_target(old):
            return
        if self.book.positions.filled_quantity(old) != 0:
            return

        current, following = self.pair()
        if state["pending"] != [current.conId, following.conId]:
            raise RuntimeError("The pending expiry pair needs review")
        # Keep the original decision time if startup interrupted the two sends.
        for contract, size in [(current, 2), (following, 4)]:
            saved = self.book.targets.for_contract(contract)
            if saved is None or saved.target_created_at < created:
                self.dataEvent.emit(
                    PositionTarget(
                        contract=contract, target_quantity=size, created_at=created
                    )
                )
                saved = self.book.targets.for_contract(contract)
            if not saved or (saved.target_created_at, saved.target_quantity) != (
                created,
                size,
            ):
                raise RuntimeError("Check the pending allocation against Book")
        self.save_state({"current": current})
