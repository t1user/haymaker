"""Adjust one contract at a time on each user-managed expiry."""

import ib_insync as ibi

from haymaker.book import ContractTarget
from haymaker.components import (
    ExecutionMode,
    ExecutionModel,
    PositionTarget,
    StandardOrderRole,
)


class OneAtATime(ExecutionModel):
    """Submit one futures contract per order until the latest target is met."""

    mode = ExecutionMode.CONTRACT

    def __init__(self) -> None:
        super().__init__(name="single_contract_orders")
        if self.book.auto_roll_futures:
            raise ValueError("This model requires user-managed expiries")

    def accept(self, target: PositionTarget) -> bool:
        contract = target.contract
        if (
            target.signal_key is not None
            or target.intent is not None
            or contract.secType != "FUT"
            or not target.target_quantity.is_integer()
        ):
            raise ValueError("Expected a whole futures contract target")
        if not self.controller.accepts_targets or self.book.manual_close_pending(
            contract
        ):
            return False
        previous = self.book.targets.for_contract(contract)
        if previous and target.created_at <= previous.target_created_at:
            return False
        owner = self.book.orders.owner_for_contract(
            contract, role=StandardOrderRole.TARGET_ADJUSTMENT
        )
        if owner is not None and owner != self.name:
            raise ValueError("Another model owns the working adjustment")

        saved = self.book.update_target(
            ContractTarget(
                execution_model_name=self.name,
                contract=contract,
                target_quantity=target.target_quantity,
                target_created_at=target.created_at,
            )
        )
        if saved is None:
            return False
        self.advance(contract)
        return True

    def recover(self) -> None:
        for saved in self.book.targets.all(self.name):
            self.advance(saved.contract)

    def advance(self, contract: ibi.Contract) -> None:
        if not self.controller.accepts_targets or self.book.manual_close_pending(
            contract
        ):
            return
        saved = self.book.targets.for_contract(contract)
        if saved is None or saved.execution_model_name != self.name:
            return
        if contract.secType != "FUT" or not saved.target_quantity.is_integer():
            raise ValueError("Incompatible saved futures target")
        pending = self.book.orders.adjustments_for_target(contract)
        if pending:
            (info,) = pending
            if info.execution_model_name != self.name:
                raise ValueError("Unexpected adjustment owner")
            self.bind(info.trade, contract)
            return

        remaining = saved.target_quantity - self.book.positions.filled_quantity(
            contract
        )
        if not remaining:
            self.targetReachedEvent.emit(
                PositionTarget(
                    contract=contract,
                    target_quantity=saved.target_quantity,
                    created_at=saved.target_created_at,
                )
            )
            return
        if not remaining.is_integer():
            raise ValueError("Expected a whole contract adjustment")
        trade = self.controller.trade(
            contract,
            ibi.MarketOrder("BUY" if remaining > 0 else "SELL", 1),
            role=StandardOrderRole.TARGET_ADJUSTMENT,
            execution_model_name=self.name,
            params={
                "target_quantity": saved.target_quantity,
                "target_created_at": saved.target_created_at,
            },
        )
        if trade is not None:
            self.bind(trade, contract)

    def bind(self, trade: ibi.Trade, contract: ibi.Contract) -> None:
        self.controller.bind_adjustment(trade, id(self), lambda: self.advance(contract))
