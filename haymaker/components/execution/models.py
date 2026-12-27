"""Stateful absolute-target execution models."""

from __future__ import annotations

from datetime import datetime
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

import ib_insync as ibi

from ...base import Atom
from ...enums import ActiveNext, ExecutionMode
from ...book import RollState, ContractTarget
from ...book.positions import sum_quantities
from ...misc import action, sign
from ...validators import non_empty_string, order_field_validator, qualified_contract
from ..messages import PositionTarget, StandardOrderRole
from .future_roll import FutureRollExecutor


def _order_options(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    """Copy and validate a set of IB Order keyword arguments."""

    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    result = dict(value)
    order_field_validator(result)
    return result


class ExecutionModel(Atom, ABC):
    """Abstract stateful consumer of absolute PositionTargets.

    Declare ``mode`` and call ``super().__init__(name=...)`` during
    composition. Implement :meth:`accept` and :meth:`recover`. The base
    registers the mode and connects Controller. After acceptance it emits
    ``(target, name)`` for verification. See :ref:`contract-example` for
    an extension that delegates execution to the serial model.

    Args:
        name: Stable persistence and routing identity. The class name is used
            when omitted.
        which_contract: Role for automatic openings and increases. Defaults
            to NEXT. A model can handle several registered specifications.

    ``targetReachedEvent`` emits a PositionTarget after accounting confirms
    convergence, and forwards it through Atom's reverse feedback path. It is
    distinct from ``dataEvent`` (target acceptance). Built-in completion
    notifications contain persisted identity, quantity and creation time.
    Signal execution also includes accepted decision metadata. Notifications
    may repeat after recovery.
    """

    @property
    @abstractmethod
    def mode(self) -> ExecutionMode:
        """Declare the model's execution mode as a class attribute on subclasses."""

    def __init__(
        self, *, name: str | None = None, which_contract: ActiveNext = ActiveNext.NEXT
    ) -> None:
        super().__init__()
        if which_contract not in (ActiveNext.ACTIVE, ActiveNext.NEXT):
            raise ValueError("ExecutionModel.which_contract must be ACTIVE or NEXT")
        self.which_contract = which_contract
        self.name = non_empty_string(
            type(self).__name__ if name is None else name,
            "ExecutionModel name",
        )
        runtime = getattr(self, "runtime", None)
        if runtime is None or getattr(runtime, "controller", None) is None:
            raise RuntimeError(f"{type(self).__name__} requires a ready RuntimeContext")
        self.controller = runtime.controller
        self.controller.register_execution_mode(self.mode)
        self._started_generation = -1
        self.targetReachedEvent = ibi.Event("targetReachedEvent")
        self.targetReachedEvent += self.feedbackEvent.emit
        self._reached: dict[str | int, tuple[datetime, float]] = {}
        self.connect(self.controller)

    def __str__(self) -> str:
        """Return stable model name and implementation class."""

        return f"{self.name}[{type(self).__name__}]"

    def onStart(self, data: Any, source: Atom | None = None) -> None:
        """Recover outstanding work once per supervised workload generation."""

        generation = self.runtime.workload_generation
        if generation != self._started_generation:
            self._started_generation = generation
            self._reached.clear()
            self.recover()
        super().onStart(data, source)

    def onData(self, data: PositionTarget, *args: object) -> None:
        """Validate and accept one target."""

        target = data
        self._validate_target(target)
        if self.accept(target):
            self.dataEvent.emit(target, self.name)

    def _validate_target(self, target: PositionTarget) -> None:
        if not isinstance(target, PositionTarget):
            raise TypeError(f"{type(self).__name__} accepts only PositionTarget")
        self.book.validate_target_contract(target.contract)

    def _opening_contract(self, contract: ibi.Contract) -> ibi.Contract:
        """Resolve only when placing an order that creates new exposure."""
        if not self.book.auto_roll_futures:
            return qualified_contract(contract)
        if self.which_contract not in (ActiveNext.ACTIVE, ActiveNext.NEXT):
            raise ValueError("ExecutionModel.which_contract must be ACTIVE or NEXT")
        return qualified_contract(
            self.contract_registry.get_contract(contract, self.which_contract)
        )

    @abstractmethod
    def accept(self, target: PositionTarget) -> bool:
        """Validate the decision, save it through Book and start convergence.

        Return ``True`` only if this target became the latest decision.
        Return ``False`` when ignoring a stale target or refusing work during
        suspension. The caller emits acceptance. The model reports completion
        separately after Book reflects the fills.
        """

    @abstractmethod
    def recover(self) -> None:
        """Resume outstanding work once per workload before downstream startup.

        Rebind working orders and recompute from Book. A recovered fill can
        change a position without replaying the original event.
        """

    def _notify_target_reached(self, target: PositionTarget) -> None:
        """Emit once per live accepted setpoint, after its Book projection settles."""
        identity = target.signal_key or self.book.targets.contract_key(target.contract)
        version = (target.created_at, target.target_quantity)
        if self._reached.get(identity) != version:
            self._reached[identity] = version
            self.targetReachedEvent.emit(target)


class SerialTargetExecutionModel(ExecutionModel):
    """Converge each contract target serially to its newest absolute quantity.

    Pass contract PositionTargets without a signal key. The model emits
    acceptance and reports completion through ``targetReachedEvent`` as
    described by :class:`ExecutionModel`. It rebinds outstanding orders
    on startup. See :ref:`contract-example` for validation before acceptance.

    Args:
        name: Stable configured model name.
        order: Model-specific IB order fields. Precedence is built-in market
            fallback, global opening defaults, then this mapping.
        future_roll_executor: Optional process-shared contract futures-roll
            executor. Omit it to use the built-in
            :class:`ContractFutureRollExecutor`.
        which_contract: Automatic openings and increases use NEXT by default.
            Pass ``ActiveNext.ACTIVE`` to open on ACTIVE at submission,
            including inside the margin.

    Automatic execution works on the total for one registered specification.
    It reduces the earliest held expiry first and closes before reversing.
    With automatic rolling off, target qualified contracts independently.
    A newer target can replace a decision while an order or roll settles.
    """

    mode = ExecutionMode.CONTRACT

    def __init__(
        self,
        *,
        name: str | None = None,
        order: Mapping[str, Any] = {},
        future_roll_executor: FutureRollExecutor | None = None,
        which_contract: ActiveNext = ActiveNext.NEXT,
    ) -> None:
        self.order_options = {
            "orderType": "MKT",
            **self.runtime.order_defaults.open,
            **_order_options(order, "order"),
        }
        super().__init__(name=name, which_contract=which_contract)
        self.future_roll_executor = self.controller.future_roller.register_executor(
            future_roll_executor
        )
        self.controller.future_roller.completedEvent += self.onFutureRollCompletedEvent

    def accept(self, target: PositionTarget) -> bool:
        """Save the latest decision for this specification or exact contract."""
        if target.signal_key is not None:
            raise ValueError("SerialTargetExecutionModel does not accept signal_key")
        if not self.controller.accepts_targets or self.book.manual_close_pending(
            target.contract
        ):
            return False
        current = self.book.targets.for_contract(target.contract)
        if current is not None and target.created_at < current.target_created_at:
            return False
        owner = self.book.orders.owner_for_contract(
            target.contract, role=StandardOrderRole.TARGET_ADJUSTMENT
        )
        if owner is not None and owner != self.name:
            raise ValueError(
                f"Active adjustment for {target.contract!r} belongs to {owner!r}"
            )
        saved = self.book.update_target(
            ContractTarget(
                execution_model_name=self.name,
                contract=target.contract,
                target_quantity=target.target_quantity,
                target_created_at=target.created_at,
            )
        )
        if saved is None:
            return False
        self._converge(target.contract)
        return True

    def recover(self) -> None:
        """Resume each target and rebind work on any of its held expiries."""
        for state in self.book.targets.all(self.name):
            for info in self.book.orders.adjustments_for_target(state.contract):
                self._bind_adjustment(info.trade, state.contract)
            self._converge(state.contract)

    def _bind_adjustment(self, trade: ibi.Trade, contract: ibi.Contract) -> None:
        # A reduction can trade a different expiry than the next increase.
        self.controller.bind_adjustment(
            trade, id(self), lambda: self._converge(contract)
        )

    def _adjustment(self, state: ContractTarget) -> tuple[ibi.Contract, float] | None:
        contract = state.contract
        target = state.target_quantity
        if not self.book.auto_roll_futures:
            current = self.book.positions.filled_quantity(contract)
            delta = sum_quantities((target, -current))
            return (contract, delta) if delta else None

        key = self.contract_registry.contract_spec_key(contract)
        held = self.book.positions.for_contract_spec(key)
        current = sum_quantities(held.values())
        delta = sum_quantities((target, -current))
        if not delta and (target or not held):
            return None
        if held and (not target or current * delta < 0):
            # Close one expiry at a time, then recompute against the latest
            # target. A reversal cannot open until the old side is flat.
            reducing = min(
                (c for c, qty in held.items() if not target or qty * delta < 0),
                key=lambda c: (c.lastTradeDateOrContractMonth, c.conId),
            )
            quantity = held[reducing]
            return reducing, (
                -quantity if not target or abs(quantity) <= abs(delta) else delta
            )
        return self._opening_contract(contract), delta

    def _converge(self, contract: ibi.Contract) -> None:
        if (
            not self.controller.accepts_targets
            or self.book.manual_close_pending(contract)
            or self.book.contract_roll(contract)
            or self.book.orders.adjustments_for_target(contract)
        ):
            return
        state = self.book.targets.for_contract(contract)
        if state is None or state.execution_model_name != self.name:
            return
        adjustment = self._adjustment(state)
        if adjustment is None:
            self._notify_target_reached(
                PositionTarget(
                    contract=state.contract,
                    target_quantity=state.target_quantity,
                    created_at=state.target_created_at,
                )
            )
            return
        member, delta = adjustment
        order = ibi.Order(
            **self.order_options, action=action(sign(delta)), totalQuantity=abs(delta)
        )
        trade = self.controller.trade(
            member,
            order,
            role=StandardOrderRole.TARGET_ADJUSTMENT,
            execution_model_name=self.name,
            params={
                "target_created_at": state.target_created_at,
                "target_quantity": state.target_quantity,
            },
        )
        if trade is not None:
            self._bind_adjustment(trade, contract)

    def onFutureRollCompletedEvent(self, state: RollState) -> None:
        """Pursue the latest decision, if any, after movement settles."""
        if self.book.auto_roll_futures:
            target = self.book.targets.for_contract_spec(state.series_key)
            if target:
                self._converge(target.contract)
        else:
            for contract in (state.old_contract, state.new_contract):
                self._converge(contract)


__all__ = [
    "ExecutionMode",
    "ExecutionModel",
    "SerialTargetExecutionModel",
]
