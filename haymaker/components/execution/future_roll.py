"""Recoverable mode-specific futures-roll execution."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
from math import isfinite
from typing import TYPE_CHECKING, Any, ClassVar

import eventkit as ev  # type: ignore
import ib_insync as ibi

from ... import misc
from ...book.orders import OrderIdentityError
from ...book.positions import STOP_TYPES, compatible_exits
from ...book.rolls import ProtectionTerms, RollBrackets
from ...async_wrappers import create_background_task
from ...enums import ExecutionMode
from ...book import (
    FutureRollStage,
    OrderInfo,
    RollParticipant,
    SignalPosition,
    RollState,
    ContractTarget,
)
from ...validators import finite_number, non_empty_string
from ..messages import StandardOrderRole

if TYPE_CHECKING:
    from ...book import Book
    from ...controller import Controller

log = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class RollHolding:
    """Describe one fill-accounted holding offered to FutureRoller.

    Args:
        contract: Concrete held Future.
        filled_quantity: Signed filled quantity held in that expiry.
        execution_model_name: Target model that owns the logical state.
        signal_key: Signal execution signal identity in signal execution mode.
        position_id: Optional signal execution position identity.
    """

    contract: ibi.Future
    filled_quantity: float
    execution_model_name: str
    signal_key: str | None = None
    position_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.contract, ibi.Future) or not self.contract.conId:
            raise ValueError("contract must be a qualified Future")
        object.__setattr__(
            self,
            "filled_quantity",
            finite_number(self.filled_quantity, "filled_quantity"),
        )
        if not self.filled_quantity:
            raise ValueError("filled_quantity must not be zero")
        object.__setattr__(
            self,
            "execution_model_name",
            non_empty_string(self.execution_model_name, "execution_model_name"),
        )
        if self.signal_key is not None:
            non_empty_string(self.signal_key, "signal_key")


class FutureRollExecutor(ABC):
    """Execute persisted futures-roll plans for one exclusive runtime mode.

    Args:
        name: Stable recovery identity. The concrete class name is used when
            omitted.

    Executors are public customization points but are not Atoms and do not
    consume PositionTarget. A target execution model binds one executor to the
    process-owned FutureRoller. Subclasses must derive work from Book and make
    every advancement idempotent.
    """

    mode: ClassVar[ExecutionMode]

    def __init__(self, *, name: str | None = None) -> None:
        self.name = non_empty_string(
            type(self).__name__ if name is None else name,
            "FutureRollExecutor name",
        )
        self.completedEvent = ev.Event("futureRollCompleted")
        self._controller: Controller | None = None

    def __str__(self) -> str:
        """Return stable executor name and implementation class."""

        return f"{self.name}[{type(self).__name__}]"

    @property
    def controller(self) -> Controller:
        """Return the Controller installed by FutureRoller."""

        if self._controller is None:
            raise RuntimeError("FutureRollExecutor has not been bound")
        return self._controller

    @property
    def book(self) -> Book:
        """Return the Controller-owned Book."""

        return self.controller.book

    def bind(self, controller: Controller) -> None:
        """Bind this executor once to its process Controller."""

        if self._controller is not None and self._controller is not controller:
            raise ValueError(
                "FutureRollExecutor is already bound to another Controller"
            )
        self._controller = controller

    @abstractmethod
    def holdings(self) -> tuple[RollHolding, ...]:
        """Return current non-flat futures holdings for this mode."""

    @abstractmethod
    def create_state(
        self,
        series_key: str,
        old_contract: ibi.Future,
        new_contract: ibi.Future,
        holdings: Sequence[RollHolding],
    ) -> RollState:
        """Build a persisted plan before any broker side effect."""

    @abstractmethod
    def advance(self, state: RollState) -> None:
        """Advance one persisted plan as far as current evidence permits."""

    def suspend(self) -> None:
        """Release broker callbacks before the next connection reconciles."""
        for state in self.book.rolls.all(active_only=True):
            self._detach(state)

    def _detach(self, state: RollState) -> None:
        if state.roll_order_id is not None:
            self.book.unbind_order_events(state.roll_order_id, id(self))
        for group in state.brackets.values():
            for order_id in group.order_ids():
                self.book.unbind_order_events(order_id, id(self))

    def recover(self, state: RollState) -> None:
        """Rebind or advance one persisted plan after synchronization."""

        if state.executor_name != self.name or state.mode is not self.mode:
            raise RuntimeError(
                f"RollState for {state.series_key!r} requires "
                f"{state.executor_name}[{state.mode.value}]"
            )
        self.advance(state)

    def _bind_adjustment(self, trade: ibi.Trade, state: RollState) -> None:
        """Wake only the original waiting participant after accounting."""
        series = state.series_key
        generation = state.generation
        index = state.participant_index

        def resume() -> None:
            current = self.book.rolls.for_series(series)
            if (
                current is not None
                and current.stage is FutureRollStage.WAITING_FOR_ACTIVE_WORK
                and current.generation == generation
                and current.participant_index == index
            ):
                self.recover(current)

        self.controller.bind_adjustment(trade, (id(self), series), resume)

    @staticmethod
    def make_combo(old: ibi.Future, new: ibi.Future) -> ibi.Bag:
        """Construct the two-leg spread used to move one futures holding."""

        return ibi.Bag(
            symbol=new.symbol,
            exchange=new.exchange,
            currency=new.currency,
            multiplier=new.multiplier,
            comboLegs=[
                ibi.ComboLeg(
                    conId=old.conId,
                    ratio=1,
                    action="SELL",
                    exchange=old.exchange,
                ),
                ibi.ComboLeg(
                    conId=new.conId,
                    ratio=1,
                    action="BUY",
                    exchange=new.exchange,
                ),
            ],
        )

    def _submit_roll(self, state: RollState) -> None:
        combo = self.make_combo(state.old_contract, state.new_contract)
        quantity = state.net_quantity
        owner = state._bag_owner()
        trade = self.controller.trade(
            combo,
            ibi.MarketOrder("BUY" if quantity > 0 else "SELL", abs(quantity)),
            role=StandardOrderRole.ROLL,
            execution_model_name=self.name,
            signal_key=owner.signal_key if owner else None,
            position_id=owner.position_id if owner else None,
            params=state._bag_params(),
        )
        if trade is None:
            self._block(state, f"Roll submission failed for {state.series_key!r}")
            return
        self._bind_roll(trade, state.series_key)
        if self._fully_filled(trade):
            self.onRollFilledEvent(trade, state.series_key)

    def _bind_roll(self, trade: ibi.Trade, series_key: str) -> None:
        self.book.bind_order_events(
            trade,
            id(self),
            filledEvent=partial(self.onRollFilledEvent, series_key=series_key),
            cancelledEvent=partial(self.onRollCancelledEvent, series_key=series_key),
        )

    def _roll_info(self, state: RollState) -> OrderInfo | None:
        if state.roll_order_id is None:
            return None
        info = self.book.orders.by_id(state.roll_order_id)
        return info if info and state._matches(info, StandardOrderRole.ROLL) else None

    @staticmethod
    def _fully_filled(trade: ibi.Trade) -> bool:
        return (
            trade.orderStatus.status == ibi.OrderStatus.Filled
            or trade.filled() >= trade.order.totalQuantity
        )

    def _recover_roll_order(self, state: RollState) -> bool:
        info = self._roll_info(state)
        if info is None:
            self._block(state, "Persisted roll order cannot be recovered")
            return False
        if self._fully_filled(info.trade):
            self._block(state, "Roll lacks balanced normalized executions")
        elif info.active:
            self._bind_roll(info.trade, state.series_key)
        else:
            self._block(state, "Roll order became terminal before complete Fill")
        return True

    def onRollFilledEvent(self, trade: ibi.Trade, series_key: str) -> None:
        """Advance after IB reports a complete roll Fill."""

        self._defer(self._finish_roll_fill, trade.order.orderId, series_key)

    def _finish_roll_fill(self, order_id: int, series_key: str) -> None:
        state = self.book.rolls.for_series(series_key)
        if state is None or state.stage is not FutureRollStage.ROLL_FILLED:
            return
        if state.roll_order_id == order_id:
            self.advance(state)

    def _defer(self, callback: Callable[..., object], *args: object) -> None:
        """Run state advancement after current broker callbacks settle."""

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            callback(*args)
            return

        generation = self.controller.broker_generation

        def advance() -> None:
            if generation != self.controller.broker_generation:
                return
            try:
                callback(*args)
            except Exception as exc:
                self.controller.disable_trading(f"Deferred futures roll failed: {exc}")

        loop.call_soon(advance)

    def onRollCancelledEvent(self, trade: ibi.Trade, series_key: str) -> None:
        """Block automatic repair when a roll terminates before full Fill."""

        state = self.book.rolls.for_series(series_key)
        if state is None or state.stage is not FutureRollStage.ROLL_ORDER_ACTIVE:
            return
        if state.roll_order_id != trade.order.orderId:
            return
        if self._fully_filled(trade):
            self.onRollFilledEvent(trade, series_key)
        else:
            self._block(state, "Roll order cancelled before complete Fill")

    @abstractmethod
    def _after_roll_fill(self, state: RollState) -> None:
        """Apply mode-specific accounting after a complete combo Fill."""

    def _block(self, state: RollState, reason: str) -> None:
        blocked = replace(
            state,
            stage=FutureRollStage.BLOCKED,
            failure_reason=reason,
            updated_at=datetime.now(timezone.utc),
        )
        self._detach(state)
        self.book.update_roll(blocked)
        if self.controller.broker_ready:
            self.controller.request_reconciliation()
        log.critical(
            "Futures roll blocked for series %s: %s",
            state.series_key,
            reason,
        )

    def _complete(self, state: RollState) -> None:
        completed = replace(
            state,
            participant_index=len(state.participants),
            completed_occurrences=(
                *state.completed_occurrences,
                *state.occurrence_keys,
            ),
            stage=FutureRollStage.COMPLETE,
            roll_order_id=None,
            failure_reason=None,
            updated_at=datetime.now(timezone.utc),
        )
        self._detach(state)
        self.book.update_roll(completed)
        self.completedEvent.emit(completed)


class ContractFutureRollExecutor(FutureRollExecutor):
    """Roll a concrete contract holding and durably transfer its absolute target.

    Existing endpoint adjustments finish first. A saved post-roll target
    snapshot transfers the old target additively to the destination exactly
    once; newer explicit Portfolio targets supersede that snapshot. Different
    expiries in the same series may coexist. Override target_transfers() to
    customize the target policy without replacing broker execution.
    """

    mode = ExecutionMode.CONTRACT

    def holdings(self) -> tuple[RollHolding, ...]:
        """Return each non-flat concrete Future with its current target owner."""
        result = []
        for state in self.book.targets.all():
            contract = state.contract
            if not isinstance(contract, ibi.Future):
                continue
            key = self.book.targets.contract_spec_key(contract)
            filled_quantity = self.book.positions.for_contract_spec(key).get(
                contract, 0
            )
            if filled_quantity:
                result.append(
                    RollHolding(
                        contract=contract,
                        filled_quantity=filled_quantity,
                        execution_model_name=state.execution_model_name,
                    )
                )
        return tuple(result)

    def create_state(
        self,
        series_key: str,
        old_contract: ibi.Future,
        new_contract: ibi.Future,
        holdings: Sequence[RollHolding],
    ) -> RollState:
        """Capture one concrete holding; other expiries are independent."""
        if len(holdings) != 1 or holdings[0].contract.conId != old_contract.conId:
            raise ValueError(
                "A contract roll requires exactly one old-Contract holding"
            )
        holding = holdings[0]
        return RollState(
            series_key=series_key,
            mode=self.mode,
            executor_name=self.name,
            old_contract=old_contract,
            new_contract=new_contract,
            participants=(
                RollParticipant(
                    execution_model_name=holding.execution_model_name,
                    filled_quantity=holding.filled_quantity,
                ),
            ),
        )

    def target_transfers(self, state: RollState) -> tuple[ContractTarget, ...]:
        """Capture default post-roll targets before submission.

        The old target becomes zero and is added to the destination's target.
        A custom executor may override this allocation policy. Return absolute
        ContractTargets; the executor saves them before any roll submission.
        """
        old = self.book.targets.for_contract(state.old_contract)
        if old is None:
            raise ValueError("Contract roll requires the old Contract's ContractTarget")
        new = self.book.targets.for_contract(state.new_contract)
        now = datetime.now(timezone.utc)
        return (
            replace(old, target_quantity=0, target_created_at=now, updated_at=now),
            ContractTarget(
                execution_model_name=(
                    new.execution_model_name if new else old.execution_model_name
                ),
                contract=state.new_contract,
                target_quantity=(new.target_quantity if new else 0)
                + old.target_quantity,
                target_created_at=now,
            ),
        )

    def advance(self, state: RollState) -> None:
        """Wait for endpoint adjustments, execute the roll, or resume completion."""
        if state.terminal:
            return
        if state.stage is FutureRollStage.ROLL_ORDER_ACTIVE:
            self._recover_roll_order(state)
            return
        if state.stage is FutureRollStage.ROLL_FILLED:
            self._after_roll_fill(state)
            return
        if state.stage not in {
            FutureRollStage.PLANNED,
            FutureRollStage.WAITING_FOR_ACTIVE_WORK,
        }:
            self._block(state, f"Unsupported contract roll stage {state.stage.value}")
            return
        active = tuple(
            info
            for contract in (state.old_contract, state.new_contract)
            for info in self.book.orders.outstanding_adjustments(
                contract=contract, role=StandardOrderRole.TARGET_ADJUSTMENT
            )
        )
        if active:
            self.book.update_roll(
                replace(state, stage=FutureRollStage.WAITING_FOR_ACTIVE_WORK)
            )
            for info in active:
                self._bind_adjustment(info.trade, state)
            return
        filled_quantity = self.book.positions.filled_quantity(state.old_contract)
        if not filled_quantity:
            self._complete(state)
            return
        participant = replace(state.participants[0], filled_quantity=filled_quantity)
        planned = self.book.update_roll(
            replace(
                state,
                participants=(participant,),
                participant_index=0,
                target_transfers=state.target_transfers or self.target_transfers(state),
                stage=FutureRollStage.PLANNED,
                updated_at=datetime.now(timezone.utc),
            )
        )
        self._submit_roll(planned)

    def _after_roll_fill(self, state: RollState) -> None:
        current = self.book.rolls.for_series(state.series_key)
        if current is None or current.stage is not FutureRollStage.ROLL_FILLED:
            return
        if not current._balanced():
            self._block(current, "Contract roll lacks balanced normalized executions")
            return
        if self.book.positions.filled_quantity(current.old_contract):
            self._block(current, "Contract roll did not flatten its old Contract")
            return
        if not current.target_transfers:
            self._block(current, "Contract roll lacks durable target transfers")
            return
        self._complete(current)


class SignalFutureRollExecutor(FutureRollExecutor):
    """Roll signal execution positions and reinstall critical protection serially.

    Args:
        name: Stable recovery identity. The class name is used when omitted.

    Logical signals may offset inside the broker's net position. The executor
    submits one BAG for the signed net of the eligible holdings. All participants
    use its weighted price. A nonempty zero-net group uses one observed price.
    Each signal retains its own quantity and ``position_id``.
    Confirm cancellation before moving each holding. Copy only its working
    exits, with the stop first when both exist. Controller applies policy
    for missing protection after the entire roll completes. A proven rejection
    leaves a missing leg. Pending submissions wait for broker evidence.
    """

    mode = ExecutionMode.SIGNAL

    def __init__(self, *, name: str | None = None) -> None:
        super().__init__(name=name)
        self._reference_price_tasks: set[str] = set()
        self._submitting: dict[str, RollState] = {}
        # A writer checkpoint survives reconnect. Remember which connection
        # most recently tried to advance while waiting for confirmation.
        self._saving: dict[str, int] = {}
        self._waits: dict[str, tuple[FutureRollStage, asyncio.TimerHandle]] = {}

    def holdings(self) -> tuple[RollHolding, ...]:
        """Return non-flat, roll-enabled signal execution futures holdings."""

        holdings: list[RollHolding] = []
        policies = self.controller.future_roll_policies
        for state in self.book.positions.by_signal().values():
            if (
                not state.filled_quantity
                or not isinstance(state.contract, ibi.Future)
                or not policies.get(state.signal_key, True)
            ):
                continue
            holdings.append(
                RollHolding(
                    contract=state.contract,
                    filled_quantity=state.filled_quantity,
                    execution_model_name=state.execution_model_name,
                    signal_key=state.signal_key,
                    position_id=state.position_id,
                )
            )
        return tuple(holdings)

    def create_state(
        self,
        series_key: str,
        old_contract: ibi.Future,
        new_contract: ibi.Future,
        holdings: Sequence[RollHolding],
    ) -> RollState:
        """Record eligible logical holdings in their transfer order."""
        participants = tuple(
            RollParticipant(
                signal_key=holding.signal_key,
                execution_model_name=holding.execution_model_name,
                filled_quantity=holding.filled_quantity,
                position_id=holding.position_id,
            )
            for holding in holdings
        )
        return RollState(
            series_key=series_key,
            mode=self.mode,
            executor_name=self.name,
            old_contract=old_contract,
            new_contract=new_contract,
            participants=participants,
        )

    def advance(self, state: RollState) -> None:
        """Execute one spread and transfer the frozen participants in order."""

        if state.terminal or self.book.rolls.for_series(state.series_key) is not state:
            return
        if state.generation in self._saving:
            self._saving[state.generation] = self.controller.broker_generation
            return
        if state.stage in {FutureRollStage.RESTORING, FutureRollStage.CONFIRMING}:
            self._confirm_brackets(state)
            return
        if state.stage is FutureRollStage.SUBMITTING_ROLL:
            if self._submitting.get(state.series_key) is state:
                return
            reason = "Unverified signal roll submission requires broker review"
            self._block(state, reason)
            raise RuntimeError(reason)
        if state.stage is FutureRollStage.ROLL_ORDER_ACTIVE:
            self._observe_bag(state)
            return
        if state.stage is FutureRollStage.ROLL_FILLED:
            if self._ready_to_transfer(state):
                self._after_roll_fill(state)
            return
        if state.stage is FutureRollStage.LOADING_REFERENCE_PRICE:
            self._request_reference_price(state)
            return
        if state.stage is FutureRollStage.CANCELLING_PROTECTION:
            self._continue_cancellation(state)
            return
        if state.stage not in {
            FutureRollStage.PLANNED,
            FutureRollStage.WAITING_FOR_ACTIVE_WORK,
        }:
            self._block(state, f"Unsupported signal roll stage {state.stage.value}")
            return
        participant = state.current_participant
        if participant is None:
            self._complete(state)
            return
        if participant.signal_key is None:
            self._block(state, "Signal roll participant is missing signal_key")
            return
        refreshed = self._refresh_pending(state)
        if refreshed is None:
            return
        state = refreshed
        if not state.net_quantity and any(
            p.filled_quantity for p in state.participants
        ):
            self._request_reference_price(state)
        else:
            self._freeze(state)

    def _ready_to_transfer(self, state: RollState) -> bool:
        """Pause the cursor if explicit legs supersede a complete aggregate."""
        info = self._roll_info(state)
        if info and (info.execution_gap() or info.discrepancy or info.review_reason):
            self.controller.request_reconciliation()
            return False
        if not state._balanced() or state.reference_price is None:
            self._block(state, "Signal roll lacks complete normalized Fill evidence")
            return False
        if (
            state.roll_order_id
            and self.book.orders.by_id(state.roll_order_id)
            and not info
        ):
            self._block(state, "Conflicting registered roll identity")
            return False
        return True

    def _checkpoint_submission(self, state: RollState) -> None:
        pending = replace(
            state,
            stage=FutureRollStage.SUBMITTING_ROLL,
            updated_at=datetime.now(timezone.utc),
        )
        generation = self.controller.broker_generation
        self._submitting[state.series_key] = pending

        def confirmed() -> None:
            if self._submitting.get(state.series_key) is not pending:
                return
            del self._submitting[state.series_key]
            if self.book.rolls.for_series(state.series_key) is not pending:
                return
            try:
                self._submit_confirmed(pending, generation)
            except Exception as exc:
                self.controller.disable_trading(f"Confirmed futures roll failed: {exc}")

        try:
            self.book.checkpoint_roll_submission(pending, confirmed)
        except Exception:
            self._submitting.pop(state.series_key, None)
            raise

    def _submit_confirmed(self, state: RollState, generation: int) -> None:
        """Only this live continuation can prove the BAG is still unsent."""
        if generation != self.controller.broker_generation:
            return
        if self._unchanged(state) and state._cancelled():
            if any(
                self.controller.trader.position_for_contract(c)
                != self.book.positions.filled_quantity(c)
                for c in (state.old_contract, state.new_contract)
            ):
                self._block(state, "Broker position changed during BAG checkpoint")
                return
            self._submit_roll(state)
            if generation != self.controller.broker_generation:
                return
            current = self.book.rolls.for_series(state.series_key)
            if current and current.stage is FutureRollStage.ROLL_ORDER_ACTIVE:
                self._observe_bag(current)

    def _waiting(self, state: RollState) -> RollState:
        if state.stage is FutureRollStage.WAITING_FOR_ACTIVE_WORK:
            return state
        return self.book.update_roll(
            replace(
                state,
                stage=FutureRollStage.WAITING_FOR_ACTIVE_WORK,
                updated_at=datetime.now(timezone.utc),
            )
        )

    def _refresh_pending(self, state: RollState) -> RollState | None:
        """Refresh all baselines together before submission or price observation."""
        remaining = state.participants
        active_work = tuple(
            info
            for participant in remaining
            for info in self.book.orders.outstanding_adjustments(
                signal_key=participant.signal_key
            )
        )
        if active_work:
            waiting = self._waiting(state)
            for info in active_work:
                self._bind_adjustment(info.trade, waiting)
            return None
        pending = []
        for participant in remaining:
            position = self.book.positions.for_signal(participant.signal_key or "")
            if position is None or (
                position.filled_quantity
                and (
                    position.position_id != participant.position_id
                    or position.contract != state.old_contract
                    or position.execution_model_name != participant.execution_model_name
                )
            ):
                self._block(
                    state, "Unprocessed signal position changed before roll submission"
                )
                return None
            if (
                state.stage is FutureRollStage.WAITING_FOR_ACTIVE_WORK
                and position.filled_quantity
            ):
                protection = self.book.protection.for_signal(position.signal_key)
                if (
                    protection
                    and protection.entry_quantity
                    and (
                        not protection.stop_installed
                        or position.filled_quantity != participant.filled_quantity
                    )
                ):
                    self._verify_waiting_stop(position)
            pending.append(
                replace(participant, filled_quantity=position.filled_quantity)
            )
        submitting = [
            info
            for member in remaining
            for info in self.book.orders.unsettled_exits(member.signal_key or "")
            if info.trade.orderStatus.status == ibi.OrderStatus.PendingSubmit
        ]
        if submitting:
            waiting = self._waiting(state)
            for info in submitting:
                self._listen(info, waiting)
            self._wait(waiting)
            return None
        if state.stage is FutureRollStage.WAITING_FOR_ACTIVE_WORK:
            self._stop_wait(state)
            self._detach(state)
        participants = tuple(pending)
        if (
            participants == state.participants
            and state.stage is not FutureRollStage.WAITING_FOR_ACTIVE_WORK
        ):
            return state
        return self.book.update_roll(
            replace(
                state,
                participants=participants,
                stage=FutureRollStage.PLANNED,
                updated_at=datetime.now(timezone.utc),
            )
        )

    def _verify_waiting_stop(self, position: SignalPosition) -> None:
        """Protect the completed entry before the spread can move it."""
        key = position.signal_key
        protection = self.book.protection.for_signal(key)
        if protection and not protection.stop_installed:
            self.controller.recover_protection(only=key)
        stops = self.book.orders.active(
            signal_key=key, role=StandardOrderRole.STOP_LOSS
        )
        if len(stops) == 1:
            stop = stops[0]
            if (
                stop.position_id == position.position_id
                and stop.execution_model_name == position.execution_model_name
                and stop.trade.contract == position.contract
                and stop.signed_total_quantity == -position.filled_quantity
                and stop.trade.order.orderType in STOP_TYPES
                and not (
                    stop.fills
                    or stop.execution_gap()
                    or stop.review_reason
                    or stop.discrepancy
                )
                and self.book.positions.for_signal(key) == position
            ):
                return
        raise RuntimeError(f"Waiting roll requires an active initial stop for {key!r}")

    def _request_reference_price(self, state: RollState) -> None:
        if state.series_key in self._reference_price_tasks:
            return
        if state.stage is FutureRollStage.PLANNED:
            state = self.book.update_roll(
                replace(
                    state,
                    stage=FutureRollStage.LOADING_REFERENCE_PRICE,
                    updated_at=datetime.now(timezone.utc),
                )
            )
        self._reference_price_tasks.add(state.series_key)
        create_background_task(
            self._load_reference_price(state, self.controller.broker_generation),
            name=f"future-roll-price-{state.series_key}",
        )

    async def _load_reference_price(self, state: RollState, generation: int) -> None:
        series_key = state.series_key
        if (
            self.book.rolls.for_series(series_key) is not state
            or generation != self.controller.broker_generation
        ):
            self._reference_price_tasks.discard(series_key)
            return
        combo = self.make_combo(state.old_contract, state.new_contract)
        ticker = self.controller.ib.reqMktData(combo, "221")
        try:
            price = float("nan")
            for _ in range(500):
                price = ticker.marketPrice()
                if isfinite(price):
                    break
                await asyncio.sleep(0.01)
            if (
                self.book.rolls.for_series(series_key) is not state
                or generation != self.controller.broker_generation
                or self.controller.sync_interrupted() is not None
                or self.controller.reset
                or self.controller.zero
                or self.controller.nuke
            ):
                return
            refreshed = self._refresh_pending(state)
            if refreshed is None:
                return
            if refreshed is not state:
                self._defer(self.advance, refreshed)
                return
            if not isfinite(price):
                self._block(state, "No combo price for logical roll adjustment")
                return
            self._freeze(replace(state, reference_price=price))
        finally:
            self.controller.ib.cancelMktData(combo)
            self._reference_price_tasks.discard(series_key)

    def _wait(self, state: RollState) -> None:
        key = state.generation
        previous = self._waits.get(key)
        if previous:
            if previous[0] == state.stage:
                return
            previous[1].cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        generation = self.controller.broker_generation

        def expired() -> None:
            self._waits.pop(key, None)
            current = self.book.rolls.for_series(state.series_key)
            if (
                current
                and generation == self.controller.broker_generation
                and current.generation == key
                and current.stage == state.stage
            ):
                if current.stage is FutureRollStage.RESTORING:
                    self._block(current, "Unconfirmed bracket restoration")
                else:
                    log.warning(
                        "Roll waiting for %s, check unprotected holdings %s",
                        current.stage,
                        current.participants,
                    )
                    self.controller.request_reconciliation()

        self._waits[key] = (
            state.stage,
            loop.call_later(self.controller.broker_request_timeout, expired),
        )

    def suspend(self) -> None:
        """Invalidate outstanding signal roll continuations and deadlines."""
        super().suspend()
        for _, handle in self._waits.values():
            handle.cancel()
        self._waits.clear()
        self._submitting.clear()

    def _detach(self, state: RollState) -> None:
        if state.stage is FutureRollStage.WAITING_FOR_ACTIVE_WORK:
            for member in state.participants:
                for info in self.book.orders.unsettled_exits(member.signal_key or ""):
                    self.book.unbind_order_events(info.orderId, id(self))
        super()._detach(state)

    def _stop_wait(self, state: RollState) -> None:
        wait = self._waits.pop(state.generation, None)
        if wait:
            wait[1].cancel()

    def _block(self, state: RollState, reason: str) -> None:
        self._stop_wait(state)
        log.critical(
            "Check holdings %s and roll orders %s",
            state.participants,
            {k: b.order_ids() for k, b in state.brackets.items()},
        )
        super()._block(state, reason)

    def _complete(self, state: RollState) -> None:
        self._stop_wait(state)
        super()._complete(state)

    def _safe(self, state: RollState) -> bool:
        self.book.check_writable()
        c = self.controller
        return not (
            c.sync_interrupted() is not None
            or c.reset
            or c.zero
            or c.nuke
            or self.book.safety.review_reason
            or any(
                self.book.safety.for_contract(endpoint)
                for endpoint in (state.old_contract, state.new_contract)
            )
            or any(
                self.book.safety.for_signal(p.signal_key or "")
                for p in state.participants
            )
        )

    def _held(self, member: RollParticipant, contract: ibi.Contract) -> bool:
        key = member.signal_key or ""
        position = self.book.positions.for_signal(key)
        if (
            not position
            or position.filled_quantity != member.filled_quantity
            or self.book.orders.outstanding_adjustments(signal_key=key)
        ):
            return False
        return not member.filled_quantity or (
            position.contract == contract
            and position.position_id == member.position_id
            and position.execution_model_name == member.execution_model_name
        )

    def _broker_orders_known(self, state: RollState) -> bool:
        """A position comparison cannot detect an extra working exit."""
        for trade in self.controller.ib.openTrades():
            if trade.contract not in (state.old_contract, state.new_contract):
                continue
            try:
                info = self.book.orders.match_trade(trade)
            except OrderIdentityError as exc:
                self._block(
                    state, f"Conflicting broker order {trade.order.orderId}: {exc}"
                )
                return False
            if (
                not info
                or info.trade is not trade
                or info.role == StandardOrderRole.UNKNOWN
            ):
                self._block(
                    state,
                    f"Unverified broker order {trade.order.orderId} on roll expiry",
                )
                return False
        return True

    def _markets_ready(self, state: RollState) -> bool:
        for endpoint in (state.old_contract, state.new_contract):
            details = self.controller.contract_registry.get_details(endpoint)
            if (
                not details
                or not details.is_open()
                or (
                    endpoint == state.new_contract
                    and finite_number(details.minTick, "tick") <= 0
                )
            ):
                return False
        return True

    def _freeze(self, state: RollState) -> None:
        if not self._safe(state) or not self._broker_orders_known(state):
            return
        if any(
            p.filled_quantity for p in state.participants
        ) and not self._markets_ready(state):
            self._block(state, "Roll market or destination tick unavailable")
            return
        groups = {}
        for member in state.participants:
            key = member.signal_key or ""
            position = self.book.positions.for_signal(key)
            exits = self.book.orders.unsettled_exits(key)
            if not member.filled_quantity:
                if not exits:
                    continue
                if len({info.role for info in exits}) != len(exits):
                    self._block(
                        state, f"Ambiguous old exits for flat participant {key}"
                    )
                    return
            elif (
                not position
                or not self._held(member, state.old_contract)
                or not compatible_exits(position, exits)
                or any(
                    info.fills
                    or info.trade.orderStatus.status
                    not in {"Submitted", "PreSubmitted"}
                    for info in exits
                )
            ):
                self._block(state, "Ambiguous old roll protection or changed holding")
                return
            groups[key] = RollBrackets(
                member,
                state.generation,
                {info.role: ProtectionTerms.capture(info) for info in exits},
                tuple(info.orderId for info in exits),
            )
        if not groups:
            self._complete(state)
            return
        self._checkpoint_brackets(
            replace(
                state, brackets=groups, stage=FutureRollStage.CANCELLING_PROTECTION
            ),
            self._continue_cancellation,
        )

    def _checkpoint_brackets(
        self, state: RollState, action: Callable[[RollState], None]
    ) -> None:
        generation = self.controller.broker_generation
        self._saving[state.generation] = generation

        def confirmed() -> None:
            waiting = self._saving.pop(state.generation)
            current = self.book.rolls.for_series(state.series_key)
            if (
                not current
                or current.generation != state.generation
                or current.stage != state.stage
            ):
                return
            if generation != self.controller.broker_generation:
                if waiting == self.controller.broker_generation:
                    self.controller.request_reconciliation()
                return
            try:
                # An unsolicited cancellation can update pending IDs during
                # the write. Only cancellation is safe to resume from that state.
                if self._safe(current) and (
                    current is state
                    or current.stage is FutureRollStage.CANCELLING_PROTECTION
                ):
                    action(current)
            except Exception as exc:
                self.controller.disable_trading(
                    f"Roll bracket checkpoint failed for {state.series_key}: {exc}"
                )

        try:
            self.book.checkpoint_roll_brackets(state, confirmed)
        except Exception:
            self._saving.pop(state.generation, None)
            raise

    @staticmethod
    def _same_terms(order: ibi.Order, expected: ibi.Order) -> bool:
        return all(
            getattr(order, name) == getattr(expected, name)
            for name in (
                "action",
                "orderType",
                "totalQuantity",
                "tif",
                "outsideRth",
                "ocaGroup",
                "ocaType",
                "adjustedOrderType",
                *_exit_fields(expected.orderType, expected.adjustedOrderType),
            )
        )

    def _unchanged(self, state: RollState) -> bool:
        if not self._safe(state) or not self._broker_orders_known(state):
            return False
        for p in state.participants:
            key = p.signal_key or ""
            group = state.brackets.get(key)
            if (
                not self._held(p, state.old_contract)
                or (p.filled_quantity and not group)
                or any(
                    not group or info.orderId not in group.pending
                    for info in self.book.orders.unsettled_exits(key)
                )
            ):
                self._block(state, "Frozen roll holding or protection changed")
                return False
            if not group:
                continue
            for term in group.terms.values():
                info = self.book.orders.by_id(term.order.orderId)
                if (
                    not info
                    or not state._matches_old_exit(info)
                    or not self._same_terms(info.trade.order, term.order)
                    or info.trade.orderStatus.status
                    not in (
                        {"Submitted", "PreSubmitted", "PendingCancel"}
                        if info.orderId in group.pending
                        else {"Cancelled", "ApiCancelled"}
                    )
                ):
                    self._block(state, "Old protection cancellation is unconfirmed")
                    return False
        return True

    def _resume(self, state: RollState) -> None:
        current = self.book.rolls.for_series(state.series_key)
        if current and current.generation == state.generation:
            if current.stage is FutureRollStage.BLOCKED:
                self._stop_wait(current)
                self._detach(current)
                self.controller.request_reconciliation()
            elif current.stage == state.stage:
                self.advance(current)

    def _listen(self, info: OrderInfo, state: RollState) -> None:
        generation = self.controller.broker_generation

        def resume(trade: ibi.Trade, *args: object) -> None:
            if (
                generation == self.controller.broker_generation
                and trade.order.orderId == info.orderId
            ):
                self._defer(self._resume, state)

        self.book.bind_order_events(
            info.trade,
            id(self),
            statusEvent=resume,
            fillEvent=resume,
            filledEvent=resume,
            cancelledEvent=resume,
        )

    def _continue_cancellation(self, state: RollState) -> None:
        if not self._unchanged(state):
            return
        generation = self.controller.broker_generation
        for group in state.brackets.values():
            for order_id in group.pending:
                if (
                    order_id
                    not in state.brackets[group.participant.signal_key or ""].pending
                ):
                    continue
                info = self.book.orders.by_id(order_id)
                assert info is not None  # Verified by _unchanged after each callback.
                self._listen(info, state)
                if info.trade.orderStatus.status != "PendingCancel":
                    self.controller.cancel(info.trade)
                current = self.book.rolls.for_series(state.series_key)
                if (
                    generation != self.controller.broker_generation
                    or not current
                    or current.generation != state.generation
                    or current.stage != state.stage
                ):
                    return
                state = current
                if not self._unchanged(state):
                    return
        if state._cancelled():
            self._stop_wait(state)
            self.controller.verify_roll_positions(state, self._after_cancellation)
        else:
            self._wait(state)

    def _after_cancellation(self, state: RollState) -> None:
        if not state._cancelled() or not self._unchanged(state):
            return
        if state.net_quantity:
            self._checkpoint_submission(state)
        elif state.reference_price is not None:
            self.advance(
                self.book.update_roll(replace(state, stage=FutureRollStage.ROLL_FILLED))
            )
        elif not any(p.filled_quantity for p in state.participants):
            self._complete(state)

    def onRollCancelledEvent(self, trade: ibi.Trade, series_key: str) -> None:
        state = self.book.rolls.for_series(series_key)
        if state and state.roll_order_id == trade.order.orderId:
            self._defer(self._resume, state)

    def _observe_bag(self, state: RollState) -> None:
        info = self._roll_info(state)
        if info and info.terminal and info.rejected:
            if self._zero_rejection(info) and not (
                state.old_movement or state.new_movement
            ):
                self.controller.verify_roll_positions(state, self._restore)
            else:
                self._block(state, "Rejected BAG has conflicting execution evidence")
            return
        if info and info.active:
            self._bind_roll(info.trade, state.series_key)
            self._wait(state)
        else:
            self._recover_roll_order(state)

    @staticmethod
    def _zero_rejection(info: OrderInfo) -> bool:
        return (
            info.trade.orderStatus.status in {"Cancelled", "ApiCancelled"}
            and info.rejected
            and not (
                info.fills
                or info.trade.fills
                or info.required_quantity
                or info.trade.orderStatus.filled
                or info.execution_gap()
                or info.review_reason
                or info.discrepancy
            )
        )

    def _zero_rejection_for(self, state: RollState) -> bool:
        info = self._roll_info(state)
        return bool(
            info
            and self._zero_rejection(info)
            and not state.old_movement
            and not state.new_movement
        )

    def _restore(self, state: RollState) -> None:
        if not self._zero_rejection_for(state) or not state._cancelled():
            self._block(state, "Cannot verify rejected BAG")
            return
        if self._unchanged(state):
            pending = replace(
                state,
                stage=FutureRollStage.RESTORING,
                brackets={
                    k: (
                        replace(g, restoring=True)
                        if g.participant.filled_quantity
                        else g
                    )
                    for k, g in state.brackets.items()
                },
            )
            self._checkpoint_brackets(pending, self._send_brackets)

    def _after_roll_fill(self, state: RollState) -> None:
        if not self._safe(state):
            return
        if not state._cancelled():
            self._block(
                state, "Missing confirmed group cancellations or unsafe transfer"
            )
            return
        member = state.current_participant
        if not member:
            pending = replace(state, stage=FutureRollStage.CONFIRMING)
            self._checkpoint_brackets(pending, self._send_brackets)
            return
        if member.filled_quantity:
            try:
                self.book.transfer_signal_position(state)
            except ValueError as exc:
                self._block(state, str(exc))
                return
            state = state._with_exits(replace(state._current_exits, transferred=True))
        self.advance(
            self.book.update_roll(
                replace(state, participant_index=state.participant_index + 1)
            )
        )

    def _expected_order(
        self, state: RollState, group: RollBrackets, term: ProtectionTerms
    ) -> ibi.Order:
        if group.restoring:
            options = ibi.util.dataclassNonDefaults(term.order)
            _filter_exit_prices(options)
            return ibi.Order(
                **{
                    **options,
                    "orderId": 0,
                    "permId": 0,
                    "clientId": 0,
                    "orderRef": "",
                    "parentId": 0,
                    "parentPermId": 0,
                    "ocaGroup": group.oca_group,
                    "transmit": True,
                }
            )
        details = self.controller.contract_registry.get_details(state.new_contract)
        if (
            not details
            or finite_number(details.minTick, "tick") <= 0
            or state.reference_price is None
        ):
            raise ValueError("Missing destination tick or spread")
        return self._replacement_order(
            term, state.reference_price, group.oca_group, details.minTick
        )

    def _send_brackets(self, state: RollState) -> None:
        """Only the live checkpoint continuation may submit this batch."""
        restoring = state.stage is FutureRollStage.RESTORING
        contract = state.old_contract if restoring else state.new_contract
        generation = self.controller.broker_generation
        for index, p in enumerate(state.participants):
            if not p.filled_quantity:
                continue
            key = p.signal_key or ""
            group = state.brackets[key]
            for role in ("STOP_LOSS", "TAKE_PROFIT"):
                term = group.terms.get(role)
                if not term:
                    continue
                if not self._safe(state) or not self._broker_orders_known(state):
                    return
                if (
                    not self._held(p, contract)
                    or (restoring and not self._zero_rejection_for(state))
                    or any(
                        t.orderId not in state.brackets[key].replacements.values()
                        for t in self.book.orders.unsettled_exits(key)
                    )
                ):
                    self._block(
                        state, "Holding or order changed during roll bracket submission"
                    )
                    return
                order = self._expected_order(state, group, term)
                trade = self.controller.trade(
                    contract,
                    order,
                    role=role,
                    execution_model_name=p.execution_model_name,
                    signal_key=key,
                    position_id=p.position_id,
                    params={
                        **term.params,
                        **state._order_params(),
                        "roll_participant": index,
                    },
                )
                current = self.book.rolls.for_series(state.series_key)
                if (
                    generation != self.controller.broker_generation
                    or not current
                    or current.generation != state.generation
                    or current.stage != state.stage
                ):
                    return
                if (
                    not trade
                    or current.brackets[key].replacements.get(role)
                    != trade.order.orderId
                ):
                    self._block(current, "Unverified roll bracket submission")
                    return
                state = current
                registered = self.book.orders.by_id(trade.order.orderId)
                assert registered is not None
                self._listen(registered, state)
                if registered.fills or not self._held(p, contract):
                    self._confirm_brackets(state)
                    return
        self._confirm_brackets(state)

    def _confirm_brackets(self, state: RollState, *, verified: bool = False) -> None:
        if not self._safe(state) or not self._broker_orders_known(state):
            return
        restoring = state.stage is FutureRollStage.RESTORING
        if restoring and not self._zero_rejection_for(state):
            self._block(state, "Conflicting BAG evidence during restoration")
            return
        if not restoring and not self._ready_to_transfer(state):
            return
        if not state._cancelled() or any(
            not (original := self.book.orders.by_id(term.order.orderId))
            or not state._matches_old_exit(original)
            or original.trade.orderStatus.status not in {"Cancelled", "ApiCancelled"}
            for group in state.brackets.values()
            for term in group.terms.values()
        ):
            self._block(state, "Missing old cancellations")
            return
        waiting = False
        for member in state.participants:
            key = member.signal_key or ""
            if not member.filled_quantity:
                if not self._held(
                    member, state.old_contract
                ) or self.book.orders.unsettled_exits(key):
                    self._block(
                        state, f"Flat roll participant or exits changed for {key}"
                    )
                    return
                continue
            group = state.brackets[key]
            if group.restoring != restoring or group.transferred == restoring:
                self._block(state, "Inconsistent roll bracket phase")
                return
            if any(
                info.orderId not in group.replacements.values()
                for info in self.book.orders.unsettled_exits(key)
            ):
                self._block(state, f"Competing roll exits for {key}")
                return
            outcome = self._check_group(state, key, group)
            if outcome is None:
                return
            waiting |= not outcome
        if waiting:
            self._wait(state)
        elif not verified:
            self.controller.verify_roll_positions(
                state, partial(self._confirm_brackets, verified=True)
            )
        elif restoring:
            reason = (
                "BAG rejected, restored exit filled, remaining brackets verified"
                if any(g.filled for g in state.brackets.values())
                else "BAG rejected, original brackets restored"
            )
            self._block(state, reason)
        else:
            self._complete(state)

    def _check_group(
        self, state: RollState, key: str, group: RollBrackets
    ) -> bool | None:
        """Return readiness, or None after blocking for review."""
        contract = state.old_contract if group.restoring else state.new_contract
        position = self.book.positions.for_signal(key)
        size = abs(group.participant.filled_quantity)
        orders = []
        for role, term in group.terms.items():
            info = self.book.orders.by_id(group.replacements.get(role, 0))
            if (
                not info
                or not state._matches(info, role)
                or info.execution_gap()
                or info.review_reason
                or info.discrepancy
                or not self._same_terms(
                    info.trade.order, self._expected_order(state, group, term)
                )
            ):
                self._block(state, f"Unverified {role} for {key}")
                return None
            self._listen(info, state)
            orders.append(info)
        filled = [info for info in orders if info.fills]
        if filled:
            if (
                len(filled) != 1
                or (filled[0].terminal and not group.filled)
                or not position
                or position.filled_quantity
                or position.contract != contract
                or sum(f.execution.shares for f in filled[0].fills) != size
            ):
                remaining = {i.orderId: i.trade.remaining() for i in orders}
                self._block(
                    state,
                    f"Partial or conflicting exit for {key}, check excess working quantities {remaining}",
                )
                return None
        elif not self._held(group.participant, contract):
            self._block(state, f"Holding changed for {key}")
            return None
        # Execution accounting precedes Filled. Cancel the sibling now, but
        # keep the roll until the winner's status also confirms completion.
        ready = not filled or group.filled
        for info in orders:
            if info.fills:
                continue
            status = info.trade.orderStatus.status
            if self._zero_rejection(info) and not group.restoring:
                continue
            if (
                filled
                and status in {"Cancelled", "ApiCancelled"}
                and not info.required_quantity
            ):
                continue
            if status in {"PendingCancel", "PendingSubmit"}:
                ready = False
            elif (
                status not in {"Submitted", "PreSubmitted"}
                or info.trade.orderStatus.remaining != size
                or info.trade.remaining() != size
            ):
                self._block(state, f"Unconfirmed {info.role} for {key}")
                return None
            if filled and status != "PendingCancel":
                self.controller.cancel(info.trade)
                ready = False
        return ready

    @staticmethod
    def _replacement_order(
        info: ProtectionTerms,
        roll_price: float,
        oca_group: str,
        tick: float,
    ) -> ibi.Order:
        options = ibi.util.dataclassNonDefaults(info.order)
        for key in (
            "orderId",
            "permId",
            "softDollarTier",
            "clientId",
            "orderRef",
            "transmit",
            "parentId",
            "parentPermId",
        ):
            options.pop(key, None)
        options["ocaGroup"] = oca_group
        if info.order.ocaType:
            options["ocaType"] = info.order.ocaType
        if options.get("orderType") == "FIX PEGGED":
            options["orderType"] = "TRAIL"
            options["auxPrice"] = misc.round_tick(
                (
                    info.params.get("trail_multiple")
                    or info.params.get("adjusted_multiple")
                )
                * info.params["sl_points"],
                info.params["min_tick"],
            )
        _translate_exit_prices(options, roll_price, tick)
        return ibi.Order(**options)


_EXIT_PRICES = {
    "lmtPrice",
    "auxPrice",
    "trailStopPrice",
    "trailingPercent",
    "triggerPrice",
    "adjustedStopPrice",
    "adjustedStopLimitPrice",
    "adjustedTrailingAmount",
    "adjustableTrailingUnit",
    "lmtPriceOffset",
}


def _exit_fields(kind: str, adjustment: str) -> dict[str, bool]:
    """Map applicable fields to whether they are absolute price levels."""
    fields = {}
    if kind in {"LMT", "STP LMT"}:
        fields["lmtPrice"] = True
    if kind in {"STP", "STP LMT"}:
        fields["auxPrice"] = True
    if kind in {"TRAIL", "FIX PEGGED"}:
        fields.update(trailStopPrice=True, auxPrice=False, trailingPercent=False)
    if kind == "STP LMT" or adjustment == "STP LMT":
        fields["lmtPriceOffset"] = False
    if adjustment:
        fields.update(triggerPrice=True, adjustedStopPrice=True)
        if adjustment == "STP LMT":
            fields["adjustedStopLimitPrice"] = True
        if adjustment == "TRAIL":
            fields.update(adjustedTrailingAmount=False, adjustableTrailingUnit=False)
    return fields


def _filter_exit_prices(options: dict[str, Any]) -> dict[str, bool]:
    fields = _exit_fields(options["orderType"], options.get("adjustedOrderType", ""))
    for name in _EXIT_PRICES - fields.keys():
        options.pop(name, None)
    return fields


def _translate_exit_prices(options: dict[str, Any], spread: float, tick: float) -> None:
    """Translate only applicable absolute prices, including zero and negative levels."""
    for name, absolute in _filter_exit_prices(options).items():
        if (
            absolute
            and options.get(name, ibi.util.UNSET_DOUBLE) != ibi.util.UNSET_DOUBLE
        ):
            options[name] = misc.round_tick(options[name] + spread, tick)


__all__ = [
    "SignalFutureRollExecutor",
    "ContractFutureRollExecutor",
    "FutureRollExecutor",
    "FutureRollStage",
    "RollHolding",
    "RollParticipant",
    "RollState",
]
