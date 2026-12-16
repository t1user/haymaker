"""Recoverable mode-specific futures-roll execution."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
from itertools import combinations
from math import isclose, isnan
from typing import TYPE_CHECKING, Any, ClassVar
from uuid import uuid4

import eventkit as ev  # type: ignore
import ib_insync as ibi

from ... import misc
from ...book.positions import STOP_TYPES, compatible_exits
from ...book.rolls import ProtectionTerms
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

    def _submit_roll(self, state: RollState, participant: RollParticipant) -> None:
        combo = self.make_combo(state.old_contract, state.new_contract)
        identity = participant.signal_key or str(state.old_contract.conId)
        params = {
            **state._order_params(),
            "old_contract": state.old_contract,
            "new_contract": state.new_contract,
        }
        trade = self.controller.trade(
            combo,
            ibi.MarketOrder(
                "BUY" if participant.filled_quantity > 0 else "SELL",
                abs(participant.filled_quantity),
            ),
            role=StandardOrderRole.ROLL,
            execution_model_name=self.name,
            signal_key=participant.signal_key,
            position_id=participant.position_id,
            params=params,
        )
        if trade is None:
            self._block(state, f"Roll submission failed for {identity!r}")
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

        def advance() -> None:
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
        self.book.update_roll(blocked)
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
            old_protection_order_ids=(),
            replacement_stop_order_id=None,
            replacement_take_profit_order_id=None,
            failure_reason=None,
            updated_at=datetime.now(timezone.utc),
        )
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
        self._submit_roll(planned, participant)

    def _after_roll_fill(self, state: RollState) -> None:
        current = self.book.rolls.for_series(state.series_key)
        if current is None or current.stage is not FutureRollStage.ROLL_FILLED:
            return
        if not all(p._balanced() for p in current.participants):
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
    submits only the deterministic broker-net BAG work, applies a market spread
    price to offset signals, and preserves each signal and ``position_id``.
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
        """Create a signal queue with only the broker-net subset traded."""

        physical_signals = self._physical_signals(holdings)
        participants = tuple(
            RollParticipant(
                signal_key=holding.signal_key,
                execution_model_name=holding.execution_model_name,
                filled_quantity=holding.filled_quantity,
                position_id=holding.position_id,
                requires_trade=holding.signal_key in physical_signals,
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

    @staticmethod
    def _physical_signals(
        holdings: Sequence[RollHolding], *, total: float | None = None
    ) -> set[str | None]:
        """Choose the smallest deterministic signal subset equal to broker net."""

        net = sum(holding.filled_quantity for holding in holdings)
        if total is None:
            total = net
        if not total:
            return set()
        if isclose(net, total, rel_tol=0.0, abs_tol=1e-12) and all(
            (holding.filled_quantity > 0) == (total > 0) for holding in holdings
        ):
            return {holding.signal_key for holding in holdings}
        for size in range(1, len(holdings) + 1):
            for selected in combinations(holdings, size):
                if isclose(
                    sum(holding.filled_quantity for holding in selected),
                    total,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                ):
                    return {holding.signal_key for holding in selected}
        raise ValueError("Logical signals cannot be attributed to broker net")

    def advance(self, state: RollState) -> None:
        """Advance the current signal through trade and protection stages."""

        if state.terminal:
            return
        if state.stage is FutureRollStage.SUBMITTING_ROLL:
            if self._submitting.get(state.series_key) is state:
                return
            reason = "Unverified signal roll submission requires broker review"
            self._block(state, reason)
            raise RuntimeError(reason)
        if state.stage is FutureRollStage.ROLL_ORDER_ACTIVE:
            self._recover_roll_order(state)
            return
        if state.stage is FutureRollStage.ROLL_FILLED:
            self._after_roll_fill(state)
            return
        if state.stage is FutureRollStage.LOADING_REFERENCE_PRICE:
            self._request_reference_price(state)
            return
        if state.stage is FutureRollStage.CANCELLING_PROTECTION:
            self._continue_cancellation(state)
            return
        if state.stage is FutureRollStage.INSTALLING_STOP:
            self._continue_stop_installation(state)
            return
        if state.stage is FutureRollStage.INSTALLING_TAKE_PROFIT:
            self._continue_take_profit_installation(state)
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
        participant = state.current_participant
        if participant is None:
            self._complete(state)
        elif not participant.filled_quantity:
            self._finish_participant(state)
        elif participant.requires_trade:
            self._checkpoint_submission(state)
        else:
            self._request_reference_price(state)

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
        self.book.check_writable()
        controller = self.controller
        if (
            generation != controller.broker_generation
            or controller.sync_interrupted() is not None
            or controller.reset
            or controller.zero
            or controller.nuke
            or self.book.safety.for_contract(state.old_contract)
            or self.book.safety.for_contract(state.new_contract)
            or any(
                self.book.safety.for_signal(p.signal_key or "")
                for p in state.participants
            )
        ):
            self.book.update_roll(
                replace(
                    state,
                    stage=FutureRollStage.PLANNED,
                    updated_at=datetime.now(timezone.utc),
                )
            )
            return
        refreshed = self._refresh_pending(state)
        if refreshed is None:
            return
        if refreshed is not state:
            self.advance(refreshed)
            return
        participant = state.current_participant
        assert participant is not None
        self._submit_roll(state, participant)

    def _refresh_pending(self, state: RollState) -> RollState | None:
        """Reconcile all unprocessed positions before planning any broker work.

        Completed non-trading participants may offset remaining physical work.
        Preserve that offset when rebuilding the subset, not just the current
        participant's filled_quantity. Zero non-trading entries retain notification
        attribution for positions closed while waiting.
        """
        remaining = state.participants[state.participant_index :]
        active_work = tuple(
            info
            for participant in remaining
            for info in self.book.orders.outstanding_adjustments(
                signal_key=participant.signal_key
            )
        )
        if active_work:
            waiting = self.book.update_roll(
                replace(
                    state,
                    stage=FutureRollStage.WAITING_FOR_ACTIVE_WORK,
                    updated_at=datetime.now(timezone.utc),
                )
            )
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
                replace(
                    participant,
                    filled_quantity=position.filled_quantity,
                    requires_trade=False,
                )
            )
        completed = tuple(state.participants[: state.participant_index])
        holdings = tuple(
            RollHolding(
                contract=state.old_contract,
                filled_quantity=p.filled_quantity,
                execution_model_name=p.execution_model_name,
                signal_key=p.signal_key,
                position_id=p.position_id,
            )
            for p in pending
            if p.filled_quantity
        )
        net = sum(p.filled_quantity for p in pending) + sum(
            p.filled_quantity for p in completed if not p.requires_trade
        )
        try:
            physical = self._physical_signals(holdings, total=net)
        except ValueError:
            self._block(
                state,
                "Changed signal quantities cannot preserve completed roll offsets",
            )
            return None
        participants = completed + tuple(
            replace(p, requires_trade=p.signal_key in physical) for p in pending
        )
        if participants == state.participants and state.stage in {
            FutureRollStage.PLANNED,
            FutureRollStage.SUBMITTING_ROLL,
        }:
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
            self._load_reference_price(state.series_key),
            name=f"future-roll-price-{state.series_key}",
        )

    async def _load_reference_price(self, series_key: str) -> None:
        state = self.book.rolls.for_series(series_key)
        if state is None or state.stage is not FutureRollStage.LOADING_REFERENCE_PRICE:
            self._reference_price_tasks.discard(series_key)
            return
        combo = self.make_combo(state.old_contract, state.new_contract)
        ticker = self.controller.ib.reqMktData(combo, "221")
        try:
            price = float("nan")
            for _ in range(500):
                price = ticker.marketPrice()
                if not isnan(price):
                    break
                await asyncio.sleep(0.01)
            if self.book.rolls.for_series(series_key) is not state:
                return
            if isnan(price):
                self._block(state, "No combo price for logical roll adjustment")
                return
            moved = self.book.update_roll(
                replace(
                    state,
                    stage=FutureRollStage.ROLL_FILLED,
                    reference_price=price,
                    updated_at=datetime.now(timezone.utc),
                )
            )
            self._after_roll_fill(moved)
        finally:
            self.controller.ib.cancelMktData(combo)
            self._reference_price_tasks.discard(series_key)

    def _after_roll_fill(self, state: RollState) -> None:
        current = self.book.rolls.for_series(state.series_key)
        if current is None or current.stage is not FutureRollStage.ROLL_FILLED:
            return
        state = current
        participant = state.current_participant
        if participant is None or participant.signal_key is None:
            self._block(state, "Filled signal roll has no signal participant")
            return
        if state.reference_price is None or not participant._balanced():
            self._block(state, "Signal roll lacks complete normalized Fill evidence")
            return
        position = self.book.positions.for_signal(participant.signal_key)
        protections = self.book.orders.unsettled_exits(participant.signal_key)
        if (
            position is None
            or position.contract != state.old_contract
            or position.position_id != participant.position_id
            or position.execution_model_name != participant.execution_model_name
            or position.filled_quantity != participant.filled_quantity
            or not compatible_exits(position, protections)
            or any(
                info.fills
                or info.trade.orderStatus.status
                not in {ibi.OrderStatus.Submitted, ibi.OrderStatus.PreSubmitted}
                for info in protections
            )
        ):
            self._block(state, "Ambiguous old roll protection or changed holding")
            return
        cancelling = self.book.update_roll(
            replace(
                state,
                stage=FutureRollStage.CANCELLING_PROTECTION,
                old_protection_order_ids=tuple(info.orderId for info in protections),
                protection_terms={
                    info.role: ProtectionTerms.capture(info) for info in protections
                },
                updated_at=datetime.now(timezone.utc),
            )
        )
        self._continue_cancellation(cancelling)

    def _cancel_protection(self, info: OrderInfo, series_key: str) -> None:
        """Bind recovery callback and request cancellation of old protection."""

        if not info.active:
            return
        self.book.bind_order_events(
            info.trade,
            (id(self), "cancel"),
            cancelledEvent=partial(
                self.onProtectionCancelledEvent, series_key=series_key
            ),
        )

        self.controller.cancel(info.trade)

    def onProtectionCancelledEvent(self, trade: ibi.Trade, series_key: str) -> None:
        """Continue once an old protective order is terminal."""

        state = self.book.rolls.for_series(series_key)
        if state is not None:
            self._defer(self._continue_cancellation, state)

    def _continue_cancellation(self, state: RollState) -> None:
        current = self.book.rolls.for_series(state.series_key)
        if (
            current is None
            or current.stage is not FutureRollStage.CANCELLING_PROTECTION
        ):
            return
        state = current
        if state.old_protection_order_ids:
            for order_id in state.old_protection_order_ids:
                info = self.book.orders.by_id(order_id)
                if info is None or not info.active or not state._matches_old_exit(info):
                    self._block(state, "Old protection cancellation is unconfirmed")
                    return
                self._cancel_protection(info, state.series_key)
                # A synchronous cancellation can already have advanced the roll.
                current = self.book.rolls.for_series(state.series_key)
                if current is not state:
                    if (
                        current
                        and current.stage == FutureRollStage.CANCELLING_PROTECTION
                    ):
                        self._defer(self._continue_cancellation, current)
                    return
            return
        try:
            self.book.transfer_signal_position(state)
        except ValueError as exc:
            self._block(state, str(exc))
            return
        if StandardOrderRole.STOP_LOSS in state.protection_terms:
            self._install_stop(state)
        else:
            self._install_take_profit(state, None)

    def _install_stop(self, state: RollState) -> None:
        stop_info = state.protection_terms.get(StandardOrderRole.STOP_LOSS)
        participant = state.current_participant
        if stop_info is None or participant is None or state.reference_price is None:
            self._block(state, "Critical stop evidence is unavailable")
            return
        position = self.book.positions.for_signal(participant.signal_key or "")
        if (
            position is None
            or position.position_id != participant.position_id
            or position.contract != state.new_contract
            or position.filled_quantity != participant.filled_quantity
            or position.execution_model_name != participant.execution_model_name
            or state.old_protection_order_ids
            or self.book.orders.active(
                signal_key=participant.signal_key, role=StandardOrderRole.STOP_LOSS
            )
        ):
            self._block(state, "Cannot verify held position for replacement stop")
            return
        details = self.controller.contract_registry.get_details(state.new_contract)
        if details is None or finite_number(details.minTick, "destination tick") <= 0:
            self._block(state, "Destination minimum tick is unavailable")
            return
        pending = self.book.update_roll(
            replace(
                state,
                stage=FutureRollStage.INSTALLING_STOP,
                updated_at=datetime.now(timezone.utc),
            )
        )
        oca_group = str(uuid4())
        order = self._replacement_order(
            stop_info,
            state.reference_price,
            oca_group,
            details.minTick,
        )
        params = {
            **dict(stop_info.params),
            **pending._order_params(),
        }
        trade = self.controller.trade(
            pending.new_contract,
            order,
            role=StandardOrderRole.STOP_LOSS,
            execution_model_name=participant.execution_model_name,
            signal_key=participant.signal_key,
            position_id=participant.position_id,
            params=params,
        )
        if trade is None:
            self._block(pending, "Replacement stop submission failed")
            return
        installed = self.book.rolls.for_series(state.series_key)
        if (
            installed is None
            or installed.replacement_stop_order_id != trade.order.orderId
        ):
            self._block(pending, "Replacement stop registration is inconsistent")
            return
        self._continue_stop_installation(installed)

    def _replacement_info(
        self, state: RollState, role: StandardOrderRole
    ) -> OrderInfo | None:
        order_id = (
            state.replacement_stop_order_id
            if role is StandardOrderRole.STOP_LOSS
            else state.replacement_take_profit_order_id
        )
        if order_id is None:
            return None
        info = self.book.orders.by_id(order_id)
        return (
            info
            if info
            and state._matches(info, role)
            and not (info.discrepancy or info.review_reason or info.execution_gap())
            else None
        )

    def _continue_stop_installation(self, state: RollState) -> None:
        self._continue_replacement(state, StandardOrderRole.STOP_LOSS)

    def _continue_take_profit_installation(self, state: RollState) -> None:
        self._continue_replacement(state, StandardOrderRole.TAKE_PROFIT)

    def _continue_replacement(
        self, expected: RollState, role: StandardOrderRole
    ) -> None:
        """Accept only a verified working exit, a settled rejection or a full exit."""
        state = self.book.rolls.for_series(expected.series_key)
        if (
            not state
            or state.stage != expected.stage
            or state.generation != expected.generation
            or state.participant_index != expected.participant_index
            or state.replacement_stop_order_id != expected.replacement_stop_order_id
            or state.replacement_take_profit_order_id
            != expected.replacement_take_profit_order_id
        ):
            return
        participant = state.current_participant
        if not participant or not participant.signal_key:
            self._block(state, "Missing replacement participant")
            return
        position = self.book.positions.for_signal(participant.signal_key)
        if state.replacement_filled:
            if (
                position
                and not position.filled_quantity
                and position.contract == state.new_contract
            ):
                self._finish_participant(state)
            else:
                self._block(
                    state, "Replacement fill conflicts with destination holding"
                )
            return
        info = self._replacement_info(state, role)
        if info and info.fills:
            self._block(state, f"Partial destination exit requires review: {role}")
            return
        if (
            not info
            or not position
            or position.contract != state.new_contract
            or position.position_id != participant.position_id
            or position.execution_model_name != participant.execution_model_name
            or position.filled_quantity != participant.filled_quantity
        ):
            self._block(state, f"Cannot verify replacement {role} or holding")
            return
        status = info.trade.orderStatus.status
        rejected = info.rejected and info.terminal
        if not rejected and status not in {
            ibi.OrderStatus.PreSubmitted,
            ibi.OrderStatus.Submitted,
        }:
            if info.terminal or status == ibi.OrderStatus.Inactive:
                self._block(state, f"Unconfirmed replacement {role} outcome")
                return

            def resume(trade: ibi.Trade) -> None:
                if trade.order.orderId == info.orderId:
                    self._defer(self._continue_replacement, state, role)

            self.book.bind_order_events(
                info.trade,
                id(self),
                statusEvent=resume,
                fillEvent=lambda trade, fill: resume(trade),
                filledEvent=resume,
                cancelledEvent=resume,
            )
            return
        survivors = [] if rejected else [info]
        if role == StandardOrderRole.TAKE_PROFIT and state.replacement_stop_order_id:
            stop = self._replacement_info(state, StandardOrderRole.STOP_LOSS)
            if not stop:
                self._block(state, "Replacement stop disappeared before take-profit")
                return
            if not (stop.terminal and stop.rejected and not stop.fills):
                survivors.append(stop)
        if not compatible_exits(position, tuple(survivors)):
            self._block(state, "Inconsistent replacement exit terms")
            return
        if role == StandardOrderRole.STOP_LOSS:
            self._install_take_profit(state, None if rejected else info)
        else:
            self._finish_participant(state)

    def _install_take_profit(
        self, state: RollState, stop_info: OrderInfo | None
    ) -> None:
        take_profit = state.protection_terms.get(StandardOrderRole.TAKE_PROFIT)
        if take_profit is None:
            self._finish_participant(state)
            return
        participant = state.current_participant
        if participant is None or not participant.signal_key:
            self._block(state, "Take-profit participant is missing")
            return
        position = self.book.positions.for_signal(participant.signal_key)
        if (
            state.reference_price is None
            or not position
            or position.position_id != participant.position_id
            or position.contract != state.new_contract
            or position.execution_model_name != participant.execution_model_name
            or position.filled_quantity != participant.filled_quantity
            or (
                stop_info
                and (not compatible_exits(position, (stop_info,)) or stop_info.fills)
            )
            or self.book.orders.active(
                signal_key=participant.signal_key, role=StandardOrderRole.TAKE_PROFIT
            )
        ):
            self._block(state, "Cannot verify protection for replacement take-profit")
            return
        details = self.controller.contract_registry.get_details(state.new_contract)
        if details is None or finite_number(details.minTick, "destination tick") <= 0:
            self._block(state, "Destination minimum tick is unavailable")
            return
        pending = self.book.update_roll(
            replace(
                state,
                stage=FutureRollStage.INSTALLING_TAKE_PROFIT,
                updated_at=datetime.now(timezone.utc),
            )
        )
        order = self._replacement_order(
            take_profit,
            state.reference_price,
            stop_info.trade.order.ocaGroup if stop_info else str(uuid4()),
            details.minTick,
        )
        if stop_info:
            order.ocaType = stop_info.trade.order.ocaType
        params = {
            **dict(take_profit.params),
            **pending._order_params(),
        }
        trade = self.controller.trade(
            pending.new_contract,
            order,
            role=StandardOrderRole.TAKE_PROFIT,
            execution_model_name=participant.execution_model_name,
            signal_key=participant.signal_key,
            position_id=participant.position_id,
            params=params,
        )
        if trade is None:
            self._block(pending, "Take-profit replacement submission failed")
            return
        installed = self.book.rolls.for_series(state.series_key)
        if (
            not installed
            or installed.replacement_take_profit_order_id != trade.order.orderId
        ):
            self._block(pending, "Replacement take-profit registration is inconsistent")
            return
        self._continue_take_profit_installation(installed)

    def _finish_participant(self, state: RollState) -> None:
        current = self.book.rolls.for_series(state.series_key)
        if (
            current is None
            or current.participant_index != state.participant_index
            or current.generation != state.generation
            or current.terminal
        ):
            return
        state = current
        if not all(
            p._balanced() for p in state.participants[: state.participant_index + 1]
        ):
            self._block(state, "Incomplete roll leg evidence")
            return
        index = state.participant_index + 1
        if index >= len(state.participants):
            self._complete(state)
            return
        next_state = self.book.update_roll(
            replace(
                state,
                participant_index=index,
                stage=FutureRollStage.PLANNED,
                protection_terms={},
                replacement_filled=False,
                roll_order_id=None,
                old_protection_order_ids=(),
                replacement_stop_order_id=None,
                replacement_take_profit_order_id=None,
                reference_price=None,
                failure_reason=None,
                updated_at=datetime.now(timezone.utc),
            )
        )
        self.advance(next_state)

    @staticmethod
    def _replacement_order(
        info: ProtectionTerms,
        roll_price: float,
        oca_group: str,
        tick: float,
    ) -> ibi.Order:
        options = ibi.util.dataclassNonDefaults(info.order)
        for key in ("orderId", "permId", "softDollarTier", "clientId"):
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


def _translate_exit_prices(options: dict[str, Any], spread: float, tick: float) -> None:
    """Translate absolute prices once. TRAIL auxPrice is a distance."""
    fields = ["lmtPrice", "trailStopPrice", "triggerPrice", "adjustedStopPrice"]
    if options.get("orderType") in {"STP", "STP LMT"}:
        fields.append("auxPrice")
    for name in fields:
        if options.get(name, ibi.util.UNSET_DOUBLE) != ibi.util.UNSET_DOUBLE:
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
