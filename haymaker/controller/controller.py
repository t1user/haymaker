"""Broker submission, execution accounting, and reconciliation boundary."""

from __future__ import annotations

import asyncio
import datetime
import itertools
import logging
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import partial
from typing import Any, Literal, Self
from uuid import uuid4

import eventkit as ev  # type: ignore
import ib_insync as ibi

from haymaker import misc
from haymaker.base import Atom
from haymaker.book import FutureRollStage, OrderInfo, RollState
from haymaker.book.manual import ManualClose
from haymaker.book.metadata import DecisionMetadata
from haymaker.book.positions import SignalTarget, compatible_exits, sum_quantities
from haymaker.book.targets import ContractTarget
from haymaker.book.rolls import ProtectionTerms
from haymaker.book.orders import (
    EMERGENCY_CLOSE,
    OrderAttribution,
    OrderIdentityError,
    _trade_order_id,
    submitted_quantity,
)
from haymaker.validators import finite_number, ib_contract, qualified_contract
from haymaker.enums import ExecutionMode
from haymaker.components.messages import PositionTarget, StandardOrderRole
from haymaker.supervisor.codes import SUPERVISOR_OWNED_BROKER_CODES
from haymaker.trader import Trader

from .future_roller import FutureRoller
from .order_events import order_failure, submission_rejected
from .reset import EmergencyReset, Reset
from .sync_brackets import MissingBracketsPolicy
from ..flex import FlexClient
from .sync_coordinator import (
    SyncBrokenStateError,
    SyncCoordinator,
    SyncRequests,
    BrokerPositionStatus,
    verify_broker_position_source,
)

log = logging.getLogger(__name__)


class ControllerError(ValueError):
    """Raised when Controller policy configuration is invalid."""


class SyncOutcome(Enum):
    """Result of one Controller synchronization cycle."""

    OK = auto()
    FAILED = auto()
    ABORTED = auto()
    DEFERRED = auto()

    def __bool__(self) -> bool:
        return self is SyncOutcome.OK


def _broker_messages_to_ignore(
    codes: tuple[int, ...] | list[int],
) -> tuple[int, ...]:
    return tuple(sorted(set(codes) | SUPERVISOR_OWNED_BROKER_CODES))


@dataclass(eq=False)
class Controller(Atom):
    """Own broker order submission, fill accounting, and reconciliation.

    ExecutionModels call :meth:`trade` with explicit role, stable model name,
    and optional signal execution attribution. Controller registers complete Trade
    evidence in Book immediately after broker submission, applies Fill and
    commission callbacks, writes the Book-owned blotter, and verifies accepted
    absolute targets after a delay.

    ``position_mismatch_policy`` defaults to ``"fail"``: unexplained broker
    position differences disable trading without rewriting Book positions.
    ``"correct"`` opts into inferred signal execution position/target corrections.
    """

    trader: Trader
    reset: bool = False
    zero: bool = False
    nuke: bool = False
    log_order_events: bool = False
    sync_frequency: int = 900
    health_check_frequency: int = 0
    execution_verification_delay: int = 0
    execution_verification_max_retries: int = 5
    broker_request_timeout: int = 10
    commission_timeout: float = 30
    sync_max_attempts: int = 3
    sync_resync_delay: float = 1
    position_mismatch_policy: Literal["correct", "fail"] = "fail"
    cancel_unknown_trades: bool = False
    missing_brackets: MissingBracketsPolicy = "ignore"
    ignore_errors: tuple[int, ...] | list[int] = field(default_factory=tuple)
    future_roll_time: tuple[int, int] | None = None
    health_check_observables: list[list[Callable[[], bool]]] = field(
        default_factory=list
    )
    flex_client: FlexClient | None = field(default=None, init=False, repr=False)
    broker_generation: int = field(default=0, init=False)
    _broker_ready: bool = field(default=False, init=False, repr=False)
    _suspended: bool = field(default=False, init=False, repr=False)
    _broker_account: str | None = field(default=None, init=False, repr=False)
    _unknown_cancellations: list[ibi.Trade] = field(
        default_factory=list, init=False, repr=False
    )
    _extra_sync: asyncio.Task[None] | None = field(default=None, init=False, repr=False)
    _scheduled: bool = field(default=False, init=False)
    _deadline: asyncio.TimerHandle | None = field(default=None, init=False)
    _scheduled_generation: int | None = field(default=None, init=False)
    _sync_requested: bool = field(default=False, init=False)
    _roll_after_sync: bool = field(default=False, init=False)
    _sync_timer: ev.Timer | None = field(default=None, repr=False)
    _health_check_timer: ev.Timer | None = field(default=None, repr=False)
    _order_loggers: OrderLoggers | None = field(default=None, repr=False)
    _health_check_functions: list[Callable[[], bool]] = field(
        default_factory=list, repr=False
    )
    _health_check_triggers: dict[int, Callable[[], bool]] = field(
        default_factory=dict, repr=False
    )
    _new_position_lock: bool = False
    _trading_disabled: bool = False
    _trading_disabled_event: asyncio.Event = field(
        default_factory=asyncio.Event, init=False, repr=False
    )
    _position_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock, init=False, repr=False
    )
    _roll_checks: dict[str, asyncio.Task[None]] = field(
        default_factory=dict, init=False, repr=False
    )
    _sync_lock: asyncio.Lock = field(
        default_factory=asyncio.Lock, init=False, repr=False
    )
    _restart_before_correction: bool = True
    _sync_abort_event: asyncio.Event | None = field(default=None, repr=False)
    _future_roll_timer: ev.Event | None = field(default=None, init=False, repr=False)
    _adjustment_callbacks: dict[int, dict[object, Callable[[], None]]] = field(
        default_factory=dict, init=False, repr=False
    )
    _scheduled_adjustments: set[int] = field(
        default_factory=set, init=False, repr=False
    )
    _protection_recovery: dict[
        str, tuple[Callable[[], None], Callable[[], bool] | None]
    ] = field(default_factory=dict, init=False, repr=False)
    _execution_mode: ExecutionMode | None = field(default=None, init=False, repr=False)
    _commission_waits: dict[int, asyncio.TimerHandle | None] = field(
        default_factory=dict, init=False, repr=False
    )
    _missing_fees: dict[int, float] = field(
        default_factory=dict, init=False, repr=False
    )
    future_roller: FutureRoller = field(init=False, repr=False)

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, Any],
        *,
        trader: Trader,
        health_check_observables: list[list[Callable[[], bool]]] | None = None,
    ) -> Self:
        """Construct a Controller from merged runtime configuration."""

        options = dict(values)
        startup = options.pop("startup", {})
        if not isinstance(startup, Mapping):
            raise TypeError("controller.startup must be a mapping")
        options.update(startup)
        roll_time = options.get("future_roll_time")
        if isinstance(roll_time, list):
            options["future_roll_time"] = tuple(roll_time)
        return cls(
            trader=trader,
            health_check_observables=health_check_observables or [],
            **options,
        )

    def __post_init__(self) -> None:
        Atom.__init__(self)
        self.book.on_persistence_failure(self.disable_trading)
        self.book.on_order_eviction(self.check_commission_completion)
        self._broker_account = self.book.account
        if reason := self.book.safety.review_reason:
            self.disable_trading(reason)
        self.future_roller = FutureRoller(self)
        self.ib.disconnectedEvent.connect(self.suspend_broker_work)
        self.ignore_errors = _broker_messages_to_ignore(self.ignore_errors)
        if finite_number(self.commission_timeout, "commission_timeout") <= 0:
            raise ControllerError("controller.commission_timeout must be positive")
        if self.position_mismatch_policy not in ("correct", "fail"):
            raise ControllerError(
                "controller.position_mismatch_policy must be correct or fail"
            )
        if self.missing_brackets not in ("ignore", "warn", "remove", "restore"):
            raise ControllerError(
                "controller.missing_brackets must be ignore, warn, remove, or restore"
            )
        self.ib.execDetailsEvent.connect(self.onExecDetailsEvent, self._log_event_error)
        self.ib.newOrderEvent.connect(self.onNewOrderEvent, self._log_event_error)
        self.ib.openOrderEvent.connect(self.onOpenOrderEvent, self._log_event_error)
        self.ib.orderModifyEvent.connect(self.onOrderModifyEvent, self._log_event_error)
        self.ib.orderStatusEvent.connect(self.onOrderStatusEvent, self._log_event_error)
        self.ib.orderStatusEvent.connect(self.log_order_status, self._log_event_error)
        self.ib.errorEvent.connect(self.onErrEvent, self._log_event_error)
        self.ib.commissionReportEvent.connect(
            self.onCommissionReport, self._log_event_error
        )
        if self.log_order_events:
            self._order_loggers = OrderLoggers(self.ib)
        if missing := self.verify_have_contracts_for_positions():
            log.critical("No qualified contracts for open position: %s", missing)

    def __str__(self) -> str:
        future_roll = "off"
        if self.book.auto_roll_futures and self.future_roll_time is not None:
            hour, minute = self.future_roll_time
            future_roll = f"{hour:02}:{minute:02} UTC"
        return (
            f"Controller<sync={self.sync_frequency}s, "
            f"health_check={self.health_check_frequency}s, "
            f"future_roll={future_roll}, "
            f"position_mismatch_policy={self.position_mismatch_policy}, "
            f"missing_brackets={self.missing_brackets}>"
        )

    def _log_event_error(self, event: ibi.Event, exception: Exception) -> None:
        if (
            isinstance(exception, OrderIdentityError)
            or event is self.ib.execDetailsEvent
        ):
            self.disable_trading(str(exception))
        super()._log_event_error(event, exception)

    @property
    def execution_mode(self) -> ExecutionMode | None:
        """Return the mode established by the first model, or None before registration."""
        return self._execution_mode

    def register_execution_mode(self, mode: ExecutionMode) -> None:
        """Require all execution models on this Controller to manage the same scope.

        Args:
            mode: The mode declared by the model being constructed.
        """
        if not isinstance(mode, ExecutionMode):
            raise TypeError("ExecutionModel.mode must be an ExecutionMode")
        if self._execution_mode is not None and self._execution_mode is not mode:
            raise ValueError(
                f"Cannot register {mode.value} execution: "
                f"Controller already uses {self._execution_mode.value} execution"
            )
        self._execution_mode = mode

    def onStart(self, data: Any, source: Atom | None = None) -> None:
        """Ignore graph startup because Controller lifecycle is runtime-owned."""

    async def onData(
        self,
        target: PositionTarget,
        execution_model_name: str | None = None,
    ) -> None:
        """Verify one accepted target after its model has submitted work."""

        if not isinstance(target, PositionTarget):
            raise TypeError("Controller accepts only PositionTarget")
        if not execution_model_name:
            raise ValueError("execution_model_name is required")
        await asyncio.sleep(self.execution_verification_delay)
        if await self.verify_target_integrity(target, execution_model_name):
            for contract in self._position_contracts(target):
                self.verify_position_with_broker(contract)

    def _position_contracts(self, target: PositionTarget) -> tuple[ibi.Contract, ...]:
        """Broker comparisons always use concrete contracts, even for flat targets."""
        if target.signal_key is not None:
            state = self.book.positions.for_signal(target.signal_key)
            if state and state.contract:
                return (state.contract,)
        if self.book.auto_roll_futures:
            return self.contract_registry.contracts_for(target.contract)
        return (target.contract,)

    def set_health_check(self, func: Callable[[], bool]) -> None:
        """Register a health check; report each failure occurrence independently."""
        if not callable(func):
            raise TypeError("health check must be callable")
        self._health_check_functions.append(func)

    def set_sync_abort_event(self, event: asyncio.Event) -> None:
        self._sync_abort_event = event

    def run_health_check(self, *args: object) -> None:
        """Isolate checker failures and reset suppression after a successful check."""
        for func in itertools.chain(
            itertools.chain(*self.health_check_observables),
            self._health_check_functions,
        ):
            identity = id(func)
            label = getattr(func, "__name__", type(func).__name__)
            try:
                healthy = bool(func())
            except Exception:
                if identity not in self._health_check_triggers:
                    log.exception("Health checker raised: %s", label)
                healthy = False
            if healthy:
                self._health_check_triggers.pop(identity, None)
            elif identity not in self._health_check_triggers:
                log.critical("Health check failure for checker: %s", label)
                self._health_check_triggers[identity] = func

    def verify_have_contracts_for_positions(self) -> list[ibi.Contract]:
        return [
            position.contract
            for position in self.ib.positions()
            if position.contract not in self.contract_registry.all_contracts
        ]

    def suspend_broker_work(self) -> None:
        """Stop strategy decisions while accounting continues through cleanup."""
        self._suspended = True
        self.broker_generation += 1
        for task in self._roll_checks.values():
            task.cancel()
        self._roll_checks.clear()
        if self.future_roller.executor:
            self.future_roller.executor.suspend()
        self._sync_requested = self._roll_after_sync = False
        self._scheduled = False
        self._cancel_deadline()
        self._adjustment_callbacks.clear()
        self._scheduled_adjustments.clear()
        self.book.release_signal()
        self._broker_ready = False

    def verify_broker_account(
        self,
        positions: tuple[ibi.Position, ...],
        fills: list[ibi.Fill] | None = None,
        *,
        session_account: str | None = None,
    ) -> None:
        """Enforce the process's single account across reconnects and resident orders."""
        accounts = set(self.ib.managedAccounts())
        accounts.update(fill.execution.acctNumber for fill in fills or ())
        accounts.update(close.account for close in self.book.safety.pending())
        accounts.update(position.account for position in positions)
        if session_account is None:
            accounts.update(trade.order.account for trade in self.ib.openTrades())
        else:
            accounts.add(session_account)
        accounts.update(info.trade.order.account for info in self.book.orders.query())
        if self._broker_account is not None:
            accounts.add(self._broker_account)
        accounts.discard("")
        if len(accounts) > 1:
            raise SyncBrokenStateError(
                f"Expected one account/subaccount, received {sorted(accounts)}"
            )
        if accounts:
            self._broker_account = accounts.pop()
            self.book.publish_identity(account=self._broker_account)

    @property
    def accepts_targets(self) -> bool:
        """Keep ordinary strategy work separate from broker recovery and reset."""
        return not (
            self._suspended
            or self._trading_disabled
            or self.reset
            or self.zero
            or self.nuke
            or (self._sync_abort_event is not None and self._sync_abort_event.is_set())
        )

    @property
    def broker_ready(self) -> bool:
        """Whether scheduled broker work can use reconciled connection state."""
        return (
            self._broker_ready
            and self.ib.isConnected()
            and not self._trading_disabled
            and not self._sync_lock.locked()
            and (self._sync_abort_event is None or not self._sync_abort_event.is_set())
        )

    def register_protection_recovery(
        self,
        signal_key: str,
        callback: Callable[[], None],
        *,
        restore: Callable[[], bool] | None = None,
    ) -> None:
        """Register one model's initial installation and optional restoration hooks.

        Framework plumbing calls these only after broker evidence and positions
        are reconciled, before missing-bracket remediation. Hooks must be
        repeat-safe and must not perform ordinary target convergence.
        """
        previous = self._protection_recovery.get(signal_key)
        if previous is not None and previous != (callback, restore):
            raise ValueError(
                f"Protection recovery already registered for {signal_key!r}"
            )
        self._protection_recovery[signal_key] = (callback, restore)

    def recover_protection(self, *, only: str | None = None) -> None:
        """Give models a repair opportunity before missing-bracket remediation."""
        if self.reset or self.zero or self.nuke or self._trading_disabled:
            return
        for signal_key, (callback, _) in self._protection_recovery.items():
            if only is not None and signal_key != only:
                continue
            try:
                callback()
            except Exception as exc:
                raise SyncBrokenStateError(
                    f"Initial bracket recovery failed for {signal_key!r}: {exc}"
                ) from exc

    def restore_brackets(self) -> bool:
        """Ask each established position's model to replace missing exits.

        Return False if a broker event requires a fresh position comparison.
        """
        if self.reset or self.zero or self.nuke or self._trading_disabled:
            return True
        for key, state in self.book.positions.by_signal().items():
            if (
                not state.filled_quantity
                or self.book.safety.for_signal(key)
                or self.book.rolls.for_signal(key)
                or self.book.orders.outstanding_adjustments(signal_key=key)
            ):
                continue
            if self.sync_interrupted() is not None:
                return False
            hooks = self._protection_recovery.get(key)
            try:
                if not hooks or not hooks[1]:
                    raise RuntimeError("No registered bracket owner")
                if not hooks[1]():
                    return False
            except Exception as exc:
                raise SyncBrokenStateError(
                    f"Bracket restoration failed for {key!r} position={state.position_id}: {exc}"
                ) from exc
        return True

    async def run(self) -> SyncOutcome:
        """Reconcile broker state and arm runtime timers."""

        self._ensure_runtime_timers_started()
        self.suspend_broker_work()
        if self.nuke:
            self.execute_emergency_reset()
        outcome = await self.sync()
        if not outcome:
            if outcome is SyncOutcome.ABORTED:
                log.debug("Controller startup sync aborted: connection unavailable.")
            else:
                log.critical("Controller startup sync failed. Trading disabled.")
            return outcome
        if self.zero:
            self.clear_records()
            self.zero = False
        if self.reset:
            if not await self.execute_reset():
                self.disable_trading("account reset did not complete")
                return SyncOutcome.FAILED
            self.book.clear_state()
            self.reset = False
        self._restart_before_correction = True
        return SyncOutcome.OK

    def _ensure_runtime_timers_started(self) -> None:
        if self.sync_frequency and self._sync_timer is None:
            self._sync_timer = ev.Timer(self.sync_frequency)
            self._sync_timer.connect(self.schedule_sync, error=self._log_event_error)
        if self.health_check_frequency and self._health_check_timer is None:
            self._health_check_timer = ev.Timer(self.health_check_frequency)
            self._health_check_timer.connect(
                self.run_health_check, error=self._log_event_error
            )
        if self._future_roll_timer is None:
            self.schedule_future_roll()

    def roll_futures(self, *args: object) -> None:
        """Run one scheduled futures-roll discovery pass."""

        if self.book.auto_roll_futures and (
            self._broker_ready or self._sync_lock.locked()
        ):
            self.request_position_sync()

    @property
    def execution_in_progress(self) -> bool:
        """Return whether scheduled comparisons should wait for execution."""
        return bool(
            self._adjustment_callbacks
            or self.book.orders.outstanding_adjustments()
            or any(
                (info.role == "ROLL" and not info.terminal)
                or (
                    info.role in {"STOP_LOSS", "TAKE_PROFIT"}
                    and info.trade.orderStatus.status == ibi.OrderStatus.PendingSubmit
                )
                for info in self.book.orders.query()
            )
            or any(
                not roll.terminal
                and roll.stage
                not in {
                    FutureRollStage.PLANNED,
                    FutureRollStage.WAITING_FOR_ACTIVE_WORK,
                }
                for roll in self.book.rolls.all(active_only=True)
            )
        )

    def _cancel_deadline(self) -> None:
        if self._deadline:
            self._deadline.cancel()
            self._deadline = None

    def schedule_sync(self, *args: object) -> None:
        """Combine timer ticks until the current execution settles."""
        # A connected socket can precede Contract initialization. Wait until
        # startup enters reconciliation, which can itself defer a comparison.
        if self._suspended and not self._sync_lock.locked():
            return
        if self.sync_interrupted() is not None or self.reset or self.zero or self.nuke:
            return
        self._scheduled = True
        self.execution_changed()

    def execution_changed(self) -> None:
        """Release one pending comparison when the last operation finishes."""
        if not self._scheduled:
            return
        if self.execution_in_progress:
            if self._deadline is None:
                self._deadline = asyncio.get_running_loop().call_later(
                    self.broker_request_timeout, self.request_reconciliation
                )
            return
        self._start_sync()

    @property
    def roll_discovery_pending(self) -> bool:
        """Return whether discovery must wait for a requested comparison."""
        return self._roll_after_sync

    def request_position_sync(self) -> None:
        """Require reconciliation before scheduled roll discovery."""
        self._roll_after_sync = True
        self.schedule_sync()

    def request_reconciliation(self) -> None:
        """Request immediate recovery even during execution."""
        self._sync_requested = True
        self._start_sync()

    def _start_sync(self) -> None:
        if self._extra_sync is None or self._extra_sync.done():
            self._extra_sync = asyncio.create_task(
                self._run_extra_sync(), name="controller-extra-sync"
            )

    async def _run_extra_sync(self) -> None:
        try:
            while (self._sync_requested or self._scheduled) and not (
                self.reset or self.zero or self.nuke
            ):
                forced = self._sync_requested
                if not forced and self.execution_in_progress:
                    self.execution_changed()
                    return
                discover = self._roll_after_sync
                self._sync_requested = self._scheduled = self._roll_after_sync = False
                generation = self.broker_generation
                if forced:
                    self._cancel_deadline()
                result = (
                    await self.sync()
                    if forced
                    else await self.sync(scheduled=generation)
                )
                if generation != self.broker_generation:
                    continue
                if result is SyncOutcome.DEFERRED:
                    self._scheduled = True
                    self._roll_after_sync |= discover
                    continue
                if not self._scheduled:
                    self._cancel_deadline()
                if result is not SyncOutcome.OK:
                    return
                if discover:
                    if self.execution_in_progress:
                        self.request_position_sync()
                    else:
                        self.future_roller.roll()
        except Exception as exc:
            self.disable_trading(f"Reconciliation failed: {exc}")

    def schedule_future_roll(self) -> None:
        """Install the single app-lifetime daily UTC roll callback."""

        if not self.book.auto_roll_futures or self.future_roll_time is None:
            return
        if self._future_roll_timer is not None:
            log.warning("Future roll already scheduled; ignoring duplicate request.")
            return
        hour, minute = self.future_roll_time
        roll_time = datetime.time(hour=hour, minute=minute, tzinfo=datetime.UTC)
        self._future_roll_timer = ev.Event.timerange(
            start=roll_time, step=datetime.timedelta(days=1)  # type: ignore
        )
        self._future_roll_timer += self.roll_futures

    async def sync(self, *args: object, scheduled: int | None = None) -> SyncOutcome:
        """Run reconciliation unless supervisor marks the connection unavailable."""

        abort_event = self._sync_abort_event
        if abort_event is None:
            return await self._sync(scheduled)
        if abort_event.is_set():
            return SyncOutcome.ABORTED
        sync_task = asyncio.create_task(self._sync(scheduled), name="controller-sync")
        abort_task = asyncio.create_task(
            abort_event.wait(), name="controller-sync-abort"
        )
        try:
            done, _ = await asyncio.wait(
                (sync_task, abort_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if abort_task in done and abort_event.is_set():
                sync_task.cancel()
                await asyncio.gather(sync_task, return_exceptions=True)
                return SyncOutcome.ABORTED
            abort_task.cancel()
            await asyncio.gather(abort_task, return_exceptions=True)
            outcome = await sync_task
        finally:
            for task in (sync_task, abort_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(sync_task, abort_task, return_exceptions=True)
        if outcome is SyncOutcome.OK:
            interrupted = self.sync_interrupted()
            if interrupted is not None:
                return interrupted
        return outcome

    async def _sync(self, scheduled: int | None = None) -> SyncOutcome:
        # One broker position request and one safety decision at a time. A
        # later timer/reconnect must not resume recovery after a terminal fault.
        async with self._sync_lock:
            if self._trading_disabled:
                return SyncOutcome.FAILED
            if scheduled is not None and (
                scheduled != self.broker_generation or self.execution_in_progress
            ):
                return SyncOutcome.DEFERRED
            if scheduled is not None:
                # The deadline bounds deferral, not the broker request itself.
                self._cancel_deadline()
            ready = self._broker_ready
            generation = self.broker_generation
            self._scheduled_generation = scheduled
            try:
                outcome = await self._sync_attempts()
            finally:
                self._scheduled_generation = None
            if generation != self.broker_generation:
                self._broker_ready = False
                return outcome if outcome is SyncOutcome.FAILED else SyncOutcome.ABORTED
            if outcome is SyncOutcome.DEFERRED:
                self._broker_ready = ready
            elif outcome is SyncOutcome.OK and scheduled is None:
                self._suspended = False
        if outcome in (SyncOutcome.OK, SyncOutcome.DEFERRED):
            for order_id in tuple(self._adjustment_callbacks):
                self._resume_adjustment(order_id)
        return outcome

    def verify_roll_positions(
        self, state: RollState, confirmed: Callable[[RollState], None]
    ) -> None:
        """Compare both physical expiries without entering full reconciliation."""
        key = state.series_key
        if key in self._roll_checks:
            return
        generation = self.broker_generation

        async def compare() -> None:
            try:
                loop = asyncio.get_running_loop()
                deadline = loop.time() + self.broker_request_timeout
                while (
                    generation == self.broker_generation
                    and self.sync_interrupted() is None
                ):
                    async with self._position_lock:
                        before = self.book.mutation_number
                        snapshot = await verify_broker_position_source(
                            self.ib, max(0, deadline - loop.time())
                        )
                    if (
                        generation != self.broker_generation
                        or self.sync_interrupted() is not None
                    ):
                        return
                    current = self.book.rolls.for_series(key)
                    if (
                        not current
                        or current.generation != state.generation
                        or current.stage != state.stage
                    ):
                        return
                    if snapshot.status is BrokerPositionStatus.REQUEST_UNAVAILABLE:
                        self._request_sync_restart()
                        return
                    if (
                        before == self.book.mutation_number
                        and snapshot.status is BrokerPositionStatus.MATCH
                    ):
                        self.verify_broker_account(snapshot.positions)
                        if all(
                            sum(
                                pos.position
                                for pos in snapshot.positions
                                if pos.contract.conId == c.conId
                            )
                            == self.book.positions.filled_quantity(c)
                            for c in (state.old_contract, state.new_contract)
                        ):
                            self._roll_checks.pop(key, None)
                            confirmed(current)
                            return
                    if loop.time() >= deadline:
                        self.request_reconciliation()
                        return
                    await asyncio.sleep(min(0.05, deadline - loop.time()))
            except Exception as exc:
                self.disable_trading(f"Roll verification failed for {key}: {exc}")
            finally:
                if self._roll_checks.get(key) is asyncio.current_task():
                    del self._roll_checks[key]

        self._roll_checks[key] = asyncio.create_task(
            compare(), name="roll-position-check"
        )

    def sync_interrupted(self) -> SyncOutcome | None:
        """Return the reason a pass cannot use its broker snapshot."""
        if self._trading_disabled:
            return SyncOutcome.FAILED
        if self._sync_abort_event is not None and self._sync_abort_event.is_set():
            return SyncOutcome.ABORTED
        if not self.ib.isConnected():
            return SyncOutcome.FAILED
        return None

    def comparison_interrupted(self) -> SyncOutcome | None:
        """Discard a scheduled observation if execution started during a read."""
        if self._scheduled_generation is not None and (
            self._scheduled_generation != self.broker_generation
            or self.execution_in_progress
        ):
            return SyncOutcome.DEFERRED
        return self.sync_interrupted()

    async def _sync_attempts(self) -> SyncOutcome:
        """Retry transient broker state and latch terminal reconciliation faults."""
        self._broker_ready = False
        requests = SyncRequests()
        remaining = self.sync_max_attempts
        snapshot_reserved = True
        attempt = 0
        while remaining > 0:
            attempt += 1
            log.debug("Sync attempt %s/%s", attempt, attempt + remaining - 1)
            interrupted = self.comparison_interrupted()
            if interrupted is not None:
                return interrupted
            remaining -= 1
            coordinator = SyncCoordinator(
                self, self._restart_before_correction, requests
            )
            try:
                complete = await coordinator.run()
                interrupted = self.comparison_interrupted()
                if interrupted is not None:
                    return interrupted
                if complete:
                    self._restart_before_correction = False
                    self._broker_ready = True
                    return SyncOutcome.OK
            except (SyncBrokenStateError, OrderIdentityError) as exc:
                self.disable_trading(str(exc))
                return SyncOutcome.FAILED
            if coordinator.request_restart:
                return self._request_sync_restart()
            # Each reserve is consumed at most once, even on a last-pass gap.
            if coordinator.refreshed:
                remaining = max(remaining, 1)
            elif not remaining and coordinator.needs_snapshot and snapshot_reserved:
                snapshot_reserved = False
                remaining = 1
            if remaining:
                await asyncio.sleep(self.sync_resync_delay)
        self.disable_trading("sync did not converge")
        return SyncOutcome.FAILED

    def _request_sync_restart(self) -> SyncOutcome:
        """Request fresh broker state through the owning supervisor."""

        request_restart = self.request_restart
        if request_restart is None:
            self.disable_trading("supervisor restart callback unavailable")
            return SyncOutcome.FAILED

        accepted = request_restart(
            "controller reconciliation requires fresh broker state"
        )
        if accepted is False:
            self.disable_trading("supervisor restart request rejected")
            return SyncOutcome.FAILED

        self._restart_before_correction = False
        return SyncOutcome.ABORTED

    def trade(
        self,
        contract: ibi.Contract,
        order: ibi.Order,
        *,
        role: str,
        execution_model_name: str,
        signal_key: str | None = None,
        position_id: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> ibi.Trade | None:
        """Submit and immediately register one fully attributed broker order."""

        self._validate_order_attribution(
            role=str(role),
            signal_key=signal_key,
        )
        if self._trading_disabled:
            log.debug(
                "Trade suppressed while trading is disabled: %s %s %s",
                execution_model_name,
                role,
                contract.localSymbol or contract.symbol,
            )
            return None
        if not self.accepts_targets and role != StandardOrderRole.LIQUIDATION:
            # Sync may need to protect a recovered holding or finish a roll.
            if (
                not self._sync_lock.locked()
                or self.sync_interrupted() is not None
                or role
                not in {
                    StandardOrderRole.ROLL,
                    StandardOrderRole.STOP_LOSS,
                    StandardOrderRole.TAKE_PROFIT,
                    EMERGENCY_CLOSE,
                }
            ):
                return None
        if role != StandardOrderRole.LIQUIDATION and (
            self.book.safety.for_contract(contract)
            or (signal_key and self.book.safety.for_signal(signal_key))
        ):
            return None
        if role in {StandardOrderRole.STOP_LOSS, StandardOrderRole.TAKE_PROFIT} and any(
            info.discrepancy is not None and info.position_id == position_id
            for info in self.book.orders.query(signal_key=signal_key, contract=contract)
        ):
            log.warning(
                "Protection replacement blocked by unresolved order for %s", signal_key
            )
            return None
        if role == StandardOrderRole.OPEN and self._new_position_lock:
            log.debug("New-position lock suppressed trade for %s", signal_key)
            return None
        if self._blocked_by_protection(role):
            return None
        if not self.book.verify_for_rejections(execution_model_name):
            return None
        if not self.verify_market_open(contract):
            return None
        return self._submit_registered_trade(
            contract,
            order,
            role=role,
            execution_model_name=execution_model_name,
            signal_key=signal_key,
            position_id=position_id,
            params=params,
        )

    def _blocked_by_protection(self, role: str) -> bool:
        return (
            role
            in {
                StandardOrderRole.OPEN,
                StandardOrderRole.TARGET_ADJUSTMENT,
                StandardOrderRole.ROLL,
            }
            and self.book.orders.disputed_protection() is not None
        )

    def _submit_registered_trade(
        self,
        contract: ibi.Contract,
        order: ibi.Order,
        *,
        role: str,
        execution_model_name: str,
        signal_key: str | None = None,
        position_id: str | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> ibi.Trade:
        """Submit and register an order after caller-specific policy checks."""

        ib_contract(contract)
        if not isinstance(contract, ibi.Bag):
            qualified_contract(contract)
        quantity = submitted_quantity(order)
        if role in {StandardOrderRole.STOP_LOSS, StandardOrderRole.TAKE_PROFIT}:
            params = {
                **(params or {}),
                "exit_options": ProtectionTerms.order_options(order),
            }
        metadata = OrderAttribution(
            role=role,
            execution_model_name=execution_model_name,
            signal_key=signal_key,
            position_id=position_id,
            params={} if params is None else params,
        )
        self._validate_order_attribution(
            role=metadata.role, signal_key=metadata.signal_key
        )
        if metadata.role in {"OPEN", "CLOSE"} and "metadata" in metadata.params:
            DecisionMetadata(metadata.params["metadata"])
        if (
            order.account
            and self._broker_account
            and order.account != self._broker_account
        ):
            raise ValueError("Order account differs from the reconciled account")
        self.book._order_owner(contract, order, metadata, quantity)
        if "roll_signals" in metadata.params and (
            self.execution_mode is not ExecutionMode.SIGNAL
            or not self._broker_account
            or self._broker_account != self.book.account
        ):
            raise ValueError("Shared roll requires reconciled signal execution")
        self.book.check_writable()
        if order.orderType == "MKT" and not order.tif:
            order.tif = "DAY"
        reference = uuid4().hex
        order.orderRef = reference
        trade = self.trader.trade(contract, order)
        if trade.order.orderRef and trade.order.orderRef != reference:
            self.disable_trading("Broker returned a conflicting orderRef")
            raise OrderIdentityError("Broker returned a conflicting orderRef")
        self.register_order(
            trade,
            generated_reference=True,
            role=metadata.role,
            execution_model_name=metadata.execution_model_name,
            signal_key=metadata.signal_key,
            position_id=metadata.position_id,
            params=metadata.params,
            signed_total_quantity=quantity,
            submitted_reference=reference,
        )
        self.book.bind_order_events(
            trade,
            id(self),
            filledEvent=partial(
                self.log_trade,
                reason=str(role),
                signal_key=signal_key or execution_model_name,
            ),
        )
        return trade

    def register_order(
        self,
        trade: ibi.Trade,
        *,
        role: str,
        execution_model_name: str,
        signal_key: str | None = None,
        position_id: str | None = None,
        params: Mapping[str, Any] | None = None,
        generated_reference: bool = False,
        signed_total_quantity: float = 0.0,
        submitted_reference: str | None = None,
    ) -> OrderInfo:
        """Persist complete submission evidence before later broker callbacks."""

        info = OrderInfo(
            generated_reference=generated_reference,
            trade=trade,
            role=role,
            submitted_at=datetime.datetime.now(datetime.timezone.utc),
            execution_model_name=execution_model_name,
            signal_key=signal_key,
            position_id=position_id,
            params={} if params is None else params,
            signed_total_quantity=signed_total_quantity,
        )
        if submitted_reference is not None:
            info.orderRef = submitted_reference
        try:
            self.book.save_order(info)
        except OrderIdentityError as exc:
            self.disable_trading(str(exc))
            raise
        log.debug(
            "%s orderId=%s permId=%s registered for %s",
            trade.order.orderType,
            info.orderId,
            info.permId,
            trade.contract.localSymbol or trade.contract.symbol,
        )
        return info

    @staticmethod
    def _validate_order_attribution(*, role: str, signal_key: str | None) -> None:
        """Reserve contract adjustment attribution for concrete account targets."""
        if role == StandardOrderRole.TARGET_ADJUSTMENT and signal_key is not None:
            raise ValueError("TARGET_ADJUSTMENT must not have signal_key")

    def verify_market_open(self, contract: ibi.Contract) -> bool:
        details = self.contract_registry.get_details(contract)
        if details is None:
            log.warning(
                "Missing details for %s; market hours cannot be verified.",
                contract.localSymbol or contract.symbol or contract,
            )
            return True
        if details.is_open():
            return True
        log.error("Attempt to place an order while market is closed: %s", contract)
        return False

    def cancel(self, trade: ibi.Trade) -> ibi.Trade | None:
        """Cancel one live Trade through the broker gateway."""

        if not trade.order.orderId:
            log.warning("Broker Trade has no order ID for cancellation")
            return None
        self.book.request_cancellation(trade)
        return self.trader.cancel(trade)

    async def _correct_brackets(self, changes: list[tuple[OrderInfo, float]]) -> None:
        """Adjust verified exits before accepting an inferred position correction.

        Preserve the working order and its OCA group on an increase. IB reports
        the new total through openOrder. A local Modify event only acknowledges
        the request. A flat correction requires confirmed cancellations.
        """

        def confirmed(info: OrderInfo, quantity: float) -> bool:
            if not quantity and info.cancelled and not info.unsettled:
                return True
            if info.terminal or info.review_reason:
                raise SyncBrokenStateError(
                    f"Unexpected bracket outcome during correction, orderId={info.orderId}"
                )
            return bool(quantity and info.signed_working_quantity == -quantity)

        try:
            for info, quantity in changes:
                if self.comparison_interrupted() is not None:
                    return
                if not quantity:
                    self.cancel(info.trade)
                    continue
                if info.signed_working_quantity == -quantity:
                    continue
                order = copy(info.trade.order)
                order.totalQuantity = sum_quantities(
                    (info.executed_quantity, abs(quantity))
                )
                self.book.request_bracket_resize(info, order)
                if self.trader.modify(info.trade.contract, order) is not info.trade:
                    raise OrderIdentityError(
                        "Bracket resize returned a different Trade"
                    )

        except Exception as exc:
            raise SyncBrokenStateError(
                f"Bracket correction failed for orderId={info.orderId}: {exc}"
            ) from exc
        try:
            async with asyncio.timeout(self.broker_request_timeout):
                while not all(confirmed(info, qty) for info, qty in changes):
                    if self.comparison_interrupted() is not None:
                        return
                    await asyncio.sleep(0.01)
        except TimeoutError as exc:
            raise SyncBrokenStateError("Bracket correction was not confirmed") from exc

    def modify(self, contract: ibi.Contract, order: ibi.Order) -> ibi.Trade:
        """Amend a working order without changing its side or quantity.

        A local Modify event only records the request. Submit a copy with
        the new prices so the resident Trade retains the broker's fields.
        """
        info = self.book.orders.by_id(order.orderId)
        if (
            not self.accepts_targets
            or info is None
            or not info.active
            or info.review_reason
            or info.discrepancy
            or info.role in {"ROLL", "MANUAL", "UNKNOWN"}
            or contract != info.trade.contract
            or order.orderId != info.trade.order.orderId
        ):
            raise ValueError("Order is unavailable for amendment")
        if (
            submitted_quantity(order) != info.signed_total_quantity
            or order.totalQuantity != info.trade.order.totalQuantity
            or order.action != info.trade.order.action
        ):
            raise ValueError("Cannot amend order side or quantity")
        if (
            order.permId not in (0, info.permId)
            or order.account != info.trade.order.account
            or order.orderRef != info.orderRef
        ):
            raise ValueError("Amendment changes identity or account")
        self.book.check_writable()
        trade = self.trader.modify(contract, order)
        if trade is not info.trade:
            self.disable_trading("Amendment returned a different Trade")
            raise OrderIdentityError("Amendment returned a different Trade")
        return trade

    async def onNewOrderEvent(self, trade: ibi.Trade) -> None:
        """Report a broker order that lacks immediate Book registration."""

        await asyncio.sleep(0)
        try:
            order_id = _trade_order_id(trade)
            if not order_id:
                self.onOrderStatusEvent(trade)
            elif order_id > 0 and self.book.orders.match_trade(trade) is None:
                log.critical(
                    "Unknown broker trade: %s %s", trade.order, trade.contract.symbol
                )
        except Exception as exc:
            # Eventkit only routes exceptions raised before a listener yields.
            self._log_event_error(self.ib.newOrderEvent, exc)

    def onOrderStatusEvent(self, trade: ibi.Trade) -> None:
        """Persist status changes and rebind current live Trade objects."""
        try:
            info = self.book.orders.match_trade(trade)
            if info is not None:
                if trade.order.account and self._broker_account not in (
                    None,
                    trade.order.account,
                ):
                    raise OrderIdentityError(
                        f"Conflicting account for orderId={info.orderId}"
                    )
                self.book.rebind_known_trade(
                    info, trade, failure=order_failure(info, trade)
                )
                if reason := self.book.safety.review_reason:
                    self.disable_trading(reason)
        except OrderIdentityError as exc:
            self.disable_trading(str(exc))
            self.book.require_execution_review(str(exc), trade)
            return
        if info is None:
            if not _trade_order_id(trade):
                log.error(
                    "Cannot persist unknown orderId=0 trade: clientId=%s permId=%s status=%s",
                    trade.order.clientId,
                    trade.order.permId,
                    trade.orderStatus.status,
                )
                return
            log.debug(
                "Unattributed order status awaits reconciliation: %s",
                _trade_order_id(trade),
            )
            return
        self.execution_changed()
        # Book may already have evicted the order during synchronous accounting.
        if trade.isDone():
            self._resume_adjustment(info.orderId)
        info = self.book.orders.by_id(info.orderId)
        if info is not None:
            self.check_commission_completion(info)
            if self.broker_ready and (
                info.execution_gap()
                or info.pending_partial_entry
                or (
                    info.protective_exit
                    and info.active
                    and info.quantity_conflict(trade)
                )
            ):
                self.request_reconciliation()
            if info.role == StandardOrderRole.MANUAL:
                self.check_manual_status(info)

    def onOpenOrderEvent(self, trade: ibi.Trade) -> None:
        """Record updates ib_insync applies to an existing Order in place."""
        self.onOrderStatusEvent(trade)

    def onOrderModifyEvent(self, trade: ibi.Trade) -> None:
        """Retain IB's local Modify log entry before acknowledgement."""
        self.onOrderStatusEvent(trade)

    def register_position(self, trade: ibi.Trade, fill: ibi.Fill) -> None:
        """Apply one execution idempotently to Book projections."""

        changed = self.book.apply_fill(trade, fill)
        if not changed:
            log.debug(
                "Ignored duplicate fill execId=%s orderId=%s",
                fill.execution.execId,
                trade.order.orderId,
            )

    def _verify_execution_account(self, trade: ibi.Trade, fill: ibi.Fill) -> None:
        accounts = {
            self._broker_account,
            trade.order.account,
            fill.execution.acctNumber,
        }
        if len(accounts - {None, ""}) > 1:
            raise OrderIdentityError(
                f"Conflicting account for execution {fill.execution.execId}"
            )

    def onExecDetailsEvent(self, trade: ibi.Trade, fill: ibi.Fill) -> None:
        """Match, persist, and account one broker execution callback."""

        info = None
        try:
            info = self.book.orders.match_trade(trade)
            unknown = info is None or info.role == StandardOrderRole.UNKNOWN
            # A genuine unkeyed execution cannot pass ordinary Trade matching.
            execution = fill.execution
            if (
                unknown
                and not trade.order.orderId
                and not execution.orderId
                and not (
                    (trade.order.permId or trade.orderStatus.permId)
                    and execution.permId
                )
                and (execution.execId or execution.shares)
            ):
                raise ValueError("Unexplained live execution orderId=0")
            valid = (
                info.valid_fill(trade, fill)
                if info
                else misc.valid_trade_fill(trade, fill)
            )
            if not valid:
                return
            self._verify_execution_account(trade, fill)
            if info is None and trade.order.orderId < 0:
                info = self._admit_manual_close(trade, fill)
            elif info is None or info.role == StandardOrderRole.UNKNOWN:
                raise ValueError(
                    f"Unexplained live execution orderId={trade.order.orderId}"
                )
            else:
                self.register_position(trade, fill)
                if (
                    info.signal_key
                    and info.role in {"STOP_LOSS", "TAKE_PROFIT"}
                    and self.book.rolls.for_signal(info.signal_key)
                    and self.broker_ready
                ):
                    self.request_reconciliation()
        except (ValueError, TypeError) as exc:
            self.disable_trading(str(exc))
            if isinstance(exc, OrderIdentityError):
                # The incoming Trade may itself be the mutated resident object.
                # Preserve the last accepted order document in that case.
                info = None
            # An absent ID may already identify an archived order. Keep
            # unmatched evidence in execution_safety without an unsafe insert.
            if not trade.order.orderId:
                log.error(
                    "Cannot persist unknown orderId=0 trade; execution requires review"
                )
            self.book.require_execution_review(str(exc), trade, fill, info)
            return
        if reason := self.book.safety.review_reason:
            self.disable_trading(reason)
        self.check_commission_completion(info)
        if info.role == StandardOrderRole.ROLL and info.terminal:
            # Final leg details can complete a terminal spread.
            self._resume_adjustment(info.orderId)
        if info.role == StandardOrderRole.MANUAL:
            close = self.book.safety.for_contract(info.trade.contract)
            if close and close.flat:
                asyncio.get_running_loop().call_soon(self._finish_manual_close, close)

    def bind_adjustment(
        self, trade: ibi.Trade, owner: object, callback: Callable[[], None]
    ) -> None:
        """Resume an adjustment owner after both termination and accounting.

        Each model and waiting roll has its own owner key. Defer even when
        binding after completion. Keep callbacks across rebind and eviction.
        Workload startup rebinds outstanding orders after a disconnect.
        """
        info = self.book.orders.match_trade(trade)
        order_id = info.orderId if info else _trade_order_id(trade)
        if not order_id:
            raise OrderIdentityError("Cannot bind an adjustment without an order ID")
        self.book.defer_signal(order_id)
        self._adjustment_callbacks.setdefault(order_id, {})[owner] = callback

        if trade.isDone():
            self._resume_adjustment(order_id)

    def _resume_adjustment(self, order_id: int) -> None:
        if (
            order_id not in self._adjustment_callbacks
            or order_id in self._scheduled_adjustments
        ):
            return

        generation = self.broker_generation
        self._scheduled_adjustments.add(order_id)

        def resume() -> None:
            if generation != self.broker_generation:
                return
            self._scheduled_adjustments.discard(order_id)
            if not self.accepts_targets or self._sync_lock.locked():
                return
            info = self.book.orders.by_id(order_id)
            if info is not None and info.unsettled:
                return
            self.book.release_signal(order_id)
            for callback in self._adjustment_callbacks.pop(order_id, {}).values():
                try:
                    callback()
                except Exception as exc:
                    self.disable_trading(
                        f"Deferred adjustment failed for orderId={order_id}: {exc}"
                    )
                    return
            self.execution_changed()

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            resume()
        else:
            loop.call_soon(resume)

    def _finish_manual_close(self, close: ManualClose) -> None:
        # A suspended workload leaves the recorded exits to reconciliation.
        if (
            self._suspended
            or self.sync_interrupted() is not None
            or close not in self.book.safety.pending()
        ):
            return
        try:
            if not self._sync_lock.locked():
                self.cancel_manual_close_protection(close)
            self.request_reconciliation()
        except Exception as exc:
            self.disable_trading(f"Manual close protection cancellation failed: {exc}")

    def onCommissionReport(
        self,
        trade: ibi.Trade,
        fill: ibi.Fill,
        report: ibi.CommissionReport,
    ) -> None:
        """Persist final commission evidence and optionally write a blotter row."""

        info = self.book.orders.match_trade(trade)
        if info is None or not info.valid_fill(trade, fill):
            return
        self._verify_execution_account(trade, fill)
        self.book.update_commission(trade, fill, report)
        self.check_commission_completion(info)

    def check_commission_completion(self, info: OrderInfo) -> None:
        """Recheck terminal reporting after status, execution, or commission updates.

        Wait without blocking accounting. A timeout reports missing evidence once;
        later callbacks and reconciliation can still complete the report.
        """
        key = id(info)
        terminal = info.terminal
        wait = info.commission_status().wait if terminal else None
        if wait is not None:
            if wait == "commission":
                self._missing_fees.setdefault(key, asyncio.get_running_loop().time())
            else:
                self._missing_fees.pop(key, None)
            if key not in self._commission_waits:
                self._commission_waits[key] = asyncio.get_running_loop().call_later(
                    self.commission_timeout, self._commission_timeout, info
                )
            return
        timer = self._commission_waits.pop(key, None)
        if timer is not None:
            timer.cancel()
        self._missing_fees.pop(key, None)
        blotter = self.book.blotter
        if (
            not terminal
            or blotter is None
            or info.report_offered
            or info.report_ready_at is None
        ):
            return
        info.report_offered = True
        try:
            blotter.log_trade(info)
        except Exception:
            log.exception("Blotter write failed for orderId=%s", info.orderId)

    def outstanding_commissions(self) -> tuple[int, float]:
        """Return the number of fee-only waits and the oldest age in seconds."""
        if not self._missing_fees:
            return 0, 0.0
        return len(self._missing_fees), asyncio.get_running_loop().time() - min(
            self._missing_fees.values()
        )

    def _commission_timeout(self, info: OrderInfo) -> None:
        self._commission_waits[id(info)] = None
        status = info.commission_status()
        log.error(
            "Incomplete trade after commission timeout: orderId=%s permId=%s "
            "waiting_for=%s missing_reports=%s",
            info.orderId,
            info.permId,
            status.wait,
            status.missing_reports,
        )

    async def verify_target_integrity(
        self, target: PositionTarget, execution_model_name: str
    ) -> bool:
        """Check Book convergence when this is still the latest target.

        Returns:
            ``True`` when the target remained current and was checked, or
            ``False`` when a newer target superseded it.
        """

        retries = 0
        if not self._target_is_latest(target, execution_model_name):
            return False
        while self._active_target_orders(target, execution_model_name) or (
            self.book.rolls.for_signal(target.signal_key)
            if target.signal_key is not None
            else self.book.contract_roll(target.contract)
        ):
            if retries >= self.execution_verification_max_retries:
                break
            retries += 1
            await asyncio.sleep(self.execution_verification_delay)
            if not self._target_is_latest(target, execution_model_name):
                return False
        if not self._target_is_latest(target, execution_model_name):
            return False
        if target.signal_key is not None:
            position = self.book.positions.for_signal(target.signal_key)
            actual = position.filled_quantity if position else 0
        elif self.book.auto_roll_futures:
            key = self.contract_registry.contract_spec_key(target.contract)
            actual = self.book.positions.quantity_for_contract_spec(key)
        else:
            actual = self.book.positions.filled_quantity(target.contract)
        if actual != target.target_quantity:
            log.error(
                "Target not achieved for %s: target=%s actual=%s",
                target.signal_key or target.contract.localSymbol or target.contract,
                target.target_quantity,
                actual,
            )
        return True

    def _active_target_orders(
        self, target: PositionTarget, execution_model_name: str
    ) -> tuple[OrderInfo, ...]:
        """Return only orders whose completion can converge this target."""

        if target.signal_key is None:
            return self.book.orders.adjustments_for_target(target.contract)
        return self.book.orders.outstanding_adjustments(
            signal_key=target.signal_key,
            execution_model_name=execution_model_name,
        )

    def _target_is_latest(
        self, target: PositionTarget, execution_model_name: str
    ) -> bool:
        """Return whether Book still identifies this exact accepted setpoint."""

        state: SignalTarget | ContractTarget | None
        if target.signal_key is not None:
            if self.book.safety.for_signal(target.signal_key):
                return False
            state = self.book.targets.for_signal(target.signal_key)
        else:
            if self.book.manual_close_pending(target.contract):
                return False
            state = self.book.targets.for_contract(target.contract)
        return (
            state is not None
            and state.execution_model_name == execution_model_name
            and state.contract == target.contract
            and state.target_quantity == target.target_quantity
            and state.target_created_at == target.created_at
        )

    def verify_position_with_broker(self, contract: ibi.Contract) -> None:
        """Compare aggregate logical Book quantity with the broker position."""

        logical = self.book.positions.filled_quantity(contract)
        broker = self.trader.position_for_contract(contract)
        if logical != broker:
            log.error(
                "Wrong aggregate position for %s: logical=%s broker=%s",
                contract,
                logical,
                broker,
            )

    def _admit_manual_close(self, trade: ibi.Trade, fill: ibi.Fill) -> OrderInfo:
        order, contract = trade.order, trade.contract
        account = self._broker_account
        if fill.execution.orderId != order.orderId:
            raise ValueError("Manual execution lacks the negative order ID")
        if not account or fill.execution.acctNumber != account:
            raise ValueError("Manual execution lacks the reconciled account")
        if (
            not contract.conId
            or isinstance(contract, ibi.Bag)
            or self.book.safety.for_contract(contract)
        ):
            raise ValueError("Manual close requires one unreserved concrete contract")
        quantity = self.book.positions.filled_quantity(contract)
        if not quantity or abs(quantity) != order.totalQuantity:
            raise ValueError("Manual order does not close the exact holding")
        if any(
            contract in (roll.old_contract, roll.new_contract)
            for roll in self.book.rolls.all(active_only=True)
        ):
            raise ValueError("Manual close conflicts with an unresolved roll")
        states = self.book.positions.signal_positions_for_contract(contract)
        signal_key = position_id = None
        if (
            len(states) == 1
            and self.book.targets.for_holding(contract) is None
            and self.execution_mode != ExecutionMode.CONTRACT
        ):
            state = states[0]
            if state.filled_quantity != quantity or not state.position_id:
                raise ValueError("Manual close lacks a unique signal position")
            signal_key, position_id = state.signal_key, state.position_id
            model = state.execution_model_name
        elif not states and self.execution_mode == ExecutionMode.CONTRACT:
            address, model = self.book.manual_contract_owner(contract)
            if (
                self.book.contract_roll(address)
                or self.book.orders.adjustments_for_target(address)
                or self.book.manual_close_pending(address)
            ):
                raise ValueError("Manual close conflicts with pending contract work")
        else:
            raise ValueError("Ambiguous manual close ownership")
        exits = []
        for active in self.book.orders.active():
            if active.trade.contract != contract and not (
                signal_key and active.signal_key == signal_key
            ):
                continue
            if (
                not signal_key
                or active.signal_key != signal_key
                or active.position_id != position_id
                or active.execution_model_name != model
                or active.trade.contract != contract
                or active.role
                not in {StandardOrderRole.STOP_LOSS, StandardOrderRole.TAKE_PROFIT}
            ):
                raise ValueError("Manual close conflicts with working orders")
            exits.append(active.orderId)
        for working in self.ib.openTrades():
            if working.contract == contract and working.order.orderId != order.orderId:
                owner = self.book.orders.match_trade(working)
                if owner is None or owner.orderId not in exits:
                    raise ValueError("Manual close conflicts with a broker order")
        close = ManualClose(
            contract.conId,
            order.orderId,
            signal_key,
            position_id,
            quantity,
            account,
            tuple(exits),
        )
        info = OrderInfo(
            trade=trade,
            role=StandardOrderRole.MANUAL,
            submitted_at=datetime.datetime.now(datetime.UTC),
            execution_model_name=model,
            signal_key=signal_key,
            position_id=position_id,
            params={"original_quantity": quantity, "account": account},
            signed_total_quantity=submitted_quantity(order),
        )
        self.book.admit_manual_close(info, close, fill)
        return info

    def check_manual_status(self, info: OrderInfo) -> None:
        """Latch cancelled remainders without reversing already accepted fills."""
        close = self.book.safety.for_contract(info.trade.contract)
        if close is None or close.order_id != info.orderId or close.flat:
            return
        order = info.trade.order
        if (
            info.trade.isDone()
            or info.trade.orderStatus.status == ibi.OrderStatus.Inactive
            or order.totalQuantity != abs(close.original_quantity)
            or order.action != ("SELL" if close.original_quantity > 0 else "BUY")
        ):
            reason = "Manual close ended or changed before complete execution evidence"
            self.disable_trading(reason)
            self.book.require_execution_review(reason, info.trade, info=info)

    def cancel_orders_for_signal(self, signal_key: str) -> None:
        """Cancel every working order attributed to one signal."""

        for info in self.book.orders.active(signal_key=signal_key):
            self.cancel(info.trade)

    def cancel_manual_close_protection(self, close: ManualClose) -> bool:
        """Request only recorded exits and require explicit broker cancellation."""
        if not close.flat:
            return False
        waiting = False
        for order_id in close.exit_ids:
            exit_info = self.book.orders.by_id(order_id)
            if (
                exit_info is None
                or exit_info.position_id != close.position_id
                or exit_info.signal_key != close.signal_key
                or exit_info.trade.contract.conId != close.conId
                or exit_info.role
                not in {StandardOrderRole.STOP_LOSS, StandardOrderRole.TAKE_PROFIT}
            ):
                raise SyncBrokenStateError(
                    f"Cannot verify manual close exit {order_id}"
                )
            # Book flags each new competing execution while the manual close
            # is pending. Earlier partial fills already reduced the holding.
            if not exit_info.cancelled:
                waiting = True
                if exit_info.active:
                    self.cancel(exit_info.trade)
        return waiting

    def close_position_for_signal(
        self, signal_key: str, role: str = StandardOrderRole.LIQUIDATION
    ) -> None:
        """Submit one attributed market order to flatten a signal position."""

        state = self.book.positions.for_signal(signal_key)
        if state is None or not state.filled_quantity or state.contract is None:
            log.error("Attempt to close zero or unknown signal %s", signal_key)
            return
        if self.book.orders.outstanding_adjustments(signal_key=signal_key):
            raise SyncBrokenStateError(f"Unsettled adjustment for {signal_key!r}")
        exits = self.book.orders.unsettled_exits(signal_key)
        if not compatible_exits(state, exits):
            raise SyncBrokenStateError(f"Unsafe protective exits for {signal_key!r}")
        action = "BUY" if state.filled_quantity < 0 else "SELL"
        options = {}
        if exits:
            order = exits[0].trade.order
            options = {"ocaGroup": order.ocaGroup, "ocaType": order.ocaType}
        self.trade(
            state.contract,
            ibi.MarketOrder(
                action,
                abs(state.filled_quantity),
                **options,
            ),
            role=role,
            execution_model_name=state.execution_model_name,
            signal_key=signal_key,
            position_id=state.position_id,
        )

    def disable_trading(self, reason: str) -> None:
        """Block submissions and notify live runtime to end strategy work.

        Args:
            reason: Actionable explanation recorded on the first failure.
        """
        if not self._trading_disabled:
            self._trading_disabled = True
            log.critical("Trading disabled: %s", reason)
        self._trading_disabled_event.set()

    async def wait_for_trading_disabled(self) -> None:
        """Wait for the process-lifetime safety latch that ends live strategy work.

        This remains set across reconnects. Only a new process may resume
        trading after the underlying accounting or safety problem is repaired.
        """
        if not self._trading_disabled:
            await self._trading_disabled_event.wait()

    def lock_new_positions(self) -> None:
        log.error("Emergency lock for new positions.")
        self._new_position_lock = True

    def log_order_status(self, trade: ibi.Trade) -> None:
        if trade.order.orderId < 0:
            log.warning("Manual trade status update: %s", trade.orderStatus)
        elif trade.isDone():
            log.debug(
                "%s order %s done %s",
                trade.contract.symbol,
                trade.order.orderId,
                trade.orderStatus.status,
            )
        else:
            log.info(
                "%s order %s status %s",
                trade.contract.symbol,
                trade.order.orderId,
                trade.orderStatus.status,
            )

    @staticmethod
    def log_trade(trade: ibi.Trade, reason: str = "", signal_key: str = "") -> None:
        log.info(
            "%s trade filled: %s %s %s@%s --> %s orderId=%s permId=%s",
            reason,
            trade.contract.localSymbol,
            trade.order.action,
            trade.filled(),
            misc.trade_fill_price(trade),
            signal_key,
            trade.order.orderId,
            trade.order.permId,
        )

    def onErrEvent(
        self,
        reqId: int,
        errorCode: int,
        errorString: str,
        contract: ibi.Contract,
    ) -> None:
        """Log broker messages and count genuine order rejections."""

        info = self.book.orders.by_id(reqId)
        model_name = info.execution_model_name if info is not None else ""
        role = info.role if info is not None else ""
        order = info.trade.order if info is not None else ""
        context = f"{contract=}, {model_name} | {role} | {order}"
        if submission_rejected(errorCode, errorString):
            if info and (
                failure := order_failure(
                    info, info.trade, code=errorCode, message=errorString
                )
            ):
                self.book.rebind_known_trade(info, info.trade, failure=failure)
                if reason := self.book.safety.review_reason:
                    self.disable_trading(reason)
            if errorCode == 202:
                log.error("ORDER NOT ACCEPTED: %s, %s", errorString, context)
            else:
                log.critical(
                    "ORDER REJECTED: %s errorCode=%s, %s",
                    errorString,
                    errorCode,
                    context,
                )
        elif errorCode in self.ignore_errors:
            return
        elif errorCode == 202:
            log.debug("Broker message %s: %s %s", errorCode, errorString, context)
        elif errorCode in (165, 321, 322, 323):
            log.debug("Broker message %s: %s %s", errorCode, errorString, context)
        elif errorCode == 10141 or errorCode < 400:
            log.error("Broker message %s: %s %s", errorCode, errorString, context)
        else:
            log.debug("Broker message %s: %s %s", errorCode, errorString, context)

    async def execute_reset(self) -> bool:
        """Execute a reset and return whether broker completion is confirmed.

        A reset closes all open positions and cancels pending orders.
        :meth:`run` clears Book state only after this method succeeds.
        """

        return await Reset(self).run()

    def execute_emergency_reset(self) -> None:
        """Request an emergency reset, disabling trading before broker operations.

        This bypasses normal submission policies but retains persistence checks.
        Completion is not verified and Book state is not cleared. Broker and
        persistence failures propagate with trading left disabled.
        """
        EmergencyReset(self).run()

    def clear_records(self) -> None:
        self.book.clear_state()


class OrderLoggers:
    """Optional detailed broker order-event loggers."""

    def __init__(self, ib: ibi.IB) -> None:
        self.ib = ib
        ib.cancelOrderEvent += self.log_cancel
        ib.orderModifyEvent += self.log_modification

    @staticmethod
    def log_cancel(trade: ibi.Trade) -> None:
        log.info(
            "%s order %s %s cancelled",
            trade.order.orderType,
            trade.order.action,
            trade.remaining(),
        )

    @staticmethod
    def log_modification(trade: ibi.Trade) -> None:
        log.debug("Order modified: %s", trade.order)

    def __repr__(self) -> str:
        return f"OrderLoggers({self.ib})"
