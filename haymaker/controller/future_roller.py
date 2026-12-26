"""Controller-owned futures-roll discovery and recovery coordination."""

from __future__ import annotations

import logging
import asyncio
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import eventkit as ev  # type: ignore
import ib_insync as ibi

from haymaker.enums import ExecutionMode
from haymaker.book import (
    FutureRollStage,
    RollParticipant,
    RollState,
)
from haymaker.components.execution.future_roll import (
    SignalFutureRollExecutor,
    ContractFutureRollExecutor,
    FutureRollExecutor,
    RollHolding,
)
from haymaker.contract_selector import FutureSelector

if TYPE_CHECKING:
    from .controller import Controller

log = logging.getLogger(__name__)


class FutureRoller:
    """Discover stale futures holdings and delegate durable execution.

    The Controller owns one instance for the entire process. Target execution
    models register exactly one contract or signal executor family during
    strategy construction. Daily callbacks discover new work; recovery always
    resumes persisted work before creating another plan for the series.
    """

    def __init__(self, controller: Controller) -> None:
        self.controller = controller
        self.book = controller.book
        self.executor: FutureRollExecutor | None = None
        self.completedEvent = ev.Event("futureRollCompleted")
        self._checking = False

    def register_executor(
        self,
        executor: FutureRollExecutor | None = None,
    ) -> FutureRollExecutor:
        """Register or reuse the process's one mode-specific executor.

        Args:
            executor: Optional custom executor. When omitted, the built-in
                implementation for the selected mode is created.

        Raises:
            RuntimeError: If no execution model has established the process mode.
            ValueError: If the executor's mode differs or another executor is bound.
        """

        mode = self.controller.execution_mode
        if mode is None:
            raise RuntimeError("Register an execution model before its roll executor")
        if self.executor is not None:
            if executor is not None and executor is not self.executor:
                raise ValueError("A different FutureRollExecutor is already registered")
            if self.executor.mode is not mode:
                raise ValueError(
                    "Registered roll executor does not match Controller execution mode"
                )
            return self.executor
        selected = executor or (
            ContractFutureRollExecutor()
            if mode is ExecutionMode.CONTRACT
            else SignalFutureRollExecutor()
        )
        if not isinstance(selected, FutureRollExecutor):
            raise TypeError("executor must be a FutureRollExecutor")
        if selected.mode is not mode:
            raise ValueError(
                f"{type(selected).__name__} does not support {mode.value} mode"
            )
        selected.bind(self.controller)
        selected.completedEvent += self.onRollCompletedEvent
        self.executor = selected
        return selected

    def recover(self) -> bool:
        """Resume every non-complete persisted roll.

        Returns:
            True when recoverable roll state existed.
        """

        states = self.book.rolls.all(active_only=True)
        if not states:
            return False
        blocked = tuple(
            state for state in states if state.stage is FutureRollStage.BLOCKED
        )
        if blocked:
            series = ", ".join(state.series_key for state in blocked)
            raise RuntimeError(f"Blocked futures roll state requires review: {series}")
        executor = self._required_executor()
        for state in states:
            executor.recover(state)
        return True

    def roll(self, *args: object) -> None:
        """Discover past holdings after reconciliation on the current workload."""
        if (
            self._checking
            or not self.book.auto_roll_futures
            or self.controller.reset
            or self.controller.zero
            or self.controller.nuke
            or not self.controller.broker_ready
            or self.controller.roll_discovery_pending
        ):
            return
        self._checking = True
        try:
            self._check()
        finally:
            self._checking = False

    def _check(self) -> None:
        executor = self.executor
        if executor is None:
            if self.book.rolls.all(active_only=True):
                self._required_executor()
            log.debug("No FutureRollExecutor is registered.")
            return
        self.recover()
        holdings = executor.holdings()
        if not holdings:
            log.debug("No futures positions require rolling.")
            return
        registry = self.controller.contract_registry
        for series_key, by_contract in self._holdings_by_series(holdings).items():
            current = self.book.rolls.for_series(series_key)
            if current is not None and current.stage is not FutureRollStage.COMPLETE:
                continue
            selector = registry.selector_for_series(series_key)
            if not isinstance(selector, FutureSelector):
                raise TypeError("Futures rolling requires a FutureSelector")
            # Move one past expiry per operation. NEXT can already be held.
            old_holdings = next(
                (
                    by_contract[w.contract.conId]
                    for w in reversed(selector.past_contracts)
                    if w.contract.conId in by_contract
                ),
                None,
            )
            if not old_holdings:
                continue
            old_contract = old_holdings[0].contract
            new_contract = selector.active_contract
            endpoints = old_contract, new_contract
            if executor.mode is ExecutionMode.CONTRACT:
                if self.book.manual_close_pending(old_contract):
                    continue
            elif any(self.book.safety.for_contract(endpoint) for endpoint in endpoints):
                continue
            if not all(self._broker_quantity_matches(c) for c in endpoints):
                log.info(
                    "Roll deferred pending position reconciliation for %s",
                    old_contract.localSymbol,
                )
                self.controller.request_position_sync()
                return
            details = registry.get_details(new_contract)
            if details is not None and not details.is_open():
                log.warning(
                    "Replacement Future is closed; roll deferred for %s",
                    new_contract.localSymbol,
                )
                continue
            try:
                state = executor.create_state(
                    series_key,
                    old_contract,
                    new_contract,
                    old_holdings,
                )
            except (TypeError, ValueError) as exc:
                self._persist_blocked_discovery(
                    series_key,
                    old_contract,
                    new_contract,
                    old_holdings,
                    str(exc),
                )
                continue
            self.book.update_roll(state)
            log.warning(
                "Rolling futures series %s from %s to %s",
                series_key,
                old_contract.localSymbol,
                new_contract.localSymbol,
            )
            executor.advance(state)

    def _holdings_by_series(
        self, holdings: Sequence[RollHolding]
    ) -> dict[str, dict[int, list[RollHolding]]]:
        grouped: dict[str, dict[int, list[RollHolding]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for holding in holdings:
            try:
                key = self.controller.contract_registry.series_key(holding.contract)
            except (KeyError, TypeError, ValueError) as exc:
                log.critical(
                    "Cannot identify futures series for conId=%s: %s",
                    holding.contract.conId,
                    exc,
                )
                continue
            grouped[key][holding.contract.conId].append(holding)
        return grouped

    def _broker_quantity_matches(self, contract: ibi.Future) -> bool:
        return self.book.positions.filled_quantity(
            contract
        ) == self.controller.trader.position_for_contract(contract)

    def _persist_blocked_discovery(
        self,
        series_key: str,
        old_contract: ibi.Future,
        new_contract: ibi.Future,
        holdings: Sequence[RollHolding],
        reason: str,
    ) -> None:
        executor = self._required_executor()
        participants = tuple(
            RollParticipant(
                execution_model_name=holding.execution_model_name,
                filled_quantity=holding.filled_quantity,
                signal_key=holding.signal_key,
                position_id=holding.position_id,
            )
            for holding in holdings
        )
        state = RollState(
            series_key=series_key,
            mode=executor.mode,
            executor_name=executor.name,
            old_contract=old_contract,
            new_contract=new_contract,
            participants=participants,
            stage=FutureRollStage.BLOCKED,
            failure_reason=reason,
            updated_at=datetime.now(timezone.utc),
        )
        self.book.update_roll(state)
        log.critical("Futures roll blocked for series %s: %s", series_key, reason)

    def _required_executor(self) -> FutureRollExecutor:
        if self.executor is None:
            raise RuntimeError(
                "Persisted or eligible futures roll has no registered executor"
            )
        return self.executor

    def onRollCompletedEvent(self, state: RollState) -> None:
        """Notify target models and discover the next stale expiry."""

        self.completedEvent.emit(state)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            if not self._checking:
                self.roll()
        else:
            if state.mode is ExecutionMode.SIGNAL:
                self.controller.request_position_sync()
            else:
                loop.call_soon(self.roll)
                self.controller.execution_changed()

    def __repr__(self) -> str:
        return (
            f"FutureRoller(executor={self.executor!r}, "
            f"auto_roll_futures={self.book.auto_roll_futures})"
        )
