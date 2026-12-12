"""Single-pass controller sync checks for broker and local state.

Sync starts by comparing cached ``ib.positions()`` with a fresh
``await ib.reqPositionsAsync()`` response. A transient disagreement returns
``False`` for a local retry, while an unavailable request asks the owning
supervisor for fresh broker state. The successfully requested positions are
the sole broker snapshot consumed by the rest of that pass.

After broker validation, each step reads current Book and order state while
retaining that one broker-position snapshot. The ordered flow is:

1. Relink broker ``ibi.Trade`` objects to local order records and back-report
   fills for known orders that executed while the process was disconnected,
   whether they remain working or completed.
2. Compare local aggregate logical Book positions with the fresh broker
   snapshot, deferring Contracts with active position-changing work.
3. Fail on unexplained mismatches by default. With ``position_mismatch_policy``
   set to ``correct``, apply the existing position/target correction rules.
4. Skip correction trades when unresolved unknown broker orders remain active.
5. Resume persisted rolls and let ExecutionModels restore initial brackets
   using reconciled entry fills and already initialized Contract details.
6. Delegate remaining bracket-record and broker stop-loss protection handling to
   :mod:`haymaker.controller.sync_brackets`.

The coordinator does not disable trading and does not retry.  Any recovery
action returns ``False`` so :meth:`Controller.sync` can start a fresh pass from
current broker/local state.  A caller can request a reconnect-before-correction
mode so known-fill housekeeping runs first, but unresolved order or position
errors only set ``request_restart`` instead of mutating broker/local state.
The default position-mismatch failure policy takes precedence over that gate.
Non-retryable unsafe state raises ``SyncBrokenStateError``.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum, auto
from typing import TYPE_CHECKING

import ib_insync as ibi

from haymaker import misc
from haymaker.book.manual import ManualClose
from haymaker.book.orders import OrderIdentityError
from haymaker.components.messages import StandardOrderRole

from .sync_brackets import BracketSyncAction, BracketSyncError
from .sync_routines import OrderSync, PositionSync

if TYPE_CHECKING:
    from .controller import Controller

log = logging.getLogger(__name__)


class SyncBrokenStateError(Exception):
    """Raised when sync detects unsafe state that must stop trading."""


class PositionsOutOfSync(Exception):
    """Raised when local positions cannot be reconciled to broker positions."""


class BrokerPositionStatus(Enum):
    """Classify freshness verification of broker position sources."""

    MATCH = auto()
    SNAPSHOT_DISAGREEMENT = auto()
    REQUEST_UNAVAILABLE = auto()


@dataclass(frozen=True)
class BrokerPositionSnapshot:
    """Return explicit broker verification status and the fresh positions."""

    status: BrokerPositionStatus
    positions: tuple[ibi.Position, ...] = ()


class SyncCoordinator:
    """Run one broker/local sync pass and report the outcome.

    ``run()`` returns ``True`` only when the current pass completed cleanly.
    It returns ``False`` after any recovery action so the caller can retry from
    fresh broker/local reads.  Retryable broker connection and broker-state
    verification failures also return ``False``.  Terminal safety failures
    raise ``SyncBrokenStateError``; :class:`Controller` owns the decision to
    disable trading.  Known completed trades are back-reported before position
    comparison even when corrective actions are gated behind a reconnect.
    """

    def __init__(
        self, controller: Controller, restart_before_correction: bool = False
    ) -> None:
        """Initialize the coordinator for one controller sync run.

        Args:
            controller: Controller whose broker and local state should be
                reconciled.
            restart_before_correction: When ``True``, unresolved order or
                position mismatches set ``request_restart`` and end the pass
                before cancelling unknown orders, pruning local order records,
                or changing logical positions.  Trade-object refreshes and
                known completed-fill back-reporting still run first. The
                ``fail`` position-mismatch policy takes precedence.
        """
        self.controller = controller
        self.request_restart = False
        self._restart_before_correction = restart_before_correction

    async def run(self) -> bool:
        """Run one sync pass against current broker and local state.

        Returns:
            ``True`` when sync completed without recovery actions or terminal
            safety failures.  ``False`` means the controller should retry the
            sync from fresh broker/local reads.  If ``request_restart`` is set
            after ``False``, the caller should refresh the broker connection
            before the next pass.

        Raises:
            SyncBrokenStateError: Raised for unsafe state that should stop
                trading immediately.
        """

        book = self.controller.book
        if reason := book.safety.review_reason:
            raise SyncBrokenStateError(reason)
        # A snapshot requested before cancellation cannot verify its outcome.
        ready = {
            close
            for close in book.safety.pending()
            if close.flat
            and all(
                (info := book.orders.by_id(key)) is not None
                and info.trade.orderStatus.status
                in {ibi.OrderStatus.Cancelled, ibi.OrderStatus.ApiCancelled}
                for key in close.exit_ids
            )
        }
        position_snapshot = await verify_broker_position_source(
            self.controller.ib,
            self.controller.broker_request_timeout,
        )
        if position_snapshot.status is not BrokerPositionStatus.MATCH:
            self.request_restart = (
                position_snapshot.status is BrokerPositionStatus.REQUEST_UNAVAILABLE
            )
            return False

        self.controller.verify_broker_account(position_snapshot.positions)

        try:
            order_sync = OrderSync(self.controller.ib, self.controller.book).run()
            if order_sync.unresolved:
                try:
                    completed = await asyncio.wait_for(
                        self.controller.ib.reqCompletedOrdersAsync(apiOnly=False),
                        self.controller.broker_request_timeout,
                    )
                except Exception:
                    log.warning(
                        "Completed-order history unavailable; "
                        "terminal status remains unresolved"
                    )
                    completed = []
                    self.request_restart = True
                order_sync.resolve_completed_trades(completed)
        except (TypeError, ValueError) as exc:
            raise SyncBrokenStateError(
                f"Order execution evidence is inconsistent: {exc}"
            ) from exc

        try:
            if order_sync.done:
                self.handle_done_trades(order_sync.done)
            if order_sync.recovered_fills:
                self.handle_recovered_fills(order_sync.recovered_fills)
            if order_sync.done or order_sync.recovered_fills:
                await asyncio.sleep(0)
            self.recover_commissions()
        except OrderIdentityError as exc:
            raise SyncBrokenStateError(str(exc)) from exc
        if reason := book.safety.review_reason:
            raise SyncBrokenStateError(reason)
        if self.request_restart:
            return False
        if not self._verify_manual_closes(order_sync, ready):
            return False
        if order_sync.unresolved:
            raise SyncBrokenStateError(
                "Order terminal status unresolved after execution recovery: "
                f"{[trade.order.orderId for trade in order_sync.unresolved]}"
            )
        if order_sync.terminal_gaps:
            for gap in order_sync.terminal_gaps:
                log.warning(gap)
            # Give pending execution callbacks the regular sync retry window.
            return False
        if order_sync.recovered_terminal_fills:
            return False  # Compare positions against a fresh broker snapshot.

        position_sync = PositionSync(
            position_snapshot.positions,
            self.controller.book,
        )
        position_errors = self._defer_active_position_errors(position_sync.errors)

        if any(book.safety.for_contract(contract) for contract in position_sync.errors):
            raise SyncBrokenStateError("Position mismatch during manual close")
        if position_errors:
            self._report_position_errors(
                position_errors, position_sync.broker_positions
            )
            if self.controller.position_mismatch_policy == "fail":
                # Apply this before restart/order shortcuts and any roll or
                # protection recovery. A fresh net quantity cannot explain an
                # external adjustment or authorize a change of attribution.
                raise SyncBrokenStateError(
                    "position mismatch (position_mismatch_policy=fail); "
                    "repair accounting offline and restart the process"
                )

        if order_sync.unknown and not self.controller.cancel_unknown_trades:
            raise SyncBrokenStateError(
                "Unknown broker orders remain active; cancel_unknown_trades=False"
            )
        if (order_sync.is_error or position_errors) and self._restart_before_correction:
            self.request_restart = True
            return False

        # these are corrective actions that will be taken only if they
        # persist after a restart

        # order fixes
        if order_sync.errors:
            self.handle_error_trades(order_sync.errors)
            await asyncio.sleep(0)
        if order_sync.unknown:
            self.handle_unknown_trades(order_sync.unknown)
            return False
        if order_sync.done or order_sync.errors:
            return False
        awaiting = self.controller._unknown_cancellations
        awaiting[:] = [
            trade
            for trade in awaiting
            if trade.orderStatus.status
            not in {ibi.OrderStatus.Cancelled, ibi.OrderStatus.ApiCancelled}
        ]
        if awaiting:
            return False

        # position fixes
        if position_errors:
            try:
                self.handle_error_positions(
                    position_errors,
                    position_sync.broker_positions,
                )
            except PositionsOutOfSync as exc:
                raise SyncBrokenStateError(
                    f"local state does not match broker state: {exc}"
                ) from exc
            return False

        for close in ready:
            book.confirm_manual_close(close)
        try:
            self.controller.future_roller.recover()
        except (RuntimeError, TypeError, ValueError) as exc:
            raise SyncBrokenStateError("futures roll recovery failed") from exc

        self.controller.recover_protection()
        try:
            action = BracketSyncAction.from_policy(
                self.controller.missing_brackets,
                self.controller,
            )
            await action.run()
        except BracketSyncError as exc:
            raise SyncBrokenStateError(f"bracket sync failed: {exc}") from exc
        return True

    def _verify_manual_closes(
        self, order_sync: OrderSync, ready: set[ManualClose]
    ) -> bool:
        """Check each close before any mismatch correction or exit remediation."""
        book = self.controller.book
        waiting = False
        for close in book.safety.pending():
            if any(
                trade.order.orderId in close.exit_ids for trade in order_sync.unresolved
            ):
                raise SyncBrokenStateError("Manual close exit cancellation unconfirmed")
            if close.account != self.controller._broker_account:
                raise SyncBrokenStateError("Manual close account changed")
            if close.flat:
                if (
                    self.controller.cancel_manual_close_protection(close)
                    or close not in ready
                    or book.orders.by_id(close.order_id, active_only=True) is not None
                ):
                    waiting = True
            else:
                manual = book.orders.by_id(close.order_id)
                if manual is None:
                    raise SyncBrokenStateError("Missing pending manual order")
                self.controller.check_manual_status(manual)
                if manual.trade in order_sync.errors:
                    raise SyncBrokenStateError("Pending manual order missing at broker")
        if reason := book.safety.review_reason:
            raise SyncBrokenStateError(reason)
        if book.safety.pending() and order_sync.recovered_fills:
            return False
        return not waiting and not self.controller._trading_disabled

    def handle_unknown_trades(self, trades: list[ibi.Trade]) -> None:
        """Cancel unknown broker trades after the configured policy permits it."""
        log.critical(f"Unknown broker orders during sync: {trades}.")
        for trade in trades:
            log.debug(f"Cancelling unknown broker order: {trade.order.orderId}")
            if trade not in self.controller._unknown_cancellations:
                self.controller._unknown_cancellations.append(trade)
                self.controller.cancel(trade)

    def handle_done_trades(self, trades: list[ibi.Trade]) -> None:
        """Account cached evidence only for orders already known to Book."""
        for trade in trades:
            log.debug(
                f"Back-reporting trade: {trade.contract.symbol} "
                f"{trade.order.action} {misc.trade_fill_price(trade)} "
                f"order id: {trade.order.orderId} {trade.order.permId} "
                f"active?: {trade.isActive()}"
            )
            for fill in trade.fills:
                self.controller.account_cached_execution(trade, fill)
            self.controller.onOrderStatusEvent(trade)

    def recover_commissions(self) -> None:
        """Recover late per-execution reports for working and terminal records."""
        by_perm_id = {
            info.permId: info
            for info in self.controller.book.orders.query()
            if info.permId
        }
        for fill in self.controller.ib.fills():
            report = fill.commissionReport
            if not report.execId:
                continue
            info = by_perm_id.get(fill.execution.permId)
            if info is None:
                candidate = self.controller.book.orders.by_id(fill.execution.orderId)
                if (
                    candidate is not None
                    and candidate.trade.order.clientId == fill.execution.clientId
                    and (
                        not fill.execution.permId
                        or candidate.permId in {0, fill.execution.permId}
                    )
                ):
                    info = candidate
            if info is None:
                continue
            self.controller.onCommissionReport(info.trade, fill, report)
        # A rebind may have supplied terminal status after the last fee.
        for info in self.controller.book.orders.query():
            self.controller.check_commission_completion(info)

    def handle_recovered_fills(
        self, executions: list[tuple[ibi.Trade, ibi.Fill]]
    ) -> None:
        """Back-report unseen executions for known still-working broker orders."""

        for trade, fill in executions:
            log.debug(
                "Back-reporting fill execId=%s orderId=%s for active trade",
                fill.execution.execId,
                trade.order.orderId,
            )
            self.controller.account_cached_execution(trade, fill)

    def handle_error_trades(self, trades: list[ibi.Trade]) -> None:
        """
        Local trades unknown to broker. Local state is corrected, but
        record of trades is kept for further investigation.
        """
        for trade in trades:
            order_id = trade.order.orderId
            self.controller.book.prune_order(order_id)
            log.warning(
                "Pruned stale local order %s; order was absent at broker.",
                order_id,
            )

    def _defer_active_position_errors(
        self,
        errors: dict[ibi.Contract, float],
    ) -> dict[ibi.Contract, float]:
        """Defer decisions for Contracts with attributed work still filling."""

        actionable: dict[ibi.Contract, float] = {}
        for contract, difference in errors.items():
            adjustments = tuple(
                info
                for info in self.controller.book.orders.active()
                if (
                    info.trade.contract == contract
                    and info.role
                    in {
                        StandardOrderRole.OPEN,
                        StandardOrderRole.CLOSE,
                        StandardOrderRole.TARGET_ADJUSTMENT,
                    }
                )
                or (
                    info.role == StandardOrderRole.ROLL
                    and contract
                    in (
                        info.params.get("old_contract"),
                        info.params.get("new_contract"),
                    )
                )
            )
            if adjustments:
                log.info(
                    "Deferring position reconciliation for %s while "
                    "position-changing order(s) remain active: %s",
                    contract.localSymbol or contract.symbol,
                    [info.orderId for info in adjustments],
                )
            else:
                actionable[contract] = difference
        return actionable

    def _report_position_errors(
        self,
        errors: dict[ibi.Contract, float],
        broker_positions: dict[ibi.Contract, float],
    ) -> None:
        """Expose quantities and recovery ownership for offline investigation."""
        for contract, difference in errors.items():
            broker_quantity = broker_positions.get(contract, 0.0)
            roll = self.controller.book.rolls.for_contract(contract)
            states = self.controller.book.positions.signal_positions_for_contract(
                contract
            )
            log.critical(
                "Position mismatch: conId=%s symbol=%s Book=%s broker=%s "
                "policy=%s signals=%s active_orders=%s roll=%s",
                contract.conId,
                contract.localSymbol or contract.symbol,
                broker_quantity + difference,
                broker_quantity,
                self.controller.position_mismatch_policy,
                {state.signal_key: state.filled_quantity for state in states},
                [
                    (info.orderId, info.role)
                    for info in self.controller.book.orders.active(contract=contract)
                ],
                (roll.series_key, roll.stage) if roll is not None else None,
            )

    def handle_error_positions(
        self,
        errors: dict[ibi.Contract, float],
        broker_positions: dict[ibi.Contract, float],
    ) -> None:
        """Correct recoverable Book positions and supersede stale targets."""

        if self.controller.position_mismatch_policy != "correct":
            raise PositionsOutOfSync("Automatic position correction is disabled")
        log.error("Will attempt to fix position records")
        for contract, diff in errors.items():
            states = self.controller.book.positions.signal_positions_for_contract(
                contract
            )
            corrected_at = datetime.now(timezone.utc)
            log.debug(
                "Signals for contract %s: %s",
                contract.localSymbol,
                [state.signal_key for state in states],
            )
            if len(states) == 1:
                state = states[0]
                self.controller.book.correct_signal_position(
                    state.signal_key, state.filled_quantity - diff, corrected_at
                )
                log.error(
                    "Corrected position records for signal %s by %s",
                    state.signal_key,
                    -diff,
                )

            elif states and broker_positions.get(contract, 0.0) == 0:
                for state in states:
                    self.controller.book.correct_signal_position(
                        state.signal_key, 0.0, corrected_at
                    )
                log.error(
                    "Position records zeroed for %s to reflect broker flat.",
                    [state.signal_key for state in states],
                )
            elif states:
                raise PositionsOutOfSync(
                    f"Ambiguous signal attribution for conId={contract.conId}; "
                    "missing orders do not establish signal exposure"
                )

            else:
                # too risky to make assumptions about strategy (what about sl?)
                log.critical(
                    f"Cannot fix position records for {contract.localSymbol}, "
                    f"{states=}."
                )
                raise PositionsOutOfSync


async def verify_broker_position_source(
    ib: ibi.IB,
    timeout: float,
) -> BrokerPositionSnapshot:
    """Verify cached broker positions and return one fresh snapshot.

    Cached/fresh disagreement can result from ordinary event propagation and
    therefore requests only a local sync retry. A timeout or failed request
    means broker position state is unavailable and requires supervisor-owned
    recovery.

    Args:
        ib: Connected IB client.
        timeout: Maximum seconds to wait for the fresh position request.

    Returns:
        Explicit verification status and the requested positions when the
        broker request completed.
    """
    cached_positions = tuple(ib.positions())
    try:
        requested_positions = tuple(
            await asyncio.wait_for(ib.reqPositionsAsync(), timeout)
        )
    except asyncio.TimeoutError:
        log.warning("Broker position request timed out after %ss", timeout)
        return BrokerPositionSnapshot(BrokerPositionStatus.REQUEST_UNAVAILABLE)
    except Exception as exc:
        log.warning("Broker position request failed: %r", exc)
        return BrokerPositionSnapshot(BrokerPositionStatus.REQUEST_UNAVAILABLE)

    accounts = {
        position.account for position in (*cached_positions, *requested_positions)
    }
    if len(accounts) > 1:
        raise SyncBrokenStateError(
            f"Expected one account/subaccount, received {sorted(accounts)}"
        )
    cached_quantities = {
        (position.account, position.contract.conId): position.position
        for position in cached_positions
        if position.position
    }
    requested_quantities = {
        (position.account, position.contract.conId): position.position
        for position in requested_positions
        if position.position
    }
    if cached_quantities != requested_quantities:
        log.debug(
            "Broker position sources disagree: positions=%s req_positions=%s",
            cached_quantities,
            requested_quantities,
        )
        return BrokerPositionSnapshot(
            BrokerPositionStatus.SNAPSHOT_DISAGREEMENT,
            requested_positions,
        )

    log.debug("Broker positions: %s", requested_quantities)
    return BrokerPositionSnapshot(
        BrokerPositionStatus.MATCH,
        requested_positions,
    )
