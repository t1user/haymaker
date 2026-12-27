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
   snapshot. Defer only differences that working orders can explain.
3. Fail on unexplained mismatches by default. With ``position_mismatch_policy``
   set to ``correct``, apply the existing position/target correction rules.
4. Skip correction trades when unresolved unknown broker orders remain active.
5. Recover initial brackets using reconciled entry fills and initialized
   Contract details, then resume persisted rolls. Repeat the comparison if
   roll recovery changed Book.
6. Delegate remaining bracket-record and broker stop-loss protection handling to
   :mod:`haymaker.controller.sync_brackets`.

The coordinator does not disable trading and does not retry.  Any recovery
action returns ``False`` so :meth:`Controller.sync` can start a fresh pass from
current broker/local state.  A caller can request a reconnect-before-correction
mode before cancelling unknown orders or correcting positions. Known execution
gaps must be resolved first, even when broker and Book quantities match.
The default position-mismatch failure policy takes precedence over that gate.
Non-retryable unsafe state raises ``SyncBrokenStateError``.
"""

from __future__ import annotations

import asyncio
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum, auto
from typing import TYPE_CHECKING

import ib_insync as ibi

from haymaker.flex import FlexServiceError
from haymaker.flex_csv import FlexExecution, FlexInputError
from haymaker import misc
from haymaker.book.manual import ManualClose
from haymaker.book.positions import compatible_brackets, sum_quantities
from haymaker.book.rolls import roll_movements
from haymaker.book.orders import EMERGENCY_CLOSE, OrderInfo, cancellation_confirmed
from haymaker.components.messages import StandardOrderRole

from .sync_brackets import BracketSyncError, sync_brackets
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


@dataclass
class SyncRequests:
    """Broker history shared by the passes of one serialized sync cycle."""

    completed: list[ibi.Trade] | None = None
    executions: list[ibi.Fill] | None = None
    flex: bool = False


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
        self,
        controller: Controller,
        restart_before_correction: bool = False,
        requests: SyncRequests | None = None,
    ) -> None:
        """Initialize the coordinator for one controller sync run.

        Args:
            controller: Controller whose broker and local state should be
                reconciled.
            requests: History request budget for this cycle.
            restart_before_correction: When ``True``, unresolved order or
                position mismatches set ``request_restart`` and end the pass
                before cancelling unknown orders or changing logical positions.
                Rebinding and known execution recovery still run first. The
                ``fail`` position-mismatch policy takes precedence.
        """
        self.controller = controller
        self.requests = requests or SyncRequests()
        self.refreshed = False
        self.needs_snapshot = False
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
                (info := book.orders.by_id(key)) is not None and info.cancelled
                for key in close.bracket_ids
            )
        }
        before = book.mutation_number
        async with self.controller._position_lock:
            position_snapshot = await verify_broker_position_source(
                self.controller.ib,
                self.controller.broker_request_timeout,
            )
        if position_snapshot.status is BrokerPositionStatus.REQUEST_UNAVAILABLE:
            self.request_restart = True
            return False
        if self.controller.comparison_interrupted() is not None:
            return False
        if before != book.mutation_number:
            self.needs_snapshot = True
            return False
        if position_snapshot.status is BrokerPositionStatus.SNAPSHOT_DISAGREEMENT:
            return False

        try:
            order_sync = OrderSync(
                self.controller.ib,
                book,
                self.controller._broker_account,
                history=self.requests.executions or (),
            )
            self.controller.verify_broker_account(
                position_snapshot.positions, session_account=order_sync.account
            )
            order_sync.account = self.controller._broker_account or ""
            order_sync.run()
            if order_sync.unresolved:
                self.handle_error_trades(order_sync, position_snapshot.positions)
                if (
                    self.requests.completed is None
                    and not await self._request_completed()
                ):
                    return False
            if order_sync.unresolved and self.requests.completed:
                order_sync.resolve_completed_trades(self.requests.completed)
            self.recover_commissions()
        except (TypeError, ValueError) as exc:
            raise SyncBrokenStateError(
                f"Order execution evidence is inconsistent: {exc}"
            ) from exc
        if reason := book.safety.review_reason:
            raise SyncBrokenStateError(reason)
        if self.controller.comparison_interrupted() is not None:
            return False
        if order_sync.unresolved or order_sync.terminal_gaps:
            for gap in order_sync.terminal_gaps:
                log.warning(gap)
            if self.requests.executions is None:
                await self._refresh_executions(position_snapshot.positions)
            elif not self.requests.flex:
                await self._recover_flex()
            return False
        if order_sync.recovered_fills or order_sync.done:
            self.needs_snapshot = True
            return False
        if not self._verify_manual_closes(ready):
            self.needs_snapshot = True
            return False

        position_sync = PositionSync(
            position_snapshot.positions,
            self.controller.book,
        )
        if any(info._awaiting_positions for info in book.orders.query()):
            if position_sync.errors:
                raise SyncBrokenStateError("Position mismatch after Flex recovery")
            for info in book.orders.active():
                if info.signal_key and info.role in {"STOP_LOSS", "TAKE_PROFIT"}:
                    state = book.positions.for_signal(info.signal_key)
                    if (
                        state is None
                        or state.position_id != info.position_id
                        or not state.filled_quantity
                    ):
                        raise SyncBrokenStateError("Stale bracket after Flex recovery")
            book.confirm_recovered_positions()
        for info in book.orders.query(role=EMERGENCY_CLOSE):
            if info.unsettled or book.incomplete_emergency_close(info):
                raise SyncBrokenStateError(
                    f"Emergency close incomplete for {info.signal_key!r} orderId={info.orderId}"
                )
        partials = [
            info
            for info in book.orders.query(role="OPEN")
            if info.pending_partial_entry
        ]
        if any(info.trade.contract in position_sync.errors for info in partials):
            raise SyncBrokenStateError("Position mismatch for cancelled partial entry")
        position_errors = self._defer_active_position_errors(position_sync.errors)

        if any(book.safety.for_contract(contract) for contract in position_sync.errors):
            raise SyncBrokenStateError("Position mismatch during manual close")
        if position_errors:
            self._report_position_errors(
                position_errors, position_sync.broker_positions
            )
            if self.controller.position_mismatch_policy == "fail":
                # Apply this before restart/order shortcuts and any roll or
                # entry bracket recovery. A fresh net quantity cannot explain an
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

        if order_sync.unknown:
            self.handle_unknown_trades(order_sync.unknown)
            self.needs_snapshot = True
            return False
        awaiting = self.controller._unknown_cancellations
        awaiting[:] = [trade for trade in awaiting if not cancellation_confirmed(trade)]
        if awaiting:
            return False

        # position fixes
        if position_errors:
            try:
                await self.handle_error_positions(
                    position_errors,
                    position_sync.broker_positions,
                )
                self.needs_snapshot = True
            except PositionsOutOfSync as exc:
                raise SyncBrokenStateError(
                    f"local state does not match broker state: {exc}"
                ) from exc
            return False

        confirmations = []
        try:
            for entry in partials:
                saved = asyncio.Event()
                book.finalize_partial_entry(entry, saved.set)
                if not saved.is_set():
                    confirmations.append(saved)
            if confirmations:
                # The shared writer confirms operations in submission order.
                await asyncio.wait_for(
                    confirmations[-1].wait(), self.controller.broker_request_timeout
                )
                self.needs_snapshot = True
                return False
        except (ValueError, TimeoutError) as exc:
            raise SyncBrokenStateError(
                f"Partial entry reconciliation failed: {exc}"
            ) from exc
        for close in ready:
            book.confirm_manual_close(close)
        self.controller.recover_brackets()
        before = book.mutation_number
        try:
            self.controller.future_roller.recover()
        except (RuntimeError, TypeError, ValueError) as exc:
            raise SyncBrokenStateError("futures roll recovery failed") from exc

        if before != book.mutation_number:
            self.needs_snapshot = True
            return False
        try:
            before = book.mutation_number
            settled = await sync_brackets(self.controller)
        except BracketSyncError as exc:
            raise SyncBrokenStateError(f"bracket sync failed: {exc}") from exc
        if settled and (disputed := book.orders.disputed_bracket()) is not None:
            raise SyncBrokenStateError(
                f"Bracket {disputed.orderId} has unresolved size or side"
            )
        self.needs_snapshot = not settled or before != book.mutation_number
        return (
            not self.needs_snapshot and self.controller.comparison_interrupted() is None
        )

    async def _request_completed(self) -> bool:
        """Keep the response for a fresh pass if a callback changed Book."""
        before = self.controller.book.mutation_number
        try:
            self.requests.completed = await asyncio.wait_for(
                self.controller.ib.reqCompletedOrdersAsync(apiOnly=False),
                self.controller.broker_request_timeout,
            )
        except Exception:
            if self.controller.comparison_interrupted() is not None:
                return False
            log.warning("Completed-order history unavailable")
            self.request_restart = True
            return False
        self.needs_snapshot = before != self.controller.book.mutation_number
        return (
            not self.needs_snapshot and self.controller.comparison_interrupted() is None
        )

    async def _recover_flex(self) -> None:
        controller = self.controller
        client = controller.flex_client
        account = controller._broker_account
        book = controller.book
        if client is None or not account:
            return
        residents = book.orders.query()
        counts = Counter(info.orderRef for info in residents)
        candidates = {
            info.orderRef: info
            for info in residents
            if info.orderRef.strip()
            and counts[info.orderRef] == 1
            and (info.discrepancy or info.execution_gap())
            and info.trade.contract.secType != "BAG"
        }
        if not candidates:
            return
        self.requests.flex = True
        self.refreshed = True
        generation = controller.broker_generation
        try:
            rows = await client.fetch(account)
        except (FlexServiceError, FlexInputError):
            log.warning("Flex recovery unavailable")
            return
        if (
            controller.sync_interrupted() is not None
            or controller.broker_generation != generation
            or controller._broker_account != account
        ):
            return
        residents = book.orders.query()
        counts = Counter(info.orderRef for info in residents)
        executions = {
            r.execution.execId: info for info in residents for r in info.fills
        }
        grouped: dict[str, list[FlexExecution]] = defaultdict(list)
        references: dict[tuple[str, str], set[str]] = defaultdict(set)
        for row in rows:
            references[row.report_order_id, row.brokerage_order_id].add(
                row.order_reference
            )
            if row.order_reference in candidates:
                grouped[row.order_reference].append(row)
        try:
            open_ids = {
                current.orderId
                for trade in controller.ib.openTrades()
                if (current := book.orders.match_trade(trade)) is not None
            }
            for ref, group in grouped.items():
                info = candidates[ref]
                if (
                    book.orders.by_id(info.orderId) is not info
                    or info.orderRef != ref
                    or counts[ref] != 1
                    or not (
                        info.execution_gap()
                        or (
                            info.discrepancy
                            and not info.terminal
                            and info.orderId not in open_ids
                        )
                    )
                ):
                    continue
                if any(
                    len(references[r.report_order_id, r.brokerage_order_id]) != 1
                    or executions.get(r.exec_id, info) is not info
                    for r in group
                ):
                    raise ValueError("Ambiguous report group")
                book.recover_flex_executions(
                    info, group, working=info.orderId in open_ids
                )
        except (ValueError, TypeError) as exc:
            raise SyncBrokenStateError(
                "Conflicting Flex evidence requires offline review"
            ) from exc

    async def _refresh_executions(self, positions: tuple[ibi.Position, ...]) -> None:
        """IB caches historical responses without emitting a live event."""
        self.requests.executions = []
        try:
            fills = await asyncio.wait_for(
                self.controller.ib.reqExecutionsAsync(),
                self.controller.broker_request_timeout,
            )
        except Exception:
            log.warning("Execution history unavailable")
            self.request_restart = True
            return
        if self.controller.comparison_interrupted() is None:
            self.controller.verify_broker_account(positions, fills)
            self.requests.executions = fills
            self.refreshed = True

    def _verify_manual_closes(self, ready: set[ManualClose]) -> bool:
        """Check each close before any mismatch correction or bracket remediation."""
        book = self.controller.book
        waiting = False
        for close in book.safety.pending():
            if close.account != self.controller._broker_account:
                raise SyncBrokenStateError("Manual close account changed")
            manual = book.orders.by_id(close.order_id)
            if close.flat:
                if (
                    self.controller.cancel_manual_close_brackets(close)
                    or close not in ready
                    or (manual is not None and manual.unsettled)
                ):
                    waiting = True
            else:
                if manual is None:
                    raise SyncBrokenStateError("Missing pending manual order")
                self.controller.check_manual_status(manual)
        if reason := book.safety.review_reason:
            raise SyncBrokenStateError(reason)
        return not waiting and not self.controller._trading_disabled

    def handle_unknown_trades(self, trades: list[ibi.Trade]) -> None:
        """Cancel unknown broker trades after the configured policy permits it."""
        log.critical(f"Unknown broker orders during sync: {trades}.")
        for trade in trades:
            log.debug(f"Cancelling unknown broker order: {trade.order.orderId}")
            if trade not in self.controller._unknown_cancellations:
                self.controller._unknown_cancellations.append(trade)
                self.controller.cancel(trade)

    def recover_commissions(self) -> None:
        """Check reporting after OrderSync merged resident executions and fees."""
        for info in self.controller.book.orders.query():
            self.controller.check_commission_completion(info)

    def handle_error_trades(
        self, orders: OrderSync, positions: tuple[ibi.Position, ...]
    ) -> None:
        """Record absence without changing the last verified broker status."""
        book = self.controller.book
        broker = {p.contract.conId: p.position for p in positions}
        bracket_ids: dict[int, list[int]] = {}
        for key in sorted(orders.open_ids):
            survivor = book.orders.by_id(key)
            if survivor and survivor.role in {
                StandardOrderRole.STOP_LOSS,
                StandardOrderRole.TAKE_PROFIT,
            }:
                bracket_ids.setdefault(survivor.trade.contract.conId, []).append(key)
        logical = book.positions.by_contract()
        for trade in orders.unresolved:
            info = book.orders.match_trade(trade)
            if info is None:
                raise SyncBrokenStateError(
                    "Missing resident order during reconciliation"
                )
            contract = trade.contract
            observation = dict(
                signal_key=info.signal_key,
                position_id=info.position_id,
                execution_model_name=info.execution_model_name,
                role=info.role,
                orderId=info.orderId,
                permId=info.permId,
                contract=misc.tree(contract),
                side=trade.order.action,
                requested_quantity=trade.order.totalQuantity,
                surviving_exit_ids=bracket_ids.get(contract.conId, []),
                book_quantity=logical.get(contract, 0.0) if contract.conId else None,
                broker_quantity=broker.get(contract.conId, 0.0),
                reason="Absent from open orders without verified terminal status",
            )
            previous = info.discrepancy
            if previous is None or any(
                previous.get(k) != v for k, v in observation.items()
            ):
                info.discrepancy = dict(
                    observation, observed_at=datetime.now(timezone.utc)
                )
                book.save_order(info)
                log.warning("Order terminal status unresolved: %s", observation)

    def _defer_active_position_errors(
        self,
        errors: dict[ibi.Contract, float],
    ) -> dict[ibi.Contract, float]:
        """Bound Book minus broker by each working order's possible movement.

        The broker can still show the pre-fill position, or include executions
        we have yet to receive. A BAG contributes separately on both expiries.
        """
        if not errors:
            return {}
        bounds: dict[ibi.Contract, tuple[float, float]] = {}

        def include(contract: ibi.Contract, applied: float, total: float) -> None:
            low, high = bounds.get(contract, (0.0, 0.0))
            bounds[contract] = (
                sum_quantities((low, applied, -max(0.0, total))),
                sum_quantities((high, applied, -min(0.0, total))),
            )

        for info in self.controller.book.orders.query():
            if not (
                info.active
                or info.trade.orderStatus.status == ibi.OrderStatus.PendingCancel
            ):
                continue
            if info.role in {"OPEN", "CLOSE", "TARGET_ADJUSTMENT"}:
                direction = misc.sign(info.signed_total_quantity)
                include(
                    info.trade.contract,
                    direction * info.executed_quantity,
                    direction * info.working_size,
                )
            elif info.role == "ROLL":
                old, new = roll_movements(info)
                include(info.params["old_contract"], old, -info.signed_total_quantity)
                include(info.params["new_contract"], new, info.signed_total_quantity)

        actionable = errors.copy()
        for contract in errors.keys() & bounds.keys():
            low, high = bounds[contract]
            difference = errors[contract]
            if not low <= difference <= high:
                raise SyncBrokenStateError(
                    f"Position mismatch for {contract.localSymbol or contract.symbol}: "
                    f"Book minus broker {difference} outside working order range [{low}, {high}]"
                )
            log.info(
                "Deferring position comparison for %s while orders settle",
                contract.localSymbol or contract.symbol,
            )
            del actionable[contract]
        if len(actionable) < len(errors):
            self.controller.schedule_sync()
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

    async def handle_error_positions(
        self,
        errors: dict[ibi.Contract, float],
        broker_positions: dict[ibi.Contract, float],
    ) -> None:
        """Correct recoverable Book positions and supersede stale targets."""

        if self.controller.position_mismatch_policy != "correct":
            raise PositionsOutOfSync("Automatic position correction is disabled")
        # Check the whole comparison before applying any inferred correction.
        book = self.controller.book
        corrections = []
        bracket_corrections: list[tuple[OrderInfo, float]] = []
        for contract in errors:
            states = book.positions.signal_positions_for_contract(contract)
            if len(states) != 1:
                raise PositionsOutOfSync(
                    f"Ambiguous signal attribution for conId={contract.conId}"
                )
            state = states[0]
            quantity = broker_positions.get(contract, 0.0)
            if quantity and (
                abs(quantity) < abs(state.filled_quantity)
                or quantity * state.filled_quantity < 0
            ):
                raise PositionsOutOfSync(
                    "Partial reduction or reversal requires review"
                )
            brackets = book.orders.unsettled_brackets(state.signal_key)
            if (
                book.rolls.for_signal(state.signal_key)
                or book.orders.outstanding_adjustments(signal_key=state.signal_key)
                or not compatible_brackets(state, brackets, correcting_to=quantity)
                or any(info.quantity_conflict(info.trade) for info in brackets)
            ):
                raise PositionsOutOfSync(
                    f"Cannot correct unresolved work for {state.signal_key!r}"
                )
            corrections.append((state, quantity))
            bracket_corrections.extend((info, quantity) for info in brackets)

        if bracket_corrections:
            await self.controller._correct_brackets(bracket_corrections)
        if self.controller.comparison_interrupted() is not None:
            return
        # A fill while awaiting broker confirmation invalidates the comparison.
        if any(
            book.positions.for_signal(state.signal_key) is not state
            for state, _ in corrections
        ):
            raise PositionsOutOfSync("Position changed during correction")
        corrected_at = datetime.now(timezone.utc)
        for state, quantity in corrections:
            book.correct_signal_position(state.signal_key, quantity, corrected_at)
            log.error(
                "Corrected position for signal %s to %s", state.signal_key, quantity
            )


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

    def quantities(positions: tuple[ibi.Position, ...]) -> dict[tuple[str, int], float]:
        totals: dict[tuple[str, int], float] = {}
        for position in positions:
            key = position.account, position.contract.conId
            totals[key] = totals.get(key, 0.0) + position.position
        return {key: value for key, value in totals.items() if value}

    cached_quantities = quantities(cached_positions)
    requested_quantities = quantities(requested_positions)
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
