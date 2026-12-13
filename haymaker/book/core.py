"""Coordinate local accounting across state owners; never call the broker.

Collection owners implement data-specific transitions and persistence. Book
sequences changes across them using one fail-stop writer, and completes recovery
before any broker work is permitted. Mutation methods are synchronous; when
queued saving is enabled their return means acceptance, not database commit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from functools import wraps
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Concatenate, ParamSpec, TypeVar

import ib_insync as ibi

from ..misc import valid_trade_fill
from ..validators import finite_number
from ..enums import ExecutionMode
from ..saver import AbstractBaseSaver, MongoSaver
from .manual import ExecutionSafety, ManualClose
from .orders import OrderInfo, FillRecord, OrderStore, _execution_key, fill_direction
from .positions import (
    SignalExecutionState,
    SignalPosition,
    SignalTarget,
    PositionStore,
    ProtectionStore,
    ProtectionState,
)
from .targets import ContractTarget, TargetStore
from .rolls import RollState, RollStore, FutureRollStage
from .portfolio import PortfolioStateStore
from .persistence import (
    DEFAULT_ORDER_COLLECTION_NAME,
    DEFAULT_STATE_COLLECTION_NAME,
    utc_now,
    PersistenceWriter,
)

if TYPE_CHECKING:
    from ..blotter import Blotter

P = ParamSpec("P")
R = TypeVar("R")


def _operation(
    method: Callable[Concatenate[Book, P], R],
) -> Callable[Concatenate[Book, P], R]:
    """Collect nested Book mutations in the initiating call's operation."""

    @wraps(method)
    def mutate(self: Book, /, *args: P.args, **kwargs: P.kwargs) -> R:
        with self._writer.operation():
            return method(self, *args, **kwargs)

    return mutate


class Book:
    """Coordinate typed accounting through state-owning collections.

    Query orders, positions, targets, rolls and portfolios through the named
    owners. Use Book's mutation methods when a change affects accounting across
    owners; do not call their private mutation hooks directly. Book performs no
    allocation or broker API calls.

    Args:
        order_saver: Synchronous keyed order backend; defaults to Mongo orders.
            Injected backends must confirm guarded replacements, raise on failure
            and restore aware UTC datetimes.
        state_saver: Synchronous keyed state backend with the same timestamp and
            failure contract; defaults to Mongo state.
        blotter: Optional reporting service, never an accounting dependency.
        save_async: Queue normal writes on one critical writer; defaults to True.
        max_rejected_orders: Per-model process rejection threshold; defaults to 3.
        restore: Load and repair saved accounting before returning; defaults to False.

    Attributes:
        orders: Order queries and execution attribution.
        positions: Signal and concrete-contract filled positions.
        targets: Accepted signal and contract targets.
        protection: Saved inputs for each current signal position.
        rolls: Durable futures-roll checkpoints.
        portfolios: Opaque custom Portfolio recovery mappings.
        safety: Manual closes awaiting reconciliation and unresolved executions.
        blotter: Optional trade reporting service.
    """

    def __init__(
        self,
        *,
        order_saver: AbstractBaseSaver | None = None,
        state_saver: AbstractBaseSaver | None = None,
        blotter: Blotter | None = None,
        save_async: bool = True,
        max_rejected_orders: int = 3,
        restore: bool = False,
    ) -> None:
        """Assemble owners and finish any requested recovery before enabling queues."""
        order_saver = order_saver or MongoSaver(
            DEFAULT_ORDER_COLLECTION_NAME, query_key="orderId", tz_aware=True
        )
        state_saver = state_saver or MongoSaver(
            DEFAULT_STATE_COLLECTION_NAME, query_key="state_key", tz_aware=True
        )
        self._writer = PersistenceWriter(order_saver, state_saver)
        self.safety = ExecutionSafety(state_saver, self._writer)
        self.orders = OrderStore(order_saver, self._writer)
        self.positions = PositionStore(state_saver, self._writer)
        self.targets = TargetStore(state_saver, self._writer, self.positions)
        self.protection = ProtectionStore(self.positions)
        self.rolls = RollStore(state_saver, self._writer)
        self.portfolios = PortfolioStateStore(state_saver, self._writer)
        self.blotter = blotter
        self.max_rejected_orders = max_rejected_orders
        self._restored = restore
        if restore:
            self._writer.recover()
            self._restore_documents(order_saver.read({}), state_saver.read({}))
            self._recover_position_fills()
            self._repair_contract_positions()
        if save_async:
            self._writer.enable_async()

    @property
    def mutation_number(self) -> int:
        """Identify the last accepted Book mutation, including queued writes."""
        return self._writer.sequence

    def prepare_live_writes(self) -> None:
        """Require queued writes and prevent cold-start bypass of interrupted work."""
        if not self._restored:
            self._writer.recover(replay=False)
        self._writer.enable_async()

    def on_persistence_failure(self, disable_trading: Callable[[str], None]) -> None:
        """Register Controller's trading latch for critical write failures.

        Args:
            disable_trading: Called on the loop with the failure reason.
        """
        self._writer.on_failure = disable_trading

    def order_write_confirmed(self, order_id: int) -> bool:
        """Check the latest required write for a resident order.

        Args:
            order_id: Accepted IB order ID.

        Returns:
            True for a restored or confirmed order while the writer is healthy.
        """
        return self.orders.by_id(order_id) is not None and self._writer.order_confirmed(
            order_id
        )

    def check_writable(self) -> None:
        """Reject new broker work after critical persistence has halted."""
        self._writer.check_writable()

    async def close(self) -> None:
        """Drain accepted critical writes before process shutdown."""
        await self._writer.close()

    def _restore_documents(
        self,
        order_documents: Sequence[Mapping[str, Any]],
        state_documents: Sequence[Mapping[str, Any]],
    ) -> None:
        """Dispatch each physical document once, before cross-state verification."""
        self.orders._restore(order_documents)
        for document in order_documents:
            self._writer.remember("orders", document)
        loaders: dict[str, Callable[[Mapping[str, Any]], None]] = {
            "execution_safety": self.safety._restore,
            "signal_execution": self.positions._restore_signal,
            "contract_position": self.positions._restore_contract_position,
            "contract_execution": self.targets._restore,
            "roll": self.rolls._restore,
            "portfolio": self.portfolios._restore,
        }
        for document in state_documents:
            kind = document.get("state_type")
            if kind not in loaders:
                raise ValueError(f"Unknown Book state_type: {kind!r}")
            loaders[kind](document)
            self._writer.remember("state", document)

    def clear_state(self) -> None:
        """Persist reset tombstones without deleting order or execution evidence."""
        with self._writer.operation(reset=True):
            cleared_at = utc_now()
            contracts = tuple(self.positions.by_contract())
            self.positions._clear(cleared_at)
            self.targets._clear(contracts, cleared_at)
            self.rolls._clear(cleared_at)
            self.portfolios._clear(cleared_at)
            self._repair_contract_positions()

    @_operation
    def _repair_contract_positions(self) -> None:
        """Verify shared contract positions after loading/reset, never during a query."""
        for contract_position in self.positions._rebuild(
            self.orders.query(), self.rolls.all(), self.targets.cutoffs
        ):
            self.positions._put_contract_position(contract_position)

    @_operation
    def save_order(self, info: OrderInfo) -> OrderInfo:
        """Save order evidence before replacing its physical position contribution."""
        registering = self.orders.by_id(info.orderId) is None
        self.orders._put(info)
        if registering and info.role == "STOP_LOSS" and info.signal_key:
            state = self.positions._for_signal(info.signal_key)
            if (
                state
                and state.position_id
                and state.position_id == info.position_id
                and state.execution_model_name == info.execution_model_name
                and state.contract == info.trade.contract
                and not state.protection.stop_installed
            ):
                self.positions._put_signal(
                    replace(
                        state, protection=replace(state.protection, stop_installed=True)
                    )
                )
        changes: dict[tuple[str, str | int], dict[ibi.Contract, float]] = {
            ("order", info.orderId): self.positions._order_contribution(
                info, self.targets.cutoffs
            )
        }
        self.positions._replace_contributions(changes)
        if info.role in {"ROLL", "STOP_LOSS", "TAKE_PROFIT"}:
            for roll in self.rolls.all(active_only=True):
                updated = roll._with_order(info)
                if updated != roll:
                    self.update_roll(replace(updated, updated_at=utc_now()))
        return info

    @_operation
    def rebind_trade(
        self, trade: ibi.Trade, *, during_sync: bool = False
    ) -> ibi.Trade | None:
        """Bind a known live Trade, preserving the identity of its accounted fills.

        Return an unmatched Trade unchanged; return None after a known rebind.
        """
        if during_sync:
            current = self.orders.match_trade(trade)
            if current is not None and current._unchanged_trade(current.trade):
                previous = current.trade
                if previous is trade:
                    return None
                if (
                    vars(previous.order) == vars(trade.order)
                    and previous.orderStatus == trade.orderStatus
                    and previous.contract == trade.contract
                    and previous.log == trade.log
                    and previous.fills == trade.fills
                ):
                    self.orders._rebind(current, trade)
                    return None
        info = self._bind_trade(trade)
        if info is None:
            return trade
        self.save_order(info)
        return None

    def _bind_trade(self, trade: ibi.Trade) -> OrderInfo | None:
        """Validate the incoming Trade before recovering or replacing evidence."""
        self.check_writable()
        info = self.orders.match_trade(trade)
        if info is None:
            return None
        if info.trade is not trade and info.trade.isDone() and info.trade.fills:
            self.recover_terminal_executions(info)
        self.orders._rebind(info, trade)
        return info

    def prune_order(self, order_id: int) -> None:
        """Retire working status while preserving evidence and accounted quantity."""
        info = self.orders.by_id(order_id)
        if info is not None:
            info.trade.orderStatus.status = ibi.OrderStatus.Cancelled
            self.save_order(info)

    def update_position(self, position: SignalPosition) -> SignalPosition:
        """Update filled exposure while preserving its target and protection."""
        current = self.positions._for_signal(position.signal_key)
        if current is None:
            state = SignalExecutionState(
                position=position,
                protection=ProtectionState(
                    signal_key=position.signal_key, position_id=position.position_id
                ),
            )
        else:
            state = replace(
                current,
                position=position,
                protection=(
                    current.protection
                    if position.position_id == current.position_id
                    and position.position_id
                    else ProtectionState(
                        signal_key=position.signal_key, position_id=position.position_id
                    )
                ),
            )
        return self._update_signal_state(state).position

    def update_signal_target(self, target: SignalTarget) -> SignalTarget:
        """Accept a signal setpoint without changing the held position inputs."""
        current = self.positions._for_signal(target.signal_key)
        if current is not None:
            if current.target == target:
                return target
            if (
                current.target_created_at is not None
                and target.target_created_at is not None
                and target.target_created_at < current.target_created_at
            ):
                assert current.target is not None
                return current.target
            state = replace(
                current,
                target=target,
                position=replace(
                    current.position,
                    execution_model_name=target.execution_model_name,
                    updated_at=utc_now(),
                ),
            )
        else:
            state = SignalExecutionState(
                target=target,
                position=SignalPosition(
                    signal_key=target.signal_key,
                    execution_model_name=target.execution_model_name,
                ),
                protection=ProtectionState(
                    signal_key=target.signal_key, position_id=None
                ),
            )
        self._update_signal_state(state)
        return target

    def correct_signal_position(
        self, signal_key: str, filled_quantity: float, corrected_at: datetime
    ) -> SignalPosition:
        """Align filled and desired exposure, preserving blocks and checkpoints."""
        state = self.positions._for_signal(signal_key)
        if state is None:
            raise KeyError(signal_key)
        return self._update_signal_state(
            state.corrected(filled_quantity, corrected_at)
        ).position

    def _update_signal_state(self, state: SignalExecutionState) -> SignalExecutionState:
        """Record authoritative signal state and update its shared net contribution."""
        state = self.positions._checkpoint(
            state, self.orders.received_fill_keys(state.signal_key)
        )
        return self._save_position(state)

    @_operation
    def _save_position(self, state: SignalExecutionState) -> SignalExecutionState:
        """Commit a checkpoint before updating the aggregate position derived from it."""
        self.positions._put_signal(state)
        self.positions._replace_contributions(
            {
                ("signal", state.signal_key): self.positions._position_contribution(
                    state, self.rolls.all(active_only=True)
                )
            }
        )
        return state

    def update_target(self, state: ContractTarget) -> ContractTarget:
        """Accept a latest target, retaining any established accounting reset cutoff."""
        return self.targets._put(state)

    @_operation
    def update_roll(self, state: RollState) -> RollState:
        """Persist a roll checkpoint and replace all affected contributions together."""
        previous = self.rolls.for_series(state.series_key)
        if state.stage is FutureRollStage.COMPLETE:
            if state.mode is ExecutionMode.CONTRACT:
                for target in state.target_transfers:
                    self.update_target(target)
            state = state._released()
        self.rolls._put(state)
        changes: dict[tuple[str, str | int], dict[ibi.Contract, float]] = {
            ("roll", state.series_key): (
                self.positions._roll_contribution(state)
                if state.mode is ExecutionMode.SIGNAL
                and state.stage is not FutureRollStage.COMPLETE
                else {}
            )
        }
        signals = {
            p.signal_key
            for roll in (previous, state)
            if roll is not None
            for p in roll.participants
            if p.signal_key is not None
        }
        for signal in sorted(signals):
            position = self.positions._for_signal(signal)
            changes[("signal", signal)] = (
                self.positions._position_contribution(
                    position, self.rolls.all(active_only=True)
                )
                if position is not None
                else {}
            )
        self.positions._replace_contributions(changes)
        return state

    def effective_quantity(self, signal_key: str) -> float:
        """Return fill-accounted quantity plus relevant working position orders."""

        state = self.positions._for_signal(signal_key)
        quantity = state.filled_quantity if state is not None else 0.0
        working = sum(
            info.signed_working_quantity
            for info in self.orders.active(signal_key=signal_key)
            if info.role in {"OPEN", "CLOSE", "TARGET_ADJUSTMENT"}
        )
        return quantity + working

    def aggregate_with_working(
        self, contract: ibi.Contract, execution_model_name: str | None = None
    ) -> float:
        """Return aggregate logical quantity including matching working orders."""

        return self.positions.filled_quantity(contract) + sum(
            info.signed_working_quantity
            for info in self.orders.active(
                contract=contract,
                execution_model_name=execution_model_name,
            )
            if info.role in {"OPEN", "CLOSE", "TARGET_ADJUSTMENT", "ROLL"}
        )

    def create_signal_position(
        self,
        signal_key: str,
        execution_model_name: str,
        contract: ibi.Contract,
        *,
        target_quantity: float,
        target_created_at: datetime | None,
        metadata: Mapping[str, Any] = MappingProxyType({}),
        protection_inputs: Mapping[str, Any] = MappingProxyType({}),
    ) -> SignalPosition:
        """Create and persist a fresh independently managed position."""

        return self._update_signal_state(
            self.positions._new_position(
                signal_key,
                execution_model_name,
                contract,
                target_quantity=target_quantity,
                target_created_at=target_created_at,
                metadata=metadata,
                protection_inputs=protection_inputs,
            )
        ).position

    def close_signal_position(self, signal_key: str) -> SignalPosition:
        """Close one signal position through the shared accounting path."""
        return self._update_signal_state(
            self.positions._closed_position(signal_key)
        ).position

    def update_blocked_direction(
        self, signal_key: str, direction: Literal[-1, 1] | None
    ) -> SignalPosition:
        """Persist or clear a signal execution stop-out direction."""

        if isinstance(direction, bool) or direction not in (None, -1, 1):
            raise ValueError("direction must be None, -1, or 1")
        state = self.positions._for_signal(signal_key)
        if state is None:
            raise KeyError(signal_key)
        return self._update_signal_state(
            replace(
                state,
                blocked_direction=direction,
                position=replace(state.position, updated_at=utc_now()),
            )
        ).position

    @_operation
    def require_execution_review(
        self,
        reason: str,
        trade: ibi.Trade,
        fill: ibi.Fill | None = None,
        info: OrderInfo | None = None,
    ) -> None:
        """Preserve unsafe evidence without treating it as an attributed fill."""
        self.safety._fault(reason, trade, fill)
        if info is not None and not info.review_reason:
            info.review_reason = reason
            self.save_order(info)

    @_operation
    def admit_manual_close(
        self, info: OrderInfo, close: ManualClose, fill: ibi.Fill
    ) -> None:
        """Checkpoint admission and the first verified execution together."""
        record = info._normalized_fill(info.trade, fill, None)
        self._check_manual_fills(info, info.trade, [record], close)
        self.save_order(info)
        self.safety._put(close)
        self.apply_fill(info.trade, fill)

    @_operation
    def confirm_manual_close(self, close: ManualClose) -> None:
        """Release convergence after Controller verifies cancellations and exposure."""
        self.safety._finish(close)

    def _check_manual_fills(
        self,
        info: OrderInfo,
        trade: ibi.Trade,
        additions: Sequence[FillRecord],
        close: ManualClose | None = None,
    ) -> None:
        if info.role != "MANUAL":
            return
        close = close or self.safety.for_contract(trade.contract)
        if (
            close is None
            or close.conId != trade.contract.conId
            or close.order_id != info.orderId
            or close.flat
        ):
            raise ValueError("Unexpected execution outside a pending manual close")
        quantity = close.original_quantity
        remaining = abs(quantity) - sum(item.execution.shares for item in info.fills)
        if (
            trade.order.totalQuantity != abs(quantity)
            or trade.order.action != ("SELL" if quantity > 0 else "BUY")
            or info.position_id != close.position_id
            or info.signal_key != close.signal_key
            or self.positions.filled_quantity(trade.contract)
            != (remaining if quantity > 0 else -remaining)
        ):
            raise ValueError("Manual close size or ownership changed")
        if close.signal_key:
            state = self.positions.for_signal(close.signal_key)
            if (
                state is None
                or state.position_id != close.position_id
                or state.contract != trade.contract
                or state.execution_model_name != info.execution_model_name
                or state.filled_quantity
                != self.positions.filled_quantity(trade.contract)
            ):
                raise ValueError("Manual close position changed")
        else:
            target = self.targets.for_contract(trade.contract)
            if (
                target is None
                or target.execution_model_name != info.execution_model_name
            ):
                raise ValueError("Manual close contract owner changed")
        for record in additions:
            execution = record.execution
            shares = finite_number(execution.shares, "execution shares")
            finite_number(execution.price, "execution price")
            if (
                not execution.execId
                or execution.acctNumber != close.account
                or execution.orderId not in (0, close.order_id)
                or fill_direction(record) * quantity >= 0
                or not 0 < shares <= remaining
            ):
                raise ValueError("Invalid manual close execution")
            remaining -= shares

    def _after_manual_fill(self, info: OrderInfo, record: FillRecord) -> None:
        close = self.safety.for_contract(record.contract)
        if close is None:
            return
        if info.orderId != close.order_id:
            self.require_execution_review(
                "Competing execution during manual close",
                info.trade,
                record.to_fill(),
                info,
            )
            return
        if self.positions.filled_quantity(record.contract):
            return
        if close.signal_key is None:
            target = self.targets.for_contract(record.contract)
            if target is None:
                raise ValueError("Missing manual close contract target")
            self.update_target(replace(target, target_quantity=0, updated_at=utc_now()))
        self.safety._put(replace(close, flat=True))

    @_operation
    def apply_fill(self, trade: ibi.Trade, fill: ibi.Fill) -> bool:
        """Conditionally apply one unseen Fill and persist evidence first.

        Returns:
            ``True`` when the fill was new and projections changed, otherwise
            ``False`` for a replayed execution.
        """

        if not valid_trade_fill(trade, fill):
            return False
        info = self.orders.match_trade(trade)
        if info is None:
            raise KeyError(
                f"No order record for orderId={trade.order.orderId} "
                f"permId={trade.order.permId}"
            )
        key = _execution_key(trade, fill)
        previous = next(
            (item for item in info.fills if item.deduplication_key == key), None
        )
        record = info._normalized_fill(trade, fill, previous)
        if not isinstance(trade.contract, ibi.Bag):
            fill_direction(record)
        if previous is None:
            if info.discrepancy:
                self._verify_terminal_replay(info, [record])
            self._check_manual_fills(info, trade, [record])
        if record is previous and info._unchanged_trade(trade):
            return False
        self._bind_trade(trade)
        if previous is not None and record is not previous:
            info.fills = tuple(
                record if item is previous else item for item in info.fills
            )
        received = (
            self.orders.received_fill_keys(info.signal_key)
            if info.signal_key and self.positions._for_signal(info.signal_key) is None
            else frozenset()
        )
        new = info.add_fill(record)
        # A replay can still carry a new status, fee, log or broker identity.
        # Evidence must precede the signal checkpoint and net contract position.
        self.save_order(info)
        # A signal first seen after an explicit clear starts beyond previously
        # accounted evidence. Startup repairs intentionally omit this baseline.
        state = self.positions._after_fill(info, record, initial_checkpoint=received)
        if state is not None:
            self._save_position(state)
        if new:
            self._after_manual_fill(info, record)
        return new or state is not None

    @_operation
    def recover_terminal_executions(
        self, info: OrderInfo, broker_fills: Sequence[ibi.Fill] = ()
    ) -> bool:
        """Recover terminal evidence in one order write ahead of its projections.

        Args:
            info: The known terminal order, still bound to its current snapshot.
            broker_fills: Additional evidence already available in the IB cache.

        Returns:
            Whether normalized order evidence changed.
        """
        if info.role == "UNKNOWN":
            # A later rebind must not turn review evidence into a position.
            return False
        candidates = (*info.trade.fills, *broker_fills)
        if not candidates:
            return False
        records = {record.deduplication_key: record for record in info.fills}
        new_keys = []
        for fill in candidates:
            if not valid_trade_fill(info.trade, fill):
                continue
            key = _execution_key(info.trade, fill)
            previous = records.get(key)
            records[key] = info._normalized_fill(info.trade, fill, previous)
            if previous is None:
                new_keys.append(key)

        if tuple(records.values()) == info.fills:
            return False
        additions = [records[key] for key in new_keys]
        if additions:
            info.execution_trade([record.to_fill() for record in additions])
            self._verify_terminal_replay(info, additions)
            self._check_manual_fills(info, info.trade, additions)
        for record in additions:
            info.add_fill(record)
        info.fills = tuple(records.values())
        self.save_order(info)
        for record in sorted(additions, key=lambda record: record.time):
            updated = self.positions._after_fill(info, record)
            if updated is not None:
                self._save_position(updated)
        if additions:
            self._after_manual_fill(info, additions[-1])
        return True

    def _verify_terminal_replay(
        self, info: OrderInfo, additions: Sequence[FillRecord]
    ) -> None:
        """Reject historical fills when the position may already reflect them."""
        state = (
            self.positions._for_signal(info.signal_key)
            if info.signal_key is not None
            else None
        )
        if (
            info.discrepancy
            and state is not None
            and state.fill_recovery_cutoff is not None
            and state.fill_recovery_cutoff >= info.submitted_at
        ):
            raise ValueError(
                f"Reconcile the correction before recovering order {info.orderId}"
            )
        cutoffs = self.targets.cutoffs
        for evidence in additions:
            executed_at = evidence.execution.time or evidence.time
            cutoff = cutoffs.get(evidence.contract.conId)
            if (cutoff is not None and executed_at <= cutoff) or (
                state is not None
                and (
                    (
                        state.fill_recovery_cutoff is not None
                        and executed_at <= state.fill_recovery_cutoff
                    )
                    or (
                        info.position_id != state.position_id
                        and state.position.updated_at is not None
                        and executed_at <= state.position.updated_at
                    )
                )
            ):
                raise ValueError(
                    f"Execution {evidence.deduplication_key} for order {info.orderId} "
                    "predates a reset, correction or position change"
                )
            if not isinstance(info.trade.contract, ibi.Bag):
                fill_direction(evidence)

    def _recover_position_fills(self) -> None:
        """Finish missing signal projections without replaying checkpointed fills."""
        evidence = sorted(
            (
                (record.time, info.orderId, index, info, record)
                for info in self.orders.query()
                if info.signal_key is not None
                and not isinstance(info.trade.contract, ibi.Bag)
                for index, record in enumerate(info.fills)
            ),
            key=lambda item: item[:3],
        )
        for _, _, _, info, record in evidence:
            state = self.positions._after_fill(info, record)
            if state is not None:
                self.positions._put_signal(state)

    @_operation
    def update_commission(
        self,
        trade: ibi.Trade,
        fill: ibi.Fill,
        report: ibi.CommissionReport,
    ) -> bool:
        """Save a verified fee, even if its execution has yet to be accounted.

        Returns:
            Whether the resident order gained new evidence.
        """
        info = self.orders.match_trade(trade)
        if info is None or not valid_trade_fill(trade, fill):
            return False
        if not isinstance(report, ibi.CommissionReport):
            raise TypeError("report must be an ib_insync.CommissionReport")
        if not report.execId or report.execId != fill.execution.execId:
            raise ValueError("Commission report does not identify its execution")
        finite_number(report.commission, "commission")
        finite_number(report.realizedPNL, "realizedPNL")
        key = report.execId
        previous = next(
            (item for item in info.fills if item.deduplication_key == key), None
        )
        record = info._normalized_fill(trade, fill, previous)
        saved = previous or info.pending_commissions.get(key)
        if (
            saved is not None
            and saved.commission_report == report
            and info._unchanged_trade(trade)
        ):
            return False
        # A fee callback alone must never recover quantity from Trade diagnostics.
        self.orders._rebind(info, trade)
        updated = replace(record, commission_report=replace(report))
        if previous is None:
            info.pending_commissions[key] = updated
        else:
            info.fills = tuple(
                updated if item is previous else item for item in info.fills
            )
        for item in trade.fills:
            if item.execution.execId == key and valid_trade_fill(trade, item):
                ibi.util.dataclassUpdate(item.commissionReport, report)
        self.save_order(info)
        return True

    def verify_for_rejections(self, execution_model_name: str) -> bool:
        """Return whether a model is below the configured process rejection limit."""
        return (
            self.orders.rejection_count(execution_model_name) < self.max_rejected_orders
        )

    def execution_model_names(self) -> set[str]:
        """Return all persisted model names referenced by live state."""

        return {
            *(
                state.execution_model_name
                for state in self.positions._signal_states().values()
            ),
            *(state.execution_model_name for state in self.targets.all()),
            *(info.execution_model_name for info in self.orders.query()),
        }
