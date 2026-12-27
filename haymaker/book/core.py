"""Coordinate local accounting across state owners; never call the broker.

Collection owners implement data-specific transitions and persistence. Book
sequences changes across them using one fail-stop writer, and completes recovery
before any broker work is permitted. Mutation methods are synchronous; when
queued saving is enabled their return means acceptance, not database commit.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from functools import wraps
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, Concatenate, ParamSpec, TypeVar

import ib_insync as ibi

from ..flex_csv import FlexExecution
from .flex_recovery import validated_records
from ..misc import sign, valid_trade_fill
from ..validators import (
    aware_datetime,
    finite_number,
    qualified_contract,
    non_empty_string,
)
from ..contract_registry import ContractRegistry
from ..enums import ExecutionMode
from ..saver import AbstractBaseSaver, MongoSaver
from .manual import ExecutionSafety, ManualClose
from .orders import (
    EMERGENCY_CLOSE,
    OrderAttribution,
    OrderFailure,
    OrderInfo,
    FillRecord,
    OrderStore,
    fill_direction,
    submitted_quantity,
    valid_commission,
)
from .positions import (
    SignalExecutionState,
    SignalPosition,
    SignalTarget,
    PositionStore,
    ProtectionStore,
    ProtectionState,
    sum_quantities,
)
from .targets import ContractTarget, TargetStore, ContractExecutionState
from .rolls import (
    RollState,
    RollStore,
    FutureRollStage,
    roll_endpoints,
    roll_movements,
    shared_signals,
)
from .portfolio import PortfolioStateStore
from .persistence import (
    DEFAULT_ORDER_COLLECTION_NAME,
    DEFAULT_STATE_COLLECTION_NAME,
    utc_now,
    book_metadata,
    PersistenceWriter,
)

if TYPE_CHECKING:
    from ..blotter import Blotter

log = logging.getLogger(__name__)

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
        restore: Replay pending writes and load saved accounting before returning.
        contract_registry: Qualified registry for contract execution ownership.
        auto_roll_futures: Use registered specifications for targets and discover
            past holdings. LiveRuntime supplies the process setting.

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
        contract_registry: ContractRegistry | None = None,
        auto_roll_futures: bool = True,
    ) -> None:
        """Assemble owners and finish any requested recovery before enabling queues."""
        order_saver = order_saver or MongoSaver(
            DEFAULT_ORDER_COLLECTION_NAME, query_key="orderId", tz_aware=True
        )
        state_saver = state_saver or MongoSaver(
            DEFAULT_STATE_COLLECTION_NAME, query_key="state_key", tz_aware=True
        )
        if not isinstance(auto_roll_futures, bool):
            raise TypeError("futures.auto_roll_futures must be a bool")
        self._writer = PersistenceWriter(
            order_saver, state_saver, auto_roll_futures=auto_roll_futures
        )
        self.safety = ExecutionSafety(state_saver, self._writer)
        self.orders = OrderStore(order_saver, self._writer)
        self._state_saver = state_saver
        self.contract_registry = contract_registry
        self.execution_mode: ExecutionMode | None = None
        self.account: str | None = None
        self._reset_at: datetime | None = None
        self.rolls = RollStore(state_saver, self._writer)
        self.positions = PositionStore(state_saver, self._writer, self.rolls)
        self.targets = TargetStore(state_saver, self._writer, self.positions)
        self.protection = ProtectionStore(self.positions)
        self.portfolios = PortfolioStateStore(state_saver, self._writer)
        self.blotter = blotter
        self.max_rejected_orders = max_rejected_orders
        self._writer.on_confirm = self._confirmed
        self._order_saver = order_saver
        self._deferred_signals: dict[int, str] = {}
        self._on_eviction: Callable[[OrderInfo], None] | None = None
        self._restored = restore
        if restore:
            self._writer.recover()
            states = state_saver.read({})
            markers = [row for row in states if row.get("state_key") == "book:current"]
            if len(markers) != 1 and (states or order_saver.has_orders()):
                raise ValueError("Missing or ambiguous Book schema marker")
            if markers:
                self._writer.check_identity(markers[0])
            self._restore_documents(order_saver.read({"terminated": False}), states)
        if save_async:
            self._writer.enable_async()

    @property
    def auto_roll_futures(self) -> bool:
        """Use one target interpretation throughout this Book's lifetime."""
        return self._writer.auto_roll_futures

    @property
    def mutation_number(self) -> int:
        """Identify the last accepted Book mutation, including queued writes."""
        return self._writer.sequence

    def prepare_live_writes(self) -> None:
        """Require queued writes and check injected Books for interrupted work."""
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
        loaders: dict[str, Callable[[Mapping[str, Any]], None]] = {
            "execution_safety": self.safety._restore,
            "signal_execution": self.positions._restore_signal,
            "book": self._restore_metadata,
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

    def account_reset(
        self,
        liquidations: Sequence[tuple[ibi.Trade, datetime]],
        marks: Mapping[int, float],
    ) -> None:
        """Account verified broker closes and retire decisions in one Book operation.

        Args:
            liquidations: Actual market Trades and submission times after reset.
            marks: Available market prices by conId for offsetting signals.

        Raises:
            ValueError: If the broker closes cannot be attributed to this Book.
        """
        if self.safety.review_reason or self.safety.pending():
            raise ValueError("Unresolved execution review or manual close")
        if any(
            info.unsettled or info.role == "UNKNOWN" for info in self.orders.query()
        ):
            raise ValueError("Outstanding order evidence prevents reset accounting")
        if (
            any(
                roll.stage in (FutureRollStage.SUBMITTING_ROLL, FutureRollStage.BLOCKED)
                for roll in self.rolls.all(active_only=True)
            )
            or self.rolls.active_signal()
        ):
            raise ValueError("Unresolved roll attribution prevents reset accounting")

        remaining = self.positions.by_contract()
        prices = {key: (price, "market") for key, price in marks.items()}
        with self._writer.operation(reset=True):
            for trade, submitted in liquidations:
                contract = trade.contract
                if remaining.pop(contract, None) != -submitted_quantity(trade.order):
                    raise ValueError(
                        f"Reset quantity differs from Book for conId={contract.conId}"
                    )
                price = self._account_liquidation(trade, submitted)
                prices[contract.conId] = (price, "execution")
            if remaining:
                raise ValueError(
                    "Book contains positions without corresponding broker closes"
                )
            self.clear_state(prices=prices)

    def _account_liquidation(self, trade: ibi.Trade, submitted: datetime) -> float:
        """Bind each real fill once, retaining the shares of a net liquidation."""
        if any(fill.execution.acctNumber != self.account for fill in trade.fills):
            raise ValueError("Reset execution account differs from Book")
        signals = self.positions.signal_positions_for_contract(trade.contract)
        signal = signals[0] if len(signals) == 1 else None
        target = self.targets.for_holding(trade.contract)
        model = target.execution_model_name if target else "reset_liquidation"
        params = {}
        if len(signals) > 1:
            params["reset_allocations"] = [
                dict(
                    signal_key=p.signal_key,
                    position_id=p.position_id,
                    execution_model_name=p.execution_model_name,
                    quantity=-p.filled_quantity,
                )
                for p in signals
            ]
        info = OrderInfo(
            role="LIQUIDATION",
            trade=trade,
            submitted_at=submitted,
            generated_reference=True,
            execution_model_name=signal.execution_model_name if signal else model,
            signal_key=signal.signal_key if signal else None,
            position_id=signal.position_id if signal else None,
            params=params,
        )
        self.recover_terminal_executions(info)
        quantity, price = info.execution_totals()
        if (
            info.unsettled
            or quantity != abs(info.signed_total_quantity)
            or price is None
        ):
            raise ValueError(
                f"Incomplete reset execution evidence for orderId={info.orderId}"
            )
        return price

    def clear_state(
        self, *, prices: Mapping[int, tuple[float, str]] | None = None
    ) -> None:
        """Persist reset tombstones without deleting order or execution evidence.

        Args:
            prices: Common prices and their sources by conId for shared closes.
        """
        with self._writer.operation(reset=True):
            cleared_at = utc_now()
            # An accepted order may have no signal state yet at reset.
            if self.orders.query():
                self._reset_at = cleared_at
                self._save_metadata()
            self.positions._clear(cleared_at, prices)
            self.targets._clear(cleared_at)
            self.rolls._clear(cleared_at)
            self.portfolios._clear(cleared_at)

    def _restore_metadata(self, data: Mapping[str, Any]) -> None:
        self._reset_at = data["reset_at"]
        if self._reset_at is not None:
            aware_datetime(self._reset_at, "reset_at")
        self.execution_mode = (
            ExecutionMode(data["execution_mode"])
            if data["execution_mode"] is not None
            else None
        )
        self.account = (
            non_empty_string(data["account"], "account")
            if data["account"] is not None
            else None
        )

    @_operation
    def publish_identity(
        self, *, mode: ExecutionMode | None = None, account: str | None = None
    ) -> None:
        """Publish the registered execution mode and verified account once known.

        Raises:
            ValueError: If either identity conflicts with the saved Book.
        """
        if mode is not None and (
            not isinstance(mode, ExecutionMode)
            or self.execution_mode not in (None, mode)
        ):
            raise ValueError("Book execution mode conflict")
        if account is not None and self.account not in (
            None,
            non_empty_string(account, "account"),
        ):
            raise ValueError("Book account conflict")
        mode, account = mode or self.execution_mode, account or self.account
        if (mode, account) == (self.execution_mode, self.account):
            return
        self.execution_mode, self.account = mode, account
        self._save_metadata()

    def _save_metadata(self) -> None:
        self._writer.save(
            self._state_saver,
            book_metadata(
                mode=self.execution_mode.value if self.execution_mode else None,
                auto_roll_futures=self.auto_roll_futures,
                account=self.account,
                reset_at=self._reset_at,
            ),
        )

    def _member_key(self, contract: ibi.Contract) -> str:
        registry = self.contract_registry
        con_id = qualified_contract(contract).conId
        if registry is None:
            raise ValueError("Contract execution requires a qualified ContractRegistry")
        key = registry.contract_spec_key(contract)
        if not any(
            member.conId == con_id for member in registry.contracts_for(contract)
        ):
            raise ValueError(f"Unqualified member conId={con_id}")
        return key

    def validate_target_contract(self, contract: ibi.Contract) -> str:
        """Check the configured target address and return its declaration key."""
        if not self.auto_roll_futures:
            return self._member_key(contract)
        registry = self.contract_registry
        if registry is None or registry.get_selector(contract) is None:
            raise ValueError(f"No qualified contract_spec registered for {contract!r}")
        key = registry.contract_spec_key(contract)
        if key != ContractRegistry.hash_contract(contract):
            raise ValueError("Automatic rolling requires a registered contract_spec")
        return key

    def contract_roll(self, contract: ibi.Contract) -> RollState | None:
        """Reserve an automatic specification or a user-managed roll endpoint."""
        if not self.auto_roll_futures:
            return self.rolls.for_contract(contract)
        roll = self.rolls.for_series(ContractRegistry.hash_contract(contract))
        return roll if roll and roll.stage is not FutureRollStage.COMPLETE else None

    def manual_close_pending(self, contract: ibi.Contract) -> bool:
        """A manual close reserves the same holdings as the affected target."""
        if not self.auto_roll_futures:
            return bool(self.safety.for_contract(contract))
        if not self.safety.pending():
            return False
        assert self.contract_registry is not None
        return any(
            self.safety.for_contract(c)
            for c in self.contract_registry.contracts_for(contract)
        )

    def _owner(
        self, contract: ibi.Contract, *, target: bool = False
    ) -> ContractExecutionState:
        key = (
            self.validate_target_contract(contract)
            if target
            else self._member_key(contract)
        )
        registry = self.contract_registry
        assert registry is not None
        con_id = contract.conId
        for other in self.positions._contracts.values():
            if other.contract_spec_key != key and (
                con_id in other.positions or con_id in other.targets
            ):
                raise ValueError(f"Conflicting contract owner for conId={con_id}")
        return self.positions._contracts.get(key) or ContractExecutionState(
            contract_spec_key=key, contract_spec=registry.contract_spec_for(contract)
        )

    def _verify_shared_roll(
        self,
        contract: ibi.Contract,
        order: ibi.Order,
        info: OrderAttribution,
        signed_quantity: float,
        resident: OrderInfo | None,
    ) -> None:
        members = shared_signals(contract, info, signed_quantity)
        old, new = roll_endpoints(contract, info)
        registry = self.contract_registry
        if (
            self.execution_mode is not ExecutionMode.SIGNAL
            or not self.account
            or order.account not in ("", self.account)
            or registry is None
            or not isinstance(old, ibi.Future)
            or not isinstance(new, ibi.Future)
            or self._member_key(old) != self._member_key(new)
            or registry.series_key(old) != info.params.get("roll_state_key")
            or registry.series_key(new) != info.params.get("roll_state_key")
        ):
            raise ValueError("Shared roll account, mode or series mismatch")
        roll = self.rolls.for_series(info.params["roll_state_key"])
        if (
            resident is not None
            and resident.terminal
            and not resident.execution_gap()
            and (
                roll is None
                or roll.stage is FutureRollStage.COMPLETE
                or roll.generation != info.params["roll_generation"]
            )
        ):
            # A settled order can outlive its generation while awaiting fees.
            return
        if (
            roll is None
            or roll.mode is not ExecutionMode.SIGNAL
            or roll.executor_name != info.execution_model_name
            or any(
                info.params.get(key) != value
                for key, value in roll._bag_params().items()
            )
            or (resident is None and roll.stage is not FutureRollStage.SUBMITTING_ROLL)
            or (resident is not None and roll.roll_order_id != resident.orderId)
        ):
            raise ValueError("Shared roll differs from the reserved group")
        if resident is None:
            if self.safety.for_contract(old) or self.safety.for_contract(new):
                raise ValueError("Shared roll endpoint reserved for manual close")
            for member in members:
                key = member["signal_key"]
                held = self.positions.for_signal(key)
                if (
                    self.safety.for_signal(key)
                    or not held
                    or held.contract != old
                    or held.position_id != member["position_id"]
                    or held.filled_quantity != member["filled_quantity"]
                    or held.execution_model_name != member["execution_model_name"]
                ):
                    raise ValueError("Shared roll position unavailable")

    def order_owner(self, info: OrderInfo) -> ContractExecutionState | None:
        """Resolve the ownership of a registered or restored order."""
        resident = self.orders.by_id(info.orderId)
        if resident is None:
            info.observe_trade(info.trade)
        return self._order_owner(
            info.trade.contract,
            info.trade.order,
            info,
            info.signed_total_quantity,
            resident,
        )

    def _order_owner(
        self,
        contract: ibi.Contract,
        order: ibi.Order,
        info: OrderAttribution,
        signed_quantity: float,
        resident: OrderInfo | None = None,
    ) -> ContractExecutionState | None:
        if "roll_signals" in info.params:
            self._verify_shared_roll(contract, order, info, signed_quantity, resident)
            return None
        if info.signal_key and info.contract_spec_key is not None:
            raise ValueError("Conflicting order attribution")
        if info.role == "UNKNOWN":
            return None
        if info.signal_key and not isinstance(contract, ibi.Bag):
            return None
        if info.role == "LIQUIDATION":
            return next(
                (
                    owner
                    for owner in self.positions._contracts.values()
                    if contract.conId in owner.positions
                    and owner.positions[contract.conId].filled_quantity
                    == -signed_quantity
                ),
                None,
            )
        if not isinstance(contract, ibi.Bag):
            return self._owner(contract)
        old, new = roll_endpoints(contract, info)
        if (
            self.execution_mode is ExecutionMode.SIGNAL
            and not info.signal_key
            or self.execution_mode is ExecutionMode.CONTRACT
            and info.signal_key
        ):
            raise ValueError("Roll ownership conflicts with execution mode")
        owner = self._owner(old)
        if self._owner(new).contract_spec_key != owner.contract_spec_key:
            raise ValueError("Roll endpoints require one contract owner")
        return None if info.signal_key else owner

    @_operation
    def validate_ownership(self) -> None:
        """Verify restored holdings and pending work after qualification."""
        registry = self.contract_registry
        if registry is None:
            raise ValueError("Missing ContractRegistry")
        reserved = {
            c.conId
            for roll in self.rolls.all(active_only=True)
            for c in (roll.old_contract, roll.new_contract)
        }
        for signal in self.positions._signal_states().values():
            if signal.contract and (signal.position_id or signal.filled_quantity):
                self._member_key(signal.contract)
            if signal.target_contract is not None and (
                signal.target_quantity or signal.filled_quantity
            ):
                self.validate_target_contract(signal.target_contract)
            elif (
                signal.target_quantity
                and signal.target_quantity != signal.filled_quantity
            ):
                raise ValueError("Pending signal target has no contract")
        for info in self.orders.query():
            if "roll_signals" in info.params:
                self.order_owner(info)
                continue
            # A settled optional rejection can outlive its expiry in the registry.
            if (
                info.rejected_take_profit_restoration
                or info._incomplete_reason() is None
            ):
                continue
            if info.signal_key:
                if isinstance(info.trade.contract, ibi.Bag):
                    self.order_owner(info)
                else:
                    self._member_key(info.trade.contract)
                continue
            if info.role in {"UNKNOWN", "LIQUIDATION"}:
                continue
            owner = self.order_owner(info)
            if (
                owner is None
                or owner.contract_spec_key != info.contract_spec_key
                or info.contract_spec_key not in self.positions._contracts
            ):
                raise ValueError("Missing or conflicting restored order owner")
            if isinstance(info.trade.contract, ibi.Bag):
                reserved.update(
                    info.params[name].conId for name in ("old_contract", "new_contract")
                )
            else:
                reserved.add(info.trade.contract.conId)
        changes = []
        for state in self.positions._contracts.values():
            targets = dict(state.targets)
            for con_id, target in state.targets.items():
                if (
                    not self.auto_roll_futures
                    and not target.target_quantity
                    and con_id not in state.positions
                    and con_id not in reserved
                ):
                    try:
                        members = registry.contracts_for(state.contract_spec)
                    except KeyError:
                        members = ()
                    if not any(member.conId == con_id for member in members):
                        del targets[con_id]
            for position in state.positions.values():
                if self._member_key(position.contract) != state.contract_spec_key:
                    raise ValueError("Restored contract membership changed")
            for target in targets.values():
                if (
                    self.validate_target_contract(target.contract)
                    != state.contract_spec_key
                ):
                    raise ValueError("Restored contract target membership changed")
            if targets != state.targets:
                changes.append(replace(state, targets=targets))
        for roll in self.rolls.all(active_only=True):
            for endpoint in (roll.old_contract, roll.new_contract):
                if registry.series_key(endpoint) != roll.series_key:
                    raise ValueError("Restored roll membership changed")
        for state in changes:
            self.targets._save(state)

    @_operation
    def save_order(self, info: OrderInfo) -> OrderInfo:
        """Register attribution and checkpoint any dependent bracket or roll state."""
        self._record_order(info)
        self._settle_cancellation(info)
        return info

    def _record_order(self, info: OrderInfo) -> None:
        registering = self.orders.by_id(info.orderId) is None
        owner = self.order_owner(info) if registering else None
        if owner is not None:
            if info.contract_spec_key not in (None, owner.contract_spec_key):
                raise ValueError("Order owner changed")
            info.contract_spec_key = owner.contract_spec_key
        self.orders._put(info)
        if (
            owner is not None
            and owner.contract_spec_key not in self.positions._contracts
        ):
            if self.auto_roll_futures:
                owner = replace(owner, execution_model_name=info.execution_model_name)
            self.targets._save(owner)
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
        if info.role == "ROLL" or info.is_bracket:
            for roll in self.rolls.all(active_only=True):
                updated = roll._with_order(info)
                if updated != roll:
                    self.update_roll(replace(updated, updated_at=utc_now()))

    def _bind(
        self, info: OrderInfo, trade: ibi.Trade, failure: OrderFailure | None
    ) -> bool:
        """Apply the outcome before saving any dependent order or position state."""
        changed = self.orders._rebind(info, trade)
        if failure is None:
            return changed
        if failure.rejection_code is not None and not info.rejected:
            info.rejection_code = failure.rejection_code
            self.orders.register_rejection(info.execution_model_name)
            self._withdraw_target(info)
        if failure.review_reason:
            info.review_reason = failure.review_reason
            if failure.unsafe:
                self.safety._fault(failure.review_reason, trade, None)
        return True

    def _withdraw_target(self, info: OrderInfo) -> None:
        """End this attempt while preserving newer decisions and any holding."""
        created = info.params.get("target_created_at")
        if created is None:
            return
        if info.role in {"OPEN", "CLOSE"} and info.signal_key:
            state = self.positions._for_signal(info.signal_key)
            if (
                state
                and state.position_id == info.position_id
                and state.target_created_at == created
            ):
                self._update_signal_state(
                    replace(state, target=None, withdrawn_target_created_at=created)
                )
        elif info.role == "TARGET_ADJUSTMENT" and info.contract_spec_key:
            self.targets._withdraw(info.contract_spec_key, info.trade.contract, created)

    @_operation
    def rebind_trade(
        self, trade: ibi.Trade, *, during_sync: bool = False
    ) -> ibi.Trade | None:
        """Bind a known live Trade, preserving the identity of its accounted fills.

        Return an unmatched Trade unchanged; return None after a known rebind.
        """
        info = self.orders.match_trade(trade)
        if info is None:
            return trade
        self.rebind_known_trade(info, trade, during_sync=during_sync)
        return None

    @_operation
    def rebind_known_trade(
        self,
        info: OrderInfo,
        trade: ibi.Trade,
        *,
        during_sync: bool = False,
        failure: OrderFailure | None = None,
    ) -> None:
        """Bind a matched Trade, recording live callbacks and new session evidence.

        Args:
            info: Resident order verified by ``orders.match_trade``.
            trade: Current broker handle for that order.
            during_sync: Skip a periodic write if the lifecycle, identity, log and
                required execution quantity are unchanged.
            failure: Any newly identified refusal or unconfirmed outcome.
        """
        if self._bind(info, trade, failure) or not during_sync:
            self.save_order(info)

    def unbind_order_events(self, order_id: int, owner: object) -> None:
        """Release one listener's callbacks while keeping other owners bound."""
        info = self.orders.by_id(order_id)
        if info:
            for event, callback in info._bindings.pop(owner, ()):
                event.disconnect(callback)

    def bind_order_events(
        self, trade: ibi.Trade, owner: object, **callbacks: Any
    ) -> None:
        """Attach listeners to the current Trade until rebind or eviction.

        Args:
            trade: Current broker object for a resident order.
            owner: Hashable key identifying one set of listeners.
            **callbacks: Trade event names mapped to their callbacks.
        """
        info = self.orders.match_trade(trade)
        if info is None or info.trade is not trade or owner in info._bindings:
            return
        bindings = info._bindings[owner] = []
        for name, callback in callbacks.items():
            event = getattr(trade, name)
            event.connect(callback)
            bindings.append((event, callback))

    def on_order_eviction(self, callback: Callable[[OrderInfo], None]) -> None:
        """Register Controller cleanup for confirmed terminations."""
        self._on_eviction = callback

    def incomplete_emergency_close(self, info: OrderInfo) -> bool:
        """Keep a cancelled emergency exit resident while its position remains."""
        if info.role != EMERGENCY_CLOSE or not info.signal_key:
            return False
        state = self.positions.for_signal(info.signal_key)
        return bool(
            state and state.position_id == info.position_id and state.filled_quantity
        )

    def _outstanding_reason(self, info: OrderInfo) -> str | None:
        if info._awaiting_positions or info.pending_partial_entry:
            return "positions"
        if info._awaiting_session:
            return "session"
        if self.incomplete_emergency_close(info):
            return "emergency"
        if reason := info._incomplete_reason():
            return reason
        for close in self.safety.pending():
            if info.orderId in close.bracket_ids or (
                close.order_id == info.orderId and not close.flat
            ):
                return "manual"
        for roll in self.rolls.all(active_only=True):
            if (
                info.orderId == roll.roll_order_id
                and (roll.stage is FutureRollStage.ROLL_ORDER_ACTIVE or info.rejected)
            ) or any(
                info.orderId in item.order_ids() for item in roll.brackets.values()
            ):
                return "roll"
        if (
            not self._writer.order_confirmed(info.orderId)
            or self._writer.recovery_sequence > self._writer.acknowledged
        ):
            return "storage"
        return None

    def outstanding_orders(self) -> dict[str, tuple[int, float]]:
        """Summarize orders still in memory.

        Returns:
            Each reason mapped to its count and oldest submission age in seconds.
            A commission wait has complete execution quantities but lacks a fee.
        """
        result: dict[str, tuple[int, float]] = {}
        now = utc_now()
        for info in self.orders.query():
            reason = self._outstanding_reason(info) or "storage"
            count, oldest = result.get(reason, (0, 0.0))
            result[reason] = count + 1, max(
                oldest, (now - info.submitted_at).total_seconds()
            )
        return result

    @_operation
    def finalize_partial_entry(
        self, info: OrderInfo, confirmed: Callable[[], None]
    ) -> None:
        """Save the reconciled OPEN and its held basis before resuming execution.

        Args:
            info: Resident partial entry matched to a fresh position comparison.
            confirmed: Called after the order and signal write succeeds.

        Raises:
            ValueError: If ownership or execution evidence is inconsistent.
        """
        if (
            not info.pending_partial_entry
            or not info.signal_key
            or info.review_reason
            or info.discrepancy
            or info.execution_gap()
            or info.pending_commissions
            or self.orders.by_id(info.orderId) is not info
        ):
            raise ValueError("Unresolved partial entry evidence")
        state = self.positions._for_signal(info.signal_key)
        entries = [
            item
            for item in self.orders.query(signal_key=info.signal_key, role="OPEN")
            if item.position_id == info.position_id
        ]
        if state is None or len(entries) != 1:
            raise ValueError("Ambiguous partial entry owner")
        protection = state.protection._with_entry(
            info, state.position, reconciled_partial=True
        )
        if protection is state.protection:
            raise ValueError("Partial entry does not match held position")
        info.partial_entry_finalized = True
        self._update_signal_state(replace(state, protection=protection))
        self.save_order(info)
        self._writer.after_confirmation(confirmed)

    def confirm_recovered_positions(self) -> None:
        """Release Flex evidence only after a fresh broker comparison."""
        for info in self.orders.query():
            if info._awaiting_positions:
                info._awaiting_positions = False
                self._finalize(info)

    def compare_session(self) -> None:
        """Keep session candidates resident until cached fills have been checked."""
        for info in self.orders.query():
            info._awaiting_session = True

    def session_compared(self) -> None:
        """Release restored orders after checking session executions and quantities."""
        for info in self.orders.query():
            if info._awaiting_session:
                info._awaiting_session = False
                self._settle_cancellation(info)
                if not info.terminated:
                    self._finalize(info)

    def _finalize(self, info: OrderInfo) -> None:
        if self._outstanding_reason(info) is None:
            self._writer.save(self._order_saver, {**info.encode(), "terminated": True})

    def _confirmed(self, sequence: int, orders: dict[int, bool]) -> None:
        """Ignore superseded acknowledgements, including stale final markers."""
        for key, terminated in orders.items():
            if self._writer.required.get(key) != sequence:
                continue
            info = self.orders.by_id(key)
            assert info is not None
            if terminated:
                info.terminated = True
                self.orders._evict(info)
                self._writer.forget_order(info.orderId)
                if self._on_eviction:
                    self._on_eviction(info)
            else:
                self._finalize(info)
        if sequence == self._writer.recovery_sequence:
            for info in self.orders.query():
                self._finalize(info)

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

    def transfer_signal_position(self, roll: RollState) -> None:
        """Move the filled participant and its protection basis in one write.

        A retry on the destination has already applied the spread. An unknown
        adjustment stays unknown even when this roll supplies a price.
        """
        participant = roll.current_participant
        if (
            roll.mode is not ExecutionMode.SIGNAL
            or roll.stage is not FutureRollStage.ROLL_FILLED
            or not roll._cancelled()
            or self.rolls.for_series(roll.series_key) != roll
            or not participant
            or not participant.signal_key
            or not participant.position_id
            or not roll._balanced()
            or roll.reference_price is None
        ):
            raise ValueError("Invalid signal roll transfer")
        state = self.positions._for_signal(participant.signal_key)
        if (
            not state
            or state.position_id != participant.position_id
            or state.execution_model_name != participant.execution_model_name
            or state.filled_quantity != participant.filled_quantity
        ):
            raise ValueError("Signal position changed while roll was in flight")
        if state.contract == roll.new_contract:
            return
        if state.contract != roll.old_contract:
            raise ValueError("Signal position moved to an unexpected Contract")
        adjustment = state.protection.price_adjustment
        if adjustment is not None:
            adjustment += finite_number(roll.reference_price, "roll reference price")
        self._update_signal_state(
            replace(
                state,
                position=replace(
                    state.position, contract=roll.new_contract, updated_at=utc_now()
                ),
                protection=replace(state.protection, price_adjustment=adjustment),
            )
        )

    def update_signal_target(self, target: SignalTarget) -> SignalTarget | None:
        """Return the current decision, or None for a replay after withdrawal."""
        if target.contract is not None:
            self.validate_target_contract(target.contract)
        current = self.positions._for_signal(target.signal_key)
        if current is not None:
            if self.targets.stale_signal_target(
                target.signal_key, target.target_created_at
            ):
                return current.target
            if current.target == target:
                return target
            state = replace(
                current,
                target=target,
                withdrawn_target_created_at=None,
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
        """Align filled and desired exposure, preserving the direction block."""
        state = self.positions._for_signal(signal_key)
        if state is None:
            raise KeyError(signal_key)
        contract = state.contract
        if filled_quantity and contract:
            contract = self._target_address(contract)
        return self._update_signal_state(
            state.corrected(filled_quantity, corrected_at, contract)
        ).position

    @_operation
    def _update_signal_state(self, state: SignalExecutionState) -> SignalExecutionState:
        current = self.positions._for_signal(state.signal_key)
        if current and current.fill_recovery_cutoff and not state.fill_recovery_cutoff:
            state = replace(state, fill_recovery_cutoff=current.fill_recovery_cutoff)
        return self.positions._put_signal(state)

    @_operation
    def update_target(self, state: ContractTarget) -> ContractTarget | None:
        """Return the current decision, or None for a replay after withdrawal."""
        return self.targets._put(self._owner(state.contract, target=True), state)

    @_operation
    def update_roll(self, state: RollState) -> RollState:
        """Persist physical roll progress without changing the decision."""
        if state.stage is FutureRollStage.COMPLETE:
            state = state._released()
        self.rolls._put(state)
        return state

    @_operation
    def checkpoint_roll_brackets(
        self, state: RollState, confirmed: Callable[[], None]
    ) -> None:
        """Confirm the frozen group before changing its brackets."""
        if state.stage not in {
            FutureRollStage.CANCELLING_BRACKETS,
            FutureRollStage.RESTORING,
            FutureRollStage.CONFIRMING,
        }:
            raise ValueError("Invalid signal bracket checkpoint")
        self.update_roll(state)
        self._writer.after_confirmation(confirmed)

    @_operation
    def checkpoint_roll_submission(
        self, state: RollState, confirmed: Callable[[], None]
    ) -> None:
        """Resume the originating executor after this roll write commits."""
        if state.stage is not FutureRollStage.SUBMITTING_ROLL:
            raise ValueError("Expected a roll submission checkpoint")
        self.update_roll(state)
        self._writer.after_confirmation(confirmed)

    def defer_signal(self, order_id: int) -> None:
        """Keep a pending decision visible through order eviction until callback."""
        info = self.orders.by_id(order_id)
        if info and info.signal_key:
            self._deferred_signals[order_id] = info.signal_key

    def release_signal(self, order_id: int | None = None) -> None:
        """Release one callback reservation or all on workload suspension."""
        if order_id is None:
            self._deferred_signals.clear()
        else:
            self._deferred_signals.pop(order_id, None)

    def signal_deferred(self, signal_key: str) -> bool:
        """Check whether an adjustment callback still owns signal convergence."""
        return signal_key in self._deferred_signals.values()

    def signal_quantity(self, signal_key: str) -> float:
        """Return the accepted quantity during pending work, else effective exposure."""
        target = self.targets.for_signal(signal_key)
        if target and (
            self.signal_deferred(signal_key)
            or self.orders.outstanding_adjustments(signal_key=signal_key)
            or self.rolls.for_signal(signal_key) is not None
        ):
            return target.target_quantity
        return self.effective_quantity(signal_key)

    def signal_direction(self, signal_key: str) -> int:
        """Use the pending reversal direction so STATE zero cancels its opening."""
        return sign(self.signal_quantity(signal_key))

    def effective_quantity(self, signal_key: str) -> float:
        """Return fill-accounted quantity plus relevant working position orders."""

        state = self.positions._for_signal(signal_key)
        quantity = state.filled_quantity if state is not None else 0.0
        working = (
            info.signed_working_quantity
            for info in self.orders.active(signal_key=signal_key)
            if info.role in {"OPEN", "CLOSE", "TARGET_ADJUSTMENT"}
        )
        return sum_quantities((quantity, *working))

    def _target_address(self, member: ibi.Contract) -> ibi.Contract:
        """Map an actual signal holding to the configured target address."""
        if not self.auto_roll_futures:
            return member
        if self.contract_registry is None:
            raise ValueError("Missing ContractRegistry")
        return self.contract_registry.contract_spec_for(member)

    def create_signal_position(
        self,
        signal_key: str,
        execution_model_name: str,
        contract: ibi.Contract,
        *,
        target_quantity: float,
        target_created_at: datetime | None,
        respect_blocked_direction: bool = False,
        metadata: Mapping[str, Any] = MappingProxyType({}),
        protection_inputs: Mapping[str, Any] = MappingProxyType({}),
    ) -> SignalPosition:
        """Assign a fresh ID for each OPEN attempt and keep it through fills and rolls."""

        target = SignalTarget(
            signal_key=signal_key,
            execution_model_name=execution_model_name,
            contract=self._target_address(contract),
            target_quantity=target_quantity,
            target_created_at=target_created_at,
            respect_blocked_direction=respect_blocked_direction,
            metadata=metadata,
            protection_inputs=protection_inputs,
        )
        return self._update_signal_state(
            self.positions._new_position(contract, target)
        ).position

    @_operation
    def request_bracket_resize(self, info: OrderInfo, order: ibi.Order) -> None:
        """Record the new total before a correction can receive broker executions."""
        quantity = submitted_quantity(order)
        if (
            self.orders.by_id(order.orderId) is not info
            or not info.is_bracket
            or not info.active
            or quantity * info.signed_total_quantity <= 0
            or abs(quantity) <= info.working_size
        ):
            raise ValueError("Invalid bracket resize")
        info.signed_total_quantity = quantity
        self.orders._put(info)

    @_operation
    def request_cancellation(self, trade: ibi.Trade) -> None:
        """Record a local request before IB can synchronously confirm it."""
        info = self.orders.match_trade(trade)
        if (
            info is not None
            and info.role in {"OPEN", "CLOSE", "TARGET_ADJUSTMENT"}
            and info.cancellation is None
            and not trade.isDone()
        ):
            info.cancellation = "requested"
            self.orders._put(info)

    @_operation
    def _settle_cancellation(self, info: OrderInfo) -> None:
        # A completed Trade can omit executions held separately in the IB cache.
        if (
            info.role not in {"OPEN", "CLOSE", "TARGET_ADJUSTMENT"}
            or info._awaiting_session
            or info.cancellation == "settled"
            or not (info.cancelled or info.rejected)
            or info.execution_gap()
            or info.pending_commissions
        ):
            return
        # A partial OPEN still reserves the signal until its remaining
        # position and protection basis have been reconciled.
        if info.cancelled:
            self._withdraw_target(info)
            if info.cancellation not in {"requested", "oca"}:
                if info.signal_key:
                    position = self.positions.for_signal(info.signal_key)
                    held = position.filled_quantity if position else 0
                elif self.auto_roll_futures and info.contract_spec_key:
                    held = self.positions.quantity_for_contract_spec(
                        info.contract_spec_key
                    )
                else:
                    held = self.positions.filled_quantity(info.trade.contract)
                log.error(
                    "Unexpected cancellation of %s orderId=%s model=%s owner=%s "
                    "contract=%s target=%s filled=%s of %s remaining open position=%s. "
                    "Operator attention required.",
                    info.role,
                    info.orderId,
                    info.execution_model_name,
                    info.signal_key or info.contract_spec_key,
                    info.trade.contract,
                    info.params.get("target_quantity"),
                    info.executed_quantity,
                    abs(info.signed_total_quantity),
                    held,
                )
            info.cancellation = "settled"
            self.orders._put(info)
        if (
            info.role == "OPEN"
            and info.signal_key
            and info.position_id
            and not info.fills
        ):
            self.release_unfilled_entry(info.signal_key, info.position_id)

    def release_unfilled_entry(self, signal_key: str, position_id: str) -> None:
        """Release a suppressed or cancelled attempt without changing its target."""
        state = self.positions._for_signal(signal_key)
        if state and state.position_id == position_id and not state.filled_quantity:
            self._update_signal_state(
                replace(
                    state,
                    position=replace(
                        state.position,
                        contract=None,
                        position_id=None,
                        updated_at=utc_now(),
                    ),
                    protection=ProtectionState(signal_key=signal_key, position_id=None),
                )
            )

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

    def manual_contract_owner(self, contract: ibi.Contract) -> tuple[ibi.Contract, str]:
        """Return the target address and model for a held contract execution member.

        A withdrawn decision still identifies the model for a user-managed expiry.
        Automatic execution retains the model on the declaration itself.
        """
        state = self._owner(contract)
        if contract.conId not in state.positions:
            raise ValueError("Missing manual close holding")
        if self.auto_roll_futures and state.execution_model_name:
            return state.contract_spec, state.execution_model_name
        if not self.auto_roll_futures:
            decision = state.targets.get(contract.conId) or state.withdrawn.get(
                contract.conId
            )
            if decision:
                return contract, decision.execution_model_name
        raise ValueError("Missing manual close contract owner")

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
        remaining = info.remaining_quantity
        if (
            info.signed_total_quantity != -quantity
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
            _, model = self.manual_contract_owner(trade.contract)
            if model != info.execution_model_name:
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
            remaining = sum_quantities((remaining, -shares))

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
            key = info.contract_spec_key
            if key is None:
                raise ValueError("Missing manual close contract owner")
            self.targets._manual_close(key, record.contract, info.execution_model_name)
        self.safety._put(replace(close, flat=True))

    @_operation
    def apply_fill(self, trade: ibi.Trade, fill: ibi.Fill) -> bool:
        """Conditionally apply one unseen Fill and persist evidence first.

        Returns:
            ``True`` when the fill was new, otherwise
            ``False`` for a replayed execution.
        """

        info = self.orders.match_trade(trade)
        valid = info.valid_fill(trade, fill) if info else valid_trade_fill(trade, fill)
        if not valid:
            return False
        if info is None:
            raise KeyError(
                f"No order record for orderId={trade.order.orderId} "
                f"permId={trade.order.permId}"
            )
        # Account any terminal evidence on the outgoing Trade together with the
        # incoming callback. The same execution can be present in both.
        outgoing = (
            info.trade.fills
            if info.role != "UNKNOWN"
            and info.trade is not trade
            and (info.trade.isDone() or trade.isDone())
            else ()
        )
        records = info._merged_fills(trade, outgoing)
        key = info._fill_key(fill)
        new = key not in records or (
            bool(outgoing) and all(item.deduplication_key != key for item in info.fills)
        )
        records[key] = info._normalized_fill(trade, fill, records.get(key))
        self._recover_records(info, records, trade=trade)
        return new

    @staticmethod
    def _bag_delta(
        info: OrderInfo, merged: Sequence[FillRecord]
    ) -> tuple[float, float]:
        """Validate late legs even after a signal roll has released its state."""
        if info.role != "ROLL" or not isinstance(info.trade.contract, ibi.Bag):
            return 0.0, 0.0
        old, new = roll_movements(info, merged)
        if not info.contract_spec_key:
            return 0.0, 0.0
        previous_old, previous_new = roll_movements(info)
        return old - previous_old, new - previous_new

    def _record_oca_close(self, winner: OrderInfo) -> None:
        # The winning bracket may retire before the CLOSE cancellation arrives.
        group = winner.trade.order.ocaGroup
        if not group or not winner.position_id:
            return
        for close in self.orders.query(signal_key=winner.signal_key, role="CLOSE"):
            if (
                close.cancellation is None
                and close.params.get("target_quantity") == 0
                and close.position_id == winner.position_id
                and close.trade.order.ocaGroup == group
            ):
                close.cancellation = "oca"
                self.orders._put(close)

    def _apply_executions(
        self,
        info: OrderInfo,
        records: Sequence[FillRecord],
        bag_delta: tuple[float, float],
    ) -> None:
        """Account new order-local evidence in the same absolute write."""
        if not records:
            return
        if isinstance(info.trade.contract, ibi.Bag):
            if info.contract_spec_key and any(bag_delta):
                self.targets._move(
                    info.contract_spec_key,
                    {
                        info.params["old_contract"]: bag_delta[0],
                        info.params["new_contract"]: bag_delta[1],
                    },
                )
            return
        if info.signal_key:
            roll_bracket = False
            if info.is_bracket:
                roll = self.rolls.for_signal(info.signal_key)
                group = roll.brackets.get(info.signal_key) if roll else None
                roll_bracket = group is not None and info.orderId in group.order_ids()
            for record in sorted(records, key=lambda item: item.time):
                before = self.positions.for_signal(info.signal_key)
                state = self.positions._after_fill(
                    info, record, roll_bracket=roll_bracket
                )
                self.positions._put_signal(state)
                if (
                    info.is_bracket
                    and before is not None
                    and before.position_id == info.position_id
                    and before.filled_quantity
                    and not state.filled_quantity
                ):
                    self._record_oca_close(info)
        elif info.contract_spec_key:
            delta = sum_quantities(
                fill_direction(record) * record.execution.shares for record in records
            )
            self.targets._move(info.contract_spec_key, {info.trade.contract: delta})
        elif info.role not in {"UNKNOWN", "LIQUIDATION"}:
            raise ValueError("Missing contract execution owner")
        self._after_manual_fill(info, records[-1])

    @_operation
    def recover_terminal_executions(
        self,
        info: OrderInfo,
        broker_fills: Sequence[ibi.Fill] = (),
        *,
        trade: ibi.Trade | None = None,
        check_account: Callable[[str], None] | None = None,
        failure: OrderFailure | None = None,
    ) -> bool:
        """Validate all available executions before changing the binding or holding.

        Args:
            info: Resident order to reconcile, including working orders.
            broker_fills: Session cache and requested execution history.
            trade: Matched broker handle to bind in the same operation.
            check_account: Verify each attributed execution against the session.
            failure: Any newly identified failure on the matched Trade.

        Returns:
            Whether normalized execution or commission evidence changed.
        """
        candidates = (*info._rebind_candidates, *info.trade.fills, *broker_fills)
        if trade is not None and trade is not info.trade:
            candidates += tuple(trade.fills)
        if not candidates or info.role == "UNKNOWN":
            if trade is not None:
                self.rebind_known_trade(info, trade, during_sync=True, failure=failure)
            return False
        records = info._merged_fills(trade or info.trade, candidates, check_account)
        recovered = self._recover_records(info, records, trade=trade, failure=failure)
        info._rebind_candidates = ()
        info._rebind_source = None
        return recovered

    @_operation
    def recover_flex_executions(
        self, info: OrderInfo, rows: Sequence[FlexExecution], *, working: bool
    ) -> bool:
        """Account an exact report group after the broker history refresh.

        Args:
            info: Resident order with missing status or quantity.
            rows: Executions with the same unique accepted reference.
            working: Whether the latest broker open list includes this order.
        """
        if self.orders.by_id(info.orderId) is not info or not self.account or not rows:
            raise ValueError("Missing Flex order or account")
        records = validated_records(info, rows, self.account)
        full = sum(
            Decimal(str(r.execution.shares)) for r in records.values()
        ) == Decimal(str(abs(info.signed_total_quantity)))
        if full and working:
            raise ValueError("Full execution conflicts with working order")
        return self._recover_records(
            info, records, flex=True, resolve=full and bool(info.discrepancy)
        )

    def _verify_flex_ownership(
        self, info: OrderInfo, additions: Sequence[FillRecord]
    ) -> None:
        if info.signal_key:
            state = self.positions._for_signal(info.signal_key)
            if (
                state is None
                or state.position_id != info.position_id
                or state.execution_model_name != info.execution_model_name
                or (
                    state.fill_recovery_cutoff
                    and state.fill_recovery_cutoff >= info.submitted_at
                )
            ):
                raise ValueError("Review Flex ownership or previous correction")
            if info.is_bracket or info.role == "CLOSE":
                delta = sum_quantities(
                    fill_direction(r) * r.execution.shares for r in additions
                )
                if delta * state.filled_quantity >= 0 or abs(delta) > abs(
                    state.filled_quantity
                ):
                    raise ValueError("Flex exit exceeds holding")

    def _recover_records(
        self,
        info: OrderInfo,
        records: dict[str, FillRecord],
        *,
        trade: ibi.Trade | None = None,
        failure: OrderFailure | None = None,
        flex: bool = False,
        resolve: bool = False,
    ) -> bool:
        """Validate one merged batch before rebinding or changing any owner."""
        merged = tuple(records.values())
        if not resolve and merged == info.fills:
            if trade is not None:
                self.rebind_known_trade(info, trade, during_sync=True, failure=failure)
            return False
        # Both merges start with the resident records. Replacing a fee keeps
        # its key in place, so only the suffix can move the holding.
        additions = merged[len(info.fills) :]
        if additions:
            if flex:
                self._verify_flex_ownership(info, additions)
            self._verify_new_executions(info, additions)
            if not flex:  # Flex already validated the group using decimal arithmetic.
                info._execution_totals(merged)
            self._check_manual_fills(info, trade or info.trade, additions)
        bag_delta = self._bag_delta(info, merged) if additions else (0.0, 0.0)
        if trade is not None:
            self._bind(info, trade, failure)
        if flex:
            info._awaiting_positions = True
        if resolve:
            info.execution_resolution = dict(
                observation=info.discrepancy,
                resolved_at=utc_now(),
                reason="Full execution evidence",
            )
            info.discrepancy = None
            info.retain_required_quantity(abs(info.signed_total_quantity))
        for record in additions:
            info.pending_commissions.pop(record.deduplication_key, None)
        info.fills = merged
        info._rebind_candidates = tuple(
            fill
            for fill in info._rebind_candidates
            if (saved := records.get(info._fill_key(fill))) is None
            or not saved._same_execution(fill)
        )
        if not info._rebind_candidates:
            info._rebind_source = None
        self._record_order(info)
        self._apply_executions(info, additions, bag_delta)
        self._settle_cancellation(info)
        return True

    def _verify_new_executions(
        self, info: OrderInfo, additions: Sequence[FillRecord]
    ) -> None:
        """Validate ownership and report possible clock or recovery discrepancies."""
        boundaries = [("reset", self._reset_at)]
        signals = [(info.signal_key, info.position_id)] if info.signal_key else []
        if "roll_signals" in info.params:
            signals = [
                (m["signal_key"], m["position_id"])
                for m in shared_signals(
                    info.trade.contract, info, info.signed_total_quantity
                )
            ]
        for key, position_id in signals:
            state = self.positions._for_signal(key)
            if state is None:
                if "roll_signals" in info.params:
                    raise ValueError("Missing shared roll position")
                continue
            if (
                info.discrepancy
                and state.fill_recovery_cutoff is not None
                and state.fill_recovery_cutoff >= info.submitted_at
            ):
                raise ValueError(
                    f"Reconcile the correction before recovering order {info.orderId}"
                )
            if (
                state.filled_quantity
                and not isinstance(info.trade.contract, ibi.Bag)
                and state.contract != info.trade.contract
            ):
                raise ValueError("Execution conflicts with held signal Contract")
            boundaries.append(("correction", state.fill_recovery_cutoff))
            if position_id != state.position_id:
                boundaries.append(("position change", state.updated_at))
        if info.contract_spec_key:
            owner = self.positions._contracts.get(info.contract_spec_key)
            if owner is None:
                raise ValueError("Missing contract execution owner")
            boundaries.append(("correction", owner.fill_recovery_cutoff))

        for evidence in additions:
            executed_at = evidence.execution.time or evidence.time
            for name, boundary in boundaries:
                if boundary is not None and executed_at <= boundary:
                    log.info(
                        "Order %s execution %s at %s (evidence time %s) at or before %s at %s",
                        info.orderId,
                        evidence.deduplication_key,
                        executed_at,
                        evidence.time,
                        name,
                        boundary,
                    )
                    break
            if isinstance(info.trade.contract, ibi.Bag):
                finite_number(evidence.execution.price, "Execution price")
                if finite_number(evidence.execution.shares, "Execution shares") <= 0:
                    raise ValueError("Execution shares must be positive")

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
        if info is None or not info.valid_fill(trade, fill):
            return False
        if not isinstance(report, ibi.CommissionReport):
            raise TypeError("report must be an ib_insync.CommissionReport")
        if not valid_commission(report, fill.execution.execId):
            log.error(
                "Invalid commission report: orderId=%s permId=%s execId=%s report=%s",
                info.orderId,
                info.permId,
                fill.execution.execId,
                report,
            )
            return False
        key = report.execId
        records = info._fill_records()
        previous = records.get(key)
        record = info._normalized_fill(trade, fill, previous)
        saved = previous or info.pending_commissions.get(key)
        identified = info._accept_identity(trade)
        if saved is not None and saved.commission_report == report and not identified:
            return False
        updated = (
            record
            if record.commission_report == report
            else replace(record, commission_report=replace(report))
        )
        if previous is None:
            info.pending_commissions[key] = updated
        else:
            records[key] = updated
            info.fills = tuple(records.values())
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
            *(owner for _, owner in self.positions.contract_holdings()),
            *(info.execution_model_name for info in self.orders.query()),
        }
