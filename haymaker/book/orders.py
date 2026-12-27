"""Order attribution, broker execution evidence and order serialization."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

import ib_insync as ibi

from ..contract_registry import ContractRegistry
from ..saver import AbstractBaseSaver
from .metadata import decode_metadata, encode_metadata
from .persistence import PersistenceWriter, utc_now
from ..misc import (
    action_to_signal,
    decode_tree,
    tree,
    valid_trade_fill,
)
from ..validators import (
    aware_datetime,
    finite_number,
    ib_contract,
    non_empty_string,
    readonly_mapping,
    qualified_contract,
)

EMERGENCY_CLOSE = "MISSING_BRACKET_EMERGENCY_CLOSE"


def _fill_totals(
    contract: ibi.Contract, fills: Sequence[FillRecord]
) -> tuple[float, float | None]:
    """Use aggregate BAG executions, or balanced legs if the aggregate is absent."""
    if not isinstance(contract, ibi.Bag):
        shares, cost = _execution_cost(fills)
        return float(shares), float(cost / shares) if shares else None
    aggregate = [fill for fill in fills if fill.contract.secType == "BAG"]
    if aggregate:
        shares, cost = _execution_cost(aggregate)
        return float(shares), float(cost / shares) if shares else None
    legs = contract.comboLegs
    if (
        not legs
        or any(
            not math.isfinite(leg.ratio)
            or leg.ratio <= 0
            or int(leg.ratio) != leg.ratio
            for leg in legs
        )
        or len({leg.conId for leg in legs}) != len(legs)
    ):
        return 0.0, None
    quantities: list[Decimal] = []
    cost = Decimal(0)
    for leg in legs:
        shares, leg_cost = _execution_cost(
            [fill for fill in fills if fill.contract.conId == leg.conId]
        )
        quantities.append(shares / Decimal(str(leg.ratio)))
        cost += leg_cost if leg.action == "BUY" else -leg_cost
    quantity = quantities[0]
    if not quantity or any(amount != quantity for amount in quantities):
        return 0.0, None
    return float(quantity), float(cost / quantity)


def _execution_cost(fills: Sequence[FillRecord]) -> tuple[Decimal, Decimal]:
    shares = cost = Decimal(0)
    for fill in fills:
        amount = Decimal(str(finite_number(fill.execution.shares, "Execution shares")))
        price = Decimal(str(finite_number(fill.execution.price, "Execution price")))
        if amount <= 0:
            raise ValueError("Execution shares must be positive")
        shares += amount
        cost += amount * price
    return shares, cost


@dataclass(frozen=True)
class OrderFailure:
    """Controller's decision to persist with the order and any recovered fills."""

    rejection_code: int | None
    review_reason: str | None
    unsafe: bool


class OrderIdentityError(ValueError):
    """Broker order identity conflicts with evidence already accepted by Book."""


def _trade_perm_id(trade: ibi.Trade) -> int:
    """IB can report the permanent ID in orderStatus before openOrder."""
    perm_id = trade.order.permId
    status_perm_id = trade.orderStatus.permId
    if perm_id and status_perm_id and perm_id != status_perm_id:
        raise OrderIdentityError("Order and order status disagree on permId")
    return perm_id or status_perm_id


def _trade_order_id(trade: ibi.Trade) -> int:
    order_id, status_id = trade.order.orderId, trade.orderStatus.orderId
    if order_id and status_id and order_id != status_id:
        raise OrderIdentityError("Order and order status disagree on orderId")
    return order_id or status_id


def fill_direction(record: FillRecord) -> Literal[-1, 1]:
    """Resolve the broker side of a normalized execution, rejecting ambiguity."""
    if record.execution.side == "BOT":
        return 1
    if record.execution.side == "SLD":
        return -1
    raise ValueError(f"Ambiguous fill side: {record.execution.side}")


def _execution_key(
    order_id: int, execution: ibi.Execution, contract: ibi.Contract
) -> str:
    """Return a stable broker execution identity."""

    if execution.execId:
        return execution.execId
    timestamp = execution.time.isoformat() if execution.time else ""
    return (
        f"{order_id}:{contract.conId}:{timestamp}:"
        f"{execution.side}:{execution.shares}:{execution.price}"
    )


@dataclass(frozen=True, kw_only=True)
class FlexEvidence:
    """Original report fields for an execution, including the signed fee."""

    report_order_id: str
    brokerage_order_id: str
    raw_time: str
    raw_order_time: str
    report_timezone: str
    commission: str | None
    commission_currency: str | None
    currency: str | None
    code: str

    @property
    def expense(self) -> Decimal | None:
        """Express a reported debit as a positive Book expense."""
        return -Decimal(self.commission) if self.commission is not None else None

    def check_fee(self, report: ibi.CommissionReport) -> None:
        if self.expense is not None and (
            self.expense != Decimal(str(report.commission))
            or self.commission_currency != report.currency
        ):
            raise OrderIdentityError("Conflicting API and Flex fees")


def valid_commission(report: ibi.CommissionReport, exec_id: str) -> bool:
    """Require an identified, finite commission report, including an explicit zero."""
    if not exec_id or report.execId != exec_id:
        return False
    try:
        finite_number(report.commission, "commission")
        finite_number(report.realizedPNL, "realizedPNL")
    except (TypeError, ValueError):
        return False
    return True


@dataclass(frozen=True)
class CommissionStatus:
    """Describe missing evidence and the API reports available for one blotter row."""

    wait: Literal["execution", "commission"] | None = None
    reports: tuple[ibi.CommissionReport, ...] = ()
    missing_reports: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class FillRecord:
    """Persist complete broker execution evidence for one fill."""

    execution: ibi.Execution
    time: datetime
    contract: ibi.Contract
    commission_report: ibi.CommissionReport | None = None
    deduplication_key: str
    source: Literal["api", "flex"] = "api"
    flex: FlexEvidence | None = None

    @property
    def has_fee(self) -> bool:
        """Check for a reported expense, including an explicit zero."""
        return self.commission_report is not None or (
            self.flex is not None and self.flex.commission is not None
        )

    def __post_init__(self) -> None:
        if self.source not in ("api", "flex") or (
            self.source == "flex" and self.flex is None
        ):
            raise ValueError("Invalid execution source")
        if self.flex and self.commission_report:
            self.flex.check_fee(self.commission_report)
        if not isinstance(self.execution, ibi.Execution):
            raise TypeError("execution must be an ib_insync.Execution")
        ib_contract(self.contract)
        aware_datetime(self.time, "time")
        if self.commission_report is not None and not isinstance(
            self.commission_report, ibi.CommissionReport
        ):
            raise TypeError(
                "commission_report must be None or an ib_insync.CommissionReport"
            )
        if self.commission_report is not None and not valid_commission(
            self.commission_report, self.execution.execId
        ):
            raise ValueError("Invalid commission on normalized execution")
        object.__setattr__(
            self,
            "deduplication_key",
            non_empty_string(self.deduplication_key, "deduplication_key"),
        )

    @classmethod
    def from_fill(
        cls, trade: ibi.Trade, fill: ibi.Fill, *, deduplication_key: str | None = None
    ) -> FillRecord:
        """Create a normalized record from one IB fill callback."""

        return cls(
            execution=replace(fill.execution),
            time=aware_datetime(fill.time, "fill.time"),
            contract=copy(fill.contract),
            commission_report=(
                replace(fill.commissionReport)
                if valid_commission(fill.commissionReport, fill.execution.execId)
                else None
            ),
            deduplication_key=deduplication_key
            or _execution_key(_trade_order_id(trade), fill.execution, fill.contract),
        )

    def to_fill(self) -> ibi.Fill:
        """Return IB-shaped execution evidence, without requiring a commission."""
        return ibi.Fill(
            self.contract,
            replace(self.execution),
            (
                replace(self.commission_report)
                if self.commission_report is not None
                else ibi.CommissionReport()
            ),
            self.time,
        )

    def _same_execution(self, fill: ibi.Fill | FillRecord) -> bool:
        return (
            self.execution.shares == fill.execution.shares
            and self.execution.price == fill.execution.price
            and self.execution.side == fill.execution.side
            and self.contract == fill.contract
        )

    def encode(self) -> dict[str, Any]:
        """Return a persistence-ready normalized fill document."""

        return {
            "source": self.source,
            "flex": asdict(self.flex) if self.flex else None,
            "execution": tree(self.execution),
            "execution_time": self.execution.time,
            "time": self.time,
            "contract": tree(self.contract),
            "commission_report": (
                tree(self.commission_report)
                if self.commission_report is not None
                else None
            ),
            "deduplication_key": self.deduplication_key,
        }

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> FillRecord:
        """Restore a FillRecord from its persisted representation."""

        return cls(
            source=data["source"],
            flex=FlexEvidence(**data["flex"]) if data["flex"] else None,
            execution=decode_tree(data["execution"]),
            time=decode_tree(data["time"]),
            contract=decode_tree(data["contract"]),
            commission_report=decode_tree(data.get("commission_report")),
            deduplication_key=str(data["deduplication_key"]),
        )


@dataclass(kw_only=True)
class OrderAttribution:
    role: str
    execution_model_name: str
    contract_spec_key: str | None = None
    signal_key: str | None = None
    position_id: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.role = non_empty_string(self.role, "role")
        self.execution_model_name = non_empty_string(
            self.execution_model_name, "execution_model_name"
        )
        if self.signal_key is not None:
            self.signal_key = non_empty_string(self.signal_key, "signal_key")
        if self.position_id is not None:
            self.position_id = non_empty_string(self.position_id, "position_id")
        if not isinstance(self.params, Mapping):
            raise TypeError("params must be a mapping")
        params = dict(self.params)
        if "roll_signals" in params:
            params["roll_signals"] = deepcopy(params["roll_signals"])
        self.params = readonly_mapping(params, "params")


def _completed_quantity(order: ibi.Order, total: float) -> float:
    completed = finite_number(order.filledQuantity, "filledQuantity")
    if completed == ibi.util.UNSET_DOUBLE:
        return 0.0
    if not 0 <= completed <= total:
        raise ValueError("Invalid filled quantity for submitted order size")
    return completed


def cancellation_error(trade: ibi.Trade) -> int:
    """Return the error attached to this cancellation by ib_insync.

    Wrapper.error logs the reason before it emits orderStatusEvent. Only
    the current transition matters. An earlier error can precede a real
    submission, fill or cancellation on the same Trade.
    """
    if trade.orderStatus.status == ibi.OrderStatus.Cancelled:
        for entry in reversed(trade.log):
            if entry.status != ibi.OrderStatus.Cancelled:
                break
            # A Fill log entry uses the previous status without changing it.
            if entry.errorCode or not entry.message:
                return entry.errorCode
    return 0


def cancellation_confirmed(trade: ibi.Trade) -> bool:
    """Require a cancellation status independent of a wrapper error."""
    return trade.orderStatus.status in {
        ibi.OrderStatus.Cancelled,
        ibi.OrderStatus.ApiCancelled,
    } and not cancellation_error(trade)


def submitted_quantity(order: ibi.Order, *, unknown: bool = False) -> float:
    """Read the signed instruction when the source supplies a valid side and size."""
    if not isinstance(order, ibi.Order):
        raise TypeError("order must be an ib_insync.Order")
    size = finite_number(order.totalQuantity, "totalQuantity")
    if order.action in {"BUY", "SELL"} and 0 < size < ibi.util.UNSET_DOUBLE:
        _completed_quantity(order, size)
        return size * action_to_signal(order.action)
    if unknown:
        return 0.0
    raise ValueError("Order requires a BUY or SELL action and a positive quantity")


@dataclass(kw_only=True)
class OrderInfo(OrderAttribution):
    """Attribute one live or historical IB Trade to framework execution.

    Args:
        trade: Complete IB Trade object.
        role: Standard or custom order role.
        submitted_at: Time the controller accepted the submission.
        execution_model_name: Stable configured model identity.
        contract_spec_key: Registered declaration for contract execution.
        legacy_accounted_exec_ids: Converted executions included in the opening balance.
        signal_key: Optional signal execution input identity.
        position_id: Optional independently managed position identity.
        params: Diagnostic inputs captured at submission.
        signed_total_quantity: Signed local instruction, independent of the Trade.
        partial_entry_finalized: A cancelled partial OPEN has been reconciled.
        cancellation: Local request, accounted OCA winner or settled decision.
        fills: Normalized execution evidence already observed.
        pending_commissions: Fee callbacks waiting for independent execution evidence.
        required_quantity: Largest verified quantity due in normalized executions.
        discrepancy: Latest unresolved broker absence and its position context.
        report_ready_at: First complete report instant with the local UTC offset.
        generated_reference: Whether Controller assigned the reference on submission.
        trade_log: Observed IB log entries, retained across Trade replacement.
    """

    trade: ibi.Trade
    submitted_at: datetime
    legacy_accounted_exec_ids: frozenset[str] = frozenset()
    signed_total_quantity: float = 0.0
    fills: Sequence[FillRecord] = field(default_factory=tuple)
    pending_commissions: dict[str, FillRecord] = field(default_factory=dict)
    review_reason: str | None = None
    rejection_code: int | None = None
    required_quantity: float = 0.0
    discrepancy: dict[str, Any] | None = None
    execution_resolution: dict[str, Any] | None = None
    _awaiting_positions: bool = field(default=False, init=False, repr=False)
    report_ready_at: datetime | None = None
    partial_entry_finalized: bool = False
    cancellation: Literal["requested", "oca", "settled"] | None = None
    generated_reference: bool = False
    terminated: bool = field(default=False, init=False)
    _awaiting_session: bool = field(default=False, init=False, repr=False)
    _bindings: dict[object, list[tuple[Any, Any]]] = field(
        default_factory=dict, init=False, repr=False
    )
    report_offered: bool = field(default=False, init=False, repr=False)
    trade_log: tuple[ibi.TradeLogEntry, ...] = ()
    # IB can mutate the bound Trade before delivering a callback.
    orderId: int = field(init=False)
    clientId: int = field(init=False)
    permId: int = field(init=False)
    orderRef: str = field(init=False)
    _captured_log_length: int = field(default=0, init=False, repr=False)
    _rebind_candidates: tuple[ibi.Fill, ...] = field(default=(), init=False, repr=False)
    _rebind_source: ibi.Trade | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.trade, ibi.Trade):
            raise TypeError("trade must be an ib_insync.Trade")
        order = self.trade.order
        self.orderId = _trade_order_id(self.trade)
        self.clientId = order.clientId
        self.permId = _trade_perm_id(self.trade)
        self.orderRef = order.orderRef
        quantity = finite_number(self.signed_total_quantity, "signed_total_quantity")
        if abs(quantity) == ibi.util.UNSET_DOUBLE:
            raise ValueError("Invalid signed_total_quantity")
        self.signed_total_quantity = quantity or submitted_quantity(
            order, unknown=self.role == "UNKNOWN"
        )
        self.required_quantity = finite_number(
            self.required_quantity, "required_quantity"
        )
        if self.signed_total_quantity:
            self.retain_required_quantity(
                self.observed_quantity(
                    self.trade, submitted_size=abs(self.signed_total_quantity)
                )
            )
        aware_datetime(self.submitted_at, "submitted_at")
        if self.report_ready_at is not None:
            aware_datetime(self.report_ready_at, "report_ready_at")
        self.fills = tuple(self.fills)
        keys = set()
        for record in self.fills:
            key = record.deduplication_key
            if key in keys:
                raise ValueError(
                    f"Duplicate fill identity {key!r} on orderId={self.orderId}"
                )
            if record.execution.execId and record.execution.execId != key:
                raise ValueError("Fill identity disagrees with execution ID")
            keys.add(key)
        if not self.legacy_accounted_exec_ids.issubset(keys):
            raise ValueError(f"Unproven accounted quantity on orderId={self.orderId}")

    @staticmethod
    def observed_quantity(trade: ibi.Trade, *, submitted_size: float = 0.0) -> float:
        """Return the minimum execution quantity proved by IB order evidence."""
        total = (
            finite_number(trade.order.totalQuantity, "totalQuantity") or submitted_size
        )
        filled = finite_number(trade.orderStatus.filled, "filled")
        completed = _completed_quantity(trade.order, total)
        if not 0 <= filled <= total or total == ibi.util.UNSET_DOUBLE:
            raise ValueError("Invalid filled quantity for submitted order size")
        if trade.orderStatus.status == ibi.OrderStatus.Filled:
            if not total:
                raise ValueError("Filled order is missing its submitted quantity")
            return total
        return max(filled, completed)

    def recorded_quantity(self) -> float:
        """Read the execution quantity indicated by the retained Trade."""
        if not self.signed_total_quantity:
            return 0.0
        return self.observed_quantity(
            self.trade, submitted_size=abs(self.signed_total_quantity)
        )

    def observe_trade(self, trade: ibi.Trade) -> float:
        """Check broker size evidence before rebinding an attributed order."""
        quantity = self.signed_total_quantity
        if self.role == "UNKNOWN":
            return self.observed_quantity(trade) if quantity else 0.0
        total = abs(quantity)
        if self.quantity_conflict(trade) and not self.is_bracket:
            kind = "roll " if self.role == "ROLL" else ""
            raise OrderIdentityError(f"Changed {kind}order size or side")
        return self.observed_quantity(trade, submitted_size=total)

    def retain_required_quantity(self, *observations: float) -> bool:
        """Retain the strongest verified expectation for execution recovery."""
        required = max((self.required_quantity, *observations))
        if self.role != "UNKNOWN" and not 0 <= required <= abs(
            self.signed_total_quantity
        ):
            raise OrderIdentityError(
                f"Order {self.orderId} size is below the verified filled quantity"
            )
        if required == self.required_quantity:
            return False
        self.required_quantity = required
        return True

    @property
    def is_bracket(self) -> bool:
        """Identify a stop-loss or take-profit order by its Haymaker role."""
        return self.role in {"STOP_LOSS", "TAKE_PROFIT"}

    def broker_size(self, trade: ibi.Trade) -> float:
        """Use the accepted size only when completed history omits it."""
        if trade.isDone() and trade.order.totalQuantity == 0:
            return abs(self.signed_total_quantity)
        return trade.order.totalQuantity

    def quantity_conflict(self, trade: ibi.Trade) -> bool:
        """Check the broker's side and size against the accepted instruction."""
        order = trade.order
        quantity = self.signed_total_quantity
        total = abs(quantity)
        action = "BUY" if quantity > 0 else "SELL"
        oca_reduction = (
            (self.is_bracket or self.role == "CLOSE")
            and order.ocaGroup
            and order.ocaGroup == self.trade.order.ocaGroup
            and order.ocaType in {2, 3}
            and 0 < order.totalQuantity < total
        )
        return (bool(order.action) and order.action != action) or (
            self.broker_size(trade) != total and not oca_reduction
        )

    def execution_gap(self) -> bool:
        """Check normalized executions against all verified quantity observations."""
        if self._rebind_candidates or (
            self.trade.isDone()
            and not isinstance(self.trade.contract, ibi.Bag)
            and self._unaccounted_fills(self.trade)
        ):
            return True
        return self._missing_quantity()

    def _missing_quantity(self, quantity: float | None = None) -> bool:
        if not self.fills:
            return self.required_quantity > 0
        if quantity is None:
            quantity = self.executed_quantity
        # Without an aggregate BAG, unbalanced legs supply no spread quantity.
        return not quantity or quantity < self.required_quantity

    @property
    def pending_partial_entry(self) -> bool:
        """Reserve a cancelled partial signal OPEN until reconciliation."""
        return bool(
            self.role == "OPEN"
            and self.signal_key
            and not self.partial_entry_finalized
            and self.terminal
            and self.trade.orderStatus.status in {"Cancelled", "ApiCancelled"}
            and 0 < self.executed_quantity < abs(self.signed_total_quantity)
        )

    @property
    def unsettled(self) -> bool:
        """Whether broker activity or execution evidence still blocks new work."""
        if self.review_reason:
            return not self.rejected_take_profit_restoration
        return bool(
            self.discrepancy
            or not self.terminal
            or self.pending_partial_entry
            or (self.pending_commissions and self.cancelled)
            or self.execution_gap()
        )

    @property
    def terminal(self) -> bool:
        """Full execution evidence can resolve an absence without an IB status."""
        return self.execution_resolution is not None or (
            self.trade.isDone()
            and (self.rejected or not cancellation_error(self.trade))
        )

    @property
    def cancelled(self) -> bool:
        """Whether the requested order was confirmed cancelled."""
        return not self.rejected and cancellation_confirmed(self.trade)

    @property
    def is_restoration(self) -> bool:
        """Identify policy replacements independently of ordinary roll orders."""
        return (
            self.is_bracket
            and self.params.get("restored_bracket") is True
            and "roll_state_key" not in self.params
        )

    @property
    def rejected_take_profit_restoration(self) -> bool:
        """Keep a confirmed zero-fill rejection for review without blocking a close or roll.

        Recheck execution evidence on every use. An unmatched commission can
        indicate a missing fill even when IB reports zero executed quantity.
        """
        return (
            self.role == "TAKE_PROFIT"
            and self.is_restoration
            and self.position_id is not None
            and self.rejected
            and self.trade.isDone()
            and self.discrepancy is None
            and not self.fills
            and self.commission_status().wait is None
        )

    @property
    def initial_stop(self) -> bool:
        """Identify the first installation independently of broker outcome."""
        return bool(
            self.role == "STOP_LOSS"
            and self.signal_key
            and self.position_id
            and not self.is_restoration
            and "roll_state_key" not in self.params
        )

    @property
    def rejected(self) -> bool:
        return self.rejection_code is not None

    def _chargeable_fills(self, quantity: float) -> Sequence[FillRecord]:
        """Explicit spread legs carry the fees once all leg quantities are present."""
        contract = self.trade.contract
        if isinstance(contract, ibi.Bag):
            legs = [record for record in self.fills if record.contract.secType != "BAG"]
            if legs:
                ids = {leg.conId for leg in contract.comboLegs}
                if any(record.contract.conId not in ids for record in legs):
                    return ()
                for leg in contract.comboLegs:
                    leg_quantity = sum(
                        Decimal(str(record.execution.shares))
                        for record in legs
                        if record.contract.conId == leg.conId
                    )
                    if leg_quantity != Decimal(str(quantity)) * leg.ratio:
                        return ()
                return legs
        return self.fills

    def commission_status(self, quantity: float | None = None) -> CommissionStatus:
        """Check execution and fee completeness without changing the order.

        Args:
            quantity: Executed magnitude if already computed for the report.

        Returns:
            The missing evidence, if any, and actual API reports when available.
            A verified Flex fee can complete accounting without an API report.
        """
        if (
            self.pending_commissions
            or self._rebind_candidates
            or self._unaccounted_fills(self.trade)
        ):
            return CommissionStatus("execution")
        if not self.fills:
            return CommissionStatus("execution" if self.required_quantity else None)
        if quantity is None:
            quantity = self.executed_quantity
        if self._missing_quantity(quantity):
            return CommissionStatus("execution")
        required = self._chargeable_fills(quantity)
        missing = tuple(r.execution.execId for r in required if not r.has_fee)
        if not required or missing:
            return CommissionStatus("commission", missing_reports=missing)
        reports = tuple(
            r.commission_report for r in required if r.commission_report is not None
        )
        return CommissionStatus(
            reports=reports if len(reports) == len(required) else ()
        )

    def _incomplete_reason(self, quantity: float | None = None) -> str | None:
        """Classify normalized evidence identically during conversion and trading."""
        if self.review_reason or self.discrepancy or self.role == "UNKNOWN":
            return "review"
        if not self.terminal:
            return "working" if self.active else "unconfirmed"
        if any(
            (record.source == "api" and not self.valid_fill(self.trade, record))
            or not math.isfinite(record.execution.shares)
            or record.execution.shares <= 0
            or not math.isfinite(record.execution.price)
            for record in self.fills
        ):
            return "execution"
        return self.commission_status(quantity).wait

    def _disconnect(self) -> None:
        for bindings in self._bindings.values():
            for event, callback in bindings:
                event.disconnect(callback)
        self._bindings.clear()

    def _capture_trade_log(self) -> None:
        """Capture the suffix appended to the currently bound Trade."""
        entries = self.trade.log[self._captured_log_length :]
        if entries:
            self.trade_log += tuple(replace(entry) for entry in entries)
            self._captured_log_length = len(self.trade.log)

    def _capture_rebound_log(self, trade: ibi.Trade) -> None:
        """Carry forward the observed history, allowing repeated entries."""
        self._capture_trade_log()
        if not trade.log:
            self._captured_log_length = 0
            return
        observed = Counter(
            (entry.time, entry.status, entry.message, entry.errorCode)
            for entry in self.trade_log
        )
        new_entries = []
        for entry in trade.log:
            key = (entry.time, entry.status, entry.message, entry.errorCode)
            if observed[key]:
                observed[key] -= 1
            else:
                new_entries.append(replace(entry))
        self.trade_log += tuple(new_entries)
        self._captured_log_length = len(trade.log)

    def _validate_identity(self, trade: ibi.Trade) -> None:
        order = trade.order
        perm_id = _trade_perm_id(trade)
        order_id = _trade_order_id(trade)
        if order_id and order_id != self.orderId:
            raise OrderIdentityError(
                f"Ambiguous broker permId={perm_id}: orderId changed "
                f"from {self.orderId} to {order_id}"
            )
        if self.permId and perm_id and self.permId != perm_id:
            raise OrderIdentityError(
                "Broker orderId and permId identify different orders"
            )
        if self.orderRef and order.orderRef and self.orderRef != order.orderRef:
            raise OrderIdentityError(f"Conflicting orderRef for orderId={self.orderId}")
        if (
            self.trade.order.account
            and order.account
            and order.account != self.trade.order.account
        ):
            raise OrderIdentityError(f"Conflicting account for orderId={self.orderId}")

    def _accept_identity(self, trade: ibi.Trade) -> bool:
        """Retain the verified identity independently of broker diagnostics."""
        order = trade.order
        perm_id = _trade_perm_id(trade)
        previous = self.permId, self.orderRef
        self.permId = self.permId or perm_id
        self.orderRef = self.orderRef or order.orderRef
        return previous != (self.permId, self.orderRef)

    @property
    def active(self) -> bool:
        """Return whether IB reports this Trade as working."""

        return self.execution_resolution is None and self.trade.isActive()

    @property
    def executed_quantity(self) -> float:
        """Return the magnitude of the accounted fills."""
        return self.execution_totals()[0]

    @property
    def remaining_quantity(self) -> float:
        """Return the magnitude still unfilled, including a cancelled remainder."""
        return float(
            Decimal(str(abs(self.signed_total_quantity)))
            - Decimal(str(self.executed_quantity))
        )

    @property
    def working_size(self) -> float:
        """Return the magnitude of the order including any observed OCA resize."""
        if self.is_bracket or self.trade.order.ocaGroup:
            return self.trade.order.totalQuantity
        return abs(self.signed_total_quantity)

    @property
    def signed_working_quantity(self) -> float:
        """Return the unfilled signed quantity still working at IB."""
        return self._signed_working_quantity()

    def _signed_working_quantity(self, executed: float | None = None) -> float:
        if not self.active:
            return 0.0
        if executed is None:
            executed = self.executed_quantity
        remaining = float(Decimal(str(self.working_size)) - Decimal(str(executed)))
        return remaining if self.signed_total_quantity > 0 else -remaining

    def valid_fill(self, trade: ibi.Trade, fill: ibi.Fill | FillRecord) -> bool:
        """Check fill identity using the resident order ID and permanent ID."""
        return valid_trade_fill(
            trade, fill, accepted_perm_id=self.permId, accepted_order_id=self.orderId
        )

    def _fill_key(self, fill: ibi.Fill) -> str:
        key = _execution_key(self.orderId, fill.execution, fill.contract)
        if not fill.execution.execId:
            for record in self.fills:
                if key == _execution_key(
                    self.orderId, record.execution, record.contract
                ):
                    return record.deduplication_key
        return key

    def _unaccounted_fills(self, trade: ibi.Trade) -> tuple[ibi.Fill, ...]:
        if not trade.fills:
            return ()
        records = self._fill_records()
        return tuple(
            fill
            for fill in trade.fills
            if self.valid_fill(trade, fill)
            and (
                (record := records.get(self._fill_key(fill))) is None
                or not record._same_execution(fill)
            )
        )

    def _normalized_fill(
        self, trade: ibi.Trade, fill: ibi.Fill, previous: FillRecord | None
    ) -> FillRecord:
        """Check execution economics before accepting a replay or an early fee."""
        key = previous.deduplication_key if previous else self._fill_key(fill)
        if (
            not isinstance(self.trade.contract, ibi.Bag)
            and fill.contract != self.trade.contract
        ):
            raise OrderIdentityError(
                f"Conflicting execution contract for order {self.orderId}"
            )
        pending = self.pending_commissions.get(key)
        accounts = {
            self.trade.order.account,
            trade.order.account,
            fill.execution.acctNumber,
        }
        for saved in (previous, pending):
            if saved is not None:
                accounts.add(saved.execution.acctNumber)
                if not saved._same_execution(fill):
                    raise OrderIdentityError(
                        f"Conflicting execution {key!r} for order {self.orderId}"
                    )
        if len(accounts - {""}) > 1:
            raise OrderIdentityError(
                f"Conflicting execution account for order {self.orderId}"
            )
        if previous is not None and previous.source == "api":
            # A replay can supply a missing fee. Keep the original execution.
            report = fill.commissionReport
            if previous.commission_report is None and valid_commission(
                report, fill.execution.execId
            ):
                return replace(previous, commission_report=replace(report))
            return previous
        record = FillRecord.from_fill(trade, fill, deduplication_key=key)
        if previous is not None:
            # API evidence has now arrived for a Flex recovery.
            return replace(
                record,
                flex=previous.flex,
                commission_report=record.commission_report
                or previous.commission_report,
            )
        if pending is not None:
            return replace(record, commission_report=pending.commission_report)
        return record

    def _fill_records(self) -> dict[str, FillRecord]:
        """Index the ordered evidence for one merge without retaining a second ledger."""
        return {r.deduplication_key: r for r in self.fills}

    def _merged_fills(
        self,
        trade: ibi.Trade,
        extra_fills: Sequence[ibi.Fill],
        check_account: Callable[[str], None] | None = None,
    ) -> dict[str, FillRecord]:
        """Update existing evidence in place in the copy, appending only new keys."""
        records = self._fill_records()
        # Trade.fills, IB.fills() and the history response can share a Fill.
        # Distinct objects with the same execId must still be compared.
        for fill in {id(f): f for f in extra_fills}.values():
            if not self.valid_fill(trade, fill):
                continue
            if check_account is not None:
                check_account(fill.execution.acctNumber)
            key = self._fill_key(fill)
            records[key] = self._normalized_fill(trade, fill, records.get(key))
        return records

    def _execution_totals(
        self, records: Sequence[FillRecord]
    ) -> tuple[float, float | None]:
        contract = self.trade.contract
        if (
            not isinstance(contract, ibi.Bag)
            and self.role != "UNKNOWN"
            and any(
                record.contract != contract
                or fill_direction(record) * self.signed_total_quantity <= 0
                for record in records
            )
        ):
            raise ValueError("Execution contract or side differs from the order")
        quantity, price = _fill_totals(contract, records)
        if quantity > abs(self.signed_total_quantity):
            raise ValueError("Execution quantity exceeds submitted order quantity")
        return quantity, price

    def execution_totals(self) -> tuple[float, float | None]:
        """Return the executed magnitude and weighted price from accepted fills.

        A BAG uses its aggregate executions or a balanced set of legs. The
        price is None without a complete basis. Broker status is independent.
        """
        return self._execution_totals(self.fills)

    def encode(self) -> dict[str, Any]:
        """Return the complete order document stored by Book."""

        self._capture_trade_log()
        params = dict(self.params)
        if self.role in {"OPEN", "CLOSE"} and isinstance(
            params.get("metadata"), Mapping
        ):
            metadata = params.pop("metadata")
            params = {**tree(params), "metadata": encode_metadata(metadata)}
        else:
            params = tree(params)
        return {
            "terminated": self.terminated,
            "partial_entry_finalized": self.partial_entry_finalized,
            "cancellation": self.cancellation,
            "generated_reference": self.generated_reference,
            "orderId": self.orderId,
            "clientId": self.clientId,
            "orderRef": self.orderRef,
            "permId": self.permId,
            "signed_total_quantity": self.signed_total_quantity,
            "trade": tree(
                self._rebind_source if self._rebind_candidates else self.trade
            ),
            "trade_log": tree(self.trade_log),
            "role": self.role,
            "review_reason": self.review_reason,
            "rejection_code": self.rejection_code,
            "required_quantity": self.required_quantity,
            "discrepancy": self.discrepancy,
            "execution_resolution": self.execution_resolution,
            "submitted_at": self.submitted_at,
            "execution_model_name": self.execution_model_name,
            "contract_spec_key": self.contract_spec_key,
            "legacy_accounted_exec_ids": sorted(self.legacy_accounted_exec_ids),
            "signal_key": self.signal_key,
            "position_id": self.position_id,
            "params": params,
            "fills": [record.encode() for record in self.fills],
            "pending_commissions": [
                record.encode() for record in self.pending_commissions.values()
            ],
            # BSON datetimes discard the local offset and submillisecond precision.
            "report_ready_at": (
                self.report_ready_at.isoformat() if self.report_ready_at else None
            ),
            "active": self.active,
        }

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> OrderInfo:
        """Restore an OrderInfo from the current Book schema."""

        if "signal_key" not in data:
            raise ValueError(
                "Book order lacks signal attribution; standalone conversion required"
            )
        if (
            type(data.get("terminated")) is not bool
            or type(data.get("generated_reference")) is not bool
            or type(data.get("partial_entry_finalized", False)) is not bool
        ):
            raise ValueError("Invalid Book order schema")
        trade = decode_tree(data["trade"])
        legacy_quantity = "signed_total_quantity" not in data
        try:
            quantity = (
                submitted_quantity(trade.order, unknown=data["role"] == "UNKNOWN")
                if legacy_quantity
                else finite_number(
                    data["signed_total_quantity"], "signed_total_quantity"
                )
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Order {data['orderId']} has invalid side or size"
            ) from exc
        if not quantity and data["role"] != "UNKNOWN":
            raise ValueError(f"Order {data['orderId']} has no submitted quantity")
        params = dict(data.get("params", {}))
        if data["role"] in {"OPEN", "CLOSE"} and isinstance(
            params.get("metadata"), Mapping
        ):
            metadata = params.pop("metadata")
            params = {**decode_tree(params), "metadata": decode_metadata(metadata)}
        else:
            params = decode_tree(params)
        info = cls(
            trade=trade,
            signed_total_quantity=quantity,
            trade_log=tuple(
                decode_tree(data["trade_log"]) if "trade_log" in data else trade.log
            ),
            role=str(data["role"]),
            generated_reference=data["generated_reference"],
            review_reason=data["review_reason"],
            rejection_code=data.get("rejection_code"),
            required_quantity=data["required_quantity"],
            partial_entry_finalized=data.get("partial_entry_finalized", False),
            cancellation=data.get("cancellation"),
            discrepancy=data["discrepancy"],
            execution_resolution=data["execution_resolution"],
            submitted_at=decode_tree(data["submitted_at"]),
            execution_model_name=str(data["execution_model_name"]),
            contract_spec_key=data["contract_spec_key"],
            legacy_accounted_exec_ids=frozenset(
                data.get("legacy_accounted_exec_ids", ())
            ),
            signal_key=data.get("signal_key"),
            position_id=data.get("position_id"),
            params=params,
            fills=tuple(FillRecord.decode(fill) for fill in data.get("fills", ())),
            pending_commissions={
                record.execution.execId: record
                for record in map(FillRecord.decode, data["pending_commissions"])
            },
            report_ready_at=(
                datetime.fromisoformat(data["report_ready_at"])
                if data["report_ready_at"]
                else None
            ),
        )
        info.orderId = data["orderId"]
        info.clientId = data["clientId"]
        info.permId = data["permId"]
        info.orderRef = data["orderRef"]
        info._validate_identity(trade)
        if not info.orderId or (
            not _trade_order_id(trade) and not _trade_perm_id(trade)
        ):
            raise OrderIdentityError("Stored Trade has no usable broker identity")
        if (_trade_perm_id(trade) and not info.permId) or (
            trade.order.orderRef and not info.orderRef
        ):
            raise OrderIdentityError("Stored order identity disagrees with Trade")
        if legacy_quantity and info.role != "UNKNOWN":
            try:
                info._execution_totals(info.fills)
                if (
                    info.role == "MANUAL"
                    and "original_quantity" in info.params
                    and info.params.get("original_quantity") != -quantity
                ):
                    raise ValueError("Manual close disagrees with the original holding")
            except ValueError as exc:
                raise ValueError(
                    f"Order {info.orderId} has ambiguous submitted quantity or side"
                ) from exc
        info._accept_identity(trade)
        info.terminated = data["terminated"]
        info._awaiting_positions = any(r.flex for r in info.fills)
        # Do not resubmit all completed history after a cold start.
        info.report_offered = info.report_ready_at is not None
        info._captured_log_length = len(trade.log)
        return info


class OrderStore:
    """Own broker order records, their queries and evidence persistence.

    Book coordinates mutations that also affect positions. The underscored
    mutation methods are internal; public methods query the owned records.
    """

    def __init__(self, saver: AbstractBaseSaver, writer: PersistenceWriter) -> None:
        """Use Book's shared writer; never construct an independent queue."""
        self._saver = saver
        self._writer = writer
        self._items: dict[int, OrderInfo] = {}
        self._by_perm_id: dict[int, OrderInfo] = {}
        self._bound: dict[int, OrderInfo] = {}
        self._rejections: defaultdict[str, int] = defaultdict(int)

    def _put(self, info: OrderInfo) -> None:
        """Persist order evidence before the coordinator updates holdings."""
        if info.terminated:
            raise ValueError("Cannot reopen a terminated order")
        if not info.orderId:
            raise ValueError("Cannot persist an order with orderId 0")
        previous = self.match_trade(info.trade)
        if previous is None:
            info._validate_identity(info.trade)
            previous = self.by_id(info.orderId) or self.by_perm_id(info.permId)
        if previous is not None and previous is not info:
            raise OrderIdentityError(
                "Cannot replace an existing order record; rebind its Trade"
            )
        info._accept_identity(info.trade)
        info.retain_required_quantity(info.recorded_quantity())
        if (
            info.report_ready_at is None
            and info.terminal
            and info.fills
            and info.commission_status().reports
        ):
            info.report_ready_at = utc_now().astimezone()
        self._writer.save(self._saver, info.encode())
        self._index_order(info)

    def _evict(self, info: OrderInfo) -> None:
        info._disconnect()
        del self._items[info.orderId]
        del self._bound[id(info.trade)]
        if info.permId:
            del self._by_perm_id[info.permId]

    def _index_order(self, info: OrderInfo) -> None:
        self._items[info.orderId] = info
        self._bound[id(info.trade)] = info
        if info.permId:
            self._by_perm_id[info.permId] = info

    def _restore(self, order_documents: Sequence[Mapping[str, Any]]) -> None:
        """Reject ambiguous records before restoring execution state."""
        for document in order_documents:
            if document.get("terminated") is not False:
                raise ValueError("Order saver did not filter unfinished orders")
            info = OrderInfo.decode(document)
            info._awaiting_session = True
            if not info.orderId:
                raise ValueError("Persisted order must have a non-zero orderId")
            if self.by_id(info.orderId) or self.by_perm_id(info.permId):
                raise OrderIdentityError(f"Duplicate orderId={info.orderId}")
            self._index_order(info)
            self._writer.remember("orders", document)

    def match_trade(self, trade: ibi.Trade) -> OrderInfo | None:
        """Find a resident order by broker IDs without changing either Trade.

        Args:
            trade: Broker Trade to check against accepted order identity.

        Returns:
            The matching record, or None if neither broker ID is known.

        Raises:
            OrderIdentityError: The Trade conflicts with accepted evidence.
        """
        local = self.by_id(_trade_order_id(trade))
        permanent = self.by_perm_id(_trade_perm_id(trade))
        info = local or permanent
        if info is not None:
            info._validate_identity(trade)
            if (
                info.contract_spec_key
                and trade.contract.conId != info.trade.contract.conId
            ):
                raise OrderIdentityError("Order Contract changed")
            if permanent is not None and permanent is not info:
                raise OrderIdentityError(
                    "Broker orderId and permId identify different orders"
                )
        # A mutation can change both IDs, even before IB assigns a permId.
        bound = self._bound.get(id(trade))
        if bound is not None and bound is not info:
            raise OrderIdentityError(
                f"Bound Trade lost its identity for orderId={bound.orderId}"
            )
        return info

    def _rebind(self, info: OrderInfo, trade: ibi.Trade) -> bool:
        """Bind a verified Trade and report new recovery or audit evidence."""
        observed = info.observe_trade(trade)
        if trade is not info.trade:
            observed = max(observed, info.recorded_quantity())
        stronger = info.retain_required_quantity(observed)
        identified = info._accept_identity(trade)
        if trade is info.trade:
            return stronger or identified or len(trade.log) > info._captured_log_length

        # Reconnect can replace every working handle without adding evidence.
        # Binding the new handle in memory is sufficient until a callback or
        # a change in lifecycle, identity, executions or log supplies a write.
        lifecycle_changed = info.trade.isDone() != trade.isDone()
        log_length = len(info.trade_log)
        unseen = info._unaccounted_fills(info.trade)
        if unseen and info._rebind_source is None:
            # Keep raw evidence through a crash until the execution write lands.
            info._rebind_source = info.trade
        info._rebind_candidates += unseen
        info._disconnect()
        info._capture_rebound_log(trade)
        del self._bound[id(info.trade)]
        info.trade = trade
        self._bound[id(trade)] = info
        return (
            stronger
            or identified
            or lifecycle_changed
            or bool(unseen)
            or (len(info.trade_log) != log_length)
        )

    def by_id(self, order_id: int, *, active_only: bool = False) -> OrderInfo | None:
        """Look up an order by actual broker orderId."""

        info = self._items.get(order_id)
        if info is None or (active_only and not info.active):
            return None
        return info

    def by_perm_id(self, perm_id: int) -> OrderInfo | None:
        """Fall back to broker permanent-id order lookup."""

        return self._by_perm_id.get(perm_id)

    def disputed_bracket(self) -> OrderInfo | None:
        """Find a working bracket whose broker instruction needs review."""
        return next(
            (
                info
                for info in self.active()
                if info.is_bracket and info.quantity_conflict(info.trade)
            ),
            None,
        )

    def query(
        self,
        *,
        signal_key: str | None = None,
        contract: ibi.Contract | None = None,
        role: str | None = None,
        execution_model_name: str | None = None,
        active_only: bool = False,
    ) -> tuple[OrderInfo, ...]:
        """Query resident orders using any supported attribution fields."""

        con_id = contract.conId if contract is not None else None
        return tuple(
            info
            for info in self._items.values()
            if (not active_only or info.active)
            and (signal_key is None or info.signal_key == signal_key)
            and (con_id is None or info.trade.contract.conId == con_id)
            and (role is None or info.role == role)
            and (
                execution_model_name is None
                or info.execution_model_name == execution_model_name
            )
        )

    def active(
        self,
        *,
        signal_key: str | None = None,
        contract: ibi.Contract | None = None,
        role: str | None = None,
        execution_model_name: str | None = None,
    ) -> tuple[OrderInfo, ...]:
        """Query active orders using any supported attribution fields."""

        return self.query(
            signal_key=signal_key,
            contract=contract,
            role=role,
            execution_model_name=execution_model_name,
            active_only=True,
        )

    def unsettled_brackets(self, signal_key: str) -> tuple[OrderInfo, ...]:
        """Include unresolved brackets even after they stop working."""
        return tuple(
            info
            for info in self.query(signal_key=signal_key)
            if info.is_bracket and info.unsettled
        )

    def outstanding_adjustments(
        self,
        *,
        signal_key: str | None = None,
        contract: ibi.Contract | None = None,
        role: str | None = None,
        execution_model_name: str | None = None,
        contract_spec_key: str | None = None,
    ) -> tuple[OrderInfo, ...]:
        """Find adjustments still working or awaiting execution accounting.

        Filter by signal, registered specification or concrete contract and by role or owner.
        A pending fee or write alone does not reserve the target.
        """
        return tuple(
            info
            for info in self.query(
                signal_key=signal_key,
                contract=contract,
                role=role,
                execution_model_name=execution_model_name,
            )
            if info.role in {"OPEN", "CLOSE", "TARGET_ADJUSTMENT", EMERGENCY_CLOSE}
            and (
                contract_spec_key is None or info.contract_spec_key == contract_spec_key
            )
            and info.unsettled
        )

    def adjustments_for_target(self, contract: ibi.Contract) -> tuple[OrderInfo, ...]:
        """Reserve the declaration or exact expiry addressed by a contract target."""
        if self._writer.auto_roll_futures:
            return self.outstanding_adjustments(
                contract_spec_key=ContractRegistry.hash_contract(contract),
                role="TARGET_ADJUSTMENT",
            )
        return self.outstanding_adjustments(contract=contract, role="TARGET_ADJUSTMENT")

    def owner_for_contract(
        self,
        contract: ibi.Contract,
        *,
        role: str | None = None,
    ) -> str | None:
        """Return the unambiguous active-order owner for one Contract.

        Args:
            contract: Target address for TARGET_ADJUSTMENT, otherwise a
                qualified contract.
            role: Optional exact order-role filter.

        Returns:
            The execution-model name, or ``None`` when no order matches.

        Raises:
            RuntimeError: More than one model owns matching active orders.
        """

        if role == "TARGET_ADJUSTMENT":
            orders = self.adjustments_for_target(contract)
        else:
            orders = self.active(contract=qualified_contract(contract), role=role)
        candidates = {info.execution_model_name for info in orders}
        if len(candidates) > 1:
            raise RuntimeError(
                f"Ambiguous active-order ownership for {contract!r}: "
                f"{sorted(candidates)}"
            )
        return next(iter(candidates), None)

    def register_rejection(self, model_name: str) -> None:
        """Count one rejection for the current process, not durable recovery."""
        self._rejections[model_name] += 1

    def rejection_count(self, model_name: str) -> int:
        """Return this process's rejection count for a configured model."""
        return self._rejections.get(model_name, 0)
