"""Order attribution, broker execution evidence and order serialization."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

import ib_insync as ibi

from ..saver import AbstractBaseSaver
from .metadata import decode_metadata, encode_metadata
from .persistence import PersistenceWriter, utc_now
from ..misc import (
    action_to_signal,
    decode_tree,
    tree,
    valid_trade_fill,
    trade_fill_price,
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


def execution_totals(trade: ibi.Trade) -> tuple[float, float]:
    """Calculate report quantity/price from executions, including leg-only BAGs."""
    if not isinstance(trade.contract, ibi.Bag):
        return trade.filled(), trade_fill_price(trade)
    legs = trade.contract.comboLegs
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
        return 0.0, 0.0
    aggregate = [fill for fill in trade.fills if fill.contract.secType == "BAG"]
    if aggregate:
        clean = replace(trade, fills=aggregate)
        return clean.filled(), trade_fill_price(clean)
    quantities = []
    price = 0.0
    for leg in trade.contract.comboLegs:
        fills = [fill for fill in trade.fills if fill.contract.conId == leg.conId]
        quantity = sum(fill.execution.shares for fill in fills)
        if not quantity:
            return 0.0, 0.0
        quantities.append(quantity / leg.ratio)
        price += (
            trade_fill_price(replace(trade, fills=fills))
            * leg.ratio
            * (1 if leg.action == "BUY" else -1)
        )
    if not quantities or len(set(quantities)) != 1:
        return 0.0, 0.0
    return quantities[0], price


def commission_fills(trade: ibi.Trade) -> list[ibi.Fill] | None:
    """Select chargeable executions once the required quantity is accounted.

    Explicit BAG legs carry the commissions when present. The aggregate BAG
    execution then supplies quantity and price only.
    """
    quantity, _ = execution_totals(trade)
    return _chargeable_fills(trade, quantity)


def _chargeable_fills(trade: ibi.Trade, quantity: float) -> list[ibi.Fill] | None:
    expected_quantity = OrderInfo.observed_quantity(trade)
    if (
        quantity <= 0
        or quantity < expected_quantity
        or quantity > trade.order.totalQuantity
    ):
        return None
    fills = trade.fills
    if isinstance(trade.contract, ibi.Bag):
        legs = [fill for fill in fills if fill.contract.secType != "BAG"]
        if legs:
            ids = {leg.conId for leg in trade.contract.comboLegs}
            if any(fill.contract.conId not in ids for fill in legs):
                return None
            for leg in trade.contract.comboLegs:
                leg_quantity = sum(
                    fill.execution.shares
                    for fill in legs
                    if fill.contract.conId == leg.conId
                )
                if not leg_quantity or leg_quantity != quantity * leg.ratio:
                    return None
            fills = legs
    return fills


def commission_reports(
    trade: ibi.Trade, *, quantity: float | None = None
) -> list[ibi.CommissionReport] | None:
    """Return all required fees or None while any evidence is missing."""
    if quantity is None:
        quantity, _ = execution_totals(trade)
    return _commission_reports(_chargeable_fills(trade, quantity))


def _commission_reports(
    fills: list[ibi.Fill] | None,
) -> list[ibi.CommissionReport] | None:
    if not fills or any(
        not fill.execution.execId
        or fill.commissionReport.execId != fill.execution.execId
        or not math.isfinite(fill.commissionReport.commission)
        or not math.isfinite(fill.commissionReport.realizedPNL)
        for fill in fills
    ):
        return None
    return [fill.commissionReport for fill in fills]


class OrderIdentityError(ValueError):
    """Broker order identity conflicts with evidence already accepted by Book."""


def _trade_perm_id(trade: ibi.Trade) -> int:
    """IB can report the permanent ID in orderStatus before openOrder."""
    perm_id = trade.order.permId
    status_perm_id = trade.orderStatus.permId
    if perm_id and status_perm_id and perm_id != status_perm_id:
        raise OrderIdentityError("Order and order status disagree on permId")
    return perm_id or status_perm_id


def fill_direction(record: FillRecord) -> Literal[-1, 1]:
    """Resolve the broker side of a normalized execution, rejecting ambiguity."""
    if record.execution.side == "BOT":
        return 1
    if record.execution.side == "SLD":
        return -1
    raise ValueError(f"Ambiguous fill side: {record.execution.side}")


def _execution_key(trade: ibi.Trade, fill: ibi.Fill) -> str:
    """Return a stable broker execution identity."""

    if fill.execution.execId:
        return fill.execution.execId
    execution = fill.execution
    timestamp = execution.time.isoformat() if execution.time else ""
    return (
        f"{trade.order.permId}:{trade.order.orderId}:{timestamp}:"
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
        object.__setattr__(
            self,
            "deduplication_key",
            non_empty_string(self.deduplication_key, "deduplication_key"),
        )

    @classmethod
    def from_fill(cls, trade: ibi.Trade, fill: ibi.Fill) -> FillRecord:
        """Create a normalized record from one IB fill callback."""

        return cls(
            execution=replace(fill.execution),
            time=aware_datetime(fill.time, "fill.time"),
            contract=copy(fill.contract),
            commission_report=(
                replace(fill.commissionReport)
                if fill.commissionReport.execId
                and fill.commissionReport.execId == fill.execution.execId
                and math.isfinite(fill.commissionReport.commission)
                and math.isfinite(fill.commissionReport.realizedPNL)
                else None
            ),
            deduplication_key=_execution_key(trade, fill),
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

    def _same_execution(self, fill: ibi.Fill) -> bool:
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


def submitted_quantity(order: ibi.Order, *, unknown: bool = False) -> float:
    """Read the signed instruction when the source supplies a valid side and size."""
    if not isinstance(order, ibi.Order):
        raise TypeError("order must be an ib_insync.Order")
    size = finite_number(order.totalQuantity, "totalQuantity")
    if order.action in {"BUY", "SELL"} and 0 < size < ibi.util.UNSET_DOUBLE:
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
    required_quantity: float = 0.0
    discrepancy: dict[str, Any] | None = None
    execution_resolution: dict[str, Any] | None = None
    _awaiting_positions: bool = field(default=False, init=False, repr=False)
    report_ready_at: datetime | None = None
    partial_entry_finalized: bool = False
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
    _persistence_priority: int = field(default=0, repr=False)
    _captured_status: ibi.OrderStatus | None = field(
        default=None, init=False, repr=False
    )
    _captured_log_length: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.trade, ibi.Trade):
            raise TypeError("trade must be an ib_insync.Trade")
        order = self.trade.order
        self.orderId = order.orderId
        self.clientId = order.clientId
        self.permId = order.permId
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
            self.required_quantity = max(
                self.required_quantity,
                self.observed_quantity(
                    self.trade, submitted_size=abs(self.signed_total_quantity)
                ),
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
        completed = finite_number(trade.order.filledQuantity, "filledQuantity")
        if completed == ibi.util.UNSET_DOUBLE:
            completed = 0.0
        if (
            not (0 <= filled <= total and 0 <= completed <= total)
            or total == ibi.util.UNSET_DOUBLE
        ):
            raise ValueError("Invalid filled quantity for submitted order size")
        if trade.orderStatus.status == ibi.OrderStatus.Filled:
            if not total:
                raise ValueError("Filled order is missing its submitted quantity")
            return total
        return max(filled, completed)

    def observe_trade(self, trade: ibi.Trade) -> float:
        """Check broker size evidence before rebinding an attributed order."""
        quantity = self.signed_total_quantity
        if self.role == "UNKNOWN":
            return self.observed_quantity(trade) if quantity else 0.0
        order = trade.order
        total = abs(quantity)
        if trade.isDone() and order.totalQuantity == 0:
            order.totalQuantity = total
        if self.quantity_conflict(trade) and not self.protective_exit:
            kind = "roll " if self.role == "ROLL" else ""
            raise OrderIdentityError(f"Changed {kind}order size or side")
        observed = self.observed_quantity(trade)
        if self.required_quantity > total:
            raise OrderIdentityError("Order size below verified filled quantity")
        return observed

    @property
    def protective_exit(self) -> bool:
        return self.role in {"STOP_LOSS", "TAKE_PROFIT"}

    def quantity_conflict(self, trade: ibi.Trade) -> bool:
        """Check the broker's side and size against the accepted instruction."""
        order = trade.order
        quantity = self.signed_total_quantity
        total = abs(quantity)
        action = "BUY" if quantity > 0 else "SELL"
        oca_reduction = (
            (self.protective_exit or self.role == "CLOSE")
            and order.ocaGroup
            and order.ocaGroup == self.trade.order.ocaGroup
            and order.ocaType in {2, 3}
            and 0 < order.totalQuantity < total
        )
        return (bool(order.action) and order.action != action) or (
            order.totalQuantity != total and not oca_reduction
        )

    def execution_gap(self) -> bool:
        """Check normalized executions against all verified quantity observations."""
        if not self.fills:
            return self.required_quantity > 0
        trade = self.report_trade()
        quantity, _ = execution_totals(trade)
        if (
            isinstance(trade.contract, ibi.Bag)
            and _chargeable_fills(trade, quantity) is None
        ):
            # Explicit legs must balance even when IB also supplied the BAG.
            return True
        return quantity < self.required_quantity

    @property
    def pending_partial_entry(self) -> bool:
        """Reserve a cancelled partial signal OPEN until reconciliation."""
        return bool(
            self.role == "OPEN"
            and self.signal_key
            and not self.partial_entry_finalized
            and self.trade.orderStatus.status in {"Cancelled", "ApiCancelled"}
            and self.fills
            and 0
            < self.execution_trade().orderStatus.filled
            < self.trade.order.totalQuantity
        )

    @property
    def unsettled(self) -> bool:
        """Whether broker activity or execution evidence still blocks new work."""
        return bool(
            self.review_reason
            or self.discrepancy
            or not self.terminal
            or self.pending_partial_entry
            or self.execution_gap()
        )

    @property
    def terminal(self) -> bool:
        """Full execution evidence can resolve an absence without an IB status."""
        return self.trade.isDone() or self.execution_resolution is not None

    @property
    def is_restoration(self) -> bool:
        """Identify policy replacements independently of ordinary roll orders."""
        return (
            self.role in {"STOP_LOSS", "TAKE_PROFIT"}
            and self.params.get("restored_bracket") is True
            and "roll_state_key" not in self.params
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
        """Require affirmative non-acceptance evidence for a cancellation."""
        return any(
            entry.status == ibi.OrderStatus.Cancelled
            and (
                entry.errorCode == 201
                or (
                    entry.errorCode == 202
                    and "YOUR ORDER IS NOT ACCEPTED" in entry.message
                )
            )
            for entry in (*self.trade_log, *self.trade.log)
        )

    @property
    def restoration_rejected(self) -> bool:
        """IB can report rejection on the status event before the error event."""
        return self.is_restoration and (
            self.trade.orderStatus.status == ibi.OrderStatus.Inactive
            or (
                self.trade.orderStatus.status == ibi.OrderStatus.Cancelled
                and any(
                    entry.status == ibi.OrderStatus.Cancelled and entry.errorCode
                    for entry in self.trade.log
                )
            )
        )

    def _required_fills(self, trade: ibi.Trade) -> list[ibi.Fill] | None:
        """Use the highest verified quantity even when the latest status regresses."""
        quantity, _ = execution_totals(trade)
        if quantity < self.required_quantity:
            return None
        return _chargeable_fills(trade, quantity)

    def commission_wait(self) -> Literal["execution", "commission"] | None:
        """Evaluate one callback against current evidence, including Flex fees."""
        if self.pending_commissions or not self.fills:
            return "execution"
        return self._missing_evidence(self.report_trade())

    def _missing_evidence(
        self, trade: ibi.Trade
    ) -> Literal["execution", "commission"] | None:
        required = self._required_fills(trade)
        if not required:
            return "execution"
        return None if self._fees_paid(required) else "commission"

    def fees_complete(self) -> bool:
        """Check chargeable fills without manufacturing API commissions."""
        return self._fees_paid(commission_fills(self.report_trade()))

    def _fees_paid(self, required: list[ibi.Fill] | None) -> bool:
        paid = {r.execution.execId for r in self.fills if r.has_fee}
        return bool(required) and all(
            f.execution.execId in paid for f in required or ()
        )

    def _incomplete_reason(self) -> str | None:
        """Classify normalized evidence identically during conversion and trading."""
        if self.review_reason or self.discrepancy or self.role == "UNKNOWN":
            return "review"
        if not self.terminal:
            return "working" if self.active else "unconfirmed"
        if self.pending_commissions:
            return "execution"
        if not self.fills:
            if (
                self.required_quantity
                or self.trade.orderStatus.status == ibi.OrderStatus.Filled
                or any(valid_trade_fill(self.trade, fill) for fill in self.trade.fills)
            ):
                return "execution"
            return None
        trade = self.report_trade()
        records = self._fill_records()
        if any(
            (record.source == "api" and not valid_trade_fill(self.trade, normalized))
            or not math.isfinite(record.execution.shares)
            or record.execution.shares <= 0
            or not math.isfinite(record.execution.price)
            for record, normalized in zip(self.fills, trade.fills, strict=True)
        ):
            return "execution"
        for fill in self.trade.fills:
            if valid_trade_fill(self.trade, fill):
                record = records.get(_execution_key(self.trade, fill))
                if record is None or not record._same_execution(fill):
                    return "execution"
        return self._missing_evidence(trade)

    def _disconnect(self) -> None:
        for bindings in self._bindings.values():
            for event, callback in bindings:
                event.disconnect(callback)
        self._bindings.clear()

    def report_trade(self) -> ibi.Trade:
        """Pair observed status with normalized fills for one decision.

        Rebuild after every mutation. Only execution_trade merges extra fills
        and derives a new status from execution evidence.
        """
        return replace(self.trade, fills=[record.to_fill() for record in self.fills])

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
        if order.orderId and order.orderId != self.orderId:
            raise OrderIdentityError(
                f"Ambiguous broker permId={perm_id}: orderId changed "
                f"from {self.orderId} to {order.orderId}"
            )
        if self.permId and perm_id and self.permId != perm_id:
            raise OrderIdentityError(
                "Broker orderId and permId identify different orders"
            )
        if self.orderRef and order.orderRef and self.orderRef != order.orderRef:
            raise OrderIdentityError(f"Conflicting orderRef for orderId={self.orderId}")

    def _accept_identity(self, trade: ibi.Trade) -> None:
        """Fill sparse Order fields only after both broker IDs have been checked."""
        order = trade.order
        perm_id = _trade_perm_id(trade)
        self.permId = self.permId or perm_id
        self.orderRef = self.orderRef or order.orderRef
        if not order.orderId:
            order.orderId = self.orderId
        if not order.permId:
            order.permId = self.permId
        if not order.orderRef:
            order.orderRef = self.orderRef

    @property
    def active(self) -> bool:
        """Return whether IB reports this Trade as working."""

        return self.execution_resolution is None and self.trade.isActive()

    @property
    def priority(self) -> int:
        """Return a monotonically useful order-status persistence priority."""

        timestamp = max(
            (entry.time for entry in self.trade.log), default=self.submitted_at
        )
        return max(self._persistence_priority, int(timestamp.timestamp() * 1000))

    @property
    def signed_working_quantity(self) -> float:
        """Return the unfilled signed quantity still working at IB."""

        if not self.active:
            return 0.0
        filled = sum(record.execution.shares for record in self.fills)
        remaining = max(float(self.trade.order.totalQuantity) - filled, 0.0)
        return remaining * action_to_signal(self.trade.order.action)

    def _unchanged_trade(self, trade: ibi.Trade) -> bool:
        """Check evidence that may arrive with an otherwise duplicate callback."""
        return (
            self.trade is trade
            and self.orderId == trade.order.orderId
            and self.permId == trade.order.permId
            and self.orderRef == trade.order.orderRef
            and self._captured_status == trade.orderStatus
            and self._captured_log_length == len(trade.log)
        )

    def _normalized_fill(
        self, trade: ibi.Trade, fill: ibi.Fill, previous: FillRecord | None
    ) -> FillRecord:
        """Check execution economics before accepting a replay or an early fee."""
        key = _execution_key(trade, fill)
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
        record = FillRecord.from_fill(trade, fill)
        if previous is not None:
            if previous.source == "flex":
                return replace(
                    record,
                    flex=previous.flex,
                    commission_report=record.commission_report
                    or previous.commission_report,
                )
            if (
                previous.commission_report is None
                and record.commission_report is not None
            ):
                return replace(previous, commission_report=record.commission_report)
            return previous
        if pending is not None:
            return replace(record, commission_report=pending.commission_report)
        return record

    def _fill_records(self) -> dict[str, FillRecord]:
        """Index the ordered evidence for one merge without retaining a second ledger."""
        return {r.deduplication_key: r for r in self.fills}

    def _merged_fills(self, extra_fills: Sequence[ibi.Fill]) -> dict[str, FillRecord]:
        """Update existing evidence in place in the copy, appending only new keys."""
        records = self._fill_records()
        for fill in extra_fills:
            if valid_trade_fill(self.trade, fill, accepted_perm_id=self.permId):
                key = _execution_key(self.trade, fill)
                records[key] = self._normalized_fill(self.trade, fill, records.get(key))
        return records

    def _execution_totals(self, records: Sequence[FillRecord]) -> tuple[float, float]:
        """Validate aggregate execution quantity and return its weighted cost."""
        quantity = 0.0
        cost = 0.0
        for fill in records:
            if (
                isinstance(self.trade.contract, ibi.Bag)
                and fill.contract.secType != "BAG"
            ):
                continue
            shares = finite_number(fill.execution.shares, "Execution shares")
            price = finite_number(fill.execution.price, "Execution price")
            if shares <= 0:
                raise ValueError("Execution shares must be positive")
            quantity += shares
            cost += shares * price
        if quantity > abs(self.signed_total_quantity):
            raise ValueError("Execution quantity exceeds submitted order quantity")
        return quantity, cost

    def execution_trade(self, extra_fills: Sequence[ibi.Fill] = ()) -> ibi.Trade:
        """Reconstruct fill quantity and price from normalized execution evidence.

        Saved fills and new broker fills are merged by execution identity.
        This does not account or persist new fills; Controller owns that step.
        Combo-leg fills do not count as additional BAG fills.

        Args:
            extra_fills: Broker fills belonging to this order.

        Raises:
            ValueError: If repeated executions disagree or quantities are invalid.
        """
        records = tuple(self._merged_fills(extra_fills).values())
        quantity, cost = self._execution_totals(records)
        status = replace(
            self.trade.orderStatus,
            filled=quantity,
            remaining=self.trade.order.totalQuantity - quantity,
            avgFillPrice=cost / quantity if quantity else 0.0,
        )
        if quantity and status.remaining == 0:
            status.status = ibi.OrderStatus.Filled
        return ibi.Trade(
            contract=self.trade.contract,
            order=self.trade.order,
            orderStatus=status,
            fills=[record.to_fill() for record in records],
            log=list(self.trade.log),
        )

    def encode(self) -> dict[str, Any]:
        """Return the complete order document stored by Book."""

        self._capture_trade_log()
        self._captured_status = replace(self.trade.orderStatus)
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
            "generated_reference": self.generated_reference,
            "orderId": self.orderId,
            "clientId": self.clientId,
            "orderRef": self.orderRef,
            "permId": self.permId,
            "signed_total_quantity": self.signed_total_quantity,
            "trade": tree(self.trade),
            "trade_log": tree(self.trade_log),
            "role": self.role,
            "review_reason": self.review_reason,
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
            "priority": self.priority,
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
            required_quantity=data["required_quantity"],
            partial_entry_finalized=data.get("partial_entry_finalized", False),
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
            _persistence_priority=int(data.get("priority", 0)),
        )
        info.clientId = data["clientId"]
        if legacy_quantity and info.role != "UNKNOWN":
            try:
                if info.required_quantity > abs(quantity):
                    raise ValueError("Verified quantity exceeds the saved size")
                info._execution_totals(info.fills)
                if not isinstance(trade.contract, ibi.Bag) and any(
                    fill_direction(record) * quantity <= 0
                    or record.contract != trade.contract
                    for record in info.fills
                ):
                    raise ValueError("Accounted executions disagree with the order")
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
        if (info.orderId, info.permId, info.orderRef) != (
            data["orderId"],
            data["permId"],
            data["orderRef"],
        ):
            raise OrderIdentityError("Stored order identity disagrees with Trade")
        info._accept_identity(trade)
        info.terminated = data["terminated"]
        info._awaiting_positions = any(r.flex for r in info.fills)
        # Do not resubmit all completed history after a cold start.
        info.report_offered = info.report_ready_at is not None
        info._captured_status = replace(trade.orderStatus)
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
        info.required_quantity = max(
            info.required_quantity, info.observe_trade(info.trade)
        )
        info._persistence_priority = info.priority
        if (
            info.is_restoration
            and not info.review_reason
            and (
                info.restoration_rejected
                or (
                    previous is None
                    and info.trade.orderStatus.status
                    in {ibi.OrderStatus.Cancelled, ibi.OrderStatus.ApiCancelled}
                )
            )
        ):
            info.review_reason = f"Restored {info.role} rejected for {info.signal_key!r} position={info.position_id}"
        if (
            info.report_ready_at is None
            and info.trade.isDone()
            and info.fills
            and not info.pending_commissions
        ):
            required = info._required_fills(info.report_trade())
            if _commission_reports(required) is not None:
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
            if self.match_trade(info.trade) is not None:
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
        order = trade.order
        local = self.by_id(order.orderId)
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

    def _rebind(self, info: OrderInfo, trade: ibi.Trade) -> None:
        """Bind a verified Trade without changing the saved key or executions."""
        info.observe_trade(trade)
        info._accept_identity(trade)
        # Recovered Trades can have shorter logs. Their newer evidence must not
        # lose MongoSaver's priority comparison against the prior document.
        info._persistence_priority = info.priority
        if info.trade is not trade:
            info._disconnect()
            info._capture_rebound_log(trade)
            del self._bound[id(info.trade)]
            info.trade = trade
            self._bound[id(trade)] = info

    def by_id(self, order_id: int, *, active_only: bool = False) -> OrderInfo | None:
        """Look up an order by actual broker orderId."""

        info = self._items.get(order_id)
        if info is None or (active_only and not info.active):
            return None
        return info

    def by_perm_id(self, perm_id: int) -> OrderInfo | None:
        """Fall back to broker permanent-id order lookup."""

        return self._by_perm_id.get(perm_id)

    def disputed_protection(self) -> OrderInfo | None:
        """Find a working protective exit whose broker instruction needs review."""
        return next(
            (
                info
                for info in self.active()
                if info.protective_exit and info.quantity_conflict(info.trade)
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

    def unsettled_exits(self, signal_key: str) -> tuple[OrderInfo, ...]:
        """Include unresolved protective orders even after they stop working."""
        return tuple(
            info
            for info in self.query(signal_key=signal_key)
            if info.role in {"STOP_LOSS", "TAKE_PROFIT"} and info.unsettled
        )

    def outstanding_adjustments(
        self,
        *,
        signal_key: str | None = None,
        contract: ibi.Contract | None = None,
        role: str | None = None,
        execution_model_name: str | None = None,
    ) -> tuple[OrderInfo, ...]:
        """Find adjustments still working or awaiting execution accounting.

        Filter by signal or concrete Contract and optionally by role and owner.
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
            and info.unsettled
        )

    def owner_for_contract(
        self,
        contract: ibi.Contract,
        *,
        role: str | None = None,
    ) -> str | None:
        """Return the unambiguous active-order owner for one Contract.

        Args:
            contract: Concrete qualified Contract used to find active orders.
            role: Optional exact order-role filter.

        Returns:
            The execution-model name, or ``None`` when no order matches.

        Raises:
            RuntimeError: More than one model owns matching active orders.
        """

        con_id = qualified_contract(contract).conId
        orders = (
            self.outstanding_adjustments if role == "TARGET_ADJUSTMENT" else self.active
        )
        candidates = {
            info.execution_model_name for info in orders(contract=contract, role=role)
        }
        return self._one_active_order_model(candidates, f"conId={con_id}")

    @staticmethod
    def _one_active_order_model(candidates: set[str], identity: str) -> str | None:
        """Require unambiguous ownership among relevant working orders."""

        if len(candidates) > 1:
            raise RuntimeError(
                f"Ambiguous active-order ownership for {identity}: "
                f"{sorted(candidates)}"
            )
        return next(iter(candidates), None)

    def register_rejection(self, model_name: str) -> None:
        """Count one rejection for the current process, not durable recovery."""
        self._rejections[model_name] += 1

    def rejection_count(self, model_name: str) -> int:
        """Return this process's rejection count for a configured model."""
        return self._rejections.get(model_name, 0)
