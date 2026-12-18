"""Independent broker boundary for full signal execution component pipelines.

The broker owns its own fill ledger. Tests drive IB events, never Book's
projection methods, and use the real Trader and Controller.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

import ib_insync as ibi
import pandas as pd

from haymaker.components import PandasSignalModel


async def settle_events() -> None:
    """Let eventkit coroutines and deferred convergence finish locally."""
    for _ in range(8):
        await asyncio.sleep(0)


@dataclass(frozen=True)
class _Execution:
    quantity: float
    price: float
    time: datetime
    cumulative: float
    average: float


@dataclass
class _Order:
    side: int
    # Each signed ratio is the movement for one unit of the submitted order.
    movements: tuple[tuple[int, int], ...]
    quantity: float
    perm_id: int
    group: str
    oca_type: int
    original: float
    cancelled: bool = False
    executions: dict[str, _Execution] = field(default_factory=dict)

    @property
    def filled(self) -> float:
        return sum(item.quantity for item in self.executions.values())

    @property
    def remaining(self) -> float:
        return self.quantity - self.filled

    @property
    def average(self) -> float:
        return (
            next(reversed(self.executions.values())).average if self.executions else 0
        )


class PositionBroker(ibi.IB):
    """Simulate submission, fills and OCA at the IB boundary, without sockets."""

    def __init__(self) -> None:
        super().__init__()
        self.wrapper.clientId = 0
        self.client.cancelOrder = lambda *args: None
        self.submitted: list[ibi.Trade] = []
        self.delay_submissions = False
        self.acknowledgements: list[ibi.Trade] = []
        self.delay_cancellations = False
        self.hold_oca = False
        self.cancellations: list[ibi.Trade] = []
        self.references: list[str] = []
        self.quantities: dict[ibi.Contract, float] = {}
        self._orders: dict[int, _Order] = {}
        self._order_number = 0
        self._execution_number = 0
        self.position_requests = 0
        self.history_requests = 0
        self.contracts: dict[int, ibi.Contract] = {}

    def managedAccounts(self) -> list[str]:
        return ["test"]

    def register_contracts(self, *contracts: ibi.Contract) -> None:
        """Supply qualified combo-leg identities to the independent broker ledger."""
        self.contracts.update((contract.conId, contract) for contract in contracts)

    def register_order(self, trade: ibi.Trade) -> None:
        """Register a new working order, preserving explicit external IDs."""
        contract, order = trade.contract, trade.order
        if not order.orderId or order.orderId in self._orders:
            raise ValueError("Expected a unique nonzero order ID")
        side = 1 if order.action == "BUY" else -1
        if isinstance(contract, ibi.Bag):
            movements = tuple(
                (leg.conId, side * leg.ratio * (1 if leg.action == "BUY" else -1))
                for leg in contract.comboLegs or ()
            )
        else:
            self.register_contracts(contract)
            movements = ((contract.conId, side),)
        self._orders[order.orderId] = _Order(
            side=side,
            movements=movements,
            quantity=order.totalQuantity,
            perm_id=order.permId or 1000 + order.orderId,
            group=order.ocaGroup,
            oca_type=order.ocaType,
            original=order.totalQuantity,
        )
        self._order_number = max(self._order_number, order.orderId)
        self.submitted.append(trade)
        self._cache_trade(trade)

    def _cache_trade(self, trade: ibi.Trade) -> None:
        order = trade.order
        key = self.wrapper.orderKey(order.clientId, order.orderId, order.permId)
        self.wrapper.trades[key] = trade
        if order.permId:
            self.wrapper.permId2Trade[order.permId] = trade

    def resize(self, trade: ibi.Trade, quantity: float) -> None:
        """Change the working size at the broker and publish the new terms."""
        order = self._orders[trade.order.orderId]
        if order.cancelled or not order.remaining or quantity <= order.filled:
            raise ValueError("Expected a working remainder")
        order.quantity = trade.order.totalQuantity = quantity
        trade.orderStatus.remaining = order.remaining

    def placeOrder(self, contract: ibi.Contract, order: ibi.Order) -> ibi.Trade:
        """Register a local pending order before any broker callback."""
        self.references.append(order.orderRef)
        order.orderId = self._order_number + 1
        order.permId = 0
        trade = ibi.Trade(
            contract=contract,
            order=order,
            orderStatus=ibi.OrderStatus(
                orderId=order.orderId,
                status=ibi.OrderStatus.PendingSubmit,
            ),
        )
        self.register_order(trade)
        self.newOrderEvent.emit(trade)
        if not self.delay_submissions:
            asyncio.get_running_loop().call_soon(self._acknowledge_pending, trade)
        return trade

    def _acknowledge_pending(self, trade: ibi.Trade) -> None:
        if (
            trade.orderStatus.status == ibi.OrderStatus.PendingSubmit
            and not self._orders[trade.order.orderId].executions
        ):
            self.acknowledge(trade)

    def acknowledge(
        self, trade: ibi.Trade, status: str = "Submitted", *, status_only: bool = False
    ) -> None:
        if trade.isDone():
            return
        if not status_only:
            trade.order.permId = self._orders[trade.order.orderId].perm_id
            self._cache_trade(trade)
        self.acknowledgements.append(trade)
        self._status(trade, status)

    def _status(self, trade: ibi.Trade, status: str) -> None:
        order = self._orders[trade.order.orderId]
        last = next(reversed(order.executions.values()), None)
        self.wrapper.lastTime = datetime.now(timezone.utc)
        self.wrapper.orderStatus(
            trade.order.orderId,
            status,
            order.filled,
            order.remaining,
            order.average,
            order.perm_id,
            0,
            last.price if last else 0,
            trade.order.clientId,
            "",
        )

    def reject(self, trade: ibi.Trade) -> None:
        """Let the installed wrapper deliver cancellation before the 201 message."""
        self._orders[trade.order.orderId].cancelled = True
        self.wrapper.lastTime = datetime.now(timezone.utc)
        self.wrapper.error(trade.order.orderId, 201, "rejected", "")

    def cancelOrder(
        self, order: ibi.Order, manualCancelOrderTime: str = ""
    ) -> ibi.Trade | None:
        """Emit IB's local cancellation events before any broker confirmation."""
        key = self.wrapper.orderKey(order.clientId, order.orderId, order.permId)
        trade = self.wrapper.trades.get(key)
        if trade is None or trade.isDone():
            return trade
        self.cancellations.append(trade)
        super().cancelOrder(order, manualCancelOrderTime)
        if trade.isDone():
            self._orders[order.orderId].cancelled = True
        elif not self.delay_cancellations:
            asyncio.get_running_loop().call_soon(self.confirm_cancel, trade)
        return trade

    def confirm_cancel(self, trade: ibi.Trade) -> None:
        """Publish a cancellation, including an unsolicited broker outcome."""
        order = self._orders[trade.order.orderId]
        if order.remaining and not trade.isDone():
            order.cancelled = True
            self._status(trade, ibi.OrderStatus.Cancelled)

    def openTrades(self) -> list[ibi.Trade]:
        """Return only currently working broker trades."""
        return [trade for trade in self.submitted if not trade.isDone()]

    def trades(self) -> list[ibi.Trade]:
        """Return broker session history independently of the local Book."""
        return list(self.submitted)

    def fills(self) -> list[ibi.Fill]:
        """Return execution history available to offline-fill reconciliation."""
        return [fill for trade in self.submitted for fill in trade.fills]

    async def reqCompletedOrdersAsync(self, apiOnly: bool) -> list[ibi.Trade]:
        """Expose terminal evidence separately from session Trades."""
        return [trade for trade in self.submitted if trade.isDone()]

    async def reqExecutionsAsync(self, execFilter=None) -> list[ibi.Fill]:
        """Default to the executions already cached by the fake broker."""
        self.history_requests += 1
        return self.fills()

    async def reqPositionsAsync(self) -> list[ibi.Position]:
        """Provide the authoritative broker snapshot without a network request."""
        self.position_requests += 1
        return self.positions()

    def positions(self, account: str = "") -> list[ibi.Position]:
        """Return the independently accumulated broker position snapshot."""
        return [
            ibi.Position("test", contract, quantity, 100)
            for contract, quantity in self.quantities.items()
            if quantity
        ]

    def restarted(self) -> PositionBroker:
        """Rebuild broker data without retaining any old Trade event callbacks."""
        broker = PositionBroker()
        broker.quantities = deepcopy(self.quantities)
        broker._orders = deepcopy(self._orders)
        broker._order_number = self._order_number
        broker._execution_number = self._execution_number
        broker.contracts = deepcopy(self.contracts)
        broker.submitted = [
            ibi.Trade(
                contract=deepcopy(trade.contract),
                order=deepcopy(trade.order),
                orderStatus=deepcopy(trade.orderStatus),
                fills=deepcopy(trade.fills),
                log=deepcopy(trade.log),
            )
            for trade in self.submitted
        ]
        for trade in broker.submitted:
            broker._cache_trade(trade)
        return broker

    def _book_fill(
        self,
        trade: ibi.Trade,
        quantity: float | None = None,
        *,
        price: float = 100,
        exec_id: str | None = None,
    ) -> ibi.Fill:
        """Apply one economic execution without touching the client."""
        order = self._orders[trade.order.orderId]
        if exec_id is not None:
            previous = order.executions.get(exec_id)
            if previous is None or (quantity, price) != (
                previous.quantity,
                previous.price,
            ):
                raise ValueError("Conflicting execution")
            return self._fill_record(trade, exec_id, previous)
        quantity = order.remaining if quantity is None else quantity
        if order.cancelled or not 0 < quantity <= order.remaining:
            raise ValueError("Fill must belong to an active order's remainder")
        changes = [
            (self.contracts[key], ratio * quantity) for key, ratio in order.movements
        ]
        if not changes:
            raise ValueError("Missing combo legs")
        self._execution_number += 1
        exec_id = f"position-{self._execution_number}"
        cumulative = order.filled + quantity
        average = (order.filled * order.average + quantity * price) / cumulative
        item = _Execution(
            quantity, price, datetime.now(timezone.utc), cumulative, average
        )
        order.executions[exec_id] = item
        for contract, delta in changes:
            self.quantities[contract] = self.quantities.get(contract, 0) + delta
        return self._fill_record(trade, exec_id, item)

    def execute(
        self,
        trade: ibi.Trade,
        quantity: float | None = None,
        *,
        price: float = 100,
        exec_id: str | None = None,
    ) -> ibi.Fill:
        """Deliver live execution details, leaving the previous status visible."""
        fill = self._book_fill(trade, quantity, price=price, exec_id=exec_id)
        self.wrapper.lastTime = fill.time
        self.wrapper.execDetails(-1, fill.contract, fill.execution)
        return self.wrapper.fills[fill.execution.execId]

    def report_status(self, trade: ibi.Trade) -> None:
        """Deliver the cumulative update after one or more live executions."""
        order = self._orders[trade.order.orderId]
        if order.cancelled:
            return
        status = ibi.OrderStatus.Submitted
        if not order.remaining:
            status = ibi.OrderStatus.Filled
        elif trade.orderStatus.status == ibi.OrderStatus.PendingCancel:
            status = ibi.OrderStatus.PendingCancel
        self._status(trade, status)
        if not order.remaining and not self.hold_oca:
            for sibling in self.apply_oca(trade):
                self.deliver_oca(sibling)

    def apply_oca(self, winner: ibi.Trade) -> list[ibi.Trade]:
        """Apply an explicit sibling outcome without any client notifications."""
        source = self._orders[winner.order.orderId]
        if not source.group or not source.filled:
            return []
        changed = []
        for sibling in self.submitted:
            order = self._orders[sibling.order.orderId]
            if (
                order is source
                or order.group != source.group
                or order.cancelled
                or not order.remaining
            ):
                continue
            if source.oca_type == 1 or not source.remaining:
                order.cancelled = True
            elif source.oca_type in (2, 3):
                remaining, fraction = divmod(
                    order.original * source.remaining, source.quantity
                )
                if fraction:
                    raise ValueError("OCA reduction requires exact division")
                order.quantity = order.filled + remaining
            else:
                raise ValueError("Unknown OCA type")
            changed.append(sibling)
        return changed

    def deliver_oca(self, sibling: ibi.Trade) -> None:
        """Publish a broker OCA outcome without a local cancellation request."""
        order = self._orders[sibling.order.orderId]
        if order.cancelled:
            self.confirm_cancel(sibling)
        else:
            sibling.order.totalQuantity = order.quantity
            self._status(sibling, ibi.OrderStatus.Submitted)

    async def fill_with_delayed_status(
        self, trade: ibi.Trade, quantity: float | None = None
    ) -> None:
        """Let deferred listeners run between execution and the status callback."""
        self.execute(trade, quantity)
        await settle_events()
        self.report_status(trade)
        await settle_events()

    async def fill(
        self,
        trade: ibi.Trade,
        quantity: float | None = None,
        *,
        settle: bool = True,
        notify_events: bool = True,
        price: float = 100,
    ) -> ibi.Fill:
        """Deliver execution then status. Use settle=False before deferred work."""
        if notify_events:
            fill = self.execute(trade, quantity, price=price)
            self.report_status(trade)
        else:
            fill = self._book_fill(trade, quantity, price=price)
            trade.fills.append(fill)
            order = self._orders[trade.order.orderId]
            trade.order.permId = trade.orderStatus.permId = order.perm_id
            trade.orderStatus.filled = order.filled
            trade.orderStatus.remaining = order.remaining
            trade.orderStatus.avgFillPrice = order.average
            if not order.remaining:
                trade.orderStatus.status = ibi.OrderStatus.Filled
                for sibling in self.apply_oca(trade):
                    sibling.orderStatus.status = ibi.OrderStatus.Cancelled
        if settle:
            await settle_events()
        return fill

    def _fill_record(
        self, trade: ibi.Trade, exec_id: str, item: _Execution
    ) -> ibi.Fill:
        order = self._orders[trade.order.orderId]
        execution = ibi.Execution(
            acctNumber="test",
            execId=exec_id,
            orderId=trade.order.orderId,
            permId=order.perm_id,
            time=item.time,
            side="BOT" if order.side > 0 else "SLD",
            shares=item.quantity,
            price=item.price,
            cumQty=item.cumulative,
            avgPrice=item.average,
        )
        return ibi.Fill(trade.contract, execution, ibi.CommissionReport(), item.time)

    def leg_evidence(
        self, spread: ibi.Fill, old_price: float
    ) -> tuple[ibi.Fill, ibi.Fill]:
        """Describe a booked spread using its two legs without moving the ledger."""
        old, new = spread.contract.comboLegs
        assert (old.action, new.action) == ("SELL", "BUY")
        order = spread.execution

        def detail(leg: ibi.ComboLeg, side: str, price: float) -> ibi.Fill:
            execution = replace(
                order,
                execId=f"{order.execId}-{leg.conId}",
                side=side,
                price=price,
                shares=order.shares * leg.ratio,
                cumQty=order.cumQty * leg.ratio,
                avgPrice=price,
            )
            return ibi.Fill(
                self.contracts[leg.conId],
                execution,
                ibi.CommissionReport(),
                spread.time,
            )

        return (
            detail(old, "SLD" if order.side == "BOT" else "BOT", old_price),
            detail(new, order.side, (old_price * old.ratio + order.price) / new.ratio),
        )

    async def deliver_leg(self, trade: ibi.Trade, fill: ibi.Fill) -> None:
        """Deliver an explicit BAG leg after the aggregate without moving the ledger."""
        self.wrapper.lastTime = fill.time
        self.wrapper.execDetails(-1, fill.contract, fill.execution)
        await settle_events()

    async def commission(self, trade: ibi.Trade, fill: ibi.Fill) -> None:
        """Deliver a delayed commission without changing broker quantity."""
        report = ibi.CommissionReport(
            execId=fill.execution.execId,
            commission=1.25,
            currency="USD",
            realizedPNL=0,
        )
        fill.commissionReport.execId = report.execId
        fill.commissionReport.commission = report.commission
        fill.commissionReport.currency = report.currency
        fill.commissionReport.realizedPNL = report.realizedPNL
        self.commissionReportEvent.emit(trade, fill, report)
        trade.commissionReportEvent.emit(trade, fill, report)
        await settle_events()


class PositionSignalModel(PandasSignalModel):
    """Emit the supplied calculation dataframe through the standard template."""

    def df(self, data: pd.DataFrame) -> pd.DataFrame:
        """Treat the test's calculated rows as the user's calculation output."""
        return data


def observation(value: int, atr: float = 5) -> pd.DataFrame:
    """Build a single timestamped binary observation with bracket metadata."""
    return pd.DataFrame(
        {"signal": [value], "atr": [atr]},
        index=pd.DatetimeIndex([datetime.now(timezone.utc)]),
    )
