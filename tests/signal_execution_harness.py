"""Independent broker boundary for full signal execution component pipelines.

The broker owns its own fill ledger. Tests drive IB events, never Book's
projection methods, and use the real Trader and Controller.
"""

from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone

import ib_insync as ibi
import pandas as pd

from haymaker.components import PandasSignalModel


async def settle_events() -> None:
    """Let eventkit coroutines and deferred convergence finish locally."""
    for _ in range(8):
        await asyncio.sleep(0)


class PositionBroker(ibi.IB):
    """Simulate submission, fills and OCA at the IB boundary, without sockets."""

    def __init__(self) -> None:
        super().__init__()
        self.submitted: list[ibi.Trade] = []
        self.delay_submissions = False
        self.acknowledgements: list[ibi.Trade] = []
        self.delay_cancellations = False
        self.cancellations: list[ibi.Trade] = []
        self.references: list[str] = []
        self.quantities: dict[ibi.Contract, float] = {}
        self._execution_number = 0
        self.position_requests = 0
        self.history_requests = 0
        self.contracts: dict[int, ibi.Contract] = {}

    def managedAccounts(self) -> list[str]:
        return ["test"]

    def register_contracts(self, *contracts: ibi.Contract) -> None:
        """Supply qualified combo-leg identities to the independent broker ledger."""
        self.contracts.update((contract.conId, contract) for contract in contracts)

    def placeOrder(self, contract: ibi.Contract, order: ibi.Order) -> ibi.Trade:
        """Register a local pending order before any broker callback."""
        self.references.append(order.orderRef)
        order.orderId = len(self.submitted) + 1
        order.permId = 0
        trade = ibi.Trade(
            contract=contract,
            order=order,
            orderStatus=ibi.OrderStatus(
                orderId=order.orderId,
                status=ibi.OrderStatus.PendingSubmit,
                remaining=order.totalQuantity,
            ),
        )
        self.submitted.append(trade)
        self.newOrderEvent.emit(trade)
        if not self.delay_submissions:
            asyncio.get_running_loop().call_soon(self._acknowledge_pending, trade)
        return trade

    def _acknowledge_pending(self, trade: ibi.Trade) -> None:
        if trade.orderStatus.status == ibi.OrderStatus.PendingSubmit:
            self.acknowledge(trade)

    @staticmethod
    def _assign_perm_id(trade: ibi.Trade) -> None:
        if not trade.order.permId:
            trade.order.permId = 1000 + trade.order.orderId
        trade.orderStatus.permId = trade.order.permId

    def acknowledge(self, trade: ibi.Trade, status: str = "Submitted") -> None:
        if trade.isDone():
            return
        self._assign_perm_id(trade)
        self.acknowledgements.append(trade)
        trade.orderStatus.status = status
        self.orderStatusEvent.emit(trade)
        trade.statusEvent.emit(trade)

    def reject(self, trade: ibi.Trade) -> None:
        trade.log.append(
            ibi.TradeLogEntry(
                time=datetime.now(timezone.utc),
                status="Cancelled",
                errorCode=201,
                message="rejected",
            )
        )
        self.confirm_cancel(trade)

    def cancelOrder(
        self, order: ibi.Order, manualCancelOrderTime: str = ""
    ) -> ibi.Trade | None:
        """Emit IB's local cancellation events before any broker confirmation."""
        trade = next(t for t in self.submitted if t.order is order)
        if not trade.isDone():
            self.cancellations.append(trade)
            status = trade.orderStatus.status
            local = status == ibi.OrderStatus.Inactive or (
                status == ibi.OrderStatus.PendingSubmit and not order.transmit
            )
            trade.orderStatus.status = (
                ibi.OrderStatus.Cancelled if local else ibi.OrderStatus.PendingCancel
            )
            trade.cancelEvent.emit(trade)
            trade.statusEvent.emit(trade)
            self.cancelOrderEvent.emit(trade)
            self.orderStatusEvent.emit(trade)
            if local:
                trade.cancelledEvent.emit(trade)
            elif not self.delay_cancellations:
                self.confirm_cancel(trade)
        return trade

    def confirm_cancel(self, trade: ibi.Trade) -> None:
        trade.orderStatus.status = ibi.OrderStatus.Cancelled
        self.orderStatusEvent.emit(trade)
        trade.statusEvent.emit(trade)
        trade.cancelledEvent.emit(trade)

    def openTrades(self) -> list[ibi.Trade]:
        """Return only currently working broker trades."""
        return [
            trade
            for trade in self.submitted
            if trade.isActive()
            or trade.orderStatus.status == ibi.OrderStatus.PendingCancel
        ]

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
        return broker

    async def fill(
        self,
        trade: ibi.Trade,
        quantity: float | None = None,
        *,
        settle: bool = True,
        notify_events: bool = True,
        defer_status: bool = False,
        price: float = 100,
    ) -> ibi.Fill:
        """Account trades and OCA. Use settle=False to snapshot before deferred work."""
        quantity = trade.remaining() if quantity is None else quantity
        if (
            not trade.isActive()
            and trade.orderStatus.status != ibi.OrderStatus.PendingCancel
        ) or not 0 < quantity <= trade.remaining():
            raise ValueError("Fill must belong to an active order's remainder")
        self._assign_perm_id(trade)
        self._execution_number += 1
        now = datetime.now(timezone.utc)
        side = 1 if trade.order.action == "BUY" else -1
        if isinstance(trade.contract, ibi.Bag):
            for leg in trade.contract.comboLegs:
                contract = self.contracts[leg.conId]
                delta = side * quantity * leg.ratio * (1 if leg.action == "BUY" else -1)
                self.quantities[contract] = self.quantities.get(contract, 0) + delta
        else:
            self.quantities[trade.contract] = (
                self.quantities.get(trade.contract, 0) + side * quantity
            )
        execution = ibi.Execution(
            acctNumber="test",
            execId=f"position-{self._execution_number}",
            orderId=trade.order.orderId,
            permId=trade.order.permId,
            time=now,
            side="BOT" if side > 0 else "SLD",
            shares=quantity,
            price=price,
        )
        fill = ibi.Fill(trade.contract, execution, ibi.CommissionReport(), now)
        trade.fills.append(fill)
        if notify_events:
            # The live wrapper appends the execution before the status update.
            self.execDetailsEvent.emit(trade, fill)
            trade.fillEvent.emit(trade, fill)
            if defer_status:
                await settle_events()
        trade.orderStatus.filled += quantity
        trade.orderStatus.remaining -= quantity
        complete = trade.remaining() == 0
        if complete:
            trade.orderStatus.status = ibi.OrderStatus.Filled
        trade.orderStatus.avgFillPrice = (
            sum(item.execution.shares * item.execution.price for item in trade.fills)
            / trade.orderStatus.filled
        )
        if notify_events:
            self.orderStatusEvent.emit(trade)
            trade.statusEvent.emit(trade)
            if complete:
                trade.filledEvent.emit(trade)
        if complete and trade.order.ocaGroup:
            for other in self.openTrades():
                if other.order.ocaGroup == trade.order.ocaGroup:
                    if notify_events:
                        self.cancelOrder(other.order)
                    else:
                        other.orderStatus.status = ibi.OrderStatus.Cancelled
        if settle:
            await settle_events()
        return fill

    def leg_evidence(
        self, spread: ibi.Fill, old_price: float
    ) -> tuple[ibi.Fill, ibi.Fill]:
        """Describe a booked spread using its two legs without moving the ledger."""
        old, new = spread.contract.comboLegs
        assert (old.action, new.action) == ("SELL", "BUY")
        order = spread.execution

        def detail(leg: ibi.ComboLeg, side: str, price: float) -> ibi.Fill:
            execution = replace(
                order, execId=f"{order.execId}-{leg.conId}", side=side, price=price
            )
            return ibi.Fill(
                self.contracts[leg.conId],
                execution,
                ibi.CommissionReport(),
                spread.time,
            )

        return (
            detail(old, "SLD" if order.side == "BOT" else "BOT", old_price),
            detail(new, order.side, old_price + order.price),
        )

    async def deliver_leg(self, trade: ibi.Trade, fill: ibi.Fill) -> None:
        """Deliver an explicit BAG leg after the aggregate without moving the ledger."""
        trade.fills.append(fill)
        self.execDetailsEvent.emit(trade, fill)
        trade.fillEvent.emit(trade, fill)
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
