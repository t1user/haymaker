"""Independent broker boundary for full signal execution component pipelines.

The broker owns its own fill ledger. Tests drive IB events, never Book's
projection methods, and use the real Trader and Controller.
"""

from __future__ import annotations

import asyncio
from copy import copy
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
    contract: ibi.Contract
    terms: dict[str, str | int | float]
    status: str
    executions: dict[str, _Execution] = field(default_factory=dict)

    @property
    def cancelled(self) -> bool:
        return self.status in (ibi.OrderStatus.Cancelled, ibi.OrderStatus.ApiCancelled)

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

    def broker_order(self) -> ibi.Order:
        order = ibi.Order()
        ibi.util.dataclassUpdate(order, **self.terms)
        order.totalQuantity = self.quantity
        order.permId = (
            0 if self.status == ibi.OrderStatus.PendingSubmit else self.perm_id
        )
        return order


class PositionBroker(ibi.IB):
    """Simulate submission, fills and OCA at the IB boundary, without sockets."""

    def __init__(self) -> None:
        super().__init__()
        self.wrapper.clientId = 0
        self.client.cancelOrder = lambda *args: None
        self.client.placeOrder = lambda *args: None
        self.submitted: list[ibi.Trade] = []
        self.delay_submissions = False
        self.acknowledgements: list[ibi.Trade] = []
        self.delay_cancellations = False
        self.hold_oca = False
        self.cancellations: list[ibi.Trade] = []
        self.references: list[str] = []
        self.quantities: dict[ibi.Contract, float] = {}
        self._orders: dict[int, _Order] = {}
        self._paid: set[str] = set()
        self.completed_orders: list[ibi.Trade] | None = None
        self.execution_history: list[ibi.Fill] | None = None
        self._order_number = 0
        self._execution_number = 0
        self.global_cancels = 0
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
            contract=contract,
            terms={
                key: value
                for key, value in ibi.util.dataclassNonDefaults(order).items()
                if isinstance(value, (str, int, float))
            },
            status=trade.orderStatus.status,
        )
        self._order_number = max(self._order_number, order.orderId)
        self.submitted.append(trade)
        self.cache_trade(trade)

    def cache_trade(self, trade: ibi.Trade) -> None:
        """Expose a Trade to session queries without replaying callbacks."""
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
        """Register a submission or acknowledge a resize on the original Trade."""
        if order.orderId:
            facts = self._orders[order.orderId]
            if (
                facts.cancelled
                or not facts.remaining
                or order.totalQuantity <= facts.filled
            ):
                raise ValueError("Expected a working remainder")
            trade = super().placeOrder(contract, order)
            facts.quantity = order.totalQuantity
            if not self.delay_submissions:
                asyncio.get_running_loop().call_soon(self.acknowledge, trade)
            return trade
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
            trade in self.wrapper.trades.values()
            and self._orders[trade.order.orderId].status
            == ibi.OrderStatus.PendingSubmit
        ):
            self.acknowledge(trade)

    def acknowledge(
        self, trade: ibi.Trade, status: str = "Submitted", *, status_only: bool = False
    ) -> None:
        order_id = trade.order.orderId
        facts = self._orders[order_id]
        if facts.cancelled or not facts.remaining:
            return
        facts.status = status
        if not status_only:
            self.wrapper.openOrder(
                order_id,
                trade.contract,
                facts.broker_order(),
                ibi.OrderState(status=status),
            )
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

    def reject(self, trade: ibi.Trade, code: int = 201) -> None:
        """Refuse transmission and let the installed wrapper deliver the events."""
        self._orders[trade.order.orderId].status = ibi.OrderStatus.Cancelled
        self.wrapper.lastTime = datetime.now(timezone.utc)
        self.wrapper.error(trade.order.orderId, code, "rejected", "")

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
        facts = self._orders[order.orderId]
        if facts.remaining and not facts.cancelled:
            facts.status = trade.orderStatus.status
        if not trade.isDone() and not self.delay_cancellations:
            asyncio.get_running_loop().call_soon(self.confirm_cancel, trade)
        return trade

    def confirm_cancel(self, trade: ibi.Trade) -> None:
        """Publish a cancellation, including an unsolicited broker outcome."""
        order = self._orders[trade.order.orderId]
        if order.remaining and not trade.isDone():
            order.status = ibi.OrderStatus.Cancelled
            self._status(trade, ibi.OrderStatus.Cancelled)

    def record_trade(self, order_id: int) -> ibi.Trade:
        """Build detached evidence using the submitted terms and broker outcome."""
        order = self._orders[order_id]
        terms = order.broker_order()
        status = ibi.OrderStatus(orderId=order_id, status=order.status)
        if order.status not in ibi.OrderStatus.DoneStates and terms.permId:
            status.permId = terms.permId
            status.filled = order.filled
            status.remaining = order.remaining
            status.avgFillPrice = order.average
        return ibi.Trade(order.contract, terms, status)

    def execution_records(self) -> list[ibi.Fill]:
        """Build fresh economic records independently of the wrapper cache."""
        return [
            self._fill_record(key, exec_id, item)
            for key, order in self._orders.items()
            for exec_id, item in order.executions.items()
        ]

    async def reqCompletedOrdersAsync(self, apiOnly: bool) -> list[ibi.Trade]:
        """Let the installed wrapper create and cache completed Trades."""
        result = self.wrapper.startReq("completedOrders")
        if self.completed_orders is None:
            for facts in self._orders.values():
                if facts.status not in ibi.OrderStatus.DoneStates:
                    continue
                # Decoder.completedOrder supplies filledQuantity and permId on
                # the Order. The message omits the API order and client IDs.
                order = facts.broker_order()
                order.orderId = order.clientId = 0
                order.filledQuantity = facts.filled
                self.wrapper.completedOrder(
                    facts.contract, order, ibi.OrderState(status=facts.status)
                )
        else:
            for row in self.completed_orders:
                self.wrapper.completedOrder(
                    row.contract,
                    copy(row.order),
                    ibi.OrderState(status=row.orderStatus.status),
                )
        self.wrapper.completedOrdersEnd()
        return await result

    async def reqExecutionsAsync(self, execFilter=None) -> list[ibi.Fill]:
        """Use the disconnected wrapper to cache history without live callbacks."""
        self.history_requests += 1
        rows = self.execution_history
        if rows is None:
            rows = self.execution_records()
        request = self.history_requests
        result = self.wrapper.startReq(request)
        for row in rows:
            self.wrapper.execDetails(request, row.contract, replace(row.execution))
            if row.commissionReport.execId:
                self.wrapper.commissionReport(replace(row.commissionReport))
        self.wrapper.execDetailsEnd(request)
        return await result

    def reqGlobalCancel(self) -> None:
        """Request cancellation of all visible working orders, retaining pending ones."""
        self.global_cancels += 1
        for trade in self.openTrades():
            self.cancelOrder(trade.order)

    async def reqAllOpenOrdersAsync(self) -> list[ibi.Trade]:
        """Report working orders from the synthetic session."""
        return self.openTrades()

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

    def set_cached_trades(self, trades: list[ibi.Trade]) -> None:
        """Choose the visible working and terminal Trades independently of sends."""
        self.wrapper.trades.clear()
        self.wrapper.permId2Trade.clear()
        for trade in trades:
            self.cache_trade(trade)

    def reconnect(self, *, cached_fills: list[ibi.Fill] | None = None) -> None:
        """Rebuild the client cache over the running broker without event replay."""
        self.wrapper.fills.clear()
        # Submission history counts sends even when the new client sees no Trade.
        self.submitted = [self.record_trade(key) for key in self._orders]
        self.set_cached_trades([t for t in self.submitted if not t.isDone()])
        for fill in self.execution_records() if cached_fills is None else cached_fills:
            if fill.execution.execId in self.wrapper.fills:
                continue
            if cached_fills is not None:
                # The wrapper updates reports in place. Keep the prior session's
                # report separate when a scenario supplies its own history.
                fill = fill._replace(commissionReport=replace(fill.commissionReport))
            self.wrapper.fills[fill.execution.execId] = fill
            owner = self.wrapper.permId2Trade.get(fill.execution.permId)
            if owner:
                owner.fills.append(fill)

    def restarted(
        self, *, cached_fills: list[ibi.Fill] | None = None
    ) -> PositionBroker:
        """Create a fresh IB client over retained order and position facts."""
        broker = PositionBroker()
        broker._orders = {
            key: replace(order, executions=order.executions.copy())
            for key, order in self._orders.items()
        }
        broker._paid = self._paid.copy()
        broker._order_number = self._order_number
        broker._execution_number = self._execution_number
        broker.contracts = self.contracts.copy()
        broker.quantities = self.quantities.copy()
        broker.reconnect(cached_fills=cached_fills)
        return broker

    def offline_fill(
        self, trade: ibi.Trade, quantity: float | None = None, *, price: float = 100
    ) -> ibi.Fill:
        """Execute while disconnected. Neither the old Trade nor its cache changes."""
        item = self._book_fill(trade, quantity, price=price)
        if not self._orders[trade.order.orderId].remaining and not self.hold_oca:
            self.apply_oca(trade)
        return item

    def offline_cancel(self, trade: ibi.Trade, status: str = "Cancelled") -> None:
        order = self._orders[trade.order.orderId]
        if order.remaining:
            order.status = status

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
            return self._fill_record(trade.order.orderId, exec_id, previous)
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
        if not order.remaining:
            order.status = ibi.OrderStatus.Filled
        elif order.status == ibi.OrderStatus.PendingSubmit:
            order.status = ibi.OrderStatus.Submitted
        for contract, delta in changes:
            self.quantities[contract] = self.quantities.get(contract, 0) + delta
        return self._fill_record(trade.order.orderId, exec_id, item)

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
        self._status(trade, order.status)
        if not order.remaining and not self.hold_oca:
            for sibling in self.apply_oca(trade):
                self.deliver_oca(sibling)

    def apply_oca(
        self, winner: ibi.Trade, *, remaining: dict[int, float] | None = None
    ) -> list[ibi.Trade]:
        """Apply a broker outcome without notifying the client.

        For a partial fill of type 2 or 3, supply the remaining quantity
        by working sibling order ID. Zero cancels the sibling.
        """
        source = self._orders[winner.order.orderId]
        group = source.terms.get("ocaGroup")
        kind = source.terms.get("ocaType")
        if not group or not source.filled:
            return []
        siblings = {}
        for sibling in self.submitted:
            order_id = sibling.order.orderId
            order = self._orders[order_id]
            if (
                order is source
                or order.terms.get("ocaGroup") != group
                or order.cancelled
                or not order.remaining
            ):
                continue
            siblings[order_id] = sibling
        if not siblings:
            return []
        if kind == 1 or not source.remaining:
            remaining = dict.fromkeys(siblings, 0.0)
        elif kind not in (2, 3):
            raise ValueError("Unknown OCA type")
        elif remaining is None or remaining.keys() != siblings.keys():
            raise ValueError("Specify the remaining quantity for each OCA sibling")
        if any(
            not 0 <= size <= self._orders[key].remaining
            for key, size in remaining.items()
        ):
            raise ValueError("OCA outcome exceeds the working remainder or is negative")
        for key, size in remaining.items():
            order = self._orders[key]
            if size:
                order.quantity = order.filled + size
            else:
                order.status = ibi.OrderStatus.Cancelled
        return list(siblings.values())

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
        price: float = 100,
    ) -> ibi.Fill:
        """Deliver execution then status. Use settle=False before deferred work."""
        fill = self.execute(trade, quantity, price=price)
        self.report_status(trade)
        if settle:
            await settle_events()
        return fill

    def _fill_record(self, order_id: int, exec_id: str, item: _Execution) -> ibi.Fill:
        order = self._orders[order_id]
        execution = ibi.Execution(
            acctNumber="test",
            execId=exec_id,
            orderId=order_id,
            permId=order.perm_id,
            time=item.time,
            side="BOT" if order.side > 0 else "SLD",
            shares=item.quantity,
            price=item.price,
            cumQty=item.cumulative,
            avgPrice=item.average,
        )
        report = self._fee(exec_id) if exec_id in self._paid else ibi.CommissionReport()
        return ibi.Fill(order.contract, execution, report, item.time)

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

    @staticmethod
    def _fee(exec_id: str) -> ibi.CommissionReport:
        return ibi.CommissionReport(
            execId=exec_id, commission=1.25, currency="USD", realizedPNL=0
        )

    def offline_commission(self, fill: ibi.Fill) -> None:
        """Include a fee in later history without notifying the old client."""
        self._paid.add(fill.execution.execId)

    async def commission(self, fill: ibi.Fill) -> None:
        """Let the wrapper find the cached Fill and any associated Trade."""
        self.offline_commission(fill)
        self.wrapper.commissionReport(self._fee(fill.execution.execId))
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
