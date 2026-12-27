"""One-shot broker actions, independent of strategy startup and reconciliation."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from functools import partial
from math import isfinite
from uuid import uuid4

import ib_insync as ibi

from ..book import Book
from ..book.live import LiveBookStorage
from ..book.orders import cancellation_error
from ..book.persistence import utc_now
from ..trader import Trader
from .order_events import report_completed_order
from .sync_coordinator import BrokerPositionStatus, verify_broker_position_source
from .sync_routines import OrderSync

log = logging.getLogger(__name__)


def _account(ib: ibi.IB) -> str:
    """Global cancellation is only safe on a dedicated single-account session."""
    accounts = ib.managedAccounts()
    if not ib.isConnected() or len(accounts) != 1 or not accounts[0]:
        raise RuntimeError("Account action requires one connected account")
    account = accounts[0]
    if any(p.account != account for p in ib.positions()) or any(
        t.order.account and t.order.account != account for t in ib.openTrades()
    ):
        raise RuntimeError("Broker positions or orders belong to another account")
    return account


async def _verified_positions(
    ib: ibi.IB, account: str, timeout: float
) -> tuple[ibi.Position, ...]:
    """Require matching position sources after checking all clients' orders."""
    snapshot = await verify_broker_position_source(ib, timeout)
    if snapshot.status is BrokerPositionStatus.SNAPSHOT_DISAGREEMENT:
        # A fill can reach the subscription during the first request.
        snapshot = await verify_broker_position_source(ib, timeout)
    if _account(ib) != account or any(p.account != account for p in snapshot.positions):
        raise RuntimeError("Broker account changed during verification")
    if ib.openTrades():
        raise RuntimeError("Broker still reports open orders")
    if snapshot.status is not BrokerPositionStatus.MATCH:
        raise RuntimeError("Unable to verify broker positions")
    return tuple(p for p in snapshot.positions if p.position)


async def verify_flat(ib: ibi.IB, timeout: float) -> str:
    """Verify a cleared account before archiving or allowing a normal restart.

    Returns:
        The verified single account.

    Raises:
        RuntimeError: If either positions or open orders cannot be verified empty.
    """
    account = _account(ib)
    if await asyncio.wait_for(ib.reqAllOpenOrdersAsync(), timeout):
        raise RuntimeError("Account still has open broker orders")
    if await _verified_positions(ib, account, timeout) or ib.positions():
        raise RuntimeError("Broker account still has positions")
    return account


class Reset:
    """Cancel all orders and close the broker net without running a strategy.

    Keep the broker Trades through final verification and subsequent accounting.
    A failure raises and never starts a supervised workload or retries a
    submission of uncertain outcome.
    """

    def __init__(self, ib: ibi.IB, timeout: float) -> None:
        self.ib = ib
        self.timeout = timeout
        self.account = _account(ib)
        self.trader = Trader(ib)
        self.original = tuple(ib.openTrades())
        self.liquidations: list[tuple[ibi.Trade, datetime]] = []
        self._competing_fills: set[int] = set()

    async def run(self) -> None:
        """Submit all closes before waiting for any fill, then verify both sides."""
        log.warning(
            "Reset requested. Cancelling all orders and closing broker positions."
        )
        try:
            self.ib.reqGlobalCancel()
        except Exception:
            log.exception(
                "Global cancellation failed. Continuing with connected broker positions."
            )
        snapshot = await verify_broker_position_source(self.ib, self.timeout)
        positions = snapshot.positions
        if snapshot.status is BrokerPositionStatus.REQUEST_UNAVAILABLE:
            log.warning(
                "Using the connected session's positions for emergency liquidation."
            )
            positions = tuple(self.ib.positions())

        self.ib.execDetailsEvent += self.onExecDetailsEvent
        try:
            await self._close_positions(positions)
            remaining = await self._confirm()
        finally:
            self.ib.execDetailsEvent -= self.onExecDetailsEvent

        if remaining:
            # One more pass can close newly discovered holdings or exposure
            # from an execution racing cancellation. Never repeat an old close
            # just because the original quantity is still visible.
            sent = {trade.contract.conId for trade, _ in self.liquidations}
            residuals = tuple(
                p
                for p in remaining
                if p.contract.conId not in sent
                or p.contract.conId in self._competing_fills
            )
            if residuals:
                log.warning("Closing verified residual broker positions.")
                await self._close_positions(residuals)
                remaining = await self._confirm()
        if remaining or self.ib.positions():
            raise RuntimeError(f"Reset left open broker positions: {remaining}")

    def onExecDetailsEvent(self, trade: ibi.Trade, fill: ibi.Fill) -> None:
        """Track real competing executions after the initial sizing request."""
        if all(trade is not close for close, _ in self.liquidations):
            self._competing_fills.add(fill.contract.conId)

    async def _close_positions(self, positions: tuple[ibi.Position, ...]) -> None:
        if _account(self.ib) != self.account or any(
            p.account != self.account for p in positions
        ):
            raise RuntimeError("Broker account changed during reset")
        # A position update during a request can repeat a conId. Use the last
        # broker net, never the sum of successive observations.
        latest = {p.contract.conId: p for p in positions}
        results = await asyncio.gather(
            *(self._close(p) for p in latest.values() if p.position),
            return_exceptions=True,
        )
        failures = [r for r in results if isinstance(r, Exception)]
        if failures:
            for exc in failures:
                log.critical("Reset submission failed: %s", exc)
            await self._wait_for_orders()
            raise RuntimeError(
                f"Reset could not submit {len(failures)} close(s)"
            ) from failures[0]

    async def _close(self, position: ibi.Position) -> None:
        contract, quantity = position.contract, position.position
        if (
            not contract.conId
            or isinstance(contract, ibi.Bag)
            or not isfinite(quantity)
        ):
            raise ValueError(f"Invalid broker position for reset: {position}")
        if not contract.exchange:
            # IB position reports can omit the exchange, especially on futures.
            # Qualify the exact holding, independently of any strategy universe.
            matches = await asyncio.wait_for(
                self.ib.qualifyContractsAsync(ibi.Contract(conId=contract.conId)),
                self.timeout,
            )
            if (
                len(matches) != 1
                or matches[0].conId != contract.conId
                or not matches[0].exchange
            ):
                raise RuntimeError(f"Cannot route close for conId={contract.conId}")
            contract = matches[0]
            quantity = self.trader.position_for_contract(contract)
            self._competing_fills.discard(contract.conId)
            if not quantity:
                return
        order = ibi.MarketOrder(
            "BUY" if quantity < 0 else "SELL",
            abs(quantity),
            account=self.account,
            tif="DAY",
            outsideRth=True,
            orderRef=uuid4().hex,
        )
        submitted = utc_now()
        trade = self.trader.trade(contract, order)
        self.liquidations.append((trade, submitted))

    async def _wait_for_orders(self) -> None:
        trades = [*self.original, *(t for t, _ in self.liquidations)]
        deadline = asyncio.get_running_loop().time() + self.timeout
        while any(not t.isDone() for t in trades) and self.ib.isConnected():
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            await asyncio.sleep(min(0.05, remaining))

    async def _confirm(self) -> tuple[ibi.Position, ...]:
        await self._wait_for_orders()
        for trade, _ in self.liquidations:
            if trade.orderStatus.status != ibi.OrderStatus.Filled:
                raise RuntimeError(
                    f"Reset close did not fill: orderId={trade.order.orderId} "
                    f"status={trade.orderStatus.status}"
                )
        orders = await asyncio.wait_for(self.ib.reqAllOpenOrdersAsync(), self.timeout)
        if orders:
            # All our closes have finished. A second global cancel can now
            # reach working orders outside the initial client cache.
            if _account(self.ib) != self.account:
                raise RuntimeError("Broker account changed during reset")
            self.original += tuple(orders)
            self.ib.reqGlobalCancel()
            await self._wait_for_orders()
            if await asyncio.wait_for(self.ib.reqAllOpenOrdersAsync(), self.timeout):
                raise RuntimeError(
                    "Broker still reports open orders after cancellation"
                )
        unresolved = [
            (t.order.orderId, t.orderStatus.status)
            for t in self.original
            if not t.isDone() or cancellation_error(t)
        ]
        if unresolved:
            raise RuntimeError(f"Unconfirmed reset orders: {unresolved}")
        return await _verified_positions(self.ib, self.account, self.timeout)

    async def reconcile(self, book: Book) -> None:
        """Recover known orders without invoking bracket, adjustment or roll owners."""
        book.publish_identity(account=self.account)
        for trade in self.original:
            info = book.orders.match_trade(trade)
            if info is not None:
                book.request_cancellation(info.trade)
            elif trade.fills or trade.orderStatus.filled:
                raise ValueError(
                    f"Unattributed execution on orderId={trade.order.orderId}"
                )
        sync = OrderSync(self.ib, book, self.account).run()
        if sync.unresolved:
            completed = await asyncio.wait_for(
                self.ib.reqCompletedOrdersAsync(False), self.timeout
            )
            sync.resolve_completed_trades(completed)
        if sync.terminal_gaps:
            history = await asyncio.wait_for(self.ib.reqExecutionsAsync(), self.timeout)
            sync = OrderSync(self.ib, book, self.account, history=history).run()
        if sync.is_error:
            raise ValueError("Unresolved order or execution history")
        for info in book.orders.query():
            if info.pending_partial_entry:
                book.finalize_partial_entry(info, lambda: None)
        marks = {
            item.contract.conId: item.marketPrice
            for item in self.ib.portfolio(self.account)
            if isfinite(item.marketPrice)
        }
        for ticker in self.ib.tickers():
            if ticker.contract and isfinite(price := ticker.marketPrice()):
                marks[ticker.contract.conId] = price
        book.account_reset(self.liquidations, marks)


async def execute_reset(ib: ibi.IB, storage: LiveBookStorage, timeout: float) -> None:
    """Liquidate and verify before attempting any database access.

    A verified liquidation remains successful if accounting fails. In that case
    ordinary startup stays blocked until the operator explicitly uses --zero.
    """
    reset = Reset(ib, timeout)
    try:
        first_attempt = storage.begin_action()
    except Exception:
        first_attempt = False
        log.exception("Cannot create local restart guard. Continuing liquidation.")
    try:
        await reset.run()
        log.warning("Reset verified flat broker positions and no open orders.")
        accounted = first_attempt and await _account_reset(reset, storage)
        # Other clients' orders are not kept in sync while we wait for
        # history and disk writes. Request them again before releasing the guard.
        if await verify_flat(ib, timeout) != reset.account:
            raise RuntimeError("Broker account changed during reset accounting")
    except BaseException:
        log.critical("Reset unverified. Check broker positions and orders immediately.")
        await _block_restart(storage)
        raise
    if accounted:
        storage.guard.unlink()
        log.warning("Reset accounting complete. Exiting without starting a strategy.")
    else:
        log.critical(
            "Broker flat, reset accounting incomplete. Check the account offline and use --zero before trading."
        )
        await _block_restart(storage)


async def _account_reset(reset: Reset, storage: LiveBookStorage) -> bool:
    try:
        book = await asyncio.to_thread(storage.open, for_reset=True)
        try:
            book.on_order_eviction(partial(report_completed_order, book))
            await reset.reconcile(book)
        finally:
            await book.close()
    except Exception:
        log.exception("Could not reconcile or persist reset executions.")
        return False
    return True


async def _block_restart(storage: LiveBookStorage) -> None:
    try:
        await asyncio.to_thread(storage.block_restart)
    except Exception:
        log.exception(
            "Cannot block restart in MongoDB. Use --zero before trading on any host."
        )
        if not storage.guard.is_file():
            raise RuntimeError(
                "No restart guard could be saved. Do not trade before --zero."
            )
