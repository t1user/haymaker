"""Order rebinding and aggregate position checks used during Controller sync."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import replace
from typing import Self

import ib_insync as ibi

from haymaker.book import Book, OrderInfo
from haymaker.book.orders import execution_totals
from haymaker.components.messages import StandardOrderRole
from haymaker.misc import fill_matches_trade

log = logging.getLogger(__name__)


class OrderSync:
    """Compare resident orders with one snapshot of broker session evidence."""

    def __init__(self, ib: ibi.IB, book: Book, account: str | None = None) -> None:
        self.book = book
        self._ib = ib
        self.sparse: list[ibi.Trade] = []
        self.account = account
        self.unknown: list[ibi.Trade] = []
        self.done: list[ibi.Trade] = []
        self.unresolved: list[ibi.Trade] = []
        self.recovered_fills = False
        self.terminal_gaps: list[str] = []
        self.open_ids: set[int] = set()
        self._session: dict[int, ibi.Trade] = {}
        self._fills: dict[int, list[ibi.Fill]] = defaultdict(list)
        self._expected: dict[int, float] = defaultdict(float)
        self._open: list[ibi.Trade] = []
        for trade in ib.openTrades():
            info = self._observe(trade)
            if info is None or info.role == StandardOrderRole.UNKNOWN:
                self.unknown.append(trade)
            else:
                if info.execution_resolution:
                    raise ValueError("Previously resolved order is still working")
                self._open.append(trade)
            if info is not None:
                self.open_ids.add(info.orderId)
        for trade in ib.trades():
            if self._omitted_client(trade):
                self.sparse.append(trade)
                continue
            info = self._observe(trade)
            if info is not None:
                self._session[info.orderId] = trade
        for fill in ib.fills():
            execution = fill.execution
            candidate = book.orders.by_perm_id(execution.permId)
            if candidate is None:
                candidate = book.orders.by_id(execution.orderId)
            if candidate is not None and fill_matches_trade(candidate.trade, fill):
                self._check_account(execution.acctNumber)
                self._fills[candidate.orderId].append(fill)

    def _omitted_client(self, trade: ibi.Trade) -> OrderInfo | None:
        order = trade.order
        if not trade.isDone() or order.orderId or order.clientId or not order.permId:
            return None
        info = self.book.orders.by_perm_id(order.permId)
        return info if info and info.clientId else None

    def _completed(self, trade: ibi.Trade) -> ibi.Trade:
        info = self._omitted_client(trade)
        if not info:
            return trade
        if self._ib.client.clientId != info.clientId:
            raise ValueError("Completed order conflicts with configured clientId")
        self._check_account(info.trade.order.account)
        # Keep the original wrapper cache and execution IDs intact.
        return replace(trade, order=replace(trade.order, clientId=info.clientId))

    def verify_cached_history(self, completed: list[ibi.Trade]) -> None:
        """Verify sparse cache entries against this cycle's explicit history."""
        verified = set()
        for trade in completed:
            if trade.isDone() and self._observe(self._completed(trade)):
                verified.add(trade.order.permId)
        for cached in self.sparse:
            if cached.order.permId not in verified:
                raise ValueError("Unverified cached completed order")
            terminal = self._completed(cached)
            info = self._observe(terminal)
            if info is None:
                raise ValueError("Cached completed order lost its identity")
            self._session[info.orderId] = terminal
        self.sparse.clear()

    def _check_account(self, account: str) -> None:
        if account:
            if self.account and account != self.account:
                raise ValueError("Conflicting account in broker order history")
            self.account = account

    def _observe(self, trade: ibi.Trade) -> OrderInfo | None:
        info = self.book.orders.match_trade(trade)
        if info is not None:
            self._check_account(trade.order.account)
            key = info.orderId
            observed = info.observe_trade(trade)
            self._expected[key] = max(self._expected[key], observed)
            if trade is not info.trade:
                self._fills[key].extend(trade.fills)
        return info

    def run(self) -> Self:
        """Rebind verified Trades and account only resident executions."""
        if self.sparse:
            raise ValueError("Unverified cached completed order")
        self.book.compare_session()
        for info in self.book.orders.query():
            self._observe(info.trade)
            if info.trade.isDone():
                self.book.rebind_trade(info.trade, during_sync=True)
        for trade in self._open:
            self._rebind(trade)
        self.handle_inactive_trades()
        self.recover_terminal_orders()
        self.book.session_compared()
        return self

    def handle_inactive_trades(self) -> None:
        """Keep missing orders unresolved until terminal evidence arrives."""
        for info in self.book.orders.query():
            if info.orderId in self.open_ids or info.terminal:
                continue
            current = self._session.get(info.orderId)
            if current is not None and current.isDone():
                self._bind_terminal(info, current)
            else:
                self.unresolved.append(info.trade)

    def _rebind(self, trade: ibi.Trade) -> None:
        info = self.book.orders.match_trade(trade)
        if info is None:
            raise ValueError("Broker Trade lost its Book identity")
        if trade is not info.trade:
            self._fills[info.orderId].extend(info.trade.fills)
        self.book.rebind_trade(trade, during_sync=True)

    def _bind_terminal(self, info: OrderInfo, terminal: ibi.Trade) -> None:
        if self.book.orders.match_trade(terminal) is not info:
            raise ValueError("Terminal Trade lost its Book identity")
        self._rebind(terminal)
        self.done.append(terminal)

    def resolve_completed_trades(self, completed: list[ibi.Trade]) -> None:
        """Validate completed orders before binding any replacement Trade."""
        self.book.compare_session()
        known = {}
        for trade in completed:
            trade = self._completed(trade)
            if trade.isDone() and (info := self._observe(trade)) is not None:
                known[info.orderId] = trade
        for trade in tuple(self.unresolved):
            info = self.book.orders.match_trade(trade)
            if info is None:
                raise ValueError("Unresolved Trade lost its Book identity")
            terminal = known.get(info.orderId)
            if terminal is not None:
                self._bind_terminal(info, terminal)
                self.unresolved.remove(trade)
        self.recover_terminal_orders()
        self.book.session_compared()

    def recover_terminal_orders(self) -> None:
        """Keep the highest verified expectation even across status regressions."""
        self.terminal_gaps.clear()
        for info in self.book.orders.query():
            key = info.orderId
            fills = self._fills[key]
            for fill in (*info.trade.fills, *fills):
                if fill_matches_trade(info.trade, fill):
                    self._check_account(fill.execution.acctNumber)
            expected = max(info.observed_quantity(info.trade), self._expected[key])
            if expected > info.required_quantity:
                info.required_quantity = expected
                self.book.save_order(info)
            received = len(info.fills)
            self.book.recover_terminal_executions(info, fills)
            if len(info.fills) > received:
                self.recovered_fills = True
            if info.execution_gap():
                quantity, _ = execution_totals(info.report_trade())
                self.terminal_gaps.append(
                    f"Order execution evidence incomplete: orderId={key} "
                    f"permId={info.permId} expected={info.required_quantity} normalized={quantity}"
                )
            elif info.discrepancy and (info.trade.isDone() or key in self.open_ids):
                info.discrepancy = None
                self.book.save_order(info)

    @property
    def is_error(self) -> bool:
        return bool(self.unknown or self.unresolved or self.terminal_gaps)


class PositionSync:
    """Compare one fresh broker snapshot with fill-accounted Book quantity."""

    def __init__(self, positions: Iterable[ibi.Position], book: Book) -> None:
        self.positions = tuple(positions)
        self.book = book
        self.broker_positions: dict[ibi.Contract, float] = {}
        self.errors: dict[ibi.Contract, float] = {}
        self.verify_positions().report()

    def verify_positions(self) -> Self:
        self.broker_positions.clear()
        for position in self.positions:
            contract = position.contract
            self.broker_positions[contract] = (
                self.broker_positions.get(contract, 0.0) + position.position
            )
        logical = self.book.positions.by_contract()
        self.errors = {
            contract: logical.get(contract, 0.0)
            - self.broker_positions.get(contract, 0.0)
            for contract in set(self.broker_positions) | set(logical)
            if logical.get(contract, 0.0) != self.broker_positions.get(contract, 0.0)
        }
        return self

    def report(self) -> Self:
        if self.errors:
            log.debug(
                "Failed to match Book positions to broker: %s",
                {
                    contract.localSymbol or contract.symbol: difference
                    for contract, difference in self.errors.items()
                },
            )
        else:
            log.debug("Positions sync OK.")
        return self

    @property
    def is_ok(self) -> bool:
        return not self.errors

    @property
    def is_error(self) -> bool:
        return bool(self.errors)
