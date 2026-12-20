"""Order rebinding and aggregate position checks used during Controller sync."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable
from itertools import chain
from typing import Self

import ib_insync as ibi

from haymaker.book import Book, OrderInfo
from haymaker.components.messages import StandardOrderRole
from haymaker.misc import fill_matches_trade

from .order_events import bind_status

log = logging.getLogger(__name__)


class OrderSync:
    """Compare resident orders with one snapshot of broker session evidence."""

    def __init__(
        self,
        ib: ibi.IB,
        book: Book,
        account: str | None = None,
        *,
        history: Iterable[ibi.Fill] = (),
    ) -> None:
        self.book = book
        self.account = account
        self.unknown: list[ibi.Trade] = []
        self.done: list[ibi.Trade] = []
        self.unresolved: list[ibi.Trade] = []
        self.recovered_fills = False
        self.terminal_gaps: list[str] = []
        self.open_ids: set[int] = set()
        self._session: dict[int, ibi.Trade] = {}
        self._fills: dict[int, list[ibi.Fill]] = defaultdict(list)
        self._observed_quantities: dict[int, list[float]] = defaultdict(list)
        self._open: list[tuple[OrderInfo, ibi.Trade]] = []
        for trade in ib.openTrades():
            info = self._observe(trade)
            if info is None or info.role == StandardOrderRole.UNKNOWN:
                self.unknown.append(trade)
            else:
                if info.execution_resolution:
                    raise ValueError("Previously resolved order is still working")
                self._open.append((info, trade))
            if info is not None:
                self.open_ids.add(info.orderId)
        for trade in ib.trades():
            info = self._observe(trade)
            if info is not None:
                self._session[info.orderId] = trade
        for fill in chain(ib.fills(), history):
            execution = fill.execution
            candidate = book.orders.by_perm_id(execution.permId)
            if candidate is None:
                candidate = book.orders.by_id(execution.orderId)
            if candidate is not None and fill_matches_trade(
                candidate.trade,
                fill,
                accepted_perm_id=candidate.permId,
                accepted_order_id=candidate.orderId,
            ):
                self._check_account(execution.acctNumber)
                self._fills[candidate.orderId].append(fill)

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
            if observed > info.required_quantity:
                self._observed_quantities[key].append(observed)
            if trade is not info.trade:
                self._fills[key].extend(trade.fills)
        return info

    def run(self) -> Self:
        """Rebind verified Trades and account only resident executions."""
        self.book.compare_session()
        for info in self.book.orders.query():
            # A saved active Trade can still show the pre-amendment size.
            # Validate the working instruction against the session above.
            self.book.orders.match_trade(info.trade)
            self._check_account(info.trade.order.account)
            if info.trade.isDone():
                self._rebind(info, info.trade)
        for info, trade in self._open:
            self._rebind(info, trade)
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
            if not info.terminal:
                self.unresolved.append(info.trade)

    def _rebind(self, info: OrderInfo, trade: ibi.Trade) -> None:
        if trade is not info.trade:
            self._fills[info.orderId].extend(info.trade.fills)
        bind_status(self.book, info, trade, during_sync=True)

    def _bind_terminal(self, info: OrderInfo, terminal: ibi.Trade) -> None:
        self._rebind(info, terminal)
        if info.terminal:
            self.done.append(terminal)

    def resolve_completed_trades(self, completed: list[ibi.Trade]) -> None:
        """Validate completed orders before binding any replacement Trade."""
        self.book.compare_session()
        known = {}
        for trade in completed:
            if trade.isDone() and (info := self._observe(trade)) is not None:
                known[info.orderId] = trade
        for trade in tuple(self.unresolved):
            info = self.book.orders.match_trade(trade)
            if info is None:
                raise ValueError("Unresolved Trade lost its Book identity")
            terminal = known.get(info.orderId)
            if terminal is not None:
                self._bind_terminal(info, terminal)
                if info.terminal:
                    self.unresolved.remove(trade)
        self.recover_terminal_orders()
        self.book.session_compared()

    def recover_terminal_orders(self) -> None:
        """Keep the highest verified expectation even across status regressions."""
        self.terminal_gaps.clear()
        for info in self.book.orders.query():
            key = info.orderId
            fills = self._fills[key]
            for fill in (*info._rebind_candidates, *info.trade.fills, *fills):
                if fill_matches_trade(
                    info.trade,
                    fill,
                    accepted_perm_id=info.permId,
                    accepted_order_id=info.orderId,
                ):
                    self._check_account(fill.execution.acctNumber)
            if info.retain_required_quantity(
                info.recorded_quantity(), *self._observed_quantities.pop(key, ())
            ):
                self.book.save_order(info)
            received = len(info.fills)
            self.book.recover_terminal_executions(info, fills)
            if len(info.fills) > received:
                self.recovered_fills = True
            if info.execution_gap():
                self.terminal_gaps.append(
                    f"Order execution evidence incomplete: orderId={key} "
                    f"permId={info.permId} expected={info.required_quantity} "
                    f"normalized={info.executed_quantity}"
                )
            elif info.discrepancy and (info.terminal or key in self.open_ids):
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
