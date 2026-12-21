"""Order rebinding and aggregate position checks used during Controller sync."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterable
from itertools import chain
from typing import Self

import ib_insync as ibi

from haymaker.book import Book, OrderInfo
from haymaker.book.positions import sum_quantities
from haymaker.components.messages import StandardOrderRole
from haymaker.misc import fill_matches_trade

from .order_events import order_failure

log = logging.getLogger(__name__)


class OrderSync:
    """Compare resident orders with the session Trades and available executions."""

    def __init__(
        self,
        ib: ibi.IB,
        book: Book,
        account: str | None = None,
        *,
        history: Iterable[ibi.Fill] = (),
    ) -> None:
        self.book = book
        self.account = account or ""
        self.unknown: list[ibi.Trade] = []
        self.done: list[ibi.Trade] = []
        self.unresolved: list[ibi.Trade] = []
        self.recovered_fills = False
        self.terminal_gaps: list[str] = []
        self.open_ids: set[int] = set()
        self._fills: dict[int, list[ibi.Fill]] = defaultdict(list)
        self._session = self._collect(ib.trades())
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
                self._fills[candidate.orderId].append(fill)

    def _check_account(self, account: str) -> None:
        if account:
            if self.account and account != self.account:
                raise ValueError("Conflicting account in broker order history")
            self.account = account

    def _collect(
        self, trades: Iterable[ibi.Trade], *, completed: bool = False
    ) -> dict[int, list[ibi.Trade]]:
        """Match every handle before changing any binding."""
        known: dict[int, list[ibi.Trade]] = defaultdict(list)
        for trade in trades:
            working = not trade.isDone()
            if completed and working:
                continue
            info = self.book.orders.match_trade(trade)
            if working or info is not None:
                self._check_account(trade.order.account)
            if working:
                if info is None or info.role == StandardOrderRole.UNKNOWN:
                    self.unknown.append(trade)
                elif info.execution_resolution:
                    raise ValueError("Previously resolved order is still working")
                if info is not None:
                    self.open_ids.add(info.orderId)
                    known[info.orderId].insert(0, trade)
            elif info is not None:
                known[info.orderId].append(trade)
        return known

    def run(self) -> Self:
        """Bind the session handle once and import executions for resident orders."""
        self.book.compare_session()
        for info in self.book.orders.query():
            matches = self._session.get(info.orderId, [])
            current = matches[0] if matches else info.trade
            if all(t is not info.trade for t in matches):
                self.book.orders.match_trade(info.trade)
                self._check_account(info.trade.order.account)
            self._recover(info, current, matches)
        self._finish()
        return self

    def _recover(
        self,
        info: OrderInfo,
        binding: ibi.Trade | None,
        matches: list[ibi.Trade],
    ) -> None:
        was_terminal = info.terminal
        received = len(info.fills)
        fills = self._fills.pop(info.orderId, [])
        # History can add evidence without superseding the live binding.
        required = 0.0
        for other in matches:
            if other is not binding and other is not info.trade:
                required = max(required, info.observe_trade(other))
                fills.extend(other.fills)
        self.book.recover_terminal_executions(
            info,
            fills,
            trade=binding,
            check_account=self._check_account,
            failure=order_failure(info, binding) if binding is not None else None,
        )
        if required and info.retain_required_quantity(required):
            self.book.save_order(info)
        if not was_terminal and info.terminal:
            self.done.append(info.trade)
        if len(info.fills) > received:
            self.recovered_fills = True

    def resolve_completed_trades(self, completed: list[ibi.Trade]) -> None:
        """Import completed history without replacing a working session handle."""
        known = self._collect(completed, completed=True)
        self.book.compare_session()
        for info in self.book.orders.query():
            matches = known.get(info.orderId)
            if matches:
                bind = not info.terminal and info.orderId not in self.open_ids
                self._recover(info, matches[0] if bind else None, matches)
        self._finish()

    def _finish(self) -> None:
        self.unresolved.clear()
        self.terminal_gaps.clear()
        for info in self.book.orders.query():
            key = info.orderId
            if key not in self.open_ids and not info.terminal:
                self.unresolved.append(info.trade)
            if info.execution_gap():
                self.terminal_gaps.append(
                    f"Order execution evidence incomplete: orderId={key} "
                    f"permId={info.permId} expected={info.required_quantity} "
                    f"normalized={info.executed_quantity}"
                )
            elif info.discrepancy and (info.terminal or key in self.open_ids):
                info.discrepancy = None
                self.book.save_order(info)
        self.book.session_compared()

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
            self.broker_positions[contract] = sum_quantities(
                (self.broker_positions.get(contract, 0.0), position.position)
            )
        logical = self.book.positions.by_contract()
        self.errors = {
            contract: sum_quantities(
                (logical.get(contract, 0.0), -self.broker_positions.get(contract, 0.0))
            )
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
