"""Order rebinding and aggregate position checks used during Controller sync."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import replace
from typing import Self

import ib_insync as ibi

from haymaker.book import Book, FillRecord
from haymaker.book.orders import execution_totals
from haymaker.components.messages import StandardOrderRole

log = logging.getLogger(__name__)


class OrderSync:
    """Classify broker and persisted Book order state for one sync pass."""

    def __init__(self, ib: ibi.IB, book: Book) -> None:
        self.ib = ib
        self.book = book
        self.unknown: list[ibi.Trade] = []
        self.inactive: list[ibi.Trade] = []
        self.done: list[ibi.Trade] = []
        self.errors: list[ibi.Trade] = []
        self.unresolved: list[ibi.Trade] = []
        self.recovered_fills: list[tuple[ibi.Trade, ibi.Fill]] = []
        self.recovered_terminal_fills = False
        self.terminal_gaps: list[str] = []
        self._session = self._known_trades(ib.trades())
        self._fills_by_perm_id: dict[int, list[ibi.Fill]] = {}
        self._fills_by_order_id: dict[tuple[int, int], list[ibi.Fill]] = {}
        for fill in ib.fills():
            self._fills_by_perm_id.setdefault(fill.execution.permId, []).append(fill)
            self._fills_by_order_id.setdefault(
                (fill.execution.clientId, fill.execution.orderId), []
            ).append(fill)

    def _known_trades(self, trades: Iterable[ibi.Trade]) -> dict[int, ibi.Trade]:
        """Validate every candidate before merging any cached evidence."""
        known = {}
        for trade in trades:
            info = self.book.orders.match_trade(trade)
            if info is not None:
                known[info.orderId] = trade
        return known

    def run(self) -> Self:
        """Rebind, recover and classify one pass explicitly."""
        self.recover_terminal_orders()
        if self.terminal_gaps:
            return self
        return self.update_trades().review_trades().handle_inactive_trades().report()

    def recover_terminal_orders(self) -> None:
        """Repair order-level gaps using the saved snapshot and existing IB caches."""
        for info in self.book.orders.query():
            trade = info.trade
            # IB may mutate a bound Trade even if it leaves the session cache.
            self.book.orders.match_trade(trade)
            if not trade.isDone():
                continue
            current = self._session.get(info.orderId)
            extra_fills = self._matching_broker_fills(trade)
            if current is not None and current is not trade:
                extra_fills = (*extra_fills, *current.fills)
            received = len(info.fills)
            self.book.recover_terminal_executions(info, extra_fills)
            self.recovered_terminal_fills |= len(info.fills) > received
            expected = trade.orderStatus.filled
            if trade.orderStatus.status == ibi.OrderStatus.Filled:
                expected = max(expected, trade.order.totalQuantity)
            if expected <= 0:
                continue
            if isinstance(trade.contract, ibi.Bag):
                normalized = replace(
                    trade, fills=[fill.to_fill() for fill in info.fills]
                )
                quantity, _ = execution_totals(normalized)
            else:
                quantity = sum(fill.execution.shares for fill in info.fills)
            if quantity < expected:
                self.terminal_gaps.append(
                    f"Terminal order evidence incomplete: orderId={info.orderId} "
                    f"permId={info.permId} expected={expected} normalized={quantity}; "
                    "checked saved Trade, session Trades and cached executions"
                )

    @property
    def lists(self) -> tuple[list[ibi.Trade], list[ibi.Trade], list[ibi.Trade]]:
        return self.unknown, self.done, self.errors

    def update_trades(self) -> Self:
        """Rebind live open Trades and collect unknown broker orders."""

        for trade in self.ib.openTrades():
            if unknown := self.book.rebind_trade(trade):
                self.unknown.append(unknown)
            else:
                self.recovered_fills.extend(
                    (trade, fill) for fill in self._unseen_fills(trade)
                )
                info = self.book.orders.by_id(trade.order.orderId)
                if info is not None and info.role == StandardOrderRole.UNKNOWN:
                    self.unknown.append(trade)
        return self

    def _unseen_fills(self, trade: ibi.Trade) -> tuple[ibi.Fill, ...]:
        """Return validated broker executions not yet normalized by Book."""

        info = self.book.orders.match_trade(trade)
        if info is None:
            raise ValueError("Rebound broker Trade has no Book order record")
        merged = info.execution_trade(
            (*trade.fills, *self._matching_broker_fills(trade))
        )
        received = {record.deduplication_key for record in info.fills}
        return tuple(
            fill
            for fill in merged.fills
            if FillRecord.from_fill(trade, fill).deduplication_key not in received
        )

    def _matching_broker_fills(self, trade: ibi.Trade) -> tuple[ibi.Fill, ...]:
        """Return execution-history fills attributable to one broker Trade."""

        return tuple(
            self._fills_by_perm_id.get(trade.order.permId, [])
            if trade.order.permId
            else self._fills_by_order_id.get(
                (trade.order.clientId, trade.order.orderId), []
            )
        )

    def review_trades(self) -> Self:
        """Find Book-active trades no longer present in broker openTrades."""

        broker_ids = {trade.order.orderId for trade in self.ib.openTrades()}
        for info in self.book.orders.active():
            if info.orderId not in broker_ids:
                self.inactive.append(info.trade)
        return self

    def handle_inactive_trades(self) -> Self:
        """Match inactive local Trades to session history or execution fills."""

        for old_trade in self.inactive:
            current = self._session.get(old_trade.order.orderId)
            if current is not None:
                info = self.book.orders.match_trade(current)
                if info is None or info.orderId != old_trade.order.orderId:
                    raise ValueError("Cached Trade lost its Book identity")
                current.fills = info.execution_trade(
                    (*current.fills, *self._matching_broker_fills(current))
                ).fills
            else:
                current = self._reconstruct_from_fills(old_trade)
            if current is None:
                close = self.book.safety.for_contract(old_trade.contract)
                if close and old_trade.order.orderId in close.exit_ids:
                    # Never prune a missing protective order as cancellation proof.
                    self.unresolved.append(old_trade)
                else:
                    self.errors.append(old_trade)
            else:
                self.book.rebind_trade(current)
                if current.isDone():
                    self.done.append(current)
                else:
                    self.recovered_fills.extend(
                        (current, fill) for fill in self._unseen_fills(current)
                    )
                    self.unresolved.append(current)
        return self

    def _reconstruct_from_fills(self, trade: ibi.Trade) -> ibi.Trade | None:
        """Merge persisted and broker execution evidence, including fill price."""
        info = self.book.orders.by_id(trade.order.orderId)
        if info is None:
            return None
        fills = list(self._matching_broker_fills(trade))
        if not fills and not info.fills:
            return None
        return info.execution_trade(fills)

    def resolve_completed_trades(self, completed: list[ibi.Trade]) -> None:
        """Resolve missing terminal status using broker completed-order evidence."""
        known = self._known_trades(trade for trade in completed if trade.isDone())
        for trade in tuple(self.unresolved):
            terminal = known.get(trade.order.orderId)
            if terminal is None:
                continue
            info = self.book.orders.by_id(trade.order.orderId)
            if info is None:
                raise ValueError("Unresolved trade lost its Book record")
            terminal.fills = info.execution_trade((*trade.fills, *terminal.fills)).fills
            self.book.rebind_trade(terminal)
            self.recovered_fills = [
                (terminal if recovered is trade else recovered, fill)
                for recovered, fill in self.recovered_fills
            ]
            self.unresolved.remove(trade)
            self.done.append(terminal)

    def report(self) -> Self:
        if self.recovered_fills or any(self.lists):
            log.debug(
                "Order sync: unknown=%s recovered_fills=%s done=%s unmatched=%s",
                len(self.unknown),
                len(self.recovered_fills),
                len(self.done),
                len(self.errors),
            )
        return self

    @property
    def is_ok(self) -> bool:
        return not (any(self.lists) or self.unresolved or self.terminal_gaps)

    @property
    def is_error(self) -> bool:
        return bool(self.errors or self.unknown or self.unresolved)


class PositionSync:
    """Compare one fresh broker snapshot with fill-accounted Book quantity."""

    def __init__(self, positions: Iterable[ibi.Position], book: Book) -> None:
        self.positions = tuple(positions)
        self.book = book
        self.broker_positions: dict[ibi.Contract, float] = {}
        self.errors: dict[ibi.Contract, float] = {}
        self.verify_positions().report()

    def verify_positions(self) -> Self:
        self.broker_positions = {
            position.contract: position.position for position in self.positions
        }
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
