from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from datetime import timezone
from typing import Any

import ib_insync as ibi
from pymongo import MongoClient  # type: ignore

from .async_wrappers import QueueShutdownPolicy, SyncQueueRunner
from .book.orders import OrderInfo
from .saver import AbstractBaseSaver, CsvSaver, MongoSaver

log = logging.getLogger(__name__)


def _order_price(order: ibi.Order) -> float | None:
    """Select the limit or stop level. A trailing distance is never a level."""
    match order.orderType:
        case "LMT":
            price = order.lmtPrice
        case "STP" | "STP LMT":
            price = order.auxPrice
        case "TRAIL" | "FIX PEGGED":
            price = order.trailStopPrice
        case _:
            return None
    return price if price != ibi.util.UNSET_DOUBLE and math.isfinite(price) else None


class Blotter:
    """Write optional reports without reading or retaining live history.

    Args:
        save_immediately: Queue each completed trade report when True (the
            live default). When False, retain rows for an explicit save_many().
        saver: Reporting backend; defaults to a CSV blotter. A backend used by
            save_many() must additionally support that bulk-writing method.
    """

    def __init__(
        self,
        save_immediately: bool = True,
        saver: AbstractBaseSaver | None = None,
        *args,
        **kwargs,
    ) -> None:
        self.save_immediately = save_immediately  # False for backtester, True otherwise
        self.blotter: list[dict] = []
        if saver is None:
            saver = CsvSaver(name="blotter", folder="blotter", use_timestamp=False)
        self.saver = saver
        self._queue = SyncQueueRunner(
            "blotter", maxsize=1024, shutdown_policy=QueueShutdownPolicy.DISCARD
        )

    def log_trade(self, info: OrderInfo) -> None:
        """Offer a detached row for a completed order with verified fees."""
        ready = info.report_ready_at
        if ready is None:
            return
        trade = info.trade
        quantity, price = info.execution_totals()
        comms = info.commission_status(quantity).reports
        if not comms or price is None:
            return
        row = {
            "local_time": ready.replace(tzinfo=None),
            "sys_time": ready.astimezone(timezone.utc),
            "last_fill_time": max(record.time for record in info.fills),
            "contract": (
                trade.contract.localSymbol
                if not isinstance(trade.contract, ibi.Bag)
                else trade.contract.symbol
            ),
            "symbol": trade.contract.symbol,
            "side": "BUY" if info.signed_total_quantity > 0 else "SELL",
            "order_type": trade.order.orderType,
            "order_price": _order_price(trade.order),
            "amount": quantity,  # unsigned amount
            "price": price,
            "order_id": info.orderId,
            "perm_id": info.permId,
            "commission": sum(comm.commission for comm in comms),
            "realizedPNL": sum(comm.realizedPNL for comm in comms),
            "fills": [record.execution.dict() for record in info.fills],  # type: ignore
        }
        row.update(
            trade=ibi.util.tree(trade),
            signal_key=info.signal_key,
            position_id=info.position_id,
            role=info.role,
            execution_model_name=info.execution_model_name,
            params=ibi.util.tree(dict(info.params)),
        )
        if self.save_immediately:
            self._queue.enqueue(self.saver.save, row)
        else:
            self.blotter.append(row)

    def save_many(self) -> None:
        """
        Write full blotter (all rows) to store.
        """
        try:
            self.saver.save_many(self.blotter)  # type: ignore
        except AttributeError:
            log.error(
                f"saver: {self.saver} doesn't support `save_many`, "
                f"use  different saver."
            )

    def __repr__(self):
        return f"Blotter(save_immediately={self.save_immediately}, saver={self.saver})"


def blotter_destination(
    settings: Mapping[str, Any],
) -> tuple[str | None, dict[str, Any]]:
    """Read the selected backend without creating files, collections or indexes."""
    config = dict(settings)
    enabled = config.pop("enabled", True)
    saver_config = config.pop("saver", None)
    if config:
        names = ", ".join(sorted(config))
        raise TypeError(f"Unknown blotter configuration: {names}")
    if not enabled:
        return None, {}
    if not isinstance(saver_config, Mapping):
        raise ValueError("Enabled blotter requires saver settings")

    saver_settings = dict(saver_config)
    saver_type = saver_settings.pop("type", None)
    saver_options = saver_settings.pop("options", {})
    if saver_settings:
        names = ", ".join(sorted(saver_settings))
        raise TypeError(f"Unknown blotter saver configuration: {names}")
    if not isinstance(saver_options, Mapping):
        raise TypeError("blotter.saver.options must be a mapping")
    if saver_type not in ("csv", "mongo"):
        raise ValueError("blotter.saver.type must be csv or mongo")
    return saver_type, dict(saver_options)


def blotter_factory(
    settings: Mapping[str, Any],
    *,
    base_directory: str,
    mongo_client: Callable[[], MongoClient],
    database: str | None,
) -> Blotter | None:
    """Construct a built-in blotter and saver from plain configuration.

    Args:
        settings: Merged ``blotter`` configuration section.
        base_directory: Application data directory used by the CSV saver.
        mongo_client: Lazy accessor for the process-owned Mongo client.
        database: Application database used by the Mongo saver.

    Returns:
        Configured blotter, or ``None`` when disabled.
    """

    saver_type, options = blotter_destination(settings)
    if saver_type is None:
        return None
    if saver_type == "csv":
        saver: AbstractBaseSaver = CsvSaver(**options, base_directory=base_directory)
    else:
        if not database:
            raise ValueError("storage.mongodb.database is required for Mongo savers")
        saver = MongoSaver(
            **options,
            client=mongo_client(),
            database=database,
        )
    return Blotter(saver=saver)
