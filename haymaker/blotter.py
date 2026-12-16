from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from datetime import timezone
from typing import Any

import ib_insync as ibi
from pymongo import MongoClient  # type: ignore

from .async_wrappers import QueueShutdownPolicy, SyncQueueRunner
from .book.orders import OrderInfo, execution_totals, commission_reports
from .saver import AbstractBaseSaver, CsvSaver, MongoSaver

log = logging.getLogger(__name__)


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
        trade = info.report_trade()
        quantity, price = execution_totals(trade)
        comms = commission_reports(trade, quantity=quantity)
        if comms is None:
            return
        # Match the order type restored by the Trade codec.
        trade.order = ibi.Order(**ibi.util.dataclassAsDict(trade.order))
        row = {
            "local_time": ready.replace(tzinfo=None),
            "sys_time": ready.astimezone(timezone.utc),
            "last_fill_time": max(fill.time for fill in trade.fills),
            "contract": (
                trade.contract.localSymbol
                if not isinstance(trade.contract, ibi.Bag)
                else trade.contract.symbol
            ),
            "symbol": trade.contract.symbol,
            "side": trade.order.action,  # buy or sell
            "order_type": trade.order.orderType,  # order type
            "order_price": trade.order.auxPrice or trade.order.lmtPrice,  # order price
            "amount": quantity,  # unsigned amount
            "price": price,
            "order_id": trade.order.orderId,  # non unique
            "perm_id": trade.order.permId,  # unique trade id
            "commission": sum([comm.commission for comm in comms]),
            "realizedPNL": sum([comm.realizedPNL for comm in comms]),
            "fills": [fill.execution.dict() for fill in trade.fills],  # type: ignore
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

    config = dict(settings)
    enabled = config.pop("enabled", True)
    saver_config = config.pop("saver", None)
    if config:
        names = ", ".join(sorted(config))
        raise TypeError(f"Unknown blotter configuration: {names}")
    if not enabled:
        return None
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
    options = dict(saver_options)

    if saver_type == "csv":
        saver: AbstractBaseSaver = CsvSaver(**options, base_directory=base_directory)
    elif saver_type == "mongo":
        if not database:
            raise ValueError("storage.mongodb.database is required for Mongo savers")
        saver = MongoSaver(
            **options,
            client=mongo_client(),
            database=database,
        )
    else:
        raise ValueError("blotter.saver.type must be csv or mongo")
    return Blotter(saver=saver)
