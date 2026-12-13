#!/usr/bin/env python3
"""Measure Book startup against synthetic data in a disposable local mongod."""

from __future__ import annotations

import argparse
import json
import resource
import socket
import subprocess
from contextlib import contextmanager
from datetime import UTC, datetime
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Iterator
from urllib.parse import quote_plus

import ib_insync as ibi
from pymongo import MongoClient

from haymaker.book import Book, OrderInfo
from haymaker.book.persistence import book_metadata
from haymaker.book.positions import (
    SignalExecutionState,
    SignalPosition,
    ProtectionState,
)
from haymaker.saver import MongoSaver, create_order_indexes

CURRENT = 4
WHEN = datetime(2026, 1, 1, tzinfo=UTC)


@contextmanager
def _isolated() -> Iterator[MongoClient]:
    # The client can only address the socket in this private directory.
    with TemporaryDirectory(prefix="book-bench-") as directory:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        process = subprocess.Popen(
            [
                "mongod",
                "--dbpath",
                directory,
                "--logpath",
                directory + "/log",
                "--bind_ip",
                "127.0.0.1",
                "--port",
                str(port),
                "--unixSocketPrefix",
                directory,
                "--wiredTigerCacheSizeGB",
                "0.25",
            ],
            stdout=subprocess.DEVNULL,
        )
        try:
            path = quote_plus(f"{directory}/mongodb-{port}.sock")
            with MongoClient(
                "mongodb://" + path, tz_aware=True, serverSelectionTimeoutMS=10000
            ) as client:
                client.admin.command("ping")
                yield client
        finally:
            process.terminate()
            process.wait(timeout=30)


def _seed(db: Any, size: int) -> None:
    db.state.insert_one(
        dict(book_metadata(mode="SIGNAL", account="synthetic"), revision="start")
    )
    for key in range(1, CURRENT + 1):
        contract = ibi.Future("SYN", conId=key)
        signal = f"signal-{key}"
        state = SignalExecutionState(
            position=SignalPosition(
                signal_key=signal,
                execution_model_name="model",
                position_id=signal,
                contract=contract,
                filled_quantity=1,
                updated_at=WHEN,
            ),
            protection=ProtectionState(
                signal_key=signal, position_id=signal, stop_installed=True
            ),
        )
        db.state.insert_one(dict(state.encode(), revision="start"))
        info = OrderInfo(
            trade=ibi.Trade(
                contract,
                ibi.StopOrder("SELL", 1, 95, orderId=key, permId=100 + key),
                ibi.OrderStatus(orderId=key, status="Submitted", remaining=1),
            ),
            role="STOP_LOSS",
            signal_key=signal,
            position_id=signal,
            execution_model_name="model",
            submitted_at=WHEN,
        )
        db.orders.insert_one(dict(info.encode(), revision="start"))
    # Only indexed fields are needed on records that must never be decoded.
    for offset in range(0, size, 2000):
        db.orders.insert_many(
            [
                dict(
                    orderId=i + CURRENT + 1,
                    terminated=True,
                    orderRef=f"{i:032x}",
                    generated_reference=True,
                )
                for i in range(offset, min(offset + 2000, size))
            ]
        )


def _measure(client: MongoClient, size: int) -> dict[str, Any]:
    name = f"synthetic_{size}"
    db = client[name]
    _seed(db, size)
    started = perf_counter()
    create_order_indexes(db.orders)
    db.state.create_index("state_key", unique=True)
    index_seconds = perf_counter() - started
    result = db.command(
        "explain",
        {"find": "orders", "filter": {"terminated": False}},
        verbosity="executionStats",
    )
    stats = result["executionStats"]
    stages = json.dumps(stats["executionStages"])
    if (
        "COLLSCAN" in stages
        or "terminated_1" not in stages
        or stats["nReturned"] != CURRENT
        or stats["totalDocsExamined"] > CURRENT
        or stats["totalKeysExamined"] > CURRENT + 1
    ):
        raise RuntimeError("Restore did not use the bounded partial index")
    started = perf_counter()
    book = Book(
        order_saver=MongoSaver("orders", "orderId", client, name, tz_aware=True),
        state_saver=MongoSaver("state", "state_key", client, name, tz_aware=True),
        restore=True,
        save_async=False,
    )
    elapsed = perf_counter() - started
    if (
        len(book.orders.query()) != CURRENT
        or len(book.positions.by_contract()) != CURRENT
    ):
        raise RuntimeError("Incorrect Book restoration")
    return dict(
        archive=size,
        index="terminated_1",
        returned=stats["nReturned"],
        documents=stats["totalDocsExamined"],
        keys=stats["totalKeysExamined"],
        index_seconds=round(index_seconds, 4),
        restore_ms=round(elapsed * 1000, 3),
        python_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def main() -> None:
    """Start a temporary server and measure the unhinted startup query."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        action="store_true",
        required=True,
        help="create up to one million synthetic index entries",
    )
    parser.parse_args()
    with _isolated() as client:
        for size in (0, 10_000, 1_000_000):
            print(json.dumps(_measure(client, size)), flush=True)


if __name__ == "__main__":
    main()
