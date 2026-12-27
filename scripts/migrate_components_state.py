#!/usr/bin/env python3
"""Convert legacy Haymaker Mongo records into the Book schema.

The command is dry-run by default. It requires distinct explicit source and
target database names and never modifies the source database.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from decimal import Decimal
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

import ib_insync as ibi
from bson import BSON, json_util
from bson.codec_options import CodecOptions
from pymongo import MongoClient  # type: ignore

from haymaker.book.positions import SignalExecutionState, Position, encode_positions
from haymaker.enums import ExecutionMode
from haymaker.book import (
    Book,
    FillRecord,
    OrderInfo,
)
from haymaker.misc import decode_tree, tree
from haymaker.saver import AbstractBaseSaver, create_order_indexes
from haymaker.book.persistence import book_metadata
from haymaker.book.orders import _trade_perm_id, submitted_quantity

BATCH_SIZE = 256
UTC_CODEC = CodecOptions(tz_aware=True)

MIGRATION_ID = "dev-to-book"
COLLECTION_IDENTITIES = {
    "orders": "orderId",
    "state": "state_key",
    "blotter": "migration_key",
}

KNOWN_ROLES = {
    "OPEN": "OPEN",
    "CLOSE": "CLOSE",
    "STOP": "STOP_LOSS",
    "STOP-LOSS": "STOP_LOSS",
    "STOP_LOSS": "STOP_LOSS",
    "TAKE-PROFIT": "TAKE_PROFIT",
    "TAKE_PROFIT": "TAKE_PROFIT",
    "FUTURE-ROLL": "ROLL",
    "ROLL": "ROLL",
    "RESET": "LIQUIDATION",
    "LIQUIDATION": "LIQUIDATION",
    "MANUAL": "MANUAL",
    "UNKNOWN": "UNKNOWN",
}


def order_role(action: str) -> str:
    """Map known legacy actions while retaining custom action strings."""

    normalized = str(action).upper()
    return KNOWN_ROLES.get(normalized, str(action))


def provenance(
    *,
    source_database: str,
    source_collection: str,
    source_id: Any,
) -> dict[str, Any]:
    """Return deterministic rerun provenance for one source document."""

    source_id_string = str(source_id)
    return {
        "migration_id": MIGRATION_ID,
        "source_database": source_database,
        "source_collection": source_collection,
        "source_id": source_id_string,
        "migration_key": (
            f"{MIGRATION_ID}:{source_database}:"
            f"{source_collection}:{source_id_string}"
        ),
    }


def _submitted_at(trade: ibi.Trade) -> datetime:
    """Return the earliest honest Trade log time.

    Raises:
        ValueError: If the legacy Trade contains no submission chronology.
    """

    if not trade.log:
        raise ValueError(
            f"orderId={trade.order.orderId} has no honest submission timestamp"
        )
    timestamp = min(entry.time for entry in trade.log)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp


def _legacy_timestamp(*values: Any, name: str) -> datetime:
    """Return the first available legacy timestamp normalized to UTC."""

    for value in values:
        if isinstance(value, datetime):
            if value.tzinfo is None or value.utcoffset() is None:
                return value.replace(tzinfo=timezone.utc)
            return value
    raise ValueError(f"legacy {name} timestamp is required")


def _legacy_bracket_inputs(params: Mapping[str, Any]) -> dict[str, Any]:
    """Recover volatility inputs recorded by legacy bracket creation."""

    inputs: dict[str, Any] = {}
    for label in ("stop-loss", "take-profit"):
        memo = params.get(label)
        if not isinstance(memo, Mapping):
            continue
        name = memo.get("vol_field_name")
        if isinstance(name, str) and name and "vol_field_value" in memo:
            inputs[name] = memo["vol_field_value"]

    opening = params.get("open")
    if isinstance(opening, Mapping):
        # Custom legs choose their own field (for example DualThrust's range).
        # Keep the original opening inputs; an installed bracket memo wins.
        for name, value in opening.items():
            inputs.setdefault(name, value)

    for name in ("atr", "sl_points", "min_tick"):
        if name in params:
            inputs.setdefault(name, params[name])
    return inputs


def convert_order(
    document: Mapping[str, Any], *, source_database: str
) -> dict[str, Any]:
    """Convert a dev order while retaining its trade and fill evidence."""

    if "execution_model_name" in document or "role" in document:
        raise ValueError("Component order input is unsupported; use a dev source")

    trade = decode_tree(document["trade"])
    if not isinstance(trade, ibi.Trade):
        raise TypeError("legacy order trade did not decode to ib_insync.Trade")
    if not trade.order.orderId:
        raise ValueError(
            "Legacy order with orderId 0 cannot use Book's natural identity; "
            "reconcile its real broker orderId by permId before conversion"
        )
    for key in ("orderId", "orderRef"):
        if key in document and document[key] != getattr(trade.order, key):
            raise ValueError(f"Ambiguous broker {key} in legacy order")
    perm_id = _trade_perm_id(trade)
    if document.get("permId", perm_id) not in (trade.order.permId, perm_id):
        raise ValueError("Ambiguous broker permId in legacy order")
    signal_key = str(document.get("strategy") or "UNKNOWN")
    action = str(document.get("action") or "UNKNOWN")
    role = order_role(action)
    if role == "TARGET_ADJUSTMENT":
        raise ValueError("TARGET_ADJUSTMENT is not a dev execution action")
    quantity = submitted_quantity(trade.order, unknown=role == "UNKNOWN")
    fills = [FillRecord.from_fill(trade, fill).encode() for fill in trade.fills]
    source_id = document.get("_id", trade.order.orderId)
    migration = provenance(
        source_database=source_database,
        source_collection="orders",
        source_id=source_id,
    )
    params = dict(document.get("params") or {})
    params.setdefault("legacy_action", action)
    if role in {"OPEN", "CLOSE"}:
        params.setdefault("metadata", {})
    if role == "ROLL":
        for old_name, new_name in (("old", "old_contract"), ("new", "new_contract")):
            if old_name in params:
                params.setdefault(new_name, params[old_name])
    if "active" in document and document["active"] is not trade.isActive():
        raise ValueError(
            f"orderId={trade.order.orderId} active flag disagrees with Trade status; "
            "reconcile the source instead of inventing a broker status"
        )
    result = {
        "orderId": trade.order.orderId,
        "clientId": document.get("clientId", trade.order.clientId),
        "permId": perm_id,
        "orderRef": trade.order.orderRef,
        "generated_reference": False,
        "terminated": False,
        "trade": tree(trade),
        "trade_log": tree(trade.log),
        "role": role,
        "submitted_at": _submitted_at(trade),
        "execution_model_name": f"legacy:{signal_key}",
        "signal_key": signal_key,
        "contract_spec_key": None,
        "position_id": params.get("position_id"),
        "params": tree(params),
        "fills": fills,
        "pending_commissions": [],
        "review_reason": None,
        "required_quantity": OrderInfo.observed_quantity(trade) if quantity else 0.0,
        "discrepancy": None,
        "execution_resolution": None,
        "report_ready_at": None,
        "active": bool(document.get("active", trade.isActive())),
        "revision": migration["migration_key"],
        **migration,
    }
    if "accounted_exec_ids" in document:
        if not isinstance(document["accounted_exec_ids"], (list, tuple)):
            raise ValueError("Invalid legacy fill keys")
        result["legacy_accounted_exec_ids"] = list(document["accounted_exec_ids"])
    info = OrderInfo.decode(result)
    result["signed_total_quantity"] = info.signed_total_quantity
    result["terminated"] = info._incomplete_reason() is None
    return result


def convert_latest_strategy_snapshot(
    document: Mapping[str, Any],
    *,
    source_database: str,
    installed_stops: set[tuple[str, str]] | None = None,
    entries: Mapping[str, tuple[ibi.Contract, float, float] | None] | None = None,
    source_collection: str = "strategies",
) -> list[dict[str, Any]]:
    """Convert useful latest strategy state and skip historical snapshots."""

    converted: list[dict[str, Any]] = []
    snapshot_id = document.get("_id", "latest")
    for signal_key, raw_state in document.items():
        if signal_key in {"_id", "timestamp"}:
            continue
        state = decode_tree(raw_state)
        if not isinstance(state, Mapping):
            raise ValueError(f"Invalid legacy strategy snapshot for {signal_key!r}")
        contract = state.get("active_contract")
        quantity = float(state.get("position", 0.0))
        lock = state.get("lock")
        blocked_direction = int(lock) if not quantity and lock in (-1, 1) else None
        if quantity:
            position_id = state.get("position_id") or None
            protection_inputs = _legacy_bracket_inputs(dict(state.get("params") or {}))
        else:
            # A settled flat snapshot can still describe its previous entry.
            contract = None
            position_id = None
            protection_inputs = {}
        migration = provenance(
            source_database=source_database,
            source_collection=source_collection,
            source_id=f"{snapshot_id}:{signal_key}",
        )
        snapshot_time = _legacy_timestamp(
            state.get("timestamp"),
            document.get("timestamp"),
            name=f"strategy {signal_key!r}",
        )
        if quantity and (not isinstance(contract, ibi.Contract) or not contract.conId):
            raise ValueError(
                f"Held signal {signal_key!r} lacks a concrete Contract or position"
            )
        entry = (entries or {}).get(signal_key) if quantity else None
        converted.append(
            {
                "state_key": f"signal_execution:{signal_key}",
                "state_type": "signal_execution",
                "signal_key": signal_key,
                "execution_model_name": f"legacy:{signal_key}",
                "positions": (
                    encode_positions(
                        {
                            contract.conId: Position(
                                contract=contract, filled_quantity=quantity
                            )
                        }
                    )
                    if quantity
                    else []
                ),
                "pending_contract": None,
                "fill_recovery_cutoff": None,
                "target_quantity": quantity,
                "target_created_at": snapshot_time,
                # The snapshot is settled. Its held expiry is not a declaration
                # or a pending instruction to open on the same contract.
                "target_contract": None,
                "target_metadata": {},
                "target_protection_inputs": tree(protection_inputs),
                "position_id": position_id,
                "blocked_direction": blocked_direction,
                "protection_inputs": tree(protection_inputs),
                "entry_contract": tree(entry[0]) if entry else None,
                "entry_quantity": entry[1] if entry else 0,
                "entry_price": entry[2] if entry else None,
                "price_adjustment": 0.0 if entry else None,
                "stop_installed": bool(quantity)
                and (signal_key, position_id) in (installed_stops or set()),
                "updated_at": snapshot_time,
                "revision": migration["migration_key"],
                **migration,
            }
        )
    return converted


def _validate_snapshot_fills(
    info: OrderInfo, timestamp: datetime, accounted: list[str] | None
) -> None:
    """Require the stopped snapshot to cover this order's executions."""
    if accounted is not None and (
        len(accounted) != len(set(accounted))
        or any(not isinstance(key, str) or not key for key in accounted)
    ):
        raise ValueError("Invalid legacy fill keys")
    for record in info.fills:
        if max(record.time, record.execution.time) > timestamp:
            raise ValueError(
                "Signal has a fill newer than its snapshot; reconcile and flush the old runtime before migration"
            )
        if (
            not isinstance(info.trade.contract, ibi.Bag)
            and accounted is not None
            and record.deduplication_key not in info.legacy_accounted_exec_ids
        ):
            raise ValueError(
                "Signal has an unaccounted legacy fill; reconcile before migration"
            )


def convert_blotter(
    document: Mapping[str, Any], *, source_database: str
) -> dict[str, Any]:
    """Copy one blotter row while normalizing logical attribution."""

    result = dict(document)
    source_id = result.pop("_id", result.get("order_id", "unknown"))
    signal_key = result.pop("strategy", None)
    action = result.pop("action", "UNKNOWN")
    result.update(
        {
            "signal_key": signal_key,
            "role": order_role(str(action)),
            **provenance(
                source_database=source_database,
                source_collection="blotter",
                source_id=source_id,
            ),
        }
    )
    return result


def _latest_snapshot(collection: Any) -> Mapping[str, Any] | None:
    """Read only the latest legacy whole-system strategy snapshot."""

    return collection.find_one({}, sort=[("timestamp", -1), ("_id", -1)])


def _fingerprint(value: Any) -> str:
    """Hash BSON values canonically, including timestamps and source identities."""
    encoded = json_util.dumps(
        value, sort_keys=True, json_options=json_util.CANONICAL_JSON_OPTIONS
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


class _ValidationSaver(AbstractBaseSaver):
    """Keep Book restoration and identity publication entirely in memory."""

    def __init__(self, documents: Iterable[Mapping[str, Any]], identity: str) -> None:
        self.documents = {
            document[identity]: deepcopy(dict(document)) for document in documents
        }
        self.identity = identity

    def has_orders(self) -> bool:
        return bool(self.documents)

    def replace_book(self, document: dict[str, Any], expected: str | None) -> None:
        previous = self.documents.get(document[self.identity])
        if (previous is None and expected is not None) or (
            previous is not None
            and previous["revision"] not in (expected, document["revision"])
        ):
            raise ValueError("Conflicting validation revision")
        self.save(document)

    def clear_book_marker(self, key: str, revision: str) -> None:
        if self.documents[key]["revision"] != revision:
            raise ValueError("Conflicting validation marker")
        del self.documents[key]

    def save(self, data: Any, /, *args: Any) -> None:
        self.documents[data[self.identity]] = deepcopy(data)

    def read(self, key: Any = None, /, *args: Any) -> list[dict[str, Any]]:
        return deepcopy(
            [
                document
                for document in self.documents.values()
                if all(
                    document.get(name) == value for name, value in (key or {}).items()
                )
            ]
        )


def _validate_restoration(
    orders: Iterable[Mapping[str, Any]],
    states: Sequence[Mapping[str, Any]],
    account: str | None,
    auto_roll_futures: bool,
) -> dict[str, Any]:
    """Decode only current state and unfinished orders in an isolated Book."""
    book = Book(
        order_saver=_ValidationSaver(orders, "orderId"),
        state_saver=_ValidationSaver(states, "state_key"),
        auto_roll_futures=auto_roll_futures,
        save_async=False,
        restore=True,
    )
    if book.execution_mode != ExecutionMode.SIGNAL or book.account != account:
        raise ValueError("Restored Book identity differs from source")
    for document in states:
        if document["state_type"] == "book":
            continue
        expected = SignalExecutionState.decode(document)
        restored = book.positions._for_signal(expected.signal_key)
        if restored is None or restored.encode() != expected.encode():
            raise ValueError(
                f"Book restoration changes legacy signal {expected.signal_key!r}"
            )
    _validate_legacy_brackets(book)
    return {
        "validated": True,
        "auto_roll_futures": book.auto_roll_futures,
        "accounts": [account] if account else [],
        "positions_by_con_id": {
            str(contract.conId): quantity
            for contract, quantity in book.positions.by_contract().items()
        },
        "signals": {
            state.signal_key: {
                "filled_quantity": state.filled_quantity,
                "target_quantity": state.target_quantity,
                "position_id": state.position_id,
                "blocked_direction": state.blocked_direction,
                "execution_model_name": state.execution_model_name,
            }
            for state in book.positions._signal_states().values()
        },
    }


def _validate_legacy_brackets(book: Book) -> None:
    """Require settled positions with matching working brackets before cutover."""
    for state in book.positions._signal_states().values():
        if state.filled_quantity and (
            state.contract is None or not state.contract.conId or not state.position_id
        ):
            raise ValueError(
                f"Held signal {state.signal_key!r} lacks a concrete Contract or position"
            )
        stops: list[OrderInfo] = []
        working_orders = book.orders.active(signal_key=state.signal_key)
        for info in working_orders:
            remaining = info.trade.order.totalQuantity - sum(
                record.execution.shares for record in info.fills
            )
            if (
                not state.filled_quantity
                or not info.permId
                or info.position_id != state.position_id
                or info.trade.contract != state.contract
                or info.trade.order.action
                != ("SELL" if state.filled_quantity > 0 else "BUY")
                or remaining != abs(state.filled_quantity)
            ):
                raise ValueError(
                    f"Bracket orderId={info.orderId} disagrees with signal {state.signal_key!r}"
                )
            if info.role == "STOP_LOSS":
                stops.append(info)
        if state.filled_quantity and len(stops) != 1:
            raise ValueError(
                f"Held signal {state.signal_key!r} requires exactly one active stop before cutover"
            )
        if len(working_orders) > 2:
            raise ValueError("Only one optional take-profit is supported")
        if len(working_orders) > 1:
            groups = {info.trade.order.ocaGroup for info in working_orders}
            if (
                len(groups) != 1
                or "" in groups
                or len({i.trade.order.ocaType for i in working_orders}) != 1
            ):
                raise ValueError(
                    f"Signal {state.signal_key!r} has inconsistent bracket OCA groups"
                )


def _cursor(
    collection: Any, query: dict[str, Any] | None = None
) -> Iterable[dict[str, Any]]:
    cursor = collection.find(query or {}).batch_size(BATCH_SIZE)
    return cursor if query else cursor.sort("_id", 1)


def _without_id(document: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in document.items() if k != "_id"}


def _scan_source(
    source: Any, collection: str, plan: _Plan | None = None
) -> tuple[str, dict[str, int]]:
    """Use the same deterministic cursor order for planning and drift checks."""
    snapshot = _latest_snapshot(source[collection])
    if not snapshot:
        raise ValueError(
            f"No snapshot in {collection!r}; select the real legacy collection with --strategy-collection"
        )
    if source["state"].find_one({}):
        raise ValueError("Component state input is unsupported; use a dev source")
    counts = {"strategy_snapshots": source[collection].count_documents({}), "state": 0}
    digest = hashlib.sha256(_fingerprint((collection, snapshot, counts)).encode())
    timestamp = _legacy_timestamp(
        snapshot.get("timestamp"), name="whole-system snapshot"
    )
    for name in ("orders", "blotter"):
        digest.update(name.encode())
        counts[name] = 0
        for row in _cursor(source[name]):
            digest.update(_fingerprint(row).encode())
            counts[name] += 1
            if plan is not None:
                if name == "orders":
                    plan.order(row, snapshot, timestamp)
                else:
                    plan.add(name, convert_blotter(row, source_database=plan.source))
    if plan is not None:
        plan.states = convert_latest_strategy_snapshot(
            snapshot,
            source_database=plan.source,
            source_collection=collection,
            installed_stops=plan.stops,
            entries=plan.entries,
        )
    return digest.hexdigest(), counts


def validation_report(
    orders: Iterable[Mapping[str, Any]],
    states: Sequence[Mapping[str, Any]],
    blotter: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Count execution evidence separately from optional reporting rows."""
    counts = Counter(
        orders=0,
        blotter=0,
        state=len(states),
        active_orders=0,
        active_positions=sum(bool(s.get("positions")) for s in states),
        fee_only_orders=0,
    )
    fees: Counter[str] = Counter()
    pnl = Decimal(0)
    blotter_fees = blotter_pnl = Decimal(0)
    coverage = Counter(unique_fills=0, missing_fees=0, missing_pnl=0)
    identifiers = Counter(orders_missing_perm_id=0, fills_missing_exec_id=0)
    for row in orders:
        counts["orders"] += 1
        counts["active_orders"] += int(row["active"])
        identifiers["orders_missing_perm_id"] += int(not row.get("permId"))
        if not row.get("terminated", True) and not row["active"]:
            counts["fee_only_orders"] += 1
        for fill in row.get("fills", ()):
            record = FillRecord.decode(fill)
            coverage["unique_fills"] += 1
            identifiers["fills_missing_exec_id"] += int(not record.execution.execId)
            report = record.commission_report
            if report is None:
                coverage["missing_fees"] += 1
                coverage["missing_pnl"] += 1
            else:
                fees[report.currency or "unknown"] += Decimal(str(report.commission))
                pnl += Decimal(str(report.realizedPNL))
    for row in blotter:
        counts["blotter"] += 1
        blotter_fees += Decimal(str(row.get("commission") or 0))
        blotter_pnl += Decimal(str(row.get("realizedPNL") or 0))
    return dict(
        counts=dict(counts),
        broker_identifiers=dict(identifiers),
        totals=dict(commission=blotter_fees, realized_pnl=blotter_pnl),
        fill_totals=dict(**coverage, fees_by_currency=dict(fees), realized_pnl=pnl),
    )


class _Plan:
    """Keep exact archive identities and converted BSON on temporary disk."""

    def __init__(self, db: sqlite3.Connection, source: str) -> None:
        self.db = db
        self.source = source
        self.account: str | None = None
        self.states: list[dict[str, Any]] = []
        self.stops: set[tuple[str, str]] = set()
        self.entries: dict[str, tuple[ibi.Contract, float, float] | None] = {}
        db.executescript("""
        CREATE TABLE records (kind TEXT, identity TEXT, provenance TEXT UNIQUE,
            unfinished INTEGER, body BLOB, seen INTEGER DEFAULT 0, PRIMARY KEY(kind,identity));
        CREATE TABLE identities (kind TEXT, value TEXT, PRIMARY KEY(kind,value));
        """)

    def unique(self, kind: str, value: Any) -> None:
        try:
            self.db.execute("INSERT INTO identities VALUES (?,?)", (kind, str(value)))
        except sqlite3.IntegrityError:
            raise ValueError(f"Duplicate {kind} in converted records") from None

    def add(self, name: str, row: dict[str, Any]) -> None:
        key = COLLECTION_IDENTITIES[name]
        if row.get(key) is None:
            raise ValueError(f"Missing {key}")
        try:
            self.db.execute(
                "INSERT INTO records(kind,identity,provenance,unfinished,body) VALUES(?,?,?,?,?)",
                (
                    name,
                    str(row[key]),
                    row["migration_key"],
                    row.get("terminated") is False,
                    BSON.encode(row),
                ),
            )
        except sqlite3.IntegrityError:
            raise ValueError(f"Duplicate {key} or migration_key") from None

    def order(
        self, raw: dict[str, Any], snapshot: Mapping[str, Any], timestamp: datetime
    ) -> None:
        row = convert_order(raw, source_database=self.source)
        self.add("orders", row)
        info = OrderInfo.decode(row)
        if info.permId:
            self.unique("permId", info.permId)
        if info.signal_key not in snapshot and (
            info.fills or info.active or info.legacy_accounted_exec_ids
        ):
            raise ValueError(
                f"Missing legacy snapshot signal for orderId={info.orderId}"
            )
        if info.active and not info.is_bracket:
            raise ValueError(
                f"Finish pending {info.role} orderId={info.orderId} before migration"
            )
        if not info.active and not info.trade.isDone():
            raise ValueError("Nonterminal inactive order requires review")
        if info.active and (
            not info.position_id
            or not info.signal_key
            or info.signal_key == "UNKNOWN"
            or info.trade.orderStatus.status not in {"Submitted", "PreSubmitted"}
            or info.submitted_at > timestamp
        ):
            raise ValueError("Unsettled bracket")
        if info.active:
            self.unique(info.role, info.signal_key)
        if info.active and info.role == "STOP_LOSS":
            self.stops.add((info.signal_key, info.position_id))
        _validate_snapshot_fills(info, timestamp, row.get("legacy_accounted_exec_ids"))
        for account in (
            info.trade.order.account,
            *(r.execution.acctNumber for r in info.fills),
        ):
            if account and self.account and account != self.account:
                raise ValueError("Source contains more than one account/subaccount")
            self.account = account or self.account
        for r in info.fills:
            if not isinstance(info.trade.contract, ibi.Bag) and (
                r.contract != info.trade.contract
                or r.execution.side
                != {"BUY": "BOT", "SELL": "SLD"}.get(info.trade.order.action)
                or r.execution.shares <= 0
            ):
                raise ValueError("Conflicting execution side, contract or quantity")
            self.unique("fill identity", r.deduplication_key)
            if r.execution.orderId not in (0, info.orderId) or (
                r.execution.permId and info.permId and r.execution.permId != info.permId
            ):
                raise ValueError("Ambiguous broker fill identity")
        quantity, price = info.execution_totals()
        # Terminal classification already checks execution gaps before fees.
        # A working bracket still needs its own execution check.
        reason = info._incomplete_reason(quantity)
        if (
            quantity != info.required_quantity
            or reason not in {None, "commission", "working"}
            or (reason == "working" and info.execution_gap())
        ):
            raise ValueError(
                f"Unproven accounted quantity or incomplete evidence on orderId={info.orderId}; review before conversion"
            )

        if (
            info.signal_key
            and info.position_id
            and info.fills
            and info.role in {"OPEN", "ROLL"}
        ):
            state = snapshot[info.signal_key]
            if state.get("position_id") == info.position_id and state.get("position"):
                # At most one candidate per held signal, independent of archive size.
                key = info.signal_key
                if key in self.entries or info.role == "ROLL":
                    self.entries[key] = None
                else:
                    self.entries[key] = self._verified_entry(
                        info, decode_tree(state), quantity, price
                    )

    @staticmethod
    def _verified_entry(
        info: OrderInfo, state: Mapping[str, Any], executed: float, price: float | None
    ) -> tuple[ibi.Contract, float, float] | None:
        """Cross-check the original dev stop memo against a complete attributed OPEN."""
        memo = (state.get("params") or {}).get("stop-loss")
        if not isinstance(memo, Mapping):
            return None
        trade = info.trade
        quantity = state["position"]
        if (
            info.signed_total_quantity != quantity
            or executed != abs(quantity)
            or price is None
            or trade.contract != state["active_contract"]
            or memo.get("strategy") != info.signal_key
            or memo.get("position_id") != info.position_id
            or memo.get("contract") != trade.contract
            or memo.get("action") != trade.order.action
            or memo.get("amount") != abs(quantity)
            or memo.get("price") != price
        ):
            return None
        return trade.contract, quantity, price

    def finish(self, digest: str, auto_roll_futures: bool) -> None:
        if self.account is None and self.stops:
            raise ValueError("Missing account for positions with brackets")
        self.digest = digest
        meta = book_metadata(
            mode=ExecutionMode.SIGNAL.value,
            account=self.account,
            auto_roll_futures=auto_roll_futures,
        )
        meta.update(
            provenance(
                source_database=self.source,
                source_collection="state",
                source_id="derived:book:current",
            )
        )
        meta.update(revision=meta["migration_key"], source_fingerprint=digest)
        self.metadata = meta
        self.incomplete = {**meta, "schema_version": 0}
        self.states.append(meta)
        for state in self.states:
            state["source_fingerprint"] = digest
            self.add("state", state)
        self.restored = _validate_restoration(
            self.rows("orders", "unfinished=1"),
            self.states,
            self.account,
            auto_roll_futures,
        )

    def rows(self, name: str, condition: str = "1") -> Iterable[dict[str, Any]]:
        for (body,) in self.db.execute(
            f"SELECT body FROM records WHERE kind=? AND {condition} ORDER BY identity",
            (name,),
        ):
            row = BSON(body).decode(codec_options=UTC_CODEC)
            row["source_fingerprint"] = self.digest
            yield row

    def report(self) -> dict[str, Any]:
        result = validation_report(
            self.rows("orders"), self.states, self.rows("blotter")
        )
        result["book_restoration"] = self.restored
        result["unmatched_blotter_rows"] = sum(
            1
            for row in self.rows("blotter")
            if row.get("order_id") is not None
            and not self.db.execute(
                "SELECT 1 FROM records WHERE kind='orders' AND identity=?",
                (str(row["order_id"]),),
            ).fetchone()
        )
        return result

    def check_target(self, target: Any, *, complete: bool) -> bool:
        """Check exact content and multiplicity, even on an interrupted retry."""
        if set(target.list_collection_names()) - COLLECTION_IDENTITIES.keys():
            raise RuntimeError("Target database contains foreign collections")
        self.db.execute("UPDATE records SET seen=0")
        marker = None
        found = False
        for name, key in COLLECTION_IDENTITIES.items():
            for row in _cursor(target[name]):
                found = True
                actual = _without_id(row)
                identity = str(actual.get(key))
                expected = self.db.execute(
                    "SELECT body FROM records WHERE kind=? AND identity=? AND seen=0",
                    (name, identity),
                ).fetchone()
                if not expected or actual.get("source_fingerprint") != self.digest:
                    raise RuntimeError(
                        "Target is incompatible: foreign, changed-source or runtime-written data"
                    )
                wanted = BSON(expected[0]).decode(codec_options=UTC_CODEC)
                wanted["source_fingerprint"] = self.digest
                if name == "orders":
                    # Earlier conversions also copied a Trade log timestamp priority.
                    actual.pop("priority", None)
                if name == "state" and identity == "book:current":
                    marker = actual
                    if actual == self.incomplete:
                        wanted = self.incomplete
                if _fingerprint(actual) != _fingerprint(wanted):
                    raise RuntimeError(
                        "Target has runtime-written data or does not match the complete conversion plan"
                    )
                self.db.execute(
                    "UPDATE records SET seen=1 WHERE kind=? AND identity=?",
                    (name, identity),
                )
        ready = marker == self.metadata
        if (found and marker is None) or (
            (complete or ready)
            and self.db.execute("SELECT 1 FROM records WHERE seen=0 LIMIT 1").fetchone()
        ):
            raise RuntimeError(
                "Target does not match the complete conversion plan; do not launch"
            )
        return ready

    def write(self, target: Any) -> None:
        create_order_indexes(target["orders"])
        target["state"].create_index("state_key", unique=True)
        for name in COLLECTION_IDENTITIES:
            target[name].create_index("migration_key", unique=True, sparse=True)
        target["state"].replace_one(
            {
                "state_key": "book:current",
                "schema_version": 0,
                "source_fingerprint": self.digest,
            },
            dict(self.incomplete),
            upsert=True,
        )
        if (
            _without_id(target["state"].find_one({"state_key": "book:current"}) or {})
            != self.incomplete
        ):
            raise RuntimeError("Target incomplete marker missing")
        for name in ("orders", "blotter", "state"):
            pending = iter(
                self.rows(
                    name, "seen=0 AND NOT (kind='state' AND identity='book:current')"
                )
            )
            while batch := list(islice(pending, BATCH_SIZE)):
                target[name].insert_many(batch, ordered=True)


def migrate(
    client: MongoClient,
    *,
    source_database: str,
    target_database: str,
    apply: bool = False,
    strategy_collection: str = "strategies",
    source_stopped: bool = False,
    auto_roll_futures: bool = True,
) -> dict[str, Any]:
    """Copy settled accounting into a separate database, preserving the source.

    Args:
        client: Mongo client configured with timezone-aware decoding.
        source_database: Existing database, read only throughout conversion.
        target_database: Fresh database, or an unfinished identical conversion.
        apply: Write only after source and in-memory restoration checks pass.
        strategy_collection: Legacy whole-system snapshot collection.
        auto_roll_futures: Target application's `futures.auto_roll_futures` setting.
        source_stopped: Operator confirms the old runtime was stopped after
            reconciliation and its final persistence flush. Required to apply.

    Returns:
        Evidence counts, restoration results, source fingerprint and write status.

    Raises:
        ValueError: If accounting or cutover preconditions are ambiguous.
        RuntimeError: If the source changes or target compatibility/verification fails.
    """

    if not source_database or not target_database:
        raise ValueError("source and target database names are required")
    if source_database == target_database:
        raise ValueError("source and target databases must be different")
    if not strategy_collection or strategy_collection in COLLECTION_IDENTITIES:
        raise ValueError(
            "strategy_collection must be a distinct legacy snapshot collection"
        )
    if apply and not source_stopped:
        raise ValueError(
            "--apply requires --source-stopped after reconciliation and final persistence flush"
        )
    source = client[source_database]
    target = client[target_database]
    with (
        TemporaryDirectory(prefix="haymaker-conversion-") as directory,
        closing(sqlite3.connect(Path(directory) / "plan.sqlite")) as db,
    ):
        plan = _Plan(db, source_database)
        digest, counts = _scan_source(source, strategy_collection, plan)
        plan.finish(digest, auto_roll_futures)
        report = plan.report()
        ready = plan.check_target(target, complete=False)

        def verify_source() -> None:
            if _scan_source(source, strategy_collection)[0] != digest:
                raise RuntimeError(
                    "Source changed during conversion; stop and reconcile the old runtime, then retry"
                )

        verify_source()
        if apply:
            if not ready:
                plan.write(target)
            plan.check_target(target, complete=True)
            # Verify filtered restoration before publishing the ready marker.
            states = [row for row in _cursor(target["state"])]
            readback = validation_report(
                _cursor(target["orders"]), states, _cursor(target["blotter"])
            )
            if any(report[k] != value for k, value in readback.items()):
                raise RuntimeError("Target totals or coverage disagree with source")
            restored = _validate_restoration(
                _cursor(target["orders"], {"terminated": False}),
                [
                    plan.metadata if row["state_key"] == "book:current" else row
                    for row in states
                ],
                plan.account,
                auto_roll_futures,
            )
            if restored != plan.restored:
                raise RuntimeError("Target holdings differ after restoration")
            verify_source()
            if not ready:
                target["state"].replace_one(
                    {
                        "state_key": "book:current",
                        "schema_version": 0,
                        "source_fingerprint": digest,
                    },
                    dict(plan.metadata),
                )
            actual = target["state"].find_one({"state_key": "book:current"})
            if not actual or _without_id(actual) != plan.metadata:
                raise RuntimeError("Target ready marker verification failed")
            report["target_verified"] = True
        report.update(
            mode="apply" if apply else "dry-run",
            source_database=source_database,
            target_database=target_database,
            strategy_collection=strategy_collection,
            source_fingerprint=digest,
            source_stopped_confirmed=source_stopped,
            arctic_libraries="untouched",
            source_counts=counts,
            target_counts={
                name: target[name].count_documents({}) for name in COLLECTION_IDENTITIES
            },
        )
        return report


def parse_args() -> argparse.Namespace:
    """Parse command-line options without defaulting database identities."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mongo-uri", default="mongodb://localhost:27017")
    parser.add_argument("--source-db", required=True)
    parser.add_argument("--target-db", required=True)
    parser.add_argument(
        "--strategy-collection",
        default="strategies",
        help="legacy snapshot collection (use the old profile's strategy_collection_name)",
    )
    parser.add_argument(
        "--auto-roll-futures",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="match futures.auto_roll_futures in the new application (default enabled)",
    )
    parser.add_argument(
        "--source-stopped",
        action="store_true",
        help="confirm the old runtime stopped after reconciliation and final persistence flush",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="write the target; omitted means dry-run",
    )
    return parser.parse_args()


def main() -> None:
    """Run conversion and print its validation report as JSON."""

    args = parse_args()
    with MongoClient(args.mongo_uri, tz_aware=True) as client:
        report = migrate(
            client,
            source_database=args.source_db,
            target_database=args.target_db,
            apply=args.apply,
            strategy_collection=args.strategy_collection,
            source_stopped=args.source_stopped,
            auto_roll_futures=args.auto_roll_futures,
        )
    print(json.dumps(report, default=str, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
