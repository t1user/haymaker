#!/usr/bin/env python3
"""Compare archived executions with Flex. Emit JSON lines without writing to Mongo."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
from functools import lru_cache
import json
import sqlite3
import sys
from collections import Counter
from collections.abc import Callable, Iterable
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pymongo import MongoClient

from haymaker.book.orders import FillRecord
from haymaker.book.persistence import BOOK_SCHEMA_VERSION
from haymaker.config import FlexSettings
from haymaker.flex import FlexClient
from haymaker.flex_csv import FlexExecution, parse_flex_csv

Row = dict[str, Any]
INDEX = "audit_execution_time"
PROJECTION = {
    "_id": 0,
    "fills": 1,
    "orderId": 1,
    "clientId": 1,
    "permId": 1,
    "orderRef": 1,
    "signal_key": 1,
    "position_id": 1,
    "contract_spec_key": 1,
    "params.roll_signals": 1,
    "role": 1,
    "submitted_at": 1,
    "active": 1,
    "trade.Trade.order": 1,
    "trade.Trade.contract": 1,
    "discrepancy.surviving_exit_ids": 1,
    "discrepancy.reason": 1,
    "execution_resolution.observation.surviving_exit_ids": 1,
}


def _json(value: Any) -> str:
    return json.dumps(value, default=str, sort_keys=True, allow_nan=False)


def _instant(value: datetime) -> str:
    if value.tzinfo is None:
        raise ValueError("An explicit offset is required")
    return value.astimezone(UTC).isoformat()


def _report(row: FlexExecution) -> Row:
    return dict(
        exec_id=row.exec_id,
        reference=row.order_reference,
        con_id=row.con_id,
        quantity=str(row.quantity),
        price=str(row.price),
        currency=row.currency,
        expense=str(-row.commission) if row.commission is not None else None,
        fee_currency=row.commission_currency,
        realized_pnl=None,
        time=_instant(row.time_utc),
        order_time=_instant(row.order_time_utc),
        group=[row.report_order_id, row.brokerage_order_id],
        issues=sorted(row.issues - {"duplicate"}),
        code=row.code,
    )


def _order(row: Row, account: str) -> Row:
    trade = row["trade"]["Trade"]
    (order,) = trade["order"].values()
    (contract,) = trade["contract"].values()
    if order.get("account", account) != account:
        raise ValueError("Wrong order account")
    absence = (
        row.get("discrepancy")
        or (row.get("execution_resolution") or {}).get("observation")
        or {}
    )
    return dict(
        order_id=row["orderId"],
        client_id=row["clientId"],
        perm_id=row["permId"],
        reference=row["orderRef"],
        owner=row.get("signal_key") or row.get("contract_spec_key"),
        roll_signals=row.get("params", {}).get("roll_signals", []),
        position_id=row["position_id"],
        role=row["role"],
        con_id=contract.get("conId"),
        symbol=contract.get("localSymbol") or contract.get("symbol"),
        currency=contract.get("currency"),
        side=order["action"],
        size=str(order["totalQuantity"]),
        submitted_at=_instant(row["submitted_at"]),
        active=row["active"],
        surviving_bracket_ids=absence.get("surviving_exit_ids", []),
    )


def _local(fill: FillRecord, order: Row, account: str) -> Row:
    execution = fill.execution
    if execution.acctNumber not in ("", account) or not execution.execId:
        raise ValueError("Invalid execution identity")
    fee = fill.commission_report
    expense = fee.commission if fee else (fill.flex.expense if fill.flex else None)
    currency = (
        fee.currency if fee else (fill.flex.commission_currency if fill.flex else None)
    )
    return dict(
        exec_id=execution.execId,
        reference=order["reference"],
        con_id=fill.contract.conId,
        quantity=str(
            Decimal(str(execution.shares)) * {"BOT": 1, "SLD": -1}[execution.side]
        ),
        price=str(execution.price),
        currency=fill.contract.currency or None,
        expense=str(expense) if expense is not None else None,
        fee_currency=currency or None,
        realized_pnl=fee.realizedPNL if fee else None,
        time=_instant(execution.time),
        source=fill.source,
        order=order,
        api_ids=(
            [execution.orderId, execution.clientId, execution.permId]
            if fill.source == "api"
            else None
        ),
    )


def _query(start: datetime, end: datetime) -> Row:
    return {"fills": {"$elemMatch": {"execution_time": {"$gte": start, "$lt": end}}}}


def verify_plan(database: Any, start: datetime, end: datetime) -> Row:
    """Check the execution time index on the exact projected query."""
    result = database.command(
        "explain",
        {
            "find": "orders",
            "filter": _query(start, end),
            "projection": PROJECTION,
            "hint": INDEX,
        },
        verbosity="executionStats",
    )
    stats = result["executionStats"]
    stages = _json(stats["executionStages"])
    if "COLLSCAN" in stages or INDEX not in stages:
        raise ValueError("Expected indexed execution query")
    return dict(
        index=INDEX,
        returned=stats["nReturned"],
        keys=stats["totalKeysExamined"],
        documents=stats["totalDocsExamined"],
    )


def _store_report(
    db: sqlite3.Connection,
    rows: Iterable[FlexExecution],
    account: str,
    start: datetime,
    end: datetime,
) -> str:
    digest = hashlib.sha256()
    for execution in rows:
        if execution.account != account:
            raise ValueError("Wrong report account")
        row = _report(execution)
        body = _json(row)
        digest.update(body.encode())
        if not start <= execution.time_utc < end:
            continue
        key = execution.exec_id
        existing = db.execute(
            "SELECT report FROM evidence WHERE id=?", (key,)
        ).fetchone()
        if existing:
            if existing[0] != body:
                db.execute("UPDATE evidence SET conflict=1 WHERE id=?", (key,))
                db.execute("INSERT OR IGNORE INTO variants VALUES(?,?)", (key, body))
            continue
        db.execute(
            "INSERT INTO evidence(id,report,grp) VALUES(?,?,?)",
            (key, body, _json(row["group"])),
        )
        prefix, _, revision = key.rpartition(".")
        if prefix and revision.isdecimal():
            db.execute("INSERT INTO revisions VALUES(?,?)", (prefix, key))
    return digest.hexdigest()


def _classify(remote: Row | None, local: Row | None, covered: bool) -> str:
    if remote is None:
        return "local_only" if covered else "inconclusive"
    if remote["issues"]:
        return next(
            issue
            for issue in ("correction", "unsupported", "conflict")
            if issue in remote["issues"]
        )
    if local is None:
        return "report_only_unknown"
    if (
        remote["reference"]
        and local["reference"]
        and remote["reference"] != local["reference"]
    ):
        return "reference_conflict"
    if (
        remote["con_id"] != local["con_id"]
        or any(Decimal(remote[k]) != Decimal(local[k]) for k in ("price", "quantity"))
        or remote["time"][:19] != local["time"][:19]
        or (
            remote["currency"]
            and local["currency"]
            and remote["currency"] != local["currency"]
        )
    ):
        return "conflicting_economics"
    if (
        remote["expense"] is None
        or local["expense"] is None
        or not local["fee_currency"]
    ):
        return "missing_commission"
    if (
        Decimal(remote["expense"]) != Decimal(local["expense"])
        or remote["fee_currency"] != local["fee_currency"]
    ):
        return "fee_conflict"
    return "exact"


def _compatible(row: Row, order: Row) -> bool:
    return (
        row["con_id"] == order["con_id"]
        and ("BUY" if Decimal(row["quantity"]) > 0 else "SELL") == order["side"]
        and abs(Decimal(row["quantity"])) <= Decimal(order["size"])
        and row["time"][:19] >= order["submitted_at"][:19]
    )


def _mapping(db: sqlite3.Connection, orders: Any, account: str, mapping: Row) -> None:
    group = mapping["group"]
    keys = mapping["exec_ids"]
    if (
        mapping["account"] != account
        or not isinstance(keys, list)
        or not keys
        or len(set(keys)) != len(keys)
        or not isinstance(group, list)
        or len(group) != 2
        or not any(group)
        or type(mapping["order_id"]) is not int
        or not all(
            isinstance(mapping[k], str) and mapping[k].strip()
            for k in ("evidence", "reason")
        )
    ):
        raise ValueError("Invalid mapping")
    document = orders.find_one({"orderId": mapping["order_id"]}, PROJECTION)
    if not document:
        raise ValueError("Missing mapping order")
    order = _order(document, account)
    if order["reference"] or (order["active"] and not document.get("discrepancy")):
        raise ValueError("Mapping requires an unresolved legacy order")
    rows = db.execute(
        "SELECT id,report,local,conflict FROM evidence WHERE grp=?", (_json(group),)
    ).fetchall()
    if {r[0] for r in rows} != set(keys):
        raise ValueError("Mapping must cover the exact group")
    quantity = sum(
        Decimal(str(FillRecord.decode(f).execution.shares)) for f in document["fills"]
    )
    for key, body, local, conflict in rows:
        row = json.loads(body)
        if (
            local
            or conflict
            or row["issues"]
            or row["reference"]
            or not _compatible(row, order)
        ):
            raise ValueError("Conflicting operator attribution")
        quantity += abs(Decimal(row["quantity"]))
    if quantity > Decimal(order["size"]):
        raise ValueError("Mapping exceeds remaining quantity")
    attribution = dict(
        order=order,
        group=group,
        exec_ids=sorted(keys),
        evidence=mapping["evidence"],
        reason=mapping["reason"],
    )
    db.execute(
        "INSERT INTO mappings VALUES(?,?,?)",
        (_json(group), order["order_id"], _json(attribution)),
    )


def _review(orders: Any, account: str, row: Row) -> tuple[str, list[Row]]:
    if row["reference"]:
        matches = [
            _order(doc, account)
            for doc in orders.find({"orderRef": row["reference"]}, PROJECTION).limit(2)
        ]
        if len(matches) > 1:
            return "ambiguous_reference", matches
        if matches:
            return (
                "report_only_known"
                if _compatible(row, matches[0])
                else "conflicting_economics"
            ), matches
    else:
        matches = []
        for doc in orders.find({"terminated": False}, PROJECTION).batch_size(128):
            order = _order(doc, account)
            if (
                not order["reference"]
                and order["role"] in {"STOP_LOSS", "TAKE_PROFIT"}
                and _compatible(row, order)
            ):
                matches.append(order)
        return "report_only_unknown", matches
    return "report_only_unknown", []


def _totals(totals: Row, row: Row) -> None:
    totals["quantity"][str(row["con_id"])] += Decimal(row["quantity"])
    if row["expense"] is None:
        totals["missing_fees"] += 1
    else:
        totals["fees"][row["fee_currency"] or "unknown"] += Decimal(row["expense"])
    if row["realized_pnl"] is None:
        totals["unknown_pnl"] += 1


def audit(
    database: Any,
    *,
    account: str,
    start: datetime,
    end: datetime,
    zone: str,
    files: Iterable[Path],
    emit: Callable[[Row], None],
    recent: Iterable[FlexExecution] | None = None,
    mappings: Iterable[Row] = (),
    coverage: tuple[datetime, datetime] | None = None,
) -> Row:
    """Stream differences and return totals for the half-open UTC window.

    Args:
        database: Read-only Book database with the offline execution index.
        account: Exact account on both sources.
        start: Inclusive aware timestamp.
        end: Exclusive aware timestamp.
        zone: Report time zone.
        files: Execution CSV paths.
        emit: Consumer for each review row.
        recent: Optional explicitly requested recent report.
        mappings: Reviewed legacy attributions.
        coverage: Independently confirmed report interval, if known.
    """
    if not account.strip() or start >= end or (coverage and coverage[0] >= coverage[1]):
        raise ValueError("Invalid audit window")
    summary: Row = dict(
        start=_instant(start),
        end=_instant(end),
        timezone=zone,
        coverage=[_instant(v) for v in coverage] if coverage else None,
        publication_lag_possible=True,
        counts=Counter(),
        digests=[],
    )
    meta = database["state"].find_one(
        {"state_key": "book:current"},
        {"account": 1, "reset_at": 1, "schema_version": 1},
    )
    if (
        not meta
        or meta.get("account") != account
        or meta.get("schema_version") != BOOK_SCHEMA_VERSION
    ):
        raise ValueError("Unverified Book account")
    summary["reset_at"] = meta.get("reset_at")
    summary["plan"] = verify_plan(database, start, end)
    orders = database["orders"]

    @lru_cache(maxsize=256)
    def cutoff(owner: str) -> datetime | None:
        state = database["state"].find_one(
            {
                "state_key": {
                    "$in": ["signal_execution:" + owner, "contract_execution:" + owner]
                }
            },
            {"fill_recovery_cutoff": 1},
        )
        return (state or {}).get("fill_recovery_cutoff")

    with (
        TemporaryDirectory(prefix="haymaker-audit-") as directory,
        closing(sqlite3.connect(Path(directory) / "audit.db")) as db,
    ):
        db.executescript("""
        CREATE TABLE evidence(id TEXT PRIMARY KEY, report TEXT, local TEXT, grp TEXT, conflict INTEGER DEFAULT 0);
        CREATE INDEX groups_idx ON evidence(grp);
        CREATE TABLE variants(id TEXT, body TEXT, PRIMARY KEY(id,body));
        CREATE TABLE revisions(prefix TEXT,id TEXT PRIMARY KEY);
        CREATE TABLE mappings(grp TEXT PRIMARY KEY, order_id INTEGER UNIQUE, body TEXT);
        """)
        for path in files:
            if path.stat().st_size > 64 * 1024 * 1024:
                raise ValueError("Split large CSV reports before auditing")
            rows = parse_flex_csv(
                path.read_bytes(), account=account, report_timezone=zone
            )
            summary["digests"].append(_store_report(db, rows, account, start, end))
        if recent is not None:
            summary["digests"].append(_store_report(db, recent, account, start, end))
        if not summary["digests"]:
            raise ValueError("Missing report")
        summary["digests"].sort()
        db.execute("""UPDATE evidence SET conflict=2 WHERE id IN
            (SELECT id FROM revisions WHERE prefix IN
            (SELECT prefix FROM revisions GROUP BY prefix HAVING COUNT(*)>1))""")
        for doc in (
            orders.find(_query(start, end), PROJECTION).hint(INDEX).batch_size(128)
        ):
            order = _order(doc, account)
            for raw in doc["fills"]:
                if not start <= raw["execution_time"] < end:
                    continue
                fill = FillRecord.decode(raw)
                local = _local(fill, order, account)
                key = local["exec_id"]
                db.execute("INSERT OR IGNORE INTO evidence(id) VALUES(?)", (key,))
                if (
                    db.execute(
                        "UPDATE evidence SET local=? WHERE id=? AND local IS NULL",
                        (_json(local), key),
                    ).rowcount
                    != 1
                ):
                    raise ValueError("Duplicate local execution")
        for mapping in mappings:
            _mapping(db, orders, account, mapping)
        summary["mapping_digest"] = hashlib.sha256()
        for (mapped,) in db.execute("SELECT body FROM mappings ORDER BY grp"):
            summary["mapping_digest"].update(mapped.encode())
        summary["mapping_digest"] = summary["mapping_digest"].hexdigest()
        for side in ("local", "report"):
            summary[side] = dict(
                quantity=Counter(), fees=Counter(), unknown_pnl=0, missing_fees=0
            )
        digest = hashlib.sha256()
        for key, body, saved, conflict, attribution in db.execute(
            """SELECT id,report,local,conflict,body
            FROM evidence LEFT JOIN mappings USING(grp) ORDER BY id"""
        ):
            remote = json.loads(body) if body else None
            local = json.loads(saved) if saved else None
            if local:
                digest.update(saved.encode())
                _totals(summary["local"], local)
            if remote:
                _totals(summary["report"], remote)
            covered = bool(
                coverage
                and local
                and coverage[0] <= datetime.fromisoformat(local["time"]) < coverage[1]
            )
            kind = _classify(remote, local, covered)
            item: Row = dict(exec_id=key, local=local, report=remote)
            if conflict:
                kind = "correction" if conflict == 2 else "conflict"
                item["variants"] = [
                    json.loads(r[0])
                    for r in db.execute(
                        "SELECT body FROM variants WHERE id=? ORDER BY body", (key,)
                    )
                ]
            elif attribution:
                kind = "operator_attribution"
                item["mapping"] = json.loads(attribution)
            elif kind == "report_only_unknown":
                kind, item["review_orders"] = _review(orders, account, remote)
            owner_orders = [local["order"]] if local else item.get("review_orders", [])
            if attribution:
                owner_orders = [item["mapping"]["order"]]
            for order in owner_orders:
                if owner := order["owner"]:
                    order["fill_recovery_cutoff"] = cutoff(owner)
            summary["counts"][kind] += 1
            emit(dict(kind=kind, **item))
        summary["local_digest"] = digest.hexdigest()
    summary["outcome"] = (
        "differences" if set(summary["counts"]) - {"exact"} else "clean"
    )
    return summary


def main() -> int:
    """Write JSON lines. Return 0 for agreement, 1 for differences or 2 for invalid input."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("database", "account", "report-timezone"):
        parser.add_argument("--" + name, required=True)
    for name in ("start", "end"):
        parser.add_argument("--" + name, type=datetime.fromisoformat, required=True)
    parser.add_argument("--coverage", nargs=2, type=datetime.fromisoformat)
    parser.add_argument("--mapping", type=Path)
    parser.add_argument("--recent-query-id")
    parser.add_argument("--mongo-uri", default="mongodb://localhost:27017")
    parser.add_argument("files", type=Path, nargs="*")
    args = parser.parse_args()
    try:
        recent = None
        if args.recent_query_id:
            client = FlexClient(
                FlexSettings(
                    enabled=True,
                    query_id=args.recent_query_id,
                    report_timezone=args.report_timezone,
                )
            )
            recent = asyncio.run(client.fetch(args.account))
        with MongoClient(args.mongo_uri, tz_aware=True) as mongo:
            summary = audit(
                mongo[args.database],
                account=args.account,
                start=args.start,
                end=args.end,
                zone=args.report_timezone,
                files=args.files,
                recent=recent,
                coverage=args.coverage,
                mappings=json.loads(args.mapping.read_text()) if args.mapping else (),
                emit=lambda row: print(_json(row)),
            )
        print(_json(dict(summary=summary)))
        return 0 if summary["outcome"] == "clean" else 1
    except Exception:
        print(
            "Invalid input or unavailable audit source. Check the account, index, report and mapping.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
