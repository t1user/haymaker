"""Read execution-level Trade Confirmation CSVs without exposing report contents."""

from __future__ import annotations

import csv
import io
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_REQUIRED = {
    "ClientAccountID",
    "ExecID",
    "OrderReference",
    "OrderID",
    "BrokerageOrderID",
    "Conid",
    "Buy/Sell",
    "Quantity",
    "Price",
    "Commission",
    "CommissionCurrency",
    "Date/Time",
    "OrderTime",
    "TradeDate",
    "OrderType",
    "Code",
}


class FlexInputError(ValueError):
    """The report cannot be interpreted as executions for the requested account."""


@dataclass(frozen=True, repr=False)
class FlexExecution:
    """One report row, including signed amounts and unmodified report identifiers.

    Inspect issues before using a row. All rows for an affected execution ID
    carry its flags. Report order identifiers have no API identity semantics.
    """

    account: str
    exec_id: str
    order_reference: str
    report_order_id: str
    brokerage_order_id: str
    con_id: int
    side: str
    quantity: Decimal
    price: Decimal
    currency: str | None
    commission: Decimal | None
    commission_currency: str | None
    order_type: str
    code: str
    trade_date: date
    report_timezone: str
    raw_time: str
    time_utc: datetime
    raw_order_time: str
    order_time_utc: datetime
    source: Literal["file", "web"]
    line: int = field(compare=False)
    realized_pnl: Decimal | None = None
    issues: frozenset[str] = frozenset()


def _decimal(value: str) -> Decimal:
    if not re.fullmatch(r"[+-]?[0-9]+(?:[.,][0-9]+)?", value):
        raise FlexInputError("Invalid Flex decimal")
    return Decimal(value.replace(",", "."))


def _utc(value: str, zone: ZoneInfo) -> datetime:
    if not re.fullmatch(r"[0-9]{14}", value):
        raise FlexInputError("Invalid Flex timestamp")
    local = datetime.strptime(value, "%Y%m%d%H%M%S")
    # A gap has no round trip. A fold has two different UTC instants.
    candidates = {
        local.replace(tzinfo=zone, fold=fold).astimezone(UTC) for fold in (0, 1)
    }
    if len(candidates) != 1:
        raise FlexInputError("Ambiguous or nonexistent Flex timestamp")
    instant = candidates.pop()
    if instant.astimezone(zone).replace(tzinfo=None) != local:
        raise FlexInputError("Nonexistent Flex timestamp")
    return instant


def _execution(
    row: dict[str, str],
    account: str,
    zone: ZoneInfo,
    source: Literal["file", "web"],
    line: int,
) -> FlexExecution:
    if not account.strip() or row["ClientAccountID"] != account:
        raise FlexInputError("Unexpected Flex account")
    if not row["ExecID"].strip():
        raise FlexInputError("Missing Flex execution ID")
    if not re.fullmatch("[0-9]+", row["Conid"]) or not int(row["Conid"]):
        raise FlexInputError("Invalid Flex contract ID")
    side = row["Buy/Sell"]
    quantity = _decimal(row["Quantity"])
    if not ((side == "BUY" and quantity > 0) or (side == "SELL" and quantity < 0)):
        raise FlexInputError("Invalid Flex side or quantity")
    commission = _decimal(row["Commission"]) if row["Commission"] else None
    currency = row["CommissionCurrency"] or None
    if commission is not None and not (currency and currency.strip()):
        raise FlexInputError("Missing Flex commission currency")
    if not re.fullmatch("[0-9]{8}", row["TradeDate"]):
        raise FlexInputError("Invalid Flex trade date")
    return FlexExecution(
        account=account,
        exec_id=row["ExecID"],
        order_reference=row["OrderReference"],
        report_order_id=row["OrderID"],
        brokerage_order_id=row["BrokerageOrderID"],
        con_id=int(row["Conid"]),
        side=side,
        quantity=quantity,
        price=_decimal(row["Price"]),
        currency=row.get("CurrencyPrimary") or None,
        commission=commission,
        commission_currency=currency,
        order_type=row["OrderType"],
        code=row["Code"],
        trade_date=datetime.strptime(row["TradeDate"], "%Y%m%d").date(),
        report_timezone=zone.key,
        raw_time=row["Date/Time"],
        time_utc=_utc(row["Date/Time"], zone),
        raw_order_time=row["OrderTime"],
        order_time_utc=_utc(row["OrderTime"], zone),
        source=source,
        line=line,
    )


def _row_issues(row: dict[str, str]) -> set[str]:
    codes = set(re.findall("[A-Za-z]+", row["Code"]))
    issues = set()
    if (
        codes & {"Ca", "Co", "Rb"}
        or row.get("OrigTradeID")
        or row.get("OriginalTradeID")
    ):
        issues.add("correction")
    if codes & {"A", "Ep", "Ex", "GEA", "R", "T"}:
        issues.add("unsupported")
    detail = row.get("LevelOfDetail", row.get("LevelofDetail", "EXECUTION"))
    if detail.upper() not in ("EXECUTION", "EXECUTIONS"):
        issues.add("unsupported")
    kind = row.get("TransactionType", row.get("Transaction Type", "ExchTrade"))
    if kind.upper() not in ("EXCHTRADE", "TRADE"):
        issues.add("unsupported")
    # An IB revision can appear without the original in the selected window.
    revision = re.fullmatch(r".+[.][0-9]{2}[.]([0-9]{2})", row["ExecID"])
    if revision and int(revision[1]) > 1:
        issues.add("correction")
    return issues


def _records(data: bytes) -> Iterator[tuple[int, dict[str, str]]]:
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
    header = None
    trailer = False
    for fields in reader:
        if not any(value.strip() for value in fields):
            continue
        if header is None:
            header = fields
            if len(set(header)) != len(header) or not _REQUIRED.issubset(header):
                raise FlexInputError("Invalid Flex CSV header")
            continue
        label = fields[0].strip().lower()
        if label in ("query id", "token") and not any(fields[2:]):
            trailer = True
            continue
        if trailer or len(fields) != len(header):
            raise FlexInputError("Invalid Flex CSV row")
        yield reader.line_num, dict(zip(header, fields, strict=True))
    if header is None:
        raise FlexInputError("Missing Flex CSV header")


def parse_flex_csv(
    data: bytes,
    *,
    account: str,
    report_timezone: str,
    source: Literal["file", "web"] = "file",
) -> tuple[FlexExecution, ...]:
    """Parse one UTF-8 report and retain all execution evidence for review.

    Args:
        data: CSV bytes, for example from a local file.
        account: Exact expected ClientAccountID.
        report_timezone: IANA time zone selected for the report.
        source: Origin of the CSV.

    Returns:
        Rows in input order. A header alone yields an empty tuple. Check
        each row for duplicate, conflict, correction or unsupported issues.

    Raises:
        FlexInputError: For invalid input, mixed accounts or uncertain times.
    """
    rows: list[FlexExecution] = []
    first: dict[str, FlexExecution] = {}
    revisions: dict[str, str] = {}
    issues: dict[str, set[str]] = defaultdict(set)
    try:
        zone = ZoneInfo(report_timezone)
        for line, row in _records(data):
            execution = _execution(row, account, zone, source, line)
            key = execution.exec_id
            issues[key].update(_row_issues(row))
            if key in first:
                issues[key].add("duplicate" if first[key] == execution else "conflict")
            else:
                first[key] = execution
            # IB corrections change the digits after the final period.
            prefix, _, suffix = key.rpartition(".")
            if prefix and suffix.isdecimal():
                original = revisions.setdefault(prefix, key)
                if original != key:
                    issues[original].add("correction")
                    issues[key].add("correction")
            rows.append(execution)
    except FlexInputError:
        raise
    except (ValueError, OverflowError, csv.Error, ZoneInfoNotFoundError):
        raise FlexInputError("Malformed Flex CSV or invalid report time zone") from None
    return tuple(
        (
            replace(row, issues=frozenset(issues[row.exec_id]))
            if issues[row.exec_id]
            else row
        )
        for row in rows
    )
