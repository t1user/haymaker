"""Validate one exact reference group before any accounting change."""

from dataclasses import replace
from datetime import timedelta
from decimal import Decimal
from collections.abc import Sequence

import ib_insync as ibi

from ..flex_csv import FlexExecution
from .orders import FillRecord, FlexEvidence, OrderInfo
from .persistence import utc_now


def validated_records(
    info: OrderInfo, rows: Sequence[FlexExecution], account: str
) -> dict[str, FillRecord]:
    """Merge a single report group with resident evidence by execution ID."""
    order = info.trade.order
    contract = info.trade.contract
    records = info._fill_records()
    groups = {
        (r.flex.report_order_id, r.flex.brokerage_order_id, r.flex.raw_order_time)
        for r in info.fills
        if r.flex
    }
    groups.update(
        (row.report_order_id, row.brokerage_order_id, row.raw_order_time)
        for row in rows
    )
    if (
        len(groups) != 1
        or not info.orderRef.strip()
        or not account
        or order.account not in ("", account)
        or not contract.conId
        or contract.secType == "BAG"
        or info.role in {"UNKNOWN", "ROLL"}
        or info.review_reason
    ):
        raise ValueError("Unsupported or ambiguous Flex group")
    now = utc_now()
    for row in rows:
        if (
            row.issues - {"duplicate"}
            or not row.exec_id.strip()
            or row.account != account
            or row.order_reference != info.orderRef
            or not (row.brokerage_order_id.strip() or row.report_order_id.strip())
            or row.con_id != contract.conId
            or row.side != ("BUY" if info.signed_total_quantity > 0 else "SELL")
            or (
                row.currency and contract.currency and row.currency != contract.currency
            )
            or row.order_time_utc < info.submitted_at - timedelta(seconds=1)
            or not row.order_time_utc <= row.time_utc <= now
            or row.quantity == 0
            or (row.quantity > 0) != (row.side == "BUY")
            or Decimal(str(float(row.price))) != row.price
            or Decimal(str(float(abs(row.quantity)))) != abs(row.quantity)
        ):
            raise ValueError("Inconsistent Flex execution")
        evidence = FlexEvidence(
            report_order_id=row.report_order_id,
            brokerage_order_id=row.brokerage_order_id,
            raw_time=row.raw_time,
            raw_order_time=row.raw_order_time,
            report_timezone=row.report_timezone,
            code=row.code,
            currency=row.currency,
            commission=str(row.commission) if row.commission is not None else None,
            commission_currency=row.commission_currency,
        )
        record = FillRecord(
            source="flex",
            flex=evidence,
            deduplication_key=row.exec_id,
            contract=contract,
            time=row.time_utc,
            execution=ibi.Execution(
                execId=row.exec_id,
                acctNumber=account,
                time=row.time_utc,
                side="BOT" if row.side == "BUY" else "SLD",
                shares=float(abs(row.quantity)),
                price=float(row.price),
            ),
        )
        previous = records.get(row.exec_id) or info.pending_commissions.get(row.exec_id)
        if previous:
            if (
                not previous._same_execution(record.to_fill())
                or previous.execution.acctNumber not in ("", account)
                or (
                    previous.flex
                    and previous.flex != evidence
                    and (
                        previous.flex.commission is not None
                        or replace(
                            previous.flex,
                            commission=evidence.commission,
                            commission_currency=evidence.commission_currency,
                        )
                        != evidence
                    )
                )
            ):
                raise ValueError("Conflicting Flex execution")
            record = replace(previous, flex=evidence)
        records[row.exec_id] = record
    total = sum(Decimal(str(r.execution.shares)) for r in records.values())
    if max(total, Decimal(str(info.required_quantity))) > Decimal(
        str(abs(info.signed_total_quantity))
    ):
        raise ValueError("Excess Flex quantity")
    return records
