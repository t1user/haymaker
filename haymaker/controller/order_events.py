"""Interpret broker outcomes and offer completed orders for reporting."""

import logging

import ib_insync as ibi

from haymaker.book import Book
from haymaker.book.orders import OrderFailure, OrderInfo, cancellation_error

log = logging.getLogger(__name__)


def submission_rejected(code: int, message: str) -> bool:
    """Recognize explicit refusals, including the refusal form of warning 202."""
    return code in {109, 111, 201} or (
        code == 202 and "YOUR ORDER IS NOT ACCEPTED" in message.upper()
    )


def order_failure(
    info: OrderInfo, trade: ibi.Trade, *, code: int = 0, message: str = ""
) -> OrderFailure | None:
    """Classify a new failure before accounting releases any dependent work.

    For an order error ib_insync writes a log entry, emits Cancelled, then
    emits errorEvent. Warning 202 can arrive via errorEvent alone. Code 10349
    is a TIF preset notification observed before a subsequent submission.
    """
    if info.review_reason or info.rejected:
        return None
    if not code:
        code = cancellation_error(trade)
    inactive = trade.orderStatus.status == ibi.OrderStatus.Inactive
    if not code and not (inactive and (info.initial_stop or info.is_restoration)):
        return None
    if code == 10349:
        return None

    rejected = submission_rejected(code, message)
    reason = None
    unsafe = False
    if not rejected and code:
        reason = "Unconfirmed order outcome"
        unsafe = True
    elif info.initial_stop:
        reason = "Initial stop rejected"
        unsafe = True
    elif info.is_restoration:
        reason = f"Restored {info.role} rejected"
        unsafe = info.role == "STOP_LOSS"
    if reason:
        reason = (
            f"{reason} for {info.signal_key!r} position={info.position_id} "
            f"orderId={info.orderId} code={code or 'Inactive'}"
        )
        log.error("%s", reason)
    return OrderFailure(
        rejection_code=code if rejected else None,
        review_reason=reason,
        unsafe=unsafe,
    )


def report_completed_order(book: Book, info: OrderInfo) -> None:
    """Offer a completed order to the blotter once, including after a restart."""
    blotter = book.blotter
    if (
        not info.terminal
        or blotter is None
        or info.report_offered
        or info.report_ready_at is None
    ):
        return
    info.report_offered = True
    try:
        blotter.log_trade(info)
    except Exception:
        log.exception("Blotter write failed for orderId=%s", info.orderId)
