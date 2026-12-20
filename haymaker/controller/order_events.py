"""Interpret order failures before cancellation can release other work."""

import logging

import ib_insync as ibi

from haymaker.book import Book, OrderInfo
from haymaker.book.orders import cancellation_error

log = logging.getLogger(__name__)


def submission_rejected(code: int, message: str) -> bool:
    """Recognize explicit refusals, including the refusal form of warning 202."""
    return code in {109, 111, 201} or (
        code == 202 and "YOUR ORDER IS NOT ACCEPTED" in message.upper()
    )


def record_failure(
    book: Book, info: OrderInfo, trade: ibi.Trade, *, code: int = 0, message: str = ""
) -> bool:
    """Record a new failure once, before status listeners or sync can act.

    For an order error ib_insync writes a log entry, emits Cancelled, then
    emits errorEvent. Warning 202 can arrive via errorEvent alone. Code 10349
    is a TIF preset notification observed before a subsequent submission.
    """
    if info.review_reason or info.rejected:
        return False
    if not code:
        code = cancellation_error(trade)
    inactive = trade.orderStatus.status == ibi.OrderStatus.Inactive
    if not code and not (inactive and (info.initial_stop or info.is_restoration)):
        return False
    if code == 10349:
        return False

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
    book.record_order_failure(
        info,
        trade,
        rejection_code=code if rejected else None,
        review_reason=reason,
        unsafe=unsafe,
    )
    return True


def bind_status(
    book: Book, info: OrderInfo, trade: ibi.Trade, *, during_sync: bool
) -> None:
    """Use the same outcome for live callbacks and recovered orders."""
    if not record_failure(book, info, trade):
        book._rebind_known_trade(info, trade, during_sync=during_sync)
