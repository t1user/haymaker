"""Construct and verify one participant's roll exits using supplied evidence."""

from collections.abc import Mapping
from dataclasses import dataclass

import ib_insync as ibi

from ... import misc
from ...book import OrderInfo, RollParticipant, RollState, SignalPosition
from ...book.rolls import ProtectionTerms, RollBrackets
from ._exit_prices import _exit_fields, _filter_exit_prices, _translate_exit_prices


def _same_terms(info: OrderInfo, expected: ibi.Order) -> bool:
    order = info.trade.order
    return info.broker_size(info.trade) == expected.totalQuantity and all(
        getattr(order, name) == getattr(expected, name)
        for name in (
            "action",
            "orderType",
            "tif",
            "outsideRth",
            "ocaGroup",
            "ocaType",
            "adjustedOrderType",
            *_exit_fields(expected.orderType, expected.adjustedOrderType),
        )
    )


def _zero_rejection(info: OrderInfo) -> bool:
    return (
        info.trade.orderStatus.status in {"Cancelled", "ApiCancelled"}
        and info.rejected
        and not (
            info.fills
            or info.trade.fills
            or info.required_quantity
            or info.trade.orderStatus.filled
            or info.execution_gap()
            or info.review_reason
            or info.discrepancy
        )
    )


def _replacement_order(
    info: ProtectionTerms,
    roll_price: float,
    oca_group: str,
    tick: float,
) -> ibi.Order:
    options = ibi.util.dataclassNonDefaults(info.order)
    for key in (
        "orderId",
        "permId",
        "softDollarTier",
        "clientId",
        "orderRef",
        "transmit",
        "parentId",
        "parentPermId",
    ):
        options.pop(key, None)
    options["ocaGroup"] = oca_group
    if info.order.ocaType:
        options["ocaType"] = info.order.ocaType
    if options.get("orderType") == "FIX PEGGED":
        options["orderType"] = "TRAIL"
        options["auxPrice"] = misc.round_tick(
            (info.params.get("trail_multiple") or info.params.get("adjusted_multiple"))
            * info.params["sl_points"],
            info.params["min_tick"],
        )
    _translate_exit_prices(options, roll_price, tick)
    return ibi.Order(**options)


def _expected_order(
    group: RollBrackets, term: ProtectionTerms, spread: float | None, tick: float | None
) -> ibi.Order:
    if group.restoring:
        options = ibi.util.dataclassNonDefaults(term.order)
        _filter_exit_prices(options)
        return ibi.Order(
            **{
                **options,
                "orderId": 0,
                "permId": 0,
                "clientId": 0,
                "orderRef": "",
                "parentId": 0,
                "parentPermId": 0,
                "ocaGroup": group.oca_group,
                "transmit": True,
            }
        )
    if tick is None or spread is None:
        raise ValueError("Missing destination tick or spread")
    return _replacement_order(term, spread, group.oca_group, tick)


def _holding_matches(
    member: RollParticipant,
    contract: ibi.Contract,
    position: SignalPosition | None,
    adjusting: bool,
) -> bool:
    if not position or position.filled_quantity != member.filled_quantity or adjusting:
        return False
    return not member.filled_quantity or (
        position.contract == contract
        and position.position_id == member.position_id
        and position.execution_model_name == member.execution_model_name
    )


@dataclass(frozen=True)
class _GroupDecision:
    ready: bool = False
    cancel_id: int | None = None
    reason: str | None = None


def _check_group(
    state: RollState,
    group: RollBrackets,
    position: SignalPosition | None,
    adjusting: bool,
    evidence: Mapping[int, OrderInfo],
    tick: float | None,
) -> _GroupDecision:
    key = group.participant.signal_key
    contract = state.old_contract if group.restoring else state.new_contract
    size = abs(group.participant.filled_quantity)
    orders = []
    for role, term in group.terms.items():
        info = evidence.get(group.replacements.get(role, 0))
        if (
            not info
            or not state._matches(info, role)
            or info.execution_gap()
            or info.review_reason
            or info.discrepancy
            or not _same_terms(
                info,
                _expected_order(group, term, state.reference_price, tick),
            )
        ):
            return _GroupDecision(reason=f"Unverified {role} for {key}")
        orders.append(info)
    filled = [info for info in orders if info.fills]
    if filled:
        if (
            len(filled) != 1
            or (filled[0].terminal and not group.filled)
            or not position
            or position.filled_quantity
            or position.contract != contract
            or sum(f.execution.shares for f in filled[0].fills) != size
        ):
            remaining = {i.orderId: i.trade.remaining() for i in orders}
            return _GroupDecision(
                reason=f"Partial or conflicting exit for {key}, check excess working quantities {remaining}"
            )
    elif not _holding_matches(group.participant, contract, position, adjusting):
        return _GroupDecision(reason=f"Holding changed for {key}")
    # Execution accounting precedes Filled. Cancel the sibling now, but
    # keep the roll until the winner's status also confirms completion.
    cancel_id = None
    ready = not filled or group.filled
    for info in orders:
        if info.fills:
            continue
        status = info.trade.orderStatus.status
        if _zero_rejection(info) and not group.restoring:
            continue
        if (
            filled
            and status in {"Cancelled", "ApiCancelled"}
            and not info.required_quantity
        ):
            continue
        if status in {"PendingCancel", "PendingSubmit"}:
            ready = False
        elif (
            status not in {"Submitted", "PreSubmitted"}
            or info.trade.orderStatus.remaining != size
            or info.trade.remaining() != size
        ):
            return _GroupDecision(reason=f"Unconfirmed {info.role} for {key}")
        if filled and status != "PendingCancel":
            cancel_id = info.orderId
            ready = False
    return _GroupDecision(ready, cancel_id)
