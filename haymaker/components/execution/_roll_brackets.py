"""Construct and verify one participant's roll exits using supplied evidence."""

from collections.abc import Mapping
from dataclasses import dataclass, replace

import ib_insync as ibi

from ... import misc
from ...book import OrderInfo, RollParticipant, RollState, SignalPosition
from ...book.rolls import ProtectionTerms, RollBrackets
from ._exit_prices import _filter_exit_prices, _translate_exit_prices


def _zero_rejection(info: OrderInfo) -> bool:
    return info.rejected and not info.fills and not info.unsettled


def _transfer_terms(term: ProtectionTerms) -> ProtectionTerms:
    """Resolve the distance of an adjusted IB trail before cancelling it."""
    if term.options.get("orderType") != "FIX PEGGED":
        return term
    options = dict(term.options)
    params = term.params
    amount = options.get("adjustedTrailingAmount")
    if amount in (None, 0, ibi.util.UNSET_DOUBLE):
        multiple = params.get("trail_multiple") or params.get("adjusted_multiple")
        if not multiple or not params.get("sl_points") or not params.get("min_tick"):
            raise ValueError("Missing FIX PEGGED trailing distance")
        amount = misc.round_tick(multiple * params["sl_points"], params["min_tick"])
    options.update(orderType="TRAIL", auxPrice=amount)
    options.pop("adjustedOrderType", None)
    _filter_exit_prices(options)
    return replace(term, options=options)


def _replacement_order(
    info: ProtectionTerms,
    roll_price: float,
    oca_group: str,
    tick: float | None,
) -> ibi.Order:
    """Prepare a fresh exit from the instructions frozen before cancellation."""
    options = dict(_transfer_terms(info).options, ocaGroup=oca_group)
    if tick is None:
        _filter_exit_prices(options)
        return ibi.Order(**options)
    _translate_exit_prices(options, roll_price, tick)
    return ibi.Order(**options)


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
) -> _GroupDecision:
    key = group.participant.signal_key
    contract = state.old_contract if group.restoring else state.new_contract
    size = abs(group.participant.filled_quantity)
    orders = []
    for role in group.terms:
        info = evidence.get(group.replacements.get(role, 0))
        if (
            not info
            or not state._matches(info, role)
            or info.execution_gap()
            or info.review_reason
            or info.discrepancy
            or info.signal_key != key
        ):
            return _GroupDecision(reason=f"Unverified {role} for {key}")
        orders.append(info)
    filled = [info for info in orders if info.fills]
    if filled:
        if (
            len(filled) != 1
            or not position
            or position.filled_quantity
            or position.contract != contract
            or filled[0].executed_quantity != size
        ):
            remaining = {i.orderId: i.signed_working_quantity for i in orders}
            return _GroupDecision(
                reason=f"Partial or conflicting exit for {key}, check excess working quantities {remaining}"
            )
    elif not _holding_matches(group.participant, contract, position, adjusting):
        return _GroupDecision(reason=f"Holding changed for {key}")
    # Cancel a sibling on full execution. Release only after both orders settle.
    cancel_id = None
    ready = not filled or filled[0].terminal
    for info in orders:
        if info.fills:
            continue
        status = info.trade.orderStatus.status
        if _zero_rejection(info) and not group.restoring:
            continue
        if filled and info.cancelled and not info.required_quantity:
            continue
        if status in {"PendingCancel", "PendingSubmit"}:
            ready = False
        elif (
            status not in {"Submitted", "PreSubmitted"}
            or info.signed_working_quantity != -group.participant.filled_quantity
            or info.trade.order.action
            != ("SELL" if group.participant.filled_quantity > 0 else "BUY")
        ):
            return _GroupDecision(reason=f"Unconfirmed {info.role} for {key}")
        if filled and status != "PendingCancel":
            cancel_id = info.orderId
            ready = False
    return _GroupDecision(ready, cancel_id)
