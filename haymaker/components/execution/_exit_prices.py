"""Applicable order prices for initial, restored and rolled exits."""

from typing import Any

import ib_insync as ibi

from ... import misc

_EXIT_PRICES = {
    "lmtPrice",
    "auxPrice",
    "trailStopPrice",
    "trailingPercent",
    "triggerPrice",
    "adjustedStopPrice",
    "adjustedStopLimitPrice",
    "adjustedTrailingAmount",
    "adjustableTrailingUnit",
    "lmtPriceOffset",
}


def _exit_fields(kind: str, adjustment: str) -> dict[str, bool]:
    """Map applicable fields to whether they are absolute price levels."""
    fields = {}
    if kind in {"LMT", "STP LMT"}:
        fields["lmtPrice"] = True
    if kind in {"STP", "STP LMT"}:
        fields["auxPrice"] = True
    if kind in {"TRAIL", "FIX PEGGED"}:
        fields.update(trailStopPrice=True, auxPrice=False, trailingPercent=False)
    if kind == "STP LMT" or adjustment == "STP LMT":
        fields["lmtPriceOffset"] = False
    if adjustment:
        fields.update(triggerPrice=True, adjustedStopPrice=True)
        if adjustment == "STP LMT":
            fields["adjustedStopLimitPrice"] = True
        if adjustment == "TRAIL":
            fields.update(adjustedTrailingAmount=False, adjustableTrailingUnit=False)
    return fields


def _filter_exit_prices(options: dict[str, Any]) -> dict[str, bool]:
    if options.get("adjustedOrderType") in (None, "None"):
        options.pop("adjustedOrderType", None)
    fields = _exit_fields(options["orderType"], options.get("adjustedOrderType", ""))
    for name in _EXIT_PRICES - fields.keys():
        options.pop(name, None)
    return fields


def _translate_exit_prices(options: dict[str, Any], spread: float, tick: float) -> None:
    """Translate only applicable absolute prices, including zero and negative levels."""
    for name, absolute in _filter_exit_prices(options).items():
        if (
            absolute
            and options.get(name, ibi.util.UNSET_DOUBLE) != ibi.util.UNSET_DOUBLE
        ):
            options[name] = misc.round_tick(options[name] + spread, tick)
