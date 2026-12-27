"""Applicable order prices for initial, restored and rolled brackets."""

from collections.abc import Mapping
from decimal import Decimal
from typing import Any

import ib_insync as ibi

from ... import misc

_BRACKET_PRICES = {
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


def _bracket_price_fields(
    options: Mapping[str, Any], *, transfer: bool
) -> dict[str, bool]:
    """Map applicable fields to whether they are absolute price levels."""
    kind = options["orderType"]
    adjustment = options.get("adjustedOrderType")
    if adjustment == "None":
        adjustment = None
    fields = {}
    if kind in {"LMT", "STP LMT"}:
        fields["lmtPrice"] = True
    if kind in {"STP", "STP LMT"}:
        fields["auxPrice"] = True
    if kind in {"TRAIL", "FIX PEGGED"}:
        fields.update(trailStopPrice=True, auxPrice=False, trailingPercent=False)
    if transfer:
        if not fields:
            raise ValueError(
                f"Unsupported bracket order type for price translation: {kind!r}"
            )
        if adjustment and adjustment not in {"STP", "STP LMT", "TRAIL"}:
            raise ValueError(
                f"Unsupported bracket adjustment for price translation: {adjustment!r}"
            )
    if kind == "STP LMT" or adjustment == "STP LMT":
        fields["lmtPriceOffset"] = False
    if adjustment:
        fields.update(triggerPrice=True, adjustedStopPrice=True)
        if adjustment == "STP LMT":
            fields["adjustedStopLimitPrice"] = True
        if adjustment == "TRAIL":
            fields.update(adjustedTrailingAmount=False, adjustableTrailingUnit=False)
    return fields


def _filter_bracket_prices(options: dict[str, Any]) -> None:
    """Validate copied instructions and discard inapplicable broker price fields."""
    if options.get("adjustedOrderType") in (None, "None"):
        options.pop("adjustedOrderType", None)
    fields = _bracket_price_fields(options, transfer=True)
    for name in _BRACKET_PRICES - fields.keys():
        options.pop(name, None)


def _round_bracket_prices(
    options: dict[str, Any], tick: float, *, spread: float = 0
) -> None:
    """Round absolute levels without removing fields supplied by a custom leg."""
    for name, absolute in _bracket_price_fields(options, transfer=bool(spread)).items():
        if (
            absolute
            and options.get(name, ibi.util.UNSET_DOUBLE) != ibi.util.UNSET_DOUBLE
        ):
            level = options[name]
            if spread:
                level = Decimal(str(level)) + Decimal(str(spread))
            options[name] = misc.round_tick(level, tick)
