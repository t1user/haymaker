"""Compare the GC selector with stitched daily prices."""

from datetime import datetime

import ib_insync as ibi
import pandas as pd

import gold_selection  # noqa: F401  Register the GC rule before selection.
from haymaker.contract_selector import FutureSelector
from haymaker.enums import ActiveNext
from haymaker.stitcher import FuturesStitcher

dates = pd.bdate_range("2026-04-15", "2026-06-10")
frames = {}
for con_id, expiry, symbol, price in [
    (1, "20260626", "GCM6", 100),
    (2, "20260827", "GCQ6", 120),
    (3, "20261229", "GCZ6", 140),
]:
    future = ibi.Future("GC", expiry, "COMEX", conId=con_id, localSymbol=symbol)
    frames[future] = pd.DataFrame({"close": price}, index=dates)

offsets = dict(roll_bdays=7, roll_margin_bdays=2)
selector = FutureSelector.from_details(
    [ibi.ContractDetails(contract=c) for c in frames],
    today=datetime(2026, 5, 14),
    **offsets,
)
print(selector.active_contract.localSymbol, selector.next_contract.localSymbol)

history = FuturesStitcher(
    frames,
    roll_bdays=selector.roll_bdays,
    roll_margin_bdays=selector.roll_margin_bdays,
)
prices = history.data
early = FuturesStitcher(frames, selector=selector, which_contract=ActiveNext.NEXT)
for series in (history, early):
    rolls = series.inspect()
    if rolls is not None:
        print(
            rolls[["roll_day", "sync_point", "old_contract", "new_contract", "offset"]]
        )
