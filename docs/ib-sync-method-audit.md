# ib_insync synchronous method audit

This audit tracks synchronous `ib_insync` calls that were reviewed for async
replacement.  It excludes the experimental dashboard.

## Replaced

- `haymaker/handlers.py`: `IB.accountSummary()` now awaits
  `IB.accountSummaryAsync()` in the connected event handler.

## Not replaced

- `haymaker/trader.py` calls `IB.placeOrder()`. The method has no async
  replacement. It returns a live `Trade` that the wrapper updates on events.
- `haymaker/trader.py` and `haymaker/controller/reset.py`:
  `IB.cancelOrder()` and `IB.reqGlobalCancel()` have no async replacements.
  Emergency reset uses concrete Contracts from the broker position cache
  without an additional qualification request.
- `haymaker/components/streamers.py` and `haymaker/components/execution/future_roll.py`:
  `IB.reqMktData()`, `IB.reqRealTimeBars()`, and `IB.reqTickByTickData()` are
  streaming subscription APIs with no async replacements.
- `haymaker/trader.py`, `haymaker/controller/sync_routines.py`,
  `haymaker/controller/sync_brackets.py`, `haymaker/controller/reset.py`,
  `haymaker/controller/controller.py`, `haymaker/controller/sync_coordinator.py`,
  `haymaker/runtime.py` and `haymaker/components/execution/`: `IB.openTrades()`,
  `IB.trades()`, `IB.fills()`, and `IB.positions()` read local wrapper state and
  do not have same-semantics async replacements.  Fresh broker verification
  should use request APIs such as `reqPositionsAsync()` where needed, as
  `sync_coordinator` already does.
