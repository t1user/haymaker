# Stage 02. Give the simulated broker independent order quantities

## Scope and dependencies

After stage 01, change `tests/signal_execution_harness.py` and add small
direct tests in `tests/test_signal_execution_harness.py`. Keep the existing
`PositionBroker` entry point and real Trader, Controller and Book in pipeline
tests. No production changes.

## Problem to reproduce

`PositionBroker.fill()` currently chooses and bounds a fill with
`trade.remaining()`. That method counts only the fills on the visible Trade.
A three-contract stop with one execution before a reconnect can therefore
sell three more contracts after the earlier execution disappears from view.
The observed simulation ended short one, with four executed and minus one
remaining. A test broker that can do this cannot check recovery independently.

## Implementation

- Extend the existing quantity ledger with the minimum facts needed per
  simulated order. Keep a stable order ID, instrument or combo endpoints,
  side, effective quantity, executions and whether a remainder can execute.
  Use an independent ID counter so removing a Trade from session history
  cannot recycle an ID. Preserve explicit identifiers in manual-order tests.
  Carry these facts across `restarted()` now so the existing restart tests
  still work. Stage 05 changes the evidence visible to the new client.
- Record simple test data at submission and on explicit simulated broker
  changes. No snapshots of IB objects, no mirror of Book, no second
  implementation of the IB protocol. Never calculate broker quantities from
  Book, a Trade log, status or the currently visible fill list.
- Apply a new execution once by execution ID. Choose the default fill from
  the independently unfilled quantity. Reject excess or conflicting fills
  before changing any quantity or emitting events. A delivery replay must
  leave the simulated execution and position totals unchanged.
  Keep the ability to inject conflicting client evidence directly when
  testing Haymaker's response to inconsistent data.
- Track the original execution amounts and prices needed for cumulative
  test reports. A partial exit changes only the relevant holding. Keep
  adjustments to an OCA sibling separate from fills of the original order.
- Book a combo's economic movement once on the simulated endpoints using the
  submitted side and ratios. Later leg details for that execution supply
  evidence without a second movement. Preserve the ability to expose only
  leg details during recovery.
- Inventory tests that append manually created Trades or change quantities
  in place. Give legitimate external orders and broker changes explicit
  setup operations. Distinguish deliberately corrupt client evidence from
  an actual change at the broker. Keep test setup concise.

## Verification

Run the new file first, then the five-file selection in stage 01. Include
the following checks with no Controller where possible.

1. Buy three, sell one on the stop, lose the visible first fill, then fill
   the remainder. Exactly two sell, the account is flat and the cumulative
   fill is three. An explicit request for three more fails without side
   effects. Repeat with signs reversed.
2. Remove an order from visible history and submit another. The old ID is
   never reused. Replaying a fill or charging a fee does not move exposure.
3. Vary only the Trade status, its visible fills and its log. The simulated
   position, remaining capacity and weighted execution price remain unchanged.
4. Deliver both legs of a completed spread in either order. The independent
   positions stay constant after the aggregate movement. Preserve unrelated
   quantities on both expiries.

## Implementation notes

The ledger uses signed endpoint ratios, effective size and original execution
facts keyed by ID. The manual closes and the seeded stops in bounded recovery
now use `register_order`. The two inadequate stop setups use `resize`.
The incompatible regular close deliberately corrupts client terms. Stage 04
handles the partial exit's OCA change and stage 07 distinguishes conflicting
status from an oversized roll exit. No existing scenario was dropped.
