# Stage 3. Report directly from accounted fills

Depends on stage 2. Remove the second manufactured Trade used for reporting.
Preserve public blotter fields and the existing fee and persistence guarantees.

## Consumers

- Replace `report_trade()`, temporary Trades made with `replace(..., fills=...)`
  and their quantity calculations in `book/orders.py`, `book/rolls.py`,
  `controller/sync_routines.py`, `blotter.py` and the standalone converter.
  Use the stage 2 calculation for prices, gap diagnostics and roll spreads.
- Select chargeable records directly. Explicit BAG legs supply their fees
  once the required legs are present. Preserve the existing aggregate-only
  case and separate Flex fee provenance. Keep early reports keyed by execId
  until the corresponding execution is accounted. A fee cannot move quantity.
- Share the chargeable records and completeness check across reporting,
  fee timers and retirement. Keep the decisions to advance execution, offer
  a report and evict an order separate. Preserve actual commissions, the
  first report-ready instant and offset, late reports, and at most one offer
  per resident order. Reporting remains optional.
- Keep the existing lifecycle requirements for reporting and retirement.
  A commission can reach a cached Fill without a live callback. Use the
  existing reconciliation path to collect it by execution ID. Never require
  a live commission event, replay one locally or patch the wrapper.
- Build the blotter's accounting fields and fill list from Book including
  accepted IDs. Serialize the original Trade as diagnostics. Its session
  fills may be incomplete. Never substitute an enriched Trade for it or
  rewrite its Order class. Preserve the normalized fill list even when the
  Trade carries only the latest session. Check consumers of the diagnostic field
  and document the distinction in `docs/source/execution.rst`.
  The blotter uses the accepted order ID and permanent ID. Keep Flex fees as
  their own evidence. Report API commission and realized P&L when every
  chargeable fill has an API report.

## Verification

Compare the reported amount, price, fills and fees with Book after a
restart where the current Trade lacks earlier fills. Repeated fees and syncs
produce at most one row. A cached fee recovered during sync has the same
effect as a live report. Verify durable fees with the blotter disabled and
no double counting of BAG and leg charges. The live Trade stays unchanged.
Confirm no production callers of either synthetic Trade helper remain.
