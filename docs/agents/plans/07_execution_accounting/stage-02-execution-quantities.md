# Stage 2. Calculate quantity and price once from executions

Depends on stage 1. Give Book and its consumers one calculation over
`OrderInfo.fills`. Preserve the existing order lifecycle and cancellation
sequence. A quantity calculation cannot mark a Trade done.

## Calculation

- In `haymaker/book/orders.py`, use one calculation for prospective validated
  records and the accepted records. For ordinary orders sum positive shares
  and divide total execution cost by executed shares for the weighted price.
  Return no average without executions. Preserve zero and negative prices.
  Compute on demand. Do not persist derived totals or add a cache.
  Sum decimal shares and execution costs before returning numeric quantity and
  weighted price. This preserves fractional quantities when checking the
  unfilled remainder.
- Expose executed and remaining quantities as magnitudes on the order.
  Keep signed exposure and signed working quantity explicit. Subtract
  accounted executions from the known positive size. A cancelled remainder
  can stop working without having executed. Never
  hide excess quantity by clamping it to zero. Use the same signed instruction
  in Book's fill validation, entry basis, `book/flex_recovery.py` and
  `Book.recover_flex_executions`. Keep Flex's decimal arithmetic.
- Retain the validation of identity, account, contract, side, execution
  economics and duplicate keys before committing additions. Replaying a fill
  may supply a fee. Only a new execution moves a holding. Keep order evidence
  and the resulting absolute owner state in one Book operation.
- For BAG quantity and spread price use aggregate executions when available.
  Preserve the balanced, ratio-adjusted leg-only fallback for recovery
  without aggregates. Do not add legs to aggregate totals. Keep chargeable
  legs separate. Do not introduce any wait for leg details to advance a roll.
  Physical roll movements in both execution modes are a separate correction
  outside Plan 07.

## Remove the synthetic execution Trade

Replace `execution_trade()` and its callers in `pending_partial_entry`,
`ProtectionState._with_entry`, bracket execution and the converter. Remove
the API that merges hypothetical additional fills into a Trade for calculation.
Import real missed executions through Book's existing recovery path.
Keep `report_trade()` only until its last consumers move in stage 3.
In `_complete_entry`, preserve the Controller's settlement decision. Use
accounted quantity to size protection for a completed entry or a reconciled
cancelled partial. Never fabricate a Filled status to invoke a bracket leg.

For built-in legs, use the held entry facts, actual held size and validated
inputs in both live and restart paths. Reuse `_entry_params` and `_build`.
Keep the position ID, real tick, OCA group and cumulative price adjustment
checks. A custom leg overriding Trade extraction or calling receives the
actual resident Trade. Document that its status can lag. Preserve the explicit
failure when a required Trade is unavailable or the proposed exit is invalid.

## Verification

One unit at 100 and two at 103 yield three at 102 on either side. A
completed Trade can have zero status quantities and average price. Compare
the saved entry basis with initial and restored protection. Both must use
the executions. Duplicate executions leave exposure unchanged. Conflicting
executions and invalid quantities still fail. Confirm BAG totals count each
spread once and Flex preserves exact quantities. Update the OrderInfo and
bracket extension documentation.
