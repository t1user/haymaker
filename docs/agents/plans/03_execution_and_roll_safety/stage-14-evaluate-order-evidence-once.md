# Stage 14. Reuse order evidence within one evaluation

## Dependencies and purpose

Stages 01, 04, 05 and 10 establish the protective, rejection and identity
cases this simplification must preserve. The branch review observed 21
`report_trade` calls, 26 `FillRecord.to_fill` calls and three
`execution_trade` calls in one synthetic fill path. Those counts describe
one fixture. The local duplication is reproducible in
`OrderInfo._incomplete_reason` and `Controller.check_commission_completion`,
which repeatedly reconstruct the same normalized evidence.

## Implementation

1. In `haymaker/book/orders.py` map the callers of `report_trade`,
   `execution_gap`, `fees_complete`, `execution_totals`, `commission_fills`
   and `commission_reports`. Keep inexpensive early returns for review,
   working, empty or unconfirmed orders. Construct a normalized report
   Trade once when an evaluation needs it. Compute quantities and
   chargeable fills once and pass those values to the remaining checks.
2. Prefer small pure helpers and local values. Keep the readable public
   queries for callers needing a single answer. Share the calculation in
   `_incomplete_reason`, `OrderStore._put` and
   `haymaker/controller/controller.py` where it avoids rebuilding.
   Reuse normalized fills during validity checks where safe. Limit the
   lifetime to one decision. Each mutation, commission, rebind or change
   of observed quantity must start a fresh evaluation.
3. Preserve the difference between `report_trade`, which uses observed
   status and normalized executions, and `execution_trade(extra_fills)`,
   which validates and merges extra evidence to derive status. Keep the
   highest verified quantity, execution key conflicts and economics checks.
   For BAGs retain aggregate quantity and price when available, balanced
   leg-only totals, explicit-leg fee selection and rejection of incomplete
   legs. Preserve executions and fees supplied by Flex separately from
   API commission reports. Stage 20 uses one set of totals for a shared
   BAG. Keep execution price in the quoted new-minus-old convention for
   both BUY and SELL orders. Check both aggregate and leg-only prices.
4. Keep report-ready time and offset, late fees, timeout behavior, one
   detached blotter offer, persistence ordering, revision guards, review
   reasons and termination eligibility unchanged. Avoid a persistent cache,
   a second fill index or serialized derived state. Keep conversion callers
   on the same supported interface.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_book.py tests/test_book_collections.py tests/test_book_recovery_boundaries.py tests/test_broker_parity.py tests/test_flex_recovery.py tests/test_controller.py tests/test_components_migration.py`
with fakes only.

- Compare before and after on the same synthetic callback sequence. Count
  reconstructions in one retirement check and one commission check as well
  as the complete path. Target at most one normalized Trade reconstruction
  per evaluation that needs it. Report measured counts. Avoid a brittle
  assertion on a global callback count or wall-clock time.
- Check empty cancellations, pending reports, duplicate and late fills,
  missing execution after Filled, rebind, Flex fees, BAG aggregate only,
  balanced explicit legs, mixed evidence and one missing leg. Mutate
  evidence between two calls and verify the second uses the new evidence.
- Compare persisted quantities, charges, readiness timestamp behavior,
  retirement and blotter offers with reporting enabled and disabled.
  Recovery must work with no blotter history. Run conversion tests with
  their fixtures only.

Document the lifetime and distinctions in internal docstrings. No user
behavior, storage format or new dependency is intended.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
