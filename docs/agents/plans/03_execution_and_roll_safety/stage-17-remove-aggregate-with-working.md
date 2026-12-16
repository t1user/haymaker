# Stage 17. Remove Book.aggregate_with_working

## Dependency and scope

This is an independent API removal. Assume strategies do not call
`Book.aggregate_with_working`. The reviewed branch has no in-scope caller.
The method combines a Contract's full filled position with optionally
model-filtered working quantities. Its filled component includes physical
roll movements. Its working-order filter for one expiry cannot match an
outstanding spread order on a BAG.

## Implementation

1. Remove `Book.aggregate_with_working` from `haymaker/book/core.py`.
   Check the current in-scope Python sources, tests, type stubs and public
   documentation for references. Delete obsolete imports and examples.
   Leave historical plans alone. Do not add a compatibility alias.
2. Keep `book.positions.filled_quantity(contract)` and `by_contract()`
   for physical exposure, including signed movements in an unfinished
   signal roll. Check `book.orders.outstanding_adjustments` for pending
   adjustments and `book.rolls.for_signal` or `book.rolls.for_contract` for
   roll reservations. Do not recreate the deleted calculation elsewhere.
3. Preserve `Book.effective_quantity(signal_key)` and stage 02's shared
   direction query. No change to quantities, stored data, model selection
   or broker submissions belongs in this commit.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_book.py tests/test_book_collections.py tests/test_execution_models.py tests/test_roll_end_to_end.py`.

- Confirm there are no remaining executable callers, imports or live
  documentation references. Keep tests focused on supported behavior.
- Retain the tests for signal effective quantity, concrete Contract
  exposure and order reservations in both execution modes. An unfilled
  order alone must never change physical holdings.

Check the Book query examples in `docs/source/execution.rst`. Update
only references that depend on the removed method.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
