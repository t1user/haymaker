# Stage 11. Remove unused reconciliation paths and redundant tests

## Scope and dependencies

After stages 01, 02 and 10, keep one live execution callback and the existing
Book recovery path. Preserve the different rules for admitting live orders
and reconciling known resident orders. Limit deletions to code whose callers
and tests have been checked.

## Implementation

- In `haymaker/controller/controller.py`, confirm that
  `account_cached_execution` still has no callers. Remove that method and
  the `live` branch in `_account_execution`. Keep the remaining logic in
  `onExecDetailsEvent` or a focused helper. Preserve synchronous validation,
  manual admission, review evidence, fee handling and trading disablement.
- Keep cached executions on the existing `OrderSync.recover_terminal_orders`
  and `Book.recover_terminal_executions` path. Remove the test-only
  `recovered_terminal_fills` flag in `haymaker/controller/sync_routines.py`.
  Preserve `recovered_fills` and the fresh comparison it requests. Check actual
  recovered evidence and idempotence in the affected tests.
- In `tests/test_bounded_recovery.py`, remove the archive-size axis and its
  unused `range`. It changes only an assertion and failure text. Keep the
  strict filtered query, exact decoded row count, session sizes, bounded
  resident state and guard against additional reads. True archive scaling
  belongs to the existing opt-in benchmark.
- In `tests/test_broker_parity.py`, remove redundant synthetic zero-ID
  `newOrderEvent` combinations. The installed `IB.placeOrder` assigns the ID
  before emitting that event. Retain the zero-ID safety rule, genuine
  execution and commission cases and stage 01's sparse completed responses.
  Preserve identity conflicts, early fees, interrupted writes, overlapping
  BAG and leg evidence and cancellation races.
- Check `docs/recovery-verification.md` and `docs/codebase-map.md` for claims
  about removed paths or what the fake archive measures. Correct any such
  claims without publishing historical test counts.

## Validation

Run `tests/test_controller.py`, `tests/test_broker_parity.py`,
`tests/test_bounded_recovery.py` and `tests/test_book_recovery_boundaries.py`.
Check that unknown live executions still stop trading, unknown historical
executions cannot create an order and known cached executions are accounted
once. Verify no remaining references to the deleted APIs or flag in their
callers. Confirm clean reconnect still avoids accounting and blotter reads.
