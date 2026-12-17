# Stage 3. Treat the execution timestamp comparison as informational

## Scope and dependencies

Independent of the TIF change. This decision covers the timestamp comparison in
`Book._verify_new_executions` for every caller. In the reviewed December sessions the
broker timestamps of ordinary executions preceded local receipt by about one hour. The
cause remains unknown.

## Implementation

- In `haymaker/book/core.py`, retain the reset and correction cutoffs, the applicable
  position-change times and the existing execution-time fallback. When a new execution
  is at or before any applicable boundary, replace the "predates a reset, correction
  or position change" exception with one `log.info` per new execution. Include order
  ID, execution key, execution time, evidence time and the boundary name and time.
  Only label a timestamp as receipt time when its source establishes that.
- Continue the normal validation, accounting and persistence path. This comparison
  alone must never skip the fill, demand review, stop trading or request recovery. Use
  the existing deduplication path. Preserve the timestamps as received.
- Keep the separate discrepancy versus correction guard, Flex ownership and report
  checks, missing-owner failures, account, Contract, side and quantity validation. A
  real broker position mismatch still follows the configured reconciliation policy.
- Update the method documentation, `docs/source/execution.rst` and root `AGENTS.md`. A
  genuinely old, previously unseen execution can now move exposure. A timestamp alone
  cannot establish whether a previous correction already accounted for it.

## Validation

Run `tests/test_book.py`, `tests/test_book_recovery_boundaries.py`,
`tests/test_broker_parity.py` and `tests/test_flex_recovery.py`.

Replace timestamp-only rejection expectations with INFO and accounting assertions for
both modes, correction, position change, equality and cold recovery. Use valid
quantities so an independent overfill cannot mask the result. Verify the one-hour
post-reset case through Controller, no safety latch, one durable quantity change after
replay and no log for a later timestamp. Keep the tests for an actual correction
conflict and invalid economics.
