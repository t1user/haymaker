# Stage 04. Serialize fill accounting and make blotter write-only

[Plan and shared checks](01-broker-order-identity.md) · Requires [03 · Confirm and recover ordered Book writes](03-confirmed-writes.md).

One PR, one commit. Suggested subject `Account for broker events synchronously and isolate reporting [llm]`.

## Outcome

A second fill sees all effects of the first even when Mongo is still processing the first write. Blotter can be disabled or fail independently. No live reporting path reads past reports.

## Callback ordering

1. Trace event registration in `haymaker/controller/controller.py`, including the error handler and the eventkit scheduling behavior. Make the accounting parts of `onExecDetailsEvent` and `onCommissionReport` synchronous, with the same discipline for status and modification. Update direct callers and tests that currently await them. Keep callbacks active throughout connection, startup, reconciliation and shutdown accounting. No hold or per-fill task.
2. Resolve and verify the resident identity before mutation. Reject genuine conflicts through the trading-disabled path. Keep the existing filters for known empty placeholders and unrelated entries embedded in a Trade. Stage 05 handles genuine unmatched live executions.
3. In `Book.apply_fill` normalize execution evidence, deduplicate within its `OrderInfo` and update state in one uninterrupted turn. Capture the stage 03 operation before returning. Duplicate evidence changes no quantity. A richer verified status, log or fee can still require a write. Treat conflicting economics under one execution identity as unresolved.
4. Keep IB requests, cancellation, bracket placement and roll advancement outside the accounting callback. Schedule follow-up work after accounting, recheck current ownership and target when it runs, and handle exceptions explicitly. Keep the existing deferred registration check for synchronous `newOrderEvent`.
5. Ignore a commission for an absent order. For a resident order validate account, execution and report. Persist real commission evidence even when blotter is disabled. If a valid fee arrives before the normalized fill, attach it to that resident order by execution ID, persist it and merge when the fill arrives. Never count the fee as proof of quantity. Drop this temporary association after merging. Keep duplicate reports idempotent.
6. Recheck completeness on fills, status, commission, rebind and reconciliation. Preserve `controller.commission_timeout` as a one-time diagnostic, default 30 seconds. Late evidence is valid. A fee-only delay keeps the order resident without stopping trading. Track the number and age of such orders.

## Reporting

- Extract execution totals and required commission checks from `haymaker/blotter.py` into the Book accounting code so reporting uses the same rules. For BAGs, validate ratios and use explicit leg fees when present. A missing fee differs from a reported zero.
- Compare the encoded and decoded `OrderInfo` to every field in `Blotter.log_trade`. Verify contract and symbol, side, type and order price, amount, weighted price, last fill time, broker IDs, commission, realized PnL, executions, Trade diagnostics, role, owner, position ID, model and parameters. The two report-generation fields `local_time` and `sys_time` are absent from current accounting. Capture one aware report-ready instant and its local offset on the completed order to reproduce both without reading blotter. Distinguish that instant from execution time.
- Remove the first-call `records()` read, `done_trades` history, unbounded live `_current_records` and Book's historical blotter query. Update callers, docs and tests in this commit. Suppress repeat emission using resident state. Offer one best-effort immutable row after required evidence is complete. A failed or duplicate row across a crash is acceptable. Keep explicitly buffered CSV output for offline callers. No blotter read, write or acknowledgement gates accounting.

## Acceptance

Run `.venv/bin/python -m pytest tests/test_controller.py tests/test_book.py tests/test_broker_parity.py tests/test_book_recovery_boundaries.py tests/test_signal_execution_end_to_end.py`.

Test actual event emission with two fills and a stalled writer, a fee arriving first, status arriving last, duplicate and late callbacks, BAGs, reconnect, failed optional output and a saver that raises on any read. Compare round-tripped order fields to the report with a fixed clock. Verify a disabled blotter still records every known fee.

Next step · [05 · Handle live exceptions and full manual closes](05-live-executions.md)
