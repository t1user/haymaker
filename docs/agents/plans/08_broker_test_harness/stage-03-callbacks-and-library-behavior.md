# Stage 03. Separate execution, status and commission delivery

## Scope and dependencies

Use the quantities from stage 02. Change `tests/signal_execution_harness.py`,
its direct tests, `tests/test_broker_parity.py` and the affected bracket and
roll tests. Keep normal calls to `await broker.fill(trade)` short.

## Implementation

1. Extend `test_wrapper_pending_submission_and_acknowledgement` and
   `test_local_cancellation_matches_ib`. Use a fresh disconnected `ibi.IB()`
   and stub only outbound client calls and ID allocation on that instance.
   Feed messages through its installed wrapper. Compare the events and values
   Haymaker uses. Leave library code, handlers and global classes alone.
2. Check local submission before acknowledgement. A local order ID exists,
   `permId` can be zero and the initial status need not supply a meaningful
   remainder. Remove the simulator's assumption that the initial status
   contains the order size. Exercise acknowledgement separately, including
   a permanent ID first visible on status. Compare `openTrades()` membership
   for `Inactive` and `PendingCancel` with the library's done states.
3. Split execution, status and fee delivery into small operations. Compose
   them in the usual helper. Today `defer_status` always delivers status, and
   `notify_events=False` still changes the client's Trade. Allow a test to
   stop after execution or supply a later status. Stage 05 covers executions
   unseen by the client. Retire flags as their last callers migrate.
4. For a live fill append the execution before the IB execution event and
   Trade fill event. Follow the operator's observed execution-before-status
   sequence. Do not add status-first live signal cases. Distinguish wrapper
   filtering of identical updates from a deliberate duplicate callback used
   to check idempotence. Keep delayed fees and BAG leg details independent.

## Correct the rejection examples

In `test_initial_stop_rejection_requires_review` and
`test_initial_stop_ordinary_cancellation` remove the hand-built 202 rejection
log. Compare against `wrapper.error` on a known working order. In the reviewed
library, 201 can append a log entry and emit cancellation events before
`errorEvent`. Code 202 alone emits a warning through `errorEvent` without
that transition. Deliver an actual cancellation separately. Preserve the
distinction between ordinary cancellation and rejection text, single-count
reporting, disabled trading and review on restart. Check each outcome after
the evidence that can actually trigger it. Align `PositionBroker.reject`
with the measured sequence.

Keep the blank-TIF 10349 wrapper example in `test_roll_end_to_end.py`.
Assert the submitted DAY order directly. Move the simulated response in
`day_preset` after submission returns. Keep local send exceptions separate.

## Verification

Run the direct tests and stage 01 selection. Check registration before
acknowledgement, fill before acknowledgement, immediate accounting without
terminal status and no additional quantity after a later status or fee.
A missing fee must still delay complete reporting. Record any production
dependency exposed by these checks under stage 07.

## Implementation notes

The simulator now feeds execution details, order status and rejection through
the installed wrapper. `execute` can stop before status and
`fill_with_delayed_status` retains the earlier delayed delivery scenarios.
`notify_events=False` remains only for the historical setups due in stage 05.

In `tests/test_broker_parity.py`, both original cancellation cases remain.
The wrapper submission test now has two variants. The original openOrder
path is `test_wrapper_pending_submission_and_acknowledgement[False]`.
The other variant first learns the permanent ID on status. Both filter
identical messages. Explicit repeated callbacks still exercise idempotence.

Run `test_wrapper_rejection_events[201]` and `[202]` with the same two
parameters of `test_initial_stop_rejection_requires_review` in
`tests/test_bracket_recovery.py`. The library cancels on 201 before
errorEvent. For 202 it emits only errorEvent. The rejection text alone
triggers review. The test delivers cancellation separately, as does
`test_initial_stop_ordinary_cancellation`. These replace fabricated log
entries and keep the restart, single-count and ordinary cancellation checks.
