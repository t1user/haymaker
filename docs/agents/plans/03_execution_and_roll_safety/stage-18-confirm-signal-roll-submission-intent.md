# Stage 18. Confirm the signal roll checkpoint before sending a BAG

## Dependencies and recommendation

Stages 05, 09, 10 and 15 cover recovery, exit sequencing and the waiting
callbacks. This is the first proposed change for net signal rolls. Stage 20
will use one BAG for a group. A lost registration would then affect every
signal in that group.

Today `PLANNED` can lead straight to `_submit_roll`. A crash after the broker
accepts the order and before Book stores its ID can leave the same plan ready
to submit again. A queued write alone cannot distinguish these cases.
The recommendation costs one confirmed Book write per physical signal
spread. An interruption in the ambiguous interval can require review even
if the broker never saw an order.

## Implementation

1. In `haymaker/book/rolls.py` add a signal-only pre-submission stage,
   provisionally `SUBMITTING_ROLL`. Use the existing roll record, series,
   generation, endpoints and participant snapshot. No new collection or
   order ID. Keep `PLANNED` for work that has not entered submission.
   In this commit keep the current physical selection and participant
   index. Stage 20 makes the same transition once per nonzero group.
2. In `haymaker/book/core.py` use the shared `PersistenceWriter` confirmation
   path in `haymaker/book/persistence.py`. Expose a narrow way to resume
   after the exact roll mutation has been acknowledged. Use the sequence
   assigned when the outer Book operation ends. Handle a synchronous write
   that has already returned and a delayed queued write. Defer broker work
   until after the confirmation callback returns. Reuse existing failure
   handling. Keep broker calls, retry policy and timers out of Book.
   Do not drain the whole queue, poll an order ID that does not exist or
   register a second writer.
3. In `haymaker/components/execution/future_roll.py` let only the live
   continuation that requested this checkpoint submit. Consume it once.
   Re-read the current generation, stage, planned quantities, holding
   identities, safety reservations and connection state after confirmation.
   If a change precedes a known unsent order, discard the stale continuation
   and return to the existing eligibility checks. No stale callback may
   trade after suspension, reset, writer failure or a newer generation.
4. Submit through `Controller.trade`. Preserve synchronous validation,
   fresh reference, order registration and callback binding. In the same
   Book operation as the accepted order, bind its actual ID to the roll.
   Permit a direct transition to `ROLL_FILLED` if complete normalized
   evidence already exists. Otherwise use `ROLL_ORDER_ACTIVE`.
5. On recovery, rebind a verified recorded order. A restored submission
   checkpoint without provable order registration must stop automatic
   advancement for review. A repeated sync while the originating live
   continuation still owns the request must leave it alone. Losing that
   continuation makes the outcome uncertain. A timeout, missing cache
   entry or matching net alone cannot prove the BAG was never sent.
   Never infer ownership from a matching spread size. Preserve the path for
   definitive suppression. Zero-net price observation and contract execution
   do not use this new submission step.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_book_recovery_boundaries.py tests/test_future_roller.py tests/test_roll_end_to_end.py tests/test_controller.py`.

- Hold the writer confirmation. Exercise repeated discovery, recovery and
  adjustment callbacks. Assert zero submissions before confirmation and one
  after it. Check synchronous confirmation and immediate broker response.
- Interrupt before confirmation, after it but before registration, during
  the combined registration write and after registration. Restore fresh
  Book and Controller objects. Verify a missing ID in the ambiguous stage
  requires review. A prepared write must replay before recovery uses its ID.
- Fail the writer, suspend the workload and change an eligible holding
  while waiting. Verify no stale submission, leaked callback or repeated
  trade. Retain the existing contract execution tests.

Update root `AGENTS.md`, `haymaker/components/AGENTS.md` and
`docs/source/execution.rst` with the submission boundary and the evidence
an operator needs when registration cannot be verified.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
