# Stage 4. Separate roll bracket decisions from broker actions

## Scope and dependencies

This proposed refactor builds on stage 3 and uses stage 1's partial exit
tests. It can ship separately. Keep one `SignalFutureRollExecutor` in
charge of checkpoints, listeners and reconnects. Extract only calculations
that can run on supplied evidence.

## Proposed change

1. In `haymaker/components/execution/`, add a private `_roll_brackets.py`.
   Move order construction from `_expected_order` and `_replacement_order`
   and the comparison in `_same_terms` there. Use the same construction
   rules for submission and verification. The executor supplies the frozen
   terms, OCA group and, for transfers, spread and verified destination
   tick. Preserve the original terms, strip submission identifiers, retain
   OCA type and keep `FIX PEGGED` reconstruction on the transfer path.
   Use stage 3's filters for restoration on the source Contract.
2. Extract the decision in `_check_group` for one participant. Pass the
   current roll, group, position, outstanding adjustment status and order
   evidence. Reuse the roll's identity checks and share the zero-fill
   rejection predicate with BAG verification. Preserve the holding checks
   in `_held`. Return readiness, a wait with any sibling ID to cancel,
   or a reason to block. The helper must never read Book, subscribe to
   events, write state or call Controller.
3. Keep the sequence in `future_roll.py`. The executor reads current
   records, binds listeners, checks the generation and phase, acts on
   the result and rechecks after broker work. Retain the writer confirmations
   before cancellation, BAG submission and bracket submission. Preserve
   stop-first submission, current callback ordering, timeout handling
   and fresh comparison on both expiries before release.
4. Keep `RollState._with_order` authoritative for durable outcomes and
   `Book.transfer_signal_position` responsible for logical transfer. Leave
   frozen terms, replacement IDs, participant cursor, signed movements,
   rejection recovery and missing-bracket policy with their owners.
   Update `docs/codebase-map.md` and the component guide to describe the
   boundary. Remove the moved methods and change direct tests to import
   the private functions. Keep the public API unchanged.

## Validation

- Exercise detached construction and comparison in
  `tests/test_future_roller.py`. Verify pending, ready and blocked results
  with no broker. Preserve the distinction between a rejected copy and a
  rejected restoration. Missing evidence, gaps, conflicting fills and
  partial fills during transfer still block.
- Run `tests/test_roll_end_to_end.py`. A full execution requests sibling
  cancellation before Filled. PendingCancel must wait without a resend.
  Require the winner's terminal evidence and confirmed cancellation.
  Only a proven zero-fill BAG rejection allows source restoration. Leave
  the rejected roll blocked for review.
- Check durable freeze, restart at the saved cursor, interrupted batches,
  stale callbacks and group exit races. Compare submitted and cancelled
  order IDs, OCA membership, positions on both expiries and final roll
  state. No additional broker reads, waits, listeners or persistence
  operations should be needed.
- Rerun bracket recovery and both execution modes' end-to-end tests.
  For each implementation stage follow the repository checks for pytest,
  mypy, Black and affected documentation before committing.
