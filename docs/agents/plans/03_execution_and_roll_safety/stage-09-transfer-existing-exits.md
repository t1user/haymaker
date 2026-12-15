# Stage 09. Transfer the exits that exist on an established holding

## Dependencies and decision

Stages 04, 06, 07 and 08 cover initial failure, exit identity, target transfer
and prompt reconciliation. This stage implements the normal and restart
paths in `.scratch/roll-bracket-handoff.md`. On this branch the BAG can fill
and Book can move the holding before `_after_roll_fill` blocks for a missing
stop. Requiring a stop before submitting the BAG would strand that holding
on the expiring Contract.

The agreed rule is to roll the established holding and copy its confirmed
working exits. This table describes the executor's work before Controller
applies policy.

| Old Contract | Destination |
| --- | --- |
| Stop and take-profit | Transfer the stop first, then the take-profit in the same new OCA group |
| Stop only | Transfer the stop alone |
| Take-profit only | Transfer the take-profit independently with a valid new OCA identity |
| Neither | Finish the participant without sending an exit |

## Implementation

1. Limit the change to `SignalFutureRollExecutor` in
   `haymaker/components/execution/future_roll.py` and its Book support.
   In `_refresh_pending` and `_verify_waiting_stop` distinguish a completed
   OPEN awaiting its first installation from an established position.
   Keep the model responsible for initial recovery on the held Contract
   when an OPEN finishes during `WAITING_FOR_ACTIVE_WORK`. Verify that stop
   before moving the new holding. An earlier installation followed by a
   confirmed cancellation, or waiting on another participant, creates no
   new stop prerequisite. Preserve quantity refresh, flat skips, ownership,
   manual-close checks and the existing physical allocation in this commit.
   Keep the exit transfer independent of how the executor obtains the
   spread. Stage 20 supplies a single result for the whole group.
2. Before treating a role as absent, check resident order outcomes. An
   unknown cancellation, gap, conflicting position or ambiguous ownership
   cannot qualify as absence. Check old exit terms against the old Contract
   and participant before using them. Recheck after movement. Keep existing
   checks for the current generation, signed endpoint movements, normalized
   BAG or explicit legs and reference price.
3. Save detached `ProtectionTerms` by role, signed spread and old IDs before
   the first cancellation. In `haymaker/book/rolls.py` use
   `RollState._matches_old_exit` and `_with_order` to release only verified
   cancellations. Keep order evidence and the dependent roll update in
   the same Book operation. Handle synchronous cancellation advancing the
   stage. Defer replacement until every saved old ID is resolved.
   Keep the logical holding on the old Contract until that confirmation.
   Book already projects the physical movement during an unfinished roll.
   This ordering lets Book account for an old exit filling during cancellation
   on its actual Contract. Recheck the participant before calling
   `Book.transfer_signal_position`. Require `CANCELLING_PROTECTION`
   with the saved old ID list cleared by confirmation. An empty exit set
   satisfies this step immediately. Update the stage 07 tests to exercise
   the new boundary. Repeating the transfer must be idempotent. A change
   to the holding after physical movement requires reconciliation under
   stage 10.
4. Drive `_continue_cancellation`, both installation methods and both
   continuation methods from `protection_terms`. Use one explicit decision
   for the next applicable role on normal execution and restart. Remove the
   unconditional call to `_install_stop` and the mandatory stop argument for
   take-profit-only work. Reuse the stop's group and type when it exists.
   Recheck the position before every submission. Never synthesize a missing
   role from model configuration.
5. Keep the existing installation stages and role-specific replacement IDs.
   Verify registered order, role, owner, destination, signed size, generation
   and participant. Use Controller for new references. Rebind a recorded
   replacement and wait for its outcome. An unverified submission must
   prevent a second order. Preserve conservative handling of unresolved
   outcomes. Stage 10 narrows the treatment of proven rejection.
6. Translate old working absolute prices once by the signed spread. Keep
   distances, percentages, offsets and TRAIL `auxPrice` unchanged. Preserve
   any explicit working trail level using the existing translation rules.
   Do not recalculate a copied leg from ATR. Keep the original entry basis
   and stage 07 adjustment for later restoration. Isolate cleanup of exit
   terms, cancellation IDs and replacement progress from the decision to
   start another physical trade. Stage 20 retains the group's BAG ID,
   signed movements and price across participants. Keep occurrence markers.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_future_roller.py tests/test_roll_end_to_end.py tests/test_bracket_recovery.py tests/test_book_recovery_boundaries.py`.

- Replace `test_signal_roll_blocks_if_critical_stop_is_missing` with all
  four rows. Include a stop that was installed and then cancelled. Use `ignore`
  to isolate executor submissions. Check old and new broker quantities,
  logical holding, exact role counts, directions, sizes, translated prices,
  OCA identity, unique references and completion.
- Run a short and a long, both signs of spread, logical offsets, a surviving
  take-profit and successive participants with different role sets.
  Preserve the waiting OPEN and CLOSE tests with normal, late and history
  delivery. Include an established participant waiting on a different OPEN.
- Restart from saved terms, partly confirmed cancellations, registered stop
  and registered take-profit without a stop. Rebuild from unfinished orders
  only. Repeat recovery and deliver stale callbacks. No repeated BAG,
  cancellation of a replacement, duplicate exit or second price translation.
- Retain the unconfirmed cancellation, unresolved execution, changed owner
  and unbalanced leg tests. A fill racing cancellation must prevent copying
  the pre-fill size. Stage 10 exercises the outcome in detail.

Update the executor and roll state docstrings, `haymaker/components/AGENTS.md`
and the futures rolling section of `docs/source/execution.rst`. Remove the
unconditional active replacement stop requirement for established positions.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
