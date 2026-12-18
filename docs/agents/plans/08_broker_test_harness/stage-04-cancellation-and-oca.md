# Stage 04. Separate cancel requests, confirmations and OCA changes

## Scope and dependencies

Build on stages 02 and 03 in `tests/signal_execution_harness.py`, its direct
tests and the signal, roll and bracket scenarios below. Preserve the local
event sequence checked by `test_local_cancellation_matches_ib`.

## Migrate callers before changing the default

In the review experiment, delaying ordinary confirmation by one loop turn
exposed 50 failing parameter cases across 12 tests. Keeping the tests' direct
setup cancellations immediate while delaying application requests cleared
those failures. This points to a setup assumption. It does not establish 50
production bugs. Recheck these callers against the current revision.

| File under `tests/` | Tests to classify by purpose |
| --- | --- |
| `test_signal_execution_end_to_end.py` | `test_close_copies_surviving_oca` |
| `test_roll_end_to_end.py` | `test_restore_rolled_brackets_on_cold_restart`, `test_transfer_existing_exits`, `test_cancelled_partial_entry` |
| `test_bracket_recovery.py` | `test_missing_stop_exit_cannot_reverse_exposure`, `test_manual_split_across_restart`, `test_restore_original_terms_after_eviction`, `test_restore_rechecks_ownership_and_evidence` |
| `test_bracket_recovery.py` | `test_rejected_restoration_does_not_repeat`, `test_restore_interrupted_between_replacements`, `test_restart_after_unfilled_cancellation`, `test_bracket_options` |

- If the scenario starts with an already cancelled order, deliver that
  external outcome explicitly. If a local request matters, issue it and
  wait for confirmation before starting the next step. Preserve restart
  during pending cancellation as a separate case. Never infer intent by
  inspecting the caller.
- For ordinary transmitted orders emit the local request events immediately,
  leave the order in `PendingCancel` and schedule confirmation later by
  default. Allow an explicit hold. Preserve the library's immediate local
  cancellations for inactive and untransmitted pending orders.
- Permit a fill while cancellation is pending. A late confirmation must
  neither undo a full fill nor allow another execution. After partial fill
  and cancellation only the unfilled remainder is cancelled. Check both
  submitted requests and actual outcomes.

## OCA

An OCA action at the broker must not add a Haymaker cancellation request
or emit local request events. Separate sibling outcomes from their delivery.
Supply explicit outcomes for type 1 cancellation and for a proportional
reduction with types 2 and 3 where quantities divide exactly. Verify the
submitted group and type separately. Do not model exchange routing, infer
rounding or claim that IB guarantees a particular callback order.

In `test_partial_exit_restart` replace the manual patch to the sibling's
quantity and remaining status with an explicit broker reduction. In
`test_partial_exit_incompatible_sibling` separate a truly oversized working
order from a stale status field on a correctly reduced sibling. Keep the
oversized case. Treat the second as inconsistent evidence and review its
expected policy under stage 07.

## Verification

Run the direct tests, the listed cases and the stage 01 selection. Verify
partial exits on both sides, no duplicate exits, safe manual closes, fills
during pending cancellation and confirmation before roll release. Use
`wait_for_condition` from `tests/helpers.py` with a bounded wait for the
specific result. A fixed number of event loop turns cannot prove settlement.

## Implementation notes

Confirmed setup cancellations use `confirm_cancel` in the missing-exit,
restoration, bracket option, transfer and surviving OCA cases. The manual
split, unfilled cancellation and cancelled partial entry cases issue a
request and wait. The pending restoration case now holds a real request.
The roll races with surviving exits explicitly withhold broker OCA.
Only Haymaker requests contribute to `cancellations`.

Both signs and both exits in `test_partial_exit_restart` now use an exact
type 2 reduction. Direct tests cover types 1 and 3 as well.
`test_partial_exit_incompatible_sibling[oversized]` retains a real working
size of three. In `[conflicting_status]` the broker reduces to two before
the test injects a stale remaining quantity of three. Both currently
require review. No cancellation race was removed.
