# Stage 08. Reconcile promptly after a completed signal roll

## Dependency and agreed behavior

A signal roll completion must
give Controller a prompt chance to apply `controller.missing_brackets` on
the destination. This commit establishes the scheduling before stage 09
allows completion with either or both exits missing. Leave contract execution
completion behavior intact.

## Implementation

1. Trace `FutureRollExecutor._complete`, `FutureRoller.onRollCompletedEvent`
   in `haymaker/controller/future_roller.py` and model completion listeners.
   Keep the persisted completion and participant notification. Request
   reconciliation through Controller for signal completion. Preserve the
   existing ordering of target supersession and subsequent roll discovery.
   Recheck active adjustments before attempting bracket work. For a group
   of signals, notify all participants at final completion. Finishing one
   participant must never start reconciliation or release another early.
2. In `haymaker/controller/controller.py` account for calls to
   `request_reconciliation` while `_extra_sync` is still running. In
   particular `_run_extra_sync` can invoke roll discovery after a successful
   sync and before clearing its task. A second request in this interval can
   disappear. Coalesce pending work until consumed. Prefer the existing
   serialized sync and a single pending request over a new timer or worker.
   Preserve `_roll_after_sync` when a fresh position check is required.
3. In `haymaker/controller/sync_coordinator.py` check the ordering of
   `future_roller.recover`, `recover_protection` and `sync_brackets`. If the
   current pass sees the completed roll and valid broker snapshot, its policy
   check can satisfy the request. If completion invalidates the snapshot or
   arrives after that check, require a fresh pass. Account for Book changes
   during roll recovery before relying on the later mutation check.
4. Keep one sync lock and the existing retry limits, shared history requests,
   interruption handling and readiness rules. Do not await sync recursively
   or let stale tasks trade after disconnect, reset or disable. A recovered
   completed roll must receive normal startup checks even if no completion
   event is replayed. Keep policy branches in `sync_brackets`.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_controller.py tests/test_future_roller.py tests/test_roll_end_to_end.py tests/test_bracket_recovery.py`.

- Complete outside sync, during roll recovery, while a bracket check is
  suspended, and during discovery at the end of `_run_extra_sync`. Drive
  these intervals with events or controlled futures. Verify a policy check
  sees the destination before the periodic timer is needed.
- Coalesce simultaneous completions. Count active sync calls, broker
  snapshots, policy checks and submissions. Require no recursive sync, lost
  request, duplicate exit or infinite series of successful syncs.
- Repeat with a pending reversal, an interrupted workload and a contract
  roll. Preserve normal recovery before policy, readiness gating and existing
  contract completion notifications. Stage 10 exercises all four policies
  against actual missing and rejected exits.

Document completion and reconciliation ordering in root `AGENTS.md` and
`docs/source/execution.rst`.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
