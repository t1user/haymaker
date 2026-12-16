# Stage 1. Defer scheduled sync during execution

## Scope and dependencies

This stage has no dependencies. Change Controller scheduling. Keep broker
callbacks, startup, reconnect and safety recovery available throughout.
Both execution modes use this scheduler. Only signal execution has brackets.

## Agreed design

The periodic timer currently calls `Controller.sync` directly. The sync
lock serializes syncs, but a scheduled pass can still enter
`FutureRoller.recover` while the executor is changing orders. Defer scheduled
work during execution and run one pending pass as soon as execution settles.

## Implementation

1. In `haymaker/controller/controller.py`, distinguish scheduled requests
   from explicit recovery. Cover the periodic timer and the sync requested
   for daily roll discovery. Retain the request to run discovery after a
   successful comparison. Keep one set of process timers.
2. Derive `execution_in_progress` from outstanding adjustments and live
   operations. Cover OPEN, CLOSE, TARGET_ADJUSTMENT, their deferred
   continuations, bracket installation and active rolls through confirmation,
   including restoration after a rejected BAG.
   Count overlapping executions independently. Exclude standing brackets,
   idle targets, completed or blocked rolls and orders awaiting only fees
   or retirement. A plan waiting for recovery must not prevent recovery.
3. Check at scheduling time and again under `_sync_lock` before starting
   a scheduled pass. If execution starts during a broker read, discard
   the stale comparison before recovery or remediation. Leave accounting
   active. Do not hold the lock while waiting for execution to end.
4. Coalesce timer ticks with the normal post-roll request. Preserve requests
   arriving during `_run_extra_sync` and discovery. Run the pending pass when
   the last operation settles, including exception and cancellation paths.
   Never start discovery on the strength of a deferred pass.
5. Keep explicit reconciliation for execution gaps, unexpected fills and
   faults immediate. Recovery must rebind or observe work already in progress
   without starting a second submission. Invalidate stale continuations on
   `suspend_broker_work`. Preserve supervisor abort and reset behavior.
6. Bound deferral. On expiry, request recovery even if the operation still
   appears busy. Do not mark the operation complete or infer an order outcome.
   Repeated ticks must not extend the deadline. Test it with a controlled
   clock.

The deferral limit is one `controller.broker_request_timeout`
after the first deferred tick. This limits the delay to scheduled sync.
It does not set an execution deadline for a working order.

Update the Controller scheduling guidance in `AGENTS.md` and the sync
description in `docs/source/execution.rst` with the actual behavior.

## Validation

Use `tests/test_controller.py`, `tests/test_future_roller.py` and the signal
and contract execution end-to-end tests. Drive real timer callbacks and
count sync passes, broker requests and discovery calls.

- Interrupt an adjustment, its deferred callback, bracket installation and
  a roll with several ticks. Verify no scheduled recovery or remediation
  runs. Two overlapping operations release one pass after the last finishes.
- Race a queued timer with lock acquisition and a running broker read.
  Preserve a new request during discovery. Never multiply timers on reconnect.
- Confirm normal scheduling with standing brackets. Check live fills,
  commissions, status changes, forced recovery, timeout and reconnect while
  scheduled sync is pending. A blocked roll must reach review promptly.

## Implementation notes

Controller uses one pending scheduled request and a separate immediate
recovery request. PendingSubmit exits still count as installation work.
The timer tests cover execution starting before lock acquisition and
during the broker read.
