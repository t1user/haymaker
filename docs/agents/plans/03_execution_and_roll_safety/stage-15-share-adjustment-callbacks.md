# Stage 15. Share Controller adjustment callbacks with waiting rolls

## Dependencies and purpose

Stages 01 and 02 define accounting and pending signal timing. Stages 09
and 10 establish the roll behavior to preserve. In
`haymaker/components/execution/future_roll.py` the two adjustment event
handlers forward identical work to `_after_adjustment`, which then
registers a second deferred callback. Controller already handles fill,
cancellation, late evidence and post-sync resumption for execution models.

## Implementation

1. Make `FutureRollExecutor._bind_adjustment` use
   `Controller.bind_adjustment` in `haymaker/controller/controller.py`.
   Pass an owner key distinct from the model's callback for the same order.
   Capture the series key, generation and participant index. Look up the
   current state when resuming and require `WAITING_FOR_ACTIVE_WORK` and
   the same generation and index before recovery. Stage 20 waits for
   all participant adjustments before one group submission. Re-read all
   outstanding work on each wakeup, including other signals' adjustments.
2. Handle an already terminal Trade at binding time through the same
   deferred accounting check. Offline history can lack executions.
   A completed order may have left Book before the callback runs. Preserve
   synchronous tests with no event loop and deferred production behavior.
   Cover suspension, rebinding and callbacks held by the sync lock.
3. Remove the duplicate filled and cancelled listeners and the extra
   forwarding path after checking callers. Retire the roll-only
   `after_adjustment` helper if no caller or supported interface needs it.
   Live executions precede their fill status. Stage 02 removed the
   speculative live gap path from stage 01.
4. Update the small fake in `tests/test_future_roller.py` to use the same
   binding contract. Exercise actual scheduling through the runtime fixtures.
   Keep BAG, cancellation and replacement status listeners separate.
   Both execution modes use this waiting path. Preserve their existing
   target transfer, allocation and notification semantics.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_controller.py tests/test_future_roller.py tests/test_roll_end_to_end.py tests/test_contract_execution_end_to_end.py tests/test_signal_execution_end_to_end.py`.

- Cover already terminal and working orders, fill and cancellation with
  recovery of incomplete offline history, eviction before deferred work
  and duplicate binding. Verify model and roll callbacks both run when
  eligible and the BAG is submitted at most once.
- Change the participant, generation or stage before wakeup. A stale
  callback must have no effect. After suspension or a failed sync no
  broker work may resume.
- Check initial stop sequencing after a waiting OPEN, flat skips after a
  CLOSE, endpoint reservations for contract execution and late target
  supersession. Verify listener cleanup after rebind and retirement.

Update internal callback docstrings and the execution callback guidance
in `haymaker/components/AGENTS.md` if its description changes.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
