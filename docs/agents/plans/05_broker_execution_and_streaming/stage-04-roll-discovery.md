# Stage 4. Defer roll discovery without discarding adjustments

## Scope and dependencies

Use the stage 1 test setup. A mismatch between Book and the cached position on either
roll endpoint should defer discovery. Only lifecycle suspension should invalidate the
workload and its callbacks.

## Implementation

- In `haymaker/controller/future_roller.py`, remove `suspend_broker_work()` from the
  cache mismatch branch of `FutureRoller._check`. Return before creating a roll,
  cancelling orders or submitting a spread.
- Use `Controller.request_position_sync()` and the existing discovery request in
  `haymaker/controller/controller.py`. Preserve the generation, outstanding adjustment
  owners, deferred signal decisions, timers and existing roll listeners. Do not copy
  and reinstall callbacks.
- Ensure repeated custom scheduler calls cannot start new discovery while that
  comparison is pending. Reuse the pending discovery state. Coalesce requests, keep
  the scheduled execution deadline and retry discovery after successful reconciliation
  and settlement. A request raised during discovery must survive the current pass.
- Keep real workload suspension, explicit recovery, interrupted snapshots and
  confirmed mismatch policy unchanged. Document the distinction in the futures rolling
  section of `haymaker/components/AGENTS.md` and the execution guide.

## Validation

Run `tests/test_future_roller.py`, `tests/test_controller.py`,
`tests/test_roll_end_to_end.py` and `tests/test_position_mismatch_policy.py`.

- Replace the two cache disagreement assertions that require an unready broker with
  checks for deferred discovery and preserved work. Cover both endpoints.
- Hold an old expiry. Submit one contract on a later expiry and supersede its target
  with three. Call the public roll scheduler with a transient cached disagreement.
  Restore the cache, fill the outstanding order and complete sync. Expect exactly one
  additional order for two on the later expiry. Fill it and verify three held, no
  outstanding adjustment and one due roll. Compare with a matching-cache run.
- Check repeated ticks, failed reconciliation and a real disconnect. A stale
  continuation after a disconnect must still do nothing.
