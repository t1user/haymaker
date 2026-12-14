# Stage 07. Simplify missing-bracket policy dispatch

## Scope and dependencies

Preserve stage 03's emergency-close behavior. Make the three existing
policies easy to follow before adding `restore` in stage 09. Keep `ignore`
as the default. Do not expose an option until it works.

## Implementation

- Replace `BracketSyncAction`, its factory, the three action subclasses and
  their split `run` and `sync` methods in `haymaker/controller/sync_brackets.py`
  with one asynchronous entry point called by `SyncCoordinator`. Keep small
  helpers for comparison, reporting and remediation.
- Preserve the order of work in `haymaker/controller/sync_coordinator.py`.
  Resolve orders and executions, compare fresh positions, settle manual
  intervention, recover rolls, then run model-owned initial protection.
  Apply the configured policy last. Keep the existing outcome for a required
  fresh comparison, including Book changes during remediation.
- Return early for `ignore` before collecting policy findings. For `warn`,
  report findings without broker action. For `remove`, retain the bounded
  cancellation wait, fresh comparison, OCA close, obsolete exit cancellation
  and failure behavior. Missing optional take-profit alone triggers none of
  these actions.
- Share the overlapping exit compatibility checks in `sync_brackets.py` and
  `Controller.close_position_for_signal` where their requirements match.
  Verify identity, model, Contract, side, remaining size and OCA group/type.
  Recheck current evidence immediately before submission. Preserve Controller
  validation of unknown policy values.
- Replace tests that patch the class factory or call its synchronous method
  with checks of the policy's observable behavior. Update the ownership
  description in `docs/codebase-map.md`.

## Validation

Run `tests/test_controller.py`, `tests/test_bracket_recovery.py` and
`tests/test_broker_parity.py`. Prove initial installation still runs with
`ignore`, warnings submit nothing, and a deficient stop under `remove`
produces at most one close. Keep the cancellation timeout and fill race
tests. A stale snapshot must never authorize the next submission.
