# Stage 9. Separate live execution ordering from missing history

## Scope and dependencies

Use the test broker from stage 8. In the reviewed sessions all 389 ordinary live
execution callbacks still showed Submitted or PreSubmitted. The three aggregate BAG
executions also preceded Filled. The six explicit leg callbacks arrived after the
aggregate status. The three remaining outright observations were offline replays.
These observations support the project's live ordering rule for this broker.

## Implementation

- Remove `withhold_execution` and the code that pops a real fill from the live Trade
  in `tests/signal_execution_harness.py`. For live fills, append the fill, deliver
  execution details and the Trade fill event, then deliver status. Allow the event
  loop to run between execution and status when that distinction is under test. Within
  a single wrapper status callback, emit the IB status event, Trade status event and
  applicable terminal event without yielding.
- Rewrite the split entry and close test in
  `tests/test_signal_execution_end_to_end.py`, the live and cancelled adjustment cases
  in `tests/test_contract_execution_end_to_end.py` and both "late" waiting-roll cases
  in `tests/test_roll_end_to_end.py`. Exercise supersession, genuine split fills,
  deferred status and
  [fills during pending cancellation](https://www.interactivebrokers.com/docs/tws-api/doc/order-management/order-status).
- Construct incomplete history as a disconnected session or detached restart with
  independently supplied completed orders and execution history. Preserve successful
  and unresolved refresh tests, explicit BAG leg delivery, commission replay and Flex
  recovery. Retain the ability to omit transient events for a crash test. Remove
  helpers only when no real scenario uses them.
- In `Controller.onOrderStatusEvent`, drop the special one-turn wait for an allegedly
  early MANUAL Filled status. Check actual manual completion after synchronous
  accounting. In `onExecDetailsEvent`, remove the live adjustment retry that assumes a
  preceding terminal status. Leave manual flat cleanup, reconciliation of genuine gaps
  and recovery after sync intact.
- Align root and component guidance and `docs/recovery-verification.md` with these
  separate live and recovery scenarios.

## Validation

Run the three end-to-end execution suites plus `tests/test_bracket_recovery.py`,
`tests/test_broker_parity.py` and `tests/test_controller.py`. Check the wrapper event
sequence directly. Verify a split protective exit, a completed manual close and a
cancelled manual remainder, delayed BAG legs, fee-before-accounting replay, a known
history gap resolved once and an unresolved gap that still blocks action. Search the
in-scope tests for any remaining live fill suppression or status-first assumptions.
