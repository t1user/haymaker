# Offline broker tests

## Objectives

Make broker tests distinguish what happened at IB from what Haymaker observed.
Expose errors in positions, order handling, protection and recovery even when
callbacks or history are incomplete. Remove checks that prescribe incidental
implementation details while preserving useful failure detection. Give agents
a clear rule for discussing exceptional connected investigations with the operator.

## Limits

Change tests and guidance only. Preserve production behavior, storage formats,
the installed `ib_insync` library and existing trading policies. This work
authorizes no broker connection, account operation or production fix.

## Acceptance checks

- Inspect the agent guidance and run the test suites offline. Ordinary tests
  require no Gateway, TWS, credentials or account.
- Replay a partial fill across reconnect. Verify the simulated order cannot
  overfill when the new session lacks earlier executions.
- Vary acknowledgement, cancellation, execution, status, commission and history
  delivery independently. Compare broker positions, Book and submitted orders.
- Trace each removed assertion to surviving coverage or a specific invalid
  assumption. Reproduce known disagreements separately and report any unresolved
  production defects.
- Compare the final diff with the starting revision. Confirm only tests and
  guidance changed.
