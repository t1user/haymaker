# Stage 5. Verify the complete sequence across restarts

## Scope and dependencies

Exercise stages 1 through 4 together using the synthetic broker, production
Controller and a restored Book. Verify that a timer, fill or restart cannot
release an unconfirmed roll or repeat a broker action. This stage covers
integration tests and operator guidance. It requires no live broker orders
or production data changes.

## Agreed design

The broker must confirm all old cancellations before the BAG. The executor
submits replacements consecutively after the complete spread and verifies
the whole group before release. A confirmed zero-fill BAG rejection
requires automatic restoration on the old expiry. Accounting remains
active at every step.

## Implementation

1. In `tests/test_roll_end_to_end.py`, use the existing `rolling`,
   `_open_group`, `restart_group` and `_check_endpoints` helpers. Record
   requests separately from acknowledgements in
   `tests/signal_execution_harness.py`. Identify orders by participant,
   role and contract. Remove assumptions about fixed order numbers or an
   unsent second bracket. Keep execution details ahead of live fill status.
2. Extend `test_group_exit_race` and
   `test_roll_destination_exit_before_advancement`. Cover both bracket
   roles and both directions. Deliver fills after both requests but before
   confirmation, including a sibling still pending, resized, cancelled or
   working at its original size. Repeat with a second fill before recovery.
   Check actual working orders as well as positions and targets.
3. Interrupt the writer or disconnect at each boundary below. Recreate
   Book and Controller with broker evidence and no replayed callbacks.
   Exercise the asynchronous writer with delayed confirmations. Ensure the
   tests drain pending writes before closing their fixtures.

| Interruption | Required result |
| --- | --- |
| Before saving all old terms or between cancellations | Preserve untouched orders or recover the recorded outstanding IDs. No BAG may pass an unresolved cancellation. |
| After the last cancellation or during the BAG checkpoint | Retain all terms. An unregistered submission intent requires review. |
| After BAG registration, a partial, or one explicit leg | Recover the original BAG. Count each movement once. Do not start replacements on incomplete evidence. |
| After a verified zero-fill BAG rejection or between restored brackets | Rebind the old-expiry orders. Verify each saved role exactly once. Never submit another BAG or a destination bracket. |
| During a logical transfer or between replacement registrations | Apply the spread once. Rebind known IDs. Stop for review if a send is uncertain. |
| During confirmation or after release | Recheck incomplete work. Never duplicate a bracket, transfer, schedule occurrence or model action. |

## Numerical checks

Use the existing shared group with eligible +5 and -2, opted-out +4 on
the old expiry and unrelated -1 on the destination. Compare the synthetic
broker ledger, `book.positions.by_contract()` and restored state at every
step. Treat each fill case below as a separate run.

| Observation | Old | New | Expected behavior |
| --- | ---: | ---: | --- |
| Before the BAG | +7 | -1 | Only eligible signals receive cancellation requests. |
| An old bracket sells 5 during cancellation | +2 | -1 | No BAG. Account once and require review. |
| IB rejects the BAG without fills | +7 | -1 | Restore SELL 5 and BUY 2 brackets at the original prices on the old expiry. |
| The BAG buys 3 spreads | +4 | +2 | Use separate SELL 5 and BUY 2 bracket groups. |
| A replacement sells 5 | +4 | -3 | Confirm sibling cancellation and preserve the direction block. |
| A replacement sells 1 of 5 | +4 | +1 | Preserve the +5 target and +4 holding. Require review. |

## Validation

- Repeat with zero net, a negative net and a superseding CLOSE or REVERSE.
  Inject timer ticks at every boundary, including two concurrent series.
  Check one deferred sync after execution, immediate fault recovery and
  no bracket policy action on an unfinished participant. Verify the normal
  post-roll comparison occurs after participant notification.
- Compare original and restored IDs, quantities, translated prices, entry
  facts, direction blocks, BAG attribution and commissions. Verify late
  fees and stale callbacks cannot change a later roll. Retest ordinary
  bracket installation, missing-bracket policies and contract rolls.
- During restoration, delay one acknowledgement, repeat the rejection
  callback and inject a fill. Verify continued accounting, deferred
  scheduled sync, no duplicate sibling and immediate review if a bracket
  remains unconfirmed at the deadline. Confirm that a plain cancellation
  or uncertain BAG outcome cannot trigger automatic restoration.
- Check the execution guide and scoped instructions against the resulting
  behavior. Include cutover and recovery checks for unfinished rolls,
  unprotected holdings, uncertain orders and partial fills. Describe the
  limits of the synthetic broker evidence.
- Run the focused suites first, then the full checks in the root
  `AGENTS.md`, including mypy, Black for changed Python files and strict
  Sphinx. Report failures and unverified cases separately.

```bash
.venv/bin/python -m pytest -q tests/test_roll_end_to_end.py tests/test_future_roller.py
.venv/bin/python -m pytest -q tests/test_controller.py tests/test_book.py tests/test_position_mismatch_policy.py
.venv/bin/python -m pytest -q tests/test_bracket_recovery.py tests/test_signal_execution_end_to_end.py tests/test_contract_execution_end_to_end.py tests/test_broker_parity.py
```

## Implementation notes

The broker fixture separates PendingSubmit, acknowledgement and
cancellation. Restart tests build a new session without old listeners.
A disconnect inside a synchronous broker call exposed further sends in
the same turn. The executor now checks the connection generation before
continuing. The two-series case counts independent endpoint reads and
one scheduled comparison after both groups settle.
