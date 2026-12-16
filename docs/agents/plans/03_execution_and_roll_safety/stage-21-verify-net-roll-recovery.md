# Stage 21. Verify net signal rolls across interruption and restart

## Dependency and purpose

Stage 20 switches both accounting and execution to one physical spread
per eligible group. This commit adds independent broker and persistence
tests for interactions between multiple signals. The preceding stages
must already pass their own functional and recovery checks.

## Implementation

1. Extend `tests/test_roll_end_to_end.py` with the existing runtime fixtures
   and `tests/signal_execution_harness.py`. Derive broker quantities from
   actual executions independently of the order in which callbacks arrive.
   Use `PositionBroker.restarted()` for a session without old listeners.
   Do not use the roll planner, `roll_movements` or `PositionStore.by_contract`
   to calculate the expected results. Compare the broker ledger with Book.
2. Use eligible holdings of +5 and -2, an opted-out +4 on the old Contract
   and an unrelated -1 on the destination. The net order is BUY 3.
   Supply one spread unit at 1.00 and two at 1.75. Both signals must use
   a spread of 1.50. Preserve each original entry and add 1.50 once.

   | Checkpoint | Old broker position | New broker position |
   | --- | --- | --- |
   | Before the roll | +7 | -1 |
   | One spread unit filled | +6 | 0 |
   | All three filled | +4 | +2 |
   | First signal transferred | +4 | +2 |
   | Completed and reloaded | +4 | +2 |

   With both stops present, expect separate SELL 5 and BUY 2 exits.
   Pair each take-profit only with its own stop. Repeat for a net short
   and negative spread. Include a +3 and -3 group, one observed spread,
   no BAG, no trade fees and unchanged physical totals. In another run
   use one unit at 1.00 and two at 1.25. Book must retain a spread of
   7/6 within numeric tolerance. With a 0.25 tick, a working stop at
   90.00 translates to 91.25.
3. In `tests/test_book_recovery_boundaries.py` and
   `tests/test_future_roller.py` interrupt before registration, during
   the order and roll write, after the first leg, after a partial BAG,
   after balanced movement, during old cancellation, between destination
   replacements and between participants. Restore fresh objects from the
   current state and unfinished orders only. Resume via Controller sync
   without replaying transient callbacks. Repeat recovery to test idempotence.
4. Include aggregate-first evidence followed by one explicit leg and then
   its counterpart. The fake broker books an execution once. Delivering
   explicit leg evidence for that execution must never move its ledger
   again. With one explicit leg, Book can temporarily differ from the
   broker. Check the signed movement on each known endpoint and require
   recovery of the missing leg before further transfer. Forbid inferred
   corrections through the gap. Verify the same final totals for leg-only
   delivery and duplicate callbacks. A cancelled partial or an unknown
   submission must retain the actual movement and require review.
   Never submit a second BAG automatically.
5. Race an old exit fill with cancellation after the group BAG. Verify
   the execution remains attributable to the old Contract and the executor
   withholds stale replacements. In the example above, a SELL 5 on the old
   Contract leaves -1 old and +2 new. In a separate run a SELL 5 destination
   stop before the next participant moves leaves +4 old and -3 new.
   Check the direction block and both quantities through restart. Repeat
   with a rejected replacement and all four Controller policies.
   A lost stop on one signal must never resize another signal's bracket.
6. Supersede one target during the group roll and repeat another direction
   with changed ATR. Verify the original held inputs, latest accepted
   target, coalesced post-roll reconciliation and no intermediate convergence.
   Send late callbacks and fees from the previous generation during a new
   roll. Check the original order's reporting and the new roll's state
   independently. Verify each actual execution and commission exactly once.

## Recovery finding

A missing explicit leg consumed a history request and a fresh comparison.
At zero resync delay, deferring each synchronous cancellation then exhausted
the remaining snapshot attempts before the second transfer. With the default
delay the same case completed. Continue immediately when Book confirms the
cancellation on the same generation and participant. Stop at any unresolved
ID, changed cursor or incomplete movement. This preserves stage 09's
confirmation boundary and the existing retry limits.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_roll_end_to_end.py tests/test_future_roller.py tests/test_book_recovery_boundaries.py tests/test_bracket_recovery.py tests/test_signal_execution_end_to_end.py tests/test_contract_execution_end_to_end.py tests/test_broker_parity.py tests/test_flex_audit.py`.

Require matching Book, fake broker and restored endpoint quantities at
each fully evidenced checkpoint. During a gap, require Book to agree with
its stored evidence and withhold further transfer. Verify the participant
IDs and targets, unique submitted references, translated prices, exits,
fees and occurrence markers. Test delayed confirmations and failures with
the disposable fixtures. A restart needs no archive read or blotter history.

If the tests expose a design conflict, document it in the affected stages
and resolve it before declaring verification complete. Keep the supported
recovery checks in `docs/recovery-verification.md` current. Report the
observed offline results and any remaining limits on broker verification.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.

At completion, flag the stage 10 partial destination exit decision for
re-evaluation. The operator's local note is
`.scratch_deferred/partial-destination-exit.md`. Retain the block unless
a separate design change is agreed.
