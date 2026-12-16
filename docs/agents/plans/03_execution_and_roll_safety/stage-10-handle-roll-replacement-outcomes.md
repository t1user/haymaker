# Stage 10. Distinguish rejected roll replacements from unresolved submissions

## Dependencies and decision

Stages 04 and 08 define initial stop rejection and post-roll reconciliation.
Stage 09 transfers the saved roles. Once the old orders are confirmed
cancelled, a definitely rejected replacement with no outstanding execution
leaves a missing bracket. Retain the evidence, continue any other applicable
leg and let Controller apply policy after completion. This rule applies
only to replacements in a signal roll.

## Implementation

1. In `haymaker/components/execution/future_roll.py` use the same outcome
   checks for initial submission, status callbacks, cancellation, late
   execution and recovery of either replacement. Keep role-specific
   sequencing clear. A registered `PendingSubmit` does not prove a working
   exit. Check the current generation, participant and recorded order ID
   again inside each deferred callback.
2. Use `haymaker/book/rolls.py` and `haymaker/book/core.py` to preserve
   registration, confirmed cancellation, fill and rejection evidence with
   the order that supplied it. Reuse the existing Trade log, terminal
   evidence and replacement IDs where sufficient. A crash after a rejection
   must not retry the same role. Check `Book._outstanding_reason` keeps
   evidence available until the dependent roll has advanced. Avoid a
   second rejection store.
3. Apply the outcome table below. Keep confirmed rejection diagnostics on
   the order. Do not mark an otherwise settled rejection as unresolved
   review evidence that prevents retirement or causes
   `BracketExecutionModel._restoration_exits` to fail. Preserve genuine identity,
   execution and review failures. Continue ordinary rejection counting.
4. After the last participant completes, rely on stage 08. Keep policy
   dispatch in `haymaker/controller/sync_brackets.py`, initial protection
   in the model and policy restoration in its registered hook. Guard
   repeated sync, pending adjustments and an already flat holding.
   Keep the protective order's participant index separate from the owner
   of the spread. Stage 20 shares one spread across multiple participants.
   A rejection for one participant must leave other signals' exits intact.

| Evidence | Executor action |
| --- | --- |
| Verified working order | Retain it and advance to the next saved role or complete |
| Definitely rejected stop, no unresolved fills | Keep the rejection and transfer any saved take-profit independently |
| Definitely rejected take-profit, no unresolved fills | Keep any surviving stop and complete the participant |
| Both rejected with clear evidence | Complete with no exits and request the same reconciliation |
| Full or partial execution, including a race with old cancellation | Account once and re-read both endpoint holdings before any further work |
| Pending status, absent registered order, ambiguous submission, unresolved cancellation or execution | Wait for evidence or block for review under the current recovery rules |

A full destination exit can finish the participant when the movement and
flat position are verified. Preserve the protective direction block. For a
partial fill or an old exit that trades after the BAG, reconcile actual
exposure on both Contracts. Require review if attribution or quantities
cannot be proved. Never copy the stale quantity, assume a lost response was
a rejection or retry solely because no ID was persisted.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_future_roller.py tests/test_roll_end_to_end.py tests/test_bracket_recovery.py tests/test_controller.py tests/test_broker_parity.py`.

- Exercise immediate and delayed rejection of either role, both rejections,
  a rejected stop followed by a working take-profit, an unconfirmed
  cancellation, pending and unknown outcomes, a fill racing cancellation
  and a replacement filling before advancement. Delay execution details.
  Restart after each decisive transition without replaying callbacks.
  Verify evidence survives, quantities reconcile, and each eligible leg
  is attempted once by the executor.
- Drive Controller through its real policy dispatch after transfer with a
  missing stop, a missing optional leg and no survivors. Assert the cases
  below separately from the executor's order counts.

| Policy | Expected destination behavior |
| --- | --- |
| `ignore` | Leave the transferred legs alone |
| `warn` | Report the missing required protection and leave orders alone |
| `remove` | On missing required protection use the existing emergency close and disable trading for review. Share valid OCA or confirm incompatible cancellations first |
| `restore` | Reconstruct only missing configured legs, preserve survivors, verify the stop before adding an optional leg and apply the cumulative spread once |

A missing optional leg alone must never trigger emergency liquidation.
Confirm a rejected required policy restoration still fails reconciliation
and an optional failure leaves a working stop. Repeat sync to prove that
callbacks and policy do not duplicate orders.

Update `docs/source/execution.rst`, including the list of failures that block
recovery, `haymaker/components/AGENTS.md` and the executor docstring. Explain
how operators distinguish a rejected transfer, an unresolved broker outcome
and a failed first installation.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.

## Agreed decision on a partial destination exit

The synthetic test `test_roll_destination_exit_before_advancement` reports a
working destination stop, then delivers an execution before its fill status
and before the deferred installation callback runs. No new signal arrives.
With two contracts rolled and one stopped out, Book and broker both show
zero old and one new. The working stop has one remaining. The accepted
target and saved take-profit still specify two. The current implementation
blocks the roll and sync fails. A full exit passes the same test.

Keep the review block. Preserve the target and actual remaining exit.
Never resize or open the stopped quantity automatically. Revisit after stage 21
using the local note in `.scratch_deferred/partial-destination-exit.md`.
