# Stage 01. Wait for protective executions before trading again

> **Stage 02 superseded the live scenario below.** The operator's broker
> logs show executions arriving before their corresponding fill status.
> [Stage 02](stage-02-follow-pending-signal-direction.md#broker-ordering-decision)
> removed the speculative handling and tests. Follow the
> [current broker rule](../../../../AGENTS.md#book-controller-and-recovery-safety).
> Offline reconciliation still checks incomplete execution history.

## Plan scope

The starting point is `components-model-refactor` at `9e035ce`. This plan covers
the branch review, the two decisions in `.scratch` and the deferred futures
bar investigation. It also covers three API removals and a proposed change
to signal roll allocation. The stages include the relevant decisions and
examples so implementation does not depend on local notes.

Read all 21 stages before implementing any of them. Work in order on the
requested stages only. Each row is one commit with its tests and documentation.
Dependencies identify which earlier changes a stage needs. Update affected
stages together if a decision changes.

| Stage | Commit scope | Depends on |
| --- | --- | --- |
| 01 | Superseded in stage 02 after review of live execution ordering | None |
| [02](stage-02-follow-pending-signal-direction.md) | Use the pending signal direction in processors and intent validation | 01 |
| [03](stage-03-renew-unfilled-entries.md) | Give each fresh OPEN its own identity and inputs | 01, 02 |
| [04](stage-04-handle-initial-stop-rejections.md) | Treat a rejected initial stop as an installation failure | 01 |
| [05](stage-05-match-sparse-completed-orders.md) | Recover sparse completed orders for nonzero client IDs | None |
| [06](stage-06-share-exit-validation.md) | Validate surviving exits and reuse their OCA identity | 01 |
| [07](stage-07-move-satisfied-signal-targets.md) | Move a satisfied signal target with its holding | 02 |
| [08](stage-08-reconcile-completed-signal-rolls.md) | Reconcile promptly after a signal roll completes | 01 |
| [09](stage-09-transfer-existing-exits.md) | Transfer the working exit roles through a signal roll and restart | 04, 06, 07, 08 |
| [10](stage-10-handle-roll-replacement-outcomes.md) | Distinguish rejected roll replacements from unresolved submissions | 04, 08, 09 |
| [11](stage-11-match-futures-close-times.md) | Match old and new futures closes by source timestamp | None |
| [12](stage-12-shift-unfinished-averages.md) | Adjust unfinished weighted sums in price-volume units | 11 |
| [13](stage-13-build-bracket-legs-consistently.md) | Honor bracket options and remove the duplicate take-profit class | 04, 06, 10 |
| [14](stage-14-evaluate-order-evidence-once.md) | Reuse execution and fee calculations within one decision | 01, 04, 05, 10 |
| [15](stage-15-share-adjustment-callbacks.md) | Route waiting rolls through Controller adjustment callbacks | 01, 02, 09, 10 |
| [16](stage-16-use-one-roll-policy-map.md) | Remove the redundant roller setter and policy copy | None |
| [17](stage-17-remove-aggregate-with-working.md) | Remove `Book.aggregate_with_working` | None |
| [18](stage-18-confirm-signal-roll-submission-intent.md) | Confirm the signal roll checkpoint before sending a BAG | 05, 09, 10, 15 |
| [19](stage-19-attribute-shared-signal-roll-orders.md) | Identify shared signal orders in Book, reporting and audit | 14, 18 |
| [20](stage-20-roll-the-net-signal-quantity.md) | Execute one signed net spread and transfer each signal separately | 02, 07, 08, 09, 10, 13, 16, 18, 19 |
| [21](stage-21-verify-net-roll-recovery.md) | Verify net rolls across partial fills, interruptions and restart | 20 |

The agreed signal rule is in stage 02. The roll decision in stages 08 to 10
supersedes the review's proposed stop prerequisite. Roll established holdings
with whichever exits exist. Controller owns missing-bracket policy. Stages 11
and 12 address the inherited bar defect in this branch's component package.
Other design choices below are implementation recommendations.

## API scope and recommended roll design

Assume strategies use none of the three endpoints identified in the review.
Remove `FlexibleTakeProfitAsStopMultiple` in stage 13, `FutureRoller.set_policies`
in stage 16 and `Book.aggregate_with_working` in stage 17. Update repository
callers, exports and documentation in their respective commits. Leave no
aliases, deprecation wrappers or substitute aggregate method. Keep unrelated
public APIs intact. The separate net roll proposal changes the public
roll record fields used by custom executors. See stage 20 for its impact.

Stages 18 to 21 propose the following design for opposing signals.

- Submit one calendar spread for the signed sum of the eligible holdings
  rolling between the same two Contracts. Apply the same rule to one-sided
  groups. A group of +3 and -2 buys one spread unit. A group of +3 and -3
  sends no order. An unrelated holding on either expiry stays independent.
- Use one realized spread price for the group, or one observed spread when
  offsetting holdings sum to zero. Preserve each signal's full signed size,
  identity, latest target and individual exits. Report actual broker orders
  and fees once. Never invent individual fills for the internal offset.
- This replaces the subset search and avoids offsetting trades. The
  tradeoff is that participants share an execution price and must wait for
  the group's movement to settle. A partial failure affects the whole
  group. Stages 18 and 19 prepare submission and attribution. Stage 20
  switches the executor and persisted movement accounting together. Stage
  21 tests the complete path with a fresh process state.

Stages 07 to 10 still deliver independent target and exit fixes using
the current allocation. Their transfer and policy rules carry forward to
stage 20. The new allocation applies only to signal execution. Keep contract
execution's target transfers and broker behavior unchanged. The cutover
and rollback conditions are in [stage 20](stage-20-roll-the-net-signal-quantity.md#cutover-and-rollback).

## Dependency and failure

This stage can start from the reviewed branch. With a long position of two,
IB reports a filled stop, cancels the paired take-profit and withholds the
execution details. Book still holds two. A flat STATE signal can submit an
independent SELL of two. Accounting for both fills then leaves the broker
short two. Scheduling an extra sync cannot close this interval.

## Implementation

1. In `haymaker/book/orders.py`, expose a narrow query for protective orders
   with a verified `OrderInfo.execution_gap()` on the signal and position.
   Include terminal and partially filled orders. Inspect resident evidence
   even when the order has left the active set. Keep the existing meaning of
   `outstanding_adjustments` for OPEN, CLOSE, TARGET_ADJUSTMENT and emergency
   closes. A working stop with complete execution evidence is normal.
2. In `haymaker/components/execution/brackets.py`, guard `_converge` before
   reporting success or submitting either side. Accept a newer decision while
   waiting. Preserve existing manual, roll and owner checks. Conflicting
   ownership or a discrepancy still requires reconciliation.
3. In `haymaker/controller/controller.py`, resume the affected model after
   synchronous Book accounting closes the gap or a successful sync recovers
   the evidence. Reuse deferred callbacks where possible. A partial fill can
   close a gap while the order remains active. A callback waiting for
   `info.unsettled` to become false would then wait too long. Cover that
   case explicitly. Coalesce wakeups and re-read Book after the sync lock
   is released. Honor disable, reset and disconnect boundaries.
4. Keep `SignalExecutionState.with_fill` authoritative. A full protective
   exit clears the target and blocks the exited direction. A partial exit
   leaves only the remaining holding available to close. Fees and pending
   write confirmations alone never reserve quantity. Preserve the existing
   prohibition on arbitrary same-side resizing.

## Acceptance checks

Use `tests/signal_execution_harness.py` to separate broker quantity, status
and execution delivery. Run these files first with `.venv/bin/python -m pytest`.

- `tests/test_signal_execution_end_to_end.py` must reproduce the example with
  both protective roles, both directions, a flat request and a reversal.
  Hold the sync lock in one case. Assert broker submissions before and after
  releasing details, the target, direction block and both final quantities.
  A fully executed exit must leave no extra market order.
- In `tests/test_bracket_recovery.py` and `tests/test_broker_parity.py`, cover
  a partial execution followed by a close for the remainder, recovery without
  the original event, duplicate callbacks, a pending fee, a normal working
  bracket and an unrelated signal on the same Contract. A surviving exit
  must share OCA with the close or prevent unsafe submission.
- Verify the wakeup belongs to the current model and position. A later
  position using the same signal key must ignore a stale callback.

Document the timing rule in `haymaker/components/AGENTS.md` and
`docs/source/execution.rst`. Keep Controller's ownership of synchronous
accounting explicit in the root guide where needed.

## Shared checks

- Follow root `AGENTS.md` and the owning scoped guides. Check the current
  branch and working tree. Keep unrelated work intact. Discuss material
  changes to the agreed behavior before implementing them.
- Use the existing runtime fixtures in `tests/runtime_helpers.py` and
  `atom_runtime` or `atom_runtime_factory`. Start with the focused pytest
  cases in the stage. Reproduce each defect on the preceding revision or
  add a behavior-preserving test before simplifying code. Verify persisted
  recovery with fresh objects and no replay of transient callbacks.
- Use synthetic broker data and disposable test storage only. Leave live
  systems, credentials, production configuration and real migrations alone.
  Keep the dashboard and event-driven backtester outside all work and
  validation. Apply the repository's exclusions to broad checks.
- Before a commit, run `.venv/bin/python -m pytest` and
  `.venv/bin/python -m mypy haymaker` successfully. Run
  `.venv/bin/python -m black --check --fast --target-version py312 <changed-python-paths>`.
  Use the sandbox for one file and request outside-sandbox execution on the
  first attempt for multiple files. For documentation changes run
  `.venv/bin/python -m sphinx -n -W --keep-going -b html docs/source /tmp/haymaker-docs`
  with external inventories enabled. Report any check that could not run.
- Inspect the diff, staged content and secrets before committing. Commit
  only with explicit authorization, one stage per commit with `[llm]` at the
  end of the message. Otherwise leave the work uncommitted for review.
  Never push. Report actual results and separate pre-existing failures.
