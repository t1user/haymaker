# Stage 05. Handle live exceptions and full manual closes

[Plan and shared checks](01-broker-order-identity.md) · Requires [04 · Serialize fill accounting and make blotter write-only](04-callbacks-and-blotter.md).

One PR, one commit. Suggested subject `Stop on unexplained executions and verify manual closes [llm]`.

## Outcome

Trading stops when a genuine live execution lacks a safe explanation. Only a verified full manual close can enter normal accounting without a previously registered strategy order. A broker cache entry on its own has different evidentiary value.

## Decisions at the broker boundary

| Evidence | Action |
| --- | --- |
| Valid execution on a resident order | Account once through Book, including after trading has been disabled. |
| A known empty IB placeholder or unrelated fill embedded in a Trade | Filter and diagnose with the existing validation rules. Check actual identity conflicts separately. |
| Live `execDetailsEvent` with no resident match | Apply the full manual close rule below. Otherwise disable trading immediately, even when the account nets flat. |
| Cached historical execution or completed Trade without a resident order | Do not adopt it, assign a signal or stop solely on that evidence. Check active orders and aggregate positions independently. |
| Unknown open broker order | Preserve the existing fail or explicitly configured cancellation policy. Cancellation requires confirmation. |
| Absent order's commission | Ignore it. Never query Mongo to classify it. |

In `haymaker/controller/controller.py` replace the `assign_unknown_trade` fallback and the generic one-signal heuristic. Preserve the distinct live and historical entry points. In `sync_coordinator.py` stop emitting synthetic live events for cached data. Use a shared validated accounting helper for known executions. The installed IB wrapper can place an execution in `ib.fills()` without emitting a live Trade event. Do not infer its origin from the time of a cache scan.

## Manual close rule

1. Require supported TWS manual evidence, currently a negative order ID, the reconciled account, a concrete `conId`, one unambiguous nonzero holding and an opposite order for its exact full size. Verify side, quantity and ownership, including `position_id` in signal execution. Reject crossing through zero, competing owners, offsets, concurrent adjustments or an unresolved roll. A zero ID can recover an existing order through its permanent ID. Never synthesize a fresh zero-ID order.
2. Distinguish an order for five closing in fills of three and two from an intentional reduction of three. Capture the original exposure and attribution on the admitted MANUAL order. For a full-size order in progress, book actual fills once, keep the target intact and suspend conflicting convergence. Recover this pending case on restart. A cancelled remainder or a final shortfall requires review. Never treat it as a successful close.
3. For an intentional reduction or ambiguous trade, retain the evidence for review and disable automated trading. Do not silently change targets or select a convenient owner. Preserve any quantity already accounted for on a previously admitted full-size order. Keep a review reason on the unresolved order where possible. If there is no safe order key, persist the unresolved safety condition in current Book state with the observed evidence. It must survive restart until reviewed. Do not use this record for execution deduplication.
4. When verified fills fully close the holding, save target zero and clear its protection inputs together with the final fill. Preserve the direction block. Cancel only that position's remaining exits through Controller, including during recovery. Store the affected position ID and outstanding exit IDs in current state until verified, so a fully recorded manual order can retire independently. Require confirmed cancellations and a fresh comparison before resuming convergence. Stay flat until a new target.
5. Apply the same full-close rule to a uniquely owned contract execution holding. Clear only its concrete target. Stage 08 must preserve any other expiry under the same `contract_spec`. A confirmed safety fault survives reconnect and stops running strategy work. Keep reset and emergency liquidation paths available under their existing rules.

## Acceptance

Run `.venv/bin/python -m pytest tests/test_controller.py tests/test_broker_parity.py tests/test_bracket_recovery.py tests/test_position_mismatch_policy.py tests/test_contract_execution_end_to_end.py`.

Test positive unknown and zero-ID live executions, true identity conflicts, harmless orphan cache entries, duplicates, full manual closes in both modes, split fills, intentional reductions, cancelled remainders, competing signals, protective exit races and restarts before cancellation confirmation. Verify `position_mismatch_policy=correct` cannot bypass review. Update the execution guide, the Book guidance and the existing partial-manual tests.

Next step · [06 · Reconcile known orders across retries](06-reconciliation.md)
