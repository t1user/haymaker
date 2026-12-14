# Stage 11. Resolve known execution gaps with Flex

[Plan and shared checks](01-broker-order-identity.md) · Requires [10 · Fetch and validate Flex execution reports](10-flex-input.md).

One PR, one commit. Suggested subject `Recover known orders by exact Flex order reference [llm]`.

## Outcome

A known missing stop can be explained by exact execution evidence when Gateway history runs out. The current Book in memory supplies the candidate orders. A recent Flex response is broker input, just like requested IB executions. Neither the order archive nor the blotter participates.

## Trigger and lifetime

1. In `Controller._sync_attempts` and `SyncCoordinator.run` add one optional report request per sync cycle after the stage 06 execution refresh has been consumed. Include unresolved resident orders missing from the open list and verified execution shortfalls. A normal matching pass, an orphan cached execution or a commission for an absent order must never trigger it.
2. Collect the relevant nonempty accepted references in memory. Skip the request when none can match. Keep the existing safety outcome if the feature is disabled, the report is unavailable or the gap predates its coverage. Do not query Flex on the submission path, inside a callback or on a separate recurring timer.
3. Keep callbacks active. During the await, an order can receive another fill, complete, be corrected or leave memory. Recheck the sync generation, resident identity, owner and current gap before applying a result. Discard stale work on abort or disconnect. Drop response rows and temporary groupings at cycle end.

## Evidence and accounting

- The automatic join requires exact `OrderReference` equality to one resident order and the verified account. Check `conId`, side, order group, plausible times, execution ID, cumulative quantity and remaining size. Resolve report order IDs only within the report. Contradictions or multiple candidates block automatic recovery. Never match by approximate price, symbol, placement time or quantity alone. Leave unsupported combo groupings for review until their leg semantics have fixtures.
- Validate a candidate group before mutating Book. Deduplicate `ExecID` against that order's normalized evidence and within the response. A matching API execution can gain missing evidence without moving exposure. A conflicting row or correction needs review. No historical execution index survives the operation.
- Extend `FillRecord` and its codec to retain evidence source, report IDs, reported time and zone, signed commission and currency. Keep original API identifiers on API evidence. Preserve unknown fields on Flex-only executions. Do not synthesize broker IDs, a broker status, a commission report or realized PnL. Document and test normalization of the report's negative fee to the Book expense convention against a paired example. Keep the raw value.
- Use the same validated Book mutation as terminal execution recovery, including reset, correction, position-identity and roll checks. Apply only new quantities. Save order, owner, protection and resolution together through the ordered writer. If an earlier correction already moved the holding, flag it for offline review instead of repeating the quantity change.
- With verified executions totalling the exact order size and no still-working broker order, record completion by full execution evidence, separately from the last observed IB status. Keep a partially explained disappearance unresolved until the remainder has a verified outcome. A zero broker position alone proves neither execution nor cancellation. An actual, validated Flex fee per required fill satisfies the fee requirement. Missing fees keep the order resident. Unknown PnL stays unavailable and can suppress an optional blotter row.
- Recheck surviving exits, apply the normal protective-fill direction block and target rules and require a fresh broker position comparison. Preserve the unresolved observation with its resolution in the order audit. A report failure cannot convert a discrepancy into `OK`.

## Acceptance

Add `tests/test_flex_recovery.py`. Run `.venv/bin/python -m pytest tests/test_flex_recovery.py tests/test_broker_parity.py tests/test_controller.py tests/test_book_recovery_boundaries.py tests/test_bracket_recovery.py`.

1. Reproduce the original MBT case with a **blank** reference. The fast signal's stop 81482 stays unresolved. Stop 81114 still protects the slow signal. No automatic attribution is possible. Stage 13 provides a reviewed mapping report.
2. Repeat with a **synthetic matching reference**. Recover buys of 3 at 45,765 and 2 at 45,810. Expect weighted price 45,783, reported USD fees of -6.03 and -4.02, fast position zero and slow position -5. Confirm the new broker snapshot and final write before eviction. Restart and repeat without another quantity change.
3. Test one API execution already present, NQ execution overlap, callbacks racing the request, duplicate responses, missing fees, conflicting quantity, short reports, wrong account, wrong side, mismatched reference, service failure and an intervening correction. Confirm one request across retries, no historical Mongo reads and no interest in unrelated report rows. Document the configured fallback and limits in the execution guide.

Next step · [12 · Convert settled dev data in bounded batches](12-conversion.md)
