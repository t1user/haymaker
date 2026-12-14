# Stage 14. Prove recovery and scale before cutover

[Plan and shared checks](01-broker-order-identity.md) · Requires [13 · Audit historical accounting offline](13-flex-audit.md).

One PR, one commit. Suggested subject `Exercise bounded recovery and document cutover checks [llm]`.

## Outcome

This PR adds cross-stage regression tests, an opt-in scale check and the cutover procedure. Its deliverables are repeatable checks and recorded results on test data. Deployment and production conversion are separate operator decisions.

## Prove the cost is bounded

1. Build a deterministic fixture with fixed current owners and unfinished orders. Vary only the archived count across zero, ten thousand and one million. Use a lazy fake cursor in automated tests. Fail if code enumerates completed documents, issues an empty order filter, reads blotter, consults historical Mongo during sync or retains historical execution identities. Count actual decodes and reads independently of elapsed time.
2. Add an opt-in benchmark using a disposable isolated Mongo database with synthetic orders, never a production URI. Collect `explain("executionStats")` for the exact restore query. Record the index, returned rows, documents and keys examined, wall time and peak process memory. Measure initial index construction separately. Reject a collection scan or work proportional to the archive. Keep routine conversion tests on fakes only.
3. Run repeated submissions, fills, commissions and acknowledgements. Inspect Book orders, model and roll bindings, callbacks, pending writer depth, timing handles and live blotter buffers after collection. A completed cycle must return to the same resident counts. Report IB library session storage separately. Vary current session fills independently of archived orders to expose accidental nested scans.
4. Time the path to `trader.trade` and return to the caller with a blocked saver. Confirm there is no Mongo, Flex or blotter wait. Verify a clean sync has no persistence writes, no request for historical executions and no Flex traffic. Record timings as measurements. Use structural read and mutation assertions as pass criteria.

## End-to-end recovery matrix

Extend `tests/signal_execution_harness.py` and the existing broker-boundary tests. Construct fresh runtimes with persisted records. Recreate both cold startup and same-process reconnect.

| Scenario | Required observation |
| --- | --- |
| Fill, commission or status arrives during startup or a sync await | No callback hold. One application, fresh comparison and no stale success. |
| Crash before prepare, after each target or around the final marker | Replay restores the exact state where possible. Any undurable gap remains subject to broker evidence and the documented audit limit. |
| Delayed commission, disabled blotter or optional output failure | A known fee is retained. Only required writes block eviction. An absent order's commission is ignored. |
| Two known offsetting execution gaps, then two unknown offline trades | The first prevents success until resolved. The second can pass operational sync and appears in the Flex audit. |
| Unmatched genuine live fill, intentional reduction or partial cancellation | Trading stops for review. A verified full manual close clears the correct target and exits. |
| Known missing stop across retries | Preserve evidence, use one IB refresh, then one configured Flex query. Test both a blank and an exact reference. |
| Opposing signals, concurrent expiries, BAG then legs, roll restart | Logical owners, target transfer, physical totals and translated stops agree after every transition. |
| Reset, explicit clear and emergency reset | No stale execution resurrects cleared exposure. Ordinary reset requires terminal prior orders, complete liquidation and fresh flat confirmation. Emergency reset never clears Book. |
| Writer failure, rejected insert, cancelled sync, repeated reconnect or shutdown | No false acknowledgement, duplicate timer, automatic re-enablement or abandoned critical write. |

## Acceptance and release checklist

- Add `tests/test_bounded_recovery.py`. Run `.venv/bin/python -m pytest tests/test_bounded_recovery.py tests/test_signal_execution_end_to_end.py tests/test_contract_execution_end_to_end.py tests/test_roll_end_to_end.py tests/test_bracket_recovery.py tests/test_broker_parity.py tests/test_components_migration.py`, then all shared checks in stage 01. Record actual results and any skipped environment-dependent measurements.
- Check every public example, root and component guide, storage/configuration guide, terminology and conversion instructions against the final code. Remove claims that Book restores terminal history, that fills rebuild current positions or that blotter guarantees completeness. Include troubleshooting for outstanding orders and review conditions.
- Before a later deployment, verify the intended username, client ID, account, execution mode, selector membership, fresh target, backup, query coverage and report time zone. Verify representative generated references survive a round trip through the intended Flex profile. Keep automatic Flex recovery disabled until verified.
- Reconcile, settle, flush and stop the old runtime. Review a new dry-run against the actual legacy collection. Resolve discrepancies before a separately authorized conversion. Verify target readback, cold restore, pending work, broker open orders, positions and protection before permitting strategy work. Never run two writers.
- If verification fails before any new trading, preserve both databases and recheck the broker before considering the old runtime. After any new order or fill, the old snapshot is stale. Disable trading, preserve evidence and reconcile the intervening activity before any rollback. Never point the old runtime at the new schema.
