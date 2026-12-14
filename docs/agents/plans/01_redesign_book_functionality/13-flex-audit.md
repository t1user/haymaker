# Stage 13. Audit historical accounting offline

[Plan and shared checks](01-broker-order-identity.md) · Requires [12 · Convert settled dev data in bounded batches](12-conversion.md).

One PR, one commit. Suggested subject `Compare Flex executions with archived order evidence offline [llm]`.

## Outcome

Provide an explicit read-only comparison for historical completeness. Two unknown offline transactions can cancel out and leave operational sync green. The audit must still report them if they appear in Flex. Running the audit never registers a broker callback, participates in trading or repairs live state.

## Inputs and comparison

1. Add a standalone command such as `scripts/audit_flex_executions.py`. Accept an explicit account, time window, report time zone, one or more local execution CSVs and a read-only order source. Reuse stage 10's parser. Allow a recent API report only on explicit request. Do not initialize `LiveRuntime`, instantiate Book with archive records, launch IB or depend on blotter.
2. Bound the work to the selected period. Read projected fields in batches, including order reference, API identities, execution time, contract, side, quantity, price, currency and commission. Include executions on orders submitted before the window. Plan an offline index on execution time for that access pattern and verify its query plan. If checking many reports, stream sorted rows or use temporary disk storage. Never build a runtime history cache.
3. Match exact `ExecID` on the correct account first. Compare contract, side, quantity, price, fee and currency. Check references for conflicts. For a missed fill use an exact, unique `OrderReference` to identify the order. Treat Flex order and brokerage IDs as grouping evidence only. Keep API and report values side by side for discrepancies. Normalize decimal signs and times using stage 10's rules.
4. Distinguish exact matches, report-only executions on known orders, report-only unknown orders, local-only executions, missing commissions, ambiguous references, corrections and conflicting economics. Verify both directions. State report coverage, unsupported rows, time-zone assumptions and possible publication lag. A local-only row outside confirmed report coverage is inconclusive. Equal gross or net totals alone cannot certify completeness.
5. Produce itemized review output and summary counts with signed quantities by `conId` and fees by currency. Keep unknown PnL separate. Include deterministic input digests, affected owners and evidence of any correction or reset. Exclude secrets, raw CSV trailers and unnecessary account details. Return distinguishable outcomes for clean, differences and invalid input.

## Legacy orders and repair

A blank reference with no previously known execution cannot support an automatic join. For the December MBT example show the order times, contract, side, quantities, surviving protection and distinct Flex group. Two signals could have placed identical stops. Present a possible match only for review.

Allow an explicit operator mapping as separate input, keyed by account, report group and exact executions, with local order ID, supporting evidence and reason. Validate it for conflicts, include it in the audit output and label it as operator attribution. Never learn a general matching rule from it. Never write the mapping into the live Book during audit.

Document the offline repair procedure in `docs/source/execution.rst`. Stop trading, preserve the source, review whether a prior correction already moved the position, reconcile evidence and attribution separately, validate the proposed repaired state with an isolated Book and require fresh broker reconciliation on restart. Any actual repair requires a separate authorized operation. No automatic archive reopening.

## Acceptance

Add `tests/test_flex_audit.py`. Run `.venv/bin/python -m pytest tests/test_flex_audit.py tests/test_flex_input.py tests/test_flex_recovery.py`.

Test offsetting unknown offline transactions with a successful operational sync, a long-lived stop placed before the window, an already-seen NQ execution with a blank reference, MBT with and without explicit mapping, repeated files, partial coverage, a correction and a fee discrepancy. Use fakes that reject any writes and unbounded reads. Confirm the runtime never imports or invokes this command.

Next step · [14 · Prove recovery and scale before cutover](14-cutover-verification.md)
