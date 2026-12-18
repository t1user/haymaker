# Stage 2. Verify how timestamp skew affects the offline audit

## Decision and scope

This stage can run independently. Follow the decision in
`.scratch/execution-timestamps-handoff.md`. Defer the parser fix to the
separate `ib_async` migration. Keep the original `Execution.time` and
`Fill.time`. Keep the existing INFO diagnostic, execution deduplication
and position reconciliation. A previously unseen fill can change exposure
even if its timestamp precedes a reset.

The paper Gateway comparison isolated a history parsing problem in
`ib_insync` 0.9.86. On a Warsaw host with `IB.TimezoneTWS` unset, the
hyphenated UTC value decoded one hour early. The live callback also
differed by an hour, but its raw timestamp was unavailable. History
copies the decoded execution time into `Fill.time`. Only live fills have
an independent receipt time there.

## Implementation and validation

- In `tests/test_flex_audit.py`, use the existing synthetic archived fill
  and blank reference. Keep the report, execution ID, price and quantity
  fixed. Vary only the stored execution time before encoding so the
  indexed field and payload agree. Reuse the exact-match control.
- With the existing window of one hour on either side, assert that moving
  the time back one hour produces `conflicting_economics` at the inclusive
  lower bound. Two hours yields `report_only_unknown` outside the window.
  These outcomes alone cannot prove a price difference or lost execution.
- In `docs/recovery-verification.md`, extend "Execution timestamps" with
  the two audit outcomes. Tell operators to compare the decoded execution
  time with the report and the selected window before concluding a fill
  was lost. Leave the audit query, tolerance and classifications unchanged.
- Run `tests/test_flex_audit.py` and
  `tests/test_broker_parity.py::test_clock_offset_after_reset`. Two
  deliveries of the same skewed execution must yield one INFO message,
  one position change and no trading disablement.

## Deferred verification at migration

The [upstream changelog](https://ib-api-reloaded.github.io/ib_async/changelog.html)
records the UTC parsing fix. Check the selected version with these three
raw inputs on UTC, Europe/Warsaw and America/New_York hosts.

- `20261216 20:44:36 US/Central`
- `20261217-02:44:36`
- `20261217 03:44:36 Europe/Warsaw`

All nine combinations must yield `2026-12-17 02:44:36 UTC`. Rerun the
reset test. In a separately authorized paper session, compare raw and
decoded live and requested history times for the same `execId` with
Gateway settings unchanged. Revisit the deferral if the discrepancy
persists or affects live accounting. This stage introduces no dependency,
timezone override, fixed offset, receipt field or historical rewrite.
