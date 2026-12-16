# Stage 12. Adjust unfinished weighted sums in price-volume units

## Dependency and failure

Stage 11 supplies the correct overlap and adjustment. `CountBars`,
`VolumeBars` and `TickBars` in `haymaker/components/aggregators.py` store
a sum of price times volume in `average` while a group is open. They divide
by volume at completion. Adding a bare price difference to an unfinished
sum corrupts the final average even when the matched timestamps are correct.

## Implementation

1. Let each filter identify whether the last retained bar is still
   accumulating. Use its existing completion rule. Count groups complete at
   the configured number of sources. Volume and tick groups complete at or
   above their thresholds. Overshoot counts as completion. `NoFilter`
   retains ordinary averages. No earlier group can still be open.
2. Use a single adjustment pass over retained history. Continue shifting
   open, high, low and close by the price rule. Apply the following rules
   to `average` using only the volume already included before backfill.

   | Stored field | Additive difference d | Multiplicative ratio r |
   | --- | --- | --- |
   | Finished average A | `A + d` | `A * r` |
   | Unfinished weighted sum S with volume V | `S + d * V` | `S * r` |

3. Let incoming new-expiry observations contribute at their actual prices.
   Keep normalization in each filter's ordinary completion step. Preserve
   the existing zero-volume policy, count and volume totals, group dates,
   threshold semantics and event counts. Never divide the unfinished sum
   just to apply an offset. Keep `TimeBars` outside `BarAggregator`.
4. Keep this calculation local to the IB bar filters and aggregator. Avoid
   a second source history, per-constituent replay in production or a new
   public aggregation framework.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_aggregators.py`.

- For each grouping filter accumulate two units at 100 and three at 110.
  The unfinished sum is 530. Add 10 at the roll. Assert 580 before new
  observations. Complete with five units at 120 and assert a final average
  of 118. Compare against a separate filter fed the individually shifted
  old constituents and unchanged new ones.
- Repeat with a negative shift, a non-unit ratio and a zero-volume old
  contribution. Include exact threshold, overshoot, a previously completed
  group next to an open one, and two rolls before completion. Check the
  weighted sum after each roll and the final normalized value.
- Preserve `NoFilter` average behavior, OHLC, original labels and source
  objects. Verify no notification solely from back-adjustment and no
  duplicate shift on a same-Contract restart.

Explain the units where the accumulator is updated and adjusted. Add the
completed-average guarantee to `docs/source/execution.rst`. The deferred
investigation quantifies the timestamp error only. Do not attribute a
measured strategy result to this second defect.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
