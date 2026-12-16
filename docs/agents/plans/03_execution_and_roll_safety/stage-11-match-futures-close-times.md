# Stage 11. Match futures closes by accepted source timestamp

## Dependency and evidence

This stage can run independently of order execution. The investigation in
`.scratch_deferred/futures-volume-bar-back-adjustment.md` describes `dev` at
`99faaca`. The same calculation exists on this branch in
`haymaker/components/aggregators.py`. A grouped bar keeps its opening
`date` while its close advances. `BarAggregator.adjust_future` looks up
the new expiry at that opening date and subtracts the old expiry's latest
accepted close.

The December 15 simulation showed this mismatch in five NQ, ES and DAX
histories. For DAX the old close was 25,211. The March close was 25,639
at the group's opening and 25,480 at the cutoff. The old calculation shifts
history by 428 points. Matching timestamps gives 269. The 159-point
difference reached strategy inputs. Its effect on trading decisions is
unknown. Use synthetic bars for these checks.

## Implementation

1. Keep the aggregate's opening label. Record the source `date` of the last
   observation that supplied the retained close. This is the IB source
   label, with no interval added. It must work for completed and unfinished
   groups, including a final observation that emits no output.
2. Keep the acceptance decision in the filter. A small field updated by
   `on_source` after acceptance is sufficient for grouped filters. Update
   `__slots__` where needed. `NoFilter` can use its retained last bar.
   Verify both the live path in `_process` and historical
   `ev.Sequence` in `backfill`. The current `_last_data_point` advances
   before validation and serves duplicate suppression. Reusing it as proof
   of acceptance would choose a rejected observation.
3. In `adjust_future` match the new expiry at exactly the accepted source
   timestamp. Calculate new minus old for `add` and new divided by old for
   `mul`. Fail before mutating history when overlap is absent. Never
   substitute the group start or a neighboring observation. Log the actual
   matching source time and closes so the calculation can be checked.
4. Shift retained old prices once before backfilling newer bars. Start the
   new Contract strictly after the matched cutoff, including the case
   where a rejected old tail advanced the delivery cursor. Preserve
   same-Contract duplicate suppression, queued ordering and backfill emission
   rules. Keep disabled adjustment and empty history behavior.
5. `NoFilter` currently retains shared source objects. Detach the bars that
   this branch will mutate before adjustment so another consumer cannot
   receive a shifted source or adjust it twice. Keep ordinary fan-out and
   the public `BarDataList` behavior. Stage 12 corrects the units of
   unfinished averages.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_aggregators.py`.

- Feed identical synthetic 30-second source data to `NoFilter` and
  `VolumeBars`. Leave the volume group open from December 14 at 16:31 UTC
  to December 15 at 01:36:30 UTC. Include both March observations above.
  Both histories must add 269. The group's opening date must remain
  16:31. A retained open of 25,422 must become 25,691.
- For `CountBars(2)` use old closes 100 and 110 and new closes 105 and
  115. The current result is -5. Require +5. Exercise `TickBars`, a completed
  group, a cutoff arriving by backfill, multiplication and no adjustment.
- Reject a last source bar with negative volume or bar count in the filters
  that already reject it. Include a valid new bar at that later time.
  Verify the matching cutoff, new observations exactly once, no shift on
  a second restart with unchanged ACTIVE and no changes to shared inputs.
  Missing overlap must leave the entire history unchanged.

Update `BarAggregator` documentation, `docs/source/execution.rst` and the
market data guidance in `haymaker/components/AGENTS.md`. Keep zero-volume
eligibility unchanged. Matching timestamps alone cannot establish a traded
spread. Leave dataframe persistence, audit history and strategy replay out
of scope.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
