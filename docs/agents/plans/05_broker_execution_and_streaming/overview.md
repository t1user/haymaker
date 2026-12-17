# Broker execution and historical bars

## Objectives

Keep rolls and pending adjustments working through broker acknowledgements and cache
disagreements. Account for executions despite clock skew or differing client IDs.
Protect reconciled partial entries after cancellation. Simplify live callbacks and
make the test broker follow the installed wrapper. Measure invalid completed bars
without rescanning history.

## Limits

Preserve account checks, order and execution evidence, deduplication, offline
recovery, roll checkpoints and stop rejection handling. Keep working partial entries
separate from terminal ones. Preserve the stream snapshot interface. Exclude the
event-driven test module from default collection and retain its file. Use offline
tests only.

## Acceptance checks

- Replay roll submissions, price normalization and cache disagreement. Verify correct
  exits and convergence to the latest target.
- Replay skewed timestamps and mixed client IDs. Verify one accounting change and
  continued rejection of conflicting identities.
- Cancel a partially filled entry and restart. Verify protection at the actual size
  and weighted price.
- Compare test callbacks with the wrapper. Verify recovery with missing history and no
  live event replay.
- Check newest-bar validation, rejection logs and subsequent unfiltered snapshots.
- Run default pytest collection and the suite. Verify research tests remain enabled.
