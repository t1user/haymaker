# Stage 11. Measure rejected completed bars

## Scope and dependencies

Independent of execution changes. Follow the historical bar validation experiment in
`.scratch/historical-bar-validation-handoff.md`. The complete contract is recorded
here so implementation does not require the local handoff file.

## Implementation

- In `haymaker/components/streamers.py`, keep `HistoricalDataStreamer.run` responsible
  for skipping same-timestamp updates, advancing the cursor and excluding the forming
  bar with `bars_[:-1]`. Keep the empty input guard in `on_new_bar`.
- Check only the newest completed bar. Require finite open, high, low and close, plus
  average for TRADES. Accept zero and negative finite prices. Other feeds can omit a
  usable average.
- If any required field fails, skip this emission and log one INFO record listing
  every invalid field and value. Include the concrete contract identifier,
  `barSizeSetting`, `whatToShow` and the original bar timestamp with timezone or date
  as supplied. The logging timestamp gives the time of observation.
- Otherwise emit the supplied list unchanged. Leave the wrapper's list intact. Remove
  the full-list filter. Add no initial-history scan, second history, rejection cache
  or automatic backfill. Keep real-time streamers and downstream persistence
  unchanged.
- Document the experiment in the streamer docstrings and
  `haymaker/components/AGENTS.md`. A later valid snapshot can include an earlier
  rejected bar, including in downstream calculations or storage. This is an accepted
  consequence of the experiment.

## Validation

Run `.venv/bin/python -m pytest -q tests/test_streamers.py`. Replace the test
requiring invalid history to disappear. Check empty input, several invalid fields in
one log, no emission for that update and subsequent emission of the identical supplied
list with the earlier bad bar present. Cover daily dates, aware datetimes, nonpositive
prices and a missing non-trade average.

Count bar inspections for snapshots of 1,000, 30,000 and 60,000 elements. Expect one
inspection per nonempty update. Compare median callback times without subscribers.
Report copying the completed slice separately because it still scales with history
length.

## Later observations

During a separately authorized run, match rejections by contract, bar size, feed and
timestamp to the next emitted snapshot, saved data where available and a fresh IB
historical response. Record whether each value remained invalid, was missing or was
replaced. Use that evidence to decide permanent filtering or recovery. No broker
requests or storage changes belong to this implementation stage.
