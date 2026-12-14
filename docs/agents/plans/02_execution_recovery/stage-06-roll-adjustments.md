# Stage 06. Share roll adjustment handling and skip unnecessary searches

## Scope and dependencies

Use the outstanding adjustments from stage 02 and retain stage 05's price
rules. Both roll executors currently bind the same events and reload the
same durable work. Keep signal and contract accounting distinct.

## Implementation

- Move the duplicate adjustment binding, filled and cancelled callbacks and
  deferred series lookup to the existing `FutureRollExecutor` in
  `haymaker/components/execution/future_roll.py`. Use `book.bind_order_events`.
  Reload the current series before advancing. Preserve the executor's mode,
  participant and generation checks across reconnects and late events.
- Use stage 02's check at both contract endpoints and for all unprocessed
  signal participants. A terminal adjustment with an execution gap must
  wait for accounting. Resume from reconciled Book state if no further
  broker callback occurs. Keep each executor's own transfer and refresh rules.
- In `_physical_signals`, return the keys of all non-flat holdings directly
  when their quantities have one sign and sum to the requested net using the
  existing tolerance. Keep the zero-net case and the deterministic smallest
  subset search for offsets. During refresh, completed logical participants
  can change the requested net. Same direction alone is insufficient.
- Remove the duplicate methods once all callers use the shared path. Keep
  the durable roll stages and the public API unchanged.

## Agreed sequencing for an entry that finishes during a roll

A signal roll can enter `WAITING_FOR_ACTIVE_WORK` with a partially filled
OPEN. Skipping initial protection for every unfinished roll would let the
BAG move the position without an old stop to replace. The end-to-end check now
requires a completed roll and an active stop on the new Contract.

While the roll waits for a completed
entry, allow the owning model to install initial protection on the held
Contract. Require the active initial stop before submitting the BAG. Apply
the same ordering when sync recovers the entry without a callback. Leave
established missing stops to the configured policy.

## Validation

Run `tests/test_future_roller.py` and `tests/test_roll_end_to_end.py`.
Check both modes after split status and execution delivery, a cancelled
adjustment and recovery of waiting work. Each roll should advance once.
Verify a same-direction group bypasses subset enumeration without a timing
threshold. Retain mixed signs, completed offsets, flattened participants
and impossible allocation coverage.
