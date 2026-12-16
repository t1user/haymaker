# Stage 3. Confirm all old bracket cancellations before the BAG

## Scope and dependencies

Use the execution guard from stage 1 and the per-signal records from stage 2.
Change `SignalFutureRollExecutor`, Book's signal transfer checks and the
Controller's broker position comparison. Include restoration after rejection
in the same change that moves cancellations ahead of the BAG. Stage 4
extends the submission and confirmation routines to the destination.

## Agreed design

Cancel all old brackets before moving any exposure. Wait for every
cancellation and verify unchanged holdings before submitting the BAG.
This leaves a temporary interval without brackets. An old bracket that
executes during cancellation must prevent the planned BAG from going out.
If the broker rejects the BAG without any fills, automatically restore
the cancelled brackets on the old expiry.

## Implementation

1. In `haymaker/components/execution/future_roll.py`, use `_refresh_pending`
   to settle all participants' adjustments and refresh their holdings together.
   Verify initial installation for an OPEN that finished while waiting.
   Skip flat signals. Check both expiries, market availability, ownership
   and all working bracket terms before the first cancellation. Verify the
   destination tick when translating bracket prices.
   Reject conflicting, duplicate or unresolved orders. An established holding
   can have both roles, either role or neither.
2. Freeze the group before cancellation. In `haymaker/book/core.py`, use
   the shared writer to confirm one checkpoint containing every participant's
   original bracket terms and IDs before sending any cancellations. Recheck
   the current generation, safety, positions and orders on confirmation.
   A failed write must leave broker orders untouched.
3. Send cancellation requests consecutively through Controller. Check every
   captured ID, including any sibling the broker cancels. Reuse stage 2's
   pending handling. Resume from callbacks or reconciled Book evidence.
   Start a bounded wait even if no scheduled sync is due. A timeout requests
   recovery. Missing evidence cannot authorize the BAG.
4. Compare the frozen participants against Book and both physical expiries
   against fresh broker quantities. Include unrelated and opted-out holdings.
   Reuse `verify_broker_position_source` in
   `haymaker/controller/sync_coordinator.py` through Controller. Serialize
   position requests across rolls and sync without waiting on a lock held by
   the caller during recovery. Check account, conId, broker
   generation and Book changes across the await. Retry stale observations
   within a deadline. Use supervisor recovery for unavailable requests.
   Keep this narrow comparison independent of a full sync.
5. Only after these checks may a nonzero group enter `SUBMITTING_ROLL`.
   Preserve the separate confirmed BAG checkpoint and the sole live
   continuation authorized to send it. Revalidate before sending. Never
   restart at `PLANNED` and discard the saved brackets after cancellation.
   An orphaned submission intent still requires broker review.
6. Submit one BAG for the frozen signed net. Keep both endpoint movements
   at zero until actual fills. Wait for complete, balanced normalized
   execution evidence and the actual weighted spread. Explicit legs
   supersede aggregate movement. Track a working partial until it fills
   or terminates. Escalate a stalled BAG to recovery with the unprotected
   quantities. Preserve partial movements on review.
   Change `Book.transfer_signal_position` to require this evidence and
   confirmed group cancellations. Remove the old post-fill cancellation path.
7. Preserve the zero-net exception. For offsetting holdings, obtain the
   single valid spread quote before cancelling to limit time without
   brackets. Recheck the group and use the same cancellation checks. Send
   no BAG. An entirely flat group needs no quote, cancellations or BAG.

Update `haymaker/components/AGENTS.md`, the Book rules in `AGENTS.md` and
`docs/source/execution.rst`. Explain the two checkpoints, the interval
without brackets, automatic restoration after rejection and what evidence
operators need after an interruption.

## Restore the original brackets after BAG rejection

1. In the signal executor, handle rejection at registration, on subsequent
   callbacks and during recovery. Check the registered BAG for this generation
   after Book accounting. Use `OrderInfo.rejected` and terminal status.
   Require zero verified quantity, no BAG or leg executions, no gaps and no
   conflicting evidence. A timeout, disappearance or cancellation alone
   cannot establish rejection.
2. Verify both expiries against fresh broker quantities. Recheck each
   frozen holding, its identity, all original cancellations and the absence
   of competing orders. Persist the restoration phase before sending.
   Defer the ordinary rejection block until restoration has run. Keep
   Controller safety checks active.
3. Use the saved working terms on the old contract for each affected
   signal, independent of `controller.missing_brackets`. Recreate only
   the roles cancelled by this roll. Keep the original quantities, prices,
   trailing terms and OCA type. Use a fresh OCA group per signal, new
   order identities and default transmission. Submit consecutively and
   confirm each outcome. Never transfer a holding or target, add a spread
   adjustment, submit destination brackets or retry the BAG.
4. On restart, rebind registered restorations. Never repeat an uncertain
   submission. If a restored bracket fills, account for it on the old
   contract and recheck holdings and siblings before proceeding. Preserve
   confirmed survivors. Escalate failed or uncertain restoration immediately
   with the affected holdings, order IDs and any remaining exposure.

After verified restoration retain the existing
rejected-roll review. Record that the brackets are back in place. Do not
emit successful roll completion or advance the schedule marker.

## Other failures

Account for an old bracket fill once on the old expiry. Stop the roll,
preserve the actual holdings, pending orders and saved terms, and request
immediate reconciliation. Never re-net the frozen group. A terminal partial
or uncertain BAG outcome requires review. Do not retry the BAG or recreate
brackets against uncertain quantities.

Keep local submission suppression and cancellation without confirmed
rejection on the existing review path. Report unprotected holdings
immediately. A BAG rejection with any leg execution also requires review.

## Validation

In `tests/test_roll_end_to_end.py` and `tests/test_future_roller.py`,
record the sequence of writer confirmations, broker calls and callbacks.

- Delay either checkpoint and each cancellation independently. Assert zero
  BAGs until the final confirmation. Inject a fill, changed holding, safety
  fault, disconnect or failed write at each boundary. No stale BAG may follow.
- Test a waiting OPEN, a pending CLOSE, an established holding with each
  bracket combination, an all-flat group, offsetting signals and signed
  nonzero groups. A failed zero-net quote must leave old brackets intact.
- Restart before the BAG, with an orphaned intent, after registration and
  after each leg. Verify no duplicate spread, no early transfer, correct
  broker net on both expiries and prompt review on a cancelled partial.
  Keep contract execution tests unchanged in meaning.
- Reject the BAG immediately, asynchronously and during disconnection.
  Verify automatic restoration exactly once under every missing-bracket
  policy. Check each original role combination, both directions, TRAIL,
  unchanged prices and targets, and no new spread. Repeat with a conflicting
  fill, a changed position, a failed restoration and an uncertain submission.

## Implementation notes

The signal executor checks the broker generation after each cancel
and after BAG submission. A synchronous disconnect can invalidate the
rest of a batch before the next event-loop turn.
