# Stage 2. Track brackets for every signal in a roll

## Scope and dependencies

Build on stage 1. Change Book and the signal executor together so a restart
can identify every old and replacement bracket in one roll. Retain the
current BAG ordering until stage 3. Keep contract rolls unchanged.

## Agreed design

The previous `RollState` held bracket terms and order IDs for just the
participant at the cursor. Cancelling for the whole group requires the
terms for every signal at once. A callback for one signal must still match
after another signal starts its transfer.

## Implementation

1. In `haymaker/book/rolls.py`, store bracket progress per participant
   within the existing roll record. Tie each entry to the frozen signal,
   position ID and generation. Keep detached `ProtectionTerms` by role,
   original IDs, outstanding cancellations, transfer progress, expected
   replacement OCA identity and registered replacement IDs. Distinguish an
   empty set of brackets from a participant whose terms have yet to be saved.
   Record whether new IDs belong to restoration on the old expiry after
   BAG rejection or to replacement on the destination. Match only the
   contract for that phase. Keep status and executions in `OrderInfo`.
2. Keep the participant list used by `_bag_params` independent of mutable
   progress. Preserve the one BAG identity, `roll_signals`, signed movements
   and reference price. Validate the owner, model, contract, role, quantity
   and generation before applying a callback. Old brackets predate this
   generation, so match their captured identities against the active record.
3. Update `RollState._with_order` in `haymaker/book/rolls.py`. Adjust Book
   registration, rebind, fill handling and `Book._outstanding_reason`
   in `haymaker/book/core.py`. Save an order and its dependent changes
   together through the existing writer. Retain the rejected BAG and
   bracket evidence through restoration. Release temporary records on
   completion and preserve schedule markers. Keep blocked movements visible.
4. Adapt `SignalFutureRollExecutor` in
   `haymaker/components/execution/future_roll.py`. Bind each cancellation
   to its own ID. A matching `PendingCancel` is still outstanding even when
   `Trade.isActive()` is false. Wait without resending. Accept only verified
   `Cancelled` or `ApiCancelled` with no fills, execution gaps or conflicts.
   A missing order or an empty open-order list cannot prove cancellation.
   Re-read Book after synchronous callbacks and on every deferred continuation.
5. Update encoding, validation, restore and release in the same commit.
   Preserve completed schedule records. Reject incompatible unfinished
   records with a specific review reason when the saved terms or phase
   cannot be established. Do not guess missing terms or keep two active
   formats. Document the cutover check in `docs/source/execution.rst` and
   update the roll ownership rules in both applicable `AGENTS.md` files.

## Validation

Extend `tests/signal_execution_harness.py` with controllable cancellation
acknowledgements. Keep pending cancellations visible in broker evidence.
Exercise the real Controller and Book in `tests/test_book.py`,
`tests/test_future_roller.py` and `tests/test_roll_end_to_end.py`.

- Confirm two old brackets in separate loop turns, in either order and
  together. One outstanding `PendingCancel` must neither block the roll
  for review nor permit advancement. Include automatic sibling cancellation.
- Round-trip two participants with the same roles and opposing quantities.
  Deliver callbacks out of order, twice and from a previous generation.
  Verify that only the matching record changes and no order retires early.
- Restart with one cancellation pending, one order missing, a confirmed
  cancellation, a conflicting identity and an incompatible unfinished
  record. Verify safe waits or explicit review, stable completed markers
  and unchanged contract-roll recovery.
- Restore a saved rejection and one registered bracket on the old expiry.
  Verify that the original cancelled ID and the new working ID stay
  distinct and that neither can satisfy a destination order check.

## Implementation notes

RollState.brackets holds each participant's RollBrackets. Recovery
requires the saved OCA identity and phase flags. Generating new values
on decode could misidentify an accepted order after a restart.
