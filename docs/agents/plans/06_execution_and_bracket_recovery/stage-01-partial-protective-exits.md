# Stage 1. Recover after a partial protective exit

## Scope and dependencies

This fix can ship independently. The cancelled partial OPEN path already
protects the reconciled entry. Leave that path unchanged.

Open two units, then fill one unit of the stop. Controller can reconcile
one held unit and a working stop for one. The accepted target still says
two. On restart, `BracketExecutionModel._converge` rejects the implied
same-side resize. The same failure occurs on shorts and take-profits.

## Proposed change

1. In `haymaker/book/positions.py`, use the pre-fill state in
   `SignalExecutionState.with_fill`. For a STOP_LOSS or TAKE_PROFIT, reduce
   a satisfied target only when the holding keeps its sign and strictly
   decreases in magnitude. Match the exit to the held position ID and
   model. Reuse Book's signal and Contract checks and the state's existing
   target attribution checks. As in `Book.transfer_signal_position`, the
   target must name the held Contract and equal the old signed holding.
2. Replace only `target_quantity` with the signed remainder. Retain the
   decision timestamp at full precision, metadata, opening inputs, held
   protection, original entry size and price, cumulative adjustment,
   installation evidence, position ID and direction block. Keep existing
   flat handling, including blocking re-entry in the exited direction.
   Leave an absent target absent. Preserve a pending close, reversal,
   target on another Contract or other unsatisfied decision on partial
   fills. Never infer intent from fill time.
3. In `haymaker/book/core.py`, use the existing `Book._apply_executions`
   path for live and recovered records. Exclude exits owned by an unfinished
   roll, including a blocked roll. For a protective order, look up
   `book.rolls.for_signal` once per batch. Check the signal's frozen
   `RollBrackets.order_ids()` for originals and replacements. Pass this
   fact through `PositionStore._after_fill`. After release, treat the copied
   exit as ordinary even if it still carries a roll generation. Keep
   roll accounting and blocking intact.
4. Save the target with the position and normalized fills in the existing
   Book operation. Each new fill sees the preceding remainder. Add no
   follow-up write, broker request or startup correction. Do not weaken
   the model's resize guard or infer a sibling's remaining quantity.
   Keep current reconciliation and missing-bracket policies for missing
   or incompatible exits. Already persisted mismatches without new fill
   evidence still require review.

Document partial and full exits in `docs/source/execution.rst` and update
the Book and bracket rules in the root and component `AGENTS.md` files.

## Validation

- Extend `tests/test_book.py` with consecutive reductions and flattening
  in both directions. Check every preserved field, superseding decisions,
  duplicate execution IDs and multiple fills recovered together. Assert
  one durable mutation per accounting operation.
- Use `restart_entry` in `tests/test_bracket_recovery.py`. Round-trip the
  order and state savers through BSON. Cover each side and protective role
  with the execution either accounted before shutdown or learned during
  sync. Run Controller, model recovery and another sync. Assert matching
  signed quantities, intact protection and no new orders or cancellations
  with compatible exits. For a paired exit, set the sibling quantity
  explicitly in the broker fixture. Exercise an incompatible survivor
  separately. Never assume IB has resized the sibling.
- Run the signal execution and roll end-to-end tests. Preserve
  `test_group_exit_race` and `test_partial_then_second_exit_fill_stays_blocked`.
  Check a partial exit after roll release aligns the target on the new
  Contract. Keep the execution before the corresponding live fill status.
  Recheck partial OPEN recovery, manual closes and genuine resize rejection.
