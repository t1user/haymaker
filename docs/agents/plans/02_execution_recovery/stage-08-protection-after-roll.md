# Stage 08. Retain the price basis for protection after a roll

## Scope and dependencies

Stages 04 and 05 establish the conversion and spread rules. Stage 09 needs
the original bracket settings on the currently held Contract after a cold
restart. `ProtectionState` keeps the weighted OPEN price and entry Contract.
A roll moves the position to another Contract. `RollState` releases the
reference price and exit terms when the participant finishes. The entry and
cancelled orders can also leave Book.

## Persistence design

Keep the original entry facts intact. Store one optional cumulative signed
`price_adjustment` to `ProtectionState` in the same `signal_execution` document.
With recovery-compatible model settings, the saved inputs and this adjustment
let the model rebuild the initial legs on the held expiry. This avoids
keeping Trade history, broker-maintained trail levels or a second collection.

- In `haymaker/book/positions.py` and `haymaker/book/core.py`, initialize
  the adjustment to zero for a verified complete entry. Unknown is distinct
  from zero. Clear it with the position on flat, reversal and reset.
- When `SignalFutureRollExecutor._after_roll_fill` moves the matching
  participant to the new Contract, have Book apply the signed reference
  price in that same position write. Require the expected old Contract,
  signal, model and position ID. A retry already on the destination must
  not add the spread again. Cover logical and physical participants.
- For a position that rolls twice, the adjustment is the sum of the two
  signed spreads. Apply it once to entry-relative absolute prices. Use the
  held inputs and the same price semantics and tick rounding as stage 05.
  Prove the result against the original leg translated onto the held expiry.
  If rounding or missing evidence makes the terms unprovable, report the
  limitation before substituting a different persistence design.
- Update the codec and `scripts/migrate_components_state.py` together.
  The converter currently leaves entry facts empty for held positions.
  Use only verifiable `dev` evidence tied to that position and Contract.
  Check the original bracket memo against its attributed entry evidence
  during offline conversion. Keep the existing bounded archive pass.
  A memo copied through a legacy roll cannot prove the spread. Leave
  unavailable facts unknown. A valid surviving stop remains valid.
- Document the evidence and limits in `docs/source/storage.rst`,
  `docs/source/execution.rst` and `haymaker/components/AGENTS.md`. This is the
  first components format. No data upgrade is needed.

## Validation

Run `tests/test_book.py`, `tests/test_components_migration.py`,
`tests/test_future_roller.py` and `tests/test_roll_end_to_end.py`.
Restore after an interrupted transfer and two successive rolls with opposite
spread signs. Check the original price, cumulative adjustment and held
Contract after each restart. Verify conversion with proven and unavailable
entry facts and no stale inputs after flat. Require no reads of archived
orders or the blotter at runtime.
