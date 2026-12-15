# Stage 07. Move a satisfied signal target with its holding

## Dependency and failure

Stage 02 defines superseding decisions during a roll. The existing
`test_signal_roll_preserves_position_and_pending_reversal` expects an
unchanged target to point at the old expiry. Once that expiry drops out
of the qualified registry, `Book.validate_ownership` can fail on the
target before Controller starts. The holding and working stop can both
be on the valid destination.

## Implementation

1. In `Book.transfer_signal_position` in `haymaker/book/core.py`, keep the
   current generation, participant, balanced movement, quantity, ownership,
   endpoint and reference price checks. Re-read the current signal state
   after the BAG fill or logical transfer. Keep the position and target
   change in one Book operation when stage 09 moves the call after confirmed
   cancellation. Stage 20 will prove movement on the whole group before
   transferring each participant. Its spread applies to every eligible signal.
2. When the signal target belongs to that position's owner, names the old
   Contract and has the same nonzero signed quantity as the holding, replace
   only its Contract with the destination. Preserve its creation time,
   decision metadata and target inputs. Move the position, matching target
   and cumulative protection adjustment in the same signal state write.
   Emit target feedback using the resulting destination.
3. Preserve a flat decision, pending opposite direction, explicit different
   destination or absent target. A new decision may arrive during the roll.
   Never overwrite it from a participant snapshot. Preserve the position ID,
   held protection inputs, original entry Contract, quantity and price,
   `stop_installed` and any unknown adjustment.
4. Preserve idempotence if recovery repeats the transfer with the holding
   already on the destination. Test `ROLL_FILLED` in this commit and the
   confirmed cancellation boundary once stage 09 changes the sequencing.
   A matching old target can be updated with current participant evidence.
   Add the spread only once. Keep contract execution target transfers
   unchanged.

## Already completed rolls

The recommended boundary is to fix new and provably in-progress transfers.
`RollState._released` drops participant attribution. A matching quantity
alone cannot prove why a historical target points elsewhere. For an already
released roll with an invalid target, retain strict validation and document
what the operator should compare before offline repair. No automatic history
scan, silent rewrite or waiver of registry membership is planned. Any broader
repair requires a separate decision and evidence of affected state.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_roll_end_to_end.py tests/test_future_roller.py tests/test_book.py tests/test_contract_registry.py tests/test_bracket_recovery.py`.

- Change the old expectation in the named test. With no reversal the target
  follows ACTIVE. With a pending reversal the close uses ACTIVE and the new
  OPEN uses the requested NEXT with its own inputs. Include a flat request,
  a separately selected expiry and a repeated transfer.
- Restore fresh Book and registry objects with the old expiry no longer
  qualified and old orders retired. Exercise the same ownership validation
  used in `haymaker/runtime.py`. Verify an intentionally unresolved pending
  expiry still fails. Check the original entry basis remains usable for
  restoration on the destination.
- Roll twice with signed spreads of opposite signs. Check each adjustment
  once, including a simulated restart between the signal write and the next
  roll stage. Verify no second BAG or duplicated price translation.

Update the target and roll sections of `docs/source/execution.rst` and
`haymaker/components/AGENTS.md`. Record the single-write rule under Book
ownership in root `AGENTS.md`.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
