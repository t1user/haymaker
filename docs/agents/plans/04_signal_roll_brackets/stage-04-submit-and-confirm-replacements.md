# Stage 4. Submit replacement brackets together and verify the roll

## Scope and dependencies

After stages 1 through 3, extend the submission and confirmation routines
for rejected BAGs to successful transfers in `SignalFutureRollExecutor`.
Leave ordinary entry, CLOSE and missing-bracket restoration rules unchanged.

## Agreed design

Send replacement brackets consecutively with the default `transmit`
behavior. Use one fresh OCA group per signal. The executor must verify all
outcomes before it releases the group. A successful scheduled sync cannot
prove that every requested bracket reached the broker.

## Implementation

1. Only a complete spread or a verified zero-net observation authorizes
   destination work. Use `Book.transfer_signal_position` once per nonflat participant.
   Preserve the position ID, entry facts and direction block. Move a
   satisfied target with its holding. Preserve newer flat, opposite or
   separately directed targets and their metadata. Add the signed spread
   once to the cumulative adjustment. Keep an unknown basis unknown.
2. Prepare only the roles captured for each signal. Size each bracket
   against that signal's holding, even for opposing signals. Translate
   absolute prices by new minus old and round to the destination tick.
   Preserve distances, percentages, offsets, TRAIL `auxPrice` and the
   existing handling of adjusted orders. Retain the compatible OCA type.
   Use a fresh group even for a single bracket. Omit old broker IDs,
   parent links and any copied `transmit` override. Controller assigns
   new references.
3. Replace the acknowledgement-driven handoff between `_install_stop`
   and `_install_take_profit` in
   `haymaker/components/execution/future_roll.py`. Use the normal
   `Controller.trade` path as in `BracketExecutionModel._install_entry_brackets`.
   Submit the stop first when present, then its sibling and the next
   participant's brackets in the same event-loop turn. Register each order,
   queue its write and bind callbacks before proceeding. Do not wait for
   acknowledgement or yield between normal submissions.
4. Recheck current ownership and holdings after synchronous broker callbacks.
   Stop sending stale quantities if a fill or conflict has already changed
   the position. Persist enough progress to distinguish a known unsent role
   from a submission whose outcome is unknown. Rebind registered orders on
   restart. A missing registration alone cannot justify another submission.
5. Share a small confirmation routine with stage 3's restoration path.
   Check the old contract and original terms after rejection, or the new
   contract and translated terms after transfer. Run it after submission
   and resume on status, cancellation and fill events after Book accounting.
   Reuse it on recovery. Match the current generation and all participants,
   including those with no replacement. Bound the wait and cancel obsolete
   callbacks on completion, failure or disconnect.

The executor confirms one batch checkpoint after the last logical transfer.
Before this checkpoint all roles are unsent. After it, only the originating
continuation can send the batch. Recovery requires every registration or
stops for review. This preserves consecutive submissions without assuming
that an absent ID means the broker received nothing.

## Conditions for successful transfer

- Confirm every old cancellation, including for a zero-net group. Verify
  the complete spread evidence or the zero-net observation. Compare both
  expiries using stage 3's fresh position check. Account for intervening
  fills. Discard a result invalidated by a
  concurrent mutation. Do not start a full sync inside confirmation.
- Verify each requested role against the registered order and broker
  acknowledgement. Check owner, position ID, contract, action, outstanding
  quantity, OCA group and type. Require `PreSubmitted` or `Submitted` for a
  working order. Check for extra competing brackets. `PendingSubmit` and
  `PendingCancel` remain pending. A timeout or conflicting evidence requires
  recovery or review. Never infer that IB rejected a late OCA member.
- A proven zero-fill rejection of a destination bracket leaves a missing
  bracket. A rejected BAG follows stage 3 instead. Keep compatible
  survivors. After a successful transfer, Controller applies
  `controller.missing_brackets`. A full bracket fill follows the ordinary
  flattening and direction rule. Confirm that no sibling remains executable
  against a flat position. Request cancellation of any verified live sibling
  and wait for confirmation.
- For a partial fill during transfer, retain the accepted target and working
  remainder. Account once, stop further submissions and block for review.
  Inspect both orders, including any sibling already sent at the original
  size. Report excess working quantity immediately. Do not assume OCA
  resized it, reopen the difference or adopt a reduced target.
- Call `_complete` only if all participants pass. Preserve schedule markers,
  release temporary state and notify all participating models once. Resume
  convergence against the current holding and latest target. Coalesce
  the comparison and policy check requested by
  `FutureRoller.onRollCompletedEvent` with pending scheduled work. Keep
  failure recovery independent.

Update the roll sequencing and recovery descriptions in
`haymaker/components/AGENTS.md`, `AGENTS.md` and `docs/source/execution.rst`.

## Validation

Extend `tests/test_roll_end_to_end.py`, `tests/test_future_roller.py` and
`tests/test_bracket_recovery.py`. Withhold every acknowledgement and check
that all expected requests already exist before the first reply. Release
them out of order. Delay the final broker comparison and verify no early
completion, model convergence or policy action.

Cover both directions, either role alone, neither role, TRAIL and fixed
prices, opposing signals, a wrong OCA group or type, an oversized sibling,
missing acknowledgements, rejection of either role, full and partial fills
and superseding CLOSE or REVERSE targets. Verify no duplicate submission on
rebind, repeat callback or restart. Confirm ordinary installation and all
four missing-bracket policies retain their existing behavior.
Run the same confirmation tests on restored old brackets after BAG
rejection. Verify that restoration cannot emit a successful transfer.

## Implementation notes

A disconnect during submission invalidates the remaining sends, even if
the broker callback returns a registered order. A restored exit that fills
leaves the roll under review after verification of the remaining exits.
