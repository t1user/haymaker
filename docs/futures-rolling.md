# Futures roll sequencing

See [selection](runtime-and-components.md#qualification-and-selection) and
the [strategy guide](source/execution.rst#futures-rolling) for selector roles,
configuration and operator checks. `controller/future_roller.py` coordinates
`components/execution/future_roll.py` and `book/rolls.py`. Keep the model and
executor compatible until completion.

## Discovery and reservation

- Use one FutureRollExecutor family for the process. Preserve its mode
  and name until all accepted rolls complete. Resume saved endpoints and
  generations independently of the current selection.
- Only discover work with `book.auto_roll_futures` enabled in a reconciled
  workload. [Reset](order-recovery.md#reset) never constructs a roll executor.
  Enumerate Book positions, including contract holdings whose submitting
  decision was rejected or cancelled. Match qualified `conId` values to
  the registry selector's `past_contracts` and move those holdings to
  ACTIVE. Leave early NEXT and later holdings alone.
- Serialize scheduled discovery with [reconciliation](order-recovery.md#sync-order).
  Coalesce requests without losing the next comparison. Defer on cached
  endpoint discrepancies. Keep callbacks active while adjustments settle.
  Only lifecycle suspension invalidates them.
- Reserve a contract specification or participating signals through BLOCKED.
  Accept newer targets while the roll waits. A contract roll waits for all
  adjustments on the specification, then reads the remaining quantity on
  the old expiry. If that expiry is flat, complete without a BAG.
- Before a BAG in either mode, confirm `SUBMITTING_ROLL` through the shared
  writer. Only the requesting continuation in the same workload may send
  the order. Recheck the workload, safety and holdings. Register its actual ID and
  order in one mutation. An orphaned intent requires broker review. Never
  retry based on a matching spread size or broker net.
- Compare fresh broker quantities on both expiries before release. COMPLETE
  resumes convergence against the latest decision, if any. Preserve the
  target and its timestamp through every stage. Signal completion notifies
  participants before requesting reconciliation and the bracket policy check.

## Signal roll checkpoints

The group can change while entries settle. After freezing the group, any
unaccounted change can invalidate both the spread size and the brackets.
A queued write alone cannot authorize an irreversible broker action.

- Wait for all participating adjustments. Verify the initial stop on the
  old Contract after a waiting OPEN. Wait for PendingSubmit brackets to receive
  broker acknowledgement. Refresh all holdings together and
  block replaced positions. Submit one BAG for the signed sum of eligible
  quantities. A zero net needs one quote unless every signal is flat.
  Include unrelated holders in both endpoint comparisons.
- Before cancellation save each old bracket ID, already accounted quantity
  and intended replacement terms. A partially filled bracket can roll its working remainder.
  Wait for a sibling resize or cancellation when its size still disagrees.
  Confirm the group checkpoint before cancelling. A new execution after
  that checkpoint blocks the transfer.
  Keep the writer guard across reconnects. Resume cancellation from current
  evidence after confirmation. Retain outstanding brackets of a participant
  that closed while waiting only for cancellation. Never restore or copy them.
  Block on unverified broker orders on either expiry.
  Compare fresh quantities on both expiries. Restore the original terms only
  after a verified zero-fill BAG rejection and fresh comparison. Block for
  review after restoration.
Serialize fresh position requests with sync. Obtain the zero-net quote
before cancellation. Broker absence or pending cancellation never proves
cancellation. A verified rejection can restore the old brackets only after
a fresh comparison.

## BAG accounting

- Use `params["roll_signals"]` for a shared signal BAG. Validate every
  participating position, both registered endpoints and the signed net.
  Keep single-owner fields empty. Preserve one actual order, its executions
  and fees through reporting and audit, even after the roll is released.
- In both modes, each aggregate BAG execution moves both expiries once.
  Use the aggregates for quantity and weighted spread price. Validate and
  retain leg details for fees and audit. Only use legs for movements when
  no aggregate exists. Use the same Controller settlement callback for
  spreads and other adjustments. Transfer only after the order is done,
  the movements balance and the spread price is known. Fees can follow.
- Keep one BAG ID, spread and pair of signed movements on RollState across every transfer.
  Use Controller's adjustment callback for the BAG. Keep ROLL_ORDER_ACTIVE
  through the execution to status interval, even when both movements balance.
  Preserve movements on BLOCKED. Use the cursor only to transfer each
  logical holding. Never re-net a partial group.

Match the BAG to the frozen group independently of the participant cursor.
Reject unfinished records with per-participant movements. For the physical
net, substitute each participant's starting holding and include subsequent
position changes. Count the group's movements once, even when blocked.
Keep unrelated holdings on both expiries.

## Bracket transfer

- Keep roll bracket construction and verification in `_roll_brackets.py`.
  Pass current evidence into these functions. Only the executor reads Book,
  binds listeners and acts on a request to cancel a sibling or block a roll.
  Recheck the broker generation, roll generation and phase after every
  cancellation or submission before continuing or starting a timeout.
- Keep original terms, outstanding IDs, fresh OCA group and replacement IDs
  per signal in RollState. Bind PendingCancel without resending.
- Save old bracket terms before cancellation and remove outstanding IDs only with
  confirmed cancellations. Rebind the recorded replacement before continuing.
  Release temporary state only on completion.
- Check the captured order types and adjustments for the entire group before
  the first cancellation, including on recovery. Skip translation checks for
  flat participants whose brackets only need cancellation. Block the roll if any
  replacement needs an unsupported translation. Filter inapplicable broker
  price fields only when copying instructions for a roll.
- Add the signed spread once to absolute bracket prices, including fixed
  stop prices, triggers and any explicit trailing stop level. Add in decimal
  arithmetic before rounding to the destination tick. Keep distances
  and offsets unchanged, including TRAIL `auxPrice`.
  Use only applicable prices. Zero and negative levels are valid. A TRAIL
  can expose a distance without its moving level. Preserve an explicit
  level when available.
- Capture the bracket's submitted options and refresh its working prices.
  A converted bracket can lack those options. In that case use the available
  order fields. Resolve a FIX PEGGED trail from the adjusted amount or its
  original inputs before cancellation. Save the resulting TRAIL instructions
  in `BracketTerms`. Both replacement and restoration use those saved terms
  after restart.
- Book transfers the position and adds the signed spread to
  `ProtectionState.price_adjustment` once. Preserve the original entry facts.
  Preserve the signal's position ID and accepted decision.
  A legacy position without a verified basis retains an unknown adjustment.
- For established holdings, confirm old cancellations before transferring
  the logical holding. Confirm the batch checkpoint, then send captured brackets
  consecutively in one turn, stop first per signal, with default transmit.
  Verify identity, acknowledgement, side and working size. Use the saved
  placement options for the new orders. The wrapper can retain local TIF,
  outsideRth, OCA and adjustment settings on acknowledgement. Comparing
  them with our request cannot prove acceptance of those settings.
  Cancel a live sibling on full execution, then wait for terminal accounting
  and confirmed cancellation. Recheck both expiries before release.
  A lone take-profit gets a fresh OCA group. With neither bracket, transfer
  the holding alone. Controller applies policy after group completion.

- Treat a proven rejection of a copied bracket without fills as a missing leg.
  Wait for pending outcomes. Block ambiguous submissions, old brackets that
  fill during cancellation and partial fills of destination brackets during transfer.
  Preserve the target and remaining order for review. A verified full fill of a destination bracket retains the direction block.

Retain each signal's terms and replacement IDs by generation until release.
A cached order can still show local options. Check actual acknowledgement,
executions and cancellation before releasing either endpoint.

## Verification

Use `tests/test_future_roller.py` and `tests/test_roll_end_to_end.py` with
the [independent broker ledger](recovery-verification.md#broker-events-and-confirmations).
Check both expiries between execution and status, across disconnects and
after restart at a saved checkpoint. Verify the next adjustment and each
surviving bracket. A flat aggregate alone cannot verify participant attribution.
