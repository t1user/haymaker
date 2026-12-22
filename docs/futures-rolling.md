# Futures roll sequencing

See [selection](runtime-and-components.md#qualification-and-selection) and
the [strategy guide](source/execution.rst#futures-rolling) for selector roles,
configuration and operator checks. `controller/future_roller.py` coordinates
`components/execution/future_roll.py` and `book/rolls.py`. Keep the model and
executor compatible until completion.

## Discovery and reservation

- Controller owns discovery and recovery coordination. One configured
  FutureRollExecutor family owns durable sequencing. Contract and signal
  families cannot mix. Preserve mode/executor name while a roll is incomplete.
  Reserve both contract endpoints through BLOCKED. Only COMPLETE releases
  them for independent target adjustments.
- Defer discovery on a cached endpoint mismatch until reconciliation succeeds.
  Keep callbacks and the workload generation active while adjustments settle.
  Only lifecycle suspension invalidates them.
- Default PastToActiveRollPolicy rolls only selector `past_contracts` into ACTIVE,
  retaining NEXT and later eligible expiries. Custom FutureRollPolicy selects
  triggers and same-series destinations from a date-refreshed selector.
  Stable RollDecision occurrence labels prevent repeated fixed-schedule rolls.
  Custom schedulers may call `controller.future_roller.roll()`.
- Bracket models default to `auto_roll_futures=True`. `False` is the per-signal
  opt-out. Runtime publishes the declarations to Controller after composition.
  Filter holdings using `Controller.future_roll_policies` before applying any
  trigger or destination policy. SignalModels do not declare this policy.
- Contract rolls wait for endpoint adjustments and save repeat-safe target
  transfers. Set the old target to zero and add its previous quantity to the
  destination target. Newer explicit targets take precedence. serial convergence resumes after completion.

Scheduled discovery follows [serialized sync](order-recovery.md#sync-order).
Coalesce requests during discovery without losing work after the current
comparison. On signal roll completion notify all participants before
requesting fresh reconciliation and the bracket policy check.

Contract discovery enumerates `book.targets.all()`, then checks the
corresponding holdings. Withdrawal of a rejected decision can therefore
hide a non-flat holding. `target_transfers()` uses zero for a missing
destination target, even if that expiry has a holding. Verify actual
positions separately from targets. Persist transfers with completion.

## Signal roll checkpoints

The group can change while entries settle. After freezing the group, any
unaccounted change can invalidate both the spread size and the exits.
A queued write alone cannot authorize an irreversible broker action.

- Wait for all participating adjustments. Verify the initial stop on the
  old Contract after a waiting OPEN. Wait for PendingSubmit exits to receive
  broker acknowledgement. Refresh all holdings together and
  block replaced positions. Submit one BAG for the signed sum of eligible
  quantities. A zero net needs one quote unless every signal is flat.
  Compare both endpoints including unrelated and opted-out holders.
- Before cancellation save each old exit ID, already accounted quantity
  and intended replacement terms. A partial exit can roll its remainder.
  Wait for a sibling resize or cancellation when its size still disagrees.
  Confirm the group checkpoint before cancelling. A new execution after
  that checkpoint blocks the transfer.
  Keep the writer guard across reconnects. Resume cancellation from current
  evidence after confirmation. Retain outstanding exits of a participant
  that closed while waiting only for cancellation. Never restore or copy them.
  Block on unverified broker orders on either expiry.
  Compare fresh quantities on both expiries. Restore the original terms only
  after a verified zero-fill BAG rejection and fresh comparison. Block for
  review after restoration.
- Before sending a signal roll BAG, confirm its exact `SUBMITTING_ROLL`
  operation through the shared writer. Register the actual ID with the
  order in one mutation. An orphaned intent requires broker review.
- Only the live signal executor that requested a submission checkpoint
  may send the BAG after acknowledgement. Recheck connection generation,
  reset, safety and holdings. Losing the continuation before registration
  requires review. Never retry by matching spread size or broker net.

Serialize fresh position requests with sync. Obtain the zero-net quote
before cancellation. Broker absence or pending cancellation never proves
cancellation. A verified rejection can restore the old exits only after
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

## Exit transfer

- Keep roll bracket construction and verification in `_roll_brackets.py`.
  Pass current evidence into these functions. Only the executor reads Book,
  binds listeners and acts on a request to cancel a sibling or block a roll.
  Recheck the broker generation, roll generation and phase after every
  cancellation or submission before continuing or starting a timeout.
- Keep original terms, outstanding IDs, fresh OCA group and replacement IDs
  per signal in RollState. Bind PendingCancel without resending.
- Save old exit terms before cancellation and remove outstanding IDs only with
  confirmed cancellations. Rebind the recorded replacement before continuing.
  Release temporary state with final target transfers and retain schedule markers.
- Add the signed spread once to absolute exit prices, including fixed
  stop prices, triggers and any explicit trailing stop level. Keep distances
  and offsets unchanged, including TRAIL `auxPrice`.
  Use only applicable prices. Zero and negative levels are valid. A TRAIL
  can expose a distance without its moving level. Preserve an explicit
  level when available. Derive a FIX PEGGED trail from the saved adjusted
  amount or its original inputs before cancelling.
- Book transfers the position and adds the signed spread to
  `ProtectionState.price_adjustment` once. Preserve the original entry facts.
  In the same write move a matching nonzero target on the old Contract with its holding.
  Keep flat, opposite and separately directed targets unchanged.
  A legacy position without a verified basis retains an unknown adjustment.
- For established holdings, confirm old cancellations before transferring
  the logical holding. Confirm the batch checkpoint, then send captured exits
  consecutively in one turn, stop first per signal, with default transmit.
  Verify identity, acknowledgement, side and working size. Use the saved
  placement options for the new orders. The wrapper can retain local TIF,
  outsideRth, OCA and adjustment settings on acknowledgement. Comparing
  them with our request cannot prove acceptance of those settings.
  Cancel a live sibling on full execution, then wait for terminal accounting
  and confirmed cancellation. Recheck both expiries before release.
  A lone take-profit gets a fresh OCA group. With neither exit, transfer
  the holding alone. Controller applies policy after group completion.

- Treat a proven rejection of a copied exit without fills as a missing leg.
  Wait for pending outcomes. Block ambiguous submissions, old exits that
  fill during cancellation and partial destination exits during transfer.
  Preserve the target and remaining order for review. A verified full
  destination exit retains the ordinary protective direction block.

Retain each signal's terms and replacement IDs by generation until release.
A cached order can still show local options. Check actual acknowledgement,
executions and cancellation before releasing either endpoint.

## Verification

Use `tests/test_future_roller.py` and `tests/test_roll_end_to_end.py` with
the [independent broker ledger](recovery-verification.md#broker-events-and-confirmations).
Check both expiries between execution and status, across disconnects and
after restart at a saved checkpoint. Verify the next adjustment and each
surviving exit. A flat aggregate alone cannot verify participant attribution.
