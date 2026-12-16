# Stage 20. Roll the net quantity of the eligible signals

## Dependencies and recommendation

Stages 02, 07 to 10, 13 and 16 cover pending decisions, signal targets,
exits, pricing, policy and opt-outs. Stages 18 and 19 prepare the submission
checkpoint and shared order attribution. This is the proposed switch to
one physical order per group. Change the executor and the interpretation
of its stored movements in the same commit. A running executor and Book
must agree about which fills move the holdings.

Use the set already selected for the same account, series, old Contract
and destination in this generation. Let `q_i` be each participant's signed
filled quantity after waiting for adjustments. Let `Q = sum(q_i)`.
The order size comes from this group. Account-wide net exposure remains
the reconciliation check. An opted-out or unrelated holder can make the
two quantities different.

| Eligible holdings | Broker work | Logical positions on the destination |
| --- | --- | --- |
| +3, -2 | BUY 1 spread | +3, -2 |
| -3, +2 | SELL 1 spread | -3, +2 |
| +3, -3 | No order, observe one spread | +3, -3 |
| +2, +3 | BUY 5 in one order | +2, +3 |
| All flat after waiting | No order or quote | No transfer |

For +3 and -2 the current subset search selects both whole positions
and trades five gross spread units. Netting removes four of those units.
Using the same execution rule for one-sided groups removes the need to
choose a participant to carry a trade. It also gives those signals a
shared execution price. A partially executed spread delays the entire
group. Keep independent fills and fees only where the broker supplied them.

## Implementation

### Freeze the roll before submission

1. Keep `FutureRoller._due_holdings` and `_check` in
   `haymaker/controller/future_roller.py` responsible for policy, occurrence
   labels, grouping and serialized series discovery. Preserve the selected
   endpoint pair. Exclude opted-out signals, other destinations, later
   occurrences and unrelated positions. Compare physical positions on both
   endpoints with the reconciled broker view. Preserve unrelated quantities
   and defer a cache mismatch to Controller.
2. In `SignalFutureRollExecutor` in `haymaker/components/execution/future_roll.py`,
   replace `_physical_signals` and the completed-subset arithmetic in
   `_refresh_pending` with a single scan. Wait for all participating OPEN,
   CLOSE and emergency work, execution gaps and initial installation from
   a waiting OPEN. Re-read quantities and identities together. Keep zero
   participants only for notifications. Block replaced identities. Save
   the stable participant order for recovery. Compute Q from this snapshot.
3. Before any physical submission, a confirmed change requires a fresh
   evaluation. After submission, freeze the quantities and order identity.
   Do not re-net the remaining queue after a fill, participant transfer,
   restart or newer target. Keep the latest accepted targets pending until
   the group finishes. A changed holding after submission needs actual
   fill accounting and reconciliation before further transfers.

### Execute and price once

4. For nonzero Q use stage 18 once and submit `abs(Q)` through Controller.
   BUY a positive Q and SELL a negative Q with the existing SELL-old,
   BUY-new BAG definition. Use stage 19's shared attribution for two or
   more nonzero participants. Keep single-signal attribution for one.
   Match the BAG by series, generation, executor, endpoints, frozen
   participation and registered order ID independently of the exit cursor.
   Enable shared submission only through the preflight checks from stage 19.
   Keep the signed order size, execution mode and group membership fixed
   on rebind. A different generation cannot claim a late execution.
5. For a nonempty offsetting group with Q zero, request one finite market
   price for the exact spread using the existing bounded quote path.
   Verify the generation and holdings again after the await. Store the
   result once. A missing quote cannot authorize transfer. For an all-flat
   group, complete without requesting a price. Restart during quote loading
   can repeat the read. Once the price is saved, recovery must reuse it.
   Never invent an execution or commission on either path.
6. For a traded group use the normalized quantity-weighted spread execution
   price. With explicit legs alone, use the new leg's weighted price minus
   the old leg's weighted price. Keep that sign on a SELL. A zero or
   negative spread is valid. Do not mix in a quote for offsetting signals.
   Persist `reference_price` with the verified movement. Every participant
   receives the same price exactly once. With spread S the total signed
   adjustment is `sum(q_i * S) = Q * S`. Keep actual fees on the order.
   Apply stage 13's tick rounding to final translated order prices only.
   A copied order receives this roll's spread. A reconstructed order uses
   the original entry basis and cumulative spread.

### Account for the physical movement once

7. In `haymaker/book/rolls.py` move the signed old and new movements to
   `RollState`. Keep only the logical owner, identity and signed baseline
   on `RollParticipant`. Remove `requires_trade` and the per-participant
   movement fields. Derive Q from the frozen participants. Preserve the
   contract executor's single-participant order and target behavior when
   adapting the shared balance check. Do not introduce a second ledger.
8. Use `roll_movements` on the normalized evidence in `RollState._with_bag`.
   Replace the group's two movements on each observation. Explicit legs
   supersede the aggregate fallback. Save order evidence before the updated
   roll in one Book operation. Keep the real partial quantities even on
   `BLOCKED`. Advance only when the old movement equals `-Q`, the new
   movement equals `Q` and no execution gap, discrepancy or review remains.
   A terminal status alone cannot advance. A cancelled partial requires
   review. Never submit the remainder automatically.
   Use the following evidence checks on recovery.

   | Stored progress | Recovery action |
   | --- | --- |
   | `SUBMITTING_ROLL` without a verified order after restart | Require review under stage 18 |
   | `ROLL_ORDER_ACTIVE` | Rebind the recorded order, account only missing executions and wait for complete evidence |
   | `ROLL_FILLED` with balanced movement and price | Continue the transfer even if the settled order has since retired |
   | Cancelling or installing exits | Resume from saved terms and IDs for the current participant, keeping group progress |
   | `BLOCKED` | Keep counting actual signed movement and any late evidence without advancing |
   | `COMPLETE` | Retain schedule markers and use ordinary positions. Never replay a BAG |

9. In `PositionStore.by_contract` in `haymaker/book/positions.py` retain
   the substitution of each participating baseline during unfinished
   signal rolls. Remove the baseline from its current logical Contract
   and put it on the old Contract. Add the group's signed movements once
   outside the participant loop. Preserve any intervening real exit delta
   on its actual Contract. Keep unrelated holdings untouched. Completing
   a roll must leave both physical quantities unchanged. Contract execution
   keeps its existing direct delta accounting in `Book._apply_executions`.

### Transfer each position and its existing exits

10. Reuse stages 07, 09 and 10 for each participant in saved order.
    Confirm cancellation before changing that logical holding. Recheck
    its identity and quantity. Preserve the position ID, original entry
    facts, satisfied target transfer, pending reversal and direction
    block. Use the full logical size for that participant's exits and
    its own OCA identity. The broker's net order size never sizes a stop.
11. Advance the cursor only through exit and holding transfers. Reset
    participant-local fields and retain the group order ID, movements and
    reference price. Resume the next transfer directly. Never return to
    `PLANNED` to submit another BAG or obtain another spread. Reject stale
    callbacks. If late explicit legs temporarily invalidate balance,
    pause further transfers and reconcile. Use the signed movement for
    each endpoint supported by current evidence. Preserve the transfer
    cursor and original applied price. A conflict with an already applied
    price needs review. Never translate an already transferred position twice.
12. Complete only after every transfer or verified flat skip, balanced
    movements and settled exit outcomes. Release temporary state, retain
    occurrence markers, notify all participants and apply stage 08 once.
    Reconcile a fill racing cancellation on the actual endpoints. Block
    with evidence if ownership or size is uncertain. Avoid rewriting all
    signal documents in one unbounded operation. Each participant transition
    must remain recoverable with the shared writer.

## Cutover and rollback

`RollParticipant` and `RollState` are public. Custom executors that
construct these records or inspect `requires_trade` and the per-participant
movements will need to adopt the group fields. This is a proposed interface
change beyond the three API removals. Check in-scope examples and custom
executor tests. Keep the public classes and update their documented fields.

Use one current format for unfinished rolls. Upgrade only with earlier
rolls settled and their writes drained. Keep the released `COMPLETE`
record compatible by omitting temporary movement fields after release.
Reject an old unfinished participant-based movement record, including
`BLOCKED`, before trading. Never guess its allocation. Preserve schedule
markers and unrelated Book state. Require the new movement fields on
unfinished records. Clear them in `RollState._released`. Keep the existing
Book schema marker and collections. No archive scan or live migration.

Document that rollback to the old code requires settled new rolls, no
outstanding shared BAG records requiring the new ownership logic, drained
writes and verified broker positions. If interrupted, recover with the
version that owns the unfinished work. Do not discard an active roll or
its order evidence to make either version start.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_future_roller.py tests/test_roll_end_to_end.py tests/test_book.py tests/test_book_collections.py tests/test_broker_parity.py tests/test_contract_execution_end_to_end.py`.

- Replace subset-selection tests and the five-unit expectation in
  `test_signed_roll_movements_with_unrelated_holder`. Cover every table
  row, participant permutations, distinct destinations, opted-out
  holdings on the old expiry and existing destination holdings. Assert
  exact order counts, side, quantity and reference price requests.
- Update tests that construct `RollParticipant` with removed fields.
  Replace the single nonzero observation-only fixture with a real
  offsetting group. Check movement, price reuse and stage 07 idempotence.
- Test partial, leg-only, aggregate-first, late-leg and duplicated evidence.
  Restore an active group before completion and between two participants.
  Exercise the rejection of old unfinished records and preservation of
  released occurrences. Require unchanged contract execution behavior.

Update root `AGENTS.md`, `haymaker/components/AGENTS.md`,
`docs/source/execution.rst`, `docs/source/terminology.rst` where needed
and the public roll docstrings. Replace per-participant physical accounting
instructions with the group rule. Explain the common price, operator
checks, cutover and recovery limits. Stage 21 adds independent end-to-end
fault tests.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
