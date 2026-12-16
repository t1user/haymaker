# Stage 19. Attribute shared signal roll orders and report each fill once

## Dependencies and recommendation

Stages 14 and 18 cover normalized execution evidence and the submission
boundary. Stage 20 will place one calendar spread for several signals.
Today `Book.order_owner` treats a BAG without a signal key as contract
execution. Assigning the whole order to one signal would also misstate
that signal's activity. Give the actual order an explicit group identity.

This commit defines and tests attribution, validation and reporting. Keep
the existing executor's physical selection until stage 20. Use detached
fixtures for shared orders. Do not enable multi-signal submission until
Book can account for the whole group's movement.

## Implementation

1. In `haymaker/book/rolls.py` separate the physical order identity from
   `RollState._order_params` used for individual replacement exits. Keep
   `roll_state_key`, `roll_generation`, both endpoints and the executor name
   on the BAG. Use an ordered, detached `params["roll_signals"]` list on a
   shared BAG. Include each nonzero participant's signal key, position ID,
   owning model and signed quantity. Derive this list from the frozen
   participants. It retains attribution when completion releases them.
   Never store synthesized per-signal executions or fees.
2. Keep a single nonzero participant's existing `signal_key` and
   `position_id`. For a shared order leave both fields and
   `contract_spec_key` empty. A shared BAG has no individual
   `roll_participant`. Preserve the participant index, signal, position
   and owner on each individual exit. Contract execution retains its
   registered declaration. Never select a mode solely from a missing key.
3. In `haymaker/book/core.py` factor the ownership checks used by
   `order_owner`, `save_order` and `validate_ownership`. Require a ROLL BAG,
   matching execution mode, qualified endpoints in the same registered
   series, valid leg directions and ratios, and unique attributed positions.
   Verify the signed order size against the participant sum. For a shared
   submission require an exact match to the reserved group, generation,
   executor and submission stage. Check the reconciled account, both
   endpoints and each signal's manual-close reservation. A missing signal
   key must never bypass those checks. Test the checks independently.
   In `haymaker/controller/controller.py` keep shared submission disabled
   until stage 20 connects them to the new accounting path.
4. In `haymaker/book/orders.py` verify the order codec preserves this
   evidence. Audit `Book._verify_new_executions` in `haymaker/book/core.py`
   for reset and correction cutoffs on every participating signal.
   Keep conflicting historical evidence out of current positions. A settled
   order awaiting fees can outlive a completed roll. Validate its saved
   identity independently of any later
   generation, without reopening the roll or moving exposure again.
5. In `haymaker/blotter.py` preserve one row for the actual order with
   its membership in `params`. Charge actual commissions once using the
   existing BAG and explicit-leg rules. In `scripts/audit_flex_executions.py`
   project the relevant order parameters and show group attribution
   separately from single-owner fields. Avoid treating a series key as a
   signal or duplicating the execution comparison for every participant.
   Keep the indexed audit query and the existing exclusion of ROLL orders
   from automatic Flex recovery.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_book.py tests/test_book_collections.py tests/test_broker_parity.py tests/test_controller.py tests/test_flex_audit.py tests/test_flex_recovery.py`.

- Round-trip a +3 and -2 list on a BUY of one. Verify one actual order,
  its original broker IDs, a single report with the actual fee total and
  both participant identities in the audit. No contract execution owner,
  invented fills or extra position records may appear.
- Reject a changed generation, wrong side or size, duplicate participant,
  changed position ID, mixed ownership, conflicting endpoint or correction
  boundary. Test the order validation path before any broker call.
- Verify a single-signal order, a contract execution BAG, a copied exit,
  an archived historical order and a late fee after release. Preserve
  exactly-once accounting, reporting and audit matching.

Document order ownership and reporting in root `AGENTS.md` and
`docs/source/execution.rst`. Keep stage 20's change to physical submissions
separate from this evidence contract.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
