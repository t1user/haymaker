# Stage 07. Make protection and roll recovery independent of order history

[Plan and shared checks](01-broker-order-identity.md) · Requires [06 · Reconcile known orders across retries](06-reconciliation.md).

One PR, one commit. Suggested subject `Keep current protection and roll recovery inputs in state [llm]`.

## Outcome

An entry, cancelled exit or completed roll order can leave memory without removing the information needed to protect a holding or finish a roll. This stage changes where current recovery inputs live. Stage 09 turns on eviction.

This commit still runs against the existing quantity read model. Feed its unfinished roll calculation with the current roll movements and test parity before removing the old projection in stage 08.

## Initial signal protection

1. Inspect `BracketExecutionModel._position_orders`, `_initial_protection`, `_entry_for_brackets` and `_initial_oca_options` in `haymaker/components/execution/brackets.py`. Today they use even terminal orders. Evicting a cancelled stop would make a previously protected position look like a brand-new entry.
2. Keep `ProtectionState` in the same execution document. For the current `position_id` retain the validated entry side, concrete Contract, filled size, weighted entry price and the existing protection inputs needed to build initial legs. Record whether initial stop installation is still due or has already taken place. Update these facts in the corresponding fill or child registration operation. Never copy a lifetime list of orders or execution IDs.
3. Derive entry inputs only after normalizing the complete entry and checking the held quantity, direction and owner. Preserve existing builders, tick validation and the live Trade path. For restart, supply the same validated inputs to the leg calculation. If an installed custom builder requires extra Trade fields, identify those fields in its contract and preserve them or block unsupported recovery explicitly. Never invent broker fills.
4. Reuse an eligible surviving take-profit's OCA group. Reject ambiguous legs, an unknown broker order or a stale position ID. A previously installed stop that later vanished belongs to missing-bracket handling. A partial OPEN, active CLOSE, pending roll or unresolved order prevents initial installation. Preserve the existing order of recovery. Clear stale recovery facts on flat, reversal and reset.

## Futures roll

1. In `haymaker/book/rolls.py` and `components/execution/future_roll.py` under `haymaker/` keep current roll inputs by series and roll generation. Save the frozen participant identities, concrete endpoints, current step, transfer targets, spread reference, replacement progress and original protection terms needed to recreate the remaining legs. Capture old terms before cancellation. Record confirmed outcomes before old orders can disappear.
2. Replace historical searches in `_roll_info`, `_old_protection`, `_replacement_info` and `Book.update_roll` with current roll state and verified **resident** orders. Cover the interval between a submitted child or BAG and the next saved stage. Associate the submitted order with its generation and participant at registration. Reconcile a surviving child before considering a replacement. A missing unconfirmed cancellation remains unresolved.
3. For each resident roll order calculate its signed contribution on both concrete endpoints before and after new evidence. Apply only the difference to current roll progress in the same pending operation. Explicit leg records replace the aggregate BAG fallback. Validate direction, ratios and balanced endpoints before declaring movement complete. Duplicate and reordered reports must converge.
4. For signal execution retain actual signed movements on the unfinished roll. The physical calculation counts the participant group's starting exposure plus those movements while logical participants move at different times. Refresh pending quantities for intervening genuine closes without resetting movements already made. Contract execution applies movement directly to its two held quantities in stage 08. Keep existing trade selection, target supersession and stop-price translation.
5. On `COMPLETE` release temporary recovery inputs only with the durable final owner changes. Preserve required schedule markers. `BLOCKED` still participates in physical accounting and operator recovery. A reset must handle an unfinished roll explicitly. Update component guidance and the roll section of the execution guide.

## Acceptance

Run `.venv/bin/python -m pytest tests/test_bracket_recovery.py tests/test_bracket_execution.py tests/test_future_roller.py tests/test_roll_end_to_end.py`.

Construct a fresh Book with only current state and unfinished orders at each interruption. Cover a filled entry before protection, a surviving take-profit, a previously cancelled stop, BAG partials, aggregate then legs, a missing leg, old protection cancelled before replacement, replacement already submitted, and blocked and complete rolls. Check no duplicate broker submission, unchanged stop distances and OCA behavior, and identical concrete totals before and after each restart. After stage 09 run the same tests through real eviction.

Next step · [08 · Store positions with their execution owner](08-position-ownership.md)
