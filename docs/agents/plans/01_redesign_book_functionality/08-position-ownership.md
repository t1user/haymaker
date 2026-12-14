# Stage 08. Store positions with their execution owner

[Plan and shared checks](01-broker-order-identity.md) · Requires [07 · Make protection and roll recovery independent of order history](07-protection-and-rolls.md).

One PR, one commit. Suggested subject `Move filled quantities to execution state and remove ContractPosition [llm]`.

## Outcome

Book has one source for each filled quantity. Keep the two existing execution state types and give both a collection of the same small `Position` value. This avoids forcing contract execution to carry signal-specific bracket rules. Remove the persisted `ContractPosition` and the fill-based rebuild in the same commit.

## State model

| Owner | Persisted fields and identity |
| --- | --- |
| `SignalExecutionState` | `signal_execution:{signal_key}`, model, positions, position ID, accepted target and metadata, protection, direction block and correction or reset boundary |
| `ContractExecutionState` | `contract_execution:{contract_spec_key}`, snapshotted declaration, positions and concrete targets with their model, timestamp and applicable reset boundary |
| `Position` | Qualified `ibi.Contract` and one signed `filled_quantity`. Require a nonzero `conId`, finite quantity and unique membership within an owner. |
| Book metadata | One well-known `state` record for schema, `execution_mode` and verified account identity. No aggregate balances. |

Serialize positions as a list in deterministic `conId` order. A mapping by `conId` inside an owner is sufficient in memory. Drop empty holdings but keep required flat targets, direction blocks, reset facts and protection transitions. Preserve the current one-held-contract rule for a bracketed signal. Contract execution can own several expiries. Keep custom Portfolio state independent.

## Implementation order within the commit

1. Update `haymaker/book/positions.py`, `targets.py`, their codecs and public exports. Retain the useful signal query view over the same state. Keep target routing and supersession per concrete Contract. Capture `ContractRegistry.contract_spec_key` and the declaration at target acceptance and order registration. Record the owner on each affected order. A BAG uses its registered endpoints. Validate restored membership after selector initialization. Never guess by symbol, expiry, ACTIVE or NEXT. Reject overlap and missing ownership. Preserve the emergency residual liquidation path without assigning a guessed strategy.
2. In `Book.apply_fill` and replay, change only the identified owner. Use stage 07's movement difference for BAGs. Store the order and absolute updated state together. Use stage 03 to recover interruptions. Retain only corrections, cutoffs or flat targets still needed to protect current work. Discard obsolete expiry entries after there is no holding, target work, unresolved order or roll depending on them. Remove `_recover_position_fills`, `_repair_contract_positions`, contribution caches, lifetime signal fill checkpoints, `received_fill_keys` and rebuilds on reset. Retain checks against evidence predating a reset, correction or change of position identity.
3. Implement `filled_quantity(contract)` and `by_contract()` by summing signed holdings over current owners. For each unfinished signal roll exclude only its participating positions from the ordinary sum. Substitute their starting physical quantities plus confirmed endpoint movements once. Include unrelated holders on either endpoint. At completion switch atomically to the final logical owners. A contract roll already changes the holdings, so it needs no overlay.
4. Provide a per-owner quantity and concrete breakdown. Preserve `for_signal`, `by_signal` and `Portfolio.positions_for_contract_spec`. Update `components/execution/models.py`, `router.py`, `future_roll.py`, Controller, Reset, protection recovery and external call sites. Working size is separate from filled size. Keep the single execution mode per Controller.
5. After strategy import and model registration publish the mode through Book at live startup, before trading. `LiveRuntime` constructs Book before composition, so its constructor cannot decide the mode. Flat accounts with registered models still publish it. Missing metadata means unknown. Reject a saved account or mode conflict before strategy execution. Preserve verified account identity even after all orders retire. Do not write unchanged metadata on every reconnect.
6. Adapt `scripts/migrate_components_state.py` and fake fixtures to emit the new owner layout and stop generating contract projections or lifetime checkpoints. Validate using the same read model. Refresh the root and component guides, terminology, execution and storage references. Defer streaming the converter to stage 12.

## External reader

The earlier handoff requested a saved `ContractPosition` for Mongo readers. That duplicates the state whose interrupted writes we are eliminating. Document a current-state-only reader in `docs/source/storage.rst`. Select the declared mode, unwind its positions and group signed quantities by `conId`. Apply the same unfinished signal roll substitution. Treat a pending write or unstable read as provisional and retry. A reader requiring a consistent point in time must use a consistent snapshot or a settled export. Distinguish queued Book state from IB's live net.

## Acceptance

Run `.venv/bin/python -m pytest tests/test_book.py tests/test_book_collections.py tests/test_portfolio.py tests/test_contract_registry.py tests/test_execution_models.py tests/test_contract_execution_end_to_end.py tests/test_signal_execution_end_to_end.py tests/test_roll_end_to_end.py tests/test_components_migration.py`.

- Contract execution holds December +2 and March +1 under one declaration. The total is +3. A roll with matching targets transfers December to zero and March to +3 exactly once. A newer explicit March target wins. A manual close of December leaves March untouched.
- Signal execution holds +3 and -2. Net exposure is +1. Verify signed quantities during each actual intermediate trade and net transfer of +1 at completion. Include a net-zero case, interrupted roll and unrelated holder.
- Compare the reader recipe and Book results on the same fixtures, including an empty account and absent mode. Repeat after correction, reset, restart and delayed pre-reset evidence. Assert no `contract_position` document, historical fill scan or query-time mutation.

Next step · [09 · Retire completed orders and bound startup reads](09-order-termination.md)
