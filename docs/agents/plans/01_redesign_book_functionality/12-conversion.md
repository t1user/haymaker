# Stage 12. Convert settled dev data in bounded batches

[Plan and shared checks](01-broker-order-identity.md) · Requires [11 · Resolve known execution gaps with Flex](11-flex-recovery.md).

One PR, one commit. Suggested subject `Stream legacy conversion and verify the new Book schema [llm]`.

## Outcome

Convert a settled `dev` database directly to the new schema in bounded batches. Preserve the archive for audit without materializing it in a Book, a Python list or an in-memory set of every execution. This is a standalone offline workflow. No production migration is part of implementation.

## Preserve the existing safeguards

- Keep `scripts/migrate_components_state.py` dry-run by default, with explicit source and distinct fresh target, actual `--strategy-collection` and `--apply --source-stopped` for writes. Require a reconciled, flushed, stopped source. Only supported protective orders may still work. Never start or query a broker from conversion.
- Reject component sources, a missing snapshot, mixed accounts, ambiguous owners, invalid or conflicting identities, newer or unaccounted fills, contradictory active/status evidence, unsupported live work and changed-source retries. A legacy locally pruned order with a nonterminal Trade needs review. Never infer a final status from `active: false`.
- Preserve honest timestamps, complete diagnostics and execution evidence, attribution, original reference if present, provenance, parameters and existing blotter records. Do not fabricate UUIDs for old orders. Leave Arctic libraries and the source untouched.

## Implementation

1. Replace `_read_source` list materialization, `_source_fingerprint`, uniqueness sets, report aggregation and `_verify_written_target` with deterministic cursor passes and bounded batches. Use stable natural keys and incremental digests. For exact validation that exceeds a batch, use sorted streams or a temporary disk-backed index with the standard library. Clean up after failure. Dry-run has no database writes. Avoid an unbounded per-position report in memory.
2. Read the latest authoritative legacy strategy snapshot once per verification pass. Convert held quantities, position IDs, direction blocks, stop inputs, model ownership and settled targets into signal execution state. Publish the verified account and mode. Never replay archive totals over a corrected snapshot. The existing `dev` converter is for signal execution. Do not infer contract allocations from net fills.
3. Stream order validation and classification through stage 09's predicate. Retain active protection and every genuinely incomplete record. Report outstanding fee-only orders separately. Treat missing or inconsistent quantity evidence as a conversion issue. Preserve per-order `legacy_accounted_exec_ids` where present as source evidence. When an old Trade lost a fill already included in the snapshot, prevent a second movement. Require reviewed resolution if the accounted quantity cannot be proved. Do not populate owner-wide execution-key sets.
4. Validate one compatible active stop per held signal and the optional take-profit, including size, side, concrete Contract, position and OCA. Set the current protection state so restoring with no completed OPEN cannot install duplicates. No fabricated entry price. Replace `_position_fill_checkpoint` and the expected contract projection documents in migration validation.
5. Before any target writes, restore a real isolated Book with current state and only unfinished orders. Compare quantities, protections and mode against the selected snapshot. Validate archived evidence separately in streaming passes. Check the source fingerprint again before apply and detect drift through completion.
6. Build stage 09's indexes, keeping migration provenance sparse for runtime orders. Mark the target incomplete until verified. Batch idempotent writes and verify every converted record by streaming readback, including archived orders and optional blotter records. Compare counts, hashes, signed holdings, per-currency fees, PnL coverage and missing evidence separately. Refuse foreign target data and a target already used by the runtime. Only an identical interrupted conversion may resume. Verify the final ready marker and restore through the actual filtered path.
7. Update the conversion section of `docs/source/execution.rst` and `AGENTS.md`. Describe the settled-source checklist, blocked cases, resume conditions and the difference between archive validation and live readiness.

## Acceptance

Run `.venv/bin/python -m pytest tests/test_components_migration.py tests/test_book_recovery_boundaries.py tests/test_bracket_recovery.py` using fake databases only.

Extend the fakes with a cursor that refuses unbounded materialization, duplicate identities across batches, interrupted writes, deliberate readback corruption, a changed source, an already-used target, an unaccounted stop, missing fee, legacy missing fill keys, corrected snapshot and an overnight protective fill after stopping. Assert dry-run writes nothing, exact retry is safe and fresh runtime restoration decodes only unfinished orders.

Next step · [13 · Audit historical accounting offline](13-flex-audit.md)
