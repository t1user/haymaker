# Stage 10. Derive fill identities from normalized executions

## Decision and dependencies

All existing data comes from `dev`. No database was created by this branch.
Use one components format for a fresh Book and the standalone converter.
Finalize schema 2 before its first cutover, including stages 04 and 08.
Remove persisted `applied_fill_keys`. No components upgrade, compatibility
reader, dual writes or separate execution history are needed.

Book saves an order's normalized fills and the resulting absolute owner
state in one recoverable operation. Membership in those records identifies
the executions already accounted for. A parallel persisted list can disagree
with them. Today `OrderInfo.__post_init__` also adds every fill to that list.

## Implementation

- In `haymaker/book/orders.py`, use one authoritative set of normalized
  records keyed by the existing deduplication key. Preserve the ordered
  `OrderInfo.fills` interface and serialized fill evidence. Derive lookups
  from those records. Reject duplicate keys in stored records before building
  a lookup. Keep live idempotence and reject conflicting execution economics.
- Remove independent applied-key maintenance, encoding and decoding.
  Keep `legacy_accounted_exec_ids` as conversion provenance. Check it is a
  subset of verified normalized evidence. Never reapply executions already
  represented in the legacy snapshot or rebuild holdings from order history.
- In `haymaker/book/core.py`, merge resident and incoming evidence once,
  identify additions against the previous records, validate before mutation
  and install the merged result once. Remove repeated tuple copies followed
  by wholesale replacement in `_recover_records`. Avoid constructing a Trade
  merely to discard it. Preserve its validation of quantities, prices and
  overfills. Keep real Trade reconstruction for its consumers.
- Apply position changes only for new executions. Keep early and late fee
  merging, commission-only updates, manual ownership checks, Flex evidence,
  reset and correction cutoffs and BAG movements before and after the merge.
  Keep ordered writes, pending-slot recovery, revision checks and retirement.
- Update `scripts/migrate_components_state.py`, codec fixtures, storage and
  execution guides and the root Book guidance together. Replace assertions
  on private applied keys with checks of normalized records and holdings.
  Keep the converter's schema-zero publication guard and fresh-target checks.

The ordered tuple remains the source of truth. Build a temporary dictionary
by deduplication key for each merge. Replacing evidence for an existing key
preserves its order, so only appended records can move a holding. Merge
terminal evidence on an outgoing Trade with the incoming live execution
before rebinding. A conflict in either source rejects the whole batch.

## Validation

Run `tests/test_book.py`, `tests/test_book_collections.py`,
`tests/test_book_recovery_boundaries.py`, `tests/test_flex_recovery.py`,
`tests/test_components_migration.py` and `tests/test_bounded_recovery.py`.

Prove fresh and converted order documents omit the duplicate field. Replay
identical API and recovery evidence before and after a cold restart. Verify
one quantity change, late fee persistence, no duplicate reporting and
unchanged archival criteria. Reject conflicting records without partial
mutation. Interrupt a multi-document write and check replay restores the
same order and owner. Keep explicit BAG legs, offsetting fills, a converted
fee-only order and a new post-conversion fill in coverage. Use fakes only.
