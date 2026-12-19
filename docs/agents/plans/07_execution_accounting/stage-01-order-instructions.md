# Stage 1. Retain the submitted quantity independently of Trade

This stage has no dependency. Plan 07 covers production code and its
documentation. Update existing tests that exercise removed APIs or changed
behavior with the operator's approval. Keep `ib_insync` unchanged.
Keep one signed quantity because IB can update the Order in place or
return a sparse Trade. The instruction records what Haymaker sent.
Use `Trade.isDone()` to determine whether the order has finished working.

## Submission and ownership

- In `Controller._submit_registered_trade`, validate the Contract, order,
  attribution, model inputs, account and Book ownership directly. Extract the
  checks shared with registration, including the shared BAG checks. Remove
  the preflight `OrderInfo(trade=ibi.Trade(...))`. Keep validation and the
  writer check before any send, including emergency submissions.
- Use the existing `OrderInfo.signed_total_quantity` name for one local
  signed value. Derive it from action and positive size before sending.
  Carry it through registration of the real returned Trade, along with the
  locally generated reference. Register the order, enqueue its write and
  bind callbacks before yielding. Do not copy the Order.
- Use the same rule at admission for a verified manual close and at conversion
  for an attributable legacy order. Reject a missing or ambiguous basis.
  Preserve the distinct handling of unknown orders under review.
- Generalize the existing roll size check. A sparse rebind, local Modify log
  or status change cannot revise the instruction. Check the existing
  `Trader.modify` path. Use the requested size for a deliberate local
  amendment and reserve disputed quantities for reconciliation. Never
  account a resize as a fill. Keep evidence of an OCA sibling's current
  working size separate from its submitted size. Never infer a sibling resize
  from another order's fill. An unresolved size conflict prevents new exposure.
  `Controller.modify()` validates amendments to resident orders and records
  the requested quantity after `Trader.modify()` returns. An untracked
  Modify callback cannot change the submitted instruction.
  Keep disputed protective orders available to the configured bracket policy.
  Block new exposure while the dispute remains open.

## Persistence

Store the signed value on the existing order document. Keep the existing
identity fields and one set of normalized fills. No additional collection,
IB object snapshot or second position ledger. Update the order codec and
`scripts/migrate_components_state.py` together. Do not run a conversion.

For existing schema 2 documents without this field, use the saved order only
where side and size can be established consistently with accounted fills and
ownership. Flag ambiguous records for offline review. Never infer size from
status, current position or a newer target. Write one format going forward.
Preserve filtered restore, revisions, indexes and legacy provenance. Document
the storage change and rollback limits in `docs/source/storage.rst`. In
particular, after stage 4 old readers can reject legitimate sparse diagnostic
records. Do not promise that switching binaries alone restores the old behavior.

## Verification

Trace a buy and a sell through submission, a sparse rebind and a BSON round
trip. The instruction survives a zero initial permId and subsequent changes
to the broker object. Only a deliberate amendment revises it. Invalid
metadata prevents submission. Older records with ambiguous size or side
remain identifiable for review.
