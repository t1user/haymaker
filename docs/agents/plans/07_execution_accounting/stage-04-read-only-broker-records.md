# Stage 4. Leave incoming broker records unchanged

Depends on stages 1 through 3. Continue using the public events and live
objects supplied by `ib_insync`. Keep the existing audit serialization and
the writer's detached database documents. Do not intercept wrapper callbacks,
make parallel copies of broker objects or maintain a second event history.

## Identity and rebinding

- Remove writes to incoming `totalQuantity`, `orderId`, `permId` and
  `orderRef` in `OrderInfo.observe_trade`, `_accept_identity` and
  `Controller._submit_registered_trade`. Continue setting reference and
  defaults on Haymaker's outgoing instruction before submission.
  Where a completed order omits the size, compare reported quantities
  against the known local size. Do not reject it for a missing field.
- Resolve a Trade against resident identity once. Use the actual order ID
  first. A unique accepted permanent ID may resolve an omitted order ID.
  Accept the first nonzero permanent ID from Order or OrderStatus. Preserve
  each source's client ID. Keep conflicting nonzero IDs, accounts and
  conflicting nonempty references as errors. Never match API callbacks by
  reference or invent an ID for an unknown order. The existing verified
  Flex join remains separate.
- Use the resolved Book key for callbacks, listeners, adjustment wakeups,
  order lookup and execution matching. Do not pass a guessed ID to a broker
  operation. An incoming sparse record alone cannot be used to cancel a
  different order. Check fallback execution keys for stability across rebind.
- Restore accepted identity from the top-level order fields. Change
  `OrderInfo.decode` so legitimately omitted nested fields round-trip while
  conflicting supplied fields still fail. Preserve the observed Trade log
  across rebinding. Remove the write through `dataclassUpdate` in
  `Book.update_commission`. Book owns the normalized fee. A fee received
  with historical data must not replace the live handle used to cancel a
  working order or detach its listeners.

## Boundaries

Status and modification callbacks can update diagnostics and report a
problem. Remove implicit execution recovery from ordinary status rebinding.
Keep genuinely missed fills available to explicit reconciliation. Collect
the outgoing Trade's candidate fills before replacement during recovery.
If a live rebind would discard an unseen fill, retain that source for
reconciliation before replacing it. Never retire through a known gap.
Keep references to those outgoing fills until explicit reconciliation imports
them. Keep the outgoing Trade in the existing diagnostic field until the
normalized write can replace it. The resident key identifies fallback
executions across permanent ID assignment and rebinding.
Replace `_captured_status` copies and full object comparisons used for
accounting with explicit changes to Book facts and existing writer revisions.
Preserve the latest required write check. Repeated unchanged syncs must not
continually enqueue writes or invalidate their own position comparisons.

## Verification

Compare incoming fields before and after Haymaker handling. Allow changes
made by the library itself. A permanent ID supplied only on OrderStatus
must survive a BSON round trip in Book while the original Order stays
sparse. The same applies to an omitted order ID on a completed order.
Conflicting identities still fail. Verify an unchanged second sync causes
no new write and a newer callback supersedes a pending termination write.
Update the identity and audit guidance in `AGENTS.md` and the execution guide.
