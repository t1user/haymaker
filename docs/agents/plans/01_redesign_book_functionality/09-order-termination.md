# Stage 09. Retire completed orders and bound startup reads

[Plan and shared checks](01-broker-order-identity.md) · Requires [08 · Store positions with their execution owner](08-position-ownership.md).

One PR, one commit. Suggested subject `Evict durably completed orders and restore only unfinished orders [llm]`.

## Outcome

Steady-state cost depends on current owners, unfinished orders, work awaiting storage and IB's current session data. No Mongo aggregation over past executions, long-term execution-ID cache, checkpoint scan or automatic fallback to loading all orders is required.

## Define the boundary

Add a persisted boolean `terminated` independent of broker `active` in `haymaker/book/orders.py`. New orders start false. Only the Book lifecycle code can commit true. Use the same evidence checks for normal callbacks, recovery and offline conversion.

| Observation | Result |
| --- | --- |
| Working, pending cancellation, absent from open Trades, uncertain rejection, unresolved identity or quantity | Remain resident. A local prune or an elapsed timeout is insufficient. |
| Verified cancellation or final rejection with no execution due | No commission is required. Check for contradictory observed fills or a larger known expectation before finalizing. |
| Partial fill then cancellation | Require terminal evidence, the full accounted partial size and fees for each applicable execution. |
| Filled | Require the full quantity, consistent normalized executions and actual commission evidence. Verify BAG quantities and chargeable legs using stage 04. |
| Current recovery action still relies on the order | Save the required protection, roll or manual-close outcome in state first. Never retain all orders for the lifetime of a position. |
| Reporting failed or is disabled | This has no effect on termination. |

## Finalization and eviction

1. Reevaluate after every changed status, fill, commission, rebind, discrepancy resolution, dependent state change and write completion. Use a single Book predicate and the stage 06 maximum quantity. For restored orders, first check the available session evidence during startup sync. Do not retire a restored zero-fill cancellation before that first comparison. For newly terminal orders check the known Trade and current verified evidence before release. Never query Mongo to prove a negative.
2. Submit the final marker only after acknowledgement of the latest required evidence and owner writes. Queue an identity- and revision-guarded order update through the same writer. Wait for its confirmation before removing anything. Coalesce duplicate completion checks. New evidence received during finalization supersedes the older revision. Preserve it as unfinished with its next ordered operation, then reevaluate. A stale completion callback must never evict a newer revision.
3. On success remove the resident order, all local and permanent ID indexes, fill keys, outstanding timers, pending fees, reporting flags, references in model and roll bindings and deferred work that could retain it. Inspect `_bound_trades` and event subscriptions. Keep current model rejection counters and broker-owned session data intact. No historical identities, including tombstone sets, survive in Book.
4. A failed write prevents eviction and disables trading. A crash before any new evidence is durable can lose that evidence, including during finalization. Recovery can use remaining resident orders and positions. An already committed termination leaves later historical discrepancies to the offline audit. A genuine new unexplained live execution still stops trading.
5. Keep the final order document and all normalized evidence for audit. Adapt test assertions that previously looked up completed orders in Book to inspect fake broker submissions or the fake writer's archived documents instead. Exercise public runtime queries only for current data. Drop `prune_order` as a means of declaring completion. Report outstanding counts by reason and oldest age, especially missing commissions. Never age an order out solely to bound memory.

## Storage and startup

- In `haymaker/runtime.py` and the Book Mongo backend keep the full unique `orderId` index. Use a single-field partial index on `terminated` with `partialFilterExpression={"terminated": False}` for the unsorted startup query. Preserve the unique state key. Enforce uniqueness for generated nonempty references with a partial index scoped to those references. Do not index many blank legacy references as one unique value. Build migration indexes offline, before deployment.
- After pending replay, load current state and issue **one filtered order query** for `{"terminated": false}` in `Book.__init__`. Require the current schema marker unless both collections are empty. Use a bounded order existence check when state is empty. Haymaker is the sole writer. Validate the boolean `terminated` field on outgoing documents and during offline conversion. Skip archive checks at startup. Decode only unfinished orders. Reconnect and periodic sync use the same resident Book with zero accounting reads from storage.
- Remove any remaining all-history startup loops in `_restore_documents`, `OrderStore._restore`, broker account validation, ownership checks, model recovery and tests. Keep permanent ID lookup efficient within the resident set. Check injected savers apply the predicate before decoding. Adapt the converter and validation saver to classify and restore exactly the same unfinished orders.
- Update `AGENTS.md`, `docs/source/storage.rst` and `docs/source/execution.rst`. State the cost of unresolved orders and that an order rejected by the write guard requires review.

## Acceptance

Run `.venv/bin/python -m pytest tests/test_book.py tests/test_book_collections.py tests/test_book_recovery_boundaries.py tests/test_controller.py tests/test_broker_parity.py tests/test_components_migration.py`.

Block each acknowledgement in turn. Receive a late fee or higher expectation between writes. Prove presence through the last required acknowledgement, then complete eviction and no restoration. Cover zero fills, partial cancellations, BAG legs, fee timeout, disabled blotter, failed marker, restart at both sides of the marker, rebind, old callback delivery and repeated sync. Use read spies that reject unfiltered order queries and any runtime accounting read. Repeat stage 06's resident and retired offset cases and stage 07's recovery matrix.

Next step · [10 · Fetch and validate Flex execution reports](10-flex-input.md)
