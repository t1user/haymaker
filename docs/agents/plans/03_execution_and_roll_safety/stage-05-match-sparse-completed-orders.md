# Stage 05. Recover sparse completed orders for nonzero client IDs

## Dependency and failure

This change is independent of the signal model. The installed `ib_insync`
completed-order decoder supplies `permId` and `filledQuantity` but omits
`orderId` and `clientId`. A response for saved client 7 can arrive with both
fields zero. `OrderSync._observe` calls `match_trade` and the ordinary client
check rejects it. The fixture in `tests/test_broker_parity.py` keeps the
original client ID when it clears the order ID.

There are two sources of this response. On a normal connection to a
supported server, `IB.connectAsync` can request completed orders before
Controller starts. `Wrapper.completedOrder` can put the Trade in the session
cache under its permanent ID. Later, Controller can request completed history
explicitly. A second request can return a different Trade while the first
object stays in the cache.

## Implementation

1. Add a decoder-shaped fixture with a populated permanent ID, omitted
   local and client IDs, sparse status, and the completed-order quantity
   on `Order`. Use the installed wrapper to populate `ib.trades()` before
   the first `OrderSync`. Also test an initially empty session cache with
   an explicit response through `SyncCoordinator._request_completed` and
   `OrderSync.resolve_completed_trades`.
2. In `haymaker/controller/sync_coordinator.py` and
   `haymaker/controller/sync_routines.py`, normalize the known completed
   response where its origin is established. Resolve only a terminal record
   with the omitted pair and a unique resident nonzero `permId`. Check
   account scope, the configured client against the accepted resident
   identity, any supplied fields and any nonempty reference for conflicts.
   Source omitted identity from the accepted Book record. Preserve broker
   execution IDs and client IDs on fills.
3. Handle the startup cache before ordinary `_observe` can reject the
   omitted pair. If origin cannot be proved from the cached Trade, defer
   that sparse terminal candidate for verification against the cycle's
   explicit completed-order response. Keep its resident order unresolved
   until verified. A missing or conflicting response cannot establish
   identity. Do not skip other session evidence or weaken live checks.
   Client zero is also a valid API client ID.
4. Check a fresh comparison if Book changes during the request. Reuse
   `SyncRequests.completed` across retries. A proven response must remain
   usable if the wrapper cached that object, or cached a distinct earlier
   instance for the same order. Check conflicts before rebinding either.
   Keep the quantity and fills from every verified observation. Do not
   issue history requests per order or add a permanent identity cache.
5. Keep `OrderInfo._validate_identity` strict. Preserve the existing batch
   validation before rebinding, first nonzero ID rules, rejection of
   conflicting IDs and account checks. Never match by `orderRef`, infer
   ownership by Contract or create an order for an unknown permanent ID.
   Preserve the highest verified quantity, unset sentinel handling and
   shared execution refresh for unresolved fills.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_broker_parity.py tests/test_book.py tests/test_controller.py tests/test_flex_recovery.py`.

- Recover client 7 with both IDs omitted for Filled and partially filled
  Cancelled orders. Test ordinary client zero, a supplied matching client,
  an unset quantity, a partial cancellation with a missing execution and
  two offsetting gaps. Require exact quantities after refresh.
- Preload the wrapper at connection, request history a second time and
  assert the original cache object and new response can differ. Include a
  fill attached only to the first Trade. Change Book during the await,
  then repeat sync. Assert no duplicate accounting or extra history
  request in the same cycle.
- Reject supplied conflicts in local ID, permanent ID, client, account or
  reference before changing the resident indexes. Include identical zero
  fields on an unrelated live callback and an unverified cached Trade.
  Unknown or archived orders must stay out of Book.

Record the narrow completed-history rule in root `AGENTS.md` and the
reconnect guidance in `docs/source/execution.rst`. Reconnecting with the
original username and API client ID remains required.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
