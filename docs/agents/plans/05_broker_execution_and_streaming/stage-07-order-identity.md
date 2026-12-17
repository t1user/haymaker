# Stage 7. Keep clientId as evidence only

## Scope and dependencies

Apply one order identity rule to all order roles and all sources, including manual
orders. This decision supersedes client checks in the current repository guidance.
Keep the configured API client ID for opening connections. The connection
configuration and IB's internal cache keys remain under their existing owners.

## Implementation

- In `haymaker/book/orders.py`, remove client ID comparisons from
  `OrderInfo._validate_identity`, `_unchanged_trade` and decoding. A changed or
  omitted client ID cannot reject an order, prevent retirement or cause repeated
  writes. Keep the originally recorded top-level client ID as diagnostic evidence
  across restore. Retain the actual values supplied on each Trade and Execution
  without rewriting them to match.
- Keep the first nonzero `orderId`, accept the first nonzero `permId` and allow a
  known unique permanent ID to resolve an omitted local ID. Reject a changed nonzero
  order ID, conflicting permanent IDs, conflicting nonempty references and ambiguous
  resident ownership. Preserve the existing unique indexes and unknown zero-ID rules.
- In `haymaker/misc.py`, keep permanent ID precedence for matching fills. When a
  permanent ID is absent, use matching nonzero order IDs alone. Preserve the account,
  contract, economics, execution deduplication and placeholder checks. Keep MANUAL
  admission, ownership and close-size rules unchanged.
- In `haymaker/controller/sync_routines.py` and
  `haymaker/controller/sync_coordinator.py`, remove the client-specific sparse cache
  list, `_omitted_client`, client substitution, `verify_cached_history` and the extra
  history request they require. Route known cached and explicitly requested completed
  orders through ordinary identity and account checks. Retain sparse quantity handling
  and shared history requests for genuine missing orders and execution gaps. Use the
  same matching for early fees, with no new commission queue.
- In `scripts/migrate_components_state.py`, remove client equality checks between the
  source document, Trade and fills. Preserve original values by source and the
  remaining conversion checks. Leave diagnostic audit output intact. Use fakes only.
- Update root `AGENTS.md`, the broker identity and recovery sections of
  `docs/source/execution.rst` and related docstrings. Explain the remaining
  limitation. An order ID collision across clients cannot be distinguished by client
  ID when permanent IDs are unavailable.

## Validation

Run `tests/test_broker_parity.py`, `tests/test_book.py`, `tests/test_controller.py`,
`tests/test_components_migration.py` and `tests/test_flex_audit.py`.

Replace client-only rejection expectations with mixed-client success cases for
registration, rebinding, commissions, manual orders, history, conversion, restore and
eviction. Replay `Wrapper.completedOrder`, historical `execDetails` and
`commissionReport` before sync for a resident order recorded under client 7, a cached
order with both local IDs zero and a configured client 0. Verify one fill, one fee, no
trading disablement and no request solely to prove the client. Test local ID fallback
before IB assigns a permanent ID, then its first assignment and a subsequent conflict.
Keep failures for independent ID, account, reference and execution conflicts.
