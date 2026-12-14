# Stage 06. Reconcile known orders across retries

[Plan and shared checks](01-broker-order-identity.md) · Requires [05 · Handle live exceptions and full manual closes](05-live-executions.md).

One PR, one commit. Suggested subject `Retain order discrepancies and refresh missing executions [llm]`.

## Outcome

Startup, reconnect, periodic sync and the pre-roll check run the same serialized comparison. The normal pass reads memory, requests one fresh broker position snapshot and performs no accounting write when evidence is unchanged. Retain the process-owned timer, default 900 seconds. A missed callback supplies no event to trigger recovery. Coalesce extra checks after connectivity recovery or a suspected gap. A safety fault takes effect immediately.

## One sync cycle

1. Keep `Controller._sync_lock`. Own request-attempt flags in `Controller._sync_attempts`, outside each newly constructed `SyncCoordinator`. Distinguish durable unresolved facts on the order from short-lived request budgets. Check for abort, disconnect and the trading-disabled latch after awaits and before returning success.
2. Use `verify_broker_position_source` and single-account verification on every pass. Retry cached versus fresh disagreement locally. A request failure or timeout goes through supervisor recovery. If callbacks change exposure during a request, discard the stale comparison and retry. Never hold callbacks. Track a current Book mutation number for this check.
3. In `OrderSync` start with resident orders and broker open Trades. Narrow cached Trades and `ib.fills()` to those identities in one pass. Apply the same filter to commission recovery. Avoid rescanning every cached fill for each order. Validate IDs before replacing or editing a Trade, including `handle_inactive_trades` and `resolve_completed_trades`. Exercise both paths with stage 01's zero-ID and conflict fixtures.
4. In `recover_terminal_orders` preserve the largest required quantity supported by the saved Trade, earlier verified observations and the matching session or completed Trade. A `Filled` status requires its full total. A cancellation can still have partial executions. Persist increases in this expectation even if a later status shrinks it. Compare against normalized executions with BAG leg ratios. A status supplies no price or synthetic execution. Apply actual evidence through `Book.recover_terminal_executions`.
5. Check missing formerly active orders against completed-order evidence even if they have no cached fills. After saved and cached evidence, make at most one `asyncio.wait_for(ib.reqExecutionsAsync(), timeout=controller.broker_request_timeout)` call for **all** remaining execution gaps in this cycle. Include a vanished stop with unknown terminal status. Verify the account. Return `False` and rebuild `OrderSync` using `ib.fills()`. The installed wrapper caches historical responses without sending a live execution event.
6. Reserve a bounded follow-up pass after a refresh and a fresh position check after recovery, even when the ordinary retry budget was about to expire. Never reset request flags on retry. Do not loop indefinitely on an empty response. Stage 11 adds one optional Flex attempt after this broker pass. On exhaustion, unresolved quantity or missing terminal evidence prevents `OK`. A fee-only delay follows stage 04. When only commission evidence is missing, keep checking known reports in memory without requesting the account's execution history on each timer tick.
7. Compare aggregate signed exposure per account and `conId`. Defer a transient mismatch only for relevant working adjustment or roll orders. A standing stop or a plan alone is insufficient. Confirm manual exit cancellations. Keep default `fail` and permit existing opt-in corrections only outside unresolved evidence, partial reductions and ambiguous attribution. Run roll recovery, initial protection and missing-bracket handling only after safety checks pass. Avoid writing unchanged Trade rebinds, target snapshots and fee data.

## Preserve a missing stop

Replace pruning in `handle_error_trades` with an unresolved observation on the resident `OrderInfo`. Save observation time, owner, order and permanent IDs, contract, side, requested size, surviving exits, Book and broker totals and reason. Keep the original Trade status. Update only on a material change. Preserve this across coordinator retries and cold restore. Local absence is no proof of cancellation. Block a speculative replacement or quantity correction. If a reviewed correction already exists, require explicit reconciliation of its effect before importing later evidence.

[IB's execution-history limits](https://www.interactivebrokers.com/docs/tws-api/doc/order-management/execution-details) make an empty result inconclusive. The effective cutoff in the December incident remains unverified.

## Acceptance

Run `.venv/bin/python -m pytest tests/test_broker_parity.py tests/test_controller.py tests/test_position_mismatch_policy.py tests/test_bracket_recovery.py` through real `Controller.sync()` with a fake broker.

- Reproduce the handoff's fake-only case. Two **resident** cancelled orders have saved filled quantities of zero. Verified session Trades report one buy and one sale. Both sides net flat. Assert no invented fills, one request for both orders and no `OK` on empty or partial evidence. Add executions through the request, require one application each and a later fresh snapshot. Repeat with a lower subsequent status and a BAG.
- Reproduce December 7. Two MBTZ6 shorts of five, broker short five, stop 81114 survives and 81482 disappears. Preserve the fast signal's order and the discrepancy through every retry and fresh restore. No correction, termination or inferred fill. Recover the NQ zero-ID case separately.
- Exercise timeouts, final-attempt recovery, concurrent sync triggers, a live fill during each await, no-op periodic sync and the unmatched historical cache case. After stage 09 repeat with both orders already retired. In that case operational sync has no obligation to rediscover the missing offsetting activity.

Next step · [07 · Make protection and roll recovery independent of order history](07-protection-and-rolls.md)
