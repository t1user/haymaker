# Stage 10. Give Controller one path for resuming adjustments

## Scope and dependencies

Requires stages 4, 6, 8 and 9. Limit this change to adjustment continuations and the
signal roll executor's duplicate exit notifications. Preserve the separate BAG
lifecycle, order logging, commission handling and model ownership.

## Implementation

- In `haymaker/controller/controller.py`, let `bind_adjustment` register the order ID
  and distinct owner callbacks and reserve the signal. Remove the per-owner Trade
  filled and cancelled subscriptions. Keep the existing check when binding to a
  settled order during recovery.
- After synchronous accounting in `onOrderStatusEvent`, schedule the deferred
  adjustment check for Filled, Cancelled and ApiCancelled. Use the accepted order ID
  even if the order has just left Book. Keep the post-sync check for reconciliation
  without events. A single terminal transition should cause one deferred check,
  independent of the number of waiting owners.
- In `_resume_adjustment`, recheck current generation, reset, trading state, sync
  activity and settlement. A gap or pending partial-entry comparison keeps its owners
  registered. Consume ready owners once and release the signal reservation. Keep
  failure handling and the scheduled comparison wake-up. Preserve independent model
  and waiting-roll callbacks with their existing generation checks.
- In `SignalFutureRollExecutor._listen`, keep `statusEvent` for transitions and
  `fillEvent` for execution evidence. Drop redundant `filledEvent` and
  `cancelledEvent` notifications there. Keep deferred processing because
  `IB.cancelOrder` can emit local Trade status before Controller receives the global
  status. Preserve listener detachment and rebinding.
- Update `haymaker/components/AGENTS.md` and code ownership notes in
  `docs/codebase-map.md`. Adapt tests that emit only a Trade terminal event. Replace
  artificial missed-`filledEvent` crash points with saved snapshots taken after
  accounting and before the deferred continuation runs.

## Validation

Run `tests/test_controller.py`, `tests/test_execution_models.py`,
`tests/test_future_roller.py`, all three execution end-to-end suites and
`tests/test_bracket_recovery.py`.

Count actual owner calls and broker submissions. Cover duplicate terminal status,
ApiCancelled, synchronous eviction, rebind, a model and a roll waiting together, a
superseded target, recovery without callbacks and a stale generation after suspension.
Verify the sibling still receives a cancellation request on complete execution
evidence before Filled. Verify no progression on incomplete accounting and no
duplicated comparison or adjustment.
