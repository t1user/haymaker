# Execution accounting

## Objectives

Book should calculate executed quantity, unfilled quantity and weighted price
from the order instruction and accounted executions. Use `Trade.isDone()`
for order completion. Preserve broker records for audit and recover missed
executions and fees after disconnects. Reconcile Book with IB positions.

## Limits

Keep stock `ib_insync` and assume normal connected delivery. Preserve
attribution, deduplication, confirmed cancellation, durable writes and
existing Flex safeguards. Limit work to production code and its documentation.
Exclude changes to physical BAG movements, OCA reductions and reset policy.

## Acceptance checks

- Trace a split entry. Each execution moves Book once before status.
  After completion, one correctly sized protection batch uses the weighted
  price even if commissions are outstanding.
- Compare broker records with saved diagnostics across a sparse rebind.
  Confirm original fields, stable local identity and no manufactured Trade
  or status. A cached fee reaches reporting once without moving exposure.
- After reconnect, check attributable history against Book and fresh IB
  positions. Recover missed fills once. Preserve unresolved orders for
  review. A confirmed mismatch after settlement fails under the default policy.
