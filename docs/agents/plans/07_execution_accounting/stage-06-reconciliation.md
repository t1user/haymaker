# Stage 6. Reconcile positions and recover missing evidence

Depends on stages 1 through 5. Handle genuine disconnects, cold starts and
incomplete broker history. Preserve normal connected delivery and the
existing order lifecycle. Keep the recovery policy for missing terminal
evidence separate from the calculation of quantity and price.

## Reconciliation

In `controller/sync_routines.py` and `controller/sync_coordinator.py`, use
the same attribution, validation and deduplication as live accounting.
Collect missed executions and fees from resident evidence, session Trades,
cached fills and available history. A completed Trade can identify an
order by permanent ID alone. Its status can lack quantities and prices.
A fee in the cache can be the only report for a known execution.

Keep the existing serialized comparison and per-cycle request limits.
Consult completed orders for missing terminal evidence and refresh executions
for known gaps. Rebuild the comparison after a recovered fill or concurrent
Book mutation. Compare Book's aggregate signed holdings with fresh IB
positions by account and concrete Contract. Keep callbacks active.
Keep the execution history response for the current sync cycle and merge it
with the session cache by the same execution keys.

| Evidence | Decision |
| --- | --- |
| Working Trade | Keep its existing lifecycle and reservation. Defer position decisions for attributed work as today. |
| Confirmed completion with attributable executions | Apply missing executions once. Resume eligible work after reconciliation using the accounted basis. |
| Missing executions or an unexplained remainder | Keep ownership and the gap through bounded recovery. Require review if unresolved. |
| Order absent after a disconnect, no terminal evidence | Preserve the last status and discrepancy. A full quantity and matching net alone cannot prove completion or cancellation. Keep the existing unresolved-order policy. |
| Confirmed position mismatch after settlement | Apply the configured policy before protection recovery or roll advancement. The default is failure. |

Keep the existing independently verified Flex resolution for known gaps,
including its reference, account, fee and fresh-position checks. Do not
generalize that exception to API fills or invent a resolution for missing
history. Retain the safeguards for unknown orders, manual closes, opposing
holdings and ambiguous ownership. Never infer a strategy from the net.

## Quantity evidence and retirement

- In `book/orders.py` and `OrderSync`, separate recovery evidence from
  execution totals. Keep `required_quantity` as a durable indication of
  executions to investigate, including previously verified expectations.
  A completed order's reported quantity or a Filled outcome against a known
  instruction can reveal missing details. Neither provides an execution
  or price. A default zero cannot erase stronger evidence.
- Consolidate the repeated maxima in construction, rebinding, saving and
  `OrderSync._expected`. Retain the strongest verified evidence before
  replacing a Trade. Avoid per-callback equality checks between status and
  accounted totals. Preserve genuine shortfalls across restart, including
  offsetting orders whose net matches IB. Keep conversion strict about
  unproved executions.
  `OrderInfo.retain_required_quantity()` applies the verified observations from
  the current and outgoing Trade and the available history.
- Preserve the existing lifecycle gate for reporting, commission timeout
  and retirement. Recheck after sync imports a fee. Keep the session
  comparison, manual and roll dependencies and latest-write confirmation.
  Do not reopen archived orders or clear unrelated review reasons.

## Verification and documentation

Compare saved and recovered executions, holdings, protection and reports
after reconnect and cold start. A sparse completed Trade with sufficient
identified fills recovers once. An unresolved absence stays visible even
with a matching net. A confirmed mismatch after settlement fails under
the default policy. Repeated syncs produce no duplicate orders, reports
or accounting effects.

Update the terminology and execution guides and relevant agent guidance
to distinguish broker lifecycle, accounted executions, recovery evidence
and reconciled positions. Document what the library actually supplies.
Leave physical BAG movement rules, OCA reductions and broader sync
optimization outside this plan.
