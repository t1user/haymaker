# Stage 01. Respect partial fills on completed orders

## Scope and decisions

Start here. Read the whole plan, `AGENTS.md` and
`haymaker/components/AGENTS.md` before implementation. Implement only the
requested stages in numeric order, one logical commit per file.
Follow the root validation and commit rules at every stage. Run the named
pytest files first with `.venv/bin/python -m pytest`. Use synthetic broker
events and fake stores throughout. Do not connect to IB, run a real conversion,
change production settings or commit without authorization.

The operating requirement is `clientId=0`. Keep identity checks intact.
All existing data comes from `dev`. No components database needs an upgrade.

Two cancelled orders of three contracts each reported one fill apiece.
The BUY and SELL offset at the broker. Book recorded zero required quantity
and archived both. The installed `ib_insync` completed-order decoder populates
`Order.filledQuantity`. Its wrapper creates an `OrderStatus` with zero filled.

## Implementation

- In `haymaker/book/orders.py`, use one rule for the minimum quantity proved
  by a Trade. Include a valid `order.filledQuantity`, `orderStatus.filled` and
  the full submitted quantity on Filled status. Exclude the finite IB
  `UNSET_DOUBLE` sentinel. Reject contradictory or invalid evidence.
- In `haymaker/controller/sync_routines.py`, keep the highest verified
  requirement across the IB cache, completed-order responses, rebinding and
  restart. Keep the resident total when a Filled response omits it.
  Check the same rule in conversion and commission readiness.
- If the observed quantity exceeds normalized fills, record an execution
  gap. Only verified executions change holdings. Keep the shared execution
  refresh, optional Flex recovery, fee checks and durable retirement sequence.
- Replace copied Trades in the affected parity tests with completed-order
  responses through `ib_insync.wrapper.Wrapper.completedOrder`. Keep ordinary
  status callbacks as separate coverage. Document the evidence rule in
  `docs/source/execution.rst`.

## Validation

Run `tests/test_broker_parity.py`, `tests/test_book.py`,
`tests/test_book_recovery_boundaries.py` and `tests/test_components_migration.py`.

Reproduce both offsetting cancellations through the session cache and an
explicit history request. With no executions, both orders stay resident,
each requires one contract and sync cannot succeed. With both executions,
account each once, compare fresh positions and retire only after the actual
fees and writes arrive. Verify a later zero observation cannot reduce the
requirement. A genuine unfilled cancellation with an unset quantity can retire.
