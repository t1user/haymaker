# Stage 02. Wait for execution accounting before converging

## Scope and dependencies

Use stage 01's quantity evidence. A target of +2 produced a second BUY 2
when Filled arrived one event loop iteration before execution details.
A deferred callback can still observe the old holding. The same ordering
matters when a signal closes before a reversal or an entry needs protection.

## Implementation

- Give `haymaker/book/orders.py` one focused query for outstanding adjustments.
  Use resident orders for the signal or concrete Contract. Include working
  orders, unconfirmed cancellation and terminal orders with missing executions.
  Respect verified execution resolution, discrepancies and review decisions.
  An outstanding fee or write alone must not delay convergence. Keep the
  meaning of `active` for callers asking about broker activity.
- Use the query in `SerialTargetExecutionModel` and `BracketExecutionModel`
  under `haymaker/components/execution/`. Cover acceptance, binding, deferred
  completion and recovery. Keep the adjustment's owner until it settles.
  Check Router selection and Controller target verification at the same
  boundary. Keep standing protective orders separate.
- A blocked callback must have a way to resume. After Controller accounts
  the missing execution, defer a recheck of the affected target. For gaps
  recovered without callbacks, resume after successful reconciliation.
  Reuse the existing model bindings and recovery hooks where possible.
  Do not depend on a second Filled event, a timer, a new signal or a restart.
- Reread the current target, holding, safety and roll state. Respect disabled
  trading and interrupted recovery. Install the initial stop on a complete
  OPEN before acting on a pending reversal. No broker calls inside Book.
  Document this sequencing in `haymaker/components/AGENTS.md`.

Controller keeps one callback per adjustment and owner until accounting
settles. Trade listeners can disappear during rebind or eviction. A successful
sync also checks those callbacks. Disconnect clears them so startup can bind
the current workload. Stage 06 uses the same completion check for rolls.

## Validation

Run `tests/test_execution_models.py`, `tests/test_contract_execution_end_to_end.py`,
`tests/test_signal_execution_end_to_end.py` and `tests/test_bracket_recovery.py`.

Extend `tests/signal_execution_harness.py` only enough to separate status
and execution delivery. Prove that Filled alone causes neither a second BUY
nor premature target feedback. Deliver the fill later and verify convergence
without a commission. Also cover execution first, an intervening target
change, a partial fill during cancellation and a CLOSE before a reversal.
Use a successful history recovery with no replayed callback to prove progress.
An unresolved gap or failed sync allows no new submission.
