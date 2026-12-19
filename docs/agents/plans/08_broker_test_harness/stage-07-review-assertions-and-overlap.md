# Stage 07. Review assertions and remove proven duplication

## Scope and dependencies

Apply the defect procedure below from stage 01 onward. Do the comparisons
after stages 02 through 06 so the replacement tests can expose the same
failure. Limit edits to tests and their helpers. A smaller test count is
not an acceptance criterion.

## When a better test fails on unchanged production code

1. Reproduce in isolation. Verify the input against the disconnected library,
   an existing observation or an explicit test assumption. Separate a fixture
   error from a Haymaker error. Apply the operator rule if evidence is missing.
2. Record the revision, pytest command, minimal fixture steps or runnable test
   snippet, expected result and observed orders, positions and stored evidence
   in the relevant stage. Label any unverified IB behavior. Preserve the
   reproduction even when the production fix needs a separate decision.
3. Keep existing useful coverage active. Defer only the incompatible change
   with its reproduction if it cannot pass under the current contract.
   Report the open failure and its effect on acceptance. Do not mask it with
   a skip, xfail, looser quantity check or a new assertion that requires the
   defect. Do not change production code or rewrite a trading rule here.

Probe a fully executed entry of three with no final status. Inspect the
holding and protective orders, then compare against broker quantities of
three and two in separate runs. Repeat recovery with the executions present
and no completed-order response rows. Record whether reconciliation detects
the mismatch and whether the position is protected. Include the repeated
target between BAG details from stage 06.

## Review specific checks

| Test | Preserve | Candidate for removal or replacement |
| --- | --- | --- |
| `test_all_commissions_and_terminal_status_required` | One accurate report, no incomplete fees, both delivery orders and duplicate callbacks | Treat waiting solely for status after full execution as a policy question. Keep the existing contract until resolved. |
| `test_resident_offsetting_gaps_share_one_refresh` | A shared execution request, fresh position comparison after accounting and no repeated work | An unconditional total of three position reads if their order and bound are checked directly |
| `test_terminal_fallback_recovers_offsetting_executions_even_when_net_matches` | Both archived executions, unchanged net, no writes on repeat | Four saver calls when the write protocol is already covered separately |
| `test_one_adjustment_check_for_multiple_owners` | Each owner notified once after accounting, including on repeated events | Exact private set contents and one specific loop turn |
| `test_roll_batch_waits_for_all_acknowledgements` | No premature release or duplicate submissions | Rechecking the length of a previous list slice. Inspect current submissions instead. |
| `test_recover_batch` | Real oversized orders and incompatible OCA, TIF or outside-hours terms | Labelling a patched status remainder alone as proof of excess size |
| `test_roll_sibling_cancel_disconnect`, `test_roll_cancel_disconnect_stops_loop` | Interruption during a local call, no further sends, safe restart | Describing synchronous suspension as observed IB timing |

The first three cases live in `test_broker_parity.py`, the fourth in
`test_controller.py` and the roll cases in `test_roll_end_to_end.py`.
Preserve the exact bounds that enforce recovery cost or durable write order.

## Simplify only after comparison

Compare these cases in `test_execution_models.py` with the signal and
contract end-to-end tests before removing a parameter or a whole test.

- `test_brackets_attach_only_after_complete_entry_fill` uses a stop alone
  and checks its position ID. The similar
  `test_entry_partial_fill_protection_and_commission_without_blotter`
  uses a stop and take-profit. Keep the former unless a surviving case
  checks the stop alone and its ownership.
- `test_regular_close_joins_active_signal_oca_group` has both exits active.
  `test_close_copies_surviving_oca` cancels one or both. A possible merger
  adds a both-active case and verifies no local cancellation, the original
  group and type, and eventual flatness. Keep the original until that passes.
- `test_serial_target_supersedes_while_order_active` increases a target.
  `test_contract_execution_expiries_are_independent_during_target_supersession`
  reduces one with another expiry working. Retain the increase unless the
  surviving test also catches premature submission and wrong buy quantity.

Keep pure model validation and roll policy tests cheap.
Move broker ordering claims out of the immediate `FakeTrader` and the
`FakeController` in `test_future_roller.py` when the real Controller covers
them. Delete a helper only after its last valid use disappears.

## Verification

Run the old and proposed checks on the same scenario. For a merged case,
temporarily perturb a test input, such as a duplicate submission or missing
fee, and demonstrate that the survivor detects the failure. Undo the
perturbation. Record the old and surviving pytest node IDs per parameter
or the evidence disproving the old premise. Retain the case when unsure.

## Open production issue with a missing final status

At `5790778`, the following two checks failed while the entry was visible.
Append this example to `tests/test_bracket_recovery.py` and run
`.venv/bin/python -m pytest -q -s --tb=short tests/test_bracket_recovery.py::test_entry_without_final_status`.

```python
@pytest.mark.parametrize("net", [3, 2])
async def test_entry_without_final_status(entry_path, state_saver, monkeypatch, net):
    from runtime_helpers import read_positions

    runtime, broker, _, _ = entry_path
    controller = runtime.controller
    runtime.book.publish_identity(mode=controller.execution_mode, account="test")
    (entry,) = broker.submitted
    await settle_events()
    broker.execute(entry)
    await settle_events()
    assert entry.orderStatus.status == "Submitted"
    assert runtime.book.positions.filled_quantity(entry.contract) == 3
    broker.quantities[entry.contract] = net
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    broker.completed_orders = []
    controller.sync_resync_delay = 0
    outcome = await controller.sync()
    await settle_events()
    print(outcome, controller._trading_disabled, read_positions(state_saver))
    stops = [t for t in broker.openTrades() if t.order.orderType == "STP"]
    if net == 2:
        assert outcome is SyncOutcome.FAILED and controller._trading_disabled
    else:
        assert controller._trading_disabled or any(t.order.totalQuantity == 3 for t in stops)
```

With a broker net of three, the only order was the Submitted market BUY.
No stop protected the holding before or after sync. With a net of two the
same thing happened. Both comparisons read positions once, returned OK and
did not disable trading. Book and saved signal state held three with one
execution and no discrepancy. The test deliberately withholds terminal
status and injects the smaller net. It does not show how long IB would
leave this status outstanding. The open question is when full execution
should stop deferring protection and mismatch handling. Controller defers
mismatches for active orders. The bracket model waits for outstanding
adjustments. Reporting still waits for terminal evidence and all fees.

In `test_missing_entry_status_after_disconnect` the order disappears while
the execution remains and the completed order response is empty. Running
reconnect and cold startup both failed reconciliation for either net.
The saved discrepancy identifies the absent terminal status and retains
both quantities. Neither submitted protection. All four cases remain active.
The repeated contract target and both signal directions are recorded in
stage 06. No connected investigation was performed.

## Assertion and overlap review

- Merged `tests/test_execution_models.py::test_regular_close_joins_active_signal_oca_group`
  into `tests/test_signal_execution_end_to_end.py::test_close_copies_surviving_oca[None]`.
  Both passed with the two exits active. Assigning `"wrong-group-probe"`
  to the close's OCA group just before the check made both fail. The
  perturbation was removed. Run the survivor to check both original exits,
  group and type, no local cancellation requests, closing quantity and flatness.
  The one-exit and no-exit cases remain independent.
- Retained `test_brackets_attach_only_after_complete_entry_fill` for ownership
  of the sole stop. Retained `test_serial_target_supersedes_while_order_active`
  for an increase of two while working. The other pipeline cases cover two
  exits and a reduction with another expiry working. The immediate model
  fixtures make no claims about IB timing.
- Both `test_all_commissions_and_terminal_status_required` parameters retain
  the reporting contract. All nine `test_resident_offsetting_gaps_share_one_refresh`
  cases check one refresh and at most three position reads, including a
  fresh read after the returned fills were saved. The terminal fallback
  case checks both archived executions and zero repeat writes. The separate
  recovery boundary tests still verify write ordering and termination.
- In `test_one_adjustment_check_for_multiple_owners` all three terminal
  statuses check one callback per owner with the accounted quantity after
  duplicate events. The roll batch test compares current submissions after
  recovery, while verification waits and after release. Both disconnect
  tests inject a local interruption. They verify restart without another BAG.
- In `tests/test_roll_end_to_end.py::test_recover_batch`, the original
  `[oversized-False]` and `[oversized-True]` premises now run as
  `[conflicting_status-False]` and `[conflicting_status-True]`. The oversized
  cases now increase the working quantity. Both types of evidence block
  release. Both `test_partial_exit_incompatible_sibling` cases still require
  review. A stale remainder alone does not establish a larger order.
