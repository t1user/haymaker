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
