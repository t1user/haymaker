# Stage 05. Separate broker activity from session and recovery evidence

## Scope and dependencies

Use stages 02 through 04. Work in the shared test broker, its direct tests,
`tests/test_bracket_recovery.py`, `tests/test_contract_execution_end_to_end.py`,
`tests/test_roll_end_to_end.py` and the focused Book and Controller tests below.

## Implementation

- Replace `PositionBroker.restarted()` copying every Order, Trade log, status
  and fill with a new session over retained test facts. Carry forward order
  capacity, executions, positions and ID counters. Supply fresh working
  Trades only as needed. Do not copy listeners or replay transient callbacks.
  The list of submitted orders used to detect duplicate sends must remain
  separate from what the client can query.
- Give tests explicit control over cached Trades, cached executions,
  completed orders and the execution request response. Today these views
  all derive from `submitted`. Default to the simplest consistent view.
  Specify sparse or unavailable evidence at the point of use. Verify how
  the disconnected wrapper populates its cache for a historical request
  before relying on those side effects.
- A fill during disconnection changes the broker position without mutating
  the old client's Trade. Reconnect once with the running Book. Separately
  test cold startup with a fresh Book over the saved documents. Use
  `round_trip_bson()` where persistence representation matters. Do not use
  the blotter to supply missing accounting.
- Migrate `restart_entry`, `restart_group`, `test_offline_adjustment_history`
  and `test_partial_stop_after_sibling_cancel` first. Remove per-test patches
  to unrelated query methods as the equivalent cases pass. Keep targeted
  mocks for races during a read or a request failure.

## Identity and evidence

Use `test_nq_zero_id_recovery_keeps_execution_ids` and
`test_sparse_completed_client` in `test_broker_parity.py` as reference cases.
In `test_book.py` review `test_trade_rebinding_matches_perm_id` and
`test_restore_status_permanent_id`. In `test_controller.py` review
`test_offline_zero_order_id_fill_rebinds_by_perm_id`. Assert the correct
resident owner, execution IDs as received, quantity and single application
after restore. Avoid requiring Haymaker to write an ID into an incoming
broker object to prove attribution. Retain the codec check if a persisted
field is part of the storage contract. Never patch missing identifiers in
setup to make matching succeed.

## Verification

Run the direct tests, stage 01 selection, Book, Controller, bounded recovery
and migration tests. Demonstrate the following outcomes.

- A known partial fill plus a newly recovered fill produces the right
  quantity and weighted price. Repeating sync does not resubmit or recount.
- A missing order ID with a unique accepted permanent ID retains ownership.
  Blank references, absent permanent IDs, conflicting IDs and foreign fills
  retain their distinct tests. No guess is made for ambiguous evidence.
- Offsetting missed executions can leave the broker net unchanged. Recover
  each owner once, share one execution refresh for known gaps and preserve
  unresolved evidence if history falls short. Keep the early fee during
  history recovery distinct from normal live delivery.

## Implementation notes

The disconnected `test_wrapper_execution_request_updates_cache_without_live_events`
checks that historical executions update the Trade and execution cache once
without emitting live fills. The broker uses these wrapper calls for history.
It keeps scalar order terms, signed movements, original executions and fee
availability across sessions. A fresh client initially sees working Trades
and the selected execution cache. Completed orders and execution responses
are independent. No caller uses `notify_events` or patches history to copy
offline activity into a live Trade.

The original available and unavailable cases in `test_offline_adjustment_history`
still run. The added suspended case resumes the model after reconciliation.
All variants of `test_partial_stop_after_sibling_cancel` now execute the
remaining two contracts after restart. The stop wins against the closing
order and leaves both Book and broker flat. The reversal restart rebinds
only visible Trades.

`test_trade_rebinding_matches_perm_id`,
`test_offline_zero_order_id_fill_rebinds_by_perm_id` and both cases of
`test_nq_zero_id_recovery_keeps_execution_ids` now verify ownership by
resident or saved identifiers and original execution evidence. This replaces
checks for mutation of an incoming Order. `test_restore_status_permanent_id`
still checks the codec field. Both early fee paths remain. The live path
delivers execution before status and the historical path uses saved evidence.
