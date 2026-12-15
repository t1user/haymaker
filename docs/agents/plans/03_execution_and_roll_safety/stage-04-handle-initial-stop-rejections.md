# Stage 04. Treat a rejected initial stop as an installation failure

## Dependency and failure

Live executions precede fill status. This stage handles rejection without
execution. `Book.save_order` records `stop_installed` at registration.
`PendingSubmit` passes the immediate activity check. In the reproduced
sequence IB then rejects the stop with code 201. Only the take-profit remains
for a holding of three and reconciliation can succeed under `ignore`.

## Implementation

1. In `haymaker/book/orders.py` distinguish an initial STOP_LOSS from a
   `restored_bracket` and a replacement carrying `roll_state_key`. Inspect
   existing role, order parameters, position identity and retained Trade log.
   Preserve the distinction across rebind. Keep origin separate from outcome.
   A copied order can carry earlier restoration parameters.
2. Recognize positive rejection evidence in the status path. The installed
   IB wrapper appends a Cancelled log entry with error code 201 and emits
   order status and cancellation before `errorEvent`. Protect the resident
   order from ordinary terminal retirement during that interval. Include the
   existing explicit 202 non-acceptance case. A routine 202 cancellation,
   OCA sibling cancellation and later removal of a working stop must keep
   their existing meaning. Do not equate every cancellation with rejection.
3. In `haymaker/controller/controller.py` handle the status and `onErrEvent`
   paths idempotently. Reuse the existing Book review mechanism to retain
   the verified order ID, signal, position, reason and broker evidence before
   eviction. Disable trading for a confirmed failed initial installation.
   Require review on restart even under `missing_brackets=ignore`. Keep
   accounting for fills and commissions. Count a broker rejection only once.
4. Keep `_install_entry_brackets` and `recover_protection` in
   `haymaker/components/execution/brackets.py` consistent for immediate
   failure, suppressed submission and delayed rejection. Do not send a
   further leg after a known failure, clear `stop_installed` to force a
   retry, or let a surviving limit stand in for the required stop.
   Keep the existing separate policy for a rejected restoration. Stage 10
   handles roll replacements.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_bracket_recovery.py tests/test_broker_parity.py tests/test_controller.py tests/test_book_recovery_boundaries.py`.

- Drive the installed wrapper's rejection sequence with a fake connection,
  or reproduce its event ordering exactly. Include status before error,
  a duplicate notification, synchronous writes and delayed confirmation.
  Check the order cannot retire between notifications.
- Exercise initial installation from a live Trade and from saved entry
  facts. Restart with only persisted evidence. Verify trading remains
  disabled, the reason survives, and no blind stop retry occurs.
- Keep controls for normal cancellation of an established stop, OCA fill,
  optional take-profit rejection, policy restoration and roll replacement.
  Check that a late fill still updates the position once.

Update `docs/source/execution.rst` and `haymaker/components/AGENTS.md` to
explain the difference between stop registration, rejected installation and
subsequent loss. Record Controller's review responsibility in root `AGENTS.md`.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
