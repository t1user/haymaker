# Stage 8. Model the interval between submission and acknowledgement

## Scope and dependencies

Build on stages 2, 5, 6 and 7. The installed `ib_insync.IB.placeOrder` creates a new
local Trade with an order ID and PendingSubmit status, emits `newOrderEvent` and
returns synchronously. A later socket callback can acknowledge, fill or reject the
order. The permanent ID may start at zero.

## Implementation

1. Change `PositionBroker.placeOrder` in `tests/signal_execution_harness.py` to return
   a pending Trade without issuing an acknowledgement inline. Assign the local ID
   immediately. Supply the permanent ID through subsequent broker evidence. Let
   ordinary tests receive an acknowledgement on a later loop turn. Keep explicit
   control for tests of pending orders and interrupted sessions. Never overwrite an
   already terminal outcome with a queued acknowledgement.
2. Keep the independent broker ledger. Compare selected event sequences with the
   installed wrapper offline. Include `openOrder` field normalization and
   `orderStatus`. Do not assume every fill needs an intermediate Submitted status.
   Wait for the relevant event in tests instead of adding timed sleeps.
3. Remove the immediate BAG outcome test, immediate initial stop rejection and inline
   rejection variants in `tests/test_roll_end_to_end.py` and
   `tests/test_bracket_recovery.py`. Convert the grouped stop rejection test to
   deliver the rejection after registration. Preserve asynchronous coverage of
   rejected, cancelled, filled, suppressed and timed-out orders.
4. Remove checks whose only possible input is a brand-new Trade that returned already
   filled or broker-rejected. Review `FutureRollExecutor._submit_roll`,
   `SignalFutureRollExecutor._send_brackets`,
   `BracketExecutionModel._install_entry_brackets` and `restore_brackets`. Preserve
   the distinction between local registration and broker acknowledgement. A rejected
   initial stop can have a submitted sibling by the time the rejection arrives. Test
   that actual sequence.
5. Keep local send exceptions, submission suppression, immediate registration, durable
   checkpoint guards, local cancellation events and checks on existing or recovered
   orders. Keep the wait for acknowledged protection before a roll proceeds. Update
   the broker test description in `docs/recovery-verification.md` and any affected
   public docstrings.

## Validation

Run `tests/test_broker_parity.py`, `tests/test_signal_execution_end_to_end.py`,
`tests/test_contract_execution_end_to_end.py`, `tests/test_bracket_recovery.py` and
`tests/test_roll_end_to_end.py`. Verify Book can find the order before the first
callback, learns its permanent ID and never submits a duplicate during a delayed
acknowledgement. Verify both delayed rejection and real local exceptions. The
simulated broker must retain the pending interval even for an order that fills on the
next turn.
