# Stage 6. Protect the reconciled quantity of a cancelled partial entry

## Scope and dependencies

Use stages 4 and 5 for waiting rolls and restored prices. This policy concerns a
signal OPEN with real fills and a confirmed cancelled remainder. A working partial
entry keeps its original ID, inputs and pending target. Preserve zero-fill
cancellation, full entry, manual close, emergency close and partial BAG policies.

## Implementation

1. **Recognize a settled partial entry.** In `haymaker/book/orders.py` and
   `haymaker/book/core.py`, require Cancelled or ApiCancelled, a positive normalized
   quantity below the submitted size, complete evidence for the highest verified fill
   quantity and no unresolved identity, review or execution gap. Absence,
   PendingCancel and broker net quantity cannot establish cancellation. Keep the
   submitted size, actual status and executions intact.
2. **Reconcile before acting.** In `Controller`, request immediate reconciliation on
   this terminal outcome. Keep the order resident and reserve the adjustment until the
   entry facts have been saved. Use the same condition during restore, even when
   commissions arrived first. Prevent convergence and waiting rolls from advancing
   through that interval. Avoid waiting on a scheduled sync that the adjustment itself
   defers.
3. **Record the actual entry.** In `SyncCoordinator.run`, after the fresh comparison
   succeeds and before waiting rolls resume, ask Book to finalize eligible entries.
   Require the exact signal, position ID, model, contract, side and held quantity to
   agree with the executions. Compare aggregate positions by concrete contract,
   including other signals. Reject ambiguous ownership or a mismatch. Derive the
   signed size and weighted price from normalized executions via
   `OrderInfo.execution_trade()`.
4. **Align only the original target.** Save the protection basis and any target change
   together in the signal state through Book. Use the original held inputs. Capture
   the OPEN decision's `target_created_at` in `OrderInfo.params` at submission.
   Compare it with the current target along with the owner, contract and signed
   request. Reduce the target to the held size only when the original decision still
   applies. Preserve superseding targets and their inputs. Repeated sync or a late fee
   must leave a finalized entry alone. Persist the approved boolean
   `OrderInfo.partial_entry_finalized` with that signal write in one operation.
   Missing flags default to false. The flag must survive a close that clears
   the protection basis while an unpaid commission keeps the OPEN resident.
5. **Install protection.** Adapt `ProtectionState._with_entry` and
   `BracketExecutionModel._complete_entry`, `_entry_for_brackets` and recovery to use
   that verified basis. Submit the stop first, then the configured optional profit for
   the held quantity. Reuse compatible OCA membership. Protect before resuming a newer
   close, reversal or waiting roll. Keep the ordinary full-entry path immediate and
   reuse existing stop-rejection handling.

Keep broker reads in Controller and accounting mutations in Book. Use existing signal
persistence and order retirement. A crash before finalization must leave the OPEN
recoverable. After it leaves Book, the saved basis must suffice for built-in legs.
Retain the existing restrictions on custom legs that require a resident Trade. Update
the bracket sections of `docs/source/execution.rst`, relevant docstrings and both the
root and component guides.

## Validation

Use `tests/test_book.py`, `tests/test_bracket_recovery.py`,
`tests/test_signal_execution_end_to_end.py` and `tests/test_roll_end_to_end.py`.

- Open two, fill one and cancel the remainder. Expect one held, target one, matching
  protection and no second entry. Repeat short. Fill two at 100 and one at 103 on a
  four-unit order, cancel the rest and verify size three at basis 101.
- Check an offline cancellation, restart before and after the signal write, eviction
  before model recovery, pending fees and duplicate callbacks. Assert exactly one
  initial stop.
- Exercise a newer flat or reversal decision and a waiting roll. Test still-working
  partials, zero fills, incomplete history and a broker mismatch. None may produce an
  invented entry, duplicate exit or silent same-side resize.
