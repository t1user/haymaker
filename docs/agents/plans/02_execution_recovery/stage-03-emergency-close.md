# Stage 03. Keep a signal flat after an emergency close

## Scope and dependencies

Build on stage 02's outstanding-order check. Under
`controller.missing_brackets=remove`, a filled emergency SELL left quantity
zero, target +1 and `stop_installed=True`. A cold start passed reconciliation,
bought the position back and installed no exit. Preserve the existing
decision to fail the remediation pass and disable trading.

## Implementation

- Trace `MISSING_BRACKET_EMERGENCY_CLOSE` from
  `haymaker/controller/sync_brackets.py` through
  `Controller.close_position_for_signal` to `SignalExecutionState.with_fill`
  in `haymaker/book/positions.py`. Use one role value at these call sites.
- On the final flattening fill, set the affected signal's target to zero.
  Clear its pending entry, position ID, held and target protection inputs,
  entry facts and installation flag. Preserve the direction block and target
  ordering. Save the state in the same Book operation as the execution.
  Preserve normal CLOSE behavior, including a pending reversal.
- While this close is working, partially filled or unresolved, prevent
  duplicate liquidation, ordinary convergence and bracket installation for
  that holding. Apply genuine fills even after trading is disabled. A failed
  or incomplete close must leave the remaining exposure visible for review.
- Keep a compatible exit in the same OCA group. Wait for incompatible exits
  to cancel and compare fresh exposure before closing. A protective fill
  that wins the race keeps its own accounting and direction-block rules.
  Update the remove policy in `docs/source/execution.rst` and the scoped guide.

## Validation

Run `tests/test_bracket_recovery.py`, `tests/test_controller.py`,
`tests/test_book.py` and `tests/test_signal_execution_end_to_end.py`.

Extend `test_missing_stop_exit_cannot_reverse_exposure` through fee arrival,
asynchronous drain, a new Book, Controller sync and model startup. Exercise
both OCA winners. Require flat holdings, zero target, cleared protection and
no new order until a fresh target. Check split fills and restart while the
close is pending. Fix the existing inadequate-stop test so its `quantity`
parameter changes quantity instead of taking the wrong-contract branch.
