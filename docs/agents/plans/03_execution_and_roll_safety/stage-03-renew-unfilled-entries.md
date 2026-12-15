# Stage 03. Give a fresh OPEN its own identity and protection inputs

## Dependencies and failure

Stages 01 and 02 establish when a target can advance and when it can be
superseded. On the reviewed branch `_submit_open` reuses a position ID if
the Contract matches. Request +2 with ATR 5, accept -2 with ATR 12, then
cancel the original OPEN without a fill. The new SELL carries metadata for
12 and protection for 5. At an entry of 100 the two-ATR stop becomes 110.
The correct stop is 124.

## Implementation

1. Trace `BracketExecutionModel._submit_open`, `_complete_entry`, `recover`
   and `_converge` in `haymaker/components/execution/brackets.py`. Distinguish
   rebinding a real outstanding order from starting a fresh attempt. A fresh
   OPEN requires a flat signal and settled earlier work. A cancellation
   request, missing cache entry or execution gap cannot release the old
   identity.
2. Keep the transition in Book. Prefer creating a fresh position from the
   current `SignalTarget` on every new submission after those checks.
   Replace a stale unfilled attempt in one signal state write. Source its
   Contract, signed size, acceptance time, decision metadata and protection
   inputs from the same target. Use that position ID and those inputs for
   the order. Reuse the existing position constructor where possible.
3. For a confirmed zero-fill cancellation leaving a flat target or a known
   suppression before submission, release the unused position ID, pending
   holding Contract and held protection inputs. Preserve the newest target
   independently so a later valid input can retry. Preserve direction blocks
   and applicable accounting cutoffs in `haymaker/book/positions.py` and
   `haymaker/book/core.py`. The correction path in `_closed_position` resets
   the target and advances a cutoff. Avoid using it for an abandoned attempt.
4. Reject stale callbacks by order and position identity. Keep partial fills
   and genuine holdings attached to their original inputs. Preserve initial
   protection before a pending reversal. Keep the ordinary retry policy.
   Do not loop on suppression, infer a failed submission from missing storage
   or resubmit solely because the original order write is absent.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_bracket_execution.py tests/test_signal_execution_end_to_end.py tests/test_bracket_recovery.py tests/test_book.py`.

- Reproduce the 100 and 124 example with the same Contract and with a new
  expiry. Assert distinct IDs, order parameters, serialized target, held
  inputs and actual submitted stop price. Deliver the old callback again.
- Cover cancellation to flat, a same-direction retry after suppression with
  new inputs, and a delayed execution before cancellation settles. Verify
  that an actual partial fill keeps its original identity.
- Restart once with an outstanding OPEN and once after confirmed cancellation
  with a newer pending target. Check for duplicate orders and stale inputs.
  A restart after a flat decision must require no expired pending Contract.

Update the entry and reversal rules in `haymaker/components/AGENTS.md` and
`docs/source/execution.rst`. Describe the lifetime of a position ID in Book's
`create_signal_position` docstring.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
