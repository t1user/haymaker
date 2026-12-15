# Stage 02. Use the accepted direction while signal execution is pending

## Dependency and decision

This stage
implements the agreed rule in `.scratch/signal-direction-handoff.md`.
During a reversal the close offsets the holding, so
`Book.effective_quantity` can be zero while the desired position is short.
A following flat STATE must cancel that short before the model opens it.

## Implementation

1. Add one shared direction query, provisionally
   `Book.signal_direction(signal_key)` in `haymaker/book/core.py`, returning
   -1, 0 or 1. Read `book.targets.for_signal`, `book.orders.outstanding_adjustments`
   and `book.rolls.for_signal`. Share the signed quantity so intent validation can
   check size without comparing a direction with a quantity. Keep
   `Book.effective_quantity` unchanged for callers measuring working exposure.
2. Use the accepted target quantity, including zero, while work on this
   signal is pending. Include an older OPEN or CLOSE waiting for accounting,
   a newer decision queued behind it, the deferred open after a reversal
   close, and a target waiting on `book.rolls.for_signal`. Use the actual
   outstanding work to decide. A roll reserves every participant
   through group completion, including an offset signal without its own BAG.
   With no work or no accepted target, use effective quantity.
   A rejected or suppressed submission with no work
   left must allow a matching input to retry when trading is permitted.
3. Test the interval between a terminal close and `Controller._resume_adjustment`
   before choosing the smallest implementation. A closed order can leave
   Book before its callback runs. Use the existing deferred work registration
   to cover that interval if Book evidence no longer distinguishes it.
   Keep the callback associated with the signal until it runs, including
   a sync delay. Use `haymaker/controller/controller.py` for callback lifetime.
   Clear it on suspension and rebuild from reconciled work on
   restart. Keep broker calls out of Book. Do not persist a pending flag or
   infer work from an unsatisfied stored target alone.
4. In `haymaker/components/signal_processors.py` use that one direction in
   `_BaseBinarySignalProcessor._current_direction` and for selecting the
   entry or exit of `SignalPair`. Suppress duplicates before allocation.
   Preserve STATE and EVENT semantics, both opposing policies and opt-in
   direction blocks.
5. In `haymaker/components/execution/brackets.py` validate `accept` and
   `_expected_intent` against the same decision before replacing the target.
   A pending short changed back to long requires REVERSE even if the close
   currently offsets the long. Preserve timestamp, ownership and same-side
   size checks. Converge using actual filled holdings after work settles.
   Never overwrite a held position's protection with pending inputs.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_signal_processors.py tests/test_signal_execution_end_to_end.py tests/test_roll_end_to_end.py tests/test_bracket_execution.py`.
Keep the settled scalar and paired matrices. Feed the production processors,
allocator and model through the fake broker. Mirror these sequences for long
and short, with zero and one of two units filled on the working order.

| Sequence starting long or requesting long first | Expected behavior |
| --- | --- |
| Repeat long during entry and repeat flat during close | Suppress both duplicates before allocation |
| Request short reversal, then STATE flat before close completion | End flat without a short OPEN |
| Repeat short during reversal with ATR changing from 11 to 21 | Preserve ATR 11 and the first decision metadata |
| Request long, flat, long while the first entry works | Keep the long without an intervening sale |
| Paired EVENT closes long, requests short, then receives `(entry=0, exit=+1)` | Select exit and finish flat |
| Under CLOSE, send short twice then flat while closing long | Cancel the pending short and finish flat |
| Change pending short reversal back to long | Accept REVERSE and end long |

Also send the new decision after close accounting but before its callback.
During a roll, request short and then long again. Completion must leave the
long on the destination without a market close. Suppress an OPEN with the
market check, then permit it and repeat the same signal. Exactly one order
must reach the broker. Assert emitted requests, intent, allocation count,
accepted target and metadata, held inputs, submissions and final positions.

## Documentation

Replace the effective-quantity-only rule under signal execution processing
in `haymaker/components/AGENTS.md`. Include the pending rule, retry exception,
shared validation rule and reversal followed by flat. Link that section from
signal execution ownership in root `AGENTS.md`. Update `docs/source/execution.rst`
and the processor and Book docstrings with the same example.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.

## Broker ordering decision

The operator confirmed that live executions precede their fill status.
Remove the stage 01 live protective gap handling and synthetic status-first
tests in this commit. Keep the existing offline reconciliation rules.
Later stages must follow the root guide on live execution ordering.
