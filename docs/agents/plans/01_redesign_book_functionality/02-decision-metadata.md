# Stage 02. Preserve the accepted signal decision

[Plan and shared checks](01-broker-order-identity.md) · Requires [01 · Fix broker order identity and assign orderRef](01-broker-order-identity.md).

One PR, one commit. Suggested subject `Preserve signal decision metadata through execution [llm]`.

## Outcome

A reader of a stored OPEN or CLOSE can recover the upstream decision that caused it. Existing stop calculations still use the held position's validated protection inputs.

## Changes

1. Follow `Signal.metadata` through the allocator in `haymaker/components/portfolio.py` and `PositionTarget` into `BracketExecutionModel.accept` in `haymaker/components/execution/brackets.py`. Capture only accepted decisions. A rejected or superseded target must leave the accepted state intact.
2. Add `metadata` to `SignalTarget` in `haymaker/book/positions.py`. Store a detached nested copy in the shared `SignalExecutionState` document. Decode a missing metadata field as empty. Carry the field through Book target updates, corrections, recovery and the execution model's convergence path. Preserve the original decision timestamp when resuming.
3. Define the supported values by the existing persistence codec. Round-trip nested mappings, lists, scalars and supported dates faithfully. Validate string keys, reserved codec markers, unsupported values and size limits at acceptance. Reject unsupported input explicitly before broker submission. Avoid lossy stringification and mutation through a shared nested object. Copy only the metadata that belongs to this decision.
4. Populate `OrderInfo.params["metadata"]` in both `_submit_open` and `_submit_close`. Pass the accepted target explicitly to close submission where needed. Keep current protection parameters in their existing locations. Never merge upstream keys into those parameters. An exit can explain a new decision while carrying the old position's stop inputs.
5. A reversal first closes the old position. Persist its accepted target across the flat interval. Resume the replacement OPEN with that decision after restart, unless the model accepted a newer target. A stop fill or manual exit must retain its actual role and cause. Never manufacture strategy metadata for such an exit.
6. Update `haymaker/components/AGENTS.md` and `docs/source/execution.rst` with the distinction between decision context and restart inputs. Preserve legacy diagnostic parameters during conversion. Leave unavailable metadata empty.

## Acceptance

Run `.venv/bin/python -m pytest tests/test_portfolio.py tests/test_bracket_execution.py tests/test_bracket_recovery.py tests/test_book.py tests/test_signal_execution_end_to_end.py`.

- Send a nested upstream dictionary through the real allocator, acceptance, submission, save and fresh restore. Mutate the original after acceptance and check the stored content. Test empty, unsupported and colliding values.
- Open with metadata A, close with B, then reverse with C. Check each order's parameters, including a restart after CLOSE and before OPEN. Submit D during that interval and check supersession.
- Include metadata keys that resemble protection fields. Verify the resulting stop type, price, quantity and OCA behavior match a control run without those keys.

Next step · [03 · Confirm and recover ordered Book writes](03-confirmed-writes.md)
