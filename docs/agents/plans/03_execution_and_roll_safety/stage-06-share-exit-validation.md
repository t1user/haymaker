# Stage 06. Validate surviving exits and reuse their OCA identity

## Dependency and design

Live executions precede their fill status. Once
the holding is known, a regular CLOSE must share the surviving exits'
one-cancels-all group and type. `_active_signal_oca_options` currently checks
only nonempty group names and then uses the model's configured type.
Emergency closes and restoration already have stricter checks.

## Implementation

1. Start with `compatible_exits` in `haymaker/book/positions.py`. Reuse its
   checks for signal, position ID, model, Contract, opposite action, actual
   remaining quantity, signed working quantity, active status, execution
   evidence and a single nonempty group with type 1, 2 or 3. Reject duplicate
   roles wherever callers require a unique stop and take-profit. Return or
   extract the verified pair once. An empty set has no group.
2. In `haymaker/components/execution/brackets.py` replace the group-only
   lookup for regular closes. Pass the held position. Check unresolved exit
   records as well as active ones. For a compatible survivor, copy both
   `ocaGroup` and `ocaType`. If no exits remain and earlier outcomes are
   settled, a regular close can proceed ungrouped. With ambiguous exits,
   withhold the order and surface the conflict through existing recovery.
3. Reuse the same check in `_initial_oca_options`, `_restoration_exits` and
   `Controller.close_position_for_signal`. The first two live in the bracket
   model and the third in `haymaker/controller/controller.py`.
   Retain each caller's treatment of terminal history, failed optional
   restoration and fresh group allocation. Only bracket creation without
   survivors should allocate a group.
4. Share the supported stop types where repeated in
   `haymaker/controller/sync_brackets.py` and the waiting-entry check in
   `haymaker/components/execution/future_roll.py`. Leave separate questions
   explicit. Broker net coverage can sum several orders. An attributable
   signal stop must cover one holding. Initial recovery, emergency cancellation
   and roll transfer have different eligibility and timing rules. Avoid one
   helper with switches for all of them.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_bracket_execution.py tests/test_bracket_recovery.py tests/test_signal_execution_end_to_end.py tests/test_future_roller.py`.

- Exercise both exits, a lone stop, a lone take-profit, and confirmed absence.
  Give the survivor a valid type different from the model default. Verify
  all close paths use the broker pair. Fill either side and assert flatness
  without an extra execution.
- Check blank or conflicting groups, conflicting types, wrong signal owner,
  stale position ID, wrong side, wrong expiry, wrong size and duplicate
  roles. No independent competing close may be submitted. Retain the
  `remove` path's cancellation confirmation and fresh comparison.
- Check existing restore tests for compatible survivors and a partial fill
  with a matching remainder. Document the OCA contract in
  `haymaker/components/AGENTS.md` and `docs/source/execution.rst`.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
