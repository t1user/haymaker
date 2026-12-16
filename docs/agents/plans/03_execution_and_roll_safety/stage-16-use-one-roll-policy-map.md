# Stage 16. Remove the redundant FutureRoller policy setter

## Dependency and failure

This cleanup is independent of the other fixes. `BracketExecutionModel`
collects declarations in `RuntimeContext.future_roll_policies`. Runtime
passes those to `Controller.set_future_roll_policies`, which currently
copies the mapping again into `FutureRoller`. The executor reads the
Controller copy. Calling `roller.set_policies({"alpha": False})` alone
can leave alpha eligible even though the roller displays the opt-out.
Assume strategies never call this setter. Remove it in this commit.

## Implementation

1. Keep the construction-time declarations and conflicting registration
   checks in `haymaker/components/execution/brackets.py`. Preserve the
   handoff in `haymaker/runtime.py` and the defensive copy at Controller's
   boundary. Use `Controller.future_roll_policies` for runtime decisions
   and inspection.
2. In `haymaker/controller/controller.py` and
   `haymaker/controller/future_roller.py` delete `FutureRoller.set_policies`,
   the roller's duplicate `future_roll_policies` attribute and Controller's
   forwarding call. Leave `Controller.set_future_roll_policies` as the only
   runtime setter. Read the Controller value in `__repr__` or omit it.
   Remove unused imports. Retain the distinct policy objects registered
   through `register_policy`. Do not add a forwarding method or alias.
3. Preserve `SignalFutureRollExecutor.holdings` in
   `haymaker/components/execution/future_roll.py` as the place that excludes
   opted-out signals before planning. Keep default participation, stable
   occurrence labels and `FutureRollPolicy` trigger and destination logic
   separate from the boolean opt-out. Continue recovering unfinished rolls.
4. In `tests/test_future_roller.py` delete redundant all-true setter calls.
   Supply actual opt-outs on the fake Controller and use the real Controller
   setter in integration tests. Keep the unrelated holder on the destination
   in the mixed-signal test. Add an opted-out holder on the expiring Contract
   so the test fails if the executor silently includes it. Verify broker
   reconciliation includes both holders while the roll excludes them.
   Leave the existing allocation algorithm in place until stage 20.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_execution_models.py tests/test_controller.py tests/test_future_roller.py tests/test_roll_end_to_end.py`.

- Set false through runtime composition and `Controller.set_future_roll_policies`.
  Inspect the eligible holdings, due participants and orders. An opted-out
  signal must stay on the old Contract even when a custom policy would
  choose a destination. Verify the removed setter has no in-scope callers.
- Check omitted keys, explicit true, conflicting declarations and a
  caller mutating the original dictionary after publication. Changing
  one signal must leave other signals and contract execution unaffected.
- Retain the mixed +3 and -2 case, zero-net offsets, unrelated holdings,
  restart recovery and duplicate occurrence tests. Compare exposure at
  both endpoints throughout the roll.

Clarify ownership in internal docstrings and `haymaker/components/AGENTS.md`.
Keep the documented `auto_roll_futures=False` strategy interface. Check
`docs/source/execution.rst` for obsolete setup instructions.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
