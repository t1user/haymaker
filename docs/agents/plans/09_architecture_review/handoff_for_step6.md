# Handoff for step 6

Start a fresh thread with the [step 6 brief](step-06-review-documentation-and-terminology.md).
The assignment is a **read-only review**. Report findings in chat. Leave code,
docs, configuration and Git history unchanged. Stay offline and follow the
[repository instructions](../AGENTS.md), including the scope exclusions.

Step 5 ended at `a6f318e` on `components-model-refactor` with a clean worktree.
Recheck the revision and worktree before reviewing.

Begin at the [public index](../docs/source/index.rst). Try all seven tasks
using only the published material. Record where a strategy author would get
stuck before consulting the notes below, developer guides, tests or code.

## Second pass

### Known gap in the user-managed expiry example

The [step 4 notes](notes_to_step_4_review.md) call out `TwoExpiries` under
“Managing expiries yourself” in [example.rst](../docs/source/example.rst).
The example shows an initial allocation. When the selector advances from
September and December to December and March, targets for the new pair leave
September's target and holding in place. Omitting September does not close it.

In the report, propose labelling the example as an initial allocation. Show
how the Portfolio retains the qualified September contract as `old` and
explicitly requests a close with
`yield PositionTarget(contract=old, target_quantity=0)`. If the close must
finish before a new opening, explain how to wait for completion and check Book.
Verify against `test_user_managed_contract_targets_recover_independently` in
[test_roll_end_to_end.py](../tests/test_roll_end_to_end.py).

### Terminology and recovery

- Follow [terminology.rst](../docs/source/terminology.rst) and the naming
  change in `952cea3`. Older briefs use “protection” or “exit” for a
  **bracket**. Only `STOP_LOSS` and `TAKE_PROFIT` are brackets. A `CLOSE`
  can share their OCA group without becoming a bracket.
- Preserve exact API and stored names when quoting them. `ProtectionState`
  stores position identity and inputs. `exit_options`, `exit_ids` and
  `CANCELLING_PROTECTION` remain persisted names. Flag proposed public
  renames as compatibility decisions.
- Check [recovery.rst](../docs/source/recovery.rst) against
  [test_bracket_recovery.py](../tests/test_bracket_recovery.py). Position
  correction must resize the brackets or cancel them when flat. A cancelled
  zero-target CLOSE is routine only when Book accounted for a bracket fill
  in the same OCA group and position that closed the holding. For REVERSE,
  the cancellation requires an error and a new decision before reopening.
- In the roll end-to-end tests, check `test_rejected_close_keeps_manual_owner`
  and `test_roll_after_rejected_take_profit_restoration`. A withdrawn target
  still permits a verified full manual close. A confirmed zero-fill rejection
  of an optional restored take-profit stays available for review without
  blocking a subsequent roll.
- Step 5 removed the schema 2 whole-order checkpoint reader. Schema 3 saves
  resolved bracket terms before cancellation. Converted `dev` brackets can
  still lack saved options. See [futures-rolling.md](../docs/futures-rolling.md)
  and [the conversion regression](../tests/test_components_migration.py).

## Verification

Step 5 passed 2,473 in-scope offline tests, mypy, Black and strict Sphinx.
The rendered example and link checks passed. No broker or production database
was accessed. No policy question remained open at handoff.

Rerun the documentation checks on the reviewed revision. The following
selection exercises both strategy modules, wrapper registration and actual
stitched roll dates.

```bash
.venv/bin/python -m pytest -p no:cacheprovider \
  tests/test_component_docstrings.py tests/test_documentation_types.py \
  tests/test_terminology.py tests/test_contract_selector.py::test_register_future_wrapper \
  tests/test_stitcher.py::test_stitcher_and_live_selector_use_same_roll_dates
```

For strict Sphinx, use an in-scope copy under a fresh temporary directory.
Keep the relative paths to `README.rst`, `docs/sphinx_helpers.py`,
`docs/examples/` and `haymaker/research/examples/`. Omit the excluded
event-driven page and its toctree entry in the copy only. Keep the separate
dataframe research guide. Use the repository root on `PYTHONPATH` and retain
`-n -W --keep-going -b html` with all external inventories enabled.

The docstring test checks source entries. Independently compare the exported
Atom subclasses, `Atom` and `Pipe` with the rendered reference and try the
extension examples. Follow the step 6 brief's report format.
