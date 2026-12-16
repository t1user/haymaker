# Stage 13. Honor bracket options and remove the duplicate take-profit class

## Dependencies and failure

Stages 04, 06 and 10 identify the different installation outcomes, OCA
rules and roll boundaries. In `haymaker/components/execution/brackets.py`
both `_install_entry_brackets` and `_restore_leg` apply generated leg
fields after configured order options. A built-in leg can silently change
`outsideRth=False` and `tif="DAY"` back to `True` and `"GTC"`. The two
take-profit classes repeat their calculation with one difference in
defaults. Assume strategies do not import or instantiate
`FlexibleTakeProfitAsStopMultiple`. Once model options win, one class covers
both cases.

## Implementation

1. Test the actual submitted IB orders. Distinguish user-settable options
   from fields that define the leg or come from live position evidence.
   For configurable fields apply built-in fallback, then global defaults,
   then model constructor values. Use key presence so explicit `False`
   survives. Keep `_order_options` validation in
   `haymaker/components/execution/models.py`.
2. Keep the leg's order type, calculated prices, triggers, distances,
   side and quantity authoritative. Preserve OCA identity from stage 06
   and Controller's fresh reference. Avoid reversing the entire dictionary
   merge. The fallback STP in `stop_options` must never turn a trailing
   order into a fixed stop. Keep custom leg behavior explicit. Document
   which generated fields the model controls.
3. Factor one internal construction path returning the order and memo
   for a given leg. Use it for live installation, missed initial installation
   from Book and policy restoration. Keep sequencing, submission and failure
   handling in their callers. Use one check for whether a custom leg
   overrides `__call__` or `_extract_trade` and needs a resident entry.
   Preserve real Trade invocation where available. Never invent an entry
   Trade or take inputs from a pending reversal.
4. Retain the original weighted entry, valid Contract ticks, held size and
   held inputs. Reconstruct the original leg before translating absolute
   prices once for restoration. Preserve fresh trailing and adjustable order
   semantics. The roll executor continues copying actual working terms
   under stage 09. It must not rebuild them from model defaults.
   For the proposed shared spread in stage 20, a weighted price can fall
   between ticks. Use the same final translation rule for restored and
   copied exits. Keep the unrounded spread in Book. Round translated
   absolute order prices to the verified destination tick using the
   existing `round_tick` convention. Leave distances, percentages, unset
   fields and unaffected leg terms alone. A holding with no exits needs
   no exit price calculation.
5. Keep `TakeProfitAsStopMultiple`, its constructor, tick rounding, memo and
   existing `outsideRth=True` and GTC fallbacks. Remove
   `FlexibleTakeProfitAsStopMultiple` and its leaf `__all__` entry.
   `haymaker/components/execution/__init__.py` and `haymaker/components/__init__.py`
   aggregate the leaf exports. Keep that mechanism. Remove the obsolete
   autoclass directive and any in-scope imports. Do not retain an alias
   or add another switch to the leg constructor.
6. Callers wanting regular-hours-only execution can pass
   `take_profit_order={"outsideRth": False}` to `BracketExecutionModel`.
   A configured global value applies when the model omits the option.
   The removed class omitted the field entirely. With no override the
   surviving class keeps its own default. Make that distinction explicit
   in the example.

## Acceptance checks

Run `.venv/bin/python -m pytest tests/test_bracket_execution.py tests/test_execution_models.py tests/test_bracket_recovery.py tests/test_signal_execution_end_to_end.py tests/test_roll_end_to_end.py tests/test_component_docstrings.py`.

- Parameterize built-in defaults, global overrides and conflicting
  constructor overrides for stop and take-profit. Cover DAY, GTC and
  explicit false. Compare live, saved-entry and restored orders field by
  field except for fresh identifiers and deliberate restoration changes.
- Exercise fixed, trailing, adjustable and the surviving take-profit leg.
  Supply conflicting generated fields. Assert a safe side, size, order
  type, tick-rounded prices and group. Keep custom Trade-dependent tests
  with and without a resident OPEN.
- Repeat after a roll with a nonzero adjustment and a different pending
  target. Confirm a copied working trail and a restored fresh trail retain
  their distinct behavior. Test an off-tick weighted spread for both
  copied and restored prices. Verify Book retains the full adjustment.
  Check the surviving class in both public
  packages, the aggregated export sets and the Sphinx build. Search for
  stale references to the deleted class outside historical material.

Update the leg docstrings and the order option rules in
`haymaker/components/AGENTS.md` and `docs/source/execution.rst`. Include
one example showing a constructor override of the global default.

Apply the [shared checks](stage-01-wait-for-protective-executions.md#shared-checks) before committing.
