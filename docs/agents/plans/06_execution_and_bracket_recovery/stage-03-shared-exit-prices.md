# Stage 3. Share exit price rules

## Scope and dependencies

This proposed refactor can follow the accounting fix independently of
timestamp verification. It preserves current broker behavior. Today
`BracketExecutionModel._build_leg` imports the private price translator
from `future_roll.py`. Restoration and roll orders rely on the same rules
for deciding which fields have meaning.

## Proposed change

1. Move `_EXIT_PRICES`, `_exit_fields`, `_filter_exit_prices` and
   `_translate_exit_prices` from `haymaker/components/execution/future_roll.py`
   to a private sibling module, `_exit_prices.py`. Keep one field map.
   Use it for filtering, translation and the price portion of
   `_same_terms`. Keep order identity and structural comparisons with
   the roll code. Import the helpers directly in both callers. Retain the
   `FutureRollExecutor` type reference in `brackets.py`.
2. Preserve applicability by order and adjustment type. A field that
   differs from the dataclass default can still be irrelevant after IB
   acknowledgement. Ignore unused values. Preserve applicable zero and
   negative prices and skip `UNSET_DOUBLE`. Translate absolute levels
   once and round to the destination tick. Keep distances, percentages,
   units and offsets unchanged.
3. Keep each caller's policy. Roll replacements use the signed roll spread
   and carry an explicit trailing stop level. A restored missing leg uses
   the held entry basis and cumulative adjustment. A fresh trail drops the
   broker-maintained level. Restoring original orders after a proven BAG
   rejection adds no spread. Leave initial bracket construction and
   `FIX PEGGED` conversion with their existing owners.

Add no public exports, compatibility wrappers or new dependencies. Update
the execution ownership entry in `docs/codebase-map.md` where needed.

## Validation

- Run `tests/test_future_roller.py`, especially
  `test_roll_translates_only_absolute_exit_prices` and
  `test_unused_limit_normalized_on_acknowledgement`. Check LMT, STP,
  STP LMT, TRAIL and adjusted orders. An irrelevant acknowledged field
  must compare equal. A changed applicable price must fail verification.
- Run `tests/test_bracket_recovery.py` and `tests/test_roll_end_to_end.py`.
  Exercise a rolled holding with different ticks and a restored missing
  leg. Check both signs, unchanged saved terms, one translation and the
  original unrounded adjustment. Reuse existing cases where they prove
  the behavior.
- Run `tests/test_component_docstrings.py` and check the package exports.
  Only the private module should define the shared field rules.
