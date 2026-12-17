# Stage 5. Use the same price rules for roll submission and verification

## Scope and dependencies

Build on stage 2's roll submission tests. Cover copied exits, old-expiry restoration
after a proven zero-fill rejection and entry-relative bracket restoration. Preserve
the supported order types and roll sequencing.

## What the library supplies

In the installed `ib_insync` 0.9.86, `util.dataclassNonDefaults` compares each field
with the shared `Order` dataclass default. The convenience order constructors populate
fields, and `Order.__repr__` omits some display fields. Neither defines the applicable
price fields by order type. A local probe returned `lmtPrice=0.0` for both STP and
TRAIL because the default is `UNSET_DOUBLE`. `Wrapper.openOrder` can replace the local
limit and auxiliary prices on acknowledgement.

## Implementation

Keep `dataclassNonDefaults` for copying populated options. In
`haymaker/components/execution/future_roll.py`, use one small explicit rule for
applicable price fields in `_replacement_order`, `_expected_order`,
`_translate_exit_prices` and `_same_terms`. Keep `BracketExecutionModel._build_leg` on
that same translation path.

| Order or feature | Translate once by signed spread | Preserve without translation |
| --- | --- | --- |
| LMT | `lmtPrice` | |
| STP | `auxPrice` | |
| STP LMT | `auxPrice`, `lmtPrice` | |
| [TRAIL](https://www.interactivebrokers.com/docs/tws-api/order-types/trailing-stop) | Explicit `trailStopPrice` | Trailing distance in `auxPrice` or percentage |
| Adjustment | Applicable `triggerPrice`, `adjustedStopPrice`, and limit price `adjustedStopLimitPrice` for a stop-limit adjustment | Applicable trailing amount and unit |

- Preserve relevant offsets. Resolve the existing FIX PEGGED conversion to TRAIL
  before translating a replacement. Preserve captured source orders and the unrounded
  cumulative adjustment.
- Omit inapplicable price fields when constructing a copy and ignore them during
  verification. A genuine zero or negative level is a price. Never infer absence from
  falsiness. Compare applicable fields on both sides, including missing or
  unexpectedly added terms. Keep action, type, quantity, OCA, TIF and outside-hours
  checks.
- Round translated levels to the destination tick. Restore on the original expiry
  without applying the spread. Keep the existing fresh-trail policy for recovery from
  saved inputs.
- Update `docs/source/execution.rst` and `haymaker/components/AGENTS.md` with the
  field rules.

## Validation

Run `tests/test_future_roller.py`, `tests/test_roll_end_to_end.py` and
`tests/test_bracket_recovery.py`. Replace the test that assigns every price field to
every type with representative orders. Check both spread signs, zero prices,
adjustable orders, FIX PEGGED and restart. Replay `Wrapper.openOrder` returning zero
for an unused limit. A TRAIL with level 97.5 and distance 10 rolled by 2 must verify
at 99.5 and distance 10. A changed operative level or distance must still fail.
