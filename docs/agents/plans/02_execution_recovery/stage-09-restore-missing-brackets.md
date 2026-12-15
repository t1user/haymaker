# Stage 09. Restore missing brackets on established positions

## Scope and decisions

Add opt-in `controller.missing_brackets=restore` to stage 07's dispatch.
Use stage 02's adjustment checks and stage 08's held protection inputs.
Keep `ignore` as the default. Preserve `warn`, `remove` and automatic first
installation after an offline entry under every policy.

Restoration restarts a missing leg with its original settings. Disregard
price movements since entry. This can give up protection gained by a trail.
Never change the target, liquidate as a fallback, clear `stop_installed` to
force initial installation, request historical prices, track price extrema
or add another setting.

## Implementation

- Extend `MissingBracketsPolicy` and Controller validation. After initial
  protection recovery, ask the registered `BracketExecutionModel` to check
  established positions under `restore`. Keep order construction in the
  model. It knows whether a take-profit is configured. A stop-only list of
  findings would miss a lost take-profit. Never add an unconfigured leg.
  Reuse Controller's per-signal registration for model lookup. Fail with
  the signal identity if required protection has no unambiguous owner.
- Match the reconciled holding by signal, model, position ID, concrete
  Contract, opposite exit side and current remaining quantity. Verify order
  attribution and status before deciding a leg is missing. Absence from the
  open-order list cannot confirm cancellation. Respect unresolved fills,
  cancellations, pending OPEN or CLOSE, emergency and manual intervention,
  active rolls, reset and disabled trading. Reconcile again after a race.
- Reuse the leg builders, validated Contract tick, order options, original
  weighted entry basis and held inputs in `brackets.py`. Use the current
  absolute holding size. Never take the pending target's ATR, a market quote
  or a previous expiry's unadjusted price. Preserve the existing restrictions
  on custom legs that require the original Trade. Recover saved inputs from
  current Book state. Never read the archive or blotter for missing terms.
- Restore fixed stops and configured take-profits at their original prices
  on the held Contract. Start a fresh TRAIL with its original distance and
  no carried stop level. Start an adjustable stop in its initial type with
  the original trigger, adjusted type, price, trailing amount and unit where
  applicable, even if IB had triggered the previous adjustment.
- Leave valid survivors alone. Reuse a compatible survivor's OCA group and
  type. If both legs are missing, create one group and submit the stop first.
  Use Controller for fresh order IDs and references under the same position
  ID. Recheck the position and stop before sending a take-profit. If an exit
  fills, compare fresh exposure before considering another order. A flat
  signal receives no exits.
- If the required stop cannot be built, submitted or verified safely, fail
  reconciliation with the signal, position and reason. Report a failed
  optional take-profit and keep the stop intact. Prevent automatic retry
  loops on rejection, including across sync retries and periodic syncs.
  Check delayed rejection after initial submission.
  Use the existing failure and review paths. Repeated sync and cold restart
  must recognize registered replacements without replaying callbacks.
- Update `haymaker/config/live_base_config.yaml`, the model docstrings,
  `docs/source/execution.rst`, `docs/codebase-map.md` and
  `haymaker/components/AGENTS.md`. Describe the risk of restarting a trail,
  legacy evidence limits and what an operator must check after failure.

The model rounds with the original Contract tick when available and uses
the held tick when the expired Contract is unavailable. Restoring across
expiries assumes compatible ticks. IB can deliver cancellation evidence
before the rejection callback. Book marks rejected replacements for review
on the status update so retirement cannot erase the evidence. A failed
optional submission without a registered order is suppressed for that
position in the running model.

## Validation

Run `tests/test_bracket_recovery.py`, `tests/test_controller.py`,
`tests/test_config.py` and `tests/test_roll_end_to_end.py`. Use the actual Book
writer with synthetic events. Restore a missing stop, a missing configured
take-profit with a surviving stop, and both legs. Check OCA identity, size,
side, ownership, fresh identifiers and no duplicate on a second pass.

Compare order fields against original submissions for `FixedStop`,
`TrailingStop`, `AdjustableTrailingFixedStop`, `AdjustableFixedTrailingStop`
and `AdjustableTrailingStop`. A long entered at 100 with distance 10 that
rose to 130 and fell to 125 gets a new TRAIL with `auxPrice=10` and no
stop pinned to 120. Include a triggered adjustment and a model without a
take-profit.

Restart with the entry and cancelled exits evicted, a changed target and
a completed roll. Also restart between replacement submissions. Cover an
unconfirmed cancellation, an exit fill during restoration, missing required
terms and rejected replacements. Verify the three existing policies and
initial installation still behave as in stage 07.
