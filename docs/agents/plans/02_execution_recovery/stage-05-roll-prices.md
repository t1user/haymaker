# Stage 05. Translate absolute exit prices on a futures roll

## Scope and dependencies

This correction is independent of stage 04. It supplies the price rules
used in stages 08 and 09. The current signal roll shifts the take-profit
limit and leaves a fixed stop at the old expiry's price. An existing test
expects that behavior. Preserve the distance across the spread for each
supported leg. Ordinary roll replacement and restoration of a missing leg
are separate operations.

## Implementation

- In `SignalFutureRollExecutor._replacement_order` in
  `haymaker/components/execution/future_roll.py`, use the signed
  `RollState.reference_price` once for each applicable absolute price.
  Check the order types produced by `brackets.py` and the existing handling
  of broker-adjusted `FIX PEGGED` orders.
- Shift fixed stop `auxPrice` for STP and STP LMT, `lmtPrice`, an explicit
  `trailStopPrice`, `triggerPrice` and `adjustedStopPrice` where present.
  Distinguish an unset IB price from a valid zero. Leave trailing distances,
  `adjustedTrailingAmount`, percentages, offsets and multiples unchanged.
- Preserve the original order evidence. Keep the existing roll's side,
  quantity, fresh submission identities, OCA sequencing and protection
  confirmation. A normal roll must not restart a working trail just because
  the separate restore policy can restart a missing one.
- Document the price convention in `docs/source/execution.rst` and the
  components guide.

## Validation

Run `tests/test_future_roller.py` and `tests/test_roll_end_to_end.py`.
Replace the assertion that fixes the old STP price in place. A spread of
+1.25 must move a 2.50 fixed stop to 3.75, a 5.00 trigger to 6.25, a 4.00
adjusted stop to 5.25 and a 12.00 limit to 13.25. A 2.50 trail distance
stays 2.50. Include a negative spread and both exit directions. Restart
during replacement and verify the spread is applied only once.
