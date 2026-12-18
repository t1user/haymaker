# Stage 06. Check BAG exposure between individual callbacks

## Scope and dependencies

After stages 02 through 05, review the tests below in signal execution and
contract execution. The simulated broker knows which economic transaction
it performed. Haymaker receives only the ordinary IB fields. Keep the
relationship between synthetic executions private to the test setup.

## The distinction to preserve

In `tests/test_roll_end_to_end.py`, `test_group_recover_missing_leg`
currently expects a destination position of -1 after the first leg in
both variants. The broker has +2 or -4 depending on direction. Without a
visible aggregate, the missing leg leaves a real gap. With a matching
aggregate already accounted for, the first detail describes part of a
movement the broker has already made. A missing fee or incomplete leg
report can still delay completion. Neither changes the broker position.

## Implementation

1. Keep both variants and both directions. Check quantities on each expiry
   before the roll, after the aggregate, after each leg, during recovery
   and after late commissions. Include an unrelated existing holding. Derive
   expectations from signed quantities and ratios independently of Book.
2. With complete aggregate evidence, test that a detail for the same
   execution cannot erase the other endpoint or trigger another order.
   With only one leg visible, check that uncertainty remains explicit and
   no unsafe correction or roll release occurs. Do not invent the absent leg.
   Verify agreement after the missing evidence arrives.
3. Extend `test_contract_roll_transfers_once_and_respects_new_explicit_target`
   with a focused example. Roll two into an empty destination, deliver the
   matching old leg and repeat the satisfied target of two before the other
   detail. Check for an extra BUY of two before settling. Keep the existing
   case where a genuinely newer target requires an adjustment.
4. In `test_book.py` add the intermediate observation to
   `test_roll_leg_evidence_replaces_bag_contribution`. Review the equivalent
   assertion in `test_book_collections.py` in
   `test_signal_roll_accounts_leg_evidence_like_contract_rolls`. In
   `test_future_roller.py` keep `test_roll_leg_progress_survives_restart`
   and `test_late_explicit_leg_pauses_second_transfer`. Preserve the distinction
   between a partial aggregate and a larger explicit leg. Preserve the
   participant cursor, duplicate rejection and restart checks.

## Verification

Run the four files above and the direct broker tests. Check a duplicate
detail, a late fee and restart between legs. Verify one spread, each
participant transferred once and one report with the right fees. Keep the
existing rejected, cancelled partial and interrupted-write cases.

Use stage 07 for disagreements with production. Retain the smallest failing
example for separate review. Do not teach the test broker to lose a
position, pass it internal Book data or alter roll accounting here.
