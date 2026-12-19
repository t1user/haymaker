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

## Open production issue and reproduction

At `aae371a` a complete aggregate moved both expiries. After one
matching detail, `roll_movements` in `haymaker/book/rolls.py` stopped
using the aggregate on **both** endpoints. A matching detail here means
that the test broker supplied the detail for its only economic execution.
The installed wrapper accepts the messages. Live delivery of this sequence
has not been verified.

### Contract execution

The following isolated test failed at `aae371a`. Append it to
`tests/test_roll_end_to_end.py` and run
`.venv/bin/python -m pytest -q --tb=short tests/test_roll_end_to_end.py::test_repeat_target_between_details`.

```python
async def test_repeat_target_between_details(rolling, state_saver):
    runtime, broker, controller, (old, active, _) = rolling
    model = SerialTargetExecutionModel(name="serial")
    runtime.book.publish_identity(mode=controller.execution_mode)
    model.onData(PositionTarget(contract=old, target_quantity=2))
    await broker.fill(broker.submitted[-1])
    controller.future_roller.roll()
    await settle_events()
    (combo,) = _spreads(broker)
    spread = await broker.fill(combo, price=1.5)
    _check_endpoints(rolling, state_saver, 0, 2)
    assert runtime.book.targets.for_contract(active).target_quantity == 2
    first, second = broker.leg_evidence(spread, 100)
    await broker.deliver_leg(combo, first)
    before = len(broker.submitted)
    model.onData(PositionTarget(contract=active, target_quantity=2))
    assert len(broker.submitted) == before == 2
    _check_endpoints(rolling, state_saver, 0, 2)
    await broker.deliver_leg(combo, second)
    _check_endpoints(rolling, state_saver, 0, 2)
```

The roll order contained the BAG and old leg. The broker still held zero
old and two active. Both Book and the saved contract execution positions
were empty. Repeating two sent a third order, BUY 2 on conId 2. Only the
opening BUY and one BAG were expected. The extra order was not filled.
The active `test_contract_roll_late_leg_details` also checks duplicate
delivery, agreement after the second detail and late fees. Repeating the
target **between** details remains a failing check, distinct from repeating
after both. The existing genuinely newer target case remains active.

### Signal execution and the two Book checks

Run `.venv/bin/python -m pytest -q --tb=short` with these nodes after
making the indicated observations in isolation.

- `tests/test_roll_end_to_end.py::test_group_recover_missing_leg`.
  Just after `await broker.deliver_leg(combo, first)`, add
  `if aggregate: _check_endpoints(rolling, state_saver, 4, 3 * direction - 1)`.
  In `[1-True]` and `[-1-True]`, Book and saved state showed 4 and -1.
  The broker held 4 and respectively 2 or -4. There were 13 submissions
  including one BAG. Both variants without an aggregate had a real gap.
- `tests/test_book.py::test_roll_leg_evidence_replaces_bag_contribution`.
  After the old detail, repeat the full position assertion that follows
  the BAG. Expected one on each expiry. Only the old one remained.
- `tests/test_book_collections.py::test_signal_roll_accounts_leg_evidence_like_contract_rolls`.
  Immediately after the old detail, check for `{old: 1, new: 1}` when
  `bag_first` is true. Only `{old: 1}` remained. The case without the
  aggregate still passes with only the old holding.

The existing checks of the explicit-leg rule remain active pending a
production decision. The new missing-history case checks failed reconciliation
without a correction or transfer. The partial aggregate followed by a larger
leg in `test_roll_leg_progress_survives_restart` is a different case.
`test_late_explicit_leg_pauses_second_transfer` retains its interrupted
cursor, duplicate and restart checks. No production rule changed. The
complete-aggregate requirement is unmet.
