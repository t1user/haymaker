# Step 03 of 06. Fix the execution bugs that remain after the futures refactor

## Overall goal

Make Haymaker's behaviour predictable for strategy authors across rejection,
restart, rolling and reset. Portfolio decisions determine desired exposure.
Contract selection and rolling preserve it. Book accounts for actual
executions on concrete contracts. A strategy must be able to take the next
legitimate action after recovery. Keep the implementation simple and document
each behaviour once using the names exposed in Python.

## Required work

Carry out only step 03. Use linked briefs as context. Deliver focused
fixes, offline regression tests and the affected user and developer guidance.
Follow the documentation conventions established in
[step 01](step-01-reorganize-documentation-and-agentic-guidance.md). The four
priorities below are the issue numbers from the original review. They are
independent of the six work steps. All necessary scenarios are included here.

Read [the agreed architecture](step-02-futures-selection-and-rolling-refactor.md)
first. Read the root and applicable scoped `AGENTS.md` files in full and
check the working tree. Preserve other work. The original review used
`c0002a4`. The relevant implementation was unchanged at `b7bae40`, when
this prompt was written. Recheck the actual implementation before editing.

| Priority | What the architecture changes | Work for this task |
|---|---|---|
| 1. Rejected contract adjustment | Position-based roll discovery and removal of target transfers eliminate both causes. | Verify the refactor's regression coverage. Fix only an observed residual failure. |
| 2. Rejected optional take-profit | The change in target identity leaves protective order classification intact. | Separate retained rejection evidence from exits that can interfere with a close or roll. |
| 3. Reset starts a roll | The refactor explicitly prohibits this. A global discovery switch alone cannot prevent recovery from submitting a waiting roll. | Verify the full startup path. Close any remaining gap. |
| 4. Bracket prices | Choosing a different expiry does not repair tick arithmetic or custom order construction. | Fix both defects below. |

Use the refactored code when available. If it has yet to land, priorities 2
and 4 can proceed independently. Coordinate priority 3 with the refactor and
report any checks that still need the new architecture. Do not implement the
architecture again or patch the old target transfer scheme. If an existing
test already proves the required behaviour, run it and give the result.
Keep changes small. Prefer one shared decision at the responsible owner over
exceptions scattered through callers.

## 1. Verify that rejected decisions cannot change what rolls

The old `ContractFutureRollExecutor.holdings()` enumerated targets and
`target_transfers()` treated a missing destination target as zero. After
withdrawal of a rejected decision, this could hide an old holding or submit
an unsolicited sell after an otherwise successful roll.

Check the automatic contract execution tests using the actual selector
timeline. Establish holdings while eligible, then advance the roll date.

- A rejected close of +2 leaves the holding discoverable after order
  retirement and a cold restart. With no newer decision the roll moves +2.
- Hold +2 on the old expiry and +4 on the destination through early entry.
  Reject an increase of the series target to +10. After rolling, Book and
  the broker must show zero old and +6 destination. Inspect all submissions.
  There must be no subsequent SELL 4 or retry of the rejected increase.
- Preserve newer decisions. A missing target means there is no decision to
  pursue. Zero is an explicit request to close. Never manufacture a target
  from the holding to make discovery work.

## 2. Let a protected position close or roll after optional restoration fails

Start with `test_rejected_restoration_does_not_repeat` in
`tests/test_bracket_recovery.py`. It currently proves that reconciliation
can succeed with a surviving stop after a take-profit restoration is rejected.
It stops before the next trading operation.

Trace `order_failure()` in `haymaker/controller/order_events.py`,
`OrderInfo.unsettled`, `_incomplete_reason()` and `unsettled_exits()` in
`haymaker/book/orders.py`. Compare `_restoration_exits()` and
`_active_signal_oca_options()` in `haymaker/components/execution/brackets.py`
with signal roll preparation in `future_roll.py`. A retained `review_reason`
currently makes the same rejected order harmless to restoration but blocking
to the subsequent close and roll.

Keep the rejection, its review reason and durable retry suppression for that
position. Give Book one consistent rule for when this record can be excluded
from operational exits. Limit that treatment to a confirmed terminal,
zero-fill rejection of an optional restored TAKE_PROFIT with no discrepancy,
unaccounted execution or other unresolved safety evidence. Use structured
order facts. Never parse the review message, clear the audit record, relax
all review holds or classify an uncertain cancellation as a rejection.
Keep rejection of a required stop unsafe. Preserve late evidence handling.

Verify the next operation in two separate continuations of the same setup.
Open +3, cancel the take-profit, enable `missing_brackets=restore` and reject
the replacement with the offline broker's error 201. Reconcile again. Include
a cold restart from confirmed writes and verify that the stop survives and
the rejected replacement is not repeatedly submitted.

1. Request CLOSE. Expect exactly one SELL 3 on the held contract in the
   surviving stop's OCA group and type. Complete the close and check flatness.
   The previous failure was `Incompatible or unconfirmed protective orders`.
2. With automatic rolling enabled, make the holding due. Verify that the
   roller transfers the holding and working stop, preserves the position ID
   and completes without treating the rejected order as a live exit.
   Previously it blocked the roll and disabled trading.

Ensure retry suppression follows the affected position ID. A later position
on the same signal must be able to install its own take-profit.

## 3. Verify that reset cannot send a fresh roll order

Exercise `Controller.run()` with reset requested before startup. Testing
`Reset.run()` alone misses the failure. Startup sync calls
`SyncCoordinator`, which calls `future_roller.recover()`. A persisted
`WAITING_FOR_ACTIVE_WORK` roll can become ready as offline fills are
recovered. The old contract executor then submits a BAG under the sync lock
before reset cancels it. Adjustment callbacks can also resume waiting work.

Use `tests/test_roll_end_to_end.py` and the existing reset fixtures as guides.
Establish +2, submit an increase to +3 on the same expiry, and let the roll
wait for that order. Fill the adjustment offline. Restore the saved Book
and broker session, start with reset enabled and simulate the liquidation
fill. Use the equivalent pending state if the refactor changed its name.

The old result was BUY 3 BAG, cancel BAG, SELL 3 FUT and `SyncOutcome.OK`.
Assert the complete broker submission history since restart. The only new
order in this scenario should be the SELL 3 liquidation. Require accounted
fills, terminal pre-existing orders and fresh broker flatness before clearing
Book. Use an ordinary restart without reset as a control for roll recovery.

If needed, prevent new roll submissions during reset across discovery,
recovery and deferred continuations in both execution families. Suppress
advancement before it can create a submission checkpoint or turn an expected
suppression into a failed roll. Keep accounting, rebinding, cancellation,
existing order verification and liquidation available. Disabling the daily
timer or skipping reconciliation is insufficient. Preserve review evidence
for genuinely ambiguous submissions and the existing failed-reset safeguards.

## 4. Fix bracket price construction

### Preserve the actual tick increment

`haymaker/misc.py::round_tick` truncates precision by rounding the result to
four decimal places. Compute the nearest integral number of ticks with exact
decimal arithmetic, multiply by the increment and convert at the existing
interface boundary. Preserve the existing halfway rule of choosing the lower
price, including for negative prices. Keep the unrounded execution basis.

Use a synthetic tick of `0.015625` and a fill of `100.015625` with
`AdjustableTrailingStop(2, 1, 2)` and the existing fixture's ATR of 5.
The trigger and adjusted stop must be `110.015625` and `90.015625` on
initial submission and after restoration. Today both paths lose precision.
Check the broker-facing prices against the tick independently of the helper.
Retain the weighted-entry quarter-tick regression. For rolled prices, use
the destination tick and apply the signed spread once to absolute levels.

### Preserve custom bracket instructions

`BracketExecutionModel._build_leg()` currently calls
`_translate_exit_prices()` even on initial installation with zero adjustment.
The filter in `_exit_prices.py` deletes price fields it does not recognize.
For a custom market-if-touched take-profit with `orderType="MIT"` and
`auxPrice=120.0`, the submitted order instead contained IB's unset sentinel.

Separate initial normalization from filtering and translation of copied
roll instructions. Preserve valid custom fields when no translation is
required. Keep built-in rounding and OCA ownership. For an unsupported
translation, fail clearly before cancelling existing exits or submitting a
damaged replacement. Check `ProtectionTerms.capture()`, signal roll preparation
and `_roll_brackets.py`. Avoid a catalogue of speculative order types.

Use an actual custom leg through the execution model and inspect the submitted
`ibi.Order`. Verify the trigger survives. Check that unsupported transfer
leaves the old protection intact. Retain coverage for zero and negative
levels, trailing distances, percentages, offsets and unset fields.

## Verification and report

Use the project interpreter and offline fixtures. Follow the repository's
validation and scope rules. Never connect to Gateway or TWS. Keep the public
`ib_insync` lifecycle and execution accounting intact. Do not create broker
snapshots, override wrapper behaviour or add speculative callback sequences.
Document the observable behaviour of optional restoration, reset and custom
bracket legs in the relevant public docstrings or user guides. Show how a
custom leg supplies order fields and what happens if translation is unsupported.
Keep internal evidence and ordering rules in the developer guidance. Use
the terminology reference and update affected examples. Do not run live
migrations, change production settings, commit or push without authorization.

Run focused regressions first, then the applicable broader checks. For each
priority report what the refactor already solved, what you changed, the
observable result and anything still unverified. Distinguish the two defects
in priority 4. A successful sync alone proves neither the next operation
nor the absence of an unintended order.
