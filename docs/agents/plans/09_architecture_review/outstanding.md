# Outstanding issues after the step 6 review

The [step 6 review](step-06-review-documentation-and-terminology.md) was
read-only. It covered a clean checkout of `components-model-refactor` at
`a6f318e689296a97707e13a3a7a75f5fc99dbe86` on 2026-12-27. Both published
strategies ran offline.

The operator subsequently approved the two account actions in section 1.
Commits `c081053` and `682bf0d` resolve that issue. Sections 2 through 7
record the other findings and the checks worth preserving. The example's
trading policy and the public component names remain unchanged.

| Where to start | Work remaining |
| --- | --- |
| [Startup](#1-startup-and-liquidation-resolved) | Resolved. Preserve flatness checks, accounting and restart protection. |
| [User-managed expiries](#2-user-managed-expiries-can-leave-an-unwanted-holding) | Show how to close the departing expiry and explain which contract the signal model selects. |
| [Signal behavior](#3-signal-behavior-and-examples) | Correct the stop, intent, storage and first-frame guidance. |
| [Extension examples](#4-missing-worked-examples-and-public-reference-entries) | Show shared allocation, custom hooks, model recovery and market hours. |
| [Historical selection](#5-historical-selection-and-stitching) | Supply runnable inputs, expected roll dates and the correct sync hour. |
| [Recovery](#6-recovery-guidance-and-behavior-to-preserve) | Explain rejection evidence and converted bracket terms. |
| [Reference and wording](#7-reference-links-wording-and-smaller-corrections) | Repair source links and correct installation, terminology and older examples. |
| [Verification](#verification-for-the-next-session) | Reproduce the offline checks and inspect the rendered reference. |

For follow-up work, check the branch, revision and worktree first. Read
[AGENTS.md](../AGENTS.md) and its guides for the affected subsystem. Start
with the [public index](../docs/source/index.rst) for the strategy author's
view. The [original handoff](handoff_for_step6.md) and
[step 4 notes](notes_to_step_4_review.md) explain the earlier review requests.
Use the current [terminology](../docs/source/terminology.rst) where older
briefs differ. Keep tests offline with synthetic stores and broker fixtures.
No live strategy, broker connection, state repair or migration is needed.

## 1. Startup and liquidation (resolved)

### What the original reproduction showed

At the review revision Controller restored Book, reconciled two September
contracts against the simulated broker, then cleared Book under `--zero`.
The broker still held two. The test **submitted a new absolute target of
two** to `SerialTargetExecutionModel` after startup. This represented a
fresh strategy decision. No target survived the clearing. With zero in
Book the model bought two more. The simulated broker then held four.
This was a supplied sequence of events, with no evidence of a live incident.

### Current operator decisions

See [Liquidate or start fresh](../docs/source/recovery.rst#account-reset),
[CLI options](../haymaker/config/cli_options.py) and the
[live entry point](../haymaker/cli.py). Stop the old process and disable
automatic relaunch first. Use the same single account and storage profile.

* `--zero` means the operator already cleared all orders and positions
  offline. Refuse to proceed unless a fresh all-client open-order request
  and broker position comparison confirm this. Never cancel or trade to
  satisfy the check. [LiveBookStorage](../haymaker/book/live.py) archives
  raw Book state, orders and the enabled MongoDB or CSV blotter with one
  UTC suffix. It leaves unrelated data alone. The old records are never
  decoded. A partial archive blocks ordinary startup until the storage
  problem is fixed and the operator repeats `--zero`. On success a fresh
  strategy starts and can trade immediately.
* `--reset` means emergency liquidation and exit. [Reset](../haymaker/controller/reset.py)
  sends a global cancellation, sizes each close from the broker net by
  concrete Contract and submits closes without waiting for individual
  fills. It requires terminal orders, fresh flat positions and no open
  orders. It repeats the fresh account checks after accounting because
  other clients' orders can be absent from the local cache. Check the broker
  immediately after a failure. Never assume a timed-out close did nothing.
  Strategy imports, database restoration and roll recovery cannot delay
  submission.
* After verification [Book](../haymaker/book/core.py) can reconcile known
  orders and attribute the actual executions. Signals sharing a net close
  use its weighted price. Fully offset signals use a common market or
  entry price if available and require no broker trade. Successful exit
  confirms liquidation. Check the final log for accounting status. A fully
  accounted reset permits a normal restart. Incomplete accounting or
  interrupted liquidation requires `--zero` after an offline check. A local guard
  protects the initiating storage directory even if MongoDB is down.
  When possible a Book marker blocks other hosts too. Keep other writers
  stopped throughout.
* Remove `controller.startup` and `book.restore` from profiles. The CLI
  no longer accepts `--cold-start` or `--nuke`. A normal start restores
  Book. A supervisor reconnect reconciles the in-memory Book. Both retain
  the configured position mismatch policy, which defaults to `fail`.

[Account action tests](../tests/test_reset.py) cover refusal before access
to invalid storage or strategy code, archive failures, reset ordering,
discrepancies, competing fills, verification and restart. Keep these tests
offline. They exercise Haymaker's response to supplied events and cannot
establish broker delivery timing.

## 2. User-managed expiries can leave an unwanted holding

**High priority documentation gap.** Update both parts of
[Managing expiries yourself](../docs/source/example.rst#managed-expiries).
With `futures.auto_roll_futures: false`, the Portfolio owns each qualified
expiry independently. No scheduled roll moves a holding for it.

### The contract Portfolio needs an explicit close

The published `TwoExpiries.process` targets two contracts on the current
expiry and four on the following expiry. Executing the snippet with the
`rolling` fixture, `ExecutionRouter` and `SerialTargetExecutionModel` gave
these filled quantities after each set of orders settled.

| Registry date and action | September | December | March | Total |
| --- | ---: | ---: | ---: | ---: |
| 2026-09-11, initial pair | 2 | 4 | 0 | 6 |
| 2026-09-15, run the snippet for the new pair | 2 | 2 | 4 | 8 |
| Explicit zero for September | 0 | 2 | 4 | 6 |

Label the snippet as an initial allocation. Explain that omitting September
leaves its target and holding in place. Retain the qualified September
contract when constructing the initial allocation. After the selector
advances, the new index zero already points to December.

```python
# During the initial allocation for this series
self.previous_current = current

# During the later allocation, before replacing the retained contract
old = self.previous_current
if old.conId != current.conId:
    yield PositionTarget(contract=old, target_quantity=0)
```

These fragments show two separate calls. The zero target alone allows
independent orders to work concurrently. For a required close before opening
March, show the complete sequence in the example.

1. Create the zero target. Save its address, quantity, `created_at` and
   pending allocation before yielding it. Defer the dependent opening.
2. The execution model's `dataEvent` reports acceptance.
   `targetReachedEvent` travels back through the Router to
   `Portfolio.onFeedback`. Match the saved target, check the latest decision
   and confirm `self.book.positions.filled_quantity(old) == 0` before
   releasing the opening. The probe received no completion after the first
   one-contract fill and received it after the second.
3. Persist enough Portfolio state to resume safely. On restart, recheck
   Book because feedback can repeat or be missed. Do not infer completion
   from the selector change or lose the old address on an intervening Signal.

See [execution completion feedback](../docs/source/execution.rst#execution-completion-feedback)
and [custom Portfolio recovery](../docs/source/storage.rst#custom-portfolio-recovery).
Use `test_user_managed_contract_targets_recover_independently` in
[the roll tests](../tests/test_roll_end_to_end.py) for independent decisions
across restart. That test closes December and leaves September intact.
The three-expiry sequence above was a separate probe. For repeated feedback,
see `test_completion_feedback_observes_accounted_fills_and_repeats_on_restart`
in [the contract execution tests](../tests/test_contract_execution_end_to_end.py).

### The signal model can select a different expiry from the subscription

The same guide says the Signal carries the contract observed by `TrendModel`.
[SignalModel.select_signal_contract](../haymaker/components/signal_models.py)
uses `self.contract` in user-managed mode. The model resolves its current role
when creating the Signal. The streamer and aggregator keep their subscribed
contract until the next workload. The calculation history retains its
workload ACTIVE audit reference.

In the [signal strategy](../docs/examples/signal_strategy.py), start with
September ACTIVE, advance the registry to September 15 within the workload
and trigger a new opening while flat. The probe saw September data and
audit reference, a December Signal and a December BUY with the default hook.
Explain this case alongside the existing `FollowingExpiryTrend` example.
Its explicit `nth_contract(1)` selects the following eligible expiry and
raises without one. NEXT can still be ACTIVE before the margin. To move a
held signal position manually, close it, wait for the fill and issue a new OPEN.

Preserve the distinction in [execution.rst](../docs/source/execution.rst).
Automatic targets address a registered `contract_spec`. Contract execution
operates on its total and reduces the earliest held expiry first. Book
reconciles by account and concrete Contract even when the total agrees.
Automatic roll discovery follows holdings. Changing an entry role does not
transfer a target or move existing orders. Stocks resolve both roles to the
same member. Restore existing Book data under its original rolling setting.

## 3. Signal behavior and examples

### The long-only example cannot re-enter on its own after a stop fill

[The signal example](../docs/source/example.rst#signal-example) says the
block prevents immediate reopening. `TrendModel.df` emits only 0 and 1.
`BinarySignalProcessor(respect_blocked_direction=True)` respects the
block stored by [Book](../haymaker/book/positions.py). Only an actual
opposite opening fill clears it. A flat STATE cannot clear it.

Using `example_runtime` in [test_component_docstrings.py](../tests/test_component_docstrings.py),
open one contract at 100 and fill the sell stop at 99. Feed a falling frame,
then a rising frame. The observed values were 1, 0, 1. The only submitted
orders were the BUY and stop. Book retained `blocked_direction=1`.
The existing example test checks an ordinary close, which has a different
outcome. State the consequence in the example. Changing the trading policy
to allow re-entry is a separate choice.

### Intent validation can use the accepted target while effective quantity is zero

Correct [Target intent](../docs/source/terminology.rst#target-intent) and
the `SignalPair` argument descriptions in [messages.py](../haymaker/components/messages.py).
In [signal execution processing](../docs/source/execution.rst#signal-execution-processing),
narrow "order" to "adjustment" so standing brackets do not imply this rule.

Use [Book.signal_quantity](../haymaker/book/core.py) as the reference.
Filled quantity comes from accepted executions. Effective quantity includes
relevant working position orders. While an adjustment, its deferred callback
or a signal roll is pending, processors and intent validation use the
accepted target when one exists. Otherwise they use effective quantity.

The probe opened +2, requested a reversal to -2 and waited until the CLOSE
was working. Filled quantity was +2, effective quantity was 0 and
`signal_quantity("alpha")` was -2. A new +2 OPEN raised `ValueError`
because the required intent was REVERSE. The new REVERSE converged to +2.
Keep the current validation and fix the descriptions.

### Two small reproducible documentation errors

* [Custom Signal calculation persistence](../docs/source/storage.rst#custom-signal-calculation-persistence)
  passes `contract` to `TrendModel`. Executed in the linked signal module's
  namespace it raises `NameError`. Pass `contract_spec` and exercise the
  snippet with the example's fake persistence provider.
* [DataFrame aggregation](../docs/source/execution.rst#dataframe-aggregation)
  attributes first-frame suppression too broadly. `FuturesPandasAggregator`
  emitted the first usable 100-row snapshot. The connected `CountGrouper(5)`
  emitted nothing. Restrict the baseline sentence to the four groupers.

## 4. Missing worked examples and public reference entries

Extend [the strategy guide](../docs/source/example.rst) and
[component reference](../docs/source/components.rst). Prefer small examples
based on the existing tested modules. The following gaps remained after
following the public links without consulting the implementation.

* **Several signals for one instrument.** [StockPortfolio](../docs/examples/contract_strategy.py)
  shares a Portfolio across two stocks, each with a single input. Show an
  automatic-mode Portfolio for scalar STATE contributions. Group by
  `self.contract_registry.contract_spec_key(signal.contract)`, replace
  each contribution by `signal.signal_key` and yield the sum as an absolute
  target for the declaration. Explain how the Portfolio saves contributions.
  Net holdings cannot recover the individual allocations.
  The probe routed `fast=2`, `slow=-1`, then `fast=1` for ES through
  `contract_is(ES)`. Accepted targets were 2, 1, 0. While BUY 2 worked,
  the newest decision superseded the others. After the fill, SELL 2 closed
  the position. Yielding nothing retains the previous decision. Zero requests
  flatness. A withdrawn target leaves no current decision.
* **Signal hooks.** Add a `PandasSignalModel.row_to_calculation(row)`
  override returning `SignalCalculation` and a
  `SignalModel.validate_signal_value(value)` override rejecting an unsupported
  value. Let the framework construct the Signal. See
  [test_signal_models.py](../tests/test_signal_models.py).
* **Execution model.** `WholeShares.accept` delegates to serial execution.
  The guide lists the duties of a new `ExecutionModel` but gives no
  working example. Show `mode`, a stable name, base initialization,
  `accept` and `recover`. Exercise a pending adjustment through restart and
  distinguish acceptance from convergence. Keep broker work in Controller
  and accounting in Book. Avoid a sample that skips recovery or suspension.
* **Entry selection and market hours.** In
  [SerialTargetExecutionModel](../haymaker/components/execution/models.py),
  replace "wait until the roll date" with "Open on ACTIVE at submission,
  including inside the margin." In the probe, switching to NEXT after
  submitting a September entry left that entry, its stop and CLOSE in
  September. The next OPEN used December. Publish `Details.is_open()`,
  `is_liquid()` and `next_open()`. Change the nonexistent `is_active`
  reference in [Details.next_open](../haymaker/details_processor.py) to
  `is_open`. Show the lookup after qualification in the execution guide.

```python
registry = streamer.contract_registry
member = registry.get_contract(streamer.contract_spec, execution.which_contract)
entry_details = registry.get_details(member)
if entry_details is not None and streamer.contract_details is not None:
    print(streamer.contract_details.is_open(), entry_details.is_open())
```

The simulated September session was open while December was closed.
Use the streamer's own details for its subscription.

The existing examples cover `LatestBar.onData`, `UpBar.calculate_signal`,
`TrendModel.df`, `RangeAllocator.target_for`, `MinimumDistanceStop._order`,
`WholeShares.accept`, `HeartbeatGuard` and `CustomMarketFeed`. These ran
offline. The custom `TouchedProfit` submitted an MIT SELL with `auxPrice=120`
for a long fill at 100 and ATR 5. Keep its warning about unsupported roll
translation. The documented `_order` hook is intentional.

## 5. Historical selection and stitching

[Sharing futures rules](../docs/source/example.rst#wrapper-example) uses
`frames` without constructing them or showing the output of `inspect()`.
Publish `FuturesStitcher`, `FutureSelector.from_contracts` and
`FutureSelector.from_details` in the reference. Correct the
[stitcher docstring](../haymaker/stitcher.py) at line 109. The default
`roll_hour` at line 137 is 11, while the text says 10.

The following synthetic inputs reproduce the review result.

* Import [gold_selection.py](../docs/examples/gold_selection.py) before
  building selectors or the stitcher. Registration affects later selectors
  in this process. GC uses June and December. MGC retains its even months.
* Map qualified GC futures with distinct `conId` values and expiries
  `20260626`, `20260827`, `20261229` to frames with constant `close`
  values 100, 120, 140 respectively. Use overlapping ordered indices from
  `pd.bdate_range("2026-04-15", "2026-06-10")`.
* Use `roll_bdays=7` and `roll_margin_bdays=2` for both paths. Compare
  `FuturesStitcher(...).inspect()` with the selector built via
  `FutureSelector.from_details`. ACTIVE rolled from June to December on
  2026-05-18, skipped August and added 40 to the earlier prices. NEXT rolled
  on 2026-05-14. With hourly US/Eastern frames, the ACTIVE synchronization
  point was 2026-05-15 at 11:00 local time. Distinguish the synchronization
  point from the roll day.

See `test_register_future_wrapper` in [test_contract_selector.py](../tests/test_contract_selector.py)
and `test_stitcher_and_live_selector_use_same_roll_dates` in
[test_stitcher.py](../tests/test_stitcher.py). The latter uses ES. For the
September 18 expiry, default offsets give September 15 and 10. Offsets 7
and 2 give September 9 and 7. These are fixture dates.

## 6. Recovery guidance and behavior to preserve

Add two operator details to [recovery.rst](../docs/source/recovery.rst).

1. For a rejected optional take-profit restoration, show
   `info = book.orders.by_id(order_id)`. If present, inspect
   `info.review_reason`, `info.rejection_code` and
   `info.rejected_take_profit_restoration`. The last property checks
   terminal rejection, position identity, absence of fills, discrepancies
   and unresolved commission evidence. See [OrderInfo](../haymaker/book/orders.py).
   A confirmed zero-fill rejection stays available for review without
   repeated restoration attempts. The stop remains working and a later
   close or roll can proceed. This exception is specific to the optional
   restored take-profit. Missing required stops and uncertain submissions
   still follow their own recovery rules.
2. In the cutover guidance, explain that converted `dev` brackets can lack
   `exit_options`. [BracketTerms.capture](../haymaker/book/rolls.py) uses
   available order fields in that case. Schema 3 saves the resolved terms
   before cancellation for reuse after restart. See
   [bracket transfer](../docs/futures-rolling.md#bracket-transfer) and
   `test_converted_trailing_stop_can_roll_without_saved_bracket_options`
   in [the conversion tests](../tests/test_components_migration.py).
   The schema 2 whole-order checkpoint reader was removed. The legacy
   converter accepts the `dev` source. No automatic component schema
   conversion or switch between rolling settings exists.

The following checks passed. They resolve earlier questions and should
not be reclassified as outstanding defects.

| Behavior to preserve | Evidence |
| --- | --- |
| Position correction resizes matching brackets or cancels them when flat. | [Bracket recovery tests](../tests/test_bracket_recovery.py), `test_position_correction_adjusts_brackets` |
| Cancellation of a zero-target CLOSE is routine only when Book accounted for a flattening bracket fill for the same position and OCA group. For REVERSE, report the cancellation as an error and wait for a new decision before reopening. | [Bracket recovery tests](../tests/test_bracket_recovery.py), `test_oca_close_cancellation` |
| A verified full manual close can still be attributed after target withdrawal. | [Roll tests](../tests/test_roll_end_to_end.py), `test_rejected_close_keeps_manual_owner` |
| An optional restored take-profit rejection survives restart for review. The later roll transfers the stop. | [Roll tests](../tests/test_roll_end_to_end.py), `test_roll_after_rejected_take_profit_restoration` |
| After an offline adjustment fill, reset liquidates without resuming the waiting roll. Normal startup resumes the roll. A partial roll retains its reservation across restart and honors the latest target after settlement. | [Roll tests](../tests/test_roll_end_to_end.py), `test_reset_liquidates_without_resuming_a_waiting_roll`, `test_startup_with_adjustment_filled_offline_and_waiting_roll` and `test_contract_decision_during_partial_roll` |

## 7. Reference links, wording and smaller corrections

### Broken links from generated source pages

At the review revision strict Sphinx succeeded. A separate scan of 4,345 local links and images
across 67 HTML pages found 43 broken `[docs]` links back from
`_modules/haymaker/`. All other checked local destinations resolved. The
failure is a mismatch between the paths used by `sphinx.ext.viewcode`
and the published object anchors.

| Generated source page | Broken links |
| --- | ---: |
| `components/dataframe_aggregators.html` | 14 |
| `enums.html` | 2 |
| `book/positions.html` | 9 |
| `book/rolls.html` | 7 |
| `book/targets.html` | 6 |
| `book/orders.html` | 5 |

For example, the generated link to
`components.html#haymaker.components.aggregators.FuturesPandasAggregator`
needs `components.html#haymaker.components.FuturesPandasAggregator`.
The link to `recovery.html#haymaker.book.TargetStore` needs
`recovery.html#haymaker.book.targets.TargetStore`. Check the exact object
and member, since several stores have methods with the same name.
Investigate [Sphinx configuration](../docs/source/conf.py) and the autodoc
paths in the component and recovery references. Preserve public imports.
Rebuild and check every local fragment, including links on generated pages.

### Other corrections

* [Installation](../docs/source/installation.rst) uses `.[notebooks]`.
  [pyproject.toml](../pyproject.toml) defines `.[notebook]` with
  `ipykernel` and research packages. Avoid promising a Jupyter frontend.
  Align installation and [requirements](../docs/source/requirements.rst)
  with Python `>=3.11,<3.14`.
* The unlinked [older EMA example](../docs/source/includes/example.py)
  added four columns to the caller's DataFrame in a direct `df` probe.
  Use `assign` or retire the unused example after checking references.
  The published `TrendModel` already leaves the input alone.
* [Portfolio tests](../tests/test_portfolio.py) use "source" for
  `signal_key` in several names. The docstring of
  `test_missing_stop_cannot_reverse_exposure` in
  [test_bracket_recovery.py](../tests/test_bracket_recovery.py) calls both
  OCA peers brackets. Only STOP_LOSS and TAKE_PROFIT are brackets. A CLOSE
  can share their OCA group. Preserve exact broker messages and stored
  names. `ProtectionState` holds position identity and inputs.
  `exit_options`, `exit_ids` and `CANCELLING_PROTECTION` remain persisted
  names. Renaming them would require a compatibility decision.
* [Futures rolling](../docs/futures-rolling.md) repeats cancellation,
  fresh comparison and restoration rules around lines 56 to 64.
  Consolidate the repetition and keep detailed checkpoint sequencing in
  the developer guide. Retain the operator consequences and recovery
  requirements in the [public execution guide](../docs/source/execution.rst).

## Verification for the next session

After the account action changes, 2,470 in-scope tests passed. Black,
mypy and strict Sphinx passed. A separate disposable MongoDB 4.2.23
probe with a simulated broker checked weighted executions, one blotter
report, restart with and without a guard, and two successive archives.
Unrelated data and unique indexes survived both archives. No IB connection
or existing database was used. The rendered pages still have the same
43 broken source links listed in section 7.

The original review ran 1,240 selected repository tests and 14 extra offline probes.
All passed. Several probes deliberately asserted the problematic behavior
described above. They were temporary and are not part of the checkout.
Use the scenarios and named fixtures in this file to reproduce them.
Extend existing examples and tests where they already cover the same path.

Start with the checks for published examples, terminology and selection.

```bash
.venv/bin/python -m pytest -p no:cacheprovider \
  tests/test_component_docstrings.py tests/test_documentation_types.py \
  tests/test_terminology.py tests/test_contract_selector.py::test_register_future_wrapper \
  tests/test_stitcher.py::test_stitcher_and_live_selector_use_same_roll_dates
```

The wider selection below includes the new account action tests and uses Bash brace expansion.

```bash
.venv/bin/python -m pytest -p no:cacheprovider -q \
  tests/test_{component_docstrings,documentation_types,terminology,base,contract_registry,contract_selector,stitcher}.py \
  tests/test_{portfolio,signal_processors,signal_models,execution_models,contract_execution_end_to_end,signal_execution_end_to_end}.py \
  tests/test_{bracket_execution,bracket_recovery,roll_end_to_end,position_mismatch_policy,components_migration}.py \
  tests/test_{streamers,aggregators,dataframe_aggregators,timeout,future_roller,cli_options,controller,reset}.py \
  --tb=short
```

The sandbox denied an asyncio socket write during the first run. Three
queue-drain checks timed out. The same 815-test selection passed outside
the sandbox before the wider 1,240-test run passed. Both runs stayed offline.

Use [the handoff's Sphinx instructions](handoff_for_step6.md#verification)
for an in-scope copy in a fresh temporary directory. Preserve the relative
example paths, the separate dataframe research guide and all five external
inventories. The review ran Sphinx 8.2.3 with `-n -W --keep-going -b html`
and cached inventories for 25 source files. It suppressed no references.

Check the rendered output independently. At the reviewed revision, all
61 component exports had anchors. All 22 exported Atom subclasses, including
indirect subclasses, plus `Atom` and `Pipe` had their own docstrings and
reference entries. All three downloads and displayed source blocks matched
the files in [docs/examples](../docs/examples/). The 128 checked local
Markdown links resolved. The longest combined instruction path was 15,707
bytes, within 32 KiB. No agent instruction reorganization was indicated.
The source-page links listed above still need a fix even when Sphinx passes.
