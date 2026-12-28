# Step 02 of 06. Implement instrument targets, contract selection and futures rolling

## Overall goal

Make Haymaker easier to use, maintain and verify. A strategy author should
be able to declare desired exposure without coordinating expiry changes with
the roller. Humans and agents should learn the same behaviour from the public
documentation, using the same names they encounter in Python. Keep broker
accounting grounded in executions and actual holdings.

## Required work

Carry out only step 02. Use linked briefs as context. Apply the
documentation ownership and testing conventions established in
[step 01](step-01-reorganize-documentation-and-agentic-guidance.md).
Deliver the runtime changes, persistence and cutover handling, offline
regressions, docstrings, working examples and updated guides together.
The detailed requirements and acceptance cases follow. A separate agent
will address [remaining execution defects](step-03-execution-fixes-after-rolling-refactor.md).
This step owns the rejection, cancellation and reset guarantees specified below.

Implement this refactor in the current Haymaker checkout. Read this entire
brief before editing. Check the branch, working tree and current code first.
The reference checkout is `components-model-refactor` at `b7bae40`. Preserve
work done since then. Change only this checkout. Read `AGENTS.md` and
`haymaker/components/AGENTS.md` in full from disk. Follow their links to
the current scoped guidance for the subsystems you touch. Read
`docs/source/terminology.rst` and the relevant execution, configuration
and recovery documentation. Some existing rules describe the design this
brief explicitly changes. Update those rules with the implementation.

Explain your approach briefly, then implement, document and verify the agreed
design. Discuss material departures before implementing them. Stay offline.
Do not run migrations against user data, change production configuration,
commit or push without separate authorization.

## What should become simpler

**Changing contract selection must never change desired exposure. Changing
desired exposure must never redefine the contract selection policy.**

Today a rejected contract adjustment can withdraw the target for a non-flat
holding. Contract roll discovery enumerates targets, so it can miss the holding.
When rolling into an expiry with a holding but no target, target transfer can
also treat the destination as flat and provoke an unintended sell. Remove the
dependency that makes both failures possible. Do not patch them by fabricating
replacement decisions.

**Keep simplifying throughout the work.** For every field, branch, abstraction
and test, identify the decision or observable failure it covers. Reuse existing
selectors, registry membership, Book records and execution paths. Delete
superseded machinery and its tests as you go. Keep the two execution families
and share the parts that actually behave alike. Avoid parallel implementations,
compatibility layers, speculative extension points and checks for imagined
broker behaviour. Make the ordinary path easy to follow end to end.

Do not add user-facing spread trading or a general multi-leg instrument model.
Keep the existing BAG orders used to roll futures.

## Ownership after the refactor

| Owner | Responsibility |
|---|---|
| Atom | Choose the contract it observes. Read other members and their details when needed. |
| ContractRegistry and selectors | Resolve registered specifications, membership, ACTIVE, NEXT, eligible months and roll dates. |
| SignalModel | Produce an observation identifying the instrument. Its market data can come from another expiry. |
| Portfolio or signal allocator | Decide signed absolute exposure. Preserve the separate Portfolio and PortfolioWrapper paths. |
| ExecutionModel | Accept and pursue the latest target. Choose the configured role for new exposure and act on actual holdings for reductions. |
| Book | Persist target identity, positions per concrete contract, orders, accepted executions, fees and unfinished operations. |
| Controller and FutureRoller | Coordinate broker work, reconciliation, roll discovery and recovery. |
| Mode-specific roll executors | Move existing holdings and applicable protection between expiries. Leave Portfolio decisions intact. |

Keep three questions separate. Has the target been reached? Are any holdings
past their roll date? Does Book agree with IB by account and concrete
`conId`? A correct series total can coexist with a due roll or a discrepancy
on each expiry.

## One rolling setting for the whole application

Use the existing futures configuration section. Preserve the existing offset
defaults. Add one boolean, enabled by default.

```yaml
futures:
  auto_roll_futures: true
  futures_roll_bdays: 3
  futures_roll_margin_bdays: 3
```

Apply the setting consistently to both `ExecutionMode.SIGNAL` and
`ExecutionMode.CONTRACT`. Keep one execution family per process. The setting
selects one interpretation of targets for the whole run. Never mix automatic
and user-managed targets across instruments, signals or individual messages.
Keep one `PositionTarget` interface and its `contract` field. Both a
`contract_spec` and a qualified contract are `ibi.Contract` objects. Use the
configured setting and verified registry membership to validate them. Never
infer the setting from a symbol, object type or nonzero `conId` alone.

| Behaviour | Automatic rolling enabled | Automatic rolling disabled |
|---|---|---|
| Target addresses | Registered `contract_spec` | Explicit qualified contract |
| Contract execution target identity | `contract_spec_key` | Concrete `conId` within its registered declaration |
| New exposure | Resolve the model's `which_contract` | Use the requested contract directly |
| Contract execution verification | Signed sum of holdings for the specification | Holding on the exact contract |
| New roll discovery | Framework | Disabled. The user manages expiries. |

With rolling off, retain the current ability to target separate expiries
independently in contract execution. Do not schedule automatic discovery or
silently substitute another expiry. In signal execution the user closes and
reopens as needed. Changing the incoming contract alone cannot relocate an
existing signal position. Keep selectors available in both configurations for
data, contract details and user code. Stocks already use a simple selector with
identical ACTIVE and NEXT.

## Observation and early entry

- Preserve `Atom.contract`, `contract_spec`, `contract_selector`,
  `contract_details` and `which_contract`. Ordinary Atoms default to
  `ActiveNext.ACTIVE`. Streamers can continue observing ACTIVE while execution
  opens in NEXT. Aggregators follow their streamer's selection. Market hours
  and other details must describe the contract actually queried.
- Use the inherited `which_contract` on execution models. Default it to
  `ActiveNext.NEXT` and allow `ActiveNext.ACTIVE` through the constructors of
  both built-in models. Do not add a global `which_contract` option or an
  `entry_contract` property. A shared model resolves each incoming specification
  through the registry using its own role. Never bind a multi-instrument model
  to the last contract it handled.
- Preserve NEXT semantics. It normally equals ACTIVE, advances early inside
  the configured margin and falls back to the last available contract.
  Preserve exact `nth_contract(n)` behaviour. A change in the selected role
  does not move an existing position or redirect a submitted order.
- In automatic operation make `SignalModel` emit the specification by default.
  In user-managed operation allow explicit qualified selection throughout the
  signal and Portfolio paths. Keep a custom selection hook only where it
  remains useful. Preserve the concrete market-data and audit references.
  Trace message validation, processors, allocators, PortfolioWrapper, Portfolio,
  routing and feedback. Remove blanket requirements for a qualified target
  where they conflict with automatic operation. Require a qualified contract
  for actual orders, positions and broker evidence.

## Contract and signal execution

In automatic contract execution, Portfolio aggregates contributions to one
absolute target per specification. Keep the accepted target separate from the
map of actual holdings in `ContractExecutionState`. Reuse
`book.positions.for_contract_spec()` and `quantity_for_contract_spec()`.
Derive totals from positions. Never persist a second aggregate.

Use the same target identity for routing, ownership, supersession, adjustment
serialization, rejection, restart, delayed verification and
`targetReachedEvent`. Reserve the whole specification while an adjustment or
roll is outstanding in automatic contract execution. Accept newer valid
decisions while work settles, then recompute from actual holdings and the
latest accepted target. Do not submit competing orders on different expiries
for one decision. Retain the existing per-contract behaviour when disabled.

For automatic contract execution apply these rules, symmetrically for shorts.

1. Open or increase exposure on the contract selected by the model's role.
2. Reduce existing exposure on the earliest held expiry first. Continue on
   later expiries as needed, recalculating after settlement.
3. Close all relevant holdings for a flat target. Never open an offset on
   another expiry to simulate a reduction.
4. On reversal, close existing exposure before opening the opposite position
   using the current selection. Recheck the latest target between orders.

Signal execution retains `signal_key` as target identity, one held contract
per signal, existing intent checks, direction blocks, metadata, protection
inputs and restrictions on same-side resizing. Verify each signal against
its own holding, even if other signals offset it. Resolve the opening contract
when opening. CLOSE and protective exits use the held contract. REVERSE closes
first and opens under a new position ID. A roll preserves the existing
position ID, updates the actual holding and protection basis, and leaves the
accepted target and its timestamp alone.

Keep rejection specific to the submitting decision. Preserve superseding
decisions and the holding's ownership when a target is withdrawn. Missing
target means no current decision. A target of zero explicitly requests flat.
The roller must discover and route a non-flat holding even after its order
has retired and no target remains.

### Unexpected cancellation ends the submitting decision

This is the agreed policy for both rolling settings. **Log an ERROR for
every unexpected confirmed cancellation of an OPEN, CLOSE or
TARGET_ADJUSTMENT**, including cancellation of a partially filled remainder.
Failure to carry out a programmed decision requires manual intervention.
Identify the order ID, role, owner, contract, requested target and actual
fills. State what remains open and that operator attention is required.
Report a cancellation first discovered during recovery too. Avoid repeating
the alert on duplicate callbacks or every reconciliation pass.

- Settle execution evidence before releasing work. Withdraw only the matching
  decision, using its recorded identity and timestamp. Never retry its
  unfilled quantity automatically, including after restart. A cancelled
  reversal close must not trigger the replacement OPEN.
- Account all fills and protect the remaining holding. Preserve the existing
  partial OPEN reconciliation and protection rules. Never report the original
  unfulfilled target as reached. Keep newer decisions intact and act on them
  after settlement. A fresh decision may request the same quantity again.
- Use known local operations to recognize expected cancellations. Do not
  guess who cancelled an order from IB status or logs. A sibling bracket
  cancelled after the position closes is routine and must not log an ERROR.
  Keep the existing rules for protective orders, rolls, emergency closes and
  reset liquidations. A pending or failed cancellation is not confirmation.
  Keep rejection handling and counts separate.

## One source of roll dates, including historical data

Keep the existing common offsets. Users can change the reference date,
eligible months and other instrument rules by supplying a futures wrapper.
This replaces the earlier suggestion of per-specification offset settings.
No new configuration hierarchy is needed.

### Recommended public override mechanism

- Move the mapping in `future_wrapper_factory` to a private module-level
  dictionary in `haymaker/contract_selector.py`. Preserve GC and MGC using
  `GoldComex`, ZS using `SoybeanCbot`, and the `NoOffset` fallback.
- Expose a small typed function such as
  `register_future_wrapper(symbol, wrapper_class)` alongside the factory.
  Allow a user to add or replace the entry for one symbol with a subclass of
  `AbstractBaseFutureWrapper`. Validate the symbol and class. Keep lookup
  inside the factory so existing default arguments see registrations.
  Avoid plugins, import strings and monkeypatching.
- Document registration before selector construction, both during strategy
  composition and in standalone historical scripts. Show a meaningful
  `GoldComex` subclass and `register_future_wrapper("GC", MyGoldComex)`.
  Changing GC leaves MGC alone. Existing selectors need no live mutation.
  Restore the mapping between tests. Keep symbol lookup local to wrapper
  selection. Order and position ownership still require registry membership.

### Historical stitching

Preserve standalone `FuturesStitcher`, injected selectors, historical ACTIVE
date ranges, NEXT ranges used by aggregators and existing adjustment behaviour.
Live and historical selection must use the same wrapper rules and effective
parameters without importing a live runtime into the stitcher.

Fix the following discrepancy in this checkout. It also exists on `dev`.
In `FutureSelector.from_details()`, the wrapper receives `roll_bdays`.
`from_contracts()` currently calls `future_wrapper(future)` and drops that
argument. The historical selector can report seven while its wrappers use
three. With a synthetic ES expiry of 2026-09-18 and seven business days, live
selection gave 2026-09-09 and stitching gave 2026-09-15. Check the actual roll
dates and selected contracts, including the stitcher's normal construction
path. Checking attributes alone missed this defect.

## Simplify roll discovery and preserve recovery

- Use the selector as the authority for the roll date and destination. Move
  only holdings in `past_contracts` to ACTIVE. Compare qualified identities.
  Never roll every holding that differs from ACTIVE. A legitimate early NEXT
  holding must stay where it is. Keep selection and scheduled discovery
  consistent across date changes, workload starts and reconnects.
- Remove `FutureRollPolicy`, `PastToActiveRollPolicy`, `RollDecision`, custom
  occurrence tracking, model `roll_policy` arguments, per-signal
  `auto_roll_futures` options and associated policy maps, registration,
  exports, persistence and obsolete tests. Retain actual roll scheduling,
  durable operation identity and the two mode-specific executors.
- Discover holdings from Book positions. Remove contract target transfers,
  their snapshots and timestamp arbitration. Remove rewriting of signal
  targets on roll. A roll owns physical movement and any required logical
  position and protection updates. On completion resume normal convergence
  against the latest decision, if one exists.
- Preserve serialized reconciliation and roll discovery, actual order
  attribution, reservations through blocked rolls, signed net BAG accounting,
  signal grouping, existing exit transfer and cancellation checks, durable
  checkpoints and fresh reconciliation on both expiries. Resume an accepted
  operation using its persisted endpoints. Never recalculate it because a
  selector or configuration changed. Reset must not initiate fresh rolls.
- Use public `ib_insync` behaviour. Account accepted executions once, use
  `Trade.isDone()` for broker lifecycle and preserve genuine recovery evidence.
  Do not patch the wrapper, reconstruct Trades or add broker field snapshots
  for change detection. Keep physical reconciliation per account and concrete
  contract in both settings.

Persist `auto_roll_futures` with Book's execution identity. Prevent silent
reinterpretation of existing targets after a setting change. Never abandon
unfinished work. If the stored configuration conflicts, provide a clear
recovery path under the original configuration before switching. Review
restore, codecs, schema checks and offline conversion together. Explicitly
document the cutover for existing data. Multiple old expiry targets can
represent independent decisions. Do not blindly sum or discard them, infer
intent from holdings or retain two live schemas. Use the existing writer
and recovery model.

## Verification and handoff

Extend the most relevant existing tests. Exercise real components with the
offline broker fixtures. Prefer a few end-to-end scenarios that verify the
next operation after recovery over many isolated permutations.

| Scenario | Observable outcome |
|---|---|
| Early entry | An ACTIVE streamer observes September. A NEXT model trades December only inside the margin. An ACTIVE model can still trade September. Neither changes the streamer's details. |
| Contract resizing | Holding +4 September, target +6 buys 2 December. A new target +3 sells 3 September. Roll only the remaining September contract. Finish with +3 December and the same decision. |
| Decision during a roll | Holding +6, partially rolled as +4 and +2, accept +4. Finish the roll once, then reduce by 2. Repeat across restart. |
| Rejection | Hold +2 September and +4 December. Reject an increase to +10. Without a newer decision, roll into +6 December and submit no further adjustment. Also verify a rejected close cannot hide the old holding. |
| Unexpected cancellation | For OPEN, CLOSE and TARGET_ADJUSTMENT, assert an actionable ERROR and no replacement for the same decision. Include a partial fill, restart and superseding decision. Check actual orders, holdings and protection. |
| Expected cancellation | Close a protected position and confirm the remaining bracket cancellation produces no ERROR. |
| Signal execution | Preserve independent signals, bracket ownership and position ID through rolling. Close on the held expiry and open a reversal on the selected expiry. |
| User-managed operation | Exercise both execution families with explicit expiries. Recover pending work on restart without discovering new rolls. In contract execution, a target for one expiry cannot change another. |
| Physical discrepancy | Equal series totals with a wrong quantity on each expiry still trigger the existing per-contract reconciliation policy. |
| Selection parity | Exercise defaults, nondefault offsets, wrapper replacement, unaffected symbols, standalone stitching, NEXT fallback and a stock. Verify dates and resulting contract choices. |

Cover short reductions, flattening, stale work, newer decisions, persisted
configuration conflicts and unfinished rolls in the relevant scenarios.
Verify that automatic selection and rolling cannot create duplicate orders.
Remove tests tied solely to deleted features. Preserve meaningful regression
coverage. Run focused offline tests first, then the applicable project checks
for this broad change, including pytest, mypy, Black and documentation checks.
Follow repository exclusions and validation instructions.

Update the terminology reference and test, execution and configuration guides,
codebase map, recovery and migration guidance, public examples and relevant
agent instructions. Document each rule once in its owning guide and link it
elsewhere. Include automatic and user-managed examples, early entry with
ACTIVE data, and wrapper customization shared with historical stitching.
Explain when cancellation ends a decision, what the operator must check
and why a new decision may still proceed.
Update examples of subclassing SignalModel and Portfolio so a strategy author
can see what to override and how the returned values enter execution. Verify
the affected public Atom docstrings and extension hooks in the Sphinx output.
Use the same terminology for code, configuration, examples and agent guidance.

In the final report explain what became simpler, which public options were
removed, how existing users and persisted data move to the new design, what
was verified and any remaining uncertainty. Call out any complexity that
could not be removed and the concrete behaviour that requires it.
