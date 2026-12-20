# Components: strategy composition and extension

Read the root `AGENTS.md` for workflow, Atom/runtime contracts, accounting and
safety rules. This file owns component-specific guidance. Usage examples and
full APIs are in [the execution guide](../../docs/source/execution.rst);
custom storage configuration is in [the storage guide](../../docs/source/storage.rst).

Use the [terminology reference](../../docs/source/terminology.rst) for domain names; new synonyms require an explicit decision and coordinated updates.

## Package and public API

- Each public leaf module owns `__all__`. Package initializers aggregate those
  lists; each leaf export is promoted to the public toolbox. Names must be
  unique across modules. Do not maintain duplicate hand-written export lists.
- Keep `aggregators.py` (IB bar transformations) separate from
  `dataframe_aggregators.py` (pandas history, persistence and transformations).
  The latter is public, not an implementation detail.

## Choose the strategy path

```text
Signal execution:
SignalModel -> signal processor -> PositionRequest
  -> PortfolioWrapper(PositionAllocator) -> PositionTarget
  -> BracketExecutionModel -> Controller

Contract execution:
SignalModel paths -> Portfolio -> PositionTarget(s)
  -> ExecutionRouter (optional) -> SerialTargetExecutionModel -> Controller
```

Every ExecutionModel declares `mode` as `ExecutionMode.SIGNAL` or `ExecutionMode.CONTRACT`. Its base initializer registers the mode with Controller, which rejects mixed models even without futures rolling. Do not make the wrapper
a shared Portfolio or make execution models own contract allocation policy.

## Messages and signal production

- `Signal` carries stable `signal_key`, Contract, scalar value or
  `SignalPair(entry, exit)`, SignalType, timestamps and metadata.
  STATE replaces desired state; EVENT is a new occurrence, including repetition.
  Raw Signals never carry TargetIntent.
- `PositionRequest` preserves the original Signal, adds direction -1/0/1, and
  requires OPEN/CLOSE/REVERSE intent.
- `PositionTarget` is an absolute signed setpoint, never a captured current
  quantity or delta. It requires a concrete non-zero conId. Contract targets omit
  signal_key/intent; signal execution targets identify a signal position and require
  intent at acceptance. Numeric target remains authoritative afterward.
- Messages are frozen, keyword-only, intentionally unhashable and validate
  finite values/aware timestamps. Metadata is copied/read-only only at the top
  level; Contracts and nested values remain mutable/shared.
- `as_of` labels the observation; `created_at` is local creation time. Keep
  both: IB bars are left-labelled. Do not reinterpret a bar label as its close.
- Custom SignalModels implement `calculate_signal(data)` and return
  `SignalCalculation(value, metadata, as_of)`; the framework builds the envelope.
  Override `validate_signal_value` for additional domain checks.
- `select_signal_contract()` defaults to `self.contract`. It may choose a
  qualified chain member or `contract_spec` for a custom contract Portfolio.
  Signal execution allocation needs a concrete opening Contract. SignalModels do not
  own futures-roll policy.
- Pandas models implement `df(data)`; its last row is authoritative. User code
  owns ordering, duplicate rows and calculation correctness. `signal_fields`
  accepts a field name or an (entry, exit) tuple. `metadata_fields=None` selects
  non-signal fields, an empty collection none, an explicit collection selected
  fields. Override `row_to_calculation(row)`, not envelope construction.

## Signal execution processing and allocation

- Processors use `Book.signal_direction(signal_key)`. Intent validation uses
  the same signed quantity. During adjustments, deferred callbacks and signal
  rolls, use the accepted target including zero. Otherwise use effective
  quantity so a suppressed submission can retry. A stored target alone
  reserves nothing. Suppress duplicates before allocation.
- During a long to short reversal, STATE zero cancels the pending short
  even while the working close offsets the long. EVENT zero is ignored.
  Test working orders and deferred callbacks with normal broker ordering.
  Follow the [live execution rule](../../AGENTS.md#book-controller-and-recovery-safety)
  for protective fills. Do not simulate a live fill status ahead of execution.
- `BinarySignalProcessor` accepts only -1/0/1. OpposingSignalPolicy.CLOSE closes
  first; REVERSE requests reversal. `BinaryEntryExitSignalProcessor` accepts
  SignalPair, uses entry while flat and exit while positioned, and never
  directly reverses. Preserve the full transition matrices and paired input.
- Lock-aware behavior is opt-in. A STOP_LOSS or TAKE_PROFIT fill that flattens
  the position blocks re-entry in that direction. The first actual fill of a
  permitted opposite OPEN clears it. CLOSE and ROLL preserve it. Carry
  `respect_blocked_direction` through allocation and persisted targets.
  Recheck on each actual OPEN, including a reversal after cancellation
  of an unfilled opposite entry.
- Allocators implement `target_for(request) -> PositionTarget | None`, preserving
  signal, Contract and metadata. FixedSizeAllocator accepts a positive size,
  signal-keyed mapping or callable; missing mappings raise. Use None, not a zero
  OPEN allocation, to suppress a request.
- PortfolioWrapper transfers mandatory request intent and emits at most one
  target. It never selects the held Contract or orchestrates closes/reversals.

## Contract Portfolio policy

- Construct/share a Portfolio instance explicitly; it is not a singleton.
  Implement `process(signal)` yielding zero or more concrete targets. One input
  may change several Contracts.
- `signal_keys=None` permits dynamic membership with no completeness policy. An
  explicit collection rejects unknown signals; use a collection, not a bare str.
  Concrete Portfolios own input state, supported SignalTypes, EVENT accumulation,
  synchronization, `as_of`, duplicate/late inputs and recomputation policy.
- Portfolio chooses signal allocations and concrete Contracts, including which
  held expiries to reduce. Execution must not substitute a different expiry.
  `positions_for_contract_spec` queries filled holdings via registry membership;
  it does not reconstruct desired per-signal allocations from broker net fills.
- Use `book.positions.filled_quantity(contract)` and `book.positions.by_contract()` in
  either execution mode. They include confirmed movements during signal rolls.
  For contract execution, `for_contract_spec(key)` and `quantity_for_contract_spec(key)`
  on `book.positions` give the breakdown and signed total under one declaration.
  Route, supersede and converge targets per concrete Contract. Keep working
  orders separate from holdings.
- Optional `PortfolioStateMixin` exposes explicit `load_state/save_state` under
  `portfolio_key`, defaulting to Book. Persist normalized recovery mappings,
  not raw Signals. Custom backends are allowed but own their lifecycle and
  have no transaction spanning their state and execution targets.
- `targetReachedEvent` follows Book accounting and forwards through Atom
  feedback/Router. It contains persisted target fields, not arbitrary metadata,
  and may repeat after recovery. Roll completion events are likewise not a
  durable queue: custom policies reconcile Book and handle callbacks idempotently.

## Execution, routing and brackets

- Stateful models validate before saving/submitting, retain the newest target
  for their identity, and derive work from Book rather than replaying intent.
  Rebind callbacks to current live Trades during recovery. Defer broker work
  until Controller finishes synchronous accounting. Recheck current ownership,
  targets and roll state before acting. Handle deferred failures explicitly.
  Attach Trade listeners with `book.bind_order_events`. Book disconnects them
  on rebind and confirmed termination. Use current state for deferred work
  when a completed order has already left Book. A recovered Flex execution
  does not emit a Trade event. Recover protection and convergence from
  reconciled Book state even when the original Trade still says Submitted.
- Use `book.orders.outstanding_adjustments` to reserve a target through
  unconfirmed cancellation and missing execution details. Fees and write
  confirmations alone do not delay convergence. Register distinct model and
  waiting roll callbacks through Controller by order ID. Controller checks
  settlement once after terminal status accounting and again after sync.
  Keep adjustment callbacks independent of Trade event subscriptions. Resume a
  roll only for the same waiting generation and participant. Protect a
  completed OPEN before acting on a pending reversal.
- Stable model names promise recovery-compatible implementation/configuration.
  Router rules are fixed, ordered, first-match; no default means fail closed.
  The same model instance may serve several rules and the default, but distinct
  instances must have distinct names. Start models once per workload generation.
- Current rules, not persisted affinity, select models. Active contract
  TARGET_ADJUSTMENT orders must still select their persisted owner. A mismatch,
  missing state, ambiguity or unroutable recovery blocks that Router locally;
  it does not cancel orders or disable Controller globally.
- Idle targets/holdings do not pin a model. Resolve every idle reassignment
  before applying any. Recovery predicates must work from Contract, quantity
  and creation time; metadata-based recovery routing is unsupported.
- SerialTargetExecutionModel permits one active adjustment per concrete conId,
  supports same-side resizing and independently converges multiple expiries.
- Build initial and restored brackets from held inputs. For `outsideRth`
  and `tif`, constructor values override global defaults and leg fallbacks,
  including explicit false. Preserve other generated fields and set the
  shared OCA identity. Round absolute prices to the Contract tick for
  initial, restored and rolled exits. Keep the unrounded basis in Book.
- BracketExecutionModel owns one signal position: OPEN uses the incoming
  Contract; CLOSE uses Book's held/pending-entry Contract; REVERSE closes that
  position completely before opening the incoming Contract under a new
  position_id. Hold `contract/protection_inputs` separately from pending
  `target_contract/target_protection_inputs`; target acceptance cannot overwrite
  a holding. Reject non-zero same-side resizing.
- After a partial protective exit, converge on the remainder saved by Book.
  Use `OrderInfo.signed_working_quantity` for exit coverage. It subtracts
  normalized executions from the working order size, including observed
  OCA reductions. A rebound Trade can lack earlier fills. Never infer a
  sibling resize from another order's execution or from status remaining.
- Give each fresh OPEN its own position ID and accepted inputs. A suppressed
  submission releases that ID and permits a retry. A confirmed zero-fill
  cancellation releases the ID and withdraws the matching decision. Preserve
  any newer target, direction block and accounting cutoff. Rebind
  working entries and retain their identity through partial fills.
- Snapshot decision metadata at signal target acceptance. Keep it in
  `target_metadata` and copy it to OPEN and CLOSE `params["metadata"]`.
  CLOSE uses the held position's validated protection inputs even when the
  accepted decision requests a reversal. Preserve its timestamp and metadata
  through the flat interval. Protective and manual exits have their own roles.
- Check `book.safety` before accepting targets, converging, installing initial
  protection or starting a roll for a pending manual close. Controller releases
  the holding after verifying cancellations and broker quantity. Keep other
  concrete expiries independent.
- Protect a full OPEN after broker completion and accounting. For a cancelled
  partial OPEN, wait for reconciliation and the saved entry basis before
  installing protection.
  Accept newer targets while the entry write is pending. Check
  `book.signal_deferred(signal_key)` before convergence, even after OPEN
  eviction. Protect the actual holding before resuming a newer target or waiting roll.
  Stop-loss is critical;
  take-profit is optional. Regular closes join the protective orders' OCA group
  so IB cancels the other exits when one fills.
  Copy both group and type from verified survivors. Reject unresolved,
  duplicate or incompatible exits before closing.
- Book saves the signed entry size, concrete Contract and weighted price in
  ProtectionState with the final normalized OPEN fill. Registering the initial
  stop sets stop_installed in the same operation.
  A confirmed initial rejection requires durable review, even under ignore.
  Keep registration evidence and distinguish later loss of a working stop.
  Clear entry facts on flat, reversal and reset. Never infer first installation
  from missing orders.
- Built-in legs use the saved entry, held size and validated protection inputs
  for live completion and recovery. Require real Contract ticks for recovery.
  Custom legs
  that override Trade extraction or calling receive the resident IB Trade.
  Its status can lag Book. Reject the operation if their Trade is unavailable.
  Reuse a compatible take-profit's
  OCA group and type. Never invent fills or use a newer target's inputs.
- After initial installation, `controller.missing_brackets` defaults to
  `ignore`. Only `restore` replaces lost configured legs. Leave compatible
  survivors in their OCA group. Confirm the stop and holding before adding
  a take-profit. Use the held inputs and original entry price, then translate
  absolute prices once by the cumulative roll spread. A fresh trail loses
  its broker-maintained level. Restart adjustments in their initial form.
  A failed required stop fails reconciliation. Keep a working stop if the
  optional leg fails. Retain rejected replacements for offline review.
- An emergency close under `remove` reserves the holding until flat. Its
  final fill clears the target and protection without blocking a direction.
  A winning protective exit retains its direction block. An incomplete
  emergency close fails reconciliation and requires review.
- Order options follow built-in fallback < global defaults < model constructor.
  StandardOrderRole values are conventions; custom strings remain valid.

## Futures rolling

- Controller owns discovery and recovery coordination. One configured
  FutureRollExecutor family owns durable sequencing; contract and signal
  families cannot mix. Preserve mode/executor name while a roll is incomplete.
  Reserve both contract endpoints through BLOCKED. Only COMPLETE releases
  them for independent target adjustments.
- Defer discovery on a cached endpoint mismatch until reconciliation succeeds.
  Keep callbacks and the workload generation active while adjustments settle.
  Only lifecycle suspension invalidates them.
- Default PastToActiveRollPolicy rolls only selector `past_contracts` into ACTIVE,
  retaining NEXT and later eligible expiries. Custom FutureRollPolicy selects
  triggers and same-series destinations from a date-refreshed selector.
  Stable RollDecision occurrence labels prevent repeated fixed-schedule rolls.
  Custom schedulers may call `controller.future_roller.roll()`.
- Bracket models default to `auto_roll_futures=True`; False is the per-signal
  opt-out. Runtime publishes the declarations to Controller after composition.
  Filter holdings using `Controller.future_roll_policies` before applying any
  trigger or destination policy. SignalModels do not declare this policy.
- Contract rolls wait for endpoint adjustments and save repeat-safe target
  transfers: old target zero, destination target plus old target. Newer explicit
  targets take precedence; serial convergence resumes after completion.
- Only the live signal executor that requested a submission checkpoint
  may send the BAG after acknowledgement. Recheck connection generation,
  reset, safety and holdings. Losing the continuation before registration
  requires review. Never retry by matching spread size or broker net.
- Wait for all participating adjustments. Verify the initial stop on the
  old Contract after a waiting OPEN. Wait for PendingSubmit exits to receive
  broker acknowledgement. Refresh all holdings together and
  block replaced positions. Submit one BAG for the signed sum of eligible
  quantities. A zero net needs one quote unless every signal is flat.
  Compare both endpoints including unrelated and opted-out holders.
- Before cancellation save each old exit ID, already accounted quantity
  and intended replacement terms. A partial exit can roll its remainder.
  Wait for a sibling resize or cancellation when its size still disagrees.
  Confirm the group checkpoint before cancelling. A new execution after
  that checkpoint blocks the transfer.
  Keep the writer guard across reconnects. Resume cancellation from current
  evidence after confirmation. Retain outstanding exits of a participant
  that closed while waiting only for cancellation. Never restore or copy them.
  Block on unverified broker orders on either expiry.
  Compare fresh quantities on both expiries. Restore the original terms only
  after a verified zero-fill BAG rejection and fresh comparison. Block for
  review after restoration.
- Keep one BAG ID, spread and
  pair of signed movements on RollState across every transfer. Follow the
  [BAG accounting rules](../../AGENTS.md#book-controller-and-recovery-safety).
  Use Controller's adjustment callback for the BAG. Keep ROLL_ORDER_ACTIVE
  through the execution to status interval, even when both movements balance.
  Preserve movements on BLOCKED. Use the cursor only to transfer each
  logical holding. Never re-net a partial group.
- Keep roll bracket construction and verification in `_roll_brackets.py`.
  Pass current evidence into these functions. Only the executor reads Book,
  binds listeners and acts on a request to cancel a sibling or block a roll.
  Recheck the broker generation, roll generation and phase after every
  cancellation or submission before continuing or starting a timeout.
- Keep original terms, outstanding IDs, fresh OCA group and replacement IDs
  per signal in RollState. Bind PendingCancel without resending.
- Save old exit terms before cancellation and remove outstanding IDs only with
  confirmed cancellations. Rebind the recorded replacement before continuing.
  Release temporary state with final target transfers and retain schedule markers.
- Add the signed spread once to absolute exit prices, including fixed
  stop prices, triggers and any explicit trailing stop level. Keep distances
  and offsets unchanged, including TRAIL `auxPrice`.
  Use only applicable prices. Zero and negative levels are valid. A TRAIL
  can expose a distance without its moving level. Preserve an explicit
  level when available. Derive a FIX PEGGED trail from the saved adjusted
  amount or its original inputs before cancelling.
- Book transfers the position and adds the signed spread to
  `ProtectionState.price_adjustment` once. Preserve the original entry facts.
  Move a matching nonzero target on the old Contract with its holding.
  Keep flat, opposite and separately directed targets unchanged.
  A legacy position without a verified basis retains an unknown adjustment.
- For established holdings, confirm old cancellations before transferring
  the logical holding. After the batch checkpoint, send captured exits
  consecutively in one turn, stop first per signal, with default transmit.
  Verify identity, acknowledgement, side and working size. Use the saved
  placement options for the new orders. The wrapper can retain local TIF,
  outsideRth, OCA and adjustment settings on acknowledgement. Comparing
  them with our request cannot prove acceptance of those settings.
  Cancel a live sibling on full execution, then wait for terminal accounting
  and confirmed cancellation. Recheck both expiries before release.
  A lone take-profit gets a fresh OCA group. With neither exit, transfer
  the holding alone. Controller applies policy after group completion.

- Treat a proven rejection of a copied exit without fills as a missing leg.
  Wait for pending outcomes. Block ambiguous submissions, old exits that
  fill during cancellation and partial destination exits during transfer.
  Preserve the target and remaining order for review. A verified full
  destination exit retains the ordinary protective direction block.

## Market data, persistence and timeouts

- BarAggregator matches futures closes at the last accepted source date.
  Keep group labels and the delivery cursor separate. Detach shared bars
  before adjustment and resume strictly after the matched cutoff.
- FuturesPandasAggregator maintains/saves complete futures dataframe history;
  HistoricalDataStreamer reads its saved endpoint to shorten backfills. They
  share runtime-default market stores by bar size, data type and RTH policy.
  `datastore=False` disables only streamer lookup; the aggregator requires storage.
- In the historical bar experiment validate only the newest completed bar.
  Require finite OHLC and, for TRADES, average. Log all invalid fields at
  INFO and skip that update. Advance the cursor even on rejection. Emit the
  next valid snapshot unchanged. Earlier rejected bars can appear in later
  calculations and storage. Keep the forming bar out and leave IB history intact.
- Initial historical requests intentionally use `timeout=0`: a long backfill
  alone is not grounds for cancellation/restart. Keep subsequent stale-update
  monitoring separate.
- `PandasSignalModel.persistence` accepts False (the default), True (runtime
  storage defaults), or a custom non-blocking SignalFramePersistence. Each
  model owns its persistence state. Queue acceptance precedes Signal emission
  to attach a reference, but enqueue failure never suppresses the Signal.
  Direct `create_signal()` calls do not save.
- Audit symbols are `{signal_key}_{ACTIVE.localSymbol}_{run_started_at}`.
  ACTIVE determines the generation. Supply frames in increasing index order.
  A change of ACTIVE starts a full write even if the frame ends earlier.
  Append only rows newer than the last accepted index. Update the generation
  and index only after queue acceptance. Failed calculations, rejected writes
  and repeated or older frames leave the current generation unchanged.
  A supervised restart continues the run. A new process starts a new run.
- Audit metadata records signal, run start and ACTIVE Contract. Futures history
  may be back-adjusted without downstream notification; append-only storage is
  not a record of every historical revision.
- EventTimeout is user-owned, rearms on new events and survives workload restart.
  Positive intervals require a running loop; owners cancel at lifetime end.
  MarketDataTimeout.from_atom is created in onStart or later; it adds sessions
  and supervisor policy. Runtime cancels market-data monitors on workload stop.
  Closed markets restart the deadline at next open; restart-triggered monitors
  remain disarmed even if another transition caused the request to be rejected.
  Open but non-liquid sessions still require fresh data; liquidity is not the
  market-open test.

## Extension checks

Follow the [offline testing policy and validation commands](../../AGENTS.md#validation).
Use the shared runtime fixtures and test public exports.
Cover changed transition matrices, message/connection validation, allocation,
target supersession, order ownership, duplicate fills/callbacks, orderId/permId
rebinding, position attribution, OCA, partial/full fills, offline recovery,
rolling and ACTIVE/NEXT audit boundaries.
See [recovery coverage](../../docs/recovery-verification.md#recovery-coverage)
for broker events, delayed confirmations and restarts.
