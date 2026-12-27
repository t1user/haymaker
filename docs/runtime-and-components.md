# Runtime and component contracts

Use the [composition guide](source/execution.rst) for message semantics,
constructor choices and supported behavior. These rules describe what must
survive changes to the runtime or a component.

## Workload lifetime

The CLI handles [account actions](order-recovery.md#reset) before building a
strategy. `--reset` exits after liquidation and verification. `--zero` first
checks the account and archives the configured accounting stores.

For trading, the CLI imports the strategy after installing services.
Import constructs the graph once. `App` runs the supervisor on the active
asyncio loop. A reconnect can start the same graph again, with new broker
handles. Rebind handles before reusing them across workloads.

- Linux, one user strategy module and one `RuntimeContext` per process are the
  supported live lifecycle. Process registries such as `Streamer.instances`
  are not reset for same-process application reuse.
- `LiveRuntime` builds services and installs a ready, passive RuntimeContext
  before importing the strategy. Runtime does not inspect module data.
  `run_started_at` stays fixed. `workload_generation` increments before each
  supervised workload. Capture it before queuing bars and discard stale
  work after a restart. Keep generic startup data independent of it.
- After suspension or an abort, refuse strategy targets before changing Book
  or placing an order. Keep accounting active. An explicit successful sync
  for the current connection resumes submissions. Allow reconciliation to
  restore brackets on existing holdings and complete pending rolls.
- `ConnectionSupervisor` owns IB socket recovery for live and dataloader runs,
  not gateway process management. Route restart requests through it. An outage
  alone is not unsafe trading state. Disable trading for failed recovery or
  confirmed unreconciled order/position safety problems.
- CLI owns logging setup/shutdown. Each destination has its own queue/listener.
  Messaging handlers are optional configuration, not runtime dependencies.
- First SIGTERM requests graceful supervisor stop. A second may terminate
  stuck cleanup. Keep shutdown changes narrow and drain critical queues with
  bounded waits rather than introducing a broader lifecycle framework.

See [supervisor transitions](supervisor.md) for cancellation and race priority.
Verify with `tests/test_supervisor.py` and `tests/test_controller.py`.

## Qualification and selection

- Contract specifications are registered at component construction. Runtime
  initializes Contract details/selectors before Controller reconciliation.
  Streamers start afterward. Rebuild selectors using one naive UTC timestamp
  per workload. On a new UTC date the registry refreshes the selector
  for new queries, order submissions and discovery. Keep a streamer's
  subscribed contract, aggregator data and ACTIVE audit reference
  unchanged until the next workload. Register futures wrappers before
  selector construction. Use the same wrappers and role for history
  requests and price stitching.
- `Atom.contract` resolves `which_contract`. `contract_spec` returns a
  copy of the declaration. Accessing `contract_selector` raises until both
  Contract registration and selector initialization are available.
- Registry identity is derived from the snapshotted user Contract declaration.
  Qualified members map explicitly to that contract_spec. Overlapping qualification
  results from different declarations must fail atomically, never be guessed
  from symbol fields.
- ACTIVE is the market-data/roll reference, NEXT an early-entry candidate.
  `which_contract` does not redefine ACTIVE. Full-chain membership is public.
  Explicit `nth_contract(n)` raises out of range, while NEXT retains its
  intentional last-available fallback. A qualified user-managed expiry can
  outlive its eligibility. Startup logging skips selectors with no ACTIVE
  member. Exact contract lookup still works.

Check `tests/test_contract_registry.py`, `tests/test_contract_selector.py`,
`tests/test_stitcher.py` and `tests/test_dataframe_aggregators.py`.
Changing the selected Contract can invalidate cached bars. It cannot change
a held position. See [roll sequencing](futures-rolling.md).

## Architecture and Atom contracts

- Built-in trading components live only in `haymaker.components`. Execution,
  routing, bracket legs and roll executors are under `components.execution`.
  Atom/Pipe, Runtime, Book, Controller, Trader, storage and contract management
  remain outside. Do not add compatibility modules, aliases or dual schemas.
- `Atom` is an arbitrary-message composition primitive. Base `onData` raises.
  Subclasses emit explicitly. Synchronous `onStart(data, source)` propagates
  arbitrary startup data without automatic mutation or reserved fields.
  Preserve `onFeedback` and reverse feedback connections.
- `connect` validates every target before wiring any. `validate_source` must
  raise for missing upstream capabilities. Message-value validation belongs in
  `onData`. Use real classes/protocols, not class-name checks. Do not add
  `input_type`/`output_type`, graph-wide type negotiation or emission detection.
- Fan-out shares one object reference. Mutating branches must copy explicitly.
  Do not add blanket deep copies of dataframes or broker objects.
- Dataclass Atoms require `@dataclass(eq=False)` at every decorated inheritance
  level to retain node identity equality.
- Reuse `haymaker.validators` for primitive normalization. Keep domain-specific
  checks with their owning component.

## Message ownership

Preserve the [trading message contracts](source/execution.rst#trading-messages).
Messages are frozen, keyword-only and intentionally unhashable. Validate
finite numbers and aware timestamps at their boundaries. Copy only the
top-level metadata mapping. Preserve `as_of` separately from `created_at`
because an IB bar label can precede its completion.

SignalModel owns envelope construction. Changes to calculations must preserve
the [signal hooks](source/components.rst#signals-and-allocation), including
value validation, Contract selection and the pandas final-row conversion.
Emit `contract_spec` by default in automatic operation. User-managed
strategies can select another qualified member with `select_signal_contract`.
Keep the concrete audit reference separate. See `tests/test_base.py`,
`tests/test_signal_models.py` and `tests/test_signal_processors.py`.

## Signal execution processing and allocation

- Processors use `Book.signal_direction(signal_key)`. Intent validation uses
  the same signed quantity. During adjustments, deferred callbacks and signal
  rolls, use the accepted target including zero. Otherwise use effective
  quantity so a suppressed submission can retry. A stored target alone
  reserves nothing. Suppress duplicates before allocation.
- During a long to short reversal, STATE zero cancels the pending short
  even while the working close offsets the long. EVENT zero is ignored.
  Test working orders and deferred callbacks with normal broker ordering.
- `BinarySignalProcessor` accepts only -1/0/1. OpposingSignalPolicy.CLOSE closes
  first. REVERSE requests reversal. `BinaryEntryExitSignalProcessor` accepts
  SignalPair, uses entry while flat and exit while positioned, and never
  directly reverses. Preserve the full transition matrices and paired input.
- Lock-aware behavior is opt-in. A STOP_LOSS or TAKE_PROFIT fill that flattens
  the position blocks re-entry in that direction. The first actual fill of a
  permitted opposite OPEN clears it. CLOSE and ROLL preserve it. Carry
  `respect_blocked_direction` through allocation and persisted targets.
  Recheck on each actual OPEN, including a reversal after cancellation
  of an unfilled opposite entry.

Check the [allocator contract](source/execution.rst#portfolio-boundaries).
A suppressed request must not become a zero OPEN. Retain the request's
identity, metadata, Contract, intent and direction policy through the wrapper.

## Contract Portfolio policy

Share a Portfolio explicitly. Never turn PortfolioWrapper into a shared
Portfolio or move allocation into execution. Preserve membership validation,
SignalType restrictions and explicit policy ownership of synchronization,
lateness, duplicates, EVENT accumulation, `as_of` and recomputation. Check
`tests/test_portfolio.py` and the [persistence boundary](source/storage.rst#custom-portfolio-recovery).

- Combine signal contributions per registered declaration in automatic
  execution and per qualified member with user-managed expiries.
  `positions_for_contract_spec` queries filled holdings via registry membership.
  It does not reconstruct desired per-signal allocations from broker net fills.
- Use `book.positions.filled_quantity(contract)` and `book.positions.by_contract()` in
  either execution mode. They include confirmed movements during signal rolls.
  For contract execution, `for_contract_spec(key)` and `quantity_for_contract_spec(key)`
  on `book.positions` give the breakdown and signed total under one declaration.
  Keep working orders separate from holdings.

## Execution and routing

Construction registers `ExecutionMode.SIGNAL` or `ExecutionMode.CONTRACT`
through the base initializer. Controller enforces one mode even without rolls.
Acceptance, convergence and notification are separate. A model can receive
another decision while the previous order settles. Feedback may repeat after
restart. Contract execution reconstructs only persisted target fields.
Signal execution also includes saved decision metadata. Recover from Book
even if a completion event was missed.

- Stateful models validate before saving/submitting, retain the newest target
  for their identity, and derive work from Book rather than replaying intent.
  Rebind callbacks to current live Trades during recovery. Defer broker work
  until Controller finishes synchronous accounting. Recheck current ownership,
  targets and roll state before acting. Handle deferred failures explicitly.
  Attach Trade listeners with `book.bind_order_events`. Book disconnects them
  on rebind and confirmed termination. Use current state for deferred work
  when a completed order has already left Book. A recovered Flex execution
  does not emit a Trade event. Recover entry brackets and resume convergence from
  reconciled Book state even when the original Trade still says Submitted.
- Use `book.orders.outstanding_adjustments` to reserve a target through
  unconfirmed cancellation and missing execution details. Fees and write
  confirmations alone do not delay convergence. Register distinct model and
  waiting roll callbacks through Controller by order ID. Controller checks
  settlement once after terminal status accounting and again after sync.
  Keep adjustment callbacks independent of Trade event subscriptions. Resume a
  roll only for the same waiting generation and participant. Install brackets
  for a completed OPEN before acting on a pending reversal.
- Preserve recovery semantics when reusing a model name.
  Apply fixed Router rules in order. With no match or default, fail closed.
  The same model instance may serve several rules and the default, but distinct
  instances must have distinct names. Start models once per workload generation.
- Current rules select models. Active contract
  TARGET_ADJUSTMENT orders must still select their persisted owner. A mismatch,
  missing state, ambiguity or unroutable recovery blocks that Router locally.
  It does not cancel orders or disable Controller globally.
- Idle targets/holdings do not pin a model. Resolve every idle reassignment
  before applying any. Recovery predicates must work from Contract, quantity
  and creation time. Metadata-based recovery routing is unsupported.
- Use `book.validate_target_contract` before acceptance. Use the same
  address for routing, supersession, adjustment ownership, recovery,
  verification and completion feedback. `book.orders.adjustments_for_target`
  reserves the whole `contract_spec_key` in automatic operation and the
  exact `conId` otherwise. Do not bind a shared model to one specification.
- `SerialTargetExecutionModel` resolves increases with its own `which_contract`.
  In automatic operation reduce the earliest holding first and flatten before
  reversing. Recompute after each order. An accepted target can change
  during an adjustment or a roll. See [execution](source/execution.rst#execution-and-routing).
- Target verification waits for OPEN/CLOSE/TARGET_ADJUSTMENT and pending roll
  work. Standing STOP_LOSS/TAKE_PROFIT orders do not delay verification.
  Abandon superseded checks.

Exercise `tests/test_execution_models.py` and both execution end-to-end
suites. Verify the next order after supersession, rebind or recovery.

## Signal positions and brackets

Controller calls the registered model after [position comparison](order-recovery.md#sync-order).
A target expresses a new decision. Using its inputs to replace an older
position's stop could change risk before a reversal has even closed.

- `BracketExecutionModel` owns one signal position. Resolve OPEN at submission
  using the model's role or the user-managed qualified member. CLOSE uses
  Book's held Contract. REVERSE closes completely before opening under a new
  `position_id`. Hold `contract/protection_inputs` separately from pending
  `target_contract/target_protection_inputs`. Target acceptance cannot overwrite
  a holding. Reject non-zero same-side resizing.
- After a partial bracket fill, converge on the remainder saved by Book.
  Use `OrderInfo.signed_working_quantity` for bracket coverage. It subtracts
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
  CLOSE uses the held position's validated bracket inputs even when the
  accepted decision requests a reversal. Preserve its timestamp and metadata
  through the flat interval. Brackets and manual closes use their own roles.
- Check `book.safety` before accepting targets, converging, installing entry
  brackets or starting a roll for a pending manual close. Controller releases
  the holding after verifying cancellations and broker quantity. Respect
  the same target reservation during a manual close.
- On a partial bracket fill, reduce a satisfied target with its holding
  in the fill operation. Preserve other decisions and skip brackets captured
  by unfinished rolls. A bracket fill that flattens the position clears the target and
  blocks re-entry in that direction.
- Reserve a cancelled partial signal OPEN until immediate reconciliation
  verifies its executions and fresh broker net. Save `partial_entry_finalized`
  with the held entry basis. Apply the [cancellation rule](order-recovery.md#callback-order).
  Match `params["target_created_at"]` at full precision. Save signal and contract
  target times as ISO strings because BSON dates truncate microseconds. A pending fee
  can keep the finalized order resident after its position closes.

### First installation

A saved basis survives entry retirement. The registration write distinguishes
a missed first installation from a later loss of a bracket. Neither the
write nor a local submission confirms broker acceptance.

- Install brackets for a full OPEN after broker completion and accounting.
  For a cancelled partial OPEN, wait for reconciliation and the saved entry
  basis before installing the brackets.
  Accept newer targets while the entry write is pending. Check
  `book.signal_deferred(signal_key)` before convergence, even after OPEN
  eviction. Install brackets for the actual holding before resuming a newer target or
  waiting roll.
  The stop-loss is required. The take-profit is optional. Regular closes join
  the brackets' OCA group, so IB cancels the remaining orders in the group
  when an order fills.
  Copy both group and type from verified survivors. Reject unresolved,
  duplicate or incompatible brackets before closing.
- Book saves the signed entry size, concrete Contract and weighted price in
  ProtectionState with the final normalized OPEN fill. Registering the initial
  stop sets stop_installed in the same operation.
  A confirmed initial rejection requires durable review, even under ignore.
  Keep registration evidence and distinguish later loss of a working stop.
  Clear entry facts on flat, reversal and reset. Never infer first installation
  from missing orders.
- Built-in legs use the saved entry, held size and validated bracket inputs
  for live completion and recovery. Require real Contract ticks for recovery.
  Custom legs that override Trade extraction or calling receive the
  resident IB Trade.
  Its status can lag Book. Reject the operation if their Trade is unavailable.
  Reuse a compatible take-profit's OCA group and type. Never invent fills
  or use a newer target's inputs.

### Established positions

- Build initial and restored brackets from held inputs. For `outsideRth`
  and `tif`, constructor values override global defaults and leg fallbacks,
  including explicit false. Preserve other generated fields and set the
  shared OCA identity. Use `round_tick` for known absolute levels. Keep the
  unrounded entry basis in Book. Preserve custom fields on a fresh leg.
  Check a surviving take-profit against the submitted `exit_options`.
  Without saved options only a limit take-profit can pass this check.
- After initial installation, `controller.missing_brackets` defaults to
  `ignore`. Only `restore` replaces lost configured legs. Leave compatible
  survivors in their OCA group. Confirm the stop and holding before adding
  a take-profit. Use the held inputs and original entry price, then translate
  absolute prices once by the cumulative roll spread. A fresh trail loses
  its broker-maintained level. Restart adjustments in their initial form.
  A failed required stop fails reconciliation. Keep a working stop if the
  optional leg fails.
- `OrderInfo.rejected_take_profit_restoration` identifies a terminal,
  zero-fill rejection of an optional policy replacement. Recheck the
  rejection code, role, position ID, discrepancy and execution evidence,
  including unmatched commissions. `_incomplete_reason()` keeps the review
  record resident. Restoration uses it to suppress retries on that position
  across restarts and rolls. `unsettled_brackets()` excludes it while the
  evidence remains clear, so a close or roll uses only the surviving brackets.
  The retained rejection alone does not require the old expiry to remain
  qualified at startup.
  An uncertain cancellation or rejected required stop still blocks work.
- An emergency close under `remove` reserves the holding until flat. Its
  final fill clears the target and saved bracket inputs without blocking a direction.
  A winning bracket retains its direction block. An incomplete
  emergency close fails reconciliation and requires review.
- Order options follow built-in fallback < global defaults < model constructor.
  StandardOrderRole values are conventions. Custom strings remain valid.

For operator actions see [missing brackets](source/execution.rst#initial-and-missing-brackets).
Verify with `tests/test_bracket_recovery.py` and `tests/test_bracket_execution.py`.
During an unfinished roll use [the captured brackets](futures-rolling.md#bracket-transfer).

## Market data, persistence and timeouts

- BarAggregator matches futures closes at the last accepted source date.
  Keep group labels and the delivery cursor separate. Detach shared bars
  before adjustment and resume strictly after the matched cutoff.
- FuturesPandasAggregator maintains/saves complete futures dataframe history.
  HistoricalDataStreamer reads its saved endpoint to shorten backfills. They
  share runtime-default market stores by bar size, data type and RTH policy.
  `datastore=False` disables only streamer lookup. The aggregator requires storage.
- Validate only the newest completed historical bar.
  Require finite OHLC and, for TRADES, average. Log all invalid fields at
  INFO and skip that update. Advance the cursor even on rejection. Emit the
  next valid snapshot unchanged. Earlier rejected bars can appear in later
  calculations and storage. Keep the forming bar out and leave IB history intact.
- Use `timeout=0` for initial historical requests so a long backfill alone
  cannot trigger a cancellation or restart. Keep subsequent stale-update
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
  may be back-adjusted without downstream notification. Append-only storage is
  not a record of every historical revision.
- EventTimeout is user-owned, rearms on new events and survives workload restart.
  Positive intervals require a running loop. Owners cancel at lifetime end.
  MarketDataTimeout.from_atom is created in onStart or later. It adds sessions
  and supervisor policy. Runtime cancels market-data monitors on workload stop.
  Closed markets restart the deadline at next open. Restart-triggered monitors
  remain disarmed even if another transition caused the request to be rejected.
  Open but non-liquid sessions still require fresh data. Liquidity is not the
  market-open test.

Check the streamer, aggregator, dataframe aggregator, signal model and timeout
suites. In particular compare the last accepted timestamp with the next
emission across a workload change.

## Storage and configuration

- `AsyncDataStore` operations are awaited. Successful mutation return means
  backend completion. `QueuedDataSink.enqueue_*` means queue acceptance only.
  Awaited mutations finish an already-started database call before propagating
  cancellation.
- Propagate failures and drain timeouts for DRAIN. DISCARD is best effort.
  Book and default Signal dataframe persistence drain. Other queued Arctic
  sinks default to DISCARD. Final queue shutdown is bounded and belongs to
  process shutdown. Do not drain on an ordinary supervisor reconnect.
- Injected stores are fully configured. Naming is chosen at construction and
  is not replaced afterward. `RuntimeContext.frame_store_provider` supports
  custom strategy-owned stores. Default component choices are documented in
  the [storage guide](source/storage.rst).
- CLI loads configuration once. Owning subsystems construct themselves from
  their mappings. Keep account actions out of persistent settings.
  Logging and dataloader `download` remain subsystem groups.
- Live storage has `base_directory`, `mongodb.client`, `mongodb.database`.
  The [dataloader guide](dataloader.md) owns its narrower schema.
  Default live libraries belong
  under `market_data_store.library` and `signal_persistence.library`. Custom
  libraries belong to strategy composition, save frequency to the consumer.
- Bundled profiles enumerate supported settings, pin effective defaults and
  include concise inline comments. Use environment variables to select profile
  files. Keep individual settings out of the environment. Strategy parameters stay in user Python.

Verify awaited cancellation and shutdown with `tests/test_async_wrappers.py`.
See [accounting writes](order-recovery.md#writing-and-retiring-orders) for
the stricter Book confirmation requirements.
