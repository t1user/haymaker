# Working in Haymaker

Haymaker is an event-driven Interactive Brokers framework built on `ib_insync`,
with a historical dataloader and separate dataframe research tools. Live order
execution, reconciliation and futures rolling are high-risk code.

Use the [terminology reference](docs/source/terminology.rst) for domain names; new synonyms require an explicit decision and coordinated updates.

## Workflow and scope

- Explain your understanding before editing; make a short plan for non-trivial
  work. Reviews and discussions are read-only unless changes are requested.
- Prefer minimal, explicit changes and short functions. Preserve unrelated
  work. Ask before architecture changes or adding dependencies; explain the
  tradeoffs.
- Update relevant user and agent documentation when behavior, architecture,
  setup or conventions change. Document current contracts, not implementation
  history or historical test counts.
- Keep shared rules here and subsystem rules in the owning scoped guide; link
  instead of repeating them. Machine paths, launch profiles and account/port
  preferences belong in the user's strategy project's `AGENTS.md`.
- Use type hints, `pathlib`, pytest and Black. New public APIs need usage-focused,
  Google-style, Sphinx-compatible docstrings; internal documentation should
  explain ownership, ordering and non-obvious invariants.
- Direct event callbacks use camelCase matching the event name
  (`orderStatusEvent -> onOrderStatusEvent`). The IB `errorEvent` callback is
  `onErrEvent`, since many messages are informational. Helpers, internal hooks
  and injected callbacks use snake_case.
- Operational logs use the word `error` only for genuine failures needing
  attention. Routine recovered outages must not leak exception names such as
  `TimeoutError` into lifecycle messages.
- Commit only with explicit instruction or when recording the plan before
  implementation as described below. Append `[llm]` to commit messages.
  Never push. Before committing, run pytest and mypy successfully and ensure
  secrets are ignored. Do not modify `.env` or credential files.
- Explain deletions. Do not execute database migrations or change production
  configuration as part of implementation.

## Implementation plans

- Give each multi-stage implementation plan its own directory directly
  under `docs/agents/plans/`. Routine task planning does not require a saved plan.
- Split each plan into ordered stages. Save each stage in a separate numbered
  Markdown file, such as `stage-01-order-identity.md`. Apart from `overview.md`,
  each file in the directory represents one stage. Each stage represents
  one logical commit.
- Plans record design decisions and implementation work. Keep authoritative
  project documentation and applicable `AGENTS.md` files current separately.
- When creating a new directory start the name with a consequitive number 
  following the last number already used in that directory

### Access and scope

- Exclude `docs/agents/plans/` from general repository searches. Do not
  browse, read, search or reference it without explicit user instruction,
  except for the design history questions described below.
- When the user identifies a plan or one of its stages, limit access to that
  plan's directory. References to other plans do not grant access to them.
- When the user asks what past decisions led to a particular design, you
  may read and cite the relevant historical plan even if the user did not
  name it. If needed, inspect plan directory names to identify it. If the
  choice is ambiguous, ask the user before opening any plan.
- When preparing, reviewing or implementing a plan, read all its stages to
  understand the design, dependencies and sequence. Implement only the
  stages the user requests.
- Apart from authoring or revising `overview.md`, use it only for an explicitly
  requested [review of the plan's implementation](#reviewing-plan-implementation).

### Plan overview

- When creating a plan, write `overview.md` for an independent reviewer.
  Aim for 200 words or fewer. Use three short sections and leave stage
  summaries and implementation steps in the stage files.
  - **Objectives** describe the problem and what should change for users
    or the system.
  - **Limits** identify what must stay unchanged, which constraints apply
    and what the plan excludes.
  - **Acceptance checks** give an observable result for each objective and
    a way to verify it. Include checks for behavior that must be preserved.
- After plan approval, revise the overview only if the user explicitly
  approves a change to the objectives, limits or acceptance checks.
  Keep implementation progress and actual results out of the overview.

### Creating and maintaining plans

- In each stage file, document the agreed design, scope, dependencies,
  implementation requirements and validation criteria. Give the stage
  enough context for execution in a separate session.
- Revise drafts as the user makes decisions. Distinguish agreed decisions
  from proposals and open questions.
- A request to implement a plan or one of its stages authorizes an initial
  commit if the plan has uncommitted changes. Before making implementation
  edits, commit only the plan files. Follow the commit rules under Workflow
  and scope.
- During implementation, follow the approved design. Discuss material
  deviations with the user and obtain agreement before implementing them.
- As you implement agreed changes, update all affected stage files, including
  earlier and later stages, to reflect the revised design and actual code.
  Record significant changes and their rationale. Leave unrelated stages
  untouched.
- End each stage with one commit after the required checks pass and before
  starting the next stage. Follow the commit rules under Workflow and scope.
  Explicit authorization to commit each stage covers all requested stages.
  Without commit authorization, leave the stage uncommitted for review.

### Reviewing plan implementation

- When the user asks you to review the implementation of a plan, read
  `overview.md` first if present, then read all stages.
- Check the code and tests against the plan's objectives, limits and stage
  requirements. Flag any objective the staged work left unmet.
- For each acceptance check, report whether it passed, failed or remains
  unverified. Cite the evidence or explain what is missing.

### Historical plans

- Completed or superseded plans are immutable. Never modify, rename or
  delete their files or directories. Create a new plan for subsequent
  design changes.
- Historical plans never override current user requirements, repository
  instructions, architecture documentation or the implementation.

## Where to look

- For strategy composition or component changes, read
  [components guidance](haymaker/components/AGENTS.md), including when helping
  with a user strategy outside that package. Also read that strategy project's
  own guidance for its configuration, data locations and operational choices.
- Read the scoped guidance before work in
  [supervisor](haymaker/supervisor/AGENTS.md),
  [dataloader](haymaker/dataloader/AGENTS.md), or
  [research](haymaker/research/AGENTS.md).
- [Codebase map](docs/codebase-map.md): module ownership and runtime flow.
- [Execution guide](docs/source/execution.rst): public composition and recovery
  examples; [storage guide](docs/source/storage.rst): defaults and advanced
  persistence configuration; [configuration guide](docs/source/configuration.rst):
  profiles and CLI overrides.
- Read [log-review guidance](docs/log-review-guidance.md) before reviewing logs;
  apply its general evidence discipline without expanding the requested scope.
- Dashboard is experimental and should not be inspected.
- Exclude the event-driven backtester from all work, including planning,
  reviews, implementation and validation. Do not inspect, modify or rely on
  its code, tests or documentation.

## Validation

Run tests offline by default. Ordinary tests and CI must never connect to
IB Gateway or Trader Workstation (TWS), including local and paper sessions.
Use synthetic data, the installed library without a socket and relevant
recorded observations. A simulation shows how Haymaker responds. It cannot
establish what IB sends.

If a connection would materially help resolve an open question, explain to
the operator what offline evidence leaves unanswered, the smallest useful
experiment and possible effects on the session or account. Wait for explicit
agreement on whether to proceed, who runs it, the intended session and the
permitted actions. A running Gateway, a port, a test marker or previous
access grants no permission. Permission to observe excludes placing, changing
or cancelling orders, changing settings and interrupting another client.

Keep connected investigations separate from routine tests. Record only the
relevant observations, remove account identifiers and secrets, and reproduce
the result offline when practical. Identify any remaining uncertainty.

Use the project interpreter, `.venv/bin/python`. Run the narrowest meaningful
tests first; for broad Python changes run the full suite. Report failing checks
and distinguish pre-existing failures from regressions.

```bash
.venv/bin/python -m pytest
.venv/bin/python -m mypy haymaker
.venv/bin/python -m black --check --fast --target-version py312 <changed-python-paths>
.venv/bin/python -m sphinx -n -W --keep-going -b html docs/source /tmp/haymaker-docs
```

- Sphinx reference checks need external inventories; do not suppress missing
  references to get a clean result.
- Use `tests/runtime_helpers.py` and `atom_runtime` / `atom_runtime_factory`
  for IB, Book, registry, Controller, restart callbacks and storage dependencies.
  Do not scatter ad hoc Atom runtime monkeypatches.
- Avoid importing `haymaker.app` in focused tests unless testing that entrypoint.
  Prefer lower-level components to avoid logging/runtime side effects.
- See [recovery verification](docs/recovery-verification.md) for the bounded
  restore tests and the opt-in benchmark. Use synthetic data in the disposable
  server only. See the execution guide for cutover and rollback checks.
- See [recovery coverage](docs/recovery-verification.md#recovery-coverage)
  for offline wrapper comparisons, simulated broker events and incomplete
  history. Test durable recovery without replaying transient callbacks.

## Architecture and Atom contracts

- Built-in trading components live only in `haymaker.components`; execution,
  routing, bracket legs and roll executors are under `components.execution`.
  Atom/Pipe, Runtime, Book, Controller, Trader, storage and contract management
  remain outside. Do not add compatibility modules, aliases or dual schemas.
- `Atom` is an arbitrary-message composition primitive. Base `onData` raises;
  subclasses emit explicitly. Synchronous `onStart(data, source)` propagates
  arbitrary startup data without automatic mutation or reserved fields.
  Preserve `onFeedback` and reverse feedback connections.
- `connect` validates every target before wiring any. `validate_source` must
  raise for missing upstream capabilities; message-value validation belongs in
  `onData`. Use real classes/protocols, not class-name checks. Do not add
  `input_type`/`output_type`, graph-wide type negotiation or emission detection.
- Fan-out shares one object reference. Mutating branches must copy explicitly;
  do not add blanket deep copies of dataframes or broker objects.
- Dataclass Atoms require `@dataclass(eq=False)` at every decorated inheritance
  level to retain node identity equality.
- Reuse `haymaker.validators` for primitive normalization; keep domain-specific
  checks with their owning component.

## Runtime and contract ownership

- Linux, one user strategy module and one `RuntimeContext` per process are the
  supported live lifecycle. Process registries such as `Streamer.instances`
  are not reset for same-process application reuse.
- `LiveRuntime` builds services and installs a ready, passive RuntimeContext
  before importing the strategy. Runtime does not inspect module data.
  `run_started_at` stays fixed; `workload_generation` increments before each
  supervised workload. Capture it before queuing bars and discard stale
  work after a restart. Keep generic startup data independent of it.
- After suspension or an abort, refuse strategy targets before changing Book
  or placing an order. Keep accounting active. An explicit successful sync
  for the current connection resumes submissions. Allow reconciliation to
  protect existing holdings and complete pending rolls, and keep the reset
  liquidation path available.
- Contract specifications are registered at component construction. Runtime
  initializes Contract details/selectors before Controller reconciliation;
  streamers start afterward. Rebuild selectors using one naive UTC timestamp
  per workload; supervised daily restarts refresh ACTIVE/NEXT roles.
- `Atom.contract` resolves `which_contract`; `contract_spec` returns a
  copy of the declaration. Accessing `contract_selector` raises until both
  Contract registration and selector initialization are available.
- Registry identity is derived from the snapshotted user Contract declaration;
  qualified members map explicitly to that contract_spec. Overlapping qualification
  results from different declarations must fail atomically, never be guessed
  from symbol fields.
- ACTIVE is the market-data/roll reference, NEXT an early-entry candidate.
  `which_contract` does not redefine ACTIVE. Full-chain membership is public;
  explicit `nth_contract(n)` raises out of range, while NEXT retains its
  intentional last-available fallback.
- `ConnectionSupervisor` owns IB socket recovery for live and dataloader runs,
  not gateway process management. Route restart requests through it. An outage
  alone is not unsafe trading state; disable trading for failed recovery or
  confirmed unreconciled order/position safety problems.
- Defer scheduled comparisons during adjustments and active roll execution.
  Coalesce ticks until settlement or one broker request timeout. Keep explicit
  recovery immediate. Recheck under the sync lock and after broker reads.
  Cancel the deferral deadline under the lock before the scheduled broker read.
- Reuse the process timers for Controller sync and daily rolling. Ignore
  ticks while the next workload initializes Contracts, even when IB is
  connected. Startup reconciliation can schedule its own recheck.
  See the components guide for component timeout lifetimes.
- CLI owns logging setup/shutdown; each destination has its own queue/listener.
  Messaging handlers are optional configuration, not runtime dependencies.
- First SIGTERM requests graceful supervisor stop; a second may terminate
  stuck cleanup. Keep shutdown changes narrow and drain critical queues with
  bounded waits rather than introducing a broader lifecycle framework.

## Book, Controller and recovery safety

- Haymaker owns every order/position in the connected account or subaccount.
  `Book` owns typed accounting, recovery, fill idempotence, persistence and
  optional blotter access. It performs neither broker calls nor Portfolio
  calculations. Controller owns broker submission/cancellation, immediate
  OrderInfo registration, rebinding, fills/commissions and reconciliation.
- `haymaker/book/` keeps records, codecs and collection semantics together:
  `orders.py`, `positions.py`, `targets.py`, `rolls.py`, and `portfolio.py`.
  Query through `book.orders/positions/targets/protection/rolls/portfolios`. Book coordinates
  accounting mutations across owners; their private mutation hooks must not be
  called by components or Controller. All owners share `PersistenceWriter`;
  never give them separate queues. Before the normal collection reads, check
  `reset_in_progress` and replay the single `pending_write_targets` slot in
  `state`. Load current state, verify schema 2 and use one filtered order
  read with `{"terminated": false}`. If state is empty, use `has_orders()`
  to distinguish a new installation from a missing schema marker. Haymaker
  is the sole writer. Validate boolean `terminated` on writes and in offline
  conversion. Do not inspect archived flags at startup. Keep the full unique
  `orderId` index, a single-field partial index on `terminated` filtered to
  false and the partial unique index on generated nonempty `orderRef` values.
  Validate ownership after qualification. Reconnect and periodic sync use
  the running Book without accounting reads.
  SyncCoordinator chooses safe broker corrections; SignalExecutionState defines their
  field changes and Book persists their accounting effects.
- Persist complete Trade diagnostics and authoritative normalized
  Fill/Execution evidence with actual IB orderId/clientId/permId. Deduplicate
  normally by execId. Persist commission updates even when blotter output is
  disabled. Accounting recovery must work without the blotter.
  Broker callbacks must use Book's fill/commission/rebinding methods, not replace
  OrderInfo.trade directly. Book Mongo savers decode UTC dates as aware datetimes;
  injected backends must preserve that contract and confirm revision-guarded
  replacements and matching marker deletions. Live execution requires
  `book.save_async: true`.
- Validate fill identity before accounting or reporting: conflicting permanent IDs
  must never fall back to matching local order IDs. Retain accepted order identity
  independently of mutable IB Trade objects. Log and exclude foreign/empty execution
  placeholders; never discard a real fill just because its commission is pending.
  Unknown zero-ID Trades are errors and must not be persisted under synthetic IDs.
  Match orders by the first nonzero orderId and accept the first nonzero
  permId reported on the Order or OrderStatus. Keep both accepted IDs and the
  submitted instruction on OrderInfo. Leave incoming broker fields unchanged.
  Check incoming fills and fees
  against the accepted permId even when a replacement Trade omits it.
  A unique resident permId can restore an omitted orderId, including
  in cached history. This identifies the Book record. Broker operations require
  the order ID on the actual Order. Keep clientId as evidence only,
  preserving each source value. The configured API client ID selects the
  connection. Without both permanent IDs, fill matching uses equal nonzero
  order IDs and cannot distinguish collisions across clients. Check accounts
  and preserve original execution IDs. Binding under another TWS username
  can change the orderId and requires operator review.
- Controller reserves orderRef for a fresh UUID hex string on every new
  submission, including copied replacements and reset orders. Modifications
  retain it. Preserve imported and manual references, including blanks.
  Reject conflicting nonempty references. Match by broker IDs only.
  Register, queue the write and bind callbacks before yielding. A crash before
  the initial write can lose attribution. Never resubmit solely on that basis.
- Only live callbacks can admit a new MANUAL order. Require a negative ID,
  reconciled account, concrete Contract, unique holding and exact opposite size.
  Reject offsets, competing work and unfinished rolls. Never adopt orphan cache
  entries or emit synthetic execution events during sync. Unexplained live
  executions stop trading for offline review, even with a matching broker net.
  Keep review evidence in `execution_safety:current` and a reason on the order
  where safe. Never use review evidence for deduplication or automatic correction.
- Save MANUAL ownership, size and exit IDs at admission. Suspend convergence.
  Book flags a new competing execution while the close is pending. An earlier
  partial stop fill already reduced the holding. A cancelled remainder or
  shortfall requires review. The final fill clears the affected target and
  protection inputs, preserving the direction block. After suspension let
  reconciliation cancel remaining exits. Keep the reservation until confirmed
  cancellations and a fresh comparison. Resume flat until a new target.
  Require cancellation confirmation for unknown orders too.
- Use `Trade.isDone()` for the broker order lifecycle. For cancellation
  check the cause before releasing ownership. The library emits Cancelled
  for some order errors before errorEvent. Controller interprets that
  transition once for live orders and recovered evidence. A failed cancel
  requires review. A preset notice can precede a working order. Rejection
  ends only the decision that submitted the order. Preserve newer targets.
  Controller.modify preserves the submitted side and size. A local Modify
  event records a request. Reject quantity changes before sending.
  Account executions immediately, even while the Trade is working.
  Derive executed quantity and price from the accepted
  executions. Zero remaining quantity alone cannot release an adjustment.
  Controller dispatches deferred work once the order is done and the
  executions are accounted for. Book owns positions and reconciliation compares
  them with IB per concrete Contract. A matching net cannot establish an
  order's status.
  Keep the original Trade for audit and recovery of missed evidence. Avoid
  field snapshots. Record live updates through callbacks. In reconciliation
  use one pass over `ib.trades()`. The open list filters the same handles.
  Bind a fresh working handle without writing if no new evidence arrived.
  A replay can supply a missing commission or reveal a conflicting execution.
  Check distinct fills even if they share an execution ID. Use
  public library events and methods. Never intercept broker messages, patch
  the wrapper, synthesize status or require status quantities to agree at
  every callback. Before adding a broker check, identify the observed or
  documented behavior and the accounting failure it prevents.
- Assume normal delivery while connected. The operator's logs show execution
  details before the corresponding fill status. Preserve that interval.
  Avoid live logic or tests based on arbitrary missing or reversed callbacks
  without contrary broker evidence. BAG leg details can arrive after the
  aggregate Filled status. Handle disconnects and incomplete history in
  reconciliation. Completed Trades can lack status quantities and prices.
  A commission can update a cached Fill without emitting a live event.
- Account synchronously on execution, open order, status, modification and
  commission events.
  Eventkit schedules awaitable listeners separately and cannot catch their later
  exceptions through the event error handler. Keep broker work outside accounting.
  Validate resident identity and execution economics before rebinding. Disable
  trading on conflicts. Ignore absent orders' fees. Keep early reports in
  `OrderInfo.pending_commissions` until the execution arrives. A fee never moves
  quantity. Use `OrderInfo.commission_status()` for waits, reporting and retirement.
  Recheck after each callback, rebind and reconciliation. Explicit BAG legs carry
  the fees. Flex can settle fees without supplying an API report.
  Log incomplete evidence once at `controller.commission_timeout` and accept
  late reports. Keep accounting and trading active. Save the first report-ready
  instant and local offset even with reporting disabled. Offer one detached row
  per resident order. Never read blotter history or require acknowledgement.
- Follow the [pending signal direction rule](haymaker/components/AGENTS.md#signal-execution-processing-and-allocation)
  for processor decisions and intent validation.
- SignalPosition, SignalTarget and ProtectionState share one internal SignalExecutionState and one flat write. ContractExecutionState groups positions and concrete targets by registered declaration.
- Physical collections are `orders`, `state`, `blotter`. State identities:
  `signal_execution:{signal_key}`, `contract_execution:{contract_spec_key}`, `book:current`, `roll:{series_key}`,
  `portfolio:{portfolio_key}`, `execution_safety:current`. Do not add snapshot/decision/lock collections
  without an explicit design change.
- Use `params["roll_signals"]` for a shared signal BAG. Validate every
  participating position, both registered endpoints and the signed net.
  Keep single-owner fields empty. Preserve one actual order, its executions
  and fees through reporting and audit, even after the roll is released.
- Persist signal roll exit instructions and accounted quantities through
  the writer before cancellation. See the [components guide](haymaker/components/AGENTS.md)
  for what the broker acknowledgement establishes.
  Preserve that requirement across reconnects. Verify every cancellation,
  including exits of signals that closed while waiting, and compare fresh
  positions on both expiries. Serialize these reads with sync.
  Only a proven zero-fill BAG rejection permits
  restoration on the old expiry. Keep the rejected roll for review.
- Before sending a signal roll BAG, confirm its exact `SUBMITTING_ROLL`
  operation through the shared writer. Register the actual ID with the
  order in one mutation. An orphaned intent requires broker review.
- Queue Book mutations through one ordered critical DRAIN queue: order evidence
  precedes dependent state. Capture detached final documents on the loop.
  Order writes use the writer's revisions. Trade log timestamps have no role
  in write ordering. Queue one operation per mutation. For multiple documents,
  prepare the slot, apply absolute replacements and clear the matching slot
  last. Confirm on the loop before drain completes. Only the latest required
  sequence confirms an order. The first failure disables trading and stops
  dependent writes.
- Broker terminal status alone cannot retire an order. Compare restored orders
  with session evidence first. Check the highest verified quantity, normalized
  executions, actual fees and outstanding manual or roll dependencies. Queue
  `terminated: true` only after the latest required write succeeds. A newer
  change writes false and supersedes the pending marker. Release resident
  indexes, listeners, timers and write guards only on current confirmation.
  Keep rejection counts and IB session data. Never retain historical identities,
  age out missing fees or reopen the archive. A rejected write requires review.
  Preserve unmatched live evidence in `execution_safety:current`. An absent
  ID may already belong to an archived order.
- Oversized resets use a durable marker and individually confirmed replacements.
  An interrupted oversized reset blocks startup pending offline completion and
  fresh broker flatness verification. Never split a fill.
  The resident order's normalized fills identify accounted executions. Derive
  lookups by deduplication key and reject duplicate stored keys. Converted
  legacy execution IDs must be a subset and supply provenance only. Save the
  resulting absolute owner state in the same operation as the fills.
  Reject ambiguous order identities during restore and conversion.
- Leave the execution timestamp fix to the planned `ib_async` migration.
  [Version 3.0.0](https://ib-api-reloaded.github.io/ib_async/changelog.html)
  parses `YYYYMMDD-HH:MM:SS` as UTC. Preserve `Execution.time` and `Fill.time`
  without a local `ib_insync` workaround. If an execution timestamp falls
  at or before a reset, correction or position change, Book logs at INFO.
  Never reject a valid fill or disable trading on that basis alone.
  A genuinely old unseen fill can move exposure. Time alone cannot prove
  a correction included it. Check for timestamp skew when investigating
  offline Flex audit differences. See the
  [execution timestamp tests](docs/recovery-verification.md#execution-timestamps).
- Both execution modes store signed `Position` values on their execution owners.
  Query `book.positions.filled_quantity(contract)` or `by_contract()` for physical
  net exposure. Only unfinished signal rolls substitute participant baselines
  and one pair of signed endpoint movements per group. Preserve unrelated
  holders. Never rebuild
  holdings from order history or persist a second aggregate.
  Bind contract targets and orders to explicit registry membership. Use both
  endpoints for BAGs. After composition publish the registered mode through
  Book and persist the verified account even when flat. Missing mode is unknown.
  Reject identity conflicts before strategy execution.
  Save initial protection inputs and stop registration with the corresponding
  order evidence. Keep unfinished signal roll movements in RollState, including
  blocked rolls. Match the BAG to the frozen group independently of the
  participant cursor. Use that cursor for logical transfers only.
  Retain captured exits and replacement IDs by frozen signal and generation
  until release. Pending cancellation or absence cannot prove cancellation.
  Reject unfinished records with the former per-participant movements.
  Confirm the bracket submission phase before sending the batch. Verify
  all outcomes and fresh positions on both expiries before release.
  Confirm cancellations before releasing old protection and persist contract
  target transfers with roll completion. See the components guide for sequencing.
  Move a satisfied signal target, its holding and cumulative protection
  adjustment in one signal write. Preserve superseding targets.
  In both modes, each aggregate BAG execution moves both expiries once.
  Use the aggregates for quantity and weighted spread price. Validate and
  retain leg details for fees and audit. Only use legs for movements when
  no aggregate exists. Use the same Controller settlement callback for
  spreads and other adjustments. Transfer only after the order is done,
  the movements balance and the spread price is known. Fees can follow.
- Reconcile aggregate logical quantity against broker net quantity per concrete
  Contract, including opposing logical signal execution positions. Use one successful
  `reqPositionsAsync()` snapshot per pass. Cached/fresh disagreement retries
  locally; timeout/unavailable requests use supervisor recovery.
  Enforce one account/subaccount; compare snapshots by account and conId.
  Unknown active orders fail sync unless cancellation is explicitly configured.
  Callback accounting is always active; do not reintroduce a callback hold.
  Share history requests across retries. Check completed orders for missing
  terminal status and refresh executions once per cycle for all known gaps.
  Import the history response alongside session fills with the same attribution
  and deduplication used for callbacks. Rebuild the comparison using fresh
  positions after recovery or a concurrent Book mutation. Keep the highest
  verified `required_quantity` on OrderInfo as recovery evidence. Accepted
  fills move holdings and supply execution prices. Missing orders retain broker
  status and discrepancy evidence.
  Never infer cancellation from absence or correct through a gap, partial
  reduction, reversal or ambiguous ownership. Scheduled roll discovery runs
  after the same serialized sync. A cache mismatch defers
  discovery to reconciliation rather than persisting a blocked roll.
  Signal roll completion notifies all participants before requesting a fresh
  comparison and bracket policy check. Coalesce requests during discovery
  without dropping work after the current comparison.
- `controller.position_mismatch_policy` is `fail` by default, with `correct`
  opting into inferred signal execution corrections. Enforce failure before order
  shortcuts, roll advancement and protection recovery. Failed reconciliation
  skips strategy startup; the trading-disabled latch ends running strategy work
  and persists across reconnects. Keep genuine fill/commission accounting active.
  See the execution guide's position-mismatch and offline-repair contract.
- During explicit comparison, defer only differences within the possible
  movement of working OPEN, CLOSE, TARGET_ADJUSTMENT and roll orders per
  expiry. Recheck after settlement or the deadline. Fail outside those
  bounds even under correct. Applied opt-in corrections align quantity
  and target. Flattening clears position recovery
  inputs but preserves the direction block. Serialize full sync cycles.
- On a partial protective exit, reduce a satisfied target with its holding
  in the fill operation. Preserve other decisions and skip exits captured
  by unfinished rolls. A full protective exit clears the target and blocks
  the exited direction.
- Reserve a cancelled partial signal OPEN until immediate reconciliation
  verifies its executions and fresh broker net. Save `partial_entry_finalized`
  with the held entry basis and any reduction of the original target. Match
  `params["target_created_at"]` at full precision. Save signal and contract
  target times as ISO strings because BSON dates truncate microseconds. A pending fee
  can keep the finalized order resident after its position closes.
- After order/fill and position reconciliation, Controller invokes model-owned
  initial-protection recovery before missing-bracket remediation. Controller
  disables trading on confirmed initial stop rejection. Preserve the order
  and execution_safety review across restart, including under ignore.
  See the components guide for model inputs and installation limits.
- Target verification waits for OPEN/CLOSE/TARGET_ADJUSTMENT and pending roll
  work, not standing STOP_LOSS/TAKE_PROFIT orders. Superseded checks are abandoned.
- A reset closes all open positions and cancels pending orders. Use `reset`
  consistently for this action. Keep sequencing in `haymaker.controller.reset`:
  `Controller.execute_reset` and `execute_emergency_reset` delegate to `Reset`
  and `EmergencyReset`. Give cancellations a bounded grace period,
  then liquidate even if some cancellations are unconfirmed: getting flat is
  the priority.
  Require each liquidation to finish with executions covering its submitted
  size. Keep its OrderInfo through the wait because a paid order can leave
  Book. Clear state only after all pre-reset orders are terminal and a fresh
  broker request confirms flatness. On failure preserve the accounted fills
  and reset flag, and prevent trading from being enabled.
  `--nuke` requests an emergency reset: `EmergencyReset` disables trading before
  any broker operation, then bypasses normal submission policies through
  Controller's registered submission path. Persistence checks still apply;
  failures propagate with trading disabled. It neither verifies completion nor
  clears Book state.

## Storage and configuration

- `AsyncDataStore` operations are awaited; successful mutation return means
  backend completion. `QueuedDataSink.enqueue_*` means queue acceptance only.
  Awaited mutations finish an already-started database call before propagating
  cancellation.
- DRAIN is critical: failures/drain timeouts propagate. DISCARD is best effort.
  Book and default Signal dataframe persistence drain; other queued Arctic
  sinks default to DISCARD. Final queue shutdown is bounded and belongs to
  process shutdown, not an ordinary supervisor reconnect.
- Injected stores are fully configured. Naming is chosen at construction and
  is not replaced afterward. `RuntimeContext.frame_store_provider` supports
  custom strategy-owned stores; default component choices are documented in
  the components guide.
- CLI loads configuration once; owning subsystems construct themselves from
  their mappings. Controller one-run actions live under `controller.startup`;
  logging and dataloader `download` remain subsystem groups.
- Live storage has `base_directory`, `mongodb.client`, `mongodb.database`.
  The dataloader guide owns its narrower schema. Default live libraries belong
  under `market_data_store.library` and `signal_persistence.library`; custom
  libraries belong to strategy composition, save frequency to the consumer.
- Bundled profiles enumerate supported settings, pin effective defaults and
  include concise inline comments. Environment variables select profile files,
  not individual setting overrides. Strategy parameters stay in user Python.
- Flex defaults to disabled. The only Flex credential is the process variable
  `IBKR_FLEX_TOKEN`. Never load a dotenv file, store the token in configuration
  or Book, or log request URLs, response bodies or CSV contents. Use synthetic
  reports and fake HTTPS requests in tests. Keep HTTP out of Book and broker
  callbacks. Flex OrderID and BrokerageOrderID identify report groups only.
- During sync, use at most one enabled Flex request after the IB execution
  refresh. Require a unique resident reference and verified account. Validate
  the group before accounting and recheck positions before eviction. Keep
  report fees separate from API commissions and preserve the last IB status.

## Conversion safety

`scripts/migrate_components_state.py` is standalone, dry-run by default, and
writes only with explicit `--apply --source-stopped` and distinct source/fresh
target database names. Select the actual legacy snapshot collection. Require
reconciled, flushed, settled state; only protective orders may remain active.
Preserve complete evidence, IB identifiers, signal/position attribution, honest
timestamps and deterministic provenance. Validate Book restoration in memory
with unfinished orders only. Stream archives in bounded batches. Use temporary
disk for exact identities. Reject unproved execution quantities. Keep schema
zero until complete readback, filtered restore and source checks succeed. Refuse ambiguous allocations,
changed-source retries, foreign/mixed targets and incompatible in-flight work.
Keep provenance indexes sparse for later runtime writes. Arctic libraries stay
untouched. See [State conversion](docs/source/execution.rst) for the workflow.
Test conversion with fakes only; never run a real migration during code work.

## Offline execution audit

Keep `scripts/audit_flex_executions.py` independent of runtime and reporting.
Use the indexed broker execution time for the audit window. Check both
directions by account and ExecID. Report operator attribution separately.
Never create indexes, change Book or repair orders from the audit command.
