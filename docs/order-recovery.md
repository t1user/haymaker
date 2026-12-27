# Book and Controller recovery

Use the [operator guide](source/recovery.rst#book-and-controller-ownership)
for queries and offline repair. Use [recovery verification](recovery-verification.md)
for test fixtures and failure scenarios. These invariants apply during startup,
normal trading and recovery.

## Accounting boundaries

- Haymaker owns every order/position in the connected account or subaccount.
  `Book` owns typed accounting, recovery, fill idempotence, persistence and
  optional blotter access. It performs neither broker calls nor Portfolio
  calculations. Controller owns broker submission/cancellation, immediate
  OrderInfo registration, rebinding, fills/commissions and reconciliation.
- Keep records, codecs and collection operations together in `haymaker/book/`
  in `orders.py`, `positions.py`, `targets.py`, `rolls.py` and `portfolio.py`.
  Query through `book.orders`, `book.positions`, `book.targets`, `book.protection`,
  `book.rolls` and `book.portfolios`. Book coordinates accounting mutations
  across owners. Keep their private mutation hooks out of components and
  Controller. All owners share a single `PersistenceWriter` and queue.
- Check `reset_in_progress` and `pending_write_targets` before loading state.
  Verify schema 3 and the saved `auto_roll_futures` setting before replaying
  a pending write, including a first write that contains the Book marker.
  Ordinary restore verifies the marker in the single state read. Load orders
  with one filtered read for `{"terminated": false}`. If state is empty, use `has_orders()`
  to distinguish a new installation from a missing schema marker. Haymaker
  is the sole writer. Validate boolean `terminated` on writes and in offline
  conversion. Do not inspect archived flags at startup. Keep the full unique
  `orderId` index, a single-field partial index on `terminated` filtered to
  false and the partial unique index on generated nonempty `orderRef` values.
  Validate ownership after qualification. Reconnect and periodic sync use
  the running Book without accounting reads.
- `SyncCoordinator` chooses safe broker corrections. `SignalExecutionState`
  defines their field changes and Book persists their accounting effects.
- `SignalPosition`, `SignalTarget` and `ProtectionState` share one internal
  `SignalExecutionState` and one flat write. `ContractExecutionState` groups
  positions and targets by declaration. On withdrawal, retain the exact
  decision time per signal or contract target address. Reject a replay at
  or before that time before interpreting intent against a changed holding.
  Keep the owning model for a manual close after order retirement. Roll
  discovery must still find an automatic holding without a target.
- Use the `orders`, `state` and `blotter` collections. Key state records by
  `signal_execution:{signal_key}`, `contract_execution:{contract_spec_key}`,
  `book:current`, `roll:{series_key}`, `portfolio:{portfolio_key}` or
  `execution_safety:current`. Adding snapshot, decision or lock collections
  requires an explicit design change.
- Both execution modes store signed `Position` values on their execution owners.
  Query `book.positions.filled_quantity(contract)` or `by_contract()` for physical
  net exposure. Only unfinished signal rolls substitute participant baselines
  and one pair of signed endpoint movements per group. Preserve unrelated
  holders. Never rebuild holdings from order history or persist a second aggregate.
  Bind contract targets and orders to explicit registry membership. Use both
  endpoints for BAGs. After composition publish the registered mode through
  Book and persist the verified account even when flat. Missing mode is unknown.
  Reject identity conflicts before strategy execution.

## Submission and identity

An IB Trade is mutable. A replacement can omit fields and session history,
so the accepted identity, instruction and accounted fills must survive a
change of handle. The submitted order and subsequent evidence also need to
survive a process restart.

- Controller reserves orderRef for a fresh UUID hex string on every new
  submission, including copied replacements and reset orders. Modifications
  retain it. Preserve imported and manual references, including blanks.
  Reject conflicting nonempty references. Match by broker IDs only.
  During normal trading register, queue the write and bind callbacks before
  yielding. [Reset](#reset) retains Trades until verification and attempts
  accounting afterward. A crash before the initial write can lose attribution.
  Never resubmit solely on that basis.
- Validate fill identity before accounting or reporting. Conflicting permanent IDs
  must never fall back to matching local order IDs. Retain accepted order identity
  independently of mutable IB Trade objects. Log and exclude foreign/empty execution
  placeholders. Never discard a real fill just because its commission is pending.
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

## Callback order

Follow the [broker evidence rules](../AGENTS.md#book-controller-and-recovery-safety).
Distinguish a known execution from a terminal Trade and from an order
ready for reporting or retirement. A full fill can already be in Book
while the Trade is still working. Starting the next order at that point
can duplicate work.

- Account synchronously on execution, open order, status, modification and
  commission events. Eventkit schedules awaitable listeners separately and
  cannot catch their later exceptions through the event error handler.
  Keep broker work outside accounting.
- Persist complete Trade diagnostics and authoritative normalized
  Fill/Execution evidence with actual IB orderId/clientId/permId. Deduplicate
  normally by execId. Persist commission updates even when blotter output is
  disabled. Accounting recovery must work without the blotter.
  Broker callbacks must use Book's fill/commission/rebinding methods, not replace
  OrderInfo.trade directly. Book Mongo savers decode UTC dates as aware datetimes.
  Injected backends must preserve that contract and confirm revision-guarded
  replacements and matching marker deletions. Live execution requires
  `book.save_async: true`.
- Controller uses `order_failure()` for both live and recovered failures.
  The wrapper can emit Cancelled for an order error before
  `errorEvent`. A failed cancellation requires review. A preset notice can
  precede a working order. Rejection ends the submitting decision only.
  Preserve newer targets. A local Modify event records a request.
  `Controller.modify()` rejects changes to side or quantity before sending.
- For OPEN, CLOSE and TARGET_ADJUSTMENT record the target quantity and
  creation time with the order. Mark local cancellation requests before the
  broker call. For a confirmed cancellation compare cached executions on
  recovery and account all known fills before withdrawing the matching
  decision. Persist settlement with that withdrawal so duplicate callbacks
  and reconciliation cannot repeat the alert. Keep a partial OPEN reserved
  through reconciliation and entry bracket installation.
- When a bracket fill closes a position, record the OCA outcome on a
  pending zero-target CLOSE for that signal, position ID and group in the
  same Book operation. The winner can retire before the cancellation arrives.
  A reversal still requires the [cancellation alert](source/recovery.rst#unexpected-cancellations-and-rejections).
- Ignore absent orders' fees. Keep early reports in
  `OrderInfo.pending_commissions` until the execution arrives. A fee never moves
  quantity. Use `OrderInfo.commission_status()` for waits, reporting and retirement.
  Recheck after each callback, rebind and reconciliation. Explicit BAG legs carry
  the fees. Flex can settle fees without supplying an API report.
  Log incomplete evidence once at `controller.commission_timeout` and accept
  late reports. Keep accounting and trading active. Save the first report-ready
  instant and local offset even with reporting disabled. Offer one detached row
  per resident order. Never read blotter history or require acknowledgement.

- Leave the execution timestamp fix to the planned `ib_async` migration.
  [Version 3.0.0](https://ib-api-reloaded.github.io/ib_async/changelog.html)
  parses `YYYYMMDD-HH:MM:SS` as UTC. Preserve `Execution.time` and `Fill.time`
  without a local `ib_insync` workaround. If an execution timestamp falls
  at or before a reset, correction or position change, Book logs at INFO.
  Never reject a valid fill or disable trading on that basis alone.
  A genuinely old unseen fill can move exposure. Time alone cannot prove
  a correction included it. Check for timestamp skew when investigating
  offline Flex audit differences. See the
  [execution timestamp tests](recovery-verification.md#execution-timestamps).

## Writing and retiring orders

The writer records absolute replacements so replay after interruption cannot
apply an increment twice. A delayed acknowledgement of an earlier replacement
cannot release the current order. For the backend contract and recovery
markers see [accounting persistence](source/storage.rst#accounting-persistence).

- Queue Book mutations through one ordered critical DRAIN queue. Order evidence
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

Verify with `tests/test_book_recovery_boundaries.py` and
`tests/test_bounded_recovery.py`. Exercise a crash between replacements
and a newer observation during final marker confirmation.

## Manual closes and review

- Only live callbacks can admit a new MANUAL order. Require a negative ID,
  reconciled account, concrete Contract, unique holding and exact opposite size.
  Reject offsets, competing work and unfinished rolls. Never adopt orphan cache
  entries or emit synthetic execution events during sync. Unexplained live
  executions stop trading for offline review, even with a matching broker net.
  Keep review evidence in `execution_safety:current` and a reason on the order
  where safe. Never use review evidence for deduplication or automatic correction.
- Save MANUAL ownership, size and bracket IDs at admission. Suspend convergence.
  Book flags a new competing execution while the close is pending. An earlier
  partial stop fill already reduced the holding. A cancelled remainder or
  shortfall requires review. The final fill sets a flat target except when
  another expiry of an automatic holding remains. In that case withdraw
  the decision. For signals clear the saved bracket inputs and preserve the
  direction block. After suspension let reconciliation cancel remaining
  brackets. Keep the reservation until confirmed
  cancellations and a fresh comparison. Resume flat until a new target.
  Require cancellation confirmation for unknown orders too.

## Sync order

`Controller._sync` serializes whole cycles. `SyncCoordinator.run` performs
one pass. Only an explicit successful sync on the current connection lifts
suspension. An aborted pass cannot start streamers. The supervisor owns
socket recovery. See [workload lifetime](runtime-and-components.md#workload-lifetime).

### Scheduled and explicit comparisons

- Defer scheduled comparisons during adjustments and active roll execution.
  Coalesce ticks until settlement or one broker request timeout. Keep explicit
  recovery immediate. Recheck under the sync lock and after broker reads.
  Cancel the deferral deadline under the lock before the scheduled broker read.
- Reuse the process timers for Controller sync and daily rolling. Ignore
  ticks while the next workload initializes Contracts, even when IB is
  connected. Startup reconciliation can schedule its own recheck.
  See [component timeouts](runtime-and-components.md#market-data-persistence-and-timeouts).

A deadline requests immediate reconciliation. It never proves settlement.
`_defer_active_position_errors` bounds **Book minus broker** for each
Contract in a comparison that actually runs. For a buy of five with two
units accounted, the broker can still show the starting
position or all five. The interval is −3 through +2. Sum each order's bounds
per Contract, including pending cancellation. A BAG contributes separately
to each expiry. A standing bracket or a planned roll supplies no allowance.
Schedule a recheck only for differences within these bounds. Outside them,
fail even under `correct`.

### Evidence before correction

- Recover disconnects and incomplete history in reconciliation. Use one pass
  over `ib.trades()`. The open list filters the same handles. Completed Trades
  can omit quantities and prices. A cached Fill can gain a commission without
  a live event. Check distinct fills even if they share an ID. Verify identity
  and execution economics before rebinding. Disable trading on conflicts.
  Bind a fresh working handle without writing if no new evidence arrived.
- Reconcile aggregate logical quantity against broker net quantity per concrete
  Contract, including opposing logical signal execution positions. Use one successful
  `reqPositionsAsync()` snapshot per pass. Cached/fresh disagreement retries
  locally. Timeout/unavailable requests use supervisor recovery.
  Enforce one account/subaccount. Compare snapshots by account and conId.
  Unknown active orders fail sync unless cancellation is explicitly configured.
  Callback accounting is always active. Do not reintroduce a callback hold.
  Share history requests across retries. Check completed orders for missing
  terminal status and refresh executions once per cycle for all known gaps.
  Import the history response alongside session fills with the same attribution
  and deduplication used for callbacks. Rebuild the comparison using fresh
  positions after recovery or a concurrent Book mutation. Keep the highest
  verified `required_quantity` on OrderInfo as recovery evidence. Accepted
  fills move holdings and supply execution prices. Missing orders retain broker
  status and discrepancy evidence.
  Never infer cancellation from absence or correct through a gap, partial
  reduction, reversal or ambiguous ownership.
- `controller.position_mismatch_policy` is `fail` by default, with `correct`
  opting into inferred signal execution corrections. Enforce failure before order
  shortcuts, roll advancement and entry bracket recovery. Failed reconciliation
  skips strategy startup. The trading-disabled latch ends running strategy work
  and persists across reconnects. Keep genuine fill/commission accounting active.
  See [position mismatches and offline repair](source/recovery.rst#position-mismatches-and-offline-repair).

Validate the entire comparison before correcting. For an increase, Book
records the new signed bracket total before Controller sends the amendment.
Include prior executions in the total. Require the working remainder to
cover the corrected holding, including after reconnect. For a flat
correction, require explicit cancellation of each working bracket. If a fill
changes the holding while Controller waits, discard the comparison.
Only after confirmation align the signal target and holding. Flattening
clears position recovery inputs and retains the direction block. Never
infer a correction through unresolved history. Before cancellation or
correction honor a requested supervised restart. Preserve the default
failure policy's priority over this request.

### Recovery after comparison

1. Finalize cancelled partial entries only with verified quantities. Wait
   for the shared writer and repeat the comparison if necessary. Release
   verified manual closes only after cancellation and fresh comparison.
2. Call `recover_brackets()` for missed entry brackets. It skips work
   while trading is disabled. A roll waiting on an OPEN needs that stop
   before it can cancel and transfer brackets.
   A confirmed initial stop rejection disables trading. Keep the order and
   `execution_safety:current` across restart even under `ignore`.
3. Call `future_roller.recover()`. If this mutates Book, obtain another
   snapshot before continuing. Follow [roll sequencing](futures-rolling.md).
4. Call `sync_brackets` for the configured missing-bracket policy. Recheck
   unsettled outcomes and changed holdings. Never treat missing evidence as
   permission to install another stop. See [model responsibilities](runtime-and-components.md#signal-positions-and-brackets).

Verify with `tests/test_controller.py`, `tests/test_position_mismatch_policy.py`,
`tests/test_bracket_recovery.py` and `tests/test_roll_end_to_end.py`. Check
a scheduled read interrupted by an adjustment separately from an explicit
comparison during that adjustment.

## Reset

The CLI consumes one explicit account action before strategy construction.
Keep these actions out of Controller flags, supervised reconnects and
configuration. See [operator instructions](source/recovery.rst#account-reset).

- `--zero` uses fresh all-client order and position requests and the connected
  session's caches. Require one flat account with no open orders before any
  archive operation. `book/live.py` renames the raw state and order collections
  and enabled blotter. Do this before constructing savers or reading Book,
  since invalid records can prevent even index creation. Start the regular
  runtime with the verified connection. Reconnects reuse its Book.
- `controller/reset.py` owns the independent `--reset` connection's broker
  actions. Request global cancellation first. Use the broker's concrete
  positions, qualify any missing exchange by conId and submit all closes
  without waiting on individual fills. Do not wait for MongoDB, strategy
  imports, a historical probe, Flex or normal reconciliation. Never start a
  supervisor, restore brackets, resume rolls or run a strategy on this path.
- Keep the original Trade handles. Require terminal outcomes, fresh open
  orders across clients and verified flat positions. Only repeat global
  cancellation for observed working orders after closes finish. Limit a
  second close to fresh exposure on a previously unsent Contract or a
  concurrent execution. A stale report alone cannot authorize a duplicate.
- After verification use `OrderSync` for known orders and offline fills.
  Book must match the executed closes by account and concrete Contract.
  `Book.account_reset` writes liquidation evidence and clears decisions
  through the guarded writer. Single owners retain normal attribution.
  For several signals, store signed allocations with the net order and
  the common price on the cleared signal records. A fully offset group
  gets a reference price when available. Never invent broker executions.
- Set a local guard before liquidation so MongoDB outages cannot expose stale
  targets to a restart on the same installation. An incomplete action also
  sets `reset_in_progress` in MongoDB when possible. Keep startup blocked
  until `--zero` or until the original reset has drained its accounting
  writes and verified the broker again. Request fresh orders across clients
  because the session cache can miss other clients' orders. Repeating
  `--reset` cannot clear a prior failure. Check both outcomes in
  `tests/test_reset.py`.

## Flex recovery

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
reconciled, flushed, settled state. Only brackets may remain active.
Preserve complete evidence, IB identifiers, signal/position attribution, honest
timestamps and deterministic provenance. Validate Book restoration in memory
with unfinished orders only. Stream archives in bounded batches. Use temporary
disk for exact identities. Reject unproved execution quantities. Keep schema
zero until complete readback, filtered restore and source checks succeed. Refuse ambiguous allocations,
changed-source retries, foreign/mixed targets and incompatible in-flight work.
Keep provenance indexes sparse for later runtime writes. Arctic libraries stay
untouched. See [State conversion](source/recovery.rst#state-conversion) for the workflow.
Match the target rolling setting in both isolated restores. Never convert
component targets by adding expiry decisions or inferring intent from positions.
See [schema changes](source/recovery.rst#changing-the-rolling-setting-or-book-schema).
Test conversion with fakes only. Never run a real migration during code work.

## Offline execution audit

Keep `scripts/audit_flex_executions.py` independent of runtime and reporting.
Use the indexed broker execution time for the audit window. Check both
directions by account and ExecID. Report operator attribution separately.
Never create indexes, change Book or repair orders from the audit command.
