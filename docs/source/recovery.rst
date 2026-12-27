***********************
Accounting and recovery
***********************

Use Book to compare filled positions, accepted targets and working orders.
If trading stops, start with :ref:`position-mismatch-policy`. For missing
protection see :ref:`execution:Initial and missing brackets`. For an
interrupted transfer see :ref:`execution:Interrupted rolls`. Keep broker
evidence and the original database intact during investigation.

Book and Controller ownership
=============================

:class:`~haymaker.book.Book` owns order evidence, filled positions, accepted
targets, saved protection inputs, rolls and optional blotter access. The
:doc:`terminology` reference distinguishes their scopes. Both execution families
read signed quantities from current execution owners. Opposite signals can net
to zero without losing their individual attribution. Book uses decimal
arithmetic to add fractional fills and returns quantities as floats.
For example, fills of 0.1 and 0.2 together satisfy a target of 0.3.

.. code-block:: python

   position = self.book.positions.for_signal("breakout")  # SignalPosition or None
   positions = self.book.positions.by_signal()  # signal key -> SignalPosition
   held = self.book.positions.for_contract(contract)  # Position or None
   quantity = self.book.positions.filled_quantity(contract)  # zero if unknown
   holdings = self.book.positions.by_contract()  # non-flat Contract -> filled quantity
   # For contract execution, group expiries under the registered declaration.
   key = self.contract_registry.contract_spec_key(contract)
   expiries = self.book.positions.for_contract_spec(key)
   total = self.book.positions.quantity_for_contract_spec(key)
   signal_target = self.book.targets.for_signal("breakout")
   if self.book.auto_roll_futures:
       contract_target = self.book.targets.for_contract_spec(key)
   else:
       contract_target = self.book.targets.for_contract(contract)
   protection = self.book.protection.for_signal("breakout")
   working = self.book.orders.active(contract=contract)
   order = self.book.orders.by_id(order_id)  # permId fallback: by_perm_id(...)
   roll = self.book.rolls.for_series(series_key)

``book.positions.signal_positions_for_contract(contract)`` returns non-flat attributed positions
for one concrete Contract. Futures expiries remain separate in aggregate queries;
stocks use the same contract queries. ``Book.effective_quantity(signal_key)``
adds relevant working orders to that signal's filled quantity.

Use coordinated Book mutations: ``apply_fill``, ``update_position``,
``update_signal_target``, ``update_target``, ``correct_signal_position`` and
``update_roll``. Do not mutate live OrderInfo records or call collection-private
mutation hooks. A custom Portfolio can save opaque normalized recovery mappings
with ``book.portfolios.save(key, mapping)`` and ``load(key)``.

By default Book uses the ``orders`` and ``state`` collections. The optional
blotter writes to a CSV file or a configured MongoDB collection. Each
``signal_execution:{signal_key}`` holds at most one position, its accepted
target, protection and direction block. A bracket fill that flattens the
position clears the opening target in the same operation as the fill.
A reversal keeps held protection inputs separate from the next opening's
inputs.

For either setting, ``book.targets.for_contract(address)`` takes the same
``contract`` as a PositionTarget. Use ``book.targets.for_holding(contract)``
to find the decision for a concrete holding. A withdrawn decision returns
``None``. The position and its ownership survive.

Live startup publishes the registered mode in ``book:current`` even when flat.
Book retains the verified account and the rolling setting across restarts.
A conflict blocks startup. See :ref:`target-cutover` and :doc:`storage`.

.. _cancelled-decisions:

Unexpected cancellations and rejections
----------------------------------------

An unexpected confirmed cancellation of an OPEN, CLOSE or TARGET_ADJUSTMENT
requires operator attention. This includes a cancelled remainder. Look for an
ERROR with the order ID, role, owner, contract, requested target, executions
and remaining position. Recovery reports a newly discovered cancellation too.
A pending or failed request leaves the outcome unresolved. A local
cancellation request or the routine cancellation of a sibling bracket
after a close does not trigger this alert.

For a CLOSE targeting zero, cancellation is also routine when Book has
accounted for a stop-loss or take-profit fill that closed the same position
ID in the same OCA group. If that fill wins during a REVERSE, Haymaker
reports the cancelled CLOSE as an ERROR and abandons the reversal. It stays
flat until a new decision arrives.

Check the order status, actual fills, fees and remaining working orders.
Compare Book with broker positions on each concrete contract. Verify the
remaining stop quantity and OCA group before deciding whether to trade
again. A partial OPEN must pass :ref:`execution:Initial and missing brackets`.

Book withdraws only the decision that submitted the order, matched by
identity and creation time. Book retains that time across restarts and
ignores the same decision or an older one. After settlement a decision with
a later ``created_at`` can request the original quantity again. Check the latest
target before intervening. A rejection also ends its submitting decision
and counts toward the model's rejection limit. Cancellations do not.

For a rejected restoration of an optional take-profit, look up the order
ID from the log in the running Book.

.. code-block:: python

   info = book.orders.by_id(order_id)
   if info is not None:
       print(info.review_reason, info.rejection_code)
       print(info.rejected_take_profit_restoration)

A true result requires a terminal rejection with a position ID, no fills,
no discrepancy and no unresolved commission evidence. Book retains the
rejection for review across restarts. Haymaker leaves the stop working
and skips further attempts to restore this take-profit for the position.
A later close or roll can proceed. A missing required stop or an uncertain
submission still needs the checks in :ref:`execution:Initial and missing brackets`.

Manual closes and unknown executions
------------------------------------

A live execution without a registered order stops trading for offline review,
even if the account nets flat. The sole exception is a verified full manual
close. Controller requires a negative TWS order ID, the reconciled account
and an opposite order for the entire holding on one concrete Contract.
Signal execution also requires a unique signal and position ID. Offsetting
owners, an unfinished roll, a competing adjustment or an intentional reduction
require review. A zero order ID can only rebind through a known permanent ID.
In contract execution a verified full close still works after withdrawal
if Book can identify the holding's execution model.

For example, a sell order for five against a long holding of five can fill
in two executions of three and two. After the first execution Book shows two
remaining and keeps any accepted target. Convergence pauses for that holding
across restarts. A cancelled remainder or terminal shortfall stops trading.
An order for only three requires review on its first live execution.

The final fill sets the signal or user-managed expiry target to zero.
Other independent targets remain in force. In automatic contract execution
a manual close of the last holding sets the target to zero. If another
expiry remains open, Book withdraws the decision and leaves the other
holding alone. A signal close clears protection inputs
and preserves the direction block. Controller cancels that position's remaining
brackets. An earlier partial stop fill reduces the size you need to close.
A competing bracket fill during the manual close requires review. If the workload
stops before cancellation, reconciliation resumes it. Book keeps the bracket
IDs and the position ID in
``execution_safety:current`` until cancellation is confirmed and a fresh broker
position comparison succeeds. The holding stays flat until a new target.

Inspect the observed evidence in ``execution_safety:current`` and any
``review_reason`` on a resident order before offline repair. An unmatched
execution stays in the safety record because its ID may already be archived.
Neither restarting nor ``position_mismatch_policy: correct`` clears a review.
Known orders continue
to receive fills and fees while trading is disabled. A cached fill or completed
Trade alone cannot establish a new order. Reconciliation checks active orders
and net positions independently.

Order evidence and retirement
-----------------------------

A fully accounted reset retains order evidence and a cutoff for delayed executions.
Book logs an execution timestamp at or before a reset, correction or position
change at INFO. A previously unseen execution can still change exposure, even
if it is genuinely old. Timing alone cannot establish whether a correction
already accounted for it. Reconciliation still checks the broker position.

See :ref:`storage:Accounting persistence` for the ordered writer,
confirmation, pending replacements and custom saver requirements.
Rebinding preserves accepted broker IDs. Writer revisions prevent a shorter
Trade log after reconnect from suppressing a fill or a late fee.
Existing orders with a legacy ``priority`` field remain readable. The next
replacement drops that field. An earlier writer that requires ``priority``
cannot update those orders. Before considering a rollback, preserve the
current records and follow :ref:`recovery:Cutover and rollback`. A backup
predating a new order or fill is stale.

Book saves late commissions even without blotter output. Book performs no
broker calls or Portfolio allocation.

Book saves a diagnostic Trade alongside the authoritative execution and
commission evidence in ``OrderInfo.fills``. When rebinding would discard an
unaccounted execution, Book keeps the outgoing diagnostics until
reconciliation imports the execution.
Book keeps the accepted order ID and permanent ID beside the Trade. A
completed Trade can omit the order ID, size or reference. A unique accepted
permanent ID can identify the resident order for recovery. Book preserves
the broker fields it receives. Cancellation requires the ID on the broker
Order.

Use ``Controller.modify()`` with a copy of the working Order to change prices.
Preserve the order identity, account, side and quantity. The method rejects
size changes before sending them. A local Modify event records a request.
To change exposure, submit a new target through the execution model. Wait for
existing work to settle before placing an independent order.

``OrderInfo.executed_quantity`` and ``remaining_quantity`` are magnitudes.
``execution_totals()`` gives the executed quantity and weighted price from
accepted executions. The price is ``None`` without an execution basis.
A cancelled order can retain an unfilled quantity.
``OrderInfo.trade_log`` preserves observed IB lifecycle entries across
reconnects, including the initial submission time when available. Earlier
records seed this history from their saved Trade log. A queued update is not yet
durable. Before the pending write reaches storage, a crash can lose the entire
change. Reconcile with broker evidence. A lost initial submission can require
operator review. Never resubmit solely because a record is absent.
See :ref:`storage:Accounting persistence` for reset markers and recovery.

.. _terminal-order:

A **broker terminal order** has an IB Trade for which ``Trade.isDone()``
returns true. Before releasing an order Haymaker checks the reason for
cancellation. The library also emits Cancelled for order errors. A failed
cancellation requires review before dependent orders can proceed. A DAY
preset notice can precede a working order. A cancelled order may have
partial fills, and commission reports can still be pending. Book can also
resolve a missing order by full execution evidence under :ref:`flex-recovery`.
Its saved Trade retains the observed IB status.

Book queries return resident orders only. The stored ``active`` flag describes
broker work. A separate ``terminated`` flag records completion of accounting.
Book checks restored orders against the broker session before retirement.
A confirmed cancellation without executions due needs no fee. A partial
cancellation requires all executed quantity and the corresponding fees.
Book waits for any dependent recovery state and the latest evidence write
before submitting the final marker. Only confirmation of that revision
releases the order. A newer observation supersedes a pending marker.

Use ``book.outstanding_orders()`` for counts by reason and the oldest age
in seconds since submission. Each unresolved order consumes memory and
adds startup work, including orders waiting only for fees. No timeout
removes them. Investigate persistent gaps and review rejected writes before
resuming trading.

A crash can lose evidence that has yet to reach storage. Reconciliation
does not reopen archived orders. Offsetting historical executions can leave
the broker net unchanged and escape operational checks. Review those cases
offline. An unexplained live execution still stops trading.

Book retains the largest quantity reported in ``OrderStatus.filled`` or
``Order.filledQuantity`` for each known order. A completed order can report
a partial fill only in the latter field. IB's unset value supplies no
evidence. A ``Filled`` status requires the entire submitted size, even if
the response omits that size. A later cancellation or a
lower reported quantity cannot erase that requirement. Only executions supply
quantity and price. When recovering a BAG from legs alone, Book checks
their quantities against the leg ratios.

Reconciliation checks saved Trades, session Trades and cached executions.
For an order missing from the open list without a terminal status, Controller
also requests completed orders. If any execution or terminal evidence is still
missing, Controller requests execution history once for all gaps in that sync
cycle. An empty response cannot establish cancellation. Unresolved gaps block
trading even when opposite fills would leave the broker net unchanged.
Missing fees alone follow the commission timeout and reporting rules.

A missing stop keeps its last broker status. Inspect ``discrepancy`` on the
order for the observation time, owner, broker IDs, contract, side, requested
size, surviving bracket IDs and Book and broker quantities. Controller cannot
infer a fill, replace the stop or correct the position while the discrepancy
remains unresolved. Check actual executions and any earlier position repair
before resuming.

.. _flex-recovery:

Optional Flex recovery
----------------------

Keep :ref:`flex-execution-reports` disabled until you have verified the query
window, time zone and exact round trip of generated references. After the IB
execution refresh, Controller can request one report per sync cycle for
resident orders with missing terminal evidence or execution quantities.
A missing fee alone never triggers a request. Unavailable or incomplete
reports leave unexplained gaps unresolved.

Controller requires a unique, nonempty ``OrderReference``, the verified
account, matching contract and side, plausible times and one consistent
report group. Blank references, corrections and unsupported combinations
require review. Report order IDs never replace API identities. Book counts
each ``ExecID`` once. It stores original report times, zone and signed fees.
For example, a USD commission of -6.03 supplies a 6.03 expense, equal to a
positive API fee of 6.03. Missing PnL stays unknown and can prevent a blotter
row. A missing fee keeps the order resident.

When executions cover the full size and the order is absent from the open
list, inspect ``execution_resolution`` for the original discrepancy and its
resolution. The last observed IB status remains intact. Controller checks
positions and surviving brackets again before releasing the order.

Broker identity
---------------

Book keeps the first nonzero ``orderId`` and accepts the first nonzero
``permId`` reported on the order or its status. A later callback that omits
the permanent ID cannot erase it. A unique resident ``permId`` can identify a Trade
whose local order ID is missing, including cached completed orders. Book
rejects a changed nonzero order ID, conflicting permanent IDs or conflicting
nonempty references. Under another username,
`IB order binding <https://interactivebrokers.github.io/tws-api/modifying_orders.html>`_
can assign a different API order ID. Review broker records before resuming.

The configured API client ID selects the connection. Book retains the
original ``clientId`` and the values supplied on each Trade and Execution for
diagnostics. When both permanent IDs are available, they determine whether
a fill belongs to a Trade. Otherwise the nonzero order IDs must match.
This fallback cannot distinguish an order ID collision across clients.
Account checks still apply.

Controller sets ``tif="DAY"`` on new market orders with an empty time in force,
including roll spreads and liquidations. An explicit time in force such as
``GTC`` takes precedence. Modifications and other order types keep their settings.

Haymaker reserves ``orderRef``. Controller assigns a fresh UUID in hexadecimal
to every new submission, including each bracket, replacement and reset
order. A modification retains the original reference. Imported and manual
orders keep their broker reference, even when blank. Book preserves a saved
reference when IB omits it and rejects conflicting nonempty references.
API callbacks match by broker IDs. A crash after submission but before the
first durable write can lose attribution. Check broker evidence before retrying.
Never resubmit solely because Book lacks a record.

Book logs and excludes foreign fills attached by IB after an order-number
reset and empty execution placeholders. A live order identity conflict
disables further submissions for investigation.
Book never assigns a synthetic key to an unmatched zero-ID Trade.

.. _account-reset:

Liquidate or start fresh
-------------------------

Stop the running strategy and any automatic relaunch first. Use the same
configuration, including the IB endpoint, MongoDB database and storage
directory. Both commands require a single account or subaccount dedicated
to Haymaker. Check the selected account before running either command.

Emergency liquidation with ``--reset``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   haymaker --reset -f live_config.yaml

**This sends live orders.** Global cancellation includes orders placed
through TWS and other API clients. Haymaker requests positions and sends
a market order for the net quantity of each concrete Contract. It can use
the connected session's positions if the first request fails. It submits
the closes without waiting for individual fills. Each close uses ``DAY``
and requests execution outside regular trading hours. Haymaker never imports
a strategy, starts a roll or resumes trading. It ignores any strategy path
you supply.

Each expiry closes separately. If two signals hold +2 and -1 on the same
Contract, Haymaker sells one. If they hold +2 and -2, it sends no order.
Book discrepancies, a missing Flex token and database outages cannot hold
up liquidation.

Haymaker waits for terminal orders and checks fresh positions and open
orders across clients. A competing fill during cancellation can require
another close. A rejection, a timeout or a lost connection can leave
working orders or exposure. **If verification fails, inspect the broker
immediately.** Check actual executions and working quantities before
sending anything else. The command exits with a failure if it cannot
verify the result.

After verification Haymaker tries to account for the closes. A shared
close uses the quantity-weighted price of its executions. Fully offset
signals use a common market or entry price when available. They have no
broker fill. Haymaker checks positions and open orders again after
accounting. A successful exit confirms liquidation. Check the final log
message to see whether you can restart normally.

* **Reset accounting complete** means you can start normally when the
  strategy is ready. Book retains order evidence, sets signal targets
  to zero and clears holdings, contract targets, rolls and Portfolio state.
  Missing commissions can arrive later.
* **Broker flat, reset accounting incomplete** means liquidation succeeded
  but the old Book is unsafe to resume. Keep trading stopped. Review the
  available evidence and use ``--zero`` when ready to start fresh. The
  same procedure applies after an interrupted or unverified reset once
  you have resolved any remaining broker positions and orders.

Fresh start with ``--zero``
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   haymaker strategy.py --zero -f live_config.yaml

Use this only after you have cleared every position and order offline and
decided to discard the previous accounting state. Haymaker requests broker
positions and open orders across clients. It refuses to proceed if either
check fails, any position remains or any order is open. The check sends
no close or cancellation.

On success Haymaker archives the configured Book state, orders and enabled
blotter with a shared UTC suffix such as ``_zeroed_20261227T143000123456Z``.
The MongoDB database name stays the same. Haymaker moves only the active
CSV file when using a CSV blotter. Older timestamped files, other collections,
market data and Signal data stay in place.
Haymaker skips the old records, creates a fresh Book and starts the strategy
under normal supervision. **New targets can open positions immediately.**

If archiving stops partway through, preserve the archives and fix the storage
problem. Recheck the broker and repeat ``--zero``. See
:ref:`storage:Accounting persistence` for restart protection.

Controller and reporting
------------------------

:class:`~haymaker.controller.Controller` owns broker submission/cancellation,
immediate OrderInfo registration, status and rejection handling, Fill and
commission processing, Trade rebinding, blotter attribution, aggregate broker
reconciliation, target verification and futures-roll coordination.
Target verification waits up to the configured retry limit for OPEN, CLOSE,
TARGET_ADJUSTMENT and pending rolls for the same target.
Standing stops and take-profits do not delay the check. Controller skips
superseded targets. It compares each signal with its own position, even
when signals offset. In contract execution it compares the signed total
in automatic operation and the exact expiry with user-managed targets.
A matching total can still conceal a discrepancy on each expiry. Broker
reconciliation always compares by account and concrete ``conId``.

Controller processes open order, status, modification, execution and commission
callbacks synchronously during startup, reconciliation, trading and workload
shutdown.
Each fill updates Book and queues its writes before the next callback runs.
Book checks live and recovered executions against the same ordered
``OrderInfo.fills``. A repeated execution can supply a missing fee without
moving the holding again. Book saves new fills and the resulting absolute
position together. Broker work such as cancelling brackets runs afterward. A conflicting
execution price, quantity, side or contract under the same execution ID
disables trading.

The blotter's amount, price, fills and fees come from Book's normalized
execution evidence. Its ``trade`` field serializes the original broker Trade
for diagnosis. The Trade can carry only the latest session's fills or include
broker placeholders. Use the row's ``fills`` field to audit the executions
included in the reported amount.

The row's ``order_price`` gives the limit for a limit order, the trigger for
a stop or stop-limit order, and the explicit stop level for a trailing order.
A trailing distance is not a price. The field stays empty for market orders
and when no applicable level is available. Use ``price`` for the actual
execution price.

Controller ignores fees for absent orders. Book saves a verified early fee
in ``OrderInfo.pending_commissions`` by execution ID. Only the execution
updates quantity. Book then moves the fee to the normalized fill, including
after a restart. Reconciliation also recovers late
commission reports for known working and terminal orders. Blotter output waits
for the order to be :ref:`terminal <terminal-order>` and for every actual
execution's commission report. With explicit BAG legs, their reports supply
commissions. The aggregate BAG execution adds no charge.

Inspect ``OrderInfo.commission_status().wait`` to see whether Book still
needs executions (``"execution"``) or fees (``"commission"``). The result's
``missing_reports`` identifies known executions awaiting fees.
A wait of ``None`` means accounting has the required evidence. A fee verified
through Flex can satisfy this check without an API report for the blotter.

``controller.commission_timeout`` defaults to 30 seconds after terminal status is
observed. The wait does not block execution accounting or reconciliation. A timeout
logs incomplete evidence once and leaves the report incomplete; it does not stop
trading or substitute zero commissions. Late reports can still finish the trade.
Malformed commission callbacks are logged as errors without replacing valid
commission evidence. Status changes and reconciliation recheck completion even
when commissions were already saved. ``controller.outstanding_commissions()``
returns the number of orders waiting only for fees and the oldest wait in
seconds since this process observed it.

Book records ``report_ready_at`` as an ISO timestamp with the local UTC offset
when a broker terminal order first has the execution and commission reports
needed for blotter output. This instant supplies both ``sys_time`` in UTC and
``local_time`` in local wall time.
The last execution supplies ``last_fill_time``. Disabling the blotter leaves
these accounting records intact.

Controller offers a detached row once per resident order. Live reporting
never reads past rows. A restart skips orders already marked ready.
A crash can lose a queued row or duplicate one if the report reached storage
before the order write. Use Book evidence for recovery.

Reconciliation
--------------

Only one account/subaccount is supported per process. Broker position comparison
uses account and concrete conId. Multiple managed accounts, snapshots or order
records spanning accounts, and account changes across reconnects are rejected.
A history request can populate the cache without a live callback. See
:ref:`recovery:Order evidence and retirement` for how Controller fills
history gaps.

Unknown active broker orders fail reconciliation when
``cancel_unknown_trades=False``; those orders remain untouched. Setting it to
``True`` permits cancellation. Reconciliation requires confirmation of the
cancellation. Disappearance from the open order list alone is insufficient.

.. _position-mismatch-policy:

Position mismatches and offline repair
--------------------------------------

Each synchronization pass uses the successfully requested broker-position
snapshot as its authoritative input. Cached/fresh disagreement is retried
without reconnecting; request timeout or failure asks the supervisor to
recover broker state. Known executions, including offline partial fills, are
accounted before comparison. For a working OPEN, CLOSE, TARGET_ADJUSTMENT
or roll, IB can still show the starting position or include fills that Book
has yet to receive. Haymaker calculates that range per Contract, including
both roll expiries. A difference within the range triggers another comparison
after settlement or the deferral deadline. A mismatch outside it stops trading
even with automatic correction enabled. A pending plan or a standing bracket
does not defer a mismatch.

Periodic checks and daily roll discovery wait for outstanding adjustments,
deferred callbacks and roll execution. The first deferred request starts a
``controller.broker_request_timeout`` timer. Expiry requests reconciliation
without deciding whether an order succeeded. Once execution settles and
the scheduled comparison starts, Controller cancels the deferral timer.
Explicit recovery remains available.

Startup, reconnect, periodic checks and scheduled roll discovery use the same
serialized reconciliation. The periodic interval defaults to 900 seconds.
During a restart, Controller ignores timer ticks until the new workload has
initialized its Contracts and entered reconciliation. Controller combines
extra checks after connectivity recovery or a suspected gap. Callbacks
continue during broker requests. If Book changes during a request or
recovers a fill, Controller compares positions again using a fresh snapshot.

If a broker request fails, Controller asks the supervisor to recover the
connection even on the last local attempt. When a partially filled order
disappears, Book accounts for each execution. Reconciliation still needs
broker evidence of what happened to the remainder.

Submission metadata (role, model name, optional signal/position strings and
params mapping) is validated before the broker is called, including emergency
submissions. Invalid metadata cannot leave an accepted unregistered order.
Health checks accept callable objects and partials as well as functions. One
checker failure does not prevent later checks; repeated failure reports are
suppressed until that checker succeeds, then reported if it fails again.

``controller.position_mismatch_policy`` applies during startup, reconnect and
periodic synchronization:

* ``fail`` (default): an unexplained mismatch fails reconciliation and disables
  trading without inferring changes to Book positions, targets or position
  inputs. Diagnostics include conId, Book/broker quantities, signal quantities,
  active orders and roll context. Startup does not start strategy jobs; a
  failure during operation ends strategy jobs and the supervised workload.
  This does not cancel broker orders or liquidate holdings. Existing orders can
  still fill, and broker callbacks continue accounting while connected.
* ``correct``: opt into the existing signal execution correction rules. A sole
  holding signal can absorb an increase or flatten when the broker is flat.
  Partial reductions, reversals and ambiguous ownership require review.
  For an increase, Controller resizes each matching working bracket order
  in place so its unfilled quantity covers the corrected holding. For a flat
  position, Controller cancels those orders. Both actions require broker
  confirmation even when ``missing_brackets`` is ``ignore``. Book then aligns
  the holding and target and clears position recovery inputs when flat.
  Trading requires a fresh, clean comparison. Contract execution mismatches
  still require operator review.

For deployments that intentionally accept inferred corrections:

.. code-block:: yaml

   controller:
     position_mismatch_policy: correct

Broker quantities cannot establish the cause of a discrepancy or its strategy
attribution. Splits, assignments, expirations, transfers and other adjustments
may require coordinated changes to contract identities, targets and protection.
The policy controls mismatch-derived corrections, not genuine fill/commission
accounting, order rebinding, interrupted writes or the existing
manual/unknown-fill attribution rules. Matching net quantities alone cannot
verify signal attribution or detect every external event.

After failure, stop the application and let its critical persistence queue
drain before backing up and repairing the database. Review the affected owner's
positions, targets, correction boundaries and protection inputs together with
related orders, rolls and Portfolio state. Preserve the actual broker evidence.
Editing order history alone cannot change a saved holding.

Restart the process with Book restoration enabled after repair. A supervisor
reconnect neither reloads database changes nor clears the trading-disabled
latch. The default policy will fail again if the repaired state still disagrees.

Accounting API
--------------

.. autoclass:: haymaker.book.Book
   :members: signal_quantity, signal_direction, effective_quantity

.. autoclass:: haymaker.book.OrderInfo
   :members: rejected_take_profit_restoration

.. autoclass:: haymaker.book.FillRecord

.. autoclass:: haymaker.book.SignalPosition

.. autoclass:: haymaker.book.SignalTarget

.. autoclass:: haymaker.book.ProtectionState

.. autoclass:: haymaker.book.ContractTarget

.. autoclass:: haymaker.book.Position

.. autoclass:: haymaker.book.orders.OrderStore
   :members: by_id, by_perm_id, query, active

.. autoclass:: haymaker.book.positions.PositionStore
   :members: for_signal, for_contract, by_signal, signal_positions_for_contract, filled_quantity, by_contract, for_contract_spec, quantity_for_contract_spec

.. autoclass:: haymaker.book.targets.TargetStore
   :members: for_signal, for_contract, for_contract_spec, for_holding, all

.. autoclass:: haymaker.book.rolls.RollStore
   :members: for_series, for_signal, for_contract, all

.. autoclass:: haymaker.book.portfolio.PortfolioStateStore
   :members: save, load

.. autoclass:: haymaker.controller.Controller
   :members: trade, cancel

.. _target-cutover:

Changing the rolling setting or Book schema
===========================================

A populated Book requires its original execution mode and rolling setting.
Startup refuses an earlier schema or a different ``auto_roll_futures``.
Schema 3 cannot read schema 2 whole-order checkpoints. Haymaker does
not convert component schemas or switch rolling settings automatically.
Preserve the marker and recover the original Book before making the change.

Recover with the version and configuration that wrote the data. Reconcile
orders, executions, fees, protection and unfinished rolls before switching.
Back up the settled database and the strategy configuration. Review each
saved target and its creation time with the Portfolio owner. Two expiry
targets can represent independent decisions. Neither their sum nor the
current holdings can establish the intended new target.

For a fresh Book, first verify flatness with the broker and confirm that
no orders, unaccounted evidence, pending writes or decisions remain to
recover. Keep the original data for audit. Start with empty collections
under the chosen setting and submit reviewed decisions through the
strategy. Carrying positions or decisions across the boundary requires a
separately reviewed offline conversion and isolated restore. The converter
below accepts only ``dev`` snapshots. See :ref:`recovery:Cutover and rollback`.

.. _state-conversion:

State conversion
================

See :doc:`naming-migration` for strategy edits.

The standalone converter is dry-run by default and never modifies its source.
Select the actual legacy snapshot collection from the old profile's
``state_machine.strategy_collection_name`` (the CLI default is ``strategies``):

.. code-block:: bash

   python scripts/migrate_components_state.py \
       --source-db legacy_haymaker \
       --target-db fresh_components \
       --strategy-collection models \
       --source-stopped

The converter defaults to ``--auto-roll-futures``. For a deployment with
``futures.auto_roll_futures: false``, include ``--no-auto-roll-futures``
in both the dry-run and the authorized conversion. Verify the reported
setting against the intended application before deployment.

Before cutover, reconcile the old runtime, finish entries, closes, reversals and
futures rolls, then stop it and flush its persistence queues. Existing positions
may remain open with their brackets. ``--source-stopped`` confirms this
operator-owned prerequisite; the converter does not connect to the broker or
verify that a process has stopped. It is mandatory with ``--apply``. A preliminary
dry-run may omit it, but must be repeated against the settled source.

Inspect the count, P&L, broker identifier, signal/position and restored-position
report. Add ``--apply`` to the same command only after accepting that report and
selecting a fresh, distinct target database. The converter writes ``orders``,
``state`` and ``blotter`` there; no collection suffixes are needed across separate
databases. It verifies every written record by reading the target back. Do not
launch after an exception or incomplete verification.

Conversion uses batches of 256 and a private temporary SQLite file for
converted BSON and identity checks. Reserve space for the archive and indexes
on a trusted temporary filesystem. Both dry-run and apply remove the file
on exit. Only current state and unfinished orders enter the validation Book.

During writes, schema version zero on ``book:current`` blocks startup. The
converter checks all target records, repeats the filtered restore and checks
the source again before publishing and reading back the current schema.
An interrupted conversion can resume only with the same source and exact
previously written records. Repeating a verified conversion checks it again
without rewriting it.
Source fingerprints prevent changed-source retries from overwriting an earlier
conversion. Foreign collections, records from another conversion and runtime-written
targets are refused. Once the new runtime has used the target,
do not run conversion into it again. Provenance indexes are sparse so ordinary
runtime records without migration metadata can coexist with converted records.

The converter accepts strategy snapshots, orders and blotter records produced
by ``dev``. It refuses component Book records as source input. It preserves
Trade diagnostics and fill/commission evidence from the source Trade records.

Legacy conversion preserves the latest authoritative quantity and applicable
direction block. A held signal retains its position identity, Contract and
bracket inputs. A flat signal starts with a zero target and no pending entry.
Its next entry gets a new identity and uses the new target's inputs.
The converter saves a price basis only when the original stop memo matches
a unique complete OPEN for the same signal, position and Contract. A memo
copied through a legacy roll cannot establish the intervening spreads.
Missing evidence leaves the basis unknown and preserves valid surviving brackets.

A converted ``dev`` bracket can lack ``exit_options``. Before cancelling the
old bracket during a roll, ``BracketTerms.capture`` uses the available order
fields in that case. Schema 3 saves the resolved terms before cancellation
so replacement or restoration after a restart uses the same instructions.
Converted models use ``legacy:<signal_key>`` names. The adapted strategy
must use those names and the same signal keys.
Settled targets equal held quantities. They have no pending opening address.
The next decision supplies one under the selected setting. Converted orders
retain historical fill evidence
and legacy accounting keys. Book takes the reconciled quantity directly from
the snapshot. Newer or explicitly unaccounted fills,
missing snapshot signals, duplicate identities, multiple accounts and working
orders outside the bracket roles are refused. Each held legacy position must have exactly
one matching active stop; optional take-profits must match its quantity,
Contract, direction, position and OCA group. Missing old trailing stops are not
reconstructed. Zero broker order IDs and contradictory persisted active/status
evidence need explicit repair before conversion; no broker identities or final
statuses are invented. Resolve any missing accounted execution or unexplained
quantity before retrying. An inactive nonterminal Trade needs review even if
the old runtime removed it locally. A missing commission alone leaves the
order unfinished.

Before writing, conversion restores a real Book using isolated in-memory savers
and checks legacy state and protection. It rereads the source to detect changes.
These checks establish restorable accounting, not live broker agreement: startup
still reconciles the account and uses the configured mismatch policy. A bracket
fill after the old runtime stops must be recovered by the new runtime before
strategy startup. Run only one runtime against the account.

Review the fee-only order count, expenses per currency, execution and P&L
coverage, unmatched blotter row count and restored holdings by signal.
Optional blotter totals are separate. No live schema fallback or dual writes exist.
Validation restores the converted owners and checks the signed totals by conId.

All old snapshot history and additional legacy fields remain in the source
database; only the latest operational state is converted. Arctic libraries,
symbols, versions and metadata are untouched. Configure separate new audit
library names in the strategy profile; ``storage.mongodb.database`` does not
select Arctic libraries. Keeping the old database and libraries preserves
history, but the old snapshot becomes stale after new trading and cannot serve
as an immediate rollback state.

.. _offline-flex-audit:

Offline Flex audit
==================

Run ``scripts/audit_flex_executions.py`` on a settled copy using read-only
Mongo access. It never submits orders, changes accounting, or reads blotter.
Operational sync can pass after two unknown offsetting trades. The audit
compares individual executions in both directions.

The copy must contain the current schema, verified account and indexed BSON
``fills.execution_time`` fields. Provision the following indexes separately
on the offline copy. The first uses the execution time supplied by the
broker, which can differ from the live callback time. The second includes
imported references outside the generated-reference index.

.. code-block:: javascript

   db.orders.createIndex({"fills.execution_time": 1}, {name: "audit_execution_time"})
   db.orders.createIndex({orderRef: 1, orderId: 1})

The audit checks the execution query plan and reports keys and documents
examined. It includes orders submitted before the start. Give both timestamps
an explicit offset. The end is exclusive.

.. code-block:: bash

   python scripts/audit_flex_executions.py --database offline_copy \
       --account TEST001 --report-timezone Europe/Warsaw \
       --start 2026-12-07T00:00:00Z --end 2026-12-09T00:00:00Z \
       executions.csv

Supply multiple files of up to 64 MiB each or explicitly request a recent
report with ``--recent-query-id`` and the process credential described in
:ref:`flex-execution-reports`. Use a trusted temporary directory for SQLite.
Treat reports, mappings and JSON output as private. Report digests cover
parsed execution evidence and exclude local credential trailers.

Each JSON line identifies an execution or the final summary. Exit code 0
means the compared rows agree, 1 means differences or review items, and 2
means invalid input or an unavailable source. Discard partial output on 2.
Check signed quantities per conId, fees per currency and unknown PnL counts.
Corrections and conflicting versions require review before using totals.
Pass ``--coverage START END`` only for an independently confirmed report
interval. Local-only executions outside it are inconclusive. Publication
can lag. A clean comparison cannot prove coverage.

An exact execution ID takes precedence. A unique nonempty reference can
identify the order for a missing fill. A blank reference leaves possible
legacy matches for review. In the December MBT example the fast and slow
signals both placed buy stops for five. Compare submission times, the
two executions of three and two, the distinct report group and surviving
stop 81114 before considering attribution to 81482.

For reviewed legacy cases, ``--mapping`` accepts a JSON array like this
synthetic example. Include every execution ID in the group. The two group
values are Flex OrderID and BrokerageOrderID in that order. Keep credentials
and account details out of the free text.

.. code-block:: json

   [{"account": "TEST001", "group": ["001", "002"], "exec_ids": ["a", "b"],
     "order_id": 81482, "evidence": "Confirmed surviving stop 81114",
     "reason": "Reviewed both broker confirmations against the missing stop"}]

The output labels operator attribution separately. It never changes Book.
For repair, stop trading and preserve the original database and broker
evidence. Review ownership separately from the execution economics. Check
whether an earlier correction or reset already changed exposure. Test any
proposed repair with an isolated Book and verify holdings and brackets.
A repair needs separate authorization. Require fresh broker reconciliation
on restart. Never reopen an archived order automatically.

Cutover and rollback
=====================

1. Verify the intended TWS username, API client ID, account, execution mode,
   rolling setting and selector membership for every held or working Contract. Check the
   strategy's signal keys and model names. Back up the source. Reserve a
   fresh target. Keep Flex recovery disabled until representative generated
   references have survived a round trip through the intended report profile.
   Check its execution coverage and time zone.
2. Reconcile the old runtime. Finish entries, closes and rolls. Verify standing
   brackets, flush queued changes and stop the process. Confirm the final
   flush and ensure there is no other writer. Repeat the dry-run against
   the actual legacy snapshot collection. Resolve discrepancies before a
   separately authorized conversion. See :ref:`state-conversion`.
3. Require verified readback, the current schema and a successful isolated
   restore. Check outstanding orders, pending writes, manual closes and roll
   state. Start normally so Haymaker restores the converted Book. Verify
   the broker's open orders, fresh positions and brackets against Book before
   allowing strategy work.
   Reconcile any fill during downtime. Never run both writers.
4. If verification fails before any new trading, stop the new runtime,
   preserve both databases and check the broker again before considering
   the old runtime. After any new order or fill, the old snapshot is stale.
   Disable trading, preserve evidence and reconcile the intervening activity
   before deciding how to roll back. Never point the old runtime at the
   new schema.

For a growing ``book.outstanding_orders()`` count, inspect the oldest orders
by reason. Compare ``required_quantity`` with normalized fills and examine
``discrepancy`` before assuming a missing order was cancelled. A commission
wait calls for fee evidence. A storage wait calls for checking writer
confirmations and any rejected revision. A position wait after Flex needs a
fresh comparison. Preserve review evidence and investigate any competing
brackets. Elapsed time alone never authorizes retirement.
