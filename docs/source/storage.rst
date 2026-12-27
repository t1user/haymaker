*******
Storage
*******

Haymaker provides separate storage defaults for broker market-data history and
calculated Signal data. Most strategies only select whether to use those
defaults; custom storage objects are an advanced extension point.
Accounting storage is separate and described under the advanced interfaces below.

Default storage
===============

The live YAML profile selects one Arctic library for each purpose:

.. code-block:: yaml

   market_data_store:
     library: market_data

   signal_persistence:
     library: signal_data

Use the component boolean options to select these runtime defaults:

* ``HistoricalDataStreamer(datastore=False)`` does not inspect persisted
  history. ``datastore=True`` uses the configured market-data store to shorten
  later IB requests.
* ``FuturesPandasAggregator()`` uses the configured market-data store. Its
  datastore cannot be disabled because persisted history is part of its
  aggregation contract.
* ``PandasSignalModel(persistence=False)`` emits Signals without retaining the
  calculated dataframe. ``persistence=True`` uses a model-owned default policy
  backed by the configured Signal library.

The streamer and aggregator resolve the same cached market-data store when
their bar size, data type, and regular-hours setting match. Signal persistence
is separate because it queues an audit generation and returns the reference
placed in Signal metadata.

.. _advanced-storage-configuration:

Advanced storage configuration
==============================

Pass a custom object only when the runtime defaults are unsuitable. Market-data
components accept an :class:`~haymaker.datastore.AsyncDataStore`, while
``PandasSignalModel`` accepts a
:class:`~haymaker.datastore.SignalFramePersistence`. These interfaces are
deliberately different: market-data history is read and written with awaited
completion, whereas Signal calculation persistence accepts work synchronously
on the trading path and returns an optional lookup reference.

Strategy modules are imported after the live runtime has installed its
``RuntimeContext``. Advanced composition can therefore obtain the configured
backend provider from ``Atom.runtime.frame_store_provider``. Do not call
``Atom.set_runtime_context()`` from strategy code.

Custom market-data history
--------------------------

Construct one awaited store and pass the same instance to the historical
streamer and futures dataframe aggregator:

.. code-block:: python

   import ib_insync as ibi

   from haymaker.base import Atom
   from haymaker.components import (
       FuturesPandasAggregator,
       HistoricalDataStreamer,
   )
   from haymaker.datastore import MarketDataSymbolNamer


   contract = ibi.Future("ES", exchange="CME")
   provider = Atom.runtime.frame_store_provider
   history_store = provider.datastore(
       "custom_market_data",
       symbol_namer=MarketDataSymbolNamer(
           barSizeSetting="1 day",
           whatToShow="TRADES",
           useRTH=False,
       ),
   )

   streamer = HistoricalDataStreamer(
       contract=contract,
       durationStr=100,
       barSizeSetting="1 day",
       whatToShow="TRADES",
       useRTH=False,
       datastore=history_store,
   )
   frames = FuturesPandasAggregator(datastore=history_store)

The symbol namer's bar size, data type, and regular-hours policy must match the
streamer request. Reusing the store instance ensures that the streamer reads
the endpoint maintained by the aggregator.

A completely custom implementation may be supplied instead. Its mutation
methods must be awaitable, and a successful return must mean that the backend
operation has completed. Symbol naming is fixed when the store is constructed.

Custom Signal calculation persistence
-------------------------------------

In :ref:`signal-example` you can replace the default persistence policy
with a dedicated ordered ``DRAIN`` sink. Keep the same metadata selection.

.. code-block:: python

   from haymaker.async_wrappers import QueueShutdownPolicy
   from haymaker.base import Atom
   from haymaker.components import SignalType
   from haymaker.datastore import (
       QueuedSignalFramePersistence,
       simple_symbol_namer,
   )


   provider = Atom.runtime.frame_store_provider
   signal_sink = provider.queued_sink(
       "custom_signal_data",
       symbol_namer=simple_symbol_namer,
       shutdown_policy=QueueShutdownPolicy.DRAIN,
   )
   signal_persistence = QueuedSignalFramePersistence(signal_sink)

   signals = TrendModel(
       signal_key,
       contract_spec,
       SignalType.STATE,
       metadata_fields=["mean_range"],
       persistence=signal_persistence,
   )

Create a separate ``SignalFramePersistence`` instance for every persisted
model. Supply frames in increasing index order. Within a generation,
``QueuedSignalFramePersistence`` appends only rows newer than the last
index accepted by the queue. An older frame or a failed enqueue leaves
that index unchanged. The audit metadata records the signal, run start
and ACTIVE Contract at workload startup. A supervised restart continues
the run. If ACTIVE changed, the model starts a full write even when the
new frame ends earlier. A new process starts another run. Append-only history does not capture later
back-adjustments to previously accepted rows.

A custom policy's ``save()`` method runs synchronously on the Signal-emission
path. It must only accept or queue work, never wait for storage I/O, and return
a string reference or ``None``. Queue-acceptance failure is logged and the
Signal is still emitted without the reference. Once a dataframe has been
accepted, the model must not mutate it.

Advanced storage interfaces
---------------------------

Accounting persistence
~~~~~~~~~~~~~~~~~~~~~~

LiveRuntime requires ``book.save_async: true``. One process owns Book and
one ordered ``DRAIN`` queue writes its changes. A mutation returns after queue
acceptance. ``Book.order_write_confirmed(order_id)`` checks whether storage has
confirmed the latest change to a resident order. A failure disables trading
and stops subsequent writes. Preserve the database for review.

Book writes a single document atomically. For a change spanning several
documents, Book first saves the ordered replacements under the reserved
``state_key`` value ``pending_write_targets``. It writes order evidence before
dependent state and clears the matching marker last. Readers can observe
intermediate values. On restart Book completes a pending write before it
loads orders and state. A malformed record or conflicting revision blocks
startup. Do not remove the marker to bypass recovery.

A fill must fit in one pending document. For a larger reset, Book saves
``reset_in_progress`` before writing individual replacements. An incomplete
account action blocks ordinary startup. Haymaker also creates a file
under ``storage.base_directory`` named for the selected database and state
collection, for example ``.test_data.state.reset-pending``. This file
protects the same installation if MongoDB is unavailable. Other hosts
cannot see a local file. Keep every other writer stopped and use the
original storage directory for recovery.

Preserve the evidence and leave these markers in place. Verify that the
account has no positions or open orders and follow :ref:`account-reset`.
The fresh start requires permission to list and rename the selected MongoDB
collections and move the active CSV file if enabled. Each rename is separate.
An interrupted archive can leave some stores under their original names.
Previously archived data stays under its timestamped name.

Book schema 3 records ``auto_roll_futures`` alongside ``execution_mode``
and the account in ``book:current``. Restoration requires that marker in
``state`` and a boolean
``terminated`` on every order. A new installation may start with both
collections empty. Book writes the marker with its first change. A missing
marker on a populated store or an unsupported version blocks restoration.
Haymaker is the sole writer. The persistence writer and offline converter
validate ``terminated``. Startup skips archived orders and relies on that
validation. Follow :ref:`target-cutover` for an earlier schema or a
different rolling setting.

A contract execution document stores one position per held ``conId``.
In automatic operation it retains the owning model even when the target
is absent. Its ``targets`` list contains at most one decision for the
registered declaration. With user-managed expiries it can contain one
decision per qualified member. Book computes the total from positions.

Book keeps the creation time of a withdrawn decision in its execution
document. Contract execution also retains the model for that target address
so Book can verify a manual close. Book cannot recover a missing decision
time or model from an earlier withdrawal that omitted it.

Build the indexes offline during conversion before deployment. Keep full
unique indexes on ``orderId`` and ``state_key`` in their respective collections.
The single-field partial index on ``terminated`` uses
``partialFilterExpression={"terminated": False}``. It contains one entry per
unfinished order. A partial unique index on ``orderRef`` covers generated
nonempty references. Imported references may repeat.

A signal execution document keeps the original ``entry_contract``,
``entry_quantity`` and weighted ``entry_price``. The signed ``price_adjustment``
is zero for a verified entry and accumulates each roll spread in the same
write that changes the held Contract. A null adjustment means the price
basis is unknown. A surviving stop can remain valid in that case.

After pending replay Book reads current state and requests only
``{"terminated": false}`` from the order saver. Reconnect and periodic sync
use memory. The archive stays in ``orders`` for offline inspection. A rejected
insert or revision conflict requires operator review. Preserve the archive
and check broker identity before resuming.

Each attributed order stores its signed instruction in
``signed_total_quantity``. Broker diagnostics record the size IB supplies
at the time of observation. A price amendment preserves the instruction's
size. A bracket resize during position correction updates the instruction to
include both prior fills and the corrected holding. An OCA reduction can
change the broker's working size independently. Keep both quantities for
review.

Unfinished rolls retain their endpoints, participants, generation and
submission evidence. Signal rolls also store the bracket order IDs, accounted
quantities and replacement options. See :ref:`execution:Interrupted rolls`.

The ordered ``fills`` on each order identify the executions Book has
accounted for. Each ``deduplication_key`` must be unique within the order.
Converted ``legacy_accounted_exec_ids`` record which executions the source
snapshot covered. Each must have matching normalized evidence.

Each normalized fill includes ``execution_time`` as a BSON date for the
:ref:`offline-flex-audit`. The callback receipt time can differ. The audit
indexes belong on the offline copy. Live recovery needs no archive scan.

Custom order savers must filter before decoding. Implement ``has_orders()``
as a bounded existence check for startup with an empty state collection.
Custom Book savers implement synchronous ``read``, ``replace_book`` and
``clear_book_marker``. Preserve aware UTC dates. With ``MongoSaver``, set
``tz_aware=True``.
A replacement must match the expected revision or the same operation's
revision on replay. A missing expected revision permits only a new insert or
an identical retry. Confirm each replacement and each deletion of a matching
marker before returning. Raise on conflicts and unacknowledged writes.
Do not queue work inside the saver.

The optional Blotter writes completed reports through a separate best-effort
queue. A failed write, a full queue or shutdown can drop a row. Live reporting
keeps no row history. Query the configured backend offline for past reports.
For buffered CSV export, construct ``Blotter(save_immediately=False, saver=saver)``,
call ``log_trade(info)`` for each report-ready order and call ``save_many()``
once. Book persists orders, normalized fills and fees independently. See
:ref:`recovery:Book and Controller ownership` for the accounting query API and
recovery guarantees.

.. autoclass:: haymaker.saver.AbstractBaseSaver

.. autoclass:: haymaker.blotter.Blotter

Reading current positions from MongoDB
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Read only the ``state`` collection. These are persisted Book quantities. Queued
writes can lag the running Book and IB's live net can differ from both.

#. Read ``book:current`` and check that ``schema_version`` is 3. Verify
   ``account``, ``auto_roll_futures`` and ``execution_mode``. Missing metadata or a missing mode means unknown. A known
   mode with no holdings has an empty balance. A null account is unverified.
#. Select ``state_type`` equal to ``contract_execution`` for ``CONTRACT`` or
   ``signal_execution`` for ``SIGNAL``. Unwind ``positions`` and sum signed
   ``filled_quantity`` by ``conId``. Exclude targets and working orders.
   Contract rolls already update both holdings directly.
#. For ``SIGNAL``, read each ``roll`` whose stage differs from ``COMPLETE``,
   including ``BLOCKED``. Match each participant by ``signal_key`` and
   ``position_id``. Subtract its starting ``filled_quantity`` from its current
   logical Contract only for a matching position. Always count the starting
   amount on ``old_contract``. If a close cleared
   the position ID, use ``pending_contract`` for the logical Contract. This
   preserves intervening closes. Leave unrelated positions untouched.
   After processing all participants, add the roll's signed ``old_movement``
   and ``new_movement`` once per group at the respective endpoints. Read each
   encoded Future's ID from ``Future.conId``. Drop zero totals.
#. Treat a pending write, reset marker or changing revisions as provisional.
   Retry after the write settles. For a consistent point in time use a consistent
   database snapshot or a settled export. A second marker check alone cannot
   rule out an intervening operation.

Custom Portfolio recovery
~~~~~~~~~~~~~~~~~~~~~~~~~

``PortfolioStateMixin`` is optional. Its default ``load_state`` and
``save_state`` delegate to Book under a stable ``portfolio_key``. Loading is
explicit, usually during startup before new inputs; save a normalized mapping
of allocation state rather than Signal objects. With asynchronous Book saving,
return from ``save_state`` means ordered queue acceptance, not backend commit.

Override those methods to use an independent backend, or implement persistence
directly in your Portfolio without the mixin. Independently owned stores need
their own startup, cancellation and drain handling. Neither approach promises
an atomic transaction between Portfolio state and execution targets. Recovery
must reconcile the saved decision state with Book's latest targets and fills;
completion feedback can be repeated or missed across process boundaries.

.. autoclass:: haymaker.datastore.AsyncDataStore

.. autoclass:: haymaker.datastore.QueuedDataSink

.. autoclass:: haymaker.datastore.SignalFramePersistence
   :members: save

.. autoclass:: haymaker.datastore.QueuedSignalFramePersistence
   :members: save
