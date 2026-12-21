***************
Live Components
***************

See :doc:`terminology` for the framework vocabulary and filled/desired exposure scopes.

Haymaker strategies are ordinary Python modules that compose
:class:`~haymaker.base.Atom` objects after the live runtime has installed a
ready ``RuntimeContext``. ``Atom`` is intentionally
general: custom Atoms may pass any object. The built-in trading toolbox is
available from ``haymaker.components`` and uses structured frozen message
envelopes.

Atom composition
================

Every concrete Atom implements ``onData`` and explicitly emits through
``dataEvent``. Base ``onData`` raises ``NotImplementedError``. Startup remains
synchronous and receives arbitrary mutable data through
``onStart(data, source)``; Haymaker does not add strategy names, timestamps, or
reserved fields.

``source.connect(*targets)`` validates every target before changing any event
connections. A component overrides ``validate_source`` only when an upstream
capability is structurally required, such as the API supplied by a Streamer.
The override returns normally for a valid source and raises ``TypeError`` or a
more specific domain exception for an invalid source; returning a boolean does
not reject a connection. Atoms do not declare input or output message types.
Each component validates messages when they arrive in ``onData``.

Fan-out sends the same object reference to every branch. Standard messages
prevent field reassignment and copy metadata at the top level, but Contracts
and nested metadata values remain shared mutable objects. Consumers must treat
them as immutable or copy them before mutation. Signal, PositionRequest, and
PositionTarget are intentionally unhashable.

Atoms are stateful graph nodes rather than value records. A dataclass-based
Atom must therefore use ``@dataclass(eq=False)``. Repeat ``eq=False`` on every
subclass decorated with ``@dataclass`` because a new dataclass decoration would
otherwise generate value equality again.

.. autoclass:: haymaker.base.Atom
   :members: connect, disconnect, clear, pipe, validate_source, onStart, onData, onFeedback

.. autoclass:: haymaker.base.Pipe
   :members:

ContractSpecs and concrete Contracts
------------------------------------

.. autoclass:: haymaker.enums.ActiveNext

.. autoclass:: haymaker.contract_registry.ContractRegistry
   :members: contract_spec_key, contract_spec_for, contracts_for, get_selector

.. autoclass:: haymaker.contract_selector.AbstractBaseContractSelector

.. autoclass:: haymaker.contract_selector.AbstractBaseFutureWrapper
   :members: roll_day, last_trading_day

.. autoclass:: haymaker.contract_selector.FutureSelector
   :members: nth_contract, active_contract, next_contract, past_contracts

.. autoclass:: haymaker.details_processor.Details

Assign an ordinary ``ibi.Contract`` contract_spec to ``atom.contract``. Reading
``atom.contract`` resolves its current ``which_contract`` role. Reading
``atom.contract_spec`` returns the original declaration as a safe copy;
``atom.contract_selector`` exposes the initialized selector and raises if it
is not ready.

For futures, ``selector.nth_contract(0).contract`` is ACTIVE and index one is
the following eligible expiry. Index one is not necessarily NEXT: NEXT stays
at ACTIVE until the configured margin. Explicit nth requests raise when the
requested maturity is unavailable; NEXT retains its last-available fallback.
Wrappers also expose ``roll_day`` and expiry information.

The registry's ``contract_spec_for(contract)``, ``get_selector(contract)`` and
``contracts_for(contract)`` accept a declaration or qualified member. Membership
comes from qualification, not symbol guessing. Identical declarations share
registration; distinct declarations resolving to overlapping conIds raise.
The registry keeps declaration copies so qualification cannot mutate identity.

SignalModels normally emit ``self.contract``. Override
``select_signal_contract()`` to return another qualified chain member, or
``self.contract_spec`` for a custom contract Portfolio to resolve. The
framework still constructs signal identity, value, metadata and timestamps.
The signal execution allocator requires a qualified Contract. Selecting a different
Signal Contract does not change the selector's ACTIVE audit identity.

Trading messages
================

The standard message sequence is:

.. code-block:: text

   Signal -> PositionRequest -> PositionTarget

:class:`~haymaker.components.Signal` identifies one named signal stream, a Contract,
a finite scalar value or :class:`~haymaker.components.SignalPair`, and
mandatory :class:`~haymaker.components.SignalType`.
``STATE`` replaces the signal's previous desired state. Each ``EVENT`` is a new
event; an EVENT zero means that no event occurred. ``as_of`` is the optional
effective market-observation time, while ``created_at`` records local Signal
creation. They deliberately remain distinct: IB bars are left-labelled, so a
bar's ``as_of`` identifies the start of its interval rather than the time at
which the completed bar was processed.
``SignalPair`` carries separate entry and exit values without duplicating the
Signal's identity, Contract, timestamps, or metadata.

:class:`~haymaker.components.PositionRequest` is used only by signal execution
processors. It preserves the original Signal, chooses short/flat/long
direction, and includes mandatory OPEN/CLOSE/REVERSE intent.

:class:`~haymaker.components.PositionTarget` is an absolute signed setpoint for
a concrete Contract with a non-zero ``conId``. It never contains a captured
current quantity or a proposed order delta. The numeric target is authoritative.
Contract Portfolio targets omit ``signal_key`` and intent. Each is an absolute
setpoint for its exact concrete Contract; multiple expiries can have independent
targets. Signal execution targets instead carry ``signal_key`` and the mandatory
request intent supplied by ``PortfolioWrapper``.

Signal execution Contract selection belongs to ``BracketExecutionModel``, not the
wrapper. OPEN uses the incoming target Contract. CLOSE uses the signal's held
or pending-entry Contract in Book even if the incoming target names another
expiry. REVERSE completely closes that position before opening the incoming
Contract under a new position ID. Book stores held and pending-target Contracts
and their bracket inputs separately; changing ACTIVE/NEXT or accepting a newer
target never changes the identity of an existing holding. Recovery resumes the
pending operation without requiring an old Trade callback to be replayed.

.. autoclass:: haymaker.components.Signal

.. autoclass:: haymaker.components.SignalPair

.. autoclass:: haymaker.components.SignalType

.. autoclass:: haymaker.components.PositionRequest

.. autoclass:: haymaker.components.PositionTarget

.. autoclass:: haymaker.components.TargetIntent

.. autoclass:: haymaker.components.StandardOrderRole

Market-data components
======================

Streamers own Interactive Brokers subscriptions and emit broker objects while
the runtime is connected. Historical bars can feed the bar-object aggregation
family or the separate DataFrame aggregation family. Streamers are registered
process-wide during strategy import and started by the runtime.

.. autoclass:: haymaker.components.Streamer

.. autoclass:: haymaker.components.HistoricalDataStreamer

.. autoclass:: haymaker.components.MktDataStreamer

.. autoclass:: haymaker.components.RealTimeBarsStreamer

.. autoclass:: haymaker.components.TickByTickStreamer

Event inactivity monitoring
---------------------------

:class:`~haymaker.components.EventTimeout` monitors any ``eventkit.Event`` and
calls a user callback once when one inactivity interval expires. Every source
emission moves the deadline. After a timeout, fresh source data rearms the next
position. General event timeouts are user-owned: create positive intervals on
the running asyncio loop and call ``cancel()`` when the owning object ends.
Haymaker does not cancel them during a supervised workload restart.

:class:`~haymaker.components.MarketDataTimeout` adds a Contract's trading
session and supervisor restart policy. Streamers install it automatically.
Custom market-data Atoms should call ``MarketDataTimeout.from_atom()`` from
``onStart()`` or later, once Contract details and the supervisor callback are
available. A closed session pauses monitoring until the next open and then
starts a complete interval. Log-only mode waits for fresh data before rearming;
restart mode requests one workload rebuild and stays disarmed while that
lifecycle transition is handled.

Generic timeout in a custom Atom
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This pass-through Atom monitors its own output event. The positive timeout is
created from ``onStart()``, when the asyncio loop is running. It is created
only once because a general ``EventTimeout`` belongs to the component owner
and is not reset by supervised workload restarts:

.. code-block:: python

   import logging
   from typing import Any

   from haymaker.base import Atom
   from haymaker.components import EventTimeout


   log = logging.getLogger(__name__)


   class HeartbeatGuard(Atom):
       """Pass data through and report when output becomes inactive."""

       def __init__(self, seconds: float) -> None:
           super().__init__()
           self.seconds = seconds
           self._timeout: EventTimeout | None = None

       def onStart(
           self,
           data: Any,
           source: Atom | None = None,
       ) -> None:
           if self._timeout is None:
               self._timeout = EventTimeout(
                   self.dataEvent,
                   self.seconds,
                   callback=self.on_stale,
                   name=f"{type(self).__name__} output",
               )
           super().onStart(data, source)

       def onData(self, data: Any, *args: Any) -> None:
           self.dataEvent.emit(data)

       def on_stale(self) -> None:
           log.warning("No output for %s seconds", self.seconds)

       def close(self) -> None:
           if self._timeout is not None:
               self._timeout.cancel()
               self._timeout = None


   guard = HeartbeatGuard(seconds=30)

Call ``guard.close()`` when the application-specific owner releases the
component. A callback may also be an ``async def`` function. After one timeout,
the callback is not repeated until ``dataEvent`` emits again and begins a new
inactivity position.

Market-aware timeout in a custom Atom
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``MarketDataTimeout.from_atom()`` when stale data should be interpreted
using the Atom's Contract session and Haymaker's supervisor policy. Construct
it on every ``onStart()``: Haymaker cancels the previous workload's
market-data timeouts before the next workload generation starts.

.. code-block:: python

   from typing import Any

   import eventkit as ev
   import ib_insync as ibi

   from haymaker.base import Atom
   from haymaker.components import MarketDataTimeout


   class CustomMarketFeed(Atom):
       """Forward one external market-data event into an Atom pipeline."""

       def __init__(
           self,
           contract: ibi.Contract,
           update_event: ev.Event,
       ) -> None:
           super().__init__()
           self.contract = contract
           self.update_event = update_event
           self.update_event += self.onUpdateEvent
           self._timeout: MarketDataTimeout | None = None

       def onStart(
           self,
           data: Any,
           source: Atom | None = None,
       ) -> None:
           self._timeout = MarketDataTimeout.from_atom(
               self,
               self.update_event,
               key="quotes",
           )
           super().onStart(data, source)

       def onUpdateEvent(self, update: Any) -> None:
           self.dataEvent.emit(update)


   updates = ev.Event("vendor quotes")
   feed = CustomMarketFeed(
       ibi.Future("ES", exchange="CME"),
       updates,
   )

Omitting ``seconds`` uses the runtime ``timeout:`` configuration. Passing
``seconds=15`` overrides only the interval; the configured ``restart`` or
``log`` action still applies. ``from_atom()`` requires qualified Contract
details and the bound supervisor callback, so call it from ``onStart()`` or
later rather than during module-level pipeline construction.

.. autoclass:: haymaker.components.EventTimeout
   :members: arm, cancel

.. autoclass:: haymaker.components.MarketDataTimeout
   :members: from_atom, cancel

Bar-object aggregation
----------------------

:class:`~haymaker.components.BarAggregator` incrementally feeds completed
``BarData`` objects through an eventkit bar filter and emits the resulting
``BarDataList``. Use this family when downstream components should continue to
operate on IB bar objects. When ACTIVE changes, adjustment matches the last
accepted source close to the new expiry at exactly the same timestamp.
Grouped bars retain their opening labels. Missing overlap stops adjustment
before history changes. A timestamp match alone does not establish a traded
spread. If a group spans a roll, its completed average weights adjusted old
prices and unadjusted new prices by their respective volumes.

.. autoclass:: haymaker.components.BarAggregator

.. autoexception:: haymaker.components.aggregators.WrongStreamer

Bar filters
~~~~~~~~~~~

The filter objects below group source bars and retain their output
``BarDataList``. ``NoFilter`` preserves one output bar per input bar.
``TimeBars`` is a live timer-driven event operator and cannot be used as a
``BarAggregator`` filter because historical backfills do not follow wall-clock
timer boundaries.

.. autoclass:: haymaker.components.CountBars

.. autoclass:: haymaker.components.VolumeBars

.. autoclass:: haymaker.components.TickBars

.. autoclass:: haymaker.components.TimeBars

.. autoclass:: haymaker.components.NoFilter

DataFrame aggregation
---------------------

:class:`~haymaker.components.FuturesPandasAggregator` is the parallel,
futures-only DataFrame pipeline. It combines current ``BarDataList`` snapshots
with stored history, acquires missing previous futures contracts, stitches a
continuous series, periodically saves it, and emits the complete DataFrame. By
default it resolves the runtime store configured by
``market_data_store.library`` after connecting to its streamer. Set
``HistoricalDataStreamer(datastore=True)`` to use that same cached store for
persisted-endpoint lookup and shorter subsequent IB requests. The aggregator
adopts the request settings from its connected streamer, so both components
resolve the same store.

The default store identity includes the Contract, bar size, ``whatToShow``, and
``useRTH`` policy, so incompatible historical series cannot share one symbol.
``FuturesPandasAggregator`` does not support disabling its datastore; use
``save_frequency=0`` only to disable periodic saves, not history reads or
broker-backfill writes. Periodic saves are best effort: a timer tick is skipped
while an earlier save remains in progress, and a failed save is logged before
the next complete-frame attempt retries the unsaved tail.

The DataFrame components are public from both
``haymaker.components.dataframe_aggregators`` and the package-level
``haymaker.components`` toolbox.

The DataFrame groupers recalculate their complete output from each cumulative
input frame and emit only when a new group has completed. ``CountGrouper``
uses a fixed number of source rows, ``VolumeGrouper`` and ``TickGrouper`` use
cumulative thresholds, and ``TimeGrouper`` uses pandas time buckets. The final
incomplete group is withheld. Time grouping also omits empty buckets and waits
for a row in the following bucket before treating the previous one as complete.
Grouped rows use first/max/min/last OHLC, summed volume and ``barCount``, a
volume-weighted ``average``, and the last value of any other column.
No pass-through grouper is needed: connect ``FuturesPandasAggregator`` directly
to the next component when no regrouping is required.

.. autoclass:: haymaker.components.FuturesPandasAggregator

.. autoclass:: haymaker.components.CountGrouper

.. autoclass:: haymaker.components.VolumeGrouper

.. autoclass:: haymaker.components.TickGrouper

.. autoclass:: haymaker.components.TimeGrouper

.. autoexception:: haymaker.components.dataframe_aggregators.MissingStreamerParam

Signal models
=============

:class:`~haymaker.components.SignalModel` is the general structured Signal
producer. A custom model implements ``calculate_signal(data)`` and returns a
:class:`~haymaker.components.SignalCalculation` containing only its calculated
value, optional metadata, and optional observation time. The framework supplies
the configured signal, resolved Contract, SignalType, and ``created_at`` when it
constructs the immutable Signal. Override ``validate_signal_value()`` to impose
model-specific restrictions beyond the standard finite-value checks.

.. code-block:: python

   class ThresholdModel(SignalModel):
       threshold = 100.0

       def calculate_signal(self, observation):
           return SignalCalculation(
               value=1 if observation.price > self.threshold else 0,
               metadata={"threshold": self.threshold},
               as_of=observation.time,
           )

:class:`~haymaker.components.PandasSignalModel` provides dataframe
conveniences: implement ``df(data)`` and return the complete calculated
dataframe. By default, ``signal_fields="signal"`` selects a scalar from the
last row. A two-field tuple such as ``signal_fields=("in", "out")`` creates
``SignalPair(entry=..., exit=...)``. The index becomes ``as_of`` when
datetime-like. ``metadata_fields=None`` copies all non-signal fields into
metadata, an empty collection copies none, and an explicit collection selects
only those fields. The last returned row is authoritative: the user calculation
owns ordering, duplicate handling, and correctness.

Override ``row_to_calculation(row)`` when the standard field selection cannot
express the required conversion. The override returns only
``SignalCalculation``; it cannot replace framework-owned Signal identity.
``persistence=False`` disables calculation history. ``persistence=True`` uses
the runtime default configured by ``signal_persistence.library``. The standard
implementation records history under
``{signal_key}_{ACTIVE.localSymbol}_{run_started_at}``: the first accepted save
writes the complete frame and later saves append only new rows. A NEXT-only
futures change does not rotate history.

Persistence work is queued before Signal emission so the accepted
``audit_symbol`` can be included in metadata; no storage I/O is awaited. If the
queue cannot accept the work, Haymaker logs the failure and emits the Signal
without that reference. Calling ``create_signal()`` directly performs no
persistence. When saving is enabled, the calculated dataframe must not be
mutated after queue acceptance.

Custom market-data stores and Signal persistence policies are described in
:ref:`advanced-storage-configuration`.

.. autoclass:: haymaker.components.SignalCalculation

.. autoclass:: haymaker.components.SignalModel
   :members: calculate_signal, create_signal, validate_signal_value, onData, select_signal_contract

.. autoclass:: haymaker.components.PandasSignalModel
   :members: df, row_to_calculation, calculate_signal, create_signal

Signal execution processing
===========================

Binary processors use ``Book.signal_direction(signal_key)``. While an order,
its deferred callback or a signal roll is pending, the accepted target sets
the direction for processing and intent validation. During a reversal from
long to short, STATE zero cancels the pending short before it opens. Without
pending work, processors use effective quantity so a suppressed order can
retry. Values must be exactly ``-1``, ``0``, or
``1``. For scalar input, STATE zero requests flat and EVENT zero is ignored.
Matching direction is suppressed. ``OpposingSignalPolicy.CLOSE`` closes first;
``REVERSE`` reverses immediately.

``BinaryEntryExitSignalProcessor`` consumes a SignalPair. It consults only the
entry value while flat and only the exit value while positioned. An opposing
exit closes and never reverses directly. STATE exit zero closes; EVENT exit
zero is ignored.

Either processor can set ``respect_blocked_direction=True``. A protective
STOP_LOSS or TAKE_PROFIT that completely flattens a position establishes the
block. Opening in the blocked direction is suppressed, opening in the opposite
direction is allowed, and its first actual fill clears the old block. Ordinary
CLOSE and ROLL fills do not alter it. The model checks the saved policy
again before opening. If the opposite entry is cancelled without a fill,
a pending reversal cannot reopen the blocked direction.

.. autoclass:: haymaker.components.BinarySignalProcessor
   :members: process

.. autoclass:: haymaker.components.BinaryEntryExitSignalProcessor
   :members: process

.. autoclass:: haymaker.components.OpposingSignalPolicy

Portfolio boundaries
====================

The dedicated signal execution flow uses a processor, allocator wrapper, and bracket
model:

.. code-block:: text

   SignalModel
       -> BinarySignalProcessor
       -> PortfolioWrapper(FixedSizeAllocator)
       -> BracketExecutionModel

``PortfolioWrapper`` accepts only PositionRequest, calls the narrow
``PositionAllocator.target_for()`` protocol, and emits at most one target. The
allocator preserves signal, Contract, and metadata; the wrapper owns transfer
of the request's mandatory intent to the target.

.. autoclass:: haymaker.components.PositionAllocator
   :members: target_for

.. autoclass:: haymaker.components.FixedSizeAllocator
   :members: target_for

.. autoclass:: haymaker.components.PortfolioWrapper
   :members: onData

Account-wide allocation uses a contract Portfolio:

.. code-block:: text

   multiple Signal paths
       -> Portfolio
       -> ExecutionRouter
       -> SerialTargetExecutionModel

Implement ``process(signal)`` to update Portfolio state and return zero or more
absolute targets for concrete Contracts. It must omit signal execution
``signal_key`` and intent. Portfolio owns allocation among expiries: a target
for NEXT never implicitly reduces a holding in ACTIVE. Emit a separate ACTIVE
target to reduce it. The optional ``signal_keys`` collection rejects unknown
signal keys. Base Portfolio does not batch, debounce, time out, or
interpret ``as_of``; concrete policies own those decisions.

.. autoclass:: haymaker.components.Portfolio
   :members: process, positions_for_contract_spec

Portfolio accounting and optional state
---------------------------------------

Use ``self.book.positions.filled_quantity(contract)`` for filled quantity in an exact
Contract and ``self.book.orders.active(contract=contract)`` for working orders.
``self.positions_for_contract_spec(signal.contract)`` returns filled quantities
across all registered members of that contract_spec, including held past expiries.
The query requires initialized registry membership. Neither desired targets
nor working quantities are actual fills.

Both execution modes use the same maintained Contract positions. These queries
read current state; they do not scan historical executions or contact IB.
``self.book.positions.by_contract()`` returns a new mapping of all non-flat net
filled positions by concrete Contract. For individual signal execution positions, use
``self.book.positions.for_signal(signal_key)`` instead.

In contract mode, allocation to each ``signal_key`` belongs to your Portfolio.
Net fills cannot determine how much of a combined broker position belongs to
each input. Keep that allocation mapping yourself.

``PortfolioStateMixin`` optionally supplies explicit ``load_state()`` and
``save_state(mapping)`` methods backed by Book. Declare ``portfolio_key``, load
before consuming inputs, and save your normalized allocation mapping when it
changes. Base Portfolio has no mandatory persistence. For an independent store,
override those methods or omit the mixin entirely; see :doc:`storage` for
advanced storage ownership and lifecycle.

.. autoclass:: haymaker.components.PortfolioStateMixin
   :members: load_state, save_state

Execution completion feedback
-----------------------------

ExecutionModel's ``dataEvent`` reports acceptance, not completion.
``targetReachedEvent`` reports a converged PositionTarget after Book reflects
the fills. It also travels upstream through Atom's normal ``onFeedback`` path;
ExecutionRouter forwards model feedback to the connected Portfolio.

Override ``Portfolio.onFeedback(target, *args)`` to implement sequencing such
as closing A before requesting B. Check the concrete Contract, quantity and
target creation time against your own pending allocation. Contract execution notifications contain
only persisted target fields. Signal execution also includes decision metadata. They may repeat
after restart, so feedback policy must be idempotent. Book queries remain the
recovery authority if a notification was missed. This is an extension point,
not a built-in cross-Contract allocation algorithm.

Execution and routing
=====================

Each execution model declares which positions it manages. For a custom
:class:`~haymaker.components.ExecutionModel`, import ``ExecutionMode`` from
``haymaker.components`` and set the class attribute ``mode = ExecutionMode.SIGNAL``
or ``mode = ExecutionMode.CONTRACT``. During construction the first model
establishes ``controller.execution_mode``. Subsequent models must agree, even
if the strategy trades only stocks or opts out of automatic rolling.

Execution models have stable configured names used for recovery. They persist
the newest target, inspect Book quantity and working orders, and derive the
next order rather than replaying stale intent.

:class:`~haymaker.components.SerialTargetExecutionModel` manages each concrete
Contract independently, supports arbitrary same-side resizing, and permits at
most one active TARGET_ADJUSTMENT per conId. New targets supersede old targets
for that Contract, not for its whole futures series. Portfolio chooses which
Contracts to trade; execution does not substitute another held expiry.

:class:`~haymaker.components.BracketExecutionModel` manages one configured
``signal_key``. Initial targets require consistent intent, same-side non-zero
resizing is rejected, and each opening position gets a fresh ``position_id``.
A suppressed OPEN releases that ID and permits a retry. A confirmed
cancellation without fills releases the ID and withdraws the matching OPEN
target. A rejection of an OPEN, CLOSE or contract adjustment also withdraws
the decision that submitted it. A newer target remains in force. A later
decision can try again within the model's rejection limit.
A partial fill retains the original ID and inputs.
Protective brackets are attached only after the entry is completely filled.
The stop-loss is critical protection for every established position; a
take-profit is optional and its absence is not a synchronization failure.
Regular CLOSE orders join the active brackets' OCA group, allowing IB to cancel
the unfilled protective orders when any exit fills.
The close copies both the group and type from surviving exits. Each exit
must cover the remaining holding and agree on ownership and OCA terms.
Unresolved or incompatible exits prevent a competing close.

If an entry fills completely while Haymaker is offline, its model restores
missed initial brackets automatically after order/position reconciliation and
before the configured missing-bracket policy acts. It uses the held position's
saved calculation inputs (for example ATR), quantity-weighted execution price,
and the same configured bracket legs as a live entry. No new Signal or commission
report is needed. Keep the model's bracket configuration recovery-compatible
across restarts.

Book saves the concrete Contract, signed entry size and weighted price with
the complete OPEN fill. It records initial stop installation when Controller
registers the stop. Recovery can therefore distinguish a missed installation
from a lost stop after the entry and cancelled exits leave memory.
Registration alone does not establish broker acceptance. If IB rejects the
initial stop, Controller disables trading and requires review even under
``missing_brackets=ignore``. A later ordinary cancellation of a working stop
remains subject to the missing-bracket policy.

Custom legs that implement only the order calculation can use the saved
entry. A leg that overrides the Trade extraction or call method requires
the original entry Trade. Recovery stops if that Trade is unavailable.

Repeated recovery does not duplicate stops. A surviving take-profit supplies its
existing OCA group when the initial stop was never installed. An existing stop
is left untouched, and a missing optional take-profit alone is not repaired.

A partial stop-loss or take-profit fill reduces a satisfied target to the
signed quantity still held. Book retains the original entry basis and any
superseding decision. A working GTC order can outlast the execution history
available after reconnecting. For each working exit Haymaker subtracts its
accounted fills from the order size. Check each sibling separately. A partial
fill alone does not confirm that IB reduced the other order. Initial and
restored exits round absolute prices to the Contract tick. Book keeps the
unrounded weighted entry price.

An unfinished roll handles its own exits. A full protective exit sets the
target to zero and blocks re-entry in that direction for lock-aware processors.
An older mismatch without new fill evidence still requires review.

A working partial entry keeps its original order and target. On reconnect,
Book checks cached executions before releasing a cancelled entry's position
ID and protection inputs. A completed Trade can omit those executions.
If IB confirms cancellation of the remainder, Controller compares the fills
and held quantity with fresh broker positions. Book saves the signed quantity
and weighted entry price, reducing the original target to the quantity held.
Book preserves the decision timestamp to the microsecond across restarts.
The model accepts newer targets while Book saves the entry. It waits for
confirmation and installs protection before acting on a close, reversal or
waiting roll. A closed position receives no new brackets.

Missing entry evidence, ambiguous orders, unknown Contract ticks or a failed
stop submission can prevent initial installation. If initial recovery fails
during reconciliation, Controller disables trading and reports the signal.

For established positions, ``controller.missing_brackets`` defaults to
``ignore``. Use ``warn`` to report missing stops, ``remove`` to close an exposed
position or ``restore`` to replace missing configured exits. Under ``restore``,
the model keeps compatible exits and reuses their OCA group. When both legs
are missing, it submits the stop first and checks the holding and stop again
before submitting a take-profit. It leaves the target unchanged.

**A fresh trailing stop can give up protection.** A trail of 10 that reached
120 when the market rose to 130 restarts with a distance of 10. If the market
has since fallen to 125, the replacement has no stop level pinned to 120.
An adjustable stop also restarts in its initial form, even if IB had already
triggered the adjustment. Haymaker does not reconstruct the price path.

Keep the leg settings and Contract tick sizes compatible across restarts
and rolls. The model uses the held position's saved inputs, weighted entry
price and cumulative signed roll spread. If the original expiry has left
the registry, the held Contract supplies the rounding tick. A converted
position can have a valid stop but lack proof of its entry or roll spread.
Haymaker leaves a surviving stop alone. If it cannot safely restore a
required stop, reconciliation fails. A failed optional take-profit is
reported and the stop stays in place.

After a failure, check the broker position, working exits, quantities, OCA
group and rejection message against the signal and position ID in Book.
Resolve any discrepancy before resuming. A rejected replacement stays in
Book for review so a restart cannot keep resubmitting it.

The model registers that signal for Controller-owned futures rolling by
default. A strategy that intentionally manages its own signal execution roll can opt
out at construction time:

.. code-block:: python

   execution = BracketExecutionModel(
       "intraday_es",
       stop=FixedStop(10),
       auto_roll_futures=False,
   )

Contradictory roll settings for the same ``signal_key`` are rejected during
strategy construction.

.. autoclass:: haymaker.components.ExecutionMode

.. autoclass:: haymaker.components.ExecutionModel

.. autoclass:: haymaker.components.SerialTargetExecutionModel

.. autoclass:: haymaker.components.BracketExecutionModel

Futures rolling
---------------

Controller owns the one daily UTC schedule, stale-holding discovery, and startup
recovery coordination. It delegates broker work to exactly one process-wide
:class:`~haymaker.components.FutureRollExecutor` matching the execution models'
registered mode. A custom executor must support that same mode.

ContractRegistry supplies the futures-series identity from the registered
contract_spec and qualified contract-detail chain. The default
:class:`~haymaker.components.PastToActiveRollPolicy` moves only
``selector.past_contracts`` into ACTIVE; NEXT and all later eligible expiries
are retained. FutureRoller persists ``RollState`` before any broker order and never infers
series membership from symbol, exchange, or multiplier alone.

Before sending a signal roll spread, the executor waits for Book to confirm
``SUBMITTING_ROLL``. Book saves the broker order ID and its roll registration
together. If startup finds the intent alone, automatic recovery stops.
Check the account and API client, both expiries, the submission time,
broker order history and executions against the saved generation and
participants. Resolve the registration offline before resuming. Matching
net positions or an empty open-order list cannot rule out a submission.

Custom triggers and destinations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Supply ``roll_policy=`` to either execution model to customize the trigger and
destination without replacing durable execution. A bracket policy applies to
its signal; a contract execution policy applies to that model's concrete holdings.
``auto_roll_futures=False`` remains the signal execution opt-out. Policies receive a
full selector evaluated at the current check time, without changing the graph's
ACTIVE/NEXT selection. For example, roll twenty business days before the
holding's roll day into its successor:

.. code-block:: python

   import pandas as pd
   from haymaker.components import FutureRollPolicy, RollDecision

   class EarlyRoll(FutureRollPolicy):
       def plan(self, holding, selector, *, now):
           chain = selector.all_contracts
           index = next(i for i, item in enumerate(chain)
                        if item.contract.conId == holding.contract.conId)
           held = chain[index]
           trigger = held.roll_day - pd.offsets.BusinessDay(20)
           if now.replace(tzinfo=None) < trigger:
               return None
           # A missing successor raises rather than selecting an arbitrary expiry.
           return RollDecision(
               destination=chain[index + 1].contract,
               occurrence=f"early-{held.roll_day:%Y-%m-%d}",
           )

Use your trading calendar instead of pandas' weekday calendar where holidays
matter. A fixed schedule should use a stable ``occurrence`` label for that
scheduled event. Completed occurrence markers survive restart and prevent
rolling its replacement again on every check. With no label, the trigger must
become false after rolling. Each decision moves a whole holding to another
qualified member of the same registered series; it is not a general spread
allocation API. When several expiries are due, later expiries are handled first.

Controller already checks daily. A user-owned scheduler on the event loop may
call ``controller.future_roller.roll()`` more often; do not create a new timer
on every reconnect. Accepted endpoints are persisted: recovery resumes them
without reevaluating the policy.

.. autoclass:: haymaker.components.FutureRollPolicy
   :members: plan

.. autoclass:: haymaker.components.PastToActiveRollPolicy

.. autoclass:: haymaker.components.RollDecision

Durable execution
~~~~~~~~~~~~~~~~~

In both execution modes, each aggregate BAG execution moves the filled
quantity out of the old expiry and into the destination. Book uses the
weighted average of those executions for the spread price. Leg details
can arrive in either order, even after ``Filled``. Book validates and
saves them for commissions and audit. They leave both holdings and the
spread price unchanged.

If recovery finds only leg executions, Book accounts for each observed
movement on its own expiry. The roll can advance only when both legs
account for the full spread quantity. The aggregate moves exposure immediately.
Both execution modes wait for the order to finish and for the full spread
quantity and price before transferring targets or installing replacement
exits. Leg details and fees can arrive later.

:class:`~haymaker.components.ContractFutureRollExecutor` waits for active
TARGET_ADJUSTMENT work on both roll endpoints, reads the filled quantity,
and submits a calendar-spread BAG. A durable target-transfer snapshot makes the
old target zero and adds its target to the destination. Reapplying that snapshot
after recovery preserves newer explicit targets, including decisions made
within the same millisecond. Both expiries stay reserved if the roll blocks.
Holdings in other expiries remain independent. Custom executors can override
``target_transfers()`` without replacing the broker execution sequence.

An optional Portfolio callback can subscribe to
``controller.future_roller.completedEvent``. It receives the completed
``RollState`` after Book has accounted for the movement and applied target
transfers. Use its concrete endpoints to update your signal allocation model
and save your normalized Portfolio state if required. This notification is not
a durable message queue: on process recovery, reconcile allocations with Book's
latest targets and holdings instead of requiring an old callback to replay.
Ordinary upstream ``targetReachedEvent`` feedback remains a PositionTarget.
Target verification waits for roll sequencing (within its configured retry
limit), but does not wait for standing protective stop/take-profit orders.

:class:`~haymaker.components.SignalFutureRollExecutor` preserves
``signal_key`` and ``position_id`` while processing logical positions serially.
The executor sums the signed quantities of signals due for the same pair of
expiries. It buys one spread order for a positive sum and sells for a negative
sum. For example, +3 and −2 require a BUY of 1. The two signals keep their
full sizes and separate exits. Opted-out holdings count toward the broker
comparison on both expiries and stay in place.

A nonempty group with zero net uses one observed spread price. If all signals
closed while waiting, the group needs no quote or BAG. A traded
group uses the same quantity-weighted execution price for every holding.
Partial fills delay all transfers. Before requesting cancellations, the
executor confirms a checkpoint with the entire group's working exits.
Reconnecting cannot bypass a pending write. The executor waits for every
cancellation and compares both expiries with fresh broker positions.
Only then can it confirm the separate BAG submission checkpoint.
Only the live continuation that requested this checkpoint can send the BAG.
An interruption before registration requires broker review.

Holdings lack their cancelled brackets until replacement. An old exit fill
stops the roll. Check both expiries, outstanding orders, executions and saved
terms before intervening. A confirmed zero-fill BAG rejection triggers
automatic restoration on the original expiry after a fresh position check.
The roll remains blocked for review even after confirmed restoration.
A cancellation alone, missing evidence or a partial execution cannot
authorize restoration.
After transferring the logical holdings, the executor confirms the batch
checkpoint and sends each signal's exits consecutively with normal transmission.
It sends the stop first if present. A lone take-profit gets its own fresh
OCA group. An established holding without exits rolls without submitting
either leg. Controller then applies the configured missing-bracket policy.

A satisfied signal target follows its holding to the destination. A flat
decision, reversal or separately selected expiry stays unchanged. If a past
roll left a target on an expired Contract, compare its decision time,
quantity and Contract with the holding and broker executions before offline
repair. Startup still requires a qualified target Contract.

After the entire signal roll completes, Controller notifies the models and
requests reconciliation before further discovery. The destination receives
the usual bracket policy check after pending adjustments settle.

The signed spread is the new expiry's price minus the old expiry's price.
The executor adds it once to fixed stop and limit prices, explicit trailing
stop levels, triggers and adjusted stop prices. Trailing distances, percentages
and offsets stay unchanged.
Zero and negative levels count as prices. A trailing exit carries its
distance and any explicit stop level available to Haymaker. IB can move
the trail without exposing its new level on the Trade. A replacement can
therefore start a new trail. Check the working stop in TWS if continuity
of the trail matters. Book keeps the original entry price and a cumulative
signed adjustment. To recover entry-relative terms, calculate the original
leg first, then translate its absolute prices by that adjustment.

Before submitting work, bracket rolling waits for OPEN, CLOSE and emergency
orders of all participants, then refreshes their quantities together from
Book. If an OPEN finishes while the roll waits, the model installs its
initial stop on the held Contract. The roll verifies that stop and waits
for acknowledgement of any submitted exits before requesting cancellations.
If a position closed while waiting, the executor still confirms cancellation
of its outstanding exits. It never copies or restores them.
A changed position identity blocks submission. Once submitted, the group
stays fixed through restarts and target changes. A cancelled partial
requires review. Check actual executions on both expiries before resolving
it offline.

Book records the roll generation on each spread and replacement. A single
signal keeps its signal key and position ID. A shared spread records each
nonzero signal, position ID, owning model and signed quantity in
``OrderInfo.params["roll_signals"]``. Its single-owner fields are empty.
The blotter and offline execution audit retain the membership alongside
the actual broker executions and fees. Each replacement exit belongs to
its own participant.

For an unfinished signal roll, physical exposure includes
the group's starting quantity, subsequent position fills and signed movement
on each expiry. A blocked roll still counts toward exposure.

Finish any signal rolls before upgrading. An unfinished record without
per-signal bracket evidence requires offline review. Completed schedule
markers remain valid. A pending cancellation still counts as outstanding.

The executor obtains the zero-net quote before cancellation. Recovery
waits for cancellation confirmation and checks any
registered replacement before submitting another order. An absent exit alone
cannot confirm cancellation. Completion releases these temporary inputs and
retains the schedule markers. Book saves contract target transfers with
completion, so an interrupted write can resume without repeating the transfer.

The built-ins are used automatically. Supply a custom, process-shared executor
only when its persisted stages and recovery behavior are intentionally
compatible:

.. code-block:: python

   roll_executor = ContractFutureRollExecutor(name="index_future_roll")
   execution = SerialTargetExecutionModel(
       name="index_targets",
       future_roll_executor=roll_executor,
   )

Synchronization back-reports Fill evidence before resuming an incomplete roll.
A missing executor, changed mode or executor name, lost roll evidence, an
ambiguous submission, or explicit ``BLOCKED`` state fails closed. Process
shutdown warns about incomplete roll work; preserve the mode and executor name
until it completes or is reviewed.

Each signal gets a separate OCA group. A partially executed exit transfers
only its working remainder. If a sibling still covers the original size,
the roll waits for a resize or cancellation. A new fill during cancellation
blocks the roll. Both transfer and restoration check ownership, working
quantity and direction and wait for PreSubmitted or Submitted. A conflicting
group or unknown working order on either expiry blocks the roll.

Haymaker submits the saved exit settings. For an existing Trade,
``ib_insync`` can retain the original time in force, permission to trade
outside regular hours, OCA settings and adjustable parameters. The cached
values cannot confirm which settings IB accepted.
Once executions close the position, the executor requests cancellation of
any live sibling even if the Filled status has yet to arrive. It verifies
both outcomes and compares fresh positions on both expiries before release.
If the connection drops during cancellation, the executor stops the batch
and resumes from the saved roll and current broker orders after reconnecting.

A confirmed rejection of a destination exit without fills leaves that leg missing.
The executor continues with any other saved leg. Controller applies the
missing-bracket policy after completion. A rejected initial stop always
requires review. An unresolved replacement must never be resubmitted solely
because its ID is missing. A partial replacement fill during transfer or an
old exit filling during cancellation blocks the roll. Compare both expiries,
the working remainder and the accepted target before resuming.

For an interrupted roll, check the following before authorizing any repair.

* Match each captured order ID to its signal, position, expiry and role.
  Check cancellation status and executions for both siblings. An empty
  open-order list cannot establish cancellation.
* Verify the BAG identity and all fills, including explicit legs. Compare
  the two physical quantities with Book, including opted-out positions.
  Record any unprotected holding and check working quantities against its
  actual size. Never assume that OCA reduced a sibling after a partial fill.
* For a batch interrupted after its checkpoint, check every submitted
  reference and registered ID. A missing registration requires review.
  Confirm the correct expiry, price, quantity and OCA membership. A
  restored old-expiry order never counts as a destination replacement.

The synthetic broker tests exercise callback ordering, interrupted writes
and recovery. They cannot establish how a live exchange will handle a late
OCA member or how quickly IB will acknowledge a cancellation.

.. autoclass:: haymaker.components.FutureRollExecutor
   :members: holdings, create_state, advance, recover

.. autoclass:: haymaker.components.ContractFutureRollExecutor

.. autoclass:: haymaker.components.SignalFutureRollExecutor

.. autoclass:: haymaker.components.FutureRollStage

.. autoclass:: haymaker.components.RollHolding

.. autoclass:: haymaker.components.RollParticipant

.. autoclass:: haymaker.book.rolls.ProtectionTerms

.. autoclass:: haymaker.book.rolls.RollBrackets

Custom executors keep logical quantities on ``RollParticipant`` and signed
``old_movement`` and ``new_movement`` on ``RollState``. The participant
cursor tracks logical transfers. The group retains its order ID and price.

Settle earlier rolls and drain Book writes before upgrading. Startup
rejects unfinished records with participant-level movements, including
blocked rolls. Released schedule markers remain compatible. Before rollback,
settle new rolls and shared orders including outstanding fees, drain writes
and verify broker positions on both expiries. Recover interrupted work with
the version that created it. Preserve all roll and order evidence.

.. autoclass:: haymaker.components.RollState

Router rules are fixed and evaluated in declaration order; first match wins.
Without a default, unmatched targets fail closed. Current rules always select
the model; persisted ownership never overrides them. Before recovery, every
active contract ``TARGET_ADJUSTMENT`` must still select the model that submitted
it. A mismatch, ambiguous ownership, missing target state, or unroutable target
blocks that Router locally. It does not cancel orders or disable Controller
trading, and signal execution bracket roles are outside this check.

Held quantity and idle targets do not pin an old model. Startup computes all
idle contract-target reassignments from current rules before applying any of
them, then starts the models. Custom predicates used for recoverable execution
must therefore be deterministic from persisted ContractTarget fields:
Contract, target quantity, and target creation time. Metadata is
unavailable during reconstruction. Reusing a configured model name across deployments asserts
that the implementation and configuration remain recovery-compatible. Final
process shutdown logs unfinished ``TARGET_ADJUSTMENT`` orders so operators can
avoid changing routing or models until those orders finish.

.. autoclass:: haymaker.components.ExecutionRule

.. autoclass:: haymaker.components.ExecutionRouter

.. autofunction:: haymaker.components.contract_is

.. autofunction:: haymaker.components.symbol_is

.. autofunction:: haymaker.components.security_type_is

.. autofunction:: haymaker.components.exchange_is

.. autofunction:: haymaker.components.where

Bracket execution
=================

``BracketExecutionModel`` builds IB stop and take-profit orders from the
accounted entry price, held quantity, and validated protection inputs. The
legs' ``vol_field`` defaults to ``atr`` and must be present in PositionTarget
metadata. Custom legs that override Trade extraction or calling receive the
resident IB Trade. Its status and session fills can lag Book accounting.
These legs require the resident Trade during recovery as well.

Built-in exits default to GTC and allow trading outside regular hours.
Global ``orders.stop`` and ``orders.take_profit`` override these defaults.
Constructor options take precedence, including explicit ``False``. For example,
to restrict the take-profit to regular hours even when the global setting
allows extended hours, use the following model.

.. code-block:: python

   model = BracketExecutionModel(
       "alpha", stop=FixedStop(2), take_profit=TakeProfitAsStopMultiple(2, 2),
       take_profit_order={"outsideRth": False},
   )

Omitting the option inherits the global value or the leg's default of
``True``. Legs control order type, side, quantity and calculated prices,
distances and triggers. The model sets the OCA group. Restored and copied
exits round translated absolute prices to the destination tick. Book retains
the full spread.

At acceptance, the model copies the decision into ``SignalTarget.metadata``.
Book stores it as ``target_metadata``. Each OPEN and CLOSE records that decision
in ``OrderInfo.params["metadata"]``. For example, a CLOSE can record a new
``atr`` of 9 there while ``params["atr"]`` remains 5 for the held position.
Only validated protection inputs determine the brackets. Reserve ``metadata``
for the decision when choosing a leg's ``vol_field``.

A reversal uses the same decision and target creation time for the replacement
OPEN after restart unless the model accepts a newer target. Protective and
manual exits retain their own roles. Conversion keeps legacy parameters and
leaves unavailable decision metadata empty.

Use string keys and nested mappings, lists, strings, bytes, booleans, signed
64-bit integers, floats, ``None``, or Python ``date``, ``datetime`` and ``time``
values. Dates and times retain their ISO representation, including any UTC
offset. Literal strings stay strings. Keys cannot contain a null character or
match an ib_insync export or the codec markers ``__date__``, ``__datetime__``
and ``__time__``. The model rejects unsupported values, nesting beyond 64
levels and metadata over 1 MiB in BSON before it replaces the accepted target.

.. autoclass:: haymaker.components.AbstractBracketLeg

.. autoclass:: haymaker.components.FixedStop

.. autoclass:: haymaker.components.TrailingStop

.. autoclass:: haymaker.components.AdjustableTrailingFixedStop

.. autoclass:: haymaker.components.AdjustableFixedTrailingStop

.. autoclass:: haymaker.components.AdjustableTrailingStop

.. autoclass:: haymaker.components.TakeProfitAsStopMultiple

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

Book stores orders, state and optional blotter rows in ``orders``, ``state`` and
``blotter``. Each ``signal_execution:{signal_key}`` holds at most one position,
its accepted target, protection and direction block. Protective flattening
clears the opening target in the same operation as the fill. A reversal keeps
held protection inputs separate from the next opening's inputs.

Each ``contract_execution:{contract_spec_key}`` groups positions and targets
under the snapshotted declaration. A December holding of +2 and a March holding
of +1 total +3. Closing December leaves March at +1. A roll of both December
contracts into March leaves March at +3. A newer explicit March target wins
over a planned transfer. Orders use registered membership, including both
endpoints of a roll. Changing ACTIVE or NEXT never changes ownership.

Live startup publishes the registered mode in ``book:current`` even when flat.
Book retains the verified account across restarts. A conflict prevents strategy
startup. See :doc:`storage` for current-state reads.

A live execution without a registered order stops trading for offline review,
even if the account nets flat. The sole exception is a verified full manual
close. Controller requires a negative TWS order ID, the reconciled account
and an opposite order for the entire holding on one concrete Contract.
Signal execution also requires a unique signal and position ID. Offsetting
owners, an unfinished roll, a competing adjustment or an intentional reduction
require review. A zero order ID can only rebind through a known permanent ID.

For example, a sell order for five against a long holding of five can fill
in two executions of three and two. After the first execution Book shows two
remaining and keeps the accepted target. Convergence pauses for that holding
across restarts. A cancelled remainder or terminal shortfall stops trading.
An order for only three requires review on its first live execution.

The final fill sets the target to zero for that signal or concrete Contract.
Other expiries retain their targets. A signal close clears protection inputs
and preserves the direction block. Controller cancels that position's remaining
exits. An earlier partial stop fill reduces the size you need to close.
A competing exit during the manual close requires review. If the workload
stops before cancellation, reconciliation resumes it. Book keeps the exit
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

An explicit reset retains order evidence and a cutoff for delayed executions.
Book logs an execution timestamp at or before a reset, correction or position
change at INFO. A previously unseen execution can still change exposure, even
if it is genuinely old. Timing alone cannot establish whether a correction
already accounted for it. Reconciliation still checks the broker position.

One ordered critical ``DRAIN`` writer saves order evidence before dependent state.
Its first failed write stops dependent work and prevents new broker submissions.
Startup completes any prepared replacements in ``pending_write_targets`` before
loading the owners. Neither startup nor ordinary position queries replay fills.

Injected ``AbstractBaseSaver`` backends must raise on failure and return aware
UTC datetimes. Startup repairs complete before the runtime loop starts.
Rebinding preserves accepted broker IDs. The writer orders changes by revision
so a shorter Trade log after reconnect cannot suppress a fill or a late fee.
Existing orders with a legacy ``priority`` field remain readable. The next
replacement drops that field. An earlier writer that requires ``priority``
cannot update those orders. Before considering a rollback, preserve the
current records and follow :ref:`execution:Cutover and rollback`. A backup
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
Preserve the order identity, account, side and quantity. A local Modify event
records a request. Haymaker rejects size changes before sending them. To
change exposure, submit a new target through the execution model. Wait for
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
size, surviving exit IDs and Book and broker quantities. Controller cannot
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
positions and surviving exits again before releasing the order.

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
to every new submission, including each protective child, replacement and reset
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

A **reset** closes all open positions and cancels pending orders. Request it
with ``--reset`` or ``controller.startup.reset``. Controller executes the reset
through ``Controller.execute_reset()``. It waits briefly for cancellations,
then attempts liquidation even if some cancellations remain unconfirmed.

Controller clears Book only when all pre-reset orders are terminal, each
required liquidation has finished with accounted executions covering its full
size, and a fresh broker position request confirms flatness. Commissions can
arrive later. Cached positions can guide a residual close if a request fails.
Only the final fresh request can confirm flatness.

On failure, Controller disables trading and retains the reset flag and recovery
state, including any fills that occurred during the attempt. It does not retry
an accepted liquidation automatically.

``Controller.execute_emergency_reset()`` (also requested by ``--nuke``) disables
trading before cancelling orders and submitting closes for cached broker
positions. It bypasses normal submission policies, but order registration and
persistence checks still apply. It does not verify completion or clear Book
state. Broker and persistence failures propagate with trading left disabled.

:class:`~haymaker.controller.Controller` owns broker submission/cancellation,
immediate OrderInfo registration, status and rejection handling, Fill and
commission processing, Trade rebinding, blotter attribution, aggregate broker
reconciliation, target verification and futures-roll coordination.
Target verification waits up to the configured retry limit for OPEN, CLOSE,
TARGET_ADJUSTMENT and pending rolls on the same signal or Contract.
Standing stops and take-profits do not delay the check. Controller skips
superseded targets and compares current targets with Book holdings.

Controller processes open order, status, modification, execution and commission
callbacks synchronously during startup, reconciliation, trading and workload
shutdown.
Each fill updates Book and queues its writes before the next callback runs.
Book checks live and recovered executions against the same ordered
``OrderInfo.fills``. A repeated execution can supply a missing fee without
moving the holding again. Book saves new fills and the resulting absolute
position together. Broker work such as cancelling protection runs afterward. A conflicting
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
never reads past rows. A cold start skips orders already marked ready.
A crash can lose a queued row or duplicate one if the report reached storage
before the order write. Use Book evidence for recovery.

Scheduled and custom futures-roll checks defer while disconnected, during
reconciliation, or before successful reconciliation of the current workload.
A cached quantity mismatch defers discovery until reconciliation succeeds.
Repeated checks share the pending comparison. Outstanding adjustments and
their callbacks stay active. A disconnect suspends the workload.

With ``missing_brackets=remove``, required protection is checked against the
position's contract, side, identity and remaining stop quantity. Optional
take-profit absence is permitted. Emergency closes share the surviving exits'
OCA group. Incompatible exits must first confirm cancellation within
``broker_request_timeout``; otherwise reconciliation fails without submitting
an independent close. Controller compares fresh positions after cancellation.
Active entries, closes and rolls retain their sequencing.

Remediation disables trading. The final emergency fill clears the target and
protection, preserving any direction block. If the protective exit fills
first, its normal direction block applies. The signal stays flat until a new
target arrives. An incomplete emergency close blocks startup. Check the
remaining position and broker orders before resuming.

Only one account/subaccount is supported per process. Broker position comparison
uses account and concrete conId. Multiple managed accounts, snapshots or order
records spanning accounts, and account changes across reconnects are rejected.
During reconciliation, Haymaker uses session and completed Trades for
lifecycle evidence. It imports known executions and fees from those Trades,
the session cache, and the execution history response. The library can
populate cache entries during a history request without emitting a live
execution or commission event. Each sync cycle requests completed orders for
missing terminal status and refreshes execution history once for known gaps.
``OrderInfo.required_quantity`` keeps the strongest verified quantity for
recovery. Book calculates the executed amount and price from the imported
executions. A matching position snapshot leaves a missing order's last status
and discrepancy available for review.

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
even with automatic correction enabled. A pending plan or a standing exit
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
  Correction aligns targets to the resulting quantities and clears
  position recovery inputs when flat. It must be followed by a clean fresh
  pass; ambiguous or unrecoverable state still fails. This is not a general
  repair mechanism for contract execution or corporate actions.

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

.. autoclass:: haymaker.book.Book

.. autoclass:: haymaker.book.OrderInfo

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
   :members: for_signal, for_contract, all

.. autoclass:: haymaker.book.rolls.RollStore
   :members: for_series, for_signal, for_contract, all

.. autoclass:: haymaker.book.portfolio.PortfolioStateStore
   :members: save, load

.. autoclass:: haymaker.controller.Controller
   :members: trade, cancel

.. _state-conversion:

State conversion
================

See :doc:`naming-migration` for strategy edits and the saved-field rename reference.

The standalone converter is dry-run by default and never modifies its source.
Select the actual legacy snapshot collection from the old profile's
``state_machine.strategy_collection_name`` (the CLI default is ``strategies``):

.. code-block:: bash

   python scripts/migrate_components_state.py \
       --source-db legacy_haymaker \
       --target-db fresh_components \
       --strategy-collection models \
       --source-stopped

Before cutover, reconcile the old runtime, finish entries, closes, reversals and
futures rolls, then stop it and flush its persistence queues. Existing positions
may remain open with their protective orders. ``--source-stopped`` confirms this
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
Missing evidence leaves the basis unknown and preserves valid surviving exits.
Converted models use ``legacy:<signal_key>`` names. The adapted strategy must use those names and the same signal keys.
Settled targets equal held quantities. Converted orders retain historical fill evidence
and legacy accounting keys. Book takes the reconciled quantity directly from
the snapshot. Newer or explicitly unaccounted fills,
missing snapshot signals, duplicate identities, multiple accounts and working
non-protective orders are refused. Each held legacy position must have exactly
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
still reconciles the account and uses the configured mismatch policy. A protective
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
proposed repair with an isolated Book and verify holdings and protection.
A repair needs separate authorization. Require fresh broker reconciliation
on restart. Never reopen an archived order automatically.

Cutover and rollback
=====================

1. Verify the intended TWS username, API client ID, account, execution mode
   and selector membership for every held or working Contract. Check the
   strategy's signal keys and model names. Back up the source. Reserve a
   fresh target. Keep Flex recovery disabled until representative generated
   references have survived a round trip through the intended report profile.
   Check its execution coverage and time zone.
2. Reconcile the old runtime. Finish entries, exits and rolls. Verify standing
   protection, flush queued changes and stop the process. Confirm the final
   flush and ensure there is no other writer. Repeat the dry-run against
   the actual legacy snapshot collection. Resolve discrepancies before a
   separately authorized conversion. See :ref:`state-conversion`.
3. Require verified readback, the current schema and a successful isolated
   restore. Check outstanding orders, pending writes, manual closes and roll
   state. On the first startup leave restoration enabled. Do not use
   ``--cold-start`` to bypass restoration. Verify the broker's open orders,
   fresh positions and protection against Book before allowing strategy work.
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
exits. Elapsed time alone never authorizes retirement.
