***************
Live Components
***************

Start with :doc:`example` to choose between signal execution and contract
execution. Use :doc:`components` for constructors and override hooks and
:doc:`terminology` for names. See :doc:`recovery` for Book queries,
reconciliation and offline repair.

The live runtime supports one strategy module per Linux process. Compose
:class:`~haymaker.base.Atom` objects after the live runtime has installed a
ready ``RuntimeContext``. A supervised restart reuses the graph.
Use ``onStart`` for work that needs fresh Contract details or subscriptions.
Custom Atoms may pass any object. The built-in trading toolbox is
available from ``haymaker.components`` and uses structured frozen message
envelopes.

Atom composition
================

Atoms that consume data implement ``onData`` and explicitly emit through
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

Contract specifications and concrete Contracts
----------------------------------------------

Assign an ``ibi.Contract`` to ``atom.contract`` to register its specification.
Reading
``atom.contract`` resolves its current ``which_contract`` role. Reading
``atom.contract_spec`` returns the original declaration as a safe copy;
``atom.contract_selector`` exposes the initialized selector and raises if it
is not ready.

For futures, ``selector.nth_contract(0).contract`` is ACTIVE and index one is
the following eligible expiry. Index one is not necessarily NEXT: NEXT stays
at ACTIVE until the configured margin. Explicit nth requests raise when the
requested maturity is unavailable; NEXT retains its last-available fallback.
Wrappers also expose ``roll_day`` and expiry information.

A user-managed expiry can remain qualified after its roll day. If it is the
only member, you can still target that exact contract. No ACTIVE or NEXT
contract is available in that case.

The registry's ``contract_spec_for(contract)``, ``get_selector(contract)`` and
``contracts_for(contract)`` accept a declaration or qualified member. Membership
comes from qualification, not symbol guessing. Identical declarations share
registration; distinct declarations resolving to overlapping conIds raise.
The registry keeps declaration copies so qualification cannot mutate identity.

Ordinary Atoms default to ``ActiveNext.ACTIVE``. A streamer and its
aggregator use the same role. Both keep the subscribed contract until the
next workload starts, even if the registry advances to a new expiry.
Read ``atom.contract_details`` for that contract or
``atom.contract_registry.get_details(member)`` for another qualified member.

An execution model defaults to ``ActiveNext.NEXT``.
Each OPEN or increase resolves its own instrument when the model submits
the order. Pass ``which_contract=ActiveNext.ACTIVE`` to either built-in
model to open on ACTIVE. A role change leaves existing orders and holdings
alone. For example, switch to NEXT after submitting a September OPEN
inside the margin. That order, its stop and its CLOSE still use September.
A later OPEN can use December.

After qualification, compare the subscription and the automatic entry
candidate in the :ref:`signal-example` strategy. September can be open while
December is closed.

.. code-block:: python

   registry = streamer.contract_registry
   member = registry.get_contract(streamer.contract_spec, execution.which_contract)
   entry_details = registry.get_details(member)
   if entry_details is not None and streamer.contract_details is not None:
       print(streamer.contract_details.is_open(), entry_details.is_open())

Use :meth:`~haymaker.details_processor.Details.is_liquid` for liquid hours.
When a market is closed, :meth:`~haymaker.details_processor.Details.next_open`
returns the next scheduled opening or ``None`` if the schedule has no later
session.

The :ref:`futures-settings` apply to every instrument, including stocks.
With automatic rolling, SignalModel emits ``self.contract_spec`` and
execution accepts only a registered declaration. With user-managed
expiries, SignalModel emits the selected qualified ``self.contract``.
Override :meth:`~haymaker.components.SignalModel.select_signal_contract`
to choose another qualified member. The hook changes the observation's
instrument independently of the streamer's data and ACTIVE audit reference.

Trading messages
================

Contract execution sends each Signal directly to a Portfolio, which emits
zero or more PositionTargets. Signal execution adds a processing step.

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

:class:`~haymaker.components.PositionTarget` requests an absolute signed
quantity. Send zero to request flat. Omit the target to leave the last
decision in force. Execution validates the address against the qualified
registry, even when the declaration already has a ``conId``. Orders and
positions always use concrete contracts.

Contract execution omits ``signal_key`` and intent. Signal execution keeps
the ``signal_key`` and the request intent supplied by ``PortfolioWrapper``.
An OPEN selects the opening contract. CLOSE and brackets use the
signal's held contract. REVERSE closes it first, then resolves the new
opening under a fresh ``position_id``. Book keeps the holding's protection
inputs separate from the pending decision. A new address alone cannot
relocate a signal position.

Market-data components
======================

Streamers own Interactive Brokers subscriptions and emit broker objects while
the runtime is connected. Historical bars can feed the bar-object aggregation
family or the separate DataFrame aggregation family. Streamers are registered
process-wide during strategy import and started by the runtime.
The historical streamer waits for the next new bar before emitting completed
history. It skips a snapshot if the latest completed bar has a missing or
non-finite OHLC price or, for ``TRADES``, average. Check the INFO log for
the timestamp and fields. A later snapshot can still contain that bar.
The initial historical request uses ``timeout=0``. A long backfill by itself
does not time out the request. Stale subscription monitoring runs separately.

Event inactivity monitoring
---------------------------

:class:`~haymaker.components.EventTimeout` monitors any ``eventkit.Event`` and
calls a user callback once when one inactivity interval expires. Every source
emission moves the deadline. After a timeout, fresh source data rearms the next
interval. General event timeouts are user-owned: create positive intervals on
the running asyncio loop and call ``cancel()`` when the owning object ends.
Haymaker does not cancel them during a supervised workload restart.

:class:`~haymaker.components.MarketDataTimeout` adds a Contract's trading
session and supervisor restart policy. Streamers install it automatically.
Custom market-data Atoms should call ``MarketDataTimeout.from_atom()`` from
``onStart()`` or later, once Contract details and the supervisor callback are
available. A closed session pauses monitoring until the next open and then
starts a complete interval. Log-only mode waits for fresh data before rearming;
restart mode requests one workload rebuild and stays disarmed while that
lifecycle transition is handled. It stays disarmed even if another transition
already prevented the restart. Open sessions require data outside liquid hours too.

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
inactivity interval.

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

Bar filters
~~~~~~~~~~~

The filter objects below group source bars and retain their output
``BarDataList``. ``NoFilter`` preserves one output bar per input bar.
``TimeBars`` is a live timer-driven event operator and cannot be used as a
``BarAggregator`` filter because historical backfills do not follow wall-clock
timer boundaries.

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

``FuturesPandasAggregator`` emits its first usable snapshot. Only the four
groupers below use the first cumulative frame as a baseline without emitting.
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

Signal models
=============

:class:`~haymaker.components.SignalModel` is the general structured Signal
producer. A custom model implements ``calculate_signal(data)`` and returns a
:class:`~haymaker.components.SignalCalculation` containing only its calculated
value, optional metadata, and optional observation time. The framework supplies
the configured signal key, instrument, SignalType and ``created_at`` when it
constructs the immutable Signal. Override ``validate_signal_value()`` to impose
model-specific restrictions beyond the standard finite-value checks.

See :ref:`contract-example` for a complete subclass and its input Atom.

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

Signal execution processing
===========================

Binary processors use ``Book.signal_direction(signal_key)``. While an
adjustment, its deferred callback or a signal roll is pending, processors
and :ref:`intent validation <terminology:Target intent>` use the accepted
target if one exists. Otherwise they use effective quantity. A standing
bracket alone does not change this rule. During a reversal from long to
short, STATE zero cancels the pending short before it opens.

Values must be exactly ``-1``, ``0``, or
``1``. For scalar input, STATE zero requests flat and EVENT zero is ignored.
Matching direction is suppressed. ``OpposingSignalPolicy.CLOSE`` closes first;
``REVERSE`` requests the opposite direction in one decision. The model
closes the old holding before opening the new one.

``BinaryEntryExitSignalProcessor`` consumes a SignalPair. It consults only the
entry value for direction zero and only the exit value for either nonzero
direction. An opposing exit closes without reversing. A zero exit closes
for STATE and has no effect for EVENT.

Either processor can set ``respect_blocked_direction=True``. A bracket fill that
flattens the position establishes the block. Opening in the blocked direction is suppressed, opening in the opposite
direction is allowed, and its first actual fill clears the old block. Ordinary
CLOSE and ROLL fills do not alter it. The model checks the saved policy
again before opening. If the opposite entry is cancelled without a fill,
a pending reversal cannot reopen the blocked direction.

Portfolio boundaries
====================

In signal execution, connect the processor to the allocator wrapper and
then to the bracket model.

.. code-block:: text

   SignalModel
       -> BinarySignalProcessor
       -> PortfolioWrapper(FixedSizeAllocator)
       -> BracketExecutionModel

``PortfolioWrapper`` accepts a PositionRequest and calls
``PositionAllocator.target_for(request)``. Return one target preserving
the signal key, Contract and metadata, or ``None`` to suppress the request.
A zero OPEN is invalid. The wrapper transfers intent and the direction
policy. See :ref:`signal-example`.

In contract execution, share a Portfolio across the input paths.

.. code-block:: text

   multiple Signal paths
       -> Portfolio
       -> ExecutionRouter
       -> SerialTargetExecutionModel

Implement :meth:`~haymaker.components.Portfolio.process` to update your
allocation and yield zero or more absolute targets. In automatic operation
combine all contributions to an instrument in one target for its registered
specification. With user-managed expiries send a separate target for each
qualified contract you want to change. See :ref:`contract-example`.

The optional ``signal_keys`` collection rejects unknown signal keys. Your
Portfolio decides when to recompute and how to handle late observations.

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

See :ref:`storage:Custom Portfolio recovery` for explicit loading and
saving with :class:`~haymaker.components.PortfolioStateMixin` or an independent
store.

Execution completion feedback
-----------------------------

ExecutionModel's ``dataEvent`` reports acceptance, not completion.
``targetReachedEvent`` reports a converged PositionTarget after Book reflects
the fills. It also travels upstream through Atom's normal ``onFeedback`` path;
ExecutionRouter forwards model feedback to the connected Portfolio.

Override ``Portfolio.onFeedback(target, *args)`` to implement sequencing such
as closing A before requesting B. Check the target address, quantity and
creation time against your own pending allocation. Contract execution notifications contain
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

:class:`~haymaker.components.SerialTargetExecutionModel` permits one
outstanding TARGET_ADJUSTMENT per target address. A newer decision
supersedes the previous one while the current order or roll settles.
The model then recomputes the difference using actual holdings.

* With automatic rolling, one adjustment or roll reserves the entire
  specification. Increases use the model's selected role. Reductions
  trade the earliest held expiry first. A flat target closes every
  holding. A reversal closes the old side before opening the new side.
  After each order the model checks the latest decision again.
* With user-managed expiries, each qualified contract has its own target
  and adjustment. Request a reduction on the expiry you want to reduce.

For example, start with +4 September. Inside the margin a target of +6
buys 2 December. A new target of +3 sells 3 September. When September
becomes past, the roll moves just the remaining unit into December.
The accepted target stays +3 with its original creation time. The same
rules apply with the signs reversed for a short position.

:class:`~haymaker.components.BracketExecutionModel` manages one configured
``signal_key``. It checks intent, rejects nonzero same-side resizing and
gives each opening a fresh ``position_id``. A suppressed OPEN releases its
unused ID. For rejected and cancelled orders see :ref:`cancelled-decisions`.
A partial fill retains the original ID and inputs.
A working partial entry waits for completion or verified cancellation of
the remainder before the model installs its entry brackets.
The stop-loss is critical protection for every established position; a
take-profit is optional and its absence is not a synchronization failure.
Regular CLOSE orders join the active brackets' OCA group, allowing IB to cancel
the remaining orders in the group when an order fills.
The close copies both the group and type from surviving brackets. Each bracket
must cover the remaining holding and agree on ownership and OCA terms.
Unresolved or incompatible brackets prevent a competing close.

Initial and missing brackets
----------------------------

During ordinary reconciliation Controller checks orders and positions,
then asks the model to install missed entry brackets. It next resumes
unfinished rolls. If roll recovery changes Book, Controller compares
positions again before applying the missing-bracket policy.

For an entry filled offline the model uses the held position's saved inputs,
quantity-weighted execution price and configured bracket legs. It needs no
new Signal or commission report. Keep the model configuration compatible
across restarts.

Book saves the concrete Contract, signed entry size and weighted price with
the complete OPEN fill. It records initial stop installation when Controller
registers the stop. Recovery can therefore distinguish a missed installation
from a lost stop after the entry and cancelled brackets leave memory.
Registration alone does not establish broker acceptance. If IB rejects the
initial stop, Controller disables trading and requires review even under
``missing_brackets=ignore``. A later ordinary cancellation of a working stop
remains subject to the missing-bracket policy.

Initial recovery leaves a working stop alone. If the initial stop was
never installed, the model reuses a surviving take-profit's OCA group.
Only the separate ``restore`` policy can replace a missing optional
take-profit on an established position.

A partial stop-loss or take-profit fill reduces a satisfied target to the
signed quantity still held. Book retains the original entry basis and any
superseding decision. A working GTC order can outlast the execution history
available after reconnecting. For each working bracket Haymaker subtracts its
accounted fills from the order size. Check each sibling separately. A partial
fill alone does not confirm that IB reduced the other order. Haymaker
rounds built-in bracket levels to the nearest Contract tick. An exact tie
uses the lower price, including for negative prices. Book keeps the
unrounded weighted entry price.

An unfinished roll handles its own brackets. A bracket fill that flattens the
position sets the target to zero and blocks re-entry in that direction for
lock-aware processors.
An older mismatch without new fill evidence still requires review.

A working partial entry keeps its original order and target. On reconnect,
Book checks cached executions before releasing a cancelled entry's position
ID and protection inputs. A completed Trade can omit those executions.
If IB confirms cancellation of the remainder, Controller compares the fills
and held quantity with fresh broker positions. Book saves the signed quantity
and weighted entry price for the brackets. The cancellation ends the original
decision. A newer decision retains its creation time across restarts.
The model accepts newer targets while Book saves the entry. It waits for
confirmation and installs brackets before acting on a close, reversal or
waiting roll. A closed position receives no new brackets.

Missing entry evidence, ambiguous orders, unknown Contract ticks or a failed
stop submission can prevent initial installation. If initial recovery fails
during reconciliation, Controller disables trading and reports the signal.

For established positions, ``controller.missing_brackets`` defaults to
``ignore``. Use ``warn`` to report missing stops, ``remove`` to close an exposed
position or ``restore`` to replace missing configured brackets. Under ``restore``,
the model keeps compatible brackets and reuses their OCA group. When both legs
are missing, it submits the stop first and checks the holding and stop again
before submitting a take-profit. It leaves the target unchanged. A manual
close, unfinished signal roll or outstanding adjustment defers restoration.
The model waits for a ``PreSubmitted`` or ``Submitted`` stop before adding
a take-profit. A missing model or unverified stop can fail reconciliation.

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
required stop, reconciliation fails.

If IB rejects a replacement take-profit, the working stop stays in place.
Book retains the rejection for review and suppresses retries for that
``position_id``, including after a restart or roll. Once the rejection is
terminal with no fills or unresolved evidence, a regular CLOSE can join the
stop's OCA group. A roll can transfer the holding and stop. A later OPEN
on the same signal gets a new position ID and its own configured brackets.

Check the broker position, working brackets, quantities, OCA group and rejection
message against the signal and position ID in Book. Resolve any discrepancy
before resuming. A failed cancellation cannot establish a rejection.

With ``missing_brackets=remove``, required stop-loss coverage is checked against the
position's contract, side, identity and remaining stop quantity. Optional
take-profit absence is permitted. Emergency closes share the surviving brackets'
OCA group. Incompatible brackets must first confirm cancellation within
``broker_request_timeout``; otherwise reconciliation fails without submitting
an independent close. Controller compares fresh positions after cancellation.
Active entries, closes and rolls retain their sequencing.

Remediation disables trading. The final emergency fill clears the target and
protection, preserving any direction block. If the bracket fills
first, its normal direction block applies. The signal stays flat until a new
target arrives. An incomplete emergency close blocks startup. Check the
remaining position and broker orders before resuming.

Futures rolling
---------------

With :ref:`automatic rolling <futures-settings>`, Controller schedules
discovery at ``controller.future_roll_time`` in UTC. The selector supplies
both the roll date and ACTIVE destination. Only non-flat holdings in
``selector.past_contracts`` are due. An early NEXT holding stays in place.
The roller uses actual positions even after a decision has been withdrawn.
It leaves accepted targets and their timestamps unchanged. See
:ref:`wrapper-example` to change eligible months or reference dates.

A scheduled check waits for reconciliation. A cached quantity mismatch
requires a fresh comparison. A disconnect suspends the workload. Startup
resumes unfinished rolls using the saved endpoints. Reset never starts
a new roll. With user-managed expiries Haymaker schedules no discovery.

The process uses one :class:`~haymaker.components.FutureRollExecutor`
matching the registered execution mode. It records ``RollState`` before
broker work. Before sending a spread it waits for Book to confirm
``SUBMITTING_ROLL``. Book saves the broker order ID and its roll
registration together. If startup finds the intent alone, automatic
recovery stops. Check the account and API client, both expiries, submission
time, order history and executions against the saved generation and
participants. Resolve the registration offline. Matching net positions
or an empty open-order list cannot rule out a submission.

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
quantity and price before completing the roll or installing replacement
brackets. Leg details and fees can arrive later.

:class:`~haymaker.components.ContractFutureRollExecutor` waits for any
adjustment on the specification, reads the remaining holding and submits
one calendar-spread BAG. It compares both expiries with fresh broker
positions before releasing the reservation. A blocked roll keeps the
specification reserved. After completion the execution model pursues
the latest target, if any. A holding without a decision can roll without
triggering another adjustment.

An optional Portfolio callback can subscribe to
``controller.future_roller.completedEvent``. It receives the completed
``RollState`` after Book has accounted for the movement. Use its concrete
endpoints to update your signal allocation model
and save your normalized Portfolio state if required. This notification is not
a durable message queue: on process recovery, reconcile allocations with Book's
latest targets and holdings instead of requiring an old callback to replay.
Ordinary upstream ``targetReachedEvent`` feedback remains a PositionTarget.
Target verification waits for roll sequencing (within its configured retry
limit), but does not wait for standing brackets.

:class:`~haymaker.components.SignalFutureRollExecutor` preserves
``signal_key`` and ``position_id`` while processing logical positions serially.
The executor sums the signed quantities of signals due for the same pair of
expiries. It buys one spread order for a positive sum and sells for a negative
sum. For example, +3 and −2 require a BUY of 1. The two signals keep their
full sizes and separate brackets. The broker comparison includes every
holding on both expiries.

A nonempty group with zero net obtains one spread quote before cancellation. If all signals
closed while waiting, the group needs no quote or BAG. A traded
group uses the same quantity-weighted execution price for every holding.
Partial fills delay all transfers. Before requesting cancellations, the
executor confirms a checkpoint with the entire group's working brackets.
Reconnecting cannot bypass a pending write. The executor waits for every
cancellation and compares both expiries with fresh broker positions.
Only then can it confirm the separate BAG submission checkpoint.
Only the live continuation that requested this checkpoint can send the BAG.
An interruption before registration requires broker review.

Holdings lack their cancelled brackets until replacement. An old bracket fill
stops the roll. Check both expiries, outstanding orders, executions and saved
terms before intervening. A confirmed zero-fill BAG rejection triggers
automatic restoration on the original expiry after a fresh position check.
The roll remains blocked for review even after confirmed restoration.
A cancellation alone, missing evidence or a partial execution cannot
authorize restoration.
After transferring the logical holdings, the executor confirms the batch
checkpoint and sends each signal's brackets consecutively with normal transmission.
It sends the stop first if present. A lone take-profit gets its own fresh
OCA group. An established holding without brackets rolls without submitting
either leg. Controller then applies the configured missing-bracket policy.

After the entire signal roll completes, Controller notifies the models and
requests reconciliation before further discovery. The destination receives
the usual bracket policy check after pending adjustments settle.

The signed spread is the new expiry's price minus the old expiry's price.
The executor adds it once to fixed stop and limit prices, explicit trailing
stop levels, triggers and adjusted stop prices. Trailing distances, percentages
and offsets stay unchanged.
Zero and negative levels count as prices. A trailing stop carries its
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
for acknowledgement of any submitted brackets before requesting cancellations.
If a position closed while waiting, the executor still confirms cancellation
of its outstanding brackets. It never copies or restores them.
A changed position identity blocks submission. Once submitted, the group
stays fixed through restarts and target changes. A cancelled partial
requires review. Check actual executions on both expiries before resolving
it offline.

Book records the roll generation on each spread and replacement. A single
signal keeps its signal key and position ID. A shared spread records each
nonzero signal, position ID, owning model and signed quantity in
``OrderInfo.params["roll_signals"]``. Its single-owner fields are empty.
The blotter and offline execution audit retain the membership alongside
the actual broker executions and fees. Each replacement bracket belongs to
its own participant.

For an unfinished signal roll, physical exposure includes
the group's starting quantity, subsequent position fills and signed movement
on each expiry. A blocked roll still counts toward exposure.

On recovery the executor checks each registered replacement before submitting
another order. Completion releases temporary inputs.

Custom executor
~~~~~~~~~~~~~~~

The built-ins are used automatically. Supply a custom, process-shared executor
only when its persisted stages and recovery behavior are intentionally
compatible:

.. code-block:: python

   roll_executor = ContractFutureRollExecutor(name="index_future_roll")
   execution = SerialTargetExecutionModel(
       name="index_targets",
       future_roll_executor=roll_executor,
   )

Interrupted rolls
~~~~~~~~~~~~~~~~~

Reconciliation accounts for known fills before resuming an incomplete roll.
A missing executor, changed mode or executor name, lost roll evidence, an
ambiguous submission, or explicit ``BLOCKED`` state fails closed. Process
shutdown warns about incomplete roll work; preserve the mode and executor name
until it completes or is reviewed.

Each signal gets a separate OCA group. A partially executed bracket transfers
only its working remainder. If a sibling still covers the original size,
the roll waits for a resize or cancellation. A new fill during cancellation
blocks the roll. Both transfer and restoration check ownership, working
quantity and direction and wait for PreSubmitted or Submitted. A conflicting
group or unknown working order on either expiry blocks the roll.

Haymaker submits the saved bracket settings. For an existing Trade,
``ib_insync`` can retain the original time in force, permission to trade
outside regular hours, OCA settings and adjustable parameters. The cached
values cannot confirm which settings IB accepted.
Once executions close the position, the executor requests cancellation of
any live sibling even if the Filled status has yet to arrive. It verifies
both outcomes and compares fresh positions on both expiries before release.
If the connection drops during cancellation, the executor stops the batch
and resumes from the saved roll and current broker orders after reconnecting.

A confirmed rejection of a destination bracket without fills leaves that leg missing.
The executor continues with any other saved leg. Controller applies the
missing-bracket policy after completion. A rejected initial stop always
requires review. An unresolved replacement must never be resubmitted solely
because its ID is missing. A partial replacement fill during transfer or an
old bracket filling during cancellation blocks the roll. Compare both expiries,
the working remainder and the accepted target before resuming.

For an interrupted roll, check the following before authorizing any repair.

* Match each captured order ID to its signal, position, expiry and role.
  Check cancellation status and executions for both siblings. An empty
  open-order list cannot establish cancellation.
* Verify the BAG identity and all fills, including explicit legs. Compare
  the two physical quantities with Book, including other positions.
  Record any unprotected holding and check working quantities against its
  actual size. Never assume that OCA reduced a sibling after a partial fill.
* For a batch interrupted after its checkpoint, check every submitted
  reference and registered ID. A missing registration requires review.
  Confirm the correct expiry, price, quantity and OCA membership. A
  restored old-expiry order never counts as a destination replacement.

The synthetic broker tests exercise callback ordering, interrupted writes
and recovery. They cannot establish how a live exchange will handle a late
OCA member or how quickly IB will acknowledge a cancellation.

See :ref:`recovery:Cutover and rollback` before changing versions or
switching the rolling setting.

Routing and restart
-------------------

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
target address, quantity and creation time. Metadata is
unavailable during reconstruction. Reusing a configured model name across deployments asserts
that the implementation and configuration remain recovery-compatible. Final
process shutdown logs unfinished ``TARGET_ADJUSTMENT`` orders so operators can
avoid changing routing or models until those orders finish.

Bracket execution
=================

``BracketExecutionModel`` builds IB stop and take-profit orders from the
accounted entry price, held quantity, and validated protection inputs. The
legs' ``vol_field`` defaults to ``atr`` and must be present in PositionTarget
metadata. Custom legs that override Trade extraction or calling receive the
resident IB Trade. Its status and session fills can lag Book accounting.
These legs require the resident Trade during recovery as well.

Built-in brackets default to GTC and allow trading outside regular hours.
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
distances and triggers. The model sets the OCA group and type. Restored and
copied brackets round translated absolute prices to the destination tick. Book
retains the full spread.

For a :ref:`custom take-profit <custom-take-profit>`, supply tick-valid
prices for fields Haymaker cannot interpret. Initial placement and restoration
without a price adjustment preserve those fields. If the executor cannot
translate a working bracket to another expiry, it blocks the roll for review
before cancelling any brackets. Check the original holding and its working
brackets before intervening.

At acceptance, the model copies the decision into ``SignalTarget.metadata``.
Book stores it as ``target_metadata``. Each OPEN and CLOSE records that decision
in ``OrderInfo.params["metadata"]``. For example, a CLOSE can record a new
``atr`` of 9 there while ``params["atr"]`` remains 5 for the held position.
Only validated protection inputs determine the brackets. Reserve ``metadata``
for the decision when choosing a leg's ``vol_field``.

A reversal uses the same decision and target creation time for the replacement
OPEN after restart unless the model accepts a newer target. Brackets and
manual closes use their own roles. Conversion keeps legacy parameters and
leaves unavailable decision metadata empty.

Use string keys and nested mappings, lists, strings, bytes, booleans, signed
64-bit integers, floats, ``None``, or Python ``date``, ``datetime`` and ``time``
values. Dates and times retain their ISO representation, including any UTC
offset. Literal strings stay strings. Keys cannot contain a null character or
match an ib_insync export or the codec markers ``__date__``, ``__datetime__``
and ``__time__``. The model rejects unsupported values, nesting beyond 64
levels and metadata over 1 MiB in BSON before it replaces the accepted target.
