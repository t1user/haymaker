Building and extending a strategy
=================================

Choose one execution mode per process. Use :ref:`signal-example` for a
position with its own stop and :ref:`contract-example` for a Portfolio
that combines contributions to each instrument. Both examples are complete Python
modules. Haymaker installs the runtime before importing a strategy. Construct
the graph at module scope and retain a reference to each pipeline.

These examples can place orders when loaded by the live CLI. The offline
tests in ``tests/test_component_docstrings.py`` supply synthetic observations
and a simulated broker. Review :doc:`configuration`, :doc:`storage` and
:ref:`position-mismatch-policy` before deploying a strategy.

.. _signal-example:

Signal execution with a custom stop
-----------------------------------

:download:`Download signal_strategy.py <../examples/signal_strategy.py>`

The historical streamer supplies completed bars. The aggregator uses
the same runtime store to maintain a continuous futures DataFrame.
``ibi.Future`` without an expiry declares the series. With the default
:ref:`futures-settings` the streamer observes ACTIVE and the bracket model
opens in NEXT. Before the margin both select September. Inside the margin
the same September bars can trigger a December entry. The stop and close
then use December. Changing the entry role to ``ActiveNext.ACTIVE``
keeps that entry in September. The streamer keeps its own market hours.

.. literalinclude:: ../examples/signal_strategy.py
   :language: python

* Implement :meth:`~haymaker.components.PandasSignalModel.df` to return a
  nonempty, ordered DataFrame. ``assign`` leaves the shared input alone.
  The last row supplies the Signal value and ``mean_range``. With fewer
  than 50 bars the comparison produces a flat STATE. To use different row
  semantics, override :meth:`~haymaker.components.PandasSignalModel.row_to_calculation`
  and return a :class:`~haymaker.components.SignalCalculation`.
* The processor decides whether to open or close. A zero STATE requests
  flat. A zero EVENT would leave the position alone. **After a stop flattens
  this position, this strategy cannot re-enter on its own.** Book blocks
  the long direction. Only a fill on an opposite OPEN clears the block.
  This model emits only 0 and 1, so a flat STATE followed by another 1
  leaves it flat. An ordinary CLOSE sets no such block.
* Implement :meth:`~haymaker.components.PositionAllocator.target_for` on an
  ordinary object. Return one absolute target or ``None``. Delegating to
  ``FixedSizeAllocator`` retains the signal key, Contract and metadata.
  ``PortfolioWrapper`` applies intent and the direction policy. A close
  must still pass through when the latest range is unusable.
* To change only the stop calculation, override
  :meth:`~haymaker.components.AbstractBracketLeg._order`. This leg raises
  the minimum distance and lets ``FixedStop`` supply the IB order fields.
  For a mean range of 0.25 and tick of 0.25, a long entry at 100 gets
  a sell stop at 99. The execution model owns placement and OCA membership.
  Keep the saved input name and leg behavior compatible on restart.
  See :ref:`execution:Initial and missing brackets`.

The model queues its calculation history before emitting a Signal.
See :ref:`advanced-storage-configuration` for custom stores and audit references.

Custom row conversion and validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For hourly bars with an aware DatetimeIndex, this variant of ``TrendModel``
takes the observation time from the row label. It keeps only the range
needed by the stop. The framework constructs the Signal and passes its
normalized value to the validation hook before emission.

.. code-block:: python

   from haymaker.components import SignalCalculation, SignalPair

   class CheckedTrend(TrendModel):
       def row_to_calculation(self, row: pd.Series) -> SignalCalculation:
           return SignalCalculation(
               value=row["signal"],
               metadata={"mean_range": row["mean_range"]},
               as_of=row.name.to_pydatetime(),
           )

       def validate_signal_value(self, value: float | SignalPair) -> None:
           if value not in (0, 1):
               raise ValueError("Expected a flat or long STATE")

For example, a calculated value of -1 raises before the processor sees it.

.. _custom-take-profit:

A custom take-profit
--------------------

Override :meth:`~haymaker.components.AbstractBracketLeg._order` to return
IB order fields. This market-if-touched leg sets the trigger in
``auxPrice``. For a long entry at 100 and an ATR of 5, a multiple of 4
gives a sell trigger of 120.

.. code-block:: python

   from typing import Any

   from haymaker.components import AbstractBracketLeg, BracketExecutionModel, FixedStop
   from haymaker.misc import round_tick


   class TouchedProfit(AbstractBracketLeg):
       def _order(self, params: dict[str, Any]) -> dict[str, Any]:
           trigger = params["price"] - params["direction"] * params["sl_points"]
           return {
               "action": params["reverseAction"],
               "totalQuantity": params["amount"],
               "orderType": "MIT",
               "auxPrice": round_tick(trigger, params["min_tick"]),
           }


   model = BracketExecutionModel(
       "alpha", stop=FixedStop(2), take_profit=TouchedProfit(4)
   )

The model supplies OCA membership and submits both brackets. Haymaker cannot
translate an MIT trigger during a futures roll. Use this example with
user-managed expiries or close the position before the roll date.
See :ref:`execution:Bracket execution`.

.. _contract-example:

Contract execution with a shared Portfolio
------------------------------------------

:download:`Download contract_strategy.py <../examples/contract_strategy.py>`

Each path has its own streamer, custom Atom and SignalModel. Both paths use
one Portfolio, one Router and one execution model. Each stock has one signal,
so a new observation can replace that stock's target independently.

.. literalinclude:: ../examples/contract_strategy.py
   :language: python

* Override :meth:`~haymaker.base.Atom.onData` to consume the upstream
  message. Emit explicitly. ``LatestBar`` inherits startup, reverse feedback
  and event creation. Call ``super().__init__()`` if you add a constructor.
  For per-workload setup, override :meth:`~haymaker.base.Atom.onStart`
  and forward startup after initialization. For connection checks, raise
  in :meth:`~haymaker.base.Atom.validate_source`.
* Implement :meth:`~haymaker.components.SignalModel.calculate_signal`.
  Here an up bar returns ``SignalCalculation(value=1, as_of=data.time)``.
  The base class adds the signal key, instrument, type and creation time,
  validates the value and emits the Signal. To restrict values further
  override :meth:`~haymaker.components.SignalModel.validate_signal_value`.
* Implement :meth:`~haymaker.components.Portfolio.process`. For an AAPL
  up bar it yields an absolute target of two shares. The Router passes it
  to ``WholeShares``. A second up bar leaves the same two-share target.
  A down bar yields zero. Neither changes the MSFT decision.
  With several signals on one instrument keep each contribution and
  yield their sum for that specification. See
  :ref:`storage:Custom Portfolio recovery` for saved allocations and
  :ref:`execution:Execution completion feedback` for sequencing after fills.
* ``WholeShares.accept`` validates before delegating to serial execution.
  Return the base result so only accepted decisions reach Controller for
  verification. This check applies to incoming targets. Recovery resumes
  previously accepted targets under the same model name. The model waits
  for a working adjustment before acting on a newer target for that stock.

Several signals for one instrument
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In automatic contract execution, connect both ES signal models to one
:download:`SharedAllocation <../examples/shared_allocation.py>`. Each scalar
STATE gives that signal's desired number of contracts. This example uses
arrival order and replaces only that signal's previous contribution.

.. literalinclude:: ../examples/shared_allocation.py
   :language: python

Route the total to one model. Use the same registered declaration as the
two signal models.

.. code-block:: python

   import ib_insync as ibi
   from haymaker.components import (
       ExecutionRouter, ExecutionRule, SerialTargetExecutionModel, contract_is,
   )
   from shared_allocation import SharedAllocation

   es = ibi.Future("ES", exchange="CME")
   portfolio = SharedAllocation()
   model = SerialTargetExecutionModel(name="es")
   router = ExecutionRouter([ExecutionRule(predicate=contract_is(es), model=model)])
   portfolio.connect(router)

With ``fast=2``, ``slow=-1``, then ``fast=1``, the accepted targets are 2, 1
and 0. If BUY 2 is still working, the model waits. After the fill it
submits SELL 2 to reach the latest target. Yielding nothing retains the
previous decision. Zero requests flatness. A withdrawn target leaves no
current decision.

``load_state()`` reads the contributions from Book, including after a
restart. The net holding alone cannot tell you the values of fast and
slow. The Portfolio saves its mapping before yielding the target. If
interrupted between those writes, compare the saved sum with Book's
latest decision before resuming. See :ref:`storage:Custom Portfolio recovery`.

.. _managed-expiries:

Managing expiries yourself
---------------------------

Set ``futures.auto_roll_futures: false`` for the entire application.
No scheduled roll moves a holding. Restore Book under its original
:ref:`rolling setting <target-cutover>`.

Signal execution
~~~~~~~~~~~~~~~~

``TrendModel`` resolves ``self.contract`` when it builds each Signal.
Suppose the workload starts on September futures. On September 15 the
registry advances ACTIVE to December. The streamer and aggregator still
use September data and calculation history still identifies September
as the workload's ACTIVE contract. While flat, a new long Signal now
names December and the bracket model buys December.

To select the following eligible expiry explicitly, override the hook.
Before the margin NEXT can still be ACTIVE.

.. code-block:: python

   class FollowingExpiryTrend(TrendModel):
       def select_signal_contract(self) -> ibi.Contract:
           return self.contract_selector.nth_contract(1).contract

Use this subclass only with a chain that has a successor.
``nth_contract(1)`` raises if the successor is unavailable.
The hook leaves the held contract unchanged. To move a signal position,
close it, wait for the fill and issue a new OPEN.

Contract execution
~~~~~~~~~~~~~~~~~~

Each qualified expiry needs its own decision. Suppose the initial
allocation on September 11 requests two September contracts and four
December contracts. On September 15 index zero already points to
December. Targeting two December and four March contracts leaves the
September target and holding intact. After all fills you would hold
eight contracts.

Retain the qualified September contract as ``old`` during the initial
allocation. To trade all three independently, yield a zero target for
``old`` alongside the new pair. Those orders can work concurrently.
To close September **before** opening March, connect the Portfolio in
:download:`two_expiries.py <../examples/two_expiries.py>` to a Router
with one serial model. Send a ``pair`` EVENT with value 1 each time
you want to allocate the current pair.

.. code-block:: python

   from haymaker.components import ExecutionRouter, SerialTargetExecutionModel
   from two_expiries import TwoExpiries

   portfolio = TwoExpiries()
   execution = SerialTargetExecutionModel(name="pair")
   portfolio.connect(ExecutionRouter([], default_model=execution))

.. literalinclude:: ../examples/two_expiries.py
   :language: python

The Portfolio saves the old contract, zero quantity, creation time and
next pair before yielding the close. A repeated request leaves the pending
allocation alone. The execution model's ``dataEvent`` reports acceptance.
After one September fill, one contract remains. Only after the second
fill settles does ``targetReachedEvent`` reach ``onFeedback`` through the Router.
The Portfolio then requests two December and four March contracts.
The final holdings are zero, two and four.

On restart, the Portfolio rechecks Book even if no feedback arrives.
It reuses the saved decision time and skips targets already accepted
for that allocation. A missing or superseded close, an unavailable or
changed pair, or a conflicting allocation needs review. Keep the old expiry
qualified until the transition finishes. Portfolio state and target writes
are separate. See :ref:`execution:Execution completion feedback` and
:ref:`storage:Custom Portfolio recovery`.

.. _wrapper-example:

Sharing futures rules with historical scripts
---------------------------------------------

Import :download:`gold_selection.py <../examples/gold_selection.py>`
during strategy composition, before the registry builds selectors.
This example restricts GC to June and December while MGC retains
the standard even months. To change the reference date, override
:attr:`~haymaker.contract_selector.AbstractBaseFutureWrapper.last_trading_day`.
The selector still applies the configured business-day offset.

.. literalinclude:: ../examples/gold_selection.py
   :language: python

Save :download:`gold_history.py <../examples/gold_history.py>` alongside
``gold_selection.py`` and run ``python gold_history.py``. Registration affects
selectors built afterward in this process. It leaves existing selectors
and registry membership unchanged.

.. literalinclude:: ../examples/gold_history.py
   :language: python

On May 14 the selector prints ``GCM6 GCZ6``. ACTIVE still selects June.
NEXT has advanced to December. Both skip August. The first stitcher builds
a selector with :meth:`~haymaker.contract_selector.FutureSelector.from_contracts`.
The second reuses the selector built with
:meth:`~haymaker.contract_selector.FutureSelector.from_details`.
Both use the same seven business days and two-weekday margin.

The two :meth:`~haymaker.stitcher.FuturesStitcher.inspect` results give
these dates and price adjustments.

.. code-block:: text

   role    roll_day    sync_point  old_contract  new_contract  offset
   ACTIVE  2026-05-18  2026-05-18  GCM6          GCZ6          40.0
   NEXT    2026-05-14  2026-05-14  GCM6          GCZ6          40.0

The stitcher adds 40 to June's 100, so ``prices.close`` stays at 140.
The roll day determines when the selector changes. The synchronization
point determines which two closes set the offset. With overlapping hourly
US/Eastern frames, ACTIVE still rolls on Monday, May 18, but compares
prices at 11:00 local time on Friday, May 15.

Writing a different execution model
-----------------------------------

Prefer the built-in model when only validation or order fields differ.
A new :class:`~haymaker.components.ExecutionModel` must declare ``mode``,
call the base initializer with a stable name and implement both
:meth:`~haymaker.components.ExecutionModel.accept` and
:meth:`~haymaker.components.ExecutionModel.recover`.
The base registers the mode, connects Controller, calls recovery once per
workload and emits accepted targets. The subclass must validate ownership,
respect suspension and pending work, save decisions through Book and submit
through Controller. Rebind outstanding work and recompute from the latest
target and actual fills on recovery. Emit ``targetReachedEvent`` only after
convergence. Never depend on replay of an old callback. For futures, keep
the executor compatible with the selected mode and unfinished rolls.
See :ref:`execution:Execution and routing` and :ref:`execution:Futures rolling`.

For user-managed futures only, :download:`sliced_execution.py
<../examples/sliced_execution.py>` submits at most one contract per
market order on each expiry. Use ``OneAtATime()`` as the Router's default
model in place of the serial model above. Keep its name stable across
restarts. Use it with whole contract quantities and no automatic rolls.

.. literalinclude:: ../examples/sliced_execution.py
   :language: python

Suppose Book starts flat and accepts a target of two. The model submits
BUY 1. If the process restarts with that order working, ``recover()`` binds
the existing order to Controller's settlement callback. After its fill
the model reads the latest decision and the holding again. It submits
another BUY 1 if the target is still two. Completion feedback follows
the second fill. A newer target of one would instead complete after the
first fill. Suspension prevents both new acceptance and further submissions.
