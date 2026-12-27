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
  flat. A zero EVENT would leave the position alone. The direction block
  prevents this model from immediately reopening after a bracket fill flattens the position.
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

.. _managed-expiries:

Managing expiries yourself
---------------------------

Set ``futures.auto_roll_futures: false`` for the entire application.
In the signal strategy above the Signal now carries the qualified contract
observed by ``TrendModel``. The bracket model uses it directly, even
inside the margin. To open on the following eligible expiry while observing
ACTIVE, override the selection hook in the signal model.

.. code-block:: python

   class FollowingExpiryTrend(TrendModel):
       def select_signal_contract(self) -> ibi.Contract:
           return self.contract_selector.nth_contract(1).contract

Use this subclass only with a chain that has a successor.
``nth_contract(1)`` raises if the successor is unavailable.
The hook leaves the held contract unchanged. To move a signal position,
close it, wait for the fill and issue a new OPEN.

In a user-managed contract Portfolio each expiry needs its own decision.
For example, after qualification the following targets request two
contracts on the current expiry and four on the following expiry.

.. code-block:: python

   from collections.abc import Iterable
   from haymaker.components import Portfolio, PositionTarget, Signal

   class TwoExpiries(Portfolio):
       def process(self, signal: Signal) -> Iterable[PositionTarget]:
           selector = self.contract_registry.get_selector(signal.contract)
           current = selector.nth_contract(0).contract
           following = selector.nth_contract(1).contract
           yield PositionTarget(contract=current, target_quantity=2)
           yield PositionTarget(contract=following, target_quantity=4)

A later zero target for ``following`` leaves the two contracts on
``current`` untouched. The orders can work independently. For a required
close before an opening, wait for completion feedback and check Book.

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

In a standalone historical script, put the same module on the import path
and import it before building the selector or stitcher. Here ``frames`` maps
qualified GC futures to overlapping price DataFrames. Match the application's
offsets. The example uses seven business days and a two-weekday margin.

.. code-block:: python

   import gold_selection
   from haymaker.stitcher import FuturesStitcher

   history = FuturesStitcher(frames, roll_bdays=7, roll_margin_bdays=2)
   prices = history.data
   rolls = history.inspect()

To reuse a selector built for those frames, pass ``selector=selector``.
The stitcher uses ACTIVE ranges by default. Pass
``which_contract=ActiveNext.NEXT`` for early-entry history. Registration
affects selectors built afterward in the same process. It leaves existing
selectors and registry membership unchanged.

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
