Building and extending a strategy
=================================

Choose one execution mode per process. Use :ref:`signal-example` for a
position with its own stop and :ref:`contract-example` for a Portfolio
that manages the total on each Contract. Both examples are complete Python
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
``ibi.Future`` without an expiry declares the series. At startup the registry
selects a concrete Future. See :ref:`execution:Contract specifications and concrete Contracts`.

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
  prevents this model from immediately reopening after a protective exit.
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
  See :ref:`execution:Initial and missing protection`.

The model queues its calculation history before emitting a Signal.
See :ref:`advanced-storage-configuration` for custom stores and audit references.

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
  Return the calculated value and observation time. Haymaker supplies
  the signal key, Contract, type and creation time. Add domain checks in
  :meth:`~haymaker.components.SignalModel.validate_signal_value`.
* Implement :meth:`~haymaker.components.Portfolio.process` as an iterable
  of zero or more absolute targets without signal key or intent. To combine
  several signals on one Contract, keep each contribution and emit their
  sum. To move an allocation between expiries, also emit the reduced target
  on the old expiry. See :ref:`storage:Custom Portfolio recovery` for saved
  allocation state and :ref:`execution:Execution completion feedback` for
  sequencing decisions after fills.
* ``WholeShares.accept`` validates before delegating to serial execution.
  Return the base result so only accepted decisions reach Controller for
  verification. This check applies to incoming targets. Recovery resumes
  previously accepted targets under the same model name. The model waits
  for a working adjustment before acting on a newer target for that stock.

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
