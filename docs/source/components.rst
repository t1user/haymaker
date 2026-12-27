Component reference
===================

Import ``Atom`` and ``Pipe`` from ``haymaker.base``. The trading components
below are available from ``haymaker.components``. See :doc:`example` for
complete strategies and :doc:`execution` for composition. Use
:doc:`recovery` for accounting and broker comparisons.
Subclasses share the connection, startup and feedback methods of
:class:`~haymaker.base.Atom` unless they describe a different behavior.

Atom and Pipe
-------------

.. autoclass:: haymaker.base.Atom
   :members: connect, disconnect, clear, pipe, validate_source, onStart, onData, onFeedback, onContractChanged, contract_spec, contract_selector, contract_details, contract_registry, ib, book, request_restart

.. autoclass:: haymaker.base.Pipe
   :members:

Contract selection
------------------

.. autoclass:: haymaker.enums.ActiveNext

.. autoclass:: haymaker.contract_registry.ContractRegistry
   :members: contract_spec_key, contract_spec_for, contracts_for, get_selector, get_contract, get_details

.. autoclass:: haymaker.contract_selector.AbstractBaseContractSelector

.. autoclass:: haymaker.contract_selector.AbstractBaseFutureWrapper
   :members: roll_day, last_trading_day

.. autofunction:: haymaker.contract_selector.register_future_wrapper

.. autoclass:: haymaker.contract_selector.GoldComex

.. autoclass:: haymaker.contract_selector.FutureSelector
   :members: from_details, from_contracts, nth_contract, active_contract, next_contract, contracts, all_contracts, past_contracts, date_ranges, date_ranges_next, date_ranges_for

.. autoclass:: haymaker.details_processor.Details
   :members: is_open, is_liquid, next_open

.. autoclass:: haymaker.stitcher.FuturesStitcher
   :members: data, inspect

.. autoexception:: haymaker.stitcher.NoDataError

Trading messages
----------------

.. autoclass:: haymaker.components.Signal

.. autoclass:: haymaker.components.SignalPair

.. autoclass:: haymaker.components.SignalType

.. autoclass:: haymaker.components.PositionRequest

.. autoclass:: haymaker.components.PositionTarget

.. autoclass:: haymaker.components.TargetIntent

.. autoclass:: haymaker.components.StandardOrderRole

Subscriptions and timeouts
--------------------------

Construct each subscription during composition. The runtime starts it once
per workload and cancels its market data monitor when that workload stops.

.. autoclass:: haymaker.components.Streamer
   :members: streaming_func, run

.. autoclass:: haymaker.components.HistoricalDataStreamer
   :members: run, last_db_point, on_new_bar, onContractChanged

.. autoclass:: haymaker.components.MktDataStreamer

.. autoclass:: haymaker.components.RealTimeBarsStreamer
   :members: onUpdateEvent

.. autoclass:: haymaker.components.TickByTickStreamer

.. autoclass:: haymaker.components.EventTimeout
   :members: arm, cancel, armed, triggered, cancelled

.. autoclass:: haymaker.components.MarketDataTimeout
   :members: from_atom, cancel

Bar filters and aggregation
---------------------------

.. autoclass:: haymaker.components.BarAggregator
   :members: validate_source, onStart, onData, onDataBar, adjust_future, onContractChanged

.. autoexception:: haymaker.components.aggregators.WrongStreamer

.. autoclass:: haymaker.components.CountBars

.. autoclass:: haymaker.components.VolumeBars

.. autoclass:: haymaker.components.TickBars

.. autoclass:: haymaker.components.TimeBars

.. autoclass:: haymaker.components.NoFilter

DataFrame aggregation
---------------------

The four groupers accept a cumulative DataFrame with ``open``, ``high``,
``low`` and ``close``. See :ref:`execution:DataFrame aggregation` for
completion and labeling rules.

.. autoclass:: haymaker.components.FuturesPandasAggregator
   :members: validate_source, onStart, onData, store, datapoints, session_length, offset_by_durationStr, process_current_data, acquire_back_data, save_data, onContractChanged

.. autoclass:: haymaker.components.CountGrouper

.. autoclass:: haymaker.components.VolumeGrouper

.. autoclass:: haymaker.components.TickGrouper

.. autoclass:: haymaker.components.TimeGrouper

.. autoexception:: haymaker.components.dataframe_aggregators.MissingStreamerParam

Signals and allocation
----------------------

.. autoclass:: haymaker.components.SignalCalculation

.. autoclass:: haymaker.components.SignalModel
   :members: calculate_signal, create_signal, validate_signal_value, onData, select_signal_contract

.. autoclass:: haymaker.components.PandasSignalModel
   :members: df, row_to_calculation, calculate_signal, onStart, onData

.. autoclass:: haymaker.components.BinarySignalProcessor
   :members: process

.. autoclass:: haymaker.components.BinaryEntryExitSignalProcessor
   :members: process

.. autoclass:: haymaker.components.OpposingSignalPolicy

.. autoclass:: haymaker.components.PositionAllocator
   :members: target_for

.. autoclass:: haymaker.components.FixedSizeAllocator
   :members: target_for

.. autoclass:: haymaker.components.PortfolioWrapper
   :members: onData

.. autoclass:: haymaker.components.Portfolio
   :members: expected_signal_keys, process, positions_for_contract_spec, onData

.. autoclass:: haymaker.components.PortfolioStateMixin
   :members: load_state, save_state

Execution and routing
---------------------

.. autoclass:: haymaker.components.ExecutionMode

.. autoclass:: haymaker.components.ExecutionModel
   :members: mode, onStart, onData, accept, recover

.. autoclass:: haymaker.components.SerialTargetExecutionModel
   :members: accept, recover, onFutureRollCompletedEvent

.. autoclass:: haymaker.components.BracketExecutionModel
   :members: accept, recover, recover_brackets, ensure_brackets, restore_brackets, onFutureRollCompletedEvent

.. autoclass:: haymaker.components.ExecutionRule

.. autoclass:: haymaker.components.ExecutionRouter
   :members: onStart, onData

.. autofunction:: haymaker.components.contract_is

.. autofunction:: haymaker.components.symbol_is

.. autofunction:: haymaker.components.security_type_is

.. autofunction:: haymaker.components.exchange_is

.. autofunction:: haymaker.components.where

Bracket legs
------------

.. autoclass:: haymaker.components.AbstractBracketLeg
   :members: _order

.. autoclass:: haymaker.components.FixedStop

.. autoclass:: haymaker.components.TrailingStop

.. autoclass:: haymaker.components.AdjustableTrailingFixedStop

.. autoclass:: haymaker.components.AdjustableFixedTrailingStop

.. autoclass:: haymaker.components.AdjustableTrailingStop

.. autoclass:: haymaker.components.TakeProfitAsStopMultiple

Futures rolling
---------------

.. autoclass:: haymaker.components.FutureRollExecutor
   :members: holdings, create_state, advance, recover

.. autoclass:: haymaker.components.ContractFutureRollExecutor

.. autoclass:: haymaker.components.SignalFutureRollExecutor

.. autoclass:: haymaker.components.FutureRollStage

.. autoclass:: haymaker.components.RollHolding

.. autoclass:: haymaker.components.RollParticipant

.. autoclass:: haymaker.book.rolls.BracketTerms

.. autoclass:: haymaker.book.rolls.RollBrackets

.. autoclass:: haymaker.components.RollState
