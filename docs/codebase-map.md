# Haymaker codebase map

Start with the task below. Paths in the module column are relative to
`haymaker/` unless they start with `scripts/`. Follow the
[project instructions](../AGENTS.md#where-to-start) and scoped guides
before editing.

## Live execution

| Task | Modules | Contracts and checks |
| --- | --- | --- |
| Load a strategy or change defaults | `cli.py`, `config/loader.py`, `config/settings.py`, `config/live_base_config.yaml` | [Configuration](source/configuration.rst), [workload lifetime](runtime-and-components.md#workload-lifetime) |
| Trace startup or connection loss | `app.py`, `runtime.py`, `supervisor/states.py` | [Recovery policy](source/supervisor.rst), [state transitions](supervisor.md) |
| Resolve a Contract | `base.py`, `contract_registry.py`, `contract_selector.py`, `details_processor.py`, `stitcher.py` | [Qualification and selection](runtime-and-components.md#qualification-and-selection) |
| Extend a strategy | `base.py`, `components/__init__.py`, `components/messages.py`, `validators.py` | [Examples](source/example.rst), [component API](source/components.rst), [terminology](source/terminology.rst) |
| Diagnose bars or missing signals | `components/streamers.py`, `aggregators.py` and `dataframe_aggregators.py` in the same package, `components/timeouts.py` | [Market data and timeouts](runtime-and-components.md#market-data-persistence-and-timeouts) |
| Calculate a Signal or allocate a target | `components/signal_models.py`, `components/signal_processors.py`, `components/portfolio.py` | [Direction and allocation](runtime-and-components.md#signal-execution-processing-and-allocation), [Portfolio policy](source/execution.rst#portfolio-boundaries) |
| Route, accept or resume work | `components/execution/models.py`, `components/execution/router.py` | [Execution and routing](runtime-and-components.md#execution-and-routing) |
| Manage brackets for a signal position | `components/execution/brackets.py`, `controller/sync_brackets.py` | [Model responsibilities](runtime-and-components.md#signal-positions-and-brackets), [operator checks](source/execution.rst#initial-and-missing-brackets) |
| Roll futures | `controller/future_roller.py`, `components/execution/` modules `future_roll.py`, `_roll_brackets.py` and `_bracket_prices.py`, `book/rolls.py` | [Sequencing](futures-rolling.md), [strategy options](source/execution.rst#futures-rolling) |
| Place, modify or cancel an order | `controller/controller.py`, `trader.py`, `book/orders.py`, `book/core.py` | [Identity](order-recovery.md#submission-and-identity), [callbacks](order-recovery.md#callback-order) |
| Liquidate or start fresh | `cli.py`, `controller/reset.py`, `book/live.py`, `book/core.py` | [Account actions](order-recovery.md#reset), [operator checks](source/recovery.rst#account-reset) |
| Reconcile broker and Book | `controller/sync_coordinator.py`, `controller/sync_routines.py`, `book/manual.py` | [Sync order](order-recovery.md#sync-order), [offline tests](recovery-verification.md#recovery-coverage) |
| Inspect holdings and targets | `book/core.py`, `book/positions.py`, `book/targets.py`, `book/portfolio.py` | [Book queries](source/recovery.rst#book-and-controller-ownership), [accounting boundaries](order-recovery.md#accounting-boundaries) |
| Recover writes or convert state | `book/persistence.py`, `saver.py`, `scripts/migrate_components_state.py` | [Writer and retirement](order-recovery.md#writing-and-retiring-orders), [conversion](source/recovery.rst#state-conversion) |
| Recover or audit executions | `flex.py`, `flex_csv.py`, `book/flex_recovery.py`, `scripts/audit_flex_executions.py` | [Flex](order-recovery.md#flex-recovery), [audit](source/recovery.rst#offline-flex-audit) |
| Change stores, reporting or logs | `datastore/`, `databases.py`, `async_wrappers.py`, `blotter.py`, `logging/` | [Storage](source/storage.rst), [log review](log-review-guidance.md) |

## Startup and reconciliation

1. `haymaker strategy.py` constructs LiveRuntime and installs RuntimeContext
   before importing the strategy. After the supervisor probe, the workload
   initializes selectors and Contract details before Controller reconciliation.
2. Scheduled ticks coalesce during adjustments or roll execution until
   settlement or one broker request timeout. Explicit sync runs immediately
   under the sync lock. It defers only differences within possible working
   order movement on each concrete Contract. A larger difference fails even
   under `correct`. See the [worked example](order-recovery.md#scheduled-and-explicit-comparisons).
3. After comparing orders and positions, `SyncCoordinator.run` calls
   `recover_brackets()`, then `future_roller.recover()`. A Book mutation
   during roll recovery requires another comparison before `sync_brackets`.
   Streamers start only after successful startup reconciliation.

## Other tasks

| Task | Start here | Guides |
| --- | --- | --- |
| Historical download | `dataloader/runtime.py`, `dataloader/dataloader.py`, `dataloader/pacer.py`, `dataloader/scheduling.py`, `dataloader/store_wrapper.py` | [Usage](source/dataloader.rst), [implementation](dataloader.md) |
| Dataframe research | `research/signal_converters.py`, `research/upsampling.py`, `research/stop/`, `research/bootstrap/` | [Research](source/research/index.rst), [timing and parity](research.md) |
| API documentation | `docs/source/index.rst`, `docs/source/conf.py` and `docs/sphinx_helpers.py` at repository level | [Documentation rules](../AGENTS.md#documentation), [validation](../AGENTS.md#validation) |

## High-Level Purpose

Haymaker is a Python framework for building Interactive Brokers trading systems on top of `ib_insync`. It has four main operating surfaces:

- live strategy execution as a long-running event-driven process,
- historical data download from Interactive Brokers into Arctic/Mongo-backed stores,
- experimental event-driven simulation of strategy component graphs from saved
  dataloader bars, and
- dataframe-first research and vector backtesting utilities.

The package is still alpha-stage. The event-driven simulator is an experimental
extra and is not fully functional. It is separate from the active research
vector backtester and stop engine.

The event-driven backtester is a programmatic experimental extra. It installs a
simulation runtime, invokes a user strategy factory, reads bars and
contract-specific metadata through the read-only `BacktestDataStore` protocol,
and replays the data through
the live-style component graph. Backtester-owned adapters replace Interactive
Brokers, wall-clock sessions, and external framework persistence; live socket
supervision and broker-state reconciliation are outside its scope.

### Event-driven Backtester (Experimental)

- `haymaker/backtester/`: programmatic strategy-graph simulation built around
  `Backtester(store, start=None, end=None, initial_cash=100_000.0,
  slippage_ticks=0.0)` and `await backtester.run(strategy_factory)`, with
  backtester-local runtime, broker, clock, session, fill, and persistence
  adapters.
- The input store uses the dataloader's `whatToShow` plus bar-size library naming.
  Bars define available sessions, while contract expiry and other
  contract-specific values come only from datastore metadata.
- Complete MKT, LMT, and STP fills and fixed OCA brackets form the initial
  execution boundary. Missing commission metadata means zero commission;
  tick-based slippage and fixed brackets require a positive `minTick`.

- `await Backtester(...).run(strategy_factory)` is the programmatic entry point
  for experimental event-driven simulation; there is no backtester CLI.
- Research code usually imports from `haymaker.research`, `haymaker.research.stop`, or `haymaker.research.backtester`.

### Event-driven Backtester Flow

1. The caller supplies a read-only `BacktestDataStore` (normally an
   `AsyncDataStore`) configured for a dataloader library and calls
   `await Backtester(...).run(strategy_factory)`.
2. The backtester reconstructs exact Contracts from series metadata, installs an
   isolated simulation runtime, and calls the factory to build the ordinary
   strategy component graph.
3. The replay clock walks the union of saved bar timestamps. Bar presence is the
   sole session signal for each Contract; missing data means no session at that
   point.
4. A completed bar is emitted through the event graph and asynchronous callbacks
   settle before the clock advances. Orders created from that observation become
   eligible only on the Contract's next saved bar.
5. The simulated broker produces complete MKT, LMT, and STP fills and fixed OCA
   cancellation events through the normal controller and Book path. Commission
   defaults to zero when absent; configured slippage and bracket prices require
   metadata `minTick`.
6. Trailing and adjustable orders, partial fills, open-position futures rolls,
   and live sync/recovery are not simulated.

Do not commit real `.env` files. `.gitignore` already ignores `.env`, `.venv`, generated builds, local backtests, and credential files.

## Technical Debt

- The event-driven backtester remains experimental and incomplete. Its supported
  order boundary excludes trailing and adjustable orders, partial fills,
  open-position futures rolls, and live synchronization/recovery.
- Several modules contain explicit TODO/deprecated comments, especially dataloader futures selection, research numba tools, store deprecations, and old backtester utilities.

Dashboard is experimental and should not be looked at.
