# Working on components and strategies

Read the [root rules](../../AGENTS.md) and follow the relevant sections of
[runtime and components](../../docs/runtime-and-components.md). For external
strategies, read the strategy project's instructions too. Use the
[terminology reference](../../docs/source/terminology.rst) throughout.

## Before editing

- Use [composition examples](../../docs/source/example.rst) and the
  [public API](../../docs/source/components.rst) to check supported hooks.
  Preserve the [message and allocation contracts](../../docs/source/execution.rst#trading-messages).
  Keep dataclass Atoms at `eq=False` at every decorated level. Copy shared
  inputs before mutation.
- For signals or allocation, check the
  [pending direction rule](../../docs/runtime-and-components.md#signal-execution-processing-and-allocation).
  Use the same Book direction for processor decisions and intent validation.
  Keep Portfolio and PortfolioWrapper separate. Use one execution mode and
  one [rolling setting](../../docs/source/configuration.rst#futures-settings)
  per process. Validate target addresses against the registry.
- Before execution, routing or bracket work, read
  [model recovery](../../docs/runtime-and-components.md#execution-and-routing)
  and [accounting](../../docs/order-recovery.md). Use Controller for broker
  work and Book for accounting. Do not overwrite the held position's protection inputs on acceptance.
- For selection, roll orders, brackets or roll recovery, follow
  [roll sequencing](../../docs/futures-rolling.md). Preserve reservations,
  confirmed writes, cancellation evidence and fresh endpoint comparisons.
  Discover rolls from holdings. Never change a decision to move an expiry.
- Check [storage](../../docs/source/storage.rst) before changing persistence.
  Read [supervisor instructions](../supervisor/AGENTS.md) for changes to restart
  behavior. Keep timeout ownership and workload generations separate.

## Package and public API

- Each public leaf module owns `__all__`. Package initializers aggregate those
  lists. Each leaf export is promoted to the public toolbox. Names must be
  unique across modules. Do not maintain duplicate hand-written export lists.
- Keep `aggregators.py` (IB bar transformations) separate from
  `dataframe_aggregators.py` (pandas history, persistence and transformations).
  The latter is public, not an implementation detail.

## Checks

Follow [offline validation](../../AGENTS.md#validation) and use the shared
runtime fixtures. Start with the affected tests under `tests/`.

| Change | Focused evidence |
| --- | --- |
| Composition and exports | `test_base.py`, `test_component_docstrings.py`, connection and message validation |
| Bars, storage or monitors | `test_streamers.py`, `test_aggregators.py`, `test_dataframe_aggregators.py`, `test_timeout.py`, ACTIVE/NEXT audit boundaries |
| Signal and allocation | `test_signal_models.py`, `test_signal_processors.py`, `test_portfolio.py`, full scalar and paired transition matrices |
| Execution | `test_execution_models.py`, `test_bracket_execution.py` and both execution end-to-end suites. Verify supersession, ownership, attribution and OCA outcomes after partial and full fills. |
| Recovery and rolling | [Recovery coverage](../../docs/recovery-verification.md#recovery-coverage), including duplicate fills and callbacks, ID rebinding, delayed confirmations and restarts. |
