# Working in Haymaker

Haymaker is an event-driven Interactive Brokers framework built on `ib_insync`,
with a historical dataloader and separate dataframe research tools. Live order
execution, reconciliation and futures rolling are high-risk code.

Use the [terminology reference](docs/source/terminology.rst) in documentation,
code comments, class, function, property and variable names, diagnostics, and agent
conversations about Haymaker. Use bracket for orders with the `STOP_LOSS`
or `TAKE_PROFIT` role. Preserve existing identifiers and broker messages
verbatim when quoting them. New synonyms require an explicit decision and
coordinated updates.

## Workflow and scope

- Explain your understanding before editing. Make a short plan for non-trivial
  work. Reviews and discussions are read-only unless changes are requested.
- Prefer minimal, explicit changes and short functions. Preserve unrelated
  work. Ask before architecture changes or adding dependencies. Explain the
  tradeoffs.
- Update relevant user and agent documentation when behavior, architecture,
  setup or conventions change. Document current contracts, not implementation
  history or historical test counts.
- Keep shared rules here and subsystem rules in the owning scoped guide. Link
  instead of repeating them. Machine paths, launch profiles and account/port
  preferences belong in the user's strategy project's `AGENTS.md`.
- Use type hints, `pathlib`, pytest and Black. New public APIs need usage-focused,
  Google-style, Sphinx-compatible docstrings. Internal documentation should
  explain ownership, ordering and non-obvious invariants.
- Direct event callbacks use camelCase matching the event name
  (`orderStatusEvent -> onOrderStatusEvent`). The IB `errorEvent` callback is
  `onErrEvent`, since many messages are informational. Helpers, internal hooks
  and injected callbacks use snake_case.
- Operational logs use the word `error` only for genuine failures needing
  attention. Routine recovered outages must not leak exception names such as
  `TimeoutError` into lifecycle messages.
- Commit only with explicit instruction or when recording the plan before
  implementation as described below. Append `[llm]` to commit messages.
  Never push. Before committing, run pytest and mypy successfully and check
  the staged diff for secrets. Ensure secrets are ignored. Do not modify
  `.env` or credential files.
- Explain deletions. Do not execute database migrations or change production
  configuration as part of implementation.
- Dashboard is experimental and should not be inspected.
- Exclude the event-driven backtester from all work, including planning,
  reviews, implementation and validation. Do not inspect, modify or rely on
  its code, tests or documentation.

## Where to start

Use the [codebase map](docs/codebase-map.md) to find modules. Read the
following guides **before** work on each affected subsystem, even when you
start at the repository root or only change tests. Nested instructions may
not be loaded. Follow the linked implementation constraints as project rules.

| Task | Required reading |
| --- | --- |
| Book, persistence, conversion or audit | [Accounting and recovery](docs/order-recovery.md), [storage](docs/source/storage.rst) and [verification](docs/recovery-verification.md) |
| Controller, Trader, reset or sync | [Accounting and recovery](docs/order-recovery.md), [verification](docs/recovery-verification.md) and [operator recovery](docs/source/recovery.rst) |
| Atom, Pipe, components, routing, brackets or strategy composition | [Components instructions](haymaker/components/AGENTS.md), including for external strategies. Also read the strategy project's own instructions for configuration, data and operations. |
| Futures selection or rolling, including Book and Controller changes | [Components instructions](haymaker/components/AGENTS.md) and [roll sequencing](docs/futures-rolling.md) |
| Live startup, contracts, configuration, queues or storage | [Runtime and components](docs/runtime-and-components.md) and the [configuration](docs/source/configuration.rst) or [storage guide](docs/source/storage.rst) |
| Connection recovery, downloads or dataframe research | Read the applicable [supervisor](haymaker/supervisor/AGENTS.md), [dataloader](haymaker/dataloader/AGENTS.md) or [research](haymaker/research/AGENTS.md) instructions. |
| Log review | Read [log-review guidance](docs/log-review-guidance.md) first. Use its evidence standards within the requested scope. |

## Documentation

- Give each public Atom its own class docstring. Explain construction,
  inputs, output, state, lifecycle, restrictions and supported hooks. Include
  a minimal use or link to a tested example. Describe inherited behavior once.
  Publish classes, properties and extension methods in the
  [component reference](docs/source/components.rst) with autodoc and Napoleon.
- Keep composition and operational consequences in [Sphinx](docs/source/index.rst).
  Reuse [tested strategy sources](docs/examples/) in the
  [examples](docs/source/example.rst). Keep private handoffs out of user docs.
- Put implementation responsibilities, event order, persistence boundaries,
  reasons and verification in developer guides. Keep instructions short and
  link to the owner. Preserve the combined project instruction budget of
  32 KiB along each directory path, with room for more specific rules.

## Implementation plans

Read the [plan procedure](docs/agents/implementation-plans.md) for authoring,
implementation or review. Routine work needs no saved plan. A request to
implement a plan or stage authorizes the initial plan-only commit of pending
plan changes before implementation. Stage commits require explicit approval.
Discuss material deviations and obtain agreement before implementing them.

- Exclude `docs/agents/plans/` from general repository searches. Do not
  browse, read, search or reference it without explicit user instruction,
  except for the design history questions described below.
- When the user identifies a plan or one of its stages, limit access to that
  plan's directory. References to other plans do not grant access to them.
- When the user asks what past decisions led to a particular design, you
  may read and cite the relevant historical plan even if the user did not
  name it. If needed, inspect plan directory names to identify it. If the
  choice is ambiguous, ask the user before opening any plan.
- When preparing, reviewing or implementing a plan, read all its stages to
  understand the design, dependencies and sequence. Implement only the
  stages the user requests.
- Apart from authoring or revising `overview.md`, use it only for an explicitly
  requested [review of the plan's implementation](docs/agents/implementation-plans.md#reviewing-plan-implementation).
- Completed or superseded plans are immutable. Never modify, rename or
  delete their files or directories. Create a new plan for subsequent
  design changes.
- Historical plans never override current user requirements, repository
  instructions, architecture documentation or the implementation.

## Book, Controller and recovery safety

- Haymaker owns all orders and positions in one account or subaccount.
  Keep broker actions in Controller and accounting mutations in Book.
  No compatibility modules, aliases, dual schemas or parallel writers.
  Require `book.save_async: true` for live operation. Never recover from
  blotter rows, rebuild holdings from order history or reopen the archive.
- Keep fill and commission callbacks synchronous and active during recovery
  and suspension. Reject new strategy work while suspended. Preserve
  reconciliation, bracket recovery, pending roll recovery and reset liquidation.
  Never infer cancellation from absence or resubmit because evidence is missing.
- Compare fresh positions by account and concrete Contract. Default to
  `position_mismatch_policy: fail`. An outage alone calls for supervisor
  recovery. A supervisor reconnect must never clear a trading-disabled latch.
  Keep [account actions](docs/order-recovery.md#reset) out of reconnects.
  Verify flatness and no open orders before `--zero`. Liquidate before
  accounting on `--reset` and exit. Do not repair state during code work.
- Use only `IBKR_FLEX_TOKEN` from the process environment for Flex.
  Never read dotenv files, store credentials or log request URLs, response
  bodies or CSV contents. Use fake HTTP and synthetic reports and stores.
- Use public `ib_insync` events and methods. Keep the original Trade for
  audit and recovery. Never patch the wrapper, intercept messages, snapshot
  fields for change detection or synthesize status. Before adding a broker
  check, identify the observed or documented behavior and the accounting
  failure it prevents.
- Derive each order's executed quantity and price from accepted executions.
  Account them immediately. Use `Trade.isDone()` for the broker lifecycle and
  `OrderInfo.unsettled` to decide when Controller can resume adjustment owners.
  Neither zero remaining quantity nor a matching broker net proves completion.
- Follow the observed live sequence in code and tests. The operator's logs
  show executions before the corresponding fill status. BAG leg details can
  follow the aggregate Filled status. Preserve these intervals. Avoid
  hypothetical missing or reversed callbacks without contrary broker evidence.

## Validation

Run tests offline by default. Ordinary tests and CI must never connect to
IB Gateway or Trader Workstation (TWS), including local and paper sessions.
Use synthetic data, the installed library without a socket and relevant
recorded observations. A simulation shows how Haymaker responds. It cannot
establish what IB sends.

If a connection would materially help resolve an open question, explain to
the operator what offline evidence leaves unanswered, the smallest useful
experiment and possible effects on the session or account. Wait for explicit
agreement on whether to proceed, who runs it, the intended session and the
permitted actions. A running Gateway, a port, a test marker or previous
access grants no permission. Permission to observe excludes placing, changing
or cancelling orders, changing settings and interrupting another client.

Keep connected investigations separate from routine tests. Record only the
relevant observations, remove account identifiers and secrets, and reproduce
the result offline when practical. Identify any remaining uncertainty.

Use the project interpreter, `.venv/bin/python`. Run the narrowest meaningful
tests first. For broad Python changes run the full suite. Report failing checks
and distinguish pre-existing failures from regressions.

```bash
.venv/bin/python -m pytest
.venv/bin/python -m mypy haymaker
.venv/bin/python -m black --check --fast --target-version py312 <changed-python-paths>
.venv/bin/python -m sphinx -n -W --keep-going -b html docs/source /tmp/haymaker-docs
```

- Sphinx reference checks need external inventories. Do not suppress missing
  references to get a clean result.
- Use `tests/runtime_helpers.py` and `atom_runtime` / `atom_runtime_factory`
  for IB, Book, registry, Controller, restart callbacks and storage dependencies.
  Do not scatter ad hoc Atom runtime monkeypatches.
- Avoid importing `haymaker.app` in focused tests unless testing that entrypoint.
  Prefer lower-level components to avoid logging/runtime side effects.
- See [recovery verification](docs/recovery-verification.md) for the bounded
  restore tests and the opt-in benchmark. Use synthetic data in the disposable
  server only. See the [cutover checks](docs/source/recovery.rst#cutover-and-rollback).
- For public changes run `tests/test_component_docstrings.py`,
  `tests/test_documentation_types.py` and `tests/test_terminology.py`.
  Check rendered examples, navigation, member links and local Markdown links.
  Use an in-scope copy of the Sphinx source tree outside the checkout
  when excluding pages. Keep the same strict flags and inventories.
- A recording establishes the events observed in that session. Disconnected
  wrapper tests establish how the installed library handles supplied messages.
  Prefer extending a realistic scenario through the next meaningful action.
  Check submitted orders and resulting holdings. Restart for durable effects.
  Remove redundant tests while preserving each distinct guarantee.
