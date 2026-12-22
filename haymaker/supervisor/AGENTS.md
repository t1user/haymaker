# Supervisor transitions and cleanup

Read the [root workflow and offline testing rules](../../AGENTS.md) first.

Before changing states, follow [lifecycle and race ordering](../../docs/supervisor.md)
and [operator policy](../../docs/source/supervisor.rst). Keep the supervisor
responsible for its own IB socket only. Use `request_restart(reason)`.
Keep accounting active during cleanup. Read [log review](../../docs/log-review-guidance.md)
before incident work.

## Extending behavior

Classify a new signal as an immediate rebuild, broker-loss wait followed by
probe, state-local health evidence, or informational context before wiring it.

- Keep recovery flow in this package; Controller exchanges the injected restart callback
  and connection-unavailable event.
- Cancel state-owned tasks and event subscriptions on every state exit.
- Use `wait_for_wakeup_or()` for waits that broker events must interrupt.
- Keep transitions observable without logging the same event in multiple owners.
- Test normal flow, repeated signals, stop/restart priority, cancellation,
  cleanup ordering and stale events after a transition.

## Validation

Use the root validation policy, with these focused suites:

- Lifecycle and exports:
  `.venv/bin/python -m pytest tests/test_supervisor.py tests/test_supervisor_package.py`
- Controller interaction: add `tests/test_controller.py`.
- Dataloader ownership: add `tests/test_dataloader_runtime.py`.
- Package typing:
  `.venv/bin/python -m mypy haymaker/supervisor tests/test_supervisor.py`
