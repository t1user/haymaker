# Historical download planning and persistence

Read the [root workflow and offline testing rules](../../AGENTS.md) first.

Before changing downloads, read [planning and persistence](../../docs/dataloader.md)
and [supported usage](../../docs/source/dataloader.rst). Read the
[supervisor instructions](../supervisor/AGENTS.md) for lifecycle changes.
Keep this package order-free. Route requests through session pacing.
Preserve time boundaries, awaited writes and final flushes across restart.
Never retry a duplicate client ID with a different ID.

## Validation

- For user-requested IB integration checks, use the supplied paper-account
  connection settings; a port number alone does not establish account mode.
- Start with focused checks:
  `.venv/bin/python -m pytest tests/test_dataloader*.py tests/test_dataloder_helpers.py --tb=short`.
- Run typing after package changes:
  `.venv/bin/python -m mypy haymaker/dataloader tests/test_dataloader*.py tests/test_dataloder_helpers.py`.
