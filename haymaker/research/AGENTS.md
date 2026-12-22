# Dataframe research timing and parity

Read the [root workflow and offline testing rules](../../AGENTS.md) first.

Follow [timing and parity](../../docs/research.md) and the
[published research guide](../../docs/source/research/index.rst).
Read `haymaker.research.signal_converters` before timing changes.
Never move signals, stops or prices across bars without an explicit test.
Upsample signals before deriving executable positions. Verify Python and
Numba parity for changes to either engine.

## Validation Defaults

- Focused research checks:
  `.venv/bin/python -m pytest tests/test_research`.
- Research typing and lint checks:
  `.venv/bin/python -m mypy haymaker/research tests/test_research`
  and `.venv/bin/python -m flake8 haymaker/research tests/test_research --select=F401,F821,F841,E501`.
- Preserve imports from `haymaker.research` when moving public
  functions, unless the user explicitly asks to break compatibility.
