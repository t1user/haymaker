# Stage 1. Restore default pytest collection

## Scope and dependencies

This stage is independent. The requested collection change is already in the working
tree in `tests/conftest.py`. Keep it separate from the plan files when committing.
There is no runtime change.

## Implementation

Use the directory-relative `collect_ignore` list in the shared test configuration to
exclude only `test_event_backtester.py` before pytest imports it. Leave the file in
place. A skip marker applied after import cannot prevent a collection failure. Avoid
wildcard exclusions that would also suppress the separate research suite.

## Validation

Run `.venv/bin/python -m pytest --collect-only -q` from the repository root. Check
that the excluded file contributes no nodes and the research suite still contributes
its normal nodes. Run `.venv/bin/python -m pytest` without command-line exclusions.
Check `tests/conftest.py` with the project's Black command.

For each later stage, start with its focused tests and follow the
[project validation rules](../../../../AGENTS.md#validation). Run the full suite and
mypy before each authorized commit. Use Black for changed Python files and strict
Sphinx checks for changes to the execution guide or public docstrings.
