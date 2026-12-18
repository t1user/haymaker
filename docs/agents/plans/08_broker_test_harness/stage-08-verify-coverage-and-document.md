# Stage 08. Verify retained coverage and document the test boundary

## Scope and dependencies

After stages 01 through 07, update the Recovery coverage section of
`docs/recovery-verification.md` and the testing links in `AGENTS.md` and
`haymaker/components/AGENTS.md` as needed. Keep the connection policy in the
root guide. Leave production contracts, public trading instructions, storage
benchmarks and operator configuration alone.

Describe how to run an offline wrapper comparison, exercise a broker event,
hold a confirmation, and supply incomplete history on reconnect or restart.
Explain which quantities the simulator knows and which events Haymaker can
observe. Identify what the installed library establishes and what still
requires operator evidence. Avoid claims that a synthetic case establishes
live IB behavior. Document supported usage without historical counts.

## Offline validation

Run the direct broker tests first. Repeat the stage 01 selection with the
ordinary defaults, then run this wider selection from the repository root.
Use the same files for collection when comparing node IDs. Include any
additional affected in-scope test file.

```bash
.venv/bin/python -m pytest -q --tb=short -m "not mongo" \
  tests/test_signal_execution_harness.py tests/test_broker_parity.py \
  tests/test_signal_execution_end_to_end.py \
  tests/test_contract_execution_end_to_end.py \
  tests/test_roll_end_to_end.py tests/test_bracket_recovery.py \
  tests/test_book.py tests/test_book_collections.py \
  tests/test_book_recovery_boundaries.py tests/test_bounded_recovery.py \
  tests/test_controller.py tests/test_future_roller.py \
  tests/test_execution_models.py tests/test_bracket_execution.py \
  tests/test_flex_recovery.py tests/test_components_migration.py
.venv/bin/python -m mypy haymaker/book haymaker/controller haymaker/components
```

Use the repository's required pre-commit checks and exclusions. Run Black
on changed Python files under the applicable sandbox rules. Run timing
cases both alone and in the suite to catch leftover listeners or pending
tasks. Use no real account, production data, Flex service or external
database. No connected experiment is part of acceptance.

## Final review

- Compare the starting and final collection by behavior. Account for each
  deletion, merged parameter, changed expectation and new scenario using
  the stage 01 notes. Confirm every surviving test still runs. Distinguish
  verified replacements from changes deferred under stage 07.
- Confirm coverage of signal and contract execution, opposing owners,
  commissions, manual orders, identity conflicts, position mismatches,
  missing protection, reset, interrupted writes, bounded restore, Flex
  recovery and both roll modes. Preserve explicit limits on broker requests
  and storage work where they protect a documented guarantee.
- Inspect the final diff, including untracked files. Only tests, test helpers,
  testing guidance and this plan may change. Check that the ordinary test
  path cannot initiate an IB connection. Confirm the operator exception is
  clear and that no live credentials or captured account data were added.
- Report validation commands and outcomes, remaining failures, reproducible
  production issues and unresolved assumptions. Identify any acceptance
  check that remains unverified. Keep proposed production work separate.
