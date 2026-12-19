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

## Final verification

At `4c2784c` the 14 direct cases passed first. The five files collected
and passed 447 cases, up from 432. The wider selection collected and passed
1,018 cases, up from 990. All 21 cases from ten timing tests also passed
when each test function ran in a separate pytest process. The two commands
in the recovery guide passed. Mypy passed on the three packages above.
Black passed on all 13 changed Python files.

Of the original wider selection, 988 node IDs still run unchanged by name.
Stage 03 records the two variants replacing the original acknowledgement
node. Stage 07 records the verified merger of the regular close check.
The other 28 new IDs cover the direct broker checks, inactive cancellation,
201 and 202, historical caching, execution before acknowledgement, suspended
recovery, both roll modes, conflicting status and missing entry status.

The wider run retained opposing owners, manual orders, commissions, identity
conflicts, mismatch and protection checks, reset, interrupted writes,
bounded restore and Flex recovery. The broker request and storage bounds
remain covered. The selected fixtures and entry points use disconnected
clients and synthetic storage. No connected experiment ran.

The isolated repeated target and both missing final status probes still
fail on unchanged production code. Stages 06 and 07 give the reproductions
and distinguish them from the passing recovery cases. The tests cannot
establish whether IB would deliver these sequences or how long a final
status could remain outstanding.
