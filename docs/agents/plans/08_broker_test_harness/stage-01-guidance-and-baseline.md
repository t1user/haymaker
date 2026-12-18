# Stage 01. Set the testing policy and establish the baseline

## Scope and dependencies

Start here. Read every stage before implementing. Change the root `AGENTS.md`
under Validation. Use a short link from the extension checks in
`haymaker/components/AGENTS.md` if needed. Keep the policy in one place.
This stage changes guidance only. No stage authorizes edits to production
code, broker libraries, profiles, credentials or database contents.

## Proposed text for AGENTS.md

> Run tests offline by default. Ordinary tests and CI should never connect
> to IB Gateway or Trader Workstation (TWS). This includes local sessions and
> paper accounts. Use synthetic data, the installed library without a socket,
> and existing logs or recorded observations where appropriate.
>
> If a connection is necessary or would materially help confirm IB behavior
> that cannot otherwise be verified, discuss it with the operator first.
> Explain the unanswered question, what the offline evidence leaves open,
> the smallest useful experiment and possible effects on the running session
> or account. Agree on whether to proceed, who runs it, the intended session
> and the permitted actions. Wait for explicit agreement before connecting.
> Permission to observe does not authorize placing, modifying or cancelling
> orders, changing settings or interrupting an existing client.
>
> Keep connected investigations separate from routine tests. Record only the
> relevant observations, remove account identifiers and secrets, and reproduce
> the result offline when practical. If the behavior remains unknown, say so.
> A simulation establishes how Haymaker responds to a scenario. It cannot
> establish that IB sends that scenario.

An approved investigation is a separate operator decision. A running Gateway,
a configured port, a pytest marker or previous access grants no permission by
itself. Continue independent offline work while a question is open. Do not
add a live test runner, an opt-in switch or a general networking framework.

## Coverage review before changes

Record the starting revision and any unrelated changes. Confirm the current
test names and source behavior at implementation time. The review used
`6743cf2`. Preserve the existing configuration isolation and database guards in
`tests/conftest.py`. Use the shared runtime fixtures in `tests/runtime_helpers.py`.

Before running or collecting tests, inspect the selected fixtures and
entry points for connection attempts. If a test requires a running Gateway
or TWS, leave it out of the offline run, identify it in the report and use
the policy above. Collect the baseline and run these five files. Repeat
the selection after changing shared behavior.

```bash
.venv/bin/python -m pytest -q --tb=short \
  tests/test_signal_execution_end_to_end.py \
  tests/test_contract_execution_end_to_end.py \
  tests/test_roll_end_to_end.py tests/test_bracket_recovery.py \
  tests/test_broker_parity.py
```

For collection add `--collect-only`. Collect the wider selection in stage 08
too, omitting the new file proposed in stage 02. For every removal or merger record
the original test and parameter, failure it catches, surviving test or reason
the premise is invalid, and how to verify the replacement. Keep these notes
with the relevant stage or review report. Avoid a permanent second catalogue.

## Rules for every stage

- Keep useful checks until their replacements run. Prefer changing a single
  assertion over deleting the scenario. Preserve independent failure cases
  even when they exercise the same function.
- Distinguish a verified library behavior, an observed IB sequence, a local
  policy and a deliberately injected fault. An unusual sequence can still
  test a real recovery hazard.
- Start with a concrete failure or an existing test that needs migration.
  Add a simulator operation only if it supports such a case. Exercise timing
  variants in focused tests and keep the ordinary end-to-end path short.
  Avoid multiplying every pipeline by every possible callback order.
- If the corrected test exposes a production defect, follow stage 07's
  reporting procedure immediately. Continue unrelated work. Do not fix it
  here, silently skip it, or weaken the expected outcome to fit the code.
- Each stage represents one logical commit under the repository workflow.
  Check the diff and run focused tests before expanding validation. Apply
  the existing commit and authorization rules.

## Verification

A reviewer can find the offline default and the exception procedure from
Validation alone. Walk through an offline wrapper check, a question about an
unobserved IB response and a proposed paper order. Only the wrapper check
can proceed under this plan. Record baseline failures and distinguish local
test infrastructure problems from application failures.

## Baseline at `6743cf2`

The only unrelated change was an untracked plan directory. The five files
collected 432 cases and the wider selection collected 990. The entry points
use disconnected IB instances, fake storage and the existing configuration
guards. No case required a session. The sandbox denied a local socket pair
write and the first asynchronous roll checkpoint timed out draining Book.
All 432 passed outside the sandbox with the same offline command.

Validation permits a disconnected wrapper comparison. An unobserved IB
response stays unknown without evidence. A proposed paper order requires
separate operator agreement that explicitly covers submission.
