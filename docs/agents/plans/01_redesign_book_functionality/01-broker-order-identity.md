# Stage 01. Fix broker order identity and assign orderRef

Start here.

One PR, one commit. Suggested subject `Keep broker order IDs stable and tag each submission [llm]`.

## What this sequence delivers

Book restores current execution state and unfinished orders once. During trading, Controller consults Book in memory and compares it with IB. A completed order leaves memory after its last required write succeeds. Historical accounting belongs in an offline Flex audit.

The baseline is `components-model-refactor` at `836c4f2`. Use `dev` at `99faaca` for the production behavior and conversion examples. Each stage builds on the previous commit. Keep the sequence on the development branch until stage 14. Intermediate commits must pass their tests. They are unsuitable for production cutover on their own.

- [01 · Fix broker order identity and assign orderRef](01-broker-order-identity.md)
- [02 · Preserve the accepted signal decision](02-decision-metadata.md)
- [03 · Confirm and recover ordered Book writes](03-confirmed-writes.md)
- [04 · Serialize fill accounting and make blotter write-only](04-callbacks-and-blotter.md)
- [05 · Handle live exceptions and full manual closes](05-live-executions.md)
- [06 · Reconcile known orders across retries](06-reconciliation.md)
- [07 · Make protection and roll recovery independent of order history](07-protection-and-rolls.md)
- [08 · Store positions with their execution owner](08-position-ownership.md)
- [09 · Retire completed orders and bound startup reads](09-order-termination.md)
- [10 · Fetch and validate Flex execution reports](10-flex-input.md)
- [11 · Resolve known execution gaps with Flex](11-flex-recovery.md)
- [12 · Convert settled dev data in bounded batches](12-conversion.md)
- [13 · Audit historical accounting offline](13-flex-audit.md)
- [14 · Prove recovery and scale before cutover](14-cutover-verification.md)

## How to resolve conflicting requirements

The decisions in this thread take precedence over both files in `docs/agents/`. The two inputs are `components_refactor_outstanding.md` and `offline-stop-accounting.md`. The plan includes the evidence and tests needed to implement the decisions without those files.

| Problem in the handoffs | Decision and alternative |
| --- | --- |
| An external reader needs net holdings even when flat | Stage 08 publishes the mode and a recipe for grouping current state by `conId`. A second stored `ContractPosition` would duplicate each fill and roll write. Delete it. |
| Two cancelled orders can hide offsetting missing fills | Stages 06 and 09 enforce the larger verified quantity while the orders are resident. Once retired, even a matching historical Trade cannot reopen an order. Stage 13 covers that limit. |
| A missing stop explains a plausible position difference | Preserve the unresolved order and evidence. A guessed correction risks counting the same move twice. Stages 06 and 11 require executions or reviewed offline repair. |
| A report can contain every recent execution | Stage 11 uses it only for known gaps. Stage 13 covers unknown offline activity separately. No historical Mongo lookup, execution cache or callback hold. |

## Checks for every implementation PR

- Start with the focused tests in its file. Use `.venv/bin/python`, `tests/runtime_helpers.py` and the existing broker fakes. Test restoration in a fresh Book without replaying transient callbacks. Keep the shared fixtures and affected callers green in the same commit.
- Before a commit run `.venv/bin/python -m pytest` and `.venv/bin/python -m mypy haymaker`. Check changed Python with project Black, following the repository's sandbox rules. Run `.venv/bin/python -m sphinx -n -W --keep-going -b html docs/source /tmp/haymaker-docs` for documentation changes. Check the staged diff for secrets.
- Change the owning guides and tests with each behavior change. Use `docs/source/terminology.rst`. Keep the converter's emitted schema and fake tests aligned at every schema change. Use one current schema on this branch. No compatibility reader for intermediate commits.
- No live requests, production changes, real conversions, credentials in fixtures or changes to `.env`. Commit subjects are suggestions for later implementation.

## Stage 01 changes

1. In `haymaker/book/orders.py` capture the first accepted nonzero `orderId` independently of the mutable Trade. Keep the accepted client and nonzero `permId`. Allow the initial zero `permId` to become known. Use a resident lookup by order ID with verified permanent ID fallback. Check both identities before changing any object or index. Preserve actual execution IDs and accumulated logs.
2. On reconnect under the same username and client, allow a fresh Trade with zero order ID to bind by a known permanent ID. Keep the saved key. Fail on different nonzero order IDs for one permanent ID, conflicting permanent IDs or an incompatible client. Preserve original evidence. In `haymaker/controller/sync_routines.py` remove both unconditional order ID assignments in `handle_inactive_trades` and `resolve_completed_trades`. Validate before binding a replacement, including when a Trade is already present in the IB cache. Remove renumbering, `previous_order_ids`, position rekeying and superseded-record inference. Reject ambiguous source data in conversion.
3. In `Controller._submit_registered_trade` set `order.orderRef = uuid4().hex` once per new submission before `trader.trade`. Reserve the field for Haymaker. Cover entries, exits, each protective child, adjustments, rolls, copied replacements, reset and emergency reset. A true modification retains its reference. Imported and manual orders keep their actual reference, including blank.
4. Save the reference on `OrderInfo` and in its encoded document. Preserve it across a sparse broker rebind. Flag conflicting nonempty references. Runtime matching still uses broker IDs. UUID generation needs no durable counter or pre-send I/O.
5. Keep attribution validation and the in-memory writer health check before submission. After submission register the Trade, queue the initial write and bind required callbacks before returning in the same turn. Preserve the deferred `newOrderEvent` check. A crash before the first durable write can lose attribution. Never resubmit solely because a record is absent.

## Acceptance

Run `.venv/bin/python -m pytest tests/test_book_collections.py tests/test_controller.py tests/test_broker_parity.py tests/test_roll_end_to_end.py`.

- Replace the renumbering expectation with the conflict cases. Reproduce the NQ example, saved order 81586 returning with zero ID and permanent ID 1429084320. Recover once, retaining the execution's original broker fields.
- Capture references at fake broker entry and after restore. A fresh child and its replacement differ. A modification matches. Exercise synchronous event emission, submission rejection and a stalled writer. Prove the caller can attach callbacks before the event loop resumes.
- Update the identity sections of `AGENTS.md` and the execution guide. Document the [IB binding limitation](https://interactivebrokers.github.io/tws-api/modifying_orders.html) for a different username.

Next step · [02 · Preserve the accepted signal decision](02-decision-metadata.md)
