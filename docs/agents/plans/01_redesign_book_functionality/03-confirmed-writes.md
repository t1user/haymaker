# Stage 03. Confirm and recover ordered Book writes

[Plan and shared checks](01-broker-order-identity.md) · Requires [02 · Preserve the accepted signal decision](02-decision-metadata.md).

One PR, one commit. Suggested subject `Recover interrupted Book writes as one ordered operation [llm]`.

## Outcome

Book can tell when a specific change has reached storage. A restart can finish a fill that reached the order document but missed its position update. No worker consults a mutable Trade or current position to reconstruct a past operation.

## Write protocol

1. Keep one `PersistenceWriter` in `haymaker/book/persistence.py`. Use the existing critical `SyncQueueRunner` in `haymaker/async_wrappers.py` with ordered execution, DRAIN and one failure halting dependent work. A single process owns this Book. Do not rely on multi-document Mongo transactions or add one queue per owner.
2. In `haymaker/book/core.py` validate a mutation, compute all its effects and capture detached, encoded final documents on the event loop. Book collects writes from its private stores. Enqueue one operation, never a sequence of separate owner tasks. No callback awaits storage. Single-document changes can use one acknowledged atomic write.
3. For each multi-document operation use a single reserved `state` document, `pending_write_targets`. The sequential worker alone owns this slot. Store an operation ID and ordered, absolute replacements or explicit clears with their collection and natural keys. Include the order, changed execution owners, affected roll and any other required state. Do not store increments or a list of IDs that would require reconstructing values from history.
4. Write the pending document first, then order evidence, then affected owners and roll state. Clear the matching pending operation last. Acknowledge only after all steps succeed. Bound document size before the first write. For a reset that exceeds one document, persist a reset-in-progress marker in `state` before the first batch and clear it only after the final acknowledgement. The Controller's in-memory reset flag alone cannot survive a crash. Block startup on an interrupted reset until its remaining work and fresh broker flatness have been verified. Keep ordinary fills indivisible.
5. Give each accepted operation a monotonically increasing in-process sequence. Deliver success or failure to the loop thread. Record the last acknowledgement in queue order. For each affected resident order track its latest required sequence. A delayed acknowledgement for fill A cannot release an order changed by fill B. Acknowledgement handling must finish before shutdown reports a drained writer.
6. In `haymaker/saver.py` provide a strict Book write path. Require acknowledged results, correct keys and matched revisions. Guard new writes against collision with a different archived order. Match replays of the same operation idempotently. Treat duplicate keys, unmatched stale writes and swallowed priority failures as failures. Leave unrelated savers alone. Specify the same contract for test doubles, including aware UTC timestamps.
7. On a cold restore, inspect the one pending slot before decoding state or orders. Validate its schema and destinations. Reapply the same values and clear the slot. Repeated interruption must converge. A malformed record, inconsistent revision or storage failure blocks startup. A supervisor reconnect keeps the running Book and its queue.
8. Route failures to the trading-disabled path immediately, preserve evidence and drain with the existing bounded shutdown. Retain the synchronous path for isolated tests and offline conversion. Require queued writes for live execution so `save_async: false` cannot silently block trade submission. Document the live setting in the startup configuration and storage guides.

## Acceptance and crash boundaries

Run `.venv/bin/python -m pytest tests/test_async_wrappers.py tests/test_saver.py tests/test_book_recovery_boundaries.py tests/test_book.py tests/test_config.py`.

| Interruption | Required result |
| --- | --- |
| Before the pending write reaches storage | Only the previous durable state exists. Broker evidence must restore the missing work. A never-saved submission can require operator review. |
| After prepare, after each target, or before clear | A fresh Book completes the exact stored values once, even if recovery itself fails midway. |
| After clear but before the loop sees success | The database already contains all effects. Restore cannot double-apply the fill. |
| Worker fails while another fill is queued | No dependent write passes the failure. Trading stays disabled. The order remains resident. |

Block a fake saver while two callbacks change the same position. Assert distinct snapshots, ordered completion and a responsive event loop. Test a retry of the initial insert, a genuine collision, cancellation during a started write, drain timeout, reset and an empty pending slot. Update `AGENTS.md` with the startup exception for replaying this slot.

Next step · [04 · Serialize fill accounting and make blotter write-only](04-callbacks-and-blotter.md)
