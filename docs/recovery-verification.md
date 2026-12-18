# Recovery verification

Run the offline checks from the repository root. The tests use fake brokers
and stores. The opt-in benchmark starts its own local `mongod` in a temporary
directory and accepts no database URI.

```bash
.venv/bin/python -m pytest -s tests/test_bounded_recovery.py
.venv/bin/python scripts/benchmark_book_restore.py --run
```

## Synthetic measurements

On 2026-12-13 with Python 3.12.13 and MongoDB 4.2.23, the unhinted
`{"terminated": false}` query used `terminated_1` at every size. Four signal
owners each held one Contract with one unfinished stop. Synthetic archive
rows contained the indexed fields only.

| Archived rows | Returned | Documents examined | Keys examined | Index build, s | Restore, ms | Python peak, KiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4 | 4 | 4 | 0.0589 | 17.675 | 337604 |
| 10,000 | 4 | 4 | 4 | 0.2124 | 16.263 | 337604 |
| 1,000,000 | 4 | 4 | 4 | 3.6198 | 3.548 | 337604 |

Restore includes saver construction with indexes already present. Peak
resident memory is the Python process high-water mark including imports
and fixture creation. It excludes the separate Mongo server. The runs
share a process and warm caches. The check rejects a collection scan or
extra archive work. Timings vary with load.

The fake saver checks the exact filter and counts reads and decodes.
Only the MongoDB benchmark varies the number of archived orders.
The fake tests require three state reads, one filtered order read and
four order decodes. Three reconnect comparisons made no
accounting reads or writes, execution requests or Flex requests. With
2,000 unrelated session fills each pass visited exactly 2,000. With an
earlier write stalled, a sample submission reached `trader.trade` after
891.1 microseconds and returned after 2,219.9 microseconds. The worker
remained blocked until the test released it.

After 20 entry and protective exit cycles the fake broker still held
60 Trades and 40 fills. Book retained no orders, event bindings, fee
timers or pending writes. The live blotter buffer was empty. The roll
tests separately check listener removal after commissions arrive.

A separate synthetic offline audit query over 10,001 orders used
`audit_execution_time` and examined one key and one document for one
matching execution. This index belongs on the offline copy.

## Recovery coverage

The test broker returns a local `PendingSubmit` Trade with its order ID.
Acknowledgement runs on a later loop turn. Tests can hold it to exercise
rejection, cancellation, a fill before acknowledgement or a disconnected
session. Book must register the order before the first callback.

For live fills, the broker appends each execution and emits execution details
and the Trade fill event before status. The IB status, Trade status and
terminal events run together. Explicit BAG legs can follow aggregate status.
For local cancellation requests, IB emits the Trade cancel and status events
before the IB cancel and status events. The test broker follows this sequence
and can delay confirmation to allow fills during cancellation.
Missing evidence tests use independent completed orders and execution history
after disconnection. They verify one refresh and a stop on unresolved gaps.

- `test_book_recovery_boundaries.py` checks interrupted operations,
  revision conflicts, acknowledgement order, drain failure and reset markers.
- `test_controller.py` and `test_broker_parity.py` cover live and cached
  evidence, manual closes, offsetting gaps, missing stops and reset outcomes.
- `test_flex_recovery.py`, `test_flex_input.py` and `test_flex_audit.py`
  compare exact and blank references, overlapping executions, callback
  races, fees and historical differences that leave a matching broker net.
- `test_bounded_recovery.py` checks cancellation, reconnect and a fresh
  restore between full Flex resolution and final marker confirmation.
- `test_roll_end_to_end.py` compares the independent broker ledger with
  current and restored Book quantities on both expiries. It covers shared
  orders, zero-net quotes, partial fills, missing legs, late fees, old and
  destination exit races, rejected replacements and restart between transfers.
- `test_future_roller.py` checks the saved cursor and exposure while late
  explicit legs replace the BAG fallback. `test_book_recovery_boundaries.py`
  interrupts registration and execution writes and verifies marker replay.
  A saved submission intent without a verified order requires review.
- The signal and contract end-to-end tests, bracket recovery and
  conversion tests check holdings and protection across restarts.

These checks use synthetic data. Follow the [cutover and rollback
procedure](source/execution.rst#cutover-and-rollback) before deployment.
