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

After 20 entry and bracket cycles the fake broker still held
60 Trades and 40 fills. Book retained no orders, event bindings, fee
timers or pending writes. The live blotter buffer was empty. The roll
tests separately check listener removal after commissions arrive.

A separate synthetic offline audit query over 10,001 orders used
`audit_execution_time` and examined one key and one document for one
matching execution. This index belongs on the offline copy.

## Execution timestamps

For live fills, `Execution.time` is the decoded broker time and `Fill.time`
is the local UTC receipt time. For `reqExecutions` responses, `ib_insync`
copies `Execution.time` into `Fill.time`. Matching times in history therefore
provide no independent check. Book stores both values. The offline Flex
audit selects its window using the decoded `fills.execution_time`.

Compare the decoded execution time with the report time and audit window
before concluding that an execution was lost or its price differed. In a
window extending one hour either side of the report time, a blank-reference
fill dated one hour early falls on the inclusive lower bound and yields
`conflicting_economics`. Two hours early, the same fill falls outside the
window and yields `report_only_unknown`.

### Gateway comparison

On 2026-12-17, a paper Gateway returned the same ES execution under three
timestamp settings. The test matched the execution by `execId` and captured
the timestamp before `ib_insync` 0.9.86 decoded it. The host used
`Europe/Warsaw` and `IB.TimezoneTWS` was unset.

| Gateway setting | Raw history timestamp | Decoded UTC on December 17 |
| --- | --- | --- |
| Instrument timezone | `20261216 20:44:36 US/Central` | `02:44:36` |
| UTC format | `20261217-02:44:36` | `01:44:36` |
| Operator timezone | `20261217 03:44:36 Europe/Warsaw` | `02:44:36` |

The parser drops the UTC meaning of the hyphenated form. With no timezone
attached, the decoder interprets it in the host timezone. Offline replay
of that string produced `01:44:36` on Warsaw, `02:44:36` on UTC and
`07:44:36` on New York hosts, all expressed in UTC. The explicitly zoned
strings decoded to `02:44:36 UTC` on all three. In a separate replay,
interpreting only the hyphenated form as UTC gave the correct result for
all nine combinations. Setting `IB.TimezoneTWS` to UTC also affects other
timezone-free inputs. Avoid a blanket override or a fixed hour adjustment.

### Live callbacks and recovery

Across 1,481 distinct executions logged with Submitted or PreSubmitted
status between June 17 and December 17, 2026, the decoded time lagged
receipt by about two hours during Warsaw summer time and one hour during
standard time. In 827 cases, receipt followed order submission by less
than five seconds, yet the decoded execution preceded submission by more
than 3,500 seconds.

The ES callback above recorded `01:44:36 UTC` and arrived
at `02:44:37.808 UTC` with Instrument timezone already selected.
Requesting its history with that same setting returned the correct time.

The original log lacks the raw live timestamp. To establish the live
cause, capture the timestamp before decoding a live `execDetails` callback
and compare it with the raw history response for the same `execId` under
unchanged settings. A history-only test cannot settle this question.

In both execution modes, rejecting fills by timestamp alone discarded a
valid post-reset fill with a skewed clock. Book now logs the comparison
at INFO and accounts otherwise valid executions once. A genuinely old
execution first seen after reset can also change the holding. Compare
the broker position and execution evidence when investigating a mismatch.

## Recovery coverage

Choose an observed failure or an accounting guarantee before writing a test.
A recording documents the messages and order seen in that session. Preserve
the execution before its fill status and allow BAG details after aggregate
completion. The installed wrapper establishes how supplied messages affect
local objects. A simulated broker exercises Haymaker under chosen conditions.
Keep deliberate gaps in history separate from claims about live delivery.

Extend the closest scenario through the next meaningful action. For example,
after a failed optional take-profit restoration, check the working stop,
request a regular close and inspect the submitted side, size and OCA group.
Fill the close. Compare Book and broker holdings and verify sibling cancellation.
A check of the failure flag alone would miss a reservation that prevents the
close. For a durable guarantee restore a new Book and repeat the next action
without replaying transient callbacks. Remove duplicate scenarios only when
the remaining tests still check each distinct outcome.
See [sync order](order-recovery.md#sync-order) and
[roll checkpoints](futures-rolling.md#signal-roll-checkpoints).

Run the simulator checks and compare events with the installed `ib_insync`
wrapper from the repository root.

```bash
.venv/bin/python -m pytest -q tests/test_signal_execution_harness.py
.venv/bin/python -m pytest -q tests/test_broker_parity.py -k 'wrapper or local_cancellation'
```

Check Trade updates, duplicate filtering and emitted events against the
[accounting rules](../AGENTS.md#book-controller-and-recovery-safety).
Follow the [offline testing policy](../AGENTS.md#validation) for questions
that still need a broker observation.

Use the installed wrapper's Trade cache for reconciliation tests. A session
Trade appears in `IB.openTrades()` exactly while `Trade.isDone()` is false.
Use the separate completed-order and execution requests for missing session
history. A clean comparison can bind a fresh working Trade without an
accounting write. Check that the next execution or fee still persists.

### Broker events and confirmations

`PositionBroker` in `tests/signal_execution_harness.py` tracks working size,
executions and signed positions independently of Book and the client's Trade
cache. Compare `broker.positions()` with Book on each concrete Contract.
A BAG execution moves both expiries once. Build the two details with
`broker.leg_evidence(spread, old_price)` and deliver each with
`await broker.deliver_leg(trade, leg)`. Those messages leave the simulated
positions unchanged.

Submission returns a `PendingSubmit` Trade with an order ID. Set
`broker.delay_submissions = True` before submission to inspect registration
before calling `broker.acknowledge(trade)`. For an ordinary fill use
`await broker.fill(trade)`. To inspect the interval before status, split
the calls on a working order.

```python
item = broker.execute(trade, 1, price=100)
# Synchronous listeners have run. The Trade still shows the previous status.
broker.report_status(trade)
await broker.commission(item)
```

The wrapper looks up a commission by execution ID. A live callback also
requires a Trade registered under the permanent ID. For ordinary live fee
delivery, let the submission acknowledgement run or call
`broker.acknowledge(trade)` before execution. If the wrapper only updates
the cached Fill, use normal reconciliation to recover the fee.

For a working order, `broker.cancelOrder(trade.order)` normally schedules
confirmation on the next loop turn. Set `broker.delay_cancellations = True`
first to exercise fills during `PendingCancel`. Call
`broker.confirm_cancel(trade)` to cancel the remainder. For an automatic
confirmation, use `assert await wait_for_condition(trade.isDone)` from
`tests/helpers.py` and check the terminal status.

Use `broker.reject(trade, code)` for a refused submission. A cancel failure
has a different effect. Delay cancellation and deliver the order error
through the installed wrapper, leaving the simulated outcome unresolved.
Check both the next submission and the durable review state. A DAY preset
notice was followed by PreSubmitted and a fill in recorded trading. Test
that sequence separately from the refusal cases.

For a partial fill in an OCA group of type 2 or 3, specify the remaining
quantity for each working sibling by order ID. Zero cancels a sibling.
The broker enforces the new limits immediately. Deliver each change when
the client should see it.

```python
await broker.fill(stop, 3)
changed = broker.apply_oca(stop, remaining={profit.order.orderId: 3})
for sibling in changed:
    broker.deliver_oca(sibling)
```

For a partial fill of type 1, `broker.apply_oca(trade)` cancels the siblings.
A full fill cancels them automatically. To delay that outcome, set
`broker.hold_oca = True` before the full fill, then call
`broker.apply_oca(trade)` and deliver the changes separately.

### Incomplete history

For a running Book, call `controller.suspend_broker_work()` before
simulating a disconnect. Use `broker.offline_fill(trade)` while disconnected.
The old client sees no callback. Use `broker.reconnect(cached_fills=[])`
to rebuild the cache before `await controller.sync()`. For a process restart, use
`session = broker.restarted(cached_fills=[])` with a fresh runtime and
restore Book from the saved documents. Both paths retain the simulated
positions and orders. The new cache contains working Trades and no fills.

On the client under test, set `completed_orders` and `execution_history`
independently before reconciliation. Each defaults to `None` to return
records derived from broker activity. Use `[]` for an empty response or
supply just the rows the request should return. The installed wrapper builds
completed Trades and registers previously unseen permanent IDs. By default
the simulator supplies `Order.filledQuantity` and `Order.permId`. The wrapper
leaves the status quantities and average price at their defaults. Check
accounted executions and resulting orders for economic outcomes.

A historical execution request can populate the cache without replaying
live fill events. Check
`submitted` for duplicate sends even when `trades()` is empty. See
`test_offline_adjustment_history` for recovery with one execution request
and `test_missing_entry_status_after_disconnect` for missing terminal
evidence on both paths.

### Related tests

- `test_book_recovery_boundaries.py` checks interrupted operations,
  revision conflicts, acknowledgement order, drain failure and reset markers.
- `test_controller.py` and `test_broker_parity.py` cover live and cached
  evidence, manual closes, offsetting gaps and missing stops.
- `test_reset.py` exercises both CLI actions. Check broker requests before
  storage access, simultaneous closes, execution during cancellation, failed
  verification, signal allocations and ordinary restart after accounting.
  Verify archives with invalid records, both blotter backends and a failed
  rename. Use only a temporary data directory and synthetic stores.
- `test_flex_recovery.py`, `test_flex_input.py` and `test_flex_audit.py`
  compare exact and blank references, overlapping executions, callback
  races, fees and historical differences that leave a matching broker net.
- `test_bounded_recovery.py` checks cancellation, reconnect and a fresh
  restore between full Flex resolution and final marker confirmation.
- `test_roll_end_to_end.py` compares the independent broker ledger with
  current and restored Book quantities on both expiries. It covers shared
  orders, zero-net quotes, partial fills, repeated targets between leg
  callbacks, late fees, old and destination bracket races, rejected replacements
  and restart between transfers. Verify reductions across expiries, contract
  holdings after order retirement, supersession during a partial BAG and
  reset with a waiting roll. Check physical mismatches even with a matching
  series total. With user-managed expiries, restart pending orders in both
  execution families and confirm that discovery stays off.
- `test_future_roller.py` checks that late legs preserve BAG movements and
  covers recovery from legs alone. In both modes, run an explicit comparison
  between the last execution and its status in `test_roll_end_to_end.py`.
  Verify the new physical exposure and the reservation of both expiries.
  `test_book_recovery_boundaries.py`
  interrupts registration and execution writes and verifies marker replay.
  A saved submission intent without a verified order requires review.
- The signal and contract end-to-end tests, bracket recovery and
  conversion tests check holdings and brackets across restarts.
  For cancelled remainders verify one actionable alert, no retry of the
  same decision and convergence on a newer decision. Distinguish a
  rejection, a local request and a sibling cancellation.

These checks use synthetic data. Follow the [cutover and rollback
procedure](source/recovery.rst#cutover-and-rollback) before deployment.
