"""Check the simulated broker independently of Controller and Book."""

import ib_insync as ibi
import pytest

from signal_execution_harness import PositionBroker


@pytest.fixture
def broker():
    return PositionBroker()


@pytest.fixture
def future():
    return ibi.Future("ES", conId=101, exchange="CME")


@pytest.mark.parametrize("direction", [1, -1])
async def test_partial_stop_retains_capacity(broker, future, direction):
    entry, exit_ = ("BUY", "SELL") if direction > 0 else ("SELL", "BUY")
    await broker.fill(broker.placeOrder(future, ibi.MarketOrder(entry, 3)))
    stop = broker.placeOrder(future, ibi.StopOrder(exit_, 3, 100))
    await broker.fill(stop, 1, price=103)
    session = broker.restarted(cached_fills=[])
    (stop,) = session.openTrades()
    assert not stop.fills
    stop.log.clear()
    stop.orderStatus = ibi.OrderStatus(status="Submitted", filled=0, remaining=3)
    events = []
    session.execDetailsEvent += lambda t, f: events.append(f)
    session.orderStatusEvent += lambda t: events.append(t)
    with pytest.raises(ValueError, match="remainder"):
        await session.fill(stop, 3)
    assert session.quantities == {future: 2 * direction}
    assert not events and not stop.fills and stop.orderStatus.remaining == 3
    last = await session.fill(stop, price=100)
    assert last.execution.shares == 2
    assert (last.execution.cumQty, last.execution.avgPrice) == (3, 101)
    assert (stop.orderStatus.filled, stop.orderStatus.remaining) == (3, 0)
    assert stop.orderStatus.avgFillPrice == 101
    assert session.positions() == []
    with pytest.raises(ValueError, match="remainder"):
        await session.fill(stop, 1)
    assert events == [last, stop]


async def test_execution_identity_and_order_numbers(broker, future):
    first = broker.placeOrder(future, ibi.MarketOrder("BUY", 2))
    item = await broker.fill(first, 1)
    key = item.execution.execId
    broker.execute(first, 1, exec_id=key)
    await broker.commission(item)
    assert first.fills == [item] and broker.quantities == {future: 1}
    broker.set_cached_trades([])
    assert not broker.trades() and broker.submitted == [first]
    second = broker.placeOrder(future, ibi.MarketOrder("BUY", 1))
    assert second.order.orderId > first.order.orderId
    with pytest.raises(ValueError, match="Conflicting"):
        broker.execute(second, 1, exec_id=key)
    with pytest.raises(ValueError, match="Conflicting"):
        broker.execute(first, 1, price=99, exec_id=key)
    assert broker.quantities == {future: 1} and not second.fills
    broker.cache_trade(first)
    await broker.fill(first)
    assert broker.quantities == {future: 2}


@pytest.mark.parametrize("action, sign", [("BUY", 1), ("SELL", -1)])
@pytest.mark.parametrize("reverse", [True, False])
async def test_spread_moves_both_endpoints_once(broker, future, action, sign, reverse):
    new = ibi.Future("ES", conId=102, exchange="CME")
    broker.register_contracts(future, new)
    broker.quantities = {future: 4, new: -1}
    spread = ibi.Bag(
        comboLegs=[
            ibi.ComboLeg(conId=future.conId, action="SELL", ratio=2),
            ibi.ComboLeg(conId=new.conId, action="BUY", ratio=1),
        ]
    )
    trade = broker.placeOrder(spread, ibi.MarketOrder(action, 3))
    item = await broker.fill(trade, price=1.5)
    expected = {future: 4 - 6 * sign, new: -1 + 3 * sign}
    assert broker.quantities == expected
    legs = broker.leg_evidence(item, 100)
    assert [leg.execution.shares for leg in legs] == [6, 3]
    for leg in reversed(legs) if reverse else legs:
        await broker.deliver_leg(trade, leg)
        assert broker.quantities == expected


@pytest.mark.parametrize("quantity", [0, 1, 3])
async def test_cancel_races_execution(broker, future, quantity):
    from helpers import wait_for_condition

    trade = broker.placeOrder(future, ibi.MarketOrder("BUY", 3))
    broker.acknowledge(trade)
    confirmed = []
    trade.cancelledEvent += confirmed.append
    broker.cancelOrder(trade.order)
    assert trade.orderStatus.status == "PendingCancel"
    assert broker.cancellations == [trade] and not confirmed
    if quantity:
        broker.execute(trade, quantity)
    if quantity == 3:
        # Let the queued confirmation race the still undelivered fill status.
        broker.confirm_cancel(trade)
        assert not trade.isDone()
        broker.report_status(trade)
    assert await wait_for_condition(trade.isDone)
    assert trade.orderStatus.status == ("Filled" if quantity == 3 else "Cancelled")
    assert trade.orderStatus.filled == quantity
    assert trade.orderStatus.remaining == 3 - quantity
    assert confirmed == ([] if quantity == 3 else [trade])
    with pytest.raises(ValueError, match="remainder"):
        await broker.fill(trade, 1)
    assert broker.quantities.get(future, 0) == quantity


@pytest.mark.parametrize("kind", [1, 2, 3])
async def test_partial_oca_outcome_precedes_delivery(broker, future, kind):
    terms = dict(ocaGroup="pair", ocaType=kind)
    stop = broker.placeOrder(future, ibi.StopOrder("SELL", 3, 95, **terms))
    other = broker.placeOrder(future, ibi.LimitOrder("SELL", 3, 105, **terms))
    requests = []
    broker.cancelOrderEvent += requests.append
    other.cancelEvent += requests.append
    await broker.fill(stop, 1)
    remaining = None if kind == 1 else {other.order.orderId: 2}
    assert broker.apply_oca(stop, remaining=remaining) == [other]
    assert other.order.totalQuantity == other.orderStatus.remaining == 3
    assert not other.isDone()
    with pytest.raises(ValueError, match="remainder"):
        await broker.fill(other, 3)
    broker.deliver_oca(other)
    assert not requests and not broker.cancellations
    assert broker.quantities == {future: -1}
    assert stop.order.totalQuantity == 3 and stop.orderStatus.remaining == 2
    if kind == 1:
        assert other.orderStatus.status == "Cancelled"
    else:
        assert other.order.totalQuantity == other.orderStatus.remaining == 2
        await broker.fill(other)
        assert broker.quantities == {future: -3}
        assert stop.isDone() and not broker.cancellations


@pytest.mark.parametrize("kind", [2, 3])
async def test_partial_fills_on_both_oca_siblings(broker, future, kind):
    await broker.fill(broker.placeOrder(future, ibi.MarketOrder("BUY", 6)))
    terms = dict(ocaGroup="pair", ocaType=kind)
    stop = broker.placeOrder(future, ibi.StopOrder("SELL", 6, 95, **terms))
    profit = broker.placeOrder(future, ibi.LimitOrder("SELL", 6, 105, **terms))

    await broker.fill(stop, 3)
    assert broker.apply_oca(stop, remaining={profit.order.orderId: 3}) == [profit]
    broker.deliver_oca(profit)
    assert broker.quantities[future] == 3
    assert stop.orderStatus.remaining == profit.orderStatus.remaining == 3

    await broker.fill(profit, 1)
    assert broker.quantities[future] == 2
    with pytest.raises(ValueError, match="each OCA sibling"):
        broker.apply_oca(profit)
    with pytest.raises(ValueError, match="working remainder"):
        broker.apply_oca(profit, remaining={stop.order.orderId: 4})
    assert broker.apply_oca(profit, remaining={stop.order.orderId: 2}) == [stop]
    assert stop.orderStatus.remaining == 3
    with pytest.raises(ValueError, match="remainder"):
        await broker.fill(stop, 3)
    broker.deliver_oca(stop)
    assert stop.order.totalQuantity == 5
    assert stop.orderStatus.remaining == profit.orderStatus.remaining == 2

    last = await broker.fill(stop)
    assert last.execution.shares == 2
    assert profit.orderStatus.status == "Cancelled"
    assert not broker.positions() and not broker.openTrades()


async def test_offline_execution_is_independent_of_session_evidence(broker, future):
    order = broker.placeOrder(future, ibi.MarketOrder("BUY", 3))
    broker.acknowledge(order)
    seen = []
    order.fillEvent += lambda t, f: seen.append(f)
    broker.execDetailsEvent += lambda t, f: seen.append(f)
    missed = broker.offline_fill(order, 1)
    broker.offline_commission(missed)
    assert broker.quantities == {future: 1}
    assert order.orderStatus.remaining == 3 and not order.fills and not broker.fills()
    assert not missed.commissionReport.execId and not seen

    session = broker.restarted(cached_fills=[])
    (working,) = session.openTrades()
    assert working is not order and working.order is not order.order
    assert working.orderStatus.remaining == 2 and not working.log
    assert not working.fills and not session.fills()
    assert not await session.reqCompletedOrdersAsync(False)
    session.execDetailsEvent += lambda t, f: seen.append(f)
    fees = []
    session.commissionReportEvent += lambda t, f, r: fees.append(r.execId)
    (received,) = await session.reqExecutionsAsync()
    assert received.execution == missed.execution
    assert session.fills() == working.fills == [received]
    assert fees == [missed.execution.execId] and not seen
    assert received.commissionReport.commission == 1.25

    last = await session.fill(working)
    assert seen == [last] and last.execution.execId != missed.execution.execId
    assert not order.fills and order.orderStatus.remaining == 3
    assert session.quantities == {future: 3}
    session.reconnect(cached_fills=[])
    assert not session.trades() and not session.fills()
    (completed,) = await session.reqCompletedOrdersAsync(False)
    assert completed.isDone() and not completed.fills
    assert completed.order.orderId == 0 and completed.order.filledQuantity == 3
    assert completed.orderStatus.status == "Filled"
    assert session.trades() == [completed]
    assert session.wrapper.permId2Trade[last.execution.permId] is completed
    session.completed_orders = []
    assert not await session.reqCompletedOrdersAsync(False)
    session.execution_history = [last]
    assert [f.execution for f in await session.reqExecutionsAsync()] == [last.execution]
    assert len(session.fills()) == len(session.submitted) == 1
    assert session.quantities == {future: 3}


async def test_late_fee_uses_current_session_fill_and_trade(broker, future):
    order = broker.placeOrder(future, ibi.MarketOrder("BUY", 3))
    broker.acknowledge(order)
    original = await broker.fill(order, 1)
    broker.offline_cancel(order)
    session = broker.restarted(cached_fills=[original])
    (cached,) = session.fills()
    seen = []
    session.commissionReportEvent += lambda t, f, r: seen.append((t, f))
    await session.commission(original)
    assert not seen and not original.commissionReport.execId
    assert cached.commissionReport.execId == original.execution.execId
    assert cached.commissionReport.commission == 1.25

    (completed,) = await session.reqCompletedOrdersAsync(False)
    assert completed.order.filledQuantity == 1
    status = completed.orderStatus
    assert status.status == "Cancelled"
    assert (status.filled, status.remaining, status.avgFillPrice) == (0, 0, 0)
    await session.commission(original)
    assert len(seen) == 1
    trade, fill = seen[0]
    assert trade is completed and fill is cached
    assert not original.commissionReport.execId
