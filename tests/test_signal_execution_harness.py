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
    session = broker.restarted()
    (stop,) = session.openTrades()
    stop.fills.clear()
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
    await broker.commission(first, item)
    assert first.fills == [item] and broker.quantities == {future: 1}
    broker.submitted.remove(first)
    second = broker.placeOrder(future, ibi.MarketOrder("BUY", 1))
    assert second.order.orderId > first.order.orderId
    with pytest.raises(ValueError, match="Conflicting"):
        broker.execute(second, 1, exec_id=key)
    with pytest.raises(ValueError, match="Conflicting"):
        broker.execute(first, 1, price=99, exec_id=key)
    assert broker.quantities == {future: 1} and not second.fills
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
    assert broker.apply_oca(stop) == [other]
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
