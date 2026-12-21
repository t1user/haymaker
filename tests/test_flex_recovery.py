"""Known-order recovery after the single broker execution refresh."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import AsyncMock, Mock

import ib_insync as ibi
import pytest

from runtime_helpers import signal_execution_state
from test_book import fill, order_info, trade
from test_controller import controller_runtime, set_broker_state

from haymaker.book import Book, OrderInfo
from haymaker.controller.controller import SyncOutcome
from haymaker.flex import FlexServiceError
from haymaker.flex_csv import FlexExecution


def rows():
    now = datetime.now(UTC).replace(microsecond=0)
    return tuple(
        FlexExecution(
            account="test",
            exec_id=key,
            order_reference="exact",
            report_order_id="0001",
            brokerage_order_id="group",
            con_id=1,
            side="BUY",
            quantity=Decimal(q),
            price=Decimal(p),
            currency="USD",
            commission=Decimal(fee),
            commission_currency="USD",
            order_type="STP",
            code="",
            trade_date=now.date(),
            report_timezone="UTC",
            raw_time=now.strftime("%Y%m%d%H%M%S"),
            time_utc=now,
            raw_order_time=now.strftime("%Y%m%d%H%M%S"),
            order_time_utc=now,
            source="web",
            line=i,
        )
        for i, (key, q, p, fee) in enumerate(
            [("first", 3, 45765, "-6.03"), ("second", 2, 45810, "-4.02")]
        )
    )


@pytest.fixture
def missing(controller_runtime, monkeypatch):
    runtime, controller, trader = controller_runtime
    controller.sync_resync_delay = 0
    controller.sync_max_attempts = 1
    controller.flex_client = Mock(fetch=AsyncMock(return_value=rows()))
    stops = []
    for key, signal in [(81114, "slow"), (81482, "fast")]:
        stop = trade(order_id=key, quantity=5)
        stop.contract.symbol = "MBT"
        stop.contract.localSymbol = "MBTZ6"
        stop.order.orderRef = "exact" if signal == "fast" else "other"
        runtime.book._update_signal_state(
            signal_execution_state(
                signal_key=signal,
                execution_model_name="brackets",
                contract=stop.contract,
                filled_quantity=-5,
                target_quantity=-5,
                position_id=signal,
            )
        )
        info = order_info(stop, role="STOP_LOSS", signal_key=signal, position_id=signal)
        info.submitted_at -= timedelta(days=1)
        runtime.book.save_order(info)
        stops.append(stop)
    positions = [ibi.Position("test", stop.contract, -5, 100)]
    set_broker_state(
        controller, monkeypatch, trades=(stops[0],), positions=tuple(positions)
    )
    monkeypatch.setattr(
        runtime.ib, "reqPositionsAsync", AsyncMock(return_value=positions)
    )
    return controller, info


@pytest.mark.parametrize("overlap", ["none", "before", "during"])
async def test_exact_stop(missing, overlap, order_saver, state_saver):
    controller, info = missing
    book = controller.book

    def callback():
        item = fill(info.trade, exec_id="first", quantity=3)
        item.execution.price = 45765
        item.commissionReport.commission = 6.03
        item.commissionReport.currency = "USD"
        controller.onExecDetailsEvent(info.trade, item)

    if overlap == "before":
        callback()

    async def fetch(account):
        controller.ib.reqExecutionsAsync.assert_awaited_once()
        if overlap == "during":
            callback()
        a, b = rows()
        return (
            a,
            a,
            b,
            replace(
                a, order_reference="other", exec_id="unrelated", report_order_id="2"
            ),
        )

    controller.flex_client.fetch.side_effect = fetch
    assert await controller.sync() is SyncOutcome.OK
    controller.flex_client.fetch.assert_awaited_once_with("test")
    assert controller.ib.reqPositionsAsync.await_count == 3
    assert book.orders.by_id(81482) is None
    archived = OrderInfo.decode(order_saver.read({"orderId": 81482})[0])
    assert archived.terminated and not archived.trade.isDone() and not archived.active
    assert archived.execution_resolution["observation"]["surviving_exit_ids"] == [81114]
    assert archived.execution_totals() == (5, 45783)
    assert [r.flex.expense for r in archived.fills] == [
        Decimal("6.03"),
        Decimal("4.02"),
    ]
    assert archived.fills[1].commission_report is None
    assert archived.commission_status().wait is None
    assert not archived.commission_status().reports and archived.report_ready_at is None
    assert (
        archived.fills[1].source == "flex" and not archived.fills[1].execution.orderId
    )
    if overlap != "none":
        assert archived.fills[0].execution.orderId == 81482
        assert archived.fills[0].source == "api"
    assert await controller.sync() is SyncOutcome.OK
    controller.flex_client.fetch.assert_awaited_once()
    restored = Book(
        order_saver=order_saver, state_saver=state_saver, restore=True, save_async=False
    )
    for current in (book, restored):
        assert current.positions.for_signal("fast").filled_quantity == 0
        assert current.targets.for_signal("fast").target_quantity == 0
        assert current.positions.blocked_direction("fast") == -1
        assert current.positions.for_signal("slow").filled_quantity == -5
        assert current.orders.by_id(81114).active
        assert not current.orders.by_id(81482)


@pytest.mark.parametrize(
    "issue",
    [
        "blank",
        "different",
        "ambiguous",
        "account",
        "side",
        "excess",
        "correction",
        "service",
        "short",
        "changed",
        "disconnect",
        "contract",
        "group",
    ],
)
async def test_review(missing, issue):
    controller, info = missing
    if issue in {"blank", "ambiguous"}:
        info.orderRef = info.trade.order.orderRef = "" if issue == "blank" else "other"

    async def fetch(account):
        a, b = rows()
        if issue == "service":
            raise FlexServiceError()
        if issue == "changed":
            controller.book.correct_signal_position("fast", -4, datetime.now(UTC))
        if issue == "disconnect":
            controller.suspend_broker_work()
        if issue == "short":
            return (a,)
        if issue == "different":
            return (replace(a, order_reference="near"),)
        changes = {
            "account": dict(account="unknown"),
            "side": dict(side="SELL"),
            "excess": dict(quantity=Decimal(3)),
            "correction": dict(issues=frozenset({"correction"})),
            "contract": dict(con_id=2),
            "group": dict(report_order_id="other"),
        }
        return a, replace(b, **changes.get(issue, {}))

    controller.flex_client.fetch.side_effect = fetch
    assert await controller.sync() is SyncOutcome.FAILED
    assert controller.flex_client.fetch.await_count == int(
        issue not in {"blank", "ambiguous"}
    )
    assert info.discrepancy and not info.terminated
    assert len(info.fills) == int(issue == "short")
    assert controller.book.orders.by_id(81114).active


async def test_fee_only(missing):
    controller, info = missing
    a, b = rows()
    controller.flex_client.fetch.return_value = (a, replace(b, commission=None))
    assert await controller.sync() is SyncOutcome.OK
    assert info.terminal and not info.terminated
    assert controller.outstanding_commissions()[0] == 1
    assert await controller.sync() is SyncOutcome.OK
    controller.flex_client.fetch.assert_awaited_once()
    late = fill(info.trade, exec_id="second", quantity=2)
    late.execution.price = 45810
    late.commissionReport.currency = "USD"
    late.commissionReport.commission = 4.02
    controller.onCommissionReport(info.trade, late, late.commissionReport)
    assert info.terminated and controller.outstanding_commissions()[0] == 0


async def test_nq_zero_id_overlap(controller_runtime, monkeypatch):
    runtime, controller, _ = controller_runtime
    current = trade(order_id=81586, perm_id=1429084320, quantity=3)
    current.contract.symbol = "NQ"
    current.order.orderRef = "exact"
    info = order_info(current, signal_key=None, role="TARGET_ADJUSTMENT")
    info.submitted_at -= timedelta(days=1)
    runtime.book.save_order(info)
    item = fill(current, exec_id="first", quantity=3)
    item.execution.orderId = 0
    item.execution.price = 45765
    item.commissionReport.currency = "USD"
    item.commissionReport.commission = 6.03
    controller.onExecDetailsEvent(current, item)
    positions = [ibi.Position("test", current.contract, 3, 45765)]
    set_broker_state(controller, monkeypatch, positions=tuple(positions))
    monkeypatch.setattr(
        runtime.ib, "reqPositionsAsync", AsyncMock(return_value=positions)
    )
    controller.sync_resync_delay = 0
    controller.flex_client = Mock(fetch=AsyncMock(return_value=rows()[:1]))
    assert await controller.sync() is SyncOutcome.OK
    assert info.terminated and info.orderId == 81586
    assert len(info.fills) == 1
    assert info.fills[0].execution.orderId == 0
    assert info.fills[0].execution.permId == 1429084320
    assert runtime.book.positions.filled_quantity(current.contract) == 3
