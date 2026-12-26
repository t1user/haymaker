"""Independent contract_execution Portfolio-to-broker concrete-target scenarios."""

from collections.abc import Iterable
from datetime import datetime, timezone

import ib_insync as ibi
import pytest
from signal_execution_harness import PositionBroker, settle_events

from haymaker.components import (
    ExecutionRouter,
    ExecutionRule,
    Portfolio,
    PositionTarget,
    SerialTargetExecutionModel,
    Signal,
    SignalType,
    symbol_is,
)
from haymaker.controller import Controller


class AllocatingPortfolio(Portfolio):
    """Example signal allocations that can change several concrete targets."""

    def __init__(self):
        super().__init__()
        self.allocations: dict[str, tuple[ibi.Contract, float]] = {}

    def process(self, signal: Signal) -> Iterable[PositionTarget]:
        """Replace a signal allocation and emit totals for old and new Contracts."""
        if not isinstance(signal.value, float):
            raise TypeError("This Portfolio requires scalar Signals")
        previous = self.allocations.get(signal.signal_key)
        self.allocations[signal.signal_key] = (signal.contract, float(signal.value))
        affected = {signal.contract}
        if previous is not None:
            affected.add(previous[0])
        for contract in sorted(affected, key=lambda c: c.conId):
            yield PositionTarget(
                contract=contract,
                target_quantity=sum(
                    quantity
                    for member, quantity in self.allocations.values()
                    if member.conId == contract.conId
                ),
            )


def signal(source: str, con_id: int, value: float) -> Signal:
    """Build one source observation for a concrete expiry."""
    return Signal(
        signal_key=source,
        contract=ibi.Future(
            "ES", conId=con_id, exchange="CME", localSymbol=f"ES-{con_id}"
        ),
        value=value,
        signal_type=SignalType.STATE,
        created_at=datetime.now(timezone.utc),
    )


@pytest.fixture
def auto_roll_futures():
    return False


@pytest.fixture
def contract_execution(atom_runtime_factory):
    """Use real contract_execution components and the independent IB event harness."""
    broker = PositionBroker()
    runtime = atom_runtime_factory(ib=broker)
    controller = Controller(trader=runtime.trader)
    runtime.bind_controller(controller)
    portfolio = AllocatingPortfolio()
    model = SerialTargetExecutionModel(name="serial")
    router = ExecutionRouter([ExecutionRule(predicate=symbol_is("ES"), model=model)])
    portfolio.connect(router)
    return runtime, broker, portfolio, model, router


async def test_contract_execution_expiries_are_independent_during_target_supersession(
    contract_execution,
):
    """A newer A target never adjusts an already held or working B expiry."""
    runtime, broker, portfolio, model, router = contract_execution
    portfolio.onData(signal("alpha", 101, 3))
    portfolio.onData(signal("beta", 102, 2))
    first, second = broker.submitted
    await broker.fill(first, 1)
    portfolio.onData(signal("alpha", 101, 1))
    assert len(broker.submitted) == 2
    await broker.fill(first, 2)
    reduction = broker.submitted[-1]
    assert reduction.contract == first.contract
    assert reduction.order.action == "SELL"
    assert reduction.order.totalQuantity == 2
    await broker.fill(reduction)
    await broker.fill(second)
    assert runtime.book.positions.filled_quantity(first.contract) == 1
    assert runtime.book.positions.filled_quantity(second.contract) == 2
    assert broker.quantities == dict(runtime.book.positions.by_contract())
    assert runtime.book.positions._for_signal("alpha") is None
    # A replayed execution is not another position change.
    broker.execDetailsEvent.emit(first, first.fills[0])
    await settle_events()
    assert runtime.book.positions.filled_quantity(first.contract) == 1


async def test_one_signal_can_reallocate_between_concrete_contracts(contract_execution):
    """Portfolio explicitly requests both the old zero and new absolute target."""
    runtime, broker, portfolio, model, router = contract_execution
    portfolio.onData(signal("alpha", 101, 2))
    old = broker.submitted[-1]
    await broker.fill(old)
    portfolio.onData(signal("alpha", 102, 3))
    close, opening = broker.submitted[-2:]
    assert close.contract == old.contract
    assert close.order.action == "SELL"
    assert opening.contract.conId == 102
    await broker.fill(close)
    await broker.fill(opening)
    assert runtime.book.targets.for_contract(old.contract).target_quantity == 0
    assert runtime.book.positions.filled_quantity(old.contract) == 0
    assert runtime.book.positions.filled_quantity(opening.contract) == 3


async def test_completion_feedback_observes_accounted_fills_and_repeats_on_restart(
    contract_execution,
):
    """A Portfolio can wait for convergence without depending on Trade callbacks."""
    runtime, broker, portfolio, model, router = contract_execution
    completed = []

    def onFeedback(target):
        """Observe Book quantities at the moment completion is delivered."""
        completed.append(
            (target, runtime.book.positions.filled_quantity(target.contract))
        )

    portfolio.feedbackEvent += onFeedback
    portfolio.onData(signal("alpha", 101, 2))
    await broker.fill(broker.submitted[0], 1)
    assert completed == []
    await broker.fill(broker.submitted[0], 1)
    assert len(completed) == 1
    assert completed[0][1] == 2
    assert completed[0][0].target_quantity == 2
    model.recover()
    assert len(completed) == 1
    runtime.workload_generation += 1
    router.onStart({})
    assert len(completed) == 2
    assert len(broker.submitted) == 1


async def test_portfolio_can_wait_for_flat_before_opening_another_contract(
    contract_execution,
):
    """The user's feedback policy, not the execution model, sequences expiries."""
    runtime, broker, portfolio, model, router = contract_execution
    portfolio.onData(signal("alpha", 101, 2))
    await broker.fill(broker.submitted[0])

    def onFeedback(target):
        """Open B only once the requested zero in A has actually converged."""
        if target.contract.conId == 101 and target.target_quantity == 0:
            portfolio.onData(signal("alpha", 102, 3))

    portfolio.feedbackEvent += onFeedback
    portfolio.onData(signal("alpha", 101, 0))
    close = broker.submitted[-1]
    await broker.fill(close, 1)
    assert len(broker.submitted) == 2
    await broker.fill(close, 1)
    assert broker.submitted[-1].contract.conId == 102
    assert runtime.book.positions.filled_quantity(close.contract) == 0


async def test_manual_close_reserves_only_one_expiry(contract_execution, monkeypatch):
    runtime, broker, portfolio, model, _ = contract_execution
    portfolio.onData(signal("alpha", 101, 5))
    portfolio.onData(signal("beta", 102, 2))
    first, second = broker.submitted
    await broker.fill(first)
    await broker.fill(second)
    runtime.controller.verify_broker_account(tuple(broker.positions()))
    manual = ibi.Trade(
        contract=first.contract,
        order=ibi.MarketOrder("SELL", 5, orderId=-1, permId=9999),
        orderStatus=ibi.OrderStatus(status=ibi.OrderStatus.Submitted, remaining=5),
    )
    broker.register_order(manual)
    await broker.fill(manual, 3)
    assert runtime.book.positions.filled_quantity(first.contract) == 2
    assert runtime.book.targets.for_contract(first.contract).target_quantity == 5
    assert not model.accept(PositionTarget(contract=first.contract, target_quantity=4))
    model.recover()
    assert len(broker.submitted) == 3
    await broker.fill(manual, 2)
    assert runtime.book.targets.for_contract(first.contract).target_quantity == 0
    assert runtime.book.targets.for_contract(second.contract).target_quantity == 2
    assert runtime.book.positions.by_contract() == {second.contract: 2}
    assert not model.accept(PositionTarget(contract=first.contract, target_quantity=1))
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    assert await runtime.controller.sync()
    assert not runtime.book.safety.pending()
    assert model.accept(PositionTarget(contract=first.contract, target_quantity=1))


@pytest.mark.parametrize("cancel", ["external", "local", None])
async def test_live_adjustment_split_fills(contract_execution, cancel, caplog):
    runtime, broker, portfolio, model, _ = contract_execution
    reached = []
    model.targetReachedEvent += reached.append
    portfolio.onData(signal("alpha", 101, 2))
    (first,) = broker.submitted
    await settle_events()
    if cancel:
        broker.delay_cancellations = True
        if cancel == "local":
            runtime.controller.cancel(first)
        else:
            broker.cancelOrder(first.order)
        assert first.orderStatus.status == "PendingCancel"
        assert runtime.book.targets.for_contract(first.contract).target_quantity == 2
    await broker.fill_with_delayed_status(first, 1)
    assert runtime.book.positions.filled_quantity(first.contract) == 1
    assert runtime.book.orders.outstanding_adjustments(contract=first.contract)
    assert broker.submitted == [first] and not reached
    if cancel:
        portfolio.onData(signal("alpha", 101, 3))
        assert broker.submitted == [first]
        assert "Unexpected cancellation" not in caplog.text
        broker.confirm_cancel(first)
        await settle_events()
        alerts = [r for r in caplog.records if "Unexpected cancellation" in r.message]
        if cancel == "external":
            (alert,) = alerts
            assert "target=2" in alert.message and "filled=1" in alert.message
        else:
            assert not alerts
        assert runtime.book.orders.rejection_count(model.name) == 0
        assert not reached and len(broker.submitted) == 2
        assert broker.submitted[1].order.totalQuantity == 2
        await broker.fill(broker.submitted[1])
        assert [t.target_quantity for t in reached] == [3]
        assert runtime.book.positions.filled_quantity(first.contract) == 3
    else:
        await broker.fill_with_delayed_status(first, 1)
        assert broker.submitted == [first]
        assert [t.target_quantity for t in reached] == [2]


@pytest.mark.parametrize(
    "available, suspended",
    [(True, False), (False, False), (True, True)],
    ids=["True", "False", "suspended"],
)
async def test_offline_adjustment_history(
    contract_execution, monkeypatch, available, suspended
):
    runtime, broker, portfolio, model, _ = contract_execution
    portfolio.onData(signal("alpha", 101, 2))
    (first,) = broker.submitted
    await settle_events()
    portfolio.onData(signal("alpha", 101, 3))
    if suspended:
        runtime.controller.suspend_broker_work()
        portfolio.onData(signal("alpha", 101, 4))
        assert runtime.book.targets.for_contract(first.contract).target_quantity == 3
    item = broker.offline_fill(first)
    assert first.orderStatus.status == "Submitted" and not first.fills
    assert broker.quantities == {first.contract: 2}
    assert runtime.book.positions.filled_quantity(first.contract) == 0
    broker.reconnect(cached_fills=[])
    assert not broker.trades() and not broker.fills()
    broker.execution_history = [item] if available else []
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    runtime.controller.sync_resync_delay = 0
    outcome = await runtime.controller.sync()
    await settle_events()
    assert broker.history_requests == 1
    if not available:
        assert not outcome and runtime.controller._trading_disabled
        assert runtime.book.orders.by_id(first.order.orderId).execution_gap()
        assert len(broker.submitted) == 1
        return
    assert outcome
    if suspended:
        model.recover()
    assert runtime.book.positions.filled_quantity(first.contract) == 2
    assert len(broker.submitted) == 2 and broker.submitted[1].order.totalQuantity == 1
    assert await runtime.controller.sync()
    assert broker.history_requests == 1 and len(broker.submitted) == 2
    assert runtime.book.positions.filled_quantity(first.contract) == 2


async def test_pending_order_registered_before_acknowledgement(contract_execution):
    runtime, broker, portfolio, model, _ = contract_execution
    broker.delay_submissions = True
    portfolio.onData(signal("alpha", 101, 2))
    (entry,) = broker.submitted
    info = runtime.book.orders.by_id(entry.order.orderId)
    assert info.trade is entry and not info.permId
    assert entry.orderStatus.status == "PendingSubmit"
    portfolio.onData(signal("alpha", 101, 3))
    await settle_events()
    assert broker.submitted == [entry]
    broker.acknowledge(entry)
    assert info.permId and runtime.book.orders.by_perm_id(info.permId) is info
    assert broker.submitted == [entry]
    await broker.fill(entry)
    assert broker.submitted[1].order.totalQuantity == 1


async def test_execution_before_acknowledgement(contract_execution, monkeypatch):
    runtime, broker, portfolio, model, _ = contract_execution
    broker.delay_submissions = True
    portfolio.onData(signal("alpha", 101, 2))
    (trade,) = broker.submitted
    record = runtime.book.orders.by_id(trade.order.orderId)
    assert record.trade is trade and not record.permId
    item = broker.execute(trade)
    assert trade.orderStatus.status == "PendingSubmit"
    assert runtime.book.positions.filled_quantity(trade.contract) == 2
    assert broker.quantities == {trade.contract: 2}
    assert [f.execution.execId for f in record.fills] == [item.execution.execId]
    broker.report_status(trade)
    assert trade.orderStatus.status == "Filled"
    assert runtime.book.orders.by_id(trade.order.orderId) is record
    assert runtime.book.orders.by_perm_id(item.execution.permId) is record
    await broker.commission(item)
    # Without openOrder the wrapper can cache the fee but cannot emit it.
    assert item.commissionReport.commission == 1.25
    assert runtime.book.orders.by_id(trade.order.orderId) is record
    monkeypatch.setattr(broker, "isConnected", lambda: True)
    assert await runtime.controller.sync()
    assert runtime.book.orders.by_id(trade.order.orderId) is None
    assert runtime.book.positions.filled_quantity(trade.contract) == 2
    assert broker.submitted == [trade]


@pytest.mark.parametrize("supersede", [True, False])
async def test_rejected_adjustment_only_withdraws_its_own_target(
    contract_execution, supersede
):
    runtime, broker, portfolio, model, _ = contract_execution
    broker.delay_submissions = True
    portfolio.onData(signal("alpha", 101, 2))
    (first,) = broker.submitted
    if supersede:
        portfolio.onData(signal("alpha", 101, 3))
    broker.reject(first)
    await settle_events()
    model.recover()
    if supersede:
        assert len(broker.submitted) == 2
        assert broker.submitted[-1].order.totalQuantity == 3
    else:
        assert broker.submitted == [first]
        assert runtime.book.targets.for_contract(first.contract) is None
