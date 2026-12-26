from collections.abc import Iterable
from datetime import datetime, timezone

import pytest

import ib_insync as ibi

from haymaker.base import Atom, Pipe
from haymaker.components import (
    BracketExecutionModel,
    ExecutionRouter,
    ExecutionRule,
    FixedSizeAllocator,
    FixedStop,
    BinarySignalProcessor,
    Portfolio,
    PortfolioWrapper,
    PositionTarget,
    SerialTargetExecutionModel,
    Signal,
    SignalCalculation,
    SignalModel,
    SignalType,
)
from haymaker.controller import Controller
from haymaker.contract_registry import ContractRegistry
from haymaker.details_processor import Details


class FakeTrader:
    def __init__(self):
        self.trades = []

    def trade(self, contract, order):
        order.orderId = len(self.trades) + 1
        order.permId = 100 + order.orderId
        trade = ibi.Trade(
            contract=contract,
            order=order,
            orderStatus=ibi.OrderStatus(
                orderId=order.orderId,
                status=ibi.OrderStatus.Submitted,
                remaining=order.totalQuantity,
            ),
        )
        self.trades.append(trade)
        return trade

    def cancel(self, trade):
        return trade

    def position_for_contract(self, contract):
        return 0

    def positions(self):
        return {}


class Source(Atom):
    def run(self, data):
        self.startEvent.emit({})
        self.dataEvent.emit(data)


class IntegrationSignalModel(SignalModel):
    def calculate_signal(self, data):
        return SignalCalculation(
            value=data,
            metadata={"atr": 5},
        )


ES = ibi.Future("ES", exchange="CME")


@pytest.fixture
def execution_runtime(atom_runtime_factory, monkeypatch):
    registry = ContractRegistry(today=datetime(2026, 9, 11))
    registry.register_contract_spec(ES)
    registry.reset_data(
        [
            [
                ibi.ContractDetails(
                    contract=ibi.Future(
                        "ES", expiry, "CME", conId=index, localSymbol=symbol
                    ),
                    timeZoneId="UTC",
                )
                for index, (expiry, symbol) in enumerate(
                    [("20260918", "ESU6"), ("20261218", "ESZ6")], 1
                )
            ]
        ]
    )
    monkeypatch.setattr(Details, "is_open", lambda self: True)
    return atom_runtime_factory(contract_registry=registry)


def test_signal_execution_pipeline_submits_attributed_open(execution_runtime):
    trader = FakeTrader()
    controller = Controller(trader=trader)
    execution_runtime.bind_controller(controller)
    source = Source()
    signal_model = IntegrationSignalModel("alpha", ES, SignalType.STATE)
    processor = BinarySignalProcessor(respect_blocked_direction=True)
    wrapper = PortfolioWrapper(FixedSizeAllocator(2))
    execution = BracketExecutionModel(
        "alpha",
        name="alpha_brackets",
        stop=FixedStop(2),
    )
    Pipe(source, signal_model, processor, wrapper, execution)

    source.run(1)

    assert len(trader.trades) == 1
    trade = trader.trades[0]
    assert signal_model.contract.localSymbol == "ESU6"
    assert trade.contract.localSymbol == "ESZ6"
    assert trade.order.action == "BUY"
    assert trade.order.totalQuantity == 2
    info = execution_runtime.book.orders.by_id(trade.order.orderId)
    assert info.signal_key == "alpha"
    assert info.execution_model_name == "alpha_brackets"
    assert (
        info.position_id
        == execution_runtime.book.positions._for_signal("alpha").position_id
    )


class AggregatePortfolio(Portfolio):
    def __init__(self):
        super().__init__(signal_keys={"alpha", "beta"})
        self.values: dict[str, float] = {}

    def process(self, signal: Signal) -> Iterable[PositionTarget]:
        if not isinstance(signal.value, float):
            raise TypeError("AggregatePortfolio requires scalar Signals")
        self.values[signal.signal_key] = signal.value
        total = sum(self.values.values())
        return (
            PositionTarget(
                contract=signal.contract,
                target_quantity=total,
                metadata={"sources": dict(self.values)},
            ),
        )


def test_contract_execution_pipeline_routes_aggregate_target(execution_runtime):
    trader = FakeTrader()
    controller = Controller(trader=trader)
    execution_runtime.bind_controller(controller)
    portfolio = AggregatePortfolio()
    model = SerialTargetExecutionModel(name="serial")
    router = ExecutionRouter(
        [ExecutionRule(predicate=lambda target: True, model=model)]
    )
    portfolio.connect(router)

    portfolio.onData(
        Signal(
            signal_key="alpha",
            contract=ES,
            value=2,
            signal_type=SignalType.STATE,
        )
    )
    portfolio.onData(
        Signal(
            signal_key="beta",
            contract=ES,
            value=-1,
            signal_type=SignalType.STATE,
            created_at=datetime.now(timezone.utc),
        )
    )

    assert len(trader.trades) == 1
    assert execution_runtime.book.targets.for_contract(ES).target_quantity == 1
