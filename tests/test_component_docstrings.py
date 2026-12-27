"""Public documentation contract for the component toolbox."""

from datetime import datetime, timedelta, timezone
import inspect
from pathlib import Path
import runpy
from textwrap import dedent
from types import ModuleType
from unittest.mock import Mock

import ib_insync as ibi
import pandas as pd
import pytest
from signal_execution_harness import PositionBroker, settle_events

from haymaker import components
from haymaker.async_wrappers import QueueShutdownPolicy
from haymaker.base import Atom, Pipe
from haymaker.components import execution
from haymaker.controller import Controller
from haymaker.datastore import AsyncDataStore, SignalFramePersistence

DOCS = Path(__file__).parents[1] / "docs"


def run_snippet(page: str, first_line: str, namespace: dict) -> None:
    """Run a published Python block with the strategy's existing names."""
    source = (DOCS / f"source/{page}.rst").read_text()
    block = source.split(".. code-block:: python\n\n   " + first_line, 1)[1]
    # Blocks may contain blank lines between imports and class definitions.
    lines = []
    for line in ("   " + first_line + block).splitlines():
        if line and not line.startswith("   "):
            break
        lines.append(line)
    exec(dedent("\n".join(lines)), namespace)


def test_component_modules_own_the_package_exports():
    exports = [
        (module, name)
        for module in components._PUBLIC_MODULES
        for name in module.__all__
    ]
    names = [name for _, name in exports]

    assert len(names) == len(set(names))
    assert components.__all__ == names
    assert {
        name
        for name, value in vars(components).items()
        if not name.startswith("_") and not isinstance(value, ModuleType)
    } == set(names)
    for module, name in exports:
        assert getattr(components, name) is getattr(module, name)


def test_execution_leaf_modules_own_the_subpackage_exports():
    exports = [
        (module, name)
        for module in execution._PUBLIC_MODULES
        for name in module.__all__
    ]
    names = [name for _, name in exports]

    assert len(names) == len(set(names))
    assert execution.__all__ == names
    for module, name in exports:
        assert getattr(execution, name) is getattr(module, name)


def test_every_public_component_export_has_a_docstring():
    missing = [
        name
        for name in components.__all__
        if not inspect.getdoc(getattr(components, name))
    ]

    assert missing == []


def test_public_atoms_have_own_docs_and_reference_entries():
    reference = (DOCS / "source/components.rst").read_text().splitlines()
    atoms = {"haymaker.base.Atom": Atom, "haymaker.base.Pipe": Pipe}
    for name in components.__all__:
        cls = getattr(components, name)
        if inspect.isclass(cls) and issubclass(cls, Atom):
            atoms[f"haymaker.components.{name}"] = cls

    for name, cls in atoms.items():
        # getdoc also finds inherited prose. Dataclasses can synthesize a signature.
        doc = cls.__doc__
        assert doc and not doc.startswith(f"{cls.__name__}("), name
        assert reference.count(f".. autoclass:: {name}") == 1, name


@pytest.fixture
def example_runtime(atom_runtime_factory, Streamer):
    """Compose the published modules without starting broker subscriptions."""
    broker = PositionBroker()
    runtime = atom_runtime_factory(
        ib=broker,
        market_data_store_factory=Mock(return_value=Mock(spec=AsyncDataStore)),
        signal_persistence_factory=Mock(return_value=Mock(spec=SignalFramePersistence)),
    )
    runtime.bind_controller(Controller(runtime.trader))
    runtime.book.contract_registry = runtime.contract_registry
    return runtime


def open_session(contract: ibi.Contract) -> ibi.ContractDetails:
    """Keep simulated sessions open regardless of the machine's time zone."""
    today = datetime.now(timezone.utc).date()
    tomorrow = today + timedelta(days=1)
    return ibi.ContractDetails(
        contract=contract,
        minTick=0.25,
        timeZoneId="UTC",
        tradingHours=f"{today:%Y%m%d}:0000-{tomorrow:%Y%m%d}:0000",
    )


@pytest.mark.parametrize("auto_roll_futures", [True, False])
async def test_signal_strategy_example(example_runtime, monkeypatch, auto_roll_futures):
    runtime = example_runtime
    broker = runtime.ib
    strategy = runpy.run_path(str(DOCS / "examples/signal_strategy.py"))
    registry = runtime.contract_registry
    registry.today = datetime(2026, 9, 10, 20)
    monkeypatch.setattr(
        "haymaker.components.dataframe_aggregators.utc_now_naive",
        lambda: registry.today,
    )
    contract = ibi.Future("ES", "20260918", "CME", conId=101, localSymbol="ESU6")
    december = ibi.Future("ES", "20261218", "CME", conId=102, localSymbol="ESZ6")
    registry.reset_data([[open_session(contract), open_session(december)]])
    persistence = runtime.signal_persistence_factory.return_value
    persistence.save.return_value = "trend-history"
    strategy["frames"].save_frequency = 0  # No periodic writes in this test.
    grouped = []
    grouper = components.CountGrouper(5)
    grouper.dataEvent += grouped.append
    strategy["frames"].connect(grouper)
    strategy["strategy"].onStart({})

    # Rise to 100, then stay above the stop until the averages converge.
    start = registry.today.replace(tzinfo=timezone.utc) - timedelta(hours=100)
    bars = []
    for i in range(100):
        price = 75.25 + 0.25 * i
        bars.append(
            ibi.BarData(
                date=start + timedelta(hours=i),
                open=price - 0.25,
                low=price - 0.25,
                high=price,
                close=price,
                average=price,
            )
        )
    strategy["streamer"].on_new_bar(bars)
    await settle_events()
    assert len(persistence.save.call_args.args[0]) == 100
    assert not grouped
    (entry,) = broker.submitted
    assert (entry.order.action, entry.order.totalQuantity) == ("BUY", 1)
    target = runtime.book.targets.for_signal(strategy["signal_key"])
    assert target.metadata["audit_symbol"] == "trend-history"
    assert strategy["streamer"].contract == strategy["frames"].contract == contract
    assert target.contract == (
        strategy["contract_spec"] if auto_roll_futures else contract
    )
    member = december if auto_roll_futures else contract
    assert entry.contract == member
    await broker.fill(entry, price=100)
    _, stop_trade = broker.submitted
    stop = stop_trade.order
    assert (stop.action, stop.totalQuantity, stop.auxPrice) == ("SELL", 1, 99)
    assert stop_trade.contract == member
    assert runtime.book.positions.filled_quantity(member) == 1

    start = registry.today.replace(tzinfo=timezone.utc)
    # A new UTC date advances selection, but an existing subscription
    # continues delivering September bars until the next workload.
    registry.today = start.replace(tzinfo=None) + timedelta(hours=100)
    assert registry.get_contract(strategy["contract_spec"]) == december
    assert strategy["streamer"].contract == strategy["frames"].contract == contract
    bars.extend(
        ibi.BarData(
            date=start + timedelta(hours=i),
            open=100,
            low=100,
            high=100,
            close=100,
            average=100,
        )
        for i in range(100)
    )
    strategy["streamer"].on_new_bar(bars)
    await settle_events()
    assert persistence.save.call_args.kwargs["active_contract"] == contract
    close = broker.submitted[-1]
    assert close.order.ocaGroup == stop.ocaGroup and stop.ocaGroup
    assert close.order.orderType == "MKT" and close.contract == member
    await broker.fill(close, price=100)
    assert stop_trade.orderStatus.status == ibi.OrderStatus.Cancelled
    assert not runtime.book.positions.by_contract()
    assert broker.quantities == {member: 0}

    if not auto_roll_futures:
        run_snippet("example", "class FollowingExpiryTrend", strategy)
        following = strategy["FollowingExpiryTrend"](
            "following", strategy["contract_spec"], components.SignalType.STATE
        )
        with pytest.raises(IndexError):
            following.select_signal_contract()

        # The next OPEN follows the selector while data and audit stay on September.
        signals = strategy["signals"]
        seen = []
        signals.dataEvent += seen.append
        prices = pd.Series(
            [bar.close for bar in bars[:100]],
            index=pd.date_range(start, periods=100, freq="h"),
        )
        rising = pd.DataFrame({"close": prices, "high": prices, "low": prices - 0.25})
        signals.onData(rising)
        opening = broker.submitted[-1]
        assert opening.contract == seen[-1].contract == december
        assert strategy["streamer"].contract == strategy["frames"].contract == contract
        assert persistence.save.call_args.kwargs["active_contract"] == contract
        await broker.fill(opening, price=100)
        stop = broker.submitted[-1]
        assert stop.order.auxPrice == 99
        await broker.fill(stop, price=99)
        falling = rising.iloc[::-1].set_axis(rising.index)
        signals.onData(falling)
        signals.onData(rising)
        assert [s.value for s in seen] == [1, 0, 1]
        assert broker.submitted[-1] is stop
        assert runtime.book.positions.blocked_direction(strategy["signal_key"]) == 1
        assert not runtime.book.positions.by_contract()

    runtime.workload_generation += 1
    strategy["strategy"].onStart({})
    assert strategy["streamer"].contract == strategy["frames"].contract == december
    assert strategy["frames"]._df.empty


def test_signal_extension_snippets(example_runtime, capsys):
    strategy = runpy.run_path(str(DOCS / "examples/signal_strategy.py"))
    registry = example_runtime.contract_registry
    registry.today = datetime(2026, 9, 10)
    september = ibi.Future("ES", "20260918", "CME", conId=101, localSymbol="ESU6")
    december = ibi.Future("ES", "20261218", "CME", conId=102, localSymbol="ESZ6")
    registry.reset_data(
        [
            [
                open_session(september),
                ibi.ContractDetails(contract=december, timeZoneId="UTC"),
            ]
        ]
    )
    run_snippet("execution", "registry = streamer.contract_registry", strategy)
    assert capsys.readouterr().out.strip() == "True False"

    sink = example_runtime.frame_store_provider.queued_sink.return_value
    sink.shutdown_policy = QueueShutdownPolicy.DRAIN
    run_snippet(
        "storage", "from haymaker.async_wrappers import QueueShutdownPolicy", strategy
    )
    signals = strategy["signals"]
    signals.onStart({})
    data = pd.DataFrame(
        {"close": range(50), "high": 50, "low": 49},
        index=pd.date_range("2026-09-01", periods=50, freq="h", tz="UTC"),
    )
    signals.onData(data)
    assert sink.enqueue_write.call_args.args[0].startswith("trend.es.hourly_ESU6_")

    run_snippet(
        "example",
        "from haymaker.components import SignalCalculation, SignalPair",
        strategy,
    )
    checked = strategy["CheckedTrend"](
        strategy["signal_key"], strategy["contract_spec"], components.SignalType.STATE
    )
    signal = checked.create_signal(data)
    assert signal.value == 1 and signal.as_of == data.index[-1]
    assert signal.metadata == {"mean_range": 1}
    with pytest.raises(ValueError, match="flat or long"):
        checked.validate_signal_value(-1)


async def test_contract_strategy_example(example_runtime):
    runtime = example_runtime
    broker = runtime.ib
    strategy = runpy.run_path(str(DOCS / "examples/contract_strategy.py"))
    registry = runtime.contract_registry
    registry.reset_data(
        [
            [open_session(ibi.Stock(symbol, "SMART", "USD", conId=index))]
            for index, symbol in enumerate(strategy["stocks"].values(), 1)
        ]
    )
    for pipe in strategy["strategies"]:
        pipe.onStart({})
        bars = ibi.RealTimeBarList()
        bars.append(
            ibi.RealTimeBar(
                time=datetime.now(timezone.utc),
                open_=10,
                high=11,
                low=10,
                close=11,
                wap=10.5,
            )
        )
        pipe.first.onUpdateEvent(bars, True)
    assert [
        (trade.contract.symbol, trade.order.action, trade.order.totalQuantity)
        for trade in broker.submitted
    ] == [("AAPL", "BUY", 2), ("MSFT", "BUY", 2)]
    assert {t.contract.symbol for t in runtime.book.targets.all()} == {"AAPL", "MSFT"}
    assert all(not t.contract.conId for t in runtime.book.targets.all())
    assert strategy["execution"].contract is None
    for trade in broker.submitted:
        await broker.fill(trade, price=11)
    assert runtime.book.positions.by_contract() == broker.quantities
    with pytest.raises(ValueError, match="whole number"):
        strategy["execution"].onData(
            components.PositionTarget(
                contract=registry.contract_spec_for(broker.submitted[0].contract),
                target_quantity=0.5,
            )
        )
    assert len(broker.submitted) == 2
