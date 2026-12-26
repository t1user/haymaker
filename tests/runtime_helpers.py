"""Runtime fixtures for tests that exercise ``Atom`` services.

Haymaker production code installs a single ``RuntimeContext`` on ``Atom`` before
strategy objects are created. Tests should follow the same shape instead of
patching ``Atom.ib``, ``Atom.runtime``, or concrete ``contract_registry`` class
attributes directly.

Use ``atom_runtime`` when the default test runtime is enough. It installs a
fresh ``ib_insync.IB`` instance, the test ``Book``, a
``ContractRegistry``, a fake ``FrameStoreProvider``, and a restart recorder on
``Atom``.

Use ``atom_runtime_factory`` when a test needs custom services:

    runtime = atom_runtime_factory(contract_registry=mock_registry)
    runtime.bind_controller(fake_controller)

Examples:

    def test_contract_registration(atom_runtime):
        class MyAtom(Atom):
            def __init__(self, contract):
                super().__init__()
                self.contract = contract

        contract = ibi.Future("ES", exchange="CME")
        MyAtom(contract)

        assert contract in atom_runtime.contract_registry.contract_specs

    def test_signal_processor_uses_fake_book(
        atom_runtime_factory, fake_book
    ):
        atom_runtime_factory(book_=fake_book)

        processor = BinarySignalProcessor()

        assert processor.book is fake_book

    def test_execution_model_uses_fake_controller(atom_runtime):
        controller = FakeController(FakeTrader())
        atom_runtime.bind_controller(controller)

        model = SerialTargetExecutionModel(name="test_serial")

        assert model.controller is controller

The controller is intentionally opt-in. Many tests only need contract
registration, Book access, or restart recording; constructing a
controller wires IB events and should remain explicit in tests that need it.

When writing new tests:

- install runtime services through ``atom_runtime`` or
  ``atom_runtime_factory`` before creating contract-bearing Atoms;
- use ``atom_runtime.ib`` instead of ``Atom.ib``;
- use ``atom_runtime.contract_registry`` or a factory-supplied registry instead
  of assigning ``SomeAtom.contract_registry``;
- use ``runtime.bind_controller(controller)`` instead of monkeypatching
  ``Atom.runtime`` with a partial object.
- pass ``frame_store_provider`` to ``atom_runtime_factory`` when strategy
  composition needs a specific persistence provider.
- pass ``market_data_store_factory`` when testing a component's runtime-default
  historical-bar datastore.
- pass ``signal_persistence_factory`` when testing
  ``PandasSignalModel(persistence=True)``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Self, cast
from unittest.mock import Mock

import ib_insync as ibi

from haymaker.base import Atom
from haymaker.book import Book
from haymaker.book.positions import SignalExecutionState, Position, encode_positions
from haymaker.config import TimeoutPolicy
from haymaker.contract_registry import ContractRegistry
from haymaker.contract_selector import DefaultSelector
from haymaker.controller import Controller
from haymaker.datastore import (
    FrameStoreProvider,
    MarketDataStoreFactory,
    SignalFramePersistence,
)
from haymaker.order_defaults import OrderDefaults
from haymaker.trader import Trader


@dataclass
class AtomRuntimeHarness:
    """Test runtime context installed on ``Atom``."""

    ib: ibi.IB
    book: Book
    contract_registry: ContractRegistry
    controller: Controller | None = None
    trader: Trader | None = None
    frame_store_provider: FrameStoreProvider = field(
        default_factory=lambda: cast(FrameStoreProvider, Mock(spec=FrameStoreProvider))
    )
    market_data_store_factory: MarketDataStoreFactory = field(
        default_factory=lambda: Mock(
            spec=MarketDataStoreFactory,
            side_effect=RuntimeError("Market-data storage is not configured"),
        )
    )
    signal_persistence_factory: Callable[[], SignalFramePersistence] = field(
        default_factory=lambda: Mock(
            side_effect=RuntimeError("Signal persistence is not configured")
        )
    )
    order_defaults: OrderDefaults = field(default_factory=OrderDefaults)
    timeout_policy: TimeoutPolicy = field(default_factory=TimeoutPolicy)
    restart_requests: list[str] = field(default_factory=list)
    run_started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    workload_generation: int = 0

    def __post_init__(self) -> None:
        """Create the default trader around the harness IB client."""

        if self.trader is None:
            self.trader = Trader(self.ib)

    def install(self, monkeypatch: Any, atom_cls: type[Atom] = Atom) -> Self:
        """Install this harness on an Atom class for the current test."""

        monkeypatch.setattr(atom_cls, "runtime", self, raising=False)
        return self

    def bind_controller(self, controller: Controller) -> Controller:
        """Attach a controller to the installed runtime and return it."""

        self.controller = controller
        return controller

    def request_restart(self, reason: str = "") -> bool:
        """Record a restart request and report that it was accepted."""

        self.restart_requests.append(reason)
        return True


class FixtureRegistry(ContractRegistry):
    """Place the concrete Contracts used by isolated Book tests in one declaration."""

    def __init__(self):
        super().__init__()
        self.spec = ibi.Future("TEST")
        self.register_contract_spec(self.spec)
        self._selectors[self.hash_contract(self.spec)] = DefaultSelector([self.spec])

    def contract_spec_key(self, contract):
        return self.hash_contract(self.spec)

    def contracts_for(self, contract):
        return (contract,)


def signal_execution_state(**fields: Any) -> SignalExecutionState:
    """Build a signal fixture through the execution owner codec."""

    contract = fields.pop("contract", None)
    quantity = fields.pop("filled_quantity", 0)
    document = {
        "state_key": f"signal_execution:{fields['signal_key']}",
        "state_type": "signal_execution",
        "positions": (
            encode_positions(
                {contract.conId: Position(contract=contract, filled_quantity=quantity)}
            )
            if quantity
            else []
        ),
        "pending_contract": contract if not quantity else None,
        "fill_recovery_cutoff": None,
        "target_quantity": None,
        "target_created_at": None,
        "target_contract": None,
        "target_protection_inputs": {},
        "position_id": None,
        "blocked_direction": None,
        "protection_inputs": {},
        "entry_contract": None,
        "entry_quantity": 0,
        "entry_price": None,
        "price_adjustment": None,
        "stop_installed": False,
        "updated_at": datetime.now(timezone.utc),
        **fields,
    }
    return SignalExecutionState.decode(document)


def replace_signal_state(
    state: SignalExecutionState, **changes: Any
) -> SignalExecutionState:
    """Change a low-level recovery fixture without exposing envelopes in public APIs."""

    document = state.encode()
    document.pop("positions")
    document.pop("pending_contract")
    return signal_execution_state(
        **{
            **document,
            "filled_quantity": state.filled_quantity,
            "contract": state.contract,
            **changes,
        }
    )


def read_positions(saver) -> dict[int, float] | None:
    """Read settled state documents independently of Book and its codecs."""
    from collections import Counter

    docs = {d["state_key"]: d for d in saver.read({})}
    assert "pending_write_targets" not in docs and "reset_in_progress" not in docs
    assert all(d["state_type"] != "contract_position" for d in docs.values())
    mode = docs.get("book:current", {}).get("execution_mode")
    if mode is None:
        return None
    totals: Counter[int] = Counter()
    for doc in docs.values():
        if doc["state_type"] == f"{mode.lower()}_execution":
            for holding in doc["positions"]:
                totals[holding["conId"]] += holding["filled_quantity"]
        if (
            mode != "SIGNAL"
            or doc["state_type"] != "roll"
            or doc["stage"] == "COMPLETE"
        ):
            continue
        old = doc["old_contract"]["Future"]["conId"]
        new = doc["new_contract"]["Future"]["conId"]
        for part in doc["participants"]:
            owner = docs[f"signal_execution:{part['signal_key']}"]
            if owner["position_id"] in (None, part["position_id"]):
                logical = (
                    owner["positions"][0]["conId"]
                    if owner["positions"]
                    else owner["pending_contract"]["Future"]["conId"]
                )
                totals[logical] -= part["filled_quantity"]
            totals[old] += part["filled_quantity"]
        totals[old] += doc["old_movement"]
        totals[new] += doc["new_movement"]
    return {key: value for key, value in totals.items() if value}
