"""Contract targets and their registered declaration owners."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime
from types import MappingProxyType
from typing import Any

import ib_insync as ibi

from ..misc import decode_tree, tree
from ..validators import (
    aware_datetime,
    finite_number,
    non_empty_string,
    ib_contract,
    qualified_contract,
)
from ..saver import AbstractBaseSaver
from ..contract_registry import ContractRegistry
from .positions import (
    Position,
    PositionStore,
    SignalTarget,
    encode_positions,
    decode_positions,
    decode_target_contract,
    sum_quantities,
)
from .persistence import utc_now, PersistenceWriter


@dataclass(frozen=True, kw_only=True)
class ContractTarget:
    """Accepted desired exposure for a contract specification or a qualified member.

    Args:
        execution_model_name: Owner responsible for converging this contract.
        contract: Registered specification or explicit qualified member.
        target_quantity: Absolute signed desired exposure, excluding working orders.
        target_created_at: Accepted target message time used for supersession.
        updated_at: Time this accepted record was last updated.
    """

    execution_model_name: str
    contract: ibi.Contract
    target_quantity: float
    target_created_at: datetime
    updated_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "execution_model_name",
            non_empty_string(self.execution_model_name, "execution_model_name"),
        )
        ib_contract(self.contract)
        object.__setattr__(
            self,
            "target_quantity",
            finite_number(self.target_quantity, "target_quantity"),
        )
        aware_datetime(self.target_created_at, "target_created_at")
        aware_datetime(self.updated_at, "updated_at")

    def encode(self) -> dict[str, Any]:
        """Serialize accepted target fields for the shared recovery document."""
        return {
            "execution_model_name": self.execution_model_name,
            "conId": self.contract.conId,
            "contract": tree(self.contract),
            "target_quantity": self.target_quantity,
            "target_created_at": self.target_created_at.isoformat(),
            "updated_at": self.updated_at,
        }

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> ContractTarget:
        """Restore the original decision and its exact timestamp."""
        target = cls(
            execution_model_name=str(data["execution_model_name"]),
            contract=ib_contract(decode_target_contract(data["contract"])),
            target_quantity=float(data["target_quantity"]),
            target_created_at=decode_tree(data["target_created_at"]),
            updated_at=decode_tree(data["updated_at"]),
        )

        if target.contract.conId != data["conId"]:
            raise ValueError("Contract target identity does not match its Contract")
        return target


@dataclass(frozen=True, kw_only=True)
class ContractExecutionState:
    """Store concrete holdings separately from the latest decisions.

    Automatic execution retains the model even after a target is withdrawn.
    With user-managed expiries each target names its own model.
    """

    contract_spec_key: str
    contract_spec: ibi.Contract
    positions: Mapping[int, Position] = field(default_factory=dict)
    targets: Mapping[str | int, ContractTarget] = field(default_factory=dict)
    execution_model_name: str | None = None
    fill_recovery_cutoff: datetime | None = None

    def __post_init__(self) -> None:
        if ContractRegistry.hash_contract(self.contract_spec) != self.contract_spec_key:
            raise ValueError("Contract declaration does not match contract_spec_key")
        if self.fill_recovery_cutoff is not None:
            aware_datetime(self.fill_recovery_cutoff, "fill_recovery_cutoff")
        if any(key != item.contract.conId for key, item in self.positions.items()):
            raise ValueError("Inconsistent Contract membership")
        if self.execution_model_name is not None:
            non_empty_string(self.execution_model_name, "execution_model_name")
        for key, target in self.targets.items():
            if isinstance(key, str):
                if (
                    key != self.contract_spec_key
                    or ContractRegistry.hash_contract(target.contract) != key
                    or target.execution_model_name != self.execution_model_name
                    or len(self.targets) != 1
                ):
                    raise ValueError("Inconsistent specification target")
            elif key != qualified_contract(target.contract).conId:
                raise ValueError("Inconsistent concrete target")
        object.__setattr__(self, "positions", MappingProxyType(dict(self.positions)))
        object.__setattr__(self, "targets", MappingProxyType(dict(self.targets)))

    def encode(self) -> dict[str, Any]:
        return {
            "state_key": f"contract_execution:{self.contract_spec_key}",
            "state_type": "contract_execution",
            "contract_spec_key": self.contract_spec_key,
            "contract_spec": tree(self.contract_spec),
            "execution_model_name": self.execution_model_name,
            "positions": encode_positions(self.positions),
            "targets": [target.encode() for _, target in sorted(self.targets.items())],
            "fill_recovery_cutoff": self.fill_recovery_cutoff,
        }

    @classmethod
    def decode(
        cls, data: Mapping[str, Any], *, auto_roll_futures: bool = True
    ) -> ContractExecutionState:
        targets: dict[str | int, ContractTarget] = {}
        for row in data["targets"]:
            target = ContractTarget.decode(row)
            key = (
                data["contract_spec_key"]
                if auto_roll_futures
                else qualified_contract(target.contract).conId
            )
            if key in targets:
                raise ValueError("Duplicate contract target")
            targets[key] = target
        if auto_roll_futures and data["positions"] and not data["execution_model_name"]:
            raise ValueError("Missing execution model for automatic contract holdings")
        return cls(
            contract_spec_key=data["contract_spec_key"],
            contract_spec=ib_contract(decode_target_contract(data["contract_spec"])),
            execution_model_name=data["execution_model_name"],
            positions=decode_positions(data["positions"]),
            targets=targets,
            fill_recovery_cutoff=decode_tree(data["fill_recovery_cutoff"]),
        )


class TargetStore:
    """Read the latest signal and contract targets from their execution owners."""

    def __init__(
        self,
        saver: AbstractBaseSaver,
        writer: PersistenceWriter,
        positions: PositionStore,
    ) -> None:
        self._saver = saver
        self._writer = writer
        self._positions = positions
        self._items = positions._contracts

    def for_signal(self, signal_key: str) -> SignalTarget | None:
        """Return the accepted signal target, if one exists."""
        state = self._positions._for_signal(signal_key)
        return state.target if state is not None else None

    def contract_key(self, contract: ibi.Contract) -> str | int:
        """Identify a target by declaration or, with rolling off, by conId."""
        if self._writer.auto_roll_futures:
            return ContractRegistry.hash_contract(contract)
        return qualified_contract(contract).conId

    def for_contract(self, contract: ibi.Contract) -> ContractTarget | None:
        """Look up a target using the same address as the PositionTarget."""
        key = self.contract_key(contract)
        if isinstance(key, str):
            return self.for_contract_spec(key)
        return next(
            (
                state.targets[key]
                for state in self._items.values()
                if key in state.targets
            ),
            None,
        )

    def for_contract_spec(self, contract_spec_key: str) -> ContractTarget | None:
        """Return the automatic target for a registered declaration, if any."""
        state = self._items.get(contract_spec_key)
        return state.targets.get(contract_spec_key) if state else None

    def for_holding(self, contract: ibi.Contract) -> ContractTarget | None:
        """Find the decision covering this concrete holding, if one exists."""
        if not self._writer.auto_roll_futures:
            return self.for_contract(contract)
        return next(
            (
                state.targets.get(state.contract_spec_key)
                for state in self._items.values()
                if contract.conId in state.positions
            ),
            None,
        )

    def _save(self, state: ContractExecutionState) -> None:
        self._writer.save(self._saver, state.encode())
        self._items[state.contract_spec_key] = state

    def _put(
        self, state: ContractExecutionState, target: ContractTarget
    ) -> ContractTarget:
        key = self.contract_key(target.contract)
        current = state.targets.get(key)
        if current is not None and (
            target == current or target.target_created_at < current.target_created_at
        ):
            return current
        self._save(
            replace(
                state,
                targets={**state.targets, key: target},
                execution_model_name=(
                    target.execution_model_name if isinstance(key, str) else None
                ),
            )
        )
        return target

    def _withdraw(self, key: str, contract: ibi.Contract, created: datetime) -> None:
        state = self._items[key]
        targets = dict(state.targets)
        identity = key if self._writer.auto_roll_futures else contract.conId
        current = targets.get(identity)
        if current and current.target_created_at == created:
            del targets[identity]
            self._save(replace(state, targets=targets))

    def _move(self, key: str, deltas: Mapping[ibi.Contract, float]) -> None:
        state = self._items[key]
        positions = dict(state.positions)
        for contract, delta in deltas.items():
            previous = positions.get(contract.conId)
            quantity = (
                sum_quantities((previous.filled_quantity, delta)) if previous else delta
            )
            if quantity:
                positions[contract.conId] = Position(
                    contract=contract, filled_quantity=quantity
                )
            else:
                positions.pop(contract.conId, None)
        if positions != state.positions:
            self._save(replace(state, positions=positions))

    def _restore(self, document: Mapping[str, Any]) -> None:
        state = ContractExecutionState.decode(
            document, auto_roll_futures=self._writer.auto_roll_futures
        )
        if state.contract_spec_key in self._items or any(
            (state.positions.keys() | state.targets.keys())
            & (other.positions.keys() | other.targets.keys())
            for other in self._items.values()
        ):
            raise ValueError("Overlapping contract execution owners")
        self._items[state.contract_spec_key] = state

    def _clear(self, cleared_at: datetime) -> None:
        for state in self._items.values():
            self._save(
                replace(
                    state, positions={}, targets={}, fill_recovery_cutoff=cleared_at
                )
            )

    def all(
        self, execution_model_name: str | None = None
    ) -> tuple[ContractTarget, ...]:
        """Return accepted contract targets, optionally restricted by model."""
        return tuple(
            target
            for state in self._items.values()
            for target in state.targets.values()
            if execution_model_name is None
            or target.execution_model_name == execution_model_name
        )
