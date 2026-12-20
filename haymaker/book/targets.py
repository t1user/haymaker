"""Latest contract targets and concrete-contract recovery identities."""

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
    sum_quantities,
)
from .persistence import utc_now, PersistenceWriter


@dataclass(frozen=True, kw_only=True)
class ContractTarget:
    """Accepted desired exposure for one concrete Contract.

    Args:
        execution_model_name: Owner responsible for converging this contract.
        contract: Qualified contract identifying one concrete conId.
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
        qualified_contract(self.contract)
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
        """Restore a concrete target; old keyed schemas require conversion."""
        target = cls(
            execution_model_name=str(data["execution_model_name"]),
            contract=decode_tree(data["contract"]),
            target_quantity=float(data["target_quantity"]),
            target_created_at=decode_tree(data["target_created_at"]),
            updated_at=decode_tree(data["updated_at"]),
        )

        if target.contract.conId != data["conId"]:
            raise ValueError("Contract target identity does not match its Contract")
        return target


@dataclass(frozen=True, kw_only=True)
class ContractExecutionState:
    """Hold the declaration's expiries and independently superseded targets."""

    contract_spec_key: str
    contract_spec: ibi.Contract
    positions: Mapping[int, Position] = field(default_factory=dict)
    targets: Mapping[int, ContractTarget] = field(default_factory=dict)
    fill_recovery_cutoff: datetime | None = None

    def __post_init__(self) -> None:
        if ContractRegistry.hash_contract(self.contract_spec) != self.contract_spec_key:
            raise ValueError("Contract declaration does not match contract_spec_key")
        if self.fill_recovery_cutoff is not None:
            aware_datetime(self.fill_recovery_cutoff, "fill_recovery_cutoff")
        for name in ("positions", "targets"):
            items = getattr(self, name)
            if any(key != item.contract.conId for key, item in items.items()):
                raise ValueError("Inconsistent Contract membership")
            object.__setattr__(self, name, MappingProxyType(dict(items)))

    def encode(self) -> dict[str, Any]:
        return {
            "state_key": f"contract_execution:{self.contract_spec_key}",
            "state_type": "contract_execution",
            "contract_spec_key": self.contract_spec_key,
            "contract_spec": tree(self.contract_spec),
            "positions": encode_positions(self.positions),
            "targets": [target.encode() for _, target in sorted(self.targets.items())],
            "fill_recovery_cutoff": self.fill_recovery_cutoff,
        }

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> ContractExecutionState:
        targets = {}
        for row in data["targets"]:
            target = ContractTarget.decode(row)
            if target.contract.conId in targets:
                raise ValueError("Duplicate contract target")
            targets[target.contract.conId] = target
        # Generic Contract.create specializes by secType, which changes the
        # declaration string used as the registry key.
        spec = decode_tree(data["contract_spec"])
        if "Contract" in data["contract_spec"]:
            spec = ibi.Contract(**vars(spec))
        return cls(
            contract_spec_key=data["contract_spec_key"],
            contract_spec=spec,
            positions=decode_positions(data["positions"]),
            targets=targets,
            fill_recovery_cutoff=decode_tree(data["fill_recovery_cutoff"]),
        )


class TargetStore:
    """Read the latest signal and concrete targets from their execution owners."""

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

    def for_contract(self, contract: ibi.Contract) -> ContractTarget | None:
        """Return the latest setpoint for one qualified concrete Contract."""
        con_id = qualified_contract(contract).conId
        return next(
            (
                state.targets[con_id]
                for state in self._items.values()
                if con_id in state.targets
            ),
            None,
        )

    def contract_spec_key(self, contract: ibi.Contract) -> str:
        """Return the declaration owning a concrete target, raising KeyError if absent."""
        con_id = qualified_contract(contract).conId
        for key, state in self._items.items():
            if con_id in state.targets:
                return key
        raise KeyError(f"No target owner for conId={con_id}")

    def _save(self, state: ContractExecutionState) -> None:
        self._writer.save(self._saver, state.encode())
        self._items[state.contract_spec_key] = state

    def _put(
        self, state: ContractExecutionState, target: ContractTarget
    ) -> ContractTarget:
        current = state.targets.get(target.contract.conId)
        if current is not None and (
            target == current or target.target_created_at < current.target_created_at
        ):
            return current
        self._save(
            replace(state, targets={**state.targets, target.contract.conId: target})
        )
        return target

    def _withdraw(self, key: str, contract: ibi.Contract, created: datetime) -> None:
        state = self._items[key]
        targets = dict(state.targets)
        current = targets.get(contract.conId)
        if current and current.target_created_at == created:
            del targets[contract.conId]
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
        state = ContractExecutionState.decode(document)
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
        """Return accepted concrete targets, optionally restricted by model."""
        return tuple(
            target
            for state in self._items.values()
            for target in state.targets.values()
            if execution_model_name is None
            or target.execution_model_name == execution_model_name
        )
