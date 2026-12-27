"""Signal positions and shared concrete-contract position accounting."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from decimal import Decimal
from types import MappingProxyType
from typing import Any, Literal, TYPE_CHECKING
from uuid import uuid4

import ib_insync as ibi

from ..misc import decode_tree, tree
from ..validators import (
    aware_datetime,
    finite_number,
    ib_contract,
    non_empty_string,
    qualified_contract,
    readonly_mapping,
)
from ..saver import AbstractBaseSaver
from .metadata import DecisionMetadata, encode_metadata, decode_metadata
from .persistence import utc_now, PersistenceWriter
from .orders import EMERGENCY_CLOSE, FillRecord, OrderInfo, fill_direction

if TYPE_CHECKING:
    from .rolls import RollStore
    from .targets import ContractExecutionState


def sum_quantities(quantities: Iterable[float]) -> float:
    """Sum signed quantities in decimal, as Book does for execution totals."""
    return float(sum(Decimal(str(quantity)) for quantity in quantities))


@dataclass(frozen=True, kw_only=True)
class Position:
    """Signed filled exposure on one qualified Contract.

    Args:
        contract: Concrete member of the execution owner.
        filled_quantity: Signed quantity excluding working orders.
    """

    contract: ibi.Contract
    filled_quantity: float

    def __post_init__(self) -> None:
        qualified_contract(self.contract)
        object.__setattr__(
            self,
            "filled_quantity",
            finite_number(self.filled_quantity, "filled_quantity"),
        )


def decode_target_contract(data: Any) -> ibi.Contract | None:
    """Preserve the declaration class used in ContractRegistry keys."""
    contract = decode_tree(data)
    if isinstance(data, Mapping) and "Contract" in data:
        # Contract.create otherwise specializes generic declarations by secType.
        return ibi.Contract(**vars(contract))
    return contract


def encode_positions(positions: Mapping[int, Position]) -> list[dict[str, Any]]:
    """Encode only non-flat holdings in stable concrete Contract order."""
    return [
        {
            "conId": key,
            "contract": tree(value.contract),
            "filled_quantity": value.filled_quantity,
        }
        for key, value in sorted(positions.items())
        if value.filled_quantity
    ]


def decode_positions(rows: Sequence[Mapping[str, Any]]) -> dict[int, Position]:
    """Reject duplicate or inconsistent concrete identities."""
    result = {}
    for row in rows:
        item = Position(
            contract=decode_tree(row["contract"]),
            filled_quantity=row["filled_quantity"],
        )
        key = item.contract.conId
        if key in result or key != row["conId"] or not item.filled_quantity:
            raise ValueError("Invalid or duplicate position conId")
        result[key] = item
    return result


@dataclass(frozen=True, kw_only=True)
class SignalPosition:
    """Filled exposure attributed to one stable signal stream.

    A pending or flat position can have no Contract or position ID. The ID is
    retained through rolling and replaced on the next independently managed opening.

    Args:
        signal_key: Stable named stream, preserved across openings.
        execution_model_name: Execution owner used for recovery.
        contract: Held or pending-entry contract, independent of the next target.
        filled_quantity: Signed remaining filled exposure, excluding working orders.
        position_id: Identity of this opening, retained through rolling.
        updated_at: Time of the last accounting state update.
    """

    signal_key: str
    execution_model_name: str
    contract: ibi.Contract | None = None
    filled_quantity: float = 0.0
    position_id: str | None = None
    updated_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        non_empty_string(self.signal_key, "signal_key")
        non_empty_string(self.execution_model_name, "execution_model_name")
        if self.contract is not None or self.filled_quantity:
            qualified_contract(self.contract)
        object.__setattr__(
            self,
            "filled_quantity",
            finite_number(self.filled_quantity, "filled_quantity"),
        )
        aware_datetime(self.updated_at, "updated_at")


STOP_TYPES = frozenset({"STP", "STP LMT", "TRAIL", "FIX PEGGED"})


def bracket_covers_position(state: SignalPosition, info: OrderInfo) -> bool:
    """Verify one bracket against the holding and its accounted executions."""
    return (
        info.signal_key == state.signal_key
        and info.position_id == state.position_id
        and info.execution_model_name == state.execution_model_name
        and info.trade.contract == state.contract
        and info.trade.order.action == ("SELL" if state.filled_quantity > 0 else "BUY")
        and info.active
        and info.signed_working_quantity == -state.filled_quantity
        and not (info.discrepancy or info.review_reason or info.execution_gap())
    )


def compatible_brackets(
    state: SignalPosition,
    brackets: tuple[OrderInfo, ...],
    *,
    correcting_to: float | None = None,
) -> bool:
    """Check coverage and OCA membership, including confirmed resizes on reconnect."""
    groups = {
        (info.trade.order.ocaGroup, info.trade.order.ocaType) for info in brackets
    }
    if len({info.role for info in brackets}) != len(brackets):
        return False
    corrected = replace(state, filled_quantity=correcting_to) if correcting_to else None
    return len(groups) <= 1 and all(
        info.trade.order.ocaGroup.strip()
        and info.trade.order.ocaType in {1, 2, 3}
        and (
            bracket_covers_position(state, info)
            or (corrected is not None and bracket_covers_position(corrected, info))
        )
        for info in brackets
    )


@dataclass(frozen=True, kw_only=True)
class SignalTarget:
    """Accepted desired exposure and inputs for the next signal opening.

    ``contract`` identifies the requested instrument. An OPEN resolves
    the current role in automatic operation. A CLOSE always uses the
    held contract and its saved protection inputs.

    Args:
        signal_key: Stable signal whose desired exposure is accepted.
        execution_model_name: Owner responsible for converging this target.
        target_quantity: Absolute signed desired quantity.
        target_created_at: Accepted message time; absent for untimed recovered state.
        contract: Registered specification or explicit qualified member.
            A cleared or settled converted target can omit this field.
        metadata: Upstream decision context retained independently of protection.
        protection_inputs: Saved inputs for that opening, separate from held protection.
        respect_blocked_direction: Apply the processor policy on a later OPEN.
    """

    signal_key: str
    execution_model_name: str
    target_quantity: float
    target_created_at: datetime | None = None
    respect_blocked_direction: bool = False
    contract: ibi.Contract | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    protection_inputs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        non_empty_string(self.signal_key, "signal_key")
        non_empty_string(self.execution_model_name, "execution_model_name")
        object.__setattr__(
            self,
            "target_quantity",
            finite_number(self.target_quantity, "target_quantity"),
        )
        object.__setattr__(self, "metadata", DecisionMetadata(self.metadata))
        if not isinstance(self.respect_blocked_direction, bool):
            raise TypeError("respect_blocked_direction must be a bool")
        if self.target_created_at is not None:
            aware_datetime(self.target_created_at, "target_created_at")
        if self.contract is not None:
            ib_contract(self.contract)
        object.__setattr__(
            self,
            "protection_inputs",
            readonly_mapping(self.protection_inputs, "protection_inputs"),
        )


@dataclass(frozen=True, kw_only=True)
class ProtectionState:
    """Saved protection inputs for the current signal position.

    Bracket status and fills remain authoritative in Book.orders.

    Args:
        signal_key: Signal owning the current position.
        position_id: Position identity to which these inputs belong.
        protection_inputs: Saved inputs used to build that position's protection.
        entry_contract: Concrete Contract of the complete entry.
        entry_quantity: Signed entry size, zero until verified.
        entry_price: Quantity-weighted entry execution price.
        price_adjustment: Cumulative signed roll spreads, or None if unknown.
        stop_installed: Whether initial stop registration has occurred.
    """

    signal_key: str
    position_id: str | None
    protection_inputs: Mapping[str, Any] = field(default_factory=dict)
    entry_contract: ibi.Contract | None = None
    entry_quantity: float = 0
    entry_price: float | None = None
    price_adjustment: float | None = None
    stop_installed: bool = False

    def _with_entry(
        self,
        info: OrderInfo,
        position: SignalPosition,
        *,
        reconciled_partial: bool = False,
    ) -> ProtectionState:
        """Accept a full OPEN or the reconciled quantity of a cancelled partial OPEN."""
        quantity = position.filled_quantity
        if (
            not quantity
            or not position.position_id
            or info.position_id != position.position_id
            or info.execution_model_name != position.execution_model_name
            or info.trade.contract != position.contract
            or not info.trade.contract.conId
            or info.signed_total_quantity * quantity <= 0
            or (not reconciled_partial and info.signed_total_quantity != quantity)
        ):
            return self
        executed, price = info.execution_totals()
        if executed != abs(quantity) or price is None:
            return self
        return replace(
            self,
            entry_contract=position.contract,
            entry_quantity=quantity,
            entry_price=finite_number(price, "entry_price"),
            price_adjustment=0.0,
        )

    def __post_init__(self) -> None:
        if not isinstance(self.stop_installed, bool):
            raise TypeError("stop_installed must be a bool")
        finite_number(self.entry_quantity, "entry_quantity")
        if self.entry_quantity:
            if not self.position_id:
                raise ValueError("Entry protection requires a position identity")
            qualified_contract(self.entry_contract, "entry_contract")
            finite_number(self.entry_price, "entry_price")
            if self.price_adjustment is not None:
                finite_number(self.price_adjustment, "price_adjustment")
        elif (
            self.entry_price is not None
            or self.entry_contract is not None
            or self.price_adjustment is not None
        ):
            raise ValueError("Incomplete protection entry")
        non_empty_string(self.signal_key, "signal_key")
        object.__setattr__(
            self,
            "protection_inputs",
            readonly_mapping(self.protection_inputs, "protection_inputs"),
        )


@dataclass(frozen=True, kw_only=True)
class SignalExecutionState:
    """Keep one signal holding with its target, protection and recovery boundary.

    This recovery envelope is internal. All records are replaced together and
    serialized into one flat document; public queries expose only their own scope.
    """

    position: SignalPosition
    protection: ProtectionState
    target: SignalTarget | None = None
    withdrawn_target_created_at: datetime | None = None
    blocked_direction: Literal[-1, 1] | None = None
    fill_recovery_cutoff: datetime | None = None

    def __post_init__(self) -> None:
        if self.withdrawn_target_created_at is not None:
            aware_datetime(
                self.withdrawn_target_created_at, "withdrawn_target_created_at"
            )
        if self.fill_recovery_cutoff is not None:
            aware_datetime(self.fill_recovery_cutoff, "fill_recovery_cutoff")
        if isinstance(self.blocked_direction, bool) or self.blocked_direction not in (
            None,
            -1,
            1,
        ):
            raise ValueError("blocked_direction must be None, -1, or 1")
        if (
            self.protection.signal_key != self.position.signal_key
            or self.protection.position_id != self.position.position_id
        ):
            raise ValueError("Protection must identify the current signal position")
        if self.target is not None and (
            self.target.signal_key != self.position.signal_key
            or self.target.execution_model_name != self.position.execution_model_name
        ):
            raise ValueError("Signal position and target must share attribution")

    @property
    def positions(self) -> Mapping[int, Position]:
        """Expose the single bracket holding in the common owner layout."""
        if self.contract is None or not self.filled_quantity:
            return {}
        return {
            self.contract.conId: Position(
                contract=self.contract, filled_quantity=self.filled_quantity
            )
        }

    @property
    def signal_key(self) -> str:
        return self.position.signal_key

    @property
    def execution_model_name(self) -> str:
        return self.position.execution_model_name

    @property
    def contract(self) -> ibi.Contract | None:
        return self.position.contract

    @property
    def filled_quantity(self) -> float:
        return self.position.filled_quantity

    @property
    def position_id(self) -> str | None:
        return self.position.position_id

    @property
    def updated_at(self) -> datetime:
        return self.position.updated_at

    @property
    def protection_inputs(self) -> Mapping[str, Any]:
        return self.protection.protection_inputs

    @property
    def target_quantity(self) -> float | None:
        return self.target.target_quantity if self.target is not None else None

    @property
    def target_created_at(self) -> datetime | None:
        return self.target.target_created_at if self.target is not None else None

    @property
    def target_contract(self) -> ibi.Contract | None:
        return self.target.contract if self.target is not None else None

    @property
    def target_protection_inputs(self) -> Mapping[str, Any]:
        return (
            self.target.protection_inputs
            if self.target is not None
            else MappingProxyType({})
        )

    def with_fill(
        self, info: OrderInfo, record: FillRecord, *, roll_bracket: bool
    ) -> SignalExecutionState:
        """Apply a new execution already deduplicated by its order."""
        old_quantity = self.filled_quantity
        delta = record.execution.shares * fill_direction(record)
        quantity = sum_quantities((old_quantity, delta))
        blocked = self.blocked_direction
        bracket_flattened = quantity == 0 and info.is_bracket
        emergency_exit = quantity == 0 and info.role == EMERGENCY_CLOSE
        clear_target = (
            bracket_flattened
            or emergency_exit
            or (quantity == 0 and bool(old_quantity) and info.role == "MANUAL")
        )
        if bracket_flattened and old_quantity:
            blocked = 1 if old_quantity > 0 else -1
        elif info.role == "OPEN" and quantity != 0:
            blocked = None
        closed = clear_target or (quantity == 0 and info.role == "CLOSE")
        target = self.target
        withdrawn = self.withdrawn_target_created_at
        if clear_target:
            # A winning bracket also ends a pending reversal at this decision time.
            withdrawn = self.target_created_at or withdrawn
            target = SignalTarget(
                signal_key=self.signal_key,
                execution_model_name=self.execution_model_name,
                target_quantity=0,
                target_created_at=withdrawn,
            )
        elif (
            info.is_bracket
            and not roll_bracket
            and old_quantity * quantity > 0
            and abs(quantity) < abs(old_quantity)
            and self.position_id is not None
            and info.position_id == self.position_id
            and info.execution_model_name == self.execution_model_name
            and target is not None
            and target.target_quantity == old_quantity
        ):
            target = replace(target, target_quantity=quantity)
        position = replace(
            self.position,
            contract=None if emergency_exit else info.trade.contract,
            filled_quantity=quantity,
            position_id=None if closed else self.position_id,
            updated_at=utc_now(),
        )
        protection = self.protection
        if closed:
            protection = ProtectionState(signal_key=self.signal_key, position_id=None)
        elif info.role == "OPEN" and self.contract == info.trade.contract:
            protection = protection._with_entry(info, position)
        return replace(
            self,
            position=position,
            target=target,
            withdrawn_target_created_at=withdrawn,
            protection=protection,
            blocked_direction=blocked,
        )

    def corrected(
        self,
        filled_quantity: float,
        corrected_at: datetime,
        target_contract: ibi.Contract | None = None,
    ) -> SignalExecutionState:
        """Align position and target without discarding the direction block."""
        flat = filled_quantity == 0
        position = replace(
            self.position,
            filled_quantity=filled_quantity,
            position_id=None if flat else self.position_id,
            updated_at=corrected_at,
        )
        protection = (
            ProtectionState(signal_key=self.signal_key, position_id=None)
            if flat
            else self.protection
        )
        target = SignalTarget(
            signal_key=self.signal_key,
            execution_model_name=self.execution_model_name,
            target_quantity=filled_quantity,
            target_created_at=corrected_at,
            metadata=self.target.metadata if self.target else {},
            contract=None if flat else target_contract,
            protection_inputs=protection.protection_inputs,
        )
        return replace(
            self,
            position=position,
            target=target,
            withdrawn_target_created_at=None,
            protection=protection,
            fill_recovery_cutoff=corrected_at,
        )

    def encode(self) -> dict[str, Any]:
        """Serialize the holding and its current recovery inputs together."""
        return {
            "state_key": f"signal_execution:{self.signal_key}",
            "state_type": "signal_execution",
            "signal_key": self.signal_key,
            "execution_model_name": self.execution_model_name,
            "positions": encode_positions(self.positions),
            "pending_contract": (
                tree(self.contract)
                if not self.filled_quantity and self.contract
                else None
            ),
            "target_quantity": self.target_quantity,
            "respect_blocked_direction": (
                self.target.respect_blocked_direction if self.target else False
            ),
            # Match the OPEN params exactly. BSON dates discard submillisecond digits.
            "target_created_at": (
                self.target_created_at.isoformat() if self.target_created_at else None
            ),
            "withdrawn_target_created_at": (
                self.withdrawn_target_created_at.isoformat()
                if self.withdrawn_target_created_at
                else None
            ),
            "target_metadata": (
                encode_metadata(self.target.metadata) if self.target else {}
            ),
            "target_contract": tree(self.target_contract),
            "target_protection_inputs": tree(dict(self.target_protection_inputs)),
            "position_id": self.position_id,
            "blocked_direction": self.blocked_direction,
            "protection_inputs": tree(dict(self.protection_inputs)),
            "entry_contract": (
                tree(self.protection.entry_contract)
                if self.protection.entry_contract
                else None
            ),
            "entry_quantity": self.protection.entry_quantity,
            "entry_price": self.protection.entry_price,
            "price_adjustment": self.protection.price_adjustment,
            "stop_installed": self.protection.stop_installed,
            "updated_at": self.updated_at,
            "fill_recovery_cutoff": self.fill_recovery_cutoff,
        }

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> SignalExecutionState:
        """Restore one signal execution owner."""
        positions = decode_positions(data["positions"])
        if len(positions) > 1:
            raise ValueError("A signal can hold only one Contract")
        held = next(iter(positions.values()), None)
        position = SignalPosition(
            signal_key=str(data["signal_key"]),
            execution_model_name=str(data["execution_model_name"]),
            contract=held.contract if held else decode_tree(data["pending_contract"]),
            filled_quantity=held.filled_quantity if held else 0,
            position_id=data.get("position_id"),
            updated_at=decode_tree(data["updated_at"]),
        )
        if data.get("state_key") != f"signal_execution:{position.signal_key}":
            raise ValueError("Signal execution identity does not match its signal")
        target = (
            SignalTarget(
                signal_key=position.signal_key,
                execution_model_name=position.execution_model_name,
                target_quantity=data["target_quantity"],
                respect_blocked_direction=data.get("respect_blocked_direction", False),
                target_created_at=decode_tree(data.get("target_created_at")),
                metadata=decode_metadata(data.get("target_metadata", {})),
                contract=decode_target_contract(data["target_contract"]),
                protection_inputs=decode_tree(data["target_protection_inputs"]),
            )
            if data.get("target_quantity") is not None
            else None
        )
        return cls(
            position=position,
            target=target,
            withdrawn_target_created_at=decode_tree(
                data.get("withdrawn_target_created_at")
            ),
            protection=ProtectionState(
                signal_key=position.signal_key,
                position_id=position.position_id,
                protection_inputs=decode_tree(data.get("protection_inputs", {})),
                entry_contract=decode_tree(data["entry_contract"]),
                entry_quantity=data["entry_quantity"],
                entry_price=data["entry_price"],
                price_adjustment=data["price_adjustment"],
                stop_installed=data["stop_installed"],
            ),
            blocked_direction=data.get("blocked_direction"),
            fill_recovery_cutoff=decode_tree(data["fill_recovery_cutoff"]),
        )


class PositionStore:
    """Query logical owners and their physical exposure without reading orders."""

    def __init__(
        self, saver: AbstractBaseSaver, writer: PersistenceWriter, rolls: RollStore
    ) -> None:
        self._saver = saver
        self._writer = writer
        self._rolls = rolls
        self._signals: dict[str, SignalExecutionState] = {}
        self._contracts: dict[str, ContractExecutionState] = {}

    def _restore_signal(self, document: Mapping[str, Any]) -> None:
        """Restore a signal owner without applying live mutation hooks."""
        state = SignalExecutionState.decode(document)
        self._signals[state.signal_key] = state

    def _put_signal(self, state: SignalExecutionState) -> SignalExecutionState:
        """Save the complete signal owner in this operation."""
        self._writer.save(self._saver, state.encode())
        self._signals[state.signal_key] = state
        return state

    def _clear(
        self, cleared_at: datetime, prices: Mapping[int, tuple[float, str]] | None
    ) -> None:
        """Retain the allocation for signals sharing a net close, without fake fills."""
        values = dict(prices or {})
        for state in self._signals.values():
            if (
                state.contract
                and state.filled_quantity
                and state.protection.entry_price is not None
            ):
                values.setdefault(
                    state.contract.conId, (state.protection.entry_price, "entry")
                )
        for state in self._signals.values():
            cleared = replace(state.corrected(0, cleared_at), blocked_direction=None)
            document = cleared.encode()
            if prices is not None and state.contract and state.filled_quantity:
                # Single-owner fills already moved their holding. Shared and
                # fully offset signals use one price for the whole Contract.
                price, source = values.get(state.contract.conId, (None, "unavailable"))
                document["reset_close"] = dict(
                    position_id=state.position_id,
                    conId=state.contract.conId,
                    quantity=-state.filled_quantity,
                    price=price,
                    price_source=source,
                )
            self._writer.save(self._saver, document)
        self._signals.clear()

    def _for_signal(self, signal_key: str) -> SignalExecutionState | None:
        """Return one recovered signal execution state without creating it."""

        return self._signals.get(signal_key)

    def _signal_states(self) -> Mapping[str, SignalExecutionState]:
        """Return a read-only view of all signal execution states."""

        return MappingProxyType(self._signals)

    def _states_for_contract(
        self, contract: ibi.Contract
    ) -> tuple[SignalExecutionState, ...]:
        """Return non-flat signal execution states attributed to a Contract."""

        con_id = qualified_contract(contract).conId
        return tuple(
            state
            for state in self._signals.values()
            if state.contract is not None
            and state.contract.conId == con_id
            and state.filled_quantity
        )

    def for_signal(self, signal_key: str) -> SignalPosition | None:
        """Return filled exposure for a signal, including valid pending/flat state."""
        state = self._for_signal(signal_key)
        return state.position if state is not None else None

    def for_contract(self, contract: ibi.Contract) -> Position | None:
        """Return net physical exposure, or None when flat."""
        quantity = self.filled_quantity(contract)
        return (
            Position(contract=contract, filled_quantity=quantity) if quantity else None
        )

    def by_signal(self) -> Mapping[str, SignalPosition]:
        """Return an immutable snapshot of positions keyed by signal."""
        return MappingProxyType(
            {key: state.position for key, state in self._signals.items()}
        )

    def signal_positions_for_contract(
        self, contract: ibi.Contract
    ) -> tuple[SignalPosition, ...]:
        """Return non-flat attributed positions for one concrete Contract."""
        return tuple(state.position for state in self._states_for_contract(contract))

    def for_contract_spec(self, contract_spec_key: str) -> Mapping[ibi.Contract, float]:
        """Return the concrete holdings of one contract execution owner."""
        state = self._contracts.get(contract_spec_key)
        return MappingProxyType(
            {p.contract: p.filled_quantity for p in state.positions.values()}
            if state
            else {}
        )

    def contract_holdings(self) -> tuple[tuple[Position, str], ...]:
        """Return automatic contract holdings with the model that owns each one."""
        return tuple(
            (position, state.execution_model_name)
            for state in self._contracts.values()
            if state.execution_model_name is not None
            for position in state.positions.values()
        )

    def quantity_for_contract_spec(self, contract_spec_key: str) -> float:
        """Sum signed holdings across one contract specification's expiries."""
        return sum_quantities(self.for_contract_spec(contract_spec_key).values())

    def filled_quantity(self, contract: ibi.Contract) -> float:
        """Return net filled exposure for one concrete conId."""
        return self.by_contract().get(qualified_contract(contract), 0.0)

    def by_contract(self) -> dict[ibi.Contract, float]:
        """Sum current owners, substituting physical movements during signal rolls."""
        quantities: defaultdict[ibi.Contract, list[float]] = defaultdict(list)
        for owner in self._contracts.values():
            for held in owner.positions.values():
                quantities[held.contract].append(held.filled_quantity)
        for state in self._signals.values():
            if state.contract is not None and state.filled_quantity:
                quantities[state.contract].append(state.filled_quantity)
        for roll in self._rolls.active_signal():
            for participant in roll.participants:
                # Subtract only the starting quantity on the logical Contract.
                # Any intervening close remains on its actual endpoint.
                current = self._signals.get(participant.signal_key or "")
                if (
                    current
                    and current.contract is not None
                    and current.position_id in (None, participant.position_id)
                ):
                    quantities[current.contract].append(-participant.filled_quantity)
                quantities[roll.old_contract].append(participant.filled_quantity)
            quantities[roll.old_contract].append(roll.old_movement)
            quantities[roll.new_contract].append(roll.new_movement)
        return {
            contract: total
            for contract, values in quantities.items()
            if (total := sum_quantities(values))
        }

    def blocked_direction(self, signal_key: str) -> Literal[-1, 1] | None:
        """Return the persisted stopped direction for a signal."""

        state = self._signals.get(signal_key)
        return state.blocked_direction if state is not None else None

    def _after_fill(
        self, info: OrderInfo, record: FillRecord, *, roll_bracket: bool
    ) -> SignalExecutionState:
        assert info.signal_key is not None
        state = self._signals.get(info.signal_key)
        if state is None:
            state = SignalExecutionState(
                position=SignalPosition(
                    signal_key=info.signal_key,
                    execution_model_name=info.execution_model_name,
                    contract=info.trade.contract,
                    position_id=info.position_id,
                ),
                protection=ProtectionState(
                    signal_key=info.signal_key, position_id=info.position_id
                ),
            )
        return state.with_fill(info, record, roll_bracket=roll_bracket)

    def _new_position(
        self, contract: ibi.Contract, target: SignalTarget
    ) -> SignalExecutionState:
        """Assign a new identity before opening the signal position."""
        position = SignalPosition(
            signal_key=target.signal_key,
            execution_model_name=target.execution_model_name,
            contract=contract,
            position_id=str(uuid4()),
        )
        return SignalExecutionState(
            position=position,
            target=target,
            protection=ProtectionState(
                signal_key=target.signal_key,
                position_id=position.position_id,
                protection_inputs=target.protection_inputs,
            ),
            blocked_direction=self.blocked_direction(target.signal_key),
        )

    def _closed_position(self, signal_key: str) -> SignalExecutionState:
        state = self._signals[signal_key]
        # Closing keeps the original acceptance time, matching fill-driven closure.
        closed = state.corrected(0, utc_now())
        assert closed.target is not None
        return replace(
            closed,
            target=replace(closed.target, target_created_at=state.target_created_at),
        )


class ProtectionStore:
    """Read current protection from the authoritative signal-state owner."""

    def __init__(self, positions: PositionStore) -> None:
        self._positions = positions

    def for_signal(self, signal_key: str) -> ProtectionState | None:
        """Return saved inputs for the current position, if the signal is known."""
        state = self._positions._for_signal(signal_key)
        return state.protection if state is not None else None
