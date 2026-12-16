"""Durable futures-roll records; execution policy lives outside Book."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

import ib_insync as ibi

from ..enums import ExecutionMode
from ..misc import decode_tree, tree
from ..validators import (
    aware_datetime,
    finite_number,
    non_empty_string,
    qualified_contract,
)
from ..saver import AbstractBaseSaver
from .orders import OrderInfo, execution_totals, fill_direction
from .persistence import utc_now, PersistenceWriter
from .targets import ContractTarget


def roll_endpoints(info: OrderInfo) -> tuple[ibi.Contract, ibi.Contract]:
    """Verify that the declared endpoints match the actual calendar spread."""
    old, new = info.params.get("old_contract"), info.params.get("new_contract")
    if (
        info.role != "ROLL"
        or not isinstance(old, ibi.Contract)
        or not isinstance(new, ibi.Contract)
    ):
        raise ValueError("BAG requires registered roll endpoints")
    legs = info.trade.contract.comboLegs
    if (
        old.conId == new.conId
        or not legs
        or len(legs) != 2
        or {(leg.conId, leg.ratio, leg.action) for leg in legs}
        != {(old.conId, 1, "SELL"), (new.conId, 1, "BUY")}
    ):
        raise ValueError("Invalid roll direction, size or combo legs")
    return old, new


def shared_signals(info: OrderInfo) -> list[dict[str, Any]]:
    """Validate detached membership even after the roll has been released."""
    members = info.params.get("roll_signals")
    if (
        not isinstance(members, list)
        or len(members) < 2
        or info.signal_key is not None
        or info.position_id is not None
        or info.contract_spec_key is not None
        or "roll_participant" in info.params
        or not isinstance(info.trade.contract, ibi.Bag)
        or info.role != "ROLL"
    ):
        raise ValueError("Invalid shared roll ownership")
    non_empty_string(info.params.get("roll_generation"), "roll_generation")
    signals: set[str] = set()
    positions: set[str] = set()
    quantity = 0.0
    for member in members:
        if not isinstance(member, dict) or set(member) != {
            "signal_key",
            "position_id",
            "execution_model_name",
            "filled_quantity",
        }:
            raise ValueError("Invalid shared roll member")
        key = non_empty_string(member["signal_key"], "signal_key")
        position = non_empty_string(member["position_id"], "position_id")
        non_empty_string(member["execution_model_name"], "execution_model_name")
        amount = finite_number(member["filled_quantity"], "filled_quantity")
        if not amount or key in signals or position in positions:
            raise ValueError("Duplicate or flat shared roll member")
        signals.add(key)
        positions.add(position)
        quantity += amount
    if (
        not quantity
        or info.trade.order.action not in {"BUY", "SELL"}
        or info.trade.order.totalQuantity <= 0
        or info.signed_total_quantity != quantity
    ):
        raise ValueError("Shared roll size or side differs from its members")
    return members


def roll_movements(info: OrderInfo) -> tuple[float, float]:
    """Count explicit legs when present, otherwise use the aggregate BAG."""
    old, new = roll_endpoints(info)
    quantity = info.signed_total_quantity
    aggregate = old_leg = new_leg = 0.0
    for record in info.fills:
        shares = finite_number(record.execution.shares, "roll execution quantity")
        if shares <= 0:
            raise ValueError("Invalid roll execution quantity")
        movement = fill_direction(record) * shares
        if record.contract.secType == "BAG":
            aggregate += movement
        elif record.contract.conId == old.conId:
            old_leg += movement
            movement = -movement
        elif record.contract.conId == new.conId:
            new_leg += movement
        else:
            raise ValueError("Unknown roll endpoint")
        if movement * quantity <= 0:
            raise ValueError("Invalid roll execution direction")
    if max(abs(aggregate), abs(old_leg), abs(new_leg)) > abs(quantity):
        raise ValueError("Excess roll executions")
    if not old_leg and not new_leg:
        old_leg, new_leg = -aggregate, aggregate
    return old_leg, new_leg


class FutureRollStage(StrEnum):
    """Record durable progress through one recoverable futures-series roll.

    Values describe broker work as well as bracket-protection replacement.
    ``BLOCKED`` is intentionally durable and requires operator review;
    ``COMPLETE`` is the only state excluded from active recovery.
    """

    PLANNED = "PLANNED"
    WAITING_FOR_ACTIVE_WORK = "WAITING_FOR_ACTIVE_WORK"
    SUBMITTING_ROLL = "SUBMITTING_ROLL"
    ROLL_ORDER_ACTIVE = "ROLL_ORDER_ACTIVE"
    ROLL_FILLED = "ROLL_FILLED"
    LOADING_REFERENCE_PRICE = "LOADING_REFERENCE_PRICE"
    CANCELLING_PROTECTION = "CANCELLING_PROTECTION"
    INSTALLING_STOP = "INSTALLING_STOP"
    INSTALLING_TAKE_PROFIT = "INSTALLING_TAKE_PROFIT"
    COMPLETE = "COMPLETE"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True, kw_only=True)
class RollParticipant:
    """Persist one logical holding participating in a futures-series roll.

    Args:
        execution_model_name: Stable target-model name that owns the holding.
        filled_quantity: Signed filled quantity attributed to this participant. A zero
            non-trading signal records a position that closed while waiting.
        signal_key: Signal execution identity in signal execution mode.
        position_id: Optional signal execution position identity.

    A signal identifies a signal execution position; absence denotes contract mode.
    """

    execution_model_name: str
    filled_quantity: float
    signal_key: str | None = None
    position_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "execution_model_name",
            non_empty_string(self.execution_model_name, "execution_model_name"),
        )
        if self.signal_key is not None:
            object.__setattr__(
                self, "signal_key", non_empty_string(self.signal_key, "signal_key")
            )
        object.__setattr__(
            self,
            "filled_quantity",
            finite_number(self.filled_quantity, "filled_quantity"),
        )
        if not self.filled_quantity and self.signal_key is None:
            raise ValueError("Only signals closed while waiting may have zero quantity")

    def encode(self) -> dict[str, Any]:
        """Serialize one roll participant without losing position attribution."""
        return {
            "execution_model_name": self.execution_model_name,
            "filled_quantity": self.filled_quantity,
            "signal_key": self.signal_key,
            "position_id": self.position_id,
        }

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> RollParticipant:
        """Restore and validate a persisted participant."""
        if any(
            key in data for key in ("requires_trade", "old_movement", "new_movement")
        ):
            raise ValueError("Settle unfinished participant-based rolls before upgrade")
        if "target_key" in data:
            raise ValueError("Old keyed roll schema requires standalone conversion")
        return cls(
            execution_model_name=str(data["execution_model_name"]),
            filled_quantity=float(data["filled_quantity"]),
            signal_key=data.get("signal_key"),
            position_id=data.get("position_id"),
        )


@dataclass(frozen=True)
class ProtectionTerms:
    """Detached order terms needed after the original exit is cancelled."""

    order: ibi.Order
    params: Mapping[str, Any]

    @classmethod
    def capture(cls, info: OrderInfo) -> ProtectionTerms:
        return cls(deepcopy(info.trade.order), deepcopy(dict(info.params)))

    def encode(self) -> dict[str, Any]:
        return {"order": tree(self.order), "params": tree(dict(self.params))}

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> ProtectionTerms:
        return cls(decode_tree(data["order"]), decode_tree(data["params"]))


@dataclass(frozen=True, kw_only=True)
class RollState:
    """Recover the current roll operation for one registered futures series.

    Args:
        series_key: ContractRegistry identity shared by all qualified expiries
            of one registered contract_spec.
        mode: Exclusive contract or signal accounting mode.
        executor_name: Stable FutureRollExecutor recovery identity.
        old_contract: Concrete held Future being left.
        new_contract: Concrete policy-selected Future being entered.
        participants: Frozen logical holdings included in this operation.
        old_movement: Signed group execution quantity on the original expiry.
        new_movement: Signed group execution quantity on the destination expiry.
        generation: Unique identity shared with orders submitted for this roll.
        protection_terms: Working exits captured before cancellation. An empty
            mapping means there are no exits to copy after movement.
        replacement_filled: A replacement has already closed this participant.
        target_transfers: Idempotent concrete target snapshots for contract rolls.
        occurrence_keys: Schedule markers to record upon successful completion.
        completed_occurrences: Previously completed schedule markers retained
            when the next operation replaces this series' current record.
        participant_index: Durable cursor for serial participant processing.
        stage: Last durably accepted roll stage.
        roll_order_id: Current BAG order id, when one is active or filled.
        old_protection_order_ids: Old exits awaiting cancellation confirmation.
        replacement_stop_order_id: Registered replacement when a stop existed.
        replacement_take_profit_order_id: New optional take-profit order id.
        reference_price: Filled or observed calendar-spread price used to shift
            protective prices.
        failure_reason: Actionable explanation when ``stage`` is ``BLOCKED``.
        created_at: Start time of this roll generation.
        updated_at: Time of the latest durable transition.

    Book stores one current record per ``series_key``. Framework executors
    normally construct and advance it; custom executors must persist each stage
    before performing its broker side effect.
    """

    series_key: str
    mode: ExecutionMode
    executor_name: str
    old_contract: ibi.Future
    new_contract: ibi.Future
    participants: Sequence[RollParticipant]
    old_movement: float = 0
    new_movement: float = 0
    generation: str = field(default_factory=lambda: uuid4().hex)
    protection_terms: Mapping[str, ProtectionTerms] = field(default_factory=dict)
    target_transfers: Sequence[ContractTarget] = ()
    occurrence_keys: Sequence[str] = ()
    completed_occurrences: Sequence[str] = ()
    participant_index: int = 0
    stage: FutureRollStage = FutureRollStage.PLANNED
    roll_order_id: int | None = None
    old_protection_order_ids: Sequence[int] = ()
    replacement_filled: bool = False
    replacement_stop_order_id: int | None = None
    replacement_take_profit_order_id: int | None = None
    reference_price: float | None = None
    failure_reason: str | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "series_key", non_empty_string(self.series_key, "series_key")
        )
        object.__setattr__(
            self,
            "executor_name",
            non_empty_string(self.executor_name, "executor_name"),
        )
        if not isinstance(self.mode, ExecutionMode):
            raise TypeError("mode must be an ExecutionMode")
        if not isinstance(self.stage, FutureRollStage):
            raise TypeError("stage must be a FutureRollStage")
        if self.stage is FutureRollStage.SUBMITTING_ROLL and (
            self.mode is not ExecutionMode.SIGNAL or self.roll_order_id is not None
        ):
            raise ValueError("Submission intent requires an unregistered signal roll")
        if not isinstance(self.old_contract, ibi.Future) or not isinstance(
            self.new_contract, ibi.Future
        ):
            raise TypeError("old_contract and new_contract must be Futures")
        qualified_contract(self.old_contract, "old_contract")
        qualified_contract(self.new_contract, "new_contract")
        if self.old_contract.conId == self.new_contract.conId:
            raise ValueError("old_contract and new_contract must differ")
        if not isinstance(self.replacement_filled, bool):
            raise TypeError("replacement_filled must be a bool")
        participants = tuple(self.participants)
        if (not participants and self.stage is not FutureRollStage.COMPLETE) or not all(
            isinstance(participant, RollParticipant) for participant in participants
        ):
            raise ValueError("participants must contain RollParticipant values")
        object.__setattr__(self, "participants", participants)
        if any(
            (p.signal_key is None) != (self.mode is ExecutionMode.CONTRACT)
            for p in participants
        ):
            raise ValueError("Roll participant attribution does not match mode")
        if self.mode is ExecutionMode.SIGNAL and len(
            {p.signal_key for p in participants}
        ) != len(participants):
            raise ValueError("Duplicate signal in roll")
        transfers = tuple(self.target_transfers)
        if not all(isinstance(target, ContractTarget) for target in transfers):
            raise TypeError("target_transfers must contain ContractTarget values")
        object.__setattr__(self, "target_transfers", transfers)
        for name in ("occurrence_keys", "completed_occurrences"):
            keys = tuple(non_empty_string(key, name) for key in getattr(self, name))
            object.__setattr__(self, name, tuple(dict.fromkeys(keys)))
        if not isinstance(self.participant_index, int) or isinstance(
            self.participant_index, bool
        ):
            raise TypeError("participant_index must be an integer")
        if not 0 <= self.participant_index <= len(participants):
            raise ValueError("participant_index is outside participants")
        old_order_ids = tuple(self.old_protection_order_ids)
        if not all(
            isinstance(order_id, int) and order_id > 0 for order_id in old_order_ids
        ):
            raise ValueError("old_protection_order_ids must be positive integers")
        object.__setattr__(self, "old_protection_order_ids", old_order_ids)
        for name in (
            "roll_order_id",
            "replacement_stop_order_id",
            "replacement_take_profit_order_id",
        ):
            value = getattr(self, name)
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
            ):
                raise ValueError(f"{name} must be None or a positive integer")
        for name in ("old_movement", "new_movement"):
            object.__setattr__(self, name, finite_number(getattr(self, name), name))
        if self.reference_price is not None:
            object.__setattr__(
                self,
                "reference_price",
                finite_number(self.reference_price, "reference_price"),
            )
        if self.failure_reason is not None:
            object.__setattr__(
                self,
                "failure_reason",
                non_empty_string(self.failure_reason, "failure_reason"),
            )
        aware_datetime(self.created_at, "created_at")
        aware_datetime(self.updated_at, "updated_at")

    @property
    def net_quantity(self) -> float:
        """Return the signed spread size of this generation's logical holdings."""
        return sum((p.filled_quantity for p in self.participants), 0.0)

    def _balanced(self) -> bool:
        quantity = self.net_quantity
        return self.old_movement == -quantity and self.new_movement == quantity

    def _bag_owner(self) -> RollParticipant | None:
        held = [p for p in self.participants if p.filled_quantity]
        return held[0] if len(held) == 1 else None

    @property
    def current_participant(self) -> RollParticipant | None:
        """Return the participant at the durable cursor, if any."""

        if self.participant_index == len(self.participants):
            return None
        return self.participants[self.participant_index]

    @property
    def terminal(self) -> bool:
        """Return whether automatic work must no longer advance."""

        return self.stage in {FutureRollStage.COMPLETE, FutureRollStage.BLOCKED}

    def _released(self) -> RollState:
        """Keep schedule markers after completion or an explicit reset."""
        return replace(
            self,
            participants=(),
            participant_index=0,
            old_movement=0,
            new_movement=0,
            target_transfers=(),
            protection_terms={},
            replacement_filled=False,
            reference_price=None,
            occurrence_keys=(),
            stage=FutureRollStage.COMPLETE,
            roll_order_id=None,
            old_protection_order_ids=(),
            replacement_stop_order_id=None,
            replacement_take_profit_order_id=None,
            failure_reason=None,
        )

    def _order_params(self) -> dict[str, Any]:
        return {
            "roll_state_key": self.series_key,
            "roll_generation": self.generation,
            "roll_participant": self.participant_index,
        }

    def _bag_params(self) -> dict[str, Any]:
        """Keep physical attribution independent of individual exit orders."""
        params = {
            **self._order_params(),
            "old_contract": self.old_contract,
            "new_contract": self.new_contract,
        }
        owner = self._bag_owner()
        if owner is None:
            del params["roll_participant"]
            params["roll_signals"] = [
                p.encode() for p in self.participants if p.filled_quantity
            ]
        else:
            params["roll_participant"] = self.participants.index(owner)
        return params

    def _matches(self, info: OrderInfo, role: str) -> bool:
        if role == "ROLL":
            owner = self._bag_owner()
            return (
                info.role == role
                and self.roll_order_id in (None, info.orderId)
                and isinstance(info.trade.contract, ibi.Bag)
                and info.execution_model_name == self.executor_name
                and info.signal_key == (owner.signal_key if owner else None)
                and info.position_id == (owner.position_id if owner else None)
                and info.signed_total_quantity == self.net_quantity
                and all(info.params.get(k) == v for k, v in self._bag_params().items())
                and ("roll_signals" in info.params) == (owner is None)
                and ("roll_participant" in info.params) == (owner is not None)
            )
        participant = self.current_participant
        if (
            not participant
            or info.role != role
            or any(info.params.get(k) != v for k, v in self._order_params().items())
        ):
            return False
        if (
            info.signal_key != participant.signal_key
            or info.position_id != participant.position_id
        ):
            return False
        return (
            info.execution_model_name == participant.execution_model_name
            and info.trade.contract == self.new_contract
            and info.signed_total_quantity == -participant.filled_quantity
        )

    def _matches_old_exit(self, info: OrderInfo) -> bool:
        participant = self.current_participant
        terms = self.protection_terms.get(info.role)
        return bool(
            participant
            and terms
            and terms.order.orderId == info.orderId
            and info.signed_total_quantity == -participant.filled_quantity
            and info.trade.contract == self.old_contract
            and info.execution_model_name == participant.execution_model_name
            and info.signal_key == participant.signal_key
            and info.position_id == participant.position_id
            and not (
                info.fills
                or info.required_quantity
                or info.discrepancy
                or info.review_reason
            )
        )

    def _with_order(self, info: OrderInfo) -> RollState:
        """Checkpoint registration and confirmed outcomes with the order write."""
        if info.orderId in self.old_protection_order_ids:
            if info.fills:
                return replace(
                    self,
                    stage=FutureRollStage.BLOCKED,
                    failure_reason="Old exit filled during roll cancellation",
                )
            if info.trade.orderStatus.status in {
                ibi.OrderStatus.Cancelled,
                ibi.OrderStatus.ApiCancelled,
            } and self._matches_old_exit(info):
                return replace(
                    self,
                    old_protection_order_ids=tuple(
                        i for i in self.old_protection_order_ids if i != info.orderId
                    ),
                )
            return self
        if info.role == "ROLL":
            return self._with_bag(info)
        if not self._matches(info, info.role):
            return self
        if self.stage not in {
            FutureRollStage.INSTALLING_STOP,
            FutureRollStage.INSTALLING_TAKE_PROFIT,
        }:
            return self
        filled = info.trade.orderStatus.status == ibi.OrderStatus.Filled and not (
            info.discrepancy or info.review_reason or info.execution_gap()
        )
        if info.role == "STOP_LOSS" and self.replacement_stop_order_id in (
            None,
            info.orderId,
        ):
            return replace(
                self,
                replacement_stop_order_id=info.orderId,
                replacement_filled=self.replacement_filled or filled,
            )
        if info.role == "TAKE_PROFIT" and self.replacement_take_profit_order_id in (
            None,
            info.orderId,
        ):
            return replace(
                self,
                replacement_take_profit_order_id=info.orderId,
                replacement_filled=self.replacement_filled or filled,
            )
        raise ValueError("Ambiguous roll replacement")

    def _with_bag(self, info: OrderInfo) -> RollState:
        """Replace both endpoint movements without changing the exit cursor."""
        if info.params.get("roll_generation") != self.generation:
            return self
        if not self._matches(info, "ROLL"):
            raise ValueError("Inconsistent group roll order")
        old, new = roll_movements(info)
        stage = self.stage
        if stage in {FutureRollStage.PLANNED, FutureRollStage.SUBMITTING_ROLL}:
            stage = FutureRollStage.ROLL_ORDER_ACTIVE
        state = replace(
            self,
            stage=stage,
            roll_order_id=info.orderId,
            old_movement=old,
            new_movement=new,
        )
        if stage is FutureRollStage.BLOCKED:
            return state
        if (
            not state._balanced()
            or info.execution_gap()
            or info.discrepancy
            or info.review_reason
        ):
            return state
        _, price = execution_totals(info.report_trade())
        if state.reference_price is not None and price != state.reference_price:
            return replace(
                state,
                stage=FutureRollStage.BLOCKED,
                failure_reason="Conflicting roll execution price",
            )
        if state.stage is FutureRollStage.ROLL_ORDER_ACTIVE:
            return replace(
                state, stage=FutureRollStage.ROLL_FILLED, reference_price=price
            )
        return state

    def encode(self) -> dict[str, Any]:
        """Serialize the complete roll checkpoint and nested recovery records."""
        return {
            "state_key": f"roll:{self.series_key}",
            "state_type": "roll",
            "series_key": self.series_key,
            "generation": self.generation,
            "protection_terms": {
                role: terms.encode() for role, terms in self.protection_terms.items()
            },
            "mode": self.mode.value,
            "executor_name": self.executor_name,
            "old_contract": tree(self.old_contract),
            "new_contract": tree(self.new_contract),
            "participants": [participant.encode() for participant in self.participants],
            **(
                {}
                if self.stage is FutureRollStage.COMPLETE
                else {
                    "old_movement": self.old_movement,
                    "new_movement": self.new_movement,
                }
            ),
            "target_transfers": [t.encode() for t in self.target_transfers],
            "participant_index": self.participant_index,
            "occurrence_keys": list(self.occurrence_keys),
            "completed_occurrences": list(self.completed_occurrences),
            "stage": self.stage.value,
            "roll_order_id": self.roll_order_id,
            "old_protection_order_ids": list(self.old_protection_order_ids),
            "replacement_filled": self.replacement_filled,
            "replacement_stop_order_id": self.replacement_stop_order_id,
            "replacement_take_profit_order_id": (self.replacement_take_profit_order_id),
            "reference_price": self.reference_price,
            "failure_reason": self.failure_reason,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> RollState:
        """Restore group movements, refusing ambiguous unfinished older records."""
        stage = FutureRollStage(str(data["stage"]))
        if (
            stage is not FutureRollStage.COMPLETE
            and not {"old_movement", "new_movement"} <= data.keys()
        ):
            raise ValueError("Settle unfinished participant-based rolls before upgrade")
        return cls(
            old_movement=data.get("old_movement", 0),
            new_movement=data.get("new_movement", 0),
            series_key=str(data["series_key"]),
            generation=non_empty_string(data["generation"], "generation"),
            protection_terms={
                role: ProtectionTerms.decode(terms)
                for role, terms in data["protection_terms"].items()
            },
            mode=ExecutionMode(str(data["mode"])),
            executor_name=str(data["executor_name"]),
            old_contract=decode_tree(data["old_contract"]),
            new_contract=decode_tree(data["new_contract"]),
            participants=tuple(
                RollParticipant.decode(participant)
                for participant in data["participants"]
            ),
            target_transfers=tuple(
                ContractTarget.decode(t) for t in data.get("target_transfers", ())
            ),
            participant_index=int(data.get("participant_index", 0)),
            occurrence_keys=tuple(data.get("occurrence_keys", ())),
            completed_occurrences=tuple(data.get("completed_occurrences", ())),
            stage=stage,
            roll_order_id=data.get("roll_order_id"),
            old_protection_order_ids=tuple(data.get("old_protection_order_ids", ())),
            replacement_filled=data["replacement_filled"],
            replacement_stop_order_id=data.get("replacement_stop_order_id"),
            replacement_take_profit_order_id=data.get(
                "replacement_take_profit_order_id"
            ),
            reference_price=data.get("reference_price"),
            failure_reason=data.get("failure_reason"),
            created_at=decode_tree(data["created_at"]),
            updated_at=decode_tree(data["updated_at"]),
        )


class RollStore:
    """Own per-series recovery checkpoints, not roll policy or broker sequencing."""

    def __init__(self, saver: AbstractBaseSaver, writer: PersistenceWriter) -> None:
        """Share Book's ordered state persistence."""
        self._saver = saver
        self._writer = writer
        self._items: dict[str, RollState] = {}

    def _put(self, state: RollState) -> None:
        """Persist a roll checkpoint before dependent accounting changes."""
        self._writer.save(self._saver, state.encode())
        self._items[state.series_key] = state

    def _restore(self, document: Mapping[str, Any]) -> None:
        """Load a checkpoint without advancing its execution stage."""
        state = RollState.decode(document)
        self._items[state.series_key] = state

    def _clear(self, cleared_at: datetime) -> None:
        """Persist completed tombstones during an explicit account reset."""
        for state in self._items.values():
            self._put(replace(state._released(), updated_at=cleared_at))
        self._items.clear()

    def for_series(self, series_key: str) -> RollState | None:
        """Return the current persisted roll for one futures series."""

        return self._items.get(series_key)

    def all(self, *, active_only: bool = False) -> tuple[RollState, ...]:
        """Return all current series rolls, optionally excluding completed ones."""

        return tuple(
            state
            for state in self._items.values()
            if not active_only or state.stage is not FutureRollStage.COMPLETE
        )

    def for_signal(self, signal_key: str) -> RollState | None:
        """Return a non-complete roll containing one signal."""

        return next(
            (
                state
                for state in self._items.values()
                if state.stage is not FutureRollStage.COMPLETE
                and any(
                    participant.signal_key == signal_key
                    for participant in state.participants
                )
            ),
            None,
        )

    def for_contract(self, contract: ibi.Contract) -> RollState | None:
        """Return an active contract roll reserving either concrete endpoint."""
        con_id = qualified_contract(contract).conId
        return next(
            (
                state
                for state in self._items.values()
                if not state.terminal
                and state.mode is ExecutionMode.CONTRACT
                and con_id in (state.old_contract.conId, state.new_contract.conId)
            ),
            None,
        )

    def active_signal(self) -> tuple[RollState, ...]:
        """Return unfinished signal rolls with physical endpoint movements."""

        return tuple(
            state
            for state in self._items.values()
            if state.mode is ExecutionMode.SIGNAL
            and state.stage is not FutureRollStage.COMPLETE
        )
