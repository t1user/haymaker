"""Durable futures-roll records; execution policy lives outside Book."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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
from .orders import FillRecord, OrderAttribution, OrderInfo, fill_direction
from .persistence import utc_now, PersistenceWriter
from .positions import sum_quantities
from .targets import ContractTarget


def roll_endpoints(
    contract: ibi.Contract, info: OrderAttribution
) -> tuple[ibi.Contract, ibi.Contract]:
    """Verify that the declared endpoints match the actual calendar spread."""
    old, new = info.params.get("old_contract"), info.params.get("new_contract")
    if (
        info.role != "ROLL"
        or not isinstance(old, ibi.Contract)
        or not isinstance(new, ibi.Contract)
    ):
        raise ValueError("BAG requires registered roll endpoints")
    legs = contract.comboLegs
    if (
        old.conId == new.conId
        or not legs
        or len(legs) != 2
        or {(leg.conId, leg.ratio, leg.action) for leg in legs}
        != {(old.conId, 1, "SELL"), (new.conId, 1, "BUY")}
    ):
        raise ValueError("Invalid roll direction, size or combo legs")
    return old, new


def shared_signals(
    contract: ibi.Contract, info: OrderAttribution, signed_quantity: float
) -> list[dict[str, Any]]:
    """Validate detached membership even after the roll has been released."""
    members = info.params.get("roll_signals")
    if (
        not isinstance(members, list)
        or len(members) < 2
        or info.signal_key is not None
        or info.position_id is not None
        or info.contract_spec_key is not None
        or "roll_participant" in info.params
        or not isinstance(contract, ibi.Bag)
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
    if not quantity or signed_quantity != quantity:
        raise ValueError("Shared roll size or side differs from its members")
    return members


def roll_movements(
    info: OrderInfo, fills: Sequence[FillRecord] | None = None
) -> tuple[float, float]:
    """Validate all executions and use legs only in the absence of a BAG fill."""
    old, new = roll_endpoints(info.trade.contract, info)
    quantity = info.signed_total_quantity
    aggregate = old_leg = new_leg = 0.0
    if fills is None:
        fills = info.fills
    for record in fills:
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
    if aggregate:
        return -aggregate, aggregate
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
    RESTORING = "RESTORING"
    CONFIRMING = "CONFIRMING"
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
    """One old exit's identity, accounted baseline and replacement inputs."""

    order_id: int
    executed_quantity: float
    options: Mapping[str, Any]
    params: Mapping[str, Any]

    @staticmethod
    def order_options(order: ibi.Order) -> dict[str, Any]:
        """Retain local exit instructions without identity or transmission fields."""
        options = ibi.util.dataclassNonDefaults(order)
        for key in (
            "orderId",
            "permId",
            "clientId",
            "orderRef",
            "parentId",
            "parentPermId",
            "ocaGroup",
            "transmit",
            "softDollarTier",
            "filledQuantity",
        ):
            options.pop(key, None)
        return options

    @classmethod
    def capture(cls, info: OrderInfo) -> ProtectionTerms:
        params = dict(info.params)
        local = params.pop("exit_options", None)
        order = info.trade.order
        # Older orders have no saved placement inputs. Use only what is
        # available. The wrapper can refresh the type and working prices.
        options = dict(local) if local is not None else cls.order_options(order)
        options.update(
            orderType=order.orderType, totalQuantity=abs(info.signed_working_quantity)
        )
        if (
            order.orderType == "FIX PEGGED"
            and order.adjustedTrailingAmount != ibi.util.UNSET_DOUBLE
        ):
            options.setdefault("adjustedTrailingAmount", order.adjustedTrailingAmount)
        for name in ("auxPrice", "lmtPrice", "trailStopPrice"):
            price = getattr(order, name)
            if price != ibi.util.UNSET_DOUBLE:
                options[name] = price
        return cls(info.orderId, info.executed_quantity, options, params)

    def encode(self) -> dict[str, Any]:
        return {
            "order_id": self.order_id,
            "executed_quantity": self.executed_quantity,
            "options": tree(dict(self.options)),
            "params": tree(dict(self.params)),
        }

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> ProtectionTerms:
        params = decode_tree(data["params"])
        if "order" in data:
            # Previous checkpoints admitted only unfilled exits.
            order = decode_tree(data["order"])
            return cls(order.orderId, 0, cls.order_options(order), params)
        return cls(
            data["order_id"],
            finite_number(data["executed_quantity"], "executed_quantity"),
            decode_tree(data["options"]),
            params,
        )


@dataclass(frozen=True)
class RollBrackets:
    """Track one frozen participant's original exits and subsequent orders."""

    participant: RollParticipant
    generation: str
    terms: Mapping[str, ProtectionTerms]
    pending: tuple[int, ...]
    oca_group: str = field(default_factory=lambda: str(uuid4()))
    replacements: Mapping[str, int] = field(default_factory=dict)
    transferred: bool = False
    restoring: bool = False

    def __post_init__(self) -> None:
        ids = self.order_ids()
        if (
            not self.participant.signal_key
            or not self.participant.position_id
            or not self.oca_group
            or not self.generation
            or not set(self.terms) <= {"STOP_LOSS", "TAKE_PROFIT"}
            or not set(self.replacements) <= self.terms.keys()
            or len(ids) != len(self.terms) + len(self.replacements)
            or any(type(i) is not int or i <= 0 for i in ids)
            or len(set(self.pending)) != len(self.pending)
            or not set(self.pending) <= {t.order_id for t in self.terms.values()}
            or any(type(v) is not bool for v in (self.transferred, self.restoring))
            or self.transferred
            and self.restoring
            or not self.participant.filled_quantity
            and (self.transferred or self.restoring or not self.terms)
            or self.replacements
            and not (self.transferred or self.restoring)
        ):
            raise ValueError("Invalid signal roll bracket checkpoint")

    def order_ids(self) -> set[int]:
        return {t.order_id for t in self.terms.values()} | set(
            self.replacements.values()
        )

    def encode(self) -> dict[str, Any]:
        return dict(
            participant=self.participant.encode(),
            generation=self.generation,
            terms={role: t.encode() for role, t in self.terms.items()},
            pending=list(self.pending),
            oca_group=self.oca_group,
            replacements=dict(self.replacements),
            transferred=self.transferred,
            restoring=self.restoring,
        )

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> RollBrackets:
        if (
            not {
                "generation",
                "oca_group",
                "transferred",
                "restoring",
                "replacements",
                "pending",
                "participant",
                "terms",
            }
            <= data.keys()
        ):
            raise ValueError(
                "Review unfinished signal roll: incomplete bracket checkpoint"
            )
        return cls(
            **{
                **{k: v for k, v in data.items() if k != "filled"},
                "participant": RollParticipant.decode(data["participant"]),
                "terms": {
                    role: ProtectionTerms.decode(t) for role, t in data["terms"].items()
                },
                "pending": tuple(data["pending"]),
            }
        )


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
        brackets: Captured exits and registration progress by signal.
        target_transfers: Idempotent concrete target snapshots for contract rolls.
        occurrence_keys: Schedule markers to record upon successful completion.
        completed_occurrences: Previously completed schedule markers retained
            when the next operation replaces this series' current record.
        participant_index: Durable cursor for serial participant processing.
        stage: Last durably accepted roll stage.
        roll_order_id: Current BAG order id, when one is active or filled.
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
    brackets: Mapping[str, RollBrackets] = field(default_factory=dict)
    target_transfers: Sequence[ContractTarget] = ()
    occurrence_keys: Sequence[str] = ()
    completed_occurrences: Sequence[str] = ()
    participant_index: int = 0
    stage: FutureRollStage = FutureRollStage.PLANNED
    roll_order_id: int | None = None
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
        seen: set[int] = set()
        for key, exits in self.brackets.items():
            if (
                key != exits.participant.signal_key
                or exits.participant not in participants
                or exits.generation != self.generation
                or seen & exits.order_ids()
            ):
                raise ValueError("Signal roll bracket ownership conflict")
            seen.update(exits.order_ids())
        if self.roll_order_id is not None and (
            type(self.roll_order_id) is not int
            or self.roll_order_id <= 0
            or self.roll_order_id in seen
        ):
            raise ValueError("Invalid roll_order_id")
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

    def _cancelled(self) -> bool:
        # A participant closed while waiting may still have exits to cancel.
        return all(
            not p.filled_quantity or p.signal_key in self.brackets
            for p in self.participants
        ) and not any(item.pending for item in self.brackets.values())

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
            brackets={},
            reference_price=None,
            occurrence_keys=(),
            stage=FutureRollStage.COMPLETE,
            roll_order_id=None,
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
        exits = self.brackets.get(info.signal_key or "")
        if not exits or role not in exits.terms:
            return False
        member = exits.participant
        return (
            info.role == role
            and info.position_id == member.position_id
            and info.execution_model_name == member.execution_model_name
            and info.trade.contract
            == (self.old_contract if exits.restoring else self.new_contract)
            and info.signed_total_quantity == -member.filled_quantity
            and info.params.get("roll_generation") == self.generation
            and info.params.get("roll_state_key") == self.series_key
            and info.params.get("roll_participant") == self.participants.index(member)
            and info.trade.order.ocaGroup in ("", exits.oca_group)
        )

    @property
    def _current_exits(self) -> RollBrackets:
        member = self.current_participant
        if not member or not member.signal_key:
            raise ValueError("Missing signal participant")
        return self.brackets[member.signal_key]

    def _with_exits(self, exits: RollBrackets) -> RollState:
        return replace(
            self, brackets={**self.brackets, exits.participant.signal_key or "": exits}
        )

    def _matches_old_exit(self, info: OrderInfo) -> bool:
        exits = self.brackets.get(info.signal_key or "")
        if not exits or info.role not in exits.terms:
            return False
        member = exits.participant
        term = exits.terms[info.role]
        return (
            term.order_id == info.orderId
            and info.trade.contract == self.old_contract
            and info.execution_model_name == member.execution_model_name
            and info.position_id == member.position_id
            and info.executed_quantity == term.executed_quantity
            and (
                not member.filled_quantity
                or info.terminal
                or (
                    info.trade.order.action == term.options["action"]
                    and info.working_size
                    == sum_quantities(
                        (abs(member.filled_quantity), term.executed_quantity)
                    )
                )
            )
            and not (info.discrepancy or info.review_reason or info.execution_gap())
        )

    def _with_order(self, info: OrderInfo) -> RollState:
        """Checkpoint registration and confirmed outcomes with the order write."""
        if info.role == "ROLL":
            return self._with_bag(info)
        exits = self.brackets.get(info.signal_key or "")
        if not exits:
            return self
        term = exits.terms.get(info.role)
        if term and term.order_id == info.orderId:
            if not self._matches_old_exit(info):
                return replace(
                    self,
                    stage=FutureRollStage.BLOCKED,
                    failure_reason=(
                        "Old exit filled during roll cancellation"
                        if info.executed_quantity != term.executed_quantity
                        else "Old exit evidence conflict"
                    ),
                )
            if info.cancelled:
                return self._with_exits(
                    replace(
                        exits,
                        pending=tuple(i for i in exits.pending if i != info.orderId),
                    )
                )
            return self
        if not self._matches(info, info.role):
            return self
        if exits.replacements.get(info.role, info.orderId) != info.orderId:
            raise ValueError("Ambiguous roll replacement")
        if info.role in exits.replacements:
            return self
        return self._with_exits(
            replace(exits, replacements={**exits.replacements, info.role: info.orderId})
        )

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
        if not state._balanced() or info.unsettled:
            return state
        _, price = info.execution_totals()
        if price is None:
            return state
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
            "brackets": [item.encode() for item in self.brackets.values()],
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
            "reference_price": self.reference_price,
            "failure_reason": self.failure_reason,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> RollState:
        """Restore group movements, refusing ambiguous unfinished older records."""
        if data["stage"] in {"INSTALLING_STOP", "INSTALLING_TAKE_PROFIT"}:
            raise ValueError(
                "Review unfinished signal roll before upgrade: unknown bracket submission phase"
            )
        stage = FutureRollStage(str(data["stage"]))
        if (
            stage is not FutureRollStage.COMPLETE
            and not {"old_movement", "new_movement"} <= data.keys()
        ):
            raise ValueError("Settle unfinished participant-based rolls before upgrade")
        if (
            stage is not FutureRollStage.COMPLETE
            and data["mode"] == ExecutionMode.SIGNAL
            and "brackets" not in data
        ):
            raise ValueError(
                "Review unfinished signal roll before upgrade: participant brackets missing"
            )
        records = [RollBrackets.decode(item) for item in data.get("brackets", ())]
        brackets = {item.participant.signal_key or "": item for item in records}
        if (
            data["mode"] == ExecutionMode.SIGNAL
            and stage
            in {
                FutureRollStage.CANCELLING_PROTECTION,
                FutureRollStage.SUBMITTING_ROLL,
                FutureRollStage.ROLL_ORDER_ACTIVE,
                FutureRollStage.ROLL_FILLED,
                FutureRollStage.CONFIRMING,
                FutureRollStage.RESTORING,
            }
            and any(
                p["filled_quantity"] and p["signal_key"] not in brackets
                for p in data["participants"]
            )
        ):
            raise ValueError(
                "Review unfinished signal roll: incomplete participant brackets"
            )
        if len(brackets) != len(records):
            raise ValueError("Duplicate signal roll bracket checkpoint")
        return cls(
            old_movement=data.get("old_movement", 0),
            new_movement=data.get("new_movement", 0),
            series_key=str(data["series_key"]),
            generation=non_empty_string(data["generation"], "generation"),
            brackets=brackets,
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
                if state.stage is not FutureRollStage.COMPLETE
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
