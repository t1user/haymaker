"""Focused futures-roll discovery, execution, and recovery tests."""

from __future__ import annotations
from runtime_helpers import replace_signal_state
from runtime_helpers import signal_execution_state
from test_book import order_info, shared_bag

from dataclasses import replace
from datetime import datetime, timezone, timedelta
from types import SimpleNamespace
from typing import Any

import ib_insync as ibi
import pytest

from haymaker.components.execution._roll_brackets import (
    _replacement_order,
    _same_terms,
    _check_group,
    _expected_order,
)
from haymaker.enums import ExecutionMode
from haymaker.book.rolls import ProtectionTerms, RollBrackets
from haymaker.book import (
    Book,
    FutureRollStage,
    OrderInfo,
    RollParticipant,
    RollState,
    SignalPosition,
    ContractTarget,
)
from haymaker.components import (
    SignalFutureRollExecutor,
    ContractFutureRollExecutor,
    FutureRollExecutor,
    FutureRollPolicy,
    PastToActiveRollPolicy,
    RollDecision,
    RollHolding,
    StandardOrderRole,
)
from haymaker.controller.future_roller import FutureRoller
from haymaker.contract_selector import FutureSelector


def future(con_id: int, local_symbol: str) -> ibi.Future:
    """Build one qualified natural-gas Future for roll tests."""

    return ibi.Future(
        conId=con_id,
        symbol="NG",
        exchange="NYMEX",
        currency="USD",
        multiplier="10000",
        localSymbol=local_symbol,
    )


class FakeRegistry:
    """Expose explicit series ownership and ACTIVE/NEXT selection."""

    def __init__(
        self,
        old: ibi.Future,
        active: ibi.Future,
        next_contract: ibi.Future,
    ) -> None:
        self._contracts = {contract.conId for contract in (old, active, next_contract)}
        self.active = active
        self.next_contract = next_contract
        self.chain = list({c.conId: c for c in (old, active, next_contract)}.values())
        for contract, offset in ((old, -30), (active, 30), (next_contract, 90)):
            contract.lastTradeDateOrContractMonth = (
                datetime.now(timezone.utc) + timedelta(days=offset)
            ).strftime("%Y%m%d")

    def selector_for_series(self, series_key: str) -> FutureSelector:
        """Expose a real date-aware chain without replacing qualified objects."""
        return FutureSelector.from_contracts(self.chain)

    def series_key(self, contract: ibi.Future) -> str:
        """Return the registered series for known concrete expiries."""

        if contract.conId not in self._contracts:
            raise KeyError(contract.conId)
        return "ng-series"

    def active_for_series(self, series_key: str) -> ibi.Future:
        """Return the selected ACTIVE expiry."""

        assert series_key == "ng-series"
        return self.active

    def current_for_series(self, series_key: str) -> tuple[ibi.Future, ibi.Future]:
        """Return the accepted ACTIVE/NEXT expiry pair."""

        assert series_key == "ng-series"
        return self.active, self.next_contract

    def get_details(self, contract: ibi.Contract) -> SimpleNamespace:
        return SimpleNamespace(is_open=lambda: True, minTick=0.25)


class FakeTrader:
    """Return the test's authoritative broker quantity by conId."""

    def __init__(self, positions: dict[int, float]) -> None:
        self.positions = positions

    def position_for_contract(self, contract: ibi.Contract) -> float:
        """Return one concrete broker position."""

        return self.positions.get(contract.conId, 0.0)


class FakeController:
    """Exercise roll decisions with immediate outcomes and synchronous callbacks."""

    def __init__(
        self,
        book,
        registry: FakeRegistry,
        positions: dict[int, float],
        mode: ExecutionMode = ExecutionMode.CONTRACT,
    ):
        self.execution_mode = mode
        self.book = book
        self.contract_registry = registry
        self.trader = FakeTrader(positions)
        self.future_roll_policies: dict[str, bool] = {}
        self.ib = SimpleNamespace(
            openTrades=lambda: [t for t in self.trades if not t.isDone()]
        )
        self.trades: list[ibi.Trade] = []
        self.cancelled: list[ibi.Trade] = []
        self.broker_ready = True
        self.broker_generation = 0
        self.broker_request_timeout = 10
        self.reset = self.nuke = self.zero = False
        self.roll_discovery_pending = False
        self.sync_requested = False

    def restore_book(self, book: Book) -> None:
        """Rebind open broker Trades as Controller does before roll recovery."""
        self.book = book
        for trade in self.ib.openTrades():
            assert book.rebind_trade(trade, during_sync=True) is None

    def sync_interrupted(self):
        return None if self.broker_ready else "suspended"

    def suspend_broker_work(self) -> None:
        self.broker_generation += 1
        self.broker_ready = False

    def verify_roll_positions(self, state, confirmed):
        confirmed(state)

    def execution_changed(self) -> None:
        pass

    def request_reconciliation(self) -> None:
        self.sync_requested = True

    def request_position_sync(self) -> None:
        self.roll_discovery_pending = True
        self.sync_requested = True

    def trade(
        self,
        contract: ibi.Contract,
        order: ibi.Order,
        *,
        role: str,
        execution_model_name: str,
        signal_key: str | None = None,
        position_id: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> ibi.Trade:
        """Create an active Trade and persist its complete attribution."""

        order.orderId = len(self.trades) + 100
        order.permId = order.orderId + 1000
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
        self.book.save_order(
            OrderInfo(
                trade=trade,
                role=role,
                submitted_at=datetime.now(timezone.utc),
                execution_model_name=execution_model_name,
                signal_key=signal_key,
                position_id=position_id,
                params=params or {},
            )
        )
        return trade

    def bind_adjustment(self, trade, owner, callback):
        def completed(trade):
            info = self.book.orders.by_id(trade.order.orderId)
            if info is None or not info.unsettled:
                callback()

        if trade.isDone():
            completed(trade)
        else:
            self.book.bind_order_events(trade, owner, statusEvent=completed)

    def cancel(self, trade: ibi.Trade) -> ibi.Trade:
        """Complete the cancellation inside this policy test."""

        self.cancelled.append(trade)
        trade.orderStatus.status = ibi.OrderStatus.Cancelled
        # Keep the order resident while both test callbacks inspect it.
        with self.book._writer.operation():
            self.book.rebind_trade(trade)
            trade.statusEvent.emit(trade)
            trade.cancelledEvent.emit(trade)
        return trade


def make_controller(
    book,
    old: ibi.Future,
    active: ibi.Future,
    next_: ibi.Future,
    *,
    mode: ExecutionMode = ExecutionMode.CONTRACT,
):
    """Build the narrow Controller surface used by the new FutureRoller."""

    return FakeController(
        book,
        FakeRegistry(old, active, next_),
        {c.conId: book.positions.filled_quantity(c) for c in (old, active, next_)},
        mode,
    )


def execution_fill(
    trade: ibi.Trade,
    quantity: float,
    exec_id: str,
) -> ibi.Fill:
    """Build one normalized execution for a concrete or combo order."""

    return ibi.Fill(
        contract=trade.contract,
        execution=ibi.Execution(
            execId=exec_id,
            orderId=trade.order.orderId,
            permId=trade.order.permId,
            side="BOT" if trade.order.action == "BUY" else "SLD",
            shares=quantity,
            price=1.25,
            time=datetime.now(timezone.utc),
        ),
        commissionReport=ibi.CommissionReport(execId=exec_id),
        time=datetime.now(timezone.utc),
    )


def apply_fill(book, trade: ibi.Trade, quantity: float, exec_id: str) -> None:
    """Persist one Fill and emit completion only after total quantity fills."""

    fill = execution_fill(trade, quantity, exec_id)
    trade.fills.append(fill)
    trade.orderStatus.filled += quantity
    trade.orderStatus.remaining = max(
        trade.order.totalQuantity - trade.orderStatus.filled,
        0,
    )
    if trade.orderStatus.remaining == 0:
        trade.orderStatus.status = ibi.OrderStatus.Filled
        trade.orderStatus.avgFillPrice = fill.execution.price
    # Deliver the fee after Trade listeners, as in the live callback sequence.
    report = fill.commissionReport
    fill = fill._replace(commissionReport=ibi.CommissionReport())
    trade.fills[-1] = fill
    book.apply_fill(trade, fill)
    trade.statusEvent.emit(trade)
    if trade.orderStatus.status == ibi.OrderStatus.Filled:
        trade.filledEvent.emit(trade)
    book.update_commission(trade, fill, report)


def test_cached_roll_mismatch_requests_reconciliation_without_blocking(book):
    """A transient cache difference never becomes durable blocked discovery."""
    old, active, next_ = future(1, "old"), future(2, "active"), future(3, "next")
    persist_contract_position(book, old)
    controller = make_controller(book, old, active, next_)
    controller.trader.positions.clear()
    roller = FutureRoller(controller)
    roller.register_executor()
    roller.roll()
    assert controller.sync_requested
    assert controller.broker_ready and controller.broker_generation == 0
    assert book.rolls.all() == ()
    assert controller.trades == []


def persist_contract_position(
    book,
    contract: ibi.Future,
    *,
    quantity: float = 2,
) -> None:
    """Create contract_execution ContractTarget plus authoritative completed Fill evidence."""

    book.update_target(
        ContractTarget(
            execution_model_name="serial",
            contract=contract,
            target_quantity=quantity,
            target_created_at=datetime.now(timezone.utc),
        )
    )
    order = ibi.MarketOrder(
        "BUY" if quantity > 0 else "SELL",
        abs(quantity),
        orderId=contract.conId,
    )
    order.permId = order.orderId + 1000
    trade = ibi.Trade(
        contract=contract,
        order=order,
        orderStatus=ibi.OrderStatus(
            orderId=order.orderId,
            status=ibi.OrderStatus.Submitted,
            remaining=abs(quantity),
        ),
    )
    book.save_order(
        OrderInfo(
            trade=trade,
            role=StandardOrderRole.TARGET_ADJUSTMENT,
            submitted_at=datetime.now(timezone.utc),
            execution_model_name="serial",
        )
    )
    apply_fill(book, trade, abs(quantity), f"entry-{contract.conId}")


def persist_bracket_position(
    book,
    contract: ibi.Future,
    *,
    signal_key: str = "alpha",
    quantity: float = 1,
    with_stop: bool = True,
) -> ibi.Trade | None:
    """Create a signal execution position and optional active critical stop."""

    book._update_signal_state(
        signal_execution_state(
            signal_key=signal_key,
            execution_model_name=f"{signal_key}-brackets",
            contract=contract,
            filled_quantity=quantity,
            target_quantity=quantity,
            target_created_at=datetime.now(timezone.utc),
            position_id=f"{signal_key}-position",
            blocked_direction=1 if quantity > 0 else -1,
            protection_inputs={"atr": 0.25},
        )
    )
    if not with_stop:
        return None
    order = ibi.StopOrder(
        "SELL" if quantity > 0 else "BUY",
        abs(quantity),
        stopPrice=2.5,
        orderId=20 + len(book.orders.query()),
    )
    order.permId = order.orderId + 1000
    order.ocaGroup = "old-oca"
    order.ocaType = 1
    trade = ibi.Trade(
        contract=contract,
        order=order,
        orderStatus=ibi.OrderStatus(
            orderId=order.orderId,
            status=ibi.OrderStatus.Submitted,
            remaining=abs(quantity),
        ),
    )
    book.save_order(
        OrderInfo(
            trade=trade,
            role=StandardOrderRole.STOP_LOSS,
            submitted_at=datetime.now(timezone.utc),
            execution_model_name=f"{signal_key}-brackets",
            signal_key=signal_key,
            position_id=f"{signal_key}-position",
            params={"atr": 0.25},
        )
    )
    return trade


def test_contract_roll_moves_fill_evidence_and_target_contract(book):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    next_ = future(3, "NGV26")
    persist_contract_position(book, old)
    controller = make_controller(book, old, active, next_)
    roller = FutureRoller(controller)
    roller.register_executor(
        ContractFutureRollExecutor(name="contract_execution-roll"),
    )

    roller.roll()

    roll_trade = controller.trades[-1]
    info = book.orders.by_id(roll_trade.order.orderId)
    assert isinstance(roll_trade.contract, ibi.Bag)
    assert roll_trade.order.action == "BUY"
    assert roll_trade.order.totalQuantity == 2
    assert info.role == StandardOrderRole.ROLL
    assert info.signal_key is None
    assert info.execution_model_name == "contract_execution-roll"
    assert book.rolls.for_series("ng-series").stage is FutureRollStage.ROLL_ORDER_ACTIVE

    apply_fill(book, roll_trade, 2, "contract_execution-roll-fill")

    assert book.positions.filled_quantity(old) == 0
    assert book.positions.filled_quantity(active) == 2
    assert book.targets.for_contract(active).contract is active
    assert book.rolls.for_series("ng-series").stage is FutureRollStage.COMPLETE


def test_pending_bracket_allocation_is_rebuilt_for_all_signals(book):
    """Refresh all holdings before choosing the signed order quantity."""
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_bracket_position(book, old, signal_key="alpha", quantity=2)
    persist_bracket_position(book, old, signal_key="beta", quantity=-1)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    roller = FutureRoller(controller)
    executor = roller.register_executor()
    state = executor.create_state("ng-series", old, active, executor.holdings())
    book.update_roll(state)
    book._update_signal_state(
        replace_signal_state(
            book.positions._for_signal("beta"), filled_quantity=0, position_id=None
        )
    )
    refreshed = executor._refresh_pending(state)
    assert refreshed.net_quantity == 2
    assert [(p.signal_key, p.filled_quantity) for p in refreshed.participants] == [
        ("alpha", 2),
        ("beta", 0),
    ]
    assert RollState.decode(refreshed.encode()) == refreshed


def test_offsetting_group_cannot_renet_after_first_transfer(book):
    """Do not turn the second half of a net-zero logical roll into a real BAG."""
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_bracket_position(book, active, signal_key="alpha", quantity=1)
    persist_bracket_position(book, old, signal_key="beta", quantity=-1)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    executor = FutureRoller(controller).register_executor()
    state = RollState(
        series_key="ng-series",
        mode=ExecutionMode.SIGNAL,
        executor_name=executor.name,
        old_contract=old,
        new_contract=active,
        participant_index=1,
        reference_price=1.25,
        stage=FutureRollStage.ROLL_FILLED,
        participants=(
            RollParticipant(
                signal_key="alpha",
                position_id="alpha-position",
                execution_model_name="alpha-brackets",
                filled_quantity=1,
            ),
            RollParticipant(
                signal_key="beta",
                position_id="beta-position",
                execution_model_name="beta-brackets",
                filled_quantity=-1,
            ),
        ),
    )
    book.update_roll(state)
    book._update_signal_state(
        replace_signal_state(book.positions._for_signal("beta"), filled_quantity=-2)
    )
    executor.recover(state)
    assert book.rolls.for_series("ng-series").stage is FutureRollStage.BLOCKED
    assert not controller.trades


def test_default_policy_retains_every_eligible_expiry(book):
    """The third expiry is not stale merely because it is neither ACTIVE nor NEXT."""
    old, active, next_, later = [future(i, f"NG{i}") for i in range(1, 5)]
    registry = FakeRegistry(old, active, next_)
    later.lastTradeDateOrContractMonth = (
        datetime.now(timezone.utc) + timedelta(days=180)
    ).strftime("%Y%m%d")
    registry.chain.append(later)
    registry._contracts.add(later.conId)
    for contract in (active, next_, later):
        persist_contract_position(book, contract)
    controller = FakeController(book, registry, {})
    roller = FutureRoller(controller)
    roller.register_executor()
    roller.roll()
    assert controller.trades == []
    assert book.rolls.all() == ()


class FixedSuccessorPolicy(FutureRollPolicy):
    """Keep a fixed schedule condition true to exercise occurrence deduplication."""

    def plan(self, holding, selector, *, now):
        chain = [wrapper.contract for wrapper in selector.all_contracts]
        index = next(
            i for i, c in enumerate(chain) if c.conId == holding.contract.conId
        )
        return RollDecision(destination=chain[index + 1], occurrence="fixed-schedule")


def test_fixed_schedule_does_not_cascade_after_completion_or_recovery(book):
    """A fresh coordinator honors Book's completed occurrence, not old callbacks."""
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_contract_position(book, active)
    controller = make_controller(book, old, active, next_)
    controller.trader.positions[active.conId] = 2
    roller = FutureRoller(controller)
    roller.register_executor()
    roller.register_policy(FixedSuccessorPolicy(), model_name="serial")
    roller.roll()
    state = book.rolls.for_series("ng-series")
    assert state.old_contract == active
    assert state.new_contract == next_
    # A successor beyond NEXT lets the repeated condition propose another roll.
    later = future(4, "NG4")
    later.lastTradeDateOrContractMonth = (
        datetime.now(timezone.utc) + timedelta(days=180)
    ).strftime("%Y%m%d")
    controller.contract_registry.chain.append(later)
    controller.contract_registry._contracts.add(4)
    apply_fill(book, controller.trades[-1], 2, "scheduled-fill")
    completed = book.rolls.for_series("ng-series")
    assert len(completed.completed_occurrences) == 2
    assert RollState.decode(completed.encode()) == completed
    fresh = FutureRoller(controller)
    fresh.register_executor()
    fresh.register_policy(FixedSuccessorPolicy(), model_name="serial")
    fresh.roll()
    assert len(controller.trades) == 1


def test_custom_check_refreshes_selector_date_without_mutating_graph(book):
    """Custom early checks use their time, not the last workload start date."""
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    registry = FakeRegistry(old, active, next_)
    selector = registry.selector_for_series("ng-series")
    holding = RollHolding(
        contract=active, filled_quantity=1, execution_model_name="serial"
    )
    policy = PastToActiveRollPolicy()
    now = datetime.now(timezone.utc)
    assert policy.plan(holding, selector, now=now) is None
    future_time = now + timedelta(days=45)
    refreshed = replace(selector, today=future_time.replace(tzinfo=None))
    assert policy.plan(holding, refreshed, now=future_time).destination == next_
    assert selector.active_contract == active


@pytest.mark.parametrize("result", ["invalid", "same", "unknown"])
def test_invalid_policy_plan_has_no_broker_or_state_side_effect(book, result):
    """Bad endpoints fail before new roll state or orders are created."""
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_contract_position(book, old)
    controller = make_controller(book, old, active, next_)
    roller = FutureRoller(controller)
    roller.register_executor()

    class BadPolicy(FutureRollPolicy):
        """Return one deliberately invalid user decision."""

        def plan(self, holding, selector, *, now):
            if result == "invalid":
                return "not a RollDecision"
            return RollDecision(
                destination=old if result == "same" else future(99, "NG99")
            )

    roller.register_policy(BadPolicy(), model_name="serial")
    with pytest.raises((TypeError, ValueError, KeyError)):
        roller.roll()
    assert not controller.trades
    assert not book.rolls.all()


def test_contract_roll_waits_for_active_target_adjustment(book):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    next_ = future(3, "NGV26")
    persist_contract_position(book, old)
    controller = make_controller(book, old, active, next_)
    active_adjustment = controller.trade(
        old,
        ibi.MarketOrder("BUY", 1),
        role=StandardOrderRole.TARGET_ADJUSTMENT,
        execution_model_name="serial",
    )
    roller = FutureRoller(controller)
    roller.register_executor()

    roller.roll()

    assert (
        book.rolls.for_series("ng-series").stage
        is FutureRollStage.WAITING_FOR_ACTIVE_WORK
    )
    assert len(controller.trades) == 1

    controller.cancel(active_adjustment)

    assert len(controller.trades) == 2
    assert book.orders.by_id(controller.trades[-1].order.orderId).role == "ROLL"


async def test_contract_execution_transfer_recovery_after_owner_write(
    book, monkeypatch, order_saver, state_saver
):
    """A crash between absolute writes cannot add to the destination twice."""
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_contract_position(book, old)
    persist_contract_position(book, active, quantity=3)
    controller = make_controller(book, old, active, next_)
    roller = FutureRoller(controller)
    executor = roller.register_executor()
    roller.roll()
    trade = controller.trades[-1]
    apply_fill(book, trade, 2, "transfer-crash")
    controller.suspend_broker_work()
    state = book.rolls.for_series("ng-series")
    assert state.stage is FutureRollStage.ROLL_FILLED
    original = state_saver.replace_book

    def interrupted(document, expected):
        if document["state_key"] == "roll:ng-series":
            raise RuntimeError("simulated process interruption")
        original(document, expected)

    monkeypatch.setattr(state_saver, "replace_book", interrupted)
    with pytest.raises(RuntimeError, match="simulated"):
        executor.advance(state)
    assert "pending_write_targets" in state_saver.store["state"]
    monkeypatch.setattr(state_saver, "replace_book", original)
    fresh = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    assert fresh.targets.for_contract(old).target_quantity == 0
    assert fresh.targets.for_contract(active).target_quantity == 5
    assert fresh.rolls.for_series("ng-series").stage is FutureRollStage.COMPLETE
    assert not FutureRoller(make_controller(fresh, old, active, next_)).recover()


def test_partial_signal_roll_fill_projects_both_concrete_positions(book, monkeypatch):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    next_ = future(3, "NGV26")
    persist_bracket_position(book, old, quantity=2)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    roller = FutureRoller(controller)
    roller.register_executor()

    roller.roll()
    roll_trade = controller.trades[-1]
    apply_fill(book, roll_trade, 1, "partial-roll")

    def no_query_reconstruction(*args):
        """Read confirmed movements directly from the unfinished roll."""
        raise AssertionError("position query reconstructed roll fills")

    monkeypatch.setattr(book.orders, "query", no_query_reconstruction)
    assert book.positions.filled_quantity(old) == 1
    assert book.positions.filled_quantity(active) == 1
    assert book.positions._for_signal("alpha").contract == old
    assert book.rolls.for_series("ng-series").stage is FutureRollStage.ROLL_ORDER_ACTIVE


def test_signal_roll_projection_ignores_intermediate_logical_contract_moves(book):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    created_at = datetime.now(timezone.utc)
    for signal_key, quantity in (("long-a", 1), ("long-b", 1), ("short", -1)):
        book._update_signal_state(
            signal_execution_state(
                signal_key=signal_key,
                execution_model_name="brackets",
                contract=active,
                filled_quantity=quantity,
                target_quantity=quantity,
                target_created_at=created_at,
                position_id=f"{signal_key}-position",
            )
        )
    state = book.update_roll(
        RollState(
            series_key="ng-series",
            mode=ExecutionMode.SIGNAL,
            executor_name="signal-roll",
            old_contract=old,
            new_contract=active,
            participants=tuple(
                RollParticipant(
                    execution_model_name="brackets",
                    signal_key=signal_key,
                    filled_quantity=quantity,
                    position_id=f"{signal_key}-position",
                )
                for signal_key, quantity in (
                    ("long-a", 1),
                    ("long-b", 1),
                    ("short", -1),
                )
            ),
            stage=FutureRollStage.ROLL_FILLED,
            old_movement=-1,
            new_movement=1,
            reference_price=1.25,
            created_at=created_at,
            updated_at=created_at,
        )
    )
    assert book.positions.filled_quantity(old) == 0
    assert book.positions.filled_quantity(active) == 1
    assert book.positions.by_contract() == {active: 1}


def test_signal_roll_reinstalls_stop_before_completion(book):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    next_ = future(3, "NGV26")
    old_stop = persist_bracket_position(book, old)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    roller = FutureRoller(controller)
    roller.register_executor(
        SignalFutureRollExecutor(name="signal-roll"),
    )

    roller.roll()
    roll_trade = controller.trades[-1]
    apply_fill(book, roll_trade, 1, "signal-roll-fill")

    state = book.positions._for_signal("alpha")
    assert state.contract is active
    assert state.filled_quantity == 1
    assert state.position_id == "alpha-position"
    assert old_stop in controller.cancelled
    replacement_stops = book.orders.active(
        signal_key="alpha",
        contract=active,
        role=StandardOrderRole.STOP_LOSS,
    )
    assert len(replacement_stops) == 1
    assert replacement_stops[0].position_id == "alpha-position"
    assert book.rolls.for_series("ng-series").stage is FutureRollStage.COMPLETE


def test_signal_roll_recovers_protection_cancellation_stage(book):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    next_ = future(3, "NGV26")
    old_stop = persist_bracket_position(book, old)
    persist_bracket_position(book, old, signal_key="beta", quantity=-1, with_stop=False)
    created_at = datetime.now(timezone.utc)
    book.update_roll(
        RollState(
            series_key="ng-series",
            mode=ExecutionMode.SIGNAL,
            executor_name="signal-roll",
            old_contract=old,
            new_contract=active,
            participants=(
                RollParticipant(
                    execution_model_name="alpha-brackets",
                    signal_key="alpha",
                    filled_quantity=1,
                    position_id="alpha-position",
                ),
                RollParticipant(
                    execution_model_name="beta-brackets",
                    signal_key="beta",
                    position_id="beta-position",
                    filled_quantity=-1,
                ),
            ),
            stage=FutureRollStage.CANCELLING_PROTECTION,
            generation="generation",
            brackets={
                "beta": RollBrackets(
                    RollParticipant(
                        execution_model_name="beta-brackets",
                        signal_key="beta",
                        position_id="beta-position",
                        filled_quantity=-1,
                    ),
                    "generation",
                    {},
                    (),
                ),
                "alpha": RollBrackets(
                    RollParticipant(
                        execution_model_name="alpha-brackets",
                        signal_key="alpha",
                        filled_quantity=1,
                        position_id="alpha-position",
                    ),
                    "generation",
                    {
                        "STOP_LOSS": ProtectionTerms.capture(
                            book.orders.by_id(old_stop.order.orderId)
                        )
                    },
                    (old_stop.order.orderId,),
                ),
            },
            reference_price=1.25,
            created_at=created_at,
            updated_at=created_at,
        )
    )
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    roller = FutureRoller(controller)
    roller.register_executor(
        SignalFutureRollExecutor(name="signal-roll"),
    )

    assert roller.recover()

    assert old_stop in controller.cancelled
    assert book.rolls.for_series("ng-series").stage is FutureRollStage.COMPLETE
    replacement = book.orders.active(
        signal_key="alpha",
        contract=active,
        role=StandardOrderRole.STOP_LOSS,
    )
    assert len(replacement) == 1


def test_signal_roll_blocks_if_normalized_fill_evidence_is_missing(book):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    persist_bracket_position(book, old)
    created_at = datetime.now(timezone.utc)
    book.update_roll(
        RollState(
            series_key="ng-series",
            mode=ExecutionMode.SIGNAL,
            executor_name="signal-roll",
            old_contract=old,
            new_contract=active,
            participants=(
                RollParticipant(
                    execution_model_name="alpha-brackets",
                    signal_key="alpha",
                    filled_quantity=1,
                    position_id="alpha-position",
                ),
            ),
            stage=FutureRollStage.ROLL_FILLED,
            roll_order_id=99,
            reference_price=1.25,
            created_at=created_at,
            updated_at=created_at,
        )
    )
    missing_fill_trade = ibi.Trade(
        contract=FutureRollExecutor.make_combo(old, active),
        order=ibi.MarketOrder("BUY", 1, orderId=99),
        orderStatus=ibi.OrderStatus(
            orderId=99,
            status=ibi.OrderStatus.Filled,
            filled=1,
            remaining=0,
        ),
    )
    book.save_order(
        OrderInfo(
            trade=missing_fill_trade,
            role=StandardOrderRole.ROLL,
            submitted_at=created_at,
            execution_model_name="signal-roll",
            signal_key="alpha",
            position_id="alpha-position",
            params={
                "roll_state_key": "ng-series",
                "old_contract": old,
                "new_contract": active,
            },
        )
    )
    controller = make_controller(
        book, old, active, future(3, "NGV26"), mode=ExecutionMode.SIGNAL
    )
    roller = FutureRoller(controller)
    roller.register_executor(
        SignalFutureRollExecutor(name="signal-roll"),
    )

    assert roller.recover()

    state = book.rolls.for_series("ng-series")
    assert state.stage is FutureRollStage.BLOCKED
    assert state.failure_reason == "Signal roll lacks complete normalized Fill evidence"
    assert book.positions._for_signal("alpha").contract == old


def test_established_signal_roll_without_exits(book):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    next_ = future(3, "NGV26")
    persist_bracket_position(book, old, with_stop=False)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    roller = FutureRoller(controller)
    roller.register_executor()

    roller.roll()
    apply_fill(book, controller.trades[-1], 1, "unprotected-roll")

    state = book.rolls.for_series("ng-series")
    assert state.stage is FutureRollStage.COMPLETE
    assert book.positions.for_signal("alpha").contract == active
    assert len(controller.trades) == 1


def test_executor_registration_reuses_one_mode_and_rejects_conflicts(book):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    controller = make_controller(book, old, active, future(3, "NGV26"))
    roller = FutureRoller(controller)

    with pytest.raises(ValueError, match="does not support CONTRACT"):
        roller.register_executor(SignalFutureRollExecutor())
    assert roller.executor is None
    contract_execution = roller.register_executor()

    assert roller.register_executor() is contract_execution
    with pytest.raises(ValueError, match="different FutureRollExecutor"):
        roller.register_executor(
            ContractFutureRollExecutor(name="replacement"),
        )


def test_recovery_rebinds_active_roll_and_completes_from_fill(book):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    next_ = future(3, "NGV26")
    persist_contract_position(book, old)
    controller = make_controller(book, old, active, next_)
    initial = FutureRoller(controller)
    initial.register_executor(
        ContractFutureRollExecutor(name="contract_execution-roll"),
    )
    initial.roll()
    original = controller.trades[-1]
    rebound = ibi.Trade(
        contract=original.contract,
        order=original.order,
        orderStatus=original.orderStatus,
    )
    book.rebind_trade(rebound)

    recovered = FutureRoller(controller)
    recovered.register_executor(
        ContractFutureRollExecutor(name="contract_execution-roll"),
    )

    assert recovered.recover()
    apply_fill(book, rebound, 2, "recovered-roll-fill")

    assert book.rolls.for_series("ng-series").stage is FutureRollStage.COMPLETE
    assert book.positions.filled_quantity(active) == 2
    assert book.targets.for_contract(active).contract is active


@pytest.mark.parametrize(
    ("mode", "executor_name"),
    [(ExecutionMode.CONTRACT, "removed-executor"), (ExecutionMode.SIGNAL, "same-name")],
)
def test_recovery_requires_matching_executor_name_and_mode(book, mode, executor_name):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    next_ = future(3, "NGV26")
    persist_contract_position(book, old)
    controller = make_controller(book, old, active, next_, mode=mode)
    book.update_roll(
        RollState(
            series_key="ng-series",
            mode=ExecutionMode.CONTRACT,
            executor_name=executor_name,
            old_contract=old,
            new_contract=active,
            participants=(
                RollParticipant(
                    execution_model_name="serial",
                    filled_quantity=2,
                ),
            ),
        )
    )
    roller = FutureRoller(controller)
    roller.register_executor(
        SignalFutureRollExecutor(name="same-name")
        if mode is ExecutionMode.SIGNAL
        else None
    )

    with pytest.raises(RuntimeError, match=f"requires {executor_name}"):
        roller.recover()
    assert not controller.trades
    assert book.rolls.for_series("ng-series").stage is FutureRollStage.PLANNED


def test_contract_execution_series_can_hold_an_existing_destination_position(book):
    """A contract_execution roll adds to the destination instead of claiming the whole series."""
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    next_ = future(3, "NGV26")
    persist_contract_position(book, old, quantity=1)
    persist_contract_position(book, active, quantity=2)
    controller = make_controller(book, old, active, next_)
    roller = FutureRoller(controller)
    roller.register_executor()
    roller.roll()
    state = book.rolls.for_series("ng-series")
    assert state.stage is FutureRollStage.ROLL_ORDER_ACTIVE
    assert len(controller.trades) == 1
    assert state.target_transfers[1].target_quantity == 3


def restore_unfinished(book, order_saver, state_saver):
    """Restore directly from the archive and current state."""
    fresh = Book(
        order_saver=order_saver, state_saver=state_saver, save_async=False, restore=True
    )
    assert fresh.positions.by_contract() == book.positions.by_contract()
    return fresh


@pytest.mark.parametrize(
    "pause",
    [
        "_after_roll_fill",
        "_confirm_brackets",
    ],
)
def test_restart_roll_without_terminal_history(
    book, order_saver, state_saver, monkeypatch, pause
):
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    stop = persist_bracket_position(book, old, quantity=2)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    controller.trade(
        old,
        ibi.LimitOrder("SELL", 2, 12, ocaGroup=stop.order.ocaGroup, ocaType=1),
        role="TAKE_PROFIT",
        execution_model_name="alpha-brackets",
        signal_key="alpha",
        position_id="alpha-position",
    )
    roller = FutureRoller(controller)
    executor = roller.register_executor()
    roller.roll()
    combo = controller.trades[-1]
    monkeypatch.setattr(executor, pause, lambda *args: None)
    apply_fill(book, combo, 2, "bag")
    assert book.positions.by_contract() == {active: 2}
    fresh = restore_unfinished(book, order_saver, state_saver)
    assert fresh.orders.by_id(combo.order.orderId) is None
    if pause != "_after_roll_fill":
        assert fresh.orders.by_id(stop.order.orderId) is not None
    controller.restore_book(fresh)
    resumed = FutureRoller(controller)
    resumed.register_executor()
    assert resumed.recover()
    assert not resumed.recover()
    assert len(controller.trades) == 4
    replacement, profit = controller.trades[-2:]
    assert stop.order.auxPrice == 2.5
    assert replacement.order.auxPrice == 3.75
    assert profit.order.lmtPrice == 13.25
    assert replacement.order.ocaGroup == profit.order.ocaGroup != stop.order.ocaGroup
    assert replacement.order.totalQuantity == profit.order.totalQuantity == 2
    completed = restore_unfinished(fresh, order_saver, state_saver)
    checkpoint = completed.rolls.for_series("ng-series")
    assert checkpoint.stage is FutureRollStage.COMPLETE
    assert not checkpoint.participants and not checkpoint.brackets
    assert completed.positions.by_contract() == {active: 2}


@pytest.mark.parametrize("bag_first", [False, True])
def test_roll_leg_progress_survives_restart(book, order_saver, state_saver, bag_first):
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_bracket_position(book, old, quantity=2)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    roller = FutureRoller(controller)
    roller.register_executor()
    roller.roll()
    combo = controller.trades[-1]
    if bag_first:
        apply_fill(book, combo, 1, "partial")
        assert book.positions.by_contract() == {old: 1, active: 1}
        book = restore_unfinished(book, order_saver, state_saver)
        combo = book.orders.by_id(combo.order.orderId).trade
    leg = execution_fill(combo, 2, "old")._replace(contract=old)
    leg.execution.side = "SLD"
    leg.execution.price = 100
    book.apply_fill(combo, leg)
    assert book.positions.by_contract() == ({old: 1, active: 1} if bag_first else {})
    fresh = restore_unfinished(book, order_saver, state_saver)
    assert (
        fresh.rolls.for_series("ng-series").stage is FutureRollStage.ROLL_ORDER_ACTIVE
    )
    combo = fresh.orders.by_id(combo.order.orderId).trade
    assert not fresh.apply_fill(combo, leg)
    second = execution_fill(combo, 2, "new")._replace(contract=active)
    second.execution.price = 101.25
    if bag_first:
        fresh.apply_fill(combo, execution_fill(combo, 1, "remaining"))
        assert fresh.positions.by_contract() == {active: 2}
        assert fresh.rolls.for_series("ng-series").stage is FutureRollStage.ROLL_FILLED
    fresh.apply_fill(combo, second)
    assert fresh.positions.by_contract() == {active: 2}
    checkpoint = fresh.rolls.for_series("ng-series")
    assert checkpoint.stage is FutureRollStage.ROLL_FILLED
    assert checkpoint.reference_price == 1.25
    assert not fresh.apply_fill(combo, second)


def test_roll_missing_cancellation_blocks_until_reset(
    book, order_saver, state_saver, monkeypatch
):
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    stop = persist_bracket_position(book, old)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    roller = FutureRoller(controller)
    roller.register_executor()
    monkeypatch.setattr(controller, "cancel", lambda trade: None)
    roller.roll()
    assert book.positions.for_signal("alpha").contract == old
    del order_saver.store["orders"][stop.order.orderId]
    controller.book = restore_unfinished(book, order_saver, state_saver)
    resumed = FutureRoller(controller)
    resumed.register_executor()
    resumed.recover()
    blocked = restore_unfinished(controller.book, order_saver, state_saver)
    assert blocked.rolls.for_series("ng-series").stage is FutureRollStage.BLOCKED
    assert blocked.positions.by_contract() == {old: 1}
    assert not controller.trades
    blocked.clear_state()
    reset = restore_unfinished(blocked, order_saver, state_saver)
    assert not reset.rolls.all(active_only=True)
    assert not reset.positions.by_contract()


@pytest.mark.parametrize("invalid", ["ratio", "direction", "endpoint"])
def test_roll_rejects_inconsistent_leg_evidence(book, invalid):
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_bracket_position(book, old, quantity=-2)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    roller = FutureRoller(controller)
    roller.register_executor()
    roller.roll()
    combo = controller.trades[-1]
    leg = execution_fill(combo, 2, "leg")._replace(contract=old)
    leg.execution.side = "BOT"
    if invalid == "ratio":
        combo.contract.comboLegs[0].ratio = 2
    elif invalid == "direction":
        leg.execution.side = "SLD"
    else:
        leg = leg._replace(contract=next_)
    with pytest.raises(ValueError, match="roll"):
        book.apply_fill(combo, leg)
    assert book.positions.by_contract() == {old: -2}
    assert book.rolls.for_series("ng-series").stage is FutureRollStage.ROLL_ORDER_ACTIVE


def test_replacement_fill_before_roll_advancement(
    book, order_saver, state_saver, monkeypatch
):
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_bracket_position(book, old, quantity=-2)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    roller = FutureRoller(controller)
    executor = roller.register_executor()
    roller.roll()
    monkeypatch.setattr(executor, "_confirm_brackets", lambda state: None)
    apply_fill(book, controller.trades[-1], 2, "short-bag")
    assert book.positions.by_contract() == {active: -2}
    apply_fill(book, controller.trades[-1], 2, "replacement-stop")
    controller.book = restore_unfinished(book, order_saver, state_saver)
    assert len(controller.book.orders.query()) == 2
    resumed = FutureRoller(controller)
    resumed.register_executor()
    assert resumed.recover()
    assert not resumed.recover()
    assert not controller.book.positions.by_contract()
    assert len(controller.trades) == 2


async def test_contract_roll_finishes_without_resident_bag(
    book, order_saver, state_saver
):
    """Restore both expiries from one owner without a resident BAG or OPEN."""
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_contract_position(book, old)
    persist_contract_position(book, active, quantity=3)
    controller = make_controller(book, old, active, next_)
    roller = FutureRoller(controller)
    roller.register_executor()
    roller.roll()
    combo = controller.trades[-1]
    apply_fill(book, combo, 2, "contract-bag")
    controller.suspend_broker_work()
    controller.broker_ready = True
    assert not book.orders.query()
    fresh = Book(
        contract_registry=book.contract_registry,
        order_saver=order_saver,
        state_saver=state_saver,
        save_async=False,
        restore=True,
    )
    assert fresh.positions.by_contract() == book.positions.by_contract() == {active: 5}
    controller.book = fresh
    resumed = FutureRoller(controller)
    resumed.register_executor()
    assert resumed.recover()
    assert not resumed.recover()
    assert fresh.targets.for_contract(old).target_quantity == 0
    assert fresh.targets.for_contract(active).target_quantity == 5
    assert fresh.positions.by_contract() == {active: 5}
    assert len(controller.trades) == 1


@pytest.mark.parametrize(
    "quantities", [(3, -2), (-2, 3), (-3, 2), (2, -3), (3, -3), (2, 3)]
)
async def test_signed_roll_movements_with_unrelated_holder(
    book, order_saver, state_saver, quantities, monkeypatch
):
    from runtime_helpers import read_positions
    from helpers import wait_for_condition

    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    book.publish_identity(mode=ExecutionMode.SIGNAL, account="paper")
    monkeypatch.setattr(book.contract_registry, "series_key", lambda c: "ng-series")
    for key, quantity in zip(("alpha", "beta"), quantities):
        persist_bracket_position(book, old, signal_key=key, quantity=quantity)
    persist_bracket_position(book, active, signal_key="other", quantity=4)
    persist_bracket_position(book, old, signal_key="stay", quantity=6)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    roller = FutureRoller(controller)
    roller.register_executor()
    controller.future_roll_policies = {"alpha": True, "stay": False, "other": False}
    assert {h.signal_key for h in roller.executor.holdings()} == {"alpha", "beta"}

    def check(remaining, moved):
        expected = {active: 4 + moved, old: 6 + remaining}
        assert book.positions.by_contract() == expected
        assert read_positions(state_saver) == {c.conId: q for c, q in expected.items()}
        restored = restore_unfinished(book, order_saver, state_saver)
        assert restored.positions.by_contract() == expected

    quotes = []

    def quote(combo, *args):
        quotes.append(combo)
        return SimpleNamespace(marketPrice=lambda: 1.25)

    controller.ib.reqMktData = quote
    controller.ib.cancelMktData = lambda combo: None
    net = sum(quantities)
    check(net, 0)
    roller.roll()
    if net:
        (combo,) = controller.trades
        assert isinstance(combo.contract, ibi.Bag)
        assert combo.order.action == ("BUY" if net > 0 else "SELL")
        assert combo.order.totalQuantity == abs(net)
        info = book.orders.by_id(combo.order.orderId)
        assert info.signal_key is info.position_id is info.contract_spec_key is None
        assert [m["filled_quantity"] for m in info.params["roll_signals"]] == list(
            quantities
        )
        for i in range(1, abs(net) + 1):
            apply_fill(book, combo, 1, f"leg-{i}")
            moved = i if net > 0 else -i
            check(net - moved, moved)
    assert await wait_for_condition(
        lambda: book.rolls.for_series("ng-series").stage is FutureRollStage.COMPLETE
    )
    check(0, net)
    assert len(quotes) == int(net == 0)
    assert sum(isinstance(t.contract, ibi.Bag) for t in controller.trades) == int(
        bool(net)
    )
    for key, quantity in zip(("alpha", "beta"), quantities):
        held = book.positions.for_signal(key)
        assert (held.contract, held.filled_quantity) == (active, quantity)
        (stop,) = book.orders.active(signal_key=key)
        assert stop.signed_total_quantity == -quantity


@pytest.mark.parametrize("side,spread", [("SELL", 1.25), ("BUY", -1.25)])
@pytest.mark.parametrize(
    "kind,levels,unchanged",
    [
        ("LMT", {"lmtPrice": -2}, {}),
        ("STP", {"auxPrice": 0}, {}),
        ("STP LMT", {"auxPrice": 2.5, "lmtPrice": 0}, {"lmtPriceOffset": 0.25}),
        ("TRAIL", {"trailStopPrice": 0}, {"trailingPercent": 1}),
        ("FIX PEGGED", {"trailStopPrice": 0}, {"auxPrice": 2.5}),
        (
            "STP",
            {
                "auxPrice": 0,
                "triggerPrice": 5,
                "adjustedStopPrice": 4,
                "adjustedStopLimitPrice": -1,
            },
            {"adjustedOrderType": "STP LMT"},
        ),
        (
            "STP",
            {"auxPrice": 0, "triggerPrice": 5, "adjustedStopPrice": 4},
            {
                "adjustedOrderType": "TRAIL",
                "adjustedTrailingAmount": 1.5,
                "adjustableTrailingUnit": 1,
            },
        ),
    ],
)
def test_roll_translates_only_absolute_exit_prices(
    side, spread, kind, levels, unchanged
):
    original = ibi.Order(
        orderId=10,
        permId=11,
        parentId=9,
        parentPermId=10,
        transmit=False,
        orderRef="source",
        action=side,
        totalQuantity=2,
        orderType=kind,
        **levels,
        **unchanged,
    )
    terms = ProtectionTerms(
        original, {"trail_multiple": 1, "sl_points": 2.5, "min_tick": 0.25}
    )
    new = _replacement_order(terms, spread, "new", 0.25)
    assert new.action == side and new.totalQuantity == 2
    assert new.orderId == new.permId == new.parentId == new.parentPermId == 0
    assert new.transmit and not new.orderRef
    assert new.orderType == ("TRAIL" if kind == "FIX PEGGED" else kind)
    for name, price in levels.items():
        assert getattr(original, name) == price
        assert getattr(new, name) == price + spread
    for name, value in unchanged.items():
        assert getattr(new, name) == value


@pytest.mark.parametrize("kind", ["STP", "TRAIL"])
def test_unused_limit_normalized_on_acknowledgement(kind):
    source = ibi.Order(
        action="SELL", totalQuantity=1, orderType=kind, lmtPrice=0, auxPrice=10
    )
    if kind == "TRAIL":
        source.trailStopPrice = 97.5
    expected = _replacement_order(ProtectionTerms(source, {}), 2, "group", 0.25)
    assert expected.lmtPrice == ibi.util.UNSET_DOUBLE
    if kind == "TRAIL":
        assert expected.trailStopPrice == 99.5 and expected.auxPrice == 10
    wrapper = ibi.IB().wrapper
    actual = replace(expected, orderId=1)
    trade = ibi.Trade(ibi.Future(), actual)
    wrapper.trades[0, 1] = trade
    wrapper.openOrder(
        1,
        trade.contract,
        replace(actual, lmtPrice=0),
        ibi.OrderState(status="Submitted"),
    )
    assert actual.lmtPrice == 0
    info = order_info(trade, role="STOP_LOSS")
    assert _same_terms(info, expected)
    trade.order = replace(actual, auxPrice=11)
    assert not _same_terms(info, expected)
    if kind == "TRAIL":
        trade.order = replace(actual, trailStopPrice=100)
        assert not _same_terms(info, expected)


def test_restart_registered_profit_without_stop(
    book, order_saver, state_saver, monkeypatch
):
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_bracket_position(book, old, with_stop=False)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    controller.trade(
        old,
        ibi.LimitOrder("SELL", 1, 12, ocaGroup="old", ocaType=2),
        role="TAKE_PROFIT",
        execution_model_name="alpha-brackets",
        signal_key="alpha",
        position_id="alpha-position",
    )
    roller = FutureRoller(controller)
    executor = roller.register_executor()
    roller.roll()
    monkeypatch.setattr(executor, "_confirm_brackets", lambda state: None)
    apply_fill(book, controller.trades[-1], 1, "bag")
    assert len(controller.trades) == 3
    controller.restore_book(restore_unfinished(book, order_saver, state_saver))
    resumed = FutureRoller(controller)
    resumed.register_executor()
    assert resumed.recover()
    assert not resumed.recover()
    assert len(controller.trades) == 3
    assert controller.trades[-1].order.lmtPrice == 13.25
    assert controller.trades[-1].order.ocaType == 2


@pytest.mark.parametrize("interrupt", ["unsent", "accepted", "prepared", "registered"])
def test_restart_submission_boundary(
    book, order_saver, state_saver, monkeypatch, interrupt
):
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_bracket_position(book, old, quantity=2)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    roller = FutureRoller(controller)
    executor = roller.register_executor()
    original_write = state_saver.replace_book
    failures = []

    def interrupt_registration(document, expected):
        if document.get("stage") == "ROLL_ORDER_ACTIVE":
            raise RuntimeError("interrupted registration")
        original_write(document, expected)

    with monkeypatch.context() as patch:
        patch.setattr(controller, "disable_trading", failures.append, raising=False)
        if interrupt == "unsent":
            patch.setattr(executor, "_submit_roll", lambda *args: None)
        if interrupt == "accepted":
            save = book.save_order
            patch.setattr(
                book,
                "save_order",
                lambda info: None if info.role == "ROLL" else save(info),
            )
        if interrupt == "prepared":
            patch.setattr(state_saver, "replace_book", interrupt_registration)
        roller.roll()
    assert len(controller.trades) == int(interrupt != "unsent")
    if interrupt == "prepared":
        assert failures and state_saver.read({"state_key": "pending_write_targets"})
    fresh = restore_unfinished(book, order_saver, state_saver)
    restarted = make_controller(fresh, old, active, next_, mode=ExecutionMode.SIGNAL)
    resumed = FutureRoller(restarted)
    resumed.register_executor()
    saved = fresh.rolls.for_series("ng-series")
    if interrupt in {"unsent", "accepted"}:
        assert saved.stage is FutureRollStage.SUBMITTING_ROLL
        with pytest.raises(RuntimeError, match="requires broker review"):
            resumed.recover()
        assert fresh.rolls.for_series("ng-series").stage is FutureRollStage.BLOCKED
    else:
        assert saved.stage is FutureRollStage.ROLL_ORDER_ACTIVE
        assert saved.roll_order_id == controller.trades[0].order.orderId
        assert resumed.recover()
        assert not state_saver.read({"state_key": "pending_write_targets"})
    assert not restarted.trades


def test_late_explicit_leg_preserves_second_transfer(
    book, shared_bag, order_saver, state_saver, monkeypatch
):
    state, info = shared_bag
    old, active = state.old_contract, state.new_contract
    controller = make_controller(
        book, old, active, future(3, "NG3"), mode=ExecutionMode.SIGNAL
    )
    roller = FutureRoller(controller)
    executor = roller.register_executor(
        SignalFutureRollExecutor(name=state.executor_name)
    )
    book.save_order(info)
    combo = info.trade
    aggregate = execution_fill(combo, 1, "combo")._replace(
        commissionReport=ibi.CommissionReport()
    )
    book.apply_fill(combo, aggregate)
    combo.orderStatus.status = ibi.OrderStatus.Filled
    book.rebind_trade(combo)
    with monkeypatch.context() as patch:
        advance = executor.advance
        patch.setattr(
            executor,
            "advance",
            lambda current: advance(current) if not current.participant_index else None,
        )
        roller.recover()
    progress = book.rolls.for_series(state.series_key)
    assert progress.participant_index == 1 and progress.reference_price == 1.25
    assert book.positions.for_signal("long").contract == active
    first = execution_fill(combo, 1, "old")._replace(contract=old)
    first.execution.side = "SLD"
    first.execution.price = 100
    book.apply_fill(combo, first)
    assert book.positions.by_contract() == {active: 1}
    assert not info.execution_gap() and not info.fees_complete()
    assert book.positions.for_signal("short").contract == old
    fresh = restore_unfinished(book, order_saver, state_saver)
    controller.book = fresh
    restarted = FutureRoller(controller)
    restarted.register_executor(SignalFutureRollExecutor(name=state.executor_name))
    assert restarted.recover()
    assert not restarted.recover()
    assert fresh.positions.for_signal("short").contract == active
    assert fresh.positions.by_contract() == {active: 1}
    extra = execution_fill(combo, 1, "extra")._replace(contract=old)
    extra.execution.side = "SLD"
    with pytest.raises(ValueError, match="Excess roll executions"):
        fresh.apply_fill(combo, extra)
    restored = fresh.orders.by_id(combo.order.orderId)
    assert len(restored.fills) == 2
    second = execution_fill(combo, 1, "new")._replace(contract=active)
    second.execution.price = 101.5
    fresh.apply_fill(combo, second)
    assert not fresh.apply_fill(combo, second)
    assert restored.execution_totals() == (1, 1.25)
    assert not restarted.recover()
    assert fresh.positions.by_contract() == {active: 1}
    assert fresh.positions.for_signal("short").contract == active
    assert not controller.trades


def test_destination_cache_mismatch_defers_roll(book):
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_bracket_position(book, old)
    controller = make_controller(book, old, active, next_, mode=ExecutionMode.SIGNAL)
    controller.trader.positions[active.conId] = 1
    roller = FutureRoller(controller)
    roller.register_executor()
    roller.roll()
    assert controller.sync_requested and controller.broker_ready
    assert controller.broker_generation == 0
    assert not book.rolls.all() and not controller.trades


@pytest.mark.parametrize("restoring", [False, True])
def test_detached_bracket_decision(restoring):
    member = RollParticipant(
        signal_key="alpha",
        execution_model_name="brackets",
        position_id="position-1",
        filled_quantity=2,
    )
    term = ProtectionTerms(ibi.StopOrder("SELL", 2, 95, orderId=1, ocaType=2), {})
    group = RollBrackets(
        member,
        "generation",
        {"STOP_LOSS": term},
        (),
        replacements={"STOP_LOSS": 2},
        restoring=restoring,
        transferred=not restoring,
    )
    state = RollState(
        series_key="NG",
        mode=ExecutionMode.SIGNAL,
        executor_name="roller",
        old_contract=future(1, "NG1"),
        new_contract=future(2, "NG2"),
        participants=(member,),
        generation=group.generation,
        brackets={"alpha": group},
        reference_price=1,
    )
    contract = state.old_contract if restoring else state.new_contract
    position = SignalPosition(
        signal_key="alpha",
        execution_model_name="brackets",
        contract=contract,
        filled_quantity=2,
        position_id="position-1",
    )
    order = _expected_order(group, term, 1, 0.25)
    assert order.auxPrice == (95 if restoring else 96)
    assert order.orderId == 0 and order.ocaType == 2 and term.order.orderId == 1
    order.orderId = 2
    status = ibi.OrderStatus(orderId=2, status="PendingSubmit", remaining=2)
    trade = ibi.Trade(contract, order, status)
    info = order_info(trade, role="STOP_LOSS", params=state._order_params())
    evidence = {2: info}

    def check():
        return _check_group(state, group, position, False, evidence, 0.25)

    pending = check()
    assert not pending.ready and not pending.reason and pending.cancel_id is None
    status.status = "Submitted"
    assert check().ready
    status.status = "Cancelled"
    trade.log.append(
        ibi.TradeLogEntry(datetime.now(timezone.utc), "Cancelled", "Rejected", 201)
    )
    if restoring:
        assert check().reason == "Unconfirmed STOP_LOSS for alpha"
    else:
        assert check().ready
    evidence.clear()
    assert check().reason == "Unverified STOP_LOSS for alpha"
