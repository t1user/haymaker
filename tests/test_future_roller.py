"""Focused futures-roll discovery, execution, and recovery tests."""

from __future__ import annotations
from runtime_helpers import FixtureRegistry, replace_signal_state
from runtime_helpers import signal_execution_state
from test_book import shared_bag

from datetime import datetime, timezone, timedelta
from types import SimpleNamespace
from typing import Any

import ib_insync as ibi
import pytest

from haymaker.components.execution._roll_brackets import _replacement_bracket
from haymaker.enums import ExecutionMode
from haymaker.book.rolls import BracketTerms
from haymaker.book import (
    Book,
    FutureRollStage,
    OrderInfo,
    RollParticipant,
    RollState,
    ContractTarget,
)
from haymaker.components import (
    SignalFutureRollExecutor,
    ContractFutureRollExecutor,
    FutureRollExecutor,
    StandardOrderRole,
)
from haymaker.controller.future_roller import FutureRoller
from haymaker.contract_selector import FutureSelector

SERIES = FixtureRegistry().contract_spec_key(ibi.Future("NG"))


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
        return SERIES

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
    positions: dict[ibi.Future, float],
    *,
    mode: ExecutionMode = ExecutionMode.CONTRACT,
):
    """Supply broker quantities independently of Book for discovery."""

    return FakeController(
        book,
        FakeRegistry(old, active, next_),
        {contract.conId: quantity for contract, quantity in positions.items()},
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
    report = fill.commissionReport
    fill = fill._replace(commissionReport=ibi.CommissionReport())
    trade.fills.append(fill)
    book.apply_fill(trade, fill)
    trade.orderStatus.filled += quantity
    trade.orderStatus.remaining = max(
        trade.order.totalQuantity - trade.orderStatus.filled,
        0,
    )
    if trade.orderStatus.remaining == 0:
        trade.orderStatus.status = ibi.OrderStatus.Filled
        trade.orderStatus.avgFillPrice = fill.execution.price
    book.rebind_trade(trade)
    trade.statusEvent.emit(trade)
    if trade.orderStatus.status == ibi.OrderStatus.Filled:
        trade.filledEvent.emit(trade)
    book.update_commission(trade, fill, report)


def test_cached_roll_mismatch_requests_reconciliation_without_blocking(book):
    """A transient cache difference never becomes durable blocked discovery."""
    old, active, next_ = future(1, "old"), future(2, "active"), future(3, "next")
    persist_contract_position(book, old)
    controller = make_controller(book, old, active, next_, {})
    roller = FutureRoller(controller)
    roller.register_executor()
    roller.roll()
    assert controller.sync_requested and controller.roll_discovery_pending
    assert controller.broker_ready and controller.broker_generation == 0
    assert book.rolls.all() == ()
    assert controller.trades == []


def persist_contract_position(
    book,
    contract: ibi.Future,
    *,
    quantity: float = 2,
) -> None:
    """Increase a specification target and fill on the supplied expiry."""

    book.update_target(
        ContractTarget(
            execution_model_name="serial",
            contract=book.contract_registry.spec,
            target_quantity=book.positions.quantity_for_contract_spec(SERIES)
            + quantity,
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
    stop_params: dict[str, Any] | None = None,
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
            params=stop_params if stop_params is not None else {"atr": 0.25},
        )
    )
    return trade


def test_contract_roll_moves_holdings_and_preserves_the_target(book):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    next_ = future(3, "NGV26")
    persist_contract_position(book, old)
    controller = make_controller(book, old, active, next_, {old: 2})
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
    assert book.rolls.for_series(SERIES).stage is FutureRollStage.ROLL_ORDER_ACTIVE

    apply_fill(book, roll_trade, 2, "contract_execution-roll-fill")

    assert book.positions.filled_quantity(old) == 0
    assert book.positions.filled_quantity(active) == 2
    assert book.targets.for_contract_spec(SERIES).target_quantity == 2
    assert book.rolls.for_series(SERIES).stage is FutureRollStage.COMPLETE


def test_offsetting_group_cannot_renet_after_first_transfer(book):
    """Do not turn the second half of a net-zero logical roll into a real BAG."""
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_bracket_position(book, active, signal_key="alpha", quantity=1)
    persist_bracket_position(book, old, signal_key="beta", quantity=-1)
    controller = make_controller(
        book, old, active, next_, {}, mode=ExecutionMode.SIGNAL
    )
    executor = FutureRoller(controller).register_executor()
    state = RollState(
        series_key=SERIES,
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
    assert book.rolls.for_series(SERIES).stage is FutureRollStage.BLOCKED
    assert not controller.trades


def test_roller_retains_every_eligible_expiry(book):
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
    controller = FakeController(
        book, registry, {c.conId: 2 for c in (active, next_, later)}
    )
    roller = FutureRoller(controller)
    roller.register_executor()
    roller.roll()
    assert controller.trades == []
    assert book.rolls.all() == ()


@pytest.mark.parametrize("interrupt_write", [False, True])
def test_contract_roll_recovery_after_bag_eviction(
    book, monkeypatch, order_saver, state_saver, interrupt_write
):
    """Completion can be retried after eviction without repeating a fill."""
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_contract_position(book, old)
    persist_contract_position(book, active, quantity=3)
    controller = make_controller(book, old, active, next_, {old: 2, active: 3})
    roller = FutureRoller(controller)
    executor = roller.register_executor()
    roller.roll()
    trade = controller.trades[-1]
    with monkeypatch.context() as pause:
        pause.setattr(executor, "_after_roll_fill", lambda state: None)
        apply_fill(book, trade, 2, "transfer-crash")
    assert not book.orders.query()
    state = book.rolls.for_series(SERIES)
    assert state.stage is FutureRollStage.ROLL_FILLED
    original = state_saver.replace_book

    def interrupted(document, expected):
        if document["state_key"] == f"roll:{SERIES}":
            raise RuntimeError("simulated process interruption")
        original(document, expected)

    if interrupt_write:
        monkeypatch.setattr(state_saver, "replace_book", interrupted)
        with pytest.raises(RuntimeError, match="simulated"):
            executor.advance(state)
        monkeypatch.setattr(state_saver, "replace_book", original)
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
    assert fresh.targets.for_contract_spec(SERIES).target_quantity == 5
    assert fresh.rolls.for_series(SERIES).stage is FutureRollStage.COMPLETE
    assert len(controller.trades) == 1


def test_partial_signal_roll_fill_projects_both_concrete_positions(book, monkeypatch):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    next_ = future(3, "NGV26")
    persist_bracket_position(book, old, quantity=2)
    controller = make_controller(
        book, old, active, next_, {old: 2}, mode=ExecutionMode.SIGNAL
    )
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
    assert book.rolls.for_series(SERIES).stage is FutureRollStage.ROLL_ORDER_ACTIVE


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
            series_key=SERIES,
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


def test_executor_registration_reuses_one_mode_and_rejects_conflicts(book):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    controller = make_controller(book, old, active, future(3, "NGV26"), {})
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
    controller = make_controller(book, old, active, next_, {old: 2})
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

    assert book.rolls.for_series(SERIES).stage is FutureRollStage.COMPLETE
    assert book.positions.filled_quantity(active) == 2
    assert book.targets.for_contract_spec(SERIES).target_quantity == 2


@pytest.mark.parametrize(
    ("mode", "executor_name"),
    [(ExecutionMode.CONTRACT, "removed-executor"), (ExecutionMode.SIGNAL, "same-name")],
)
def test_recovery_requires_matching_executor_name_and_mode(book, mode, executor_name):
    old = future(1, "NGQ26")
    active = future(2, "NGU26")
    next_ = future(3, "NGV26")
    persist_contract_position(book, old)
    controller = make_controller(book, old, active, next_, {old: 2}, mode=mode)
    book.update_roll(
        RollState(
            series_key=SERIES,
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
    assert book.rolls.for_series(SERIES).stage is FutureRollStage.PLANNED


def restore_unfinished(book, order_saver, state_saver):
    """Restore unfinished orders and current state."""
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
    controller = make_controller(
        book, old, active, next_, {old: 2}, mode=ExecutionMode.SIGNAL
    )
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
    checkpoint = completed.rolls.for_series(SERIES)
    assert checkpoint.stage is FutureRollStage.COMPLETE
    assert not checkpoint.participants and not checkpoint.brackets
    assert completed.positions.by_contract() == {active: 2}


@pytest.mark.parametrize("bag_first", [False, True])
def test_roll_leg_progress_survives_restart(book, order_saver, state_saver, bag_first):
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_bracket_position(book, old, quantity=2)
    controller = make_controller(
        book, old, active, next_, {old: 2}, mode=ExecutionMode.SIGNAL
    )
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
    assert fresh.rolls.for_series(SERIES).stage is FutureRollStage.ROLL_ORDER_ACTIVE
    combo = fresh.orders.by_id(combo.order.orderId).trade
    assert not fresh.apply_fill(combo, leg)
    second = execution_fill(combo, 2, "new")._replace(contract=active)
    second.execution.price = 101.25
    if bag_first:
        fresh.apply_fill(combo, execution_fill(combo, 1, "remaining"))
        assert fresh.positions.by_contract() == {active: 2}
    fresh.apply_fill(combo, second)
    assert fresh.positions.by_contract() == {active: 2}
    assert fresh.rolls.for_series(SERIES).stage is FutureRollStage.ROLL_ORDER_ACTIVE
    combo.orderStatus.status = ibi.OrderStatus.Filled
    fresh.rebind_trade(combo)
    checkpoint = fresh.rolls.for_series(SERIES)
    assert checkpoint.stage is FutureRollStage.ROLL_FILLED
    assert checkpoint.reference_price == 1.25
    assert not fresh.apply_fill(combo, second)


def test_roll_missing_cancellation_blocks_until_reset(
    book, order_saver, state_saver, monkeypatch
):
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    stop = persist_bracket_position(book, old)
    controller = make_controller(
        book, old, active, next_, {old: 1}, mode=ExecutionMode.SIGNAL
    )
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
    assert blocked.rolls.for_series(SERIES).stage is FutureRollStage.BLOCKED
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
    controller = make_controller(
        book, old, active, next_, {old: -2}, mode=ExecutionMode.SIGNAL
    )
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
    assert book.rolls.for_series(SERIES).stage is FutureRollStage.ROLL_ORDER_ACTIVE


def test_replacement_fill_before_roll_advancement(
    book, order_saver, state_saver, monkeypatch
):
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_bracket_position(book, old, quantity=-2)
    controller = make_controller(
        book, old, active, next_, {old: -2}, mode=ExecutionMode.SIGNAL
    )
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


@pytest.mark.parametrize("quantities", [(3, -2), (2, -3), (3, -3), (2, 3)])
async def test_signed_roll_movements_with_unrelated_holder(
    book, order_saver, state_saver, quantities, monkeypatch
):
    from runtime_helpers import read_positions
    from helpers import wait_for_condition

    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    book.publish_identity(mode=ExecutionMode.SIGNAL, account="paper")
    monkeypatch.setattr(book.contract_registry, "series_key", lambda c: SERIES)
    for key, quantity in zip(("alpha", "beta"), quantities):
        persist_bracket_position(book, old, signal_key=key, quantity=quantity)
    persist_bracket_position(book, active, signal_key="other", quantity=4)
    net = sum(quantities)
    controller = make_controller(
        book, old, active, next_, {old: net, active: 4}, mode=ExecutionMode.SIGNAL
    )
    roller = FutureRoller(controller)
    roller.register_executor()
    assert {h.signal_key for h in roller.executor.holdings()} == {
        "alpha",
        "beta",
        "other",
    }

    def check(remaining, moved):
        expected = {c: q for c, q in ((active, 4 + moved), (old, remaining)) if q}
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
        lambda: book.rolls.for_series(SERIES).stage is FutureRollStage.COMPLETE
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


@pytest.mark.parametrize(
    "kind,levels,unchanged",
    [
        ("LMT", {"lmtPrice": -2}, {}),
        ("STP", {"auxPrice": 0}, {}),
        ("STP LMT", {"auxPrice": 2.5, "lmtPrice": 0}, {"lmtPriceOffset": 0.25}),
        ("TRAIL", {"trailStopPrice": 0}, {"trailingPercent": 1}),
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
def test_roll_translates_only_absolute_bracket_prices(kind, levels, unchanged):
    spread = -1.25
    original = ibi.Order(
        orderId=10,
        permId=11,
        parentId=9,
        parentPermId=10,
        transmit=False,
        orderRef="source",
        action="BUY",
        totalQuantity=2,
        orderType=kind,
        **levels,
        **unchanged,
    )
    terms = BracketTerms(
        10,
        0,
        BracketTerms.order_options(original),
        {},
    )
    new = _replacement_bracket(terms, spread, "new", 0.25)
    assert new.action == "BUY" and new.totalQuantity == 2
    assert new.orderId == new.permId == new.parentId == new.parentPermId == 0
    assert new.transmit and not new.orderRef
    assert new.orderType == kind
    for name, price in levels.items():
        assert getattr(original, name) == price
        assert getattr(new, name) == price + spread
    for name, value in unchanged.items():
        assert getattr(new, name) == value


def test_roll_rounds_the_translated_level_at_a_decimal_half_tick():
    order = ibi.StopOrder("SELL", 1, stopPrice=0.1)
    terms = BracketTerms(1, 0, BracketTerms.order_options(order), {})
    assert _replacement_bracket(terms, 0.05, "new", 0.1).auxPrice == 0.1


@pytest.mark.parametrize("distance", ["reported", "derived", "missing"])
def test_adjusted_trail_resolved_before_cancellation(
    book, order_saver, state_saver, distance
):
    old, active, later = [future(i, f"NG{i}") for i in range(1, 4)]
    inputs = {"trail_multiple": 1, "sl_points": 2.5, "min_tick": 0.25}
    stop = persist_bracket_position(
        book, old, stop_params={} if distance == "missing" else inputs
    )
    # IB reported these FIX PEGGED fields on 2026-06-15.
    order = stop.order
    order.orderType = "FIX PEGGED"
    order.auxPrice = order.lmtPrice = 0
    order.trailStopPrice = 29777.25
    order.adjustedOrderType = "TRAIL"
    order.triggerPrice = 30309.5
    order.adjustedStopPrice = 29777.25
    if distance == "reported":
        order.adjustedTrailingAmount = 532.25
    controller = make_controller(
        book, old, active, later, {old: 1}, mode=ExecutionMode.SIGNAL
    )
    roller = FutureRoller(controller)
    roller.register_executor()
    roller.roll()
    state = book.rolls.for_series(SERIES)
    if distance == "missing":
        assert state.stage is FutureRollStage.BLOCKED
        assert "trailing distance" in state.failure_reason
        assert not controller.cancelled and not controller.trades
        assert stop.isActive()
        return

    assert controller.cancelled == [stop]
    (combo,) = controller.trades
    fresh = restore_unfinished(book, order_saver, state_saver)
    controller.restore_book(fresh)
    resumed = FutureRoller(controller)
    resumed.register_executor()
    assert resumed.recover()
    apply_fill(fresh, combo, 1, "adjusted-trail")
    _, replacement = controller.trades
    expected = 532.25 if distance == "reported" else 2.5
    assert replacement.contract == active and replacement.order.orderType == "TRAIL"
    assert replacement.order.auxPrice == expected
    assert replacement.order.trailStopPrice == 29778.5
    assert replacement.order.lmtPrice == ibi.util.UNSET_DOUBLE
    assert not replacement.order.adjustedOrderType
    assert fresh.rolls.for_series(SERIES).stage is FutureRollStage.COMPLETE


def test_restart_registered_profit_without_stop(
    book, order_saver, state_saver, monkeypatch
):
    old, active, next_ = [future(i, f"NG{i}") for i in range(1, 4)]
    persist_bracket_position(book, old, with_stop=False)
    controller = make_controller(
        book, old, active, next_, {old: 1}, mode=ExecutionMode.SIGNAL
    )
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
    controller = make_controller(
        book, old, active, next_, {old: 2}, mode=ExecutionMode.SIGNAL
    )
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
    restarted = make_controller(
        fresh, old, active, next_, {old: 2}, mode=ExecutionMode.SIGNAL
    )
    resumed = FutureRoller(restarted)
    resumed.register_executor()
    saved = fresh.rolls.for_series(SERIES)
    if interrupt in {"unsent", "accepted"}:
        assert saved.stage is FutureRollStage.SUBMITTING_ROLL
        with pytest.raises(RuntimeError, match="requires broker review"):
            resumed.recover()
        assert fresh.rolls.for_series(SERIES).stage is FutureRollStage.BLOCKED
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
        book, old, active, future(3, "NG3"), {old: 1}, mode=ExecutionMode.SIGNAL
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
    assert not info.execution_gap() and info.commission_status().wait == "commission"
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
    controller = make_controller(
        book, old, active, next_, {old: 1, active: 1}, mode=ExecutionMode.SIGNAL
    )
    roller = FutureRoller(controller)
    roller.register_executor()
    roller.roll()
    assert controller.sync_requested and controller.broker_ready
    assert controller.broker_generation == 0
    assert not book.rolls.all() and not controller.trades
