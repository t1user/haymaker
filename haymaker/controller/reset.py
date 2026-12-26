"""Account reset orchestration for Controller startup actions."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import ib_insync as ibi

from haymaker.book.orders import cancellation_error
from haymaker.components.messages import StandardOrderRole

if TYPE_CHECKING:
    from .controller import Controller

log = logging.getLogger(__name__)


def _liquidation_order(
    quantity: float, *, tif: str = "", outside_rth: bool = False
) -> ibi.MarketOrder:
    """Build the market order that offsets one signed position quantity."""
    return ibi.MarketOrder(
        "BUY" if quantity < 0 else "SELL",
        abs(quantity),
        tif=tif,
        outsideRth=outside_rth,
    )


class Reset:
    """Reset the account: close all open positions and cancel pending orders.

    Wait briefly for cancellation confirmations, then submit liquidation orders
    even if some cancellations are still pending. Report success only when every
    required liquidation fills completely, all original orders have finished,
    and a fresh broker position request confirms that no positions remain.
    """

    cancellation_timeout = 10.0
    liquidation_timeout = 10.0
    poll_interval = 0.1

    def __init__(self, controller: Controller) -> None:
        self.controller = controller

    async def run(self) -> bool:
        """Execute the reset and report whether it completed."""

        log.warning("Account reset initiated.")
        open_trades = tuple(self.controller.ib.openTrades())
        for trade in open_trades:
            self.controller.cancel(trade)
        pending = await self._wait_for_orders(open_trades, self.cancellation_timeout)
        if pending:
            log.critical(
                "Order cancellations did not complete before reset "
                "liquidation continued: %s",
                pending,
            )

        submissions_accepted = True
        logical_trades: list[ibi.Trade] = []
        logical_contracts: set[int] = set()
        # During a roll the logical Contract may already have moved. Liquidate
        # both physical endpoints from the fresh residual snapshot below.
        rolling = {
            endpoint.conId
            for roll in self.controller.book.rolls.active_signal()
            for endpoint in (roll.old_contract, roll.new_contract)
        }
        for signal_key, state in self.controller.book.positions.by_signal().items():
            if state.contract is not None and state.contract.conId in rolling:
                continue
            if state.filled_quantity and state.contract is not None:
                logical_trade = self.controller.trade(
                    state.contract,
                    _liquidation_order(state.filled_quantity),
                    role=StandardOrderRole.LIQUIDATION,
                    execution_model_name=state.execution_model_name,
                    signal_key=signal_key,
                    position_id=state.position_id,
                )
                if logical_trade is not None:
                    logical_trades.append(logical_trade)
                    logical_contracts.add(state.contract.conId)
                else:
                    submissions_accepted = False
                    log.critical(
                        "Reset liquidation suppressed: "
                        "contract=%s signal=%s quantity=%s",
                        state.contract,
                        signal_key,
                        state.filled_quantity,
                    )

        logical_filled = await self._wait_for_liquidations(logical_trades)
        positions = await self._request_positions("residual discovery")
        if positions is None:
            positions = tuple(self.controller.ib.positions())
        residual_trades: list[ibi.Trade] = []
        for position in positions:
            if position.position and position.contract.conId not in logical_contracts:
                target = self.controller.book.targets.for_holding(position.contract)
                residual_trade = self.controller.trade(
                    position.contract,
                    _liquidation_order(
                        position.position,
                        tif="DAY",
                        outside_rth=True,
                    ),
                    role=StandardOrderRole.LIQUIDATION,
                    execution_model_name=(
                        target.execution_model_name
                        if target is not None
                        else "reset_liquidation"
                    ),
                )
                if residual_trade is not None:
                    residual_trades.append(residual_trade)
                else:
                    submissions_accepted = False
                    log.critical(
                        "Reset residual liquidation suppressed: "
                        "contract=%s quantity=%s",
                        position.contract,
                        position.position,
                    )
        residual_filled = await self._wait_for_liquidations(residual_trades)
        final_positions = await self._request_positions("final flat verification")
        non_flat = [position for position in final_positions or () if position.position]
        if non_flat:
            log.critical("Reset broker positions remain non-flat: %s", non_flat)
        unresolved = [
            trade
            for trade in open_trades
            if not trade.isDone() or cancellation_error(trade)
        ]
        for trade in unresolved:
            log.critical(
                "Reset pre-existing order remains unresolved: "
                "orderId=%s status=%s filled=%s remaining=%s",
                trade.order.orderId,
                trade.orderStatus.status,
                trade.orderStatus.filled,
                trade.orderStatus.remaining,
            )
        return (
            submissions_accepted
            and logical_filled
            and residual_filled
            and not unresolved
            and final_positions is not None
            and not non_flat
        )

    async def _request_positions(self, phase: str) -> tuple[ibi.Position, ...] | None:
        """Request broker authority; an unavailable snapshot cannot prove flatness."""

        timeout = self.controller.broker_request_timeout
        try:
            return tuple(
                await asyncio.wait_for(self.controller.ib.reqPositionsAsync(), timeout)
            )
        except asyncio.TimeoutError:
            log.critical(
                "Reset position request timed out during %s after %ss", phase, timeout
            )
        except Exception as exc:
            log.critical("Reset position request failed during %s: %r", phase, exc)
        return None

    async def _wait_for_orders(
        self, trades: Sequence[ibi.Trade], timeout: float
    ) -> list[int]:
        """Return the IDs still working after a bounded wait."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while pending := [
            trade.order.orderId for trade in trades if not trade.isDone()
        ]:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return pending
            await asyncio.sleep(min(self.poll_interval, remaining))
        return []

    async def _wait_for_liquidations(self, trades: list[ibi.Trade]) -> bool:
        """Require accounted executions for the full size of each submission."""
        # Controller registers before returning. Keep the records across the
        # wait because a paid, completed order can leave Book before we resume.
        orders = []
        for trade in trades:
            info = self.controller.book.orders.match_trade(trade)
            assert info is not None
            orders.append(info)

        await self._wait_for_orders(trades, self.liquidation_timeout)
        complete = True
        for info in orders:
            if info.unsettled or info.remaining_quantity:
                complete = False
                log.critical(
                    "Reset liquidation not fully filled: "
                    "orderId=%s contract=%s status=%s executed=%s requested=%s",
                    info.orderId,
                    info.trade.contract,
                    info.trade.orderStatus.status,
                    info.executed_quantity,
                    abs(info.signed_total_quantity),
                )
        return complete


class EmergencyReset:
    """Cancel pending orders and request position closes with trading disabled.

    Trading is disabled before any broker call. Emergency liquidation bypasses
    normal submission policies, while Controller still owns order registration
    and persistence checks. Completion is not verified and Book is not cleared.
    """

    def __init__(self, controller: Controller) -> None:
        self.controller = controller

    def run(self) -> None:
        """Disable trading and request the emergency reset, propagating failures."""
        self.controller.disable_trading("emergency reset requested (--nuke)")
        for info in self.controller.book.orders.active():
            self.controller.book.request_cancellation(info.trade)
        self.controller.ib.reqGlobalCancel()
        self._close_positions()
        log.critical("Emergency reset requested (--nuke).")

    def _close_positions(self) -> None:
        """Close cached broker positions through Controller's registered submission."""
        for position in self.controller.ib.positions():
            states = self.controller.book.positions.signal_positions_for_contract(
                position.contract
            )
            state = None
            if (
                len(states) == 1
                and states[0].filled_quantity == position.position
                and self.controller.book.rolls.for_signal(states[0].signal_key) is None
            ):
                state = states[0]
            target = self.controller.book.targets.for_holding(position.contract)
            model = target.execution_model_name if target else "nuke_liquidation"
            self.controller._submit_registered_trade(
                position.contract,
                _liquidation_order(position.position),
                role=StandardOrderRole.LIQUIDATION,
                execution_model_name=state.execution_model_name if state else model,
                signal_key=state.signal_key if state is not None else None,
                position_id=state.position_id if state is not None else None,
            )
