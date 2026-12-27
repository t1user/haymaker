"""
The purpose of this module is to determine what is (or historically
was) the 'current' futures contract at a given point in time.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import cached_property
from inspect import isabstract
from logging import getLogger
from typing import ClassVar, Self

import ib_insync as ibi
import pandas as pd
import pandas_market_calendars as mcal  # type: ignore
from pandas.tseries.offsets import CustomBusinessDay

from . import misc
from .enums import ActiveNext
from .validators import non_empty_string

log = getLogger(__name__)


def utc_now_naive() -> datetime:
    """Return the current UTC time without timezone information.

    Broker contract dates are timezone-naive, so selectors use a naive UTC
    value to keep comparisons compatible and independent of the host timezone.
    """

    return datetime.now(UTC).replace(tzinfo=None)


# THESE ARE DEFAULTS THAT CAN BE OVERRIDEN IN CLASS INITIALIZATION
# number of business days before last trading day that contract will be rolled
FUTURES_ROLL_BDAYS = 3
# number of business days before roll day when new positions will use next contract
FUTURES_ROLL_MARGIN_BDAYS = 3

nyse_calendar = mcal.get_calendar("NYSE")
nyse_holidays = nyse_calendar.holidays().holidays  # type: ignore
custom_bday = CustomBusinessDay(holidays=nyse_holidays)


class AmbiguousContractError(Exception):
    pass


class NoContractFound(Exception):
    pass


def customize_month_end(month_end: datetime) -> datetime:
    """
    Take :class:`pd.offsets.BusinessMonthEnd` and shift it back if it's a NYSE holiday
    """

    if month_end in nyse_holidays:
        return month_end - custom_bday
    else:
        return month_end


# ################################################################################
# These are used with FutureContractSelector to allow flexibility in selecting
# future contract
# ################################################################################


@dataclass
class AbstractBaseFutureWrapper(ABC):
    """Expose one expiry and the dates used for futures selection.

    Read the wrapper returned by ``selector.nth_contract(index)``.
    Its ``contract`` is the concrete Future. Its reference date depends
    on the instrument's delivery rules.
    """

    # if empty ignored; otherwise only months listed will be included in chain
    active_months: ClassVar[list[int]] = []

    contract: ibi.Future
    # number of business days before last trading day that contract will be rolled
    roll_bdays: int = FUTURES_ROLL_BDAYS

    @property
    @abstractmethod
    def last_trading_day(self) -> datetime:
        """Return the instrument's reference date before the roll offset."""
        ...

    @classmethod
    def from_details(
        cls, details: ibi.ContractDetails, roll_bdays: int = FUTURES_ROLL_BDAYS
    ) -> Self:
        try:
            contract = details.contract
        except AttributeError as e:
            log.exception(e)
            raise
        assert contract
        future_contract = misc.general_to_specific_contract_class(contract)
        try:
            assert isinstance(future_contract, ibi.Future)
        except AssertionError:
            log.error(f"Expected future, got {type(contract)}: {contract=}")
            raise
        return cls(future_contract, roll_bdays)

    @property
    def lastTradeDateOrContractMonth(self) -> datetime:
        return datetime.strptime(self.contract.lastTradeDateOrContractMonth, "%Y%m%d")

    @property
    def expiry_month(self) -> int:
        return self.lastTradeDateOrContractMonth.month

    @property
    def isActiveMonth(self) -> bool:
        if not self.active_months:
            return True
        elif self.expiry_month in self.active_months:
            return True
        else:
            return False

    @property
    def roll_day(self) -> datetime:
        """Return the reference date less the configured business-day offset."""
        return self.last_trading_day - self.roll_bdays * custom_bday

    def __str__(self) -> str:
        return (
            f"<{self.__class__.__name__} {self.contract.localSymbol} {self.roll_day=}>"
        )


@dataclass
class GoldComex(AbstractBaseFutureWrapper):
    """Select even delivery months for GC and MGC using the first notice rule.

    Override ``active_months`` or ``last_trading_day`` in a subclass and
    register it for the intended symbol before constructing a selector.
    """

    active_months: ClassVar[list[int]] = [2, 4, 6, 8, 10, 12]

    @property
    def last_trading_day(self) -> datetime:
        # first notice is the last business day of the month preceding
        # the delivery month, so our last trading day is one day prior
        return (
            customize_month_end(
                self.lastTradeDateOrContractMonth - pd.offsets.BusinessMonthEnd()
            )
            - custom_bday
        )


@dataclass
class SoybeanCbot(AbstractBaseFutureWrapper):

    @property
    def last_trading_day(self) -> datetime:
        # first notice is the last business day of the month preceding
        # the delivery month, so our last trading day is one day prior
        return (
            customize_month_end(
                self.lastTradeDateOrContractMonth - pd.offsets.BusinessMonthEnd()
            )
            - custom_bday
        )


@dataclass
class NG(AbstractBaseFutureWrapper):
    # NOT IN USE
    # should it be used?
    @property
    def last_trading_day(self) -> datetime:
        """
        Trading terminates on the 3rd last business day of the month
        prior to the contract month.
        """
        return (
            self.lastTradeDateOrContractMonth
            - pd.offsets.BusinessMonthEnd()
            - 3 * custom_bday
        )


@dataclass
class EnergyNymex(AbstractBaseFutureWrapper):
    # NOT IN USE
    # CL doesn't need offset

    @property
    def last_trading_day(self) -> datetime:
        # The third business day prior to the 25th calendar day of the
        # month preceding the delivery month (or the third business
        # day prior to the first business day before the 25th, if the
        # 25th is a non-business day).
        previous_month = pd.offsets.MonthEnd().rollback(
            self.lastTradeDateOrContractMonth
        )
        twenty_fifth = pd.offsets.BusinessDay().rollback(
            datetime(previous_month.year, previous_month.month, 25)
        )
        return twenty_fifth - pd.offsets.BusinessDay(3)


@dataclass
class NoOffset(AbstractBaseFutureWrapper):
    # default unless otherwise specified

    @property
    def last_trading_day(self) -> datetime:
        return self.lastTradeDateOrContractMonth


_future_wrappers: dict[str, type[AbstractBaseFutureWrapper]] = {
    "GC": GoldComex,
    "MGC": GoldComex,
    "ZS": SoybeanCbot,
}


def register_future_wrapper(
    symbol: str, wrapper_class: type[AbstractBaseFutureWrapper]
) -> None:
    """Set one symbol's selection rules before building any selectors.

    Call during strategy composition or before constructing a historical
    selector or stitcher. Registration affects future lookups in this process.
    Existing selectors keep their wrappers.

    Args:
        symbol: Exact IB symbol, for example ``"GC"``.
        wrapper_class: Concrete wrapper implementing the reference date and
            optionally restricting eligible months via ``active_months``.
    """
    non_empty_string(symbol, "symbol")
    if symbol != symbol.strip():
        raise ValueError("symbol must have no surrounding whitespace")
    if (
        not isinstance(wrapper_class, type)
        or not issubclass(wrapper_class, AbstractBaseFutureWrapper)
        or isabstract(wrapper_class)
    ):
        raise TypeError("Expected a concrete AbstractBaseFutureWrapper subclass")
    _future_wrappers[symbol] = wrapper_class


def future_wrapper_factory(contract: ibi.Contract) -> type[AbstractBaseFutureWrapper]:
    """Look up the registered wrapper for this symbol, defaulting to NoOffset."""
    return _future_wrappers.get(contract.symbol, NoOffset)


# ######################################################################
# Contract Selectors below
# ######################################################################


class AbstractBaseContractSelector(ABC):
    today = utc_now_naive()  # for testing only

    @classmethod
    @abstractmethod
    def from_details(
        cls, detailsChain: list[ibi.ContractDetails], *args, **kwargs
    ) -> Self: ...

    @property
    @abstractmethod
    def active_contract(self) -> ibi.Contract: ...

    @property
    @abstractmethod
    def next_contract(self) -> ibi.Contract: ...

    @property
    @abstractmethod
    def previous_contract(self) -> ibi.Contract: ...

    def __str__(self) -> str:
        return (
            f"<{self.__class__.__name__} "
            f"active_contract={self.active_contract.localSymbol} "
        )


@dataclass
class DefaultSelector(AbstractBaseContractSelector):
    contractChain: list[ibi.Contract]
    today: datetime = field(default_factory=utc_now_naive, repr=False)

    @classmethod
    def from_details(
        cls, detailsChain: list[ibi.ContractDetails], *args, **kwargs
    ) -> Self:
        return cls(
            [
                misc.general_to_specific_contract_class(details.contract)
                for details in detailsChain
                if (details.contract and details.contract.exchange != "QBALGO")
            ]
        )

    def __post_init__(self):
        if not self.contractChain:
            raise NoContractFound
        elif len(self.contractChain) > 1:
            raise AmbiguousContractError([d for d in self.contractChain])

    @property
    def active_contract(self) -> ibi.Contract:
        return self.contractChain[0]

    @property
    def next_contract(self) -> ibi.Contract:
        return self.active_contract

    @property
    def previous_contract(self) -> ibi.Contract:
        return self.active_contract


@dataclass
class ContFutureSelector(DefaultSelector):
    pass


@dataclass
class FutureSelector(AbstractBaseContractSelector):
    """Select eligible futures expiries for one date.

    Use the initialized ``atom.contract_selector`` in a strategy.
    Inspect ``all_contracts`` for eligible months including past expiries.
    Query the registry for full qualification membership.
    """

    # all dates are not timezone aware because that's how they come
    # from broker
    futuresChain: list[AbstractBaseFutureWrapper]
    roll_bdays: int = FUTURES_ROLL_BDAYS
    roll_margin_bdays: int = FUTURES_ROLL_MARGIN_BDAYS
    today: datetime = field(default_factory=utc_now_naive, repr=False)

    def __post_init__(self):
        if not self.futuresChain:
            raise NoContractFound("No Future contracts found.")
        for future_wrapper in self.futuresChain:
            assert isinstance(future_wrapper, AbstractBaseFutureWrapper)

    @classmethod
    def from_details(
        cls,
        detailsChain: list[ibi.ContractDetails],
        roll_bdays: int = FUTURES_ROLL_BDAYS,
        roll_margin_bdays: int = FUTURES_ROLL_MARGIN_BDAYS,
        today: datetime | None = None,
        _future_wrapper_factory=future_wrapper_factory,  # for testing
        *args,
        **kwargs,
    ) -> Self:
        """Build a selector from qualified futures details for one series.

        Args:
            detailsChain: Contract details in expiry order.
            roll_bdays: Business days before the wrapper's reference date.
            roll_margin_bdays: Weekdays before ACTIVE rolls to advance NEXT.
            today: Naive UTC selection time. Defaults to the current UTC time.
        """
        try:
            contract = detailsChain[0].contract
        except IndexError:
            raise NoContractFound("Passed detailsChain is empty!")
        assert contract
        future_wrapper = _future_wrapper_factory(contract)
        return cls(
            [
                future_wrapper.from_details(details, roll_bdays)
                for details in detailsChain
                if details.contract.exchange != "QBALGO"  # type: ignore
            ],
            roll_bdays,
            roll_margin_bdays,
            today or utc_now_naive(),
        )

    @classmethod
    def from_contracts(
        cls,
        futuresChain: list[ibi.Future],
        roll_bdays: int = FUTURES_ROLL_BDAYS,
        roll_margin_bdays: int = FUTURES_ROLL_MARGIN_BDAYS,
        today: datetime | None = None,
        _future_wrapper_factory=future_wrapper_factory,  # for testing
    ) -> Self:
        """Build a selector from the futures used for historical prices.

        Args:
            futuresChain: Qualified futures for one series in expiry order.
            roll_bdays: Business days before the wrapper's reference date.
            roll_margin_bdays: Weekdays before ACTIVE rolls to advance NEXT.
            today: Naive UTC selection time. Defaults to the current UTC time.
        """
        try:
            future_wrapper = _future_wrapper_factory(futuresChain[0])
        except IndexError:
            raise NoContractFound("Passed detailsChain is empty!")

        return cls(
            [future_wrapper(future, roll_bdays) for future in futuresChain],
            roll_bdays,
            roll_margin_bdays,
            today or utc_now_naive(),
        )

    @cached_property
    def contracts(self) -> list[AbstractBaseFutureWrapper]:
        """Return eligible wrappers with a future roll day, starting at ACTIVE."""
        return [c for c in self.all_contracts if c.roll_day > self.today]

    @cached_property
    def all_contracts(self) -> list[AbstractBaseFutureWrapper]:
        """Return the wrappers for eligible months in roll order, including past ones."""
        return sorted(
            [c for c in self.futuresChain if c.isActiveMonth],
            key=lambda x: x.roll_day,
        )

    @cached_property
    def past_contracts(self) -> list[AbstractBaseFutureWrapper]:
        """Return eligible wrappers whose roll day has arrived, in roll order."""
        return [c for c in self.all_contracts if c.roll_day <= self.today]

    @cached_property
    def date_ranges(self) -> dict[ibi.Future, tuple[datetime, datetime]]:
        """Return a tuple of contract, start, end date for which contract is valid"""
        # this is used to determine typical timedelta between roll
        # dates of subsequent contracts
        roll_dates_timedeltas = []
        output = {}
        # starting at second contract get start and end dates
        for first, second in zip(self.all_contracts[:-1], self.all_contracts[1:]):
            output[second.contract] = first.roll_day, second.roll_day
            roll_dates_timedeltas.append(second.roll_day - first.roll_day)
        roll_timedelta = (
            min(roll_dates_timedeltas)
            if len(roll_dates_timedeltas) > 1
            else timedelta(days=30)
        )
        first_contract = self.all_contracts[0]
        # maintaining key order here, keys must be guaranteed to be sorted
        return {
            first_contract.contract: (
                first_contract.roll_day - roll_timedelta,
                first_contract.roll_day,
            ),
            **output,
        }

    @cached_property
    def date_ranges_next(self) -> dict[ibi.Future, tuple[datetime, datetime]]:
        """Return contract ranges shifted to the NEXT selection boundary.

        NEXT changes to the succeeding contract ``roll_margin_bdays`` before
        ACTIVE rolls. Without a successor NEXT stays on the last eligible
        contract through its normal ACTIVE range.
        """

        margin = pd.offsets.BusinessDay(self.roll_margin_bdays)
        last = self.all_contracts[-1].contract
        return {
            contract: (start - margin, stop if contract == last else stop - margin)
            for contract, (start, stop) in self.date_ranges.items()
        }

    def date_ranges_for(
        self, which_contract: ActiveNext
    ) -> dict[ibi.Future, tuple[datetime, datetime]]:
        """Choose the same history boundaries for bar requests and stitching.

        Args:
            which_contract: The streamer's ACTIVE or NEXT role.
        """
        if which_contract is ActiveNext.ACTIVE:
            return self.date_ranges
        if which_contract is ActiveNext.NEXT:
            return self.date_ranges_next
        raise ValueError("Historical selection requires ACTIVE or NEXT")

    @property
    def bdays_till_roll(self) -> int:
        """Count weekdays after today through the ACTIVE roll date."""
        return len(
            pd.bdate_range(
                self.today, self._active_contract().roll_day, inclusive="right"
            )
        )

    def nth_contract(self, index: int) -> AbstractBaseFutureWrapper:
        """Return an exact eligible chain member; zero denotes ACTIVE.

        Unlike NEXT, index one always requests the following eligible expiry.
        The returned wrapper exposes ``contract``, ``roll_day`` and expiry data.

        Raises:
            ValueError: If index is negative.
            TypeError: If index is not an integer (booleans are not indices).
            IndexError: If that maturity is unavailable. No silent clamping.
        """
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("Contract index must be an integer")
        if index < 0:
            raise ValueError("Contract index must not be negative")
        return self.contracts[index]

    def _active_contract(self) -> AbstractBaseFutureWrapper:
        return self.nth_contract(0)

    def _next_contract(self) -> AbstractBaseFutureWrapper:
        return (
            self._active_contract()
            if self.bdays_till_roll > self.roll_margin_bdays
            else self.nth_contract(min(1, len(self.contracts) - 1))
        )

    def _previous_contract(self) -> AbstractBaseFutureWrapper:
        try:
            return self.past_contracts[-1]
        except IndexError:
            # if not available return current contract
            return self._active_contract()

    @property
    def active_contract(self) -> ibi.Future:
        """
        Contract currently considered on-the-run according to ``roll_bdays``
        and the roll date supplied by :class:`AbstractBaseFutureWrapper`.
        """
        return self._active_contract().contract

    @property
    def next_contract(self) -> ibi.Future:
        """Return ACTIVE until the early-entry margin.

        Inside the margin return the next eligible Future, falling back
        to ACTIVE if the chain has no later member.
        """
        return self._next_contract().contract

    @property
    def previous_contract(self) -> ibi.Future:
        """
        If available, return contract that most recently ceased to
        be current; otherwise return current contract.

        Previous contract is available if object initialized with full
        contract chain including active as well as expired contracts.
        """
        return self._previous_contract().contract

    def __str__(self) -> str:
        return (
            f"<{self.__class__.__name__} "
            f"active_contract={self.active_contract.localSymbol} "
            f"next_contract={self.next_contract.localSymbol}>"
        )


def selector_factory(
    details_list: list[ibi.ContractDetails],
    futures_roll_bdays: int = FUTURES_ROLL_BDAYS,
    futures_roll_margin_bdays: int = FUTURES_ROLL_MARGIN_BDAYS,
    today: datetime | None = None,  # for testing only
) -> AbstractBaseContractSelector:
    first_details_instance = details_list[0]
    contract = first_details_instance.contract
    assert contract
    selector_class, args = {
        "CONTFUT": (ContFutureSelector, ()),
        "FUT": (
            FutureSelector,
            (
                futures_roll_bdays,
                futures_roll_margin_bdays,
            ),
        ),
    }.get(contract.secType, (DefaultSelector, ()))
    return selector_class.from_details(details_list, today=today, *args)  # type: ignore
