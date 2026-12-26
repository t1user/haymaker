from __future__ import annotations

import datetime as dt
import itertools
import logging
import random
import string
from collections import UserDict
from dataclasses import fields
from decimal import ROUND_HALF_DOWN, ROUND_HALF_UP, Decimal
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Literal

import ib_insync as ibi
import pandas as pd

if TYPE_CHECKING:
    from .book.orders import FillRecord

log = logging.getLogger(__name__)


def fill_matches_trade(
    trade: ibi.Trade,
    fill: ibi.Fill | FillRecord,
    *,
    accepted_perm_id: int = 0,
    accepted_order_id: int = 0,
) -> bool:
    """Include Book's accepted identity when the incoming Trade is sparse."""
    order, execution = trade.order, fill.execution
    perm_id = accepted_perm_id or order.permId or trade.orderStatus.permId
    if order.permId not in (0, perm_id) or trade.orderStatus.permId not in (0, perm_id):
        return False
    if perm_id and execution.permId:
        return perm_id == execution.permId
    order_id = accepted_order_id or order.orderId or trade.orderStatus.orderId
    if order.orderId not in (0, order_id) or trade.orderStatus.orderId not in (
        0,
        order_id,
    ):
        return False
    return bool(order_id) and order_id == execution.orderId


def valid_trade_fill(
    trade: ibi.Trade,
    fill: ibi.Fill | FillRecord,
    *,
    accepted_perm_id: int = 0,
    accepted_order_id: int = 0,
) -> bool:
    """Exclude IB placeholders and foreign fills, retaining diagnostics in logs.

    IB can attach old executions to a new Trade after order numbering resets.
    Empty executions are distinct from real executions awaiting commissions.
    """
    if not fill.execution.execId and not fill.execution.shares:
        reason = "empty execution"
    elif not fill_matches_trade(
        trade,
        fill,
        accepted_perm_id=accepted_perm_id,
        accepted_order_id=accepted_order_id,
    ):
        reason = "foreign execution"
    else:
        return True
    log.error(
        "Ignoring %s: orderId=%s clientId=%s permId=%s execution=%s",
        reason,
        accepted_order_id or trade.order.orderId or trade.orderStatus.orderId,
        trade.order.clientId,
        accepted_perm_id or trade.order.permId or trade.orderStatus.permId,
        fill.execution,
    )
    return False


def action(signal: int) -> str:
    """
    Convert numerical trade direction signal (-1, or 1) to string
    ('BUY' or 'SELL').
    """
    assert signal in (-1, 1), f"Invalid trade signal {signal}"

    return "BUY" if signal == 1 else "SELL"


def action_to_signal(action: str) -> Literal[-1, 1]:
    assert action.upper() in ("BUY", "SELL"), "Invalid trade action"
    return 1 if action == "BUY" else -1


def reverse_action(action: str) -> Literal["BUY", "SELL"]:
    assert action.upper() in ("BUY", "SELL"), "Invalid order action"
    return "BUY" if action == "SELL" else "SELL"


class Sigact(str, Enum):
    """
    Signal action.  Indication from a strategy what kind of action is
    required.

    NOT IN USE
    """

    OPEN = "OPEN"
    CLOSE = "CLOSE"
    REVERSE = "REVERSE"


Lock = Literal[-1, 0, 1]
Signal = Literal[-1, 0, 1]
Action = Literal["OPEN", "CLOSE", "REVERSE"]
Callback = Callable[[ibi.Trade], None]


class Counter:
    """
    Generate a string of consecutive numbers preceded by a character
    string, which is very unlikely to be repeated after multiple class
    re-instantiations.
    """

    counter_seed = itertools.count(1, 1).__next__

    def __init__(self, number_of_letters=5, number_of_numbers=6):
        self.counter = itertools.count(
            100000 * self.counter_seed(), 1  # type: ignore
        ).__next__
        self.character_string = "".join(
            random.choices(string.ascii_letters, k=number_of_letters)
        )

    def __call__(self) -> str:
        return f"{self.character_string}{self.counter()}"


COUNTER = Counter()


def round_tick(price: float | Decimal, tick_size: float) -> float:
    """Round to the nearest tick, choosing the lower price on a tie."""
    tick = Decimal(str(tick_size))
    ticks = Decimal(str(price)) / tick
    rounding = ROUND_HALF_DOWN if ticks >= 0 else ROUND_HALF_UP
    return float(ticks.to_integral_value(rounding=rounding) * tick)


def sign(x: float) -> Literal[-1, 0, 1]:
    return 0 if x == 0 else -1 if x < 0 else 1


# ###### Serializer ########


def tree(obj):
    """
    Convert object to a tree of lists, dicts and simple values.
    The result can be serialized to JSON.
    """
    if isinstance(obj, (bool, float, int, str, bytes)):
        return obj
    elif isinstance(obj, (dt.date, dt.time)):
        return obj.isoformat()
    elif isinstance(obj, (dict, UserDict)):
        return {k: tree(v) for k, v in obj.items()}
    elif ibi.util.isnamedtupleinstance(obj):
        return {
            obj.__class__.__qualname__: {f: tree(getattr(obj, f)) for f in obj._fields}
        }
    elif isinstance(obj, (list, tuple, set)):
        return [tree(i) for i in obj]
    elif ibi.util.is_dataclass(obj):  # type: ignore
        return {
            obj.__class__.__qualname__: tree(  # type: ignore
                ibi.util.dataclassNonDefaults(obj)
            )
        }
    else:
        return str(obj)


# ###### De-serializer ########


def decode_tree(obj: Any) -> Any:
    """
    Convert simple values created with :func:`.tree` back to orginal objects.

    """

    obj_list = ibi.__all__

    def process_value(
        value: Any,
    ) -> bool | int | float | bytes | list | dt.datetime | str | None:
        if isinstance(value, dict):
            v = process_dict(value)
            return v
        elif isinstance(value, (bool, int, float, bytes)):
            return value
        elif isinstance(value, list):
            return [process_value(i) for i in value]
        elif isinstance(value, str):
            if value == "None":
                return None
            try:
                return dt.datetime.fromisoformat(value)
            except ValueError:
                return value
        else:
            return value

    def process_key(k: str, v: Any) -> Any:
        if k in obj_list:
            # `Order` subclassess will get errors on some values
            # so making sure to use only the superclass
            if k.endswith("Order"):
                k = "Order"
            obj = eval(f"ibi.{k}")
            # `Contract` must be created using its `create` staticmethod
            obj = getattr(obj, "create", None) or obj
            return obj(**v)
        else:
            return k

    def process_dict(d: dict) -> Any:
        output = {}
        for k, v in d.items():
            if k == "TradeLogEntry":
                timestamp = v["time"]
                if isinstance(timestamp, str):
                    timestamp = dt.datetime.fromisoformat(timestamp)
                return ibi.TradeLogEntry(**{**v, "time": timestamp})
            value_ = process_value(v) if k != "lastTradeDateOrContractMonth" else v
            key_ = process_key(k, value_)
            if isinstance(key_, str):
                output[key_] = value_
            else:
                return key_
        return output

    return process_value(obj)


def default_path(*dirnames: str, base_directory: str = "ib_data") -> str:
    """
    Return path created by joining  ~/ib_data/ and recursively all dirnames
    If the path doesn't exist create it.
    """
    home = Path.home()
    path = Path(home, base_directory, *dirnames)
    path.mkdir(exist_ok=True, parents=True)
    return str(path)


def trade_fill_price(trade: ibi.Trade) -> float:
    return weighted_average(
        *[(fill.execution.price, fill.execution.shares) for fill in trade.fills]
    )


def weighted_average(*values: tuple[float, float]) -> float:
    """
    Return weighted average of `values`.

    Args:
    values - tuple of (value, weight)

    """
    running_multiples = 0.0
    running_total = 0.0
    for i, k in values:
        running_multiples += i * k
        running_total += k
    try:
        return running_multiples / running_total
    except ZeroDivisionError:
        return 0


class AsyncCachedProperty:
    """
    Implementation of :meth:`functools.cached_property` for
    asynchronous methods.
    """

    def __init__(self, getter):
        self.getter = getter

    def __set_name__(self, owner, name) -> None:
        self.private_name = "_" + name

    async def __get__(self, obj, objtype=None):
        return getattr(obj, self.private_name, None) or await self._get_attribute(obj)

    async def _get_attribute(self, obj):
        value = await self.getter(obj)
        setattr(obj, self.private_name, value)
        return value


def async_cached_property(func):
    """
    Decorator for couroutines only.

    Run couroutine :meth:`func` once, cache return value and on
    subsequent calls return the cached value.
    """
    return AsyncCachedProperty(func)


def contractAsTuple(contract: ibi.Contract) -> tuple:

    if not isinstance(contract, ibi.Contract):
        raise TypeError(f"Object {contract} is not a `Contract`")
    return tuple(
        (field.name, getattr(contract, field.name))
        for field in fields(contract)
        if field.name != "comboLegs"
    )


def general_to_specific_contract_class(contract: ibi.Contract) -> ibi.Contract:
    assert isinstance(contract, ibi.Contract), "this function works only with Contracts"
    contract_kwargs = ibi.util.dataclassNonDefaults(contract)
    if contract_kwargs["secType"] == "CONTFUT":
        del contract_kwargs["secType"]
        return ibi.Future(**contract_kwargs)
    elif type(contract) != ibi.Contract:  # noqa
        return contract
    else:
        return ibi.Contract.create(**ibi.util.dataclassAsDict(contract))


def make_df_timezone_aware(
    df: pd.DataFrame,
    existing_timezone: str = "Europe/Warsaw",
    target_timezone: str = "UTC",
) -> pd.DataFrame:
    """
    Convert DataFrame with naive datetime index from existing
    (default: Europe/Warsaw) to target (default: UTC) timezone.

    Args:
    ----

    df: DataFrame with naive datetime index in `existing_timezone`
    timezone existing_timezone: timezone in which

    timezone-naive: `df` is

    target_timezone: timezone in which `df` should be


    Returns:
    -------

    DataFrame with timezone-aware index.
    """
    # Create a copy to avoid modifying original
    target_df = df.copy()

    # Localize the naive index to Europe/Warsaw, then convert to UTC
    target_df.index = target_df.index.tz_localize(  # type: ignore
        existing_timezone
    ).tz_convert(target_timezone)

    return target_df


def is_timezone_aware(df: pd.DataFrame) -> bool:
    """Check if dataframe is timezone aware."""
    dt_obj = df.index[-1]
    return dt_obj.tzinfo is not None and dt_obj.tzinfo.utcoffset(dt_obj) is not None


def name_str(
    name: str, *args: str, timestamp: dt.datetime | None = None, join_str: str = "_"
) -> str:
    """
    Helper method to generate file/collection names based on passed arguments.

    Args:
    -----

    name - file/collection name

    *args - additional strings to be concatenated with `name`

    use_timestamp - if True timestamp (of when the object was instantiated rather
    than the time of every save) will be added after the name

    join_str - symbol used to join strings

    This `name_str` can be used by :meth:`.save`to build filename,
    database collection name, key-value store key, etc.
    """
    if timestamp:
        args_str = join_str.join((name, *args, timestamp.strftime("%Y%m%d_%H_%M")))
    else:
        args_str = join_str.join((name, *args))
    return args_str


def concat_dfs(*dfs: pd.DataFrame) -> pd.DataFrame:
    """
    Concatenate sequence of dfs, cleaning duplicate values if any and
    ensuring series is monotonously increasing.

    De-duplication will keep later values.
    """
    df = pd.concat(dfs)
    return df[~df.index.duplicated()].sort_index()


def format_timestamp(dt_input: dt.datetime | str) -> dt.datetime:
    """Converts a datetime or date string to a Python datetime.

    Supported string formats:
    - YYYYMMDD (e.g., 20260101)
    - YYYYMMDD HH:MM:SS TZ (e.g., 20260101 15:30:00 UTC)
    - ISO format (e.g., 2026-01-01, or with time/TZ like 2026-01-01T15:30:00Z)

    If the object is naive (no timezone), it localizes it to UTC.
    If it already has a timezone, it preserves it.
    """
    # 1. Handle case if it's already a datetime object
    if isinstance(dt_input, dt.datetime):
        dt_ = dt_input

    # 2. Handle strings
    elif isinstance(dt_input, str):
        # Handle YYYYMMDD format (exactly 8 digits)
        if dt_input.isdigit() and len(dt_input) == 8:
            dt_ = dt.datetime.strptime(dt_input, "%Y%m%d")

        # Handle YYYYMMDD HH:MM:SS TZ
        elif len(dt_input) >= 17 and dt_input[:8].isdigit() and dt_input[8] == " ":
            dt_ = dt.datetime.strptime(dt_input[:17], "%Y%m%d %H:%M:%S")
            if "UTC" in dt_input[17:].upper() or "Z" in dt_input[17:].upper():
                dt_ = dt_.replace(tzinfo=dt.timezone.utc)

        else:
            # Catch-all: Handles 'YYYY-MM-DD', with or without time & offsets
            dt_ = dt.datetime.fromisoformat(dt_input.replace("Z", "+00:00"))

    else:
        raise TypeError(f"Unsupported type {type(dt_input)}. Expected datetime or str.")

    # 3. Check and apply timezone fallback
    if dt_.tzinfo is None:
        return dt_.replace(tzinfo=dt.timezone.utc)

    return dt_
