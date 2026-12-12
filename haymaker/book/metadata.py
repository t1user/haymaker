"""Lossless decision values inside Book's BSON documents."""

from collections.abc import Iterator, Mapping
from datetime import date, datetime, time
from typing import Any

import ib_insync as ibi
import numpy as np
from bson import BSON, Int64  # type: ignore[import-untyped]
from bson.errors import InvalidDocument  # type: ignore[import-untyped]

from ..misc import tree

_DATES = {
    "__date__": date.fromisoformat,
    "__datetime__": datetime.fromisoformat,
    "__time__": time.fromisoformat,
}
_RESERVED = set(ibi.__all__) | _DATES.keys()


def encode_metadata(value: Any, depth: int = 0) -> Any:
    """Copy decision data without tree's fallback conversion to strings."""
    if depth > 64:
        raise ValueError("Decision metadata exceeds 64 levels")
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str) or "\0" in key or key in _RESERVED:
                raise ValueError(f"Invalid decision metadata key: {key!r}")
            result[key] = encode_metadata(item, depth + 1)
        return result
    if isinstance(value, list):
        return [encode_metadata(item, depth + 1) for item in value]
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        value = value.item()
    if value is None or type(value) in (str, bytes, int, float, bool):
        return value
    if type(value) in (datetime, date, time):
        return {f"__{type(value).__name__}__": tree(value)}
    raise ValueError(f"Unsupported decision metadata value: {type(value).__name__}")


def decode_metadata(value: Any) -> Any:
    """Decode only tagged dates. Literal ISO strings and 'None' stay strings."""
    if isinstance(value, Int64):
        return int(value)
    if isinstance(value, dict):
        if len(value) == 1:
            key = next(iter(value))
            if key in _DATES:
                return _DATES[key](value[key])
        return {key: decode_metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode_metadata(item) for item in value]
    return value


class DecisionMetadata(Mapping[str, Any]):
    """Keep the accepted snapshot private and return detached values on access."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        if not isinstance(data, Mapping):
            raise TypeError("Decision metadata must be a mapping")
        self._data = encode_metadata(data)
        try:
            size = len(BSON.encode(self._data))
        except (InvalidDocument, OverflowError, UnicodeError) as exc:
            raise ValueError("Invalid BSON decision metadata") from exc
        if size > 1_048_576:
            raise ValueError("Decision metadata exceeds 1 MiB")

    def __getitem__(self, key: str) -> Any:
        return decode_metadata(self._data[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)
