"""Current manual close work and unresolved execution evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import ib_insync as ibi

from ..misc import tree
from ..saver import AbstractBaseSaver
from .persistence import PersistenceWriter, utc_now


@dataclass(frozen=True)
class ManualClose:
    """Keep the original owner through the final fill and bracket cancellations."""

    conId: int
    order_id: int
    signal_key: str | None
    position_id: str | None
    original_quantity: float
    account: str
    bracket_ids: tuple[int, ...]
    flat: bool = False

    def encode(self) -> dict[str, Any]:
        """Serialize a pending close using the stored field names."""
        data = asdict(self)
        data["exit_ids"] = data.pop("bracket_ids")
        return data

    @classmethod
    def decode(cls, data: Mapping[str, Any]) -> ManualClose:
        """Restore a pending close and its recorded bracket IDs."""
        fields = dict(data)
        fields["bracket_ids"] = tuple(fields.pop("exit_ids"))
        return cls(**fields)


class ExecutionSafety:
    """Expose pending manual closes and the first fault requiring offline review."""

    def __init__(self, saver: AbstractBaseSaver, writer: PersistenceWriter) -> None:
        self._saver = saver
        self._writer = writer
        self._pending: dict[int, ManualClose] = {}
        self._review: dict[str, Any] | None = None

    @property
    def review_reason(self) -> str | None:
        return self._review["reason"] if self._review else None

    def pending(self) -> tuple[ManualClose, ...]:
        """Return closes still filling or awaiting broker verification."""
        return tuple(self._pending.values())

    def for_signal(self, signal_key: str) -> bool:
        """Check the signal even when a new target names a different expiry."""
        return any(item.signal_key == signal_key for item in self._pending.values())

    def for_contract(self, contract: ibi.Contract) -> ManualClose | None:
        """Return the close reserving this concrete contract."""
        return self._pending.get(contract.conId)

    def _restore(self, document: Mapping[str, Any]) -> None:
        self._review = document["review"]
        for raw in document["pending"]:
            item = ManualClose.decode(raw)
            if not item.conId or item.conId in self._pending or item.order_id >= 0:
                raise ValueError("Invalid pending manual close")
            self._pending[item.conId] = item

    def _save(self) -> None:
        self._writer.save(
            self._saver,
            {
                "state_type": "execution_safety",
                "state_key": "execution_safety:current",
                "scope": "current",
                "review": self._review,
                "pending": [item.encode() for item in self._pending.values()],
            },
        )

    def _put(self, item: ManualClose) -> None:
        self._pending[item.conId] = item
        self._save()

    def _finish(self, item: ManualClose) -> None:
        if item.flat and self._pending.get(item.conId) == item:
            del self._pending[item.conId]
            self._save()

    def _fault(self, reason: str, trade: ibi.Trade, fill: ibi.Fill | None) -> None:
        if self._review is None:
            self._review = {
                "reason": reason,
                "observed_at": utc_now(),
                "trade": tree(trade),
                "fill": tree(fill) if fill else None,
            }
            self._save()
