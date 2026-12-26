"""Ordered, confirmed Book changes and cold recovery of absolute replacements."""

import asyncio
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
from typing import Any
from uuid import uuid4

from bson import BSON  # type: ignore[import-untyped]

from ..async_wrappers import (
    QueueProcessingError,
    QueueShutdownPolicy,
    SyncQueueRunner,
    finish_on_cancel,
)
from ..saver import AbstractBaseSaver

DEFAULT_ORDER_COLLECTION_NAME = "orders"
DEFAULT_STATE_COLLECTION_NAME = "state"
_PENDING = "pending_write_targets"
_RESET = "reset_in_progress"
_MAX_BYTES = 16 * 1024 * 1024 - 1024  # Leave room for Mongo's generated _id.
_STATE_IDS = {
    "execution_safety": "scope",
    "signal_execution": "signal_key",
    "contract_execution": "contract_spec_key",
    "book": "scope",
    "portfolio": "portfolio_key",
    "roll": "series_key",
}
Document = dict[str, Any]
Destination = tuple[str, str | int]


BOOK_SCHEMA_VERSION = 3


def book_metadata(
    *,
    mode: str | None = None,
    auto_roll_futures: bool = True,
    account: str | None = None,
    reset_at: datetime | None = None,
) -> Document:
    """Identify a current Book even before strategy composition or account verification."""
    return {
        "state_type": "book",
        "state_key": "book:current",
        "scope": "current",
        "schema_version": BOOK_SCHEMA_VERSION,
        "execution_mode": mode,
        "auto_roll_futures": auto_roll_futures,
        "account": account,
        "reset_at": reset_at,
    }


def utc_now() -> datetime:
    """Return an aware timestamp for an accounting state mutation."""
    return datetime.now(timezone.utc)


def _destination(collection: str, document: Mapping[str, Any]) -> Destination:
    if collection == "orders":
        key = document.get("orderId")
        if type(document.get("terminated")) is not bool:
            raise ValueError("Invalid Book termination flag")
        if type(key) is not int or not key:
            raise ValueError("Invalid Book orderId")
        return collection, key
    kind = document.get("state_type")
    if collection != "state" or kind not in _STATE_IDS:
        raise ValueError(f"Unknown Book state_type: {kind!r}")
    identity = document.get(_STATE_IDS[kind])
    key = document.get("state_key")
    if kind in {"execution_safety", "book"} and identity != "current":
        raise ValueError("Invalid Book state scope")
    if not identity or key != f"{kind}:{identity}":
        raise ValueError("Invalid Book state_key")
    return collection, key


def _revision(value: Any) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("Missing or invalid Book revision")
    return value


def _digest(targets: list[Document]) -> str:
    """Detect damaged or incomplete replacements before replay changes storage."""
    return sha256(BSON.encode({"targets": targets})).hexdigest()


def _rank(target: Document) -> int:
    if target["collection"] == "orders":
        return 0
    return 2 if target["document"]["state_type"] == "roll" else 1


class PersistenceWriter:
    """Collect final values on the loop and commit one change per queue item."""

    def __init__(
        self,
        orders: AbstractBaseSaver,
        state: AbstractBaseSaver,
        *,
        auto_roll_futures: bool = True,
    ) -> None:
        self.auto_roll_futures = auto_roll_futures
        self._stores = {"orders": orders, "state": state}
        self._queue: SyncQueueRunner | None = None
        self._failure: Exception | None = None
        self.on_failure: Callable[[str], None] | None = None
        self._changes: dict[Destination, Document] | None = None
        self._continuations: list[Callable[[], None]] = []
        self._revisions: dict[Destination, str] = {}
        self._provenance: dict[Destination, Document] = {}
        self.on_confirm: Callable[[int, dict[int, bool]], None] | None = None
        self.recovery_sequence = 0
        self.sequence = 0
        self.acknowledged = 0
        self.required: dict[int, int] = {}

    def remember(self, collection: str, document: Mapping[str, Any]) -> None:
        """Seed the next write guard from a restored document."""
        destination = _destination(collection, document)
        self._revisions[destination] = _revision(document.get("revision"))
        # Absolute replacements must retain evidence added by offline conversion.
        if "migration_key" in document:
            self._provenance[destination] = {
                name: deepcopy(document[name])
                for name in (
                    "migration_key",
                    "migration_id",
                    "source_database",
                    "source_collection",
                    "source_id",
                    "source_fingerprint",
                    "legacy_accounted_exec_ids",
                )
                if name in document
            }

    def forget_order(self, key: int) -> None:
        """Release guards only after the final revision has committed."""
        self.required.pop(key, None)
        self._revisions.pop(("orders", key), None)
        self._provenance.pop(("orders", key), None)

    def check_identity(self, marker: Mapping[str, Any]) -> None:
        """Reject incompatible target addresses before restoring or replaying writes."""
        if (
            marker.get("schema_version") != BOOK_SCHEMA_VERSION
            or marker.get("state_type") != "book"
        ):
            raise ValueError(
                "Unsupported Book schema. Recover unfinished work with its original version "
                "and review existing targets before cutover."
            )
        saved = marker.get("auto_roll_futures")
        if saved is not self.auto_roll_futures:
            raise ValueError(
                f"Book auto_roll_futures={saved!r} conflicts with futures.auto_roll_futures="
                f"{self.auto_roll_futures}. Recover with the original setting and settle "
                "all work before switching to a fresh Book."
            )

    def recover(self, *, replay: bool = True) -> None:
        """Finish a prepared operation before any owner reads its collection."""
        state = self._stores["state"]
        if state.read({"state_key": _RESET}):
            raise RuntimeError(
                "Interrupted Book reset requires offline completion and fresh broker flatness verification"
            )
        slots = state.read({"state_key": _PENDING})
        if not slots and replay:
            # Ordinary restore checks the marker in its single state read.
            return
        markers = state.read({"state_key": "book:current"})
        if len(markers) > 1:
            raise ValueError("Ambiguous Book schema marker")
        if markers:
            self.check_identity(markers[0])
        if not slots:
            return
        if not replay:
            raise RuntimeError(
                "A pending Book write requires startup with restoration enabled"
            )
        if len(slots) != 1:
            raise ValueError("Ambiguous pending Book write")
        slot = dict(slots[0])
        slot.pop("_id", None)
        revision = _revision(slot.get("revision"))
        targets = slot.get("targets")
        if (
            set(slot) != {"state_key", "revision", "targets", "digest"}
            or slot["state_key"] != _PENDING
            or not isinstance(targets, list)
            or len(targets) < 2
            or len(BSON.encode(slot)) > _MAX_BYTES
        ):
            raise ValueError("Malformed pending Book write")
        seen: set[Destination] = set()
        for target in targets:
            if not isinstance(target, dict) or set(target) != {
                "collection",
                "key",
                "expected",
                "document",
            }:
                raise ValueError("Malformed pending Book target")
            document = target["document"]
            if (
                not isinstance(document, dict)
                or "_id" in document
                or document.get("revision") != revision
            ):
                raise ValueError("Invalid pending Book replacement")
            destination = _destination(target["collection"], document)
            if destination in seen or target["key"] != destination[1]:
                raise ValueError("Invalid pending Book destination")
            seen.add(destination)
            if destination == ("state", "book:current"):
                # The first operation can include the only copy of the marker.
                self.check_identity(document)
            expected = target["expected"]
            if expected is not None and _revision(expected) == revision:
                raise ValueError("Invalid prior revision")
        if slot["digest"] != _digest(targets):
            raise ValueError("Damaged pending Book write")
        if targets != sorted(targets, key=_rank):
            raise ValueError("Unordered pending Book write")
        if not markers and ("state", "book:current") not in seen:
            raise ValueError("Missing Book schema marker")
        self._apply(targets, revision, _PENDING)

    def enable_async(self) -> None:
        """Use one critical queue after synchronous restoration is complete."""
        self.check_writable()
        if self._queue is not None:
            return
        self._queue = SyncQueueRunner(
            "Book", shutdown_policy=QueueShutdownPolicy.DRAIN, max_failures=1
        )

    def order_confirmed(self, order_id: int) -> bool:
        """A halted writer cannot confirm a mutation that failed before enqueue."""
        return (
            self._failure is None
            and self.required.get(order_id, 0) <= self.acknowledged
        )

    def check_writable(self) -> None:
        """Reject work after an earlier persistence failure or queue shutdown."""
        if self._failure is not None:
            raise QueueProcessingError("Book persistence has halted") from self._failure
        if self._queue is not None:
            self._queue.check_accepting_work()

    @contextmanager
    def operation(self, *, reset: bool = False) -> Iterator[None]:
        """Coalesce nested owner changes by natural key until the outer call returns."""
        if self._changes is not None:
            yield
            return
        self.check_writable()
        self._changes = {}
        callbacks: list[Callable[[], None]] = []
        try:
            yield
            if self._changes:
                changes = self._changes
                # Synchronous confirmations can submit a separate final marker.
                self._changes = None
                callbacks, self._continuations = self._continuations, []
                self._submit(changes, reset, callbacks)
        except Exception as exc:
            if self._changes or self._changes is None:
                self._fail(exc)
            raise
        finally:
            self._changes = None
            self._continuations.clear()
        if self._queue is None:
            # Synchronous confirmation has returned and the operation is closed.
            for callback in callbacks:
                callback()

    def after_confirmation(self, callback: Callable[[], None]) -> None:
        """Attach work to the sequence assigned at the outer operation boundary."""
        if not self._changes:
            raise RuntimeError("Confirmation requires a pending Book write")
        self._continuations.append(callback)

    def save(self, saver: AbstractBaseSaver, document: Document) -> None:
        """Capture a replacement, including standalone single-owner writes."""
        with self.operation():
            assert self._changes is not None
            collection = "orders" if saver is self._stores["orders"] else "state"
            self._changes[_destination(collection, document)] = document

    def _submit(
        self,
        changes: dict[Destination, Document],
        reset: bool,
        callbacks: list[Callable[[], None]],
    ) -> None:
        metadata: Destination = ("state", "book:current")
        if metadata not in self._revisions and metadata not in changes:
            changes[metadata] = book_metadata(auto_roll_futures=self.auto_roll_futures)
        revision = uuid4().hex
        targets = []
        total_bytes = 0
        for destination, value in changes.items():
            collection, key = destination
            document = {
                **self._provenance.get(destination, {}),
                **deepcopy(value),
                "revision": revision,
            }
            size = len(BSON.encode(document))
            total_bytes += size
            if size > _MAX_BYTES:
                raise ValueError("Book replacement exceeds BSON limit")
            targets.append(
                dict(
                    collection=collection,
                    key=key,
                    expected=self._revisions.get(destination),
                    document=document,
                )
            )
        targets.sort(key=_rank)
        marker = None
        if len(targets) > 1:
            # Avoid serializing a large reset as a single oversized BSON object.
            if total_bytes <= _MAX_BYTES:
                marker = {
                    "state_key": _PENDING,
                    "revision": revision,
                    "targets": targets,
                    "digest": _digest(targets),
                }
            if marker is None or len(BSON.encode(marker)) > _MAX_BYTES:
                if not reset:
                    raise ValueError("Indivisible Book operation exceeds BSON limit")
                marker = {"state_key": _RESET, "revision": revision}
        self.sequence += 1
        sequence = self.sequence
        orders: dict[int, bool] = {}
        for destination in changes:
            self._revisions[destination] = revision
            if destination[0] == "orders":
                order_id = int(destination[1])
                orders[order_id] = changes[destination]["terminated"]
                self.required[order_id] = sequence
            elif str(destination[1]).startswith(("roll:", "execution_safety:")):
                self.recovery_sequence = sequence

        def complete(error: Exception | None) -> None:
            if error is not None:
                self._fail(error)
            else:
                self.acknowledged = sequence
                if self.on_confirm and self._failure is None:
                    try:
                        self.on_confirm(sequence, orders)
                    except Exception as exc:
                        self._fail(exc)
                        raise
                if self._queue is not None and self._failure is None:
                    for callback in callbacks:
                        asyncio.get_running_loop().call_soon(callback)

        if self._queue is None:
            self._commit(targets, revision, marker)
            complete(None)
        else:
            self._queue.enqueue_confirmed(
                self._commit, complete, targets, revision, marker
            )

    def _commit(
        self, targets: list[Document], revision: str, marker: Document | None
    ) -> None:
        if marker is not None:
            self._stores["state"].replace_book(marker, None)
        self._apply(targets, revision, marker["state_key"] if marker else None)

    def _apply(
        self, targets: list[Document], revision: str, marker: str | None
    ) -> None:
        for target in targets:
            self._stores[target["collection"]].replace_book(
                target["document"], target["expected"]
            )
        if marker:
            self._stores["state"].clear_book_marker(marker, revision)

    def _fail(self, error: Exception) -> None:
        if self._failure is None:
            self._failure = error
            if self.on_failure:
                self.on_failure("Book persistence failed")

    async def close(self) -> None:
        """Drain accepted writes and loop acknowledgements before returning."""
        if self._queue is not None:
            await finish_on_cancel(self._queue.close())
        if self._failure is not None:
            self.check_writable()
