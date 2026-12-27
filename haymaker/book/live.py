"""Live Book storage shared by strategy startup and one-shot account actions."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote
from uuid import uuid4

from ..blotter import blotter_destination, blotter_factory
from ..config.settings import LiveConfig
from ..databases import MongoService
from ..saver import CsvSaver, MongoSaver
from .core import Book
from .persistence import (
    DEFAULT_ORDER_COLLECTION_NAME,
    DEFAULT_STATE_COLLECTION_NAME,
    _RESET,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True, repr=False)
class LiveBookStorage:
    """Open or archive the configured accounting stores without a strategy graph."""

    config: LiveConfig
    mongo: MongoService

    @property
    def database(self) -> str:
        name = self.config.storage.mongodb.database
        if not name:
            raise ValueError("storage.mongodb.database is required for Mongo savers")
        return name

    @property
    def state(self) -> str:
        return self.config.book.get(
            "state_collection_name", DEFAULT_STATE_COLLECTION_NAME
        )

    @property
    def orders(self) -> str:
        return self.config.book.get(
            "order_collection_name", DEFAULT_ORDER_COLLECTION_NAME
        )

    @property
    def guard(self) -> Path:
        """Block ordinary startup even if Mongo was down during liquidation."""
        name = quote(f"{self.database}.{self.state}", safe="")
        return (
            Path.home() / self.config.storage.base_directory / f".{name}.reset-pending"
        )

    def begin_action(self) -> bool:
        """Block startup before liquidation or archiving. Return False for a prior guard."""
        self.guard.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.guard.touch(exist_ok=False)
        except FileExistsError:
            return False
        return True

    def block_restart(self) -> None:
        """Also block a different host using this Book when Mongo is reachable."""
        state = self.mongo.mongo_client()[self.database][self.state]
        result = state.update_one(
            {"state_key": _RESET},
            {"$setOnInsert": {"revision": uuid4().hex}},
            upsert=True,
        )
        if not result.acknowledged:
            raise RuntimeError("MongoDB did not confirm the restart guard")

    def open(self, *, for_reset: bool = False) -> Book:
        """Restore accounting for normal startup or post-liquidation reconciliation."""
        if not for_reset and self.guard.exists():
            raise RuntimeError(
                "Incomplete account action. Verify the account offline and use --zero."
            )
        options = dict(self.config.book)
        options.pop("order_collection_name", None)
        options.pop("state_collection_name", None)
        if options.get("save_async", True) is not True:
            raise ValueError("Live book.save_async must be true")
        database = self.database
        client = self.mongo.mongo_client()
        blotter = blotter_factory(
            self.config.blotter,
            base_directory=self.config.storage.base_directory,
            mongo_client=self.mongo.mongo_client,
            database=database,
        )
        return Book(
            order_saver=MongoSaver(
                self.orders,
                query_key="orderId",
                client=client,
                database=database,
                tz_aware=True,
            ),
            state_saver=MongoSaver(
                self.state,
                query_key="state_key",
                client=client,
                database=database,
                tz_aware=True,
            ),
            blotter=blotter,
            auto_roll_futures=self.config.futures.get("auto_roll_futures", True),
            restore=True,
            **options,
        )

    def archive(self) -> None:
        """Move the active Book and blotter aside after broker flatness is verified.

        Work on raw collection names. Even constructing a saver could try to
        create a unique index on invalid data. Renames are individually atomic,
        so keep startup blocked until every destination has been moved.
        """
        names = [self.state, self.orders]
        backend, options = blotter_destination(self.config.blotter)
        csv = None
        if backend == "mongo":
            names.append(options["collection"])
        elif backend == "csv":
            csv = CsvSaver(
                **options, base_directory=self.config.storage.base_directory
            ).file_path
        if len(set(names)) != len(names):
            raise ValueError("Book and blotter require distinct collections")
        database = self.mongo.mongo_client()[self.database]
        existing = set(database.list_collection_names())
        suffix = datetime.now(timezone.utc).strftime("_zeroed_%Y%m%dT%H%M%S%fZ")
        self.begin_action()
        # Move state first. If interrupted, the original orders cannot be
        # restored without the Book identity in that collection.
        for name in names:
            if name in existing:
                database[name].rename(name + suffix, dropTarget=False)
                log.warning("Archived %s as %s", name, name + suffix)
        if csv is not None and csv.exists():
            target = csv.with_stem(csv.stem + suffix)
            if target.exists():
                raise FileExistsError(target)
            csv.rename(target)
            log.warning("Archived blotter as %s", target)
        self.guard.unlink()
