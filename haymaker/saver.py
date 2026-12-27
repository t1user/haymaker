from __future__ import annotations

import csv
import logging
import pickle
from abc import ABC, abstractmethod
from collections.abc import Collection
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pymongo  # type: ignore
from bson.codec_options import CodecOptions  # type: ignore

from .async_wrappers import SyncQueueRunner, make_async
from .misc import default_path, name_str

log = logging.getLogger(__name__)


class AbstractBaseSaver(ABC):
    """
    Api for saving data during trading/simulation.
    """

    @abstractmethod
    def save(self, data: Any, /, *args: Any) -> None: ...

    @abstractmethod
    def read(self, key=None, /, *args: Any) -> Any: ...

    def has_orders(self) -> bool:
        """Check for any order without loading history when metadata is missing."""
        raise NotImplementedError

    def replace_book(self, document: dict[str, Any], expected: str | None) -> None:
        """Replace one Book document at the expected revision or retry its own revision.

        A missing expected revision requires an insert. Raise on conflict or
        unacknowledged writes. Book reads must return aware UTC dates.
        """
        raise NotImplementedError

    def clear_book_marker(self, key: str, revision: str) -> None:
        """Delete a matching Book marker and raise unless one deletion is confirmed."""
        raise NotImplementedError

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}"
            f"({', '.join([f'{k}={v}' for k, v in self.__dict__.items()])})"
        )


class AbstractBaseFileSaver(AbstractBaseSaver):
    _suffix = ""

    def __init__(
        self,
        name: str,
        folder: str = "",
        use_timestamp: bool = True,
        base_directory: str = "ib_data",
    ) -> None:
        if base_directory == "ib_data":
            self.path = default_path(folder)
        else:
            self.path = default_path(folder, base_directory=base_directory)
        self.name = name
        self.timestamp = datetime.now(timezone.utc) if use_timestamp else None

    def _file(self, *args) -> str:
        return (
            f"{self.path}/"
            f"{name_str(self.name, *args, timestamp=self.timestamp)}"
            f".{self._suffix}"
        )

    def __str__(self) -> str:
        return f"{self.__class__.__qualname__}({self.path}, {self.name})"


class PickleSaver(AbstractBaseFileSaver):
    _suffix = "pickle"

    def save(self, data: Any, /, *args: str) -> None:
        if isinstance(data, pd.DataFrame):
            data.to_pickle(self._file(*args))
        else:
            with open(self._file(*args), "wb") as f:
                pickle.dump(data, f)

    def read(self, name: str | None = None, /, *args: Any) -> Any:
        if name is None:
            raise ValueError("name must be a string, not None")
        with open(self._file(name), "rb") as f:
            return pickle.load(f)


class CsvSaver(AbstractBaseFileSaver):
    _suffix = "csv"

    def __init__(
        self,
        name: str,
        folder: str = "",
        use_timestamp: bool = True,
        base_directory: str = "ib_data",
    ) -> None:
        super().__init__(name, folder, use_timestamp, base_directory)
        self._fieldnames: list[str] | None = None

    @property
    def file_path(self) -> Path:
        """Return the CSV path for rows saved without a per-row suffix."""
        return Path(self._file())

    def _path_exists(self, *args: str) -> bool:
        return Path(self._file(*args)).exists()

    def _create_header(self, keys: Collection, *args: str) -> None:
        with open(self._file(*args), "w") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()

    def save(self, data: dict[str, Any], /, *args: str) -> None:
        if not self._path_exists(*args):
            self._create_header(data.keys(), *args)

        with open(self._file(*args), "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data.keys())
            writer.writerow(data)

    def save_many(
        self, data: list[dict[str, Any]], /, *args: str, override=True
    ) -> None:
        if not data:
            raise ValueError("Cannot save empty data list")
        if override or not self._path_exists(*args):
            self._create_header(data[0].keys())
        with open(self._file(*args), "a") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            for item in data:
                writer.writerow(item)

    def read(self, name: str | None = None, /, *args) -> list[dict[str, Any]]:
        if name is None:
            raise ValueError("name must be a string, not None")
        with open(self._file(*args), newline="") as f:
            reader = csv.DictReader(f)
            return list(reader)


def create_order_indexes(collection: Any) -> None:
    """Provision Book indexes before trading or writing converted orders."""
    collection.create_index([("orderId", 1)], unique=True)
    collection.create_index(
        [("terminated", 1)], partialFilterExpression={"terminated": False}
    )
    reference_filter = {"generated_reference": True, "orderRef": {"$gt": ""}}
    indexes = collection.index_information()
    existing = indexes.get("orderRef_1", {})
    if (
        not existing.get("unique")
        or existing.get("partialFilterExpression") != reference_filter
    ):
        collection.create_index(
            [("orderRef", 1)], unique=True, partialFilterExpression=reference_filter
        )


class MongoSaver(AbstractBaseSaver):
    def __init__(
        self,
        collection: str,
        query_key: str | None = None,
        client: pymongo.MongoClient | None = None,
        database: str = "test_data",
        *,
        tz_aware: bool = False,
    ) -> None:
        """
        `query_key` if for type of records that need to be recalled
        and updated, this key will be used to identify the record (of
        course it's possible to find any record with standard pymongo
        methods, this is just a helper for a typical task done by Haymaker).

        Set ``tz_aware=True`` for accounting collections: Mongo dates represent
        UTC instants and Book requires aware datetimes on restoration. This
        changes only this collection's decoding, not a shared client's settings.
        """
        if client is None:
            self.client = pymongo.MongoClient()
        else:
            self.client = client

        self.db = self.client[database]
        self.collection = self.db[collection]
        if tz_aware:
            self.collection = self.collection.with_options(
                codec_options=CodecOptions(tz_aware=True)
            )
        self.query_key = query_key

        if self.query_key == "orderId" and tz_aware:
            create_order_indexes(self.collection)
        elif self.query_key:
            # `query_key` has to be unique, subsequent writes to the same key
            # have to be updates
            self.collection.create_index([(self.query_key, 1)], unique=True)
        else:
            self.collection.create_index([("timestamp", -1)])

    def has_orders(self) -> bool:
        return self.collection.find_one({}, {"_id": 1}) is not None

    def replace_book(self, document: dict[str, Any], expected: str | None) -> None:
        """Apply a guarded absolute replacement, bypassing best-effort save."""
        key = self.query_key
        if (
            key not in ("orderId", "state_key")
            or not document.get(key)
            or (key == "orderId" and type(document[key]) is not int)
            or (key == "state_key" and not isinstance(document[key], str))
            or "_id" in document
        ):
            raise ValueError("Missing or incorrect Book key")
        revision = document["revision"]
        if not isinstance(revision, str) or not revision:
            raise ValueError("Missing Book revision")
        # A retry can match its own operation. On first insert a different
        # resident revision must collide with the unique natural key.
        query: dict[str, Any] = {key: document[key], "revision": revision}
        if expected is not None:
            query["revision"] = {"$in": [expected, revision]}
        result = self.collection.replace_one(query, document, upsert=expected is None)
        if not result.acknowledged or not (
            result.matched_count == 1
            or (expected is None and result.upserted_id is not None)
        ):
            raise RuntimeError(
                f"Unconfirmed Book replacement for {key}={document[key]}"
            )

    def clear_book_marker(self, key: str, revision: str) -> None:
        """Clear only the marker prepared by this operation."""
        if self.query_key != "state_key" or key not in (
            "pending_write_targets",
            "reset_in_progress",
        ):
            raise ValueError("Invalid Book marker")
        result = self.collection.delete_one({"state_key": key, "revision": revision})
        if not result.acknowledged or result.deleted_count != 1:
            raise RuntimeError(f"Unconfirmed Book marker deletion for {key}")

    def save(self, data: dict[str, Any], /, *args) -> None:
        try:
            if self.query_key and (key := data.get(self.query_key)):
                # higher priority wins, if no priority given, later write wins
                # for two writes with equal priority later one wins
                try:
                    self.collection.update_one(
                        {
                            self.query_key: key,
                            "$or": [
                                {"priority": {"$lte": data.get("priority", 0)}},
                                {"priority": {"$exists": False}},
                            ],
                        },
                        {"$set": data},
                        upsert=True,
                    )
                except pymongo.errors.DuplicateKeyError:
                    # mongo didn't find an object with hired priority in db
                    # so it tried to upsert and hit a duplicate
                    # it doesn't matter, it just means object we're trying to
                    # save has lower priority so should be ignored
                    log.debug(
                        f"Ignoring lower priority update for {self.query_key}={key}, "
                        f"priority={data.get('priority', 0)}"
                    )

            else:
                self.collection.insert_one(data)  # noqa
        except Exception:
            log.exception("Error saving data to MongoDB")
            log.debug(f"Data that caused error: {data}")
            raise

    def read(self, key: dict | None = None, /, *args) -> Any:
        if key is None:
            key = {}
        return list(self.collection.find(key))

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(db={self.db}, collection={self.collection})"


class MongoLatestSaver(MongoSaver):
    """Read latest document from mongodb collection."""

    def read(self, *args) -> dict:
        log.debug(f"{self} will read latest.")
        try:
            data = self.collection.find_one({}, sort=[("timestamp", -1)])
            # this is what it was before update, remove if new version works
            # data = self.collection.find_one(
            #     {"$query": {}, "$orderby": {"$natural": -1}}
            # )
        except Exception:
            log.exception(Exception)
            raise
        return data or {}


class AsyncSaveManager:
    """
    Abstract away the process of perfoming asynchronous save and read
    operations.  Works as a wrapper for a saver object.  Every saver
    has its own async queue, as savers are critical services.
    """

    def __init__(self, saver: AbstractBaseSaver, name: str = ""):
        self.saver = saver
        name = f"saver_{name}" if name else "saver"
        self._queue = SyncQueueRunner(name)

    def save(self, *args: Any) -> None:
        # save is fire and forget
        self._queue.enqueue(self.saver.save, *args)

    async def read(self, *args: Any) -> Any:
        # you don't want to proceed until you get the result
        return await make_async(self.saver.read, *args)

    def __repr__(self) -> str:
        return f"{self.__class__.__qualname__}({self.saver!r})"
