"""Haymaker live and dataloader command entrypoints."""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType
from typing import cast

import ib_insync as ibi

from .app import App, Runtime
from .async_wrappers import QueueRunner
from .book.live import LiveBookStorage
from .config import (
    DataloaderCommand,
    DataloaderConfig,
    LiveConfig,
    LiveCommand,
    load_dataloader_config,
    load_live_config,
    parse_dataloader_args,
    parse_live_args,
)
from .controller.reset import execute_reset, verify_flat
from .databases import MongoService
from .dataloader.runtime import DataloaderRuntime
from .logging import setup_logging, shutdown_logging_queue
from .runtime import LiveRuntime
from .supervisor import ConnectionSettings

log = logging.getLogger(__name__)


def load_user_module(module_path: str | Path) -> ModuleType:
    """Load one user strategy module from a filesystem path.

    Args:
        module_path: Python file containing strategy pipeline construction.

    Returns:
        Imported module object.

    Raises:
        FileNotFoundError: If ``module_path`` does not exist.
        ImportError: If the module cannot be loaded from the provided path.
    """

    path = Path(module_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Strategy module not found: {path}")

    parent = str(path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)

    module_name = f"haymaker_user_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load strategy module from: {path}")

    module = importlib.util.module_from_spec(spec)
    had_previous_module = module_name in sys.modules
    previous_module = sys.modules.get(module_name)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if had_previous_module:
            sys.modules[module_name] = cast(ModuleType, previous_module)
        else:
            sys.modules.pop(module_name, None)
        raise
    return module


def _build_live_runtime(
    config: LiveConfig, module_path: str | Path
) -> tuple[Runtime, ConnectionSettings]:
    """Build a complete live runtime, then import its strategy module."""

    connection = ConnectionSettings.from_mapping(config.connection)
    runtime = LiveRuntime(config)
    load_user_module(module_path)
    return runtime, connection


def _build_dataloader_runtime(
    config: DataloaderConfig,
) -> tuple[Runtime, ConnectionSettings]:
    """Build the configured standalone dataloader runtime."""

    connection = ConnectionSettings.from_mapping(config.connection)
    return DataloaderRuntime(config), connection


def _run_account_action(command: LiveCommand, config: LiveConfig) -> None:
    """Connect once, before importing user code or opening accounting storage."""
    settings = ConnectionSettings.from_mapping(config.connection)
    timeout = config.controller["broker_request_timeout"]
    ib = ibi.IB()
    options = dict(config.storage.mongodb.client)
    if command.action == "reset":
        for key in ("serverSelectionTimeoutMS", "connectTimeoutMS", "socketTimeoutMS"):
            options.setdefault(key, int(timeout * 1000))
    storage = LiveBookStorage(config, MongoService(options))
    with asyncio.Runner() as runner:
        try:
            runner.run(
                ib.connectAsync(
                    settings.host,
                    settings.port,
                    clientId=settings.client_id,
                    timeout=settings.connect_timeout,
                )
            )
            if command.action == "reset":
                try:
                    runner.run(execute_reset(ib, storage, timeout))
                finally:
                    runner.run(QueueRunner.close_all())
                return

            assert command.module_path is not None
            if not command.module_path.is_file():
                raise FileNotFoundError(
                    f"Strategy module not found: {command.module_path}"
                )
            runner.run(verify_flat(ib, timeout))
            storage.archive()
            runtime = LiveRuntime(config, ib=ib, mongo_service=storage.mongo)
            load_user_module(command.module_path)
            App(runtime, settings).run(runner=runner)
        finally:
            if ib.isConnected():
                ib.disconnect()


def _run_live(command: LiveCommand, config: LiveConfig) -> None:
    """Run one merged live configuration through the shared application."""

    logging_options = dict(config.logging)
    logging_options.pop("log_broker", None)
    try:
        setup_logging(
            **logging_options,
            base_directory=config.storage.base_directory,
        )
    except Exception:
        if command.action != "reset":
            raise
        logging.basicConfig()
        log.exception(
            "Cannot configure live logging. Continuing emergency liquidation."
        )
    try:
        if command.action is not None:
            _run_account_action(command, config)
            return
        assert command.module_path is not None
        runtime, connection = _build_live_runtime(config, command.module_path)
        App(runtime, connection).run()
    finally:
        shutdown_logging_queue()


def _run_dataloader(command: DataloaderCommand, config: DataloaderConfig) -> None:
    """Run one merged dataloader configuration through the shared application."""

    del command
    setup_logging(
        **dict(config.logging),
        base_directory=config.storage.base_directory,
    )
    try:
        runtime, connection = _build_dataloader_runtime(config)
        App(runtime, connection).run()
    finally:
        shutdown_logging_queue()


def main(argv: list[str] | None = None) -> None:
    """Run a strategy or perform an explicit account action."""

    command = parse_live_args(list(sys.argv[1:] if argv is None else argv))
    _run_live(command, load_live_config(command))


def dataloader_main(argv: list[str] | None = None) -> None:
    """Run the dataloader with explicit dataloader configuration."""

    command = parse_dataloader_args(list(sys.argv[1:] if argv is None else argv))
    _run_dataloader(command, load_dataloader_config(command))
