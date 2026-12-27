import asyncio
import logging
import signal
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import ib_insync as ibi

from .async_wrappers import (
    QueueRunner,
    cancel_background_tasks,
)
from .logging import setup_asyncio_logging
from .supervisor import ConnectionSettings, ConnectionSupervisor

log = logging.getLogger(__name__)


class Runtime(Protocol):
    """Application runtime managed by the shared process runner."""

    @property
    def ib(self) -> ibi.IB:
        """Return the broker connection owned by this runtime."""

    def bind_supervisor(
        self,
        request_restart: Callable[[str], bool | None],
        connection_unavailable: asyncio.Event,
    ) -> None:
        """Receive supervisor restart and connection lifecycle controls."""

    async def start(self) -> None:
        """Start or resume work after a usable IB connection is available."""

    async def stop(self, reason: str) -> None:
        """Release active work before the supervisor reconnects or exits."""

    async def close(self) -> None:
        """Release runtime-owned resources before application shutdown."""


@dataclass
class App:
    """Run one application runtime under broker connection supervision.

    ``App`` is the process-level runner shared by live trading and the
    dataloader. It creates and binds the connection supervisor, owns the
    top-level asyncio event loop, handles graceful ``SIGTERM`` requests, and
    coordinates final runtime, task, and queue cleanup.

    Attributes:
        runtime: Workload implementing the shared runtime lifecycle protocol.
        settings: Broker connection and recovery settings for the supervisor.
        supervisor: Connection supervisor created and bound during
            initialization.
    """

    runtime: Runtime = field(repr=False)
    settings: ConnectionSettings
    supervisor: ConnectionSupervisor = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.supervisor = ConnectionSupervisor(
            self.runtime.ib, self.runtime, self.settings
        )
        self.runtime.bind_supervisor(
            self.supervisor.request_restart,
            self.supervisor.connection_unavailable,
        )
        log.debug("App initialized: %s", self)

    async def _run(self) -> None:
        """Run the supervisor and complete process-level async cleanup."""

        loop = asyncio.get_running_loop()
        setup_asyncio_logging(loop)

        def request_sigterm_stop() -> None:
            """Request graceful cleanup; a second SIGTERM uses Linux defaults."""

            loop.remove_signal_handler(signal.SIGTERM)
            self.supervisor.stop()

        loop.add_signal_handler(signal.SIGTERM, request_sigterm_stop)
        try:
            await self.supervisor.run()
        finally:
            try:
                await self.runtime.close()
            finally:
                try:
                    await cancel_background_tasks()
                finally:
                    try:
                        await QueueRunner.close_all()
                    finally:
                        loop.remove_signal_handler(signal.SIGTERM)

    def run(self, *, runner: asyncio.Runner | None = None) -> None:
        """Run the workload, reusing the verified --zero connection's loop if supplied."""
        log.debug("Initializing connection supervisor.")
        try:
            if runner is None:
                asyncio.run(self._run())
            else:
                runner.run(self._run())
        except KeyboardInterrupt:
            log.info("Keyboard interrupt received; stopping application.")

    def __str__(self) -> str:
        """Return a compact application description suitable for logs."""

        return f"App<client_id={self.settings.client_id}, runtime={self.runtime!s}>"
