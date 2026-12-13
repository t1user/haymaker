"""Bounded Flex Web Service v3 requests for execution CSVs."""

from __future__ import annotations

import asyncio
import os
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from http.client import HTTPSConnection
from urllib.parse import urlencode
from xml.etree import ElementTree

from .config import FlexSettings
from .flex_csv import FlexExecution, FlexInputError, parse_flex_csv

_HOST = "ndcdyn.interactivebrokers.com"
_PATH = "/AccountManagement/FlexWebService/"
_MAX_BYTES = 8 * 1024 * 1024
_GENERATIONS: deque[float] = deque(maxlen=10)
_GENERATION_LOCK = threading.Lock()


class FlexServiceError(Exception):
    """The service failed or returned an unexpected response."""


class FlexTokenError(FlexServiceError):
    """The process token is missing, invalid or expired."""


class FlexTimeout(FlexServiceError):
    """A request or the overall operation exceeded its time budget."""


class FlexPending(FlexTimeout):
    """The report was still pending at the polling deadline."""


def _get(endpoint: str, query: str, timeout: float) -> bytes:
    # Construct the authenticated path only inside the worker. HTTPSConnection
    # never follows a redirect or uses a URL supplied by the service.
    token = os.environ.get("IBKR_FLEX_TOKEN", "")
    if not token.strip():
        raise FlexTokenError("Missing Flex token")
    params = urlencode({"t": token, "q": query, "v": 3})
    connection = HTTPSConnection(_HOST, timeout=timeout)
    try:
        connection.request(
            "GET", f"{_PATH}{endpoint}?{params}", headers={"User-Agent": "Haymaker"}
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise FlexServiceError("Flex HTTPS request failed")
            expected = response.length
            data = response.read(_MAX_BYTES + 1)
            if expected is not None and len(data) < min(expected, _MAX_BYTES + 1):
                raise FlexServiceError("Incomplete Flex response")
            return data
    finally:
        connection.close()


def _status(data: bytes) -> str | None:
    """Return a generation reference or None for a pending statement."""
    if len(data) > 65536 or b"<!" in data:
        raise FlexInputError("Invalid Flex status XML")
    try:
        root = ElementTree.fromstring(data.decode("utf-8-sig"))
    except (ElementTree.ParseError, UnicodeError, ValueError):
        raise FlexInputError("Invalid Flex status XML") from None
    if root.tag != "FlexStatementResponse" or len(root.findall("Status")) != 1:
        raise FlexInputError("Invalid Flex status")
    status = root.findtext("Status")
    if status == "Success" and len(root.findall("ReferenceCode")) == 1:
        reference = root.findtext("ReferenceCode")
        if reference and reference.strip() and root.find("ErrorCode") is None:
            return reference
    if status in ("Fail", "Warn") and len(root.findall("ErrorCode")) == 1:
        code = root.findtext("ErrorCode")
        if code in ("1012", "1015"):
            raise FlexTokenError("Invalid or expired Flex token")
        if code in ("1004", "1019"):
            return None
        raise FlexServiceError("Flex service rejected the request")
    raise FlexInputError("Invalid Flex status")


def _statement(
    data: bytes, account: str, report_timezone: str
) -> tuple[FlexExecution, ...] | None:
    if data.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"<"):
        if _status(data) is not None:
            raise FlexInputError("Expected a Flex CSV report")
        return None
    return parse_flex_csv(
        data, account=account, report_timezone=report_timezone, source="web"
    )


class FlexClient:
    """Fetch reports on explicit request. Reuse the client across retries.

    Args:
        settings: Validated live Flex settings.
        transport: Blocking request function taking the endpoint name,
            query ID or reference, and socket timeout in seconds.
        clock: Monotonic clock for pacing and elapsed time.
        sleep: Asynchronous delay for pacing and polling.
    """

    def __init__(
        self,
        settings: FlexSettings,
        *,
        transport: Callable[[str, str, float], bytes] = _get,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.settings = settings
        self._transport = transport
        self._clock = clock
        self._sleep = sleep
        # Only timestamps in the same clock domain can share a budget.
        self._generations = (
            _GENERATIONS if clock is time.monotonic else deque(maxlen=10)
        )

    def _generation_delay(self) -> float:
        # Reserve at worker start. Jobs queued behind other blocking work
        # can otherwise start together even if submitted a second apart.
        starts = self._generations
        with _GENERATION_LOCK:
            now = self._clock()
            earliest = starts[-1] + 1 if starts else now
            if len(starts) == 10:
                earliest = max(earliest, starts[0] + 60)
            if earliest > now:
                return earliest - now
            starts.append(now)
            return 0

    def _attempt(self, endpoint: str, query: str, end: float) -> bytes | float:
        timeout = end - self._clock()
        if timeout <= 0:
            raise FlexTimeout("Flex deadline exceeded")
        if endpoint == "SendRequest" and (delay := self._generation_delay()):
            return delay
        try:
            return self._transport(endpoint, query, timeout)
        except TimeoutError:
            raise FlexTimeout("Flex request timed out") from None
        except FlexTokenError:
            raise FlexTokenError("Missing Flex token") from None
        except Exception:
            # Even socket and HTTP parsing exceptions can include the request
            # target or arbitrary response bytes.
            raise FlexServiceError("Flex request failed") from None

    async def _request(self, endpoint: str, query: str, end: float) -> bytes:
        while True:
            start = self._clock()
            stop = min(start + self.settings.request_timeout, end)
            async with asyncio.timeout(stop - start):
                result = await asyncio.to_thread(self._attempt, endpoint, query, stop)
            if self._clock() >= stop:
                raise FlexTimeout("Flex request timed out")
            if isinstance(result, bytes):
                if len(result) > _MAX_BYTES:
                    raise FlexInputError("Flex response exceeds the size limit")
                return result
            if self._clock() + result >= end:
                raise FlexTimeout("Flex generation pacing exceeds deadline")
            await self._sleep(result)

    async def fetch(self, account: str) -> tuple[FlexExecution, ...]:
        """Generate one report and poll for its execution rows.

        Args:
            account: Verified account expected on every row.

        Returns:
            Parsed rows, possibly empty. Inspect row issues before use.

        Raises:
            FlexServiceError: For disabled requests, token or service failures,
                timeouts or a report still pending at the deadline.
            FlexInputError: For malformed or oversized reports.
        """
        settings = self.settings
        if (
            not settings.enabled
            or not settings.query_id
            or not settings.report_timezone
        ):
            raise FlexServiceError("Flex requests are disabled")
        end = self._clock() + settings.deadline
        try:
            async with asyncio.timeout(settings.deadline):
                data = await self._request("SendRequest", settings.query_id, end)
                reference = await asyncio.to_thread(_status, data)
                if reference is None:
                    raise FlexServiceError("Flex generation returned no reference")
                while True:
                    data = await self._request("GetStatement", reference, end)
                    rows = await asyncio.to_thread(
                        _statement, data, account, settings.report_timezone
                    )
                    if rows is not None:
                        if self._clock() >= end:
                            raise FlexTimeout("Flex deadline exceeded")
                        return rows
                    if self._clock() + 1 >= end:
                        raise FlexPending("Flex report still pending")
                    await self._sleep(1)
        except TimeoutError:
            raise FlexTimeout("Flex deadline exceeded") from None
