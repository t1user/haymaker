"""Synthetic execution CSVs and offline Flex Web Service tests."""

from __future__ import annotations

import asyncio
import csv
import io
import threading
import traceback
from datetime import UTC, date, datetime
from decimal import Decimal
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlsplit

import pytest

from haymaker import flex
from haymaker.config import ConfigError, FlexSettings, load_live_config, parse_live_args
from haymaker.flex import (
    FlexClient,
    FlexPending,
    FlexServiceError,
    FlexTimeout,
    FlexTokenError,
)
from haymaker.flex_csv import FlexInputError, parse_flex_csv

ACCOUNT = "TEST001"
ZONE = "Europe/Warsaw"
PRIVATE = "sensitive-test-marker"
SETTINGS = FlexSettings(enabled=True, query_id="00123", report_timezone=ZONE)
SUCCESS = b"""<FlexStatementResponse><Status>Success</Status>
<ReferenceCode>000777</ReferenceCode><url>https://untrusted.invalid/</url>
</FlexStatementResponse>"""


def failure(code: int, status: str = "Fail") -> bytes:
    return (
        f"<FlexStatementResponse><Status>{status}</Status><ErrorCode>{code}</ErrorCode>"
        f"<ErrorMessage>{PRIVATE}</ErrorMessage></FlexStatementResponse>"
    ).encode()


ROW = {
    "ClientAccountID": ACCOUNT,
    "AccountAlias": "",
    "Model": "",
    "CurrencyPrimary": "USD",
    "AssetClass": "FUT",
    "Symbol": "ABC",
    "Description": 'Future, "ABC"',
    "Conid": "987",
    "ListingExchange": "TEST",
    "Multiplier": "10",
    "Expiry": "20261231",
    "TradeID": "003",
    "OrderID": "000001",
    "ExecID": "test.01.01",
    "BrokerageOrderID": "0098765432109876543210",
    "OrderReference": "0008",
    "OrigTradeID": "",
    "OrderTime": "20261207235959",
    "Date/Time": "20261208000001",
    "ReportDate": "20261209",
    "TradeDate": "20261209",
    "Exchange": "TEST",
    "Buy/Sell": "SELL",
    "Quantity": "-2",
    "Price": "45810,25",
    "Amount": "",
    "Proceeds": "",
    "Commission": "-4,02",
    "CommissionCurrency": "USD",
    "Tax": "",
    "Code": "C;P",
    "OrderType": "STP",
    "IsAPIOrder": "Y",
    "LevelOfDetail": "EXECUTION",
    "TransactionType": "ExchTrade",
}


def report(*rows: dict[str, str], trailer: bool = False) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(ROW)
    for changes in rows:
        writer.writerow((ROW | changes).values())
    if trailer:
        writer.writerow([])
        writer.writerow([""] * len(ROW))
        writer.writerow(["query id", PRIVATE])
        writer.writerow(["token", PRIVATE] + [""] * (len(ROW) - 2))
    return stream.getvalue().encode()


def parse(data: bytes):
    return parse_flex_csv(data, account=ACCOUNT, report_timezone=ZONE)


def assert_redacted(error: BaseException, caplog: pytest.LogCaptureFixture) -> None:
    diagnostic = "".join(traceback.format_exception(error)) + caplog.text
    for value in (
        PRIVATE,
        "https://",
        "?t=",
        "<ErrorMessage>",
        ROW["BrokerageOrderID"],
    ):
        assert value not in diagnostic


def test_local_report_preserves_evidence_and_discards_trailers(caplog):
    assert len(ROW) == 35
    data = report(
        *({"ExecID": f"test.{n:02}.01", "OrderReference": "0" * n} for n in range(8)),
        trailer=True,
    )
    rows = parse(b"\xef\xbb\xbf" + data)
    assert len(rows) == 8
    assert all(not row.issues for row in rows)
    first = rows[0]
    assert first.account == ACCOUNT
    assert (first.source, first.line, first.con_id) == ("file", 2, 987)
    assert first.report_order_id == "000001"
    assert first.brokerage_order_id == ROW["BrokerageOrderID"]
    assert first.exec_id == "test.00.01"
    assert first.order_reference == ""
    assert rows[-1].order_reference == "0000000"
    assert first.side == "SELL" and first.quantity == Decimal("-2")
    assert first.price == Decimal("45810.25")
    assert first.commission == Decimal("-4.02") and first.commission_currency == "USD"
    assert first.realized_pnl is None
    assert first.order_type == "STP" and first.code == "C;P"
    assert first.report_timezone == ZONE
    assert (
        first.raw_time == "20261208000001" and first.raw_order_time == "20261207235959"
    )
    assert first.time_utc == datetime(2026, 12, 7, 23, 0, 1, tzinfo=UTC)
    assert first.order_time_utc == datetime(2026, 12, 7, 22, 59, 59, tzinfo=UTC)
    assert first.trade_date == date(2026, 12, 9)
    assert PRIVATE not in repr(rows) + caplog.text


def test_column_order_and_correction_without_original():
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    row = ROW | {"ExecID": "test.01.02"}
    writer.writerow(reversed(row))
    writer.writerow(reversed(row.values()))
    (execution,) = parse(stream.getvalue().encode())
    assert execution.issues == {"correction"}
    assert execution.exec_id == "test.01.02"
    assert execution.quantity == Decimal("-2")


def test_decimal_signs_absent_fees_and_exact_references():
    reference = "a" * 32
    a, b = parse(
        report(
            {"Commission": "", "CommissionCurrency": "", "OrderReference": reference},
            {
                "ExecID": "second",
                "Buy/Sell": "BUY",
                "Quantity": "+0.125",
                "Price": "1.234567890123456789",
                "Commission": "0",
            },
        )
    )
    assert (
        a.order_reference == reference
        and a.commission is None
        and a.commission_currency is None
    )
    assert b.commission == Decimal(0)
    assert b.quantity == Decimal("0.125") and b.price == Decimal("1.234567890123456789")


@pytest.mark.parametrize(
    "change",
    [
        {"ClientAccountID": "OTHER"},
        {"ExecID": ""},
        {"Conid": "0"},
        {"Conid": "1.0"},
        {"Quantity": "0"},
        {"Quantity": "2"},
        {"Buy/Sell": "BUY"},
        {"Buy/Sell": "X"},
        {"Quantity": "-NaN"},
        {"Commission": "inf"},
        {"Price": "1,000.25"},
        {"Price": "1_0"},
        {"CommissionCurrency": ""},
        {"TradeDate": "20260229"},
        {"OrderTime": "2026120811000"},
        {"Date/Time": "20261207240000"},
        {"Date/Time": "20260329023000"},
        {"OrderTime": "20261025023000"},
    ],
)
def test_bad_row_invalidates_report(change, caplog):
    with pytest.raises(FlexInputError) as caught:
        parse(report({}, change, trailer=True))
    assert_redacted(caught.value, caplog)


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\xff",
        report({}).replace(b"OrderReference", b"Missing"),
        report({}).replace(b"Symbol", b"Code"),
        report({}) + b'"unclosed',
        report({}) + b"bad,row",
        report({}) + b"token,secret,execution",
        report({}, trailer=True) + report({}),
        report({}) + b"footer,unknown",
    ],
)
def test_invalid_structure(data):
    with pytest.raises(FlexInputError):
        parse(data)


@pytest.mark.parametrize(
    ("second", "issue"),
    [
        ({}, "duplicate"),
        ({"Price": "42"}, "conflict"),
        ({"Commission": "0"}, "conflict"),
        ({"ExecID": "test.01.02"}, "correction"),
        ({"Code": "C;Co"}, "correction"),
        ({"Code": "Ca"}, "correction"),
        ({"OrigTradeID": "42"}, "correction"),
        ({"LevelOfDetail": "ORDER"}, "unsupported"),
        ({"TransactionType": "Transfer"}, "unsupported"),
    ],
)
def test_issues_cover_all_affected_rows(second, issue):
    a, b = parse(report({}, second))
    assert issue in a.issues and issue in b.issues


class Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, delay: float) -> None:
        assert delay > 0
        self.now += delay


class Service:
    def __init__(
        self, *responses: bytes | Exception, settings: FlexSettings = SETTINGS
    ):
        self.clock = Clock()
        self.calls: list[tuple[str, str, float, float]] = []
        self.responses = iter(responses)
        self.client = FlexClient(
            settings, transport=self.request, clock=self.clock, sleep=self.clock.sleep
        )

    def request(self, endpoint: str, query: str, timeout: float) -> bytes:
        assert threading.current_thread() is not threading.main_thread()
        self.calls.append((endpoint, query, timeout, self.clock()))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


async def test_immediate_and_empty_report():
    service = Service(SUCCESS, report({}), SUCCESS, report())
    (row,) = await service.client.fetch(ACCOUNT)
    assert row.source == "web" and row.order_reference == "0008"
    assert await service.client.fetch(ACCOUNT) == ()
    assert service.calls == [
        ("SendRequest", "00123", 10, 0),
        ("GetStatement", "000777", 10, 0),
        ("SendRequest", "00123", 10, 1),
        ("GetStatement", "000777", 10, 1),
    ]


async def test_pending_reuses_reference_and_remaining_budget():
    settings = FlexSettings(True, "1", ZONE, request_timeout=5, deadline=3)
    service = Service(
        SUCCESS, failure(1019, "Warn"), failure(1004), report({}), settings=settings
    )
    assert len(await service.client.fetch(ACCOUNT)) == 1
    assert service.calls[1:] == [("GetStatement", "000777", 3 - i, i) for i in range(3)]


async def test_pending_stops_at_deadline():
    service = Service(
        SUCCESS,
        failure(1019),
        failure(1019),
        settings=FlexSettings(True, "1", ZONE, deadline=2),
    )
    with pytest.raises(FlexPending):
        await service.client.fetch(ACCOUNT)
    assert len(service.calls) == 3


async def test_pacing_counts_failed_generations_across_retries():
    service = Service(*([failure(1018)] * 12))
    for _ in range(12):
        with pytest.raises(FlexServiceError, match="rejected"):
            await service.client.fetch(ACCOUNT)
    assert [call[-1] for call in service.calls] == [*range(10), 60, 61]


async def test_concurrent_generations_share_the_same_budget():
    service = Service(failure(1018), failure(1018))
    results = await asyncio.gather(
        service.client.fetch(ACCOUNT),
        service.client.fetch(ACCOUNT),
        return_exceptions=True,
    )
    assert all(type(error) is FlexServiceError for error in results)
    assert [call[-1] for call in service.calls] == [0, 1]


async def test_pacing_never_sends_after_deadline():
    service = Service(
        failure(1018), settings=FlexSettings(True, "1", ZONE, deadline=0.5)
    )
    with pytest.raises(FlexServiceError, match="rejected"):
        await service.client.fetch(ACCOUNT)
    with pytest.raises(FlexTimeout):
        await service.client.fetch(ACCOUNT)
    assert len(service.calls) == 1


@pytest.mark.parametrize(
    ("responses", "error"),
    [
        ([b"<invalid"], FlexInputError),
        ([b"<other/>"], FlexInputError),
        ([SUCCESS.replace(b"000777", b"")], FlexInputError),
        ([failure(1015)], FlexTokenError),
        ([SUCCESS, failure(1012)], FlexTokenError),
        ([SUCCESS, failure(1017)], FlexServiceError),
        ([failure(1019)], FlexServiceError),
        ([SUCCESS, b"<malformed"], FlexInputError),
        ([SUCCESS, report({"Price": PRIVATE}, trailer=True)], FlexInputError),
        ([TimeoutError(PRIVATE)], FlexTimeout),
        ([OSError("https://private.invalid/?t=" + PRIVATE)], FlexServiceError),
    ],
)
async def test_failure_is_sanitized_and_no_retry(responses, error, caplog):
    service = Service(*responses)
    with pytest.raises(error) as caught:
        await service.client.fetch(ACCOUNT)
    assert len(service.calls) == len(responses)
    assert_redacted(caught.value, caplog)


async def test_size_bound(monkeypatch):
    monkeypatch.setattr(flex, "_MAX_BYTES", len(SUCCESS))
    service = Service(SUCCESS, report({}))
    with pytest.raises(FlexInputError, match="size"):
        await service.client.fetch(ACCOUNT)


@pytest.mark.parametrize("cancel", [True, False])
async def test_blocked_worker_cannot_continue_after_cancellation_or_timeout(cancel):
    started = asyncio.Event()
    release = threading.Event()
    finished = asyncio.Event()
    loop = asyncio.get_running_loop()
    calls = []

    def blocked(endpoint, query, timeout):
        calls.append(endpoint)
        loop.call_soon_threadsafe(started.set)
        release.wait(5)
        loop.call_soon_threadsafe(finished.set)
        return SUCCESS

    settings = FlexSettings(True, "1", ZONE, deadline=5 if cancel else 0.1)
    task = asyncio.create_task(
        FlexClient(settings, transport=blocked, clock=Clock()).fetch(ACCOUNT)
    )
    try:
        await asyncio.wait_for(started.wait(), 1)
        if cancel:
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else FlexTimeout):
            await asyncio.wait_for(task, 1)
    finally:
        release.set()
    await asyncio.wait_for(finished.wait(), 1)
    assert calls == ["SendRequest"]


async def test_fixed_https_target_and_redirect_rejection(monkeypatch, caplog):
    monkeypatch.setenv("IBKR_FLEX_TOKEN", PRIVATE)
    connection = MagicMock()
    monkeypatch.setattr(flex, "HTTPSConnection", connection)
    response = connection.return_value.getresponse.return_value.__enter__.return_value
    response.status = 200
    response.length = None
    response.read.side_effect = [SUCCESS, report({})]
    client = FlexClient(SETTINGS, clock=Clock())
    await client.fetch(ACCOUNT)
    for call in connection.call_args_list:
        assert call.args == ("ndcdyn.interactivebrokers.com",)
        assert call.kwargs["timeout"] == 10
    for call, endpoint, query in zip(
        connection.return_value.request.call_args_list,
        ["SendRequest", "GetStatement"],
        ["00123", "000777"],
        strict=True,
    ):
        method, path = call.args
        parts = urlsplit(path)
        assert (
            method == "GET"
            and parts.path == "/AccountManagement/FlexWebService/" + endpoint
        )
        assert parse_qs(parts.query) == {"q": [query], "t": [PRIVATE], "v": ["3"]}
    response.read.assert_called_with(flex._MAX_BYTES + 1)
    response.status = 302
    with pytest.raises(FlexServiceError) as caught:
        await FlexClient(SETTINGS, clock=Clock()).fetch(ACCOUNT)
    assert connection.call_count == 3
    assert_redacted(caught.value, caplog)


async def test_truncated_response_cannot_pass_as_a_shorter_report(monkeypatch):
    monkeypatch.setenv("IBKR_FLEX_TOKEN", PRIVATE)
    connection = MagicMock()
    monkeypatch.setattr(flex, "HTTPSConnection", connection)
    response = connection.return_value.getresponse.return_value.__enter__.return_value
    response.status = 200
    response.length = len(SUCCESS) + 1
    response.read.return_value = SUCCESS
    with pytest.raises(FlexServiceError, match="request failed"):
        await FlexClient(SETTINGS, clock=Clock()).fetch(ACCOUNT)
    assert connection.call_count == 1


async def test_disabled_needs_no_token_and_makes_no_request():
    settings = load_live_config(parse_live_args(["strategy.py"]), environ={}).flex
    assert settings == FlexSettings()
    service = Service(settings=settings)
    with pytest.raises(FlexServiceError, match="disabled"):
        await service.client.fetch(ACCOUNT)
    assert not service.calls


def config(*overrides: str, token: str = PRIVATE):
    args = ["strategy.py"]
    for value in overrides:
        key, setting = value.split("=", 1)
        args.extend(["--set-option", "flex." + key, setting])
    return load_live_config(parse_live_args(args), environ={"IBKR_FLEX_TOKEN": token})


def test_config_does_not_store_token():
    options = ("enabled=true", "query_id=123", "report_timezone=" + ZONE)
    loaded = config(*options)
    assert loaded.flex == FlexSettings(True, "123", ZONE)
    assert PRIVATE not in repr(loaded)
    with pytest.raises(ConfigError, match="IBKR_FLEX_TOKEN"):
        config(*options, token="")
    with pytest.raises(ConfigError, match="token") as caught:
        config("token=" + PRIVATE)
    assert PRIVATE not in str(caught.value)


@pytest.mark.parametrize(
    "options",
    [
        ["enabled=true"],
        ["enabled=true", "query_id=1"],
        ["enabled=1"],
        ["query_id=0"],
        ["query_id=true"],
        ["query_id=bad"],
        ["request_timeout=false"],
        ["deadline=.inf"],
        ["deadline=-1"],
        ["request_timeout=0"],
        ["enabled=true", "query_id=1", "report_timezone=Unknown/City"],
    ],
)
def test_invalid_config(options):
    with pytest.raises(ConfigError):
        config(*options)
