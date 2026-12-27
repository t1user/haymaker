"""Read-only comparison against synthetic archived and resident evidence."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from runpy import run_path
from unittest.mock import AsyncMock

import pytest

from haymaker.book import FillRecord
from haymaker.book.persistence import book_metadata
from haymaker.controller.controller import SyncOutcome
from test_book import fill, order_info, trade
from test_controller import controller_runtime, set_broker_state
from test_flex_input import ACCOUNT, ZONE, PRIVATE, ROW, report

command = run_path(str(Path(__file__).parents[1] / "scripts/audit_flex_executions.py"))
audit = command["audit"]
TIME = datetime(2026, 12, 7, 23, 0, 1, tzinfo=UTC)
WINDOW = (TIME - timedelta(hours=1), TIME + timedelta(hours=1))


class Cursor:
    def __init__(self, items):
        self.items = items
        self.bounded = False

    def batch_size(self, size):
        assert 0 < size <= 128
        self.bounded = True
        return self

    def limit(self, size):
        self.items = self.items[:size]
        return self.batch_size(size)

    def hint(self, index):
        assert index == command["INDEX"]
        return self

    def __iter__(self):
        assert self.bounded
        return iter(self.items)

    def __len__(self):
        raise AssertionError("unbounded read")


class Archive:
    def __init__(self, orders):
        self.orders = orders

    def __getitem__(self, name):
        assert name in {"orders", "state"}
        return self

    def command(self, name, query, **options):
        assert name == "explain" and options == {"verbosity": "executionStats"}
        assert query["filter"] == command["_query"](*WINDOW)
        return {
            "executionStats": {
                "executionStages": {"stage": "IXSCAN", "indexName": command["INDEX"]},
                "nReturned": 1,
                "totalKeysExamined": 1,
                "totalDocsExamined": 1,
            }
        }

    def find(self, query, projection):
        assert projection == command["PROJECTION"] and query
        if "fills" in query:
            assert query == command["_query"](*WINDOW)
            return Cursor([r for r in self.orders if r["fills"]])
        return Cursor(
            [r for r in self.orders if all(r.get(k) == v for k, v in query.items())]
        )

    def find_one(self, query, projection):
        if query.get("state_key") == "book:current":
            return book_metadata(account=ACCOUNT, reset_at=WINDOW[0])
        if "state_key" in query:
            return {"fill_recovery_cutoff": TIME}
        return next(iter(self.find(query, projection).limit(1)), None)


def archived(order_id=81586, reference="", executed=True, *, execution_time=TIME):
    current = trade(order_id=order_id, con_id=987, side="SELL", quantity=2)
    current.order.orderRef = reference
    current.contract.symbol = "NQ"
    current.contract.currency = "USD"
    item = fill(current, exec_id=ROW["ExecID"], quantity=2)
    item.execution.time = execution_time
    item.execution.acctNumber = ACCOUNT
    item.execution.price = 45810.25
    item.commissionReport.commission = 4.02
    item.commissionReport.currency = "USD"
    info = order_info(
        current,
        role="STOP_LOSS",
        fills=[FillRecord.from_fill(current, item)] if executed else [],
    )
    info.submitted_at = TIME - timedelta(days=20)
    if executed:
        info.terminated = True
    return info.encode()


def run(tmp_path, orders, *changes, repeated=False, **options):
    path = tmp_path / "synthetic.csv"
    path.write_bytes(report(*changes, trailer=True))
    items = []
    result = audit(
        Archive(orders),
        account=ACCOUNT,
        start=WINDOW[0],
        end=WINDOW[1],
        zone=ZONE,
        files=[path, path] if repeated else [path],
        emit=items.append,
        **options,
    )
    assert PRIVATE not in str(items) + str(result) and ACCOUNT not in str(items) + str(
        result
    )
    return items, result


@pytest.mark.parametrize(
    "hours, expected", [(1, "conflicting_economics"), (2, "report_only_unknown")]
)
def test_archived_execution_clock_skew(tmp_path, hours, expected):
    order = archived(execution_time=TIME - timedelta(hours=hours))
    _, result = run(tmp_path, [order], {"OrderReference": ""})
    assert result["counts"] == {expected: 1}


def test_nq_long_lived_execution_and_repeated_report(tmp_path):
    items, result = run(tmp_path, [archived()], {"OrderReference": ""}, repeated=True)
    assert result["outcome"] == "clean" and result["counts"] == {"exact": 1}
    assert result["report"]["quantity"] == {"987": -2}
    assert result["report"]["fees"] == {"USD": Decimal("4.02")}
    assert items[0]["local"]["order"]["order_id"] == 81586
    assert items[0]["local"]["order"]["fill_recovery_cutoff"] == TIME
    assert result["digests"][0] == result["digests"][1]


@pytest.mark.parametrize(
    "changes,kind",
    [
        ({"Commission": ""}, "missing_commission"),
        ({"Commission": "-4"}, "fee_conflict"),
        ({"Code": "Co"}, "correction"),
        ({"Price": "300"}, "conflicting_economics"),
        ({"OrderReference": "x"}, "reference_conflict"),
        ({"Code": "Ex"}, "unsupported"),
    ],
)
def test_review_differences(tmp_path, changes, kind):
    items, result = run(tmp_path, [archived(reference="0008")], changes)
    assert result["outcome"] == "differences"
    assert items[0]["kind"] == kind and items[0]["local"] and items[0]["report"]


def test_reverse_comparison(tmp_path):
    for coverage, expected in [
        (WINDOW, "local_only"),
        (None, "inconclusive"),
        ((WINDOW[0], TIME), "inconclusive"),
    ]:
        items, _ = run(tmp_path, [archived()], coverage=coverage)
        assert items[0]["kind"] == expected


def test_reference_must_be_unique(tmp_path):
    orders = [archived(i, "0008", False) for i in [1, 2]]
    assert run(tmp_path, orders, {})[0][0]["kind"] == "ambiguous_reference"
    assert run(tmp_path, orders[:1], {})[0][0]["kind"] == "report_only_known"


async def test_offsetting_unknowns_after_clean_sync(
    controller_runtime, monkeypatch, tmp_path
):
    runtime, controller, _ = controller_runtime
    set_broker_state(controller, monkeypatch)
    monkeypatch.setattr(runtime.ib, "reqPositionsAsync", AsyncMock(return_value=[]))
    assert await controller.sync() is SyncOutcome.OK
    items, summary = run(
        tmp_path,
        [],
        {},
        {"ExecID": "other", "Buy/Sell": "BUY", "Quantity": "2", "OrderID": "02"},
    )
    assert summary["counts"] == {"report_only_unknown": 2}
    assert summary["report"]["quantity"]["987"] == 0 and len(items) == 2


def test_mbt_legacy_mapping_is_only_attribution(tmp_path):
    orders = [archived(i, "", False) for i in (81114, 81482)]
    for row in orders:
        row["trade"]["Trade"]["order"]["Order"].update(action="BUY", totalQuantity=5)
        row["trade"]["Trade"]["contract"]["Future"]["symbol"] = "MBT"
    orders[1]["discrepancy"] = {"surviving_exit_ids": [81114]}
    rows = [
        dict(
            OrderReference="",
            ExecID=key,
            Quantity=q,
            Price=p,
            Commission=c,
            **{"Buy/Sell": "BUY"},
        )
        for key, q, p, c in [("a", "3", "45765", "-6.03"), ("b", "2", "45810", "-4.02")]
    ]
    items, summary = run(tmp_path, orders, *rows)
    assert summary["counts"] == {"report_only_unknown": 2}
    assert len(items[0]["review_orders"]) == 2
    mapping = dict(
        account=ACCOUNT,
        order_id=81482,
        exec_ids=["a", "b"],
        group=[ROW["OrderID"], ROW["BrokerageOrderID"]],
        evidence="Surviving stop 81114",
        reason="Reviewed broker confirmations",
    )
    items, summary = run(tmp_path, orders, *rows, mappings=[mapping])
    assert summary["counts"] == {"operator_attribution": 2}
    assert items[0]["mapping"]["order"]["surviving_bracket_ids"] == [81114]
    for change in (
        dict(exec_ids=["a"]),
        dict(order_id=81114),
        dict(account="wrong"),
        dict(reason=""),
    ):
        with pytest.raises(ValueError):
            run(tmp_path, orders, *rows, mappings=[mapping | change])
    assert not orders[1]["fills"]


def test_conflicting_files_retain_both_values(tmp_path):
    files = [tmp_path / "a", tmp_path / "b"]
    for path, price in zip(files, ["1", "2"]):
        path.write_bytes(report(dict(Price=price)))
    items = []
    result = audit(
        Archive([]),
        account=ACCOUNT,
        start=WINDOW[0],
        end=WINDOW[1],
        zone=ZONE,
        files=files,
        emit=items.append,
    )
    assert result["counts"] == {"conflict": 1}
    assert items[0]["variants"][0]["price"] == "2"


def test_reject_collection_scan(monkeypatch, tmp_path):
    monkeypatch.setattr(
        Archive,
        "command",
        lambda *a, **kw: {"executionStats": {"executionStages": {"stage": "COLLSCAN"}}},
    )
    with pytest.raises(ValueError, match="indexed"):
        run(tmp_path, [], {})


def test_runtime_has_no_audit_dependency():
    package = Path(__file__).parents[1] / "haymaker"
    assert not any(
        "audit_flex_executions" in p.read_text()
        for p in package.rglob("*.py")
        if "dashboard" not in p.parts
    )


def test_shared_roll_attribution_does_not_duplicate_audit(tmp_path):
    row = archived()
    members = [
        dict(
            signal_key=key,
            position_id=key + "-id",
            execution_model_name="model",
            filled_quantity=size,
        )
        for key, size in (("long", 3), ("short", -2))
    ]
    row.update(
        role="ROLL", signal_key=None, position_id=None, params={"roll_signals": members}
    )
    items, result = run(tmp_path, [row], {"OrderReference": ""})
    order = items[0]["local"]["order"]
    assert order["owner"] is None and order["roll_signals"] == members
    assert command["PROJECTION"]["params.roll_signals"] == 1
    assert result["counts"] == {"exact": 1}
    assert result["report"]["fees"] == {"USD": Decimal("4.02")}
