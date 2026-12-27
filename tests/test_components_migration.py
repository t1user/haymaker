from runtime_helpers import signal_execution_state
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from runpy import run_path

import ib_insync as ibi
import pytest

from haymaker.book import Book, OrderInfo
from haymaker.book.rolls import BracketTerms
from haymaker.components.execution._roll_brackets import _replacement_bracket
from haymaker.misc import decode_tree, tree

_MIGRATION = run_path(
    str(Path(__file__).parents[1] / "scripts" / "migrate_components_state.py")
)
MIGRATION_ID = _MIGRATION["MIGRATION_ID"]
convert_blotter = _MIGRATION["convert_blotter"]
convert_latest_strategy_snapshot = _MIGRATION["convert_latest_strategy_snapshot"]
convert_order = _MIGRATION["convert_order"]
migrate = _MIGRATION["migrate"]
order_role = _MIGRATION["order_role"]
validation_report = _MIGRATION["validation_report"]


def legacy_trade():
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    contract = ibi.Future(conId=1, symbol="ES", exchange="CME")
    order = ibi.Order(
        orderId=7,
        account="test",
        clientId=2,
        permId=99,
        action="BUY",
        totalQuantity=1,
    )
    trade = ibi.Trade(
        contract=contract,
        order=order,
        orderStatus=ibi.OrderStatus(
            orderId=7,
            status=ibi.OrderStatus.Filled,
            filled=1,
            remaining=0,
        ),
        fills=[
            ibi.Fill(
                contract=contract,
                execution=ibi.Execution(
                    execId="exec-1",
                    orderId=7,
                    permId=99,
                    side="BOT",
                    shares=1,
                    price=100,
                    time=timestamp,
                ),
                commissionReport=ibi.CommissionReport(
                    execId="exec-1",
                    commission=1,
                    realizedPNL=2,
                ),
                time=timestamp,
            )
        ],
        log=[
            ibi.TradeLogEntry(
                time=timestamp,
                status=ibi.OrderStatus.Submitted,
                message="submitted",
            )
        ],
    )
    return trade


@pytest.mark.parametrize(
    ("legacy", "expected"),
    [
        ("STOP-LOSS", "STOP_LOSS"),
        ("TAKE-PROFIT", "TAKE_PROFIT"),
        ("FUTURE-ROLL", "ROLL"),
        ("CUSTOM_ALGO", "CUSTOM_ALGO"),
    ],
)
def test_role_mapping_preserves_custom_values(legacy, expected):
    assert order_role(legacy) == expected


@pytest.mark.parametrize("reference", ["", "legacy-ref"])
def test_order_conversion_preserves_trade_fill_and_identifiers(reference):
    trade = legacy_trade()
    trade.order.orderRef = reference
    converted = convert_order(
        {
            "_id": "legacy-order",
            "strategy": "alpha",
            "action": "OPEN",
            "trade": tree(trade),
            "params": {"position_id": "position", "open": {"atr": 5}},
            "active": False,
        },
        source_database="legacy",
    )

    assert converted["orderId"] == 7
    assert converted["clientId"] == 2
    assert converted["permId"] == 99
    assert converted["orderRef"] == reference
    assert converted["terminated"] is True
    assert not converted["generated_reference"]
    assert converted["pending_commissions"] == []
    assert converted["required_quantity"] == trade.order.totalQuantity
    assert converted["discrepancy"] is None
    assert converted["report_ready_at"] is None
    assert converted["signal_key"] == "alpha"
    assert converted["position_id"] == "position"
    assert converted["params"]["legacy_action"] == "OPEN"
    assert converted["params"]["metadata"] == {}
    assert converted["params"]["open"] == {"atr": 5}
    assert converted["fills"][0]["deduplication_key"] == "exec-1"
    assert converted["migration_id"] == MIGRATION_ID


@pytest.mark.parametrize("identity", [{}, {"permId": 0}, {"permId": 99}])
def test_order_conversion_accepts_status_only_permanent_id(identity):
    trade = legacy_trade()
    trade.order.permId = 0
    trade.orderStatus.permId = 99
    converted = convert_order(
        {"strategy": "alpha", "action": "OPEN", "trade": tree(trade), **identity},
        source_database="legacy",
    )
    info = OrderInfo.decode(converted)
    assert converted["permId"] == info.permId == 99
    assert info.trade.order.permId == 0
    assert info.trade.orderStatus.permId == 99


@pytest.mark.parametrize("order_perm_id", [0, 99])
def test_order_conversion_rejects_conflicting_status_permanent_id(order_perm_id):
    trade = legacy_trade()
    trade.order.permId = order_perm_id
    trade.orderStatus.permId = 100
    with pytest.raises(ValueError, match="permId"):
        convert_order({"trade": tree(trade), "permId": 99}, source_database="legacy")


def test_component_target_adjustment_is_refused():
    with pytest.raises(ValueError, match="not a dev execution action"):
        convert_order(
            {
                "strategy": "alpha",
                "action": "TARGET_ADJUSTMENT",
                "trade": tree(legacy_trade()),
            },
            source_database="legacy",
        )


def test_order_conversion_refuses_invented_submission_timestamp():
    trade = legacy_trade()
    trade.log = []

    with pytest.raises(ValueError, match="honest submission"):
        convert_order(
            {"strategy": "alpha", "action": "OPEN", "trade": tree(trade)},
            source_database="legacy",
        )


def test_latest_strategy_conversion_preserves_position_and_lock():
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    states = convert_latest_strategy_snapshot(
        {
            "_id": "snapshot",
            "timestamp": timestamp,
            "alpha": tree(
                {
                    "active_contract": ibi.Future(conId=1, symbol="ES", exchange="CME"),
                    "position": 0,
                    "lock": -1,
                    "position_id": "position",
                    "params": {
                        "open": {"atr": 5},
                        "unrelated": "ignored",
                    },
                    "timestamp": timestamp,
                }
            ),
        },
        source_database="legacy",
    )

    assert states[0]["state_type"] == "signal_execution"
    assert states[0]["signal_key"] == "alpha"
    state = states[0]
    assert (
        state["position_id"]
        is state["pending_contract"]
        is state["target_contract"]
        is None
    )
    assert state["blocked_direction"] == -1
    assert state["protection_inputs"] == state["target_protection_inputs"] == {}
    assert state["target_created_at"] == timestamp
    assert not state["positions"] and state["target_quantity"] == 0
    assert state["entry_price"] is state["entry_contract"] is None
    assert not state["stop_installed"]


def test_latest_strategy_conversion_recovers_custom_bracket_field():
    """Legacy bracket memos retain the configured volatility field."""

    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    states = convert_latest_strategy_snapshot(
        {
            "_id": "snapshot",
            "timestamp": timestamp,
            "alpha": tree(
                {
                    "active_contract": ibi.Future(conId=1, symbol="ES", exchange="CME"),
                    "position": 1,
                    "params": {
                        "open": {"custom_volatility": 7},
                        "stop-loss": {
                            "vol_field_name": "custom_volatility",
                            "vol_field_value": 7,
                            "sl_points": 14,
                        },
                    },
                    "timestamp": timestamp,
                }
            ),
        },
        source_database="legacy",
    )

    assert states[0]["protection_inputs"] == {"custom_volatility": 7}


def test_blotter_conversion_and_validation_totals():
    converted = convert_blotter(
        {
            "_id": "row",
            "strategy": "alpha",
            "action": "CLOSE",
            "position_id": "position",
            "order_id": 7,
            "commission": 1.5,
            "realizedPNL": 10,
        },
        source_database="legacy",
    )
    report = validation_report(
        [{"orderId": 7, "active": False}],
        [{"quantity": 0}],
        [converted],
    )

    assert converted["signal_key"] == "alpha"
    assert converted["role"] == "CLOSE"
    assert report["totals"] == {"commission": 1.5, "realized_pnl": 10}
    assert report["counts"]["blotter"] == 1


class BoundedCursor:
    """Reject eager reads and require a server-side batch limit."""

    def __init__(self, rows):
        self.rows = rows
        self.limit = None

    def sort(self, key, direction):
        self.rows.sort(key=lambda row: str(row.get(key)), reverse=direction < 0)
        return self

    def batch_size(self, size):
        assert 0 < size <= 256
        self.limit = size
        return self

    def __iter__(self):
        assert self.limit
        return iter(self.rows)

    def __len__(self):
        raise AssertionError("unbounded cursor materialization")


class FakeCollection:
    def __init__(self, documents=None):
        self.documents = [dict(document) for document in documents or ()]

    def insert_many(self, rows, ordered):
        assert ordered and len(rows) <= 256
        self.documents.extend(deepcopy(rows))

    def find(self, query):
        return BoundedCursor(self.matches(query))

    def matches(self, query):
        return [
            document
            for document in self.documents
            if all(document.get(key) == value for key, value in query.items())
        ]

    def find_one(self, query, sort=None):
        matches = self.matches(query)
        if sort:
            name, direction = sort[0]
            matches.sort(
                key=lambda document: document.get(name),
                reverse=direction < 0,
            )
        return matches[0] if matches else None

    def estimated_document_count(self):
        return len(self.documents)

    def count_documents(self, query):
        return len(self.matches(query))

    def index_information(self):
        return {}

    def create_index(self, *args, **kwargs):
        return None

    def replace_one(self, query, document, upsert=False):
        for index, existing in enumerate(self.documents):
            if all(existing.get(key) == value for key, value in query.items()):
                self.documents[index] = dict(document)
                return
        if upsert:
            self.documents.append(dict(document))


class FakeDatabase:
    def __init__(self):
        self.collections = {}

    def __getitem__(self, name):
        return self.collections.setdefault(name, FakeCollection())

    def __setitem__(self, name, collection):
        self.collections[name] = collection

    def list_collection_names(self):
        return list(self.collections)


class FakeClient:
    def __init__(self):
        self.databases = {}

    def __getitem__(self, name):
        return self.databases.setdefault(name, FakeDatabase())


def migration_client():
    client = FakeClient()
    timestamp = datetime(2026, 1, 1, tzinfo=timezone.utc)
    client["legacy"]["orders"] = FakeCollection(
        [
            {
                "_id": "legacy-order",
                "strategy": "alpha",
                "action": "OPEN",
                "trade": tree(legacy_trade()),
                "params": {"position_id": "position"},
            }
        ]
    )
    stop = legacy_trade()
    stop.order.orderId = 8
    stop.order.permId = 100
    stop.order.action = "SELL"
    stop.order.orderType = "STP"
    stop.order.auxPrice = 95
    stop.order.ocaGroup = "position-brackets"
    stop.order.ocaType = 2
    stop.orderStatus = ibi.OrderStatus(orderId=8, status="Submitted", remaining=1)
    stop.fills = []
    client["legacy"]["orders"].documents.append(
        {
            "_id": "stop",
            "strategy": "alpha",
            "action": "STOP-LOSS",
            "trade": tree(stop),
            "params": {
                "position_id": "position",
                "vol_field_name": "atr",
                "vol_field_value": 5,
            },
        }
    )
    client["legacy"]["strategies"] = FakeCollection(
        [
            {
                "_id": "snapshot",
                "timestamp": timestamp,
                "alpha": tree(
                    {
                        "active_contract": ibi.Future(
                            conId=1, symbol="ES", exchange="CME"
                        ),
                        "position": 1,
                        "position_id": "position",
                        "timestamp": timestamp,
                    }
                ),
            }
        ]
    )
    client["legacy"]["blotter"] = FakeCollection(
        [
            {
                "_id": "row",
                "strategy": "alpha",
                "action": "OPEN",
                "position_id": "position",
                "order_id": 7,
                "commission": 1,
                "realizedPNL": 2,
            }
        ]
    )
    return client


def test_converted_trailing_stop_can_roll_without_saved_bracket_options():
    source = migration_client()["legacy"]["orders"].documents[1]
    trade = decode_tree(source["trade"])
    # The recorded TRAIL had a zero limit and a literal "None" adjustment.
    trade.order.orderType = "TRAIL"
    trade.order.auxPrice = 125
    trade.order.lmtPrice = 0
    trade.order.trailStopPrice = 25924
    trade.order.adjustedOrderType = "None"
    source["trade"] = tree(trade)
    info = OrderInfo.decode(convert_order(source, source_database="legacy"))
    assert "exit_options" not in info.params
    terms = BracketTerms.capture(info)
    assert terms.order_id == 8 and terms.executed_quantity == 0
    replacement = _replacement_bracket(
        BracketTerms.decode(terms.encode()), 1, "new", 0.25
    )
    assert replacement.orderId == 0 and replacement.ocaGroup == "new"
    assert replacement.action == "SELL" and replacement.totalQuantity == 1
    assert replacement.orderType == "TRAIL"
    assert replacement.trailStopPrice == 25925 and replacement.auxPrice == 125
    assert replacement.lmtPrice == ibi.util.UNSET_DOUBLE
    assert not replacement.adjustedOrderType


def test_migration_defaults_to_non_mutating_dry_run():
    client = migration_client()

    report = migrate(
        client,
        source_database="legacy",
        target_database="fresh",
    )

    assert report["mode"] == "dry-run"
    assert report["source_counts"] == {
        "orders": 2,
        "strategy_snapshots": 1,
        "state": 0,
        "blotter": 1,
    }
    assert report["target_counts"] == {
        "orders": 0,
        "state": 0,
        "blotter": 0,
    }


def test_migration_apply_is_idempotent_and_reports_target_counts():
    client = migration_client()

    first = migrate(
        client,
        source_database="legacy",
        target_database="fresh",
        apply=True,
        source_stopped=True,
    )
    orders = client["fresh"]["orders"].documents
    assert all("priority" not in row for row in orders)
    orders[0]["priority"] = 100  # An earlier conversion copied the legacy field.
    second = migrate(
        client,
        source_database="legacy",
        target_database="fresh",
        apply=True,
        source_stopped=True,
    )

    assert first["target_counts"] == {
        "orders": 2,
        "state": 2,
        "blotter": 1,
    }
    assert second["target_counts"] == first["target_counts"]


def test_migration_refuses_mixed_or_foreign_target_database():
    client = migration_client()
    client["fresh"]["orders"] = FakeCollection([{"unrelated": True}])

    with pytest.raises(RuntimeError, match="incompatible"):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
        )


def test_component_source_is_refused_before_writes():
    client = migration_client()
    client["legacy"]["state"] = FakeCollection([{"state_type": "signal_execution"}])
    with pytest.raises(ValueError, match="Component state input is unsupported"):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
            apply=True,
            source_stopped=True,
        )
    assert client["fresh"]["orders"].documents == []
    assert client["fresh"]["state"].documents == []


def test_component_order_is_refused_before_writes():
    client = migration_client()
    client["legacy"]["orders"].documents[0]["execution_model_name"] = "model"
    with pytest.raises(ValueError, match="Component order input is unsupported"):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
            apply=True,
            source_stopped=True,
        )
    assert client["fresh"]["orders"].documents == []
    assert client["fresh"]["state"].documents == []


def test_models_collection_copy_preserves_source_and_restores_existing_brackets(
    atom_runtime_factory, order_saver, state_saver, monkeypatch
):
    """Keep the original brackets through conversion and account for the next fill."""
    from haymaker.components import BracketExecutionModel, TrailingStop
    from haymaker.controller import Controller

    client = migration_client()
    client["legacy"]["models"] = client["legacy"]["strategies"]
    del client["legacy"].collections["strategies"]
    snapshot = client["legacy"]["models"].documents[0]
    snapshot["alpha"]["params"] = {"open": {"range": 17, "position_id": "position"}}
    snapshot["locked"] = {"position": 0, "lock": -1, "timestamp": snapshot["timestamp"]}
    original = deepcopy(
        {name: col.documents for name, col in client["legacy"].collections.items()}
    )
    report = migrate(
        client,
        source_database="legacy",
        target_database="fresh",
        strategy_collection="models",
        source_stopped=True,
        apply=True,
    )
    assert report["target_verified"] is True
    assert report["book_restoration"]["positions_by_con_id"] == {"1": 1}
    assert {
        name: col.documents
        for name, col in client["legacy"].collections.items()
        if col.documents
    } == original
    for document in client["fresh"]["orders"].documents:
        assert "applied_fill_keys" not in document
        order_saver.save(document)
    for document in client["fresh"]["state"].documents:
        state_saver.save(document)
        if document["state_type"] == "signal_execution":
            assert document["source_collection"] == "models"
            assert document["target_contract"] is None
            assert "positions" in document and "applied_fill_keys" not in document
        else:
            assert document["state_key"] == "book:current"
            assert document["execution_mode"] == "SIGNAL"
            assert document["auto_roll_futures"] is True
            assert document["source_collection"] == "state"
    book = Book(
        order_saver=order_saver, state_saver=state_saver, restore=True, save_async=False
    )
    runtime = atom_runtime_factory(book_=book)
    runtime.bind_controller(Controller(trader=runtime.trader))

    def forbidden(*args, **kwargs):
        raise AssertionError("Recovery must preserve the existing broker orders")

    monkeypatch.setattr(runtime.ib, "placeOrder", forbidden)
    monkeypatch.setattr(runtime.ib, "cancelOrder", forbidden)
    model = BracketExecutionModel(
        "alpha", name="legacy:alpha", stop=TrailingStop(1, vol_field="range")
    )
    model.recover()
    assert book.protection.for_signal("alpha").stop_installed
    assert book.protection.for_signal("alpha").entry_price is None
    assert book.positions._for_signal("alpha").protection_inputs["range"] == 17
    assert book.positions.blocked_direction("locked") == -1
    assert book.orders.by_id(7) is None
    assert order_saver.read({"orderId": 7})[0]["terminated"]
    stop = book.orders.by_id(8).trade
    stop.orderStatus.status = ibi.OrderStatus.Filled
    stop.orderStatus.filled = 1
    stop.orderStatus.remaining = 0
    fill = ibi.Fill(
        stop.contract,
        ibi.Execution(
            execId="after-cutover",
            orderId=8,
            permId=100,
            side="SLD",
            shares=1,
            price=95,
            time=snapshot["timestamp"] + timedelta(seconds=10),
        ),
        ibi.CommissionReport(),
        snapshot["timestamp"] + timedelta(seconds=10),
    )
    stop.fills.append(fill)
    assert book.apply_fill(stop, fill)
    assert book.positions.filled_quantity(stop.contract) == 0
    assert book.positions.blocked_direction("alpha") == 1
    assert not book.apply_fill(stop, fill)
    recovered = Book(
        order_saver=order_saver, state_saver=state_saver, restore=True, save_async=False
    )
    assert recovered.positions.filled_quantity(stop.contract) == 0
    assert recovered.positions.blocked_direction("alpha") == 1


def test_missing_models_selection_refuses_before_writes():
    client = migration_client()
    client["legacy"]["models"] = client["legacy"]["strategies"]
    del client["legacy"].collections["strategies"]
    with pytest.raises(ValueError, match="strategy-collection"):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
            source_stopped=True,
            apply=True,
        )
    assert client["fresh"]["orders"].documents == []


def test_missing_accounted_fill_requires_review_before_moving_quantity():
    client = migration_client()
    client["legacy"]["orders"].documents[0]["accounted_exec_ids"] = [
        "exec-1",
        "older-fill",
    ]
    with pytest.raises(ValueError, match="Unproven accounted quantity"):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
            source_stopped=True,
            apply=True,
        )
    assert not client["fresh"]["orders"].documents


def test_apply_requires_explicit_stopped_source_and_distinct_databases():
    client = migration_client()
    with pytest.raises(ValueError, match="source-stopped"):
        migrate(client, source_database="legacy", target_database="fresh", apply=True)
    with pytest.raises(ValueError, match="must be different"):
        migrate(
            client,
            source_database="legacy",
            target_database="legacy",
            source_stopped=True,
            apply=True,
        )
    assert client["fresh"]["orders"].documents == []


@pytest.mark.parametrize("role", ["OPEN", "CLOSE", "FUTURE-ROLL", "MANUAL"])
def test_legacy_pending_work_is_refused_before_writes(role):
    client = migration_client()
    client["legacy"]["orders"].documents[1]["action"] = role
    with pytest.raises(ValueError, match="Finish pending"):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
            source_stopped=True,
            apply=True,
        )
    assert client["fresh"]["orders"].documents == []


@pytest.mark.parametrize("stale", ["newer_fill", "unaccounted_fill"])
def test_inconsistent_snapshot_cannot_hide_a_fill(stale):
    client = migration_client()
    if stale == "newer_fill":
        client["legacy"]["strategies"].documents[0]["timestamp"] -= timedelta(seconds=1)
    else:
        client["legacy"]["orders"].documents[0]["accounted_exec_ids"] = []
    with pytest.raises(ValueError, match="newer than|unaccounted legacy fill"):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
            source_stopped=True,
            apply=True,
        )
    assert client["fresh"]["orders"].documents == []


def test_corrected_snapshot_remains_authoritative_over_historical_fills():
    client = migration_client()
    client["legacy"]["orders"].documents[0]["accounted_exec_ids"] = ["exec-1"]
    snapshot = client["legacy"]["strategies"].documents[0]
    snapshot["alpha"]["position"] = 0
    snapshot["alpha"]["lock"] = 1
    stop = decode_tree(client["legacy"]["orders"].documents[1]["trade"])
    stop.orderStatus.status = ibi.OrderStatus.Cancelled
    client["legacy"]["orders"].documents[1]["trade"] = tree(stop)
    report = migrate(client, source_database="legacy", target_database="fresh")
    state = report["book_restoration"]["signals"]["alpha"]
    assert state["filled_quantity"] == 0
    assert state["target_quantity"] == 0
    assert state["blocked_direction"] == 1


@pytest.mark.parametrize("collision", ["orderId", "permId", "fill"])
def test_duplicate_identities_do_not_overwrite_evidence(collision):
    client = migration_client()
    duplicate = deepcopy(client["legacy"]["orders"].documents[0])
    duplicate["_id"] = "another-order"
    trade = decode_tree(duplicate["trade"])
    if collision != "orderId":
        trade.order.orderId = 90
        trade.orderStatus.orderId = 90
        trade.fills[0].execution.orderId = 90
    if collision != "permId":
        trade.order.permId = 900
        trade.orderStatus.permId = 900
        trade.fills[0].execution.permId = 900
    if collision != "fill":
        trade.fills[0].execution.execId = "another-fill"
    duplicate["trade"] = tree(trade)
    client["legacy"]["orders"].documents.append(duplicate)
    with pytest.raises(ValueError, match="Duplicate|Ambiguous broker"):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
            source_stopped=True,
            apply=True,
        )
    assert client["fresh"]["orders"].documents == []


@pytest.mark.parametrize("problem", ["absent", "quantity", "position", "active_flag"])
def test_inconsistent_brackets_is_refused(problem):
    client = migration_client()
    document = client["legacy"]["orders"].documents[1]
    trade = decode_tree(document["trade"])
    if problem == "absent":
        trade.orderStatus.status = ibi.OrderStatus.Cancelled
    elif problem == "quantity":
        trade.order.totalQuantity = 2
    elif problem == "position":
        document["params"]["position_id"] = "wrong-position"
    else:
        document["active"] = False
    document["trade"] = tree(trade)
    with pytest.raises(ValueError, match="active stop|disagrees"):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
            source_stopped=True,
            apply=True,
        )
    assert client["fresh"]["orders"].documents == []


@pytest.mark.parametrize("evidence", ["fills", "accounting_keys"])
def test_missing_signal_cannot_resurrect_historical_positions(evidence):
    client = migration_client()
    if evidence == "accounting_keys":
        document = client["legacy"]["orders"].documents[0]
        trade = decode_tree(document["trade"])
        trade.fills = []
        document["trade"] = tree(trade)
        document["accounted_exec_ids"] = ["exec-1"]
        client["legacy"]["orders"].documents.pop()
    del client["legacy"]["strategies"].documents[0]["alpha"]
    reason = (
        "Unproven accounted quantity"
        if evidence == "accounting_keys"
        else "Missing legacy snapshot signal"
    )
    with pytest.raises(ValueError, match=reason):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
            source_stopped=True,
            apply=True,
        )


def test_source_changes_during_conversion_are_refused(monkeypatch):
    client = migration_client()
    collection = client["legacy"]["orders"]
    original_find = collection.find
    calls = 0

    def changing_find(query):
        nonlocal calls
        calls += 1
        if calls == 2:
            collection.documents[0]["priority"] = 100
        return original_find(query)

    monkeypatch.setattr(collection, "find", changing_find)
    with pytest.raises(RuntimeError, match="Source changed"):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
            source_stopped=True,
            apply=True,
        )
    assert client["fresh"]["orders"].documents == []


def test_changed_source_cannot_overwrite_previous_conversion():
    client = migration_client()
    migrate(
        client,
        source_database="legacy",
        target_database="fresh",
        source_stopped=True,
        apply=True,
    )
    before = deepcopy(client["fresh"]["orders"].documents)
    client["legacy"]["orders"].documents[0]["priority"] = 100
    with pytest.raises(RuntimeError, match="changed-source"):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
            source_stopped=True,
            apply=True,
        )
    assert client["fresh"]["orders"].documents == before


def test_foreign_target_collection_is_refused():
    client = migration_client()
    client["fresh"]["foreign"] = FakeCollection([{"value": 1}])
    with pytest.raises(RuntimeError, match="foreign collections"):
        migrate(client, source_database="legacy", target_database="fresh")


def test_target_readback_catches_missing_writes(monkeypatch):
    client = migration_client()
    monkeypatch.setattr(
        client["fresh"]["orders"], "insert_many", lambda *args, **kwargs: None
    )
    with pytest.raises(RuntimeError, match="complete conversion plan"):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
            source_stopped=True,
            apply=True,
        )


def test_interrupted_target_can_resume_identical_source(monkeypatch):
    client = migration_client()
    original = client["fresh"]["state"].insert_many

    def fail(*args, **kwargs):
        raise RuntimeError("interrupted write")

    monkeypatch.setattr(client["fresh"]["state"], "insert_many", fail)
    with pytest.raises(RuntimeError, match="interrupted write"):
        migrate(
            client,
            source_database="legacy",
            target_database="fresh",
            source_stopped=True,
            apply=True,
        )
    assert len(client["fresh"]["orders"].documents) == 2
    assert client["fresh"]["state"].documents[0]["schema_version"] == 0
    monkeypatch.setattr(client["fresh"]["state"], "insert_many", original)
    report = migrate(
        client,
        source_database="legacy",
        target_database="fresh",
        source_stopped=True,
        apply=True,
    )
    assert report["target_verified"]
    assert report["target_counts"] == {"orders": 2, "state": 2, "blotter": 1}


def test_migration_indexes_allow_subsequent_runtime_writes():
    """Sparse provenance indexes must allow multiple ordinary runtime records."""
    import mongomock
    from haymaker.saver import MongoSaver

    fixture = migration_client()
    client = mongomock.MongoClient(tz_aware=True)
    for name, collection in fixture["legacy"].collections.items():
        client["legacy"][name].insert_many(deepcopy(collection.documents))
    source_before = {
        name: list(client["legacy"][name].find())
        for name in client["legacy"].list_collection_names()
    }
    migrate(
        client,
        source_database="legacy",
        target_database="fresh",
        source_stopped=True,
        apply=True,
    )
    index = client["fresh"]["orders"].index_information()["terminated_1"]
    assert index["key"] == [("terminated", 1)]
    assert index["partialFilterExpression"] == {"terminated": False}
    book = Book(
        order_saver=MongoSaver(
            "orders",
            client=client,
            database="fresh",
            query_key="orderId",
            tz_aware=True,
        ),
        state_saver=MongoSaver(
            "state",
            client=client,
            database="fresh",
            query_key="state_key",
            tz_aware=True,
        ),
        restore=True,
        save_async=False,
    )
    assert book.orders.by_id(7) is None
    book.save_order(book.orders.by_id(8))
    with pytest.raises(RuntimeError, match="runtime-written"):
        migrate(client, source_database="legacy", target_database="fresh")
    for source in ("new-a", "new-b"):
        book._update_signal_state(
            signal_execution_state(signal_key=source, execution_model_name="new")
        )
    for order_id in (20, 21):
        client["fresh"]["orders"].insert_one({"orderId": order_id, "terminated": False})
        client["fresh"]["blotter"].insert_one({"order_id": order_id})
    assert client["fresh"]["state"].count_documents({}) == 4
    assert {
        name: list(client["legacy"][name].find())
        for name in client["legacy"].list_collection_names()
    } == source_before
    with pytest.raises(RuntimeError, match="runtime-written"):
        migrate(client, source_database="legacy", target_database="fresh")


@pytest.mark.parametrize("field", ["orderId", "permId", "orderRef"])
def test_conversion_rejects_conflicting_order_identity(field):
    with pytest.raises(ValueError, match=field):
        convert_order(
            {"trade": tree(legacy_trade()), field: "conflict"}, source_database="legacy"
        )


def test_conversion_keeps_missing_fees_resident():
    trade = legacy_trade()
    trade.fills[0].commissionReport.execId = ""
    document = convert_order(
        {"strategy": "alpha", "action": "OPEN", "trade": tree(trade)},
        source_database="legacy",
    )
    assert not document["active"] and document["terminated"] is False
    assert not document["generated_reference"]


def apply_fake(client, *, auto_roll_futures=True):
    return migrate(
        client,
        auto_roll_futures=auto_roll_futures,
        source_database="legacy",
        target_database="fresh",
        source_stopped=True,
        apply=True,
    )


def test_archive_spans_batches_and_only_unfinished_orders_restore(monkeypatch):
    client = migration_client()
    orders = client["legacy"]["orders"].documents
    for i in range(260):
        current = legacy_trade()
        current.order.orderId = current.orderStatus.orderId = 1000 + i
        current.order.permId = 2000 + i
        current.fills = []
        current.orderStatus.status = "Cancelled"
        current.orderStatus.filled = 0
        orders.append(dict(orders[0], _id=f"archive-{i:04}", trade=tree(current)))
    orders[-1]["trade"] = orders[0]["trade"]
    with pytest.raises(ValueError, match="Duplicate"):
        apply_fake(client)
    assert not client["fresh"]["orders"].documents
    orders.pop()
    calls = []
    original = client["fresh"]["orders"].find

    def track(query):
        calls.append(query)
        return original(query)

    monkeypatch.setattr(client["fresh"]["orders"], "find", track)
    report = apply_fake(client)
    assert report["counts"]["orders"] == 261
    assert calls.count({"terminated": False}) == 1
    assert report["book_restoration"]["accounts"] == ["test"]


def test_fee_only_order_and_currency_totals(order_saver, state_saver):
    client = migration_client()
    first = client["legacy"]["orders"].documents[0]
    current = decode_tree(first["trade"])
    current.fills[0].commissionReport.execId = ""
    first.update(trade=tree(current), accounted_exec_ids=["exec-1"])
    report = apply_fake(client)
    assert report["counts"]["fee_only_orders"] == 1
    assert report["fill_totals"]["missing_fees"] == 1
    assert report["fill_totals"]["missing_pnl"] == 1
    saved = client["fresh"]["orders"].find_one({"orderId": 7})
    assert not saved["terminated"]
    assert saved["legacy_accounted_exec_ids"] == ["exec-1"]
    assert "applied_fill_keys" not in saved
    for document in client["fresh"]["orders"].documents:
        order_saver.save(document)
    for document in client["fresh"]["state"].documents:
        state_saver.save(document)
    book = Book(
        order_saver=order_saver, state_saver=state_saver, restore=True, save_async=False
    )
    info = book.orders.by_id(7)
    (item,) = info.trade.fills
    assert not book.recover_terminal_executions(info, [item])
    assert not book.apply_fill(info.trade, item)
    assert book.update_commission(
        info.trade, item, ibi.CommissionReport(execId="exec-1", commission=1)
    )
    assert book.positions.filled_quantity(current.contract) == 1
    (saved,) = order_saver.read({"orderId": 7})
    assert saved["legacy_accounted_exec_ids"] == ["exec-1"]
    assert len(saved["fills"]) == 1
    assert saved["fills"][0]["commission_report"]


@pytest.mark.parametrize(
    "problem",
    [
        "mixed",
        "quantity",
        "completed_quantity",
        "pruned",
        "unaccounted_stop",
        "nonterminal",
    ],
)
def test_unsettled_or_ambiguous_evidence_blocks_writes(problem):
    client = migration_client()
    stop = client["legacy"]["orders"].documents[1]
    current = decode_tree(stop["trade"])
    if problem == "mixed":
        current.order.account = "another"
    if problem == "quantity":
        current.orderStatus.filled = 1
    if problem == "completed_quantity":
        current.order.filledQuantity = 1
    if problem == "pruned":
        stop["active"] = False
    if problem == "nonterminal":
        current.orderStatus.status = "Inactive"
    if problem == "unaccounted_stop":
        item = legacy_trade().fills[0]
        item.execution.orderId = 8
        item.execution.permId = 100
        item.execution.side = "SLD"
        item.execution.execId = "offline"
        current.fills = [item]
        stop["accounted_exec_ids"] = []
    stop["trade"] = tree(current)
    with pytest.raises(ValueError):
        apply_fake(client)
    assert not client["fresh"]["state"].documents


@pytest.mark.parametrize("drift", [True, False])
def test_readback_refuses_corruption_or_source_drift(monkeypatch, drift):
    client = migration_client()
    orders = client["fresh"]["orders"]
    insert = orders.insert_many

    def change(rows, ordered):
        insert(rows, ordered)
        if drift:
            client["legacy"]["blotter"].documents[0]["commission"] = 0
        else:
            orders.documents[0]["params"]["price"] = 3

    monkeypatch.setattr(orders, "insert_many", change)
    with pytest.raises(RuntimeError, match="Source changed|conversion plan"):
        apply_fake(client)
    assert (
        client["fresh"]["state"].find_one({"state_key": "book:current"})[
            "schema_version"
        ]
        == 0
    )


async def test_settled_flat_conversion_starts_new_short_with_fresh_inputs(
    atom_runtime_factory, order_saver, state_saver
):
    from signal_execution_harness import PositionBroker
    from haymaker.components import (
        BracketExecutionModel,
        FixedStop,
        PositionTarget,
        TargetIntent,
    )
    from haymaker.controller import Controller

    client = migration_client()
    snapshot = client["legacy"]["strategies"].documents[0]
    snapshot["alpha"].update(position=0, lock=1, params={"open": {"atr": 5}})
    old_stop = client["legacy"]["orders"].documents[1]
    stop = decode_tree(old_stop["trade"])
    stop.orderStatus.status = ibi.OrderStatus.Cancelled
    old_stop["trade"] = tree(stop)
    before = deepcopy(snapshot)
    first = convert_latest_strategy_snapshot(snapshot, source_database="legacy")
    report = apply_fake(client, auto_roll_futures=False)
    assert report["book_restoration"]["auto_roll_futures"] is False
    with pytest.raises(RuntimeError, match="conversion"):
        apply_fake(client)
    assert snapshot == before
    assert first == convert_latest_strategy_snapshot(snapshot, source_database="legacy")
    for row in client["fresh"]["state"].documents:
        state_saver.save(row)
    for row in client["fresh"]["orders"].documents:
        assert row["position_id"] == "position"
        order_saver.save(row)
    book = Book(
        auto_roll_futures=False,
        order_saver=order_saver,
        state_saver=state_saver,
        restore=True,
        save_async=False,
    )
    broker = PositionBroker()
    runtime = atom_runtime_factory(ib=broker, book_=book)
    runtime.bind_controller(Controller(trader=runtime.trader))
    model = BracketExecutionModel("alpha", name="legacy:alpha", stop=FixedStop(2))
    model.recover()
    assert not broker.submitted
    model.onData(
        PositionTarget(
            signal_key="alpha",
            contract=stop.contract,
            target_quantity=-1,
            intent=TargetIntent.OPEN,
            metadata={"atr": 12},
        )
    )
    (entry,) = broker.submitted
    info = book.orders.by_id(entry.order.orderId)
    assert info.position_id and info.position_id != "position"
    assert info.params["atr"] == 12
    assert book.positions.blocked_direction("alpha") == 1
    await broker.fill(entry, price=100)
    assert book.positions.blocked_direction("alpha") is None
    assert broker.submitted[1].order.auxPrice == 124


@pytest.mark.parametrize(
    "evidence", ["verified", "rolled", "different_open", "wrong_price", "wrong_owner"]
)
def test_conversion_requires_attributed_entry_and_matching_memo(evidence):
    client = migration_client()
    source = client["legacy"]
    snapshot = source["strategies"].documents[0]["alpha"]
    memo = dict(
        strategy="alpha",
        position_id="position",
        action="BUY",
        amount=1,
        price=100,
        contract=legacy_trade().contract,
        vol_field_name="atr",
        vol_field_value=5,
    )
    if evidence == "rolled":
        memo["contract"] = ibi.Future("ES", conId=99, exchange="CME")
    if evidence == "different_open":
        source["orders"].documents[0]["params"]["position_id"] = "earlier"
    if evidence == "wrong_price":
        memo["price"] = 101
    if evidence == "wrong_owner":
        memo["position_id"] = "earlier"
    snapshot["params"] = tree({"stop-loss": memo})
    apply_fake(client)
    state = next(
        row
        for row in client["fresh"]["state"].documents
        if row.get("signal_key") == "alpha"
    )
    assert state["stop_installed"] and state["protection_inputs"] == {"atr": 5}
    if evidence == "verified":
        assert state["entry_price"] == 100
        assert state["entry_quantity"] == 1
        assert decode_tree(state["entry_contract"]) == legacy_trade().contract
        assert state["price_adjustment"] == 0
    else:
        assert (
            state["entry_price"]
            is state["entry_contract"]
            is state["price_adjustment"]
            is None
        )


def test_conversion_preserves_client_evidence_by_source():
    trade = legacy_trade()
    trade.fills[0].execution.clientId = 8
    document = convert_order(
        {"strategy": "alpha", "action": "OPEN", "clientId": 7, "trade": tree(trade)},
        source_database="legacy",
    )
    info = OrderInfo.decode(document)
    assert (
        info.clientId,
        info.trade.order.clientId,
        info.fills[0].execution.clientId,
    ) == (7, 2, 8)
