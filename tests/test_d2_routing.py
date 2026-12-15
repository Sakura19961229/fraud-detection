import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from fraud_detection.api import create_app
from fraud_detection.config import Settings
from fraud_detection.data_builder import SCHEMA
from fraud_detection.features import SqliteFeatureStore
from fraud_detection.gateway import canonical_payload
from fraud_detection.models import Transaction
from fraud_detection.repositories import SqliteFraudRepository
from fraud_detection.router import Router, evaluate_routing
from fraud_detection.scorecard import (
    _pick_thresholds,
    _Scored,
    calibrate,
    collect_features,
    load_calibration,
    save_calibration,
    score_snapshot,
)
from fraud_detection.tools import build_drilldown_tools

AT = datetime(2020, 1, 10, 12, 0, tzinfo=UTC)


def make_db(path: Path, rows: list[dict[str, object]]) -> Path:
    connection = sqlite3.connect(path)
    connection.executescript(SCHEMA)
    for index, row in enumerate(rows):
        data = {
            "transaction_id": f"t{index}",
            "user_id": "alice",
            "amount": "20.00",
            "currency": "USD",
            "merchant_id": "m1",
            "category": "grocery_pos",
            "channel": "pos",
            "device_id": "d_alice",
            "country": "US",
            "merchant_lat": 0.0,
            "merchant_long": 0.0,
            "split": "history",
            "is_fraud": 0,
            "fraud_pattern": None,
            "source": "test",
            **row,
        }
        offset = data.pop("minutes_before")
        assert isinstance(offset, int | float)
        data["occurred_at"] = (AT - timedelta(minutes=offset)).isoformat()
        columns = ", ".join(data)
        marks = ", ".join("?" for _ in data)
        connection.execute(
            f"INSERT INTO transactions ({columns}) VALUES ({marks})", list(data.values())
        )
    connection.commit()
    connection.close()
    return path


def test_velocity_and_card_testing_only_look_backwards(tmp_path: Path) -> None:
    db = make_db(
        tmp_path / "f.db",
        [
            {"minutes_before": 10, "amount": "1.50", "channel": "online", "merchant_id": "m2"},
            {"minutes_before": 20, "amount": "0.99", "channel": "online", "merchant_id": "m3"},
            {"minutes_before": 90, "amount": "2.00", "channel": "online"},  # outside 60 min
            {"minutes_before": 600},
            {"minutes_before": 60 * 24 * 10},
            {"minutes_before": -5, "amount": "1.00", "channel": "online"},  # in the future
        ],
    )
    store = SqliteFeatureStore(db)
    velocity = store.velocity("alice", AT)
    assert (velocity["count_1h"], velocity["count_24h"], velocity["count_30d"]) == (2, 4, 5)
    testing = store.card_testing("alice", AT)
    assert testing["small_online_count"] == 2
    assert testing["distinct_merchants"] == 2


def test_geo_detects_impossible_travel(tmp_path: Path) -> None:
    db = make_db(tmp_path / "g.db", [{"minutes_before": 30, "country": "US"}])
    store = SqliteFeatureStore(db)
    geo = store.geo("alice", "GB", AT)
    assert geo["country_seen_before"] is False
    assert geo["previous_country"] == "US"
    assert geo["impossible_travel"] is True
    assert geo["implied_speed_kmh"] > 900
    assert store.geo("alice", "US", AT)["impossible_travel"] is False


def test_device_links_respect_label_delay_and_ignore_own_fraud(tmp_path: Path) -> None:
    day = 60 * 24
    db = make_db(
        tmp_path / "d.db",
        [
            {"minutes_before": 10 * day, "user_id": "bob", "device_id": "d_ring", "is_fraud": 1},
            {"minutes_before": 3 * day, "user_id": "carol", "device_id": "d_ring", "is_fraud": 1},
            {"minutes_before": 20 * day, "user_id": "alice", "device_id": "d_alice", "is_fraud": 1},
        ],
    )
    store = SqliteFeatureStore(db)
    ring = store.device_links("d_ring", "alice", AT)
    assert ring["used_by_user_before"] is False
    assert ring["other_user_count"] == 2
    # carol's fraud is only 3 days old: not yet confirmed under the 7-day label delay.
    assert ring["confirmed_fraud_user_count"] == 1
    own = store.device_links("d_alice", "alice", AT)
    assert own["used_by_user_before"] is True
    assert own["confirmed_fraud_user_count"] == 0


def test_drilldown_tools_wrap_store(tmp_path: Path) -> None:
    db = make_db(tmp_path / "t.db", [{"minutes_before": 30}])
    tools = {item.name: item for item in build_drilldown_tools(SqliteFeatureStore(db))}
    assert set(tools) == {
        "check_velocity",
        "check_card_testing",
        "check_geo_travel",
        "check_device_links",
        "check_merchant_recent",
    }
    result = tools["check_velocity"].invoke({"user_id": "alice", "at": AT.isoformat()})
    assert result["data"]["count_1h"] == 1


def test_threshold_picker_respects_review_budget() -> None:
    scored = (
        [_Scored(5, False, False, 80.0)]
        + [_Scored(20, False, False, 15.0)]
        + [_Scored(20, False, True, 1.0)]
        + [_Scored(60, False, True, 3.0)]
        + [_Scored(60, False, False, 1.0)]
    )
    # Leak budget 20%: allowing score 20 would leak 1/4 of fraud, so the safe threshold is 20,
    # which sends 20% of traffic to investigation.
    allow, block, binding, curve = _pick_thresholds(scored, 0.2, 0.99, 1.0)
    assert (allow, block, binding) == (20, None, "fraud_leak")
    assert curve[0].review_share == 1.0
    # A 5% review budget forces the threshold up and accepts the extra leak.
    allow, block, binding, _ = _pick_thresholds(scored, 0.2, 0.99, 0.05)
    assert (allow, block, binding) == (21, None, "review_budget")


@pytest.fixture
def calibrated_db(built_db: Path) -> Path:
    save_calibration(built_db, calibrate(built_db, SqliteFraudRepository(built_db)))
    return built_db


def test_calibration_round_trip_and_routing(calibrated_db: Path) -> None:
    calibration = load_calibration(calibrated_db)
    assert set(calibration.weights) >= {"device_new_for_user", "card_testing_burst"}
    assert all(0 <= weight <= 40 for weight in calibration.weights.values())
    repository = SqliteFraudRepository(calibrated_db)
    router = Router(repository, SqliteFeatureStore(calibrated_db), calibration)
    scenario = repository.list_scenarios()[0]
    decision = router.route(scenario.transaction)
    assert decision.calibration_version == calibration.version
    assert decision.score == min(100, sum(factor.score_delta for factor in decision.factors))

    evaluation = evaluate_routing(calibrated_db, router, legit_sample=200)
    shares = evaluation.lanes
    assert sum(lane["traffic_share"] for lane in shares.values()) == pytest.approx(1, abs=1e-3)
    assert sum(lane["fraud_share"] for lane in shares.values()) == pytest.approx(1, abs=1e-3)


def test_hard_rule_always_blocks(calibrated_db: Path) -> None:
    calibration = load_calibration(calibrated_db)
    repository = SqliteFraudRepository(calibrated_db)
    store = SqliteFeatureStore(calibrated_db)
    scenario = repository.list_scenarios()[0]
    snapshot = collect_features(scenario.transaction, repository, store)
    forced = snapshot.__class__(
        **{
            **snapshot.__dict__,
            "device_links": {**snapshot.device_links, "confirmed_fraud_user_count": 2},
        }
    )
    result = score_snapshot(forced, calibration)
    assert "device_confirmed_fraud" in result.hard_rules


def test_canonical_payload_ignores_formatting() -> None:
    base = {
        "transaction_id": "tx",
        "user_id": "u",
        "currency": "USD",
        "merchant_id": "m",
        "device_id": "d",
        "country": "US",
    }
    first = Transaction.model_validate(
        {**base, "amount": "120", "occurred_at": "2020-01-01T08:00:00+08:00"}
    )
    second = Transaction.model_validate(
        {**base, "amount": "120.00", "occurred_at": "2020-01-01T00:00:00Z"}
    )
    assert canonical_payload(first) == canonical_payload(second)


def gateway_client(settings: Settings, db: Path, keys: list[str] | None = None) -> TestClient:
    configured = Settings(
        **{
            **settings.model_dump(),
            "data_backend": "sqlite",
            "fraud_db_path": db,
            "gateway_api_keys": [SecretStr(key) for key in keys or []],
        }
    )
    return TestClient(create_app(configured))


def test_gateway_idempotency_and_conflict(settings: Settings, calibrated_db: Path) -> None:
    client = gateway_client(settings, calibrated_db)
    transaction = SqliteFraudRepository(calibrated_db).list_scenarios()[0].transaction
    payload = transaction.model_dump(mode="json")
    first = client.post("/v3/transactions", json=payload)
    assert first.status_code == 200
    assert first.json()["decision"] in {"ALLOW", "BLOCK", "PENDING_INVESTIGATION"}
    assert first.json()["idempotent_replay"] is False
    retry = client.post("/v3/transactions", json=payload)
    assert retry.status_code == 200
    assert retry.json()["idempotent_replay"] is True
    assert retry.json()["route"] == first.json()["route"]
    changed = {**payload, "amount": "9999.00"}
    assert client.post("/v3/transactions", json=changed).status_code == 409


def test_gateway_auth_and_unconfigured_backend(settings: Settings, calibrated_db: Path) -> None:
    transaction = SqliteFraudRepository(calibrated_db).list_scenarios()[0].transaction
    payload = transaction.model_dump(mode="json")
    secured = gateway_client(settings, calibrated_db, keys=["secret-1"])
    assert secured.post("/v3/transactions", json=payload).status_code == 401
    ok = secured.post("/v3/transactions", json=payload, headers={"X-API-Key": "secret-1"})
    assert ok.status_code == 200

    json_backend = TestClient(create_app(settings))
    response = json_backend.post("/v3/transactions", json=payload)
    assert response.status_code == 503
    assert "sqlite" in response.json()["detail"]
