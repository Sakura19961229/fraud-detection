import csv
import json
import sqlite3
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pytest

from fraud_detection.config import Settings
from fraud_detection.data_builder import BuildOptions, build_database
from fraud_detection.repositories import SqliteFraudRepository, build_repository
from fraud_detection.service import InvestigationService
from fraud_detection.tools import build_tools

CUTOFF = datetime(2019, 10, 1, tzinfo=UTC)
HEADER = [
    "",
    "trans_date_trans_time",
    "cc_num",
    "merchant",
    "category",
    "amt",
    "first",
    "last",
    "gender",
    "street",
    "city",
    "state",
    "zip",
    "lat",
    "long",
    "city_pop",
    "job",
    "dob",
    "trans_num",
    "unix_time",
    "merch_lat",
    "merch_long",
    "is_fraud",
]
MERCHANTS = [
    ("fraud_Alpha Grocers", "grocery_pos"),
    ("fraud_Beta Online", "shopping_net"),
    ("fraud_Gamma Misc", "misc_net"),
    ("fraud_Delta Gas", "gas_transport"),
]


def write_sparkov_csv(path: Path, users: int = 12) -> None:
    start = datetime(2019, 8, 1)
    rows: list[list[str]] = []
    for user in range(users):
        for day in range(0, 120, 2):
            occurred = start + timedelta(days=day, hours=(user * 5 + day) % 24)
            merchant, category = MERCHANTS[(user + day) % len(MERCHANTS)]
            # Every third user gets one fraud burst before and one after the cutoff.
            fraud = user % 3 == 0 and day in (20, 22, 90, 92)
            amount = Decimal("900.00") if fraud else Decimal(20 + (user * 7 + day) % 60)
            rows.append(
                [
                    str(len(rows)),
                    f"{occurred.month}/{occurred.day}/{occurred.strftime('%y')} "
                    f"{occurred.hour}:{occurred.minute:02d}",
                    f"{4000 + user}.0",
                    merchant,
                    category,
                    str(amount),
                    f"First{user}",
                    f"Last{user}",
                    "F" if user % 2 else "M",
                    f"{user} Secret Street",
                    "Springfield",
                    "IL",
                    f"{60000 + user}",
                    "40.0",
                    "-89.0",
                    "1000",
                    "Engineer",
                    f"1/{user + 1}/85",
                    f"{user:04d}{day:04d}" + "a" * 24,
                    str(1325376000 + day * 86400 + user),
                    "40.1",
                    "-89.1",
                    "1" if fraud else "0",
                ]
            )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        writer.writerows(rows)


@pytest.fixture
def built_db(tmp_path: Path) -> Path:
    source = tmp_path / "sparkov.csv"
    write_sparkov_csv(source)
    db_path = tmp_path / "fraud.db"
    build_database(BuildOptions(source=source, db_path=db_path, users=None, seed=7, cutoff=CUTOFF))
    return db_path


def query(db_path: Path, sql: str, params: tuple[object, ...] = ()) -> list[sqlite3.Row]:
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    try:
        return connection.execute(sql, params).fetchall()
    finally:
        connection.close()


def test_build_drops_personal_data_and_is_deterministic(tmp_path: Path, built_db: Path) -> None:
    dump = "\n".join(sqlite3.connect(built_db).iterdump())
    assert "Secret Street" not in dump
    assert "First0" not in dump
    assert "Engineer" not in dump

    again = tmp_path / "again.db"
    build_database(
        BuildOptions(
            source=tmp_path / "sparkov.csv", db_path=again, users=None, seed=7, cutoff=CUTOFF
        )
    )
    sql = "SELECT * FROM transactions ORDER BY transaction_id"
    assert [tuple(row) for row in query(built_db, sql)] == [tuple(row) for row in query(again, sql)]


def test_build_rejects_non_sparkov_csv(tmp_path: Path) -> None:
    source = tmp_path / "other.csv"
    source.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        build_database(BuildOptions(source=source, db_path=tmp_path / "x.db", users=None))


def test_splits_labels_and_patterns(built_db: Path) -> None:
    rows = query(built_db, "SELECT split, occurred_at, is_fraud, fraud_pattern FROM transactions")
    for row in rows:
        expected = "replay" if row["occurred_at"] >= CUTOFF.isoformat() else "history"
        assert row["split"] == expected
        if row["is_fraud"]:
            assert row["fraud_pattern"] in {
                "stolen_card",
                "account_takeover",
                "card_testing_probe",
            }
        else:
            assert row["fraud_pattern"] in {
                None,
                "legit_new_device",
                "legit_shared_device",
                "legit_travel",
            }
    assert {row["split"] for row in rows if row["is_fraud"]} == {"history", "replay"}


def test_profiles_use_only_legitimate_history(built_db: Path) -> None:
    repository = SqliteFraudRepository(built_db)
    for (user_id,) in query(built_db, "SELECT user_id FROM user_profiles"):
        amounts = [
            Decimal(row["amount"])
            for row in query(
                built_db,
                "SELECT amount FROM transactions "
                "WHERE user_id = ? AND split = 'history' AND is_fraud = 0",
                (user_id,),
            )
        ]
        profile = repository.get_user_profile(user_id)
        assert profile is not None
        expected = (sum(amounts, Decimal(0)) / len(amounts)).quantize(
            Decimal("0.01"), rounding=ROUND_HALF_UP
        )
        assert profile.average_amount == expected
        assert profile.txn_count == len(amounts)
        assert profile.as_of == CUTOFF


def test_device_and_merchant_stats_never_see_replay(built_db: Path) -> None:
    for row in query(built_db, "SELECT device_id, known_user_ids FROM devices"):
        users = {
            item["user_id"]
            for item in query(
                built_db,
                "SELECT DISTINCT user_id FROM transactions "
                "WHERE device_id = ? AND split = 'history'",
                (row["device_id"],),
            )
        }
        assert set(json.loads(row["known_user_ids"])) == users

    for row in query(built_db, "SELECT merchant_id, fraud_rate FROM merchants"):
        stats = query(
            built_db,
            "SELECT COUNT(*) AS total, COALESCE(SUM(is_fraud), 0) AS frauds FROM transactions "
            "WHERE merchant_id = ? AND split = 'history'",
            (row["merchant_id"],),
        )[0]
        expected = stats["frauds"] / stats["total"] if stats["total"] else 0.0
        assert row["fraud_rate"] == pytest.approx(expected, abs=1e-6)


def test_recent_transactions_are_point_in_time(built_db: Path) -> None:
    repository = SqliteFraudRepository(built_db)
    scenario = repository.list_scenarios()[0]
    transaction = scenario.transaction
    history = repository.get_recent_transactions(transaction.user_id, 50, transaction.occurred_at)
    assert history
    assert all(item.occurred_at < transaction.occurred_at for item in history)
    assert transaction.transaction_id not in {item.transaction_id for item in history}

    tool = {item.name: item for item in build_tools(repository)}["get_recent_transactions"]
    result = tool.invoke(
        {
            "user_id": transaction.user_id,
            "limit": 50,
            "before": transaction.occurred_at.isoformat(),
        }
    )
    assert len(result["data"]) == len(history)


def test_sqlite_backend_runs_mock_investigation(built_db: Path, settings: Settings) -> None:
    sqlite_settings = Settings(
        **{**settings.model_dump(), "data_backend": "sqlite", "fraud_db_path": built_db}
    )
    repository = build_repository(sqlite_settings)
    scenarios = repository.list_scenarios()
    assert scenarios
    assert scenarios[0].name == "replay_normal"
    result = InvestigationService(sqlite_settings, repository).investigate(scenarios[0].transaction)
    assert result.transaction_id == scenarios[0].transaction.transaction_id


def test_missing_database_has_actionable_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="data build"):
        SqliteFraudRepository(tmp_path / "missing.db")
