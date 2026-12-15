import csv
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from fraud_detection.config import Settings
from fraud_detection.data_builder import BuildOptions, build_database
from fraud_detection.repositories import JsonFraudRepository, SqliteFraudRepository
from fraud_detection.scorecard import calibrate, save_calibration


@pytest.fixture(autouse=True)
def isolate_config_json(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Offline tests must not read the developer's local config.json."""
    if request.node.get_closest_marker("live") is None:
        monkeypatch.setattr("fraud_detection.config.CONFIG_FILE", Path("nonexistent-config.json"))


@pytest.fixture
def fixture_dir() -> Path:
    return Path("data/fixtures")


@pytest.fixture
def repository(fixture_dir: Path) -> JsonFraudRepository:
    return JsonFraudRepository(fixture_dir)


@pytest.fixture
def settings(tmp_path: Path, fixture_dir: Path) -> Settings:
    return Settings(
        agent_mode="mock",
        data_dir=fixture_dir,
        log_file=tmp_path / "logs" / "app.log",
        audit_file=tmp_path / "audit" / "results.jsonl",
        checkpoint_db_path=tmp_path / "checkpoints" / "phase2.db",
        workflow_audit_file=tmp_path / "audit" / "workflow-events.jsonl",
    )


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


@pytest.fixture
def calibrated_db(built_db: Path) -> Path:
    save_calibration(built_db, calibrate(built_db, SqliteFraudRepository(built_db)))
    return built_db
