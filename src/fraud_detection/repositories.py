"""Replaceable read-only repositories backed by local fixtures or the built SQLite dataset."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, TypeAdapter

from fraud_detection.config import Settings
from fraud_detection.models import (
    DeviceRecord,
    HistoricalTransaction,
    MerchantRecord,
    Scenario,
    UserProfile,
)


class FraudRepository(Protocol):
    def get_user_profile(self, user_id: str) -> UserProfile | None: ...

    def get_recent_transactions(
        self, user_id: str, limit: int = 10, before: datetime | None = None
    ) -> list[HistoricalTransaction]: ...

    def get_device(self, device_id: str) -> DeviceRecord | None: ...

    def get_merchant(self, merchant_id: str) -> MerchantRecord | None: ...

    def list_scenarios(self) -> list[Scenario]: ...

    def get_scenario(self, name: str) -> Scenario | None: ...


def _load_list[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    with path.open(encoding="utf-8") as handle:
        raw = TypeAdapter(list[dict[str, object]]).validate_python(json.load(handle))
    return [model.model_validate(item) for item in raw]


class JsonFraudRepository:
    """Loads immutable fixture files once and serves typed lookups."""

    def __init__(self, data_dir: Path) -> None:
        self._profiles = {
            item.user_id: item for item in _load_list(data_dir / "users.json", UserProfile)
        }
        self._transactions = _load_list(data_dir / "transactions.json", HistoricalTransaction)
        self._devices = {
            item.device_id: item for item in _load_list(data_dir / "devices.json", DeviceRecord)
        }
        self._merchants = {
            item.merchant_id: item
            for item in _load_list(data_dir / "merchants.json", MerchantRecord)
        }
        self._scenarios = _load_list(data_dir / "scenarios.json", Scenario)

    def get_user_profile(self, user_id: str) -> UserProfile | None:
        return self._profiles.get(user_id)

    def get_recent_transactions(
        self, user_id: str, limit: int = 10, before: datetime | None = None
    ) -> list[HistoricalTransaction]:
        matches = [
            item
            for item in self._transactions
            if item.user_id == user_id and (before is None or item.occurred_at < before)
        ]
        return sorted(matches, key=lambda item: item.occurred_at, reverse=True)[:limit]

    def get_device(self, device_id: str) -> DeviceRecord | None:
        return self._devices.get(device_id)

    def get_merchant(self, merchant_id: str) -> MerchantRecord | None:
        return self._merchants.get(merchant_id)

    def list_scenarios(self) -> list[Scenario]:
        return list(self._scenarios)

    def get_scenario(self, name: str) -> Scenario | None:
        return next((item for item in self._scenarios if item.name == name), None)


class SqliteFraudRepository:
    """Read-only lookups over the database produced by ``fraud-detection data build``.

    A new connection is opened per call so that tools running in worker threads never
    share a connection.
    """

    def __init__(self, db_path: Path) -> None:
        if not db_path.is_file():
            raise FileNotFoundError(
                f"数据库 {db_path} 不存在，请先运行 `uv run fraud-detection data build`"
            )
        self._uri = f"{db_path.resolve().as_uri()}?mode=ro"

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self._uri, uri=True)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    def get_user_profile(self, user_id: str) -> UserProfile | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM user_profiles WHERE user_id = ?", (user_id,)
            ).fetchone()
        if row is None:
            return None
        return UserProfile(
            user_id=row["user_id"],
            average_amount=row["average_amount"],
            base_currency=row["base_currency"],
            usual_countries=json.loads(row["usual_countries"]),
            usual_device_ids=json.loads(row["usual_device_ids"]),
            account_age_days=row["account_age_days"],
            amount_p95=row["amount_p95"],
            usual_categories=json.loads(row["usual_categories"]),
            txn_count=row["txn_count"],
            profile_version=row["profile_version"],
            as_of=row["as_of"],
        )

    def get_recent_transactions(
        self, user_id: str, limit: int = 10, before: datetime | None = None
    ) -> list[HistoricalTransaction]:
        query = "SELECT * FROM transactions WHERE user_id = ?"
        params: list[object] = [user_id]
        if before is not None:
            query += " AND occurred_at < ?"
            params.append(before.astimezone(UTC).isoformat())
        query += " ORDER BY occurred_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [
            HistoricalTransaction(
                transaction_id=row["transaction_id"],
                user_id=row["user_id"],
                amount=row["amount"],
                currency=row["currency"],
                merchant_id=row["merchant_id"],
                country=row["country"],
                device_id=row["device_id"],
                occurred_at=row["occurred_at"],
                merchant_category=row["category"],
            )
            for row in rows
        ]

    def get_device(self, device_id: str) -> DeviceRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM devices WHERE device_id = ?", (device_id,)
            ).fetchone()
        if row is None:
            return None
        return DeviceRecord(
            device_id=row["device_id"],
            known_user_ids=json.loads(row["known_user_ids"]),
            risk_score=row["risk_score"],
            compromised=bool(row["compromised"]),
            description=row["description"],
        )

    def get_merchant(self, merchant_id: str) -> MerchantRecord | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM merchants WHERE merchant_id = ?", (merchant_id,)
            ).fetchone()
        if row is None:
            return None
        return MerchantRecord(
            merchant_id=row["merchant_id"],
            name=row["name"],
            category=row["category"],
            fraud_rate=row["fraud_rate"],
            chargeback_count_30d=row["chargeback_count_30d"],
            risk_note=row["risk_note"],
        )

    def list_scenarios(self) -> list[Scenario]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT name, description, transaction_json FROM scenarios ORDER BY rowid"
            ).fetchall()
        return [
            Scenario(
                name=row["name"],
                description=row["description"],
                transaction=json.loads(row["transaction_json"]),
            )
            for row in rows
        ]

    def get_scenario(self, name: str) -> Scenario | None:
        return next((item for item in self.list_scenarios() if item.name == name), None)


def build_repository(settings: Settings) -> FraudRepository:
    if settings.data_backend == "sqlite":
        return SqliteFraudRepository(settings.fraud_db_path)
    return JsonFraudRepository(settings.data_dir)
