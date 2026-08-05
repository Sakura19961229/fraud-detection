"""Replaceable read-only repositories backed by versioned local fixtures."""

import json
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, TypeAdapter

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
        self, user_id: str, limit: int = 10
    ) -> list[HistoricalTransaction]: ...

    def get_device(self, device_id: str) -> DeviceRecord | None: ...

    def get_merchant(self, merchant_id: str) -> MerchantRecord | None: ...

    def list_scenarios(self) -> list[Scenario]: ...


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

    def get_recent_transactions(self, user_id: str, limit: int = 10) -> list[HistoricalTransaction]:
        matches = [item for item in self._transactions if item.user_id == user_id]
        return sorted(matches, key=lambda item: item.occurred_at, reverse=True)[:limit]

    def get_device(self, device_id: str) -> DeviceRecord | None:
        return self._devices.get(device_id)

    def get_merchant(self, merchant_id: str) -> MerchantRecord | None:
        return self._merchants.get(merchant_id)

    def list_scenarios(self) -> list[Scenario]:
        return list(self._scenarios)

    def get_scenario(self, name: str) -> Scenario | None:
        return next((item for item in self._scenarios if item.name == name), None)
