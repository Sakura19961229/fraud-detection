from pathlib import Path

import pytest

from fraud_detection.config import Settings
from fraud_detection.repositories import JsonFraudRepository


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
