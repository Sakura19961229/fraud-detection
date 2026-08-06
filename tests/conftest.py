from pathlib import Path

import pytest

from fraud_detection.config import Settings
from fraud_detection.repositories import JsonFraudRepository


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
