import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fraud_detection.api import create_app
from fraud_detection.config import Settings
from fraud_detection.repositories import JsonFraudRepository
from fraud_detection.service import InvestigationService


@pytest.mark.live
@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY is not configured")
def test_live_gpt_5_5_smoke(tmp_path: Path) -> None:
    settings = Settings(
        agent_mode="live",
        openai_model="gpt-5.5",
        data_dir=Path("data/fixtures"),
        audit_file=tmp_path / "live-audit.jsonl",
        log_file=tmp_path / "live.log",
    )
    repository = JsonFraudRepository(settings.data_dir)
    scenario = repository.get_scenario("normal_daily")
    assert scenario is not None
    result = InvestigationService(settings, repository).investigate(scenario.transaction)
    assert result.model == "gpt-5.5"
    assert result.tools_used


@pytest.mark.live
@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY is not configured")
def test_live_gpt_5_5_sse_smoke(tmp_path: Path) -> None:
    settings = Settings(
        agent_mode="live",
        openai_model="gpt-5.5",
        data_dir=Path("data/fixtures"),
        audit_file=tmp_path / "live-stream-audit.jsonl",
        log_file=tmp_path / "live-stream.log",
    )
    repository = JsonFraudRepository(settings.data_dir)
    scenario = repository.get_scenario("normal_daily")
    assert scenario is not None
    client = TestClient(create_app(settings))
    with client.stream(
        "POST",
        "/v1/investigations/stream",
        json=scenario.transaction.model_dump(mode="json"),
    ) as response:
        assert response.status_code == 200
        body = "".join(response.iter_text())
    assert "event: tool_start" in body
    assert "event: tool_end" in body
    assert "event: response" in body
    assert "event: done" in body
    assert "event: error" not in body
