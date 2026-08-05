import os
from pathlib import Path

import pytest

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
