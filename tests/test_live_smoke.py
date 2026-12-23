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
        data_backend="json",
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
        data_backend="json",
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


@pytest.mark.live
@pytest.mark.skipif(not os.getenv("OPENAI_API_KEY"), reason="OPENAI_API_KEY is not configured")
def test_live_gpt_5_5_phase2_interrupt_resume_smoke(tmp_path: Path) -> None:
    settings = Settings(
        agent_mode="live",
        openai_model="gpt-5.5",
        data_backend="json",
        data_dir=Path("data/fixtures"),
        audit_file=tmp_path / "live-phase2-audit.jsonl",
        workflow_audit_file=tmp_path / "live-phase2-workflow.jsonl",
        checkpoint_db_path=tmp_path / "live-phase2.db",
        log_file=tmp_path / "live-phase2.log",
    )
    repository = JsonFraudRepository(settings.data_dir)
    scenario = repository.get_scenario("large_amount")
    assert scenario is not None
    with TestClient(create_app(settings)) as client:
        pending = client.post(
            "/v2/investigations",
            json=scenario.transaction.model_dump(mode="json"),
        )
        assert pending.status_code == 202
        resumed = client.post(
            f"/v2/investigations/{pending.json()['thread_id']}/resume",
            json={
                "action": "APPROVE",
                "reviewer_id": "live-smoke",
                "reason": "Phase 2 live smoke test",
            },
        )
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "COMPLETED"
    assert resumed.json()["model"] == "gpt-5.5"


@pytest.mark.live
@pytest.mark.skipif(
    Settings().deepseek_api_key is None, reason="deepseek_api_key is not configured"
)
def test_live_deepseek_tool_calling_smoke(tmp_path: Path) -> None:
    settings = Settings(
        agent_mode="live",
        llm_provider="deepseek",
        data_backend="json",
        data_dir=Path("data/fixtures"),
        audit_file=tmp_path / "live-deepseek-audit.jsonl",
        log_file=tmp_path / "live-deepseek.log",
    )
    repository = JsonFraudRepository(settings.data_dir)
    scenario = repository.get_scenario("normal_daily")
    assert scenario is not None
    result = InvestigationService(settings, repository).investigate(scenario.transaction)
    assert result.model == settings.deepseek_model
    assert result.tools_used


@pytest.mark.live
@pytest.mark.skipif(
    Settings().deepseek_api_key is None, reason="deepseek_api_key is not configured"
)
def test_live_deepseek_phase2_interrupt_resume_smoke(tmp_path: Path) -> None:
    settings = Settings(
        agent_mode="live",
        llm_provider="deepseek",
        data_backend="json",
        data_dir=Path("data/fixtures"),
        audit_file=tmp_path / "live-deepseek-phase2-audit.jsonl",
        workflow_audit_file=tmp_path / "live-deepseek-phase2-workflow.jsonl",
        checkpoint_db_path=tmp_path / "live-deepseek-phase2.db",
        log_file=tmp_path / "live-deepseek-phase2.log",
    )
    repository = JsonFraudRepository(settings.data_dir)
    scenario = repository.get_scenario("large_amount")
    assert scenario is not None
    with TestClient(create_app(settings)) as client:
        pending = client.post(
            "/v2/investigations",
            json=scenario.transaction.model_dump(mode="json"),
        )
        assert pending.status_code == 202
        pending_result = pending.json()
        assert pending_result["status"] == "PENDING_REVIEW"
        assert pending_result["model"] == settings.deepseek_model
        assert pending_result["narrative"]["evidence"]
        known_factor_ids = {factor["factor_id"] for factor in pending_result["risk_factors"]}
        referenced_factor_ids = {
            factor_id
            for evidence in pending_result["narrative"]["evidence"]
            for factor_id in evidence["factor_ids"]
        }
        assert referenced_factor_ids <= known_factor_ids

        resumed = client.post(
            f"/v2/investigations/{pending_result['thread_id']}/resume",
            json={
                "action": "APPROVE",
                "reviewer_id": "deepseek-live-smoke",
                "reason": "DeepSeek Phase 2 live smoke test",
            },
        )
    assert resumed.status_code == 200
    final_result = resumed.json()
    assert final_result["status"] == "COMPLETED"
    assert final_result["thread_id"] == pending_result["thread_id"]
    assert final_result["decision_source"] == "HUMAN"
    assert final_result["final_action"] == "ALLOW"
    assert final_result["model"] == settings.deepseek_model


@pytest.mark.live
@pytest.mark.skipif(
    Settings().deepseek_api_key is None or not Settings().fraud_db_path.is_file(),
    reason="deepseek_api_key or the built SQLite dataset is not available",
)
def test_live_deepseek_multi_agent_investigation_smoke(tmp_path: Path) -> None:
    import asyncio

    from fraud_detection.features import SqliteFeatureStore
    from fraud_detection.investigation import MultiAgentInvestigator
    from fraud_detection.repositories import SqliteFraudRepository
    from fraud_detection.router import Router
    from fraud_detection.scorecard import load_calibration

    settings = Settings(
        agent_mode="live",
        llm_provider="deepseek",
        log_file=tmp_path / "live-d3.log",
    )
    db = settings.fraud_db_path
    repository = SqliteFraudRepository(db)
    router = Router(repository, SqliteFeatureStore(db), load_calibration(db))
    scenario = repository.get_scenario("replay_account_takeover")
    assert scenario is not None
    investigator = MultiAgentInvestigator(settings, repository, SqliteFeatureStore(db), router)
    report = asyncio.run(investigator.investigate(scenario.transaction))
    assert report.model == settings.deepseek_model
    assert report.valid_findings > 0
    assert report.coverage > 0
    assert report.token_usage["total_tokens"] > 0


@pytest.mark.live
@pytest.mark.skipif(
    Settings().deepseek_api_key is None or not Settings().fraud_db_path.is_file(),
    reason="deepseek_api_key or the built SQLite dataset is not available",
)
def test_live_deepseek_decision_workflow_smoke(tmp_path: Path) -> None:
    import asyncio

    from fraud_detection.decision import DecisionResult, DecisionService, DecisionStatus
    from fraud_detection.features import SqliteFeatureStore
    from fraud_detection.repositories import SqliteFraudRepository
    from fraud_detection.router import Router
    from fraud_detection.scorecard import load_calibration

    settings = Settings(
        agent_mode="live",
        llm_provider="deepseek",
        log_file=tmp_path / "live-d4.log",
        checkpoint_db_path=tmp_path / "live-d4.db",
        critic_scope="all",  # exercise the LLM critic even when no finding is decisive
    )
    db = settings.fraud_db_path
    repository = SqliteFraudRepository(db)
    store = SqliteFeatureStore(db)
    service = DecisionService(
        settings, repository, store, Router(repository, store, load_calibration(db))
    )
    scenario = repository.get_scenario("replay_legit_travel")
    assert scenario is not None

    async def run() -> DecisionResult:
        try:
            return await service.decide(scenario.transaction)
        finally:
            await service.close()

    result = asyncio.run(run())
    assert result.investigation is not None
    assert not result.investigation.degraded, result.investigation.degraded_reasons
    assert result.critic is not None and result.critic.llm_reviewed
    assert result.status in {
        DecisionStatus.COMPLETED,
        DecisionStatus.PENDING_OTP,
        DecisionStatus.PENDING_REVIEW,
    }
