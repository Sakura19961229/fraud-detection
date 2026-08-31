from typing import NoReturn

from fastapi.testclient import TestClient

from fraud_detection.agent import UpstreamAgentError
from fraud_detection.api import create_app
from fraud_detection.config import Settings
from fraud_detection.repositories import JsonFraudRepository


def test_health_and_investigation(settings: Settings, repository: JsonFraudRepository) -> None:
    client = TestClient(create_app(settings))
    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json() == {
        "status": "ok",
        "mode": "mock",
        "model": "deterministic-mock-v1",
    }

    scenario = repository.get_scenario("normal_daily")
    assert scenario is not None
    response = client.post("/v1/investigations", json=scenario.transaction.model_dump(mode="json"))
    assert response.status_code == 200
    assert response.json()["transaction_id"] == "demo_normal_daily"


def test_validation_error_is_422(settings: Settings) -> None:
    client = TestClient(create_app(settings))
    response = client.post("/v1/investigations", json={"transaction_id": "incomplete"})
    assert response.status_code == 422


def test_live_without_key_is_503(settings: Settings, repository: JsonFraudRepository) -> None:
    live = Settings(**{**settings.model_dump(), "agent_mode": "live", "openai_api_key": None})
    client = TestClient(create_app(live))
    scenario = repository.get_scenario("normal_daily")
    assert scenario is not None
    response = client.post("/v1/investigations", json=scenario.transaction.model_dump(mode="json"))
    assert response.status_code == 503


def test_deepseek_live_without_key_is_503(
    settings: Settings, repository: JsonFraudRepository
) -> None:
    live = Settings(
        **{
            **settings.model_dump(),
            "agent_mode": "live",
            "llm_provider": "deepseek",
            "deepseek_api_key": None,
        }
    )
    client = TestClient(create_app(live))
    assert client.get("/healthz").json()["model"] == "deepseek-v4-pro"
    scenario = repository.get_scenario("normal_daily")
    assert scenario is not None
    response = client.post("/v1/investigations", json=scenario.transaction.model_dump(mode="json"))
    assert response.status_code == 503
    assert "DEEPSEEK_API_KEY" in response.json()["detail"]


class FailingRunner:
    model_name = "failing-test-model"

    def assess(self, transaction: object) -> NoReturn:
        raise UpstreamAgentError("OpenAI Agent 调用失败")


def test_upstream_failure_is_502(
    monkeypatch: object, settings: Settings, repository: JsonFraudRepository
) -> None:
    from pytest import MonkeyPatch

    assert isinstance(monkeypatch, MonkeyPatch)
    monkeypatch.setattr("fraud_detection.service.build_investigator", lambda *_: FailingRunner())
    client = TestClient(create_app(settings))
    scenario = repository.get_scenario("normal_daily")
    assert scenario is not None
    response = client.post("/v1/investigations", json=scenario.transaction.model_dump(mode="json"))
    assert response.status_code == 502
