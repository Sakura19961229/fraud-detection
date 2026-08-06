import json
from collections.abc import AsyncIterator
from typing import NoReturn

from fastapi.testclient import TestClient

from fraud_detection.agent import AgentStreamItem, UpstreamAgentError
from fraud_detection.api import create_app
from fraud_detection.config import Settings
from fraud_detection.repositories import JsonFraudRepository


def _parse_sse(body: str) -> list[tuple[str, dict[str, object]]]:
    parsed: list[tuple[str, dict[str, object]]] = []
    for block in body.strip().split("\n\n"):
        lines = block.splitlines()
        event_name = next(line[7:] for line in lines if line.startswith("event: "))
        data = next(line[6:] for line in lines if line.startswith("data: "))
        parsed.append((event_name, json.loads(data)))
    return parsed


def test_mock_sse_stream_has_tool_lifecycle_and_response(
    settings: Settings, repository: JsonFraudRepository
) -> None:
    client = TestClient(create_app(settings))
    scenario = repository.get_scenario("normal_daily")
    assert scenario is not None

    with client.stream(
        "POST",
        "/v1/investigations/stream",
        json=scenario.transaction.model_dump(mode="json"),
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse("".join(response.iter_text()))

    names = [name for name, _ in events]
    assert names == [
        "investigation_start",
        "tool_start",
        "tool_end",
        "tool_start",
        "tool_end",
        "tool_start",
        "tool_end",
        "tool_start",
        "tool_end",
        "response",
        "done",
    ]
    sequences = [payload["sequence"] for _, payload in events]
    assert all(isinstance(sequence, int) for sequence in sequences)
    assert sequences == list(range(1, len(events) + 1))
    response_payload = next(payload for name, payload in events if name == "response")
    result = response_payload["data"]
    assert isinstance(result, dict)
    assert result["transaction_id"] == "demo_normal_daily"
    assert result["tools_used"] == [
        "get_user_profile",
        "get_recent_transactions",
        "check_device",
        "check_merchant",
    ]
    assert len(settings.audit_file.read_text(encoding="utf-8").splitlines()) == 1


def test_stream_live_without_key_fails_before_sse(
    settings: Settings, repository: JsonFraudRepository
) -> None:
    live = Settings(**{**settings.model_dump(), "agent_mode": "live", "openai_api_key": None})
    client = TestClient(create_app(live))
    scenario = repository.get_scenario("normal_daily")
    assert scenario is not None
    response = client.post(
        "/v1/investigations/stream",
        json=scenario.transaction.model_dump(mode="json"),
    )
    assert response.status_code == 503
    assert response.headers["content-type"].startswith("application/json")


class StreamingFailingRunner:
    model_name = "failing-stream-model"

    def assess(self, transaction: object) -> NoReturn:
        raise UpstreamAgentError("unused")

    async def astream_assess(self, transaction: object) -> AsyncIterator[AgentStreamItem]:
        if False:
            yield {"type": "tool_start"}
        raise UpstreamAgentError("模拟上游流失败")


def test_stream_failure_uses_error_and_done_events(
    monkeypatch: object, settings: Settings, repository: JsonFraudRepository
) -> None:
    from pytest import MonkeyPatch

    assert isinstance(monkeypatch, MonkeyPatch)
    monkeypatch.setattr(
        "fraud_detection.service.build_investigator", lambda *_: StreamingFailingRunner()
    )
    client = TestClient(create_app(settings))
    scenario = repository.get_scenario("normal_daily")
    assert scenario is not None
    response = client.post(
        "/v1/investigations/stream",
        json=scenario.transaction.model_dump(mode="json"),
    )
    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert [name for name, _ in events] == ["investigation_start", "error", "done"]
    assert events[1][1]["data"] == {
        "code": "UPSTREAM_AGENT_ERROR",
        "message": "模拟上游流失败",
    }
    assert events[2][1]["data"] == {"status": "failed"}
    assert not settings.audit_file.exists()
