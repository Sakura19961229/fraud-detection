import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fraud_detection.api import create_app
from fraud_detection.config import Settings
from fraud_detection.models import Transaction
from fraud_detection.phase2_graph import (
    FraudState,
    MockNarrativeGenerator,
    derive_factors,
    validate_narrative,
)
from fraud_detection.phase2_models import (
    InvestigationNarrative,
    NarrativeEvidence,
    RiskFactor,
)
from fraud_detection.repositories import JsonFraudRepository


def transaction(repository: JsonFraudRepository, name: str) -> dict[str, object]:
    scenario = repository.get_scenario(name)
    assert scenario is not None
    return scenario.transaction.model_dump(mode="json")


def sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    result: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        lines = block.splitlines()
        event = next(line[7:] for line in lines if line.startswith("event: "))
        data = json.loads(next(line[6:] for line in lines if line.startswith("data: ")))
        result.append((event, data))
    return result


def test_low_and_high_complete_automatically(
    settings: Settings, repository: JsonFraudRepository
) -> None:
    with TestClient(create_app(settings)) as client:
        low = client.post("/v2/investigations", json=transaction(repository, "normal_daily"))
        high = client.post("/v2/investigations", json=transaction(repository, "combined_high_risk"))

    assert low.status_code == 200
    assert low.json()["status"] == "COMPLETED"
    assert low.json()["original_risk_score"] == 5
    assert low.json()["final_action"] == "ALLOW"
    assert low.json()["decision_source"] == "AUTO"
    assert high.status_code == 200
    assert high.json()["status"] == "COMPLETED"
    assert high.json()["original_risk_score"] == 100
    assert high.json()["final_action"] == "BLOCK"


def test_medium_interrupt_query_list_and_approve(
    settings: Settings, repository: JsonFraudRepository
) -> None:
    with TestClient(create_app(settings)) as client:
        pending = client.post("/v2/investigations", json=transaction(repository, "large_amount"))
        assert pending.status_code == 202
        body = pending.json()
        thread_id = body["thread_id"]
        assert body["status"] == "PENDING_REVIEW"
        assert body["original_risk_score"] == 40

        queried = client.get(f"/v2/investigations/{thread_id}")
        reviews = client.get("/v2/reviews", params={"limit": 1})
        resumed = client.post(
            f"/v2/investigations/{thread_id}/resume",
            json={"action": "APPROVE", "reviewer_id": "reviewer-1", "reason": "已核验"},
        )
        duplicate = client.post(
            f"/v2/investigations/{thread_id}/resume",
            json={"action": "REJECT", "reviewer_id": "reviewer-2", "reason": "重复"},
        )

    assert queried.status_code == 200, queried.text
    assert reviews.status_code == 200
    assert reviews.json()["items"][0]["thread_id"] == thread_id
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "COMPLETED"
    assert resumed.json()["final_action"] == "ALLOW"
    assert resumed.json()["decision_source"] == "HUMAN"
    assert duplicate.status_code == 409


def test_override_score_can_disagree_with_action(
    settings: Settings, repository: JsonFraudRepository
) -> None:
    with TestClient(create_app(settings)) as client:
        pending = client.post(
            "/v2/investigations", json=transaction(repository, "new_device")
        ).json()
        response = client.post(
            f"/v2/investigations/{pending['thread_id']}/resume",
            json={
                "action": "OVERRIDE_SCORE",
                "reviewer_id": "reviewer-1",
                "reason": "电话核验后仍拒绝",
                "adjusted_score": 10,
                "final_action": "BLOCK",
            },
        )

    assert response.status_code == 200
    result = response.json()
    assert result["final_risk_score"] == 10
    assert result["final_risk_level"] == "LOW"
    assert result["final_action"] == "BLOCK"


def test_pending_can_resume_after_application_restart(
    settings: Settings, repository: JsonFraudRepository
) -> None:
    with TestClient(create_app(settings)) as first:
        pending = first.post(
            "/v2/investigations", json=transaction(repository, "large_amount")
        ).json()
    with TestClient(create_app(settings)) as second:
        response = second.post(
            f"/v2/investigations/{pending['thread_id']}/resume",
            json={"action": "REJECT", "reviewer_id": "reviewer-1", "reason": "拒绝"},
        )
    assert response.status_code == 200
    assert response.json()["final_action"] == "BLOCK"


def test_sse_exposes_curated_workflow_events(
    settings: Settings, repository: JsonFraudRepository
) -> None:
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/v2/investigations/stream", json=transaction(repository, "normal_daily")
        )

    assert response.status_code == 200
    events = sse_events(response.text)
    names = [name for name, _ in events]
    assert names[0] == "workflow_start"
    assert names[-2:] == ["response", "done"]
    assert "tool_start" in names
    assert "tool_end" in names
    assert "score_completed" in names
    assert names.count("node_start") >= 10
    assert not {"on_chat_model_stream", "on_chain_stream"} & set(names)
    derive_start = next(
        index
        for index, (name, event) in enumerate(events)
        if name == "node_start" and event["data"].get("node") == "derive_risk_factors"
    )
    collection_ends = [
        index
        for index, (name, event) in enumerate(events)
        if name == "node_end"
        and event["data"].get("node")
        in {
            "collect_user_profile",
            "collect_recent_transactions",
            "collect_device",
            "collect_merchant",
        }
    ]
    assert len(collection_ends) == 4
    assert max(collection_ends) < derive_start


def test_cross_currency_produces_zero_score_missing_factor() -> None:
    tx = Transaction.model_validate(
        {
            "transaction_id": "cross-currency",
            "user_id": "user_normal",
            "amount": "1000",
            "currency": "EUR",
            "merchant_id": "merchant_safe",
            "device_id": "device_known",
            "country": "US",
            "occurred_at": "2026-08-06T00:00:00Z",
        }
    )
    state: FraudState = {
        "thread_id": "thread",
        "transaction": tx.model_dump(mode="json"),
        "profile_lookup": {
            "data": {
                "user_id": "user_normal",
                "average_amount": "80",
                "base_currency": "USD",
                "usual_countries": ["US"],
                "usual_device_ids": ["device_known"],
                "account_age_days": 10,
            },
        },
        "transactions_lookup": {"data": []},
        "device_lookup": {
            "data": {
                "device_id": "device_known",
                "known_user_ids": ["user_normal"],
                "compromised": False,
                "risk_score": 0.01,
                "description": "known",
                "known_for_user": True,
            },
        },
        "merchant_lookup": {
            "data": {
                "merchant_id": "merchant_safe",
                "name": "safe",
                "category": "grocery",
                "fraud_rate": 0.001,
                "chargeback_count_30d": 0,
                "risk_note": "safe",
            },
        },
    }
    factors = derive_factors(state)
    currency = next(item for item in factors if item.factor_id == "amount_cross_currency")
    assert currency.score_delta == 0
    assert currency.direction == "MISSING"


def test_success_audit_written_once_and_workflow_events_exist(
    settings: Settings, repository: JsonFraudRepository
) -> None:
    with TestClient(create_app(settings)) as client:
        response = client.post("/v2/investigations", json=transaction(repository, "normal_daily"))
        thread_id = response.json()["thread_id"]
        client.get(f"/v2/investigations/{thread_id}")

    result_lines = Path(settings.audit_file).read_text(encoding="utf-8").splitlines()
    workflow_lines = Path(settings.workflow_audit_file).read_text(encoding="utf-8").splitlines()
    assert len(result_lines) == 1
    assert json.loads(result_lines[0])["thread_id"] == thread_id
    statuses = [json.loads(line)["event"] for line in workflow_lines]
    assert "STARTED" in statuses
    assert "SCORED" in statuses
    assert "COMPLETED" in statuses


def test_failed_workflow_retries_same_thread(
    monkeypatch: Any, settings: Settings, repository: JsonFraudRepository
) -> None:
    class FailsOnceNarrator:
        model_name = "fails-once"

        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, *args: Any) -> InvestigationNarrative:
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("temporary narrative failure")
            return await MockNarrativeGenerator().generate(*args)

    narrator = FailsOnceNarrator()
    monkeypatch.setattr(
        "fraud_detection.phase2_service.build_narrative_generator", lambda _: narrator
    )
    with TestClient(create_app(settings)) as client:
        failed = client.post("/v2/investigations", json=transaction(repository, "normal_daily"))
        assert failed.status_code == 502
        thread_id = failed.json()["detail"]["thread_id"]
        stored = client.get(f"/v2/investigations/{thread_id}")
        retried = client.post(f"/v2/investigations/{thread_id}/retry")
        conflict = client.post(f"/v2/investigations/{thread_id}/retry")

    assert stored.json()["status"] == "FAILED"
    assert retried.status_code == 200
    assert retried.json()["thread_id"] == thread_id
    assert retried.json()["status"] == "COMPLETED"
    assert retried.json()["retry_count"] == 1
    assert conflict.status_code == 409


def test_pending_and_resume_sse_contract(
    settings: Settings, repository: JsonFraudRepository
) -> None:
    with TestClient(create_app(settings)) as client:
        pending_stream = client.post(
            "/v2/investigations/stream", json=transaction(repository, "large_amount")
        )
        pending_events = sse_events(pending_stream.text)
        pending_result = next(
            data["data"] for name, data in pending_events if name == "review_required"
        )
        thread_id = pending_result["thread_id"]
        resumed_stream = client.post(
            f"/v2/investigations/{thread_id}/resume/stream",
            json={"action": "APPROVE", "reviewer_id": "reviewer-sse", "reason": "已核验"},
        )

    assert [name for name, _ in pending_events][-2:] == ["review_required", "done"]
    assert pending_events[-1][1]["data"]["status"] == "pending_review"
    resumed_events = sse_events(resumed_stream.text)
    assert [name for name, _ in resumed_events][:2] == ["workflow_start", "review_resumed"]
    assert [name for name, _ in resumed_events][-2:] == ["response", "done"]


def test_unknown_narrative_factor_is_rejected() -> None:
    factor = RiskFactor.model_validate(
        {
            "factor_id": "known",
            "category": "baseline",
            "direction": "RISK",
            "severity": "INFO",
            "score_delta": 5,
            "description": "known fact",
            "source_tools": ["ruleset"],
        }
    )
    narrative = InvestigationNarrative(
        summary="测试",
        evidence=[NarrativeEvidence(factor_ids=["invented"], description="不存在")],
    )
    with pytest.raises(ValueError, match="unknown factor"):
        validate_narrative(narrative, [factor])


def test_review_field_combinations_are_validated(
    settings: Settings, repository: JsonFraudRepository
) -> None:
    with TestClient(create_app(settings)) as client:
        pending = client.post(
            "/v2/investigations", json=transaction(repository, "large_amount")
        ).json()
        response = client.post(
            f"/v2/investigations/{pending['thread_id']}/resume",
            json={
                "action": "OVERRIDE_SCORE",
                "reviewer_id": "reviewer",
                "reason": "missing score and action",
            },
        )
    assert response.status_code == 422
