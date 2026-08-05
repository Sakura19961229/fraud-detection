import json
from pathlib import Path

import pytest

from fraud_detection.audit import JsonlAuditWriter
from fraud_detection.config import Settings
from fraud_detection.models import RecommendedAction, RiskLevel
from fraud_detection.repositories import JsonFraudRepository
from fraud_detection.service import InvestigationService


@pytest.mark.parametrize(
    ("scenario_name", "expected_level"),
    [
        ("normal_daily", RiskLevel.LOW),
        ("small_normal", RiskLevel.LOW),
        ("large_amount", RiskLevel.MEDIUM),
        ("new_device", RiskLevel.MEDIUM),
        ("foreign_country", RiskLevel.MEDIUM),
        ("combined_high_risk", RiskLevel.HIGH),
    ],
)
def test_all_mock_scenarios_are_stable(
    scenario_name: str,
    expected_level: RiskLevel,
    settings: Settings,
    repository: JsonFraudRepository,
) -> None:
    scenario = repository.get_scenario(scenario_name)
    assert scenario is not None
    result = InvestigationService(settings, repository).investigate(scenario.transaction)
    assert result.risk_level == expected_level
    assert result.tools_used == [
        "get_user_profile",
        "get_recent_transactions",
        "check_device",
        "check_merchant",
    ]
    assert result.disclaimer.startswith("仅用于概念验证")
    assert result.evidence


def test_high_risk_action_and_audit_jsonl(
    settings: Settings, repository: JsonFraudRepository
) -> None:
    scenario = repository.get_scenario("combined_high_risk")
    assert scenario is not None
    writer = JsonlAuditWriter(settings.audit_file)
    result = InvestigationService(settings, repository, audit_writer=writer).investigate(
        scenario.transaction
    )
    assert result.recommended_action == RecommendedAction.BLOCK
    lines = settings.audit_file.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[-1])
    assert record["investigation_id"] == result.investigation_id
    assert record["transaction_id"] == scenario.transaction.transaction_id


def test_audit_appends_one_record_per_result(
    tmp_path: Path, settings: Settings, repository: JsonFraudRepository
) -> None:
    audit_path = tmp_path / "append.jsonl"
    service = InvestigationService(settings, repository, JsonlAuditWriter(audit_path))
    scenario = repository.get_scenario("normal_daily")
    assert scenario is not None
    service.investigate(scenario.transaction)
    service.investigate(scenario.transaction)
    assert len(audit_path.read_text(encoding="utf-8").splitlines()) == 2
