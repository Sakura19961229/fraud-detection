"""Application service coordinating assessment, policy mapping, logging and audit."""

import logging
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

from fraud_detection.agent import AssessmentRunner, build_investigator
from fraud_detection.audit import JsonlAuditWriter
from fraud_detection.config import Settings
from fraud_detection.models import (
    InvestigationResult,
    RecommendedAction,
    RiskLevel,
    Transaction,
)
from fraud_detection.repositories import FraudRepository

DISCLAIMER = "仅用于概念验证和人工复核建议，不构成真实金融决策。"
logger = logging.getLogger("fraud_detection.service")


def map_risk_policy(score: int) -> tuple[RiskLevel, RecommendedAction]:
    if score < 30:
        return RiskLevel.LOW, RecommendedAction.ALLOW
    if score < 70:
        return RiskLevel.MEDIUM, RecommendedAction.REVIEW
    return RiskLevel.HIGH, RecommendedAction.BLOCK


class InvestigationService:
    def __init__(
        self,
        settings: Settings,
        repository: FraudRepository,
        audit_writer: JsonlAuditWriter | None = None,
        runner: AssessmentRunner | None = None,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._audit = audit_writer or JsonlAuditWriter(settings.audit_file)
        self._runner = runner

    def investigate(self, transaction: Transaction) -> InvestigationResult:
        investigation_id = str(uuid4())
        started_at = datetime.now(UTC)
        timer = perf_counter()
        context = {
            "investigation_id": investigation_id,
            "transaction_id": transaction.transaction_id,
        }
        logger.info("investigation_started mode=%s", self._settings.agent_mode, extra=context)

        runner = self._runner or build_investigator(self._settings, self._repository)
        assessment, tools_used = runner.assess(transaction)
        risk_level, recommended_action = map_risk_policy(assessment.risk_score)
        completed_at = datetime.now(UTC)
        result = InvestigationResult(
            investigation_id=investigation_id,
            transaction_id=transaction.transaction_id,
            risk_score=assessment.risk_score,
            risk_level=risk_level,
            recommended_action=recommended_action,
            summary=assessment.summary,
            evidence=assessment.evidence,
            tools_used=tools_used,
            mode=self._settings.agent_mode,
            model=runner.model_name,
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=max(0, round((perf_counter() - timer) * 1000)),
            disclaimer=DISCLAIMER,
        )
        self._audit.append(result)
        logger.info(
            "investigation_completed risk_score=%d risk_level=%s action=%s",
            result.risk_score,
            result.risk_level,
            result.recommended_action,
            extra=context,
        )
        return result
