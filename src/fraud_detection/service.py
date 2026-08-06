"""Application service coordinating assessment, policy, logging, audit and streaming."""

import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from enum import Enum
from time import perf_counter
from typing import Any
from uuid import uuid4

from pydantic import BaseModel

from fraud_detection.agent import AssessmentRunner, UpstreamAgentError, build_investigator
from fraud_detection.audit import JsonlAuditWriter
from fraud_detection.config import Settings
from fraud_detection.logging_config import redact
from fraud_detection.models import (
    AgentAssessment,
    InvestigationResult,
    InvestigationStreamEvent,
    RecommendedAction,
    RiskLevel,
    StreamEventName,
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


def _safe_json_value(value: Any) -> Any:
    """Convert tool payloads to JSON-compatible, recursively redacted values."""
    if isinstance(value, BaseModel):
        return _safe_json_value(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(key): _safe_json_value(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_safe_json_value(item) for item in value]
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, (datetime, Decimal, Enum)):
        return str(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if hasattr(value, "model_dump"):
        return _safe_json_value(value.model_dump(mode="json"))
    return redact(str(value))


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

    def get_runner(self) -> AssessmentRunner:
        """Build and validate the runner before an HTTP stream starts."""
        if self._runner is None:
            self._runner = build_investigator(self._settings, self._repository)
        return self._runner

    def _build_result(
        self,
        transaction: Transaction,
        investigation_id: str,
        started_at: datetime,
        timer: float,
        runner: AssessmentRunner,
        assessment: AgentAssessment,
        tools_used: list[str],
    ) -> InvestigationResult:
        risk_level, recommended_action = map_risk_policy(assessment.risk_score)
        return InvestigationResult(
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
            completed_at=datetime.now(UTC),
            duration_ms=max(0, round((perf_counter() - timer) * 1000)),
            disclaimer=DISCLAIMER,
        )

    def investigate(self, transaction: Transaction) -> InvestigationResult:
        investigation_id = str(uuid4())
        started_at = datetime.now(UTC)
        timer = perf_counter()
        context = {
            "investigation_id": investigation_id,
            "transaction_id": transaction.transaction_id,
        }
        logger.info("investigation_started mode=%s", self._settings.agent_mode, extra=context)

        runner = self.get_runner()
        assessment, tools_used = runner.assess(transaction)
        result = self._build_result(
            transaction,
            investigation_id,
            started_at,
            timer,
            runner,
            assessment,
            tools_used,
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

    async def stream_investigation(
        self,
        transaction: Transaction,
        runner: AssessmentRunner | None = None,
    ) -> AsyncIterator[InvestigationStreamEvent]:
        """Stream normalized progress and persist only the final successful result."""
        active_runner = runner or self.get_runner()
        investigation_id = str(uuid4())
        started_at = datetime.now(UTC)
        timer = perf_counter()
        sequence = 0
        context = {
            "investigation_id": investigation_id,
            "transaction_id": transaction.transaction_id,
        }

        def make_event(name: StreamEventName, data: dict[str, Any]) -> InvestigationStreamEvent:
            nonlocal sequence
            sequence += 1
            return InvestigationStreamEvent(
                event=name,
                sequence=sequence,
                timestamp=datetime.now(UTC),
                investigation_id=investigation_id,
                transaction_id=transaction.transaction_id,
                data=data,
            )

        logger.info(
            "investigation_stream_started mode=%s", self._settings.agent_mode, extra=context
        )
        yield make_event(
            "investigation_start",
            {"mode": self._settings.agent_mode, "model": active_runner.model_name},
        )

        try:
            async for item in active_runner.astream_assess(transaction):
                item_type = item["type"]
                if item_type == "tool_start":
                    yield make_event(
                        "tool_start",
                        {
                            "tool": item.get("tool", ""),
                            "run_id": item.get("run_id", ""),
                            "input": _safe_json_value(item.get("input")),
                        },
                    )
                elif item_type == "tool_end":
                    yield make_event(
                        "tool_end",
                        {
                            "tool": item.get("tool", ""),
                            "run_id": item.get("run_id", ""),
                            "status": "success",
                            "duration_ms": item.get("duration_ms", 0),
                            "output": _safe_json_value(item.get("output")),
                        },
                    )
                elif item_type == "assessment":
                    assessment = item.get("assessment")
                    if not isinstance(assessment, AgentAssessment):
                        raise UpstreamAgentError("Agent 流返回了无效的结构化响应")
                    result = self._build_result(
                        transaction,
                        investigation_id,
                        started_at,
                        timer,
                        active_runner,
                        assessment,
                        item.get("tools_used", []),
                    )
                    self._audit.append(result)
                    logger.info(
                        "investigation_stream_completed risk_score=%d risk_level=%s action=%s",
                        result.risk_score,
                        result.risk_level,
                        result.recommended_action,
                        extra=context,
                    )
                    yield make_event("response", result.model_dump(mode="json"))
                    yield make_event("done", {"status": "completed"})
                    return
            raise UpstreamAgentError("Agent 流结束但没有最终响应")
        except Exception:
            logger.exception("investigation_stream_failed", extra=context)
            raise
