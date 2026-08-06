"""Phase 2 workflow, scoring, review, and API models."""

from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fraud_detection.models import RecommendedAction, RiskDirection, RiskLevel, Severity

RULESET_VERSION = "phase2-v1"
WorkflowEventName = Literal[
    "workflow_start",
    "node_start",
    "node_end",
    "tool_start",
    "tool_end",
    "score_completed",
    "review_required",
    "review_resumed",
    "response",
    "error",
    "done",
]


class Phase2StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RiskFactor(Phase2StrictModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    factor_id: str = Field(min_length=1, max_length=128)
    category: str = Field(min_length=1, max_length=64)
    direction: RiskDirection
    severity: Severity
    score_delta: int = Field(ge=0, le=100)
    observed_value: Any = None
    description: str = Field(min_length=1)
    source_tools: list[str] = Field(min_length=1)


class NarrativeEvidence(Phase2StrictModel):
    factor_ids: list[str] = Field(min_length=1)
    description: str = Field(min_length=1)


class InvestigationNarrative(Phase2StrictModel):
    summary: str = Field(min_length=1)
    evidence: list[NarrativeEvidence] = Field(min_length=1)


class WorkflowStatus(StrEnum):
    STARTED = "STARTED"
    CONTEXT_COLLECTED = "CONTEXT_COLLECTED"
    SCORED = "SCORED"
    EXPLAINED = "EXPLAINED"
    PENDING_REVIEW = "PENDING_REVIEW"
    REVIEWING = "REVIEWING"
    REVIEWED = "REVIEWED"
    RETRYING = "RETRYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class DecisionSource(StrEnum):
    AUTO = "AUTO"
    HUMAN = "HUMAN"


class ReviewAction(StrEnum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"
    OVERRIDE_SCORE = "OVERRIDE_SCORE"


class ReviewRequest(Phase2StrictModel):
    action: ReviewAction
    reviewer_id: str = Field(min_length=1, max_length=128)
    reason: str = Field(min_length=1, max_length=2000)
    adjusted_score: int | None = Field(default=None, ge=0, le=100)
    final_action: Literal[RecommendedAction.ALLOW, RecommendedAction.BLOCK] | None = None

    @model_validator(mode="after")
    def validate_action_fields(self) -> "ReviewRequest":
        if self.action == ReviewAction.OVERRIDE_SCORE:
            if self.adjusted_score is None or self.final_action is None:
                raise ValueError("OVERRIDE_SCORE requires adjusted_score and final_action")
        elif self.adjusted_score is not None or self.final_action is not None:
            raise ValueError("adjusted_score and final_action are only valid for OVERRIDE_SCORE")
        return self


class ReviewDecision(Phase2StrictModel):
    action: ReviewAction
    reviewer_id: str
    reason: str
    original_score: int = Field(ge=0, le=100)
    adjusted_score: int | None = Field(default=None, ge=0, le=100)
    final_action: RecommendedAction
    reviewed_at: datetime


class WorkflowResult(Phase2StrictModel):
    thread_id: str
    investigation_id: str
    transaction_id: str
    status: WorkflowStatus
    ruleset_version: str = RULESET_VERSION
    mode: Literal["mock", "live"]
    model: str
    original_risk_score: int | None = Field(default=None, ge=0, le=100)
    original_risk_level: RiskLevel | None = None
    preliminary_action: RecommendedAction | None = None
    final_risk_score: int | None = Field(default=None, ge=0, le=100)
    final_risk_level: RiskLevel | None = None
    final_action: RecommendedAction | None = None
    decision_source: DecisionSource | None = None
    narrative: InvestigationNarrative | None = None
    risk_factors: list[RiskFactor] = Field(default_factory=list)
    review: ReviewDecision | None = None
    retry_count: int = Field(default=0, ge=0)
    started_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None
    error: str | None = None
    disclaimer: str


class PendingReviewPage(Phase2StrictModel):
    items: list[WorkflowResult]
    next_cursor: str | None = None


class WorkflowStreamEvent(Phase2StrictModel):
    event: WorkflowEventName
    sequence: int = Field(ge=1)
    timestamp: datetime
    thread_id: str
    transaction_id: str
    data: dict[str, Any] = Field(default_factory=dict)
