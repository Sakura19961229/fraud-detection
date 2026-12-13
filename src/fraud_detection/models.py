"""Typed domain and API models."""

from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Money = Annotated[Decimal, Field(gt=0, max_digits=18, decimal_places=2)]
StreamEventName = Literal[
    "investigation_start",
    "tool_start",
    "tool_end",
    "response",
    "error",
    "done",
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Transaction(StrictModel):
    transaction_id: str = Field(min_length=1, max_length=128)
    user_id: str = Field(min_length=1, max_length=128)
    amount: Money
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    merchant_id: str = Field(min_length=1, max_length=128)
    device_id: str = Field(min_length=1, max_length=128)
    country: str = Field(pattern=r"^[A-Z]{2}$")
    occurred_at: datetime
    merchant_category: str | None = Field(default=None, max_length=128)

    @field_validator("occurred_at")
    @classmethod
    def require_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("occurred_at must include a timezone")
        return value


class UserProfile(StrictModel):
    user_id: str
    average_amount: Money
    base_currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    usual_countries: list[str]
    usual_device_ids: list[str]
    account_age_days: int = Field(ge=0)
    amount_p95: Money | None = None
    usual_categories: list[str] = Field(default_factory=list)
    txn_count: int = Field(default=0, ge=0)
    profile_version: int = Field(default=1, ge=1)
    as_of: datetime | None = None


class HistoricalTransaction(StrictModel):
    transaction_id: str
    user_id: str
    amount: Money
    currency: str
    merchant_id: str
    country: str
    device_id: str
    occurred_at: datetime
    merchant_category: str | None = None


class DeviceRecord(StrictModel):
    device_id: str
    known_user_ids: list[str]
    risk_score: float = Field(ge=0, le=1)
    compromised: bool = False
    description: str


class MerchantRecord(StrictModel):
    merchant_id: str
    name: str
    category: str
    fraud_rate: float = Field(ge=0, le=1)
    chargeback_count_30d: int = Field(ge=0)
    risk_note: str


class RiskDirection(StrEnum):
    RISK = "RISK"
    MITIGATING = "MITIGATING"
    MISSING = "MISSING"


class Severity(StrEnum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class Evidence(StrictModel):
    category: str = Field(min_length=1, max_length=64)
    direction: RiskDirection
    severity: Severity
    description: str = Field(min_length=1)
    source_tool: str = Field(min_length=1, max_length=128)


class AgentAssessment(StrictModel):
    """The only fields the LLM or deterministic mock is allowed to decide."""

    risk_score: int = Field(ge=0, le=100)
    summary: str = Field(min_length=1)
    evidence: list[Evidence] = Field(min_length=1)


class RiskLevel(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class RecommendedAction(StrEnum):
    ALLOW = "ALLOW"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class InvestigationResult(StrictModel):
    investigation_id: str
    transaction_id: str
    risk_score: int = Field(ge=0, le=100)
    risk_level: RiskLevel
    recommended_action: RecommendedAction
    summary: str
    evidence: list[Evidence]
    tools_used: list[str]
    mode: Literal["mock", "live"]
    model: str
    started_at: datetime
    completed_at: datetime
    duration_ms: int = Field(ge=0)
    disclaimer: str


class InvestigationStreamEvent(StrictModel):
    """Stable public event envelope used by the SSE endpoint."""

    event: StreamEventName
    sequence: int = Field(ge=1)
    timestamp: datetime
    investigation_id: str
    transaction_id: str
    data: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(StrictModel):
    status: Literal["ok"] = "ok"
    mode: Literal["mock", "live"]
    model: str


class Scenario(StrictModel):
    name: str
    description: str
    transaction: Transaction
