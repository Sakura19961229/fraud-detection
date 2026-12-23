"""Deterministic score fusion and four-tier decision mapping.

Experts only report facts; this module turns them into a score with a fixed, explainable
formula. Only findings backed by *new* tool evidence count: a finding that cites a router
factor (``route:*``) restates it, and the router score already includes that factor.

    points(finding) = SEVERITY_POINTS[severity]            (MISSING findings add nothing)
    risk_d          = min(risk points in domain d, 25)      (one verbose expert cannot dominate)
    mitigating_d    = min(mitigating points in d, 15, risk_d + router points in d)   [v2]
    adjustment      = clip(sum of (risk_d - mitigating_d), -30, +30)
    final score     = clip(router score + adjustment, 0, 100)

fusion-v3 (default) additionally gives each domain one vote: risk_d and mitigating_d are the
points of the single strongest finding in that direction instead of the sum. The D5 evaluation
showed experts restating one fact several times (three merchant findings about the same 2%
fraud rate), which under v1/v2 hit the 25-point cap and pushed genuine customers to DECLINE.

fusion-v2 adds the bracketed rule: mitigating evidence may only offset risk *in its own
domain*. "The device is the usual one" is no evidence that an unusual amount is fine. The D5
evaluation showed why: under v1 the device, geo and merchant experts each reported "nothing
wrong here" on stolen-card fraud (own device, usual country), and those unrelated mitigations
pulled a $1,075 fraud from 68 to 38 points, i.e. ALLOW. More experts meant more such noise.

Risk evidence is capped higher than mitigating evidence on purpose: wrongly approving fraud
costs more than an extra verification step.
"""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict

from fraud_detection.config import Settings
from fraud_detection.investigation import (
    FACTOR_DOMAINS,
    ExpertDomain,
    Finding,
    InvestigationReport,
    latest_reports,
)
from fraud_detection.models import RiskDirection, Severity
from fraud_detection.router import RouteDecision

FusionVersion = Literal["fusion-v1", "fusion-v2", "fusion-v3"]
FUSION_VERSION: FusionVersion = "fusion-v3"
SEVERITY_POINTS = {Severity.HIGH: 15, Severity.MEDIUM: 8, Severity.LOW: 4, Severity.INFO: 2}
DOMAIN_RISK_CAP = 25
DOMAIN_MITIGATING_CAP = 15
TOTAL_ADJUSTMENT_CAP = 30


class Tier(StrEnum):
    ALLOW = "ALLOW"
    STEP_UP_OTP = "STEP_UP_OTP"
    DECLINE = "DECLINE"
    HUMAN_REVIEW = "HUMAN_REVIEW"


class DomainContribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: ExpertDomain
    risk_points: int
    mitigating_points: int
    route_points: int = 0
    net: int
    counted_findings: int
    restated_findings: int


class FusionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = FUSION_VERSION
    route_score: int
    evidence_adjustment: int
    final_score: int
    confidence: float
    degraded: bool
    contributions: list[DomainContribution]


def has_new_evidence(finding: Finding) -> bool:
    """Findings citing a router factor restate it, and the router score already counts it."""
    return bool(finding.evidence_refs) and not any(
        ref.startswith("route:") for ref in finding.evidence_refs
    )


def fuse(
    route: RouteDecision, report: InvestigationReport, version: FusionVersion = FUSION_VERSION
) -> FusionResult:
    if report.degraded:
        # Incomplete investigation: keep the router score and let a human decide.
        return FusionResult(
            route_score=route.score,
            evidence_adjustment=0,
            final_score=route.score,
            confidence=0.0,
            degraded=True,
            contributions=[],
            version=version,
        )
    route_points: dict[ExpertDomain, int] = {}
    for factor in route.factors:
        factor_domain = FACTOR_DOMAINS.get(factor.category)
        if factor_domain is not None:
            route_points[factor_domain] = route_points.get(factor_domain, 0) + factor.score_delta
    contributions: list[DomainContribution] = []
    for domain, expert in sorted(latest_reports([r.model_dump() for r in report.reports]).items()):
        counted = [f for f in expert.findings if has_new_evidence(f)]
        risk = sum(
            SEVERITY_POINTS[f.severity] for f in counted if f.direction == RiskDirection.RISK
        )
        mitigating = sum(
            SEVERITY_POINTS[f.severity] for f in counted if f.direction == RiskDirection.MITIGATING
        )
        if version == "fusion-v3":
            # One vote per domain: only the strongest finding in each direction counts, so the
            # same fact restated several times cannot pile up.
            risk = max(
                (SEVERITY_POINTS[f.severity] for f in counted if f.direction == RiskDirection.RISK),
                default=0,
            )
            mitigating = max(
                (
                    SEVERITY_POINTS[f.severity]
                    for f in counted
                    if f.direction == RiskDirection.MITIGATING
                ),
                default=0,
            )
        risk, mitigating = min(risk, DOMAIN_RISK_CAP), min(mitigating, DOMAIN_MITIGATING_CAP)
        if version in {"fusion-v2", "fusion-v3"}:
            mitigating = min(mitigating, risk + route_points.get(domain, 0))
        contributions.append(
            DomainContribution(
                domain=domain,
                risk_points=risk,
                mitigating_points=mitigating,
                route_points=route_points.get(domain, 0),
                net=risk - mitigating,
                counted_findings=len(counted),
                restated_findings=len(expert.findings) - len(counted),
            )
        )
    total = sum(item.net for item in contributions)
    adjustment = max(-TOTAL_ADJUSTMENT_CAP, min(TOTAL_ADJUSTMENT_CAP, total))
    return FusionResult(
        route_score=route.score,
        evidence_adjustment=adjustment,
        final_score=max(0, min(100, route.score + adjustment)),
        confidence=report.coverage,
        degraded=False,
        contributions=contributions,
        version=version,
    )


def recommend(
    fusion: FusionResult, critic_passed: bool, settings: Settings
) -> tuple[Tier, list[str]]:
    """Map the fused score to a tier; the critic can only escalate to human review."""
    score = fusion.final_score
    if fusion.degraded:
        return Tier.HUMAN_REVIEW, ["调查降级（部分专家失败或超时），按路由分转人工复核"]
    if score < settings.decision_allow_below:
        tier, reasons = Tier.ALLOW, [f"融合分 {score} < {settings.decision_allow_below}，放行"]
    elif score < settings.decision_otp_below:
        tier, reasons = Tier.STEP_UP_OTP, [f"融合分 {score} 处于中等风险，要求持卡人 OTP 验证"]
    elif (
        score >= settings.decision_decline_at
        and fusion.confidence >= settings.decision_min_confidence
    ):
        tier, reasons = (
            Tier.DECLINE,
            [
                f"融合分 {score} ≥ {settings.decision_decline_at} "
                f"且证据覆盖率 {fusion.confidence:.0%}，拒绝"
            ],
        )
    else:
        tier = Tier.HUMAN_REVIEW
        reasons = [f"融合分 {score} 为高风险，但未达到自动拒绝条件，转人工复核"]
    if not critic_passed and tier != Tier.HUMAN_REVIEW:
        reasons.append(f"复核员对证据链提出质疑，由 {tier} 升级为人工复核")
        tier = Tier.HUMAN_REVIEW
    return tier, reasons
