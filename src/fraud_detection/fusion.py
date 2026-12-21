"""Deterministic score fusion and four-tier decision mapping.

Experts only report facts; this module turns them into a score with a fixed, explainable
formula. Only findings backed by *new* tool evidence count: a finding that cites a router
factor (``route:*``) restates it, and the router score already includes that factor.

    points(finding) = SEVERITY_POINTS[severity]           (MISSING findings add nothing)
    domain net      = min(risk, 25) - min(mitigating, 15) (one verbose expert cannot dominate)
    adjustment      = clip(sum of domain nets, -30, +30)
    final score     = clip(router score + adjustment, 0, 100)

Risk evidence is capped higher than mitigating evidence on purpose: wrongly approving fraud
costs more than an extra verification step.
"""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from fraud_detection.config import Settings
from fraud_detection.investigation import ExpertDomain, Finding, InvestigationReport, latest_reports
from fraud_detection.models import RiskDirection, Severity
from fraud_detection.router import RouteDecision

FUSION_VERSION = "fusion-v1"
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


def fuse(route: RouteDecision, report: InvestigationReport) -> FusionResult:
    if report.degraded:
        # Incomplete investigation: keep the router score and let a human decide.
        return FusionResult(
            route_score=route.score,
            evidence_adjustment=0,
            final_score=route.score,
            confidence=0.0,
            degraded=True,
            contributions=[],
        )
    contributions: list[DomainContribution] = []
    for domain, expert in sorted(latest_reports([r.model_dump() for r in report.reports]).items()):
        counted = [f for f in expert.findings if has_new_evidence(f)]
        risk = sum(
            SEVERITY_POINTS[f.severity] for f in counted if f.direction == RiskDirection.RISK
        )
        mitigating = sum(
            SEVERITY_POINTS[f.severity] for f in counted if f.direction == RiskDirection.MITIGATING
        )
        risk, mitigating = min(risk, DOMAIN_RISK_CAP), min(mitigating, DOMAIN_MITIGATING_CAP)
        contributions.append(
            DomainContribution(
                domain=domain,
                risk_points=risk,
                mitigating_points=mitigating,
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
