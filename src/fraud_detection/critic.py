"""Independent critic: checks that each finding is actually supported by the evidence it cites.

The D3 citation check only guarantees that cited refs *exist*. The critic goes further:

1. Rule check (always on, deterministic): every concrete number in a claim must appear in the
   cited evidence or the transaction. A number found only in *other* evidence of the same
   expert is a misattributed citation; a number found nowhere is unsupported.
2. LLM check (live mode): an adversarial reviewer reads each claim next to its cited evidence
   and lists claims that are unsupported or overstated.

The critic never scores and never relaxes a decision (one-way ratchet). An issue only matters
if it is *material*: the fused score is recomputed without the contested findings, and the
decision escalates to human review only when that changes the tier. A critic failure is
always material (fail safe).
"""

import json
import re
from typing import Any, Literal, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.agent import ConfigurationError
from fraud_detection.config import Settings
from fraud_detection.fusion import FusionResult, fuse, recommend
from fraud_detection.investigation import ExpertDomain, InvestigationReport, latest_reports
from fraud_detection.llm import LlmConfigurationError, build_chat_model
from fraud_detection.models import RiskDirection, Severity
from fraud_detection.router import RouteDecision

# ASCII-only lookbehind: Python's \w also matches CJK, which would hide "金额270.04".
NUMBER = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)(?![\d])")
# Evidence side is matched loosely ("T20:10" must still yield 20) to avoid false alarms.
LOOSE_NUMBER = re.compile(r"\d+(?:\.\d+)?")
# Window sizes, percentile and label delay used by the tools themselves.
SYSTEM_CONSTANTS = [1.0, 7.0, 24.0, 30.0, 60.0, 95.0]
# Derived quantities (ratios, percentages), approximations and small counts are not checked
# literally: "约 3043" (a sum) or "280–325" (rounded amounts) are not fabrications.
DERIVED_SUFFIX = re.compile(r"^\s*(倍|%|％|x\b)")
APPROXIMATE_PREFIX = re.compile(r"(约|大约|近|超过|逾|~|≈|～)\s*$")
ROUNDING_TOLERANCE = 0.02


class CriticIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: ExpertDomain
    finding_index: int
    claim: str
    kind: Literal["unsupported_number", "misattributed_number", "llm_unsupported"]
    detail: str
    severity: Severity


class CriticVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool = True
    issues: list[CriticIssue] = Field(default_factory=list)
    checked_findings: int = 0
    llm_reviewed: bool = False
    error: str | None = None
    material: bool = False
    score_without_contested: int | None = None


def _numbers_in(value: Any) -> list[float]:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return [float(match) for match in LOOSE_NUMBER.findall(text)]


def _claimed_numbers(claim: str) -> list[tuple[str, float]]:
    claimed: list[tuple[str, float]] = []
    for match in NUMBER.finditer(claim):
        literal = match.group(1)
        if DERIVED_SUFFIX.match(claim[match.end() :]):
            continue
        if APPROXIMATE_PREFIX.search(claim[max(0, match.start() - 3) : match.start()]):
            continue
        value = float(literal)
        if value.is_integer() and value <= 10:
            continue
        claimed.append((literal, value))
    return claimed


def _supported(literal: str, value: float, pool: list[float]) -> bool:
    decimals = len(literal.split(".")[1]) if "." in literal else 0
    tolerance = 0.5 * 10**-decimals + 1e-9
    if value >= 20:
        tolerance = max(tolerance, value * ROUNDING_TOLERANCE)
    return any(abs(candidate - value) <= tolerance for candidate in pool)


FindingKey = tuple[ExpertDomain, int]


def rule_check(
    report: InvestigationReport,
    transaction: dict[str, Any],
    focus: set[FindingKey] | None = None,
) -> tuple[list[CriticIssue], int]:
    issues: list[CriticIssue] = []
    checked = 0
    base_pool = _numbers_in(transaction) + SYSTEM_CONSTANTS
    for domain, expert in latest_reports([r.model_dump() for r in report.reports]).items():
        evidence = {record.ref: record.output for record in expert.evidence}
        all_pool = base_pool + _numbers_in(list(evidence.values()))
        for index, finding in enumerate(expert.findings):
            if focus is not None and (domain, index) not in focus:
                continue
            checked += 1
            cited_pool = base_pool + _numbers_in(
                [evidence.get(ref) for ref in finding.evidence_refs]
            )
            for literal, value in _claimed_numbers(finding.claim):
                if _supported(literal, value, cited_pool):
                    continue
                kind: Literal["unsupported_number", "misattributed_number"] = (
                    "misattributed_number"
                    if _supported(literal, value, all_pool)
                    else "unsupported_number"
                )
                detail = f"数字 {literal} 不在所引用的证据 {finding.evidence_refs} 中，" + (
                    "但出现在该专家的其他证据里（引用错位）"
                    if kind == "misattributed_number"
                    else "且在所有证据中都找不到"
                )
                issues.append(
                    CriticIssue(
                        domain=domain,
                        finding_index=index,
                        claim=finding.claim,
                        kind=kind,
                        detail=detail,
                        severity=finding.severity,
                    )
                )
    return issues, checked


class LlmIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: ExpertDomain
    finding_index: int = Field(ge=0)
    problem_type: Literal["unsupported", "contradicted", "overstated"] = Field(
        description="unsupported 证据中没有 / contradicted 与证据矛盾 / overstated 夸大了证据"
    )
    problem: str = Field(min_length=1, description="一句中文说明问题所在")


class LlmCriticOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    issues: list[LlmIssue] = Field(default_factory=list, description="没有问题时返回空列表")


CRITIC_PROMPT = """你是独立的风控复核员，与调查专家不是同一个人。你的唯一任务是核对证据链：
逐条检查每个发现（claim）是否被它引用的证据（cited_evidence）支持。
只报告会影响这条发现能否成立的事实错误；措辞、口径、精度上的小问题不要报告。
- transaction 中的交易字段（金额、时间、国家、设备、商户类别）是已知事实，结论可以直接使用。
- 根据证据做的简单换算（如分钟换算成小时、倍数、百分比）视为成立。
- 只列出你确定存在问题的发现，并归类为 unsupported / contradicted / overstated。
  你认为成立的发现绝对不要出现在列表里，也不要写"此条不构成问题"之类的说明。
不要评价风险高低，不要打分，不要提出新的调查方向。全部成立时返回空列表。"""


class LlmCritic(Protocol):
    async def review(self, payload: dict[str, Any]) -> LlmCriticOutput: ...


class LiveLlmCritic:
    def __init__(self, model: Any, method: Literal["json_schema", "function_calling"]) -> None:
        self._model = model.with_structured_output(LlmCriticOutput, method=method)

    async def review(self, payload: dict[str, Any]) -> LlmCriticOutput:
        response = await self._model.ainvoke(
            [
                SystemMessage(CRITIC_PROMPT),
                HumanMessage(json.dumps(payload, ensure_ascii=False, default=str)),
            ]
        )
        return LlmCriticOutput.model_validate(response)


def build_llm_critic(settings: Settings) -> LlmCritic | None:
    """LLM critic for live mode (unless disabled); configuration errors fail loudly."""
    if settings.agent_mode != "live" or not settings.critic_llm_enabled:
        return None
    try:
        model = build_chat_model(settings)
    except LlmConfigurationError as exc:
        raise ConfigurationError(str(exc)) from exc
    method: Literal["json_schema", "function_calling"] = (
        "json_schema" if settings.llm_provider == "openai" else "function_calling"
    )
    return LiveLlmCritic(model, method)


def critic_payload(
    report: InvestigationReport,
    transaction: dict[str, Any],
    focus: set[FindingKey] | None = None,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    for domain, expert in latest_reports([r.model_dump() for r in report.reports]).items():
        evidence = {record.ref: record.output for record in expert.evidence}
        for index, finding in enumerate(expert.findings):
            if finding.direction == RiskDirection.MISSING:
                continue  # "data is missing" statements do not support any decision
            if focus is not None and (domain, index) not in focus:
                continue
            findings.append(
                {
                    "domain": domain.value,
                    "finding_index": index,
                    "claim": finding.claim,
                    "direction": finding.direction.value,
                    "cited_evidence": {ref: evidence.get(ref) for ref in finding.evidence_refs},
                }
            )
    return {"transaction": transaction, "findings": findings}


def decisive_findings(route: RouteDecision, report: InvestigationReport) -> set[FindingKey]:
    """Findings whose removal changes the fused score; only these can change a decision.

    Under fusion-v3 only the strongest finding per domain and direction counts, so most
    findings are irrelevant to the outcome. Reviewing them produced most critic noise in D5
    (issues raised on 98.5% of transactions).
    """
    if report.degraded:
        return set()
    base = fuse(route, report).final_score
    decisive: set[FindingKey] = set()
    for domain, expert in latest_reports([r.model_dump() for r in report.reports]).items():
        for index, finding in enumerate(expert.findings):
            if finding.direction == RiskDirection.MISSING:
                continue
            reduced = fuse(route, without_findings(report, {(domain, index)}))
            if reduced.final_score != base:
                decisive.add((domain, index))
    return decisive


async def review(
    report: InvestigationReport,
    transaction: dict[str, Any],
    llm: LlmCritic | None = None,
    focus: set[FindingKey] | None = None,
) -> CriticVerdict:
    """Check findings (all of them, or only ``focus``); skips the LLM when nothing is in scope."""
    issues, checked = rule_check(report, transaction, focus)
    llm_reviewed = False
    error: str | None = None
    if llm is not None and checked:
        findings = {
            (domain, index): finding
            for domain, expert in latest_reports([r.model_dump() for r in report.reports]).items()
            for index, finding in enumerate(expert.findings)
        }
        try:
            output = await llm.review(critic_payload(report, transaction, focus))
            llm_reviewed = True
        except Exception as exc:  # noqa: BLE001 - critic failure is treated as a challenge
            error = f"{type(exc).__name__}: {exc}"[:300]
        else:
            for item in output.issues:
                finding = findings.get((item.domain, item.finding_index))
                if finding is None or (
                    focus is not None and (item.domain, item.finding_index) not in focus
                ):
                    continue  # the critic may not invent findings either
                issues.append(
                    CriticIssue(
                        domain=item.domain,
                        finding_index=item.finding_index,
                        claim=finding.claim,
                        kind="llm_unsupported",
                        detail=f"{item.problem_type}: {item.problem}",
                        severity=finding.severity,
                    )
                )
    return CriticVerdict(
        issues=issues,
        checked_findings=checked,
        llm_reviewed=llm_reviewed,
        error=error,
    )


def without_findings(
    report: InvestigationReport, contested: set[tuple[ExpertDomain, int]]
) -> InvestigationReport:
    """Copy of the report where the contested findings of each domain's latest run are removed."""
    latest = latest_reports([r.model_dump() for r in report.reports])
    reports = []
    for expert in report.reports:
        if expert.round == latest[expert.domain].round:
            kept = [
                finding
                for index, finding in enumerate(expert.findings)
                if (expert.domain, index) not in contested
            ]
            expert = expert.model_copy(update={"findings": kept})
        reports.append(expert)
    return report.model_copy(update={"reports": reports})


def issue_escalates(issue: CriticIssue) -> bool:
    """Only factual problems can escalate a decision.

    Recorded but never escalating: misattributed numbers (the fact exists, the citation points
    at the wrong tool result) and LLM "overstated" remarks, which in D5 were mostly wording
    nitpicks.
    """
    if issue.kind == "misattributed_number":
        return False
    if issue.kind == "llm_unsupported":
        return not issue.detail.startswith("overstated")
    return True


def assess_materiality(
    route: RouteDecision,
    report: InvestigationReport,
    fusion: FusionResult,
    verdict: CriticVerdict,
    settings: Settings,
) -> CriticVerdict:
    """An issue is material only if dropping the contested findings would change the tier."""
    if verdict.error is not None:
        return verdict.model_copy(update={"material": True, "passed": False})
    if not verdict.issues or fusion.degraded:
        return verdict.model_copy(update={"material": False, "passed": True})
    contested = {
        (issue.domain, issue.finding_index) for issue in verdict.issues if issue_escalates(issue)
    }
    if not contested:
        return verdict.model_copy(update={"material": False, "passed": True})
    reduced = fuse(route, without_findings(report, contested))
    tier_full, _ = recommend(fusion, True, settings)
    tier_reduced, _ = recommend(reduced, True, settings)
    material = tier_full != tier_reduced
    return verdict.model_copy(
        update={
            "material": material,
            "passed": not material,
            "score_without_contested": reduced.final_score,
        }
    )
