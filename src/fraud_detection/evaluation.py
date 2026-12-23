"""D5: offline evaluation of the gray-zone decision variants on replay data.

Four variants decide the *same* stratified sample of gray-zone transactions (router lane
INVESTIGATE), sharing the router score, the fusion formula and the tier thresholds:

    rules_only          router score → tiers, no LLM
    single_agent        one generalist agent with every tool (same total tool budget)
    multi_agent         planner + 4 parallel domain experts (D3), no critic
    multi_agent_critic  the multi-agent report plus the D4 critic (paired with multi_agent)

What happens after a tier is simulated with common random numbers per transaction, so all
variants face the same "customer" and "reviewer": OTP is passed by most genuine customers and
few fraudsters; human reviewers are right most of the time. Expected cost per gray-zone
transaction combines fraud losses (the real transaction amount), false declines, OTP friction,
review effort and LLM tokens, re-weighted from the 50/50 sample to the real gray-zone fraud
prevalence.
"""

import asyncio
import hashlib
import json
import math
import random
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from statistics import quantiles
from time import perf_counter
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback
from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.config import Settings
from fraud_detection.critic import (
    CriticVerdict,
    LlmCritic,
    assess_materiality,
    decisive_findings,
    review,
)
from fraud_detection.features import SqliteFeatureStore
from fraud_detection.fusion import FusionResult, FusionVersion, Tier, fuse, recommend
from fraud_detection.investigation import (
    ExpertDomain,
    InvestigationPlan,
    InvestigationReport,
    MultiAgentInvestigator,
    SingleAgentInvestigator,
)
from fraud_detection.models import Transaction
from fraud_detection.repositories import FraudRepository
from fraud_detection.router import RouteDecision, RouteLane, Router
from fraud_detection.scorecard import sample_split
from fraud_detection.tracing import Tracing

VARIANTS = (
    "rules_only",
    "single_agent",
    "single_agent_critic",
    "multi_agent",
    "multi_agent_critic",
)
CRITIC_PAIRS = (("single_agent_critic", "single_agent"), ("multi_agent_critic", "multi_agent"))
TRAP_PATTERNS = ("legit_new_device", "legit_shared_device", "legit_travel")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CostModel(StrictModel):
    false_decline: float = Field(default=25.0, description="误拒一笔正常交易的成本（客户流失等）")
    otp: float = Field(default=0.30, description="一次 OTP 的成本（短信 + 摩擦）")
    review: float = Field(default=4.0, description="一次人工复核的成本")
    input_token_per_million: float = 0.30
    output_token_per_million: float = 1.20
    otp_legit_pass: float = Field(default=0.95, ge=0, le=1)
    otp_fraud_pass: float = Field(default=0.05, ge=0, le=1)
    human_accuracy: float = Field(default=0.95, ge=0, le=1)


class VariantRecord(StrictModel):
    tier: Tier
    final_score: int
    confidence: float
    degraded: bool
    critic_passed: bool = True
    critic_issues: int = 0
    critic_material: bool = False
    valid_findings: int = 0
    rejected_findings: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    # Stored so that fusion / thresholds can be re-evaluated offline without new LLM calls.
    report: dict[str, Any] | None = None
    critic_raw: dict[str, Any] | None = None


class EvalRecord(StrictModel):
    transaction_id: str
    is_fraud: bool
    pattern: str | None
    amount: float
    route_score: int
    variants: dict[str, VariantRecord] = Field(default_factory=dict)
    error: str | None = None


class EvalSample(StrictModel):
    created_at: datetime
    seed: int
    per_class: int
    gray_prevalence: float = Field(description="灰区真实欺诈率（按抽样权重还原）")
    gray_traffic_share: float = Field(description="灰区占全部 replay 流量的比例")
    items: list[dict[str, Any]]


# ---------------------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------------------


def draw_sample(
    db_path: Path, router: Router, *, per_class: int, seed: int, legit_scan: int = 20000
) -> EvalSample:
    """Stratified gray-zone sample, plus the weighted gray-zone prevalence it stands for."""
    rows = sample_split(db_path, "replay", legit_scan, seed)
    gray: list[tuple[Transaction, RouteDecision, bool, float, str | None]] = []
    total_weight = 0.0
    for transaction, is_fraud, weight, pattern in rows:
        total_weight += weight
        decision = router.route(transaction)
        if decision.lane == RouteLane.INVESTIGATE:
            gray.append((transaction, decision, is_fraud, weight, pattern))
    gray_weight = sum(item[3] for item in gray)
    fraud_weight = sum(item[3] for item in gray if item[2])
    rng = random.Random(f"{seed}:eval")
    frauds = [item for item in gray if item[2]]
    traps = [item for item in gray if not item[2] and item[4] in TRAP_PATTERNS]
    ordinary = [item for item in gray if not item[2] and item[4] not in TRAP_PATTERNS]
    for pool in (frauds, traps, ordinary):
        rng.shuffle(pool)
    chosen_traps = traps[: per_class // 3]
    chosen = frauds[:per_class] + chosen_traps + ordinary[: per_class - len(chosen_traps)]
    items = [
        {
            "transaction": transaction.model_dump(mode="json"),
            "route": decision.model_dump(mode="json"),
            "is_fraud": is_fraud,
            "pattern": pattern,
        }
        for transaction, decision, is_fraud, _, pattern in chosen
    ]
    return EvalSample(
        created_at=datetime.now(UTC),
        seed=seed,
        per_class=per_class,
        gray_prevalence=round(fraud_weight / gray_weight, 6) if gray_weight else 0.0,
        gray_traffic_share=round(gray_weight / total_weight, 6) if total_weight else 0.0,
        items=items,
    )


# ---------------------------------------------------------------------------------------
# Running the variants
# ---------------------------------------------------------------------------------------


def empty_report(route: RouteDecision) -> InvestigationReport:
    """No investigation at all: fusion keeps the router score unchanged."""
    return InvestigationReport(
        transaction_id=route.transaction_id,
        route=route,
        plan=InvestigationPlan(domains=[ExpertDomain.BEHAVIOR], rationale="rules only"),
        rounds=0,
        reports=[],
        required_domains=[],
        covered_domains=[],
        coverage=1.0,
        converged_reason="coverage_met",
        degraded=False,
        degraded_reasons=[],
        valid_findings=0,
        rejected_findings=0,
        llm_calls=0,
        tool_calls=0,
        token_usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        mode="mock",
        model="none",
        started_at=datetime.now(UTC),
        duration_ms=0,
    )


def _variant(
    report: InvestigationReport, fusion: FusionResult, tier: Tier, latency_ms: int
) -> VariantRecord:
    return VariantRecord(
        tier=tier,
        final_score=fusion.final_score,
        confidence=fusion.confidence,
        degraded=fusion.degraded,
        valid_findings=report.valid_findings,
        rejected_findings=report.rejected_findings,
        llm_calls=report.llm_calls,
        input_tokens=report.token_usage["input_tokens"],
        output_tokens=report.token_usage["output_tokens"],
        latency_ms=latency_ms,
        report=report.model_dump(mode="json") if report.reports else None,
    )


def refuse(record: EvalRecord, version: FusionVersion, settings: Settings) -> EvalRecord:
    """Recompute fusion, critic materiality and tiers from the stored reports (no LLM calls)."""
    variants = dict(record.variants)
    for name in ("single_agent", "multi_agent"):
        variant = variants.get(name)
        if variant is None or variant.report is None:
            continue
        report = InvestigationReport.model_validate(variant.report)
        fusion = fuse(report.route, report, version)
        tier, _ = recommend(fusion, True, settings)
        variants[name] = variant.model_copy(
            update={
                "tier": tier,
                "final_score": fusion.final_score,
                "confidence": fusion.confidence,
            }
        )
    for critic_name, base_name in CRITIC_PAIRS:
        critic = variants.get(critic_name)
        base = record.variants.get(base_name)
        if critic is None or critic.critic_raw is None or base is None or base.report is None:
            continue
        report = InvestigationReport.model_validate(base.report)
        fusion = fuse(report.route, report, version)
        raw = CriticVerdict.model_validate(critic.critic_raw)
        if settings.critic_scope == "decisive":
            # Approximates a narrower review from stored issues (the LLM saw more findings).
            focus = decisive_findings(report.route, report)
            raw = raw.model_copy(
                update={"issues": [i for i in raw.issues if (i.domain, i.finding_index) in focus]}
            )
        verdict = assess_materiality(report.route, report, fusion, raw, settings)
        tier, _ = recommend(fusion, verdict.passed, settings)
        variants[critic_name] = critic.model_copy(
            update={
                "tier": tier,
                "final_score": fusion.final_score,
                "confidence": fusion.confidence,
                "critic_passed": verdict.passed,
                "critic_issues": len(raw.issues),
                "critic_material": verdict.material,
            }
        )
    return record.model_copy(update={"variants": variants})


class Evaluator:
    def __init__(
        self,
        settings: Settings,
        repository: FraudRepository,
        store: SqliteFeatureStore,
        router: Router,
        *,
        llm_critic: LlmCritic | None = None,
        tracing: Tracing | None = None,
    ) -> None:
        self._settings = settings
        self._multi = MultiAgentInvestigator(settings, repository, store, router)
        self._single = SingleAgentInvestigator(settings, repository, store, router)
        self._llm_critic = llm_critic
        self._tracing = tracing or Tracing(settings)

    async def evaluate_one(self, item: dict[str, Any]) -> EvalRecord:
        transaction = Transaction.model_validate(item["transaction"])
        route = RouteDecision.model_validate(item["route"])
        record = EvalRecord(
            transaction_id=transaction.transaction_id,
            is_fraud=item["is_fraud"],
            pattern=item["pattern"],
            amount=float(transaction.amount),
            route_score=route.score,
        )
        settings = self._settings
        rules_fusion = fuse(route, empty_report(route))
        rules_tier, _ = recommend(rules_fusion, True, settings)
        record.variants["rules_only"] = _variant(empty_report(route), rules_fusion, rules_tier, 0)

        def trace(variant: str) -> dict[str, Any]:
            return self._tracing.config(
                session_id=transaction.transaction_id, tags=["eval", variant]
            )

        try:
            single, multi = await asyncio.gather(
                self._single.investigate(transaction, route),
                self._multi.investigate(transaction, route, run_config=trace("multi_agent")),
            )
            for name, report in (("single_agent", single), ("multi_agent", multi)):
                fusion = fuse(route, report)
                tier, _ = recommend(fusion, True, settings)
                record.variants[name] = _variant(report, fusion, tier, report.duration_ms)

            single_critic, multi_critic = await asyncio.gather(
                self._with_critic(single, route, item["transaction"]),
                self._with_critic(multi, route, item["transaction"]),
            )
            record.variants["single_agent_critic"] = single_critic
            record.variants["multi_agent_critic"] = multi_critic
        except Exception as exc:  # noqa: BLE001 - one bad transaction must not stop the run
            record.error = f"{type(exc).__name__}: {exc}"[:300]
        return record

    async def _with_critic(
        self, report: InvestigationReport, route: RouteDecision, transaction: dict[str, Any]
    ) -> VariantRecord:
        """Critic on top of an existing report; tokens and latency are added to the report's."""
        settings = self._settings
        focus = decisive_findings(route, report) if settings.critic_scope == "decisive" else None
        started = perf_counter()
        with get_usage_metadata_callback() as usage:
            verdict = await review(report, transaction, self._llm_critic, focus)
        critic_ms = round((perf_counter() - started) * 1000)
        raw_verdict = verdict.model_dump(mode="json")
        fusion = fuse(route, report)
        verdict = assess_materiality(route, report, fusion, verdict, settings)
        tier, _ = recommend(fusion, verdict.passed, settings)
        critic = _variant(report, fusion, tier, report.duration_ms + critic_ms)
        critic.report = None  # identical to the base variant's report
        critic.critic_raw = raw_verdict
        for metadata in usage.usage_metadata.values():
            critic.input_tokens += metadata["input_tokens"]
            critic.output_tokens += metadata["output_tokens"]
        critic.llm_calls += 1 if verdict.llm_reviewed else 0
        critic.critic_passed = verdict.passed
        critic.critic_issues = len(verdict.issues)
        critic.critic_material = verdict.material
        return critic

    async def run(
        self,
        sample: EvalSample,
        records_path: Path,
        *,
        concurrency: int,
        on_record: Callable[[EvalRecord, int, int], None] | None = None,
    ) -> list[EvalRecord]:
        """Evaluate every sample item not yet in ``records_path`` (resumable)."""
        existing = load_records(records_path)
        done = {record.transaction_id for record in existing if record.error is None}
        todo = [i for i in sample.items if i["transaction"]["transaction_id"] not in done]
        semaphore = asyncio.Semaphore(concurrency)
        lock = asyncio.Lock()
        finished = 0
        results: list[EvalRecord] = []

        async def worker(item: dict[str, Any]) -> None:
            nonlocal finished
            async with semaphore:
                record = await self.evaluate_one(item)
            async with lock:
                with records_path.open("a", encoding="utf-8") as handle:
                    handle.write(record.model_dump_json() + "\n")
                finished += 1
                results.append(record)
                if on_record is not None:
                    on_record(record, finished, len(todo))

        await asyncio.gather(*(worker(item) for item in todo))
        self._tracing.flush()
        return results


def load_records(path: Path) -> list[EvalRecord]:
    """Latest record per transaction (a retried transaction overrides its failed attempt)."""
    if not path.is_file():
        return []
    latest: dict[str, EvalRecord] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = EvalRecord.model_validate_json(line)
            latest[record.transaction_id] = record
    return list(latest.values())


# ---------------------------------------------------------------------------------------
# Outcome simulation and metrics
# ---------------------------------------------------------------------------------------


def _uniform(transaction_id: str, purpose: str) -> float:
    digest = hashlib.sha256(f"{transaction_id}:{purpose}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def simulate(record: EvalRecord, tier: Tier, cost: CostModel) -> tuple[bool, float]:
    """(approved?, operational cost excluding tokens) under common random numbers."""
    fraud = record.is_fraud
    extra = 0.0
    if tier == Tier.ALLOW:
        approved = True
    elif tier == Tier.DECLINE:
        approved = False
    elif tier == Tier.STEP_UP_OTP:
        extra += cost.otp
        pass_rate = cost.otp_fraud_pass if fraud else cost.otp_legit_pass
        approved = _uniform(record.transaction_id, "otp") < pass_rate
    else:
        extra += cost.review
        correct = _uniform(record.transaction_id, "human") < cost.human_accuracy
        approved = (not fraud) == correct
    if approved and fraud:
        extra += record.amount
    if not approved and not fraud:
        extra += cost.false_decline
    return approved, extra


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)


def tier_with(variant: VariantRecord, tuned: Settings) -> Tier:
    """Recompute the tier for alternative thresholds from the stored fusion outcome."""
    fusion = FusionResult(
        route_score=variant.final_score,
        evidence_adjustment=0,
        final_score=variant.final_score,
        confidence=variant.confidence,
        degraded=variant.degraded,
        contributions=[],
    )
    tier, _ = recommend(fusion, variant.critic_passed, tuned)
    return tier


def summarize_variant(
    records: list[EvalRecord],
    name: str,
    prevalence: float,
    cost: CostModel,
    settings: Settings,
    thresholds: dict[str, int] | None = None,
) -> dict[str, Any]:
    usable = [r for r in records if r.error is None and name in r.variants]
    frauds = [r for r in usable if r.is_fraud]
    legits = [r for r in usable if not r.is_fraud]
    w_fraud = prevalence / len(frauds) if frauds else 0.0
    w_legit = (1 - prevalence) / len(legits) if legits else 0.0
    tuned = settings.model_copy(update=thresholds) if thresholds else None
    counts = {f"{label}_{tier.value}": 0 for label in ("fraud", "legit") for tier in Tier}
    blocked = false_declines = 0
    expected_cost = review_rate = otp_rate = token_cost = 0.0
    for record in usable:
        variant = record.variants[name]
        tier = tier_with(variant, tuned) if tuned else variant.tier
        approved, operational = simulate(record, tier, cost)
        tokens = (
            variant.input_tokens * cost.input_token_per_million
            + variant.output_tokens * cost.output_token_per_million
        ) / 1e6
        weight = w_fraud if record.is_fraud else w_legit
        expected_cost += weight * (operational + tokens)
        token_cost += weight * tokens
        review_rate += weight * (tier == Tier.HUMAN_REVIEW)
        otp_rate += weight * (tier == Tier.STEP_UP_OTP)
        counts[f"{'fraud' if record.is_fraud else 'legit'}_{tier.value}"] += 1
        if record.is_fraud and not approved:
            blocked += 1
        if not record.is_fraud and not approved:
            false_declines += 1
    variants = [r.variants[name] for r in usable]
    latencies = [v.latency_ms for v in variants]
    cuts = quantiles(latencies, n=100) if len(latencies) > 1 else [0.0] * 99
    findings = sum(v.valid_findings + v.rejected_findings for v in variants)
    return {
        "variant": name,
        "n_fraud": len(frauds),
        "n_legit": len(legits),
        "fraud_blocked_rate": round(blocked / len(frauds), 4) if frauds else 0.0,
        "fraud_blocked_ci95": wilson(blocked, len(frauds)),
        "false_decline_rate": round(false_declines / len(legits), 4) if legits else 0.0,
        "false_decline_ci95": wilson(false_declines, len(legits)),
        "review_rate": round(review_rate, 4),
        "otp_rate": round(otp_rate, 4),
        "expected_cost_per_txn": round(expected_cost, 4),
        "token_cost_per_txn": round(token_cost, 6),
        "tier_counts": counts,
        "avg_tokens": round(sum(v.input_tokens + v.output_tokens for v in variants) / len(variants))
        if variants
        else 0,
        "avg_llm_calls": round(sum(v.llm_calls for v in variants) / len(variants), 2)
        if variants
        else 0.0,
        "latency_p50_ms": round(cuts[49]),
        "latency_p95_ms": round(cuts[94]),
        "rejected_finding_rate": round(sum(v.rejected_findings for v in variants) / findings, 4)
        if findings
        else 0.0,
        "critic_issue_txn_rate": round(
            sum(v.critic_issues > 0 for v in variants) / len(variants), 4
        )
        if variants and name.endswith("_critic")
        else None,
        "critic_material_rate": round(sum(v.critic_material for v in variants) / len(variants), 4)
        if variants and name.endswith("_critic")
        else None,
        "degraded_rate": round(sum(v.degraded for v in variants) / len(variants), 4)
        if variants
        else 0.0,
    }


def sweep_thresholds(
    records: list[EvalRecord],
    name: str,
    prevalence: float,
    cost: CostModel,
    settings: Settings,
) -> dict[str, Any]:
    """In-sample grid search of the tier thresholds that minimise expected cost."""
    best: tuple[float, dict[str, int]] | None = None
    for allow in range(20, 65, 5):
        for otp in range(allow + 5, 95, 5):
            for decline in range(otp, 101, 5):
                thresholds = {
                    "decision_allow_below": allow,
                    "decision_otp_below": otp,
                    "decision_decline_at": decline,
                }
                summary = summarize_variant(records, name, prevalence, cost, settings, thresholds)
                if best is None or summary["expected_cost_per_txn"] < best[0]:
                    best = (summary["expected_cost_per_txn"], thresholds)
    assert best is not None
    current = summarize_variant(records, name, prevalence, cost, settings)
    tuned = summarize_variant(records, name, prevalence, cost, settings, best[1])
    return {"variant": name, "best_thresholds": best[1], "current": current, "tuned": tuned}


def summarize(
    records: list[EvalRecord], sample: EvalSample, cost: CostModel, settings: Settings
) -> dict[str, Any]:
    by_pattern: dict[str, dict[str, dict[str, int]]] = {}
    for record in records:
        if record.error is not None:
            continue
        key = record.pattern or ("fraud_other" if record.is_fraud else "legit_normal")
        bucket = by_pattern.setdefault(key, {})
        for name, variant in record.variants.items():
            tiers = bucket.setdefault(name, {})
            tiers[variant.tier.value] = tiers.get(variant.tier.value, 0) + 1
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "gray_prevalence": sample.gray_prevalence,
        "gray_traffic_share": sample.gray_traffic_share,
        "records": len(records),
        "errors": sum(r.error is not None for r in records),
        "cost_model": cost.model_dump(),
        "thresholds": {
            "decision_allow_below": settings.decision_allow_below,
            "decision_otp_below": settings.decision_otp_below,
            "decision_decline_at": settings.decision_decline_at,
        },
        "variants": [
            summarize_variant(records, name, sample.gray_prevalence, cost, settings)
            for name in VARIANTS
            if any(name in record.variants for record in records)
        ],
        "by_pattern": by_pattern,
        "threshold_sweep": [
            sweep_thresholds(records, name, sample.gray_prevalence, cost, settings)
            for name in ("rules_only", "single_agent_critic", "multi_agent_critic")
            if any(name in record.variants for record in records)
        ],
    }


def _ci(bounds: list[float] | tuple[float, float]) -> str:
    return f"[{bounds[0]:.0%}–{bounds[1]:.0%}]"


def render_markdown(summary: dict[str, Any]) -> str:
    header = (
        "| 方案 | 欺诈拦截率（95% CI） | 正常误拒率（95% CI） | 人工复核率 | OTP 率 "
        "| 期望成本/笔 | tokens/笔 | p50 / p95 延迟 |"
    )
    rows = [header, "|---|---|---|---|---|---|---|---|"]
    for v in summary["variants"]:
        p50, p95 = v["latency_p50_ms"] / 1000, v["latency_p95_ms"] / 1000
        rows.append(
            f"| {v['variant']} | {v['fraud_blocked_rate']:.1%} {_ci(v['fraud_blocked_ci95'])} "
            f"| {v['false_decline_rate']:.1%} {_ci(v['false_decline_ci95'])} "
            f"| {v['review_rate']:.1%} | {v['otp_rate']:.1%} | ${v['expected_cost_per_txn']:.2f} "
            f"| {v['avg_tokens']} | {p50:.1f}s / {p95:.1f}s |"
        )
    lines = [
        "# 灰区决策评估",
        "",
        f"- 样本：{summary['records']} 笔灰区交易（欺诈与正常各半），失败 {summary['errors']} 笔",
        f"- 灰区真实欺诈率 {summary['gray_prevalence']:.2%}，灰区占 replay 流量 "
        f"{summary['gray_traffic_share']:.2%}；比率类指标按类别计算，成本与复核率按真实欺诈率加权",
        f"- 当前阈值：{summary['thresholds']}",
        "",
        *rows,
        "",
        "## 阈值扫描（样本内，最小化期望成本）",
        "",
    ]
    for sweep in summary["threshold_sweep"]:
        current, tuned = sweep["current"], sweep["tuned"]
        lines.append(
            f"- {sweep['variant']}：{sweep['best_thresholds']}，期望成本 "
            f"${current['expected_cost_per_txn']:.2f} → ${tuned['expected_cost_per_txn']:.2f}，"
            f"拦截率 {tuned['fraud_blocked_rate']:.1%}，误拒率 {tuned['false_decline_rate']:.1%}，"
            f"复核率 {tuned['review_rate']:.1%}"
        )
    lines += [
        "",
        "## 各模式去向",
        "",
        "```json",
        json.dumps(summary["by_pattern"], ensure_ascii=False, indent=1),
        "```",
    ]
    return "\n".join(lines) + "\n"
