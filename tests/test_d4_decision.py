import asyncio
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fraud_detection.api import create_app
from fraud_detection.config import Settings
from fraud_detection.critic import (
    CriticVerdict,
    LlmCriticOutput,
    LlmIssue,
    assess_materiality,
    review,
    rule_check,
)
from fraud_detection.decision import (
    DecisionConflictError,
    DecisionService,
    DecisionSource,
    DecisionStatus,
    OtpInput,
    Outcome,
    ReviewInput,
)
from fraud_detection.features import SqliteFeatureStore
from fraud_detection.feedback import backfill_labels, feedback_stats
from fraud_detection.fusion import Tier, fuse, recommend
from fraud_detection.investigation import (
    EvidenceRecord,
    ExpertDomain,
    ExpertReport,
    Finding,
    InvestigationPlan,
    InvestigationReport,
)
from fraud_detection.models import RiskDirection, Severity, Transaction
from fraud_detection.repositories import SqliteFraudRepository
from fraud_detection.router import RouteDecision, RouteLane, Router
from fraud_detection.scorecard import load_calibration

RISK, MITIGATING = RiskDirection.RISK, RiskDirection.MITIGATING


def make_route(score: int, lane: RouteLane = RouteLane.INVESTIGATE) -> RouteDecision:
    return RouteDecision(
        transaction_id="tx",
        lane=lane,
        score=score,
        reason="test",
        hard_rules=[],
        factors=[],
        calibration_version="test",
        latency_ms=1.0,
    )


def make_report(
    route: RouteDecision,
    findings: dict[ExpertDomain, list[Finding]],
    evidence: dict[ExpertDomain, dict[str, Any]] | None = None,
    degraded: bool = False,
) -> InvestigationReport:
    evidence = evidence or {}
    reports = [
        ExpertReport(
            domain=domain,
            round=1,
            status="OK",
            findings=items,
            evidence=[
                EvidenceRecord(ref=ref, tool="t", output=output)
                for ref, output in evidence.get(domain, {}).items()
            ],
        )
        for domain, items in findings.items()
    ]
    domains = list(findings)
    return InvestigationReport(
        transaction_id=route.transaction_id,
        route=route,
        plan=InvestigationPlan(domains=domains or [ExpertDomain.DEVICE], rationale="test"),
        rounds=1,
        reports=reports,
        required_domains=domains,
        covered_domains=domains,
        coverage=1.0,
        converged_reason="coverage_met",
        degraded=degraded,
        degraded_reasons=["device_r1:FAILED"] if degraded else [],
        valid_findings=sum(len(items) for items in findings.values()),
        rejected_findings=0,
        llm_calls=0,
        tool_calls=0,
        token_usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        mode="mock",
        model="test",
        started_at=datetime.now(UTC),
        duration_ms=1,
    )


def f(direction: RiskDirection, severity: Severity, *refs: str, claim: str = "结论") -> Finding:
    return Finding(claim=claim, direction=direction, severity=severity, evidence_refs=list(refs))


# --------------------------------------------------------------------------- fusion / tiers


def test_fusion_ignores_restated_router_factors_and_caps_domains() -> None:
    route = make_route(50)
    report = make_report(
        route,
        {
            ExpertDomain.DEVICE: [
                f(RISK, Severity.HIGH, "device#1"),
                f(RISK, Severity.HIGH, "device#2"),  # 30 points, capped at 25
                f(RISK, Severity.HIGH, "route:device_new_for_user", "device#1"),  # restated
            ],
            ExpertDomain.MERCHANT: [f(MITIGATING, Severity.MEDIUM, "merchant#1")],
        },
    )
    v1 = fuse(route, report, version="fusion-v1")
    by_domain = {item.domain: item for item in v1.contributions}
    assert by_domain[ExpertDomain.DEVICE].risk_points == 25
    assert by_domain[ExpertDomain.DEVICE].restated_findings == 1
    assert by_domain[ExpertDomain.MERCHANT].net == -8
    assert v1.final_score == 50 + 25 - 8
    # v2: the merchant domain has no risk to offset, so its mitigation counts for nothing.
    v2 = fuse(route, report, version="fusion-v2")
    assert v2.final_score == 50 + 25
    # v3 (default): one vote per domain, the strongest device finding (HIGH = 15) only.
    v3 = fuse(route, report)
    assert v3.version == "fusion-v3"
    assert v3.final_score == 50 + 15


def test_fusion_v2_mitigation_only_offsets_its_own_domain() -> None:
    """Stolen card: unusual amount, but own device and usual country."""
    from fraud_detection.phase2_models import RiskFactor

    def factor(factor_id: str, category: str, points: int) -> RiskFactor:
        return RiskFactor(
            factor_id=factor_id,
            category=category,
            direction=RISK,
            severity=Severity.MEDIUM,
            score_delta=points,
            description=factor_id,
            source_tools=["router"],
        )

    route = make_route(68).model_copy(
        update={
            "factors": [
                factor("amount_above_p95", "amount", 25),
                factor("device_new_for_user", "device", 10),
            ]
        }
    )
    report = make_report(
        route,
        {
            ExpertDomain.DEVICE: [f(MITIGATING, Severity.HIGH, "device#1")],  # 15 points
            ExpertDomain.GEO: [f(MITIGATING, Severity.HIGH, "geo#1")],
            ExpertDomain.MERCHANT: [f(MITIGATING, Severity.HIGH, "merchant#1")],
        },
    )
    assert fuse(route, report, version="fusion-v1").final_score == 68 - 30
    v2 = fuse(route, report, version="fusion-v2")
    by_domain = {item.domain: item for item in v2.contributions}
    # Device mitigation may cancel the device router points (10), geo/merchant have nothing.
    assert by_domain[ExpertDomain.DEVICE].mitigating_points == 10
    assert by_domain[ExpertDomain.GEO].mitigating_points == 0
    assert v2.final_score == 58


def test_degraded_investigation_keeps_router_score_and_goes_to_human() -> None:
    route = make_route(20)
    fusion = fuse(route, make_report(route, {}, degraded=True))
    assert (fusion.final_score, fusion.degraded) == (20, True)
    tier, _ = recommend(fusion, True, Settings())
    assert tier == Tier.HUMAN_REVIEW


@pytest.mark.parametrize(
    ("score", "critic_passed", "expected"),
    [
        (20, True, Tier.ALLOW),
        (55, True, Tier.STEP_UP_OTP),
        (75, True, Tier.HUMAN_REVIEW),
        (90, True, Tier.DECLINE),
        (20, False, Tier.HUMAN_REVIEW),  # the critic can only escalate
    ],
)
def test_tier_mapping(score: int, critic_passed: bool, expected: Tier) -> None:
    route = make_route(score)
    tier, reasons = recommend(fuse(route, make_report(route, {})), critic_passed, Settings())
    assert tier == expected
    assert reasons


# --------------------------------------------------------------------------- critic


def test_rule_check_classifies_numbers() -> None:
    route = make_route(50)
    evidence = {
        ExpertDomain.GEO: {
            "geo#1": {"usual_countries": ["US"]},
            "geo#2": {"implied_speed_kmh": 534, "previous": "2019-10-01T20:10:00+00:00"},
        }
    }
    report = make_report(
        route,
        {
            ExpertDomain.GEO: [
                f(RISK, Severity.MEDIUM, "geo#2", claim="推算时速534km/h，上一笔在20:10"),
                f(RISK, Severity.MEDIUM, "geo#1", claim="推算时速534km/h"),  # wrong ref
                f(RISK, Severity.LOW, "geo#1", claim="金额270.04约为均值的3.9倍，时速999"),
            ]
        },
        evidence,
    )
    issues, checked = rule_check(report, {"amount": "270.04"})
    assert checked == 3
    assert [(i.finding_index, i.kind) for i in issues] == [
        (1, "misattributed_number"),
        (2, "unsupported_number"),  # 999 appears nowhere; 3.9倍 is derived and skipped
    ]


class FakeLlmCritic:
    def __init__(self, output: LlmCriticOutput | Exception) -> None:
        self.output = output
        self.payload: dict[str, Any] = {}

    async def review(self, payload: dict[str, Any]) -> LlmCriticOutput:
        self.payload = payload
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


def test_llm_critic_cannot_invent_findings_and_failure_is_material() -> None:
    route = make_route(50)
    report = make_report(route, {ExpertDomain.DEVICE: [f(RISK, Severity.HIGH, "device#1")]})
    output = LlmCriticOutput(
        issues=[
            LlmIssue(
                domain=ExpertDomain.DEVICE, finding_index=0, problem_type="overstated", problem="x"
            ),
            LlmIssue(
                domain=ExpertDomain.GEO, finding_index=3, problem_type="unsupported", problem="y"
            ),
        ]
    )
    critic = FakeLlmCritic(output)
    verdict = asyncio.run(review(report, {"amount": "1.00"}, critic))
    assert [issue.domain for issue in verdict.issues] == [ExpertDomain.DEVICE]
    assert critic.payload["transaction"] == {"amount": "1.00"}

    failed = asyncio.run(review(report, {}, FakeLlmCritic(RuntimeError("down"))))
    fusion = fuse(route, report)
    assessed = assess_materiality(route, report, fusion, failed, Settings())
    assert (assessed.material, assessed.passed) == (True, False)


def test_issue_is_material_only_if_it_changes_the_tier() -> None:
    route = make_route(30)
    report = make_report(
        route,
        {
            ExpertDomain.DEVICE: [
                f(RISK, Severity.HIGH, "device#1"),
                f(RISK, Severity.LOW, "device#2"),
            ],
        },
    )
    fusion = fuse(route, report)  # 30 + 19 = 49 -> OTP
    clean = asyncio.run(review(report, {}, None))
    assert clean.issues == []
    assert assess_materiality(route, report, fusion, clean, Settings()).passed is True

    def contested(index: int) -> CriticVerdict:
        verdict = asyncio.run(
            review(
                report,
                {},
                FakeLlmCritic(
                    LlmCriticOutput(
                        issues=[
                            LlmIssue(
                                domain=ExpertDomain.DEVICE,
                                finding_index=index,
                                problem_type="unsupported",
                                problem="p",
                            )
                        ]
                    )
                ),
            )
        )
        return assess_materiality(route, report, fusion, verdict, Settings())

    minor = contested(1)  # 49 -> 45: still OTP
    assert (minor.material, minor.score_without_contested) == (False, 45)
    major = contested(0)  # 49 -> 34: would be ALLOW, so the issue matters
    assert (major.material, major.passed, major.score_without_contested) == (True, False, 34)


# --------------------------------------------------------------------------- workflow


class FakeInvestigator:
    def __init__(self, findings: dict[ExpertDomain, list[Finding]], fail_times: int = 0) -> None:
        self.findings = findings
        self.fail_times = fail_times
        self.calls = 0

    async def investigate(
        self, transaction: Transaction, route: RouteDecision | None = None
    ) -> InvestigationReport:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("investigation crashed")
        assert route is not None
        return make_report(route, self.findings)


@pytest.fixture
def decision_env(
    settings: Settings, calibrated_db: Path
) -> tuple[Settings, SqliteFraudRepository, SqliteFeatureStore, Router, Transaction]:
    sqlite_settings = Settings(
        **{**settings.model_dump(), "data_backend": "sqlite", "fraud_db_path": calibrated_db}
    )
    repository = SqliteFraudRepository(calibrated_db)
    store = SqliteFeatureStore(calibrated_db)
    router = Router(repository, store, load_calibration(calibrated_db))
    return sqlite_settings, repository, store, router, repository.list_scenarios()[0].transaction


def service_for(env: tuple[Any, ...], investigator: FakeInvestigator) -> DecisionService:
    settings, repository, store, router, _ = env
    return DecisionService(settings, repository, store, router, investigator=investigator)


def app_rows(settings: Settings, sql: str) -> list[tuple[Any, ...]]:
    connection = sqlite3.connect(settings.checkpoint_db_path)
    try:
        return connection.execute(sql).fetchall()
    finally:
        connection.close()


def test_auto_allow_writes_feedback_and_outbox_atomically(decision_env: tuple[Any, ...]) -> None:
    settings, *_, transaction = decision_env
    service = service_for(decision_env, FakeInvestigator({}))

    async def run() -> Any:
        try:
            return await service.decide(transaction, make_route(20))
        finally:
            await service.close()

    result = asyncio.run(run())
    assert (result.status, result.outcome, result.decision_source) == (
        DecisionStatus.COMPLETED,
        Outcome.APPROVED,
        DecisionSource.INVESTIGATION,
    )
    assert app_rows(
        settings, "SELECT transaction_id, review_decision, decision_source FROM feedback"
    ) == [(transaction.transaction_id, "APPROVED", "INVESTIGATION")]
    events = app_rows(settings, "SELECT event_type, aggregate_id FROM events")
    assert events == [("decision_completed", transaction.transaction_id)]


def test_otp_interrupt_survives_restart_and_rejects_double_submit(
    decision_env: tuple[Any, ...],
) -> None:
    settings, *_, transaction = decision_env
    route = make_route(55)

    async def start() -> Any:
        service = service_for(decision_env, FakeInvestigator({}))
        try:
            return await service.decide(transaction, route)
        finally:
            await service.close()

    pending = asyncio.run(start())
    assert (pending.status, pending.recommended_tier) == (
        DecisionStatus.PENDING_OTP,
        Tier.STEP_UP_OTP,
    )

    async def resume() -> tuple[Any, Exception | None]:
        # A brand-new service instance simulates a process restart.
        service = service_for(decision_env, FakeInvestigator({}))
        try:
            done = await service.submit_otp(transaction.transaction_id, OtpInput(passed=False))
            try:
                await service.submit_otp(transaction.transaction_id, OtpInput(passed=True))
            except DecisionConflictError as exc:
                return done, exc
            return done, None
        finally:
            await service.close()

    done, conflict = asyncio.run(resume())
    assert (done.status, done.outcome, done.decision_source, done.otp_passed) == (
        DecisionStatus.COMPLETED,
        Outcome.DECLINED,
        DecisionSource.OTP,
        False,
    )
    assert conflict is not None


def test_human_review_and_idempotent_decide(decision_env: tuple[Any, ...]) -> None:
    *_, transaction = decision_env
    investigator = FakeInvestigator({ExpertDomain.DEVICE: [f(RISK, Severity.HIGH, "device#1")]})
    service = service_for(decision_env, investigator)

    async def run() -> tuple[Any, Any, Any]:
        try:
            pending = await service.decide(transaction, make_route(65))  # 65 + 15 = 80
            again = await service.decide(transaction, make_route(65))
            answer = ReviewInput(action="REJECT", reviewer_id="analyst-1", reason="核实为盗刷")
            done = await service.submit_review(transaction.transaction_id, answer)
            return pending, again, done
        finally:
            await service.close()

    pending, again, done = asyncio.run(run())
    assert pending.status == DecisionStatus.PENDING_REVIEW
    assert pending.fusion is not None and pending.fusion.final_score == 80
    assert again.status == DecisionStatus.PENDING_REVIEW
    assert investigator.calls == 1  # decide() is idempotent per transaction
    assert (done.outcome, done.decision_source) == (Outcome.DECLINED, DecisionSource.HUMAN)
    assert done.review is not None and done.review.reviewer_id == "analyst-1"


def test_failed_run_resumes_from_checkpoint(decision_env: tuple[Any, ...]) -> None:
    *_, transaction = decision_env
    investigator = FakeInvestigator({}, fail_times=1)
    service = service_for(decision_env, investigator)

    async def run() -> tuple[Any, Any]:
        try:
            first = await service.decide(transaction, make_route(20))
            second = await service.decide(transaction, make_route(20))
            return first, second
        finally:
            await service.close()

    first, second = asyncio.run(run())
    assert first.status == DecisionStatus.FAILED and "crashed" in (first.error or "")
    assert second.status == DecisionStatus.COMPLETED
    assert investigator.calls == 2


def test_fast_lane_is_recorded_and_feedback_loop_closes(decision_env: tuple[Any, ...]) -> None:
    settings, repository, *_ = decision_env
    service = service_for(decision_env, FakeInvestigator({}))
    transactions = [scenario.transaction for scenario in repository.list_scenarios()]

    async def run() -> list[Any]:
        try:
            return [
                await service.decide(
                    txn,
                    make_route(5, RouteLane.FAST_ALLOW).model_copy(
                        update={"transaction_id": txn.transaction_id}
                    ),
                )
                for txn in transactions
            ]
        finally:
            await service.close()

    results = asyncio.run(run())
    assert all(r.decision_source == DecisionSource.ROUTER for r in results)
    assert backfill_labels(settings.checkpoint_db_path, settings.fraud_db_path) == len(transactions)
    stats = feedback_stats(settings.checkpoint_db_path)["ROUTER"]
    assert stats["decisions"] == len(transactions)
    assert stats["unlabelled"] == 0
    assert stats["approved_fraud"] + stats["approved_legit"] == len(transactions)


def test_api_runs_investigation_in_background(
    decision_env: tuple[Any, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, repository, *_ = decision_env
    scenarios = repository.list_scenarios()
    target, fast = scenarios[0].transaction, scenarios[1].transaction
    original = Router.route

    def gray_zone(self: Router, transaction: Transaction) -> RouteDecision:
        decision = original(self, transaction)
        if transaction.transaction_id == target.transaction_id:
            return decision.model_copy(update={"lane": RouteLane.INVESTIGATE})
        return decision

    monkeypatch.setattr(Router, "route", gray_zone)
    with TestClient(create_app(settings)) as client:
        response = client.post("/v3/transactions", json=target.model_dump(mode="json"))
        assert response.json()["decision"] == "PENDING_INVESTIGATION"
        status = ""
        for _ in range(100):
            status = client.get(f"/v3/investigations/{target.transaction_id}").json()["status"]
            if status not in {"INVESTIGATING", "RESUMING"}:
                break
            time.sleep(0.05)
        result = client.get(f"/v3/investigations/{target.transaction_id}").json()
        assert result["investigation"]["mode"] == "mock"
        assert result["fusion"] is not None and result["critic"] is not None
        assert status in {"COMPLETED", "PENDING_OTP", "PENDING_REVIEW"}
        if status == "PENDING_OTP":
            done = client.post(
                f"/v3/investigations/{target.transaction_id}/otp", json={"passed": True}
            )
            assert done.json()["outcome"] == "APPROVED"
        elif status == "PENDING_REVIEW":
            body = {"action": "APPROVE", "reviewer_id": "r1", "reason": "ok"}
            done = client.post(f"/v3/investigations/{target.transaction_id}/review", json=body)
            assert done.json()["decision_source"] == "HUMAN"

        client.post("/v3/transactions", json=fast.model_dump(mode="json"))
        fast_result = client.get(f"/v3/investigations/{fast.transaction_id}").json()
        assert fast_result["decision_source"] == "ROUTER"
        conflict = client.post(
            f"/v3/investigations/{fast.transaction_id}/otp", json={"passed": True}
        )
        assert conflict.status_code == 409
        assert client.get("/v3/investigations/unknown").status_code == 404
        assert client.get("/v3/reviews").status_code == 200


def test_decisive_findings_and_scoped_review() -> None:
    from fraud_detection.critic import decisive_findings

    route = make_route(50)
    report = make_report(
        route,
        {
            ExpertDomain.DEVICE: [
                f(RISK, Severity.HIGH, "device#1"),  # strongest: the only one that counts (v3)
                f(RISK, Severity.LOW, "device#2"),
                f(RISK, Severity.HIGH, "route:device_new_for_user"),  # restatement
            ],
            ExpertDomain.GEO: [f(MITIGATING, Severity.HIGH, "geo#1")],  # nothing to offset
        },
    )
    assert decisive_findings(route, report) == {(ExpertDomain.DEVICE, 0)}

    critic = FakeLlmCritic(
        LlmCriticOutput(
            issues=[
                LlmIssue(
                    domain=ExpertDomain.DEVICE,
                    finding_index=1,
                    problem_type="overstated",
                    problem="x",
                )
            ]
        )
    )
    verdict = asyncio.run(review(report, {}, critic, focus={(ExpertDomain.DEVICE, 0)}))
    assert verdict.checked_findings == 1
    assert [item["finding_index"] for item in critic.payload["findings"]] == [0]
    assert verdict.issues == []  # an issue outside the focus is ignored

    skipped = FakeLlmCritic(RuntimeError("must not be called"))
    assert asyncio.run(review(report, {}, skipped, focus=set())).llm_reviewed is False


def test_rule_check_tolerates_approximations_and_escalation_policy() -> None:
    from fraud_detection.critic import CriticIssue, issue_escalates

    route = make_route(50)
    evidence = {ExpertDomain.BEHAVIOR: {"behavior#1": {"amounts": [281.25, 324.1, 1000.5]}}}
    report = make_report(
        route,
        {
            ExpertDomain.BEHAVIOR: [
                f(RISK, Severity.MEDIUM, "behavior#1", claim="连续出现280–325美元消费，累计约1606"),
                f(RISK, Severity.MEDIUM, "behavior#1", claim="单笔金额达到5000"),
            ]
        },
        evidence,
    )
    issues, _ = rule_check(report, {})
    assert [(i.finding_index, i.kind) for i in issues] == [(1, "unsupported_number")]

    def issue(kind: str, detail: str) -> CriticIssue:
        return CriticIssue(
            domain=ExpertDomain.DEVICE,
            finding_index=0,
            claim="c",
            kind=kind,  # type: ignore[arg-type]
            detail=detail,
            severity=Severity.HIGH,
        )

    assert issue_escalates(issue("unsupported_number", "x"))
    assert not issue_escalates(issue("misattributed_number", "x"))
    assert not issue_escalates(issue("llm_unsupported", "overstated: wording"))
    assert issue_escalates(issue("llm_unsupported", "contradicted: wrong count"))
