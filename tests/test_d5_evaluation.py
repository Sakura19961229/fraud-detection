import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

from fraud_detection.config import Settings
from fraud_detection.decision import DecisionService, DecisionStatus
from fraud_detection.evaluation import (
    CostModel,
    EvalRecord,
    Evaluator,
    VariantRecord,
    draw_sample,
    load_records,
    render_markdown,
    simulate,
    summarize,
    summarize_variant,
    sweep_thresholds,
    wilson,
)
from fraud_detection.features import SqliteFeatureStore
from fraud_detection.fusion import Tier
from fraud_detection.investigation import ExpertDomain, SingleAgentInvestigator
from fraud_detection.models import Transaction
from fraud_detection.repositories import SqliteFraudRepository
from fraud_detection.router import RouteDecision, RouteLane, Router
from fraud_detection.scorecard import load_calibration
from fraud_detection.tracing import Tracing


def record(tid: str, fraud: bool, tier: Tier, score: int = 50, amount: float = 100.0) -> EvalRecord:
    variant = VariantRecord(tier=tier, final_score=score, confidence=1.0, degraded=False)
    return EvalRecord(
        transaction_id=tid,
        is_fraud=fraud,
        pattern=None,
        amount=amount,
        route_score=score,
        variants={"multi_agent_critic": variant, "rules_only": variant},
    )


def test_simulation_costs_follow_the_tier() -> None:
    cost = CostModel()
    assert simulate(record("a", True, Tier.ALLOW, amount=300), Tier.ALLOW, cost) == (True, 300.0)
    assert simulate(record("b", False, Tier.DECLINE), Tier.DECLINE, cost) == (
        False,
        cost.false_decline,
    )
    # Common random numbers: the same transaction gets the same OTP draw in every variant.
    first = simulate(record("c", False, Tier.STEP_UP_OTP), Tier.STEP_UP_OTP, cost)
    again = simulate(record("c", False, Tier.STEP_UP_OTP), Tier.STEP_UP_OTP, cost)
    assert first == again
    perfect = cost.model_copy(update={"human_accuracy": 1.0})
    assert simulate(record("d", True, Tier.HUMAN_REVIEW), Tier.HUMAN_REVIEW, perfect) == (
        False,
        perfect.review,
    )


def test_wilson_interval() -> None:
    low, high = wilson(45, 50)
    assert low < 0.9 < high
    assert wilson(0, 0) == (0.0, 0.0)


def test_summary_reweights_to_real_prevalence() -> None:
    records = [
        record("f1", True, Tier.ALLOW, amount=1000),
        record("f2", True, Tier.DECLINE),
        record("l1", False, Tier.ALLOW),
        record("l2", False, Tier.HUMAN_REVIEW),
    ]
    perfect = CostModel(human_accuracy=1.0)
    summary = summarize_variant(records, "multi_agent_critic", 0.1, perfect, Settings())
    assert summary["fraud_blocked_rate"] == 0.5
    assert summary["false_decline_rate"] == 0.0
    # fraud weight 0.1/2, legit weight 0.9/2: 0.05*1000 + 0.45*review
    assert summary["expected_cost_per_txn"] == pytest.approx(0.05 * 1000 + 0.45 * perfect.review)
    assert summary["review_rate"] == pytest.approx(0.45)


def test_threshold_sweep_finds_cheaper_thresholds() -> None:
    # High-score frauds sit in HUMAN_REVIEW; declining them outright is cheaper.
    records = [record(f"f{i}", True, Tier.HUMAN_REVIEW, score=80) for i in range(5)] + [
        record(f"l{i}", False, Tier.ALLOW, score=20) for i in range(5)
    ]
    result = sweep_thresholds(records, "rules_only", 0.5, CostModel(), Settings())
    assert result["tuned"]["expected_cost_per_txn"] < result["current"]["expected_cost_per_txn"]
    assert result["best_thresholds"]["decision_decline_at"] <= 80


@pytest.fixture
def eval_env(
    settings: Settings, calibrated_db: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Settings, SqliteFraudRepository, SqliteFeatureStore, Router]:
    original = Router.route

    def everything_gray(self: Router, transaction: Transaction) -> RouteDecision:
        return original(self, transaction).model_copy(update={"lane": RouteLane.INVESTIGATE})

    monkeypatch.setattr(Router, "route", everything_gray)
    sqlite_settings = Settings(
        **{**settings.model_dump(), "data_backend": "sqlite", "fraud_db_path": calibrated_db}
    )
    repository = SqliteFraudRepository(calibrated_db)
    store = SqliteFeatureStore(calibrated_db)
    return (
        sqlite_settings,
        repository,
        store,
        Router(repository, store, load_calibration(calibrated_db)),
    )


def test_mock_evaluation_is_stratified_and_resumable(
    eval_env: tuple[Settings, SqliteFraudRepository, SqliteFeatureStore, Router], tmp_path: Path
) -> None:
    settings, repository, store, router = eval_env
    sample = draw_sample(settings.fraud_db_path, router, per_class=3, seed=1, legit_scan=200)
    labels = [item["is_fraud"] for item in sample.items]
    assert labels.count(True) == 3 and labels.count(False) == 3
    assert 0 < sample.gray_prevalence < 1

    evaluator = Evaluator(settings, repository, store, router)
    path = tmp_path / "records.jsonl"
    first = asyncio.run(evaluator.run(sample, path, concurrency=3))
    assert len(first) == 6
    assert all(r.error is None and len(r.variants) == 5 for r in first)
    assert asyncio.run(evaluator.run(sample, path, concurrency=3)) == []  # nothing left to do
    records = load_records(path)
    summary = summarize(records, sample, CostModel(), settings)
    assert [v["variant"] for v in summary["variants"]] == [
        "rules_only",
        "single_agent",
        "single_agent_critic",
        "multi_agent",
        "multi_agent_critic",
    ]
    assert "灰区决策评估" in render_markdown(summary)


def test_single_agent_attributes_findings_to_domains(
    eval_env: tuple[Settings, SqliteFraudRepository, SqliteFeatureStore, Router],
) -> None:
    settings, repository, store, router = eval_env
    transaction = repository.list_scenarios()[0].transaction
    report = asyncio.run(
        SingleAgentInvestigator(settings, repository, store, router).investigate(transaction)
    )
    assert {r.domain for r in report.reports} == set(ExpertDomain)
    for expert in report.reports:
        for finding in expert.findings:
            prefixes = {ref.split("#")[0] for ref in finding.evidence_refs}
            assert expert.domain.value in prefixes or any(
                r.startswith("route:") for r in finding.evidence_refs
            )
    assert report.tool_calls > 0 and report.valid_findings > 0


def test_tracing_is_off_without_keys_and_redacts_when_on(
    eval_env: tuple[Settings, SqliteFraudRepository, SqliteFeatureStore, Router],
) -> None:
    settings, repository, store, router = eval_env
    assert Tracing(settings).config(session_id="x", tags=[]) == {}

    exporter = InMemorySpanExporter()
    traced = Settings(
        **{
            **settings.model_dump(),
            "langfuse_public_key": "pk-test",
            "langfuse_secret_key": SecretStr("sk-test"),
            "langfuse_base_url": "http://127.0.0.1:9",
        }
    )
    tracing = Tracing(traced, span_exporter=exporter)
    service = DecisionService(traced, repository, store, router, tracing=tracing)
    transaction = repository.list_scenarios()[0].transaction.model_copy(
        update={"merchant_category": "card 4111111111111111"}
    )
    route = router.route(transaction)

    async def run() -> Any:
        try:
            return await service.decide(transaction, route)
        finally:
            await service.close()

    asyncio.run(run())
    spans = exporter.get_finished_spans()
    names = {span.name for span in spans}
    assert {"investigate", "fuse", "critique", "decide"} <= names
    sessions = {dict(span.attributes or {}).get("session.id") for span in spans}
    assert transaction.transaction_id in sessions
    dumped = " ".join(str(dict(span.attributes or {})) for span in spans)
    assert "4111111111111111" not in dumped


def test_recover_stuck_runs(
    eval_env: tuple[Settings, SqliteFraudRepository, SqliteFeatureStore, Router],
) -> None:
    settings, repository, store, router = eval_env
    scenarios = repository.list_scenarios()
    no_checkpoint, with_checkpoint = scenarios[0].transaction, scenarios[1].transaction

    async def run() -> list[Any]:
        service = DecisionService(settings, repository, store, router)
        try:
            await service.accept(no_checkpoint, router.route(no_checkpoint))
            # Simulate a crash after the graph ran but before the record was updated.
            accepted, _ = await service.accept(with_checkpoint, router.route(with_checkpoint))
            graph_input = {
                "transaction": with_checkpoint.model_dump(mode="json"),
                "route": accepted.route.model_dump(mode="json"),
            }
            await service._graph.ainvoke(graph_input, service._config(accepted.thread_id))
            recovered = await service.recover_stuck()
            return [recovered, await service.get(with_checkpoint.transaction_id)]
        finally:
            await service.close()

    recovered, resumed = asyncio.run(run())
    by_id = {item.transaction_id: item for item in recovered}
    assert by_id[no_checkpoint.transaction_id].status == DecisionStatus.FAILED
    assert resumed.status in {
        DecisionStatus.COMPLETED,
        DecisionStatus.PENDING_OTP,
        DecisionStatus.PENDING_REVIEW,
    }
    assert resumed.fusion is not None


def test_eval_record_roundtrip() -> None:
    item = record("z", True, Tier.DECLINE)
    assert EvalRecord.model_validate_json(item.model_dump_json()) == item
    assert datetime.now(UTC)


def test_refuse_recomputes_from_stored_reports(
    eval_env: tuple[Settings, SqliteFraudRepository, SqliteFeatureStore, Router], tmp_path: Path
) -> None:
    from fraud_detection.evaluation import refuse

    settings, repository, store, router = eval_env
    sample = draw_sample(settings.fraud_db_path, router, per_class=2, seed=2, legit_scan=100)
    evaluator = Evaluator(settings, repository, store, router)
    records = asyncio.run(evaluator.run(sample, tmp_path / "r.jsonl", concurrency=2))
    for item in records:
        assert item.variants["multi_agent"].report is not None
        assert item.variants["multi_agent_critic"].critic_raw is not None
        same = refuse(item, "fusion-v3", settings)
        assert same.variants["multi_agent"].final_score == item.variants["multi_agent"].final_score
        assert same.variants["multi_agent_critic"].tier == item.variants["multi_agent_critic"].tier


def test_decision_service_can_use_single_agent(
    eval_env: tuple[Settings, SqliteFraudRepository, SqliteFeatureStore, Router],
) -> None:
    settings, repository, store, router = eval_env
    single = Settings(**{**settings.model_dump(), "investigator": "single_agent"})
    service = DecisionService(single, repository, store, router)
    transaction = repository.list_scenarios()[0].transaction

    async def run() -> Any:
        try:
            return await service.decide(transaction, router.route(transaction))
        finally:
            await service.close()

    result = asyncio.run(run())
    assert result.investigation is not None
    assert "单 Agent" in result.investigation.plan.rationale
