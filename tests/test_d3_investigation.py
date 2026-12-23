import asyncio
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage

from fraud_detection.agent import ConfigurationError
from fraud_detection.config import Settings
from fraud_detection.features import SqliteFeatureStore
from fraud_detection.investigation import (
    EvidenceLedger,
    ExpertDomain,
    ExpertOutcome,
    ExpertTask,
    Finding,
    InvestigationPlan,
    LiveExpert,
    MockExpert,
    MockPlanner,
    MultiAgentInvestigator,
    SubmitFindings,
    build_expert_tools,
    validate_findings,
)
from fraud_detection.models import RiskDirection, Severity, Transaction
from fraud_detection.repositories import SqliteFraudRepository
from fraud_detection.router import RouteDecision, Router
from fraud_detection.scorecard import load_calibration


def finding(*refs: str) -> Finding:
    return Finding(
        claim="测试结论",
        direction=RiskDirection.RISK,
        severity=Severity.LOW,
        evidence_refs=list(refs),
    )


@pytest.fixture
def components(calibrated_db: Path) -> tuple[SqliteFraudRepository, SqliteFeatureStore, Router]:
    repository = SqliteFraudRepository(calibrated_db)
    store = SqliteFeatureStore(calibrated_db)
    return repository, store, Router(repository, store, load_calibration(calibrated_db))


@pytest.fixture
def sqlite_settings(settings: Settings, calibrated_db: Path) -> Settings:
    return Settings(
        **{
            **settings.model_dump(),
            "data_backend": "sqlite",
            "fraud_db_path": calibrated_db,
            "expert_timeout_seconds": 2.0,
            "investigation_timeout_seconds": 20.0,
        }
    )


def scenario_transaction(repository: SqliteFraudRepository) -> Transaction:
    return repository.list_scenarios()[0].transaction


def route_with_factors(route: RouteDecision, *categories: str) -> RouteDecision:
    """Router output with synthetic factors so the required domains are predictable."""
    from fraud_detection.phase2_models import RiskFactor

    factors = [
        RiskFactor(
            factor_id=f"f_{category}",
            category=category,
            direction=RiskDirection.RISK,
            severity=Severity.MEDIUM,
            score_delta=10,
            description=f"{category} 因子",
            source_tools=["router"],
        )
        for category in categories
    ]
    return route.model_copy(update={"factors": factors})


def test_validate_findings_rejects_unknown_and_missing_refs() -> None:
    ledger = EvidenceLedger(ExpertDomain.DEVICE, [])
    ref = ledger.record("check_device", {"x": 1})
    draft = SubmitFindings(
        summary="s", findings=[finding(ref), finding(ref, "device#99"), finding()]
    )
    valid, rejected = validate_findings(draft, ledger)
    assert len(valid) == 1
    assert len(rejected) == 2


def test_expert_tools_are_bound_to_transaction_time(
    components: tuple[SqliteFraudRepository, SqliteFeatureStore, Router],
) -> None:
    repository, store, _ = components
    transaction = scenario_transaction(repository)
    ledger = EvidenceLedger(ExpertDomain.BEHAVIOR, [])
    tools = {
        item.name: item
        for item in build_expert_tools(
            ExpertDomain.BEHAVIOR, transaction, repository, store, ledger
        )
    }
    assert set(tools) == {
        "get_user_profile",
        "get_recent_transactions",
        "check_velocity",
        "check_card_testing",
    }
    # No arguments: the model cannot choose another user or a future timestamp.
    assert all(not item.args for item in tools.values())
    result = tools["get_recent_transactions"].invoke({})
    assert result["evidence_ref"] == "behavior#1"
    assert all(item["occurred_at"] < transaction.occurred_at.isoformat() for item in result["data"])


class ScriptedModel:
    """Minimal stand-in for a chat model: returns scripted replies and records bindings."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self.replies = replies
        self.bindings: list[tuple[list[str], Any]] = []

    def bind_tools(self, tools: list[Any], tool_choice: Any = None) -> "ScriptedModel":
        names = [getattr(item, "name", getattr(item, "__name__", "")) for item in tools]
        self.bindings.append((names, tool_choice))
        return self

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        return self.replies.pop(0)


def call(name: str, call_id: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"name": name, "args": args or {}, "id": call_id, "type": "tool_call"}


def test_live_expert_enforces_tool_budget_then_forces_submission(
    components: tuple[SqliteFraudRepository, SqliteFeatureStore, Router],
) -> None:
    repository, store, _ = components
    transaction = scenario_transaction(repository)
    ledger = EvidenceLedger(ExpertDomain.DEVICE, [])
    task = ExpertTask(
        domain=ExpertDomain.DEVICE,
        transaction=transaction,
        seed_factors=[],
        feedback=None,
        tools=build_expert_tools(ExpertDomain.DEVICE, transaction, repository, store, ledger),
        max_tool_calls=1,
    )
    model = ScriptedModel(
        [
            # Asks for two tools although the budget is one: the second is refused.
            AIMessage("", tool_calls=[call("check_device", "a"), call("check_device_links", "b")]),
            AIMessage("我认为风险不高。"),  # no tool call -> forced to submit
            AIMessage(
                "",
                tool_calls=[
                    call(
                        "SubmitFindings",
                        "c",
                        SubmitFindings(
                            summary="设备小结", findings=[finding("device#1"), finding("device#2")]
                        ).model_dump(mode="json"),
                    )
                ],
            ),
        ]
    )
    outcome = asyncio.run(LiveExpert(model).run(task))
    assert (outcome.llm_calls, outcome.tool_calls) == (3, 1)
    assert [record.tool for record in ledger.records] == ["check_device"]
    assert model.bindings[0][1] is None
    assert model.bindings[1] == (["SubmitFindings"], "required")
    valid, rejected = validate_findings(outcome.draft, ledger)
    assert [item.evidence_refs for item in valid] == [["device#1"]]
    assert [item.evidence_refs for item in rejected] == [["device#2"]]


def test_mock_investigation_covers_required_domains(
    sqlite_settings: Settings,
    components: tuple[SqliteFraudRepository, SqliteFeatureStore, Router],
) -> None:
    repository, store, router = components
    transaction = scenario_transaction(repository)
    route = route_with_factors(router.route(transaction), "device", "geography")
    investigator = MultiAgentInvestigator(sqlite_settings, repository, store, router)
    events: list[str] = []
    report = asyncio.run(
        investigator.investigate(
            transaction, route, on_progress=lambda node, _: events.append(node)
        )
    )
    assert set(report.required_domains) >= {ExpertDomain.DEVICE, ExpertDomain.GEO}
    assert report.converged_reason == "coverage_met"
    assert report.coverage == 1.0
    assert report.degraded is False
    assert events[0] == "plan" and events[-1] == "assess_coverage"
    for expert_report in report.reports:
        refs = {record.ref for record in expert_report.evidence}
        assert all(set(item.evidence_refs) <= refs for item in expert_report.findings)


class FlakyExpert:
    """Fails (or hangs) in round 1 for one domain, then behaves like the mock expert."""

    def __init__(self, domain: ExpertDomain, failure: str) -> None:
        self.domain = domain
        self.failure = failure
        self.calls: list[tuple[ExpertDomain, str | None]] = []

    async def run(self, task: ExpertTask) -> ExpertOutcome:
        self.calls.append((task.domain, task.feedback))
        first_try = sum(1 for domain, _ in self.calls if domain == task.domain) == 1
        if task.domain == self.domain and first_try:
            if self.failure == "hang":
                await asyncio.sleep(10)
            raise RuntimeError("upstream 500")
        return await MockExpert().run(task)


@pytest.mark.parametrize(("failure", "status"), [("error", "FAILED"), ("hang", "TIMEOUT")])
def test_failed_expert_is_retried_once_and_report_is_degraded(
    failure: str,
    status: str,
    sqlite_settings: Settings,
    components: tuple[SqliteFraudRepository, SqliteFeatureStore, Router],
) -> None:
    repository, store, router = components
    transaction = scenario_transaction(repository)
    settings = Settings(**{**sqlite_settings.model_dump(), "expert_timeout_seconds": 0.3})
    expert = FlakyExpert(ExpertDomain.DEVICE, failure)
    investigator = MultiAgentInvestigator(
        settings, repository, store, router, planner=MockPlanner(), expert=expert
    )
    report = asyncio.run(investigator.investigate(transaction))
    assert report.rounds == 2
    assert report.converged_reason == "coverage_met"
    assert report.degraded is True
    assert report.degraded_reasons == [f"device_r1:{status}"]
    retried = [feedback for domain, feedback in expert.calls if domain == ExpertDomain.DEVICE]
    assert retried[0] is None and "失败" in (retried[1] or "")


class BrokenPlanner:
    async def plan(self, transaction: Transaction, route: RouteDecision) -> InvestigationPlan:
        raise RuntimeError("planner down")


class AlwaysFailingExpert:
    async def run(self, task: ExpertTask) -> ExpertOutcome:
        raise RuntimeError("down")


def test_planner_fallback_and_max_rounds(
    sqlite_settings: Settings,
    components: tuple[SqliteFraudRepository, SqliteFeatureStore, Router],
) -> None:
    repository, store, router = components
    investigator = MultiAgentInvestigator(
        sqlite_settings,
        repository,
        store,
        router,
        planner=BrokenPlanner(),
        expert=AlwaysFailingExpert(),
    )
    report = asyncio.run(investigator.investigate(scenario_transaction(repository)))
    assert report.converged_reason == "max_rounds"
    assert report.rounds == 2
    assert report.coverage == 0.0
    assert report.degraded_reasons[0] == "planner_fallback:RuntimeError"


def test_live_mode_without_key_fails_loudly(
    sqlite_settings: Settings,
    components: tuple[SqliteFraudRepository, SqliteFeatureStore, Router],
) -> None:
    repository, store, router = components
    live = Settings(
        **{
            **sqlite_settings.model_dump(),
            "agent_mode": "live",
            "llm_provider": "deepseek",
            "deepseek_api_key": None,
        }
    )
    with pytest.raises(ConfigurationError, match="deepseek_api_key"):
        MultiAgentInvestigator(live, repository, store, router)


def test_scoped_views_hide_other_domains(
    components: tuple[SqliteFraudRepository, SqliteFeatureStore, Router],
) -> None:
    from fraud_detection.investigation import transaction_view

    repository, store, _ = components
    transaction = scenario_transaction(repository)

    def run(domain: ExpertDomain, name: str, scoped: bool = True) -> Any:
        ledger = EvidenceLedger(domain, [])
        tools = build_expert_tools(domain, transaction, repository, store, ledger, scoped=scoped)
        return next(item for item in tools if item.name == name).invoke({})["data"]

    geo_profile = run(ExpertDomain.GEO, "get_user_profile")
    assert set(geo_profile) <= {"user_id", "usual_countries", "account_age_days", "as_of"}
    behavior_history = run(ExpertDomain.BEHAVIOR, "get_recent_transactions")
    assert behavior_history and all(
        "device_id" not in item and "country" not in item for item in behavior_history
    )
    assert "usual_device_ids" in run(ExpertDomain.GEO, "get_user_profile", scoped=False)
    assert set(transaction_view(ExpertDomain.DEVICE, transaction)) == {
        "transaction_id",
        "user_id",
        "device_id",
        "occurred_at",
    }
    assert transaction_view(None, transaction) == transaction.model_dump(mode="json")


def test_malformed_finding_does_not_void_the_submission() -> None:
    from fraud_detection.investigation import parse_submission

    args = {
        "summary": "小结",
        "findings": [
            {"claim": "ok", "direction": "RISK", "severity": "LOW", "evidence_refs": ["device#1"]},
            {"claim": "bad", "direction": "INFO", "severity": "INFO", "evidence_refs": []},
        ],
    }
    draft, malformed = parse_submission(args)
    assert [item.claim for item in draft.findings] == ["ok"]
    assert malformed == 1
    assert parse_submission({"findings": "nonsense"})[0].findings == []
