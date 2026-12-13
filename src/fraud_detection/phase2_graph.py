"""Explicit Phase 2 LangGraph fraud workflow."""

import json
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from fraud_detection.agent import ConfigurationError
from fraud_detection.config import Settings
from fraud_detection.llm import LlmConfigurationError, build_chat_model
from fraud_detection.models import (
    DeviceRecord,
    MerchantRecord,
    RecommendedAction,
    RiskDirection,
    RiskLevel,
    Severity,
    Transaction,
    UserProfile,
)
from fraud_detection.phase2_models import (
    DecisionSource,
    InvestigationNarrative,
    NarrativeEvidence,
    ReviewAction,
    ReviewDecision,
    ReviewRequest,
    RiskFactor,
    WorkflowStatus,
)
from fraud_detection.repositories import FraudRepository
from fraud_detection.service import map_risk_policy
from fraud_detection.tools import build_tools

COLLECTION_NODES = (
    "collect_user_profile",
    "collect_recent_transactions",
    "collect_device",
    "collect_merchant",
)
WORKFLOW_NODES = (
    *COLLECTION_NODES,
    "derive_risk_factors",
    "calculate_score",
    "generate_explanation",
    "validate_evidence",
    "human_review",
    "apply_review",
    "finalize",
)


class FraudState(TypedDict, total=False):
    thread_id: str
    transaction: dict[str, Any]
    started_at: str
    retry_count: int
    profile_lookup: dict[str, Any]
    transactions_lookup: dict[str, Any]
    device_lookup: dict[str, Any]
    merchant_lookup: dict[str, Any]
    risk_factors: list[dict[str, Any]]
    risk_score: int
    risk_level: str
    preliminary_action: str
    narrative: dict[str, Any]
    review_request: dict[str, Any]
    review_decision: dict[str, Any]
    final_risk_score: int
    final_risk_level: str
    final_action: str
    decision_source: str
    workflow_status: str
    completed_at: str


class NarrativeGenerator(Protocol):
    model_name: str

    async def generate(
        self,
        transaction: Transaction,
        factors: list[RiskFactor],
        risk_score: int,
    ) -> InvestigationNarrative: ...


class MockNarrativeGenerator:
    model_name = "deterministic-mock-v2"

    async def generate(
        self,
        transaction: Transaction,
        factors: list[RiskFactor],
        risk_score: int,
    ) -> InvestigationNarrative:
        risk_count = sum(factor.direction == RiskDirection.RISK for factor in factors)
        summary = f"规则评分为 {risk_score}，识别到 {risk_count} 项风险因素。"
        return InvestigationNarrative(
            summary=summary,
            evidence=[
                NarrativeEvidence(
                    factor_ids=[factor.factor_id],
                    description=factor.description,
                )
                for factor in factors
            ],
        )


class LiveNarrativeGenerator:
    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.live_model_name
        try:
            model = build_chat_model(settings)
        except LlmConfigurationError as exc:
            raise ConfigurationError(str(exc)) from exc
        if settings.llm_provider == "openai":
            self._model = model.with_structured_output(InvestigationNarrative, method="json_schema")
        else:
            self._model = model.with_structured_output(
                InvestigationNarrative, method="function_calling"
            )

    async def generate(
        self,
        transaction: Transaction,
        factors: list[RiskFactor],
        risk_score: int,
    ) -> InvestigationNarrative:
        prompt = {
            "task": (
                "你是信用卡风控调查员。根据给定交易、确定性风险分和风险因子生成中文调查摘要。"
                "每条 evidence 必须且只能引用下面存在的 factor_id，不得创造事实、因子或分数。"
                "不要输出隐藏推理过程。"
            ),
            "transaction": transaction.model_dump(mode="json"),
            "risk_score": risk_score,
            "risk_factors": [factor.model_dump(mode="json") for factor in factors],
        }
        response = await self._model.ainvoke(json.dumps(prompt, ensure_ascii=False))
        return InvestigationNarrative.model_validate(response)


def build_narrative_generator(settings: Settings) -> NarrativeGenerator:
    if settings.agent_mode == "live":
        return LiveNarrativeGenerator(settings)
    return MockNarrativeGenerator()


def _factor(
    factor_id: str,
    category: str,
    direction: RiskDirection,
    severity: Severity,
    score_delta: int,
    observed_value: Any,
    description: str,
    source_tools: list[str],
) -> RiskFactor:
    return RiskFactor(
        factor_id=factor_id,
        category=category,
        direction=direction,
        severity=severity,
        score_delta=score_delta,
        observed_value=observed_value,
        description=description,
        source_tools=source_tools,
    )


def derive_factors(state: FraudState) -> list[RiskFactor]:
    """Pure deterministic rules migrated from the Phase 1 mock investigator."""
    transaction = Transaction.model_validate(state["transaction"])
    profile_data = state["profile_lookup"].get("data")
    device_data = state["device_lookup"].get("data")
    merchant_data = state["merchant_lookup"].get("data")
    history_data = state["transactions_lookup"].get("data") or []
    factors = [
        _factor(
            "base_risk",
            "baseline",
            RiskDirection.RISK,
            Severity.INFO,
            5,
            5,
            "规则集基础风险分为 5。",
            ["ruleset"],
        )
    ]

    if profile_data is None:
        factors.append(
            _factor(
                "profile_missing",
                "user_profile",
                RiskDirection.MISSING,
                Severity.MEDIUM,
                10,
                None,
                "缺少用户画像，无法完整判断金额和地理偏移。",
                ["get_user_profile"],
            )
        )
    else:
        profile = UserProfile.model_validate(profile_data)
        if transaction.currency != profile.base_currency:
            factors.append(
                _factor(
                    "amount_cross_currency",
                    "amount",
                    RiskDirection.MISSING,
                    Severity.LOW,
                    0,
                    {
                        "transaction_currency": transaction.currency,
                        "profile_currency": profile.base_currency,
                    },
                    "交易币种与画像基准币种不同，未进行金额倍数比较。",
                    ["get_user_profile"],
                )
            )
        else:
            ratio = transaction.amount / profile.average_amount
            if ratio >= Decimal("10"):
                delta, severity = 35, Severity.HIGH
            elif ratio >= Decimal("5"):
                delta, severity = 25, Severity.MEDIUM
            elif ratio >= Decimal("3"):
                delta, severity = 15, Severity.LOW
            else:
                delta, severity = 0, Severity.INFO
            factors.append(
                _factor(
                    "amount_deviation",
                    "amount",
                    RiskDirection.RISK if delta else RiskDirection.MITIGATING,
                    severity,
                    delta,
                    {"ratio": str(ratio), "average_amount": str(profile.average_amount)},
                    (
                        f"交易金额约为用户平均金额的 {ratio:.1f} 倍。"
                        if delta
                        else "交易金额处于用户常见消费范围。"
                    ),
                    ["get_user_profile"],
                )
            )
        unusual_country = transaction.country not in profile.usual_countries
        factors.append(
            _factor(
                "geography_unusual" if unusual_country else "geography_usual",
                "geography",
                RiskDirection.RISK if unusual_country else RiskDirection.MITIGATING,
                Severity.MEDIUM if unusual_country else Severity.INFO,
                20 if unusual_country else 0,
                transaction.country,
                (
                    f"交易国家 {transaction.country} 不在用户常用国家中。"
                    if unusual_country
                    else "交易国家与用户画像一致。"
                ),
                ["get_user_profile", "get_recent_transactions"],
            )
        )

    factors.append(
        _factor(
            "history_available" if history_data else "history_missing",
            "history",
            RiskDirection.MITIGATING if history_data else RiskDirection.MISSING,
            Severity.INFO if history_data else Severity.LOW,
            0 if history_data else 5,
            {"count": len(history_data)},
            "已获得近期交易记录。" if history_data else "缺少近期交易，历史证据有限。",
            ["get_recent_transactions"],
        )
    )

    if device_data is None:
        factors.append(
            _factor(
                "device_missing",
                "device",
                RiskDirection.MISSING,
                Severity.HIGH,
                25,
                None,
                "设备没有历史记录，无法确认可信状态。",
                ["check_device"],
            )
        )
    else:
        device = DeviceRecord.model_validate(
            {key: value for key, value in device_data.items() if key != "known_for_user"}
        )
        known_for_user = bool(device_data.get("known_for_user"))
        if device.compromised:
            factor_id, delta, severity, description = (
                "device_compromised",
                45,
                Severity.HIGH,
                "设备已被标记为受损设备。",
            )
        elif not known_for_user:
            factor_id, delta, severity, description = (
                "device_new",
                25,
                Severity.MEDIUM,
                "该设备此前未与当前用户关联。",
            )
        elif device.risk_score >= 0.7:
            factor_id, delta, severity, description = (
                "device_high_risk",
                25,
                Severity.HIGH,
                f"设备风险分较高（{device.risk_score:.2f}）。",
            )
        else:
            factor_id, delta, severity, description = (
                "device_trusted",
                0,
                Severity.INFO,
                "设备是该用户的已知低风险设备。",
            )
        factors.append(
            _factor(
                factor_id,
                "device",
                RiskDirection.RISK if delta else RiskDirection.MITIGATING,
                severity,
                delta,
                {"risk_score": device.risk_score, "known_for_user": known_for_user},
                description,
                ["check_device"],
            )
        )

    if merchant_data is None:
        factors.append(
            _factor(
                "merchant_missing",
                "merchant",
                RiskDirection.MISSING,
                Severity.MEDIUM,
                10,
                None,
                "缺少商户风险记录。",
                ["check_merchant"],
            )
        )
    else:
        merchant = MerchantRecord.model_validate(merchant_data)
        if merchant.fraud_rate >= 0.2:
            factor_id, delta, severity = "merchant_high_risk", 35, Severity.HIGH
        elif merchant.fraud_rate >= 0.08:
            factor_id, delta, severity = "merchant_elevated_risk", 20, Severity.MEDIUM
        else:
            factor_id, delta, severity = "merchant_trusted", 0, Severity.INFO
        factors.append(
            _factor(
                factor_id,
                "merchant",
                RiskDirection.RISK if delta else RiskDirection.MITIGATING,
                severity,
                delta,
                merchant.fraud_rate,
                (
                    f"商户历史欺诈率为 {merchant.fraud_rate:.1%}。"
                    if delta
                    else "商户历史风险较低。"
                ),
                ["check_merchant"],
            )
        )
    return factors


def validate_narrative(narrative: InvestigationNarrative, factors: list[RiskFactor]) -> None:
    known_ids = {factor.factor_id for factor in factors}
    for evidence in narrative.evidence:
        unknown = set(evidence.factor_ids) - known_ids
        if unknown:
            raise ValueError(f"narrative references unknown factor ids: {sorted(unknown)}")


def build_phase2_graph(
    repository: FraudRepository,
    narrator: NarrativeGenerator,
    checkpointer: Any,
) -> Any:
    tools = {item.name: item for item in build_tools(repository)}

    async def collect_user_profile(state: FraudState) -> FraudState:
        transaction = Transaction.model_validate(state["transaction"])
        result = await tools["get_user_profile"].ainvoke({"user_id": transaction.user_id})
        return {"profile_lookup": result}

    async def collect_recent_transactions(state: FraudState) -> FraudState:
        transaction = Transaction.model_validate(state["transaction"])
        result = await tools["get_recent_transactions"].ainvoke(
            {
                "user_id": transaction.user_id,
                "limit": 10,
                "before": transaction.occurred_at.isoformat(),
            }
        )
        return {"transactions_lookup": result}

    async def collect_device(state: FraudState) -> FraudState:
        transaction = Transaction.model_validate(state["transaction"])
        result = await tools["check_device"].ainvoke(
            {"device_id": transaction.device_id, "user_id": transaction.user_id}
        )
        return {"device_lookup": result}

    async def collect_merchant(state: FraudState) -> FraudState:
        transaction = Transaction.model_validate(state["transaction"])
        result = await tools["check_merchant"].ainvoke({"merchant_id": transaction.merchant_id})
        return {"merchant_lookup": result}

    async def derive_risk_factors(state: FraudState) -> FraudState:
        factors = derive_factors(state)
        return {
            "risk_factors": [factor.model_dump(mode="json") for factor in factors],
            "workflow_status": WorkflowStatus.CONTEXT_COLLECTED,
        }

    async def calculate_score(state: FraudState) -> FraudState:
        factors = [RiskFactor.model_validate(item) for item in state["risk_factors"]]
        score = min(100, max(0, sum(factor.score_delta for factor in factors)))
        risk_level, action = map_risk_policy(score)
        return {
            "risk_score": score,
            "risk_level": risk_level,
            "preliminary_action": action,
            "workflow_status": WorkflowStatus.SCORED,
        }

    async def generate_explanation(state: FraudState) -> FraudState:
        transaction = Transaction.model_validate(state["transaction"])
        factors = [RiskFactor.model_validate(item) for item in state["risk_factors"]]
        narrative = await narrator.generate(transaction, factors, state["risk_score"])
        return {
            "narrative": narrative.model_dump(mode="json"),
            "workflow_status": WorkflowStatus.EXPLAINED,
        }

    async def validate_evidence(state: FraudState) -> FraudState:
        narrative = InvestigationNarrative.model_validate(state["narrative"])
        factors = [RiskFactor.model_validate(item) for item in state["risk_factors"]]
        validate_narrative(narrative, factors)
        return {}

    def route_decision(state: FraudState) -> str:
        return "review" if state["risk_level"] == RiskLevel.MEDIUM else "finalize"

    async def human_review(state: FraudState) -> FraudState:
        review = interrupt(
            {
                "thread_id": state["thread_id"],
                "risk_score": state["risk_score"],
                "risk_level": state["risk_level"],
                "preliminary_action": state["preliminary_action"],
                "narrative": state["narrative"],
                "risk_factors": state["risk_factors"],
            }
        )
        return {"review_request": review}

    async def apply_review(state: FraudState) -> FraudState:
        request = ReviewRequest.model_validate(state["review_request"])
        original_score = state["risk_score"]
        if request.action == ReviewAction.APPROVE:
            final_score = original_score
            final_action = RecommendedAction.ALLOW
        elif request.action == ReviewAction.REJECT:
            final_score = original_score
            final_action = RecommendedAction.BLOCK
        else:
            assert request.adjusted_score is not None
            assert request.final_action is not None
            final_score = request.adjusted_score
            final_action = request.final_action
        final_level, _ = map_risk_policy(final_score)
        decision = ReviewDecision(
            action=request.action,
            reviewer_id=request.reviewer_id,
            reason=request.reason,
            original_score=original_score,
            adjusted_score=request.adjusted_score,
            final_action=final_action,
            reviewed_at=datetime.now(UTC),
        )
        return {
            "review_decision": decision.model_dump(mode="json"),
            "final_risk_score": final_score,
            "final_risk_level": final_level,
            "final_action": final_action,
            "decision_source": DecisionSource.HUMAN,
            "workflow_status": WorkflowStatus.REVIEWED,
        }

    async def finalize(state: FraudState) -> FraudState:
        if "final_action" not in state:
            return {
                "final_risk_score": state["risk_score"],
                "final_risk_level": state["risk_level"],
                "final_action": state["preliminary_action"],
                "decision_source": DecisionSource.AUTO,
                "workflow_status": WorkflowStatus.COMPLETED,
                "completed_at": datetime.now(UTC).isoformat(),
            }
        return {
            "workflow_status": WorkflowStatus.COMPLETED,
            "completed_at": datetime.now(UTC).isoformat(),
        }

    builder = StateGraph(FraudState)
    builder.add_node("collect_user_profile", collect_user_profile)
    builder.add_node("collect_recent_transactions", collect_recent_transactions)
    builder.add_node("collect_device", collect_device)
    builder.add_node("collect_merchant", collect_merchant)
    builder.add_node("derive_risk_factors", derive_risk_factors)
    builder.add_node("calculate_score", calculate_score)
    builder.add_node("generate_explanation", generate_explanation)
    builder.add_node("validate_evidence", validate_evidence)
    builder.add_node("human_review", human_review)
    builder.add_node("apply_review", apply_review)
    builder.add_node("finalize", finalize)
    for node in COLLECTION_NODES:
        builder.add_edge(START, node)
    builder.add_edge(list(COLLECTION_NODES), "derive_risk_factors")
    builder.add_edge("derive_risk_factors", "calculate_score")
    builder.add_edge("calculate_score", "generate_explanation")
    builder.add_edge("generate_explanation", "validate_evidence")
    builder.add_conditional_edges(
        "validate_evidence",
        route_decision,
        {"review": "human_review", "finalize": "finalize"},
    )
    builder.add_edge("human_review", "apply_review")
    builder.add_edge("apply_review", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer)
