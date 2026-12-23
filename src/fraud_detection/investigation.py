"""Phase 3: bounded multi-agent investigation for transactions the router could not decide.

Flow (LangGraph, fan-out with ``Send``)::

    plan ──Send×N──> run_expert ──> assess_coverage ──(uncovered & round < max)──Send──> ...
                                                     └─(covered | max rounds | budget)──> END

Guard rails that keep the LLM honest and the cost bounded:

- Tools are bound to the transaction under investigation: the model only chooses *which*
  drill-down to run, never user ids or timestamps, so it cannot look at the future.
- Every tool result carries an ``evidence_ref``; every finding must cite refs that were really
  produced in this run (or a router factor ``route:<factor_id>``). Other findings are rejected.
- Each expert gets at most ``max_tool_calls`` drill-downs and must then submit; the orchestrator
  runs at most ``max_rounds`` rounds within an overall time budget.
- Experts never score. Runtime failures degrade the report instead of failing the request;
  configuration errors (e.g. missing API key) still fail loudly.
"""

import asyncio
import json
import operator
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from time import perf_counter, time
from typing import Annotated, Any, Literal, Protocol, TypedDict

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fraud_detection.agent import ConfigurationError
from fraud_detection.config import Settings
from fraud_detection.features import SqliteFeatureStore
from fraud_detection.llm import LlmConfigurationError, build_chat_model
from fraud_detection.models import RiskDirection, Severity, Transaction
from fraud_detection.phase2_models import RiskFactor
from fraud_detection.repositories import FraudRepository
from fraud_detection.router import RouteDecision, Router


class ExpertDomain(StrEnum):
    BEHAVIOR = "behavior"
    GEO = "geo"
    DEVICE = "device"
    MERCHANT = "merchant"


DOMAIN_LABELS = {
    ExpertDomain.BEHAVIOR: "消费行为与金额",
    ExpertDomain.GEO: "地理位置",
    ExpertDomain.DEVICE: "设备与关联账户",
    ExpertDomain.MERCHANT: "商户",
}
FACTOR_DOMAINS = {
    "user_profile": ExpertDomain.BEHAVIOR,
    "amount": ExpertDomain.BEHAVIOR,
    "behavior": ExpertDomain.BEHAVIOR,
    "geography": ExpertDomain.GEO,
    "device": ExpertDomain.DEVICE,
    "merchant": ExpertDomain.MERCHANT,
}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Finding(StrictModel):
    claim: str = Field(min_length=1, description="一句中文结论，只陈述工具结果支持的事实")
    direction: RiskDirection = Field(
        description="RISK 风险 / MITIGATING 反向证据 / MISSING 数据缺失"
    )
    severity: Severity
    evidence_refs: list[str] = Field(
        default_factory=list, description="支撑该结论的 evidence_ref，至少一个"
    )


class SubmitFindings(StrictModel):
    """提交本领域的调查结论。工具调用结束后必须调用它，且只调用一次。"""

    summary: str = Field(min_length=1, description="本领域一句话中文小结")
    findings: list[Finding] = Field(default_factory=list, max_length=6)


class InvestigationPlan(StrictModel):
    domains: list[ExpertDomain] = Field(min_length=1, description="需要派出的专家领域")
    rationale: str = Field(min_length=1, description="一句话中文说明为什么查这些维度")


class EvidenceRecord(StrictModel):
    ref: str
    tool: str
    output: Any


class ExpertReport(StrictModel):
    domain: ExpertDomain
    round: int
    status: Literal["OK", "FAILED", "TIMEOUT"]
    summary: str = ""
    findings: list[Finding] = Field(default_factory=list)
    rejected_findings: list[Finding] = Field(default_factory=list)
    malformed_findings: int = 0
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    llm_calls: int = 0
    tool_calls: int = 0
    duration_ms: int = 0
    error: str | None = None


class InvestigationReport(StrictModel):
    transaction_id: str
    route: RouteDecision
    plan: InvestigationPlan
    rounds: int
    reports: list[ExpertReport]
    required_domains: list[ExpertDomain]
    covered_domains: list[ExpertDomain]
    coverage: float
    converged_reason: Literal["coverage_met", "max_rounds", "budget_exhausted"]
    degraded: bool
    degraded_reasons: list[str]
    valid_findings: int
    rejected_findings: int
    llm_calls: int
    tool_calls: int
    token_usage: dict[str, int]
    mode: Literal["mock", "live"]
    model: str
    started_at: datetime
    duration_ms: int


# ---------------------------------------------------------------------------------------
# Evidence ledger and transaction-bound tools
# ---------------------------------------------------------------------------------------


class EvidenceLedger:
    """Collects every tool result of one expert run under a citable reference."""

    def __init__(self, domain: ExpertDomain, seed_factors: list[RiskFactor]) -> None:
        self._domain = domain
        self.records: list[EvidenceRecord] = [
            EvidenceRecord(
                ref=f"route:{factor.factor_id}",
                tool="router",
                output=factor.model_dump(mode="json"),
            )
            for factor in seed_factors
        ]
        self._count = 0

    def record(self, tool: str, output: Any) -> str:
        self._count += 1
        ref = f"{self._domain.value}#{self._count}"
        self.records.append(EvidenceRecord(ref=ref, tool=tool, output=output))
        return ref

    @property
    def refs(self) -> set[str]:
        return {record.ref for record in self.records}


def _jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value


# Need-to-know views. Without them every expert saw the full profile and history and restated
# the same facts (e.g. "unknown device") from its own angle, so fusion counted one fact up to
# three times (D5 evaluation). ``None`` means the full record.
PROFILE_FIELDS: dict[ExpertDomain, tuple[str, ...]] = {
    ExpertDomain.BEHAVIOR: (
        "user_id",
        "average_amount",
        "amount_p95",
        "usual_categories",
        "txn_count",
        "account_age_days",
        "as_of",
    ),
    ExpertDomain.GEO: ("user_id", "usual_countries", "account_age_days", "as_of"),
}
HISTORY_FIELDS: dict[ExpertDomain, tuple[str, ...]] = {
    ExpertDomain.BEHAVIOR: (
        "transaction_id",
        "amount",
        "currency",
        "merchant_category",
        "occurred_at",
    ),
    ExpertDomain.GEO: ("transaction_id", "country", "occurred_at"),
}
TRANSACTION_FIELDS: dict[ExpertDomain, tuple[str, ...]] = {
    ExpertDomain.BEHAVIOR: ("amount", "currency", "merchant_category", "occurred_at"),
    ExpertDomain.GEO: ("country", "occurred_at"),
    ExpertDomain.DEVICE: ("device_id", "occurred_at"),
    ExpertDomain.MERCHANT: ("merchant_id", "merchant_category", "amount", "occurred_at"),
}


def _project(data: Any, fields: tuple[str, ...] | None) -> Any:
    if fields is None or data is None:
        return data
    if isinstance(data, list):
        return [_project(item, fields) for item in data]
    return {key: value for key, value in data.items() if key in fields}


def transaction_view(domain: ExpertDomain | None, transaction: Transaction) -> dict[str, Any]:
    data = transaction.model_dump(mode="json")
    if domain is None:
        return data
    keep = ("transaction_id", "user_id", *TRANSACTION_FIELDS[domain])
    return {key: value for key, value in data.items() if key in keep}


def build_expert_tools(
    domain: ExpertDomain,
    transaction: Transaction,
    repository: FraudRepository,
    store: SqliteFeatureStore,
    ledger: EvidenceLedger,
    *,
    scoped: bool = True,
) -> list[BaseTool]:
    """Tools of one domain; ``scoped`` restricts profile / history to that domain's fields."""
    at = transaction.occurred_at
    user_id = transaction.user_id

    def bind(
        name: str,
        description: str,
        fetch: Callable[[], Any],
        fields: tuple[str, ...] | None = None,
    ) -> BaseTool:
        def run() -> dict[str, Any]:
            data = _project(_jsonable(fetch()), fields if scoped else None)
            return {"evidence_ref": ledger.record(name, data), "data": data}

        return StructuredTool.from_function(func=run, name=name, description=description)

    profile_descriptions = {
        ExpertDomain.BEHAVIOR: "查询用户消费画像：平均金额、95 分位金额、常用商户类别。",
        ExpertDomain.GEO: "查询用户常用国家。",
    }
    history_descriptions = {
        ExpertDomain.BEHAVIOR: "查询该交易之前最近 10 笔历史交易的金额、类别和时间。",
        ExpertDomain.GEO: "查询该交易之前最近 10 笔历史交易的国家和时间。",
    }
    profile = bind(
        "get_user_profile",
        profile_descriptions.get(domain, "")
        if scoped
        else "查询用户画像：平均金额、95 分位金额、常用国家与设备、常用商户类别。",
        lambda: repository.get_user_profile(user_id),
        PROFILE_FIELDS.get(domain),
    )
    history = bind(
        "get_recent_transactions",
        history_descriptions.get(domain, "") if scoped else "查询该交易之前最近 10 笔历史交易。",
        lambda: repository.get_recent_transactions(user_id, 10, at),
        HISTORY_FIELDS.get(domain),
    )
    catalog: dict[ExpertDomain, list[BaseTool]] = {
        ExpertDomain.BEHAVIOR: [
            profile,
            history,
            bind(
                "check_velocity",
                "统计该交易之前 1 小时 / 24 小时 / 30 天的交易笔数、金额和爆发倍数。",
                lambda: store.velocity(user_id, at),
            ),
            bind(
                "check_card_testing",
                "检查该交易之前 60 分钟内的小额线上交易（试卡迹象）。",
                lambda: store.card_testing(user_id, at),
            ),
        ],
        ExpertDomain.GEO: [
            profile,
            history,
            bind(
                "check_geo_travel",
                "检查用户此前是否在交易国家出现过，以及与上一笔交易之间是否存在不可能旅行。",
                lambda: store.geo(user_id, transaction.country, at),
            ),
        ],
        ExpertDomain.DEVICE: [
            bind(
                "check_device",
                "查询设备情报：风险分、是否被标记受损、设备描述。",
                lambda: repository.get_device(transaction.device_id),
            ),
            bind(
                "check_device_links",
                "查询设备在该交易之前的使用情况：是否本人常用、被多少其他账户使用、关联多少已确认欺诈账户。",
                lambda: store.device_links(transaction.device_id, user_id, at),
            ),
        ],
        ExpertDomain.MERCHANT: [
            bind(
                "check_merchant",
                "查询商户档案：类别、历史欺诈率、近 30 天拒付数。",
                lambda: repository.get_merchant(transaction.merchant_id),
            ),
            bind(
                "check_merchant_recent",
                "查询商户在该交易之前 30 天已确认的欺诈率及相对全网的倍数。",
                lambda: store.merchant_recent(transaction.merchant_id, at),
            ),
        ],
    }
    return catalog[domain]


def validate_findings(
    draft: SubmitFindings, ledger: EvidenceLedger
) -> tuple[list[Finding], list[Finding]]:
    """A finding is kept only if it cites at least one ref and every ref really exists."""
    known = ledger.refs
    valid: list[Finding] = []
    rejected: list[Finding] = []
    for finding in draft.findings:
        refs = set(finding.evidence_refs)
        (valid if refs and refs <= known else rejected).append(finding)
    return valid, rejected


# ---------------------------------------------------------------------------------------
# Experts and planner (mock + live)
# ---------------------------------------------------------------------------------------


@dataclass
class ExpertTask:
    domain: ExpertDomain
    transaction: Transaction
    seed_factors: list[RiskFactor]
    feedback: str | None
    tools: list[BaseTool]
    max_tool_calls: int
    label: str | None = None
    transaction_view: dict[str, Any] | None = None


@dataclass
class ExpertOutcome:
    draft: SubmitFindings
    llm_calls: int
    tool_calls: int
    malformed_findings: int = 0


def parse_submission(args: dict[str, Any]) -> tuple[SubmitFindings, int]:
    """Validate findings one by one so a single malformed item does not void the whole report.

    In the D5 evaluation the model sometimes put a severity ("INFO") into ``direction``; strict
    parsing discarded every finding of that expert and degraded the investigation.
    """
    try:
        return SubmitFindings.model_validate(args), 0
    except ValidationError:
        pass
    findings: list[Finding] = []
    malformed = 0
    raw = args.get("findings")
    for item in raw if isinstance(raw, list) else []:
        try:
            findings.append(Finding.model_validate(item))
        except ValidationError:
            malformed += 1
    summary = str(args.get("summary") or "").strip() or "（专家未给出小结）"
    return SubmitFindings(summary=summary, findings=findings[:6]), malformed


class Expert(Protocol):
    async def run(self, task: ExpertTask) -> ExpertOutcome: ...


class Planner(Protocol):
    async def plan(self, transaction: Transaction, route: RouteDecision) -> InvestigationPlan: ...


def seed_factors_for(domain: ExpertDomain, route: RouteDecision) -> list[RiskFactor]:
    return [factor for factor in route.factors if FACTOR_DOMAINS.get(factor.category) == domain]


class MockPlanner:
    """Domains hinted by router factors, plus behavior and device which are always relevant."""

    async def plan(self, transaction: Transaction, route: RouteDecision) -> InvestigationPlan:
        hinted = [FACTOR_DOMAINS[factor.category] for factor in route.factors]
        domains = list(dict.fromkeys([*hinted, ExpertDomain.BEHAVIOR, ExpertDomain.DEVICE]))
        return InvestigationPlan(
            domains=domains, rationale="按路由命中因子所属领域派发，并固定检查行为与设备。"
        )


def _finding(claim: str, direction: RiskDirection, severity: Severity, ref: str) -> Finding:
    return Finding(claim=claim, direction=direction, severity=severity, evidence_refs=[ref])


def mock_findings(
    domain: ExpertDomain, transaction: Transaction, results: dict[str, dict[str, Any]]
) -> list[Finding]:
    """Deterministic reading of tool outputs, mirroring what a careful analyst would note."""
    risk, ok, missing = RiskDirection.RISK, RiskDirection.MITIGATING, RiskDirection.MISSING
    findings: list[Finding] = []
    if "get_user_profile" in results:
        ref, profile = (
            results["get_user_profile"]["evidence_ref"],
            results["get_user_profile"]["data"],
        )
        if profile is None:
            findings.append(_finding("缺少用户画像。", missing, Severity.MEDIUM, ref))
        elif domain == ExpertDomain.BEHAVIOR:
            p95 = profile.get("amount_p95")
            if p95 is not None and transaction.amount > float(p95):
                findings.append(
                    _finding(
                        f"金额 {transaction.amount} 高于用户 95 分位 {p95}。",
                        risk,
                        Severity.MEDIUM,
                        ref,
                    )
                )
            else:
                findings.append(_finding("金额在用户常见范围内。", ok, Severity.INFO, ref))
        elif transaction.country in profile.get("usual_countries", []):
            findings.append(
                _finding(f"{transaction.country} 是用户常用国家。", ok, Severity.INFO, ref)
            )
    if "check_velocity" in results:
        ref, data = results["check_velocity"]["evidence_ref"], results["check_velocity"]["data"]
        ratio = data["burst_ratio_24h"]
        if data["count_24h"] >= 5 and ratio is not None and ratio >= 3:
            findings.append(
                _finding(f"近 24 小时交易频率约为日常 {ratio} 倍。", risk, Severity.MEDIUM, ref)
            )
        else:
            findings.append(_finding("近期交易频率正常。", ok, Severity.INFO, ref))
    if "check_card_testing" in results:
        ref, data = (
            results["check_card_testing"]["evidence_ref"],
            results["check_card_testing"]["data"],
        )
        if data["small_online_count"] >= 2:
            findings.append(
                _finding(
                    f"60 分钟内 {data['small_online_count']} 笔小额线上交易，疑似试卡。",
                    risk,
                    Severity.HIGH,
                    ref,
                )
            )
    if "check_geo_travel" in results:
        ref, data = results["check_geo_travel"]["evidence_ref"], results["check_geo_travel"]["data"]
        if data["impossible_travel"]:
            findings.append(
                _finding(
                    f"与上一笔交易间推算速度 {data['implied_speed_kmh']} km/h，不可能旅行。",
                    risk,
                    Severity.HIGH,
                    ref,
                )
            )
        if not data["country_seen_before"]:
            findings.append(
                _finding(f"用户此前从未在 {data['country']} 交易。", risk, Severity.MEDIUM, ref)
            )
        elif not data["impossible_travel"]:
            findings.append(_finding("交易国家与用户历史一致。", ok, Severity.INFO, ref))
    if "check_device" in results:
        ref, data = results["check_device"]["evidence_ref"], results["check_device"]["data"]
        if data is None:
            findings.append(_finding("设备情报库中没有该设备。", missing, Severity.LOW, ref))
        elif data["compromised"]:
            findings.append(_finding("设备情报标记该设备已受损。", risk, Severity.HIGH, ref))
    if "check_device_links" in results:
        ref, data = (
            results["check_device_links"]["evidence_ref"],
            results["check_device_links"]["data"],
        )
        if data["confirmed_fraud_user_count"]:
            findings.append(
                _finding(
                    f"该设备关联 {data['confirmed_fraud_user_count']} 个已确认欺诈账户。",
                    risk,
                    Severity.HIGH,
                    ref,
                )
            )
        if not data["used_by_user_before"]:
            findings.append(_finding("用户此前从未使用过该设备。", risk, Severity.MEDIUM, ref))
        else:
            findings.append(
                _finding(
                    f"用户此前在该设备上有 {data['user_txn_count_on_device']} 笔交易。",
                    ok,
                    Severity.INFO,
                    ref,
                )
            )
        if data["other_user_count"] >= 2:
            findings.append(
                _finding(
                    f"该设备还被 {data['other_user_count']} 个其他账户使用。",
                    risk,
                    Severity.MEDIUM,
                    ref,
                )
            )
    if "check_merchant_recent" in results:
        ref, data = (
            results["check_merchant_recent"]["evidence_ref"],
            results["check_merchant_recent"]["data"],
        )
        lift = data["lift_vs_network"]
        if lift is not None and lift >= 3 and data["confirmed_fraud_30d"] >= 2:
            findings.append(
                _finding(f"商户近 30 天欺诈率是全网 {lift} 倍。", risk, Severity.MEDIUM, ref)
            )
        else:
            findings.append(_finding("商户近期欺诈率未见异常。", ok, Severity.INFO, ref))
    return findings


class MockExpert:
    async def run(self, task: ExpertTask) -> ExpertOutcome:
        results: dict[str, dict[str, Any]] = {}
        # Prefer specialised drill-downs; profile/history only if budget remains.
        ordered = sorted(
            task.tools,
            key=lambda item: item.name in {"get_user_profile", "get_recent_transactions"},
        )
        for item in ordered[: task.max_tool_calls]:
            results[item.name] = await item.ainvoke({})
        findings = mock_findings(task.domain, task.transaction, results)
        summary = f"{task.label or DOMAIN_LABELS[task.domain]}：{len(findings)} 条发现。"
        return ExpertOutcome(SubmitFindings(summary=summary, findings=findings), 0, len(results))


EXPERT_SYSTEM_PROMPT = """你是信用卡风控团队中负责「{label}」的调查专家。
- 只能通过提供的工具取证，最多调用 {max_tool_calls} 次工具，优先选择最能证实或排除风险的工具。
- 每个工具结果都带有 evidence_ref；路由阶段已确认的因子可用 route:<factor_id> 引用。
- 路由因子已经计入风险分。印证或复述路由因子的发现必须同时引用对应的 route:<factor_id>；
  只有路由没有覆盖的新事实才单独引用工具证据。
- 每条发现必须在 evidence_refs 中引用真实存在的 evidence_ref，没有证据支撑的话不要写。
- 区分 RISK（风险证据）、MITIGATING（反向证据，说明可能正常）和 MISSING（数据缺失）。
  反向证据同样重要。
- 只对「{label}」领域下结论，不要评论其他领域（其他专家会负责）。
- 不要给出风险分、不要决定放行或拦截，只陈述事实性发现。
- 不要为没有调用的工具写 MISSING 发现；MISSING 只用于工具已返回但数据为空的情况。
- 取证结束后调用 SubmitFindings 提交结论。不要输出隐藏推理过程。"""


def _structured_method(settings: Settings) -> Literal["json_schema", "function_calling"]:
    return "json_schema" if settings.llm_provider == "openai" else "function_calling"


class LiveExpert:
    """Bounded tool loop. Written by hand instead of ``ToolCallLimitMiddleware`` because that
    middleware also counts the structured-output tool call, which would block the submission."""

    def __init__(self, model: Any) -> None:
        self._model = model

    def _user_message(self, task: ExpertTask) -> str:
        payload = {
            "transaction": task.transaction_view or task.transaction.model_dump(mode="json"),
            "router_factors": [
                {"evidence_ref": f"route:{f.factor_id}", "description": f.description}
                for f in task.seed_factors
            ],
        }
        text = f"请调查这笔交易在你负责领域的情况：\n{json.dumps(payload, ensure_ascii=False)}"
        if task.feedback:
            text += f"\n上一轮反馈：{task.feedback}"
        return text

    async def run(self, task: ExpertTask) -> ExpertOutcome:
        tools = {item.name: item for item in task.tools}
        system = EXPERT_SYSTEM_PROMPT.format(
            label=task.label or DOMAIN_LABELS[task.domain], max_tool_calls=task.max_tool_calls
        )
        messages: list[BaseMessage] = [
            SystemMessage(system),
            HumanMessage(self._user_message(task)),
        ]
        llm_calls = tool_calls = 0
        force_submit = False
        for _ in range(task.max_tool_calls + 3):
            if force_submit or tool_calls >= task.max_tool_calls:
                bound = self._model.bind_tools([SubmitFindings], tool_choice="required")
            else:
                bound = self._model.bind_tools([*task.tools, SubmitFindings])
            reply = await bound.ainvoke(messages)
            llm_calls += 1
            assert isinstance(reply, AIMessage)
            messages.append(reply)
            if not reply.tool_calls:
                force_submit = True
                messages.append(HumanMessage("请调用 SubmitFindings 提交结论。"))
                continue
            submit = next((c for c in reply.tool_calls if c["name"] == "SubmitFindings"), None)
            if submit is not None:
                draft, malformed = parse_submission(submit["args"])
                return ExpertOutcome(draft, llm_calls, tool_calls, malformed)
            for call in reply.tool_calls:
                selected = tools.get(call["name"])
                if selected is None:
                    content = json.dumps({"error": f"未知工具 {call['name']}"}, ensure_ascii=False)
                elif tool_calls >= task.max_tool_calls:
                    content = json.dumps(
                        {"error": "已达到工具调用上限，请提交结论"}, ensure_ascii=False
                    )
                else:
                    tool_calls += 1
                    content = json.dumps(
                        await selected.ainvoke({}), ensure_ascii=False, default=str
                    )
                messages.append(ToolMessage(content, tool_call_id=call["id"]))
        raise RuntimeError("专家未在轮数上限内提交结论")


PLANNER_PROMPT = """你是风控调查主管。路由层已把这笔交易判为灰区，需要派专家调查。
可选领域：behavior（消费行为与金额）、geo（地理位置）、device（设备与关联账户）、merchant（商户）。
根据交易和路由命中的风险因子，选出需要调查的领域（可以多选），并用一句中文说明理由。
命中因子的领域通常需要核实；即使没有命中，也可以派专家寻找反向证据。"""


class LivePlanner:
    def __init__(self, model: Any, settings: Settings) -> None:
        self._model = model.with_structured_output(
            InvestigationPlan, method=_structured_method(settings)
        )

    async def plan(self, transaction: Transaction, route: RouteDecision) -> InvestigationPlan:
        payload = {
            "transaction": transaction.model_dump(mode="json"),
            "route_score": route.score,
            "router_factors": [
                {"factor_id": f.factor_id, "category": f.category, "description": f.description}
                for f in route.factors
            ],
        }
        response = await self._model.ainvoke(
            [SystemMessage(PLANNER_PROMPT), HumanMessage(json.dumps(payload, ensure_ascii=False))]
        )
        return InvestigationPlan.model_validate(response)


# ---------------------------------------------------------------------------------------
# Orchestrator graph
# ---------------------------------------------------------------------------------------


class InvestigationState(TypedDict, total=False):
    transaction: dict[str, Any]
    route: dict[str, Any]
    deadline: float
    plan: dict[str, Any]
    required: list[str]
    round: int
    dispatch: list[str]
    feedback: dict[str, str]
    reports: Annotated[list[dict[str, Any]], operator.add]
    degraded_reasons: Annotated[list[str], operator.add]
    converged_reason: str


class ExpertTaskState(TypedDict):
    domain: str
    round: int
    transaction: dict[str, Any]
    route: dict[str, Any]
    feedback: str | None
    deadline: float


@dataclass(frozen=True)
class OrchestratorLimits:
    max_rounds: int = 2
    max_tool_calls: int = 3
    expert_timeout_seconds: float = 45.0
    investigation_timeout_seconds: float = 120.0


def latest_reports(reports: list[dict[str, Any]]) -> dict[ExpertDomain, ExpertReport]:
    latest: dict[ExpertDomain, ExpertReport] = {}
    for item in reports:
        report = ExpertReport.model_validate(item)
        current = latest.get(report.domain)
        if current is None or report.round >= current.round:
            latest[report.domain] = report
    return latest


def _feedback(report: ExpertReport | None) -> str:
    if report is None:
        return "上一轮未执行。"
    if report.status != "OK":
        return f"上一轮执行失败（{report.status}），请重新取证。"
    if report.rejected_findings:
        return (
            "上一轮的发现引用了不存在的 evidence_ref，已被丢弃；"
            "请只引用工具真实返回的 evidence_ref。"
        )
    return "上一轮没有产出有效发现，请至少给出一条带证据的发现（风险或反向证据均可）。"


def build_investigation_graph(
    repository: FraudRepository,
    store: SqliteFeatureStore,
    planner: Planner,
    expert: Expert,
    limits: OrchestratorLimits,
) -> Any:
    fallback_planner = MockPlanner()

    async def plan(state: InvestigationState) -> InvestigationState:
        transaction = Transaction.model_validate(state["transaction"])
        route = RouteDecision.model_validate(state["route"])
        degraded: list[str] = []
        try:
            result = await asyncio.wait_for(
                planner.plan(transaction, route), timeout=limits.expert_timeout_seconds
            )
        except Exception as exc:  # noqa: BLE001 - any runtime planner failure degrades
            result = await fallback_planner.plan(transaction, route)
            degraded.append(f"planner_fallback:{type(exc).__name__}")
        hinted = [FACTOR_DOMAINS[factor.category] for factor in route.factors]
        # Domains with router factors are always required: their evidence must be verified.
        required = list(dict.fromkeys([*result.domains, *hinted]))
        return {
            "plan": result.model_dump(mode="json"),
            "required": [domain.value for domain in required],
            "round": 1,
            "dispatch": [domain.value for domain in required],
            "feedback": {},
            "degraded_reasons": degraded,
        }

    def fan_out(state: InvestigationState) -> list[Send]:
        return [
            Send(
                "run_expert",
                {
                    "domain": domain,
                    "round": state["round"],
                    "transaction": state["transaction"],
                    "route": state["route"],
                    "feedback": state.get("feedback", {}).get(domain),
                    "deadline": state["deadline"],
                },
            )
            for domain in state["dispatch"]
        ]

    async def run_expert(task_state: ExpertTaskState) -> InvestigationState:
        domain = ExpertDomain(task_state["domain"])
        transaction = Transaction.model_validate(task_state["transaction"])
        route = RouteDecision.model_validate(task_state["route"])
        seeds = seed_factors_for(domain, route)
        ledger = EvidenceLedger(domain, seeds)
        task = ExpertTask(
            domain=domain,
            transaction=transaction,
            seed_factors=seeds,
            feedback=task_state["feedback"],
            tools=build_expert_tools(domain, transaction, repository, store, ledger),
            transaction_view=transaction_view(domain, transaction),
            max_tool_calls=limits.max_tool_calls,
        )
        started = perf_counter()
        timeout = max(0.1, min(limits.expert_timeout_seconds, task_state["deadline"] - time()))
        round_number = task_state["round"]
        try:
            outcome = await asyncio.wait_for(expert.run(task), timeout=timeout)
        except TimeoutError:
            report = ExpertReport(
                domain=domain,
                round=round_number,
                evidence=ledger.records,
                status="TIMEOUT",
                error=f"超过 {timeout:.0f}s",
            )
        except Exception as exc:  # noqa: BLE001 - runtime failures degrade, never crash
            report = ExpertReport(
                domain=domain,
                round=round_number,
                evidence=ledger.records,
                status="FAILED",
                error=f"{type(exc).__name__}: {exc}"[:300],
            )
        else:
            valid, rejected = validate_findings(outcome.draft, ledger)
            report = ExpertReport(
                domain=domain,
                round=round_number,
                evidence=ledger.records,
                status="OK",
                summary=outcome.draft.summary,
                findings=valid,
                rejected_findings=rejected,
                malformed_findings=outcome.malformed_findings,
                llm_calls=outcome.llm_calls,
                tool_calls=outcome.tool_calls,
            )
        report.duration_ms = round((perf_counter() - started) * 1000)
        degraded = (
            []
            if report.status == "OK"
            else [f"{domain.value}_r{task_state['round']}:{report.status}"]
        )
        return {"reports": [report.model_dump(mode="json")], "degraded_reasons": degraded}

    async def assess_coverage(state: InvestigationState) -> InvestigationState:
        latest = latest_reports(state.get("reports", []))
        uncovered = [
            domain
            for domain in state["required"]
            if not (
                (report := latest.get(ExpertDomain(domain)))
                and report.status == "OK"
                and report.findings
            )
        ]
        if not uncovered:
            return {"converged_reason": "coverage_met"}
        if state["round"] >= limits.max_rounds:
            return {"converged_reason": "max_rounds"}
        if time() >= state["deadline"] - limits.expert_timeout_seconds / 2:
            return {"converged_reason": "budget_exhausted"}
        return {
            "round": state["round"] + 1,
            "dispatch": uncovered,
            "feedback": {
                domain: _feedback(latest.get(ExpertDomain(domain))) for domain in uncovered
            },
        }

    def after_assess(state: InvestigationState) -> Any:
        return END if state.get("converged_reason") else fan_out(state)

    builder = StateGraph(InvestigationState)
    builder.add_node("plan", plan)
    builder.add_node("run_expert", run_expert)  # type: ignore[arg-type]
    builder.add_node("assess_coverage", assess_coverage)
    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", fan_out, ["run_expert"])
    builder.add_edge("run_expert", "assess_coverage")
    builder.add_conditional_edges("assess_coverage", after_assess, ["run_expert", END])
    return builder.compile()


# ---------------------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------------------

ProgressCallback = Callable[[str, dict[str, Any]], Awaitable[None] | None]


class MultiAgentInvestigator:
    def __init__(
        self,
        settings: Settings,
        repository: FraudRepository,
        store: SqliteFeatureStore,
        router: Router,
        *,
        planner: Planner | None = None,
        expert: Expert | None = None,
    ) -> None:
        self._settings = settings
        self._router = router
        self.mode = settings.agent_mode
        if planner is None or expert is None:
            if settings.agent_mode == "live":
                try:
                    model = build_chat_model(settings)
                except LlmConfigurationError as exc:
                    raise ConfigurationError(str(exc)) from exc
                planner = planner or LivePlanner(model, settings)
                expert = expert or LiveExpert(model)
            else:
                planner = planner or MockPlanner()
                expert = expert or MockExpert()
        self.model_name = (
            settings.live_model_name if settings.agent_mode == "live" else "deterministic-mock-v3"
        )
        self._limits = OrchestratorLimits(
            max_rounds=settings.investigation_max_rounds,
            max_tool_calls=settings.expert_max_tool_calls,
            expert_timeout_seconds=settings.expert_timeout_seconds,
            investigation_timeout_seconds=settings.investigation_timeout_seconds,
        )
        self._graph = build_investigation_graph(repository, store, planner, expert, self._limits)

    async def investigate(
        self,
        transaction: Transaction,
        route: RouteDecision | None = None,
        on_progress: ProgressCallback | None = None,
        run_config: dict[str, Any] | None = None,
    ) -> InvestigationReport:
        started_at = datetime.now(UTC)
        started = perf_counter()
        decision: RouteDecision = (
            route if route is not None else await asyncio.to_thread(self._router.route, transaction)
        )
        initial: InvestigationState = {
            "transaction": transaction.model_dump(mode="json"),
            "route": decision.model_dump(mode="json"),
            "deadline": time() + self._limits.investigation_timeout_seconds,
            "reports": [],
            "degraded_reasons": [],
        }
        state: dict[str, Any] = dict(initial)
        with get_usage_metadata_callback() as usage:
            async for update in self._graph.astream(
                initial, config=run_config or {}, stream_mode="updates"
            ):
                for node, delta in update.items():
                    if not delta:
                        continue
                    for key, value in delta.items():
                        if key in {"reports", "degraded_reasons"}:
                            state[key] = [*state.get(key, []), *value]
                        else:
                            state[key] = value
                    if on_progress is not None:
                        maybe = on_progress(node, delta)
                        if maybe is not None:
                            await maybe
        tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        for metadata in usage.usage_metadata.values():
            tokens["input_tokens"] += metadata["input_tokens"]
            tokens["output_tokens"] += metadata["output_tokens"]
            tokens["total_tokens"] += metadata["total_tokens"]
        return self._build_report(transaction, decision, state, tokens, started_at, started)

    def _build_report(
        self,
        transaction: Transaction,
        route: RouteDecision,
        state: dict[str, Any],
        tokens: dict[str, int],
        started_at: datetime,
        started: float,
    ) -> InvestigationReport:
        all_reports = [ExpertReport.model_validate(item) for item in state["reports"]]
        latest = latest_reports(state["reports"])
        required = [ExpertDomain(domain) for domain in state["required"]]
        covered = [d for d in required if (r := latest.get(d)) and r.status == "OK" and r.findings]
        degraded_reasons = list(dict.fromkeys(state.get("degraded_reasons", [])))
        return InvestigationReport(
            transaction_id=transaction.transaction_id,
            route=route,
            plan=InvestigationPlan.model_validate(state["plan"]),
            rounds=state["round"],
            reports=all_reports,
            required_domains=required,
            covered_domains=covered,
            coverage=round(len(covered) / len(required), 3) if required else 1.0,
            converged_reason=state["converged_reason"],
            degraded=bool(degraded_reasons),
            degraded_reasons=degraded_reasons,
            valid_findings=sum(len(r.findings) for r in latest.values()),
            rejected_findings=sum(
                len(r.rejected_findings) + r.malformed_findings for r in all_reports
            ),
            llm_calls=sum(r.llm_calls for r in all_reports) + (1 if self.mode == "live" else 0),
            tool_calls=sum(r.tool_calls for r in all_reports),
            token_usage=tokens,
            mode=self.mode,
            model=self.model_name,
            started_at=started_at,
            duration_ms=round((perf_counter() - started) * 1000),
        )


class SingleAgentInvestigator:
    """Baseline for evaluation: one generalist agent with every drill-down tool.

    It uses the same tools, evidence ledger, citation check and total tool budget as the
    multi-agent investigator (``max_tool_calls × 4``), so a comparison isolates the effect of
    decomposition into planned, parallel domain experts. Findings are attributed to a domain
    by the first evidence they cite, so fusion treats both variants identically.
    """

    def __init__(
        self,
        settings: Settings,
        repository: FraudRepository,
        store: SqliteFeatureStore,
        router: Router,
        *,
        expert: Expert | None = None,
    ) -> None:
        self._settings = settings
        self._repository = repository
        self._store = store
        self._router = router
        self.mode = settings.agent_mode
        if expert is None:
            if settings.agent_mode == "live":
                try:
                    expert = LiveExpert(build_chat_model(settings))
                except LlmConfigurationError as exc:
                    raise ConfigurationError(str(exc)) from exc
            else:
                expert = MockExpert()
        self._expert = expert
        self.model_name = (
            settings.live_model_name if settings.agent_mode == "live" else "deterministic-mock-v3"
        )

    async def investigate(
        self, transaction: Transaction, route: RouteDecision | None = None
    ) -> InvestigationReport:
        started_at = datetime.now(UTC)
        started = perf_counter()
        decision: RouteDecision = (
            route if route is not None else await asyncio.to_thread(self._router.route, transaction)
        )
        ledgers = {domain: EvidenceLedger(domain, []) for domain in ExpertDomain}
        tools: dict[str, BaseTool] = {}
        for domain in ExpertDomain:
            for item in build_expert_tools(
                domain, transaction, self._repository, self._store, ledgers[domain], scoped=False
            ):
                tools.setdefault(item.name, item)
        seeds = list(decision.factors)
        task = ExpertTask(
            domain=ExpertDomain.BEHAVIOR,
            transaction=transaction,
            seed_factors=seeds,
            feedback=None,
            tools=list(tools.values()),
            max_tool_calls=self._settings.expert_max_tool_calls * len(ExpertDomain),
            label="全部领域（单 Agent）",
        )
        degraded: list[str] = []
        valid: list[Finding] = []
        rejected: list[Finding] = []
        llm_calls = tool_calls = malformed = 0
        summary = ""
        with get_usage_metadata_callback() as usage:
            try:
                outcome = await asyncio.wait_for(
                    self._expert.run(task), timeout=self._settings.investigation_timeout_seconds
                )
            except Exception as exc:  # noqa: BLE001 - runtime failures degrade
                degraded.append(f"single_agent:{type(exc).__name__}")
            else:
                known = {f"route:{factor.factor_id}" for factor in seeds}
                for ledger in ledgers.values():
                    known |= ledger.refs
                for finding in outcome.draft.findings:
                    refs = set(finding.evidence_refs)
                    (valid if refs and refs <= known else rejected).append(finding)
                malformed = outcome.malformed_findings
                llm_calls, tool_calls, summary = (
                    outcome.llm_calls,
                    outcome.tool_calls,
                    outcome.draft.summary,
                )

        def domain_of(finding: Finding) -> ExpertDomain:
            for ref in finding.evidence_refs:
                prefix = ref.split("#", 1)[0]
                if prefix in ExpertDomain._value2member_map_:
                    return ExpertDomain(prefix)
                if ref.startswith("route:"):
                    factor = next((f for f in seeds if f"route:{f.factor_id}" == ref), None)
                    if factor is not None and factor.category in FACTOR_DOMAINS:
                        return FACTOR_DOMAINS[factor.category]
            return ExpertDomain.BEHAVIOR

        reports = [
            ExpertReport(
                domain=domain,
                round=1,
                status="FAILED" if degraded else "OK",
                # One summary for the whole run, shown once on the first domain.
                summary=summary if domain == ExpertDomain.BEHAVIOR else "",
                findings=[f for f in valid if domain_of(f) == domain],
                rejected_findings=[f for f in rejected if domain_of(f) == domain],
                evidence=[
                    *ledgers[domain].records,
                    *[
                        EvidenceRecord(
                            ref=f"route:{f.factor_id}",
                            tool="router",
                            output=f.model_dump(mode="json"),
                        )
                        for f in seed_factors_for(domain, decision)
                    ],
                ],
                llm_calls=llm_calls if domain == ExpertDomain.BEHAVIOR else 0,
                tool_calls=tool_calls if domain == ExpertDomain.BEHAVIOR else 0,
            )
            for domain in ExpertDomain
        ]
        required = list(dict.fromkeys(FACTOR_DOMAINS[f.category] for f in seeds))
        covered = [d for d in required if any(r.domain == d and r.findings for r in reports)]
        tokens = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        for metadata in usage.usage_metadata.values():
            tokens["input_tokens"] += metadata["input_tokens"]
            tokens["output_tokens"] += metadata["output_tokens"]
            tokens["total_tokens"] += metadata["total_tokens"]
        return InvestigationReport(
            transaction_id=transaction.transaction_id,
            route=decision,
            plan=InvestigationPlan(
                domains=list(ExpertDomain), rationale="单 Agent：一个调查员覆盖所有领域"
            ),
            rounds=1,
            reports=reports,
            required_domains=required,
            covered_domains=covered,
            coverage=round(len(covered) / len(required), 3) if required else 1.0,
            converged_reason="coverage_met" if len(covered) == len(required) else "max_rounds",
            degraded=bool(degraded),
            degraded_reasons=degraded,
            valid_findings=len(valid),
            rejected_findings=len(rejected) + malformed,
            llm_calls=llm_calls,
            tool_calls=tool_calls,
            token_usage=tokens,
            mode=self.mode,
            model=self.model_name,
            started_at=started_at,
            duration_ms=round((perf_counter() - started) * 1000),
        )
