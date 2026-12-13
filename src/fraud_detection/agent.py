"""Deterministic and OpenAI-backed fraud investigator implementations."""

import json
from collections.abc import AsyncIterator
from decimal import Decimal
from time import perf_counter
from typing import Any, Literal, Protocol, TypedDict

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import ToolMessage

from fraud_detection.config import Settings
from fraud_detection.llm import LlmConfigurationError, build_chat_model
from fraud_detection.models import (
    AgentAssessment,
    Evidence,
    RiskDirection,
    Severity,
    Transaction,
)
from fraud_detection.repositories import FraudRepository
from fraud_detection.tools import build_tools

TOOL_NAMES = [
    "get_user_profile",
    "get_recent_transactions",
    "check_device",
    "check_merchant",
]

SYSTEM_PROMPT = """你是一名信用卡欺诈调查员。你必须主动调用相关工具收集证据后再评估交易。
只允许引用交易输入和工具返回的事实，不得补造数据。区分风险证据、反向证据和数据缺失；
查询历史交易时必须把被调查交易的 occurred_at 作为 before 参数，避免看到未来数据。
数据不足时必须明确说明并降低结论确定性。输出中文摘要和中文证据描述，不输出隐藏思维过程。
risk_score 必须是 0 到 100 的整数。最终风险等级和动作由应用层固定规则计算，你不要生成它们。
这是 PoC 调查建议，不是真实金融决策。
"""


class ConfigurationError(RuntimeError):
    """Raised when live mode cannot be configured."""


class UpstreamAgentError(RuntimeError):
    """Raised when the upstream model call fails."""


class AssessmentRunner(Protocol):
    model_name: str

    def assess(self, transaction: Transaction) -> tuple[AgentAssessment, list[str]]: ...

    def astream_assess(self, transaction: Transaction) -> AsyncIterator["AgentStreamItem"]: ...


class AgentStreamItem(TypedDict, total=False):
    """Internal normalized event emitted by an investigator implementation."""

    type: Literal["tool_start", "tool_end", "assessment"]
    tool: str
    run_id: str
    input: Any
    output: Any
    duration_ms: int
    assessment: AgentAssessment
    tools_used: list[str]


def _evidence(
    category: str,
    direction: RiskDirection,
    severity: Severity,
    description: str,
    source_tool: str,
) -> Evidence:
    return Evidence(
        category=category,
        direction=direction,
        severity=severity,
        description=description,
        source_tool=source_tool,
    )


class MockFraudInvestigator:
    """Repeatable rule-driven substitute that exercises the same Phase 0 data."""

    model_name = "deterministic-mock-v1"

    def __init__(self, repository: FraudRepository) -> None:
        self._repository = repository

    def assess(self, transaction: Transaction) -> tuple[AgentAssessment, list[str]]:
        score = 5
        evidence: list[Evidence] = []
        profile = self._repository.get_user_profile(transaction.user_id)
        history = self._repository.get_recent_transactions(
            transaction.user_id, 10, transaction.occurred_at
        )
        device = self._repository.get_device(transaction.device_id)
        merchant = self._repository.get_merchant(transaction.merchant_id)

        if profile is None:
            score += 10
            evidence.append(
                _evidence(
                    "user_profile",
                    RiskDirection.MISSING,
                    Severity.MEDIUM,
                    "缺少用户画像，无法完整判断消费偏移。",
                    "get_user_profile",
                )
            )
        else:
            ratio = transaction.amount / profile.average_amount
            if ratio >= Decimal("10"):
                score += 35
                evidence.append(
                    _evidence(
                        "amount",
                        RiskDirection.RISK,
                        Severity.HIGH,
                        f"交易金额约为用户平均金额的 {ratio:.1f} 倍。",
                        "get_user_profile",
                    )
                )
            elif ratio >= Decimal("5"):
                score += 25
                evidence.append(
                    _evidence(
                        "amount",
                        RiskDirection.RISK,
                        Severity.MEDIUM,
                        f"交易金额约为用户平均金额的 {ratio:.1f} 倍。",
                        "get_user_profile",
                    )
                )
            elif ratio >= Decimal("3"):
                score += 15
                evidence.append(
                    _evidence(
                        "amount",
                        RiskDirection.RISK,
                        Severity.LOW,
                        f"交易金额约为用户平均金额的 {ratio:.1f} 倍。",
                        "get_user_profile",
                    )
                )
            else:
                evidence.append(
                    _evidence(
                        "amount",
                        RiskDirection.MITIGATING,
                        Severity.INFO,
                        "交易金额处于用户常见消费范围。",
                        "get_user_profile",
                    )
                )

            if transaction.country not in profile.usual_countries:
                score += 20
                evidence.append(
                    _evidence(
                        "geography",
                        RiskDirection.RISK,
                        Severity.MEDIUM,
                        f"交易国家 {transaction.country} 不在用户常用国家中。",
                        "get_recent_transactions",
                    )
                )
            else:
                evidence.append(
                    _evidence(
                        "geography",
                        RiskDirection.MITIGATING,
                        Severity.INFO,
                        "交易国家与用户历史活动范围一致。",
                        "get_recent_transactions",
                    )
                )

        if not history:
            score += 5
            evidence.append(
                _evidence(
                    "history",
                    RiskDirection.MISSING,
                    Severity.LOW,
                    "缺少近期交易，历史行为证据有限。",
                    "get_recent_transactions",
                )
            )

        if device is None:
            score += 25
            evidence.append(
                _evidence(
                    "device",
                    RiskDirection.MISSING,
                    Severity.HIGH,
                    "设备没有历史记录，无法确认可信状态。",
                    "check_device",
                )
            )
        elif device.compromised:
            score += 45
            evidence.append(
                _evidence(
                    "device",
                    RiskDirection.RISK,
                    Severity.HIGH,
                    "设备已被标记为受损设备。",
                    "check_device",
                )
            )
        elif transaction.user_id not in device.known_user_ids:
            score += 25
            evidence.append(
                _evidence(
                    "device",
                    RiskDirection.RISK,
                    Severity.MEDIUM,
                    "该设备此前未与当前用户关联。",
                    "check_device",
                )
            )
        elif device.risk_score >= 0.7:
            score += 25
            evidence.append(
                _evidence(
                    "device",
                    RiskDirection.RISK,
                    Severity.HIGH,
                    f"设备风险分较高（{device.risk_score:.2f}）。",
                    "check_device",
                )
            )
        else:
            evidence.append(
                _evidence(
                    "device",
                    RiskDirection.MITIGATING,
                    Severity.INFO,
                    "设备是该用户的已知低风险设备。",
                    "check_device",
                )
            )

        if merchant is None:
            score += 10
            evidence.append(
                _evidence(
                    "merchant",
                    RiskDirection.MISSING,
                    Severity.MEDIUM,
                    "缺少商户风险记录。",
                    "check_merchant",
                )
            )
        elif merchant.fraud_rate >= 0.2:
            score += 35
            evidence.append(
                _evidence(
                    "merchant",
                    RiskDirection.RISK,
                    Severity.HIGH,
                    f"商户历史欺诈率较高（{merchant.fraud_rate:.1%}）。",
                    "check_merchant",
                )
            )
        elif merchant.fraud_rate >= 0.08:
            score += 20
            evidence.append(
                _evidence(
                    "merchant",
                    RiskDirection.RISK,
                    Severity.MEDIUM,
                    f"商户历史欺诈率偏高（{merchant.fraud_rate:.1%}）。",
                    "check_merchant",
                )
            )
        else:
            evidence.append(
                _evidence(
                    "merchant",
                    RiskDirection.MITIGATING,
                    Severity.INFO,
                    "商户历史风险较低。",
                    "check_merchant",
                )
            )

        final_score = min(100, max(0, score))
        risk_count = sum(item.direction == RiskDirection.RISK for item in evidence)
        summary = (
            f"发现 {risk_count} 项风险证据，综合风险分为 {final_score}。"
            if risk_count
            else f"未发现显著风险偏移，综合风险分为 {final_score}。"
        )
        assessment = AgentAssessment(risk_score=final_score, summary=summary, evidence=evidence)
        return assessment, TOOL_NAMES

    async def astream_assess(self, transaction: Transaction) -> AsyncIterator[AgentStreamItem]:
        calls: list[tuple[str, dict[str, Any], Any]] = [
            (
                "get_user_profile",
                {"user_id": transaction.user_id},
                self._repository.get_user_profile(transaction.user_id),
            ),
            (
                "get_recent_transactions",
                {
                    "user_id": transaction.user_id,
                    "limit": 10,
                    "before": transaction.occurred_at.isoformat(),
                },
                self._repository.get_recent_transactions(
                    transaction.user_id, 10, transaction.occurred_at
                ),
            ),
            (
                "check_device",
                {"device_id": transaction.device_id, "user_id": transaction.user_id},
                self._repository.get_device(transaction.device_id),
            ),
            (
                "check_merchant",
                {"merchant_id": transaction.merchant_id},
                self._repository.get_merchant(transaction.merchant_id),
            ),
        ]
        for index, (tool_name, tool_input, tool_output) in enumerate(calls, start=1):
            run_id = f"mock-tool-{index}"
            started = perf_counter()
            yield {
                "type": "tool_start",
                "tool": tool_name,
                "run_id": run_id,
                "input": tool_input,
            }
            yield {
                "type": "tool_end",
                "tool": tool_name,
                "run_id": run_id,
                "output": tool_output,
                "duration_ms": max(0, round((perf_counter() - started) * 1000)),
            }
        assessment, tools_used = self.assess(transaction)
        yield {"type": "assessment", "assessment": assessment, "tools_used": tools_used}


class LiveFraudInvestigator:
    """LangChain agent backed by the configured live LLM provider."""

    def __init__(self, settings: Settings, repository: FraudRepository) -> None:
        self.model_name = settings.live_model_name
        try:
            model = build_chat_model(settings)
        except LlmConfigurationError as exc:
            raise ConfigurationError(str(exc)) from exc
        self._agent = create_agent(
            model=model,
            tools=build_tools(repository),
            system_prompt=SYSTEM_PROMPT,
            response_format=(
                AgentAssessment
                if settings.llm_provider == "openai"
                else ToolStrategy(AgentAssessment)
            ),
        )

    def assess(self, transaction: Transaction) -> tuple[AgentAssessment, list[str]]:
        payload = json.dumps(transaction.model_dump(mode="json"), ensure_ascii=False)
        try:
            state = self._agent.invoke(
                {"messages": [{"role": "user", "content": f"请调查这笔交易：\n{payload}"}]}
            )
            assessment = AgentAssessment.model_validate(state["structured_response"])
            used = [
                message.name
                for message in state.get("messages", [])
                if isinstance(message, ToolMessage) and message.name
            ]
            return assessment, list(dict.fromkeys(used))
        except ConfigurationError:
            raise
        except Exception as exc:
            raise UpstreamAgentError(f"{self.model_name} Agent 调用失败") from exc

    async def astream_assess(self, transaction: Transaction) -> AsyncIterator[AgentStreamItem]:
        payload = json.dumps(transaction.model_dump(mode="json"), ensure_ascii=False)
        tools_used: list[str] = []
        tool_started_at: dict[str, float] = {}
        assessment: AgentAssessment | None = None
        try:
            async for event in self._agent.astream_events(
                {"messages": [{"role": "user", "content": f"请调查这笔交易：\n{payload}"}]},
                version="v2",
            ):
                event_type = event.get("event")
                event_name = str(event.get("name", ""))
                run_id = str(event.get("run_id", ""))
                event_data = event.get("data", {})
                if not isinstance(event_data, dict):
                    event_data = {}

                if event_type == "on_tool_start":
                    tool_started_at[run_id] = perf_counter()
                    tools_used.append(event_name)
                    yield {
                        "type": "tool_start",
                        "tool": event_name,
                        "run_id": run_id,
                        "input": event_data.get("input"),
                    }
                elif event_type == "on_tool_end":
                    started = tool_started_at.pop(run_id, perf_counter())
                    yield {
                        "type": "tool_end",
                        "tool": event_name,
                        "run_id": run_id,
                        "output": event_data.get("output"),
                        "duration_ms": max(0, round((perf_counter() - started) * 1000)),
                    }
                elif event_type == "on_chain_end" and not event.get("parent_ids"):
                    output = event_data.get("output")
                    if output is not None and hasattr(output, "value"):
                        output = output.value
                    if isinstance(output, dict) and "structured_response" in output:
                        assessment = AgentAssessment.model_validate(output["structured_response"])

            if assessment is None:
                raise UpstreamAgentError("Agent 流结束但未返回结构化响应")
            yield {
                "type": "assessment",
                "assessment": assessment,
                "tools_used": list(dict.fromkeys(tools_used)),
            }
        except ConfigurationError:
            raise
        except UpstreamAgentError:
            raise
        except Exception as exc:
            raise UpstreamAgentError(f"{self.model_name} Agent 流式调用失败") from exc


def build_investigator(settings: Settings, repository: FraudRepository) -> AssessmentRunner:
    if settings.agent_mode == "live":
        return LiveFraudInvestigator(settings, repository)
    return MockFraudInvestigator(repository)
