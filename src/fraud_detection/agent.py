"""Deterministic and OpenAI-backed fraud investigator implementations."""

import json
from decimal import Decimal
from typing import Protocol

from langchain.agents import create_agent
from langchain_core.messages import ToolMessage
from langchain_openai import ChatOpenAI

from fraud_detection.config import Settings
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
        history = self._repository.get_recent_transactions(transaction.user_id, 10)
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


class LiveFraudInvestigator:
    """LangChain create_agent implementation backed by OpenAI Responses API."""

    def __init__(self, settings: Settings, repository: FraudRepository) -> None:
        if settings.openai_api_key is None:
            raise ConfigurationError("live 模式需要配置 OPENAI_API_KEY")
        self.model_name = settings.openai_model
        model = ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            use_responses_api=True,
            reasoning_effort=settings.openai_reasoning_effort,
            timeout=settings.openai_timeout_seconds,
            max_retries=settings.openai_max_retries,
        )
        self._agent = create_agent(
            model=model,
            tools=build_tools(repository),
            system_prompt=SYSTEM_PROMPT,
            response_format=AgentAssessment,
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
            raise UpstreamAgentError("OpenAI Agent 调用失败") from exc


def build_investigator(settings: Settings, repository: FraudRepository) -> AssessmentRunner:
    if settings.agent_mode == "live":
        return LiveFraudInvestigator(settings, repository)
    return MockFraudInvestigator(repository)
