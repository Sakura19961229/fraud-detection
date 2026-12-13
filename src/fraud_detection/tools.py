"""LangChain tools exposing the Phase 0 data layer."""

from datetime import UTC, datetime
from typing import Any

from langchain_core.tools import BaseTool, tool

from fraud_detection.repositories import FraudRepository


def build_tools(repository: FraudRepository) -> list[BaseTool]:
    @tool
    def get_user_profile(user_id: str) -> dict[str, Any]:
        """查询用户消费画像，包括平均金额、常用国家、常用设备和账户年龄。"""
        record = repository.get_user_profile(user_id)
        return {
            "found": record is not None,
            "data": record.model_dump(mode="json") if record else None,
            "message": None if record else f"未找到用户 {user_id} 的画像",
        }

    @tool
    def get_recent_transactions(
        user_id: str, limit: int = 10, before: str | None = None
    ) -> dict[str, Any]:
        """查询用户最近的历史交易，用于判断金额和地理位置偏移。

        before 传入当前被调查交易的 occurred_at（ISO 8601），只返回该时间之前的交易。
        """
        bounded_limit = max(1, min(limit, 50))
        cutoff = datetime.fromisoformat(before) if before else None
        if cutoff is not None and cutoff.tzinfo is None:
            cutoff = cutoff.replace(tzinfo=UTC)
        records = repository.get_recent_transactions(user_id, bounded_limit, cutoff)
        return {
            "found": bool(records),
            "data": [record.model_dump(mode="json") for record in records],
            "message": None if records else f"未找到用户 {user_id} 的历史交易",
        }

    @tool
    def check_device(device_id: str, user_id: str) -> dict[str, Any]:
        """检查设备风险、是否受损，以及该设备是否曾属于当前用户。"""
        record = repository.get_device(device_id)
        data: dict[str, Any] | None = (
            {
                **record.model_dump(mode="json"),
                "known_for_user": user_id in record.known_user_ids,
            }
            if record is not None
            else None
        )
        return {
            "found": record is not None,
            "data": data,
            "message": None if record else f"未找到设备 {device_id} 的记录",
        }

    @tool
    def check_merchant(merchant_id: str) -> dict[str, Any]:
        """查询商户欺诈率、近 30 天拒付数量和风险说明。"""
        record = repository.get_merchant(merchant_id)
        return {
            "found": record is not None,
            "data": record.model_dump(mode="json") if record else None,
            "message": None if record else f"未找到商户 {merchant_id} 的记录",
        }

    return [get_user_profile, get_recent_transactions, check_device, check_merchant]
