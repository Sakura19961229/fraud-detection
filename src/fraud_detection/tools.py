"""LangChain tools exposing the data layer and point-in-time drill-down features."""

from datetime import UTC, datetime
from typing import Any

from langchain_core.tools import BaseTool, tool

from fraud_detection.features import SqliteFeatureStore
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


def _at(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def build_drilldown_tools(store: SqliteFeatureStore) -> list[BaseTool]:
    """Point-in-time drill-down tools; ``at`` must be the investigated transaction's time."""

    @tool
    def check_velocity(user_id: str, at: str) -> dict[str, Any]:
        """统计用户在 at 之前 1 小时、24 小时、30 天的交易笔数和金额，以及相对日常的爆发倍数。"""
        return {"found": True, "data": store.velocity(user_id, _at(at)), "message": None}

    @tool
    def check_card_testing(user_id: str, at: str) -> dict[str, Any]:
        """检查 at 之前 60 分钟内的小额线上交易（试卡迹象），返回笔数、商户数和金额。"""
        return {"found": True, "data": store.card_testing(user_id, _at(at)), "message": None}

    @tool
    def check_geo_travel(user_id: str, country: str, at: str) -> dict[str, Any]:
        """检查用户此前是否在该国家交易过，以及与上一笔交易之间是否存在不可能旅行。"""
        return {"found": True, "data": store.geo(user_id, country, _at(at)), "message": None}

    @tool
    def check_device_links(device_id: str, user_id: str, at: str) -> dict[str, Any]:
        """查询设备在 at 之前的使用情况。

        返回是否为该用户常用、被多少其他账户使用、关联多少已确认欺诈账户。
        """
        data = store.device_links(device_id, user_id, _at(at))
        return {"found": True, "data": data, "message": None}

    @tool
    def check_merchant_recent(merchant_id: str, at: str) -> dict[str, Any]:
        """查询商户在 at 之前 30 天已确认的欺诈率，以及相对全网的倍数。"""
        data = store.merchant_recent(merchant_id, _at(at))
        return {"found": True, "data": data, "message": None}

    return [
        check_velocity,
        check_card_testing,
        check_geo_travel,
        check_device_links,
        check_merchant_recent,
    ]
