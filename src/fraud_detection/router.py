"""Fast-path router: decide in milliseconds whether a transaction needs an LLM investigation."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from statistics import quantiles
from time import perf_counter
from typing import Any

from pydantic import BaseModel, ConfigDict

from fraud_detection.features import SqliteFeatureStore
from fraud_detection.models import Transaction
from fraud_detection.phase2_models import RiskFactor
from fraud_detection.repositories import FraudRepository
from fraud_detection.scorecard import (
    Calibration,
    collect_features,
    sample_split,
    score_snapshot,
)


class RouteLane(StrEnum):
    FAST_ALLOW = "FAST_ALLOW"
    FAST_BLOCK = "FAST_BLOCK"
    INVESTIGATE = "INVESTIGATE"


class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str
    lane: RouteLane
    score: int
    reason: str
    hard_rules: list[str]
    factors: list[RiskFactor]
    calibration_version: str
    latency_ms: float


class Router:
    def __init__(
        self,
        repository: FraudRepository,
        store: SqliteFeatureStore,
        calibration: Calibration,
    ) -> None:
        self._repository = repository
        self._store = store
        self._calibration = calibration

    @property
    def calibration(self) -> Calibration:
        return self._calibration

    def route(self, transaction: Transaction) -> RouteDecision:
        started = perf_counter()
        snapshot = collect_features(transaction, self._repository, self._store)
        result = score_snapshot(snapshot, self._calibration)
        calibration = self._calibration
        if result.hard_rules:
            lane, reason = RouteLane.FAST_BLOCK, f"命中硬规则：{', '.join(result.hard_rules)}"
        elif calibration.block_at is not None and result.score >= calibration.block_at:
            lane, reason = (
                RouteLane.FAST_BLOCK,
                f"评分 {result.score} ≥ 拦截阈值 {calibration.block_at}",
            )
        elif result.score < calibration.allow_below:
            lane, reason = (
                RouteLane.FAST_ALLOW,
                f"评分 {result.score} < 放行阈值 {calibration.allow_below}",
            )
        else:
            lane, reason = RouteLane.INVESTIGATE, f"评分 {result.score} 处于灰区，需要调查"
        return RouteDecision(
            transaction_id=transaction.transaction_id,
            lane=lane,
            score=result.score,
            reason=reason,
            hard_rules=result.hard_rules,
            factors=result.factors,
            calibration_version=calibration.version,
            latency_ms=round((perf_counter() - started) * 1000, 2),
        )


@dataclass
class RouteEvaluation:
    split: str
    calibration_version: str
    sample_frauds: int
    sample_legit: int
    lanes: dict[str, dict[str, float]]
    patterns: dict[str, dict[str, int]]
    latency_ms: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


def evaluate_routing(
    db_path: Path,
    router: Router,
    *,
    split: str = "replay",
    legit_sample: int = 20000,
    seed: int = 7,
) -> RouteEvaluation:
    """Weighted lane shares and fraud capture on a split the calibration never saw."""
    rows = sample_split(db_path, split, legit_sample, seed)
    lane_weight: dict[str, dict[str, float]] = defaultdict(lambda: {"fraud": 0.0, "legit": 0.0})
    patterns: dict[str, Counter[str]] = defaultdict(Counter)
    latencies: list[float] = []
    for transaction, is_fraud, weight, pattern in rows:
        decision = router.route(transaction)
        latencies.append(decision.latency_ms)
        label = "fraud" if is_fraud else "legit"
        lane_weight[decision.lane][label] += weight
        patterns[pattern or ("fraud_unlabeled" if is_fraud else "legit_normal")][decision.lane] += 1
    total_fraud = sum(counter["fraud"] for counter in lane_weight.values())
    total_legit = sum(counter["legit"] for counter in lane_weight.values())
    total = total_fraud + total_legit
    lanes = {
        lane.value: {
            "traffic_share": round(
                (lane_weight[lane]["fraud"] + lane_weight[lane]["legit"]) / total, 4
            ),
            "fraud_share": round(lane_weight[lane]["fraud"] / total_fraud, 4)
            if total_fraud
            else 0.0,
            "legit_share": round(lane_weight[lane]["legit"] / total_legit, 4)
            if total_legit
            else 0.0,
        }
        for lane in RouteLane
    }
    cuts = quantiles(latencies, n=100) if len(latencies) > 1 else latencies * 99
    return RouteEvaluation(
        split=split,
        calibration_version=router.calibration.version,
        sample_frauds=sum(1 for row in rows if row[1]),
        sample_legit=sum(1 for row in rows if not row[1]),
        lanes=lanes,
        patterns={name: dict(counter) for name, counter in sorted(patterns.items())},
        latency_ms={"p50": round(cuts[49], 2), "p95": round(cuts[94], 2)},
    )
