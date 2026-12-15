"""Data-calibrated scorecard: deterministic risk factors with weights learned from history.

Each factor is a yes/no question answered from point-in-time features (e.g. "is this device
new for the user?"). Its weight comes from how much more often fraud happens when the factor
fires in the history split (lift), so the score stays explainable factor by factor:

    weight = clip(round(WEIGHT_SCALE * ln(lift)), 0, MAX_WEIGHT)
    score  = min(100, sum of fired factor weights)

Hard rules (confirmed-fraud device, compromised device intel, card testing burst) bypass the
score and always block. Calibration also chooses the routing thresholds on history.
"""

import json
import math
import random
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.features import SMALL_AMOUNT, SqliteFeatureStore
from fraud_detection.models import (
    DeviceRecord,
    RiskDirection,
    Severity,
    Transaction,
    UserProfile,
)
from fraud_detection.phase2_models import RiskFactor
from fraud_detection.repositories import FraudRepository

WEIGHT_SCALE = 10.0
MAX_WEIGHT = 40
M_ESTIMATE = 20.0
NIGHT_HOURS = frozenset({22, 23, 0, 1, 2, 3})
HARD_RULES = frozenset({"device_confirmed_fraud", "device_intel_compromised", "card_testing_burst"})


class ThresholdPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allow_below: int
    fraud_leak: float
    review_share: float


class Calibration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    created_at: datetime
    base_fraud_rate: float
    weights: dict[str, int]
    lifts: dict[str, float]
    high_risk_categories: list[str]
    allow_below: int = Field(ge=0, le=101)
    block_at: int | None = Field(default=None, ge=0, le=100)
    max_fraud_leak: float
    min_block_precision: float
    max_review_share: float
    binding_constraint: str = ""
    history_fraud_leak: float = 0.0
    history_review_share: float = 0.0
    threshold_curve: list[ThresholdPoint] = Field(default_factory=list)
    sample_frauds: int
    sample_legit: int


@dataclass(frozen=True)
class FeatureSnapshot:
    transaction: Transaction
    profile: UserProfile | None
    device: DeviceRecord | None
    velocity: dict[str, Any]
    card_testing: dict[str, Any]
    geo: dict[str, Any]
    device_links: dict[str, Any]
    merchant_recent: dict[str, Any]


def collect_features(
    transaction: Transaction, repository: FraudRepository, store: SqliteFeatureStore
) -> FeatureSnapshot:
    at = transaction.occurred_at
    return FeatureSnapshot(
        transaction=transaction,
        profile=repository.get_user_profile(transaction.user_id),
        device=repository.get_device(transaction.device_id),
        velocity=store.velocity(transaction.user_id, at),
        card_testing=store.card_testing(transaction.user_id, at),
        geo=store.geo(transaction.user_id, transaction.country, at),
        device_links=store.device_links(transaction.device_id, transaction.user_id, at),
        merchant_recent=store.merchant_recent(transaction.merchant_id, at),
    )


def _is_small_online(transaction: Transaction) -> bool:
    return transaction.amount < SMALL_AMOUNT and (transaction.merchant_category or "").endswith(
        "_net"
    )


def card_testing_count(snapshot: FeatureSnapshot) -> int:
    prior: int = snapshot.card_testing["small_online_count"]
    return prior + int(_is_small_online(snapshot.transaction))


# (fired, observed value, description) for one factor.
Check = tuple[bool, Any, str]


@dataclass(frozen=True)
class FactorSpec:
    factor_id: str
    category: str
    direction: RiskDirection
    source_tools: tuple[str, ...]
    check: Callable[[FeatureSnapshot, list[str]], Check]


def _amount_above_p95(s: FeatureSnapshot, _: list[str]) -> Check:
    p95 = s.profile.amount_p95 if s.profile else None
    fired = p95 is not None and s.transaction.amount > p95
    return (
        fired,
        {"amount": str(s.transaction.amount), "p95": str(p95)},
        (f"金额 {s.transaction.amount} 超过用户历史 95 分位 {p95}。"),
    )


def _amount_ratio_high(s: FeatureSnapshot, _: list[str]) -> Check:
    if s.profile is None:
        return False, None, ""
    ratio = s.transaction.amount / s.profile.average_amount
    return (
        ratio >= Decimal(5),
        {"ratio": f"{ratio:.1f}"},
        (f"金额约为用户平均金额的 {ratio:.1f} 倍。"),
    )


def _night_time(s: FeatureSnapshot, _: list[str]) -> Check:
    hour = s.transaction.occurred_at.astimezone(UTC).hour
    return hour in NIGHT_HOURS, {"hour_utc": hour}, f"交易发生在深夜时段（UTC {hour} 点）。"


def _high_risk_category(s: FeatureSnapshot, categories: list[str]) -> Check:
    category = s.transaction.merchant_category
    return category in categories, category, f"商户类别 {category} 历史欺诈率显著高于平均。"


def _profile_missing(s: FeatureSnapshot, _: list[str]) -> Check:
    return s.profile is None, None, "缺少用户画像，无法判断消费偏移。"


def _device_new_for_user(s: FeatureSnapshot, _: list[str]) -> Check:
    links = s.device_links
    return (
        not links["used_by_user_before"],
        {"device_age_days": links["device_age_days"]},
        ("该设备此前从未被当前用户使用过。"),
    )


def _device_shared_accounts(s: FeatureSnapshot, _: list[str]) -> Check:
    others = s.device_links["other_user_count"]
    return others >= 2, others, f"该设备此前还被另外 {others} 个账户使用。"


def _device_confirmed_fraud(s: FeatureSnapshot, _: list[str]) -> Check:
    count = s.device_links["confirmed_fraud_user_count"]
    return count >= 1, count, f"该设备关联 {count} 个已确认欺诈的账户。"


def _device_intel_compromised(s: FeatureSnapshot, _: list[str]) -> Check:
    compromised = s.device is not None and s.device.compromised
    return compromised, compromised, "设备情报库将该设备标记为已受损。"


def _country_unseen(s: FeatureSnapshot, _: list[str]) -> Check:
    seen = s.geo["country_seen_before"]
    return not seen, s.geo["country"], f"用户此前从未在 {s.geo['country']} 发生过交易。"


def _impossible_travel(s: FeatureSnapshot, _: list[str]) -> Check:
    geo = s.geo
    return (
        geo["impossible_travel"],
        {
            "previous_country": geo["previous_country"],
            "minutes_since_previous": geo["minutes_since_previous"],
            "implied_speed_kmh": geo["implied_speed_kmh"],
        },
        (
            f"{geo['minutes_since_previous']} 分钟前还在 {geo['previous_country']}，"
            f"推算移动速度约 {geo['implied_speed_kmh']} km/h，物理上不可能。"
        ),
    )


def _velocity_burst(s: FeatureSnapshot, _: list[str]) -> Check:
    velocity = s.velocity
    ratio = velocity["burst_ratio_24h"]
    fired = velocity["count_24h"] >= 5 and ratio is not None and ratio >= 3
    return (
        fired,
        {"count_24h": velocity["count_24h"], "burst_ratio_24h": ratio},
        (f"近 24 小时 {velocity['count_24h']} 笔交易，约为日常的 {ratio} 倍。"),
    )


def _card_testing_signal(s: FeatureSnapshot, _: list[str]) -> Check:
    count = card_testing_count(s)
    return count >= 2, count, f"60 分钟内出现 {count} 笔小额线上交易，疑似试卡。"


def _card_testing_burst(s: FeatureSnapshot, _: list[str]) -> Check:
    count = card_testing_count(s)
    return count >= 3, count, f"60 分钟内出现 {count} 笔小额线上交易，判定为试卡攻击。"


def _merchant_recent_fraud(s: FeatureSnapshot, _: list[str]) -> Check:
    recent = s.merchant_recent
    lift = recent["lift_vs_network"]
    fired = lift is not None and lift >= 3 and recent["confirmed_fraud_30d"] >= 2
    return (
        fired,
        {"fraud_rate_30d": recent["fraud_rate_30d"], "lift": lift},
        (f"商户近 30 天确认欺诈率是全网的 {lift} 倍。"),
    )


R, M = RiskDirection.RISK, RiskDirection.MISSING
FACTOR_SPECS: tuple[FactorSpec, ...] = (
    FactorSpec("profile_missing", "user_profile", M, ("get_user_profile",), _profile_missing),
    FactorSpec("amount_above_p95", "amount", R, ("get_user_profile",), _amount_above_p95),
    FactorSpec("amount_ratio_high", "amount", R, ("get_user_profile",), _amount_ratio_high),
    FactorSpec("night_time", "behavior", R, ("transaction",), _night_time),
    FactorSpec("high_risk_category", "merchant", R, ("transaction",), _high_risk_category),
    FactorSpec("device_new_for_user", "device", R, ("check_device_links",), _device_new_for_user),
    FactorSpec(
        "device_shared_accounts", "device", R, ("check_device_links",), _device_shared_accounts
    ),
    FactorSpec(
        "device_confirmed_fraud", "device", R, ("check_device_links",), _device_confirmed_fraud
    ),
    FactorSpec(
        "device_intel_compromised", "device", R, ("check_device",), _device_intel_compromised
    ),
    FactorSpec("country_unseen", "geography", R, ("check_geo_travel",), _country_unseen),
    FactorSpec("impossible_travel", "geography", R, ("check_geo_travel",), _impossible_travel),
    FactorSpec("velocity_burst", "behavior", R, ("check_velocity",), _velocity_burst),
    FactorSpec("card_testing_signal", "behavior", R, ("check_card_testing",), _card_testing_signal),
    FactorSpec("card_testing_burst", "behavior", R, ("check_card_testing",), _card_testing_burst),
    FactorSpec(
        "merchant_recent_fraud", "merchant", R, ("check_merchant_recent",), _merchant_recent_fraud
    ),
)


def fired_checks(
    snapshot: FeatureSnapshot, high_risk_categories: list[str]
) -> list[tuple[FactorSpec, Any, str]]:
    fired: list[tuple[FactorSpec, Any, str]] = []
    for spec in FACTOR_SPECS:
        hit, observed, description = spec.check(snapshot, high_risk_categories)
        if hit:
            fired.append((spec, observed, description))
    return fired


def _severity(weight: int, hard: bool) -> Severity:
    if hard or weight >= 25:
        return Severity.HIGH
    if weight >= 12:
        return Severity.MEDIUM
    return Severity.LOW if weight else Severity.INFO


@dataclass(frozen=True)
class ScoreResult:
    score: int
    factors: list[RiskFactor]
    hard_rules: list[str]


def score_snapshot(snapshot: FeatureSnapshot, calibration: Calibration) -> ScoreResult:
    factors: list[RiskFactor] = []
    hard: list[str] = []
    for spec, observed, description in fired_checks(snapshot, calibration.high_risk_categories):
        weight = calibration.weights.get(spec.factor_id, 0)
        is_hard = spec.factor_id in HARD_RULES
        if is_hard:
            hard.append(spec.factor_id)
        factors.append(
            RiskFactor(
                factor_id=spec.factor_id,
                category=spec.category,
                direction=spec.direction,
                severity=_severity(weight, is_hard),
                score_delta=weight,
                observed_value=observed,
                description=description,
                source_tools=list(spec.source_tools),
            )
        )
    score = min(100, sum(factor.score_delta for factor in factors))
    return ScoreResult(score=score, factors=factors, hard_rules=hard)


# ---------------------------------------------------------------------------------------
# Calibration on the history split
# ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Sample:
    snapshot: FeatureSnapshot
    is_fraud: bool
    weight: float


def _transaction_from_row(row: sqlite3.Row) -> Transaction:
    return Transaction.model_validate(
        {
            "transaction_id": row["transaction_id"],
            "user_id": row["user_id"],
            "amount": row["amount"],
            "currency": row["currency"],
            "merchant_id": row["merchant_id"],
            "device_id": row["device_id"],
            "country": row["country"],
            "occurred_at": row["occurred_at"],
            "merchant_category": row["category"],
        }
    )


def sample_split(
    db_path: Path, split: str, legit_sample: int, seed: int
) -> list[tuple[Transaction, bool, float, str | None]]:
    """Stratified sample: every fraud and every legit trap row (weight 1) plus a seeded sample
    of ordinary legit rows weighted by the inverse sampling rate."""
    connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            "SELECT * FROM transactions WHERE split = ? ORDER BY transaction_id", (split,)
        ).fetchall()
    finally:
        connection.close()
    frauds = [row for row in rows if row["is_fraud"]]
    traps = [row for row in rows if not row["is_fraud"] and row["fraud_pattern"]]
    ordinary = [row for row in rows if not row["is_fraud"] and not row["fraud_pattern"]]
    rng = random.Random(f"{seed}:{split}")
    chosen = ordinary if len(ordinary) <= legit_sample else rng.sample(ordinary, legit_sample)
    legit_weight = len(ordinary) / len(chosen) if chosen else 0.0
    return (
        [(_transaction_from_row(row), True, 1.0, row["fraud_pattern"]) for row in frauds]
        + [(_transaction_from_row(row), False, 1.0, row["fraud_pattern"]) for row in traps]
        + [(_transaction_from_row(row), False, legit_weight, None) for row in chosen]
    )


def _m_estimate_lift(fraud_hits: float, total_hits: float, base: float) -> float:
    return ((fraud_hits + M_ESTIMATE * base) / (total_hits + M_ESTIMATE)) / base


@dataclass(frozen=True)
class _Scored:
    score: int
    hard: bool
    is_fraud: bool
    weight: float


def _rates(scored: list[_Scored], allow_below: int, block_at: int | None) -> tuple[float, float]:
    """(share of fraud fast-allowed, share of traffic sent to investigation)."""
    total = sum(item.weight for item in scored)
    total_fraud = sum(item.weight for item in scored if item.is_fraud)
    leaked = investigated = 0.0
    for item in scored:
        if item.hard or (block_at is not None and item.score >= block_at):
            continue
        if item.score < allow_below:
            leaked += item.weight if item.is_fraud else 0.0
        else:
            investigated += item.weight
    return (leaked / total_fraud if total_fraud else 0.0), investigated / total


def _pick_thresholds(
    scored: list[_Scored],
    max_fraud_leak: float,
    min_block_precision: float,
    max_review_share: float,
) -> tuple[int, int | None, str, list[ThresholdPoint]]:
    block_at: int | None = None
    for threshold in range(1, 101):
        hits = [item for item in scored if not item.hard and item.score >= threshold]
        weight = sum(item.weight for item in hits)
        if weight and sum(i.weight for i in hits if i.is_fraud) / weight >= min_block_precision:
            block_at = threshold
            break
    ceiling = block_at if block_at is not None else 101

    # Safest threshold first: let at most max_fraud_leak of fraud through the fast lane.
    allow_below = 0
    for threshold in range(0, ceiling + 1):
        if _rates(scored, threshold, block_at)[0] > max_fraud_leak:
            break
        allow_below = threshold
    binding = "fraud_leak"
    # If that floods investigators, raise the threshold until the review budget fits.
    if _rates(scored, allow_below, block_at)[1] > max_review_share:
        binding = "review_budget"
        while allow_below < ceiling and _rates(scored, allow_below, block_at)[1] > max_review_share:
            allow_below += 1

    curve = []
    for threshold in range(0, ceiling + 1, 5):
        leak, review = _rates(scored, threshold, block_at)
        curve.append(
            ThresholdPoint(
                allow_below=threshold, fraud_leak=round(leak, 4), review_share=round(review, 4)
            )
        )
    return allow_below, block_at, binding, curve


def calibrate(
    db_path: Path,
    repository: FraudRepository,
    *,
    legit_sample: int = 20000,
    seed: int = 42,
    max_fraud_leak: float = 0.05,
    min_block_precision: float = 0.9,
    max_review_share: float = 0.10,
) -> Calibration:
    store = SqliteFeatureStore(db_path)
    rows = sample_split(db_path, "history", legit_sample, seed)
    with store.batch():
        samples = [
            _Sample(collect_features(txn, repository, store), fraud, weight)
            for txn, fraud, weight, _ in rows
        ]
    total = sum(sample.weight for sample in samples)
    fraud_total = sum(sample.weight for sample in samples if sample.is_fraud)
    base = fraud_total / total

    by_category: dict[str, list[float]] = {}
    for sample in samples:
        stats = by_category.setdefault(sample.snapshot.transaction.merchant_category or "", [0, 0])
        stats[0] += sample.weight * sample.is_fraud
        stats[1] += sample.weight
    high_risk_categories = sorted(
        category
        for category, (fraud, count) in by_category.items()
        if category and _m_estimate_lift(fraud, count, base) >= 2
    )

    hits: dict[str, list[float]] = {spec.factor_id: [0.0, 0.0] for spec in FACTOR_SPECS}
    for sample in samples:
        for spec, _, _ in fired_checks(sample.snapshot, high_risk_categories):
            hits[spec.factor_id][0] += sample.weight * sample.is_fraud
            hits[spec.factor_id][1] += sample.weight
    lifts = {
        factor_id: round(_m_estimate_lift(fraud, count, base), 3)
        for factor_id, (fraud, count) in hits.items()
    }
    weights = {
        factor_id: max(0, min(MAX_WEIGHT, round(WEIGHT_SCALE * math.log(lift))))
        for factor_id, lift in lifts.items()
    }

    created_at = datetime.now(UTC)
    draft = Calibration(
        version=f"scorecard-{created_at:%Y%m%d%H%M%S}",
        created_at=created_at,
        base_fraud_rate=round(base, 6),
        weights=weights,
        lifts=lifts,
        high_risk_categories=high_risk_categories,
        allow_below=0,
        max_fraud_leak=max_fraud_leak,
        min_block_precision=min_block_precision,
        max_review_share=max_review_share,
        sample_frauds=sum(sample.is_fraud for sample in samples),
        sample_legit=sum(not sample.is_fraud for sample in samples),
    )
    scored = []
    for sample in samples:
        result = score_snapshot(sample.snapshot, draft)
        scored.append(
            _Scored(result.score, bool(result.hard_rules), sample.is_fraud, sample.weight)
        )
    allow_below, block_at, binding, curve = _pick_thresholds(
        scored, max_fraud_leak, min_block_precision, max_review_share
    )
    leak, review = _rates(scored, allow_below, block_at)
    return draft.model_copy(
        update={
            "allow_below": allow_below,
            "block_at": block_at,
            "binding_constraint": binding,
            "history_fraud_leak": round(leak, 4),
            "history_review_share": round(review, 4),
            "threshold_curve": curve,
        }
    )


def save_calibration(db_path: Path, calibration: Calibration) -> None:
    connection = sqlite3.connect(db_path)
    try:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS scorecard_calibrations ("
            "version TEXT PRIMARY KEY, created_at TEXT NOT NULL, payload_json TEXT NOT NULL)"
        )
        connection.execute(
            "INSERT INTO scorecard_calibrations VALUES (?, ?, ?)",
            (
                calibration.version,
                calibration.created_at.isoformat(),
                calibration.model_dump_json(),
            ),
        )
        connection.commit()
    finally:
        connection.close()


def load_calibration(db_path: Path) -> Calibration:
    connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        row = connection.execute(
            "SELECT payload_json FROM scorecard_calibrations ORDER BY created_at DESC LIMIT 1"
        ).fetchone()
    except sqlite3.OperationalError:
        row = None
    finally:
        connection.close()
    if row is None:
        raise LookupError(
            "数据库中没有评分卡校准结果，请先运行 `uv run fraud-detection data calibrate`"
        )
    return Calibration.model_validate(json.loads(row[0]))
