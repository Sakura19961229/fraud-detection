"""Point-in-time drill-down features computed over the SQLite dataset.

Every query takes an ``at`` timestamp and only looks at transactions strictly before it, so
the same functions serve online investigation and offline calibration without leakage.

Fraud labels are not known the moment a transaction happens. A fraud only counts as
"confirmed" once ``LABEL_DELAY`` has passed (e.g. after the cardholder disputes it).
"""

import math
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

LABEL_DELAY = timedelta(days=7)
SMALL_AMOUNT = Decimal("5.00")
CARD_TESTING_WINDOW = timedelta(minutes=60)
IMPOSSIBLE_SPEED_KMH = 900.0
# Approximate country centroids (lat, long); enough for country-level travel checks.
COUNTRY_CENTROIDS: dict[str, tuple[float, float]] = {
    "US": (39.8, -98.6),
    "CA": (56.1, -106.3),
    "MX": (23.6, -102.6),
    "BR": (-14.2, -51.9),
    "GB": (55.4, -3.4),
    "FR": (46.2, 2.2),
    "DE": (51.2, 10.5),
    "IN": (20.6, 79.0),
    "PH": (12.9, 121.8),
    "JP": (36.2, 138.3),
}


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat()


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0 * math.asin(math.sqrt(h))


class SqliteFeatureStore:
    """Read-only point-in-time queries; one connection per call keeps tools thread-safe."""

    def __init__(self, db_path: Path) -> None:
        if not db_path.is_file():
            raise FileNotFoundError(
                f"数据库 {db_path} 不存在，请先运行 `uv run fraud-detection data build`"
            )
        self._uri = f"{db_path.resolve().as_uri()}?mode=ro"
        self._pinned: sqlite3.Connection | None = None
        self._network_rates: dict[str, tuple[int, int]] = {}

    def _open(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self._uri, uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def batch(self) -> Iterator[None]:
        """Reuse one connection for single-threaded batch jobs such as calibration."""
        self._pinned = self._open()
        try:
            yield
        finally:
            self._pinned.close()
            self._pinned = None

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        if self._pinned is not None:
            yield self._pinned
            return
        connection = self._open()
        try:
            yield connection
        finally:
            connection.close()

    def _network_counts(self, connection: sqlite3.Connection, at: datetime) -> tuple[int, int]:
        # The network-wide rate moves slowly, so it is computed once per calendar day.
        day = at.astimezone(UTC).date().isoformat()
        if day not in self._network_rates:
            midnight = datetime.fromisoformat(day).replace(tzinfo=UTC)
            row = connection.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(is_fraud), 0) AS f FROM transactions "
                "WHERE occurred_at >= ? AND occurred_at < ?",
                (_iso(midnight - timedelta(days=30) - LABEL_DELAY), _iso(midnight - LABEL_DELAY)),
            ).fetchone()
            self._network_rates[day] = (row["n"], row["f"])
        return self._network_rates[day]

    def velocity(self, user_id: str, at: datetime) -> dict[str, Any]:
        """Short-window activity compared with the user's own 30-day daily average."""
        windows = {"1h": timedelta(hours=1), "24h": timedelta(hours=24), "30d": timedelta(days=30)}
        result: dict[str, Any] = {}
        with self._connect() as connection:
            for name, window in windows.items():
                row = connection.execute(
                    "SELECT COUNT(*) AS n, COALESCE(SUM(CAST(amount AS REAL)), 0) AS total "
                    "FROM transactions WHERE user_id = ? AND occurred_at >= ? AND occurred_at < ?",
                    (user_id, _iso(at - window), _iso(at)),
                ).fetchone()
                result[f"count_{name}"] = row["n"]
                result[f"amount_{name}"] = round(row["total"], 2)
        daily = result["count_30d"] / 30
        result["avg_daily_count_30d"] = round(daily, 2)
        result["burst_ratio_24h"] = round(result["count_24h"] / daily, 2) if daily else None
        return result

    def card_testing(self, user_id: str, at: datetime) -> dict[str, Any]:
        """Small online probes shortly before this transaction, a classic card-testing sign."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT amount, merchant_id, occurred_at FROM transactions "
                "WHERE user_id = ? AND channel = 'online' AND occurred_at >= ? "
                "AND occurred_at < ? ORDER BY occurred_at",
                (user_id, _iso(at - CARD_TESTING_WINDOW), _iso(at)),
            ).fetchall()
        probes = [row for row in rows if Decimal(row["amount"]) < SMALL_AMOUNT]
        return {
            "window_minutes": int(CARD_TESTING_WINDOW.total_seconds() // 60),
            "small_amount_threshold": str(SMALL_AMOUNT),
            "small_online_count": len(probes),
            "distinct_merchants": len({row["merchant_id"] for row in probes}),
            "probe_amounts": [row["amount"] for row in probes],
        }

    def geo(self, user_id: str, country: str, at: datetime) -> dict[str, Any]:
        """Has the user been in this country before, and is the move from the last one feasible?"""
        with self._connect() as connection:
            seen = connection.execute(
                "SELECT COUNT(*) AS n FROM transactions "
                "WHERE user_id = ? AND country = ? AND occurred_at < ?",
                (user_id, country, _iso(at)),
            ).fetchone()["n"]
            last = connection.execute(
                "SELECT country, occurred_at FROM transactions "
                "WHERE user_id = ? AND occurred_at < ? ORDER BY occurred_at DESC LIMIT 1",
                (user_id, _iso(at)),
            ).fetchone()
        result: dict[str, Any] = {
            "country": country,
            "country_seen_before": seen > 0,
            "previous_country": None,
            "minutes_since_previous": None,
            "distance_km": None,
            "implied_speed_kmh": None,
            "impossible_travel": False,
        }
        if last is None:
            return result
        minutes = (at - datetime.fromisoformat(last["occurred_at"])).total_seconds() / 60
        result["previous_country"] = last["country"]
        result["minutes_since_previous"] = round(minutes, 1)
        origin = COUNTRY_CENTROIDS.get(last["country"])
        target = COUNTRY_CENTROIDS.get(country)
        if last["country"] != country and origin and target:
            distance = haversine_km(origin, target)
            speed = distance / max(minutes / 60, 1 / 60)
            result["distance_km"] = round(distance)
            result["implied_speed_kmh"] = round(speed)
            result["impossible_travel"] = speed > IMPOSSIBLE_SPEED_KMH
        return result

    def device_links(self, device_id: str, user_id: str, at: datetime) -> dict[str, Any]:
        """Who else has used this device, and has any of it been confirmed as fraud?"""
        confirmed_before = _iso(at - LABEL_DELAY)
        with self._connect() as connection:
            own = connection.execute(
                "SELECT COUNT(*) AS n, MIN(occurred_at) AS first_seen FROM transactions "
                "WHERE device_id = ? AND user_id = ? AND occurred_at < ?",
                (device_id, user_id, _iso(at)),
            ).fetchone()
            others = connection.execute(
                "SELECT COUNT(DISTINCT user_id) AS n FROM transactions "
                "WHERE device_id = ? AND user_id != ? AND occurred_at < ?",
                (device_id, user_id, _iso(at)),
            ).fetchone()["n"]
            # Only other accounts count: a stolen-card victim's own phone is not a fraud device.
            fraud_users = connection.execute(
                "SELECT COUNT(DISTINCT user_id) AS n FROM transactions "
                "WHERE device_id = ? AND user_id != ? AND is_fraud = 1 AND occurred_at < ?",
                (device_id, user_id, confirmed_before),
            ).fetchone()["n"]
            first_any = connection.execute(
                "SELECT MIN(occurred_at) AS first_seen FROM transactions "
                "WHERE device_id = ? AND occurred_at < ?",
                (device_id, _iso(at)),
            ).fetchone()["first_seen"]
        return {
            "device_id": device_id,
            "used_by_user_before": own["n"] > 0,
            "user_txn_count_on_device": own["n"],
            "first_seen_for_user": own["first_seen"],
            "device_age_days": (
                (at - datetime.fromisoformat(first_any)).days if first_any else None
            ),
            "other_user_count": others,
            "confirmed_fraud_user_count": fraud_users,
            "label_delay_days": LABEL_DELAY.days,
        }

    def merchant_recent(self, merchant_id: str, at: datetime) -> dict[str, Any]:
        """Confirmed fraud rate at this merchant over the last 30 days vs. the whole network."""
        window_start = _iso(at - timedelta(days=30) - LABEL_DELAY)
        confirmed_before = _iso(at - LABEL_DELAY)
        with self._connect() as connection:
            merchant = connection.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(is_fraud), 0) AS f FROM transactions "
                "WHERE merchant_id = ? AND occurred_at >= ? AND occurred_at < ?",
                (merchant_id, window_start, confirmed_before),
            ).fetchone()
            network_total, network_frauds = self._network_counts(connection, at)
        rate = merchant["f"] / merchant["n"] if merchant["n"] else None
        base = network_frauds / network_total if network_total else None
        return {
            "merchant_id": merchant_id,
            "txn_count_30d": merchant["n"],
            "confirmed_fraud_30d": merchant["f"],
            "fraud_rate_30d": round(rate, 5) if rate is not None else None,
            "network_fraud_rate_30d": round(base, 5) if base is not None else None,
            "lift_vs_network": round(rate / base, 2) if rate is not None and base else None,
            "label_delay_days": LABEL_DELAY.days,
        }
