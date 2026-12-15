"""Build the local SQLite fraud database from the Sparkov simulated transaction dataset.

Sparkov provides users, merchants, amounts, categories, locations and fraud labels but no
device or IP-country signals. This builder keeps the Sparkov rows (minus personal names and
street addresses) and adds a seeded synthetic layer on top of them:

- devices: each user's own phone / desktop, plus a shared fraud-ring device pool;
- fraud patterns: Sparkov fraud bursts become ``stolen_card`` or ``account_takeover``;
  some takeovers are preceded by injected ``card_testing_probe`` micro-transactions;
- legitimate traps that look risky but are not fraud: ``legit_new_device``,
  ``legit_shared_device`` and ``legit_travel``.

Everything derived for tools (profiles, device links, merchant fraud rates) is computed from
the history split only, so replayed transactions never see information from their future.
"""

import csv
import hashlib
import json
import random
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

SCHEMA_VERSION = 1
DEFAULT_CUTOFF = datetime(2019, 10, 1, tzinfo=UTC)
ONLINE_CATEGORIES = frozenset({"shopping_net", "grocery_net", "misc_net"})
FOREIGN_COUNTRIES = ("GB", "DE", "BR", "IN", "MX", "PH")
TRAVEL_COUNTRIES = ("CA", "MX", "GB", "FR", "JP")
FRAUD_BURST_GAP = timedelta(hours=48)
REQUIRED_COLUMNS = frozenset(
    {
        "trans_date_trans_time",
        "merchant",
        "category",
        "amt",
        "first",
        "last",
        "gender",
        "city",
        "state",
        "zip",
        "lat",
        "long",
        "city_pop",
        "dob",
        "trans_num",
        "unix_time",
        "merch_lat",
        "merch_long",
        "is_fraud",
    }
)

SCHEMA = """
CREATE TABLE dataset_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE users (
    user_id TEXT PRIMARY KEY,
    gender TEXT,
    birth_year INTEGER,
    city TEXT,
    state TEXT,
    city_pop INTEGER,
    home_lat REAL NOT NULL,
    home_long REAL NOT NULL,
    first_seen_at TEXT NOT NULL
);
CREATE TABLE user_profiles (
    user_id TEXT PRIMARY KEY REFERENCES users(user_id),
    profile_version INTEGER NOT NULL,
    as_of TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    average_amount TEXT NOT NULL,
    amount_p95 TEXT NOT NULL,
    base_currency TEXT NOT NULL,
    usual_countries TEXT NOT NULL,
    usual_device_ids TEXT NOT NULL,
    usual_categories TEXT NOT NULL,
    txn_count INTEGER NOT NULL,
    account_age_days INTEGER NOT NULL
);
CREATE TABLE merchants (
    merchant_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    fraud_rate REAL NOT NULL,
    chargeback_count_30d INTEGER NOT NULL,
    risk_note TEXT NOT NULL,
    stats_as_of TEXT NOT NULL
);
CREATE TABLE devices (
    device_id TEXT PRIMARY KEY,
    device_type TEXT NOT NULL,
    first_seen_at TEXT NOT NULL,
    known_user_ids TEXT NOT NULL,
    risk_score REAL NOT NULL,
    compromised INTEGER NOT NULL,
    description TEXT NOT NULL,
    stats_as_of TEXT NOT NULL
);
CREATE TABLE transactions (
    transaction_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id),
    amount TEXT NOT NULL,
    currency TEXT NOT NULL,
    merchant_id TEXT NOT NULL REFERENCES merchants(merchant_id),
    category TEXT NOT NULL,
    channel TEXT NOT NULL,
    device_id TEXT NOT NULL REFERENCES devices(device_id),
    country TEXT NOT NULL,
    merchant_lat REAL NOT NULL,
    merchant_long REAL NOT NULL,
    occurred_at TEXT NOT NULL,
    split TEXT NOT NULL,
    is_fraud INTEGER NOT NULL,
    fraud_pattern TEXT,
    source TEXT NOT NULL
);
CREATE INDEX idx_txn_user_time ON transactions(user_id, occurred_at);
CREATE INDEX idx_txn_device_time ON transactions(device_id, occurred_at);
CREATE INDEX idx_txn_merchant_time ON transactions(merchant_id, occurred_at);
CREATE INDEX idx_txn_split ON transactions(split, occurred_at);
CREATE INDEX idx_txn_time ON transactions(occurred_at);
CREATE TABLE scenarios (
    name TEXT PRIMARY KEY,
    description TEXT NOT NULL,
    expected_label INTEGER NOT NULL,
    fraud_pattern TEXT,
    transaction_json TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class BuildOptions:
    source: Path
    db_path: Path
    users: int | None = 300
    seed: int = 42
    cutoff: datetime = DEFAULT_CUTOFF


@dataclass
class BuildReport:
    users: int = 0
    transactions: int = 0
    history_transactions: int = 0
    replay_transactions: int = 0
    frauds: int = 0
    devices: int = 0
    merchants: int = 0
    scenarios: int = 0
    patterns: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _User:
    user_id: str
    gender: str
    birth_year: int
    city: str
    state: str
    city_pop: int
    home_lat: float
    home_long: float


@dataclass(frozen=True)
class _Txn:
    transaction_id: str
    user_id: str
    amount: Decimal
    merchant_name: str
    category: str
    occurred_at: datetime
    merchant_lat: float
    merchant_long: float
    is_fraud: bool
    device_id: str = ""
    country: str = "US"
    fraud_pattern: str | None = None
    source: str = "sparkov"


def _identity(row: dict[str, str]) -> str:
    # Some mirrors store cc_num as a float and lose precision; the person is a stable key.
    return "|".join((row["first"], row["last"], row["dob"], row["zip"]))


def _short_hash(value: str, length: int = 10) -> str:
    return hashlib.sha1(value.encode("utf-8")).hexdigest()[:length]


def _parse_time(row: dict[str, str]) -> datetime:
    minute = datetime.strptime(row["trans_date_trans_time"], "%m/%d/%y %H:%M")
    if minute.year < 2000:  # %y maps 69-99 to the 1900s; Sparkov data is 2019-2020.
        minute = minute.replace(year=minute.year + 100)
    second = int(float(row["unix_time"])) % 60
    return minute.replace(second=second, tzinfo=UTC)


def _birth_year(dob: str) -> int:
    year = int(dob.rsplit("/", 1)[1])
    if year >= 100:
        return year
    return 2000 + year if year <= 19 else 1900 + year


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat()


def _money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _merchant_id(name: str) -> str:
    return f"m_{_short_hash(name, 8)}"


def _read_rows(source: Path) -> Iterator[dict[str, str]]:
    with source.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"source is not a Sparkov CSV, missing columns: {sorted(missing)}")
        yield from reader


def _select_identities(source: Path, users: int | None, seed: int) -> set[str]:
    identities = {_identity(row) for row in _read_rows(source)}
    if users is None or users >= len(identities):
        return identities
    ranked = sorted(identities, key=lambda key: _short_hash(f"{seed}:{key}", 16))
    return set(ranked[:users])


def _load_selected(
    source: Path, selected: set[str]
) -> tuple[dict[str, _User], dict[str, list[_Txn]]]:
    users: dict[str, _User] = {}
    txns: dict[str, list[_Txn]] = defaultdict(list)
    for row in _read_rows(source):
        key = _identity(row)
        if key not in selected:
            continue
        user_id = f"u_{_short_hash(key)}"
        if user_id not in users:
            users[user_id] = _User(
                user_id=user_id,
                gender=row["gender"],
                birth_year=_birth_year(row["dob"]),
                city=row["city"],
                state=row["state"],
                city_pop=int(row["city_pop"]),
                home_lat=float(row["lat"]),
                home_long=float(row["long"]),
            )
        txns[user_id].append(
            _Txn(
                transaction_id=f"t_{row['trans_num'][:20]}",
                user_id=user_id,
                amount=_money(Decimal(row["amt"])),
                merchant_name=row["merchant"].removeprefix("fraud_"),
                category=row["category"],
                occurred_at=_parse_time(row),
                merchant_lat=float(row["merch_lat"]),
                merchant_long=float(row["merch_long"]),
                is_fraud=row["is_fraud"] == "1",
            )
        )
    for items in txns.values():
        items.sort(key=lambda item: (item.occurred_at, item.transaction_id))
    return users, txns


def _fraud_bursts(items: list[_Txn]) -> list[list[int]]:
    bursts: list[list[int]] = []
    last_time: datetime | None = None
    for index, item in enumerate(items):
        if not item.is_fraud:
            continue
        if bursts and last_time is not None and item.occurred_at - last_time <= FRAUD_BURST_GAP:
            bursts[-1].append(index)
        else:
            bursts.append([index])
        last_time = item.occurred_at
    return bursts


@dataclass
class _SyntheticLayer:
    """Seeded device / country / pattern assignment for one dataset build."""

    seed: int
    cutoff: datetime
    user_ids: list[str]
    probe_merchants: list[tuple[str, str]]
    device_types: dict[str, str] = field(default_factory=dict)
    ring_devices: list[str] = field(default_factory=list)
    households: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        rng = random.Random(f"{self.seed}:global")
        ring_size = max(3, len(self.user_ids) // 20)
        self.ring_devices = [f"d_ring_{index:03d}" for index in range(ring_size)]
        for device_id in self.ring_devices:
            self.device_types[device_id] = rng.choice(("emulator", "desktop", "mobile"))
        household_users = [user_id for user_id in self.user_ids if rng.random() < 0.05]
        for index in range(0, len(household_users) - 1, 2):
            device_id = f"d_home_{index // 2:03d}"
            self.device_types[device_id] = "tablet"
            self.households[household_users[index]] = device_id
            self.households[household_users[index + 1]] = device_id

    def apply(self, user_id: str, items: list[_Txn]) -> list[_Txn]:
        rng = random.Random(f"{self.seed}:{user_id}")
        suffix = user_id.removeprefix("u_")
        primary = f"d_{suffix}_m"
        self.device_types[primary] = "mobile"
        desktop: str | None = None
        if rng.random() < 0.3:
            desktop = f"d_{suffix}_d"
            self.device_types[desktop] = "desktop"
        household = self.households.get(user_id)

        switch_at: datetime | None = None
        replacement = f"d_{suffix}_n"
        replay_times = [item.occurred_at for item in items if item.occurred_at >= self.cutoff]
        if replay_times and rng.random() < 0.05:
            switch_at = rng.choice(replay_times)
            self.device_types[replacement] = "mobile"

        trip: tuple[datetime, datetime, str] | None = None
        if items and rng.random() < 0.1:
            start = rng.choice(items).occurred_at
            trip = (start, start + timedelta(days=5), rng.choice(TRAVEL_COUNTRIES))

        result: list[_Txn] = []
        switched_count = 0
        for item in items:
            device = primary
            pattern: str | None = None
            country = "US"
            if switch_at is not None and item.occurred_at >= switch_at:
                device = replacement
                if switched_count < 3:
                    pattern = "legit_new_device"
                switched_count += 1
            elif item.category in ONLINE_CATEGORIES:
                if household is not None and rng.random() < 0.2:
                    device, pattern = household, "legit_shared_device"
                elif desktop is not None and rng.random() < 0.5:
                    device = desktop
            if trip is not None and trip[0] <= item.occurred_at < trip[1]:
                country, pattern = trip[2], "legit_travel"
            result.append(replace(item, device_id=device, country=country, fraud_pattern=pattern))

        for burst in _fraud_bursts(result):
            result = self._apply_fraud_burst(rng, result, burst, primary)
        result.sort(key=lambda item: (item.occurred_at, item.transaction_id))
        return result

    def _apply_fraud_burst(
        self, rng: random.Random, items: list[_Txn], burst: list[int], primary: str
    ) -> list[_Txn]:
        has_online = any(items[index].category in ONLINE_CATEGORIES for index in burst)
        takeover = rng.random() < (0.7 if has_online else 0.3)
        if not takeover:
            for index in burst:
                items[index] = replace(
                    items[index], device_id=primary, country="US", fraud_pattern="stolen_card"
                )
            return items

        if rng.random() < 0.6:
            device = rng.choice(self.ring_devices)
        else:
            # A one-off device never seen anywhere, so device intelligence cannot help.
            device = f"d_fresh_{_short_hash(items[burst[0]].transaction_id)}"
            self.device_types[device] = rng.choice(("desktop", "mobile"))
        country = rng.choice(FOREIGN_COUNTRIES) if rng.random() < 0.5 else "US"
        for index in burst:
            items[index] = replace(
                items[index], device_id=device, country=country, fraud_pattern="account_takeover"
            )
        if self.probe_merchants and rng.random() < 0.35:
            first = items[burst[0]]
            offset = timedelta()
            for probe_index in range(rng.randint(2, 4)):
                offset += timedelta(minutes=rng.randint(2, 10))
                merchant_name, category = rng.choice(self.probe_merchants)
                items.append(
                    _Txn(
                        transaction_id=(
                            f"t_syn_{_short_hash(f'{first.transaction_id}:{probe_index}', 14)}"
                        ),
                        user_id=first.user_id,
                        amount=_money(Decimal(rng.randint(50, 299)) / 100),
                        merchant_name=merchant_name,
                        category=category,
                        occurred_at=first.occurred_at - offset,
                        merchant_lat=first.merchant_lat,
                        merchant_long=first.merchant_long,
                        is_fraud=True,
                        device_id=device,
                        country=country,
                        fraud_pattern="card_testing_probe",
                        source="synthetic",
                    )
                )
        return items


def _percentile(values: list[Decimal], fraction: float) -> Decimal:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return ordered[index]


def _profile_row(
    user: _User, items: list[_Txn], cutoff: datetime, built_at: datetime
) -> tuple[object, ...] | None:
    # Profiles are built from confirmed-legitimate history only, so fraud cannot poison them.
    history = [item for item in items if item.occurred_at < cutoff and not item.is_fraud]
    if not history:
        return None
    amounts = [item.amount for item in history]
    countries = Counter(item.country for item in history)
    devices = Counter(item.device_id for item in history)
    categories = Counter(item.category for item in history)
    average = _money(sum(amounts, Decimal(0)) / len(amounts))
    return (
        user.user_id,
        1,
        _iso(cutoff),
        _iso(built_at),
        str(average),
        str(_money(_percentile(amounts, 0.95))),
        "USD",
        json.dumps(sorted(country for country, count in countries.items() if count >= 2)),
        json.dumps(sorted(device for device, count in devices.items() if count >= 3)),
        json.dumps([category for category, _ in categories.most_common(5)]),
        len(history),
        (cutoff - history[0].occurred_at).days,
    )


def _merchant_rows(all_txns: list[_Txn], cutoff: datetime) -> list[tuple[object, ...]]:
    categories: dict[str, Counter[str]] = defaultdict(Counter)
    totals: Counter[str] = Counter()
    frauds: Counter[str] = Counter()
    recent_frauds: Counter[str] = Counter()
    for item in all_txns:
        categories[item.merchant_name][item.category] += 1
        if item.occurred_at >= cutoff:
            continue
        totals[item.merchant_name] += 1
        if item.is_fraud:
            frauds[item.merchant_name] += 1
            if item.occurred_at >= cutoff - timedelta(days=30):
                recent_frauds[item.merchant_name] += 1
    rows: list[tuple[object, ...]] = []
    for name, counter in sorted(categories.items()):
        total = totals[name]
        rate = frauds[name] / total if total else 0.0
        note = (
            f"截至 {cutoff.date()}，历史 {total} 笔交易中确认欺诈 {frauds[name]} 笔。"
            if total
            else f"截至 {cutoff.date()} 没有历史交易记录。"
        )
        rows.append(
            (
                _merchant_id(name),
                name,
                counter.most_common(1)[0][0],
                round(rate, 6),
                recent_frauds[name],
                note,
                _iso(cutoff),
            )
        )
    return rows


def _device_rows(
    all_txns: list[_Txn], device_types: dict[str, str], cutoff: datetime, seed: int
) -> list[tuple[object, ...]]:
    rng = random.Random(f"{seed}:devices")
    first_seen: dict[str, datetime] = {}
    history_users: dict[str, set[str]] = defaultdict(set)
    fraud_linked: set[str] = set()
    for item in all_txns:
        if item.device_id not in first_seen or item.occurred_at < first_seen[item.device_id]:
            first_seen[item.device_id] = item.occurred_at
        if item.occurred_at < cutoff:
            history_users[item.device_id].add(item.user_id)
            if item.is_fraud and item.fraud_pattern != "stolen_card":
                fraud_linked.add(item.device_id)
    rows: list[tuple[object, ...]] = []
    for device_id in sorted(first_seen):
        device_type = device_types[device_id]
        compromised = device_id in fraud_linked
        if compromised:
            risk, description = rng.uniform(0.85, 0.99), "设备曾关联已确认的欺诈交易"
        elif device_id.startswith(("d_ring_", "d_fresh_")):
            risk, description = rng.uniform(0.35, 0.7), "外部情报显示该设备指纹存在可疑特征"
        elif device_id.endswith("_n"):
            risk, description = rng.uniform(0.3, 0.5), "近期首次出现的移动设备"
        else:
            risk, description = rng.uniform(0.02, 0.15), "长期使用的常用设备"
        rows.append(
            (
                device_id,
                device_type,
                _iso(first_seen[device_id]),
                json.dumps(sorted(history_users[device_id])),
                round(risk, 3),
                int(compromised),
                description,
                _iso(cutoff),
            )
        )
    return rows


SCENARIO_SPECS: tuple[tuple[str, str | None, str], ...] = (
    ("replay_normal", None, "常用设备、常用国家、日常金额的正常交易"),
    ("replay_stolen_card", "stolen_card", "卡片被盗刷：设备和国家正常，异常主要体现在金额与时段"),
    ("replay_account_takeover", "account_takeover", "账户被盗：陌生设备发起交易"),
    ("replay_card_testing", "card_testing_probe", "连续小额试卡交易之一"),
    ("replay_legit_new_device", "legit_new_device", "合法用户换新手机后的首批交易（误报陷阱）"),
    ("replay_legit_shared_device", "legit_shared_device", "家庭共用平板上的合法交易（误报陷阱）"),
    ("replay_legit_travel", "legit_travel", "合法用户出境旅行期间的交易（误报陷阱）"),
)


def _scenario_rows(replay: list[_Txn], profiles: dict[str, Decimal]) -> list[tuple[object, ...]]:
    rows: list[tuple[object, ...]] = []
    for name, pattern, description in SCENARIO_SPECS:
        candidates = [
            item
            for item in replay
            if item.fraud_pattern == pattern
            and item.user_id in profiles
            and (pattern is not None or not item.is_fraud)
        ]
        if pattern is None:
            candidates = [
                item
                for item in candidates
                if item.device_id.endswith("_m") and item.amount <= profiles[item.user_id] * 2
            ]
        if not candidates:
            continue
        item = candidates[0]
        transaction = {
            "transaction_id": item.transaction_id,
            "user_id": item.user_id,
            "amount": str(item.amount),
            "currency": "USD",
            "merchant_id": _merchant_id(item.merchant_name),
            "device_id": item.device_id,
            "country": item.country,
            "occurred_at": _iso(item.occurred_at),
            "merchant_category": item.category,
        }
        rows.append((name, description, int(item.is_fraud), pattern, json.dumps(transaction)))
    return rows


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_database(options: BuildOptions) -> BuildReport:
    """Build a fresh SQLite database; an existing file at ``db_path`` is replaced."""
    if options.cutoff.tzinfo is None:
        raise ValueError("cutoff must include a timezone")
    built_at = datetime.now(UTC)
    selected = _select_identities(options.source, options.users, options.seed)
    users, raw_txns = _load_selected(options.source, selected)

    merchant_categories: dict[str, str] = {}
    for items in raw_txns.values():
        for item in items:
            merchant_categories.setdefault(item.merchant_name, item.category)
    probe_merchants = sorted(
        (name, category)
        for name, category in merchant_categories.items()
        if category in ONLINE_CATEGORIES
    )
    layer = _SyntheticLayer(
        seed=options.seed,
        cutoff=options.cutoff,
        user_ids=sorted(users),
        probe_merchants=probe_merchants,
    )
    txns = {user_id: layer.apply(user_id, raw_txns[user_id]) for user_id in sorted(users)}
    all_txns = [item for user_id in sorted(txns) for item in txns[user_id]]

    profile_rows = [
        row
        for user_id in sorted(users)
        if (row := _profile_row(users[user_id], txns[user_id], options.cutoff, built_at))
    ]
    averages = {str(row[0]): Decimal(str(row[4])) for row in profile_rows}
    replay = sorted(
        (item for item in all_txns if item.occurred_at >= options.cutoff),
        key=lambda item: (item.occurred_at, item.transaction_id),
    )
    scenario_rows = _scenario_rows(replay, averages)
    merchant_rows = _merchant_rows(all_txns, options.cutoff)
    device_rows = _device_rows(all_txns, layer.device_types, options.cutoff, options.seed)

    options.db_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = options.db_path.with_suffix(options.db_path.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    connection = sqlite3.connect(temporary)
    try:
        connection.executescript(SCHEMA)
        connection.executemany(
            "INSERT INTO users VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    user.user_id,
                    user.gender,
                    user.birth_year,
                    user.city,
                    user.state,
                    user.city_pop,
                    user.home_lat,
                    user.home_long,
                    _iso(txns[user.user_id][0].occurred_at),
                )
                for user in sorted(users.values(), key=lambda item: item.user_id)
            ],
        )
        connection.executemany(
            "INSERT INTO user_profiles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            profile_rows,
        )
        connection.executemany("INSERT INTO merchants VALUES (?, ?, ?, ?, ?, ?, ?)", merchant_rows)
        connection.executemany("INSERT INTO devices VALUES (?, ?, ?, ?, ?, ?, ?, ?)", device_rows)
        connection.executemany(
            "INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    item.transaction_id,
                    item.user_id,
                    str(item.amount),
                    "USD",
                    _merchant_id(item.merchant_name),
                    item.category,
                    "online" if item.category in ONLINE_CATEGORIES else "pos",
                    item.device_id,
                    item.country,
                    item.merchant_lat,
                    item.merchant_long,
                    _iso(item.occurred_at),
                    "replay" if item.occurred_at >= options.cutoff else "history",
                    int(item.is_fraud),
                    item.fraud_pattern,
                    item.source,
                )
                for item in all_txns
            ],
        )
        connection.executemany("INSERT INTO scenarios VALUES (?, ?, ?, ?, ?)", scenario_rows)
        meta = {
            "schema_version": str(SCHEMA_VERSION),
            "source_file": options.source.name,
            "source_sha256": _file_sha256(options.source),
            "seed": str(options.seed),
            "users_requested": "all" if options.users is None else str(options.users),
            "cutoff": _iso(options.cutoff),
            "built_at": _iso(built_at),
        }
        connection.executemany("INSERT INTO dataset_meta VALUES (?, ?)", sorted(meta.items()))
        connection.commit()
    finally:
        connection.close()
    temporary.replace(options.db_path)

    patterns = Counter(item.fraud_pattern for item in all_txns if item.fraud_pattern)
    return BuildReport(
        users=len(users),
        transactions=len(all_txns),
        history_transactions=len(all_txns) - len(replay),
        replay_transactions=len(replay),
        frauds=sum(item.is_fraud for item in all_txns),
        devices=len(device_rows),
        merchants=len(merchant_rows),
        scenarios=len(scenario_rows),
        patterns=dict(sorted(patterns.items())),
    )
