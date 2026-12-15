"""Transaction gateway: authentication, canonicalisation, idempotency and fast routing.

The gateway never calls an LLM. Retried requests with the same ``transaction_id`` and the
same content get the stored response back; the same id with different content is a conflict.
"""

import asyncio
import hashlib
import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Literal

import aiosqlite
from pydantic import BaseModel, ConfigDict

from fraud_detection.models import Transaction
from fraud_detection.router import RouteDecision, RouteLane, Router

GatewayDecision = Literal["ALLOW", "BLOCK", "PENDING_INVESTIGATION"]
LANE_DECISIONS: dict[RouteLane, GatewayDecision] = {
    RouteLane.FAST_ALLOW: "ALLOW",
    RouteLane.FAST_BLOCK: "BLOCK",
    RouteLane.INVESTIGATE: "PENDING_INVESTIGATION",
}


class GatewayResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: str
    decision: GatewayDecision
    route: RouteDecision
    received_at: datetime
    idempotent_replay: bool = False


class IdempotencyConflictError(RuntimeError):
    """Same transaction_id was already submitted with different content."""


def canonical_payload(transaction: Transaction) -> str:
    """Stable JSON so that `"120"` and `"120.00"`, or `+08:00` and UTC, hash the same."""
    data = transaction.model_dump(mode="json")
    data["amount"] = str(transaction.amount.quantize(Decimal("0.01")))
    data["occurred_at"] = transaction.occurred_at.astimezone(UTC).isoformat()
    return json.dumps(data, sort_keys=True, ensure_ascii=False)


class GatewayStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._ready = False
        self._lock = asyncio.Lock()

    async def _setup(self) -> None:
        async with self._lock:
            if self._ready:
                return
            self._path.parent.mkdir(parents=True, exist_ok=True)
            async with aiosqlite.connect(self._path) as connection:
                await connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS gateway_requests (
                        transaction_id TEXT PRIMARY KEY,
                        payload_sha256 TEXT NOT NULL,
                        response_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                await connection.commit()
            self._ready = True

    async def get(self, transaction_id: str) -> tuple[str, GatewayResponse] | None:
        await self._setup()
        async with aiosqlite.connect(self._path) as connection:
            cursor = await connection.execute(
                "SELECT payload_sha256, response_json FROM gateway_requests "
                "WHERE transaction_id = ?",
                (transaction_id,),
            )
            row = await cursor.fetchone()
        if row is None:
            return None
        return str(row[0]), GatewayResponse.model_validate_json(str(row[1]))

    async def put_if_absent(self, payload_sha256: str, response: GatewayResponse) -> bool:
        """Insert atomically; False means a concurrent request stored first."""
        await self._setup()
        async with aiosqlite.connect(self._path) as connection:
            cursor = await connection.execute(
                "INSERT OR IGNORE INTO gateway_requests VALUES (?, ?, ?, ?)",
                (
                    response.transaction_id,
                    payload_sha256,
                    response.model_dump_json(),
                    response.received_at.isoformat(),
                ),
            )
            await connection.commit()
            return cursor.rowcount == 1


class Gateway:
    def __init__(self, router: Router, store: GatewayStore) -> None:
        self._router = router
        self._store = store

    async def _replay(self, transaction_id: str, payload_sha256: str) -> GatewayResponse | None:
        existing = await self._store.get(transaction_id)
        if existing is None:
            return None
        stored_hash, stored = existing
        if stored_hash != payload_sha256:
            raise IdempotencyConflictError(
                f"transaction_id {transaction_id} 已以不同内容提交过，拒绝覆盖"
            )
        return stored.model_copy(update={"idempotent_replay": True})

    async def submit(self, transaction: Transaction) -> GatewayResponse:
        payload_sha256 = hashlib.sha256(canonical_payload(transaction).encode()).hexdigest()
        replay = await self._replay(transaction.transaction_id, payload_sha256)
        if replay is not None:
            return replay
        route = await asyncio.to_thread(self._router.route, transaction)
        response = GatewayResponse(
            transaction_id=transaction.transaction_id,
            decision=LANE_DECISIONS[route.lane],
            route=route,
            received_at=datetime.now(UTC),
        )
        if await self._store.put_if_absent(payload_sha256, response):
            return response
        replay = await self._replay(transaction.transaction_id, payload_sha256)
        assert replay is not None
        return replay
