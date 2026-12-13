"""Application-owned SQLite index for Phase 2 workflow queries and review audit."""

import base64
import json
from datetime import UTC, datetime
from pathlib import Path

import aiosqlite

from fraud_detection.phase2_models import (
    PendingReviewPage,
    ReviewDecision,
    WorkflowResult,
    WorkflowStatus,
)


class WorkflowNotFoundError(LookupError):
    pass


class WorkflowConflictError(RuntimeError):
    pass


class WorkflowStore:
    def __init__(self, path: Path) -> None:
        self._path = path

    async def setup(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self._path) as connection:
            await connection.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS workflow_runs (
                    thread_id TEXT PRIMARY KEY,
                    transaction_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    response_json TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_workflow_status_created
                    ON workflow_runs(status, created_at, thread_id);
                CREATE TABLE IF NOT EXISTS review_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL UNIQUE,
                    reviewer_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    original_score INTEGER NOT NULL,
                    adjusted_score INTEGER,
                    final_action TEXT NOT NULL,
                    reviewed_at TEXT NOT NULL,
                    FOREIGN KEY(thread_id) REFERENCES workflow_runs(thread_id)
                );
                -- Reserved for the feedback loop: a reviewer's decision is not ground truth;
                -- confirmed_label arrives later (e.g. chargeback) and is filled separately.
                CREATE TABLE IF NOT EXISTS feedback (
                    transaction_id TEXT PRIMARY KEY,
                    thread_id TEXT,
                    review_decision TEXT,
                    reviewer_id TEXT,
                    reviewed_at TEXT,
                    confirmed_label INTEGER,
                    label_source TEXT,
                    label_confirmed_at TEXT
                );
                -- Transactional outbox consumed by background memory workers.
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    aggregate_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    processed_at TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_events_pending
                    ON events(processed_at, id);
                """
            )
            await connection.commit()

    async def create_run(self, thread_id: str, transaction_id: str) -> None:
        now = datetime.now(UTC).isoformat()
        async with aiosqlite.connect(self._path) as connection:
            await connection.execute(
                """
                INSERT INTO workflow_runs(
                    thread_id, transaction_id, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (thread_id, transaction_id, WorkflowStatus.STARTED, now, now),
            )
            await connection.commit()

    async def update_run(
        self,
        thread_id: str,
        status: WorkflowStatus,
        *,
        result: WorkflowResult | None = None,
        error: str | None = None,
    ) -> None:
        response_json = (
            json.dumps(result.model_dump(mode="json"), ensure_ascii=False) if result else None
        )
        async with aiosqlite.connect(self._path) as connection:
            cursor = await connection.execute(
                """
                UPDATE workflow_runs
                   SET status = ?, updated_at = ?, error = ?,
                       response_json = COALESCE(?, response_json)
                 WHERE thread_id = ?
                """,
                (status, datetime.now(UTC).isoformat(), error, response_json, thread_id),
            )
            await connection.commit()
            if cursor.rowcount != 1:
                raise WorkflowNotFoundError(thread_id)

    async def claim(
        self,
        thread_id: str,
        expected: WorkflowStatus,
        new_status: WorkflowStatus,
        *,
        increment_retry: bool = False,
    ) -> int:
        retry_expression = "retry_count + 1" if increment_retry else "retry_count"
        async with aiosqlite.connect(self._path) as connection:
            cursor = await connection.execute(
                f"""
                UPDATE workflow_runs
                   SET status = ?, updated_at = ?, retry_count = {retry_expression}, error = NULL
                 WHERE thread_id = ? AND status = ?
                """,  # noqa: S608 - expression is selected from constants above
                (new_status, datetime.now(UTC).isoformat(), thread_id, expected),
            )
            await connection.commit()
            if cursor.rowcount != 1:
                existing = await self.get_status(thread_id)
                if existing is None:
                    raise WorkflowNotFoundError(thread_id)
                raise WorkflowConflictError(
                    f"workflow {thread_id} is {existing}, expected {expected}"
                )
            cursor = await connection.execute(
                "SELECT retry_count FROM workflow_runs WHERE thread_id = ?", (thread_id,)
            )
            row = await cursor.fetchone()
            return int(row[0]) if row else 0

    async def get_status(self, thread_id: str) -> WorkflowStatus | None:
        async with aiosqlite.connect(self._path) as connection:
            cursor = await connection.execute(
                "SELECT status FROM workflow_runs WHERE thread_id = ?", (thread_id,)
            )
            row = await cursor.fetchone()
        return WorkflowStatus(row[0]) if row else None

    async def get_result(self, thread_id: str) -> WorkflowResult:
        async with aiosqlite.connect(self._path) as connection:
            cursor = await connection.execute(
                "SELECT response_json FROM workflow_runs WHERE thread_id = ?", (thread_id,)
            )
            row = await cursor.fetchone()
        if row is None:
            raise WorkflowNotFoundError(thread_id)
        if not row[0]:
            raise WorkflowConflictError(f"workflow {thread_id} has no queryable snapshot")
        return WorkflowResult.model_validate_json(row[0])

    async def record_review(self, thread_id: str, decision: ReviewDecision) -> None:
        async with aiosqlite.connect(self._path) as connection:
            await connection.execute(
                """
                INSERT INTO review_decisions(
                    thread_id, reviewer_id, action, reason, original_score,
                    adjusted_score, final_action, reviewed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    decision.reviewer_id,
                    decision.action,
                    decision.reason,
                    decision.original_score,
                    decision.adjusted_score,
                    decision.final_action,
                    decision.reviewed_at.isoformat(),
                ),
            )
            await connection.commit()

    async def list_pending(self, limit: int, cursor: str | None) -> PendingReviewPage:
        cursor_created = ""
        cursor_thread = ""
        if cursor:
            try:
                decoded = json.loads(base64.urlsafe_b64decode(cursor.encode()).decode())
                cursor_created = str(decoded["created_at"])
                cursor_thread = str(decoded["thread_id"])
            except Exception as exc:
                raise ValueError("invalid cursor") from exc

        query = """
            SELECT thread_id, created_at, response_json
              FROM workflow_runs
             WHERE status = ?
               AND (created_at > ? OR (created_at = ? AND thread_id > ?))
             ORDER BY created_at, thread_id
             LIMIT ?
        """
        async with aiosqlite.connect(self._path) as connection:
            cursor_obj = await connection.execute(
                query,
                (
                    WorkflowStatus.PENDING_REVIEW,
                    cursor_created,
                    cursor_created,
                    cursor_thread,
                    limit + 1,
                ),
            )
            rows = list(await cursor_obj.fetchall())

        page_rows = rows[:limit]
        items = [WorkflowResult.model_validate_json(row[2]) for row in page_rows]
        next_cursor = None
        if len(rows) > limit and page_rows:
            last = page_rows[-1]
            payload = json.dumps({"created_at": last[1], "thread_id": last[0]}).encode()
            next_cursor = base64.urlsafe_b64encode(payload).decode()
        return PendingReviewPage(items=items, next_cursor=next_cursor)
