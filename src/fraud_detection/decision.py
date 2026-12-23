"""Phase 4: decision workflow for gray-zone transactions, with OTP / human review interrupts.

    investigate → fuse → critique → decide ─┬─ ALLOW / DECLINE ─────────────────────┐
                                            ├─ STEP_UP_OTP → otp_challenge (interrupt) ┤→ finalize
                                            └─ HUMAN_REVIEW → human_review (interrupt) ┘

The graph is checkpointed in SQLite under ``thread_id = v3:<transaction_id>``, so a pending OTP
or review survives restarts, and a FAILED run resumes from its last completed node.

Side effects stay outside the graph nodes (nodes may be replayed on resume). When a run
completes, the run record, the feedback row and an outbox event are written in one SQLite
transaction (transactional outbox) for the background memory workers to consume later.
"""

import asyncio
import json
import logging
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal, Protocol, TypedDict, cast

import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ConfigDict, Field

from fraud_detection.agent import ConfigurationError
from fraud_detection.config import Settings
from fraud_detection.critic import (
    CriticVerdict,
    LlmCritic,
    assess_materiality,
    build_llm_critic,
    decisive_findings,
    review,
)
from fraud_detection.features import SqliteFeatureStore
from fraud_detection.fusion import FusionResult, Tier, fuse, recommend
from fraud_detection.investigation import (
    InvestigationReport,
    MultiAgentInvestigator,
    SingleAgentInvestigator,
)
from fraud_detection.models import Transaction
from fraud_detection.repositories import FraudRepository
from fraud_detection.router import RouteDecision, RouteLane, Router
from fraud_detection.service import DISCLAIMER
from fraud_detection.tracing import Tracing

logger = logging.getLogger("fraud_detection.decision")


class DecisionStatus(StrEnum):
    INVESTIGATING = "INVESTIGATING"
    PENDING_OTP = "PENDING_OTP"
    PENDING_REVIEW = "PENDING_REVIEW"
    RESUMING = "RESUMING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class Outcome(StrEnum):
    APPROVED = "APPROVED"
    DECLINED = "DECLINED"


class DecisionSource(StrEnum):
    ROUTER = "ROUTER"
    INVESTIGATION = "INVESTIGATION"
    OTP = "OTP"
    HUMAN = "HUMAN"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OtpInput(StrictModel):
    passed: bool


class ReviewInput(StrictModel):
    action: Literal["APPROVE", "REJECT"]
    reviewer_id: str = Field(min_length=1, max_length=64)
    reason: str = Field(min_length=1, max_length=500)


class ReviewRecord(ReviewInput):
    reviewed_at: datetime


class DecisionResult(StrictModel):
    transaction_id: str
    user_id: str
    thread_id: str
    status: DecisionStatus
    lane: RouteLane
    route: RouteDecision
    investigation: InvestigationReport | None = None
    fusion: FusionResult | None = None
    critic: CriticVerdict | None = None
    recommended_tier: Tier | None = None
    tier_reasons: list[str] = Field(default_factory=list)
    outcome: Outcome | None = None
    decision_source: DecisionSource | None = None
    otp_passed: bool | None = None
    review: ReviewRecord | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime
    disclaimer: str = DISCLAIMER


class PendingDecision(StrictModel):
    transaction_id: str
    status: DecisionStatus
    recommended_tier: Tier | None
    final_score: int | None
    tier_reasons: list[str]
    updated_at: datetime


class DecisionNotFoundError(LookupError):
    pass


class DecisionConflictError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------
# Persistence: run index, feedback and outbox in the application SQLite database
# ---------------------------------------------------------------------------------------

FEEDBACK_COLUMNS = {
    "thread_id": "TEXT",
    "review_decision": "TEXT",
    "reviewer_id": "TEXT",
    "reviewed_at": "TEXT",
    "confirmed_label": "INTEGER",
    "label_source": "TEXT",
    "label_confirmed_at": "TEXT",
    "decision_source": "TEXT",
    "final_score": "INTEGER",
}


class DecisionStore:
    def __init__(self, path: Any) -> None:
        self._path = path

    async def setup(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self._path) as connection:
            await connection.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS decision_runs (
                    transaction_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    result_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_decision_status
                    ON decision_runs(status, updated_at);
                -- A reviewer's or OTP outcome is not ground truth; confirmed_label arrives later
                -- (e.g. chargeback) and is filled in separately.
                CREATE TABLE IF NOT EXISTS feedback (transaction_id TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    aggregate_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    processed_at TEXT,
                    attempts INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_events_pending ON events(processed_at, id);
                """
            )
            # Additive migration: databases created by earlier versions lack some columns.
            cursor = await connection.execute("PRAGMA table_info(feedback)")
            existing = {row[1] for row in await cursor.fetchall()}
            for column, column_type in FEEDBACK_COLUMNS.items():
                if column not in existing:
                    await connection.execute(
                        f"ALTER TABLE feedback ADD COLUMN {column} {column_type}"
                    )
            await connection.commit()

    async def get(self, transaction_id: str) -> DecisionResult | None:
        async with aiosqlite.connect(self._path) as connection:
            cursor = await connection.execute(
                "SELECT result_json FROM decision_runs WHERE transaction_id = ?", (transaction_id,)
            )
            row = await cursor.fetchone()
        return DecisionResult.model_validate_json(str(row[0])) if row else None

    async def insert_new(self, result: DecisionResult) -> bool:
        async with aiosqlite.connect(self._path) as connection:
            cursor = await connection.execute(
                "INSERT OR IGNORE INTO decision_runs VALUES (?, ?, ?, ?, ?, ?)",
                (
                    result.transaction_id,
                    result.thread_id,
                    result.status,
                    result.created_at.isoformat(),
                    result.updated_at.isoformat(),
                    result.model_dump_json(),
                ),
            )
            await connection.commit()
            return cursor.rowcount == 1

    async def claim(self, transaction_id: str, expected: DecisionStatus) -> bool:
        """Atomically move ``expected`` → RESUMING so concurrent resumes cannot both run."""
        async with aiosqlite.connect(self._path) as connection:
            cursor = await connection.execute(
                "UPDATE decision_runs SET status = ?, updated_at = ? "
                "WHERE transaction_id = ? AND status = ?",
                (DecisionStatus.RESUMING, datetime.now(UTC).isoformat(), transaction_id, expected),
            )
            await connection.commit()
            return cursor.rowcount == 1

    @staticmethod
    async def _update(connection: aiosqlite.Connection, result: DecisionResult) -> None:
        await connection.execute(
            "UPDATE decision_runs SET status = ?, updated_at = ?, result_json = ? "
            "WHERE transaction_id = ?",
            (
                result.status,
                result.updated_at.isoformat(),
                result.model_dump_json(),
                result.transaction_id,
            ),
        )

    async def save(self, result: DecisionResult) -> None:
        async with aiosqlite.connect(self._path) as connection:
            await self._update(connection, result)
            await connection.commit()

    async def complete(self, result: DecisionResult) -> None:
        """Run record + feedback + outbox event in a single transaction."""
        score = result.fusion.final_score if result.fusion else result.route.score
        async with aiosqlite.connect(self._path) as connection:
            await self._update(connection, result)
            await connection.execute(
                "INSERT INTO feedback (transaction_id, thread_id, review_decision, reviewer_id, "
                "reviewed_at, decision_source, final_score) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(transaction_id) DO UPDATE SET "
                "review_decision = excluded.review_decision, "
                "reviewer_id = excluded.reviewer_id, reviewed_at = excluded.reviewed_at, "
                "decision_source = excluded.decision_source, final_score = excluded.final_score",
                (
                    result.transaction_id,
                    result.thread_id,
                    result.outcome,
                    result.review.reviewer_id if result.review else None,
                    result.updated_at.isoformat(),
                    result.decision_source,
                    score,
                ),
            )
            payload = {
                "outcome": result.outcome,
                "decision_source": result.decision_source,
                "recommended_tier": result.recommended_tier,
                "final_score": score,
                "user_id": result.user_id,
            }
            await connection.execute(
                "INSERT INTO events (event_type, aggregate_id, payload_json, created_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    "decision_completed",
                    result.transaction_id,
                    json.dumps(payload, ensure_ascii=False),
                    result.updated_at.isoformat(),
                ),
            )
            await connection.commit()

    async def list_recent(self, limit: int) -> list[DecisionResult]:
        async with aiosqlite.connect(self._path) as connection:
            cursor = await connection.execute(
                "SELECT result_json FROM decision_runs ORDER BY updated_at DESC LIMIT ?", (limit,)
            )
            rows = await cursor.fetchall()
        return [DecisionResult.model_validate_json(str(row[0])) for row in rows]

    async def list_stuck(self) -> list[DecisionResult]:
        async with aiosqlite.connect(self._path) as connection:
            cursor = await connection.execute(
                "SELECT result_json FROM decision_runs WHERE status IN (?, ?)",
                (DecisionStatus.INVESTIGATING, DecisionStatus.RESUMING),
            )
            rows = await cursor.fetchall()
        return [DecisionResult.model_validate_json(str(row[0])) for row in rows]

    async def list_pending(self, limit: int) -> list[PendingDecision]:
        async with aiosqlite.connect(self._path) as connection:
            cursor = await connection.execute(
                "SELECT result_json FROM decision_runs WHERE status IN (?, ?) "
                "ORDER BY updated_at, transaction_id LIMIT ?",
                (DecisionStatus.PENDING_OTP, DecisionStatus.PENDING_REVIEW, limit),
            )
            rows = await cursor.fetchall()
        pending = []
        for row in rows:
            result = DecisionResult.model_validate_json(str(row[0]))
            pending.append(
                PendingDecision(
                    transaction_id=result.transaction_id,
                    status=result.status,
                    recommended_tier=result.recommended_tier,
                    final_score=result.fusion.final_score if result.fusion else None,
                    tier_reasons=result.tier_reasons,
                    updated_at=result.updated_at,
                )
            )
        return pending


# ---------------------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------------------


class DecisionState(TypedDict, total=False):
    # Plain JSON values only: the SQLite checkpointer refuses to load unregistered classes.
    transaction: dict[str, Any]
    route: dict[str, Any]
    report: dict[str, Any]
    fusion: dict[str, Any]
    critic: dict[str, Any]
    tier: str
    tier_reasons: list[str]
    otp_passed: bool
    review: dict[str, Any]
    outcome: str
    decision_source: str


class Investigator(Protocol):
    async def investigate(
        self, transaction: Transaction, route: RouteDecision | None = None
    ) -> InvestigationReport: ...


def build_decision_graph(
    investigator: Investigator,
    settings: Settings,
    llm_critic: LlmCritic | None,
    checkpointer: Any,
) -> Any:
    async def investigate(state: DecisionState) -> DecisionState:
        transaction = Transaction.model_validate(state["transaction"])
        route = RouteDecision.model_validate(state["route"])
        report = await investigator.investigate(transaction, route)
        return {"report": report.model_dump(mode="json")}

    async def fuse_scores(state: DecisionState) -> DecisionState:
        route = RouteDecision.model_validate(state["route"])
        report = InvestigationReport.model_validate(state["report"])
        return {"fusion": fuse(route, report).model_dump(mode="json")}

    async def critique(state: DecisionState) -> DecisionState:
        route = RouteDecision.model_validate(state["route"])
        report = InvestigationReport.model_validate(state["report"])
        fusion = FusionResult.model_validate(state["fusion"])
        focus = decisive_findings(route, report) if settings.critic_scope == "decisive" else None
        verdict = await review(report, state["transaction"], llm_critic, focus)
        verdict = assess_materiality(route, report, fusion, verdict, settings)
        return {"critic": verdict.model_dump(mode="json")}

    async def decide(state: DecisionState) -> DecisionState:
        fusion = FusionResult.model_validate(state["fusion"])
        verdict = CriticVerdict.model_validate(state["critic"])
        tier, reasons = recommend(fusion, verdict.passed, settings)
        return {"tier": tier.value, "tier_reasons": reasons}

    def route_tier(state: DecisionState) -> str:
        return {
            Tier.STEP_UP_OTP: "otp_challenge",
            Tier.HUMAN_REVIEW: "human_review",
        }.get(Tier(state["tier"]), "finalize")

    async def otp_challenge(state: DecisionState) -> DecisionState:
        answer = OtpInput.model_validate(
            interrupt({"kind": "otp", "transaction_id": state["transaction"]["transaction_id"]})
        )
        return {
            "otp_passed": answer.passed,
            "outcome": (Outcome.APPROVED if answer.passed else Outcome.DECLINED).value,
            "decision_source": DecisionSource.OTP.value,
        }

    async def human_review(state: DecisionState) -> DecisionState:
        answer = ReviewInput.model_validate(
            interrupt(
                {
                    "kind": "review",
                    "transaction_id": state["transaction"]["transaction_id"],
                    "final_score": state["fusion"]["final_score"],
                    "tier_reasons": state["tier_reasons"],
                }
            )
        )
        record = ReviewRecord(**answer.model_dump(), reviewed_at=datetime.now(UTC))
        return {
            "review": record.model_dump(mode="json"),
            "outcome": (Outcome.APPROVED if answer.action == "APPROVE" else Outcome.DECLINED).value,
            "decision_source": DecisionSource.HUMAN.value,
        }

    async def finalize(state: DecisionState) -> DecisionState:
        if "outcome" in state:
            return {}
        approved = Tier(state["tier"]) == Tier.ALLOW
        return {
            "outcome": (Outcome.APPROVED if approved else Outcome.DECLINED).value,
            "decision_source": DecisionSource.INVESTIGATION.value,
        }

    builder = StateGraph(DecisionState)
    builder.add_node("investigate", investigate)
    builder.add_node("fuse", fuse_scores)
    builder.add_node("critique", critique)
    builder.add_node("decide", decide)
    builder.add_node("otp_challenge", otp_challenge)
    builder.add_node("human_review", human_review)
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "investigate")
    builder.add_edge("investigate", "fuse")
    builder.add_edge("fuse", "critique")
    builder.add_edge("critique", "decide")
    builder.add_conditional_edges(
        "decide", route_tier, ["otp_challenge", "human_review", "finalize"]
    )
    builder.add_edge("otp_challenge", "finalize")
    builder.add_edge("human_review", "finalize")
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------------------

LANE_OUTCOMES = {RouteLane.FAST_ALLOW: Outcome.APPROVED, RouteLane.FAST_BLOCK: Outcome.DECLINED}


class DecisionService:
    def __init__(
        self,
        settings: Settings,
        repository: FraudRepository,
        store: SqliteFeatureStore,
        router: Router,
        *,
        investigator: Investigator | None = None,
        llm_critic: LlmCritic | None = None,
        tracing: Tracing | None = None,
    ) -> None:
        self._settings = settings
        self._tracing = tracing or Tracing(settings)
        self._router = router
        if investigator is None:
            investigator = (
                SingleAgentInvestigator(settings, repository, store, router)
                if settings.investigator == "single_agent"
                else MultiAgentInvestigator(settings, repository, store, router)
            )
        self._investigator = investigator
        if llm_critic is None:
            llm_critic = build_llm_critic(settings)
        self._llm_critic = llm_critic
        self._store = DecisionStore(settings.checkpoint_db_path)
        self._init_lock = asyncio.Lock()
        self._checkpointer_context: AbstractAsyncContextManager[Any] | None = None
        self._graph: Any = None

    async def initialize(self) -> None:
        if self._graph is not None:
            return
        async with self._init_lock:
            if self._graph is not None:
                return
            await self._store.setup()
            context = AsyncSqliteSaver.from_conn_string(str(self._settings.checkpoint_db_path))
            self._checkpointer_context = cast(AbstractAsyncContextManager[Any], context)
            checkpointer = await self._checkpointer_context.__aenter__()
            await checkpointer.setup()
            self._graph = build_decision_graph(
                self._investigator, self._settings, self._llm_critic, checkpointer
            )

    async def close(self) -> None:
        self._tracing.flush()
        if self._checkpointer_context is not None:
            await self._checkpointer_context.__aexit__(None, None, None)
            self._checkpointer_context = None
            self._graph = None

    @staticmethod
    def _config(thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    async def get(self, transaction_id: str) -> DecisionResult:
        await self.initialize()
        result = await self._store.get(transaction_id)
        if result is None:
            raise DecisionNotFoundError(f"没有交易 {transaction_id} 的决策记录")
        return result

    async def list_recent(self, limit: int = 20) -> list[DecisionResult]:
        await self.initialize()
        return await self._store.list_recent(limit)

    async def list_pending(self, limit: int = 20) -> list[PendingDecision]:
        await self.initialize()
        return await self._store.list_pending(limit)

    async def accept(
        self, transaction: Transaction, route: RouteDecision | None = None
    ) -> tuple[DecisionResult, bool]:
        """Register the decision synchronously; returns (record, whether the graph must run).

        Idempotent per transaction_id: an existing record is returned as is, except FAILED
        runs, which are claimed so that ``execute`` resumes them from the checkpoint.
        """
        await self.initialize()
        existing = await self._store.get(transaction.transaction_id)
        if existing is not None:
            if existing.status == DecisionStatus.FAILED and await self._store.claim(
                existing.transaction_id, DecisionStatus.FAILED
            ):
                return existing.model_copy(update={"status": DecisionStatus.RESUMING}), True
            return existing, False
        decision: RouteDecision = (
            route if route is not None else await asyncio.to_thread(self._router.route, transaction)
        )
        now = datetime.now(UTC)
        result = DecisionResult(
            transaction_id=transaction.transaction_id,
            user_id=transaction.user_id,
            thread_id=f"v3:{transaction.transaction_id}",
            status=DecisionStatus.INVESTIGATING,
            lane=decision.lane,
            route=decision,
            created_at=now,
            updated_at=now,
        )
        if decision.lane != RouteLane.INVESTIGATE:
            result = result.model_copy(
                update={
                    "status": DecisionStatus.COMPLETED,
                    "outcome": LANE_OUTCOMES[decision.lane],
                    "decision_source": DecisionSource.ROUTER,
                    "tier_reasons": [decision.reason],
                }
            )
        if not await self._store.insert_new(result):
            return await self.get(transaction.transaction_id), False
        if result.status == DecisionStatus.COMPLETED:
            await self._store.complete(result)
            return result, False
        return result, True

    async def execute(self, result: DecisionResult, transaction: Transaction) -> DecisionResult:
        """Run (or resume, for a reclaimed FAILED run) the graph for an accepted decision."""
        if result.status == DecisionStatus.RESUMING:
            return await self._run(result, None)
        graph_input: DecisionState = {
            "transaction": transaction.model_dump(mode="json"),
            "route": result.route.model_dump(mode="json"),
        }
        return await self._run(result, graph_input)

    async def decide(
        self, transaction: Transaction, route: RouteDecision | None = None
    ) -> DecisionResult:
        result, needs_run = await self.accept(transaction, route)
        return await self.execute(result, transaction) if needs_run else result

    async def recover_stuck(self) -> list[DecisionResult]:
        """Resume runs left INVESTIGATING / RESUMING by a crashed process (single worker only)."""
        await self.initialize()
        recovered: list[DecisionResult] = []
        for stuck in await self._store.list_stuck():
            snapshot = await self._graph.aget_state(self._config(stuck.thread_id))
            if not snapshot.values:
                failed = stuck.model_copy(
                    update={
                        "status": DecisionStatus.FAILED,
                        "error": "进程中断且没有 checkpoint，需要重新提交交易",
                        "updated_at": datetime.now(UTC),
                    }
                )
                await self._store.save(failed)
                recovered.append(failed)
                continue
            if stuck.status == DecisionStatus.INVESTIGATING and not await self._store.claim(
                stuck.transaction_id, DecisionStatus.INVESTIGATING
            ):
                continue
            recovered.append(await self._run(stuck, None))
        return recovered

    async def submit_otp(self, transaction_id: str, answer: OtpInput) -> DecisionResult:
        return await self._resume(transaction_id, DecisionStatus.PENDING_OTP, answer.model_dump())

    async def submit_review(self, transaction_id: str, answer: ReviewInput) -> DecisionResult:
        return await self._resume(
            transaction_id, DecisionStatus.PENDING_REVIEW, answer.model_dump()
        )

    async def _resume(
        self, transaction_id: str, expected: DecisionStatus, value: dict[str, Any]
    ) -> DecisionResult:
        current = await self.get(transaction_id)
        if not await self._store.claim(transaction_id, expected):
            raise DecisionConflictError(
                f"交易 {transaction_id} 当前状态为 {current.status}，不能提交该操作"
            )
        return await self._run(current, Command(resume=value))

    async def _run(self, result: DecisionResult, graph_input: Any) -> DecisionResult:
        config = self._config(result.thread_id)
        trace = self._tracing.config(
            session_id=result.transaction_id,
            tags=["decision"],
            user_id=result.user_id,
            name="fraud-decision",
        )
        try:
            await self._graph.ainvoke(graph_input, {**config, **trace})
            snapshot = await self._graph.aget_state(config)
        except ConfigurationError:
            raise
        except Exception as exc:  # noqa: BLE001 - recorded as FAILED, resumable later
            logger.exception("decision workflow failed for %s", result.transaction_id)
            failed = result.model_copy(
                update={
                    "status": DecisionStatus.FAILED,
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                    "updated_at": datetime.now(UTC),
                }
            )
            await self._store.save(failed)
            return failed
        merged = self._merge(result, snapshot.values)
        if snapshot.next:
            kind = snapshot.tasks[0].interrupts[0].value["kind"]
            status = DecisionStatus.PENDING_OTP if kind == "otp" else DecisionStatus.PENDING_REVIEW
            merged = merged.model_copy(update={"status": status})
            await self._store.save(merged)
        else:
            merged = merged.model_copy(update={"status": DecisionStatus.COMPLETED})
            await self._store.complete(merged)
        return merged

    @staticmethod
    def _merge(result: DecisionResult, values: dict[str, Any]) -> DecisionResult:
        update: dict[str, Any] = {"updated_at": datetime.now(UTC), "error": None}
        if "report" in values:
            update["investigation"] = InvestigationReport.model_validate(values["report"])
        if "fusion" in values:
            update["fusion"] = FusionResult.model_validate(values["fusion"])
        if "critic" in values:
            update["critic"] = CriticVerdict.model_validate(values["critic"])
        if "tier" in values:
            update["recommended_tier"] = Tier(values["tier"])
            update["tier_reasons"] = values.get("tier_reasons", [])
        if "outcome" in values:
            update["outcome"] = Outcome(values["outcome"])
            update["decision_source"] = DecisionSource(values["decision_source"])
        if "otp_passed" in values:
            update["otp_passed"] = values["otp_passed"]
        if "review" in values:
            update["review"] = ReviewRecord.model_validate(values["review"])
        return result.model_copy(update=update)
