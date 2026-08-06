"""Phase 2 graph lifecycle, persistence, audit, JSON, and SSE orchestration."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, cast
from uuid import uuid4

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from fraud_detection.agent import ConfigurationError, UpstreamAgentError
from fraud_detection.audit import JsonlAuditWriter, WorkflowAuditWriter
from fraud_detection.config import Settings
from fraud_detection.models import RecommendedAction, RiskLevel, Transaction
from fraud_detection.phase2_graph import (
    WORKFLOW_NODES,
    FraudState,
    build_narrative_generator,
    build_phase2_graph,
)
from fraud_detection.phase2_models import (
    DecisionSource,
    InvestigationNarrative,
    PendingReviewPage,
    ReviewAction,
    ReviewDecision,
    ReviewRequest,
    RiskFactor,
    WorkflowEventName,
    WorkflowResult,
    WorkflowStatus,
    WorkflowStreamEvent,
)
from fraud_detection.repositories import FraudRepository
from fraud_detection.service import DISCLAIMER, _safe_json_value
from fraud_detection.workflow_store import WorkflowConflictError, WorkflowStore


class WorkflowRetryLimitError(WorkflowConflictError):
    pass


class Phase2ExecutionError(UpstreamAgentError):
    def __init__(self, thread_id: str, message: str) -> None:
        super().__init__(message)
        self.thread_id = thread_id


class Phase2Service:
    def __init__(self, settings: Settings, repository: FraudRepository) -> None:
        self._settings = settings
        self._repository = repository
        self._store = WorkflowStore(settings.checkpoint_db_path)
        self._workflow_audit = WorkflowAuditWriter(settings.workflow_audit_file)
        self._result_audit = JsonlAuditWriter(settings.audit_file)
        self._init_lock = asyncio.Lock()
        self._checkpointer_context: AbstractAsyncContextManager[Any] | None = None
        self._checkpointer: AsyncSqliteSaver | None = None
        self._graph: Any = None
        self._narrator: Any = None

    async def initialize(self) -> None:
        if self._graph is not None:
            return
        async with self._init_lock:
            if self._graph is not None:
                return
            path = self._settings.checkpoint_db_path
            path.parent.mkdir(parents=True, exist_ok=True)
            await self._store.setup()
            self._narrator = build_narrative_generator(self._settings)
            context = AsyncSqliteSaver.from_conn_string(str(path))
            self._checkpointer_context = cast(AbstractAsyncContextManager[Any], context)
            self._checkpointer = await self._checkpointer_context.__aenter__()
            await self._checkpointer.setup()
            self._graph = build_phase2_graph(
                self._repository,
                self._narrator,
                self._checkpointer,
            )

    async def close(self) -> None:
        if self._checkpointer_context is not None:
            await self._checkpointer_context.__aexit__(None, None, None)
            self._checkpointer_context = None
            self._checkpointer = None
            self._graph = None

    async def get(self, thread_id: str) -> WorkflowResult:
        await self.initialize()
        return await self._store.get_result(thread_id)

    async def list_pending(self, limit: int, cursor: str | None) -> PendingReviewPage:
        await self.initialize()
        bounded = min(limit, self._settings.workflow_max_page_size)
        return await self._store.list_pending(bounded, cursor)

    async def start(self, transaction: Transaction) -> WorkflowResult:
        result: WorkflowResult | None = None
        async for event in self.stream_start(transaction):
            if event.event in {"response", "review_required"}:
                result = WorkflowResult.model_validate(event.data)
        if result is None:
            raise UpstreamAgentError("Phase 2 workflow returned no result")
        return result

    async def resume(self, thread_id: str, request: ReviewRequest) -> WorkflowResult:
        result: WorkflowResult | None = None
        async for event in self.stream_resume(thread_id, request):
            if event.event == "response":
                result = WorkflowResult.model_validate(event.data)
        if result is None:
            raise UpstreamAgentError("Phase 2 review returned no final result")
        return result

    async def retry(self, thread_id: str) -> WorkflowResult:
        result: WorkflowResult | None = None
        async for event in self.stream_retry(thread_id):
            if event.event in {"response", "review_required"}:
                result = WorkflowResult.model_validate(event.data)
        if result is None:
            raise UpstreamAgentError("Phase 2 retry returned no result")
        return result

    async def stream_start(self, transaction: Transaction) -> AsyncIterator[WorkflowStreamEvent]:
        await self.initialize()
        thread_id = str(uuid4())
        await self._store.create_run(thread_id, transaction.transaction_id)
        self._workflow_audit.append(thread_id, transaction.transaction_id, "STARTED")
        state: FraudState = {
            "thread_id": thread_id,
            "transaction": transaction.model_dump(mode="json"),
            "started_at": datetime.now(UTC).isoformat(),
            "retry_count": 0,
            "workflow_status": WorkflowStatus.STARTED,
        }
        async for event in self._execute(thread_id, transaction.transaction_id, state, 0, "start"):
            yield event

    async def stream_resume(
        self, thread_id: str, request: ReviewRequest
    ) -> AsyncIterator[WorkflowStreamEvent]:
        await self.initialize()
        existing = await self._store.get_result(thread_id)
        await self._store.claim(
            thread_id,
            WorkflowStatus.PENDING_REVIEW,
            WorkflowStatus.REVIEWING,
        )
        original_score = existing.original_risk_score
        if original_score is None:
            raise WorkflowConflictError("pending workflow has no original score")
        if request.action == ReviewAction.APPROVE:
            final_action = RecommendedAction.ALLOW
        elif request.action == ReviewAction.REJECT:
            final_action = RecommendedAction.BLOCK
        else:
            assert request.final_action is not None
            final_action = request.final_action
        decision = ReviewDecision(
            action=request.action,
            reviewer_id=request.reviewer_id,
            reason=request.reason,
            original_score=original_score,
            adjusted_score=request.adjusted_score,
            final_action=final_action,
            reviewed_at=datetime.now(UTC),
        )
        await self._store.record_review(thread_id, decision)
        self._workflow_audit.append(
            thread_id,
            existing.transaction_id,
            "REVIEW_RESUMED",
            decision.model_dump(mode="json"),
        )
        command: Command[Any] = Command(resume=request.model_dump(mode="json"))
        async for event in self._execute(
            thread_id,
            existing.transaction_id,
            command,
            existing.retry_count,
            "resume",
        ):
            yield event

    async def stream_retry(self, thread_id: str) -> AsyncIterator[WorkflowStreamEvent]:
        await self.initialize()
        existing = await self._store.get_result(thread_id)
        if existing.retry_count >= self._settings.workflow_max_retries:
            raise WorkflowRetryLimitError(
                f"workflow {thread_id} reached retry limit {self._settings.workflow_max_retries}"
            )
        retry_count = await self._store.claim(
            thread_id,
            WorkflowStatus.FAILED,
            WorkflowStatus.RETRYING,
            increment_retry=True,
        )
        self._workflow_audit.append(
            thread_id,
            existing.transaction_id,
            "RETRIED",
            {"retry_count": retry_count},
        )
        async for event in self._execute(
            thread_id,
            existing.transaction_id,
            None,
            retry_count,
            "retry",
        ):
            yield event

    async def _execute(
        self,
        thread_id: str,
        transaction_id: str,
        graph_input: FraudState | Command[Any] | None,
        retry_count: int,
        operation: str,
    ) -> AsyncIterator[WorkflowStreamEvent]:
        assert self._graph is not None
        sequence = 0
        config = {"configurable": {"thread_id": thread_id}}
        timer = perf_counter()

        def make_event(event_name: WorkflowEventName, data: dict[str, Any]) -> WorkflowStreamEvent:
            nonlocal sequence
            sequence += 1
            return WorkflowStreamEvent(
                event=event_name,
                sequence=sequence,
                timestamp=datetime.now(UTC),
                thread_id=thread_id,
                transaction_id=transaction_id,
                data=cast(dict[str, Any], _safe_json_value(data)),
            )

        yield make_event(
            "workflow_start",
            {
                "operation": operation,
                "mode": self._settings.agent_mode,
                "model": self._narrator.model_name,
                "retry_count": retry_count,
            },
        )
        if operation == "resume":
            yield make_event("review_resumed", {"status": "REVIEWING"})

        try:
            async for raw in self._graph.astream_events(graph_input, config, version="v2"):
                raw_event = raw.get("event")
                raw_name = str(raw.get("name", ""))
                run_id = str(raw.get("run_id", ""))
                metadata = raw.get("metadata", {})
                node = metadata.get("langgraph_node") if isinstance(metadata, dict) else None
                event_data = raw.get("data", {})
                if not isinstance(event_data, dict):
                    event_data = {}

                if raw_event == "on_tool_start":
                    yield make_event(
                        "tool_start",
                        {"tool": raw_name, "run_id": run_id, "input": event_data.get("input")},
                    )
                elif raw_event == "on_tool_end":
                    yield make_event(
                        "tool_end",
                        {
                            "tool": raw_name,
                            "run_id": run_id,
                            "status": "success",
                            "output": event_data.get("output"),
                        },
                    )
                elif raw_event == "on_chain_start" and node in WORKFLOW_NODES:
                    yield make_event("node_start", {"node": node, "run_id": run_id})
                    self._workflow_audit.append(
                        thread_id, transaction_id, "NODE_STARTED", {"node": node}
                    )
                elif raw_event == "on_chain_end" and node in WORKFLOW_NODES:
                    yield make_event("node_end", {"node": node, "run_id": run_id})
                    self._workflow_audit.append(
                        thread_id, transaction_id, "NODE_COMPLETED", {"node": node}
                    )
                    if node == "derive_risk_factors":
                        await self._transition(
                            thread_id, transaction_id, WorkflowStatus.CONTEXT_COLLECTED
                        )
                    elif node == "calculate_score":
                        await self._transition(thread_id, transaction_id, WorkflowStatus.SCORED)
                        output = event_data.get("output")
                        score = output.get("risk_score") if isinstance(output, dict) else None
                        yield make_event("score_completed", {"risk_score": score})
                    elif node == "generate_explanation":
                        await self._transition(thread_id, transaction_id, WorkflowStatus.EXPLAINED)
                    elif node == "apply_review":
                        await self._transition(thread_id, transaction_id, WorkflowStatus.REVIEWED)

            snapshot = await self._graph.aget_state(config)
            state = cast(FraudState, snapshot.values)
            interrupts = getattr(snapshot, "interrupts", ())
            if interrupts:
                result = self._result_from_state(
                    state, WorkflowStatus.PENDING_REVIEW, retry_count=retry_count
                )
                await self._store.update_run(
                    thread_id, WorkflowStatus.PENDING_REVIEW, result=result
                )
                self._workflow_audit.append(thread_id, transaction_id, "PENDING_REVIEW")
                yield make_event("review_required", result.model_dump(mode="json"))
                yield make_event("done", {"status": "pending_review"})
                return

            result = self._result_from_state(
                state, WorkflowStatus.COMPLETED, retry_count=retry_count
            )
            await self._store.update_run(thread_id, WorkflowStatus.COMPLETED, result=result)
            if result.review is not None:
                self._workflow_audit.append(
                    thread_id,
                    transaction_id,
                    "REVIEWED",
                    result.review.model_dump(mode="json"),
                )
            self._workflow_audit.append(thread_id, transaction_id, "COMPLETED")
            self._result_audit.append(result)
            yield make_event("response", result.model_dump(mode="json"))
            yield make_event(
                "done",
                {"status": "completed", "duration_ms": round((perf_counter() - timer) * 1000)},
            )
        except (ConfigurationError, WorkflowConflictError):
            raise
        except Exception as exc:
            error_message = str(exc) or type(exc).__name__
            try:
                snapshot = await self._graph.aget_state(config)
                failed_state = cast(FraudState, snapshot.values)
            except Exception:
                failed_state = {
                    "thread_id": thread_id,
                    "transaction": {"transaction_id": transaction_id},
                    "started_at": datetime.now(UTC).isoformat(),
                }
            failed_result = self._result_from_state(
                failed_state,
                WorkflowStatus.FAILED,
                retry_count=retry_count,
                error=error_message,
            )
            await self._store.update_run(
                thread_id,
                WorkflowStatus.FAILED,
                result=failed_result,
                error=error_message,
            )
            self._workflow_audit.append(
                thread_id, transaction_id, "FAILED", {"error": error_message}
            )
            raise Phase2ExecutionError(thread_id, "Phase 2 workflow execution failed") from exc

    async def _transition(
        self, thread_id: str, transaction_id: str, status: WorkflowStatus
    ) -> None:
        await self._store.update_run(thread_id, status)
        self._workflow_audit.append(thread_id, transaction_id, status)

    def _result_from_state(
        self,
        state: FraudState,
        status: WorkflowStatus,
        *,
        retry_count: int,
        error: str | None = None,
    ) -> WorkflowResult:
        transaction_data = state.get("transaction", {})
        transaction_id = str(transaction_data.get("transaction_id", "unknown"))
        original_score = state.get("risk_score")
        original_level = (
            RiskLevel(state["risk_level"]) if state.get("risk_level") is not None else None
        )
        preliminary_action = (
            RecommendedAction(state["preliminary_action"])
            if state.get("preliminary_action") is not None
            else None
        )
        narrative = (
            InvestigationNarrative.model_validate(state["narrative"])
            if state.get("narrative")
            else None
        )
        factors = [RiskFactor.model_validate(item) for item in state.get("risk_factors", [])]
        review = (
            ReviewDecision.model_validate(state["review_decision"])
            if state.get("review_decision")
            else None
        )
        now = datetime.now(UTC)
        return WorkflowResult(
            thread_id=state.get("thread_id", ""),
            investigation_id=state.get("thread_id", ""),
            transaction_id=transaction_id,
            status=status,
            mode=self._settings.agent_mode,
            model=self._narrator.model_name,
            original_risk_score=original_score,
            original_risk_level=original_level,
            preliminary_action=preliminary_action,
            final_risk_score=state.get("final_risk_score"),
            final_risk_level=(
                RiskLevel(state["final_risk_level"])
                if state.get("final_risk_level") is not None
                else None
            ),
            final_action=(
                RecommendedAction(state["final_action"])
                if state.get("final_action") is not None
                else None
            ),
            decision_source=(
                DecisionSource(state["decision_source"])
                if state.get("decision_source") is not None
                else None
            ),
            narrative=narrative,
            risk_factors=factors,
            review=review,
            retry_count=retry_count,
            started_at=datetime.fromisoformat(state.get("started_at", now.isoformat())),
            updated_at=now,
            completed_at=(
                datetime.fromisoformat(state["completed_at"]) if state.get("completed_at") else None
            ),
            error=error,
            disclaimer=DISCLAIMER,
        )
