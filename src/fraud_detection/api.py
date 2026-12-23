"""FastAPI entry point."""

import asyncio
import json
import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, NoReturn
from uuid import uuid4

from fastapi import FastAPI, Header, HTTPException, Query, Response
from fastapi.responses import StreamingResponse

from fraud_detection.agent import ConfigurationError, UpstreamAgentError
from fraud_detection.config import Settings, get_settings
from fraud_detection.decision import (
    DecisionConflictError,
    DecisionNotFoundError,
    DecisionResult,
    DecisionService,
    OtpInput,
    PendingDecision,
    ReviewInput,
)
from fraud_detection.features import SqliteFeatureStore
from fraud_detection.gateway import (
    Gateway,
    GatewayResponse,
    GatewayStore,
    IdempotencyConflictError,
)
from fraud_detection.logging_config import setup_logging
from fraud_detection.models import (
    HealthResponse,
    InvestigationResult,
    InvestigationStreamEvent,
    Scenario,
    Transaction,
)
from fraud_detection.phase2_models import (
    PendingReviewPage,
    ReviewRequest,
    WorkflowResult,
    WorkflowStatus,
    WorkflowStreamEvent,
)
from fraud_detection.phase2_service import (
    Phase2ExecutionError,
    Phase2Service,
    WorkflowRetryLimitError,
)
from fraud_detection.repositories import SqliteFraudRepository, build_repository
from fraud_detection.router import Router
from fraud_detection.scorecard import load_calibration
from fraud_detection.service import InvestigationService
from fraud_detection.workflow_store import WorkflowConflictError, WorkflowNotFoundError

logger = logging.getLogger("fraud_detection.api")


def _build_v3(
    settings: Settings,
) -> tuple[Gateway | None, DecisionService | None, str]:
    """Gateway and decision service share one router; either may be unavailable."""
    if settings.data_backend != "sqlite":
        return None, None, "网关需要 sqlite 数据源，请在 config.json 设置 data_backend 为 sqlite"
    try:
        repository = SqliteFraudRepository(settings.fraud_db_path)
        store = SqliteFeatureStore(settings.fraud_db_path)
        router = Router(repository, store, load_calibration(settings.fraud_db_path))
    except (FileNotFoundError, LookupError) as exc:
        return None, None, str(exc)
    gateway = Gateway(router, GatewayStore(settings.checkpoint_db_path))
    try:
        decisions = DecisionService(settings, repository, store, router)
    except ConfigurationError as exc:
        # Routing still works; only the investigation of gray-zone transactions is unavailable.
        return gateway, None, f"调查服务不可用：{exc}"
    return gateway, decisions, ""


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or get_settings()
    setup_logging(active_settings)
    repository = build_repository(active_settings)
    service = InvestigationService(active_settings, repository)
    phase2_service = Phase2Service(active_settings, repository)
    gateway, decision_service, v3_error = _build_v3(active_settings)
    background: set[asyncio.Task[Any]] = set()

    async def run_decision(transaction: Transaction, accepted: DecisionResult) -> DecisionResult:
        assert decision_service is not None
        try:
            return await decision_service.execute(accepted, transaction)
        except Exception:
            logger.exception("background decision failed for %s", transaction.transaction_id)
            raise

    def require_decisions() -> DecisionService:
        if decision_service is None:
            raise HTTPException(status_code=503, detail=v3_error)
        return decision_service

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if decision_service is not None:
            # Runs interrupted by a previous crash continue from their checkpoints.
            recovery = asyncio.create_task(decision_service.recover_stuck())
            background.add(recovery)
            recovery.add_done_callback(background.discard)
        try:
            yield
        finally:
            for task in list(background):
                task.cancel()
            await asyncio.gather(*background, return_exceptions=True)
            if decision_service is not None:
                await decision_service.close()
            await phase2_service.close()

    application = FastAPI(
        title="Fraud Detection PoC",
        version="0.1.0",
        description="Credit-card fraud investigation service",
        lifespan=lifespan,
    )

    @application.get("/healthz", response_model=HealthResponse)
    def health() -> HealthResponse:
        model = (
            active_settings.live_model_name
            if active_settings.agent_mode == "live"
            else "deterministic-mock-v1"
        )
        return HealthResponse(mode=active_settings.agent_mode, model=model)

    def check_api_key(x_api_key: str | None) -> None:
        allowed = [key.get_secret_value() for key in active_settings.gateway_api_keys]
        if allowed and not any(secrets.compare_digest(x_api_key or "", key) for key in allowed):
            raise HTTPException(status_code=401, detail="缺少或错误的 X-API-Key")

    @application.post("/v3/transactions", response_model=GatewayResponse)
    async def submit_transaction(
        transaction: Transaction, x_api_key: str | None = Header(default=None)
    ) -> GatewayResponse:
        """网关入口：认证、幂等，毫秒级分流；灰区交易在后台启动多 Agent 调查。"""
        check_api_key(x_api_key)
        if gateway is None:
            raise HTTPException(status_code=503, detail=v3_error)
        try:
            response = await gateway.submit(transaction)
        except IdempotencyConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if decision_service is not None:
            # The record exists before we answer, so clients can poll immediately;
            # the investigation itself runs in the background (near-real-time segment).
            accepted, needs_run = await decision_service.accept(transaction, response.route)
            if needs_run:
                task = asyncio.create_task(run_decision(transaction, accepted))
                background.add(task)
                task.add_done_callback(background.discard)
        return response

    @application.get("/v3/investigations/{transaction_id}", response_model=DecisionResult)
    async def get_decision(
        transaction_id: str, x_api_key: str | None = Header(default=None)
    ) -> DecisionResult:
        """查询交易的决策状态：调查中、待 OTP、待人工复核或已完成。"""
        check_api_key(x_api_key)
        try:
            return await require_decisions().get(transaction_id)
        except DecisionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @application.post("/v3/investigations/{transaction_id}/otp", response_model=DecisionResult)
    async def submit_otp(
        transaction_id: str, answer: OtpInput, x_api_key: str | None = Header(default=None)
    ) -> DecisionResult:
        """提交持卡人 OTP 验证结果，从 checkpoint 恢复工作流。"""
        check_api_key(x_api_key)
        try:
            return await require_decisions().submit_otp(transaction_id, answer)
        except DecisionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DecisionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.post("/v3/investigations/{transaction_id}/review", response_model=DecisionResult)
    async def submit_review(
        transaction_id: str, answer: ReviewInput, x_api_key: str | None = Header(default=None)
    ) -> DecisionResult:
        """提交人工复核结论（APPROVE / REJECT），从 checkpoint 恢复工作流。"""
        check_api_key(x_api_key)
        try:
            return await require_decisions().submit_review(transaction_id, answer)
        except DecisionNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except DecisionConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @application.get("/v3/scenarios", response_model=list[Scenario])
    async def list_v3_scenarios() -> list[Scenario]:
        """数据集内置的 replay 演示场景（只读）。"""
        if gateway is None:
            raise HTTPException(status_code=503, detail=v3_error)
        return SqliteFraudRepository(active_settings.fraud_db_path).list_scenarios()

    @application.get("/v3/decisions", response_model=list[DecisionResult])
    async def list_v3_decisions(
        limit: int = Query(default=20, ge=1, le=100), x_api_key: str | None = Header(default=None)
    ) -> list[DecisionResult]:
        """最近更新的决策记录。"""
        check_api_key(x_api_key)
        return await require_decisions().list_recent(limit)

    @application.get("/v3/evaluations", response_model=list[str])
    async def list_evaluations() -> list[str]:
        """已有汇总结果的评估运行名。"""
        root = active_settings.eval_dir
        if not root.is_dir():
            return []
        return sorted(p.parent.name for p in root.glob("*/summary.json"))

    @application.get("/v3/evaluations/{run_name}")
    async def get_evaluation(run_name: str) -> dict[str, Any]:
        """某次评估的汇总结果（summary.json）。"""
        path = active_settings.eval_dir / run_name / "summary.json"
        if "/" in run_name or ".." in run_name or not path.is_file():
            raise HTTPException(status_code=404, detail=f"没有评估运行 {run_name}")
        result: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return result

    @application.get("/v3/reviews", response_model=list[PendingDecision])
    async def list_v3_reviews(
        limit: int = Query(default=20, ge=1, le=100), x_api_key: str | None = Header(default=None)
    ) -> list[PendingDecision]:
        """待 OTP 与待人工复核的交易队列。"""
        check_api_key(x_api_key)
        return await require_decisions().list_pending(limit)

    @application.post("/v1/investigations", response_model=InvestigationResult)
    def investigate(transaction: Transaction) -> InvestigationResult:
        try:
            return service.investigate(transaction)
        except ConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except UpstreamAgentError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @application.post("/v1/investigations/stream")
    async def stream_investigation(transaction: Transaction) -> StreamingResponse:
        try:
            runner = service.get_runner()
        except ConfigurationError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        def encode_sse(event: InvestigationStreamEvent) -> str:
            data = json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
            return f"id: {event.sequence}\nevent: {event.event}\ndata: {data}\n\n"

        async def generate() -> AsyncIterator[str]:
            last_event: InvestigationStreamEvent | None = None
            try:
                async for stream_event in service.stream_investigation(transaction, runner):
                    last_event = stream_event
                    yield encode_sse(stream_event)
            except Exception as exc:
                if isinstance(exc, UpstreamAgentError):
                    code = "UPSTREAM_AGENT_ERROR"
                    message = str(exc)
                else:
                    code = "INTERNAL_STREAM_ERROR"
                    message = "调查流执行失败"
                error_event = InvestigationStreamEvent(
                    event="error",
                    sequence=(last_event.sequence + 1) if last_event else 1,
                    timestamp=datetime.now(UTC),
                    investigation_id=(last_event.investigation_id if last_event else str(uuid4())),
                    transaction_id=transaction.transaction_id,
                    data={"code": code, "message": message},
                )
                yield encode_sse(error_event)
                done_event = error_event.model_copy(
                    update={
                        "event": "done",
                        "sequence": error_event.sequence + 1,
                        "timestamp": datetime.now(UTC),
                        "data": {"status": "failed"},
                    }
                )
                yield encode_sse(done_event)

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    def raise_phase2_http_error(exc: Exception) -> NoReturn:
        if isinstance(exc, WorkflowNotFoundError):
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if isinstance(exc, (WorkflowConflictError, WorkflowRetryLimitError)):
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if isinstance(exc, ConfigurationError):
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if isinstance(exc, Phase2ExecutionError):
            raise HTTPException(
                status_code=502,
                detail={"message": str(exc), "thread_id": exc.thread_id},
            ) from exc
        if isinstance(exc, UpstreamAgentError):
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        if isinstance(exc, ValueError):
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        raise exc

    @application.post("/v2/investigations", response_model=WorkflowResult)
    async def start_phase2(transaction: Transaction, response: Response) -> WorkflowResult:
        try:
            result = await phase2_service.start(transaction)
            if result.status == WorkflowStatus.PENDING_REVIEW:
                response.status_code = 202
            return result
        except Exception as exc:
            raise_phase2_http_error(exc)

    @application.get("/v2/investigations/{thread_id}", response_model=WorkflowResult)
    async def get_phase2(thread_id: str) -> WorkflowResult:
        try:
            return await phase2_service.get(thread_id)
        except Exception as exc:
            raise_phase2_http_error(exc)

    @application.get("/v2/reviews", response_model=PendingReviewPage)
    async def list_phase2_reviews(
        limit: int = Query(default=active_settings.workflow_page_size, ge=1),
        cursor: str | None = None,
    ) -> PendingReviewPage:
        try:
            return await phase2_service.list_pending(limit, cursor)
        except Exception as exc:
            raise_phase2_http_error(exc)

    @application.post("/v2/investigations/{thread_id}/resume", response_model=WorkflowResult)
    async def resume_phase2(thread_id: str, review: ReviewRequest) -> WorkflowResult:
        try:
            return await phase2_service.resume(thread_id, review)
        except Exception as exc:
            raise_phase2_http_error(exc)

    @application.post("/v2/investigations/{thread_id}/retry", response_model=WorkflowResult)
    async def retry_phase2(thread_id: str, response: Response) -> WorkflowResult:
        try:
            result = await phase2_service.retry(thread_id)
            if result.status == WorkflowStatus.PENDING_REVIEW:
                response.status_code = 202
            return result
        except Exception as exc:
            raise_phase2_http_error(exc)

    def encode_phase2_sse(event: WorkflowStreamEvent) -> str:
        data = json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
        return f"id: {event.sequence}\nevent: {event.event}\ndata: {data}\n\n"

    async def phase2_sse(
        events: AsyncIterator[WorkflowStreamEvent],
        thread_id: str,
        transaction_id: str,
    ) -> AsyncIterator[str]:
        last: WorkflowStreamEvent | None = None
        try:
            async for event in events:
                last = event
                yield encode_phase2_sse(event)
        except Exception as exc:
            code = (
                "WORKFLOW_CONFLICT"
                if isinstance(exc, WorkflowConflictError)
                else "UPSTREAM_AGENT_ERROR"
                if isinstance(exc, UpstreamAgentError)
                else "INTERNAL_STREAM_ERROR"
            )
            error = WorkflowStreamEvent(
                event="error",
                sequence=last.sequence + 1 if last else 1,
                timestamp=datetime.now(UTC),
                thread_id=last.thread_id if last else thread_id,
                transaction_id=transaction_id,
                data={"code": code, "message": str(exc)},
            )
            yield encode_phase2_sse(error)
            yield encode_phase2_sse(
                error.model_copy(
                    update={
                        "event": "done",
                        "sequence": error.sequence + 1,
                        "timestamp": datetime.now(UTC),
                        "data": {"status": "failed"},
                    }
                )
            )

    def phase2_streaming_response(events: AsyncIterator[str]) -> StreamingResponse:
        return StreamingResponse(
            events,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @application.post("/v2/investigations/stream")
    async def stream_start_phase2(transaction: Transaction) -> StreamingResponse:
        try:
            await phase2_service.initialize()
        except Exception as exc:
            raise_phase2_http_error(exc)
        return phase2_streaming_response(
            phase2_sse(
                phase2_service.stream_start(transaction),
                "pending",
                transaction.transaction_id,
            )
        )

    @application.post("/v2/investigations/{thread_id}/resume/stream")
    async def stream_resume_phase2(thread_id: str, review: ReviewRequest) -> StreamingResponse:
        try:
            existing = await phase2_service.get(thread_id)
            if existing.status != WorkflowStatus.PENDING_REVIEW:
                raise WorkflowConflictError(
                    f"workflow {thread_id} is {existing.status}, expected PENDING_REVIEW"
                )
        except Exception as exc:
            raise_phase2_http_error(exc)
        return phase2_streaming_response(
            phase2_sse(
                phase2_service.stream_resume(thread_id, review),
                thread_id,
                existing.transaction_id,
            )
        )

    @application.post("/v2/investigations/{thread_id}/retry/stream")
    async def stream_retry_phase2(thread_id: str) -> StreamingResponse:
        try:
            existing = await phase2_service.get(thread_id)
            if existing.status != WorkflowStatus.FAILED:
                raise WorkflowConflictError(
                    f"workflow {thread_id} is {existing.status}, expected FAILED"
                )
        except Exception as exc:
            raise_phase2_http_error(exc)
        return phase2_streaming_response(
            phase2_sse(
                phase2_service.stream_retry(thread_id),
                thread_id,
                existing.transaction_id,
            )
        )

    return application


app = create_app()
