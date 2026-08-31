"""FastAPI entry point."""

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import NoReturn
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import StreamingResponse

from fraud_detection.agent import ConfigurationError, UpstreamAgentError
from fraud_detection.config import Settings, get_settings
from fraud_detection.logging_config import setup_logging
from fraud_detection.models import (
    HealthResponse,
    InvestigationResult,
    InvestigationStreamEvent,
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
from fraud_detection.repositories import JsonFraudRepository
from fraud_detection.service import InvestigationService
from fraud_detection.workflow_store import WorkflowConflictError, WorkflowNotFoundError


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or get_settings()
    setup_logging(active_settings)
    repository = JsonFraudRepository(active_settings.data_dir)
    service = InvestigationService(active_settings, repository)
    phase2_service = Phase2Service(active_settings, repository)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await phase2_service.close()

    application = FastAPI(
        title="Fraud Detection PoC",
        version="0.1.0",
        description="Phase 0-2 credit-card fraud investigation service",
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
