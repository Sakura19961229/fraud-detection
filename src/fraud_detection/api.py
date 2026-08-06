"""FastAPI entry point."""

import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from uuid import uuid4

from fastapi import FastAPI, HTTPException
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
from fraud_detection.repositories import JsonFraudRepository
from fraud_detection.service import InvestigationService


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or get_settings()
    setup_logging(active_settings)
    repository = JsonFraudRepository(active_settings.data_dir)
    service = InvestigationService(active_settings, repository)

    application = FastAPI(
        title="Fraud Detection PoC",
        version="0.1.0",
        description="Phase 0 + Phase 1 credit-card fraud investigation service",
    )

    @application.get("/healthz", response_model=HealthResponse)
    def health() -> HealthResponse:
        model = (
            active_settings.openai_model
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

    return application


app = create_app()
