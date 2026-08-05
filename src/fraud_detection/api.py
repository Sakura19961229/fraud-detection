"""FastAPI entry point."""

from fastapi import FastAPI, HTTPException

from fraud_detection.agent import ConfigurationError, UpstreamAgentError
from fraud_detection.config import Settings, get_settings
from fraud_detection.logging_config import setup_logging
from fraud_detection.models import HealthResponse, InvestigationResult, Transaction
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

    return application


app = create_app()
