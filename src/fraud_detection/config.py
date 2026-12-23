"""Application settings loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import (
    BaseSettings,
    JsonConfigSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

CONFIG_FILE = Path("config.json")


class Settings(BaseSettings):
    """Runtime configuration.

    Priority: init kwargs > environment variables > config.json > .env. Day-to-day settings
    (keys, models) live in config.json; environment variables exist so that deployments such
    as Docker Compose can override a few host-specific values (service URLs, paths).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            JsonConfigSettingsSource(settings_cls, json_file=CONFIG_FILE),
            dotenv_settings,
            file_secret_settings,
        )

    agent_mode: Literal["mock", "live"] = "mock"
    llm_provider: Literal["openai", "deepseek"] = "openai"
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-5.5"
    openai_reasoning_effort: Literal["none", "low", "medium", "high", "xhigh"] = "medium"
    openai_timeout_seconds: float = Field(default=60.0, gt=0)
    openai_max_retries: int = Field(default=2, ge=0, le=10)
    deepseek_api_key: SecretStr | None = None
    deepseek_model: str = "deepseek-flash"
    deepseek_base_url: str = "https://api.deepseek.com"
    # DeepSeek thinking mode requires replaying reasoning_content across tool-call turns,
    # which LangChain's Chat Completions client does not do, so it is off by default.
    deepseek_thinking: Literal["enabled", "disabled"] = "disabled"
    # The API maps minimal/low -> low, medium/high/xhigh -> high, max/ultra -> max.
    deepseek_reasoning_effort: Literal[
        "minimal", "low", "medium", "high", "xhigh", "max", "ultra"
    ] = "high"
    deepseek_timeout_seconds: float = Field(default=60.0, gt=0)
    deepseek_max_retries: int = Field(default=2, ge=0, le=10)

    log_level: str = "INFO"
    log_file: Path = Path("logs/fraud-detection.log")
    log_max_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    log_backup_count: int = Field(default=5, ge=1)
    audit_file: Path = Path("data/audit/investigations.jsonl")
    data_backend: Literal["json", "sqlite"] = "json"
    data_dir: Path = Path("data/fixtures")
    fraud_db_path: Path = Path("data/fraud.db")
    checkpoint_db_path: Path = Path("data/checkpoints/phase2.db")
    workflow_audit_file: Path = Path("data/audit/workflow-events.jsonl")
    workflow_page_size: int = Field(default=20, ge=1, le=100)
    workflow_max_page_size: int = Field(default=100, ge=1, le=500)
    workflow_max_retries: int = Field(default=3, ge=0, le=20)
    eval_dir: Path = Path("data/eval")
    # Which investigator the decision workflow uses; compare both with `eval agents`.
    investigator: Literal["multi_agent", "single_agent"] = "single_agent"
    investigation_max_rounds: int = Field(default=2, ge=1, le=5)
    expert_max_tool_calls: int = Field(default=3, ge=1, le=10)
    expert_timeout_seconds: float = Field(default=45.0, gt=0)
    investigation_timeout_seconds: float = Field(default=120.0, gt=0)
    decision_allow_below: int = Field(default=40, ge=0, le=100)
    decision_otp_below: int = Field(default=70, ge=0, le=100)
    decision_decline_at: int = Field(default=85, ge=0, le=100)
    decision_min_confidence: float = Field(default=0.75, ge=0, le=1)
    critic_llm_enabled: bool = True
    # "decisive": only findings that move the fused score are reviewed (less noise, fewer tokens).
    critic_scope: Literal["decisive", "all"] = "decisive"
    # Langfuse tracing is enabled only when both keys are set.
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"
    langfuse_environment: str = "development"
    # Empty list disables gateway authentication (local development only).
    gateway_api_keys: list[SecretStr] = Field(default_factory=list)

    @model_validator(mode="after")
    def normalize_empty_keys(self) -> "Settings":
        for field_name in ("openai_api_key", "deepseek_api_key", "langfuse_secret_key"):
            value = getattr(self, field_name)
            if value is not None and not value.get_secret_value().strip():
                setattr(self, field_name, None)
        return self

    @property
    def live_model_name(self) -> str:
        return self.openai_model if self.llm_provider == "openai" else self.deepseek_model


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
