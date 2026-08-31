"""Application settings loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration. Environment variables override values in .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    agent_mode: Literal["mock", "live"] = "mock"
    llm_provider: Literal["openai", "deepseek"] = "openai"
    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-5.5"
    openai_reasoning_effort: Literal["none", "low", "medium", "high", "xhigh"] = "medium"
    openai_timeout_seconds: float = Field(default=60.0, gt=0)
    openai_max_retries: int = Field(default=2, ge=0, le=10)
    deepseek_api_key: SecretStr | None = None
    deepseek_model: str = "deepseek-v4-pro"
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_timeout_seconds: float = Field(default=60.0, gt=0)
    deepseek_max_retries: int = Field(default=2, ge=0, le=10)

    log_level: str = "INFO"
    log_file: Path = Path("logs/fraud-detection.log")
    log_max_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    log_backup_count: int = Field(default=5, ge=1)
    audit_file: Path = Path("data/audit/investigations.jsonl")
    data_dir: Path = Path("data/fixtures")
    checkpoint_db_path: Path = Path("data/checkpoints/phase2.db")
    workflow_audit_file: Path = Path("data/audit/workflow-events.jsonl")
    workflow_page_size: int = Field(default=20, ge=1, le=100)
    workflow_max_page_size: int = Field(default=100, ge=1, le=500)
    workflow_max_retries: int = Field(default=3, ge=0, le=20)

    @model_validator(mode="after")
    def normalize_empty_keys(self) -> "Settings":
        for field_name in ("openai_api_key", "deepseek_api_key"):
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
