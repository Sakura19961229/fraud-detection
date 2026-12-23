from pathlib import Path
from typing import Any, Literal

import pytest
from pydantic import SecretStr

from fraud_detection.config import Settings
from fraud_detection.llm import LlmConfigurationError, build_chat_model


class FakeChatOpenAI:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


def test_openai_provider_uses_responses_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fraud_detection.llm.ChatOpenAI", FakeChatOpenAI)
    settings = Settings(openai_api_key=SecretStr("openai-key"))
    model = build_chat_model(settings)
    assert isinstance(model, FakeChatOpenAI)
    assert model.kwargs["model"] == "gpt-5.5"
    assert model.kwargs["use_responses_api"] is True
    assert "base_url" not in model.kwargs


def test_deepseek_provider_uses_compatible_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fraud_detection.llm.ChatOpenAI", FakeChatOpenAI)
    settings = Settings(
        llm_provider="deepseek",
        deepseek_api_key=SecretStr("deepseek-key"),
        deepseek_model="deepseek-reasoner",
        deepseek_base_url="https://example.deepseek.test",
    )
    model = build_chat_model(settings)
    assert isinstance(model, FakeChatOpenAI)
    assert settings.live_model_name == "deepseek-reasoner"
    assert model.kwargs["model"] == "deepseek-reasoner"
    assert model.kwargs["base_url"] == "https://example.deepseek.test"
    assert model.kwargs["use_responses_api"] is False
    assert model.kwargs["reasoning_effort"] is None
    assert model.kwargs["extra_body"] == {"thinking": {"type": "disabled"}}


def test_deepseek_thinking_mode_passes_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fraud_detection.llm.ChatOpenAI", FakeChatOpenAI)
    settings = Settings(
        llm_provider="deepseek",
        deepseek_api_key=SecretStr("deepseek-key"),
        deepseek_thinking="enabled",
        deepseek_reasoning_effort="max",
    )
    model = build_chat_model(settings)
    assert isinstance(model, FakeChatOpenAI)
    assert model.kwargs["model"] == "deepseek-flash"
    assert model.kwargs["base_url"] == "https://api.deepseek.com"
    assert model.kwargs["reasoning_effort"] == "max"
    assert model.kwargs["extra_body"] == {"thinking": {"type": "enabled"}}


def test_config_json_overrides_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text(
        '{"llm_provider": "deepseek", "deepseek_model": "deepseek-flash",'
        ' "deepseek_base_url": "https://proxy.example.test/v1", "deepseek_api_key": "k"}',
        encoding="utf-8",
    )
    monkeypatch.setattr("fraud_detection.config.CONFIG_FILE", config_file)
    settings = Settings()
    assert settings.llm_provider == "deepseek"
    assert settings.deepseek_base_url == "https://proxy.example.test/v1"
    assert settings.deepseek_api_key is not None
    assert settings.deepseek_api_key.get_secret_value() == "k"
    assert Settings(deepseek_model="override").deepseek_model == "override"


@pytest.mark.parametrize(
    ("provider", "message"),
    [("openai", "openai_api_key"), ("deepseek", "deepseek_api_key")],
)
def test_selected_provider_requires_its_own_key(
    provider: Literal["openai", "deepseek"], message: str
) -> None:
    settings = Settings(
        llm_provider=provider,
        openai_api_key=None,
        deepseek_api_key=None,
        data_dir=Path("data/fixtures"),
    )
    with pytest.raises(LlmConfigurationError, match=message):
        build_chat_model(settings)


def test_environment_overrides_config_json(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config_file = tmp_path / "config.json"
    config_file.write_text(
        '{"langfuse_base_url": "http://localhost:3000", "deepseek_model": "deepseek-flash"}',
        encoding="utf-8",
    )
    monkeypatch.setattr("fraud_detection.config.CONFIG_FILE", config_file)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "http://langfuse-web:3000")
    settings = Settings()
    assert settings.langfuse_base_url == "http://langfuse-web:3000"
    assert settings.deepseek_model == "deepseek-flash"
