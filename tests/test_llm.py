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
    assert "reasoning_effort" not in model.kwargs


@pytest.mark.parametrize(
    ("provider", "message"),
    [("openai", "OPENAI_API_KEY"), ("deepseek", "DEEPSEEK_API_KEY")],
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
