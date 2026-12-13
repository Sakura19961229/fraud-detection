"""Provider-aware LangChain chat model construction."""

from langchain_openai import ChatOpenAI

from fraud_detection.config import Settings


class LlmConfigurationError(RuntimeError):
    """Selected live provider is missing required configuration."""


def build_chat_model(settings: Settings) -> ChatOpenAI:
    """Build OpenAI or DeepSeek through their OpenAI-compatible APIs."""
    if settings.llm_provider == "openai":
        if settings.openai_api_key is None:
            raise LlmConfigurationError(
                "live 模式使用 openai 时需要在 config.json 中配置 openai_api_key"
            )
        return ChatOpenAI(
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            use_responses_api=True,
            reasoning_effort=settings.openai_reasoning_effort,
            timeout=settings.openai_timeout_seconds,
            max_retries=settings.openai_max_retries,
        )

    if settings.deepseek_api_key is None:
        raise LlmConfigurationError(
            "live 模式使用 deepseek 时需要在 config.json 中配置 deepseek_api_key"
        )
    thinking_enabled = settings.deepseek_thinking == "enabled"
    return ChatOpenAI(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        use_responses_api=False,
        reasoning_effort=settings.deepseek_reasoning_effort if thinking_enabled else None,
        extra_body={"thinking": {"type": settings.deepseek_thinking}},
        timeout=settings.deepseek_timeout_seconds,
        max_retries=settings.deepseek_max_retries,
    )
