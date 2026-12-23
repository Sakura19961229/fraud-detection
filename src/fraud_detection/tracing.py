"""Optional Langfuse tracing for the LangGraph workflows.

Tracing is off unless ``langfuse_public_key`` and ``langfuse_secret_key`` are configured in
``config.json``. The callback handler is attached only at the outermost entry point (decision
workflow, standalone investigation, evaluation); nodes, LLM calls and tool calls inside are
picked up through LangChain's run-context propagation, so one transaction is one trace.

Everything sent to Langfuse passes through the same redaction as the application logs.
"""

from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

from fraud_detection.config import Settings
from fraud_detection.service import _safe_json_value


def _mask(*, data: Any, **_: Any) -> Any:
    return _safe_json_value(data)


class Tracing:
    def __init__(self, settings: Settings, span_exporter: Any = None) -> None:
        self.enabled = bool(settings.langfuse_public_key and settings.langfuse_secret_key)
        self._client: Any = None
        self._public_key = settings.langfuse_public_key
        if not self.enabled:
            return
        from langfuse import Langfuse

        assert settings.langfuse_secret_key is not None
        self._client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            base_url=settings.langfuse_base_url,
            environment=settings.langfuse_environment,
            mask=_mask,
            span_exporter=span_exporter,
        )

    def config(
        self,
        *,
        session_id: str,
        tags: list[str],
        user_id: str | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """RunnableConfig fragment to merge into an outermost ``ainvoke`` / ``astream`` call."""
        if not self.enabled:
            return {}
        from langfuse.langchain import CallbackHandler

        handler: BaseCallbackHandler = CallbackHandler(public_key=self._public_key)
        metadata: dict[str, Any] = {"langfuse_session_id": session_id, "langfuse_tags": tags}
        if user_id:
            metadata["langfuse_user_id"] = user_id
        config: dict[str, Any] = {"callbacks": [handler], "metadata": metadata}
        if name:
            config["run_name"] = name  # becomes the trace name in Langfuse
        return config

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()
