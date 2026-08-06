"""Append-only JSONL audit writer."""

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fraud_detection.models import InvestigationResult
from fraud_detection.phase2_models import WorkflowResult


class JsonlAuditWriter:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def append(self, result: InvestigationResult | WorkflowResult) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(result.model_dump(mode="json"), ensure_ascii=False)
        with self._lock, self._path.open("a", encoding="utf-8") as handle:
            handle.write(serialized + "\n")


class WorkflowAuditWriter:
    """Append-only audit stream for Phase 2 workflow transitions."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def append(
        self,
        thread_id: str,
        transaction_id: str,
        event: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "thread_id": thread_id,
            "transaction_id": transaction_id,
            "event": event,
            "data": data or {},
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, self._path.open("a", encoding="utf-8") as handle:
            handle.write(serialized + "\n")
