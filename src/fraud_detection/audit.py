"""Append-only JSONL audit writer."""

import json
import threading
from pathlib import Path

from fraud_detection.models import InvestigationResult


class JsonlAuditWriter:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.Lock()

    def append(self, result: InvestigationResult) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        serialized = json.dumps(result.model_dump(mode="json"), ensure_ascii=False)
        with self._lock, self._path.open("a", encoding="utf-8") as handle:
            handle.write(serialized + "\n")
