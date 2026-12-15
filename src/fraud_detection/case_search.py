"""Extension point for unstructured evidence (complaints, call notes, past case files).

Not implemented on purpose: this project's evidence is structured and is better served by
precise point-in-time tools than by vector retrieval. When unstructured sources matter, an
implementation of ``CaseSearchPort`` can be exposed to experts as one more evidence tool;
its hits must carry a source locator so findings can cite them like any other evidence_ref.
"""

from datetime import datetime
from typing import Protocol

from pydantic import BaseModel, ConfigDict


class CaseHit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    locator: str
    snippet: str
    score: float


class CaseSearchPort(Protocol):
    def search(
        self, query: str, *, user_id: str, before: datetime, limit: int = 5
    ) -> list[CaseHit]:
        """Only documents created before ``before`` may be returned (no future leakage)."""
        ...


class NullCaseSearch:
    def search(
        self, query: str, *, user_id: str, before: datetime, limit: int = 5
    ) -> list[CaseHit]:
        return []
