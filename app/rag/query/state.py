"""State object threaded through the query pipeline stages."""

from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document


@dataclass
class QueryVariant:
    kind: str  # rewrite | stepback
    text: str


@dataclass
class Citation:
    index: int
    doc_id: str
    filename: str
    page: int | None
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "doc_id": self.doc_id,
            "filename": self.filename,
            "page": self.page,
            "snippet": self.snippet,
        }


@dataclass
class QueryState:
    raw_query: str

    # transforms
    rewritten_query: str | None = None
    stepback_query: str | None = None
    variants: list[QueryVariant] = field(default_factory=list)

    # retrieval
    candidates: list[Document] = field(default_factory=list)
    ranked: list[Document] = field(default_factory=list)

    # generation
    answer: str | None = None
    citations: list[Citation] = field(default_factory=list)

    # guardrails
    blocked: bool = False
    block_stage: str | None = None
    block_reason: str | None = None
