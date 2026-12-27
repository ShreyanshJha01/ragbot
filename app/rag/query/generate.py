"""Generation stage: grounded answer with numbered sources and citation metadata."""

import re

from langchain_core.documents import Document

from ..core.llm_openrouter import chat_complete
from .prompts import (
    ANSWER_SYSTEM,
    ANSWER_USER,
    NO_ANSWER_MESSAGE,
    REGENERATION_NOTE,
)
from .state import Citation, QueryState

_SNIPPET_CHARS = 320


def _normalize_page(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def build_context(documents: list[Document]) -> str:
    blocks: list[str] = []
    for index, document in enumerate(documents, start=1):
        metadata = document.metadata or {}
        filename = metadata.get("filename", "unknown")
        page = metadata.get("page")
        page_label = f", page {page}" if page is not None else ""
        blocks.append(f"[{index}] Source: {filename}{page_label}\n{document.page_content.strip()}")
    return "\n\n".join(blocks)


def build_citations(documents: list[Document]) -> list[Citation]:
    citations: list[Citation] = []
    for index, document in enumerate(documents, start=1):
        metadata = document.metadata or {}
        collapsed = re.sub(r"\s+", " ", document.page_content).strip()
        snippet = collapsed[:_SNIPPET_CHARS]
        if len(collapsed) > _SNIPPET_CHARS:
            snippet += "…"
        citations.append(
            Citation(
                index=index,
                doc_id=str(metadata.get("doc_id", "")),
                filename=str(metadata.get("filename", "unknown")),
                page=_normalize_page(metadata.get("page")),
                snippet=snippet,
            )
        )
    return citations


class GenerateStage:
    name = "generate"
    label = "Generating answer"

    def run(self, state: QueryState, feedback: str | None = None) -> tuple[str, list[Citation]]:
        if not state.ranked:
            return NO_ANSWER_MESSAGE, []

        context = build_context(state.ranked)
        user_prompt = ANSWER_USER.format(context=context, query=state.raw_query)
        if feedback:
            user_prompt += REGENERATION_NOTE.format(reason=feedback)
        answer = chat_complete(
            "main",
            system=ANSWER_SYSTEM,
            user=user_prompt,
            temperature=0.1,
        )
        return answer, build_citations(state.ranked)
