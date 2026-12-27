"""Retrieval stage: runs every query variant through vector search and merges results."""

from langchain_core.documents import Document

from ..core.vectorstore import search
from .state import QueryState, QueryVariant


def _dedupe_key(document: Document) -> tuple:
    metadata = document.metadata or {}
    doc_id = metadata.get("doc_id")
    chunk_index = metadata.get("chunk_index")
    if doc_id is not None and chunk_index is not None:
        return ("chunk", doc_id, chunk_index)
    return ("text", hash(document.page_content))


class RetrieveStage:
    name = "retrieve"
    label = "Retrieving relevant chunks"

    def __init__(self, top_k: int):
        self.top_k = top_k

    def run(self, state: QueryState) -> list[Document]:
        variants = state.variants or [QueryVariant("raw", state.raw_query)]
        seen: set[tuple] = set()
        candidates: list[Document] = []

        for variant in variants:
            for document in search(variant.text, self.top_k):
                key = _dedupe_key(document)
                if key in seen:
                    continue
                seen.add(key)
                candidates.append(document)

        return candidates
