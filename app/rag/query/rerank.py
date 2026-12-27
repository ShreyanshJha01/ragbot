"""Rerank stage: cross-encoder scores merged candidates against the original question."""

from langchain_core.documents import Document

from ..core.reranker import Reranker
from .state import QueryState


class RerankStage:
    name = "rerank"
    label = "Reranking candidates"

    def __init__(self, reranker: Reranker, top_k: int):
        self.reranker = reranker
        self.top_k = top_k

    def run(self, state: QueryState) -> list[Document]:
        if not state.candidates:
            return []
        return self.reranker.rerank(state.raw_query, state.candidates, self.top_k)
