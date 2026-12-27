"""Cross-encoder reranker adapter."""

from functools import lru_cache

from langchain_core.documents import Document

from ...config import get_settings


class Reranker:
    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name, device=device)

    def rerank(self, query: str, documents: list[Document], top_k: int) -> list[Document]:
        if not documents:
            return []
        pairs = [(query, doc.page_content) for doc in documents]
        scores = self._model.predict(pairs)
        scored = [(doc, float(score)) for doc, score in zip(documents, scores)]
        scored.sort(key=lambda item: item[1], reverse=True)
        return [doc for doc, _ in scored[:top_k]]


@lru_cache(maxsize=1)
def get_reranker() -> Reranker:
    settings = get_settings()
    return Reranker(settings.reranker_model, device=settings.reranker_device)
