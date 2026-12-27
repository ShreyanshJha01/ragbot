"""Chroma vector store adapter."""

from functools import lru_cache

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from ...config import get_settings
from .embeddings import get_embedder


@lru_cache(maxsize=1)
def get_vectorstore() -> Chroma:
    settings = get_settings()
    client = chromadb.PersistentClient(
        path=str(settings.chroma_dir),
        settings=ChromaSettings(),
    )
    return Chroma(
        client=client,
        collection_name=settings.chroma_collection,
        embedding_function=get_embedder(),
    )


def add_chunks(document_id: str, chunks: list[Document]) -> None:
    if not chunks:
        return
    ids = [f"{document_id}:{index}" for index in range(len(chunks))]
    get_vectorstore().add_documents(documents=chunks, ids=ids)


def search(query: str, k: int) -> list[Document]:
    store = get_vectorstore()
    try:
        count = store._collection.count()
    except Exception:
        count = None
    if count == 0:
        return []
    if count is not None:
        k = min(k, count)
    return store.similarity_search(query, k=k)


def delete_document_vectors(document_id: str) -> None:
    store = get_vectorstore()
    existing = store.get(where={"doc_id": document_id}, include=["metadatas"])
    ids = existing.get("ids") or []
    if ids:
        store.delete(ids=ids)
