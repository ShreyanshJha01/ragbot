"""Embedding adapter.
Wraps LangChain's HuggingFaceEmbeddings. Swapping the embedding model is done
in configuration only.
"""

from functools import lru_cache
from typing import Any

from langchain_huggingface import HuggingFaceEmbeddings

from ...config import get_settings


@lru_cache(maxsize=1)
def get_embedder() -> HuggingFaceEmbeddings:
    settings = get_settings()
    model_kwargs: dict[str, Any] = {"device": settings.embedding_device}
    if settings.embedding_trust_remote_code:
        model_kwargs["trust_remote_code"] = True
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs=model_kwargs,
        encode_kwargs={
            "normalize_embeddings": True,
            "batch_size": settings.embedding_batch_size,
        },
    )


@lru_cache(maxsize=1)
def get_tokenizer() -> Any:
    """Tokenizer of the embedding model, used to count chunk tokens accurately."""
    from transformers import AutoTokenizer

    settings = get_settings()
    return AutoTokenizer.from_pretrained(
        settings.embedding_model,
        trust_remote_code=settings.embedding_trust_remote_code,
    )
