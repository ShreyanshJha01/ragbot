"""Token-aware recursive text splitting."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ...config import get_settings
from ..core.embeddings import get_tokenizer


def get_splitter() -> RecursiveCharacterTextSplitter:
    settings = get_settings()
    tokenizer = get_tokenizer()
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=settings.chunk_size_tokens,
        chunk_overlap=settings.chunk_overlap_tokens,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def split_documents(documents: list[Document]) -> list[Document]:
    """Split loaded documents while preserving page metadata and chunk ordering."""
    splitter = get_splitter()
    chunks: list[Document] = []
    for document in documents:
        parts = splitter.create_documents(
            [document.page_content],
            metadatas=[dict(document.metadata)],
        )
        chunks.extend(parts)
    return chunks
