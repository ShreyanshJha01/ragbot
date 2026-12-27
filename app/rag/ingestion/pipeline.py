"""Sync ingestion pipeline: load -> split -> embed -> index."""

from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from ..core.vectorstore import add_chunks
from .loaders import load_document
from .splitter import split_documents


@dataclass
class IngestResult:
    num_pages: int
    num_chunks: int


def ingest_document(
    *,
    document_id: str,
    stored_path: Path,
    filename: str,
    filetype: str,
) -> IngestResult:
    loaded = load_document(stored_path, filetype)
    num_pages = max((int(doc.metadata.get("page", 1)) for doc in loaded), default=1)

    chunks = split_documents(loaded)
    if not chunks:
        raise ValueError("Document produced no chunks.")

    for index, chunk in enumerate(chunks):
        metadata = dict(chunk.metadata)
        metadata.update(
            {
                "doc_id": document_id,
                "filename": filename,
                "chunk_index": index,
            }
        )
        chunks[index] = Document(page_content=chunk.page_content, metadata=metadata)

    add_chunks(document_id, chunks)
    return IngestResult(num_pages=num_pages, num_chunks=len(chunks))
