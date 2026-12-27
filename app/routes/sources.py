"""Source upload / listing / deletion endpoints.

Ingestion runs synchronously inside the upload request for now (single-user,
local-first). It can later move behind a job queue without changing the API
shape: documents already have a status column.
"""

import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile

from ..config import ALLOWED_EXTENSIONS, get_settings
from ..db import (
    create_document,
    delete_document,
    get_document,
    list_documents,
    update_document_status,
)
from ..rag.core.vectorstore import delete_document_vectors
from ..rag.ingestion.pipeline import ingest_document

router = APIRouter(prefix="/api/sources", tags=["sources"])

_READ_CHUNK_BYTES = 1024 * 1024


def _sanitize_filename(raw: str | None) -> str:
    candidate = (raw or "document").replace("\\", "/")
    candidate = Path(candidate).name.strip()
    if not candidate or candidate in {".", ".."}:
        candidate = "document"
    return candidate[:255]


def _extension_of(filename: str) -> str:
    return Path(filename).suffix.lower().lstrip(".")


def _public_document(doc: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": doc["id"],
        "filename": doc["filename"],
        "filetype": doc["filetype"],
        "size_bytes": doc["size_bytes"],
        "status": doc["status"],
        "num_pages": doc["num_pages"],
        "num_chunks": doc["num_chunks"],
        "error": doc["error"],
        "created_at": doc["created_at"],
    }


def _cleanup_failed_ingest(document_id: str) -> None:
    try:
        delete_document_vectors(document_id)
    except Exception:
        pass


@router.get("")
def list_sources() -> list[dict[str, Any]]:
    return [_public_document(doc) for doc in list_documents()]


@router.post("")
def upload_source(file: UploadFile = File(...)) -> dict[str, Any]:
    settings = get_settings()
    settings.ensure_dirs()

    filename = _sanitize_filename(file.filename)
    filetype = _extension_of(filename)
    if filetype not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(f".{ext}" for ext in ALLOWED_EXTENSIONS)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '.{filetype}'. Allowed types: {allowed}.",
        )

    temp_path = settings.upload_dir / f".upload-{uuid.uuid4().hex}.tmp"
    size_bytes = 0

    try:
        with temp_path.open("wb") as destination:
            while True:
                chunk = file.file.read(_READ_CHUNK_BYTES)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > settings.max_upload_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File is too large. Maximum size is {settings.max_upload_mb} MB.",
                    )
                destination.write(chunk)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    finally:
        file.file.close()

    if size_bytes == 0:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    document_id = uuid.uuid4().hex
    stored_path = settings.upload_dir / f"{document_id}.{filetype}"
    temp_path.replace(stored_path)

    document = create_document(
        document_id=document_id,
        filename=filename,
        filetype=filetype,
        size_bytes=size_bytes,
        stored_path=str(stored_path),
    )

    try:
        result = ingest_document(
            document_id=document_id,
            stored_path=stored_path,
            filename=filename,
            filetype=filetype,
        )
        document = update_document_status(
            document_id,
            "ready",
            num_pages=result.num_pages,
            num_chunks=result.num_chunks,
        )
    except Exception as exc:
        _cleanup_failed_ingest(document_id)
        message = str(exc) or exc.__class__.__name__
        document = update_document_status(document_id, "failed", error=message[:500])

    return _public_document(document)  # type: ignore[arg-type]


@router.delete("/{document_id}")
def delete_source(document_id: str) -> dict[str, Any]:
    document = get_document(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    try:
        delete_document_vectors(document_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to delete document vectors.") from exc

    try:
        Path(document["stored_path"]).unlink(missing_ok=True)
    except OSError:
        pass

    delete_document(document_id)
    return {"deleted": True, "id": document_id}
