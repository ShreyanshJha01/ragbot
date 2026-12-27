"""Per-format document loaders. Each returns LangChain Documents with page metadata."""

from pathlib import Path

from langchain_core.documents import Document


def load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            documents.append(Document(page_content=text, metadata={"page": page_number}))
    if not documents:
        raise ValueError("No extractable text found in PDF.")
    return documents


def load_docx(path: Path) -> list[Document]:
    from docx import Document as DocxDocument

    doc = DocxDocument(str(path))
    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()]
    text = "\n\n".join(paragraphs)
    if not text:
        raise ValueError("No extractable text found in DOCX.")
    return [Document(page_content=text, metadata={"page": 1})]


def load_txt(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        raise ValueError("File is empty.")
    return [Document(page_content=text, metadata={"page": 1})]


def load_md(path: Path) -> list[Document]:
    text = path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        raise ValueError("File is empty.")
    return [Document(page_content=text, metadata={"page": 1})]


_LOADERS = {
    "pdf": load_pdf,
    "docx": load_docx,
    "txt": load_txt,
    "md": load_md,
}


def load_document(path: Path, filetype: str) -> list[Document]:
    loader = _LOADERS.get(filetype.lower())
    if loader is None:
        raise ValueError(f"Unsupported file type: {filetype}")
    return loader(path)
