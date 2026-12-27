from __future__ import annotations

from pathlib import Path

from .models import Document


def load_text_file(path: str | Path) -> Document:
    path = Path(path)
    return Document(
        text=path.read_text(encoding="utf-8"),
        source=path.name,
        metadata={"document_type": path.suffix.lstrip(".").lower() or "text"},
    )


def load_pdf(path: str | Path) -> list[Document]:
    """Load a PDF one Document per page so citations keep page numbers."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - exercised by install docs
        raise RuntimeError("Install PDF support with: pip install -e '.[pdf]'") from exc

    path = Path(path)
    reader = PdfReader(str(path))
    return [
        Document(
            text=page.extract_text() or "",
            source=path.name,
            metadata={"document_type": "pdf", "page": number},
        )
        for number, page in enumerate(reader.pages, start=1)
    ]


def load_path(path: str | Path) -> list[Document]:
    path = Path(path)
    if path.is_dir():
        documents: list[Document] = []
        for child in sorted(path.rglob("*")):
            if child.is_file() and child.suffix.lower() in {".md", ".txt", ".pdf"}:
                documents.extend(load_path(child))
        return documents
    if path.suffix.lower() == ".pdf":
        return load_pdf(path)
    return [load_text_file(path)]
