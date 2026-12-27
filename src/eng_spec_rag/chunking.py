from __future__ import annotations

import hashlib
import re

from .models import Chunk, Document

_HEADING = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def _split_long(text: str, size: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)] if words else []
    step = max(1, size - overlap)
    return [" ".join(words[i : i + size]) for i in range(0, len(words), step)]


def chunk_document(
    document: Document, *, chunk_words: int = 180, overlap_words: int = 30
) -> list[Chunk]:
    """Split by Markdown-style headings first, then by word window.

    Section-aware chunks are the point: an answer can cite the exact section of
    a datasheet instead of merely naming the PDF.
    """
    if chunk_words <= 0 or overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("require 0 <= overlap_words < chunk_words")

    matches = list(_HEADING.finditer(document.text))
    sections: list[tuple[str, str]] = []
    if not matches:
        sections.append((str(document.metadata.get("section", "General")), document.text))
    else:
        if matches[0].start() > 0:
            sections.append(("General", document.text[: matches[0].start()]))
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(document.text)
            sections.append((match.group(2).strip(), document.text[match.end() : end]))

    chunks: list[Chunk] = []
    for section, body in sections:
        for part in _split_long(body.strip(), chunk_words, overlap_words):
            digest = hashlib.sha1(
                f"{document.source}\0{section}\0{part}".encode()
            ).hexdigest()[:12]
            chunks.append(
                Chunk(
                    id=digest,
                    text=part,
                    source=document.source,
                    section=section,
                    page=document.metadata.get("page"),
                    metadata=dict(document.metadata),
                )
            )
    return chunks
