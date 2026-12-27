from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_document
from .embeddings import tokenize
from .ingest import load_path
from .models import Document
from .store import InMemoryVectorStore, SearchHit

_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Citation:
    source: str
    section: str
    page: int | None
    score: float

    def label(self) -> str:
        page = f", p. {self.page}" if self.page is not None else ""
        return f"[{self.source} — {self.section}{page}]"


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Citation]
    hits: list[SearchHit]


class EngineeringSpecAssistant:
    """Grounded extractive QA over engineering documents.

    The default answerer quotes the best-matching sentences instead of asking
    an LLM to paraphrase them. That makes the offline demo honest: every claim
    can be traced to a cited chunk. An LLM can be layered on later using the
    same retrieved hits as context.
    """

    def __init__(self, store: InMemoryVectorStore | None = None) -> None:
        self.store = store or InMemoryVectorStore()

    def ingest_documents(self, documents: list[Document]) -> int:
        chunks = [chunk for doc in documents for chunk in chunk_document(doc)]
        return self.store.add(chunks)

    def ingest_path(self, path: str | Path) -> int:
        return self.ingest_documents(load_path(path))

    def retrieve(
        self,
        question: str,
        *,
        k: int = 4,
        source: str | None = None,
        section: str | None = None,
    ) -> list[SearchHit]:
        filters: dict[str, object] = {}
        if source:
            filters["source"] = source
        if section:
            filters["section"] = section
        return self.store.search(question, k=k, filters=filters or None)

    def ask(
        self,
        question: str,
        *,
        k: int = 4,
        source: str | None = None,
        section: str | None = None,
    ) -> Answer:
        hits = self.retrieve(question, k=k, source=source, section=section)
        useful = [hit for hit in hits if hit.score > 0.02]
        if not useful:
            return Answer(
                text="I could not find a grounded answer in the indexed documents.",
                citations=[],
                hits=hits,
            )

        question_terms = set(tokenize(question))
        lines: list[str] = []
        citations: list[Citation] = []
        seen: set[tuple[str, str, int | None]] = set()
        for hit in useful[:3]:
            sentences = [s.strip() for s in _SENTENCE.split(hit.chunk.text) if s.strip()]
            best = max(
                sentences,
                key=lambda s: len(question_terms & set(tokenize(s))),
                default=hit.chunk.text,
            )
            citation = Citation(
                hit.chunk.source, hit.chunk.section, hit.chunk.page, hit.score
            )
            lines.append(f"{best} {citation.label()}")
            key = (citation.source, citation.section, citation.page)
            if key not in seen:
                citations.append(citation)
                seen.add(key)
        return Answer(text="\n".join(lines), citations=citations, hits=hits)
