from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """A source document before chunking."""

    text: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """A retrievable passage with enough metadata to cite it exactly."""

    id: str
    text: str
    source: str
    section: str = "General"
    page: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def citation_label(self) -> str:
        page = f", p. {self.page}" if self.page is not None else ""
        return f"[{self.source} — {self.section}{page}]"
