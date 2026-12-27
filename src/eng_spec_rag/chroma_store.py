from __future__ import annotations

from .models import Chunk
from .store import SearchHit


class ChromaVectorStore:
    """Optional persistent ChromaDB adapter.

    Install with ``pip install -e '.[chroma]'``. The core project deliberately
    runs without it so tests and the demo need no API key or native service.
    """

    def __init__(self, path: str = "chroma_db", collection: str = "eng_specs") -> None:
        try:
            import chromadb
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Install Chroma support: pip install -e '.[chroma]'") from exc
        self._client = chromadb.PersistentClient(path=path)
        self._collection = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Chunk]) -> int:
        self._collection.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[
                {"source": c.source, "section": c.section, "page": c.page or -1}
                for c in chunks
            ],
        )
        return len(chunks)

    def search(
        self, query: str, *, k: int = 4, filters: dict[str, object] | None = None
    ) -> list[SearchHit]:
        result = self._collection.query(
            query_texts=[query], n_results=k, where=filters or None
        )
        hits: list[SearchHit] = []
        for doc_id, text, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
            strict=True,
        ):
            page = int(metadata.get("page", -1))
            chunk = Chunk(
                id=doc_id,
                text=text,
                source=str(metadata["source"]),
                section=str(metadata["section"]),
                page=page if page > 0 else None,
            )
            hits.append(SearchHit(chunk=chunk, score=1.0 - float(distance)))
        return hits
