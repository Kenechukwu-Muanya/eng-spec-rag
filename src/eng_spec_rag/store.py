from __future__ import annotations

from dataclasses import dataclass

from .embeddings import HashingEmbedder, cosine_similarity, tokenize
from .models import Chunk


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


class InMemoryVectorStore:
    """Small exact-search store used by tests and the offline demo.

    The interface mirrors the operations a Chroma-backed store needs:
    add chunks, then similarity search with metadata filters.
    """

    def __init__(self, embedder: HashingEmbedder | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, list[float]] = {}

    def add(self, chunks: list[Chunk]) -> int:
        for chunk in chunks:
            self._chunks[chunk.id] = chunk
            self._vectors[chunk.id] = self.embedder.embed(
                f"{chunk.section}\n{chunk.text}"
            )
        return len(chunks)

    def __len__(self) -> int:
        return len(self._chunks)

    @staticmethod
    def _matches(chunk: Chunk, filters: dict[str, object] | None) -> bool:
        if not filters:
            return True
        values = {"source": chunk.source, "section": chunk.section, **chunk.metadata}
        return all(values.get(key) == value for key, value in filters.items())

    def search(
        self,
        query: str,
        *,
        k: int = 4,
        filters: dict[str, object] | None = None,
        fetch_k: int | None = None,
        diversity: float = 0.35,
    ) -> list[SearchHit]:
        """Similarity search with a light MMR re-ranking step.

        MMR keeps results relevant while avoiding four near-identical chunks.
        ``diversity=0`` is pure similarity; higher values favour variety.
        """
        if k <= 0:
            return []
        query_vector = self.embedder.embed(query)
        query_terms = set(tokenize(query))

        def hybrid_score(chunk: Chunk) -> float:
            """Vector similarity plus exact-term overlap.

            Engineering questions often hinge on exact terms and units, so a
            small lexical boost (a simple hybrid-search idea) keeps the right
            datasheet section on top.
            """
            semantic = cosine_similarity(query_vector, self._vectors[chunk.id])
            chunk_terms = set(tokenize(f"{chunk.section} {chunk.text}"))
            overlap = len(query_terms & chunk_terms) / max(1, len(query_terms))
            return semantic + 0.35 * overlap

        scored = [
            SearchHit(chunk, hybrid_score(chunk))
            for chunk in self._chunks.values()
            if self._matches(chunk, filters)
        ]
        scored.sort(key=lambda hit: hit.score, reverse=True)
        pool = scored[: max(k, fetch_k or k * 4)]

        selected: list[SearchHit] = []
        while pool and len(selected) < k:
            def mmr(hit: SearchHit) -> float:
                redundancy = max(
                    (
                        cosine_similarity(
                            self._vectors[hit.chunk.id], self._vectors[chosen.chunk.id]
                        )
                        for chosen in selected
                    ),
                    default=0.0,
                )
                return (1.0 - diversity) * hit.score - diversity * redundancy

            best = max(pool, key=mmr)
            selected.append(best)
            pool.remove(best)
        return selected
