from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_STOP = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "what",
    "when", "where", "which", "with",
}


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [
        _stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP
    ]


class HashingEmbedder:
    """Deterministic local embedder.

    This keeps the demo and tests runnable with no API key. Production use can
    swap in a sentence-transformer or hosted embedding model behind the same
    ``embed`` interface without changing retrieval code.
    """

    def __init__(self, dimensions: int = 512) -> None:
        if dimensions < 32:
            raise ValueError("dimensions must be at least 32")
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        counts = Counter(tokenize(text))
        vector = [0.0] * self.dimensions
        for token, count in counts.items():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            # Sub-linear term frequency: repeated words help, but do not dominate.
            vector[index] += sign * (1.0 + math.log(count))
            # Adjacent-character features help with part numbers and units.
            for i in range(max(0, len(token) - 2)):
                gram = token[i : i + 3]
                gdigest = hashlib.sha256(("g:" + gram).encode()).digest()
                gindex = int.from_bytes(gdigest[:4], "big") % self.dimensions
                vector[gindex] += 0.15
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vectors must have the same dimensions")
    return sum(x * y for x, y in zip(a, b, strict=True))
