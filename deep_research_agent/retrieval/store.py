import math
import json
import re
from collections import Counter
from pathlib import Path

from deep_research_agent.schema import DocumentChunk, RetrievalResult


class LocalVectorStore:
    """Lightweight lexical vector store for first-day portability."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.chunks: list[DocumentChunk] = []
        self.doc_vectors: list[Counter[str]] = []
        self.idf: dict[str, float] = {}

    def add(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self._fit()
        self.save()

    def search(self, query: str, k: int) -> list[RetrievalResult]:
        if not self.chunks:
            self.load()
        if not self.chunks:
            return []

        query_vector = _tf(_tokens(query))
        scored = [
            (idx, _cosine(query_vector, vector, self.idf))
            for idx, vector in enumerate(self.doc_vectors)
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return [
            RetrievalResult(
                chunk=self.chunks[idx],
                score=float(score),
                reason="local-tfidf",
            )
            for idx, score in scored[:k]
            if score > 0
        ]

    def save(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        payload = [
            {
                "id": chunk.id,
                "source": chunk.source,
                "text": chunk.text,
                "metadata": chunk.metadata,
            }
            for chunk in self.chunks
        ]
        (self.path / "chunks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> None:
        chunks_file = self.path / "chunks.json"
        if not chunks_file.exists():
            return
        payload = json.loads(chunks_file.read_text(encoding="utf-8"))
        self.chunks = [DocumentChunk(**item) for item in payload]
        self._fit()

    def _fit(self) -> None:
        self.doc_vectors = [_tf(_tokens(chunk.text)) for chunk in self.chunks]
        document_count = max(len(self.doc_vectors), 1)
        df: Counter[str] = Counter()
        for vector in self.doc_vectors:
            df.update(vector.keys())
        self.idf = {
            term: math.log((1 + document_count) / (1 + freq)) + 1
            for term, freq in df.items()
        }


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in re.findall(r"[A-Za-z0-9_]+", text) if len(token) > 2]


def _tf(tokens: list[str]) -> Counter[str]:
    return Counter(tokens)


def _cosine(left: Counter[str], right: Counter[str], idf: dict[str, float]) -> float:
    shared = set(left) & set(right)
    numerator = sum(left[token] * right[token] * idf.get(token, 1.0) ** 2 for token in shared)
    left_norm = math.sqrt(sum((count * idf.get(token, 1.0)) ** 2 for token, count in left.items()))
    right_norm = math.sqrt(sum((count * idf.get(token, 1.0)) ** 2 for token, count in right.items()))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)
