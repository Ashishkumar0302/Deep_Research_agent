import re

from rank_bm25 import BM25Okapi

from deep_research_agent.config import Settings
from deep_research_agent.schema import DocumentChunk, RetrievalResult


class HybridRetriever:
    def __init__(self, chunks: list[DocumentChunk], settings: Settings) -> None:
        self.chunks = chunks
        self.tokenized = [_tokenize(chunk.text) for chunk in chunks]
        self.settings = settings
        self.bm25 = BM25Okapi(self.tokenized) if chunks else None

    def search(self, query: str, dense_results: list[RetrievalResult], k: int) -> list[RetrievalResult]:
        return self.hybrid_search(query, dense_results, k)

    def bm25_search(self, query: str, k: int) -> list[RetrievalResult]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(_tokenize(query))
        ranked_indices = sorted(range(len(scores)), key=lambda idx: scores[idx], reverse=True)[:k]
        return [
            RetrievalResult(
                chunk=self.chunks[idx],
                score=float(scores[idx]),
                reason="bm25",
                rank=rank + 1,
            )
            for rank, idx in enumerate(ranked_indices)
            if scores[idx] > 0
        ]

    def hybrid_search(self, query: str, dense_results: list[RetrievalResult], k: int) -> list[RetrievalResult]:
        bm25_results = self.bm25_search(query, k)
        scores: dict[str, float] = {}
        chunks: dict[str, DocumentChunk] = {}
        reasons: dict[str, list[str]] = {}

        for result in dense_results:
            _add_rrf(scores, chunks, reasons, result, self.settings.rrf_k)
        for result in bm25_results:
            _add_rrf(scores, chunks, reasons, result, self.settings.rrf_k)

        combined = [
            RetrievalResult(
                chunk=chunks[chunk_id],
                score=score,
                reason="+".join(sorted(set(reasons[chunk_id]))),
                rank=rank + 1,
            )
            for rank, (chunk_id, score) in enumerate(
                sorted(scores.items(), key=lambda item: item[1], reverse=True)[:k]
            )
        ]
        return combined


def _add_rrf(
    scores: dict[str, float],
    chunks: dict[str, DocumentChunk],
    reasons: dict[str, list[str]],
    result: RetrievalResult,
    rrf_k: int,
) -> None:
    rank = result.rank or 1
    scores[result.chunk.id] = scores.get(result.chunk.id, 0.0) + 1.0 / (rrf_k + rank)
    chunks[result.chunk.id] = result.chunk
    reasons.setdefault(result.chunk.id, []).append(result.reason)


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in re.findall(r"[A-Za-z0-9_]+", text) if len(token) > 2]
