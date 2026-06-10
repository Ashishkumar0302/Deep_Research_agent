import math
import re
from collections import Counter

from deep_research_agent.schema import DocumentChunk, RetrievalResult


class HybridRetriever:
    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        self.tokenized = [_tokenize(chunk.text) for chunk in chunks]
        self.avgdl = sum(len(doc) for doc in self.tokenized) / max(len(self.tokenized), 1)
        self.df = Counter(term for doc in self.tokenized for term in set(doc))

    def search(self, query: str, dense_results: list[RetrievalResult], k: int) -> list[RetrievalResult]:
        scores: dict[str, RetrievalResult] = {}
        for rank, result in enumerate(dense_results):
            weighted = 0.55 * _rank_score(rank)
            scores[result.chunk.id] = RetrievalResult(
                chunk=result.chunk,
                score=weighted,
                reason=f"dense:{result.reason}",
            )

        bm25_scores = self._bm25_scores(_tokenize(query))
        ranked_indices = sorted(range(len(bm25_scores)), key=lambda idx: bm25_scores[idx], reverse=True)[:k]
        for rank, idx in enumerate(ranked_indices):
            if bm25_scores[idx] > 0:
                chunk = self.chunks[idx]
                current = scores.get(chunk.id)
                weighted = 0.45 * _rank_score(rank)
                if current:
                    current.score += weighted
                    current.reason = f"hybrid({current.reason}+bm25)"
                else:
                    scores[chunk.id] = RetrievalResult(
                        chunk=chunk,
                        score=weighted,
                        reason="bm25",
                    )

        return sorted(scores.values(), key=lambda item: item.score, reverse=True)[:k]

    def _bm25_scores(self, query_tokens: list[str]) -> list[float]:
        scores = []
        total_docs = max(len(self.tokenized), 1)
        k1 = 1.5
        b = 0.75
        for doc in self.tokenized:
            freqs = Counter(doc)
            score = 0.0
            doc_len = max(len(doc), 1)
            for term in query_tokens:
                if term not in freqs:
                    continue
                idf = math.log(1 + (total_docs - self.df[term] + 0.5) / (self.df[term] + 0.5))
                numerator = freqs[term] * (k1 + 1)
                denominator = freqs[term] + k1 * (1 - b + b * doc_len / max(self.avgdl, 1))
                score += idf * numerator / denominator
            scores.append(score)
        return scores


def _tokenize(text: str) -> list[str]:
    return [token.lower() for token in re.findall(r"[A-Za-z0-9_]+", text) if len(token) > 2]


def _rank_score(rank: int) -> float:
    return 1.0 / (rank + 1)
