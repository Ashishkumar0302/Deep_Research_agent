from deep_research_agent.schema import RetrievalResult


class Reranker:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, results: list[RetrievalResult], k: int) -> list[RetrievalResult]:
        if not results:
            return []
        pairs = [(query, result.chunk.text) for result in results]
        scores = self.model.predict(pairs)
        reranked: list[RetrievalResult] = []
        for idx, result in enumerate(results):
            reranked.append(
                RetrievalResult(
                    chunk=result.chunk,
                    score=float(scores[idx]),
                    reason=f"{result.reason}+cross-encoder",
                    rank=0,
                )
            )
        reranked.sort(key=lambda item: item.score, reverse=True)
        for rank, result in enumerate(reranked, start=1):
            result.rank = rank
        return reranked[:k]
