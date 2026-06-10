from deep_research_agent.schema import RetrievalResult


class Reranker:
    def rerank(self, query: str, results: list[RetrievalResult], k: int) -> list[RetrievalResult]:
        query_terms = {term.lower() for term in query.split() if len(term) > 3}
        reranked: list[RetrievalResult] = []
        for result in results:
            text_terms = {term.lower().strip(".,:;()[]") for term in result.chunk.text.split()}
            overlap = len(query_terms & text_terms)
            result.score = result.score + min(overlap / 20, 0.5)
            result.reason = f"{result.reason}+term-overlap-rerank"
            reranked.append(result)
        return sorted(reranked, key=lambda item: item.score, reverse=True)[:k]

