from deep_research_agent.schema import Claim, EvaluationReport, RetrievalResult


def evaluate(claims: list[Claim], retrieved: list[RetrievalResult]) -> EvaluationReport:
    if not claims:
        citation_coverage = 0.0
    else:
        cited = sum(1 for claim in claims if claim.evidence_ids)
        citation_coverage = cited / len(claims)

    return EvaluationReport(
        citation_coverage=citation_coverage,
        evidence_count=len(retrieved),
        unsupported_claim_count=sum(1 for claim in claims if not claim.evidence_ids),
        retrieval_diversity=len({result.chunk.source for result in retrieved}),
    )

