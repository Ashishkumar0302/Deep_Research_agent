import json
from pathlib import Path
from typing import Any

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


def run_ragas_evaluation(rows: list[dict], output_path: Path) -> dict:
    from datasets import Dataset
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    dataset = Dataset.from_list(rows)
    result = ragas_evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=ChatOpenAI(model="gpt-4.1-mini", temperature=0),
        embeddings=OpenAIEmbeddings(),
    )
    scores = _jsonable(dict(result))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    return scores


def markdown_results_table(results: dict[str, float | int | str]) -> str:
    lines = ["| Metric | Score |", "| --- | ---: |"]
    for metric, score in results.items():
        value = f"{score:.4f}" if isinstance(score, float) else str(score)
        lines.append(f"| {metric} | {value} |")
    return "\n".join(lines)


def _jsonable(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    return value
