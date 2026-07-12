from typing import TypedDict

from dataclasses import dataclass, field


@dataclass
class DocumentChunk:
    id: str
    source: str
    text: str
    metadata: dict[str, str | int | float] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    chunk: DocumentChunk
    score: float
    reason: str
    rank: int = 0


@dataclass
class ResearchTask:
    id: str
    question: str
    rationale: str


@dataclass
class Claim:
    text: str
    evidence_ids: list[str] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class Critique:
    unsupported_claims: list[str] = field(default_factory=list)
    missing_angles: list[str] = field(default_factory=list)
    reasoning_risks: list[str] = field(default_factory=list)
    overall_confidence: float = 0.0
    needs_revision: bool = False


@dataclass
class EvaluationReport:
    citation_coverage: float
    evidence_count: int
    unsupported_claim_count: int
    retrieval_diversity: int


class AgentState(TypedDict, total=False):
    query: str
    retrieval_mode: str
    use_rerank: bool
    use_critique: bool
    revision_count: int
    plan: list[ResearchTask]
    dense_results: list[RetrievalResult]
    hybrid_results: list[RetrievalResult]
    retrieved: list[RetrievalResult]
    contexts: list[str]
    notes: list[str]
    claims: list[Claim]
    draft_report: str
    critique: Critique
    evaluation: EvaluationReport
    final_report: str
