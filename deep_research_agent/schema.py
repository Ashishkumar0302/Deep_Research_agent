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


@dataclass
class EvaluationReport:
    citation_coverage: float
    evidence_count: int
    unsupported_claim_count: int
    retrieval_diversity: int


class AgentState(TypedDict, total=False):
    query: str
    plan: list[ResearchTask]
    retrieved: list[RetrievalResult]
    notes: list[str]
    claims: list[Claim]
    critique: Critique
    evaluation: EvaluationReport
    final_report: str
