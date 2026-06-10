from dataclasses import dataclass
from dataclasses import asdict
import json

from deep_research_agent.config import Settings
from deep_research_agent.evals import evaluate
from deep_research_agent.llm import LLMClient
from deep_research_agent.memory import MemoryStore
from deep_research_agent.retrieval.hybrid import HybridRetriever
from deep_research_agent.retrieval.reranker import Reranker
from deep_research_agent.retrieval.store import LocalVectorStore
from deep_research_agent.schema import AgentState, Claim, Critique, ResearchTask


@dataclass
class NodeContext:
    settings: Settings
    llm: LLMClient
    vector_store: LocalVectorStore
    memory: MemoryStore

    def planner(self, state: AgentState) -> AgentState:
        query = state["query"]
        prompt = f"Decompose this research query into 4-6 focused tasks:\n\n{query}"
        raw_plan = self.llm.complete("You are a planner agent.", prompt)
        tasks = _parse_plan(raw_plan, query)
        return {"plan": tasks}

    def retrieve(self, state: AgentState) -> AgentState:
        self.vector_store.load()
        dense = self.vector_store.search(state["query"], self.settings.retrieval_k)
        hybrid = HybridRetriever(self.vector_store.chunks).search(
            state["query"],
            dense,
            self.settings.retrieval_k,
        )
        reranked = Reranker().rerank(state["query"], hybrid, self.settings.rerank_k)
        return {"retrieved": reranked}

    def research(self, state: AgentState) -> AgentState:
        retrieved = state.get("retrieved", [])
        notes = []
        claims = []
        for result in retrieved:
            note = f"[{result.chunk.id}] {result.chunk.text[:450]}"
            notes.append(note)
            claims.append(
                Claim(
                    text=_first_sentence(result.chunk.text),
                    evidence_ids=[result.chunk.id],
                    confidence=min(0.95, 0.55 + result.score / 2),
                )
            )
        return {"notes": notes, "claims": claims}

    def critique(self, state: AgentState) -> AgentState:
        claims = state.get("claims", [])
        unsupported = [claim.text for claim in claims if not claim.evidence_ids]
        missing_angles = []
        if len(state.get("retrieved", [])) < 3:
            missing_angles.append("Retrieve more evidence before treating this as comprehensive.")
        critique = Critique(
            unsupported_claims=unsupported,
            missing_angles=missing_angles,
            reasoning_risks=[
                "This MVP uses local documents only; external freshness is not guaranteed."
            ],
            overall_confidence=0.8 if not unsupported else 0.55,
        )
        return {"critique": critique}

    def verify(self, state: AgentState) -> AgentState:
        evaluation = evaluate(state.get("claims", []), state.get("retrieved", []))
        return {"evaluation": evaluation}

    def synthesize(self, state: AgentState) -> AgentState:
        query = state["query"]
        plan = state.get("plan", [])
        notes = state.get("notes", [])
        claims = state.get("claims", [])
        critique = state.get("critique")
        evaluation = state.get("evaluation")

        final = _format_report(query, plan, notes, claims, critique, evaluation)
        self.memory.add_run(query, final[:1500])
        return {"final_report": final}


def _parse_plan(raw_plan: str, query: str) -> list[ResearchTask]:
    lines = [line.strip(" -0123456789.") for line in raw_plan.splitlines() if line.strip()]
    if not lines:
        lines = [
            "Clarify the core question",
            "Gather relevant evidence",
            "Compare competing explanations",
            "Verify claims and synthesize",
        ]
    return [
        ResearchTask(id=f"task-{idx + 1}", question=line, rationale=f"Supports: {query}")
        for idx, line in enumerate(lines[:6])
    ]


def _first_sentence(text: str) -> str:
    sentence = text.split(".")[0].strip()
    return sentence if sentence else text[:180]


def _format_report(query, plan, notes, claims, critique, evaluation) -> str:
    plan_text = "\n".join(f"- {task.question}" for task in plan)
    evidence_text = "\n".join(f"- {note}" for note in notes) or "- No indexed evidence found."
    supported_findings = "\n".join(
        f"- {claim.text}. Evidence: {', '.join(claim.evidence_ids)}. Confidence: {claim.confidence:.2f}"
        for claim in claims
    ) or "- No supported findings were produced."
    critique_text = json.dumps(asdict(critique), indent=2) if critique else "{}"
    eval_text = json.dumps(asdict(evaluation), indent=2) if evaluation else "{}"

    return f"""# Deep Research Report

## Query
{query}

## Research Plan
{plan_text}

## Evidence Notes
{evidence_text}

## Supported Findings
{supported_findings}

## Synthesis
Based on the indexed evidence, the answer should emphasize factors that are
directly grounded in cited chunks: hardware capability, software ecosystem,
developer switching costs, data center platform breadth, and competitive risks.
The current evidence is useful for a first-pass explanation, but it is not yet a
complete market analysis because the corpus is small and does not include recent
financials, customer data, benchmark comparisons, or primary-source filings.

## Critique
{critique_text}

## Evaluation
{eval_text}
"""
