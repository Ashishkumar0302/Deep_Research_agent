import json
import re
from dataclasses import asdict, dataclass

from deep_research_agent.config import Settings
from deep_research_agent.evals import evaluate
from deep_research_agent.llm import LLMClient
from deep_research_agent.memory import MemoryStore
from deep_research_agent.retrieval.hybrid import HybridRetriever
from deep_research_agent.retrieval.reranker import Reranker
from deep_research_agent.retrieval.store import VectorStore
from deep_research_agent.schema import AgentState, Claim, Critique, ResearchTask, RetrievalResult


@dataclass
class NodeContext:
    settings: Settings
    llm: LLMClient
    vector_store: VectorStore
    memory: MemoryStore
    reranker: Reranker | None = None

    def planner(self, state: AgentState) -> AgentState:
        prompt = f"""Decompose the research query into 2-4 focused sub-questions.
Return only JSON with this shape:
{{"tasks":[{{"question":"...","rationale":"..."}}]}}

Query: {state["query"]}
"""
        raw = self.llm.complete("You are a precise research planner.", prompt)
        return {"plan": _parse_tasks(raw, state["query"])}

    def retrieve(self, state: AgentState) -> AgentState:
        self.vector_store.load()
        tasks = state.get("plan") or [ResearchTask("task-1", state["query"], "Original query")]
        retrieval_mode = state.get("retrieval_mode", "hybrid")
        dense_by_id: dict[str, RetrievalResult] = {}
        retrieved_by_id: dict[str, RetrievalResult] = {}
        hybrid = HybridRetriever(self.vector_store.chunks, self.settings)

        for task in tasks:
            dense = self.vector_store.search(task.question, self.settings.retrieval_k)
            for result in dense:
                dense_by_id.setdefault(result.chunk.id, result)

            if retrieval_mode == "dense":
                task_results = dense
            else:
                task_results = hybrid.hybrid_search(task.question, dense, self.settings.retrieval_k)

            for result in task_results:
                existing = retrieved_by_id.get(result.chunk.id)
                if not existing or result.score > existing.score:
                    retrieved_by_id[result.chunk.id] = result

        retrieved = sorted(retrieved_by_id.values(), key=lambda item: item.score, reverse=True)
        for rank, result in enumerate(retrieved, start=1):
            result.rank = rank
        return {
            "dense_results": list(dense_by_id.values()),
            "hybrid_results": retrieved,
            "retrieved": retrieved[: self.settings.retrieval_k],
        }

    def rerank(self, state: AgentState) -> AgentState:
        retrieved = state.get("retrieved", [])
        if not state.get("use_rerank", True):
            return {"retrieved": retrieved[: self.settings.rerank_k], "contexts": _contexts(retrieved[: self.settings.rerank_k])}
        if self.reranker is None:
            self.reranker = Reranker(self.settings.reranker_model)
        reranked = self.reranker.rerank(state["query"], retrieved[: self.settings.retrieval_k], self.settings.rerank_k)
        return {"retrieved": reranked, "contexts": _contexts(reranked)}

    def synthesize(self, state: AgentState) -> AgentState:
        critique = state.get("critique")
        critique_hint = ""
        if critique and critique.needs_revision:
            critique_hint = f"\nAddress this critique and remove unsupported claims:\n{json.dumps(asdict(critique), indent=2)}"

        prompt = f"""Write a sourced research answer.

Rules:
- Use only the provided contexts.
- Cite claims with chunk ids like [source.md:0].
- Include a short "Limitations" section.
- Do not invent facts beyond the context.

Question:
{state["query"]}

Plan:
{_format_plan(state.get("plan", []))}

Contexts:
{_format_contexts(state.get("retrieved", []))}
{critique_hint}
"""
        draft = self.llm.complete("You synthesize grounded research answers with citations.", prompt)
        claims = _extract_claims(draft, state.get("retrieved", []))
        return {
            "draft_report": draft,
            "claims": claims,
            "revision_count": state.get("revision_count", 0) + (1 if critique and critique.needs_revision else 0),
        }

    def critique(self, state: AgentState) -> AgentState:
        if not state.get("use_critique", True):
            return {
                "critique": Critique(
                    overall_confidence=0.7,
                    reasoning_risks=["Critique disabled for this run."],
                    needs_revision=False,
                )
            }
        prompt = f"""Check the draft against the retrieved contexts.
Return only JSON with keys unsupported_claims, missing_angles, reasoning_risks, overall_confidence, needs_revision.

Draft:
{state.get("draft_report", "")}

Contexts:
{_format_contexts(state.get("retrieved", []))}
"""
        raw = self.llm.complete("You are a strict fact-checking critic.", prompt)
        return {"critique": _parse_critique(raw)}

    def should_revise(self, state: AgentState) -> str:
        critique = state.get("critique")
        if critique and critique.needs_revision and state.get("revision_count", 0) < 1:
            return "revise"
        return "finalize"

    def finalize(self, state: AgentState) -> AgentState:
        retrieved = state.get("retrieved", [])
        evaluation = evaluate(state.get("claims", []), retrieved)
        final = _format_final_report(state, evaluation)
        self.memory.add_run(state["query"], final[:1500])
        return {"evaluation": evaluation, "final_report": final}


def _parse_tasks(raw: str, query: str) -> list[ResearchTask]:
    payload = _json_from_text(raw)
    tasks = payload.get("tasks", []) if isinstance(payload, dict) else []
    parsed = [
        ResearchTask(
            id=f"task-{idx + 1}",
            question=str(item.get("question", "")).strip(),
            rationale=str(item.get("rationale", "")).strip(),
        )
        for idx, item in enumerate(tasks[:4])
        if isinstance(item, dict) and item.get("question")
    ]
    if parsed:
        return parsed
    return [
        ResearchTask("task-1", query, "Original query"),
        ResearchTask("task-2", f"What evidence supports {query}?", "Evidence gathering"),
        ResearchTask("task-3", f"What are the risks or counterarguments for {query}?", "Balance"),
    ]


def _parse_critique(raw: str) -> Critique:
    payload = _json_from_text(raw)
    if not isinstance(payload, dict):
        return Critique(
            reasoning_risks=["Critique response was not valid JSON."],
            overall_confidence=0.5,
            needs_revision=False,
        )
    return Critique(
        unsupported_claims=[str(item) for item in payload.get("unsupported_claims", [])],
        missing_angles=[str(item) for item in payload.get("missing_angles", [])],
        reasoning_risks=[str(item) for item in payload.get("reasoning_risks", [])],
        overall_confidence=float(payload.get("overall_confidence", 0.5)),
        needs_revision=bool(payload.get("needs_revision", bool(payload.get("unsupported_claims", [])))),
    )


def _json_from_text(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return {}


def _extract_claims(draft: str, retrieved: list[RetrievalResult]) -> list[Claim]:
    known_ids = {result.chunk.id for result in retrieved}
    claims: list[Claim] = []
    for sentence in re.split(r"(?<=[.!?])\s+", draft):
        cleaned = sentence.strip()
        if len(cleaned) < 30:
            continue
        cited_ids = [chunk_id for chunk_id in known_ids if f"[{chunk_id}]" in cleaned or chunk_id in cleaned]
        claims.append(Claim(text=cleaned, evidence_ids=cited_ids, confidence=0.8 if cited_ids else 0.35))
    return claims[:12]


def _format_plan(plan: list[ResearchTask]) -> str:
    return "\n".join(f"- {task.question} ({task.rationale})" for task in plan)


def _format_contexts(results: list[RetrievalResult]) -> str:
    return "\n\n".join(
        f"[{result.chunk.id}] source={result.chunk.source} score={result.score:.4f}\n{result.chunk.text}"
        for result in results
    )


def _contexts(results: list[RetrievalResult]) -> list[str]:
    return [result.chunk.text for result in results]


def _format_final_report(state: AgentState, evaluation) -> str:
    critique = state.get("critique")
    retrieved = state.get("retrieved", [])
    citations = "\n".join(
        f"- [{result.chunk.id}] {result.chunk.source} ({result.reason}, score={result.score:.4f})"
        for result in retrieved
    )
    critique_text = json.dumps(asdict(critique), indent=2) if critique else "{}"
    eval_text = json.dumps(asdict(evaluation), indent=2)
    return f"""# Deep Research Report

## Query
{state["query"]}

## Research Plan
{_format_plan(state.get("plan", []))}

## Answer
{state.get("draft_report", "")}

## Retrieved Sources
{citations or "- No sources retrieved."}

## Self-Critique
{critique_text}

## Lightweight Reliability Metrics
{eval_text}
"""
