import argparse
import json
from pathlib import Path

from deep_research_agent.agents import build_graph
from deep_research_agent.agents.nodes import NodeContext
from deep_research_agent.config import Settings, get_settings
from deep_research_agent.evals import markdown_results_table, run_ragas_evaluation
from deep_research_agent.ingestion import load_documents
from deep_research_agent.llm import build_llm
from deep_research_agent.memory import MemoryStore
from deep_research_agent.retrieval import Embedder, build_vector_store


def ingest(path: Path, backend: str | None = None) -> None:
    settings = get_settings()
    backend = backend or settings.vector_backend
    chunks = load_documents(path, settings.chunk_size, settings.chunk_overlap)
    store = build_vector_store(backend, settings.vector_path, Embedder(settings.embedding_model))
    store.add(chunks)
    print(f"Indexed {len(chunks)} chunks from {path} into {backend}")


def ask(
    query: str,
    retrieval: str = "hybrid",
    rerank: bool = True,
    critique: bool = True,
    backend: str | None = None,
) -> dict:
    settings = get_settings()
    backend = backend or settings.vector_backend
    context = NodeContext(
        settings=settings,
        llm=build_llm(settings),
        vector_store=build_vector_store(backend, settings.vector_path, Embedder(settings.embedding_model)),
        memory=MemoryStore(settings.db_path),
    )
    graph = build_graph(context)
    result = graph.invoke(
        {
            "query": query,
            "retrieval_mode": retrieval,
            "use_rerank": rerank,
            "use_critique": critique,
            "revision_count": 0,
        }
    )
    print(result["final_report"])
    return result


def eval_pipeline(variant: str, dataset_path: Path, backend: str | None = None) -> None:
    rows = []
    for item in _read_jsonl(dataset_path):
        run = ask(
            item["question"],
            retrieval=_variant_retrieval(variant),
            rerank=variant in {"hybrid-rerank", "full"},
            critique=variant == "full",
            backend=backend,
        )
        rows.append(
            {
                "question": item["question"],
                "answer": run["draft_report"],
                "contexts": run.get("contexts", []),
                "ground_truth": item["reference_answer"],
            }
        )

    output_path = Path("data/reports") / f"ragas_results_{variant}.json"
    scores = run_ragas_evaluation(rows, output_path)
    print(markdown_results_table({"variant": variant, **scores}))
    print(f"\nWrote {output_path}")


def memory(limit: int) -> None:
    settings = get_settings()
    store = MemoryStore(settings.db_path)
    for idx, (query, summary) in enumerate(store.recent(limit), start=1):
        print(f"{idx}. {query}")
        print(summary[:500] + "\n")


def app() -> None:
    parser = argparse.ArgumentParser(description="LLM Operating System for Deep Research")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Index local documents")
    ingest_parser.add_argument("path", type=Path)
    ingest_parser.add_argument("--backend", choices=["faiss", "chroma"], default=None)

    ask_parser = subparsers.add_parser("ask", help="Run a deep research query")
    ask_parser.add_argument("query")
    ask_parser.add_argument("--retrieval", choices=["dense", "hybrid"], default="hybrid")
    ask_parser.add_argument("--rerank", type=_bool, default=True)
    ask_parser.add_argument("--critique", type=_bool, default=True)
    ask_parser.add_argument("--backend", choices=["faiss", "chroma"], default=None)

    eval_parser = subparsers.add_parser("eval", help="Run RAGAS evaluation")
    eval_parser.add_argument("--variant", choices=["dense", "hybrid", "hybrid-rerank", "full"], required=True)
    eval_parser.add_argument("--dataset", type=Path, default=Path("data/evals/nvidia_questions.jsonl"))
    eval_parser.add_argument("--backend", choices=["faiss", "chroma"], default=None)

    memory_parser = subparsers.add_parser("memory", help="Show recent memory")
    memory_parser.add_argument("--limit", type=int, default=5)

    args = parser.parse_args()
    if args.command == "ingest":
        ingest(args.path, args.backend)
    elif args.command == "ask":
        ask(args.query, args.retrieval, args.rerank, args.critique, args.backend)
    elif args.command == "eval":
        eval_pipeline(args.variant, args.dataset, args.backend)
    elif args.command == "memory":
        memory(args.limit)


def _bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("Expected true or false")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _variant_retrieval(variant: str) -> str:
    if variant == "dense":
        return "dense"
    return "hybrid"
