import argparse
from pathlib import Path

from deep_research_agent.agents import build_graph
from deep_research_agent.agents.nodes import NodeContext
from deep_research_agent.config import get_settings
from deep_research_agent.ingestion import load_documents
from deep_research_agent.llm import build_llm
from deep_research_agent.memory import MemoryStore
from deep_research_agent.retrieval.store import LocalVectorStore


def ingest(path: Path) -> None:
    settings = get_settings()
    chunks = load_documents(path, settings.chunk_size, settings.chunk_overlap)
    store = LocalVectorStore(settings.vector_path)
    store.add(chunks)
    print(f"Indexed {len(chunks)} chunks from {path}")


def ask(query: str) -> None:
    settings = get_settings()
    context = NodeContext(
        settings=settings,
        llm=build_llm(settings),
        vector_store=LocalVectorStore(settings.vector_path),
        memory=MemoryStore(settings.db_path),
    )
    graph = build_graph(context)
    result = graph.invoke({"query": query})
    print(result["final_report"])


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

    ask_parser = subparsers.add_parser("ask", help="Run a deep research query")
    ask_parser.add_argument("query")

    memory_parser = subparsers.add_parser("memory", help="Show recent memory")
    memory_parser.add_argument("--limit", type=int, default=5)

    args = parser.parse_args()
    if args.command == "ingest":
        ingest(args.path)
    elif args.command == "ask":
        ask(args.query)
    elif args.command == "memory":
        memory(args.limit)
