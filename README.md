# LLM Operating System for Deep Research

A compact deep-research agent that demonstrates modern GenAI system design:
planning, hybrid retrieval, reranking, critique, verification, memory, and
evaluation.

The first version is intentionally CLI-first so the core architecture is easy to
demo and discuss in interviews.

## Architecture

```text
User Query
  -> Planner
  -> Hybrid Retriever
  -> Reranker
  -> Researcher
  -> Critic
  -> Verifier
  -> Memory Writer
  -> Synthesizer
```

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Add documents to `data/docs/` as `.txt`, `.md`, or `.pdf` files.

```powershell
python -m deep_research_agent ingest data/docs
python -m deep_research_agent ask "Analyze why NVIDIA dominates AI infrastructure"
```

The app works without an LLM API key by using deterministic local heuristics.
For stronger reports, set an OpenAI-compatible key:

```powershell
$env:OPENAI_API_KEY="..."
$env:DEEP_RESEARCH_LLM_PROVIDER="openai"
```

## What This Demonstrates

- RAG over local documents
- Hybrid sparse + dense retrieval
- Second-stage reranking
- Agentic planning with LangGraph
- Self-critique and verification
- Long-term memory in SQLite
- Lightweight evaluation metrics
- Structured outputs and citations

## Suggested Demo Query

```powershell
python -m deep_research_agent ask "Analyze why NVIDIA dominates AI infrastructure"
```

## Project Layout

```text
deep_research_agent/
  agents/        LangGraph nodes
  ingestion/     document loading and chunking
  retrieval/     vector, BM25, hybrid, reranking
  llm/           LLM abstraction and offline fallback
  memory/        SQLite memory
  evals/         reliability metrics
  app.py         CLI commands
```

