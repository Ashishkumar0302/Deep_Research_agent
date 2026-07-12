# LLM Operating System for Deep Research

A CLI-first deep research pipeline for demonstrating production GenAI fundamentals:
planning, hybrid retrieval, cross-encoder reranking, grounded synthesis,
self-critique, and RAGAS evaluation.

```text
Query
  -> Planner
  -> Dense Retrieval + BM25
  -> Reciprocal Rank Fusion
  -> Cross-Encoder Rerank
  -> Synthesis
  -> Self-Critique
  -> Optional Corrective Synthesis
  -> RAGAS Evaluation
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create `.env` from `.env.example` and set:

```powershell
$env:OPENAI_API_KEY="..."
$env:OPENAI_MODEL="gpt-4.1-mini"
$env:VECTOR_BACKEND="faiss"
```

Defaults:

- `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`
- `RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2`
- `VECTOR_BACKEND=faiss`
- `DEEP_RESEARCH_RETRIEVAL_K=20`
- `DEEP_RESEARCH_RERANK_K=5`

## Run

Add `.pdf`, `.md`, or `.txt` files under `data/docs/`, then index them:

```powershell
python -m deep_research_agent ingest data/docs --backend faiss
```

Ask a full-pipeline question:

```powershell
python -m deep_research_agent ask "Analyze why NVIDIA dominates AI infrastructure"
```

Run ablations:

```powershell
python -m deep_research_agent ask "Analyze why NVIDIA dominates AI infrastructure" --retrieval dense --rerank false --critique false
python -m deep_research_agent ask "Analyze why NVIDIA dominates AI infrastructure" --retrieval hybrid --rerank false --critique false
python -m deep_research_agent ask "Analyze why NVIDIA dominates AI infrastructure" --retrieval hybrid --rerank true --critique true
```

Use Chroma instead of FAISS:

```powershell
python -m deep_research_agent ingest data/docs --backend chroma
python -m deep_research_agent ask "Analyze why NVIDIA dominates AI infrastructure" --backend chroma
```

## Evaluation

The sample eval set is `data/evals/nvidia_questions.jsonl`.

```powershell
python -m deep_research_agent eval --variant dense
python -m deep_research_agent eval --variant hybrid
python -m deep_research_agent eval --variant hybrid-rerank
python -m deep_research_agent eval --variant full
```

Each run writes a JSON file under `data/reports/` and prints a markdown table.

| Variant | Faithfulness | Answer Relevancy | Context Precision |
| --- | ---: | ---: | ---: |
| dense-only | TBD | TBD | TBD |
| hybrid | TBD | TBD | TBD |
| hybrid + rerank | TBD | TBD | TBD |
| full + critique | TBD | TBD | TBD |

## Resume-Accurate Scope

- LangGraph workflow for planner, retrieval, rerank, synthesis, critique, and finalize nodes.
- Hybrid retrieval using dense vector search plus BM25 with reciprocal rank fusion.
- Dense vector backend adapters for FAISS and Chroma.
- Cross-encoder reranking with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- OpenAI-powered planning, synthesis, and self-critique.
- RAGAS evaluation for faithfulness, answer relevancy, and context precision.

## Current Non-Goals

Memory, Streamlit, quantization, vLLM, fine-tuning, and multi-model comparisons are
intentionally skipped for this sprint so the core pipeline remains defensible.
