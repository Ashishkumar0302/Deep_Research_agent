import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None = None
    openai_model: str = "gpt-4.1-mini"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    vector_backend: str = "faiss"
    db_path: Path = Path("data/memory.sqlite")
    vector_path: Path = Path("data/vector_store")
    chunk_size: int = 500
    chunk_overlap: int = 50
    retrieval_k: int = 20
    rerank_k: int = 5
    rrf_k: int = 60


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        reranker_model=os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        vector_backend=os.getenv("VECTOR_BACKEND", "faiss"),
        db_path=Path(os.getenv("DEEP_RESEARCH_DB_PATH", "data/memory.sqlite")),
        vector_path=Path(os.getenv("DEEP_RESEARCH_VECTOR_PATH", "data/vector_store")),
        chunk_size=int(os.getenv("DEEP_RESEARCH_CHUNK_SIZE", "500")),
        chunk_overlap=int(os.getenv("DEEP_RESEARCH_CHUNK_OVERLAP", "50")),
        retrieval_k=int(os.getenv("DEEP_RESEARCH_RETRIEVAL_K", "20")),
        rerank_k=int(os.getenv("DEEP_RESEARCH_RERANK_K", "5")),
        rrf_k=int(os.getenv("DEEP_RESEARCH_RRF_K", "60")),
    )
