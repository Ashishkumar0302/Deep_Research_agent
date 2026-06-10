import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "offline"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4.1-mini"
    db_path: Path = Path("data/memory.sqlite")
    vector_path: Path = Path("data/vector_store")
    chunk_size: int = 900
    chunk_overlap: int = 150
    retrieval_k: int = 8
    rerank_k: int = 5


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings(
        llm_provider=os.getenv("DEEP_RESEARCH_LLM_PROVIDER", "offline"),
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
        db_path=Path(os.getenv("DEEP_RESEARCH_DB_PATH", "data/memory.sqlite")),
        vector_path=Path(os.getenv("DEEP_RESEARCH_VECTOR_PATH", "data/vector_store")),
        chunk_size=int(os.getenv("DEEP_RESEARCH_CHUNK_SIZE", "900")),
        chunk_overlap=int(os.getenv("DEEP_RESEARCH_CHUNK_OVERLAP", "150")),
        retrieval_k=int(os.getenv("DEEP_RESEARCH_RETRIEVAL_K", "8")),
        rerank_k=int(os.getenv("DEEP_RESEARCH_RERANK_K", "5")),
    )
