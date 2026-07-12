import json
from abc import ABC, abstractmethod
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from deep_research_agent.schema import DocumentChunk, RetrievalResult


class Embedder:
    def __init__(self, model_name: str) -> None:
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype="float32")


class VectorStore(ABC):
    @abstractmethod
    def add(self, chunks: list[DocumentChunk]) -> None:
        raise NotImplementedError

    @abstractmethod
    def load(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def search(self, query: str, k: int) -> list[RetrievalResult]:
        raise NotImplementedError

    @property
    @abstractmethod
    def chunks(self) -> list[DocumentChunk]:
        raise NotImplementedError


class FaissVectorStore(VectorStore):
    def __init__(self, path: Path, embedder: Embedder) -> None:
        self.path = path
        self.embedder = embedder
        self._chunks: list[DocumentChunk] = []
        self.index = None

    @property
    def chunks(self) -> list[DocumentChunk]:
        if not self._chunks:
            self.load()
        return self._chunks

    def add(self, chunks: list[DocumentChunk]) -> None:
        import faiss

        self._chunks = chunks
        embeddings = self.embedder.encode([chunk.text for chunk in chunks])
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        self._save_chunks()
        self.path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.path / "faiss.index"))

    def load(self) -> None:
        import faiss

        chunks_file = self.path / "chunks.json"
        index_file = self.path / "faiss.index"
        if not chunks_file.exists() or not index_file.exists():
            return
        payload = json.loads(chunks_file.read_text(encoding="utf-8"))
        self._chunks = [DocumentChunk(**item) for item in payload]
        self.index = faiss.read_index(str(index_file))

    def search(self, query: str, k: int) -> list[RetrievalResult]:
        if self.index is None:
            self.load()
        if self.index is None or not self._chunks:
            return []
        query_vector = self.embedder.encode([query])
        scores, indices = self.index.search(query_vector, min(k, len(self._chunks)))
        return [
            RetrievalResult(
                chunk=self._chunks[int(idx)],
                score=float(score),
                reason="dense-faiss",
                rank=rank + 1,
            )
            for rank, (idx, score) in enumerate(zip(indices[0], scores[0]))
            if idx >= 0
        ]

    def _save_chunks(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        payload = [asdict(chunk) for chunk in self._chunks]
        (self.path / "chunks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


class ChromaVectorStore(VectorStore):
    def __init__(self, path: Path, embedder: Embedder) -> None:
        self.path = path
        self.embedder = embedder
        self._chunks: list[DocumentChunk] = []
        self.collection_name = "deep_research_chunks"

    @property
    def chunks(self) -> list[DocumentChunk]:
        if not self._chunks:
            self.load()
        return self._chunks

    def add(self, chunks: list[DocumentChunk]) -> None:
        import chromadb

        self._chunks = chunks
        self.path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.path / "chroma"))
        try:
            client.delete_collection(self.collection_name)
        except Exception:
            pass
        collection = client.get_or_create_collection(self.collection_name)
        embeddings = self.embedder.encode([chunk.text for chunk in chunks]).tolist()
        collection.add(
            ids=[chunk.id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[{"source": chunk.source, **chunk.metadata} for chunk in chunks],
        )
        self._save_chunks()

    def load(self) -> None:
        chunks_file = self.path / "chunks.json"
        if not chunks_file.exists():
            return
        payload = json.loads(chunks_file.read_text(encoding="utf-8"))
        self._chunks = [DocumentChunk(**item) for item in payload]

    def search(self, query: str, k: int) -> list[RetrievalResult]:
        import chromadb

        self.load()
        if not self._chunks:
            return []
        client = chromadb.PersistentClient(path=str(self.path / "chroma"))
        collection = client.get_or_create_collection(self.collection_name)
        query_vector = self.embedder.encode([query])[0].tolist()
        response = collection.query(query_embeddings=[query_vector], n_results=min(k, len(self._chunks)))
        id_to_chunk = {chunk.id: chunk for chunk in self._chunks}
        ids = response.get("ids", [[]])[0]
        distances = response.get("distances", [[]])[0]
        results = []
        for rank, chunk_id in enumerate(ids):
            distance = distances[rank] if rank < len(distances) else 0.0
            results.append(
                RetrievalResult(
                    chunk=id_to_chunk[chunk_id],
                    score=float(1.0 / (1.0 + distance)),
                    reason="dense-chroma",
                    rank=rank + 1,
                )
            )
        return results

    def _save_chunks(self) -> None:
        payload = [asdict(chunk) for chunk in self._chunks]
        (self.path / "chunks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def build_vector_store(backend: str, path: Path, embedder: Embedder) -> VectorStore:
    normalized = backend.lower()
    if normalized == "faiss":
        return FaissVectorStore(path / "faiss", embedder)
    if normalized == "chroma":
        return ChromaVectorStore(path / "chroma", embedder)
    raise ValueError(f"Unsupported vector backend: {backend}")
