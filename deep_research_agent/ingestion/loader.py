from pathlib import Path

from pypdf import PdfReader

from deep_research_agent.schema import DocumentChunk


def load_documents(path: Path, chunk_size: int, overlap: int) -> list[DocumentChunk]:
    files = _iter_supported_files(path)
    chunks: list[DocumentChunk] = []
    for file_path in files:
        text = _read_file(file_path)
        chunks.extend(_chunk_text(text, file_path, chunk_size, overlap))
    return chunks


def _iter_supported_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(
        file_path
        for file_path in path.rglob("*")
        if file_path.suffix.lower() in {".txt", ".md", ".pdf"}
    )


def _read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return path.read_text(encoding="utf-8", errors="ignore")


def _chunk_text(
    text: str,
    source: Path,
    chunk_size: int,
    overlap: int,
) -> list[DocumentChunk]:
    tokens = text.split()
    if not tokens:
        return []

    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    step = max(chunk_size - overlap, 1)
    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_text = " ".join(tokens[start:end])
        chunks.append(
            DocumentChunk(
                id=f"{source.name}:{idx}",
                source=str(source),
                text=chunk_text,
                metadata={
                    "chunk_index": idx,
                    "start_token": start,
                    "end_token": end,
                    "source_name": source.name,
                },
            )
        )
        if end == len(tokens):
            break
        start += step
        idx += 1
    return chunks
