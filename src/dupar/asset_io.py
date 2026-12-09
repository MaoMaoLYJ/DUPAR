"""Portable loaders for the text chunks and pre-computed document vectors."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data_types import TextChunk


def load_text_chunks(path: str | Path) -> list[TextChunk]:
    chunks: list[TextChunk] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            chunk_id = int(item["chunk_id"])
            metadata = {key: value for key, value in item.items() if key not in {"chunk_id", "text"}}
            chunks.append(TextChunk(chunk_id=chunk_id, text=str(item["text"]), metadata=metadata))
    chunks.sort(key=lambda chunk: chunk.chunk_id)
    expected = list(range(len(chunks)))
    actual = [chunk.chunk_id for chunk in chunks]
    if actual != expected:
        raise ValueError("text chunk IDs must be contiguous and match document-vector rows")
    return chunks


def load_document_embeddings(path: str | Path) -> np.ndarray:
    embeddings = np.load(Path(path), allow_pickle=False)
    if embeddings.ndim != 2:
        raise ValueError("document embeddings must have shape [num_chunks, embedding_dim]")
    return np.asarray(embeddings, dtype=np.float32)
