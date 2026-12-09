"""Portable exact search over normalized text-chunk embeddings."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from .data_types import RetrievalResult, RetrievalSource, TextChunk


def normalize_vector(vector: np.ndarray) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(array))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("query embedding must have a finite, non-zero norm")
    return array / norm


class NormalizedTextIndex:
    """Exact NumPy equivalent of the final normalized FAISS flat index."""

    def __init__(self, embeddings: np.ndarray, chunks: Sequence[TextChunk], *, atol: float = 1e-4):
        matrix = np.asarray(embeddings, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError("embeddings must have shape [num_chunks, embedding_dim]")
        if matrix.shape[0] != len(chunks):
            raise ValueError("embedding rows and text chunks must have equal length")
        if [chunk.chunk_id for chunk in chunks] != list(range(len(chunks))):
            raise ValueError("chunk_id must equal the corresponding embedding row")
        norms = np.linalg.norm(matrix, axis=1)
        if not np.allclose(norms, 1.0, atol=atol):
            raise ValueError("document embeddings must be L2-normalized")
        self.embeddings = matrix
        self.chunks = tuple(chunks)
        self.dimension = int(matrix.shape[1])

    def _validate_query(self, query_embedding: np.ndarray) -> np.ndarray:
        query = normalize_vector(query_embedding)
        if query.shape[0] != self.dimension:
            raise ValueError(f"expected query dimension {self.dimension}, received {query.shape[0]}")
        return query

    def search_cosine(
        self,
        query_embedding: np.ndarray,
        *,
        top_k: int,
        candidate_ids: Sequence[int] | None = None,
        source: RetrievalSource,
    ) -> list[RetrievalResult]:
        query = self._validate_query(query_embedding)
        ids = np.arange(len(self.chunks), dtype=np.int64) if candidate_ids is None else np.asarray(candidate_ids, dtype=np.int64)
        if ids.size == 0:
            return []
        if ids.min() < 0 or ids.max() >= len(self.chunks):
            raise IndexError("candidate chunk ID is outside the document index")
        scores = self.embeddings[ids] @ query
        order = np.argsort(scores)[::-1][: min(top_k, ids.size)]
        results: list[RetrievalResult] = []
        for position in order:
            chunk = self.chunks[int(ids[position])]
            if not chunk.text:
                continue
            results.append(
                RetrievalResult(
                    chunk=TextChunk(chunk.chunk_id, chunk.text[:500], chunk.metadata),
                    score=float(scores[position]),
                    source=source,
                    metric="cosine",
                )
            )
        return results

    def search_squared_l2(
        self,
        query_embedding: np.ndarray,
        *,
        top_k: int,
        source: RetrievalSource,
        max_distance: float | None = None,
    ) -> list[RetrievalResult]:
        query = self._validate_query(query_embedding)
        distances = np.sum((self.embeddings - query[None, :]) ** 2, axis=1)
        order = np.argsort(distances)[: min(top_k, len(self.chunks))]
        results: list[RetrievalResult] = []
        for chunk_id in order:
            score = float(distances[chunk_id])
            if max_distance is not None and score > max_distance:
                continue
            chunk = self.chunks[int(chunk_id)]
            if not chunk.text:
                continue
            results.append(
                RetrievalResult(
                    chunk=TextChunk(chunk.chunk_id, chunk.text[:500], chunk.metadata),
                    score=score,
                    source=source,
                    metric="squared_l2",
                )
            )
        return results

    def vectors(self, chunk_ids: Sequence[int]) -> np.ndarray:
        return self.embeddings[np.asarray(chunk_ids, dtype=np.int64)].copy()


def fuse_full_index_results(
    branches: Iterable[Sequence[RetrievalResult]], *, top_k: int
) -> list[RetrievalResult]:
    """Fuse speech and transcript rankings in their shared squared-L2 space."""

    best_by_chunk: dict[int, RetrievalResult] = {}
    for branch in branches:
        for result in branch:
            if result.metric != "squared_l2":
                raise ValueError("full-index fusion requires squared-L2 scores")
            previous = best_by_chunk.get(result.chunk_id)
            if previous is None or result.score < previous.score:
                best_by_chunk[result.chunk_id] = result
    ranked = sorted(best_by_chunk.values(), key=lambda result: result.score)
    return [
        RetrievalResult(
            chunk=result.chunk,
            score=result.score,
            source=RetrievalSource.FUSED_FULL_INDEX,
            metric=result.metric,
        )
        for result in ranked[:top_k]
    ]
