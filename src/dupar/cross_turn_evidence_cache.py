"""Cross-turn evidence cache from the most recent successful refresh."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .data_types import RetrievalResult, RetrievalSource
from .static_chunk_relation_graph import StaticChunkRelationGraph
from .vector_index import NormalizedTextIndex


class CrossTurnEvidenceCache:
    """A bounded view of rows in the fixed full text index."""

    def __init__(self, chunk_ids: Sequence[int] = ()):
        self._chunk_ids = tuple(dict.fromkeys(int(chunk_id) for chunk_id in chunk_ids))

    @property
    def chunk_ids(self) -> tuple[int, ...]:
        return self._chunk_ids

    @property
    def is_empty(self) -> bool:
        return not self._chunk_ids

    def search(
        self, query_embedding: np.ndarray, *, index: NormalizedTextIndex, top_k: int
    ) -> list[RetrievalResult]:
        if self.is_empty:
            return []
        return index.search_cosine(
            query_embedding,
            top_k=top_k,
            candidate_ids=self._chunk_ids,
            source=RetrievalSource.CROSS_TURN_EVIDENCE_CACHE,
        )

    @classmethod
    def rebuild(
        cls,
        evidence: Sequence[RetrievalResult],
        *,
        graph: StaticChunkRelationGraph,
        capacity: int,
    ) -> "CrossTurnEvidenceCache":
        """Build a new cache; the old cache is never unioned into the result."""

        if not evidence:
            return cls()
        seed_ids = [result.chunk_id for result in evidence]
        return cls(graph.expand_one_hop(seed_ids, capacity=capacity))
