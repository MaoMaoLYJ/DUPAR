from __future__ import annotations

import unittest

import numpy as np

from dupar.cross_turn_evidence_cache import CrossTurnEvidenceCache
from dupar.data_types import RetrievalResult, RetrievalSource, TextChunk
from dupar.static_chunk_relation_graph import StaticChunkRelationGraph


def evidence(chunk_id: int) -> RetrievalResult:
    return RetrievalResult(
        chunk=TextChunk(chunk_id, f"chunk-{chunk_id}"),
        score=0.0,
        source=RetrievalSource.FUSED_FULL_INDEX,
        metric="squared_l2",
    )


class CrossTurnEvidenceCacheTest(unittest.TestCase):
    def test_rebuild_replaces_instead_of_unions(self) -> None:
        graph = StaticChunkRelationGraph({0: {1}, 1: {0}, 2: {3}, 3: {2}}, range(4))
        first = CrossTurnEvidenceCache.rebuild([evidence(0)], graph=graph, capacity=4)
        second = CrossTurnEvidenceCache.rebuild([evidence(2)], graph=graph, capacity=4)
        self.assertEqual(first.chunk_ids, (0, 1))
        self.assertEqual(second.chunk_ids, (2, 3))
        self.assertFalse(set(first.chunk_ids) & set(second.chunk_ids))

    def test_rebuild_deduplicates_and_caps_expansion(self) -> None:
        graph = StaticChunkRelationGraph({0: {1, 2, 3}}, range(4))
        cache = CrossTurnEvidenceCache.rebuild(
            [evidence(0), evidence(0)], graph=graph, capacity=2
        )
        self.assertEqual(len(cache.chunk_ids), 2)
        self.assertEqual(len(set(cache.chunk_ids)), 2)
        self.assertTrue(set(cache.chunk_ids).issubset({0, 1, 2, 3}))


if __name__ == "__main__":
    unittest.main()
