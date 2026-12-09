from __future__ import annotations

import unittest

import numpy as np

from dupar.data_types import RetrievalResult, RetrievalSource, TextChunk
from dupar.vector_index import NormalizedTextIndex, fuse_full_index_results


def result(chunk_id: int, distance: float, source: RetrievalSource) -> RetrievalResult:
    return RetrievalResult(
        chunk=TextChunk(chunk_id, f"chunk-{chunk_id}"),
        score=distance,
        source=source,
        metric="squared_l2",
    )


class FullIndexFusionTest(unittest.TestCase):
    def test_duplicate_keeps_lower_distance(self) -> None:
        speech = [
            result(0, 0.30, RetrievalSource.SPEECH_FULL_INDEX),
            result(1, 0.20, RetrievalSource.SPEECH_FULL_INDEX),
        ]
        transcript = [
            result(0, 0.10, RetrievalSource.TRANSCRIPT_FULL_INDEX),
            result(2, 0.15, RetrievalSource.TRANSCRIPT_FULL_INDEX),
        ]
        fused = fuse_full_index_results((speech, transcript), top_k=3)
        self.assertEqual([item.chunk_id for item in fused], [0, 2, 1])
        self.assertEqual(fused[0].score, 0.10)
        self.assertTrue(all(item.source is RetrievalSource.FUSED_FULL_INDEX for item in fused))

    def test_equal_scores_preserve_branch_insertion_order(self) -> None:
        speech = [result(2, 0.10, RetrievalSource.SPEECH_FULL_INDEX)]
        transcript = [result(1, 0.10, RetrievalSource.TRANSCRIPT_FULL_INDEX)]
        fused = fuse_full_index_results((speech, transcript), top_k=2)
        self.assertEqual([item.chunk_id for item in fused], [2, 1])

    def test_retrieved_text_matches_upstream_500_character_limit(self) -> None:
        index = NormalizedTextIndex(
            np.eye(2, dtype=np.float32),
            [TextChunk(0, "x" * 700), TextChunk(1, "short")],
        )
        retrieved = index.search_squared_l2(
            np.array([1.0, 0.0], dtype=np.float32),
            top_k=1,
            source=RetrievalSource.SPEECH_FULL_INDEX,
        )
        self.assertEqual(len(retrieved[0].chunk.text), 500)


if __name__ == "__main__":
    unittest.main()
