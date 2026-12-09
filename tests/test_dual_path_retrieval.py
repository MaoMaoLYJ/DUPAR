from __future__ import annotations

import asyncio
import unittest
from typing import Any, Sequence

import numpy as np

from dupar import (
    ConversationState,
    CrossTurnEvidenceCache,
    DualPathRetrievalController,
    NormalizedTextIndex,
    PrecomputedAudioEncoder,
    PrecomputedTextEncoder,
    RetrievalConfig,
    Route,
    SpeechRetriever,
    StaticChunkRelationGraph,
    TextChunk,
    TranscriptRetriever,
)


class StubASR:
    def __init__(self) -> None:
        self.calls = 0

    async def transcribe(self, speech_query: Any, history: Sequence[tuple[str, str]]) -> str:
        self.calls += 1
        await asyncio.sleep(0)
        return "first" if self.calls == 1 else "second"


class EmptyASR:
    async def transcribe(self, speech_query: Any, history: Sequence[tuple[str, str]]) -> str:
        await asyncio.sleep(0)
        return ""


class DualPathRetrievalTest(unittest.IsolatedAsyncioTestCase):
    async def test_first_turn_slow_then_cache_hit_fast(self) -> None:
        embeddings = np.eye(3, dtype=np.float32)
        chunks = [TextChunk(index, f"chunk-{index}") for index in range(3)]
        index = NormalizedTextIndex(embeddings, chunks)
        graph = StaticChunkRelationGraph({0: {1}, 1: {0}, 2: set()}, range(3))
        asr = StubASR()
        controller = DualPathRetrievalController(
            speech_retriever=SpeechRetriever(PrecomputedAudioEncoder(), index),
            transcript_retriever=TranscriptRetriever(
                PrecomputedTextEncoder({"first": embeddings[0], "second": embeddings[1]}), index
            ),
            chunk_relation_graph=graph,
            asr=asr,
            config=RetrievalConfig(
                retrieval_depth=3,
                fast_confidence_threshold=0.75,
                full_index_max_squared_l2=0.8,
                evidence_cache_capacity=2,
            ),
        )
        state = ConversationState()

        first = await controller.retrieve_turn(embeddings[0], state)
        self.assertIs(first.route, Route.SLOW)
        self.assertEqual([item.chunk_id for item in first.evidence], [0])
        self.assertTrue(state.cross_turn_evidence_cache.is_empty)
        await controller.finalize_turn(first, state, assistant_response="answer-one")
        self.assertEqual(state.cross_turn_evidence_cache.chunk_ids, (0, 1))

        second = await controller.retrieve_turn(embeddings[1], state)
        self.assertIs(second.route, Route.FAST)
        self.assertEqual(second.evidence[0].chunk_id, 1)
        self.assertAlmostEqual(second.fast_confidence or 0.0, 1.0)
        await controller.finalize_turn(second, state, assistant_response="answer-two")
        self.assertEqual(second.transcript, "second")
        self.assertEqual(asr.calls, 2)
        self.assertEqual(
            state.history,
            [
                ("user", "first"),
                ("assistant", "answer-one"),
                ("user", "second"),
                ("assistant", "answer-two"),
            ],
        )

    async def test_empty_slow_result_preserves_upstream_cache(self) -> None:
        embeddings = np.eye(2, dtype=np.float32)
        chunks = [TextChunk(index, f"chunk-{index}") for index in range(2)]
        index = NormalizedTextIndex(embeddings, chunks)
        controller = DualPathRetrievalController(
            speech_retriever=SpeechRetriever(PrecomputedAudioEncoder(), index),
            transcript_retriever=TranscriptRetriever(PrecomputedTextEncoder({}), index),
            chunk_relation_graph=StaticChunkRelationGraph({0: set(), 1: set()}, range(2)),
            asr=EmptyASR(),
            config=RetrievalConfig(
                retrieval_depth=1,
                fast_confidence_threshold=0.75,
                full_index_max_squared_l2=0.01,
                evidence_cache_capacity=2,
            ),
        )
        state = ConversationState(
            cross_turn_evidence_cache=CrossTurnEvidenceCache([0])
        )

        decision = await controller.retrieve_turn(np.array([-1.0, 0.0]), state)

        self.assertIs(decision.route, Route.SLOW)
        self.assertFalse(decision.evidence)
        await controller.finalize_turn(decision, state, assistant_response="fallback")
        self.assertEqual(state.cross_turn_evidence_cache.chunk_ids, (0,))


if __name__ == "__main__":
    unittest.main()
