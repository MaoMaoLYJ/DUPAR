"""Run two synthetic-vector turns to verify slow→cache-refresh→fast causality."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any, Sequence

from dupar import (
    ConversationState,
    DualPathRetrievalController,
    NormalizedTextIndex,
    PrecomputedAudioEncoder,
    PrecomputedTextEncoder,
    RetrievalConfig,
    SpeechRetriever,
    StaticChunkRelationGraph,
    TranscriptRetriever,
)
from dupar.asset_io import load_document_embeddings, load_text_chunks


class DemoHistoryConditionedASR:
    def __init__(self) -> None:
        self.call_count = 0

    async def transcribe(self, speech_query: Any, history: Sequence[tuple[str, str]]) -> str:
        self.call_count += 1
        await asyncio.sleep(0)
        return "turn-one" if self.call_count == 1 else "turn-two"


async def run_demo(asset_dir: Path) -> None:
    embeddings = load_document_embeddings(asset_dir / "document_embeddings.npy")
    chunks = load_text_chunks(asset_dir / "text_chunks.jsonl")
    text_index = NormalizedTextIndex(embeddings, chunks)
    graph = StaticChunkRelationGraph.from_json(asset_dir / "static_chunk_relation_graph.json")
    asr = DemoHistoryConditionedASR()
    text_encoder = PrecomputedTextEncoder(
        {"turn-one": embeddings[0], "turn-two": embeddings[0]}
    )
    controller = DualPathRetrievalController(
        speech_retriever=SpeechRetriever(PrecomputedAudioEncoder(), text_index),
        transcript_retriever=TranscriptRetriever(text_encoder, text_index),
        chunk_relation_graph=graph,
        asr=asr,
        config=RetrievalConfig(),
    )
    state = ConversationState()

    first = await controller.retrieve_turn(embeddings[0], state)
    assert first.route.value == "slow"
    await controller.finalize_turn(first, state, assistant_response="demo answer one")
    assert first.next_cache_chunk_ids
    next_target = next(
        chunk_id for chunk_id in first.next_cache_chunk_ids if chunk_id != first.evidence[0].chunk_id
    )

    second = await controller.retrieve_turn(embeddings[next_target], state)
    assert second.route.value == "fast"
    await controller.finalize_turn(second, state, assistant_response="demo answer two")
    background_transcript = second.transcript

    print(f"turn 1 route: {first.route.value}")
    print(f"turn 1 evidence: {[result.chunk_id for result in first.evidence]}")
    print(f"turn 2 cache size: {len(first.next_cache_chunk_ids)}")
    print(f"turn 2 route: {second.route.value}")
    print(f"turn 2 confidence: {second.fast_confidence:.4f}")
    print(f"turn 2 evidence: {[result.chunk_id for result in second.evidence]}")
    print(f"background transcript retained for history: {background_transcript!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "assets" / "demo",
    )
    args = parser.parse_args()
    asyncio.run(run_demo(args.asset_dir))


if __name__ == "__main__":
    main()
