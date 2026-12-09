"""Online dual-path routing, evidence commit, and next-turn cache refresh."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

from .config import RetrievalConfig
from .cross_turn_evidence_cache import CrossTurnEvidenceCache
from .data_types import Route, TurnDecision
from .speech_retriever import SpeechRetriever
from .static_chunk_relation_graph import StaticChunkRelationGraph
from .transcript_retriever import TranscriptRetriever
from .vector_index import fuse_full_index_results


class HistoryConditionedASR(Protocol):
    async def transcribe(self, speech_query: Any, history: Sequence[tuple[str, str]]) -> str: ...


@dataclass(slots=True)
class ConversationState:
    cross_turn_evidence_cache: CrossTurnEvidenceCache = field(default_factory=CrossTurnEvidenceCache)
    history: list[tuple[str, str]] = field(default_factory=list)


class DualPathRetrievalController:
    """DUPAR's paper-facing retrieval controller without product-only tools."""

    def __init__(
        self,
        *,
        speech_retriever: SpeechRetriever,
        transcript_retriever: TranscriptRetriever,
        chunk_relation_graph: StaticChunkRelationGraph | None,
        asr: HistoryConditionedASR,
        config: RetrievalConfig,
    ):
        self.speech_retriever = speech_retriever
        self.transcript_retriever = transcript_retriever
        self.chunk_relation_graph = chunk_relation_graph
        self.asr = asr
        self.config = config

    async def retrieve_turn(
        self, speech_query: Any, state: ConversationState
    ) -> TurnDecision:
        """Select one retrieval result; cache refresh occurs after the response."""

        transcript_task = asyncio.create_task(
            self._transcribe_safely(speech_query, tuple(state.history))
        )
        audio_embedding = await asyncio.to_thread(self.speech_retriever.encode_query, speech_query)

        fast_results = self.speech_retriever.retrieve_from_cache(
            audio_embedding,
            state.cross_turn_evidence_cache,
            top_k=self.config.retrieval_depth,
        )
        fast_confidence = fast_results[0].score if fast_results else None
        fast_hit = (
            not state.cross_turn_evidence_cache.is_empty
            and fast_confidence is not None
            and fast_confidence > self.config.fast_confidence_threshold
        )

        if fast_hit:
            evidence = fast_results
            route = Route.FAST
            transcript = None
            background_transcript = transcript_task
        else:
            transcript = await transcript_task
            try:
                speech_results = await asyncio.to_thread(
                    self.speech_retriever.retrieve_full_index,
                    audio_embedding,
                    top_k=self.config.retrieval_depth,
                    max_squared_l2=self.config.full_index_max_squared_l2,
                )
            except Exception:
                speech_results = []
            transcript_results = []
            if transcript:
                try:
                    transcript_results = await asyncio.wait_for(
                        asyncio.to_thread(
                            self.transcript_retriever.retrieve,
                            transcript,
                            top_k=self.config.retrieval_depth,
                            max_squared_l2=self.config.full_index_max_squared_l2,
                        ),
                        timeout=self.config.transcript_retrieval_timeout_seconds,
                    )
                except asyncio.TimeoutError:
                    transcript_results = []
            evidence = fuse_full_index_results(
                (speech_results, transcript_results), top_k=self.config.retrieval_depth
            )
            route = Route.SLOW
            background_transcript = None

        return TurnDecision(
            route=route,
            evidence=tuple(evidence),
            fast_confidence=fast_confidence,
            next_cache_chunk_ids=state.cross_turn_evidence_cache.chunk_ids,
            transcript=transcript,
            background_transcript=background_transcript,
        )

    async def finalize_turn(
        self,
        decision: TurnDecision,
        state: ConversationState,
        *,
        assistant_response: str,
    ) -> None:
        """Mirror the upstream post-response history and cache update order."""

        transcript = await decision.collect_background_transcript()
        state.history.append(("user", transcript if transcript else "[语音]"))
        state.history.append(("assistant", assistant_response))

        if decision.evidence and self.chunk_relation_graph is not None:
            state.cross_turn_evidence_cache = CrossTurnEvidenceCache.rebuild(
                decision.evidence,
                graph=self.chunk_relation_graph,
                capacity=self.config.evidence_cache_capacity,
            )
        decision.next_cache_chunk_ids = state.cross_turn_evidence_cache.chunk_ids

        history_limit = self.config.max_history_turns * 2
        if len(state.history) > history_limit:
            del state.history[:-history_limit]

    async def _transcribe_safely(
        self, speech_query: Any, history: Sequence[tuple[str, str]]
    ) -> str:
        try:
            return await self.asr.transcribe(speech_query, history)
        except Exception:
            return ""
