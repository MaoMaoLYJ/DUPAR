"""DUPAR: dual-path conversational retrieval with cross-turn evidence caching."""

from .config import RetrievalConfig
from .cross_turn_evidence_cache import CrossTurnEvidenceCache
from .data_types import RetrievalResult, RetrievalSource, Route, SpeechQuery, TextChunk, TurnDecision
from .dual_path_retrieval import ConversationState, DualPathRetrievalController
from .history_conditioned_asr import OpenAICompatibleHistoryConditionedASR
from .speech_retriever import PrecomputedAudioEncoder, SpeechRetriever
from .static_chunk_relation_graph import StaticChunkRelationGraph
from .transcript_retriever import PrecomputedTextEncoder, TranscriptRetriever
from .vector_index import NormalizedTextIndex, fuse_full_index_results

__all__ = [
    "ConversationState",
    "CrossTurnEvidenceCache",
    "DualPathRetrievalController",
    "NormalizedTextIndex",
    "OpenAICompatibleHistoryConditionedASR",
    "PrecomputedAudioEncoder",
    "PrecomputedTextEncoder",
    "RetrievalConfig",
    "RetrievalResult",
    "RetrievalSource",
    "Route",
    "SpeechRetriever",
    "SpeechQuery",
    "StaticChunkRelationGraph",
    "TextChunk",
    "TranscriptRetriever",
    "TurnDecision",
    "fuse_full_index_results",
]
