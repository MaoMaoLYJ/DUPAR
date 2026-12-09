"""Speech-query encoding followed by text-chunk vector retrieval."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from .cross_turn_evidence_cache import CrossTurnEvidenceCache
from .data_types import RetrievalResult, RetrievalSource
from .vector_index import NormalizedTextIndex, normalize_vector


class AudioEncoder(Protocol):
    """The neural component that maps a speech query to one audio embedding."""

    def encode(self, speech_query: Any) -> np.ndarray: ...


class PrecomputedAudioEncoder:
    """Pass-through encoder used for reproducible retrieval tests and demos."""

    def encode(self, speech_query: Any) -> np.ndarray:
        value = getattr(speech_query, "waveform", speech_query)
        return normalize_vector(np.asarray(value, dtype=np.float32))


class SpeechRetriever:
    """Complete speech-query-to-ranked-text-chunks retrieval module."""

    def __init__(self, audio_encoder: AudioEncoder, text_index: NormalizedTextIndex):
        self.audio_encoder = audio_encoder
        self.text_index = text_index

    def encode_query(self, speech_query: Any) -> np.ndarray:
        return normalize_vector(self.audio_encoder.encode(speech_query))

    def retrieve_from_cache(
        self,
        audio_embedding: np.ndarray,
        cache: CrossTurnEvidenceCache,
        *,
        top_k: int,
    ) -> list[RetrievalResult]:
        return cache.search(audio_embedding, index=self.text_index, top_k=top_k)

    def retrieve_full_index(
        self,
        audio_embedding: np.ndarray,
        *,
        top_k: int,
        max_squared_l2: float,
    ) -> list[RetrievalResult]:
        return self.text_index.search_squared_l2(
            audio_embedding,
            top_k=top_k,
            max_distance=max_squared_l2,
            source=RetrievalSource.SPEECH_FULL_INDEX,
        )
