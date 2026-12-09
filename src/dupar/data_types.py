"""Shared immutable data objects for retrieval and routing."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping

import numpy as np


class RetrievalSource(str, Enum):
    CROSS_TURN_EVIDENCE_CACHE = "cross_turn_evidence_cache"
    SPEECH_FULL_INDEX = "speech_full_index"
    TRANSCRIPT_FULL_INDEX = "transcript_full_index"
    FUSED_FULL_INDEX = "fused_full_index"


class Route(str, Enum):
    FAST = "fast"
    SLOW = "slow"


@dataclass(frozen=True, slots=True)
class SpeechQuery:
    """One spoken query represented for both neural encoding and ASR."""

    waveform: np.ndarray
    wav_base64: str | None = None


@dataclass(frozen=True, slots=True)
class TextChunk:
    chunk_id: int
    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """A ranked text chunk and its score in one retrieval branch."""

    chunk: TextChunk
    score: float
    source: RetrievalSource
    metric: str

    @property
    def chunk_id(self) -> int:
        return self.chunk.chunk_id


@dataclass(slots=True)
class TurnDecision:
    """Evidence committed for one turn.

    A fast decision can be returned before ASR finishes. In that case,
    ``background_transcript`` is retained only for dialogue-history updates.
    """

    route: Route
    evidence: tuple[RetrievalResult, ...]
    fast_confidence: float | None
    # Updated to the finalized cache IDs by DualPathRetrievalController.finalize_turn.
    next_cache_chunk_ids: tuple[int, ...]
    transcript: str | None = None
    background_transcript: asyncio.Task[str] | None = field(default=None, repr=False)

    async def collect_background_transcript(self) -> str | None:
        if self.transcript is not None:
            return self.transcript
        if self.background_transcript is None:
            return None
        self.transcript = await self.background_transcript
        self.background_transcript = None
        return self.transcript

    async def cancel_background_transcript(self) -> None:
        if self.background_transcript is None:
            return
        self.background_transcript.cancel()
        try:
            await self.background_transcript
        except asyncio.CancelledError:
            pass
        self.background_transcript = None
