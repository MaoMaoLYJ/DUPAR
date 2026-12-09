"""Configuration for the paper-facing DUPAR retrieval pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Online retrieval settings used by the final system."""

    retrieval_depth: int = 3
    fast_confidence_threshold: float = 0.75
    full_index_max_squared_l2: float = 0.8
    evidence_cache_capacity: int = 50
    transcript_retrieval_timeout_seconds: float = 12.0
    max_history_turns: int = 10

    def __post_init__(self) -> None:
        if self.retrieval_depth <= 0:
            raise ValueError("retrieval_depth must be positive")
        if not -1.0 <= self.fast_confidence_threshold <= 1.0:
            raise ValueError("fast_confidence_threshold must be in [-1, 1]")
        if self.full_index_max_squared_l2 < 0.0:
            raise ValueError("full_index_max_squared_l2 must be non-negative")
        if self.evidence_cache_capacity <= 0:
            raise ValueError("evidence_cache_capacity must be positive")
        if self.transcript_retrieval_timeout_seconds <= 0:
            raise ValueError("transcript_retrieval_timeout_seconds must be positive")
        if self.max_history_turns <= 0:
            raise ValueError("max_history_turns must be positive")

    @classmethod
    def from_json(cls, path: str | Path) -> "RetrievalConfig":
        with Path(path).open("r", encoding="utf-8") as handle:
            return cls(**json.load(handle))
