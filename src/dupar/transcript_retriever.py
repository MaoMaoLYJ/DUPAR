"""History-conditioned ASR-transcript retrieval over the full text index."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

import numpy as np

from .data_types import RetrievalResult, RetrievalSource
from .vector_index import NormalizedTextIndex, normalize_vector


class TextEncoder(Protocol):
    def encode(self, text: str) -> np.ndarray: ...


class PrecomputedTextEncoder:
    """Deterministic text encoder for tests and asset-level demos."""

    def __init__(self, embeddings_by_text: Mapping[str, np.ndarray]):
        self.embeddings_by_text = dict(embeddings_by_text)

    def encode(self, text: str) -> np.ndarray:
        try:
            return normalize_vector(self.embeddings_by_text[text])
        except KeyError as error:
            raise KeyError(f"no pre-computed text embedding for {text!r}") from error


class SentenceTransformerTextEncoder:
    """Lazy BGE-M3 adapter; the optional dependency is loaded on demand."""

    def __init__(self, model_path: str, device: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise RuntimeError(
                "sentence-transformers is required for BGE-M3 text encoding; "
                "install DUPAR with the 'models' extra"
            ) from error
        self.model = SentenceTransformer(model_path, device=device)

    def encode(self, text: str) -> np.ndarray:
        embedding = self.model.encode([text], normalize_embeddings=True)
        return np.asarray(embedding[0], dtype=np.float32)


class TranscriptRetriever:
    def __init__(self, text_encoder: TextEncoder, text_index: NormalizedTextIndex):
        self.text_encoder = text_encoder
        self.text_index = text_index

    def retrieve(
        self, transcript: str, *, top_k: int, max_squared_l2: float
    ) -> list[RetrievalResult]:
        query_embedding = self.text_encoder.encode(transcript)
        return self.text_index.search_squared_l2(
            query_embedding,
            top_k=top_k,
            max_distance=max_squared_l2,
            source=RetrievalSource.TRANSCRIPT_FULL_INDEX,
        )
