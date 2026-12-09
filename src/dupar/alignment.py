"""Offline paired speech--reference-text alignment objective and dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn.functional as functional
    from torch.utils.data import Dataset
except ImportError:
    torch = None
    functional = None
    Dataset = object


class SpeechTextAlignmentDataset(Dataset):
    """Manifest of speech waveforms paired with frozen reference-text embeddings."""

    def __init__(self, manifest_path: str | Path, audio_dir: str | Path):
        if torch is None:
            raise RuntimeError("PyTorch is required for alignment training")
        self.audio_dir = Path(audio_dir)
        self.manifest_dir = Path(manifest_path).resolve().parent
        self.items: list[dict[str, Any]] = []
        with Path(manifest_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    self.items.append(json.loads(line))

        if not self.items:
            raise ValueError("alignment manifest is empty")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.items[index]
        target_path = Path(item["text_embedding_path"])
        if not target_path.is_absolute():
            target_path = self.manifest_dir / target_path
        target = np.load(target_path, allow_pickle=False)
        if target.shape != (1024,) or not np.isfinite(target).all():
            raise ValueError("reference text embeddings must be finite 1024-dimensional vectors")
        audio_stem = item["audio_stem"]
        return {
            "audio_stem": audio_stem,
            "audio_path": self.audio_dir / f"{audio_stem}.wav",
            "target_embedding": torch.from_numpy(np.asarray(target, dtype=np.float32)),
            "source_chunk_ids": item.get("source_chunk_ids", []),
            "sample_weight": 2.0 if "_vague_" in audio_stem else 1.0,
        }


def speech_text_alignment_loss(
    audio_embeddings: Any,
    text_embeddings: Any,
    sample_weights: Any,
    *,
    temperature: float = 0.05,
) -> tuple[Any, dict[str, Any]]:
    """Weighted cosine alignment plus per-device audio-to-text InfoNCE."""

    if torch is None:
        raise RuntimeError("PyTorch is required for the alignment objective")
    audio_embeddings = functional.normalize(audio_embeddings, p=2, dim=1)
    text_embeddings = functional.normalize(text_embeddings, p=2, dim=1)
    cosine_per_sample = 1.0 - functional.cosine_similarity(audio_embeddings, text_embeddings, dim=1)
    cosine_loss = (cosine_per_sample * sample_weights).mean()
    logits = audio_embeddings @ text_embeddings.T / temperature
    labels = torch.arange(audio_embeddings.shape[0], device=audio_embeddings.device)
    info_nce = functional.cross_entropy(logits, labels)
    return cosine_loss + info_nce, {"weighted_cosine": cosine_loss, "info_nce": info_nce}
