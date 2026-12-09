"""Task adaptation, multi-scale pooling, and checkpoint restoration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .audio_encoder import compute_normalized_log_mel, load_audio_encoder

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as functional
except ImportError:
    torch = None
    nn = None
    functional = None


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for the task-adapted audio encoder")


if nn is not None:

    class AdditiveLoRALinear(nn.Module):
        """Frozen base projection plus a trainable low-rank additive update."""

        def __init__(self, base_projection: Any, rank: int = 64, alpha: int = 128):
            super().__init__()
            self.original = base_projection
            self.original.weight.requires_grad = False
            if self.original.bias is not None:
                self.original.bias.requires_grad = False
            # Preserve upstream initialization: create LoRA tensors on CPU in
            # the default dtype, then let the caller move them to the device.
            self.lora_A = nn.Parameter(torch.randn(rank, base_projection.in_features) * 0.01)
            self.lora_B = nn.Parameter(torch.zeros(base_projection.out_features, rank))
            self.scaling = alpha / rank

        def forward(self, hidden_states: Any) -> Any:
            original_output = self.original(hidden_states)
            lora_output = (hidden_states @ self.lora_A.T) @ self.lora_B.T * self.scaling
            return original_output + lora_output


    class MultiScaleTemporalPooling(nn.Module):
        """Global mean/max and first/last-quarter mean pooling followed by 8192→1024."""

        def __init__(self, input_dim: int = 2048, output_dim: int = 1024):
            super().__init__()
            self.proj = nn.Linear(input_dim * 4, output_dim)
            self.ln = nn.LayerNorm(output_dim)

        def forward(self, frame_features: Any) -> Any:
            global_mean = frame_features.mean(dim=1)
            global_max = frame_features.max(dim=1).values
            quarter = max(1, frame_features.shape[1] // 4)
            first_quarter_mean = frame_features[:, :quarter].mean(dim=1)
            last_quarter_mean = frame_features[:, -quarter:].mean(dim=1)
            statistics = torch.cat(
                [global_mean, global_max, first_quarter_mean, last_quarter_mean], dim=1
            )
            return self.ln(self.proj(statistics))

else:

    class AdditiveLoRALinear:  # type: ignore[no-redef]
        def __init__(self, *_: Any, **__: Any):
            _require_torch()

    class MultiScaleTemporalPooling:  # type: ignore[no-redef]
        def __init__(self, *_: Any, **__: Any):
            _require_torch()


def configure_audio_encoder_adaptation(
    audio_encoder: Any,
    *,
    frozen_layer_count: int = 24,
    lora_rank: int = 64,
    lora_alpha: int = 128,
) -> tuple[list[Any], list[Any]]:
    """Adapt Q/K/V in the first 24 layers and fully tune the last eight layers."""

    _require_torch()
    if not 0 <= frozen_layer_count <= len(audio_encoder.layers):
        raise ValueError("frozen layer count must fit the encoder")
    if lora_rank <= 0 or lora_alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive")
    lora_parameters: list[Any] = []
    fully_tuned_parameters: list[Any] = []
    for name, parameter in audio_encoder.named_parameters():
        if "layers." not in name:
            parameter.requires_grad = False
    for layer_index, layer in enumerate(audio_encoder.layers):
        if layer_index < frozen_layer_count:
            for parameter in layer.parameters():
                parameter.requires_grad = False
            for projection_name in ("q_proj", "k_proj", "v_proj"):
                base_projection = getattr(layer.self_attn, projection_name)
                adapted = AdditiveLoRALinear(base_projection, rank=lora_rank, alpha=lora_alpha)
                setattr(layer.self_attn, projection_name, adapted)
                lora_parameters.extend([adapted.lora_A, adapted.lora_B])
        else:
            for parameter in layer.parameters():
                parameter.requires_grad = True
            fully_tuned_parameters.extend(layer.parameters())
    return lora_parameters, fully_tuned_parameters


class TaskAdaptedAudioEncoder:
    """Waveform-to-1024d encoder used inside the online speech retriever."""

    def __init__(self, audio_encoder: Any, pooling: Any, device: str):
        _require_torch()
        self.audio_encoder = audio_encoder.eval()
        self.pooling = pooling.eval()
        self.device = torch.device(device)

    @classmethod
    def from_checkpoint(
        cls,
        *,
        base_model_dir: str | Path,
        checkpoint_path: str | Path,
        device: str,
    ) -> "TaskAdaptedAudioEncoder":
        _require_torch()
        audio_encoder = load_audio_encoder(base_model_dir, device)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        lora_parameters, _ = configure_audio_encoder_adaptation(
            audio_encoder, frozen_layer_count=config["freeze_layers"],
            lora_rank=config["lora_rank"], lora_alpha=config["lora_alpha"],
        )
        if set(checkpoint["lora_state_dict"]) != {f"lora_{i}" for i in range(len(lora_parameters))}:
            raise ValueError("checkpoint LoRA keys do not match its configuration")
        expected_tuned = {n for n, v in audio_encoder.named_parameters() if v.requires_grad and "lora_" not in n}
        if set(checkpoint["unfrozen_layers_state_dict"]) != expected_tuned:
            raise ValueError("checkpoint is missing or has unexpected fine-tuned tensors")
        for index, parameter in enumerate(lora_parameters):
            upstream_key = f"lora_{index}"
            parameter.data = parameter.data.to(device)
            parameter.data.copy_(checkpoint["lora_state_dict"][upstream_key].to(device))
        for name, parameter in audio_encoder.named_parameters():
            if parameter.requires_grad and "lora_" not in name:
                saved = checkpoint["unfrozen_layers_state_dict"].get(name)
                if saved is not None:
                    parameter.data.copy_(saved.to(device))
        pooling = MultiScaleTemporalPooling(audio_encoder.proj2.out_features, 1024).to(device)
        pooling.load_state_dict(_normalize_pooling_state(checkpoint["pool_proj_state_dict"]))
        return cls(audio_encoder, pooling, device)

    def encode(self, speech_query: Any) -> np.ndarray:
        waveform = np.asarray(getattr(speech_query, "waveform", speech_query), dtype=np.float32)
        normalized_log_mel = compute_normalized_log_mel(waveform).to(self.device)
        with torch.no_grad():
            frame_features = self.audio_encoder(normalized_log_mel.unsqueeze(0))
            embedding = functional.normalize(self.pooling(frame_features), p=2, dim=1)
        return embedding[0].cpu().numpy().astype(np.float32)


def _normalize_pooling_state(state: dict[str, Any]) -> dict[str, Any]:
    """Strip DDP prefixes while retaining the upstream checkpoint schema."""

    replacements = {"projection.": "proj.", "layer_norm.": "ln."}
    normalized: dict[str, Any] = {}
    for key, value in state.items():
        clean_key = key.removeprefix("module.")
        for old_prefix, new_prefix in replacements.items():
            if clean_key.startswith(old_prefix):
                clean_key = new_prefix + clean_key[len(old_prefix) :]
                break
        normalized[clean_key] = value
    return normalized
