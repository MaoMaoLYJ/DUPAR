"""Locally reconstructed Qwen3-Omni-initialized audio encoder.

The module is import-safe without model dependencies. Constructing a neural
encoder requires the optional ``models`` dependencies declared by the project.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as functional
except ImportError:  # Keep the retrieval-only package runnable on CPU-only hosts.
    torch = None
    nn = None
    functional = None


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required for the neural audio encoder; install DUPAR with the 'models' extra")


if nn is not None:

    class AudioSelfAttention(nn.Module):
        def __init__(self, hidden_size: int = 1280, num_heads: int = 20):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = hidden_size // num_heads
            self.q_proj = nn.Linear(hidden_size, hidden_size)
            self.k_proj = nn.Linear(hidden_size, hidden_size)
            self.v_proj = nn.Linear(hidden_size, hidden_size)
            self.out_proj = nn.Linear(hidden_size, hidden_size)

        def forward(self, hidden_states: Any) -> Any:
            batch, frames, channels = hidden_states.shape
            query = self.q_proj(hidden_states).view(batch, frames, self.num_heads, self.head_dim).transpose(1, 2)
            key = self.k_proj(hidden_states).view(batch, frames, self.num_heads, self.head_dim).transpose(1, 2)
            value = self.v_proj(hidden_states).view(batch, frames, self.num_heads, self.head_dim).transpose(1, 2)
            attended = functional.scaled_dot_product_attention(query, key, value)
            attended = attended.transpose(1, 2).contiguous().view(batch, frames, channels)
            return self.out_proj(attended)


    class AudioTransformerLayer(nn.Module):
        def __init__(self, hidden_size: int = 1280, num_heads: int = 20, ffn_size: int = 5120):
            super().__init__()
            self.self_attn = AudioSelfAttention(hidden_size, num_heads)
            self.self_attn_layer_norm = nn.LayerNorm(hidden_size)
            self.fc1 = nn.Linear(hidden_size, ffn_size)
            self.fc2 = nn.Linear(ffn_size, hidden_size)
            self.final_layer_norm = nn.LayerNorm(hidden_size)

        def forward(self, hidden_states: Any) -> Any:
            residual = hidden_states
            hidden_states = self.self_attn(self.self_attn_layer_norm(hidden_states))
            hidden_states = residual + hidden_states
            residual = hidden_states
            hidden_states = self.fc2(functional.gelu(self.fc1(self.final_layer_norm(hidden_states))))
            return residual + hidden_states


    class Qwen3OmniInitializedAudioEncoder(nn.Module):
        """Local 3-convolution, 32-Transformer reconstruction of the audio tower."""

        def __init__(self, config: dict[str, int] | None = None):
            super().__init__()
            config = config or default_audio_encoder_config()
            hidden_size = config["d_model"]
            layer_count = config["encoder_layers"]
            head_count = config["encoder_attention_heads"]
            ffn_size = config["encoder_ffn_dim"]
            mel_bins = config["num_mel_bins"]
            output_size = config["output_dim"]
            convolution_channels = config.get("downsample_hidden_size", 480)

            self.conv2d1 = nn.Conv2d(1, convolution_channels, kernel_size=3, stride=2, padding=1)
            self.conv2d2 = nn.Conv2d(convolution_channels, convolution_channels, kernel_size=3, stride=2, padding=1)
            self.conv2d3 = nn.Conv2d(convolution_channels, convolution_channels, kernel_size=3, stride=2, padding=1)
            self.conv_out = nn.Linear(convolution_channels * (mel_bins // 8), hidden_size, bias=False)
            self.layers = nn.ModuleList(
                AudioTransformerLayer(hidden_size, head_count, ffn_size) for _ in range(layer_count)
            )
            self.ln_post = nn.LayerNorm(hidden_size)
            self.proj1 = nn.Linear(hidden_size, hidden_size)
            self.proj2 = nn.Linear(hidden_size, output_size)

        def forward(self, normalized_log_mel: Any) -> Any:
            hidden_states = normalized_log_mel.unsqueeze(1)
            hidden_states = functional.gelu(self.conv2d1(hidden_states))
            hidden_states = functional.gelu(self.conv2d2(hidden_states))
            hidden_states = functional.gelu(self.conv2d3(hidden_states))
            batch, channels, frequencies, frames = hidden_states.shape
            hidden_states = (
                hidden_states.permute(0, 3, 1, 2)
                .contiguous()
                .view(batch, frames, channels * frequencies)
            )
            hidden_states = self.conv_out(hidden_states)
            for layer in self.layers:
                hidden_states = layer(hidden_states)
            hidden_states = self.ln_post(hidden_states)
            hidden_states = functional.gelu(self.proj1(hidden_states))
            return self.proj2(hidden_states)

        def encode(self, normalized_log_mel: Any) -> Any:
            """Upstream preparation helper: global-mean pool frame features."""

            return self.forward(normalized_log_mel).mean(dim=1)

else:

    class Qwen3OmniInitializedAudioEncoder:  # type: ignore[no-redef]
        def __init__(self, *_: Any, **__: Any):
            _require_torch()


def default_audio_encoder_config() -> dict[str, int]:
    return {
        "d_model": 1280,
        "encoder_layers": 32,
        "encoder_attention_heads": 20,
        "encoder_ffn_dim": 5120,
        "num_mel_bins": 128,
        "output_dim": 2048,
        "downsample_hidden_size": 480,
        "max_source_positions": 1500,
    }


def load_audio_encoder(base_model_dir: str | Path, device: str) -> Any:
    """Load the extracted Qwen3-Omni audio weights into the local reconstruction."""

    _require_torch()
    model_dir = Path(base_model_dir)
    with (model_dir / "config.json").open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    encoder = Qwen3OmniInitializedAudioEncoder(config)
    state = torch.load(model_dir / "audio_encoder.pt", map_location="cpu", weights_only=False)
    encoder.load_state_dict(state)
    return encoder.to(device)


def extract_qwen3_omni_audio_weights(source_safetensors: str | Path, output_dir: str | Path) -> None:
    """Extract ``thinker.audio_tower`` weights required by the local encoder."""

    _require_torch()
    try:
        from safetensors import safe_open
    except ImportError as error:
        raise RuntimeError("safetensors is required for weight extraction") from error
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    source = Path(source_safetensors)
    if source.is_dir():
        index_path = source / "model.safetensors.index.json"
        if index_path.exists():
            index = json.loads(index_path.read_text())
            shards = sorted({v for k, v in index["weight_map"].items() if k.startswith("thinker.audio_tower.")})
            if any(Path(name).name != name for name in shards):
                raise ValueError("invalid shard filename in model index")
            paths = [source / name for name in shards]
        else:
            paths = sorted(source.glob("*.safetensors"))
    else:
        paths = [source]
    state: dict[str, Any] = {}
    for path in paths:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key.startswith("thinker.audio_tower."):
                    name = key.removeprefix("thinker.audio_tower.")
                    if name in state:
                        raise ValueError(f"duplicate audio tensor: {name}")
                    state[name] = handle.get_tensor(key)
    if not state:
        raise ValueError("the checkpoint contains no thinker.audio_tower tensors")
    with torch.device("meta"):
        expected = Qwen3OmniInitializedAudioEncoder().state_dict()
    if set(state) != set(expected) or any(state[k].shape != expected[k].shape for k in expected if k in state):
        raise ValueError("audio weights do not match the supported local reconstruction; provide all shards of the supported model")
    torch.save(state, destination / "audio_encoder.pt")
    with (destination / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(default_audio_encoder_config(), handle, indent=2)


def load_audio_waveform(path: str | Path, target_sample_rate: int = 16_000) -> np.ndarray:
    try:
        import soundfile as sound_file
    except ImportError as error:
        raise RuntimeError("soundfile is required to load audio files") from error
    waveform, sample_rate = sound_file.read(path, dtype="float32")
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1)
    if sample_rate != target_sample_rate:
        try:
            import librosa
        except ImportError as error:
            raise RuntimeError("librosa is required to resample audio") from error
        waveform = librosa.resample(waveform, orig_sr=sample_rate, target_sr=target_sample_rate)
    return np.asarray(waveform, dtype=np.float32)


def compute_normalized_log_mel(
    waveform: np.ndarray, *, mel_bins: int = 128, sample_rate: int = 16_000
) -> Any:
    """Compute the 128-bin normalized log-Mel feature used by the final encoder."""

    _require_torch()
    try:
        import librosa
    except ImportError as error:
        raise RuntimeError("librosa is required for log-Mel extraction") from error
    mel = librosa.feature.melspectrogram(
        y=np.asarray(waveform, dtype=np.float32),
        sr=sample_rate,
        n_fft=400,
        hop_length=160,
        n_mels=mel_bins,
        power=2.0,
    )
    normalized = (np.log10(np.clip(mel, 1e-10, None)) + 4.0) / 4.0
    return torch.from_numpy(normalized).float()
