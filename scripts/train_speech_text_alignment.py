"""Train the task-adapted audio encoder against frozen reference-text targets."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as distributed
import torch.nn.functional as functional
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from dupar.alignment import SpeechTextAlignmentDataset, speech_text_alignment_loss
from dupar.audio_encoder import compute_normalized_log_mel, load_audio_encoder, load_audio_waveform
from dupar.audio_encoder_adaptation import (
    MultiScaleTemporalPooling,
    configure_audio_encoder_adaptation,
)


def augment_log_mel(features: Any, probability: float) -> Any:
    if random.random() >= probability:
        return features
    signal_scale = features.std()
    snr_db = random.uniform(10.0, 30.0)
    noise_scale = signal_scale / (10 ** (snr_db / 20.0))
    return features + torch.randn_like(features) * noise_scale


def stack_log_mels(
    items: list[dict[str, Any]], *, noise_probability: float | None
) -> torch.Tensor:
    """Load and pad one manual batch exactly as in the upstream v6 loop."""

    features = []
    max_frames = 0
    for item in items:
        waveform = load_audio_waveform(item["audio_path"])
        log_mel = compute_normalized_log_mel(waveform)
        if noise_probability is not None:
            log_mel = augment_log_mel(log_mel, noise_probability)
        features.append(log_mel)
        max_frames = max(max_frames, log_mel.shape[1])
    padded = [functional.pad(value, (0, max_frames - value.shape[1])) for value in features]
    return torch.stack(padded)


def checkpoint_payload(
    audio_encoder: Any,
    pooling: Any,
    lora_parameters: list[Any],
    *,
    epoch: int,
    training_loss: float,
    validation_loss: float,
    args: argparse.Namespace,
) -> dict[str, Any]:
    encoder_module = audio_encoder.module if isinstance(audio_encoder, DistributedDataParallel) else audio_encoder
    pooling_module = pooling.module if isinstance(pooling, DistributedDataParallel) else pooling
    return {
        "lora_state_dict": {
            f"lora_{index}": parameter.detach().cpu() for index, parameter in enumerate(lora_parameters)
        },
        "unfrozen_layers_state_dict": {
            name: parameter.detach().cpu()
            for name, parameter in encoder_module.named_parameters()
            if parameter.requires_grad and "lora" not in name
        },
        "pool_proj_state_dict": pooling_module.state_dict(),
        "config": {
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "freeze_layers": args.frozen_layer_count,
            "pooling": "multi_scale",
        },
        "epoch": epoch,
        "train_loss": training_loss,
        "val_loss": validation_loss,
    }


def train(args: argparse.Namespace) -> None:
    distributed_mode = args.distributed
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if distributed_mode:
        device = torch.device(f"cuda:{local_rank}" if args.device.startswith("cuda") else args.device)
        distributed.init_process_group(args.backend or ("nccl" if device.type == "cuda" else "gloo"))
        if device.type == "cuda":
            torch.cuda.set_device(device)
    else:
        device = torch.device(args.device)
    is_main = (not distributed_mode) or distributed.get_rank() == 0
    if args.seed is not None:
        seed = args.seed + (distributed.get_rank() if distributed_mode else 0)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    audio_encoder = load_audio_encoder(args.base_audio_encoder_dir, str(device))
    lora_parameters, fully_tuned_parameters = configure_audio_encoder_adaptation(
        audio_encoder,
        frozen_layer_count=args.frozen_layer_count,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    for parameter in lora_parameters:
        parameter.data = parameter.data.to(device)
    pooling = MultiScaleTemporalPooling(audio_encoder.proj2.out_features, 1024).to(device)
    if distributed_mode:
        audio_encoder = DistributedDataParallel(
            audio_encoder, device_ids=[local_rank] if device.type == "cuda" else None, find_unused_parameters=True
        )
        pooling = DistributedDataParallel(pooling, device_ids=[local_rank] if device.type == "cuda" else None)

    training_set = SpeechTextAlignmentDataset(args.train_manifest, args.audio_dir)
    validation_set = SpeechTextAlignmentDataset(args.validation_manifest, args.audio_dir)

    optimizer = AdamW(
        [
            {"params": lora_parameters, "lr": args.lora_learning_rate},
            {"params": fully_tuned_parameters, "lr": args.encoder_learning_rate},
            {"params": pooling.parameters(), "lr": args.lora_learning_rate},
        ],
        weight_decay=0.01,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_validation = float("inf")
    stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        audio_encoder.train()
        pooling.train()
        training_losses: list[float] = []
        training_indices = np.random.permutation(len(training_set))
        for offset in range(0, len(training_indices), args.batch_size):
            batch_indices = training_indices[offset : offset + args.batch_size]
            batch_items = [training_set[int(index)] for index in batch_indices]
            log_mel = stack_log_mels(
                batch_items, noise_probability=args.noise_probability
            ).to(device)
            targets = torch.stack(
                [item["target_embedding"] for item in batch_items]
            ).to(device)
            weights = torch.tensor(
                [item["sample_weight"] for item in batch_items], device=device
            )
            audio_embeddings = pooling(audio_encoder(log_mel))
            loss, _ = speech_text_alignment_loss(
                audio_embeddings, targets, weights, temperature=args.temperature
            )
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [*lora_parameters, *fully_tuned_parameters, *pooling.parameters()], 1.0
            )
            optimizer.step()
            training_losses.append(loss.item())
        scheduler.step()

        audio_encoder.eval()
        pooling.eval()
        validation_losses: list[float] = []
        with torch.no_grad():
            validation_indices = np.random.permutation(len(validation_set))[:500]
            for offset in range(0, len(validation_indices), args.batch_size):
                batch_indices = validation_indices[offset : offset + args.batch_size]
                batch_items = [validation_set[int(index)] for index in batch_indices]
                log_mel = stack_log_mels(batch_items, noise_probability=None).to(device)
                targets = functional.normalize(
                    torch.stack(
                        [item["target_embedding"] for item in batch_items]
                    ).to(device),
                    p=2,
                    dim=1,
                )
                predictions = functional.normalize(pooling(audio_encoder(log_mel)), p=2, dim=1)
                cosine_loss = 1.0 - functional.cosine_similarity(predictions, targets, dim=1)
                validation_losses.append(cosine_loss.mean().item())

        training_loss = float(np.mean(training_losses))
        validation_loss = float(np.mean(validation_losses))
        stop = torch.zeros(1, dtype=torch.int32, device=device)
        if is_main:
            print(
                f"epoch={epoch:02d} training={training_loss:.5f} "
                f"validation={validation_loss:.5f}"
            )
            payload = checkpoint_payload(
                audio_encoder,
                pooling,
                lora_parameters,
                epoch=epoch,
                training_loss=training_loss,
                validation_loss=validation_loss,
                args=args,
            )
            torch.save(payload, output_dir / f"checkpoint_epoch{epoch:02d}.pt")
            if validation_loss < best_validation:
                best_validation = validation_loss
                stale_epochs = 0
                torch.save(payload, output_dir / "best_lora_v6.pt")
            else:
                stale_epochs += 1
                if stale_epochs >= args.patience:
                    stop.fill_(1)
        if distributed_mode:
            distributed.broadcast(stop, src=0)
        if stop.item():
            break

    if distributed_mode:
        distributed.destroy_process_group()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-audio-encoder-dir", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--validation-manifest", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--backend", choices=["nccl", "gloo"])
    parser.add_argument("--seed", type=int, default=None, help="Optional reproducibility seed; rank-offset data RNG")
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--frozen-layer-count", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lora-learning-rate", type=float, default=2e-4)
    parser.add_argument("--encoder-learning-rate", type=float, default=5e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--noise-probability", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1 or args.patience < 1:
        parser.error("batch size, epochs and patience must be positive")
    if not 0 <= args.noise_probability <= 1 or args.temperature <= 0:
        parser.error("invalid noise probability or temperature")
    return args


if __name__ == "__main__":
    try:
        train(parse_args())
    finally:
        if distributed.is_initialized():
            distributed.destroy_process_group()
