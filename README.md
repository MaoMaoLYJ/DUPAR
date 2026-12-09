# DUPAR

Research code for **Dual-Path Conversational Retrieval via Speech Retriever with
Cross-Turn Evidence Caching**. This repository contains the speech encoder,
offline alignment training, and retrieval controller. It does not bundle a response
generator, an ASR server, private training data, knowledge documents, or model weights.
No private service endpoint is required or configured. The dataset is planned
for a separate release; this repository contains code only.

## Install

Use Python 3.10 or newer in an isolated environment, from this checkout:

```bash
python -m pip install -e .
python -m pip install -e '.[training]'  # neural training and smoke tests
python -m pip install -e '.[text]'      # reference-text target preparation
```

The JSON files in `configs/` document the recipe; training is configured by CLI
arguments, not by automatically reading those JSON files.

## Quick checks (no downloaded models)

```bash
python scripts/create_demo_assets.py
python scripts/verify_runtime_assets.py
python scripts/run_dual_path_demo.py
python -m unittest discover -s tests -v
python scripts/smoke_train.py
python scripts/smoke_train.py --distributed
```

The retrieval example uses **synthetic vectors and a stub ASR**. The training smoke
tests execute forward/backward, optimization, checkpoint saving and reloading with
a **tiny randomly initialized encoder and synthetic audio/targets**. The distributed
check runs two CPU processes and tests coordinated early stopping. These checks are
software checks, not paper metrics or pretrained-model validation.

## Prepare real training assets

Obtain the supported Qwen3-Omni-30B-A3B-Instruct checkpoint and BGE-M3 separately,
subject to their upstream terms. Extract the complete audio tower from a local
checkpoint directory (all shards must be present):

```bash
python scripts/extract_audio_encoder.py \
  --source models/qwen3-omni \
  --output-dir models/audio_encoder
```

This uses the research implementation's **local reconstruction**, not the official
Qwen3-Omni audio tower forward method. Unsupported or incomplete tensor layouts
are rejected rather than silently initialized.

Prepare **separate** train/validation/test pair files before encoding targets.
Each JSONL row has `audio_stem` and the reference query `text`; a matching
`<audio_stem>.wav` must exist in your audio directory. For example:

```json
{"query_id":"example-train-1","audio_stem":"example_train_plain_1","text":"How do I connect a wireless speaker?"}
```

Group a query and all its paraphrase/noise/speaker variants in the same split.
The private paper data and its historical utterance-level split are not distributed;
that split must not be interpreted as evidence of unseen-query generalization.

```bash
python scripts/prepare_alignment_manifest.py \
  --pairs data/train_pairs.jsonl --audio-dir data/audio \
  --text-model models/bge-m3 --device cuda:0 --output-dir data/train_targets
python scripts/prepare_alignment_manifest.py \
  --pairs data/validation_pairs.jsonl --audio-dir data/audio \
  --text-model models/bge-m3 --device cuda:0 --output-dir data/validation_targets
```

The target is the frozen text encoder's embedding of **reference query text**, not
an ASR transcript. Manifest target paths are relative to the manifest directory.
To match the original weighting rule, vague-query audio stems contain `_vague_`.

## Train

```bash
python scripts/train_speech_text_alignment.py \
  --base-audio-encoder-dir models/audio_encoder \
  --train-manifest data/train_targets/manifest.jsonl \
  --validation-manifest data/validation_targets/manifest.jsonl \
  --audio-dir data/audio --output-dir checkpoints/run1 --device cuda:0
```

For the original four-device recipe:

```bash
torchrun --standalone --nproc-per-node=4 scripts/train_speech_text_alignment.py \
  --distributed --base-audio-encoder-dir models/audio_encoder \
  --train-manifest data/train_targets/manifest.jsonl \
  --validation-manifest data/validation_targets/manifest.jsonl \
  --audio-dir data/audio --output-dir checkpoints/run1
```

Defaults: 32 transformer layers; front 24 frozen with additive Q/K/V LoRA
(rank 64, alpha 128); last eight fully tuned; frozen convolution/input/output
projections. Pooling concatenates global mean/max and first/last-quarter means,
followed by linear projection and layer normalization. Training minimizes
sample-weighted cosine loss plus audio-to-text, **per-device** in-batch InfoNCE
(temperature 0.05). Vague examples have cosine weight 2; other examples have weight 1.
The online Gaussian augmentation is applied to log-Mel features, not a calibrated
waveform-noise benchmark.

Batch size is 48 per process. AdamW uses 2e-4 for LoRA/pooling and 5e-5 for tuned
backbone layers, weight decay 0.01, gradient clipping 1, and cosine LR decay.
Each rank retains the original full-data random iteration and local negatives;
this is not DistributedSampler sharding or cross-rank negative gathering.
Validation retains the random subset of at most 500 examples and rank-0 checkpoint
selection. Padding remains unmasked for compatibility with the archived recipe.
Use `--seed` to explicitly seed a new run; it does not retroactively reproduce a
historical run whose RNG state was not recorded.

Checkpoints retain their historical schema and filename for interoperability.
Only load checkpoints you trust: legacy files use PyTorch pickle serialization.

```python
from dupar.audio_encoder_adaptation import TaskAdaptedAudioEncoder
encoder = TaskAdaptedAudioEncoder.from_checkpoint(
    base_model_dir="models/audio_encoder",
    checkpoint_path="checkpoints/run1/best_lora_v6.pt",
    device="cuda:0",
)
```

## Retrieval and graph

Supply your own normalized 1024-dimensional document vectors and text chunks.
`OpenAICompatibleHistoryConditionedASR` accepts an explicit API base and model ID;
no endpoint or credential is embedded. The slow path merges full-index speech and
transcript results; the fast path uses the previous cache. Finalize a turn only
after generating its response to update real dialogue history and the next cache.

Build a graph with a caller-supplied domain taxonomy:

```bash
python scripts/build_static_chunk_relation_graph.py \
  --chunks data/text_chunks.jsonl --embeddings data/document_embeddings.npy \
  --taxonomy configs/example_taxonomy.json --output data/chunk_graph.json
```

The example taxonomy is synthetic. The original graph's nearest-neighbor and
bounded metadata-edge construction is retained. Cache expansion preserves set
deduplication followed by capacity truncation, including retention of an old cache
when no slow evidence is returned. The later experimental entity-pool/cache-guard
variants are not included in this reference release.

See `docs/CHANGES.md` for engineering fixes and `docs/VALIDATION.md` for executed
checks and their limits. A redistribution license has not yet been selected by
the maintainers.
