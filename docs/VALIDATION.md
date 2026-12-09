# Validation scope

Checked on 2026-12-09 with Python 3.12.14 on macOS/arm64 (CPU execution).
Observed versions: PyTorch 2.15.0, NumPy 2.5.5, librosa 1.0.1,
soundfile 0.14.0 and sentence-transformers 5.7.0.

Completed checks:

- 13 unit tests: retrieval/fusion, cache replacement and truncation, empty-result
  cache retention, temporal pooling, additive LoRA, weighted alignment loss and
  production-size parameter layout (the last uses meta tensors, not loaded weights).
- Actual forward/backward, optimizer step, checkpoint saving and reload using a
  two-layer random encoder and synthetic audio/1024-dimensional targets.
- Two CPU/Gloo ranks ran the training entry point. With zero learning rates and
  patience one, both stopped after epoch two and exited normally.
- Checkpoint reload returned a finite, normalized 1024-dimensional vector.
- On reduced dimensions, encoder output, adapted encoder/pooling output, weighted
  cosine/local InfoNCE loss and parameter gradients matched the archived original
  implementation exactly in the same environment. The private source archive is
  not part of this distribution.
- Reference-target dependency import and CLI interface were checked.
- Wheel and source distribution were built successfully.

An initial dynamic rendezvous smoke-test launch timed out before starting ranks
on this host. The smoke launcher now uses a loopback static rendezvous and cleans
up its own process group on timeout. The successful two-process run used that
launcher. No failed benchmark observation was discarded or replaced.

Not completed in this audit:

- full-size training with the pretrained audio tower on CUDA/NCCL;
- pretrained BGE-M3 target encoding and actual speech checkpoint inference;
- end-to-end ASR/generation service evaluation;
- reproduction of paper accuracy or latency results.

The original remote runtime was unreachable during this audit, and pretrained
weights/private datasets are intentionally not distributed. The smoke results
must not be presented as model-quality or paper-reproduction results.
