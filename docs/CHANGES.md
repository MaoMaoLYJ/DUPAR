# Changes from the archived implementation

The encoder forward operations, Q/K/V LoRA placement and initialization, layer
freezing, four pooling statistics, weighted cosine/local InfoNCE, augmentation,
optimizer defaults, per-rank data iteration and validation selection are retained.

Portability and execution changes:

- Rank 0 broadcasts its early-stop decision so distributed workers terminate
  together. The original script could leave nonzero ranks in collectives.
- Checkpoints are written by global rank 0, including multi-node execution.
- CPU/Gloo execution is supported for smoke testing. CUDA training defaults to NCCL.
- An optional explicit seed is supported; the default does not impose a new seed.
- Manifest target paths may be relative to the manifest; empty/invalid targets
  are rejected. No private absolute paths are needed.
- Checkpoint loading uses saved LoRA configuration and rejects missing trainable
  tensors instead of silently keeping initialization. Legacy key names are retained.
- The pooling input size is read from the base encoder projection; it remains
  2048 for the supported production architecture.
- Weight extraction supports complete sharded checkpoints and checks tensor layout.
- Reference-target preparation takes pre-separated split files and avoids computing
  unused audio embeddings. It does not choose splits from evaluation outcomes.
- Graph taxonomy is supplied explicitly. Domain-specific documents, metadata,
  embeddings and graph labels are omitted from distribution.

These are not a claim of bitwise reproduction across library versions, devices,
random seeds or data splits. No new benchmark accuracy is claimed by the smoke tests.
