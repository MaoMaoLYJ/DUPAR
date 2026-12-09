"""Check that chunks, document vectors, and graph IDs share one row convention."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dupar.asset_io import load_document_embeddings, load_text_chunks
from dupar.static_chunk_relation_graph import StaticChunkRelationGraph
from dupar.vector_index import NormalizedTextIndex


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "assets" / "demo",
    )
    args = parser.parse_args()
    chunks = load_text_chunks(args.asset_dir / "text_chunks.jsonl")
    embeddings = load_document_embeddings(args.asset_dir / "document_embeddings.npy")
    index = NormalizedTextIndex(embeddings, chunks)
    graph = StaticChunkRelationGraph.from_json(args.asset_dir / "static_chunk_relation_graph.json")
    if graph.node_ids != frozenset(range(len(chunks))):
        raise ValueError("graph node IDs do not match document-index rows")
    norms = np.linalg.norm(index.embeddings, axis=1)
    print(f"chunks: {len(chunks)}")
    print(f"embedding shape: {index.embeddings.shape}")
    print(f"embedding norm range: [{norms.min():.7f}, {norms.max():.7f}]")
    print(f"graph nodes: {len(graph.node_ids)}")
    print("runtime assets: OK")


if __name__ == "__main__":
    main()
