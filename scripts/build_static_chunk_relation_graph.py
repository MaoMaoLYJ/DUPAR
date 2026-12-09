"""Build the static chunk relation graph used by next-turn cache refresh."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from dupar.asset_io import load_document_embeddings, load_text_chunks


# Supply a domain taxonomy explicitly; no organization-specific taxonomy is bundled.
MODEL_NAMES = ()
TOPIC_KEYWORDS = {}


def extract_models(text: str, source: str) -> tuple[str, ...]:
    return tuple(model for model in MODEL_NAMES if model in text or model in source)


def extract_topics(text: str) -> tuple[str, ...]:
    topics = tuple(
        topic for topic, keywords in TOPIC_KEYWORDS.items() if any(keyword in text for keyword in keywords)
    )
    return topics or ("other",)


def add_edge(
    adjacency: dict[int, set[int]],
    relation_types: dict[tuple[int, int], set[str]],
    source: int,
    target: int,
    relation: str,
) -> None:
    if source == target:
        return
    adjacency[source].add(target)
    adjacency[target].add(source)
    key = (min(source, target), max(source, target))
    relation_types[key].add(relation)


def build_graph(chunk_payloads: list[dict], embeddings: np.ndarray, nearest_neighbors: int) -> dict:
    adjacency: dict[int, set[int]] = defaultdict(set)
    relation_types: dict[tuple[int, int], set[str]] = defaultdict(set)

    model_to_chunks: dict[str, list[int]] = defaultdict(list)
    for item in chunk_payloads:
        models = extract_models(item["text"], item.get("source", ""))
        if len(models) == 1:
            model_to_chunks[models[0]].append(int(item["chunk_id"]))
    for chunk_ids in model_to_chunks.values():
        groups: dict[str, list[int]] = defaultdict(list)
        for chunk_id in chunk_ids:
            for topic in extract_topics(chunk_payloads[chunk_id]["text"]):
                groups[topic].append(chunk_id)
        for group in groups.values():
            for position, source in enumerate(group):
                for target in group[position + 1 : position + 5]:
                    add_edge(adjacency, relation_types, source, target, "shared_model")

    similarities = embeddings @ embeddings.T
    for source in range(len(chunk_payloads)):
        order = np.argsort(-similarities[source], kind="stable")
        neighbors = [int(value) for value in order if int(value) != source][:nearest_neighbors]
        for target in neighbors:
            add_edge(adjacency, relation_types, source, target, "embedding_neighbor")

    topic_to_chunks: dict[str, list[int]] = defaultdict(list)
    for item in chunk_payloads:
        for topic in extract_topics(item["text"]):
            topic_to_chunks[topic].append(int(item["chunk_id"]))
    for group in topic_to_chunks.values():
        for position, source in enumerate(group):
            source_models = extract_models(
                chunk_payloads[source]["text"], chunk_payloads[source].get("source", "")
            )
            for target in group[position + 1 : position + 10]:
                target_models = extract_models(
                    chunk_payloads[target]["text"], chunk_payloads[target].get("source", "")
                )
                if source_models != target_models:
                    add_edge(adjacency, relation_types, source, target, "shared_topic")

    edges = [
        {"source": source, "target": target, "types": sorted(types)}
        for (source, target), types in sorted(relation_types.items())
    ]
    nodes = [
        {
            "id": int(item["chunk_id"]),
            "label": item["text"][:30],
            "category": item.get("category", "unknown"),
            "degree": len(adjacency[int(item["chunk_id"])]),
        }
        for item in chunk_payloads
    ]
    return {"nodes": nodes, "edges": edges, "stats": {"total_nodes": len(nodes), "total_edges": len(edges)}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nearest-neighbors", type=int, default=5)
    parser.add_argument("--taxonomy", type=Path, required=True)
    args = parser.parse_args()
    global MODEL_NAMES, TOPIC_KEYWORDS
    taxonomy = json.loads(args.taxonomy.read_text())
    MODEL_NAMES = tuple(taxonomy["entity_names"])
    TOPIC_KEYWORDS = {k: tuple(v) for k, v in taxonomy["topic_keywords"].items()}
    chunks = load_text_chunks(args.chunks)
    payloads = [
        {"chunk_id": chunk.chunk_id, "text": chunk.text, **dict(chunk.metadata)} for chunk in chunks
    ]
    embeddings = load_document_embeddings(args.embeddings)
    graph = build_graph(payloads, embeddings, args.nearest_neighbors)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(graph, handle, ensure_ascii=False, indent=2)
    print(f"wrote {len(graph['nodes'])} nodes and {len(graph['edges'])} edges to {args.output}")


if __name__ == "__main__":
    main()
