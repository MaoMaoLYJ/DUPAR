"""Static one-hop relation graph used to construct the next-turn cache."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path


class StaticChunkRelationGraph:
    """An unweighted runtime view of the offline chunk relation graph."""

    def __init__(self, adjacency: dict[int, set[int]], node_ids: Iterable[int]):
        self.node_ids = frozenset(int(node_id) for node_id in node_ids)
        self.adjacency = {
            int(source): frozenset(int(target) for target in targets)
            for source, targets in adjacency.items()
        }
        invalid = {
            node_id
            for source, targets in self.adjacency.items()
            for node_id in (source, *targets)
            if node_id not in self.node_ids
        }
        if invalid:
            raise ValueError(f"graph contains unknown chunk IDs: {sorted(invalid)[:5]}")

    @classmethod
    def from_json(cls, path: str | Path) -> "StaticChunkRelationGraph":
        with Path(path).open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        node_ids = [int(node["id"]) for node in payload["nodes"]]
        adjacency: dict[int, set[int]] = defaultdict(set)
        for edge in payload["edges"]:
            source, target = int(edge["source"]), int(edge["target"])
            adjacency[source].add(target)
            adjacency[target].add(source)
        return cls(dict(adjacency), node_ids)

    def expand_one_hop(self, seed_ids: Iterable[int], *, capacity: int) -> tuple[int, ...]:
        """Mirror upstream ``set -> list[:capacity]`` one-hop expansion."""

        seeds = [int(seed_id) for seed_id in seed_ids]
        expanded = set(seeds)
        for seed_id in seeds:
            expanded.update(self.adjacency.get(seed_id, ()))
        return tuple(list(expanded)[:capacity])
