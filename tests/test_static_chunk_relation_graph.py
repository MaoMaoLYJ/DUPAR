from __future__ import annotations

import unittest

from dupar.static_chunk_relation_graph import StaticChunkRelationGraph


class StaticChunkRelationGraphTest(unittest.TestCase):
    def test_expansion_matches_upstream_set_truncation(self) -> None:
        graph = StaticChunkRelationGraph(
            {0: {5, 4, 3}, 1: {6, 5}, 2: {7}},
            range(8),
        )
        expanded = graph.expand_one_hop([1, 0], capacity=5)
        upstream_expected = tuple(list({0, 1, 3, 4, 5, 6})[:5])
        self.assertEqual(expanded, upstream_expected)


if __name__ == "__main__":
    unittest.main()
