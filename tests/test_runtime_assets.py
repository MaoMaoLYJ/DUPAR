from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

from dupar.asset_io import load_document_embeddings, load_text_chunks
from dupar.static_chunk_relation_graph import StaticChunkRelationGraph
from dupar.vector_index import NormalizedTextIndex


class RuntimeAssetsTest(unittest.TestCase):
    def test_synthetic_assets_share_chunk_ids(self) -> None:
        import importlib.util
        script = Path(__file__).resolve().parents[1] / "scripts/create_demo_assets.py"
        spec = importlib.util.spec_from_file_location("demo_assets", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as directory:
            asset_dir = Path(directory)
            module.create(asset_dir)
            chunks = load_text_chunks(asset_dir / "text_chunks.jsonl")
            embeddings = load_document_embeddings(asset_dir / "document_embeddings.npy")
            index = NormalizedTextIndex(embeddings, chunks)
            graph = StaticChunkRelationGraph.from_json(asset_dir / "static_chunk_relation_graph.json")
            self.assertEqual(index.embeddings.shape, (6, 1024))
            self.assertEqual(graph.node_ids, frozenset(range(6)))



if __name__ == "__main__":
    unittest.main()
