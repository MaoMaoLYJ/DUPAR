"""Generate public synthetic fixtures; never benchmark or private corpus data."""
import argparse
import json
from pathlib import Path
import numpy as np


def create(destination):
    destination.mkdir(parents=True, exist_ok=True)
    descriptions = [
        'DEVICE_A: connect the device using the pairing button.',
        'DEVICE_A: reset wireless settings before pairing again.',
        'DEVICE_B: charge the battery using the supplied cable.',
        'DEVICE_B: check the power indicator before use.',
        'DEVICE_A: adjust the display brightness in settings.',
        'DEVICE_B: clean the exterior with a dry cloth.',
    ]
    with (destination/'text_chunks.jsonl').open('w') as stream:
        for i, text in enumerate(descriptions):
            stream.write(json.dumps(dict(chunk_id=i, text=text, source='synthetic-example'))+'\n')
    np.save(destination/'document_embeddings.npy', np.eye(6, 1024, dtype=np.float32))
    graph = dict(nodes=[dict(id=i, label=f'synthetic-{i}') for i in range(6)],
        edges=[dict(source=i, target=i+1, types=['example_relation']) for i in [0, 2, 4]])
    (destination/'static_chunk_relation_graph.json').write_text(json.dumps(graph, indent=2)+'\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parents[1]/'assets/demo')
    create(ap.parse_args().output_dir)
