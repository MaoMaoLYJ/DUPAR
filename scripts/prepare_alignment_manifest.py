"""Encode reference queries for an externally defined, already separated split."""
import argparse
import json
from pathlib import Path
import numpy as np


def main(args):
    from sentence_transformers import SentenceTransformer
    with args.pairs.open() as stream:
        pairs = [json.loads(line) for line in stream if line.strip()]
    if not pairs or len({p['audio_stem'] for p in pairs}) != len(pairs):
        raise ValueError('Provide a nonempty split with unique audio_stem values')
    for item in pairs:
        stem = item['audio_stem']
        if Path(stem).name != stem or not item['text'].strip():
            raise ValueError('audio_stem must be a filename stem and reference text must be nonempty')
        if not (args.audio_dir/(stem+'.wav')).is_file():
            raise FileNotFoundError(f'Missing waveform for {stem}')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    embeddings_dir = args.output_dir/'text_embeddings'
    embeddings_dir.mkdir()
    model = SentenceTransformer(args.text_model, device=args.device)
    vectors = model.encode([p['text'] for p in pairs], batch_size=args.batch_size,
                          normalize_embeddings=True, show_progress_bar=True)
    if vectors.shape != (len(pairs), 1024) or not np.isfinite(vectors).all():
        raise ValueError('This training recipe requires finite 1024-dimensional text targets')
    with (args.output_dir/'manifest.jsonl').open('w') as stream:
        for pair, vector in zip(pairs, vectors, strict=True):
            relative = Path('text_embeddings')/(pair['audio_stem']+'.npy')
            np.save(args.output_dir/relative, np.asarray(vector, np.float32))
            stream.write(json.dumps({**pair, 'text_embedding_path':str(relative)}, ensure_ascii=False)+'\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pairs', type=Path, required=True)
    ap.add_argument('--audio-dir', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--text-model', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--batch-size', type=int, default=128)
    main(ap.parse_args())
