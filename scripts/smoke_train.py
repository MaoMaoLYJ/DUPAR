"""Run actual training code with tiny random weights and synthetic fixtures.

This validates execution, not pretrained-model accuracy or paper reproduction.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import socket
import signal
import numpy as np
import soundfile as sf
import torch
from dupar.audio_encoder import Qwen3OmniInitializedAudioEncoder
from dupar.audio_encoder_adaptation import TaskAdaptedAudioEncoder


def run(root, distributed):
    torch.set_num_threads(1)
    cfg = dict(d_model=16, encoder_layers=2, encoder_attention_heads=4, encoder_ffn_dim=32,
        num_mel_bins=128, output_dim=16, downsample_hidden_size=4)
    base = root/'base'; base.mkdir()
    (base/'config.json').write_text(json.dumps(cfg))
    torch.manual_seed(5)
    torch.save(Qwen3OmniInitializedAudioEncoder(cfg).state_dict(), base/'audio_encoder.pt')
    audio = root/'audio'; audio.mkdir()
    wave = (.05*np.sin(2*np.pi*220*np.arange(4000)/16000)).astype(np.float32)
    rng = np.random.default_rng(7)
    for split in ['train', 'validation']:
        entries = []
        for i in range(2):
            stem = f'{split}_vague_{i}' if i == 0 else f'{split}_plain_{i}'
            sf.write(audio/(stem+'.wav'), wave, 16000)
            target = rng.normal(size=1024).astype(np.float32)
            target /= np.linalg.norm(target)
            np.save(root/(stem+'.npy'), target)
            entries.append(dict(audio_stem=stem, text_embedding_path=stem+'.npy'))
        (root/(split+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in entries))
    train = Path(__file__).with_name('train_speech_text_alignment.py')
    cmd = [sys.executable]
    if distributed:
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        cmd += ['-m', 'torch.distributed.run', '--rdzv-backend=static', '--master-addr=127.0.0.1',
                f'--master-port={port}', '--nnodes=1', '--nproc-per-node=2', '--max-restarts=0']
    cmd += [str(train), '--base-audio-encoder-dir', str(base), '--train-manifest', str(root/'train.jsonl'),
        '--validation-manifest', str(root/'validation.jsonl'), '--audio-dir', str(audio),
        '--output-dir', str(root/'checkpoints'), '--device', 'cpu', '--frozen-layer-count', '1',
        '--lora-rank', '2', '--lora-alpha', '4', '--batch-size', '2', '--noise-probability', '0', '--seed', '9',
        '--epochs', '3' if distributed else '1', '--patience', '1']
    if distributed:
        cmd += ['--distributed', '--backend', 'gloo', '--lora-learning-rate', '0', '--encoder-learning-rate', '0']
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    if sys.platform == 'darwin':
        env['GLOO_SOCKET_IFNAME'] = 'lo0'
    with (root/'training.log').open('w') as log:
        process = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            process.wait(timeout=180)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise RuntimeError('Smoke test timed out; see training.log')
    if process.returncode:
        raise RuntimeError((root/'training.log').read_text())
    path = root/'checkpoints/best_lora_v6.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    assert np.isfinite(checkpoint['train_loss']) and np.isfinite(checkpoint['val_loss'])
    if distributed:
        assert (root/'checkpoints/checkpoint_epoch02.pt').exists()
        assert not (root/'checkpoints/checkpoint_epoch03.pt').exists(), 'Both ranks should stop together'
    else:
        assert any(v.abs().sum().item() > 0 for k, v in checkpoint['lora_state_dict'].items() if int(k.split('_')[-1]) % 2)
    restored = TaskAdaptedAudioEncoder.from_checkpoint(base_model_dir=base, checkpoint_path=path, device='cpu')
    vector = restored.encode(wave)
    assert vector.shape == (1024,) and np.isfinite(vector).all()
    np.testing.assert_allclose(np.linalg.norm(vector), 1, atol=1e-5)
    print(json.dumps(dict(status='passed', test='two_process_early_stop' if distributed else 'forward_backward_save_reload',
        synthetic_data=True, random_tiny_encoder=True, paper_metrics_reproduced=False,
        embedding_shape=list(vector.shape))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--distributed', action='store_true')
    ap.add_argument('--work-dir', type=Path)
    args = ap.parse_args()
    if args.work_dir:
        args.work_dir.mkdir(parents=True, exist_ok=False)
        run(args.work_dir, args.distributed)
    else:
        with tempfile.TemporaryDirectory(prefix='dupar-smoke-') as directory:
            run(Path(directory), args.distributed)
