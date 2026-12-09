"""Extract audio-tower weights from a user-supplied local model checkpoint."""
import argparse
from dupar.audio_encoder import extract_qwen3_omni_audio_weights

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True, help='Local safetensors file or model directory')
    ap.add_argument('--output-dir', required=True)
    args = ap.parse_args()
    extract_qwen3_omni_audio_weights(args.source, args.output_dir)
