"""
MusiChain single-file inference script.

Classify the genre of an audio file using a trained MusiChain checkpoint.

Usage:
    python inference.py --audio path/to/song.wav --checkpoint checkpoints/best.pth
"""

from __future__ import annotations

import argparse

import torch

from musichain import MusiChain, AudioPreprocessor
from musichain.audio_preprocessing import AudioConfig
from datasets.gtzan_dataset import GTZAN_GENRES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MusiChain inference")
    parser.add_argument("--audio", type=str, required=True,
                        help="Path to audio file (.wav)")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained checkpoint (.pth)")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Load checkpoint and extract config
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg = ckpt.get("config", {})
    model_cfg = cfg.get("model", {})

    # Build model
    model = MusiChain(
        num_classes=model_cfg.get("num_classes", 10),
        d_model=model_cfg.get("d_model", 256),
        num_freq_bins=model_cfg.get("num_freq_bins", 128),
        segment_length=model_cfg.get("segment_length", 64),
        n_blocks=model_cfg.get("n_blocks", 8),
        tokens_per_block=model_cfg.get("tokens_per_block", 32),
        num_summary_tokens=model_cfg.get("num_summary_tokens", 32),
        encoder_layers=model_cfg.get("encoder_layers", 4),
        encoder_heads=model_cfg.get("encoder_heads", 8),
        encoder_ffn_dim=model_cfg.get("encoder_ffn_dim", 768),
        dropout=0.0,  # No dropout at inference
        disable_tmf=model_cfg.get("disable_tmf", False),
        replace_mae=model_cfg.get("replace_mae", False),
        disable_token_summarization=model_cfg.get("disable_token_summarization", False),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Preprocess audio
    audio_cfg_dict = cfg.get("audio", {})
    audio_cfg = AudioConfig(
        sample_rate=audio_cfg_dict.get("sample_rate", 22050),
        n_mels=audio_cfg_dict.get("n_mels", 128),
        n_fft=audio_cfg_dict.get("n_fft", 2048),
        hop_length=audio_cfg_dict.get("hop_length", 512),
        segment_length=audio_cfg_dict.get("segment_length", 64),
        normalize=audio_cfg_dict.get("normalize", True),
        backend=audio_cfg_dict.get("backend", "torchaudio"),
    )
    preprocessor = AudioPreprocessor(audio_cfg)
    segments = preprocessor.from_file(args.audio)  # (N, L_s, F)
    N, L_s, F = segments.shape
    mel = segments.reshape(1, N * L_s, F).to(device)  # (1, T, F)

    # Inference
    with torch.no_grad():
        logits = model(mel)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        pred_idx = probs.argmax().item()

    # Display results
    print(f"\nFile: {args.audio}")
    print(f"Predicted genre: {GTZAN_GENRES[pred_idx]} ({probs[pred_idx]*100:.1f}%)")
    print(f"\nAll probabilities:")
    for i, genre in enumerate(GTZAN_GENRES):
        bar = "█" * int(probs[i] * 40)
        print(f"  {genre:<12} {probs[i]*100:5.1f}% {bar}")


if __name__ == "__main__":
    main()
