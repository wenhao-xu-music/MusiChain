"""
MusiChain evaluation script.

Evaluates a trained checkpoint on GTZAN, reporting overall accuracy and
per-genre precision/recall/F1 (Table 1 and Table 2 in the paper).

Usage:
    python evaluate.py --config configs/default.yaml --checkpoint checkpoints/best.pth
    python evaluate.py --config configs/default.yaml --checkpoint checkpoints/best.pth --fold 0
"""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from musichain import MusiChain
from musichain.audio_preprocessing import AudioConfig
from datasets import GTZANDataset
from datasets.gtzan_dataset import GTZAN_GENRES
from utils import load_config, setup_logger, compute_accuracy, compute_per_class_metrics, set_seed
from train import collate_fn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate MusiChain")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pth)")
    parser.add_argument("--fold", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
):
    """Run evaluation and return predictions and targets."""
    model.eval()
    all_preds, all_targets = [], []

    for mel, labels in loader:
        mel = mel.to(device, dtype=torch.float32)
        labels = labels.to(device)

        logits = model(mel)
        preds = logits.argmax(dim=1)
        all_preds.append(preds)
        all_targets.append(labels)

    return torch.cat(all_preds), torch.cat(all_targets)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    if args.fold is not None:
        cfg["data"]["fold"] = args.fold
    fold = cfg["data"]["fold"]

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    set_seed(cfg["train"].get("seed", 3407))
    logger = setup_logger("evaluate")

    # Audio config
    audio_cfg = AudioConfig(
        sample_rate=cfg["audio"]["sample_rate"],
        n_mels=cfg["audio"]["n_mels"],
        n_fft=cfg["audio"]["n_fft"],
        hop_length=cfg["audio"]["hop_length"],
        segment_length=cfg["audio"]["segment_length"],
        normalize=cfg["audio"]["normalize"],
    )

    # Dataset
    val_ds = GTZANDataset(
        root=cfg["data"]["root"], split="val", fold=fold,
        n_folds=cfg["data"]["n_folds"], audio_config=audio_cfg,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
        num_workers=cfg["train"].get("num_workers", 4), collate_fn=collate_fn,
    )

    logger.info(f"Evaluating fold {fold} | {len(val_ds)} clips | Device: {device}")

    # Model
    model_cfg = cfg["model"]
    model = MusiChain(
        num_classes=model_cfg["num_classes"],
        d_model=model_cfg["d_model"],
        num_freq_bins=model_cfg["num_freq_bins"],
        segment_length=model_cfg["segment_length"],
        n_blocks=model_cfg["n_blocks"],
        tokens_per_block=model_cfg["tokens_per_block"],
        num_summary_tokens=model_cfg["num_summary_tokens"],
        encoder_layers=model_cfg["encoder_layers"],
        encoder_heads=model_cfg["encoder_heads"],
        encoder_ffn_dim=model_cfg["encoder_ffn_dim"],
        dropout=model_cfg["dropout"],
    ).to(device)

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info(f"Loaded checkpoint: {args.checkpoint}")
    if "val_acc" in ckpt:
        logger.info(f"  Checkpoint val_acc: {ckpt['val_acc']*100:.1f}%")

    # Evaluate
    preds, targets = evaluate(model, val_loader, device)
    acc = compute_accuracy(preds, targets)
    logger.info(f"Overall Accuracy: {acc*100:.1f}%")

    # Per-class metrics
    per_class = compute_per_class_metrics(preds, targets, GTZAN_GENRES)
    logger.info("Per-genre results:")
    logger.info(f"  {'Genre':<12} {'Prec':>6} {'Rec':>6} {'F1':>6}")
    logger.info(f"  {'-'*32}")
    for genre, m in per_class.items():
        logger.info(f"  {genre:<12} {m['precision']:>5.1f}% {m['recall']:>5.1f}% {m['f1']:>5.1f}%")


if __name__ == "__main__":
    main()
