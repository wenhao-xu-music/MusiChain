"""
MusiChain training script.

Trains the MusiChain model on GTZAN with 10-fold cross-validation.
Adapted from the LMTTM-VMI training pipeline, restructured for audio.

Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml --fold 3
"""

from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from musichain import MusiChain
from musichain.audio_preprocessing import AudioConfig
from datasets import GTZANDataset
from utils import load_config, setup_logger, compute_accuracy, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MusiChain")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--fold", type=int, default=None,
                        help="Override fold index (0-9)")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: 'cuda', 'cpu', or 'auto'")
    return parser.parse_args()


def collate_fn(batch):
    """Pad mel-spectrograms to the same length within a batch."""
    mels, labels = zip(*batch)
    max_len = max(m.size(0) for m in mels)
    padded = []
    for m in mels:
        if m.size(0) < max_len:
            pad = torch.zeros(max_len - m.size(0), m.size(1))
            m = torch.cat([m, pad], dim=0)
        padded.append(m)
    return torch.stack(padded), torch.tensor(labels, dtype=torch.long)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
) -> float:
    """Train for one epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for mel, labels in loader:
        mel = mel.to(device, dtype=torch.float32)
        labels = labels.to(device)

        logits = model(mel)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Validate and return accuracy."""
    model.eval()
    all_preds, all_targets = [], []

    for mel, labels in loader:
        mel = mel.to(device, dtype=torch.float32)
        labels = labels.to(device)

        logits = model(mel)
        preds = logits.argmax(dim=1)
        all_preds.append(preds)
        all_targets.append(labels)

    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    return compute_accuracy(all_preds, all_targets)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # Override fold if specified
    if args.fold is not None:
        cfg["data"]["fold"] = args.fold

    fold = cfg["data"]["fold"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Seed
    set_seed(train_cfg.get("seed", 3407))

    # Logger
    exp_name = cfg["logging"]["experiment_name"]
    log_dir = os.path.join(cfg["logging"]["log_dir"], f"{exp_name}_fold{fold}")
    logger = setup_logger(f"train_fold{fold}", log_dir)
    logger.info(f"Config: {args.config} | Fold: {fold} | Device: {device}")

    # Audio config
    audio_cfg = AudioConfig(
        sample_rate=cfg["audio"]["sample_rate"],
        n_mels=cfg["audio"]["n_mels"],
        n_fft=cfg["audio"]["n_fft"],
        hop_length=cfg["audio"]["hop_length"],
        segment_length=cfg["audio"]["segment_length"],
        normalize=cfg["audio"]["normalize"],
    )

    # Datasets
    train_ds = GTZANDataset(
        root=cfg["data"]["root"], split="train", fold=fold,
        n_folds=cfg["data"]["n_folds"], audio_config=audio_cfg,
    )
    val_ds = GTZANDataset(
        root=cfg["data"]["root"], split="val", fold=fold,
        n_folds=cfg["data"]["n_folds"], audio_config=audio_cfg,
    )

    train_loader = DataLoader(
        train_ds, batch_size=train_cfg["batch_size"], shuffle=True,
        num_workers=train_cfg.get("num_workers", 4), drop_last=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_cfg["batch_size"], shuffle=False,
        num_workers=train_cfg.get("num_workers", 4), drop_last=False,
        collate_fn=collate_fn,
    )

    logger.info(f"Train: {len(train_ds)} clips | Val: {len(val_ds)} clips")

    # Model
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

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {num_params / 1e6:.2f}M")

    # Optimizer and scheduler
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])
    criterion = nn.CrossEntropyLoss()

    # Checkpoint directory
    ckpt_dir = os.path.join(cfg["logging"]["checkpoint_dir"], f"{exp_name}_fold{fold}")
    os.makedirs(ckpt_dir, exist_ok=True)

    # Training loop
    best_acc = 0.0
    for epoch in range(1, train_cfg["epochs"] + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            grad_clip=train_cfg.get("gradient_clip", 1.0),
        )
        scheduler.step()

        # Validate
        val_acc = 0.0
        if epoch % train_cfg.get("val_interval", 1) == 0:
            val_acc = validate(model, val_loader, device)

        elapsed = time.time() - t0
        logger.info(
            f"Epoch {epoch:03d}/{train_cfg['epochs']} | "
            f"Loss: {train_loss:.4f} | Val Acc: {val_acc*100:.1f}% | "
            f"LR: {scheduler.get_last_lr()[0]:.6f} | Time: {elapsed:.1f}s"
        )

        # Save checkpoint
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "config": cfg,
            }, os.path.join(ckpt_dir, "best.pth"))
            logger.info(f"  → New best: {best_acc*100:.1f}%")

    logger.info(f"Training complete. Best val accuracy: {best_acc*100:.1f}%")


if __name__ == "__main__":
    main()
