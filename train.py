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
import platform
from importlib.metadata import version

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

from musichain import MusiChain
from musichain.audio_preprocessing import AudioConfig
from datasets.gtzan_dataset import GTZANDataset, inventory, load_manifest
from utils import load_config, setup_logger, compute_accuracy, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MusiChain")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                        help="Path to YAML config file")
    parser.add_argument("--fold", type=int, default=None,
                        help="Override fold index (0-9)")
    parser.add_argument("--cv-seed", type=int, help="Development partition seed")
    parser.add_argument("--seed", type=int, help="Training RNG seed")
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

    if args.cv_seed is not None:
        cfg["data"]["cv_seed"] = args.cv_seed
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    fold = cfg["data"]["fold"]
    cv_seed = cfg["data"]["cv_seed"]
    run_seed = cfg["train"]["seed"]
    train_cfg = cfg["train"]
    model_cfg = cfg["model"]
    if not 1 <= train_cfg["val_interval"] <= train_cfg["epochs"]:
        raise ValueError("Validation interval must be within the total training epochs.")

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    # Seed
    set_seed(run_seed)

    # Logger
    exp_name = cfg["logging"]["experiment_name"]
    run_id = f"{exp_name}_cv{cv_seed}_seed{run_seed}_fold{fold}"
    log_dir = os.path.join(cfg["logging"]["log_dir"], run_id)
    logger = setup_logger(f"train_fold{fold}", log_dir)
    logger.info(f"Config: {args.config} | Fold: {fold} | Device: {device}")

    audio_cfg = AudioConfig(**cfg["audio"])
    if (audio_cfg.segment_length != model_cfg["segment_length"] or
            audio_cfg.n_mels != model_cfg["num_freq_bins"]):
        raise ValueError("Audio feature dimensions must match the model configuration.")

    # Datasets
    files = inventory(cfg["data"]["root"])
    manifest, manifest_hash = load_manifest(cfg["data"]["manifest"], files)
    train_ds = GTZANDataset(files, manifest, "train", cv_seed, fold, audio_cfg)
    val_ds = GTZANDataset(files, manifest, "val", cv_seed, fold, audio_cfg)
    environment = {
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": version("numpy"), "torch": str(torch.__version__),
        "audio_backend": audio_cfg.backend, "audio_version": version(audio_cfg.backend),
        "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
    }
    logger.info(f"Manifest SHA-256: {manifest_hash} | CV seed: {cv_seed} | Training seed: {run_seed}")
    logger.info(f"Environment: {environment}")

    train_loader = DataLoader(
        train_ds, batch_size=train_cfg["batch_size"], shuffle=True,
        num_workers=train_cfg.get("num_workers", 4), drop_last=True,
        collate_fn=collate_fn, generator=torch.Generator().manual_seed(run_seed),
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_cfg["batch_size"], shuffle=False,
        num_workers=train_cfg.get("num_workers", 4), drop_last=False,
        collate_fn=collate_fn,
    )

    logger.info(f"Train: {len(train_ds)} clips | Val: {len(val_ds)} clips")

    # Model
    model = MusiChain(**model_cfg).to(device)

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
    ckpt_dir = os.path.join(cfg["logging"]["checkpoint_dir"], run_id)
    os.makedirs(ckpt_dir, exist_ok=False)

    # Training loop
    best_acc = -1.0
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
        if epoch % train_cfg.get("val_interval", 1) == 0 and val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "config": cfg,
                "manifest_sha256": manifest_hash,
                "environment": environment,
                "run_id": run_id,
            }, os.path.join(ckpt_dir, "best.tmp"))
            os.replace(os.path.join(ckpt_dir, "best.tmp"), os.path.join(ckpt_dir, "best.pth"))
            logger.info(f"  → New best: {best_acc*100:.1f}%")

    logger.info(f"Training complete. Best val accuracy: {best_acc*100:.1f}%")


if __name__ == "__main__":
    main()
