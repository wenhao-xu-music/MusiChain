"""Export one verified checkpoint's clip-level GTZAN predictions."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from datasets.gtzan_dataset import GTZANDataset, GTZAN_GENRES, inventory, load_manifest
from musichain import MusiChain
from musichain.audio_preprocessing import AudioConfig
from train import collate_fn
from utils import set_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--root", help="Override the checkpoint's data location")
    parser.add_argument("--manifest", help="Path to the original manifest, with identical bytes")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    path = Path(args.checkpoint)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    data = cfg["data"]
    files = inventory(args.root or data["root"])
    manifest, manifest_hash = load_manifest(args.manifest or data["manifest"], files)
    if checkpoint.get("manifest_sha256") != manifest_hash:
        raise ValueError("Checkpoint has no matching manifest provenance. Use verified checkpoints.")
    cv_seed, fold = data["cv_seed"], data["fold"]
    audio = AudioConfig(**cfg["audio"])
    dataset = GTZANDataset(files, manifest, args.split, cv_seed, fold, audio)
    set_seed(cfg["train"]["seed"])
    loader = DataLoader(
        dataset, batch_size=cfg["train"]["batch_size"], shuffle=False,
        num_workers=cfg["train"]["num_workers"], collate_fn=collate_fn,
    )
    model = MusiChain(**cfg["model"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        predictions = [
            (int(target), int(prediction))
            for features, targets in loader
            for target, prediction in zip(targets, model(features.to(device)).argmax(1).cpu())
        ]
    signature = hashlib.sha256(json.dumps(
        {"model": cfg["model"], "audio": cfg["audio"]}, sort_keys=True
    ).encode()).hexdigest()
    checkpoint_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "run_id", "cv_seed", "training_seed", "fold", "epoch", "clip_id",
                         "true_genre", "predicted_genre", "manifest_sha256", "configuration_sha256",
                         "checkpoint_sha256"])
        writer.writerows(
            [args.split, checkpoint["run_id"], cv_seed, cfg["train"]["seed"], fold, checkpoint["epoch"],
             clip, GTZAN_GENRES[y], GTZAN_GENRES[pred], manifest_hash, signature, checkpoint_hash]
            for clip, (y, pred) in zip(dataset.clip_ids, predictions)
        )
    accuracy = sum(y == pred for y, pred in predictions) / len(predictions)
    print(f"{args.split} accuracy: {accuracy:.2%} over {len(predictions)} clips. Exported {output}.")


if __name__ == "__main__":
    main()
