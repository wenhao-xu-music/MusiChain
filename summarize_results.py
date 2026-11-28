"""Summarize verified GTZAN prediction exports without treating repeated clips as independent."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from datasets.gtzan_dataset import GTZAN_GENRES, N_FOLDS, load_manifest

GENRES = GTZAN_GENRES
GENRE_INDEX = {genre: i for i, genre in enumerate(GENRES)}


def read_predictions(path, split, manifest, manifest_hash):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path}: empty prediction export.")
    metadata_keys = ("split", "manifest_sha256", "configuration_sha256", "checkpoint_sha256",
                     "run_id", "cv_seed", "training_seed", "fold", "epoch")
    meta = {key: rows[0][key] for key in metadata_keys}
    if any(row[key] != meta[key] for key in metadata_keys for row in rows):
        raise ValueError(f"{path}: expected a single checkpoint and partition.")
    if meta["split"] != split or meta["manifest_sha256"] != manifest_hash:
        raise ValueError(f"{path}: partition or manifest hash differs.")
    fold = int(meta["fold"])
    if not 0 <= fold < N_FOLDS or meta["cv_seed"] not in manifest["cv_validation"]:
        raise ValueError(f"{path}: unknown training fold.")
    expected_ids = set(manifest["fixed_test"] if split == "test" else
                       manifest["cv_validation"][meta["cv_seed"]][fold])
    if len(rows) != len(expected_ids) or {row["clip_id"] for row in rows} != expected_ids:
        raise ValueError(f"{path}: incomplete, duplicate, or unexpected clip IDs.")
    labels = {}
    for row in rows:
        clip = row["clip_id"]
        genre = clip.split(".")[0]
        if row["true_genre"] != genre or row["predicted_genre"] not in GENRE_INDEX:
            raise ValueError(f"{path}: invalid genre for {clip}.")
        labels[clip] = GENRE_INDEX[row["predicted_genre"]]
    return meta, labels


def confusion(targets, predictions):
    return np.bincount(len(GENRES) * targets + predictions, minlength=len(GENRES)**2).reshape(
        len(GENRES), len(GENRES)
    )


def class_metrics(matrix):
    true_positive = np.diag(matrix)
    support, predicted = matrix.sum(axis=1), matrix.sum(axis=0)
    precision = true_positive / np.maximum(1, predicted)
    recall = true_positive / np.maximum(1, support)
    f1 = 2 * true_positive / np.maximum(1, predicted + support)
    return precision, recall, f1


def summarize_test(records, bootstrap_seed, bootstrap_replicates):
    if len(records) != 5 or len({meta["run_id"] for meta, _ in records}) != 5:
        raise ValueError("Supply predictions from five prespecified, distinct test checkpoints.")
    ids = sorted(records[0][1])
    targets = np.array([GENRE_INDEX[key.split(".")[0]] for key in ids])
    predictions = np.array([[labels[key] for key in ids] for _, labels in records])
    matrices = np.array([confusion(targets, pred) for pred in predictions])
    metrics = np.array([class_metrics(matrix) for matrix in matrices])
    accuracies = (predictions == targets).mean(axis=1)
    macro_f1 = metrics[:, 2, :].mean(axis=1)
    rng = np.random.default_rng(bootstrap_seed)
    class_idx = [np.flatnonzero(targets == index) for index in range(len(GENRES))]
    bootstrap_accuracy, bootstrap_f1 = [], []
    for _ in range(bootstrap_replicates):
        indices = np.concatenate([rng.choice(group, len(group), replace=True) for group in class_idx])
        bootstrap_accuracy.append((predictions[:, indices] == targets[indices]).mean())
        bootstrap_f1.append(mean(float(class_metrics(confusion(targets[indices], pred[indices]))[2].mean())
                                 for pred in predictions))

    def aggregate(values, draws):
        return {"mean": float(values.mean()), "sample_sd": stdev(values.tolist()),
                "conditional_clip_bootstrap_ci95": np.quantile(draws, [0.025, 0.975]).tolist()}

    averaged = metrics.mean(axis=0)
    mean_matrix = matrices.mean(axis=0)
    return {
        "n_unique_clips": len(ids), "n_models": 5,
        "bootstrap": {"seed": bootstrap_seed, "replicates": bootstrap_replicates,
                      "unit": "clip, stratified by true genre, shared across models"},
        "accuracy": aggregate(accuracies, bootstrap_accuracy),
        "macro_f1": aggregate(macro_f1, bootstrap_f1),
        "checkpoints": [dict(meta, accuracy=float(acc), macro_f1=float(f1))
                        for (meta, _), acc, f1 in zip(records, accuracies, macro_f1)],
        "per_genre": [
            {"genre": genre, "support": int((targets == index).sum()),
             "precision": float(averaged[0, index]), "recall": float(averaged[1, index]),
             "f1": float(averaged[2, index])} for index, genre in enumerate(GENRES)
        ],
        "confusion_genre_order": GENRES,
        "confusion_mean_counts_per_model": mean_matrix.tolist(),
        "confusion_row_normalized": (mean_matrix / mean_matrix.sum(axis=1, keepdims=True)).tolist(),
    }


def summarize_cv(records, manifest):
    scores = {}
    for meta, labels in records:
        key = (meta["cv_seed"], int(meta["fold"]))
        if key in scores:
            raise ValueError(f"Duplicate CV fold: {key}.")
        scores[key] = mean(key.split(".")[0] == GENRES[pred] for key, pred in labels.items())
    expected = {(seed, fold) for seed in manifest["cv_validation"] for fold in range(N_FOLDS)}
    if set(scores) != expected:
        raise ValueError("Supply exactly ten validation exports for each of the three CV splits.")
    runs = []
    for seed in manifest["cv_validation"]:
        folds = [scores[(seed, fold)] for fold in range(N_FOLDS)]
        runs.append({"cv_seed": int(seed), "fold_accuracies": folds, "mean_accuracy": mean(folds)})
    return {"runs": runs, "mean_accuracy": mean(run["mean_accuracy"] for run in runs),
            "descriptive_sample_sd_of_three_run_means": stdev(run["mean_accuracy"] for run in runs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--input-dir", required=True, help="Directory of one model variant's CSV exports")
    parser.add_argument("--output", required=True)
    parser.add_argument("--bootstrap-seed", type=int, default=7319)
    parser.add_argument("--bootstrap-replicates", type=int, default=10000)
    args = parser.parse_args()
    if args.bootstrap_seed < 0 or args.bootstrap_replicates < 1000:
        parser.error("Use a nonnegative bootstrap seed and at least 1,000 replicates.")
    manifest, manifest_hash = load_manifest(args.manifest)
    records = [read_predictions(path, args.split, manifest, manifest_hash)
               for path in sorted(Path(args.input_dir).glob("*.csv"))]
    if (len({meta["configuration_sha256"] for meta, _ in records}) != 1 or
            len({meta["checkpoint_sha256"] for meta, _ in records}) != len(records)):
        raise ValueError("Supply distinct checkpoints from a single model and audio configuration.")
    summary = (summarize_test(records, args.bootstrap_seed, args.bootstrap_replicates)
               if args.split == "test" else summarize_cv(records, manifest))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(dict(split=args.split, manifest_sha256=manifest_hash, **summary), handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
