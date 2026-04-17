"""
Evaluation metrics for music genre classification.
"""

from __future__ import annotations

from typing import Dict, List

import torch
import numpy as np


def compute_accuracy(preds: torch.Tensor, targets: torch.Tensor) -> float:
    """Compute overall classification accuracy.

    Args:
        preds: Predicted class indices (B,).
        targets: Ground-truth class indices (B,).

    Returns:
        Accuracy as a float in [0, 1].
    """
    return (preds == targets).float().mean().item()


def compute_per_class_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    class_names: List[str],
) -> Dict[str, Dict[str, float]]:
    """Compute per-class precision, recall, and F1.

    Args:
        preds: Predicted class indices (N,).
        targets: Ground-truth class indices (N,).
        class_names: List of genre names.

    Returns:
        Dict mapping genre name → {precision, recall, f1}.
    """
    num_classes = len(class_names)
    preds_np = preds.cpu().numpy()
    targets_np = targets.cpu().numpy()

    results = {}
    for c in range(num_classes):
        tp = int(((preds_np == c) & (targets_np == c)).sum())
        fp = int(((preds_np == c) & (targets_np != c)).sum())
        fn = int(((preds_np != c) & (targets_np == c)).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        results[class_names[c]] = {
            "precision": round(precision * 100, 1),
            "recall": round(recall * 100, 1),
            "f1": round(f1 * 100, 1),
        }

    return results
