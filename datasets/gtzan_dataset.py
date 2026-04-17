"""
GTZAN dataset loader for MusiChain.

Supports the standard 10-fold cross-validation protocol described in Section 4.1.
GTZAN contains 1,000 clips of 30 seconds each across 10 genres:
    Blues, Classical, Country, Disco, Hip-hop, Jazz, Metal, Pop, Reggae, Rock.

Usage:
    dataset = GTZANDataset(root="./data/gtzan", split="train", fold=0)
    mel, label = dataset[0]  # mel: (T, 128), label: int
"""

from __future__ import annotations

import os
import glob
from typing import List, Tuple, Optional, Callable

import torch
from torch.utils.data import Dataset

from musichain.audio_preprocessing import AudioPreprocessor, AudioConfig


GTZAN_GENRES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
]


def get_gtzan_fold_splits(
    root: str,
    n_folds: int = 10,
    fold: int = 0,
    seed: int = 3407,
) -> Tuple[List[str], List[int], List[str], List[int]]:
    """Generate train/val file lists for a given fold.

    Each genre has 100 clips. We split each genre into n_folds equal parts
    and hold out one part as validation.

    Returns:
        (train_files, train_labels, val_files, val_labels)
    """
    import random
    rng = random.Random(seed)

    all_files, all_labels = [], []
    for genre_idx, genre in enumerate(GTZAN_GENRES):
        genre_dir = os.path.join(root, "genres_original", genre)
        if not os.path.isdir(genre_dir):
            genre_dir = os.path.join(root, genre)
        files = sorted(glob.glob(os.path.join(genre_dir, "*.wav")))
        if not files:
            files = sorted(glob.glob(os.path.join(genre_dir, "*.au")))
        rng_copy = random.Random(seed + genre_idx)
        rng_copy.shuffle(files)
        all_files.extend(files)
        all_labels.extend([genre_idx] * len(files))

    # Stratified split per genre
    train_files, train_labels = [], []
    val_files, val_labels = [], []

    for genre_idx in range(len(GTZAN_GENRES)):
        indices = [i for i, l in enumerate(all_labels) if l == genre_idx]
        fold_size = len(indices) // n_folds
        val_start = fold * fold_size
        val_end = val_start + fold_size

        for j, idx in enumerate(indices):
            if val_start <= j < val_end:
                val_files.append(all_files[idx])
                val_labels.append(all_labels[idx])
            else:
                train_files.append(all_files[idx])
                train_labels.append(all_labels[idx])

    return train_files, train_labels, val_files, val_labels


class GTZANDataset(Dataset):
    """PyTorch Dataset for GTZAN with on-the-fly mel-spectrogram extraction.

    Args:
        root: Path to GTZAN dataset root.
        split: "train" or "val".
        fold: Cross-validation fold index (0-9).
        n_folds: Total number of folds.
        audio_config: AudioConfig for preprocessing.
        transform: Optional transform applied to the mel-spectrogram tensor.
        seed: Random seed for fold splitting.
    """

    def __init__(
        self,
        root: str,
        split: str = "train",
        fold: int = 0,
        n_folds: int = 10,
        audio_config: Optional[AudioConfig] = None,
        transform: Optional[Callable] = None,
        seed: int = 3407,
    ):
        super().__init__()
        assert split in ("train", "val"), f"split must be 'train' or 'val', got {split}"

        train_f, train_l, val_f, val_l = get_gtzan_fold_splits(
            root, n_folds, fold, seed
        )
        if split == "train":
            self.files, self.labels = train_f, train_l
        else:
            self.files, self.labels = val_f, val_l

        self.preprocessor = AudioPreprocessor(audio_config)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path = self.files[idx]
        label = self.labels[idx]

        try:
            mel = self.preprocessor.from_file(path)  # (N, L_s, F)
        except Exception:
            # Return zeros on load failure (rare corrupt files in GTZAN)
            mel = torch.zeros(1, self.preprocessor.cfg.segment_length,
                              self.preprocessor.cfg.n_mels)
            label = 0

        # Flatten segments back to (T', F) for model input
        N, L_s, F = mel.shape
        mel = mel.reshape(N * L_s, F)  # (T', F)

        if self.transform is not None:
            mel = self.transform(mel)

        return mel, label
