"""GTZAN inventory, deterministic partition manifests, and audio loading."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from torch.utils.data import Dataset

from musichain.audio_preprocessing import AudioConfig, AudioPreprocessor

GTZAN_GENRES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
]
N_FOLDS = 10
TEST_PER_GENRE = 20


def inventory(root):
    root = Path(root)
    for name in ("genres_original", "genres"):
        if (root / name).is_dir():
            root = root / name
            break
    files = {}
    for genre in GTZAN_GENRES:
        for path in sorted((root / genre).iterdir()):
            if path.is_file() and path.suffix.lower() in {".wav", ".au"}:
                clip_id = path.stem
                if not clip_id.startswith(f"{genre}.") or clip_id in files:
                    raise ValueError(f"Unexpected or duplicate GTZAN clip ID: {path}")
                files[clip_id] = path
    return files


def make_manifest(files, test_seed, cv_seeds, excluded):
    if len(set(cv_seeds)) != 3 or len(cv_seeds) != 3:
        raise ValueError("Supply three distinct CV split seeds.")
    if set(excluded) - set(files):
        raise ValueError("An excluded clip was not found in the audio inventory.")
    test, development = [], {}
    for genre_index, genre in enumerate(GTZAN_GENRES):
        ids = sorted(key for key in files if key.split(".")[0] == genre)
        if len(ids) != 100:
            raise ValueError(f"Expected the 100 original {genre} IDs, found {len(ids)}.")
        ids = [key for key in ids if key not in excluded]
        if len(ids) < TEST_PER_GENRE + N_FOLDS:
            raise ValueError(f"Too few usable clips for {genre}.")
        random.Random(test_seed + genre_index).shuffle(ids)
        test.extend(ids[:TEST_PER_GENRE])
        development[genre] = sorted(ids[TEST_PER_GENRE:])
    folds = {}
    for seed in cv_seeds:
        parts = [[] for _ in range(N_FOLDS)]
        for genre_index, ids in enumerate(development.values()):
            order = ids.copy()
            random.Random(seed + genre_index).shuffle(order)
            for index, clip_id in enumerate(order):
                parts[(index + genre_index) % N_FOLDS].append(clip_id)
        folds[str(seed)] = [sorted(part) for part in parts]
    return {
        "schema": 1, "test_seed": test_seed, "fixed_test": sorted(test),
        "cv_validation": folds, "excluded": dict(sorted(excluded.items())),
    }


def load_manifest(path, files=None):
    raw = Path(path).read_bytes()
    manifest = json.loads(raw)
    test = manifest["fixed_test"]
    cv = manifest["cv_validation"]
    if (manifest.get("schema") != 1 or len(cv) != 3 or
            len({int(seed) for seed in cv}) != 3 or
            any(seed != str(int(seed)) for seed in cv)):
        raise ValueError("Expected schema 1 and three integer CV split seeds.")
    if len(test) != 200 or len(set(test)) != 200 or any(
        sum(key.split(".")[0] == genre for key in test) != TEST_PER_GENRE
        for genre in GTZAN_GENRES
    ):
        raise ValueError("Fixed test must contain 20 unique clips per genre.")
    excluded = manifest["excluded"]
    if not isinstance(excluded, dict) or any(not str(reason).strip() for reason in excluded.values()):
        raise ValueError("Exclusions must map clip IDs to reasons.")
    development = None
    for parts in cv.values():
        flat = [key for part in parts for key in part]
        if (len(parts) != N_FOLDS or any(not part for part in parts) or
                len(set(flat)) != len(flat) or set(flat).intersection(test) or
                set(flat + test).intersection(excluded)):
            raise ValueError("CV folds must cover development once and exclude all test and excluded IDs.")
        if development is None:
            development = set(flat)
        elif development != set(flat):
            raise ValueError("Every CV run must cover the same development partition.")
    expected = development | set(test) | set(excluded)
    if len(expected) != 1000 or any(
        sum(key.split(".")[0] == genre for key in expected) != 100 for genre in GTZAN_GENRES
    ):
        raise ValueError("Manifest must account for all 100 original IDs per genre.")
    if files is not None and expected != set(files):
        raise ValueError("The audio inventory does not match the manifest.")
    return manifest, hashlib.sha256(raw).hexdigest()


class GTZANDataset(Dataset):
    """Load only the clips assigned to the requested partition."""

    def __init__(self, files, manifest, split, cv_seed, fold, audio_config=None):
        if split not in {"train", "val", "test"} or not 0 <= fold < N_FOLDS:
            raise ValueError("Invalid partition or fold.")
        if split == "test":
            self.clip_ids = manifest["fixed_test"]
        else:
            parts = manifest["cv_validation"][str(cv_seed)]
            self.clip_ids = parts[fold] if split == "val" else sorted(
                clip for index, part in enumerate(parts) if index != fold for clip in part
            )
        self.files = files
        self.preprocessor = AudioPreprocessor(audio_config)

    def __len__(self):
        return len(self.clip_ids)

    def __getitem__(self, idx):
        clip_id = self.clip_ids[idx]
        try:
            mel = self.preprocessor.from_file(str(self.files[clip_id]))
        except Exception as exc:
            raise RuntimeError(f"Audio preprocessing failed for {clip_id}: {self.files[clip_id]}") from exc
        return mel.flatten(0, 1), GTZAN_GENRES.index(clip_id.split(".")[0])
