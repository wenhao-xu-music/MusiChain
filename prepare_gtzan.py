"""Create a deterministic GTZAN manifest after validating the audio files."""

import argparse
import json
from pathlib import Path

from datasets.gtzan_dataset import inventory, make_manifest
from musichain.audio_preprocessing import AudioConfig, AudioPreprocessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--test-seed", type=int, default=3407)
    parser.add_argument("--cv-seeds", type=int, nargs=3, default=[42, 2024, 3407])
    parser.add_argument("--exclude-json", help="JSON object mapping excluded clip IDs to reasons")
    parser.add_argument("--backend", choices=["torchaudio", "librosa"], default="torchaudio")
    args = parser.parse_args()
    files = inventory(args.root)
    excluded = json.loads(Path(args.exclude_json).read_text(encoding="utf-8")) if args.exclude_json else {}
    if not isinstance(excluded, dict) or any(not isinstance(reason, str) or not reason.strip() for reason in excluded.values()):
        raise ValueError("Exclusions must map clip IDs to nonempty reasons.")
    manifest = make_manifest(files, args.test_seed, args.cv_seeds, excluded)
    preprocessor = AudioPreprocessor(AudioConfig(backend=args.backend))
    errors = []
    for clip_id, path in files.items():
        if clip_id in excluded:
            continue
        try:
            preprocessor.from_file(str(path))
        except Exception as exc:
            errors.append(f"{clip_id}: {exc}")
    if errors:
        raise SystemExit("Audio audit failed. Repair the source or record exclusions explicitly:\n" + "\n".join(errors))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {output}. Retain this manifest with the experiment outputs.")


if __name__ == "__main__":
    main()
