#!/usr/bin/env bash
set -euo pipefail

if (( $# > 0 )); then
    python evaluate.py "$@"
else
    for seed in 42 2024 3407; do
        for fold in {0..9}; do
            name="musichain_gtzan_cv${seed}_seed${seed}_fold${fold}"
            python evaluate.py --checkpoint "checkpoints/$name/best.pth" --device "${DEVICE:-auto}" \
                --output "results/val/$name.csv"
        done
    done
fi
