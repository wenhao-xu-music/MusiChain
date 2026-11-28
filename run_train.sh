#!/usr/bin/env bash
set -euo pipefail

config="${CONFIG:-configs/default.yaml}"
device="${DEVICE:-auto}"
if (( $# > 0 )); then
    python train.py --config "$config" --device "$device" "$@"
else
    for seed in 42 2024 3407; do
        for fold in {0..9}; do
            python train.py --config "$config" --device "$device" --cv-seed "$seed" --seed "$seed" --fold "$fold"
        done
    done
fi
