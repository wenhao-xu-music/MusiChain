#!/usr/bin/env bash
set -euo pipefail

for variant in no_tmf single_block no_mae no_summarization; do
    CONFIG="configs/ablation_$variant.yaml" bash run_train.sh "$@"
done
