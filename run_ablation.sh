#!/bin/bash
# MusiChain — Ablation study runner
# Trains all ablation configurations from Table 3 of the paper.
#
# Usage:
#   bash run_ablation.sh

DEVICE="${DEVICE:-auto}"

ABLATIONS=(
    "configs/ablation_no_tmf.yaml"
    "configs/ablation_single_block.yaml"
    "configs/ablation_no_mae.yaml"
    "configs/ablation_no_summarization.yaml"
)

for config in "${ABLATIONS[@]}"; do
    echo ""
    echo "=========================================="
    echo "  Ablation: $config"
    echo "=========================================="
    # Run fold 0 only for quick ablation (modify for full 10-fold)
    python train.py --config "$config" --fold 0 --device "$DEVICE"
done

echo ""
echo "=== All ablations complete ==="
