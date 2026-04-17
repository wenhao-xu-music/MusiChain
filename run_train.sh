#!/bin/bash
# MusiChain — Training script
# Runs 10-fold cross-validation on GTZAN as described in Section 4.1.
#
# Usage:
#   bash run_train.sh                    # Train all 10 folds
#   bash run_train.sh --fold 0           # Train a single fold
#   bash run_train.sh --config configs/ablation_no_tmf.yaml  # Ablation

CONFIG="${CONFIG:-configs/default.yaml}"
DEVICE="${DEVICE:-auto}"

# Parse arguments
FOLD_ARG=""
for arg in "$@"; do
    case $arg in
        --fold)
            shift
            FOLD_ARG="--fold $1"
            shift
            ;;
        --config)
            shift
            CONFIG="$1"
            shift
            ;;
    esac
done

if [ -n "$FOLD_ARG" ]; then
    echo "=== Training single fold ==="
    python train.py --config "$CONFIG" $FOLD_ARG --device "$DEVICE"
else
    echo "=== Training 10-fold cross-validation ==="
    for fold in $(seq 0 9); do
        echo ""
        echo "--- Fold $fold / 9 ---"
        python train.py --config "$CONFIG" --fold "$fold" --device "$DEVICE"
    done
    echo ""
    echo "=== All folds complete ==="
fi
