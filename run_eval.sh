#!/bin/bash
# MusiChain — Evaluation script
# Evaluates trained checkpoints across all 10 folds.
#
# Usage:
#   bash run_eval.sh                                    # Evaluate all folds
#   bash run_eval.sh --fold 0 --checkpoint path/to/best.pth  # Single fold

CONFIG="${CONFIG:-configs/default.yaml}"
DEVICE="${DEVICE:-auto}"
EXP_NAME="musichain_gtzan"

# Parse arguments
FOLD_ARG=""
CKPT_ARG=""
for arg in "$@"; do
    case $arg in
        --fold)
            shift
            FOLD_ARG="$1"
            shift
            ;;
        --checkpoint)
            shift
            CKPT_ARG="$1"
            shift
            ;;
        --config)
            shift
            CONFIG="$1"
            shift
            ;;
    esac
done

if [ -n "$FOLD_ARG" ] && [ -n "$CKPT_ARG" ]; then
    echo "=== Evaluating fold $FOLD_ARG ==="
    python evaluate.py --config "$CONFIG" --fold "$FOLD_ARG" --checkpoint "$CKPT_ARG" --device "$DEVICE"
else
    echo "=== Evaluating all 10 folds ==="
    for fold in $(seq 0 9); do
        CKPT="checkpoints/${EXP_NAME}_fold${fold}/best.pth"
        if [ -f "$CKPT" ]; then
            echo ""
            echo "--- Fold $fold ---"
            python evaluate.py --config "$CONFIG" --fold "$fold" --checkpoint "$CKPT" --device "$DEVICE"
        else
            echo "--- Fold $fold: checkpoint not found ($CKPT), skipping ---"
        fi
    done
    echo ""
    echo "=== Evaluation complete ==="
fi
