# MusiChain: A Chained Memory Network for Music Genre Classification

Official implementation of **MusiChain**, a memory-augmented architecture for structure-aware music genre classification. MusiChain organizes audio context into chained memory blocks and models cross-segment interactions through Temporal Memory Fusion, achieving **95.1% accuracy** on the GTZAN benchmark.

## Overview

Existing CNN-, CRNN-, and Transformer-based music classifiers compress entire audio excerpts into pooled global representations, creating a capacity bottleneck when discriminative evidence is distributed across distant temporal segments. MusiChain addresses this by:

- Partitioning memory into **chained sequential blocks** linked in a cyclic chain
- Fusing adjacent blocks via **Temporal Memory Fusion (TMF)** with multi-head cross-attention
- Encoding fused representations with a **Music-Aware Encoder (MAE)** featuring frequency-aware attention bias
- Compressing tokens with **Adaptive Token Summarization** that preserves salient musical events

The pipeline achieves linear complexity in sequence length while maintaining structured cross-segment reasoning.

## Repository Structure

```
music_code/
├── musichain/                    # Core model package
│   ├── __init__.py
│   ├── musichain_model.py        # MusiChain full model (Algorithm 1)
│   ├── chained_memory.py         # Cyclic chained memory structure
│   ├── temporal_memory_fusion.py # TMF: cross-attention over adjacent blocks
│   ├── music_aware_encoder.py    # MAE: Transformer with frequency bias
│   ├── token_summarizer.py       # Adaptive token summarization
│   └── audio_preprocessing.py    # Mel-spectrogram extraction & segmentation
├── datasets/
│   └── gtzan_dataset.py          # GTZAN dataset loader with k-fold splits
├── configs/
│   ├── default.yaml              # Default config (matches paper Section 4.1)
│   ├── ablation_no_tmf.yaml      # Ablation: without TMF
│   ├── ablation_single_block.yaml# Ablation: single memory block
│   ├── ablation_no_mae.yaml      # Ablation: without frequency bias
│   └── ablation_no_summarization.yaml
├── utils/
│   ├── config_loader.py          # YAML config with inheritance
│   ├── logger.py                 # Logging utilities
│   ├── metrics.py                # Accuracy, per-class P/R/F1
│   └── seed.py                   # Reproducibility
├── train.py                      # Training script
├── evaluate.py                   # Evaluation script
├── inference.py                  # Single-file genre prediction
├── run_train.sh                  # 10-fold CV training runner
├── run_eval.sh                   # 10-fold evaluation runner
├── run_ablation.sh               # Ablation study runner
├── requirements.txt
├── PROJECT_NOTES.md              # Implementation notes and provenance
└── .gitignore
```

## Environment Setup

```bash
# Create environment
conda create -n musichain python=3.10 -y
conda activate musichain

# Install dependencies
pip install -r requirements.txt
```

Requires Python 3.9+ and PyTorch 2.0+. GPU recommended but not required.

## Dataset Preparation

Download the [GTZAN dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification) and organize it as:

```
data/gtzan/
└── genres_original/
    ├── blues/
    │   ├── blues.00000.wav
    │   └── ...
    ├── classical/
    ├── country/
    ├── disco/
    ├── hiphop/
    ├── jazz/
    ├── metal/
    ├── pop/
    ├── reggae/
    └── rock/
```

Update `data.root` in `configs/default.yaml` if using a different path.

## Training

Train with 10-fold cross-validation (standard GTZAN protocol):

```bash
# Full 10-fold CV
bash run_train.sh

# Single fold
python train.py --config configs/default.yaml --fold 0

# With specific device
DEVICE=cuda python train.py --config configs/default.yaml --fold 0
```

Default hyperparameters match Section 4.1 of the paper:
- Learning rate: 5×10⁻⁴ with cosine annealing
- Batch size: 32
- 200 epochs per fold
- Adam optimizer

## Evaluation

```bash
# Evaluate all folds
bash run_eval.sh

# Single fold
python evaluate.py --config configs/default.yaml --fold 0 \
    --checkpoint checkpoints/musichain_gtzan_fold0/best.pth
```

Reports overall accuracy and per-genre precision/recall/F1.

## Inference

Classify a single audio file:

```bash
python inference.py --audio path/to/song.wav \
    --checkpoint checkpoints/musichain_gtzan_fold0/best.pth
```

## Ablation Studies

Reproduce the ablation experiments from Table 3:

```bash
bash run_ablation.sh
```

| Configuration | Expected Accuracy | ΔAcc |
|---|---|---|
| MusiChain (Full) | 95.1% | — |
| w/o TMF | 82.9% | −12.2 |
| w/o Chained Memory | 89.2% | −5.9 |
| w/o MAE | 84.2% | −10.9 |
| w/o Token Summarization | 86.3% | −8.8 |



## Acknowledgements

The chained memory and token summarization mechanisms are inspired by the Token Turing Machine (TTM) and Linked Memory TTM (LMTTM) architectures. We thank the authors of those works for making their code available.

## License

This project is released for academic research purposes.
