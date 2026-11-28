# MusiChain

MusiChain is a chained memory model for closed-set music genre classification. This repository contains the PyTorch implementation and a GTZAN reference protocol for auditing dataset partitions, training, exporting predictions, and calculating metrics.

## Reproduction status

The manuscript reports a historical mean of 95.1% for checkpoint-selected development folds and 94.0% for five models on a fixed test set. The initial public code instead split the full corpus into ten folds. The historical manifest, experiment seeds, environment and checkpoint records were not included in that release. The defaults below define a new, repeatable reference protocol. They are not recovered historical settings or evidence for those scores. To confirm the historical numbers, recover the corresponding run records and artifacts. If these cannot be recovered, rerun the study under this protocol and report the measured replacement results throughout, including the ablations.

## Install and acquire data

Use Python 3.10. Install the matching PyTorch and torchaudio builds for your CPU or CUDA platform, then install the remaining pinned direct dependencies.

```bash
python -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

Download the raw audio from the [GTZAN Kaggle distribution](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification). See the [Marsyas GTZAN dataset card](https://huggingface.co/datasets/marsyas/gtzan) for corpus information. Set `data.root` in `configs/default.yaml` to the directory containing `genres_original/<genre>/<genre>.<id>.wav`. The original `genres` directory and AU files are also accepted. If using a different distribution, record its version and verify the clip IDs and decoded audio. The feature CSVs and precomputed images are unnecessary.

```bash
python prepare_gtzan.py --root data/gtzan --output data/gtzan_split.json
```

The script audits decoding and feature extraction before writing a manifest. If a recording cannot be read, the audit lists the failures. Use an intact audio distribution or explicitly document any exclusions before partitioning in a JSON object mapping clip IDs to reasons, passed with `--exclude-json`. An exclusion changes the protocol and development counts. Report it and retain the resulting manifest. The code never substitutes silence or changes genre labels for failed inputs.

## Reference partition and training

The unit of splitting and evaluation is the original audio excerpt. Within each genre, sort clip IDs, shuffle with Python `random.Random(3407 + genre_index)`, and reserve the first 20 as test data. For each development CV run, sort the remaining IDs within genre, shuffle with `random.Random(cv_seed + genre_index)`, and assign the shuffled item at index `j` to fold `(j + genre_index) % 10`, with the genre order in `datasets/gtzan_dataset.py`. The three CV seeds are 42, 2024, and 3407. The default batch runner uses those same integers as the corresponding training seeds for Python, NumPy and PyTorch. The test set stays fixed across runs. With no exclusions, each fold assigns 720 clips to training, 80 to validation, and 200 to the isolated test set. These clip-level partitions do not control for artist or duplicate recordings. See [Sturm's GTZAN audit](https://arxiv.org/abs/1306.1461) for documented corpus limitations.

Audio is mixed to mono and resampled to 22,050 Hz. The reference backend uses torchaudio with SoundFile decoding and a centered Hann window (2,048 samples, hop 512, reflect padding), with 128 HTK mel bands, no mel normalization, and a power spectrogram. The code applies `log1p`, standardizes each mel band across frames within the clip (sample SD, floor 1e-8), then forms consecutive nonoverlapping 64-frame segments and discards the incomplete tail. Batches use right zero padding when segment counts differ. No augmentations are applied. The alternative librosa frontend must be selected in both the audit and config, and uses different mel defaults.

Use the hyperparameters in `configs/default.yaml` (32 clips per batch, 200 epochs, cross-entropy, Adam with learning rate 0.0005 and weight decay 0.0001, cosine annealing to zero, gradient clipping at 1.0, and four loader workers). The training loader shuffles and drops the final incomplete batch. Validation runs every epoch. The first epoch that attains the highest validation accuracy determines the saved checkpoint. No warm-up or early stopping is used. Each checkpoint records the resolved configuration, partition hash, training environment and run ID. Preserve `python -m pip freeze` alongside each experimental run.

```bash
bash run_train.sh
bash run_eval.sh
python summarize_results.py --manifest data/gtzan_split.json --split val --input-dir results/val --output results/validation.json
```

For a single run use `python train.py --config configs/default.yaml --cv-seed 42 --seed 42 --fold 0`. Validation outputs report the accuracy of each fold and the mean and descriptive sample SD of the three run means. The folds overlap in training data.

## Final test and classwise analysis

Before looking at the test results, record five distinct checkpoint IDs and the selection rule. A prespecified reference rule is to use the validation-selected checkpoints from folds 0–4 of CV seed 3407 with training seed 3407. This rule fixes the model list without using test labels and describes the public reference run only. To recover the original result, use the original selection records. Export each checkpoint separately with a unique output filename.

```bash
python evaluate.py --checkpoint checkpoints/musichain_gtzan_cv3407_seed3407_fold0/best.pth --split test --output results/test/fold0.csv
# Repeat for the remaining four checkpoints.
python summarize_results.py --manifest data/gtzan_split.json --split test --input-dir results/test --output results/test_summary.json
```

Test results include the five individual accuracies and macro F1 scores, their means and sample SDs, classwise precision, recall, F1 and support, and the confusion matrix as mean counts per model and as row-normalized rates (true labels in rows). Class metrics are calculated separately per checkpoint and then averaged. Percentile 95% intervals use 10,000 clip bootstrap replicates, stratified by true genre with the same resampled clip IDs across all five checkpoints (seed 7319). The intervals condition on the trained checkpoints and assume exchangeability within each genre. They do not capture dataset shift, artist dependence, or retraining variation. Cross-paper scores without matched predictions do not support a significance test.

## Ablations and inference

```bash
bash run_ablation.sh
python evaluate.py --checkpoint path/to/ablation/best.pth --output results/ablation_variant/seed42_fold0.csv
python inference.py --audio path/to/song.wav --checkpoint path/to/best.pth
```

Run and aggregate each ablation on the same manifest as the full model, with a separate prediction directory for each variant. The ablation YAML files configure removal of TMF, one memory block, replacement of the whole MAE with a standard Transformer encoder, and uniform mean pooling in place of both learned token summarizers. The encoder replacement does not isolate the attention bias.

Archive the exact software release used for reporting in a DOI-assigning repository. The audio corpus is distributed by its dataset providers.

## Acknowledgements

The chained memory and token summarization mechanisms are inspired by the Token Turing Machine (TTM) and Linked Memory TTM (LMTTM) architectures. We thank the authors of those works for making their code available.

## License

This project is released for academic research purposes.
