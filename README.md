# CTD

Official implementation of **Explainable Unsupervised Drift Detection via Progressive Evidence Refinement**\
Accepted by the 41st Annual AAAI Conference on Artificial Intelligence (AAAI 2027).

## 📝 Abstract

Distribution drift poses a major threat to deployed AI systems, yet timely stream labels are rarely available, making unsupervised statistical drift detection essential for post-deployment monitoring. Current methods face two key limitations: reliance on a single discrepancy statistic that reduces robustness to heterogeneous drift mechanisms, and binary decisions that offer limited insight into drift causes. We propose CTD (Check-Twice Detector), a progressive evidence refinement framework for efficient and explainable unsupervised drift detection. CTD introduces Mahalanobis–Fréchet Fusion (MF²), which integrates global Wasserstein geometry with directional Mahalanobis evidence to improve sensitivity across diverse drift mechanisms. CTD adopts a Check-Twice strategy: efficient global screening followed by selective fine-grained evidence construction only after an alarm, generating natural-language descriptions that attribute detected drift to specific distributional changes. Experiments on ten scenarios across text, image, and audio demonstrate state-of-the-art detection accuracy and efficiency, with interpretable drift explanations and robust sequential-stream monitoring.

## 📦 Environment Setup

```bash
python -m pip install -r requirements.txt
```

## 📂 Data

Refer to [DriftLens](https://github.com/grecosalvatore/drift-lens) for drift construction and organize your processed data as shown below.

```text
datasets/
└── example/
    ├── train.hdf5        # reference
    ├── test.hdf5         # calibration
    ├── new_unseen.hdf5   # drift-free stream
    ├── drift.hdf5        # shifted stream
    └── raw/              # original samples for this dataset
```

## ⚡ Quick Start

### 1. Detection

```bash
DATA=datasets/example
python detection/run_ctd_detection.py \
  --training_labels 0 1 2 --drift_labels 3 \
  --train_embedding_filepath "$DATA/train.hdf5" \
  --test_embedding_filepath "$DATA/test.hdf5" \
  --new_unseen_embedding_filepath "$DATA/new_unseen.hdf5" \
  --drift_embedding_filepath "$DATA/drift.hdf5" \
  --output_dir outputs
```

### 2. Explanation

Export `OPENAI_API_KEY` and set [`proposer.class_names`](explanation/configs/base.yaml).
Start the verifier and add its option to the detection command above.

| Input | Start verifier | Detector option |
| --- | --- | --- |
| Text | `python explanation/serve/st_server.py` | `--explain text` |
| Image | `python explanation/serve/clip_server.py` | `--explain image` |
| Audio | `python explanation/serve/clap_server.py` | `--explain audio` |
