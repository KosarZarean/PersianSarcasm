# PersianSarcasm
# PersianSarcasm

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Transformers-ee4c2c.svg)](https://pytorch.org/)
[![Leakage-Safe Split](https://img.shields.io/badge/Split-StratifiedGroupKFold-success.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A reproducible research repository for **Persian sarcasm detection** (`PersianSarcasm`), benchmarking classical TF-IDF models and Transformer architectures under both natural class imbalance and a leakage-free balanced ablation, paired with error and source-level diagnostics.

## Highlights & Key Contributions

- **Multi-source Persian dataset (`PersianSarcasm_V1_final`):** 2,693 instances across 15 heterogeneous sources with an approximate 81/19 class imbalance (2,176 class `0`, 517 class `1`), audited for exact duplicates and conflicting group labels.
- **Leakage-safe group splitting:** `StratifiedGroupKFold` (70/10/20) anchored on `group_id` so related posts do not leak across train, validation, and test splits.
- **Classical vs. Transformer benchmarking:** Word/character TF-IDF baselines (Logistic Regression, Linear SVM, Multinomial Naive Bayes) compared against `ParsBERT` (`HooshvareLab/bert-fa-base-uncased`) and `XLM-R` under baseline and class-weighted objectives.
- **Controlled balanced ablation (`N=1,034`):** A 517/517 subset split with the same group-aware 70/10/20 protocol (`train=722`, `val=104`, `test=208`: 115 class `0`, 93 class `1`) to separate class-imbalance effects from model capacity.
- **Diagnostic artifacts:** Source-wise and cross-source evaluations, confusion-matrix error analysis, full technical report (`reports/final_report.md`), and manuscript draft (`paper/draft.md`).

## Experimental Results

### 1. Primary Imbalanced Benchmark (`N=2,693`)

| Model | Scenario | Macro-F1 | Class 1 F1 | Notes |
| :--- | :--- | ---: | ---: | :--- |
| `parsbert` | `baseline` | 0.6491 | 0.4211 | Test confusion matrix: `TN=393, FN=80, TP=40, FP=30` |
| `parsbert` | `class_weight` | 0.6422 | 0.4531 | Modest Class 1 F1 gain over unweighted baseline |
| `char_lr` (best classical) | `class_weight` | 0.6048 | — | Fast TF-IDF reference baseline |

### 2. Balanced Subset Ablation (`N=1,034`, Test `n=208`)

| Family | Model | Scenario | Accuracy | Precision (C1) | Recall (C1) | Macro-F1 | F1 (C0) | F1 (C1) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Transformer | `parsbert` | `baseline` | 0.6827 | 0.6286 | 0.7097 | **0.6820** | 0.6972 | **0.6667** |
| Transformer | `parsbert` | `class_weight` | **0.6875** | **0.6667** | 0.6022 | 0.6804 | **0.7280** | 0.6328 |
| Classical | `word_char_svm` | `baseline` | 0.6346 | 0.5810 | 0.6559 | 0.6338 | 0.6514 | 0.6162 |
| Classical | `word_char_svm` | `class_weight` | 0.6346 | 0.5810 | 0.6559 | 0.6338 | 0.6514 | 0.6162 |
| Classical | `char_lr` | `baseline` | 0.6298 | 0.5727 | 0.6774 | 0.6296 | 0.6385 | 0.6207 |
| Classical | `char_lr` | `class_weight` | 0.6298 | 0.5851 | 0.5914 | 0.6260 | 0.6638 | 0.5882 |
| Classical | `word_lr` | `class_weight` | 0.6298 | 0.5889 | 0.5699 | 0.6244 | 0.6695 | 0.5792 |
| Classical | `word_lr` | `baseline` | 0.6010 | 0.5500 | 0.5914 | 0.5989 | 0.6278 | 0.5699 |
| Classical | `mnb` | `baseline` | 0.5913 | 0.5312 | **0.7312** | 0.5897 | 0.5641 | 0.6154 |

## Repository Structure

```text
PersianSarcasm/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── configs/
│   └── experiment_config.json
├── notebooks/
│   ├── 01_audit_and_cleaning.ipynb
│   ├── 02_classical_models.ipynb
│   ├── 03_transformers.ipynb
│   ├── 04_error_and_source_analysis.ipynb
│   └── 05_balanced_1034_ablation.ipynb
├── src/
│   ├── preprocess.py
│   ├── split_groups.py
│   └── evaluate.py
├── results/
│   ├── imbalance_results.csv
│   ├── transformer_results.csv
│   ├── source_wise_results.csv
│   ├── cross_source_results.csv
│   ├── error_analysis.csv
│   ├── balanced_classical_results.csv
│   └── balanced_transformer_results.csv
├── figures/
│   ├── balanced_1034_classical.png
│   └── balanced_1034_all_models.png
├── reports/
│   └── final_report.md
└── paper/
    └── draft.md
