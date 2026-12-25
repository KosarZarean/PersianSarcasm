# PersianSarcasm

A reproducible research repository for **Persian sarcasm detection** (`1` = sarcastic, `0` = non-sarcastic/literal), benchmarking classical TF-IDF baselines, class-imbalance strategies, and pretrained Transformer architectures across both the natural imbalanced corpus (`N=2,693`) and a leakage-free balanced ablation (`N=1,034`), paired with source-level diagnostics, error analysis, and manuscript/advisor deliverables.

> **Scope & Versioning Note:** Only the `v1` annotation protocol and completed audit/benchmark artifacts are claimed in this release. Planned `v2` guideline revisions (e.g., rules for generic quotes, metaphorical ambiguity, topic-specific lists, product introductions, or closed-question updates) are intentionally excluded until new data is annotated. Standalone dataset exports and supplementary documentation are isolated in [`annotation_bundle/`](https://www.google.com/search?q=./annotation_bundle/README.md) so they remain decoupled from core modeling scripts and experiment summaries.

---

## Table of Contents

* [Highlights & Key Contributions](https://www.google.com/search?q=%23highlights--key-contributions)
* [Dataset Overview](https://www.google.com/search?q=%23dataset-overview)
* [Repository Structure](https://www.google.com/search?q=%23repository-structure)
* [Methodology & Leakage Prevention](https://www.google.com/search?q=%23methodology--leakage-prevention)
* [Experimental Results](https://www.google.com/search?q=%23experimental-results)
* [Reproducibility & Quick Start](https://www.google.com/search?q=%23reproducibility--quick-start)
* [Limitations, Ethics & Consistency Notes](https://www.google.com/search?q=%23limitations-ethics--consistency-notes)
* [Citation & Contributors](https://www.google.com/search?q=%23citation--contributors)
* [Course Project](https://www.google.com/search?q=%23course-project)
* [Contact](https://www.google.com/search?q=%23contact)
* [Annotation & Documentation Bundle](https://www.google.com/search?q=%23annotation--documentation-bundle)
* [File Hygiene & Pre-Submission Notes](https://www.google.com/search?q=%23file-hygiene--pre-submission-notes)

---

## Highlights & Key Contributions

* **Audited multi-source Persian corpus (`PersianSarcasm_V1_final`):** `2,693` instances spanning `15` heterogeneous Persian social/web sources with an approximate `81/19` imbalance (`2,176` class `0`, `517` class `1`), checked for null values, duplicate IDs, exact text duplicates, synthetic rows (`Synthetic_Persian_Sarcasm_1_500` excluded), and conflicting `group_id` labels (`3` groups flagged in audit).
* **Leakage-safe group splitting:** `StratifiedGroupKFold` (`70/10/20`, `seed=42`) anchored on `group_id` (`2,664` unique groups) so reposts, threads, and near-duplicates do not leak across train, validation, and test splits.
* **Classical vs. Transformer benchmarking:** Word/character TF-IDF baselines (`Logistic Regression`, `Linear SVM`, `Multinomial Naive Bayes`) and imbalance strategies (`baseline`, `class_weight`, `oversampling`, `undersampling`) compared against **ParsBERT** (`HooshvareLab/bert-fa-base-uncased`), **XLM-R**, and **RoBERTa-fa**.
* **Controlled balanced ablation (`N=1,034`):** A `517/517` subset (`train=722`, `val=104`, `test=208`: `115` class `0`, `93` class `1` in the reference split) plus a `N=500` sensitivity check (`250/250`, test `n=100`) to separate class-imbalance effects from representation capacity.
* **Diagnostic & submission artifacts:** Source-wise evaluations, cross-source transfer (`Twitter -> Instagram_EAS`), confusion-matrix error breakdowns, advisor report (`reports/final_report.md`), and manuscript draft (`paper/draft.md`).
* **Isolated annotation bundle:** Standalone CSV exports (`PersianSarcasm_V1_final.csv` as reference; `JSONL`/`CoNLL` optional or script-generated) and annotation guidelines live in [`annotation_bundle/`](https://www.google.com/search?q=./annotation_bundle/README.md).

---

## Dataset Overview

| Property | Details |
| --- | --- |
| **Language** | Persian (`fa`) |
| **Sources** | `15` social/web sources (primarily `Twitter`, `Instagram_EAS`, and `Eitaa`) |
| **Labels** | `1` (Sarcastic), `0` (Non-sarcastic / literal) |
| **Full Audited Set** | `2,693` records (`2,176` class `0`, `517` class `1`; split `1,883 / 267 / 543`) |
| **Balanced Benchmark** | `1,034` records (`517` class `0`, `517` class `1`; split `722 / 104 / 208`) |
| **Sensitivity Subset** | `500` records (`250` class `0`, `250` class `1`; split `349 / 51 / 100`) |
| **Text Length (`N=2,693`)** | Class `1`: mean `14.31` words (median `13.0`) · Class `0`: mean `12.31` words (median `10.0`) |
| **Inter-Annotator Agreement** | Cohen's $\kappa = 0.876$ (95% CI: `0.84–0.91`, raw `97.0%` on `1,806` items: `1,200` Twitter $\kappa=0.826$, `606` Instagram $\kappa=0.973$) |

### Expected Columns (`PersianSarcasm_V1_final.csv` / `PersianSarcasm_V1_clean.csv`)

* `id`: Unique record identifier.
* `text` / `text_original`: Audited text and pre-normalization source text.
* `source`: Origin platform/source identifier.
* `label`: Binary ground-truth label (`0` or `1`).
* `group_id`: Group identifier used to enforce leakage-safe splits.
* `needs_human_review`: Ambiguity flag present in the cleaned variant.

---

## Repository Structure

```text
PersianSarcasm/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── configs/            # Shared seed, sequence-length, and relative-path configs
├── src/                # Preprocessing, group-aware splitting, and evaluation helpers
├── notebooks/          # Cleaning, classical, Transformer, error analysis, and ablation notebooks
├── results/            # Summary CSVs (imbalance, transformers, source-wise, errors, ablation)
├── figures/            # Comparison plots (e.g., balanced_1034_classical.png, balanced_1034_all_models.png)
├── reports/            # final_report.md
├── paper/              # draft.md
└── annotation_bundle/  # Isolated exports, annotation guidelines (v1), and supplementary docs
    ├── README.md
    ├── data/
    │   └── PersianSarcasm_V1_final.csv
    └── docs/
        ├── guideline_v1.pdf
        └── Report_Clickbait.pdf   # Remove if outside this project's scope

```

---

## Methodology & Leakage Prevention

1. **Audit & Deduplication:** Enforce `0` nulls, `0` duplicate IDs, `0` exact duplicate texts, exclusion of synthetic rows, and logging of conflicting `group_id` clusters before splitting.
2. **Group-Aware Partitioning:** Partition strictly by `group_id` using `StratifiedGroupKFold` (`70/10/20`, `seed=42`) so overlapping threads never appear in both training and evaluation sets.
3. **Evaluation Discipline:** Report `Accuracy`, `Macro-F1`, and per-class `F1` (`C0` / `C1`), keeping threshold-tuned runs (`tuned_val`) clearly separated from default `0.50` evaluations.

---

## Experimental Results

### 1. Primary Imbalanced Benchmark (`N=2,693`)

| Model | Scenario | Macro-F1 | Class 1 F1 | Notes |
| --- | --- | --- | --- | --- |
| `parsbert` | `baseline` | `0.6491` | `0.4211` | Test confusion matrix: `TN=393`, `FN=80`, `TP=40`, `FP=30` |
| `parsbert` | `class_weight` | `0.6422` | `0.4531` | Modest Class 1 F1 gain over unweighted baseline |
| `char_lr` (best classical) | `class_weight` | `0.6048` | — | Fast TF-IDF reference baseline |

### 2. Balanced Subset Ablation (`N=1,034`, Test `n=208`)

| Family | Model | Scenario | Accuracy | Precision (C1) | Recall (C1) | Macro-F1 | F1 (C0) | F1 (C1) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Transformer | `parsbert` | `baseline` | `0.6827` | `0.6286` | `0.7097` | `0.6820` | `0.6972` | `0.6667` |
| Transformer | `parsbert` | `class_weight` | `0.6875` | `0.6667` | `0.6022` | `0.6804` | `0.7280` | `0.6328` |
| Classical | `word_char_svm` | `baseline` | `0.6346` | `0.5810` | `0.6559` | `0.6338` | `0.6514` | `0.6162` |
| Classical | `word_char_svm` | `class_weight` | `0.6346` | `0.5810` | `0.6559` | `0.6338` | `0.6514` | `0.6162` |
| Classical | `char_lr` | `baseline` | `0.6298` | `0.5727` | `0.6774` | `0.6296` | `0.6385` | `0.6207` |
| Classical | `char_lr` | `class_weight` | `0.6298` | `0.5851` | `0.5914` | `0.6260` | `0.6638` | `0.5882` |
| Classical | `word_lr` | `class_weight` | `0.6298` | `0.5889` | `0.5699` | `0.6244` | `0.6695` | `0.5792` |
| Classical | `word_lr` | `baseline` | `0.6010` | `0.5500` | `0.5914` | `0.5989` | `0.6278` | `0.5699` |
| Classical | `mnb` | `baseline` | `0.5913` | `0.5312` | `0.7312` | `0.5897` | `0.5641` | `0.6154` |

### 3. Diagnostics & Auxiliary Ablation Context

* **Cross-source transfer (`Twitter -> Instagram_EAS`):** Reflects domain shift between short-form threads and visual/caption posts; verify exact split counts against `results/`.
* **Auxiliary ablation notes:** Earlier runs in this workspace also explored loss/threshold ablations (such as `Focal Loss` and `Label Smoothing` on `roberta_fa` and `parsbert`) and `N=500` sensitivity checks; archive or reconcile `.bak` files before final submission.

---

## Reproducibility & Quick Start

```bash
git clone <YOUR_REPO_URL>
cd PersianSarcasm
pip install -r requirements.txt

```

1. Review shared seeds, sequence lengths, and relative paths in `configs/`.
2. Run preprocessing, `StratifiedGroupKFold` validation, and model scripts/notebooks in `src/` and `notebooks/`.
3. Cross-check all tables in `reports/final_report.md` and `paper/draft.md` against the CSV files in `results/`.

---

## Limitations, Ethics & Consistency Notes

* **Class imbalance & prevalence:** The `N=1,034` split is ideal for controlled model comparison, not for estimating natural sarcasm prevalence in the wild.
* **Agreement coverage:** $\kappa = 0.876$ covers `1,806` Twitter/Instagram records rather than all `15` sources.
* **Privacy & redistribution:** Mask handles, URLs, and personal identifiers before public release; raw social posts remain subject to their respective platforms and research-use ethics.
* **Single-seed & file hygiene:** Confirm that `results/` contains only canonical summary CSVs and no stale `.bak` backups prior to advisor submission.

---

## Citation & Contributors

```bibtex
@misc{zareian_2026_persiansarcasm,
  title        = {PersianSarcasm: A Leakage-Safe Multi-Source Benchmark for Persian Sarcasm Detection},
  author       = {Zareian, Kosar},
  year         = {2026},
  howpublished = {GitHub repository},
  note         = {Annotations and documentation licensed under CC BY-SA 4.0}
}

```

* **Lead Author:** Kosar Zareian (dataset audit, split protocol, modeling, error analysis, reporting)
* **Annotation Support:** Amirmohammad Zareian (agreement and audit support)

---

## Course Project

This repository was developed as a course project on Persian sarcasm detection. It includes the audited dataset protocol, leakage-safe splitting, classical and Transformer benchmarks, and the accompanying report and manuscript artifacts.

---

## Contact

For questions or feedback, please open an issue in this repository.



## File Hygiene & Pre-Submission Notes

* **Clean `results/`:** Retain only canonical summary CSVs; archive or remove stale `.bak` backups before committing.
* **On-demand exports:** Generate `JSONL` or `CoNLL` derivatives locally from `PersianSarcasm_V1_final.csv` only when needed, avoiding unverified or duplicate copies in Git.
