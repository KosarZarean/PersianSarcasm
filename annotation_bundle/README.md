# PersianSarcasm — Annotation & Data Bundle

A hand-audited, multi-source Persian dataset for binary sarcasm detection (`1` = sarcastic, `0` = non-sarcastic/literal), paired with written annotation guidelines, inter-annotator agreement checks, and leakage-safe group metadata.

> **Scope Note:** Only the v1 annotation protocol and completed audit/benchmark artifacts are claimed in this release. Planned v2 guideline revisions are kept for reference only until newly annotated data is released.

## Overview

| Property | Details |
| :--- | :--- |
| **Language** | Persian (Farsi) |
| **Sources** | 15 social/web sources (primarily Twitter, Instagram_EAS, and Eitaa) |
| **Labels** | `1` (sarcastic), `0` (non-sarcastic / literal) |
| **Full Audited Corpus** | 2,693 records (2,176 class `0`, 517 class `1`; ~81/19 imbalance) |
| **Balanced Ablation Subset** | 1,034 records (517 class `0`, 517 class `1`; grouped 70/10/20 split: 722 / 104 / 208) |
| **Agreement (Twitter + Instagram)** | Cohen's $\kappa = 0.876$ (95% CI: 0.84–0.91); raw agreement 97.0% on 1,806 items (Twitter $\kappa = 0.826$, Instagram $\kappa = 0.973$) |
| **License** | CC BY-SA 4.0 (labels and documentation) |

## Repository Contents (Bundle)

| File | Description |
| :--- | :--- |
| `data/labeled_dataset.csv` | Spreadsheet-friendly export of labeled records (`id`, `text`, `text_original`, `source`, `label`, `group_id`, `needs_human_review`) |
| `data/labeled_dataset.jsonl` | Main line-delimited JSON export (one record per line) |
| `data/labeled_dataset.conll` | Token-level export (tab-separated, blank line between records; confirm schema before sequence tasks) |
| `docs/guideline_v1.pdf` | Labeling guideline v1 used for the v1 audit and benchmark release |
| `docs/guideline_v2.pdf` | Revised guideline draft (excluded from current benchmark claims) |
| `README.md` | Bundle-level documentation (this file) |
| `LICENSE` | License notice (CC BY-SA 4.0) |

## Data Format

### JSONL (`data/labeled_dataset.jsonl`)

```json
{
  "id": 61,
  "source": "Twitter",
  "text": "headline or post text",
  "text_original": "raw text before normalization",
  "label": 0,
  "group_id": "grp_0061",
  "needs_human_review": false
}
```

- `id`: Unique record identifier.
- `source`: Origin platform/source identifier.
- `text` / `text_original`: Normalized audit text and pre-normalization source text.
- `label`: Binary ground-truth label (`1` or `0`).
- `group_id`: Group key used to prevent thread/repost leakage across splits (3 conflicting clusters flagged in audit).
- `needs_human_review`: Ambiguity flag where applicable.

### CoNLL (`data/labeled_dataset.conll`)

Tab-separated `token<TAB>label` lines with a blank line separating records. Because the task is record-level classification rather than sequence tagging, record metadata is noted in comments and `group_id` must still be respected during splitting.

### CSV (`data/labeled_dataset.csv`)

Columns: `id`, `text`, `text_original`, `source`, `label`, `group_id`, `needs_human_review`.

## Quick Start

```python
import pandas as pd

df = pd.read_json("data/labeled_dataset.jsonl", lines=True)
print(len(df))                  # 2693 (full audited corpus)
print(df["label"].value_counts()) # 0: 2176, 1: 517
print(df["group_id"].nunique()) # 2664
```

## Statistics & Agreement Summary

| Split / Metric | Total | Class `0` | Class `1` | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Full Audited Set** | 2,693 | 2,176 | 517 | 70/10/20 grouped split: 1,883 / 267 / 543 |
| **Balanced Ablation** | 1,034 | 517 | 517 | 70/10/20 grouped split: 722 / 104 / 208 |
| **Words per Record (N=2,693)** | — | mean 12.31 (med 10.0) | mean 14.31 (med 13.0) | Source-level lengths vary across 15 sources |

| Agreement Scope | Items | Cohen's $\kappa$ | Raw Agreement |
| :--- | :---: | :---: | :---: |
| **Twitter** | 1,200 | 0.826 | — |
| **Instagram** | 606 | 0.973 | — |
| **Combined Dual-Labeled** | 1,806 | 0.876 | 97.0% |

## Labels

| Label | Meaning |
| :---: | :--- |
| `1` | Sarcastic / ironic intent relative to literal wording |
| `0` | Non-sarcastic / literal statement |

See `docs/guideline_v1.pdf` for the active rules and `docs/guideline_v2.pdf` for planned revisions.

## Limitations

- Natural class imbalance (~81/19) and uneven record counts across the 15 sources.
- Dual-annotator agreement is reported on the 1,806 Twitter/Instagram subset rather than all 15 sources.
- Core modeling results, error analysis, and `StratifiedGroupKFold` scripts live in the parent `PersianSarcasm` repository (`results/`, `reports/final_report.md`, `paper/draft.md`).
- Not suited for estimating real-world prevalence from the balanced $N=1,034$ subset alone.

## License & Attribution

The labels and documentation are released under **CC BY-SA 4.0**. Original social/web texts belong to their respective platforms and publishers; mask handles, URLs, and personal identifiers before redistribution.

## Citation

```bibtex
@misc{zareian_2026_persiansarcasm,
  title        = {PersianSarcasm: A Leakage-Safe Multi-Source Benchmark for Persian Sarcasm Detection},
  author       = {Zareian, Kosar},
  year         = {2026},
  howpublished = {GitHub repository, course project},
  note         = {Annotations and documentation licensed under CC BY-SA 4.0}
}
```

## Contributors

- **Kosar Zareian:** Dataset audit, split protocol, modeling, error analysis, reporting.
- **Amirmohammad Zareian:** Inter-annotator agreement and audit support.

## Contact

For questions or feedback, please open an issue in the main repository.
