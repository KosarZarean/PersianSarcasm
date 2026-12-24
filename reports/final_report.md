# Final Technical Report: PersianSarcasm

## 1. Dataset & Audit Summary
- **Dataset:** `PersianSarcasm_V1_final` (2,693 instances across 15 sources; ~81% class `0`, ~19% class `1`).
- **Leakage Control:** `StratifiedGroupKFold` (70/10/20) keyed by `group_id`.
- **Audit Notes:** 3 conflicting `group_id` clusters flagged; inter-annotator agreement (Cohen's $\kappa$) measured on Twitter (`0.826`), Instagram (`0.973`), and combined (`0.876`).

## 2. Primary Imbalanced Benchmark (N=2,693)
- `parsbert (baseline)`: Macro-F1 `0.6491`, Class 1 F1 `0.4211` (`TN=393, FN=80, TP=40, FP=30`).
- `parsbert (class_weight)`: Macro-F1 `0.6422`, Class 1 F1 `0.4531`.
- Best classical (`char_lr`, `class_weight`): Macro-F1 `0.6048`.

## 3. Balanced Subset Ablation (N=1,034: 517/517)
- Group-aware 70/10/20 split: `train=722`, `validation=104`, `test=208` (`115` class `0`, `93` class `1`).
- Best Transformer: `parsbert (baseline)` — Accuracy `0.6827`, Macro-F1 `0.6820`, Class 1 F1 `0.6667`.
- `parsbert (class_weight)` — Accuracy `0.6875`, Macro-F1 `0.6804`, Class 1 F1 `0.6328`.
- Best Classical: `word_char_svm (baseline)` — Accuracy `0.6346`, Macro-F1 `0.6338`, Class 1 F1 `0.6162`.
- Validation loss increased after epoch 2 in both balanced `parsbert` runs, indicating early convergence on 722 training samples.

## 4. Limitations & Threats to Validity
- Severe imbalance and cross-source heterogeneity across 15 sources.
- Partial dual-annotation coverage.
- Oversampling and undersampling were not run on Transformers; early stopping was inactive in the initial run; Colab runtime interruptions occurred.
