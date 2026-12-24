# Detecting Sarcasm in Persian Social Texts: A Leakage-Safe Benchmark and Balanced Ablation

## Abstract
We present **PersianSarcasm**, a multi-source benchmark for Persian sarcasm detection comprising 2,693 instances across 15 sources (~81/19 class imbalance). Using group-aware splitting (`StratifiedGroupKFold`) to prevent leakage, we compare TF-IDF classical baselines against `ParsBERT` and `XLM-R`, and report a controlled balanced ablation (`N=1,034`; 517/517). On the imbalanced test set, `ParsBERT` reaches `0.6491` Macro-F1 (`0.4211` Class 1 F1); on the balanced test set (`n=208`), it reaches `0.6820` Macro-F1 (`0.6667` Class 1 F1), outperforming the strongest classical baseline (`word_char_svm`, `0.6338` Macro-F1).

## 1. Introduction
[Draft placeholder: motivation, Persian sarcasm nuances, limitations of random splits.]

## 2. Dataset & Group-Aware Protocol
[Draft placeholder: 15 sources, audit findings, Cohen's kappa, `group_id` splitting.]

## 3. Models & Experimental Setup
[Draft placeholder: word/char TF-IDF LR/SVM/MNB, ParsBERT, XLM-R, baseline vs. class_weight.]

## 4. Results & Balanced Ablation
[Draft placeholder: insert main N=2,693 table, N=1,034 ablation table, source-wise and error analysis.]

## 5. Limitations & Ethical Considerations
[Draft placeholder: imbalance, source licensing, privacy, Colab runtime constraints.]
