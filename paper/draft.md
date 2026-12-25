# PersianSarcasm: A Leakage-Safe Benchmark and Empirical Study of Class Imbalance for Persian Sarcasm Detection

**Authors:** PersianSarcasm Project Team  
**Affiliation:** Department of Artificial Intelligence, Shahrekord University  
**Code & Data:** https://github.com/persiansarcasm/PersianSarcasm

---

## Abstract

Sarcasm detection in Persian remains a particularly challenging problem in natural language processing (NLP) due to informal social media orthography, subtle pragmatic and cultural cues, scarce high-quality annotated corpora, and substantial class imbalance in naturally occurring data. Equally critical—yet frequently overlooked in prior benchmarks—is the risk of evaluation leakage caused by near-duplicate posts, reposts, or multi-sentence entries originating from the same conversational group crossing train, validation, and test partitions under naive random splitting. In this paper, we introduce **PersianSarcasm** (`N = 2,693`), an audited multi-source Persian sarcasm corpus evaluated under a strict **group-aware protocol** using 10-fold `StratifiedGroupKFold` (70/10/20 split by `group_id`). We systematically benchmark four classical TF-IDF baselines (`LogisticRegression`, `LinearSVC`, and `MultinomialNB` over word and character n-grams) across four imbalance-handling strategies (`baseline`, `class_weight`, `RandomOverSampler`, and `RandomUnderSampler`) against fine-tuned Transformer encoders—monolingual **ParsBERT** (`HooshvareLab/bert-fa-base-uncased`) and multilingual **XLM-RoBERTa** (`FacebookAI/xlm-roberta-base`)—under both standard and class-weighted cross-entropy objectives. To disentangle the effect of class imbalance from intrinsic model capacity, we additionally conduct a controlled **balanced subset ablation** (`N = 1,034`; `517` sarcastic and `517` non-sarcastic instances). On the full imbalanced benchmark (`n_test = 543`), class-weighted `ParsBERT` achieves the highest **Macro-F1** (`0.6496`, `F1_1 = 0.4444`), outperforming the strongest classical baseline (`char_lr + class_weight` at `0.6048`) by **+0.0448 Macro-F1**. On the balanced ablation (`n_test = 208`), baseline `ParsBERT` reaches **`0.6820` Macro-F1** (`F1_1 = 0.6667`), surpassing the top classical model (`word_char_svm` at `0.6338`) by **+0.0482 Macro-F1**. Finally, source-wise evaluation reveals severe domain shift across heterogeneous platforms, with Macro-F1 dropping from `0.7557` on `Eitaa` and `0.6296` on `Twitter` to `0.4955` (`F1_1 = 0.1395`) on `Instagram_EAS`. We release our audited pipeline, configuration files, and reproducible evaluation scripts to foster rigorous future research in Persian figurative language understanding.

**Keywords:** Persian NLP, Sarcasm Detection, Class Imbalance, StratifiedGroupKFold, Data Leakage, ParsBERT, XLM-RoBERTa, Error Analysis, Domain Shift

---

## 1. Introduction

Sarcasm is a pervasive form of figurative language in which the speaker's intended meaning diverges from—and frequently reverses—the literal meaning of the utterance. In everyday digital communication on social media, users deploy sarcasm to express criticism, frustration, irony, or humor without explicitly stating negative sentiment. Consequently, reliable sarcasm detection is indispensable for downstream NLP applications, including sentiment analysis, stance detection, opinion mining, and automated content moderation. A system that fails to recognize sarcasm will systematically misclassify sharply critical remarks (such as overly enthusiastic praise of poor public services) as positive sentiment.

While substantial progress has been made for English sarcasm detection—driven by large benchmarks derived from Twitter, Reddit, and news headlines—Persian sarcasm detection continues to lag behind. This gap stems from three intertwined challenges:

1. **Morphological, orthographic, and pragmatic complexity in informal Persian:** Social media Persian is characterized by inconsistent usage of the zero-width non-joiner (ZWNJ / half-space), frequent Arabic/Persian character substitution (`ي/ی`, `ك/ک`), colloquial contractions, character elongation (e.g., repeated vowels or laughter tokens), mixed-script text, and heavy reliance on emojis and punctuation as pragmatic markers. Standard tokenization and aggressive cleaning pipelines risk stripping away the very cues that signal sarcastic intent.
2. **Severe class imbalance in natural distributions:** In real-world corpora, sarcastic utterances constitute a clear minority of user-generated text. In our audited corpus (`N = 2,693`), sarcastic instances (`label = 1`) account for only **19.20%** (`517` rows), while non-sarcastic instances (`label = 0`) comprise **80.80%** (`2,176` rows). Under this skew, models trained with standard cross-entropy easily achieve deceptively high accuracy (~`0.78–0.80`) simply by favoring the majority class, while severely under-detecting sarcasm (low minority recall and `F1_1`).
3. **Evaluation leakage and unstandardized protocols:** When multi-source datasets are compiled from overlapping social media streams, reposts, jokes, and threaded replies, naive random or stratified splits allow near-duplicate texts or entries from the same `group_id` to appear simultaneously in both training and test splits. This inflates reported metrics and obscures true generalization to unseen content.

To address these methodological and empirical gaps, this paper makes the following contributions:

* **Audited Multi-Source Corpus and Leakage-Safe Protocol:** We present a rigorous audit of `PersianSarcasm_V1_final` (`N = 2,693`, 15 sources, `2,664` unique groups), verify zero duplicate IDs, zero duplicate texts, and zero null/invalid labels, and enforce disjoint `group_id` splits via 10-fold `StratifiedGroupKFold` (`7/1/2` folds for train/validation/test).
* **Comprehensive Classical and Neural Benchmarking:** We evaluate four classical TF-IDF baselines (`word_lr`, `char_lr`, `word_char_svm`, `mnb`) across four imbalance-handling strategies alongside two pre-trained Transformer backbones (`ParsBERT` and `XLM-RoBERTa`) under both unweighted and inverse-frequency class-weighted objectives.
* **Controlled Balanced Subset Ablation (`N = 1,034`):** To separate the impact of class imbalance from model representational capacity, we construct a balanced subset (`517` Class 0 / `517` Class 1) under the same group-aware protocol and benchmark both classical and Transformer models on it.
* **Diagnostic Error and Source-Wise Generalization Analysis:** We examine `TP/TN/FP/FN` distributions and compute per-source metrics across all 12 test-set sources to quantify domain shift and expose concrete failure modes.

The remainder of this paper is organized as follows. Section 2 reviews related work in sarcasm detection and Persian NLP. Section 3 details the dataset, auditing pipeline, dual preprocessing strategy, and group-aware splitting protocol. Section 4 outlines the experimental setup, model architectures, and evaluation metrics. Section 5 presents quantitative results for both the full imbalanced benchmark and the balanced ablation. Section 6 provides an in-depth error analysis and source-wise evaluation. Section 7 discusses key findings and limitations, and Section 8 concludes with directions for future research.

---

## 2. Related Work

### 2.1 Automatic Sarcasm Detection
Early approaches to automatic sarcasm detection framed the problem as supervised binary text classification using handcrafted lexical, syntactic, and pragmatic features—such as sentiment incongruity between positive words and negative context, excessive punctuation, interjections, emoticons, and character n-grams—paired with linear classifiers such as Support Vector Machines (SVM), Logistic Regression, and Naive Bayes (Joshi et al., 2017). Although computationally efficient and interpretable, bag-of-n-grams representations struggle to capture subtle contextual inversion and implicit irony when overt lexical cues are absent.

The advent of pre-trained Transformer architectures (Devlin et al., 2019) substantially improved sarcasm detection by producing contextualized token representations capable of modeling long-range semantic contrast within an utterance. Both monolingual encoders tailored to a target language and large-scale multilingual encoders such as **XLM-RoBERTa** (Conneau et al., 2020) have become standard baselines across languages.

### 2.2 Persian NLP and Pre-Trained Encoders
In Persian NLP, **ParsBERT** (Farahani et al., 2021)—a monolingual BERT-base model pre-trained on a large-scale Persian corpus spanning news, encyclopedic text, and informal web content—has consistently demonstrated strong performance on sentiment analysis, named entity recognition, and text classification relative to multilingual alternatives. Nevertheless, cross-study comparability in Persian sarcasm detection remains limited by three recurring issues:
1. Heterogeneous preprocessing choices (especially regarding emojis, punctuation, and ZWNJ normalization).
2. Lack of transparent duplicate auditing and group-level split isolation.
3. Over-reliance on overall **Accuracy** rather than **Macro-F1** and minority-class **F1 (`F1_1`)** on imbalanced benchmarks.

Our work directly addresses these shortcomings by combining strict auditing, dual preprocessing, leakage-safe splitting, imbalance-focused evaluation, and a controlled balanced ablation in a single reproducible benchmark.

---

## 3. Dataset and Auditing Protocol

### 3.1 Corpus Overview
The final dataset used in this study, `PersianSarcasm_V1_final.csv`, contains **`N = 2,693`** Persian social media and web text instances aggregated from **15 distinct sources**. Prior to modeling, the corpus underwent an automated auditing stage (`outputs/01_audit/dataset_statistics.csv`) to verify schema integrity, label validity, uniqueness, and group consistency. Table 1 summarizes the complete audit statistics.

**Table 1: Comprehensive Dataset Audit Statistics (`PersianSarcasm_V1_final`)**

| Audit Metric | Value | Notes |
|---|---|---|
| Total instances (`N`) | 2,693 | Final audited corpus |
| Total columns | 6 | `id`, `text`, `text_original`, `source`, `label`, `group_id` |
| Class 0 (Non-sarcastic) | 2,176 | 80.80% of corpus |
| Class 1 (Sarcastic) | 517 | 19.20% of corpus |
| Imbalance ratio (Class 0 : Class 1) | 4.21 : 1 | Natural multi-source skew |
| Number of sources | 15 | Heterogeneous platforms & joke collections |
| Unique `group_id` clusters | 2,664 | Used for leakage-safe splitting |
| Conflicting-label groups | 3 | Logged for manual inspection |
| Excluded source rows remaining | 0 | Verified against `experiment_config.json` |
| Duplicate IDs / Duplicate texts | 0 / 0 | Exact duplicates eliminated |
| Invalid label rows | 0 | Strictly binary `{0, 1}` |
| Null values across all 6 columns | 0 | Complete records |

The corpus exhibits a realistic **4.21 : 1** class imbalance ratio favoring non-sarcastic utterances. Importantly, the presence of **2,664 unique `group_id` values** across 2,693 rows confirms that several related entries share a common group identifier—reinforcing the necessity of group-aware splitting rather than row-level random sampling.

### 3.2 Near-Duplicate Detection and Quality Flagging
Exact deduplication alone cannot prevent paraphrased or lightly edited reposts from leaking across splits. To detect near-duplicates, we compute pairwise cosine similarity over character word-boundary n-grams (`analyzer="char_wb"`, `ngram_range=(3, 5)`, `min_df=2`) using a similarity threshold of **`0.88`** (`outputs/02_cleaning/duplicate_report.csv`).

In addition, we flag potential quality issues in `review_candidates.csv` and annotate the cleaned dataset (`PersianSarcasm_V1_clean.csv`) with a boolean `needs_human_review` column whenever an instance exhibits any of the following conditions:
* Empty text or very short utterances (≤ 2 word tokens).
* Presence of non-normalized Arabic characters (`ي` or `ك`).
* Membership in one of the `3` conflicting-label `group_id` clusters.

This transparent flagging mechanism preserves all valid records for downstream reproducibility while enabling targeted qualitative inspection.

### 3.3 Dual Preprocessing Strategy
A common pitfall in comparative NLP benchmarks is applying a single aggressive cleaning pipeline to both classical bag-of-n-grams models and pre-trained Transformers. While stripping social mentions or hashtags reduces feature sparsity for TF-IDF models, removing punctuation, emojis, or natural phrasing can destroy pragmatic sarcasm markers needed by attention-based encoders. Therefore, we construct two parallel normalized text representations in `outputs/05_preprocessing/preprocessed.csv`:

* **`text_transformer`:** Applies Arabic-to-Persian character unification (`ي → ی`, `ك → ک`), replaces URLs with a unified `[URL]` placeholder, and collapses redundant whitespace, while **preserving emojis, punctuation, hashtags, and expressive phrasing**.
* **`text_classical`:** Extends `text_transformer` by masking user mentions (`@username → [USER]`) and unfolding hashtags (`#topic → topic`) to reduce out-of-vocabulary sparsity in linear TF-IDF models.

### 3.4 Leakage-Safe Group-Aware Splitting (`StratifiedGroupKFold`)
All experiments rely on a fixed random seed (`seed = 42`) and **10-fold `StratifiedGroupKFold`** grouped strictly by `group_id`:
* **Training set (folds 0–6):** `1,883` instances (`1,538` Class 0 / `345` Class 1; **18.32%** sarcastic)
* **Validation set (fold 7):** `267` instances
* **Test set (folds 8–9):** `543` instances (`423` Class 0 / `120` Class 1; **22.10%** sarcastic)

Automated set-intersection assertions guarantee that:
$$\text{Groups}(\text{Train}) \cap \text{Groups}(\text{Val}) = \emptyset, \quad \text{Groups}(\text{Train}) \cap \text{Groups}(\text{Test}) = \emptyset, \quad \text{Groups}(\text{Val}) \cap \text{Groups}(\text{Test}) = \emptyset$$

This ensures that every evaluation metric reported in Section 5 reflects generalization to strictly unseen groups.

---

## 4. Experimental Setup

### 4.1 Classical TF-IDF Baselines and Imbalance-Handling Strategies
All classical experiments operate on `text_classical` with `sublinear_tf=True` and `min_df=2`. We evaluate four distinct model families:
1. **`word_lr`:** Word-level TF-IDF (`ngram_range=(1, 2)`) + `LogisticRegression` (`max_iter=1000`).
2. **`char_lr`:** Character word-boundary TF-IDF (`analyzer="char_wb"`, `ngram_range=(3, 5)`) + `LogisticRegression`.
3. **`word_char_svm`:** Combined word `(1, 2)` and character `(3, 5)` TF-IDF via `FeatureUnion` + `LinearSVC`.
4. **`mnb`:** Word-level TF-IDF `(1, 2)` + `MultinomialNB`.

To measure how classical models respond to the **4.21 : 1** class imbalance, each model is evaluated across four training scenarios (excluding `class_weight` for `mnb`, which does not natively expose a `class_weight="balanced"` parameter):
* **`baseline`:** Standard unweighted training on `1,883` instances (`1,538 / 345`).
* **`class_weight`:** Inverse-frequency class weighting (`class_weight="balanced"`).
* **`oversampling`:** `RandomOverSampler` applied strictly to the training split (`3,076` instances; `1,538 / 1,538`).
* **`undersampling`:** `RandomUnderSampler` applied strictly to the training split (`690` instances; `345 / 345`).

### 4.2 Transformer Models and Training Configuration
We fine-tune two widely used Transformer architectures on `text_transformer`:
* **ParsBERT** (`HooshvareLab/bert-fa-base-uncased`): A monolingual Persian BERT-base encoder.
* **XLM-RoBERTa** (`FacebookAI/xlm-roberta-base`): A multilingual RoBERTa-base encoder covering 100 languages including Persian.

Training hyperparameters are centralized in `configs/experiment_config.json` and held constant across runs: maximum sequence length `128`, learning rate `2e-5`, train batch size `16`, evaluation batch size `32`, weight decay `0.01`, `4` training epochs, `seed = 42`, and `fp16` mixed precision on GPU. Each backbone is evaluated under two loss formulations:
* **`baseline`:** Standard unweighted Cross-Entropy loss.
* **`class_weight`:** Inverse-frequency weighted Cross-Entropy loss computed directly from the training fold label counts.

### 4.3 Controlled Balanced Subset Ablation (`N = 1,034`)
Because severe imbalance simultaneously affects both optimization dynamics and decision boundaries, we construct a controlled **balanced subset (`N = 1,034`)** containing all `517` sarcastic instances and `517` non-sarcastic instances (`outputs/06b_balanced_1034_ablation/balanced_1034.csv`). We split this subset with the identical 10-fold `StratifiedGroupKFold` protocol, yielding a balanced test set of **`n_test = 208`** (`115` Class 0 / `93` Class 1). Both classical models and Transformer encoders are retrained from scratch on this subset.

### 4.4 Evaluation Metrics
Under class imbalance, Accuracy is heavily dominated by majority-class performance. Accordingly, our **primary evaluation metric is Macro-F1**:
$$\text{Macro-F1} = \frac{\text{F1}_0 + \text{F1}_1}{2}$$
We additionally report overall **Accuracy**, minority-class **Precision**, minority-class **Recall**, and per-class scores (**`F1_0`** for non-sarcastic and **`F1_1`** for sarcastic).

---

## 5. Results

### 5.1 Classical Models and Imbalance Handling (`N = 2,693`)
Table 2 reports the complete test performance across all 15 classical model–scenario combinations (`results/imbalance_results.csv`).

**Table 2: Full-Dataset Classical Model and Imbalance-Handling Results (`n_test = 543`)**

| Model | Scenario | Train Size | Train (C0 / C1) | Val Macro-F1 | Test Accuracy | Test Precision | Test Recall | Test Macro-F1 | F1 (C0) | F1 (C1) |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `char_lr` | `class_weight` | 1,883 | 1,538 / 345 | 0.6331 | 0.7403 | 0.4000 | 0.3500 | **0.6048** | 0.8362 | 0.3733 |
| `word_lr` | `class_weight` | 1,883 | 1,538 / 345 | **0.6587** | 0.7330 | 0.3894 | 0.3667 | 0.6038 | 0.8300 | 0.3777 |
| `word_lr` | `oversampling` | 3,076 | 1,538 / 1,538 | 0.6284 | 0.7477 | 0.4105 | 0.3250 | 0.6028 | 0.8427 | 0.3628 |
| `word_char_svm` | `class_weight` | 1,883 | 1,538 / 345 | 0.6317 | 0.7551 | 0.4156 | 0.2667 | 0.5876 | 0.8504 | 0.3249 |
| `mnb` | `oversampling` | 3,076 | 1,538 / 1,538 | 0.6513 | 0.6759 | 0.3353 | 0.4750 | 0.5860 | 0.7789 | 0.3931 |
| `char_lr` | `oversampling` | 3,076 | 1,538 / 1,538 | 0.6309 | 0.7348 | 0.3750 | 0.3000 | 0.5839 | 0.8345 | 0.3333 |
| `word_char_svm` | `oversampling` | 3,076 | 1,538 / 1,538 | 0.6586 | 0.7587 | 0.4225 | 0.2500 | 0.5839 | 0.8536 | 0.3141 |
| `char_lr` | `undersampling` | 690 | 345 / 345 | 0.5588 | 0.6483 | 0.3179 | 0.5167 | 0.5730 | 0.7523 | 0.3937 |
| `word_lr` | `undersampling` | 690 | 345 / 345 | 0.5891 | 0.6317 | 0.3113 | 0.5500 | 0.5662 | 0.7347 | 0.3976 |
| `word_char_svm` | `undersampling` | 690 | 345 / 345 | 0.5197 | 0.6077 | 0.3021 | 0.5917 | 0.5543 | 0.7086 | 0.4000 |
| `mnb` | `undersampling` | 690 | 345 / 345 | 0.5191 | 0.5856 | 0.2973 | **0.6417** | 0.5440 | 0.6818 | **0.4063** |
| `word_lr` | `baseline` | 1,883 | 1,538 / 345 | 0.5358 | **0.8011** | **1.0000** | 0.1000 | 0.5343 | **0.8868** | 0.1818 |
| `word_char_svm` | `baseline` | 1,883 | 1,538 / 345 | 0.6247 | 0.7606 | 0.3810 | 0.1333 | 0.5284 | 0.8593 | 0.1975 |
| `char_lr` | `baseline` | 1,883 | 1,538 / 345 | 0.5522 | 0.7919 | 0.8889 | 0.0667 | 0.5030 | 0.8819 | 0.1240 |
| `mnb` | `baseline` | 1,883 | 1,538 / 345 | 0.5013 | 0.7864 | 0.8333 | 0.0417 | 0.4793 | 0.8792 | 0.0794 |

Three clear empirical patterns emerge from Table 2:
1. **The Accuracy Paradox in unweighted baselines:** Every unweighted `baseline` model achieves deceptively high accuracy (`0.7606–0.8011`) and extremely high precision (`0.8333–1.0000` for `word_lr`, `char_lr`, and `mnb`), yet collapses on minority recall (`0.0417–0.1333`), yielding poor Macro-F1 (`0.4793–0.5343`) and `F1_1` (`0.0794–0.1975`).
2. **Effectiveness of `class_weight`:** Inverse-frequency class weighting produces the largest and most consistent Macro-F1 gains without discarding training data or duplicating minority rows. Specifically, `char_lr` jumps from `0.5030` to **`0.6048`** (+0.1018), `word_lr` rises from `0.5343` to **`0.6038`** (+0.0695), and `word_char_svm` improves from `0.5284` to **`0.5876`** (+0.0592).
3. **Recall–Precision trade-off under `undersampling`:** Discarding majority-class rows (`train = 690`) boosts minority recall substantially—peaking at **`0.6417`** with `mnb` (`F1_1 = 0.4063`)—but severely degrades precision (`0.2973–0.3179`) and majority `F1_0`, lowering overall Macro-F1 relative to `class_weight` and `oversampling`.

### 5.2 Transformer Benchmarks (`N = 2,693`)
Table 3 presents the test results for fine-tuned **ParsBERT** and **XLM-RoBERTa** on the full imbalanced benchmark (`results/transformer_results.csv`).

**Table 3: Full-Dataset Transformer Benchmark Results (`n_test = 543`)**

| Model | HF Checkpoint | Scenario | Test Accuracy | Test Precision | Test Recall | Test Macro-F1 | F1 (C0) | F1 (C1) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `parsbert` | `HooshvareLab/bert-fa-base-uncased` | `class_weight` | 0.7698 | 0.4762 | 0.4167 | **0.6496** | 0.8548 | **0.4444** |
| `parsbert` | `HooshvareLab/bert-fa-base-uncased` | `baseline` | 0.7974 | 0.5714 | 0.3333 | 0.6491 | 0.8772 | 0.4211 |
| `xlmr` | `FacebookAI/xlm-roberta-base` | `baseline` | **0.8029** | **0.6275** | 0.2667 | 0.6287 | **0.8831** | 0.3743 |
| `xlmr` | `FacebookAI/xlm-roberta-base` | `class_weight` | 0.7182 | 0.3862 | **0.4667** | 0.6181 | 0.8136 | 0.4226 |

Key observations include:
* **Monolingual advantage:** Both `ParsBERT` runs outperform both `XLM-RoBERTa` runs in Macro-F1 (`0.6491–0.6496` vs. `0.6181–0.6287`). This aligns with prior findings that dedicated Persian pre-training yields stronger subword tokenization and pragmatic representations for informal Persian text than shared multilingual vocabularies.
* **Effect of class weighting on Transformers:** For `ParsBERT`, `class_weight` shifts the operating point toward higher minority recall (`0.3333 → 0.4167`, +8.34 points) and raises `F1_1` (`0.4211 → 0.4444`) while preserving Macro-F1 (`0.6491 → 0.6496`). For `XLM-RoBERTa`, `class_weight` strongly boosts recall (`0.2667 → 0.4667`, +20.0 points) and `F1_1` (`0.3743 → 0.4226`), but reduces precision enough (`0.6275 → 0.3862`) to drop overall Macro-F1 slightly (`0.6287 → 0.6181`).
* **Margin over classical baselines:** The best Transformer (`parsbert + class_weight`, Macro-F1 `0.6496`) exceeds the best classical configuration (`char_lr + class_weight`, Macro-F1 `0.6048`) by **+0.0448 Macro-F1** and **+0.0667 `F1_1`** over `word_lr + class_weight` (`0.3777`).

### 5.3 Balanced Subset Ablation (`N = 1,034`)
Table 4 compares classical models (`balanced_classical_results.csv`) and Transformer encoders (`balanced_transformer_results.csv`) on the controlled balanced subset (`517 / 517`, `n_test = 208`).

**Table 4: Balanced Subset Ablation Results (`N = 1,034`, `n_test = 208`: 115 C0 / 93 C1)**

| Model | Family | Scenario | Test Accuracy | Test Precision | Test Recall | Test Macro-F1 | F1 (C0) | F1 (C1) | TN | FP | FN | TP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `parsbert` | Transformer | `baseline` | 0.6827 | 0.6286 | **0.7097** | **0.6820** | 0.6972 | **0.6667** | 76 | 39 | 27 | 66 |
| `parsbert` | Transformer | `class_weight` | **0.6875** | **0.6667** | 0.6022 | 0.6804 | **0.7280** | 0.6328 | 87 | 28 | 37 | 56 |
| `xlmr` | Transformer | `baseline` | 0.6683 | 0.6200 | 0.6667 | 0.6665 | 0.6906 | 0.6425 | 77 | 38 | 31 | 62 |
| `word_char_svm` | Classical | `baseline` | 0.6346 | 0.5810 | 0.6559 | 0.6338 | 0.6514 | 0.6162 | 71 | 44 | 32 | 61 |
| `word_char_svm` | Classical | `class_weight` | 0.6346 | 0.5810 | 0.6559 | 0.6338 | 0.6514 | 0.6162 | 71 | 44 | 32 | 61 |
| `char_lr` | Classical | `baseline` | 0.6298 | 0.5727 | 0.6774 | 0.6296 | 0.6385 | 0.6207 | 68 | 47 | 30 | 63 |
| `char_lr` | Classical | `class_weight` | 0.6298 | 0.5851 | 0.5914 | 0.6260 | 0.6638 | 0.5882 | 76 | 39 | 38 | 55 |
| `word_lr` | Classical | `class_weight` | 0.6298 | 0.5889 | 0.5699 | 0.6244 | 0.6695 | 0.5792 | 78 | 37 | 40 | 53 |
| `word_lr` | Classical | `baseline` | 0.6010 | 0.5500 | 0.5914 | 0.5989 | 0.6278 | 0.5699 | 70 | 45 | 38 | 55 |
| `mnb` | Classical | `baseline` | 0.5913 | 0.5312 | 0.7312 | 0.5897 | 0.5641 | 0.6154 | 55 | 60 | 25 | 68 |

Removing class imbalance transforms model behavior dramatically:
* Every model achieves far more balanced `F1_0` and `F1_1` scores (e.g., `parsbert` baseline shifts from `F1_1 = 0.4211` on the full set to **`0.6667`** on the balanced set).
* `word_char_svm` rises to become the strongest classical baseline (`0.6338` Macro-F1), closely followed by `char_lr` (`0.6296`).
* Crucially, **`ParsBERT` (`0.6820`) retains a +0.0482 Macro-F1 lead over the best classical model**, demonstrating that the Transformer advantage is not merely an artifact of majority-class bias or imbalance handling.

---

## 6. Error Analysis and Source-Wise Generalization

### 6.1 Quantitative Confusion Matrix Analysis
On the balanced ablation test set (`n_test = 208`), inspecting the confusion counts from Table 4 reveals distinct operating profiles:
* **`parsbert` (`baseline`):** `TP = 66`, `TN = 76`, `FP = 39`, `FN = 27` — favors catching sarcastic utterances (recall `0.7097`) at the cost of more false alarms.
* **`parsbert` (`class_weight`):** `TP = 56`, `TN = 87`, `FP = 28`, `FN = 37` — suppresses false positives (`39 → 28`) and raises precision (`0.6286 → 0.6667`), illustrating how small class-weight adjustments shift the decision threshold even on nearly balanced folds.
* **`xlmr` (`baseline`):** `TP = 62`, `TN = 77`, `FP = 38`, `FN = 31` — sits squarely between the two `ParsBERT` operating points in error balance, though with slightly lower overall Macro-F1.

### 6.2 Qualitative Failure Modes
Manual inspection of misclassified rows in `error_analysis.csv` identifies four recurring linguistic sources of error:
1. **Context-dependent political and social commentary (FN):** Many sarcastic remarks from `Instagram_EAS` and `Twitter` rely on shared knowledge of Iranian political events, economic conditions, or prior replies in a thread. Without conversational context, the literal surface text appears neutral or declarative.
2. **Literal exaggeration and rhetorical questions (FP):** Non-sarcastic tweets frequently employ hyperbole, rhetorical questions, or laughter/frustration emojis (`😂`, `😭`, `...`), causing classifiers to over-trigger on surface markers that correlate with sarcasm in training data.
3. **Very short utterances and handle-heavy noise (FP/FN):** Comments containing only a mention (`@user`) and a brief phrase lack sufficient semantic contrast for reliable classification.
4. **Implicit self-deprecating or deadpan humor (FN):** Sentences written in a calm, polite register without punctuation cues frequently evade both lexical TF-IDF models and base-sized Transformers.

### 6.3 Source-Wise Evaluation (`n_test = 543`)
Because `PersianSarcasm` aggregates 15 heterogeneous sources, overall metrics can mask severe platform-level disparities. Table 5 details performance across all 12 sources present in the full test split (`results/source_wise_results.csv`).

**Table 5: Source-Wise Test Breakdown (Full-Dataset Benchmark, `n_test = 543`)**

| Source | `n_test` | Class 0 | Class 1 | Accuracy | Macro-F1 | F1 (C0) | F1 (C1) | Support Note |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Twitter` | 296 | 234 | 62 | 0.7635 | 0.6296 | 0.8523 | 0.4068 | Primary source (54.5% of test) |
| `Instagram_EAS` | 146 | 122 | 24 | 0.7466 | **0.4955** | 0.8514 | **0.1395** | Major failure source |
| `Eitaa` | 54 | 46 | 8 | 0.8704 | **0.7557** | 0.9231 | 0.5882 | Strongest large source |
| `Instagram` | 13 | 7 | 6 | 0.8462 | 0.8375 | 0.8750 | 0.8000 | Low support |
| `Blogfa_MoTiBaLa_425` | 10 | 2 | 8 | 0.6000 | 0.5833 | 0.5000 | 0.6667 | Low support |
| `Bartarinha_Social_Jokes_491` | 8 | 3 | 5 | 0.7500 | 0.7333 | 0.6667 | 0.8000 | Low support |
| `KamalOnline_Social_Jokes_279` | 8 | 5 | 3 | 0.7500 | 0.7333 | 0.8000 | 0.6667 | Low support |
| `IranNaz_Twitter_Repost` | 3 | 1 | 2 | 0.6667 | 0.4000 | 0.0000 | 0.8000 | Very low support |
| `Roozaneh` | 2 | 0 | 2 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | Single-class test slice |
| `Eitaa_Twitter_1txt` | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | Single-instance slice |
| `Instagram_Twitter_1txt` | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | Single-instance slice |
| `Instagram_Eitaa_1txt` | 1 | 1 | 0 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | Single-instance slice |

Among the three largest test sources (`n_test ≥ 50`), performance varies dramatically:
* **`Eitaa` (`n = 54`):** Achieves `0.8704` Accuracy and **`0.7557` Macro-F1** (`F1_1 = 0.5882`), suggesting that shorter, cleaner, and more explicit sarcastic phrasing generalizes well.
* **`Twitter` (`n = 296`):** Dominates the test split (54.5%) and aligns closely with the overall benchmark (`0.7635` Accuracy, `0.6296` Macro-F1, `F1_1 = 0.4068`).
* **`Instagram_EAS` (`n = 146`):** Represents the sharpest bottleneck—despite `0.7466` Accuracy, **Macro-F1 falls to `0.4955` and sarcastic `F1_1` collapses to `0.1395`**. Because `Instagram_EAS` comments are heavily political, noisy, and truncated without parent-post context, models trained across mixed sources struggle to identify sarcasm in this domain.

---

## 7. Discussion and Limitations

Our experimental findings underscore three broader lessons for Persian figurative language research:

1. **Always report Macro-F1 and per-class F1 alongside Accuracy:** Unweighted baselines on `PersianSarcasm` routinely exceed `0.78–0.80` Accuracy while missing ~87–96% of sarcastic instances. Reporting Accuracy alone creates a misleading impression of task maturity.
2. **Leakage-safe splitting is essential for multi-source benchmarks:** Grouping by `group_id` via `StratifiedGroupKFold` and auditing near-duplicates ensures that reported scores reflect real-world generalization rather than memorization of repeated jokes or threaded replies.
3. **Domain shift dominates residual errors:** The `0.2602` Macro-F1 gap between `Eitaa` (`0.7557`) and `Instagram_EAS` (`0.4955`) demonstrates that aggregating heterogeneous sources without domain-aware analysis can hide serious failure modes in specific platforms.

### Limitations
* **Single-utterance setting:** Classifiers receive only the isolated target text without preceding comments, post captions, author history, or multimodal cues (images/memes), creating an inherent upper bound on implicit sarcasm recall.
* **Single random seed:** All reported experiments use `seed = 42`. At `N = 2,693`, Transformer fine-tuning can exhibit noticeable variance across seeds; multi-seed mean ± standard deviation reporting is recommended for future extensions.
* **Subjectivity of sarcasm annotation:** Even human annotators frequently disagree on whether deadpan or politically charged remarks are sarcastic without pragmatic context. The `3` conflicting-label groups detected during auditing exemplify this intrinsic ambiguity.

---

## 8. Conclusion and Future Work

We introduced **PersianSarcasm** (`N = 2,693`), an audited, multi-source, leakage-safe benchmark for Persian sarcasm detection evaluated under group-aware `StratifiedGroupKFold` splitting. Across 15 classical TF-IDF configurations, four Transformer fine-tuning runs, and a controlled balanced subset ablation (`N = 1,034`), we demonstrated that **monolingual `ParsBERT` consistently outperforms both multilingual `XLM-RoBERTa` and linear TF-IDF baselines**, reaching **`0.6496` Macro-F1** (`class_weight`) on the full imbalanced benchmark and **`0.6820` Macro-F1** (`baseline`) on the balanced subset. At the same time, source-wise evaluation uncovered substantial domain shift—most notably on `Instagram_EAS` (`Macro-F1 = 0.4955`, `F1_1 = 0.1395`).

Promising directions for future work include: (1) expanding the corpus with conversational thread context and parent-post metadata, (2) running multi-seed evaluations and probability-calibrated ensembles combining `ParsBERT` with character-level TF-IDF/stylometric features, (3) systematically benchmarking instruction-tuned Persian and multilingual LLMs in zero- and few-shot regimes, and (4) exploring domain adaptation techniques to close the performance gap across heterogeneous social media platforms.

---

## References

1. Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). Unsupervised Cross-lingual Representation Learning at Scale. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL)*, pp. 8440–8451.
2. Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. In *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL-HLT)*, pp. 4171–4186.
3. Farahani, M., Gharachorloo, M., Farahani, M., & Manthouri, M. (2021). ParsBERT: Transformer-based Model for Persian Language Understanding. *Neural Processing Letters*, 53(6), 3831–3847.
4. Joshi, A., Bhattacharyya, P., & Carman, M. J. (2017). Automatic Sarcasm Detection: A Survey. *ACM Computing Surveys (CSUR)*, 50(5), 1–22.
