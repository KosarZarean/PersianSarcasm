from __future__ import annotations

import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold


def normalize_for_transformer(text: str) -> str:
    s = str(text)
    s = s.replace("ي", "ی").replace("ك", "ک")
    s = re.sub(r"https?://\S+|www\.\S+", " [URL] ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_for_classical(text: str) -> str:
    s = normalize_for_transformer(text)
    s = re.sub(r"@\w+", " [USER] ", s)
    s = re.sub(r"#(\S+)", r" \1 ", s)
    return re.sub(r"\s+", " ", s).strip()


def audit_dataset(workspace: Path, cfg: dict[str, Any]) -> Path:
    paths = {
        "raw": workspace / "data" / "raw",
        "out_01": workspace / "outputs" / "01_audit",
    }
    paths["out_01"].mkdir(parents=True, exist_ok=True)

    files = sorted(
        p for p in paths["raw"].iterdir()
        if p.is_file() and p.suffix.lower() in {".csv", ".xlsx", ".xls", ".jsonl"}
    )
    if not files:
        raise FileNotFoundError(f"No dataset file found in {paths['raw']}")

    raw_file = files[0]
    ext = raw_file.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(raw_file)
    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(raw_file)
    else:
        df = pd.read_json(raw_file, lines=True)

    excluded_sources = cfg.get("excluded_sources", [])
    excluded_mask = pd.Series(False, index=df.index)
    for src in excluded_sources:
        excluded_mask |= df.astype(str).apply(
            lambda col: col.str.contains(src, case=False, na=False)
        ).any(axis=1)

    label_counts = df["label"].value_counts(dropna=False).to_dict() if "label" in df.columns else {}
    invalid_labels = df[~df["label"].isin({0, 1})] if "label" in df.columns else pd.DataFrame()
    dup_ids = int(df["id"].duplicated().sum()) if "id" in df.columns else -1
    dup_texts = int(df["text"].duplicated().sum()) if "text" in df.columns else -1
    unique_groups = int(df["group_id"].nunique()) if "group_id" in df.columns else -1
    conflicting_groups = (
        int((df.groupby("group_id")["label"].nunique(dropna=False) > 1).sum())
        if {"group_id", "label"}.issubset(df.columns)
        else -1
    )

    v1_path = paths["out_01"] / "PersianSarcasm_V1.csv"
    df.to_csv(v1_path, index=False, encoding="utf-8-sig")

    stats = [
        {"metric": "source_file", "value": raw_file.name},
        {"metric": "total_rows", "value": len(df)},
        {"metric": "total_columns", "value": df.shape[1]},
        {"metric": "num_sources", "value": int(df["source"].nunique(dropna=False)) if "source" in df.columns else -1},
        {"metric": "excluded_source_rows", "value": int(excluded_mask.sum())},
        {"metric": "duplicate_ids", "value": dup_ids},
        {"metric": "duplicate_texts", "value": dup_texts},
        {"metric": "invalid_label_rows", "value": len(invalid_labels)},
        {"metric": "unique_groups", "value": unique_groups},
        {"metric": "conflicting_label_groups", "value": conflicting_groups},
    ]
    for k, v in label_counts.items():
        stats.append({"metric": f"label_{k}", "value": int(v)})
    pd.DataFrame(stats).to_csv(paths["out_01"] / "dataset_statistics.csv", index=False, encoding="utf-8-sig")
    return v1_path


def clean_and_eda(workspace: Path, threshold: float = 0.88) -> Path:
    out_01 = workspace / "outputs" / "01_audit"
    out_02 = workspace / "outputs" / "02_cleaning"
    out_03 = workspace / "outputs" / "03_eda"
    interim = workspace / "data" / "interim"
    for d in (out_02, out_03, interim):
        d.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(out_01 / "PersianSarcasm_V1.csv")
    df["text_cmp"] = df["text"].fillna("").astype(str).str.strip().str.replace(r"\s+", " ", regex=True)

    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)
    sim = cosine_similarity(vec.fit_transform(df["text_cmp"]))

    pairs = []
    for i in range(len(df)):
        js = np.where(sim[i, i + 1 :] >= threshold)[0] + (i + 1)
        for j in js:
            pairs.append({
                "id_a": df.loc[i, "id"],
                "id_b": df.loc[j, "id"],
                "group_a": df.loc[i, "group_id"],
                "group_b": df.loc[j, "group_id"],
                "label_a": df.loc[i, "label"],
                "label_b": df.loc[j, "label"],
                "similarity": round(float(sim[i, j]), 4),
            })
    pd.DataFrame(pairs).to_csv(out_02 / "duplicate_report.csv", index=False, encoding="utf-8-sig")

    conflict_groups = set(df.groupby("group_id")["label"].nunique().loc[lambda s: s > 1].index)
    review_rows = []
    for _, row in df.iterrows():
        reasons = []
        txt = row["text_cmp"]
        if len(txt) == 0:
            reasons.append("empty")
        elif len(re.findall(r"\w+", txt)) <= 2:
            reasons.append("very_short")
        if re.search(r"[يك]", txt):
            reasons.append("arabic_ye_kaf")
        if row["group_id"] in conflict_groups:
            reasons.append("conflicting_group_label")
        if reasons:
            review_rows.append({
                "id": row["id"],
                "group_id": row["group_id"],
                "source": row["source"],
                "label": row["label"],
                "reasons": "|".join(reasons),
                "text": row["text"],
            })
    review_df = pd.DataFrame(review_rows)
    review_df.to_csv(out_02 / "review_candidates.csv", index=False, encoding="utf-8-sig")

    clean_df = df.drop(columns=["text_cmp"]).copy()
    clean_df["needs_human_review"] = clean_df["id"].isin(set(review_df["id"]) if len(review_df) else set())
    clean_path = out_02 / "PersianSarcasm_V1_clean.csv"
    clean_df.to_csv(clean_path, index=False, encoding="utf-8-sig")
    shutil.copy2(clean_path, interim / "PersianSarcasm_V1_clean.csv")

    clean_df["char_len"] = clean_df["text"].astype(str).str.len()
    clean_df["word_len"] = clean_df["text"].astype(str).apply(lambda s: len(re.findall(r"\w+", s)))
    clean_df["label"].value_counts().sort_index().rename_axis("label").reset_index(name="count").to_csv(
        out_03 / "class_distribution.csv", index=False, encoding="utf-8-sig"
    )
    pd.crosstab(clean_df["source"], clean_df["label"], margins=True).to_csv(
        out_03 / "source_label_crosstab.csv", encoding="utf-8-sig"
    )
    clean_df.groupby("label")[["char_len", "word_len"]].agg(["count", "mean", "median", "min", "max"]).to_csv(
        out_03 / "length_stats_by_label.csv", encoding="utf-8-sig"
    )
    for lbl in sorted(clean_df["label"].unique()):
        tokens: list[str] = []
        for s in clean_df.loc[clean_df["label"] == lbl, "text"].astype(str):
            tokens.extend(re.findall(r"[\u0600-\u06FF]{2,}", s))
        pd.DataFrame(Counter(tokens).most_common(30), columns=["token", "count"]).to_csv(
            out_03 / f"top_tokens_label_{lbl}.csv", index=False, encoding="utf-8-sig"
        )
    return clean_path


def preprocess_and_split(workspace: Path, cfg: dict[str, Any]) -> tuple[Path, Path, Path]:
    out_02 = workspace / "outputs" / "02_cleaning"
    out_05 = workspace / "outputs" / "05_preprocessing"
    out_06 = workspace / "outputs" / "06_splits"
    data_proc = workspace / "data" / "processed"
    data_splits = workspace / "data" / "splits"
    for d in (out_05, out_06, data_proc, data_splits):
        d.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(out_02 / "PersianSarcasm_V1_clean.csv")
    df["text_transformer"] = df["text"].apply(normalize_for_transformer)
    df["text_classical"] = df["text"].apply(normalize_for_classical)

    prep_path = out_05 / "preprocessed.csv"
    df.to_csv(prep_path, index=False, encoding="utf-8-sig")
    shutil.copy2(prep_path, data_proc / "preprocessed.csv")

    split_cfg = cfg.get("split", {})
    n_splits = int(split_cfg.get("n_splits", 10))
    train_folds = set(split_cfg.get("train_folds", [0, 1, 2, 3, 4, 5, 6]))
    val_folds = set(split_cfg.get("val_folds", [7]))
    test_folds = set(split_cfg.get("test_folds", [8, 9]))
    seed = int(cfg.get("seed", 42))

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.empty(len(df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["label"], df["group_id"])):
        folds[val_idx] = fold_idx

    df["fold"] = folds
    train_df = df[df["fold"].isin(train_folds)].drop(columns=["fold"])
    val_df = df[df["fold"].isin(val_folds)].drop(columns=["fold"])
    test_df = df[df["fold"].isin(test_folds)].drop(columns=["fold"])

    assert len(set(train_df["group_id"]) & set(val_df["group_id"])) == 0
    assert len(set(train_df["group_id"]) & set(test_df["group_id"])) == 0
    assert len(set(val_df["group_id"]) & set(test_df["group_id"])) == 0

    for name, part in [("train.csv", train_df), ("validation.csv", val_df), ("test.csv", test_df)]:
        part.to_csv(out_06 / name, index=False, encoding="utf-8-sig")
        shutil.copy2(out_06 / name, data_splits / name)

    return (
        data_splits / "train.csv",
        data_splits / "validation.csv",
        data_splits / "test.csv",
    )


def ensure_balanced_splits(
    workspace: Path,
    cfg: dict[str, Any],
    per_class: int,
    out_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tr_p, va_p, te_p = out_dir / "train.csv", out_dir / "validation.csv", out_dir / "test.csv"
    if tr_p.exists() and va_p.exists() and te_p.exists():
        return pd.read_csv(tr_p), pd.read_csv(va_p), pd.read_csv(te_p)

    prep_path = workspace / "outputs" / "05_preprocessing" / "preprocessed.csv"
    if not prep_path.exists():
        raise FileNotFoundError(f"Preprocessed dataset not found: {prep_path}")

    df = pd.read_csv(prep_path)
    seed = int(cfg.get("seed", 42))
    rng = np.random.default_rng(seed)

    # انتخاب گروه-ایمن در صورت وجود گروه‌های چندردیفی
    group_labels = df.groupby("group_id")["label"].agg(lambda s: s.mode().iloc[0] if len(s.mode()) else s.iloc[0])
    parts = []
    for lbl in [0, 1]:
        cand_groups = group_labels[group_labels == lbl].index.to_numpy()
        chosen_groups: list[Any] = []
        count = 0
        for gid in rng.permutation(cand_groups):
            sub = df[df["group_id"] == gid]
            if count + len(sub) <= per_class or len(chosen_groups) == 0:
                chosen_groups.append(gid)
                count += len(sub)
            if count >= per_class:
                break
        parts.append(df[df["group_id"].isin(chosen_groups)])

    bal_df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    split_cfg = cfg.get("split", {})
    n_splits = int(split_cfg.get("n_splits", 10))
    train_folds = set(split_cfg.get("train_folds", [0, 1, 2, 3, 4, 5, 6]))
    val_folds = set(split_cfg.get("val_folds", [7]))
    test_folds = set(split_cfg.get("test_folds", [8, 9]))

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.empty(len(bal_df), dtype=int)
    for f, (_, val_idx) in enumerate(sgkf.split(bal_df, bal_df["label"], bal_df["group_id"])):
        folds[val_idx] = f

    bal_df["fold"] = folds
    tr_df = bal_df[bal_df["fold"].isin(train_folds)].drop(columns=["fold"])
    va_df = bal_df[bal_df["fold"].isin(val_folds)].drop(columns=["fold"])
    te_df = bal_df[bal_df["fold"].isin(test_folds)].drop(columns=["fold"])

    assert len(set(tr_df["group_id"]) & set(va_df["group_id"])) == 0
    assert len(set(tr_df["group_id"]) & set(te_df["group_id"])) == 0
    assert len(set(va_df["group_id"]) & set(te_df["group_id"])) == 0

    bal_df.to_csv(out_dir / "balanced_dataset.csv", index=False, encoding="utf-8-sig")
    tr_df.to_csv(tr_p, index=False, encoding="utf-8-sig")
    va_df.to_csv(va_p, index=False, encoding="utf-8-sig")
    te_df.to_csv(te_p, index=False, encoding="utf-8-sig")
    return tr_df, va_df, te_df
