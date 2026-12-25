from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def eval_binary(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    f1_c = f1_score(y_true, y_pred, average=None, labels=[0, 1], zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "f1_class0": round(float(f1_c[0]), 4),
        "f1_class1": round(float(f1_c[1]), 4),
    }


def best_threshold(y_true: np.ndarray, probs: np.ndarray, cfg: dict[str, Any]) -> tuple[float, float]:
    thr_cfg = cfg.get("classical", {}).get("threshold_tuning", {})
    low = float(thr_cfg.get("min", 0.15))
    high = float(thr_cfg.get("max", 0.85))
    steps = int(thr_cfg.get("steps", 71))

    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(low, high, steps):
        score = f1_score(y_true, (probs >= t).astype(int), average="macro", zero_division=0)
        if score > best_f1:
            best_f1, best_t = float(score), float(t)
    return best_t, best_f1


def run_error_and_source_analysis(workspace: Path) -> None:
    res_dir = workspace / "results"
    out_09 = workspace / "outputs" / "09_transformers"
    out_11 = workspace / "outputs" / "11_error_analysis"
    out_12 = workspace / "outputs" / "12_source_analysis"
    for d in (out_11, out_12):
        d.mkdir(parents=True, exist_ok=True)

    tr_res_path = res_dir / "transformer_results.csv"
    if not tr_res_path.exists():
        print("[WARN] transformer_results.csv not found; skipping error/source analysis.")
        return

    tr_res = pd.read_csv(tr_res_path)
    best = tr_res.sort_values("test_macro_f1", ascending=False).iloc[0]
    pred_path = out_09 / f"{best['model']}_{best['scenario']}" / "test_predictions.csv"
    if not pred_path.exists():
        print(f"[WARN] Predictions not found: {pred_path}")
        return

    pred_df = pd.read_csv(pred_path)
    pred_df["error_type"] = np.where(
        (pred_df["label"] == 1) & (pred_df["pred"] == 1), "TP",
        np.where(
            (pred_df["label"] == 0) & (pred_df["pred"] == 0), "TN",
            np.where((pred_df["label"] == 0) & (pred_df["pred"] == 1), "FP", "FN"),
        ),
    )
    pred_df.to_csv(out_11 / "error_analysis.csv", index=False, encoding="utf-8-sig")
    pred_df.to_csv(res_dir / "error_analysis.csv", index=False, encoding="utf-8-sig")

    src_rows = []
    for src, g in pred_df.groupby("source"):
        metrics = eval_binary(g["label"].astype(int).values, g["pred"].astype(int).values)
        src_rows.append({"source": src, "n_test": len(g), **metrics})
    src_df = pd.DataFrame(src_rows).sort_values("n_test", ascending=False)
    src_df.to_csv(out_12 / "source_wise_results.csv", index=False, encoding="utf-8-sig")
    src_df.to_csv(res_dir / "source_wise_results.csv", index=False, encoding="utf-8-sig")


def run_leave_one_source_out(workspace: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    seed = int(cfg.get("seed", 42))
    min_count = int(cfg.get("classical", {}).get("leave_one_source_out_min_count", 20))
    prep_path = workspace / "outputs" / "05_preprocessing" / "preprocessed.csv"
    out_12 = workspace / "outputs" / "12_source_analysis"
    res_dir = workspace / "results"

    df = pd.read_csv(prep_path)
    text_col = "text_classical" if "text_classical" in df.columns else "text"

    rows = []
    for src, cnt in df["source"].value_counts().items():
        if cnt < min_count:
            continue
        tr_s = df[df["source"] != src]
        te_s = df[df["source"] == src]
        if tr_s["label"].nunique() < 2 or te_s["label"].nunique() < 2:
            continue
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)
        clf.fit(vec.fit_transform(tr_s[text_col].fillna("").astype(str)), tr_s["label"].astype(int).values)
        pred = clf.predict(vec.transform(te_s[text_col].fillna("").astype(str)))
        rows.append({"held_out_source": src, "n_test": len(te_s), **eval_binary(te_s["label"].astype(int).values, pred)})

    loso_df = pd.DataFrame(rows).sort_values("n_test", ascending=False)
    loso_df.to_csv(out_12 / "leave_one_source_out.csv", index=False, encoding="utf-8-sig")
    loso_df.to_csv(res_dir / "leave_one_source_out.csv", index=False, encoding="utf-8-sig")
    return loso_df
