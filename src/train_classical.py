from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from scipy.sparse import hstack
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.features import make_vectorizer, stylometric_features


def make_classifier(kind: str, scenario: str, seed: int, max_iter: int = 1000):
    cw = "balanced" if scenario == "class_weight" else None
    if kind in ("word_lr", "char_lr"):
        return LogisticRegression(max_iter=max_iter, class_weight=cw, random_state=seed)
    if kind == "word_char_svm":
        return LinearSVC(class_weight=cw, random_state=seed)
    if kind == "mnb":
        return MultinomialNB()
    raise ValueError(f"Unknown classifier kind: {kind}")


def run_imbalance_experiments(workspace: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    seed = int(cfg.get("seed", 42))
    cls_cfg = cfg.get("classical", {})
    max_iter = int(cls_cfg.get("max_iter", 1000))

    splits_dir = workspace / "data" / "splits"
    out_07 = workspace / "outputs" / "07_classical"
    out_08 = workspace / "outputs" / "08_imbalance"
    res_dir = workspace / "results"
    for d in (out_07, out_08, res_dir):
        d.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(splits_dir / "train.csv")
    val_df = pd.read_csv(splits_dir / "validation.csv")
    test_df = pd.read_csv(splits_dir / "test.csv")
    text_col = "text_classical" if "text_classical" in train_df.columns else "text"

    X_tr = train_df[text_col].fillna("").astype(str).tolist()
    y_tr = train_df["label"].astype(int).values
    X_va = val_df[text_col].fillna("").astype(str).tolist()
    y_va = val_df["label"].astype(int).values
    X_te = test_df[text_col].fillna("").astype(str).tolist()
    y_te = test_df["label"].astype(int).values

    models = cls_cfg.get("models", ["word_lr", "char_lr", "word_char_svm", "mnb"])
    scenarios = cls_cfg.get("scenarios", ["baseline", "class_weight", "oversampling", "undersampling"])

    rows, cms = [], {}
    for m in models:
        vec = make_vectorizer(m, cls_cfg)
        X_tr_f = vec.fit_transform(X_tr)
        X_va_f = vec.transform(X_va)
        X_te_f = vec.transform(X_te)

        for sc in scenarios:
            if m == "mnb" and sc == "class_weight":
                continue
            if sc == "oversampling":
                X_res, y_res = RandomOverSampler(random_state=seed).fit_resample(X_tr_f, y_tr)
            elif sc == "undersampling":
                X_res, y_res = RandomUnderSampler(random_state=seed).fit_resample(X_tr_f, y_tr)
            else:
                X_res, y_res = X_tr_f, y_tr

            clf = make_classifier(m, sc, seed=seed, max_iter=max_iter)
            clf.fit(X_res, y_res)

            va_pred = clf.predict(X_va_f)
            te_pred = clf.predict(X_te_f)
            f1_c = f1_score(y_te, te_pred, average=None, labels=[0, 1], zero_division=0)
            cms[f"{m}__{sc}"] = confusion_matrix(y_te, te_pred, labels=[0, 1]).tolist()

            rows.append({
                "model": m,
                "scenario": sc,
                "seed": seed,
                "val_macro_f1": round(float(f1_score(y_va, va_pred, average="macro", zero_division=0)), 4),
                "test_accuracy": round(float(accuracy_score(y_te, te_pred)), 4),
                "test_precision": round(float(precision_score(y_te, te_pred, zero_division=0)), 4),
                "test_recall": round(float(recall_score(y_te, te_pred, zero_division=0)), 4),
                "test_macro_f1": round(float(f1_score(y_te, te_pred, average="macro", zero_division=0)), 4),
                "test_f1_class0": round(float(f1_c[0]), 4),
                "test_f1_class1": round(float(f1_c[1]), 4),
            })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_08 / "imbalance_results.csv", index=False, encoding="utf-8-sig")
    res_df.to_csv(res_dir / "imbalance_results.csv", index=False, encoding="utf-8-sig")

    base_df = res_df[res_df["scenario"] == "baseline"].copy()
    base_df.to_csv(out_07 / "classical_results.csv", index=False, encoding="utf-8-sig")
    base_df.to_csv(res_dir / "classical_results.csv", index=False, encoding="utf-8-sig")
    (out_08 / "confusion_matrices.json").write_text(json.dumps(cms, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    res_df.pivot(index="model", columns="scenario", values="test_macro_f1").plot(kind="bar", ax=axes[0])
    axes[0].set_title("Test Macro-F1 by Model & Imbalance Method")
    axes[0].set_ylim(0, 1)
    res_df.pivot(index="model", columns="scenario", values="test_f1_class1").plot(kind="bar", ax=axes[1])
    axes[1].set_title("Test F1 (Class 1) by Model & Method")
    axes[1].set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(out_08 / "imbalance_comparison.png", dpi=200)
    plt.savefig(res_dir / "imbalance_comparison.png", dpi=200)
    plt.close()

    return res_df


def run_balanced_classical(
    workspace: Path,
    cfg: dict[str, Any],
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_dir: Path,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(cfg.get("seed", 42))
    cls_cfg = cfg.get("classical", {})
    max_iter = int(cls_cfg.get("max_iter", 1000))
    text_col = "text_classical" if "text_classical" in train_df.columns else "text"

    X_tr = train_df[text_col].fillna("").astype(str).tolist()
    y_tr = train_df["label"].astype(int).values
    X_va = val_df[text_col].fillna("").astype(str).tolist()
    y_va = val_df["label"].astype(int).values
    X_te = test_df[text_col].fillna("").astype(str).tolist()
    y_te = test_df["label"].astype(int).values

    rows = []
    for m in cls_cfg.get("models", ["word_lr", "char_lr", "word_char_svm", "mnb"]):
        vec = make_vectorizer(m, cls_cfg)
        X_tr_f = vec.fit_transform(X_tr)
        X_va_f = vec.transform(X_va)
        X_te_f = vec.transform(X_te)

        for use_cw in (False, True):
            if m == "mnb" and use_cw:
                continue
            clf = make_classifier(m, "class_weight" if use_cw else "baseline", seed=seed, max_iter=max_iter)
            clf.fit(X_tr_f, y_tr)
            va_pred = clf.predict(X_va_f)
            te_pred = clf.predict(X_te_f)
            f1_c = f1_score(y_te, te_pred, average=None, labels=[0, 1], zero_division=0)
            cm = confusion_matrix(y_te, te_pred, labels=[0, 1])
            rows.append({
                "model": m,
                "scenario": "class_weight" if use_cw else "baseline",
                "seed": seed,
                "val_macro_f1": round(float(f1_score(y_va, va_pred, average="macro", zero_division=0)), 4),
                "test_accuracy": round(float(accuracy_score(y_te, te_pred)), 4),
                "test_precision": round(float(precision_score(y_te, te_pred, zero_division=0)), 4),
                "test_recall": round(float(recall_score(y_te, te_pred, zero_division=0)), 4),
                "test_macro_f1": round(float(f1_score(y_te, te_pred, average="macro", zero_division=0)), 4),
                "test_f1_class0": round(float(f1_c[0]), 4),
                "test_f1_class1": round(float(f1_c[1]), 4),
                "tn": int(cm[0, 0]),
                "fp": int(cm[0, 1]),
                "fn": int(cm[1, 0]),
                "tp": int(cm[1, 1]),
            })

    res_df = pd.DataFrame(rows).sort_values("test_macro_f1", ascending=False)
    res_df.to_csv(out_dir / "balanced_classical_results.csv", index=False, encoding="utf-8-sig")
    return res_df


def run_calibrated_stylometric_probs(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    seed = int(cfg.get("seed", 42))
    cls_cfg = cfg.get("classical", {})
    cv = int(cls_cfg.get("calibration_cv", 3))
    text_col = "text_classical" if "text_classical" in train_df.columns else "text"

    vec_union = make_vectorizer("word_char_svm", cls_cfg)
    X_tr_tf = vec_union.fit_transform(train_df[text_col].fillna("").astype(str))
    X_va_tf = vec_union.transform(val_df[text_col].fillna("").astype(str))
    X_te_tf = vec_union.transform(test_df[text_col].fillna("").astype(str))

    scaler = StandardScaler()
    X_tr_comb = hstack([X_tr_tf, scaler.fit_transform(stylometric_features(train_df[text_col]))])
    X_va_comb = hstack([X_va_tf, scaler.transform(stylometric_features(val_df[text_col]))])
    X_te_comb = hstack([X_te_tf, scaler.transform(stylometric_features(test_df[text_col]))])

    y_tr = train_df["label"].astype(int).values
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    candidates = [
        ("cal_svm_tfidf", X_tr_tf, X_va_tf, X_te_tf, CalibratedClassifierCV(LinearSVC(random_state=seed), cv=cv)),
        ("cal_svm_tfidf_sty", X_tr_comb, X_va_comb, X_te_comb, CalibratedClassifierCV(LinearSVC(random_state=seed), cv=cv)),
        ("lr_tfidf_sty", X_tr_comb, X_va_comb, X_te_comb, LogisticRegression(max_iter=1000, random_state=seed)),
    ]
    for name, Xtr, Xva, Xte, clf in candidates:
        clf.fit(Xtr, y_tr)
        out[name] = (clf.predict_proba(Xva)[:, 1], clf.predict_proba(Xte)[:, 1])
    return out
