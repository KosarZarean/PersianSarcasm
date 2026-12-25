from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datasets import Dataset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    prec, rec, f1_c, _ = precision_recall_fscore_support(labels, preds, labels=[0, 1], zero_division=0)
    return {
        "accuracy": float(acc),
        "precision": float(prec[1]),
        "recall": float(rec[1]),
        "macro_f1": float(np.mean(f1_c)),
        "f1_class0": float(f1_c[0]),
        "f1_class1": float(f1_c[1]),
    }


class FlexibleLossTrainer(Trainer):
    def __init__(
        self,
        class_weights: torch.Tensor | None = None,
        focal_gamma: float = 0.0,
        label_smoothing: float = 0.0,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        if self.focal_gamma > 0.0:
            ce = nn.functional.cross_entropy(logits, labels, reduction="none", label_smoothing=self.label_smoothing)
            pt = torch.exp(-ce)
            loss = ((1.0 - pt) ** self.focal_gamma) * ce
            if self.class_weights is not None:
                alpha_t = self.class_weights.to(logits.device).gather(0, labels)
                loss = alpha_t * loss
            final_loss = loss.mean()
        else:
            weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
            final_loss = nn.functional.cross_entropy(
                logits.view(-1, self.model.config.num_labels),
                labels.view(-1),
                weight=weight,
                label_smoothing=self.label_smoothing,
            )
        return (final_loss, outputs) if return_outputs else final_loss


def run_transformer(
    tag: str,
    model_name: str,
    scenario: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    out_csv: Path,
    exp_root: Path,
    cfg: dict[str, Any],
) -> None:
    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    exp_dir = exp_root / f"{tag}_{scenario}"
    pred_path = exp_dir / "test_predictions.csv"
    if out_csv.exists():
        existing = pd.read_csv(out_csv)
        if ((existing["model"] == tag) & (existing["scenario"] == scenario)).any() and pred_path.exists():
            print(f"[SKIP] {tag} | {scenario}")
            return

    text_col = "text_transformer" if "text_transformer" in train_df.columns else "text"
    max_len = int(cfg.get("tokenizer", {}).get("max_length", 128))
    tr_cfg = cfg.get("training", {})
    losses_cfg = tr_cfg.get("losses", {})

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tok_fn = lambda batch: tokenizer(
        [str(x) for x in batch[text_col]],
        truncation=True,
        max_length=max_len,
        padding="max_length",
    )

    ds_tr = Dataset.from_pandas(train_df[[text_col, "label"]].rename(columns={"label": "labels"})).map(tok_fn, batched=True)
    ds_va = Dataset.from_pandas(val_df[[text_col, "label"]].rename(columns={"label": "labels"})).map(tok_fn, batched=True)
    ds_te = Dataset.from_pandas(test_df[[text_col, "label"]].rename(columns={"label": "labels"})).map(tok_fn, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    class_weights = None
    focal_gamma = 0.0
    label_smoothing = 0.0
    if scenario == "class_weight":
        counts = np.bincount(train_df["label"].astype(int).values, minlength=2)
        class_weights = torch.tensor(len(train_df) / (2.0 * counts), dtype=torch.float32)
    elif scenario == "focal":
        focal_gamma = float(losses_cfg.get("focal_gamma", 2.0))
    elif scenario == "label_smoothing":
        label_smoothing = float(losses_cfg.get("label_smoothing", 0.1))

    local_ckpt = Path(f"/tmp/ckpt_{tag}_{scenario}_{out_csv.stem}")
    args = TrainingArguments(
        output_dir=str(local_ckpt),
        eval_strategy="epoch",
        save_strategy="no",
        num_train_epochs=int(tr_cfg.get("epochs", 4)),
        per_device_train_batch_size=int(tr_cfg.get("train_batch_size", 16)),
        per_device_eval_batch_size=int(tr_cfg.get("eval_batch_size", 32)),
        learning_rate=float(tr_cfg.get("learning_rate", 2e-5)),
        weight_decay=float(tr_cfg.get("weight_decay", 0.01)),
        fp16=torch.cuda.is_available(),
        seed=seed,
        report_to="none",
    )

    trainer = FlexibleLossTrainer(
        class_weights=class_weights,
        focal_gamma=focal_gamma,
        label_smoothing=label_smoothing,
        model=model,
        args=args,
        train_dataset=ds_tr,
        eval_dataset=ds_va,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    test_metrics = trainer.evaluate(ds_te, metric_key_prefix="test")
    test_preds = np.argmax(trainer.predict(ds_te).predictions, axis=-1)

    exp_dir.mkdir(parents=True, exist_ok=True)
    keep_cols = [c for c in ["id", "source", "label", "text"] if c in test_df.columns]
    out_pred = test_df[keep_cols].copy()
    out_pred["model"] = tag
    out_pred["scenario"] = scenario
    out_pred["seed"] = seed
    out_pred["pred"] = test_preds
    out_pred.to_csv(pred_path, index=False, encoding="utf-8-sig")

    row = pd.DataFrame([{
        "model": tag,
        "model_hf": model_name,
        "scenario": scenario,
        "seed": seed,
        "test_accuracy": round(float(test_metrics["test_accuracy"]), 4),
        "test_precision": round(float(test_metrics["test_precision"]), 4),
        "test_recall": round(float(test_metrics["test_recall"]), 4),
        "test_macro_f1": round(float(test_metrics["test_macro_f1"]), 4),
        "test_f1_class0": round(float(test_metrics["test_f1_class0"]), 4),
        "test_f1_class1": round(float(test_metrics["test_f1_class1"]), 4),
    }])
    row = pd.concat([pd.read_csv(out_csv), row], ignore_index=True) if out_csv.exists() else row
    row.to_csv(out_csv, index=False, encoding="utf-8-sig")

    shutil.rmtree(local_ckpt, ignore_errors=True)
    del model, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
