import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def build_group_splits(
    input_csv: Path,
    output_dir: Path,
    seed: int = 42,
    n_per_class: int | None = None,
) -> None:
    rng = np.random.default_rng(seed)
    df = pd.read_csv(input_csv)

    if n_per_class is not None:
        parts = []
        for lbl in [0, 1]:
            cand = df[df["label"] == lbl]
            chosen_ids = rng.choice(cand["id"].values, size=n_per_class, replace=False)
            parts.append(cand[cand["id"].isin(chosen_ids)])
        df = pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = np.empty(len(df), dtype=int)
    for f, (_, val_idx) in enumerate(sgkf.split(df, df["label"], df["group_id"])):
        folds[val_idx] = f

    df["fold"] = folds
    train_df = df[df["fold"].isin([0, 1, 2, 3, 4, 5, 6])].drop(columns=["fold"])
    val_df = df[df["fold"].isin([7])].drop(columns=["fold"])
    test_df = df[df["fold"].isin([8, 9])].drop(columns=["fold"])

    assert len(set(train_df["group_id"]) & set(val_df["group_id"])) == 0
    assert len(set(train_df["group_id"]) & set(test_df["group_id"])) == 0
    assert len(set(val_df["group_id"]) & set(test_df["group_id"])) == 0

    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train.csv", index=False, encoding="utf-8-sig")
    val_df.to_csv(output_dir / "validation.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(output_dir / "test.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-per-class", type=int, default=None)
    args = parser.parse_args()
    build_group_splits(args.input_csv, args.output_dir, args.seed, args.n_per_class)
