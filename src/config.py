from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def get_workspace(workspace: str | Path | None = None) -> Path:
    if workspace is not None:
        return Path(workspace).resolve()
    env_path = os.environ.get("PERSIAN_SARCASM_WORKSPACE")
    if env_path:
        return Path(env_path).resolve()
    return Path(".").resolve()


def load_config(workspace: Path, config_rel: str = "configs/experiment_config.json") -> dict[str, Any]:
    config_path = workspace / config_rel
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8"))


def ensure_workspace_dirs(workspace: Path) -> dict[str, Path]:
    paths = {
        "configs": workspace / "configs",
        "data_raw": workspace / "data" / "raw",
        "data_interim": workspace / "data" / "interim",
        "data_processed": workspace / "data" / "processed",
        "data_splits": workspace / "data" / "splits",
        "results": workspace / "results",
        "figures": workspace / "figures",
        "reports": workspace / "reports",
        "paper": workspace / "paper",
        "out_01": workspace / "outputs" / "01_audit",
        "out_02": workspace / "outputs" / "02_cleaning",
        "out_03": workspace / "outputs" / "03_eda",
        "out_05": workspace / "outputs" / "05_preprocessing",
        "out_06": workspace / "outputs" / "06_splits",
        "out_06b": workspace / "outputs" / "06b_balanced_1034_ablation",
        "out_07": workspace / "outputs" / "07_classical",
        "out_08": workspace / "outputs" / "08_imbalance",
        "out_08b": workspace / "outputs" / "08b_balanced_1034_classical",
        "out_09": workspace / "outputs" / "09_transformers",
        "out_09b": workspace / "outputs" / "09b_balanced_1034_transformers",
        "out_11": workspace / "outputs" / "11_error_analysis",
        "out_12": workspace / "outputs" / "12_source_analysis",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths
