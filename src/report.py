from __future__ import annotations

from pathlib import Path
import pandas as pd


def build_final_report(workspace: Path) -> Path:
    res_dir = workspace / "results"
    out_01 = workspace / "outputs" / "01_audit"
    rep_dir = workspace / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    sections = [
        ("Dataset Statistics", out_01 / "dataset_statistics.csv"),
        ("Classical & Imbalance Results", res_dir / "imbalance_results.csv"),
        ("Transformer Results", res_dir / "transformer_results.csv"),
        ("Balanced Classical Ablation", res_dir / "balanced_classical_results.csv"),
        ("Balanced Transformer Ablation", res_dir / "balanced_transformer_results.csv"),
        ("Source-Wise Results", res_dir / "source_wise_results.csv"),
        ("Leave-One-Source-Out Results", res_dir / "leave_one_source_out.csv"),
    ]

    lines = ["# PersianSarcasm Final Report", ""]
    for title, csv_path in sections:
        lines.append(f"## {title}")
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            lines.append(df.to_markdown(index=False))
        else:
            lines.append("MISSING")
        lines.append("")

    err_path = res_dir / "error_analysis.csv"
    lines.append("## Error Analysis Counts")
    if err_path.exists():
        err_df = pd.read_csv(err_path)
        if "error_type" in err_df.columns:
            counts = err_df["error_type"].value_counts().reset_index()
            counts.columns = ["error_type", "count"]
            lines.append(counts.to_markdown(index=False))
        else:
            lines.append("MISSING")
    else:
        lines.append("MISSING")

    report_path = rep_dir / "final_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
