#!/usr/bin/env python3
"""
Collect and merge metrics across:
  - end-to-end (MS)
  - diabetes
  - two-stage CL (MS) RF/NB
  - patient-card 24 @0.5 (existing) + sample threshold runs
"""

import argparse
import csv
import json
from pathlib import Path


def fmt4(x):
    if x is None:
        return ""
    return f"{x:.4f}"


def to_row(direction, run_tag, model_type, split_protocol, threshold_source, metrics):
    return {
        "direction": direction,
        "run_tag": run_tag,
        "model_type": model_type,
        "split_protocol": split_protocol,
        "threshold_source": threshold_source,
        "threshold": metrics.get("threshold"),
        "accuracy": metrics.get("accuracy"),
        "recall": metrics.get("recall"),
        "specificity": metrics.get("specificity"),
        "precision": metrics.get("precision"),
        "f1": metrics.get("f1"),
        "roc_auc": metrics.get("roc_auc", metrics.get("auc")),
        "pr_auc": metrics.get("pr_auc"),
    }


def write_csv(path, rows):
    fields = [
        "direction",
        "run_tag",
        "model_type",
        "split_protocol",
        "threshold_source",
        "threshold",
        "accuracy",
        "recall",
        "specificity",
        "precision",
        "f1",
        "roc_auc",
        "pr_auc",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            out = r.copy()
            for k in ("threshold", "accuracy", "recall", "specificity", "precision", "f1", "roc_auc", "pr_auc"):
                if out[k] is None:
                    out[k] = ""
                else:
                    out[k] = fmt4(out[k])
            w.writerow(out)


def load_e2e(results_dir):
    rows_05, rows_t = [], []
    for p in sorted(results_dir.glob("*.json")):
        if p.name.endswith("summary.json"):
            continue
        r = json.loads(p.read_text())
        tag = r["tag"]
        if "val_metrics_at_0_5" in r:
            rows_05.append(
                to_row("end_to_end_ms", tag, "e2e", "single_split", "fixed_0.5", r["test_metrics_at_0_5"])
            )
            rows_t.append(
                to_row(
                    "end_to_end_ms",
                    tag,
                    "e2e",
                    "single_split",
                    "val_recall80",
                    r["test_metrics_recall_target"],
                )
            )
        else:
            # backward-compatible fallback
            tm = r.get("test_metrics", {})
            rows_05.append(
                to_row(
                    "end_to_end_ms",
                    tag,
                    "e2e",
                    "single_split",
                    "fixed_0.5",
                    {
                        "threshold": 0.5,
                        "accuracy": tm.get("accuracy"),
                        "recall": tm.get("recall"),
                        "f1": tm.get("f1"),
                        "roc_auc": tm.get("auc"),
                    },
                )
            )
    return rows_05, rows_t


def load_diabetes(results_dir):
    rows_05, rows_t = [], []
    for p in sorted(results_dir.glob("*.json")):
        r = json.loads(p.read_text())
        tag = r["tag"]
        if "test_metrics_at_0_5" in r:
            rows_05.append(
                to_row("diabetes", tag, "e2e", "single_split", "fixed_0.5", r["test_metrics_at_0_5"])
            )
            rows_t.append(
                to_row("diabetes", tag, "e2e", "single_split", "val_recall80", r["test_metrics_recall_target"])
            )
        elif "metrics_test_rf" in r:
            rows_05.append(
                to_row("diabetes", tag, "rf", "single_split", "fixed_0.5", r["metrics_test_rf"])
            )
            if "metrics_test_rf_recall_target" in r:
                rows_t.append(
                    to_row(
                        "diabetes",
                        tag,
                        "rf",
                        "single_split",
                        "val_recall80",
                        r["metrics_test_rf_recall_target"],
                    )
                )
    return rows_05, rows_t


def load_twostage(results_dir):
    rows_05, rows_t = [], []
    for p in sorted(results_dir.glob("*.json")):
        if p.name == "summary.json":
            continue
        r = json.loads(p.read_text())
        tag = r["tag"]
        for clf in ("rf", "nb"):
            c = r["classifiers"][clf]
            rows_05.append(
                to_row("two_stage_ms", tag, clf, "single_split", "fixed_0.5", c["test_metrics_at_0_5"])
            )
            rows_t.append(
                to_row(
                    "two_stage_ms",
                    tag,
                    clf,
                    "single_split",
                    "val_recall80",
                    c["test_metrics_recall_target"],
                )
            )
    return rows_05, rows_t


def load_patient_24(results_dir):
    rows_05 = []
    for p in sorted(results_dir.glob("*.json")):
        r = json.loads(p.read_text())
        tag = r["tag"]
        # existing file uses mean/std blocks
        mean_block = r.get("mean", {})
        for clf in ("rf", "nb"):
            if clf not in mean_block:
                continue
            m = mean_block[clf]
            rows_05.append(
                to_row(
                    "patient_card",
                    tag,
                    clf,
                    "10fold_mean",
                    "fixed_0.5",
                    {
                        "threshold": 0.5,
                        "accuracy": m.get("accuracy"),
                        "recall": m.get("recall"),
                        "f1": m.get("f1"),
                        "roc_auc": m.get("auc"),
                    },
                )
            )
    return rows_05


def load_patient_threshold_sample(results_dir):
    rows_t = []
    for p in sorted(results_dir.glob("*.json")):
        r = json.loads(p.read_text())
        tag = r["tag"]
        for clf in ("rf", "nb"):
            k = f"{clf}_test_metrics_recall_target"
            if k not in r:
                continue
            m = r[k]
            rows_t.append(
                to_row(
                    "patient_card",
                    tag,
                    clf,
                    "10fold_mean",
                    "val_recall80",
                    {
                        "threshold": m["threshold"]["mean"],
                        "accuracy": m["accuracy"]["mean"],
                        "recall": m["recall"]["mean"],
                        "specificity": m["specificity"]["mean"],
                        "precision": m["precision"]["mean"],
                        "f1": m["f1"]["mean"],
                        "roc_auc": m["roc_auc"]["mean"],
                        "pr_auc": m["pr_auc"]["mean"],
                    },
                )
            )
    return rows_t


def write_summary_md(path, rows_05, rows_t):
    def cnt(direction, rows):
        return sum(1 for r in rows if r["direction"] == direction)

    lines = []
    lines.append("# Global Metrics Threshold Audit Summary")
    lines.append("")
    lines.append("## Counts")
    lines.append("")
    for d in ("end_to_end_ms", "patient_card", "two_stage_ms", "diabetes"):
        lines.append(f"- {d}: @0.5={cnt(d, rows_05)}, recall80={cnt(d, rows_t)}")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- patient_card 的 recall80 仅覆盖代表配置样本重跑（非全24）。")
    lines.append("- 数值格式统一保留四位小数。")
    path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Collect all metrics into unified CSVs")
    parser.add_argument(
        "--audit_root",
        type=Path,
        default=Path("/u/erdos/csga/yt35/RA_Project/ContrastiveLearning/outputs/metrics_audit"),
    )
    args = parser.parse_args()
    args.audit_root.mkdir(parents=True, exist_ok=True)

    rows_05, rows_t = [], []

    e05, et = load_e2e(
        Path("/u/erdos/csga/yt35/RA_Project/ContrastiveLearning/outputs/end_to_end/results")
    )
    rows_05.extend(e05)
    rows_t.extend(et)

    d05, dt = load_diabetes(
        Path("/u/erdos/csga/yt35/RA_Project/ContrastiveLearning/outputs/diabetes/results")
    )
    rows_05.extend(d05)
    rows_t.extend(dt)

    t05, tt = load_twostage(args.audit_root / "twostage")
    rows_05.extend(t05)
    rows_t.extend(tt)

    rows_05.extend(
        load_patient_24(
            Path("/u/erdos/csga/yt35/RA_Project/ContrastiveLearning/outputs/patient_card_sweep_v2/results")
        )
    )
    rows_t.extend(load_patient_threshold_sample(args.audit_root / "patient_card_sample"))

    out_05 = args.audit_root / "all_runs_metrics_at_0_5.csv"
    out_t = args.audit_root / "all_runs_threshold_recall80.csv"
    out_md = args.audit_root / "summary_by_direction.md"

    write_csv(out_05, rows_05)
    write_csv(out_t, rows_t)
    write_summary_md(out_md, rows_05, rows_t)

    print(f"saved: {out_05}")
    print(f"saved: {out_t}")
    print(f"saved: {out_md}")


if __name__ == "__main__":
    main()
