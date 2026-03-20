#!/usr/bin/env python3
"""
Recompute full two-stage CL metrics (RF/NB) with:
  1) threshold=0.5
  2) threshold tuned on validation split to reach target recall
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.naive_bayes import GaussianNB

SEED = 42

RF_PARAMS = dict(
    n_estimators=500,
    max_depth=8,
    min_samples_leaf=2,
    min_samples_split=5,
    class_weight="balanced_subsample",
    random_state=SEED,
    n_jobs=-1,
)


def compute_metrics(y_true, proba, threshold=0.5):
    y_pred = (proba >= threshold).astype(int)
    auc = roc_auc_score(y_true, proba)
    pr_auc = average_precision_score(y_true, proba)
    acc = accuracy_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float(acc),
        "recall": float(rec),
        "specificity": float(spec),
        "precision": float(prec),
        "f1": float(f1),
        "roc_auc": float(auc),
        "pr_auc": float(pr_auc),
    }


def find_threshold_at_recall(y_true, proba, target_recall=0.80):
    _, tpr, thresholds = roc_curve(y_true, proba)
    valid = tpr >= target_recall
    if not valid.any():
        return 0.0
    idx = np.where(valid)[0][0]
    if idx == 0:
        return float(thresholds[0]) if len(thresholds) > 0 else 0.0
    return float(thresholds[idx])


def eval_classifier(clf_name, z_train, y_train, z_val, y_val, z_test, y_test, target_recall):
    if clf_name == "rf":
        clf = RandomForestClassifier(**RF_PARAMS)
    elif clf_name == "nb":
        clf = GaussianNB()
    else:
        raise ValueError(clf_name)

    clf.fit(z_train, y_train)
    val_proba = clf.predict_proba(z_val)[:, 1]
    test_proba = clf.predict_proba(z_test)[:, 1]

    val_05 = compute_metrics(y_val, val_proba, threshold=0.5)
    test_05 = compute_metrics(y_test, test_proba, threshold=0.5)

    thr = find_threshold_at_recall(y_val, val_proba, target_recall=target_recall)
    val_t = compute_metrics(y_val, val_proba, threshold=thr)
    test_t = compute_metrics(y_test, test_proba, threshold=thr)

    return {
        "val_metrics_at_0_5": val_05,
        "test_metrics_at_0_5": test_05,
        "val_metrics_recall_target": val_t,
        "test_metrics_recall_target": test_t,
    }


def main():
    parser = argparse.ArgumentParser(description="Recompute two-stage threshold metrics")
    parser.add_argument(
        "--models_root",
        type=Path,
        default=Path("/u/erdos/csga/yt35/RA_Project/ContrastiveLearning/outputs/embed_dim_sweep_v2/models"),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("/u/erdos/csga/yt35/RA_Project/ContrastiveLearning/outputs/metrics_audit/twostage"),
    )
    parser.add_argument("--target_recall", type=float, default=0.80)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tags = sorted([p.name for p in args.models_root.iterdir() if p.is_dir()])
    rows = []

    for tag in tags:
        d = args.models_root / tag
        z_train = np.load(d / "z_train.npy")
        z_val = np.load(d / "z_val.npy")
        z_test = np.load(d / "z_test.npy")
        y_train = np.load(d / "y_train.npy")
        y_val = np.load(d / "y_val.npy")
        y_test = np.load(d / "y_test.npy")

        out = {"tag": tag, "target_recall": args.target_recall, "classifiers": {}}
        for clf_name in ("rf", "nb"):
            out["classifiers"][clf_name] = eval_classifier(
                clf_name, z_train, y_train, z_val, y_val, z_test, y_test, args.target_recall
            )
            rows.append({"tag": tag, "classifier": clf_name, **out["classifiers"][clf_name]})

        with open(args.output_dir / f"{tag}.json", "w") as f:
            json.dump(out, f, indent=2)

        print(f"done {tag}")

    with open(args.output_dir / "summary.json", "w") as f:
        json.dump({"n_tags": len(tags), "target_recall": args.target_recall}, f, indent=2)
    print(f"saved to {args.output_dir}")


if __name__ == "__main__":
    main()
