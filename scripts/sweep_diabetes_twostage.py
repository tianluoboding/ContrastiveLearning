#!/usr/bin/env python3
"""
Two-stage diabetes experiment:
  1) Train binary contrastive encoder on diabetes tabular data
  2) Extract embeddings
  3) Train RF on embeddings and evaluate on val/test
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data.diabetes_loader import load_diabetes
from src.training.trainer import train_binary_contrastive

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


def extract_embeddings(encoder, X, device, batch_size=1024):
    encoder.eval()
    dev = torch.device(device)
    parts = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.tensor(X[i : i + batch_size], dtype=torch.float32, device=dev)
            z = encoder(batch, normalize=True)
            parts.append(z.cpu().numpy())
    return np.vstack(parts)


def evaluate_rf(z_train, y_train, z_eval, y_eval):
    clf = RandomForestClassifier(**RF_PARAMS)
    clf.fit(z_train, y_train)
    proba = clf.predict_proba(z_eval)[:, 1]
    pred = clf.predict(z_eval)
    return {
        "accuracy": float(accuracy_score(y_eval, pred)),
        "recall": float(recall_score(y_eval, pred, zero_division=0)),
        "f1": float(f1_score(y_eval, pred, zero_division=0)),
        "auc": float(roc_auc_score(y_eval, proba)),
    }


def main():
    parser = argparse.ArgumentParser(description="Two-stage binary CL -> RF on diabetes")
    parser.add_argument("--embed_dim", type=int, default=32)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--early_stop_metric", default="val_loss", choices=["val_loss", "val_auc"])
    parser.add_argument("--auc_probe", default="rf", choices=["rf", "logreg"])
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--diabetes_csv",
        type=Path,
        default=BASE_DIR.parent
        / "exp1_clean"
        / "Diabetes_exp"
        / "archive (2)"
        / "diabetes_binary_5050split_health_indicators_BRFSS2015.csv",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=BASE_DIR / "outputs" / "diabetes",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, switching to CPU")
        args.device = "cpu"

    X_train, y_train, X_val, y_val, X_test, y_test, meta = load_diabetes(
        args.diabetes_csv, random_state=args.seed, verbose=True
    )

    tag = f"twostage_binary_dim{args.embed_dim}"
    model_dir = args.output_dir / "models" / tag
    result_dir = args.output_dir / "results"
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    result = train_binary_contrastive(
        X_train,
        y_train,
        X_val,
        y_val,
        n_features=meta["n_features"],
        embed_dim=args.embed_dim,
        margin=args.margin,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        early_stopping_patience=args.patience,
        early_stop_metric=args.early_stop_metric,
        auc_probe=args.auc_probe,
        device=args.device,
        output_dir=model_dir,
        verbose=True,
    )

    encoder = result["encoder"]
    z_train = extract_embeddings(encoder, X_train, args.device)
    z_val = extract_embeddings(encoder, X_val, args.device)
    z_test = extract_embeddings(encoder, X_test, args.device)

    metrics_val = evaluate_rf(z_train, y_train, z_val, y_val)
    metrics_test = evaluate_rf(z_train, y_train, z_test, y_test)

    report = {
        "tag": tag,
        "method": "two_stage_binary_cl_rf",
        "config": {
            "embed_dim": args.embed_dim,
            "margin": args.margin,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "epochs": args.epochs,
            "patience": args.patience,
            "early_stop_metric": args.early_stop_metric,
            "auc_probe": args.auc_probe if args.early_stop_metric == "val_auc" else None,
            "seed": args.seed,
        },
        "data": {
            "n_features": int(meta["n_features"]),
            "n_train": int(meta["n_train"]),
            "n_val": int(meta["n_val"]),
            "n_test": int(meta["n_test"]),
            "positive_rate_train": float(y_train.mean()),
        },
        "best_epoch": int(result["best_epoch"]),
        "best_val_cl_loss": float(result["best_val_loss"]),
        "best_val_auc_probe": result.get("best_val_auc_probe"),
        "metrics_val_rf": metrics_val,
        "metrics_test_rf": metrics_test,
    }

    out_path = result_dir / f"{tag}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\nVal RF:")
    print(
        f"  AUC={metrics_val['auc']:.4f} Recall={metrics_val['recall']:.4f} "
        f"F1={metrics_val['f1']:.4f} Acc={metrics_val['accuracy']:.4f}"
    )
    print("Test RF:")
    print(
        f"  AUC={metrics_test['auc']:.4f} Recall={metrics_test['recall']:.4f} "
        f"F1={metrics_test['f1']:.4f} Acc={metrics_test['accuracy']:.4f}"
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
