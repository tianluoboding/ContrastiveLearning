#!/usr/bin/env python3
"""
Embedding dimension sweep: train a CL encoder at a given (loss_type, embed_dim),
extract embeddings, evaluate with RF / NB / KNN / LogReg, and save everything.

Usage:
    python scripts/sweep_embed_dim.py --loss_type binary --embed_dim 64
    python scripts/sweep_embed_dim.py --loss_type triplet --embed_dim 16 --device cuda
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np  
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, recall_score, f1_score, accuracy_score

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.data.loader import load_and_preprocess
from src.training.trainer import (
    train_binary_contrastive,
    train_triplet,
    train_infonce,
)

SEED = 42

LOSS_CONFIGS = {
    "binary": dict(margin=1.0, batch_size=64, lr=1e-3, epochs=100, patience=5),
    "triplet": dict(alpha=0.5, batch_size=128, lr=1e-3, epochs=200, patience=15, warmup_epochs=5, val_triplets=512, log_every=5),
    "infonce": dict(temperature=0.07, batch_size=64, lr=1e-3, epochs=200, patience=15, log_every=5),
}

RF_PARAMS = dict(
    n_estimators=500,
    max_depth=8,
    min_samples_leaf=2,
    min_samples_split=5,
    class_weight="balanced_subsample",
    random_state=SEED,
    n_jobs=-1,
)


def extract_embeddings(encoder, X, device, batch_size=256):
    encoder.eval()
    dev = torch.device(device)
    parts = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            batch = torch.tensor(X[i:i + batch_size], dtype=torch.float32, device=dev)
            z = encoder(batch, normalize=True)
            parts.append(z.cpu().numpy())
    return np.vstack(parts)


def evaluate_all(z_train, y_train, z_test, y_test):
    classifiers = [
        ("rf", RandomForestClassifier(**RF_PARAMS)),
        ("nb", GaussianNB()),
        ("knn", KNeighborsClassifier(n_neighbors=5)),
        ("logreg", LogisticRegression(max_iter=500, random_state=SEED)),
    ]
    metrics = {}
    for name, clf in classifiers:
        clf.fit(z_train, y_train)
        proba = clf.predict_proba(z_test)[:, 1]
        pred = clf.predict(z_test)
        metrics[name] = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
            "auc": float(roc_auc_score(y_test, proba)),
        }
    return metrics


def run_one(loss_type, embed_dim, device, data_dir, sweep_root, early_stop_metric, auc_probe):
    tag = f"{loss_type}_dim{embed_dim}"
    model_dir = sweep_root / "models" / tag
    result_path = sweep_root / "results" / f"{tag}.json"

    model_dir.mkdir(parents=True, exist_ok=True)
    (sweep_root / "results").mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 68}")
    print(f"  {tag}  |  loss={loss_type}  embed_dim={embed_dim}  device={device}")
    print(f"  {datetime.now()}")
    print(f"{'=' * 68}")

    X_train, y_train, X_val, y_val, X_test, y_test, meta = load_and_preprocess(
        data_dir, verbose=False
    )
    n_features = meta["n_features"]
    cfg = LOSS_CONFIGS[loss_type].copy()

    if loss_type == "binary":
        result = train_binary_contrastive(
            X_train, y_train, X_val, y_val,
            n_features=n_features,
            embed_dim=embed_dim,
            margin=cfg["margin"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            epochs=cfg["epochs"],
            early_stopping_patience=cfg["patience"],
            early_stop_metric=early_stop_metric,
            auc_probe=auc_probe,
            device=device,
            output_dir=model_dir,
            verbose=True,
        )
    elif loss_type == "triplet":
        result = train_triplet(
            X_train, y_train, X_val, y_val,
            n_features=n_features,
            embed_dim=embed_dim,
            alpha=cfg["alpha"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            epochs=cfg["epochs"],
            early_stopping_patience=cfg["patience"],
            early_stop_metric=early_stop_metric,
            auc_probe=auc_probe,
            warmup_epochs=cfg["warmup_epochs"],
            val_triplets=cfg["val_triplets"],
            log_every=cfg["log_every"],
            device=device,
            output_dir=model_dir,
            verbose=True,
        )
    elif loss_type == "infonce":
        result = train_infonce(
            X_train, y_train, X_val, y_val,
            n_features=n_features,
            embed_dim=embed_dim,
            temperature=cfg["temperature"],
            batch_size=cfg["batch_size"],
            lr=cfg["lr"],
            epochs=cfg["epochs"],
            early_stopping_patience=cfg["patience"],
            early_stop_metric=early_stop_metric,
            auc_probe=auc_probe,
            log_every=cfg["log_every"],
            device=device,
            output_dir=model_dir,
            verbose=True,
        )
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    encoder = result["encoder"]
    z_train = extract_embeddings(encoder, X_train, device)
    z_val = extract_embeddings(encoder, X_val, device)
    z_test = extract_embeddings(encoder, X_test, device)

    np.save(model_dir / "z_train.npy", z_train)
    np.save(model_dir / "z_val.npy", z_val)
    np.save(model_dir / "z_test.npy", z_test)
    np.save(model_dir / "y_train.npy", y_train)
    np.save(model_dir / "y_val.npy", y_val)
    np.save(model_dir / "y_test.npy", y_test)

    metrics_val = evaluate_all(z_train, y_train, z_val, y_val)
    metrics_test = evaluate_all(z_train, y_train, z_test, y_test)

    report = {
        "tag": tag,
        "loss_type": loss_type,
        "embed_dim": embed_dim,
        "config": cfg,
        "early_stop_metric": early_stop_metric,
        "auc_probe": auc_probe if early_stop_metric == "val_auc" else None,
        "best_epoch": result["best_epoch"],
        "best_val_loss": result["best_val_loss"],
        "best_val_auc_probe": result.get("best_val_auc_probe"),
        "data": {
            "n_train": int(meta["n_train"]),
            "n_val": int(meta["n_val"]),
            "n_test": int(meta["n_test"]),
            "n_features": int(meta["n_features"]),
            "positive_rate_train": float(y_train.mean()),
        },
        "metrics_val": metrics_val,
        "metrics_test": metrics_test,
    }
    with open(result_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\n  Val results ({tag}):")
    for clf_name, m in metrics_val.items():
        print(f"    {clf_name:8s}  AUC={m['auc']:.4f}  Recall={m['recall']:.4f}  "
              f"F1={m['f1']:.4f}  Acc={m['accuracy']:.4f}")
    print(f"  Test results ({tag}):")
    for clf_name, m in metrics_test.items():
        print(f"    {clf_name:8s}  AUC={m['auc']:.4f}  Recall={m['recall']:.4f}  "
              f"F1={m['f1']:.4f}  Acc={m['accuracy']:.4f}")
    print(f"  Saved: {model_dir}")
    print(f"  Saved: {result_path}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Embedding Dimension Sweep — single run")
    parser.add_argument("--loss_type", required=True, choices=["binary", "triplet", "infonce"])
    parser.add_argument("--embed_dim", required=True, type=int)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--early_stop_metric", default="val_loss", choices=["val_loss", "val_auc"])
    parser.add_argument("--auc_probe", default="rf", choices=["rf", "logreg"])
    parser.add_argument(
        "--data_dir", type=Path,
        default=BASE_DIR.parent / "Archive (1)" / "Patient_data",
    )
    parser.add_argument(
        "--sweep_root", type=Path,
        default=BASE_DIR / "outputs" / "embed_dim_sweep",
    )
    args = parser.parse_args()

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("ERROR: --device cuda but CUDA not available.")
        sys.exit(1)

    run_one(
        args.loss_type,
        args.embed_dim,
        args.device,
        args.data_dir,
        args.sweep_root,
        args.early_stop_metric,
        args.auc_probe,
    )


if __name__ == "__main__":
    main()
