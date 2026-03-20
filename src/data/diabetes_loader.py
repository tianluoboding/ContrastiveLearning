"""
Load and preprocess BRFSS diabetes tabular CSV data.

Expected schema:
  - label column: Diabetes_binary
  - all remaining columns are numeric features
"""

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_diabetes(
    csv_path: Path,
    label_col: str = "Diabetes_binary",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Load diabetes CSV, preprocess, and return stratified train/val/test splits.

    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test, meta
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Data file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if label_col not in df.columns:
        raise ValueError(f"Missing label column: {label_col}")

    y = pd.to_numeric(df[label_col], errors="coerce").astype(np.int64).values
    X_df = df.drop(columns=[label_col]).copy()

    # Ensure numeric and fill any unexpected NaN with column medians.
    for c in X_df.columns:
        X_df[c] = pd.to_numeric(X_df[c], errors="coerce")
    X_df = X_df.fillna(X_df.median(numeric_only=True))
    X_df = X_df.fillna(0)

    X = X_df.values.astype(np.float32)

    if verbose:
        print(f"Loaded diabetes data: n={len(y)}, d={X.shape[1]}")
        print(f"Positive rate: {y.mean():.2%}")

    # Stratified split: (train+val)/test then train/val
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_ratio, stratify=y, random_state=random_state
    )
    val_size = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, stratify=y_temp, random_state=random_state
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    meta = {
        "n_features": int(X.shape[1]),
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "n_test": int(len(y_test)),
        "scaler": scaler,
        "feature_names": list(X_df.columns),
    }

    if verbose:
        print(f"Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")
        print(f"Positive rate train: {y_train.mean():.2%}")

    return X_train, y_train, X_val, y_val, X_test, y_test, meta
