"""
Load and preprocess MS patient data from Archive Excel.

Aligns with exp1_clean preprocessing: filter columns, encode binary/categorical,
fill missing, StandardScaler normalization. Train/val/test 70/15/15 stratified.
"""

from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Columns to drop (same as exp1_clean)
COLUMNS_TO_DROP = [
    "id",
    "BMI",
    "ETHNICITY_DESC",
    "NfLValue",
    "HighNfL Binary",
    "RelapseInYearBeforeFVBinary",
    "RelapseInThe3YearsBeforeFVBinary",
    "Future Relapse Binary",  # This is the label, extracted separately
    "Number of Future Relapses 1monthto3years",
    "Number of Future Relapses 1yrto3yrs",
]

# Binary columns: need encoding if Y/N or F/M
BINARY_COLUMNS = ["SEX", "SMOKING_EVER", "TreatmentBeforeFV", "Treatment with Injectable Med"]

# Categorical for one-hot
CATEGORICAL_COLUMNS = [
    "RACE_DESC",
    "FAMILY_MS",
    "DISEASE_CATEGORY_DESC_FV",
    "NewT2lesionYearBeforeFV",
    "NewGadLesionYearBeforeFV",
]

# Continuous/ordinal for normalization
CONTINUOUS_COLUMNS = [
    "AgeatFV",
    "DiseasedurationatFV",
    "EDSS_FV",
    "PYRAMIDAL_FUNCTION",
    "CEREBELLAR_FUNCTION",
    "BRAINSTEM_FUNCTION",
    "SENSORY_FUNCTION",
    "BOWEL_BLADDER_FUNCTION",
    "VISUAL_FUNCTION",
    "MENTAL_FUNCTION",
    "TotalnumberofrelapsesbeforeFV",
    "Numberofrelapsesinthe3yearsbeforeFV",
    "Numberofrelapsesinthe1yearbeforeFV",
    "timeSinceLastAttack",
]


def _encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Encode binary columns: SEX F/M, others Y/N. Skip if already 0/1."""
    out = df.copy()
    for col in BINARY_COLUMNS:
        if col not in out.columns:
            continue
        vals = out[col].dropna().unique()
        if set(np.ravel(vals).astype(str)) <= {"0", "1", "0.0", "1.0"}:
            out[col] = pd.to_numeric(out[col], errors="coerce").fillna(0).astype(int)
            continue
        if col == "SEX":
            out[col] = out[col].map({"M": 1, "F": 0}).fillna(0).astype(int)
        else:
            out[col] = out[col].map({"Y": 1, "N": 0}).fillna(0).astype(int)
    return out


def _encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode categorical columns."""
    out = df.copy()
    for col in CATEGORICAL_COLUMNS:
        if col not in out.columns:
            continue
        dummies = pd.get_dummies(out[col], prefix=col, drop_first=False)
        out = pd.concat([out.drop(col, axis=1), dummies], axis=1)
    return out


def _convert_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Convert function score columns to numeric, handle 'X' and missing."""
    for col in [
        "PYRAMIDAL_FUNCTION", "CEREBELLAR_FUNCTION", "BRAINSTEM_FUNCTION",
        "SENSORY_FUNCTION", "BOWEL_BLADDER_FUNCTION", "VISUAL_FUNCTION", "MENTAL_FUNCTION",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].replace("X", np.nan), errors="coerce")
    return df


def load_and_preprocess(
    data_dir: Path,
    excel_name: str = "De-identified ARR Dataset - new.xlsx",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Load Excel, preprocess, and return train/val/test splits.

    Returns:
        X_train, y_train, X_val, y_val, X_test, y_test, meta
    """
    excel_path = Path(data_dir) / excel_name
    if not excel_path.exists():
        raise FileNotFoundError(f"Data file not found: {excel_path}")

    df = pd.read_excel(excel_path)
    if verbose:
        print(f"Loaded {df.shape[0]} samples, {df.shape[1]} columns")

    # Extract labels
    if "Future Relapse Binary" not in df.columns:
        raise ValueError("Column 'Future Relapse Binary' not found")
    y = df["Future Relapse Binary"].values.astype(np.int64)

    # Drop unused columns
    to_drop = [c for c in COLUMNS_TO_DROP if c in df.columns]
    df = df.drop(columns=to_drop, errors="ignore")

    # Convert function scores to numeric
    df = _convert_numeric(df)

    # Fill missing: median for continuous, 0 for others
    for col in CONTINUOUS_COLUMNS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Encode binary
    df = _encode_binary(df)

    # One-hot categorical
    df = _encode_categorical(df)

    # Ensure all numeric
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0)

    X = df.values.astype(np.float32)
    n_features = X.shape[1]

    if verbose:
        print(f"Preprocessed X shape: {X.shape}, y shape: {y.shape}")

    # Stratified split: first train+val vs test, then train vs val
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_ratio, stratify=y, random_state=random_state
    )
    val_size = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, stratify=y_temp, random_state=random_state
    )

    # Normalize with StandardScaler (fit on train only)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    meta = {
        "n_features": n_features,
        "n_train": len(y_train),
        "n_val": len(y_val),
        "n_test": len(y_test),
        "scaler": scaler,
        "feature_names": list(df.columns),
    }

    if verbose:
        print(f"Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}")
        print(f"Positive rate train: {y_train.mean():.2%}")

    return X_train, y_train, X_val, y_val, X_test, y_test, meta
