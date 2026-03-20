"""
Trainers for contrastive losses: Binary Contrastive, Triplet, and InfoNCE.
"""

from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from torch.utils.data import WeightedRandomSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from ..models.encoder import MLPEncoder
from ..models.losses import binary_contrastive_loss, triplet_loss, supervised_contrastive_loss
from ..data.pairs import PairSampler
from ..data.triplets import TripletDataset, TripletMiner


def _validate_early_stop_args(early_stop_metric: str, auc_probe: str):
    if early_stop_metric not in {"val_loss", "val_auc"}:
        raise ValueError(f"early_stop_metric must be one of {{'val_loss','val_auc'}}, got {early_stop_metric}")
    if auc_probe not in {"rf", "logreg"}:
        raise ValueError(f"auc_probe must be one of {{'rf','logreg'}}, got {auc_probe}")


def _fit_probe_and_score_auc(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_val: np.ndarray,
    y_val: np.ndarray,
    auc_probe: str,
    random_state: int = 42,
) -> float:
    if auc_probe == "rf":
        probe = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            min_samples_leaf=2,
            min_samples_split=5,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
    else:  # logreg
        probe = LogisticRegression(max_iter=500, random_state=random_state)

    probe.fit(z_train, y_train)
    val_proba = probe.predict_proba(z_val)[:, 1]
    return float(roc_auc_score(y_val, val_proba))


def train_binary_contrastive(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_features: int,
    embed_dim: int = 32,
    hidden_dims: tuple = (128, 64),
    margin: float = 1.0,
    batch_size: int = 64,
    lr: float = 1e-3,
    epochs: int = 100,
    early_stopping_patience: int = 5,
    early_stop_metric: str = "val_loss",
    auc_probe: str = "rf",
    probe_random_state: int = 42,
    device: str = None,
    output_dir: Path = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Train MLP encoder with Binary Contrastive Loss.

    Returns:
        Dict with 'encoder', 'train_losses', 'val_losses', 'best_epoch', etc.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    _validate_early_stop_args(early_stop_metric, auc_probe)

    encoder = MLPEncoder(
        input_dim=n_features,
        hidden_dims=hidden_dims,
        output_dim=embed_dim,
    ).to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.int64),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_val_auc_probe = -float("inf")
    best_epoch = 0
    best_state = None
    patience_counter = 0
    X_train_t_full = torch.tensor(X_train, dtype=torch.float32, device=device)

    for epoch in range(epochs):
        encoder.train()
        epoch_loss = 0.0
        n_batches = 0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.cpu().numpy()

            y_ij = PairSampler.get_pair_labels(y_batch)
            y_ij_t = torch.tensor(y_ij, device=device)

            z = encoder(X_batch, normalize=True)
            loss = binary_contrastive_loss(z, y_ij_t, margin=margin)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        train_loss = epoch_loss / n_batches
        train_losses.append(train_loss)

        # Validation
        encoder.eval()
        with torch.no_grad():
            X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
            z_val = encoder(X_val_t, normalize=True)
            y_ij_val = PairSampler.get_pair_labels(y_val)
            y_ij_val_t = torch.tensor(y_ij_val, device=device)
            val_loss = binary_contrastive_loss(z_val, y_ij_val_t, margin=margin).item()
        val_losses.append(val_loss)

        val_auc_probe = None
        if early_stop_metric == "val_auc":
            encoder.eval()
            with torch.no_grad():
                z_train_full = encoder(X_train_t_full, normalize=True).cpu().numpy()
                z_val_np = z_val.cpu().numpy()
            val_auc_probe = _fit_probe_and_score_auc(
                z_train_full, y_train, z_val_np, y_val, auc_probe, probe_random_state
            )

        if early_stop_metric == "val_auc":
            improved = val_auc_probe > best_val_auc_probe
        else:
            improved = val_loss < best_val_loss

        if improved:
            best_val_loss = val_loss
            if val_auc_probe is not None:
                best_val_auc_probe = val_auc_probe
            best_epoch = epoch + 1
            best_state = {k: v.cpu().clone() for k, v in encoder.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if verbose and (epoch + 1) % 10 == 0:
            if val_auc_probe is None:
                print(f"Epoch {epoch+1}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")
            else:
                print(
                    f"Epoch {epoch+1}/{epochs}  train_loss={train_loss:.4f}  "
                    f"val_loss={val_loss:.4f}  val_auc_probe={val_auc_probe:.4f} ({auc_probe})"
                )

        if patience_counter >= early_stopping_patience:
            if verbose:
                print(f"Early stopping at epoch {epoch+1}")
            break

    if best_state is not None:
        encoder.load_state_dict(best_state)

    result = {
        "encoder": encoder,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_auc_probe": None if best_val_auc_probe == -float("inf") else float(best_val_auc_probe),
        "early_stop_metric": early_stop_metric,
        "auc_probe": auc_probe if early_stop_metric == "val_auc" else None,
    }

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, output_dir / "encoder_best.pt")

    return result


def train_triplet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_features: int,
    embed_dim: int = 32,
    hidden_dims: tuple = (128, 64),
    alpha: float = 0.3,
    batch_size: int = 64,
    lr: float = 1e-3,
    epochs: int = 100,
    early_stopping_patience: int = 10,
    early_stop_metric: str = "val_loss",
    auc_probe: str = "rf",
    probe_random_state: int = 42,
    warmup_epochs: int = 0,
    max_triplets_per_batch: int = None,
    val_triplets: int = 512,
    log_every: int = 5,
    device: str = None,
    output_dir: Path = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Train MLP encoder with Triplet Loss and online semi-hard negative mining.

    Args:
        warmup_epochs: use random triplets for this many epochs before switching
                       to semi-hard mining (helps avoid early collapse)
        log_every: print progress every N epochs (default 5)
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    _validate_early_stop_args(early_stop_metric, auc_probe)

    encoder = MLPEncoder(
        input_dim=n_features,
        hidden_dims=hidden_dims,
        output_dim=embed_dim,
    ).to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)

    train_dataset = TripletDataset(X_train, y_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    val_idx_a, val_idx_p, val_idx_n = TripletMiner.mine_random(y_val, max_triplets=val_triplets)
    has_val_triplets = len(val_idx_a) > 0

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_val_auc_probe = -float("inf")
    best_epoch = 0
    best_state = None
    patience_counter = 0
    X_train_t_full = torch.tensor(X_train, dtype=torch.float32, device=device)
    X_val_t_full = torch.tensor(X_val, dtype=torch.float32, device=device)

    # Gradual transition from random to semi-hard mining over `ramp_epochs`
    # epochs after warmup, to avoid abrupt val loss spikes.
    ramp_epochs = warmup_epochs  # same duration as warmup

    for epoch in range(epochs):
        encoder.train()
        epoch_loss = 0.0
        n_batches = 0

        if epoch < warmup_epochs:
            semi_hard_ratio = 0.0
            phase = "warmup"
        elif epoch < warmup_epochs + ramp_epochs:
            semi_hard_ratio = (epoch - warmup_epochs + 1) / ramp_epochs
            phase = f"ramp-{semi_hard_ratio:.0%}"
        else:
            semi_hard_ratio = 1.0
            phase = "semi-hard"

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch_np = y_batch.numpy()
            y_batch_dev = y_batch.to(device)

            z = encoder(X_batch, normalize=True)

            target_total = max_triplets_per_batch or 256

            if semi_hard_ratio <= 0.0:
                ia, ip, in_ = TripletMiner.mine_random(y_batch_np, max_triplets=target_total)
                if len(ia) == 0:
                    continue
                idx_a = torch.tensor(ia, dtype=torch.long)
                idx_p = torch.tensor(ip, dtype=torch.long)
                idx_n = torch.tensor(in_, dtype=torch.long)
            elif semi_hard_ratio >= 1.0:
                idx_a, idx_p, idx_n = TripletMiner.mine_semi_hard(
                    z, y_batch_dev, alpha=alpha, max_triplets=max_triplets_per_batch
                )
                if len(idx_a) == 0:
                    continue
            else:
                n_sh = max(1, int(target_total * semi_hard_ratio))
                n_rand = target_total - n_sh
                sh_a, sh_p, sh_n = TripletMiner.mine_semi_hard(
                    z, y_batch_dev, alpha=alpha, max_triplets=n_sh
                )
                ra, rp, rn = TripletMiner.mine_random(y_batch_np, max_triplets=n_rand)
                if len(sh_a) == 0 and len(ra) == 0:
                    continue
                parts_a, parts_p, parts_n = [], [], []
                if len(sh_a) > 0:
                    parts_a.append(sh_a); parts_p.append(sh_p); parts_n.append(sh_n)
                if len(ra) > 0:
                    parts_a.append(torch.tensor(ra, dtype=torch.long))
                    parts_p.append(torch.tensor(rp, dtype=torch.long))
                    parts_n.append(torch.tensor(rn, dtype=torch.long))
                idx_a = torch.cat(parts_a)
                idx_p = torch.cat(parts_p)
                idx_n = torch.cat(parts_n)

            loss = triplet_loss(z[idx_a], z[idx_p], z[idx_n], alpha=alpha)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        if n_batches == 0:
            train_loss = 0.0
        else:
            train_loss = epoch_loss / n_batches
        train_losses.append(train_loss)

        encoder.eval()
        if has_val_triplets:
            with torch.no_grad():
                z_val = encoder(X_val_t_full, normalize=True)
                ta = torch.tensor(val_idx_a, dtype=torch.long)
                tp = torch.tensor(val_idx_p, dtype=torch.long)
                tn = torch.tensor(val_idx_n, dtype=torch.long)
                val_loss = triplet_loss(
                    z_val[ta], z_val[tp], z_val[tn], alpha=alpha
                ).item()
        else:
            with torch.no_grad():
                z_val = encoder(X_val_t_full, normalize=True)
            val_loss = train_loss
        val_losses.append(val_loss)

        val_auc_probe = None
        if early_stop_metric == "val_auc":
            with torch.no_grad():
                z_train_full = encoder(X_train_t_full, normalize=True).cpu().numpy()
                z_val_np = z_val.cpu().numpy()
            val_auc_probe = _fit_probe_and_score_auc(
                z_train_full, y_train, z_val_np, y_val, auc_probe, probe_random_state
            )

        if early_stop_metric == "val_auc":
            improved = val_auc_probe > best_val_auc_probe
        else:
            improved = val_loss < best_val_loss

        if improved:
            best_val_loss = val_loss
            if val_auc_probe is not None:
                best_val_auc_probe = val_auc_probe
            best_epoch = epoch + 1
            best_state = {k: v.cpu().clone() for k, v in encoder.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if verbose and (epoch + 1) % log_every == 0:
            if val_auc_probe is None:
                print(
                    f"Epoch {epoch+1}/{epochs}  train_loss={train_loss:.4f}  "
                    f"val_loss={val_loss:.4f}  [{phase}]"
                )
            else:
                print(
                    f"Epoch {epoch+1}/{epochs}  train_loss={train_loss:.4f}  "
                    f"val_loss={val_loss:.4f}  val_auc_probe={val_auc_probe:.4f} ({auc_probe})  [{phase}]"
                )

        if patience_counter >= early_stopping_patience:
            if verbose:
                print(f"Early stopping at epoch {epoch+1}")
            break

    if best_state is not None:
        encoder.load_state_dict(best_state)

    result = {
        "encoder": encoder,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_auc_probe": None if best_val_auc_probe == -float("inf") else float(best_val_auc_probe),
        "early_stop_metric": early_stop_metric,
        "auc_probe": auc_probe if early_stop_metric == "val_auc" else None,
    }

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, output_dir / "encoder_best.pt")

    return result  # end train_triplet


# =========================================================================
# InfoNCE / Supervised Contrastive Loss trainer
# =========================================================================

def train_infonce(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    n_features: int,
    embed_dim: int = 32,
    hidden_dims: tuple = (128, 64),
    temperature: float = 0.1,
    batch_size: int = 128,
    lr: float = 1e-3,
    epochs: int = 100,
    early_stopping_patience: int = 10,
    early_stop_metric: str = "val_loss",
    auc_probe: str = "rf",
    probe_random_state: int = 42,
    log_every: int = 5,
    device: str = None,
    output_dir: Path = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Train MLP encoder with Supervised Contrastive / InfoNCE Loss.

    InfoNCE leverages all positives and negatives in the batch (no mining needed).
    Larger batch sizes provide more negatives per anchor.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    _validate_early_stop_args(early_stop_metric, auc_probe)

    encoder = MLPEncoder(
        input_dim=n_features,
        hidden_dims=hidden_dims,
        output_dim=embed_dim,
    ).to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=lr)

    y_train_t = torch.tensor(y_train, dtype=torch.int64)
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        y_train_t,
    )
    # Balanced sampling so each batch has ~50/50 class ratio.
    # This avoids the "too many positives" problem that flattens SupCon gradients.
    class_counts = torch.bincount(y_train_t)
    sample_weights = 1.0 / class_counts[y_train_t].float()
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_dataset), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, drop_last=True)

    train_losses = []
    val_losses = []
    best_val_loss = float("inf")
    best_val_auc_probe = -float("inf")
    best_epoch = 0
    best_state = None
    patience_counter = 0
    X_train_t_full = torch.tensor(X_train, dtype=torch.float32, device=device)

    for epoch in range(epochs):
        encoder.train()
        epoch_loss = 0.0
        n_batches = 0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            z = encoder(X_batch, normalize=True)
            loss = supervised_contrastive_loss(z, y_batch, temperature=temperature)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        if n_batches == 0:
            train_loss = 0.0
        else:
            train_loss = epoch_loss / n_batches
        train_losses.append(train_loss)

        encoder.eval()
        with torch.no_grad():
            X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
            y_val_t = torch.tensor(y_val, dtype=torch.int64, device=device)
            z_val = encoder(X_val_t, normalize=True)
            val_loss = supervised_contrastive_loss(z_val, y_val_t, temperature=temperature).item()
        val_losses.append(val_loss)

        val_auc_probe = None
        if early_stop_metric == "val_auc":
            with torch.no_grad():
                z_train_full = encoder(X_train_t_full, normalize=True).cpu().numpy()
                z_val_np = z_val.cpu().numpy()
            val_auc_probe = _fit_probe_and_score_auc(
                z_train_full, y_train, z_val_np, y_val, auc_probe, probe_random_state
            )

        if early_stop_metric == "val_auc":
            improved = val_auc_probe > best_val_auc_probe
        else:
            improved = val_loss < best_val_loss

        if improved:
            best_val_loss = val_loss
            if val_auc_probe is not None:
                best_val_auc_probe = val_auc_probe
            best_epoch = epoch + 1
            best_state = {k: v.cpu().clone() for k, v in encoder.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if verbose and (epoch + 1) % log_every == 0:
            if val_auc_probe is None:
                print(f"Epoch {epoch+1}/{epochs}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")
            else:
                print(
                    f"Epoch {epoch+1}/{epochs}  train_loss={train_loss:.4f}  "
                    f"val_loss={val_loss:.4f}  val_auc_probe={val_auc_probe:.4f} ({auc_probe})"
                )

        if patience_counter >= early_stopping_patience:
            if verbose:
                print(f"Early stopping at epoch {epoch+1}")
            break

    if best_state is not None:
        encoder.load_state_dict(best_state)

    result = {
        "encoder": encoder,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_auc_probe": None if best_val_auc_probe == -float("inf") else float(best_val_auc_probe),
        "early_stop_metric": early_stop_metric,
        "auc_probe": auc_probe if early_stop_metric == "val_auc" else None,
    }

    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, output_dir / "encoder_best.pt")

    return result  # end train_infonce
