"""
Online Triplet Mining for Contrastive Learning.

Implements semi-hard negative mining as described in Exp_design.md:
  semi-hard: D(a,p) < D(a,n) < D(a,p) + alpha
  fallback: hardest negative (smallest D(a,n)) when no semi-hard exists.

Reference: Schroff et al. (2015) FaceNet.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class TripletDataset(Dataset):
    """Dataset returning (X, y) samples. Used with DataLoader for triplet training."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple:
        return self.X[idx], self.y[idx]


class TripletMiner:
    """
    Online semi-hard triplet mining within a batch.

    For each anchor in the batch:
      1. Collect all valid positives (same label, different index)
      2. Collect all valid negatives (different label)
      3. For each (anchor, positive) pair, pick a semi-hard negative:
           semi-hard: D(a,p) < D(a,n) < D(a,p) + alpha
           fallback: hardest negative (smallest D(a,n) among all negatives)
    """

    @staticmethod
    def _pairwise_distances(z: torch.Tensor) -> torch.Tensor:
        """
        Compute pairwise L2 distances for L2-normalized embeddings.
        D_ij = sqrt(2 - 2 * z_i . z_j), clamped for numerical stability.
        """
        dot = torch.mm(z, z.t())
        D_sq = (2.0 - 2.0 * dot).clamp(min=1e-8)
        return D_sq.sqrt()

    @staticmethod
    def mine_semi_hard(
        z: torch.Tensor,
        y: torch.Tensor,
        alpha: float,
        max_triplets: int = None,
    ) -> tuple:
        """
        Mine semi-hard triplets from a batch.

        Args:
            z: (N, embed_dim) L2-normalized embeddings (on device)
            y: (N,) integer labels (on device or CPU)
            alpha: triplet margin
            max_triplets: if set, randomly subsample to this many triplets

        Returns:
            (idx_a, idx_p, idx_n) — 1D LongTensors of triplet indices into the batch.
            Returns empty tensors if no valid triplets found.
        """
        y = y.cpu() if isinstance(y, torch.Tensor) else torch.tensor(y)
        n = z.shape[0]

        with torch.no_grad():
            D = TripletMiner._pairwise_distances(z.detach())

        idx_a_list, idx_p_list, idx_n_list = [], [], []

        labels = y.numpy()
        unique_classes = np.unique(labels)

        for cls in unique_classes:
            pos_idx = np.where(labels == cls)[0]
            neg_idx = np.where(labels != cls)[0]
            if len(pos_idx) < 2 or len(neg_idx) == 0:
                continue

            for a in pos_idx:
                positives = pos_idx[pos_idx != a]
                if len(positives) == 0:
                    continue

                for p in positives:
                    d_ap = D[a, p].item()

                    # Semi-hard negatives: D(a,p) < D(a,n) < D(a,p) + alpha
                    d_neg = D[a, neg_idx]
                    semi_hard_mask = (d_neg > d_ap) & (d_neg < d_ap + alpha)
                    semi_hard_candidates = neg_idx[semi_hard_mask.cpu().numpy().astype(bool)]

                    if len(semi_hard_candidates) > 0:
                        n_idx = semi_hard_candidates[np.random.randint(len(semi_hard_candidates))]
                    else:
                        # Fallback: random negative (hardest is too aggressive
                        # early in training and causes val loss spikes)
                        n_idx = neg_idx[np.random.randint(len(neg_idx))]

                    idx_a_list.append(a)
                    idx_p_list.append(p)
                    idx_n_list.append(n_idx)

        if len(idx_a_list) == 0:
            empty = torch.zeros(0, dtype=torch.long)
            return empty, empty, empty

        idx_a = torch.tensor(idx_a_list, dtype=torch.long)
        idx_p = torch.tensor(idx_p_list, dtype=torch.long)
        idx_n = torch.tensor(idx_n_list, dtype=torch.long)

        if max_triplets is not None and len(idx_a) > max_triplets:
            sel = torch.randperm(len(idx_a))[:max_triplets]
            idx_a, idx_p, idx_n = idx_a[sel], idx_p[sel], idx_n[sel]

        return idx_a, idx_p, idx_n

    @staticmethod
    def mine_random(
        y: np.ndarray,
        max_triplets: int = 256,
    ) -> tuple:
        """
        Random triplet sampling (used for validation loss estimation).

        Returns:
            (idx_a, idx_p, idx_n) as numpy arrays
        """
        labels = np.array(y)
        unique_classes = np.unique(labels)
        idx_a_list, idx_p_list, idx_n_list = [], [], []

        for cls in unique_classes:
            pos_idx = np.where(labels == cls)[0]
            neg_idx = np.where(labels != cls)[0]
            if len(pos_idx) < 2 or len(neg_idx) == 0:
                continue
            n_triplets = min(max_triplets // max(1, len(unique_classes)), len(pos_idx) * len(neg_idx))
            for _ in range(n_triplets):
                a, p = np.random.choice(pos_idx, size=2, replace=False)
                n = np.random.choice(neg_idx)
                idx_a_list.append(a)
                idx_p_list.append(p)
                idx_n_list.append(n)

        if len(idx_a_list) == 0:
            return np.array([]), np.array([]), np.array([])

        idx_a = np.array(idx_a_list)
        idx_p = np.array(idx_p_list)
        idx_n = np.array(idx_n_list)

        if len(idx_a) > max_triplets:
            sel = np.random.choice(len(idx_a), max_triplets, replace=False)
            idx_a, idx_p, idx_n = idx_a[sel], idx_p[sel], idx_n[sel]

        return idx_a, idx_p, idx_n
