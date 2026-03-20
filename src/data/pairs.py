"""
Pair sampler for contrastive learning.

Samples batches and provides pair indices for Binary Contrastive Loss.
y_ij = 1 if y_i == y_j (positive pair), 0 otherwise (negative pair).
"""

import numpy as np
from torch.utils.data import Dataset


class MSContrastiveDataset(Dataset):
    """Dataset that returns (X, y) for indexing. Used with PairSampler."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple:
        return self.X[idx], self.y[idx]


class PairSampler:
    """
    Samples batches and computes pair-wise labels for Binary Contrastive Loss.

    For a batch of indices, builds y_ij matrix:
    - y_ij = 1 if y_i == y_j (same class, positive pair)
    - y_ij = 0 if y_i != y_j (different class, negative pair)
    """

    @staticmethod
    def get_pair_labels(y_batch: np.ndarray) -> np.ndarray:
        """
        Compute pair labels for all pairs in batch.

        Args:
            y_batch: (batch_size,) labels

        Returns:
            (batch_size, batch_size) matrix where entry (i,j) = 1 if y_i==y_j else 0
        """
        n = len(y_batch)
        y_ij = (y_batch[:, None] == y_batch[None, :]).astype(np.float32)
        return y_ij

    @staticmethod
    def sample_pairs_for_loss(
        y_ij: np.ndarray,
        max_pairs: int = None,
        balance: bool = True,
    ) -> tuple:
        """
        Optionally subsample pairs to control O(n^2) cost.

        Args:
            y_ij: (n, n) pair label matrix
            max_pairs: if set, randomly sample up to max_pairs (half pos, half neg if balance)
            balance: if True and max_pairs set, sample equal pos/neg

        Returns:
            (i_indices, j_indices, labels) for selected pairs
        """
        n = y_ij.shape[0]
        i_idx, j_idx = np.triu_indices(n, k=1)  # upper triangle, exclude diagonal
        labels = y_ij[i_idx, j_idx]

        if max_pairs is None:
            return i_idx, j_idx, labels

        pos_mask = labels == 1
        neg_mask = labels == 0
        n_pos = pos_mask.sum()
        n_neg = neg_mask.sum()

        if balance and n_pos > 0 and n_neg > 0:
            n_per_class = min(max_pairs // 2, int(n_pos), int(n_neg))
            pos_sel = np.random.choice(np.where(pos_mask)[0], size=n_per_class, replace=False)
            neg_sel = np.random.choice(np.where(neg_mask)[0], size=n_per_class, replace=False)
            sel = np.concatenate([pos_sel, neg_sel])
        else:
            sel = np.random.choice(len(labels), size=min(max_pairs, len(labels)), replace=False)

        return i_idx[sel], j_idx[sel], labels[sel]
