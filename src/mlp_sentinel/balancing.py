"""Class-balancing strategies for imbalanced Sentinel-2 pixel datasets."""

from typing import Tuple

import numpy as np
from sklearn.neighbors import NearestNeighbors


def undersample_balanced(
    X: np.ndarray,
    y: np.ndarray,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Randomly undersample the majority class (0) to match the minority class (1).

    Returns (X_bal, y_bal, selected_indices).
    """
    # Separate positive (plastic) and negative (background) sample indices
    rng = np.random.default_rng(random_state)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Both classes must be present before undersampling.")

    # Randomly downsample the larger class without replacement to reach a 50/50 split
    if len(neg_idx) > len(pos_idx):
        neg_keep = rng.choice(neg_idx, size=len(pos_idx), replace=False)
        pos_keep = pos_idx
    else:
        pos_keep = rng.choice(pos_idx, size=len(neg_idx), replace=False)
        neg_keep = neg_idx

    # Merge both classes and shuffle row order
    bal_idx = np.concatenate([pos_keep, neg_keep])
    rng.shuffle(bal_idx)
    return X[bal_idx], y[bal_idx], bal_idx


def _smote_oversample(
    X_min: np.ndarray,
    n_to_add: int,
    rng: np.random.Generator,
    n_neighbors: int = 5,
) -> np.ndarray:
    """Pure-NumPy SMOTE using scikit-learn NearestNeighbors (no extra package)."""
    if n_to_add <= 0:
        return np.empty((0, X_min.shape[1]), dtype=X_min.dtype)

    k = min(n_neighbors, len(X_min) - 1)
    if k < 1:
        # Degenerate case: fall back to replication when only one minority sample exists
        pick = rng.integers(0, len(X_min), size=n_to_add)
        return X_min[pick].copy()

    # Find k nearest minority neighbors for every minority point (skip self at col 0)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(X_min)
    neigh_idx = nn.kneighbors(X_min, return_distance=False)[:, 1:]

    # Interpolate synthetic points linearly along segments between pairs of neighbors
    base_idx = rng.integers(0, len(X_min), size=n_to_add)
    nbr_pos = rng.integers(0, k, size=n_to_add)
    nbr_idx = neigh_idx[base_idx, nbr_pos]
    lam = rng.random(n_to_add)[:, None].astype(X_min.dtype)

    synth = X_min[base_idx] + lam * (X_min[nbr_idx] - X_min[base_idx])
    return synth


def hybrid_balance(
    X: np.ndarray,
    y: np.ndarray,
    k: int = 3,
    method: str = "smote",
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Optional hybrid balancing from Lab 02 Slide 16.

    1) Downsample majority class (0) to at most k * n_minority samples.
    2) Oversample minority class (1) up to full 50/50 balance using either
       SMOTE ('smote') or random replication ('replicate').
    """
    if k < 1:
        raise ValueError("k must be >= 1.")
    if method not in ("smote", "replicate"):
        raise ValueError(f"Unknown oversampling method: {method}")

    rng = np.random.default_rng(random_state)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Both classes must be present before balancing.")

    # Step 1: cap majority count at k * n_minority (keeps more hard negatives than 50/50)
    target_neg = min(len(neg_idx), k * len(pos_idx))
    neg_keep = rng.choice(neg_idx, size=target_neg, replace=False)

    X_neg = X[neg_keep]
    X_pos = X[pos_idx]
    n_to_add = target_neg - len(pos_idx)

    # Step 2: grow minority class up to target_neg using SMOTE or random duplication
    if n_to_add > 0:
        if method == "smote":
            X_syn = _smote_oversample(X_pos, n_to_add, rng)
        else:
            pick = rng.integers(0, len(X_pos), size=n_to_add)
            X_syn = X_pos[pick].copy()
        X_pos_full = np.vstack([X_pos, X_syn])
    else:
        X_pos_full = X_pos

    X_out = np.vstack([X_neg, X_pos_full])
    y_out = np.concatenate([
        np.zeros(len(X_neg), dtype=y.dtype),
        np.ones(len(X_pos_full), dtype=y.dtype),
    ])
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]
