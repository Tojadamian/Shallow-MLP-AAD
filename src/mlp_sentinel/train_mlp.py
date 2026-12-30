"""
train_mlp.py

Python port of TrainMLP.m from Lab02-(MLPsentinel).pdf (slides 10-12),
plus a leakage-free training variant (`train_mlp_clean`).

Patterns must be stored in ROWS: X has shape (n_samples, n_features).
"""

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .mlp_utils import (
    best_f1_threshold,
    build_mlp_pipeline as _build_pipeline,
    hidden_size_from_variance as _hidden_size_from_variance,
)

__all__ = [
    "_build_pipeline",
    "_hidden_size_from_variance",
    "_train_net",
    "best_f1_threshold",
    "train_mlp",
    "train_mlp_clean",
]


def _train_net(
    X: np.ndarray,
    y: np.ndarray,
    hid_size: int,
    train_rate: float,
    val_rate: float,
    test_rate: float,
    random_state: Optional[int],
) -> Tuple[Pipeline, np.ndarray, np.ndarray]:
    """PDF baseline training: test subset held out; validation used inside early stopping."""
    # Hold out stratified test indices; validation is carved from trainval inside MLPClassifier
    n = len(y)
    idx = np.arange(n)
    total = float(train_rate + val_rate + test_rate)

    if test_rate > 0:
        trainval_idx, test_idx = train_test_split(
            idx,
            test_size=test_rate / total,
            stratify=y,
            random_state=random_state,
        )
    else:
        trainval_idx, test_idx = idx, np.array([], dtype=int)

    use_val = val_rate > 0
    val_fraction = val_rate / float(train_rate + val_rate) if use_val else 0.1
    # PDF baseline: MinMaxScaler fits on train+val (MATLAB patternnet fits on all samples)
    pipe = _build_pipeline(hid_size, use_val, val_fraction, random_state)
    pipe.fit(X[trainval_idx], y[trainval_idx])
    return pipe, trainval_idx, test_idx


def train_mlp(
    predictors: np.ndarray,
    outputs: np.ndarray,
    train_rate: float = 70,
    val_rate: float = 15,
    test_rate: float = 15,
    hid_size: int = 0,
    random_state: Optional[int] = None,
    energy_th: float = 0.9,
    delta: float = 0.1,
) -> Tuple[Pipeline, Dict[str, object], float]:
    """Train a two-class MLP (PDF baseline) and compute the F1-optimal threshold."""
    X = np.asarray(predictors, dtype=np.float32)
    y = np.asarray(outputs).ravel().astype(int)

    # Step 1 (double training): train a 10-neuron net and prune by hidden-output covariance
    if hid_size < 2:
        net0, _, _ = _train_net(X, y, 10, train_rate, val_rate, test_rate, random_state)
        hid_size = _hidden_size_from_variance(net0, X, energy_th=energy_th)

    # Step 2: retrain the final single-hidden-layer MLP with the chosen width
    net, trainval_idx, test_idx = _train_net(
        X, y, hid_size, train_rate, val_rate, test_rate, random_state
    )
    mlp = net.named_steps["mlp"]
    rst: Dict[str, object] = {
        "hid_size": int(hid_size),
        "loss_curve": list(mlp.loss_curve_),
        "validation_scores": list(getattr(mlp, "validation_scores_", [])),
        "n_iter": int(mlp.n_iter_),
        "trainval_idx": trainval_idx,
        "test_idx": test_idx,
    }

    # Threshold maximizing F1 (computed on all data, matching MATLAB TrainMLP.m)
    prob = net.predict_proba(X)[:, 1]
    th = best_f1_threshold(y, prob, delta=delta)
    return net, rst, th


def train_mlp_clean(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hid_size: int = 0,
    random_state: Optional[int] = None,
    energy_th: float = 0.9,
    delta: float = 0.1,
) -> Tuple[Pipeline, Dict[str, object], float]:
    """Leakage-free MLP training (fits only on train; tunes threshold on val)."""
    X_tr = np.asarray(X_train, dtype=np.float32)
    y_tr = np.asarray(y_train).ravel().astype(int)
    X_va = np.asarray(X_val, dtype=np.float32)
    y_va = np.asarray(y_val).ravel().astype(int)

    # Double training using X_train only (no leakage from validation or test splits)
    if hid_size < 2:
        net0 = _build_pipeline(10, use_val=True, val_fraction=0.15, random_state=random_state)
        net0.fit(X_tr, y_tr)
        hid_size = _hidden_size_from_variance(net0, X_tr, energy_th=energy_th)

    # Clean mode: MinMaxScaler fits strictly on X_train (matches MATLAB clean_mode=true)
    net = _build_pipeline(hid_size, use_val=True, val_fraction=0.15, random_state=random_state)
    net.fit(X_tr, y_tr)
    mlp = net.named_steps["mlp"]

    # Tune binary F1 threshold strictly on held-out validation probabilities
    prob_val = net.predict_proba(X_va)[:, 1]
    th = best_f1_threshold(y_va, prob_val, delta=delta)

    rst: Dict[str, object] = {
        "hid_size": int(hid_size),
        "loss_curve": list(mlp.loss_curve_),
        "validation_scores": list(getattr(mlp, "validation_scores_", [])),
        "n_iter": int(mlp.n_iter_),
    }
    return net, rst, th
