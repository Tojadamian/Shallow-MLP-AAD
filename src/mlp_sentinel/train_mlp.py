"""
train_mlp.py

Python port of TrainMLP.m from Lab02-(MLPsentinel).pdf (slides 10-12).
Trains a two-class MLP (one tanh hidden layer + logistic output) and selects
the decision threshold that maximizes the F1 score.

NOTE — Fixes relative to the original slide screenshots:
  1. Slide 11 defines `best_f1_threshold`, while slide 12 called
     `_best_f1_threshold` (NameError). We use `best_f1_threshold` consistently.
  2. Slide 10 docstring mentions "98 %" variance energy, while slides 8, 11,
     and 12 all use `energy_th = 0.9` (90 %). We keep 0.9 and fix the docstring.

Hidden layer size selection (when hid_size < 2):
  1) Train a network with an oversized hidden layer (10 neurons).
  2) Build the covariance matrix of hidden-layer outputs and keep the smallest
     number of neurons (minimum 2) that explains > 90 % of the squared
     eigenvalue energy.
  3) Retrain a network with that hidden size.

Patterns must be stored in ROWS: X has shape (n_samples, n_features).
"""

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler


def _build_pipeline(
    hid_size: int,
    use_val: bool,
    val_fraction: float,
    random_state: Optional[int],
) -> Pipeline:
    """Create preprocessing + single-hidden-layer MLP pipeline."""
    return Pipeline([
        ("const", VarianceThreshold(0.0)),                    # remove constant features
        ("scale", MinMaxScaler(feature_range=(-1, 1))),       # map each feature to [-1, 1]
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(int(hid_size),),
            activation="tanh",                                # tanh hidden layer
            solver="adam",
            max_iter=1000,
            early_stopping=use_val,                           # stop when val score stops improving
            validation_fraction=val_fraction,
            n_iter_no_change=20,
            learning_rate_init=0.01,
            random_state=random_state,
        )),
    ])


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
    pipe = _build_pipeline(hid_size, use_val, val_fraction, random_state)
    pipe.fit(X[trainval_idx], y[trainval_idx])
    return pipe, trainval_idx, test_idx


def _hidden_size_from_variance(
    pipe: Pipeline,
    X: np.ndarray,
    energy_th: float = 0.9,
) -> int:
    """Number of hidden neurons needed to explain `energy_th` of squared-eigenvalue energy."""
    mlp = pipe.named_steps["mlp"]
    Z = pipe[:-1].transform(X)                                # preprocessed inputs
    H = np.tanh(Z @ mlp.coefs_[0] + mlp.intercepts_[0])       # hidden-layer outputs (N x HS0)
    Hc = H - H.mean(axis=0)                                   # remove the mean
    M = (Hc.T @ Hc) / H.shape[0]                              # covariance of hidden outputs
    lam2 = np.sort(np.abs(np.linalg.eigvalsh(M)) ** 2)[::-1]  # squared eigenvalues, descending
    denom = np.sum(lam2)
    if denom == 0:
        return 2
    Q = np.cumsum(lam2) / denom                               # cumulative energy ratio
    above = np.nonzero(Q > energy_th)[0]
    idx = int(above[0]) + 1 if above.size else len(lam2)
    return max(idx, 2)


def best_f1_threshold(
    y: np.ndarray,
    prob: np.ndarray,
    delta: float = 0.1,
) -> float:
    """Threshold in {delta, 2*delta, ..., 1} on output probabilities that maximizes F1."""
    y = np.asarray(y).ravel().astype(int)
    prob = np.asarray(prob).ravel().astype(float)
    ths = np.arange(1, int(round(1.0 / delta)) + 1) * delta
    f1 = np.full(len(ths), np.nan)
    for k, th in enumerate(ths):
        pred = prob > th
        tp = np.float64(np.sum(pred & (y == 1)))
        fp = np.float64(np.sum(pred & (y == 0)))
        fn = np.float64(np.sum(~pred & (y == 1)))
        with np.errstate(divide="ignore", invalid="ignore"):
            p = tp / (tp + fp)
            r = tp / (tp + fn)
            f1[k] = 2.0 * p * r / (p + r)
    if np.all(np.isnan(f1)):
        return 0.5
    return float(ths[np.nanargmax(f1)])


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

    if hid_size < 2:
        # Initial training with an oversized hidden layer (10 neurons)
        net0, _, _ = _train_net(X, y, 10, train_rate, val_rate, test_rate, random_state)
        hid_size = _hidden_size_from_variance(net0, X, energy_th=energy_th)

    # Retrain with the selected hidden size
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
    """Leakage-free MLP training.

    - Scaler and VarianceThreshold fit only on X_train.
    - Double-training hidden size selection uses only X_train.
    - Early stopping uses an internal split of X_train (so X_val remains clean
      for threshold tuning, and the test set is never touched).
    - Decision threshold is tuned strictly on (X_val, y_val).
    """
    X_tr = np.asarray(X_train, dtype=np.float32)
    y_tr = np.asarray(y_train).ravel().astype(int)
    X_va = np.asarray(X_val, dtype=np.float32)
    y_va = np.asarray(y_val).ravel().astype(int)

    if hid_size < 2:
        net0 = _build_pipeline(10, use_val=True, val_fraction=0.15, random_state=random_state)
        net0.fit(X_tr, y_tr)
        hid_size = _hidden_size_from_variance(net0, X_tr, energy_th=energy_th)

    net = _build_pipeline(hid_size, use_val=True, val_fraction=0.15, random_state=random_state)
    net.fit(X_tr, y_tr)
    mlp = net.named_steps["mlp"]

    prob_val = net.predict_proba(X_va)[:, 1]
    th = best_f1_threshold(y_va, prob_val, delta=delta)

    rst: Dict[str, object] = {
        "hid_size": int(hid_size),
        "loss_curve": list(mlp.loss_curve_),
        "validation_scores": list(getattr(mlp, "validation_scores_", [])),
        "n_iter": int(mlp.n_iter_),
    }
    return net, rst, th
