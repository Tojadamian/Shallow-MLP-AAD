"""Shared MLP helpers: pipeline builder, hidden-size rule, threshold, and splits."""

from typing import Optional, Tuple

import numpy as np
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler


def build_mlp_pipeline(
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


def hidden_size_from_variance(
    pipe: Pipeline,
    X: np.ndarray,
    energy_th: float = 0.9,
) -> int:
    """Number of hidden neurons needed to explain `energy_th` of squared-eigenvalue energy."""
    # Forward pass for hidden activations H = tanh(Z * W1 + b1) on preprocessed inputs Z
    mlp = pipe.named_steps["mlp"]
    Z = pipe[:-1].transform(X)                                # preprocessed inputs
    H = np.tanh(Z @ mlp.coefs_[0] + mlp.intercepts_[0])       # hidden-layer outputs (N x HS0)
    Hc = H - H.mean(axis=0)                                   # center hidden outputs
    M = (Hc.T @ Hc) / H.shape[0]                              # hidden covariance matrix (HS0 x HS0)
    # Sort squared eigenvalues descending and keep smallest size explaining > energy_th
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
    # Sweep candidate thresholds {delta, 2*delta, ..., 1} and pick highest F1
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
    # Fall back to 0.5 when no threshold produces a positive prediction
    if np.all(np.isnan(f1)):
        return 0.5
    return float(ths[np.nanargmax(f1)])


def three_way_split(
    y: np.ndarray,
    train_rate: float = 70.0,
    val_rate: float = 15.0,
    test_rate: float = 15.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified train / validation / test index split with no overlap."""
    idx = np.arange(len(y))
    total = float(train_rate + val_rate + test_rate)
    tr_idx, rest_idx = train_test_split(
        idx,
        test_size=(val_rate + test_rate) / total,
        stratify=y,
        random_state=seed,
    )
    val_rel = val_rate / (val_rate + test_rate)
    va_idx, te_idx = train_test_split(
        rest_idx,
        test_size=1.0 - val_rel,
        stratify=y[rest_idx],
        random_state=seed,
    )
    return tr_idx, va_idx, te_idx
