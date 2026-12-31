"""Improved v2 MLP model: percentile clipping, RobustScaler, wider ReLU network."""

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from .calibration import apply_calibrator, exact_pr_f1_threshold, fit_calibrator
from .evaluate import predict_proba_chunked


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Clip each feature to training [low_pct, high_pct] quantiles (leakage-free).

    Prevents a handful of specular-glint pixels (> 1.0 reflectance) or extreme
    band ratios from distorting scaler statistics and neural network activations.
    """

    def __init__(self, low_pct: float = 0.1, high_pct: float = 99.9) -> None:
        """Store lower and upper quantile limits for clipping."""
        self.low_pct = low_pct
        self.high_pct = high_pct

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "PercentileClipper":
        """Compute per-feature quantile bounds from training data only."""
        arr = np.asarray(X, dtype=np.float32)
        self.low_ = np.percentile(arr, self.low_pct, axis=0).astype(np.float32)
        self.high_ = np.percentile(arr, self.high_pct, axis=0).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Clamp input values into the fitted training quantile bounds."""
        arr = np.asarray(X, dtype=np.float32)
        return np.clip(arr, self.low_, self.high_)


def build_mlp_v2_pipeline(
    hidden_layers: Tuple[int, ...] = (64, 32),
    alpha: float = 1e-3,
    learning_rate_init: float = 1e-3,
    batch_size: int = 1024,
    scaler: str = "robust",
    max_iter: int = 60,
    n_iter_no_change: int = 8,
    random_state: Optional[int] = 42,
) -> Pipeline:
    """Create the improved v2 MLP preprocessing + classifier pipeline.

    Key upgrades over the Lab 02 baseline (`HidSize=2`, `tanh`, `MinMaxScaler`):
      1. `PercentileClipper(0.1, 99.9)` removes extreme glint/ratio outliers.
      2. `RobustScaler` centers by median/IQR so valid reflectance uses full scale.
      3. Two wider `ReLU` layers (`(64, 32)`) replace the 25-param bottleneck.
      4. Stronger L2 weight decay (`alpha=1e-3`), larger batches (`1024`), and
         calmer learning rate (`1e-3`) stabilize gradients across millions of pixels.
    """
    scaler_step = RobustScaler() if scaler == "robust" else StandardScaler()
    return Pipeline([
        ("const", VarianceThreshold(0.0)),
        ("clip", PercentileClipper(0.1, 99.9)),
        ("scale", scaler_step),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            activation="relu",
            solver="adam",
            alpha=alpha,
            batch_size=batch_size,
            learning_rate_init=learning_rate_init,
            max_iter=max_iter,
            early_stopping=True,
            validation_fraction=0.10,
            n_iter_no_change=n_iter_no_change,
            random_state=random_state,
        )),
    ])


def train_mlp_v2(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden_layers: Tuple[int, ...] = (64, 32),
    alpha: float = 1e-3,
    learning_rate_init: float = 1e-3,
    batch_size: int = 1024,
    scaler: str = "robust",
    max_iter: int = 60,
    random_state: int = 42,
) -> Tuple[Pipeline, object, float, float, Dict[str, object]]:
    """Train v2 MLP strictly on train, calibrate and tune thresholds strictly on val.

    Returns (pipeline, calibrator, raw_th, calibrated_th, training_record).
    """
    pipe = build_mlp_v2_pipeline(
        hidden_layers=hidden_layers,
        alpha=alpha,
        learning_rate_init=learning_rate_init,
        batch_size=batch_size,
        scaler=scaler,
        max_iter=max_iter,
        random_state=random_state,
    )
    pipe.fit(X_train, y_train)
    mlp = pipe.named_steps["mlp"]

    # Predict validation probabilities in chunks to keep memory low
    prob_val_raw = predict_proba_chunked(pipe, X_val, chunk_size=100000)
    raw_th = exact_pr_f1_threshold(y_val, prob_val_raw)

    # Fit monotone calibrator (isotonic on large val sets, else Platt) strictly on val
    cal = fit_calibrator(y_val, prob_val_raw)
    prob_val_cal = apply_calibrator(cal, prob_val_raw)
    cal_th = exact_pr_f1_threshold(y_val, prob_val_cal)

    rst: Dict[str, object] = {
        "hidden_layers": list(hidden_layers),
        "alpha": float(alpha),
        "scaler": scaler,
        "n_iter": int(mlp.n_iter_),
        "loss_curve": [float(v) for v in mlp.loss_curve_],
        "raw_th": float(raw_th),
        "cal_th": float(cal_th),
        "train_pos_rate": float(np.mean(y_train == 1)),
    }
    return pipe, cal, raw_th, cal_th, rst
