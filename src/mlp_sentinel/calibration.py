"""Probability calibration, prior-shift adjustment, PR thresholding, and morphology."""

from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, label as cc_label
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve


def exact_pr_f1_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Find the exact probability threshold maximizing F1 on the validation PR curve."""
    y = np.asarray(y_true).ravel().astype(int)
    p = np.asarray(prob).ravel().astype(np.float64)
    if len(np.unique(y)) < 2:
        return 0.5

    prec, rec, ths = precision_recall_curve(y, p)
    # precision_recall_curve uses (p >= th), while our evaluators use strict (p > th)
    prec, rec = prec[:-1], rec[:-1]
    denom = prec + rec
    f1 = np.where(denom > 0, 2.0 * prec * rec / np.maximum(denom, 1e-12), 0.0)
    if len(ths) == 0 or np.all(f1 == 0):
        return 0.5
    best_i = int(np.argmax(f1))
    # Use the midpoint below ths[best_i] so strict '>' keeps tied isotonic bins
    if best_i > 0:
        return float(0.5 * (ths[best_i - 1] + ths[best_i]))
    return float(0.5 * ths[0])


def _safe_logit(prob: np.ndarray) -> np.ndarray:
    """Convert probabilities to bounded log-odds so extreme sea scores do not crush slope."""
    p = np.clip(np.asarray(prob, dtype=np.float64), 1e-3, 1.0 - 1e-3)
    return np.log(p / (1.0 - p))


def fit_platt_calibrator(y_val: np.ndarray, prob_val: np.ndarray) -> LogisticRegression:
    """Fit a 2-parameter sigmoid (Platt) calibrator on validation scores."""
    z = _safe_logit(prob_val).reshape(-1, 1)
    cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=200)
    cal.fit(z, np.asarray(y_val).ravel().astype(int))
    return cal


def fit_calibrator(y_val: np.ndarray, prob_val: np.ndarray) -> object:
    """Fit a monotone calibrator (isotonic when N_val >= 1000, else Platt)."""
    y = np.asarray(y_val).ravel().astype(int)
    p = np.asarray(prob_val, dtype=np.float64).ravel()
    if len(y) >= 1000:
        # Isotonic preserves sharp 0/1 posteriors on large validation sets for SLD EM
        iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
        iso.fit(p, y)
        return iso
    return fit_platt_calibrator(y, p)


def apply_calibrator(cal: object, prob: np.ndarray) -> np.ndarray:
    """Apply a fitted isotonic or Platt calibrator to raw model probabilities."""
    p = np.asarray(prob, dtype=np.float64).ravel()
    if isinstance(cal, IsotonicRegression):
        return np.clip(cal.transform(p), 1e-4, 1.0 - 1e-4).astype(np.float32)
    z = _safe_logit(p).reshape(-1, 1)
    return cal.predict_proba(z)[:, 1].astype(np.float32)


def saerens_sld_adjust(
    prob_target: np.ndarray,
    pi_train: float,
    max_iter: int = 100,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, float, int]:
    """Unsupervised Saerens et al. (2002) EM prior-shift adjustment (SLD algorithm).

    Estimates unknown target prior `pi_hat` from unlabeled target probabilities
    alone and rescales posteriors via Bayes' rule without reading target labels.
    """
    p = np.clip(np.asarray(prob_target, dtype=np.float64), 1e-5, 1.0 - 1e-5)
    pi_tr = float(np.clip(pi_train, 1e-5, 1.0 - 1e-5))
    pi_hat, p_adj, n_iter = pi_tr, p.copy(), 0

    for it in range(1, max_iter + 1):
        n_iter = it
        r1 = pi_hat / pi_tr
        r0 = (1.0 - pi_hat) / (1.0 - pi_tr)
        # E-step: Bayes re-weighting under current target prior estimate
        num = r1 * p
        p_adj = num / (num + r0 * (1.0 - p))
        # M-step: new target prior is the mean adjusted posterior
        pi_next = float(np.clip(np.mean(p_adj), 1e-5, 1.0 - 1e-5))
        if abs(pi_next - pi_hat) < tol:
            pi_hat = pi_next
            break
        pi_hat = pi_next

    return p_adj.astype(np.float32), float(pi_hat), n_iter


def postprocess_mask(
    pred_2d: np.ndarray,
    valid_2d: np.ndarray,
    use_open: bool = True,
    use_close: bool = True,
    min_pixels: int = 8,
) -> np.ndarray:
    """Clean isolated false-positive pixels and tiny roof holes with 2D morphology."""
    m = pred_2d.astype(bool) & valid_2d.astype(bool)
    struct = np.ones((3, 3), dtype=bool)
    if use_open:
        m = binary_opening(m, structure=struct)   # drop 1-px urban/road glints
    if use_close:
        m = binary_closing(m, structure=struct)   # fill 1-px dust/shadow holes
    if min_pixels > 1:
        labeled, n_comp = cc_label(m, structure=struct)
        if n_comp > 0:
            counts = np.bincount(labeled.ravel())
            keep = counts >= min_pixels
            keep[0] = False                       # label 0 is always background
            m = keep[labeled]
    return (m & valid_2d.astype(bool)).astype(np.int64)


def tune_postprocess(
    prob_2d: np.ndarray,
    mask_2d: np.ndarray,
    valid_2d: np.ndarray,
    val_2d: np.ndarray,
    th: float,
) -> Dict[str, object]:
    """Tune morphological cleaning settings strictly on spatial validation pixels."""
    base_pred = (prob_2d > th) & valid_2d
    y_val = mask_2d[val_2d]
    best: Dict[str, object] = {"use_open": False, "use_close": False, "min_pixels": 0, "val_f1": -1.0}

    candidates = [(False, False, 0)] + [
        (uo, uc, mp)
        for uo in (False, True)
        for uc in (False, True)
        for mp in (0, 4, 8, 12, 20)
        if (uo, uc, mp) != (False, False, 0)
    ]
    for use_open, use_close, min_px in candidates:
        cleaned = postprocess_mask(base_pred, valid_2d, use_open, use_close, min_px)
        p_val = cleaned[val_2d]
        tp = int(np.sum((p_val == 1) & (y_val == 1)))
        fp = int(np.sum((p_val == 1) & (y_val == 0)))
        fn = int(np.sum((p_val == 0) & (y_val == 1)))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > float(best["val_f1"]):
            best = {"use_open": use_open, "use_close": use_close, "min_pixels": min_px, "val_f1": float(f1)}
    return best
