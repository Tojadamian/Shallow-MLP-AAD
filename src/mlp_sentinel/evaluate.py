"""Evaluation metrics, chunked inference, and prior-shift projection."""

from typing import Dict, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline


def predict_proba_chunked(
    net: Pipeline,
    X: np.ndarray,
    chunk_size: int = 50000,
) -> np.ndarray:
    """Predict positive-class probabilities in chunks to limit memory usage."""
    # Process large satellite scenes in slices so peak RAM stays small
    n = X.shape[0]
    if n <= chunk_size:
        return net.predict_proba(X)[:, 1].astype(np.float32)
    out = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        out[start:end] = net.predict_proba(X[start:end])[:, 1]
    return out


def compute_metrics(
    y_true: np.ndarray,
    prob: np.ndarray,
    threshold: float,
    include_curves: bool = False,
) -> Dict[str, object]:
    """Compute binary classification metrics.

    Confusion matrix matches MATLAB layout:
      cm = [[TN, FN],
            [FP, TP]]  (rows = predicted 0/1, cols = true 0/1)
    """
    # Convert continuous probabilities to binary predictions using strict '>'
    y = np.asarray(y_true).ravel().astype(int)
    p_scores = np.asarray(prob).ravel().astype(float)
    pred = (p_scores > threshold).astype(int)

    # Confusion-matrix counts (0 = background, 1 = plastic)
    tn = int(np.sum((pred == 0) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tp = int(np.sum((pred == 1) & (y == 1)))

    # Guard against division by zero on degenerate splits
    n = tn + fn + fp + tp
    accuracy = (tp + tn) / n if n > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr_at_th = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    # Threshold-free ranking metrics (PR-AUC is most informative under class imbalance)
    has_both = len(np.unique(y)) == 2
    roc_auc: Optional[float] = float(roc_auc_score(y, p_scores)) if has_both else None
    pr_auc: Optional[float] = float(average_precision_score(y, p_scores)) if has_both else None

    out: Dict[str, object] = {
        "TN": tn,
        "FN": fn,
        "FP": fp,
        "TP": tp,
        "n_samples": n,
        "n_pos": tp + fn,
        "n_neg": tn + fp,
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr_at_th": float(fpr_at_th),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
    }
    if include_curves and has_both:
        fpr, tpr, _ = roc_curve(y, p_scores)
        out["fpr"] = fpr
        out["tpr"] = tpr
    return out


def project_to_prior(
    tpr: float,
    fpr: float,
    pos_count: int,
    neg_count: int,
) -> Dict[str, float]:
    """Expected Precision, Recall, F1, and Accuracy when class priors change."""
    # Apply fixed TPR and FPR from a balanced test set to new class counts (prior shift)
    exp_tp = tpr * pos_count
    exp_fn = (1.0 - tpr) * pos_count
    exp_fp = fpr * neg_count
    exp_tn = (1.0 - fpr) * neg_count
    prec = exp_tp / (exp_tp + exp_fp) if (exp_tp + exp_fp) > 0 else 0.0
    rec = exp_tp / (exp_tp + exp_fn) if (exp_tp + exp_fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    acc = (exp_tp + exp_tn) / (pos_count + neg_count)
    return {
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "accuracy": float(acc),
        "expected_FP": float(exp_fp),
        "expected_FN": float(exp_fn),
    }


def strip_curves(metrics: Dict[str, object]) -> Dict[str, object]:
    """Remove numpy curve arrays before JSON serialization."""
    return {k: v for k, v in metrics.items() if k not in ("fpr", "tpr")}


def format_metrics_line(label: str, m: Dict[str, object]) -> str:
    """Format one compact console line for human inspection."""
    auc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "n/a"
    pr_str = f"{m['pr_auc']:.4f}" if m["pr_auc"] is not None else "n/a"
    return (
        f"{label}: P={100*m['precision']:.2f}%, R={100*m['recall']:.2f}%, "
        f"F1={100*m['f1']:.2f}%, Acc={100*m['accuracy']:.2f}%, "
        f"ROC-AUC={auc_str}, PR-AUC={pr_str} | "
        f"TN={m['TN']} FN={m['FN']} FP={m['FP']} TP={m['TP']}"
    )
