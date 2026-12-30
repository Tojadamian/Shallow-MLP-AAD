"""Visualization helpers for Lab 02 results and MATLAB-vs-Python comparisons."""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def make_rgb(img: np.ndarray, scale: float = 0.45) -> np.ndarray:
    """Build a normalized RGB composite from bands B4 (Red), B3 (Green), B2 (Blue)."""
    # Band order is B2(0), B3(1), B4(2) -> reorder to [R, G, B]
    rgb = np.stack([img[:, :, 2], img[:, :, 1], img[:, :, 0]], axis=-1)
    return np.clip(rgb / scale, 0.0, 1.0)


def make_cyan_overlay(rgb: np.ndarray, det_mask: np.ndarray, alpha: float = 0.65) -> np.ndarray:
    """Overlay detected plastic pixels in cyan on top of the RGB scene."""
    out = rgb.copy()
    mask = det_mask.astype(bool)
    # Blend positive pixels toward pure cyan [0, 1, 1]
    out[mask, 0] = (1.0 - alpha) * out[mask, 0]
    out[mask, 1] = (1.0 - alpha) * out[mask, 1] + alpha * 1.0
    out[mask, 2] = (1.0 - alpha) * out[mask, 2] + alpha * 1.0
    return out


def plot_python_dashboard(
    img: np.ndarray,
    mask: np.ndarray,
    prob_a: np.ndarray,
    th_a: float,
    m_a_all: Dict[str, object],
    prob_b: np.ndarray,
    th_b: float,
    m_b_full: Dict[str, object],
    prob_c: np.ndarray,
    th_c: float,
    m_c_full: Dict[str, object],
    roc_items: List[Tuple[str, Dict[str, object]]],
    save_path: Path,
) -> None:
    """Create a 2x4 dashboard matching and extending the MATLAB Lab 02 figure."""
    rgb = make_rgb(img)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Synthetic S2 RGB (B4, B3, B2)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("Ground-Truth Plastic Mask")
    axes[0, 1].axis("off")

    ax_roc = axes[0, 2]
    for label, m in roc_items:
        if "fpr" in m and "tpr" in m:
            ax_roc.plot(m["fpr"], m["tpr"], linewidth=1.6, label=f"{label} (AUC={m['roc_auc']:.4f})")
    ax_roc.plot([0, 1], [0, 1], "k:", linewidth=1.0)
    ax_roc.set_title("ROC Curves")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(fontsize=8, loc="lower right")
    ax_roc.grid(True, alpha=0.3)

    axes[0, 3].imshow(prob_a, cmap="gray", vmin=0, vmax=1)
    axes[0, 3].set_title(f"Exp A Prob Map (th={th_a:.1f})")
    axes[0, 3].axis("off")

    axes[1, 0].imshow(make_cyan_overlay(rgb, prob_a > th_a))
    axes[1, 0].set_title(
        f"Exp A Imbalanced\nP={100*m_a_all['precision']:.1f}% R={100*m_a_all['recall']:.1f}% F1={100*m_a_all['f1']:.1f}%"
    )
    axes[1, 0].axis("off")

    axes[1, 1].imshow(make_cyan_overlay(rgb, prob_b > th_b))
    axes[1, 1].set_title(
        f"Exp B Undersample 50/50\nP={100*m_b_full['precision']:.1f}% R={100*m_b_full['recall']:.1f}% F1={100*m_b_full['f1']:.1f}%"
    )
    axes[1, 1].axis("off")

    axes[1, 2].imshow(make_cyan_overlay(rgb, prob_c > th_c))
    axes[1, 2].set_title(
        f"Exp C Hybrid (k=3 + SMOTE)\nP={100*m_c_full['precision']:.1f}% R={100*m_c_full['recall']:.1f}% F1={100*m_c_full['f1']:.1f}%"
    )
    axes[1, 2].axis("off")

    # Bar chart of Precision / Recall / F1 on the full imbalanced scene
    labels = ["Exp A\nImbal.", "Exp B\n50/50", "Exp C\nSMOTE"]
    precs = [100 * m_a_all["precision"], 100 * m_b_full["precision"], 100 * m_c_full["precision"]]
    recs = [100 * m_a_all["recall"], 100 * m_b_full["recall"], 100 * m_c_full["recall"]]
    f1s = [100 * m_a_all["f1"], 100 * m_b_full["f1"], 100 * m_c_full["f1"]]
    x = np.arange(len(labels))
    w = 0.25
    ax_bar = axes[1, 3]
    ax_bar.bar(x - w, precs, width=w, label="Precision")
    ax_bar.bar(x, recs, width=w, label="Recall")
    ax_bar.bar(x + w, f1s, width=w, label="F1")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(labels)
    ax_bar.set_ylim(0, 108)
    ax_bar.set_ylabel("Score (%)")
    ax_bar.set_title("Full-Scene Metrics")
    ax_bar.legend(fontsize=8, loc="lower left")
    ax_bar.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Lab 02 — Python MLP Plastic Detection Results", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_and_comparison(
    loss_curves: Dict[str, List[float]],
    comparison_rows: List[Tuple[str, float, float, float]],
    save_path: Path,
) -> None:
    """Plot training loss curves alongside MATLAB-vs-Python metric comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left panel: cross-entropy training loss per epoch
    for label, curve in loss_curves.items():
        if curve:
            ax1.plot(range(1, len(curve) + 1), curve, linewidth=1.6, label=label)
    ax1.set_title("Training Loss Curves (Cross-Entropy)")
    ax1.set_xlabel("Iteration (Epoch)")
    ax1.set_ylabel("Loss")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Right panel: full-scene Precision, Recall, and F1 bars across MATLAB and Python
    names = [r[0] for r in comparison_rows]
    precs = [100 * r[1] for r in comparison_rows]
    recs = [100 * r[2] for r in comparison_rows]
    f1s = [100 * r[3] for r in comparison_rows]
    x = np.arange(len(names))
    w = 0.26
    ax2.bar(x - w, precs, width=w, label="Precision")
    ax2.bar(x, recs, width=w, label="Recall")
    ax2.bar(x + w, f1s, width=w, label="F1")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("MATLAB vs Python (Full Scene / Imbalanced)")
    ax2.legend(fontsize=8, loc="lower left")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
