"""Visualization helpers for the real Sentinel-2 L2A Almeria scene."""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .visualize import make_cyan_overlay


def make_almeria_rgb(img: np.ndarray) -> np.ndarray:
    """True-color stretch matching almeria_rgb_preview.png."""
    # Pick B4 (Red), B3 (Green), B2 (Blue) and apply mild brightness + gamma boost
    rgb = np.stack([img[:, :, 2], img[:, :, 1], img[:, :, 0]], axis=-1)
    rgb = np.clip(rgb * 3.0, 0.0, 1.0)
    return np.power(rgb, 1.0 / 1.15)


def color_error_overlay(
    rgb: np.ndarray,
    mask: np.ndarray,
    valid_2d: np.ndarray,
    pred_2d: np.ndarray,
    dim: float = 0.6,
) -> np.ndarray:
    """Color-code binary predictions on darkened RGB: cyan=TP, red=FP, yellow=FN."""
    out = (rgb * dim).copy()
    tp = valid_2d & (pred_2d == 1) & (mask == 1)
    fp = valid_2d & (pred_2d == 1) & (mask == 0)
    fn = valid_2d & (pred_2d == 0) & (mask == 1)
    out[tp] = [0.0, 0.95, 0.95]   # cyan = true positive
    out[fp] = [1.0, 0.15, 0.15]   # red = false positive
    out[fn] = [1.0, 0.90, 0.10]   # yellow = false negative
    return out


def save_almeria_dashboard(
    rgb: np.ndarray,
    mask: np.ndarray,
    valid_2d: np.ndarray,
    prob_a_2d: np.ndarray,
    th_a: float,
    m_a: Dict[str, object],
    prob_b_2d: np.ndarray,
    th_b: float,
    m_b_full: Dict[str, object],
    prob_c_2d: np.ndarray,
    th_c: float,
    m_c_full: Dict[str, object],
    roc_items: List[Tuple[str, Dict[str, object]]],
    save_path: Path,
) -> None:
    """Save 2x4 real Almeria dashboard (RGB, mask, ROC, prob map, overlays, bars)."""
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.0))

    # Top row: RGB scene, manual mask, ROC curves, and continuous Exp A probabilities
    axes[0, 0].imshow(rgb); axes[0, 0].set_title("Almeria S2 L2A RGB (2026-12-28)"); axes[0, 0].axis("off")
    axes[0, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title(f"Manual Mask ({100*mask[valid_2d].mean():.2f}% plastic)"); axes[0, 1].axis("off")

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

    axes[0, 3].imshow(prob_a_2d * valid_2d, cmap="gray", vmin=0, vmax=1)
    axes[0, 3].set_title(f"Exp A Prob Map [0..1] (th={th_a:.1f})"); axes[0, 3].axis("off")

    # Bottom row: cyan detection overlays (A, B, C) and full-scene bar chart
    axes[1, 0].imshow(make_cyan_overlay(rgb, (prob_a_2d > th_a) & valid_2d, alpha=0.55))
    axes[1, 0].set_title(f"Exp A Imbalanced\nP={100*m_a['precision']:.1f}% R={100*m_a['recall']:.1f}% F1={100*m_a['f1']:.1f}%")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(make_cyan_overlay(rgb, (prob_b_2d > th_b) & valid_2d, alpha=0.55))
    axes[1, 1].set_title(f"Exp B Undersample 50/50\nP={100*m_b_full['precision']:.1f}% R={100*m_b_full['recall']:.1f}% F1={100*m_b_full['f1']:.1f}%")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(make_cyan_overlay(rgb, (prob_c_2d > th_c) & valid_2d, alpha=0.55))
    axes[1, 2].set_title(f"Exp C Hybrid (k=3 + SMOTE)\nP={100*m_c_full['precision']:.1f}% R={100*m_c_full['recall']:.1f}% F1={100*m_c_full['f1']:.1f}%")
    axes[1, 2].axis("off")

    labels = ["Exp A\nImbal.", "Exp B\n50/50", "Exp C\nSMOTE"]
    precs = [100 * m_a["precision"], 100 * m_b_full["precision"], 100 * m_c_full["precision"]]
    recs = [100 * m_a["recall"], 100 * m_b_full["recall"], 100 * m_c_full["recall"]]
    f1s = [100 * m_a["f1"], 100 * m_b_full["f1"], 100 * m_c_full["f1"]]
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
    ax_bar.set_title("Full-Scene Metrics (3.82M valid px)")
    ax_bar.legend(fontsize=8, loc="lower left")
    ax_bar.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "Lab 02 — Real Sentinel-2 Almeria Plastic Detection (10 bands, 1530x2500)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.subplots_adjust(hspace=0.35)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def save_error_map(
    rgb: np.ndarray,
    mask: np.ndarray,
    valid_2d: np.ndarray,
    pred_a: np.ndarray,
    pred_sp: np.ndarray,
    split_col: int,
    m_a: Dict[str, object],
    m_sp_east: Dict[str, object],
    save_path: Path,
) -> None:
    """Save color-coded error maps: cyan=TP, red=FP, yellow=FN."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
    ax1.imshow(color_error_overlay(rgb, mask, valid_2d, pred_a, dim=0.6))
    ax1.set_title(
        f"Exp A-Clean Error Map (full scene, th=val)\n"
        f"P={100*m_a['precision']:.1f}% R={100*m_a['recall']:.1f}% F1={100*m_a['f1']:.1f}% "
        f"| cyan=TP, red=FP, yellow=FN"
    )
    ax1.axis("off")

    # Right panel shows the West/East geographic split boundary
    ax2.imshow(color_error_overlay(rgb, mask, valid_2d, pred_sp, dim=0.6))
    ax2.axvline(split_col, color="white", linestyle="--", linewidth=1.8)
    ax2.set_title(
        f"Spatial Split: Train West (cols < {split_col}) -> Test East (Almeria city)\n"
        f"East P={100*m_sp_east['precision']:.1f}% R={100*m_sp_east['recall']:.1f}% F1={100*m_sp_east['f1']:.1f}% "
        f"(ROC-AUC={m_sp_east['roc_auc']:.4f})"
    )
    ax2.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
