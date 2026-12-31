"""Visualizations for the improved v2 MLP ablation on real Sentinel-2 Almeria."""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .visualize_almeria import color_error_overlay


def save_v2_ablation_plot(
    steps: List[Tuple[str, Dict[str, object]]],
    roc_items: List[Tuple[str, Dict[str, object]]],
    hgb_east: Dict[str, object],
    save_path: Path,
) -> None:
    """Save 1x2 comparison: Spatial East P/R/F1/PR-AUC bars + zoomed ROC curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.6))

    names = [name for name, _ in steps]
    precs = [100.0 * float(m["precision"]) for _, m in steps]
    recs = [100.0 * float(m["recall"]) for _, m in steps]
    f1s = [100.0 * float(m["f1"]) for _, m in steps]
    prs = [100.0 * float(m["pr_auc"]) if m.get("pr_auc") is not None else np.nan for _, m in steps]

    x = np.arange(len(names))
    w = 0.20
    ax1.bar(x - 1.5 * w, precs, width=w, label="Precision (%)")
    ax1.bar(x - 0.5 * w, recs, width=w, label="Recall (%)")
    b3 = ax1.bar(x + 0.5 * w, f1s, width=w, label="F1 (%)")
    ax1.bar(x + 1.5 * w, np.nan_to_num(prs, nan=0.0), width=w, label="PR-AUC (x100)")

    # Annotate F1 bars clearly above each step
    for bar, val in zip(b3, f1s):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 1.2, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # Add horizontal reference lines for HistGradientBoosting (best off-the-shelf tree)
    if hgb_east:
        ax1.axhline(100.0 * float(hgb_east["f1"]), color="tab:red", linestyle="--",
                    linewidth=1.2, label=f"HistGB East F1 ({100*float(hgb_east['f1']):.1f}%)")
        ax1.axhline(100.0 * float(hgb_east["pr_auc"]), color="tab:purple", linestyle=":",
                    linewidth=1.3, label=f"HistGB East PR-AUC ({100*float(hgb_east['pr_auc']):.1f})")

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=16, ha="right", fontsize=8.5)
    ax1.set_ylim(50, 114)
    ax1.set_ylabel("Score (%)")
    ax1.set_title("Unseen East Almeria City: Controlled MLP v2 Ablation")
    ax1.legend(fontsize=7.5, loc="upper center", ncol=3, framealpha=0.92)
    ax1.grid(True, axis="y", alpha=0.3)

    # Zoomed ROC curves on unseen East (FPR in [0, 0.15])
    for label, m in roc_items:
        if "fpr" in m and "tpr" in m:
            ax2.plot(m["fpr"], m["tpr"], linewidth=1.8,
                     label=f"{label} (ROC={m['roc_auc']:.4f}, PR={m['pr_auc']:.4f})")
    ax2.set_xlim(0.0, 0.15)
    ax2.set_ylim(0.55, 1.01)
    ax2.set_xlabel("False Positive Rate (zoomed to [0, 0.15])")
    ax2.set_ylabel("True Positive Rate (Recall)")
    ax2.set_title("Spatial East ROC Curves: v1 Baseline vs. v2 Upgrades")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Lab 02 — Improved MLP (v2) Ablation on Real Sentinel-2 Almeria",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def save_v2_comparison_maps(
    rgb: np.ndarray,
    mask: np.ndarray,
    valid_2d: np.ndarray,
    pred_v1: np.ndarray,
    pred_v2: np.ndarray,
    m_v1_east: Dict[str, object],
    m_v2_east: Dict[str, object],
    split_col: int,
    save_path: Path,
) -> None:
    """Compare v1 vs v2 error maps zoomed on unseen East Almeria city and full scene."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

    err_v1 = color_error_overlay(rgb, mask, valid_2d, pred_v1, dim=0.55)
    err_v2 = color_error_overlay(rgb, mask, valid_2d, pred_v2, dim=0.55)

    # Top row: full scene with vertical West/East split line
    axes[0, 0].imshow(err_v1)
    axes[0, 0].axvline(split_col, color="white", linestyle="--", linewidth=1.6)
    axes[0, 0].set_title(
        f"v1 Baseline MLP (HidSize=2, 10 bands) — Full Scene\n"
        f"East: P={100*m_v1_east['precision']:.1f}% R={100*m_v1_east['recall']:.1f}% F1={100*m_v1_east['f1']:.1f}%"
    )
    axes[0, 0].axis("off")

    axes[0, 1].imshow(err_v2)
    axes[0, 1].axvline(split_col, color="white", linestyle="--", linewidth=1.6)
    axes[0, 1].set_title(
        f"v2 Improved MLP (44 feat + Cal + Morph) — Full Scene\n"
        f"East: P={100*m_v2_east['precision']:.1f}% R={100*m_v2_east['recall']:.1f}% F1={100*m_v2_east['f1']:.1f}%"
    )
    axes[0, 1].axis("off")

    # Bottom row: zoomed into unseen East Almeria city (rows 0..750, cols split_col..W)
    r_end = min(750, rgb.shape[0])
    axes[1, 0].imshow(err_v1[:r_end, split_col:])
    axes[1, 0].set_title(
        f"Zoomed Unseen East City — v1 Baseline\n"
        f"FP={m_v1_east['FP']:,} (red), FN={m_v1_east['FN']:,} (yellow)"
    )
    axes[1, 0].axis("off")

    axes[1, 1].imshow(err_v2[:r_end, split_col:])
    axes[1, 1].set_title(
        f"Zoomed Unseen East City — v2 Improved\n"
        f"FP={m_v2_east['FP']:,} (red), FN={m_v2_east['FN']:,} (yellow)"
    )
    axes[1, 1].axis("off")

    fig.suptitle("Error Maps (cyan=TP, red=FP, yellow=FN): v1 Baseline vs. v2 Improved MLP",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.subplots_adjust(hspace=0.22)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
