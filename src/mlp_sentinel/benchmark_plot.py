"""Comparison figure for off-the-shelf baselines vs. Lab 02 MLP on Sentinel-2 Almeria."""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL_ORDER: List[Tuple[str, str]] = [
    ("rpgi_index", "RPGI\n(Yang 2017)"),
    ("logistic_regression", "Logistic\nRegression"),
    ("mlp_lab02", "MLP\n(Lab 02)"),
    ("random_forest", "Random Forest\n(200k train)"),
    ("hist_gradient_boosting", "HistGrad\nBoosting"),
]

CURVE_STYLES: Dict[str, Tuple[str, str, str]] = {
    "rpgi_index": ("RPGI Index", "#d62728", "--"),
    "logistic_regression": ("Logistic Regression", "#ff7f0e", "-."),
    "random_forest": ("Random Forest (200k)", "#2ca02c", "-"),
    "hist_gradient_boosting": ("HistGradientBoosting", "#1f77b4", "-"),
}


def _plot_prf_panel(ax: plt.Axes, models: Dict[str, Dict[str, object]], title: str) -> None:
    """Plot grouped Precision, Recall, and F1 (%) bars for all five models."""
    keys = [k for k, _ in MODEL_ORDER if k in models]
    labels = [lbl for k, lbl in MODEL_ORDER if k in models]
    x = np.arange(len(keys))
    w = 0.25
    series = [
        (-w, [100.0 * float(models[k]["test"]["precision"]) for k in keys], "#4c78a8", "Precision"),
        (0.0, [100.0 * float(models[k]["test"]["recall"]) for k in keys], "#f58518", "Recall"),
        (w, [100.0 * float(models[k]["test"]["f1"]) for k in keys], "#54a24b", "F1"),
    ]
    for offset, vals, color, name in series:
        for bar in ax.bar(x + offset, vals, width=w, color=color, label=name):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.2, f"{h:.1f}",
                    ha="center", va="bottom", fontsize=7.2)

    # Lightly shade the Lab 02 MLP column so it stands out from baselines
    if "mlp_lab02" in keys:
        idx = keys.index("mlp_lab02")
        ax.axvspan(idx - 0.43, idx + 0.43, color="#e8eef5", alpha=0.55, zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Score (%)")
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.3, loc="upper center", ncol=3, framealpha=0.92)
    ax.grid(True, axis="y", alpha=0.3)


def _plot_auc_panel(
    ax: plt.Axes,
    rand_models: Dict[str, Dict[str, object]],
    sp_models: Dict[str, Dict[str, object]],
) -> None:
    """Plot ROC-AUC and PR-AUC across random and spatial East test splits."""
    keys = [k for k, _ in MODEL_ORDER if k in rand_models and k in sp_models]
    labels = [lbl for k, lbl in MODEL_ORDER if k in keys]
    x = np.arange(len(keys))
    w = 0.19
    series = [
        (-1.5 * w, [float(rand_models[k]["test"]["roc_auc"]) for k in keys], "#1f77b4", "Random ROC"),
        (-0.5 * w, [float(rand_models[k]["test"]["pr_auc"]) for k in keys], "#6baed6", "Random PR"),
        (0.5 * w, [float(sp_models[k]["test"]["roc_auc"]) for k in keys], "#d95f02", "East ROC"),
        (1.5 * w, [float(sp_models[k]["test"]["pr_auc"]) for k in keys], "#fdae6b", "East PR"),
    ]
    for offset, vals, color, name in series:
        for bar in ax.bar(x + offset, vals, width=w, color=color, label=name):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.008, f"{h:.3f}"[1:],
                    ha="center", va="bottom", fontsize=6.8)

    # Lightly shade the Lab 02 MLP column so it stands out from baselines
    if "mlp_lab02" in keys:
        idx = keys.index("mlp_lab02")
        ax.axvspan(idx - 0.43, idx + 0.43, color="#e8eef5", alpha=0.55, zorder=0)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.45, 1.15)
    ax.set_ylabel("Area Under Curve")
    ax.set_title("Ranking Quality: ROC-AUC & PR-AUC (Both Splits)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper center", ncol=4, framealpha=0.92, columnspacing=1.0)
    ax.grid(True, axis="y", alpha=0.3)


def _plot_east_roc_panel(
    ax: plt.Axes,
    sp_models: Dict[str, Dict[str, object]],
    east_curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> None:
    """Plot zoomed low-FPR ROC curves on the unseen Spatial East test split."""
    for key, (name, color, ls) in CURVE_STYLES.items():
        if key not in east_curves or key not in sp_models:
            continue
        fpr, tpr = east_curves[key]
        # Downsample very dense ROC arrays so plotting stays fast
        step = max(1, len(fpr) // 2500)
        auc = float(sp_models[key]["test"]["roc_auc"])
        fit_s = sp_models[key].get("fit_time_sec")
        t_txt = "index" if key == "rpgi_index" else f"{fit_s:.1f}s fit"
        ax.plot(fpr[::step], tpr[::step], color=color, linestyle=ls, linewidth=1.9,
                label=f"{name} (AUC={auc:.4f}, {t_txt})")

    # Mark the saved Lab 02 MLP operating point on top of the curves
    if "mlp_lab02" in sp_models:
        mlp_m = sp_models["mlp_lab02"]["test"]
        ax.scatter([float(mlp_m["fpr_at_th"])], [float(mlp_m["recall"])],
                   color="#9467bd", marker="*", s=145, zorder=5,
                   label=f"MLP Lab 02 op. point (AUC={float(mlp_m['roc_auc']):.4f})")

    ax.set_xlim(0.0, 0.20)
    ax.set_ylim(0.50, 1.01)
    ax.set_xlabel("False Positive Rate (zoomed to [0, 0.20])")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("Spatial East ROC Curves (Unseen Almeria City)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower right", framealpha=0.92)
    ax.grid(True, alpha=0.3)


def save_benchmark_figure(
    rand_models: Dict[str, Dict[str, object]],
    sp_models: Dict[str, Dict[str, object]],
    east_curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save_path: Path,
) -> None:
    """Save the 2x2 Almeria model comparison figure to disk."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))
    _plot_prf_panel(axes[0, 0], rand_models, "Clean Random Test Split (15%, Untouched)")
    _plot_prf_panel(axes[0, 1], sp_models, "Spatial East Test Split (West -> Unseen East City)")
    _plot_auc_panel(axes[1, 0], rand_models, sp_models)
    _plot_east_roc_panel(axes[1, 1], sp_models, east_curves)

    fig.suptitle(
        "Sentinel-2 L2A Almeria Model Benchmark: Off-the-Shelf Baselines vs. Lab 02 MLP",
        fontsize=13.5, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.subplots_adjust(hspace=0.32, wspace=0.18)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
