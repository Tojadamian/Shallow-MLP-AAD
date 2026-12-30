"""Real-scene Sentinel-2 L2A Almeria pipeline (3.82M pixels, 10 bands)."""

import json
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

from .balancing import hybrid_balance, undersample_balanced
from .config import BAND_NAMES, DATA_DIR, FIGURES_DIR, OUTPUT_DIR
from .data import load_real_sentinel2
from .evaluate import (
    compute_metrics,
    format_metrics_line,
    predict_proba_chunked,
    project_to_prior,
    strip_curves,
)
from .train_mlp import best_f1_threshold, train_mlp, train_mlp_clean
from .visualize import make_cyan_overlay, make_rgb

ALMERIA_DIR = DATA_DIR / "almeria"


def find_almeria_band_paths(folder: Path = ALMERIA_DIR) -> Dict[str, Path]:
    """Locate the 10 raw Sentinel-2 L2A band TIFFs inside data/almeria/."""
    # File names use zero-padded B02..B08, plus B8A, B11, B12
    patterns = {
        "B2": "*_B02_(Raw).tiff",
        "B3": "*_B03_(Raw).tiff",
        "B4": "*_B04_(Raw).tiff",
        "B5": "*_B05_(Raw).tiff",
        "B6": "*_B06_(Raw).tiff",
        "B7": "*_B07_(Raw).tiff",
        "B8": "*_B08_(Raw).tiff",
        "B8A": "*_B8A_(Raw).tiff",
        "B11": "*_B11_(Raw).tiff",
        "B12": "*_B12_(Raw).tiff",
    }
    paths: Dict[str, Path] = {}
    for band in BAND_NAMES:
        matches = sorted(folder.glob(patterns[band]))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected 1 file for {band} ({patterns[band]}) in {folder}, found {len(matches)}."
            )
        paths[band] = matches[0]
    return paths


def _three_way_split(
    y: np.ndarray,
    train_rate: float = 70.0,
    val_rate: float = 15.0,
    test_rate: float = 15.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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


def _make_almeria_rgb(img: np.ndarray) -> np.ndarray:
    """True-color stretch matching almeria_rgb_preview.png."""
    rgb = np.stack([img[:, :, 2], img[:, :, 1], img[:, :, 0]], axis=-1)
    rgb = np.clip(rgb * 3.0, 0.0, 1.0)
    return np.power(rgb, 1.0 / 1.15)


def _save_almeria_dashboard(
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
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.2))

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Almeria S2 L2A RGB (2026-12-28)")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title(f"Manual Mask ({100*mask[valid_2d].mean():.2f}% plastic)")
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

    axes[0, 3].imshow(prob_a_2d * valid_2d, cmap="gray", vmin=0, vmax=1)
    axes[0, 3].set_title(f"Exp A Prob Map [0..1] (th={th_a:.1f})")
    axes[0, 3].axis("off")

    axes[1, 0].imshow(make_cyan_overlay(rgb, (prob_a_2d > th_a) & valid_2d, alpha=0.55))
    axes[1, 0].set_title(
        f"Exp A Imbalanced\nP={100*m_a['precision']:.1f}% R={100*m_a['recall']:.1f}% F1={100*m_a['f1']:.1f}%"
    )
    axes[1, 0].axis("off")

    axes[1, 1].imshow(make_cyan_overlay(rgb, (prob_b_2d > th_b) & valid_2d, alpha=0.55))
    axes[1, 1].set_title(
        f"Exp B Undersample 50/50\nP={100*m_b_full['precision']:.1f}% R={100*m_b_full['recall']:.1f}% F1={100*m_b_full['f1']:.1f}%"
    )
    axes[1, 1].axis("off")

    axes[1, 2].imshow(make_cyan_overlay(rgb, (prob_c_2d > th_c) & valid_2d, alpha=0.55))
    axes[1, 2].set_title(
        f"Exp C Hybrid (k=3 + SMOTE)\nP={100*m_c_full['precision']:.1f}% R={100*m_c_full['recall']:.1f}% F1={100*m_c_full['f1']:.1f}%"
    )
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
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _save_error_map(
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
    """Color-coded error maps: cyan=TP, red=FP, yellow=FN."""
    def color_errors(pred_2d: np.ndarray) -> np.ndarray:
        out = (rgb * 0.6).copy()
        tp = valid_2d & (pred_2d == 1) & (mask == 1)
        fp = valid_2d & (pred_2d == 1) & (mask == 0)
        fn = valid_2d & (pred_2d == 0) & (mask == 1)
        out[tp] = [0.0, 0.95, 0.95]   # cyan = true positive
        out[fp] = [1.0, 0.15, 0.15]   # red = false positive
        out[fn] = [1.0, 0.90, 0.10]   # yellow = false negative
        return out

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5.5))
    ax1.imshow(color_errors(pred_a))
    ax1.set_title(
        f"Exp A-Clean Error Map (full scene, th=val)\n"
        f"P={100*m_a['precision']:.1f}% R={100*m_a['recall']:.1f}% F1={100*m_a['f1']:.1f}% "
        f"| cyan=TP, red=FP, yellow=FN"
    )
    ax1.axis("off")

    sp_img = color_errors(pred_sp)
    ax2.imshow(sp_img)
    ax2.axvline(split_col, color="white", linestyle="--", linewidth=1.8)
    ax2.set_title(
        f"Spatial Split: Train West (cols < {split_col}) -> Test East (Almeria city)\n"
        f"East P={100*m_sp_east['precision']:.1f}% R={100*m_sp_east['recall']:.1f}% F1={100*m_sp_east['f1']:.1f}% "
        f"(ROC-AUC={m_sp_east['roc_auc']:.4f})"
    )
    ax2.axis("off")

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_almeria(seed: int = 42, split_col: int = 1800) -> Dict[str, object]:
    t0_all = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    band_paths = find_almeria_band_paths(ALMERIA_DIR)
    mask_path = ALMERIA_DIR / "mask.png"
    if not mask_path.exists():
        raise FileNotFoundError(f"Manual mask not found: {mask_path}")

    print("=== Lab 02 Real Sentinel-2 Almeria Pipeline ===", flush=True)
    data = load_real_sentinel2(band_paths, mask_path)
    img = np.asarray(data["img"], dtype=np.float32)
    mask = np.asarray(data["mask"], dtype=np.int64)
    H, W = int(data["H"]), int(data["W"])

    # Exclude all-zero border pixels (far left edge nodata)
    valid_2d = np.any(img > 0.0, axis=-1)
    valid_flat = valid_2d.reshape(H * W)
    X = img.reshape(H * W, 10)[valid_flat]
    y = mask.reshape(H * W)[valid_flat]

    n_valid = len(y)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    n_nodata = int(H * W - n_valid)
    print(f"Python: {platform.python_version()} | Scene: {H}x{W} ({H*W:,} px)", flush=True)
    print(f"Excluded nodata border: {n_nodata:,} px | Valid: {n_valid:,} px", flush=True)
    print(f"Positive (plastic): {n_pos:,} ({100*n_pos/n_valid:.2f}%) | Negative: {n_neg:,}\n", flush=True)

    def to_2d(vals: np.ndarray) -> np.ndarray:
        out = np.zeros(H * W, dtype=np.float32)
        out[valid_flat] = vals.astype(np.float32)
        return out.reshape(H, W)

    # ------------------------------------------------------------------
    # 1) PDF baseline — Experiment A (imbalanced 70/15/15)
    # ------------------------------------------------------------------
    t0 = time.time()
    print("--- [PDF baseline] Exp A: Imbalanced (70/15/15) ---", flush=True)
    net_a, rst_a, th_a = train_mlp(X, y, 70, 15, 15, hid_size=0, random_state=seed)
    prob_a = predict_proba_chunked(net_a, X, chunk_size=100000)
    m_a_tr = compute_metrics(y[rst_a["trainval_idx"]], prob_a[rst_a["trainval_idx"]], th_a)
    m_a_te = compute_metrics(y[rst_a["test_idx"]], prob_a[rst_a["test_idx"]], th_a, include_curves=True)
    m_a_all = compute_metrics(y, prob_a, th_a)
    print(f"HidSize={rst_a['hid_size']} | n_iter={rst_a['n_iter']} | F1-opt th={th_a:.2f} | {time.time()-t0:.1f}s", flush=True)
    print(format_metrics_line("A TrainVal", m_a_tr), flush=True)
    print(format_metrics_line("A Test    ", m_a_te), flush=True)
    print(format_metrics_line("A All     ", m_a_all), flush=True)
    print(flush=True)

    # ------------------------------------------------------------------
    # 2) PDF baseline — Experiment B (50/50 undersampling)
    # ------------------------------------------------------------------
    t0 = time.time()
    print("--- [PDF baseline] Exp B: Undersampling 50/50 ---", flush=True)
    Xb, yb, _ = undersample_balanced(X, y, random_state=seed)
    net_b, rst_b, th_b = train_mlp(Xb, yb, 70, 15, 15, hid_size=0, random_state=seed)
    prob_b_bal = predict_proba_chunked(net_b, Xb, chunk_size=100000)
    prob_b_full = predict_proba_chunked(net_b, X, chunk_size=100000)
    m_b_te = compute_metrics(yb[rst_b["test_idx"]], prob_b_bal[rst_b["test_idx"]], th_b, include_curves=True)
    m_b_bal = compute_metrics(yb, prob_b_bal, th_b)
    m_b_full = compute_metrics(y, prob_b_full, th_b)
    m_b_proj = project_to_prior(m_b_te["recall"], m_b_te["fpr_at_th"], n_pos, n_neg)
    print(f"Balanced N={len(yb):,} | HidSize={rst_b['hid_size']} | n_iter={rst_b['n_iter']} | th={th_b:.2f} | {time.time()-t0:.1f}s", flush=True)
    print(format_metrics_line("B Test (50/50)", m_b_te), flush=True)
    print(format_metrics_line("B All  (50/50)", m_b_bal), flush=True)
    print(format_metrics_line("B Full scene  ", m_b_full), flush=True)
    print(
        f"B Prior-shift projection: P={100*m_b_proj['precision']:.2f}%, "
        f"R={100*m_b_proj['recall']:.2f}%, F1={100*m_b_proj['f1']:.2f}%\n",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3) Clean mode — explicit 70 / 15 / 15 split (zero test leakage)
    # ------------------------------------------------------------------
    tr_idx, va_idx, te_idx = _three_way_split(y, 70, 15, 15, seed=seed)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[va_idx], y[va_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    t0 = time.time()
    print("--- [Clean mode] A-Clean: Imbalanced (no test leakage) ---", flush=True)
    net_ac, rst_ac, th_ac = train_mlp_clean(X_tr, y_tr, X_va, y_va, hid_size=0, random_state=seed)
    prob_ac_va = predict_proba_chunked(net_ac, X_va, chunk_size=100000)
    th_ac_fine = best_f1_threshold(y_va, prob_ac_va, delta=0.01)
    prob_ac_te = predict_proba_chunked(net_ac, X_te, chunk_size=100000)
    prob_ac_full = predict_proba_chunked(net_ac, X, chunk_size=100000)
    m_ac_te = compute_metrics(y_te, prob_ac_te, th_ac, include_curves=True)
    m_ac_te_fine = compute_metrics(y_te, prob_ac_te, th_ac_fine)
    m_ac_full = compute_metrics(y, prob_ac_full, th_ac)
    print(f"HidSize={rst_ac['hid_size']} | n_iter={rst_ac['n_iter']} | th={th_ac:.2f} (fine={th_ac_fine:.2f}) | {time.time()-t0:.1f}s", flush=True)
    print(format_metrics_line("A-Clean Test       ", m_ac_te), flush=True)
    print(format_metrics_line("A-Clean Test (0.01)", m_ac_te_fine), flush=True)
    print(format_metrics_line("A-Clean Full       ", m_ac_full), flush=True)
    print(flush=True)

    # 4) Clean mode — B-Clean (50/50 on train only)
    t0 = time.time()
    print("--- [Clean mode] B-Clean: 50/50 Undersampling on train only ---", flush=True)
    X_tr_b, y_tr_b, _ = undersample_balanced(X_tr, y_tr, random_state=seed)
    net_bc, rst_bc, th_bc = train_mlp_clean(X_tr_b, y_tr_b, X_va, y_va, hid_size=0, random_state=seed)
    prob_bc_va = predict_proba_chunked(net_bc, X_va, chunk_size=100000)
    th_bc_fine = best_f1_threshold(y_va, prob_bc_va, delta=0.01)
    prob_bc_te = predict_proba_chunked(net_bc, X_te, chunk_size=100000)
    prob_bc_full = predict_proba_chunked(net_bc, X, chunk_size=100000)
    m_bc_te = compute_metrics(y_te, prob_bc_te, th_bc)
    m_bc_te_fine = compute_metrics(y_te, prob_bc_te, th_bc_fine)
    m_bc_full = compute_metrics(y, prob_bc_full, th_bc)
    print(f"Train bal N={len(y_tr_b):,} | HidSize={rst_bc['hid_size']} | th={th_bc:.2f} (fine={th_bc_fine:.2f}) | {time.time()-t0:.1f}s", flush=True)
    print(format_metrics_line("B-Clean Test       ", m_bc_te), flush=True)
    print(format_metrics_line("B-Clean Test (0.01)", m_bc_te_fine), flush=True)
    print(format_metrics_line("B-Clean Full       ", m_bc_full), flush=True)
    print(flush=True)

    # 5) Clean mode — C-SMOTE (Slide 16 hybrid k=3 + SMOTE on train only)
    t0 = time.time()
    print("--- [Clean mode] C-SMOTE: Hybrid (k=3 + SMOTE on train only) ---", flush=True)
    X_tr_c, y_tr_c = hybrid_balance(X_tr, y_tr, k=3, method="smote", random_state=seed)
    net_c, rst_c, th_c = train_mlp_clean(X_tr_c, y_tr_c, X_va, y_va, hid_size=0, random_state=seed)
    prob_c_va = predict_proba_chunked(net_c, X_va, chunk_size=100000)
    th_c_fine = best_f1_threshold(y_va, prob_c_va, delta=0.01)
    prob_c_te = predict_proba_chunked(net_c, X_te, chunk_size=100000)
    prob_c_full = predict_proba_chunked(net_c, X, chunk_size=100000)
    m_c_te = compute_metrics(y_te, prob_c_te, th_c, include_curves=True)
    m_c_te_fine = compute_metrics(y_te, prob_c_te, th_c_fine)
    m_c_full = compute_metrics(y, prob_c_full, th_c)
    print(f"Train hybrid N={len(y_tr_c):,} | HidSize={rst_c['hid_size']} | th={th_c:.2f} (fine={th_c_fine:.2f}) | {time.time()-t0:.1f}s", flush=True)
    print(format_metrics_line("C-SMOTE Test       ", m_c_te), flush=True)
    print(format_metrics_line("C-SMOTE Test (0.01)", m_c_te_fine), flush=True)
    print(format_metrics_line("C-SMOTE Full       ", m_c_full), flush=True)
    print(flush=True)

    # 6) Geographic spatial split: Train on West (El Ejido), test on unseen East (Almeria city)
    t0 = time.time()
    print(f"--- [Spatial Split] Train West (col < {split_col}) -> Test East (Almeria city) ---", flush=True)
    _, cols_2d = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    col_valid = cols_2d.reshape(H * W)[valid_flat]
    west_idx = np.flatnonzero(col_valid < split_col)
    east_idx = np.flatnonzero(col_valid >= split_col)
    w_tr_rel, w_va_rel = train_test_split(
        np.arange(len(west_idx)),
        test_size=0.15,
        stratify=y[west_idx],
        random_state=seed,
    )
    X_w_tr, y_w_tr = X[west_idx[w_tr_rel]], y[west_idx[w_tr_rel]]
    X_w_va, y_w_va = X[west_idx[w_va_rel]], y[west_idx[w_va_rel]]
    X_e_te, y_e_te = X[east_idx], y[east_idx]
    net_sp, rst_sp, th_sp = train_mlp_clean(X_w_tr, y_w_tr, X_w_va, y_w_va, hid_size=0, random_state=seed)
    prob_sp_full = predict_proba_chunked(net_sp, X, chunk_size=100000)
    m_sp_va = compute_metrics(y_w_va, prob_sp_full[west_idx[w_va_rel]], th_sp)
    m_sp_east = compute_metrics(y_e_te, prob_sp_full[east_idx], th_sp, include_curves=True)
    print(
        f"West N={len(west_idx):,} (pos={100*y[west_idx].mean():.2f}%) | "
        f"East N={len(east_idx):,} (pos={100*y_e_te.mean():.2f}%) | "
        f"HidSize={rst_sp['hid_size']} | th={th_sp:.2f} | {time.time()-t0:.1f}s",
        flush=True,
    )
    print(format_metrics_line("Spatial West-Val ", m_sp_va), flush=True)
    print(format_metrics_line("Spatial East-Test", m_sp_east), flush=True)
    print(flush=True)

    # Save visualizations
    rgb = _make_almeria_rgb(img)
    prob_a_2d = to_2d(prob_a)
    prob_b_2d = to_2d(prob_b_full)
    prob_c_2d = to_2d(prob_c_full)
    prob_ac_2d = to_2d(prob_ac_full)
    prob_sp_2d = to_2d(prob_sp_full)

    dash_path = FIGURES_DIR / "almeria_dashboard.png"
    _save_almeria_dashboard(
        rgb=rgb,
        mask=mask,
        valid_2d=valid_2d,
        prob_a_2d=prob_a_2d,
        th_a=th_a,
        m_a=m_a_all,
        prob_b_2d=prob_b_2d,
        th_b=th_b,
        m_b_full=m_b_full,
        prob_c_2d=prob_c_2d,
        th_c=th_c,
        m_c_full=m_c_full,
        roc_items=[
            ("A Test", m_a_te),
            ("B Test (50/50)", m_b_te),
            ("C-SMOTE Test", m_c_te),
            ("Spatial East", m_sp_east),
        ],
        save_path=dash_path,
    )

    err_path = FIGURES_DIR / "almeria_error_map.png"
    _save_error_map(
        rgb=rgb,
        mask=mask,
        valid_2d=valid_2d,
        pred_a=(prob_ac_2d > th_ac).astype(np.int64),
        pred_sp=(prob_sp_2d > th_sp).astype(np.int64),
        split_col=split_col,
        m_a=m_ac_full,
        m_sp_east=m_sp_east,
        save_path=err_path,
    )

    summary = {
        "python_version": platform.python_version(),
        "scene": "Sentinel-2 L2A Almeria (2026-12-28)",
        "H": H,
        "W": W,
        "n_total": int(H * W),
        "n_nodata_excluded": n_nodata,
        "n_valid": n_valid,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "pos_rate": n_pos / n_valid,
        "elapsed_sec": time.time() - t0_all,
        "exp_A_pdf_baseline": {
            "hid_size": rst_a["hid_size"], "n_iter": rst_a["n_iter"], "threshold": th_a,
            "trainval": strip_curves(m_a_tr), "test": strip_curves(m_a_te), "all": strip_curves(m_a_all),
        },
        "exp_B_pdf_baseline": {
            "hid_size": rst_b["hid_size"], "n_iter": rst_b["n_iter"], "threshold": th_b,
            "n_balanced": len(yb),
            "test_balanced": strip_curves(m_b_te), "all_balanced": strip_curves(m_b_bal),
            "full_scene": strip_curves(m_b_full), "prior_shift_projection": m_b_proj,
        },
        "exp_A_clean": {
            "hid_size": rst_ac["hid_size"], "n_iter": rst_ac["n_iter"],
            "threshold": th_ac, "threshold_fine": th_ac_fine,
            "test": strip_curves(m_ac_te), "test_fine": strip_curves(m_ac_te_fine),
            "full_scene": strip_curves(m_ac_full),
        },
        "exp_B_clean": {
            "hid_size": rst_bc["hid_size"], "n_iter": rst_bc["n_iter"],
            "threshold": th_bc, "threshold_fine": th_bc_fine,
            "n_train_balanced": len(y_tr_b),
            "test": strip_curves(m_bc_te), "test_fine": strip_curves(m_bc_te_fine),
            "full_scene": strip_curves(m_bc_full),
        },
        "exp_C_smote": {
            "hid_size": rst_c["hid_size"], "n_iter": rst_c["n_iter"],
            "threshold": th_c, "threshold_fine": th_c_fine,
            "n_train_hybrid": len(y_tr_c),
            "test": strip_curves(m_c_te), "test_fine": strip_curves(m_c_te_fine),
            "full_scene": strip_curves(m_c_full),
        },
        "spatial_split": {
            "split_col": split_col,
            "west_n": int(len(west_idx)), "west_pos_rate": float(y[west_idx].mean()),
            "east_n": int(len(east_idx)), "east_pos_rate": float(y_e_te.mean()),
            "hid_size": rst_sp["hid_size"], "n_iter": rst_sp["n_iter"], "threshold": th_sp,
            "west_val": strip_curves(m_sp_va), "east_test": strip_curves(m_sp_east),
        },
    }

    out_json = OUTPUT_DIR / "almeria_python_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved figure: {dash_path}", flush=True)
    print(f"Saved figure: {err_path}", flush=True)
    print(f"Saved summary: {out_json}", flush=True)
    print(f"Total elapsed: {time.time()-t0_all:.1f}s", flush=True)
    print("=== Real Almeria pipeline finished ===", flush=True)
    return summary


if __name__ == "__main__":
    run_almeria()
