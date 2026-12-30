"""Command-line pipeline reproducing and extending Lab 02 in Python."""

import argparse
import json
import platform
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

from .balancing import hybrid_balance, undersample_balanced
from .config import DATA_DIR, FIGURES_DIR, OUTPUT_DIR
from .data import flat_to_map, generate_synthetic_scene, load_synthetic_csv
from .evaluate import (
    compute_metrics,
    format_metrics_line,
    predict_proba_chunked,
    project_to_prior,
    strip_curves,
)
from .train_mlp import train_mlp, train_mlp_clean
from .visualize import plot_python_dashboard, plot_training_and_comparison


def _three_way_split(
    y: np.ndarray,
    train_rate: float = 70.0,
    val_rate: float = 15.0,
    test_rate: float = 15.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stratified 70 / 15 / 15 index split with no overlap."""
    idx = np.arange(len(y))
    total = float(train_rate + val_rate + test_rate)
    train_idx, rest_idx = train_test_split(
        idx,
        test_size=(val_rate + test_rate) / total,
        stratify=y,
        random_state=seed,
    )
    val_rel = val_rate / (val_rate + test_rate)
    val_idx, test_idx = train_test_split(
        rest_idx,
        test_size=1.0 - val_rel,
        stratify=y[rest_idx],
        random_state=seed,
    )
    return train_idx, val_idx, test_idx


def run_all_experiments(
    data_csv: Path = DATA_DIR / "synthetic_s2.csv",
    seed: int = 42,
) -> Dict[str, object]:
    """Execute PDF baseline, clean leakage-free, and hybrid-balancing experiments."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if data_csv.exists():
        data = load_synthetic_csv(data_csv)
    else:
        data = generate_synthetic_scene(seed=seed)

    X = np.asarray(data["X"], dtype=np.float32)
    y = np.asarray(data["y"], dtype=np.int64)
    H, W = int(data["H"]), int(data["W"])
    img = np.asarray(data["img"], dtype=np.float32)
    mask = np.asarray(data["mask"], dtype=np.int64)

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    print("=== Lab 02 Python Pipeline ===")
    print(f"Python: {platform.python_version()} | Source: {data['source']}")
    print(f"Dataset: {len(y)} samples ({H}x{W}), 10 bands, pos={n_pos} ({100*n_pos/len(y):.2f}%), neg={n_neg}\n")

    # ------------------------------------------------------------------
    # 1) PDF baseline — Experiment A (imbalanced, 70/15/15, double train)
    # ------------------------------------------------------------------
    print("--- [PDF baseline] Experiment A: Imbalanced (70/15/15) ---")
    net_a, rst_a, th_a = train_mlp(X, y, train_rate=70, val_rate=15, test_rate=15, hid_size=0, random_state=seed)
    prob_a = predict_proba_chunked(net_a, X)
    m_a_tr = compute_metrics(y[rst_a["trainval_idx"]], prob_a[rst_a["trainval_idx"]], th_a)
    m_a_te = compute_metrics(y[rst_a["test_idx"]], prob_a[rst_a["test_idx"]], th_a, include_curves=True)
    m_a_all = compute_metrics(y, prob_a, th_a)
    print(f"HidSize={rst_a['hid_size']} | n_iter={rst_a['n_iter']} | F1-opt th={th_a:.2f}")
    print(format_metrics_line("A TrainVal", m_a_tr))
    print(format_metrics_line("A Test    ", m_a_te))
    print(format_metrics_line("A All     ", m_a_all))
    print()

    # ------------------------------------------------------------------
    # 2) PDF baseline — Experiment B (50/50 undersampling)
    # ------------------------------------------------------------------
    print("--- [PDF baseline] Experiment B: Undersampling 50/50 ---")
    Xb, yb, _ = undersample_balanced(X, y, random_state=seed)
    net_b, rst_b, th_b = train_mlp(Xb, yb, train_rate=70, val_rate=15, test_rate=15, hid_size=0, random_state=seed)
    prob_b_bal = predict_proba_chunked(net_b, Xb)
    prob_b_full = predict_proba_chunked(net_b, X)
    m_b_te = compute_metrics(yb[rst_b["test_idx"]], prob_b_bal[rst_b["test_idx"]], th_b, include_curves=True)
    m_b_bal = compute_metrics(yb, prob_b_bal, th_b)
    m_b_full = compute_metrics(y, prob_b_full, th_b)
    m_b_proj = project_to_prior(m_b_te["recall"], m_b_te["fpr_at_th"], n_pos, n_neg)
    print(f"Balanced N={len(yb)} | HidSize={rst_b['hid_size']} | n_iter={rst_b['n_iter']} | F1-opt th={th_b:.2f}")
    print(format_metrics_line("B Test (50/50) ", m_b_te))
    print(format_metrics_line("B All  (50/50) ", m_b_bal))
    print(format_metrics_line("B Full scene   ", m_b_full))
    print(
        f"B Prior-shift projection: P={100*m_b_proj['precision']:.2f}%, "
        f"R={100*m_b_proj['recall']:.2f}%, F1={100*m_b_proj['f1']:.2f}%"
    )
    print()

    # ------------------------------------------------------------------
    # 3) Clean mode (no test leakage) — explicit 70 / 15 / 15 split
    # ------------------------------------------------------------------
    train_idx, val_idx, test_idx = _three_way_split(y, 70, 15, 15, seed=seed)
    X_tr, y_tr = X[train_idx], y[train_idx]
    X_va, y_va = X[val_idx], y[val_idx]
    X_te, y_te = X[test_idx], y[test_idx]

    print("--- [Clean mode] A-Clean: Imbalanced (no test leakage) ---")
    net_ac, rst_ac, th_ac = train_mlp_clean(X_tr, y_tr, X_va, y_va, hid_size=0, random_state=seed)
    prob_ac_te = predict_proba_chunked(net_ac, X_te)
    prob_ac_full = predict_proba_chunked(net_ac, X)
    m_ac_te = compute_metrics(y_te, prob_ac_te, th_ac, include_curves=True)
    m_ac_full = compute_metrics(y, prob_ac_full, th_ac)
    print(f"HidSize={rst_ac['hid_size']} | n_iter={rst_ac['n_iter']} | Val F1-opt th={th_ac:.2f}")
    print(format_metrics_line("A-Clean Test", m_ac_te))
    print(format_metrics_line("A-Clean Full", m_ac_full))
    print()

    print("--- [Clean mode] B-Clean: 50/50 Undersampling on train only ---")
    X_tr_b, y_tr_b, _ = undersample_balanced(X_tr, y_tr, random_state=seed)
    net_bc, rst_bc, th_bc = train_mlp_clean(X_tr_b, y_tr_b, X_va, y_va, hid_size=0, random_state=seed)
    prob_bc_te = predict_proba_chunked(net_bc, X_te)
    prob_bc_full = predict_proba_chunked(net_bc, X)
    m_bc_te = compute_metrics(y_te, prob_bc_te, th_bc)
    m_bc_full = compute_metrics(y, prob_bc_full, th_bc)
    print(f"Train bal N={len(y_tr_b)} | HidSize={rst_bc['hid_size']} | Val F1-opt th={th_bc:.2f}")
    print(format_metrics_line("B-Clean Test", m_bc_te))
    print(format_metrics_line("B-Clean Full", m_bc_full))
    print()

    # ------------------------------------------------------------------
    # 4) Optional Slide 16: Hybrid balancing (k=3 + SMOTE / replication)
    # ------------------------------------------------------------------
    print("--- [Clean mode] C-SMOTE: Hybrid (k=3 + SMOTE on train only) ---")
    X_tr_c, y_tr_c = hybrid_balance(X_tr, y_tr, k=3, method="smote", random_state=seed)
    net_c, rst_c, th_c = train_mlp_clean(X_tr_c, y_tr_c, X_va, y_va, hid_size=0, random_state=seed)
    prob_c_te = predict_proba_chunked(net_c, X_te)
    prob_c_full = predict_proba_chunked(net_c, X)
    m_c_te = compute_metrics(y_te, prob_c_te, th_c, include_curves=True)
    m_c_full = compute_metrics(y, prob_c_full, th_c)
    print(f"Train hybrid N={len(y_tr_c)} | HidSize={rst_c['hid_size']} | Val F1-opt th={th_c:.2f}")
    print(format_metrics_line("C-SMOTE Test", m_c_te))
    print(format_metrics_line("C-SMOTE Full", m_c_full))
    print()

    print("--- [Clean mode] C-Rep: Hybrid (k=3 + replicate on train only) ---")
    X_tr_r, y_tr_r = hybrid_balance(X_tr, y_tr, k=3, method="replicate", random_state=seed)
    net_r, rst_r, th_r = train_mlp_clean(X_tr_r, y_tr_r, X_va, y_va, hid_size=0, random_state=seed)
    prob_r_te = predict_proba_chunked(net_r, X_te)
    prob_r_full = predict_proba_chunked(net_r, X)
    m_r_te = compute_metrics(y_te, prob_r_te, th_r)
    m_r_full = compute_metrics(y, prob_r_full, th_r)
    print(f"Train hybrid N={len(y_tr_r)} | HidSize={rst_r['hid_size']} | Val F1-opt th={th_r:.2f}")
    print(format_metrics_line("C-Rep Test  ", m_r_te))
    print(format_metrics_line("C-Rep Full  ", m_r_full))
    print()

    # Load MATLAB summary if available for comparison chart
    matlab_summary = None
    matlab_json = OUTPUT_DIR / "matlab_summary.json"
    if matlab_json.exists():
        with matlab_json.open("r", encoding="utf-8") as f:
            matlab_summary = json.load(f)

    # Save figures
    dash_path = FIGURES_DIR / "python_lab02_dashboard.png"
    plot_python_dashboard(
        img=img,
        mask=mask,
        prob_a=flat_to_map(prob_a, data),
        th_a=th_a,
        m_a_all=m_a_all,
        prob_b=flat_to_map(prob_b_full, data),
        th_b=th_b,
        m_b_full=m_b_full,
        prob_c=flat_to_map(prob_c_full, data),
        th_c=th_c,
        m_c_full=m_c_full,
        roc_items=[
            ("A Test", m_a_te),
            ("B Test (50/50)", m_b_te),
            ("C-SMOTE Test", m_c_te),
        ],
        save_path=dash_path,
    )

    comp_rows: List[Tuple[str, float, float, float]] = []
    if matlab_summary is not None:
        comp_rows.append((
            "MATLAB A\n(Imbal.)",
            matlab_summary["exp_A"]["all"]["precision"],
            matlab_summary["exp_A"]["all"]["recall"],
            matlab_summary["exp_A"]["all"]["f1"],
        ))
        comp_rows.append((
            "MATLAB B\n(50/50->Full)",
            matlab_summary["exp_B"]["full_scene"]["precision"],
            matlab_summary["exp_B"]["full_scene"]["recall"],
            matlab_summary["exp_B"]["full_scene"]["f1"],
        ))
    comp_rows.extend([
        ("Py A\n(Baseline)", m_a_all["precision"], m_a_all["recall"], m_a_all["f1"]),
        ("Py B\n(50/50->Full)", m_b_full["precision"], m_b_full["recall"], m_b_full["f1"]),
        ("Py A-Clean\n(No leak)", m_ac_full["precision"], m_ac_full["recall"], m_ac_full["f1"]),
        ("Py B-Clean\n(Train 50/50)", m_bc_full["precision"], m_bc_full["recall"], m_bc_full["f1"]),
        ("Py C-SMOTE\n(k=3)", m_c_full["precision"], m_c_full["recall"], m_c_full["f1"]),
        ("Py C-Rep\n(k=3)", m_r_full["precision"], m_r_full["recall"], m_r_full["f1"]),
    ])

    comp_path = FIGURES_DIR / "matlab_vs_python_comparison.png"
    plot_training_and_comparison(
        loss_curves={
            "Py A (Imbal.)": rst_a["loss_curve"],
            "Py B (50/50)": rst_b["loss_curve"],
            "Py A-Clean": rst_ac["loss_curve"],
            "Py C-SMOTE": rst_c["loss_curve"],
        },
        comparison_rows=comp_rows,
        save_path=comp_path,
    )

    summary = {
        "python_version": platform.python_version(),
        "data_source": str(data["source"]),
        "seed": seed,
        "dataset": {
            "H": H,
            "W": W,
            "n_samples": len(y),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "pos_rate": n_pos / len(y),
        },
        "exp_A_pdf_baseline": {
            "hid_size": rst_a["hid_size"],
            "n_iter": rst_a["n_iter"],
            "threshold": th_a,
            "trainval": strip_curves(m_a_tr),
            "test": strip_curves(m_a_te),
            "all": strip_curves(m_a_all),
        },
        "exp_B_pdf_baseline": {
            "hid_size": rst_b["hid_size"],
            "n_iter": rst_b["n_iter"],
            "threshold": th_b,
            "n_balanced": len(yb),
            "test_balanced": strip_curves(m_b_te),
            "all_balanced": strip_curves(m_b_bal),
            "full_scene": strip_curves(m_b_full),
            "prior_shift_projection": m_b_proj,
        },
        "exp_A_clean": {
            "hid_size": rst_ac["hid_size"],
            "n_iter": rst_ac["n_iter"],
            "threshold": th_ac,
            "test": strip_curves(m_ac_te),
            "full_scene": strip_curves(m_ac_full),
        },
        "exp_B_clean": {
            "hid_size": rst_bc["hid_size"],
            "n_iter": rst_bc["n_iter"],
            "threshold": th_bc,
            "n_train_balanced": len(y_tr_b),
            "test": strip_curves(m_bc_te),
            "full_scene": strip_curves(m_bc_full),
        },
        "exp_C_smote": {
            "hid_size": rst_c["hid_size"],
            "n_iter": rst_c["n_iter"],
            "threshold": th_c,
            "n_train_hybrid": len(y_tr_c),
            "test": strip_curves(m_c_te),
            "full_scene": strip_curves(m_c_full),
        },
        "exp_C_replicate": {
            "hid_size": rst_r["hid_size"],
            "n_iter": rst_r["n_iter"],
            "threshold": th_r,
            "n_train_hybrid": len(y_tr_r),
            "test": strip_curves(m_r_te),
            "full_scene": strip_curves(m_r_full),
        },
    }

    out_json = OUTPUT_DIR / "python_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved figure: {dash_path}")
    print(f"Saved figure: {comp_path}")
    print(f"Saved summary: {out_json}")
    print("=== Python pipeline finished ===")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lab 02 Sentinel-2 MLP experiments in Python.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=DATA_DIR / "synthetic_s2.csv",
        help="Path to synthetic_s2.csv exported by MATLAB.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()
    run_all_experiments(data_csv=args.csv, seed=args.seed)


if __name__ == "__main__":
    main()
