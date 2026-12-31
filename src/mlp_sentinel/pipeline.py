"""Command-line pipeline reproducing and extending Lab 02 on synthetic data."""

import argparse
import json
import platform
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import (
    DATA_DIR,
    FIGURES_DIR,
    OUTPUT_DIR,
    ExperimentConfig,
    default_synthetic_configs,
)
from .data import flat_to_map, generate_synthetic_scene, load_synthetic_csv
from .evaluate import strip_curves
from .synthetic_experiments import run_synthetic_suite
from .visualize import plot_python_dashboard, plot_training_and_comparison


def _build_comparison_rows(res: Dict[str, object]) -> List[Tuple[str, float, float, float]]:
    """Collect full-scene (Precision, Recall, F1) tuples for MATLAB and Python runs."""
    rows: List[Tuple[str, float, float, float]] = []
    # Include MATLAB metrics if run_lab02.m has already exported matlab_summary.json
    matlab_json = OUTPUT_DIR / "matlab_summary.json"
    if matlab_json.exists():
        with matlab_json.open("r", encoding="utf-8") as f:
            ms = json.load(f)
        rows.append(("MATLAB A\n(Imbal.)", ms["exp_A"]["all"]["precision"], ms["exp_A"]["all"]["recall"], ms["exp_A"]["all"]["f1"]))
        rows.append(("MATLAB B\n(50/50->Full)", ms["exp_B"]["full_scene"]["precision"], ms["exp_B"]["full_scene"]["recall"], ms["exp_B"]["full_scene"]["f1"]))

    m_a_all = res["a"][5]
    m_b_full = res["b"][6]
    m_ac_full = res["ac"][3]
    m_bc_full = res["bc"][4]
    m_c_full = res["c"][5]
    m_r_full = res["r"][4]
    rows.extend([
        ("Py A\n(Baseline)", m_a_all["precision"], m_a_all["recall"], m_a_all["f1"]),
        ("Py B\n(50/50->Full)", m_b_full["precision"], m_b_full["recall"], m_b_full["f1"]),
        ("Py A-Clean\n(No leak)", m_ac_full["precision"], m_ac_full["recall"], m_ac_full["f1"]),
        ("Py B-Clean\n(Train 50/50)", m_bc_full["precision"], m_bc_full["recall"], m_bc_full["f1"]),
        ("Py C-SMOTE\n(k=3)", m_c_full["precision"], m_c_full["recall"], m_c_full["f1"]),
        ("Py C-Rep\n(k=3)", m_r_full["precision"], m_r_full["recall"], m_r_full["f1"]),
    ])
    return rows


def run_all_experiments(
    data_csv: Path = DATA_DIR / "synthetic_s2.csv",
    seed: int = 42,
    configs: Optional[Dict[str, ExperimentConfig]] = None,
) -> Dict[str, object]:
    """Execute synthetic Lab 02 experiments, save figures, and write JSON summary."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load shared MATLAB CSV when present; otherwise generate synthetic scene in Python
    data = load_synthetic_csv(data_csv) if data_csv.exists() else generate_synthetic_scene(seed=seed)
    X, y = np.asarray(data["X"], dtype=np.float32), np.asarray(data["y"], dtype=np.int64)
    H, W = int(data["H"]), int(data["W"])
    img, mask = np.asarray(data["img"], dtype=np.float32), np.asarray(data["mask"], dtype=np.int64)
    n_pos, n_neg = int(np.sum(y == 1)), int(np.sum(y == 0))
    print("=== Lab 02 Python Pipeline ===")
    print(f"Python: {platform.python_version()} | Source: {data['source']}")
    print(f"Dataset: {len(y)} samples ({H}x{W}), 10 bands, pos={n_pos} ({100*n_pos/len(y):.2f}%), neg={n_neg}\n")

    # Run all six Lab 02 configurations (baseline, clean, and hybrid balancing)
    exp_configs = configs if configs is not None else default_synthetic_configs(seed=seed)
    res = run_synthetic_suite(X, y, seed=seed, configs=exp_configs)
    rst_a, th_a, prob_a, m_a_tr, m_a_te, m_a_all = res["a"]
    rst_b, th_b, prob_b_full, n_bal, m_b_te, m_b_bal, m_b_full, m_b_proj = res["b"]
    rst_ac, th_ac, m_ac_te, m_ac_full = res["ac"]
    rst_bc, th_bc, n_tr_b, m_bc_te, m_bc_full = res["bc"]
    rst_c, th_c, prob_c_full, n_tr_c, m_c_te, m_c_full = res["c"]
    rst_r, th_r, n_tr_r, m_r_te, m_r_full = res["r"]

    # Save visual dashboard and MATLAB-vs-Python comparison plots
    dash_path = FIGURES_DIR / "python_lab02_dashboard.png"
    plot_python_dashboard(
        img=img, mask=mask,
        prob_a=flat_to_map(prob_a, data), th_a=th_a, m_a_all=m_a_all,
        prob_b=flat_to_map(prob_b_full, data), th_b=th_b, m_b_full=m_b_full,
        prob_c=flat_to_map(prob_c_full, data), th_c=th_c, m_c_full=m_c_full,
        roc_items=[("A Test", m_a_te), ("B Test (50/50)", m_b_te), ("C-SMOTE Test", m_c_te)],
        save_path=dash_path,
    )

    comp_path = FIGURES_DIR / "matlab_vs_python_comparison.png"
    plot_training_and_comparison(
        loss_curves={
            "Py A (Imbal.)": rst_a["loss_curve"],
            "Py B (50/50)": rst_b["loss_curve"],
            "Py A-Clean": rst_ac["loss_curve"],
            "Py C-SMOTE": rst_c["loss_curve"],
        },
        comparison_rows=_build_comparison_rows(res),
        save_path=comp_path,
    )

    summary = {
        "python_version": platform.python_version(),
        "data_source": str(data["source"]),
        "seed": seed,
        "dataset": {"H": H, "W": W, "n_samples": len(y), "n_pos": n_pos, "n_neg": n_neg, "pos_rate": n_pos / len(y)},
        "exp_A_pdf_baseline": {
            "hid_size": rst_a["hid_size"], "n_iter": rst_a["n_iter"], "threshold": th_a,
            "trainval": strip_curves(m_a_tr), "test": strip_curves(m_a_te), "all": strip_curves(m_a_all),
        },
        "exp_B_pdf_baseline": {
            "hid_size": rst_b["hid_size"], "n_iter": rst_b["n_iter"], "threshold": th_b, "n_balanced": n_bal,
            "test_balanced": strip_curves(m_b_te), "all_balanced": strip_curves(m_b_bal),
            "full_scene": strip_curves(m_b_full), "prior_shift_projection": m_b_proj,
        },
        "exp_A_clean": {
            "hid_size": rst_ac["hid_size"], "n_iter": rst_ac["n_iter"], "threshold": th_ac,
            "test": strip_curves(m_ac_te), "full_scene": strip_curves(m_ac_full),
        },
        "exp_B_clean": {
            "hid_size": rst_bc["hid_size"], "n_iter": rst_bc["n_iter"], "threshold": th_bc, "n_train_balanced": n_tr_b,
            "test": strip_curves(m_bc_te), "full_scene": strip_curves(m_bc_full),
        },
        "exp_C_smote": {
            "hid_size": rst_c["hid_size"], "n_iter": rst_c["n_iter"], "threshold": th_c, "n_train_hybrid": n_tr_c,
            "test": strip_curves(m_c_te), "full_scene": strip_curves(m_c_full),
        },
        "exp_C_replicate": {
            "hid_size": rst_r["hid_size"], "n_iter": rst_r["n_iter"], "threshold": th_r, "n_train_hybrid": n_tr_r,
            "test": strip_curves(m_r_te), "full_scene": strip_curves(m_r_full),
        },
    }

    # Write machine-readable JSON summary for parity checks
    out_json = OUTPUT_DIR / "python_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved figure: {dash_path}")
    print(f"Saved figure: {comp_path}")
    print(f"Saved summary: {out_json}")
    print("=== Python pipeline finished ===")
    return summary


def main() -> None:
    """Parse CLI arguments and run the synthetic Lab 02 pipeline."""
    parser = argparse.ArgumentParser(description="Run Lab 02 Sentinel-2 MLP experiments in Python.")
    parser.add_argument("--csv", type=Path, default=DATA_DIR / "synthetic_s2.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_all_experiments(data_csv=args.csv, seed=args.seed)


if __name__ == "__main__":
    main()
