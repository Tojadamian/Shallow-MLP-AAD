"""Core Almeria experiment runners: PDF baseline (A, B) and clean (A-Clean, B-Clean)."""

import time
from typing import Dict

import numpy as np

from .balancing import undersample_balanced
from .evaluate import (
    compute_metrics,
    format_metrics_line,
    predict_proba_chunked,
    project_to_prior,
)
from .train_mlp import best_f1_threshold, train_mlp, train_mlp_clean


def run_almeria_baseline_and_clean(
    X: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    seed: int = 42,
) -> Dict[str, object]:
    """Run Exp A, Exp B (PDF baseline), and A-Clean, B-Clean on real Almeria data."""
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    # 1) PDF baseline — Experiment A (imbalanced 70/15/15)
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

    # 2) PDF baseline — Experiment B (50/50 undersampling)
    t0 = time.time()
    print("--- [PDF baseline] Exp B: Undersampling 50/50 ---", flush=True)
    Xb, yb, _ = undersample_balanced(X, y, random_state=seed)
    net_b, rst_b, th_b = train_mlp(Xb, yb, 70, 15, 15, hid_size=0, random_state=seed)
    # Evaluate 50/50 model both on balanced split and full imbalanced scene to measure prior shift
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

    # 3) Clean mode — A-Clean (explicit 70/15/15 split, zero test leakage)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[va_idx], y[va_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    t0 = time.time()
    print("--- [Clean mode] A-Clean: Imbalanced (no test leakage) ---", flush=True)
    net_ac, rst_ac, th_ac = train_mlp_clean(X_tr, y_tr, X_va, y_va, hid_size=0, random_state=seed)
    # Compare coarse delta=0.1 (PDF) against fine delta=0.01 threshold on untouched test set
    th_ac_fine = best_f1_threshold(y_va, predict_proba_chunked(net_ac, X_va, chunk_size=100000), delta=0.01)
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
    th_bc_fine = best_f1_threshold(y_va, predict_proba_chunked(net_bc, X_va, chunk_size=100000), delta=0.01)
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

    return {
        "a": (rst_a, th_a, prob_a, m_a_tr, m_a_te, m_a_all),
        "b": (rst_b, th_b, prob_b_full, len(yb), m_b_te, m_b_bal, m_b_full, m_b_proj),
        "ac": (rst_ac, th_ac, th_ac_fine, prob_ac_full, m_ac_te, m_ac_te_fine, m_ac_full),
        "bc": (rst_bc, th_bc, th_bc_fine, len(y_tr_b), m_bc_te, m_bc_te_fine, m_bc_full),
    }
