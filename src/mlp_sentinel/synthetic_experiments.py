"""Experiment runners for the synthetic Lab 02 benchmark."""

from typing import Dict, Optional, Tuple

import numpy as np

from .balancing import hybrid_balance, undersample_balanced
from .config import ExperimentConfig, default_synthetic_configs
from .evaluate import (
    compute_metrics,
    format_metrics_line,
    predict_proba_chunked,
    project_to_prior,
)
from .mlp_utils import three_way_split
from .train_mlp import train_mlp, train_mlp_clean


def _balance_training_split(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    cfg: ExperimentConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply the configured balancing strategy to the training split only."""
    if cfg.balancing == "none":
        return X_tr, y_tr
    if cfg.balancing == "undersample_50_50":
        X_bal, y_bal, _ = undersample_balanced(X_tr, y_tr, random_state=cfg.random_state)
        return X_bal, y_bal
    if cfg.balancing == "hybrid":
        return hybrid_balance(
            X_tr, y_tr, k=cfg.hybrid_k, method=cfg.hybrid_method, random_state=cfg.random_state
        )
    raise ValueError(f"Unknown balancing strategy: {cfg.balancing}")


def _run_clean_experiment(
    X: np.ndarray,
    y: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    cfg: ExperimentConfig,
    label: str,
    include_curves: bool = False,
) -> Tuple[Dict[str, object], float, np.ndarray, int, Dict[str, object], Dict[str, object]]:
    """Run one leakage-free experiment configured by an ExperimentConfig instance."""
    X_fit, y_fit = _balance_training_split(X_tr, y_tr, cfg)
    net, rst, th = train_mlp_clean(
        X_fit,
        y_fit,
        X_va,
        y_va,
        hid_size=cfg.hid_size,
        random_state=cfg.random_state,
        energy_th=cfg.energy_th,
        delta=cfg.threshold_delta,
    )
    prob_full = predict_proba_chunked(net, X)
    m_te = compute_metrics(y_te, predict_proba_chunked(net, X_te), th, include_curves=include_curves)
    m_full = compute_metrics(y, prob_full, th)
    print(f"--- [Clean mode] {cfg.name} ({cfg.balancing}) ---")
    print(f"Train N={len(y_fit)} | HidSize={rst['hid_size']} | n_iter={rst['n_iter']} | Val F1-opt th={th:.2f}")
    print(format_metrics_line(f"{label} Test", m_te))
    print(format_metrics_line(f"{label} Full", m_full))
    print()
    return rst, th, prob_full, len(y_fit), m_te, m_full


def run_synthetic_suite(
    X: np.ndarray,
    y: np.ndarray,
    seed: int = 42,
    configs: Optional[Dict[str, ExperimentConfig]] = None,
) -> Dict[str, object]:
    """Run PDF baseline (A, B), clean (A-Clean, B-Clean), and hybrid (C-SMOTE, C-Rep)."""
    cfgs = configs if configs is not None else default_synthetic_configs(seed=seed)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))

    # 1) PDF baseline — Experiment A (imbalanced, 70/15/15)
    cfg_a = cfgs["a"]
    print(f"--- [PDF baseline] {cfg_a.name}: Imbalanced (70/15/15) ---")
    net_a, rst_a, th_a = train_mlp(
        X, y, cfg_a.train_rate, cfg_a.val_rate, cfg_a.test_rate,
        hid_size=cfg_a.hid_size, random_state=cfg_a.random_state,
        energy_th=cfg_a.energy_th, delta=cfg_a.threshold_delta,
    )
    prob_a = predict_proba_chunked(net_a, X)
    m_a_tr = compute_metrics(y[rst_a["trainval_idx"]], prob_a[rst_a["trainval_idx"]], th_a)
    m_a_te = compute_metrics(y[rst_a["test_idx"]], prob_a[rst_a["test_idx"]], th_a, include_curves=True)
    m_a_all = compute_metrics(y, prob_a, th_a)
    print(f"HidSize={rst_a['hid_size']} | n_iter={rst_a['n_iter']} | F1-opt th={th_a:.2f}")
    print(format_metrics_line("A TrainVal", m_a_tr))
    print(format_metrics_line("A Test    ", m_a_te))
    print(format_metrics_line("A All     ", m_a_all))
    print()

    # 2) PDF baseline — Experiment B (50/50 undersampling)
    cfg_b = cfgs["b"]
    print(f"--- [PDF baseline] {cfg_b.name}: Undersampling 50/50 ---")
    Xb, yb, _ = undersample_balanced(X, y, random_state=cfg_b.random_state)
    net_b, rst_b, th_b = train_mlp(
        Xb, yb, cfg_b.train_rate, cfg_b.val_rate, cfg_b.test_rate,
        hid_size=cfg_b.hid_size, random_state=cfg_b.random_state,
        energy_th=cfg_b.energy_th, delta=cfg_b.threshold_delta,
    )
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
        f"R={100*m_b_proj['recall']:.2f}%, F1={100*m_b_proj['f1']:.2f}%\n"
    )

    # 3) Clean mode — explicit stratified split driven by ExperimentConfig
    cfg_ac = cfgs["ac"]
    train_idx, val_idx, test_idx = three_way_split(
        y, cfg_ac.train_rate, cfg_ac.val_rate, cfg_ac.test_rate, seed=cfg_ac.random_state
    )
    X_tr, y_tr = X[train_idx], y[train_idx]
    X_va, y_va = X[val_idx], y[val_idx]
    X_te, y_te = X[test_idx], y[test_idx]

    rst_ac, th_ac, _, _, m_ac_te, m_ac_full = _run_clean_experiment(
        X, y, X_tr, y_tr, X_va, y_va, X_te, y_te, cfg_ac, "A-Clean", include_curves=True
    )
    rst_bc, th_bc, _, n_tr_b, m_bc_te, m_bc_full = _run_clean_experiment(
        X, y, X_tr, y_tr, X_va, y_va, X_te, y_te, cfgs["bc"], "B-Clean"
    )
    rst_c, th_c, prob_c_full, n_tr_c, m_c_te, m_c_full = _run_clean_experiment(
        X, y, X_tr, y_tr, X_va, y_va, X_te, y_te, cfgs["c"], "C-SMOTE", include_curves=True
    )
    rst_r, th_r, _, n_tr_r, m_r_te, m_r_full = _run_clean_experiment(
        X, y, X_tr, y_tr, X_va, y_va, X_te, y_te, cfgs["r"], "C-Rep  "
    )

    return {
        "a": (rst_a, th_a, prob_a, m_a_tr, m_a_te, m_a_all),
        "b": (rst_b, th_b, prob_b_full, len(yb), m_b_te, m_b_bal, m_b_full, m_b_proj),
        "ac": (rst_ac, th_ac, m_ac_te, m_ac_full),
        "bc": (rst_bc, th_bc, n_tr_b, m_bc_te, m_bc_full),
        "c": (rst_c, th_c, prob_c_full, n_tr_c, m_c_te, m_c_full),
        "r": (rst_r, th_r, n_tr_r, m_r_te, m_r_full),
    }
