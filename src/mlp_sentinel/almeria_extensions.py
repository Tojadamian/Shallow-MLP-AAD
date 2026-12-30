"""Extended Almeria experiments: hybrid SMOTE balancing and West-to-East spatial split."""

import time
from typing import Dict

import numpy as np
from sklearn.model_selection import train_test_split

from .balancing import hybrid_balance
from .evaluate import compute_metrics, format_metrics_line, predict_proba_chunked
from .train_mlp import best_f1_threshold, train_mlp_clean


def run_almeria_smote(
    X: np.ndarray,
    y: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    te_idx: np.ndarray,
    seed: int = 42,
) -> Dict[str, object]:
    """Run Slide 16 hybrid balancing (k=3 + SMOTE on train only) on Almeria."""
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_va, y_va = X[va_idx], y[va_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    t0 = time.time()
    print("--- [Clean mode] C-SMOTE: Hybrid (k=3 + SMOTE on train only) ---", flush=True)
    # Balance only the training split; keep validation and test at real class prevalence
    X_tr_c, y_tr_c = hybrid_balance(X_tr, y_tr, k=3, method="smote", random_state=seed)
    net_c, rst_c, th_c = train_mlp_clean(X_tr_c, y_tr_c, X_va, y_va, hid_size=0, random_state=seed)
    th_c_fine = best_f1_threshold(y_va, predict_proba_chunked(net_c, X_va, chunk_size=100000), delta=0.01)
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

    return {
        "rst": rst_c,
        "th": th_c,
        "th_fine": th_c_fine,
        "n_train_hybrid": len(y_tr_c),
        "prob_full": prob_c_full,
        "test": m_c_te,
        "test_fine": m_c_te_fine,
        "full": m_c_full,
    }


def run_almeria_spatial_split(
    X: np.ndarray,
    y: np.ndarray,
    H: int,
    W: int,
    valid_flat: np.ndarray,
    split_col: int = 1800,
    seed: int = 42,
) -> Dict[str, object]:
    """Train on West (El Ejido, col < split_col) and test on unseen East (Almeria city)."""
    t0 = time.time()
    print(f"--- [Spatial Split] Train West (col < {split_col}) -> Test East (Almeria city) ---", flush=True)
    # Split strictly by image column so West (El Ejido) and East (Almeria city) never share pixels
    _, cols_2d = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    col_valid = cols_2d.reshape(H * W)[valid_flat]
    west_idx = np.flatnonzero(col_valid < split_col)
    east_idx = np.flatnonzero(col_valid >= split_col)

    # Hold out 15% of West pixels for validation/thresholding; keep East completely unseen
    w_tr_rel, w_va_rel = train_test_split(
        np.arange(len(west_idx)),
        test_size=0.15,
        stratify=y[west_idx],
        random_state=seed,
    )
    X_w_tr, y_w_tr = X[west_idx[w_tr_rel]], y[west_idx[w_tr_rel]]
    X_w_va, y_w_va = X[west_idx[w_va_rel]], y[west_idx[w_va_rel]]
    y_e_te = y[east_idx]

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

    return {
        "split_col": split_col,
        "west_n": int(len(west_idx)),
        "west_pos_rate": float(y[west_idx].mean()),
        "east_n": int(len(east_idx)),
        "east_pos_rate": float(y_e_te.mean()),
        "rst": rst_sp,
        "th": th_sp,
        "prob_full": prob_sp_full,
        "west_val": m_sp_va,
        "east_test": m_sp_east,
    }
