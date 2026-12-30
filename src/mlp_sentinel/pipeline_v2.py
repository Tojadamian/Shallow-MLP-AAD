"""Controlled v2 MLP ablation pipeline on real Sentinel-2 L2A Almeria data."""

import platform
import time
from typing import Dict, Tuple

import numpy as np

from .calibration import (
    apply_calibrator,
    postprocess_mask,
    saerens_sld_adjust,
    tune_postprocess,
)
from .config import FIGURES_DIR, OUTPUT_DIR
from .data_real import ALMERIA_DIR, find_almeria_band_paths, load_real_sentinel2
from .evaluate import compute_metrics, format_metrics_line, predict_proba_chunked
from .features import compute_spatial_features, compute_spectral_features
from .mlp_utils import three_way_split
from .mlp_v2 import train_mlp_v2
from .pipeline_almeria import valid_rgb_mask
from .spatial_eval import make_west_spatial_split
from .train_mlp import train_mlp_clean
from .v2_reporting import save_v2_artifacts


def _eval_split(
    pipe,
    th: float,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_east: np.ndarray,
    y_east: np.ndarray,
    label: str,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    """Evaluate raw probabilities on Spatial-Val and untouched East Test."""
    p_val = predict_proba_chunked(pipe, X_val, chunk_size=100000)
    p_east = predict_proba_chunked(pipe, X_east, chunk_size=100000)
    m_val = compute_metrics(y_val, p_val, th)
    m_east = compute_metrics(y_east, p_east, th, include_curves=True)
    print(format_metrics_line(f"{label} West-Val ", m_val), flush=True)
    print(format_metrics_line(f"{label} East-Test", m_east), flush=True)
    return m_val, m_east


def run_almeria_v2(seed: int = 42, split_col: int = 1800) -> Dict[str, object]:
    """Run controlled v1 -> v2 MLP ablation on real Almeria and save outputs."""
    t0_all = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Lab 02 Improved MLP (v2) Ablation on Real Almeria ===", flush=True)
    data = load_real_sentinel2(find_almeria_band_paths(ALMERIA_DIR), ALMERIA_DIR / "mask.png")
    img = np.asarray(data["img"], dtype=np.float32)
    mask = np.asarray(data["mask"], dtype=np.int64)
    H, W = int(data["H"]), int(data["W"])
    valid_2d = valid_rgb_mask(img)

    # Spatial block split inside West (5-px buffer removes 5x5 window overlap); East untouched
    sp = make_west_spatial_split(H, W, valid_2d, split_col=split_col, buffer_px=5)
    tr_2d, va_2d, ea_2d = sp["train_2d"], sp["val_2d"], sp["east_2d"]
    y_tr, y_va, y_ea = mask[tr_2d], mask[va_2d], mask[ea_2d]
    print(
        f"Python {platform.python_version()} | Train={len(y_tr):,} ({100*y_tr.mean():.2f}% pos) | "
        f"Spatial-Val={len(y_va):,} ({100*y_va.mean():.2f}% pos) | East={len(y_ea):,} ({100*y_ea.mean():.2f}% pos)\n",
        flush=True,
    )

    # Step 0: v1 Baseline MLP on the exact same spatial split (fair baseline)
    t0 = time.time()
    print("--- Step 0: v1 Baseline MLP (HidSize=2, tanh, MinMaxScaler, 10 raw bands) ---", flush=True)
    net_v1, rst_v1, th_v1 = train_mlp_clean(img[tr_2d], y_tr, img[va_2d], y_va, hid_size=0, random_state=seed)
    m0_val, m0_ea = _eval_split(net_v1, th_v1, img[va_2d], y_va, img[ea_2d], y_ea, "v1")
    prob_v1_full = predict_proba_chunked(net_v1, img.reshape(-1, 10), chunk_size=100000).reshape(H, W)
    print(f"Step 0 done in {time.time()-t0:.1f}s (HidSize={rst_v1['hid_size']}, th={th_v1:.2f})\n", flush=True)

    # Step 1: v2 Scaling + Architecture on the same 10 raw bands
    t0 = time.time()
    print("--- Step 1: v2 Scale + Arch (Clip+RobustScaler, (64,32) ReLU, 10 raw bands) ---", flush=True)
    p1, _, th1, _, r1 = train_mlp_v2(img[tr_2d], y_tr, img[va_2d], y_va, random_state=seed)
    m1_val, m1_ea = _eval_split(p1, th1, img[va_2d], y_va, img[ea_2d], y_ea, "S1")
    print(f"Step 1 done in {time.time()-t0:.1f}s (n_iter={r1['n_iter']}, th={th1:.3f})\n", flush=True)

    # Step 2: Add 10 verified Sentinel-2 spectral indices (10 -> 20 features)
    t0 = time.time()
    print("--- Step 2: + 10 Spectral Indices (20 features, (64,32) ReLU) ---", flush=True)
    spec_img = compute_spectral_features(img)
    p2, _, th2, _, r2 = train_mlp_v2(spec_img[tr_2d], y_tr, spec_img[va_2d], y_va, random_state=seed)
    m2_val, m2_ea = _eval_split(p2, th2, spec_img[va_2d], y_va, spec_img[ea_2d], y_ea, "S2")
    print(f"Step 2 done in {time.time()-t0:.1f}s (n_iter={r2['n_iter']}, th={th2:.3f})\n", flush=True)

    # Pure-spectral random 70/15/15 check (no spatial windows -> no neighbor leakage)
    t0 = time.time()
    print("--- Random 70/15/15 Check (v2 Spectral, 20 features) ---", flush=True)
    X_spec_v, y_v = spec_img[valid_2d], mask[valid_2d]
    rtr, rva, rte = three_way_split(y_v, 70, 15, 15, seed=seed)
    p2r, _, th2r, _, _ = train_mlp_v2(X_spec_v[rtr], y_v[rtr], X_spec_v[rva], y_v[rva], random_state=seed)
    m2_rand = compute_metrics(y_v[rte], predict_proba_chunked(p2r, X_spec_v[rte], chunk_size=100000), th2r)
    print(format_metrics_line("S2 Random-Test", m2_rand), f"| {time.time()-t0:.1f}s\n", flush=True)
    del X_spec_v, p2r

    # Step 3: Add 24 vectorized 3x3 & 5x5 local spatial features (20 -> 44 features)
    t0 = time.time()
    print("--- Step 3: + Local 3x3/5x5 Spatial Context (44 features, 5-px buffer) ---", flush=True)
    spat_img = compute_spatial_features(spec_img)
    del spec_img
    p3, cal3, th3_raw, th3_cal, r3 = train_mlp_v2(spat_img[tr_2d], y_tr, spat_img[va_2d], y_va, random_state=seed)
    m3_val, m3_ea = _eval_split(p3, th3_raw, spat_img[va_2d], y_va, spat_img[ea_2d], y_ea, "S3")
    print(f"Step 3 done in {time.time()-t0:.1f}s (n_iter={r3['n_iter']}, th_raw={th3_raw:.3f})\n", flush=True)

    # Step 4: Isotonic calibration on Spatial-Val (+ unsupervised SLD EM diagnostic)
    print("--- Step 4: + Isotonic Calibration (val-fit) + SLD Diagnostic ---", flush=True)
    prob_raw = predict_proba_chunked(p3, spat_img.reshape(-1, spat_img.shape[-1]), chunk_size=100000).reshape(H, W)
    prob_cal = apply_calibrator(cal3, prob_raw.ravel()).reshape(H, W)
    m4_val = compute_metrics(y_va, prob_cal[va_2d], th3_cal)
    m4_ea = compute_metrics(y_ea, prob_cal[ea_2d], th3_cal, include_curves=True)
    # Diagnostic only: test pure label-shift SLD EM under West->East covariate shift
    p_sld, pi_hat_ea, sld_iters = saerens_sld_adjust(prob_cal[ea_2d], pi_train=float(y_va.mean()))
    m_sld_ea = compute_metrics(y_ea, p_sld, th3_cal)
    print(format_metrics_line("S4 West-Cal ", m4_val), flush=True)
    print(format_metrics_line("S4 East-Cal ", m4_ea), flush=True)
    print(f"SLD EM diag ({sld_iters} iters): est={100*pi_hat_ea:.2f}% (true={100*y_ea.mean():.2f}%), F1={100*m_sld_ea['f1']:.2f}%\n", flush=True)

    # Step 5: Validation-tuned morphological post-processing on calibrated Step 4 mask
    print("--- Step 5: + Validation-Tuned Morphological Cleaning (Final v2) ---", flush=True)
    morph_cfg = tune_postprocess(prob_cal, mask, valid_2d, va_2d, th3_cal)
    pred_v2 = postprocess_mask(
        prob_cal > th3_cal, valid_2d,
        use_open=bool(morph_cfg["use_open"]), use_close=bool(morph_cfg["use_close"]),
        min_pixels=int(morph_cfg["min_pixels"]),
    )
    m5_val = compute_metrics(y_va, pred_v2[va_2d].astype(np.float32), 0.5)
    m5_ea = compute_metrics(y_ea, pred_v2[ea_2d].astype(np.float32), 0.5)
    m5_ea["roc_auc"], m5_ea["pr_auc"] = m4_ea["roc_auc"], m4_ea["pr_auc"]
    print(f"Val-tuned morphology: {morph_cfg}", flush=True)
    print(format_metrics_line("S5 West-Final", m5_val), flush=True)
    print(format_metrics_line("S5 East-Final", m5_ea), "\n", flush=True)

    results = {
        "rst_v1": rst_v1, "th_v1": th_v1, "m0_val": m0_val, "m0_ea": m0_ea,
        "r1": r1, "m1_val": m1_val, "m1_ea": m1_ea,
        "r2": r2, "m2_val": m2_val, "m2_ea": m2_ea, "m2_rand": m2_rand,
        "r3": r3, "m3_val": m3_val, "m3_ea": m3_ea,
        "th3_cal": th3_cal, "m4_val": m4_val, "m4_ea": m4_ea,
        "pi_hat_ea": pi_hat_ea, "sld_iters": sld_iters, "m_sld_ea": m_sld_ea,
        "morph_cfg": morph_cfg, "m5_val": m5_val, "m5_ea": m5_ea,
    }
    return save_v2_artifacts(
        img=img, mask=mask, valid_2d=valid_2d,
        pred_v1=((prob_v1_full > th_v1) & valid_2d).astype(np.int64), pred_v2=pred_v2,
        results=results, seed=seed, split_col=split_col, elapsed_sec=time.time() - t0_all,
    )


if __name__ == "__main__":
    run_almeria_v2()
