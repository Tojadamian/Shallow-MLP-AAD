"""Real-scene Sentinel-2 L2A Almeria pipeline (3.82M pixels, 10 bands)."""

import json
import platform
import time
from typing import Dict

import numpy as np

from .almeria_experiments import run_almeria_baseline_and_clean
from .almeria_extensions import run_almeria_smote, run_almeria_spatial_split
from .config import FIGURES_DIR, OUTPUT_DIR
from .data_real import ALMERIA_DIR, find_almeria_band_paths, load_real_sentinel2
from .evaluate import strip_curves
from .mlp_utils import three_way_split
from .visualize_almeria import make_almeria_rgb, save_almeria_dashboard, save_error_map

__all__ = ["ALMERIA_DIR", "find_almeria_band_paths", "run_almeria", "valid_rgb_mask"]


def valid_rgb_mask(img: np.ndarray) -> np.ndarray:
    """Return True for pixels where at least one RGB band (B02, B03, B04) is positive."""
    return np.any(img[:, :, :3] > 0.0, axis=-1)


def run_almeria(seed: int = 42, split_col: int = 1800) -> Dict[str, object]:
    """Load real Sentinel-2 Almeria bands + mask, run all experiments, save outputs."""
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

    # Exclude nodata border pixels where all three RGB bands (B02, B03, B04) are zero
    valid_2d = valid_rgb_mask(img)
    valid_flat = valid_2d.reshape(H * W)
    X = img.reshape(H * W, 10)[valid_flat]
    y = mask.reshape(H * W)[valid_flat]

    n_valid, n_pos, n_neg = len(y), int(np.sum(y == 1)), int(np.sum(y == 0))
    n_nodata = int(H * W - n_valid)
    print(f"Python: {platform.python_version()} | Scene: {H}x{W} ({H*W:,} px)", flush=True)
    print(f"Excluded nodata border: {n_nodata:,} px | Valid: {n_valid:,} px", flush=True)
    print(f"Positive (plastic): {n_pos:,} ({100*n_pos/n_valid:.2f}%) | Negative: {n_neg:,}\n", flush=True)

    # Build stratified 70/15/15 split and run core, SMOTE, and geographic spatial suites
    tr_idx, va_idx, te_idx = three_way_split(y, 70, 15, 15, seed=seed)
    core = run_almeria_baseline_and_clean(X, y, tr_idx, va_idx, te_idx, seed=seed)
    smote = run_almeria_smote(X, y, tr_idx, va_idx, te_idx, seed=seed)
    sp = run_almeria_spatial_split(X, y, H, W, valid_flat, split_col=split_col, seed=seed)

    rst_a, th_a, prob_a, m_a_tr, m_a_te, m_a_all = core["a"]
    rst_b, th_b, prob_b_full, n_bal, m_b_te, m_b_bal, m_b_full, m_b_proj = core["b"]
    rst_ac, th_ac, th_ac_fine, prob_ac_full, m_ac_te, m_ac_te_fine, m_ac_full = core["ac"]
    rst_bc, th_bc, th_bc_fine, n_tr_b, m_bc_te, m_bc_te_fine, m_bc_full = core["bc"]

    def to_2d(vals: np.ndarray) -> np.ndarray:
        """Scatter valid-pixel predictions back onto the full (H, W) scene grid."""
        out = np.zeros(H * W, dtype=np.float32)
        out[valid_flat] = vals.astype(np.float32)
        return out.reshape(H, W)

    # Generate dashboard and color-coded error maps
    rgb = make_almeria_rgb(img)
    dash_path = FIGURES_DIR / "almeria_dashboard.png"
    save_almeria_dashboard(
        rgb=rgb, mask=mask, valid_2d=valid_2d,
        prob_a_2d=to_2d(prob_a), th_a=th_a, m_a=m_a_all,
        prob_b_2d=to_2d(prob_b_full), th_b=th_b, m_b_full=m_b_full,
        prob_c_2d=to_2d(smote["prob_full"]), th_c=smote["th"], m_c_full=smote["full"],
        roc_items=[("A Test", m_a_te), ("B Test (50/50)", m_b_te), ("C-SMOTE Test", smote["test"]), ("Spatial East", sp["east_test"])],
        save_path=dash_path,
    )

    err_path = FIGURES_DIR / "almeria_error_map.png"
    save_error_map(
        rgb=rgb, mask=mask, valid_2d=valid_2d,
        pred_a=(to_2d(prob_ac_full) > th_ac).astype(np.int64),
        pred_sp=(to_2d(sp["prob_full"]) > sp["th"]).astype(np.int64),
        split_col=split_col, m_a=m_ac_full, m_sp_east=sp["east_test"],
        save_path=err_path,
    )

    summary = {
        "python_version": platform.python_version(),
        "scene": "Sentinel-2 L2A Almeria (2026-12-28)",
        "H": H, "W": W, "n_total": int(H * W), "n_nodata_excluded": n_nodata,
        "n_valid": n_valid, "n_pos": n_pos, "n_neg": n_neg, "pos_rate": n_pos / n_valid,
        "elapsed_sec": time.time() - t0_all,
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
            "hid_size": rst_ac["hid_size"], "n_iter": rst_ac["n_iter"],
            "threshold": th_ac, "threshold_fine": th_ac_fine,
            "test": strip_curves(m_ac_te), "test_fine": strip_curves(m_ac_te_fine), "full_scene": strip_curves(m_ac_full),
        },
        "exp_B_clean": {
            "hid_size": rst_bc["hid_size"], "n_iter": rst_bc["n_iter"],
            "threshold": th_bc, "threshold_fine": th_bc_fine, "n_train_balanced": n_tr_b,
            "test": strip_curves(m_bc_te), "test_fine": strip_curves(m_bc_te_fine), "full_scene": strip_curves(m_bc_full),
        },
        "exp_C_smote": {
            "hid_size": smote["rst"]["hid_size"], "n_iter": smote["rst"]["n_iter"],
            "threshold": smote["th"], "threshold_fine": smote["th_fine"], "n_train_hybrid": smote["n_train_hybrid"],
            "test": strip_curves(smote["test"]), "test_fine": strip_curves(smote["test_fine"]), "full_scene": strip_curves(smote["full"]),
        },
        "spatial_split": {
            "split_col": split_col, "west_n": sp["west_n"], "west_pos_rate": sp["west_pos_rate"],
            "east_n": sp["east_n"], "east_pos_rate": sp["east_pos_rate"],
            "hid_size": sp["rst"]["hid_size"], "n_iter": sp["rst"]["n_iter"], "threshold": sp["th"],
            "west_val": strip_curves(sp["west_val"]), "east_test": strip_curves(sp["east_test"]),
        },
    }

    # Save all Almeria experiment metrics as JSON
    out_json = OUTPUT_DIR / "almeria_python_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved figure: {dash_path}\nSaved figure: {err_path}\nSaved summary: {out_json}", flush=True)
    print(f"Total elapsed: {time.time()-t0_all:.1f}s\n=== Real Almeria pipeline finished ===", flush=True)
    return summary


if __name__ == "__main__":
    run_almeria()
