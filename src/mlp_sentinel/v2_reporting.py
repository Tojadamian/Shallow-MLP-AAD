"""Result reporting, plotting, and JSON serialization for the v2 MLP ablation."""

import json
import platform
from typing import Dict

import numpy as np

from .config import FIGURES_DIR, OUTPUT_DIR
from .evaluate import strip_curves
from .visualize_almeria import make_almeria_rgb
from .visualize_v2 import save_v2_ablation_plot, save_v2_comparison_maps


def save_v2_artifacts(
    img: np.ndarray,
    mask: np.ndarray,
    valid_2d: np.ndarray,
    pred_v1: np.ndarray,
    pred_v2: np.ndarray,
    results: Dict[str, object],
    seed: int,
    split_col: int,
    elapsed_sec: float,
) -> Dict[str, object]:
    """Generate both v2 comparison figures and write almeria_mlp_v2_summary.json."""
    # Load HistGradientBoosting East score as an external tree reference line
    hgb_east: Dict[str, object] = {}
    bench_json = OUTPUT_DIR / "almeria_model_benchmark.json"
    if bench_json.exists():
        bench = json.loads(bench_json.read_text(encoding="utf-8"))
        hgb_east = (
            bench.get("spatial_split", {})
            .get("models", {})
            .get("hist_gradient_boosting", {})
            .get("test", {})
        )

    m0_ea = results["m0_ea"]
    m1_ea = results["m1_ea"]
    m2_ea = results["m2_ea"]
    m3_ea = results["m3_ea"]
    m4_ea = results["m4_ea"]
    m5_ea = results["m5_ea"]

    # Plot ablation bar chart + zoomed East ROC curves
    ablation_path = FIGURES_DIR / "almeria_mlp_v2_ablation.png"
    save_v2_ablation_plot(
        steps=[
            ("v1 Base\n(Hid=2)", m0_ea),
            ("S1 Scale\n+ (64,32)", m1_ea),
            ("S2 +10\nIndices", m2_ea),
            ("S3 +3x3/5x5\nSpatial", m3_ea),
            ("S4 +Isotonic\nCal", m4_ea),
            ("S5 +Morph\nClean", m5_ea),
        ],
        roc_items=[
            ("v1 Baseline", m0_ea),
            ("S1 Scale+Arch", m1_ea),
            ("S2 +Indices", m2_ea),
            ("S3 +Spatial", m3_ea),
            ("S4 +Isotonic", m4_ea),
        ],
        hgb_east=hgb_east,
        save_path=ablation_path,
    )

    # Plot full-scene and zoomed East error maps (v1 vs v2)
    maps_path = FIGURES_DIR / "almeria_mlp_v2_maps.png"
    save_v2_comparison_maps(
        rgb=make_almeria_rgb(img),
        mask=mask,
        valid_2d=valid_2d,
        pred_v1=pred_v1,
        pred_v2=pred_v2,
        m_v1_east=m0_ea,
        m_v2_east=m5_ea,
        split_col=split_col,
        save_path=maps_path,
    )

    # Save full ablation metrics and config as a JSON report
    summary: Dict[str, object] = {
        "python_version": platform.python_version(),
        "seed": seed,
        "split_col": split_col,
        "buffer_px": 5,
        "elapsed_sec": elapsed_sec,
        "step0_v1_baseline": {
            "hid_size": results["rst_v1"]["hid_size"],
            "th": results["th_v1"],
            "val": strip_curves(results["m0_val"]),
            "east": strip_curves(m0_ea),
        },
        "step1_scale_arch": {
            "record": results["r1"],
            "val": strip_curves(results["m1_val"]),
            "east": strip_curves(m1_ea),
        },
        "step2_spectral": {
            "record": results["r2"],
            "val": strip_curves(results["m2_val"]),
            "east": strip_curves(m2_ea),
            "random_test": strip_curves(results["m2_rand"]),
        },
        "step3_spatial": {
            "record": results["r3"],
            "val": strip_curves(results["m3_val"]),
            "east": strip_curves(m3_ea),
        },
        "step4_isotonic_cal": {
            "cal_th": results["th3_cal"],
            "val": strip_curves(results["m4_val"]),
            "east": strip_curves(m4_ea),
            "sld_diagnostic": {
                "pi_hat": results["pi_hat_ea"],
                "iters": results["sld_iters"],
                "east": strip_curves(results["m_sld_ea"]),
            },
        },
        "step5_final_morph": {
            "morph_cfg": results["morph_cfg"],
            "val": strip_curves(results["m5_val"]),
            "east": strip_curves(m5_ea),
        },
    }

    out_json = OUTPUT_DIR / "almeria_mlp_v2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved: {ablation_path}\nSaved: {maps_path}\nSaved: {out_json}", flush=True)
    print(f"Total elapsed: {elapsed_sec:.1f}s\n=== MLP v2 ablation finished ===", flush=True)
    return summary
