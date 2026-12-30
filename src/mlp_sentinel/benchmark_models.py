"""Benchmark off-the-shelf models against the Lab 02 MLP on Sentinel-2 Almeria."""

import json
import platform
import time
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .benchmark_plot import MODEL_ORDER, save_benchmark_figure
from .config import FIGURES_DIR, OUTPUT_DIR
from .data_real import ALMERIA_DIR, find_almeria_band_paths, load_real_sentinel2
from .evaluate import compute_metrics, format_metrics_line, predict_proba_chunked, strip_curves
from .mlp_utils import best_f1_threshold, three_way_split
from .pipeline_almeria import valid_rgb_mask


def compute_rpgi(X: np.ndarray) -> np.ndarray:
    """Compute Yang et al. (2017) RPGI: B2 / (1 - (B2 + B3 + B8) / 3)."""
    b2, b3, b8 = np.clip(X[:, 0], 0.0, 0.99), np.clip(X[:, 1], 0.0, 0.99), np.clip(X[:, 6], 0.0, 0.99)
    return (b2 / np.clip(1.0 - (b2 + b3 + b8) / 3.0, 0.05, None)).astype(np.float32)


def _run_split(
    title: str, X_tr: np.ndarray, y_tr: np.ndarray, X_va: np.ndarray, y_va: np.ndarray,
    X_te: np.ndarray, y_te: np.ndarray, seed: int = 42, rf_train_n: int = 200000,
) -> Tuple[Dict[str, Dict[str, object]], Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """Train and evaluate all four off-the-shelf baselines on one train/val/test split."""
    print(f"=== {title} ===", flush=True)
    results: Dict[str, Dict[str, object]] = {}
    curves: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    # 1) RPGI spectral index baseline (zero training; threshold tuned on validation)
    va_sc, te_sc = compute_rpgi(X_va), compute_rpgi(X_te)
    th = best_f1_threshold(y_va, va_sc, delta=0.01)
    m_va, m_te = compute_metrics(y_va, va_sc, th), compute_metrics(y_te, te_sc, th, include_curves=True)
    curves["rpgi_index"] = (m_te["fpr"], m_te["tpr"])
    results["rpgi_index"] = {
        "label": "RPGI Index (Yang 2017)", "formula": "B2 / clip(1 - (B2 + B3 + B8) / 3, 0.05, inf)",
        "train_n": 0, "threshold": th, "fit_time_sec": 0.0, "val": strip_curves(m_va), "test": strip_curves(m_te),
    }
    print(format_metrics_line(f"RPGI Index (th={th:.2f}, fit=0.0s)", m_te), flush=True)

    # 2-4) Supervised scikit-learn baselines (stratified 200k train subsample for RF)
    if len(y_tr) > rf_train_n:
        rf_idx, _ = train_test_split(np.arange(len(y_tr)), train_size=rf_train_n, stratify=y_tr, random_state=seed)
        X_rf, y_rf = X_tr[rf_idx], y_tr[rf_idx]
    else:
        X_rf, y_rf = X_tr, y_tr
    specs = [
        ("logistic_regression", "Logistic Regression", X_tr, y_tr,
         Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500, random_state=seed))])),
        ("random_forest", "Random Forest (200k)", X_rf, y_rf,
         RandomForestClassifier(n_estimators=100, max_depth=18, n_jobs=-1, random_state=seed)),
        ("hist_gradient_boosting", "HistGradientBoosting", X_tr, y_tr,
         HistGradientBoostingClassifier(max_iter=200, random_state=seed)),
    ]
    for key, label, X_fit, y_fit, clf in specs:
        t0 = time.perf_counter()
        clf.fit(X_fit, y_fit)
        fit_sec = round(time.perf_counter() - t0, 3)
        p_va = predict_proba_chunked(clf, X_va, chunk_size=100000)
        th = best_f1_threshold(y_va, p_va, delta=0.01)
        p_te = predict_proba_chunked(clf, X_te, chunk_size=100000)
        m_va, m_te = compute_metrics(y_va, p_va, th), compute_metrics(y_te, p_te, th, include_curves=True)
        curves[key] = (m_te["fpr"], m_te["tpr"])
        results[key] = {"label": label, "train_n": int(len(y_fit)), "threshold": th, "fit_time_sec": fit_sec,
                        "val": strip_curves(m_va), "test": strip_curves(m_te)}
        print(format_metrics_line(f"{label} (N={len(y_fit):,}, th={th:.2f}, {fit_sec:.1f}s)", m_te), flush=True)
    print(flush=True)
    return results, curves


def _load_saved_mlp() -> Tuple[Dict[str, object], Dict[str, object], Dict[str, object]]:
    """Load saved Lab 02 MLP numbers from outputs/almeria_python_summary.json."""
    with (OUTPUT_DIR / "almeria_python_summary.json").open("r", encoding="utf-8") as f:
        saved = json.load(f)
    ac, sp = saved["exp_A_clean"], saved["spatial_split"]
    rand = {"label": "MLP (Lab 02, HidSize=2)", "source": "almeria_python_summary.json:exp_A_clean.test_fine",
            "train_n": int(round(0.70 * saved["n_valid"])), "threshold": float(ac["threshold_fine"]),
            "fit_time_sec": None, "test": ac["test_fine"]}
    east = {"label": "MLP (Lab 02, HidSize=2)", "source": "almeria_python_summary.json:spatial_split.east_test",
            "train_n": int(round(0.85 * sp["west_n"])), "threshold": float(sp["threshold"]),
            "fit_time_sec": None, "test": sp["east_test"]}
    return rand, east, {"source": "almeria_python_summary.json", "n_valid_saved": int(saved["n_valid"])}


def _print_table(title: str, models: Dict[str, Dict[str, object]]) -> None:
    """Print a compact academic comparison table to stdout."""
    print(f"--- {title} ---\n{'Model':24s} | {'Train N':>10s} | {'Th':>4s} | {'Prec':>6s} | {'Rec':>6s} | "
          f"{'F1':>6s} | {'Acc':>6s} | {'ROC':>6s} | {'PR':>6s} | {'Fit':>5s}", flush=True)
    for key, _ in MODEL_ORDER:
        r, m = models[key], models[key]["test"]
        ft = "saved" if r["fit_time_sec"] is None else f"{r['fit_time_sec']:.1f}s"
        print(f"{str(r['label']):24s} | {r['train_n']:10,d} | {r['threshold']:4.2f} | {100*m['precision']:5.2f}% | "
              f"{100*m['recall']:5.2f}% | {100*m['f1']:5.2f}% | {100*m['accuracy']:5.2f}% | "
              f"{m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {ft:>5s}", flush=True)
    print(flush=True)


def run_benchmark(seed: int = 42, split_col: int = 1800, rf_train_n: int = 200000) -> Dict[str, object]:
    """Run all off-the-shelf benchmarks on Random and Spatial East Almeria splits."""
    t0_all = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # Load real 10-band scene and filter out zero-RGB border pixels
    data = load_real_sentinel2(find_almeria_band_paths(ALMERIA_DIR), ALMERIA_DIR / "mask.png")
    img, mask = np.asarray(data["img"], dtype=np.float32), np.asarray(data["mask"], dtype=np.int64)
    H, W = int(data["H"]), int(data["W"])
    valid_flat = valid_rgb_mask(img).reshape(H * W)
    X, y = img.reshape(H * W, 10)[valid_flat], mask.reshape(H * W)[valid_flat]

    # 1) Clean random 70/15/15 split; 2) Geographic West-to-East split
    tr, va, te = three_way_split(y, 70, 15, 15, seed=seed)
    rand_models, _ = _run_split("Random 70/15/15 Split (Clean Test)", X[tr], y[tr], X[va], y[va], X[te], y[te], seed, rf_train_n)

    _, cols_2d = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    col_valid = cols_2d.reshape(H * W)[valid_flat]
    west_idx, east_idx = np.flatnonzero(col_valid < split_col), np.flatnonzero(col_valid >= split_col)
    w_tr_rel, w_va_rel = train_test_split(np.arange(len(west_idx)), test_size=0.15, stratify=y[west_idx], random_state=seed)
    w_tr, w_va = west_idx[w_tr_rel], west_idx[w_va_rel]
    sp_models, east_curves = _run_split(
        f"Spatial Split: West (col < {split_col}) -> East Test",
        X[w_tr], y[w_tr], X[w_va], y[w_va], X[east_idx], y[east_idx], seed, rf_train_n,
    )

    # Attach saved Lab 02 MLP results, print comparison tables, and save plot + JSON
    mlp_rand, mlp_east, mlp_meta = _load_saved_mlp()
    rand_models["mlp_lab02"], sp_models["mlp_lab02"] = mlp_rand, mlp_east
    _print_table("Random Test Split Comparison (Untouched 15% Test)", rand_models)
    _print_table(f"Spatial East Test Comparison (Unseen East, col >= {split_col})", sp_models)

    fig_path = FIGURES_DIR / "almeria_model_benchmark.png"
    save_benchmark_figure(rand_models, sp_models, east_curves, fig_path)
    payload = {
        "python_version": platform.python_version(), "scene": "Sentinel-2 L2A Almeria (2026-12-28)",
        "H": H, "W": W, "n_total": int(H * W), "n_nodata_excluded": int(H * W - len(y)),
        "n_valid": int(len(y)), "n_pos": int(np.sum(y == 1)), "n_neg": int(np.sum(y == 0)),
        "pos_rate": float(np.mean(y == 1)), "seed": seed, "split_col": split_col,
        "threshold_delta": 0.01, "elapsed_sec": round(time.perf_counter() - t0_all, 2), "mlp_reference": mlp_meta,
        "random_split": {"train_n": int(len(tr)), "val_n": int(len(va)), "test_n": int(len(te)),
                         "test_pos_rate": float(np.mean(y[te] == 1)), "models": rand_models},
        "spatial_split": {"split_col": split_col, "west_train_n": int(len(w_tr)), "west_val_n": int(len(w_va)),
                          "east_test_n": int(len(east_idx)), "west_pos_rate": float(np.mean(y[west_idx] == 1)),
                          "east_pos_rate": float(np.mean(y[east_idx] == 1)), "models": sp_models},
    }
    out_json = OUTPUT_DIR / "almeria_model_benchmark.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved JSON: {out_json}\nSaved figure: {fig_path}", flush=True)
    return payload


if __name__ == "__main__":
    run_benchmark()
