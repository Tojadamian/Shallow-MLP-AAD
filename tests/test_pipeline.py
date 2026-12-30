"""Unit tests and PDF-reference checks for mlp_sentinel."""

import numpy as np
import pytest

from mlp_sentinel.balancing import hybrid_balance, undersample_balanced
from mlp_sentinel.config import DATA_DIR, PDF_REFERENCE
from mlp_sentinel.data import flat_to_map, generate_synthetic_scene, load_synthetic_csv
from mlp_sentinel.evaluate import compute_metrics, project_to_prior
from mlp_sentinel.train_mlp import best_f1_threshold, train_mlp, train_mlp_clean


def test_theoretical_logic_gates():
    inputs = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=float)
    step = lambda v: (v >= 0).astype(int)

    y_or = step(-0.5 + inputs @ np.array([1.0, 1.0]))
    y_and = step(-1.5 + inputs @ np.array([1.0, 1.0]))
    y_xor = step(-0.5 + np.column_stack([y_or, y_and]) @ np.array([1.0, -1.0]))

    assert y_or.tolist() == [0, 1, 1, 1]
    assert y_and.tolist() == [0, 0, 0, 1]
    assert y_xor.tolist() == [0, 1, 1, 0]


def test_best_f1_threshold_basic_and_degenerate():
    y = np.array([0, 0, 0, 1, 1, 1])
    prob = np.array([0.05, 0.15, 0.25, 0.65, 0.80, 0.95])
    th = best_f1_threshold(y, prob, delta=0.1)
    assert 0.2 <= th <= 0.6

    # All zeros -> F1 undefined everywhere -> fallback 0.5
    assert best_f1_threshold(np.zeros(4, dtype=int), np.full(4, 0.2)) == 0.5


def test_pdf_reference_prior_shift():
    ref = PDF_REFERENCE["slide15_balanced_test"]
    tpr = ref["TP"] / (ref["TP"] + ref["FN"])
    fpr = ref["FP"] / (ref["FP"] + ref["TN"])
    proj = project_to_prior(tpr, fpr, pos_count=108400, neg_count=3240500)
    assert proj["precision"] == pytest.approx(0.5020, abs=0.002)
    assert proj["f1"] == pytest.approx(0.6641, abs=0.002)


def test_balancing_methods():
    data = generate_synthetic_scene(seed=7, H=80, W=80)
    X, y = data["X"], data["y"]
    n_pos = int(y.sum())
    assert n_pos > 0

    Xb, yb, _ = undersample_balanced(X, y, random_state=7)
    assert int((yb == 0).sum()) == int((yb == 1).sum()) == n_pos

    Xs, ys = hybrid_balance(X, y, k=2, method="smote", random_state=7)
    assert int((ys == 0).sum()) == int((ys == 1).sum()) == min(int((y == 0).sum()), 2 * n_pos)
    assert not np.isnan(Xs).any()

    Xr, yr = hybrid_balance(X, y, k=2, method="replicate", random_state=7)
    assert int((yr == 0).sum()) == int((yr == 1).sum()) == min(int((y == 0).sum()), 2 * n_pos)


def test_train_mlp_baseline_and_clean():
    data = generate_synthetic_scene(seed=1, H=80, W=80)
    X, y = data["X"], data["y"]

    net, rst, th = train_mlp(X, y, 70, 15, 15, hid_size=0, random_state=1)
    assert rst["hid_size"] >= 2
    assert 0.0 < th <= 1.0
    m = compute_metrics(y[rst["test_idx"]], net.predict_proba(X[rst["test_idx"]])[:, 1], th)
    assert m["roc_auc"] > 0.90

    # Clean mode smoke test
    n_tr = int(0.7 * len(y))
    n_va = int(0.85 * len(y))
    net_c, rst_c, th_c = train_mlp_clean(
        X[:n_tr], y[:n_tr], X[n_tr:n_va], y[n_tr:n_va], hid_size=0, random_state=1
    )
    assert rst_c["hid_size"] >= 2
    assert 0.0 < th_c <= 1.0


def test_matlab_csv_loads_if_present():
    csv_path = DATA_DIR / "synthetic_s2.csv"
    if not csv_path.exists():
        pytest.skip("MATLAB synthetic_s2.csv not generated yet.")
    data = load_synthetic_csv(csv_path)
    assert data["X"].shape == (40000, 10)
    assert data["img"].shape == (200, 200, 10)
    assert data["mask"].shape == (200, 200)
    assert int(data["y"].sum()) == 1584
    # Regression test: MATLAB column-major CSV must map back without transposing
    assert np.array_equal(flat_to_map(data["y"], data), data["mask"])
