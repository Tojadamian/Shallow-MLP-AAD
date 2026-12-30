"""Unit tests for the improved v2 MLP modules (features, calibration, spatial split)."""

import numpy as np
import pytest

from mlp_sentinel.calibration import (
    apply_calibrator,
    exact_pr_f1_threshold,
    fit_calibrator,
    fit_platt_calibrator,
    postprocess_mask,
    saerens_sld_adjust,
    tune_postprocess,
)
from mlp_sentinel.features import (
    SPECTRAL_NAMES,
    compute_spatial_features,
    compute_spectral_features,
)
from mlp_sentinel.mlp_v2 import PercentileClipper, train_mlp_v2
from mlp_sentinel.spatial_eval import make_spatial_blocks, make_west_spatial_split


def test_spectral_features_glint_safety_and_shapes():
    rng = np.random.default_rng(0)
    img = rng.uniform(0.02, 0.50, size=(20, 25, 10)).astype(np.float32)
    # Inject extreme specular-glint pixels > 1.0 (like real Almeria)
    img[0, 0, :] = 1.78
    img[1, 1, :] = 0.0

    spec = compute_spectral_features(img)
    assert spec.shape == (20, 25, 20)
    assert len(SPECTRAL_NAMES) == 20
    assert spec.dtype == np.float32
    assert np.isfinite(spec).all()
    assert spec[:, :, :10].max() <= 0.99 + 1e-6


def test_spatial_features_shapes_and_constant_image():
    img = np.full((15, 18, 10), 0.25, dtype=np.float32)
    spec = compute_spectral_features(img)
    spat = compute_spatial_features(spec)
    assert spat.shape == (15, 18, 44)
    assert np.isfinite(spat).all()
    # On a constant image, local std5 and diff5 must be 0 everywhere
    for k in range(6):
        std5 = spat[:, :, 20 + 4 * k + 2]
        diff5 = spat[:, :, 20 + 4 * k + 3]
        assert np.allclose(std5, 0.0, atol=1e-5)
        assert np.allclose(diff5, 0.0, atol=1e-5)


def test_percentile_clipper_and_exact_pr_threshold():
    X = np.arange(1000, dtype=np.float32).reshape(500, 2)
    X[0, 0] = 1e6
    clipper = PercentileClipper(1.0, 99.0).fit(X)
    Xt = clipper.transform(X)
    assert Xt[0, 0] < 1000.0
    assert Xt.dtype == np.float32

    y = np.array([0, 0, 0, 0, 1, 1, 1])
    p = np.array([0.05, 0.10, 0.20, 0.35, 0.70, 0.85, 0.95])
    th = exact_pr_f1_threshold(y, p)
    assert 0.35 <= th <= 0.70
    assert exact_pr_f1_threshold(np.zeros(5, dtype=int), np.full(5, 0.3)) == 0.5


def test_platt_and_saerens_sld_prior_recovery():
    # Generate calibrated probabilities under pi_train = 0.25, then shift to pi_target = 0.05
    rng = np.random.default_rng(12)
    n_pos_tr, n_neg_tr = 500, 1500
    s_pos = rng.normal(2.5, 0.8, size=n_pos_tr)
    s_neg = rng.normal(-1.5, 0.8, size=n_neg_tr)
    y_val = np.concatenate([np.ones(n_pos_tr, dtype=int), np.zeros(n_neg_tr, dtype=int)])
    p_raw = 1.0 / (1.0 + np.exp(-np.concatenate([s_pos, s_neg])))

    cal = fit_calibrator(y_val, p_raw)
    p_cal_val = apply_calibrator(cal, p_raw)
    assert abs(float(p_cal_val.mean()) - 0.25) < 0.03

    # Build unlabeled target sample with true prior 0.05 (50 pos, 950 neg)
    s_t = np.concatenate([rng.normal(2.5, 0.8, size=50), rng.normal(-1.5, 0.8, size=950)])
    p_t_cal = apply_calibrator(cal, 1.0 / (1.0 + np.exp(-s_t)))
    p_adj, pi_hat, n_it = saerens_sld_adjust(p_t_cal, pi_train=0.25)
    assert n_it >= 1
    assert abs(pi_hat - 0.05) < 0.025
    assert p_adj.mean() < p_t_cal.mean()

    # Also verify Platt fallback directly (slice spanning both classes)
    platt = fit_platt_calibrator(y_val[400:600], p_raw[400:600])
    assert apply_calibrator(platt, p_raw[:10]).shape == (10,)


def test_morphology_and_spatial_split_buffer():
    valid = np.ones((40, 40), dtype=bool)
    pred = np.zeros((40, 40), dtype=np.int64)
    pred[10:18, 10:18] = 1  # 64-pixel greenhouse block
    pred[14, 14] = 0        # 1-pixel internal hole (should close)
    pred[2, 2] = 1          # 1-pixel isolated glint (should open away)

    cleaned = postprocess_mask(pred, valid, use_open=True, use_close=True, min_pixels=8)
    assert cleaned[2, 2] == 0
    assert cleaned[14, 14] == 1
    assert cleaned[12, 12] == 1

    cfg = tune_postprocess(pred.astype(np.float32), cleaned, valid, valid, th=0.5)
    assert cfg["val_f1"] == pytest.approx(1.0)

    blocks = make_spatial_blocks(30, 50, n_rows=3, n_cols=5)
    assert blocks.min() == 0 and blocks.max() == 14

    sp = make_west_spatial_split(60, 100, np.ones((60, 100), dtype=bool), split_col=72, buffer_px=3)
    assert not np.any(sp["train_2d"] & sp["val_2d"])
    assert not np.any(sp["train_2d"] & sp["east_2d"])
    # Verify 3-px buffer immediately west of split_col has zero training pixels
    assert not np.any(sp["train_2d"][:, 69:72])


def test_train_mlp_v2_smoke():
    rng = np.random.default_rng(3)
    X_pos = rng.normal(1.2, 0.4, size=(200, 10)).astype(np.float32)
    X_neg = rng.normal(-1.2, 0.4, size=(800, 10)).astype(np.float32)
    X = np.vstack([X_pos, X_neg])
    y = np.concatenate([np.ones(200, dtype=int), np.zeros(800, dtype=int)])
    perm = rng.permutation(len(y))
    X, y = X[perm], y[perm]

    pipe, cal, raw_th, cal_th, rst = train_mlp_v2(
        X[:700], y[:700], X[700:], y[700:],
        hidden_layers=(16, 8), batch_size=64, max_iter=30, random_state=3,
    )
    assert rst["hidden_layers"] == [16, 8]
    assert 0.0 < raw_th < 1.0 and 0.0 < cal_th < 1.0
    p_val = apply_calibrator(cal, pipe.predict_proba(X[700:])[:, 1])
    assert ((p_val > cal_th).astype(int) == y[700:]).mean() > 0.90
