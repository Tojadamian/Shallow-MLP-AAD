"""Unit tests for real Sentinel-2 data loading, nodata filtering, and visualization."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mlp_sentinel.config import BAND_NAMES
from mlp_sentinel.data_real import (
    _resize_to_shape,
    find_almeria_band_paths,
    load_real_sentinel2,
)
from mlp_sentinel.pipeline_almeria import valid_rgb_mask
from mlp_sentinel.visualize import make_cyan_overlay, make_rgb
from mlp_sentinel.visualize_almeria import (
    make_almeria_rgb,
    save_almeria_dashboard,
    save_error_map,
)


def _write_test_bands(folder: Path, h_10m: int = 8, w_10m: int = 10) -> dict:
    """Create 10 synthetic single-band TIFF files (mix of 10 m and 20 m grids)."""
    band_paths = {}
    bands_10m = {"B2", "B3", "B4", "B8"}
    for idx, name in enumerate(BAND_NAMES):
        h, w = (h_10m, w_10m) if name in bands_10m else (h_10m // 2, w_10m // 2)
        arr = np.full((h, w), (idx + 1) * 0.05, dtype=np.float32)
        path = folder / f"2026-12-28_S2_{name}.tiff"
        Image.fromarray(arr).save(path)
        band_paths[name] = path
    return band_paths


def test_resize_to_shape():
    src = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    up = _resize_to_shape(src, 4, 6)
    assert up.shape == (4, 6)
    assert up[0, 0] == 1.0 and up[0, -1] == 2.0
    assert up[-1, 0] == 3.0 and up[-1, -1] == 4.0

    down = _resize_to_shape(up, 2, 2)
    assert down.shape == (2, 2)
    assert np.array_equal(down, src)

    same = _resize_to_shape(src, 2, 2)
    assert np.array_equal(same, src)


def test_load_real_sentinel2_masks_and_resizing(tmp_path: Path):
    band_paths = _write_test_bands(tmp_path, h_10m=6, w_10m=6)

    # Anti-aliased uint8 PNG mask in [0, 255]: threshold must be > 127
    raw_u8 = np.tile(np.array([0, 10, 127, 128, 200, 255], dtype=np.uint8), (6, 1))
    mask_u8_path = tmp_path / "mask_u8.png"
    Image.fromarray(raw_u8).save(mask_u8_path)

    loaded_u8 = load_real_sentinel2(band_paths, mask_u8_path)
    assert loaded_u8["H"] == 6 and loaded_u8["W"] == 6
    assert loaded_u8["img"].shape == (6, 6, 10)
    assert loaded_u8["X"].shape == (36, 10)
    assert loaded_u8["mask"][0].tolist() == [0, 0, 0, 1, 1, 1]

    # Binary [0, 1] float mask: threshold must fall back to > 0.5
    raw_f = np.tile(np.array([0.0, 0.2, 0.5, 0.6, 0.9, 1.0], dtype=np.float32), (6, 1))
    mask_f_path = tmp_path / "mask_float.tiff"
    Image.fromarray(raw_f).save(mask_f_path)
    loaded_f = load_real_sentinel2(band_paths, mask_f_path)
    assert loaded_f["mask"][0].tolist() == [0, 0, 0, 1, 1, 1]

    # No mask provided -> all-zero mask; missing band -> ValueError
    loaded_none = load_real_sentinel2(band_paths, None)
    assert loaded_none["mask"].sum() == 0
    with pytest.raises(ValueError, match="Missing required Sentinel-2 bands"):
        load_real_sentinel2({"B2": band_paths["B2"]}, None)


def test_find_almeria_band_paths(tmp_path: Path):
    tags = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12")
    for tag in tags:
        (tmp_path / f"2026-12-28_Sentinel-2_L2A_{tag}_(Raw).tiff").write_bytes(b"ok")

    found = find_almeria_band_paths(tmp_path)
    assert list(found.keys()) == list(BAND_NAMES)
    assert found["B2"].name.endswith("_B02_(Raw).tiff")
    assert found["B8A"].name.endswith("_B8A_(Raw).tiff")

    # Missing band must raise FileNotFoundError
    found["B12"].unlink()
    with pytest.raises(FileNotFoundError):
        find_almeria_band_paths(tmp_path)

    # Duplicate band must also raise FileNotFoundError
    (tmp_path / "2026-12-28_Sentinel-2_L2A_B12_(Raw).tiff").write_bytes(b"ok")
    (tmp_path / "2026-12-29_Sentinel-2_L2A_B12_(Raw).tiff").write_bytes(b"dup")
    with pytest.raises(FileNotFoundError):
        find_almeria_band_paths(tmp_path)


def test_rgb_nodata_border_filtering():
    img = np.zeros((2, 4, 10), dtype=np.float32)
    # (0, 0): all 10 bands zero -> nodata (False)
    # (0, 1): RGB zero, 20 m bands positive (left-edge border artifact) -> nodata (False)
    img[0, 1, 3:] = 0.25
    # (0, 2): only B2 positive -> valid (True)
    img[0, 2, 0] = 0.05
    # (0, 3): only B4 positive -> valid (True)
    img[0, 3, 2] = 0.12
    # Row 1: normal valid pixels
    img[1, :, :3] = 0.20

    valid = valid_rgb_mask(img)
    assert valid.shape == (2, 4)
    assert valid[0].tolist() == [False, False, True, True]
    assert valid[1].tolist() == [True, True, True, True]


def test_make_rgb_make_almeria_rgb_and_cyan_overlay():
    img = np.zeros((2, 2, 10), dtype=np.float32)
    img[0, 0, :3] = [0.09, 0.18, 0.27]  # B2=0.09, B3=0.18, B4=0.27
    img[0, 1, :3] = [0.50, 0.50, 0.50]  # saturates above clip limit

    rgb = make_rgb(img, scale=0.45)
    assert rgb.shape == (2, 2, 3)
    assert np.allclose(rgb[0, 0], [0.27 / 0.45, 0.18 / 0.45, 0.09 / 0.45])
    assert np.allclose(rgb[0, 1], [1.0, 1.0, 1.0])

    rgb_alm = make_almeria_rgb(img)
    expected_00 = np.power(np.clip(np.array([0.27, 0.18, 0.09]) * 3.0, 0.0, 1.0), 1.0 / 1.15)
    assert np.allclose(rgb_alm[0, 0], expected_00)
    assert np.allclose(rgb_alm[0, 1], [1.0, 1.0, 1.0])

    rgb_orig = rgb.copy()
    det = np.array([[True, False], [False, True]])
    overlay = make_cyan_overlay(rgb, det, alpha=0.5)
    assert np.array_equal(rgb, rgb_orig)  # input not mutated
    assert np.allclose(overlay[0, 1], rgb[0, 1])
    assert np.allclose(overlay[1, 1], [0.0, 0.5, 0.5])


def test_almeria_plots_save_cleanly(tmp_path: Path):
    h, w = 30, 50
    rgb = np.full((h, w, 3), 0.3, dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.int64)
    mask[5:15, 5:20] = 1
    valid_2d = np.ones((h, w), dtype=bool)
    prob = np.where(mask == 1, 0.85, 0.10).astype(np.float32)
    m = {"precision": 0.9, "recall": 0.85, "f1": 0.87, "roc_auc": 0.98,
         "fpr": np.array([0.0, 0.1, 1.0]), "tpr": np.array([0.0, 0.9, 1.0])}

    dash_path = tmp_path / "dash.png"
    save_almeria_dashboard(rgb, mask, valid_2d, prob, 0.5, m, prob, 0.5, m, prob, 0.5, m, [("A", m)], dash_path)
    err_path = tmp_path / "err.png"
    save_error_map(rgb, mask, valid_2d, (prob > 0.5).astype(np.int64), (prob > 0.5).astype(np.int64), 35, m, m, err_path)
    assert dash_path.exists() and dash_path.stat().st_size > 1000
    assert err_path.exists() and err_path.stat().st_size > 1000
