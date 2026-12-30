"""Data loading and synthetic Sentinel-2 scene generation."""

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import BAND_NAMES


def load_synthetic_csv(csv_path: Path) -> Dict[str, object]:
    """Load the exact CSV dataset exported by MATLAB build_dataset.m."""
    rows: List[List[float]] = []
    with Path(csv_path).open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for rec in reader:
            band_vals = [float(rec[b]) for b in BAND_NAMES]
            label = float(rec["label"])
            r_idx = float(rec["row"])
            c_idx = float(rec["col"])
            rows.append(band_vals + [label, r_idx, c_idx])

    arr = np.asarray(rows, dtype=np.float32)
    X = arr[:, :10]
    y = arr[:, 10].astype(np.int64)
    r_coords = arr[:, 11].astype(np.int64) - 1  # MATLAB is 1-indexed
    c_coords = arr[:, 12].astype(np.int64) - 1

    H = int(r_coords.max()) + 1
    W = int(c_coords.max()) + 1
    img = np.zeros((H, W, 10), dtype=np.float32)
    mask = np.zeros((H, W), dtype=np.int64)
    img[r_coords, c_coords, :] = X
    mask[r_coords, c_coords] = y

    return {
        "X": X,
        "y": y,
        "img": img,
        "mask": mask,
        "H": H,
        "W": W,
        "row_idx": r_coords,
        "col_idx": c_coords,
        "band_names": list(BAND_NAMES),
        "source": str(csv_path),
    }


def flat_to_map(values: np.ndarray, data: Dict[str, object]) -> np.ndarray:
    """Map a 1D pixel vector back to a 2D (H, W) image.

    Handles both MATLAB column-major CSV exports (via row_idx/col_idx) and
    standard NumPy row-major arrays.
    """
    H, W = int(data["H"]), int(data["W"])
    if "row_idx" in data and "col_idx" in data:
        out = np.zeros((H, W), dtype=values.dtype)
        out[data["row_idx"], data["col_idx"]] = values
        return out
    return values.reshape(H, W)


def generate_synthetic_scene(seed: int = 42, H: int = 200, W: int = 200) -> Dict[str, object]:
    """Fallback Python generator matching MATLAB build_dataset.m geometry and spectra."""
    rng = np.random.default_rng(seed)
    cc, rr = np.meshgrid(np.arange(1, W + 1), np.arange(1, H + 1))

    coast = 82.0 + 12.0 * np.sin(cc / 25.0) + 6.0 * np.cos(cc / 11.0)
    is_land = rr < coast

    cluster1 = ((rr - 56.0) / 14.0) ** 2 + ((cc - 52.0) / 22.0) ** 2 <= 1.0
    cluster2 = ((rr - 48.0) / 11.0) ** 2 + ((cc - 134.0) / 18.0) ** 2 <= 1.0
    is_plastic = is_land & (cluster1 | cluster2)

    cloud1 = ((rr - 135.0) / 16.0) ** 2 + ((cc - 150.0) / 19.0) ** 2 <= 1.0
    cloud2 = ((rr - 34.0) / 11.0) ** 2 + ((cc - 16.0) / 15.0) ** 2 <= 1.0
    urban = ((rr - 66.0) / 8.0) ** 2 + ((cc - 104.0) / 10.0) ** 2 <= 1.0
    is_bright_bg = (~is_plastic) & (cloud1 | cloud2 | urban)

    mu_water = np.array([0.07, 0.06, 0.04, 0.03, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01])
    mu_land = np.array([0.10, 0.14, 0.15, 0.19, 0.25, 0.29, 0.31, 0.30, 0.24, 0.16])
    mu_bright = np.array([0.38, 0.37, 0.36, 0.36, 0.37, 0.38, 0.39, 0.38, 0.34, 0.29])
    mu_plastic = np.array([0.42, 0.43, 0.41, 0.39, 0.38, 0.39, 0.40, 0.39, 0.27, 0.20])

    img = np.zeros((H, W, 10), dtype=np.float32)
    for b in range(10):
        band = mu_water[b] + 0.015 * rng.standard_normal((H, W))
        band[is_land] = mu_land[b] + 0.035 * rng.standard_normal(int(is_land.sum()))
        band[is_bright_bg] = mu_bright[b] + 0.055 * rng.standard_normal(int(is_bright_bg.sum()))
        band[is_plastic] = mu_plastic[b] + 0.055 * rng.standard_normal(int(is_plastic.sum()))
        img[:, :, b] = np.clip(band, 0.0, 1.0).astype(np.float32)

    mask = is_plastic.astype(np.int64)
    return {
        "X": img.reshape(H * W, 10),
        "y": mask.reshape(H * W),
        "img": img,
        "mask": mask,
        "H": H,
        "W": W,
        "band_names": list(BAND_NAMES),
        "source": f"python_synthetic_seed_{seed}",
    }


def _read_single_band(path: Path) -> np.ndarray:
    """Read a single raster band via rasterio (if installed) or Pillow."""
    try:
        import rasterio  # type: ignore

        with rasterio.open(path) as src:
            return src.read(1).astype(np.float32)
    except ImportError:
        from PIL import Image

        return np.asarray(Image.open(path), dtype=np.float32)


def _resize_to_shape(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize a 2D band to the target 10 m grid using nearest-neighbor sampling."""
    h_in, w_in = arr.shape
    r_idx = np.clip(np.round(np.linspace(0, h_in - 1, target_h)).astype(int), 0, h_in - 1)
    c_idx = np.clip(np.round(np.linspace(0, w_in - 1, target_w)).astype(int), 0, w_in - 1)
    return arr[np.ix_(r_idx, c_idx)]


def load_real_sentinel2(
    band_paths: Dict[str, Path],
    mask_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Load real Sentinel-2 band files (10 kept bands; 60 m bands are ignored).

    Parameters
    ----------
    band_paths : mapping from band name (e.g. 'B2', 'B3', ..., 'B12') to file path.
    mask_path  : optional path to a binary ground-truth mask image.
    """
    missing = [b for b in BAND_NAMES if b not in band_paths]
    if missing:
        raise ValueError(f"Missing required Sentinel-2 bands: {missing}")

    ref_band = _read_single_band(Path(band_paths["B2"]))
    target_h, target_w = ref_band.shape

    if mask_path is not None:
        mask_raw = _read_single_band(Path(mask_path))
        if mask_raw.ndim == 3:
            mask_raw = mask_raw[:, :, 0]
        if mask_raw.shape != (target_h, target_w):
            mask_raw = _resize_to_shape(mask_raw, target_h, target_w)
        mask = (mask_raw > 0.5).astype(np.int64)
    else:
        mask = np.zeros((target_h, target_w), dtype=np.int64)

    img = np.zeros((target_h, target_w, 10), dtype=np.float32)
    for i, name in enumerate(BAND_NAMES):
        band = _read_single_band(Path(band_paths[name]))
        if band.shape != (target_h, target_w):
            band = _resize_to_shape(band, target_h, target_w)
        img[:, :, i] = band

    return {
        "X": img.reshape(target_h * target_w, 10),
        "y": mask.reshape(target_h * target_w),
        "img": img,
        "mask": mask,
        "H": target_h,
        "W": target_w,
        "band_names": list(BAND_NAMES),
        "source": "real_sentinel2",
    }
