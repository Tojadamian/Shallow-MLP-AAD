"""Real Sentinel-2 raster loading and band discovery helpers."""

from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .config import BAND_NAMES, DATA_DIR

ALMERIA_DIR = DATA_DIR / "almeria"


def _read_single_band(path: Path) -> np.ndarray:
    """Read a single raster band via rasterio (if installed) or Pillow."""
    try:
        import rasterio  # type: ignore

        with rasterio.open(path) as src:
            return src.read(1).astype(np.float32)
    except ImportError:
        from PIL import Image

        with Image.open(path) as img:
            return np.asarray(img, dtype=np.float32)


def _resize_to_shape(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize a 2D band to the reference grid using nearest-neighbor sampling."""
    # Map each target pixel index back to its nearest source pixel coordinate
    h_in, w_in = arr.shape
    r_idx = np.clip(np.round(np.linspace(0, h_in - 1, target_h)).astype(int), 0, h_in - 1)
    c_idx = np.clip(np.round(np.linspace(0, w_in - 1, target_w)).astype(int), 0, w_in - 1)
    return arr[np.ix_(r_idx, c_idx)]


def find_almeria_band_paths(folder: Path = ALMERIA_DIR) -> Dict[str, Path]:
    """Locate the 10 raw Sentinel-2 L2A band TIFFs inside data/almeria/."""
    patterns = {
        "B2": "*_B02_(Raw).tiff",
        "B3": "*_B03_(Raw).tiff",
        "B4": "*_B04_(Raw).tiff",
        "B5": "*_B05_(Raw).tiff",
        "B6": "*_B06_(Raw).tiff",
        "B7": "*_B07_(Raw).tiff",
        "B8": "*_B08_(Raw).tiff",
        "B8A": "*_B8A_(Raw).tiff",
        "B11": "*_B11_(Raw).tiff",
        "B12": "*_B12_(Raw).tiff",
    }
    paths: Dict[str, Path] = {}
    for band in BAND_NAMES:
        matches = sorted(folder.glob(patterns[band]))
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected 1 file for {band} ({patterns[band]}) in {folder}, found {len(matches)}."
            )
        paths[band] = matches[0]
    return paths


def load_real_sentinel2(
    band_paths: Dict[str, Path],
    mask_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Load real Sentinel-2 band files (10 kept bands; 60 m bands are ignored)."""
    missing = [b for b in BAND_NAMES if b not in band_paths]
    if missing:
        raise ValueError(f"Missing required Sentinel-2 bands: {missing}")

    # Use the exported blue band as the reference grid for all 10 bands
    ref_band = _read_single_band(Path(band_paths["B2"]))
    target_h, target_w = ref_band.shape

    # Load optional manual mask and align its shape and binary values to {0, 1}
    if mask_path is not None:
        mask_raw = _read_single_band(Path(mask_path))
        if mask_raw.ndim == 3:
            mask_raw = mask_raw[:, :, 0]
        if mask_raw.shape != (target_h, target_w):
            mask_raw = _resize_to_shape(mask_raw, target_h, target_w)
        # Support both [0, 1] masks and [0, 255] uint8 PNGs (including anti-aliased edges)
        mask_th = 127.0 if mask_raw.size and float(np.max(mask_raw)) > 1.0 else 0.5
        mask = (mask_raw > mask_th).astype(np.int64)
    else:
        mask = np.zeros((target_h, target_w), dtype=np.int64)

    # Stack all 10 optical bands into an (H, W, 10) float32 cube, resizing 20 m bands if needed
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
