"""Spectral index and local spatial feature engineering for Sentinel-2 L2A."""

import numpy as np
from scipy.ndimage import uniform_filter

from .config import BAND_NAMES

# 10 raw bands + 10 verified optical indices / ratios (20 spectral features)
SPECTRAL_NAMES = BAND_NAMES + (
    "PGI", "RPGI", "PMLI", "NDVI", "NDWI", "MNDWI", "NDBI", "BSI", "NBR2", "B8_B11",
)

# 6 high-signal channels selected for fast 3x3 and 5x5 spatial neighborhood stats
SPATIAL_BASE_NAMES = ("B2", "B8", "B11", "RPGI", "NDBI", "BSI")
SPATIAL_BASE_IDX = tuple(SPECTRAL_NAMES.index(n) for n in SPATIAL_BASE_NAMES)


def compute_spectral_features(img: np.ndarray) -> np.ndarray:
    """Build 20-channel float32 cube: 10 clipped bands + 10 Sentinel-2 indices.

    Parameters
    ----------
    img : array of shape (H, W, 10) in BAND_NAMES order (B2..B12).
    """
    # Clip extreme specular-glint pixels (> 1.0) so PGI/RPGI denominators stay positive
    raw = np.clip(img.astype(np.float32, copy=False), 0.0, 0.99)
    b2, b3, b4 = raw[:, :, 0], raw[:, :, 1], raw[:, :, 2]
    b8, b11, b12 = raw[:, :, 6], raw[:, :, 8], raw[:, :, 9]
    eps = np.float32(1e-6)

    # Guard denominator (1 - mean(B2, B3, B8)) >= 0.05 against bright-pixel blow-up
    pgi_denom = np.maximum(1.0 - (b2 + b3 + b8) / 3.0, 0.05)
    pgi = (100.0 * b2 * (b8 - b4)) / pgi_denom            # Plastic Greenhouse Index (Yang 2017)
    rpgi = b2 / pgi_denom                                 # Crop-invariant Retrogressive PGI

    # Normalized indices that separate plastic roofs from urban roofs, soil, and sea
    pmli = (b11 - b4) / (b11 + b4 + eps)                  # Plastic-Mulched Landcover Index
    ndvi = (b8 - b4) / (b8 + b4 + eps)                    # Vegetation contrast
    ndwi = (b3 - b8) / (b3 + b8 + eps)                    # Open-water mask (McFeeters 1996)
    mndwi = (b3 - b11) / (b3 + b11 + eps)                 # Modified water/land index (Xu 2006)
    ndbi = (b11 - b8) / (b11 + b8 + eps)                  # Built-up / concrete index (Zha 2003)
    bsi = ((b11 + b4) - (b8 + b2)) / ((b11 + b4) + (b8 + b2) + eps)  # Bare Soil Index
    nbr2 = (b11 - b12) / (b11 + b12 + eps)                # Bounded SWIR1 vs SWIR2 slope
    b8_b11 = np.clip(b8 / (b11 + eps), 0.0, 10.0)         # Clipped NIR-to-SWIR1 ratio

    indices = np.stack(
        [pgi, rpgi, pmli, ndvi, ndwi, mndwi, ndbi, bsi, nbr2, b8_b11], axis=-1
    ).astype(np.float32)
    return np.concatenate([raw, indices], axis=-1)


def compute_spatial_features(spec_img: np.ndarray) -> np.ndarray:
    """Append 24 vectorized 3x3 and 5x5 local spatial features (20 -> 44 channels).

    For each of the 6 key channels (B2, B8, B11, RPGI, NDBI, BSI), adds:
      - mean3: 3x3 (30 m) local mean to smooth noisy/dusty greenhouse pixels
      - mean5: 5x5 (50 m) local mean to capture block-level homogeneity
      - std5 : 5x5 local standard deviation (high on urban fabric, lower on roofs)
      - diff5: center - mean5 contrast (highlights isolated bright 1-pixel spikes)
    """
    H, W, n_spec = spec_img.shape
    n_extra = len(SPATIAL_BASE_IDX) * 4
    out = np.empty((H, W, n_spec + n_extra), dtype=np.float32)
    out[:, :, :n_spec] = spec_img

    col = n_spec
    for ch_idx in SPATIAL_BASE_IDX:
        # Compute in float64 to avoid precision loss in E[X^2] - E[X]^2
        ch = spec_img[:, :, ch_idx].astype(np.float64)
        mean3 = uniform_filter(ch, size=3, mode="nearest")
        mean5 = uniform_filter(ch, size=5, mode="nearest")
        sq5 = uniform_filter(ch * ch, size=5, mode="nearest")
        std5 = np.sqrt(np.maximum(sq5 - mean5 * mean5, 0.0))
        diff5 = ch - mean5

        out[:, :, col] = mean3.astype(np.float32)
        out[:, :, col + 1] = mean5.astype(np.float32)
        out[:, :, col + 2] = std5.astype(np.float32)
        out[:, :, col + 3] = diff5.astype(np.float32)
        col += 4

    return out
