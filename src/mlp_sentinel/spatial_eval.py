"""Leakage-free geographic spatial block splitting with border buffers."""

from typing import Dict

import numpy as np
from scipy.ndimage import binary_dilation


def make_spatial_blocks(H: int, W: int, n_rows: int = 3, n_cols: int = 5) -> np.ndarray:
    """Assign each pixel to a rectangular geographic block ID in [0, n_rows*n_cols)."""
    # Map each row and column index evenly into grid bins
    r_bins = np.floor(np.arange(H) * n_rows / H).astype(np.int32)
    c_bins = np.floor(np.arange(W) * n_cols / W).astype(np.int32)
    return r_bins[:, None] * n_cols + c_bins[None, :]


def make_west_spatial_split(
    H: int,
    W: int,
    valid_2d: np.ndarray,
    split_col: int = 1800,
    buffer_px: int = 5,
) -> Dict[str, np.ndarray]:
    """Create a buffered spatial split: West Train / West Spatial-Val / East Test.

    Design rationale (prevents spatial window leakage for 3x3 and 5x5 features):
      - East Test (`col >= split_col`, Almeria city) is completely untouched.
      - Inside West (`col < split_col`), we partition the area into a 3 x 4 grid
        of geographic blocks (each ~510 x 450 px) and assign a balanced diagonal
        subset of 3 blocks (block IDs 1, 6, 11) to Spatial Validation.
      - Any training pixel within `buffer_px` (50 m at 10 m/px) of either a
        Spatial-Val block or the East boundary is excluded from training so no
        5x5 neighborhood window overlaps across splits.
    """
    # Split valid pixels into West (El Ejido) and East (unseen Almeria city)
    valid = valid_2d.astype(bool)
    cols = np.arange(W)[None, :]
    west_2d = valid & (cols < split_col)
    east_2d = valid & (cols >= split_col)

    # Partition West (cols 0..split_col-1) into 3 rows x 4 cols = 12 spatial blocks
    west_blocks = make_spatial_blocks(H, split_col, n_rows=3, n_cols=4)
    val_ids = (1, 6, 11)  # spans north/middle/south and west/central/east of El Ejido
    val_2d = np.zeros((H, W), dtype=bool)
    val_2d[:, :split_col] = np.isin(west_blocks, val_ids)
    val_2d &= west_2d

    # Build a buffer exclusion zone around Spatial-Val and East Test
    if buffer_px > 0:
        struct = np.ones((2 * buffer_px + 1, 2 * buffer_px + 1), dtype=bool)
        forbidden = binary_dilation(val_2d | east_2d, structure=struct)
    else:
        forbidden = val_2d | east_2d

    train_2d = west_2d & (~forbidden)

    return {
        "train_2d": train_2d,
        "val_2d": val_2d,
        "east_2d": east_2d,
        "west_2d": west_2d,
    }
