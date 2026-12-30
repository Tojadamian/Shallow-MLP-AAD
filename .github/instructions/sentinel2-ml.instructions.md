---
applyTo: "**/*.py,**/*.m"
---

# Sentinel-2 MATLAB & Python Technical Guidelines

## Environment Notes
- **Python (`.venv`, Python 3.9.6):** Installed packages are `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `Pillow`, and `pytest`.
  - Use Python 3.9 typing (`Optional`, `Dict`, `List`, `Tuple` from `typing`, not `X | Y`).
  - Single-band 32-bit float Sentinel-2 raw TIFFs (`*_B02_(Raw).tiff` .. `*_B12_(Raw).tiff`) open directly with `Pillow`; build RGB composites from `B04`, `B03`, `B02`.
- **MATLAB (`R2026b`):** Toolboxes (e.g., *Deep Learning Toolbox*, *Image Processing Toolbox*, *Statistics and Machine Learning Toolbox*) and the VS Code MATLAB extension are planned to be installed later.
  - Keep `matlab/TrainMLP.m` ready for *Deep Learning Toolbox* (`patternnet`), while preserving automatic fallback to base-MATLAB helpers (`TrainMLP_pure.m`, `image()`, `inpolygon()`, `evaluate_metrics.m`) until toolboxes are installed.

## Data & MATLAB-to-Python Parity
- **Matrix orientation:** MATLAB stores patterns in **columns (`D x N`)** and exports CSVs in column-major order. Python stores patterns in **rows (`N x D`)**. Map MATLAB-exported 1D vectors to 2D images via `flat_to_map(values, data)` using `(row_idx, col_idx)`, never direct `.reshape(H, W)`.
- **Mask binarization:** Use `> 127` when `max > 1` (`uint8` `[0, 255]` masks) and `> 0.5` when `[0, 1]`.
- **Nodata border mask:** On Sentinel-2 L2A Analytical TIFFs, mark valid pixels where at least one RGB band (`B02, B03, B04`) is positive (`valid_rgb_mask`), not all 10 bands.
- **Glint outliers & spectral indices:** Clip raw L2A reflectance to `[0, 0.99]` and guard `PGI`/`RPGI` denominators with `max(1 - mean(B2, B3, B8), 0.05)`. Prefer `PercentileClipper + RobustScaler` over `MinMaxScaler`.

## Thresholding & Evaluation
- **`>=` vs. `>` threshold alignment:** `sklearn.metrics.precision_recall_curve` evaluates `p >= th`, while `compute_metrics` and masks use strict `p > th`. Place thresholds at the midpoint `0.5 * (ths[best_idx - 1] + ths[best_idx])` (or `max(ths[0] - 1e-6, 0.0)` when `best_idx == 0`).
- **Imbalanced & spatial validation:** Never tune thresholds or balance on the test split. Report `PR-AUC`, `ROC-AUC`, `Precision`, `Recall`, and `F1` on both real-prior random splits and geographic spatial splits (using a border buffer `>=` local window radius when adding `3x3`/`5x5` features).

## Verification After Edits
1. Confirm every `.py` and `.m` file is `<= 160` lines: `wc -l src/mlp_sentinel/*.py tests/*.py matlab/*.m`
2. Compile and run tests: `.venv/bin/python -m py_compile src/mlp_sentinel/*.py tests/*.py && .venv/bin/pytest -v`
3. Visually check any updated PNG figures for overlay alignment and readable labels.
