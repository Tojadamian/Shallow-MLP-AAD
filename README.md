# Lab 02: Plastic Greenhouse Detection with Sentinel-2

This project uses MATLAB and Python to study plastic greenhouse detection in Sentinel-2 Level-2A optical imagery. It covers:
- a shared synthetic dataset for MATLAB–Python parity and class-balancing tests,
- the Lab 02 course presentation neural network (**MLP v1**) applied to a real Almería (Spain) scene with a manual binary mask,
- four external comparison models (`RPGI`, Logistic Regression, Random Forest, HistGradientBoosting), and
- a step-by-step test (**ablation**) of an improved multilayer perceptron (**MLP v2**), adding one change at a time.

## Contents
1. [Key Results](#1-key-results)
2. [Repository Structure and Documentation](#2-repository-structure-and-documentation)
3. [Quick Start: Python Environment](#3-quick-start-python-environment)
4. [Obtain and Verify the Real Scene](#4-obtain-and-verify-the-real-scene)
5. [Run the Experiments](#5-run-the-experiments)
6. [Compare Against Reference Results](#6-compare-against-reference-results)
7. [Sources Actually Used](#7-sources-actually-used)

---

## 1. Key Results

All metrics below come from the archived reference run in [outputs/reference_results.json](outputs/reference_results.json) on the real Almería Sentinel-2 L2A scene (`2500` columns × `1530` rows = `3,825,000` pixels; `3,820,796` valid pixels after removing `4,204` all-zero RGB border pixels; 10 bands `B02`–`B12`; `~21 m` ground pixel size due to export grid resampling).

### 1.1 Evaluation Metrics and Splits

Plastic greenhouses cover only a minority of the scene (`14.78%` of valid pixels overall, `14.76%` before border filtering, and `4.02%` in unseen East Almería). Overall accuracy can therefore look high even when many urban pixels are misclassified. We focus on class-imbalance metrics [12]:

| Metric | Plain Definition | Why It Matters Here |
| :--- | :--- | :--- |
| **Precision (P)** | $\text{TP} / (\text{TP} + \text{FP})$ — share of predicted plastic pixels that are truly plastic. | Drops quickly when bright urban roofs, roads, or coastal sand are falsely flagged as plastic. |
| **Recall (R)** | $\text{TP} / (\text{TP} + \text{FN})$ — share of true plastic pixels that the model finds. | Drops when darker, dusty, or shadowed greenhouse roofs are missed. |
| **F1** | $2PR / (P + R)$ — harmonic mean balancing Precision and Recall at one threshold. | Summarizes binary mask quality in one score; low if either P or R is weak. |
| **ROC-AUC** | Area under the True Positive Rate vs. False Positive Rate curve across all thresholds. | Measures overall ranking, but stays above `0.98` even when Precision is weak on rare classes [12]. |
| **PR-AUC** | Area under the Precision vs. Recall curve across all thresholds. | Most informative threshold-free metric for rare classes; directly penalizes false positives [12]. |

*(Here `TP` = true positive / correct plastic, `FP` = false positive / background marked as plastic, and `FN` = false negative / missed plastic.)*

We evaluate models on two distinct test splits [13, 14]:
- **Random Test (`15%`):** random stratified pixels across the whole scene (`573,120` valid test pixels). This measures spectral interpolation, where neighboring pixels share similar spectra.
- **Spatial East Test (`col >= 1800`):** trained on West (El Ejido, `~18.9%` plastic: `18.97%` valid / `18.94%` unfiltered) and tested on completely unseen East (Almería city, `1,071,000` pixels, `4.02%` plastic). Because all `4,204` zero-RGB border pixels sit on the far-left West edge, the `1,071,000` East test pixels are identical in every run.

### 1.2 Lab 02 Presentation Model (MLP v1) vs. External Comparison Models

The baseline neural network (**Lab 02 Presentation MLP v1**) comes directly from the course presentation [Lab02-(MLPsentinel).pdf](Lab02-%28MLPsentinel%29.pdf) [1] (where Slide 13 reported `F1 = 85.96%` on its original Almería image). We compare it against four external models on our 10-band Almería scene:

| Model | Random Test F1 | Random PR-AUC | Spatial East Th | Spatial East F1 | Spatial East P / R | Spatial East PR-AUC |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: |
| RPGI Index (Yang 2017) [2, 3] | 84.13% | 0.8684 | 0.15 | 57.62% | 44.79% / 80.76% | 0.5452 |
| Logistic Regression [18] | 87.03% | 0.9173 | 0.33 | 65.45% | 54.66% / 81.55% | 0.6749 |
| **Lab 02 Presentation MLP v1 (`HidSize = 2`)**\* [1, 17] | 88.28% | 0.9242 | 0.50 | **75.90%** | 71.04% / 81.47% | 0.7598 |
| Random Forest (`200k` train) [8, 19] | 88.73% | 0.9347 | 0.45 | 73.30% | 64.46% / 84.95% | 0.7660 |
| HistGradientBoosting [20] | **88.81%** | **0.9381** | 0.42 | 73.83% | 64.77% / 85.84% | **0.7699** |

**Important notes on Table 1.2:**
- *\*Tiny border-pixel difference (`0.11%`):* The archived `MLP v1` row comes from the earlier unfiltered run (`3,825,000` total / `573,750` random test pixels), while the four external models excluded the `4,204` zero-RGB border pixels (`3,820,796` total / `573,120` random test pixels). All `4,204` edge pixels sit on the far-left West border, so East test metrics use the exact same `1,071,000` pixels.
- *Why MLP v1 has higher East F1 (`75.90%`) than HistGradientBoosting (`73.83%`) despite lower East PR-AUC (`0.7598` vs. `0.7699`):* `MLP v1` used the presentation's coarse threshold step (`delta = 0.1`), which picked `th = 0.50` on West validation, whereas HistGradientBoosting (`th = 0.42`) and Random Forest (`th = 0.45`) used a finer step (`delta = 0.01`). Because East has `4.7×` less plastic than West (`4.02%` vs. `18.97%`), the stricter `0.50` threshold accidentally offset part of the class-prior shift and reduced urban false positives (`P = 71.04%` vs. `64.77%`). Across all thresholds (`PR-AUC`), HistGradientBoosting ranked pixels slightly better.

**Models and methods explained:**
- **Lab 02 Presentation MLP v1 (`HidSize = 2`)** [1, 17]: Single-hidden-layer MLP from the presentation (`VarianceThreshold` + `MinMaxScaler(-1, 1)` + `tanh` hidden layer + logistic output + Adam). Hidden size is chosen automatically by double training: fit 10 neurons, compute the hidden-output covariance matrix, and keep the smallest count (`>= 2`) explaining `> 90%` of squared-eigenvalue energy (which picked `2` neurons here).
- **RPGI Index (Retrogressive Plastic Greenhouse Index)** [2, 3]: Unsupervised spectral formula $\text{RPGI} = B02 / \max(1 - (B02 + B03 + B08)/3,\; 0.05)$ (with reflectance clipped to `[0, 0.99]`) and zero model training; only the scalar cutoff is tuned on validation data. It works well on clean plastic (`84.13%` random F1) but confuses bright urban roofs in Almería city (`44.79%` East Precision).
- **Logistic Regression** [18]: Linear baseline (`StandardScaler` + `LogisticRegression`) fitting a single linear decision boundary across the 10 bands.
- **Random Forest (`200k` train)** [8, 19]: Ensemble of 100 decision trees (`max_depth = 18`) trained on a stratified 200,000-pixel sample for speed and tested on the full test splits. Random Forest is a standard remote-sensing benchmark for Sentinel-2 greenhouses [8].
- **HistGradientBoosting** [20]: Fast histogram-based gradient boosted decision trees (`max_iter = 200`) trained sequentially on all training pixels. It reached the top single-pixel ranking (`PR-AUC = 0.9381` random, `0.7699` East).

### 1.3 Controlled MLP v2 Ablation (Unseen East Almería City, `4.02%` Plastic)

To improve our MLP without leaving a tabular neural network, we ran a controlled ablation where **every step uses the exact same buffered geographic split**: West (`2,749,796` valid pixels) is divided into a `3×4` spatial block grid (`2,034,497` train pixels, `18.49%` plastic; `688,499` Spatial-Val pixels, `20.47%` plastic), with a `5`-pixel (`~105 m`) border buffer (`26,800` excluded pixels) around Spatial-Val and East so `5×5` spatial windows never overlap across splits [13, 14].

| Step | Technique Added | East Precision | East Recall | East F1 | East ROC-AUC | East PR-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Step 0 | Presentation MLP v1 (`HidSize = 2`, 10 raw bands) [1] | 67.89% | 81.86% | 74.22% | 0.9822 | 0.7527 |
| Step 1 | `PercentileClipper` + `RobustScaler` + `(64, 32)` ReLU [9, 10, 11, 21] | 70.14% | 82.59% | 75.86% | 0.9839 | 0.7579 |
| Step 2 | + 10 Sentinel-2 spectral indices (`20` features) [2–7] | 70.16% | 81.93% | 75.59% | 0.9835 | 0.7487 |
| Step 3 | + `3×3` / `5×5` local spatial stats (`44` features) [8, 23] | 77.26% | **86.53%** | 81.63% | **0.9937** | **0.8713** |
| Step 4 | + Isotonic probability calibration [15, 16, 22] | 77.26% | 86.53% | 81.63% | 0.9937 | 0.8679 |
| Step 5 | + Validation-tuned morphology (`min_pixels = 20`) [24, 25] | **82.24%** | 85.84% | **84.00%** | 0.9937\* | 0.8679\* |

**Important notes on Table 1.3:**
- *Why Step 0 (`74.22%` East F1) differs from MLP v1 in Table 1.2 (`75.90%` East F1):* Table 1.2 split West **randomly** (`85/15`, `~2.34M` train pixels). Table 1.3 holds out whole spatial blocks plus a `5`-pixel exclusion buffer (`2.03M` train pixels), which is stricter and removes spatial leakage when adding `3×3`/`5×5` features.
- *\*Step 5 AUCs:* Binary masks (`0`/`1`) have no continuous probability curve, so the archived summary copied Step 4's East probability ROC-AUC and PR-AUC into Step 5 (while Step 5 validation AUCs were computed on binary outputs — see [Section 6](#methodological-notes)).

**Why each technique was added:**
- **Step 0 (Buffered spatial baseline)** [1, 13, 14]: Establishes a fair `MLP v1` reference on the exact buffered block split used by Steps 1–5.
- **Step 1 (Outlier clipping, `RobustScaler`, wider ReLU MLP, exact PR threshold)** [9, 10, 11, 17, 21]: Raw Almería bands contain `30–71` specular-glint pixels (`1.51–1.79` reflectance) that made `MinMaxScaler(-1, 1)` squeeze `99%` of `B02` and `B12` into less than `19%` of the input range. Also `HidSize = 2` (`25` weights total) underfit non-linear boundaries. Clipping `[0.1%, 99.9%]` quantiles, scaling by median and interquartile range (`RobustScaler`), widening to `(64, 32)` `ReLU` layers (`alpha = 1e-3`, `batch_size = 1024`, `lr = 1e-3`), and using exact PR-curve thresholding lifted East F1 by **`+1.64` points** (`74.22% → 75.86%`).
- **Step 2 (10 Sentinel-2 spectral indices)** [2, 3, 4, 5, 6, 7]: Adds physical band ratios (`PGI`, `RPGI`, `PMLI`, `NDVI`, `NDWI`, `MNDWI`, `NDBI`, `BSI`, `NBR2`, `B8/B11`) with reflectance clipped to `[0, 0.99]` so denominators stay safe. On Random Test (`15%`), this lifted MLP F1 to **`89.20%`** (`PR-AUC = 0.9438`, beating every single-pixel model in Table 1.2). On unseen East, single-pixel indices alone dipped slightly (`75.86% → 75.59%`), showing that urban roofs overlap single-pixel plastic spectra — we kept them because their local spatial averages in Step 3 (`RPGI`, `NDBI`, `BSI`) drive the main gain.
- **Step 3 (`3×3` and `5×5` local spatial statistics)** [8, 23]: At `~21 m/px`, greenhouse clusters form large, smooth blocks spanning dozens to thousands of connected pixels, whereas urban roofs and roads are narrow and heterogeneous. Adding fast vectorized `3×3` mean (`~63 m`), `5×5` mean (`~105 m`), `5×5` standard deviation, and center-minus-mean contrast on six key channels (`B02, B08, B11, RPGI, NDBI, BSI`) delivered the **largest gain**: East F1 jumped **`+6.04` points** (`75.59% → 81.63%`) and `PR-AUC` rose from `0.7487` to **`0.8713`**, outperforming single-pixel HistGradientBoosting (`0.7699`) while staying a pure tabular MLP.
- **Step 4 (Isotonic calibration + SLD prior-shift diagnostic)** [15, 16, 22]: Fitting isotonic regression on Spatial-Val aligns output probabilities with true frequencies. Because isotonic regression is order-preserving (monotone), the binary decision boundary stayed identical (`P = 77.26%`, `R = 86.53%`, `F1 = 81.63%`), while its flat step-like output created slight score ties in the probability tail (`PR-AUC: 0.8713 → 0.8679`). An unsupervised Saerens et al. SLD EM prior-shift adjustment [16] was also tested as a diagnostic: because West→East involves an appearance shift between farmland and city roofs (covariate shift), not only a lower plastic share (label shift), SLD underestimated East plastic (`0.60%` vs. `4.02%`, `F1 = 2.68%`) and was not used in Step 5.
- **Step 5 (Validation-tuned morphological cleaning)** [24, 25]: Applies `3×3` binary opening (deletes isolated 1-pixel urban/road glints), `3×3` binary closing (fills small shadow/dust holes inside roofs), and removes connected components smaller than `20` pixels (`~0.9 ha` at `~21 m/px`). Tuned strictly on Spatial-Val, this lifted East Precision from `77.26%` to **`82.24%`** and final East F1 to **`84.00%`** (**`+9.78` points** over Step 0).

### 1.4 Synthetic Parity and Class-Balancing Check (MATLAB vs. Python)

Before moving to the real Almería scene, we verified MATLAB–Python parity and the class-balancing lesson from Slide 15 of [Lab02-(MLPsentinel).pdf](Lab02-%28MLPsentinel%29.pdf) [1] on the shared synthetic dataset (`40,000` pixels, `3.96%` plastic):
- **Imbalanced parity:** On the independent `15%` synthetic test split, MATLAB `TrainMLP_pure` (`F1 = 92.08%`) and Python `MLP v1` (`91.60%` baseline; `90.91%` leakage-free) matched closely — and across all pixels (`40,000`, which includes training pixels) they agreed within `0.10` points (`90.65%` vs. `90.75%` / `90.73%`), all picking `HidSize = 2`.
- **50/50 undersampling (*prior shift*):** Removing background pixels to `50/50` gave very high balanced test F1 (MATLAB `98.31%`, Python `97.74%`, real Almería `94.03%`), yet **hurt full-scene F1** under the true imbalanced class ratio (MATLAB synthetic `82.20%`, Python synthetic `64.32%`, real Almería `81.21%` with `4×` more false positives), reproducing Slide 15 of the presentation.

---

## 2. Repository Structure and Documentation

| Path | Description |
| :--- | :--- |
| `src/mlp_sentinel/` | Modular Python pipelines, feature engineering, calibration, benchmarking, and scene download/verification tools. |
| `matlab/` | MATLAB prototype (`TrainMLP.m`, base-MATLAB fallback `TrainMLP_pure.m`), runners, and interactive polygon mask tools (`create_mask.m`). |
| `tests/` | Python unit and scene-reproduction tests (run without real TIFF files). |
| `data/synthetic_s2.{csv,mat}` | Shared synthetic 10-band dataset (`200 × 200`, 40,000 pixels). |
| `data/almeria/mask.png` | Manual binary plastic mask (`2500` columns × `1530` rows, `0` = background, `255` = plastic). |
| `data/almeria/mask_overlay.png` | Final mask overlaid on the original RGB scene (final state, not step-by-step history). |
| `data/almeria/mask_polygons.mat` | Editable polygon list for MATLAB `create_mask`. |
| `data/almeria/scene_reference.json` | Reference grid geometry, CRS, and SHA-256 pixel hashes for verification. |
| `outputs/reference_results.json` | Archived copy of the five original JSON summaries (never overwritten by scripts). |
| `docs/` | Project reports and literature reviews (listed below). |

> **Note on raw satellite files:** The raw Sentinel-2 GeoTIFF band files are not included in the repository. Follow [Section 4](#4-obtain-and-verify-the-real-scene) to obtain and verify them.

### Documentation Index (`docs/`)
- [docs/theoretical_problems.md](docs/theoretical_problems.md) — Manual solutions to the Lab 02 theoretical problems (activation derivatives, logic gates, linear-filter conditions).
- [docs/summary_and_roadmap.md](docs/summary_and_roadmap.md) — Synthetic, MATLAB, and real Almería baseline results, resolved issues, and roadmap.
- [docs/external_models_and_sources.md](docs/external_models_and_sources.md) — Published Sentinel-2 plastic greenhouse benchmarks and 35 verified sources.
- [docs/mlp_improvement_research.md](docs/mlp_improvement_research.md) — Root-cause diagnostics and 53 verified sources behind the MLP v2 upgrades.

---

## 3. Quick Start: Python Environment

The reference run used **Python 3.9.6** with pinned package versions in `requirements.txt`. Run all commands from the project root.

### macOS / Linux
```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m pytest -v
```

### Windows PowerShell
```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m pytest -v
```

- Keep `.venv` active and `PYTHONPATH=src` set for all following Python commands.
- All unit tests pass without the real Sentinel-2 TIFF files.
- Minor numerical differences can still occur across machines and library builds, even with the same random seed.

---

## 4. Obtain and Verify the Real Scene

The original bands were exported as single-band, 32-bit floating-point reflectance GeoTIFFs [26] matching the grid below:

| Property | Value |
| :--- | :--- |
| Collection | Sentinel-2 L2A [26] |
| Date range (from original file names) | `2026-12-28`, `00:00–23:59 UTC` |
| Bounding box (WGS 84) | west `-2.919617`, south `36.619386`, east `-2.324982`, north `36.910921` |
| Grid & CRS | `2500` columns × `1530` rows, `EPSG:4326` |
| Bands (`10`) | `B02 B03 B04 B05 B06 B07 B08 B8A B11 B12` |
| Ground pixel size | `~21 m` (not native 10 m, because the `2500 × 1530` export spans `~53 × 32 km`) |

> **Reproducibility caveat:** Original product identifiers and export settings were not recorded, and the date reflects only the original file names. Because Copernicus services can reprocess or mosaic tiles, a fresh download is not guaranteed to match the original pixels byte-for-byte.

### Option A: Copernicus Data Space API (Recommended)
1. Create a [Copernicus Data Space](https://dataspace.copernicus.eu/) account.
2. Create an OAuth client (client ID and client secret — not your account password) using the [OAuth authentication guide](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Overview/Authentication.html) [28].
3. Download missing band files via the [Sentinel Hub Process API](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Process/Examples/S2L2A.html) [27] (may consume account quota; existing band files are skipped):
   ```bash
   python -m mlp_sentinel.download_scene
   ```
   Enter your client ID and secret when prompted (the secret is hidden and never saved; do not share it).
4. Verify the downloaded scene:
   ```bash
   python -m mlp_sentinel.verify_scene
   ```

### Option B: Manual Export via Copernicus Browser / EO Browser
1. Open Copernicus Browser or [EO Browser](https://www.sentinel-hub.com/explore/eobrowser/user-guide/) [29] and export raw reflectance (not visualized images) on the exact grid and bounding box above.
2. Save **exactly one** file per band in `data/almeria/` named `*_B02_(Raw).tiff`, `*_B03_(Raw).tiff`, ..., `*_B12_(Raw).tiff`. (A true-color TIFF is not required; `mask.png` and `mask_overlay.png` are already provided.)
3. Run the verification check:
   ```bash
   python -m mlp_sentinel.verify_scene
   ```

### Verification Rules
- `verify_scene` checks the mask, grid, CRS, and decoded `float32` pixel hashes against `data/almeria/scene_reference.json` (TIFF compression and unrelated metadata do not affect pixel hashes).
- Any mismatch causes the script to print every error and exit non-zero.
- If verification fails, **do not claim an exact reproduction** and **do not apply the saved mask to a different grid**; obtain the exact bands or export parameters from the original author.

---

## 5. Run the Experiments

### 5.1 Python Pipelines (Run in Order)

Each pipeline writes new JSON summaries to `outputs/` and PNG figures to `outputs/figures/`, overwriting previous files with the same names (`outputs/reference_results.json` is never overwritten).

```bash
# 1. Synthetic Lab 02 experiments (uses data/synthetic_s2.csv)
python -m mlp_sentinel.pipeline

# 2. Real Almeria Lab 02 presentation baseline (MLP v1) and clean experiments
python -m mlp_sentinel.pipeline_almeria

# 3. External comparison model benchmark (reads almeria_python_summary.json)
python -m mlp_sentinel.benchmark_models

# 4. Improved MLP v2 ablation (reads almeria_model_benchmark.json for reference lines)
python -m mlp_sentinel.pipeline_v2
```

- Real-scene runs take several minutes and require several GB of RAM (default random seed: `42`).
- Running the commands in order ensures `benchmark_models` and `pipeline_v2` read freshly generated summaries.

### 5.2 Optional MATLAB Prototype

Open MATLAB in the project root and run:

```matlab
cd('matlab')
run_lab02      % Synthetic prototype (regenerates synthetic data and matlab_summary.json)
run_almeria    % Real Almeria scene (uses Deep Learning Toolbox if installed, else base-MATLAB fallback)
```

- Back up `data/synthetic_s2.*` and `outputs/matlab_summary.json` first if you need to keep the original copies unchanged.
- MATLAB and Python use different training implementations, so exact numerical identity is not expected.

### 5.3 Optional: Edit the Manual Mask

To edit `data/almeria/mask.png` interactively in MATLAB:

1. Generate `outputs/figures/almeria_rgb_preview.png` from the raw bands:

```bash
python -c "from pathlib import Path; from PIL import Image; from mlp_sentinel.data_real import find_almeria_band_paths, load_real_sentinel2; from mlp_sentinel.visualize_almeria import make_almeria_rgb; Path('outputs/figures').mkdir(parents=True, exist_ok=True); img = load_real_sentinel2(find_almeria_band_paths())['img']; Image.fromarray((make_almeria_rgb(img) * 255).astype('uint8')).save('outputs/figures/almeria_rgb_preview.png')"
```

2. Run `create_mask` in MATLAB (`cd('matlab'); create_mask`). Saving replaces `mask.png`, `mask_overlay.png`, and `mask_polygons.mat` — back them up first if you want to keep the reference mask.

---

## 6. Compare Against Reference Results

Open [outputs/reference_results.json](outputs/reference_results.json). Its `summaries` object holds the five archived original JSON reports for side-by-side comparison with newly generated files:

| Experiment | Reference Key (`outputs/reference_results.json`) | Newly Generated File |
| :--- | :--- | :--- |
| Synthetic Python | `summaries.python_summary` | `outputs/python_summary.json` |
| Synthetic MATLAB | `summaries.matlab_summary` | `outputs/matlab_summary.json` |
| Real Almería presentation baseline (v1) | `summaries.almeria_python_summary` | `outputs/almeria_python_summary.json` |
| External comparison model benchmark | `summaries.almeria_model_benchmark` | `outputs/almeria_model_benchmark.json` |
| Improved MLP (v2 ablation) | `summaries.almeria_mlp_v2_summary` | `outputs/almeria_mlp_v2_summary.json` |

### Methodological Notes
- **Nodata filtering update (`3,825,000` vs. `3,820,796` pixels):** The archived v1 real-scene summary used all `3,825,000` pixels. Current code excludes `4,204` zero-RGB border pixels (`3,820,796` valid pixels), so fresh v1 runs will differ slightly from the archived summary. The archived benchmark combined filtered external models with that earlier v1 summary; running the pipelines in order updates both consistently.
- **Random split vs. geographic split vs. buffered block split:** Random pixel splits, West random `85/15` splits (`benchmark_models`), and West buffered `3×4` spatial block splits (`pipeline_v2`) answer different questions and use different training subsets (`2.34M` vs. `2.03M` West pixels), which is why `MLP v1` scores `75.90%` in Table 1.2 and `74.22%` in Table 1.3.
- **Full-scene vs. test scores:** Full-scene metrics include training pixels and are **not** independent test metrics.
- **Binary vs. probability AUCs in archived v2 Step 5:** In `summaries.almeria_mlp_v2_summary`, final validation ROC-AUC (`0.9530`) and PR-AUC (`0.8393`) were computed from binary predictions (`0`/`1`), whereas final East ROC-AUC (`0.9937`) and PR-AUC (`0.8679`) were copied from Step 4 probability scores. Do not treat them as equivalent measurements.

---

## 7. Sources Actually Used

Every external method, metric claim, library API, and Sentinel-2 guide cited in this README comes from the verified sources below (full literature reviews are in [docs/external_models_and_sources.md](docs/external_models_and_sources.md) and [docs/mlp_improvement_research.md](docs/mlp_improvement_research.md)):

| # | Website / Publisher | Paper, Guide, or Documentation Title | Verified URL / Path |
| :-: | :--- | :--- | :--- |
| [1] | Course Presentation (Local) | *Lab 02: Applying an MLP to EO Satellite Images* (`Lab02-(MLPsentinel).pdf`) | [Lab02-(MLPsentinel).pdf](Lab02-%28MLPsentinel%29.pdf) |
| [2] | Elsevier (*ISPRS J. Photogramm. Remote Sens.*) | Yang et al. (2017). *Mapping plastic greenhouse with medium spatial resolution satellite data: Development of a new spectral index* | https://doi.org/10.1016/j.isprsjprs.2017.03.002 |
| [3] | Sentinel Hub Custom Scripts | *Plastic Greenhouse Index (`sentinel-2/plastic_greenhouse`)* | https://custom-scripts.sentinel-hub.com/custom-scripts/sentinel-2/plastic_greenhouse/ |
| [4] | IEEE (*IEEE JSTARS*) | Lu, Di & Ye (2014). *A Decision-Tree Classifier for Extracting Transparent Plastic-Mulched Landcover from Landsat-5 TM Images* | https://doi.org/10.1109/JSTARS.2014.2327226 |
| [5] | Taylor & Francis (*Int. J. Remote Sens.*) | McFeeters (1996). *The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features* | https://doi.org/10.1080/01431169608948714 |
| [6] | Taylor & Francis (*Int. J. Remote Sens.*) | Xu (2006). *Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery* | https://doi.org/10.1080/01431160600589179 |
| [7] | Taylor & Francis (*Int. J. Remote Sens.*) | Zha, Gao & Ni (2003). *Use of normalized difference built-up index in automatically mapping urban areas from TM imagery* | https://doi.org/10.1080/01431160304987 |
| [8] | Elsevier (*Int. J. Appl. Earth Obs. Geoinf.*) | Novelli et al. (2016). *Performance evaluation of object based greenhouse detection from Sentinel-2 MSI and Landsat 8 OLI data: A case study from Almería (Spain)* | https://doi.org/10.1016/j.jag.2016.07.011 |
| [9] | PMLR | Glorot, Bordes & Bengio (2011). *Deep Sparse Rectifier Neural Networks* | https://proceedings.mlr.press/v15/glorot11a.html |
| [10] | arXiv | Gorishniy et al. (2021). *Revisiting Deep Learning Models for Tabular Data* | https://arxiv.org/abs/2106.11959 |
| [11] | arXiv | Kadra et al. (2021). *Well-tuned Simple Nets Excel on Tabular Datasets* | https://arxiv.org/abs/2106.11189 |
| [12] | PLOS (*PLOS ONE*) | Saito & Rehmsmeier (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets* | https://doi.org/10.1371/journal.pone.0118432 |
| [13] | Wiley (*Ecography*) | Roberts et al. (2017). *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure* | https://doi.org/10.1111/ecog.02881 |
| [14] | Nature Portfolio (*Nature Communications*) | Ploton et al. (2020). *Spatial validation reveals poor predictive performance of large-scale ecological mapping models* | https://doi.org/10.1038/s41467-020-18321-y |
| [15] | ACM DL (*ICML*) | Niculescu-Mizil & Caruana (2005). *Predicting Good Probabilities with Supervised Learning* | https://doi.org/10.1145/1102351.1102430 |
| [16] | MIT Press (*Neural Computation*) | Saerens, Latinne & Decaestecker (2002). *Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure* | https://doi.org/10.1162/089976602753284446 |
| [17] | scikit-learn Documentation | `sklearn.neural_network.MLPClassifier` | https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html |
| [18] | scikit-learn Documentation | `sklearn.linear_model.LogisticRegression` | https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html |
| [19] | scikit-learn Documentation | `sklearn.ensemble.RandomForestClassifier` | https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html |
| [20] | scikit-learn Documentation | `sklearn.ensemble.HistGradientBoostingClassifier` | https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html |
| [21] | scikit-learn Documentation | `sklearn.preprocessing.RobustScaler` | https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html |
| [22] | scikit-learn Documentation | *Probability Calibration User Guide* | https://scikit-learn.org/stable/modules/calibration.html |
| [23] | SciPy Documentation | `scipy.ndimage.uniform_filter` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.uniform_filter.html |
| [24] | SciPy Documentation | `scipy.ndimage.binary_opening` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_opening.html |
| [25] | SciPy Documentation | `scipy.ndimage.binary_closing` | https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_closing.html |
| [26] | Copernicus Data Space | *Sentinel-2 L2A Data and Processing Options* | https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/S2L2A.html |
| [27] | Copernicus Data Space | *Process API Examples for Sentinel-2 L2A* | https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Process/Examples/S2L2A.html |
| [28] | Copernicus Data Space | *OAuth Authentication Guide* | https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Overview/Authentication.html |
| [29] | Sentinel Hub | *EO Browser User Guide* | https://www.sentinel-hub.com/explore/eobrowser/user-guide/ |
