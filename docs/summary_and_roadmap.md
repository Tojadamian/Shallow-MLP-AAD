# Summary, Issues, and Roadmap (Lab 02 — MLP on Sentinel-2 Data)

This report summarizes the completed Lab 02 work from [Lab02-(MLPsentinel).pdf](file:///Users/damianstochla/Documents/Vigo/ADD/module3/practice/Lab02-(MLPsentinel).pdf), covering the theoretical solutions, the MATLAB prototype, and the Python project.

---

## 1. Results Summary

### 1.1 Reference Results from the PDF (Almería, 1830 × 1830 = 3,348,900 px, 3.24% plastic)

| Experiment (PDF) | Evaluation Set | Precision | Recall | F1 | Accuracy |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Slide 13 (imbalanced) | Test | 88.19% | 83.84% | 85.96% | 99.11% |
| Slide 13 (imbalanced) | All pixels | 88.20% | 83.28% | 85.67% | 99.10% |
| Slide 15 (50/50 undersampling) | Test (50/50) | 96.78% | 98.09% | 97.43% | 97.42% |
| Slide 15 (50/50 undersampling) | All (50/50) | 96.72% | 98.13% | 97.42% | 97.40% |
| Slide 15 (projected to 3.24% prior) | Est. full scene | **50.20%** | 98.09% | **66.41%** | 96.79% |

### 1.2 Our Shared Synthetic Dataset (200 × 200 = 40,000 px, 10 bands, 3.96% plastic)

Both MATLAB (`TrainMLP_pure`) and Python (`scikit-learn` `MLPClassifier`) ran on the exact same dataset (`data/synthetic_s2.csv`, 1,584 positive pixels and 38,416 negative pixels). All runs automatically selected `HidSize = 2` via the double-training covariance rule (`energy_th = 0.9`).

| Run | Eval Set | `th` | Precision | Recall | F1 | Accuracy | ROC-AUC | PR-AUC | FP | FN |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MATLAB A** (imbalanced) | All | 0.40 | 89.78% | 91.54% | **90.65%** | 99.25% | 0.9987 | — | 165 | 134 |
| **MATLAB B** (50/50) | Test (50/50) | 0.40 | 98.31% | 98.31% | 98.31% | 98.31% | 0.9981 | — | 4 | 4 |
| **MATLAB B** (50/50) | Full scene | 0.40 | **70.06%** | 99.43% | **82.20%** | 98.30% | 0.9986 | — | 673 | 9 |
| **Python A** (PDF baseline) | All | 0.50 | 88.67% | 92.93% | **90.75%** | 99.25% | 0.9988 | 0.9696 | 188 | 112 |
| **Python B** (PDF baseline, 50/50) | Test (50/50) | 0.50 | 95.58% | 100.00% | 97.74% | 97.69% | 0.9678 | 0.9274 | 11 | 0 |
| **Python B** (PDF baseline, 50/50) | Full scene | 0.50 | **47.41%** | 100.00% | **64.32%** | 95.61% | 0.9729 | **0.4051** | 1757 | 0 |
| **Python A-Clean** (no leakage) | Test | 0.60 | 91.10% | 90.72% | 90.91% | 99.28% | 0.9985 | 0.9618 | 21 | 22 |
| **Python A-Clean** (no leakage) | Full scene | 0.60 | 90.36% | 91.10% | **90.73%** | 99.26% | 0.9987 | 0.9690 | 154 | 141 |
| **Python B-Clean** (train 50/50) | Full scene | 0.50 | 46.77% | 100.00% | 63.73% | 95.49% | 0.9723 | 0.3978 | 1803 | 0 |
| **Python C-SMOTE** (`k=3`, train) | Full scene | 0.90 | 83.04% | **96.46%** | **89.25%** | 99.08% | 0.9987 | 0.9687 | 312 | 56 |
| **Python C-Rep** (`k=3`, train) | Full scene | 0.90 | 82.68% | **96.46%** | **89.04%** | 99.06% | 0.9987 | 0.9685 | 320 | 56 |

### 1.3 Main Findings

1. **Strong MATLAB–Python agreement:** On the imbalanced dataset (Experiment A), MATLAB (`F1 = 90.65%`), Python baseline (`F1 = 90.75%`), and Python clean (`F1 = 90.73%`) agree within **0.10 percentage points**, and all three selected `HidSize = 2`.
2. **Why 50/50 undersampling fails on the full scene:** Two separate effects hurt performance:
   - **Prior shift:** Changing the positive class rate from `3.96%` to `50%` multiplies false positives when the model runs on the real scene. In Python B, the theoretical projection from the 50/50 test set (`P = 47.15%`, `F1 = 64.08%`) matches the actual full-scene result (`P = 47.41%`, `F1 = 64.32%`) almost exactly.
   - **Loss of hard negatives:** Discarding ~96% of background pixels removes difficult cloud/urban samples. In Python B, early stopping halted at `n_iter = 22` before separating bright clouds from plastic, lowering `ROC-AUC` from `0.9988` to `0.9729` and `PR-AUC` from `0.9696` to `0.4051`.
3. **Hybrid balancing (`k = 3` + SMOTE / replication) solves most of the damage:** Keeping three times more background samples restores `ROC-AUC = 0.9987` and `PR-AUC = 0.9687`, increases Recall from `91.10%` to `96.46%`, and raises full-scene F1 from `63.73%` (50/50) back to `89.25%` (SMOTE) and `89.04%` (replication).

---

## 2. Issues Found and Resolved

| # | Issue | Impact | Status |
| :---: | :--- | :--- | :--- |
| 1 | **No real Sentinel-2 files in workspace** | Could not train directly on the Almería scene yet. | Mitigated: built a shared 10-band synthetic scene (`200 × 200`, 3.96% plastic + bright distractors) and kept real-image loaders ready in both MATLAB and Python. |
| 2 | **Missing *Deep Learning Toolbox* in MATLAB R2026b** | `patternnet` / `trainscg` cannot run locally. | Resolved: kept faithful `TrainMLP.m` and added base-MATLAB `TrainMLP_pure.m` (zero toolboxes). |
| 3 | **Typo in PDF Python code (Slides 11–12)** | Slide 11 defines `best_f1_threshold`, while Slide 12 calls `_best_f1_threshold` (`NameError`). | Fixed in `src/mlp_sentinel/train_mlp.py`. |
| 4 | **Docstring mismatch in PDF (Slide 10)** | Comment says `98 %` variance energy, while MATLAB and Python code use `0.9` (`90 %`). | Fixed docstring to match `0.9`. |
| 5 | **"Output logit" wording in PDF (Slide 9)** | Threshold is applied to probabilities in `[0, 1]`, not raw logits. | Documented in code comments and summary. |
| 6 | **Data leakage in PDF baseline** | `hid_size` and threshold `th` are computed on the full matrix `X` including test samples; `MLPClassifier` uses an internal random split for early stopping. | Preserved `pdf_baseline` for PDF comparison and added `train_mlp_clean` (zero test leakage). |
| 7 | **MATLAB→Python array-order bug (`reshape`)** | MATLAB exports CSV in column-major order; NumPy `reshape(H, W)` uses row-major order, which transposed the 2D cyan overlays in the first Python dashboard. | Fixed via `flat_to_map()` using `(row_idx, col_idx)` and verified by a regression test in `tests/test_pipeline.py`. |
| 8 | **Coarse threshold step (`delta = 0.1`)** | In hybrid runs `C-SMOTE` and `C-Rep`, the best threshold hit `0.90` near the top edge of the grid. | Noted for next phase (try `delta = 0.01` and probability calibration). |
| 9 | **Pixel-level random split and spectral ambiguity** | Neighboring pixels leak spatial context between train and test; bright clouds/sand overlap plastic spectra. | Open for next phase (spatial block split and spatial features/models). |

---

## 3. Next Plans (After Lab 02 Baseline)

1. **Apply the new project requirements** once the full assignment instructions are shared.
2. **Switch to real Sentinel-2 data** (Almería scene + manual binary mask, or additional scenes from `https://browser.dataspace.copernicus.eu/`) using `rasterio` and `load_real_sentinel2()`.
3. **Improve thresholding and calibration:**
   - Replace `delta = 0.1` with a finer grid (e.g. `delta = 0.01`) on validation `PR` curves.
   - Test prior-shift probability correction (Saerens method) and `class_weight` / sample weights instead of hard undersampling.
4. **Prevent spatial leakage:** replace random pixel splitting with spatial block splitting (train on one region, test on another).
5. **Compare against stronger baselines:** Logistic Regression, Random Forest, Gradient Boosting, or a small patch-based CNN that uses neighboring pixels to separate clouds from plastic greenhouses.
