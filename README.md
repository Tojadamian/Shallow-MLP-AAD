# Lab 02 — Shallow and Improved MLP for Plastic Greenhouse Detection (Sentinel-2)

This repository implements the Lab 02 practical work from [Lab02-(MLPsentinel).pdf](file:///Users/damianstochla/Documents/Vigo/ADD/module3/practice/Lab02-(MLPsentinel).pdf) in two stages (MATLAB prototype → modular Python codebase) and extends it with an off-the-shelf model benchmark and an improved **v2 MLP**. All `.py` and `.m` files stay strictly `≤ 160` lines and include low-level English comments explaining each step.

---

## Project Structure

```text
practice/
├── Lab02-(MLPsentinel).pdf
├── docs/
│   ├── theoretical_problems.md          # Solutions to Slide 3 (Problems 1–3)
│   ├── summary_and_roadmap.md           # Lab 02 synthetic + real v1 results and issues
│   ├── external_models_and_sources.md   # Literature review + 35 verified sources
│   └── mlp_improvement_research.md      # MLP upgrade study + 53 verified sources
├── matlab/                              # Base-MATLAB (no toolbox) + DLT prototype
│   ├── TrainMLP.m / TrainMLP_pure.m     # Faithful PDF trainer + base-MATLAB version
│   ├── mlp_pure_core.m / mlp_pure_split_scale.m / find_best_f1_threshold.m
│   ├── build_dataset.m / evaluate_metrics.m / save_lab02_figure.m
│   ├── create_mask.m / label_background.m / apply_polygon_mask.m / blend_mask_overlay.m
│   └── run_lab02.m / run_almeria.m      # Synthetic and real Almeria entry points
├── src/mlp_sentinel/
│   ├── config.py / data.py / data_real.py / balancing.py / evaluate.py
│   ├── mlp_utils.py / train_mlp.py      # v1 Lab 02 baseline + leakage-free trainer
│   ├── synthetic_experiments.py / pipeline.py / visualize.py
│   ├── almeria_experiments.py / almeria_extensions.py / pipeline_almeria.py / visualize_almeria.py
│   ├── benchmark_models.py / benchmark_plot.py           # RPGI, LogReg, RF, HistGB
│   ├── features.py / calibration.py / spatial_eval.py    # v2 indices, 3x3/5x5 stats, morphology
│   └── mlp_v2.py / pipeline_v2.py / v2_reporting.py / visualize_v2.py
├── tests/                               # 21 unit & regression tests
│   ├── test_pipeline.py / test_data_and_viz.py / test_mlp_v2.py
├── data/                                # NOT included in delivery .zip (local only)
├── outputs/                             # Saved JSON metrics and PNG figures
├── requirements.txt
└── pytest.ini
```

---

## How to Reproduce All Experiments (For Report & Presentation)

### 1. Setup Python Environment

```bash
cd /Users/damianstochla/Documents/Vigo/ADD/module3/practice
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -v                      # 21 unit & regression tests (~10 s)
```

### 2. MATLAB Prototype (Optional Verification)

```matlab
cd('/Users/damianstochla/Documents/Vigo/ADD/module3/practice/matlab')
run_lab02        % Generates data/synthetic_s2.csv, outputs/matlab_summary.json, PNG
run_almeria      % Runs real Almeria scene (requires data/almeria/ 10 TIFFs + mask.png)
```

### 3. Python Pipelines (Synthetic, Real v1, Ready Models, Improved v2)

```bash
# A) Synthetic parity benchmark against MATLAB (~15 s)
PYTHONPATH=src .venv/bin/python -m mlp_sentinel.pipeline

# B) Real Almeria v1 baseline: Exp A, B (50/50), A-Clean, B-Clean, C-SMOTE, Spatial Split (~7 min)
PYTHONPATH=src .venv/bin/python -m mlp_sentinel.pipeline_almeria

# C) Off-the-shelf model comparison: RPGI, LogisticRegression, RandomForest, HistGB (~35 s)
PYTHONPATH=src .venv/bin/python -m mlp_sentinel.benchmark_models

# D) Improved MLP (v2) controlled ablation: Step 0 -> Step 5 (~9 min)
PYTHONPATH=src .venv/bin/python -m mlp_sentinel.pipeline_v2
```

---

## Summary of Key Real Almería Results (`2026-12-28`, `1530 × 2500`, 10 bands)

### Unseen Geographic Test: West (El Ejido) → Unseen East (Almería City, `1,071,000` px, `4.02%` plastic)

| Version / Model | Features | Precision | Recall | F1 | Accuracy | ROC-AUC | PR-AUC | FP | FN |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RPGI Index** (Yang 2017) | 3 bands | 44.79% | 80.76% | 57.62% | 95.23% | 0.9688 | 0.5452 | 42,836 | 8,283 |
| **Logistic Regression** | 10 bands | 54.66% | 81.55% | 65.45% | 96.54% | 0.9784 | 0.6749 | 29,115 | 7,943 |
| **Random Forest** (`200k` train) | 10 bands | 64.46% | 84.95% | 73.30% | 97.51% | 0.9830 | 0.7660 | 20,165 | 6,480 |
| **HistGradientBoosting** | 10 bands | 64.77% | 85.84% | 73.83% | 97.55% | 0.9839 | 0.7699 | 20,093 | 6,095 |
| **v1 Baseline MLP** (`HidSize=2`, `tanh`) | 10 bands | 67.89% | 81.86% | 74.22% | 97.71% | 0.9822 | 0.7527 | 16,668 | 7,807 |
| **v2 Step 1** (`Clip+RobustScaler`, `(64,32) ReLU`) | 10 bands | 70.14% | 82.59% | 75.86% | 97.89% | 0.9839 | 0.7579 | 15,136 | 7,493 |
| **v2 Step 2** (`+ 10 Spectral Indices`) | 20 spec | 70.16% | 81.93% | 75.59% | 97.87% | 0.9835 | 0.7487 | 14,996 | 7,779 |
| **v2 Step 3** (`+ 3×3/5×5` Spatial, 5-px buffer) | 44 feat | 77.26% | **86.53%** | 81.63% | 98.43% | **0.9937** | **0.8713** | 10,963 | **5,799** |
| **v2 Step 4** (`+ Isotonic Calibration`) | 44 feat | 77.26% | **86.53%** | 81.63% | 98.43% | **0.9937** | 0.8679 | 10,963 | **5,799** |
| **v2 Step 5 (Final)** (`+ 3×3 Open/Close + min 20 px`) | 44 feat | **82.24%** | 85.84% | **84.00%** | **98.69%** | **0.9937** | 0.8679 | **7,980** | 6,096 |

- **Random 70/15/15 check (pure spectral, zero window overlap):** `v2 Step 2` (20 spectral features) reaches **`F1 = 89.20%`**, **`ROC-AUC = 0.9902`**, **`PR-AUC = 0.9438`**, outperforming both `v1 MLP` (`F1 = 88.28%`, `PR-AUC = 0.9242`) and `HistGradientBoosting` (`F1 = 88.81%`, `PR-AUC = 0.9381`).
- **Diagnostic finding on Saerens SLD EM:** Unsupervised label-shift EM underestimated East prior (`0.60%` vs `4.02%`) because West (giant contiguous greenhouses) → East (smaller scattered urban-adjacent greenhouses) involves spatial covariate shift, not pure label shift.
- **Figures ready for the report:** `outputs/figures/almeria_mlp_v2_ablation.png`, `outputs/figures/almeria_mlp_v2_maps.png`, `outputs/figures/almeria_model_benchmark.png`, `outputs/figures/almeria_dashboard.png`, `outputs/figures/matlab_lab02_results.png`, `outputs/figures/python_lab02_dashboard.png`.

---

## Delivery `.zip` Checklist (Teacher Requirements)

- **Include:** `matlab/`, `src/`, `tests/`, `requirements.txt`, `pytest.ini`, `README.md`, your **Report (PDF)**, and your **Presentation slides (PDF)**.
- **DO NOT include:** `data/` (no `.tiff`, `.mat`, `.csv`, or `mask.png` dataset files!), `.venv/`, `.pytest_cache/`, `__pycache__/`, or `MathWorks/`.
