# Lab 02 — Shallow MLP for Plastic Detection in Sentinel-2 Imagery

This repository implements the Lab 02 practical work from [Lab02-(MLPsentinel).pdf](file:///Users/damianstochla/Documents/Vigo/ADD/module3/practice/Lab02-(MLPsentinel).pdf) in two stages: first a MATLAB prototype, then a modular Python project.

## Project Structure

```text
practice/
├── Lab02-(MLPsentinel).pdf
├── docs/
│   ├── theoretical_problems.md     # Solutions to Slide 3 (Problems 1–3)
│   └── summary_and_roadmap.md      # Results, issues found, and next plans
├── matlab/
│   ├── TrainMLP.m                  # Faithful PDF code (requires Deep Learning Toolbox)
│   ├── TrainMLP_pure.m             # Base-MATLAB equivalent (no toolbox needed)
│   ├── build_dataset.m             # 10-band Sentinel-2 loader & synthetic generator
│   ├── evaluate_metrics.m          # Confusion matrix, P, R, F1, Acc, ROC-AUC
│   └── run_lab02.m                 # Runs checks, Exp A, Exp B, exports CSV/JSON/PNG
├── src/mlp_sentinel/
│   ├── config.py                   # Band list, paths, PDF reference values
│   ├── data.py                     # CSV/real S2 loaders, flat_to_map()
│   ├── balancing.py                # 50/50 undersampling, hybrid (SMOTE/replicate)
│   ├── train_mlp.py                # PDF baseline port + clean leakage-free trainer
│   ├── evaluate.py                 # Metrics, chunked inference, prior-shift formula
│   ├── visualize.py                # Dashboard, loss curves, MATLAB-vs-Python chart
│   └── pipeline.py                 # CLI running all experiments
├── tests/
│   └── test_pipeline.py            # Unit tests and regression checks
├── data/                           # Shared synthetic_s2.csv and synthetic_s2.mat
├── outputs/                        # JSON summaries and PNG figures
├── requirements.txt
└── pytest.ini
```

## How to Run

### 1. MATLAB Prototype

```matlab
cd('/Users/damianstochla/Documents/Vigo/ADD/module3/practice/matlab')
run_lab02
```

Generates `data/synthetic_s2.csv`, `outputs/matlab_summary.json`, and `outputs/figures/matlab_lab02_results.png`.

### 2. Python Tests and Pipeline

```bash
cd /Users/damianstochla/Documents/Vigo/ADD/module3/practice
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -v
PYTHONPATH=src .venv/bin/python -m mlp_sentinel.pipeline
```

Generates `outputs/python_summary.json`, `outputs/figures/python_lab02_dashboard.png`, and `outputs/figures/matlab_vs_python_comparison.png`.

## Key Documents

- Theoretical solutions (Slide 3): [docs/theoretical_problems.md](file:///Users/damianstochla/Documents/Vigo/ADD/module3/practice/docs/theoretical_problems.md)
- Results, issues, and roadmap: [docs/summary_and_roadmap.md](file:///Users/damianstochla/Documents/Vigo/ADD/module3/practice/docs/summary_and_roadmap.md)
