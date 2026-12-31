# Project Instructions — Lab 02 Sentinel-2 MLP

## Language & Style
- Write all documentation, reports, code comments, docstrings, and replies in **simple academic English**: clear, direct, formal, short sentences, avoiding unnecessary jargon.
- Keep code simple and readable. Add short English comments for every non-trivial block.

## Code Size & Cleanliness
- Keep **every `.py` and `.m` file strictly `<= 160` lines** (source and tests). Split cleanly by single responsibility before exceeding this limit.
- Keep zero dead code: remove unused imports, functions, constants, local variables, and duplicated helpers.

## Workflow & Reviews
- For multi-step features, propose a short step-by-step plan before editing code.
- During code reviews or structural splits, do not change model logic, splits, or hyperparameters unless explicitly requested; verify unchanged behavior with tests.

## Research & Citations
- When adding web or literature research to `docs/`, include a **"Sources Actually Used"** table with the exact **website/publisher name, page/paper/repo title, and verified URL** for every source actually cited.

## Universal Commands
```bash
# Check line limits (all files must be <= 160 lines)
wc -l src/mlp_sentinel/*.py tests/*.py matlab/*.m

# Syntax-check and run Python unit tests
.venv/bin/python -m py_compile src/mlp_sentinel/*.py tests/*.py
.venv/bin/pytest -v

# Verify real Almeria scene before running real-scene pipelines
PYTHONPATH=src .venv/bin/python -m mlp_sentinel.verify_scene

# Run pipelines (synthetic, real Almeria, model benchmark, v2 MLP ablation)
PYTHONPATH=src .venv/bin/python -m mlp_sentinel.pipeline
PYTHONPATH=src .venv/bin/python -m mlp_sentinel.pipeline_almeria
PYTHONPATH=src .venv/bin/python -m mlp_sentinel.benchmark_models
PYTHONPATH=src .venv/bin/python -m mlp_sentinel.pipeline_v2
```

```matlab
% MATLAB Command Window (from project root)
cd('matlab')
run_lab02      % synthetic prototype + CSV export for Python parity
create_mask    % interactive polygon mask tool
run_almeria    % real Sentinel-2 Almeria run
```
