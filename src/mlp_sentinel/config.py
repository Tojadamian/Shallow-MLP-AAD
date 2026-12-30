"""Configuration constants and dataclasses for the Lab 02 pipeline."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

# 10 Sentinel-2 bands kept after dropping the 60 m atmospheric bands (B1, B9, B10)
BAND_NAMES = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Reference numbers extracted from Lab02-(MLPsentinel).pdf (Slides 13 and 15)
PDF_REFERENCE = {
    "slide13_imbalanced_test": {
        "TN": 484228, "FN": 2631, "FP": 1828, "TP": 13648,
        "precision": 13648 / (13648 + 1828),
        "recall": 13648 / (13648 + 2631),
        "accuracy": (484228 + 13648) / 502335,
    },
    "slide13_imbalanced_all": {
        "TN": 3228422, "FN": 18125, "FP": 12078, "TP": 90275,
        "precision": 90275 / (90275 + 12078),
        "recall": 90275 / (90275 + 18125),
        "accuracy": (3228422 + 90275) / 3348900,
    },
    "slide15_balanced_test": {
        "TN": 15750, "FN": 310, "FP": 530, "TP": 15930,
        "precision": 15930 / (15930 + 530),
        "recall": 15930 / (15930 + 310),
        "accuracy": (15750 + 15930) / 32520,
    },
}


@dataclass(frozen=True)
class ExperimentConfig:
    """Settings for one training and evaluation run."""

    name: str
    mode: str = "pdf_baseline"          # "pdf_baseline" or "clean"
    balancing: str = "none"             # "none", "undersample_50_50", or "hybrid"
    hybrid_k: int = 3                   # majority = k * minority before oversampling
    hybrid_method: str = "smote"        # "smote" or "replicate"
    train_rate: float = 70.0
    val_rate: float = 15.0
    test_rate: float = 15.0
    hid_size: int = 0                   # < 2 triggers double-training size selection
    energy_th: float = 0.9              # squared-eigenvalue energy threshold
    threshold_delta: float = 0.1        # grid step for F1 threshold search
    random_state: int = 42


def default_synthetic_configs(seed: int = 42) -> Dict[str, ExperimentConfig]:
    """Return the default ExperimentConfig map for the synthetic Lab 02 suite."""
    return {
        "a": ExperimentConfig(name="exp_A_pdf_baseline", mode="pdf_baseline", balancing="none", random_state=seed),
        "b": ExperimentConfig(name="exp_B_pdf_baseline", mode="pdf_baseline", balancing="undersample_50_50", random_state=seed),
        "ac": ExperimentConfig(name="exp_A_clean", mode="clean", balancing="none", random_state=seed),
        "bc": ExperimentConfig(name="exp_B_clean", mode="clean", balancing="undersample_50_50", random_state=seed),
        "c": ExperimentConfig(name="exp_C_smote", mode="clean", balancing="hybrid", hybrid_k=3, hybrid_method="smote", random_state=seed),
        "r": ExperimentConfig(name="exp_C_replicate", mode="clean", balancing="hybrid", hybrid_k=3, hybrid_method="replicate", random_state=seed),
    }
