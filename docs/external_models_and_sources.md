# External Models, Published Benchmarks, and Verified Sources for Sentinel-2 Plastic Greenhouse Detection

> Correction: The local exported scene has pixels of about 21 m, not 10 m.
> The native Sentinel-2 band resolutions and the resolutions in external studies are separate.

This document reviews published methods, open-source repositories, and ready-to-use machine learning and Earth Observation (EO) models for mapping plastic-covered greenhouses (PCGs) in Sentinel-2 imagery, with special focus on Almería (Spain) and other Mediterranean agricultural regions. It compares reported literature results against our verified single-date Sentinel-2 L2A Almería MLP baseline and outlines practical models that can be run locally on our dataset.

---

## 1. Our Local Almería MLP Baseline (Reference Point)

Our baseline results (summarized in [summary_and_roadmap.md](summary_and_roadmap.md)) use a single Sentinel-2 L2A scene over Almería (`2026-12-28`, `1530 × 2500 = 3,825,000` pixels, `14.76%` plastic) with 10 raw optical bands (`B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12`) and a shallow pixel-wise MLP (`HidSize = 2`):

| Our Local MLP Experiment | Evaluation Protocol | Precision | Recall | F1 | Accuracy | ROC-AUC | PR-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Exp A** (PDF baseline) | Random 70/15/15 pixel split (Test) | 89.89% | 86.72% | 88.27% | 96.60% | 0.9857 | 0.9238 |
| **Exp A-Clean** (`delta=0.01`, no leakage) | Random pixel split (Test) | 89.33% | 87.27% | 88.28% | 96.58% | 0.9857 | 0.9242 |
| **Exp B** (50/50 undersampling) | Evaluated on real full scene (14.76% prior) | 71.07% | 94.72% | 81.21% | 93.53% | 0.9848 | 0.9140 |
| **Spatial Split** (West → East) | Train West El Ejido (18.94%) → Test unseen East Almería city (4.02%) | 71.04% | 81.47% | 75.90% | 97.92% | 0.9824 | 0.7598 |

---

## 2. Overview of Existing Methods in the Literature

Worldwide remote sensing research on agricultural greenhouses—reviewed systematically by the University of Almería group (Jiménez-Lao et al., 2020 [1])—groups Sentinel-2 plastic greenhouse detection into four main families.

### 2.1 Spectral Indices and Threshold / OBIA Models

Spectral indices exploit the high reflectance of agricultural plastic films in the visible (especially Blue `B02`) and shortwave bands relative to vegetation and bare soil:

- **PMLI (Plastic-Mulched Landcover Index):** Proposed by Lu, Di & Ye (2014) [2] using Landsat-5 TM and decision trees to separate transparent plastic mulch from soil and vegetation; widely reused as a baseline index in Sentinel-2 comparisons.
- **PGI and RPGI (Plastic Greenhouse Index / Retrogressive PGI):** Developed by Yang et al. (2017) [3] on medium-resolution satellite imagery (Weifang, China), achieving **91.2% OA** and **Kappa = 0.83** with PGI. RPGI was designed to reduce sensitivity to crops growing underneath plastic roofs.
- **Sentinel-2 RPGI Adaptation and Sentinel Hub Custom Script:** Ibrahim & Gobin (2021) [4] adapted RPGI to Sentinel-2, achieving **Recall (Sensitivity) > 95%** for plastic and non-plastic greenhouses and **Precision > 90%** for temporary covers and non-plastic greenhouses (with lower precision for plastic greenhouses in their regional subset due to low class representation; F1 and Kappa were not reported). Their formula is published as a ready-to-use Sentinel Hub Custom Script [5]:

  $$
  \text{RPGI} = \frac{B02}{1 - \left(\frac{B02 + B03 + B08}{3}\right)}
  $$

  with a default visualization threshold of `0.13` [5].
- **Multi-Temporal PGHI and OBIA in Almería:** Aguilar et al. (2022) [6] compared 14 Sentinel-2 spectral indices across Almería (Spain), Agadir (Morocco), and Antalya (Turkey) in an object-based image analysis (OBIA) framework. In Almería, seasonal statistics of the Plastic GreenHouse Index (`MAX(PGHI)` and `MEAN(PGHI)`) reached **94.09% OA** [6].
- **IPGHI (Improved Plastic GreenHouse Index):** Senel et al. (2023) [7] benchmarked Sentinel-2 indices across five global sites (Almería, Antalya, Agadir, Weifang, and Nantong). Because raw PGHI misclassified water bodies and bright industrial/white roofs as plastic, they added water and industrial-building masks to create **IPGHI**, reaching **F1 = 93.36%** in Almería (and up to ~90.51% average F1 across sites) [7, 8].
- **Single-Sensor Index vs. Unsupervised Clustering:** Veettil & Quang (2022) [9] evaluated Sentinel-2 spectral indices in Dalat City (Vietnam) and reported **90.8% OA** (compared to 88.7% for Landsat-8 indices and 73.2% for unsupervised K-Means on Sentinel-2).

**Key domain challenge in Almería:** Standalone single-date thresholds often confuse plastic covers with bright urban/industrial roofs, concrete, coastal sand, and bare soil, while summer roof whitewashing (*encalado*—painting plastic with lime to reduce heat) temporarily changes plastic reflectance [6, 7].

### 2.2 Classical Machine Learning Baselines (RF, SVM, kNN, Gradient Boosting)

Classical tabular classifiers remain strong baselines in greenhouse mapping because they work natively on multi-band reflectance, spectral indices, texture, and multi-temporal features:

- **OBIA + Random Forest in Almería:** Novelli et al. (2016) [10] evaluated Sentinel-2 MSI with OBIA and Random Forest in Almería, reporting **94.54% OA** and **Kappa = 0.934**.
- **OBIA + kNN / RF / SVM in the Mediterranean (Turkey):** Balcik, Senel & Goksel (2020) [11] compared kNN, Random Forest, and SVM using OBIA on Sentinel-2 MSI and SPOT-7 in Anamur (Mersin, Turkey). On Sentinel-2 MSI, kNN achieved the top **OA = 88.38%** and **Kappa = 0.83** with RF performing competitively alongside it (on higher-resolution SPOT-7, RF and kNN tied at **91.43% OA** and **Kappa = 0.88**) [11].
- **Pixel-Based Two-Temporal Sentinel-2 (RF vs. SVM vs. 1D-CNN):** Sun et al. (2021) [12] compared pixel-based classifiers on two-date Sentinel-2 imagery (using red-edge and NIR spectral curves):
  - **Random Forest:** Producer's Accuracy (Recall) = **86.32%**, User's Accuracy (Precision) = **79.96%**, **Kappa = 0.75**.
  - **SVM (RBF kernel):** **Kappa = 0.77** (User's Accuracy +1.38% higher than RF).
- **Multi-Source Google Earth Engine + Random Forest:** Li et al. (2023) [13] combined Sentinel-2 spectra, spectral indices, texture, Sentinel-1 SAR backscatter, and terrain in GEE Random Forest over Central Yunnan (China), reporting baseline multi-feature **OA = 88.04%** and **F1 = 95.60%**, rising to an average **F1 = 96.63%** after feature optimization.
- **Gradient Boosted Decision Trees (XGBoost / LightGBM / HistGradientBoosting):** Modern GBDT libraries—XGBoost [14], LightGBM [15], and scikit-learn's `HistGradientBoostingClassifier` [16]—are widely used on tabular remote sensing features because they model non-linear band interactions much faster than kernel SVMs and handle millions of pixels efficiently.

### 2.3 Deep Learning and Global Mapping Models

Deep neural networks incorporate spectral-curve structure (1D-CNN) or spatial neighborhood context (2D encoder-decoder segmentation):

- **Two-Temporal 1D-CNN:** Sun et al. (2021) [12] showed that a pixel-level 1D-CNN over two-date Sentinel-2 spectra outperformed both RF and SVM-R, reaching **Kappa = 0.81** (+0.67% OA, +0.04 Kappa, +4.36% Recall/PA, and +5.38% Precision/UA over the comparative ML baselines).
- **Global-PCG-10 (APC-Net + Active Learning, Sentinel-2):** Niu et al. (2025) [17] created the first 10 m global plastic-covered greenhouse map from multi-temporal Sentinel-2 L2A imagery using RF weak labels refined via active learning and **APC-Net** (an encoder-decoder CNN with multi-scale dilated convolutions and non-local attention; code released on GitHub [18] and dataset on Figshare [19]). The authors reported **92.08% global OA** (and **98.04% ± 0.12%** on random-sample validation) [17]. Crucially, in an independent validation over **Almería** using 1,135 WorldView-3 reference polygons, Aguilar et al. (2026) [8] measured **Global-PCG-10 at F1 = 88.05%** (range **62.69%–88.05%** across five global sites). It achieved the highest Recall among tested global products in Almería, with a tendency toward slight over-detection (lower Precision) [8].
- **Index-Feature-Spatial-Attention Deep Learning (IFSA_DLM vs. U-Net):** Lu et al. (2025) [20] proposed a dual-branch spatial-attention CNN fusing Sentinel-2 10 m bands and spectral indices for plastic-mulched agricultural land, outperforming U-Net, ResUNet, and ResUNet++ baselines with **OA = 94.48%**, **F1 = 93.38%**, and **mIoU = 87.69%**.
- **Prior-Knowledge Pseudo-Labeling + Deep Learning (`PGMpkdl`):** Zhou et al. (2024) [21] released an open-source pipeline (`PGMpkdl` on GitHub [22]) that uses prior spectral knowledge (APGI + Sentinel-1/2 thresholds) to generate automatic pseudo-labels for training deep segmentation networks without costly manual digitization.
- **U-Net, DeepLabV3+, SegFormer, and APCNet with Super-Resolution:** Bai et al. (2026) [23] benchmarked **U-Net**, **DeepLabV3+**, **SegFormer** (vision transformer), and **APCNet** under identical spatial folds on Sentinel-2 imagery paired with APGI-guided three-stage super-resolution, showing that recovering fine spatial structure consistently increases IoU and F1 over direct 10 m segmentation.
- **Higher-Resolution (VHR) Reference Benchmarks (Not Sentinel-2):** For perspective on how spatial resolution affects boundary errors, commercial 3 m PlanetScope global mapping by Tong et al. (2024) [24] reached **F1 = 92.27%** in Aguilar et al.'s Almería validation (56.25%–92.27% across five global sites) [8]. Sub-meter VHR semantic segmentation networks—such as **PODD** using **DeepLabv3+ (ResNet-101)** on Gaofen-2 (0.81 m pan / 3.24 m MS) with **mIoU = 95.8%** (Feng et al., 2022 [25]) and **U-FDS Net** (a U-Net variant) on 0.95 m Google Earth imagery with **mIoU = 93.1%**, **OA = 98.7%**, **Precision = 91.4%**, **Recall = 91.0%**, and **Kappa = 0.867** (Mo, Zhou & Chen, 2023 [26])—achieve even sharper polygon boundaries because mixed 10 m edge pixels disappear at < 1 m resolution.

### 2.4 Pretrained Earth Observation (EO) Toolkits and Foundation Models

Although no single off-the-shelf Hugging Face model is pretrained *solely* for plastic greenhouse segmentation, several mature open-source PyTorch ecosystems provide Sentinel-2 pretrained encoders ready for fine-tuning on Almería masks:

- **Segmentation Models PyTorch (`SMP`)** [27]: Provides ready-made `Unet`, `DeepLabV3Plus`, `FPN`, and `SegFormer` (MiT encoders) architectures where setting `in_channels=10` adapts the first convolution layer directly to our 10 Sentinel-2 bands.
- **Microsoft TorchGeo** [28, 29, 30]: Provides multispectral Sentinel-2 pretrained weights (such as SSL4EO-S12 `SENTINEL2_ALL_MOCO` ResNet/ViT backbones) trained via self-supervised learning on millions of Sentinel-2 patches, avoiding ImageNet RGB mismatch.
- **IBM / NASA Prithvi-EO-2.0 and TerraTorch** [31, 32, 33]: Prithvi-EO-2.0 (`300M` and `600M` ViT foundation models hosted on Hugging Face [31] and fine-tuned via TerraTorch [33]) is pretrained on 6 Harmonized Landsat and Sentinel-2 (HLS) bands: `BLUE`, `GREEN`, `RED`, `NIR_NARROW`, `SWIR_1`, and `SWIR_2` [31, 32]. All 6 bands are present in our local 10-band Sentinel-2 L2A dataset (`B02, B03, B04, B8A, B11, B12`).

---

## 3. Indicative Comparison Against Our Almería MLP Baseline

> **Important methodological caveat (NOT a 1:1 benchmark):** The studies below differ substantially in study area, plastic prevalence, single-date vs. multi-temporal inputs, sensor resolution (10 m Sentinel-2 vs. 0.8–3 m VHR), ground-truth digitization (pixel mask vs. WorldView-3 polygons), and validation design (random pixel split vs. object-based validation vs. strict geographic West→East holdout). Numbers should therefore be read as **indicative context**, not direct head-to-head rankings.

| Study / Model | Region & Sensor | Input & Method | Precision / UA | Recall / PA | F1 | IoU / mIoU | OA | Kappa | Source |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **Our MLP (Exp A-Clean, `HidSize=2`)** | **Almería, Spain** (S2 L2A, 10 m) | Single-date, 10 bands, pixel-wise MLP (random split) | 89.33% | 87.27% | **88.28%** | — | 96.58% | — | Local |
| **Our MLP (Spatial Split West→East)** | **Almería, Spain** (S2 L2A, 10 m) | Single-date, 10 bands, pixel-wise MLP (unseen East city) | 71.04% | 81.47% | **75.90%** | — | 97.92% | — | Local |
| **Senel et al. (2023) / Aguilar et al. (2026) — IPGHI** | **Almería, Spain** (S2, 10 m) | Multi-temporal S2 spectral index + water/urban masks | *(highest in benchmark)* | — | **93.36%** | — | *(highest)* | *(highest)* | [7, 8] |
| **Novelli et al. (2016) — OBIA + RF** | **Almería, Spain** (S2 MSI, 10 m) | Object-based segmentation + Random Forest | — | — | — | — | **94.54%** | **0.934** | [10] |
| **Aguilar et al. (2022) — OBIA + PGHI** | **Almería, Spain** (S2 time series) | Multi-temporal S2 (`MAX/MEAN PGHI`) + OBIA | — | — | — | — | **94.09%** | — | [6] |
| **Niu et al. (2025) — Global-PCG-10 (APC-Net)** | **Almería validation** (S2, 10 m) | Multi-temporal S2, RF weak labels + active learning + APC-Net | *(lower; slight over-detection)* | *(highest of global maps)* | **88.05%** | — | 92.08% *(global)* | — | [17, 8] |
| **Balcik et al. (2020) — OBIA + kNN / RF** | Anamur, Turkey (S2 MSI, 10 m) | Mediterranean OBIA (kNN top on S2; RF competitive) | — | — | — | — | **88.38%** | **0.83** | [11] |
| **Sun et al. (2021) — RF (pixel)** | China (Two-temporal S2) | Two-date S2 spectral curves, pixel-based RF | 79.96% | 86.32% | — | — | — | **0.75** | [12] |
| **Sun et al. (2021) — SVM-R (pixel)** | China (Two-temporal S2) | Two-date S2 spectral curves, RBF SVM | +1.38% vs RF | — | — | — | — | **0.77** | [12] |
| **Sun et al. (2021) — 1D-CNN (pixel)** | China (Two-temporal S2) | Two-date S2 spectral curves, 1D-CNN | +5.38% vs ML | +4.36% vs ML | — | — | +0.67% vs ML | **0.81** | [12] |
| **Li et al. (2023) — GEE Random Forest** | Central Yunnan, China (S2 + S1 + DEM) | Multi-source RF + feature optimization | — | — | **95.60%–96.63%** | — | **88.04%** *(baseline)* | — | [13] |
| **Lu et al. (2025) — IFSA_DLM (CNN)** | Large-scale China (S2, 10 m; plastic mulch) | Dual-branch index + spatial attention CNN (vs U-Net) | — | — | **93.38%** | **87.69%** (mIoU) | **94.48%** | — | [20] |
| **Veettil & Quang (2022) — S2 Indices** | Dalat City, Vietnam (S2, 10 m) | Spectral index thresholding (vs K-Means 73.2% OA) | — | — | — | — | **90.8%** | — | [9] |
| **Yang et al. (2017) — PGI** | Weifang, China (Medium-res Landsat) | Original Plastic Greenhouse Index threshold | — | — | — | — | **91.2%** | **0.83** | [3] |
| **Ibrahim & Gobin (2021) — S2 RPGI** | Belgium (S2, 10 m) | RPGI threshold for agricultural plastic covers | > 90% *(temp/non-plastic)* | **> 95%** | — | — | — | — | [4] |
| *Tong et al. (2024) — Global Map (VHR ref.)* | *Almería validation (PlanetScope, 3 m)* | *Higher-resolution 3 m commercial optical imagery* | — | — | *92.27%* | — | — | — | [24, 8] |
| *Mo et al. (2023) — U-FDS Net (VHR ref.)* | *Beijing & Shandong (Google Earth, 0.95 m)* | *Sub-meter U-Net variant with dense supervision* | *91.4%* | *91.0%* | — | *93.1% (mIoU)* | *98.7%* | *0.867* | [26] |
| *Feng et al. (2022) — PODD DeepLabv3+ (VHR ref.)* | *China (Gaofen-2, 0.81 m / 3.24 m)* | *YOLOX + DeepLabv3+ (ResNet-101) dual-task* | — | — | — | *95.8% (mIoU)* | — | — | [25] |

### Key Takeaways from the Comparison

1. **Our tiny single-date MLP is surprisingly competitive on in-distribution Almería pixels:** With only 10 single-date bands and `HidSize = 2`, `Exp A-Clean` (`F1 = 88.28%`, `OA = 96.58%`) sits close to the independent Almería F1 of the global multi-temporal `Global-PCG-10` Sentinel-2 product (`88.05%`) [8], though our random split benefits from spatial autocorrelation between neighboring pixels.
2. **Spatial context and multi-temporal/index masking explain the ~5–17 point gap:** On our strict West→East spatial split (`F1 = 75.90%`, `Precision = 71.04%`), our pixel-only MLP suffers false positives on bright urban roofs, roads, and coastal sand. In contrast, the strongest Almería Sentinel-2 benchmarks—**IPGHI (`F1 = 93.36%`)** [7, 8], **OBIA + RF (`OA = 94.54%`, `Kappa = 0.934`)** [10], and **OBIA + multi-temporal PGHI (`OA = 94.09%`)** [6]—all combine **spatial grouping (OBIA or CNN receptive fields)** and/or **urban/water masking or multi-temporal compositing**.
3. **Why Overall Accuracy alone is misleading:** In our spatial split, `OA` rises to `97.92%` even while `F1` drops to `75.90%`, because the unseen East test half contains only `4.02%` plastic. Literature evaluations that report `F1`, `Precision`, `Recall`, `IoU`, and `Kappa` (such as [7, 8, 12, 20, 26]) give a much more reliable signal than `OA` alone.

---

## 4. Practical Ready-to-Use Local Baselines for Our Almería Dataset

Our local Python environment (`.venv`) currently includes `scikit-learn 1.5.2`, `numpy 1.26.4`, and `scipy 1.13.1`, and our Almería scene has `3,825,000` pixels (`1530 × 2500`, 10 bands). Below is a practical, tiered roadmap of models we can run directly on the **exact same clean splits** (both random Test and West→East spatial split) for a true 1:1 local benchmark.

### Tier 1 — Immediate Zero-Install Baselines (Ready Now in `.venv`)

| Model | Implementation | Why Run It Locally | Expected Speed & Practical Notes |
| :--- | :--- | :--- | :--- |
| **Spectral Index Threshold (`RPGI` / `PGI`)** | Pure NumPy using Sentinel Hub formula `B02 / (1 - (B02+B03+B08)/3)` [4, 5] | Zero-training physical baseline; shows how much supervised learning improves over a 1-feature index. | Instant (< 1 s for 3.8M px). Tune threshold on validation PR curve (do not hardcode `0.13` without reflectance scaling check). |
| **Logistic Regression** | `sklearn.linear_model.LogisticRegression` [34] | Linear baseline; quantifies the value of non-linear boundaries in our MLP. | Fast (~10–30 s on 2.7M train px with `StandardScaler` + `solver="lbfgs"`). |
| **HistGradientBoostingClassifier** | `sklearn.ensemble.HistGradientBoostingClassifier` [16] | Native scikit-learn histogram GBDT (similar to LightGBM); usually the strongest fast tabular baseline on millions of pixels. | Fast (~15–45 s on 2.7M train px). Handles reflectance outliers without scaling and pairs cleanly with engineered spectral + 3×3 neighborhood features. |
| **RandomForestClassifier** | `sklearn.ensemble.RandomForestClassifier` [35] | Direct pixel-level counterpart to the classic Sentinel-2 greenhouse literature [10, 11, 12, 13]. | Slower on 2.7M pixels; cap `max_depth` (e.g., `16–20`), use `n_jobs=-1`, or train on a stratified subsample (e.g., 200k–500k px) for fast turnaround. |

*(Note: RBF-kernel `SVC` does not scale well to 2.7M pixels due to quadratic/cubic runtime; if an SVM baseline is desired, use a stratified subsample of ~20k–50k pixels or `LinearSVC`.)*

### Tier 2 — Optional High-Speed Tabular Upgrades (`pip install`)

- **LightGBM** [15] and **XGBoost** [14]: Drop-in alternatives to `HistGradientBoostingClassifier` offering finer regularization, built-in feature importance, and direct `scale_pos_weight` tuning for imbalanced scenes without destructive 50/50 undersampling.

### Tier 3 — Spatial Patch-Based Deep Learning and Pretrained EO Models (Requires PyTorch)

To directly address our West→East urban false positives (`Precision = 71.04%`), a 2D segmentation network can use spatial shape and texture across neighboring pixels:

1. **U-Net / DeepLabV3+ / SegFormer via `segmentation-models-pytorch` (`SMP`)** [27]:
   - Set `in_channels=10` and `classes=1` (binary segmentation with BCE + Dice or Focal loss).
   - Slice the `1530 × 2500` scene into overlapping patches (e.g., `128 × 128` or `256 × 256`), strictly keeping West training tiles and East test tiles disjoint.
   - **Important small-scene caution:** One `1530 × 2500` scene yields only ~54 non-overlapping `256 × 256` tiles (~35 train, ~19 test). Large encoders can easily overfit on a single scene; prefer a lightweight backbone (e.g., `resnet18` / `mit_b0` SegFormer) with heavy spatial augmentation (flips, 90° rotations) or add multi-date/neighboring Sentinel-2 scenes.
2. **TorchGeo Sentinel-2 Pretrained Encoders (`SSL4EO-S12`)** [28, 29, 30]:
   - Initialize a U-Net/DeepLab encoder with `SENTINEL2_ALL_MOCO` weights from `torchgeo.models` instead of RGB ImageNet weights, reducing overfitting on small single-scene label sets.
3. **Prithvi-EO-2.0 via TerraTorch** [31, 32, 33]:
   - Feed our 6 matching HLS bands (`B02, B03, B04, B8A, B11, B12`) into a frozen or LoRA/head-only fine-tuned `Prithvi-EO-2.0-300M` backbone. Best suited if the project expands to multi-scene or multi-date generalization across Spain/Mediterranean regions.
4. **External Product Cross-Check (No Training Needed):**
   - For qualitative error analysis (noting the 2020 vs. 2026 date gap), our Almería mask and MLP predictions can be visually compared against the open **Global-PCG-10** GeoTIFF layer (Niu et al., 2025 [19]) and the **Almería reference benchmark layers** archived on Zenodo by Aguilar et al. (2026) [8].

---

## 5. Sources Actually Used

Every external number, formula, model architecture, and repository cited in this report comes from the verified sources listed below.

| # | Citation / Short Name | Website / Publisher | Paper / Page / Repository Title | Full URL |
| :-: | :--- | :--- | :--- | :--- |
| [1] | Jiménez-Lao et al. (2020) | MDPI (*Remote Sensing*) | Remote Sensing of Agricultural Greenhouses and Plastic-Mulched Farmland: An Analysis of Worldwide Research | https://doi.org/10.3390/rs12162649 |
| [2] | Lu, Di & Ye (2014) | IEEE (*IEEE JSTARS*) | A Decision-Tree Classifier for Extracting Transparent Plastic-Mulched Landcover from Landsat-5 TM Images | https://doi.org/10.1109/JSTARS.2014.2327226 |
| [3] | Yang et al. (2017) | Elsevier (*ISPRS J. Photogramm. Remote Sens.*) | Mapping plastic greenhouse with medium spatial resolution satellite data: Development of a new spectral index | https://doi.org/10.1016/j.isprsjprs.2017.03.002 |
| [4] | Ibrahim & Gobin (2021) | MDPI (*Remote Sensing*) | Sentinel-2 Recognition of Uncovered and Plastic Covered Agricultural Soil | https://doi.org/10.3390/rs13214195 |
| [5] | Sentinel Hub Custom Scripts | Sentinel Hub / Sinergise (and GitHub) | Plastic Greenhouse Index (`sentinel-2/plastic_greenhouse`) | https://custom-scripts.sentinel-hub.com/custom-scripts/sentinel-2/plastic_greenhouse/ (repo: https://github.com/sentinel-hub/custom-scripts) |
| [6] | Aguilar et al. (2022) | Taylor & Francis (*GIScience & Remote Sensing*) | Comparison of spectral indices extracted from Sentinel-2 images to map plastic covered greenhouses through an object-based approach | https://doi.org/10.1080/15481603.2022.2071057 |
| [7] | Senel et al. (2023) | IEEE (*IEEE JSTARS*) | A Comprehensive Benchmarking of the Available Spectral Indices Based on Sentinel-2 for Large-Scale Mapping of Plastic-Covered Greenhouses | https://doi.org/10.1109/JSTARS.2023.3294830 |
| [8] | Aguilar et al. (2026) | Zenodo (supporting *IEEE JSTARS*) | Large-Scale Mapping of Plastic-Covered Greenhouses by Satellite Imagery: Existing Global Maps | https://doi.org/10.5281/zenodo.19487195 |
| [9] | Veettil & Quang (2022) | Springer (*Environ. Sci. Pollut. Res.*) | Landsat-8 and Sentinel-2 data for mapping plastic-covered greenhouse farming areas: a study from Dalat City (Lam Dong Province), Vietnam | https://doi.org/10.1007/s11356-022-20969-6 |
| [10] | Novelli et al. (2016) | Elsevier (*Int. J. Appl. Earth Obs. Geoinf.*) | Performance evaluation of object based greenhouse detection from Sentinel-2 MSI and Landsat 8 OLI data: A case study from Almería (Spain) | https://doi.org/10.1016/j.jag.2016.07.011 |
| [11] | Balcik, Senel & Goksel (2020) | IEEE (*IEEE JSTARS*) | Object-Based Classification of Greenhouses Using Sentinel-2 MSI and SPOT-7 Images: A Case Study from Anamur (Mersin), Turkey | https://doi.org/10.1109/JSTARS.2020.2996315 |
| [12] | Sun et al. (2021) | MDPI (*Remote Sensing*) | Mapping Plastic Greenhouses with Two-Temporal Sentinel-2 Images and 1D-CNN Deep Learning | https://doi.org/10.3390/rs13142820 |
| [13] | Li et al. (2023) | MDPI (*Remote Sensing*) | Combining Multi-Source Data and Feature Optimization for Plastic-Covered Greenhouse Extraction and Mapping Using the Google Earth Engine: A Case in Central Yunnan Province, China | https://doi.org/10.3390/rs15133287 |
| [14] | XGBoost Documentation | Read the Docs (XGBoost) | XGBoost Official Documentation | https://xgboost.readthedocs.io/ |
| [15] | LightGBM Documentation | Read the Docs (LightGBM) | LightGBM Official Documentation | https://lightgbm.readthedocs.io/ |
| [16] | scikit-learn (`HistGradientBoostingClassifier`) | scikit-learn.org | `sklearn.ensemble.HistGradientBoostingClassifier` API Documentation | https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html |
| [17] | Niu et al. (2025) | Copernicus Publications (*Earth System Science Data*) | Global-PCG-10: a 10 m global map of plastic-covered greenhouses derived from Sentinel-2 in 2020 | https://doi.org/10.5194/essd-17-5065-2025 |
| [18] | APC-Net Code Repository | GitHub (`MrSuperNiu`) | `MrSuperNiu/APCNet` | https://github.com/MrSuperNiu/APCNet |
| [19] | Global-PCG-10 Dataset | Figshare | Global-PCG-10 Dataset Archive (Niu et al., 2025) | https://doi.org/10.6084/m9.figshare.27731148 |
| [20] | Lu et al. (2025) | Elsevier (*Science of Remote Sensing*) | Large-scale mapping of plastic-mulched land from Sentinel-2 using an index-feature-spatial-attention fused deep learning model | https://doi.org/10.1016/j.srs.2024.100188 |
| [21] | Zhou et al. (2024) | Elsevier (*Int. J. Appl. Earth Obs. Geoinf.*) | A novel approach: Coupling prior knowledge and deep learning methods for large-scale plastic greenhouse extraction using Sentinel-1/2 data | https://doi.org/10.1016/j.jag.2024.104073 |
| [22] | PGMpkdl Code Repository | GitHub (`friendszc`) | `Plastic-Greenhouse-Mapping-Coupling-Prior-Knowledge-and-Deep-Learning-PGMpkdl` | https://github.com/friendszc/Plastic-Greenhouse-Mapping-Coupling-Prior-Knowledge-and-Deep-Learning-PGMpkdl |
| [23] | Bai et al. (2026) | MDPI (*Remote Sensing*) | Plastic Greenhouse Extraction Based on Index-Guided Three-Stage Large-Factor Remote Sensing Image Super-Resolution Reconstruction | https://doi.org/10.3390/rs18183108 |
| [24] | Tong et al. (2024) | Nature Portfolio (*Nature Food*) | Global area boom for greenhouse cultivation revealed by satellite mapping | https://doi.org/10.1038/s43016-024-00985-0 |
| [25] | Feng et al. (2022) | MDPI (*Remote Sensing*) | PODD: A Dual-Task Detection for Greenhouse Extraction Based on Deep Learning | https://doi.org/10.3390/rs14195064 |
| [26] | Mo, Zhou & Chen (2023) | MDPI (*Remote Sensing*) | Extracting Plastic Greenhouses from Remote Sensing Images with a Novel U-FDS Net | https://doi.org/10.3390/rs15245736 |
| [27] | Segmentation Models PyTorch (SMP) | GitHub (`qubvel-org`) | `qubvel-org/segmentation_models.pytorch` | https://github.com/qubvel-org/segmentation_models.pytorch |
| [28] | Microsoft TorchGeo | GitHub (`microsoft`) | `microsoft/torchgeo` | https://github.com/microsoft/torchgeo |
| [29] | TorchGeo Models API | TorchGeo Documentation (`docs.torchgeo.org`) | `torchgeo.models` API Reference | https://docs.torchgeo.org/en/latest/api/models.html |
| [30] | TorchGeo Pretrained Weights Guide | TorchGeo Documentation (`docs.torchgeo.org`) | Pretrained Weights Tutorial (including `SENTINEL2_ALL_MOCO`) | https://docs.torchgeo.org/en/latest/tutorials/weights.html |
| [31] | IBM / NASA Geospatial on Hugging Face | Hugging Face (`ibm-nasa-geospatial`) | Prithvi-EO-2.0 Pretrained Models (`Prithvi-EO-2.0-300M`, `Prithvi-EO-2.0-600M`) | https://huggingface.co/ibm-nasa-geospatial |
| [32] | Prithvi-EO-2.0 Repository | GitHub (`NASA-IMPACT`) | `NASA-IMPACT/Prithvi-EO-2.0` | https://github.com/NASA-IMPACT/Prithvi-EO-2.0 |
| [33] | TerraTorch Repository | GitHub (`IBM`) | `IBM/terratorch` | https://github.com/IBM/terratorch |
| [34] | scikit-learn (`LogisticRegression`) | scikit-learn.org | `sklearn.linear_model.LogisticRegression` API Documentation | https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html |
| [35] | scikit-learn (`RandomForestClassifier`) | scikit-learn.org | `sklearn.ensemble.RandomForestClassifier` API Documentation | https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html |
