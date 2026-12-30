# Research Report: Proven Techniques to Improve Our MLP for Sentinel-2 Plastic Greenhouse Detection

This report investigates literature-backed, practical methods to improve our current Multilayer Perceptron (MLP) model for mapping plastic-covered greenhouses (PCGs) in Sentinel-2 Level-2A imagery of Almería, Spain. All recommendations are tailored to our real Almería dataset, our current Python codebase ([mlp_utils.py](file:///Users/damianstochla/Documents/Vigo/ADD/module3/practice/src/mlp_sentinel/mlp_utils.py), [train_mlp.py](file:///Users/damianstochla/Documents/Vigo/ADD/module3/practice/src/mlp_sentinel/train_mlp.py), [data_real.py](file:///Users/damianstochla/Documents/Vigo/ADD/module3/practice/src/mlp_sentinel/data_real.py)), and our local environment (`scikit-learn 1.5.2`, `scipy 1.13.1`, `numpy 1.26.4`).

---

## Executive Summary and Baseline Diagnosis

Our current baseline MLP (ported from [Lab02-(MLPsentinel).pdf](file:///Users/damianstochla/Documents/Vigo/ADD/module3/practice/Lab02-(MLPsentinel).pdf)) operates on the real Almería Sentinel-2 L2A scene (`2026-12-28`, `1530 × 2500 = 3,825,000` pixels, `564,659` positive plastic pixels = `14.76%`, 10 raw bands `B2`–`B12`). The pipeline applies `VarianceThreshold(0.0)` $\rightarrow$ `MinMaxScaler(-1, 1)` $\rightarrow$ a single `tanh` hidden layer with `HidSize = 2` (forced by the covariance energy rule $Q > 0.9$), logistic output, Adam (`learning_rate_init = 0.01`, `n_iter_no_change = 20`), and F1 thresholding (`delta = 0.1`, also tested at `delta = 0.01`).

| Baseline Run (Real Almería Scene) | Evaluation Set | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Exp A-Clean** (no leakage, `delta = 0.01`) | Random Test (15%) | 89.33% | 87.27% | **88.28%** | 0.9857 | 0.9242 |
| **Exp B** (50/50 undersampling, `th = 0.50`) | Full Scene (14.76%) | 71.07% | 94.72% | **81.21%** | 0.9848 | 0.9140 |
| **Spatial Split** (West El Ejido 18.94% $\rightarrow$ East) | Unseen East Test (4.02%) | **71.04%** | **81.47%** | **75.90%** | 0.9824 | **0.7598** |

Inspecting our error maps ([summary_and_roadmap.md](file:///Users/damianstochla/Documents/Vigo/ADD/module3/practice/docs/summary_and_roadmap.md)) together with direct statistics of our local raster data reveals **five concrete root causes** behind the `13.25`-point F1 drop on the unseen East region:

1. **Spectral ambiguity on bright non-plastic surfaces:** Without explicit spectral indices and SWIR ratios, the shallow MLP confuses bright urban roofs, roads, coastal beaches/sand, and industrial/airport concrete with whitewashed or bright polyethylene roofs (false positives), while missing darker, aged, or dust-covered roofs and mixed polygon edges (false negatives).
2. **Zero spatial context:** Every pixel is classified independently. Isolated bright urban pixels and narrow road segments trigger "salt-and-pepper" false positives even when surrounded by non-greenhouse land cover.
3. **Severe architectural bottleneck (`HidSize = 2`):** A `10 → 2 → 1` network has only **25 trainable parameters** and projects all 10 bands onto a 2D latent plane before drawing a single linear boundary.
4. **Extreme outlier compression in `MinMaxScaler(-1, 1)`:** Direct inspection of our Almería rasters shows **30 to 71 extreme specular-glint pixels (`0.001%–0.002%`)** with surface reflectance between `1.51` and `1.79`. Because `MinMaxScaler` divides by `(max - min)`, it squashes **99% of all `B2` pixels into `[-1.00, -0.64]`** (`18.2%` of the nominal range) and **99% of all `B12` pixels into `[-1.00, -0.65]`** (`17.7%` of the range).
5. **Prior shift and suboptimal imbalanced training:** Naive 50/50 undersampling inflates false positives nearly `4×` (`55,000 → 217,673`), while geographic transfer from West (`18.94%` plastic) to East (`4.02%` plastic) introduces a `4.7×` prior shift without probability recalibration. In addition, `scikit-learn`'s `MLPClassifier(early_stopping=True)` monitors validation **accuracy**, which is insensitive to minority-class errors.

---

## 1. Spectral Feature Engineering for Sentinel-2 Plastic Greenhouses

### 1.1 Sentinel-2 MSI Band Reference (Our 10 Kept Bands)

Sentinel-2's Multi-Spectral Instrument (MSI) records 13 optical bands (ESA SentiWiki; Copernicus Data Space Ecosystem Documentation). After dropping the three 60 m atmospheric bands (`B1`, `B9`, `B10`), our pipeline retains 10 bands resampled to the 10 m grid:

| Band | Name | Central Wavelength (nm) | Native Resolution | Primary Physical Role in Greenhouse Mapping |
| :--- | :--- | :---: | :---: | :--- |
| **B2** | Blue | 490 | 10 m | Strong scattering/reflection from polyethylene (PE) films |
| **B3** | Green | 560 | 10 m | Visible brightness reference; water vs. land separation |
| **B4** | Red | 665 | 10 m | Chlorophyll absorption under translucent roofs vs. bright red soil/concrete |
| **B5, B6, B7** | Red Edge 1–3 | 705, 740, 783 | 20 m | Canopy chlorophyll & stress underneath plastic covers |
| **B8** | Broad NIR | 842 | 10 m | Strong vegetation reflection inside greenhouses; water absorption |
| **B8A** | Narrow NIR | 865 | 20 m | Narrow vegetation/atmosphere-clean NIR companion to B8 |
| **B11** | SWIR 1 | 1610 | 20 m | Moisture sensitivity; strong contrast between concrete/soil and PE roofs |
| **B12** | SWIR 2 | 2190 | 20 m | Mineral/concrete high reflectance vs. stronger attenuation on plastic/crops |

*(Note: `load_real_sentinel2()` in [data_real.py](file:///Users/damianstochla/Documents/Vigo/ADD/module3/practice/src/mlp_sentinel/data_real.py) currently resamples 20 m bands to 10 m using nearest-neighbor indexing. Switching 20 m bands to bilinear resampling is a minor optional refinement for cleaner polygon boundaries.)*

### 1.2 Verified Spectral Index Formulas for Sentinel-2

An MLP with a small hidden layer cannot easily learn exact rational functions ($a/b$ or $(a-b)/(a+b)$) from raw bands alone. Providing physically meaningful normalized indices and ratios directly as input features converts complex curved decision regions into simpler, near-linear boundaries.

| Index | Exact Sentinel-2 Formula | Reference | Physical Role & Confounder Suppression |
| :--- | :--- | :--- | :--- |
| **PGI** (Plastic Greenhouse Index) | $\dfrac{100 \cdot B2 \cdot (B8 - B4)}{1 - \frac{B2 + B3 + B8}{3}}$ | Yang et al. (2017) | Combines blue plastic scattering ($B2$) with internal vegetation contrast ($B8 - B4$), normalized by background brightness. |
| **RPGI** (Retrogressive PGI) | $\dfrac{B2}{1 - \frac{B2 + B3 + B8}{3}}$ *(or $\times 100$)* | Yang et al. (2017); Sentinel Hub | Drops $(B8 - B4)$ from PGI so detection remains stable across crop growth stages, fallow greenhouses, and winter cycles. |
| **PMLI** (Plastic-Mulched Landcover Index) | $\dfrac{B11 - B4}{B11 + B4}$ | Lu et al. (2014) | Contrasts SWIR 1 against Red; separates plastic films from bare soil, dry sand, and open vegetation. |
| **NDVI** | $\dfrac{B8 - B4}{B8 + B4}$ | Standard optical index | Separates dense open-field vegetation from covered crops, bare soil, concrete, and sea water. |
| **NDWI** | $\dfrac{B3 - B8}{B3 + B8}$ | McFeeters (1996) | Sharply isolates Mediterranean sea water and coastal ponds ($> 0$) from land and plastic roofs ($< 0$). |
| **MNDWI** | $\dfrac{B3 - B11}{B3 + B11}$ | Xu (2006) | Replaces NIR with SWIR 1 to suppress built-up/urban noise in water masking and separate plastic from dry land. |
| **NDBI** | $\dfrac{B11 - B8}{B11 + B8}$ | Zha et al. (2003) | Highlights urban concrete, asphalt, and dry soil ($B11 > B8$, positive NDBI) vs. greenhouses ($B8 > B11$, negative NDBI). |
| **BSI** (Bare Soil Index) | $\dfrac{(B11 + B4) - (B8 + B2)}{(B11 + B4) + (B8 + B2)}$ | Sentinel Hub / standard FCD formulation | Isolates bare soil, dry riverbeds, and coastal sand (positive BSI) from polyethylene roofs (high $B2 + B8 \Rightarrow$ negative BSI). |
| **SWIR Ratio** (`B11/B12`) & **NBR2** | $\dfrac{B11}{B12 + \varepsilon}$ and $\dfrac{B11 - B12}{B11 + B12 + \varepsilon}$ | Standard Sentinel-2 SWIR contrast | Concrete and dry sand have flat SWIR1–SWIR2 slopes (`B11/B12` near `1.2`), whereas plastic roofs drop more steeply at 2190 nm. |
| **NIR/SWIR Ratio** (`B8/B11`) | $\dfrac{B8}{B11 + \varepsilon}$ | Standard Sentinel-2 moisture/cover ratio | Directly expresses NIR-to-SWIR contrast; much higher on greenhouses (and crops) than on urban concrete or bare soil. |

**Important implementation notes for PGI, RPGI, and ratios:**
- **Literature notation note on PGI/RPGI:** In Yang et al. (2017), RPGI is obtained from PGI by dropping the vegetation term $(B8 - B4)$ from the numerator, leaving $B2 / (1 - \text{mean}(B2, B3, B8))$. Some secondary papers multiply RPGI by `100` (which has zero effect after feature scaling) or write $B4$ in the PGI numerator; including both **PGI** and **RPGI** gives the MLP both crop-coupled and crop-invariant plastic signals.
- **Mandatory numerical guard on our Almería scene:** Because PGI and RPGI assume surface reflectance in $[0, 1]$, any pixel with $\text{mean}(B2, B3, B8) \ge 1.0$ causes division by zero or sign inversion. Direct inspection of our Almería scene confirms **42 raw pixels** satisfy $\text{mean}(B2, B3, B8) \ge 1.0$. Therefore, before computing indices, reflectance values **must** be clipped to $[0, 0.99]$ and denominators guarded with $\max(1 - \text{mean}, 0.05)$ (and $+\varepsilon = 10^{-6}$ for all ratio denominators). For raw ratios (`B11/B12`, `B8/B11`), either use the bounded normalized difference (`NBR2`, `-NDBI`) or clip extreme ratio values (e.g., `[0, 5]`) or apply `log1p`.

### 1.3 Empirical Verification on Our Real Almería Scene

To verify that these published indices actually separate greenhouses from the **hard confounders** observed on our error maps, we measured median index values directly on our real Almería dataset (`3,825,000` pixels), separating all land background (`NDWI < 0`, `1,390,867` pixels) and **bright land background** (`NDWI < 0` and `B2 > 0.08`, `292,958` pixels — primarily urban roofs, concrete, bright roads, and coastal sand):

| Feature | Plastic Greenhouses (Median, `n = 564,659`) | All Land Background (Median, `n = 1,390,867`) | Bright Land Confounders (Median, `n = 292,958`) | Separation Effect Against Urban / Sand / Soil FP |
| :--- | ---: | ---: | ---: | :--- |
| **PGI** | **+2.6139** | +0.4162 | +0.7666 | `3.4×` higher on plastic than on bright urban/sand pixels |
| **RPGI** | **+0.2726** | +0.0559 | +0.1288 | `2.1×` higher vs. bright confounders (`4.9×` vs. all land) |
| **PMLI** | **−0.0948** | +0.3778 | +0.1492 | **Opposite sign:** plastic is negative; urban/soil/sand is positive |
| **NDBI** | **−0.2712** | +0.0458 | +0.0163 | **Opposite sign:** strongly separates concrete/urban roofs from plastic |
| **BSI** | **−0.1282** | +0.1084 | +0.0938 | **Opposite sign:** isolates bare soil and coastal sand from plastic |
| **MNDWI** | **+0.0984** | −0.4502 | −0.2362 | **Opposite sign:** cleanly separates plastic roofs from dry bright land |
| **B11 / B12** | **1.6157** | 1.3723 | 1.2339 | Plastic has a markedly steeper SWIR1$\rightarrow$SWIR2 drop than concrete/sand |
| **B8 / B11** | **1.7441** | 0.9124 | 0.9678 | `1.8×` higher on greenhouses than on bright urban/concrete surfaces |
| **NDVI** | +0.1788 | +0.3129 | +0.1473 | Modest alone vs. bright land, useful for filtering open crops/forests |
| **NDWI** | −0.1822 | −0.3947 | −0.2333 | Cleanly separates sea water (`median +0.87` over full scene) from land |

**Key takeaway:** Six indices (`PMLI`, `NDBI`, `BSI`, `MNDWI`, `RPGI`, `PGI`) and both SWIR/NIR ratios (`B11/B12`, `B8/B11`) show strong separation—and four show a complete **sign flip**—between Almería greenhouses and bright non-plastic land pixels. This aligns directly with Sentinel-2 greenhouse studies in Almería and the Mediterranean (Novelli et al., 2016; Nemmaoui et al., 2018; Aguilar et al., 2020; Balcik et al., 2020; Jiménez-Lao et al., 2020). Adding these 10 engineered spectral features expands the MLP input from `10` to `20` features at negligible runtime cost.

---

## 2. Local Spatial Context for an MLP (Without Becoming a CNN)

A standard MLP evaluates one pixel vector $x_{r,c} \in \mathbb{R}^d$ at a time. However, real plastic greenhouses in Almería (*parral* structures) occupy continuous rectangular blocks covering `0.5–2.0 hectares` (`50–200` pixels at 10 m resolution), whereas false-positive urban roofs, roads, and coastal strips are narrower, more fragmented, or surrounded by heterogeneous urban shadows.

Remote sensing studies show that feeding **local neighborhood statistics** and **texture descriptors** as extra tabular columns lets pixel-based classifiers capture spatial homogeneity without switching to a CNN (Haralick et al., 1973; Balcik et al., 2020; Nemmaoui et al., 2018):

### 2.1 Multi-Scale Neighborhood Statistics (`3×3` and `5×5` Windows)

At 10 m resolution, a `3×3` window covers `30 m × 30 m` (one greenhouse span) and a `5×5` window covers `50 m × 50 m` (a greenhouse block plus local surroundings). For a compact subset of high-signal channels—specifically **`B2`, `B8`, `B11`, `RPGI`, `NDBI`, and `BSI`** (6 channels)—we can compute:

1. **Local Mean ($\mu_{w}$ for $w \in \{3, 5\}$):** Smooths sensor noise and dusty roof mottling inside greenhouses, recovering false negatives on aged/dusty roofs while suppressing isolated 1-pixel bright glints on roads or roofs.
2. **Local Standard Deviation ($\sigma_{w}$ for $w \in \{3, 5\}$):** Measures local texture heterogeneity. Greenhouse interiors have moderate-to-low local variance in `RPGI`/`B2`, whereas urban districts (alternating bright roofs, dark streets, shadows) and polygon edges exhibit high local variance.
3. **Center-minus-Local-Mean Contrast ($x - \mu_{5}$):** Explicitly tells the MLP whether a bright pixel is an isolated spike (urban roof/car/glint: $x - \mu_5 \gg 0$) or part of a broad uniform greenhouse roof ($x - \mu_5 \approx 0$).
4. **Optional Local Min / Max (`3×3`):** Useful selectively on `RPGI` or `B2` to detect whether a dark/edge pixel sits directly next to bright plastic (`max_3x3(RPGI)` high).

**Fast vectorized implementation in our environment:** Using `scipy.ndimage.uniform_filter` (already installed in `scipy 1.13.1`), both local mean and local standard deviation over the full `1530 × 2500` raster run in **under 0.2 seconds per channel** via:
$$\mu_w(I) = \operatorname{uniform\_filter}(I, w), \qquad \sigma_w(I) = \sqrt{\max\!\Bigl(\operatorname{uniform\_filter}(I^2, w) - \mu_w(I)^2,\; 0\Bigr)}.$$
*(Compute in `float64` before casting back to `float32` to avoid catastrophic cancellation in $\mathbb{E}[I^2] - \mathbb{E}[I]^2$.)* Adding `3×3` and `5×5` mean + std on 4–6 key channels adds only `16–24` tabular features.

### 2.2 GLCM Texture Features (Haralick Features)

Gray-Level Co-occurrence Matrix (GLCM) features (Haralick et al., 1973) measure second-order spatial patterns—such as **Homogeneity**, **Dissimilarity/Contrast**, **Entropy**, and **Angular Second Moment (ASM)**—and are widely used on Sentinel-2 Blue (`B2`) and SWIR (`B11`/`B12`) bands to separate repeating greenhouse structures from natural terrain and urban fabric (Balcik et al., 2020; Jiménez-Lao et al., 2020).

**Practical engineering trade-off for our `3.825M`-pixel scene:**
- Computing exact sliding-window GLCM via `skimage.feature.graycomatrix` requires installing `scikit-image` (not currently in `.venv`) and is computationally heavy across `3.825M` pixels in pure Python loops unless computed via quantized NumPy co-occurrence shifts or tiled multiprocessing.
- Therefore, **fast `3×3` and `5×5` neighborhood mean/std/contrast features should be implemented first**, and compact 2-feature GLCM (`Homogeneity` and `Dissimilarity` on 16-level quantized `B2` or `RPGI`) should be tested only as an optional second experiment if spatial-split urban false positives remain high.

### 2.3 Critical Leakage Warning for Spatial Features

Once `3×3` or `5×5` spatial features are added, adjacent pixels share overlapping input windows (`1–2` pixels radius). Under a random pixel split, training and test pixels share the **exact same neighborhood pixels**, causing severe data leakage and artificially inflated random-test F1 (Ploton et al., 2020). Spatial features **must** be evaluated strictly with **spatial block cross-validation** and our **West $\rightarrow$ East holdout test** (Section 5).

---

## 3. MLP Architecture, Scaling, Regularization, and Optimization

Recent large-scale tabular benchmarks demonstrate that a **properly scaled, wider, well-regularized plain MLP** is far stronger than commonly assumed and closely competes with specialized tabular neural architectures and tree ensembles (Gorishniy et al., 2021; Kadra et al., 2021). Our current baseline suffers from four concrete architectural and optimization flaws.

### 3.1 Why `HidSize = 2` Is a Severe Bottleneck

In [mlp_utils.py](file:///Users/damianstochla/Documents/Vigo/ADD/module3/practice/src/mlp_sentinel/mlp_utils.py), `hidden_size_from_variance()` trains a 10-neuron hidden layer, computes the covariance matrix $M$ of hidden activations, and sums **squared eigenvalues** $\lambda_i^2$ (`eigvalsh(M) ** 2`) until $Q > 0.90$. This creates a double failure:

1. **Mathematical over-pruning:** Squaring eigenvalues exaggerates the largest eigenvalue quadratically (for example, variance eigenvalues `[3.0, 1.5, 0.8, 0.5, 0.3]` have a top-2 variance share of `73.8%`, but squaring them gives `[9.0, 2.25, 0.64, 0.25, 0.09]`, pushing the top-2 share to `92.0% > 90%`). Combined with collinear optical bands, the rule hits its hard floor of `HidSize = 2` on every single run.
2. **Representational bottleneck:** A `10 → 2 → 1` MLP has only **25 trainable parameters** (`10×2 + 2 + 2×1 + 1`). Every pixel—whether urban concrete, coastal sand, dark aged greenhouse, whitewashed roof, ocean, or forest—is compressed into just 2 scalar hidden features $(h_1, h_2)$, where the output unit can draw only **one straight line**.

Replacing `HidSize = 2` with compact 2-hidden-layer funnel architectures immediately unlocks non-linear feature interactions while remaining fast on `2.6M` training pixels:

| Architecture | Params (10 raw bands) | Params (20 spectral features) | Params (36 spectral + spatial) | Role in Upgrade Plan |
| :--- | ---: | ---: | ---: | :--- |
| `(2,)` *(current baseline)* | 25 | 45 | 77 | Severe underfitting bottleneck |
| **`(32, 16)`** | 897 | 1,217 | 1,729 | Fast Phase 1 sweet spot; low overfitting risk |
| **`(64, 32)`** | 2,785 | 3,425 | 4,449 | Primary target for 20–40 spectral + spatial features |
| **`(128, 64, 32)`** *(Phase 3)* | 11,841 | 13,121 | 15,169 | PyTorch candidate with BatchNorm/LayerNorm + Dropout |

### 3.2 Feature Scaling: `RobustScaler` / `Clip + StandardScaler` vs. `MinMaxScaler(-1, 1)`

Direct measurement of our real Almería scene (`3,825,000` pixels) exposes a major hidden bug caused by `MinMaxScaler(feature_range=(-1, 1))`:

| Band | Median | 99th Percentile | Max | Pixels $> 1.0$ | Where `MinMaxScaler(-1, 1)` Maps 99% of All Pixels |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **B2 (Blue)** | 0.0205 | 0.3204 | **1.7608** | 30 (0.001%) | **`[-1.00, -0.64]`** (only **18.2%** of the `[-1, 1]` range) |
| **B4 (Red)** | 0.0267 | 0.3421 | **1.6090** | 44 (0.001%) | **`[-1.00, -0.57]`** (only **21.3%** of the range) |
| **B8 (NIR)** | 0.0868 | 0.4477 | **1.7896** | 62 (0.002%) | **`[-1.00, -0.50]`** (only **25.0%** of the range) |
| **B11 (SWIR 1)** | 0.0882 | 0.3279 | **1.5148** | 67 (0.002%) | **`[-1.00, -0.57]`** (only **21.6%** of the range) |
| **B12 (SWIR 2)** | 0.0527 | 0.2668 | **1.5080** | 71 (0.002%) | **`[-1.00, -0.65]`** (only **17.7%** of the range) |

Just ~50 specular-glint pixels collapse the effective dynamic range of nearly the entire scene by **4× to 5.6×**, shifting almost all valid inputs far away from zero (into `[-1.0, -0.5]`), where initial biases and `tanh` gradients behave poorly.

**Proven fix (fit strictly on training data):**
1. **Percentile or physical clipping** before scaling (clip raw reflectance to `[0.0, 1.0]`, and clip engineered ratios/indices to training `[p0.1, p99.9]` bounds).
2. Replace `MinMaxScaler(-1, 1)` with either:
   - **`RobustScaler`** (centers by median and divides by interquartile range `IQR = Q75 - Q25`; completely immune to heavy-tailed specular glint and index outliers — `sklearn.preprocessing.RobustScaler`), or
   - **`Clip + StandardScaler`** (zero mean, unit variance after outlier clipping — `sklearn.preprocessing.StandardScaler`, standard in tabular MLPs such as Gorishniy et al., 2021).

### 3.3 Activation Functions: `ReLU`, `GELU`, and `SiLU` vs. `tanh`

As derived in [theoretical_problems.md](file:///Users/damianstochla/Documents/Vigo/ADD/module3/practice/docs/theoretical_problems.md), `tanh` has derivative $\operatorname{sech}^2(v) = 1 - \tanh^2(v)$, which vanishes toward `0` whenever pre-activations become large (saturation), slowing convergence in deeper networks.
- **`ReLU`** ($\max(0, v)$, Glorot et al., 2011): Non-saturating on the positive side, sparse, fast, and directly supported in `scikit-learn` via `MLPClassifier(activation="relu")`. Ideal for **Phase 1 and Phase 2**.
- **`GELU`** ($v\,\Phi(v)$, Hendrycks & Gimpel, 2016) and **`SiLU` / Swish** ($v\,\sigma(v)$, Elfwing et al., 2018): Smooth, non-monotonic modern activations that eliminate the zero-gradient discontinuity at $v = 0$ and frequently yield slightly better calibration and accuracy in tabular MLPs. Ideal for **Phase 3 (PyTorch)** via `torch.nn.GELU` or `torch.nn.SiLU`.

### 3.4 Regularization and Normalization

Widening the MLP from `(2,)` to `(64, 32)` increases capacity; without regularization, the MLP can memorize El Ejido's local reflectance quirks and overfit West vs. East. Following Kadra et al. (2021) ("regularization cocktails" for tabular MLPs) and Gorishniy et al. (2021):

- **L2 Weight Decay:** In `scikit-learn`, tune `MLPClassifier(alpha=...)` across `{1e-4, 1e-3, 1e-2}` (currently stuck at default `1e-4`) using spatial block CV. In PyTorch, use **`AdamW`** with decoupled weight decay (`weight_decay = 1e-3` to `1e-2`, Loshchilov & Hutter, 2017).
- **Normalization Layers (Phase 3 PyTorch):** Insert **`BatchNorm1d`** (Ioffe & Szegedy, 2015) or **`LayerNorm`** (Ba et al., 2016) after each linear layer to stabilize hidden distributions across batches and across geographic shifts (`BatchNorm1d` with large mini-batches `512–2048` works well on homogeneous tabular pixel streams; `LayerNorm` is safer if batch statistics shift strongly between regions).
- **Dropout (Phase 3 PyTorch):** Apply light **`Dropout(p = 0.1–0.2)`** (Srivastava et al., 2014) after hidden activations; higher dropout (`0.5`) usually hurts compact tabular MLPs with 20–40 continuous features.

### 3.5 Optimizer, Learning Rate Schedule, and Early Stopping Metric

- **Learning rate and batch size:** Our baseline uses `learning_rate_init = 0.01` with default `batch_size = 200` on `~2.6M` training pixels. For wider 2-layer ReLU/GELU networks, `0.01` is aggressive and causes noisy updates. Lowering to **`learning_rate_init = 1e-3`** and raising **`batch_size = 1024`** stabilizes gradients and cuts wall-clock epoch time.
- **LR schedule:** In PyTorch, pair `AdamW` with **`CosineAnnealingLR`** (Loshchilov & Hutter, 2016) so the learning rate smoothly decays to near zero at the end of training, improving convergence on fine decision boundaries.
- **Fixing the early-stopping metric:** In `scikit-learn`, `MLPClassifier(early_stopping=True)` always monitors validation **accuracy** (on a random internal split). Under class imbalance (`14.76%` overall, `4.02%` in East), accuracy can plateau while minority-class PR-AUC is still improving. In Phase 3 (PyTorch), early stopping should directly monitor **spatial-validation PR-AUC (Average Precision)** or **validation F1**.

---

## 4. Class Imbalance, Probability Calibration, and Prior-Shift Handling

Our earlier experiments already proved that naive **50/50 undersampling** damages full-scene Precision (`89.89% → 71.07%`) and lowers `PR-AUC` (`0.9242 → 0.9140`) by discarding hard negative pixels and inducing prior shift. The literature provides much cleaner alternatives that preserve **all** hard negatives.

### 4.1 Class-Weighted Binary Cross-Entropy

Instead of deleting majority pixels, weight minority-class errors inside the loss:
$$\mathcal{L}_{\text{wBCE}} = -\frac{1}{N}\sum_{i=1}^{N}\Bigl[w_+ y_i \log p_i + (1 - y_i)\log(1 - p_i)\Bigr].$$
- **Important environment note:** Direct inspection of our installed `scikit-learn 1.5.2` confirms that `MLPClassifier.fit(self, X, y)` accepts neither `class_weight` nor `sample_weight`. Therefore, in Phase 1 (`scikit-learn`), we should **keep the full real imbalanced training set** (preserving all hard urban/sand negatives, which already beat 50/50 and SMOTE in `PR-AUC`) and apply probability calibration + PR-optimal thresholding.
- In **Phase 3 (PyTorch)**, `torch.nn.BCEWithLogitsLoss(pos_weight=...)` natively supports class weighting. Use moderate weights (e.g., $w_+ \in [1.5, 3.0]$, softer than full inverse frequency $5.8$) to lift recall on dusty/aged roofs without severely distorting probabilities.

### 4.2 Focal Loss (For Hard Negatives and Hard Positives)

Lin et al. (2017) introduced **Focal Loss** to solve extreme foreground/background imbalance where easy background pixels overwhelm training gradients:
$$\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t), \qquad p_t = \begin{cases} p, & y = 1 \\ 1 - p, & y = 0. \end{cases}$$
- **Why Focal Loss fits Almería remarkably well:** Roughly `80%–85%` of pixels in our scene are *easy negatives* (Mediterranean sea, dark mountains, open vegetation) where $p_t > 0.98$. With $\gamma = 2.0$, $(1 - 0.98)^2 = 0.0004$, shrinking easy-pixel gradients by `2,500×` and concentrating optimization on the exact failure cases seen on our error maps: **hard negatives** (urban roofs, concrete, coastal sand) and **hard positives** (aged/dusty greenhouse roofs and mixed edges).
- Start with $\gamma \in \{1.5, 2.0\}$ and $\alpha \in \{0.25, 0.50\}$ (keeping all pixels in training), then calibrate output probabilities before thresholding.

### 4.3 Probability Calibration (Platt Scaling and Isotonic Regression)

Neural networks trained with regularization, weighting, or Focal Loss can rank pixels well (high ROC-AUC / PR-AUC) while outputting miscalibrated probabilities (Niculescu-Mizil & Caruana, 2005). Post-hoc calibration fits a monotone mapping $g(p)$ strictly on held-out validation data:
- **Platt / Sigmoid Calibration (`method="sigmoid"`):** Fits a 2-parameter logistic curve $g(z) = \sigma(a z + b)$ on logits/scores. Very low variance, resistant to overfitting, and recommended as the default for MLPs.
- **Isotonic Regression (`method="isotonic"`):** Non-parametric monotone step function; useful when calibration errors are non-sigmoidal and validation size is large ($> 10^4$ pixels, which we easily have).
- Available directly in `scikit-learn` via `CalibratedClassifierCV(estimator, method="sigmoid", cv="prefit")` (or spatial CV folds) and evaluated via Brier score and reliability curves.

### 4.4 Saerens et al. (2002) Prior-Shift Adjustment (SLD Algorithm)

Saerens, Latinne, & Decaestecker (2002) showed that if a well-calibrated classifier is trained under class prior $\pi_{\text{train}} = P_{\text{train}}(y=1)$ and deployed on a target scene with a different prior $\pi_{\text{new}} = P_{\text{new}}(y=1)$ (while class-conditional spectra $p(x \mid y)$ remain similar), Bayes' theorem gives the exact adjusted posterior probability without retraining:

$$p_{\text{new}}(y=1 \mid x) = \frac{\dfrac{\pi_{\text{new}}}{\pi_{\text{train}}}\, p_{\text{train}}(y=1 \mid x)}{\dfrac{\pi_{\text{new}}}{\pi_{\text{train}}}\, p_{\text{train}}(y=1 \mid x) + \dfrac{1 - \pi_{\text{new}}}{1 - \pi_{\text{train}}}\,\bigl(1 - p_{\text{train}}(y=1 \mid x)\bigr)}.$$

When the target prior $\pi_{\text{new}}$ is **unknown** (as in our unseen East test region!), the **SLD Expectation-Maximization (EM)** loop estimates $\hat{\pi}_{\text{new}}$ directly from the unlabeled target probabilities:
1. Initialize $\hat{\pi}^{(0)} = \pi_{\text{train}}$.
2. **E-step:** Compute adjusted target probabilities $p_i^{(t)}$ for all target pixels using the Bayes formula above with $\hat{\pi}^{(t)}$.
3. **M-step:** Update $\hat{\pi}^{(t+1)} = \frac{1}{N_{\text{target}}} \sum_{i=1}^{N_{\text{target}}} p_i^{(t)}$.
4. Repeat until $|\hat{\pi}^{(t+1)} - \hat{\pi}^{(t)}| < 10^{-5}$ (typically converges in 10–30 iterations).

**Two direct payoffs for OUR project:**
1. If any resampled/weighted training scheme is used ($\pi_{\text{train}} = 0.50 \rightarrow \pi_{\text{real}} = 0.1476$), exact closed-form Saerens adjustment immediately removes prior-shift false positives.
2. In our **West $\rightarrow$ East geographic transfer** ($\pi_{\text{West}} = 0.1894 \rightarrow \pi_{\text{East}} = 0.0402$), running SLD EM on the unlabeled East predictions automatically scales down posteriors by the prior odds ratio ($\approx 0.18\times$), sharply reducing urban false positives in Almería city without peeking at East ground-truth labels!

### 4.5 Fine PR-Optimal Thresholding (`delta = 0.01` / Exact PR Curve)

Under class imbalance, Precision-Recall (PR) curves and PR-AUC are strictly more informative than ROC curves or Accuracy (Saito & Rehmsmeier, 2015). Instead of searching a coarse `delta = 0.1` grid (`0.1, 0.2, ..., 0.9`), which clipped near `0.90` in our hybrid experiments:
- Compute the **exact** validation PR curve via `sklearn.metrics.precision_recall_curve(y_val, prob_val)`, evaluate $F_1(\tau) = \frac{2 P(\tau) R(\tau)}{P(\tau) + R(\tau)}$ at all breakpoints (or a fine `delta = 0.01` grid), and select the optimal threshold $\tau^*$ strictly on the validation set (or automate via `sklearn.model_selection.TunedThresholdClassifierCV`, supported in our `sklearn 1.5.2`).

---

## 5. Spatial Validation and Morphological Post-Processing

### 5.1 Spatial Block Cross-Validation (Preventing Autocorrelation Leakage)

Remote sensing pixels exhibit strong spatial autocorrelation: neighboring pixels share identical roof materials, sun angle, atmospheric path, and sensor PSF. Random $k$-fold or random 70/15/15 pixel splits place test pixels immediately beside training pixels, measuring *local interpolation* rather than *geographic generalization* (Roberts et al., 2017; Meyer et al., 2018, 2019; Ploton et al., 2020). Our own West $\rightarrow$ East experiment confirmed this gap empirically (`F1 = 88.28%` random vs. `75.90%` unseen East).

**Recommended validation protocol for our `1530 × 2500` Almería scene:**
1. **Primary Spatial Block CV (for model selection and hyperparameter tuning):** Partition the scene into a **`3 × 5 = 15` spatial block grid** (each block `510 × 500` pixels $\approx 5.1\text{ km} \times 5.0\text{ km}$, far larger than greenhouse polygons and `5×5` neighborhood windows). Assign each block a group ID and run 5-fold **`sklearn.model_selection.GroupKFold(n_splits=5)`** (assigning blocks across folds in a spatially balanced checkerboard/column-stratified layout so every fold includes both dense greenhouse blocks and urban/coastal blocks). Optionally drop a `5`-pixel (`50 m`) spatial buffer along block borders during training when using `5×5` features to guarantee zero window overlap.
2. **Final Geographic Holdout Benchmark:** Retain our existing **West (`col < 1800`, El Ejido, `18.94%`) $\rightarrow$ East (`col >= 1800`, Almería city, `4.02%`)** split as an untouched out-of-region test benchmark, using spatial blocks inside West for validation/thresholding.
3. **Primary metrics:** Always report **Spatial-CV mean $\pm$ std F1 and PR-AUC** plus **West $\rightarrow$ East Test F1, Precision, Recall, and PR-AUC** (never rely on Accuracy alone).

### 5.2 Morphological Post-Processing (Cleaning Pixel Maps)

Pixel-level classifiers—even with `5×5` features—still produce isolated 1–3 pixel false positives on bright roofs/vehicles/sand and small 1–2 pixel internal holes on dusty roofs or inter-span shadows. Standard mathematical morphology plus minimum-area sieving cleanly addresses both error types:

1. **Binary Opening (`scipy.ndimage.binary_opening`, `3×3` cross or square structuring element):** Erosion followed by dilation. Deletes isolated 1–2 pixel bright spikes (roads, small urban rooftops, coastal glints) and breaks thin false bridges between roads and greenhouses.
2. **Binary Closing (`scipy.ndimage.binary_closing`, `3×3` structuring element):** Dilation followed by erosion. Fills small internal holes caused by dark shadows between adjacent greenhouse spans or heavily dusted roof patches, restoring polygon solidity.
3. **Connected-Component Minimum-Area Sieving:** Label 8-connected foreground regions (`scipy.ndimage.label` in our installed `scipy 1.13.1`, or `skimage.morphology.remove_small_objects`) and remove any component smaller than a physically grounded minimum mapping unit `min_pixels`.
   - At 10 m resolution, 1 pixel = `100 m²`. Commercial Almería greenhouses are rarely smaller than `500–1,000 m²` (`5–10` pixels). Testing `min_pixels` $\in \{0, 4, 8, 12, 20\}$ **strictly on spatial validation blocks** removes tiny isolated urban-roof false positives with minimal recall loss.
   - *(Rule: Tune morphological order/structuring size/`min_pixels` only on spatial validation folds, and report both raw-pixel and post-processed metrics so improvements from the MLP itself are never confounded with post-processing.)*

---

## 6. Ranked Step-by-Step Upgrade Plan for Our MLP

To keep experiments disciplined, reproducible, and directly measurable against our baseline (`Random Test F1 = 88.28%`, `West→East Spatial F1 = 75.90%`, `PR-AUC = 0.7598`), we organize all improvements into **three phases** ranked by gain-to-effort ratio.

### Phase 1: Quick Wins Directly in `scikit-learn` MLP (Zero New Packages)

All steps run immediately in our current `.venv` (`numpy 1.26.4`, `sklearn 1.5.2`, `scipy 1.13.1`):

1. **Fix evaluation first — Spatial Block CV + Exact PR Thresholding:** Add a `3×5` spatial block `GroupKFold(5)` evaluator alongside our West $\rightarrow$ East holdout test, and replace the `delta = 0.1` threshold grid with exact `precision_recall_curve` F1 optimization (`delta = 0.01` / exact breakpoints) on spatial validation folds.
2. **Fix outlier compression in scaling:** Clip raw reflectance to `[0.0, 1.0]` (and engineered features to training `[p0.1, p99.9]`) and switch `MinMaxScaler(-1, 1)` to **`RobustScaler`** (also benchmark `Clip + StandardScaler`).
3. **Unlock MLP capacity and activation:** Bypass `HidSize = 2` and test `hidden_layer_sizes = (32, 16)` and `(64, 32)` with `activation = "relu"`, `learning_rate_init = 1e-3`, `batch_size = 1024`, and tuned L2 regularization `alpha` $\in \{10^{-4}, 10^{-3}, 10^{-2}\}$.
4. **Add the 10 verified spectral features (10 $\rightarrow$ 20 inputs):** Append `PGI`, `RPGI`, `PMLI`, `NDVI`, `NDWI`, `MNDWI`, `NDBI`, `BSI`, `NBR2` (or clipped `B11/B12`), and clipped `B8/B11` with the reflectance/denominator numerical guard.
5. **Add Platt calibration + Saerens SLD prior adjustment:** Calibrate validation probabilities via `CalibratedClassifierCV(method="sigmoid", cv="prefit")` and apply the unsupervised SLD EM adjustment when transferring West $\rightarrow$ East.

### Phase 2: Local Spatial Context + Morphological Post-Processing (Still a Tabular MLP)

Still requires zero deep-learning frameworks (uses `scipy.ndimage` already in `.venv`):

1. **Add vectorized `3×3` and `5×5` neighborhood statistics:** Compute `mean`, `std`, and center-minus-mean contrast via `scipy.ndimage.uniform_filter` on 6 high-signal channels (`B2`, `B8`, `B11`, `RPGI`, `NDBI`, `BSI`), expanding the tabular vector to ~`38–44` features. Enforce a `5`-pixel border buffer on spatial block boundaries during training.
2. **Apply validation-tuned morphological post-processing:** Run `binary_opening(3×3)` $\rightarrow$ `binary_closing(3×3)` $\rightarrow$ connected-component minimum-area filter (`scipy.ndimage.label`, tuning `min_pixels` $\in \{4, 8, 12, 20\}$ on spatial validation blocks).
3. **Optional GLCM texture experiment:** Only if urban false positives still dominate East error maps, install `scikit-image` and add 2 lightweight GLCM channels (`Homogeneity` and `Dissimilarity` on quantized `B2`/`RPGI`).

### Phase 3: Optional PyTorch Tabular MLP Upgrade

Requires installing `torch` (recommended only after Phases 1 and 2 establish a strong `scikit-learn` ceiling):

1. **Modern Tabular MLP block:** `Linear → BatchNorm1d (or LayerNorm) → GELU / SiLU → Dropout(0.15)` with widths `(64, 32)` or `(128, 64, 32)` (and an optional residual skip connection following Gorishniy et al., 2021).
2. **Imbalance-aware loss without undersampling:** Train on all real imbalanced pixels using **Focal Loss** ($\gamma = 2.0$, $\alpha \in \{0.25, 0.50\}$) and compare against moderate class-weighted **`BCEWithLogitsLoss(pos_weight=2.0)`**.
3. **Modern optimization & PR-AUC early stopping:** Train with **`AdamW`** (`lr = 1e-3`, `weight_decay = 1e-3`), **`CosineAnnealingLR`**, `batch_size = 2048`, and **early stopping on spatial-validation PR-AUC** (fixing `scikit-learn`'s accuracy-based stopping limitation), followed by Platt calibration + Saerens SLD prior adjustment + Phase 2 morphology.

### 6.1 Master Priority Ranking Table

| Rank | Upgrade | Phase | Expected Impact on Spatial-Split F1 | Effort | New Deps | Primary Error Mode Addressed |
| :---: | :--- | :---: | :--- | :---: | :---: | :--- |
| **1** | **Add 10 spectral indices & SWIR/NIR ratios** (`RPGI`, `PGI`, `PMLI`, `NDBI`, `BSI`, `MNDWI`, `B11/B12`, `B8/B11`, `NDVI`, `NDWI`) | Phase 1 | **High** | Low | None | Urban roofs, concrete, roads, coastal sand FP |
| **2** | **Replace `HidSize = 2` with `(32, 16)` / `(64, 32)` + `ReLU` + tuned `alpha` + `lr = 1e-3`** | Phase 1 | **High** | Low | None | Severe 25-param underfitting bottleneck |
| **3** | **Add vectorized `3×3` / `5×5` local mean, std, and contrast** (`scipy.ndimage.uniform_filter`) | Phase 2 | **High** | Medium | None | Isolated urban/road FP & dusty-roof/edge FN |
| **4** | **Clip outliers + switch `MinMaxScaler` to `RobustScaler` / `StandardScaler`** | Phase 1 | **Medium–High** | Low | None | `4×–5.6×` dynamic-range squashing from `> 1.0` glints |
| **5** | **Platt calibration + Saerens SLD EM prior-shift adjustment + exact PR threshold** | Phase 1 | **Medium–High** | Low | None | West (`18.9%`) $\rightarrow$ East (`4.0%`) prior shift FP |
| **6** | **Morphological opening/closing + connected-component min-area filter** | Phase 2 | **Medium** | Low | None (`scipy`) | Salt-and-pepper urban/beach FP & dusty roof holes |
| **7** | **Spatial Block CV (`3×5` blocks, `GroupKFold`)** | Phase 1 | **Foundational** *(measurement)* | Low | None | Spatial autocorrelation leakage in validation |
| **8** | **PyTorch MLP (`BatchNorm`/`LayerNorm` + `GELU`/`SiLU` + `Dropout` + `AdamW` + `CosineAnnealingLR` + PR-AUC early stopping)** | Phase 3 | **Medium** | Medium–High | `torch` | Accuracy-based early stopping & regularization ceiling |
| **9** | **Focal Loss ($\gamma = 2$) / weighted `BCEWithLogitsLoss`** | Phase 3 | **Medium** | Medium | `torch` | Easy sea/mountain dominance vs. hard urban/dusty pixels |
| **10** | **GLCM texture (`Homogeneity`, `Dissimilarity`)** | Phase 2 (opt.) | **Low–Medium** *(over `5×5` std)* | High | `scikit-image` | Remaining dense urban vs. greenhouse texture confusion |

### 6.2 Recommended Controlled Ablation Protocol

Change **one factor per run** starting from `A-Clean` (`Spatial East F1 = 75.90%`, `PR-AUC = 0.7598`) and record a single table with `Spatial-CV F1`, `Spatial-CV PR-AUC`, `East Test F1`, `East Precision`, `East Recall`, and `East PR-AUC`:
1. `Baseline (A-Clean)` $\rightarrow$ `Step 1 (+ RobustScaler/clip)` $\rightarrow$ `Step 2 (+ (64,32) ReLU, alpha, lr=1e-3)` $\rightarrow$ `Step 3 (+ 10 spectral indices)` $\rightarrow$ `Step 4 (+ Platt + Saerens SLD + exact PR threshold)` $\rightarrow$ `Step 5 (+ 3×3/5×5 local stats)` $\rightarrow$ `Step 6 (+ morphology & min-area filter)` $\rightarrow$ `Step 7 (optional PyTorch + Focal Loss)`.

---

## 7. Sources Actually Used

Every formula, empirical claim, methodological recommendation, and software API referenced above was drawn directly from the following verified sources:

| # | Website / Publisher | Paper or Documentation Title | Full URL |
| :---: | :--- | :--- | :--- |
| 1 | DOI Foundation (*ISPRS J. Photogramm. Remote Sens.*) | Yang, D., Chen, J., Zhou, Y., Chen, X., Chen, X., & Cao, X. (2017). *Mapping plastic greenhouse with medium spatial resolution satellite data: Development of a new spectral index* | https://doi.org/10.1016/j.isprsjprs.2017.03.002 |
| 2 | DOI Foundation (*IEEE JSTARS*) | Lu, L.-Z., Di, L., & Ye, Y.-M. (2014). *A Decision-Tree Classifier for Extracting Transparent Plastic-Mulched Landcover from Landsat-5 TM Images* | https://doi.org/10.1109/JSTARS.2014.2327226 |
| 3 | DOI Foundation (*Int. J. Remote Sens.*) | Zha, Y., Gao, J., & Ni, S. (2003). *Use of normalized difference built-up index in automatically mapping urban areas from TM imagery* | https://doi.org/10.1080/01431160304987 |
| 4 | DOI Foundation (*Int. J. Remote Sens.*) | McFeeters, S. K. (1996). *The use of the Normalized Difference Water Index (NDWI) in the delineation of open water features* | https://doi.org/10.1080/01431169608948714 |
| 5 | DOI Foundation (*Int. J. Remote Sens.*) | Xu, H. (2006). *Modification of normalised difference water index (NDWI) to enhance open water features in remotely sensed imagery* | https://doi.org/10.1080/01431160600589179 |
| 6 | Sentinel Hub Custom Scripts | *Plastic Greenhouse Index (`sentinel-2/plastic_greenhouse`)* | https://custom-scripts.sentinel-hub.com/custom-scripts/sentinel-2/plastic_greenhouse/ |
| 7 | Copernicus Data Space Ecosystem (ESA) | *Copernicus Data Space Ecosystem Documentation — Sentinel-2 Bands* | https://documentation.dataspace.copernicus.eu/ |
| 8 | ESA SentiWiki | *Copernicus Sentinel-2 Mission & MSI Instrument Documentation* | https://sentiwiki.copernicus.eu/ |
| 9 | DOI Foundation (*Int. J. Appl. Earth Obs. Geoinf.*) | Novelli, A., Aguilar, M. A., Nemmaoui, A., Aguilar, F. J., & Tarantino, E. (2016). *Performance evaluation of object based greenhouse detection from Sentinel-2 MSI and Landsat 8 OLI data: A case study from Almería (Spain)* | https://doi.org/10.1016/j.jag.2016.07.011 |
| 10 | DOI Foundation (*Remote Sensing*, MDPI) | Nemmaoui, A., Aguilar, M. A., Aguilar, F. J., Novelli, A., & García Lorca, A. (2018). *Greenhouse Crop Identification from Multi-Temporal Multi-Sensor Satellite Imagery Using Object-Based Approach: A Case Study from Almería (Spain)* | https://doi.org/10.3390/rs10111751 |
| 11 | DOI Foundation (*Remote Sensing*, MDPI) | Aguilar, M. A., Jiménez-Lao, R., Nemmaoui, A., Aguilar, F. J., Koç-San, D., Tarantino, E., & Chourak, M. (2020). *Evaluation of the Consistency of Simultaneously Acquired Sentinel-2 and Landsat 8 Imagery on Plastic Covered Greenhouses* | https://doi.org/10.3390/rs12122015 |
| 12 | DOI Foundation (*Remote Sensing*, MDPI) | Jiménez-Lao, R., Aguilar, F. J., Nemmaoui, A., & Aguilar, M. A. (2020). *Remote Sensing of Agricultural Greenhouses and Plastic-Mulched Farmland: An Analysis of Worldwide Research* | https://doi.org/10.3390/rs12162649 |
| 13 | DOI Foundation (*IEEE JSTARS*) | Balcik, F. B., Senel, G., & Goksel, C. (2020). *Object-Based classification of greenhouses using Sentinel-2 MSI and SPOT-7 images: A case study from Anamur (Mersin), Turkey* | https://doi.org/10.1109/JSTARS.2020.2996315 |
| 14 | DOI Foundation (*IEEE Trans. SMC*) | Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). *Textural Features for Image Classification* | https://doi.org/10.1109/TSMC.1973.4309314 |
| 15 | arXiv | Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). *Revisiting Deep Learning Models for Tabular Data* | https://arxiv.org/abs/2106.11959 |
| 16 | arXiv | Kadra, A., Lindauer, M., Hutter, F., & Grabocka, J. (2021). *Well-tuned Simple Nets Excel on Tabular Datasets* | https://arxiv.org/abs/2106.11189 |
| 17 | Proceedings of Machine Learning Research (PMLR) | Glorot, X., Bordes, A., & Bengio, Y. (2011). *Deep Sparse Rectifier Neural Networks* | https://proceedings.mlr.press/v15/glorot11a.html |
| 18 | arXiv | Hendrycks, D., & Gimpel, K. (2016). *Gaussian Error Linear Units (GELUs)* | https://arxiv.org/abs/1606.08415 |
| 19 | arXiv | Elfwing, S., Uchibe, E., & Doya, K. (2018). *Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning* | https://arxiv.org/abs/1702.03118 |
| 20 | arXiv | Ioffe, S., & Szegedy, C. (2015). *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift* | https://arxiv.org/abs/1502.03167 |
| 21 | arXiv | Ba, J. L., Kiros, J. R., & Hinton, G. E. (2016). *Layer Normalization* | https://arxiv.org/abs/1607.06450 |
| 22 | University of Toronto CS (*JMLR*) | Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). *Dropout: A Simple Way to Prevent Neural Networks from Overfitting* | http://www.cs.toronto.edu/~rsalakhu/papers/srivastava14a.pdf |
| 23 | arXiv | Loshchilov, I., & Hutter, F. (2017). *Decoupled Weight Decay Regularization (AdamW)* | https://arxiv.org/abs/1711.05101 |
| 24 | arXiv | Loshchilov, I., & Hutter, F. (2016). *SGDR: Stochastic Gradient Descent with Warm Restarts* | https://arxiv.org/abs/1608.03983 |
| 25 | arXiv | Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). *Focal Loss for Dense Object Detection* | https://arxiv.org/abs/1708.02002 |
| 26 | DOI Foundation (*Neural Computation*) | Saerens, M., Latinne, P., & Decaestecker, C. (2002). *Adjusting the Outputs of a Classifier to New a Priori Probabilities: A Simple Procedure* | https://doi.org/10.1162/089976602753284446 |
| 27 | DOI Foundation (*ICML / ACM DL*) | Niculescu-Mizil, A., & Caruana, R. (2005). *Predicting Good Probabilities with Supervised Learning* | https://doi.org/10.1145/1102351.1102430 |
| 28 | DOI Foundation (*PLOS ONE*) | Saito, T., & Rehmsmeier, M. (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets* | https://doi.org/10.1371/journal.pone.0118432 |
| 29 | DOI Foundation (*Ecography*) | Roberts, D. R., et al. (2017). *Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure* | https://doi.org/10.1111/ecog.02881 |
| 30 | DOI Foundation (*Nature Communications*) | Ploton, P., et al. (2020). *Spatial validation reveals poor predictive performance of large-scale ecological mapping models* | https://doi.org/10.1038/s41467-020-18321-y |
| 31 | DOI Foundation (*Environ. Model. Softw.*) | Meyer, H., Reudenbach, C., Hengl, T., Katurji, M., & Nauss, T. (2018). *Improving performance of spatio-temporal machine learning models using forward feature selection and target-oriented validation* | https://doi.org/10.1016/j.envsoft.2017.12.001 |
| 32 | DOI Foundation (*Ecological Modelling*) | Meyer, H., Reudenbach, C., Wöllauer, S., & Nauss, T. (2019). *Importance of spatial predictor variable selection in machine learning applications – Moving from data reproduction to spatial prediction* | https://doi.org/10.1016/j.ecolmodel.2019.108815 |
| 33 | scikit-learn Documentation | *sklearn.neural_network.MLPClassifier* | https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html |
| 34 | scikit-learn Documentation | *sklearn.preprocessing.RobustScaler* | https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html |
| 35 | scikit-learn Documentation | *sklearn.preprocessing.StandardScaler* | https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html |
| 36 | scikit-learn Documentation | *Probability Calibration User Guide* | https://scikit-learn.org/stable/modules/calibration.html |
| 37 | scikit-learn Documentation | *sklearn.calibration.CalibratedClassifierCV* | https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html |
| 38 | scikit-learn Documentation | *sklearn.model_selection.TunedThresholdClassifierCV* | https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TunedThresholdClassifierCV.html |
| 39 | scikit-learn Documentation | *sklearn.metrics.precision_recall_curve* | https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html |
| 40 | scikit-learn Documentation | *sklearn.model_selection.GroupKFold* | https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html |
| 41 | SciPy Documentation | *scipy.ndimage.uniform_filter* | https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.uniform_filter.html |
| 42 | SciPy Documentation | *scipy.ndimage.binary_opening* | https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_opening.html |
| 43 | SciPy Documentation | *scipy.ndimage.binary_closing* | https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_closing.html |
| 44 | scikit-image Documentation | *skimage.feature.graycomatrix* | https://scikit-image.org/docs/stable/api/skimage.feature.html#skimage.feature.graycomatrix |
| 45 | scikit-image Documentation | *skimage.morphology.remove_small_objects* | https://scikit-image.org/docs/stable/api/skimage.morphology.html#skimage.morphology.remove_small_objects |
| 46 | PyTorch Documentation | *torch.nn.BCEWithLogitsLoss* | https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html |
| 47 | PyTorch Documentation | *torch.nn.BatchNorm1d* | https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html |
| 48 | PyTorch Documentation | *torch.nn.LayerNorm* | https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html |
| 49 | PyTorch Documentation | *torch.nn.Dropout* | https://pytorch.org/docs/stable/generated/torch.nn.Dropout.html |
| 50 | PyTorch Documentation | *torch.nn.GELU* | https://pytorch.org/docs/stable/generated/torch.nn.GELU.html |
| 51 | PyTorch Documentation | *torch.nn.SiLU* | https://pytorch.org/docs/stable/generated/torch.nn.SiLU.html |
| 52 | PyTorch Documentation | *torch.optim.AdamW* | https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html |
| 53 | PyTorch Documentation | *torch.optim.lr_scheduler.CosineAnnealingLR* | https://pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html |
