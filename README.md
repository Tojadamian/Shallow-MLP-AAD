# Lab 02: Greenhouse Detection with Sentinel-2

This project uses MATLAB and Python to study plastic greenhouse detection.
It includes a small synthetic example, a real scene from Almeria, several
baseline models, and an improved multilayer perceptron (MLP).

## What is included

- `src/mlp_sentinel/`: Python experiments and scene tools.
- `matlab/`: MATLAB prototype and manual mask tools.
- `tests/`: Python tests.
- `data/synthetic_s2.csv` and `data/synthetic_s2.mat`: shared synthetic data.
- `data/almeria/mask.png`: the original binary mask.
- `data/almeria/mask_overlay.png`: the final mask over the original image.
- `data/almeria/mask_polygons.mat`: editable polygons used for the mask.
- `data/almeria/scene_reference.json`: scene geometry and pixel hashes.
- `outputs/reference_results.json`: the original saved results, kept separately.
- `docs/`: theory, historical results, and research notes.

The real Sentinel-2 TIFF files are not included. The overlay shows the final
labelled mask; it is not a recording of each labelling step. The polygon file
can be opened with the MATLAB mask tool.

## 1. Set up Python

The reference run used Python 3.9.6. Use Python 3.9 and run commands from the
project root. The main package versions are fixed in `requirements.txt`.

On macOS or Linux:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=src
python -m pytest -v
```

On Windows PowerShell:

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m pytest -v
```

Keep the environment active and `PYTHONPATH` set for the remaining commands.
The numerical results can vary slightly across computers and library builds,
even with the same seed. The tests do not require the real TIFF files.

## 2. Obtain the real scene

The original bands were exported as single-band, 32-bit floating-point
reflectance GeoTIFFs. The TIFF metadata records this grid:

| Property | Value |
| --- | --- |
| Collection | Sentinel-2 L2A |
| Date range in original file names | 28 December 2026, 00:00–23:59 UTC |
| Bounding box, WGS 84 | west `-2.919617`, south `36.619386`, east `-2.324982`, north `36.910921` |
| Grid | `2500` columns × `1530` rows, EPSG:4326 |
| Bands | `B02 B03 B04 B05 B06 B07 B08 B8A B11 B12` |
| Pixel size | about 21 m on the ground, not 10 m |

The original product identifiers and all export settings were not saved.
The date comes from the original file names; it does not prove which
acquisitions were selected. The service may also reprocess or mosaic tiles.
Therefore, a new download is not guaranteed to match the original.

### Download with Copernicus Data Space

1. Create a [Copernicus Data Space](https://dataspace.copernicus.eu/) account.
2. Create an OAuth client as described in the
   [authentication guide](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Overview/Authentication.html).
   This is a client ID and secret, not your account password.
3. Run:

   ```bash
   python -m mlp_sentinel.download_scene
   ```

4. Enter the client ID and secret when prompted. The secret is not displayed
   or saved by the script. Do not share it. The download uses the
   [Sentinel Hub Process API](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Process/Examples/S2L2A.html)
   and may consume account quota. It skips existing band files.
5. Check the download:

   ```bash
   python -m mlp_sentinel.verify_scene
   ```

The check compares the mask, grid, CRS, and decoded float32 pixels with the
original data. It reports every mismatch and exits with an error. File-level
TIFF compression and metadata outside the grid do not affect pixel hashes.
If the check fails, the results are not an exact reproduction. Do not claim
that they are. Ask the original author for the exact bands or identify the
original product and export settings. Do not use the mask on a different grid.

Alternatively, export the bands using
[EO Browser](https://www.sentinel-hub.com/explore/eobrowser/user-guide/).
Use the grid above and raw reflectance, not a visualized image. Put exactly one
file named `*_B02_(Raw).tiff`, and likewise for each other band, in
`data/almeria/`. Then run the same verification command. A true-colour TIFF is
not needed. The mask and overlay are already provided.

## 3. Run the experiments

The Python pipelines write new JSON files to `outputs/` and figures to
`outputs/figures/`. They overwrite earlier files with the same names.
`outputs/reference_results.json` is not overwritten.

Run these commands in order:

```bash
# Synthetic experiments, using the included MATLAB CSV.
python -m mlp_sentinel.pipeline

# Real scene: baseline and clean experiments.
python -m mlp_sentinel.pipeline_almeria

# Other models. This reads the preceding real-scene summary.
python -m mlp_sentinel.benchmark_models

# Improved MLP and ablation. This reads the benchmark for the plot.
python -m mlp_sentinel.pipeline_v2
```

The real-scene runs may take several minutes and require several GB of memory.
The default random seed is 42. A random split and a geographic split answer
different questions. The benchmark and v2 also use different West validation
splits, so their scores are not a controlled comparison of training splits.
The original saved v1 real-scene summary includes all `3,825,000` pixels.
The current code removes `4,204` no-data pixels and uses `3,820,796` pixels.
Its v1 results will therefore differ from that original summary. The saved
benchmark combines newer filtered model results with the older v1 summary.
Running the pipelines in order gives the new benchmark an updated v1 summary.

For the optional MATLAB prototype, open MATLAB in the project root:

```matlab
cd('matlab')
run_lab02
run_almeria
```

`run_lab02` regenerates the synthetic data and overwrites the synthetic MATLAB
summary. Back up files first if you need to keep them unchanged. MATLAB and
Python use different training implementations, so their results need not be
identical. `run_almeria` uses Deep Learning Toolbox when available and a
base-MATLAB fallback otherwise. To edit the saved mask, first generate
`outputs/figures/almeria_rgb_preview.png` after running the Python real-scene
pipeline:

```bash
python -c "from PIL import Image; from mlp_sentinel.data_real import load_real_sentinel2, find_almeria_band_paths; from mlp_sentinel.visualize_almeria import make_almeria_rgb; img = load_real_sentinel2(find_almeria_band_paths())['img']; Image.fromarray((make_almeria_rgb(img) * 255).astype('uint8')).save('outputs/figures/almeria_rgb_preview.png')"
```

Then run `create_mask` in MATLAB. Editing and saving replaces the mask, overlay,
and polygon file. Keep copies if the original reference mask is needed.

## 4. Compare with the original results

Open `outputs/reference_results.json`. Its `summaries` section contains the
five original JSON summaries under their original file names without `.json`.
Compare each new file in `outputs/` with the corresponding reference summary.
For example:

| Result | Reference location | New file |
| --- | --- | --- |
| Synthetic Python | `summaries.python_summary` | `outputs/python_summary.json` |
| Synthetic MATLAB | `summaries.matlab_summary` | `outputs/matlab_summary.json` |
| Real baseline | `summaries.almeria_python_summary` | `outputs/almeria_python_summary.json` |
| Other models | `summaries.almeria_model_benchmark` | `outputs/almeria_model_benchmark.json` |
| Improved MLP | `summaries.almeria_mlp_v2_summary` | `outputs/almeria_mlp_v2_summary.json` |

In the original v2 East test, the final mask has precision `82.24%`, recall
`85.84%`, and F1 `84.00%`. These numbers use the original scene and mask.
Full-scene scores include training pixels and are not independent test scores.
In the original v2 summary, the final validation ROC-AUC and PR-AUC use binary
predictions, while the final East values are copied from the preceding
probability-based step. Do not treat them as equivalent measurements.

## Sources

- Copernicus Data Space: [Sentinel-2 L2A data and processing options](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/S2L2A.html).
- Copernicus Data Space: [Process API examples](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Process/Examples/S2L2A.html).
- Sentinel Hub: [EO Browser user guide](https://www.sentinel-hub.com/explore/eobrowser/user-guide/).
