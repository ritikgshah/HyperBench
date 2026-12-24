# Configuration Files

HyperBench benchmarks are defined declaratively using **YAML** (`.yaml`, `.yml`) or
**JSON** (`.json`) configuration files parsed by `load_benchmark_config(path)` into a
`BenchmarkConfig` dataclass.

> **v0.2 Fix:** Both **explicit** (`degradation_specs`) and **sweep**
> (`downsample_ratio_to_spatial_snr_db`) configurations work identically in **both YAML
> and JSON** (string ratio keys in JSON such as `{"4": 35.0, "8": 30.0}` are
> automatically coerced to integers).

---

## Complete `BenchmarkConfig` Field Reference

### Scene & Input Alignment

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `scene_path` | `str \| Path` | *(required)* | Path to MATLAB `.mat` scene (v5 or v7.3 HDF5). |
| `scene_key` | `str \| None` | `None` | `.mat` variable name (inferred if unique 3D array). |
| `scene_name` | `str \| None` | `None` | Canonical scene name for wavelength lookup and CSV logging (defaults to file stem). |
| `crop_scene_multiple` | `int` | `32` | Top-left crop `gt_hsi` so $H, W$ are divisible by this multiple (`1` disables). |
| `normalize_inputs` | `bool` | `True` | Apply percentile normalization to `[0, 1]` before degradation. |
| `lower_percentile` | `float` | `1.0` | Lower percentile clip for normalization. |
| `upper_percentile` | `float` | `99.0` | Upper percentile clip for normalization. |

### Spatial PSF & Forward-Model Controls (v0.2)

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `psf_names` | `list[str]` | `["gaussian"]` | Subset of the 10 supported PSFs (`gaussian`, `kolmogorov`, `airy`, `moffat`, `sinc`, `lorentzian2`, `hermite`, `parabolic`, `gabor`, `delta`). |
| `psf_sigmas` | `list[float]` | `[3.4]` | Optical PSF scale parameter(s) $\sigma$. |
| `psf_kernel_radii` | `list[int]` | `[7]` | Half-widths $R$ (kernel size $2R + 1$). |
| `downsample_mode` | `str` | `"system"` | `"system"` (v0.2: $K = P_{\text{optics}} \circledast B_r$, symmetric pad, `offset = r // 2`) or `"area"` (legacy v0.1). |
| `psf_given_to_methods` | `str` | `"system"` | Pass `"system"` ($K$) or `"optics"` ($P_{\text{optics}}$) as the `psf` argument to models. |
| `scale_psf_with_ratio` | `bool` | `False` | Optionally scale $(\sigma, R)$ proportionally with `downsample_ratio / 4`. |
| `legacy_v1_psfs` | `bool` | `False` | Reproduce v0.1 PSF formulas when `True`. |

### Spectral SRF & Physical Wavelength Controls (v0.2)

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `wavelength_mode` | `str` | `"physical"` | `"physical"` (v0.2 physical band centers + coverage check) or `"stretched_v1"` (legacy v0.1). |
| `min_srf_coverage` | `float` | `0.80` | Minimum in-span Gaussian coverage fraction required for every MSI band (`0.0` disables). |
| `skip_incompatible_srf` | `bool` | `True` | Cleanly skip incompatible `(scene, c)` cases instead of raising `UnsupportedSRFError`. |
| `allow_panchromatic` | `bool` | `False` | Allow 1-band panchromatic SRF (`c=1`). |
| `fwhm_factor` | `float` | `4.2` | Band-width divisor `(high_nm - low_nm) / sigma`. |
| `wavelengths` | `list[float] \| None` | `None` | Optional explicit `(B,)` wavelength grid in nm. |

### Operating Points: Explicit Mode vs. Sweep Mode

Choose **either** `degradation_specs` (explicit mode) **or** the sweep fields:

- **Explicit mode (`degradation_specs`):** list of `{downsample_ratio, msi_band_count, spatial_snr_db, spectral_snr_db}` objects.
- **Sweep mode (used when `degradation_specs` is omitted / `null`):**
  - `msi_band_counts`: `list[int]` (default `[4]`)
  - `downsample_ratio_to_spatial_snr_db`: `dict[int, float]` (default `{4: 35.0}`)
  - `spectral_snr_dbs`: `list[float]` (default `[40.0]`)

### Evaluation, Clipping, Reproducibility & Cloud CPU/GPU Split

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `metrics` | `list[str]` | `["rmse", "psnr", "ssim", "uiqi", "ergas", "sam"]` | Metrics computed when `compute_metrics=True`. |
| `legacy_v1_metrics` | `bool` | `False` | Compute legacy v0.1 metrics (`uint8` PSNR/SSIM, fixed `r=4` ERGAS, float32 SAM). |
| `clip_prediction_to_unit_interval` | `bool` | `True` | Clip predictions before saving/scoring and record `prediction_clipped_fraction`. |
| `prediction_clip_min` / `prediction_clip_max` | `float` | `0.0` / `1.0` | Clipping interval bounds. |
| `seed` | `int` | `42` | Base random seed (applied deterministically per case). |
| `deterministic_ops` | `bool` | `False` | Enable strict deterministic CUDA/TF ops if desired. |
| `save_csv` | `bool` | `True` | Write results to `output_csv_path`. |
| `output_csv_path` | `str \| Path` | `"hyperbench_results.csv"` | Destination CSV file path. |
| `flush_csv_after_each_case` | `bool` | `True` | Append each completed case immediately (schema-safe). |
| `overwrite_csv_on_start` | `bool` | `False` | Delete existing CSV at start (`False` by default for crash safety). |
| `resume` | `bool` | `False` | Skip cases already recorded with `status == "success"` in `output_csv_path`. |
| `compute_metrics` | `bool` | `True` | Set `False` on GPU runs when scoring separately on CPU via `hyperbench score`. |
| `cache_dir` | `str \| Path \| None` | `None` | Directory created by `hyperbench prepare` for pre-cached degraded inputs. |
| `save_predictions_dir` | `str \| Path \| None` | `None` | Save per-case `case_XXXXX.npz` predictions for decoupled CPU scoring. |
| `fail_fast` | `bool` | `False` | Abort immediately on the first case exception instead of recording `status="failed"`. |

---

## Complete YAML Example (Explicit Mode)

```yaml
scene_path: data/DC_data.mat
scene_key: dc
scene_name: dc_mall

psf_names:
  - gaussian
  - airy
  - kolmogorov
  - moffat
psf_sigmas: [3.4]
psf_kernel_radii: [7]

downsample_mode: system
psf_given_to_methods: system
wavelength_mode: physical
min_srf_coverage: 0.80
skip_incompatible_srf: true
crop_scene_multiple: 32

degradation_specs:
  - downsample_ratio: 4
    msi_band_count: 4
    spatial_snr_db: 35.0
    spectral_snr_db: 40.0
  - downsample_ratio: 8
    msi_band_count: 4
    spatial_snr_db: 30.0
    spectral_snr_db: 40.0
  - downsample_ratio: 8
    msi_band_count: 8
    spatial_snr_db: 30.0
    spectral_snr_db: 40.0

normalize_inputs: true
clip_prediction_to_unit_interval: true
prediction_clip_min: 0.0
prediction_clip_max: 1.0

save_csv: true
output_csv_path: outputs/dc_mall_results.csv
flush_csv_after_each_case: true
overwrite_csv_on_start: false
resume: true
seed: 42
fail_fast: false
```

---

## Complete JSON Example (Sweep Mode)

```json
{
  "scene_path": "data/DC_data.mat",
  "scene_key": "dc",
  "scene_name": "dc_mall",
  "psf_names": ["gaussian", "moffat"],
  "psf_sigmas": [3.4],
  "psf_kernel_radii": [7],
  "downsample_mode": "system",
  "wavelength_mode": "physical",
  "crop_scene_multiple": 32,
  "msi_band_counts": [3, 4, 8],
  "downsample_ratio_to_spatial_snr_db": {
    "4": 35.0,
    "8": 30.0
  },
  "spectral_snr_dbs": [40.0],
  "clip_prediction_to_unit_interval": true,
  "save_csv": true,
  "output_csv_path": "outputs/sweep_results.csv",
  "flush_csv_after_each_case": true,
  "overwrite_csv_on_start": false,
  "resume": true,
  "seed": 42
}
```
