# API Reference

Complete reference of all public symbols exported from the top-level `hyperbench`
package (`v0.2.0`).

```python
import hyperbench
print(hyperbench.__version__)  # "0.2.0"
```

---

## 1. IO & Preprocessing

- **`load_hsi(path, *, key=None) -> np.ndarray`** — Load a 3D `(H, W, B)` `float32` hyperspectral cube from a MATLAB v5 or v7.3 (HDF5) `.mat` file.
- **`crop_scene_to_multiple(image, multiple) -> np.ndarray`** — Top-left crop `(H, W, B)` so `H` and `W` are divisible by `multiple`.
- **`normalize_image(image, lower_percentile=1.0, upper_percentile=99.0) -> np.ndarray`** — Percentile-clip and linearly scale an HSI cube to `[0, 1]` (`float32`).

---

## 2. Degradations (`hyperbench.degradations`)

### Spatial PSF & Degradation
- **`AVAILABLE_PSFS: dict[str, Callable]`** — Registry of all 10 optical PSF generators:
  `gaussian`, `kolmogorov`, `airy`, `moffat`, `sinc`, `lorentzian2`, `hermite`,
  `parabolic`, `gabor`, `delta`.
- **`make_psf(name, sigma, kernel_radius, *, legacy_v1=False, **kwargs) -> np.ndarray`** — Build a normalized 2D optical intensity PSF of shape `(2*kernel_radius + 1, 2*kernel_radius + 1)`.
- **`build_detector_box_kernel(downsample_ratio) -> np.ndarray`** — Build the centered symmetric detector footprint integration kernel $B_r$.
- **`build_system_psf(optics_psf, downsample_ratio) -> np.ndarray`** — Compose the full spatial system PSF $K = P_{\text{optics}} \circledast B_r$.
- **`spatial_degradation(image, psf, downsample_ratio, snr_db, *, normalize=True, lower_percentile=1.0, upper_percentile=99.0, downsample_mode="system", psf_is_system_psf=False, rng=None) -> np.ndarray`** — Generate `LR_HSI` of shape `(H // r, W // r, B)`.

### Spectral SRF & Wavelengths
- **`SUPPORTED_SRF_BAND_COUNTS = (3, 4, 8, 16)`**
- **`ALL_SRF_BAND_COUNTS = (1, 3, 4, 8, 16)`**
- **`resolve_scene_wavelengths(num_hsi_bands, *, scene_name=None, wavelengths=None) -> np.ndarray | None`** — Look up physical band-center wavelengths (nm) for known sensors or validate user-supplied wavelengths.
- **`check_srf_wavelength_coverage(wavelengths, band_specs, *, fwhm_factor=4.2, min_coverage=0.80) -> np.ndarray`** — Verify every MSI band's Gaussian integral has $\ge \text{min\_coverage}$ inside the scene's wavelength span; raises `UnsupportedSRFError` otherwise.
- **`spectral_degradation(image, snr_db, *, num_bands=4, fwhm_factor=4.2, user_srf=None, wavelengths=None, scene_name=None, wavelength_mode="physical", min_srf_coverage=0.80, allow_panchromatic=True, normalize=True, lower_percentile=1.0, upper_percentile=99.0, rng=None) -> tuple[Array, Array, Array | None, Array | None]`** — Returns `(hr_msi, srf, band_specs, wavelengths)`.

---

## 3. Metrics (`hyperbench.metrics`)

- **`DEFAULT_METRICS = ("rmse", "psnr", "ssim", "uiqi", "ergas", "sam")`**
- **`AVAILABLE_METRICS: dict[str, Callable[..., float]]`**
- **`compute_rmse(reference, prediction) -> float`**
- **`compute_psnr(reference, prediction, *, data_range=1.0, legacy_v1=False) -> float`**
- **`compute_ssim(reference, prediction, *, data_range=1.0, window_size=11, k1=0.01, k2=0.03, legacy_v1=False) -> float`**
- **`compute_uiqi(reference, prediction, *, window_size=8) -> float`**
- **`compute_ergas(reference, prediction, *, downsample_ratio=4.0, legacy_v1=False) -> float`**
- **`compute_sam(reference, prediction, eps=1e-12, *, legacy_v1=False) -> float`** *(in degrees)*
- **`evaluate_metrics(reference, prediction, metrics=None, *, downsample_ratio=4.0, data_range=1.0, legacy_v1=False) -> dict[str, float]`**

---

## 4. Adapters (`hyperbench.adapters`)

- **`ReconstructionInputs(lr_hsi, hr_msi, srf=None, psf=None, metadata=...)`**
- **`BaseAdapter(name, shape_policy="strict", hr_multiple=1, lr_multiple=1)`**
- **`PipelineAdapter(pipeline, name="pipeline_model", input_backend="numpy", output_backend=None, add_batch_dim=True, device="auto", shape_policy="strict", hr_multiple=1, lr_multiple=1)`**
- **`CallableAdapter(fn, name="callable_model", shape_policy="strict", hr_multiple=1, lr_multiple=1)`**
- **`TorchModelAdapter(model, device="cpu", name="torch_model", shape_policy="strict", hr_multiple=1, lr_multiple=1, input_layout="chw", output_layout="chw", add_batch_dim=True)`**
- **`TensorFlowModelAdapter(model, name="tensorflow_model", shape_policy="strict", hr_multiple=1, lr_multiple=1, add_batch_dim=True)`**

---

## 5. Benchmarking & Configuration (`hyperbench.benchmark`, `hyperbench.config`)

- **`DegradationSpec(downsample_ratio, msi_band_count, spatial_snr_db, spectral_snr_db=40.0)`**
- **`BenchmarkConfig(...)`** — Dataclass defining scene, PSFs, forward-model physics, operating points, clipping, CSV, caching, and resume settings (see [Configuration Files](./config-files.md)).
- **`BenchmarkCase`** / **`SyntheticCase`** — Expanded case specification and materialized synthetic tensors.
- **`BenchmarkResults`** — Result table container with `.add_row()`, `.extend()`, `.to_list()`, `.to_csv()`, and schema-safe `.append_row_to_csv()`.
- **`load_benchmark_config(path) -> BenchmarkConfig`** — Load YAML or JSON config.
- **`benchmark_config_from_dict(data) -> BenchmarkConfig`** — Build config from Python dictionary.
- **`generate_cases(config) -> list[BenchmarkCase]`** — Expand explicit or sweep cases.
- **`prepare_benchmark_cache(config, cache_dir=None) -> Path`** — Pre-compute degraded inputs on CPU.
- **`run_benchmark(adapter, config, logger=None, log_level=logging.INFO, log_file=None, *, case_start_callback=None, case_callback=None) -> BenchmarkResults`** — Execute full benchmark sweep.
- **`score_saved_predictions(config, predictions_dir, output_csv_path, *, timing_csv_path=None, include_legacy_v1_metrics=False) -> BenchmarkResults`** — Score `.npz` predictions on CPU.
- **`load_completed_case_ids(path) -> set[str]`** — Read completed `case_id` values from an existing CSV for resume.

---

## 6. Visualization & Framework Utilities (`hyperbench.utils`)

### Visualization
- `print_data_stats(image, name="Data")`
- `visualize_hsi(image, bands, title="HSI")` *(requires `hyperbench[viz]`)*
- `visualize_band(image, band_idx, title=None, cmap="viridis")`
- `visualize_multispectral_with_srf(ms_image, bands, title, srf, wavelengths, band_specs)`
- `plot_spectra(ground_truth_hsi, predicted_hsi, x, y, gt_label="Ground Truth", pred_label="Prediction")`
- `visualize_psfs(psf_names, sigma=3.4, kernel_radius=7, cmap="viridis", figsize=None, ncols=5, title="Point Spread Functions (PSFs)")`

### Device Detection & Tensor Conversion
- `is_torch_available()`, `is_tensorflow_available()`
- `get_torch_device_info()`, `get_tensorflow_device_info()`
- `get_preferred_torch_device()`, `get_preferred_tensorflow_device()`
- `print_framework_device_summary()`
- `numpy_hwc_to_tf_image`, `tf_image_to_numpy_hwc`, `numpy_to_tf_matrix`, `tf_matrix_to_numpy`
- `numpy_hwc_to_torch_image`, `torch_image_to_numpy_hwc`, `numpy_to_torch_matrix`, `torch_matrix_to_numpy`
- `numpy_prediction_to_hwc`, `convert_prediction_to_numpy_hwc`

---

## 7. Exceptions & Types

- **Types:** `Array`, `PathLike`, `Metadata`
- **Exceptions (`HyperBenchError` hierarchy):** `ConfigurationError`, `IOValidationError`,
  `SceneKeyError`, `ShapeMismatchError`, `UnsupportedPSFError`, `UnsupportedSRFError`,
  `AdapterError`, `AdapterOutputError`, `PipelineError`, `MetricsError`,
  `FrameworkAvailabilityError`
