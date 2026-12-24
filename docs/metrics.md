# Metrics

HyperBench v0.2 evaluates reconstruction quality between a reference ground-truth cube
$\mathbf{X} \in \mathbb{R}^{H \times W \times B}$ and a predicted cube
$\widehat{\mathbf{X}} \in \mathbb{R}^{H \times W \times B}$ using **native float64
vectorized NumPy/SciPy implementations** (eliminating v0.1's `sewar` dependency and
8-bit `uint8` quantization).

---

## Quick Usage

```python
from hyperbench import evaluate_metrics

metrics = evaluate_metrics(
    gt_hsi,
    prediction,
    downsample_ratio=8,  # required for exact ERGAS 100 / r scaling
    data_range=1.0,
    legacy_v1=False,
)
print(metrics)
```

Example output (note `SAM` is in **degrees**):

```python
{
    "RMSE": 0.0114,
    "PSNR": 38.86,
    "SSIM": 0.9812,
    "UIQI": 0.9745,
    "ERGAS": 1.62,
    "SAM": 1.84,
}
```

---

## Supported Metrics

| Metric | Function | Direction | Range / Units | v0.2 Implementation Details |
| :--- | :--- | :---: | :--- | :--- |
| **RMSE** | `compute_rmse(ref, pred)` | Lower $\downarrow$ | $[0, \infty)$ | $\sqrt{\frac{1}{HWB}\sum (\widehat{X} - X)^2}$ in `float64`. |
| **PSNR** | `compute_psnr(ref, pred, *, data_range=1.0, legacy_v1=False)` | Higher $\uparrow$ | $(-\infty, \infty]$ dB | $10 \log_{10}(\mathrm{data\_range}^2 / \mathrm{MSE})$ directly on `float64` (no `uint8` rounding). Returns `float("inf")` on exact zero error. |
| **SSIM** | `compute_ssim(ref, pred, *, data_range=1.0, window_size=11, k1=0.01, k2=0.03, legacy_v1=False)` | Higher $\uparrow$ | $[-1, 1]$ | Band-averaged valid-mode sliding-window SSIM (`11×11` uniform filter) on `float64` with $C_1=(k_1 L)^2$, $C_2=(k_2 L)^2$. |
| **UIQI** | `compute_uiqi(ref, pred, *, window_size=8)` | Higher $\uparrow$ | $[-1, 1]$ | Band-averaged Wang–Bovik index (`8×8` sliding window) on `float64`, returning `1.0` on exact matches and flat-equal windows. |
| **ERGAS** | `compute_ergas(ref, pred, *, downsample_ratio=4.0, legacy_v1=False)` | Lower $\downarrow$ | $[0, \infty)$ | $\frac{100}{r}\sqrt{\frac{1}{B'}\sum_{b \in \mathcal{V}} \frac{\mathrm{MSE}_b}{\mu_b^2}}$ using each case's actual spatial ratio $r$. |
| **SAM** | `compute_sam(ref, pred, eps=1e-12, *, legacy_v1=False)` | Lower $\downarrow$ | $[0^\circ, 180^\circ]$ | Mean pixel-wise spectral angle in **degrees**, computed in `float64`. Zero-norm reference pixels ($\|\mathbf{x}_i\|_2 \le \epsilon$) are excluded rather than penalized by $90^\circ$; exact equal pixels yield `0.0°`. |

---

## Selecting a Subset of Metrics

Pass `metrics=[...]` to `evaluate_metrics` or `BenchmarkConfig`:

```python
scores = evaluate_metrics(
    gt_hsi,
    prediction,
    metrics=["psnr", "ssim", "ergas", "sam"],
    downsample_ratio=8,
)
```

---

## Legacy v0.1 Bridge Mode (`legacy_v1=True`)

To compare v0.2 experiments directly against published v0.1 numbers:

- Pass `legacy_v1=True` to `evaluate_metrics` (or `legacy_v1_metrics=True` in `BenchmarkConfig`) to compute:
  - `uint8`-quantized PSNR & SSIM (`[0, 255]`),
  - fixed $r = 4$ ERGAS prefactor, and
  - unmasked `float32` SAM.
- Or pass `--include-legacy-v1-metrics` to `hyperbench score` (or
  `include_legacy_v1_metrics=True` to `score_saved_predictions`) to emit **both** v0.2
  metrics (`PSNR`, `SSIM`, `ERGAS`, `SAM`) and bridge columns (`V1_PSNR`, `V1_SSIM`,
  `V1_ERGAS`, `V1_SAM`) in the same CSV.

---

## Canonical CSV Output Columns (`PREFERRED_CSV_COLUMNS`)

`BenchmarkResults` writes columns in a deterministic canonical order (with any extra
custom `stats` keys appended cleanly and schema-safe header expansion on disk):

- **Case Metadata:** `case_id`, `scene_name`, `shape_policy`, `method_name`,
  `psf_name`, `sigma`, `kernel_size`, `downsample_mode`, `psf_given_to_methods`,
  `wavelength_mode`, `downsampling_ratio`, `msi_band_count`, `spatial_snr`,
  `spectral_snr`, `fwhm_factor`, `seed`
- **Shapes & Clipping:** `gt_shape`, `lr_hsi_shape`, `hr_msi_shape`,
  `prediction_clipped`, `prediction_clipped_fraction`, `prediction_clip_min`,
  `prediction_clip_max`
- **Optional Runtime & Hardware Telemetry (from pipeline `stats`):** `framework`,
  `gpu_name`, `training_time_sec`, `inference_time_sec`, `num_parameters`, `flops`,
  `gpu_memory_mb`, `gpu_peak_memory_mb` (plus any additional method-specific keys)
- **Metrics:** `RMSE`, `PSNR`, `SSIM`, `UIQI`, `ERGAS`, `SAM`, and optional `V1_PSNR`,
  `V1_SSIM`, `V1_ERGAS`, `V1_SAM`
- **Execution Status:** `status` (`"success"` or `"failed"`), `error`, `runtime_seconds`
