# Pipeline Interface

HyperBench is strictly model-agnostic: any hyperspectral super-resolution method
integrates through a single Python entry point (`run_pipeline`).

---

## Required Contract

Expose either:
- a **module-level function** `run_pipeline(...)`, or
- an **object/class instance** exposing a `.run_pipeline(...)` method (or any callable
  with the same signature).

```python
def run_pipeline(HR_MSI, LR_HSI, srf, psf=None, metadata=None):
    ...
    return prediction
```

Optionally return a `(prediction, stats)` tuple to log model efficiency and hardware
telemetry directly into the benchmark CSV:

```python
def run_pipeline(HR_MSI, LR_HSI, srf, psf=None, metadata=None):
    ...
    return prediction, stats
```

When using `hyperbench run --pipeline-module path/to/model.py`, the CLI resolves the
entry point automatically in this order:
1. `--pipeline-name <attr>` (if explicitly passed),
2. `module.run_pipeline` (module-level function),
3. `module.PIPELINE`, or
4. `module.pipeline`.

---

## Input Arguments

| Argument | Shape / Type | Description |
| :--- | :--- | :--- |
| `HR_MSI` | `(H, W, C_msi)` (or batched/CHW per adapter backend) | High-resolution multispectral image in `[0, 1]` (plus optional AWGN). |
| `LR_HSI` | `(H/r, W/r, B)` (or batched/CHW per adapter backend) | Low-resolution hyperspectral image produced by the spatial forward model. |
| `srf` | `(C_msi, B)` | Row-normalized Spectral Response Function matrix. |
| `psf` | `(K_h, K_w)` or `None` | Spatial PSF passed to the method: `system_psf` by default (`psf_given_to_methods="system"`), or `optics_psf` when `psf_given_to_methods="optics"`. |
| `metadata` | `dict` or `None` | Complete case context populated by `run_benchmark`. |

### Standard `metadata` Dictionary Keys

Every call from `run_benchmark` populates `metadata` with:

- **Case & Scene:** `case_id`, `scene_path`, `scene_key`, `scene_name`, `target_shape` `(H, W, B)`, `seed`
- **Degradation Parameters:** `downsample_ratio` ($r$), `msi_band_count` ($C$),
  `spatial_snr_db`, `spectral_snr_db`, `psf_name`, `psf_sigma`, `psf_kernel_radius`,
  `fwhm_factor`
- **v0.2 Forward-Operator Details:**
  - `downsample_mode`: `"system"` (default) or `"area"` (legacy v0.1)
  - `psf_given_to_methods`: `"system"` or `"optics"`
  - `sampling_offset`: integer subsampling start index (`r // 2` in `"system"` mode, `0` in `"area"` mode)
  - `optics_psf`: 2D NumPy array $P_{\text{optics}}$
  - `system_psf`: 2D NumPy array $K = P_{\text{optics}} \circledast B_r$
  - `wavelengths`: 1D NumPy array of scene band centers in nm (or `None`)
  - `band_specs`: `(C, 3)` array of `[center_nm, low_nm, high_nm]` (or `None`)

---

## Return Values

### `prediction` (required)
Reconstructed HR-HSI with target spatial-spectral shape `(H, W, B)` (or matching the
adapter's `output_backend` and `add_batch_dim` settings). HyperBench automatically:
- converts PyTorch/TensorFlow tensors back to `float32` NumPy `(H, W, B)`,
- removes any adapter-added batch dimension and restores padded shapes (or synchronously
  crops `gt_hsi` when `shape_policy="crop"`),
- validates exact shape and finiteness,
- clips to `[prediction_clip_min, prediction_clip_max]` if enabled and records
  `prediction_clipped_fraction`.

### `stats` (optional `dict`)
Any scalar key-value pairs returned in `stats` are automatically sanitized (NumPy
scalars converted to Python types) and written to the benchmark CSV. Canonical column
names recognized by `PREFERRED_CSV_COLUMNS`:

```python
stats = {
    "framework": "pytorch",
    "training_time_sec": 18.42,
    "inference_time_sec": 0.014,
    "num_parameters": 298_432,
    "flops": 2.45e9,
    "gpu_memory_mb": 310.2,
    "gpu_peak_memory_mb": 983.6,
}
```

Additional method-specific keys (e.g. `gpu_baseline_memory_mb`, `sdm_training_time_sec`)
are also preserved automatically via schema-safe CSV header merging.

---

## Minimal Example

```python
import numpy as np


def run_pipeline(HR_MSI, LR_HSI, srf, psf=None, metadata=None):
    scale = int((metadata or {}).get("downsample_ratio", 4))
    pred = np.repeat(np.repeat(LR_HSI, scale, axis=0), scale, axis=1)
    pred = pred[: HR_MSI.shape[0], : HR_MSI.shape[1], :]
    return pred, {"framework": "numpy"}
```
