# Quickstart

This guide walks through a minimal end-to-end workflow in **HyperBench v0.2.0**:

1. Load a hyperspectral scene from `.mat` (v5 or v7.3 HDF5)
2. Align spatial dimensions and normalize to `[0, 1]`
3. Generate physics-consistent LR-HSI (system PSF) and HR-MSI (physical SRF)
4. Run a baseline reconstruction pipeline
5. Evaluate native float64 metrics (with the true downsampling ratio)

---

## 1. Installation

```bash
pip install hyperbench
```

Optional extras for visualization (`spectral`) or baseline dependencies:

```bash
pip install "hyperbench[viz]"
```

---

## 2. Load, Align, and Normalize a Scene

```python
from hyperbench import crop_scene_to_multiple, load_hsi, normalize_image

scene = load_hsi("data/DC_data.mat", key="dc")
print("Raw shape:", scene.shape)  # (1280, 307, 191)

# Top-left crop to a multiple of 32 so r in {4, 8, 16, 32} share one GT grid
aligned = crop_scene_to_multiple(scene, multiple=32)
gt_hsi = normalize_image(aligned, lower_percentile=1.0, upper_percentile=99.0)
print("Aligned GT shape:", gt_hsi.shape)  # (1280, 288, 191)
```

---

## 3. Generate Synthetic Degradations

```python
import numpy as np
from hyperbench import (
    build_system_psf,
    make_psf,
    spatial_degradation,
    spectral_degradation,
)

rng = np.random.default_rng(42)

# Spatial degradation: optical PSF composed with detector footprint B_r
optics_psf = make_psf("gaussian", sigma=3.4, kernel_radius=7)
system_psf = build_system_psf(optics_psf, downsample_ratio=8)

lr_hsi = spatial_degradation(
    gt_hsi,
    system_psf,
    downsample_ratio=8,
    snr_db=30.0,
    normalize=False,
    downsample_mode="system",
    psf_is_system_psf=True,
    rng=rng,
)

# Spectral degradation: returns a 4-tuple (hr_msi, srf, band_specs, wavelengths)
hr_msi, srf, band_specs, wavelengths = spectral_degradation(
    gt_hsi,
    snr_db=40.0,
    num_bands=4,
    scene_name="dc_mall",
    wavelength_mode="physical",
    normalize=False,
    rng=rng,
)

print("LR-HSI:", lr_hsi.shape)  # (160, 36, 191)
print("HR-MSI:", hr_msi.shape)  # (1280, 288, 4)
print("SRF:", srf.shape)        # (4, 191)
```

---

## 4. Define and Run a Simple Pipeline

```python
def run_pipeline(HR_MSI, LR_HSI, srf, psf=None, metadata=None):
    scale = int((metadata or {}).get("downsample_ratio", 8))
    # Naive nearest-neighbor upsampling baseline (ignores HR_MSI)
    pred = np.repeat(np.repeat(LR_HSI, scale, axis=0), scale, axis=1)
    return pred[: HR_MSI.shape[0], : HR_MSI.shape[1], :]

prediction = run_pipeline(
    hr_msi,
    lr_hsi,
    srf,
    psf=system_psf,
    metadata={"downsample_ratio": 8},
)
```

---

## 5. Evaluate Native Float64 Metrics

Always pass `downsample_ratio=r` so `ERGAS` uses the true $100 / r$ prefactor:

```python
from hyperbench import evaluate_metrics

metrics = evaluate_metrics(gt_hsi, prediction, downsample_ratio=8)
for name, value in metrics.items():
    print(f"{name:>5s}: {value:.4f}")
```

---

## 6. Run a Full Config-Driven Benchmark

Once your pipeline works on a single case, wrap it with `PipelineAdapter` and run a
full YAML/JSON suite:

```python
from hyperbench import PipelineAdapter, load_benchmark_config, run_benchmark

adapter = PipelineAdapter(
    pipeline=run_pipeline,
    name="NearestBaseline",
    input_backend="numpy",
    output_backend="numpy",
    add_batch_dim=False,
)

config = load_benchmark_config("cli/configs/config_explicit_degradation_specs.yaml")
results = run_benchmark(adapter, config)
print(f"Completed {len(results)} cases -> {config.output_csv_path}")
```

---

## Next Steps

- Understand the physics model in [Core Concepts](./core-concepts.md) and [Degradations](./degradations.md).
- Connect a real PyTorch or TensorFlow model in [Model Integration](./model-integration.md).
- Scale runs with the CLI in [CLI Usage](./cli.md) or browse the 6 real integrations in [examples/examples_README.md](../examples/examples_README.md).
