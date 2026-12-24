# HyperBench Documentation (v0.2.0)

This documentation provides a complete guide to **HyperBench v0.2.0**, a
physics-consistent, model-agnostic benchmarking framework for fusion-based
hyperspectral super-resolution (HSR).

HyperBench reconstructs and evaluates a high-resolution hyperspectral image (HR-HSI)
produced by fusing:

- a **low-resolution hyperspectral image (LR-HSI)** of shape `(H/r, W/r, B)`, and
- a **high-resolution multispectral image (HR-MSI)** of shape `(H, W, C)`.

The framework manages scene loading, synthetic degradation generation, framework
adapters, validation/clipping, native float64 metrics, CPU/GPU split workflows, and
schema-safe CSV logging, while users supply the reconstruction model.

---

## Getting Started

- [Quickstart](./quickstart.md) — Minimal end-to-end v0.2 workflow: load, crop,
  normalize, generate system-PSF & physical-SRF degradations, run a pipeline, and
  compute metrics.
- [Core Concepts](./core-concepts.md) — Fusion-based HSR, system PSF composition
  $K = P_{\text{optics}} \circledast B_r$, physical scene wavelengths, cropping,
  clipping diagnostics, and CPU/GPU split evaluation.
- [Datasets Guide](../data/README.md) — Provenance, `.mat` keys, 32-aligned shapes,
  wavelength spans, and compatible MSI sensors for all 5 canonical scenes.

---

## Running Experiments

- [Configuration Files](./config-files.md) — Complete YAML and JSON field reference
  for explicit specs, parameter sweeps, v0.2 physics controls, and resume/caching.
- [Command-Line Interface (CLI)](./cli.md) — Using `hyperbench prepare`,
  `hyperbench run`, `hyperbench score`, and `cli/run_demo.py`.

---

## Model Integration

- [Pipeline Interface](./pipeline-interface.md) — The `run_pipeline(...)` contract,
  input shapes, `metadata` keys, and optional model telemetry (`stats`).
- [Adapters](./adapters.md) — `PipelineAdapter`, `CallableAdapter`,
  `TorchModelAdapter`, `TensorFlowModelAdapter`, device placement, and shape policies.
- [Model Integration Guide](./model-integration.md) — Step-by-step walkthrough for
  wrapping PyTorch, TensorFlow, or NumPy research models (with pointers to all 6
  public example integrations in `examples/`).

---

## Framework Components

- [IO](./io.md) — Loading MATLAB v5 and v7.3 (HDF5) `.mat` cubes and validating shapes.
- [Degradations](./degradations.md) — All 10 corrected optical PSFs, system PSF
  composition, physical SRFs, wavelength coverage gating, and v0.1 bridge flags.
- [Metrics](./metrics.md) — Native float64 RMSE, PSNR, SSIM, UIQI, exact-ratio ERGAS,
  masked SAM (in degrees), and canonical CSV output columns.
- [Visualization](./visualization.md) — Built-in plotting helpers for bands, RGB
  composites, PSFs, SRFs, and pixel spectra.

---

## Reference & Release Notes

- [API Reference](./api-reference.md) — Complete verified reference of public exports
  in `hyperbench`.
- [Changelog & v0.1 → v0.2 Migration Guide](../CHANGELOG.md) — Detailed summary of
  all breaking changes, fixes, and compatibility flags.

---

## Recommended Reading Order

1. [Quickstart](./quickstart.md)
2. [Core Concepts](./core-concepts.md)
3. [Pipeline Interface](./pipeline-interface.md)
4. [Configuration Files](./config-files.md)
5. [CLI Usage](./cli.md)

Afterward, consult the component guides (`degradations.md`, `metrics.md`, `adapters.md`)
and the 7 interactive notebooks in [notebooks/summary.md](../notebooks/summary.md).
