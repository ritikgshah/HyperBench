# HyperBench

**Standardized and Scalable Synthetic Evaluation for Hyperspectral Super-Resolution**

**Authors:** Ritik Shah ([rgshah@umass.edu](mailto:rgshah@umass.edu)), Marco F. Duarte ([mduarte@umass.edu](mailto:mduarte@umass.edu))

**Affiliation:** Department of Electrical and Computer Engineering, University of Massachusetts Amherst

[![Version](https://img.shields.io/badge/version-0.2.0-blue.svg)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

**HyperBench** is a model-agnostic, physics-consistent Python benchmarking framework for
**fusion-based hyperspectral super-resolution (HSR)** — reconstructing a high-resolution
hyperspectral image (HR-HSI) by fusing:

- a **low-resolution hyperspectral image (LR-HSI)** of shape $(H/r, W/r, B)$, and
- a **high-resolution multispectral image (HR-MSI)** of shape $(H, W, C)$.

Hyperspectral super-resolution papers frequently evaluate models under incompatible
spatial blur conventions, unaligned sensor wavelengths, quantized metrics, and bespoke
data scripts, making direct cross-method comparison unreliable. HyperBench standardizes
the entire synthetic Wald-protocol evaluation pipeline while keeping model code cleanly
decoupled via a simple `run_pipeline(...)` contract.

> **New in v0.2.0:** Physically consistent optical PSFs across all 10 named families,
> explicit detector-integrated system PSF composition ($K = P_{\text{optics}} \circledast B_r$)
> with symmetric padding and exact sampling phase, framework-enforced operator-access
> modes (`psf_given_to_methods` = `"system"`, `"optics"`, or `"none"`/`"blind"` for
> operational PSF-blind evaluation), physical scene wavelength registry (including exact
> nonlinear 191-band HYDICE prism calibration at $401.3$–$2473.2$ nm) with $\ge 80\%$ SRF
> spectral coverage gating, native float64 metrics (exact $100/r$ ERGAS, unquantized
> PSNR/SSIM, masked float64 SAM), crash-safe CPU/GPU split CLI (`hyperbench prepare`,
> `hyperbench run`, `hyperbench score`), MATLAB v7.3 (HDF5) loading, and **6 complete
> public research-model integrations** (`SpectraLift`, `SpectraMorph`, `MIAE`, `C2FF`,
> `SDP`, `SSSR`) supporting both non-blind and operational PSF-blind (`BlindNet`)
> evaluation. See [CHANGELOG.md](CHANGELOG.md) for full details and migration notes from
> v0.1.0.

---

## Core Workflow

HyperBench manages the complete evaluation lifecycle:

1. **Load & Align Scene:** Read MATLAB v5 or v7.3 (HDF5) `.mat` cubes as `(H, W, B)`
   `float32`, crop to a shared spatial multiple (`crop_scene_multiple=32` by default),
   and normalize (`1st–99th` percentile stretch to `[0, 1]`).
2. **Generate Physics-Consistent Synthetic Inputs:**
   - **Spatial degradation (LR-HSI):** Build one of 10 strictly non-negative, unit-sum
     optical PSFs $P_{\text{optics}}$, compose the full system PSF
     $K = P_{\text{optics}} \circledast B_r$ with the centered detector pixel footprint
     $B_r$, apply symmetric-padded 2D convolution, subsample at detector centers
     (`offset = r // 2`), and add band-wise AWGN at `spatial_snr_db`. Control spatial
     kernel disclosure via `psf_given_to_methods` (`"system"`, `"optics"`, or
     `"none"`/`"blind"` to withhold all PSF and phase metadata).
   - **Spectral degradation (HR-MSI):** Map the scene's physical band-center wavelengths
     (nm) against built-in IKONOS (`c=3, 4`), WorldView-2 (`c=8`), WorldView-3 (`c=16`),
     or custom SRFs, enforce $\ge 80\%$ in-band spectral coverage per MSI channel, and
     add band-wise AWGN at `spectral_snr_db`.
3. **Run Any Model via Adapters:** Pass inputs as NumPy arrays, PyTorch tensors, or
   TensorFlow tensors through `PipelineAdapter`, `CallableAdapter`, `TorchModelAdapter`,
   or `TensorFlowModelAdapter`, with per-case deterministic seeding.
4. **Validate & Optionally Clip Output:** Verify exact `(H, W, B)` shape and finiteness,
   optionally clip predictions to `[0, 1]` (recording `prediction_clipped_fraction`),
   and optionally save predictions (`.npz`) for decoupled CPU scoring.
5. **Compute Native Float64 Metrics:** Evaluate `RMSE`, `PSNR`, `SSIM`, `UIQI`,
   `ERGAS` (with true scale $r$), and `SAM` (in degrees, zero-norm masked), plus
   optional legacy v0.1 bridge metrics (`V1_*`).
6. **Log Schema-Safe CSV Results:** Incrementally flush structured rows (case settings,
   shapes, clipping diagnostics, optional model telemetry such as FLOPs / parameters /
   peak GPU memory / timings, and all metrics) with automatic crash-safe resume.

---

## Installation

HyperBench requires **Python 3.9+** and installs with lightweight core dependencies
(`numpy`, `scipy`, `matplotlib`, `pyyaml`, `h5py` — no mandatory OpenCV, TensorFlow,
PyTorch, or `sewar` dependency):

```bash
pip install hyperbench
```

Or install from source on the development branch:

```bash
git clone https://github.com/ritikgshah/HyperBench.git
cd HyperBench
pip install -e .
```

Optional extras:

```bash
pip install "hyperbench[viz]"        # spectral RGB visualization helpers
pip install "hyperbench[baselines]"  # pandas, scikit-learn, tqdm for examples/baselines
pip install "hyperbench[notebooks]"  # jupyterlab, ipykernel, spectral
pip install "hyperbench[legacy]"     # opencv-python, sewar, spectral for v0.1 bridge mode
pip install "hyperbench[dev]"        # pytest, pytest-cov, ruff, build, twine
```

Install PyTorch and/or TensorFlow separately according to your hardware/CUDA setup when
running neural HSR models.

---

## Quickstart

### 1. Python API (Single Synthetic Case)

```python
import numpy as np
from hyperbench import (
    build_system_psf,
    crop_scene_to_multiple,
    evaluate_metrics,
    load_hsi,
    make_psf,
    normalize_image,
    spatial_degradation,
    spectral_degradation,
)

# 1. Load, align to multiple of 32, and normalize
scene = load_hsi("data/DC_data.mat", key="dc")
gt_hsi = normalize_image(crop_scene_to_multiple(scene, 32))

# 2. Generate physics-consistent LR-HSI and HR-MSI (r=8, c=4)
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
)
hr_msi, srf, band_specs, wavelengths = spectral_degradation(
    gt_hsi,
    snr_db=40.0,
    num_bands=4,
    scene_name="dc_mall",
    normalize=False,
)

# 3. Run a simple baseline (replace with your HSR model)
prediction = np.repeat(np.repeat(lr_hsi, 8, axis=0), 8, axis=1)

# 4. Evaluate native float64 metrics (passing the true ratio r=8 for ERGAS)
metrics = evaluate_metrics(gt_hsi, prediction, downsample_ratio=8)
print(metrics)
```

### 2. Model Integration Contract

Any model integrates by exposing either a plain function or an object with a
`run_pipeline(...)` method:

```python
def run_pipeline(HR_MSI, LR_HSI, srf, psf=None, metadata=None):
    # Reconstruct HR-HSI with shape (H, W, B)
    prediction = ...
    stats = {
        "framework": "torch",
        "training_time_sec": 12.4,
        "inference_time_sec": 0.02,
        "num_parameters": 245_120,
        "flops": 1.8e9,
        "gpu_peak_memory_mb": 412.5,
    }
    return prediction, stats  # or simply: return prediction
```

Wrap a function **or** an object directly with `PipelineAdapter` (or `CallableAdapter`
for quick NumPy functions):

```python
from hyperbench import PipelineAdapter, load_benchmark_config, run_benchmark

adapter = PipelineAdapter(
    pipeline=run_pipeline,          # accepts a callable OR an object exposing run_pipeline(...)
    name="MyHSRMethod",
    input_backend="numpy",          # "numpy" | "torch" | "tensorflow"
    output_backend="numpy",
    add_batch_dim=False,
    device="auto",
)

config = load_benchmark_config("cli/configs/config_explicit_degradation_specs.yaml")
results = run_benchmark(adapter, config)
```

> HyperBench intentionally delegates any scene- or degradation-specific hyperparameter
> selection to your `run_pipeline` implementation (using `metadata["scene_name"]`,
> `metadata["downsample_ratio"]`, `metadata["msi_band_count"]`, `metadata["system_psf"]`,
> `metadata["sampling_offset"]`, etc.) so evaluation protocols stay strictly decoupled
> from model internals.

### 3. Command-Line Interface (Including CPU/GPU Split)

```bash
# Single-stage execution (CPU or GPU)
hyperbench run \
  --config examples/SpectraLift/spectralift_config_explicit_degradations.yaml \
  --pipeline-module examples/SpectraLift/spectralift_hyperbench_pipeline.py \
  --method-name SpectraLift \
  --input-backend numpy

# Cloud-friendly 3-stage CPU / GPU split (conserves GPU compute units):
# Stage 1 (CPU): pre-generate degraded input cache once
hyperbench prepare --config config.yaml --cache-dir ./cache/dc_mall

# Stage 2 (GPU): run model only (set cache_dir, save_predictions_dir, compute_metrics: false)
hyperbench run --config config_gpu.yaml --pipeline-module model.py --method-name MyModel

# Stage 3 (CPU): score all saved .npz predictions and merge GPU timings
hyperbench score \
  --config config.yaml \
  --predictions-dir ./predictions/dc_mall/MyModel \
  --timing-csv ./results/raw_timings.csv \
  --output-csv ./results/scored_results.csv
```

---

## Supported Degradations & Metrics

### Ten Optical PSF Families (`make_psf`)
All ten optical PSFs in v0.2 are strictly non-negative, unit-sum incoherent intensity
kernels composed with the detector integration box $B_r$ to form the system PSF
$K = P_{\text{optics}} \circledast B_r$:

`gaussian` · `kolmogorov` (Fried OTF) · `airy` ($J_1$ diffraction) · `moffat` ·
`sinc` ($\operatorname{sinc}^2$) · `lorentzian2` · `hermite` (2D mode intensity) ·
`parabolic` (Epanechnikov) · `gabor` (above-Nyquist directional intensity) · `delta`

### Spectral Response Functions (`spectral_degradation`)
- **Built-in physical sensors:** IKONOS RGB (`c=3`), IKONOS B/G/R/NIR (`c=4`),
  WorldView-2 (`c=8`), WorldView-3 VNIR+SWIR (`c=16`), optional panchromatic (`c=1`
  when `allow_panchromatic=True`), or any user-supplied `(C, B)` SRF matrix (`user_srf`).
- **Built-in scene wavelength registry:** Washington DC Mall (`191` bands), Kennedy
  Space Center (`176` bands), Botswana (`145` bands), Pavia University (`103` bands),
  Pavia Centre (`102` bands), and University of Houston (`48` bands).

### Six Full-Reference Evaluation Metrics (`evaluate_metrics`)
| Metric | Direction | Implementation (v0.2 Default) |
| :--- | :---: | :--- |
| **RMSE** | Lower $\downarrow$ | Global float64 root mean squared error |
| **PSNR** | Higher $\uparrow$ | Unquantized float64 dB (`data_range=1.0`; `inf` on zero error) |
| **SSIM** | Higher $\uparrow$ | Unquantized float64 band-averaged sliding-window SSIM (`window_size=11`) |
| **UIQI** | Higher $\uparrow$ | Float64 band-averaged Wang–Bovik index (`window_size=8`) |
| **ERGAS** | Lower $\downarrow$ | Exact Wald formula with each case's actual $100 / r$ prefactor |
| **SAM** | Lower $\downarrow$ | Float64 mean spectral angle in **degrees** (`[0, 180]`), zero-norm reference pixels excluded |

---

## Datasets

This repository does **not** redistribute `.mat` scene files. See
[data/README.md](data/README.md) for the exact filenames, `.mat` variable keys,
32-aligned cropped dimensions, physical wavelength spans, compatible MSI sensor rules,
and public download links for all five benchmark scenes.

---

## Repository Structure

```text
HyperBench/
├── src/hyperbench/             # Installable Python package
│   ├── adapters/               # BaseAdapter, PipelineAdapter, CallableAdapter, Torch/TF adapters
│   ├── benchmark/              # BenchmarkConfig, generator, runner, CPU/GPU split, CSV writer
│   ├── degradations/           # 10 PSFs, system PSF, physical SRFs & wavelength registry
│   ├── io/                     # MATLAB v5 & v7.3 (HDF5) scene loader
│   ├── metrics/                # Native float64 RMSE, PSNR, SSIM, UIQI, ERGAS, SAM
│   ├── utils/                  # Visualization, validation, seeding, framework/device helpers
│   ├── cli.py                  # `hyperbench prepare | run | score` CLI
│   └── config.py               # YAML & JSON configuration loader
├── docs/                       # Complete user & API documentation (13 guides)
├── notebooks/                  # 7 step-by-step interactive tutorial notebooks
├── cli/                        # Standalone demo runner & YAML/JSON config templates
├── examples/                   # 6 real research-model integrations & study orchestration
│   ├── SpectraLift/            # SpectraLift (IEEE WHISPERS 2025) integration & configs
│   ├── SpectraMorph/           # SpectraMorph (IEEE ICASSP 2026) integration & configs
│   └── baselines/              # MIAE, C2FF, SDP, SSSR pipelines, configs & multi-scene study scripts
├── data/                       # Dataset provenance & download guide (no .mat files hosted)
├── tests/                      # Automated pytest verification suite
├── CHANGELOG.md                # Release history & v0.1 -> v0.2 migration guide
├── CITATION.cff                # Machine-readable citation metadata
├── CONTRIBUTING.md             # Contribution guidelines
├── NOTICE                      # Third-party baseline citations & licensing notices
└── pyproject.toml              # Package metadata & optional dependency groups
```

---

## Documentation, Tutorials, CLI & Examples

- **Documentation ([docs/index.md](docs/index.md)):** Full 13-page guide covering
  quickstart, core concepts, degradations, metrics, adapters, YAML/JSON configs, CLI,
  visualization, and the complete public API reference.
- **Tutorial Notebooks ([notebooks/summary.md](notebooks/summary.md)):** Seven
  progressive notebooks (`01` through `07`) walking from data loading to full sweeps.
- **CLI & Config Templates ([cli/cli_README.md](cli/cli_README.md)):** Usage guide for
  both the installed `hyperbench` CLI and the minimal `cli/run_demo.py` script.
- **Research-Model Examples ([examples/examples_README.md](examples/examples_README.md)):**
  Full integrations and YAML configs for six unsupervised HSR methods — **SpectraLift**,
  **SpectraMorph**, **MIAE**, **C2FF (UMC2FF)**, **SDP**, and **SSSR** — plus the
  multi-scene study runner used in the HyperBench v0.2 cross-method evaluation.

---

## Scope & Honest Declarations

**HyperBench provides:**
- Physics-consistent synthetic Wald-protocol degradation generation (10 PSFs, system PSF,
  physical scene wavelengths & SRF coverage checks)
- Standardized, unquantized float64 full-reference evaluation metrics (plus optional
  legacy v0.1 bridge mode)
- Framework-agnostic model adapters (NumPy, PyTorch, TensorFlow) and CPU/GPU split execution
- Schema-safe incremental CSV logging with crash-safe resume
- Reference integrations for six published unsupervised HSR baselines

**HyperBench does not provide:**
- Supervised model training loops or pretrained weights
- Hosted `.mat` hyperspectral datasets (see [data/README.md](data/README.md))

---

## Citation

If you use HyperBench in your research, please cite [CITATION.cff](CITATION.cff):

```bibtex
@article{shah2026hyperbench,
  title   = {HyperBench: Standardizing and Scaling Synthetic Evaluation for Hyperspectral Super-Resolution},
  author  = {Shah, Ritik and Duarte, Marco F.},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/ritikgshah/HyperBench}
}
```

---

## License

HyperBench is released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for
attribution and provenance notes regarding the four third-party baseline integrations
in `examples/baselines/`.
