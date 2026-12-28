# Changelog

All notable changes to **HyperBench** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.2.0] — Unreleased (`v0.2-dev`)

HyperBench v0.2.0 is a major scientific, numerical, and engineering upgrade that resolves
several forward-model, optical-kernel, wavelength-alignment, and metric-quantization
issues identified in v0.1.0, while adding CPU/GPU split workflows and six complete
public research-model integrations.

### Added
- **Explicit Detector-Integrated System PSF (`downsample_mode="system"`):**
  - `build_detector_box_kernel(r)` and `build_system_psf(optics_psf, r)` compose
    $K = P_{\text{optics}} \circledast B_r$ explicitly so methods that accept a known
    spatial kernel receive the exact linear degradation operator applied to `GT_HSI`.
  - Symmetric boundary padding (`boundary="symm"`) eliminates artificial zero-padded
    border darkening, and subsampling uses centered detector sampling phase
    `sampling_offset = r // 2`.
  - Metadata exposes `optics_psf`, `system_psf`, `downsample_mode`,
    `psf_given_to_methods`, and `sampling_offset` to every pipeline when PSF disclosure
    is enabled (`"system"` or `"optics"`).
- **Framework-Enforced Operational PSF-Blind Mode (`psf_given_to_methods="none"` / `"blind"`):**
  - Strictly sets `inputs.psf = None` and strips `optics_psf`, `system_psf`,
    `sampling_offset`, `psf_name`, `psf_sigma`, and `psf_kernel_radius` from
    `inputs.metadata` while synthesizing `LR_HSI` with the exact physical system PSF $K$
    (and reusing pre-generated input caches cleanly across non-blind vs. PSF-blind runs).
- **Physical Scene Wavelength Registry & SRF Coverage Gating (`wavelength_mode="physical"`):**
  - Built-in physical band-center wavelengths (nm) for Washington DC Mall (HYDICE,
    191 bands), Kennedy Space Center (AVIRIS, 176 bands), Botswana (EO-1 Hyperion,
    145 bands), Pavia University (ROSIS-03, 103 bands), Pavia Centre (ROSIS-03,
    102 bands), and University of Houston (CASI, 48 bands), plus custom `wavelengths=...`.
  - `check_srf_wavelength_coverage(..., min_coverage=0.80)` rejects physically
    incompatible `(scene, MSI sensor)` pairs (e.g., SWIR WorldView-3 `c=16` on
    VNIR-only ROSIS Pavia scenes, or 426–427 nm Coastal Blue on Botswana `[447, 2355]` nm)
    with `UnsupportedSRFError`, or automatically skips them when
    `skip_incompatible_srf=True`.
  - Added `allow_panchromatic: bool = False` control for 1-band panchromatic SRFs.
- **Native Float64 Evaluation Metrics (Zero `sewar` / `cv2` Core Dependency):**
  - Rewrote `compute_rmse`, `compute_psnr`, `compute_ssim`, `compute_uiqi`,
    `compute_ergas`, and `compute_sam` directly in vectorized float64 NumPy/SciPy.
  - `compute_ergas` now uses each case's actual `downsample_ratio` ($100/r$) instead of
    a fixed $r = 4$.
  - `compute_psnr` and `compute_ssim` evaluate directly on float arrays (no 8-bit
    `uint8` quantization loss), with `compute_psnr` returning `float('inf')` for
    exact zero-error reconstructions.
  - `compute_sam` accumulates in float64, excludes zero-norm reference pixels instead
    of assigning $90^\circ$ penalties, and returns exact `0.0` for identical cubes.
  - Legacy v0.1 metric behavior remains available via `legacy_v1=True` (`V1_*` columns
    in `score_saved_predictions(..., include_legacy_v1_metrics=True)`).
- **Cloud CPU/GPU Split Workflow & Crash-Safe Resume:**
  - `prepare_benchmark_cache` / `hyperbench prepare` pre-generates degraded inputs on CPU.
  - `run_benchmark` supports `cache_dir`, `save_predictions_dir`, `compute_metrics=False`,
    `resume=True`, `case_start_callback`, `case_callback`, and per-case seeding
    (`set_random_seed(case.seed, deterministic=config.deterministic_ops)`).
  - `score_saved_predictions` / `hyperbench score` computes full metrics on CPU from
    saved `.npz` predictions and merges GPU timing CSVs.
  - `BenchmarkResults.append_row_to_csv` now dynamically merges and atomically rewrites
    CSV headers when row schemas expand (e.g., after an early failed case).
  - `hyperbench --version` flag added to the CLI.
- **MATLAB v7.3 (HDF5) Support:**
  - `load_hsi` seamlessly reads both MATLAB v5 (`scipy.io.loadmat`) and MATLAB v7.3
    HDF5 `.mat` files (`h5py`) with automatic axis-order transposition.
- **Scene Alignment Control:**
  - `crop_scene_to_multiple` and `BenchmarkConfig.crop_scene_multiple = 32` ensure
    identical ground-truth dimensions across all downsampling ratios $r \in \{4, 8, 16, 32\}$.
- **Six Public Research Model Integrations (`examples/`):**
  - Updated `SpectraLift` and `SpectraMorph` integrations (fixing v0.1 cosine-restart
    off-by-one bug, CSP aspect-ratio bug, and GPU telemetry).
  - Added four published unsupervised HSR baseline integrations in `examples/baselines/`:
    `MIAE`, `C2FF` (`UMC2FF`), `SDP`, and `SSSR`—supporting both matched non-blind
    (`system_psf`) and operational PSF-blind (`psf=None`) evaluation using official author
    Stage-1 `BlindNet` spatial-kernel estimators (`MIAE`, `C2FF`, `SDP` with known SRF
    fixed) and official assumed Gaussian fallback (`SSSR`), plus dual-protocol study
    orchestration utilities (`study_protocol.py`, `run_shard_job.py`, `run_colab_study.py`,
    `score_and_plot_study.py`).
- **Comprehensive Unit Test Suite (`tests/test_hyperbench_v02.py`):**
  - Verifies all 10 PSF invariants, symmetric boundary conservation, system-PSF forward
    consistency, wavelength coverage gating, float64 vs `legacy_v1` metrics, JSON sweep
    parsing, schema-safe CSV appending, CPU/GPU split parity, and official baseline
    forward/backward fidelity contracts.

### Fixed
- **Optical PSF Physics (`src/hyperbench/degradations/psf.py`):**
  - `airy`: Replaced modified Bessel `kv(1, z)` (which produced an unphysical volcano
    ring) with true Bessel function of the first kind `jv(1, z)` using first zero
    $z_1 = 3.83170597$.
  - `kolmogorov`: Replaced ad-hoc spatial stretched exponential with the 2D inverse
    Fourier transform of the Fried (1966) long-exposure atmospheric turbulence OTF
    $\exp(-( \pi \sigma f )^{5/3})$.
  - `sinc`: Switched from signed $\operatorname{sinc}(r/\sigma)$ to strictly non-negative
    incoherent diffraction intensity $\operatorname{sinc}^2(r/\sigma)$.
  - `lorentzian2`: Corrected $(1 + (r/\sigma)^4)^{-1}$ to true squared Lorentzian
    $(1 + (r/\sigma)^2)^{-2}$.
  - `hermite`: Switched from signed radial $H_1(r/\sigma)$ to strictly non-negative
    2D Hermite-Gaussian mode intensity (default `order=2`).
  - `gabor`: Fixed Nyquist aliasing (`lambd=1.0`, `theta=0.0` collapsed to a Gaussian
    on integer grids) using `lambd=3.5`, `theta=pi/4`, and squared carrier modulation.
  - All 10 optical PSFs are now guaranteed finite, non-negative, and unit-sum.
- **Exact HYDICE Washington DC Mall Nonlinear Prism Wavelength Calibration (`src/hyperbench/degradations/srf.py`):**
  - Replaced linear `400.0–2475.0 nm` interpolation with the exact 191-band Purdue
    MultiSpec HYDICE Infrasil-SF1 prism wavelength calibration table (`401.288–2473.16 nm`,
    210 raw channels minus water-vapor/noisy bands `103–106`, `138–148`, `207–210`),
    preventing a ~150–250 nm VNIR band-center shift on DC Mall.
- **C2FF Spectral Band-Grouping Underflow Fix (`examples/baselines/c2ff_hyperbench_pipeline.py`):**
  - Computed `partition_srf_band_groups()` assignment in log-space over physical
    wavelengths so float32 Gaussian SRF underflow on distant SWIR bands never ties to
    channel 0 (Blue).
- **JSON Config Sweep Support:**
  - `load_benchmark_config` now coerces string keys in
    `downsample_ratio_to_spatial_snr_db` (e.g., `{"4": 35.0, "8": 30.0}` in JSON) to
    integers automatically.
- **Adapter Fixes:**
  - `TorchModelAdapter` now properly respects `input_layout` / `output_layout` (`"chw"`
    or `"hwc"`).
  - `CallableAdapter` supports both `(lr_hsi, hr_msi, ...)` and `(HR_MSI, LR_HSI, ...)`
    signatures and optional `(prediction, stats)` return tuples.
  - `shape_policy="crop"` now synchronously crops `gt_hsi` before metric computation.
- **Documentation & CLI Fixes:**
  - Removed all references to non-existent `cli/run_benchmark.py` (replaced with
    `hyperbench run` and `cli/run_demo.py`).
  - Fixed broken `spectral_degradation`, `PipelineAdapter`, and visualization signatures
    across `docs/` and broken notebook link in `notebooks/summary.md`.

### Breaking Changes & Migration Guide (`v0.1.0` -> `v0.2.0`)
1. **Default Spatial Downsampling (`downsample_mode="system"`):**
   - v0.1 used zero-padded optics convolution + `cv2.INTER_AREA`. v0.2 composes
     `system_psf = build_system_psf(optics_psf, r)`, symmetric-pads, and subsamples at
     `offset = r // 2`.
   - *To reproduce v0.1 spatial degradation:* set `downsample_mode="area"`,
     `legacy_v1_psfs=True`, and `psf_given_to_methods="optics"` (install `hyperbench[legacy]`).
2. **Default Wavelength & SRF Handling (`wavelength_mode="physical"`):**
   - v0.1 stretched every scene across the MSI sensor's wavelength span. v0.2 maps
     scenes to physical wavelengths (nm) and skips or rejects incompatible `(scene, c)`
     combinations (`min_srf_coverage=0.80`).
   - *To reproduce v0.1 stretched SRFs:* set `wavelength_mode="stretched_v1"`.
3. **Default Metric Precision (`legacy_v1_metrics=False`):**
   - PSNR/SSIM no longer quantize to `uint8`, ERGAS uses the true ratio $r$ rather than
     fixed $r=4$, and SAM masks zero-norm reference pixels in float64.
   - *To compare against v0.1 scores:* set `legacy_v1_metrics=True` or pass
     `include_legacy_v1_metrics=True` to `score_saved_predictions`.
4. **Safe CSV Default (`overwrite_csv_on_start=False`):**
   - `BenchmarkConfig.overwrite_csv_on_start` now defaults to `False` to prevent
     accidental deletion of long-running experiment logs. Set `overwrite_csv_on_start: true`
     explicitly in configs when a fresh overwrite is desired.
5. **Scene Cropping (`crop_scene_multiple=32`):**
   - Scenes are top-left cropped to multiples of `32` by default so $r \in \{4, 8, 16, 32\}$
     operate on an identical ground-truth lattice. Set `crop_scene_multiple=1` to disable.
6. **Reduced Core Dependencies:**
   - `opencv-python`, `sewar`, and `spectral` are no longer required core dependencies.
     Install `pip install "hyperbench[viz]"` for `spectral` RGB helpers or
     `pip install "hyperbench[legacy]"` for v0.1 `cv2.INTER_AREA` / `sewar` compatibility.

---

## [0.1.0] — 2026

- Initial public release of HyperBench on PyPI and GitHub.
- Core degradation pipeline, 10 named PSF families, 3/4/8/16-band Gaussian SRFs,
  6 full-reference evaluation metrics, `PipelineAdapter` / `CallableAdapter` /
  `TorchModelAdapter` / `TensorFlowModelAdapter`, CLI `hyperbench run`, 7 tutorial
  notebooks, and `SpectraLift` / `SpectraMorph` reference integrations.
