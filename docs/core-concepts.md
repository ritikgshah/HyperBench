# Core Concepts

This document explains the physical forward model and evaluation principles underlying
**HyperBench v0.2.0** for fusion-based hyperspectral super-resolution (HSR).

---

## Fusion-Based Hyperspectral Super-Resolution

HyperBench evaluates **HSI–MSI fusion** under Wald's reduced-resolution protocol.
Starting from a reference ground-truth hyperspectral cube $\mathbf{X} \in \mathbb{R}^{H \times W \times B}$,
HyperBench synthesizes two complementary observations:

- **Low-Resolution Hyperspectral Image (LR-HSI)** $\mathbf{Y} \in \mathbb{R}^{(H/r) \times (W/r) \times B}$:
  preserves all $B$ spectral channels at reduced spatial resolution ($r \times$ coarser).
- **High-Resolution Multispectral Image (HR-MSI)** $\mathbf{Z} \in \mathbb{R}^{H \times W \times C}$:
  preserves full spatial resolution $(H, W)$ across $C \ll B$ broader spectral channels.

A reconstruction method takes $(\mathbf{Z}, \mathbf{Y}, \mathbf{R}, \mathbf{K})$ (where
$\mathbf{R}$ is the SRF and $\mathbf{K}$ is the spatial PSF, both optional for blind
methods) and estimates $\widehat{\mathbf{X}} \in \mathbb{R}^{H \times W \times B}$.

---

## Ground Truth Alignment & Normalization

1. **Spatial Multiple Cropping (`crop_scene_multiple=32`):**
   Before degradation, scenes are top-left cropped so both $H$ and $W$ are divisible by
   `crop_scene_multiple` (default `32`). This guarantees that every downsampling ratio
   $r \in \{4, 8, 16, 32\}$ operates on the exact same reference cube without
   ratio-dependent truncations.
2. **Percentile Normalization (`normalize_inputs=True`):**
   Ground-truth reflectance values are stretched using the `[1st, 99th]` percentiles
   (`lower_percentile=1.0`, `upper_percentile=99.0`) and clipped to `[0, 1]` as `float32`.
   This prevents extreme hot/dead sensor pixels from compressing the dynamic range of
   the entire scene.

---

## Spatial Forward Model & System PSF (`downsample_mode="system"`)

In real pushbroom/frame imaging spectrometers, a coarse LR-HSI pixel integrates light
that has passed through both the **optical PSF** $P_{\text{optics}}$ (diffraction,
aberrations, atmospheric turbulence) and the **detector pixel footprint** $B_r$:

$$
\mathbf{Y} = \mathcal{S}_{r, o}\!\left(\mathbf{X} \circledast_{\text{symm}} \mathbf{K}\right) + \mathbf{N}_{\text{spatial}}, \qquad
\mathbf{K} = P_{\text{optics}} \circledast B_r
$$

Key properties of HyperBench v0.2's spatial forward model:

1. **Explicit System PSF Composition:** `build_detector_box_kernel(r)` constructs a
   centered, symmetric unit-sum box kernel $B_r$ (`r × r` for odd $r$; `(r+1) × (r+1)`
   with half-weight edges `[0.5, 1, ..., 1, 0.5] / r` for even $r$, guaranteeing an
   exact integer center pixel with zero half-pixel phase shift). `build_system_psf`
   computes $\mathbf{K} = P_{\text{optics}} \circledast B_r$.
2. **Symmetric Boundary Padding:** Band-wise convolution uses symmetric reflection
   (`boundary="symm"`) rather than zero padding, eliminating artificial dark borders on
   constant or bright edge pixels.
3. **Exact Sampling Phase:** Subsampling $\mathcal{S}_{r, o}$ samples every $r$-th
   pixel starting at the detector footprint center `sampling_offset = r // 2`.
4. **Operator-Access Control for Methods (`psf_given_to_methods`):**
   - `"system"` *(default, non-blind)*: HyperBench passes the exact composed system PSF
     $\mathbf{K}$ (plus `optics_psf`, `system_psf`, and `sampling_offset` in `metadata`)
     so physics-based methods invert the identical linear operator applied during synthesis.
   - `"optics"` *(kernel-mismatch stress test)*: Passes only $P_{\text{optics}}$, omitting
     detector pixel integration $B_r$.
   - `"none"` *(alias `"blind"`, operational PSF-blind)*: Strictly sets `inputs.psf = None`
     and strips `optics_psf`, `system_psf`, `sampling_offset`, `psf_name`, `psf_sigma`,
     and `psf_kernel_radius` from `inputs.metadata`, handing every method strictly
     `(HR_MSI, LR_HSI, srf)` while still synthesizing `LR_HSI` with the true optical and
     detector system PSF $\mathbf{K}$. Prepared input caches are directly reusable across
     non-blind and PSF-blind runs for exact paired comparison.

*(Legacy v0.1 behavior — zero-padded optical PSF convolution + `cv2.INTER_AREA` — is
preserved via `downsample_mode="area"` for v0.1 $\to$ v0.2 bridge comparisons.)*

---

## Spectral Forward Model & Physical Wavelength Registry

Spectral degradation projects $\mathbf{X}$ onto $C$ multispectral bands through a
row-normalized Spectral Response Function (SRF) matrix $\mathbf{R} \in \mathbb{R}^{C \times B}$:

$$
\mathbf{Z} = \mathbf{X}\,\mathbf{R}^\top + \mathbf{N}_{\text{spectral}}, \qquad \sum_{b=1}^{B} R_{c, b} = 1.
$$

In v0.2 (`wavelength_mode="physical"`, default):

- HyperBench maps known hyperspectral scenes to their **true physical band-center
  wavelengths (in nm)** (HYDICE Washington DC Mall, AVIRIS Kennedy Space Center,
  Hyperion Botswana, ROSIS-03 Pavia University & Pavia Centre, CASI University of
  Houston) or accepts user-provided `wavelengths`.
- Each Gaussian MSI band (IKONOS `c=3, 4`, WorldView-2 `c=8`, WorldView-3 `c=16`) is
  verified to have at least `min_srf_coverage=0.80` (80%) of its spectral integral
  within the scene's wavelength span. Physically incompatible pairs (such as SWIR
  WorldView-3 on VNIR-only ROSIS Pavia scenes) are cleanly skipped (`skip_incompatible_srf=True`)
  or raise `UnsupportedSRFError`, rather than silently stretching wavelengths across
  unrelated parts of the spectrum.

---

## Additive Noise (Band-Wise AWGN)

Both degradations add independent band-wise zero-mean Gaussian noise scaled to target
signal-to-noise ratios (`spatial_snr_db` for LR-HSI and `spectral_snr_db` for HR-MSI):

$$
\sigma_b^2 = \frac{\frac{1}{N_p}\sum_{i} I_{i,b}^2}{10^{\mathrm{SNR}_{\mathrm{dB}} / 10}}.
$$

Pass `snr_db = float("inf")` for noiseless ablation runs. Each benchmark case seeds its
random generators deterministically from `case.seed` so results never depend on case
ordering.

---

## Output Validation, Clipping Diagnostics & Evaluation

1. **Shape & Finiteness Validation:** Every prediction must be finite with exact shape
   `(H, W, B)` (matching cropped GT when an adapter uses `shape_policy="crop"`).
2. **Optional Unit-Interval Clipping:** When `clip_prediction_to_unit_interval=True`
   (default), predictions are clipped to `[prediction_clip_min, prediction_clip_max]`
   (`[0.0, 1.0]`), and the exact fraction of clipped voxels is logged in
   `prediction_clipped_fraction` for full transparency.
3. **Native Float64 Metrics:** All six metrics (`RMSE`, `PSNR`, `SSIM`, `UIQI`, `ERGAS`,
   `SAM`) run in float64 with zero 8-bit quantization and exact $100 / r$ ERGAS scaling.

---

## Decoupled CPU / GPU Cloud Execution

To avoid wasting GPU compute on CPU-bound degradation synthesis or metric scoring,
HyperBench v0.2 natively supports a three-stage workflow:

1. **Prepare (CPU):** `prepare_benchmark_cache` / `hyperbench prepare` materializes
   `gt_hsi.npz`, `manifest.json`, and per-case `case_*.npz` degraded inputs once.
2. **Run (GPU):** `run_benchmark` loads cached inputs, executes the model on GPU with
   `compute_metrics=False`, saves `prediction` `.npz` files, and logs raw GPU timings
   and peak VRAM with crash-safe `resume=True`.
3. **Score (CPU):** `score_saved_predictions` / `hyperbench score` computes all v0.2
   (and optional `V1_*`) metrics on CPU and merges the GPU timing CSV.
