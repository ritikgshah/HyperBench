# Degradations

This document details HyperBench v0.2's synthetic spatial and spectral degradation
pipeline (`hyperbench.degradations`).

---

## 1. Point Spread Functions (`make_psf`)

All **10 named optical PSFs** in HyperBench v0.2 are strictly finite, non-negative,
unit-sum 2D incoherent intensity kernels of shape `(2 * kernel_radius + 1, 2 * kernel_radius + 1)`.

```python
from hyperbench import AVAILABLE_PSFS, make_psf

print(sorted(AVAILABLE_PSFS.keys()))
psf = make_psf("airy", sigma=3.4, kernel_radius=7)
```

### Supported Optical PSF Families (v0.2)

| Name | Physical Model | v0.2 Intensity Definition (normalized to $\sum = 1$) |
| :--- | :--- | :--- |
| `gaussian` | Isotropic optical blur | $\exp\!\left(-\frac{x^2 + y^2}{2\sigma^2}\right)$ |
| `kolmogorov` | Long-exposure atmospheric turbulence | $\max\!\left(0,\; \operatorname{Re}\mathcal{F}^{-1}\!\left\{\exp\!\left(-(\pi\sigma f)^{5/3}\right)\right\}\right)$ (Fried 1966 OTF) |
| `airy` | Circular-aperture diffraction | $\left(\frac{2 J_1(z)}{z}\right)^2$, $z = \frac{3.83170597\, r}{\sigma}$ (first dark ring at $r = \sigma$) |
| `moffat` | Atmospheric/optical scattering wings | $\left(1 + (r/\sigma)^2\right)^{-\beta}$ (default $\beta = 3.5$) |
| `sinc` | Aperture diffraction intensity | $\operatorname{sinc}^2(r / \sigma)$ (non-negative squared sinc) |
| `lorentzian2` | Heavy-tailed optical scattering | $\left(1 + (r/\sigma)^2\right)^{-2}$ |
| `hermite` | 2D Hermite–Gaussian optical mode intensity | $\frac{1}{2}\left(H_n(x/\sigma)^2 + H_n(y/\sigma)^2\right) e^{-(x^2+y^2)/\sigma^2}$ (default `order=2`) |
| `parabolic` | Compactly supported Epanechnikov aperture | $\max\!\left(0,\; 1 - (r/\sigma)^2\right)$ |
| `gabor` | Anisotropic directional fringe intensity | $\exp\!\left(-\frac{x_\theta^2 + \gamma^2 y_\theta^2}{2\sigma^2}\right)\cos^2\!\left(\frac{2\pi x_\theta}{\lambda} + \psi\right)$ ($\theta=\pi/4, \lambda=3.5, \gamma=0.5$) |
| `delta` | Unit impulse (isolates detector box $B_r$) | $\delta[x, y]$ |

*Bridge flag:* Pass `legacy_v1=True` to `make_psf(...)` (or set `legacy_v1_psfs: true`
in `BenchmarkConfig`) to reproduce the v0.1 kernel formulations for bridge studies.

---

## 2. Detector Footprint & System PSF (`build_system_psf`)

HyperBench v0.2 explicitly composes the optical PSF with the detector pixel integration
box $B_r$:

```python
from hyperbench import build_detector_box_kernel, build_system_psf, make_psf

optics_psf = make_psf("gaussian", sigma=3.4, kernel_radius=7)
box_r = build_detector_box_kernel(downsample_ratio=8)         # shape (9, 9)
system_psf = build_system_psf(optics_psf, downsample_ratio=8) # shape (23, 23)
```

- For **odd** $r$: $B_r$ is an $r \times r$ uniform box ($1 / r^2$).
- For **even** $r$: $B_r$ is an $(r+1) \times (r+1)$ symmetric separable box formed from
  `[0.5, 1, ..., 1, 0.5] / r`, giving an exact integer center pixel and zero half-pixel
  shift.

---

## 3. Spatial Degradation (`spatial_degradation`)

```python
from hyperbench import spatial_degradation

lr_hsi = spatial_degradation(
    gt_hsi,
    optics_psf,                # or system_psf with psf_is_system_psf=True
    downsample_ratio=8,
    snr_db=30.0,               # pass float("inf") for noiseless
    normalize=False,           # set True if gt_hsi is not already normalized
    downsample_mode="system",  # "system" (v0.2 default) | "area" (v0.1 legacy)
    psf_is_system_psf=False,
    rng=None,
)
```

- **`downsample_mode="system"` (default):** Composes `K = build_system_psf(psf, r)`
  (unless `psf_is_system_psf=True`), convolves each band with symmetric reflection
  (`boundary="symm"`), subsamples at detector centers `offset = r // 2`
  (`blurred[offset::r, offset::r, :]`), and adds band-wise AWGN at `snr_db`.
- **`downsample_mode="area"` (legacy v0.1):** Applies zero-padded convolution with
  `psf`, resizes via `cv2.INTER_AREA` (or exact NumPy block average when divisible),
  and adds band-wise AWGN.

---

## 4. Spectral Degradation & Physical SRFs (`spectral_degradation`)

`spectral_degradation` returns a **4-tuple**: `(hr_msi, srf, band_specs, wavelengths)`.

```python
from hyperbench import spectral_degradation

hr_msi, srf, band_specs, wavelengths = spectral_degradation(
    gt_hsi,
    snr_db=40.0,                 # pass float("inf") for noiseless
    num_bands=4,                 # 3, 4, 8, 16 (or 1 when allow_panchromatic=True)
    fwhm_factor=4.2,
    user_srf=None,               # optional custom (C, B) matrix
    wavelengths=None,            # optional explicit (B,) wavelength vector in nm
    scene_name="dc_mall",        # resolves physical wavelengths from built-in registry
    wavelength_mode="physical",  # "physical" (v0.2 default) | "stretched_v1" (v0.1)
    min_srf_coverage=0.80,       # minimum fraction of each Gaussian band inside scene span
    allow_panchromatic=True,
    normalize=False,
    rng=None,
)
```

### Built-In Multispectral Sensor Models (`get_srf_band_specs`)

| `num_bands` | Modeled Sensor | Spectral Span (nm) | Notes |
| :---: | :--- | :---: | :--- |
| `1` | IKONOS Panchromatic | `409 – 1048` | Requires `allow_panchromatic=True` (`False` by default in `BenchmarkConfig`) |
| `3` | IKONOS RGB | `421 – 729` | Blue, Green, Red |
| `4` | IKONOS VNIR | `421 – 893` | Blue, Green, Red, NIR |
| `8` | WorldView-2 | `396 – 1043` | Coastal, Blue, Green, Yellow, Red, Red Edge, NIR1, NIR2 |
| `16` | WorldView-3 VNIR+SWIR | `397 – 2373` | 8 VNIR + 8 SWIR channels |

### Physical Scene Wavelength Registry & 80% Coverage Rule

In `wavelength_mode="physical"`, HyperBench resolves band-center wavelengths (nm) via
`resolve_scene_wavelengths(num_hsi_bands, scene_name=..., wavelengths=...)` and checks
each MSI channel with `check_srf_wavelength_coverage(wavelengths, band_specs, min_coverage=0.80)`:

| Scene Alias (`scene_name`) | Sensor | Bands | Span (nm) | Valid Built-In `num_bands` ($\ge 80\%$ coverage) |
| :--- | :--- | :---: | :---: | :--- |
| `dc_mall`, `dc` | HYDICE | `191` | `400.0 – 2475.0` | `3, 4, 8, 16` |
| `ksc` | AVIRIS | `176` | `408.2 – 2423.6` | `3, 4, 8, 16` |
| `pavia_university`, `paviau` | ROSIS-03 | `103` | `430.0 – 860.0` | `3, 4` (`8, 16` fail NIR2/SWIR coverage) |
| `pavia_center`, `pavia` | ROSIS-03 | `102` | `430.0 – 860.0` | `3, 4` (`8, 16` fail NIR2/SWIR coverage) |
| `botswana` | EO-1 Hyperion | `145` | `447.2 – 2354.5` | `3, 4` (`8, 16` fail Coastal Blue 426–427 nm coverage) |
| `houston`, `uh` | CASI-1500 | `48` | `380.0 – 1050.0` | `3, 4, 8` (`16` fails SWIR coverage) |

When a `(scene, num_bands)` combination fails coverage validation:
- `spectral_degradation` raises `UnsupportedSRFError`.
- `run_benchmark` and `prepare_benchmark_cache` automatically skip the case when
  `skip_incompatible_srf=True` (default), or raise when `skip_incompatible_srf=False`.
- For custom sensors not in the registry, pass `wavelengths=np.array([...])` in nm or
  provide a custom `(C, B)` matrix via `user_srf`.

### Direct SRF Helper Usage

```python
from hyperbench.degradations.srf import build_gaussian_srf, get_srf_band_specs

band_specs = get_srf_band_specs(4)
srf, wavelengths = build_gaussian_srf(
    num_hsi_bands=191,
    band_specs=band_specs,
    fwhm_factor=4.2,
    scene_name="dc_mall",
    wavelength_mode="physical",
    min_coverage=0.80,
)
```
