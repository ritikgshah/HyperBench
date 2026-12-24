# Visualization

HyperBench provides interactive Matplotlib inspection utilities in
`hyperbench.utils.visualization` (re-exported at the top level of `hyperbench`) for
checking scene statistics, single bands, false-color RGB composites, optical PSFs,
SRFs, and pixel-level spectra.

> **Optional dependency note:** `visualize_hsi` and RGB rendering in
> `visualize_multispectral_with_srf(..., bands=(...))` use `spectral.get_rgb`. Install
> it with `pip install "hyperbench[viz]"` (all other plotting helpers require only
> `matplotlib` and `numpy`).

---

## 1. Summary Statistics (`print_data_stats`)

```python
from hyperbench import print_data_stats

print_data_stats(gt_hsi, name="GT HSI")
```

Prints array type, `dtype`, `(H, W, B)` shape, `min`, `max`, `mean`, and `std`.

---

## 2. RGB Composite (`visualize_hsi`)

```python
from hyperbench import visualize_hsi

# Provide 0-based (R, G, B) band indices for the scene
visualize_hsi(gt_hsi, bands=(60, 27, 17), title="Washington DC Mall (RGB)")
```

**Signature:** `visualize_hsi(image, bands: tuple[int, int, int], title: str = "HSI")`

---

## 3. Single Spectral Band (`visualize_band`)

```python
from hyperbench import visualize_band

visualize_band(gt_hsi, band_idx=10, title="Band 10", cmap="viridis")
```

**Signature:** `visualize_band(image, band_idx: int, title: str | None = None, cmap: str = "viridis")`

---

## 4. Multispectral Image + SRF (`visualize_multispectral_with_srf`)

Displays the HR-MSI image (RGB composite when `bands` is a 3-tuple, or band 0 in
grayscale when `bands=None`) side by side with its Gaussian SRF curves plotted against
physical wavelength (nm). Supports `3`, `4`, `8`, or `16` MSI bands.

```python
from hyperbench import spectral_degradation, visualize_multispectral_with_srf

hr_msi, srf, band_specs, wavelengths = spectral_degradation(
    gt_hsi, snr_db=40.0, num_bands=4, scene_name="dc_mall", normalize=False
)

visualize_multispectral_with_srf(
    ms_image=hr_msi,
    bands=(2, 1, 0),  # (Red, Green, Blue) indices for 4-band IKONOS [B, G, R, NIR]
    title="HR-MSI (4-band IKONOS)",
    srf=srf,
    wavelengths=wavelengths,
    band_specs=band_specs,
)
```

**Signature:**
`visualize_multispectral_with_srf(ms_image, bands, title, srf, wavelengths, band_specs)`

---

## 5. Optical PSF Gallery (`visualize_psfs`)

Plots one or more of the 10 named v0.2 optical PSFs in a grid with colorbars:

```python
from hyperbench import visualize_psfs

visualize_psfs(
    psf_names=[
        "gaussian", "kolmogorov", "airy", "moffat", "sinc",
        "lorentzian2", "hermite", "parabolic", "gabor", "delta",
    ],
    sigma=3.4,
    kernel_radius=7,
    ncols=5,
    title="HyperBench v0.2 Optical PSFs",
)
```

**Signature:**
`visualize_psfs(psf_names, sigma=3.4, kernel_radius=7, cmap="viridis", figsize=None, ncols=5, title="Point Spread Functions (PSFs)")`

---

## 6. Ground-Truth vs. Predicted Pixel Spectrum (`plot_spectra`)

Overlays the ground-truth and reconstructed spectral signature at pixel coordinates
`(x, y)` (column `x`, row `y`):

```python
from hyperbench import plot_spectra

plot_spectra(
    ground_truth_hsi=gt_hsi,
    predicted_hsi=prediction,
    x=50,
    y=100,
    gt_label="Ground Truth",
    pred_label="MyModel",
)
```

**Signature:**
`plot_spectra(ground_truth_hsi, predicted_hsi, x: int, y: int, gt_label="Ground Truth", pred_label="Prediction")`
