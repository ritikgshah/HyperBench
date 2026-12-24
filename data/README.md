# Hyperspectral Benchmark Datasets

HyperBench **does not host or redistribute `.mat` hyperspectral datasets** inside this
repository. Download the public scenes into this `data/` directory (or any directory
referenced by `scene_path` in your YAML/JSON configuration files).

---

## Canonical 5-Scene HyperBench v0.2 Benchmark Suite

HyperBench v0.2's physical wavelength registry (`src/hyperbench/degradations/srf.py`)
includes built-in physical band-center wavelengths for all five standard benchmark scenes
(plus University of Houston). Under the default `crop_scene_multiple: 32` setting, each
scene is top-left cropped to the largest `(H, W)` divisible by `32` so all downsampling
ratios $r \in \{4, 8, 16, 32\}$ evaluate on an identical ground-truth lattice.

| Scene | Filename | `.mat` Key | Sensor | Raw `(H, W, B)` | Cropped 32-Aligned `(H, W, B)` | Wavelength Span (nm) | Compatible Built-in MSI Sensors (`min_srf_coverage=0.80`) | Valid Cases in 7-Point $\times$ 10-PSF Study |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Washington DC Mall** | `DC_data.mat` | `dc` | HYDICE | `(1280, 307, 191)` | `(1280, 288, 191)` | `400.0 – 2475.0` | `c = 3, 4, 8, 16` (all 4) | **70** |
| **Kennedy Space Center (KSC)** | `KSC.mat` | `KSC` | NASA AVIRIS | `(512, 614, 176)` | `(512, 608, 176)` | `408.2 – 2423.6` | `c = 3, 4, 8, 16` (all 4) | **70** |
| **Pavia University** | `PaviaU.mat` | `paviaU` | ROSIS-03 | `(610, 340, 103)` | `(608, 320, 103)` | `430.0 – 860.0` | `c = 3, 4` (`c = 8, 16` skipped) | **50** |
| **Pavia Centre** | `Pavia.mat` | `pavia` | ROSIS-03 | `(1096, 715, 102)` | `(1088, 704, 102)` | `430.0 – 860.0` | `c = 3, 4` (`c = 8, 16` skipped) | **50** |
| **Botswana** | `Botswana.mat` | `Botswana` | EO-1 Hyperion | `(1476, 256, 145)` | `(1472, 256, 145)` | `447.2 – 2354.5` | `c = 3, 4` (`c = 8, 16` skipped) | **50** |

*Total across the 5-scene canonical study:* **290 valid `(scene, PSF, r, c)` test cases**
per method (`1,740` reconstructions across all 6 benchmarked methods).

### Why `c = 8` (WorldView-2) and `c = 16` (WorldView-3) Are Gated on Specific Scenes
- **Pavia University & Pavia Centre (ROSIS-03, `430–860 nm`):** ROSIS is a VNIR-only
  sensor. WorldView-2's NIR2 band (`856–1043 nm`, center `949 nm`) and WorldView-3's
  NIR2 + 8 SWIR bands (`1184–2373 nm`) fall outside ROSIS's spectral coverage.
- **Botswana (EO-1 Hyperion 145-band subset, `447.2–2354.5 nm`):** Hyperion's first 9
  noisy blue/UV channels are excised in the standard 145-band Botswana distribution, so
  its shortest retained band center starts at ~`447.2 nm`. WorldView-2/3 Coastal Blue
  bands (`396–458 nm`, center `427 nm`; `397–454 nm`, center `426 nm`) therefore have
  `< 80%` spectral response overlap with Botswana and are automatically skipped under
  `min_srf_coverage: 0.80` rather than silently distorting the Coastal Blue channel.

---

## Optional Additional Scene Supported by the Wavelength Registry

| Scene | Sensor | Bands | Wavelength Span (nm) | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **University of Houston** | ITRES CASI-1500 | `48` | `380.0 – 1050.0` | Supported in `resolve_scene_wavelengths` via alias `houston` / `uh`. |

For any other hyperspectral sensor, pass explicit band-center wavelengths (in nm) via
`wavelengths=...` in `spectral_degradation(...)` or `BenchmarkConfig(wavelengths=...)`.

---

## Public Download Sources

The five standard `.mat` scenes are widely archived by the remote sensing community:

- **Pavia University, Pavia Centre, Kennedy Space Center, and Botswana:**
  Grupo de Inteligencia Computacional (GIC), University of the Basque Country (UPV/EHU) —
  [Hyperspectral Remote Sensing Scenes](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes).
- **Washington DC Mall (HYDICE):**
  Purdue University MultiSpec Tutorial Archive (`dc.tif` / standard 191-band `.mat`
  conversion with key `dc`, shape `(1280, 307, 191)`).
- **Pre-packaged `.mat` mirrors:** Community mirrors (e.g.,
  [SpectraLift Datasets](https://github.com/ritikgshah/SpectraLift/tree/main/Datasets))
  and Kaggle/Zenodo remote-sensing archives also host `.mat` copies. Verify the loaded
  cube shape, key, and finite values with `hyperbench.print_data_stats(load_hsi(...))`.

---

## MATLAB Format Notes

HyperBench's `load_hsi(path, key=...)` supports both:
- **MATLAB v5 `.mat` files** (loaded via `scipy.io.loadmat`), and
- **MATLAB v7.3 HDF5 `.mat` files** (loaded via `h5py`, with automatic `(B, W, H) -> (H, W, B)` axis transposition).

All scenes are converted to `float32` and validated to be 3D `(H, W, B)` and strictly
finite before normalization (`1st–99th` percentile clipping to `[0, 1]` by default).
