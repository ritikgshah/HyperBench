# IO: Loading Hyperspectral Scenes

This document describes how HyperBench loads and validates hyperspectral cubes from
MATLAB `.mat` files (`hyperbench.io`).

---

## Supported Formats

`load_hsi` supports both major MATLAB file formats:

- **MATLAB v5 `.mat`** files (loaded via `scipy.io.loadmat`), and
- **MATLAB v7.3 (HDF5) `.mat`** files (automatically detected and loaded via `h5py`,
  with automatic `(B, W, H) -> (H, W, B)` axis transposition to undo HDF5/MATLAB
  column-major storage).

---

## Usage

```python
from hyperbench import crop_scene_to_multiple, load_hsi, normalize_image

scene = load_hsi("data/DC_data.mat", key="dc")
gt_hsi = normalize_image(crop_scene_to_multiple(scene, 32))
print(gt_hsi.shape, gt_hsi.dtype)  # (1280, 288, 191) float32
```

### Signature

```python
load_hsi(path: str | Path, *, key: str | None = None) -> np.ndarray
```

- **`path`**: Path to a `.mat` file (note `key` is keyword-only).
- **`key`** *(optional, recommended)*: Variable name inside the `.mat` file storing the
  3D hyperspectral cube.

---

## Key Inference Behavior

When `key=None`, `infer_mat_hsi_key` inspects all non-metadata variables in the file:

- Exactly one valid non-empty numeric 3D array $\to$ loaded automatically.
- Zero valid 3D arrays or multiple candidate 3D arrays $\to$ raises `ValueError` listing
  available variable names so you can specify `key=...` explicitly.

---

## Validation Guarantees

`load_hsi` validates every loaded cube through `validate_hsi_array`:

- Casts to `np.float32`
- Verifies 3D `(H, W, B)` shape with positive dimensions
- Verifies all elements are finite (no `NaN` or `Inf`)

`load_hsi` intentionally does **not** normalize or crop the cube automatically. Use
`crop_scene_to_multiple(scene, 32)` and `normalize_image(scene)` when working directly
with the low-level API (or let `run_benchmark` / `prepare_benchmark_cache` handle both
automatically via `BenchmarkConfig`).

---

## Standard Benchmark Scene Keys

See [data/README.md](../data/README.md) for the complete table of canonical scenes,
`.mat` keys, raw and 32-aligned dimensions, physical wavelength spans, and public
download links:

| Scene | Typical Filename | `key` |
| :--- | :--- | :--- |
| Washington DC Mall | `DC_data.mat` | `"dc"` |
| Kennedy Space Center | `KSC.mat` | `"KSC"` |
| Pavia University | `PaviaU.mat` | `"paviaU"` |
| Pavia Centre | `Pavia.mat` | `"pavia"` |
| Botswana | `Botswana.mat` | `"Botswana"` |

---

## Common Issues

- **Transposed `(B, H, W)` cubes:** HyperBench expects channel-last `(H, W, B)`. If a
  custom `.mat` file stores `(B, H, W)`, transpose it before passing to degradation
  functions or save a channel-last copy.
- **Wrong `key`:** Raises `KeyError` showing all available non-metadata keys in the file.
- **Non-`.mat` paths:** Raises `ValueError` (convert GeoTIFF/ENVI cubes to `.mat` or
  load into NumPy directly when calling low-level functions).
