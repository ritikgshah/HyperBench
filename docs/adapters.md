# Adapters

Adapters (`hyperbench.adapters`) decouple benchmark orchestration from framework-specific
tensor layouts, device placement, batch dimensions, and spatial divisibility constraints.

All adapters inherit from `BaseAdapter` and operate on `ReconstructionInputs(lr_hsi, hr_msi, srf, psf, metadata)`.

---

## 1. `PipelineAdapter` (Recommended)

Wraps either a **plain callable** `run_pipeline(...)` or an **object exposing
`.run_pipeline(...)`**, converting inputs and outputs across `numpy`, `torch`, or
`tensorflow`.

### Constructor Signature

```python
from hyperbench import PipelineAdapter

adapter = PipelineAdapter(
    pipeline=my_pipeline,         # callable OR object with .run_pipeline(...)
    name="MyMethod",              # method_name recorded in CSV
    input_backend="numpy",        # "numpy" | "tensorflow" | "torch"
    output_backend=None,          # defaults to input_backend
    add_batch_dim=True,           # True -> (1, H, W, C) / (1, C, H, W); False -> 3D
    device="auto",                # "auto" | "cpu" | "cuda" | "/GPU:0"
    shape_policy="strict",        # "strict" | "crop" | "pad"
    hr_multiple=1,                # required divisibility of HR (H, W)
    lr_multiple=1,                # required divisibility of LR (h, w)
)
```

> **Note:** In Python code, pass your pipeline function or instance directly via
> `pipeline=...` and the display label via `name=...`. For loading a pipeline file path
> from disk, use the CLI (`hyperbench run --pipeline-module path/to/model.py --method-name ...`).

### Backend Conversion Behavior

| `input_backend` | Image Tensor Layout Passed to `run_pipeline` | `srf` / `psf` Type |
| :--- | :--- | :--- |
| `"numpy"` | `(H, W, C)` or `(1, H, W, C)` (`float32` `np.ndarray`) | 2D `float32` `np.ndarray` |
| `"tensorflow"` | `(H, W, C)` or `(1, H, W, C)` (`tf.float32` tensor) | 2D `tf.float32` tensor |
| `"torch"` | `(C, H, W)` or `(1, C, H, W)` (`torch.float32` tensor on `device`) | 2D `torch.float32` tensor on `device` |

When `output_backend` is set, `PipelineAdapter` converts the returned prediction back to
a channel-last `float32` NumPy `(H, W, B)` array and forwards any optional `stats` dict.

---

## 2. `CallableAdapter`

Lightweight adapter for plain NumPy Python functions (with zero framework conversion
overhead). Supports both `(lr_hsi, hr_msi, srf=..., psf=..., metadata=...)` and
`(HR_MSI, LR_HSI, srf=..., psf=..., metadata=...)` signatures automatically, as well as
optional `(prediction, stats)` return tuples.

```python
from hyperbench import CallableAdapter


def my_fn(HR_MSI, LR_HSI, srf=None, psf=None, metadata=None):
    scale = int(metadata["downsample_ratio"])
    return np.repeat(np.repeat(LR_HSI, scale, axis=0), scale, axis=1)


adapter = CallableAdapter(
    fn=my_fn,
    name="SimpleCallable",
    shape_policy="strict",
    hr_multiple=1,
    lr_multiple=1,
)
```

---

## 3. `TorchModelAdapter`

Directly wraps a `torch.nn.Module` (or callable) implementing
`model(lr_hsi, hr_msi, srf=srf, psf=psf)` inside `torch.no_grad()` in `.eval()` mode.
In v0.2, `TorchModelAdapter` fully honors both `"chw"` and `"hwc"` tensor layouts:

```python
from hyperbench import TorchModelAdapter

adapter = TorchModelAdapter(
    model=my_torch_module,
    device="cuda",
    name="MyTorchNet",
    shape_policy="pad",
    hr_multiple=16,
    lr_multiple=2,
    input_layout="chw",   # "chw" or "hwc"
    output_layout="chw",  # "chw" or "hwc"
    add_batch_dim=True,
)
```

---

## 4. `TensorFlowModelAdapter`

Directly wraps a TensorFlow/Keras model implementing
`model(lr_hsi, hr_msi, srf=srf, psf=psf)`:

```python
from hyperbench import TensorFlowModelAdapter

adapter = TensorFlowModelAdapter(
    model=my_keras_model,
    name="MyKerasNet",
    shape_policy="strict",
    hr_multiple=1,
    lr_multiple=1,
    add_batch_dim=True,
)
```

---

## Shape Policies (`strict`, `crop`, `pad`)

Some architectures (e.g., multi-scale U-Nets) require spatial dimensions divisible by
`hr_multiple` and/or `lr_multiple`:

- **`"strict"` (default):** Validates divisibility without modifying inputs; raises
  `ShapeMismatchError` if violated. With HyperBench v0.2's default
  `crop_scene_multiple=32`, standard ratios $r \in \{4, 8, 16, 32\}$ already satisfy
  exact divisibility on every scene.
- **`"crop"`:** Top-left crops `lr_hsi` and `hr_msi` consistently to satisfy
  `hr_multiple` and `lr_multiple`. During `run_benchmark`, `gt_hsi` is **synchronously
  cropped** to the exact same `(ch, cw, B)` region before metric evaluation.
- **`"pad"`:** Reflect/edge-pads `lr_hsi` and `hr_msi` before calling the model, then
  automatically crops the prediction back to the original `(H, W, B)` shape.
