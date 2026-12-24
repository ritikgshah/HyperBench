# Model Integration Guide

This guide walks through integrating a real-world hyperspectral super-resolution model
(unsupervised test-time optimization, self-supervised neural network, or pretrained
supervised model) into **HyperBench v0.2.0**.

For six complete, production-tested examples across both PyTorch and TensorFlow, see
`examples/`:
- `examples/SpectraLift/spectralift_hyperbench_pipeline.py` (TensorFlow)
- `examples/SpectraMorph/spectramorph_hyperbench_pipeline.py` (TensorFlow)
- `examples/baselines/sssr_hyperbench_pipeline.py` (TensorFlow)
- `examples/baselines/c2ff_hyperbench_pipeline.py` (PyTorch)
- `examples/baselines/miae_hyperbench_pipeline.py` (PyTorch)
- `examples/baselines/sdp_hyperbench_pipeline.py` (PyTorch)

---

## Step 1: Implement `run_pipeline(...)`

Most research methods work cleanest with `input_backend="numpy"` and
`add_batch_dim=False`, converting inputs inside `run_pipeline` to whatever device,
layout, or training loop the method requires:

```python
import gc
import time
import numpy as np
import torch
import torch.nn.functional as F


def blur_and_downsample_torch(x_bchw: torch.Tensor, psf_2d: np.ndarray, ratio: int, metadata: dict) -> torch.Tensor:
    """Exact differentiable PyTorch match for HyperBench v0.2 downsample_mode='system'."""
    # Flip 2D kernel so cross-correlation (F.conv2d) equals true mathematical convolution
    k = torch.as_tensor(psf_2d[::-1, ::-1].copy(), dtype=x_bchw.dtype, device=x_bchw.device)
    kh, kw = k.shape
    pad_top, pad_left = kh // 2, kw // 2
    pad_bottom, pad_right = kh - 1 - pad_top, kw - 1 - pad_left

    mode = str((metadata or {}).get("downsample_mode", "system")).lower()
    offset = int((metadata or {}).get("sampling_offset", ratio // 2 if mode == "system" else 0))

    b, c, h, w = x_bchw.shape
    if mode == "system":
        x_pad = F.pad(x_bchw, (pad_left, pad_right, pad_top, pad_bottom), mode="reflect")
    else:
        x_pad = F.pad(x_bchw, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0)

    # Batched single-group 2D convolution over all channels simultaneously
    weight = k.view(1, 1, kh, kw)
    blurred = F.conv2d(x_pad.reshape(b * c, 1, x_pad.shape[2], x_pad.shape[3]), weight).reshape(b, c, h, w)
    out_h, out_w = h // ratio, w // ratio
    return blurred[:, :, offset : offset + out_h * ratio : ratio, offset : offset + out_w * ratio : ratio]


def run_pipeline(HR_MSI, LR_HSI, srf, psf=None, metadata=None):
    metadata = metadata or {}
    ratio = int(metadata.get("downsample_ratio", HR_MSI.shape[0] // LR_HSI.shape[0]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Clean GPU state before measuring per-case peak VRAM
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    # ... run your model training / optimization on device ...
    # Use `psf` (which is system_psf by default) and `blur_and_downsample_torch`
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    # ... run final forward pass -> prediction_hwc (H, W, B) float32 NumPy ...
    prediction_hwc = np.repeat(np.repeat(LR_HSI, ratio, axis=0), ratio, axis=1)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inf_sec = time.perf_counter() - t1

    peak_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0**2)
        if device.type == "cuda"
        else float("nan")
    )

    stats = {
        "framework": "pytorch",
        "training_time_sec": float(train_sec),
        "inference_time_sec": float(inf_sec),
        "gpu_peak_memory_mb": float(peak_mb),
    }
    return prediction_hwc.astype(np.float32), stats
```

---

## Step 2: Run via Python API or CLI

### Python API

```python
from hyperbench import PipelineAdapter, load_benchmark_config, run_benchmark

adapter = PipelineAdapter(
    pipeline=run_pipeline,
    name="MyPhysicsHSR",
    input_backend="numpy",
    output_backend="numpy",
    add_batch_dim=False,
    device="auto",
)

config = load_benchmark_config("cli/configs/config_explicit_degradation_specs.yaml")
results = run_benchmark(adapter, config)
```

### Command-Line Interface

```bash
hyperbench run \
  --config cli/configs/config_explicit_degradation_specs.yaml \
  --pipeline-module path/to/my_model_pipeline.py \
  --method-name MyPhysicsHSR \
  --input-backend numpy \
  --output-backend numpy
```

---

## Best Practices & Common Pitfalls

1. **Match the Exact Spatial Forward Operator:**
   In v0.2 (`downsample_mode="system"`), `psf` is already the composed system PSF
   $K = P_{\text{optics}} \circledast B_r$, convolution uses symmetric reflection
   padding, and subsampling starts at `offset = metadata["sampling_offset"]` (`r // 2`).
   Always flip the kernel (`psf[::-1, ::-1]`) when calling `torch.nn.functional.conv2d`
   or `tf.nn.conv2d` (which compute cross-correlation, not convolution) so asymmetric
   PSFs such as `gabor` align identically.
2. **Synchronize GPU Timers & Reset Peak VRAM Per Case:**
   Call `torch.cuda.synchronize()` before stopping timers and `reset_peak_memory_stats()`
   (or `tf.config.experimental.reset_memory_stats("GPU:0")`) before every case so
   timings and peak VRAM measurements are strictly per-case.
3. **Never Leak Ground Truth:**
   `run_pipeline` intentionally does not receive `gt_hsi`. Keep early stopping,
   hyperparameter selection, and endmember estimation strictly unsupervised (or fixed
   by `metadata["scene_name"]`, `downsample_ratio`, and `msi_band_count`).
4. **Return Unclipped Predictions & Let HyperBench Log Clipping:**
   Let HyperBench perform optional `[0, 1]` clipping (`clip_prediction_to_unit_interval: true`)
   so `prediction_clipped_fraction` faithfully reports out-of-range excursions.
