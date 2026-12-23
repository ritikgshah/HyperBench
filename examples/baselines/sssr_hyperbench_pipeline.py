# Author: Ritik Shah

"""
SSSR (Self-Supervised Spectral-Spatial Super-Resolution) + HyperBench v0.2 pipeline.

Reference:
    A. Rajaei, M. Dalla Mura, et al.,
    "Hyperspectral and multispectral image fusion using a fast self-supervised spectral super-resolution approach,"
    Scientific Reports, vol. 14, 2024.

Matches the official `rajaei-arash/SSSR-HSI-MSI-Fusion` architecture and training regime:
1. 3-layer `Dense` + channel-wise `PReLU(alpha_0=0.25)` MLP (`int(C_hsi / 3)` ->
   `int(2 * C_hsi / 3)` -> `C_hsi`), `Adam(lr=1e-3)`, `MSE` loss, trained with
   shuffled mini-batches of `batch_size=32` for `epochs=500` inside a single
   `@tf.function`-compiled epoch loop.
2. Matches HyperBench v0.2 `downsample_mode="system"` using symmetric-padded
   convolution with `inputs.psf` + `sampling_offset` subsampling (or zero-padded
   convolution + `ceil(scale / 2)` subsampling in legacy `downsample_mode="area"`).
3. Profiles full-image FLOPs on `[mrdatainput]` (with an exact analytical fallback
   + separate `flops_per_pixel`), tracks true peak GPU memory (`gpu_peak_memory_mb`),
   synchronizes GPU inference timing, and clears the TF session cleanly after each case.
"""

from __future__ import annotations

import gc
import io as iot
from pathlib import Path
import sys
import time
from typing import Any, Optional

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.layers import Layer
from tensorflow.python.framework.convert_to_constants import (
    convert_variables_to_constants_v2,
)
from tqdm import tqdm

from hyperbench import (
    BenchmarkConfig,
    DegradationSpec,
    PipelineAdapter,
    load_benchmark_config,
    run_benchmark,
)
from hyperbench.degradations.spatial import apply_psf


def _enable_tf_memory_growth() -> None:
    try:
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass


_enable_tf_memory_growth()


def reset_gpu_peak_memory() -> None:
    try:
        if tf.config.list_physical_devices("GPU"):
            tf.config.experimental.reset_memory_stats("GPU:0")
    except Exception:
        pass


def get_gpu_peak_memory_mb() -> float:
    try:
        if tf.config.list_physical_devices("GPU"):
            mem_info = tf.config.experimental.get_memory_info("GPU:0")
            return float(mem_info["peak"]) / (1024.0**2)
    except Exception:
        pass
    return float("nan")


class PReLU(Layer):
    """Channel-wise PReLU matching the original SSSR implementation (`alpha_0 = 0.25`)."""

    def __init__(self, alpha_initializer=tf.constant_initializer(0.25), **kwargs):
        super().__init__(**kwargs)
        self.alpha_initializer = tf.keras.initializers.get(alpha_initializer)

    def build(self, input_shape):
        self.alpha = self.add_weight(
            shape=(int(input_shape[-1]),),
            initializer=self.alpha_initializer,
            name="alpha",
            dtype=tf.float32,
        )
        super().build(input_shape)

    def call(self, inputs):
        return tf.maximum(0.0, inputs) + self.alpha * tf.minimum(0.0, inputs)


def prepare_hsi_msi_data(
    HR_MSI: np.ndarray,
    LR_HSI: np.ndarray,
    psf: np.ndarray,
    scale: int,
    *,
    downsample_mode: str = "system",
    sampling_offset: Optional[int] = None,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Blur and subsample `HR_MSI` onto the `LR_HSI` pixel grid and flatten row-major."""
    hr_msi = np.asarray(HR_MSI, dtype=np.float32)
    lr_hsi = np.asarray(LR_HSI, dtype=np.float32)
    psf_arr = np.asarray(psf, dtype=np.float32)

    H_hr, W_hr, C_msi = hr_msi.shape
    H_lr, W_lr, C_hsi = lr_hsi.shape
    mode = str(downsample_mode).strip().lower()

    if mode == "area":
        blurred = apply_psf(hr_msi, psf_arr, boundary="fill")
        off = int(np.ceil(scale / 2.0))
        row_idx = np.arange(off, H_hr, scale, dtype=np.int32)[:H_lr]
        col_idx = np.arange(off, W_hr, scale, dtype=np.int32)[:W_lr]
    else:
        blurred = apply_psf(hr_msi, psf_arr, boundary="symm")
        off = int(sampling_offset) if sampling_offset is not None else (scale // 2)
        row_idx = np.arange(off, off + H_lr * scale, scale, dtype=np.int32)
        col_idx = np.arange(off, off + W_lr * scale, scale, dtype=np.int32)

    temp_ds = blurred[np.ix_(row_idx, col_idx, np.arange(C_msi))]
    mrdata = np.ascontiguousarray(temp_ds.reshape(-1, C_msi), dtype=np.float32)
    lrdata = np.ascontiguousarray(lr_hsi.reshape(-1, C_hsi), dtype=np.float32)

    return tf.constant(mrdata, dtype=tf.float32), tf.constant(lrdata, dtype=tf.float32)


def build_sssr_model(c_msi: int, c_hsi: int) -> tf.keras.Model:
    h1 = max(1, int(c_hsi / 3))
    h2 = max(1, int(2 * c_hsi / 3))
    msi_input = tf.keras.Input(shape=(int(c_msi),), name="msi_input")
    x = layers.Dense(units=h1, activation=PReLU())(msi_input)
    x = layers.Dense(units=h2, activation=PReLU())(x)
    hsi_output = layers.Dense(units=int(c_hsi), activation=PReLU(), name="hsi_output")(x)
    return tf.keras.Model(inputs=[msi_input], outputs=[hsi_output])


def _analytical_sssr_flops(c_msi: int, c_hsi: int, num_pixels: int) -> int:
    """Analytical float operations matching TF v1 profiler (2*M*N + bias + PReLU ops)."""
    h1 = max(1, int(c_hsi / 3))
    h2 = max(1, int(2 * c_hsi / 3))
    h3 = int(c_hsi)
    # MatMul (2*in*out) + BiasAdd (out) + PReLU (~4*out)
    ops_per_pixel = (
        (2 * c_msi * h1 + 5 * h1)
        + (2 * h1 * h2 + 5 * h2)
        + (2 * h2 * h3 + 5 * h3)
    )
    return int(num_pixels * ops_per_pixel)


def train_hsi_msi_model(
    mrdata: tf.Tensor,
    lrdata: tf.Tensor,
    *,
    epochs: int = 500,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    show_progress: bool = False,
) -> tf.keras.Model:
    n_samples = int(mrdata.shape[0])
    c_msi = int(mrdata.shape[1])
    c_hsi = int(lrdata.shape[1])

    model = build_sssr_model(c_msi=c_msi, c_hsi=c_hsi)
    _ = model(mrdata[:1])

    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    eff_bs = (
        max(1, min(int(batch_size), n_samples))
        if (batch_size and int(batch_size) > 0)
        else max(1, n_samples)
    )
    n_steps = max(1, (n_samples + eff_bs - 1) // eff_bs)

    @tf.function
    def train_epoch(x_all, y_all):
        perm = tf.random.shuffle(tf.range(n_samples, dtype=tf.int32))
        x_shuf = tf.gather(x_all, perm)
        y_shuf = tf.gather(y_all, perm)
        epoch_loss = tf.constant(0.0, dtype=tf.float32)
        for step in tf.range(n_steps):
            start = step * eff_bs
            end = tf.minimum(start + eff_bs, n_samples)
            xb = x_shuf[start:end]
            yb = y_shuf[start:end]
            with tf.GradientTape() as tape:
                preds = model(xb, training=True)
                loss = tf.reduce_mean(tf.square(yb - preds))
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            epoch_loss += loss
        return epoch_loss / float(n_steps)

    iterator = range(int(epochs))
    pbar = tqdm(iterator, desc="SSSR Training") if show_progress else iterator

    last_loss = None
    for epoch_idx in pbar:
        last_loss = train_epoch(mrdata, lrdata)
        if show_progress and (epoch_idx % 50 == 0 or epoch_idx == epochs - 1):
            pbar.set_postfix(loss=f"{float(last_loss.numpy()):.6f}")

    if last_loss is not None:
        _ = float(last_loss.numpy())

    return model


def infer_and_profile_sssr(
    model: tf.keras.Model,
    mrdatainput: tf.Tensor,
    *,
    c_msi: int,
    c_hsi: int,
):
    """Profile full-image FLOPs, parameter count, peak GPU VRAM, and inference time."""
    num_pixels = int(mrdatainput.shape[0])
    spec = tf.TensorSpec(shape=mrdatainput.shape, dtype=mrdatainput.dtype)

    @tf.function
    def model_fn(msi_flat):
        return model(msi_flat, training=False)

    concrete_func = model_fn.get_concrete_function(spec)

    flops = float("nan")
    original_stdout = sys.stdout
    try:
        frozen_func = convert_variables_to_constants_v2(concrete_func)
        graph_def = frozen_func.graph.as_graph_def()
        sys.stdout = iot.StringIO()
        with tf.Graph().as_default() as graph:
            tf.compat.v1.import_graph_def(graph_def, name="")
            run_meta = tf.compat.v1.RunMetadata()
            opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
            opts["output"] = "none"
            prof = tf.compat.v1.profiler.profile(
                graph=graph,
                run_meta=run_meta,
                options=opts,
            )
            if prof is not None and prof.total_float_ops > 0:
                flops = int(prof.total_float_ops)
    except Exception:
        flops = float("nan")
    finally:
        sys.stdout = original_stdout

    if not np.isfinite(flops) or flops <= 0:
        flops = _analytical_sssr_flops(c_msi=c_msi, c_hsi=c_hsi, num_pixels=num_pixels)

    num_params = int(np.sum([np.prod(v.shape) for v in model.trainable_variables]))

    # Warm-up graph once before timing
    _ = concrete_func(mrdatainput).numpy()

    t_inf_start = time.perf_counter()
    pred_tf = concrete_func(mrdatainput)
    pred_np = pred_tf.numpy()  # Synchronize GPU before stopping timer
    inference_time = time.perf_counter() - t_inf_start

    peak_mem_mb = get_gpu_peak_memory_mb()
    return pred_np, num_params, int(flops), peak_mem_mb, inference_time


def run_pipeline(
    HR_MSI: np.ndarray,
    LR_HSI: np.ndarray,
    srf: Optional[np.ndarray] = None,
    psf: Optional[np.ndarray] = None,
    metadata: Optional[dict] = None,
    *,
    epochs: int = 500,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    show_progress: bool = False,
):
    """HyperBench-facing SSSR reconstruction pipeline."""
    _ = srf
    meta = metadata or {}
    if psf is None:
        raise ValueError("SSSR requires a 2D PSF array (`inputs.psf`), got None.")

    reset_gpu_peak_memory()

    hr_msi = np.asarray(HR_MSI, dtype=np.float32)
    lr_hsi = np.asarray(LR_HSI, dtype=np.float32)
    H, W, C_msi = hr_msi.shape
    h_lr, _, C_hsi = lr_hsi.shape

    scale = int(meta.get("downsample_ratio", max(1, H // max(1, h_lr))))
    downsample_mode = str(meta.get("downsample_mode", "system")).strip().lower()
    sampling_offset = int(meta.get("sampling_offset", scale // 2 if downsample_mode == "system" else 0))

    t_train_start = time.perf_counter()
    mrdata, lrdata = prepare_hsi_msi_data(
        HR_MSI=hr_msi,
        LR_HSI=lr_hsi,
        psf=psf,
        scale=scale,
        downsample_mode=downsample_mode,
        sampling_offset=sampling_offset,
    )
    trained_model = train_hsi_msi_model(
        mrdata,
        lrdata,
        epochs=int(epochs),
        batch_size=int(batch_size),
        learning_rate=float(learning_rate),
        show_progress=show_progress,
    )
    training_time = time.perf_counter() - t_train_start

    mrdatainput = tf.constant(
        np.ascontiguousarray(hr_msi.reshape(-1, C_msi), dtype=np.float32),
        dtype=tf.float32,
    )
    impred, num_params, flops, peak_mem_mb, inference_time = infer_and_profile_sssr(
        trained_model,
        mrdatainput,
        c_msi=C_msi,
        c_hsi=C_hsi,
    )

    SR_image = np.clip(impred.reshape(H, W, C_hsi), 0.0, 1.0).astype(np.float32)
    num_pixels = max(1, H * W)

    stats: dict[str, Any] = {
        "framework": "tensorflow",
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "training_time_sec": float(training_time),
        "inference_time_sec": float(inference_time),
        "num_parameters": int(num_params),
        "flops": int(flops),
        "flops_per_pixel": float(flops) / float(num_pixels),
        "gpu_memory_mb": float(peak_mem_mb),
        "gpu_peak_memory_mb": float(peak_mem_mb),
    }

    del trained_model, mrdata, lrdata, mrdatainput
    tf.keras.backend.clear_session()
    gc.collect()

    return SR_image, stats


class SSSRPipeline:
    """HyperBench PipelineAdapter wrapper for SSSR."""

    def __init__(self, **kwargs: Any):
        self.kwargs = kwargs

    def run_pipeline(self, HR_MSI, LR_HSI, srf, psf=None, metadata=None):
        return run_pipeline(
            HR_MSI,
            LR_HSI,
            srf=srf,
            psf=psf,
            metadata=metadata,
            **self.kwargs,
        )


def _normalize_config(cfg):
    if isinstance(cfg, BenchmarkConfig):
        return cfg
    data = dict(cfg)
    method_name = data.pop("method_name", "SSSR")
    if "degradation_specs" in data and data["degradation_specs"] is not None:
        data["degradation_specs"] = [
            DegradationSpec(**spec) for spec in data["degradation_specs"]
        ]
    config = BenchmarkConfig(**data)
    setattr(config, "_method_name", method_name)
    return config


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python sssr_hyperbench_pipeline.py <config.yaml|json>")
        sys.exit(1)

    config = _normalize_config(load_benchmark_config(Path(sys.argv[1])))
    method_name = getattr(config, "_method_name", "SSSR")
    adapter = PipelineAdapter(
        pipeline=SSSRPipeline(),
        name=method_name,
        input_backend="numpy",
        output_backend="numpy",
        add_batch_dim=False,
        device="auto",
    )
    results = run_benchmark(adapter, config)
    print(f"\nCompleted {len(results.rows)} SSSR cases.")


if __name__ == "__main__":
    main()
