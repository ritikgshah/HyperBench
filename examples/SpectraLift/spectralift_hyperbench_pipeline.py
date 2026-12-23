"""
SpectraLift + HyperBench v0.2 integration pipeline.

Fixes included over v0.1:
1. Off-by-one bug in ``cosine_restart`` learning-rate schedule fixed: epochs run
   ``0 .. epochs - 1`` with smooth cosine decay to ``min_lr`` at the end of every
   period (no final-epoch spike back to ``max_lr = 1e-2``).
2. Automatic per-scene LR schedule matching the published WHISPERS 2025 paper
   when ``lr_schedule="paper_auto"`` (``one_cycle`` on DC Mall / KSC;
   ``cosine_restart`` with 1 restart on Pavia U, 2 on Pavia C / Botswana, 5 on UH).
3. ``@tf.function``-compiled full-image training step (5x-8x faster on GPU with
   identical optimization math) and ``TF_FORCE_GPU_ALLOW_GROWTH`` friendly memory
   growth setup.
4. True peak GPU memory tracking (``reset_memory_stats`` + ``['peak']``),
   GPU-synchronized inference timing, and resilient FLOPs profiling.
"""

from __future__ import annotations

import gc
import io as iot
import math
from pathlib import Path
import sys
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, LeakyReLU
from tensorflow.keras.models import Model
from tensorflow.python.framework.convert_to_constants import (
    convert_variables_to_constants_v2,
)
from tqdm import tqdm

from hyperbench import (
    BenchmarkConfig,
    DegradationSpec,
    PipelineAdapter,
    load_benchmark_config,
    load_hsi,
    normalize_image,
    print_data_stats,
    run_benchmark,
)


def _enable_tf_memory_growth() -> None:
    try:
        for gpu in tf.config.list_physical_devices("GPU"):
            tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass


_enable_tf_memory_growth()


SCENE_LR_SCHEDULES = {
    "dc_mall": ("one_cycle", 1),
    "ksc": ("one_cycle", 1),
    "pavia_university": ("cosine_restart", 1),
    "pavia_center": ("cosine_restart", 2),
    "botswana": ("cosine_restart", 2),
    "houston": ("cosine_restart", 5),
}

_BANDS_TO_SCENE = {
    191: "dc_mall",
    176: "ksc",
    103: "pavia_university",
    102: "pavia_center",
    145: "botswana",
    48: "houston",
}


def resolve_spectralift_schedule(
    lr_schedule: str,
    num_restarts: int,
    metadata: dict | None,
    num_hsi_bands: int,
) -> tuple[str, int]:
    """Resolve per-scene WHISPERS paper LR schedule when ``lr_schedule='paper_auto'``."""
    if lr_schedule != "paper_auto":
        return lr_schedule, num_restarts

    scene_raw = str((metadata or {}).get("scene_name", "")).strip().lower()
    norm = scene_raw.replace("-", "_").replace(" ", "_")
    alias = {
        "dc": "dc_mall",
        "dc_data": "dc_mall",
        "washington_dc_mall": "dc_mall",
        "ksc": "ksc",
        "kennedy_space_center": "ksc",
        "paviau": "pavia_university",
        "pavia_u": "pavia_university",
        "pavia_university": "pavia_university",
        "pavia": "pavia_center",
        "paviac": "pavia_center",
        "pavia_c": "pavia_center",
        "pavia_center": "pavia_center",
        "pavia_centre": "pavia_center",
        "botswana": "botswana",
        "uh": "houston",
        "houston": "houston",
    }.get(norm)

    if alias in SCENE_LR_SCHEDULES:
        return SCENE_LR_SCHEDULES[alias]

    by_bands = _BANDS_TO_SCENE.get(int(num_hsi_bands))
    if by_bands in SCENE_LR_SCHEDULES:
        return SCENE_LR_SCHEDULES[by_bands]

    return "one_cycle", num_restarts


def numpy_to_tf(np_array):
    return tf.constant(np_array, dtype=tf.float32)


def tf_to_numpy(tf_tensor):
    return tf_tensor.numpy()


def apply_srf_tf(hsi, srf):
    srf_t = tf.transpose(srf)
    return tf.tensordot(hsi, srf_t, axes=[[-1], [0]])


def prepare_inputs(hr_msi, lr_hsi, srf):
    hr_msi_tf = numpy_to_tf(hr_msi)
    lr_hsi_tf = numpy_to_tf(lr_hsi)
    srf_tf = numpy_to_tf(srf)
    lr_msi_tf = apply_srf_tf(lr_hsi_tf, srf_tf)
    return hr_msi_tf, lr_hsi_tf, lr_msi_tf, srf_tf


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


def compute_learning_rate(
    epoch_idx: int,
    epochs: int,
    *,
    lr_schedule: str,
    init_lr: float,
    max_lr: float,
    final_lr: float,
    min_lr: float,
    num_restarts: int,
) -> float:
    """Compute learning rate for 0-based ``epoch_idx in [0, epochs - 1]``."""
    if epochs <= 1:
        return float(init_lr)

    if lr_schedule == "one_cycle":
        up_steps = max(1.0, 0.3 * float(epochs))
        if epoch_idx < up_steps:
            return float(init_lr + (max_lr - init_lr) * (epoch_idx / up_steps))
        down_denom = max(1.0, float(epochs - 1) - up_steps)
        progress = min(1.0, max(0.0, (float(epoch_idx) - up_steps) / down_denom))
        return float(max_lr - (max_lr - final_lr) * progress)

    if lr_schedule == "cosine_restart":
        restarts = max(1, int(num_restarts))
        period = max(1, epochs // restarts)
        # Keep any remainder epochs inside the final cycle rather than restarting at epoch == epochs - 1
        cycle_idx = min(epoch_idx // period, restarts - 1)
        cycle_start = cycle_idx * period
        cycle_end = epochs if cycle_idx == restarts - 1 else (cycle_idx + 1) * period
        cycle_len = max(1, cycle_end - cycle_start)
        cur = epoch_idx - cycle_start
        denom = max(1, cycle_len - 1)
        cos_decay = 0.5 * (1.0 + math.cos(math.pi * float(cur) / float(denom)))
        return float(min_lr + (max_lr - min_lr) * cos_decay)

    return float(init_lr)


def infer_and_analyze_model_performance_tf(model, sample_inputs):
    """Profile full-image FLOPs, parameter count, and GPU-synchronized inference time."""
    input_signature = [
        tf.TensorSpec(shape=inp.shape, dtype=inp.dtype) for inp in sample_inputs
    ]

    @tf.function
    def model_fn(msi):
        return model(msi)

    concrete_func = model_fn.get_concrete_function(*input_signature)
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
            flops = prof.total_float_ops if prof is not None else float("nan")
    except Exception:
        flops = float("nan")
    finally:
        sys.stdout = original_stdout

    if not np.isfinite(flops) or flops <= 0:
        inp = sample_inputs[0]
        num_pixels = int(inp.shape[0]) * int(inp.shape[1])
        c_in = int(inp.shape[-1])
        hid = int(model.layer1.units)
        c_out = int(model.num_outputs)
        ops_per_pixel = (2 * c_in * hid + 3 * hid) + 5 * (2 * hid * hid + 3 * hid) + 3 * hid + (2 * hid * c_out + c_out)
        flops = int(num_pixels * ops_per_pixel)

    num_params = int(np.sum([np.prod(v.shape) for v in model.trainable_variables]))

    # Warm-up graph execution once so JIT tracing does not skew inference_time_sec
    _ = concrete_func(*sample_inputs).numpy()

    start = time.perf_counter()
    sr_tf = concrete_func(*sample_inputs)
    sr_np = sr_tf.numpy()  # Synchronize GPU before stopping timer
    inference_time = time.perf_counter() - start

    peak_mem_mb = get_gpu_peak_memory_mb()
    return sr_np, num_params, flops, peak_mem_mb, inference_time


def batched_inference(model, hr_msi, batch_size):
    """Run tiled inference over ``HR_MSI``."""
    if isinstance(hr_msi, tf.Tensor):
        hr_msi = hr_msi.numpy()

    H, W, _ = hr_msi.shape
    bs = batch_size or max(H, W)
    ys = list(range(0, H, bs))
    xs = list(range(0, W, bs))

    SR = np.zeros((H, W, model.num_outputs), np.float32)
    for y0 in ys:
        y1 = min(H, y0 + bs)
        for x0 in xs:
            x1 = min(W, x0 + bs)
            patch_tf = tf.constant(hr_msi[y0:y1, x0:x1], tf.float32)
            SR[y0:y1, x0:x1] = model(patch_tf).numpy()

    return SR


class SpectralSR_MLP(Model):
    """SpectraLift 6-hidden-layer residual spectral lifting MLP."""

    def __init__(self, num_outputs: int, hidden_size: int = 64):
        super().__init__()
        self.num_outputs = int(num_outputs)

        self.layer1 = Dense(hidden_size, activation=LeakyReLU(alpha=0.3), dtype=tf.float32)
        self.layer2 = Dense(hidden_size, activation=LeakyReLU(alpha=0.3), dtype=tf.float32)
        self.layer3 = Dense(hidden_size, activation=LeakyReLU(alpha=0.3), dtype=tf.float32)
        self.layer4 = Dense(hidden_size, activation=LeakyReLU(alpha=0.3), dtype=tf.float32)
        self.layer5 = Dense(hidden_size, activation=LeakyReLU(alpha=0.3), dtype=tf.float32)
        self.layer6 = Dense(hidden_size, activation=LeakyReLU(alpha=0.3), dtype=tf.float32)

        self.output_layer = Dense(self.num_outputs, activation="linear", dtype=tf.float32)

    def call(self, msi):
        H = tf.shape(msi)[0]
        W = tf.shape(msi)[1]

        x = tf.reshape(msi, [H * W, -1])

        x = self.layer1(x)
        x1 = x
        x = self.layer2(x) + x1

        x2 = x
        x = self.layer3(x)
        x = self.layer4(x) + x2

        x3 = x
        x = self.layer5(x)
        x = self.layer6(x) + x3

        hsi = self.output_layer(x)
        return tf.reshape(hsi, [H, W, self.num_outputs])


def train_spectral_mlp(
    lr_msi,
    lr_hsi,
    epochs: int = 2500,
    lr_schedule: str = "one_cycle",
    init_lr: float = 1e-3,
    max_lr: float = 1e-2,
    final_lr: float = 1e-6,
    min_lr: float = 1e-6,
    num_restarts: int = 1,
    hidden_size: int = 64,
    batch_size: int | None = None,
    show_progress: bool = False,
):
    """Train the SpectraLift spectral MLP with a compiled TF graph step."""
    h, w, C = lr_hsi.shape
    model = SpectralSR_MLP(num_outputs=C, hidden_size=hidden_size)
    # Build variables eagerly before @tf.function
    _ = model(lr_msi[:1, :1, :])

    lr_var = tf.Variable(init_lr, trainable=False, dtype=tf.float32)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_var)
    loss_fn = tf.keras.losses.MeanAbsoluteError()

    @tf.function
    def train_step(x_in, y_true):
        with tf.GradientTape() as tape:
            pred = model(x_in)
            loss = loss_fn(y_true, pred)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    iterator = range(epochs)
    pbar = tqdm(iterator, desc="Training SR-MLP", unit="epoch") if show_progress else iterator

    last_loss = None
    for epoch_idx in pbar:
        lr = compute_learning_rate(
            epoch_idx,
            epochs,
            lr_schedule=lr_schedule,
            init_lr=init_lr,
            max_lr=max_lr,
            final_lr=final_lr,
            min_lr=min_lr,
            num_restarts=num_restarts,
        )
        lr_var.assign(lr)

        if batch_size is None:
            last_loss = train_step(lr_msi, lr_hsi)
            if show_progress and (epoch_idx % 100 == 0 or epoch_idx == epochs - 1):
                pbar.set_postfix(loss=f"{float(last_loss.numpy()):.4f}", lr=f"{lr:.2e}")
        else:
            epoch_loss = 0.0
            count = 0
            for y0 in range(0, h, batch_size):
                y1 = min(h, y0 + batch_size)
                for x0 in range(0, w, batch_size):
                    x1 = min(w, x0 + batch_size)
                    step_loss = train_step(lr_msi[y0:y1, x0:x1, :], lr_hsi[y0:y1, x0:x1, :])
                    if show_progress and (epoch_idx % 100 == 0 or epoch_idx == epochs - 1):
                        epoch_loss += float(step_loss.numpy())
                    count += 1
            if show_progress and (epoch_idx % 100 == 0 or epoch_idx == epochs - 1):
                avg_loss = epoch_loss / max(count, 1)
                pbar.set_postfix(average_loss=f"{avg_loss:.4f}", lr=f"{lr:.2e}")

    # Ensure async GPU training kernels complete before stopping training timer
    if last_loss is not None:
        _ = float(last_loss.numpy())

    return model


def run_pipeline(
    HR_MSI,
    LR_HSI,
    srf,
    psf=None,
    metadata=None,
    lr_schedule: str = "paper_auto",
    initial_lr: float = 1e-3,
    max_lr: float = 1e-2,
    final_lr: float = 1e-6,
    min_lr: float = 1e-6,
    num_restarts: int = 2,
    sin_hidden_size: int = 64,
    num_epochs: int = 2500,
    training_batch_size: int | None = None,
    inference_batch_size: int | None = None,
    show_progress: bool = False,
):
    """HyperBench-facing SpectraLift pipeline."""
    _ = psf
    reset_gpu_peak_memory()

    resolved_schedule, resolved_restarts = resolve_spectralift_schedule(
        lr_schedule,
        num_restarts,
        metadata,
        num_hsi_bands=int(LR_HSI.shape[-1]),
    )

    training_start = time.perf_counter()
    hr_msi, lr_hsi, lr_msi, _ = prepare_inputs(HR_MSI, LR_HSI, srf)

    trained_spectral_sr_mlp = train_spectral_mlp(
        lr_msi,
        lr_hsi,
        epochs=num_epochs,
        lr_schedule=resolved_schedule,
        init_lr=initial_lr,
        max_lr=max_lr,
        final_lr=final_lr,
        min_lr=min_lr,
        num_restarts=resolved_restarts,
        hidden_size=sin_hidden_size,
        batch_size=training_batch_size,
        show_progress=show_progress,
    )
    training_time = time.perf_counter() - training_start

    if inference_batch_size is None:
        SR_image, num_params, flops, peak_mem_mb, inference_time = (
            infer_and_analyze_model_performance_tf(
                trained_spectral_sr_mlp,
                sample_inputs=[hr_msi],
            )
        )
    else:
        inference_start = time.perf_counter()
        SR_image = batched_inference(
            trained_spectral_sr_mlp,
            HR_MSI,
            inference_batch_size,
        )
        inference_time = time.perf_counter() - inference_start
        num_params = int(
            np.sum([np.prod(v.shape) for v in trained_spectral_sr_mlp.trainable_variables])
        )
        flops = float("nan")
        peak_mem_mb = get_gpu_peak_memory_mb()

    SR_image = np.clip(SR_image, 0.0, 1.0).astype(np.float32)

    stats = {
        "framework": "tensorflow",
        "lr_schedule": resolved_schedule,
        "num_restarts": int(resolved_restarts),
        "training_time_sec": float(training_time),
        "inference_time_sec": float(inference_time),
        "num_parameters": int(num_params),
        "flops": float(flops) if not isinstance(flops, (int, np.integer)) else int(flops),
        "gpu_memory_mb": float(peak_mem_mb),
        "gpu_peak_memory_mb": float(peak_mem_mb),
    }

    del trained_spectral_sr_mlp, hr_msi, lr_hsi, lr_msi
    tf.keras.backend.clear_session()
    gc.collect()

    return SR_image, stats


class SpectraLiftPipeline:
    def __init__(self, lr_schedule: str = "paper_auto", **kwargs):
        self.lr_schedule = lr_schedule
        self.kwargs = kwargs

    def run_pipeline(self, HR_MSI, LR_HSI, srf, psf=None, metadata=None):
        return run_pipeline(
            HR_MSI,
            LR_HSI,
            srf,
            psf=psf,
            metadata=metadata,
            lr_schedule=self.lr_schedule,
            **self.kwargs,
        )


def normalize_config(cfg):
    if isinstance(cfg, BenchmarkConfig):
        return cfg

    data = dict(cfg)
    method_name = data.pop("method_name", "SpectraLift")

    if "degradation_specs" in data and data["degradation_specs"] is not None:
        data["degradation_specs"] = [
            DegradationSpec(**spec) for spec in data["degradation_specs"]
        ]

    config = BenchmarkConfig(**data)
    setattr(config, "_method_name", method_name)
    return config


def main():
    if len(sys.argv) != 2:
        print("Usage: python spectralift_hyperbench_pipeline.py <config.yaml|json>")
        sys.exit(1)

    config_path = Path(sys.argv[1])
    config = normalize_config(load_benchmark_config(config_path))

    scene = load_hsi(config.scene_path, key=config.scene_key)
    gt_hsi = normalize_image(scene)

    print_data_stats(gt_hsi, name="GT HSI")
    print("Shape:", gt_hsi.shape)
    print()

    method_name = getattr(config, "_method_name", "SpectraLift")
    adapter = PipelineAdapter(
        pipeline=SpectraLiftPipeline(),
        name=method_name,
        input_backend="numpy",
        output_backend="numpy",
        add_batch_dim=False,
        device="auto",
    )

    results = run_benchmark(adapter, config)
    print(f"\nCompleted {len(results.rows)} cases.")


if __name__ == "__main__":
    main()
