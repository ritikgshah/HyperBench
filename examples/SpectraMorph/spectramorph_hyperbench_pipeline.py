"""
SpectraMorph + HyperBench v0.2 integration pipeline.

Preserves the exact published SpectraMorph (IEEE ICASSP 2026) algorithm,
per-scene endmember counts ``K`` ({DC Mall: 7, KSC: 13, Pavia U: 9, Pavia C: 9,
Botswana: 14, Houston: 20}), and per-``(scene, r, c)`` one-cycle learning rates
while fixing the v0.1 integration bugs:
1. Fixes ``NameError: downsample_image`` when ``spec_prior=True`` (and safely
   guards small spatial dimensions).
2. Fixes horizontal spatial drift in Coarse Spectral Prior (CSP) coordinate
   mapping by computing independent vertical and horizontal scale ratios.
3. Fixes ``UnboundLocalError`` when ``inference_batch_size`` is set, wraps the
   TF v1 FLOPs profiler in ``try/except/finally``, synchronizes GPU timers,
   compiles the training step with ``@tf.function``, and reports true peak GPU
   memory (``gpu_peak_memory_mb``).
"""

from __future__ import annotations

import gc
import io as iot
import math
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import NMF
import tensorflow as tf
from tensorflow.keras.layers import Dense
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


SCENE_PAPER_ENDMEMBERS = {
    "dc_mall": 7,
    "ksc": 13,
    "pavia_university": 9,
    "pavia_center": 9,
    "botswana": 14,
    "houston": 20,
}

_BANDS_TO_SCENE = {
    191: "dc_mall",
    176: "ksc",
    103: "pavia_university",
    102: "pavia_center",
    145: "botswana",
    48: "houston",
}


def _resolve_canonical_scene(metadata: dict | None, num_hsi_bands: int) -> str | None:
    scene_raw = str((metadata or {}).get("scene_name", "")).strip().lower()
    norm = scene_raw.replace("-", "_").replace(" ", "_")
    alias = {
        "dc": "dc_mall",
        "dc_data": "dc_mall",
        "dc_mall": "dc_mall",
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
    if alias is not None:
        return alias
    return _BANDS_TO_SCENE.get(int(num_hsi_bands))


def resolve_paper_endmembers(
    num_endmembers: int | str | None,
    metadata: dict | None,
    num_hsi_bands: int,
) -> int:
    """Resolve the ICASSP repo's per-scene endmember count ``K`` when ``'paper_auto'``."""
    if isinstance(num_endmembers, int) and num_endmembers > 0:
        return int(num_endmembers)

    scene = _resolve_canonical_scene(metadata, num_hsi_bands)
    if scene in SCENE_PAPER_ENDMEMBERS:
        return SCENE_PAPER_ENDMEMBERS[scene]
    return 7


def resolve_spectramorph_lrs(
    *,
    init_lr: float | str,
    max_lr: float | str,
    metadata: dict | None,
    num_hsi_bands: int,
    msi_band_count: int,
    downsample_ratio: int,
) -> tuple[float, float]:
    """Resolve exact ICASSP 2026 notebook `(init_lr, max_lr)` per `(scene, r, c)`."""
    scene = _resolve_canonical_scene(metadata, num_hsi_bands)
    r = int(downsample_ratio)
    c = int(msi_band_count)

    paper_max = 5e-3 if r >= 32 else 1e-2
    if r >= 32:
        paper_init = 1e-4
    elif c == 4 and (scene == "ksc" or r >= 8):
        paper_init = 1e-4
    else:
        paper_init = 1e-3

    resolved_init = paper_init if init_lr == "paper_auto" else float(init_lr)
    resolved_max = paper_max if max_lr == "paper_auto" else float(max_lr)
    return float(resolved_init), float(resolved_max)


def numpy_to_tf(np_array):
    return tf.constant(np_array, dtype=tf.float32)


def tf_to_numpy(tf_tensor):
    return tf_tensor.numpy()


def apply_srf_tf(hsi, srf):
    srf_t = tf.transpose(srf)
    return tf.tensordot(hsi, srf_t, axes=[[-1], [0]])


def downsample_prior_box(image: np.ndarray, factor: int) -> np.ndarray:
    """Area/box-average ``image`` by ``factor``, clamping output dimensions to >= 1."""
    arr = np.asarray(image, dtype=np.float32)
    h, w, c = arr.shape
    out_h = max(1, h // factor)
    out_w = max(1, w // factor)

    try:
        import cv2

        resized = [
            cv2.resize(arr[:, :, b], (out_w, out_h), interpolation=cv2.INTER_AREA)
            for b in range(c)
        ]
        return np.stack(resized, axis=-1).astype(np.float32)
    except ImportError:
        # Pure NumPy block-average fallback
        ys = np.linspace(0, h, out_h + 1, dtype=int)
        xs = np.linspace(0, w, out_w + 1, dtype=int)
        out = np.empty((out_h, out_w, c), dtype=np.float32)
        for i in range(out_h):
            for j in range(out_w):
                out[i, j] = arr[ys[i] : max(ys[i] + 1, ys[i + 1]), xs[j] : max(xs[j] + 1, xs[j + 1])].mean(
                    axis=(0, 1)
                )
        return out


def upsample_nearest_prior_tf(source_hsi: tf.Tensor, target_h: int, target_w: int) -> tf.Tensor:
    """Nearest-neighbor gather of ``source_hsi`` onto ``(target_h, target_w)`` with independent axes."""
    src_shape = tf.shape(source_hsi)
    src_h = src_shape[0]
    src_w = src_shape[1]

    yy, xx = tf.meshgrid(tf.range(target_h), tf.range(target_w), indexing="ij")
    a = tf.clip_by_value(tf.math.floordiv(yy * src_h, target_h), 0, src_h - 1)
    b = tf.clip_by_value(tf.math.floordiv(xx * src_w, target_w), 0, src_w - 1)
    coords = tf.stack([a, b], axis=-1)
    return tf.gather_nd(source_hsi, coords)


def perform_endmember_extraction(hsi: np.ndarray, num_endmembers: int) -> np.ndarray:
    """Extract ``(K, C)`` endmember spectral signatures via NMF (``init='nndsvda'``)."""
    clipped = np.clip(np.asarray(hsi, dtype=np.float32), 0.0, 1.0)
    _, _, c = clipped.shape
    V = clipped.reshape(-1, c)
    nmf = NMF(n_components=int(num_endmembers), init="nndsvda", max_iter=5000, random_state=42)
    _ = nmf.fit_transform(V)
    return nmf.components_.astype(np.float32)


def prepare_inputs(hr_msi, lr_hsi, srf, num_endmembers, spec_prior=False, prior_downsample=4):
    if spec_prior:
        downsampled_lr_hsi = numpy_to_tf(downsample_prior_box(lr_hsi, prior_downsample))
    else:
        downsampled_lr_hsi = None

    endmember_signatures = perform_endmember_extraction(lr_hsi, num_endmembers)

    hr_msi_tf = numpy_to_tf(hr_msi)
    lr_hsi_tf = numpy_to_tf(lr_hsi)
    srf_tf = numpy_to_tf(srf)
    lr_msi_tf = apply_srf_tf(lr_hsi_tf, srf_tf)
    endmember_signatures_tf = numpy_to_tf(endmember_signatures)

    return hr_msi_tf, lr_msi_tf, lr_hsi_tf, downsampled_lr_hsi, endmember_signatures_tf


def reset_gpu_peak_memory() -> None:
    try:
        if tf.config.list_physical_devices("GPU"):
            tf.config.experimental.reset_memory_stats("GPU:0")
    except Exception:
        pass


def get_gpu_current_memory_mb() -> float:
    try:
        if tf.config.list_physical_devices("GPU"):
            mem_info = tf.config.experimental.get_memory_info("GPU:0")
            return float(mem_info["current"]) / (1024.0**2)
    except Exception:
        pass
    return float("nan")


def get_gpu_peak_memory_mb() -> float:
    try:
        if tf.config.list_physical_devices("GPU"):
            mem_info = tf.config.experimental.get_memory_info("GPU:0")
            return float(mem_info["peak"]) / (1024.0**2)
    except Exception:
        pass
    return float("nan")


def infer_and_analyze_model_performance_tf(model, sample_inputs):
    """Profile full-image FLOPs, parameter count, and GPU-synchronized inference time."""
    inputs = [x for x in sample_inputs if x is not None]
    input_signature = [tf.TensorSpec(shape=inp.shape, dtype=inp.dtype) for inp in inputs]

    @tf.function
    def model_fn_1(msi):
        hsi_hat, _ = model(msi, None)
        return hsi_hat

    @tf.function
    def model_fn_2(msi, prior):
        hsi_hat, _ = model(msi, prior)
        return hsi_hat

    if len(inputs) == 1:
        concrete_func = model_fn_1.get_concrete_function(*input_signature)
    elif len(inputs) == 2:
        concrete_func = model_fn_2.get_concrete_function(*input_signature)
    else:
        raise ValueError("sample_inputs must be [msi] or [msi, prior].")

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
        num_pixels = int(inputs[0].shape[0]) * int(inputs[0].shape[1])
        c_in = sum(int(t.shape[-1]) for t in inputs)
        hid = int(model.layer1.units)
        k_lat = int(model.K)
        c_out = int(model.C_hsi)
        ops_per_pixel = (2 * c_in * hid + 2 * hid) + (2 * hid * k_lat + k_lat) + (2 * k_lat * c_out)
        flops = int(num_pixels * ops_per_pixel)

    num_params = int(np.sum([np.prod(v.shape) for v in model.trainable_variables]))

    # Warm-up graph once before timing
    _ = concrete_func(*inputs).numpy()

    start = time.perf_counter()
    sr_tf = concrete_func(*inputs)
    sr_np = sr_tf.numpy()  # Synchronize GPU before stopping timer
    inference_time = time.perf_counter() - start

    peak_mem_mb = get_gpu_peak_memory_mb()
    return sr_np, num_params, flops, peak_mem_mb, inference_time


def batched_inference(model, msi, prior=None, batch_size=None):
    if isinstance(msi, tf.Tensor):
        msi = msi.numpy()
    if isinstance(prior, tf.Tensor):
        prior = prior.numpy()

    H, W, _ = msi.shape
    bs = batch_size or max(H, W)
    ys = list(range(0, H, bs))
    xs = list(range(0, W, bs))

    SR_full = None
    for y0 in ys:
        y1 = min(H, y0 + bs)
        for x0 in xs:
            x1 = min(W, x0 + bs)
            patch_msi = tf.constant(msi[y0:y1, x0:x1, :], dtype=tf.float32)
            patch_prior = (
                None
                if prior is None
                else tf.constant(prior[y0:y1, x0:x1, :], dtype=tf.float32)
            )
            sr_patch, _ = model(patch_msi, patch_prior)
            sr_np = sr_patch.numpy()
            if SR_full is None:
                SR_full = np.zeros((H, W, sr_np.shape[-1]), dtype=np.float32)
            SR_full[y0:y1, x0:x1, :] = sr_np

    return SR_full


class MSItoHSI_MLP(Model):
    """SpectraMorph Latent Estimation Network + fixed NMF linear mixing decoder."""

    def __init__(self, endmember_signatures, hidden_size: int = 1024):
        super().__init__()
        E = tf.convert_to_tensor(endmember_signatures, dtype=tf.float32)
        self.E = tf.constant(E, dtype=tf.float32)
        self.K = int(E.shape[0])
        self.C_hsi = int(E.shape[1])

        self.layer1 = Dense(hidden_size, activation="relu", dtype=tf.float32)
        # Unconstrained linear latent weights ("ALLE")
        self.abundance_layer = Dense(self.K, activation="linear", dtype=tf.float32)

    def call(self, msi, prior_hsi=None):
        H = tf.shape(msi)[0]
        W = tf.shape(msi)[1]

        msi_flat = tf.reshape(msi, [H * W, -1])
        if prior_hsi is not None:
            prior_flat = tf.reshape(prior_hsi, [H * W, -1])
            x = tf.concat([msi_flat, prior_flat], axis=-1)
        else:
            x = msi_flat

        x = self.layer1(x)
        abundances = self.abundance_layer(x)
        hsi_hat_flat = tf.matmul(abundances, self.E)

        hsi_hat = tf.reshape(hsi_hat_flat, [H, W, self.C_hsi])
        abundances_3d = tf.reshape(abundances, [H, W, self.K])
        return hsi_hat, abundances_3d


def train_mlp(
    lr_msi,
    lr_hsi,
    lr_lr_hsi,
    endmember_signatures,
    epochs: int = 2500,
    init_lr: float = 1e-3,
    max_lr: float = 1e-2,
    final_lr: float = 1e-6,
    hidden_size: int = 1024,
    batch_size: int | None = None,
    show_progress: bool = False,
):
    """Train the SpectraMorph MLP with a compiled TF graph step."""
    model = MSItoHSI_MLP(endmember_signatures=endmember_signatures, hidden_size=hidden_size)
    H, W, _ = lr_msi.shape

    if lr_lr_hsi is not None:
        prior_hsi = upsample_nearest_prior_tf(lr_lr_hsi, H, W)
        _ = model(lr_msi[:1, :1, :], prior_hsi[:1, :1, :])
    else:
        prior_hsi = None
        _ = model(lr_msi[:1, :1, :], None)

    optimizer = tf.keras.optimizers.Adam(learning_rate=float(init_lr))

    def one_cycle_lr(epoch_idx: int) -> float:
        if epochs <= 1:
            return float(init_lr)
        up_steps = max(1.0, 0.3 * float(epochs))
        if epoch_idx < up_steps:
            return float(init_lr + (max_lr - init_lr) * (epoch_idx / up_steps))
        down_denom = max(1.0, float(epochs - 1) - up_steps)
        progress = min(1.0, max(0.0, (float(epoch_idx) - up_steps) / down_denom))
        return float(max_lr - (max_lr - final_lr) * progress)

    @tf.function
    def train_step_no_prior(x_msi, y_hsi):
        with tf.GradientTape() as tape:
            pred, _ = model(x_msi, None)
            loss = tf.reduce_mean(tf.abs(y_hsi - pred))
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    @tf.function
    def train_step_with_prior(x_msi, x_prior, y_hsi):
        with tf.GradientTape() as tape:
            pred, _ = model(x_msi, x_prior)
            loss = tf.reduce_mean(tf.abs(y_hsi - pred))
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    iterator = range(epochs)
    pbar = tqdm(iterator, desc="Training SpectraMorph", unit="epoch") if show_progress else iterator

    last_loss = None
    for epoch_idx in pbar:
        current_lr = one_cycle_lr(epoch_idx)
        if hasattr(optimizer.learning_rate, "assign"):
            optimizer.learning_rate.assign(float(current_lr))
        else:
            optimizer.learning_rate = float(current_lr)

        if batch_size is None:
            if prior_hsi is None:
                last_loss = train_step_no_prior(lr_msi, lr_hsi)
            else:
                last_loss = train_step_with_prior(lr_msi, prior_hsi, lr_hsi)
            if show_progress and (epoch_idx % 100 == 0 or epoch_idx == epochs - 1):
                pbar.set_postfix(loss=f"{float(last_loss.numpy()):.4f}", lr=f"{current_lr:.2e}")
        else:
            epoch_loss = 0.0
            count = 0
            for y0 in range(0, H, batch_size):
                y1 = min(H, y0 + batch_size)
                for x0 in range(0, W, batch_size):
                    x1 = min(W, x0 + batch_size)
                    sub_msi = lr_msi[y0:y1, x0:x1, :]
                    sub_hsi = lr_hsi[y0:y1, x0:x1, :]
                    if prior_hsi is None:
                        step_loss = train_step_no_prior(sub_msi, sub_hsi)
                    else:
                        step_loss = train_step_with_prior(
                            sub_msi,
                            prior_hsi[y0:y1, x0:x1, :],
                            sub_hsi,
                        )
                    if show_progress and (epoch_idx % 100 == 0 or epoch_idx == epochs - 1):
                        epoch_loss += float(step_loss.numpy())
                    count += 1
            if show_progress and (epoch_idx % 100 == 0 or epoch_idx == epochs - 1):
                pbar.set_postfix(
                    average_loss=f"{epoch_loss / max(count, 1):.4f}",
                    lr=f"{current_lr:.2e}",
                )

    if last_loss is not None:
        _ = float(last_loss.numpy())

    return model


def run_pipeline(
    HR_MSI,
    LR_HSI,
    srf,
    psf=None,
    metadata=None,
    num_endmembers: int | str | None = "paper_auto",
    epochs: int = 2500,
    init_lr: float | str = "paper_auto",
    max_lr: float | str = "paper_auto",
    final_lr: float = 1e-6,
    hidden_size: int = 1024,
    spec_prior: bool | str = "auto",
    prior_downsample: int = 4,
    training_batch_size: int | None = None,
    inference_batch_size: int | None = None,
    show_progress: bool = False,
):
    """HyperBench-facing SpectraMorph pipeline."""
    _ = psf
    tf.keras.backend.clear_session()
    gc.collect()
    reset_gpu_peak_memory()
    baseline_mem_mb = get_gpu_current_memory_mb()

    meta = metadata or {}
    h_hr, _, c_msi = HR_MSI.shape
    h_lr, _, c_hsi = LR_HSI.shape
    ratio = int(meta.get("downsample_ratio", max(1, int(h_hr) // max(1, int(h_lr)))))

    resolved_k = resolve_paper_endmembers(
        num_endmembers,
        meta,
        num_hsi_bands=int(c_hsi),
    )
    resolved_init_lr, resolved_max_lr = resolve_spectramorph_lrs(
        init_lr=init_lr,
        max_lr=max_lr,
        metadata=meta,
        num_hsi_bands=int(c_hsi),
        msi_band_count=int(c_msi),
        downsample_ratio=ratio,
    )
    use_spec_prior = (
        (int(c_msi) == 1)
        if spec_prior == "auto"
        else bool(spec_prior)
    )

    start_time = time.perf_counter()
    hr_msi, lr_msi, lr_hsi, lr_lr_hsi, endmember_signatures = prepare_inputs(
        HR_MSI,
        LR_HSI,
        srf,
        resolved_k,
        spec_prior=use_spec_prior,
        prior_downsample=prior_downsample,
    )

    trained_model = train_mlp(
        lr_msi,
        lr_hsi,
        lr_lr_hsi,
        endmember_signatures,
        epochs=epochs,
        init_lr=resolved_init_lr,
        max_lr=resolved_max_lr,
        final_lr=final_lr,
        hidden_size=hidden_size,
        batch_size=training_batch_size,
        show_progress=show_progress,
    )
    training_time = time.perf_counter() - start_time

    H, W, _ = hr_msi.shape
    prior = upsample_nearest_prior_tf(lr_hsi, H, W) if use_spec_prior else None

    if inference_batch_size is None:
        SR_image, num_params, flops, peak_mem_mb, inference_time = (
            infer_and_analyze_model_performance_tf(
                trained_model,
                sample_inputs=[hr_msi, prior],
            )
        )
    else:
        infer_start = time.perf_counter()
        SR_image = batched_inference(
            trained_model,
            hr_msi,
            prior=prior,
            batch_size=inference_batch_size,
        )
        inference_time = time.perf_counter() - infer_start
        num_params = int(np.sum([np.prod(v.shape) for v in trained_model.trainable_variables]))
        flops = float("nan")
        peak_mem_mb = get_gpu_peak_memory_mb()

    SR_image = np.clip(SR_image, 0.0, 1.0).astype(np.float32)

    stats = {
        "framework": "tensorflow",
        "num_endmembers": int(resolved_k),
        "spec_prior": bool(use_spec_prior),
        "init_lr": float(resolved_init_lr),
        "max_lr": float(resolved_max_lr),
        "training_time_sec": float(training_time),
        "inference_time_sec": float(inference_time),
        "num_parameters": int(num_params),
        "flops": float(flops) if not isinstance(flops, (int, np.integer)) else int(flops),
        "gpu_baseline_memory_mb": float(baseline_mem_mb),
        "gpu_memory_mb": float(peak_mem_mb),
        "gpu_peak_memory_mb": float(peak_mem_mb),
    }

    del trained_model, hr_msi, lr_msi, lr_hsi, lr_lr_hsi, endmember_signatures, prior
    tf.keras.backend.clear_session()
    gc.collect()

    return SR_image, stats


class SpectraMorphPipeline:
    def __init__(
        self,
        num_endmembers: int | str | None = "paper_auto",
        spec_prior: bool | str = "auto",
        **kwargs,
    ):
        self.num_endmembers = num_endmembers
        self.spec_prior = spec_prior
        self.kwargs = kwargs

    def run_pipeline(self, HR_MSI, LR_HSI, srf, psf=None, metadata=None):
        return run_pipeline(
            HR_MSI,
            LR_HSI,
            srf,
            psf=psf,
            metadata=metadata,
            num_endmembers=self.num_endmembers,
            spec_prior=self.spec_prior,
            **self.kwargs,
        )


def normalize_config(cfg):
    if isinstance(cfg, BenchmarkConfig):
        return cfg

    data = dict(cfg)
    method_name = data.pop("method_name", "SpectraMorph")

    if "degradation_specs" in data and data["degradation_specs"] is not None:
        data["degradation_specs"] = [
            DegradationSpec(**spec) for spec in data["degradation_specs"]
        ]

    config = BenchmarkConfig(**data)
    setattr(config, "_method_name", method_name)
    return config


def main():
    if len(sys.argv) != 2:
        print("Usage: python spectramorph_hyperbench_pipeline.py <config.yaml|json>")
        sys.exit(1)

    config_path = Path(sys.argv[1])
    config = normalize_config(load_benchmark_config(config_path))

    scene = load_hsi(config.scene_path, key=config.scene_key)
    gt_hsi = normalize_image(scene)

    print_data_stats(gt_hsi, name="GT HSI")
    print("Shape:", gt_hsi.shape)
    print()

    method_name = getattr(config, "_method_name", "SpectraMorph")
    adapter = PipelineAdapter(
        pipeline=SpectraMorphPipeline(),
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
