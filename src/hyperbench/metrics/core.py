# Author: Ritik Shah

"""Core full-reference metrics for HyperBench.

In HyperBench v0.2:
- All metrics run natively on floating-point arrays using fast vectorized SciPy /
  NumPy operations (no 8-bit ``uint8`` quantization in PSNR or SSIM, and no hard
  ``sewar`` dependency).
- ``compute_ergas`` uses the case's actual ``downsample_ratio`` ``r`` in the
  Wald prefactor ``100 / r`` (fixing v0.1's fixed ``r = 4`` default).
- Legacy v0.1 behavior remains accessible via ``legacy_v1=True`` for exact
  v0.1->v0.2 bridge comparisons.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
import math
from typing import Any

import numpy as np
from scipy.ndimage import uniform_filter

from .hyperspectral import compute_sam


Array = np.ndarray


def _validate_pair(reference: Array, prediction: Array) -> tuple[Array, Array]:
    """Validate a reference/prediction image pair."""
    reference = np.asarray(reference, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)

    if reference.ndim != 3 or prediction.ndim != 3:
        raise ValueError(
            f"Both inputs must have shape (H, W, B); "
            f"got {reference.shape} and {prediction.shape}"
        )

    if reference.shape != prediction.shape:
        raise ValueError(
            f"Reference and prediction must have the same shape; "
            f"got {reference.shape} and {prediction.shape}"
        )

    if not np.all(np.isfinite(reference)):
        raise ValueError("Reference image contains non-finite values")
    if not np.all(np.isfinite(prediction)):
        raise ValueError("Prediction image contains non-finite values")

    return reference, prediction


def _to_uint8_v1(image: Array) -> Array:
    """Legacy v0.1 float-to-uint8 quantization."""
    arr = np.asarray(image)
    if np.issubdtype(arr.dtype, np.floating):
        return np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    if arr.dtype != np.uint8:
        return np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def compute_rmse(reference: Array, prediction: Array) -> float:
    """Compute global Root Mean Squared Error (RMSE) on floats."""
    ref, pred = _validate_pair(reference, prediction)
    mse = float(np.mean((pred - ref) ** 2))
    return float(math.sqrt(max(mse, 0.0)))


def compute_psnr(
    reference: Array,
    prediction: Array,
    *,
    data_range: float = 1.0,
    legacy_v1: bool = False,
) -> float:
    """Compute Peak Signal-to-Noise Ratio (PSNR) in dB.

    Returns ``float('inf')`` on an exact zero-error reconstruction.
    """
    if data_range <= 0:
        raise ValueError(f"data_range must be > 0, got {data_range}")

    if legacy_v1:
        _validate_pair(reference, prediction)
        ref_u8 = _to_uint8_v1(reference).astype(np.float64)
        pred_u8 = _to_uint8_v1(prediction).astype(np.float64)
        mse_u8 = float(np.mean((pred_u8 - ref_u8) ** 2))
        if mse_u8 == 0.0:
            return float("inf")
        return float(10.0 * math.log10((255.0**2) / mse_u8))

    ref, pred = _validate_pair(reference, prediction)
    mse = float(np.mean((pred - ref) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10((float(data_range) ** 2) / mse))


def _sliding_window_moments_2d_per_band(
    x: Array,
    y: Array,
    window_size: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Vectorized valid-mode uniform sliding-window means, variances, and covariance."""
    h, w, _ = x.shape
    ws = min(window_size, h, w)
    if ws < 1:
        raise ValueError(f"Invalid spatial dimensions {x.shape} for window_size={window_size}")

    # uniform_filter uses centered box; slicing [pad_lo : h - pad_hi] matches 'valid' convolution
    pad_lo = ws // 2
    pad_hi = ws - 1 - pad_lo

    sl_h = slice(pad_lo, h - pad_hi)
    sl_w = slice(pad_lo, w - pad_hi)

    mu_x = uniform_filter(x, size=(ws, ws, 1), mode="reflect")[sl_h, sl_w, :]
    mu_y = uniform_filter(y, size=(ws, ws, 1), mode="reflect")[sl_h, sl_w, :]

    mu_xx = uniform_filter(x * x, size=(ws, ws, 1), mode="reflect")[sl_h, sl_w, :]
    mu_yy = uniform_filter(y * y, size=(ws, ws, 1), mode="reflect")[sl_h, sl_w, :]
    mu_xy = uniform_filter(x * y, size=(ws, ws, 1), mode="reflect")[sl_h, sl_w, :]

    sigma_x2 = np.maximum(mu_xx - mu_x * mu_x, 0.0)
    sigma_y2 = np.maximum(mu_yy - mu_y * mu_y, 0.0)
    sigma_xy = mu_xy - mu_x * mu_y

    return mu_x, mu_y, sigma_x2, sigma_y2, sigma_xy


def compute_ssim(
    reference: Array,
    prediction: Array,
    *,
    data_range: float = 1.0,
    window_size: int = 11,
    k1: float = 0.01,
    k2: float = 0.03,
    legacy_v1: bool = False,
) -> float:
    """Compute band-averaged Structural Similarity Index (SSIM) on floats."""
    _validate_pair(reference, prediction)

    if legacy_v1:
        x = _to_uint8_v1(reference).astype(np.float64)
        y = _to_uint8_v1(prediction).astype(np.float64)
        dr = 255.0
    else:
        x = np.asarray(reference, dtype=np.float64)
        y = np.asarray(prediction, dtype=np.float64)
        dr = float(data_range)

    c1 = (k1 * dr) ** 2
    c2 = (k2 * dr) ** 2

    mu_x, mu_y, sigma_x2, sigma_y2, sigma_xy = _sliding_window_moments_2d_per_band(
        x, y, window_size=window_size
    )

    num = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x**2 + mu_y**2 + c1) * (sigma_x2 + sigma_y2 + c2)

    ssim_map = num / np.maximum(den, 1e-15)
    return float(np.mean(ssim_map))


def compute_uiqi(
    reference: Array,
    prediction: Array,
    *,
    window_size: int = 8,
) -> float:
    """Compute band-averaged Universal Image Quality Index (UIQI) on floats."""
    ref, pred = _validate_pair(reference, prediction)

    if np.array_equal(ref, pred):
        return 1.0

    mu_x, mu_y, sigma_x2, sigma_y2, sigma_xy = _sliding_window_moments_2d_per_band(
        ref, pred, window_size=window_size
    )

    num = 4.0 * sigma_xy * mu_x * mu_y
    den = (sigma_x2 + sigma_y2) * (mu_x**2 + mu_y**2)

    # Match Wang & Bovik (2002) / sewar handling of flat zero-denominator windows
    q_map = np.ones_like(den, dtype=np.float64)
    valid = np.abs(den) > 1e-15
    q_map[valid] = num[valid] / den[valid]

    flat_mismatch = (~valid) & ((mu_x != mu_y) | (sigma_x2 != sigma_y2))
    q_map[flat_mismatch] = 0.0

    return float(np.mean(q_map))


def compute_ergas(
    reference: Array,
    prediction: Array,
    *,
    downsample_ratio: float = 4.0,
    legacy_v1: bool = False,
) -> float:
    """Compute Wald's ERGAS using the actual spatial downsampling ratio ``r``."""
    ref, pred = _validate_pair(reference, prediction)

    ratio = 4.0 if legacy_v1 else float(downsample_ratio)
    if not np.isfinite(ratio) or ratio <= 0:
        raise ValueError(f"downsample_ratio must be > 0, got {downsample_ratio}")

    mse_per_band = np.mean((pred - ref) ** 2, axis=(0, 1))
    mean_per_band = np.mean(ref, axis=(0, 1))

    valid_bands = np.abs(mean_per_band) > 1e-12
    if not np.any(valid_bands):
        return 0.0

    rel_sq = mse_per_band[valid_bands] / (mean_per_band[valid_bands] ** 2)
    return float((100.0 / ratio) * math.sqrt(float(np.mean(rel_sq))))


DEFAULT_METRICS: tuple[str, ...] = (
    "rmse",
    "psnr",
    "ssim",
    "uiqi",
    "ergas",
    "sam",
)

AVAILABLE_METRICS: dict[str, Callable[..., float]] = {
    "rmse": compute_rmse,
    "psnr": compute_psnr,
    "ssim": compute_ssim,
    "uiqi": compute_uiqi,
    "ergas": compute_ergas,
    "sam": compute_sam,
}


def evaluate_metrics(
    reference: Array,
    prediction: Array,
    metrics: Iterable[str] | None = None,
    *,
    downsample_ratio: float = 4.0,
    data_range: float = 1.0,
    legacy_v1: bool = False,
) -> dict[str, float]:
    """Evaluate a set of full-reference metrics.

    Parameters
    ----------
    reference:
        Ground-truth HSI of shape ``(H, W, B)``.
    prediction:
        Predicted HSI of shape ``(H, W, B)``.
    metrics:
        Iterable of metric names. Defaults to ``DEFAULT_METRICS``.
    downsample_ratio:
        Actual spatial downsampling factor ``r`` passed to ``compute_ergas``.
    data_range:
        Peak float dynamic range for PSNR/SSIM (default ``1.0``).
    legacy_v1:
        If ``True``, evaluates metrics under the legacy v0.1 protocol
        (``uint8`` PSNR/SSIM, fixed ``r=4`` ERGAS, unmasked float32 SAM).
    """
    _validate_pair(reference, prediction)

    selected = DEFAULT_METRICS if metrics is None else tuple(metrics)
    results: dict[str, float] = {}

    for name in selected:
        key = name.strip().lower()
        if key not in AVAILABLE_METRICS:
            valid = ", ".join(sorted(AVAILABLE_METRICS))
            raise ValueError(f"Unknown metric {name!r}. Available metrics: {valid}")

        if key == "rmse":
            val = compute_rmse(reference, prediction)
        elif key == "psnr":
            val = compute_psnr(
                reference,
                prediction,
                data_range=data_range,
                legacy_v1=legacy_v1,
            )
        elif key == "ssim":
            val = compute_ssim(
                reference,
                prediction,
                data_range=data_range,
                legacy_v1=legacy_v1,
            )
        elif key == "uiqi":
            val = compute_uiqi(reference, prediction)
        elif key == "ergas":
            val = compute_ergas(
                reference,
                prediction,
                downsample_ratio=downsample_ratio,
                legacy_v1=legacy_v1,
            )
        elif key == "sam":
            val = compute_sam(reference, prediction, legacy_v1=legacy_v1)
        else:
            val = AVAILABLE_METRICS[key](reference, prediction)

        results[key.upper()] = float(val)

    return results
