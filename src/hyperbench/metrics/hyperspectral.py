# Author: Ritik Shah

"""Hyperspectral-specific metrics for HyperBench."""

from __future__ import annotations

import numpy as np


Array = np.ndarray


def _validate_pair(reference: Array, prediction: Array) -> tuple[Array, Array]:
    """Validate a reference/prediction HSI pair and return float64 views."""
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


def compute_sam(
    reference: Array,
    prediction: Array,
    eps: float = 1e-12,
    *,
    legacy_v1: bool = False,
) -> float:
    """Compute the Spectral Angle Mapper (SAM) in degrees.

    In HyperBench v0.2 (``legacy_v1=False``):
    - Accumulates inner products and norms in ``float64``.
    - Excludes zero-norm reference pixels (e.g., masked background or dark-clipped
      pixels where spectral angle is undefined) instead of penalizing them by 90°.
    - Returns exact ``0.0`` when ``reference`` and ``prediction`` match identically.
    """
    if legacy_v1:
        ref32 = np.asarray(reference, dtype=np.float32)
        pred32 = np.asarray(prediction, dtype=np.float32)
        _validate_pair(ref32, pred32)
        ref_norm = np.sqrt(np.sum(ref32**2, axis=-1))
        pred_norm = np.sqrt(np.sum(pred32**2, axis=-1))
        denom = ref_norm * pred_norm
        dot = np.sum(ref32 * pred32, axis=-1)
        cosine = dot / (denom + 1e-8)
        cosine = np.clip(cosine, -1.0 + 1e-9, 1.0 - 1e-9)
        return float(np.degrees(np.mean(np.arccos(cosine))))

    ref64, pred64 = _validate_pair(reference, prediction)

    if np.array_equal(ref64, pred64):
        return 0.0

    ref_norm = np.linalg.norm(ref64, axis=-1)
    pred_norm = np.linalg.norm(pred64, axis=-1)

    valid = ref_norm > eps
    if not np.any(valid):
        return 0.0

    dot_valid = np.sum(ref64[valid] * pred64[valid], axis=-1)
    denom_valid = ref_norm[valid] * pred_norm[valid]

    cosine = np.zeros_like(dot_valid, dtype=np.float64)
    nonzero_pred = pred_norm[valid] > eps
    cosine[nonzero_pred] = dot_valid[nonzero_pred] / denom_valid[nonzero_pred]
    cosine = np.clip(cosine, -1.0, 1.0)

    exact_same = np.all(ref64[valid] == pred64[valid], axis=-1)
    angles = np.arccos(cosine)
    angles[exact_same] = 0.0

    return float(np.degrees(np.mean(angles)))
