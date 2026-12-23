# Author: Ritik Shah

"""Spatial degradation utilities for HyperBench.

In HyperBench v0.2 (``downsample_mode="system"``):
- The system PSF is composed explicitly as ``K = P_optics * B_r``, where ``B_r``
  is the centered detector pixel-footprint integration box.
- Band-wise convolution uses symmetric boundary padding (``boundary="symm"``),
  avoiding artificial zero-padded dark borders, and dispatches to fast vectorized
  FFT / SciPy C convolution across spectral bands.
- Spatial downsampling samples at the detector footprint centers
  ``offset = factor // 2`` (``blurred[offset::factor, offset::factor, :]``).

Legacy v0.1 behavior (zero-padded convolution + ``cv2.INTER_AREA`` resizing) is
preserved via ``downsample_mode="area"`` for v0.1->v0.2 bridge comparisons.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve as nd_convolve
from scipy.signal import convolve2d, fftconvolve

from .preprocessing import add_awgn_by_snr, normalize_image, validate_hsi
from .psf import build_system_psf


Array = np.ndarray


def _validate_psf(psf: Array) -> Array:
    psf = np.asarray(psf, dtype=np.float32)
    if psf.ndim != 2:
        raise ValueError(f"Expected PSF with shape (K, K), got {psf.shape}")
    if not np.all(np.isfinite(psf)):
        raise ValueError("PSF contains non-finite values")
    if abs(float(psf.sum())) < 1e-12:
        raise ValueError("PSF sum is too close to zero")
    return psf


def crop_scene_to_multiple(image: Array, multiple: int) -> Array:
    """Top-left crop an HSI ``(H, W, B)`` so ``H`` and ``W`` are divisible by ``multiple``."""
    image = validate_hsi(image)
    if isinstance(multiple, bool) or not isinstance(multiple, int) or multiple < 1:
        raise ValueError(f"multiple must be a positive integer, got {multiple!r}")
    if multiple == 1:
        return image

    h, w, _ = image.shape
    new_h = h - (h % multiple)
    new_w = w - (w % multiple)
    if new_h < 1 or new_w < 1:
        raise ValueError(
            f"Scene shape {image.shape} cannot be cropped to a positive multiple of {multiple}"
        )
    return np.ascontiguousarray(image[:new_h, :new_w, :], dtype=np.float32)


def _convolve_band_symm_fft(band: Array, kernel: Array) -> Array:
    """Symmetric-padded 2D convolution using FFT for larger kernels."""
    kh, kw = kernel.shape
    pad_top = kh // 2
    pad_bottom = kh - 1 - pad_top
    pad_left = kw // 2
    pad_right = kw - 1 - pad_left
    padded = np.pad(band, ((pad_top, pad_bottom), (pad_left, pad_right)), mode="symmetric")
    conv = fftconvolve(padded, kernel, mode="valid")
    return conv[: band.shape[0], : band.shape[1]]


def apply_psf(
    image: Array,
    psf: Array,
    *,
    boundary: str = "symm",
) -> Array:
    """Convolve each spectral band with a 2D PSF."""
    image = validate_hsi(image)
    psf = _validate_psf(psf)

    if boundary not in {"symm", "fill"}:
        raise ValueError(f"boundary must be 'symm' or 'fill', got {boundary!r}")

    if psf.shape == (1, 1) and np.isclose(float(psf[0, 0]), 1.0):
        return image.copy()

    height, width, bands = image.shape

    if boundary == "fill":
        blurred = np.zeros((height, width, bands), dtype=np.float32)
        for b in range(bands):
            blurred[:, :, b] = convolve2d(
                image[:, :, b],
                psf,
                mode="same",
                boundary="fill",
                fillvalue=0,
            )
        return blurred

    # Fast symmetric-boundary convolution in v0.2
    kh, kw = psf.shape
    if max(kh, kw) <= 17:
        # 3D C-level ndimage convolution with reflect/symmetric boundary across (H, W)
        kernel_3d = psf[:, :, None]
        return nd_convolve(image, kernel_3d, mode="reflect").astype(np.float32)

    blurred = np.empty((height, width, bands), dtype=np.float32)
    psf64 = psf.astype(np.float64)
    for b in range(bands):
        blurred[:, :, b] = _convolve_band_symm_fft(image[:, :, b].astype(np.float64), psf64).astype(
            np.float32
        )
    return blurred


def downsample_image(
    image: Array,
    factor: int,
    *,
    mode: str = "subsample",
) -> Array:
    """Downsample an HSI spatially by integer ``factor``.

    Parameters
    ----------
    image:
        Input HSI of shape ``(H, W, B)`` (already blurred by the system PSF when
        ``mode="subsample"``).
    factor:
        Positive integer spatial downsampling ratio ``r``.
    mode:
        ``"subsample"`` (v0.2 default: samples every ``r``-th pixel starting at
        detector footprint center ``offset = r // 2``) or ``"area"`` (legacy
        v0.1 OpenCV ``INTER_AREA`` block-averaging resize).
    """
    image = validate_hsi(image)

    if isinstance(factor, bool) or not isinstance(factor, int) or factor <= 0:
        raise ValueError(f"factor must be a positive integer, got {factor!r}")

    height, width, bands = image.shape
    out_h = height // factor
    out_w = width // factor

    if out_h < 1 or out_w < 1:
        raise ValueError(
            f"Downsampling factor {factor} is too large for input shape {image.shape}"
        )

    if mode == "subsample":
        offset = factor // 2
        sub = image[offset : offset + out_h * factor : factor, offset : offset + out_w * factor : factor, :]
        return np.ascontiguousarray(sub, dtype=np.float32)

    if mode == "area":
        try:
            import cv2
        except ImportError as exc:
            # Pure-NumPy fallback when H and W are divisible by factor
            if height % factor == 0 and width % factor == 0:
                reshaped = image.reshape(out_h, factor, out_w, factor, bands)
                return reshaped.mean(axis=(1, 3)).astype(np.float32)
            raise ImportError(
                "downsample_mode='area' on non-divisible shapes requires opencv-python."
            ) from exc

        downsampled_bands = [
            cv2.resize(image[:, :, b], (out_w, out_h), interpolation=cv2.INTER_AREA)
            for b in range(bands)
        ]
        return np.stack(downsampled_bands, axis=-1).astype(np.float32)

    raise ValueError(f"Unsupported downsample mode {mode!r}. Expected 'subsample' or 'area'.")


def spatial_degradation(
    image: Array,
    psf: Array,
    downsample_ratio: int,
    snr_db: float,
    *,
    normalize: bool = True,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
    downsample_mode: str = "system",
    psf_is_system_psf: bool = False,
    rng: np.random.Generator | None = None,
) -> Array:
    """Apply the full spatial degradation pipeline to generate ``LR_HSI``.

    Parameters
    ----------
    image:
        Input HSI of shape ``(H, W, B)``.
    psf:
        2D optical PSF (or pre-composed system PSF if ``psf_is_system_psf=True``).
    downsample_ratio:
        Spatial downsampling factor ``r``.
    snr_db:
        Desired spatial AWGN SNR in decibels (pass ``float('inf')`` for noiseless).
    downsample_mode:
        ``"system"`` (v0.2 default: composes ``K = psf * B_r``, symmetric-pads,
        and subsamples at ``offset = r // 2``) or ``"area"`` (legacy v0.1:
        zero-padded optical PSF convolution + ``cv2.INTER_AREA``).
    psf_is_system_psf:
        Set ``True`` if ``psf`` has already been convolved with ``B_r``.
    """
    work = validate_hsi(image)

    if normalize:
        work = normalize_image(
            work,
            lower_percentile=lower_percentile,
            upper_percentile=upper_percentile,
        )

    mode = downsample_mode.strip().lower()
    if mode == "system":
        system_psf = _validate_psf(psf) if psf_is_system_psf else build_system_psf(psf, downsample_ratio)
        blurred = apply_psf(work, system_psf, boundary="symm")
        downsampled = downsample_image(blurred, downsample_ratio, mode="subsample")
    elif mode == "area":
        blurred = apply_psf(work, psf, boundary="fill")
        downsampled = downsample_image(blurred, downsample_ratio, mode="area")
    else:
        raise ValueError(
            f"downsample_mode must be 'system' or 'area', got {downsample_mode!r}"
        )

    if np.isinf(snr_db) and snr_db > 0:
        return downsampled.astype(np.float32)

    noisy = add_awgn_by_snr(downsampled, snr_db, rng=rng)
    return noisy.astype(np.float32)
