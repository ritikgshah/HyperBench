# Author: Ritik Shah

"""Point spread function (PSF) utilities for HyperBench.

In HyperBench v0.2, all ten named optical PSF families are strictly non-negative,
unit-sum incoherent intensity kernels:
- ``gaussian``: isotropic 2D Gaussian blur.
- ``kolmogorov``: long-exposure atmospheric turbulence PSF obtained as the 2D
  inverse Fourier transform of the Fried (1966) OTF ``exp(-(2*pi*sigma*f)^(5/3))``.
- ``airy``: circular-aperture diffraction Airy disk ``(2 * J_1(z) / z)^2`` with
  ``z = 3.83170597 * r / sigma`` using Bessel ``J_1`` (``scipy.special.jv``).
- ``moffat``: astronomical/scattering Moffat profile ``(1 + (r/sigma)^2)^(-beta)``.
- ``sinc``: squared radial sinc diffraction intensity ``sinc^2(r / sigma)``.
- ``lorentzian2``: squared Lorentzian profile ``(1 + (r / sigma)^2)^(-2)``.
- ``hermite``: squared 2D Hermite-Gaussian optical mode intensity (default order 2,
  producing a bright center, dark nodal ring, and non-negative outer lobes).
- ``parabolic``: compactly supported Epanechnikov profile ``max(0, 1 - (r/sigma)^2)``.
- ``gabor``: non-negative squared directional Gabor intensity with above-Nyquist
  spatial wavelength (``lambd=3.5``, ``theta=pi/4`` by default).
- ``delta``: discrete unit impulse (no optical blur; isolates detector integration).

Legacy v0.1 kernel behavior remains available via ``legacy_v1=True`` for
reproducing v0.1->v0.2 bridge comparisons.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.polynomial.hermite import hermval
from scipy.signal import convolve2d
from scipy.special import jv, kv

from hyperbench.exceptions import UnsupportedPSFError


Array = np.ndarray

_FIRST_J1_ZERO = 3.8317059702075125


def _validate_kernel_radius(kernel_radius: int) -> None:
    if isinstance(kernel_radius, bool) or not isinstance(kernel_radius, int) or kernel_radius < 0:
        raise ValueError(f"kernel_radius must be a non-negative integer, got {kernel_radius!r}")


def _validate_sigma(sigma: float) -> None:
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"sigma must be > 0, got {sigma}")


def _make_grid(kernel_radius: int) -> tuple[Array, Array, Array]:
    """Create centered float64 meshgrid and radial distance map."""
    _validate_kernel_radius(kernel_radius)
    coords = np.arange(-kernel_radius, kernel_radius + 1, dtype=np.float64)
    x_grid, y_grid = np.meshgrid(coords, coords)
    r = np.sqrt(x_grid**2 + y_grid**2)
    return x_grid, y_grid, r


def _normalize_kernel(psf: Array, *, allow_signed: bool = False) -> Array:
    """Normalize a 2D PSF kernel to sum to 1."""
    psf = np.asarray(psf, dtype=np.float64)

    if psf.ndim != 2:
        raise ValueError(f"PSF must be 2D, got shape {psf.shape}")

    if not np.all(np.isfinite(psf)):
        raise ValueError("PSF contains non-finite values")

    if not allow_signed:
        if np.any(psf < -1e-12):
            raise ValueError("PSF contains negative values while allow_signed=False")
        psf = np.maximum(psf, 0.0)

    total = float(psf.sum())
    if abs(total) < 1e-12:
        raise ValueError("PSF sum is too close to zero to normalize safely")

    return (psf / total).astype(np.float32)


def gaussian_psf(sigma: float, kernel_radius: int) -> Array:
    """Generate an isotropic 2D Gaussian PSF."""
    _validate_sigma(sigma)
    x_grid, y_grid, _ = _make_grid(kernel_radius)
    psf = np.exp(-(x_grid**2 + y_grid**2) / (2.0 * (sigma**2)))
    return _normalize_kernel(psf, allow_signed=False)


def kolmogorov_psf(
    sigma: float,
    kernel_radius: int,
    *,
    legacy_v1: bool = False,
) -> Array:
    """Generate a long-exposure atmospheric turbulence Kolmogorov PSF.

    In v0.2 (``legacy_v1=False``), this computes the 2D inverse Fourier transform
    of the Fried (1966) long-exposure OTF ``exp(-(2 * pi * f * sigma / 2.0)^(5/3))``,
    yielding a radially symmetric, non-negative spatial PSF with realistic
    turbulence wings. When ``legacy_v1=True``, reproduces the v0.1 spatial
    stretched exponential ``exp(-(r / sigma)^(5/3))``.
    """
    _validate_sigma(sigma)
    if legacy_v1:
        _, _, r = _make_grid(kernel_radius)
        psf = np.exp(-((r / sigma) ** (5.0 / 3.0)))
        return _normalize_kernel(psf, allow_signed=False)

    _validate_kernel_radius(kernel_radius)
    size = 2 * kernel_radius + 1
    if kernel_radius == 0:
        return np.ones((1, 1), dtype=np.float32)

    # Zero-padded FFT grid so frequency sampling is dense and wrap-around is negligible
    n_fft = max(128, 1 << int(np.ceil(np.log2(4 * size))))
    freqs = np.fft.fftfreq(n_fft, d=1.0)
    fx, fy = np.meshgrid(freqs, freqs)
    f_rad = np.sqrt(fx**2 + fy**2)

    # Scale frequency parameter so HWHM in space tracks sigma comparably to Gaussian
    f_scale = np.pi * float(sigma)
    otf = np.exp(-((f_scale * f_rad) ** (5.0 / 3.0)))
    spatial_full = np.fft.fftshift(np.fft.ifft2(otf)).real
    spatial_full = np.maximum(spatial_full, 0.0)

    center = n_fft // 2
    cropped = spatial_full[
        center - kernel_radius : center + kernel_radius + 1,
        center - kernel_radius : center + kernel_radius + 1,
    ]
    return _normalize_kernel(cropped, allow_signed=False)


def airy_psf(
    sigma: float,
    kernel_radius: int,
    *,
    legacy_v1: bool = False,
) -> Array:
    """Generate a circular-aperture diffraction Airy disk PSF.

    In v0.2, ``z = 3.83170597 * r / sigma`` and ``I(r) = (2 * J_1(z) / z)^2``
    using the Bessel function of the first kind ``J_1`` (first dark ring at
    ``r = sigma``).
    """
    _validate_sigma(sigma)
    _, _, r = _make_grid(kernel_radius)

    if legacy_v1:
        z = (2.33811 * r) / sigma
        psf = np.empty_like(z, dtype=np.float64)
        nonzero = r != 0
        psf[nonzero] = (2.0 * kv(1, z[nonzero]) / z[nonzero]) ** 2
        psf[~nonzero] = 1.0
        return _normalize_kernel(psf, allow_signed=False)

    z = (_FIRST_J1_ZERO * r) / float(sigma)
    psf = np.ones_like(z, dtype=np.float64)
    nonzero = r > 0
    psf[nonzero] = (2.0 * jv(1, z[nonzero]) / z[nonzero]) ** 2
    return _normalize_kernel(psf, allow_signed=False)


def moffat_psf(sigma: float, kernel_radius: int, beta: float = 3.5) -> Array:
    """Generate a Moffat PSF."""
    _validate_sigma(sigma)
    if beta <= 0:
        raise ValueError(f"beta must be > 0, got {beta}")

    _, _, r = _make_grid(kernel_radius)
    psf = (1.0 + (r / sigma) ** 2) ** (-beta)
    return _normalize_kernel(psf, allow_signed=False)


def sinc_psf(
    sigma: float,
    kernel_radius: int,
    *,
    legacy_v1: bool = False,
) -> Array:
    """Generate a radial sinc² diffraction intensity PSF (non-negative in v0.2)."""
    _validate_sigma(sigma)
    _, _, r = _make_grid(kernel_radius)
    amp = np.sinc(r / sigma)
    if legacy_v1:
        return _normalize_kernel(amp, allow_signed=True)
    psf = amp**2
    return _normalize_kernel(psf, allow_signed=False)


def lorentzian_squared_psf(
    sigma: float,
    kernel_radius: int,
    *,
    legacy_v1: bool = False,
) -> Array:
    """Generate a squared Lorentzian PSF ``1 / (1 + (r / sigma)^2)^2``."""
    _validate_sigma(sigma)
    _, _, r = _make_grid(kernel_radius)
    if legacy_v1:
        psf = 1.0 / (1.0 + (r / sigma) ** 4)
    else:
        psf = 1.0 / ((1.0 + (r / sigma) ** 2) ** 2)
    return _normalize_kernel(psf, allow_signed=False)


def hermite_psf(
    sigma: float,
    kernel_radius: int,
    order: int = 2,
    *,
    legacy_v1: bool = False,
) -> Array:
    """Generate a non-negative Hermite-Gaussian optical mode intensity PSF.

    In v0.2 (default ``order=2``), constructs the symmetric 2D Hermite-Gaussian
    mode intensity ``0.5 * (H_n(x/s)^2 + H_n(y/s)^2) * exp(-(x^2 + y^2) / s^2)``,
    which has a bright central peak, dark nodal ring, and non-negative outer
    sidelobes.
    """
    _validate_sigma(sigma)
    if isinstance(order, bool) or not isinstance(order, int) or order < 0:
        raise ValueError(f"order must be a non-negative integer, got {order!r}")

    x_grid, y_grid, r = _make_grid(kernel_radius)
    if legacy_v1:
        v1_order = 1 if order == 2 else order
        psf = np.exp(-(r**2) / (2.0 * sigma**2)) * hermval(r / sigma, [0] * v1_order + [1])
        return _normalize_kernel(psf, allow_signed=True)

    coeffs = [0] * order + [1]
    hx = hermval(x_grid / sigma, coeffs)
    hy = hermval(y_grid / sigma, coeffs)
    envelope_sq = np.exp(-(x_grid**2 + y_grid**2) / (sigma**2))
    psf = 0.5 * (hx**2 + hy**2) * envelope_sq
    return _normalize_kernel(psf, allow_signed=False)


def parabolic_psf(sigma: float, kernel_radius: int) -> Array:
    """Generate a compactly supported parabolic (Epanechnikov) PSF."""
    _validate_sigma(sigma)
    _, _, r = _make_grid(kernel_radius)
    psf = np.maximum(0.0, 1.0 - (r / sigma) ** 2)
    return _normalize_kernel(psf, allow_signed=False)


def gabor_psf(
    sigma: float,
    kernel_radius: int,
    theta: float = float(np.pi / 4.0),
    lambd: float = 3.5,
    gamma: float = 0.5,
    psi: float = 0.0,
    *,
    legacy_v1: bool = False,
) -> Array:
    """Generate a directional Gabor intensity PSF.

    In v0.2, uses an above-Nyquist carrier wavelength (``lambd=3.5`` px) oriented
    at ``theta=pi/4`` and squared cosine carrier modulation so the directional
    oscillatory fringes do not alias away on the integer grid and remain strictly
    non-negative.
    """
    _validate_sigma(sigma)
    if lambd <= 0:
        raise ValueError(f"lambd must be > 0, got {lambd}")
    if gamma <= 0:
        raise ValueError(f"gamma must be > 0, got {gamma}")

    x_grid, y_grid, _ = _make_grid(kernel_radius)
    if legacy_v1:
        theta_use = 0.0
        lambd_use = 1.0
        x_theta = x_grid * np.cos(theta_use) + y_grid * np.sin(theta_use)
        y_theta = -x_grid * np.sin(theta_use) + y_grid * np.cos(theta_use)
        psf = np.exp(-0.5 * (x_theta**2 + (gamma**2) * y_theta**2) / (sigma**2))
        psf *= np.cos(2.0 * np.pi * x_theta / lambd_use + psi)
        return _normalize_kernel(psf, allow_signed=True)

    x_theta = x_grid * np.cos(theta) + y_grid * np.sin(theta)
    y_theta = -x_grid * np.sin(theta) + y_grid * np.cos(theta)
    envelope = np.exp(-0.5 * (x_theta**2 + (gamma**2) * y_theta**2) / (sigma**2))
    carrier_sq = np.cos(2.0 * np.pi * x_theta / lambd + psi) ** 2
    psf = envelope * carrier_sq
    return _normalize_kernel(psf, allow_signed=False)


def delta_function_psf(sigma: float, kernel_radius: int) -> Array:
    """Generate a discrete unit-impulse PSF (no optical blur)."""
    _ = sigma
    _validate_kernel_radius(kernel_radius)

    size = 2 * kernel_radius + 1
    psf = np.zeros((size, size), dtype=np.float32)
    psf[kernel_radius, kernel_radius] = 1.0
    return psf


def build_detector_box_kernel(downsample_ratio: int) -> Array:
    """Build a centered detector pixel-footprint integration kernel ``B_r``.

    For odd ``r``, ``B_r`` is an ``r x r`` uniform box of weight ``1 / r^2``.
    For even ``r``, ``B_r`` is an ``(r + 1) x (r + 1)`` symmetric kernel formed
    from the 1D footprint ``[0.5, 1, ..., 1, 0.5] / r`` so that it has an exact
    integer center pixel with zero half-pixel phase shift.
    """
    if isinstance(downsample_ratio, bool) or not isinstance(downsample_ratio, int) or downsample_ratio < 1:
        raise ValueError(f"downsample_ratio must be a positive integer, got {downsample_ratio!r}")

    if downsample_ratio == 1:
        return np.ones((1, 1), dtype=np.float32)

    if downsample_ratio % 2 == 1:
        tap = np.ones(downsample_ratio, dtype=np.float64) / float(downsample_ratio)
    else:
        tap = np.ones(downsample_ratio + 1, dtype=np.float64)
        tap[0] = 0.5
        tap[-1] = 0.5
        tap /= float(downsample_ratio)

    box_2d = np.outer(tap, tap)
    return _normalize_kernel(box_2d, allow_signed=False)


def build_system_psf(optics_psf: Array, downsample_ratio: int) -> Array:
    """Compose the full spatial system PSF ``K = P_optics * B_r``."""
    optics = np.asarray(optics_psf, dtype=np.float64)
    if optics.ndim != 2 or not np.all(np.isfinite(optics)):
        raise ValueError("optics_psf must be a finite 2D array")

    box_r = build_detector_box_kernel(downsample_ratio).astype(np.float64)
    system = convolve2d(optics, box_r, mode="full")
    allow_signed = bool(np.any(optics < 0))
    return _normalize_kernel(system, allow_signed=allow_signed)


def scale_psf_params_for_ratio(
    sigma: float,
    kernel_radius: int,
    downsample_ratio: int,
    *,
    reference_ratio: int = 4,
) -> tuple[float, int]:
    """Scale optical PSF ``(sigma, kernel_radius)`` proportionally with ``downsample_ratio``."""
    _validate_sigma(sigma)
    _validate_kernel_radius(kernel_radius)
    if downsample_ratio < 1 or reference_ratio < 1:
        raise ValueError("downsample_ratio and reference_ratio must be >= 1")

    scale = float(downsample_ratio) / float(reference_ratio)
    if scale <= 1.0:
        return float(sigma), int(kernel_radius)

    scaled_sigma = float(sigma) * scale
    scaled_radius = max(int(kernel_radius), int(np.ceil(kernel_radius * scale)))
    return scaled_sigma, scaled_radius


AVAILABLE_PSFS: dict[str, Callable[..., Array]] = {
    "gaussian": gaussian_psf,
    "kolmogorov": kolmogorov_psf,
    "airy": airy_psf,
    "moffat": moffat_psf,
    "sinc": sinc_psf,
    "lorentzian2": lorentzian_squared_psf,
    "hermite": hermite_psf,
    "parabolic": parabolic_psf,
    "gabor": gabor_psf,
    "delta": delta_function_psf,
}

_LEGACY_ACCEPTING_PSFS = {"kolmogorov", "airy", "sinc", "lorentzian2", "hermite", "gabor"}


def make_psf(
    name: str,
    sigma: float,
    kernel_radius: int,
    *,
    legacy_v1: bool = False,
    **kwargs,
) -> Array:
    """Construct an optical PSF by name."""
    key = name.strip().lower()
    if key not in AVAILABLE_PSFS:
        valid = ", ".join(sorted(AVAILABLE_PSFS))
        raise UnsupportedPSFError(f"Unknown PSF {name!r}. Available PSFs: {valid}")

    fn = AVAILABLE_PSFS[key]
    if legacy_v1 and key in _LEGACY_ACCEPTING_PSFS:
        return fn(sigma=sigma, kernel_radius=kernel_radius, legacy_v1=True, **kwargs)
    return fn(sigma=sigma, kernel_radius=kernel_radius, **kwargs)
