# Author: Ritik Shah

"""Spectral degradation pipeline for HyperBench."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .preprocessing import add_awgn_by_snr, normalize_image, validate_hsi
from .srf import (
    apply_srf_matrix,
    build_gaussian_srf,
    get_srf_band_specs,
    resolve_scene_wavelengths,
    validate_srf_matrix,
)


Array = np.ndarray


def spectral_degradation(
    image: Array,
    snr_db: float,
    *,
    num_bands: int = 4,
    fwhm_factor: float = 4.2,
    user_srf: Array | None = None,
    wavelengths: Optional[Array] = None,
    scene_name: Optional[str] = None,
    wavelength_mode: str = "physical",
    min_srf_coverage: float = 0.80,
    allow_panchromatic: bool = True,
    normalize: bool = True,
    lower_percentile: float = 1.0,
    upper_percentile: float = 99.0,
    rng: np.random.Generator | None = None,
) -> tuple[Array, Array, Array | None, Array | None]:
    """Apply the full spectral degradation pipeline to generate ``HR_MSI``."""
    work = validate_hsi(image)

    if normalize:
        work = normalize_image(
            work,
            lower_percentile=lower_percentile,
            upper_percentile=upper_percentile,
        )

    _, _, num_hsi_bands = work.shape

    if user_srf is not None:
        srf = validate_srf_matrix(user_srf, num_hsi_bands=num_hsi_bands)
        band_specs = None
        resolved_wl = resolve_scene_wavelengths(
            num_hsi_bands,
            scene_name=scene_name,
            wavelengths=wavelengths,
        )
    else:
        band_specs = get_srf_band_specs(num_bands, allow_panchromatic=allow_panchromatic)
        srf, resolved_wl = build_gaussian_srf(
            num_hsi_bands=num_hsi_bands,
            band_specs=band_specs,
            fwhm_factor=fwhm_factor,
            wavelengths=wavelengths,
            scene_name=scene_name,
            wavelength_mode=wavelength_mode,
            min_coverage=min_srf_coverage,
        )

    degraded_msi = apply_srf_matrix(work, srf)
    if not (np.isinf(snr_db) and snr_db > 0):
        degraded_msi = add_awgn_by_snr(degraded_msi, snr_db, rng=rng)

    return (
        degraded_msi.astype(np.float32),
        srf.astype(np.float32),
        None if band_specs is None else band_specs.astype(np.float32),
        None if resolved_wl is None else resolved_wl.astype(np.float32),
    )
