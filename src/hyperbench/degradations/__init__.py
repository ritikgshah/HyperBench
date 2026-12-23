# Author: Ritik Shah

"""Degradation primitives for HyperBench."""

from .preprocessing import add_awgn_by_snr, normalize_image, validate_hsi
from .psf import (
    AVAILABLE_PSFS,
    airy_psf,
    build_detector_box_kernel,
    build_system_psf,
    delta_function_psf,
    gabor_psf,
    gaussian_psf,
    hermite_psf,
    kolmogorov_psf,
    lorentzian_squared_psf,
    make_psf,
    moffat_psf,
    parabolic_psf,
    scale_psf_params_for_ratio,
    sinc_psf,
)
from .spatial import apply_psf, crop_scene_to_multiple, downsample_image, spatial_degradation
from .spectral import spectral_degradation
from .srf import (
    ALL_SRF_BAND_COUNTS,
    SUPPORTED_SRF_BAND_COUNTS,
    apply_srf_matrix,
    build_gaussian_srf,
    check_srf_wavelength_coverage,
    compute_srf_band_coverages,
    get_srf_band_specs,
    resolve_scene_wavelengths,
    validate_srf_matrix,
)

__all__ = [
    "AVAILABLE_PSFS",
    "SUPPORTED_SRF_BAND_COUNTS",
    "ALL_SRF_BAND_COUNTS",
    "validate_hsi",
    "normalize_image",
    "add_awgn_by_snr",
    "make_psf",
    "gaussian_psf",
    "kolmogorov_psf",
    "airy_psf",
    "moffat_psf",
    "sinc_psf",
    "lorentzian_squared_psf",
    "hermite_psf",
    "parabolic_psf",
    "gabor_psf",
    "delta_function_psf",
    "build_detector_box_kernel",
    "build_system_psf",
    "scale_psf_params_for_ratio",
    "get_srf_band_specs",
    "resolve_scene_wavelengths",
    "compute_srf_band_coverages",
    "check_srf_wavelength_coverage",
    "build_gaussian_srf",
    "validate_srf_matrix",
    "apply_srf_matrix",
    "crop_scene_to_multiple",
    "apply_psf",
    "downsample_image",
    "spatial_degradation",
    "spectral_degradation",
]
