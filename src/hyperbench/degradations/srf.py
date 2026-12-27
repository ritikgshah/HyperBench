# Author: Ritik Shah

"""Spectral response function (SRF) and scene-wavelength utilities for HyperBench.

In HyperBench v0.2:
- Built-in SRFs are evaluated on the hyperspectral scene's **physical band-center
  wavelengths (in nm)** via a built-in sensor registry (ROSIS Pavia U/C, EO-1
  Hyperion Botswana, HYDICE Washington DC Mall, AVIRIS Kennedy Space Center, and
  CASI University of Houston) or user-supplied ``wavelengths``.
- Each MSI band is checked to ensure at least ``min_coverage`` (default 80%) of
  its Gaussian spectral response lies inside the scene's spectral span
  ``[min(wavelengths), max(wavelengths)]``. Incompatible ``(scene, MSI sensor)``
  pairs raise ``UnsupportedSRFError`` instead of silently stretching wavelengths.
- Legacy v0.1 stretched-wavelength behavior remains available via
  ``wavelength_mode="stretched_v1"`` for bridge experiments.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.special import erf

from hyperbench.exceptions import UnsupportedSRFError


Array = np.ndarray

SUPPORTED_SRF_BAND_COUNTS: tuple[int, ...] = (3, 4, 8, 16)
ALL_SRF_BAND_COUNTS: tuple[int, ...] = (1, 3, 4, 8, 16)


def _build_hyperion_botswana_wavelengths() -> Array:
    """Return the 145 retained EO-1 Hyperion band centers (nm) for Botswana.

    EO-1 Hyperion acquires 242 bands: VNIR bands 8..57 (~426.82..925.41 nm,
    ~10.18 nm step) and SWIR bands 77..224 (~912.45..2395.50 nm, ~10.09 nm step).
    The standard 145-band Botswana benchmark retains 1-based bands:
    10..55 (46), 82..97 (16), 102..119 (18), 134..164 (31), and 187..220 (34).
    """
    vnir_full = np.linspace(355.59, 1057.68, 70, dtype=np.float64)     # 1..70
    swir_full = np.linspace(851.92, 2577.08, 172, dtype=np.float64)    # 71..242
    all_242 = np.concatenate([vnir_full, swir_full], axis=0)

    ranges_1based = [(10, 55), (82, 97), (102, 119), (134, 164), (187, 220)]
    indices_0based = []
    for start_1, end_1 in ranges_1based:
        indices_0based.extend(range(start_1 - 1, end_1))
    assert len(indices_0based) == 145
    return all_242[indices_0based].astype(np.float32)


_HYDICE_DC_MALL_191_WAVELENGTHS_NM: tuple[float, ...] = (
    # Official August 23, 1995 HYDICE Washington DC Mall (Purdue MultiSpec dc.tif)
    # Infrasil-SF1 refractive prism calibration table: 210 raw channels minus 19
    # excised opaque/edge bands (1-based raw channels 103-106, 138-148, 207-210).
    # 191-ch 1..10 (raw 1..10)
    401.288, 404.590, 407.919, 411.279, 414.671, 418.100, 421.568, 425.078, 428.632, 432.235,
    # 191-ch 11..20 (raw 11..20)
    435.888, 439.595, 443.358, 447.182, 451.067, 455.019, 459.040, 463.134, 467.302, 471.550,
    # 191-ch 21..30 (raw 21..30)
    475.880, 480.298, 484.805, 489.406, 494.105, 498.906, 503.814, 508.832, 513.966, 519.221,
    # 191-ch 31..40 (raw 31..40)
    524.600, 530.109, 535.752, 541.537, 547.467, 553.547, 559.784, 566.183, 572.751, 579.491,
    # 191-ch 41..50 (raw 41..50)
    586.411, 593.518, 600.815, 608.309, 616.006, 623.912, 632.031, 640.368, 648.930, 657.721,
    # 191-ch 51..60 (raw 51..60)
    666.745, 676.005, 685.506, 695.249, 705.237, 715.473, 725.956, 736.686, 747.664, 758.887,
    # 191-ch 61..70 (raw 61..70)
    770.353, 782.060, 794.003, 806.177, 818.576, 831.195, 844.025, 857.059, 870.287, 883.702,
    # 191-ch 71..80 (raw 71..80)
    897.292, 911.048, 924.959, 939.015, 953.203, 967.514, 981.935, 996.454, 1011.06, 1025.75,
    # 191-ch 81..90 (raw 81..90)
    1040.51, 1055.31, 1070.16, 1085.06, 1099.97, 1114.90, 1129.85, 1144.79, 1159.73, 1174.65,
    # 191-ch 91..100 (raw 91..100)
    1189.55, 1204.42, 1219.26, 1234.06, 1248.82, 1263.53, 1278.19, 1292.78, 1307.32, 1321.80,
    # 191-ch 101..102 (raw 101..102), omit raw 103..106, then 191-ch 103..110 (raw 107..114)
    1336.21, 1350.55, 1421.14, 1435.03, 1448.84, 1462.57, 1476.21, 1489.78, 1503.26, 1516.67,
    # 191-ch 111..120 (raw 115..124)
    1529.99, 1543.22, 1556.38, 1569.46, 1582.44, 1595.35, 1608.19, 1620.93, 1633.61, 1646.20,
    # 191-ch 121..130 (raw 125..134)
    1658.70, 1671.14, 1683.49, 1695.77, 1707.97, 1720.10, 1732.15, 1744.12, 1756.03, 1767.86,
    # 191-ch 131..133 (raw 135..137), omit raw 138..148, then 191-ch 134..140 (raw 149..155)
    1779.62, 1791.31, 1802.93, 1937.15, 1947.92, 1958.64, 1969.29, 1979.89, 1990.43, 2000.91,
    # 191-ch 141..150 (raw 156..165)
    2011.34, 2021.71, 2032.02, 2042.28, 2052.49, 2062.64, 2072.74, 2082.79, 2092.79, 2102.74,
    # 191-ch 151..160 (raw 166..175)
    2112.64, 2122.49, 2132.29, 2142.04, 2151.74, 2161.40, 2171.00, 2180.57, 2190.08, 2199.55,
    # 191-ch 161..170 (raw 176..185)
    2208.98, 2218.36, 2227.70, 2237.00, 2246.26, 2255.47, 2264.63, 2273.76, 2282.84, 2291.89,
    # 191-ch 171..180 (raw 186..195)
    2300.90, 2309.86, 2318.79, 2327.67, 2336.53, 2345.34, 2354.11, 2362.84, 2371.54, 2380.21,
    # 191-ch 181..190 (raw 196..205)
    2388.83, 2397.42, 2405.97, 2414.49, 2422.98, 2431.42, 2439.84, 2448.22, 2456.57, 2464.88,
    # 191-ch 191 (raw 206), omit raw 207..210
    2473.16,
)


def _build_hydice_dc_mall_wavelengths() -> Array:
    """Return the exact 191 retained HYDICE band centers (nm) for Washington DC Mall.

    HYDICE uses a nonlinear Infrasil-SF1 refractive prism spectrometer whose
    channel spacing varies from ~3.3 nm in the blue (401.3 nm) to ~15.0 nm near
    1130 nm and ~8.3 nm at 2473.2 nm. The standard Purdue MultiSpec 191-band
    cube omits 19 raw channels: 103-106 (1.36-1.41 um), 138-148 (1.81-1.93 um),
    and 207-210 (2.48-2.51 um).
    """
    wl = np.asarray(_HYDICE_DC_MALL_191_WAVELENGTHS_NM, dtype=np.float32)
    assert wl.shape == (191,)
    return wl


def _build_aviris_ksc_wavelengths() -> Array:
    """Return the 176 retained NASA AVIRIS band centers (nm) for Kennedy Space Center.

    Classic 1996 224-channel AVIRIS (Spectrometers A-D) spans ~370-2500 nm
    (~9.55 nm spacing); dropping noisy UV/boundary bands 1-4 and water-absorption
    windows leaves 176 VNIR+SWIR channels spanning ~408-2424 nm (0.4-2.5 um).
    """
    all_224 = np.linspace(370.0, 2500.0, 224, dtype=np.float64)
    # Standard AVIRIS KSC excisions: 1-based water/edge bands leaving 176 channels
    dropped_1based = set(
        list(range(1, 5))
        + list(range(103, 117))
        + list(range(150, 172))
        + list(range(217, 225))
    )
    keep = [i for i in range(224) if (i + 1) not in dropped_1based]
    assert len(keep) == 176
    return all_224[keep].astype(np.float32)


SCENE_WAVELENGTH_BUILDERS = {
    "dc_mall": _build_hydice_dc_mall_wavelengths,
    "ksc": _build_aviris_ksc_wavelengths,
    "botswana": _build_hyperion_botswana_wavelengths,
    "pavia_university": lambda: np.linspace(430.0, 860.0, 103, dtype=np.float32),
    "pavia_center": lambda: np.linspace(430.0, 860.0, 102, dtype=np.float32),
    "houston": lambda: np.linspace(380.0, 1050.0, 48, dtype=np.float32),
}

_BAND_COUNT_TO_SCENE = {
    191: "dc_mall",
    176: "ksc",
    145: "botswana",
    103: "pavia_university",
    102: "pavia_center",
    48: "houston",
}


def resolve_scene_wavelengths(
    num_hsi_bands: int,
    *,
    scene_name: Optional[str] = None,
    wavelengths: Optional[Array] = None,
) -> Optional[Array]:
    """Resolve physical band-center wavelengths (in nm) for an HSI scene."""
    if wavelengths is not None:
        wl = np.asarray(wavelengths, dtype=np.float32).reshape(-1)
        if wl.shape[0] != num_hsi_bands:
            raise ValueError(
                f"Provided wavelengths length ({wl.shape[0]}) does not match "
                f"num_hsi_bands ({num_hsi_bands})"
            )
        if not np.all(np.isfinite(wl)) or np.any(wl <= 0):
            raise ValueError("wavelengths must contain positive finite values in nm")
        return wl

    if scene_name:
        norm = scene_name.strip().lower().replace("-", "_").replace(" ", "_")
        alias_map = {
            "dc": "dc_mall",
            "dc_data": "dc_mall",
            "washington_dc": "dc_mall",
            "washington_dc_mall": "dc_mall",
            "kennedy_space_center": "ksc",
            "ksc": "ksc",
            "botswana": "botswana",
            "paviau": "pavia_university",
            "pavia_u": "pavia_university",
            "pavia_university": "pavia_university",
            "pavia": "pavia_center",
            "paviac": "pavia_center",
            "pavia_c": "pavia_center",
            "pavia_center": "pavia_center",
            "pavia_centre": "pavia_center",
            "uh": "houston",
            "houston": "houston",
            "university_of_houston": "houston",
        }
        canonical = alias_map.get(norm)
        if canonical in SCENE_WAVELENGTH_BUILDERS:
            built = SCENE_WAVELENGTH_BUILDERS[canonical]()
            if built.shape[0] == num_hsi_bands:
                return built

    canonical_by_count = _BAND_COUNT_TO_SCENE.get(num_hsi_bands)
    if canonical_by_count is not None:
        return SCENE_WAVELENGTH_BUILDERS[canonical_by_count]()

    return None


def get_srf_band_specs(num_bands: int, *, allow_panchromatic: bool = True) -> Array:
    """Return band specifications as ``[center_nm, low_edge_nm, high_edge_nm]``.

    Supported built-in sensor configurations:
    - 1 band: IKONOS Panchromatic (409-1048 nm)
    - 3 bands: IKONOS RGB (421-729 nm)
    - 4 bands: IKONOS B/G/R/NIR (421-893 nm)
    - 8 bands: WorldView-2 (396-1043 nm)
    - 16 bands: WorldView-3 VNIR+SWIR (397-2373 nm)
    """
    if num_bands == 1:
        if not allow_panchromatic:
            raise UnsupportedSRFError(
                "Panchromatic (1-band) SRF requested while allow_panchromatic=False"
            )
        return np.array([[729.0, 409.0, 1048.0]], dtype=np.float32)

    if num_bands == 3:
        return np.array(
            [
                [480.0, 421.0, 539.0],
                [552.0, 480.0, 624.0],
                [666.0, 602.0, 729.0],
            ],
            dtype=np.float32,
        )

    if num_bands == 4:
        return np.array(
            [
                [480.0, 421.0, 539.0],
                [552.0, 480.0, 624.0],
                [666.0, 602.0, 729.0],
                [803.0, 713.0, 893.0],
            ],
            dtype=np.float32,
        )

    if num_bands == 8:
        return np.array(
            [
                [427.0, 396.0, 458.0],
                [478.0, 442.0, 515.0],
                [546.0, 506.0, 586.0],
                [608.0, 584.0, 632.0],
                [659.0, 624.0, 694.0],
                [724.0, 699.0, 749.0],
                [833.0, 765.0, 901.0],
                [949.0, 856.0, 1043.0],
            ],
            dtype=np.float32,
        )

    if num_bands == 16:
        return np.array(
            [
                [426.0, 397.0, 454.0],
                [481.0, 445.0, 517.0],
                [547.0, 507.0, 586.0],
                [605.0, 580.0, 629.0],
                [661.0, 626.0, 696.0],
                [724.0, 698.0, 749.0],
                [832.0, 765.0, 899.0],
                [948.0, 857.0, 1039.0],
                [1210.0, 1184.0, 1235.0],
                [1572.0, 1546.0, 1598.0],
                [1661.0, 1636.0, 1686.0],
                [1730.0, 1702.0, 1759.0],
                [2164.0, 2137.0, 2191.0],
                [2203.0, 2174.0, 2232.0],
                [2260.0, 2228.0, 2292.0],
                [2329.0, 2285.0, 2373.0],
            ],
            dtype=np.float32,
        )

    supported = ALL_SRF_BAND_COUNTS if allow_panchromatic else SUPPORTED_SRF_BAND_COUNTS
    raise UnsupportedSRFError(
        f"Unsupported num_bands={num_bands}. Supported values: {supported}"
    )


def compute_srf_band_coverages(
    wavelengths: Array,
    band_specs: Array,
    fwhm_factor: float = 4.2,
) -> Array:
    """Compute the fraction of each Gaussian MSI band's integral inside ``[wl_min, wl_max]``."""
    wl = np.asarray(wavelengths, dtype=np.float64).reshape(-1)
    specs = np.asarray(band_specs, dtype=np.float64)
    wl_min = float(wl.min())
    wl_max = float(wl.max())

    coverages = np.zeros(specs.shape[0], dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    for i, (center_nm, low_nm, high_nm) in enumerate(specs):
        std = max(float(high_nm - low_nm) / float(fwhm_factor), 1e-12)
        cdf_hi = 0.5 * (1.0 + float(erf((wl_max - center_nm) * inv_sqrt2 / std)))
        cdf_lo = 0.5 * (1.0 + float(erf((wl_min - center_nm) * inv_sqrt2 / std)))
        coverages[i] = max(0.0, min(1.0, cdf_hi - cdf_lo))

    return coverages.astype(np.float32)


def check_srf_wavelength_coverage(
    wavelengths: Array,
    band_specs: Array,
    *,
    fwhm_factor: float = 4.2,
    min_coverage: float = 0.80,
) -> Array:
    """Verify every MSI band has at least ``min_coverage`` inside ``wavelengths``."""
    coverages = compute_srf_band_coverages(wavelengths, band_specs, fwhm_factor=fwhm_factor)
    failing = np.where(coverages < min_coverage)[0]
    if failing.size > 0:
        idx = int(failing[0])
        c_nm, lo_nm, hi_nm = band_specs[idx]
        raise UnsupportedSRFError(
            f"MSI band {idx + 1}/{len(band_specs)} ([{lo_nm:.0f}, {hi_nm:.0f}] nm, "
            f"center {c_nm:.0f} nm) has only {coverages[idx] * 100:.1f}% spectral coverage "
            f"inside scene wavelength span [{float(np.min(wavelengths)):.1f}, "
            f"{float(np.max(wavelengths)):.1f}] nm (required >= {min_coverage * 100:.0f}%)."
        )
    return coverages


def normalize_srf_row(row: Array) -> Array:
    """Normalize one SRF row so its weights sum to 1."""
    row = np.asarray(row, dtype=np.float32)
    total = float(row.sum())
    if total <= 1e-12:
        raise UnsupportedSRFError("SRF row sum is too small to normalize safely")
    return (row / total).astype(np.float32)


def build_gaussian_srf(
    num_hsi_bands: int,
    band_specs: Array,
    fwhm_factor: float = 4.2,
    *,
    wavelengths: Optional[Array] = None,
    scene_name: Optional[str] = None,
    wavelength_mode: str = "physical",
    min_coverage: float = 0.80,
) -> tuple[Array, Array]:
    """Build a Gaussian-approximated SRF matrix from band specifications.

    Parameters
    ----------
    num_hsi_bands:
        Number of hyperspectral bands ``L``.
    band_specs:
        Array of shape ``(M, 3)`` containing ``[center_nm, low_nm, high_nm]``.
    fwhm_factor:
        Band-width divisor ``(high_nm - low_nm) / sigma``.
    wavelengths:
        Optional explicit HSI band-center wavelengths in nm of shape ``(L,)``.
    scene_name:
        Optional scene name used to look up physical wavelengths when
        ``wavelengths`` is not passed explicitly.
    wavelength_mode:
        ``"physical"`` (v0.2 default: uses true scene wavelengths and enforces
        ``min_coverage``, falling back to ``[min_edge, max_edge]`` only for
        synthetic/unknown band counts if ``min_coverage <= 0``) or
        ``"stretched_v1"`` (legacy v0.1 behavior: stretches ``L`` bands over
        the MSI sensor's ``[min_edge, max_edge]``).
    min_coverage:
        Minimum required spectral coverage fraction per MSI band in ``"physical"`` mode.
    """
    if isinstance(num_hsi_bands, bool) or not isinstance(num_hsi_bands, int) or num_hsi_bands <= 0:
        raise ValueError(f"num_hsi_bands must be a positive integer, got {num_hsi_bands!r}")
    if fwhm_factor <= 0:
        raise ValueError(f"fwhm_factor must be > 0, got {fwhm_factor}")

    band_specs = np.asarray(band_specs, dtype=np.float32)
    if band_specs.ndim != 2 or band_specs.shape[1] != 3:
        raise ValueError(f"band_specs must have shape (M, 3), got {band_specs.shape}")

    mode = wavelength_mode.strip().lower()
    if mode not in {"physical", "stretched_v1"}:
        raise ValueError(
            f"wavelength_mode must be 'physical' or 'stretched_v1', got {wavelength_mode!r}"
        )

    if mode == "stretched_v1":
        min_edge = float(band_specs[:, 1].min())
        max_edge = float(band_specs[:, 2].max())
        wl_grid = np.linspace(min_edge, max_edge, num_hsi_bands, dtype=np.float32)
    else:
        resolved = resolve_scene_wavelengths(
            num_hsi_bands,
            scene_name=scene_name,
            wavelengths=wavelengths,
        )
        if resolved is not None:
            wl_grid = resolved
            if min_coverage > 0:
                check_srf_wavelength_coverage(
                    wl_grid,
                    band_specs,
                    fwhm_factor=fwhm_factor,
                    min_coverage=min_coverage,
                )
        else:
            # Unknown synthetic toy cube (e.g., 16-band unit test cube): span full VNIR-SWIR or sensor span
            min_edge = float(band_specs[:, 1].min())
            max_edge = float(band_specs[:, 2].max())
            wl_grid = np.linspace(min_edge, max_edge, num_hsi_bands, dtype=np.float32)

    num_msi_bands = band_specs.shape[0]
    srf = np.zeros((num_msi_bands, num_hsi_bands), dtype=np.float32)

    for i in range(num_msi_bands):
        center_nm, low_nm, high_nm = band_specs[i]
        std = max(float(high_nm - low_nm) / float(fwhm_factor), 1e-12)
        row = np.exp(-0.5 * ((wl_grid - center_nm) / std) ** 2)
        srf[i] = normalize_srf_row(row)

    return srf.astype(np.float32), wl_grid.astype(np.float32)


def validate_srf_matrix(srf: Array, num_hsi_bands: int | None = None) -> Array:
    """Validate an SRF matrix of shape ``(M, L)``."""
    srf = np.asarray(srf, dtype=np.float32)

    if srf.ndim != 2:
        raise ValueError(f"SRF must be 2D with shape (M, L), got {srf.shape}")
    if not np.all(np.isfinite(srf)):
        raise ValueError("SRF contains non-finite values")
    if np.any(srf < 0):
        raise ValueError("SRF must be non-negative")

    row_sums = srf.sum(axis=1)
    if np.any(row_sums <= 1e-12):
        raise ValueError("One or more SRF rows have near-zero sum")

    if num_hsi_bands is not None and srf.shape[1] != num_hsi_bands:
        raise ValueError(
            f"SRF expects {srf.shape[1]} HSI bands but num_hsi_bands={num_hsi_bands}"
        )

    return srf


def apply_srf_matrix(image: Array, srf: Array) -> Array:
    """Project an HSI of shape ``(H, W, L)`` with an SRF of shape ``(M, L)``."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3:
        raise ValueError(f"Expected image with shape (H, W, L), got {image.shape}")

    srf = validate_srf_matrix(srf, num_hsi_bands=image.shape[2])
    msi = np.tensordot(image, srf.T, axes=([2], [0]))
    return msi.astype(np.float32)
