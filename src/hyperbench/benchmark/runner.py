# Author: Ritik Shah

"""Benchmark runner and cloud CPU/GPU split utilities for HyperBench."""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from hyperbench.adapters import BaseAdapter, ReconstructionInputs
from hyperbench.benchmark.case import BenchmarkCase, BenchmarkConfig, SyntheticCase
from hyperbench.benchmark.generator import generate_cases
from hyperbench.benchmark.results import BenchmarkResults, load_completed_case_ids
from hyperbench.degradations import (
    build_system_psf,
    crop_scene_to_multiple,
    make_psf,
    normalize_image,
    spatial_degradation,
    spectral_degradation,
)
from hyperbench.exceptions import UnsupportedSRFError
from hyperbench.io import load_hsi
from hyperbench.metrics import evaluate_metrics
from hyperbench.utils import (
    configure_logger,
    ensure_channel_last_hsi,
    get_logger,
    get_torch_device_info,
    log_benchmark_start,
    log_case_failure,
    log_case_start,
    log_case_success,
    make_rng,
    set_random_seed,
    validate_experiment_inputs,
    validate_prediction_shape,
)


Array = np.ndarray


def _resolve_psf_given_mode(raw: str) -> str:
    mode = str(raw).strip().lower()
    if mode == "blind":
        return "none"
    if mode not in {"system", "optics", "none"}:
        raise ValueError(
            f"psf_given_to_methods must be 'system', 'optics', or 'none' (got {raw!r})."
        )
    return mode


def _select_psf_for_method(
    psf_given_to_methods: str,
    *,
    optics_psf: Optional[Array],
    system_psf: Optional[Array],
) -> Optional[Array]:
    mode = _resolve_psf_given_mode(psf_given_to_methods)
    if mode == "none":
        return None
    if mode == "optics":
        return optics_psf
    return system_psf


def _prepare_gt_scene(scene: Array, case_or_cfg) -> Array:
    """Validate, crop to ``crop_scene_multiple``, and normalize ground-truth HSI once."""
    work = ensure_channel_last_hsi(scene, name="scene")
    mult = int(getattr(case_or_cfg, "crop_scene_multiple", 1) or 1)
    if mult > 1:
        work = crop_scene_to_multiple(work, mult)

    if getattr(case_or_cfg, "normalize_inputs", True):
        work = normalize_image(
            work,
            lower_percentile=float(getattr(case_or_cfg, "lower_percentile", 1.0)),
            upper_percentile=float(getattr(case_or_cfg, "upper_percentile", 99.0)),
        )
    return work.astype(np.float32)


def _detect_gpu_name() -> str:
    torch_info = get_torch_device_info()
    if torch_info.get("device_names"):
        return str(torch_info["device_names"][0])
    try:
        import tensorflow as tf  # type: ignore

        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            details = tf.config.experimental.get_device_details(gpus[0])
            return str(details.get("device_name", gpus[0].name))
    except Exception:
        pass
    return "cpu"


def _build_synthetic_case(
    case: BenchmarkCase,
    gt_hsi: Array,
    *,
    spatial_cache: Optional[Dict[Tuple[Any, ...], Tuple[Array, Array, Array, int]]] = None,
    spectral_cache: Optional[Dict[Tuple[Any, ...], Tuple[Array, Array, Optional[Array], Optional[Array]]]] = None,
) -> SyntheticCase:
    """Materialize one ``SyntheticCase`` from an already-normalized/cropped ``gt_hsi``."""
    validate_experiment_inputs(
        gt_hsi,
        downsample_ratio=case.downsample_ratio,
        num_msi_bands=case.msi_band_count,
        allow_panchromatic=case.allow_panchromatic,
        user_srf=case.user_srf,
    )

    scene_label = case.scene_name or Path(case.scene_path).stem

    # 1. Spectral degradation (cached per (c, spectral_snr, fwhm, wl_mode, seed))
    spec_key = (
        case.msi_band_count,
        case.spectral_snr_db,
        case.fwhm_factor,
        case.wavelength_mode,
        case.min_srf_coverage,
        case.seed,
        case.user_srf is None,
    )
    if spectral_cache is not None and spec_key in spectral_cache:
        hr_msi, srf, band_specs, wavelengths = spectral_cache[spec_key]
    else:
        rng_spectral = make_rng(case.seed + 1)
        hr_msi, srf, band_specs, wavelengths = spectral_degradation(
            image=gt_hsi,
            snr_db=case.spectral_snr_db,
            num_bands=case.msi_band_count,
            fwhm_factor=case.fwhm_factor,
            user_srf=case.user_srf,
            wavelengths=case.wavelengths,
            scene_name=scene_label,
            wavelength_mode=case.wavelength_mode,
            min_srf_coverage=case.min_srf_coverage,
            allow_panchromatic=case.allow_panchromatic,
            normalize=False,
            rng=rng_spectral,
        )
        if spectral_cache is not None and case.user_srf is None:
            spectral_cache[spec_key] = (hr_msi, srf, band_specs, wavelengths)

    # 2. Spatial degradation (cached per (psf_name, sigma, radius, r, spatial_snr, mode, seed))
    spat_key = (
        case.psf_name,
        case.psf_sigma,
        case.psf_kernel_radius,
        case.downsample_ratio,
        case.spatial_snr_db,
        case.downsample_mode,
        case.legacy_v1_psfs,
        case.seed,
        case.user_psf is None,
    )
    if spatial_cache is not None and spat_key in spatial_cache:
        lr_hsi, optics_psf, system_psf, sampling_offset = spatial_cache[spat_key]
    else:
        rng_spatial = make_rng(case.seed)
        if case.user_psf is not None:
            optics_psf = np.asarray(case.user_psf, dtype=np.float32)
        else:
            optics_psf = make_psf(
                case.psf_name,
                sigma=case.psf_sigma,
                kernel_radius=case.psf_kernel_radius,
                legacy_v1=case.legacy_v1_psfs,
            )

        system_psf = build_system_psf(optics_psf, case.downsample_ratio)
        sampling_offset = (
            case.downsample_ratio // 2 if case.downsample_mode == "system" else 0
        )

        lr_hsi = spatial_degradation(
            image=gt_hsi,
            psf=system_psf if case.downsample_mode == "system" else optics_psf,
            downsample_ratio=case.downsample_ratio,
            snr_db=case.spatial_snr_db,
            normalize=False,
            downsample_mode=case.downsample_mode,
            psf_is_system_psf=(case.downsample_mode == "system"),
            rng=rng_spatial,
        )
        if spatial_cache is not None and case.user_psf is None:
            spatial_cache[spat_key] = (lr_hsi, optics_psf, system_psf, sampling_offset)

    psf_for_method = _select_psf_for_method(
        case.psf_given_to_methods,
        optics_psf=optics_psf,
        system_psf=system_psf,
    )

    return SyntheticCase(
        case=case,
        gt_hsi=gt_hsi.astype(np.float32),
        lr_hsi=lr_hsi.astype(np.float32),
        hr_msi=hr_msi.astype(np.float32),
        srf=None if srf is None else srf.astype(np.float32),
        psf=None if psf_for_method is None else psf_for_method.astype(np.float32),
        optics_psf=None if optics_psf is None else optics_psf.astype(np.float32),
        system_psf=None if system_psf is None else system_psf.astype(np.float32),
        sampling_offset=int(sampling_offset),
        wavelengths=None if wavelengths is None else wavelengths.astype(np.float32),
        band_specs=None if band_specs is None else band_specs.astype(np.float32),
    )


def prepare_benchmark_cache(
    config: BenchmarkConfig,
    cache_dir: Optional[Union[str, Path]] = None,
) -> Path:
    """Pre-compute and save ``gt_hsi`` and all valid per-case degraded inputs on CPU."""
    target_dir = Path(cache_dir or config.cache_dir or "hyperbench_cache")
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_scene = load_hsi(config.scene_path, key=config.scene_key)
    gt_hsi = _prepare_gt_scene(raw_scene, config)
    np.savez_compressed(target_dir / "gt_hsi.npz", gt_hsi=gt_hsi)

    cases = generate_cases(config)
    spatial_cache: Dict[Tuple[Any, ...], Any] = {}
    spectral_cache: Dict[Tuple[Any, ...], Any] = {}
    manifest_cases: List[Dict[str, Any]] = []

    for case in cases:
        try:
            sc = _build_synthetic_case(
                case,
                gt_hsi,
                spatial_cache=spatial_cache,
                spectral_cache=spectral_cache,
            )
        except UnsupportedSRFError:
            if config.skip_incompatible_srf:
                continue
            raise

        case_file = target_dir / f"{case.case_id}.npz"
        save_kwargs: Dict[str, Any] = {
            "lr_hsi": sc.lr_hsi,
            "hr_msi": sc.hr_msi,
            "sampling_offset": np.array(sc.sampling_offset, dtype=np.int32),
        }
        if sc.srf is not None:
            save_kwargs["srf"] = sc.srf
        if sc.optics_psf is not None:
            save_kwargs["optics_psf"] = sc.optics_psf
        if sc.system_psf is not None:
            save_kwargs["system_psf"] = sc.system_psf
        if sc.wavelengths is not None:
            save_kwargs["wavelengths"] = sc.wavelengths
        if sc.band_specs is not None:
            save_kwargs["band_specs"] = sc.band_specs
        np.savez_compressed(case_file, **save_kwargs)

        manifest_cases.append(
            {
                "case_id": case.case_id,
                "psf_name": case.psf_name,
                "psf_sigma": case.psf_sigma,
                "psf_kernel_radius": case.psf_kernel_radius,
                "downsample_ratio": case.downsample_ratio,
                "msi_band_count": case.msi_band_count,
                "spatial_snr_db": case.spatial_snr_db,
                "spectral_snr_db": case.spectral_snr_db,
                "downsample_mode": case.downsample_mode,
                "wavelength_mode": case.wavelength_mode,
                "seed": case.seed,
            }
        )

    manifest = {
        "scene_name": config.scene_name or Path(config.scene_path).stem,
        "gt_shape": list(gt_hsi.shape),
        "num_valid_cases": len(manifest_cases),
        "cases": manifest_cases,
    }
    (target_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return target_dir


def _load_synthetic_case_from_cache(
    case: BenchmarkCase,
    gt_hsi: Array,
    cache_dir: Path,
) -> Optional[SyntheticCase]:
    case_file = cache_dir / f"{case.case_id}.npz"
    if not case_file.exists():
        return None
    with np.load(case_file) as data:
        lr_hsi = data["lr_hsi"].astype(np.float32)
        hr_msi = data["hr_msi"].astype(np.float32)
        srf = data["srf"].astype(np.float32) if "srf" in data else None
        optics_psf = data["optics_psf"].astype(np.float32) if "optics_psf" in data else None
        system_psf = data["system_psf"].astype(np.float32) if "system_psf" in data else None
        wavelengths = data["wavelengths"].astype(np.float32) if "wavelengths" in data else None
        band_specs = data["band_specs"].astype(np.float32) if "band_specs" in data else None
        sampling_offset = int(data["sampling_offset"]) if "sampling_offset" in data else 0

    psf_for_method = _select_psf_for_method(
        case.psf_given_to_methods,
        optics_psf=optics_psf,
        system_psf=system_psf,
    )
    return SyntheticCase(
        case=case,
        gt_hsi=gt_hsi,
        lr_hsi=lr_hsi,
        hr_msi=hr_msi,
        srf=srf,
        psf=psf_for_method,
        optics_psf=optics_psf,
        system_psf=system_psf,
        sampling_offset=sampling_offset,
        wavelengths=wavelengths,
        band_specs=band_specs,
    )


def _make_result_row_base(
    synthetic_case: SyntheticCase,
    adapter: BaseAdapter,
    config: BenchmarkConfig,
    *,
    clipped_fraction: float = 0.0,
    gpu_name: str = "cpu",
) -> Dict[str, Any]:
    case = synthetic_case.case
    scene_name = case.scene_name or Path(case.scene_path).stem

    row: Dict[str, Any] = {
        "case_id": case.case_id,
        "scene_name": scene_name,
        "shape_policy": adapter.config.get("shape_policy"),
        "method_name": adapter.config.get("adapter_name"),
        "psf_name": case.psf_name,
        "sigma": case.psf_sigma,
        "kernel_size": 2 * case.psf_kernel_radius + 1,
        "downsample_mode": case.downsample_mode,
        "psf_given_to_methods": case.psf_given_to_methods,
        "wavelength_mode": case.wavelength_mode,
        "downsampling_ratio": case.downsample_ratio,
        "msi_band_count": case.msi_band_count,
        "spatial_snr": case.spatial_snr_db,
        "spectral_snr": case.spectral_snr_db,
        "fwhm_factor": case.fwhm_factor,
        "seed": case.seed,
        "gt_shape": tuple(int(x) for x in synthetic_case.gt_hsi.shape),
        "lr_hsi_shape": tuple(int(x) for x in synthetic_case.lr_hsi.shape),
        "hr_msi_shape": tuple(int(x) for x in synthetic_case.hr_msi.shape),
        "prediction_clipped": bool(config.clip_prediction_to_unit_interval),
        "prediction_clipped_fraction": float(clipped_fraction),
        "prediction_clip_min": float(config.prediction_clip_min),
        "prediction_clip_max": float(config.prediction_clip_max),
        "gpu_name": gpu_name,
    }

    static_stats = adapter.csv_metadata
    if static_stats:
        row.update(static_stats)

    return row


def _make_case_log_metadata(case: BenchmarkCase) -> Dict[str, Any]:
    return {
        "psf": case.psf_name,
        "sigma": case.psf_sigma,
        "kernel": case.psf_kernel_radius,
        "r": case.downsample_ratio,
        "c": case.msi_band_count,
        "snr_spatial": case.spatial_snr_db,
        "snr_spectral": case.spectral_snr_db,
        "seed": case.seed,
    }


def _split_prediction_and_stats(result: Any):
    if isinstance(result, tuple):
        if len(result) != 2 or not isinstance(result[1], dict):
            raise ValueError(
                "Adapters may return either prediction or (prediction, stats_dict)."
            )
        return result[0], result[1]
    return result, {}


def _sanitize_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
    clean = {}
    for key, value in stats.items():
        if isinstance(value, np.generic):
            clean[key] = value.item()
        else:
            clean[key] = value
    return clean


def _clip_prediction_if_needed(
    prediction: Array,
    config: BenchmarkConfig,
) -> Tuple[Array, float]:
    """Clip prediction if enabled and report the fraction of voxels modified."""
    prediction = np.asarray(prediction, dtype=np.float32)

    out_of_bounds = (prediction < config.prediction_clip_min) | (
        prediction > config.prediction_clip_max
    )
    frac = float(np.mean(out_of_bounds)) if prediction.size > 0 else 0.0

    if config.clip_prediction_to_unit_interval:
        prediction = np.clip(
            prediction,
            config.prediction_clip_min,
            config.prediction_clip_max,
        )
        return prediction, frac

    return prediction, 0.0


def run_benchmark(
    adapter: BaseAdapter,
    config: BenchmarkConfig,
    logger: Optional[logging.Logger] = None,
    log_level: int = logging.INFO,
    log_file: Optional[Union[str, Path]] = None,
    *,
    case_start_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    case_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> BenchmarkResults:
    """Execute a HyperBench benchmark sweep."""
    if not isinstance(adapter, BaseAdapter):
        raise ValueError(
            "adapter must be an instance of BaseAdapter, got {}".format(
                type(adapter).__name__
            )
        )

    if logger is None:
        logger = get_logger()
        configure_logger(logger, level=log_level, log_file=log_file)
    else:
        logger.setLevel(log_level)

    cache_dir = Path(config.cache_dir) if config.cache_dir is not None else None
    save_pred_dir = (
        Path(config.save_predictions_dir)
        if config.save_predictions_dir is not None
        else None
    )
    if save_pred_dir is not None:
        save_pred_dir.mkdir(parents=True, exist_ok=True)

    if cache_dir is not None and (cache_dir / "gt_hsi.npz").exists():
        logger.info("Loading pre-cached GT HSI from '%s'.", cache_dir / "gt_hsi.npz")
        with np.load(cache_dir / "gt_hsi.npz") as z:
            gt_hsi = z["gt_hsi"].astype(np.float32)
    else:
        logger.info(
            "Loading scene from '%s'%s",
            config.scene_path,
            "" if config.scene_key is None else " with key '{}'".format(config.scene_key),
        )
        raw_scene = load_hsi(config.scene_path, key=config.scene_key)
        gt_hsi = _prepare_gt_scene(raw_scene, config)

    cases = generate_cases(config)
    csv_path = Path(config.output_csv_path)

    completed_ids = set()
    if config.save_csv:
        if config.overwrite_csv_on_start and csv_path.exists():
            csv_path.unlink()
        elif config.resume and csv_path.exists():
            completed_ids = load_completed_case_ids(csv_path)
            logger.info("Resume active: skipping %d completed cases.", len(completed_ids))

    gpu_name = _detect_gpu_name()
    spatial_cache: Dict[Tuple[Any, ...], Any] = {}
    spectral_cache: Dict[Tuple[Any, ...], Any] = {}

    log_benchmark_start(
        logger,
        num_cases=len(cases),
        adapter_name=adapter.name,
    )

    results = BenchmarkResults()

    for case in cases:
        if config.resume and case.case_id in completed_ids:
            if save_pred_dir is None or (save_pred_dir / f"{case.case_id}.npz").exists():
                continue

        synthetic_case = None
        inputs = None
        prediction = None
        metric_values = None

        # Per-case seeding so method training never depends on case ordering
        set_random_seed(case.seed, deterministic=config.deterministic_ops)
        start_time = time.perf_counter()

        try:
            if cache_dir is not None and (cache_dir / "manifest.json").exists():
                synthetic_case = _load_synthetic_case_from_cache(case, gt_hsi, cache_dir)
                if synthetic_case is None:
                    # Incompatible SRF skipped during cache preparation
                    continue
            else:
                try:
                    synthetic_case = _build_synthetic_case(
                        case,
                        gt_hsi,
                        spatial_cache=spatial_cache,
                        spectral_cache=spectral_cache,
                    )
                except UnsupportedSRFError as srf_exc:
                    if config.skip_incompatible_srf:
                        logger.info(
                            "Skipping incompatible (scene, c=%d) case %s: %s",
                            case.msi_band_count,
                            case.case_id,
                            srf_exc,
                        )
                        continue
                    raise

            log_case_start(
                logger,
                case.case_id,
                metadata=_make_case_log_metadata(case),
            )

            scene_label = case.scene_name or Path(case.scene_path).stem
            if case_start_callback is not None:
                case_start_callback(
                    {
                        "case_id": case.case_id,
                        "scene_name": scene_label,
                        "method_name": adapter.name,
                        "psf_name": case.psf_name,
                        "psf_given_to_methods": case.psf_given_to_methods,
                        "downsampling_ratio": case.downsample_ratio,
                        "msi_band_count": case.msi_band_count,
                        "spatial_snr": case.spatial_snr_db,
                        "spectral_snr": case.spectral_snr_db,
                    }
                )
            psf_mode_resolved = _resolve_psf_given_mode(case.psf_given_to_methods)
            is_psf_blind = psf_mode_resolved == "none"
            inputs = ReconstructionInputs(
                lr_hsi=synthetic_case.lr_hsi,
                hr_msi=synthetic_case.hr_msi,
                srf=synthetic_case.srf,
                psf=(None if is_psf_blind else synthetic_case.psf),
                metadata={
                    **case.metadata,
                    "case_id": case.case_id,
                    "scene_path": str(case.scene_path),
                    "scene_key": case.scene_key,
                    "scene_name": scene_label,
                    "target_shape": tuple(int(x) for x in synthetic_case.gt_hsi.shape),
                    "downsample_ratio": case.downsample_ratio,
                    "msi_band_count": case.msi_band_count,
                    "spatial_snr_db": case.spatial_snr_db,
                    "spectral_snr_db": case.spectral_snr_db,
                    "psf_name": (None if is_psf_blind else case.psf_name),
                    "psf_sigma": (None if is_psf_blind else case.psf_sigma),
                    "psf_kernel_radius": (None if is_psf_blind else case.psf_kernel_radius),
                    "downsample_mode": case.downsample_mode,
                    "psf_given_to_methods": psf_mode_resolved,
                    "sampling_offset": (None if is_psf_blind else synthetic_case.sampling_offset),
                    "optics_psf": (None if is_psf_blind else synthetic_case.optics_psf),
                    "system_psf": (None if is_psf_blind else synthetic_case.system_psf),
                    "wavelengths": synthetic_case.wavelengths,
                    "band_specs": synthetic_case.band_specs,
                    "fwhm_factor": case.fwhm_factor,
                    "seed": case.seed,
                },
            )

            adapter_result = adapter.predict(inputs)
            prediction, row_stats = _split_prediction_and_stats(adapter_result)
            row_stats = _sanitize_stats(row_stats)

            # Synchronously crop GT when adapter uses shape_policy="crop"
            gt_for_eval = synthetic_case.gt_hsi
            if adapter.shape_policy == "crop" and adapter._last_cropped_hr_hw is not None:
                ch, cw = adapter._last_cropped_hr_hw
                gt_for_eval = gt_for_eval[:ch, :cw, :]

            prediction = validate_prediction_shape(
                prediction,
                gt_for_eval,
                prediction_name="prediction",
                reference_name="gt_hsi",
            )

            prediction, clipped_fraction = _clip_prediction_if_needed(prediction, config)

            if save_pred_dir is not None:
                # Use uncompressed ZIP_STORED (.npz) for IEEE-754 float32 cubes:
                # avoids 15-18s/case single-threaded zlib CPU stall while keeping identical np.load() format.
                np.savez(
                    save_pred_dir / f"{case.case_id}.npz",
                    prediction=prediction.astype(np.float32),
                )

            if config.compute_metrics:
                metric_values = evaluate_metrics(
                    gt_for_eval,
                    prediction,
                    metrics=config.metrics,
                    downsample_ratio=case.downsample_ratio,
                    legacy_v1=config.legacy_v1_metrics,
                )
            else:
                metric_values = {}

            runtime_seconds = time.perf_counter() - start_time

            row = _make_result_row_base(
                synthetic_case,
                adapter,
                config,
                clipped_fraction=clipped_fraction,
                gpu_name=gpu_name,
            )
            row["gt_shape"] = tuple(int(x) for x in gt_for_eval.shape)
            if row_stats:
                row.update(row_stats)
            if metric_values:
                row.update(metric_values)
            row["status"] = "success"
            row["error"] = ""
            row["runtime_seconds"] = runtime_seconds

            results.add_row(row)

            if config.save_csv and config.flush_csv_after_each_case:
                results.append_row_to_csv(config.output_csv_path, row)

            log_case_success(
                logger,
                case.case_id,
                runtime_seconds=runtime_seconds,
                metrics=metric_values,
            )
            if case_callback is not None:
                case_callback(dict(row))

        except Exception as exc:
            runtime_seconds = time.perf_counter() - start_time

            if synthetic_case is not None:
                row = _make_result_row_base(
                    synthetic_case,
                    adapter,
                    config,
                    gpu_name=gpu_name,
                )
            else:
                row = {
                    "case_id": case.case_id,
                    "scene_name": case.scene_name or Path(case.scene_path).stem,
                    "shape_policy": adapter.config.get("shape_policy"),
                    "method_name": adapter.config.get("adapter_name"),
                    "psf_name": case.psf_name,
                    "sigma": case.psf_sigma,
                    "kernel_size": 2 * case.psf_kernel_radius + 1,
                    "downsample_mode": case.downsample_mode,
                    "psf_given_to_methods": case.psf_given_to_methods,
                    "wavelength_mode": case.wavelength_mode,
                    "downsampling_ratio": case.downsample_ratio,
                    "msi_band_count": case.msi_band_count,
                    "spatial_snr": case.spatial_snr_db,
                    "spectral_snr": case.spectral_snr_db,
                    "fwhm_factor": case.fwhm_factor,
                    "seed": case.seed,
                    "prediction_clipped": bool(config.clip_prediction_to_unit_interval),
                    "prediction_clipped_fraction": 0.0,
                    "prediction_clip_min": float(config.prediction_clip_min),
                    "prediction_clip_max": float(config.prediction_clip_max),
                    "gpu_name": gpu_name,
                }

            static_stats = adapter.csv_metadata
            if static_stats:
                row.update(static_stats)

            row["status"] = "failed"
            row["error"] = "{}: {}".format(type(exc).__name__, exc)
            row["runtime_seconds"] = runtime_seconds

            results.add_row(row)

            if config.save_csv and config.flush_csv_after_each_case:
                results.append_row_to_csv(config.output_csv_path, row)

            log_case_failure(
                logger,
                case.case_id,
                runtime_seconds=runtime_seconds,
                error=exc,
            )
            if case_callback is not None:
                case_callback(dict(row))

            if config.fail_fast:
                logger.exception("Fail-fast enabled; aborting benchmark run.")
                raise

        finally:
            metric_values = None
            prediction = None
            inputs = None
            synthetic_case = None

    if config.save_csv and not config.flush_csv_after_each_case:
        output_path = results.to_csv(config.output_csv_path)
        logger.info("Saved benchmark results to '%s'.", output_path)
    elif config.save_csv:
        logger.info(
            "Benchmark results were incrementally written to '%s'.",
            config.output_csv_path,
        )

    success_count = sum(1 for row in results.rows if row.get("status") == "success")
    failure_count = sum(1 for row in results.rows if row.get("status") == "failed")

    logger.info(
        "Benchmark run complete. total=%d success=%d failed=%d",
        len(results.rows),
        success_count,
        failure_count,
    )

    return results


def score_saved_predictions(
    config: BenchmarkConfig,
    predictions_dir: Union[str, Path],
    output_csv_path: Union[str, Path],
    *,
    timing_csv_path: Optional[Union[str, Path]] = None,
    include_legacy_v1_metrics: bool = False,
) -> BenchmarkResults:
    """Evaluate metrics on CPU from GPU-saved ``.npz`` predictions (0 GPU CUs)."""
    pred_dir = Path(predictions_dir)
    cache_dir = Path(config.cache_dir) if config.cache_dir is not None else None

    if cache_dir is not None and (cache_dir / "gt_hsi.npz").exists():
        with np.load(cache_dir / "gt_hsi.npz") as z:
            gt_hsi = z["gt_hsi"].astype(np.float32)
    else:
        raw_scene = load_hsi(config.scene_path, key=config.scene_key)
        gt_hsi = _prepare_gt_scene(raw_scene, config)

    timing_by_case: Dict[str, Dict[str, Any]] = {}
    if timing_csv_path is not None and Path(timing_csv_path).exists():
        with Path(timing_csv_path).open("r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cid = r.get("case_id")
                if cid:
                    timing_by_case[cid] = r

    cases_by_id = {c.case_id: c for c in generate_cases(config)}
    results = BenchmarkResults()

    for npz_file in sorted(pred_dir.glob("case_*.npz")):
        case_id = npz_file.stem
        case = cases_by_id.get(case_id)
        if case is None:
            continue

        with np.load(npz_file) as z:
            pred = z["prediction"].astype(np.float32)

        ch, cw, _ = pred.shape
        gt_eval = gt_hsi[:ch, :cw, :]

        m_v2 = evaluate_metrics(
            gt_eval,
            pred,
            metrics=config.metrics,
            downsample_ratio=case.downsample_ratio,
            legacy_v1=False,
        )

        row: Dict[str, Any] = dict(timing_by_case.get(case_id, {}))
        row.setdefault("case_id", case_id)
        row.setdefault("scene_name", case.scene_name or Path(case.scene_path).stem)
        row.setdefault("psf_name", case.psf_name)
        row.setdefault("downsampling_ratio", case.downsample_ratio)
        row.setdefault("msi_band_count", case.msi_band_count)
        row.update(m_v2)

        if include_legacy_v1_metrics:
            m_v1 = evaluate_metrics(
                gt_eval,
                pred,
                metrics=("psnr", "ssim", "ergas", "sam"),
                downsample_ratio=case.downsample_ratio,
                legacy_v1=True,
            )
            for k, v in m_v1.items():
                row[f"V1_{k}"] = v

        row["status"] = "success"
        results.add_row(row)

    results.to_csv(output_csv_path)
    return results
