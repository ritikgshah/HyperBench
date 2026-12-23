# Author: Ritik Shah

"""Configuration loading utilities for HyperBench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from hyperbench.benchmark.case import BenchmarkConfig, DegradationSpec
from hyperbench.exceptions import ConfigurationError


def _load_json(path: Path) -> Dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ConfigurationError(
            "Failed to parse JSON config '{}': {}".format(path, exc)
        ) from exc

    if not isinstance(data, dict):
        raise ConfigurationError(
            "Top-level config in '{}' must be a mapping/dictionary.".format(path)
        )
    return data


def _load_yaml(path: Path) -> Dict[str, Any]:
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise ConfigurationError(
            "YAML config requested but PyYAML is not installed. "
            "Install it with 'pip install pyyaml' or use JSON."
        ) from exc

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ConfigurationError(
            "Failed to parse YAML config '{}': {}".format(path, exc)
        ) from exc

    if data is None:
        data = {}

    if not isinstance(data, dict):
        raise ConfigurationError(
            "Top-level config in '{}' must be a mapping/dictionary.".format(path)
        )

    return data


def load_config_dict(path) -> Dict[str, Any]:
    """Load a config dictionary from JSON or YAML."""
    path = Path(path)

    if not path.exists():
        raise ConfigurationError("Config file does not exist: '{}'".format(path))

    suffix = path.suffix.lower()
    if suffix == ".json":
        return _load_json(path)
    elif suffix in {".yaml", ".yml"}:
        return _load_yaml(path)
    else:
        raise ConfigurationError(
            "Unsupported config extension '{}'. Use .json, .yaml, or .yml.".format(suffix)
        )


def _parse_degradation_specs(raw_specs):
    if raw_specs is None:
        return None

    if not isinstance(raw_specs, list):
        raise ConfigurationError("degradation_specs must be a list of dictionaries.")

    specs = []
    for i, item in enumerate(raw_specs):
        if not isinstance(item, dict):
            raise ConfigurationError(
                "degradation_specs[{}] must be a dictionary.".format(i)
            )

        try:
            spec = DegradationSpec(
                downsample_ratio=int(item["downsample_ratio"]),
                msi_band_count=int(item["msi_band_count"]),
                spatial_snr_db=float(item["spatial_snr_db"]),
                spectral_snr_db=float(item.get("spectral_snr_db", 40.0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ConfigurationError(
                "Invalid entry in degradation_specs[{}]: {}".format(i, exc)
            ) from exc

        specs.append(spec)

    return specs


def _coerce_ratio_snr_map(raw_map: Any) -> Dict[int, float]:
    if not isinstance(raw_map, dict):
        raise ConfigurationError(
            "downsample_ratio_to_spatial_snr_db must be a mapping of {ratio: snr_db}."
        )
    coerced: Dict[int, float] = {}
    for k, v in raw_map.items():
        try:
            ratio = int(k) if not isinstance(k, bool) else -1
            snr = float(v)
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(
                f"Invalid key/value ({k!r}: {v!r}) in downsample_ratio_to_spatial_snr_db"
            ) from exc
        if ratio <= 0:
            raise ConfigurationError(
                f"Downsample ratio key must be a positive integer, got {k!r}"
            )
        coerced[ratio] = snr
    return coerced


def _resolve_relative_path(raw_path: Any, base_dir: Optional[Path]) -> Any:
    if base_dir is None or raw_path is None:
        return raw_path
    p = Path(raw_path)
    if p.is_absolute() or p.exists():
        return raw_path
    candidate = (base_dir / p).resolve()
    if candidate.exists() or not Path(raw_path).parent.exists():
        return candidate
    return raw_path


def benchmark_config_from_dict(
    data: Dict[str, Any],
    *,
    base_dir: Optional[Path] = None,
) -> BenchmarkConfig:
    """Construct a BenchmarkConfig from a plain dictionary."""
    if not isinstance(data, dict):
        raise ConfigurationError("Config data must be a dictionary.")

    payload = dict(data)

    if "degradation_specs" in payload:
        payload["degradation_specs"] = _parse_degradation_specs(
            payload.get("degradation_specs")
        )

    if (
        "downsample_ratio_to_spatial_snr_db" in payload
        and payload["downsample_ratio_to_spatial_snr_db"] is not None
    ):
        payload["downsample_ratio_to_spatial_snr_db"] = _coerce_ratio_snr_map(
            payload["downsample_ratio_to_spatial_snr_db"]
        )

    if "scene_path" in payload:
        payload["scene_path"] = _resolve_relative_path(payload["scene_path"], base_dir)

    for opt_path_key in ("output_csv_path", "cache_dir", "save_predictions_dir"):
        if payload.get(opt_path_key) is not None and base_dir is not None:
            p = Path(payload[opt_path_key])
            if not p.is_absolute():
                payload[opt_path_key] = base_dir / p

    try:
        return BenchmarkConfig(**payload)
    except TypeError as exc:
        raise ConfigurationError(
            "Failed to construct BenchmarkConfig: {}".format(exc)
        ) from exc


def load_benchmark_config(path) -> BenchmarkConfig:
    """Load a BenchmarkConfig from JSON or YAML."""
    cfg_path = Path(path).resolve()
    data = load_config_dict(cfg_path)
    return benchmark_config_from_dict(data, base_dir=cfg_path.parent)
