# Author: Ritik Shah

"""Benchmark result containers and schema-safe CSV writer for HyperBench."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Set, Union


PREFERRED_CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "scene_name",
    "shape_policy",
    "method_name",
    "psf_name",
    "sigma",
    "kernel_size",
    "downsample_mode",
    "psf_given_to_methods",
    "wavelength_mode",
    "downsampling_ratio",
    "msi_band_count",
    "spatial_snr",
    "spectral_snr",
    "fwhm_factor",
    "seed",
    "gt_shape",
    "lr_hsi_shape",
    "hr_msi_shape",
    "prediction_clipped",
    "prediction_clipped_fraction",
    "prediction_clip_min",
    "prediction_clip_max",
    "framework",
    "gpu_name",
    "training_time_sec",
    "inference_time_sec",
    "num_parameters",
    "flops",
    "gpu_memory_mb",
    "gpu_peak_memory_mb",
    "RMSE",
    "PSNR",
    "SSIM",
    "UIQI",
    "ERGAS",
    "SAM",
    "V1_PSNR",
    "V1_SSIM",
    "V1_ERGAS",
    "V1_SAM",
    "status",
    "error",
    "runtime_seconds",
)


def _merge_ordered_fieldnames(existing: List[str], incoming: List[str]) -> List[str]:
    """Build a deterministic canonical column order covering ``existing ∪ incoming``."""
    union_keys = set(existing) | set(incoming)
    ordered: List[str] = []
    seen: Set[str] = set()

    for key in PREFERRED_CSV_COLUMNS:
        if key in union_keys and key not in seen:
            ordered.append(key)
            seen.add(key)

    for key in existing:
        if key not in seen:
            ordered.append(key)
            seen.add(key)

    for key in incoming:
        if key not in seen:
            ordered.append(key)
            seen.add(key)

    return ordered


def load_completed_case_ids(path: Union[str, Path]) -> Set[str]:
    """Return ``case_id`` values already recorded with ``status == 'success'`` in a CSV."""
    csv_path = Path(path)
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()

    completed: Set[str] = set()
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cid = row.get("case_id")
            if cid and row.get("status") == "success":
                completed.add(cid)
    return completed


@dataclass
class BenchmarkResults:
    """Container for benchmark result rows with schema-aligned CSV output."""

    rows: List[Dict[str, Any]] = field(default_factory=list)

    def add_row(self, row: Dict[str, Any]) -> None:
        self.rows.append(dict(row))

    def extend(self, rows: List[Dict[str, Any]]) -> None:
        for row in rows:
            self.add_row(row)

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def to_csv(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        if not self.rows:
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(list(PREFERRED_CSV_COLUMNS))
            return path

        fieldnames = self._collect_fieldnames()

        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
                restval="",
                extrasaction="ignore",
            )
            writer.writeheader()
            for row in self.rows:
                writer.writerow(row)

        return path

    def append_row_to_csv(
        self,
        path: Union[str, Path],
        row: Dict[str, Any],
        write_header_if_needed: bool = True,
    ) -> Path:
        """Append one row to CSV while guaranteeing header alignment across mixed schemas."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        row_keys = list(row.keys())
        file_exists = path.exists() and path.stat().st_size > 0

        if not file_exists:
            fieldnames = _merge_ordered_fieldnames([], row_keys)
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=fieldnames,
                    restval="",
                    extrasaction="ignore",
                )
                if write_header_if_needed:
                    writer.writeheader()
                writer.writerow(row)
            return path

        # Read existing header to check if schema expansion is needed
        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            existing_header = next(reader, [])

        missing_keys = [k for k in row_keys if k not in existing_header]
        if not missing_keys:
            with path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=existing_header,
                    restval="",
                    extrasaction="ignore",
                )
                writer.writerow(row)
            return path

        # Schema expanded (e.g., first row failed without metrics, second row succeeded):
        # rewrite existing rows + new row atomically under the merged canonical header.
        with path.open("r", newline="", encoding="utf-8") as f:
            existing_rows = list(csv.DictReader(f))

        merged_header = _merge_ordered_fieldnames(existing_header, row_keys)
        existing_rows.append(dict(row))

        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with tmp_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=merged_header,
                restval="",
                extrasaction="ignore",
            )
            writer.writeheader()
            for r in existing_rows:
                writer.writerow(r)
        tmp_path.replace(path)
        return path

    def to_list(self) -> List[Dict[str, Any]]:
        return [dict(row) for row in self.rows]

    def _collect_fieldnames(self) -> List[str]:
        all_keys: List[str] = []
        seen: Set[str] = set()
        for row in self.rows:
            for k in row.keys():
                if k not in seen:
                    all_keys.append(k)
                    seen.add(k)
        return _merge_ordered_fieldnames([], all_keys)
