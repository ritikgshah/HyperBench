# Author: Ritik Shah

"""Canonical HyperBench v0.2 & IEEE IGARSS 2027 experimental protocol and shard planner.

Defines:
1. All 5 benchmark hyperspectral scenes, their `.mat` filenames/keys, cropped
   32-aligned dimensions, and held-out TGRS test-split row indices (`split_index`).
2. Suite `main_v02`:
   - 5 scenes (`dc_mall`, `ksc`, `pavia_university`, `pavia_center`, `botswana`)
   - All 10 corrected v0.2 PSFs (`sigma=3.4, kernel_radius=7`)
   - All 7 HyperBench `(r, c)` operating points:
     `(4,4)@35dB`, `(8,3)@30dB`, `(8,4)@30dB`, `(8,8)@30dB`, `(8,16)@30dB`,
     `(16,4)@25dB`, `(32,4)@20dB` (spectral SNR fixed at `40 dB`), with
     `wavelength_mode="physical"`, `min_srf_coverage=0.80`, `skip_incompatible_srf=True`,
     `downsample_mode="system"`, and `psf_given_to_methods="system"`.
     Yields 70 valid cases on `dc_mall` and `ksc`, and 50 valid cases on
     `pavia_university`, `pavia_center`, and `botswana` (290 cases x 6 methods = 1,740 runs).
3. Suite `diag_optics_mismatch`:
   - Controlled PSF-mismatch ablation on `dc_mall` and `pavia_university` at the
     anchor `(r=8, c=4)@30dB` across all 10 PSFs, passing the mismatched
     optics-only PSF (`psf_given_to_methods="optics"`) to the 4 PSF-taking methods
     (`MIAE`, `C2FF`, `SDP`, `SSSR`) on the exact same `main_v02` cached inputs
     (20 cases x 4 methods = 80 runs).
4. Load-balanced `N`-shard scheduler (`plan_gpu_shards`) using Longest-Processing-Time
   (LPT) greedy assignment so parallel solo-L4 Colab sessions finish together.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from hyperbench import BenchmarkConfig, DegradationSpec


ALL_10_PSFS: List[str] = [
    "gaussian",
    "kolmogorov",
    "airy",
    "moffat",
    "sinc",
    "lorentzian2",
    "hermite",
    "parabolic",
    "gabor",
    "delta",
]

ALL_6_METHODS: List[str] = [
    "SpectraLift",
    "SpectraMorph",
    "SSSR",
    "C2FF",
    "MIAE",
    "SDP",
]

PSF_DEPENDENT_METHODS: List[str] = [
    "SSSR",
    "C2FF",
    "MIAE",
    "SDP",
]

PSF_BLIND_SHARD_ORDER: List[str] = [
    "SSSR",
    "MIAE",
    "C2FF",
    "SDP",
]

SCENES_REGISTRY: Dict[str, Dict[str, Any]] = {
    "dc_mall": {
        "filename": "DC_data.mat",
        "key": "dc",
        "display_name": "Washington DC Mall",
        "cropped_hw": (1280, 288),
        "bands": 191,
        "tgrs_test_split_row": 1024,  # bottom (256, 288, 191)
        "expected_valid_main_cases": 70,
        "in_v1_4scene_subset": True,
    },
    "ksc": {
        "filename": "KSC.mat",
        "key": "KSC",
        "display_name": "Kennedy Space Center",
        "cropped_hw": (512, 608),
        "bands": 176,
        "tgrs_test_split_row": 384,   # bottom (128, 608, 176)
        "expected_valid_main_cases": 70,
        "in_v1_4scene_subset": False,
    },
    "pavia_university": {
        "filename": "PaviaU.mat",
        "key": "paviaU",
        "display_name": "Pavia University",
        "cropped_hw": (608, 320),
        "bands": 103,
        "tgrs_test_split_row": 480,   # bottom (128, 320, 103)
        "expected_valid_main_cases": 50,
        "in_v1_4scene_subset": True,
    },
    "pavia_center": {
        "filename": "Pavia.mat",
        "key": "pavia",
        "display_name": "Pavia Centre",
        "cropped_hw": (1088, 704),
        "bands": 102,
        "tgrs_test_split_row": 864,   # bottom (224, 704, 102)
        "expected_valid_main_cases": 50,
        "in_v1_4scene_subset": True,
    },
    "botswana": {
        "filename": "Botswana.mat",
        "key": "Botswana",
        "display_name": "Botswana",
        "cropped_hw": (1472, 256),
        "bands": 145,
        "tgrs_test_split_row": 1152,  # bottom (320, 256, 145)
        "expected_valid_main_cases": 50,
        "in_v1_4scene_subset": True,
    },
}


def main_v02_degradation_specs() -> List[DegradationSpec]:
    """Return the 7 standard HyperBench `(r, c)` operating points."""
    return [
        DegradationSpec(downsample_ratio=4, msi_band_count=4, spatial_snr_db=35.0, spectral_snr_db=40.0),
        DegradationSpec(downsample_ratio=8, msi_band_count=3, spatial_snr_db=30.0, spectral_snr_db=40.0),
        DegradationSpec(downsample_ratio=8, msi_band_count=4, spatial_snr_db=30.0, spectral_snr_db=40.0),
        DegradationSpec(downsample_ratio=8, msi_band_count=8, spatial_snr_db=30.0, spectral_snr_db=40.0),
        DegradationSpec(downsample_ratio=8, msi_band_count=16, spatial_snr_db=30.0, spectral_snr_db=40.0),
        DegradationSpec(downsample_ratio=16, msi_band_count=4, spatial_snr_db=25.0, spectral_snr_db=40.0),
        DegradationSpec(downsample_ratio=32, msi_band_count=4, spatial_snr_db=20.0, spectral_snr_db=40.0),
    ]


def diag_optics_mismatch_specs() -> List[DegradationSpec]:
    """Return the `(r=8, c=4)@30dB` anchor operating point for PSF-mismatch diagnosis."""
    return [
        DegradationSpec(downsample_ratio=8, msi_band_count=4, spatial_snr_db=30.0, spectral_snr_db=40.0),
    ]


def build_suite_benchmark_config(
    *,
    suite_name: str,
    scene_name: str,
    datasets_dir: Union[str, Path],
    cache_dir: Optional[Union[str, Path]] = None,
    output_csv_path: Union[str, Path] = "hyperbench_results.csv",
    save_predictions_dir: Optional[Union[str, Path]] = None,
    compute_metrics: bool = False,
    resume: bool = True,
) -> BenchmarkConfig:
    """Build a deterministic ``BenchmarkConfig`` for `(suite_name, scene_name)`."""
    if scene_name not in SCENES_REGISTRY:
        raise ValueError(f"Unknown scene {scene_name!r}. Valid: {list(SCENES_REGISTRY)}")

    meta = SCENES_REGISTRY[scene_name]
    scene_path = Path(datasets_dir) / meta["filename"]

    if suite_name == "main_v02":
        specs = main_v02_degradation_specs()
        psf_given = "system"
    elif suite_name == "main_psf_blind":
        specs = main_v02_degradation_specs()
        psf_given = "none"
    elif suite_name == "diag_optics_mismatch":
        specs = diag_optics_mismatch_specs()
        psf_given = "optics"
    else:
        raise ValueError(
            f"Unknown suite {suite_name!r}. Valid: ['main_v02', 'main_psf_blind', 'diag_optics_mismatch']"
        )

    return BenchmarkConfig(
        scene_path=scene_path,
        scene_key=meta["key"],
        scene_name=scene_name,
        psf_names=list(ALL_10_PSFS),
        psf_sigmas=[3.4],
        psf_kernel_radii=[7],
        downsample_mode="system",
        psf_given_to_methods=psf_given,
        crop_scene_multiple=32,
        wavelength_mode="physical",
        min_srf_coverage=0.80,
        skip_incompatible_srf=True,
        allow_panchromatic=False,
        degradation_specs=specs,
        fwhm_factor=4.2,
        seed=42,
        deterministic_ops=False,
        normalize_inputs=True,
        lower_percentile=1.0,
        upper_percentile=99.0,
        clip_prediction_to_unit_interval=True,
        save_csv=True,
        output_csv_path=Path(output_csv_path),
        flush_csv_after_each_case=True,
        overwrite_csv_on_start=False,
        resume=resume,
        compute_metrics=compute_metrics,
        cache_dir=Path(cache_dir) if cache_dir is not None else None,
        save_predictions_dir=(
            Path(save_predictions_dir) if save_predictions_dir is not None else None
        ),
        fail_fast=False,
        metadata={"suite_name": suite_name},
    )


def estimate_job_l4_seconds(scene_name: str, method_name: str, num_cases: int) -> float:
    """Approximate wall-clock seconds on an NVIDIA L4 GPU for shard load-balancing."""
    h, w = SCENES_REGISTRY[scene_name]["cropped_hw"]
    megapix_scale = (h * w) / 368_640.0  # relative to DC Mall (1280 x 288 = 368,640 px)

    if method_name == "SpectraLift":
        per_case = 3.0 * (0.6 + 0.4 * megapix_scale)
    elif method_name == "SpectraMorph":
        per_case = 6.0 * (0.5 + 0.5 * megapix_scale)
    elif method_name == "SSSR":
        per_case = 6.0 * (0.4 + 0.6 * megapix_scale)
    elif method_name == "C2FF":
        per_case = 18.0 * (0.6 + 0.4 * megapix_scale)
    elif method_name == "MIAE":
        edm_scale = 1.6 if SCENES_REGISTRY[scene_name]["bands"] in (102, 103, 176) else 1.0
        per_case = 36.0 * megapix_scale * edm_scale
    elif method_name == "SDP":
        per_case = 68.0 * (0.15 + 0.85 * megapix_scale)
    else:
        per_case = 20.0 * megapix_scale

    return round(float(num_cases) * per_case, 1)


def build_all_phase1_jobs(
    *,
    drive_root: Union[str, Path],
    include_diag_suite: bool = False,
    scenes: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Construct the complete list of independent `(suite, scene, method)` GPU jobs."""
    root = Path(drive_root)
    datasets_dir = root / "datasets"
    hb_root = root / "HyperBench_v0.2"

    target_scenes = list(scenes) if scenes is not None else list(SCENES_REGISTRY.keys())
    jobs: List[Dict[str, Any]] = []

    # 1. Main 5-scene cross-method study (290 cases x 6 methods = 1,740 runs)
    for scene_name in target_scenes:
        num_cases = int(SCENES_REGISTRY[scene_name]["expected_valid_main_cases"])
        for method_name in ALL_6_METHODS:
            job_id = f"main_v02__{scene_name}__{method_name}"
            jobs.append(
                {
                    "job_id": job_id,
                    "suite_name": "main_v02",
                    "scene_name": scene_name,
                    "method_name": method_name,
                    "expected_cases": num_cases,
                    "est_l4_seconds": estimate_job_l4_seconds(scene_name, method_name, num_cases),
                    "datasets_dir": str(datasets_dir),
                    "drive_cache_dir": str(hb_root / "cache_inputs" / "main_v02" / scene_name),
                    "predictions_dir": str(
                        hb_root / "predictions" / "main_v02" / scene_name / method_name
                    ),
                    "timing_csv_path": str(
                        hb_root
                        / "results"
                        / "raw_gpu_timings"
                        / "main_v02"
                        / f"{scene_name}__{method_name}.csv"
                    ),
                }
            )

    # 2. Controlled PSF-mismatch ablation (dc_mall & pavia_university at (8, 4), 20 cases x 4 methods = 80 runs)
    if include_diag_suite:
        for scene_name in ("dc_mall", "pavia_university"):
            if scene_name not in target_scenes:
                continue
            num_cases = 10
            for method_name in PSF_DEPENDENT_METHODS:
                job_id = f"diag_optics_mismatch__{scene_name}__{method_name}"
                jobs.append(
                    {
                        "job_id": job_id,
                        "suite_name": "diag_optics_mismatch",
                        "scene_name": scene_name,
                        "method_name": method_name,
                        "expected_cases": num_cases,
                        "est_l4_seconds": estimate_job_l4_seconds(
                            scene_name, method_name, num_cases
                        ),
                        "datasets_dir": str(datasets_dir),
                        "drive_cache_dir": str(
                            hb_root / "cache_inputs" / "diag_optics_mismatch" / scene_name
                        ),
                        "predictions_dir": str(
                            hb_root
                            / "predictions"
                            / "diag_optics_mismatch"
                            / scene_name
                            / method_name
                        ),
                        "timing_csv_path": str(
                            hb_root
                            / "results"
                            / "raw_gpu_timings"
                            / "diag_optics_mismatch"
                            / f"{scene_name}__{method_name}.csv"
                        ),
                    }
                )

    return jobs


def build_psf_blind_jobs(
    *,
    drive_root: Union[str, Path],
    scenes: Optional[Sequence[str]] = None,
    methods: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Construct the 20 operational PSF-Blind / Known-SRF GPU jobs (`1,160` runs).

    Reuses the exact same `cache_inputs/main_v02/<scene>` degraded `(LR_HSI, HR_MSI, SRF)`
    cubes while HyperBench's runner enforces `psf_given_to_methods="none"` (withholding
    both PSF and sub-pixel sampling_offset). `SpectraLift` and `SpectraMorph` are already
    100% PSF-blind so their 580 `main_v02` runs are reused directly at scoring time.
    """
    root = Path(drive_root)
    datasets_dir = root / "datasets"
    hb_root = root / "HyperBench_v02"

    target_scenes = list(scenes) if scenes is not None else list(SCENES_REGISTRY.keys())
    target_methods = list(methods) if methods is not None else list(PSF_BLIND_SHARD_ORDER)
    jobs: List[Dict[str, Any]] = []

    for scene_name in target_scenes:
        num_cases = int(SCENES_REGISTRY[scene_name]["expected_valid_main_cases"])
        for method_name in target_methods:
            job_id = f"main_psf_blind__{scene_name}__{method_name}"
            jobs.append(
                {
                    "job_id": job_id,
                    "suite_name": "main_psf_blind",
                    "scene_name": scene_name,
                    "method_name": method_name,
                    "expected_cases": num_cases,
                    "est_l4_seconds": estimate_job_l4_seconds(scene_name, method_name, num_cases),
                    "datasets_dir": str(datasets_dir),
                    "drive_cache_dir": str(hb_root / "cache_inputs" / "main_v02" / scene_name),
                    "predictions_dir": str(
                        hb_root / "predictions" / "main_psf_blind" / scene_name / method_name
                    ),
                    "timing_csv_path": str(
                        hb_root
                        / "results"
                        / "raw_gpu_timings"
                        / "main_psf_blind"
                        / f"{scene_name}__{method_name}.csv"
                    ),
                }
            )
    return jobs


CANONICAL_SCENE_RUN_ORDER: List[str] = [
    "pavia_university",
    "botswana",
    "ksc",
    "dc_mall",
    "pavia_center",
]


def plan_method_shards(
    jobs: Sequence[Dict[str, Any]],
    shards_dir: Optional[Union[str, Path]] = None,
    method_order: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Group benchmark jobs into 1 clean shard per method (all 5 HSI scenes inside each shard).

    With the 6 study methods (`SpectraLift`, `SpectraMorph`, `SSSR`, `C2FF`, `MIAE`, `SDP`)
    and 5 HSI scenes (`main_v02`), this yields 6 shards of 5 jobs / 290 cases each
    (`1,740` total reconstructions), ordered fast-to-large within each method shard.
    """
    order = list(method_order) if method_order is not None else list(ALL_6_METHODS)
    by_method: Dict[str, List[Dict[str, Any]]] = {m: [] for m in order}
    for job in jobs:
        m = str(job["method_name"])
        by_method.setdefault(m, []).append(job)

    scene_rank = {s: idx for idx, s in enumerate(CANONICAL_SCENE_RUN_ORDER)}
    shards: List[Dict[str, Any]] = []
    ordered_methods = [m for m in order if by_method.get(m)] + [
        m for m in by_method if m not in order and by_method.get(m)
    ]
    num_shards = len(ordered_methods)

    for idx, method_name in enumerate(ordered_methods, start=1):
        m_jobs = list(by_method[method_name])
        m_jobs.sort(
            key=lambda j: (
                0 if j["suite_name"] == "main_v02" else 1,
                scene_rank.get(j["scene_name"], 99),
                j["job_id"],
            )
        )
        est_sec = round(sum(float(j["est_l4_seconds"]) for j in m_jobs), 1)
        tot_cases = sum(int(j["expected_cases"]) for j in m_jobs)
        shards.append(
            {
                "shard_id": idx,
                "num_shards": num_shards,
                "shard_name": f"Shard {idx:02d} — {method_name}",
                "method_name": method_name,
                "est_total_l4_seconds": est_sec,
                "est_total_l4_hours": round(est_sec / 3600.0, 2),
                "total_expected_cases": tot_cases,
                "jobs": m_jobs,
            }
        )

    if shards_dir is not None:
        out_dir = Path(shards_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for old_f in out_dir.glob("shard_*.json"):
            old_f.unlink()
        for s in shards:
            sid = s["shard_id"]
            (out_dir / f"shard_{sid:02d}.json").write_text(
                json.dumps(s, indent=2),
                encoding="utf-8",
            )
        summary = {
            "sharding_strategy": "one_method_per_shard",
            "num_shards": num_shards,
            "total_jobs": len(jobs),
            "total_cases": sum(s["total_expected_cases"] for s in shards),
            "est_total_l4_hours": round(
                sum(s["est_total_l4_seconds"] for s in shards) / 3600.0, 2
            ),
            "shards_overview": [
                {
                    "shard_id": s["shard_id"],
                    "method_name": s["method_name"],
                    "num_jobs": len(s["jobs"]),
                    "total_expected_cases": s["total_expected_cases"],
                    "est_total_l4_hours": s["est_total_l4_hours"],
                    "job_ids": [j["job_id"] for j in s["jobs"]],
                }
                for s in shards
            ],
        }
        (out_dir / "shards_overview.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

    return shards


def plan_gpu_shards(
    jobs: Sequence[Dict[str, Any]],
    num_shards: int = 6,
    shards_dir: Optional[Union[str, Path]] = None,
    strategy: str = "by_method",
) -> List[Dict[str, Any]]:
    """Plan GPU execution shards (`by_method` default: 1 complete method per shard; or `lpt`)."""
    if str(strategy).strip().lower() == "by_method":
        return plan_method_shards(jobs, shards_dir=shards_dir)
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")

    shards: List[Dict[str, Any]] = [
        {
            "shard_id": idx + 1,
            "num_shards": num_shards,
            "est_total_l4_seconds": 0.0,
            "est_total_l4_hours": 0.0,
            "total_expected_cases": 0,
            "jobs": [],
        }
        for idx in range(num_shards)
    ]

    # Sort descending by estimated runtime for balanced LPT bin-packing
    sorted_jobs = sorted(
        jobs,
        key=lambda j: (-float(j["est_l4_seconds"]), j["job_id"]),
    )
    for job in sorted_jobs:
        lightest = min(shards, key=lambda s: (s["est_total_l4_seconds"], s["shard_id"]))
        lightest["jobs"].append(job)
        lightest["est_total_l4_seconds"] = round(
            lightest["est_total_l4_seconds"] + float(job["est_l4_seconds"]), 1
        )
        lightest["total_expected_cases"] += int(job["expected_cases"])

    # Within each shard, execute fast jobs first so early completions verify end-to-end I/O immediately!
    for s in shards:
        s["jobs"].sort(key=lambda j: (float(j["est_l4_seconds"]), j["job_id"]))
        s["est_total_l4_hours"] = round(s["est_total_l4_seconds"] / 3600.0, 2)

    if shards_dir is not None:
        out_dir = Path(shards_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for s in shards:
            sid = s["shard_id"]
            (out_dir / f"shard_{sid:02d}.json").write_text(
                json.dumps(s, indent=2),
                encoding="utf-8",
            )
        summary = {
            "num_shards": num_shards,
            "total_jobs": len(jobs),
            "total_cases": sum(s["total_expected_cases"] for s in shards),
            "est_total_l4_hours": round(
                sum(s["est_total_l4_seconds"] for s in shards) / 3600.0, 2
            ),
            "shards_overview": [
                {
                    "shard_id": s["shard_id"],
                    "num_jobs": len(s["jobs"]),
                    "total_expected_cases": s["total_expected_cases"],
                    "est_total_l4_hours": s["est_total_l4_hours"],
                    "job_ids": [j["job_id"] for j in s["jobs"]],
                }
                for s in shards
            ],
        }
        (out_dir / "shards_overview.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )

    return shards


__all__ = [
    "ALL_10_PSFS",
    "ALL_6_METHODS",
    "CANONICAL_SCENE_RUN_ORDER",
    "PSF_BLIND_SHARD_ORDER",
    "PSF_DEPENDENT_METHODS",
    "SCENES_REGISTRY",
    "asdict",
    "build_all_phase1_jobs",
    "build_psf_blind_jobs",
    "build_suite_benchmark_config",
    "diag_optics_mismatch_specs",
    "estimate_job_l4_seconds",
    "main_v02_degradation_specs",
    "plan_gpu_shards",
    "plan_method_shards",
]
