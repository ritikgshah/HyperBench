# Author: Ritik Shah

"""Isolated single-process GPU worker for one `(suite, scene, method)` benchmark job.

Running each `(suite, scene, method)` job in its own fresh Python subprocess on
a dedicated solo Colab L4 GPU guarantees:
1. TensorFlow (`SpectraLift`, `SpectraMorph`, `SSSR`) and PyTorch (`MIAE`, `C2FF`,
   `SDP`) never initialize CUDA in the same process, preventing cross-framework
   VRAM reservation and timing skew.
2. Pre-cached degraded inputs are read from fast local VM SSD (`--local-cache-dir`)
   while `timing_csv_path` and `.npz` predictions flush straight to Google Drive
   after every single case (`resume=True`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any


EVENT_PREFIX = "__HB_EVENT__:"


def _json_safe(val: Any) -> Any:
    if isinstance(val, float):
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(val, (int, str, bool)) or val is None:
        return val
    if isinstance(val, (list, tuple)):
        return [_json_safe(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    return str(val)


def _emit_event(event_type: str, **payload: Any) -> None:
    msg = {"event": event_type, **{k: _json_safe(v) for k, v in payload.items()}}
    print(f"{EVENT_PREFIX}{json.dumps(msg, allow_nan=False)}", flush=True)


os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _configure_paths() -> None:
    here = Path(__file__).resolve()
    examples_dir = here.parents[1]
    repo_root = here.parents[2]
    src_dir = repo_root / "src"
    for p in (str(src_dir), str(examples_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)


_configure_paths()

from baselines import build_method_adapter, canonical_method_name  # noqa: E402
from baselines.study_protocol import build_suite_benchmark_config  # noqa: E402
from hyperbench import run_benchmark  # noqa: E402
from hyperbench.benchmark.results import load_completed_case_ids  # noqa: E402


def _maybe_enable_torch_tf32(method_name: str, disable_tf32: bool) -> None:
    if method_name not in ("MIAE", "C2FF", "SDP") or disable_tf32:
        return
    try:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def _stage_cache_locally(drive_cache_dir: Path, local_cache_root: Path | None, suite: str, scene: str) -> Path:
    if local_cache_root is None:
        return drive_cache_dir
    if not (drive_cache_dir / "manifest.json").exists():
        return drive_cache_dir

    target = local_cache_root / suite / scene
    if (target / "manifest.json").exists() and (target / "gt_hsi.npz").exists():
        src_manifest = json.loads((drive_cache_dir / "manifest.json").read_text(encoding="utf-8"))
        dst_manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        if src_manifest.get("num_valid_cases") == dst_manifest.get("num_valid_cases"):
            existing_npz = len(list(target.glob("case_*.npz")))
            if existing_npz == int(src_manifest.get("num_valid_cases", -1)):
                return target

    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    shutil.copytree(drive_cache_dir, target)
    dt = time.perf_counter() - t0
    _emit_event(
        "cache_staged",
        suite_name=suite,
        scene_name=scene,
        seconds=round(dt, 2),
        target=str(target),
    )
    return target


def execute_job(
    job: dict,
    *,
    local_cache_root: Path | None = None,
    disable_tf32: bool = False,
    max_cases: int | None = None,
) -> int:
    suite_name = str(job["suite_name"])
    scene_name = str(job["scene_name"])
    method_name = canonical_method_name(str(job["method_name"]))
    expected_cases = int(job["expected_cases"])

    datasets_dir = Path(job["datasets_dir"])
    drive_cache_dir = Path(job["drive_cache_dir"])
    predictions_dir = Path(job["predictions_dir"])
    timing_csv_path = Path(job["timing_csv_path"])

    timing_csv_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)

    # Fast check: if all expected cases are already completed in timing CSV + .npz predictions, skip immediately!
    if max_cases is None and timing_csv_path.exists():
        done_ids = load_completed_case_ids(timing_csv_path)
        done_with_npz = {
            cid for cid in done_ids if (predictions_dir / f"{cid}.npz").exists()
        }
        if len(done_with_npz) >= expected_cases:
            _emit_event(
                "job_skip",
                job_id=job["job_id"],
                suite_name=suite_name,
                scene_name=scene_name,
                method_name=method_name,
                done_cases=len(done_with_npz),
                expected_cases=expected_cases,
            )
            return 0

    active_cache_dir = _stage_cache_locally(
        drive_cache_dir=drive_cache_dir,
        local_cache_root=local_cache_root,
        suite=suite_name,
        scene=scene_name,
    )

    _maybe_enable_torch_tf32(method_name, disable_tf32=disable_tf32)

    cfg = build_suite_benchmark_config(
        suite_name=suite_name,
        scene_name=scene_name,
        datasets_dir=datasets_dir,
        cache_dir=active_cache_dir,
        output_csv_path=timing_csv_path,
        save_predictions_dir=predictions_dir,
        compute_metrics=False,
        resume=True,
    )

    if max_cases is not None and max_cases > 0 and cfg.degradation_specs:
        cfg.psf_names = cfg.psf_names[: max(1, min(len(cfg.psf_names), max_cases))]
        cfg.degradation_specs = cfg.degradation_specs[:1]

    adapter = build_method_adapter(method_name)

    t0 = time.perf_counter()
    _emit_event(
        "job_start",
        job_id=job["job_id"],
        suite_name=suite_name,
        scene_name=scene_name,
        method_name=method_name,
        expected_cases=expected_cases,
    )

    def _on_case_start(info: dict) -> None:
        _emit_event(
            "case_start",
            job_id=job["job_id"],
            suite_name=suite_name,
            **info,
        )

    def _on_case_done(row: dict) -> None:
        _emit_event(
            "case_done",
            job_id=job["job_id"],
            suite_name=suite_name,
            row=row,
        )

    results = run_benchmark(
        adapter,
        cfg,
        case_start_callback=_on_case_start,
        case_callback=_on_case_done,
    )
    dt = time.perf_counter() - t0

    failed = [r for r in results.rows if r.get("status") == "failed"]
    _emit_event(
        "job_done",
        job_id=job["job_id"],
        suite_name=suite_name,
        scene_name=scene_name,
        method_name=method_name,
        new_cases=len(results.rows),
        failed_cases=len(failed),
        wall_seconds=round(dt, 2),
    )
    if failed:
        for f_row in failed[:5]:
            print(f"  FAILED {f_row.get('case_id')}: {f_row.get('error')}", flush=True)
        return 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute one solo-GPU HyperBench v0.2 shard job.")
    parser.add_argument("--job-json", type=Path, required=True, help="Path to single-job JSON file.")
    parser.add_argument(
        "--local-cache-root",
        type=Path,
        default=None,
        help="Optional local SSD folder (e.g. /content/local_cache) to stage scene inputs.",
    )
    parser.add_argument(
        "--disable-tf32",
        action="store_true",
        help="Disable TensorFloat-32 matmul/cuDNN acceleration in PyTorch.",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Optional limit on PSF count for quick GPU sanity checks.",
    )
    args = parser.parse_args()

    job = json.loads(args.job_json.read_text(encoding="utf-8"))
    rc = execute_job(
        job,
        local_cache_root=args.local_cache_root,
        disable_tf32=args.disable_tf32,
        max_cases=args.max_cases,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
