# Author: Ritik Shah

"""Disconnect-proof pure-Python CLI orchestrator for the 6 HyperBench v0.2 Method Shards.

Design goals:
1. One clean shard per method (`Shard 01 = SpectraLift`, `Shard 02 = SpectraMorph`,
   `Shard 03 = SSSR`, `Shard 04 = C2FF`, `Shard 05 = MIAE`, `Shard 06 = SDP`),
   covering all 5 HSI scenes (`290` cases per shard = `1,740` total `main_v02` cases).
2. Zero Jupyter `ipywidgets` / `tqdm.auto` JavaScript Comms: uses pure unbuffered
   plain-text ASCII progress bars + per-case telemetry lines + a 20-second background
   stdout heartbeat so Google Colab WebSockets never time out during long cases.
3. Strict process & GPU memory isolation: spawns a fresh OS subprocess
   (`run_shard_job.py`) per `(Method, Scene)` job so `nvidia-smi` returns to 0 MiB
   between scenes, while logging both `gpu_baseline_memory_mb` and `gpu_peak_memory_mb`
   per case.
4. Optional `--calibrate` mode runs 1 real full-resolution `(r=8, c=4)` case per
   method in an isolated `/tmp` directory (never touching Drive `results/` or
   `predictions/`) to measure exact wall-clock speed and VRAM on the attached GPU
   before launching the full study.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


EVENT_PREFIX = "__HB_EVENT__:"

CASE_TELEMETRY_FIELDS = [
    "recorded_at_utc",
    "shard_id",
    "job_id",
    "suite_name",
    "scene_name",
    "scene_display_name",
    "method_name",
    "case_id",
    "psf_name",
    "psf_given_to_methods",
    "downsampling_ratio",
    "msi_band_count",
    "spatial_snr",
    "spectral_snr",
    "gt_shape",
    "lr_hsi_shape",
    "hr_msi_shape",
    "framework",
    "gpu_name",
    "training_time_sec",
    "inference_time_sec",
    "runtime_seconds",
    "gpu_baseline_memory_mb",
    "gpu_peak_memory_mb",
    "num_parameters",
    "flops",
    "status",
    "error",
]

JOB_SUMMARY_FIELDS = [
    "shard_id",
    "job_id",
    "suite_name",
    "scene_name",
    "scene_display_name",
    "method_name",
    "done_cases",
    "expected_cases",
    "complete",
    "mean_training_time_sec",
    "std_training_time_sec",
    "median_training_time_sec",
    "mean_inference_time_sec",
    "std_inference_time_sec",
    "mean_case_wall_sec",
    "sum_cases_wall_min",
    "max_gpu_baseline_memory_mb",
    "max_gpu_peak_memory_mb",
    "num_parameters",
    "flops",
    "gpu_name",
]


def _configure_paths() -> Path:
    here = Path(__file__).resolve()
    examples_dir = here.parents[1]
    repo_root = here.parents[2]
    src_dir = repo_root / "src"
    for p in (str(src_dir), str(examples_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    return repo_root


REPO_ROOT = _configure_paths()
WORKER_SCRIPT = REPO_ROOT / "examples" / "baselines" / "run_shard_job.py"

from baselines.study_protocol import (  # noqa: E402
    ALL_6_METHODS,
    PSF_BLIND_SHARD_ORDER,
    SCENES_REGISTRY,
    build_all_phase1_jobs,
    build_psf_blind_jobs,
    plan_method_shards,
)
from hyperbench.benchmark.results import load_completed_case_ids  # noqa: E402


def _safe_float(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    try:
        f = float(v)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return None


def _scene_title(scene_key: str) -> str:
    return str(SCENES_REGISTRY.get(scene_key, {}).get("display_name", scene_key))


def _ascii_bar(done: int, total: int, width: int = 24) -> str:
    tot = max(1, int(total))
    d = max(0, min(int(done), tot))
    filled = int(round(width * d / tot))
    pct = 100.0 * d / tot
    return f"[{'#' * filled}{'-' * (width - filled)}] {d:4d}/{tot:<4d} ({pct:5.1f}%)"


def _fmt_duration(sec: float) -> str:
    if not math.isfinite(sec) or sec < 0:
        return "n/a"
    s = int(round(sec))
    h, rem = divmod(s, 3600)
    m, ss = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {ss:02d}s"
    if m > 0:
        return f"{m}m {ss:02d}s"
    return f"{ss}s"


def _query_gpu_line() -> str:
    if shutil.which("nvidia-smi") is None:
        return "NO_GPU"
    res = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not res.stdout.strip():
        return "UNKNOWN_GPU"
    return res.stdout.strip().splitlines()[0]


def _parse_shard_ids(spec: str, max_shards: int) -> List[int]:
    raw = str(spec).strip().lower()
    if raw in ("all", "*"):
        return list(range(1, max_shards + 1))
    out: List[int] = []
    for part in raw.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            for idx in range(int(a), int(b) + 1):
                if idx not in out:
                    out.append(idx)
        else:
            idx = int(part)
            if idx not in out:
                out.append(idx)
    if not out or any(s < 1 or s > max_shards for s in out):
        raise ValueError(f"Invalid --shards={spec!r}; valid IDs are 1..{max_shards}")
    return out


def ensure_method_shard_manifests(
    drive_root: Path,
    suite_name: str = "main_v02",
) -> List[Dict[str, Any]]:
    """Build or refresh clean 1-method-per-shard JSON manifests for `main_v02` or `main_psf_blind`."""
    hb_root = drive_root / "HyperBench_v0.2"
    if suite_name == "main_psf_blind":
        shards_dir = hb_root / "configs" / "shards_psf_blind"
        jobs = build_psf_blind_jobs(drive_root=drive_root)
        return plan_method_shards(jobs, shards_dir=shards_dir, method_order=PSF_BLIND_SHARD_ORDER)
    shards_dir = hb_root / "configs" / "shards"
    jobs = build_all_phase1_jobs(drive_root=drive_root, include_diag_suite=False)
    return plan_method_shards(jobs, shards_dir=shards_dir)


def _count_verified_done(job: Dict[str, Any]) -> Tuple[int, int]:
    exp = int(job["expected_cases"])
    t_csv, p_dir = Path(job["timing_csv_path"]), Path(job["predictions_dir"])
    if not (t_csv.exists() and p_dir.exists()):
        return 0, exp
    done = sum(1 for cid in load_completed_case_ids(t_csv) if (p_dir / f"{cid}.npz").exists())
    return min(done, exp), exp


def _spawn_worker_with_heartbeat(
    cmd: List[str],
    *,
    label: str,
    heartbeat_sec: float = 20.0,
    on_event=None,
) -> Tuple[int, List[str]]:
    """Run worker subprocess in a reader thread while emitting periodic stdout heartbeats."""
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=dict(os.environ),
    )
    assert proc.stdout is not None
    line_q: "queue.Queue[Optional[str]]" = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line_q.put(raw.rstrip("\r\n"))
        line_q.put(None)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    recent_logs: deque[str] = deque(maxlen=50)
    active_case_desc = "initializing subprocess"
    case_t0 = time.perf_counter()
    last_output_t = time.perf_counter()

    while True:
        try:
            item = line_q.get(timeout=min(5.0, max(1.0, heartbeat_sec / 2.0)))
        except queue.Empty:
            now = time.perf_counter()
            if now - last_output_t >= heartbeat_sec:
                ts = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
                gpu_now = _query_gpu_line()
                print(
                    f"  [heartbeat {ts}] {label} | {active_case_desc} | "
                    f"elapsed={_fmt_duration(now - case_t0)} | GPU: {gpu_now}",
                    flush=True,
                )
                last_output_t = now
            continue

        if item is None:
            break
        if not item:
            continue

        last_output_t = time.perf_counter()
        if item.startswith(EVENT_PREFIX):
            ev = json.loads(item[len(EVENT_PREFIX) :])
            etype = ev.get("event")
            if etype == "cache_staged":
                active_case_desc = f"staged local SSD cache in {ev.get('seconds', 0)}s"
                print(f"  [cache] {label} | {active_case_desc}", flush=True)
            elif etype == "case_start":
                cid = ev.get("case_id", "")
                psf = ev.get("psf_name", "")
                r_val = ev.get("downsampling_ratio", "")
                c_val = ev.get("msi_band_count", "")
                active_case_desc = f"training {cid} ({psf}, r={r_val}, c={c_val})"
                case_t0 = time.perf_counter()
            elif etype == "case_done":
                active_case_desc = "preparing next case"
                case_t0 = time.perf_counter()
            if on_event is not None:
                on_event(ev)
        else:
            recent_logs.append(item)
            if any(tok in item for tok in ("ERROR |", "Traceback", "FAILED ")):
                print("  " + item, flush=True)

    t.join(timeout=5.0)
    rc = proc.wait()
    return rc, list(recent_logs)


def run_calibration(
    drive_root: Path,
    local_cache_root: Path,
    scene_name: str = "pavia_university",
    suite_name: str = "main_v02",
    heartbeat_sec: float = 20.0,
) -> int:
    """Measure exact per-case speed, baseline GPU MB, and peak GPU MB on a real scene."""
    hb_root = drive_root / "HyperBench_v0.2"
    drive_cache = hb_root / "cache_inputs" / "main_v02" / scene_name
    if not (drive_cache / "manifest.json").exists():
        print(f"ERROR: Missing cached inputs at {drive_cache}. Run Notebook 01 first.", flush=True)
        return 1

    methods_to_run = PSF_BLIND_SHARD_ORDER if suite_name == "main_psf_blind" else ALL_6_METHODS
    n_methods = len(methods_to_run)
    pavia_px = SCENES_REGISTRY[scene_name]["cropped_hw"][0] * SCENES_REGISTRY[scene_name]["cropped_hw"][1]
    total_case_px = sum(
        SCENES_REGISTRY[s]["expected_valid_main_cases"]
        * SCENES_REGISTRY[s]["cropped_hw"][0]
        * SCENES_REGISTRY[s]["cropped_hw"][1]
        for s in SCENES_REGISTRY
    )
    px_equiv_290 = float(total_case_px) / float(pavia_px)

    suite_label = "PSF-BLIND (4 METHODS)" if suite_name == "main_psf_blind" else "ORACLE-PSF (6 METHODS)"
    print("=" * 116)
    print(
        f"HYPERBENCH — {suite_label} FULL-RESOLUTION GPU CALIBRATION "
        f"(Scene: {_scene_title(scene_name)} | GPU: {_query_gpu_line()})"
    )
    print("Isolated in /tmp (does NOT touch Drive results/ or predictions/).")
    print("=" * 116, flush=True)

    rows_summary: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="hb_calib_") as tmp_s:
        tmp_dir = Path(tmp_s)
        for m_idx, method_name in enumerate(methods_to_run, start=1):
            job = {
                "job_id": f"calib__{suite_name}__{scene_name}__{method_name}",
                "suite_name": suite_name,
                "scene_name": scene_name,
                "method_name": method_name,
                "expected_cases": 1,
                "datasets_dir": str(drive_root / "datasets"),
                "drive_cache_dir": str(drive_cache),
                "predictions_dir": str(tmp_dir / "preds" / method_name),
                "timing_csv_path": str(tmp_dir / f"{method_name}.csv"),
            }
            job_json = tmp_dir / f"{method_name}_job.json"
            job_json.write_text(json.dumps(job, indent=2), encoding="utf-8")

            captured_row: Dict[str, Any] = {}

            def _on_ev(ev: Dict[str, Any]) -> None:
                if ev.get("event") == "case_done":
                    captured_row.update(ev.get("row", {}))

            cmd = [
                sys.executable,
                "-u",
                str(WORKER_SCRIPT),
                "--job-json",
                str(job_json),
                "--local-cache-root",
                str(local_cache_root),
                "--max-cases",
                "1",
            ]
            print(f"[{m_idx}/{n_methods}] Calibrating {method_name} ({suite_name}) on {_scene_title(scene_name)} (1 case, r=4, c=4)...", flush=True)
            rc, logs = _spawn_worker_with_heartbeat(
                cmd,
                label=f"Calib {method_name}",
                heartbeat_sec=heartbeat_sec,
                on_event=_on_ev,
            )
            if rc != 0 or captured_row.get("status") != "success":
                print(f"  FAILED calibration for {method_name} (rc={rc}):", flush=True)
                for lg in logs[-15:]:
                    print("    " + lg, flush=True)
                return 1

            tr = _safe_float(captured_row.get("training_time_sec")) or 0.0
            inf = _safe_float(captured_row.get("inference_time_sec")) or 0.0
            wall = _safe_float(captured_row.get("runtime_seconds")) or 0.0
            base_mb = _safe_float(captured_row.get("gpu_baseline_memory_mb"))
            peak_mb = _safe_float(captured_row.get("gpu_peak_memory_mb") or captured_row.get("gpu_memory_mb"))
            blind_s = _safe_float(captured_row.get("blind_psf_time_sec"))
            blind_l1 = _safe_float(captured_row.get("blind_psf_l1_loss"))
            blind_k = captured_row.get("blind_psf_kernel_size", "")
            # Realistic 290-case shard projection accounting for r=4 calibration vs r>=8 majority:
            if method_name == "SDP":
                est_shard_sec = wall * px_equiv_290
            elif method_name == "MIAE":
                est_shard_sec = wall * 195.0
            elif method_name == "C2FF":
                est_shard_sec = wall * 145.0
            elif method_name == "SSSR":
                est_shard_sec = wall * 110.0
            else:
                est_shard_sec = wall * 290.0

            rows_summary.append(
                {
                    "shard_id": m_idx,
                    "method": method_name,
                    "train_s": tr,
                    "inf_s": inf,
                    "wall_s": wall,
                    "base_mb": base_mb,
                    "peak_mb": peak_mb,
                    "est_shard_sec": est_shard_sec,
                }
            )
            b_str = f"{base_mb:5.1f}MB" if base_mb is not None else "   n/a"
            p_str = f"{peak_mb:7.1f}MB" if peak_mb is not None else "     n/a"
            blind_note = ""
            if suite_name == "main_psf_blind":
                bs_str = f"{blind_s:.2f}s" if blind_s is not None else "n/a"
                bl_str = f"{blind_l1:.5f}" if blind_l1 is not None else "assumed"
                blind_note = f" | blind(k={blind_k}, t={bs_str}, L1={bl_str})"
            print(
                f"  OK {method_name:<12s} | train={tr:7.2f}s | inf={inf:7.4f}s | wall={wall:7.2f}s | "
                f"base_VRAM={b_str} | peak_VRAM={p_str}{blind_note} | est_290_shard≈{_fmt_duration(est_shard_sec)}",
                flush=True,
            )

    tot_est = sum(r["est_shard_sec"] for r in rows_summary)
    print("-" * 116)
    print(f"CALIBRATION SUMMARY ({suite_name}) — Projected Total Wall Time ({n_methods} Shards / {n_methods * 290:,} cases): ~{_fmt_duration(tot_est)}")
    print(f"All {n_methods} methods passed full-resolution GPU execution with clean pre-case GPU reset.")
    print("=" * 116, flush=True)
    return 0


def run_study(
    drive_root: Path,
    local_cache_root: Path,
    shards_spec: str = "1-6",
    suite_name: str = "main_v02",
    heartbeat_sec: float = 20.0,
    print_each_case: bool = True,
) -> int:
    """Execute the selected 1-method-per-shard manifests sequentially with live ASCII progress & Drive telemetry."""
    hb_root = drive_root / "HyperBench_v0.2"
    results_dir = hb_root / "results"
    if suite_name == "main_psf_blind":
        status_dir = results_dir / "psf_blind_shard_status"
        master_case_csv = results_dir / "psf_blind_case_execution_telemetry.csv"
        master_job_csv = results_dir / "psf_blind_job_execution_summary.csv"
    else:
        status_dir = results_dir / "shard_status"
        master_case_csv = results_dir / "master_case_execution_telemetry.csv"
        master_job_csv = results_dir / "master_job_execution_summary.csv"
    status_dir.mkdir(parents=True, exist_ok=True)
    overview_txt = status_dir / "all_shards_overview.txt"

    all_shards = ensure_method_shard_manifests(drive_root, suite_name=suite_name)
    shard_by_id = {int(s["shard_id"]): s for s in all_shards}
    selected_ids = _parse_shard_ids(shards_spec, max_shards=len(all_shards))
    gpu_banner = _query_gpu_line()

    recorded_case_keys = set()
    if master_case_csv.exists():
        with master_case_csv.open("r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("status") == "success":
                    recorded_case_keys.add((r.get("job_id", ""), r.get("case_id", "")))

    def append_case_telemetry(sid: int, job: Dict[str, Any], row: Dict[str, Any]) -> None:
        jid = job["job_id"]
        cid = str(row.get("case_id", ""))
        if not cid or (jid, cid) in recorded_case_keys:
            return
        write_header = not master_case_csv.exists()
        out_row = {
            "recorded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "shard_id": sid,
            "job_id": jid,
            "suite_name": job["suite_name"],
            "scene_name": job["scene_name"],
            "scene_display_name": _scene_title(job["scene_name"]),
            "method_name": job["method_name"],
            "case_id": cid,
            "psf_name": row.get("psf_name", ""),
            "psf_given_to_methods": row.get("psf_given_to_methods", ""),
            "downsampling_ratio": row.get("downsampling_ratio", ""),
            "msi_band_count": row.get("msi_band_count", ""),
            "spatial_snr": row.get("spatial_snr", ""),
            "spectral_snr": row.get("spectral_snr", ""),
            "gt_shape": row.get("gt_shape", ""),
            "lr_hsi_shape": row.get("lr_hsi_shape", ""),
            "hr_msi_shape": row.get("hr_msi_shape", ""),
            "framework": row.get("framework", ""),
            "gpu_name": row.get("gpu_name", ""),
            "training_time_sec": row.get("training_time_sec", ""),
            "inference_time_sec": row.get("inference_time_sec", ""),
            "runtime_seconds": row.get("runtime_seconds", ""),
            "gpu_baseline_memory_mb": row.get("gpu_baseline_memory_mb", ""),
            "gpu_peak_memory_mb": row.get("gpu_peak_memory_mb", row.get("gpu_memory_mb", "")),
            "num_parameters": row.get("num_parameters", ""),
            "flops": row.get("flops", ""),
            "status": row.get("status", ""),
            "error": row.get("error", ""),
        }
        master_case_csv.parent.mkdir(parents=True, exist_ok=True)
        with master_case_csv.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CASE_TELEMETRY_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(out_row)
        if out_row["status"] == "success":
            recorded_case_keys.add((jid, cid))

    def compute_job_stats(sid: int, job: Dict[str, Any]) -> Dict[str, Any]:
        done, exp = _count_verified_done(job)
        t_csv = Path(job["timing_csv_path"])
        tr_list, inf_list, wall_list, base_list, mem_list = [], [], [], [], []
        params_val, flops_val, gpu_val = "", "", ""
        if t_csv.exists():
            seen = set()
            with t_csv.open("r", newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if r.get("status") != "success":
                        continue
                    cid = r.get("case_id", "")
                    if cid in seen:
                        continue
                    seen.add(cid)
                    append_case_telemetry(sid, job, r)
                    tf_v = _safe_float(r.get("training_time_sec"))
                    if_v = _safe_float(r.get("inference_time_sec"))
                    wf_v = _safe_float(r.get("runtime_seconds"))
                    bf_v = _safe_float(r.get("gpu_baseline_memory_mb"))
                    mf_v = _safe_float(r.get("gpu_peak_memory_mb") or r.get("gpu_memory_mb"))
                    if tf_v is not None:
                        tr_list.append(tf_v)
                    if if_v is not None:
                        inf_list.append(if_v)
                    if wf_v is not None:
                        wall_list.append(wf_v)
                    if bf_v is not None:
                        base_list.append(bf_v)
                    if mf_v is not None:
                        mem_list.append(mf_v)
                    if not params_val and r.get("num_parameters"):
                        params_val = r["num_parameters"]
                    if not flops_val and r.get("flops"):
                        flops_val = r["flops"]
                    if not gpu_val and r.get("gpu_name"):
                        gpu_val = r["gpu_name"]
        return {
            "shard_id": sid,
            "job_id": job["job_id"],
            "suite_name": job["suite_name"],
            "scene_name": job["scene_name"],
            "scene_display_name": _scene_title(job["scene_name"]),
            "method_name": job["method_name"],
            "done_cases": done,
            "expected_cases": exp,
            "complete": done >= exp,
            "mean_training_time_sec": round(float(np.mean(tr_list)), 4) if tr_list else "",
            "std_training_time_sec": round(float(np.std(tr_list)), 4) if tr_list else "",
            "median_training_time_sec": round(float(np.median(tr_list)), 4) if tr_list else "",
            "mean_inference_time_sec": round(float(np.mean(inf_list)), 6) if inf_list else "",
            "std_inference_time_sec": round(float(np.std(inf_list)), 6) if inf_list else "",
            "mean_case_wall_sec": round(float(np.mean(wall_list)), 4) if wall_list else "",
            "sum_cases_wall_min": round(float(np.sum(wall_list)) / 60.0, 2) if wall_list else 0.0,
            "max_gpu_baseline_memory_mb": round(float(np.max(base_list)), 2) if base_list else "",
            "max_gpu_peak_memory_mb": round(float(np.max(mem_list)), 2) if mem_list else "",
            "num_parameters": params_val,
            "flops": flops_val,
            "gpu_name": gpu_val,
        }

    def refresh_drive_summaries(t_start: float, phase: str) -> Tuple[int, int]:
        now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        elapsed_min = round((time.perf_counter() - t_start) / 60.0, 2)
        all_job_rows: List[Dict[str, Any]] = []
        grand_done, grand_exp = 0, 0
        overview_lines = [
            f"HyperBench v0.2 — 6 Method Shards Run Status: {phase}",
            f"Updated: {now_utc} | Session Elapsed: {elapsed_min:.2f} min | GPU: {gpu_banner}",
            "=" * 116,
        ]
        for s in all_shards:
            sid = int(s["shard_id"])
            m_name = s["method_name"]
            s_rows = [compute_job_stats(sid, j) for j in s["jobs"]]
            all_job_rows.extend(s_rows)
            s_done = sum(r["done_cases"] for r in s_rows)
            s_exp = sum(r["expected_cases"] for r in s_rows)
            grand_done += s_done
            grand_exp += s_exp
            s_lines = [
                f"Shard {sid:02d} ({m_name}): {_ascii_bar(s_done, s_exp)} | Phase: {phase}",
                "-" * 116,
            ]
            for r in s_rows:
                tag = "OK" if r["complete"] else "PENDING"
                mtr = f"{r['mean_training_time_sec']:.2f}s" if isinstance(r["mean_training_time_sec"], float) else "n/a"
                vram = f"{r['max_gpu_peak_memory_mb']:.1f}MB" if isinstance(r["max_gpu_peak_memory_mb"], float) else "n/a"
                s_lines.append(
                    f"  [{tag:<7s}] {r['scene_display_name']:<22s} | {r['method_name']:<12s} | "
                    f"{r['done_cases']:3d}/{r['expected_cases']:3d} | mean_train={mtr:>8s} | "
                    f"wall={r['sum_cases_wall_min']:6.2f}m | peak_VRAM={vram:>9s}"
                )
            (status_dir / f"shard_{sid:02d}_{m_name}_status.txt").write_text(
                "\n".join(s_lines) + "\n", encoding="utf-8"
            )
            overview_lines.extend(s_lines + [""])

        overview_lines.insert(2, f"Overall Progress: {_ascii_bar(grand_done, grand_exp)}")
        overview_txt.write_text("\n".join(overview_lines) + "\n", encoding="utf-8")
        with master_job_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=JOB_SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(all_job_rows)
        return grand_done, grand_exp

    study_t0 = time.perf_counter()
    grand_done, grand_exp = refresh_drive_summaries(study_t0, "STARTING_OR_RESUMING")
    print("=" * 116)
    print(f"HYPERBENCH ({suite_name}) — {len(all_shards)} METHOD SHARDS RUNNER (Selected Shards: {selected_ids})")
    print(f"GPU: {gpu_banner}")
    print(f"Overall Saved Progress: {_ascii_bar(grand_done, grand_exp)}")
    print("=" * 116, flush=True)

    tmp_jobs_dir = Path("/content/tmp_method_shard_jobs") if Path("/content").exists() else Path(tempfile.gettempdir()) / "hb_jobs"
    tmp_jobs_dir.mkdir(parents=True, exist_ok=True)
    local_cache_root.mkdir(parents=True, exist_ok=True)

    failed_jobs: List[str] = []

    for sid in selected_ids:
        shard = shard_by_id[sid]
        m_name = shard["method_name"]
        s_jobs = shard["jobs"]
        s_done = sum(_count_verified_done(j)[0] for j in s_jobs)
        s_exp = sum(_count_verified_done(j)[1] for j in s_jobs)

        print("\n" + "#" * 116)
        print(f"### SHARD {sid:02d}/{len(all_shards):02d} — {m_name.upper()} ({suite_name}, All 5 HSI Scenes) | {_ascii_bar(s_done, s_exp)}")
        print("#" * 116, flush=True)

        for j_idx, job in enumerate(s_jobs, start=1):
            job_id = job["job_id"]
            scene_disp = _scene_title(job["scene_name"])
            j_done, j_exp = _count_verified_done(job)
            if j_done >= j_exp:
                st = compute_job_stats(sid, job)
                print(
                    f"  [SKIP S{sid:02d} | {j_idx}/5] {scene_disp:<22s} | {m_name:<12s} | "
                    f"{j_done:2d}/{j_exp:2d} verified on Drive (wall={st['sum_cases_wall_min']:.2f}m)",
                    flush=True,
                )
                continue

            print(
                f"\n  >>> [START S{sid:02d} | Scene {j_idx}/5] {scene_disp} x {m_name} "
                f"({j_done}/{j_exp} done) | Fresh subprocess | GPU idle check: {_query_gpu_line()}",
                flush=True,
            )

            job_file = tmp_jobs_dir / f"{job_id}.json"
            job_file.write_text(json.dumps(job, indent=2), encoding="utf-8")
            cmd = [
                sys.executable,
                "-u",
                str(WORKER_SCRIPT),
                "--job-json",
                str(job_file),
                "--local-cache-root",
                str(local_cache_root),
            ]

            t_j0 = time.perf_counter()
            case_counter = [j_done]
            shard_counter = [s_done]
            grand_counter = [grand_done]
            job_wall_samples: List[float] = []

            def _on_event(ev: Dict[str, Any]) -> None:
                if ev.get("event") != "case_done":
                    return
                row = ev.get("row", {})
                append_case_telemetry(sid, job, row)
                status_v = row.get("status", "unknown")
                cid = row.get("case_id", "")
                psf = str(row.get("psf_name", ""))
                r_val = row.get("downsampling_ratio", "")
                c_val = row.get("msi_band_count", "")
                snr_v = row.get("spatial_snr", "")
                tr_s = _safe_float(row.get("training_time_sec"))
                in_s = _safe_float(row.get("inference_time_sec"))
                wa_s = _safe_float(row.get("runtime_seconds"))
                bm_mb = _safe_float(row.get("gpu_baseline_memory_mb"))
                pm_mb = _safe_float(row.get("gpu_peak_memory_mb") or row.get("gpu_memory_mb"))

                if status_v == "success":
                    case_counter[0] += 1
                    shard_counter[0] += 1
                    grand_counter[0] += 1
                    if wa_s is not None:
                        job_wall_samples.append(wa_s)

                rem_job = max(0, j_exp - case_counter[0])
                eta_job_s = (float(np.mean(job_wall_samples)) * rem_job) if job_wall_samples else float("nan")
                if print_each_case or status_v != "success":
                    snr_int = int(round(float(snr_v))) if _safe_float(snr_v) is not None else snr_v
                    tr_str = f"{tr_s:6.2f}s" if tr_s is not None else "   n/a"
                    in_str = f"{in_s:6.4f}s" if in_s is not None else "   n/a"
                    wa_str = f"{wa_s:6.2f}s" if wa_s is not None else "   n/a"
                    bm_str = f"{bm_mb:4.0f}" if bm_mb is not None else " n/a"
                    pm_str = f"{pm_mb:6.1f}MB" if pm_mb is not None else "    n/a"
                    err_note = f" | ERROR: {row.get('error')}" if status_v != "success" else ""
                    print(
                        f"  [S{sid:02d} {m_name:<12s} | {scene_disp:<21s} | {case_counter[0]:2d}/{j_exp:2d} | "
                        f"All {grand_counter[0]:4d}/{grand_exp}] {cid} {psf:<11s} r={str(r_val):>2s} c={str(c_val):>2s} "
                        f"({snr_int}dB) | train={tr_str} inf={in_str} wall={wa_str} | "
                        f"VRAM={bm_str}->{pm_str} | scene_ETA={_fmt_duration(eta_job_s)}{err_note}",
                        flush=True,
                    )

            rc, recent_logs = _spawn_worker_with_heartbeat(
                cmd,
                label=f"S{sid:02d} {m_name} | {scene_disp}",
                heartbeat_sec=heartbeat_sec,
                on_event=_on_event,
            )
            j_wall_min = (time.perf_counter() - t_j0) / 60.0
            s_done = shard_counter[0]
            grand_done = grand_counter[0]
            st = compute_job_stats(sid, job)

            if rc != 0 or not st["complete"]:
                failed_jobs.append(job_id)
                print(
                    f"  WARNING: {job_id} exited rc={rc} ({st['done_cases']}/{st['expected_cases']} complete). Last logs:",
                    flush=True,
                )
                for rl in recent_logs[-20:]:
                    print("    " + rl, flush=True)
            else:
                mtr = (
                    f"{st['mean_training_time_sec']:.2f}s +/- {st['std_training_time_sec']:.2f}s"
                    if isinstance(st["mean_training_time_sec"], float)
                    else "n/a"
                )
                minf = (
                    f"{st['mean_inference_time_sec']:.4f}s"
                    if isinstance(st["mean_inference_time_sec"], float)
                    else "n/a"
                )
                mvram = (
                    f"{st['max_gpu_peak_memory_mb']:.1f}MB"
                    if isinstance(st["max_gpu_peak_memory_mb"], float)
                    else "n/a"
                )
                print("-" * 116)
                print(
                    f"  >>> DONE [Shard {sid:02d} | Scene {j_idx}/5] {scene_disp} x {m_name} | "
                    f"{st['done_cases']}/{st['expected_cases']} cases in {j_wall_min:.2f} min | "
                    f"train={mtr} | inf={minf} | peak_VRAM={mvram} | params={st['num_parameters']}"
                )
                print(
                    f"      Shard {sid:02d} ({m_name}): {_ascii_bar(s_done, s_exp)} | "
                    f"Overall: {_ascii_bar(grand_done, grand_exp)}"
                )
                print("-" * 116, flush=True)

            grand_done, grand_exp = refresh_drive_summaries(
                study_t0,
                f"RUNNING (Shard {sid:02d} {m_name} Scene {j_idx}/5 done)",
            )

        print(f"\n*** COMPLETED SHARD {sid:02d}/{len(all_shards):02d} ({m_name}) — ALL 5 HSI SCENES FINISHED ***\n", flush=True)

    final_phase = "ALL_COMPLETE" if not failed_jobs else f"INCOMPLETE ({failed_jobs})"
    refresh_drive_summaries(study_t0, final_phase)
    try:
        os.sync()
    except Exception:
        pass
    print("\n" + overview_txt.read_text(encoding="utf-8"), flush=True)
    return 0 if not failed_jobs else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="HyperBench v0.2 — 6 Method Shards GPU Study Runner")
    parser.add_argument(
        "--drive-root",
        type=Path,
        default=Path("/content/drive/MyDrive/HSI SR"),
        help="Path to Google Drive HSI SR folder.",
    )
    parser.add_argument(
        "--local-cache-root",
        type=Path,
        default=Path("/content/local_cache"),
        help="Fast local VM SSD cache folder for degraded inputs.",
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="main_v02",
        choices=["main_v02", "main_psf_blind"],
        help="Study suite to run: 'main_v02' (oracle system_psf) or 'main_psf_blind' (psf_given_to_methods=none).",
    )
    parser.add_argument(
        "--shards",
        type=str,
        default="all",
        help="Method shard IDs to run (e.g. 'all', '1-3', '4', '1-6').",
    )
    parser.add_argument(
        "--heartbeat-sec",
        type=float,
        default=20.0,
        help="Seconds between stdout keep-alive heartbeat lines during long cases.",
    )
    parser.add_argument(
        "--quiet-cases",
        action="store_true",
        help="Only print job/shard summaries instead of every single case line.",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run 1 real full-resolution case per method in /tmp and exit.",
    )
    parser.add_argument(
        "--calibrate-scene",
        type=str,
        default="pavia_university",
        help="Scene key for --calibrate mode (default: pavia_university).",
    )
    args = parser.parse_args()

    if args.calibrate:
        rc = run_calibration(
            drive_root=args.drive_root,
            local_cache_root=args.local_cache_root,
            scene_name=args.calibrate_scene,
            suite_name=args.suite,
            heartbeat_sec=args.heartbeat_sec,
        )
        sys.exit(rc)

    rc = run_study(
        drive_root=args.drive_root,
        local_cache_root=args.local_cache_root,
        shards_spec=args.shards,
        suite_name=args.suite,
        heartbeat_sec=args.heartbeat_sec,
        print_each_case=not args.quiet_cases,
    )
    sys.exit(rc)


if __name__ == "__main__":
    main()
