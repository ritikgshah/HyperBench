# Author: Ritik Shah

"""Offline CPU metric scorer, CSV consolidator, and publication table/figure generator.

Runs entirely on a Colab CPU runtime (`0 GPU Compute Units`):
1. Scores every GPU-saved `.npz` prediction cube across all 30 `(scene, method)` jobs
   using RAM-aware, GIL-free multi-threaded NumPy/SciPy workers sharing one read-only
   `gt_hsi` cube in memory:
   - Full-scene native float64 metrics (`RMSE, PSNR, SSIM, UIQI, ERGAS, SAM`)
   - Held-out Phase-2 IEEE TGRS test-split metrics (`SPLIT_RMSE .. SPLIT_SAM`)
     evaluated on `image[tgrs_test_split_row:, :, :]`
   - Optional legacy bridge metrics (`include_legacy_v1_metrics=False` by default)
2. Merges GPU timing, parameter count, FLOPs, and peak VRAM columns from
   `results/raw_gpu_timings/`.
3. Exports consolidated master CSVs, unconfounded per-axis analytical summary CSVs
   (`by_rc`, `by_rc_vnir_swir_2scenes`, `by_ratio_c4`, `by_bands_r8`, `per_scene`,
   `by_psf`), publication-ready LaTeX `.tex` tables, and crisp vector `.pdf` figures
   (`PSFs.pdf`, `SRFs.pdf`, `fig_robustness_psnr.pdf`, `fig_robustness_sam.pdf`)
   ready for arXiv and IEEE IGARSS 2027.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _configure_paths() -> None:
    here = Path(__file__).resolve()
    examples_dir = here.parents[1]
    repo_root = here.parents[2]
    src_dir = repo_root / "src"
    for p in (str(src_dir), str(examples_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)


_configure_paths()

from baselines.study_protocol import (  # noqa: E402
    ALL_10_PSFS,
    ALL_6_METHODS,
    PSF_BLIND_SHARD_ORDER,
    SCENES_REGISTRY,
    build_all_phase1_jobs,
    build_psf_blind_jobs,
    build_suite_benchmark_config,
)
from hyperbench import (  # noqa: E402
    BenchmarkResults,
    evaluate_metrics,
    make_psf,
    resolve_scene_wavelengths,
)
from hyperbench.benchmark.generator import generate_cases  # noqa: E402
from hyperbench.benchmark.runner import _prepare_gt_scene  # noqa: E402
from hyperbench.degradations.srf import build_gaussian_srf, get_srf_band_specs  # noqa: E402
from hyperbench.io import load_hsi  # noqa: E402


PSF_DISPLAY = {
    "gaussian": "Gaussian",
    "kolmogorov": "Kolmog.",
    "airy": "Airy",
    "moffat": "Moffat",
    "sinc": "Sinc$^2$",
    "lorentzian2": "Lorentz$^2$",
    "hermite": "Hermite",
    "parabolic": "Parabolic",
    "gabor": "Gabor",
    "delta": "Delta",
}

PSF_DISPLAY_PLAIN = {
    "gaussian": "Gaussian",
    "kolmogorov": "Kolmogorov",
    "airy": "Airy",
    "moffat": "Moffat",
    "sinc": "Sinc²",
    "lorentzian2": "Lorentz²",
    "hermite": "Hermite",
    "parabolic": "Parabolic",
    "gabor": "Gabor",
    "delta": "Delta",
}

METHOD_ORDER = ["MIAE", "C2FF", "SDP", "SSSR", "SpectraLift", "SpectraMorph"]

METHOD_STYLE = {
    "MIAE": {"color": "#1f77b4", "marker": "o"},
    "C2FF": {"color": "#ff7f0e", "marker": "s"},
    "SDP": {"color": "#2ca02c", "marker": "^"},
    "SSSR": {"color": "#d62728", "marker": "v"},
    "SpectraLift": {"color": "#9467bd", "marker": "D"},
    "SpectraMorph": {"color": "#111111", "marker": "*"},
}

VNIR_SWIR_SCENES = ("dc_mall", "ksc")


def _as_float(val: Any) -> float:
    try:
        if val is None or val == "":
            return float("nan")
        return float(val)
    except Exception:
        return float("nan")


def _available_ram_bytes() -> Optional[int]:
    """Read MemAvailable in bytes from Linux /proc/meminfo when available."""
    meminfo = Path("/proc/meminfo")
    if not meminfo.exists():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2:
                    return int(parts[1]) * 1024
    except Exception:
        return None
    return None


def _select_safe_workers(
    gt_num_elements: int,
    requested_workers: Optional[int] = None,
) -> int:
    """Choose a safe CPU thread count that avoids OOM on large cubes (e.g., Pavia Centre).

    Each concurrent float64 SSIM/UIQI evaluation temporarily holds ~8.5x the float64
    cube size (~68 bytes per voxel). We budget at most 60% of MemAvailable.
    """
    cpu_cap = min(6, max(1, os.cpu_count() or 2))
    if requested_workers is not None and requested_workers > 0:
        return int(requested_workers)

    avail = _available_ram_bytes()
    if avail is None:
        return min(2, cpu_cap)

    # Subtract ~1.5 GB headroom for Python, matplotlib, and shared gt_hsi
    usable = max(0, int(avail * 0.60) - int(1.5 * (1024**3)))
    per_thread_bytes = max(1, int(gt_num_elements) * 68)
    mem_cap = max(1, usable // per_thread_bytes)
    return max(1, min(cpu_cap, mem_cap))


def _format_gpu_label(rows: Sequence[Dict[str, Any]]) -> str:
    gpu_names = sorted(
        {str(r.get("gpu_name", "")).strip() for r in rows if str(r.get("gpu_name", "")).strip()}
    )
    if not gpu_names:
        return "NVIDIA A100-SXM4"
    if len(gpu_names) == 1:
        return gpu_names[0]
    if all("A100-SXM4" in g for g in gpu_names):
        return "NVIDIA A100-SXM4 (80GB/40GB)"
    return ", ".join(gpu_names)


def _fmt_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m > 0:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def score_one_job(
    job: Dict[str, Any],
    scored_csv_path: Path,
    *,
    include_legacy_v1_metrics: bool = False,
    include_tgrs_split_metrics: bool = True,
    force_rescore: bool = False,
    num_workers: Optional[int] = None,
) -> tuple[List[Dict[str, Any]], int, bool]:
    """Score all saved `.npz` predictions for one `(suite, scene, method)` job on CPU.

    Returns `(rows, workers_used, loaded_from_cache)`.
    """
    pred_dir = Path(job["predictions_dir"])
    if not pred_dir.exists():
        return [], 0, False

    npz_files = sorted(pred_dir.glob("case_*.npz"))
    if not npz_files:
        return [], 0, False

    if scored_csv_path.exists() and not force_rescore:
        with scored_csv_path.open("r", newline="", encoding="utf-8") as f:
            existing_rows = list(csv.DictReader(f))
        existing_ids = {r.get("case_id") for r in existing_rows}
        has_split = (not include_tgrs_split_metrics) or (
            bool(existing_rows) and "SPLIT_PSNR" in existing_rows[0]
        )
        if has_split and all(p.stem in existing_ids for p in npz_files):
            return existing_rows, 0, True

    suite_name = str(job["suite_name"])
    scene_name = str(job["scene_name"])
    method_name = str(job["method_name"])
    cache_dir = Path(job["drive_cache_dir"])
    timing_csv = Path(job["timing_csv_path"])

    cfg = build_suite_benchmark_config(
        suite_name=suite_name,
        scene_name=scene_name,
        datasets_dir=Path(job["datasets_dir"]),
        cache_dir=cache_dir,
    )

    if (cache_dir / "gt_hsi.npz").exists():
        with np.load(cache_dir / "gt_hsi.npz") as z:
            gt_hsi = z["gt_hsi"].astype(np.float32)
    else:
        raw = load_hsi(cfg.scene_path, key=cfg.scene_key)
        gt_hsi = _prepare_gt_scene(raw, cfg)

    timing_by_case: Dict[str, Dict[str, Any]] = {}
    if timing_csv.exists():
        with timing_csv.open("r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                cid = r.get("case_id")
                if cid:
                    timing_by_case[cid] = r

    cases_by_id = {c.case_id: c for c in generate_cases(cfg)}
    split_row = int(SCENES_REGISTRY[scene_name]["tgrs_test_split_row"])

    def _score_single(npz_file: Path) -> Optional[Dict[str, Any]]:
        case_id = npz_file.stem
        case = cases_by_id.get(case_id)
        if case is None:
            return None

        with np.load(npz_file) as z:
            pred = z["prediction"].astype(np.float32)

        ch, cw, _ = pred.shape
        gt_eval = gt_hsi[:ch, :cw, :]

        m_v2 = evaluate_metrics(
            gt_eval,
            pred,
            metrics=cfg.metrics,
            downsample_ratio=case.downsample_ratio,
            legacy_v1=False,
        )

        row: Dict[str, Any] = dict(timing_by_case.get(case_id, {}))
        row["suite_name"] = suite_name
        row["case_id"] = case_id
        row["scene_name"] = scene_name
        row["method_name"] = method_name
        row["psf_name"] = case.psf_name
        row["downsample_mode"] = case.downsample_mode
        row["psf_given_to_methods"] = case.psf_given_to_methods
        row["wavelength_mode"] = case.wavelength_mode
        row["downsampling_ratio"] = case.downsample_ratio
        row["msi_band_count"] = case.msi_band_count
        row["spatial_snr"] = case.spatial_snr_db
        row["spectral_snr"] = case.spectral_snr_db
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

        if include_tgrs_split_metrics and split_row < ch:
            m_split = evaluate_metrics(
                gt_eval[split_row:, :, :],
                pred[split_row:, :, :],
                metrics=cfg.metrics,
                downsample_ratio=case.downsample_ratio,
                legacy_v1=False,
            )
            for k, v in m_split.items():
                row[f"SPLIT_{k}"] = v

        row["status"] = "success"
        return row

    workers = _select_safe_workers(gt_hsi.size, requested_workers=num_workers)
    results = BenchmarkResults()
    if workers <= 1:
        for npz_file in npz_files:
            row = _score_single(npz_file)
            if row is not None:
                results.add_row(row)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for row in ex.map(_score_single, npz_files):
                if row is not None:
                    results.add_row(row)

    scored_csv_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(scored_csv_path)
    del gt_hsi
    gc.collect()
    return results.rows, workers, False


def write_consolidated_csv(rows: Sequence[Dict[str, Any]], output_path: Path) -> None:
    if not rows:
        return
    res = BenchmarkResults()
    for r in rows:
        res.add_row(dict(r))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(output_path)


def generate_psf_latex_table(
    rows: Sequence[Dict[str, Any]],
    *,
    metric: str,
    higher_is_better: bool,
    methods: Sequence[str],
    scenes_filter: Sequence[str],
    caption: str,
    label: str,
    output_tex_path: Path,
    output_csv_path: Path,
) -> None:
    filtered = [r for r in rows if r.get("scene_name") in set(scenes_filter)]
    if not filtered:
        return

    # Order PSFs from easiest to hardest by mean PSNR across all methods
    psf_difficulty = {}
    for psf in ALL_10_PSFS:
        vals = [_as_float(r.get("PSNR")) for r in filtered if r.get("psf_name") == psf]
        vals = [v for v in vals if np.isfinite(v)]
        psf_difficulty[psf] = float(np.mean(vals)) if vals else -1e9
    ordered_psfs = sorted(ALL_10_PSFS, key=lambda p: -psf_difficulty[p])

    csv_rows: List[Dict[str, Any]] = []
    tex_lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.8pt}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{|l|" + "c|" * len(methods) + "}",
        r"\hline",
        "PSF & " + " & ".join(methods) + r" \\",
        r"\hline",
    ]

    for psf in ordered_psfs:
        means: Dict[str, float] = {}
        for m in methods:
            vals = [
                _as_float(r.get(metric))
                for r in filtered
                if r.get("psf_name") == psf and r.get("method_name") == m
            ]
            vals = [v for v in vals if np.isfinite(v)]
            means[m] = float(np.mean(vals)) if vals else float("nan")

        finite_vals = [v for v in means.values() if np.isfinite(v)]
        best_val = (
            max(finite_vals) if higher_is_better else min(finite_vals)
        ) if finite_vals else float("nan")

        row_cells = []
        csv_row: Dict[str, Any] = {"PSF": psf}
        for m in methods:
            val = means[m]
            csv_row[m] = round(val, 4) if np.isfinite(val) else ""
            if not np.isfinite(val):
                row_cells.append("--")
            elif np.isfinite(best_val) and abs(round(val, 2) - round(best_val, 2)) < 1e-9:
                row_cells.append(f"\\textbf{{{val:.2f}}}")
            else:
                row_cells.append(f"{val:.2f}")
        csv_rows.append(csv_row)
        tex_lines.append(f"{PSF_DISPLAY[psf]} & " + " & ".join(row_cells) + r" \\")
        tex_lines.append(r"\hline")

    tex_lines.extend([r"\end{tabular}", r"\end{table}"])
    output_tex_path.parent.mkdir(parents=True, exist_ok=True)
    output_tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    with output_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["PSF", *methods])
        writer.writeheader()
        writer.writerows(csv_rows)


def generate_efficiency_table(
    main_rows: Sequence[Dict[str, Any]],
    output_tex_path: Path,
    output_csv_path: Path,
) -> None:
    """Generate dedicated-GPU computational complexity & runtime summary table."""
    if not main_rows:
        return

    gpu_label = _format_gpu_label(main_rows)
    csv_rows: List[Dict[str, Any]] = []
    tex_lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.0pt}",
        f"\\caption{{Mean computational complexity and dedicated {gpu_label} runtime and peak VRAM telemetry across all five benchmark scenes (290 cases per method).}}",
        r"\label{tab:efficiency}",
        r"\begin{tabular}{|l|c|c|c|c|c|}",
        r"\hline",
        r"Method & Params (M) & FLOPs (G) & VRAM (MB) & Train (s) & Infer (s) \\",
        r"\hline",
    ]

    for m in METHOD_ORDER:
        sub = [r for r in main_rows if r.get("method_name") == m]
        if not sub:
            continue

        def _mean_col(col: str, scale: float = 1.0) -> float:
            vals = [_as_float(r.get(col)) * scale for r in sub]
            vals = [v for v in vals if np.isfinite(v)]
            return float(np.mean(vals)) if vals else float("nan")

        params_m = _mean_col("num_parameters", 1e-6)
        flops_g = _mean_col("flops", 1e-9)
        vram_mb = _mean_col("gpu_peak_memory_mb", 1.0)
        train_s = _mean_col("training_time_sec", 1.0)
        infer_s = _mean_col("inference_time_sec", 1.0)

        csv_rows.append(
            {
                "Method": m,
                "Params_M": round(params_m, 4) if np.isfinite(params_m) else "",
                "FLOPs_G": round(flops_g, 4) if np.isfinite(flops_g) else "",
                "Peak_VRAM_MB": round(vram_mb, 2) if np.isfinite(vram_mb) else "",
                "Train_sec": round(train_s, 3) if np.isfinite(train_s) else "",
                "Infer_sec": round(infer_s, 5) if np.isfinite(infer_s) else "",
            }
        )
        c_p = f"{params_m:.4f}" if np.isfinite(params_m) else "--"
        c_f = f"{flops_g:.2f}" if np.isfinite(flops_g) else "--"
        c_v = f"{vram_mb:.1f}" if np.isfinite(vram_mb) else "--"
        c_t = f"{train_s:.2f}" if np.isfinite(train_s) else "--"
        c_i = f"{infer_s:.4f}" if np.isfinite(infer_s) else "--"
        tex_lines.append(f"{m} & {c_p} & {c_f} & {c_v} & {c_t} & {c_i} \\\\")
        tex_lines.append(r"\hline")

    if csv_rows:
        tex_lines.extend([r"\end{tabular}", r"\end{table}"])
        output_tex_path.parent.mkdir(parents=True, exist_ok=True)
        output_tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
        with output_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)


def generate_igarss_tables(
    main_rows: Sequence[Dict[str, Any]],
    tables_dir: Path,
) -> None:
    """Generate clean, self-contained IGARSS 2027 overall summary and per-scene PSNR tables."""
    if not main_rows:
        return

    tables_dir.mkdir(parents=True, exist_ok=True)
    gpu_label = _format_gpu_label(main_rows)

    # 1. Overall 5-scene quality + PSF spread + compute table
    overall_rows: List[Dict[str, Any]] = []
    for m in METHOD_ORDER:
        sub = [r for r in main_rows if r.get("method_name") == m]
        if not sub:
            continue

        def _mean(col: str, scale: float = 1.0) -> float:
            vals = [_as_float(r.get(col)) * scale for r in sub]
            vals = [v for v in vals if np.isfinite(v)]
            return float(np.mean(vals)) if vals else float("nan")

        psf_psnr_means = []
        psf_sam_means = []
        for psf in ALL_10_PSFS:
            pv = [_as_float(r.get("PSNR")) for r in sub if r.get("psf_name") == psf]
            pv = [v for v in pv if np.isfinite(v)]
            if pv:
                psf_psnr_means.append(float(np.mean(pv)))
            sv = [_as_float(r.get("SAM")) for r in sub if r.get("psf_name") == psf]
            sv = [v for v in sv if np.isfinite(v)]
            if sv:
                psf_sam_means.append(float(np.mean(sv)))

        psf_psnr_spread = (
            (max(psf_psnr_means) - min(psf_psnr_means)) if len(psf_psnr_means) >= 2 else float("nan")
        )
        psf_sam_spread = (
            (max(psf_sam_means) - min(psf_sam_means)) if len(psf_sam_means) >= 2 else float("nan")
        )

        overall_rows.append(
            {
                "Method": m,
                "PSNR": _mean("PSNR"),
                "PSF_Spread_dB": psf_psnr_spread,
                "SAM": _mean("SAM"),
                "PSF_SAM_Spread_deg": psf_sam_spread,
                "ERGAS": _mean("ERGAS"),
                "SSIM": _mean("SSIM"),
                "RMSE": _mean("RMSE"),
                "UIQI": _mean("UIQI"),
                "Train_s": _mean("training_time_sec"),
                "Infer_s": _mean("inference_time_sec"),
                "Peak_VRAM_MB": _mean("gpu_peak_memory_mb"),
                "Params_M": _mean("num_parameters", 1e-6),
                "FLOPs_G": _mean("flops", 1e-9),
            }
        )

    if overall_rows:
        def _best(col: str, higher: bool) -> float:
            vals = [r[col] for r in overall_rows if np.isfinite(r[col])]
            if not vals:
                return float("nan")
            return max(vals) if higher else min(vals)

        b_psnr = _best("PSNR", True)
        b_spread = _best("PSF_Spread_dB", False)
        b_sam = _best("SAM", False)
        b_ergas = _best("ERGAS", False)
        b_ssim = _best("SSIM", True)

        def _fmt(v: float, best: float, nd: int = 2) -> str:
            if not np.isfinite(v):
                return "--"
            s = f"{v:.{nd}f}"
            if np.isfinite(best) and abs(round(v, nd) - round(best, nd)) < 1e-9:
                return f"\\textbf{{{s}}}"
            return s

        tex_lines = [
            r"\begin{table*}[!t]",
            r"\centering",
            f"\\caption{{Overall cross-method quality, cross-PSF robustness, and computational cost across all five benchmark scenes in HyperBench (290 physically valid cases per method; {len(main_rows):,} runs on dedicated {gpu_label} GPUs). Best accuracy and stability values in \\textbf{{bold}}.}}",
            r"\label{tab:igarss-overall}",
            r"\setlength{\tabcolsep}{5pt}",
            r"\begin{tabular}{@{}lcccccccc@{}}",
            r"\toprule",
            r"\textbf{Method} & \textbf{PSNR (dB) $\uparrow$} & \textbf{PSF Spread (dB) $\downarrow$} & \textbf{SAM ($^\circ$) $\downarrow$} & \textbf{ERGAS $\downarrow$} & \textbf{SSIM $\uparrow$} & \textbf{Train (s)} & \textbf{Peak VRAM (MB)} & \textbf{Params (M)} \\",
            r"\midrule",
        ]
        for r in overall_rows:
            m = r["Method"]
            t_s = f"{r['Train_s']:.1f}" if np.isfinite(r["Train_s"]) else "--"
            v_mb = f"{r['Peak_VRAM_MB']:.0f}" if np.isfinite(r["Peak_VRAM_MB"]) else "--"
            p_m = f"{r['Params_M']:.3f}" if np.isfinite(r["Params_M"]) else "--"
            tex_lines.append(
                f"{m}~\\citep{{{m}}} & "
                f"{_fmt(r['PSNR'], b_psnr, 2)} & "
                f"{_fmt(r['PSF_Spread_dB'], b_spread, 2)} & "
                f"{_fmt(r['SAM'], b_sam, 2)} & "
                f"{_fmt(r['ERGAS'], b_ergas, 2)} & "
                f"{_fmt(r['SSIM'], b_ssim, 4)} & "
                f"{t_s} & {v_mb} & {p_m} \\\\"
            )
        tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
        (tables_dir / "table_igarss_overall_summary.tex").write_text(
            "\n".join(tex_lines) + "\n", encoding="utf-8"
        )
        with (tables_dir / "table_igarss_overall_summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(overall_rows[0].keys()))
            writer.writeheader()
            for r in overall_rows:
                writer.writerow(
                    {k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in r.items()}
                )

    # 2. Compact per-scene mean PSNR table
    scene_order = ["dc_mall", "ksc", "pavia_university", "pavia_center", "botswana"]
    scene_matrix: Dict[str, Dict[str, float]] = {m: {} for m in METHOD_ORDER}
    for m in METHOD_ORDER:
        for sc in scene_order:
            vals = [
                _as_float(r.get("PSNR"))
                for r in main_rows
                if r.get("method_name") == m and r.get("scene_name") == sc
            ]
            vals = [v for v in vals if np.isfinite(v)]
            scene_matrix[m][sc] = float(np.mean(vals)) if vals else float("nan")

    best_per_scene = {}
    for sc in scene_order:
        vals = [scene_matrix[m][sc] for m in METHOD_ORDER if np.isfinite(scene_matrix[m][sc])]
        best_per_scene[sc] = max(vals) if vals else float("nan")

    ps_lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Mean PSNR (dB; higher is better) per scene across all valid PSF and $(r, c)$ configurations in HyperBench (70 cases each on DC Mall and KSC; 50 each on Pavia U, Pavia C, and Botswana). Best per scene in \textbf{bold}.}",
        r"\label{tab:igarss-per-scene}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{DC Mall} & \textbf{KSC} & \textbf{Pavia U} & \textbf{Pavia C} & \textbf{Botswana} \\",
        r"\midrule",
    ]
    ps_csv_rows: List[Dict[str, Any]] = []
    for m in METHOD_ORDER:
        cells = []
        row_csv: Dict[str, Any] = {"Method": m}
        for sc in scene_order:
            v = scene_matrix[m][sc]
            row_csv[sc] = round(v, 4) if np.isfinite(v) else ""
            if not np.isfinite(v):
                cells.append("--")
            elif np.isfinite(best_per_scene[sc]) and abs(round(v, 2) - round(best_per_scene[sc], 2)) < 1e-9:
                cells.append(f"\\textbf{{{v:.2f}}}")
            else:
                cells.append(f"{v:.2f}")
        ps_csv_rows.append(row_csv)
        ps_lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    ps_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tables_dir / "table_igarss_per_scene_psnr.tex").write_text(
        "\n".join(ps_lines) + "\n", encoding="utf-8"
    )
    with (tables_dir / "table_igarss_per_scene_psnr.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=["Method", *scene_order])
        writer.writeheader()
        writer.writerows(ps_csv_rows)


def write_axis_breakdown_csvs(
    main_rows: Sequence[Dict[str, Any]],
    tables_dir: Path,
) -> None:
    """Export unconfounded per-(r,c), spatial-ratio, MSI-band, scene, and PSF CSVs."""
    if not main_rows:
        return
    tables_dir.mkdir(parents=True, exist_ok=True)
    metric_cols = ("RMSE", "PSNR", "SSIM", "UIQI", "ERGAS", "SAM")
    rc_order = [(4, 4), (8, 3), (8, 4), (8, 8), (8, 16), (16, 4), (32, 4)]

    def _summarize_group(
        src_rows: Sequence[Dict[str, Any]],
        group_name: str,
        keys: Sequence[Any],
        extractor,
        out_name: str,
        extra_cols: Sequence[str] = (),
    ) -> None:
        out_rows: List[Dict[str, Any]] = []
        for m in METHOD_ORDER:
            for k in keys:
                sub = [r for r in src_rows if r.get("method_name") == m and extractor(r) == k]
                if not sub:
                    continue
                entry: Dict[str, Any] = {"Method": m, group_name: k, "N": len(sub)}
                for col in (*metric_cols, *extra_cols):
                    vals = [_as_float(r.get(col)) for r in sub]
                    vals = [v for v in vals if np.isfinite(v)]
                    entry[f"{col}_mean"] = round(float(np.mean(vals)), 4) if vals else ""
                    entry[f"{col}_std"] = round(float(np.std(vals)), 4) if vals else ""
                out_rows.append(entry)
        if out_rows:
            with (tables_dir / out_name).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
                writer.writeheader()
                writer.writerows(out_rows)

    vnir_swir_rows = [r for r in main_rows if r.get("scene_name") in VNIR_SWIR_SCENES]
    c4_rows = [r for r in main_rows if int(float(r.get("msi_band_count", 0))) == 4]
    r8_rows = [r for r in main_rows if int(float(r.get("downsampling_ratio", 0))) == 8]
    r8_vnir_swir_rows = [r for r in vnir_swir_rows if int(float(r.get("downsampling_ratio", 0))) == 8]

    # 1. Exact per-(r, c) operating-point breakdowns (all 5 scenes & VNIR-SWIR 2-scene balanced)
    _summarize_group(
        main_rows,
        "rc_pair",
        [f"r{r}_c{c}" for r, c in rc_order],
        lambda r: f"r{int(float(r.get('downsampling_ratio', 0)))}_c{int(float(r.get('msi_band_count', 0)))}",
        "table_by_rc_summary.csv",
    )
    _summarize_group(
        vnir_swir_rows,
        "rc_pair",
        [f"r{r}_c{c}" for r, c in rc_order],
        lambda r: f"r{int(float(r.get('downsampling_ratio', 0)))}_c{int(float(r.get('msi_band_count', 0)))}",
        "table_by_rc_vnir_swir_2scenes.csv",
    )

    # 2. Controlled 1D spatial slice: r in {4, 8, 16, 32} at fixed c=4 (all 5 scenes, 50 cases/pt)
    _summarize_group(
        c4_rows,
        "downsampling_ratio",
        [4, 8, 16, 32],
        lambda r: int(float(r.get("downsampling_ratio", 0))),
        "table_by_ratio_c4_summary.csv",
    )

    # 3. Controlled 1D spectral slice: c in {3, 4, 8, 16} at fixed r=8 (VNIR-SWIR 2-scene balanced + all valid)
    _summarize_group(
        r8_vnir_swir_rows,
        "msi_band_count",
        [3, 4, 8, 16],
        lambda r: int(float(r.get("msi_band_count", 0))),
        "table_by_bands_r8_vnir_swir_summary.csv",
    )
    _summarize_group(
        r8_rows,
        "msi_band_count",
        [3, 4, 8, 16],
        lambda r: int(float(r.get("msi_band_count", 0))),
        "table_by_bands_r8_all_valid_summary.csv",
    )

    # 4. Per-scene (with efficiency) and per-PSF full-metric breakdowns
    _summarize_group(
        main_rows,
        "scene_name",
        ["dc_mall", "ksc", "pavia_university", "pavia_center", "botswana"],
        lambda r: str(r.get("scene_name", "")),
        "table_per_scene_full_metrics.csv",
        extra_cols=("training_time_sec", "inference_time_sec", "gpu_peak_memory_mb"),
    )
    _summarize_group(
        main_rows,
        "psf_name",
        ALL_10_PSFS,
        lambda r: str(r.get("psf_name", "")),
        "table_by_psf_full_metrics.csv",
    )


def plot_psfs_and_srfs(figures_dir: Path) -> None:
    """Plot publication-ready 10-PSF gallery (`PSFs.pdf`) and physical SRFs (`SRFs.pdf`)."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. PSFs.pdf
    fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.2))
    for idx, psf_name in enumerate(ALL_10_PSFS):
        ax = axes[idx // 5, idx % 5]
        kernel = make_psf(psf_name, sigma=3.4, kernel_radius=7, legacy_v1=False)
        im = ax.imshow(kernel, cmap="viridis")
        ax.set_title(PSF_DISPLAY_PLAIN[psf_name], fontsize=11, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "PSFs.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2. SRFs.pdf
    dc_wl = resolve_scene_wavelengths(191, scene_name="dc_mall")
    assert dc_wl is not None
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 6.6))
    sensor_titles = {
        3: "IKONOS 3-Band RGB (421–729 nm)",
        4: "IKONOS 4-Band RGB+NIR (421–893 nm)",
        8: "WorldView-2 8-Band VNIR (396–1043 nm)",
        16: "WorldView-3 16-Band VNIR+SWIR (397–2373 nm)",
    }
    for ax, c in zip(axes.flat, (3, 4, 8, 16)):
        specs = get_srf_band_specs(c)
        srf, _ = build_gaussian_srf(
            num_hsi_bands=len(dc_wl),
            band_specs=specs,
            fwhm_factor=4.2,
            wavelengths=dc_wl,
            min_coverage=0.80,
        )
        for b in range(c):
            ax.plot(dc_wl, srf[b], linewidth=1.6)
        ax.axvspan(430.0, 860.0, color="#9ecae1", alpha=0.22, label="ROSIS Pavia U/C (430–860 nm)")
        ax.axvline(447.2, color="#de2d26", linestyle="--", linewidth=1.2, label="Hyperion Botswana min (447.2 nm)")
        ax.set_title(sensor_titles[c], fontsize=11, fontweight="bold")
        ax.set_xlabel("Wavelength (nm)", fontsize=10)
        ax.set_ylabel("Normalized Response", fontsize=10)
        ax.tick_params(labelsize=9)
        ax.grid(True, alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, fontsize=10, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(figures_dir / "SRFs.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_three_panel_robustness(
    rows: Sequence[Dict[str, Any]],
    *,
    metric: str,
    ylabel: str,
    output_pdf_path: Path,
) -> None:
    """Plot unconfounded 3-panel robustness figure: (a) 10 PSFs, (b) r at c=4, (c) c at r=8."""
    if not rows:
        return

    psf_order_scores = {}
    for psf in ALL_10_PSFS:
        vals = [_as_float(r.get("PSNR")) for r in rows if r.get("psf_name") == psf]
        vals = [v for v in vals if np.isfinite(v)]
        psf_order_scores[psf] = float(np.mean(vals)) if vals else -1e9
    ordered_psfs = sorted(ALL_10_PSFS, key=lambda p: -psf_order_scores[p])

    ratios = [4, 8, 16, 32]
    bands_list = [3, 4, 8, 16]

    c4_rows = [r for r in rows if int(float(r.get("msi_band_count", 0))) == 4]
    r8_vnir_swir = [
        r
        for r in rows
        if int(float(r.get("downsampling_ratio", 0))) == 8
        and r.get("scene_name") in VNIR_SWIR_SCENES
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.4))

    # Panel (a): Metric vs 10 Optical PSFs (all 29 valid (scene, r, c) points per PSF)
    ax = axes[0]
    xs = np.arange(len(ordered_psfs))
    for m in METHOD_ORDER:
        means, stds = [], []
        for p in ordered_psfs:
            vals = [
                _as_float(r.get(metric))
                for r in rows
                if r.get("method_name") == m and r.get("psf_name") == p
            ]
            vals = [v for v in vals if np.isfinite(v)]
            means.append(float(np.mean(vals)) if vals else np.nan)
            stds.append(float(np.std(vals)) if vals else 0.0)
        st = METHOD_STYLE[m]
        ax.errorbar(
            xs,
            means,
            yerr=stds,
            label=m,
            color=st["color"],
            marker=st["marker"],
            markersize=5.5,
            linewidth=1.8,
            capsize=2.5,
            alpha=0.92,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels([PSF_DISPLAY_PLAIN[p] for p in ordered_psfs], rotation=35, ha="right", fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_title("(a) Across 10 Optical PSFs", fontweight="bold", fontsize=11)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.grid(True, alpha=0.28)

    # Panel (b): Controlled spatial scaling r in {4, 8, 16, 32} at fixed c=4 (all 5 scenes)
    ax = axes[1]
    xr = np.arange(len(ratios))
    for m in METHOD_ORDER:
        means, stds = [], []
        for r_val in ratios:
            vals = [
                _as_float(r.get(metric))
                for r in c4_rows
                if r.get("method_name") == m and int(float(r.get("downsampling_ratio", 0))) == r_val
            ]
            vals = [v for v in vals if np.isfinite(v)]
            means.append(float(np.mean(vals)) if vals else np.nan)
            stds.append(float(np.std(vals)) if vals else 0.0)
        st = METHOD_STYLE[m]
        ax.errorbar(
            xr,
            means,
            yerr=stds,
            label=m,
            color=st["color"],
            marker=st["marker"],
            markersize=5.5,
            linewidth=1.8,
            capsize=2.5,
            alpha=0.92,
        )
    ax.set_xticks(xr)
    ax.set_xticklabels([f"{rv}×" for rv in ratios], fontsize=9.5)
    ax.set_xlabel("Spatial Downsampling Factor r", fontsize=10)
    ax.set_title("(b) Spatial Ratio r (c = 4, 5 Scenes)", fontweight="bold", fontsize=11)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.grid(True, alpha=0.28)

    # Panel (c): Controlled spectral scaling c in {3, 4, 8, 16} at fixed r=8 (DC Mall & KSC)
    ax = axes[2]
    xc = np.arange(len(bands_list))
    for m in METHOD_ORDER:
        means, stds = [], []
        for c_val in bands_list:
            vals = [
                _as_float(r.get(metric))
                for r in r8_vnir_swir
                if r.get("method_name") == m and int(float(r.get("msi_band_count", 0))) == c_val
            ]
            vals = [v for v in vals if np.isfinite(v)]
            means.append(float(np.mean(vals)) if vals else np.nan)
            stds.append(float(np.std(vals)) if vals else 0.0)
        st = METHOD_STYLE[m]
        ax.errorbar(
            xc,
            means,
            yerr=stds,
            label=m,
            color=st["color"],
            marker=st["marker"],
            markersize=5.5,
            linewidth=1.8,
            capsize=2.5,
            alpha=0.92,
        )
    ax.set_xticks(xc)
    ax.set_xticklabels([str(cv) for cv in bands_list], fontsize=9.5)
    ax.set_xlabel("MSI Band Count c", fontsize=10)
    ax.set_title("(c) MSI Bands c (r = 8, DC Mall & KSC)", fontweight="bold", fontsize=11)
    ax.tick_params(axis="y", labelsize=9.5)
    ax.grid(True, alpha=0.28)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(METHOD_ORDER),
        frameon=True,
        fontsize=10,
        bbox_to_anchor=(0.5, 1.04),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf_path, bbox_inches="tight")
    plt.close(fig)


def write_tgrs_phase2_summary(main_rows: Sequence[Dict[str, Any]], output_csv: Path) -> None:
    """Summarize held-out TGRS test-split metrics across all 5 scenes for Phase 2."""
    if not main_rows:
        return
    summary_rows: List[Dict[str, Any]] = []
    for scene_name in SCENES_REGISTRY:
        for method_name in ALL_6_METHODS:
            sub = [
                r
                for r in main_rows
                if r.get("scene_name") == scene_name and r.get("method_name") == method_name
            ]
            if not sub:
                continue
            entry: Dict[str, Any] = {
                "scene_name": scene_name,
                "method_name": method_name,
                "num_cases": len(sub),
            }
            for col in (
                "SPLIT_RMSE",
                "SPLIT_PSNR",
                "SPLIT_SSIM",
                "SPLIT_UIQI",
                "SPLIT_ERGAS",
                "SPLIT_SAM",
                "PSNR",
                "SAM",
                "training_time_sec",
                "inference_time_sec",
                "num_parameters",
                "flops",
                "gpu_peak_memory_mb",
            ):
                vals = [_as_float(r.get(col)) for r in sub]
                vals = [v for v in vals if np.isfinite(v)]
                entry[f"{col}_mean"] = round(float(np.mean(vals)), 4) if vals else ""
                entry[f"{col}_std"] = round(float(np.std(vals)), 4) if vals else ""
            summary_rows.append(entry)

    if summary_rows:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        with output_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)


def run_full_cpu_scoring_and_plotting(
    drive_root: Path,
    *,
    force_rescore: bool = False,
    include_legacy_v1_metrics: bool = False,
    num_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """End-to-end offline CPU scoring, table generation, and vector PDF plotting."""
    hb_root = drive_root / "HyperBench_v0.2"
    results_dir = hb_root / "results"
    scored_dir = results_dir / "scored_csv"
    tables_dir = results_dir / "tables"
    figures_dir = hb_root / "figures"

    jobs = build_all_phase1_jobs(drive_root=drive_root, include_diag_suite=False)
    main_rows: List[Dict[str, Any]] = []

    avail_bytes = _available_ram_bytes()
    ram_str = f"{avail_bytes / (1024**3):.1f} GB avail" if avail_bytes else "unknown RAM"
    worker_desc = f"{num_workers} fixed" if (num_workers is not None and num_workers > 0) else "auto RAM-aware"
    print(
        f"Scoring {len(jobs)} jobs (1,740 cases) on CPU "
        f"(vCPUs={os.cpu_count()}, {ram_str}, threads={worker_desc}, "
        f"legacy_v1={include_legacy_v1_metrics}, tgrs_split=True)...",
        flush=True,
    )
    t_all = time.perf_counter()

    for idx, job in enumerate(jobs, start=1):
        suite = job["suite_name"]
        out_csv = scored_dir / suite / f"{job['scene_name']}__{job['method_name']}.csv"
        t_job = time.perf_counter()
        rows, used_w, from_cache = score_one_job(
            job,
            out_csv,
            include_legacy_v1_metrics=include_legacy_v1_metrics,
            include_tgrs_split_metrics=True,
            force_rescore=force_rescore,
            num_workers=num_workers,
        )
        dt_job = time.perf_counter() - t_job
        main_rows.extend(rows)

        psnr_vals = [_as_float(r.get("PSNR")) for r in rows]
        psnr_vals = [v for v in psnr_vals if np.isfinite(v)]
        sam_vals = [_as_float(r.get("SAM")) for r in rows]
        sam_vals = [v for v in sam_vals if np.isfinite(v)]
        m_psnr = float(np.mean(psnr_vals)) if psnr_vals else float("nan")
        m_sam = float(np.mean(sam_vals)) if sam_vals else float("nan")

        elapsed = time.perf_counter() - t_all
        eta = (elapsed / idx) * (len(jobs) - idx)
        mode_tag = "cached" if from_cache else f"{used_w}T"
        print(
            f"  [{idx:02d}/{len(jobs)}] {job['scene_name']:<16s} x {job['method_name']:<12s} | "
            f"{len(rows):2d}/{int(job['expected_cases']):2d} ({mode_tag:<6s}) | "
            f"PSNR={m_psnr:5.2f} dB, SAM={m_sam:4.2f} deg | "
            f"{dt_job:5.1f}s | ETA={_fmt_duration(eta)}",
            flush=True,
        )

    print("\nConsolidating CSVs, LaTeX tables, and vector PDF figures...", flush=True)
    write_consolidated_csv(main_rows, results_dir / "hyperbench_v02_main_all_runs.csv")
    write_tgrs_phase2_summary(
        main_rows,
        results_dir / "tgrs_phase2_unsupervised_5scenes_test_split_summary.csv",
    )

    # Generate publication-clean PSFs.pdf and SRFs.pdf
    plot_psfs_and_srfs(figures_dir)

    if main_rows:
        all_5_scenes = list(SCENES_REGISTRY.keys())

        generate_psf_latex_table(
            main_rows,
            metric="PSNR",
            higher_is_better=True,
            methods=METHOD_ORDER,
            scenes_filter=all_5_scenes,
            caption="Mean PSNR (dB; higher is better) per (method, PSF) across all five benchmark scenes and physically valid operating points in HyperBench (29 measurements per cell). Best PSNR per row in \\textbf{bold}.",
            label="tab:psf-psnr",
            output_tex_path=tables_dir / "table_psf_psnr_5scenes.tex",
            output_csv_path=tables_dir / "table_psf_psnr_5scenes.csv",
        )
        generate_psf_latex_table(
            main_rows,
            metric="SAM",
            higher_is_better=False,
            methods=METHOD_ORDER,
            scenes_filter=all_5_scenes,
            caption="Mean SAM (degrees; lower is better) per (method, PSF) across all five benchmark scenes and physically valid operating points in HyperBench (29 measurements per cell). Best SAM per row in \\textbf{bold}.",
            label="tab:psf-sam",
            output_tex_path=tables_dir / "table_psf_sam_5scenes.tex",
            output_csv_path=tables_dir / "table_psf_sam_5scenes.csv",
        )
        generate_efficiency_table(
            main_rows,
            output_tex_path=tables_dir / "table_efficiency_summary.tex",
            output_csv_path=tables_dir / "table_efficiency_summary.csv",
        )
        generate_igarss_tables(main_rows, tables_dir)
        write_axis_breakdown_csvs(main_rows, tables_dir)

        plot_three_panel_robustness(
            main_rows,
            metric="PSNR",
            ylabel="PSNR (dB)",
            output_pdf_path=figures_dir / "fig_robustness_psnr.pdf",
        )
        plot_three_panel_robustness(
            main_rows,
            metric="SAM",
            ylabel="SAM (degrees)",
            output_pdf_path=figures_dir / "fig_robustness_sam.pdf",
        )

    total_sec = time.perf_counter() - t_all
    print(f"\nAll CPU scoring & paper artifacts completed in {_fmt_duration(total_sec)}!", flush=True)
    return {
        "scored_main_rows": len(main_rows),
        "expected_main_rows": 1740,
        "elapsed_seconds": round(total_sec, 1),
        "results_dir": str(results_dir),
        "tables_dir": str(tables_dir),
        "figures_dir": str(figures_dir),
    }


def generate_dual_protocol_comparison_table(
    oracle_rows: Sequence[Dict[str, Any]],
    blind_rows: Sequence[Dict[str, Any]],
    *,
    output_tex_path: Path,
    output_csv_path: Path,
) -> None:
    """Write side-by-side Oracle-PSF vs. PSF-Blind comparison table (CSV + LaTeX)."""
    output_tex_path.parent.mkdir(parents=True, exist_ok=True)
    output_csv_path.parent.mkdir(parents=True, exist_ok=True)

    def _agg(rows_in: Sequence[Dict[str, Any]], m_name: str) -> Dict[str, float]:
        sub = [r for r in rows_in if r.get("method_name") == m_name]
        if not sub:
            return {}
        psf_psnr = [
            float(np.mean([_as_float(r.get("PSNR")) for r in sub if r.get("psf_name") == p]))
            for p in ALL_10_PSFS
            if any(r.get("psf_name") == p for r in sub)
        ]
        psf_psnr = [v for v in psf_psnr if np.isfinite(v)]
        return {
            "PSNR": float(np.nanmean([_as_float(r.get("PSNR")) for r in sub])),
            "PSF_Spread_dB": float(max(psf_psnr) - min(psf_psnr)) if psf_psnr else float("nan"),
            "SAM": float(np.nanmean([_as_float(r.get("SAM")) for r in sub])),
            "ERGAS": float(np.nanmean([_as_float(r.get("ERGAS")) for r in sub])),
            "SSIM": float(np.nanmean([_as_float(r.get("SSIM")) for r in sub])),
            "UIQI": float(np.nanmean([_as_float(r.get("UIQI")) for r in sub])),
            "Train_s": float(np.nanmean([_as_float(r.get("training_time_sec")) for r in sub])),
        }

    csv_rows: List[Dict[str, Any]] = []
    for m in METHOD_ORDER:
        o = _agg(oracle_rows, m)
        b = _agg(blind_rows, m)
        if not o or not b:
            continue
        csv_rows.append(
            {
                "Method": m,
                "Blind_PSNR": round(b["PSNR"], 4),
                "Oracle_PSNR": round(o["PSNR"], 4),
                "Delta_PSNR_dB": round(b["PSNR"] - o["PSNR"], 4),
                "Blind_PSF_Spread_dB": round(b["PSF_Spread_dB"], 4),
                "Oracle_PSF_Spread_dB": round(o["PSF_Spread_dB"], 4),
                "Blind_SAM": round(b["SAM"], 4),
                "Oracle_SAM": round(o["SAM"], 4),
                "Delta_SAM_deg": round(b["SAM"] - o["SAM"], 4),
                "Blind_ERGAS": round(b["ERGAS"], 4),
                "Oracle_ERGAS": round(o["ERGAS"], 4),
                "Blind_SSIM": round(b["SSIM"], 4),
                "Oracle_SSIM": round(o["SSIM"], 4),
                "Blind_UIQI": round(b["UIQI"], 4),
                "Oracle_UIQI": round(o["UIQI"], 4),
                "Blind_Train_s": round(b["Train_s"], 2),
                "Oracle_Train_s": round(o["Train_s"], 2),
            }
        )

    if not csv_rows:
        return

    with output_csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    best_blind_psnr = max(r["Blind_PSNR"] for r in csv_rows)
    best_blind_sam = min(r["Blind_SAM"] for r in csv_rows)
    best_blind_ssim = max(r["Blind_SSIM"] for r in csv_rows)
    best_blind_ergas = min(r["Blind_ERGAS"] for r in csv_rows)
    best_blind_spread = min(r["Blind_PSF_Spread_dB"] for r in csv_rows)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Operational PSF-Blind (Known-SRF, \texttt{psf\_given\_to\_methods=" + '"none"' + r"}) versus Non-Blind Oracle-PSF (\texttt{"system"}) benchmark across all 5 scenes and 10 optical PSFs (1,740 runs per protocol). $\Delta$ denotes PSF-Blind minus Oracle-PSF; \textbf{SpectraLift} and \textbf{SpectraMorph} are inherently PSF-blind ($\Delta = 0.00$). Best PSF-Blind scores in \textbf{bold}.}",
        r"\label{tab:dual-protocol}",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{lcccccccr}",
        r"\toprule",
        r"\textbf{Method} & \textbf{Blind PSNR} $\uparrow$ & \textbf{Oracle PSNR} & \textbf{$\Delta$PSNR} & \textbf{Blind Spread} $\downarrow$ & \textbf{Blind SAM} $\downarrow$ & \textbf{Blind ERGAS} $\downarrow$ & \textbf{Blind SSIM} $\uparrow$ & \textbf{Train (s)} $\downarrow$ \\",
        r"\midrule",
    ]
    for r in csv_rows:
        bp = f"\\textbf{{{r['Blind_PSNR']:.2f}}}" if abs(r["Blind_PSNR"] - best_blind_psnr) < 1e-4 else f"{r['Blind_PSNR']:.2f}"
        bs = f"\\textbf{{{r['Blind_PSF_Spread_dB']:.2f}}}" if abs(r["Blind_PSF_Spread_dB"] - best_blind_spread) < 1e-4 else f"{r['Blind_PSF_Spread_dB']:.2f}"
        bsam = f"\\textbf{{{r['Blind_SAM']:.2f}}}" if abs(r["Blind_SAM"] - best_blind_sam) < 1e-4 else f"{r['Blind_SAM']:.2f}"
        berg = f"\\textbf{{{r['Blind_ERGAS']:.2f}}}" if abs(r["Blind_ERGAS"] - best_blind_ergas) < 1e-4 else f"{r['Blind_ERGAS']:.2f}"
        bssim = f"\\textbf{{{r['Blind_SSIM']:.4f}}}" if abs(r["Blind_SSIM"] - best_blind_ssim) < 1e-4 else f"{r['Blind_SSIM']:.4f}"
        dp = f"{r['Delta_PSNR_dB']:+.2f}" if abs(r["Delta_PSNR_dB"]) >= 0.005 else "0.00"
        lines.append(
            f"{r['Method']} & {bp} & {r['Oracle_PSNR']:.2f} & {dp} & {bs} & {bsam} & {berg} & {bssim} & {r['Blind_Train_s']:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}"])
    output_tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_psf_blind_and_dual_protocol_scoring_and_plotting(
    drive_root: Path,
    *,
    force_rescore: bool = False,
    num_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Score all 20 `main_psf_blind` jobs, merge PSF-blind SpectraLift/SpectraMorph, and emit dual-protocol tables/plots."""
    hb_root = drive_root / "HyperBench_v0.2"
    results_dir = hb_root / "results"
    scored_dir = results_dir / "scored_csv"
    tables_blind_dir = results_dir / "tables_psf_blind"
    tables_oracle_dir = results_dir / "tables"
    figures_dir = hb_root / "figures"

    blind_jobs = build_psf_blind_jobs(drive_root=drive_root)
    blind_rows: List[Dict[str, Any]] = []

    avail_bytes = _available_ram_bytes()
    ram_str = f"{avail_bytes / (1024**3):.1f} GB avail" if avail_bytes else "unknown RAM"
    worker_desc = f"{num_workers} fixed" if (num_workers is not None and num_workers > 0) else "auto RAM-aware"
    print(
        f"Scoring {len(blind_jobs)} PSF-Blind jobs (1,160 new cases; SpectraLift & SpectraMorph reused) on CPU "
        f"(vCPUs={os.cpu_count()}, {ram_str}, threads={worker_desc})...",
        flush=True,
    )
    t_all = time.perf_counter()

    for idx, job in enumerate(blind_jobs, start=1):
        out_csv = scored_dir / "main_psf_blind" / f"{job['scene_name']}__{job['method_name']}.csv"
        t_job = time.perf_counter()
        rows, used_w, from_cache = score_one_job(
            job,
            out_csv,
            include_legacy_v1_metrics=False,
            include_tgrs_split_metrics=True,
            force_rescore=force_rescore,
            num_workers=num_workers,
        )
        dt_job = time.perf_counter() - t_job
        blind_rows.extend(rows)

        psnr_vals = [_as_float(r.get("PSNR")) for r in rows if np.isfinite(_as_float(r.get("PSNR")))]
        sam_vals = [_as_float(r.get("SAM")) for r in rows if np.isfinite(_as_float(r.get("SAM")))]
        m_psnr = float(np.mean(psnr_vals)) if psnr_vals else float("nan")
        m_sam = float(np.mean(sam_vals)) if sam_vals else float("nan")

        elapsed = time.perf_counter() - t_all
        eta = (elapsed / idx) * (len(blind_jobs) - idx)
        mode_tag = "cached" if from_cache else f"{used_w}T"
        print(
            f"  [{idx:02d}/{len(blind_jobs)}] {job['scene_name']:<16s} x {job['method_name']:<12s} | "
            f"{len(rows):2d}/{int(job['expected_cases']):2d} ({mode_tag:<6s}) | "
            f"PSNR={m_psnr:5.2f} dB, SAM={m_sam:4.2f} deg | "
            f"{dt_job:5.1f}s | ETA={_fmt_duration(eta)}",
            flush=True,
        )

    # Reuse the 580 already-scored SpectraLift & SpectraMorph runs (both are 100% PSF-blind)
    reused_count = 0
    for scene_name in SCENES_REGISTRY:
        for method_name in ("SpectraLift", "SpectraMorph"):
            src_csv = scored_dir / "main_v02" / f"{scene_name}__{method_name}.csv"
            if src_csv.exists():
                with src_csv.open("r", newline="", encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        r_copy = dict(r)
                        r_copy["suite_name"] = "main_psf_blind"
                        r_copy["psf_given_to_methods"] = "none"
                        blind_rows.append(r_copy)
                        reused_count += 1
    print(f"Merged {reused_count} inherently PSF-blind SpectraLift/SpectraMorph rows -> {len(blind_rows)} total PSF-Blind rows.", flush=True)

    write_consolidated_csv(blind_rows, results_dir / "hyperbench_psf_blind_all_runs.csv")
    write_tgrs_phase2_summary(
        blind_rows,
        results_dir / "tgrs_phase2_psf_blind_5scenes_test_split_summary.csv",
    )

    if blind_rows:
        all_5_scenes = list(SCENES_REGISTRY.keys())
        generate_psf_latex_table(
            blind_rows,
            metric="PSNR",
            higher_is_better=True,
            methods=METHOD_ORDER,
            scenes_filter=all_5_scenes,
            caption="PSF-Blind / Known-SRF mean PSNR (dB; higher is better) per (method, PSF) across all five benchmark scenes (29 measurements per cell). Best PSNR per row in \\textbf{bold}.",
            label="tab:psf-blind-psnr",
            output_tex_path=tables_blind_dir / "table_psf_psnr_5scenes.tex",
            output_csv_path=tables_blind_dir / "table_psf_psnr_5scenes.csv",
        )
        generate_psf_latex_table(
            blind_rows,
            metric="SAM",
            higher_is_better=False,
            methods=METHOD_ORDER,
            scenes_filter=all_5_scenes,
            caption="PSF-Blind / Known-SRF mean SAM (degrees; lower is better) per (method, PSF) across all five benchmark scenes (29 measurements per cell). Best SAM per row in \\textbf{bold}.",
            label="tab:psf-blind-sam",
            output_tex_path=tables_blind_dir / "table_psf_sam_5scenes.tex",
            output_csv_path=tables_blind_dir / "table_psf_sam_5scenes.csv",
        )
        generate_efficiency_table(
            blind_rows,
            output_tex_path=tables_blind_dir / "table_efficiency_summary.tex",
            output_csv_path=tables_blind_dir / "table_efficiency_summary.csv",
        )
        generate_igarss_tables(blind_rows, tables_blind_dir)
        write_axis_breakdown_csvs(blind_rows, tables_blind_dir)

        plot_three_panel_robustness(
            blind_rows,
            metric="PSNR",
            ylabel="PSNR (dB)",
            output_pdf_path=figures_dir / "fig_psf_blind_robustness_psnr.pdf",
        )
        plot_three_panel_robustness(
            blind_rows,
            metric="SAM",
            ylabel="SAM (degrees)",
            output_pdf_path=figures_dir / "fig_psf_blind_robustness_sam.pdf",
        )

    # Dual-Protocol Comparison (Oracle-PSF vs PSF-Blind)
    oracle_csv = results_dir / "hyperbench_v02_main_all_runs.csv"
    dual_written = False
    if oracle_csv.exists() and blind_rows:
        with oracle_csv.open("r", newline="", encoding="utf-8") as f:
            oracle_rows = list(csv.DictReader(f))
        for dst_dir in (tables_blind_dir, tables_oracle_dir):
            generate_dual_protocol_comparison_table(
                oracle_rows,
                blind_rows,
                output_tex_path=dst_dir / "table_dual_protocol_oracle_vs_blind.tex",
                output_csv_path=dst_dir / "table_dual_protocol_oracle_vs_blind.csv",
            )
        dual_written = True

    total_sec = time.perf_counter() - t_all
    print(f"\nAll PSF-Blind & Dual-Protocol CPU artifacts completed in {_fmt_duration(total_sec)}!", flush=True)
    return {
        "scored_psf_blind_rows": len(blind_rows),
        "expected_psf_blind_rows": 1740,
        "reused_psf_blind_rows": reused_count,
        "dual_protocol_table_written": dual_written,
        "elapsed_seconds": round(total_sec, 1),
        "tables_psf_blind_dir": str(tables_blind_dir),
        "figures_dir": str(figures_dir),
    }


plot_psfs_and_srfs_v02 = plot_psfs_and_srfs

__all__ = [
    "generate_dual_protocol_comparison_table",
    "generate_efficiency_table",
    "generate_igarss_tables",
    "generate_psf_latex_table",
    "plot_psfs_and_srfs",
    "plot_psfs_and_srfs_v02",
    "plot_three_panel_robustness",
    "run_full_cpu_scoring_and_plotting",
    "run_psf_blind_and_dual_protocol_scoring_and_plotting",
    "score_one_job",
    "write_axis_breakdown_csvs",
]
