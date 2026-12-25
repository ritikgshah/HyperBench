# Author: Ritik Shah

"""Offline CPU metric scorer, CSV consolidator, and paper table/figure generator.

Runs entirely on a Colab CPU runtime (`0 GPU Compute Units`):
1. Scores every GPU-saved `.npz` prediction cube across `main_v02` and
   `diag_optics_mismatch` with:
   - Full-scene HyperBench v0.2 vectorized float64 metrics (`RMSE, PSNR, SSIM, UIQI, ERGAS, SAM`)
   - Legacy v0.1 bridge metrics (`V1_PSNR, V1_SSIM, V1_ERGAS, V1_SAM`)
   - Held-out TGRS test-split metrics (`SPLIT_RMSE, SPLIT_PSNR, SPLIT_SSIM, SPLIT_UIQI, SPLIT_ERGAS, SPLIT_SAM`)
     evaluated on `image[tgrs_test_split_row:, :, :]` so Phase-2 TGRS comparisons
     against supervised methods require zero duplicate GPU runs.
2. Merges GPU timing, parameter count, FLOPs, and peak VRAM columns from
   `results/raw_gpu_timings/`.
3. Writes consolidated master CSVs, publication-ready LaTeX `.tex` tables, and
   vector `.pdf` figures for `HyperBench arXiv v2` and `IEEE IGARSS 2027`.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys
from typing import Any, Dict, List, Sequence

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
    PSF_DEPENDENT_METHODS,
    SCENES_REGISTRY,
    build_all_phase1_jobs,
    build_suite_benchmark_config,
)
from hyperbench import (  # noqa: E402
    BenchmarkResults,
    evaluate_metrics,
    make_psf,
    resolve_scene_wavelengths,
)
from hyperbench.benchmark.generator import generate_cases  # noqa: E402
from hyperbench.degradations.srf import build_gaussian_srf, get_srf_band_specs  # noqa: E402
from hyperbench.io import load_hsi  # noqa: E402
from hyperbench.benchmark.runner import _prepare_gt_scene  # noqa: E402


PSF_DISPLAY = {
    "gaussian": "Gaussian",
    "kolmogorov": "Kolmog.",
    "airy": "Airy",
    "moffat": "Moffat",
    "sinc": "Sinc",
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
    "sinc": "Sinc",
    "lorentzian2": "Lorentz^2",
    "hermite": "Hermite",
    "parabolic": "Parabolic",
    "gabor": "Gabor",
    "delta": "Delta",
}

METHOD_STYLE = {
    "MIAE": {"color": "#1f77b4", "marker": "o"},
    "C2FF": {"color": "#ff7f0e", "marker": "s"},
    "SDP": {"color": "#2ca02c", "marker": "^"},
    "SSSR": {"color": "#d62728", "marker": "v"},
    "SpectraLift": {"color": "#9467bd", "marker": "D"},
    "SpectraMorph": {"color": "#111111", "marker": "*"},
}


def score_one_job(
    job: Dict[str, Any],
    scored_csv_path: Path,
    *,
    include_legacy_v1_metrics: bool = True,
    include_tgrs_split_metrics: bool = True,
    force_rescore: bool = False,
) -> List[Dict[str, Any]]:
    """Score all saved `.npz` predictions for one `(suite, scene, method)` job on CPU."""
    pred_dir = Path(job["predictions_dir"])
    if not pred_dir.exists():
        return []

    npz_files = sorted(pred_dir.glob("case_*.npz"))
    if not npz_files:
        return []

    if scored_csv_path.exists() and not force_rescore:
        with scored_csv_path.open("r", newline="", encoding="utf-8") as f:
            existing_rows = list(csv.DictReader(f))
        existing_ids = {r.get("case_id") for r in existing_rows}
        if all(p.stem in existing_ids for p in npz_files):
            return existing_rows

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

    results = BenchmarkResults()
    for npz_file in npz_files:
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
        results.add_row(row)

    scored_csv_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(scored_csv_path)
    return results.rows


def write_consolidated_csv(rows: Sequence[Dict[str, Any]], output_path: Path) -> None:
    if not rows:
        return
    res = BenchmarkResults()
    for r in rows:
        res.add_row(dict(r))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(output_path)


def _as_float(val: Any) -> float:
    try:
        if val is None or val == "":
            return float("nan")
        return float(val)
    except Exception:
        return float("nan")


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
                row_cells.append(f"{{\\bf {val:.2f}}}")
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


def generate_matched_vs_mismatched_table(
    main_rows: Sequence[Dict[str, Any]],
    diag_rows: Sequence[Dict[str, Any]],
    output_tex_path: Path,
    output_csv_path: Path,
) -> None:
    if not diag_rows:
        return

    anchor_main = [
        r
        for r in main_rows
        if r.get("scene_name") in {"dc_mall", "pavia_university"}
        and int(float(r.get("downsampling_ratio", 0))) == 8
        and int(float(r.get("msi_band_count", 0))) == 4
        and r.get("method_name") in set(PSF_DEPENDENT_METHODS)
    ]

    csv_rows: List[Dict[str, Any]] = []
    tex_lines = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\footnotesize",
        r"\caption{Diagnostic ablation at $(r=8, c=4)$ on Washington DC Mall and Pavia University: mean PSNR (dB) when PSF-dependent methods receive the matched system PSF ($K = P_{\mathrm{optics}} * B_r$) vs.\ the mismatched optics-only PSF ($P_{\mathrm{optics}}$) on identical degraded observations.}",
        r"\label{tab:matched-vs-mismatched-psf}",
        r"\begin{tabular}{|l|cc|cc|cc|cc|}",
        r"\hline",
        r" & \multicolumn{2}{c|}{MIAE} & \multicolumn{2}{c|}{SSSR} & \multicolumn{2}{c|}{SDP} & \multicolumn{2}{c|}{C2FF} \\",
        r"PSF & Optics & System & Optics & System & Optics & System & Optics & System \\",
        r"\hline",
    ]

    for psf in ALL_10_PSFS:
        cells = []
        c_row: Dict[str, Any] = {"PSF": psf}
        for m in ("MIAE", "SSSR", "SDP", "C2FF"):
            v_opt = [
                _as_float(r.get("PSNR"))
                for r in diag_rows
                if r.get("psf_name") == psf and r.get("method_name") == m
            ]
            v_sys = [
                _as_float(r.get("PSNR"))
                for r in anchor_main
                if r.get("psf_name") == psf and r.get("method_name") == m
            ]
            v_opt = [x for x in v_opt if np.isfinite(x)]
            v_sys = [x for x in v_sys if np.isfinite(x)]
            m_opt = float(np.mean(v_opt)) if v_opt else float("nan")
            m_sys = float(np.mean(v_sys)) if v_sys else float("nan")
            c_row[f"{m}_optics_PSNR"] = round(m_opt, 4) if np.isfinite(m_opt) else ""
            c_row[f"{m}_system_PSNR"] = round(m_sys, 4) if np.isfinite(m_sys) else ""
            c_row[f"{m}_gain_dB"] = (
                round(m_sys - m_opt, 4) if (np.isfinite(m_opt) and np.isfinite(m_sys)) else ""
            )
            cells.append(f"{m_opt:.2f}" if np.isfinite(m_opt) else "--")
            cells.append(f"{{\\bf {m_sys:.2f}}}" if np.isfinite(m_sys) else "--")

        csv_rows.append(c_row)
        tex_lines.append(f"{PSF_DISPLAY[psf]} & " + " & ".join(cells) + r" \\")
        tex_lines.append(r"\hline")

    tex_lines.extend([r"\end{tabular}", r"\end{table*}"])
    output_tex_path.parent.mkdir(parents=True, exist_ok=True)
    output_tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    with output_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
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

    gpu_names = sorted({str(r.get("gpu_name", "")).strip() for r in main_rows if str(r.get("gpu_name", "")).strip()})
    gpu_label = gpu_names[0] if len(gpu_names) == 1 else (", ".join(gpu_names) if gpu_names else "GPU")

    methods = ["MIAE", "C2FF", "SDP", "SSSR", "SpectraLift", "SpectraMorph"]
    csv_rows: List[Dict[str, Any]] = []
    tex_lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\footnotesize",
        f"\\caption{{Mean computational complexity and dedicated {gpu_label} runtime/VRAM telemetry across all five scenes in HyperBench v0.2.}}",
        r"\label{tab:efficiency-v02}",
        r"\begin{tabular}{|l|c|c|c|c|c|}",
        r"\hline",
        r"Method & Params (M) & FLOPs (G) & Peak VRAM (MB) & Train (s) & Infer (s) \\",
        r"\hline",
    ]

    for m in methods:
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
    """Generate compact IGARSS 2027 overall summary and per-scene PSNR tables."""
    if not main_rows:
        return

    tables_dir.mkdir(parents=True, exist_ok=True)
    gpu_names = sorted(
        {str(r.get("gpu_name", "")).strip() for r in main_rows if str(r.get("gpu_name", "")).strip()}
    )
    gpu_label = gpu_names[0] if len(gpu_names) == 1 else (", ".join(gpu_names) if gpu_names else "GPU")
    methods = ["MIAE", "C2FF", "SDP", "SSSR", "SpectraLift", "SpectraMorph"]

    # 1. Overall 5-scene quality + PSF spread + compute table
    overall_rows: List[Dict[str, Any]] = []
    for m in methods:
        sub = [r for r in main_rows if r.get("method_name") == m]
        if not sub:
            continue

        def _mean(col: str, scale: float = 1.0) -> float:
            vals = [_as_float(r.get(col)) * scale for r in sub]
            vals = [v for v in vals if np.isfinite(v)]
            return float(np.mean(vals)) if vals else float("nan")

        psf_psnr_means = []
        for psf in ALL_10_PSFS:
            pv = [_as_float(r.get("PSNR")) for r in sub if r.get("psf_name") == psf]
            pv = [v for v in pv if np.isfinite(v)]
            if pv:
                psf_psnr_means.append(float(np.mean(pv)))
        psf_spread = (max(psf_psnr_means) - min(psf_psnr_means)) if len(psf_psnr_means) >= 2 else float("nan")

        overall_rows.append(
            {
                "Method": m,
                "PSNR": _mean("PSNR"),
                "PSF_Spread_dB": psf_spread,
                "SAM": _mean("SAM"),
                "ERGAS": _mean("ERGAS"),
                "SSIM": _mean("SSIM"),
                "Train_s": _mean("training_time_sec"),
                "Peak_VRAM_MB": _mean("gpu_peak_memory_mb"),
                "Params_M": _mean("num_parameters", 1e-6),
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
            f"\\caption{{Overall cross-method quality, PSF robustness, and computational cost across all five benchmark scenes in HyperBench~v0.2 (290 physically valid cases per method; {len(main_rows):,} runs on a dedicated {gpu_label} GPU). Best accuracy values in \\textbf{{bold}}.}}",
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
                f"{m}~\\cite{{{m}}} & "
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
    scene_matrix: Dict[str, Dict[str, float]] = {m: {} for m in methods}
    for m in methods:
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
        vals = [scene_matrix[m][sc] for m in methods if np.isfinite(scene_matrix[m][sc])]
        best_per_scene[sc] = max(vals) if vals else float("nan")

    ps_lines = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Mean PSNR (dB; higher is better) per scene across all valid PSF and $(r, c)$ configurations in HyperBench~v0.2 (70 cases each on DC Mall and KSC; 50 each on Pavia U, Pavia C, and Botswana). Best per scene in \textbf{bold}.}",
        r"\label{tab:igarss-per-scene}",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\footnotesize",
        r"\begin{tabular}{@{}lccccc@{}}",
        r"\toprule",
        r"\textbf{Method} & \textbf{DC Mall} & \textbf{KSC} & \textbf{Pavia U} & \textbf{Pavia C} & \textbf{Botswana} \\",
        r"\midrule",
    ]
    ps_csv_rows: List[Dict[str, Any]] = []
    for m in methods:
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


def write_v1_vs_v2_bridge_summary(
    main_rows: Sequence[Dict[str, Any]],
    output_csv_path: Path,
) -> None:
    """Summarize paired differences between native float64 v0.2 metrics and legacy V1_* metrics."""
    if not main_rows:
        return
    pairs = [("PSNR", "V1_PSNR"), ("SSIM", "V1_SSIM"), ("ERGAS", "V1_ERGAS"), ("SAM", "V1_SAM")]
    out_rows: List[Dict[str, Any]] = []
    for m in ["ALL", *ALL_6_METHODS]:
        sub = main_rows if m == "ALL" else [r for r in main_rows if r.get("method_name") == m]
        if not sub:
            continue
        entry: Dict[str, Any] = {"Method": m, "N": len(sub)}
        for col_v2, col_v1 in pairs:
            diffs = []
            v2_vals, v1_vals = [], []
            for r in sub:
                a = _as_float(r.get(col_v2))
                b = _as_float(r.get(col_v1))
                if np.isfinite(a) and np.isfinite(b):
                    v2_vals.append(a)
                    v1_vals.append(b)
                    diffs.append(a - b)
            entry[f"{col_v2}_mean"] = round(float(np.mean(v2_vals)), 4) if v2_vals else ""
            entry[f"{col_v1}_mean"] = round(float(np.mean(v1_vals)), 4) if v1_vals else ""
            entry[f"delta_{col_v2}_minus_V1_mean"] = round(float(np.mean(diffs)), 4) if diffs else ""
            entry[f"abs_delta_{col_v2}_mean"] = (
                round(float(np.mean(np.abs(diffs))), 4) if diffs else ""
            )
        out_rows.append(entry)

    if out_rows:
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with output_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            writer.writeheader()
            writer.writerows(out_rows)


def plot_psfs_and_srfs_v02(figures_dir: Path) -> None:
    """Plot corrected v0.2 10-PSF grid (`PSFs_v02.pdf`) and physical SRFs (`SRFs_v02.pdf`)."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. PSFs_v02.pdf
    fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.4))
    for idx, psf_name in enumerate(ALL_10_PSFS):
        ax = axes[idx // 5, idx % 5]
        kernel = make_psf(psf_name, sigma=3.4, kernel_radius=7, legacy_v1=False)
        im = ax.imshow(kernel, cmap="viridis")
        ax.set_title(PSF_DISPLAY_PLAIN[psf_name], fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(figures_dir / "PSFs_v02.pdf", bbox_inches="tight")
    plt.close(fig)

    # 2. SRFs_v02.pdf
    dc_wl = resolve_scene_wavelengths(191, scene_name="dc_mall")
    assert dc_wl is not None
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.8))
    sensor_titles = {
        3: "IKONOS 3-Band RGB (421-729 nm)",
        4: "IKONOS 4-Band RGB+NIR (421-893 nm)",
        8: "WorldView-2 8-Band VNIR (396-1043 nm)",
        16: "WorldView-3 16-Band VNIR+SWIR (397-2373 nm)",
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
            ax.plot(dc_wl, srf[b], linewidth=1.5)
        ax.axvspan(430.0, 860.0, color="#9ecae1", alpha=0.22, label="Pavia U/C (430-860 nm)")
        ax.axvline(447.2, color="#de2d26", linestyle="--", linewidth=1.1, label="Botswana min (447 nm)")
        ax.set_title(sensor_titles[c], fontsize=10, fontweight="bold")
        ax.set_xlabel("Wavelength (nm)")
        ax.set_ylabel("Normalized Response")
        ax.grid(True, alpha=0.25)
        if c == 3:
            ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(figures_dir / "SRFs_v02.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_three_panel_robustness(
    rows: Sequence[Dict[str, Any]],
    *,
    metric: str,
    ylabel: str,
    output_pdf_path: Path,
) -> None:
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

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))

    # Panel (a): Metric vs PSF
    ax = axes[0]
    xs = np.arange(len(ordered_psfs))
    for m in ALL_6_METHODS:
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
            linewidth=1.7,
            capsize=2.5,
            alpha=0.9,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels([PSF_DISPLAY_PLAIN[p] for p in ordered_psfs], rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title("(a) Across 10 Physical Optical PSFs", fontweight="bold")
    ax.grid(True, alpha=0.28)

    # Panel (b): Metric vs Spatial Downsampling Ratio r
    ax = axes[1]
    xr = np.arange(len(ratios))
    for m in ALL_6_METHODS:
        means, stds = [], []
        for r_val in ratios:
            vals = [
                _as_float(r.get(metric))
                for r in rows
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
            linewidth=1.7,
            capsize=2.5,
            alpha=0.9,
        )
    ax.set_xticks(xr)
    ax.set_xticklabels([f"{rv}x" for rv in ratios])
    ax.set_xlabel("Spatial Downsampling Factor r")
    ax.set_title("(b) Across Spatial Ratio r", fontweight="bold")
    ax.grid(True, alpha=0.28)

    # Panel (c): Metric vs MSI Band Count c
    ax = axes[2]
    xc = np.arange(len(bands_list))
    for m in ALL_6_METHODS:
        means, stds = [], []
        for c_val in bands_list:
            vals = [
                _as_float(r.get(metric))
                for r in rows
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
            linewidth=1.7,
            capsize=2.5,
            alpha=0.9,
        )
    ax.set_xticks(xc)
    ax.set_xticklabels([str(cv) for cv in bands_list])
    ax.set_xlabel("MSI Band Count c")
    ax.set_title("(c) Across MSI Band Count c", fontweight="bold")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8.5, loc="best")

    fig.tight_layout()
    output_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_pdf_path, bbox_inches="tight")
    plt.close(fig)


def plot_matched_vs_mismatched_psf(
    main_rows: Sequence[Dict[str, Any]],
    diag_rows: Sequence[Dict[str, Any]],
    output_pdf_path: Path,
) -> None:
    if not diag_rows:
        return

    anchor_main = [
        r
        for r in main_rows
        if r.get("scene_name") in {"dc_mall", "pavia_university"}
        and int(float(r.get("downsampling_ratio", 0))) == 8
        and int(float(r.get("msi_band_count", 0))) == 4
        and r.get("method_name") in set(PSF_DEPENDENT_METHODS)
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    xs = np.arange(len(ALL_10_PSFS))

    for ax, (metric, ylabel, title) in zip(
        axes,
        [
            ("PSNR", "PSNR (dB, higher is better)", "(a) PSNR: Matched System PSF vs. Optics-Only PSF"),
            ("SAM", "SAM (deg, lower is better)", "(b) SAM: Matched System PSF vs. Optics-Only PSF"),
        ],
    ):
        for m in ("MIAE", "SSSR", "SDP", "C2FF"):
            st = METHOD_STYLE[m]
            sys_vals, opt_vals = [], []
            for p in ALL_10_PSFS:
                vs = [
                    _as_float(r.get(metric))
                    for r in anchor_main
                    if r.get("method_name") == m and r.get("psf_name") == p
                ]
                vo = [
                    _as_float(r.get(metric))
                    for r in diag_rows
                    if r.get("method_name") == m and r.get("psf_name") == p
                ]
                vs = [v for v in vs if np.isfinite(v)]
                vo = [v for v in vo if np.isfinite(v)]
                sys_vals.append(float(np.mean(vs)) if vs else np.nan)
                opt_vals.append(float(np.mean(vo)) if vo else np.nan)

            ax.plot(
                xs,
                sys_vals,
                color=st["color"],
                marker=st["marker"],
                linestyle="-",
                linewidth=1.8,
                label=f"{m} (System K=P*B_r)",
            )
            ax.plot(
                xs,
                opt_vals,
                color=st["color"],
                marker=st["marker"],
                linestyle="--",
                linewidth=1.3,
                alpha=0.75,
                label=f"{m} (Optics P only)",
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([PSF_DISPLAY_PLAIN[p] for p in ALL_10_PSFS], rotation=35, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold", fontsize=10)
        ax.grid(True, alpha=0.28)
    axes[1].legend(fontsize=7.5, ncol=2, loc="best")
    fig.tight_layout()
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
) -> Dict[str, Any]:
    """End-to-end offline CPU scoring, table generation, and PDF plotting."""
    hb_root = drive_root / "HyperBench_v0.2"
    results_dir = hb_root / "results"
    scored_dir = results_dir / "scored_csv"
    tables_dir = results_dir / "tables"
    figures_dir = hb_root / "figures"

    jobs = build_all_phase1_jobs(drive_root=drive_root, include_diag_suite=False)
    main_rows: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []

    for job in jobs:
        suite = job["suite_name"]
        out_csv = scored_dir / suite / f"{job['scene_name']}__{job['method_name']}.csv"
        rows = score_one_job(
            job,
            out_csv,
            include_legacy_v1_metrics=True,
            include_tgrs_split_metrics=(suite == "main_v02"),
            force_rescore=force_rescore,
        )
        if suite == "main_v02":
            main_rows.extend(rows)
        else:
            diag_rows.extend(rows)

    write_consolidated_csv(main_rows, results_dir / "hyperbench_v02_main_all_runs.csv")
    if diag_rows:
        write_consolidated_csv(diag_rows, results_dir / "hyperbench_v02_diag_optics_mismatch_runs.csv")
    write_tgrs_phase2_summary(
        main_rows,
        results_dir / "tgrs_phase2_unsupervised_5scenes_test_split_summary.csv",
    )

    # Always generate PSFs_v02.pdf and SRFs_v02.pdf
    plot_psfs_and_srfs_v02(figures_dir)

    if main_rows:
        all_5_scenes = list(SCENES_REGISTRY.keys())
        v1_4_scenes = [
            s for s, m in SCENES_REGISTRY.items() if m["in_v1_4scene_subset"]
        ]

        generate_psf_latex_table(
            main_rows,
            metric="PSNR",
            higher_is_better=True,
            methods=["MIAE", "C2FF", "SDP", "SSSR", "SpectraLift", "SpectraMorph"],
            scenes_filter=all_5_scenes,
            caption="Mean PSNR (dB; higher is better) per (method, PSF) across all five scenes and valid physical operating points in HyperBench v0.2.",
            label="tab:psf-psnr-v02",
            output_tex_path=tables_dir / "table_psf_psnr_5scenes.tex",
            output_csv_path=tables_dir / "table_psf_psnr_5scenes.csv",
        )
        generate_psf_latex_table(
            main_rows,
            metric="SAM",
            higher_is_better=False,
            methods=["MIAE", "C2FF", "SDP", "SSSR", "SpectraLift", "SpectraMorph"],
            scenes_filter=all_5_scenes,
            caption="Mean SAM (degrees; lower is better) per (method, PSF) across all five scenes and valid physical operating points in HyperBench v0.2.",
            label="tab:psf-sam-v02",
            output_tex_path=tables_dir / "table_psf_sam_5scenes.tex",
            output_csv_path=tables_dir / "table_psf_sam_5scenes.csv",
        )
        generate_psf_latex_table(
            main_rows,
            metric="PSNR",
            higher_is_better=True,
            methods=["MIAE", "C2FF", "SDP", "SSSR", "SpectraLift", "SpectraMorph"],
            scenes_filter=v1_4_scenes,
            caption="Mean PSNR (dB) per (method, PSF) on the four-scene subset (DC Mall, Pavia U, Pavia C, Botswana).",
            label="tab:psf-psnr-4scenes",
            output_tex_path=tables_dir / "table_psf_psnr_4scenes_v1subset.tex",
            output_csv_path=tables_dir / "table_psf_psnr_4scenes_v1subset.csv",
        )
        generate_psf_latex_table(
            main_rows,
            metric="SAM",
            higher_is_better=False,
            methods=["MIAE", "C2FF", "SDP", "SSSR", "SpectraLift", "SpectraMorph"],
            scenes_filter=v1_4_scenes,
            caption="Mean SAM (degrees) per (method, PSF) on the four-scene subset (DC Mall, Pavia U, Pavia C, Botswana).",
            label="tab:psf-sam-4scenes",
            output_tex_path=tables_dir / "table_psf_sam_4scenes_v1subset.tex",
            output_csv_path=tables_dir / "table_psf_sam_4scenes_v1subset.csv",
        )

        plot_three_panel_robustness(
            main_rows,
            metric="PSNR",
            ylabel="PSNR (dB)",
            output_pdf_path=figures_dir / "fig_robustness_psnr_v02.pdf",
        )
        plot_three_panel_robustness(
            main_rows,
            metric="SAM",
            ylabel="SAM (degrees)",
            output_pdf_path=figures_dir / "fig_robustness_sam_v02.pdf",
        )
        generate_efficiency_table(
            main_rows,
            output_tex_path=tables_dir / "table_efficiency_summary.tex",
            output_csv_path=tables_dir / "table_efficiency_summary.csv",
        )
        generate_igarss_tables(main_rows, tables_dir)
        write_v1_vs_v2_bridge_summary(main_rows, results_dir / "v1_vs_v2_metric_bridge_summary.csv")

    if main_rows and diag_rows:
        generate_matched_vs_mismatched_table(
            main_rows,
            diag_rows,
            output_tex_path=tables_dir / "table_matched_vs_mismatched_psf_ablation.tex",
            output_csv_path=tables_dir / "table_matched_vs_mismatched_psf_ablation.csv",
        )
        plot_matched_vs_mismatched_psf(
            main_rows,
            diag_rows,
            output_pdf_path=figures_dir / "fig_matched_vs_mismatched_psf_v02.pdf",
        )

    return {
        "scored_main_rows": len(main_rows),
        "scored_diag_rows": len(diag_rows),
        "expected_main_rows": 1740,
        "expected_diag_rows": 0,
        "results_dir": str(results_dir),
        "tables_dir": str(tables_dir),
        "figures_dir": str(figures_dir),
    }


__all__ = [
    "generate_igarss_tables",
    "plot_matched_vs_mismatched_psf",
    "plot_psfs_and_srfs_v02",
    "plot_three_panel_robustness",
    "run_full_cpu_scoring_and_plotting",
    "score_one_job",
    "write_v1_vs_v2_bridge_summary",
]
