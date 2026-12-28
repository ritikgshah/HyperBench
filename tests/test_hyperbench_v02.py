# Author: Ritik Shah

"""Comprehensive unit test suite for HyperBench v0.2 (designed to run on Colab CPU)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.io as sio

from hyperbench import (
    AVAILABLE_PSFS,
    BenchmarkConfig,
    BenchmarkResults,
    CallableAdapter,
    DegradationSpec,
    PipelineAdapter,
    UnsupportedSRFError,
    build_detector_box_kernel,
    build_system_psf,
    check_srf_wavelength_coverage,
    compute_ergas,
    compute_psnr,
    compute_rmse,
    compute_sam,
    compute_ssim,
    compute_uiqi,
    crop_scene_to_multiple,
    evaluate_metrics,
    load_benchmark_config,
    make_psf,
    prepare_benchmark_cache,
    resolve_scene_wavelengths,
    run_benchmark,
    score_saved_predictions,
    spatial_degradation,
)
from hyperbench.degradations.srf import get_srf_band_specs


# ---------------------------------------------------------------------------
# 1. PSF Physics & Invariants (All 10 Named PSFs)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("psf_name", sorted(AVAILABLE_PSFS.keys()))
def test_all_ten_psfs_are_non_negative_and_unit_sum(psf_name: str):
    psf = make_psf(psf_name, sigma=3.4, kernel_radius=7)
    assert psf.shape == (15, 15)
    assert psf.dtype == np.float32
    assert np.all(np.isfinite(psf))
    assert float(psf.min()) >= 0.0, f"{psf_name} produced negative intensity values"
    assert math.isclose(float(psf.sum()), 1.0, rel_tol=1e-5, abs_tol=1e-5)


def test_airy_psf_uses_j1_diffraction_not_kv_volcano():
    psf = make_psf("airy", sigma=3.4, kernel_radius=7)
    center = psf[7, 7]
    neighbor = psf[7, 8]
    # True Airy disk peaks at r=0; v0.1 kv(1, z) bug had neighbor ~9.7x brighter than center
    assert center > neighbor
    assert center == float(psf.max())


def test_gabor_psf_does_not_alias_to_plain_gaussian():
    gabor = make_psf("gabor", sigma=3.4, kernel_radius=7)
    gauss = make_psf("gaussian", sigma=3.4, kernel_radius=7)
    # Gabor must be anisotropic / oscillatory rather than an axis-aligned Gaussian
    assert not np.allclose(gabor, gabor.T) or not np.allclose(gabor, gauss, atol=1e-3)


def test_lorentzian2_matches_true_squared_lorentzian():
    psf = make_psf("lorentzian2", sigma=3.0, kernel_radius=4)
    coords = np.arange(-4, 5, dtype=np.float64)
    x, y = np.meshgrid(coords, coords)
    r = np.sqrt(x**2 + y**2)
    expected = 1.0 / ((1.0 + (r / 3.0) ** 2) ** 2)
    expected = (expected / expected.sum()).astype(np.float32)
    np.testing.assert_allclose(psf, expected, rtol=1e-5, atol=1e-6)


def test_hermite_psf_has_bright_center_and_nodal_oscillation():
    psf = make_psf("hermite", sigma=2.5, kernel_radius=7)
    center = float(psf[7, 7])
    assert center > 0.0
    # Along the x-axis from center outward, intensity dips into a nodal trough then rises
    profile = psf[7, 7:]
    assert profile[2] < profile[0]
    assert float(profile[3:].max()) > float(profile[2])


def test_kolmogorov_psf_is_radially_symmetric_and_peaked_at_center():
    psf = make_psf("kolmogorov", sigma=2.5, kernel_radius=7)
    np.testing.assert_allclose(psf, psf.T, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(psf, psf[::-1, :], rtol=1e-5, atol=1e-6)
    assert float(psf[7, 7]) == float(psf.max())


@pytest.mark.parametrize("ratio", [1, 3, 4, 8, 16])
def test_detector_box_and_system_psf_symmetry(ratio: int):
    box = build_detector_box_kernel(ratio)
    assert box.shape[0] % 2 == 1 and box.shape[1] % 2 == 1
    np.testing.assert_allclose(box, box[::-1, ::-1], rtol=1e-6, atol=1e-6)
    assert math.isclose(float(box.sum()), 1.0, rel_tol=1e-5)

    optics = make_psf("gaussian", sigma=2.0, kernel_radius=5)
    sys_psf = build_system_psf(optics, ratio)
    assert math.isclose(float(sys_psf.sum()), 1.0, rel_tol=1e-5)
    assert float(sys_psf.min()) >= 0.0


# ---------------------------------------------------------------------------
# 2. Spatial Forward Model & Symmetric Padding
# ---------------------------------------------------------------------------
def test_spatial_degradation_preserves_constant_scene_without_border_darkening():
    const_scene = np.full((64, 64, 8), 0.75, dtype=np.float32)
    optics = make_psf("gaussian", sigma=3.4, kernel_radius=7)
    lr = spatial_degradation(
        const_scene,
        optics,
        downsample_ratio=4,
        snr_db=float("inf"),
        normalize=False,
        downsample_mode="system",
    )
    assert lr.shape == (16, 16, 8)
    # Zero-padding in v0.1 darkened edges by >30%; symmetric padding preserves 0.75 everywhere
    np.testing.assert_allclose(lr, 0.75, rtol=1e-4, atol=1e-4)


def test_crop_scene_to_multiple():
    raw = np.ones((1280, 307, 10), dtype=np.float32)
    cropped = crop_scene_to_multiple(raw, 32)
    assert cropped.shape == (1280, 288, 10)


# ---------------------------------------------------------------------------
# 3. Physical Scene Wavelengths & 80% SRF Coverage Rule
# ---------------------------------------------------------------------------
def test_scene_wavelength_registry_and_srf_coverage_rules():
    dc_wl = resolve_scene_wavelengths(191, scene_name="DC_data")
    ksc_wl = resolve_scene_wavelengths(176, scene_name="KSC")
    pavia_wl = resolve_scene_wavelengths(103, scene_name="PaviaU")
    bots_wl = resolve_scene_wavelengths(145, scene_name="Botswana")

    assert dc_wl is not None and dc_wl.shape == (191,)
    assert ksc_wl is not None and ksc_wl.shape == (176,)
    assert pavia_wl is not None and pavia_wl.shape == (103,)
    assert bots_wl is not None and bots_wl.shape == (145,)

    # DC Mall & KSC cover all four operational MSI sensors (c = 3, 4, 8, 16)
    for c in (3, 4, 8, 16):
        specs = get_srf_band_specs(c)
        check_srf_wavelength_coverage(dc_wl, specs)
        check_srf_wavelength_coverage(ksc_wl, specs)

    # Pavia U (430-860 nm VNIR) covers c=3, 4 but rejects WV-2 (c=8) and WV-3 SWIR (c=16)
    for c in (3, 4):
        check_srf_wavelength_coverage(pavia_wl, get_srf_band_specs(c))
    for c in (8, 16):
        with pytest.raises(UnsupportedSRFError):
            check_srf_wavelength_coverage(pavia_wl, get_srf_band_specs(c))

    # Botswana (>= 447 nm) covers c=3, 4 but rejects WV-2/3 Coastal Blue (c=8, 16)
    for c in (3, 4):
        check_srf_wavelength_coverage(bots_wl, get_srf_band_specs(c))
    for c in (8, 16):
        with pytest.raises(UnsupportedSRFError):
            check_srf_wavelength_coverage(bots_wl, get_srf_band_specs(c))


def test_hydice_dc_mall_prism_wavelengths_match_calibration_landmarks():
    """Verify DC Mall uses exact nonlinear HYDICE prism dispersion, not a linear ramp."""
    from hyperbench.degradations.srf import build_gaussian_srf

    dc_wl = resolve_scene_wavelengths(191, scene_name="dc_mall")
    assert dc_wl is not None and dc_wl.shape == (191,)
    assert np.all(np.diff(dc_wl) > 0.0)

    # Purdue MultiSpec HYDICE calibration landmarks (0-based indices into 191-band cube)
    assert float(dc_wl[0]) == pytest.approx(401.288, abs=1e-2)
    assert float(dc_wl[21]) == pytest.approx(480.298, abs=1e-2)    # IKONOS Blue
    assert float(dc_wl[35]) == pytest.approx(553.547, abs=1e-2)    # IKONOS Green
    assert float(dc_wl[50]) == pytest.approx(666.745, abs=1e-2)    # IKONOS Red
    assert float(dc_wl[63]) == pytest.approx(806.177, abs=1e-2)    # IKONOS NIR
    assert float(dc_wl[101]) == pytest.approx(1350.55, abs=5e-2)   # before 1.4 um gap
    assert float(dc_wl[102]) == pytest.approx(1421.14, abs=5e-2)   # after 1.4 um gap
    assert float(dc_wl[132]) == pytest.approx(1802.93, abs=5e-2)   # before 1.9 um gap
    assert float(dc_wl[133]) == pytest.approx(1937.15, abs=5e-2)   # after 1.9 um gap
    assert float(dc_wl[-1]) == pytest.approx(2473.16, abs=5e-2)

    # Under physical prism wavelengths, IKONOS c=4 Blue/Green/Red/NIR must peak near bands 21, 35, 50, 63
    srf4, _ = build_gaussian_srf(
        num_hsi_bands=191,
        band_specs=get_srf_band_specs(4),
        scene_name="dc_mall",
        wavelength_mode="physical",
    )
    peaks = np.argmax(srf4, axis=1)
    assert abs(int(peaks[0]) - 21) <= 1
    assert abs(int(peaks[1]) - 35) <= 1
    assert abs(int(peaks[2]) - 50) <= 1
    assert abs(int(peaks[3]) - 63) <= 1


def test_c2ff_partition_srf_band_groups_handles_float32_underflow():
    """Verify C2FF assigns float32-underflowed SWIR bands to the nearest MSI band, not Blue (0)."""
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    examples_dir = str(repo_root / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)

    from baselines.c2ff_hyperbench_pipeline import partition_srf_band_groups
    from hyperbench.degradations.srf import build_gaussian_srf

    for scene_name, n_bands in (("dc_mall", 191), ("ksc", 176), ("botswana", 145)):
        # IKONOS c=4: SWIR bands > 1350 nm underflow to exact 0.0 in float32 and must route to NIR (idx 3)
        srf4, _ = build_gaussian_srf(
            num_hsi_bands=n_bands,
            band_specs=get_srf_band_specs(4),
            scene_name=scene_name,
            wavelength_mode="physical",
        )
        groups4 = partition_srf_band_groups(srf4, ms_band=4, hs_band=n_bands)
        assert sum(len(g) for g in groups4) == n_bands
        assert (n_bands - 1) in groups4[3]
        assert (n_bands - 1) not in groups4[0]
        assert len(groups4[0]) < 35, f"{scene_name} Blue group unexpectedly captured SWIR bands: {len(groups4[0])}"

        # IKONOS c=3: SWIR bands must route to Red (idx 2), not Blue (idx 0)
        srf3, _ = build_gaussian_srf(
            num_hsi_bands=n_bands,
            band_specs=get_srf_band_specs(3),
            scene_name=scene_name,
            wavelength_mode="physical",
        )
        groups3 = partition_srf_band_groups(srf3, ms_band=3, hs_band=n_bands)
        assert sum(len(g) for g in groups3) == n_bands
        assert (n_bands - 1) in groups3[2]
        assert (n_bands - 1) not in groups3[0]

    # WV-3 c=16 on DC Mall: 1.94 um inter-SWIR gap must route to SWIR-4/SWIR-5 (idx 11/12), not Coastal Blue (0)
    srf16, _ = build_gaussian_srf(
        num_hsi_bands=191,
        band_specs=get_srf_band_specs(16),
        scene_name="dc_mall",
        wavelength_mode="physical",
    )
    groups16 = partition_srf_band_groups(srf16, ms_band=16, hs_band=191)
    assert sum(len(g) for g in groups16) == 191
    assert 133 not in groups16[0]
    assert (133 in groups16[11]) or (133 in groups16[12])


# ---------------------------------------------------------------------------
# 4. Vectorized Float Metrics Fixes
# ---------------------------------------------------------------------------
def test_float_metrics_exact_match_and_sub_uint8_sensitivity():
    rng = np.random.default_rng(0)
    ref = rng.uniform(0.1, 0.9, size=(32, 32, 12)).astype(np.float32)
    # Include an all-zero background pixel to verify SAM zero-norm masking
    ref[0, 0, :] = 0.0

    assert compute_rmse(ref, ref) == 0.0
    assert math.isinf(compute_psnr(ref, ref))
    assert math.isclose(compute_ssim(ref, ref), 1.0, abs_tol=1e-6)
    assert math.isclose(compute_uiqi(ref, ref), 1.0, abs_tol=1e-6)
    assert compute_ergas(ref, ref, downsample_ratio=8) == 0.0
    assert compute_sam(ref, ref) == 0.0

    # Tiny perturbation smaller than 1/255 must still register finite PSNR (v0.1 uint8 truncated to inf!)
    pred = (ref + 1e-4).astype(np.float32)
    psnr_v2 = compute_psnr(ref, pred)
    assert 79.0 < psnr_v2 < 81.0


def test_ergas_scales_inversely_with_actual_downsample_ratio():
    rng = np.random.default_rng(7)
    ref = rng.uniform(0.2, 0.8, size=(32, 32, 10)).astype(np.float32)
    pred = (ref + 0.02).astype(np.float32)

    e4 = compute_ergas(ref, pred, downsample_ratio=4)
    e8 = compute_ergas(ref, pred, downsample_ratio=8)
    e16 = compute_ergas(ref, pred, downsample_ratio=16)

    assert math.isclose(e8, 0.5 * e4, rel_tol=1e-6)
    assert math.isclose(e16, 0.25 * e4, rel_tol=1e-6)

    m8 = evaluate_metrics(ref, pred, downsample_ratio=8)
    assert math.isclose(m8["ERGAS"], e8, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# 5. Adapter Shape Policies ('pad' and 'crop'), CSV Writer, JSON Config & Split Runner
# ---------------------------------------------------------------------------
def _dummy_upsample_fn(lr_hsi: np.ndarray, hr_msi: np.ndarray, **_kwargs) -> np.ndarray:
    """Simple nearest-neighbor upsampler returning (H_hr, W_hr, C_hsi)."""
    hr_h, hr_w, _ = hr_msi.shape
    lr_h, lr_w, c_hsi = lr_hsi.shape
    yy = np.clip((np.arange(hr_h) * lr_h) // hr_h, 0, lr_h - 1)
    xx = np.clip((np.arange(hr_w) * lr_w) // hr_w, 0, lr_w - 1)
    return lr_hsi[yy[:, None], xx[None, :], :].astype(np.float32)


def test_shape_policy_pad_and_crop_succeed_end_to_end(tmp_path: Path):
    # Odd shape (36, 30, 12) with r=4 -> LR is (9, 7, 12) under crop_scene_multiple=1,
    # while adapter requires hr_multiple=16, lr_multiple=4!
    rng = np.random.default_rng(123)
    cube = rng.uniform(0.1, 0.9, size=(36, 36, 12)).astype(np.float32)
    mat_path = tmp_path / "toy_scene.mat"
    sio.savemat(mat_path, {"cube": cube})

    for policy in ("pad", "crop"):
        csv_out = tmp_path / f"res_{policy}.csv"
        cfg = BenchmarkConfig(
            scene_path=mat_path,
            scene_key="cube",
            psf_names=["gaussian"],
            degradation_specs=[DegradationSpec(downsample_ratio=4, msi_band_count=4, spatial_snr_db=35.0)],
            crop_scene_multiple=1,
            output_csv_path=csv_out,
            overwrite_csv_on_start=True,
            fail_fast=True,
        )
        adapter = CallableAdapter(
            fn=_dummy_upsample_fn,
            name=f"test_{policy}",
            shape_policy=policy,
            hr_multiple=16,
            lr_multiple=4,
        )
        res = run_benchmark(adapter, cfg)
        assert len(res.rows) == 1
        assert res.rows[0]["status"] == "success"
        assert np.isfinite(res.rows[0]["PSNR"])
        if policy == "crop":
            assert res.rows[0]["gt_shape"] == (32, 32, 12)
        else:
            assert res.rows[0]["gt_shape"] == (36, 36, 12)


def test_csv_writer_aligns_columns_across_failed_and_succeeded_rows(tmp_path: Path):
    csv_path = tmp_path / "mixed.csv"
    res = BenchmarkResults()

    # Row 1 fails (no RMSE/PSNR/flops keys)
    res.append_row_to_csv(
        csv_path,
        {
            "case_id": "case_00000",
            "scene_name": "DC",
            "method_name": "Demo",
            "status": "failed",
            "error": "RuntimeError: boom",
            "runtime_seconds": 0.12,
        },
    )
    # Row 2 succeeds (brings metric and complexity columns)
    res.append_row_to_csv(
        csv_path,
        {
            "case_id": "case_00001",
            "scene_name": "DC",
            "method_name": "Demo",
            "flops": 12345,
            "RMSE": 0.015,
            "PSNR": 36.4,
            "SAM": 2.1,
            "status": "success",
            "error": "",
            "runtime_seconds": 1.45,
        },
    )

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == 2
    assert rows[0]["case_id"] == "case_00000"
    assert rows[0]["status"] == "failed"
    assert rows[0]["PSNR"] == ""
    assert rows[1]["case_id"] == "case_00001"
    assert rows[1]["status"] == "success"
    assert float(rows[1]["PSNR"]) == pytest.approx(36.4)


def test_json_sweep_config_coerces_string_ratio_keys(tmp_path: Path):
    mat_path = tmp_path / "toy.mat"
    sio.savemat(mat_path, {"cube": np.ones((64, 64, 12), dtype=np.float32)})

    json_cfg = {
        "scene_path": str(mat_path),
        "scene_key": "cube",
        "psf_names": ["gaussian", "airy"],
        "msi_band_counts": [3, 4],
        "downsample_ratio_to_spatial_snr_db": {"4": 35.0, "8": 30.0},
        "spectral_snr_dbs": [40.0],
    }
    cfg_file = tmp_path / "sweep.json"
    cfg_file.write_text(json.dumps(json_cfg), encoding="utf-8")

    loaded = load_benchmark_config(cfg_file)
    assert loaded.downsample_ratio_to_spatial_snr_db == {4: 35.0, 8: 30.0}


def test_cloud_cpu_prepare_gpu_reconstruct_cpu_score_split(tmp_path: Path):
    rng = np.random.default_rng(99)
    cube = rng.uniform(0.1, 0.9, size=(64, 64, 16)).astype(np.float32)
    mat_path = tmp_path / "scene.mat"
    sio.savemat(mat_path, {"cube": cube})

    cache_dir = tmp_path / "cache"
    pred_dir = tmp_path / "preds"
    timing_csv = tmp_path / "timing.csv"
    scored_csv = tmp_path / "scored.csv"

    base_cfg = BenchmarkConfig(
        scene_path=mat_path,
        scene_key="cube",
        psf_names=["gaussian", "delta"],
        degradation_specs=[
            DegradationSpec(downsample_ratio=4, msi_band_count=4, spatial_snr_db=35.0),
            DegradationSpec(downsample_ratio=8, msi_band_count=4, spatial_snr_db=30.0),
        ],
        cache_dir=cache_dir,
        save_predictions_dir=pred_dir,
        compute_metrics=False,
        output_csv_path=timing_csv,
        overwrite_csv_on_start=True,
        fail_fast=True,
    )

    # Stage 1: CPU cache preparation
    prepare_benchmark_cache(base_cfg, cache_dir=cache_dir)
    assert (cache_dir / "gt_hsi.npz").exists()
    assert (cache_dir / "manifest.json").exists()

    # Stage 2: Reconstruction only (compute_metrics=False)
    class DummyPipeline:
        def run_pipeline(self, HR_MSI, LR_HSI, srf, psf=None, metadata=None):
            pred = _dummy_upsample_fn(LR_HSI, HR_MSI)
            return pred, {"training_time_sec": 0.01, "inference_time_sec": 0.002, "flops": 1000}

    adapter = PipelineAdapter(
        pipeline=DummyPipeline(),
        name="Dummy",
        add_batch_dim=False,
    )
    started_events = []
    finished_events = []
    gpu_res = run_benchmark(
        adapter,
        base_cfg,
        case_start_callback=started_events.append,
        case_callback=finished_events.append,
    )
    assert len(gpu_res.rows) == 4
    assert len(started_events) == 4
    assert len(finished_events) == 4
    assert started_events[0]["case_id"] == "case_00000"
    assert finished_events[0]["status"] == "success"
    assert "PSNR" not in gpu_res.rows[0]

    # Stage 3: Offline CPU metric scoring (including v1 legacy bridge columns)
    scored = score_saved_predictions(
        base_cfg,
        predictions_dir=pred_dir,
        output_csv_path=scored_csv,
        timing_csv_path=timing_csv,
        include_legacy_v1_metrics=True,
    )
    assert len(scored.rows) == 4
    assert np.isfinite(scored.rows[0]["PSNR"])
    assert np.isfinite(scored.rows[0]["V1_PSNR"])
    assert float(scored.rows[0]["training_time_sec"]) == pytest.approx(0.01)


# ---------------------------------------------------------------------------
# 6. End-to-End Smoke Tests for All 6 Benchmark Method Pipelines (Colab CPU/GPU)
# ---------------------------------------------------------------------------
def _make_fast_method_kwargs(method_name: str) -> dict:
    if method_name == "SpectraLift":
        return {"num_epochs": 2, "sin_hidden_size": 16}
    if method_name == "SpectraMorph":
        return {"epochs": 2, "hidden_size": 32, "num_endmembers": 4}
    if method_name == "MIAE":
        return {"max_iter": 2, "edm_num": 6, "stage": 2, "blind_max_iter": 5}
    if method_name == "C2FF":
        return {"niter1": 3, "niter_decay1": 2, "niter2_SPe": 1, "niter_decay2_SPe": 1}
    if method_name == "SDP":
        return {
            "sdm_epochs": 3,
            "sdm_batch_size": 8,
            "sdm_layers": 2,
            "sdm_hidden": 32,
            "timesteps": 2,
            "inner_K": 1,
            "blind_max_iter": 5,
        }
    if method_name == "SSSR":
        return {"epochs": 2, "batch_size": 16}
    raise ValueError(method_name)


def test_official_method_fidelity_contracts():
    """Verify official repo/paper fidelity fixes for C2FF, SpectraLift, and SpectraMorph."""
    import sys
    import torch

    repo_root = Path(__file__).resolve().parents[1]
    examples_dir = str(repo_root / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)

    from SpectraLift.spectralift_hyperbench_pipeline import (
        WHISPERS_DAMPED_PERIODS,
        compute_learning_rate,
        resolve_spectralift_hyperparams,
    )
    from SpectraMorph.spectramorph_hyperbench_pipeline import resolve_spectramorph_lrs
    from baselines.c2ff_hyperbench_pipeline import (
        RefinementNet,
        SpectralSRWrapper,
        partition_srf_band_groups,
    )

    # 1. C2FF SRF-guided group-by-group SDG (including non-monotonic argmax & empty MS group)
    srf_np = np.zeros((4, 7), dtype=np.float32)
    # Band 0 & 5 -> MS 0; Band 1, 2, 6 -> MS 2; Band 3, 4 -> MS 3; MS 1 wins 0 HS bands!
    srf_np[0, [0, 5]] = 0.5
    srf_np[2, [1, 2, 6]] = 1.0 / 3.0
    srf_np[3, [3, 4]] = 0.5
    groups = partition_srf_band_groups(srf_np, ms_band=4, hs_band=7)
    assert [len(g) for g in groups] == [2, 0, 3, 2]
    assert sum(len(g) for g in groups) == 7

    wrapper = SpectralSRWrapper(groups, RefinementNet(7, 7, block_num=1), hs_band=7)
    assert len(wrapper.subnets) == 3
    x_msi = torch.rand(1, 4, 8, 8)
    y_hsi = wrapper(x_msi)
    assert y_hsi.shape == (1, 7, 8, 8)

    # 2. SpectraLift WHISPERS 2025 damped [500, 500, 500, 1000] cosine schedule & non-spiking end
    hp_pavia = resolve_spectralift_hyperparams(
        lr_schedule="paper_auto",
        initial_lr="paper_auto",
        max_lr="paper_auto",
        final_lr="paper_auto",
        min_lr="paper_auto",
        num_restarts=2,
        restart_periods=None,
        damped_restarts="paper_auto",
        metadata={"scene_name": "pavia_university"},
        num_hsi_bands=103,
        msi_band_count=4,
        downsample_ratio=8,
    )
    assert hp_pavia["lr_schedule"] == "cosine_restart"
    assert hp_pavia["max_lr"] == pytest.approx(2e-2)
    assert hp_pavia["min_lr"] == pytest.approx(1e-5)
    assert hp_pavia["restart_periods"] == WHISPERS_DAMPED_PERIODS
    assert hp_pavia["damped_restarts"] is True

    lr_0 = compute_learning_rate(
        0,
        2500,
        lr_schedule="cosine_restart",
        init_lr=1e-3,
        max_lr=2e-2,
        final_lr=1e-6,
        min_lr=1e-5,
        num_restarts=4,
        restart_periods=WHISPERS_DAMPED_PERIODS,
        damped_restarts=True,
    )
    lr_500 = compute_learning_rate(
        500,
        2500,
        lr_schedule="cosine_restart",
        init_lr=1e-3,
        max_lr=2e-2,
        final_lr=1e-6,
        min_lr=1e-5,
        num_restarts=4,
        restart_periods=WHISPERS_DAMPED_PERIODS,
        damped_restarts=True,
    )
    lr_1500 = compute_learning_rate(
        1500,
        2500,
        lr_schedule="cosine_restart",
        init_lr=1e-3,
        max_lr=2e-2,
        final_lr=1e-6,
        min_lr=1e-5,
        num_restarts=4,
        restart_periods=WHISPERS_DAMPED_PERIODS,
        damped_restarts=True,
    )
    lr_2499 = compute_learning_rate(
        2499,
        2500,
        lr_schedule="cosine_restart",
        init_lr=1e-3,
        max_lr=2e-2,
        final_lr=1e-6,
        min_lr=1e-5,
        num_restarts=4,
        restart_periods=WHISPERS_DAMPED_PERIODS,
        damped_restarts=True,
    )
    assert lr_0 == pytest.approx(2e-2)
    assert lr_500 == pytest.approx(1e-2)
    assert lr_1500 == pytest.approx(2.5e-3)
    assert lr_2499 == pytest.approx(1e-5)

    # 3. SpectraMorph ICASSP 2026 per-(scene, r, c) learning rates
    assert resolve_spectramorph_lrs(
        init_lr="paper_auto",
        max_lr="paper_auto",
        metadata={"scene_name": "dc_mall"},
        num_hsi_bands=191,
        msi_band_count=4,
        downsample_ratio=4,
    ) == pytest.approx((1e-3, 1e-2))
    assert resolve_spectramorph_lrs(
        init_lr="paper_auto",
        max_lr="paper_auto",
        metadata={"scene_name": "dc_mall"},
        num_hsi_bands=191,
        msi_band_count=4,
        downsample_ratio=8,
    ) == pytest.approx((1e-4, 1e-2))
    assert resolve_spectramorph_lrs(
        init_lr="paper_auto",
        max_lr="paper_auto",
        metadata={"scene_name": "ksc"},
        num_hsi_bands=176,
        msi_band_count=4,
        downsample_ratio=4,
    ) == pytest.approx((1e-4, 1e-2))
    assert resolve_spectramorph_lrs(
        init_lr="paper_auto",
        max_lr="paper_auto",
        metadata={"scene_name": "pavia_university"},
        num_hsi_bands=103,
        msi_band_count=4,
        downsample_ratio=32,
    ) == pytest.approx((1e-4, 5e-3))

    # 4. Strided batched groups=1 + zero-atomic reflect BlurDown in MIAE & SDP matches reference forward & backward
    import torch.nn.functional as F
    from baselines.miae_hyperbench_pipeline import AENet, BlurDown as MIAEBlurDown
    from baselines.sdp_hyperbench_pipeline import BlurDown as SDPBlurDown

    for r_val, kh in ((4, 19), (8, 23), (16, 31)):
        for shared_k in (True, False):
            x_hr = torch.randn(1, 6, 32, 32, requires_grad=True)
            x_sdp = x_hr.detach().clone().requires_grad_(True)
            x_ref = x_hr.detach().clone().requires_grad_(True)
            if shared_k:
                psf_1 = torch.softmax(torch.randn(1, 1, kh, kh).view(1, -1), dim=-1).view(1, 1, kh, kh)
                psf_ref = psf_1.repeat(6, 1, 1, 1)
                psf_in = psf_1
            else:
                psf_ref = torch.softmax(torch.randn(6, 1, kh, kh).view(6, -1), dim=-1).view(6, 1, kh, kh)
                psf_in = psf_ref
            off = r_val // 2
            pad_t = kh // 2
            pad_b = kh - 1 - pad_t
            padded_ref = F.pad(x_ref, (pad_t, pad_b, pad_t, pad_b), mode="reflect")
            y_ref = F.conv2d(padded_ref, psf_ref, stride=1, padding=0, groups=6)[
                :, :, off : off + (32 // r_val) * r_val : r_val, off : off + (32 // r_val) * r_val : r_val
            ]
            y_miae = MIAEBlurDown(32 // r_val, 32 // r_val, r_val, downsample_mode="system", sampling_offset=off)(
                x_hr, psf_in, 6
            )
            y_sdp = SDPBlurDown(32 // r_val, 32 // r_val, r_val, downsample_mode="system", sampling_offset=off)(
                x_sdp, psf_in, 6
            )
            assert torch.allclose(y_miae, y_ref, atol=1e-6, rtol=1e-5)
            assert torch.allclose(y_sdp, y_ref, atol=1e-6, rtol=1e-5)
            y_ref.sum().backward()
            y_miae.sum().backward()
            y_sdp.sum().backward()
            assert x_hr.grad is not None and x_sdp.grad is not None and x_ref.grad is not None
            assert torch.allclose(x_hr.grad, x_ref.grad, atol=1e-6, rtol=1e-5)
            assert torch.allclose(x_sdp.grad, x_ref.grad, atol=1e-6, rtol=1e-5)

    # 5. MIAE AENet.forward_flat matches AENet.forward in both outputs and all parameter gradients
    torch.manual_seed(7)
    ae_conv = AENet(hs_bands=12, ms_bands=4, edm_num=8, stage=3)
    ae_flat = AENet(hs_bands=12, ms_bands=4, edm_num=8, stage=3)
    ae_flat.load_state_dict(ae_conv.state_dict())
    yu_4d = torch.rand(1, 12, 16, 12)
    z_4d = torch.rand(1, 4, 16, 12)
    yu_2d = yu_4d[0].permute(1, 2, 0).contiguous().view(-1, 12)
    z_2d = z_4d[0].permute(1, 2, 0).contiguous().view(-1, 4)
    out_conv = ae_conv(yu_4d, z_4d)
    out_flat = ae_flat.forward_flat(yu_2d, z_2d).transpose(0, 1).contiguous().view(1, 12, 16, 12)
    assert torch.allclose(out_flat, out_conv, atol=1e-6, rtol=1e-5)
    loss_w = torch.randn_like(out_conv)
    (out_conv * loss_w).sum().backward()
    (out_flat * loss_w).sum().backward()
    for (n1, p1), (n2, p2) in zip(ae_conv.named_parameters(), ae_flat.named_parameters()):
        assert n1 == n2 and p1.grad is not None and p2.grad is not None
        assert torch.allclose(p2.grad, p1.grad, atol=1e-5, rtol=1e-4), f"grad mismatch on {n1}"

    # 6. SDP folded timestep MLPSkipNet matches standard MLPSkipNet.forward in both outputs and input gradients
    from baselines.sdp_hyperbench_pipeline import (
        MLPSkipNet,
        SpecDiffusionNet,
        _pack_5layer_args,
        _sdp_folded_5layer_eager,
    )

    torch.manual_seed(11)
    sdm_test = SpecDiffusionNet(bands=12, layers=5, hidden=32, timesteps=20)
    sdm_test.eval()
    for p in sdm_test.parameters():
        p.requires_grad = False
    t_one = torch.tensor([7], dtype=torch.long)
    xt_a = torch.randn(64, 12, requires_grad=True)
    xt_b = xt_a.detach().clone().requires_grad_(True)
    xt_c = xt_a.detach().clone().requires_grad_(True)
    y_std = sdm_test.net(xt_a, t_one)
    folded_w = sdm_test.net.precompute_timestep_weights(t_one)
    y_fold = MLPSkipNet.forward_folded(xt_b, folded_w)
    packed_w = _pack_5layer_args(folded_w)
    assert packed_w is not None
    y_pack = _sdp_folded_5layer_eager(xt_c, *packed_w)
    assert torch.allclose(y_fold, y_std, atol=1e-5, rtol=1e-5)
    assert torch.allclose(y_pack, y_std, atol=1e-5, rtol=1e-5)
    w_loss = torch.randn_like(y_std)
    (y_std * w_loss).sum().backward()
    (y_fold * w_loss).sum().backward()
    (y_pack * w_loss).sum().backward()
    assert xt_a.grad is not None and xt_b.grad is not None and xt_c.grad is not None
    assert torch.allclose(xt_b.grad, xt_a.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(xt_c.grad, xt_a.grad, atol=1e-5, rtol=1e-4)

    # 7. MIAE zero-padding interior patch conv matches full reflect-padded BlurDown interior exactly
    for r_val, kh, hs_b, p_lr in ((4, 19, 3, 9), (8, 23, 2, 7), (16, 31, 1, 5)):
        p_hr = p_lr * r_val
        off = r_val // 2
        pad_t = kh // 2
        n_int = p_lr - 2 * hs_b
        hr_s = off + hs_b * r_val - pad_t
        hr_e = hr_s + (n_int - 1) * r_val + kh
        x_p = torch.randn(2, 4, p_hr, p_hr)
        psf_1 = torch.softmax(torch.randn(1, 1, kh, kh).view(1, -1), dim=-1).view(1, 1, kh, kh)
        y_full = MIAEBlurDown(p_lr, p_lr, r_val, downsample_mode="system", sampling_offset=off)(x_p, psf_1, 4)
        y_full_int = y_full[:, :, hs_b:-hs_b, hs_b:-hs_b]
        x_sub = x_p[:, :, hr_s:hr_e, hr_s:hr_e].contiguous().view(8, 1, hr_e - hr_s, hr_e - hr_s)
        y_fast_int = F.conv2d(x_sub, psf_1, stride=(r_val, r_val), padding=0, groups=1).view(2, 4, n_int, n_int)
        assert torch.allclose(y_fast_int, y_full_int, atol=1e-6, rtol=1e-5)

    # 8. Method-shard planner builds 6 clean method shards (1 method per shard, 290 cases each = 1,740 total)
    from baselines.study_protocol import (
        PSF_BLIND_SHARD_ORDER,
        build_all_phase1_jobs,
        build_psf_blind_jobs,
        plan_method_shards,
    )

    jobs = build_all_phase1_jobs(drive_root="/tmp/hb_check")
    assert len(jobs) == 30
    assert all(j["suite_name"] == "main_v02" for j in jobs)
    m_shards = plan_method_shards(jobs)
    assert len(m_shards) == 6
    assert sum(s["total_expected_cases"] for s in m_shards) == 1740
    for s in m_shards:
        assert s["total_expected_cases"] == 290
        assert len({j["method_name"] for j in s["jobs"]}) == 1

    # 9. PSF-Blind planner builds 20 jobs / 4 shards / 1,160 new cases reusing main_v02 cache
    blind_jobs = build_psf_blind_jobs(drive_root="/tmp/hb_check")
    assert len(blind_jobs) == 20
    assert all(j["suite_name"] == "main_psf_blind" for j in blind_jobs)
    assert all("cache_inputs/main_v02/" in j["drive_cache_dir"] for j in blind_jobs)
    b_shards = plan_method_shards(blind_jobs, method_order=PSF_BLIND_SHARD_ORDER)
    assert len(b_shards) == 4
    assert [s["method_name"] for s in b_shards] == ["SSSR", "MIAE", "C2FF", "SDP"]
    assert sum(s["total_expected_cases"] for s in b_shards) == 1160


def test_psf_blind_mode_withholds_psf_and_phase_from_adapter(tmp_path: Path):
    """Verify HyperBench psf_given_to_methods='none' (and 'blind' alias) strictly withholds PSF & phase."""
    rng = np.random.default_rng(314)
    cube = rng.uniform(0.1, 0.9, size=(32, 32, 12)).astype(np.float32)
    mat_path = tmp_path / "blind_scene.mat"
    sio.savemat(mat_path, {"cube": cube})

    seen: list[dict] = []

    class InspectPipeline:
        def run_pipeline(self, HR_MSI, LR_HSI, srf, psf=None, metadata=None):
            seen.append({"psf": psf, "srf": srf, "metadata": dict(metadata or {})})
            return _dummy_upsample_fn(LR_HSI, HR_MSI), {}

    for mode_arg in ("none", "blind"):
        cfg = BenchmarkConfig(
            scene_path=mat_path,
            scene_key="cube",
            psf_names=["airy"],
            psf_kernel_radii=[3],
            psf_sigmas=[1.5],
            downsample_mode="system",
            psf_given_to_methods=mode_arg,
            degradation_specs=[DegradationSpec(downsample_ratio=4, msi_band_count=4, spatial_snr_db=35.0)],
            save_csv=False,
            fail_fast=True,
        )
        adapter = PipelineAdapter(pipeline=InspectPipeline(), name="InspectBlind", add_batch_dim=False)
        res = run_benchmark(adapter, cfg)
        assert len(res.rows) == 1
        assert res.rows[0]["psf_name"] == "airy"
        assert res.rows[0]["psf_given_to_methods"] == mode_arg
        last = seen[-1]
        assert last["psf"] is None
        assert last["srf"] is not None
        meta = last["metadata"]
        assert meta["psf_given_to_methods"] == "none"
        assert meta["optics_psf"] is None
        assert meta["system_psf"] is None
        assert meta["sampling_offset"] is None
        assert meta["psf_name"] is None
        assert meta["psf_sigma"] is None
        assert meta["psf_kernel_radius"] is None


@pytest.mark.parametrize(
    "method_name",
    ["SpectraLift", "SpectraMorph", "MIAE", "C2FF", "SDP", "SSSR"],
)
def test_all_six_method_adapters_smoke_system_optics_and_psf_blind(
    tmp_path: Path,
    method_name: str,
):
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    examples_dir = str(repo_root / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)

    from baselines import build_method_adapter

    rng = np.random.default_rng(2027)
    cube = rng.uniform(0.15, 0.85, size=(32, 32, 12)).astype(np.float32)
    mat_path = tmp_path / "mini_scene.mat"
    sio.savemat(mat_path, {"cube": cube})

    # Physical wavelengths spanning 400-2450 nm so 4-band IKONOS SRF is 100% covered
    wavelengths = np.linspace(400.0, 2450.0, 12, dtype=np.float32)

    for psf_mode in ("system", "optics", "none"):
        adapter = build_method_adapter(
            method_name,
            **_make_fast_method_kwargs(method_name),
        )
        cfg = BenchmarkConfig(
            scene_path=mat_path,
            scene_key="cube",
            scene_name="dc_mall",
            wavelengths=wavelengths,
            psf_names=["gaussian"],
            psf_kernel_radii=[3],
            psf_sigmas=[1.5],
            downsample_mode="system",
            psf_given_to_methods=psf_mode,
            degradation_specs=[
                DegradationSpec(
                    downsample_ratio=4,
                    msi_band_count=4,
                    spatial_snr_db=35.0,
                )
            ],
            save_csv=False,
            fail_fast=True,
        )
        res = run_benchmark(adapter, cfg)
        assert len(res.rows) == 1
        row = res.rows[0]
        assert row["status"] == "success", row.get("error")
        assert row["gt_shape"] == (32, 32, 12)
        assert np.isfinite(row["PSNR"])
        assert np.isfinite(row["SAM"])
        assert row["num_parameters"] > 0
        assert row["flops"] > 0
        assert row["training_time_sec"] >= 0.0
        assert row["inference_time_sec"] >= 0.0
        if psf_mode == "none" and method_name in ("MIAE", "C2FF", "SDP"):
            assert row["blind_psf_estimated"] is True
            assert row["blind_psf_time_sec"] >= 0.0
            assert np.isfinite(row["blind_psf_l1_loss"])
        if psf_mode == "none" and method_name == "SSSR":
            assert row["assumed_psf"] == "gaussian_fwhm_r"
