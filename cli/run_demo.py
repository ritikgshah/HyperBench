"""Standalone HyperBench v0.2.0 demonstration runner.

Runs either explicit benchmarks (`degradation_specs`) or parameter sweeps
(`msi_band_counts` + `downsample_ratio_to_spatial_snr_db`) defined in a
YAML or JSON config file using a lightweight pure-NumPy nearest-neighbor
baseline (no OpenCV/PyTorch/TensorFlow required).

Usage (from repository root):
    python cli/run_demo.py cli/configs/config_explicit_degradation_specs.yaml
    python cli/run_demo.py cli/configs/config_explicit_degradation_specs.json
    python cli/run_demo.py cli/configs/config_sweep.yaml
    python cli/run_demo.py cli/configs/config_sweep.json
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

from hyperbench import (
    PipelineAdapter,
    crop_scene_to_multiple,
    load_benchmark_config,
    load_hsi,
    normalize_image,
    print_data_stats,
    run_benchmark,
)


# ---------------------------------------------------------------------------
# Demo baseline pipeline (replace with your own HSR model)
# ---------------------------------------------------------------------------
def run_pipeline(HR_MSI, LR_HSI, srf, psf=None, metadata=None):
    """Pure-NumPy nearest-neighbor upsampling baseline (for pipeline testing only)."""
    target_h, target_w = int(HR_MSI.shape[0]), int(HR_MSI.shape[1])
    lr_h, lr_w, _ = LR_HSI.shape

    row_idx = np.clip(
        np.floor(np.arange(target_h) * (lr_h / float(target_h))).astype(np.int64),
        0,
        lr_h - 1,
    )
    col_idx = np.clip(
        np.floor(np.arange(target_w) * (lr_w / float(target_w))).astype(np.int64),
        0,
        lr_w - 1,
    )
    pred = LR_HSI[np.ix_(row_idx, col_idx)].astype(np.float32)
    return pred, {"framework": "numpy"}


class DemoPipeline:
    """Object wrapper around ``run_pipeline`` (optional; functions also work directly)."""

    def run_pipeline(self, HR_MSI, LR_HSI, srf, psf=None, metadata=None):
        return run_pipeline(HR_MSI, LR_HSI, srf, psf=psf, metadata=metadata)


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python cli/run_demo.py <config.yaml|json>")
        sys.exit(1)

    config_path = Path(sys.argv[1])
    config = load_benchmark_config(config_path)

    # Inspect the aligned, normalized ground-truth scene once
    scene = load_hsi(config.scene_path, key=config.scene_key)
    if config.crop_scene_multiple and config.crop_scene_multiple > 1:
        scene = crop_scene_to_multiple(scene, config.crop_scene_multiple)
    gt_hsi = (
        normalize_image(
            scene,
            lower_percentile=config.lower_percentile,
            upper_percentile=config.upper_percentile,
        )
        if config.normalize_inputs
        else scene
    )

    print_data_stats(gt_hsi, name="GT HSI (aligned)")
    print()

    adapter = PipelineAdapter(
        pipeline=DemoPipeline(),
        name="DemoNearestBaseline",
        input_backend="numpy",
        output_backend="numpy",
        add_batch_dim=False,
        device="auto",
    )

    print("Running HyperBench demo with config:", config_path)
    results = run_benchmark(adapter, config)

    print("\nCompleted rows:", len(results.rows))
    for i, row in enumerate(results.rows):
        print(
            f"  [{i + 1:02d}] {row.get('case_id')} | "
            f"psf={row.get('psf_name')} | r={row.get('downsampling_ratio')} | "
            f"c={row.get('msi_band_count')} | "
            f"PSNR={row.get('PSNR', float('nan')):.2f} dB | "
            f"SAM={row.get('SAM', float('nan')):.2f} deg | "
            f"status={row.get('status')}"
        )


if __name__ == "__main__":
    main()
