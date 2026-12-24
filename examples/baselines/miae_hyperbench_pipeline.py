# Author: Ritik Shah

"""
MIAE (Modality-Invariant Autoencoder) + HyperBench v0.2 integration pipeline.

Reference:
    L. Liu, J. Wang, E. Zhang, B. Li, X. Zhu, Y. Zhang, and J. Peng,
    "Blind Hyperspectral Image Fusion via Modality-Invariant Autoencoder," 2022/2023.

Preserves the exact architecture and per-scene hyperparameters of the official
`liuofficial/MIAE` repository and IEEE TGRS 2022 paper (`stage=3, max_iter=10000,
lr=5e-3, lam_A=1, lam_B=1, lam_C=1e-3`, `1000` hold + `9000` linear LR decay to `0`,
`edm_num={DC Mall: 30, Botswana: 30, KSC: 80, Pavia U: 80, Pavia C: 80}`) while
fixing v0.1 forward-operator coupling:
1. Under ``downsample_mode="system"`` (HyperBench v0.2 default), ``BlurDown``
   applies symmetric/reflect-padded true 2D convolution with ``inputs.psf``
   (flipped kernel) followed by detector-center subsampling at
   ``offset = sampling_offset`` (``ratio // 2``). Under ``downsample_mode="area"``
   (legacy v0.1), it preserves zero-padded convolution + bilinear resize.
2. Safely guards ``hs_border == 0`` (e.g. ``1x1`` kernel) and tiny unit-test
   grids where ``2 * hs_border >= min(h, w)`` so ``dY[:, :, b:-b, b:-b]`` never
   slices to an empty tensor.
3. Reports GPU-synchronized training/inference timings, true peak CUDA memory,
   and ``fvcore`` FLOPs (with an exact analytical Conv2d fallback if ``fvcore``
   is unavailable).
"""

from __future__ import annotations

import gc
import math
from pathlib import Path
import sys
import time
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

from hyperbench import (
    BenchmarkConfig,
    DegradationSpec,
    PipelineAdapter,
    load_benchmark_config,
    run_benchmark,
)


SCENE_PAPER_EDM_NUM = {
    "dc_mall": 30,
    "botswana": 30,
    "ksc": 80,
    "pavia_university": 80,
    "pavia_center": 80,
    "houston": 30,
}

_BANDS_TO_SCENE = {
    191: "dc_mall",
    176: "ksc",
    103: "pavia_university",
    102: "pavia_center",
    145: "botswana",
    48: "houston",
}


def resolve_miae_edm_num(
    edm_num: int | str | None,
    metadata: Optional[dict],
    num_hsi_bands: int,
) -> int:
    """Resolve per-scene endmember latent dimension ``edm_num`` when ``'paper_auto'``."""
    if isinstance(edm_num, int) and edm_num > 0:
        return int(edm_num)

    scene_raw = str((metadata or {}).get("scene_name", "")).strip().lower()
    norm = scene_raw.replace("-", "_").replace(" ", "_")
    alias = {
        "dc": "dc_mall",
        "dc_data": "dc_mall",
        "washington_dc_mall": "dc_mall",
        "ksc": "ksc",
        "kennedy_space_center": "ksc",
        "paviau": "pavia_university",
        "pavia_u": "pavia_university",
        "pavia_university": "pavia_university",
        "pavia": "pavia_center",
        "paviac": "pavia_center",
        "pavia_c": "pavia_center",
        "pavia_center": "pavia_center",
        "pavia_centre": "pavia_center",
        "botswana": "botswana",
        "uh": "houston",
        "houston": "houston",
    }.get(norm)

    if alias in SCENE_PAPER_EDM_NUM:
        return SCENE_PAPER_EDM_NUM[alias]

    by_bands = _BANDS_TO_SCENE.get(int(num_hsi_bands))
    if by_bands in SCENE_PAPER_EDM_NUM:
        return SCENE_PAPER_EDM_NUM[by_bands]

    return 80


def _count_aenet_flops_analytical(model: "AENet", h: int, w: int) -> int:
    """Exact MAC count (matching fvcore Conv2d convention) for 1x1 AENet."""
    pixels = int(h) * int(w)
    macs_per_pixel = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size
            macs_per_pixel += (m.in_channels // m.groups) * m.out_channels * kh * kw
    # Final functional conv2d(S, self.edm) where edm has shape (hs_bands, edm_num, 1, 1)
    macs_per_pixel += model.hs_bands * model.edm_num
    return int(pixels * macs_per_pixel)


def compute_flops_miae(model: "AENet", inputs: tuple[torch.Tensor, torch.Tensor]) -> tuple[int, int]:
    """Return ``(true_flops, macs)`` where ``true_flops = 2 * macs`` matches TF's float_operation profiler."""
    try:
        from fvcore.nn import FlopCountAnalysis  # type: ignore

        model.eval()
        with torch.no_grad():
            macs = int(FlopCountAnalysis(model, inputs).total())
    except Exception:
        _, _, h, w = inputs[0].shape
        macs = _count_aenet_flops_analytical(model, h, w)
    return int(2 * macs), int(macs)


class BlurDown:
    """Spatial degradation operator used inside MIAE's self-supervised loss."""

    def __init__(
        self,
        out_h: int,
        out_w: int,
        ratio: int,
        *,
        downsample_mode: str = "system",
        sampling_offset: Optional[int] = None,
    ):
        self.out_h = int(out_h)
        self.out_w = int(out_w)
        self.ratio = int(ratio)
        self.downsample_mode = str(downsample_mode).strip().lower()
        self.sampling_offset = (
            int(sampling_offset) if sampling_offset is not None else (self.ratio // 2)
        )

    def __call__(self, input_tensor: torch.Tensor, psf_conv: torch.Tensor, groups: int) -> torch.Tensor:
        if psf_conv.shape[0] == 1:
            psf_conv = psf_conv.repeat(groups, 1, 1, 1)

        kh, kw = int(psf_conv.shape[-2]), int(psf_conv.shape[-1])

        if self.downsample_mode == "area":
            pad_h = (kh - 1) // 2
            pad_w = (kw - 1) // 2
            blurred = F.conv2d(
                input_tensor,
                psf_conv,
                stride=1,
                padding=(pad_h, pad_w),
                groups=groups,
            )
            return F.interpolate(blurred, size=(self.out_h, self.out_w), mode="bilinear")

        # HyperBench v0.2 physical system-PSF forward model:
        # symmetric/reflect padding + true flipped-kernel strided convolution at sampling_offset.
        # Mathematically bit-for-bit identical to stride=1 conv followed by [:, :, off::r, off::r],
        # while avoiding (r^2 - 1)/r^2 discarded full-resolution depthwise convolutions (64x faster at r=8).
        pad_top = kh // 2
        pad_bottom = kh - 1 - pad_top
        pad_left = kw // 2
        pad_right = kw - 1 - pad_left

        _, _, h_in, w_in = input_tensor.shape
        if max(pad_top, pad_bottom) < h_in and max(pad_left, pad_right) < w_in:
            pad_mode = "reflect"
        else:
            pad_mode = "replicate"

        if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
            padded = F.pad(
                input_tensor,
                (pad_left, pad_right, pad_top, pad_bottom),
                mode=pad_mode,
            )
        else:
            padded = input_tensor

        r = self.ratio
        off = self.sampling_offset
        n_rows = min(self.out_h, max(0, (h_in - off + r - 1) // r))
        n_cols = min(self.out_w, max(0, (w_in - off + r - 1) // r))
        if n_rows <= 0 or n_cols <= 0:
            blurred = F.conv2d(padded, psf_conv, stride=1, padding=0, groups=groups)
            return blurred[:, :, off : off + self.out_h * r : r, off : off + self.out_w * r : r]

        end_h = off + (n_rows - 1) * r + kh
        end_w = off + (n_cols - 1) * r + kw
        cropped = padded[:, :, off:end_h, off:end_w]
        return F.conv2d(cropped, psf_conv, bias=None, stride=(r, r), padding=0, groups=groups)


class AENet(nn.Module):
    """Modality-Invariant Autoencoder network."""

    def __init__(self, hs_bands: int, ms_bands: int, edm_num: int, stage: int = 3):
        super().__init__()
        self.hs_bands = int(hs_bands)
        self.ms_bands = int(ms_bands)
        self.edm_num = int(edm_num)
        self.stage = int(stage)
        self.module_list = nn.ModuleList([])

        edm = torch.ones([self.hs_bands, self.edm_num, 1, 1]) * (1.0 / self.edm_num)
        self.edm = nn.Parameter(edm)

        self.Y_net = nn.Sequential(
            nn.Conv2d(self.hs_bands, self.edm_num, (1, 1)),
            nn.LeakyReLU(0.2),
            nn.Conv2d(self.edm_num, self.edm_num, (1, 1)),
            nn.LeakyReLU(0.2),
        )
        self.Z_net = nn.Sequential(
            nn.Conv2d(self.ms_bands, self.edm_num, (1, 1)),
            nn.LeakyReLU(0.2),
        )
        self.S0_net = nn.Sequential(
            nn.Conv2d(2 * self.edm_num, self.edm_num, (1, 1)),
            nn.LeakyReLU(0.2),
        )
        for _ in range(0, self.stage - 1):
            self.module_list.append(
                nn.Sequential(
                    nn.Conv2d(self.edm_num, self.edm_num, (1, 1)),
                    nn.LeakyReLU(0.2),
                )
            )
            self.module_list.append(
                nn.Sequential(
                    nn.Conv2d(3 * self.edm_num, self.edm_num, (1, 1)),
                    nn.LeakyReLU(0.2),
                )
            )
        self._init_weights(self)

    def forward(self, Yu: torch.Tensor, Z: torch.Tensor) -> torch.Tensor:
        Y1 = self.Y_net(Yu)
        Z1 = self.Z_net(Z)
        S = torch.cat([Y1, Z1], dim=1)
        S = self.S0_net(S)
        for k in range(0, self.stage - 1):
            S = self.module_list[2 * k - 2](S)
            S = torch.cat([S, Y1, Z1], dim=1)
            S = self.module_list[2 * k - 1](S)
        S = torch.clamp(S, 0.0, 1.0)
        X = F.conv2d(S, self.edm, None)
        return torch.clamp(X, 0.0, 1.0)

    @staticmethod
    def _init_weights(model: nn.Module, init_type: str = "normal") -> None:
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                num_inputs = m.weight.data.shape[1]
                if init_type == "normal":
                    nn.init.trunc_normal_(
                        m.weight.data,
                        mean=0.0,
                        std=math.sqrt(1.0 / num_inputs),
                    )
                elif init_type == "constant":
                    nn.init.constant_(m.weight.data, 1.0 / num_inputs)
                if hasattr(m, "bias") and m.bias is not None:
                    nn.init.constant_(m.bias.data, 0.0)


def run_pipeline(
    HR_MSI: np.ndarray,
    LR_HSI: np.ndarray,
    srf: np.ndarray,
    psf: Optional[np.ndarray] = None,
    metadata: Optional[dict] = None,
    *,
    edm_num: int | str | None = "paper_auto",
    stage: int = 3,
    max_iter: int = 10000,
    lr: float = 0.005,
    lam_A: float = 1.0,
    lam_B: float = 1.0,
    lam_C: float = 1e-3,
    device: str = "auto",
    show_progress: bool = False,
):
    """HyperBench-facing MIAE reconstruction pipeline."""
    meta = metadata or {}
    if psf is None:
        raise ValueError("MIAE requires a 2D PSF array (`inputs.psf`), got None.")
    if srf is None:
        raise ValueError("MIAE requires a 2D SRF array (`inputs.srf`), got None.")

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    I_HS = np.asarray(LR_HSI, dtype=np.float32)
    I_MS = np.asarray(HR_MSI, dtype=np.float32)
    psf_arr = np.asarray(psf, dtype=np.float32)
    srf_arr = np.asarray(srf, dtype=np.float32)

    h, w, hs_bands = I_HS.shape
    H, W, ms_bands = I_MS.shape
    ratio = int(meta.get("downsample_ratio", max(1, H // max(1, h))))
    downsample_mode = str(meta.get("downsample_mode", "system")).strip().lower()
    sampling_offset = int(meta.get("sampling_offset", ratio // 2 if downsample_mode == "system" else 0))

    resolved_edm = resolve_miae_edm_num(edm_num, meta, num_hsi_bands=hs_bands)

    t_train_start = time.perf_counter()

    hsi_t = torch.from_numpy(np.ascontiguousarray(np.transpose(I_HS, (2, 0, 1))[None, ...])).to(dev)
    msi_t = torch.from_numpy(np.ascontiguousarray(np.transpose(I_MS, (2, 0, 1))[None, ...])).to(dev)
    hsi_up = F.interpolate(hsi_t, size=(H, W), mode="bilinear", align_corners=False)

    # Flip kernel in system mode so F.conv2d performs true mathematical 2D convolution
    psf_for_conv = psf_arr[::-1, ::-1].copy() if downsample_mode != "area" else psf_arr.copy()
    psf_t = torch.from_numpy(psf_for_conv[None, None, ...]).to(dev)
    psf_hs = psf_t.repeat(hs_bands, 1, 1, 1)
    srf_t = torch.from_numpy(np.ascontiguousarray(srf_arr[:, :, None, None])).to(dev)

    model = AENet(hs_bands=hs_bands, ms_bands=ms_bands, edm_num=resolved_edm, stage=stage).to(dev)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=lam_C)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: max(0.0, 1.0 - max(0, epoch + 1 - 1000) / 9000.0),
    )

    ker_size = int(psf_arr.shape[0])
    raw_hs_border = math.ceil((ker_size - 1) / 2.0 / max(1, ratio))
    max_safe_border = max(0, (min(h, w) - 1) // 2)
    hs_border = min(raw_hs_border, max_safe_border)
    ms_border = hs_border * ratio

    blur_down = BlurDown(
        out_h=h,
        out_w=w,
        ratio=ratio,
        downsample_mode=downsample_mode,
        sampling_offset=sampling_offset,
    )

    spatial_weight = float(h * w)
    spectral_weight = float(H * W)

    model.train()
    iterator = range(int(max_iter))
    pbar = tqdm(iterator, desc="MIAE Training", ncols=80) if show_progress else iterator

    for _ in pbar:
        X = model(hsi_up, msi_t)
        Yhat = blur_down(X, psf_hs, groups=hs_bands)
        Zhat = F.conv2d(X, srf_t, None)

        dY = Yhat - hsi_t
        dZ = Zhat - msi_t
        if hs_border > 0:
            dY = dY[:, :, hs_border:-hs_border, hs_border:-hs_border]
        if ms_border > 0:
            dZ = dZ[:, :, ms_border:-ms_border, ms_border:-ms_border]

        loss_spatial = torch.sum(torch.mean(torch.abs(dY), dim=(2, 3))) * spatial_weight
        loss_spectral = torch.sum(torch.mean(torch.abs(dZ), dim=(2, 3))) * spectral_weight
        loss = lam_A * loss_spatial + lam_B * loss_spectral

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        model.edm.data.clamp_(0.0, 1.0)
        scheduler.step()

        if show_progress:
            pbar.set_postfix(loss=f"{float(loss.item()):.4f}")

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    training_time = time.perf_counter() - t_train_start

    model.eval()
    num_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    flops, macs = compute_flops_miae(model, (hsi_up, msi_t))

    with torch.no_grad():
        # Warm-up once before timing inference
        _ = model(hsi_up, msi_t)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        t_inf_start = time.perf_counter()
        X_pred = model(hsi_up, msi_t)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        inference_time = time.perf_counter() - t_inf_start

    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2)
        if dev.type == "cuda"
        else float("nan")
    )

    SR_image = np.transpose(X_pred[0].detach().cpu().numpy(), (1, 2, 0))
    SR_image = np.clip(SR_image, 0.0, 1.0).astype(np.float32)

    stats: dict[str, Any] = {
        "framework": "pytorch",
        "edm_num": int(resolved_edm),
        "stage": int(stage),
        "max_iter": int(max_iter),
        "training_time_sec": float(training_time),
        "inference_time_sec": float(inference_time),
        "num_parameters": int(num_params),
        "flops": int(flops),
        "macs": int(macs),
        "gpu_memory_mb": float(peak_mem_mb),
        "gpu_peak_memory_mb": float(peak_mem_mb),
    }

    del model, optimizer, scheduler, hsi_t, msi_t, hsi_up, psf_t, psf_hs, srf_t, X_pred
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return SR_image, stats


class MIAEPipeline:
    """HyperBench PipelineAdapter wrapper for MIAE."""

    def __init__(self, edm_num: int | str | None = "paper_auto", **kwargs: Any):
        self.edm_num = edm_num
        self.kwargs = kwargs

    def run_pipeline(self, HR_MSI, LR_HSI, srf, psf=None, metadata=None):
        return run_pipeline(
            HR_MSI,
            LR_HSI,
            srf,
            psf=psf,
            metadata=metadata,
            edm_num=self.edm_num,
            **self.kwargs,
        )


def _normalize_config(cfg):
    if isinstance(cfg, BenchmarkConfig):
        return cfg
    data = dict(cfg)
    method_name = data.pop("method_name", "MIAE")
    if "degradation_specs" in data and data["degradation_specs"] is not None:
        data["degradation_specs"] = [
            DegradationSpec(**spec) for spec in data["degradation_specs"]
        ]
    config = BenchmarkConfig(**data)
    setattr(config, "_method_name", method_name)
    return config


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python miae_hyperbench_pipeline.py <config.yaml|json>")
        sys.exit(1)

    config = _normalize_config(load_benchmark_config(Path(sys.argv[1])))
    method_name = getattr(config, "_method_name", "MIAE")
    adapter = PipelineAdapter(
        pipeline=MIAEPipeline(),
        name=method_name,
        input_backend="numpy",
        output_backend="numpy",
        add_batch_dim=False,
        device="auto",
    )
    results = run_benchmark(adapter, config)
    print(f"\nCompleted {len(results.rows)} MIAE cases.")


if __name__ == "__main__":
    main()
