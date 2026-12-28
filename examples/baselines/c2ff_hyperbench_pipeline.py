# Author: Ritik Shah

"""
C2FF / UMC2FF (Coarse-to-Fine Unsupervised Hyperspectral Super-Resolution) + HyperBench v0.2 pipeline.

Reference:
    J. Li, K. Zheng, L. Gao, Z. Han, Z. Li, and J. Chanussot,
    "Unsupervised Multisensor Coarse-to-Fine Fusion for Hyperspectral Imagery Super-Resolution,"
    IEEE Geoscience and Remote Sensing Letters (GRSL), vol. 20, 2023.

Matches the official `JiaxinLiCAS/UMC2FF_GRSL` architecture and training schedule:
1. Embeds `inputs.srf` into `SDG` by partitioning the `C_hsi` bands into `c` disjoint
   groups via `srf.argmax` (`1 -> 5 -> |G_i|` per active MSI band) followed by
   `RefinementNet` (`C -> 30 -> SpectralResBlock(30) -> C`).
2. Initializes `MSAF`, `SDG`, and `RefinementNet` Conv2d weights with
   `kaiming_normal_(a=0, mode="fan_in")` and zero biases, and trains with
   `niter2_SPe=7000`, `niter_decay2_SPe=7000`, `lr=4e-3`, `L1Loss` (zero GT leakage).
3. Synthesizes `lr_msi_fhsi_est` (`LR_HSI @ srf.T`) and `lr_msi_fmsi_est` (using
   HyperBench v0.2 symmetric-padded convolution with `inputs.psf` + `sampling_offset`
   subsampling, clamped to `[0, 1]` matching `BlindNet.forward`).
4. Combines all disjoint `Adam(..., lr=4e-3, weight_decay=0)` parameter tensors
   into a single optimizer + scheduler step (mathematically identical per-element
   Adam updates) and reports GPU-synchronized timings, peak VRAM, and FLOPs.
"""

from __future__ import annotations

import gc
from pathlib import Path
import sys
import time
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from hyperbench import (
    BenchmarkConfig,
    DegradationSpec,
    PipelineAdapter,
    load_benchmark_config,
    run_benchmark,
)
from hyperbench.degradations.spatial import apply_psf, downsample_image


class SpectralResBlock(nn.Module):
    def __init__(self, input_channel: int):
        super().__init__()
        self.one = nn.Sequential(
            nn.Conv2d(input_channel, input_channel, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(input_channel, input_channel, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.one(x) + x


class RefinementNet(nn.Module):
    def __init__(self, input_channel: int, output_channel: int, block_num: int = 1):
        super().__init__()
        middle = 30
        self.begin = nn.Conv2d(input_channel, middle, kernel_size=1, stride=1)
        self.middle = nn.Sequential(*[SpectralResBlock(middle) for _ in range(block_num)])
        self.end = nn.Conv2d(middle, output_channel, kernel_size=1, stride=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.end(self.middle(self.begin(x)))


class MSAF(nn.Module):
    """Multi-Scale Attention Fusion for fusing the two LR-MSI estimates."""

    def __init__(self, input_channel: int):
        super().__init__()
        self.three = nn.Sequential(
            nn.Conv2d(input_channel, input_channel, kernel_size=(1, 3), stride=1, padding=(0, 1)),
            nn.Conv2d(input_channel, input_channel, kernel_size=(3, 1), stride=1, padding=(1, 0)),
            nn.ReLU(inplace=True),
        )
        self.five = nn.Sequential(
            nn.Conv2d(input_channel, input_channel, kernel_size=(1, 5), stride=1, padding=(0, 2)),
            nn.Conv2d(input_channel, input_channel, kernel_size=(5, 1), stride=1, padding=(2, 0)),
            nn.ReLU(inplace=True),
        )
        self.seven = nn.Sequential(
            nn.Conv2d(input_channel, input_channel, kernel_size=(1, 7), stride=1, padding=(0, 3)),
            nn.Conv2d(input_channel, input_channel, kernel_size=(7, 1), stride=1, padding=(3, 0)),
            nn.ReLU(inplace=True),
        )
        self.point_wise1 = nn.Sequential(
            nn.Conv2d(input_channel * 2, input_channel, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
        )
        self.point_wise2 = nn.Sequential(
            nn.Conv2d(input_channel * 2, input_channel, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
        )
        self.point_wise3 = nn.Sequential(
            nn.Conv2d(input_channel * 2, input_channel, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
        )
        self.point_wise4 = nn.Sequential(
            nn.Conv2d(input_channel, input_channel, kernel_size=1, stride=1, padding=0),
            nn.Sigmoid(),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

    def forward(
        self,
        lr_msi_fhsi: torch.Tensor,
        lr_msi_fmsi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inp = lr_msi_fhsi + lr_msi_fmsi
        scale3 = self.three(inp)
        scale5 = self.five(inp)
        scale7 = self.seven(inp)

        out1 = self.point_wise1(torch.cat([scale3, scale5], dim=1))
        out2 = self.point_wise2(torch.cat([scale3, scale7], dim=1))
        out3 = self.point_wise3(torch.cat([scale5, scale7], dim=1))

        spec1 = self.avg_pool(out1) + self.max_pool(out1)
        spec2 = self.avg_pool(out2) + self.max_pool(out2)
        spec3 = self.avg_pool(out3) + self.max_pool(out3)

        W = self.point_wise4(spec1 + spec2 + spec3)
        fused = W * lr_msi_fhsi + (1.0 - W) * lr_msi_fmsi
        return fused, W


class SDG(nn.Module):
    """SRF-guided spectral up-projection sub-network (1 MSI band -> |G_i| HS bands)."""

    def __init__(self, input_channel: int, output_channel: int):
        super().__init__()
        middle = 5
        self.conv = nn.Sequential(
            nn.Conv2d(input_channel, middle, kernel_size=1, stride=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(middle, output_channel, kernel_size=1, stride=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def init_weights_kaiming(module: nn.Module) -> None:
    """Apply official `UMC2FF_GRSL` Kaiming-normal fan-in weight init + zero bias."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight.data, a=0, mode="fan_in")
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)


def partition_srf_band_groups(srf_np: np.ndarray, ms_band: int, hs_band: int) -> list[np.ndarray]:
    """Partition `0..hs_band-1` into `ms_band` disjoint groups by maximum SRF response.

    For hyperspectral bands where all MSI SRF rows underflow in float32 (e.g., SWIR
    bands outside a VNIR-only IKONOS 3/4-band sensor or inside wide inter-band SWIR
    gaps), raw `np.argmax` would break all-zero ties in favor of index 0 (Blue).
    Instead, underflowed columns are assigned to the spectrally nearest active MSI
    band by distance to each active MSI band's peak HS band index.
    """
    arr = np.asarray(srf_np, dtype=np.float64)
    if arr.shape == (ms_band, hs_band):
        srf_mh = arr
    elif arr.shape == (hs_band, ms_band):
        srf_mh = arr.T
    else:
        raise ValueError(
            f"Expected SRF shape ({ms_band}, {hs_band}) or ({hs_band}, {ms_band}), got {arr.shape}."
        )

    max_ms_per_hs = np.argmax(srf_mh, axis=0)
    col_max = np.max(srf_mh, axis=0)
    underflow_cols = np.where(col_max <= 1e-38)[0]
    if underflow_cols.size > 0:
        row_max = np.max(srf_mh, axis=1)
        active_ms = np.where(row_max > 0.0)[0]
        if active_ms.size > 0:
            peak_hs_idx = np.argmax(srf_mh[active_ms], axis=1).astype(np.float64)
            dists = np.abs(
                underflow_cols[:, None].astype(np.float64) - peak_hs_idx[None, :]
            )
            max_ms_per_hs[underflow_cols] = active_ms[np.argmin(dists, axis=1)]

    return [np.where(max_ms_per_hs == i)[0].astype(np.int64) for i in range(ms_band)]


class SpectralSRWrapper(nn.Module):
    """Inference network mapping HR_MSI -> HR_HSI (SRF-grouped `SDG` subnets + `RefinementNet`)."""

    def __init__(
        self,
        band_groups: list[np.ndarray],
        refinement: RefinementNet,
        hs_band: int,
    ):
        super().__init__()
        self.hs_band = int(hs_band)
        self.active_ms_indices = [i for i, g in enumerate(band_groups) if len(g) > 0]
        self.subnets = nn.ModuleList(
            [SDG(1, int(len(band_groups[i]))) for i in self.active_ms_indices]
        )
        init_weights_kaiming(self.subnets)
        self.refinement = refinement

        perm = np.concatenate([band_groups[i] for i in self.active_ms_indices], axis=0)
        if perm.shape != (self.hs_band,):
            raise ValueError(f"SRF band groups covered {perm.shape[0]} bands instead of {self.hs_band}.")
        inv_perm = np.argsort(perm).astype(np.int64)
        self.is_identity_perm = bool(np.array_equal(inv_perm, np.arange(self.hs_band, dtype=np.int64)))
        self.register_buffer("inv_perm", torch.from_numpy(inv_perm), persistent=False)

    def forward(self, hr_msi: torch.Tensor) -> torch.Tensor:
        chunks = [
            self.subnets[slot](hr_msi[:, ms_i : ms_i + 1, :, :])
            for slot, ms_i in enumerate(self.active_ms_indices)
        ]
        coarse = torch.cat(chunks, dim=1)
        if not self.is_identity_perm:
            coarse = coarse[:, self.inv_perm, :, :]
        return self.refinement(coarse)


def _count_wrapper_flops_analytical(wrapper: SpectralSRWrapper, h: int, w: int) -> int:
    pixels = int(h) * int(w)
    macs_per_pixel = 0
    for m in wrapper.modules():
        if isinstance(m, nn.Conv2d):
            kh, kw = m.kernel_size
            macs_per_pixel += (m.in_channels // m.groups) * m.out_channels * kh * kw
    return int(pixels * macs_per_pixel)


def compute_flops_c2ff(wrapper: SpectralSRWrapper, hr_msi_t: torch.Tensor) -> tuple[int, int]:
    """Return ``(true_flops, macs)`` where ``true_flops = 2 * macs`` matches TF's float_operation profiler."""
    try:
        from fvcore.nn import FlopCountAnalysis  # type: ignore

        wrapper.eval()
        with torch.no_grad():
            macs = int(FlopCountAnalysis(wrapper, (hr_msi_t,)).total())
    except Exception:
        _, _, h, w = hr_msi_t.shape
        macs = _count_wrapper_flops_analytical(wrapper, h, w)
    return int(2 * macs), int(macs)


def _build_lr_msi_fmsi(
    hr_msi: np.ndarray,
    psf: np.ndarray,
    h_lr: int,
    w_lr: int,
    ratio: int,
    *,
    downsample_mode: str,
    sampling_offset: int,
) -> np.ndarray:
    mode = str(downsample_mode).strip().lower()
    if mode == "area":
        blurred = apply_psf(hr_msi, psf, boundary="fill")
        return downsample_image(blurred, ratio, mode="area")

    blurred = apply_psf(hr_msi, psf, boundary="symm")
    off = int(sampling_offset)
    sub = blurred[off : off + h_lr * ratio : ratio, off : off + w_lr * ratio : ratio, :]
    return np.ascontiguousarray(sub, dtype=np.float32)


def estimate_blind_lr_msi_c2ff(
    lr_msi_fhsi_t: torch.Tensor,
    hr_msi_t: torch.Tensor,
    *,
    ratio: int,
    niter1: int = 3000,
    niter_decay1: int = 3000,
    lr_stage1: float = 1e-3,
) -> tuple[torch.Tensor, float, float]:
    """Official `JiaxinLiCAS/UMC2FF_GRSL` Stage-1 `BlindNet` estimating PSF with known SRF fixed.

    Matches `model/srf_psf_layer.py` + `model/config.py`: learns an `r x r` non-negative
    unit-sum PSF applied via non-overlapping strided convolution (`stride=r, padding=0`)
    for `niter1=3000` + `niter_decay1=3000` linear-decay steps at `lr_stage1=1e-3` under
    sum-L1 loss against `lr_msi_fhsi_t`. Returns `(lr_msi_fmsi_est, elapsed_sec, final_mean_l1)`.
    """
    import torch.nn.functional as F

    dev = hr_msi_t.device
    _, ms_band, h_lr, w_lr = lr_msi_fhsi_t.shape
    r = int(ratio)
    hr_crop = hr_msi_t[:, :, : h_lr * r, : w_lr * r].contiguous().view(ms_band, 1, h_lr * r, w_lr * r)

    t0 = time.perf_counter()
    psf_param = nn.Parameter(
        torch.full((1, 1, r, r), 1.0 / float(r * r), dtype=torch.float32, device=dev)
    )
    try:
        opt = optim.Adam([psf_param], lr=float(lr_stage1), fused=(dev.type == "cuda"))
    except Exception:
        opt = optim.Adam([psf_param], lr=float(lr_stage1))

    n_hold1 = int(niter1)
    n_dec1 = int(niter_decay1)
    total_ep1 = n_hold1 + n_dec1

    def _lr_rule1(ep: int) -> float:
        return max(0.0, 1.0 - max(0, ep + 1 - n_hold1) / float(max(1, n_dec1 + 1)))

    sched = optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_rule1)
    target = lr_msi_fhsi_t.detach()
    n_elems = float(max(1, target.numel()))
    final_l1 = float("nan")

    for _ in range(total_ep1):
        z_low = F.conv2d(hr_crop, psf_param, bias=None, stride=(r, r), padding=0, groups=1).view(
            1, ms_band, h_lr, w_lr
        )
        z_low = torch.clamp(z_low, 0.0, 1.0)
        loss = torch.sum(torch.abs(target - z_low))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            psf_param.data.clamp_(0.0, 1.0)
            s = psf_param.data.sum()
            if float(s.item()) > 1e-12:
                psf_param.data.div_(s)
            else:
                psf_param.data.fill_(1.0 / float(r * r))
        final_l1 = float(loss.item()) / n_elems

    with torch.no_grad():
        lr_msi_fmsi_est = torch.clamp(
            F.conv2d(hr_crop, psf_param, bias=None, stride=(r, r), padding=0, groups=1).view(
                1, ms_band, h_lr, w_lr
            ),
            0.0,
            1.0,
        )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0
    return lr_msi_fmsi_est.detach(), float(elapsed), float(final_l1)


def run_pipeline(
    HR_MSI: np.ndarray,
    LR_HSI: np.ndarray,
    srf: np.ndarray,
    psf: Optional[np.ndarray] = None,
    metadata: Optional[dict] = None,
    *,
    niter1: int = 3000,
    niter_decay1: int = 3000,
    lr_stage1: float = 1e-3,
    niter2_SPe: int = 7000,
    niter_decay2_SPe: int = 7000,
    lr_stage2_SPe: float = 4e-3,
    block_num: int = 1,
    device: str = "auto",
    show_progress: bool = False,
):
    """HyperBench-facing C2FF reconstruction pipeline.

    When ``psf is None`` (HyperBench ``psf_given_to_methods="none"`` PSF-blind mode),
    automatically runs official Stage-1 ``BlindNet`` (with the known calibrated ``srf``
    held fixed) to estimate the `r x r` spatial downsampling kernel and produce
    ``lr_msi_fmsi_est`` directly from ``(LR_HSI, HR_MSI)``.
    """
    meta = metadata or {}
    if srf is None:
        raise ValueError("C2FF requires a 2D SRF array (`inputs.srf`), got None.")

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        baseline_mem_mb = float(torch.cuda.memory_allocated(dev)) / (1024.0**2)
    else:
        baseline_mem_mb = float("nan")

    lr_hsi_np = np.asarray(LR_HSI, dtype=np.float32)
    hr_msi_np = np.asarray(HR_MSI, dtype=np.float32)
    srf_np = np.asarray(srf, dtype=np.float32)

    h_lr, w_lr, hs_band = lr_hsi_np.shape
    h_hr, w_hr, ms_band = hr_msi_np.shape
    ratio = int(meta.get("downsample_ratio", max(1, h_hr // max(1, h_lr))))
    downsample_mode = str(meta.get("downsample_mode", "system")).strip().lower()
    raw_off = meta.get("sampling_offset")
    sampling_offset = int(raw_off) if raw_off is not None else (ratio // 2 if downsample_mode == "system" else 0)

    t_train_start = time.perf_counter()

    # Exact spectral projection using inputs.srf (ms_band, hs_band), clamped to [0, 1] per BlindNet.forward
    lr_msi_fhsi_est = np.clip(
        np.tensordot(lr_hsi_np, srf_np.T, axes=([2], [0])).astype(np.float32),
        0.0,
        1.0,
    )

    lr_hsi_t = torch.from_numpy(np.ascontiguousarray(lr_hsi_np.transpose(2, 0, 1))[None, ...]).to(dev)
    hr_msi_t = torch.from_numpy(np.ascontiguousarray(hr_msi_np.transpose(2, 0, 1))[None, ...]).to(dev)
    lr_msi_fhsi_t = torch.from_numpy(
        np.ascontiguousarray(lr_msi_fhsi_est.transpose(2, 0, 1))[None, ...]
    ).to(dev)

    blind_psf_estimated = psf is None
    blind_psf_time_sec = 0.0
    blind_psf_l1_loss = float("nan")
    if psf is None:
        lr_msi_fmsi_t, blind_psf_time_sec, blind_psf_l1_loss = estimate_blind_lr_msi_c2ff(
            lr_msi_fhsi_t,
            hr_msi_t,
            ratio=ratio,
            niter1=int(niter1),
            niter_decay1=int(niter_decay1),
            lr_stage1=float(lr_stage1),
        )
        psf_ksize = int(ratio)
    else:
        psf_np = np.asarray(psf, dtype=np.float32)
        psf_ksize = int(psf_np.shape[0])
        # Exact spatial projection using inputs.psf, clamped to [0, 1] per BlindNet.forward
        lr_msi_fmsi_est = np.clip(
            _build_lr_msi_fmsi(
                hr_msi_np,
                psf_np,
                h_lr=h_lr,
                w_lr=w_lr,
                ratio=ratio,
                downsample_mode=downsample_mode,
                sampling_offset=sampling_offset,
            ),
            0.0,
            1.0,
        )
        lr_msi_fmsi_t = torch.from_numpy(
            np.ascontiguousarray(lr_msi_fmsi_est.transpose(2, 0, 1))[None, ...]
        ).to(dev)

    band_groups = partition_srf_band_groups(srf_np, ms_band=ms_band, hs_band=hs_band)
    msaf = MSAF(ms_band).to(dev)
    init_weights_kaiming(msaf)

    refine = RefinementNet(hs_band, hs_band, block_num=block_num).to(dev)
    init_weights_kaiming(refine)
    wrapper = SpectralSRWrapper(band_groups, refine, hs_band=hs_band).to(dev)

    all_params = list(msaf.parameters()) + list(wrapper.parameters())
    try:
        optimizer = optim.Adam(all_params, lr=lr_stage2_SPe, fused=(dev.type == "cuda"))
    except Exception:
        optimizer = optim.Adam(all_params, lr=lr_stage2_SPe)

    n_hold = int(niter2_SPe)
    n_decay = int(niter_decay2_SPe)
    num_epochs = n_hold + n_decay

    def lambda_rule2(epoch: int) -> float:
        return max(0.0, 1.0 - max(0, epoch + 1 - n_hold) / float(max(1, n_decay + 1)))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule2)
    l1_loss = nn.L1Loss().to(dev)

    msaf.train()
    wrapper.train()
    iterator = range(1, num_epochs + 1)
    pbar = tqdm(iterator, desc="C2FF Training", dynamic_ncols=True) if show_progress else iterator

    for _ in pbar:
        optimizer.zero_grad(set_to_none=True)
        fused_lr_msi, _ = msaf(lr_msi_fhsi_t, lr_msi_fmsi_t)
        lr_hsi_est = wrapper(fused_lr_msi)
        loss_lr = l1_loss(lr_hsi_est, lr_hsi_t)
        loss_lr.backward()
        optimizer.step()
        scheduler.step()

        if show_progress:
            pbar.set_postfix(loss=f"{float(loss_lr.item()):.4f}")

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    training_time = time.perf_counter() - t_train_start

    msaf.eval()
    wrapper.eval()

    inference_params = int(sum(p.numel() for p in wrapper.parameters()))
    total_train_params = int(inference_params + sum(p.numel() for p in msaf.parameters()))
    flops, macs = compute_flops_c2ff(wrapper, hr_msi_t)

    with torch.no_grad():
        _ = wrapper(hr_msi_t)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        t_inf_start = time.perf_counter()
        hr_hsi_est = wrapper(hr_msi_t)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        inference_time = time.perf_counter() - t_inf_start

    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2)
        if dev.type == "cuda"
        else float("nan")
    )

    SR_image = hr_hsi_est[0].detach().cpu().numpy().transpose(1, 2, 0)
    SR_image = np.clip(SR_image, 0.0, 1.0).astype(np.float32)

    stats: dict[str, Any] = {
        "framework": "pytorch",
        "niter2_SPe": int(n_hold),
        "niter_decay2_SPe": int(n_decay),
        "srf_group_sizes": [int(len(g)) for g in band_groups],
        "blind_psf_estimated": bool(blind_psf_estimated),
        "blind_psf_kernel_size": int(psf_ksize),
        "blind_psf_time_sec": float(blind_psf_time_sec),
        "blind_psf_l1_loss": float(blind_psf_l1_loss),
        "training_time_sec": float(training_time),
        "inference_time_sec": float(inference_time),
        "num_parameters": int(inference_params),
        "total_training_parameters": int(total_train_params),
        "flops": int(flops),
        "macs": int(macs),
        "gpu_baseline_memory_mb": float(baseline_mem_mb),
        "gpu_memory_mb": float(peak_mem_mb),
        "gpu_peak_memory_mb": float(peak_mem_mb),
    }

    del msaf, refine, wrapper, optimizer, scheduler
    del lr_hsi_t, hr_msi_t, lr_msi_fhsi_t, lr_msi_fmsi_t, hr_hsi_est
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)

    return SR_image, stats


class C2FFPipeline:
    """HyperBench PipelineAdapter wrapper for C2FF."""

    def __init__(self, **kwargs: Any):
        self.kwargs = kwargs

    def run_pipeline(self, HR_MSI, LR_HSI, srf, psf=None, metadata=None):
        return run_pipeline(
            HR_MSI,
            LR_HSI,
            srf,
            psf=psf,
            metadata=metadata,
            **self.kwargs,
        )


def _normalize_config(cfg):
    if isinstance(cfg, BenchmarkConfig):
        return cfg
    data = dict(cfg)
    method_name = data.pop("method_name", "C2FF")
    if "degradation_specs" in data and data["degradation_specs"] is not None:
        data["degradation_specs"] = [
            DegradationSpec(**spec) for spec in data["degradation_specs"]
        ]
    config = BenchmarkConfig(**data)
    setattr(config, "_method_name", method_name)
    return config


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python c2ff_hyperbench_pipeline.py <config.yaml|json>")
        sys.exit(1)

    config = _normalize_config(load_benchmark_config(Path(sys.argv[1])))
    method_name = getattr(config, "_method_name", "C2FF")
    adapter = PipelineAdapter(
        pipeline=C2FFPipeline(),
        name=method_name,
        input_backend="numpy",
        output_backend="numpy",
        add_batch_dim=False,
        device="auto",
    )
    results = run_benchmark(adapter, config)
    print(f"\nCompleted {len(results.rows)} C2FF cases.")


if __name__ == "__main__":
    main()
