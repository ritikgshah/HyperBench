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


def _reflect_pad_2d(
    x: torch.Tensor,
    pad_left: int,
    pad_right: int,
    pad_top: int,
    pad_bottom: int,
) -> torch.Tensor:
    """Exact reflect padding via border-slice flip + cat (avoids CUDA reflection_pad2d atomicAdd backward)."""
    _, _, h_in, w_in = x.shape
    if not (max(pad_top, pad_bottom) < h_in and max(pad_left, pad_right) < w_in):
        return F.pad(x, (pad_left, pad_right, pad_top, pad_bottom), mode="replicate")
    out = x
    if pad_top > 0 or pad_bottom > 0:
        parts_h = []
        if pad_top > 0:
            parts_h.append(torch.flip(out[:, :, 1 : pad_top + 1, :], dims=(2,)))
        parts_h.append(out)
        if pad_bottom > 0:
            parts_h.append(torch.flip(out[:, :, h_in - 1 - pad_bottom : h_in - 1, :], dims=(2,)))
        out = torch.cat(parts_h, dim=2)
    if pad_left > 0 or pad_right > 0:
        parts_w = []
        if pad_left > 0:
            parts_w.append(torch.flip(out[:, :, :, 1 : pad_left + 1], dims=(3,)))
        parts_w.append(out)
        if pad_right > 0:
            parts_w.append(torch.flip(out[:, :, :, w_in - 1 - pad_right : w_in - 1], dims=(3,)))
        out = torch.cat(parts_w, dim=3)
    return out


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
        shared_psf = int(psf_conv.shape[0]) == 1
        kh, kw = int(psf_conv.shape[-2]), int(psf_conv.shape[-1])
        b_sz, c_in, h_in, w_in = input_tensor.shape

        if self.downsample_mode == "area":
            pad_h = (kh - 1) // 2
            pad_w = (kw - 1) // 2
            if shared_psf:
                x_bc = input_tensor.contiguous().view(b_sz * c_in, 1, h_in, w_in)
                blurred = F.conv2d(x_bc, psf_conv, stride=1, padding=(pad_h, pad_w), groups=1)
                blurred = blurred.view(b_sz, c_in, h_in, w_in)
            else:
                blurred = F.conv2d(
                    input_tensor,
                    psf_conv,
                    stride=1,
                    padding=(pad_h, pad_w),
                    groups=groups,
                )
            return F.interpolate(blurred, size=(self.out_h, self.out_w), mode="bilinear")

        # HyperBench v0.2 physical system-PSF forward model:
        # zero-atomic slice-flip reflect padding + batched groups=1 strided convolution when PSF is shared.
        pad_top = kh // 2
        pad_bottom = kh - 1 - pad_top
        pad_left = kw // 2
        pad_right = kw - 1 - pad_left

        x_work = (
            input_tensor.contiguous().view(b_sz * c_in, 1, h_in, w_in)
            if shared_psf
            else input_tensor
        )
        if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
            padded = _reflect_pad_2d(x_work, pad_left, pad_right, pad_top, pad_bottom)
        else:
            padded = x_work

        r = self.ratio
        off = self.sampling_offset
        n_rows = min(self.out_h, max(0, (h_in - off + r - 1) // r))
        n_cols = min(self.out_w, max(0, (w_in - off + r - 1) // r))
        conv_groups = 1 if shared_psf else groups
        if n_rows <= 0 or n_cols <= 0:
            blurred = F.conv2d(padded, psf_conv, stride=1, padding=0, groups=conv_groups)
            out = blurred[:, :, off : off + self.out_h * r : r, off : off + self.out_w * r : r]
            return out.view(b_sz, c_in, out.shape[-2], out.shape[-1]) if shared_psf else out

        end_h = off + (n_rows - 1) * r + kh
        end_w = off + (n_cols - 1) * r + kw
        cropped = padded[:, :, off:end_h, off:end_w]
        out = F.conv2d(cropped, psf_conv, bias=None, stride=(r, r), padding=0, groups=conv_groups)
        return out.view(b_sz, c_in, out.shape[-2], out.shape[-1]) if shared_psf else out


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
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(self.edm_num, self.edm_num, (1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.Z_net = nn.Sequential(
            nn.Conv2d(self.ms_bands, self.edm_num, (1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.S0_net = nn.Sequential(
            nn.Conv2d(2 * self.edm_num, self.edm_num, (1, 1)),
            nn.LeakyReLU(0.2, inplace=True),
        )
        for _ in range(0, self.stage - 1):
            self.module_list.append(
                nn.Sequential(
                    nn.Conv2d(self.edm_num, self.edm_num, (1, 1)),
                    nn.LeakyReLU(0.2, inplace=True),
                )
            )
            self.module_list.append(
                nn.Sequential(
                    nn.Conv2d(3 * self.edm_num, self.edm_num, (1, 1)),
                    nn.LeakyReLU(0.2, inplace=True),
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

    def forward_flat(self, yu_flat: torch.Tensor, z_flat: torch.Tensor) -> torch.Tensor:
        """Exact [H*W, C] equivalent of forward(Yu, Z) using cuBLAS F.linear with zero torch.cat copies."""
        e = self.edm_num
        y_c0, y_c1 = self.Y_net[0], self.Y_net[2]
        Y1 = F.leaky_relu(F.linear(yu_flat, y_c0.weight[:, :, 0, 0], y_c0.bias), 0.2, inplace=True)
        Y1 = F.leaky_relu(F.linear(Y1, y_c1.weight[:, :, 0, 0], y_c1.bias), 0.2, inplace=True)

        z_c0 = self.Z_net[0]
        Z1 = F.leaky_relu(F.linear(z_flat, z_c0.weight[:, :, 0, 0], z_c0.bias), 0.2, inplace=True)

        s0_c = self.S0_net[0]
        w_s0 = s0_c.weight[:, :, 0, 0]
        S = F.linear(Y1, w_s0[:, :e], s0_c.bias) + F.linear(Z1, w_s0[:, e:], None)
        S = F.leaky_relu(S, 0.2, inplace=True)

        for k in range(0, self.stage - 1):
            c_a = self.module_list[2 * k - 2][0]
            S = F.leaky_relu(F.linear(S, c_a.weight[:, :, 0, 0], c_a.bias), 0.2, inplace=True)

            c_b = self.module_list[2 * k - 1][0]
            w_b = c_b.weight[:, :, 0, 0]
            S = (
                F.linear(S, w_b[:, :e], c_b.bias)
                + F.linear(Y1, w_b[:, e : 2 * e], None)
                + F.linear(Z1, w_b[:, 2 * e :], None)
            )
            S = F.leaky_relu(S, 0.2, inplace=True)

        S = torch.clamp(S, 0.0, 1.0)
        X = F.linear(S, self.edm[:, :, 0, 0], None)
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


def _extract_miae_gpu_patches(
    hsi_t: torch.Tensor,
    msi_t: torch.Tensor,
    hsi_up: torch.Tensor,
    *,
    p_lr: int,
    stride_lr: int,
    ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract overlapping `(LR_HSI, HR_MSI, HSI_up)` patches covering 100% of pixels on GPU.

    Matches official `liuofficial/MIAE` `PatchDataset` (`patch_size = p_lr * r`,
    `patch_stride = stride_lr * r`) while ensuring right/bottom edges are always covered.
    """
    _, _, h_lr, w_lr = hsi_t.shape
    p_hr = p_lr * ratio

    row_starts = list(range(0, h_lr - p_lr + 1, stride_lr))
    if not row_starts or row_starts[-1] != h_lr - p_lr:
        row_starts.append(h_lr - p_lr)
    col_starts = list(range(0, w_lr - p_lr + 1, stride_lr))
    if not col_starts or col_starts[-1] != w_lr - p_lr:
        col_starts.append(w_lr - p_lr)

    hsi_list = []
    msi_list = []
    up_list = []
    for r0 in row_starts:
        r1 = r0 + p_lr
        hr0 = r0 * ratio
        hr1 = hr0 + p_hr
        for c0 in col_starts:
            c1 = c0 + p_lr
            hc0 = c0 * ratio
            hc1 = hc0 + p_hr
            hsi_list.append(hsi_t[0, :, r0:r1, c0:c1])
            msi_list.append(msi_t[0, :, hr0:hr1, hc0:hc1])
            up_list.append(hsi_up[0, :, hr0:hr1, hc0:hc1])

    return (
        torch.stack(hsi_list, dim=0).contiguous(),
        torch.stack(msi_list, dim=0).contiguous(),
        torch.stack(up_list, dim=0).contiguous(),
    )


def estimate_blind_psf_miae(
    hsi_t: torch.Tensor,
    msi_t: torch.Tensor,
    srf_2d: torch.Tensor,
    *,
    ratio: int,
    downsample_mode: str = "system",
    sampling_offset: int = 0,
    max_iter: int = 5000,
    lr: float = 5e-5,
) -> tuple[torch.Tensor, float, float]:
    """Official `liuofficial/MIAE` Stage-1 `BlindNet` estimating PSF with known calibrated SRF fixed.

    Matches `MIAE/blind.py` (`ker_size = 2 * ratio - 1`, uniform init `1 / ker_size^2`,
    `Adam(lr=5e-5)`, `max_iter=5000`, L1 loss `sum(|Ylow - Zlow|)`, non-negative unit-sum
    projection after every step). Returns `(psf_conv_11kk, elapsed_sec, final_mean_l1)`.
    """
    dev = hsi_t.device
    _, hs_bands, h_lr, w_lr = hsi_t.shape
    _, ms_bands, h_hr, w_hr = msi_t.shape
    ker_size = max(3, 2 * int(ratio) - 1)
    if ker_size % 2 == 0:
        ker_size += 1

    t0 = time.perf_counter()
    # Known calibrated SRF projection of LR_HSI (clamped to [0, 1] per BlindNet.forward)
    srf_4d = srf_2d.view(ms_bands, hs_bands, 1, 1)
    y_low = torch.clamp(F.conv2d(hsi_t, srf_4d, None), 0.0, 1.0).detach()

    # Pre-pad and crop HR_MSI once so each BlindNet step is a single fused strided conv2d
    pad_top = ker_size // 2
    pad_bottom = ker_size - 1 - pad_top
    pad_left = ker_size // 2
    pad_right = ker_size - 1 - pad_left
    msi_bc = msi_t.contiguous().view(ms_bands, 1, h_hr, w_hr)
    if downsample_mode == "area":
        msi_pad = F.pad(msi_bc, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=0.0)
    else:
        msi_pad = _reflect_pad_2d(msi_bc, pad_left, pad_right, pad_top, pad_bottom)

    off = int(sampling_offset)
    end_h = off + (h_lr - 1) * int(ratio) + ker_size
    end_w = off + (w_lr - 1) * int(ratio) + ker_size
    msi_cropped = msi_pad[:, :, off:end_h, off:end_w].contiguous()

    psf_param = nn.Parameter(
        torch.full((1, 1, ker_size, ker_size), 1.0 / float(ker_size * ker_size), dtype=torch.float32, device=dev)
    )
    try:
        opt = optim.Adam([psf_param], lr=float(lr), fused=(dev.type == "cuda"))
    except Exception:
        opt = optim.Adam([psf_param], lr=float(lr))

    final_l1 = float("nan")
    n_elems = float(max(1, y_low.numel()))
    for _ in range(int(max_iter)):
        z_low = F.conv2d(
            msi_cropped,
            psf_param,
            bias=None,
            stride=(int(ratio), int(ratio)),
            padding=0,
            groups=1,
        ).view(1, ms_bands, h_lr, w_lr)
        z_low = torch.clamp(z_low, 0.0, 1.0)
        loss = torch.sum(torch.abs(y_low - z_low))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            psf_param.data.clamp_(0.0, 1.0)
            s = psf_param.data.sum()
            if float(s.item()) > 1e-12:
                psf_param.data.div_(s)
            else:
                psf_param.data.fill_(1.0 / float(ker_size * ker_size))
        final_l1 = float(loss.item()) / n_elems

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0
    return psf_param.detach().clone(), float(elapsed), float(final_l1)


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
    blind_max_iter: int = 5000,
    blind_lr: float = 5e-5,
    train_mode: str = "patch",
    patch_target_pixels: int = 40000,
    device: str = "auto",
    show_progress: bool = False,
):
    """HyperBench-facing MIAE reconstruction pipeline following official `liuofficial/MIAE`.

    When ``psf is None`` (HyperBench ``psf_given_to_methods="none"`` PSF-blind mode),
    automatically runs official Stage-1 ``BlindNet`` (with the known calibrated ``srf``
    held fixed) to estimate the spatial degradation kernel directly from ``(LR_HSI, HR_MSI)``.
    """
    meta = metadata or {}
    if srf is None:
        raise ValueError("MIAE requires a 2D SRF array (`inputs.srf`), got None.")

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

    I_HS = np.asarray(LR_HSI, dtype=np.float32)
    I_MS = np.asarray(HR_MSI, dtype=np.float32)
    srf_arr = np.asarray(srf, dtype=np.float32)

    h, w, hs_bands = I_HS.shape
    H, W, ms_bands = I_MS.shape
    ratio = int(meta.get("downsample_ratio", max(1, H // max(1, h))))
    downsample_mode = str(meta.get("downsample_mode", "system")).strip().lower()
    raw_off = meta.get("sampling_offset")
    sampling_offset = int(raw_off) if raw_off is not None else (ratio // 2 if downsample_mode == "system" else 0)

    resolved_edm = resolve_miae_edm_num(edm_num, meta, num_hsi_bands=hs_bands)

    t_train_start = time.perf_counter()

    hsi_t = torch.from_numpy(np.ascontiguousarray(np.transpose(I_HS, (2, 0, 1))[None, ...])).to(dev)
    msi_t = torch.from_numpy(np.ascontiguousarray(np.transpose(I_MS, (2, 0, 1))[None, ...])).to(dev)
    hsi_up = F.interpolate(hsi_t, size=(H, W), mode="bilinear", align_corners=False)

    srf_2d = torch.from_numpy(np.ascontiguousarray(srf_arr)).to(dev)

    blind_psf_estimated = psf is None
    blind_psf_time_sec = 0.0
    blind_psf_l1_loss = float("nan")
    if psf is None:
        psf_t, blind_psf_time_sec, blind_psf_l1_loss = estimate_blind_psf_miae(
            hsi_t,
            msi_t,
            srf_2d,
            ratio=ratio,
            downsample_mode=downsample_mode,
            sampling_offset=sampling_offset,
            max_iter=int(blind_max_iter),
            lr=float(blind_lr),
        )
        kh, kw = int(psf_t.shape[-2]), int(psf_t.shape[-1])
        ker_size = kh
    else:
        psf_arr = np.asarray(psf, dtype=np.float32)
        # Flip kernel in system mode so F.conv2d performs true mathematical 2D convolution
        psf_for_conv = psf_arr[::-1, ::-1].copy() if downsample_mode != "area" else psf_arr.copy()
        psf_t = torch.from_numpy(psf_for_conv[None, None, ...]).to(dev)
        kh, kw = int(psf_arr.shape[0]), int(psf_arr.shape[1])
        ker_size = kh

    model = AENet(hs_bands=hs_bands, ms_bands=ms_bands, edm_num=resolved_edm, stage=stage).to(dev)
    try:
        optimizer = optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=lam_C,
            fused=(dev.type == "cuda"),
        )
    except Exception:
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=lam_C)
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: max(0.0, 1.0 - max(0, epoch + 1 - 1000) / 9000.0),
    )

    max_safe_border = max(0, (min(h, w) - 1) // 2)
    raw_hs_border = math.ceil((ker_size - 1) / 2.0 / max(1, ratio))
    hs_border = min(raw_hs_border, max_safe_border)
    ms_border = hs_border * ratio

    spatial_weight = float(h * w)
    spectral_weight = float(H * W)

    # Official `liuofficial/MIAE` `net.train()` patch mini-batch recipe (`~40,000` HR pixels/step):
    # Ensure each LR patch retains at least a 3x3 interior after cropping `hs_border` on each side
    # (exact match to official `5*r` patch with `hs_border=1` -> `3x3` interior).
    p_lr = max(5, 2 * hs_border + 3)
    use_patch_training = (
        str(train_mode).strip().lower() == "patch"
        and p_lr < h
        and p_lr < w
        and (H == h * ratio)
        and (W == w * ratio)
    )

    model.train()
    iterator = range(int(max_iter))
    pbar = tqdm(iterator, desc="MIAE Training", ncols=80) if show_progress else iterator

    if use_patch_training:
        stride_lr = max(1, (p_lr * 3) // 5)
        p_hr = p_lr * ratio
        patches_hsi, patches_msi, patches_up = _extract_miae_gpu_patches(
            hsi_t,
            msi_t,
            hsi_up,
            p_lr=p_lr,
            stride_lr=stride_lr,
            ratio=ratio,
        )
        num_patches = int(patches_hsi.shape[0])
        patch_bs = max(1, min(num_patches, int(round(float(patch_target_pixels) / float(p_hr * p_hr)))))

        # Pre-transpose patch inputs to [N_patches, p_hr*p_hr, C] for fast cuBLAS F.linear
        patches_up_flat = patches_up.permute(0, 2, 3, 1).contiguous().view(num_patches, p_hr * p_hr, hs_bands)
        patches_msi_flat = patches_msi.permute(0, 2, 3, 1).contiguous().view(num_patches, p_hr * p_hr, ms_bands)
        patches_hsi_crop = (
            patches_hsi[:, :, hs_border:-hs_border, hs_border:-hs_border].contiguous()
            if hs_border > 0
            else patches_hsi
        )
        patches_msi_hwc_crop = (
            patches_msi.permute(0, 2, 3, 1)[:, ms_border:-ms_border, ms_border:-ms_border, :].contiguous()
            if ms_border > 0
            else patches_msi.permute(0, 2, 3, 1).contiguous()
        )

        # In system mode, interior LR pixels [hs_border : p_lr - hs_border] depend strictly on
        # HR pixels inside [0, p_hr], requiring ZERO reflect padding during patch training!
        pad_top = kh // 2
        pad_left = kw // 2
        n_int_lr = p_lr - 2 * hs_border
        hr_s_h = sampling_offset + hs_border * ratio - pad_top
        hr_s_w = sampling_offset + hs_border * ratio - pad_left
        hr_e_h = hr_s_h + (n_int_lr - 1) * ratio + kh
        hr_e_w = hr_s_w + (n_int_lr - 1) * ratio + kw
        direct_interior_conv = (
            downsample_mode != "area"
            and hs_border > 0
            and n_int_lr > 0
            and hr_s_h >= 0
            and hr_s_w >= 0
            and hr_e_h <= p_hr
            and hr_e_w <= p_hr
        )
        blur_down_patch = BlurDown(
            out_h=p_lr,
            out_w=p_lr,
            ratio=ratio,
            downsample_mode=downsample_mode,
            sampling_offset=sampling_offset,
        )

        # Shuffled epoch sampling on GPU (matches DataLoader(..., shuffle=True, drop_last=True))
        perm = torch.randperm(num_patches, device=dev)
        cursor = 0
        for _ in pbar:
            if cursor + patch_bs > num_patches:
                perm = torch.randperm(num_patches, device=dev)
                cursor = 0
            idx = perm[cursor : cursor + patch_bs]
            cursor += patch_bs

            up_b = patches_up_flat[idx].view(patch_bs * p_hr * p_hr, hs_bands)
            msi_b = patches_msi_flat[idx].view(patch_bs * p_hr * p_hr, ms_bands)
            hsi_tgt = patches_hsi_crop[idx]
            msi_tgt = patches_msi_hwc_crop[idx]

            X_flat = model.forward_flat(up_b, msi_b)
            Zhat_hwc = F.linear(X_flat, srf_2d, None).view(patch_bs, p_hr, p_hr, ms_bands)
            if ms_border > 0:
                dZ = Zhat_hwc[:, ms_border:-ms_border, ms_border:-ms_border, :] - msi_tgt
            else:
                dZ = Zhat_hwc - msi_tgt

            X_nchw = X_flat.view(patch_bs, p_hr, p_hr, hs_bands).permute(0, 3, 1, 2)
            if direct_interior_conv:
                X_sub = X_nchw[:, :, hr_s_h:hr_e_h, hr_s_w:hr_e_w].contiguous().view(
                    patch_bs * hs_bands, 1, hr_e_h - hr_s_h, hr_e_w - hr_s_w
                )
                Yhat_int = F.conv2d(X_sub, psf_t, bias=None, stride=(ratio, ratio), padding=0, groups=1).view(
                    patch_bs, hs_bands, n_int_lr, n_int_lr
                )
                dY = Yhat_int - hsi_tgt
            else:
                Yhat = blur_down_patch(X_nchw, psf_t, groups=hs_bands)
                dY = (
                    Yhat[:, :, hs_border:-hs_border, hs_border:-hs_border] - hsi_tgt
                    if hs_border > 0
                    else Yhat - hsi_tgt
                )

            loss_spatial = torch.sum(torch.mean(torch.abs(dY), dim=(2, 3))) * spatial_weight
            loss_spectral = torch.sum(torch.mean(torch.abs(dZ), dim=(1, 2))) * spectral_weight
            loss = lam_A * loss_spatial + lam_B * loss_spectral

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            model.edm.data.clamp_(0.0, 1.0)
            scheduler.step()

            if show_progress:
                pbar.set_postfix(loss=f"{float(loss.item()):.4f}")

        del patches_hsi, patches_msi, patches_up, patches_up_flat, patches_msi_flat
        del patches_hsi_crop, patches_msi_hwc_crop
        yu_flat = hsi_up[0].permute(1, 2, 0).contiguous().view(-1, hs_bands)
        z_flat = torch.from_numpy(np.ascontiguousarray(I_MS.reshape(-1, ms_bands))).to(dev)
    else:
        # Full-image fallback (for tiny unit-test scenes or explicit `train_mode="full"`)
        yu_flat = hsi_up[0].permute(1, 2, 0).contiguous().view(-1, hs_bands)
        z_flat = torch.from_numpy(np.ascontiguousarray(I_MS.reshape(-1, ms_bands))).to(dev)
        hsi_target = (
            hsi_t[:, :, hs_border:-hs_border, hs_border:-hs_border] if hs_border > 0 else hsi_t
        )
        msi_hwc_target = (
            z_flat.view(H, W, ms_bands)[ms_border:-ms_border, ms_border:-ms_border, :]
            if ms_border > 0
            else z_flat.view(H, W, ms_bands)
        )
        blur_down = BlurDown(
            out_h=h,
            out_w=w,
            ratio=ratio,
            downsample_mode=downsample_mode,
            sampling_offset=sampling_offset,
        )
        for _ in pbar:
            X_flat = model.forward_flat(yu_flat, z_flat)
            X_4d = X_flat.transpose(0, 1).contiguous().view(1, hs_bands, H, W)
            Yhat = blur_down(X_4d, psf_t, groups=hs_bands)
            Zhat_hwc = F.linear(X_flat, srf_2d, None).view(H, W, ms_bands)

            if hs_border > 0:
                dY = Yhat[:, :, hs_border:-hs_border, hs_border:-hs_border] - hsi_target
            else:
                dY = Yhat - hsi_target
            if ms_border > 0:
                dZ = Zhat_hwc[ms_border:-ms_border, ms_border:-ms_border, :] - msi_hwc_target
            else:
                dZ = Zhat_hwc - msi_hwc_target

            loss_spatial = torch.sum(torch.mean(torch.abs(dY), dim=(2, 3))) * spatial_weight
            loss_spectral = torch.sum(torch.mean(torch.abs(dZ), dim=(0, 1))) * spectral_weight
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
        _ = model.forward_flat(yu_flat, z_flat)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        t_inf_start = time.perf_counter()
        X_pred_flat = model.forward_flat(yu_flat, z_flat)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        inference_time = time.perf_counter() - t_inf_start

    peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2)
        if dev.type == "cuda"
        else float("nan")
    )

    SR_image = X_pred_flat.view(H, W, hs_bands).detach().cpu().numpy()
    SR_image = np.clip(SR_image, 0.0, 1.0).astype(np.float32)

    stats: dict[str, Any] = {
        "framework": "pytorch",
        "edm_num": int(resolved_edm),
        "stage": int(stage),
        "max_iter": int(max_iter),
        "blind_psf_estimated": bool(blind_psf_estimated),
        "blind_psf_kernel_size": int(ker_size),
        "blind_psf_time_sec": float(blind_psf_time_sec),
        "blind_psf_l1_loss": float(blind_psf_l1_loss),
        "training_time_sec": float(training_time),
        "inference_time_sec": float(inference_time),
        "num_parameters": int(num_params),
        "flops": int(flops),
        "macs": int(macs),
        "gpu_baseline_memory_mb": float(baseline_mem_mb),
        "gpu_memory_mb": float(peak_mem_mb),
        "gpu_peak_memory_mb": float(peak_mem_mb),
    }

    del model, optimizer, scheduler, hsi_t, msi_t, hsi_up, yu_flat, z_flat, srf_2d, psf_t, X_pred_flat
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)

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
