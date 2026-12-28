# Author: Ritik Shah

"""
SDP (Spectral Diffusion Prior for Unsupervised HSI Super-Resolution) + HyperBench v0.2 pipeline.

Reference:
    J. Liu, Z. Wu, and L. Xiao,
    "A Spectral Diffusion Prior for Unsupervised Hyperspectral Image Super-Resolution,"
    IEEE Transactions on Geoscience and Remote Sensing (TGRS), vol. 62, 2024.

Matches the official `liuofficial/SDP` two-stage algorithm and per-scene hyperparameters:
- Stage 1 (`train_sdm`): 30,000 updates, `batch_size=512, lr=1e-2, weight_decay=1e-6,
  layers=5` (4 hidden + 1 output), `hidden=512, timesteps=1000`, `xavier_normal_`
  weight initialization, linear beta schedule, and `EMA(decay=0.999)` shadow weights.
- Stage 2 (`reconstruct_hsi`): 1,000 reverse diffusion timesteps from `torch.ones`
  initialization, `inner_K=3`, `lam_A=0.1, lam_B=1.0, lam_C=1e-6, gamma=1e-3`,
  `EMA(decay=0.9)` output averaging, and `sdp_lr = 0.0025` on DC Mall vs. `0.001`
  on Pavia University, Pavia Center, Botswana, and KSC.

Key v0.2 improvements (mathematically identical optimization):
1. Symmetric/reflect-padded flipped-kernel `BlurDown` matching HyperBench v0.2's
   `downsample_mode="system"` (`offset = sampling_offset`), with legacy
   zero-padded fallback when `downsample_mode="area"`.
2. Broadcasts uniform scalar reverse-diffusion timestep conditioning `(1, C)`
   instead of recomputing `765,952` identical time embeddings per inner step,
   and supports exact per-pixel gradient chunking (`pixel_chunk_size=400_000`)
   so full-scene Pavia Center (`1088 x 704`) never exceeds ~9 GB VRAM on L4.
3. Reports GPU-synchronized timings (`training_time_sec = sdm + sdp`, separate
   `sdm_training_time_sec`, `sdp_optimization_time_sec`, and single-step
   `inference_time_sec`), true peak CUDA memory, and FLOPs (`fvcore` with exact
   analytical fallback).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import gc
import math
from pathlib import Path
import sys
import time
from typing import Any, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
from tqdm import trange

from hyperbench import (
    BenchmarkConfig,
    DegradationSpec,
    PipelineAdapter,
    load_benchmark_config,
    run_benchmark,
)


SCENE_PAPER_SDP_LR = {
    "dc_mall": 0.0025,
    "ksc": 0.001,
    "pavia_university": 0.001,
    "pavia_center": 0.001,
    "botswana": 0.001,
    "houston": 0.001,
}

_BANDS_TO_SCENE = {
    191: "dc_mall",
    176: "ksc",
    103: "pavia_university",
    102: "pavia_center",
    145: "botswana",
    48: "houston",
}


def resolve_sdp_lr(
    sdp_lr: float | str | None,
    metadata: Optional[dict],
    num_hsi_bands: int,
) -> float:
    """Resolve per-scene Stage-2 learning rate when ``sdp_lr='paper_auto'``."""
    if isinstance(sdp_lr, (int, float)) and float(sdp_lr) > 0:
        return float(sdp_lr)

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

    if alias in SCENE_PAPER_SDP_LR:
        return SCENE_PAPER_SDP_LR[alias]

    by_bands = _BANDS_TO_SCENE.get(int(num_hsi_bands))
    if by_bands in SCENE_PAPER_SDP_LR:
        return SCENE_PAPER_SDP_LR[by_bands]

    return 0.001


def linear_beta_schedule(timesteps: int) -> torch.Tensor:
    scale = 1000.0 / float(max(1, int(timesteps)))
    beta_start = min(scale * 0.0001, 0.5)
    beta_end = min(scale * 0.02, 0.999)
    if beta_start >= beta_end:
        beta_start = min(0.0001, 0.5 * beta_end)
    return torch.linspace(beta_start, beta_end, int(timesteps), dtype=torch.float64)


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device)
        / max(1, half)
    )
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class Activation(Enum):
    none = "none"
    relu = "relu"
    lrelu = "lrelu"
    silu = "silu"
    tanh = "tanh"

    def get_act(self) -> nn.Module:
        if self == Activation.none:
            return nn.Identity()
        if self == Activation.relu:
            return nn.ReLU()
        if self == Activation.lrelu:
            return nn.LeakyReLU(negative_slope=0.2)
        if self == Activation.silu:
            return nn.SiLU()
        if self == Activation.tanh:
            return nn.Tanh()
        raise NotImplementedError(self)


@dataclass
class MLPSkipNetConfig:
    num_channels: int
    skip_layers: Tuple[int, ...]
    num_hid_channels: int
    num_layers: int
    num_time_emb_channels: int = 64
    activation: Activation = Activation.silu
    use_norm: bool = True
    condition_bias: float = 1.0
    dropout: float = 0.0
    last_act: Activation = Activation.none
    num_time_layers: int = 2
    time_last_act: bool = False

    def make_model(self) -> "MLPSkipNet":
        return MLPSkipNet(self)


class MLPLNAct(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm: bool,
        use_cond: bool,
        activation: Activation,
        cond_channels: int,
        condition_bias: float = 0.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.activation = activation
        self.condition_bias = condition_bias
        self.use_cond = use_cond

        self.linear = nn.Linear(in_channels, out_channels)
        self.act = activation.get_act()
        if self.use_cond:
            self.linear_emb = nn.Linear(cond_channels, out_channels)
            self.cond_layers = nn.Sequential(self.act, self.linear_emb)
        self.norm = nn.LayerNorm(out_channels) if norm else nn.Identity()
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.init_weights()

    def init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                if self.activation in (Activation.relu, Activation.silu):
                    init.kaiming_normal_(module.weight, a=0, nonlinearity="relu")
                elif self.activation == Activation.lrelu:
                    init.kaiming_normal_(module.weight, a=0.2, nonlinearity="leaky_relu")

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.linear(x)
        if self.use_cond and cond is not None:
            c = self.cond_layers(cond)
            x = x * (self.condition_bias + c) + c
            x = self.norm(x)
        else:
            x = self.norm(x)
        x = self.act(x)
        return self.dropout(x)


class MLPSkipNet(nn.Module):
    def __init__(self, conf: MLPSkipNetConfig):
        super().__init__()
        self.conf = conf

        time_layers = []
        for i in range(conf.num_time_layers):
            a = conf.num_time_emb_channels if i == 0 else conf.num_channels
            b = conf.num_channels
            time_layers.append(nn.Linear(a, b))
            if i < conf.num_time_layers - 1 or conf.time_last_act:
                time_layers.append(conf.activation.get_act())
        self.time_embed = nn.Sequential(*time_layers)

        self.layers = nn.ModuleList([])
        for i in range(conf.num_layers):
            if i == 0:
                act, norm, cond = conf.activation, conf.use_norm, True
                a, b = conf.num_channels, conf.num_hid_channels
                dropout = conf.dropout
            elif i == conf.num_layers - 1:
                act, norm, cond = Activation.none, False, False
                a, b = conf.num_hid_channels, conf.num_channels
                dropout = 0.0
            else:
                act, norm, cond = conf.activation, conf.use_norm, True
                a, b = conf.num_hid_channels, conf.num_hid_channels
                dropout = conf.dropout

            if i in conf.skip_layers:
                a += conf.num_channels

            self.layers.append(
                MLPLNAct(
                    a,
                    b,
                    norm=norm,
                    activation=act,
                    cond_channels=conf.num_channels,
                    use_cond=cond,
                    condition_bias=conf.condition_bias,
                    dropout=dropout,
                )
            )
        self.last_act = conf.last_act.get_act()

    def precompute_timestep_weights(self, t_one: torch.Tensor) -> list[dict[str, Any]]:
        """Algebraically fold scalar timestep conditioning into linear weights for frozen eval-mode SDP.

        Since `((x @ W^T + b) * (bias + c)) + c == x @ (W * s^T)^T + (b * s + c)` with `s = bias + c`
        and `Linear([h; x]) == Linear_h(h) + Linear_x(x)`, folding once per timestep eliminates all
        per-pixel `torch.cat([h, x])` copies and `x * (bias + c) + c` HBM round-trips identically.
        """
        with torch.no_grad():
            t_emb = timestep_embedding(t_one, self.conf.num_time_emb_channels)
            cond = self.time_embed(t_emb)
            folded: list[dict[str, Any]] = []
            c_in_skip = int(self.conf.num_channels)
            for i, layer in enumerate(self.layers):
                w = layer.linear.weight
                b = layer.linear.bias
                if layer.use_cond:
                    c = layer.cond_layers(cond).squeeze(0)
                    s = layer.condition_bias + c
                    w_eff = w * s[:, None]
                    b_eff = (b * s + c) if b is not None else c
                else:
                    w_eff = w
                    b_eff = b
                is_skip = i in self.conf.skip_layers
                if is_skip:
                    hid_dim = int(w_eff.shape[1]) - c_in_skip
                    w_h = w_eff[:, :hid_dim].contiguous()
                    w_x = w_eff[:, hid_dim:].contiguous()
                else:
                    w_h = w_eff.contiguous()
                    w_x = None
                ln_w = layer.norm.weight if isinstance(layer.norm, nn.LayerNorm) else None
                ln_b = layer.norm.bias if isinstance(layer.norm, nn.LayerNorm) else None
                ln_eps = float(layer.norm.eps) if isinstance(layer.norm, nn.LayerNorm) else 1e-5
                folded.append(
                    {
                        "is_skip": is_skip,
                        "w_h": w_h,
                        "w_x": w_x,
                        "b": b_eff.contiguous() if b_eff is not None else None,
                        "ln_w": ln_w,
                        "ln_b": ln_b,
                        "ln_eps": ln_eps,
                        "use_silu": isinstance(layer.act, nn.SiLU),
                    }
                )
            return folded

    @staticmethod
    def forward_folded(x: torch.Tensor, folded: list[dict[str, Any]]) -> torch.Tensor:
        """Exact frozen-eval forward pass using pre-folded per-timestep weights (zero torch.cat)."""
        h = x
        for spec in folded:
            if spec["is_skip"]:
                h = F.linear(h, spec["w_h"], spec["b"]) + F.linear(x, spec["w_x"], None)
            else:
                h = F.linear(h, spec["w_h"], spec["b"])
            if spec["ln_w"] is not None:
                h = F.layer_norm(h, (h.shape[-1],), spec["ln_w"], spec["ln_b"], spec["ln_eps"])
            if spec["use_silu"]:
                h = F.silu(h)
        return h

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        t_emb = timestep_embedding(t, self.conf.num_time_emb_channels)
        cond = self.time_embed(t_emb)
        h = x
        for i, layer in enumerate(self.layers):
            if i in self.conf.skip_layers:
                h = torch.cat([h, x], dim=1)
            h = layer(h, cond=cond)
        return self.last_act(h)


class GaussianDiffusion:
    def __init__(self, denoise_fn: nn.Module, timesteps: int = 1000):
        self.denoise_fn = denoise_fn
        self.timesteps = int(timesteps)
        betas = linear_beta_schedule(self.timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
        batch_size = t.shape[0]
        out = a.to(t.device).gather(0, t).float()
        return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        s1 = self._extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        s2 = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return s1 * x_start + s2 * noise

    def train_losses(self, x_start: torch.Tensor) -> torch.Tensor:
        t = torch.randint(0, self.timesteps, (x_start.shape[0],), device=x_start.device).long()
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise=noise)
        predicted_noise = self.denoise_fn(x_noisy, t)
        return F.mse_loss(noise, predicted_noise)


class SpecDiffusionNet(nn.Module):
    def __init__(self, bands: int, layers: int, hidden: int, timesteps: int):
        super().__init__()
        self.timesteps = int(timesteps)
        self.net = MLPSkipNetConfig(
            num_channels=int(bands),
            skip_layers=tuple(range(1, int(layers))),
            num_hid_channels=int(hidden),
            num_layers=int(layers),
            num_time_emb_channels=64,
            activation=Activation.silu,
            dropout=0.001,
        ).make_model()
        self.diff = GaussianDiffusion(self.net, self.timesteps)
        self._init_weights()

    def _init_weights(self) -> None:
        """Match official `SDP.py` `SpecDiffusionNet._init_weights()` (`xavier_normal_` + zero bias)."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                init.xavier_normal_(m.weight.data)
                if m.bias is not None:
                    init.constant_(m.bias.data, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.diff.train_losses(x)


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
    """Spatial degradation operator for SDP's data-fidelity term."""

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
        self.shift = int(sampling_offset) if sampling_offset is not None else (self.ratio // 2)

    def __call__(self, x: torch.Tensor, psf_conv: torch.Tensor, groups: int) -> torch.Tensor:
        shared_psf = int(psf_conv.shape[0]) == 1
        kh, kw = int(psf_conv.shape[-2]), int(psf_conv.shape[-1])
        r = self.ratio
        b_sz, c_in, h_in, w_in = x.shape
        x_work = x.contiguous().view(b_sz * c_in, 1, h_in, w_in) if shared_psf else x
        conv_groups = 1 if shared_psf else groups

        if self.downsample_mode == "area":
            pad_h = (kh - 1) // 2
            pad_w = (kw - 1) // 2
            padded_a = F.pad(x_work, (pad_w, pad_w, pad_h, pad_h), mode="constant", value=0.0)
            sh = r // 2
            n_rows = min(self.out_h, max(0, (h_in - sh + r - 1) // r))
            n_cols = min(self.out_w, max(0, (w_in - sh + r - 1) // r))
            end_h = sh + (n_rows - 1) * r + kh
            end_w = sh + (n_cols - 1) * r + kw
            out = F.conv2d(padded_a[:, :, sh:end_h, sh:end_w], psf_conv, None, (r, r), 0, groups=conv_groups)
            return out.view(b_sz, c_in, out.shape[-2], out.shape[-1]) if shared_psf else out

        pad_top = kh // 2
        pad_bottom = kh - 1 - pad_top
        pad_left = kw // 2
        pad_right = kw - 1 - pad_left

        if pad_top > 0 or pad_bottom > 0 or pad_left > 0 or pad_right > 0:
            padded = _reflect_pad_2d(x_work, pad_left, pad_right, pad_top, pad_bottom)
        else:
            padded = x_work

        off = self.shift
        n_rows = min(self.out_h, max(0, (h_in - off + r - 1) // r))
        n_cols = min(self.out_w, max(0, (w_in - off + r - 1) // r))
        if n_rows <= 0 or n_cols <= 0:
            blurred = F.conv2d(padded, psf_conv, None, (1, 1), 0, groups=conv_groups)
            out = blurred[:, :, off : off + self.out_h * r : r, off : off + self.out_w * r : r]
            return out.view(b_sz, c_in, out.shape[-2], out.shape[-1]) if shared_psf else out

        end_h = off + (n_rows - 1) * r + kh
        end_w = off + (n_cols - 1) * r + kw
        cropped = padded[:, :, off:end_h, off:end_w]
        out = F.conv2d(cropped, psf_conv, None, (r, r), 0, groups=conv_groups)
        return out.view(b_sz, c_in, out.shape[-2], out.shape[-1]) if shared_psf else out


@dataclass
class SDMConfig:
    epochs: int = 30000
    lr: float = 0.01
    weight_decay: float = 1e-6
    ema_decay: float = 0.999
    batch_size: int = 512
    layers: int = 5
    hidden: int = 512
    timesteps: int = 1000


def train_sdm(
    spec_matrix: torch.Tensor,
    cfg: SDMConfig,
    device: torch.device,
    *,
    show_progress: bool = False,
) -> SpecDiffusionNet:
    net = SpecDiffusionNet(
        spec_matrix.size(1),
        cfg.layers,
        cfg.hidden,
        cfg.timesteps,
    ).to(device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    try:
        opt = torch.optim.Adam(
            net.parameters(),
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            fused=(device.type == "cuda"),
        )
    except Exception:
        opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda i: 0.001 * max(1000.0 - i / 10.0, 1.0),
    )

    spec_matrix = spec_matrix.to(device)
    n_pix = int(spec_matrix.size(0))
    bs = int(cfg.batch_size) if cfg.batch_size else n_pix

    ema_decay = float(cfg.ema_decay)
    ema_alpha = 1.0 - ema_decay
    tracked_params = [param for _, param in net.named_parameters() if param.requires_grad]
    shadow_list = [param.detach().clone() for param in tracked_params]
    has_foreach = hasattr(torch, "_foreach_mul_") and hasattr(torch, "_foreach_add_")

    net.train()
    iterator = trange(cfg.epochs, desc="SDM", dynamic_ncols=True) if show_progress else range(cfg.epochs)
    for _ in iterator:
        idx = torch.randint(0, n_pix, (bs,), device=device)
        loss = net(spec_matrix[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        with torch.no_grad():
            if has_foreach:
                torch._foreach_mul_(shadow_list, ema_decay)
                torch._foreach_add_(shadow_list, [p.data for p in tracked_params], alpha=ema_alpha)
            else:
                for sh_t, p in zip(shadow_list, tracked_params):
                    sh_t.mul_(ema_decay).add_(p.data, alpha=ema_alpha)
        if show_progress:
            iterator.set_postfix(loss=f"{float(loss.item()):.3e}")  # type: ignore[attr-defined]

    with torch.no_grad():
        for sh_t, p in zip(shadow_list, tracked_params):
            p.data.copy_(sh_t)

    net.eval()
    for p in net.parameters():
        p.requires_grad = False
    return net


def _sdp_folded_5layer_eager(
    xt: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    ln0_w: torch.Tensor,
    ln0_b: torch.Tensor,
    w1_h: torch.Tensor,
    w1_x: torch.Tensor,
    b1: torch.Tensor,
    ln1_w: torch.Tensor,
    ln1_b: torch.Tensor,
    w2_h: torch.Tensor,
    w2_x: torch.Tensor,
    b2: torch.Tensor,
    ln2_w: torch.Tensor,
    ln2_b: torch.Tensor,
    w3_h: torch.Tensor,
    w3_x: torch.Tensor,
    b3: torch.Tensor,
    ln3_w: torch.Tensor,
    ln3_b: torch.Tensor,
    w4_h: torch.Tensor,
    w4_x: torch.Tensor,
    b4: torch.Tensor,
) -> torch.Tensor:
    """Pure-tensor 5-layer folded MLPSkipNet forward (Triton-fusable via torch.compile)."""
    d0 = (w0.shape[0],)
    h = F.silu(F.layer_norm(F.linear(xt, w0, b0), d0, ln0_w, ln0_b, 1e-5))
    h = F.silu(F.layer_norm(F.linear(h, w1_h, b1) + F.linear(xt, w1_x, None), d0, ln1_w, ln1_b, 1e-5))
    h = F.silu(F.layer_norm(F.linear(h, w2_h, b2) + F.linear(xt, w2_x, None), d0, ln2_w, ln2_b, 1e-5))
    h = F.silu(F.layer_norm(F.linear(h, w3_h, b3) + F.linear(xt, w3_x, None), d0, ln3_w, ln3_b, 1e-5))
    return F.linear(h, w4_h, b4) + F.linear(xt, w4_x, None)


_SDP_COMPILED_5LAYER: Any = None


def _get_sdp_5layer_fn(use_compile: bool):
    global _SDP_COMPILED_5LAYER
    if not use_compile:
        return _sdp_folded_5layer_eager
    if _SDP_COMPILED_5LAYER is None:
        try:
            _SDP_COMPILED_5LAYER = torch.compile(_sdp_folded_5layer_eager)
        except Exception:
            _SDP_COMPILED_5LAYER = _sdp_folded_5layer_eager
    return _SDP_COMPILED_5LAYER


def _pack_5layer_args(folded: list[dict[str, Any]]) -> Optional[tuple[torch.Tensor, ...]]:
    if len(folded) != 5:
        return None
    if not (
        (not folded[0]["is_skip"])
        and all(folded[i]["is_skip"] for i in (1, 2, 3, 4))
        and all(folded[i]["ln_w"] is not None and folded[i]["use_silu"] for i in (0, 1, 2, 3))
        and folded[4]["ln_w"] is None
        and (not folded[4]["use_silu"])
    ):
        return None
    return (
        folded[0]["w_h"], folded[0]["b"], folded[0]["ln_w"], folded[0]["ln_b"],
        folded[1]["w_h"], folded[1]["w_x"], folded[1]["b"], folded[1]["ln_w"], folded[1]["ln_b"],
        folded[2]["w_h"], folded[2]["w_x"], folded[2]["b"], folded[2]["ln_w"], folded[2]["ln_b"],
        folded[3]["w_h"], folded[3]["w_x"], folded[3]["b"], folded[3]["ln_w"], folded[3]["ln_b"],
        folded[4]["w_h"], folded[4]["w_x"], folded[4]["b"],
    )


def reconstruct_hsi(
    sdm: SpecDiffusionNet,
    hsi_lr: torch.Tensor,
    msi_hr: torch.Tensor,
    psf_hs: torch.Tensor,
    srf_t: torch.Tensor,
    ratio: int,
    *,
    downsample_mode: str = "system",
    sampling_offset: Optional[int] = None,
    lam_A: float = 0.1,
    lam_B: float = 1.0,
    gamma: float = 1e-3,
    inner_K: int = 3,
    lr: float = 1e-3,
    ema_decay: float = 0.9,
    pixel_chunk_size: int = 400_000,
    device: torch.device,
    show_progress: bool = False,
) -> torch.Tensor:
    C_hs, H_lr, W_lr = int(hsi_lr.shape[1]), int(hsi_lr.shape[2]), int(hsi_lr.shape[3])
    H, W = int(msi_hr.shape[1]), int(msi_hr.shape[2])
    n_pixels = H * W

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # Match official `SDP.py` Target.__init__ (`torch.ones`) + `EMA(model, 0.9)`
    img = torch.ones(1, C_hs, H, W, device=device, requires_grad=True)
    img_ema = img.detach().clone()
    ema_d = float(ema_decay)
    ema_a = 1.0 - ema_d
    try:
        opt = torch.optim.Adam([img], lr=lr, weight_decay=1e-6, fused=(device.type == "cuda"))
    except Exception:
        opt = torch.optim.Adam([img], lr=lr, weight_decay=1e-6)
    blur = BlurDown(
        out_h=H_lr,
        out_w=W_lr,
        ratio=ratio,
        downsample_mode=downsample_mode,
        sampling_offset=sampling_offset,
    )

    def data_fidelity(x_in: torch.Tensor) -> torch.Tensor:
        y = blur(x_in, psf_hs, C_hs)[..., :H_lr, :W_lr]
        z = F.conv2d(x_in, srf_t)
        return lam_A * F.mse_loss(y, hsi_lr, reduction="sum") + lam_B * F.mse_loss(
            z.squeeze(0), msi_hr, reduction="sum"
        )

    iterator = (
        trange(sdm.timesteps, desc="SDP", dynamic_ncols=True)
        if show_progress
        else range(sdm.timesteps)
    )

    sqrt_ac = sdm.diff.sqrt_alphas_cumprod.to(device).float()
    sqrt_omac = sdm.diff.sqrt_one_minus_alphas_cumprod.to(device).float()
    all_timesteps = torch.arange(sdm.timesteps, device=device, dtype=torch.long)
    use_compile_5 = device.type == "cuda"
    fn_5layer = _get_sdp_5layer_fn(use_compile_5)

    def _run_denoise(xt_in: torch.Tensor, folded: list[dict[str, Any]], packed: Optional[tuple[torch.Tensor, ...]]) -> torch.Tensor:
        nonlocal fn_5layer
        if packed is not None:
            try:
                return fn_5layer(xt_in, *packed)
            except Exception:
                fn_5layer = _sdp_folded_5layer_eager
                return fn_5layer(xt_in, *packed)
        return MLPSkipNet.forward_folded(xt_in, folded)

    for step_idx in iterator:
        t_idx = sdm.timesteps - 1 - step_idx
        t_one = all_timesteps[t_idx : t_idx + 1]
        s1 = sqrt_ac[t_idx]
        s2 = sqrt_omac[t_idx]

        # Fold timestep conditioning into linear weights ONCE per timestep (shared across inner_K steps)
        folded = sdm.net.precompute_timestep_weights(t_one)
        packed = _pack_5layer_args(folded)

        loss_acc = 0.0
        for _ in range(inner_K):
            opt.zero_grad(set_to_none=True)

            if pixel_chunk_size and n_pixels > pixel_chunk_size:
                # Exact gradient accumulation across pixel chunks for large scenes (e.g. Pavia Center)
                fid_loss = data_fidelity(img)
                fid_loss.backward()
                total_loss_val = float(fid_loss.item()) if show_progress else 0.0

                spec_detached = img.detach().view(C_hs, n_pixels).transpose(0, 1)
                grad_spec = torch.empty_like(spec_detached)

                for p0 in range(0, n_pixels, pixel_chunk_size):
                    p1 = min(n_pixels, p0 + pixel_chunk_size)
                    chunk = spec_detached[p0:p1].detach().requires_grad_(True)
                    noise_c = torch.randn_like(chunk)
                    xt_c = s1 * chunk + s2 * noise_c
                    eps_c = _run_denoise(xt_c, folded, packed)
                    diff_loss_c = gamma * F.mse_loss(eps_c, noise_c, reduction="sum")
                    (g_c,) = torch.autograd.grad(diff_loss_c, chunk)
                    grad_spec[p0:p1] = g_c
                    if show_progress:
                        total_loss_val += float(diff_loss_c.item())

                grad_x = grad_spec.transpose(0, 1).view(1, C_hs, H, W)
                assert img.grad is not None
                img.grad.add_(grad_x)
                opt.step()
                img.data.clamp_(0.0, 1.0)
                with torch.no_grad():
                    img_ema.mul_(ema_d).add_(img.data, alpha=ema_a)
                if show_progress:
                    loss_acc += total_loss_val
            else:
                spec = img.view(C_hs, n_pixels).transpose(0, 1)
                noise = torch.randn_like(spec)
                xt = s1 * spec + s2 * noise
                eps = _run_denoise(xt, folded, packed)
                loss = data_fidelity(img) + gamma * F.mse_loss(eps, noise, reduction="sum")
                loss.backward()
                opt.step()
                img.data.clamp_(0.0, 1.0)
                with torch.no_grad():
                    img_ema.mul_(ema_d).add_(img.data, alpha=ema_a)
                if show_progress:
                    loss_acc += float(loss.item())

        if show_progress:
            iterator.set_postfix(loss=f"{loss_acc / max(1, inner_K):7.3e}")  # type: ignore[attr-defined]

    return img_ema.detach().squeeze(0)


class SDPForwardWrapper(nn.Module):
    """Single reverse-step wrapper used for FLOPs and single-step inference profiling."""

    def __init__(
        self,
        sdm: SpecDiffusionNet,
        psf_hs: torch.Tensor,
        srf_t: torch.Tensor,
        ratio: int,
        downsample_mode: str = "system",
        sampling_offset: int = 0,
    ):
        super().__init__()
        self.sdm = sdm
        self.psf_hs = psf_hs
        self.srf_t = srf_t
        self.ratio = int(ratio)
        self.downsample_mode = downsample_mode
        self.sampling_offset = int(sampling_offset)

    def forward(self, hsi_lr: torch.Tensor, msi_hr: torch.Tensor) -> torch.Tensor:
        B, C_hs, h_lr, w_lr = hsi_lr.shape
        _, _, h_hr, w_hr = msi_hr.shape
        blur = BlurDown(
            out_h=int(h_lr),
            out_w=int(w_lr),
            ratio=self.ratio,
            downsample_mode=self.downsample_mode,
            sampling_offset=self.sampling_offset,
        )
        img = torch.rand(B, C_hs, h_hr, w_hr, device=hsi_lr.device)
        x = img.clamp(0.0, 1.0)
        spec = x.view(B, C_hs, -1).transpose(1, 2).reshape(-1, C_hs)
        noise = torch.randn_like(spec)
        t_one = torch.tensor([int(self.sdm.timesteps // 2)], dtype=torch.long, device=hsi_lr.device)
        xt = self.sdm.diff.q_sample(spec, t_one.expand(spec.size(0)), noise)
        eps = self.sdm.diff.denoise_fn(xt, t_one)
        y_pred = blur(x, self.psf_hs, int(C_hs))[..., :h_lr, :w_lr]
        z_pred = F.conv2d(x, self.srf_t)
        return eps, y_pred, z_pred


def _count_sdp_step_flops_analytical(
    sdm: SpecDiffusionNet,
    psf_shape: tuple[int, int],
    c_hs: int,
    c_ms: int,
    h_hr: int,
    w_hr: int,
) -> int:
    pixels = int(h_hr) * int(w_hr)
    mlp_macs_per_pixel = 0
    for layer in sdm.net.layers:
        mlp_macs_per_pixel += layer.linear.in_features * layer.linear.out_features
    kh, kw = psf_shape
    blur_macs = pixels * c_hs * kh * kw
    srf_macs = pixels * c_hs * c_ms
    return int(pixels * mlp_macs_per_pixel + blur_macs + srf_macs)


def compute_flops_sdp(
    wrapper: SDPForwardWrapper,
    hsi_lr_infer: torch.Tensor,
    msi_hr_infer: torch.Tensor,
    psf_shape: tuple[int, int],
) -> tuple[int, int]:
    """Return ``(true_flops, macs)`` where ``true_flops = 2 * macs`` matches TF's float_operation profiler."""
    try:
        from fvcore.nn import FlopCountAnalysis  # type: ignore

        wrapper.eval()
        with torch.no_grad():
            macs = int(FlopCountAnalysis(wrapper, (hsi_lr_infer, msi_hr_infer)).total())
    except Exception:
        _, c_hs, _, _ = hsi_lr_infer.shape
        _, c_ms, h_hr, w_hr = msi_hr_infer.shape
        macs = _count_sdp_step_flops_analytical(
            wrapper.sdm,
            psf_shape=psf_shape,
            c_hs=int(c_hs),
            c_ms=int(c_ms),
            h_hr=int(h_hr),
            w_hr=int(w_hr),
        )
    return int(2 * macs), int(macs)


def estimate_blind_psf_sdp(
    hsi_lr_t: torch.Tensor,
    msi_hr_t: torch.Tensor,
    srf_t: torch.Tensor,
    *,
    ratio: int,
    downsample_mode: str = "system",
    sampling_offset: int = 0,
    max_iter: int = 5000,
    lr: float = 1e-5,
) -> tuple[torch.Tensor, float, float]:
    """Official `liuofficial/SDP` Stage-1 `BlindNet` estimating PSF with known calibrated SRF fixed.

    Matches `SDP/blind.py` (`ker_size = 2 * ratio - 1`, uniform init `1 / ker_size^2`,
    `Adam(lr=1e-5)`, `max_iter=5000`, L1 loss `sum(|Ylow - Zlow|)`, non-negative unit-sum
    projection after every step). Returns `(psf_conv_11kk, elapsed_sec, final_mean_l1)`.
    """
    dev = hsi_lr_t.device
    _, _, h_lr, w_lr = hsi_lr_t.shape
    c_ms, h_hr, w_hr = msi_hr_t.shape
    ker_size = max(3, 2 * int(ratio) - 1)
    if ker_size % 2 == 0:
        ker_size += 1

    t0 = time.perf_counter()
    y_low = torch.clamp(F.conv2d(hsi_lr_t, srf_t, None), 0.0, 1.0).detach()

    pad_top = ker_size // 2
    pad_bottom = ker_size - 1 - pad_top
    pad_left = ker_size // 2
    pad_right = ker_size - 1 - pad_left
    msi_bc = msi_hr_t.contiguous().view(c_ms, 1, h_hr, w_hr)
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
        opt = torch.optim.Adam([psf_param], lr=float(lr), fused=(dev.type == "cuda"))
    except Exception:
        opt = torch.optim.Adam([psf_param], lr=float(lr))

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
        ).view(1, c_ms, h_lr, w_lr)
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
    sdm_epochs: int = 30000,
    sdm_lr: float = 1e-2,
    sdm_weight_decay: float = 1e-6,
    sdm_ema_decay: float = 0.999,
    sdm_batch_size: int = 512,
    sdm_layers: int = 5,
    sdm_hidden: int = 512,
    timesteps: int = 1000,
    sdp_lr: float | str | None = "paper_auto",
    sdp_ema_decay: float = 0.9,
    inner_K: int = 3,
    lam_A: float = 0.1,
    lam_B: float = 1.0,
    lam_gamma: float = 1e-3,
    blind_max_iter: int = 5000,
    blind_lr: float = 1e-5,
    pixel_chunk_size: int = 400_000,
    device: str = "auto",
    show_progress: bool = False,
):
    """HyperBench-facing SDP reconstruction pipeline.

    When ``psf is None`` (HyperBench ``psf_given_to_methods="none"`` PSF-blind mode),
    automatically runs official ``SDP/blind.py`` ``BlindNet`` (with the known calibrated
    ``srf`` held fixed) to estimate the spatial degradation kernel directly from
    ``(LR_HSI, HR_MSI)``.
    """
    meta = metadata or {}
    if srf is None:
        raise ValueError("SDP requires a 2D SRF array (`inputs.srf`), got None.")

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    if dev.type == "cuda":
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

    h_lr, w_lr, c_hs = lr_hsi_np.shape
    h_hr, w_hr, c_ms = hr_msi_np.shape
    ratio = int(meta.get("downsample_ratio", max(1, h_hr // max(1, h_lr))))
    downsample_mode = str(meta.get("downsample_mode", "system")).strip().lower()
    raw_off = meta.get("sampling_offset")
    sampling_offset = int(raw_off) if raw_off is not None else (ratio // 2 if downsample_mode == "system" else 0)
    resolved_sdp_lr = resolve_sdp_lr(sdp_lr, meta, num_hsi_bands=c_hs)

    # Prepare tensors
    spec_matrix = torch.from_numpy(np.ascontiguousarray(lr_hsi_np.reshape(-1, c_hs))).to(dev)
    hsi_lr_t = torch.from_numpy(np.ascontiguousarray(lr_hsi_np.transpose(2, 0, 1))[None, ...]).to(dev)
    msi_hr_t = torch.from_numpy(np.ascontiguousarray(hr_msi_np.transpose(2, 0, 1))).to(dev)
    srf_t = torch.from_numpy(np.ascontiguousarray(srf_np[:, :, None, None])).to(dev)

    blind_psf_estimated = psf is None
    blind_psf_time_sec = 0.0
    blind_psf_l1_loss = float("nan")
    if psf is None:
        psf_hs, blind_psf_time_sec, blind_psf_l1_loss = estimate_blind_psf_sdp(
            hsi_lr_t,
            msi_hr_t,
            srf_t,
            ratio=ratio,
            downsample_mode=downsample_mode,
            sampling_offset=sampling_offset,
            max_iter=int(blind_max_iter),
            lr=float(blind_lr),
        )
        psf_shape_hw = (int(psf_hs.shape[-2]), int(psf_hs.shape[-1]))
    else:
        psf_np = np.asarray(psf, dtype=np.float32)
        psf_for_conv = psf_np[::-1, ::-1].copy() if downsample_mode != "area" else psf_np.copy()
        psf_hs = torch.from_numpy(psf_for_conv[None, None, ...]).to(dev)
        psf_shape_hw = (int(psf_np.shape[0]), int(psf_np.shape[1]))

    # Stage 1: Train Spectral Diffusion Model (SDM)
    sdm_cfg = SDMConfig(
        epochs=int(sdm_epochs),
        lr=float(sdm_lr),
        weight_decay=float(sdm_weight_decay),
        ema_decay=float(sdm_ema_decay),
        batch_size=int(sdm_batch_size),
        layers=int(sdm_layers),
        hidden=int(sdm_hidden),
        timesteps=int(timesteps),
    )
    t0_sdm = time.perf_counter()
    sdm = train_sdm(spec_matrix, sdm_cfg, dev, show_progress=show_progress)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    sdm_time = time.perf_counter() - t0_sdm

    num_params = int(sum(p.numel() for p in sdm.net.parameters()))

    # Stage 2: Test-time SDP optimization
    t0_sdp = time.perf_counter()
    sr_chw = reconstruct_hsi(
        sdm,
        hsi_lr_t,
        msi_hr_t,
        psf_hs,
        srf_t,
        ratio,
        downsample_mode=downsample_mode,
        sampling_offset=sampling_offset,
        lam_A=lam_A,
        lam_B=lam_B,
        gamma=lam_gamma,
        inner_K=int(inner_K),
        lr=resolved_sdp_lr,
        ema_decay=float(sdp_ema_decay),
        pixel_chunk_size=int(pixel_chunk_size),
        device=dev,
        show_progress=show_progress,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    sdp_time = time.perf_counter() - t0_sdp

    overall_peak_mem_mb = (
        float(torch.cuda.max_memory_allocated(dev)) / (1024.0**2)
        if dev.type == "cuda"
        else float("nan")
    )

    # Single-step forward profiling (matching published SDP benchmark methodology)
    msi_hr_4d = msi_hr_t.unsqueeze(0)
    wrapper = SDPForwardWrapper(
        sdm,
        psf_hs,
        srf_t,
        ratio=ratio,
        downsample_mode=downsample_mode,
        sampling_offset=sampling_offset,
    ).to(dev)

    with torch.no_grad():
        _ = wrapper(hsi_lr_t, msi_hr_4d)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0_inf = time.perf_counter()
        _ = wrapper(hsi_lr_t, msi_hr_4d)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        single_step_inf_time = time.perf_counter() - t0_inf

    flops_single_step, macs_single_step = compute_flops_sdp(
        wrapper,
        hsi_lr_t,
        msi_hr_4d,
        psf_shape=psf_shape_hw,
    )

    SR_image = np.transpose(sr_chw.detach().cpu().numpy(), (1, 2, 0))
    SR_image = np.clip(SR_image, 0.0, 1.0).astype(np.float32)

    stats: dict[str, Any] = {
        "framework": "pytorch",
        "sdp_lr": float(resolved_sdp_lr),
        "sdm_epochs": int(sdm_epochs),
        "timesteps": int(timesteps),
        "inner_K": int(inner_K),
        "blind_psf_estimated": bool(blind_psf_estimated),
        "blind_psf_kernel_size": int(psf_shape_hw[0]),
        "blind_psf_time_sec": float(blind_psf_time_sec),
        "blind_psf_l1_loss": float(blind_psf_l1_loss),
        "sdm_training_time_sec": float(sdm_time),
        "sdp_optimization_time_sec": float(sdp_time),
        "training_time_sec": float(blind_psf_time_sec + sdm_time + sdp_time),
        "inference_time_sec": float(single_step_inf_time),
        "num_parameters": int(num_params),
        "flops": int(flops_single_step),
        "macs": int(macs_single_step),
        "total_optimization_flops": int(flops_single_step * int(timesteps) * int(inner_K)),
        "gpu_baseline_memory_mb": float(baseline_mem_mb),
        "gpu_memory_mb": float(overall_peak_mem_mb),
        "gpu_peak_memory_mb": float(overall_peak_mem_mb),
    }

    del sdm, wrapper, spec_matrix, hsi_lr_t, msi_hr_t, msi_hr_4d, psf_hs, srf_t, sr_chw
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(dev)

    return SR_image, stats


class SDPPipeline:
    """HyperBench PipelineAdapter wrapper for SDP."""

    def __init__(self, sdp_lr: float | str | None = "paper_auto", **kwargs: Any):
        self.sdp_lr = sdp_lr
        self.kwargs = kwargs

    def run_pipeline(self, HR_MSI, LR_HSI, srf, psf=None, metadata=None):
        return run_pipeline(
            HR_MSI,
            LR_HSI,
            srf,
            psf=psf,
            metadata=metadata,
            sdp_lr=self.sdp_lr,
            **self.kwargs,
        )


def _normalize_config(cfg):
    if isinstance(cfg, BenchmarkConfig):
        return cfg
    data = dict(cfg)
    method_name = data.pop("method_name", "SDP")
    if "degradation_specs" in data and data["degradation_specs"] is not None:
        data["degradation_specs"] = [
            DegradationSpec(**spec) for spec in data["degradation_specs"]
        ]
    config = BenchmarkConfig(**data)
    setattr(config, "_method_name", method_name)
    return config


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python sdp_hyperbench_pipeline.py <config.yaml|json>")
        sys.exit(1)

    config = _normalize_config(load_benchmark_config(Path(sys.argv[1])))
    method_name = getattr(config, "_method_name", "SDP")
    adapter = PipelineAdapter(
        pipeline=SDPPipeline(),
        name=method_name,
        input_backend="numpy",
        output_backend="numpy",
        add_batch_dim=False,
        device="auto",
    )
    results = run_benchmark(adapter, config)
    print(f"\nCompleted {len(results.rows)} SDP cases.")


if __name__ == "__main__":
    main()
