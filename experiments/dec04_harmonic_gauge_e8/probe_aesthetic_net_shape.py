#!/usr/bin/env python3
"""EXP-AESTHETIC-NET-SHAPE: Controlled CPU Neural-Network-Shape Benchmark.

Strict CPU-only (CUDA_VISIBLE_DEVICES="", zero GPU touch, zero bare asserts,
zero warnings). Parameter-matched (<= +/-2%, achieved <= +/-0.35% around 30k params)
5-seed (seeds=0..4, zero cherry-picking) benchmark testing whether encoding exact
biophysical/geometric invariants into the physical shape & operators of a neural
network improves measurable functional performance on a joint compositional
modular-arithmetic + multi-scale sensory signal reconstruction task.

Arms (all 6 hidden layers, ~30,000 trainable params, identical optimizer/data/budget):
  Arm 1 (Standard Uniform):
      Uniform width-64 residual MLP stack with LayerNorm + SiLU (baseline).
  Arm 2 (Anti-Beauty negative control):
      Jagged bottleneck/expansion widths [150, 28, 150, 28, 150, 28, 60],
      non-reversible (no skips), no normalization, ill-conditioned initial spectrum.
  Arm 3 (Pre-Organized Core + Allosteric Tail — Oxytocin/Caffeine + Cayley + bent_4):
      Exact Cayley SO(64) orthogonal core Q_l = (I - A_l)(I + A_l)^(-1) (kappa=1)
      + low-rank (r=16) gated allosteric residual tail + RM(1,4) bent_4 isotropic mixing.
  Arm 4 (C^2 Smooth Depth + Self-Clearing Homeostatic Shape):
      Smooth symmetric C^2 arch widths [48, 64, 80, 80, 64, 48] + exact differentiable
      C^2 depth spectral-curvature regularization (anti-L20 cliff) + orthogonal
      Merkel/Pacinian multi-scale sensory filterbank input + self-clearing
      divisive homeostatic Excitation-Inhibition (E/I) normalization (anti-DAT-jamming).

Evaluated metrics across seeds 0..4 (mean +/- std, win-rate vs Arm 1, exact paired
Wilcoxon signed-rank test & paired Cohen's d):
  (a) Held-out generalization loss on 64 completely unseen (a, b) modular pairs
      (total loss, modular classification accuracy, sensory reconstruction MSE).
  (b) OOD shift/noise robustness (1.4x gain, +0.6 DC drift, heavy-tailed Student-t
      noise + 20% impulse spikes + high-freq phase jitter).
  (c) Post-training quantization resilience: symmetric per-channel INT4 (W4) and
      exact Blackwell NVFP4 (E2M1, block=16, exact OCP FP8 E4M3 block scale, W4 & W4A4).
  (d) Effective rank (Roy-Vetterli normalized), Activation-Jamming Index (PAR + spike
      saturation), and Depth Spectral Cliff (C^2 curvature of log kappa & max kappa).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

# Hard CPU-only lock BEFORE importing torch (K-06 zero GPU touch)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------
# Exact Mathematical Operators: RM(1,4) bent_4, DCT-II Filterbank, NVFP4/INT4
# ---------------------------------------------------------------------------

def build_bent4_matrix_16() -> torch.Tensor:
    """Exact orthogonal 16x16 RM(1,4) bent_4 Walsh-Hadamard mixing matrix B.

    f(x) = (x0 & x1) ^ (x2 & x3) on F_2^4; B = (1/4) H_16 diag((-1)^f(x)).
    Satisfies B^T B = I_16 and flat Walsh spectrum |W_f(u)| = 4 for all u.
    """
    signs = np.array(
        [
            -1.0
            if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1)))
            else 1.0
            for x in range(16)
        ],
        dtype=np.float32,
    )
    h = np.array([[1.0]], dtype=np.float32)
    for _ in range(4):
        h = np.block([[h, h], [h, -h]])
    b = (h * 0.25) * signs[None, :]
    err = float(np.max(np.abs(b.T @ b - np.eye(16, dtype=np.float32))))
    _require(err < 1e-6, f"bent_4 orthogonality check failed: err={err}")
    return torch.from_numpy(b)


def build_block_bent4(dim: int) -> torch.Tensor:
    """Block-diagonal exact orthogonal bent_4 matrix of shape (dim, dim)."""
    _require(dim % 16 == 0, f"bent_4 requires dim % 16 == 0, got {dim}")
    b16 = build_bent4_matrix_16()
    n_blk = dim // 16
    out = torch.zeros((dim, dim), dtype=torch.float32)
    for k in range(n_blk):
        out[16 * k : 16 * (k + 1), 16 * k : 16 * (k + 1)] = b16
    return out


def build_dct2_ortho(n: int) -> torch.Tensor:
    """Exact orthonormal DCT-II matrix for Merkel (low-freq) / Pacinian (high-freq) filterbank."""
    k = np.arange(n, dtype=np.float64)[:, None]
    j = np.arange(n, dtype=np.float64)[None, :]
    mat = np.cos(math.pi * k * (2.0 * j + 1.0) / (2.0 * n))
    mat[0, :] *= math.sqrt(1.0 / n)
    mat[1:, :] *= math.sqrt(2.0 / n)
    err = float(np.max(np.abs(mat.T @ mat - np.eye(n))))
    _require(err < 1e-10, f"DCT-II orthogonality check failed: err={err}")
    return torch.from_numpy(mat.astype(np.float32))


def build_semi_ortho_skip(d_in: int, d_out: int) -> torch.Tensor:
    """Deterministic zero-param isometric skip projection S in R^(d_out x d_in)."""
    m = max(d_in, d_out)
    q = build_dct2_ortho(m)
    s = q[:d_out, :d_in].contiguous()
    if d_out >= d_in:
        err = float(torch.max(torch.abs(s.T @ s - torch.eye(d_in))).item())
        _require(err < 1e-5, f"Semi-ortho expansion skip failed: err={err}")
    else:
        err = float(torch.max(torch.abs(s @ s.T - torch.eye(d_out))).item())
        _require(err < 1e-5, f"Semi-ortho contraction skip failed: err={err}")
    return s


# Exact OCP FP8 E4M3 positive finite table (127 values, bias=7, max=448.0)
def _build_fp8_e4m3_table() -> torch.Tensor:
    vals: list[float] = [0.0]
    for m in range(1, 8):
        vals.append(m * (2.0 ** -9))
    for e in range(1, 16):
        ev = 2.0 ** (e - 7)
        m_hi = 7 if e == 15 else 8
        for m in range(m_hi):
            vals.append((1.0 + m / 8.0) * ev)
    vals.sort()
    return torch.tensor(vals, dtype=torch.float32)


_FP8_E4M3_POS: torch.Tensor = _build_fp8_e4m3_table()
_FP8_E4M3_MAX: float = 448.0
_E2M1_LEVELS: torch.Tensor = torch.tensor(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=torch.float32,
)
_E2M1_MAX: float = 6.0


def quantize_fp8_e4m3_nonneg_tensor(x: torch.Tensor) -> torch.Tensor:
    """Exact vectorized RTN quantization to OCP FP8 E4M3 non-negative finite values."""
    xc = torch.clamp(x, min=0.0, max=_FP8_E4M3_MAX)
    idx = torch.searchsorted(_FP8_E4M3_POS, xc)
    idx_hi = torch.clamp(idx, max=_FP8_E4M3_POS.numel() - 1)
    idx_lo = torch.clamp(idx_hi - 1, min=0)
    v_lo = _FP8_E4M3_POS[idx_lo]
    v_hi = _FP8_E4M3_POS[idx_hi]
    use_hi = (xc - v_lo) > (v_hi - xc)
    return torch.where(use_hi, v_hi, v_lo)


def quantize_int4_per_channel(w: torch.Tensor) -> torch.Tensor:
    """Exact symmetric per-output-channel INT4 ([-7, 7]) fake-quantization."""
    amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    q = torch.clamp(torch.round(w / scale), -7.0, 7.0)
    return q * scale


def quantize_nvfp4_block16(t: torch.Tensor) -> torch.Tensor:
    """Exact Blackwell NVFP4: E2M1 payload (4-bit), block=16 along last dim,
    OCP FP8 E4M3 per-block scale + FP32 per-tensor global scale."""
    orig_shape = t.shape
    last_dim = orig_shape[-1]
    pad = (16 - (last_dim % 16)) % 16
    x = F.pad(t, (0, pad)) if pad > 0 else t
    blocks = x.reshape(-1, 16)

    # FP32 per-tensor global scale maps max block-scale near FP8 E4M3 range
    tensor_amax = blocks.abs().amax().clamp(min=1e-12)
    global_scale = tensor_amax / (_E2M1_MAX * _FP8_E4M3_MAX)
    # Per-block raw scale in FP8 domain
    blk_amax = blocks.abs().amax(dim=-1, keepdim=True)
    raw_blk_scale = blk_amax / (_E2M1_MAX * global_scale)
    q_blk_scale = quantize_fp8_e4m3_nonneg_tensor(raw_blk_scale).clamp(min=2.0 ** -9)
    eff_scale = q_blk_scale * global_scale

    # Quantize payload to exact E2M1 levels
    u = torch.clamp(blocks / eff_scale, -_E2M1_MAX, _E2M1_MAX)
    # Nearest E2M1 level
    diffs = (u.unsqueeze(-1) - _E2M1_LEVELS).abs()
    nearest_idx = diffs.argmin(dim=-1)
    q_u = _E2M1_LEVELS[nearest_idx]
    deq = (q_u * eff_scale).reshape(*x.shape)
    if pad > 0:
        deq = deq[..., :last_dim]
    return deq


def apply_q_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor | None,
    q_mode: str,
) -> torch.Tensor:
    if q_mode == "fp32":
        return F.linear(x, w, b)
    if q_mode == "int4_w4":
        return F.linear(x, quantize_int4_per_channel(w), b)
    if q_mode == "nvfp4_w4":
        return F.linear(x, quantize_nvfp4_block16(w), b)
    if q_mode == "nvfp4_w4a4":
        return F.linear(quantize_nvfp4_block16(x), quantize_nvfp4_block16(w), b)
    raise RuntimeError(f"Unknown q_mode: {q_mode}")


# ---------------------------------------------------------------------------
# Synthetic Benchmark: Modular Arithmetic + Multi-Scale Sensory Reconstruction
# ---------------------------------------------------------------------------

def generate_dataset(seed: int) -> dict[str, torch.Tensor]:
    """Generate deterministic train / held-out-test / OOD-shift splits.

    Domain: (a, b) in Z_16 x Z_16 (256 total pairs).
      - Train uses 192 pairs (12 noisy sensory realizations each = 2,304 samples).
      - Test uses the 64 COMPLETELY UNSEEN pairs (8 realizations each = 512 samples).
      - OOD uses the SAME 64 unseen pairs under severe sensory shift:
        1.4x gain + 0.6 DC bias + Student-t (df=2.5) noise + 20% spikes (+/-4.0) + phase jitter.
    Targets:
      - Compositional modular arithmetic: c = (a + 3*b) mod 16 (16-way classification).
      - Clean multi-scale sensory waveform (16 grid pts):
          Merkel slow band (k=1,2) + Pacinian fast band (k=5,6,7) coupled to (a, b, c).
    """
    rng = np.random.default_rng(seed * 10007 + 42)
    all_pairs = [(a, b) for a in range(16) for b in range(16)]
    perm = rng.permutation(len(all_pairs))
    train_pairs = [all_pairs[i] for i in perm[:192]]
    test_pairs = [all_pairs[i] for i in perm[192:]]

    t_grid = np.arange(16, dtype=np.float64) / 16.0  # 16 spatial/temporal grid points

    def make_split(
        pairs: list[tuple[int, int]],
        reps: int,
        ood: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = len(pairs) * reps
        x_arr = np.zeros((n, 32), dtype=np.float32)
        y_mod = np.zeros(n, dtype=np.int64)
        y_sens = np.zeros((n, 16), dtype=np.float32)

        idx = 0
        for a, b in pairs:
            c = (a + 3 * b) % 16
            # Orthonormal Fourier phase encoding of (a, b) in dims 0..15
            alg = np.zeros(16, dtype=np.float64)
            for k in range(1, 5):
                alg[2 * (k - 1)] = math.cos(2.0 * math.pi * k * a / 16.0)
                alg[2 * (k - 1) + 1] = math.sin(2.0 * math.pi * k * a / 16.0)
                alg[8 + 2 * (k - 1)] = math.cos(2.0 * math.pi * k * b / 16.0)
                alg[8 + 2 * (k - 1) + 1] = math.sin(2.0 * math.pi * k * b / 16.0)

            # Clean multi-scale sensory waveform (Merkel low-freq + Pacinian high-freq)
            merkel = (
                0.85 * np.cos(2.0 * math.pi * 1.0 * t_grid - 2.0 * math.pi * a / 16.0)
                + 0.55 * np.sin(2.0 * math.pi * 2.0 * t_grid + 2.0 * math.pi * b / 16.0)
            )
            pacinian = (
                0.50 * np.cos(2.0 * math.pi * 5.0 * t_grid + 2.0 * math.pi * c / 16.0)
                + 0.40 * np.sin(2.0 * math.pi * 6.0 * t_grid - 2.0 * math.pi * (a - b) / 16.0)
                + 0.30 * np.cos(2.0 * math.pi * 7.0 * t_grid + 2.0 * math.pi * (a + b) / 16.0)
            )
            clean_wave = merkel + pacinian

            for _ in range(reps):
                if not ood:
                    # Mild in-distribution sensor noise + occasional impulse spikes
                    noise = rng.normal(0.0, 0.20, size=16)
                    spikes = (rng.random(16) < 0.08) * rng.choice([-2.5, 2.5], size=16)
                    # Uninformative mid-band interference k=3,4 to challenge frequency separation
                    nuis_phase = rng.uniform(0.0, 2.0 * math.pi)
                    nuis = 0.35 * np.cos(2.0 * math.pi * 3.0 * t_grid + nuis_phase)
                    obs_wave = clean_wave + noise + spikes + nuis
                    alg_obs = alg + rng.normal(0.0, 0.04, size=16)
                else:
                    # OOD shift: gain 1.4x + DC offset +0.6 + Student-t(df=2.5) + 20% +/-4 spikes + phase jitter
                    t_noise = rng.standard_t(df=2.5, size=16) * 0.35
                    t_noise = np.clip(t_noise, -6.0, 6.0)
                    spikes = (rng.random(16) < 0.20) * rng.choice([-4.0, 4.0], size=16)
                    jitter = rng.uniform(-0.35, 0.35)
                    pac_jit = (
                        0.50 * np.cos(2.0 * math.pi * 5.0 * t_grid + 2.0 * math.pi * c / 16.0 + jitter)
                        + 0.40 * np.sin(2.0 * math.pi * 6.0 * t_grid - 2.0 * math.pi * (a - b) / 16.0 - jitter)
                        + 0.30 * np.cos(2.0 * math.pi * 7.0 * t_grid + 2.0 * math.pi * (a + b) / 16.0 + jitter)
                    )
                    nuis_phase = rng.uniform(0.0, 2.0 * math.pi)
                    nuis = 0.55 * np.cos(2.0 * math.pi * 4.0 * t_grid + nuis_phase)
                    obs_wave = 1.40 * (merkel + pac_jit) + 0.60 + t_noise + spikes + nuis
                    alg_obs = 1.15 * alg + rng.normal(0.0, 0.12, size=16)

                x_arr[idx, :16] = alg_obs.astype(np.float32)
                x_arr[idx, 16:] = obs_wave.astype(np.float32)
                y_mod[idx] = c
                y_sens[idx] = clean_wave.astype(np.float32)
                idx += 1

        return (
            torch.from_numpy(x_arr),
            torch.from_numpy(y_mod),
            torch.from_numpy(y_sens),
        )

    x_tr, ym_tr, ys_tr = make_split(train_pairs, reps=12, ood=False)
    x_te, ym_te, ys_te = make_split(test_pairs, reps=8, ood=False)
    x_oo, ym_oo, ys_oo = make_split(test_pairs, reps=8, ood=True)
    return {
        "x_tr": x_tr,
        "ym_tr": ym_tr,
        "ys_tr": ys_tr,
        "x_te": x_te,
        "ym_te": ym_te,
        "ys_te": ys_te,
        "x_oo": x_oo,
        "ym_oo": ym_oo,
        "ys_oo": ys_oo,
    }


# ---------------------------------------------------------------------------
# Arm 1: Standard Uniform Residual MLP Baseline (~30,048 params)
# ---------------------------------------------------------------------------

class Arm1StandardUniform(nn.Module):
    def __init__(self, d_in: int = 32, d_hidden: int = 64, depth: int = 6) -> None:
        super().__init__()
        self.depth = depth
        self.in_proj = nn.Linear(d_in, d_hidden)
        self.norms = nn.ModuleList([nn.LayerNorm(d_hidden) for _ in range(depth)])
        self.layers = nn.ModuleList([nn.Linear(d_hidden, d_hidden) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(d_hidden)
        self.head_mod = nn.Linear(d_hidden, 16)
        self.head_sens = nn.Linear(d_hidden, 16)

    def forward(
        self, x: torch.Tensor, q_mode: str = "fp32", return_acts: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        h = F.silu(apply_q_linear(x, self.in_proj.weight, self.in_proj.bias, q_mode))
        acts: list[torch.Tensor] = []
        for norm, layer in zip(self.norms, self.layers):
            u = norm(h)
            delta = F.silu(apply_q_linear(u, layer.weight, layer.bias, q_mode))
            h = h + delta
            if return_acts:
                acts.append(h)
        h_out = self.out_norm(h)
        logits = apply_q_linear(h_out, self.head_mod.weight, self.head_mod.bias, q_mode)
        sens = apply_q_linear(h_out, self.head_sens.weight, self.head_sens.bias, q_mode)
        return logits, sens, acts

    def weight_matrices_for_spectrum(self) -> list[torch.Tensor]:
        return [layer.weight for layer in self.layers]

    def aux_loss(self) -> torch.Tensor:
        return torch.zeros((), dtype=torch.float32)


# ---------------------------------------------------------------------------
# Arm 2: Anti-Beauty Negative Control (~30,026 params)
# Jagged widths, non-reversible (no skips), no norm, ill-conditioned spectrum
# ---------------------------------------------------------------------------

class Arm2AntiBeauty(nn.Module):
    def __init__(self, d_in: int = 32) -> None:
        super().__init__()
        widths = [150, 28, 150, 28, 150, 28, 60]
        self.in_proj = nn.Linear(d_in, widths[0])
        self.layers = nn.ModuleList(
            [nn.Linear(widths[i], widths[i + 1]) for i in range(len(widths) - 1)]
        )
        self.head_mod = nn.Linear(widths[-1], 16)
        self.head_sens = nn.Linear(widths[-1], 16)
        self._init_ill_conditioned()

    def _init_ill_conditioned(self) -> None:
        # Deliberate high-condition-number singular spectrum (kappa ~ 50) at init,
        # unconstrained during training — tests whether metrics detect structural ugliness.
        with torch.no_grad():
            for layer in self.layers:
                m, n = layer.weight.shape
                r = min(m, n)
                u, _, vh = torch.linalg.svd(layer.weight, full_matrices=False)
                # Geometric singular value decay from 2.2 down to 0.044 (kappa=50), preserving Frobenius scale
                s = torch.logspace(math.log10(2.2), math.log10(0.044), steps=r)
                s = s * (math.sqrt(r / max(m, n)) / (s.pow(2).mean().sqrt() + 1e-8)) * 0.9
                layer.weight.copy_((u * s.unsqueeze(0)) @ vh)

    def forward(
        self, x: torch.Tensor, q_mode: str = "fp32", return_acts: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        h = F.silu(apply_q_linear(x, self.in_proj.weight, self.in_proj.bias, q_mode))
        acts: list[torch.Tensor] = []
        for layer in self.layers:
            h = F.silu(apply_q_linear(h, layer.weight, layer.bias, q_mode))
            if return_acts:
                acts.append(h)
        logits = apply_q_linear(h, self.head_mod.weight, self.head_mod.bias, q_mode)
        sens = apply_q_linear(h, self.head_sens.weight, self.head_sens.bias, q_mode)
        return logits, sens, acts

    def weight_matrices_for_spectrum(self) -> list[torch.Tensor]:
        return [layer.weight for layer in self.layers]

    def aux_loss(self) -> torch.Tensor:
        return torch.zeros((), dtype=torch.float32)


# ---------------------------------------------------------------------------
# Arm 3: Pre-Organized Core + Allosteric Tail (~29,984 params)
# Exact Cayley SO(64) core + rank-16 gated allosteric tail + RM(1,4) bent_4
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class CayleyAllostericBlock(nn.Module):
    """Exact Cayley SO(d) orthogonal core + rank-r gated sparse allosteric branch + bent_4."""

    def __init__(self, dim: int = 64, rank: int = 16) -> None:
        super().__init__()
        self.dim = dim
        self.rank = rank
        tri_i, tri_j = torch.triu_indices(dim, dim, offset=1)
        self.register_buffer("tri_i", tri_i)
        self.register_buffer("tri_j", tri_j)
        self.register_buffer("eye_d", torch.eye(dim, dtype=torch.float32))
        self.register_buffer("bent_mat", build_block_bent4(dim))

        # Strictly upper triangular skew-symmetric generator params: d*(d-1)/2 = 2,016
        self.skew_params = nn.Parameter(torch.randn(tri_i.numel()) * 0.05)
        self.norm = RMSNorm(dim)
        # Low-rank allosteric tail (V: d->r, U: r->d, sparse sigmoid gate g: r, alpha: d)
        self.v_down = nn.Linear(dim, rank)
        self.u_up = nn.Linear(rank, dim)
        self.allo_gate = nn.Parameter(torch.zeros(rank))
        self.res_scale = nn.Parameter(torch.full((dim,), 0.5))

    def cayley_matrix(self) -> torch.Tensor:
        a = torch.zeros((self.dim, self.dim), dtype=self.skew_params.dtype)
        a[self.tri_i, self.tri_j] = self.skew_params
        a = a - a.T
        # Exact SO(d) orthogonal Cayley transform: Q = (I + A)^(-1) (I - A)
        q = torch.linalg.solve(self.eye_d + a, self.eye_d - a)
        return q

    def forward(self, h: torch.Tensor, q_mode: str = "fp32") -> torch.Tensor:
        q = self.cayley_matrix()
        # Apply bent_4 isotropic spreading before W4A4 quantized linear ops
        h_iso = F.linear(h, self.bent_mat)
        # Conjugate Q into bent_4 isotropic basis so Q_iso remains exact SO(d)
        q_iso = self.bent_mat @ q @ self.bent_mat.T
        z_core_iso = apply_q_linear(h_iso, q_iso, None, q_mode)
        u_iso = self.norm(z_core_iso)
        # Low-rank gated sparse allosteric branch
        v_act = F.silu(apply_q_linear(u_iso, self.v_down.weight, self.v_down.bias, q_mode))
        v_gated = v_act * torch.sigmoid(self.allo_gate)
        tail_iso = apply_q_linear(v_gated, self.u_up.weight, self.u_up.bias, q_mode)
        out_iso = z_core_iso + self.res_scale * tail_iso
        # Exact inverse bent_4 (B^T) back to canonical space
        return F.linear(out_iso, self.bent_mat.T)

    def effective_operator(self) -> torch.Tensor:
        q = self.cayley_matrix()
        # Core + linearized allosteric perturbation scale for spectral monitoring
        return q + (self.res_scale.unsqueeze(1) * (self.u_up.weight @ self.v_down.weight)) * 0.25


class Arm3PreOrgAllosteric(nn.Module):
    def __init__(self, d_in: int = 32, d_hidden: int = 64, depth: int = 6, rank: int = 16) -> None:
        super().__init__()
        self.in_proj = nn.Linear(d_in, d_hidden)
        self.blocks = nn.ModuleList([CayleyAllostericBlock(d_hidden, rank) for _ in range(depth)])
        self.out_norm = RMSNorm(d_hidden)
        self.head_mod = nn.Linear(d_hidden, 16)
        self.head_sens = nn.Linear(d_hidden, 16)

    def forward(
        self, x: torch.Tensor, q_mode: str = "fp32", return_acts: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        h = F.silu(apply_q_linear(x, self.in_proj.weight, self.in_proj.bias, q_mode))
        acts: list[torch.Tensor] = []
        for blk in self.blocks:
            h = blk(h, q_mode=q_mode)
            if return_acts:
                acts.append(h)
        h_out = self.out_norm(h)
        logits = apply_q_linear(h_out, self.head_mod.weight, self.head_mod.bias, q_mode)
        sens = apply_q_linear(h_out, self.head_sens.weight, self.head_sens.bias, q_mode)
        return logits, sens, acts

    def weight_matrices_for_spectrum(self) -> list[torch.Tensor]:
        return [blk.effective_operator() for blk in self.blocks]

    def aux_loss(self) -> torch.Tensor:
        return torch.zeros((), dtype=torch.float32)


# ---------------------------------------------------------------------------
# Arm 4: C^2 Smooth Depth + Self-Clearing Homeostatic Shape (~29,952 params)
# Smooth arch [48, 64, 80, 80, 64, 48] + Merkel/Pacinian filterbank +
# Divisive E/I Homeostatic Norm + Differentiable C^2 Depth Curvature Penalty
# ---------------------------------------------------------------------------

class HomeostaticEINorm(nn.Module):
    """Self-clearing divisive Excitation-Inhibition normalization (anti-DAT-jamming).

    1. Subtracts per-sample lateral mean (instant DC offset clearing).
    2. Divides by smooth pooled energy + channel-wise shunting inhibition tau*|z|,
       preventing single-channel outlier saturation while keeping smooth C^inf gradients.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        # softplus(-1.25) ~ 0.25 floor, softplus(-1.82) ~ 0.15 soft shunting inhibition
        self.sigma_raw = nn.Parameter(torch.full((dim,), -1.25))
        self.tau_raw = nn.Parameter(torch.full((dim,), -1.82))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_c = z - z.mean(dim=-1, keepdim=True)
        sigma = F.softplus(self.sigma_raw)
        tau = F.softplus(self.tau_raw)
        pool = torch.sqrt(z_c.pow(2).mean(dim=-1, keepdim=True) + sigma.pow(2).mean() + 1e-6)
        denom = pool + tau * z_c.abs()
        return self.gamma * (z_c / denom)


class Arm4SmoothHomeostatic(nn.Module):
    def __init__(self, d_in: int = 32) -> None:
        super().__init__()
        # Smooth symmetric C^2 arch widths (all exact multiples of 16)
        self.widths = [48, 64, 80, 80, 64, 48]
        # Exact orthogonal Merkel/Pacinian DCT-II sensory filterbank on x[:, 16:32]
        self.register_buffer("sensory_dct", build_dct2_ortho(16))
        self.band_gain = nn.Parameter(torch.ones(d_in))
        self.in_proj = nn.Linear(d_in, self.widths[0])

        trans = [
            (48, 64),
            (64, 80),
            (80, 80),
            (80, 64),
            (64, 48),
            (48, 48),
        ]
        self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in trans])
        self.ei_norms = nn.ModuleList([HomeostaticEINorm(b) for _, b in trans])
        # Zero-parameter fixed semi-orthogonal isometric skip projections
        for i, (a, b) in enumerate(trans):
            self.register_buffer(f"skip_{i}", build_semi_ortho_skip(a, b))

        self.out_ei = HomeostaticEINorm(self.widths[-1])
        self.head_mod = nn.Linear(self.widths[-1], 16)
        self.head_sens = nn.Linear(self.widths[-1], 16)

    def _filterbank_input(self, x: torch.Tensor) -> torch.Tensor:
        alg = x[:, :16]
        sens = x[:, 16:]
        # Clear sensory DC offset in DCT band 0? Keep DCT-0 attenuated smoothly via learnable band_gain
        # so the filterbank cleanly separates DC (k=0), Merkel slow (k=1..3), mid (k=4..7), Pacinian fast (k=8..15)
        sens_bands = F.linear(sens, self.sensory_dct)
        # Softly bound extreme impulse spikes in raw input bands before mixing
        sens_bands = sens_bands / (1.0 + 0.08 * sens_bands.abs())
        feat = torch.cat([alg, sens_bands], dim=-1)
        return feat * self.band_gain

    def forward(
        self, x: torch.Tensor, q_mode: str = "fp32", return_acts: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        x_ms = self._filterbank_input(x)
        h = F.silu(apply_q_linear(x_ms, self.in_proj.weight, self.in_proj.bias, q_mode))
        acts: list[torch.Tensor] = []
        for idx, (layer, ei) in enumerate(zip(self.layers, self.ei_norms)):
            skip_mat: torch.Tensor = getattr(self, f"skip_{idx}")
            h_skip = F.linear(h, skip_mat)
            delta = F.silu(apply_q_linear(h, layer.weight, layer.bias, q_mode))
            h = ei(h_skip + delta)
            if return_acts:
                acts.append(h)
        h_out = self.out_ei(h)
        logits = apply_q_linear(h_out, self.head_mod.weight, self.head_mod.bias, q_mode)
        sens = apply_q_linear(h_out, self.head_sens.weight, self.head_sens.bias, q_mode)
        return logits, sens, acts

    def weight_matrices_for_spectrum(self) -> list[torch.Tensor]:
        return [layer.weight for layer in self.layers]

    def aux_loss(self) -> torch.Tensor:
        """Exact differentiable C^2 depth spectral-curvature + soft conditioning ceiling."""
        log_kappas: list[torch.Tensor] = []
        log_smaxs: list[torch.Tensor] = []
        for layer in self.layers:
            sv = torch.linalg.svdvals(layer.weight)
            s_max = sv[0] + 1e-5
            s_min = sv[-1] + 1e-3
            log_kappas.append(torch.log(s_max / s_min))
            log_smaxs.append(torch.log(s_max))
        lk = torch.stack(log_kappas)
        ls = torch.stack(log_smaxs)
        d2_k = lk[2:] - 2.0 * lk[1:-1] + lk[:-2]
        d2_s = ls[2:] - 2.0 * ls[1:-1] + ls[:-2]
        cond_pen = F.relu(lk - math.log(3.0)).pow(2).mean()
        return 0.025 * (d2_k.pow(2).mean() + d2_s.pow(2).mean()) + 0.015 * cond_pen


# ---------------------------------------------------------------------------
# Diagnostics: Effective Rank, Activation-Jamming Index, Depth C^2 Cliff
# ---------------------------------------------------------------------------

def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    x: torch.Tensor,
    y_mod: torch.Tensor,
    y_sens: torch.Tensor,
    q_mode: str = "fp32",
    compute_geom: bool = False,
) -> dict[str, float]:
    model.eval()
    logits, sens, acts = model(x, q_mode=q_mode, return_acts=compute_geom)
    loss_mod = float(F.cross_entropy(logits, y_mod).item())
    loss_sens = float(F.mse_loss(sens, y_sens).item())
    total_loss = loss_mod + 2.0 * loss_sens
    mod_acc = float((logits.argmax(dim=-1) == y_mod).float().mean().item())

    out: dict[str, float] = {
        "total_loss": total_loss,
        "loss_mod": loss_mod,
        "loss_sens": loss_sens,
        "mod_acc": mod_acc,
    }

    if compute_geom:
        eff_ranks_norm: list[float] = []
        eff_ranks_raw: list[float] = []
        par_vals: list[float] = []
        spike_fracs: list[float] = []
        for h in acts:
            # Center across batch for covariance spectrum
            hc = h - h.mean(dim=0, keepdim=True)
            sv = torch.linalg.svdvals(hc)
            s_sum = float(sv.sum().item())
            if s_sum > 1e-12:
                p = (sv / s_sum).clamp(min=1e-12)
                ent = float(-(p * torch.log(p)).sum().item())
                r_eff = math.exp(ent)
            else:
                r_eff = 1.0
            eff_ranks_raw.append(r_eff)
            eff_ranks_norm.append(r_eff / h.shape[1])

            # Activation-Jamming Index: Peak-to-RMS ratio (PAR) & >5-RMS spike fraction
            rms = float(torch.sqrt(h.pow(2).mean()).item()) + 1e-8
            peak = float(h.abs().max().item())
            par_vals.append(peak / rms)
            spike_fracs.append(float((h.abs() > 5.0 * rms).float().mean().item()))

        # Depth spectral profile (exact singular values across hidden layers)
        kappas: list[float] = []
        log_kappas: list[float] = []
        for w in model.weight_matrices_for_spectrum():
            sv = torch.linalg.svdvals(w)
            kap = float((sv[0] / sv[-1].clamp(min=1e-5)).item())
            kappas.append(kap)
            log_kappas.append(math.log(max(kap, 1.0)))

        d2 = [
            abs(log_kappas[i + 1] - 2.0 * log_kappas[i] + log_kappas[i - 1])
            for i in range(1, len(log_kappas) - 1)
        ]
        out["eff_rank_norm"] = sum(eff_ranks_norm) / len(eff_ranks_norm)
        out["eff_rank_raw"] = sum(eff_ranks_raw) / len(eff_ranks_raw)
        out["jam_par"] = sum(par_vals) / len(par_vals)
        out["jam_spike5_pct"] = 100.0 * sum(spike_fracs) / len(spike_fracs)
        out["depth_max_kappa"] = max(kappas)
        out["depth_c2_cliff"] = max(d2) if d2 else 0.0

    return out


def train_one(
    arm_name: str,
    model: nn.Module,
    data: dict[str, torch.Tensor],
    seed: int,
    epochs: int = 160,
    batch_size: int = 128,
    lr: float = 3e-3,
) -> dict[str, Any]:
    torch.manual_seed(seed * 131 + 7)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    x_tr, ym_tr, ys_tr = data["x_tr"], data["ym_tr"], data["ys_tr"]
    n_tr = x_tr.shape[0]
    g = torch.Generator()
    g.manual_seed(seed * 997 + 13)

    t0 = time.perf_counter()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr, generator=g)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            logits, sens, _ = model(x_tr[idx], q_mode="fp32", return_acts=False)
            loss = (
                F.cross_entropy(logits, ym_tr[idx])
                + 2.0 * F.mse_loss(sens, ys_tr[idx])
                + model.aux_loss()
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            opt.step()
        sched.step()
    train_sec = time.perf_counter() - t0

    res_tr = evaluate_model(model, x_tr, ym_tr, ys_tr, q_mode="fp32", compute_geom=False)
    res_te = evaluate_model(
        model, data["x_te"], data["ym_te"], data["ys_te"], q_mode="fp32", compute_geom=True
    )
    res_oo = evaluate_model(
        model, data["x_oo"], data["ym_oo"], data["ys_oo"], q_mode="fp32", compute_geom=True
    )
    res_int4 = evaluate_model(
        model, data["x_te"], data["ym_te"], data["ys_te"], q_mode="int4_w4", compute_geom=False
    )
    res_nv_w4 = evaluate_model(
        model, data["x_te"], data["ym_te"], data["ys_te"], q_mode="nvfp4_w4", compute_geom=False
    )
    res_nv_w4a4 = evaluate_model(
        model, data["x_te"], data["ym_te"], data["ys_te"], q_mode="nvfp4_w4a4", compute_geom=False
    )

    return {
        "arm": arm_name,
        "seed": seed,
        "train_sec": round(train_sec, 3),
        "train_loss": res_tr["total_loss"],
        "test_loss": res_te["total_loss"],
        "test_mod_acc": res_te["mod_acc"],
        "test_sens_mse": res_te["loss_sens"],
        "ood_loss": res_oo["total_loss"],
        "ood_mod_acc": res_oo["mod_acc"],
        "ood_sens_mse": res_oo["loss_sens"],
        "dloss_int4_w4": res_int4["total_loss"] - res_te["total_loss"],
        "dloss_nvfp4_w4": res_nv_w4["total_loss"] - res_te["total_loss"],
        "dloss_nvfp4_w4a4": res_nv_w4a4["total_loss"] - res_te["total_loss"],
        "eff_rank_norm": res_te["eff_rank_norm"],
        "eff_rank_raw": res_te["eff_rank_raw"],
        "jam_par_test": res_te["jam_par"],
        "jam_par_ood": res_oo["jam_par"],
        "jam_spike5_ood_pct": res_oo["jam_spike5_pct"],
        "depth_max_kappa": res_te["depth_max_kappa"],
        "depth_c2_cliff": res_te["depth_c2_cliff"],
    }


def make_arm(arm_name: str, seed: int) -> nn.Module:
    torch.manual_seed(seed * 4099 + 17)
    if arm_name == "Arm1_Standard_Uniform":
        return Arm1StandardUniform()
    if arm_name == "Arm2_Anti_Beauty":
        return Arm2AntiBeauty()
    if arm_name == "Arm3_PreOrg_Cayley_bent4":
        return Arm3PreOrgAllosteric()
    if arm_name == "Arm4_C2_Smooth_Homeostatic":
        return Arm4SmoothHomeostatic()
    raise RuntimeError(f"Unknown arm: {arm_name}")


def paired_stats(vals: list[float], base: list[float], lower_is_better: bool) -> dict[str, Any]:
    a = np.asarray(vals, dtype=np.float64)
    b = np.asarray(base, dtype=np.float64)
    diff = a - b  # negative means arm < base
    wins = int(np.sum(diff < 0.0) if lower_is_better else np.sum(diff > 0.0))
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    cohen_d = float(np.mean(diff) / sd_diff) if sd_diff > 1e-12 else 0.0
    if np.all(np.abs(diff) < 1e-12):
        p_wilcox = 1.0
    else:
        res = stats.wilcoxon(diff, alternative="two-sided", method="exact")
        p_wilcox = float(res.pvalue)
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a, ddof=1)),
        "delta_vs_arm1": float(np.mean(diff)),
        "rel_pct_vs_arm1": float(100.0 * np.mean(diff) / (abs(float(np.mean(b))) + 1e-12)),
        "wins_vs_arm1": f"{wins}/{len(a)}",
        "cohen_d_paired": cohen_d,
        "p_wilcoxon_exact_2s": p_wilcox,
    }


def _sanitize_json_finite(obj: Any) -> Any:
    """Normalize signed -0.0 -> 0.0 and reject non-finite floats before RFC-8259 serialization."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in JSON output: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_finite(v) for v in obj]
    return obj


def main() -> None:
    _require(not torch.cuda.is_available(), "K-06 VIOLATION: CUDA must be disabled")
    torch.set_num_threads(4)

    arms = [
        "Arm1_Standard_Uniform",
        "Arm2_Anti_Beauty",
        "Arm3_PreOrg_Cayley_bent4",
        "Arm4_C2_Smooth_Homeostatic",
    ]
    seeds = [0, 1, 2, 3, 4]

    # Exact parameter count matching audit (<= +/-2% required)
    param_counts: dict[str, int] = {}
    for arm in arms:
        m = make_arm(arm, seed=0)
        param_counts[arm] = count_trainable_params(m)
    base_p = param_counts["Arm1_Standard_Uniform"]
    param_rel_pct: dict[str, float] = {}
    for arm, cnt in param_counts.items():
        rel = 100.0 * (cnt - base_p) / base_p
        param_rel_pct[arm] = round(rel, 4)
        _require(abs(rel) <= 2.0, f"Param mismatch {arm}: {cnt} vs {base_p} ({rel:+.2f}%)")

    # Verify Arm 3 Cayley exact orthogonality before training
    m3_check = make_arm("Arm3_PreOrg_Cayley_bent4", seed=0)
    _require(isinstance(m3_check, Arm3PreOrgAllosteric), "Type check")
    max_ortho_err = 0.0
    for blk in m3_check.blocks:
        q = blk.cayley_matrix()
        err = float(torch.max(torch.abs(q.T @ q - torch.eye(64))).item())
        if err > max_ortho_err:
            max_ortho_err = err
    _require(max_ortho_err < 1e-5, f"Cayley SO(64) orthogonality failed: {max_ortho_err}")

    print(
        f"EXP-AESTHETIC-NET-SHAPE START | CPU-only | seeds={seeds} | "
        f"params={param_counts} | rel_pct={param_rel_pct} | cayley_ortho_err={max_ortho_err:.2e}"
    )

    t_all = time.perf_counter()
    raw_runs: list[dict[str, Any]] = []
    for seed in seeds:
        data = generate_dataset(seed)
        for arm in arms:
            model = make_arm(arm, seed)
            res = train_one(arm, model, data, seed=seed)
            raw_runs.append(res)
            print(
                f"  seed={seed} {arm:28s} | test={res['test_loss']:.4f} (acc={100*res['test_mod_acc']:5.1f}%) "
                f"| ood={res['ood_loss']:.4f} | dINT4={res['dloss_int4_w4']:+.4f} "
                f"| dNV4W4A4={res['dloss_nvfp4_w4a4']:+.4f} | eRank={res['eff_rank_norm']:.3f} "
                f"| PAR_oo={res['jam_par_ood']:.2f} | C2={res['depth_c2_cliff']:.3f} ({res['train_sec']:.1f}s)"
            )

    total_wall = time.perf_counter() - t_all

    # Aggregate statistics vs Arm 1
    metric_specs: list[tuple[str, bool]] = [
        ("test_loss", True),
        ("test_mod_acc", False),
        ("test_sens_mse", True),
        ("ood_loss", True),
        ("ood_mod_acc", False),
        ("ood_sens_mse", True),
        ("dloss_int4_w4", True),
        ("dloss_nvfp4_w4", True),
        ("dloss_nvfp4_w4a4", True),
        ("eff_rank_norm", False),
        ("jam_par_test", True),
        ("jam_par_ood", True),
        ("jam_spike5_ood_pct", True),
        ("depth_max_kappa", True),
        ("depth_c2_cliff", True),
    ]

    by_arm: dict[str, list[dict[str, Any]]] = {
        arm: [r for r in raw_runs if r["arm"] == arm] for arm in arms
    }
    agg: dict[str, dict[str, Any]] = {}
    for arm in arms:
        agg[arm] = {}
        for mkey, low_better in metric_specs:
            vals = [float(r[mkey]) for r in by_arm[arm]]
            base = [float(r[mkey]) for r in by_arm["Arm1_Standard_Uniform"]]
            agg[arm][mkey] = paired_stats(vals, base, lower_is_better=low_better)

    summary = {
        "benchmark": "EXP-AESTHETIC-NET-SHAPE",
        "device": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "seeds": seeds,
        "wilcoxon_n5_exact_two_sided_floor": 0.0625,
        "total_wall_sec": round(total_wall, 2),
        "param_counts": param_counts,
        "param_rel_pct_vs_arm1": param_rel_pct,
        "cayley_init_ortho_err": max_ortho_err,
        "aggregated": agg,
        "raw_runs": raw_runs,
    }

    out_path = Path(__file__).resolve().parent / "aesthetic_net_shape_results.json"
    out_bytes = (json.dumps(_sanitize_json_finite(summary), indent=2, allow_nan=False) + "\n").encode("utf-8")
    out_path.write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()

    print("=" * 115)
    print(f"COMPLETE in {total_wall:.1f}s | out={out_path.name} | sha256={sha[:16]}")
    print(
        f"{'Arm':28s} {'Params':>7s} {'TestLoss':>13s} {'OODLoss':>13s} "
        f"{'dINT4':>11s} {'dNV4A4':>11s} {'eRank':>11s} {'PAR_oo':>10s} {'C2Cliff':>10s}"
    )
    print("-" * 115)
    for arm in arms:
        a = agg[arm]
        print(
            f"{arm:28s} {param_counts[arm]:7d} "
            f"{a['test_loss']['mean']:6.3f}±{a['test_loss']['std']:5.3f} "
            f"{a['ood_loss']['mean']:6.3f}±{a['ood_loss']['std']:5.3f} "
            f"{a['dloss_int4_w4']['mean']:+5.3f}±{a['dloss_int4_w4']['std']:4.3f} "
            f"{a['dloss_nvfp4_w4a4']['mean']:+5.3f}±{a['dloss_nvfp4_w4a4']['std']:4.3f} "
            f"{a['eff_rank_norm']['mean']:5.3f}±{a['eff_rank_norm']['std']:4.3f} "
            f"{a['jam_par_ood']['mean']:5.2f}±{a['jam_par_ood']['std']:4.2f} "
            f"{a['depth_c2_cliff']['mean']:5.3f}±{a['depth_c2_cliff']['std']:4.3f}"
        )


if __name__ == "__main__":
    main()
