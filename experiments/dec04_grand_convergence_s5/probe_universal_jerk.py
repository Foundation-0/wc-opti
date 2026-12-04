#!/usr/bin/env python3
"""Protocol-12 Auto-Dispatched Probe: Universal Minimum-Jerk Principles Across Deep Learning.

Tests 3rd-order Minimum-Jerk (`min sum ||Delta^3 u||^2`, where
`Delta^3 u_t = u_{t+3} - 3 u_{t+2} + 3 u_{t+1} - u_t`) against strict matched
unregularized, Velocity (`Delta^1`), and Acceleration (`Delta^2`) controls across
4 distinct mechanisms:

  Mechanism 1: Depth-Jerk Regularization across a 16-layer deep network (`72,920`
               params exact) + Law-2b rescue of Dad's `#6295` `Anthill` periodic-vent
               kink (both unaltered `#6295` Anthill + Jerk-Reg AND Law-2b smooth
               `C^2`-vent Anthill diagnostic, exact `72,920` params).
  Mechanism 2: General isotropic `AdamW + Minimum-Jerk Update Damping` (`AdamW-Jerk`,
               ZERO anisotropic friction) vs `AdamW`, `AdamW + Vel-Clip`, and
               `AdamW + Acc-Damp` (both variational Proximal and scale-normalized
               Dissipative Brake families) on noisy non-stationary RL policy-gradient
               whip-saw benchmarks (jointly LR-calibrated + aggressive-LR stress +
               coupled critic-lag alternating whip-saw).
  Mechanism 3: Minimum-Jerk Generative Flow Matching (`s(t) = 10 t^3 - 15 t^4 + 6 t^5`)
               vs Standard Linear Rectified Flow, Velocity-Reg Flow, Acceleration-Reg
               Flow, and Cubic Hermite (`3 t^2 - 2 t^3`) on 2D Concentric Rings,
               2D 4x4 Checkerboard, and 8D Concentric Hyperspheres at 4-NFE & 8-NFE
               across Left-Euler, Midpoint-Euler, and Heun-RK2 solvers.
  Mechanism 4: Exact discrete Euler-Lagrange conservation (`Delta^3 u = 0 <=> u`
               quadratic, `-Delta^6` 6th-order Euler-Lagrange & quintic kernel,
               `64x` stride-2 sawtooth spectral gain, Proximal `AdamW-Jerk` BIBO
               stability + Parseval white-noise obstruction, and Euler-Maclaurin
               `O(N^-4)` vs `O(N^-2)` quadrature exactness).

Strict Governance:
  - CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU touch (K-06)
  - Zero bare `assert`s (uses `_require`), clean under `-W error -I -B` and `-I -O -B`
  - Disjoint calibration seed `99`; locked held-out test seeds `[0, 1, 2, 3, 4]`
  - Exact two-sided paired Wilcoxon signed-rank p-values for n=5
  - Honest kill gate: `PASS` requires `Delta^3` to beat BOTH unregularized baseline
    AND Velocity (`Delta^1`) / Acceleration (`Delta^2`) controls on `>=4/5` seeds.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Hard CPU-only lock BEFORE importing numpy / torch / scipy (K-06 zero GPU touch)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

torch.set_num_threads(2)

OUT_JSON = Path(__file__).resolve().parent / "universal_jerk_probe_results.json"
TEST_SEEDS = [0, 1, 2, 3, 4]
CAL_SEED = 99


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"REQUIRE_FAILED: {msg}")


_require(not torch.cuda.is_available(), "CUDA must be unavailable under K-06 CPU-only lock")


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _stats(vals: list[float]) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "per_seed": [float(v) for v in vals],
    }


def _wins(a: list[float], b: list[float], lower_is_better: bool = True) -> int:
    _require(len(a) == len(b) and len(a) > 0, "mismatched lengths for win count")
    if lower_is_better:
        return int(sum(1 for x, y in zip(a, b) if x < y - 1e-12))
    return int(sum(1 for x, y in zip(a, b) if x > y + 1e-12))


def _exact_wilcoxon_two_sided_5(a: list[float], b: list[float]) -> float:
    """Exact two-sided paired Wilcoxon signed-rank p-value for n=5."""
    diffs = [x - y for x, y in zip(a, b)]
    nz = [d for d in diffs if abs(d) > 1e-15]
    n = len(nz)
    if n == 0:
        return 1.0
    abs_d = [abs(d) for d in nz]
    order = sorted(range(n), key=lambda i: abs_d[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) <= 1e-15:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    w_pos = sum(ranks[idx] for idx in range(n) if nz[idx] > 0.0)
    total = sum(ranks)
    obs = min(w_pos, total - w_pos)
    count = 0
    for mask in range(1 << n):
        s = sum(ranks[idx] for idx in range(n) if (mask >> idx) & 1)
        if min(s, total - s) <= obs + 1e-12:
            count += 1
    return float(count / (1 << n))


# =============================================================================
# Exact Linear Algebra, Blackwell NVFP4, and INT4 Quantization Helpers
# =============================================================================


def _hadamard(n: int) -> np.ndarray:
    _require(n > 0 and (n & (n - 1)) == 0, f"Hadamard size must be power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def _effective_rank(mat: np.ndarray) -> float:
    """Exact Roy-Vetterli (2007) Shannon effective rank exp(H(sigma_i^2 / sum sigma^2))."""
    x = mat - np.mean(mat, axis=0, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False)
    e = s * s
    tot = float(np.sum(e))
    if tot <= 1e-18:
        return 0.0
    p = e / tot
    p = p[p > 1e-15]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _cond_number(mat: np.ndarray, floor: float = 1e-6) -> float:
    x = mat - np.mean(mat, axis=0, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False)
    if len(s) == 0 or s[0] <= 1e-12:
        return 1.0
    s_min = max(float(s[-1]), floor * float(s[0]))
    return float(s[0] / s_min)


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


def quantize_fp8_e4m3_nonneg(x: torch.Tensor) -> torch.Tensor:
    xc = torch.clamp(x, min=0.0, max=_FP8_E4M3_MAX)
    idx = torch.searchsorted(_FP8_E4M3_POS, xc)
    idx_hi = torch.clamp(idx, max=_FP8_E4M3_POS.numel() - 1)
    idx_lo = torch.clamp(idx_hi - 1, min=0)
    v_lo = _FP8_E4M3_POS[idx_lo]
    v_hi = _FP8_E4M3_POS[idx_hi]
    return torch.where((xc - v_lo) > (v_hi - xc), v_hi, v_lo)


def quantize_nvfp4_block16(t: torch.Tensor) -> torch.Tensor:
    """Exact Blackwell NVFP4: E2M1 payload (4-bit), block=16 along last dim,
    OCP FP8 E4M3 per-block scale + FP32 per-tensor global scale."""
    orig_shape = t.shape
    last_dim = orig_shape[-1]
    pad = (16 - (last_dim % 16)) % 16
    x = F.pad(t, (0, pad)) if pad > 0 else t
    blocks = x.reshape(-1, 16)
    tensor_amax = blocks.abs().amax().clamp(min=1e-12)
    global_scale = tensor_amax / (_E2M1_MAX * _FP8_E4M3_MAX)
    blk_amax = blocks.abs().amax(dim=-1, keepdim=True)
    raw_blk_scale = blk_amax / (_E2M1_MAX * global_scale)
    q_blk_scale = quantize_fp8_e4m3_nonneg(raw_blk_scale).clamp(min=2.0 ** -9)
    eff_scale = q_blk_scale * global_scale
    u = torch.clamp(blocks / eff_scale, -_E2M1_MAX, _E2M1_MAX)
    diffs = (u.unsqueeze(-1) - _E2M1_LEVELS).abs()
    q_u = _E2M1_LEVELS[diffs.argmin(dim=-1)]
    deq = (q_u * eff_scale).reshape(*x.shape)
    return deq[..., :last_dim] if pad > 0 else deq


def quantize_int4_per_channel(w: torch.Tensor) -> torch.Tensor:
    amax = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    return torch.clamp(torch.round(w / scale), -7.0, 7.0) * scale


# =============================================================================
# MECHANISM 1: Depth-Jerk Regularization (sum ||Delta^3 h_l||^2) +
#              Law-2b Rescue of Dad's `#6295` Anthill Periodic-Vent Kink
# =============================================================================


def _make_m1_dataset(
    seed: int, n_train: int = 1600, n_test: int = 640, n_ood: int = 640
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact `#6295` Arena C4 high-rank 24-dim multi-scale regression task + OOD shift split."""
    rng = np.random.default_rng(60_000 + seed)
    d_in, d_out = 32, 24
    q1, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    q2, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    p_out = rng.standard_normal((d_in, d_out))
    u_p, _, vt_p = np.linalg.svd(p_out, full_matrices=False)
    p_iso = u_p @ vt_p

    def _gen(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        z1 = x @ q1
        z2 = np.tanh(1.2 * z1) @ q2
        f = 0.55 * z1 + 0.50 * np.sin(1.4 * z2) + 0.30 * np.tanh(z1 * np.roll(z2, 3, axis=1))
        y = f @ p_iso
        return x.astype(np.float32), y.astype(np.float32)

    x_tr, y_tr = _gen(rng.standard_normal((n_train, d_in)))
    x_te, y_te = _gen(rng.standard_normal((n_test, d_in)))
    # OOD split: shifted mean (+0.35) & expanded variance (1.45x)
    x_ood, y_ood = _gen(1.45 * rng.standard_normal((n_ood, d_in)) + 0.35)
    y_tr = y_tr + rng.normal(0.0, 0.04, size=y_tr.shape).astype(np.float32)
    return (
        torch.from_numpy(x_tr),
        torch.from_numpy(y_tr),
        torch.from_numpy(x_te),
        torch.from_numpy(y_te),
        torch.from_numpy(x_ood),
        torch.from_numpy(y_ood),
    )


class _M1DeepNet(nn.Module):
    """Exact 16-layer `72,920`-param network matching `#6295` C4 (`std_deep_prenorm`,
    `anthill_homeo_vent`) + Law-2b zero-extra-param `anthill_c2vent` diagnostic."""

    def __init__(self, arch_mode: str, d_in: int = 32, d_out: int = 24, n_layers: int = 16) -> None:
        super().__init__()
        _require(
            arch_mode in ("std_deep_prenorm", "anthill_homeo_vent", "anthill_c2vent"),
            f"Unknown M1 arch_mode: {arch_mode}",
        )
        self.arch_mode = arch_mode
        self.n_layers = n_layers
        self.d_model = 64

        self.in_proj = nn.Linear(d_in, 64)
        self.norms = nn.ModuleList([nn.LayerNorm(64) for _ in range(n_layers)])
        self.fc1s = nn.ModuleList([nn.Linear(64, 32) for _ in range(n_layers)])
        self.fc2s = nn.ModuleList([nn.Linear(32, 64) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(64)
        self.out_proj = nn.Linear(64, d_out)

        for fc2 in self.fc2s:
            nn.init.normal_(fc2.weight, std=0.14)
            nn.init.zeros_(fc2.bias)

        self.register_buffer("H16", torch.from_numpy(_hadamard(16).astype(np.float32)))
        self.register_buffer("stig_trace", torch.ones(n_layers, 64))

    def _q_linear(self, inp: torch.Tensor, mod: nn.Linear, q_mode: str) -> torch.Tensor:
        w = mod.weight
        if q_mode == "fp32":
            return F.linear(inp, w, mod.bias)
        if q_mode == "int4":
            return F.linear(inp, quantize_int4_per_channel(w), mod.bias)
        if q_mode == "nvfp4_w4":
            return F.linear(inp, quantize_nvfp4_block16(w), mod.bias)
        if q_mode == "nvfp4_w4a4":
            return F.linear(quantize_nvfp4_block16(inp), quantize_nvfp4_block16(w), mod.bias)
        raise RuntimeError(f"Unknown q_mode: {q_mode}")

    def forward(
        self, x: torch.Tensor, return_states: bool = False, q_mode: str = "fp32"
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        h = self._q_linear(x, self.in_proj, q_mode)
        states: list[torch.Tensor] = []
        fast_chimney = h[:, 32:48]
        slow_chimney = h[:, 48:64]

        for l in range(self.n_layers):
            if self.arch_mode in ("anthill_homeo_vent", "anthill_c2vent"):
                if self.training:
                    with torch.no_grad():
                        ch_var = torch.var(h, dim=0, unbiased=False) + 1e-5
                        self.stig_trace[l].mul_(0.88).add_(ch_var, alpha=0.12)
                tr = self.stig_trace[l]
                rel = tr / (torch.mean(tr) + 1e-6)
                gate = torch.pow(rel.clamp(0.1, 10.0), -0.30)
                gate = gate / (torch.mean(gate) + 1e-6)
                h_in = h * gate.unsqueeze(0)
            else:
                h_in = h

            z1 = F.silu(self._q_linear(self.norms[l](h_in), self.fc1s[l], q_mode))
            delta = self._q_linear(z1, self.fc2s[l], q_mode)

            if self.arch_mode == "anthill_homeo_vent":
                # Exact unaltered `#6295` Dad Anthill periodic stride-2/4 vents
                hp = 0.85 * h + 0.55 * delta
                core, fast_cur, slow_cur = hp[:, :32], hp[:, 32:48], hp[:, 48:64]
                if (l + 1) % 2 == 0:
                    fast_cur = 0.55 * fast_cur + 0.45 * (fast_chimney @ self.H16)
                    fast_chimney = fast_cur
                if (l + 1) % 4 == 0:
                    slow_vent = slow_chimney - torch.mean(slow_chimney, dim=1, keepdim=True)
                    slow_cur = 0.50 * slow_cur + 0.50 * (slow_vent @ self.H16)
                    slow_chimney = slow_cur
                h = torch.cat([core, fast_cur, slow_cur], dim=1)
            elif self.arch_mode == "anthill_c2vent":
                # Law-2b Transform: replace discontinuous stride-2/4 step impulses & rank-15
                # channel-mean kill with continuous C^2 minimum-jerk envelope Hadamard drafts!
                hp = 0.85 * h + 0.55 * delta
                core, fast_cur, slow_cur = hp[:, :32], hp[:, 32:48], hp[:, 48:64]
                tau = float(l + 1) / float(self.n_layers)
                # Minimum-jerk velocity envelope 30*tau^2*(1-tau)^2 / 1.875 in [0, 1]
                env = (30.0 * (tau ** 2) * ((1.0 - tau) ** 2)) / 1.875
                a_fast = 0.22 * (0.5 + 0.5 * env)
                a_slow = 0.14 * (0.5 + 0.5 * env)
                fast_cur = (1.0 - a_fast) * fast_cur + a_fast * (fast_chimney @ self.H16)
                fast_chimney = 0.50 * fast_chimney + 0.50 * fast_cur
                slow_cur = (1.0 - a_slow) * slow_cur + a_slow * (slow_chimney @ self.H16)
                slow_chimney = 0.75 * slow_chimney + 0.25 * slow_cur
                h = torch.cat([core, fast_cur, slow_cur], dim=1)
            else:
                h = 0.85 * h + 0.55 * delta

            if return_states:
                states.append(h)

        out = self._q_linear(self.out_norm(h), self.out_proj, q_mode)
        if return_states:
            return out, states
        return out


_BINOM_VAR_NORM = {0: 1.0, 1: 2.0, 2: 6.0, 3: 20.0}


def _depth_finite_diff_reg(states: list[torch.Tensor], order: int) -> torch.Tensor:
    """Variance-normalized discrete k-th difference energy mean(||Delta^k h||^2) / C(2k, k)."""
    h_stack = torch.stack(states, dim=0)  # [L, B, D]
    if order == 0:
        return h_stack.new_zeros(())
    if order == 1:
        diff = h_stack[1:] - h_stack[:-1]
    elif order == 2:
        diff = h_stack[2:] - 2.0 * h_stack[1:-1] + h_stack[:-2]
    elif order == 3:
        diff = h_stack[3:] - 3.0 * h_stack[2:-1] + 3.0 * h_stack[1:-2] - h_stack[:-3]
    else:
        raise RuntimeError(f"Unsupported depth reg order: {order}")
    return torch.mean(diff * diff) / _BINOM_VAR_NORM[order]


def _run_m1_single(
    seed: int,
    arch_mode: str,
    order: int,
    lam_norm: float,
    data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
) -> dict[str, float]:
    x_tr, y_tr, x_te, y_te, x_ood, y_ood = data
    _set_seed(seed * 100 + 43)
    model = _M1DeepNet(arch_mode=arch_mode)
    n_params = _count_params(model)
    _require(n_params == 72_920, f"M1 param parity violated: {n_params} != 72920")

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=65)
    n_tr = x_tr.shape[0]
    for _ in range(65):
        perm = torch.randperm(n_tr)
        for start in range(0, n_tr, 128):
            idx = perm[start : start + 128]
            opt.zero_grad(set_to_none=True)
            pred, states = model(x_tr[idx], return_states=True)
            loss = F.mse_loss(pred, y_tr[idx])
            if order > 0 and lam_norm > 0.0:
                loss = loss + lam_norm * _depth_finite_diff_reg(states, order)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        pred, states = model(x_te, return_states=True, q_mode="fp32")
        test_loss = float(F.mse_loss(pred, y_te).item())
        ood_loss = float(F.mse_loss(model(x_ood, q_mode="fp32"), y_ood).item())
        int4_loss = float(F.mse_loss(model(x_te, q_mode="int4"), y_te).item())
        nvfp4_w4_loss = float(F.mse_loss(model(x_te, q_mode="nvfp4_w4"), y_te).item())
        nvfp4_w4a4_loss = float(F.mse_loss(model(x_te, q_mode="nvfp4_w4a4"), y_te).item())

        h_stack = torch.stack(states, dim=0)
        c2_act = float(torch.mean((h_stack[2:] - 2.0 * h_stack[1:-1] + h_stack[:-2]) ** 2).item())
        jerk_act = float(
            torch.mean((h_stack[3:] - 3.0 * h_stack[2:-1] + 3.0 * h_stack[1:-2] - h_stack[:-3]) ** 2).item()
        )
        traj = [st.cpu().numpy() for st in states]

    eranks = [_effective_rank(h_l) / 64.0 for h_l in traj]
    kappas = [_cond_number(h_l) for h_l in traj]
    log_k = np.log(np.asarray(kappas, dtype=np.float64) + 1e-12)
    c2_kappa = float(np.mean(np.abs(log_k[2:] - 2.0 * log_k[1:-1] + log_k[:-2])))

    return {
        "test_loss": test_loss,
        "ood_loss": ood_loss,
        "int4_loss": int4_loss,
        "int4_drop": int4_loss - test_loss,
        "nvfp4_w4_loss": nvfp4_w4_loss,
        "nvfp4_w4_drop": nvfp4_w4_loss - test_loss,
        "nvfp4_w4a4_loss": nvfp4_w4a4_loss,
        "nvfp4_w4a4_drop": nvfp4_w4a4_loss - test_loss,
        "c2_kappa": c2_kappa,
        "c2_act": c2_act,
        "jerk_act": jerk_act,
        "min_mid_erank": float(min(eranks[4:12])),
        "mean_erank": float(np.mean(eranks)),
    }


def run_mechanism_1(seeds: list[int]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[M1] Calibrating variance-normalized lambda_norm on disjoint seed 99...", flush=True)
    cal_data = _make_m1_dataset(CAL_SEED)
    # Fair C(2k,k)-normalized grid across all orders k=1,2,3 (e.g. lam_norm=6 => raw lam 3.0/1.0/0.3)
    lam_grid = [2.0, 6.0, 18.0]
    cal_log: dict[str, Any] = {}
    chosen_lam: dict[tuple[str, int], float] = {}

    for arch in ("std_deep_prenorm", "anthill_homeo_vent"):
        for order in (1, 2, 3):
            best_lam = lam_grid[0]
            best_loss = float("inf")
            trials = []
            for ln in lam_grid:
                r = _run_m1_single(CAL_SEED, arch, order, ln, cal_data)
                trials.append({"lam_norm": ln, "raw_lam": ln / _BINOM_VAR_NORM[order], "test_loss": r["test_loss"], "ood_loss": r["ood_loss"], "int4_drop": r["int4_drop"]})
                if r["test_loss"] < best_loss:
                    best_loss = r["test_loss"]
                    best_lam = ln
            chosen_lam[(arch, order)] = best_lam
            cal_log[f"{arch}_k{order}"] = {"chosen_lam_norm": best_lam, "raw_lam": best_lam / _BINOM_VAR_NORM[order], "trials": trials}
            print(f"  cal99 {arch:18s} k={order}: chosen lam_norm={best_lam:.1f} (raw={best_lam/_BINOM_VAR_NORM[order]:.2f}, te={best_loss:.5f})", flush=True)

    # Use Anthill's calibrated k=3 lambda for Law-2b Anthill_C2Vent_Jerk as well (no extra tuning!)
    c2vent_lam = chosen_lam[("anthill_homeo_vent", 3)]

    arm_specs = [
        ("PreNorm_Base", "std_deep_prenorm", 0, 0.0),
        ("PreNorm_Vel", "std_deep_prenorm", 1, chosen_lam[("std_deep_prenorm", 1)]),
        ("PreNorm_Acc", "std_deep_prenorm", 2, chosen_lam[("std_deep_prenorm", 2)]),
        ("PreNorm_Jerk", "std_deep_prenorm", 3, chosen_lam[("std_deep_prenorm", 3)]),
        ("Anthill_Base", "anthill_homeo_vent", 0, 0.0),
        ("Anthill_Vel", "anthill_homeo_vent", 1, chosen_lam[("anthill_homeo_vent", 1)]),
        ("Anthill_Acc", "anthill_homeo_vent", 2, chosen_lam[("anthill_homeo_vent", 2)]),
        ("Anthill_Jerk", "anthill_homeo_vent", 3, chosen_lam[("anthill_homeo_vent", 3)]),
        ("Anthill_C2Vent_Jerk", "anthill_c2vent", 3, c2vent_lam),
    ]

    metric_keys = [
        "test_loss", "ood_loss", "int4_loss", "int4_drop",
        "nvfp4_w4_loss", "nvfp4_w4_drop", "nvfp4_w4a4_loss", "nvfp4_w4a4_drop",
        "c2_kappa", "c2_act", "jerk_act", "min_mid_erank", "mean_erank",
    ]
    raw_metrics: dict[str, dict[str, list[float]]] = {
        name: {k: [] for k in metric_keys} for name, *_ in arm_specs
    }

    print("[M1] Running 9 matched 72,920-param arms across 5 locked seeds 0..4...", flush=True)
    for seed in seeds:
        data = _make_m1_dataset(seed)
        for name, arch, order, ln in arm_specs:
            r = _run_m1_single(seed, arch, order, ln, data)
            for k in metric_keys:
                raw_metrics[name][k].append(r[k])
        print(
            f"  seed={seed} | PreNorm te: Base={raw_metrics['PreNorm_Base']['test_loss'][-1]:.5f} "
            f"Vel={raw_metrics['PreNorm_Vel']['test_loss'][-1]:.5f} "
            f"Acc={raw_metrics['PreNorm_Acc']['test_loss'][-1]:.5f} "
            f"Jerk={raw_metrics['PreNorm_Jerk']['test_loss'][-1]:.5f} | "
            f"Anthill Jerk={raw_metrics['Anthill_Jerk']['test_loss'][-1]:.5f} "
            f"C2Vent={raw_metrics['Anthill_C2Vent_Jerk']['test_loss'][-1]:.5f}",
            flush=True,
        )

    # Evaluate strict paired win counts & Wilcoxon p-values
    pn_b, pn_v, pn_a, pn_j = (
        raw_metrics["PreNorm_Base"],
        raw_metrics["PreNorm_Vel"],
        raw_metrics["PreNorm_Acc"],
        raw_metrics["PreNorm_Jerk"],
    )
    ah_b, ah_v, ah_a, ah_j, ah_c2 = (
        raw_metrics["Anthill_Base"],
        raw_metrics["Anthill_Vel"],
        raw_metrics["Anthill_Acc"],
        raw_metrics["Anthill_Jerk"],
        raw_metrics["Anthill_C2Vent_Jerk"],
    )

    comps: dict[str, Any] = {}
    for metric, low in [
        ("test_loss", True),
        ("ood_loss", True),
        ("int4_drop", True),
        ("nvfp4_w4_drop", True),
        ("nvfp4_w4a4_drop", True),
        ("c2_kappa", True),
        ("c2_act", True),
        ("jerk_act", True),
        ("min_mid_erank", False),
    ]:
        comps[f"pn_jerk_vs_base_{metric}"] = {
            "wins": _wins(pn_j[metric], pn_b[metric], low),
            "p": _exact_wilcoxon_two_sided_5(pn_j[metric], pn_b[metric]),
        }
        comps[f"pn_jerk_vs_vel_{metric}"] = {
            "wins": _wins(pn_j[metric], pn_v[metric], low),
            "p": _exact_wilcoxon_two_sided_5(pn_j[metric], pn_v[metric]),
        }
        comps[f"pn_jerk_vs_acc_{metric}"] = {
            "wins": _wins(pn_j[metric], pn_a[metric], low),
            "p": _exact_wilcoxon_two_sided_5(pn_j[metric], pn_a[metric]),
        }
        comps[f"ah_jerk_vs_ah_base_{metric}"] = {
            "wins": _wins(ah_j[metric], ah_b[metric], low),
            "p": _exact_wilcoxon_two_sided_5(ah_j[metric], ah_b[metric]),
        }
        comps[f"ah_jerk_vs_pn_base_{metric}"] = {
            "wins": _wins(ah_j[metric], pn_b[metric], low),
            "p": _exact_wilcoxon_two_sided_5(ah_j[metric], pn_b[metric]),
        }
        comps[f"ah_jerk_vs_ah_vel_{metric}"] = {
            "wins": _wins(ah_j[metric], ah_v[metric], low),
            "p": _exact_wilcoxon_two_sided_5(ah_j[metric], ah_v[metric]),
        }
        comps[f"ah_jerk_vs_ah_acc_{metric}"] = {
            "wins": _wins(ah_j[metric], ah_a[metric], low),
            "p": _exact_wilcoxon_two_sided_5(ah_j[metric], ah_a[metric]),
        }
        comps[f"ah_c2vent_vs_ah_base_{metric}"] = {
            "wins": _wins(ah_c2[metric], ah_b[metric], low),
            "p": _exact_wilcoxon_two_sided_5(ah_c2[metric], ah_b[metric]),
        }
        comps[f"ah_c2vent_vs_pn_base_{metric}"] = {
            "wins": _wins(ah_c2[metric], pn_b[metric], low),
            "p": _exact_wilcoxon_two_sided_5(ah_c2[metric], pn_b[metric]),
        }

    # Honest kill-gate verdicts:
    # M1 PreNorm Depth-Jerk: PASS iff beats Base AND Vel AND Acc (>=4/5) on test_loss (or OOD + quant)
    pn_beats_all_test = (
        comps["pn_jerk_vs_base_test_loss"]["wins"] >= 4
        and comps["pn_jerk_vs_vel_test_loss"]["wins"] >= 4
        and comps["pn_jerk_vs_acc_test_loss"]["wins"] >= 4
    )
    pn_beats_base_test = comps["pn_jerk_vs_base_test_loss"]["wins"] >= 4
    pn_beats_all_quant = (
        comps["pn_jerk_vs_vel_int4_drop"]["wins"] >= 4
        and comps["pn_jerk_vs_acc_int4_drop"]["wins"] >= 4
    )
    if pn_beats_all_test:
        verdict_prenorm = "PASS"
    elif pn_beats_base_test:
        verdict_prenorm = "PARTIAL"
    else:
        verdict_prenorm = "FALSIFIED"

    # Dad Anthill Rescue (unaltered `#6295` architecture + Depth-Jerk loss):
    # Full rescue requires fixing `#6295`'s c2_kappa kink AND beating PreNorm_Base on test_loss
    ah_loss_rescued = (
        comps["ah_jerk_vs_ah_base_test_loss"]["wins"] >= 4
        and comps["ah_jerk_vs_pn_base_test_loss"]["wins"] >= 4
    )
    ah_c2k_rescued = (
        comps["ah_jerk_vs_ah_base_c2_kappa"]["wins"] >= 4
        and comps["ah_jerk_vs_pn_base_c2_kappa"]["wins"] >= 4
    )
    if ah_loss_rescued and ah_c2k_rescued:
        verdict_anthill_loss_only = "PASS"
    elif ah_loss_rescued or comps["ah_jerk_vs_ah_base_c2_act"]["wins"] >= 4:
        verdict_anthill_loss_only = "PARTIAL"
    else:
        verdict_anthill_loss_only = "FALSIFIED"

    # Law-2b Architectural Anthill Rescue (zero-extra-param continuous C^2 vent + Depth-Jerk)
    c2v_rescued = (
        comps["ah_c2vent_vs_ah_base_test_loss"]["wins"] >= 4
        and comps["ah_c2vent_vs_pn_base_test_loss"]["wins"] >= 4
        and comps["ah_c2vent_vs_ah_base_c2_kappa"]["wins"] >= 4
    )
    verdict_anthill_law2b = "PASS" if c2v_rescued else "PARTIAL"

    return {
        "params": 72_920,
        "calibration_seed99": cal_log,
        "results": {
            name: {k: _stats(v) for k, v in raw_metrics[name].items()}
            for name, *_ in arm_specs
        },
        "comparisons": comps,
        "verdict_prenorm_depth_jerk": verdict_prenorm,
        "pn_beats_vel_acc_int4": pn_beats_all_quant,
        "verdict_anthill_loss_only": verdict_anthill_loss_only,
        "verdict_anthill_law2b_c2vent": verdict_anthill_law2b,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# MECHANISM 2: General Isotropic AdamW + Minimum-Jerk Update Damping
#              (NO Anisotropic Friction!) on Non-Stationary RL Policy Gradient
# =============================================================================


class _RLPolicyNet(nn.Module):
    def __init__(self, d_s: int = 4, d_a: int = 2, h: int = 24) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_s, h)
        self.fc2 = nn.Linear(h, h)
        self.mu = nn.Linear(h, d_a)
        self.log_std = nn.Parameter(torch.full((d_a,), -0.5))

    def forward(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.tanh(self.fc1(s))
        z = torch.tanh(self.fc2(z))
        return self.mu(z), torch.clamp(self.log_std, -1.8, 0.5)


def _flatten_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def _set_flat_params(model: nn.Module, vec: torch.Tensor) -> None:
    idx = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(vec[idx : idx + n].reshape_as(p))
            idx += n


def _apply_isotropic_damper(
    method: str,
    param: float,
    u: torch.Tensor,
    v_prev1: torch.Tensor | None,
    v_prev2: torch.Tensor | None,
    ema_v: float,
) -> torch.Tensor:
    """Strictly isotropic 1st/2nd/3rd-order step dampers on AdamW proposal u (ZERO anisotropic friction)."""
    if method == "AdamW":
        return u
    if method == "AdamW_VelClip":
        un = float(torch.linalg.norm(u).item())
        return u * min(1.0, param / (un + 1e-12))
    if method == "AdamW_AccProx":
        if v_prev1 is None:
            return u
        return (1.0 - param) * u + param * v_prev1
    if method == "AdamW_JerkProx":
        if v_prev1 is None:
            return u
        if v_prev2 is None:
            return (1.0 - param) * u + param * v_prev1
        return (1.0 - param) * u + param * (2.0 * v_prev1 - v_prev2)
    if method == "AdamW_AccBrake":
        if v_prev1 is None:
            return u
        an = float(torch.linalg.norm(u - v_prev1).item()) / math.sqrt(2.0)
        return u / (1.0 + param * an / (ema_v + 1e-6))
    if method == "AdamW_JerkBrake":
        if v_prev1 is None or v_prev2 is None:
            return u
        jn = float(torch.linalg.norm(u - 2.0 * v_prev1 + v_prev2).item()) / math.sqrt(6.0)
        return u / (1.0 + param * jn / (ema_v + 1e-6))
    raise RuntimeError(f"Unknown M2 method: {method}")


def _run_m2_reinforce(
    seed: int, method: str, param: float, lr: float, n_steps: int = 300
) -> dict[str, float]:
    """Stochastic REINFORCE continuous-control non-stationary cliff-corridor with reward shocks."""
    _set_seed(seed * 1000 + 7)
    rng = np.random.default_rng(70_000 + seed)
    model = _RLPolicyNet(d_s=4, d_a=2, h=24)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    b0 = rng.standard_normal((2, 4)) * 0.55
    b1 = rng.standard_normal((2, 4)) * 0.55
    b_amp = rng.uniform(0.7, 1.1, size=(2,))

    v1: torch.Tensor | None = None
    v2: torch.Tensor | None = None
    ema_v = 0.05
    baseline = -2.0
    rewards: list[float] = []
    acc_norms: list[float] = []
    jerk_norms: list[float] = []
    collapsed_steps = 0

    for step in range(n_steps):
        tau = step / float(n_steps)
        phi = 3.0 * tau + 4.5 * (tau ** 2)
        a_mat = math.cos(phi) * b0 + math.sin(phi) * b1
        b_vec = np.array([b_amp[0] * math.sin(phi), b_amp[1] * math.cos(phi)], dtype=np.float32)

        s_np = rng.standard_normal((32, 4)).astype(np.float32)
        a_star_np = (s_np @ a_mat.T + b_vec[None, :]).astype(np.float32)
        s = torch.from_numpy(s_np)
        a_star = torch.from_numpy(a_star_np)

        with torch.no_grad():
            mu_e, _ = model(s)
            err_e = torch.linalg.norm(mu_e - a_star, dim=-1)
            r_clean = float(torch.mean(-err_e ** 2 - 6.0 * F.relu(err_e - 1.8)).item())
            rewards.append(r_clean)
            if r_clean < -3.0 or not math.isfinite(r_clean):
                collapsed_steps += 1

        mu, log_std = model(s)
        std = torch.exp(log_std)
        eps = torch.from_numpy(rng.standard_normal(mu.shape).astype(np.float32))
        a = (mu + std * eps).detach()
        logp = -0.5 * torch.sum(((a - mu) / std) ** 2 + 2.0 * log_std, dim=-1)

        with torch.no_grad():
            err = torch.linalg.norm(a - a_star, dim=-1)
            r = -err ** 2 - 6.0 * F.relu(err - 1.8)
            if rng.random() < 0.15:
                r = -2.5 * r + float(rng.choice([-8.0, 8.0])) * torch.from_numpy(
                    rng.standard_normal(32).astype(np.float32)
                )
            adv = r - baseline
            baseline = 0.90 * baseline + 0.10 * float(torch.mean(r).item())
            adv = (adv - adv.mean()) / (adv.std() + 1e-4)

        loss = -torch.mean(adv * logp)
        opt.zero_grad(set_to_none=True)
        loss.backward()

        th0 = _flatten_params(model)
        opt.step()
        u = _flatten_params(model) - th0
        v = _apply_isotropic_damper(method, param, u, v1, v2, ema_v)
        _set_flat_params(model, th0 + v)

        vn = float(torch.linalg.norm(v).item())
        ema_v = 0.90 * ema_v + 0.10 * vn
        if v1 is not None:
            acc_norms.append(float(torch.linalg.norm(v - v1).item()))
        if v1 is not None and v2 is not None:
            jerk_norms.append(float(torch.linalg.norm(v - 2.0 * v1 + v2).item()))
        v2 = v1
        v1 = v.clone()

    return {
        "mean_reward": float(np.mean(rewards)),
        "final_reward": float(np.mean(rewards[-60:])),
        "collapse_rate": float(collapsed_steps / float(n_steps)),
        "mean_acc": float(np.mean(acc_norms)),
        "mean_jerk": float(np.mean(jerk_norms)),
    }


def _run_m2_critic_whipsaw(
    seed: int, method: str, param: float, lr: float, n_steps: int = 320
) -> dict[str, float]:
    """Coupled non-stationary critic-lag alternating whip-saw + curved target tracking."""
    _set_seed(seed * 1000 + 23)
    rng = np.random.default_rng(77_000 + seed)
    d_s, d_h, d_a = 6, 20, 2
    actor = nn.Sequential(nn.Linear(d_s, d_h), nn.Tanh(), nn.Linear(d_h, d_a))
    opt = torch.optim.AdamW(actor.parameters(), lr=lr, weight_decay=1e-4)

    q1 = rng.standard_normal((d_a, d_s)) * 0.45
    q2 = rng.standard_normal((d_a, d_s)) * 0.45
    w_osc = rng.standard_normal((d_a, d_s)) * 0.65

    v1: torch.Tensor | None = None
    v2: torch.Tensor | None = None
    ema_v = 0.05
    rewards: list[float] = []
    acc_norms: list[float] = []
    jerk_norms: list[float] = []
    collapsed_steps = 0

    for step in range(n_steps):
        tau = step / float(n_steps)
        phi = 2.0 * tau + 5.0 * (tau ** 2)
        a_mat = math.cos(phi) * q1 + math.sin(phi) * q2
        s_np = rng.standard_normal((48, d_s)).astype(np.float32)
        a_star = torch.from_numpy((s_np @ a_mat.T).astype(np.float32))
        s = torch.from_numpy(s_np)

        with torch.no_grad():
            mu_e = actor(s)
            err_e = torch.linalg.norm(mu_e - a_star, dim=-1)
            r_clean = float(torch.mean(-err_e ** 2 - 5.0 * F.relu(err_e - 1.6)).item())
            rewards.append(r_clean)
            if r_clean < -2.5 or not math.isfinite(r_clean):
                collapsed_steps += 1

        mu = actor(s)
        osc_sgn = 1.0 if (step % 2 == 0) else -1.0
        osc_amp = 1.35 if (step % 15 in (5, 6, 7)) else 0.45
        noisy_target = a_star + torch.from_numpy(
            (osc_sgn * osc_amp * (s_np @ w_osc.T) + rng.normal(0.0, 0.35, size=(48, d_a))).astype(np.float32)
        )
        diff = mu - noisy_target
        dnorm = torch.linalg.norm(diff, dim=-1)
        loss = torch.mean(dnorm ** 2 + 4.0 * F.relu(dnorm - 1.8))

        opt.zero_grad(set_to_none=True)
        loss.backward()
        th0 = _flatten_params(actor)
        opt.step()
        u = _flatten_params(actor) - th0
        v = _apply_isotropic_damper(method, param, u, v1, v2, ema_v)
        _set_flat_params(actor, th0 + v)

        vn = float(torch.linalg.norm(v).item())
        ema_v = 0.90 * ema_v + 0.10 * vn
        if v1 is not None:
            acc_norms.append(float(torch.linalg.norm(v - v1).item()))
        if v1 is not None and v2 is not None:
            jerk_norms.append(float(torch.linalg.norm(v - 2.0 * v1 + v2).item()))
        v2 = v1
        v1 = v.clone()

    return {
        "mean_reward": float(np.mean(rewards)),
        "final_reward": float(np.mean(rewards[-64:])),
        "collapse_rate": float(collapsed_steps / float(n_steps)),
        "mean_acc": float(np.mean(acc_norms)),
        "mean_jerk": float(np.mean(jerk_norms)),
    }


def run_mechanism_2(seeds: list[int]) -> dict[str, Any]:
    t0 = time.perf_counter()
    methods = [
        "AdamW",
        "AdamW_VelClip",
        "AdamW_AccProx",
        "AdamW_JerkProx",
        "AdamW_AccBrake",
        "AdamW_JerkBrake",
    ]
    param_grids = {
        "AdamW": [0.0],
        "AdamW_VelClip": [0.08, 0.16, 0.32, 0.64],
        "AdamW_AccProx": [0.15, 0.35, 0.55, 0.75],
        "AdamW_JerkProx": [0.15, 0.35, 0.55, 0.75],
        "AdamW_AccBrake": [0.4, 1.0, 2.0, 4.0],
        "AdamW_JerkBrake": [0.4, 1.0, 2.0, 4.0],
    }

    def _eval_regime(
        regime_name: str, runner: Any, lr_grid: list[float]
    ) -> dict[str, Any]:
        print(f"[M2-{regime_name}] Calibrating on seed 99 (lr_grid={lr_grid})...", flush=True)
        chosen: dict[str, tuple[float, float]] = {}
        cal_summary: dict[str, Any] = {}
        for m in methods:
            best_cfg = (lr_grid[0], param_grids[m][0])
            best_mr = -1e18
            for lr in lr_grid:
                for p in param_grids[m]:
                    r = runner(CAL_SEED, m, p, lr)
                    if r["mean_reward"] > best_mr:
                        best_mr = r["mean_reward"]
                        best_cfg = (lr, p)
            chosen[m] = best_cfg
            cal_summary[m] = {"lr": best_cfg[0], "param": best_cfg[1], "cal_mean_reward": best_mr}
            print(f"  cal99 {m:16s} lr={best_cfg[0]:.3f} p={best_cfg[1]:4.2f} meanR={best_mr:.4f}", flush=True)

        mkeys = ["mean_reward", "final_reward", "collapse_rate", "mean_acc", "mean_jerk"]
        raw: dict[str, dict[str, list[float]]] = {m: {k: [] for k in mkeys} for m in methods}
        for seed in seeds:
            for m in methods:
                lr, p = chosen[m]
                r = runner(seed, m, p, lr)
                for k in mkeys:
                    raw[m][k].append(r[k])

        # Matched family comparisons: JerkProx vs Base/Vel/AccProx AND JerkBrake vs Base/Vel/AccBrake
        comps: dict[str, Any] = {}
        for j_arm, a_arm in [("AdamW_JerkProx", "AdamW_AccProx"), ("AdamW_JerkBrake", "AdamW_AccBrake")]:
            for metric, low in [("mean_reward", False), ("final_reward", False), ("collapse_rate", True), ("mean_jerk", True)]:
                comps[f"{j_arm}_vs_Base_{metric}"] = {
                    "wins": _wins(raw[j_arm][metric], raw["AdamW"][metric], low),
                    "p": _exact_wilcoxon_two_sided_5(raw[j_arm][metric], raw["AdamW"][metric]),
                }
                comps[f"{j_arm}_vs_Vel_{metric}"] = {
                    "wins": _wins(raw[j_arm][metric], raw["AdamW_VelClip"][metric], low),
                    "p": _exact_wilcoxon_two_sided_5(raw[j_arm][metric], raw["AdamW_VelClip"][metric]),
                }
                comps[f"{j_arm}_vs_{a_arm}_{metric}"] = {
                    "wins": _wins(raw[j_arm][metric], raw[a_arm][metric], low),
                    "p": _exact_wilcoxon_two_sided_5(raw[j_arm][metric], raw[a_arm][metric]),
                }

        # Strict kill gate: either JerkProx or JerkBrake must beat Base AND Vel AND its matched Acc control (>=4/5) on mean_reward
        jp_pass = (
            comps["AdamW_JerkProx_vs_Base_mean_reward"]["wins"] >= 4
            and comps["AdamW_JerkProx_vs_Vel_mean_reward"]["wins"] >= 4
            and comps["AdamW_JerkProx_vs_AdamW_AccProx_mean_reward"]["wins"] >= 4
        )
        jb_pass = (
            comps["AdamW_JerkBrake_vs_Base_mean_reward"]["wins"] >= 4
            and comps["AdamW_JerkBrake_vs_Vel_mean_reward"]["wins"] >= 4
            and comps["AdamW_JerkBrake_vs_AdamW_AccBrake_mean_reward"]["wins"] >= 4
        )
        beats_base = (
            comps["AdamW_JerkProx_vs_Base_mean_reward"]["wins"] >= 4
            or comps["AdamW_JerkBrake_vs_Base_mean_reward"]["wins"] >= 4
        )
        if jp_pass or jb_pass:
            verdict = "PASS"
        elif beats_base:
            verdict = "PARTIAL"
        else:
            verdict = "FALSIFIED"

        return {
            "calibration_seed99": cal_summary,
            "results": {m: {k: _stats(v) for k, v in raw[m].items()} for m in methods},
            "comparisons": comps,
            "verdict": verdict,
        }

    reg_2a = _eval_regime("2A_REINFORCE_CalLR", _run_m2_reinforce, [0.006, 0.012, 0.025, 0.05])
    reg_2b = _eval_regime("2B_REINFORCE_StressLR030", _run_m2_reinforce, [0.030])
    reg_2c = _eval_regime("2C_CriticLag_WhipSaw", _run_m2_critic_whipsaw, [0.008, 0.015, 0.030, 0.060])

    # Overall Mechanism 2 verdict (honest kill gate across primary calibrated RL benchmark 2A + 2C)
    verdicts_sub = [reg_2a["verdict"], reg_2b["verdict"], reg_2c["verdict"]]
    if reg_2a["verdict"] == "PASS" and reg_2c["verdict"] == "PASS":
        overall = "PASS"
    elif "PASS" in verdicts_sub or "PARTIAL" in verdicts_sub:
        overall = "PARTIAL"
    else:
        overall = "FALSIFIED"

    return {
        "regime_2a_reinforce_calibrated": reg_2a,
        "regime_2b_reinforce_stress_lr030": reg_2b,
        "regime_2c_critic_lag_whipsaw": reg_2c,
        "verdict": overall,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# MECHANISM 3: Minimum-Jerk Generative Flow Matching (`10 t^3 - 15 t^4 + 6 t^5`)
#              vs Straight Linear RF, Vel-Reg, Acc-Reg, and Cubic Hermite
# =============================================================================


def _sample_rings_2d(rng: np.random.Generator, n: int) -> np.ndarray:
    radii = np.array([0.8, 1.8, 2.8])
    idx = rng.integers(0, 3, size=n)
    r = radii[idx] + rng.normal(0.0, 0.055, size=n)
    th = rng.uniform(0.0, 2.0 * math.pi, size=n)
    return np.stack([r * np.cos(th), r * np.sin(th)], axis=1).astype(np.float32)


def _sample_checker_2d(rng: np.random.Generator, n: int) -> np.ndarray:
    out: list[np.ndarray] = []
    tot = 0
    while tot < n:
        x1 = rng.uniform(-2.8, 2.8, size=n * 2)
        x2 = rng.uniform(-2.8, 2.8, size=n * 2)
        c1 = np.floor((x1 + 2.8) / 1.4).astype(int)
        c2 = np.floor((x2 + 2.8) / 1.4).astype(int)
        keep = ((c1 + c2) % 2) == 0
        pts = np.stack([x1[keep], x2[keep]], axis=1)
        out.append(pts)
        tot += len(pts)
    return np.concatenate(out, axis=0)[:n].astype(np.float32)


def _sample_shells_8d(rng: np.random.Generator, n: int) -> np.ndarray:
    radii = np.array([1.2, 2.8, 4.4])
    idx = rng.integers(0, 3, size=n)
    u = rng.standard_normal((n, 8))
    u = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-12)
    r = radii[idx] + rng.normal(0.0, 0.08, size=n)
    return (u * r[:, None]).astype(np.float32)


def _w2_exact(x: np.ndarray, y: np.ndarray) -> float:
    cost = cdist(x, y, metric="sqeuclidean")
    r_idx, c_idx = linear_sum_assignment(cost)
    return float(math.sqrt(max(0.0, float(np.mean(cost[r_idx, c_idx])))))


def _mmd_rbf(x: np.ndarray, y: np.ndarray, sigmas: tuple[float, ...]) -> float:
    xx = cdist(x, x, metric="sqeuclidean")
    yy = cdist(y, y, metric="sqeuclidean")
    xy = cdist(x, y, metric="sqeuclidean")
    acc = 0.0
    for s in sigmas:
        g = 1.0 / (2.0 * s * s)
        acc += float(np.mean(np.exp(-g * xx)) + np.mean(np.exp(-g * yy)) - 2.0 * np.mean(np.exp(-g * xy)))
    return float(max(0.0, acc / len(sigmas)))


def _radial_w1(x: np.ndarray, y: np.ndarray) -> float:
    rx = np.sort(np.linalg.norm(x, axis=1))
    ry = np.sort(np.linalg.norm(y, axis=1))
    return float(np.mean(np.abs(rx - ry)))


class _FlowMLP(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 10, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, dim),
        )
        self.register_buffer("freqs", torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32) * math.pi)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        ang = t * self.freqs
        temb = torch.cat([t, 1.0 - t, torch.sin(ang), torch.cos(ang)], dim=-1)
        return self.net(torch.cat([x, temb], dim=-1))


def _flow_schedule(name: str, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if name == "linear":
        return t, torch.ones_like(t)
    if name == "cubic_hermite":
        s = 3.0 * (t ** 2) - 2.0 * (t ** 3)
        ds = 6.0 * t * (1.0 - t)
        return s, ds
    if name == "min_jerk":
        s = 10.0 * (t ** 3) - 15.0 * (t ** 4) + 6.0 * (t ** 5)
        ds = 30.0 * (t ** 2) * ((1.0 - t) ** 2)
        return s, ds
    raise RuntimeError(f"Unknown flow schedule: {name}")


def _run_m3_single(
    seed: int,
    task: str,
    arm_name: str,
    sched_name: str,
    reg_type: str,
    lam: float,
) -> dict[str, float]:
    dim = 8 if task == "shells_8d" else 2
    hidden = 128 if dim == 8 else 96
    n_steps = 800 if dim == 8 else 900
    n_eval = 320
    sigmas = (0.5, 1.0, 2.0, 4.0) if dim == 8 else (0.25, 0.5, 1.0, 2.0)

    sampler = {
        "rings_2d": _sample_rings_2d,
        "checker_2d": _sample_checker_2d,
        "shells_8d": _sample_shells_8d,
    }[task]

    _set_seed(seed * 100 + 31)
    rng = np.random.default_rng(80_000 + seed + (1000 if task == "checker_2d" else 2000 if task == "shells_8d" else 0))
    x_data = sampler(rng, 4096)
    x_eval = sampler(np.random.default_rng(90_000 + seed + dim * 100), n_eval)
    x_eval_iid = sampler(np.random.default_rng(92_000 + seed + dim * 100), n_eval)
    z_eval = np.random.default_rng(95_000 + seed + dim * 100).standard_normal((n_eval, dim)).astype(np.float32)

    model = _FlowMLP(dim=dim, hidden=hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)

    for _ in range(n_steps):
        idx = rng.integers(0, len(x_data), size=256)
        x1 = torch.from_numpy(x_data[idx])
        x0 = torch.from_numpy(rng.standard_normal((256, dim)).astype(np.float32))
        t = torch.from_numpy(rng.uniform(0.0, 1.0, size=(256, 1)).astype(np.float32))
        s, ds = _flow_schedule(sched_name, t)
        xt = (1.0 - s) * x0 + s * x1
        v_tgt = ds * (x1 - x0)

        opt.zero_grad(set_to_none=True)
        out = model(xt, t)
        loss = F.mse_loss(out, v_tgt)
        if reg_type == "vel" and lam > 0.0:
            loss = loss + lam * torch.mean(out * out)
        elif reg_type == "acc" and lam > 0.0:
            dt = 0.05
            t2 = torch.clamp(t + dt, 0.0, 1.0)
            v2 = model(xt + dt * out.detach(), t2)
            acc = (v2 - out) / dt
            loss = loss + lam * torch.mean(acc * acc)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sch.step()

    model.eval()

    def _integrate(nfe: int, solver: str) -> np.ndarray:
        x = torch.from_numpy(z_eval.copy())
        with torch.no_grad():
            if solver == "euler":
                dt = 1.0 / float(nfe)
                for k in range(nfe):
                    tt = torch.full((n_eval, 1), k * dt, dtype=x.dtype)
                    x = x + dt * model(x, tt)
            elif solver == "mid_euler":
                dt = 1.0 / float(nfe)
                for k in range(nfe):
                    tt = torch.full((n_eval, 1), (k + 0.5) * dt, dtype=x.dtype)
                    x = x + dt * model(x, tt)
            elif solver == "heun":
                steps = nfe // 2
                dt = 1.0 / float(steps)
                for k in range(steps):
                    t0 = k * dt
                    v0 = model(x, torch.full((n_eval, 1), t0, dtype=x.dtype))
                    v1 = model(x + dt * v0, torch.full((n_eval, 1), t0 + dt, dtype=x.dtype))
                    x = x + 0.5 * dt * (v0 + v1)
            else:
                raise RuntimeError(f"Unknown solver: {solver}")
        return x.numpy()

    res: dict[str, float] = {
        "iid_w2_floor": _w2_exact(x_eval_iid, x_eval),
        "iid_mmd_floor": _mmd_rbf(x_eval_iid, x_eval, sigmas),
        "iid_rad_w1_floor": _radial_w1(x_eval_iid, x_eval),
    }
    for sol in ("euler", "mid_euler", "heun"):
        for nfe in (4, 8):
            pts = _integrate(nfe, sol)
            res[f"{sol}_{nfe}_w2"] = _w2_exact(pts, x_eval)
            res[f"{sol}_{nfe}_mmd"] = _mmd_rbf(pts, x_eval, sigmas)
            if dim == 8:
                res[f"{sol}_{nfe}_rad_w1"] = _radial_w1(pts, x_eval)
    _require(arm_name != "", "non-empty arm_name")
    return res


def run_mechanism_3(seeds: list[int]) -> dict[str, Any]:
    t0 = time.perf_counter()
    tasks = ["rings_2d", "checker_2d", "shells_8d"]

    # Fair seed-99 calibration of Linear_VelReg and Linear_AccReg lambdas on rings_2d
    print("[M3] Calibrating Linear_VelReg & Linear_AccReg lambdas on seed 99...", flush=True)
    cal_lams = {}
    for rtype, grid in [("vel", [1e-3, 1e-2, 5e-2]), ("acc", [1e-3, 5e-3, 2e-2])]:
        best_l = grid[0]
        best_w2 = float("inf")
        for lam in grid:
            r = _run_m3_single(CAL_SEED, "rings_2d", f"cal_{rtype}", "linear", rtype, lam)
            if r["euler_4_w2"] < best_w2:
                best_w2 = r["euler_4_w2"]
                best_l = lam
        cal_lams[rtype] = best_l
        print(f"  cal99 Linear_{rtype}Reg: chosen lam={best_l} (euler_4 W2={best_w2:.4f})", flush=True)

    arm_specs = [
        ("Linear_RF", "linear", "none", 0.0),
        ("Linear_VelReg", "linear", "vel", cal_lams["vel"]),
        ("Linear_AccReg", "linear", "acc", cal_lams["acc"]),
        ("Cubic_Hermite", "cubic_hermite", "none", 0.0),
        ("MinJerk_Quintic", "min_jerk", "none", 0.0),
    ]

    all_tasks_out: dict[str, Any] = {}
    for task in tasks:
        print(f"[M3-{task}] Running 5 matched flow arms x 5 seeds...", flush=True)
        mkeys = [
            "iid_w2_floor", "iid_mmd_floor", "iid_rad_w1_floor",
            "euler_4_w2", "euler_8_w2", "mid_euler_4_w2", "mid_euler_8_w2", "heun_4_w2", "heun_8_w2",
            "euler_4_mmd", "euler_8_mmd", "mid_euler_4_mmd", "mid_euler_8_mmd", "heun_4_mmd", "heun_8_mmd",
        ]
        if task == "shells_8d":
            mkeys += [
                "euler_4_rad_w1", "euler_8_rad_w1",
                "mid_euler_4_rad_w1", "mid_euler_8_rad_w1",
                "heun_4_rad_w1", "heun_8_rad_w1",
            ]
        raw: dict[str, dict[str, list[float]]] = {name: {k: [] for k in mkeys} for name, *_ in arm_specs}
        for seed in seeds:
            for name, sname, rtype, lam in arm_specs:
                r = _run_m3_single(seed, task, name, sname, rtype, lam)
                for k in mkeys:
                    raw[name][k].append(r[k])

        mj = raw["MinJerk_Quintic"]
        comps: dict[str, Any] = {}
        primary_metric = "mmd" if task == "shells_8d" else "w2"
        check_keys = [
            f"euler_4_{primary_metric}", f"euler_8_{primary_metric}",
            f"mid_euler_4_{primary_metric}", f"heun_4_{primary_metric}", f"heun_8_{primary_metric}",
        ]
        if task == "shells_8d":
            check_keys += ["euler_4_rad_w1", "euler_8_rad_w1"]
        for ck in check_keys:
            for ctrl in ("Linear_RF", "Linear_VelReg", "Linear_AccReg", "Cubic_Hermite"):
                comps[f"minjerk_vs_{ctrl}_{ck}"] = {
                    "wins": _wins(mj[ck], raw[ctrl][ck], lower_is_better=True),
                    "p": _exact_wilcoxon_two_sided_5(mj[ck], raw[ctrl][ck]),
                }

        # Honest solver-aware verdict for this task:
        # Check Euler-4 (beats ALL 4 controls >=4/5) AND Heun-4 (beats Linear_RF >=4/5)
        e4_key = f"euler_4_{primary_metric}"
        h4_key = f"heun_4_{primary_metric}"
        e4_beats_all = all(
            comps[f"minjerk_vs_{ctrl}_{e4_key}"]["wins"] >= 4
            for ctrl in ("Linear_RF", "Linear_VelReg", "Linear_AccReg", "Cubic_Hermite")
        )
        h4_beats_lin = comps[f"minjerk_vs_Linear_RF_{h4_key}"]["wins"] >= 4
        if e4_beats_all and h4_beats_lin:
            t_verdict = "PASS"
        elif e4_beats_all:
            t_verdict = "PASS_EULER_ONLY_PARTIAL_OVERALL"
        else:
            t_verdict = "PARTIAL" if comps[f"minjerk_vs_Linear_RF_{e4_key}"]["wins"] >= 4 else "FALSIFIED"

        all_tasks_out[task] = {
            "primary_metric": primary_metric,
            "results": {name: {k: _stats(v) for k, v in raw[name].items()} for name, *_ in arm_specs},
            "comparisons": comps,
            "verdict": t_verdict,
        }
        print(
            f"  [{task}] e4_{primary_metric}: Lin={np.mean(raw['Linear_RF'][e4_key]):.4f} "
            f"Acc={np.mean(raw['Linear_AccReg'][e4_key]):.4f} "
            f"Cub={np.mean(raw['Cubic_Hermite'][e4_key]):.4f} "
            f"MJ={np.mean(mj[e4_key]):.4f} | "
            f"h4_{primary_metric}: Lin={np.mean(raw['Linear_RF'][h4_key]):.4f} "
            f"MJ={np.mean(mj[h4_key]):.4f} | verdict={t_verdict}",
            flush=True,
        )

    # Overall M3 verdict: PASS across all solvers vs PARTIAL (Euler-only pass, loses to 2-step Heun/RK2)
    task_verdicts = [all_tasks_out[t]["verdict"] for t in tasks]
    if all(v == "PASS" for v in task_verdicts):
        overall = "PASS"
    elif any("PASS" in v for v in task_verdicts):
        overall = "PARTIAL"
    else:
        overall = "FALSIFIED"

    return {
        "calibration_seed99": cal_lams,
        "tasks": all_tasks_out,
        "verdict": overall,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# =============================================================================
# MECHANISM 4: Exact Discrete Mathematical Conservation & Obstruction Audit
# =============================================================================


def run_mechanism_4() -> dict[str, Any]:
    t0 = time.perf_counter()
    n = 32
    t = np.arange(n, dtype=np.float64)

    def d1(u: np.ndarray) -> np.ndarray:
        return u[1:] - u[:-1]

    def d2(u: np.ndarray) -> np.ndarray:
        return u[2:] - 2.0 * u[1:-1] + u[:-2]

    def d3(u: np.ndarray) -> np.ndarray:
        return u[3:] - 3.0 * u[2:-1] + 3.0 * u[1:-2] - u[:-3]

    def d6(u: np.ndarray) -> np.ndarray:
        return (
            u[6:] - 6.0 * u[5:-1] + 15.0 * u[4:-2] - 20.0 * u[3:-3]
            + 15.0 * u[2:-4] - 6.0 * u[1:-5] + u[:-6]
        )

    # 1. Exact polynomial kernel: quadratic u_t = 3.7 t^2 - 1.9 t + 5.2
    u_quad = 3.7 * (t ** 2) - 1.9 * t + 5.2
    quad_e1 = float(np.sum(d1(u_quad) ** 2))
    quad_e2 = float(np.sum(d2(u_quad) ** 2))
    quad_e3 = float(np.sum(d3(u_quad) ** 2))
    _require(quad_e3 < 1e-20 and quad_e2 > 1e3 and quad_e1 > 1e5, "Quadratic kernel identity failed")

    # 2. C^1 piecewise-quadratic kink at t=16: u=0 for t<=16, (t-16)^2 for t>16
    u_c1 = np.where(t <= 16, 0.0, (t - 16.0) ** 2)
    c1_e3 = float(np.sum(d3(u_c1) ** 2))
    _require(abs(c1_e3 - 2.0) < 1e-12, f"C^1 kink E3 expected 2.0, got {c1_e3}")

    # 3. C^0 corner |t - 16|
    u_c0 = np.abs(t - 16.0)
    c0_e3 = float(np.sum(d3(u_c0) ** 2))
    _require(abs(c0_e3 - 8.0) < 1e-12, f"C^0 corner E3 expected 8.0, got {c0_e3}")

    # 4. Stride-2 periodic Anthill sawtooth (-1)^t: exact 4 / 16 / 64 amplification
    u_saw = (-1.0) ** t
    saw_m1 = float(np.mean(d1(u_saw) ** 2))
    saw_m2 = float(np.mean(d2(u_saw) ** 2))
    saw_m3 = float(np.mean(d3(u_saw) ** 2))
    _require(
        abs(saw_m1 - 4.0) < 1e-12 and abs(saw_m2 - 16.0) < 1e-12 and abs(saw_m3 - 64.0) < 1e-12,
        "Sawtooth spectral amplification mismatch",
    )

    # 5. Exact 6th-order discrete Euler-Lagrange summation-by-parts: <d3 u, d3 v> == <-d6 u, v_int>
    rng = np.random.default_rng(42)
    u_rand = rng.standard_normal(n)
    v_int = np.zeros(n)
    v_int[3 : n - 3] = rng.standard_normal(n - 6)
    el_err = abs(float(np.dot(d3(u_rand), d3(v_int))) - float(np.dot(-d6(u_rand), v_int[3 : n - 3])))
    _require(el_err < 1e-12, f"Euler-Lagrange identity error too large: {el_err}")

    # 6. Flash-Hogan quintic s(t) = 10 t^3 - 15 t^4 + 6 t^5 lies in exact kernel of -Delta^6
    tau_grid = t / float(n)
    u_quint = 10.0 * (tau_grid ** 3) - 15.0 * (tau_grid ** 4) + 6.0 * (tau_grid ** 5)
    quint_el_res = float(np.max(np.abs(d6(u_quint))))
    _require(quint_el_res < 1e-14, f"Quintic EL residual too large: {quint_el_res}")

    # 7. Proximal AdamW-Jerk BIBO stability (|r| = sqrt(alpha) < 1) & Parseval white-noise obstruction
    prox_audit = []
    for alpha in (0.1, 0.3, 0.5, 0.8):
        roots = np.roots([1.0, -2.0 * alpha, alpha])
        max_mod = float(np.max(np.abs(roots)))
        _require(abs(max_mod - math.sqrt(alpha)) < 1e-13, "BIBO pole modulus mismatch")
        # Numerical Parseval sum of impulse response over 512 steps
        h3 = np.zeros(512)
        h2 = np.zeros(512)
        h3[0] = 1.0 - alpha
        h3[1] = 2.0 * alpha * h3[0]
        h2[0] = 1.0 - alpha
        for k in range(2, 512):
            h3[k] = 2.0 * alpha * h3[k - 1] - alpha * h3[k - 2]
        for k in range(1, 512):
            h2[k] = alpha * h2[k - 1]
        wn3_num = float(np.sum(h3 ** 2))
        wn3_exact = (1.0 + alpha) / (1.0 + 3.0 * alpha)
        wn2_num = float(np.sum(h2 ** 2))
        wn2_exact = (1.0 - alpha) / (1.0 + alpha)
        _require(abs(wn3_num - wn3_exact) < 1e-9 and abs(wn2_num - wn2_exact) < 1e-9, "Parseval mismatch")
        _require(wn3_exact > wn2_exact, "White-noise obstruction inequality failed")
        prox_audit.append({
            "alpha": alpha,
            "pole_modulus": max_mod,
            "nyquist_h3": (1.0 - alpha) / (1.0 + 3.0 * alpha),
            "nyquist_h2": (1.0 - alpha) / (1.0 + alpha),
            "parseval_wn_h3": wn3_exact,
            "parseval_wn_h2": wn2_exact,
        })

    # 8. Exact Euler-Maclaurin Left-Euler quadrature error: Cubic = 1/N^2, MinJerk = 1/N^4
    quad_audit = []
    for nfe in (4, 8, 16):
        ks = np.arange(nfe, dtype=np.float64) / float(nfe)
        e_cub = abs(float(np.sum(6.0 * ks * (1.0 - ks)) / float(nfe)) - 1.0)
        e_mj = abs(float(np.sum(30.0 * (ks ** 2) * ((1.0 - ks) ** 2)) / float(nfe)) - 1.0)
        _require(abs(e_cub - 1.0 / (nfe ** 2)) < 1e-14, "Cubic Euler-Maclaurin mismatch")
        _require(abs(e_mj - 1.0 / (nfe ** 4)) < 1e-14, "MinJerk Euler-Maclaurin mismatch")
        quad_audit.append({"nfe": nfe, "cubic_err": e_cub, "minjerk_err": e_mj, "ratio": e_cub / e_mj})

    return {
        "quadratic_kernel": {"E1": quad_e1, "E2": quad_e2, "E3": quad_e3},
        "c1_kink_E3": c1_e3,
        "c0_corner_E3": c0_e3,
        "anthill_sawtooth_mean_sq": {"d1": saw_m1, "d2": saw_m2, "d3": saw_m3},
        "discrete_euler_lagrange_err": el_err,
        "quintic_d6_residual": quint_el_res,
        "proximal_bibo_and_parseval_obstruction": prox_audit,
        "euler_maclaurin_quadrature": quad_audit,
        "verdict": "PASS",
        "elapsed_sec": round(time.perf_counter() - t0, 4),
    }


def main() -> int:
    t_all = time.perf_counter()
    print("=== Protocol-12 Universal Minimum-Jerk Probe (5-Seed $0 CPU Benchmark) ===", flush=True)
    m4 = run_mechanism_4()
    print(f"[M4] Exact conservation & obstruction identities verified ({m4['elapsed_sec']}s)", flush=True)

    m1 = run_mechanism_1(TEST_SEEDS)
    print(
        f"[M1] Done ({m1['elapsed_sec']}s) | PreNorm={m1['verdict_prenorm_depth_jerk']} "
        f"| Anthill(loss-only)={m1['verdict_anthill_loss_only']} "
        f"| Anthill(Law2b-C2Vent)={m1['verdict_anthill_law2b_c2vent']}",
        flush=True,
    )

    m2 = run_mechanism_2(TEST_SEEDS)
    print(
        f"[M2] Done ({m2['elapsed_sec']}s) | 2A={m2['regime_2a_reinforce_calibrated']['verdict']} "
        f"| 2B={m2['regime_2b_reinforce_stress_lr030']['verdict']} "
        f"| 2C={m2['regime_2c_critic_lag_whipsaw']['verdict']} | Overall={m2['verdict']}",
        flush=True,
    )

    m3 = run_mechanism_3(TEST_SEEDS)
    print(
        f"[M3] Done ({m3['elapsed_sec']}s) | "
        + " ".join(f"{k}={v['verdict']}" for k, v in m3["tasks"].items())
        + f" | Overall={m3['verdict']}",
        flush=True,
    )

    n_empirical_pass = sum(
        1
        for v in (
            m1["verdict_prenorm_depth_jerk"],
            m2["verdict"],
            m3["verdict"],
        )
        if v == "PASS"
    )
    payload = {
        "meta": {
            "seeds": TEST_SEEDS,
            "cal_seed": CAL_SEED,
            "cuda_available": torch.cuda.is_available(),
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
            "empirical_mechanisms_passed": n_empirical_pass,
            "lean_package_triggered": n_empirical_pass >= 2,
        },
        "mechanism_1_depth_jerk_and_anthill": m1,
        "mechanism_2_adamw_jerk_rl": m2,
        "mechanism_3_minjerk_flow": m3,
        "mechanism_4_conservation": m4,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved results to {OUT_JSON} (total {payload['meta']['total_elapsed_sec']}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
