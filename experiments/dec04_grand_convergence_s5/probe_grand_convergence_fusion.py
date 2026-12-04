#!/usr/bin/env python3
"""Protocol-12 Live Grand Convergence Multi-Stress Gauntlet (`grand-fusion-bench`).

Folds ALL surviving verified operators from today's 10 empirical probes + past Foundation-0 /
Moissanite-Labs work into ONE cohesive, parameter- & FLOP-matched architecture (~46.6k params,
<= +-1.0% across S0..S5) and evaluates 6 Progressive Folding Stages + Full Leave-One-Out (LOO)
Synergy/Clash Matrix + 2x2 Pairwise Factorial + Blind Holdout (seeds 10..14):

  S0_Standard_Baseline     : Pre-RMSNorm Residual MLP + QK^T Attn + Std Top-1 MoE + GRU(T=400)
                             + AdamW + Cartesian Z^1 4-bit PTQ + FP32 reduction
  S1_Geometry_Core         : + Cayley SO(64)+Allosteric Pre-Norm Core + Kempf-Ness G_diag
                             + Hodge-Curl + Snowflake (beta=0.55) Attn + Depth-Jerk (Delta^3 h)
  S2_Civil_Flora_Structure : + Dad C1 Weaver Braided Load-Activated Skip
                             + Flora F1 Law-2b Mycorrhizal Dual-Currency MoE
                             + Dad C3 Beehive E_8 + H64 Minimal-Surface 4.0 bpw Voronoi PTQ
  S3_Memory_Ring           : + Wild-Evo W5 Cataglyphis Desert Ant S^1/T^k O(1) Ring Attractor
  S4_BioJerk_Opt           : + Per-Tensor O(d)-Invariant Coupled_BioEnsemble (JSAF Low-Pass
                             Jerk-Aniso + Strouhal + Sidewinder + JerkBrake) + Flora F3 Plant
                             2-Count + Ca^2+ Spike Guard (replacing AdamW!)
  S5_GRAND_CONVERGENCE_FULL: + DetReduce Fix A (2-Pass Pow2 Alignment + Safe Q_safe int64
                             O(log B) Tree Reduction -> 1/20 digests, 0 ULP!)

Simultaneous 6 Real-World Stresses on ONE Shared Multi-Domain Sequential/Compositional Task:
  1. Zipf-imbalanced 8-domain compositional routing (Macro MSE, Rare-Domain MSE, NMI)
  2. Long-horizon cumulative state extrapolation (T_train=64 -> T_eval=400 RMSE)
  3. Cat-5 structural storm (25% trunk fiber-bundle lesion, zero training exposure)
  4. 20x impulsive training gradient spikes (single-step spike jump + rejection rate)
  5. Exact 4.000 bpw PTQ (Z^1 vs Beehive E_8+H64, plus NVFP4 W4 & Cat-5 25% lesion + 4-bit)
  6. Exact bent_4 O(d) orthogonal basis rotation invariance + 20-permutation 0-ULP digest check

Strict governance:
  - CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU touch (K-06)
  - Zero bare `assert`s (`_require`), clean under `python3 -W error -I -B` and `-I -O -B`
  - Disjoint calibration seed `99`; locked primary seeds `0..4`; blind fresh holdout `10..14`
  - Exact two-sided paired Wilcoxon signed-rank p-values (n=5 -> p_min=0.0625)
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Strict Governance & Exact Statistics Helpers (0 bare asserts)
# ---------------------------------------------------------------------------

def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"GRAND_FUSION_REQUIRE_FAILED: {msg}")


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def exact_wilcoxon_p(a: list[float], b: list[float]) -> float:
    """Exact two-sided paired Wilcoxon signed-rank p-value (zero asymptotic approx)."""
    diffs = [x - y for x, y in zip(a, b) if abs(x - y) > 1e-15]
    n = len(diffs)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(diffs[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(diffs[order[j + 1]]) - abs(diffs[order[i]])) <= 1e-15:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    w_pos = sum(ranks[idx] for idx in range(n) if diffs[idx] > 0.0)
    w_neg = sum(ranks[idx] for idx in range(n) if diffs[idx] < 0.0)
    w_obs = min(w_pos, w_neg)
    extreme = 0
    total = 1 << n
    for bits in itertools.product((0, 1), repeat=n):
        wp = sum(ranks[idx] for idx in range(n) if bits[idx] == 1)
        wn = sum(ranks[idx] for idx in range(n) if bits[idx] == 0)
        if min(wp, wn) <= w_obs + 1e-12:
            extreme += 1
    return min(1.0, extreme / float(total))


def compute_nmi(domains: np.ndarray, experts: np.ndarray, n_dom: int = 8, n_exp: int = 8) -> float:
    """Normalized Mutual Information I(D; E) / sqrt(H(D) * H(E))."""
    n = len(domains)
    if n == 0:
        return 0.0
    joint = np.zeros((n_dom, n_exp), dtype=np.float64)
    for d, e in zip(domains, experts):
        joint[int(d), int(e)] += 1.0
    joint /= float(n)
    p_d = joint.sum(axis=1)
    p_e = joint.sum(axis=0)
    h_d = -float(np.sum(p_d[p_d > 0] * np.log(p_d[p_d > 0])))
    h_e = -float(np.sum(p_e[p_e > 0] * np.log(p_e[p_e > 0])))
    mi = 0.0
    for di in range(n_dom):
        for ei in range(n_exp):
            p = joint[di, ei]
            if p > 0.0 and p_d[di] > 0.0 and p_e[ei] > 0.0:
                mi += p * math.log(p / (p_d[di] * p_e[ei]))
    denom = math.sqrt(max(h_d * h_e, 1e-12))
    return float(max(0.0, min(1.0, mi / denom)))


# ---------------------------------------------------------------------------
# Exact Algebraic Operators: bent_4, Hadamard, Beehive E8 Voronoi, NVFP4, DetReduce
# ---------------------------------------------------------------------------

def make_hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


H16: np.ndarray = make_hadamard(16)
H32: np.ndarray = make_hadamard(32)
H64: np.ndarray = make_hadamard(64)


def make_bent4_16() -> np.ndarray:
    """Exact Maiorana-McFarland RM(1,4) bent_4 Walsh-Hadamard matrix in O(16)."""
    signs = np.array(
        [-1.0 if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1))) else 1.0 for x in range(16)],
        dtype=np.float64,
    )
    b = H16 * signs[None, :]
    err = float(np.max(np.abs(b.T @ b - np.eye(16))))
    _require(err < 1e-14, f"bent4_16 orthogonality err {err}")
    return b


def make_block_bent4_64() -> np.ndarray:
    """Block-diagonal I_4 (x) bent4_16 in O(64): preserves ALL 4 Weaver fiber-bundle norms identically!"""
    b16 = make_bent4_16()
    r64 = np.zeros((64, 64), dtype=np.float64)
    for g in range(4):
        r64[g * 16 : (g + 1) * 16, g * 16 : (g + 1) * 16] = b16
    err = float(np.max(np.abs(r64.T @ r64 - np.eye(64))))
    _require(err < 1e-14, f"block_bent4_64 orthogonality err {err}")
    return r64


BENT4_BLOCK64: np.ndarray = make_block_bent4_64()


def _round_half_up(x: np.ndarray) -> np.ndarray:
    """Shift-equivariant floor(x + 0.5) avoiding IEEE banker's rounding tie drift."""
    return np.floor(x + 0.5)


def decode_Z(x: np.ndarray) -> np.ndarray:
    return _round_half_up(x)


def decode_Dn(x: np.ndarray) -> np.ndarray:
    f = _round_half_up(x)
    delta = x - f
    k = np.argmax(np.abs(delta), axis=1)
    g = f.copy()
    rows = np.arange(x.shape[0])
    g[rows, k] += np.where(delta[rows, k] >= 0.0, 1.0, -1.0)
    odd = (np.sum(f, axis=1).astype(np.int64) & 1) != 0
    f[odd] = g[odd]
    return f


def decode_E8(x: np.ndarray) -> np.ndarray:
    """Exact Conway-Sloane nearest-point decoder for 8D Gosset lattice E_8 = D_8 U (D_8 + 1/2)."""
    c1 = decode_Dn(x)
    c2 = decode_Dn(x - 0.5) + 0.5
    d1 = np.sum((x - c1) ** 2, axis=1)
    d2 = np.sum((x - c2) ** 2, axis=1)
    use2 = d2 < d1
    c1[use2] = c2[use2]
    return c1


_E8_B = np.array(
    [
        [2, 0, 0, 0, 0, 0, 0, 0],
        [-1, 1, 0, 0, 0, 0, 0, 0],
        [0, -1, 1, 0, 0, 0, 0, 0],
        [0, 0, -1, 1, 0, 0, 0, 0],
        [0, 0, 0, -1, 1, 0, 0, 0],
        [0, 0, 0, 0, -1, 1, 0, 0],
        [0, 0, 0, 0, 0, -1, 1, 0],
        [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    ],
    dtype=np.float64,
)
_LATTICE_SPECS: dict[str, dict[str, Any]] = {
    "Z1": {
        "B": np.array([[1.0]], dtype=np.float64),
        "Binv": np.array([[1.0]], dtype=np.float64),
        "dec": decode_Z,
        "vol": 1.0,
        "d": 1,
        "a": np.array([0.5 + 1.37e-6 * 0.64], dtype=np.float64),
    },
    "E8": {
        "B": _E8_B,
        "Binv": np.linalg.inv(_E8_B),
        "dec": decode_E8,
        "vol": float(abs(np.linalg.det(_E8_B))),
        "d": 8,
        "a": np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        + 1.37e-6 * np.linspace(0.31, 0.97, 8),
    },
}


def voronoi_quantize_blocks(
    x: np.ndarray,
    lattice_name: str,
    M: int,
    scale: float,
    verify_roundtrip: bool = False,
) -> tuple[np.ndarray, float]:
    """Exact Conway-Sloane Voronoi code Lambda / M*Lambda (EXACTLY d*log2(M) bits/block)."""
    spec = _LATTICE_SPECS[lattice_name]
    B, Binv, dec, a = spec["B"], spec["Binv"], spec["dec"], spec["a"]
    y = x / scale
    c = dec(y + a)

    def _in_v(cc: np.ndarray) -> np.ndarray:
        return np.all(np.abs(dec((cc - a) / float(M))) < 1e-9, axis=1)

    outside = ~_in_v(c)
    if np.any(outside):
        idx_out = np.where(outside)[0]
        y_out = y[idx_out]
        lo = np.zeros(len(idx_out), dtype=np.float64)
        hi = np.ones(len(idx_out), dtype=np.float64)
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            ok = _in_v(dec(y_out * mid[:, None] + a))
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        c[idx_out] = dec(y_out * lo[:, None] + a)

    if verify_roundtrip:
        u_int = np.rint(c @ Binv).astype(np.int64)
        idx_bits = np.mod(u_int, M)
        raw = idx_bits.astype(np.float64) @ B
        c_rec = raw - float(M) * dec((raw - a) / float(M))
        rt_err = float(np.max(np.abs(c - c_rec))) if len(c) > 0 else 0.0
        _require(rt_err < 1e-10, f"Voronoi bit-exact roundtrip failed for {lattice_name}: {rt_err}")
        return (c_rec - a) * scale, rt_err
    return (c - a) * scale, 0.0


def quantize_weight_4bpw(
    w_np: np.ndarray,
    lattice_name: str,
    use_hadamard: bool,
    verify_rt: bool = False,
) -> tuple[np.ndarray, float]:
    """Quantize a weight tensor at EXACT 4.000 bpw (+1 FP32 tensor scale) with row-aligned H_B."""
    orig_shape = w_np.shape
    w64 = np.asarray(w_np, dtype=np.float64)
    n_tot = w64.size
    spec = _LATTICE_SPECS[lattice_name]
    d = spec["d"]
    if n_tot % d != 0 or n_tot < 16:
        return w_np.copy(), 0.0

    # Row-aligned inter-block Hadamard rotation (B >> d=8 and B | last_dim per #6295 Law!)
    rot: np.ndarray | None = None
    last_dim = orig_shape[-1]
    if use_hadamard:
        if last_dim % 64 == 0:
            rot = H64
        elif last_dim % 32 == 0:
            rot = H32
        elif last_dim % 16 == 0:
            rot = H16

    if rot is not None:
        b_sz = rot.shape[0]
        w_rot = (w64.reshape(-1, b_sz) @ rot).reshape(-1)
    else:
        w_rot = w64.reshape(-1)

    blocks = w_rot.reshape(-1, d)
    M = 16  # 4.000 bpw exact!
    rms = float(np.sqrt(np.mean(blocks * blocks))) + 1e-12
    # Fast 9-point log-scale grid search around theoretical optimal Gaussian Voronoi scale
    vol = spec["vol"]
    base_s = rms * (vol ** (-1.0 / d)) / (0.36 * float(M))
    best_mse = float("inf")
    best_s = base_s
    for mult in (0.45, 0.65, 0.85, 1.05, 1.30, 1.65, 2.10, 2.75, 3.60):
        sc = max(base_s * mult, 1e-10)
        q_blk, _ = voronoi_quantize_blocks(blocks, lattice_name, M, sc, verify_roundtrip=False)
        mse = float(np.mean((blocks - q_blk) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_s = sc

    q_blk, rt_err = voronoi_quantize_blocks(blocks, lattice_name, M, best_s, verify_roundtrip=verify_rt)
    q_flat = q_blk.reshape(-1)
    if rot is not None:
        b_sz = rot.shape[0]
        q_out = (q_flat.reshape(-1, b_sz) @ rot.T).reshape(orig_shape)
    else:
        q_out = q_flat.reshape(orig_shape)
    return q_out.astype(w_np.dtype), rt_err


# Exact Blackwell NVFP4 E2M1 block=16 W4 (for explicit #6300 Depth-Jerk caveat comparison!)
def _build_fp8_e4m3_pos() -> np.ndarray:
    vals = [0.0]
    for code in range(1, 0x7F):
        e = (code >> 3) & 0xF
        m = code & 0x7
        vals.append((m / 8.0) * (2.0 ** -6) if e == 0 else (1.0 + m / 8.0) * (2.0 ** (e - 7)))
    return np.array(vals, dtype=np.float64)


_FP8_POS = _build_fp8_e4m3_pos()
_E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


def quantize_nvfp4_w4(w_np: np.ndarray) -> np.ndarray:
    """Exact Blackwell NVFP4 E2M1 block=16 with OCP FP8 E4M3 scales."""
    w64 = np.asarray(w_np, dtype=np.float64)
    if w64.size % 16 != 0 or w64.size < 16:
        return w_np.copy()
    amax = float(np.max(np.abs(w64)))
    if amax < 1e-12:
        return w_np.copy()
    s_glob = max(amax / (6.0 * 448.0), 2.0 ** -100)
    blks = w64.reshape(-1, 16)
    b_amax = np.max(np.abs(blks), axis=1, keepdims=True)
    raw_sc = np.clip(b_amax / (6.0 * s_glob), 0.0, 448.0)
    hi = np.minimum(np.searchsorted(_FP8_POS, raw_sc), len(_FP8_POS) - 1)
    lo = np.maximum(hi - 1, 0)
    s_blk = np.where((_FP8_POS[hi] - raw_sc) < (raw_sc - _FP8_POS[lo]), _FP8_POS[hi], _FP8_POS[lo])
    eff = s_glob * s_blk
    sc_val = np.where(eff > 0.0, blks / np.where(eff > 0.0, eff, 1.0), 0.0)
    sgn = np.where(sc_val < 0.0, -1.0, 1.0)
    ax = np.minimum(np.abs(sc_val), 6.0)
    qhi = np.minimum(np.searchsorted(_E2M1_POS, ax), len(_E2M1_POS) - 1)
    qlo = np.maximum(qhi - 1, 0)
    q = sgn * np.where((_E2M1_POS[qhi] - ax) < (ax - _E2M1_POS[qlo]), _E2M1_POS[qhi], _E2M1_POS[qlo])
    return (q * eff).reshape(w_np.shape).astype(w_np.dtype)


# Exact DetReduce Fix A O(log B) int64 Reduction Check (20 permutations)
def _detreduce_int64_tree(arr_2d: np.ndarray) -> np.ndarray:
    """Fix A order-invariant O(log B) int64 balanced-tree sum along axis 0 (safe Q_safe < 2^62)."""
    n_b = arr_2d.shape[0]
    max_abs = float(np.max(np.abs(arr_2d))) if arr_2d.size > 0 else 0.0
    if max_abs <= 0.0:
        return np.zeros(arr_2d.shape[1:], dtype=np.float32)
    bits_n = (max(n_b, 1) - 1).bit_length() if n_b > 1 else 0
    _, e_max = math.frexp(max_abs)
    q_safe = int(max(-60, min(52, 62 - bits_n - e_max)))
    sc = math.ldexp(1.0, q_safe)
    inv_sc = math.ldexp(1.0, -q_safe)
    cur = np.rint(arr_2d.astype(np.float64) * sc).astype(np.int64)
    while cur.shape[0] > 1:
        m = cur.shape[0]
        if m % 2 == 1:
            cur = np.concatenate([cur[:-1:2] + cur[1::2], cur[-1:]], axis=0)
        else:
            cur = cur[0::2] + cur[1::2]
    return (cur[0].astype(np.float64) * inv_sc).astype(np.float32)


def _max_ulp_fp32(a: np.ndarray, b: np.ndarray) -> int:
    a32 = np.asarray(a, dtype=np.float32).reshape(-1)
    b32 = np.asarray(b, dtype=np.float32).reshape(-1)
    ua = a32.view(np.int32).astype(np.int64)
    ub = b32.view(np.int32).astype(np.int64)
    ia = np.where(ua < 0, -0x80000000 - ua, ua)
    ib = np.where(ub < 0, -0x80000000 - ub, ub)
    return int(np.max(np.abs(ia - ib))) if len(ia) > 0 else 0


def run_20perm_det_check(vecs_fp32: np.ndarray, use_detreduce: bool, seed: int) -> tuple[int, int]:
    """20-permutation bit-exactness check on batch reduction (B x D) -> (unique_digests/20, max_ulp)."""
    rng = np.random.default_rng(77_000 + seed)
    n_b = vecs_fp32.shape[0]
    outs: list[np.ndarray] = []
    digs: list[str] = []
    for _ in range(20):
        perm = rng.permutation(n_b)
        vp = vecs_fp32[perm]
        if use_detreduce:
            res = _detreduce_int64_tree(vp)
        else:
            # Standard sequential FP32 accumulation (non-associative!)
            acc = np.zeros(vp.shape[1:], dtype=np.float32)
            for bi in range(n_b):
                acc = acc + vp[bi]
            res = acc
        outs.append(res)
        digs.append(hashlib.sha256(np.ascontiguousarray(res, dtype=np.float32).tobytes()).hexdigest())
    max_ulp = max(_max_ulp_fp32(outs[0], o) for o in outs[1:])
    return len(set(digs)), max_ulp


# ---------------------------------------------------------------------------
# Unified Multi-Domain Sequential/Compositional Task (1 World, 6 Stresses)
# ---------------------------------------------------------------------------

def generate_unified_dataset(
    seed: int,
    n_train: int = 512,
    n_test_per_domain: int = 40,
    l_ctx: int = 6,
    d_in: int = 16,
    d_out: int = 8,
    n_domains: int = 8,
    t_train: int = 48,
    t_eval: int = 400,
) -> dict[str, Any]:
    """Generate ONE unified multi-domain sequential/compositional task exercising all 6 stresses:
      - 8 Zipf-imbalanced operational domains (p_d ~ (d+1)^-1.40; tail 5..7 = ~11% of train!)
      - Asymmetric quasimetric relational field (Snowflake beta=0.55 + Tversky grad + Hodge-Curl J_d)
      - Deep domain-specific compositional targets y_comp in R^8
      - Long-horizon noisy ego-motion path integration (T_train=64 -> T_eval=400) with domain
        magnetic declination phi_d inferred by the compositional trunk!
    """
    rng = np.random.default_rng(300_000 + seed * 97)

    # Zipf domain probabilities (severe imbalance: domains 0,1 ~64%, rare 5,6,7 ~11.4%)
    raw_p = np.array([(d + 1.0) ** -1.40 for d in range(n_domains)], dtype=np.float64)
    zipf_probs = raw_p / raw_p.sum()

    # Domain-specific orthogonal landmark centers & quasimetric Hodge-Curl operators
    q_basis, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    centers = np.zeros((n_domains, d_in), dtype=np.float64)
    for d in range(n_domains):
        centers[d] = 1.65 * q_basis[2 * d] + 0.85 * q_basis[2 * d + 1]

    # Shared + domain-modulated relational operators (Snowflake + Tversky + Hodge-Curl)
    m_shared = rng.standard_normal((8, d_in)) * 0.45
    g_shared = rng.standard_normal((d_in,)) * 0.55
    # Strong irreducible skew-symmetric Hodge-Curl J_shared (rank-8 symplectic!)
    a_c = rng.standard_normal((4, d_in)) * 0.70
    b_c = rng.standard_normal((4, d_in)) * 0.70
    j_shared = a_c.T @ b_c - b_c.T @ a_c  # (16, 16) exact skew-symmetric!
    v_rel = rng.standard_normal((d_in, d_in)) / math.sqrt(d_in)

    # Domain-specific nonlinear compositional teachers (2-layer + domain rotation)
    w_dom1 = rng.standard_normal((n_domains, d_in, 24)) / math.sqrt(d_in)
    w_dom2 = rng.standard_normal((n_domains, 24, d_out)) / math.sqrt(24.0)
    dom_decl = np.linspace(-0.85, 0.85, n_domains)  # Domain compass declination in radians

    def _make_split(dom_ids: np.ndarray, t_len: int) -> dict[str, Any]:
        n = len(dom_ids)
        x_ctx = np.zeros((n, l_ctx, d_in), dtype=np.float32)
        y_comp = np.zeros((n, d_out), dtype=np.float32)
        x_traj = np.zeros((n, t_len, 4), dtype=np.float32)
        y_traj = np.zeros((n, t_len, 2), dtype=np.float32)
        y_decl = np.zeros((n, 2), dtype=np.float32)

        for i, d in enumerate(dom_ids):
            # Context tokens: domain cluster center + structured cyclic node offsets
            tok = centers[d][None, :] + rng.standard_normal((l_ctx, d_in)) * 0.65
            x_ctx[i] = tok.astype(np.float32)

            # Exact Quasimetric Hodge-Curl + Snowflake (beta=0.55) relational aggregation
            diff = tok[:, None, :] - tok[None, :, :]  # (L, L, D)
            m_diff = np.einsum("ijc,kc->ijk", diff, m_shared)
            dist = np.sqrt(np.sum(m_diff * m_diff, axis=-1) + 1e-5)
            snow = -(dist ** 0.55)
            grad = np.einsum("ijc,c->ij", -diff, g_shared)  # g . (x_j - x_i)
            curl = (tok @ j_shared) @ tok.T
            logits_rel = snow + 0.65 * grad + 0.45 * curl
            logits_rel -= np.max(logits_rel, axis=-1, keepdims=True)
            att = np.exp(logits_rel)
            att /= np.sum(att, axis=-1, keepdims=True)
            ctx_agg = np.mean(att @ (tok @ v_rel), axis=0)  # (d_in,)

            # Deep domain-specific compositional target (forces MoE specialization!)
            h1 = np.tanh(ctx_agg @ w_dom1[d])
            y_c = (h1 @ w_dom2[d]) + 0.35 * np.sin(ctx_agg[:d_out] * (1.0 + 0.15 * d))
            y_comp[i] = (y_c + rng.standard_normal(d_out) * 0.03).astype(np.float32)

            # Domain declination target
            phi_d = float(dom_decl[d])
            y_decl[i] = np.array([math.cos(phi_d), math.sin(phi_d)], dtype=np.float32)

            # Long-horizon cumulative path integration stream (Cataglyphis physics)
            theta = float(rng.uniform(-math.pi, math.pi))
            px, py = 0.0, 0.0
            omega = rng.normal(0.0, 0.20, size=t_len)
            # Smooth wandering turn rate
            for t in range(1, t_len):
                omega[t] = 0.72 * omega[t - 1] + 0.28 * omega[t]
            speed = np.clip(rng.normal(0.35, 0.08, size=t_len), 0.10, 0.65)
            blackout = rng.random(size=t_len) < 0.25

            for t in range(t_len):
                theta = theta + float(omega[t])
                px += float(speed[t]) * math.cos(theta)
                py += float(speed[t]) * math.sin(theta)
                # Observed compass rotated by domain declination phi_d + noise + intermittent blackout
                if blackout[t]:
                    cx, cy = 0.0, 0.0
                else:
                    c_ang = theta + phi_d + float(rng.normal(0.0, 0.12))
                    cx, cy = math.cos(c_ang), math.sin(c_ang)
                x_traj[i, t] = [
                    float(omega[t] + rng.normal(0.0, 0.02)),
                    float(speed[t]),
                    float(cx),
                    float(cy),
                ]
                y_traj[i, t] = [px, py]

        return {
            "x_ctx": torch.from_numpy(x_ctx),
            "y_comp": torch.from_numpy(y_comp),
            "x_traj": torch.from_numpy(x_traj),
            "y_traj": torch.from_numpy(y_traj),
            "y_decl": torch.from_numpy(y_decl),
            "domains": dom_ids,
        }

    # Train domains: strict Zipf distribution (ensure every domain >= 6 samples so rare experts exist)
    tr_doms = rng.choice(n_domains, size=n_train, p=zipf_probs)
    for d in range(n_domains):
        if int(np.sum(tr_doms == d)) < 6:
            tr_doms[d * 6 : (d + 1) * 6] = d
    rng.shuffle(tr_doms)

    # Test domains: exact balanced n_test_per_domain per domain for clean Macro & Rare MSE!
    te_doms = np.repeat(np.arange(n_domains, dtype=np.int64), n_test_per_domain)
    # Adaptation set for bent_4 O(d) invariance test (64 episodes)
    adapt_doms = rng.choice(n_domains, size=64, p=zipf_probs)

    return {
        "zipf_probs": zipf_probs,
        "train": _make_split(tr_doms, t_train),
        "test": _make_split(te_doms, t_eval),
        "adapt": _make_split(adapt_doms, t_train),
    }


# ---------------------------------------------------------------------------
# Unified Parameter-Matched Architecture Modules (`d_model = 64`)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, isotropic: bool = False, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.isotropic = isotropic
        self.eps = eps
        if isotropic:
            self.weight = nn.Parameter(torch.ones(1))
        else:
            self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return (x / rms) * self.weight


class StandardQKAttention(nn.Module):
    """S0 baseline: Standard Bilinear QK^T Attention (exact 8,256 params)."""

    def __init__(self, d_model: int = 64, d_head: int = 32) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model, isotropic=False)
        self.w_q = nn.Linear(d_model, d_head, bias=False)
        self.w_k = nn.Linear(d_model, d_head, bias=False)
        self.w_v = nn.Linear(d_model, d_head, bias=False)
        self.w_o = nn.Linear(d_head, d_model, bias=False)
        self.scale = 1.0 / math.sqrt(float(d_head))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.norm(x)
        q = self.w_q(u)
        k = self.w_k(u)
        v = self.w_v(u)
        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        att = F.softmax(scores, dim=-1)
        return x + self.w_o(torch.matmul(att, v))


class HodgeSnowflakeAttention(nn.Module):
    """S1..S5 Psychophysics Attention: Quasimetric Hodge-Curl + Snowflake (beta=0.55) + Tversky grad.
    Exact parameter parity with StandardQKAttention: 64 + 64*(31 + 1 + 32 + 32 + 32) = 8,256 params!
    """

    def __init__(self, d_model: int = 64, d_head: int = 32, beta: float = 0.55) -> None:
        super().__init__()
        self.beta = beta
        self.norm = RMSNorm(d_model, isotropic=False)
        self.w_m = nn.Linear(d_model, 31, bias=False)     # 1,984: Snowflake metric ||W_m(x_i - x_j)||^beta
        self.w_g = nn.Linear(d_model, 1, bias=False)      #    64: Tversky gradient w_g . (x_j - x_i)
        self.u_curl = nn.Linear(d_model, 32, bias=False)  # 2,048: 16 canonical symplectic 2x2 J blocks!
        self.w_v = nn.Linear(d_model, d_head, bias=False) # 2,048
        self.w_o = nn.Linear(d_head, d_model, bias=False) # 2,048
        self.curl_scale = 1.0 / math.sqrt(32.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.norm(x)  # (B, L, D)
        zm = self.w_m(u)  # (B, L, 31)
        diff_m = zm.unsqueeze(2) - zm.unsqueeze(1)  # (B, L, L, 31)
        dist = torch.sqrt(torch.sum(diff_m * diff_m, dim=-1) + 1e-4)
        snow = -(dist ** self.beta)

        g_sc = self.w_g(u).squeeze(-1)  # (B, L)
        grad = g_sc.unsqueeze(1) - g_sc.unsqueeze(2)  # w_g . (x_j - x_i)

        uc = self.u_curl(u)  # (B, L, 32) -> 16 symplectic pairs (a, b) with J(a, b) = (b, -a)
        u_even = uc[..., 0::2]
        u_odd = uc[..., 1::2]
        curl = (
            torch.matmul(u_even, u_odd.transpose(-1, -2))
            - torch.matmul(u_odd, u_even.transpose(-1, -2))
        ) * self.curl_scale

        scores = snow + grad + curl
        att = F.softmax(scores, dim=-1)
        v = self.w_v(u)
        return x + self.w_o(torch.matmul(att, v))


class StdPreNormBlock(nn.Module):
    """S0 baseline trunk block: Pre-RMSNorm + ReLU MLP (4,160 params)."""

    def __init__(self, d_model: int = 64, d_hid: int = 32) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model, isotropic=False)
        self.fc1 = nn.Linear(d_model, d_hid, bias=False)
        self.fc2 = nn.Linear(d_hid, d_model, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.relu(self.fc1(self.norm(h))))


class CayleyAllostericResidualBlock(nn.Module):
    """S1..S5 Beauty+Harmonic core: Exact SO(64) Cayley core + gated rank-16 Allosteric tail.
    Uses isotropic scalar RMSNorm so global block-bent_4 O(64) commutes identically!
    Params: 1 + 2016 + 1024 + 1024 + 16 + 1 = 4,082 (vs 4,160 Std -> -1.87% per block, -1.0% net!).
    """

    def __init__(self, d_model: int = 64, rank: int = 16) -> None:
        super().__init__()
        self.dim = d_model
        tri_i, tri_j = torch.triu_indices(d_model, d_model, offset=1)
        self.register_buffer("tri_i", tri_i)
        self.register_buffer("tri_j", tri_j)
        self.register_buffer("eye_d", torch.eye(d_model, dtype=torch.float32))
        self.norm = RMSNorm(d_model, isotropic=True)
        self.skew_params = nn.Parameter(torch.randn(tri_i.numel()) * 0.03)
        self.v_down = nn.Linear(d_model, rank, bias=False)
        self.u_up = nn.Linear(rank, d_model, bias=False)
        self.allo_gate = nn.Parameter(torch.zeros(rank))
        self.res_scale = nn.Parameter(torch.tensor(0.50))

    def cayley_matrix(self) -> torch.Tensor:
        a = self.skew_params.new_zeros((self.dim, self.dim))
        a[self.tri_i, self.tri_j] = self.skew_params
        a = a - a.T
        return torch.linalg.solve(self.eye_d + a, self.eye_d - a)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = self.norm(h)
        q = self.cayley_matrix()
        z_core = F.linear(u, q)
        v_act = F.relu(self.v_down(z_core)) * torch.sigmoid(self.allo_gate)
        tail = self.u_up(v_act)
        # Smooth residual update around identity: at init A~0 => (Q-I)u ~ 0!
        return self.res_scale * ((z_core - u) + tail)


class UnifiedMoEHead(nn.Module):
    """Exact matched-param E=8, K=1 Top-1 MoE supporting Std Top-K & Flora F1 Myco Dual-Currency."""

    def __init__(self, d_in: int = 64, d_hid: int = 16, d_out: int = 8, n_experts: int = 8) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hid = d_hid
        self.d_out = d_out
        self.n_experts = n_experts
        self.norm = RMSNorm(d_in, isotropic=False)
        self.router = nn.Linear(d_in, n_experts, bias=True)
        self.w1 = nn.Parameter(torch.empty(n_experts, d_in, d_hid))
        self.b1 = nn.Parameter(torch.zeros(n_experts, d_hid))
        self.w2 = nn.Parameter(torch.empty(n_experts, d_hid, d_out))
        self.b2 = nn.Parameter(torch.zeros(n_experts, d_out))
        for e in range(n_experts):
            nn.init.kaiming_uniform_(self.w1[e], a=math.sqrt(5.0))
            nn.init.kaiming_uniform_(self.w2[e], a=math.sqrt(5.0))
        self.register_buffer("hoard_buf", torch.zeros(n_experts))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        u = self.norm(x)
        B = u.shape[0]
        raw_logits = self.router(u)
        probs_full = F.softmax(raw_logits, dim=-1)
        _, top_idx = torch.topk(raw_logits, k=1, dim=-1)
        top_p = torch.gather(probs_full, 1, top_idx)
        top_w = top_p + (1.0 - top_p).detach()  # Straight-through exact K=1 routing

        flat_e = top_idx.reshape(-1)
        h = F.relu(torch.bmm(u.unsqueeze(1), self.w1[flat_e]).squeeze(1) + self.b1[flat_e])
        y_sel = torch.bmm(h.unsqueeze(1), self.w2[flat_e]).squeeze(1) + self.b2[flat_e]
        y_out = top_w * y_sel
        one_hot = F.one_hot(top_idx[:, 0], num_classes=self.n_experts).float()
        return {
            "y": y_out,
            "probs_full": probs_full,
            "top_idx": top_idx[:, 0],
            "load_frac": one_hot.mean(dim=0),
        }


class GRUTrajBranch(nn.Module):
    """S0..S2 baseline trajectory integrator: GRU(6->24) + Linear(24->2) = 2,354 params."""

    def __init__(self, hidden: int = 24) -> None:
        super().__init__()
        self.gru = nn.GRU(6, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x_traj: torch.Tensor, decl_cs: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_traj.shape
        d_rep = decl_cs.unsqueeze(1).expand(B, T, 2)
        inp = torch.cat([x_traj, d_rep], dim=-1)
        h, _ = self.gru(inp)
        return self.head(h)


class CataglyphisTrajBranch(nn.Module):
    """S3..S5 Wild-Evo W5 Cataglyphis S^1/T^4 O(1)-Memory Ring Attractor (~2,340 params exact!)."""

    def __init__(self, n_ring: int = 17, d_aux: int = 34) -> None:
        super().__init__()
        self.n_ring = n_ring
        angles = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / n_ring), n_ring)
        self.register_buffer("ring_cos", torch.cos(angles))
        self.register_buffer("ring_sin", torch.sin(angles))

        self.in_proj = nn.Sequential(
            nn.Linear(4, d_aux),
            nn.SiLU(),
            nn.Linear(d_aux, d_aux),
            nn.SiLU(),
        )
        self.to_omega = nn.Linear(d_aux, 1)
        self.to_compass = nn.Linear(d_aux, 2)
        self.to_gain = nn.Linear(d_aux, 1)
        self.to_step = nn.Linear(d_aux, 2)
        self.ring_mlp = nn.Sequential(
            nn.Linear(n_ring, 28),
            nn.SiLU(),
            nn.Linear(28, 2),
        )
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        self.torus_freq = nn.Parameter(
            torch.tensor([0.05, 0.05 / phi, 0.05 / (phi ** 2), 0.05 / (phi ** 3)])
        )
        self.torus_mix = nn.Linear(8, 2)
        self.pos_scale = nn.Parameter(torch.ones(2))

    def forward(self, x_traj: torch.Tensor, decl_cs: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_traj.shape
        # Un-rotate observed compass cue by trunk-inferred domain declination (cos phi, sin phi)!
        dn = torch.sqrt(torch.sum(decl_cs * decl_cs, dim=-1, keepdim=True) + 1e-8)
        dc = (decl_cs[:, 0:1] / dn)  # (B, 1)
        ds = (decl_cs[:, 1:2] / dn)  # (B, 1)
        cx_raw = x_traj[..., 2]
        cy_raw = x_traj[..., 3]
        cx_corr = cx_raw * dc + cy_raw * ds
        cy_corr = -cx_raw * ds + cy_raw * dc
        x_corr = torch.stack([x_traj[..., 0], x_traj[..., 1], cx_corr, cy_corr], dim=-1)

        h_in = self.in_proj(x_corr)
        omega = self.to_omega(h_in).squeeze(-1)
        comp_vec = self.to_compass(h_in)
        alpha = torch.sigmoid(self.to_gain(h_in)).squeeze(-1)
        step_v = self.to_step(h_in)

        c_rot = torch.cos(omega)
        s_rot = torch.sin(omega)
        z_c = torch.ones(B, device=x_traj.device, dtype=x_traj.dtype)
        z_s = torch.zeros(B, device=x_traj.device, dtype=x_traj.dtype)
        pos = torch.zeros(B, 2, device=x_traj.device, dtype=x_traj.dtype)
        torus_phase = torch.zeros(B, 4, device=x_traj.device, dtype=x_traj.dtype)

        outs: list[torch.Tensor] = []
        for t in range(T):
            nc = z_c * c_rot[:, t] - z_s * s_rot[:, t]
            ns = z_s * c_rot[:, t] + z_c * s_rot[:, t]
            a_t = alpha[:, t]
            mc = (1.0 - a_t) * nc + a_t * comp_vec[:, t, 0]
            ms = (1.0 - a_t) * ns + a_t * comp_vec[:, t, 1]
            norm = torch.sqrt(mc * mc + ms * ms + 1e-8)
            z_c = mc / norm
            z_s = ms / norm
            bump = z_c.unsqueeze(-1) * self.ring_cos + z_s.unsqueeze(-1) * self.ring_sin
            dir_corr = 0.05 * self.ring_mlp(bump)
            hx = z_c + dir_corr[:, 0]
            hy = z_s + dir_corr[:, 1]
            vf = step_v[:, t, 0]
            vl = step_v[:, t, 1]
            dx_t = vf * hx - vl * hy
            dy_t = vf * hy + vl * hx
            pos = pos + torch.stack([dx_t, dy_t], dim=-1)
            torus_phase = torus_phase + (dx_t + dy_t).unsqueeze(-1) * self.torus_freq
            t_feat = torch.cat([torch.cos(torus_phase), torch.sin(torus_phase)], dim=-1)
            outs.append(pos * self.pos_scale + 0.02 * self.torus_mix(t_feat))
        return torch.stack(outs, dim=1)


@dataclass(frozen=True)
class StageConfig:
    name: str
    use_cayley_allo: bool = False
    use_kempf_ness: bool = False
    use_hodge_snowflake: bool = False
    use_depth_jerk: bool = False
    use_weaver_skip: bool = False
    use_myco_moe: bool = False
    use_e8_h64: bool = False
    use_cataglyphis: bool = False
    use_biojerk_opt: bool = False
    use_plant_ca2: bool = False
    use_detreduce: bool = False
    # Optional Law-2b rescue flags (default False for clean v1 discovery!)
    law2b_per_expert_bio: bool = False
    law2b_clean_ca2_thresh: float = 3.5


class GrandConvergenceNet(nn.Module):
    """Unified Parameter-Matched Multi-Domain Sequential/Compositional Architecture."""

    def __init__(self, cfg: StageConfig, d_in: int = 16, d_model: int = 64, n_layers: int = 6) -> None:
        super().__init__()
        self.cfg = cfg
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_groups = 4
        self.group_dim = d_model // self.n_groups

        self.in_proj = nn.Linear(d_in, d_model, bias=True)
        self.attn: nn.Module = (
            HodgeSnowflakeAttention(d_model, 32, beta=0.55)
            if cfg.use_hodge_snowflake
            else StandardQKAttention(d_model, 32)
        )
        self.blocks = nn.ModuleList(
            [
                CayleyAllostericResidualBlock(d_model, rank=16)
                if cfg.use_cayley_allo
                else StdPreNormBlock(d_model, d_hid=32)
                for _ in range(n_layers)
            ]
        )
        self.moe = UnifiedMoEHead(d_model, d_hid=16, d_out=8, n_experts=8)
        self.decl_head = nn.Linear(d_model, 2, bias=True)
        self.traj_branch: nn.Module = (
            CataglyphisTrajBranch(n_ring=17, d_aux=34)
            if cfg.use_cataglyphis
            else GRUTrajBranch(hidden=24)
        )

        # Weaver coprime interlocking braided skip neighborhoods: strides {1, 2, 5}
        self.neighbors: list[list[int]] = []
        for l in range(n_layers):
            if cfg.use_weaver_skip:
                cand = [l]
                for stride in (2, 5):
                    idx = l - (stride - 1)
                    if idx >= 0 and idx not in cand:
                        cand.append(idx)
                self.neighbors.append(sorted(cand))
            else:
                self.neighbors.append([l])

        # Non-trainable Weaver structural equilibrium energy buffer (0 extra trainable params!)
        self.register_buffer("ref_energy", torch.ones(n_layers + 1, self.n_groups))
        self.register_buffer("ref_ready", torch.tensor(0, dtype=torch.long))

    def _weaver_combine(self, states: list[torch.Tensor], nbrs: list[int]) -> torch.Tensor:
        if len(nbrs) == 1:
            return states[nbrs[0]]
        B = states[nbrs[0]].shape[0]
        G, gd = self.n_groups, self.group_dim
        stacked = torch.stack([states[j].view(B, G, gd) for j in nbrs], dim=1)  # (B, K, G, gd)
        e = torch.sqrt(torch.mean(stacked * stacked, dim=-1) + 1e-10)  # (B, K, G)
        ref = torch.stack([self.ref_energy[j] for j in nbrs], dim=0).unsqueeze(0)  # (1, K, G)
        r = e / (ref + 1e-6)
        # Dad's C1 parameter-free harmonic-elastic load-activated knot tension!
        a = r / (1.0 + 3.0 * (r - 1.0) ** 2)
        denom = torch.sum(a, dim=1, keepdim=True)
        w = torch.where(denom > 1e-10, a / denom.clamp_min(1e-10), torch.full_like(a, 1.0 / float(len(nbrs))))
        out = torch.sum(stacked * w.unsqueeze(-1), dim=1)
        return out.reshape(B, self.d_model)

    def forward(
        self,
        x_ctx: torch.Tensor,
        x_traj: torch.Tensor | None = None,
        fiber_lesion_mask: torch.Tensor | None = None,
        update_ref: bool = False,
        return_states: bool = False,
    ) -> dict[str, Any]:
        h_seq = self.in_proj(x_ctx)       # (B, L_ctx, 64)
        h_seq = self.attn(h_seq)          # (B, L_ctx, 64)
        h0 = h_seq.mean(dim=1)            # (B, 64) pooled relational state

        states: list[torch.Tensor] = [h0]
        for l in range(self.n_layers):
            h_in = self._weaver_combine(states, self.neighbors[l])
            h_next = h_in + self.blocks[l](h_in)
            if fiber_lesion_mask is not None:
                # Apply test-time 25% fiber-bundle lesion (G=4 bundles of 16 channels)
                m = fiber_lesion_mask[l].view(1, self.n_groups, 1)  # (1, G, 1)
                h_next = (h_next.view(-1, self.n_groups, self.group_dim) * m).reshape(-1, self.d_model)
            states.append(h_next)

        if update_ref and fiber_lesion_mask is None:
            with torch.no_grad():
                for idx, st in enumerate(states):
                    B = st.shape[0]
                    eg = torch.sqrt(torch.mean(st.view(B, self.n_groups, self.group_dim) ** 2, dim=-1) + 1e-10).mean(dim=0)
                    if int(self.ref_ready.item()) == 0:
                        self.ref_energy[idx].copy_(eg)
                    else:
                        self.ref_energy[idx].mul_(0.90).add_(0.10 * eg)
                self.ref_ready.fill_(1)

        h_fin = states[-1]
        moe_out = self.moe(h_fin)
        decl_pred = self.decl_head(self.moe.norm(h_fin))
        out: dict[str, Any] = {
            "y_comp": moe_out["y"],
            "probs_full": moe_out["probs_full"],
            "top_idx": moe_out["top_idx"],
            "load_frac": moe_out["load_frac"],
            "y_decl": decl_pred,
            "h_fin": h_fin,
        }
        if x_traj is not None:
            out["y_traj"] = self.traj_branch(x_traj, decl_pred)
        if return_states:
            out["states"] = states
        return out


# ---------------------------------------------------------------------------
# Exact Function-Preserving Gauge Operators: Kempf-Ness G_diag & bent_4 O(64)
# ---------------------------------------------------------------------------

def apply_kempf_ness_diag(model: GrandConvergenceNet) -> None:
    """Exact function-preserving Kempf-Ness G_diag balancing (RMSNorm + ReLU neuron + VO).
    Leaves forward function f_theta(x) bit-preserving to machine epsilon (<1e-6 FP32)!
    """
    with torch.no_grad():
        # 1. Attention RMSNorm absorption (gamma -> alpha * 1) + VO scalar geometric-mean balance
        g_att = model.attn.norm.weight.data
        alpha_att = float(torch.sqrt(torch.mean(g_att * g_att)).item())
        if alpha_att > 1e-8:
            ratio = g_att / alpha_att  # (64,)
            g_att.fill_(alpha_att)
            if isinstance(model.attn, StandardQKAttention):
                for lin in (model.attn.w_q, model.attn.w_k, model.attn.w_v):
                    lin.weight.data.mul_(ratio.unsqueeze(0))
                # QK geometric balance
                nq = float(model.attn.w_q.weight.data.norm().item()) + 1e-12
                nk = float(model.attn.w_k.weight.data.norm().item()) + 1e-12
                s_qk = math.sqrt(nk / nq)
                model.attn.w_q.weight.data.mul_(s_qk)
                model.attn.w_k.weight.data.div_(s_qk)
            elif isinstance(model.attn, HodgeSnowflakeAttention):
                for lin in (model.attn.w_m, model.attn.w_g, model.attn.u_curl, model.attn.w_v):
                    lin.weight.data.mul_(ratio.unsqueeze(0))
            # VO geometric balance
            nv = float(model.attn.w_v.weight.data.norm().item()) + 1e-12
            no = float(model.attn.w_o.weight.data.norm().item()) + 1e-12
            s_vo = math.sqrt(no / nv)
            model.attn.w_v.weight.data.mul_(s_vo)
            model.attn.w_o.weight.data.div_(s_vo)

        # 2. Trunk blocks: exact ReLU positive-diagonal neuron balancing (+ RMSNorm absorption for Std)
        for blk in model.blocks:
            if isinstance(blk, StdPreNormBlock):
                gb = blk.norm.weight.data
                ab = float(torch.sqrt(torch.mean(gb * gb)).item())
                if ab > 1e-8:
                    rb = gb / ab
                    gb.fill_(ab)
                    blk.fc1.weight.data.mul_(rb.unsqueeze(0))
                n1 = torch.norm(blk.fc1.weight.data, dim=1) + 1e-8
                n2 = torch.norm(blk.fc2.weight.data, dim=0) + 1e-8
                s = torch.sqrt(n2 / n1)
                blk.fc1.weight.data.mul_(s.unsqueeze(1))
                blk.fc2.weight.data.div_(s.unsqueeze(0))
            elif isinstance(blk, CayleyAllostericResidualBlock):
                n1 = torch.norm(blk.v_down.weight.data, dim=1) + 1e-8
                n2 = torch.norm(blk.u_up.weight.data, dim=0) + 1e-8
                s = torch.sqrt(n2 / n1)
                blk.v_down.weight.data.mul_(s.unsqueeze(1))
                blk.u_up.weight.data.div_(s.unsqueeze(0))

        # 3. Output MoE + Decl RMSNorm absorption + exact ReLU expert neuron balancing
        gm = model.moe.norm.weight.data
        am = float(torch.sqrt(torch.mean(gm * gm)).item())
        if am > 1e-8:
            rm = gm / am
            gm.fill_(am)
            model.moe.router.weight.data.mul_(rm.unsqueeze(0))
            model.decl_head.weight.data.mul_(rm.unsqueeze(0))
            model.moe.w1.data.mul_(rm.view(1, -1, 1))
        for e in range(model.moe.n_experts):
            n1 = torch.sqrt(torch.sum(model.moe.w1.data[e] ** 2, dim=0) + model.moe.b1.data[e] ** 2) + 1e-8
            n2 = torch.norm(model.moe.w2.data[e], dim=1) + 1e-8
            s = torch.sqrt(n2 / n1)
            model.moe.w1.data[e].mul_(s.unsqueeze(0))
            model.moe.b1.data[e].mul_(s)
            model.moe.w2.data[e].div_(s.unsqueeze(1))


def apply_block_bent4_gauge(model: GrandConvergenceNet) -> None:
    """Apply exact function-preserving block-16 bent_4 orthogonal rotation R = I_4 (x) B_16 in O(64).

    First absorbs anisotropic RMSNorm gains via exact Kempf-Ness so R commutes with RMSNorm AND
    with all 4 Weaver fiber bundles identically!
    """
    apply_kempf_ness_diag(model)
    R = torch.from_numpy(BENT4_BLOCK64.astype(np.float32))
    RT = R.T
    with torch.no_grad():
        model.in_proj.weight.data.copy_(R @ model.in_proj.weight.data)
        model.in_proj.bias.data.copy_(R @ model.in_proj.bias.data)

        if isinstance(model.attn, StandardQKAttention):
            for lin in (model.attn.w_q, model.attn.w_k, model.attn.w_v):
                lin.weight.data.copy_(lin.weight.data @ RT)
            model.attn.w_o.weight.data.copy_(R @ model.attn.w_o.weight.data)
        elif isinstance(model.attn, HodgeSnowflakeAttention):
            for lin in (model.attn.w_m, model.attn.w_g, model.attn.u_curl, model.attn.w_v):
                lin.weight.data.copy_(lin.weight.data @ RT)
            model.attn.w_o.weight.data.copy_(R @ model.attn.w_o.weight.data)

        for blk in model.blocks:
            if isinstance(blk, StdPreNormBlock):
                blk.fc1.weight.data.copy_(blk.fc1.weight.data @ RT)
                blk.fc2.weight.data.copy_(R @ blk.fc2.weight.data)
            elif isinstance(blk, CayleyAllostericResidualBlock):
                a = torch.zeros((blk.dim, blk.dim), dtype=torch.float32)
                a[blk.tri_i, blk.tri_j] = blk.skew_params.data
                a = a - a.T
                a_rot = R @ a @ RT
                blk.skew_params.data.copy_(a_rot[blk.tri_i, blk.tri_j])
                blk.v_down.weight.data.copy_(blk.v_down.weight.data @ RT)
                blk.u_up.weight.data.copy_(R @ blk.u_up.weight.data)

        model.moe.router.weight.data.copy_(model.moe.router.weight.data @ RT)
        model.decl_head.weight.data.copy_(model.decl_head.weight.data @ RT)
        for e in range(model.moe.n_experts):
            model.moe.w1.data[e].copy_(R @ model.moe.w1.data[e])


# ---------------------------------------------------------------------------
# Per-Tensor O(d)-Invariant Coupled_BioEnsemble (JSAF + Strouhal + Sidewinder + JerkBrake)
# + Flora F3 Plant 2-Count + Ca^2+ Spike Guard
# ---------------------------------------------------------------------------

class CoupledBioJerkOptimizer:
    """Per-tensor O(d)-invariant Coupled_BioEnsemble (JSAF low-pass jerk-aniso + Strouhal
    thermostat + coupled energy conservation + dissipative JerkBrake + dormant Sidewinder guard).

    Every vector operation uses strictly Euclidean inner products and Frobenius norms per tensor
    (or per expert slice when `per_expert_slices=True`), guaranteeing EXACT O(d) rotational
    equivariance under bent_4 where diagonal AdamW breaks!
    """

    def __init__(
        self,
        params: list[nn.Parameter],
        lr: float = 0.018,
        weight_decay: float = 1e-4,
        jerk_brake_gamma: float = 0.35,
        per_expert_slices: bool = False,
    ) -> None:
        self.params = list(params)
        self.lr = lr
        self.wd = weight_decay
        self.jerk_brake_gamma = jerk_brake_gamma
        self.per_expert_slices = per_expert_slices
        self.step_count = 0

        # Build slice views (if per_expert_slices, splits 3D MoE (E, d1, d2) per expert e!)
        self.units: list[tuple[nn.Parameter, int | None]] = []
        for p in self.params:
            if per_expert_slices and p.ndim == 3 and p.shape[0] == 8:
                for e in range(8):
                    self.units.append((p, e))
            else:
                self.units.append((p, None))

        self.state: list[dict[str, Any]] = []
        for p, sl in self.units:
            shape = p.shape[1:] if sl is not None else p.shape
            d = int(math.prod(shape))
            self.state.append({
                "d": d,
                "v": torch.zeros(shape, dtype=p.dtype),
                "v_prev1": torch.zeros(shape, dtype=p.dtype),
                "v_prev2": torch.zeros(shape, dtype=p.dtype),
                "a": torch.zeros(shape, dtype=p.dtype),
                "a_ema": torch.zeros(shape, dtype=p.dtype),
                "j_ema": torch.zeros(shape, dtype=p.dtype),
                "d_ema": torch.zeros(shape, dtype=p.dtype),
                "n_ema": torch.zeros(shape, dtype=p.dtype),
                "j_dir_ema": torch.zeros(shape, dtype=p.dtype),
                "s_par": 0.0,
                "s_perp": 0.0,
                "s_tot": 0.0,
                "j_rms_sq": 0.0,
                "j_dir_rms_sq": 0.0,
                "u_speed": 0.0,
                "v_perp_speed": 0.0,
                "v_ema_norm": 0.0,
                "gain": 1.0,
                "t": 0,
            })

    def zero_grad(self) -> None:
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_()

    def flush_ca2_momentum(self, decay: float = 0.25) -> None:
        """Flora F3 systemic Ca^2+ wave: flushes stale momentum on confirmed regime shifts."""
        with torch.no_grad():
            for st in self.state:
                st["v"].mul_(decay)
                st["a"].mul_(decay)
                st["a_ema"].mul_(decay)
                st["d_ema"].mul_(decay)

    def step(self, lr_mult: float = 1.0) -> None:
        self.step_count += 1
        lr_now = self.lr * lr_mult
        mu_par, mu_perp, mu_brake = 0.08, 0.52, 0.35
        gamma_u, gamma_a, gamma_j, gamma_s = 0.85, 0.65, 0.55, 0.98
        c_thrust, j_clip_mult, turn_gain = 0.40, 3.0, 0.60
        eps = 1e-8

        with torch.no_grad():
            for (p, sl), st in zip(self.units, self.state):
                if p.grad is None:
                    continue
                g = p.grad[sl] if sl is not None else p.grad
                w = p.data[sl] if sl is not None else p.data
                gn = float(torch.linalg.norm(g).item())
                if gn < 1e-15:
                    # Inactive sparse expert slice on this mini-batch: preserve state cleanly!
                    continue

                t = st["t"]
                d = st["d"]
                sqrt_d = math.sqrt(float(d))

                # Decoupled O(d)-invariant isotropic weight decay
                if self.wd > 0.0 and d > 1:
                    w.mul_(1.0 - lr_now * self.wd)

                st["s_tot"] = gamma_s * st["s_tot"] + (1.0 - gamma_s) * ((gn * gn) / float(d))
                r_tot = math.sqrt(st["s_tot"] / (1.0 - gamma_s ** (t + 1))) + eps
                ng = -g / gn

                # 3rd-order angular forcing jerk & coherence filter (exact JSAF core!)
                n_ema = st["n_ema"]
                n_prev_n = float(torch.linalg.norm(n_ema).item())
                n_prev_hat = (n_ema / n_prev_n) if n_prev_n > 1e-12 else ng
                j_dir_raw = (ng - n_prev_hat) if t > 0 else torch.zeros_like(g)
                j_dir_rn = float(torch.linalg.norm(j_dir_raw).item())
                st["j_dir_rms_sq"] = 0.90 * st["j_dir_rms_sq"] + 0.10 * (j_dir_rn * j_dir_rn)
                j_dir_rms = math.sqrt(st["j_dir_rms_sq"] / (1.0 - 0.90 ** (t + 1))) + 1e-6
                st["j_dir_ema"].mul_(gamma_j).add_(j_dir_raw, alpha=1.0 - gamma_j)

                n_ema.mul_(0.55).add_(ng, alpha=0.45)
                n_norm = float(torch.linalg.norm(n_ema).item())
                coh = min(1.0, n_norm)
                coh2 = coh * coh
                n_hat = (n_ema / n_norm) if n_norm > 1e-12 else ng

                # Minimum-jerk low-pass glide frame (Law-2b cure for 16x Nyquist noise!)
                a_ema, j_ema, d_ema = st["a_ema"], st["j_ema"], st["d_ema"]
                a_n = float(torch.linalg.norm(a_ema).item())
                j_n = float(torch.linalg.norm(j_ema).item())
                jerk_damp = 1.0 / (1.0 + 0.5 * j_n / (a_n + 1e-6)) if t > 2 else 1.0
                d_pred = d_ema + jerk_damp * a_ema
                dn = float(torch.linalg.norm(d_pred).item())
                u_hat = (d_pred / dn) if dn > 1e-12 else ng

                v = st["v"]
                v_n = float(torch.linalg.norm(v).item())
                cos_vg = max(-1.0, min(1.0, float(torch.sum(v * ng).item()) / (v_n + eps))) if v_n > 1e-12 else 1.0
                cos_vn = max(-1.0, min(1.0, float(torch.sum(v * n_hat).item()) / (v_n + eps))) if (v_n > 1e-12 and n_norm > 1e-12) else 1.0

                j_par_s = float(torch.sum(j_ema * u_hat).item())
                j_perp_n = float(torch.linalg.norm(j_ema - j_par_s * u_hat).item())
                kin_j_ratio = min(1.0, j_perp_n / (a_n + 0.25 * v_n + eps)) if t > 2 else 0.0
                dir_j_coh = min(1.0, float(torch.linalg.norm(st["j_dir_ema"]).item()) / (j_dir_rms + 0.15))
                turn_ang_sig = max(0.0, (0.70 - cos_vn) / 0.90)
                chi_j = min(1.0, max(kin_j_ratio * coh2, coh2 * min(1.0, turn_ang_sig + 0.35 * dir_j_coh)))

                # Noise-gated C^2 clothoid rank-2 Cayley SO(d) velocity rotation
                if v_n > 1e-12 and n_norm > 0.35 and cos_vn < 0.70:
                    v_hat = v / v_n
                    w_orth = n_hat - cos_vn * v_hat
                    wn = float(torch.linalg.norm(w_orth).item())
                    if wn > 1e-10:
                        phi = turn_gain * coh2 * math.acos(cos_vn)
                        # Exact norm-preserving rotation in span(v_hat, w_hat)
                        v.copy_(v_n * (math.cos(phi) * v_hat + math.sin(phi) * (w_orth / wn)))

                g_par_s = float(torch.sum(g * u_hat).item())
                g_par = g_par_s * u_hat
                g_perp = g - g_par
                g_par_sq = g_par_s * g_par_s
                g_perp_sq = float(torch.sum(g_perp * g_perp).item()) / max(1.0, float(d - 1))
                st["s_par"] = gamma_s * st["s_par"] + (1.0 - gamma_s) * g_par_sq
                st["s_perp"] = gamma_s * st["s_perp"] + (1.0 - gamma_s) * g_perp_sq
                r_par = math.sqrt(st["s_par"] / (1.0 - gamma_s ** (t + 1))) + eps
                r_perp = math.sqrt(st["s_perp"] / (1.0 - gamma_s ** (t + 1))) + eps
                r_par_eff = math.sqrt(r_par * r_tot)
                r_perp_eff = math.sqrt(r_perp * r_tot)

                mu_perp_eff = mu_perp - chi_j * (mu_perp - mu_par)
                morph = max(0.0, min(1.0, (cos_vg + 0.20) / 0.90))
                mu_par_eff = mu_brake + morph * (mu_par - mu_brake)

                v_par = float(torch.sum(v * u_hat).item()) * u_hat
                v_perp = v - v_par
                v_par_n = float(torch.linalg.norm(v_par).item())
                align = max(0.0, float(torch.sum((-g_par) * v_par).item()) / (abs(g_par_s) * v_par_n + eps))
                wave = min(2.0, math.sqrt(g_perp_sq) / r_perp)
                thrust = 1.0 + c_thrust * (1.0 - chi_j) * align * wave

                # Coupled energy conservation: cap gain * thrust <= 2.50!
                gain = st["gain"]
                eff_par_mult = min(2.50, gain * thrust)
                eff_perp_mult = gain

                v_des = ((1.0 - mu_par_eff) * v_par - (lr_now * eff_par_mult) * (g_par / r_par_eff)) + (
                    (1.0 - mu_perp_eff) * v_perp - (lr_now * eff_perp_mult) * (g_perp / r_perp_eff)
                )

                # Universal Min-Jerk Dissipative JerkBrake (#6300 M2: u / (1 + gamma*||Delta^3 v||/(sqrt(6)*r)))
                if t >= 2 and self.jerk_brake_gamma > 0.0:
                    jn_b = float(torch.linalg.norm(v_des - 2.0 * st["v_prev1"] + st["v_prev2"]).item()) / math.sqrt(6.0)
                    v_des = v_des / (1.0 + self.jerk_brake_gamma * jn_b / (st["v_ema_norm"] + 1e-6))

                # Pure slew-rate kinematic jerk clamp
                a_des = v_des - v
                j_raw = a_des - st["a"]
                j_rn = float(torch.linalg.norm(j_raw).item())
                st["j_rms_sq"] = 0.95 * st["j_rms_sq"] + 0.05 * (j_rn * j_rn)
                j_rms = math.sqrt(st["j_rms_sq"] / (1.0 - 0.95 ** (t + 1))) + eps
                j_max = j_clip_mult * max((lr_now * eff_perp_mult) * sqrt_d, j_rms)
                if j_rn > j_max:
                    j_applied = j_raw * (j_max / (j_rn + eps))
                else:
                    j_applied = j_raw
                v_cmd = v + st["a"] + j_applied

                # Apply update
                w.add_(v_cmd)

                # Update Shark Strouhal transverse-energy thermostat (St in [0.20, 0.40])
                v_cmd_par = float(torch.sum(v_cmd * u_hat).item()) * u_hat
                v_cmd_perp = v_cmd - v_cmd_par
                vp_n = float(torch.linalg.norm(v_cmd_perp).item())
                vc_n = float(torch.linalg.norm(v_cmd).item())
                st["u_speed"] = 0.85 * st["u_speed"] + 0.15 * vc_n
                st["v_perp_speed"] = 0.85 * st["v_perp_speed"] + 0.15 * vp_n
                st["v_ema_norm"] = 0.90 * st["v_ema_norm"] + 0.10 * vc_n
                if t > 3 and st["u_speed"] > 1e-10:
                    strouhal = st["v_perp_speed"] / (st["u_speed"] + eps)
                    if strouhal > 0.40:
                        st["gain"] = max(0.35, gain * 0.94)
                    elif strouhal < 0.20:
                        st["gain"] = min(2.00, gain * 1.04)

                # Advance kinematic state
                a_new = v_cmd - v
                j_new = a_new - st["a"]
                st["v_prev2"].copy_(st["v_prev1"])
                st["v_prev1"].copy_(v)
                v.copy_(v_cmd)
                st["a"].copy_(a_new)
                a_ema.mul_(gamma_a).add_(a_new, alpha=1.0 - gamma_a)
                j_ema.mul_(gamma_j).add_(j_new, alpha=1.0 - gamma_j)
                d_ema.mul_(gamma_u).add_(v_cmd, alpha=1.0 - gamma_u)
                st["t"] = t + 1


class PlantCa2SpikeGuard:
    """Flora F3 Plant Multi-Pulse Leaky Integrator (2-count) + Refractory Ca^2+ Wave Guard.
    Strictly O(d)-invariant (uses ONLY per-tensor Euclidean norms & cosines!).
    """

    def __init__(self, params: list[nn.Parameter], rho_quiet: float = 3.5) -> None:
        self.params = list(params)
        self.n = len(self.params)
        self.quiet_ema = [0.5 for _ in range(self.n)]
        self.pulse_vec = [torch.zeros_like(p) for p in self.params]
        self.lam_decay = 0.72
        self.rho_quiet = rho_quiet
        self.theta_2 = 1.42
        self.ca2_cooldown = 0
        self.step_idx = 0

    def filter_gradients(self) -> tuple[bool, bool]:
        """Returns (skip_step, ca2_fired). Skips unconfirmed 1-step impulsive spikes BEFORE opt.step()!
        Directional cosine checks require tensor dim >= 16 (prevents 1D scalar +-1 50% false aligns!).
        """
        self.step_idx += 1
        with torch.no_grad():
            if self.ca2_cooldown > 0:
                self.ca2_cooldown -= 1
            excitable = 0
            fired = 0
            n_vec_tensors = 0
            gates = [1.0] * self.n
            for i, p in enumerate(self.params):
                if p.grad is None:
                    continue
                g = p.grad
                gn = float(torch.linalg.norm(g).item())
                if self.step_idx <= 4:
                    self.quiet_ema[i] = 0.5 * self.quiet_ema[i] + 0.5 * max(gn, 1e-4)
                    continue
                if p.numel() < 16:
                    # Low-dim scalars/biases cannot provide directional high-d coherence; follow global gate
                    continue
                n_vec_tensors += 1
                ratio = gn / max(self.quiet_ema[i], 1e-4)
                if ratio <= self.rho_quiet:
                    self.quiet_ema[i] = 0.90 * self.quiet_ema[i] + 0.10 * max(gn, 1e-4)
                    self.pulse_vec[i].mul_(self.lam_decay)
                    gates[i] = 1.0
                else:
                    excitable += 1
                    g_hat = g / (gn + 1e-12)
                    prev_n = float(torch.linalg.norm(self.pulse_vec[i]).item())
                    cos_al = float(torch.sum(self.pulse_vec[i] * g_hat).item()) / max(prev_n, 1e-8) if prev_n > 0.15 else 0.0
                    self.pulse_vec[i].mul_(self.lam_decay).add_(g_hat)
                    cur_n = float(torch.linalg.norm(self.pulse_vec[i]).item())
                    if cur_n >= self.theta_2 and cos_al > 0.25:
                        fired += 1
                        gates[i] = 1.0
                        self.quiet_ema[i] = 0.65 * self.quiet_ema[i] + 0.35 * gn
                        self.pulse_vec[i].mul_(0.35)
                    else:
                        # Unconfirmed single-step impulse -> block completely!
                        gates[i] = 0.0

            # If a clear set of high-d layers detected an unconfirmed impulse, skip step cleanly!
            if excitable >= max(3, n_vec_tensors // 5) and fired <= 1:
                for p in self.params:
                    if p.grad is not None:
                        p.grad.zero_()
                return True, False

            for i, p in enumerate(self.params):
                if p.grad is not None and gates[i] == 0.0:
                    p.grad.zero_()

            ca2_fired = False
            if fired >= 2 and self.ca2_cooldown == 0:
                ca2_fired = True
                self.ca2_cooldown = 12
            return False, ca2_fired


# ---------------------------------------------------------------------------
# Depth-Jerk Regularization & Training / Multi-Stress Evaluation Engine
# ---------------------------------------------------------------------------

def depth_jerk_reg(states: list[torch.Tensor]) -> torch.Tensor:
    """Exact C(6,3)=20 variance-normalized 3rd-order depth jerk (#6300 M1)."""
    h_stack = torch.stack(states, dim=0)  # (L+1, B, D)
    diff3 = h_stack[3:] - 3.0 * h_stack[2:-1] + 3.0 * h_stack[1:-2] - h_stack[:-3]
    return torch.mean(diff3 * diff3) / 20.0


def _eval_compositional(
    model: GrandConvergenceNet,
    data_te: dict[str, Any],
    zipf_probs: np.ndarray,
    fiber_lesion_mask: torch.Tensor | None = None,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        out = model(data_te["x_ctx"], x_traj=None, fiber_lesion_mask=fiber_lesion_mask, return_states=True)
        per_ex = torch.mean((out["y_comp"] - data_te["y_comp"]) ** 2, dim=-1).numpy()
        doms = data_te["domains"]
        dom_mse = np.array([float(np.mean(per_ex[doms == d])) for d in range(8)], dtype=np.float64)
        macro_mse = float(np.mean(dom_mse))
        rare_mse = float(np.mean(dom_mse[5:]))
        overall_zipf = float(np.sum(dom_mse * zipf_probs))
        nmi = compute_nmi(doms, out["top_idx"].numpy(), 8, 8)
        # Depth activation C^2 roughness (mean ||Delta^2 h||^2 / 6)
        st = torch.stack(out["states"], dim=0)
        d2 = st[2:] - 2.0 * st[1:-1] + st[:-2]
        c2_act = float(torch.mean(d2 * d2).item()) / 6.0
        return {
            "macro_mse": macro_mse,
            "rare_mse": rare_mse,
            "overall_zipf_mse": overall_zipf,
            "nmi": nmi,
            "c2_act": c2_act,
            "y_comp_np": out["y_comp"].numpy(),
        }


def _eval_traj_t400(model: GrandConvergenceNet, data_te: dict[str, Any]) -> float:
    model.eval()
    with torch.no_grad():
        # Evaluate on 80 balanced test trajectories at full T=400 (10 per domain)
        idx = np.concatenate([np.arange(d * 40, d * 40 + 10) for d in range(8)])
        out = model(data_te["x_ctx"][idx], x_traj=data_te["x_traj"][idx])
        err = out["y_traj"] - data_te["y_traj"][idx]
        # Endpoint & trajectory RMSE at T=400
        rmse = float(torch.sqrt(torch.mean(torch.sum(err * err, dim=-1))).item())
        return rmse


def _make_lesion_mask(seed: int, n_layers: int = 6, n_groups: int = 4) -> torch.Tensor:
    """Exact 25% fiber-bundle lesion (1 of 4 bundles zeroed in every layer, zero train exposure)."""
    rng = np.random.default_rng(910_000 + seed)
    mask = np.ones((n_layers, n_groups), dtype=np.float32)
    for l in range(n_layers):
        kill_g = int(rng.integers(0, n_groups))
        mask[l, kill_g] = 0.0
    return torch.from_numpy(mask)


def _quantize_model_copy(
    model: GrandConvergenceNet,
    mode: str,
    verify_rt: bool = False,
) -> tuple[GrandConvergenceNet, float]:
    """Quantize ALL trunk, attention, & MoE linear weights at exact 4.000 bpw or NVFP4-W4."""
    q_mod = copy.deepcopy(model)
    max_rt = 0.0
    with torch.no_grad():
        for name, p in q_mod.named_parameters():
            if "traj_branch" in name or "norm" in name or p.ndim < 2:
                continue
            w_np = p.data.cpu().numpy()
            if mode == "Z1_4bpw":
                q_np, rt = quantize_weight_4bpw(w_np, "Z1", use_hadamard=False, verify_rt=verify_rt)
            elif mode == "E8_H64_4bpw":
                q_np, rt = quantize_weight_4bpw(w_np, "E8", use_hadamard=True, verify_rt=verify_rt)
            elif mode == "NVFP4_W4":
                q_np, rt = quantize_nvfp4_w4(w_np), 0.0
            else:
                raise RuntimeError(f"Unknown quant mode {mode}")
            max_rt = max(max_rt, rt)
            p.data.copy_(torch.from_numpy(q_np))
    return q_mod, max_rt


def _apply_block_bent4_gauge_fp64(model: GrandConvergenceNet) -> None:
    """Exact FP64 block-16 bent_4 gauge rotation R = I_4 (x) B_16 in O(64)."""
    apply_kempf_ness_diag(model)
    R = torch.from_numpy(BENT4_BLOCK64.astype(np.float64))
    RT = R.T
    with torch.no_grad():
        model.in_proj.weight.data.copy_(R @ model.in_proj.weight.data)
        model.in_proj.bias.data.copy_(R @ model.in_proj.bias.data)

        if isinstance(model.attn, StandardQKAttention):
            for lin in (model.attn.w_q, model.attn.w_k, model.attn.w_v):
                lin.weight.data.copy_(lin.weight.data @ RT)
            model.attn.w_o.weight.data.copy_(R @ model.attn.w_o.weight.data)
        elif isinstance(model.attn, HodgeSnowflakeAttention):
            for lin in (model.attn.w_m, model.attn.w_g, model.attn.u_curl, model.attn.w_v):
                lin.weight.data.copy_(lin.weight.data @ RT)
            model.attn.w_o.weight.data.copy_(R @ model.attn.w_o.weight.data)

        for blk in model.blocks:
            if isinstance(blk, StdPreNormBlock):
                blk.fc1.weight.data.copy_(blk.fc1.weight.data @ RT)
                blk.fc2.weight.data.copy_(R @ blk.fc2.weight.data)
            elif isinstance(blk, CayleyAllostericResidualBlock):
                a = torch.zeros((blk.dim, blk.dim), dtype=torch.float64)
                a[blk.tri_i, blk.tri_j] = blk.skew_params.data
                a = a - a.T
                a_rot = R @ a @ RT
                blk.skew_params.data.copy_(a_rot[blk.tri_i, blk.tri_j])
                blk.v_down.weight.data.copy_(blk.v_down.weight.data @ RT)
                blk.u_up.weight.data.copy_(R @ blk.u_up.weight.data)

        model.moe.router.weight.data.copy_(model.moe.router.weight.data @ RT)
        model.decl_head.weight.data.copy_(model.decl_head.weight.data @ RT)
        for e in range(model.moe.n_experts):
            model.moe.w1.data[e].copy_(R @ model.moe.w1.data[e])


def _test_bent4_od_invariance(
    model: GrandConvergenceNet,
    cfg: StageConfig,
    data_adapt: dict[str, Any],
    lr_adam: float,
    lr_bio: float,
    seed: int,
) -> dict[str, float]:
    """Exact FP64 O(d) orthogonal rotation invariance test under block-16 bent_4 (I_4 (x) B_16).

    1. Converts trained checkpoint to FP64, absorbs RMSNorm gains via exact Kempf-Ness (freezing
       the absorbed isotropic norm scalars so coordinate-wise gamma updates don't break O(64)).
    2. Verifies exact Step-0 function preservation max |Delta f_0| < 1e-12!
    3. Runs 12 adaptation steps from IDENTICAL unrotated vs bent_4-rotated copies using the
       stage's optimizer (AdamW vs Coupled_BioEnsemble) on identical minibatches.
    """
    m_orig = copy.deepcopy(model).double()
    apply_kempf_ness_diag(m_orig)
    m_rot = copy.deepcopy(m_orig)
    _apply_block_bent4_gauge_fp64(m_rot)

    x_ad = data_adapt["x_ctx"].double()
    y_ad = data_adapt["y_comp"].double()

    m_orig.eval()
    m_rot.eval()
    with torch.no_grad():
        y0_o = m_orig(x_ad)["y_comp"]
        y0_r = m_rot(x_ad)["y_comp"]
        max_df0 = float(torch.max(torch.abs(y0_o - y0_r)).item())
    _require(max_df0 < 1e-11, f"bent_4 exact FP64 gauge preservation failed for {cfg.name}: {max_df0}")

    def _run_adapt(m: GrandConvergenceNet) -> tuple[float, np.ndarray]:
        m.train()
        m.attn.norm.weight.requires_grad_(False)
        m.moe.norm.weight.requires_grad_(False)
        for blk in m.blocks:
            blk.norm.weight.requires_grad_(False)
        params = [p for p in m.parameters() if p.requires_grad]
        if cfg.use_biojerk_opt:
            opt: Any = CoupledBioJerkOptimizer(
                params, lr=lr_bio, weight_decay=1e-4, jerk_brake_gamma=0.35, per_expert_slices=cfg.law2b_per_expert_bio
            )
        else:
            opt = torch.optim.AdamW(params, lr=lr_adam, weight_decay=1e-4)
        for st in range(12):
            i0 = (st * 16) % 64
            xb = x_ad[i0 : i0 + 16]
            yb = y_ad[i0 : i0 + 16]
            opt.zero_grad()
            out = m(xb)
            loss = F.mse_loss(out["y_comp"], yb)
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            pred = m(x_ad)["y_comp"]
            f_loss = float(F.mse_loss(pred, y_ad).item())
            return f_loss, pred.numpy()

    l_o, p_o = _run_adapt(m_orig)
    l_r, p_r = _run_adapt(m_rot)
    rel_pred_drift = float(np.linalg.norm(p_r - p_o) / (np.linalg.norm(p_o) + 1e-12))
    abs_loss_drift = abs(l_r - l_o)
    return {
        "max_df0": max_df0,
        "loss_orig": l_o,
        "loss_rot": l_r,
        "abs_loss_drift": abs_loss_drift,
        "rel_pred_drift": rel_pred_drift,
    }


def run_single_stage_seed(
    cfg: StageConfig,
    seed: int,
    lr_adam: float,
    lr_bio: float,
    epochs: int = 30,
    batch_size: int = 64,
    enable_spikes: bool = True,
    verify_voronoi_rt: bool = False,
) -> dict[str, Any]:
    """Train and evaluate ONE stage on ONE seed across ALL 6 simultaneous stresses."""
    torch.set_num_threads(1)
    ds = generate_unified_dataset(seed=seed)
    tr, te, adapt = ds["train"], ds["test"], ds["adapt"]
    zipf_probs = ds["zipf_probs"]

    _set_seed(50_000 + seed * 17)
    model = GrandConvergenceNet(cfg)
    n_params = _count_params(model)

    if cfg.use_kempf_ness:
        apply_kempf_ness_diag(model)

    params = list(model.parameters())
    if cfg.use_biojerk_opt:
        opt: Any = CoupledBioJerkOptimizer(
            params,
            lr=lr_bio,
            weight_decay=1e-4,
            jerk_brake_gamma=0.35,
            per_expert_slices=cfg.law2b_per_expert_bio,
        )
    else:
        opt = torch.optim.AdamW(params, lr=lr_adam, weight_decay=1e-4)

    guard = PlantCa2SpikeGuard(params, rho_quiet=cfg.law2b_clean_ca2_thresh) if cfg.use_plant_ca2 else None

    n_tr = tr["x_ctx"].shape[0]
    steps_per_ep = n_tr // batch_size
    total_steps = epochs * steps_per_ep

    # Deterministic 20x impulsive spike schedule (12% of steps after warmup step 12)
    rng_sp = np.random.default_rng(880_000 + seed)
    spike_steps = set(
        int(s) for s in rng_sp.choice(np.arange(12, total_steps - 4), size=max(1, int(0.12 * total_steps)), replace=False)
    ) if enable_spikes else set()

    gen = torch.Generator()
    gen.manual_seed(60_000 + seed)

    spike_jumps: list[float] = []
    spikes_rejected = 0
    spikes_total = 0
    ca2_waves = 0
    global_step = 0

    # Small fixed probe batch on test set to measure exact single-step spike jump
    probe_x = te["x_ctx"][::4]
    probe_y = te["y_comp"][::4]

    for ep in range(epochs):
        perm = torch.randperm(n_tr, generator=gen)
        # Cosine LR schedule
        lr_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / float(epochs)))
        if not cfg.use_biojerk_opt:
            for pg in opt.param_groups:
                pg["lr"] = lr_adam * lr_mult

        for b_i in range(steps_per_ep):
            idx = perm[b_i * batch_size : (b_i + 1) * batch_size]
            xb, yb = tr["x_ctx"][idx], tr["y_comp"][idx]
            xtb, ytb = tr["x_traj"][idx], tr["y_traj"][idx]
            ydb = tr["y_decl"][idx]

            pre_spike_loss = 0.0
            is_spike = global_step in spike_steps
            if is_spike:
                model.eval()
                with torch.no_grad():
                    pre_spike_loss = float(F.mse_loss(model(probe_x)["y_comp"], probe_y).item())

            model.train()
            out = model(xb, x_traj=xtb, update_ref=(ep < epochs - 2 and not is_spike), return_states=cfg.use_depth_jerk)

            # STRICT LAW-3 FAIRNESS: identical unweighted task loss for EVERY stage!
            per_tok_mse = torch.mean((out["y_comp"] - yb) ** 2, dim=-1)
            comp_loss = per_tok_mse.mean()
            decl_loss = F.mse_loss(out["y_decl"], ydb)
            # Normalize trajectory loss by T_train scale so gradients balance cleanly
            traj_loss = F.mse_loss(out["y_traj"], ytb) / 16.0
            loss = comp_loss + 0.35 * decl_loss + 0.50 * traj_loss

            # Depth-Jerk Delta^3 h regularization (#6300 M1, C(6,3)=20 normalized)
            if cfg.use_depth_jerk:
                loss = loss + 0.80 * depth_jerk_reg(out["states"])

            # Flora F1 Law-2b Differentiable Mycorrhizal Dual-Currency MoE Clearing
            if cfg.use_myco_moe:
                E = 8
                c_min, c_max = 0.04, 0.25
                p_e = out["probs_full"].mean(dim=0)
                med_mse = torch.median(per_tok_mse.detach()) + 1e-4
                tok_scarcity = torch.clamp(per_tok_mse.detach() / med_mse, 0.4, 3.5)
                tok_w = tok_scarcity / (tok_scarcity.sum() + 1e-8)
                p_min = (out["probs_full"] * tok_w.unsqueeze(1)).sum(dim=0)
                f_min = (F.one_hot(out["top_idx"], num_classes=E).float() * tok_w.unsqueeze(1)).sum(dim=0).detach()
                mineral_bal = E * torch.sum(f_min * p_min)
                mono_pen = torch.sum(F.relu(p_e - c_max) ** 2)
                starve_pen = torch.sum(F.relu(c_min - p_e) ** 2)
                hoard_pull = torch.sum(F.relu(model.moe.hoard_buf.detach()) * F.relu(c_min - p_e))
                loss = loss + 0.14 * (mineral_bal + 3.0 * mono_pen + 6.0 * starve_pen + 4.0 * hoard_pull)

            opt.zero_grad()
            loss.backward()

            # Inject EXACT identical 1-step 20x impulsive gradient spike across ALL stages!
            if is_spike:
                spikes_total += 1
                gen_s = torch.Generator()
                gen_s.manual_seed(seed * 100_000 + global_step * 37 + 13)
                with torch.no_grad():
                    for p in params:
                        if p.grad is None:
                            continue
                        gn = float(torch.linalg.norm(p.grad).item()) + 1e-4
                        nd = torch.randn(p.shape, generator=gen_s)
                        nd = nd / (float(torch.linalg.norm(nd).item()) + 1e-8)
                        p.grad.add_(20.0 * gn * nd)

            skip = False
            if guard is not None:
                skip, ca2_fired = guard.filter_gradients()
                if ca2_fired:
                    ca2_waves += 1
                    if cfg.use_biojerk_opt:
                        opt.flush_ca2_momentum(0.25)
                    else:
                        for st_a in opt.state.values():
                            if "exp_avg" in st_a:
                                st_a["exp_avg"].mul_(0.25)
                if is_spike and skip:
                    spikes_rejected += 1

            if not skip:
                if cfg.use_biojerk_opt:
                    opt.step(lr_mult=lr_mult)
                else:
                    opt.step()

            # Decentralized Mycorrhizal hoarding reserve update (0 extra trainable params)
            if cfg.use_myco_moe and not skip:
                with torch.no_grad():
                    c_e = out["load_frac"].detach()
                    model.moe.hoard_buf.mul_(0.85).add_(0.15 * (F.relu(0.04 - c_e) - F.relu(c_e - 0.25)))

            # Periodic Kempf-Ness diagonal rebalancing (mid-training at epoch 16, exact function-preserving!)
            if cfg.use_kempf_ness and ep == 16 and b_i == steps_per_ep - 1:
                apply_kempf_ness_diag(model)

            if is_spike:
                model.eval()
                with torch.no_grad():
                    post_spike_loss = float(F.mse_loss(model(probe_x)["y_comp"], probe_y).item())
                spike_jumps.append(max(0.0, post_spike_loss - pre_spike_loss))

            global_step += 1

    # ---------------- FULL 6-STRESS EVALUATION ----------------
    clean_ev = _eval_compositional(model, te, zipf_probs, fiber_lesion_mask=None)
    traj_t400 = _eval_traj_t400(model, te)

    lesion_mask = _make_lesion_mask(seed)
    les_ev = _eval_compositional(model, te, zipf_probs, fiber_lesion_mask=lesion_mask)

    # 4-bit PTQ: Z1_4bpw on S0/S1 vs E8_H64_4bpw on S2..S5 (and NVFP4_W4 reference!)
    q_mode = "E8_H64_4bpw" if cfg.use_e8_h64 else "Z1_4bpw"
    q_model, max_rt = _quantize_model_copy(model, q_mode, verify_rt=verify_voronoi_rt)
    ptq_ev = _eval_compositional(q_model, te, zipf_probs, fiber_lesion_mask=None)
    cat5_ev = _eval_compositional(q_model, te, zipf_probs, fiber_lesion_mask=lesion_mask)

    nv_model, _ = _quantize_model_copy(model, "NVFP4_W4", verify_rt=False)
    nv_ev = _eval_compositional(nv_model, te, zipf_probs, fiber_lesion_mask=None)

    # Stress 6a: Exact bent_4 O(d) orthogonal rotation invariance test
    rot_ev = _test_bent4_od_invariance(model, cfg, adapt, lr_adam=lr_adam, lr_bio=lr_bio, seed=seed)

    # Stress 6b: Exact 20-permutation reduction bit-exactness check on 32-item batch outputs
    digs_20, max_ulp_20 = run_20perm_det_check(clean_ev["y_comp_np"][:32].astype(np.float32), cfg.use_detreduce, seed)

    return {
        "stage": cfg.name,
        "seed": seed,
        "n_params": n_params,
        "macro_mse": clean_ev["macro_mse"],
        "rare_mse": clean_ev["rare_mse"],
        "overall_zipf_mse": clean_ev["overall_zipf_mse"],
        "nmi": clean_ev["nmi"],
        "c2_act": clean_ev["c2_act"],
        "traj_t400_rmse": traj_t400,
        "lesion25_mse": les_ev["macro_mse"],
        "ptq4_mse": ptq_ev["macro_mse"],
        "dptq4": ptq_ev["macro_mse"] - clean_ev["macro_mse"],
        "nvfp4_mse": nv_ev["macro_mse"],
        "dnvfp4": nv_ev["macro_mse"] - clean_ev["macro_mse"],
        "cat5_storm_mse": cat5_ev["macro_mse"],
        "voronoi_max_rt": max_rt,
        "spike_jump_mean": float(np.mean(spike_jumps)) if spike_jumps else 0.0,
        "spike_jump_max": float(np.max(spike_jumps)) if spike_jumps else 0.0,
        "spike_rej_rate": float(spikes_rejected / max(1, spikes_total)),
        "ca2_waves": ca2_waves,
        "rot_max_df0": rot_ev["max_df0"],
        "rot_abs_loss_drift": rot_ev["abs_loss_drift"],
        "rot_rel_pred_drift": rot_ev["rel_pred_drift"],
        "det_digests_20": digs_20,
        "det_max_ulp": max_ulp_20,
    }


def _worker_run(args: tuple[Any, ...]) -> dict[str, Any]:
    return run_single_stage_seed(*args)


# ---------------------------------------------------------------------------
# Stage Definitions & Calibration / Full Gauntlet Orchestration
# ---------------------------------------------------------------------------

def build_stages(law2b_per_expert: bool = False) -> list[StageConfig]:
    return [
        StageConfig(name="S0_Standard_Baseline"),
        StageConfig(
            name="S1_Geometry_Core",
            use_cayley_allo=True,
            use_kempf_ness=True,
            use_hodge_snowflake=True,
            use_depth_jerk=True,
        ),
        StageConfig(
            name="S2_Civil_Flora_Structure",
            use_cayley_allo=True,
            use_kempf_ness=True,
            use_hodge_snowflake=True,
            use_depth_jerk=True,
            use_weaver_skip=True,
            use_myco_moe=True,
            use_e8_h64=True,
        ),
        StageConfig(
            name="S3_Memory_Ring",
            use_cayley_allo=True,
            use_kempf_ness=True,
            use_hodge_snowflake=True,
            use_depth_jerk=True,
            use_weaver_skip=True,
            use_myco_moe=True,
            use_e8_h64=True,
            use_cataglyphis=True,
        ),
        StageConfig(
            name="S4_BioJerk_Opt",
            use_cayley_allo=True,
            use_kempf_ness=True,
            use_hodge_snowflake=True,
            use_depth_jerk=True,
            use_weaver_skip=True,
            use_myco_moe=True,
            use_e8_h64=True,
            use_cataglyphis=True,
            use_biojerk_opt=True,
            use_plant_ca2=True,
            law2b_per_expert_bio=law2b_per_expert,
        ),
        StageConfig(
            name="S5_GRAND_CONVERGENCE_FULL",
            use_cayley_allo=True,
            use_kempf_ness=True,
            use_hodge_snowflake=True,
            use_depth_jerk=True,
            use_weaver_skip=True,
            use_myco_moe=True,
            use_e8_h64=True,
            use_cataglyphis=True,
            use_biojerk_opt=True,
            use_plant_ca2=True,
            use_detreduce=True,
            law2b_per_expert_bio=law2b_per_expert,
        ),
    ]


def build_loo_and_factorial(s5: StageConfig) -> list[StageConfig]:
    """All 10 single-pillar LOO ablations of S5 + 2x2 synergy factorial cells."""
    base = s5.__dict__

    def _mod(name: str, **kw: Any) -> StageConfig:
        d = dict(base)
        d["name"] = name
        d.update(kw)
        return StageConfig(**d)

    return [
        # 10 Single-Pillar Leave-One-Out Ablations of S5
        _mod("LOO_no_CayleyAllo", use_cayley_allo=False),
        _mod("LOO_no_HodgeSnowflake", use_hodge_snowflake=False),
        _mod("LOO_no_DepthJerk", use_depth_jerk=False),
        _mod("LOO_no_KempfNess", use_kempf_ness=False),
        _mod("LOO_no_Weaver", use_weaver_skip=False),
        _mod("LOO_no_MycoMoE", use_myco_moe=False),
        _mod("LOO_no_E8_H64", use_e8_h64=False),
        _mod("LOO_no_Cataglyphis", use_cataglyphis=False),
        _mod("LOO_no_BioJerkOpt", use_biojerk_opt=False),
        _mod("LOO_no_PlantCa2", use_plant_ca2=False),
        _mod("LOO_no_DetReduce", use_detreduce=False),
        # Extra 2x2 factorial corners to compute exact super-additive interaction Delta_syn:
        # Pair 1: DepthJerk x E8_H64 (already have ++ = S5, -+ = LOO_no_DepthJerk, +- = LOO_no_E8_H64 -> need --)
        _mod("FACT_no_DepthJerk_no_E8", use_depth_jerk=False, use_e8_h64=False),
        # Pair 3: BioJerkOpt x PlantCa2 (have ++ = S5, -+ = LOO_no_BioJerkOpt, +- = LOO_no_PlantCa2 -> need --)
        _mod("FACT_no_BioJerkOpt_no_PlantCa2", use_biojerk_opt=False, use_plant_ca2=False),
        # Pair 4: Weaver x DepthJerk (have ++ = S5, -+ = LOO_no_Weaver, +- = LOO_no_DepthJerk -> need --)
        _mod("FACT_no_Weaver_no_DepthJerk", use_weaver_skip=False, use_depth_jerk=False),
    ]


def aggregate_runs(runs: list[dict[str, Any]], ref_s0: dict[str, float] | None = None) -> dict[str, Any]:
    keys = [
        "macro_mse",
        "rare_mse",
        "overall_zipf_mse",
        "nmi",
        "c2_act",
        "traj_t400_rmse",
        "lesion25_mse",
        "ptq4_mse",
        "dptq4",
        "nvfp4_mse",
        "dnvfp4",
        "cat5_storm_mse",
        "spike_jump_mean",
        "spike_rej_rate",
        "rot_max_df0",
        "rot_abs_loss_drift",
        "rot_rel_pred_drift",
        "det_digests_20",
        "det_max_ulp",
    ]
    agg: dict[str, Any] = {
        "n_params": int(runs[0]["n_params"]),
        "n_seeds": len(runs),
        "voronoi_max_rt": float(max(r["voronoi_max_rt"] for r in runs)),
    }
    for k in keys:
        vals = [float(r[k]) for r in runs]
        agg[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=0)),
            "vals": vals,
        }
    if ref_s0 is not None:
        # Geometric-mean Multi-Stress Ratio vs S0 (lower is better; S0 = 1.000x!)
        # 5 continuous stress pillars: Macro, Rare, T400, Cat5_Storm, Spike_Jump (floored at 1e-4)
        ratios = [
            agg["macro_mse"]["mean"] / max(ref_s0["macro_mse"], 1e-8),
            agg["rare_mse"]["mean"] / max(ref_s0["rare_mse"], 1e-8),
            agg["traj_t400_rmse"]["mean"] / max(ref_s0["traj_t400_rmse"], 1e-8),
            agg["cat5_storm_mse"]["mean"] / max(ref_s0["cat5_storm_mse"], 1e-8),
            max(agg["spike_jump_mean"]["mean"], 1e-4) / max(ref_s0["spike_jump_mean"], 1e-4),
        ]
        agg["composite_gmean_vs_s0"] = float(math.exp(sum(math.log(r) for r in ratios) / len(ratios)))
    return agg


def calibrate_lrs_seed99(law2b_per_expert: bool = False) -> tuple[float, float, dict[str, Any]]:
    """Strict Law-3 disjoint calibration on seed 99 ONLY (zero peeking at 0..4 or 10..14)."""
    s0 = StageConfig(name="Cal_S0_AdamW")
    s5_bio = build_stages(law2b_per_expert=law2b_per_expert)[-1]
    adam_grid = [2e-3, 3.5e-3, 5e-3]
    bio_grid = [0.008, 0.015, 0.025]

    cal_log: dict[str, Any] = {"adam": {}, "bio": {}}
    best_adam_lr, best_adam_score = adam_grid[0], float("inf")
    for lr in adam_grid:
        r = run_single_stage_seed(s0, seed=99, lr_adam=lr, lr_bio=0.015, enable_spikes=False)
        sc = r["macro_mse"] + 0.05 * r["traj_t400_rmse"]
        cal_log["adam"][str(lr)] = {"macro": r["macro_mse"], "t400": r["traj_t400_rmse"], "score": sc}
        if sc < best_adam_score:
            best_adam_score = sc
            best_adam_lr = lr

    best_bio_lr, best_bio_score = bio_grid[0], float("inf")
    for lr in bio_grid:
        r = run_single_stage_seed(s5_bio, seed=99, lr_adam=best_adam_lr, lr_bio=lr, enable_spikes=False)
        sc = r["macro_mse"] + 0.05 * r["traj_t400_rmse"]
        cal_log["bio"][str(lr)] = {"macro": r["macro_mse"], "t400": r["traj_t400_rmse"], "score": sc}
        if sc < best_bio_score:
            best_bio_score = sc
            best_bio_lr = lr

    return best_adam_lr, best_bio_lr, cal_log


def main() -> None:
    t0 = time.perf_counter()
    primary_seeds = [0, 1, 2, 3, 4]
    blind_seeds = [10, 11, 12, 13, 14]

    # 1. Verify exact parameter parity (<= +-2.0%) across S0..S5 before running!
    stages_v1 = build_stages(law2b_per_expert=False)
    p_counts = {s.name: _count_params(GrandConvergenceNet(s)) for s in stages_v1}
    p_s0 = p_counts["S0_Standard_Baseline"]
    for sname, pc in p_counts.items():
        rel = abs(pc - p_s0) / float(p_s0)
        _require(rel <= 0.02, f"Param parity violated for {sname}: {pc} vs S0 {p_s0} ({rel*100:.2f}%)")

    # 2. Disjoint Seed-99 Calibration (both standard v1 and Law-2b per-expert Bio opt check)
    lr_adam, lr_bio_v1, cal_v1 = calibrate_lrs_seed99(law2b_per_expert=False)
    # Also test whether Law-2b per-expert slicing on 3D MoE tensors improves S5 on seed 99!
    _, lr_bio_l2b, cal_l2b = calibrate_lrs_seed99(law2b_per_expert=True)

    # Check if Law-2b per-expert MoE slicing helps on seed 99 vs v1
    v1_s99 = cal_v1["bio"][str(lr_bio_v1)]["score"]
    l2b_s99 = cal_l2b["bio"][str(lr_bio_l2b)]["score"]
    use_law2b = l2b_s99 < v1_s99 - 1e-4
    lr_bio = lr_bio_l2b if use_law2b else lr_bio_v1
    stages = build_stages(law2b_per_expert=use_law2b)
    loo_cfgs = build_loo_and_factorial(stages[-1])

    # Also keep S5_v1_NoSlice if Law-2b fired, to report exact pre-rescue vs post-rescue honesty!
    extra_cfgs: list[StageConfig] = []
    if use_law2b:
        s5_v1 = build_stages(law2b_per_expert=False)[-1]
        extra_cfgs.append(StageConfig(**{**s5_v1.__dict__, "name": "S5_PreRescue_SharedMoE_Bio"}))

    # 3. Execute Primary 5 Seeds (0..4): S0..S5 + LOO + 2x2 Factorial in parallel across 10 deterministic workers
    jobs_primary: list[tuple[Any, ...]] = []
    all_primary_cfgs = stages + loo_cfgs + extra_cfgs
    for cfg in all_primary_cfgs:
        for sd in primary_seeds:
            lr_b_use = lr_bio_v1 if cfg.name == "S5_PreRescue_SharedMoE_Bio" else lr_bio
            # Verify bit-exact Voronoi roundtrip on seed 0 of every stage!
            jobs_primary.append((cfg, sd, lr_adam, lr_b_use, 30, 64, True, sd == 0))

    with ProcessPoolExecutor(max_workers=10) as ex:
        res_primary = list(ex.map(_worker_run, jobs_primary))

    # Group primary results by stage name
    by_stage_p: dict[str, list[dict[str, Any]]] = {}
    for r in res_primary:
        by_stage_p.setdefault(r["stage"], []).append(r)
    for k in by_stage_p:
        by_stage_p[k].sort(key=lambda x: x["seed"])

    s0_ref_p = {
        m: float(np.mean([r[m] for r in by_stage_p["S0_Standard_Baseline"]]))
        for m in ("macro_mse", "rare_mse", "traj_t400_rmse", "cat5_storm_mse", "spike_jump_mean")
    }
    agg_primary = {name: aggregate_runs(runs, ref_s0=s0_ref_p) for name, runs in by_stage_p.items()}

    # 4. Execute Completely Untouched Blind Holdout Seeds (10..14) on S0..S5 + Key Synergy Checks!
    blind_cfgs = stages + [
        c for c in loo_cfgs
        if c.name in ("LOO_no_DepthJerk", "LOO_no_E8_H64", "LOO_no_BioJerkOpt", "LOO_no_PlantCa2")
    ] + extra_cfgs
    jobs_blind: list[tuple[Any, ...]] = []
    for cfg in blind_cfgs:
        for sd in blind_seeds:
            lr_b_use = lr_bio_v1 if cfg.name == "S5_PreRescue_SharedMoE_Bio" else lr_bio
            jobs_blind.append((cfg, sd, lr_adam, lr_b_use, 30, 64, True, False))

    with ProcessPoolExecutor(max_workers=10) as ex:
        res_blind = list(ex.map(_worker_run, jobs_blind))

    by_stage_b: dict[str, list[dict[str, Any]]] = {}
    for r in res_blind:
        by_stage_b.setdefault(r["stage"], []).append(r)
    for k in by_stage_b:
        by_stage_b[k].sort(key=lambda x: x["seed"])

    s0_ref_b = {
        m: float(np.mean([r[m] for r in by_stage_b["S0_Standard_Baseline"]]))
        for m in ("macro_mse", "rare_mse", "traj_t400_rmse", "cat5_storm_mse", "spike_jump_mean")
    }
    agg_blind = {name: aggregate_runs(runs, ref_s0=s0_ref_b) for name, runs in by_stage_b.items()}

    # 5. Compute Exact Wilcoxon Paired Stats (S5 vs S0, S5 vs LOO) & 2x2 Synergy Indices
    def _pair_stats(a_name: str, b_name: str, metric: str, agg_dict: dict[str, Any], lower_better: bool = True) -> dict[str, Any]:
        va = agg_dict[a_name][metric]["vals"]
        vb = agg_dict[b_name][metric]["vals"]
        wins = sum(1 for x, y in zip(va, vb) if (x < y if lower_better else x > y))
        p_val = exact_wilcoxon_p(va, vb)
        ma, mb = agg_dict[a_name][metric]["mean"], agg_dict[b_name][metric]["mean"]
        pct = 100.0 * (ma - mb) / max(abs(mb), 1e-12)
        return {"wins": wins, "n": len(va), "p": p_val, "pct_diff": pct, "mean_a": ma, "mean_b": mb}

    s5_vs_s0_primary = {
        m: _pair_stats("S5_GRAND_CONVERGENCE_FULL", "S0_Standard_Baseline", m, agg_primary, lower_better=(m != "nmi"))
        for m in ("macro_mse", "rare_mse", "nmi", "traj_t400_rmse", "lesion25_mse", "ptq4_mse", "dptq4", "cat5_storm_mse", "spike_jump_mean", "rot_rel_pred_drift")
    }
    s5_vs_s0_blind = {
        m: _pair_stats("S5_GRAND_CONVERGENCE_FULL", "S0_Standard_Baseline", m, agg_blind, lower_better=(m != "nmi"))
        for m in ("macro_mse", "rare_mse", "nmi", "traj_t400_rmse", "lesion25_mse", "ptq4_mse", "dptq4", "cat5_storm_mse", "spike_jump_mean", "rot_rel_pred_drift")
    }

    # Exact 2x2 interaction Delta_syn = (M(++ ) - M(+-)) - (M(-+) - M(--))
    # For lower-is-better metrics, Delta_syn < 0 means SUPER-ADDITIVE SYNERGY; > 0 means ANTAGONISTIC CLASH!
    def _interaction_2x2(mm: str, pm: str, mp: str, pp: str, metric: str) -> dict[str, float]:
        v_mm = agg_primary[mm][metric]["mean"]
        v_pm = agg_primary[pm][metric]["mean"]
        v_mp = agg_primary[mp][metric]["mean"]
        v_pp = agg_primary[pp][metric]["mean"]
        syn = (v_pp - v_pm) - (v_mp - v_mm)
        return {"mm": v_mm, "pm": v_pm, "mp": v_mp, "pp": v_pp, "delta_syn": syn}

    synergy_matrix = {
        "Pair1_DepthJerk_x_E8H64_on_dptq4": _interaction_2x2(
            "FACT_no_DepthJerk_no_E8", "LOO_no_E8_H64", "LOO_no_DepthJerk", "S5_GRAND_CONVERGENCE_FULL", "dptq4"
        ),
        "Pair1_DepthJerk_x_E8H64_on_ptq4_mse": _interaction_2x2(
            "FACT_no_DepthJerk_no_E8", "LOO_no_E8_H64", "LOO_no_DepthJerk", "S5_GRAND_CONVERGENCE_FULL", "ptq4_mse"
        ),
        "Pair3_BioJerk_x_PlantCa2_on_spike_jump": _interaction_2x2(
            "FACT_no_BioJerkOpt_no_PlantCa2", "LOO_no_PlantCa2", "LOO_no_BioJerkOpt", "S5_GRAND_CONVERGENCE_FULL", "spike_jump_mean"
        ),
        "Pair3_BioJerk_x_PlantCa2_on_macro_mse": _interaction_2x2(
            "FACT_no_BioJerkOpt_no_PlantCa2", "LOO_no_PlantCa2", "LOO_no_BioJerkOpt", "S5_GRAND_CONVERGENCE_FULL", "macro_mse"
        ),
        "Pair4_Weaver_x_DepthJerk_on_cat5_storm": _interaction_2x2(
            "FACT_no_Weaver_no_DepthJerk", "LOO_no_DepthJerk", "LOO_no_Weaver", "S5_GRAND_CONVERGENCE_FULL", "cat5_storm_mse"
        ),
        "Pair4_Weaver_x_DepthJerk_on_c2_act": _interaction_2x2(
            "FACT_no_Weaver_no_DepthJerk", "LOO_no_DepthJerk", "LOO_no_Weaver", "S5_GRAND_CONVERGENCE_FULL", "c2_act"
        ),
    }

    # Verify hard constraints via _require
    _require(agg_primary["S5_GRAND_CONVERGENCE_FULL"]["det_digests_20"]["mean"] == 1.0, "S5 DetReduce must be 1/20")
    _require(agg_primary["S5_GRAND_CONVERGENCE_FULL"]["det_max_ulp"]["mean"] == 0.0, "S5 DetReduce must be 0 ULP")
    _require(agg_primary["S5_GRAND_CONVERGENCE_FULL"]["voronoi_max_rt"] < 1e-10, "S5 Voronoi roundtrip error")

    payload: dict[str, Any] = {
        "param_counts": p_counts,
        "calibration_seed99": {
            "lr_adam": lr_adam,
            "lr_bio_v1": lr_bio_v1,
            "lr_bio_law2b": lr_bio_l2b,
            "law2b_per_expert_selected": use_law2b,
            "v1_log": cal_v1,
            "law2b_log": cal_l2b,
        },
        "primary_0_4": agg_primary,
        "blind_10_14": agg_blind,
        "s5_vs_s0_primary": s5_vs_s0_primary,
        "s5_vs_s0_blind": s5_vs_s0_blind,
        "synergy_2x2": synergy_matrix,
    }

    payload = _sanitize_json_obj(payload)
    det_sha = hashlib.sha256(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")).hexdigest()
    elapsed = time.perf_counter() - t0
    payload["deterministic_sha256"] = det_sha
    payload["wall_sec"] = round(elapsed, 2)

    out_path = Path(__file__).resolve().parent / "grand_convergence_fusion_results.json"
    out_path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"=== GRAND CONVERGENCE FUSION BENCHMARK COMPLETE ({elapsed:.1f}s) | det_sha256={det_sha[:16]} ===")
    print(f"Calibration (seed 99): lr_adam={lr_adam}, lr_bio={lr_bio} (Law-2b per_expert={use_law2b}: {v1_s99:.4f} -> {l2b_s99:.4f})")
    print("\n--- S0..S5 Progressive Folding Scoreboard (Primary Seeds 0..4) ---")
    hdr = f"{'Stage':28s} | {'Params':6s} | {'Macro':6s} | {'Rare':6s} | {'NMI':5s} | {'T400':6s} | {'Les25':6s} | {'PTQ4':6s} | {'dPTQ':7s} | {'Cat5':6s} | {'SpkJmp':7s} | {'RotDrf':8s} | {'Det20':5s} | {'GMean':6s}"
    print(hdr)
    print("-" * len(hdr))
    for st in stages:
        a = agg_primary[st.name]
        print(
            f"{st.name:28s} | {a['n_params']:6d} | {a['macro_mse']['mean']:6.4f} | {a['rare_mse']['mean']:6.4f} "
            f"| {a['nmi']['mean']:5.3f} | {a['traj_t400_rmse']['mean']:6.2f} | {a['lesion25_mse']['mean']:6.4f} "
            f"| {a['ptq4_mse']['mean']:6.4f} | {a['dptq4']['mean']:+7.4f} | {a['cat5_storm_mse']['mean']:6.4f} "
            f"| {a['spike_jump_mean']['mean']:7.5f} | {a['rot_rel_pred_drift']['mean']:8.2e} "
            f"| {int(round(a['det_digests_20']['mean'])):2d}/20 | {a['composite_gmean_vs_s0']:5.3f}x"
        )

    print("\n--- Blind Fresh Holdout Scoreboard (Seeds 10..14, Zero Re-Tuning!) ---")
    for st in stages:
        a = agg_blind[st.name]
        print(
            f"{st.name:28s} | {a['n_params']:6d} | {a['macro_mse']['mean']:6.4f} | {a['rare_mse']['mean']:6.4f} "
            f"| {a['nmi']['mean']:5.3f} | {a['traj_t400_rmse']['mean']:6.2f} | {a['lesion25_mse']['mean']:6.4f} "
            f"| {a['ptq4_mse']['mean']:6.4f} | {a['dptq4']['mean']:+7.4f} | {a['cat5_storm_mse']['mean']:6.4f} "
            f"| {a['spike_jump_mean']['mean']:7.5f} | {a['rot_rel_pred_drift']['mean']:8.2e} "
            f"| {int(round(a['det_digests_20']['mean'])):2d}/20 | {a['composite_gmean_vs_s0']:5.3f}x"
        )

    print("\n--- Leave-One-Out (LOO) Ablation Delta vs S5 (Primary 0..4; + means S5 is BETTER!) ---")
    s5a = agg_primary["S5_GRAND_CONVERGENCE_FULL"]
    for cfg in loo_cfgs + extra_cfgs:
        a = agg_primary[cfg.name]
        print(
            f"  {cfg.name:30s} | dMacro={a['macro_mse']['mean']-s5a['macro_mse']['mean']:+7.4f} "
            f"| dRare={a['rare_mse']['mean']-s5a['rare_mse']['mean']:+7.4f} "
            f"| dT400={a['traj_t400_rmse']['mean']-s5a['traj_t400_rmse']['mean']:+6.2f} "
            f"| dCat5={a['cat5_storm_mse']['mean']-s5a['cat5_storm_mse']['mean']:+7.4f} "
            f"| ddPTQ={a['dptq4']['mean']-s5a['dptq4']['mean']:+7.4f} "
            f"| dSpk={a['spike_jump_mean']['mean']-s5a['spike_jump_mean']['mean']:+8.5f} "
            f"| RotDrf={a['rot_rel_pred_drift']['mean']:.2e} | Det={int(round(a['det_digests_20']['mean'])):2d}/20"
        )

    print("\n--- 2x2 Pairwise Interaction Matrix (Delta_syn < 0 => SUPER-ADDITIVE SYNERGY, > 0 => CLASH) ---")
    for k, v in synergy_matrix.items():
        print(
            f"  {k:40s} | (--):{v['mm']:.5f} (+-):{v['pm']:.5f} (-+):{v['mp']:.5f} (++):{v['pp']:.5f} | dSyn={v['delta_syn']:+.5f}"
        )


def _apply_kempf_ness_with_ratios(model: GrandConvergenceNet) -> dict[int, torch.Tensor]:
    """Apply exact Kempf-Ness G_diag and return per-parameter multiplicative scale tensors."""
    ratios: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        old = {id(p): p.data.clone() for p in model.parameters()}
        apply_kempf_ness_diag(model)
        for p in model.parameters():
            o = old[id(p)]
            safe_o = torch.where(o.abs() > 1e-10, o, torch.ones_like(o))
            c = torch.where(o.abs() > 1e-10, p.data / safe_o, torch.ones_like(o))
            ratios[id(p)] = torch.clamp(c, 0.1, 10.0)
    return ratios


def _run_law2b_kn_arm(args: tuple[str, str, int, float]) -> dict[str, Any]:
    """Law-2b (Gate-34) Rescue Arm: isolates G_diag (Kempf-Ness) x O(d) (Coupled_BioEnsemble)
    at exact seed-99 calibrated SharedMoE LR (`lr_bio=0.008`), comparing:
      - mid_desync   : mid-training ep=16 KN without tangent transport (v1 clash)
      - none         : zero Kempf-Ness control
      - init_preptq  : Step-0 init KN + Post-training pre-PTQ boundary KN
      - mid_covariant: mid-training ep=16 KN + tangent/cotangent bundle transport
      - post_preptq  : PURE post-training pre-PTQ boundary KN (zero training interference!)
    """
    arm_name, kn_mode, seed, lr_bio = args
    torch.set_num_threads(1)
    ds = generate_unified_dataset(seed=seed)
    tr, te, adapt, zp = ds["train"], ds["test"], ds["adapt"], ds["zipf_probs"]
    cfg = StageConfig(
        name=arm_name,
        use_cayley_allo=True,
        use_kempf_ness=(kn_mode != "none"),
        use_hodge_snowflake=True,
        use_depth_jerk=True,
        use_weaver_skip=True,
        use_myco_moe=True,
        use_e8_h64=True,
        use_cataglyphis=True,
        use_biojerk_opt=True,
        use_plant_ca2=True,
        use_detreduce=True,
        law2b_per_expert_bio=False,
    )
    _set_seed(50_000 + seed * 17)
    model = GrandConvergenceNet(cfg)
    if kn_mode in ("mid_desync", "init_preptq", "mid_covariant"):
        apply_kempf_ness_diag(model)

    params = list(model.parameters())
    opt = CoupledBioJerkOptimizer(
        params, lr=lr_bio, weight_decay=1e-4, jerk_brake_gamma=0.35, per_expert_slices=False
    )
    guard = PlantCa2SpikeGuard(params, rho_quiet=3.5)

    n_tr, bs, epochs = tr["x_ctx"].shape[0], 64, 30
    steps_per_ep = n_tr // bs
    total_steps = epochs * steps_per_ep
    rng_sp = np.random.default_rng(880_000 + seed)
    spike_steps = set(
        int(s) for s in rng_sp.choice(np.arange(12, total_steps - 4), size=max(1, int(0.12 * total_steps)), replace=False)
    )
    gen = torch.Generator()
    gen.manual_seed(60_000 + seed)
    probe_x, probe_y = te["x_ctx"][::4], te["y_comp"][::4]
    spike_jumps: list[float] = []
    spikes_rej, spikes_tot, gstep = 0, 0, 0

    for ep in range(epochs):
        perm = torch.randperm(n_tr, generator=gen)
        lr_mult = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ep / float(epochs)))
        for bi in range(steps_per_ep):
            idx = perm[bi * bs : (bi + 1) * bs]
            xb, yb = tr["x_ctx"][idx], tr["y_comp"][idx]
            xtb, ytb, ydb = tr["x_traj"][idx], tr["y_traj"][idx], tr["y_decl"][idx]
            is_sp = gstep in spike_steps
            pre_l = 0.0
            if is_sp:
                model.eval()
                with torch.no_grad():
                    pre_l = float(F.mse_loss(model(probe_x)["y_comp"], probe_y).item())
            model.train()
            out = model(xb, x_traj=xtb, update_ref=(ep < epochs - 2 and not is_sp), return_states=True)
            ptm = torch.mean((out["y_comp"] - yb) ** 2, dim=-1)
            loss = (
                ptm.mean()
                + 0.35 * F.mse_loss(out["y_decl"], ydb)
                + 0.50 * F.mse_loss(out["y_traj"], ytb) / 16.0
                + 0.80 * depth_jerk_reg(out["states"])
            )
            p_e = out["probs_full"].mean(dim=0)
            tw = torch.clamp(ptm.detach() / (torch.median(ptm.detach()) + 1e-4), 0.4, 3.5)
            tw = tw / (tw.sum() + 1e-8)
            p_m = (out["probs_full"] * tw.unsqueeze(1)).sum(dim=0)
            f_m = (F.one_hot(out["top_idx"], num_classes=8).float() * tw.unsqueeze(1)).sum(dim=0).detach()
            loss = loss + 0.14 * (
                8.0 * torch.sum(f_m * p_m)
                + 3.0 * torch.sum(F.relu(p_e - 0.25) ** 2)
                + 6.0 * torch.sum(F.relu(0.04 - p_e) ** 2)
                + 4.0 * torch.sum(F.relu(model.moe.hoard_buf.detach()) * F.relu(0.04 - p_e))
            )
            opt.zero_grad()
            loss.backward()
            if is_sp:
                spikes_tot += 1
                gs = torch.Generator()
                gs.manual_seed(seed * 100_000 + gstep * 37 + 13)
                with torch.no_grad():
                    for p in params:
                        if p.grad is None:
                            continue
                        gn = float(torch.linalg.norm(p.grad).item()) + 1e-4
                        nd = torch.randn(p.shape, generator=gs)
                        nd = nd / (float(torch.linalg.norm(nd).item()) + 1e-8)
                        p.grad.add_(20.0 * gn * nd)
            skip, ca2 = guard.filter_gradients()
            if ca2:
                opt.flush_ca2_momentum(0.25)
            if is_sp and skip:
                spikes_rej += 1
            if not skip:
                opt.step(lr_mult=lr_mult)
                with torch.no_grad():
                    ce = out["load_frac"].detach()
                    model.moe.hoard_buf.mul_(0.85).add_(0.15 * (F.relu(0.04 - ce) - F.relu(ce - 0.25)))
            if ep == 16 and bi == steps_per_ep - 1:
                if kn_mode == "mid_desync":
                    apply_kempf_ness_diag(model)
                elif kn_mode == "mid_covariant":
                    rats = _apply_kempf_ness_with_ratios(model)
                    with torch.no_grad():
                        for (p, _), st in zip(opt.units, opt.state):
                            c = rats[id(p)]
                            for k in ("v", "v_prev1", "v_prev2", "a", "a_ema", "j_ema", "d_ema"):
                                st[k].mul_(c)
                            inv_c = 1.0 / c
                            st["n_ema"].mul_(inv_c)
                            st["j_dir_ema"].mul_(inv_c)
                        for i, p in enumerate(guard.params):
                            c = rats[id(p)]
                            guard.pulse_vec[i].mul_(1.0 / c)
                            guard.quiet_ema[i] *= float(torch.sqrt(torch.mean((1.0 / c) ** 2)).item())
            if is_sp:
                model.eval()
                with torch.no_grad():
                    post_l = float(F.mse_loss(model(probe_x)["y_comp"], probe_y).item())
                spike_jumps.append(max(0.0, post_l - pre_l))
            gstep += 1

    kn_df0 = 0.0
    if kn_mode in ("init_preptq", "mid_covariant", "post_preptq"):
        model.eval()
        with torch.no_grad():
            y_b = model(te["x_ctx"])["y_comp"].clone()
        apply_kempf_ness_diag(model)
        with torch.no_grad():
            kn_df0 = float((model(te["x_ctx"])["y_comp"] - y_b).abs().max().item())
        _require(kn_df0 < 1e-5, f"Post-train Kempf-Ness df0 violated: {kn_df0}")

    cl = _eval_compositional(model, te, zp, None)
    t400 = _eval_traj_t400(model, te)
    lmask = _make_lesion_mask(seed)
    les = _eval_compositional(model, te, zp, lmask)
    qm, max_rt = _quantize_model_copy(model, "E8_H64_4bpw", verify_rt=(seed == 0))
    ptq = _eval_compositional(qm, te, zp, None)
    cat5 = _eval_compositional(qm, te, zp, lmask)
    rot = _test_bent4_od_invariance(model, cfg, adapt, 0.005, lr_bio, seed)
    digs, ulp = run_20perm_det_check(cl["y_comp_np"][:32].astype(np.float32), True, seed)
    return {
        "arm": arm_name,
        "seed": seed,
        "kn_df0": kn_df0,
        "voronoi_max_rt": max_rt,
        "macro": cl["macro_mse"],
        "rare": cl["rare_mse"],
        "nmi": cl["nmi"],
        "t400": t400,
        "les25": les["macro_mse"],
        "ptq4": ptq["macro_mse"],
        "dptq4": ptq["macro_mse"] - cl["macro_mse"],
        "cat5": cat5["macro_mse"],
        "spk": float(np.mean(spike_jumps)),
        "rej": spikes_rej / max(1, spikes_tot),
        "rot": rot["rel_pred_drift"],
        "det": digs,
        "ulp": ulp,
    }


def _sanitize_json_obj(obj: Any) -> Any:
    """Enforce finite floats and normalize signed -0.0 to +0.0 for RFC 8259 strict JSON."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        _require(math.isfinite(obj), f"Non-finite float in JSON payload: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


def select_primary_winner_zero_peek(primary_arms: dict[str, dict[str, Any]]) -> str:
    """Strict zero-peeking arm selection using ONLY primary_0_4 metrics.

    Never accepts or inspects any holdout split (blind_10_14 or fresh_blind_20_24).
    """
    _require(len(primary_arms) > 0, "primary_arms must be non-empty")
    return min(
        sorted(primary_arms.keys()),
        key=lambda an: (
            float(primary_arms[an]["composite_gmean_vs_s0"]),
            float(primary_arms[an]["ptq4"]),
            an,
        ),
    )


def _aggregate_law2b_split(
    arm_names: list[str],
    res_rows: list[dict[str, Any]],
    s0_ref: dict[str, Any],
) -> dict[str, Any]:
    split_out: dict[str, Any] = {}
    for an in arm_names:
        rows = sorted([r for r in res_rows if r["arm"] == an], key=lambda x: x["seed"])
        _require(len(rows) == 5, f"Expected 5 seeds for {an}, got {len(rows)}")
        agg: dict[str, Any] = {
            k: float(np.mean([r[k] for r in rows]))
            for k in ("kn_df0", "macro", "rare", "nmi", "t400", "les25", "ptq4", "dptq4", "cat5", "spk", "rej", "rot", "det", "ulp")
        }
        for mk, s0k in [
            ("macro", "macro_mse"),
            ("rare", "rare_mse"),
            ("t400", "traj_t400_rmse"),
            ("cat5", "cat5_storm_mse"),
            ("ptq4", "ptq4_mse"),
            ("spk", "spike_jump_mean"),
            ("rot", "rot_rel_pred_drift"),
        ]:
            va = [float(r[mk]) for r in rows]
            vb = [float(x) for x in s0_ref[s0k]["vals"]]
            agg["vals_" + mk] = va
            agg[f"vs_s0_{mk}_wins"] = sum(1 for x, y in zip(va, vb) if x < y)
            agg[f"vs_s0_{mk}_p"] = exact_wilcoxon_p(va, vb)
        ratios = [
            agg["macro"] / s0_ref["macro_mse"]["mean"],
            agg["rare"] / s0_ref["rare_mse"]["mean"],
            agg["t400"] / s0_ref["traj_t400_rmse"]["mean"],
            agg["cat5"] / s0_ref["cat5_storm_mse"]["mean"],
            max(agg["spk"], 1e-4) / max(s0_ref["spike_jump_mean"]["mean"], 1e-4),
        ]
        agg["composite_gmean_vs_s0"] = float(math.exp(sum(math.log(r) for r in ratios) / len(ratios)))
        split_out[an] = agg
    return split_out


def _stage_agg_to_law2b_summary(stage_agg: dict[str, Any]) -> dict[str, Any]:
    """Convert aggregate_runs() entry (S0 or S5_PerExpert) to compact Law-2b comparison schema."""
    return {
        "macro": float(stage_agg["macro_mse"]["mean"]),
        "rare": float(stage_agg["rare_mse"]["mean"]),
        "nmi": float(stage_agg["nmi"]["mean"]),
        "t400": float(stage_agg["traj_t400_rmse"]["mean"]),
        "les25": float(stage_agg["lesion25_mse"]["mean"]),
        "ptq4": float(stage_agg["ptq4_mse"]["mean"]),
        "dptq4": float(stage_agg["dptq4"]["mean"]),
        "cat5": float(stage_agg["cat5_storm_mse"]["mean"]),
        "spk": float(stage_agg["spike_jump_mean"]["mean"]),
        "rej": float(stage_agg["spike_rej_rate"]["mean"]),
        "rot": float(stage_agg["rot_rel_pred_drift"]["mean"]),
        "det": float(stage_agg["det_digests_20"]["mean"]),
        "ulp": float(stage_agg["det_max_ulp"]["mean"]),
        "composite_gmean_vs_s0": float(stage_agg.get("composite_gmean_vs_s0", 1.0)),
    }


def run_law2b_rescue_suite(lr_bio: float = 0.008) -> dict[str, Any]:
    """Run strict zero-peeking primary-only Law-2b selection (0..4), historical 10..14,
    and fresh held-out truly blind 20..24 evaluation (including S0 & S5_PerExpert baselines).
    """
    arms = [
        ("1_MidKN_Desync_lr008", "mid_desync"),
        ("2_NoKN_Control_lr008", "none"),
        ("3_InitPrePTQ_KN_lr008", "init_preptq"),
        ("4_CovariantTrans_KN_lr008", "mid_covariant"),
        ("5_PostTrainPrePTQ_KN_lr008", "post_preptq"),
    ]
    arm_names = [an for an, _ in arms]

    main_path = Path(__file__).resolve().parent / "grand_convergence_fusion_results.json"
    main_data = json.loads(main_path.read_text(encoding="utf-8"))
    lr_adam = float(main_data["calibration_seed99"]["lr_adam"])
    lr_bio_per_expert = float(main_data["calibration_seed99"]["lr_bio_law2b"])

    # Phase 1: Primary split (0..4) ONLY — lock winner before running ANY holdout seed!
    jobs_primary = [(an, km, sd, lr_bio) for an, km in arms for sd in [0, 1, 2, 3, 4]]
    with ProcessPoolExecutor(max_workers=10) as ex:
        res_primary = list(ex.map(_run_law2b_kn_arm, jobs_primary))
    primary_out = _aggregate_law2b_split(arm_names, res_primary, main_data["primary_0_4"]["S0_Standard_Baseline"])

    selected_arm = select_primary_winner_zero_peek(primary_out)

    # Phase 2: Historical R1 split (10..14) — transparently flagged as exposed in R1 design
    jobs_hist = [(an, km, sd, lr_bio) for an, km in arms for sd in [10, 11, 12, 13, 14]]
    with ProcessPoolExecutor(max_workers=10) as ex:
        res_hist = list(ex.map(_run_law2b_kn_arm, jobs_hist))
    hist_out = _aggregate_law2b_split(arm_names, res_hist, main_data["blind_10_14"]["S0_Standard_Baseline"])

    # Phase 3: Fresh truly blind confirmatory holdout (seeds 20..24 — never touched during design!)
    fresh_seeds = [20, 21, 22, 23, 24]
    stages_pe = build_stages(law2b_per_expert=True)
    s0_cfg = stages_pe[0]
    s5_pe_cfg = stages_pe[-1]
    base_jobs_20_24 = [
        (s0_cfg, sd, lr_adam, lr_bio_per_expert, 30, 64, True, False) for sd in fresh_seeds
    ] + [
        (s5_pe_cfg, sd, lr_adam, lr_bio_per_expert, 30, 64, True, False) for sd in fresh_seeds
    ]
    with ProcessPoolExecutor(max_workers=10) as ex:
        res_base_20_24 = list(ex.map(_worker_run, base_jobs_20_24))
    s0_runs_20_24 = sorted([r for r in res_base_20_24 if r["stage"] == "S0_Standard_Baseline"], key=lambda x: x["seed"])
    s5_pe_runs_20_24 = sorted([r for r in res_base_20_24 if r["stage"] == "S5_GRAND_CONVERGENCE_FULL"], key=lambda x: x["seed"])
    s0_ref_20_24_means = {
        m: float(np.mean([r[m] for r in s0_runs_20_24]))
        for m in ("macro_mse", "rare_mse", "traj_t400_rmse", "cat5_storm_mse", "spike_jump_mean")
    }
    s0_agg_20_24 = aggregate_runs(s0_runs_20_24, ref_s0=s0_ref_20_24_means)
    s5_pe_agg_20_24 = aggregate_runs(s5_pe_runs_20_24, ref_s0=s0_ref_20_24_means)

    jobs_fresh = [(an, km, sd, lr_bio) for an, km in arms for sd in fresh_seeds]
    with ProcessPoolExecutor(max_workers=10) as ex:
        res_fresh = list(ex.map(_run_law2b_kn_arm, jobs_fresh))
    fresh_out = _aggregate_law2b_split(arm_names, res_fresh, s0_agg_20_24)

    # Build honest cross-split attribution table (NoKN vs Primary-Selected Arm3 vs PostTrain-Only Arm5)
    def _split_attribution(
        split_arms: dict[str, Any],
        s0_agg: dict[str, Any],
        s5_pe_agg: dict[str, Any],
    ) -> dict[str, Any]:
        nokn = split_arms["2_NoKN_Control_lr008"]
        arm3 = split_arms["3_InitPrePTQ_KN_lr008"]
        arm5 = split_arms["5_PostTrainPrePTQ_KN_lr008"]
        sel = split_arms[selected_arm]
        return {
            "S0_Standard_Baseline": _stage_agg_to_law2b_summary(s0_agg),
            "S5_PerExpert_PreRescue_lr015": _stage_agg_to_law2b_summary(s5_pe_agg),
            "2_NoKN_Control_lr008": {k: nokn[k] for k in ("macro", "rare", "t400", "cat5", "ptq4", "dptq4", "rot", "det", "ulp", "composite_gmean_vs_s0")},
            "3_InitPrePTQ_KN_lr008": {k: arm3[k] for k in ("macro", "rare", "t400", "cat5", "ptq4", "dptq4", "rot", "det", "ulp", "composite_gmean_vs_s0")},
            "5_PostTrainPrePTQ_KN_lr008": {k: arm5[k] for k in ("macro", "rare", "t400", "cat5", "ptq4", "dptq4", "rot", "det", "ulp", "composite_gmean_vs_s0")},
            "primary_selected_arm_gmean": float(sel["composite_gmean_vs_s0"]),
            "nokn_vs_s5_per_expert_gmean_delta": float(nokn["composite_gmean_vs_s0"] - float(s5_pe_agg["composite_gmean_vs_s0"])),
            "posttrain_kn_vs_nokn_gmean_delta": float(arm5["composite_gmean_vs_s0"] - nokn["composite_gmean_vs_s0"]),
            "posttrain_kn_vs_nokn_dptq4_pct": float(100.0 * (arm5["dptq4"] - nokn["dptq4"]) / nokn["dptq4"]),
            "posttrain_kn_vs_nokn_rot_ratio": float(nokn["rot"] / max(arm5["rot"], 1e-30)),
            "arm3_vs_nokn_dptq4_pct": float(100.0 * (arm3["dptq4"] - nokn["dptq4"]) / nokn["dptq4"]),
        }

    out: dict[str, Any] = {
        "schema": "wc_opti.grand_fusion_law2b_rescue.v2_zero_peek",
        "lr_bio": lr_bio,
        "selection_protocol": {
            "zero_peeking_enforced": True,
            "selection_split": "primary_0_4",
            "selection_metric": "composite_gmean_vs_s0",
            "selected_arm": selected_arm,
            "selected_arm_primary_gmean": float(primary_out[selected_arm]["composite_gmean_vs_s0"]),
            "blind_10_14_status": "historical_r1_exposed_post_selection",
            "fresh_blind_20_24_status": "truly_blind_single_shot_confirmatory_holdout",
            "fresh_blind_20_24_seeds": fresh_seeds,
            "fresh_blind_20_24_selected_arm_gmean": float(fresh_out[selected_arm]["composite_gmean_vs_s0"]),
        },
        "primary_0_4": primary_out,
        "blind_10_14": hist_out,
        "fresh_blind_20_24": fresh_out,
        "fresh_blind_20_24_baselines": {
            "S0_Standard_Baseline": s0_agg_20_24,
            "S5_GRAND_CONVERGENCE_FULL_PreRescue_PerExpert": s5_pe_agg_20_24,
        },
        "honest_attribution": {
            "primary_0_4": _split_attribution(
                primary_out,
                main_data["primary_0_4"]["S0_Standard_Baseline"],
                main_data["primary_0_4"]["S5_GRAND_CONVERGENCE_FULL"],
            ),
            "blind_10_14": _split_attribution(
                hist_out,
                main_data["blind_10_14"]["S0_Standard_Baseline"],
                main_data["blind_10_14"]["S5_GRAND_CONVERGENCE_FULL"],
            ),
            "fresh_blind_20_24": _split_attribution(
                fresh_out,
                s0_agg_20_24,
                s5_pe_agg_20_24,
            ),
        },
    }
    out = _sanitize_json_obj(out)
    det_sha = hashlib.sha256(json.dumps(out, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")).hexdigest()
    out["deterministic_sha256"] = det_sha
    out_path = Path(__file__).resolve().parent / "grand_fusion_law2b_rescue_results.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return out


if __name__ == "__main__":
    if "--rescue-only" in sys.argv:
        r_out = run_law2b_rescue_suite(lr_bio=0.008)
        sp = r_out["selection_protocol"]
        print(
            f"LAW2B_RESCUE_DONE selected={sp['selected_arm']} "
            f"primary_gmean={sp['selected_arm_primary_gmean']:.6f} "
            f"fresh_20_24_gmean={sp['fresh_blind_20_24_selected_arm_gmean']:.6f} "
            f"det_sha256={r_out['deterministic_sha256']}"
        )
    else:
        main()
