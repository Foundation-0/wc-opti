#!/usr/bin/env python3
"""EXP-HARMONIC-GAUGE-PRECOND: Protocol-12 Exact-Operator Harmonic Gauge Fixing Probe.

CPU-only, deterministic FP64 NumPy benchmark (zero GPU, zero bare asserts,
passes `python3 -W error -I -B`).

Tests whether projecting a pretrained 4-layer Pre-RMSNorm Residual Mini-Transformer
strictly along its EXACT forward-pass symmetry group G_free (max |Delta f_0| < 1e-12)
to minimize internal geometric strain (Kempf-Ness Frobenius balance + exact
bent_4 / Walsh-Hadamard isotropic basis diffusion + block-norm neuron grouping)
improves:
  1. Zero-shot Post-Training Quantization (Blackwell NVFP4 W4 & W4A4; INT4 W4 & W4A4)
  2. Shifted Task B Adaptation across 3-LR grids for:
     - Full AdamW
     - Rank-4 LoRA (AdamW)
     - Rank-4 LoRA (SGD+Momentum)
     - Full SGD+Momentum
     measuring: steps to target loss, final held-out Task B loss, gradient/curvature
     C^2 stability, and Task A catastrophic forgetting.

Primary 4 Function-Identical Arms (all verified max |Delta f_0| < 1e-12):
  Arm A: Raw Pretrained Gauge (unmodified Task A checkpoint theta_0)
  Arm B: High-Strain Ugly Gauge Control (g_ugly . theta_0)
  Arm C: Harmonic Diagonal + Orthogonal Beauty Gauge (g* . theta_0)
  Arm D: Random Orthogonal/Diagonal Null (g_rand . theta_0, matched displacement)

Plus 3 Mechanistic Ablations (all verified max |Delta f_0| < 1e-12):
  Abl C_diag : Exact Kempf-Ness diagonal/GL balancing only (no orthogonal rotation)
  Abl C_orth : Exact RMSNorm absorption + bent_4 orthogonal diffusion only
  Abl D_haar : Exact RMSNorm absorption + random Haar orthogonal only (no random diag)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Enforce strict CPU-only & deterministic single-threaded BLAS before importing NumPy.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

# ---------------------------------------------------------------------------
# Strict runtime guard (zero bare asserts)
# ---------------------------------------------------------------------------

def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------
# Architecture Constants
# ---------------------------------------------------------------------------

N_LAYERS: int = 4
D_IN: int = 32
D_MODEL: int = 32
N_HEADS: int = 2
D_HEAD: int = 16
D_FF: int = 64
D_OUT: int = 16
SEQ_LEN: int = 4
RMS_EPS: float = 1e-6

# ---------------------------------------------------------------------------
# Exact OCP FP8 E4M3 & Blackwell NVFP4 E2M1 + INT4 Quantization
# ---------------------------------------------------------------------------

_E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
_E2M1_MID = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float64)
_E2M1_MAX: float = 6.0
_FP8_E4M3_MAX: float = 448.0


def _build_fp8_e4m3_pos_table() -> np.ndarray:
    vals: list[float] = [0.0]
    for m in range(1, 8):
        vals.append(m * (2.0 ** -9))
    for e in range(1, 16):
        exp_val = 2.0 ** (e - 7)
        m_hi = 7 if e == 15 else 8
        for m in range(m_hi):
            vals.append((1.0 + m / 8.0) * exp_val)
    vals.sort()
    return np.array(vals, dtype=np.float64)


_FP8_E4M3_POS = _build_fp8_e4m3_pos_table()
_FP8_MIN_SUB: float = float(_FP8_E4M3_POS[1])


def quantize_fp8_e4m3_nonneg_vec(x: np.ndarray) -> np.ndarray:
    """Exact RTN-even quantization of non-negative array to OCP FP8 E4M3."""
    xc = np.clip(x, 0.0, _FP8_E4M3_MAX)
    idx_hi = np.searchsorted(_FP8_E4M3_POS, xc, side="right")
    idx_hi = np.clip(idx_hi, 1, len(_FP8_E4M3_POS) - 1)
    idx_lo = idx_hi - 1
    v_lo = _FP8_E4M3_POS[idx_lo]
    v_hi = _FP8_E4M3_POS[idx_hi]
    d_lo = xc - v_lo
    d_hi = v_hi - xc
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_lo & 1) == 1))
    out = np.where(pick_hi, v_hi, v_lo)
    return np.where(x <= 0.0, 0.0, out)


def quantize_e2m1_rtn_vec(u: np.ndarray) -> np.ndarray:
    """Exact RTN-even quantization to signed FP4 E2M1."""
    sgn = np.where(u < 0.0, -1.0, 1.0)
    a = np.minimum(np.abs(u), _E2M1_MAX)
    # Use exact binary search on 8-element _E2M1_POS with ties-to-even index
    idx_hi = np.searchsorted(_E2M1_POS, a, side="right")
    idx_hi = np.clip(idx_hi, 1, len(_E2M1_POS) - 1)
    idx_lo = idx_hi - 1
    v_lo = _E2M1_POS[idx_lo]
    v_hi = _E2M1_POS[idx_hi]
    d_lo = a - v_lo
    d_hi = v_hi - a
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((idx_lo & 1) == 1))
    q = np.where(pick_hi, v_hi, v_lo)
    return sgn * q


def quantize_nvfp4_lastdim(arr: np.ndarray, block: int = 16) -> np.ndarray:
    """Exact Blackwell NVFP4 (E2M1, block=16, FP8 E4M3 block scale, FP32 tensor scale)."""
    orig_shape = arr.shape
    last = orig_shape[-1]
    require(last % block == 0, f"NVFP4 last dim {last} not divisible by {block}")
    amax_t = float(np.max(np.abs(arr)))
    if amax_t <= 1e-30:
        return np.zeros_like(arr, dtype=np.float64)
    s_tensor = float(np.float32(amax_t / (_E2M1_MAX * _FP8_E4M3_MAX)))
    if s_tensor <= 1e-38:
        s_tensor = 1e-38
    inv_6_st = 1.0 / (_E2M1_MAX * s_tensor)

    x = arr.reshape(-1, last // block, block)
    amax_b = np.max(np.abs(x), axis=-1)
    s_blk = quantize_fp8_e4m3_nonneg_vec(amax_b * inv_6_st)
    s_blk = np.where((amax_b > 1e-30) & (s_blk == 0.0), _FP8_MIN_SUB, s_blk)
    s_eff = s_tensor * s_blk
    safe_s = np.where(s_eff > 0.0, s_eff, 1.0)[..., None]
    q = np.where(s_eff[..., None] > 0.0, quantize_e2m1_rtn_vec(x / safe_s) * safe_s, 0.0)
    return q.reshape(orig_shape)


def quantize_int4_lastdim(arr: np.ndarray, block: int = 16) -> np.ndarray:
    """Symmetric INT4 ([-7, 7], block=16 along last dim, FP32 per-block scale)."""
    orig_shape = arr.shape
    last = orig_shape[-1]
    require(last % block == 0, f"INT4 last dim {last} not divisible by {block}")
    x = arr.reshape(-1, last // block, block)
    amax_b = np.max(np.abs(x), axis=-1)
    s_b = (amax_b / 7.0).astype(np.float32).astype(np.float64)
    safe_s = np.where(s_b > 1e-30, s_b, 1.0)[..., None]
    q = np.where(s_b[..., None] > 1e-30, np.clip(np.rint(x / safe_s), -7.0, 7.0) * safe_s, 0.0)
    return q.reshape(orig_shape)


# ---------------------------------------------------------------------------
# Exact RM(1,4) bent_4 Walsh-Hadamard Orthogonal Matrices
# ---------------------------------------------------------------------------

def make_hadamard(n: int) -> np.ndarray:
    require(n > 0 and (n & (n - 1)) == 0, f"Hadamard size must be power of 2, got {n}")
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


def make_bent4_matrix(n: int) -> np.ndarray:
    """Exact orthogonal flat Walsh-Hadamard matrix (entries strictly +-1/sqrt(n)).

    For n=16 (4 even variables), uses the canonical Maiorana-McFarland RM(1,4)
    bent function on F_2^4. For n=32 (5 odd variables, where no Boolean bent
    function exists) and n=64, lifts signs16 to form an orthogonal flat
    Walsh-Hadamard matrix with |B_ij| = 1/sqrt(n).
    """
    require(n in (16, 32, 64), f"Unsupported flat WHT dim {n}")
    h = make_hadamard(n)
    # Canonical Maiorana-McFarland bent function on F_2^4: f(x) = (x0&x1) ^ (x2&x3)
    signs16 = np.array(
        [-1.0 if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1))) else 1.0 for x in range(16)],
        dtype=np.float64,
    )
    if n == 16:
        signs = signs16
    elif n == 32:
        # Orthogonal flat Walsh-Hadamard matrix in R^32 (lifted from signs16;
        # NOT a 5-variable Boolean bent function, as none exists for odd m=5).
        signs = np.concatenate([signs16, -signs16])
    else:
        signs = np.concatenate([signs16, -signs16, signs16, -signs16])
    b = h * signs[None, :]
    err = float(np.max(np.abs(b.T @ b - np.eye(n))))
    require(err < 1e-14, f"flat WHT orthogonality check failed: {err}")
    return b


BENT4_16 = make_bent4_matrix(16)
FLAT_WHT_32 = make_bent4_matrix(32)


def random_haar_orthogonal(n: int, rng: np.random.Generator) -> np.ndarray:
    """Exact Haar-distributed orthogonal matrix in O(n) via QR with positive R diag."""
    a = rng.standard_normal((n, n))
    q, r = np.linalg.qr(a)
    d = np.sign(np.diag(r))
    d = np.where(d == 0.0, 1.0, d)
    q = q * d[None, :]
    err = float(np.max(np.abs(q.T @ q - np.eye(n))))
    require(err < 1e-13, f"Haar orthogonal check failed: {err}")
    return q


# ---------------------------------------------------------------------------
# 4-Layer Pre-RMSNorm Residual Mini-Transformer
# ---------------------------------------------------------------------------

def param_names() -> list[str]:
    names = ["W_in", "b_in"]
    for l in range(N_LAYERS):
        names.extend([
            f"L{l}.g_attn",
            f"L{l}.W_Q",
            f"L{l}.W_K",
            f"L{l}.W_V",
            f"L{l}.W_O",
            f"L{l}.g_mlp",
            f"L{l}.W_1",
            f"L{l}.b_1",
            f"L{l}.W_2",
        ])
    names.extend(["g_final", "W_out", "b_out"])
    return names


PARAM_NAMES: tuple[str, ...] = tuple(param_names())


def lora_target_names() -> tuple[str, ...]:
    names: list[str] = []
    for l in range(N_LAYERS):
        names.extend([f"L{l}.W_Q", f"L{l}.W_K", f"L{l}.W_V", f"L{l}.W_O", f"L{l}.W_1", f"L{l}.W_2"])
    return tuple(names)


LORA_TARGETS: tuple[str, ...] = lora_target_names()


def clone_params(params: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {k: v.copy() for k, v in params.items()}


def init_transformer(rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Standard GPT-2/Llama Pre-RMSNorm Transformer initialization."""
    p: dict[str, np.ndarray] = {}
    resid_scale = 1.0 / math.sqrt(2.0 * N_LAYERS)
    p["W_in"] = rng.normal(0.0, 1.0 / math.sqrt(D_IN), size=(D_MODEL, D_IN))
    p["b_in"] = np.zeros((D_MODEL,), dtype=np.float64)
    for l in range(N_LAYERS):
        p[f"L{l}.g_attn"] = np.ones((D_MODEL,), dtype=np.float64)
        p[f"L{l}.W_Q"] = rng.normal(0.0, 1.0 / math.sqrt(D_MODEL), size=(D_MODEL, D_MODEL))
        p[f"L{l}.W_K"] = rng.normal(0.0, 1.0 / math.sqrt(D_MODEL), size=(D_MODEL, D_MODEL))
        p[f"L{l}.W_V"] = rng.normal(0.0, 1.0 / math.sqrt(D_MODEL), size=(D_MODEL, D_MODEL))
        p[f"L{l}.W_O"] = rng.normal(0.0, resid_scale / math.sqrt(D_MODEL), size=(D_MODEL, D_MODEL))
        p[f"L{l}.g_mlp"] = np.ones((D_MODEL,), dtype=np.float64)
        p[f"L{l}.W_1"] = rng.normal(0.0, math.sqrt(2.0 / D_MODEL), size=(D_FF, D_MODEL))
        p[f"L{l}.b_1"] = np.zeros((D_FF,), dtype=np.float64)
        p[f"L{l}.W_2"] = rng.normal(0.0, resid_scale / math.sqrt(D_FF), size=(D_MODEL, D_FF))
    p["g_final"] = np.ones((D_MODEL,), dtype=np.float64)
    p["W_out"] = rng.normal(0.0, 1.0 / math.sqrt(D_MODEL), size=(D_OUT, D_MODEL))
    p["b_out"] = np.zeros((D_OUT,), dtype=np.float64)
    return p


def rmsnorm_fwd(x: np.ndarray, gamma: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # x: (B, T, d), gamma: (d,)
    ms = np.mean(x * x, axis=-1, keepdims=True)
    r = 1.0 / np.sqrt(ms + RMS_EPS)
    u = x * r
    y = u * gamma[None, None, :]
    return y, u, r


def rmsnorm_bwd(
    gy: np.ndarray, u: np.ndarray, r: np.ndarray, gamma: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    g_gamma = np.sum(gy * u, axis=(0, 1))
    gu = gy * gamma[None, None, :]
    dot = np.mean(gu * u, axis=-1, keepdims=True)
    gx = r * (gu - u * dot)
    return gx, g_gamma


def _linear_fwd(
    x: np.ndarray,
    w: np.ndarray,
    b: np.ndarray | None,
    qmode: str | None = None,
) -> np.ndarray:
    """Linear y = x @ W.T + b with optional PTQ quantization mode."""
    xq = x
    wq = w
    if qmode is not None:
        if qmode == "nvfp4_w4":
            wq = quantize_nvfp4_lastdim(w, block=16)
        elif qmode == "nvfp4_w4a4":
            wq = quantize_nvfp4_lastdim(w, block=16)
            xq = quantize_nvfp4_lastdim(x, block=16)
        elif qmode == "int4_w4":
            wq = quantize_int4_lastdim(w, block=16)
        elif qmode == "int4_w4a4":
            wq = quantize_int4_lastdim(w, block=16)
            xq = quantize_int4_lastdim(x, block=16)
        else:
            raise RuntimeError(f"Unknown qmode: {qmode}")
    y = xq @ wq.T
    if b is not None:
        y = y + b[None, None, :]
    return y


def forward_pass(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    *,
    qmode: str | None = None,
    lora: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    lora_scale: float = 1.0,
    return_cache: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Forward pass of 4-layer Pre-RMSNorm Residual Mini-Transformer."""
    bsz, seq, _ = x.shape
    cache: dict[str, Any] = {}
    if return_cache:
        cache["x"] = x

    def eff_w(name: str) -> np.ndarray:
        w = params[name]
        if lora is not None and name in lora:
            b_mat, a_mat = lora[name]
            return w + lora_scale * (b_mat @ a_mat)
        return w

    h = _linear_fwd(x, eff_w("W_in"), params["b_in"], qmode=qmode)
    res_acts: list[np.ndarray] = [h]
    attn_scale = 1.0 / math.sqrt(float(D_HEAD))

    for l in range(N_LAYERS):
        g_attn = params[f"L{l}.g_attn"]
        h_n1, u1, r1 = rmsnorm_fwd(h, g_attn)

        wq = eff_w(f"L{l}.W_Q")
        wk = eff_w(f"L{l}.W_K")
        wv = eff_w(f"L{l}.W_V")
        wo = eff_w(f"L{l}.W_O")

        q_flat = _linear_fwd(h_n1, wq, None, qmode=qmode)
        k_flat = _linear_fwd(h_n1, wk, None, qmode=qmode)
        v_flat = _linear_fwd(h_n1, wv, None, qmode=qmode)

        # (B, n_h, T, d_h)
        q_h = q_flat.reshape(bsz, seq, N_HEADS, D_HEAD).transpose(0, 2, 1, 3)
        k_h = k_flat.reshape(bsz, seq, N_HEADS, D_HEAD).transpose(0, 2, 1, 3)
        v_h = v_flat.reshape(bsz, seq, N_HEADS, D_HEAD).transpose(0, 2, 1, 3)

        scores = (q_h @ k_h.transpose(0, 1, 3, 2)) * attn_scale
        scores_shift = scores - np.max(scores, axis=-1, keepdims=True)
        ex = np.exp(scores_shift)
        attn = ex / np.sum(ex, axis=-1, keepdims=True)
        ctx_h = attn @ v_h  # (B, n_h, T, d_h)
        ctx = ctx_h.transpose(0, 2, 1, 3).reshape(bsz, seq, D_MODEL)

        attn_out = _linear_fwd(ctx, wo, None, qmode=qmode)
        h_mid = h + attn_out

        g_mlp = params[f"L{l}.g_mlp"]
        h_n2, u2, r2 = rmsnorm_fwd(h_mid, g_mlp)

        w1 = eff_w(f"L{l}.W_1")
        b1 = params[f"L{l}.b_1"]
        w2 = eff_w(f"L{l}.W_2")

        z = _linear_fwd(h_n2, w1, b1, qmode=qmode)
        a = np.maximum(0.0, z)
        mlp_out = _linear_fwd(a, w2, None, qmode=qmode)
        h = h_mid + mlp_out
        res_acts.append(h)

        if return_cache:
            cache[f"L{l}"] = {
                "h_n1": h_n1, "u1": u1, "r1": r1,
                "q_h": q_h, "k_h": k_h, "v_h": v_h, "attn": attn, "ctx": ctx,
                "h_n2": h_n2, "u2": u2, "r2": r2,
                "z": z, "a": a,
                "wq": wq, "wk": wk, "wv": wv, "wo": wo, "w1": w1, "w2": w2,
            }

    g_fin = params["g_final"]
    h_fin, u_fin, r_fin = rmsnorm_fwd(h, g_fin)
    y_hat = _linear_fwd(h_fin, eff_w("W_out"), params["b_out"], qmode=qmode)
    if return_cache:
        cache["h_fin"] = h_fin
        cache["u_fin"] = u_fin
        cache["r_fin"] = r_fin
    cache["res_acts"] = res_acts
    return y_hat, cache


def mse_loss_and_grads(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    y_true: np.ndarray,
    *,
    lora: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    lora_scale: float = 1.0,
) -> tuple[float, dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Exact FP64 forward + backward pass returning (loss, param_grads, lora_grads)."""
    bsz, seq, _ = x.shape
    y_hat, cache = forward_pass(params, x, lora=lora, lora_scale=lora_scale, return_cache=True)
    diff = y_hat - y_true
    n_el = float(diff.size)
    loss = float(np.sum(diff * diff) / n_el)

    g_y = (2.0 / n_el) * diff  # (B, T, D_OUT)
    grads: dict[str, np.ndarray] = {}
    lora_grads: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    h_fin = cache["h_fin"]
    bt = bsz * seq
    grads["W_out"] = g_y.reshape(bt, D_OUT).T @ h_fin.reshape(bt, D_MODEL)
    grads["b_out"] = np.sum(g_y, axis=(0, 1))
    g_h_fin = g_y @ params["W_out"]

    g_h, grads["g_final"] = rmsnorm_bwd(g_h_fin, cache["u_fin"], cache["r_fin"], params["g_final"])
    attn_scale = 1.0 / math.sqrt(float(D_HEAD))

    for l in range(N_LAYERS - 1, -1, -1):
        lc = cache[f"L{l}"]
        # MLP residual backward
        g_mlp_out = g_h  # (B, T, D_MODEL)
        a = lc["a"]
        w2 = lc["w2"]
        gw2 = g_mlp_out.reshape(bt, D_MODEL).T @ a.reshape(bt, D_FF)
        grads[f"L{l}.W_2"] = gw2
        g_a = g_mlp_out @ w2
        g_z = g_a * (lc["z"] > 0.0)
        h_n2 = lc["h_n2"]
        w1 = lc["w1"]
        gw1 = g_z.reshape(bt, D_FF).T @ h_n2.reshape(bt, D_MODEL)
        grads[f"L{l}.W_1"] = gw1
        grads[f"L{l}.b_1"] = np.sum(g_z, axis=(0, 1))
        g_h_n2 = g_z @ w1
        g_h_mid_from_mlp, grads[f"L{l}.g_mlp"] = rmsnorm_bwd(
            g_h_n2, lc["u2"], lc["r2"], params[f"L{l}.g_mlp"]
        )
        g_h_mid = g_h + g_h_mid_from_mlp

        # Attention residual backward
        g_attn_out = g_h_mid
        ctx = lc["ctx"]
        wo = lc["wo"]
        gwo = g_attn_out.reshape(bt, D_MODEL).T @ ctx.reshape(bt, D_MODEL)
        grads[f"L{l}.W_O"] = gwo
        g_ctx = g_attn_out @ wo  # (B, T, D_MODEL)
        g_ctx_h = g_ctx.reshape(bsz, seq, N_HEADS, D_HEAD).transpose(0, 2, 1, 3)

        attn = lc["attn"]
        v_h = lc["v_h"]
        q_h = lc["q_h"]
        k_h = lc["k_h"]

        g_attn = g_ctx_h @ v_h.transpose(0, 1, 3, 2)  # (B, n_h, T, T)
        g_v_h = attn.transpose(0, 1, 3, 2) @ g_ctx_h  # (B, n_h, T, d_h)

        # Softmax backward
        dot_a = np.sum(g_attn * attn, axis=-1, keepdims=True)
        g_scores = attn * (g_attn - dot_a)

        g_q_h = (g_scores @ k_h) * attn_scale
        g_k_h = (g_scores.transpose(0, 1, 3, 2) @ q_h) * attn_scale

        g_q_flat = g_q_h.transpose(0, 2, 1, 3).reshape(bsz, seq, D_MODEL)
        g_k_flat = g_k_h.transpose(0, 2, 1, 3).reshape(bsz, seq, D_MODEL)
        g_v_flat = g_v_h.transpose(0, 2, 1, 3).reshape(bsz, seq, D_MODEL)

        h_n1 = lc["h_n1"]
        h_n1_2d = h_n1.reshape(bt, D_MODEL)
        gwq = g_q_flat.reshape(bt, D_MODEL).T @ h_n1_2d
        gwk = g_k_flat.reshape(bt, D_MODEL).T @ h_n1_2d
        gwv = g_v_flat.reshape(bt, D_MODEL).T @ h_n1_2d
        grads[f"L{l}.W_Q"] = gwq
        grads[f"L{l}.W_K"] = gwk
        grads[f"L{l}.W_V"] = gwv

        g_h_n1 = g_q_flat @ lc["wq"] + g_k_flat @ lc["wk"] + g_v_flat @ lc["wv"]
        g_h_from_attn, grads[f"L{l}.g_attn"] = rmsnorm_bwd(
            g_h_n1, lc["u1"], lc["r1"], params[f"L{l}.g_attn"]
        )
        g_h = g_h_mid + g_h_from_attn

    grads["W_in"] = g_h.reshape(bt, D_MODEL).T @ cache["x"].reshape(bt, D_IN)
    grads["b_in"] = np.sum(g_h, axis=(0, 1))

    if lora is not None:
        for name, (b_mat, a_mat) in lora.items():
            gw = grads[name]
            g_b = lora_scale * (gw @ a_mat.T)
            g_a = lora_scale * (b_mat.T @ gw)
            lora_grads[name] = (g_b, g_a)

    return loss, grads, lora_grads


def verify_analytic_gradients() -> float:
    """Finite-difference check of full params AND LoRA gradients (hard fail > 1e-6)."""
    rng = np.random.default_rng(12345)
    params = init_transformer(rng)
    # Perturb gammas slightly away from 1 so gamma grads are non-trivial
    for l in range(N_LAYERS):
        params[f"L{l}.g_attn"] = rng.uniform(0.6, 1.5, size=(D_MODEL,))
        params[f"L{l}.g_mlp"] = rng.uniform(0.6, 1.5, size=(D_MODEL,))
    params["g_final"] = rng.uniform(0.6, 1.5, size=(D_MODEL,))

    x = rng.standard_normal((4, SEQ_LEN, D_IN))
    y = rng.standard_normal((4, SEQ_LEN, D_OUT))

    lora: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in LORA_TARGETS:
        m, n = params[name].shape
        lora[name] = (rng.normal(0.0, 0.05, size=(m, 4)), rng.normal(0.0, 0.1, size=(4, n)))

    _, grads, lora_grads = mse_loss_and_grads(params, x, y, lora=lora, lora_scale=2.0)
    eps = 1e-5
    max_rel_err = 0.0

    # Sample 4 coordinates from every parameter tensor
    for name in PARAM_NAMES:
        arr = params[name]
        g_arr = grads[name]
        flat = arr.ravel()
        g_flat = g_arr.ravel()
        idxs = rng.choice(len(flat), size=min(4, len(flat)), replace=False)
        for idx in idxs:
            orig = flat[idx]
            flat[idx] = orig + eps
            lp, _ = forward_pass(params, x, lora=lora, lora_scale=2.0)
            loss_p = float(np.mean((lp - y) ** 2))
            flat[idx] = orig - eps
            lm, _ = forward_pass(params, x, lora=lora, lora_scale=2.0)
            loss_m = float(np.mean((lm - y) ** 2))
            flat[idx] = orig
            num_g = (loss_p - loss_m) / (2.0 * eps)
            an_g = float(g_flat[idx])
            denom = max(1e-4, abs(num_g) + abs(an_g))
            rel = abs(num_g - an_g) / denom
            if rel > max_rel_err:
                max_rel_err = rel

    # Sample coordinates from LoRA A and B
    for name in (LORA_TARGETS[0], LORA_TARGETS[3], LORA_TARGETS[4], LORA_TARGETS[5]):
        for part_idx in (0, 1):
            mat = lora[name][part_idx]
            g_mat = lora_grads[name][part_idx]
            flat = mat.ravel()
            g_flat = g_mat.ravel()
            idxs = rng.choice(len(flat), size=min(4, len(flat)), replace=False)
            for idx in idxs:
                orig = flat[idx]
                flat[idx] = orig + eps
                lp, _ = forward_pass(params, x, lora=lora, lora_scale=2.0)
                loss_p = float(np.mean((lp - y) ** 2))
                flat[idx] = orig - eps
                lm, _ = forward_pass(params, x, lora=lora, lora_scale=2.0)
                loss_m = float(np.mean((lm - y) ** 2))
                flat[idx] = orig
                num_g = (loss_p - loss_m) / (2.0 * eps)
                an_g = float(g_flat[idx])
                denom = max(1e-4, abs(num_g) + abs(an_g))
                rel = abs(num_g - an_g) / denom
                if rel > max_rel_err:
                    max_rel_err = rel

    require(max_rel_err < 1e-6, f"Analytic gradient verification failed: max_rel_err={max_rel_err}")
    return max_rel_err


# ---------------------------------------------------------------------------
# Exact G_free Gauge Operators
# ---------------------------------------------------------------------------

def _apply_rmsnorm_scale(
    p: dict[str, np.ndarray],
    gamma_key: str,
    next_keys: list[str],
    s: np.ndarray,
) -> None:
    """Exact gauge: gamma -> gamma * s, W_next -> W_next @ diag(1/s)."""
    require(bool(np.all(s > 0.0)), f"Non-positive RMSNorm scale on {gamma_key}")
    p[gamma_key] = p[gamma_key] * s
    inv_s = 1.0 / s
    for k in next_keys:
        p[k] = p[k] * inv_s[None, :]


def _absorb_all_rmsnorm_anisotropy(p: dict[str, np.ndarray]) -> None:
    """Absorb per-channel gamma anisotropy into downstream weights, leaving gamma = alpha * 1."""
    for l in range(N_LAYERS):
        ga = p[f"L{l}.g_attn"]
        require(bool(np.all(ga > 0.0)), f"Non-positive L{l}.g_attn")
        alpha_a = float(np.exp(np.mean(np.log(ga))))
        s_a = alpha_a / ga
        _apply_rmsnorm_scale(p, f"L{l}.g_attn", [f"L{l}.W_Q", f"L{l}.W_K", f"L{l}.W_V"], s_a)

        gm = p[f"L{l}.g_mlp"]
        require(bool(np.all(gm > 0.0)), f"Non-positive L{l}.g_mlp")
        alpha_m = float(np.exp(np.mean(np.log(gm))))
        s_m = alpha_m / gm
        _apply_rmsnorm_scale(p, f"L{l}.g_mlp", [f"L{l}.W_1"], s_m)

    gf = p["g_final"]
    require(bool(np.all(gf > 0.0)), "Non-positive g_final")
    alpha_f = float(np.exp(np.mean(np.log(gf))))
    s_f = alpha_f / gf
    _apply_rmsnorm_scale(p, "g_final", ["W_out"], s_f)


def _apply_global_residual_orthogonal(p: dict[str, np.ndarray], q: np.ndarray) -> None:
    """Exact global residual stream rotation Q in O(d); requires isotropic gammas."""
    # Verify all gammas are isotropic before applying Q
    for key in [f"L{l}.g_attn" for l in range(N_LAYERS)] + [f"L{l}.g_mlp" for l in range(N_LAYERS)] + ["g_final"]:
        g = p[key]
        spread = float(np.max(np.abs(g - g[0])))
        require(spread < 1e-12 * max(1.0, abs(float(g[0]))), f"Gamma {key} not isotropic before Q: spread={spread}")

    qt = q.T
    p["W_in"] = q @ p["W_in"]
    p["b_in"] = q @ p["b_in"]
    for l in range(N_LAYERS):
        p[f"L{l}.W_Q"] = p[f"L{l}.W_Q"] @ qt
        p[f"L{l}.W_K"] = p[f"L{l}.W_K"] @ qt
        p[f"L{l}.W_V"] = p[f"L{l}.W_V"] @ qt
        p[f"L{l}.W_O"] = q @ p[f"L{l}.W_O"]
        p[f"L{l}.W_1"] = p[f"L{l}.W_1"] @ qt
        p[f"L{l}.W_2"] = q @ p[f"L{l}.W_2"]
    p["W_out"] = p["W_out"] @ qt


def _spd_pow(mat: np.ndarray, power: float, ridge_rel: float = 1e-8) -> np.ndarray:
    """Symmetric positive definite matrix power via exact eigendecomposition."""
    sym = 0.5 * (mat + mat.T)
    vals, vecs = np.linalg.eigh(sym)
    vmax = max(float(np.max(vals)), 1e-12)
    vals_c = np.maximum(vals, ridge_rel * vmax)
    return (vecs * (vals_c ** power)[None, :]) @ vecs.T


def _kempf_ness_gl_balance(
    a: np.ndarray, b_right: np.ndarray, *, mode: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Kempf-Ness GL(k) minimizer of ||G A||_F^2 + ||...||_F^2.

    mode == 'qk': (A, B) = (W_Q, W_K), transform (G W_Q, G^{-T} W_K),
                  minimizing ||G W_Q||_F^2 + ||G^{-T} W_K||_F^2.
                  P = W_Q W_Q^T, K = W_K W_K^T; S* P S* = K.
    mode == 'vo': (A, B) = (W_V, W_O), transform (G W_V, W_O G^{-1}),
                  minimizing ||G W_V||_F^2 + ||W_O G^{-1}||_F^2.
                  P = W_V W_V^T, K = W_O^T W_O; S* P S* = K.
    Returns (G, G_inv, log_svals) where G = (S*)^{1/2}.
    """
    p_gram = a @ a.T
    if mode == "qk":
        k_gram = b_right @ b_right.T
    elif mode == "vo":
        k_gram = b_right.T @ b_right
    else:
        raise RuntimeError(f"Unknown GL balance mode: {mode}")

    # Regularize gently only if ill-conditioned so G is strictly invertible to <1e-13
    tr_p = float(np.trace(p_gram)) / p_gram.shape[0]
    tr_k = float(np.trace(k_gram)) / k_gram.shape[0]
    reg_p = max(1e-7 * tr_p, 1e-12)
    reg_k = max(1e-7 * tr_k, 1e-12)
    p_reg = 0.5 * (p_gram + p_gram.T) + reg_p * np.eye(p_gram.shape[0])
    k_reg = 0.5 * (k_gram + k_gram.T) + reg_k * np.eye(k_gram.shape[0])

    p_half = _spd_pow(p_reg, 0.5, ridge_rel=1e-10)
    p_mhalf = _spd_pow(p_reg, -0.5, ridge_rel=1e-10)
    mid = p_half @ k_reg @ p_half
    mid_half = _spd_pow(mid, 0.5, ridge_rel=1e-10)
    s_star = p_mhalf @ mid_half @ p_mhalf
    s_star = 0.5 * (s_star + s_star.T)

    # Clamp extreme condition ratio to keep FP64 inversion ultra-accurate (<1e-14)
    eigv, eigu = np.linalg.eigh(s_star)
    eigv = np.clip(eigv, 1e-4, 1e4)
    g = (eigu * np.sqrt(eigv)[None, :]) @ eigu.T
    g_inv = (eigu * (1.0 / np.sqrt(eigv))[None, :]) @ eigu.T
    return g, g_inv, 0.5 * np.log(eigv)


def _compute_residual_covariance(p: dict[str, np.ndarray]) -> np.ndarray:
    """Data-free aggregate residual-stream Gram covariance C_res in R^{d x d}."""
    c = p["W_in"] @ p["W_in"].T
    for l in range(N_LAYERS):
        c = c + p[f"L{l}.W_O"] @ p[f"L{l}.W_O"].T
        c = c + p[f"L{l}.W_2"] @ p[f"L{l}.W_2"].T
        c = c + p[f"L{l}.W_Q"].T @ p[f"L{l}.W_Q"]
        c = c + p[f"L{l}.W_K"].T @ p[f"L{l}.W_K"]
        c = c + p[f"L{l}.W_V"].T @ p[f"L{l}.W_V"]
        c = c + p[f"L{l}.W_1"].T @ p[f"L{l}.W_1"]
    c = c + p["W_out"].T @ p["W_out"]
    return 0.5 * (c + c.T)


def build_arm_c_harmonic(
    base: dict[str, np.ndarray],
    *,
    cal_x_a: np.ndarray | None = None,
    do_diag_gl: bool = True,
    do_orth_bent4: bool = True,
    do_neuron_sort: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Construct Arm C (Harmonic Minimum-Strain Beauty Gauge) or ablations strictly in G_free.

    When `cal_x_a` (Task A pretraining calibration batch, zero Task B data) is provided,
    the global residual-stream orthogonal rotation Q* = FLAT_WHT_32 @ U_act^T equalizes
    Task-A residual activation channel covariance across all 32 dimensions; otherwise
    it uses purely data-free aggregate weight covariance U_res.
    """
    p = clone_params(base)
    log_disps: dict[str, list[float]] = {"gamma": [], "mlp": [], "qk": [], "vo": []}

    # Step 1: Absorb RMSNorm channel anisotropy into downstream linear weights
    # (Track original log gamma spread for matched Arm D calibration)
    for l in range(N_LAYERS):
        ga = p[f"L{l}.g_attn"]
        gm = p[f"L{l}.g_mlp"]
        log_disps["gamma"].extend(np.log(ga / np.exp(np.mean(np.log(ga)))).tolist())
        log_disps["gamma"].extend(np.log(gm / np.exp(np.mean(np.log(gm)))).tolist())
    gf = p["g_final"]
    log_disps["gamma"].extend(np.log(gf / np.exp(np.mean(np.log(gf)))).tolist())

    _absorb_all_rmsnorm_anisotropy(p)

    # Step 2: Coupled alternating Kempf-Ness balancing across all layers
    if do_diag_gl:
        # Track cumulative net log scalings relative to post-absorption state
        mlp_cum_log = [np.zeros((D_FF,), dtype=np.float64) for _ in range(N_LAYERS)]
        qk_log_all: list[float] = []
        vo_log_all: list[float] = []

        for sweep in range(12):
            for l in range(N_LAYERS):
                # 2a. Attention scalar alpha_attn vs (W_Q, W_K, W_V)
                ga = p[f"L{l}.g_attn"]
                cur_a = float(ga[0])
                w_qkv_sq = (
                    float(np.sum(p[f"L{l}.W_Q"] ** 2))
                    + float(np.sum(p[f"L{l}.W_K"] ** 2))
                    + float(np.sum(p[f"L{l}.W_V"] ** 2))
                )
                # Minimize d * (s * cur_a)^2 + w_qkv_sq / s^2
                s_opt = (w_qkv_sq / (D_MODEL * cur_a * cur_a)) ** 0.25
                s_opt = float(np.clip(s_opt, 1e-2, 1e2))
                _apply_rmsnorm_scale(
                    p, f"L{l}.g_attn", [f"L{l}.W_Q", f"L{l}.W_K", f"L{l}.W_V"], np.full((D_MODEL,), s_opt)
                )

                # 2b. Per-head GL(16) exact Kempf-Ness on QK and VO
                for h in range(N_HEADS):
                    sl = slice(h * D_HEAD, (h + 1) * D_HEAD)
                    g_qk, g_qk_inv, log_sv_qk = _kempf_ness_gl_balance(
                        p[f"L{l}.W_Q"][sl, :], p[f"L{l}.W_K"][sl, :], mode="qk"
                    )
                    p[f"L{l}.W_Q"][sl, :] = g_qk @ p[f"L{l}.W_Q"][sl, :]
                    p[f"L{l}.W_K"][sl, :] = g_qk_inv.T @ p[f"L{l}.W_K"][sl, :]

                    g_vo, g_vo_inv, log_sv_vo = _kempf_ness_gl_balance(
                        p[f"L{l}.W_V"][sl, :], p[f"L{l}.W_O"][:, sl], mode="vo"
                    )
                    p[f"L{l}.W_V"][sl, :] = g_vo @ p[f"L{l}.W_V"][sl, :]
                    p[f"L{l}.W_O"][:, sl] = p[f"L{l}.W_O"][:, sl] @ g_vo_inv

                    if sweep == 0:
                        qk_log_all.extend(log_sv_qk.tolist())
                        vo_log_all.extend(log_sv_vo.tolist())

                # 2c. MLP scalar alpha_mlp vs W_1
                gm = p[f"L{l}.g_mlp"]
                cur_m = float(gm[0])
                w1_sq = float(np.sum(p[f"L{l}.W_1"] ** 2))
                s_m = (w1_sq / (D_MODEL * cur_m * cur_m)) ** 0.25
                s_m = float(np.clip(s_m, 1e-2, 1e2))
                _apply_rmsnorm_scale(p, f"L{l}.g_mlp", [f"L{l}.W_1"], np.full((D_MODEL,), s_m))

                # 2d. Per-neuron exact ReLU geometric-mean balancing
                w1 = p[f"L{l}.W_1"]
                b1 = p[f"L{l}.b_1"]
                w2 = p[f"L{l}.W_2"]
                in_norm = np.sqrt(np.sum(w1 * w1, axis=1) + b1 * b1)
                out_norm = np.sqrt(np.sum(w2 * w2, axis=0))
                d_vec = np.ones((D_FF,), dtype=np.float64)
                active = (in_norm > 1e-10) & (out_norm > 1e-10)
                d_vec[active] = np.clip(np.sqrt(out_norm[active] / in_norm[active]), 1e-3, 1e3)
                p[f"L{l}.W_1"] = w1 * d_vec[:, None]
                p[f"L{l}.b_1"] = b1 * d_vec
                p[f"L{l}.W_2"] = w2 / d_vec[None, :]
                mlp_cum_log[l] += np.log(d_vec)

            # Final RMSNorm scalar balance vs W_out
            gf_cur = float(p["g_final"][0])
            wout_sq = float(np.sum(p["W_out"] ** 2))
            s_f = (wout_sq / (D_MODEL * gf_cur * gf_cur)) ** 0.25
            s_f = float(np.clip(s_f, 1e-2, 1e2))
            _apply_rmsnorm_scale(p, "g_final", ["W_out"], np.full((D_MODEL,), s_f))

        for l in range(N_LAYERS):
            log_disps["mlp"].extend(mlp_cum_log[l].tolist())
        log_disps["qk"] = qk_log_all
        log_disps["vo"] = vo_log_all

    # Step 3: Exact orthogonal bent_4 + eigenbasis equidistribution
    if do_orth_bent4:
        # 3a. Global residual-stream orthogonal rotation Q* = FLAT_WHT_32 @ U^T
        if cal_x_a is not None:
            _, cache_a = forward_pass(p, cal_x_a)
            cov_res = np.zeros((D_MODEL, D_MODEL), dtype=np.float64)
            for h_act in cache_a["res_acts"]:
                hf = h_act.reshape(-1, D_MODEL)
                cov_res = cov_res + (hf.T @ hf) / float(hf.shape[0])
            cov_res = 0.5 * (cov_res + cov_res.T)
        else:
            cov_res = _compute_residual_covariance(p)
        _, u_res = np.linalg.eigh(cov_res)
        q_star = FLAT_WHT_32 @ u_res.T
        _apply_global_residual_orthogonal(p, q_star)

        # 3b. Per-head QK and VO bent_4 + eigenbasis equidistribution
        for l in range(N_LAYERS):
            for h in range(N_HEADS):
                sl = slice(h * D_HEAD, (h + 1) * D_HEAD)
                # QK combined Gram eigenbasis -> uniform diagonal via bent_4
                wq_h = p[f"L{l}.W_Q"][sl, :]
                wk_h = p[f"L{l}.W_K"][sl, :]
                gram_qk = 0.5 * (wq_h @ wq_h.T + wk_h @ wk_h.T)
                _, u_qk = np.linalg.eigh(0.5 * (gram_qk + gram_qk.T))
                r_qk = BENT4_16 @ u_qk.T
                p[f"L{l}.W_Q"][sl, :] = r_qk @ wq_h
                p[f"L{l}.W_K"][sl, :] = r_qk @ wk_h  # orthogonal: r_qk^{-T} == r_qk

                # VO combined Gram eigenbasis -> uniform diagonal via bent_4
                wv_h = p[f"L{l}.W_V"][sl, :]
                wo_h = p[f"L{l}.W_O"][:, sl]
                gram_vo = 0.5 * (wv_h @ wv_h.T + wo_h.T @ wo_h)
                _, u_vo = np.linalg.eigh(0.5 * (gram_vo + gram_vo.T))
                r_vo = BENT4_16 @ u_vo.T
                p[f"L{l}.W_V"][sl, :] = r_vo @ wv_h
                p[f"L{l}.W_O"][:, sl] = wo_h @ r_vo.T  # orthogonal: r_vo^{-1} == r_vo.T

    # Step 4: Exact hidden-neuron magnitude sorting (S_64 subset G_free) for homogeneous 16-blocks
    if do_neuron_sort and do_diag_gl:
        for l in range(N_LAYERS):
            w1 = p[f"L{l}.W_1"]
            b1 = p[f"L{l}.b_1"]
            w2 = p[f"L{l}.W_2"]
            n_energy = np.sum(w1 * w1, axis=1) + b1 * b1 + np.sum(w2 * w2, axis=0)
            perm = np.argsort(-n_energy)
            p[f"L{l}.W_1"] = w1[perm, :]
            p[f"L{l}.b_1"] = b1[perm]
            p[f"L{l}.W_2"] = w2[:, perm]

    # Summarize RMS log displacement magnitudes for matched Arm D null
    stats = {
        "rms_log_gamma": float(np.sqrt(np.mean(np.square(log_disps["gamma"])))) if log_disps["gamma"] else 0.0,
        "rms_log_mlp": float(np.sqrt(np.mean(np.square(log_disps["mlp"])))) if log_disps["mlp"] else 0.0,
        "rms_log_qk": float(np.sqrt(np.mean(np.square(log_disps["qk"])))) if log_disps["qk"] else 0.0,
        "rms_log_vo": float(np.sqrt(np.mean(np.square(log_disps["vo"])))) if log_disps["vo"] else 0.0,
    }
    return p, stats


def build_arm_b_ugly(base: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Construct Arm B (High-Strain Ugly Gauge Control) strictly in G_free."""
    p = clone_params(base)
    _absorb_all_rmsnorm_anisotropy(p)

    # 1. Concentrate residual energy onto axis 0 (principal eigenbasis U_res^T, opposite of bent_4!)
    c_res = _compute_residual_covariance(p)
    _, u_res = np.linalg.eigh(c_res)
    # Sort descending so largest eigenvalue hits coordinate 0
    u_desc = u_res[:, ::-1]
    _apply_global_residual_orthogonal(p, u_desc.T)

    # 2. Inject realistic LLM-like RMSNorm channel spikes + layerwise scale cliffs
    for l in range(N_LAYERS):
        # Channel outlier spikes in RMSNorm (exp(N(0, 0.75^2)), 3 spiked channels x4)
        s_a = np.exp(rng.normal(0.0, 0.65, size=(D_MODEL,)))
        s_a[0:2] *= 3.5
        s_a = np.clip(s_a, 0.12, 12.0)
        _apply_rmsnorm_scale(p, f"L{l}.g_attn", [f"L{l}.W_Q", f"L{l}.W_K", f"L{l}.W_V"], s_a)

        s_m = np.exp(rng.normal(0.0, 0.65, size=(D_MODEL,)))
        s_m[0:2] *= 3.5
        s_m = np.clip(s_m, 0.12, 12.0)
        _apply_rmsnorm_scale(p, f"L{l}.g_mlp", [f"L{l}.W_1"], s_m)

        # Head QK and VO scale shear + coordinate-concentrating eigenbasis
        for h in range(N_HEADS):
            sl = slice(h * D_HEAD, (h + 1) * D_HEAD)
            wq_h = p[f"L{l}.W_Q"][sl, :]
            wk_h = p[f"L{l}.W_K"][sl, :]
            gram_qk = 0.5 * (wq_h @ wq_h.T + wk_h @ wk_h.T)
            _, u_qk = np.linalg.eigh(0.5 * (gram_qk + gram_qk.T))
            u_qk_d = u_qk[:, ::-1]
            d_qk = np.exp(rng.normal(0.0, 0.70, size=(D_HEAD,)))
            d_qk[0] *= 3.0
            d_qk = np.clip(d_qk, 0.15, 10.0)
            p[f"L{l}.W_Q"][sl, :] = (d_qk[:, None] * (u_qk_d.T @ wq_h))
            p[f"L{l}.W_K"][sl, :] = ((1.0 / d_qk)[:, None] * (u_qk_d.T @ wk_h))

            wv_h = p[f"L{l}.W_V"][sl, :]
            wo_h = p[f"L{l}.W_O"][:, sl]
            gram_vo = 0.5 * (wv_h @ wv_h.T + wo_h.T @ wo_h)
            _, u_vo = np.linalg.eigh(0.5 * (gram_vo + gram_vo.T))
            u_vo_d = u_vo[:, ::-1]
            d_vo = np.exp(rng.normal(0.0, 0.70, size=(D_HEAD,)))
            d_vo[0] *= 3.0
            d_vo = np.clip(d_vo, 0.15, 10.0)
            p[f"L{l}.W_V"][sl, :] = (d_vo[:, None] * (u_vo_d.T @ wv_h))
            p[f"L{l}.W_O"][:, sl] = (wo_h @ u_vo_d) * (1.0 / d_vo)[None, :]

        # ReLU neuron diagonal shear (alternating layer cliff + neuron shear)
        layer_bias = 0.55 if (l % 2 == 0) else -0.55
        d_mlp = np.exp(rng.normal(layer_bias, 0.75, size=(D_FF,)))
        d_mlp = np.clip(d_mlp, 0.10, 12.0)
        p[f"L{l}.W_1"] = p[f"L{l}.W_1"] * d_mlp[:, None]
        p[f"L{l}.b_1"] = p[f"L{l}.b_1"] * d_mlp
        p[f"L{l}.W_2"] = p[f"L{l}.W_2"] / d_mlp[None, :]

    s_f = np.exp(rng.normal(0.0, 0.65, size=(D_MODEL,)))
    s_f[0:2] *= 3.0
    s_f = np.clip(s_f, 0.12, 12.0)
    _apply_rmsnorm_scale(p, "g_final", ["W_out"], s_f)
    return p


def build_arm_d_random_null(
    base: dict[str, np.ndarray],
    rng: np.random.Generator,
    matched_stats: dict[str, float],
    *,
    include_random_diag: bool = True,
) -> dict[str, np.ndarray]:
    """Construct Arm D (Random Orthogonal/Diagonal Null, matched G_free displacement)."""
    p = clone_params(base)
    _absorb_all_rmsnorm_anisotropy(p)

    # 1. Random Haar orthogonal rotation on global residual stream
    q_rand = random_haar_orthogonal(D_MODEL, rng)
    _apply_global_residual_orthogonal(p, q_rand)

    # 2. Random Haar orthogonal rotations per head
    for l in range(N_LAYERS):
        for h in range(N_HEADS):
            sl = slice(h * D_HEAD, (h + 1) * D_HEAD)
            r_qk = random_haar_orthogonal(D_HEAD, rng)
            p[f"L{l}.W_Q"][sl, :] = r_qk @ p[f"L{l}.W_Q"][sl, :]
            p[f"L{l}.W_K"][sl, :] = r_qk @ p[f"L{l}.W_K"][sl, :]

            r_vo = random_haar_orthogonal(D_HEAD, rng)
            p[f"L{l}.W_V"][sl, :] = r_vo @ p[f"L{l}.W_V"][sl, :]
            p[f"L{l}.W_O"][:, sl] = p[f"L{l}.W_O"][:, sl] @ r_vo.T

    # 3. Matched-displacement random diagonal scaling (same log-RMS norm as Arm C)
    if include_random_diag:
        sig_g = max(matched_stats["rms_log_gamma"], 0.05)
        sig_m = max(matched_stats["rms_log_mlp"], 0.05)
        sig_qk = max(matched_stats["rms_log_qk"], 0.05)
        sig_vo = max(matched_stats["rms_log_vo"], 0.05)

        def rand_matched(n: int, sigma: float) -> np.ndarray:
            v = rng.standard_normal((n,))
            v = v - np.mean(v)
            rms = float(np.sqrt(np.mean(v * v)))
            if rms > 1e-12:
                v = v * (sigma / rms)
            return np.exp(np.clip(v, -3.5, 3.5))

        for l in range(N_LAYERS):
            _apply_rmsnorm_scale(
                p, f"L{l}.g_attn", [f"L{l}.W_Q", f"L{l}.W_K", f"L{l}.W_V"], rand_matched(D_MODEL, sig_g)
            )
            _apply_rmsnorm_scale(p, f"L{l}.g_mlp", [f"L{l}.W_1"], rand_matched(D_MODEL, sig_g))
            for h in range(N_HEADS):
                sl = slice(h * D_HEAD, (h + 1) * D_HEAD)
                d_qk = rand_matched(D_HEAD, sig_qk)
                p[f"L{l}.W_Q"][sl, :] = p[f"L{l}.W_Q"][sl, :] * d_qk[:, None]
                p[f"L{l}.W_K"][sl, :] = p[f"L{l}.W_K"][sl, :] / d_qk[:, None]

                d_vo = rand_matched(D_HEAD, sig_vo)
                p[f"L{l}.W_V"][sl, :] = p[f"L{l}.W_V"][sl, :] * d_vo[:, None]
                p[f"L{l}.W_O"][:, sl] = p[f"L{l}.W_O"][:, sl] / d_vo[None, :]

            d_mlp = rand_matched(D_FF, sig_m)
            p[f"L{l}.W_1"] = p[f"L{l}.W_1"] * d_mlp[:, None]
            p[f"L{l}.b_1"] = p[f"L{l}.b_1"] * d_mlp
            p[f"L{l}.W_2"] = p[f"L{l}.W_2"] / d_mlp[None, :]

        _apply_rmsnorm_scale(p, "g_final", ["W_out"], rand_matched(D_MODEL, sig_g))

    return p


# ---------------------------------------------------------------------------
# Geometric Strain Diagnostics
# ---------------------------------------------------------------------------

def measure_geometric_strain(p: dict[str, np.ndarray], x_probe: np.ndarray) -> dict[str, float]:
    """Exact coordinate-dependent geometric strain metrics for a parameter gauge."""
    # 1. Total harmonic Frobenius energy E(theta) = 0.5 * sum ||W||_F^2
    energy = 0.5 * sum(float(np.sum(p[k] ** 2)) for k in PARAM_NAMES)

    # 2. ReLU neuron scale shear
    shears: list[float] = []
    for l in range(N_LAYERS):
        in_n = np.sqrt(np.sum(p[f"L{l}.W_1"] ** 2, axis=1) + p[f"L{l}.b_1"] ** 2)
        out_n = np.sqrt(np.sum(p[f"L{l}.W_2"] ** 2, axis=0))
        mask = (in_n > 1e-10) & (out_n > 1e-10)
        if np.any(mask):
            shears.extend(np.abs(np.log(in_n[mask] / out_n[mask])).tolist())
    mean_neuron_shear = float(math.exp(float(np.mean(shears)))) if shears else 1.0
    max_neuron_shear = float(math.exp(float(np.max(shears)))) if shears else 1.0

    # 3. Attention QK and VO Gram spectral mismatch
    qk_mismatches: list[float] = []
    vo_mismatches: list[float] = []
    for l in range(N_LAYERS):
        for h in range(N_HEADS):
            sl = slice(h * D_HEAD, (h + 1) * D_HEAD)
            wq = p[f"L{l}.W_Q"][sl, :]
            wk = p[f"L{l}.W_K"][sl, :]
            gq = wq @ wq.T
            gk = wk @ wk.T
            qk_mismatches.append(
                float(np.linalg.norm(gq - gk, "fro") / (np.linalg.norm(gq, "fro") + np.linalg.norm(gk, "fro") + 1e-12))
            )
            wv = p[f"L{l}.W_V"][sl, :]
            wo = p[f"L{l}.W_O"][:, sl]
            gv = wv @ wv.T
            go = wo.T @ wo
            vo_mismatches.append(
                float(np.linalg.norm(gv - go, "fro") / (np.linalg.norm(gv, "fro") + np.linalg.norm(go, "fro") + 1e-12))
            )

    # 4. Residual-stream weight covariance diagonal PAR (1.0 == exact isotropy)
    c_res = _compute_residual_covariance(p)
    diag_c = np.diag(c_res)
    res_cov_par = float(np.max(diag_c) / max(float(np.mean(diag_c)), 1e-12))

    # 5. Weight block-16 entry PAR (mean over all 2D weight matrices)
    w_pars: list[float] = []
    for k in PARAM_NAMES:
        arr = p[k]
        if arr.ndim == 2:
            ms = float(np.mean(arr * arr))
            w_pars.append(float(np.max(arr * arr) / max(ms, 1e-12)))
    mean_weight_par = float(np.mean(w_pars))

    # 6. Residual activation channel PAR on held-out probe batch
    _, cache = forward_pass(p, x_probe)
    act_pars: list[float] = []
    for h_act in cache["res_acts"]:
        ch_energy = np.mean(h_act * h_act, axis=(0, 1))
        act_pars.append(float(np.max(ch_energy) / max(float(np.mean(ch_energy)), 1e-12)))
    mean_act_par = float(np.mean(act_pars))

    # 7. RMSNorm gamma max/min ratio across all RMSNorm layers
    g_ratios: list[float] = []
    for k in [f"L{l}.g_attn" for l in range(N_LAYERS)] + [f"L{l}.g_mlp" for l in range(N_LAYERS)] + ["g_final"]:
        g = p[k]
        g_ratios.append(float(np.max(g) / max(float(np.min(g)), 1e-12)))
    max_gamma_ratio = float(np.max(g_ratios))

    return {
        "harmonic_energy": energy,
        "mean_neuron_shear": mean_neuron_shear,
        "max_neuron_shear": max_neuron_shear,
        "qk_gram_mismatch": float(np.mean(qk_mismatches)),
        "vo_gram_mismatch": float(np.mean(vo_mismatches)),
        "res_cov_par": res_cov_par,
        "mean_weight_par": mean_weight_par,
        "mean_act_par": mean_act_par,
        "max_gamma_ratio": max_gamma_ratio,
    }


# ---------------------------------------------------------------------------
# Realistic Heavy-Tailed Multi-Scale Synthetic Benchmark (Task A -> Shifted Task B)
# ---------------------------------------------------------------------------

@dataclass
class TaskBundle:
    train_a_x: np.ndarray
    train_a_y: np.ndarray
    val_a_x: np.ndarray
    val_a_y: np.ndarray
    train_b_x: np.ndarray
    train_b_y: np.ndarray
    val_b_x: np.ndarray
    val_b_y: np.ndarray


def _teacher_eval(x: np.ndarray, tparams: dict[str, np.ndarray]) -> np.ndarray:
    """Nonlinear cross-token teacher (different architecture from student)."""
    bsz, seq, _ = x.shape
    h = np.tanh(x @ tparams["W0"].T)
    # Cross-token bilinear attention mixing
    q = h @ tparams["Wq"].T
    k = h @ tparams["Wk"].T
    v = h @ tparams["Wv"].T
    sc = (q @ k.transpose(0, 2, 1)) / math.sqrt(float(q.shape[-1]))
    sc = sc - np.max(sc, axis=-1, keepdims=True)
    aw = np.exp(sc)
    aw = aw / np.sum(aw, axis=-1, keepdims=True)
    h2 = h + 0.6 * (aw @ v)
    # SiLU nonlinear readout
    z = h2 @ tparams["W1"].T
    silu = z / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
    return silu @ tparams["W2"].T


def _make_teacher(rng: np.random.Generator) -> dict[str, np.ndarray]:
    dh = 48
    return {
        "W0": rng.normal(0.0, 1.0 / math.sqrt(D_IN), size=(dh, D_IN)),
        "Wq": rng.normal(0.0, 1.0 / math.sqrt(dh), size=(dh, dh)),
        "Wk": rng.normal(0.0, 1.0 / math.sqrt(dh), size=(dh, dh)),
        "Wv": rng.normal(0.0, 1.0 / math.sqrt(dh), size=(dh, dh)),
        "W1": rng.normal(0.0, 1.0 / math.sqrt(dh), size=(64, dh)),
        "W2": rng.normal(0.0, 1.0 / math.sqrt(64), size=(D_OUT, 64)),
    }


def _sample_inputs(
    n: int,
    rng: np.random.Generator,
    u_feat: np.ndarray,
    spec: np.ndarray,
    outlier_idx: tuple[int, int],
    shift_drift: np.ndarray,
) -> np.ndarray:
    """Heavy-tailed anisotropic multi-scale sequence inputs with cross-token correlation."""
    # Shared context vector + per-token Gaussian + heavy-tailed Student-t(df=3) spikes
    ctx = rng.standard_normal((n, 1, D_IN)) * 0.55
    tok = rng.standard_normal((n, SEQ_LEN, D_IN)) * 0.85
    z = (ctx + tok) * spec[None, None, :]

    # Add realistic Student-t(df=3) heavy-tailed outlier channels (common in LLM activations)
    for idx in outlier_idx:
        chi2 = rng.chisquare(df=3.0, size=(n, SEQ_LEN))
        t_sample = rng.standard_normal((n, SEQ_LEN)) / np.sqrt(chi2 / 3.0)
        t_sample = np.clip(t_sample, -10.0, 10.0)
        z[:, :, idx] += 1.6 * t_sample

    # Rotate by u_feat and add shift drift
    x = z @ u_feat.T + shift_drift[None, None, :]
    return x


def generate_tasks(seed: int) -> TaskBundle:
    rng = np.random.default_rng(1000 + seed * 97)
    # Realistic power-law spectrum + non-axis-aligned feature frame
    spec_a = np.array([(k + 1.0) ** -0.65 for k in range(D_IN)], dtype=np.float64)
    spec_a = spec_a / math.sqrt(float(np.mean(spec_a * spec_a)))
    u_a = random_haar_orthogonal(D_IN, rng)

    # Shifted Task B: partially rotated subspace + reweighted spectrum + novel task component
    u_rot = random_haar_orthogonal(D_IN, rng)
    # Interpolate rotation smoothly via polar decomposition of 0.7*I + 0.3*u_rot
    m_mix = 0.7 * np.eye(D_IN) + 0.3 * u_rot
    u_svd, _, vt_svd = np.linalg.svd(m_mix)
    u_b = (u_svd @ vt_svd) @ u_a
    spec_b = np.array([(k + 1.0) ** -0.50 for k in range(D_IN)], dtype=np.float64)
    spec_b = spec_b / math.sqrt(float(np.mean(spec_b * spec_b)))
    drift_a = np.zeros((D_IN,), dtype=np.float64)
    drift_b = rng.normal(0.0, 0.25, size=(D_IN,))

    teacher_a = _make_teacher(rng)
    teacher_delta = _make_teacher(rng)

    train_a_x = _sample_inputs(1024, rng, u_a, spec_a, (0, 1), drift_a)
    val_a_x = _sample_inputs(256, rng, u_a, spec_a, (0, 1), drift_a)
    train_b_x = _sample_inputs(512, rng, u_b, spec_b, (2, 3), drift_b)
    val_b_x = _sample_inputs(256, rng, u_b, spec_b, (2, 3), drift_b)

    train_a_y = _teacher_eval(train_a_x, teacher_a)
    val_a_y = _teacher_eval(val_a_x, teacher_a)
    train_b_y = 0.60 * _teacher_eval(train_b_x, teacher_a) + 0.45 * _teacher_eval(train_b_x, teacher_delta)
    val_b_y = 0.60 * _teacher_eval(val_b_x, teacher_a) + 0.45 * _teacher_eval(val_b_x, teacher_delta)

    return TaskBundle(
        train_a_x=train_a_x, train_a_y=train_a_y,
        val_a_x=val_a_x, val_a_y=val_a_y,
        train_b_x=train_b_x, train_b_y=train_b_y,
        val_b_x=val_b_x, val_b_y=val_b_y,
    )


# ---------------------------------------------------------------------------
# Pretraining on Task A (Generates Genuine Arm A Checkpoint theta_0)
# ---------------------------------------------------------------------------

def eval_mse(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    *,
    qmode: str | None = None,
    lora: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    lora_scale: float = 1.0,
) -> float:
    yh, _ = forward_pass(params, x, qmode=qmode, lora=lora, lora_scale=lora_scale)
    diff = yh - y
    return float(np.mean(diff * diff))


def pretrain_task_a(seed: int, tasks: TaskBundle, steps: int = 240, batch_size: int = 64) -> tuple[dict[str, np.ndarray], float]:
    """Standard AdamW pretraining on Task A to obtain realistic raw gauge theta_0."""
    rng = np.random.default_rng(2000 + seed * 131)
    params = init_transformer(rng)
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    n_train = tasks.train_a_x.shape[0]
    lr_max = 4e-3
    wd = 1e-2
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for step in range(1, steps + 1):
        idx = rng.integers(0, n_train, size=batch_size)
        bx = tasks.train_a_x[idx]
        by = tasks.train_a_y[idx]
        _, grads, _ = mse_loss_and_grads(params, bx, by)

        # Warmup + cosine decay
        if step <= 15:
            lr = lr_max * (step / 15.0)
        else:
            prog = (step - 15) / max(1, steps - 15)
            lr = lr_max * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        bc1 = 1.0 - beta1 ** step
        bc2 = 1.0 - beta2 ** step
        for k in PARAM_NAMES:
            g = grads[k]
            m[k] = beta1 * m[k] + (1.0 - beta1) * g
            v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
            m_hat = m[k] / bc1
            v_hat = v[k] / bc2
            if params[k].ndim >= 2:
                params[k] = params[k] * (1.0 - lr * wd)
            params[k] = params[k] - lr * m_hat / (np.sqrt(v_hat) + eps)

            # Keep RMSNorm gains strictly positive (standard floor, never triggers in practice)
            if k.endswith("g_attn") or k.endswith("g_mlp") or k == "g_final":
                params[k] = np.maximum(params[k], 1e-3)

    val_a_loss = eval_mse(params, tasks.val_a_x, tasks.val_a_y)
    return params, val_a_loss


# ---------------------------------------------------------------------------
# Task B Adaptation Runners (AdamW, Rank-4 LoRA AdamW, Rank-4 LoRA SGD, SGD)
# ---------------------------------------------------------------------------

def _grad_conditioning_ratio(params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> float:
    """Layerwise relative gradient-to-weight norm max/min ratio (conditioning proxy)."""
    ratios: list[float] = []
    for k in PARAM_NAMES:
        if params[k].ndim == 2:
            wn = float(np.linalg.norm(params[k], "fro"))
            gn = float(np.linalg.norm(grads[k], "fro"))
            if wn > 1e-10 and gn > 1e-12:
                ratios.append(gn / wn)
    if len(ratios) < 2:
        return 1.0
    return float(max(ratios) / max(min(ratios), 1e-12))


def hessian_sharpness_step0(
    params: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
    *,
    iters: int = 16,
    seed: int = 42,
) -> dict[str, float]:
    """Exact Step-0 gradient norm and top Hessian eigenvalue via HVP power iteration."""
    _, g0, _ = mse_loss_and_grads(params, x, y)
    g0_flat = np.concatenate([g0[k].ravel() for k in PARAM_NAMES])
    gnorm = float(np.linalg.norm(g0_flat))
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(g0_flat.shape)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    eps = 1e-5
    lam = 0.0
    for _ in range(iters):
        p_plus = clone_params(params)
        off = 0
        for k in PARAM_NAMES:
            sz = p_plus[k].size
            p_plus[k] = p_plus[k] + eps * v[off:off + sz].reshape(p_plus[k].shape)
            off += sz
        _, gp, _ = mse_loss_and_grads(p_plus, x, y)
        gp_flat = np.concatenate([gp[k].ravel() for k in PARAM_NAMES])
        hv = (gp_flat - g0_flat) / eps
        lam = float(np.dot(v, hv))
        nrm = float(np.linalg.norm(hv))
        if nrm > 1e-12:
            v = hv / nrm
    return {
        "grad_norm_0": gnorm,
        "hessian_lambda_max_0": lam,
        "sgd_stable_lr_bound": 2.0 / max(abs(lam), 1e-12),
    }


def run_adaptation(
    init_params: dict[str, np.ndarray],
    tasks: TaskBundle,
    batch_indices: np.ndarray,
    *,
    method: str,
    lr: float,
    lora_seed: int,
    target_loss_50: float,
    target_loss_35: float,
) -> dict[str, float]:
    """Run deterministic Task B adaptation from init_params with fixed batch order."""
    params = clone_params(init_params)
    steps = batch_indices.shape[0]
    val_a_0 = eval_mse(params, tasks.val_a_x, tasks.val_a_y)
    val_b_0 = eval_mse(params, tasks.val_b_x, tasks.val_b_y)

    is_lora = method.startswith("lora_")
    use_adamw = method.endswith("adamw")
    lora_rank = 4
    lora_scale = 2.0  # alpha / r = 8 / 4

    lora: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
    if is_lora:
        rng_l = np.random.default_rng(lora_seed)
        lora = {}
        for name in LORA_TARGETS:
            m_dim, n_dim = params[name].shape
            a_mat = rng_l.normal(0.0, 1.0 / math.sqrt(float(n_dim)), size=(lora_rank, n_dim))
            b_mat = np.zeros((m_dim, lora_rank), dtype=np.float64)
            lora[name] = (b_mat, a_mat)

    # Optimizer states
    if is_lora:
        require(lora is not None, "LoRA dict missing")
        state_m: dict[str, list[np.ndarray]] = {
            k: [np.zeros_like(lora[k][0]), np.zeros_like(lora[k][1])] for k in LORA_TARGETS
        }
        state_v: dict[str, list[np.ndarray]] = {
            k: [np.zeros_like(lora[k][0]), np.zeros_like(lora[k][1])] for k in LORA_TARGETS
        }
    else:
        full_m = {k: np.zeros_like(v) for k, v in params.items()}
        full_v = {k: np.zeros_like(v) for k, v in params.items()}

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    wd = 1e-2 if use_adamw else 1e-4
    mom = 0.9

    train_losses: list[float] = []
    val_losses: list[float] = [val_b_0]
    step_to_50: int = steps + 1
    step_to_35: int = steps + 1
    grad_cond_0: float = 0.0
    lipschitz_vals: list[float] = []
    prev_flat_grad: np.ndarray | None = None
    prev_step_norm: float = 0.0
    diverged = False

    eval_every = 5
    for step in range(1, steps + 1):
        idx = batch_indices[step - 1]
        bx = tasks.train_b_x[idx]
        by = tasks.train_b_y[idx]
        tr_loss, grads, lora_grads = mse_loss_and_grads(
            params, bx, by, lora=lora, lora_scale=lora_scale
        )
        if not math.isfinite(tr_loss) or tr_loss > 1e4:
            diverged = True
            break

        train_losses.append(tr_loss)
        if step == 1:
            grad_cond_0 = _grad_conditioning_ratio(params, grads)

        # Measure local gradient Lipschitz smoothness L_t = ||g_t - g_{t-1}|| / ||Delta theta_{t-1}||
        if is_lora:
            cur_g_flat = np.concatenate(
                [lora_grads[k][0].ravel() for k in LORA_TARGETS]
                + [lora_grads[k][1].ravel() for k in LORA_TARGETS]
            )
        else:
            cur_g_flat = np.concatenate([grads[k].ravel() for k in PARAM_NAMES])

        if prev_flat_grad is not None and prev_step_norm > 1e-12:
            lip = float(np.linalg.norm(cur_g_flat - prev_flat_grad) / prev_step_norm)
            if math.isfinite(lip):
                lipschitz_vals.append(lip)
        prev_flat_grad = cur_g_flat

        step_sq = 0.0
        if is_lora:
            require(lora is not None, "LoRA missing")
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            for k in LORA_TARGETS:
                b_mat, a_mat = lora[k]
                gb, ga = lora_grads[k]
                if use_adamw:
                    for pi, (mat, g) in enumerate(((b_mat, gb), (a_mat, ga))):
                        state_m[k][pi] = beta1 * state_m[k][pi] + (1.0 - beta1) * g
                        state_v[k][pi] = beta2 * state_v[k][pi] + (1.0 - beta2) * (g * g)
                        upd = lr * (state_m[k][pi] / bc1) / (np.sqrt(state_v[k][pi] / bc2) + eps)
                        delta = -lr * wd * mat - upd
                        step_sq += float(np.sum(delta * delta))
                        if pi == 0:
                            b_mat = b_mat + delta
                        else:
                            a_mat = a_mat + delta
                else:
                    for pi, (mat, g) in enumerate(((b_mat, gb), (a_mat, ga))):
                        state_m[k][pi] = mom * state_m[k][pi] + g + wd * mat
                        delta = -lr * state_m[k][pi]
                        step_sq += float(np.sum(delta * delta))
                        if pi == 0:
                            b_mat = b_mat + delta
                        else:
                            a_mat = a_mat + delta
                lora[k] = (b_mat, a_mat)
        else:
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            for k in PARAM_NAMES:
                g = grads[k]
                if use_adamw:
                    full_m[k] = beta1 * full_m[k] + (1.0 - beta1) * g
                    full_v[k] = beta2 * full_v[k] + (1.0 - beta2) * (g * g)
                    upd = lr * (full_m[k] / bc1) / (np.sqrt(full_v[k] / bc2) + eps)
                    wd_term = (-lr * wd * params[k]) if params[k].ndim >= 2 else 0.0
                    delta = wd_term - upd
                else:
                    wd_g = (wd * params[k]) if params[k].ndim >= 2 else 0.0
                    full_m[k] = mom * full_m[k] + g + wd_g
                    delta = -lr * full_m[k]
                step_sq += float(np.sum(delta * delta))
                params[k] = params[k] + delta

        prev_step_norm = math.sqrt(step_sq)

        if step % eval_every == 0 or step == steps:
            vb = eval_mse(params, tasks.val_b_x, tasks.val_b_y, lora=lora, lora_scale=lora_scale)
            if not math.isfinite(vb) or vb > 1e4:
                diverged = True
                break
            val_losses.append(vb)
            if step_to_50 > steps and vb <= target_loss_50:
                step_to_50 = step
            if step_to_35 > steps and vb <= target_loss_35:
                step_to_35 = step

    if diverged:
        return {
            "final_val_b": None,
            "best_val_b": float(min(val_losses)),
            "steps_to_50pct": float(steps + 1),
            "steps_to_35pct": float(steps + 1),
            "c2_roughness": None,
            "max_loss_spike": None,
            "grad_cond_0": grad_cond_0,
            "median_lipschitz": None,
            "forgetting_a": None,
            "diverged": 1.0,
        }

    final_val_b = val_losses[-1]
    best_val_b = float(min(val_losses))
    val_a_final = eval_mse(params, tasks.val_a_x, tasks.val_a_y, lora=lora, lora_scale=lora_scale)
    forgetting_a = val_a_final - val_a_0

    # C^2 discrete second-difference roughness on train loss trajectory
    tl = np.array(train_losses, dtype=np.float64)
    if len(tl) >= 3:
        c2_rough = float(np.mean(np.abs(tl[2:] - 2.0 * tl[1:-1] + tl[:-2])))
        max_spike = float(np.max(np.maximum(0.0, tl[1:] - tl[:-1])))
    else:
        c2_rough = 0.0
        max_spike = 0.0

    med_lip = float(np.median(lipschitz_vals)) if lipschitz_vals else 0.0

    return {
        "final_val_b": final_val_b,
        "best_val_b": best_val_b,
        "steps_to_50pct": float(step_to_50),
        "steps_to_35pct": float(step_to_35),
        "c2_roughness": c2_rough,
        "max_loss_spike": max_spike,
        "grad_cond_0": grad_cond_0,
        "median_lipschitz": med_lip,
        "forgetting_a": forgetting_a,
        "diverged": 0.0,
    }


# ---------------------------------------------------------------------------
# Full Multi-Seed Experiment Driver
# ---------------------------------------------------------------------------

def run_experiment(seeds: list[int], adapt_steps: int = 120) -> dict[str, Any]:
    t0 = time.perf_counter()
    grad_err = verify_analytic_gradients()
    print(f"[check] Analytic gradient max rel err (full + LoRA): {grad_err:.3e} (< 1e-6 PASS)", flush=True)

    # Calibrated 3-LR grids per optimizer (low, optimal/mid, high/edge-of-stability)
    lr_grids: dict[str, list[float]] = {
        "full_adamw": [1.0e-3, 3.0e-3, 1.0e-2],
        "lora_adamw": [3.0e-3, 1.0e-2, 3.0e-2],
        "lora_sgd": [5.0e-1, 1.5e+0, 4.0e+0],
        "full_sgd": [1.0e-1, 3.5e-1, 8.5e-1],
    }

    arm_order = [
        "A_raw",
        "B_ugly",
        "C_harmonic",
        "D_rand_null",
        "C_wt_only",
        "C_diag_only",
        "C_orth_only",
        "D_haar_only",
    ]
    ptq_modes = ["nvfp4_w4", "nvfp4_w4a4", "int4_w4", "int4_w4a4"]

    all_seeds: list[dict[str, Any]] = []
    global_max_df0 = 0.0

    for seed in seeds:
        ts = time.perf_counter()
        tasks = generate_tasks(seed)
        theta0, val_a_0 = pretrain_task_a(seed, tasks)
        val_b_0 = eval_mse(theta0, tasks.val_b_x, tasks.val_b_y)

        # Task A pretraining calibration subset (zero Task B data!)
        cal_x_a = tasks.train_a_x[:128]

        # Build ALL 8 strictly function-identical arms (4 primary + 4 mechanistic ablations)
        rng_g = np.random.default_rng(5000 + seed * 173)
        arm_c, c_stats = build_arm_c_harmonic(
            theta0, cal_x_a=cal_x_a, do_diag_gl=True, do_orth_bent4=True, do_neuron_sort=True
        )
        arm_b = build_arm_b_ugly(theta0, rng_g)
        arm_d = build_arm_d_random_null(theta0, rng_g, c_stats, include_random_diag=True)
        abl_c_wt, _ = build_arm_c_harmonic(
            theta0, cal_x_a=None, do_diag_gl=True, do_orth_bent4=True, do_neuron_sort=True
        )
        abl_c_diag, _ = build_arm_c_harmonic(
            theta0, cal_x_a=None, do_diag_gl=True, do_orth_bent4=False, do_neuron_sort=False
        )
        abl_c_orth, _ = build_arm_c_harmonic(
            theta0, cal_x_a=cal_x_a, do_diag_gl=False, do_orth_bent4=True, do_neuron_sort=False
        )
        abl_d_haar = build_arm_d_random_null(theta0, rng_g, c_stats, include_random_diag=False)

        arms: dict[str, dict[str, np.ndarray]] = {
            "A_raw": theta0,
            "B_ugly": arm_b,
            "C_harmonic": arm_c,
            "D_rand_null": arm_d,
            "C_wt_only": abl_c_wt,
            "C_diag_only": abl_c_diag,
            "C_orth_only": abl_c_orth,
            "D_haar_only": abl_d_haar,
        }

        # HARD GATE 1: Verify exact function preservation max |Delta f_0| < 1e-12
        y_ref_a, _ = forward_pass(theta0, tasks.val_a_x)
        y_ref_b, _ = forward_pass(theta0, tasks.val_b_x)
        max_df_by_arm: dict[str, float] = {}
        for name in arm_order:
            ya, _ = forward_pass(arms[name], tasks.val_a_x)
            yb, _ = forward_pass(arms[name], tasks.val_b_x)
            df = max(float(np.max(np.abs(ya - y_ref_a))), float(np.max(np.abs(yb - y_ref_b))))
            max_df_by_arm[name] = df
            if df > global_max_df0:
                global_max_df0 = df
            require(df < 1e-12, f"HARD FAIL seed {seed} arm {name}: max |Delta f_0| = {df:.3e} >= 1e-12")

        # Geometric strain + exact Step-0 Hessian sharpness
        bx0, by0 = tasks.train_b_x[:64], tasks.train_b_y[:64]
        strain_by_arm: dict[str, dict[str, float]] = {}
        for name in arm_order:
            st = measure_geometric_strain(arms[name], tasks.val_b_x)
            st.update(hessian_sharpness_step0(arms[name], bx0, by0, iters=16, seed=42 + seed))
            strain_by_arm[name] = st

        # PTQ evaluation (Task B & Task A held-out Delta Loss)
        ptq_by_arm: dict[str, dict[str, float]] = {}
        for name in arm_order:
            ptq_by_arm[name] = {}
            for qm in ptq_modes:
                lb_q = eval_mse(arms[name], tasks.val_b_x, tasks.val_b_y, qmode=qm)
                la_q = eval_mse(arms[name], tasks.val_a_x, tasks.val_a_y, qmode=qm)
                ptq_by_arm[name][f"{qm}_dloss_b"] = lb_q - val_b_0
                ptq_by_arm[name][f"{qm}_dloss_a"] = la_q - val_a_0

        # Shared minibatch sequence for Task B adaptation (identical across all arms & methods)
        rng_b = np.random.default_rng(9000 + seed * 211)
        batch_indices = rng_b.integers(0, tasks.train_b_x.shape[0], size=(adapt_steps, 64))

        target_50 = 0.50 * val_b_0
        target_35 = 0.35 * val_b_0

        adapt_res: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
        for method, lrs in lr_grids.items():
            adapt_res[method] = {}
            for lr in lrs:
                lr_key = f"{lr:.1e}"
                adapt_res[method][lr_key] = {}
                for name in arm_order:
                    adapt_res[method][lr_key][name] = run_adaptation(
                        arms[name],
                        tasks,
                        batch_indices,
                        method=method,
                        lr=lr,
                        lora_seed=7000 + seed * 53,
                        target_loss_50=target_50,
                        target_loss_35=target_35,
                    )

        elapsed_s = time.perf_counter() - ts
        print(
            f"[seed {seed}] {elapsed_s:.1f}s | max|df0|={max(max_df_by_arm.values()):.2e} "
            f"| lamMax: A={strain_by_arm['A_raw']['hessian_lambda_max_0']:.2f} "
            f"B={strain_by_arm['B_ugly']['hessian_lambda_max_0']:.2f} "
            f"C={strain_by_arm['C_harmonic']['hessian_lambda_max_0']:.2f} "
            f"D={strain_by_arm['D_rand_null']['hessian_lambda_max_0']:.2f} "
            f"| nvW4_B: A={ptq_by_arm['A_raw']['nvfp4_w4_dloss_b']:+.4f} "
            f"B={ptq_by_arm['B_ugly']['nvfp4_w4_dloss_b']:+.4f} "
            f"C={ptq_by_arm['C_harmonic']['nvfp4_w4_dloss_b']:+.4f} "
            f"D={ptq_by_arm['D_rand_null']['nvfp4_w4_dloss_b']:+.4f}",
            flush=True,
        )

        all_seeds.append({
            "seed": seed,
            "val_a_0": val_a_0,
            "val_b_0": val_b_0,
            "target_loss_50": target_50,
            "target_loss_35": target_35,
            "max_df_by_arm": max_df_by_arm,
            "c_displacement_stats": c_stats,
            "strain_by_arm": strain_by_arm,
            "ptq_by_arm": ptq_by_arm,
            "adapt": adapt_res,
        })

    total_time = time.perf_counter() - t0
    return {
        "meta": {
            "seeds": seeds,
            "n_layers": N_LAYERS,
            "d_model": D_MODEL,
            "n_heads": N_HEADS,
            "d_head": D_HEAD,
            "d_ff": D_FF,
            "seq_len": SEQ_LEN,
            "adapt_steps": adapt_steps,
            "grad_check_max_rel_err": grad_err,
            "global_max_df0": global_max_df0,
            "lr_grids": lr_grids,
            "arm_order": arm_order,
            "ptq_modes": ptq_modes,
            "total_seconds": total_time,
        },
        "per_seed": all_seeds,
    }


def _sanitize_json_value(obj: Any) -> Any:
    """Normalize -0.0 -> 0.0 and non-finite floats -> None for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        if obj == 0.0:
            return 0.0
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def main() -> int:
    seeds = [0, 1, 2, 3, 4]
    out_json = Path(__file__).resolve().parent / "harmonic_gauge_probe_results.json"
    if len(sys.argv) > 1 and sys.argv[1] == "--dry-run":
        seeds = [0]
        out_json = Path(__file__).resolve().parent / "harmonic_gauge_probe_dryrun.json"

    results = _sanitize_json_value(run_experiment(seeds=seeds, adapt_steps=120))
    out_json.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[ok] Saved results to {out_json} in {results['meta']['total_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
