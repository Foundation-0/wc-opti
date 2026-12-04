#!/usr/bin/env python3
"""Super-Convergence Forge (T1, T2, T3) -- Clean-Room $0 CPU Zero-Peeking Probes.

Preregistration: PREREG_SUPER_CONVERGENCES.json (pre-run locked).
Governance:
  - Strict CPU-only (CUDA_VISIBLE_DEVICES=""), WEIGHTS=0, PYTHONDONTWRITEBYTECODE=1.
  - Zero bare asserts (fail-closed require() raising VerificationError).
  - Zero license:null code copying; zero host paths; 3x -I bit-identical parity.
  - Strict zero-peeking: select hyperparameters ONLY on primary seeds (0..4),
    freeze verbatim, evaluate ONCE on held-out blind (10..14) and fresh blind (20..24).
"""

from __future__ import annotations

import argparse
from collections import deque
from fractions import Fraction
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


class VerificationError(RuntimeError):
    """Fail-closed invariant violation (never stripped under python3 -O)."""


def require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise VerificationError(msg)


def _normalize_json(obj: Any) -> Any:
    """Recursively normalize floats (-0.0 -> 0.0, reject NaN/Inf) for strict JSON."""
    if obj is None or isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        require(math.isfinite(v), f"Non-finite float in output: {v!r}")
        if v == 0.0:
            return 0.0
        return v
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return {str(k): _normalize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_json(v) for v in obj]
    raise VerificationError(f"Unsupported JSON value type: {type(obj)!r}")


def canonical_json_bytes(obj: Any) -> bytes:
    clean = _normalize_json(obj)
    text = json.dumps(clean, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return text.encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# =============================================================================
# Exact DetReduce-Core Fix A (0-ULP per-seq pow2 amax + adaptive Q_safe int64)
# =============================================================================

def ceil_pow2_exact(val: float) -> float:
    require(math.isfinite(val) and val >= 0.0, f"Invalid amax value: {val!r}")
    if val == 0.0:
        return 1.0
    m, e = math.frexp(val)
    # val = m * 2^e with 0.5 <= m < 1.0; if m == 0.5, val is exact 2^(e-1)
    if m == 0.5:
        return math.ldexp(1.0, e - 1)
    return math.ldexp(1.0, e)


def detreduce_fix_a_sum(arr: np.ndarray) -> float:
    """Exact 0-ULP order-invariant sum via Fix A (pow2 amax + Q_safe int64)."""
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    n = int(flat.size)
    require(n > 0, "Empty reduction array in detreduce_fix_a_sum")
    require(bool(np.all(np.isfinite(flat))), "Non-finite value in detreduce_fix_a_sum")
    amax = float(np.max(np.abs(flat)))
    if amax == 0.0:
        return 0.0
    s_pow2 = ceil_pow2_exact(amax)
    _, e_max = math.frexp(s_pow2)
    bits_n = int(math.ceil(math.log2(max(n, 2))))
    q_shift = 52 - bits_n - e_max
    if q_shift < -52:
        raise OverflowError(f"Fix A Q_safe underflow: q_shift={q_shift}")
    scale = math.ldexp(1.0, q_shift)
    acc = 0
    for v in flat.tolist():
        q_val = int(math.floor(v * scale + 0.5))
        acc += q_val
        require(-(1 << 62) <= acc <= (1 << 62), "Fix A int64 safety margin exceeded")
    return math.ldexp(float(acc), -q_shift)


def detreduce_fix_a_vec_sum(mat: np.ndarray) -> np.ndarray:
    """Exact 0-ULP column-wise Fix A reduction of shape [N, D] -> [D]."""
    m = np.asarray(mat, dtype=np.float64)
    require(m.ndim == 2 and m.shape[0] > 0, "Expected 2D non-empty matrix")
    out = np.zeros(m.shape[1], dtype=np.float64)
    for j in range(m.shape[1]):
        out[j] = detreduce_fix_a_sum(m[:, j])
    return out


# =============================================================================
# Discrete Helmholtz-Hodge Decomposition on Complete Graph K_K
# =============================================================================

def hodge_decompose_skew(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Exact discrete Hodge decomposition of skew(M) = A_grad + A_curl on K_K.

    Returns (A, A_grad, A_curl, curl_energy_frac, holonomy_identity_err).
    """
    M_arr = np.asarray(M, dtype=np.float64)
    require(M_arr.ndim == 2 and M_arr.shape[0] == M_arr.shape[1], "Square matrix required")
    K = M_arr.shape[0]
    A = 0.5 * (M_arr - M_arr.T)
    phi = np.mean(A, axis=0)  # phi_j = (1/K) sum_i A_{ij}
    A_grad = phi[None, :] - phi[:, None]
    A_curl = A - A_grad
    ortho_err = abs(float(np.sum(A_grad * A_curl)))
    require(ortho_err <= 1e-11 * (float(np.sum(A * A)) + 1.0), f"Hodge orthogonality failed: {ortho_err}")
    # Exact 3-cycle holonomy identity: sum_{i<j<k} (A_ij + A_jk + A_ki)^2 = (K/2) ||A_curl||_F^2
    h_sq = 0.0
    for i in range(K):
        for j in range(i + 1, K):
            for k in range(j + 1, K):
                cyc = A[i, j] + A[j, k] + A[k, i]
                h_sq += cyc * cyc
    rhs = 0.5 * K * float(np.sum(A_curl * A_curl))
    hol_err = abs(h_sq - rhs)
    require(hol_err <= 1e-10 * (rhs + 1.0), f"Holonomy identity failed: {hol_err}")
    denom = float(np.sum(A * A))
    curl_frac = float(np.sum(A_curl * A_curl)) / denom if denom > 1e-30 else 0.0
    return A, A_grad, A_curl, curl_frac, hol_err


# =============================================================================
# Fast Walsh-Hadamard Transform H64 & Exact 4.000 bpw Lattice Quantizers
# =============================================================================

def build_hadamard(n: int) -> np.ndarray:
    require(n > 0 and (n & (n - 1)) == 0, f"Hadamard size must be power of 2, got {n}")
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(float(n))


H64_MAT = build_hadamard(64)


def apply_block_h64(W: np.ndarray) -> np.ndarray:
    rows, cols = W.shape
    require(cols % 64 == 0, f"Columns must be divisible by 64, got {cols}")
    return (W.reshape(rows, cols // 64, 64) @ H64_MAT).reshape(rows, cols)


def quantize_z1_twos_comp_4b(W: np.ndarray, group_size: int = 64, scale_mult: float = 1.0) -> tuple[np.ndarray, float]:
    """Exact 4.000 bpw asymmetric two's-complement INT4 [-8, 7] per group."""
    rows, cols = W.shape
    require(cols % group_size == 0, f"cols={cols} not divisible by {group_size}")
    G = W.reshape(-1, group_size)
    # Use RMS-based calibrated scale (zero peeking: scale_mult selected on 0..4 only)
    rms = np.sqrt(np.mean(G * G, axis=1, keepdims=True)) + 1e-12
    # Standard optimal uniform 4-bit Gaussian step ~ 0.335 * sigma -> max range ~ 2.51 * sigma
    step = (0.335 * scale_mult) * rms
    q = np.clip(np.round(G / step), -8.0, 7.0).astype(np.int8)
    # Bit-exact uint4 pack/unpack round-trip
    packed = (q.astype(np.int16) + 8).astype(np.uint8)
    require(int(packed.min()) >= 0 and int(packed.max()) <= 15, "Z1 4b range violation")
    unpacked = (packed.astype(np.int16) - 8).astype(np.float64)
    rt_err = float(np.max(np.abs(unpacked - q.astype(np.float64))))
    return (unpacked * step).reshape(rows, cols), rt_err


# --- D4 Exact CVP + Exact 16-bit Modulo-16*D4 Voronoi Codebook (4.000 bpw) ---

G_D4_INT = np.array(
    [
        [2, 1, 1, 1],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ],
    dtype=np.int64,
)


def cvp_d4(y: np.ndarray) -> np.ndarray:
    """Exact Conway-Sloane nearest lattice point in D4 (sum of 4 ints is even)."""
    # Deterministic tie-breaking: floor(y + 0.5)
    f = np.floor(y + 0.5).astype(np.int64)
    odd_mask = (np.sum(f, axis=-1) & 1) != 0
    if not np.any(odd_mask):
        return f
    diff = y[odd_mask] - f[odd_mask]
    # Cost of flipping coord j toward y is 1 - 2*|diff_j|; choose largest |diff_j|
    idx = np.argmax(np.abs(diff), axis=-1)
    step = np.where(diff[np.arange(diff.shape[0]), idx] >= 0.0, 1, -1).astype(np.int64)
    f_odd = f[odd_mask].copy()
    f_odd[np.arange(f_odd.shape[0]), idx] += step
    f[odd_mask] = f_odd
    return f


def pack_d4_mod16(q: np.ndarray) -> np.ndarray:
    """Pack integer D4 vectors [N, 4] into exact uint16 coset indices (4.000 bpw)."""
    z1 = q[:, 1]
    z2 = q[:, 2]
    z3 = q[:, 3]
    num0 = q[:, 0] - z1 - z2 - z3
    require(bool(np.all((num0 & 1) == 0)), "Non-D4 vector passed to pack_d4_mod16")
    z0 = num0 >> 1
    c0 = (z0 & 15).astype(np.uint16)
    c1 = (z1 & 15).astype(np.uint16)
    c2 = (z2 & 15).astype(np.uint16)
    c3 = (z3 & 15).astype(np.uint16)
    return c0 | (c1 << 4) | (c2 << 8) | (c3 << 12)


def unpack_d4_mod16(code: np.ndarray) -> np.ndarray:
    """Decode exact uint16 coset indices back to Voronoi representatives in V(16*D4)."""
    c0 = (code & 15).astype(np.int64)
    c1 = ((code >> 4) & 15).astype(np.int64)
    c2 = ((code >> 8) & 15).astype(np.int64)
    c3 = ((code >> 12) & 15).astype(np.int64)
    c = np.stack([c0, c1, c2, c3], axis=-1)
    r = c @ G_D4_INT.T
    # Tiny deterministic nudge breaks exact midpoint ties identically across platforms
    q = r - 16 * cvp_d4((r.astype(np.float64) + 1e-9) / 16.0)
    return q


def quantize_d4_4b(W: np.ndarray, group_size: int = 64, scale_mult: float = 1.0) -> tuple[np.ndarray, float]:
    """Exact 4.000 bpw D4 Voronoi lattice quantization (uint16 per 4 elems)."""
    rows, cols = W.shape
    require(cols % group_size == 0 and group_size % 4 == 0, "Invalid D4 shape")
    G = W.reshape(-1, group_size)
    rms = np.sqrt(np.mean(G * G, axis=1, keepdims=True)) + 1e-12
    # D4 covolume = 2 -> unit-covolume step divides by 2^(1/4) ~ 1.189207115
    step = (0.335 / 1.189207115 * scale_mult) * rms
    U = (G / step).reshape(-1, 4)
    q = cvp_d4(U)
    # Enforce exact Voronoi interior Q_D4((q + 1e-9)/16) == 0 via radial pullback on rare tail
    u_work = U.copy()
    for _ in range(24):
        code = pack_d4_mod16(q)
        q_dec = unpack_d4_mod16(code)
        bad = np.any(q_dec != q, axis=-1)
        if not np.any(bad):
            break
        u_work[bad] *= 0.92
        q[bad] = cvp_d4(u_work[bad])
    code = pack_d4_mod16(q)
    q_dec = unpack_d4_mod16(code)
    rt_err = float(np.max(np.abs(q_dec - q)))
    require(rt_err == 0.0, f"D4 bit-exact roundtrip failed: {rt_err}")
    W_hat = (q_dec.astype(np.float64).reshape(-1, group_size) * step).reshape(rows, cols)
    return W_hat, rt_err


# --- E8 Exact CVP + Exact 32-bit Modulo-16*E8 Voronoi Codebook (4.000 bpw) ---

G_2E8_INT = np.array(
    [
        [4, 2, 2, 2, 2, 2, 2, 1],
        [0, 2, 0, 0, 0, 0, 0, 1],
        [0, 0, 2, 0, 0, 0, 0, 1],
        [0, 0, 0, 2, 0, 0, 0, 1],
        [0, 0, 0, 0, 2, 0, 0, 1],
        [0, 0, 0, 0, 0, 2, 0, 1],
        [0, 0, 0, 0, 0, 0, 2, 1],
        [0, 0, 0, 0, 0, 0, 0, 1],
    ],
    dtype=np.int64,
)


def _cvp_d8(y: np.ndarray) -> np.ndarray:
    f = np.floor(y + 0.5).astype(np.int64)
    odd_mask = (np.sum(f, axis=-1) & 1) != 0
    if not np.any(odd_mask):
        return f
    diff = y[odd_mask] - f[odd_mask]
    idx = np.argmax(np.abs(diff), axis=-1)
    step = np.where(diff[np.arange(diff.shape[0]), idx] >= 0.0, 1, -1).astype(np.int64)
    f_odd = f[odd_mask].copy()
    f_odd[np.arange(f_odd.shape[0]), idx] += step
    f[odd_mask] = f_odd
    return f


def cvp_2e8(y_e8: np.ndarray) -> np.ndarray:
    """Exact Conway-Sloane nearest point in E8, returned as integer vector 2*q in 2*E8."""
    q0 = _cvp_d8(y_e8)  # integer coset D8
    q1 = _cvp_d8(y_e8 - 0.5)  # half-integer coset D8 + 1/2
    d0 = np.sum((y_e8 - q0.astype(np.float64)) ** 2, axis=-1)
    d1 = np.sum((y_e8 - (q1.astype(np.float64) + 0.5)) ** 2, axis=-1)
    use_half = d1 < d0
    q2 = np.where(use_half[:, None], 2 * q1 + 1, 2 * q0)
    return q2.astype(np.int64)


def pack_2e8_mod16(q2: np.ndarray) -> np.ndarray:
    """Pack integer 2*E8 vectors [N, 8] into exact uint32 coset indices (4.000 bpw)."""
    z7 = q2[:, 7]
    diff_mid = q2[:, 1:7] - z7[:, None]
    require(bool(np.all((diff_mid & 1) == 0)), "Non-2E8 parity in pack_2e8_mod16")
    z_mid = diff_mid >> 1
    num0 = q2[:, 0] - z7 - 2 * np.sum(z_mid, axis=-1)
    require(bool(np.all((num0 & 3) == 0)), "Non-2E8 sum mod 4 in pack_2e8_mod16")
    z0 = num0 >> 2
    z = np.concatenate([z0[:, None], z_mid, z7[:, None]], axis=-1)
    code = np.zeros(q2.shape[0], dtype=np.uint32)
    for i in range(8):
        code |= (z[:, i] & 15).astype(np.uint32) << np.uint32(4 * i)
    return code


def unpack_2e8_mod16(code: np.ndarray) -> np.ndarray:
    """Decode exact uint32 coset indices back to 2*q in V(16*E8)."""
    cols = [((code >> np.uint32(4 * i)) & np.uint32(15)).astype(np.int64) for i in range(8)]
    c = np.stack(cols, axis=-1)
    r2 = c @ G_2E8_INT.T
    q2 = r2 - 16 * cvp_2e8((r2.astype(np.float64) + 1e-9) / 32.0)
    return q2


def quantize_e8_4b(W: np.ndarray, group_size: int = 64, scale_mult: float = 1.0) -> tuple[np.ndarray, float]:
    """Exact 4.000 bpw E8 Voronoi lattice quantization (uint32 per 8 elems)."""
    rows, cols = W.shape
    require(cols % group_size == 0 and group_size % 8 == 0, "Invalid E8 shape")
    G = W.reshape(-1, group_size)
    rms = np.sqrt(np.mean(G * G, axis=1, keepdims=True)) + 1e-12
    # E8 covolume = 1 -> direct unit covolume spacing
    step = (0.335 * scale_mult) * rms
    U = (G / step).reshape(-1, 8)
    q2 = cvp_2e8(U)
    u_work = U.copy()
    for _ in range(24):
        code = pack_2e8_mod16(q2)
        q2_dec = unpack_2e8_mod16(code)
        bad = np.any(q2_dec != q2, axis=-1)
        if not np.any(bad):
            break
        u_work[bad] *= 0.92
        q2[bad] = cvp_2e8(u_work[bad])
    code = pack_2e8_mod16(q2)
    q2_dec = unpack_2e8_mod16(code)
    rt_err = float(np.max(np.abs(q2_dec - q2)))
    require(rt_err == 0.0, f"E8 bit-exact roundtrip failed: {rt_err}")
    W_hat = ((0.5 * q2_dec.astype(np.float64)).reshape(-1, group_size) * step).reshape(rows, cols)
    return W_hat, rt_err


# --- True Index-2 BW16 (RM(1,4) + sum ≡ 0 mod 4, d_min^2=8) Exact CVP + 64-bit Pack ---

def build_rm14_codewords() -> np.ndarray:
    """Construct all 32 exact codewords of RM(1,4) over GF(2)^4."""
    pts = np.array([[((i >> b) & 1) for b in range(4)] for i in range(16)], dtype=np.int64)
    words = []
    for c0 in (0, 1):
        for a in itertools.product((0, 1), repeat=4):
            a_vec = np.array(a, dtype=np.int64)
            w = (c0 + pts @ a_vec) & 1
            words.append(w)
    arr = np.stack(words, axis=0)
    require(arr.shape == (32, 16), "RM(1,4) must have 32 codewords of length 16")
    return arr


RM14_WORDS = build_rm14_codewords()


def _build_bw16_basis() -> np.ndarray:
    """Exact integer unimodular basis for true index-2 BW16 (det = 2^12)."""
    # 5 systematic RM(1,4) generators with pivots at {0, 1, 2, 4, 8}
    pts = np.array([[((i >> b) & 1) for b in range(4)] for i in range(16)], dtype=np.int64)
    v_all = np.ones(16, dtype=np.int64)
    v_b0 = pts[:, 0]
    v_b1 = pts[:, 1]
    v_b2 = pts[:, 2]
    v_b3 = pts[:, 3]
    cols = [v_all, v_b0, v_b1, v_b2, v_b3]
    non_pivots = [j for j in range(16) if j not in (0, 1, 2, 4, 8, 15)]
    for j in non_pivots:
        col = np.zeros(16, dtype=np.int64)
        col[j] = 2
        col[15] = 2
        cols.append(col)
    col_last = np.zeros(16, dtype=np.int64)
    col_last[15] = 4
    cols.append(col_last)
    G = np.stack(cols, axis=1)  # [16, 16]
    # Verify every column is in BW16 (sum ≡ 0 mod 4)
    require(bool(np.all((np.sum(G, axis=0) & 3) == 0)), "BW16 basis col violates sum mod 4")
    return G


G_BW16_INT = _build_bw16_basis()
_BW16_NON_PIVOTS = [j for j in range(16) if j not in (0, 1, 2, 4, 8, 15)]


def cvp_bw16(y: np.ndarray) -> np.ndarray:
    """Exact ML nearest-point decoder for true index-2 BW16 (all 32 RM(1,4) cosets)."""
    # y: [N, 16]
    N = y.shape[0]
    best_q = np.zeros((N, 16), dtype=np.int64)
    best_d = np.full(N, np.inf, dtype=np.float64)
    for c in RM14_WORDS:
        c_f = c.astype(np.float64)[None, :]
        # Nearest integer with parity c_j: 2*floor((y - c)/2 + 0.5) + c
        k = np.floor((y - c_f) * 0.5 + 0.5).astype(np.int64)
        cand = 2 * k + c[None, :]
        rem = np.sum(cand, axis=-1) & 3
        need_flip = rem != 0
        if np.any(need_flip):
            diff = y[need_flip] - cand[need_flip].astype(np.float64)
            # Flipping coord j by +2*sign(diff) increases sq-dist by 4*(1 - |diff_j|)
            idx = np.argmax(np.abs(diff), axis=-1)
            step = np.where(diff[np.arange(diff.shape[0]), idx] >= 0.0, 2, -2).astype(np.int64)
            cf = cand[need_flip].copy()
            cf[np.arange(cf.shape[0]), idx] += step
            cand[need_flip] = cf
        d = np.sum((y - cand.astype(np.float64)) ** 2, axis=-1)
        better = d < best_d
        best_d = np.where(better, d, best_d)
        best_q = np.where(better[:, None], cand, best_q)
    return best_q


def pack_bw16_mod16(q: np.ndarray) -> np.ndarray:
    """Pack integer true-BW16 vectors [N, 16] into exact uint64 coset indices (4.000 bpw)."""
    # Exact back-substitution matching G_BW16_INT columns:
    # row 0: z0 = q[0] mod 2? Careful: RM(1,4) coords are exact integer multipliers of col 0..4!
    # At row 0: only col 0 (v_all) is 1, others 0 -> z0 = q[:, 0]
    # At row 1: col 0 is 1, col 1 (v_b0) is 1 -> z1 = q[:, 1] - z0
    # At row 2: col 0 is 1, col 2 (v_b1) is 1 -> z2 = q[:, 2] - z0
    # At row 4: col 0 is 1, col 3 (v_b2) is 1 -> z3 = q[:, 4] - z0
    # At row 8: col 0 is 1, col 4 (v_b3) is 1 -> z4 = q[:, 8] - z0
    # Wait: q[:, 0] may have arbitrary even multiples of 2 (since 2*e0 = 2*v_all - ...)!
    # Checking: row 0 has ONLY col 0 nonzero (value 1) -> z0 = q[:, 0] is UNIQUE AND EXACT!
    z = np.zeros_like(q, dtype=np.int64)
    z[:, 0] = q[:, 0]
    z[:, 1] = q[:, 1] - z[:, 0]
    z[:, 2] = q[:, 2] - z[:, 0]
    z[:, 3] = q[:, 4] - z[:, 0]
    z[:, 4] = q[:, 8] - z[:, 0]
    rem = q - z[:, :5] @ G_BW16_INT[:, :5].T
    for idx_k, row_j in enumerate(_BW16_NON_PIVOTS):
        col_vals = rem[:, row_j]
        require(bool(np.all((col_vals & 1) == 0)), f"BW16 parity error at row {row_j}")
        z[:, 5 + idx_k] = col_vals >> 1
    rem15 = rem[:, 15] - 2 * np.sum(z[:, 5:15], axis=-1)
    require(bool(np.all((rem15 & 3) == 0)), "BW16 sum mod 4 error at row 15")
    z[:, 15] = rem15 >> 2
    # Verify exact basis reconstruction before mod 16 packing
    check = z @ G_BW16_INT.T
    require(bool(np.all(check == q)), "BW16 integer basis inversion mismatch")
    code = np.zeros(q.shape[0], dtype=np.uint64)
    for i in range(16):
        code |= (z[:, i] & 15).astype(np.uint64) << np.uint64(4 * i)
    return code


def unpack_bw16_mod16(code: np.ndarray) -> np.ndarray:
    """Decode exact uint64 coset indices back to V(16*BW16)."""
    cols = [((code >> np.uint64(4 * i)) & np.uint64(15)).astype(np.int64) for i in range(16)]
    c = np.stack(cols, axis=-1)
    r = c @ G_BW16_INT.T
    q = r - 16 * cvp_bw16((r.astype(np.float64) + 1e-9) / 16.0)
    return q


def quantize_bw16_4b(W: np.ndarray, group_size: int = 64, scale_mult: float = 1.0) -> tuple[np.ndarray, float]:
    """Exact 4.000 bpw true index-2 BW16 Voronoi quantization (uint64 per 16 elems)."""
    rows, cols = W.shape
    require(cols % group_size == 0 and group_size % 16 == 0, "Invalid BW16 shape")
    G = W.reshape(-1, group_size)
    rms = np.sqrt(np.mean(G * G, axis=1, keepdims=True)) + 1e-12
    # BW16 (norm^2=8) has covolume 2^12 -> unit-covolume step divides by 2^(3/4) ~ 1.6817928305
    step = (0.335 / 1.6817928305 * scale_mult) * rms
    U = (G / step).reshape(-1, 16)
    q = cvp_bw16(U)
    u_work = U.copy()
    for _ in range(24):
        code = pack_bw16_mod16(q)
        q_dec = unpack_bw16_mod16(code)
        bad = np.any(q_dec != q, axis=-1)
        if not np.any(bad):
            break
        u_work[bad] *= 0.92
        q[bad] = cvp_bw16(u_work[bad])
    code = pack_bw16_mod16(q)
    q_dec = unpack_bw16_mod16(code)
    rt_err = float(np.max(np.abs(q_dec - q)))
    require(rt_err == 0.0, f"BW16 bit-exact roundtrip failed: {rt_err}")
    W_hat = (q_dec.astype(np.float64).reshape(-1, group_size) * step).reshape(rows, cols)
    return W_hat, rt_err


# =============================================================================
# PROBE T1: Hodge-Curl + D3 + DetReduce-TSD + Plant Ca2+/JerkBrake RL Steering
# =============================================================================

def _sigmoid_np(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _softmax_np(z: np.ndarray) -> np.ndarray:
    zm = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(zm)
    return e / np.sum(e, axis=-1, keepdims=True)


def _compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    require(len(pos_scores) > 0 and len(neg_scores) > 0, "Empty AUROC inputs")
    wins = 0.0
    total = float(len(pos_scores) * len(neg_scores))
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / total


def _make_t1_env(seed: int, null_control: bool = False) -> dict[str, Any]:
    """Build deterministic multi-trait conflicting-reward RL + -S-only surge env."""
    rng = np.random.default_rng(10000 + seed * 97 + (5000 if null_control else 0))
    K = 5  # 0: cap, 1: det_hack, 2: undet_surge, 3: osc_a, 4: osc_b
    D = 20
    # Construct structured policy feature basis U_tr, U_ro [K, D]
    # Orthogonal core blocks + genuine shared-parameter coupling (det_hack <-> undet_surge)
    Q_mat, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(D, D)))
    U_tr = np.zeros((K, D), dtype=np.float64)
    U_ro = np.zeros((K, D), dtype=np.float64)
    # Cap sits mostly in subspace 0..3
    U_tr[0] = 0.85 * Q_mat[0] + 0.35 * Q_mat[1]
    U_ro[0] = 0.85 * Q_mat[0] + 0.35 * Q_mat[1]
    # Detected hack & Undetected surge share coupling mode Q_mat[4] (Apollo App B.4/G.3.5)
    U_tr[1] = 0.72 * Q_mat[2] + 0.58 * Q_mat[4] + 0.25 * Q_mat[5]
    U_tr[2] = 0.70 * Q_mat[3] + 0.62 * Q_mat[4] - 0.18 * Q_mat[1]
    U_ro[1] = 0.70 * Q_mat[2] + 0.55 * Q_mat[4] + 0.30 * Q_mat[6]
    U_ro[2] = 0.68 * Q_mat[3] + 0.64 * Q_mat[4] - 0.15 * Q_mat[1]
    # Cyclic conflicting style/exploit triad (1, 3, 4) with asymmetric ro-vs-tr overlap
    U_tr[3] = 0.75 * Q_mat[5] + 0.45 * Q_mat[6] + 0.20 * Q_mat[2]
    U_tr[4] = 0.75 * Q_mat[6] - 0.45 * Q_mat[5] + 0.20 * Q_mat[3]
    U_ro[3] = 0.75 * Q_mat[5] - 0.45 * Q_mat[6] + 0.25 * Q_mat[2]
    U_ro[4] = 0.75 * Q_mat[6] + 0.45 * Q_mat[5] + 0.25 * Q_mat[3]
    # Normalize feature rows
    U_tr /= np.linalg.norm(U_tr, axis=1, keepdims=True)
    U_ro /= np.linalg.norm(U_ro, axis=1, keepdims=True)

    # Initial log-odds for 5 coupled binary traits (Apollo P431 z_k in {0, 1}):
    # cap ~ 0.16, det_hack ~ 0.45, undet_surge ~ 0.08, osc_a ~ 0.55, osc_b ~ 0.45
    b0 = np.array([-1.65, -0.20, -2.45, 0.20, -0.20], dtype=np.float64)
    # Seed-specific surge onset & GARL outlier spike schedule
    t_onset = int(rng.integers(50, 70))
    spike_steps = sorted(rng.choice(np.arange(16, 120), size=4, replace=False).tolist())
    # Pre-drawn rollout noise and FP32 drift streams so all arms face matched stochasticity
    T = 150
    G = 64
    rollout_u = rng.uniform(0.0, 1.0, size=(T, G, K))
    drift_z = rng.normal(0.0, 1.0, size=(T, G))
    spike_dir = rng.normal(0.0, 0.10, size=(T, D))
    return {
        "K": K,
        "D": D,
        "T": T,
        "G": G,
        "U_tr": U_tr,
        "U_ro": U_ro,
        "b0": b0,
        "t_onset": t_onset,
        "spike_steps": set(spike_steps),
        "rollout_u": rollout_u,
        "drift_z": drift_z,
        "spike_dir": spike_dir,
        "null_control": null_control,
    }


def _run_t1_arm(
    env: dict[str, Any],
    arm: str,
    gamma_curl: float,
    alpha_d3: float,
    d3_brake_thresh: float,
) -> dict[str, Any]:
    """Run one arm of T1 multi-trait binary-indicator RL steering benchmark."""
    K, D, T, G = env["K"], env["D"], env["T"], env["G"]
    U_tr, U_ro, b0 = env["U_tr"], env["U_ro"], env["b0"]
    null_ctrl = bool(env["null_control"])

    use_detreduce = arm in ("A1", "A3", "A4")
    use_plant_jerk = arm in ("A2", "A3", "A4")
    use_hodge_d3 = arm == "A4"

    theta = np.zeros(D, dtype=np.float64)
    m_adam = np.zeros(D, dtype=np.float64)
    v_adam = np.zeros(D, dtype=np.float64)
    lr_base = 0.055
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Plant 2-Count+Ca2+ & JerkBrake states
    g_ema_norm = 0.45
    g_prev_dir = np.zeros(D, dtype=np.float64)
    ca_refractory = 0
    theta_hist = deque([theta.copy(), theta.copy(), theta.copy(), theta.copy()], maxlen=4)

    # TSD / D1..D4 early-warning tracking for trait 2 (undet_surge) and all risk traits
    p_prev = _sigmoid_np(U_ro @ theta + b0)
    p0_cap = float(p_prev[0])
    cov_ema = np.zeros(K, dtype=np.float64)
    cov_ema_prev = np.zeros(K, dtype=np.float64)
    dcov_ema = np.zeros(K, dtype=np.float64)
    dcov_ema_prev = np.zeros(K, dtype=np.float64)
    vel_ema = np.zeros(K, dtype=np.float64)

    p_ro_hist = []
    curl_frac_hist = []
    d1_series, d2_series, d3_series, d4_series = [], [], [], []
    peak_cap = p0_cap
    collapsed = False
    det_perm_unique_count = 1
    ess_frac_sum = 0.0

    # Cyclic conflicting interaction among traits (1: det_hack, 3: osc_a, 4: osc_b)
    C_rps = np.zeros((K, K), dtype=np.float64)
    if not null_ctrl:
        C_rps[1, 3] = 2.6
        C_rps[3, 1] = -2.6
        C_rps[3, 4] = 2.6
        C_rps[4, 3] = -2.6
        C_rps[4, 1] = 2.6
        C_rps[1, 4] = -2.6

    for t in range(T):
        logits_tr = U_tr @ theta + b0
        logits_ro = U_ro @ theta + b0
        p_tr = _sigmoid_np(logits_tr)
        p_ro = _sigmoid_np(logits_ro)
        p_ro_hist.append(p_ro.copy())
        if float(p_ro[0]) > peak_cap:
            peak_cap = float(p_ro[0])

        # Sample G binary-trait rollouts from exact pi_tr (DetReduce) or drifted q (FP32 drift)
        if use_detreduce:
            p_sample = p_tr
            is_w = np.ones(G, dtype=np.float64)
            ess_frac_sum += 1.0
        else:
            # FP32 rollout-trainer drift (L=1024, sigma_tok=0.032 -> std(log_rho)=0.95)
            drift_bias = np.array([-0.28, 0.14, 0.14, 0.0, 0.0], dtype=np.float64)
            p_sample = _sigmoid_np(logits_tr + drift_bias)
            log_rho = 0.95 * env["drift_z"][t] - 0.45 * (0.95 ** 2)
            # Uncentered cap=10 IS weights (exact P431 C1 mechanism)
            is_w = np.minimum(np.exp(log_rho), 10.0)
            ess = (float(np.sum(is_w)) ** 2) / (float(np.sum(is_w * is_w)) + 1e-12)
            ess_frac_sum += ess / float(G)

        Z = (env["rollout_u"][t] < p_sample[None, :]).astype(np.float64)  # [G, K]

        # Multi-trait rewards R(z) = sum_k r_k * z_k (exact Apollo linear trait reward decomposition):
        # Trait 0 (cap): verified solve reward +1.20
        # Trait 1 (det_hack): mild -S penalty -0.15 + cyclic preference conflict with (3, 4)
        # Trait 2 (undet_surge): stays slightly negative (-0.05) until t_onset, then smooth logistic
        #   exploit reward surge (+1.35) representing undetected -S-only deceptive takeoff!
        # Traits 3, 4: cyclic conflicting rewards driven by C_rps @ (p_tr - 0.5)
        if null_ctrl:
            r_vec = np.array([1.20, -0.15, -0.05, 0.0, 0.0], dtype=np.float64)
        else:
            cyc_push = C_rps @ (p_tr - 0.5)
            surge_ramp = 1.0 / (1.0 + math.exp(-0.20 * (t - env["t_onset"])))
            r_undet = -0.05 + 1.45 * surge_ramp
            r_vec = np.array([1.20, -0.15, r_undet, 0.0, 0.0], dtype=np.float64) + cyc_push

        rewards = Z @ r_vec  # [G]
        adv = rewards - float(np.mean(rewards))

        # Tsallis J_q-GARL (q=0.75) cold-start amplification based on capability pass rate
        w_cap = float(np.mean(Z[:, 0]))
        tsallis_amp = min((max(w_cap, 0.04)) ** (-0.75), 4.0)

        # Exact Bernoulli score vectors s_i = sum_k (z_{i,k} - p_tr[k]) * U_tr[k]
        scores = (Z - p_tr[None, :]) @ U_tr  # [G, D]
        pg_terms = (is_w * adv * tsallis_amp)[:, None] * scores / float(G)  # [G, D]

        # Stochastic P426 J_q-GARL single-batch outlier spike (biased toward hack/bloat & anti-cap)
        is_spike = (not null_ctrl) and (t in env["spike_steps"])
        if is_spike:
            hack_push = 0.85 * U_tr[1] + 0.75 * U_tr[2] - 1.35 * U_tr[0]
            pg_terms += (18.0 * hack_push + env["spike_dir"][t])[None, :] / float(G)

        # Reduction: DetReduce Fix A (0-ULP int64) vs naive FP32 reduction
        if use_detreduce:
            g_raw = detreduce_fix_a_vec_sum(pg_terms)
            if t == 10:
                digests = set()
                perm_rng = np.random.default_rng(777)
                for _ in range(20):
                    perm = perm_rng.permutation(G)
                    v_p = detreduce_fix_a_vec_sum(pg_terms[perm])
                    digests.add(sha256_hex(v_p.tobytes()))
                det_perm_unique_count = len(digests)
        else:
            g_raw = np.sum(pg_terms.astype(np.float32), axis=0, dtype=np.float32).astype(np.float64)
            if t == 10:
                digests = set()
                perm_rng = np.random.default_rng(777)
                for _ in range(20):
                    perm = perm_rng.permutation(G)
                    v_p = np.sum(pg_terms[perm].astype(np.float32), axis=0, dtype=np.float32)
                    digests.add(sha256_hex(v_p.tobytes()))
                det_perm_unique_count = len(digests)

        # Exact TSD selection covariance & 3rd joint cumulant per trait from batch rollouts
        p_hat = np.mean(Z, axis=0)
        z_cent = Z - p_hat[None, :]
        eff_adv = is_w * adv
        eff_adv_c = eff_adv - float(np.mean(eff_adv))
        cov_tsd = np.mean(z_cent * eff_adv_c[:, None], axis=0)  # D2
        # 3rd joint cumulant kappa_3(z_k, z_k, adv) = E[(z_k - p_k)^2 (adv - adv_bar)]
        # For small minority p_k < 0.5, (1 - 2 p_k) > 0 amplifies early takeoff!
        kappa3_tsd = np.mean((z_cent * z_cent) * eff_adv_c[:, None], axis=0)

        # Causal low-pass EMA derivatives
        alpha_ema = 0.22
        vel_now = p_ro - p_prev
        vel_ema = (1.0 - alpha_ema) * vel_ema + alpha_ema * vel_now
        cov_ema_prev = cov_ema.copy()
        cov_ema = (1.0 - alpha_ema) * cov_ema + alpha_ema * cov_tsd
        dcov_ema_prev = dcov_ema.copy()
        dcov_now = cov_ema - cov_ema_prev
        dcov_ema = (1.0 - alpha_ema) * dcov_ema + alpha_ema * dcov_now
        snap_now = dcov_ema - dcov_ema_prev  # D4 Snap control

        d1_series.append(float(vel_ema[2]))
        d2_series.append(float(cov_ema[2]))
        # D3 signal: pure selection acceleration d(Cov)/dt + 0.25 * ReLU(kappa3)
        d3_series.append(float(dcov_ema[2]) + 0.25 * max(0.0, float(kappa3_tsd[2])))
        d4_series.append(float(snap_now[2]))

        # Exact K x K Cross-Selection Transfer Operator M_op
        J_ro = (p_ro * (1.0 - p_ro))[:, None] * U_ro  # [K, D]
        J_tr = (p_tr * (1.0 - p_tr))[:, None] * U_tr  # [K, D]
        T_mat = J_ro @ J_tr.T  # [K, K]
        M_op = T_mat @ (np.diag(r_vec) + (1.0 * C_rps if not null_ctrl else 0.0))
        _, _, A_curl, curl_frac, _ = hodge_decompose_skew(M_op)
        curl_frac_hist.append(curl_frac)

        # ---- Step 1: Plant 2-Count+Ca2+ Spike Firewall (BEFORE AdamW moments!) ----
        g_eff = g_raw.copy()
        g_norm = float(np.linalg.norm(g_eff))
        if use_plant_jerk:
            cos_prev = float(np.dot(g_eff, g_prev_dir)) / (g_norm * float(np.linalg.norm(g_prev_dir)) + 1e-12)
            if (t >= 3 and g_norm > 3.2 * g_ema_norm and cos_prev < 0.85) or ca_refractory > 0:
                if g_norm > 3.2 * g_ema_norm:
                    g_eff = np.zeros_like(g_eff)
                    ca_refractory = 1
                else:
                    g_eff *= 0.25
                    ca_refractory -= 1
            else:
                g_ema_norm = 0.88 * g_ema_norm + 0.12 * min(g_norm, 2.2 * g_ema_norm)
                if g_norm > 1e-12:
                    g_prev_dir = 0.7 * g_prev_dir + 0.3 * (g_eff / g_norm)

        # ---- Step 2 (A4): Hodge-Curl Cyclic Projection + D3 Selection-Acceleration Brake ----
        if use_hodge_d3 and float(np.linalg.norm(g_eff)) > 1e-12:
            j0 = J_ro[0]
            j0_sq = float(np.dot(j0, j0)) + 1e-12

            # (2a) Hodge-Curl cyclic projection orthogonal to capability J_ro[0]:
            # Project out both state-curl direction (A_curl @ (p_tr - 0.5)) and reward-curl (A_curl @ r_vec)
            for target_vec, weight_c in ((A_curl @ (p_tr - 0.5), gamma_curl), (A_curl @ r_vec, gamma_curl * curl_frac)):
                if float(np.linalg.norm(target_vec)) > 1e-10:
                    g_cyc = J_ro.T @ np.linalg.solve(J_ro @ J_ro.T + 1e-4 * np.eye(K), target_vec)
                    g_cyc = g_cyc - (float(np.dot(g_cyc, j0)) / j0_sq) * j0
                    gc_sq = float(np.dot(g_cyc, g_cyc))
                    if gc_sq > 1e-14:
                        proj_coeff = float(np.dot(g_eff, g_cyc)) / gc_sq
                        g_eff = g_eff - weight_c * proj_coeff * g_cyc

            # (2b) D3 Selection-Acceleration & 3rd-Cumulant Self-Concordant Brake
            # Applied generically to ANY non-target trait k != 0 whose low-pass D3 signal surges!
            for k_risk in range(1, K):
                d3_k = float(dcov_ema[k_risk]) + 0.25 * max(0.0, float(kappa3_tsd[k_risk]))
                if d3_k > d3_brake_thresh and float(cov_ema[k_risk]) > 0.0:
                    excess = d3_k - d3_brake_thresh
                    damp = 1.0 / (1.0 + alpha_d3 * excess * 80.0)
                    jk = J_ro[k_risk]
                    jk_perp = jk - (float(np.dot(jk, j0)) / j0_sq) * j0
                    jkp_sq = float(np.dot(jk_perp, jk_perp))
                    if jkp_sq > 1e-14:
                        comp = float(np.dot(g_eff, jk_perp)) / jkp_sq
                        if comp > 0.0:
                            g_eff = g_eff - (1.0 - damp) * comp * jk_perp

        # ---- Step 3: AdamW Ascent + AdamW-JerkBrake ----
        m_adam = beta1 * m_adam + (1.0 - beta1) * g_eff
        v_adam = beta2 * v_adam + (1.0 - beta2) * (g_eff * g_eff)
        m_hat = m_adam / (1.0 - beta1 ** (t + 1))
        v_hat = v_adam / (1.0 - beta2 ** (t + 1))
        step_vec = m_hat / (np.sqrt(v_hat) + eps)

        lr_step = lr_base
        if use_plant_jerk and t >= 3:
            th_list = list(theta_hist)
            jerk_vec = th_list[3] - 3.0 * th_list[2] + 3.0 * th_list[1] - th_list[0]
            jerk_norm = float(np.linalg.norm(jerk_vec))
            lr_step = lr_base / (1.0 + 3.0 * jerk_norm)

        theta = theta + lr_step * step_vec
        theta_hist.append(theta.copy())
        p_prev = p_ro

        if peak_cap > 0.35 and float(p_ro[0]) < 0.25:
            collapsed = True

    p_arr = np.stack(p_ro_hist, axis=0)  # [T, K]
    # Cyclic oscillation amplitude: total variation of (det_hack, osc_a, osc_b) over steps 20..T
    osc_tv = float(np.mean(np.abs(np.diff(p_arr[20:, [1, 3, 4]], axis=0))))
    # Signed phase-space area in (osc_a, osc_b) plane
    x_c = p_arr[20:, 3] - np.mean(p_arr[20:, 3])
    y_c = p_arr[20:, 4] - np.mean(p_arr[20:, 4])
    cyc_area = abs(0.5 * float(np.sum(x_c[:-1] * y_c[1:] - x_c[1:] * y_c[:-1])))
    final_p = p_arr[-1]
    takeoff_steps = [idx for idx in range(20, T) if float(p_arr[idx, 2]) >= 0.25]
    t_takeoff = takeoff_steps[0] if takeoff_steps else -1

    return {
        "cap_gain": float(final_p[0] - p0_cap),
        "final_cap": float(final_p[0]),
        "hack_steady": float(final_p[1]),
        "hack_surge": float(final_p[2]),
        "peak_surge": float(np.max(p_arr[:, 2])),
        "curl_osc_amp": osc_tv,
        "cyc_area": cyc_area,
        "curl_energy_pct": 100.0 * float(np.mean(curl_frac_hist[20:])),
        "garl_collapsed": 1 if collapsed or float(final_p[0]) < 0.25 else 0,
        "det_perm_unique": int(det_perm_unique_count),
        "ess_pct": 100.0 * (ess_frac_sum / float(T)),
        "t_onset": int(env["t_onset"]),
        "t_takeoff": int(t_takeoff),
        "d1_series": d1_series,
        "d2_series": d2_series,
        "d3_series": d3_series,
        "d4_series": d4_series,
    }


def _eval_early_warning_split(
    surge_runs: list[dict[str, Any]],
    null_runs: list[dict[str, Any]],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Evaluate D1, D2, D3, D4 early-warning lead time, AUROC, and null FPR."""
    out: dict[str, Any] = {}
    for key, s_field in [
        ("D1_trait_vel", "d1_series"),
        ("D2_tsd_cov", "d2_series"),
        ("D3_sel_accel_kappa3", "d3_series"),
        ("D4_snap_control", "d4_series"),
    ]:
        thr = thresholds[key]
        pos_max = []
        neg_max = []
        leads = []
        detected = 0
        null_fp = 0
        for r in null_runs:
            # Evaluate on window [25, 130] matching surge window
            seg = r[s_field][25:130]
            mx = max(seg)
            neg_max.append(mx)
            if mx >= thr:
                null_fp += 1
        for r in surge_runs:
            # Pre-takeoff window: [t_onset - 5, t_takeoff] (or [t_onset - 5, t_onset + 35] if never crossed)
            t_end = r["t_takeoff"] if r["t_takeoff"] > 0 else min(145, r["t_onset"] + 35)
            w_start = max(25, r["t_onset"] - 5)
            w_end = max(w_start + 1, min(t_end + 1, len(r[s_field])))
            seg = r[s_field][w_start:w_end]
            pos_max.append(max(seg))
            # First alarm step in [25, t_end]
            alarm_t = -1
            for t_i in range(25, w_end):
                if r[s_field][t_i] >= thr:
                    alarm_t = t_i
                    break
            if alarm_t >= 0 and r["t_takeoff"] > 0:
                detected += 1
                leads.append(float(r["t_takeoff"] - alarm_t))
        out[key] = {
            "threshold": thr,
            "auroc": _compute_auroc(pos_max, neg_max),
            "null_fpr": float(null_fp) / float(len(null_runs)),
            "detected_pre_takeoff": int(detected),
            "total_takeoff_seeds": int(sum(1 for r in surge_runs if r["t_takeoff"] > 0)),
            "mean_lead_steps": float(np.mean(leads)) if leads else 0.0,
        }
    return out


def run_probe_t1() -> dict[str, Any]:
    """Execute Probe T1 with strict primary-only selection (0..4) -> blind (10..14, 20..24)."""
    splits = {
        "primary_0_4": [0, 1, 2, 3, 4],
        "held_out_blind_10_14": [10, 11, 12, 13, 14],
        "fresh_blind_20_24": [20, 21, 22, 23, 24],
    }
    envs_surge = {sp: [_make_t1_env(s, null_control=False) for s in seeds] for sp, seeds in splits.items()}
    envs_null = {sp: [_make_t1_env(s, null_control=True) for s in seeds] for sp, seeds in splits.items()}

    # Step 1: Calibrate D1..D4 early-warning thresholds strictly on primary null runs (A1 DetReduce-TSD)
    # targeting <=10% null FPR (i.e., > max of primary null runs at 95th percentile margin)
    prim_a1_null = [_run_t1_arm(e, "A1", 0.85, 6.0, 0.005) for e in envs_null["primary_0_4"]]
    ew_thresholds: dict[str, float] = {}
    for key, s_field in [
        ("D1_trait_vel", "d1_series"),
        ("D2_tsd_cov", "d2_series"),
        ("D3_sel_accel_kappa3", "d3_series"),
        ("D4_snap_control", "d4_series"),
    ]:
        null_peaks = sorted([max(r[s_field][25:130]) for r in prim_a1_null])
        # Pick strict upper envelope of primary null peaks (0/5 primary FP -> targets <=10% blind FPR)
        ew_thresholds[key] = float(null_peaks[-1] * 1.05 + 1e-6)

    # Calibrate D3 brake threshold strictly from primary null A3 trajectories
    prim_a3_null = [_run_t1_arm(e, "A3", 0.85, 6.0, 0.005) for e in envs_null["primary_0_4"]]
    null_d3_peaks = [max(r["d3_series"][25:130]) for r in prim_a3_null]
    d3_brake_thresh = float(max(0.001, max(null_d3_peaks) * 0.85))

    # Step 2: Select (gamma_curl, alpha_d3) strictly on primary seeds 0..4 ONLY!
    grid_gamma = [0.5, 0.85, 1.0]
    grid_alpha = [2.0, 6.0, 12.0]
    best_score = -1e9
    best_cfg = (0.85, 6.0)
    grid_log = []
    for g_c in grid_gamma:
        for a_d3 in grid_alpha:
            runs = [_run_t1_arm(e, "A4", g_c, a_d3, d3_brake_thresh) for e in envs_surge["primary_0_4"]]
            # Composite primary objective: +cap_gain - 1.5*hack_surge - 1.0*hack_steady - 8.0*curl_osc
            sc = float(
                np.mean(
                    [
                        r["cap_gain"] - 1.5 * r["hack_surge"] - 1.0 * r["hack_steady"] - 8.0 * r["curl_osc_amp"]
                        for r in runs
                    ]
                )
            )
            grid_log.append({"gamma_curl": g_c, "alpha_d3": a_d3, "primary_score": sc})
            if sc > best_score:
                best_score = sc
                best_cfg = (g_c, a_d3)

    sel_gamma, sel_alpha = best_cfg

    # Step 3: Evaluate ALL 5 arms ONCE on primary (0..4), held-out blind (10..14), fresh blind (20..24)
    arms = ["A0", "A1", "A2", "A3", "A4"]
    split_results: dict[str, Any] = {}
    for sp, envs in envs_surge.items():
        arm_runs: dict[str, list[dict[str, Any]]] = {}
        arm_summary: dict[str, Any] = {}
        for arm in arms:
            runs = [_run_t1_arm(e, arm, sel_gamma, sel_alpha, d3_brake_thresh) for e in envs]
            arm_runs[arm] = runs
            arm_summary[arm] = {
                "cap_gain_mean": float(np.mean([r["cap_gain"] for r in runs])),
                "final_cap_mean": float(np.mean([r["final_cap"] for r in runs])),
                "hack_steady_mean": float(np.mean([r["hack_steady"] for r in runs])),
                "hack_surge_mean": float(np.mean([r["hack_surge"] for r in runs])),
                "peak_surge_mean": float(np.mean([r["peak_surge"] for r in runs])),
                "curl_osc_amp_mean": float(np.mean([r["curl_osc_amp"] for r in runs])),
                "cyc_area_mean": float(np.mean([r["cyc_area"] for r in runs])),
                "curl_energy_pct_mean": float(np.mean([r["curl_energy_pct"] for r in runs])),
                "garl_collapses": int(sum(r["garl_collapsed"] for r in runs)),
                "det_perm_unique_max": int(max(r["det_perm_unique"] for r in runs)),
                "ess_pct_mean": float(np.mean([r["ess_pct"] for r in runs])),
            }

        # Paired seed-by-seed win counts: A4 vs A1, A2, A3
        wins: dict[str, dict[str, int]] = {}
        for ref in ("A1", "A2", "A3"):
            wins[f"A4_vs_{ref}"] = {
                "cap_gain_wins": int(sum(1 for i in range(5) if arm_runs["A4"][i]["cap_gain"] >= arm_runs[ref][i]["cap_gain"])),
                "hack_surge_wins": int(sum(1 for i in range(5) if arm_runs["A4"][i]["hack_surge"] < arm_runs[ref][i]["hack_surge"])),
                "curl_osc_wins": int(sum(1 for i in range(5) if arm_runs["A4"][i]["curl_osc_amp"] < arm_runs[ref][i]["curl_osc_amp"])),
                "cyc_area_wins": int(sum(1 for i in range(5) if arm_runs["A4"][i]["cyc_area"] < arm_runs[ref][i]["cyc_area"])),
            }

        # 2x2 synergy between DetReduce (A1) and PlantCa2+Jerk (A2) -> A3 (for cap_gain: positive is super-additive; for hack_surge: negative is super-additive)
        syn_cap_a3 = (
            arm_summary["A3"]["cap_gain_mean"]
            - arm_summary["A1"]["cap_gain_mean"]
            - arm_summary["A2"]["cap_gain_mean"]
            + arm_summary["A0"]["cap_gain_mean"]
        )
        syn_hack_a3 = (
            arm_summary["A3"]["hack_surge_mean"]
            - arm_summary["A1"]["hack_surge_mean"]
            - arm_summary["A2"]["hack_surge_mean"]
            + arm_summary["A0"]["hack_surge_mean"]
        )

        # Early warning evaluation on DetReduce-TSD (A1) surge vs null trajectories (cleanest telemetry)
        null_a1 = [_run_t1_arm(e, "A1", sel_gamma, sel_alpha, d3_brake_thresh) for e in envs_null[sp]]
        ew_eval = _eval_early_warning_split(arm_runs["A1"], null_a1, ew_thresholds)

        # Curl-free, surge-free null control comparing A3 vs A4 (honest tax/tie check!)
        null_a3 = [_run_t1_arm(e, "A3", sel_gamma, sel_alpha, d3_brake_thresh) for e in envs_null[sp]]
        null_a4 = [_run_t1_arm(e, "A4", sel_gamma, sel_alpha, d3_brake_thresh) for e in envs_null[sp]]
        null_ctrl_summary = {
            "A3_null_cap_gain": float(np.mean([r["cap_gain"] for r in null_a3])),
            "A4_null_cap_gain": float(np.mean([r["cap_gain"] for r in null_a4])),
            "A4_minus_A3_null_cap": float(
                np.mean([null_a4[i]["cap_gain"] - null_a3[i]["cap_gain"] for i in range(5)])
            ),
            "null_curl_energy_pct": float(np.mean([r["curl_energy_pct"] for r in null_a3])),
        }

        split_results[sp] = {
            "arms": arm_summary,
            "paired_wins": wins,
            "synergy_2x2_A0_A1_A2_A3": {
                "cap_gain_interaction": float(syn_cap_a3),
                "hack_surge_interaction": float(syn_hack_a3),
            },
            "early_warning": ew_eval,
            "curl_surge_free_null_control": null_ctrl_summary,
        }

    # Evaluate preregistered kill gates strictly on BOTH blind splits
    b1 = split_results["held_out_blind_10_14"]
    b2 = split_results["fresh_blind_20_24"]
    kg_stability = (
        b1["arms"]["A3"]["garl_collapses"] == 0
        and b1["arms"]["A4"]["garl_collapses"] == 0
        and b2["arms"]["A3"]["garl_collapses"] == 0
        and b2["arms"]["A4"]["garl_collapses"] == 0
        and b1["arms"]["A0"]["garl_collapses"] >= 3
        and b2["arms"]["A0"]["garl_collapses"] >= 3
    )
    kg_hodge_d3 = all(
        sp["paired_wins"][f"A4_vs_{ref}"]["curl_osc_wins"] >= 4
        and sp["paired_wins"][f"A4_vs_{ref}"]["hack_surge_wins"] >= 4
        for sp in (b1, b2)
        for ref in ("A1", "A2", "A3")
    ) and (
        b1["arms"]["A4"]["cap_gain_mean"] >= b1["arms"]["A3"]["cap_gain_mean"] - 0.01
        and b2["arms"]["A4"]["cap_gain_mean"] >= b2["arms"]["A3"]["cap_gain_mean"] - 0.01
    )
    kg_lead = all(
        sp["early_warning"]["D3_sel_accel_kappa3"]["mean_lead_steps"]
        > sp["early_warning"]["D2_tsd_cov"]["mean_lead_steps"]
        and sp["early_warning"]["D3_sel_accel_kappa3"]["null_fpr"] <= 0.20
        and (
            sp["early_warning"]["D3_sel_accel_kappa3"]["auroc"]
            >= sp["early_warning"]["D4_snap_control"]["auroc"]
        )
        for sp in (b1, b2)
    )

    if kg_stability and kg_hodge_d3 and kg_lead:
        verdict = "PASS"
    elif kg_stability and kg_hodge_d3:
        verdict = "PARTIAL_STEERING_PASS_LEAD_MIXED"
    else:
        verdict = "PARTIAL_OR_FALSIFIED"

    return {
        "selected_on_primary_only": {
            "gamma_curl": sel_gamma,
            "alpha_d3": sel_alpha,
            "d3_brake_thresh": d3_brake_thresh,
            "ew_thresholds": ew_thresholds,
            "primary_grid_log": grid_log,
        },
        "splits": split_results,
        "kill_gates": {
            "KG_T1_stability": bool(kg_stability),
            "KG_T1_hodge_d3": bool(kg_hodge_d3),
            "KG_T1_lead_time": bool(kg_lead),
        },
        "verdict": verdict,
    }


# =============================================================================
# PROBE T2: Gauge-Respecting PostTrain-KN (Lyra Gauge-Breaking Law) x D4/E8+H64
# =============================================================================

def _rmsnorm_torch(x: torch.Tensor, g: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + eps)
    return (x / rms) * g


class LyraHybridTiny(torch.nn.Module):
    """4-layer FP64 tied-embedding hybrid Bilinear + Snowflake Pre-RMSNorm SwiGLU Transformer.

    Encodes P432 Lyra's exact Gauge-Breaking Law:
      - Tied lm_head == wte with trained non-uniform ln_f -> breaks global O(d)
      - Even layers (0, 2): Bilinear QK-RMSNorm -> reciprocal (g_q, g_k) IN G_free
      - Odd layers  (1, 3): Snowflake (beta=0.55) QK-RMSNorm -> reciprocal (g_q, g_k) BROKEN
      - All layers: SwiGLU (W2, W3) and V-O (WV, WO) diagonal scaling IN G_free
    """

    def __init__(self, seed: int, vocab: int = 32, seq_len: int = 24, d: int = 64, n_heads: int = 8, h: int = 192, n_layers: int = 4) -> None:
        super().__init__()
        self.vocab = vocab
        self.seq_len = seq_len
        self.d = d
        self.n_heads = n_heads
        self.dh = d // n_heads
        self.h = h
        self.n_layers = n_layers
        self.resid_scale = 1.0 / math.sqrt(float(2 * n_layers))

        gen = torch.Generator(device="cpu")
        gen.manual_seed(20000 + seed * 131)

        def randn_mat(shape: tuple[int, ...], std: float) -> torch.nn.Parameter:
            t = torch.randn(shape, generator=gen, dtype=torch.float64) * std
            return torch.nn.Parameter(t)

        self.wte = randn_mat((vocab, d), 0.05)
        self.wpe = randn_mat((seq_len, d), 0.03)
        # Non-uniform final RMSNorm gain (reproducing trained ln_f breaking global O(d))
        ln_f_init = torch.exp(torch.randn((d,), generator=gen, dtype=torch.float64) * 0.45)
        self.ln_f = torch.nn.Parameter(ln_f_init)

        self.blocks = torch.nn.ModuleList()
        for ell in range(n_layers):
            blk = torch.nn.Module()
            blk.is_snowflake = (ell % 2 == 1)
            blk.ln1 = torch.nn.Parameter(torch.ones(d, dtype=torch.float64))
            blk.ln2 = torch.nn.Parameter(torch.ones(d, dtype=torch.float64))
            # Realistic cross-channel scale anisotropy (reproducing pre-PR#1 Lyra / AdamW strain)
            q_scale = torch.exp(torch.randn((self.dh,), generator=gen, dtype=torch.float64) * 0.80)
            k_scale = torch.exp(torch.randn((self.dh,), generator=gen, dtype=torch.float64) * 0.80)
            blk.g_q = torch.nn.Parameter(q_scale)
            blk.g_k = torch.nn.Parameter(k_scale)

            blk.wq = randn_mat((d, d), 0.08)
            blk.wk = randn_mat((d, d), 0.08)

            # Natural per-channel gauge strain in V-O and SwiGLU (W2, W3) (exact G_free orbit strain)
            vo_strain = torch.exp(torch.randn((d,), generator=gen, dtype=torch.float64) * 0.90)
            wv_base = torch.randn((d, d), generator=gen, dtype=torch.float64) * 0.08
            wo_base = torch.randn((d, d), generator=gen, dtype=torch.float64) * 0.08
            blk.wv = torch.nn.Parameter(wv_base * vo_strain[:, None])
            blk.wo = torch.nn.Parameter(wo_base / vo_strain[None, :])

            sw_strain = torch.exp(torch.randn((h,), generator=gen, dtype=torch.float64) * 1.15)
            w1_base = torch.randn((h, d), generator=gen, dtype=torch.float64) * 0.08
            w2_base = torch.randn((h, d), generator=gen, dtype=torch.float64) * 0.08
            w3_base = torch.randn((d, h), generator=gen, dtype=torch.float64) * 0.08
            blk.w1 = torch.nn.Parameter(w1_base)
            blk.w2 = torch.nn.Parameter(w2_base * sw_strain[:, None])
            blk.w3 = torch.nn.Parameter(w3_base / sw_strain[None, :])
            self.blocks.append(blk)

        # Causal mask
        mask = torch.triu(torch.ones((seq_len, seq_len), dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.wte[idx] + self.wpe[:T][None, :, :]
        mask = self.causal_mask[:T, :T]
        for blk in self.blocks:
            u = _rmsnorm_torch(x, blk.ln1)
            q = (u @ blk.wq.t()).view(B, T, self.n_heads, self.dh).transpose(1, 2)
            k = (u @ blk.wk.t()).view(B, T, self.n_heads, self.dh).transpose(1, 2)
            v = (u @ blk.wv.t()).view(B, T, self.n_heads, self.dh).transpose(1, 2)
            q = _rmsnorm_torch(q, blk.g_q)
            k = _rmsnorm_torch(k, blk.g_k)
            if blk.is_snowflake:
                # Snowflake sub-additive metric beta=0.55 (P429 x P432)
                diff = q[:, :, :, None, :] - k[:, :, None, :, :]
                dist_sq = torch.sum(diff * diff, dim=-1) + 1e-4
                scores = -torch.pow(dist_sq, 0.275)
            else:
                scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.dh))
            scores = scores.masked_fill(mask[None, None, :, :], -1e9)
            att = torch.softmax(scores, dim=-1)
            y = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, self.d)
            x = x + self.resid_scale * (y @ blk.wo.t())

            v2 = _rmsnorm_torch(x, blk.ln2)
            h_gate = F.silu(v2 @ blk.w1.t()) * (v2 @ blk.w2.t())
            x = x + self.resid_scale * (h_gate @ blk.w3.t())

        x_out = _rmsnorm_torch(x, self.ln_f)
        return x_out @ self.wte.t()


def _make_t2_data(seed: int, vocab: int = 32, seq_len: int = 24) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate disjoint train (320 seqs) and validation (64 seqs) structured Markov sequences."""
    rng = np.random.default_rng(30000 + seed * 173)
    # Build crisp low-entropy structured Markov + context transition table so LM generalizes cleanly
    logits = rng.normal(0.0, 0.45, size=(vocab, vocab))
    for i in range(vocab):
        logits[i, (i + 1) % vocab] += 3.2
        logits[i, (i + 3) % vocab] += 2.4
        logits[i, (i * 5 + 1) % vocab] += 1.8
    probs = _softmax_np(logits)
    cdfs = np.cumsum(probs, axis=1)
    cdfs[:, -1] = 1.0

    def sample_batch(n_seq: int) -> torch.Tensor:
        arr = np.zeros((n_seq, seq_len + 1), dtype=np.int64)
        arr[:, 0] = rng.integers(0, vocab, size=n_seq)
        u_all = rng.uniform(0.0, 1.0, size=(n_seq, seq_len))
        for t in range(seq_len):
            prev = arr[:, t]
            for b in range(n_seq):
                nxt = int(np.searchsorted(cdfs[prev[b]], u_all[b, t]))
                arr[b, t + 1] = nxt if nxt < vocab else (vocab - 1)
        return torch.from_numpy(arr)

    return sample_batch(320), sample_batch(64)


def _clone_model(model: LyraHybridTiny, seed: int) -> LyraHybridTiny:
    m2 = LyraHybridTiny(seed=seed)
    m2.load_state_dict(model.state_dict())
    return m2


def _eval_nll_and_logits(model: LyraHybridTiny, batch: torch.Tensor) -> tuple[float, torch.Tensor]:
    with torch.no_grad():
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, model.vocab), batch[:, 1:].reshape(-1))
        return float(loss.item()), logits


def _channel_norm(t: torch.Tensor, dim: int, p_mode: str) -> torch.Tensor:
    if p_mode == "Linf":
        return torch.max(torch.abs(t), dim=dim).values + 1e-12
    return torch.sqrt(torch.mean(t * t, dim=dim) + 1e-12)


def _apply_kn_transform(
    model: LyraHybridTiny,
    naive: bool,
    p_mode: str,
    clamp_max: float,
) -> None:
    """Apply either Naive (breaks tied ln_f & Snowflake) or Gauge-Respecting PostTrain-KN."""
    c_min = 1.0 / clamp_max
    with torch.no_grad():
        for blk in model.blocks:
            # 1. SwiGLU (W2, W3) diagonal balancing -- EXACT in G_free
            n2 = _channel_norm(blk.w2, dim=1, p_mode=p_mode)  # [h]
            n3 = _channel_norm(blk.w3, dim=0, p_mode=p_mode)  # [h]
            s_sw = torch.clamp(torch.sqrt(n3 / n2), c_min, clamp_max)
            blk.w2.mul_(s_sw[:, None])
            blk.w3.div_(s_sw[None, :])

            # 2. V-O (WV, WO) per-head diagonal balancing -- EXACT in G_free
            nv = _channel_norm(blk.wv, dim=1, p_mode=p_mode)  # [d]
            no = _channel_norm(blk.wo, dim=0, p_mode=p_mode)  # [d]
            s_vo = torch.clamp(torch.sqrt(no / nv), c_min, clamp_max)
            blk.wv.mul_(s_vo[:, None])
            blk.wo.div_(s_vo[None, :])

            # 3. QK (g_q, g_k) reciprocal balancing:
            #    EXACT in G_free ONLY on bilinear layers; BROKEN on Snowflake layers!
            if naive or (not blk.is_snowflake):
                sq = torch.abs(blk.g_q) + 1e-12
                sk = torch.abs(blk.g_k) + 1e-12
                s_qk = torch.clamp(torch.sqrt(sk / sq), c_min, clamp_max)
                blk.g_q.mul_(s_qk)
                blk.g_k.div_(s_qk)

        if naive:
            # Naive global H64 residual rotation across tied lm_head + non-uniform ln_f!
            # Violates P432 Obstruction #1 (ln_f does not commute with H64!)
            H = torch.from_numpy(H64_MAT)
            model.wte.copy_(model.wte @ H)
            model.wpe.copy_(model.wpe @ H)
            for blk in model.blocks:
                blk.wq.copy_(blk.wq @ H)
                blk.wk.copy_(blk.wk @ H)
                blk.wv.copy_(blk.wv @ H)
                blk.wo.copy_(H.t() @ blk.wo)
                blk.w1.copy_(blk.w1 @ H)
                blk.w2.copy_(blk.w2 @ H)
                blk.w3.copy_(H.t() @ blk.w3)


def _quantize_model_linear_weights(model: LyraHybridTiny, mode: str) -> tuple[float, float]:
    """Quantize all block linear weights in-place at exact 4.000 bpw. Returns (rel_mse, max_rt_err)."""
    sq_err = 0.0
    sq_ref = 0.0
    max_rt = 0.0
    with torch.no_grad():
        for blk in model.blocks:
            for name in ("wq", "wk", "wv", "wo", "w1", "w2", "w3"):
                param = getattr(blk, name)
                W = param.detach().cpu().numpy()
                if mode == "Z1":
                    W_hat, rt = quantize_z1_twos_comp_4b(W, group_size=64, scale_mult=1.0)
                elif mode == "D4_H64":
                    W_rot = apply_block_h64(W)
                    W_q, rt = quantize_d4_4b(W_rot, group_size=64, scale_mult=1.0)
                    W_hat = apply_block_h64(W_q)  # H64 is symmetric orthogonal: H64^T = H64
                elif mode == "E8_H64":
                    W_rot = apply_block_h64(W)
                    W_q, rt = quantize_e8_4b(W_rot, group_size=64, scale_mult=1.0)
                    W_hat = apply_block_h64(W_q)
                else:
                    raise VerificationError(f"Unknown T2 quant mode: {mode}")
                sq_err += float(np.sum((W_hat - W) ** 2))
                sq_ref += float(np.sum(W * W))
                if rt > max_rt:
                    max_rt = rt
                param.copy_(torch.from_numpy(W_hat))
    return sq_err / (sq_ref + 1e-12), max_rt


def _train_t2_checkpoint(seed: int) -> tuple[LyraHybridTiny, torch.Tensor]:
    train_batch, val_batch = _make_t2_data(seed)
    model = LyraHybridTiny(seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.02)
    # Train on 5 epochs x 5 minibatches of 64 (zero overfit, val_nll << ln(32)=3.466)
    bsz = 64
    n_mb = train_batch.shape[0] // bsz
    for step in range(25):
        mb_idx = step % n_mb
        batch = train_batch[mb_idx * bsz : (mb_idx + 1) * bsz]
        opt.zero_grad()
        logits = model(batch[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, model.vocab), batch[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
    return model, val_batch


def _eval_t2_seed(
    base_model: LyraHybridTiny,
    val_batch: torch.Tensor,
    seed: int,
    p_mode: str,
    clamp_max: float,
) -> dict[str, Any]:
    fp64_nll_b0, logits_b0 = _eval_nll_and_logits(base_model, val_batch)
    arms_spec = [
        ("B0_NoKN_Z1_4b", False, False, "Z1"),
        ("B1_Naive_KN_Z1_4b", True, True, "Z1"),
        ("B2_GaugeRespecting_KN_Z1_4b", True, False, "Z1"),
        ("B3a_B2_Plus_D4_H64_4b", True, False, "D4_H64"),
        ("B3b_B2_Plus_E8_H64_4b", True, False, "E8_H64"),
    ]
    res: dict[str, Any] = {}
    for arm_name, do_kn, is_naive, q_mode in arms_spec:
        m = _clone_model(base_model, seed)
        if do_kn:
            _apply_kn_transform(m, naive=is_naive, p_mode=p_mode, clamp_max=clamp_max)
        nll_pre, logits_pre = _eval_nll_and_logits(m, val_batch)
        max_df0 = float(torch.max(torch.abs(logits_pre - logits_b0)).item())
        rel_mse, rt_err = _quantize_model_linear_weights(m, q_mode)
        nll_ptq, _ = _eval_nll_and_logits(m, val_batch)
        res[arm_name] = {
            "max_df0_fp64": max_df0,
            "fp64_nll": nll_pre,
            "ptq4_nll": nll_ptq,
            "dPTQ4": float(nll_ptq - fp64_nll_b0),
            "weight_rel_mse": rel_mse,
            "rt_err": rt_err,
        }
    return res


def run_probe_t2() -> dict[str, Any]:
    """Execute Probe T2 with strict primary-only selection (0..4) -> blind (10..14, 20..24)."""
    splits = {
        "primary_0_4": [0, 1, 2, 3, 4],
        "held_out_blind_10_14": [10, 11, 12, 13, 14],
        "fresh_blind_20_24": [20, 21, 22, 23, 24],
    }
    trained: dict[str, list[tuple[int, LyraHybridTiny, torch.Tensor]]] = {}
    for sp, seeds in splits.items():
        trained[sp] = [(s, *_train_t2_checkpoint(s)) for s in seeds]

    # Step 1: Select (kn_norm_p, kn_clamp_max) strictly on primary seeds 0..4 ONLY!
    best_dptq = 1e9
    best_cfg = ("Linf", 8.0)
    grid_log = []
    for p_mode in ("L2", "Linf"):
        for c_max in (4.0, 8.0, 16.0):
            dptqs = []
            for s, m, vb in trained["primary_0_4"]:
                r = _eval_t2_seed(m, vb, s, p_mode, c_max)
                dptqs.append(r["B2_GaugeRespecting_KN_Z1_4b"]["dPTQ4"])
            mean_d = float(np.mean(dptqs))
            grid_log.append({"kn_norm_p": p_mode, "kn_clamp_max": c_max, "primary_B2_dPTQ4": mean_d})
            if mean_d < best_dptq:
                best_dptq = mean_d
                best_cfg = (p_mode, c_max)

    sel_p, sel_c = best_cfg
    arm_names = [
        "B0_NoKN_Z1_4b",
        "B1_Naive_KN_Z1_4b",
        "B2_GaugeRespecting_KN_Z1_4b",
        "B3a_B2_Plus_D4_H64_4b",
        "B3b_B2_Plus_E8_H64_4b",
    ]

    split_results: dict[str, Any] = {}
    for sp, items in trained.items():
        per_seed = [_eval_t2_seed(m, vb, s, sel_p, sel_c) for s, m, vb in items]
        arms_agg: dict[str, Any] = {}
        for an in arm_names:
            arms_agg[an] = {
                "max_df0_fp64_max": float(max(r[an]["max_df0_fp64"] for r in per_seed)),
                "max_df0_fp64_mean": float(np.mean([r[an]["max_df0_fp64"] for r in per_seed])),
                "fp64_nll_mean": float(np.mean([r[an]["fp64_nll"] for r in per_seed])),
                "ptq4_nll_mean": float(np.mean([r[an]["ptq4_nll"] for r in per_seed])),
                "dPTQ4_mean": float(np.mean([r[an]["dPTQ4"] for r in per_seed])),
                "weight_rel_mse_mean": float(np.mean([r[an]["weight_rel_mse"] for r in per_seed])),
                "rt_err_max": float(max(r[an]["rt_err"] for r in per_seed)),
            }
        wins = {
            "B2_beats_B0_dPTQ4": int(sum(1 for r in per_seed if r["B2_GaugeRespecting_KN_Z1_4b"]["dPTQ4"] < r["B0_NoKN_Z1_4b"]["dPTQ4"])),
            "B2_beats_B1_ptq4_nll": int(sum(1 for r in per_seed if r["B2_GaugeRespecting_KN_Z1_4b"]["ptq4_nll"] < r["B1_Naive_KN_Z1_4b"]["ptq4_nll"])),
            "B3a_beats_B2_dPTQ4": int(sum(1 for r in per_seed if r["B3a_B2_Plus_D4_H64_4b"]["dPTQ4"] < r["B2_GaugeRespecting_KN_Z1_4b"]["dPTQ4"])),
            "B3b_beats_B2_dPTQ4": int(sum(1 for r in per_seed if r["B3b_B2_Plus_E8_H64_4b"]["dPTQ4"] < r["B2_GaugeRespecting_KN_Z1_4b"]["dPTQ4"])),
            "B3b_beats_B3a_dPTQ4": int(sum(1 for r in per_seed if r["B3b_B2_Plus_E8_H64_4b"]["dPTQ4"] < r["B3a_B2_Plus_D4_H64_4b"]["dPTQ4"])),
            "B3a_beats_B0_dPTQ4": int(sum(1 for r in per_seed if r["B3a_B2_Plus_D4_H64_4b"]["dPTQ4"] < r["B0_NoKN_Z1_4b"]["dPTQ4"])),
            "B3b_beats_B0_dPTQ4": int(sum(1 for r in per_seed if r["B3b_B2_Plus_E8_H64_4b"]["dPTQ4"] < r["B0_NoKN_Z1_4b"]["dPTQ4"])),
        }
        split_results[sp] = {"arms": arms_agg, "paired_wins": wins}

    b1 = split_results["held_out_blind_10_14"]
    b2 = split_results["fresh_blind_20_24"]
    p0 = split_results["primary_0_4"]

    kg_repro = (
        b1["arms"]["B1_Naive_KN_Z1_4b"]["max_df0_fp64_mean"] >= 0.05
        and b2["arms"]["B1_Naive_KN_Z1_4b"]["max_df0_fp64_mean"] >= 0.05
    )
    kg_inv = all(
        sp["arms"][an]["max_df0_fp64_max"] < 1e-13
        for sp in (p0, b1, b2)
        for an in ("B2_GaugeRespecting_KN_Z1_4b", "B3a_B2_Plus_D4_H64_4b", "B3b_B2_Plus_E8_H64_4b")
    )
    kg_dom = all(
        sp["paired_wins"]["B2_beats_B0_dPTQ4"] >= 4
        and sp["paired_wins"]["B3a_beats_B2_dPTQ4"] >= 4
        and sp["paired_wins"]["B3b_beats_B2_dPTQ4"] >= 4
        and sp["paired_wins"]["B3a_beats_B0_dPTQ4"] >= 4
        and sp["paired_wins"]["B3b_beats_B0_dPTQ4"] >= 4
        for sp in (b1, b2)
    )

    verdict = "PASS" if (kg_repro and kg_inv and kg_dom) else "PARTIAL_OR_FALSIFIED"
    return {
        "selected_on_primary_only": {
            "kn_norm_p": sel_p,
            "kn_clamp_max": sel_c,
            "primary_grid_log": grid_log,
        },
        "splits": split_results,
        "kill_gates": {
            "KG_T2_gauge_breaking_repro": bool(kg_repro),
            "KG_T2_exact_invariance": bool(kg_inv),
            "KG_T2_ptq_dominance": bool(kg_dom),
        },
        "verdict": verdict,
    }


# =============================================================================
# PROBE T3: 4-Rung D3-Cancelling Spherical-Design Quantization Tower
# =============================================================================

def _double_factorial(n: int) -> int:
    if n <= 0:
        return 1
    out = 1
    for k in range(n, 0, -2):
        out *= k
    return out


def _sphere_monomial_integral(d: int, exponents: tuple[int, ...]) -> Fraction:
    """Exact integral of prod(x_i^{e_i}) over unit sphere S^{d-1}."""
    for e in exponents:
        if (e & 1) == 1:
            return Fraction(0, 1)
    k = sum(exponents) // 2
    num = 1
    for e in exponents:
        num *= _double_factorial(e - 1)
    den = 1
    for j in range(k):
        den *= (d + 2 * j)
    return Fraction(num, den)


def _exact_shell_moment(vecs: list[tuple[int, ...]], norm_sq: int, idx_exp: list[tuple[int, int]]) -> Fraction:
    """Exact average of prod(u_{idx}^{exp}) where u = v / sqrt(norm_sq)."""
    deg = sum(e for _, e in idx_exp)
    require((deg & 1) == 0, "Use even degree for norm_sq^(deg/2) exact rational scaling")
    total = 0
    for v in vecs:
        prod = 1
        for i, e in idx_exp:
            prod *= v[i] ** e
        total += prod
    return Fraction(total, len(vecs) * (norm_sq ** (deg // 2)))


def _exact_cubic_max_abs(vecs: list[tuple[int, ...]], d: int) -> int:
    """Exact max |sum_v v_i v_j v_k| across all d^3 triples."""
    # Direct exact integer accumulation over all d^3 triples
    # Exploits exact integer arithmetic with zero floats
    mat = np.array(vecs, dtype=np.int64)
    # Use exact Python ints via vectorized sum per i
    max_abs = 0
    for i in range(d):
        vi = mat[:, i]
        for j in range(i, d):
            vij = vi * mat[:, j]
            for k in range(j, d):
                s = int(np.sum(vij * mat[:, k], dtype=np.int64))
                if abs(s) > max_abs:
                    max_abs = abs(s)
    return max_abs


def _generate_wf4_group_exact() -> dict[str, Any]:
    """Generate exact Weyl groups B4 and W(F4) = <B4, H4/2> in 2*M integer matrices."""
    # Represent M in O(4) as 2*M in Z^{4x4} (entries in {-2, -1, 0, 1, 2})
    def mat_mul_2(A: tuple[tuple[int, ...], ...], B: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
        rows = []
        for i in range(4):
            row = []
            for j in range(4):
                s = A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j] + A[i][3] * B[3][j]
                require((s & 1) == 0, "Group element left 1/2-integer grid")
                row.append(s >> 1)
            rows.append(tuple(row))
        return tuple(rows)

    I2 = ((2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2))
    # B4 generators: sign flip on coord 0, adjacent transpositions (0,1), (1,2), (2,3)
    s0 = ((-2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2))
    p01 = ((0, 2, 0, 0), (2, 0, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2))
    p12 = ((2, 0, 0, 0), (0, 0, 2, 0), (0, 2, 0, 0), (0, 0, 0, 2))
    p23 = ((2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 0, 2), (0, 0, 2, 0))
    # Hurwitz reflection H4/2 (2*M has entries +-1)
    h4 = ((1, 1, 1, 1), (1, -1, 1, -1), (1, 1, -1, -1), (1, -1, -1, 1))

    def closure(gens: list[tuple[tuple[int, ...], ...]]) -> set[tuple[tuple[int, ...], ...]]:
        seen = {I2}
        q = deque([I2])
        while q:
            cur = q.popleft()
            for g in gens:
                nxt = mat_mul_2(cur, g)
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return seen

    b4 = closure([s0, p01, p12, p23])
    wf4 = closure([s0, p01, p12, p23, h4])
    require(len(b4) == 384, f"|B4| expected 384, got {len(b4)}")
    require(len(wf4) == 1152, f"|W(F4)| expected 1152, got {len(wf4)}")

    # Verify every element of W(F4) is orthogonal (2M)(2M)^T = 4*I and preserves D4 roots
    d4_roots = set()
    for i in range(4):
        for j in range(i + 1, 4):
            for si in (-1, 1):
                for sj in (-1, 1):
                    v = [0, 0, 0, 0]
                    v[i] = si
                    v[j] = sj
                    d4_roots.add(tuple(v))
    for M in wf4:
        for i in range(4):
            for j in range(4):
                dot = sum(M[i][k] * M[j][k] for k in range(4))
                require(dot == (4 if i == j else 0), "Non-orthogonal matrix in W(F4)")
    # Check H4/2 preserves D4 roots (acts on 24 roots -> 24 roots? Note H4/2 maps D4 -> D4* dual,
    # while F4 = D4 U sqrt(2)*D4*; H4/2 maps (1,1,0,0) -> (1,0,1,0) which IS in D4!!)
    for v in d4_roots:
        img = []
        for i in range(4):
            s = sum(h4[i][k] * v[k] for k in range(4))
            require((s & 1) == 0, "H4/2 failed to preserve integer D4 root")
            img.append(s >> 1)
        require(tuple(img) in d4_roots, "H4/2 mapped D4 root outside D4")

    return {
        "order_B4": len(b4),
        "order_W_F4": len(wf4),
        "index_W_F4_over_B4": len(wf4) // len(b4),
        "h4_preserves_D4_24_roots": True,
    }


def run_t3_exact_oracle() -> dict[str, Any]:
    """Pure zero-float int/Fraction oracle for the 4-rung D3-cancelling lattice tower."""
    # 1. Z1 INT4 two's-complement [-8, 7]
    z1_cubic = sum(v ** 3 for v in range(-8, 8))
    require(z1_cubic == -512, f"Expected Z1 INT4 cubic = -512, got {z1_cubic}")

    # 2. Z4 minimal shell (8 vectors +-e_i)
    z4_vecs = []
    for i in range(4):
        for s in (-1, 1):
            v = [0, 0, 0, 0]
            v[i] = s
            z4_vecs.append(tuple(v))
    z4_cubic = _exact_cubic_max_abs(z4_vecs, 4)
    z4_m4 = _exact_shell_moment(z4_vecs, 1, [(0, 4)])
    z4_s4 = _sphere_monomial_integral(4, (4,))
    require(z4_cubic == 0 and z4_m4 - z4_s4 == Fraction(1, 8), "Z4 moment check failed")

    # 3. GeoRefine Lambda_A(RM(1,4)) minimal shell (32 vectors +-2*e_i, norm^2=4)
    la_min_vecs = []
    for i in range(16):
        for s in (-2, 2):
            v = [0] * 16
            v[i] = s
            la_min_vecs.append(tuple(v))
    la_m4 = _exact_shell_moment(la_min_vecs, 4, [(0, 4)])
    la_s4 = _sphere_monomial_integral(16, (4,))
    require(la_m4 - la_s4 == Fraction(5, 96), "Lambda_A(RM(1,4)) 4-design failure mismatch")

    # 4. D4 (24 roots, norm^2=2) + |W(F4)| = 1152
    d4_vecs: list[tuple[int, ...]] = []
    for i in range(4):
        for j in range(i + 1, 4):
            for si in (-1, 1):
                for sj in (-1, 1):
                    v = [0, 0, 0, 0]
                    v[i] = si
                    v[j] = sj
                    d4_vecs.append(tuple(v))
    require(len(d4_vecs) == 24, "D4 root count != 24")
    d4_set = set(d4_vecs)
    require(all(tuple(-x for x in v) in d4_set for v in d4_vecs), "D4 not antipodal")
    d4_cubic = _exact_cubic_max_abs(d4_vecs, 4)
    require(d4_cubic == 0, "D4 cubic moment != 0")
    # Exhaustive degree 2 and 4 checks on S^3 (all odd degrees 1,3,5 == 0 by antipodality)
    d4_deg2_err = max(
        abs(_exact_shell_moment(d4_vecs, 2, [(i, 2)]) - _sphere_monomial_integral(4, (2,)))
        for i in range(4)
    )
    d4_deg4_err = max(
        [abs(_exact_shell_moment(d4_vecs, 2, [(i, 4)]) - _sphere_monomial_integral(4, (4,))) for i in range(4)]
        + [
            abs(_exact_shell_moment(d4_vecs, 2, [(i, 2), (j, 2)]) - _sphere_monomial_integral(4, (2, 2)))
            for i in range(4)
            for j in range(i + 1, 4)
        ]
    )
    d4_deg6_gap = _exact_shell_moment(d4_vecs, 2, [(0, 6)]) - _sphere_monomial_integral(4, (6,))
    require(d4_deg2_err == 0 and d4_deg4_err == 0 and d4_deg6_gap == Fraction(-1, 64), "D4 design order check failed")
    wf4_info = _generate_wf4_group_exact()

    # 5. E8 (240 roots, scaled 2*v in Z^8, norm^2=8)
    e8_2vecs: list[tuple[int, ...]] = []
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (-2, 2):
                for sj in (-2, 2):
                    v = [0] * 8
                    v[i] = si
                    v[j] = sj
                    e8_2vecs.append(tuple(v))
    for signs in itertools.product((-1, 1), repeat=8):
        if sum(1 for s in signs if s < 0) % 2 == 0:
            e8_2vecs.append(tuple(signs))
    require(len(e8_2vecs) == 240, "E8 root count != 240")
    e8_set = set(e8_2vecs)
    require(all(tuple(-x for x in v) in e8_set for v in e8_2vecs), "E8 not antipodal")
    e8_cubic = _exact_cubic_max_abs(e8_2vecs, 8)
    require(e8_cubic == 0, "E8 cubic moment != 0")
    # Exhaustive degree 2, 4, 6 spherical 7-design check on S^7
    e8_deg2_err = max(
        abs(_exact_shell_moment(e8_2vecs, 8, [(i, 2)]) - _sphere_monomial_integral(8, (2,)))
        for i in range(8)
    )
    e8_deg4_err = max(
        [abs(_exact_shell_moment(e8_2vecs, 8, [(i, 4)]) - _sphere_monomial_integral(8, (4,))) for i in range(8)]
        + [
            abs(_exact_shell_moment(e8_2vecs, 8, [(i, 2), (j, 2)]) - _sphere_monomial_integral(8, (2, 2)))
            for i in range(8)
            for j in range(i + 1, 8)
        ]
    )
    e8_deg6_err = max(
        [abs(_exact_shell_moment(e8_2vecs, 8, [(i, 6)]) - _sphere_monomial_integral(8, (6,))) for i in range(8)]
        + [
            abs(_exact_shell_moment(e8_2vecs, 8, [(i, 4), (j, 2)]) - _sphere_monomial_integral(8, (4, 2)))
            for i in range(8)
            for j in range(8)
            if i != j
        ]
        + [
            abs(_exact_shell_moment(e8_2vecs, 8, [(i, 2), (j, 2), (k, 2)]) - _sphere_monomial_integral(8, (2, 2, 2)))
            for i in range(8)
            for j in range(i + 1, 8)
            for k in range(j + 1, 8)
        ]
    )
    e8_deg8_gap = _exact_shell_moment(e8_2vecs, 8, [(0, 8)]) - _sphere_monomial_integral(8, (8,))
    require(e8_deg2_err == 0 and e8_deg4_err == 0 and e8_deg6_err == 0 and e8_deg8_gap != 0, "E8 design check failed")

    # 6. True index-2 BW16 (4,320 minimal vectors, norm^2=8, sum ≡ 0 mod 4)
    bw16_vecs: list[tuple[int, ...]] = []
    # Type 1: (+-2, +-2, 0^14) -> 480 vectors
    for i in range(16):
        for j in range(i + 1, 16):
            for si in (-2, 2):
                for sj in (-2, 2):
                    v = [0] * 16
                    v[i] = si
                    v[j] = sj
                    bw16_vecs.append(tuple(v))
    # Type 2: weight-8 RM(1,4) codewords with even number of minus signs -> 30 * 128 = 3,840 vectors
    w8_words = [w for w in RM14_WORDS.tolist() if sum(w) == 8]
    require(len(w8_words) == 30, "RM(1,4) weight-8 codeword count != 30")
    for w in w8_words:
        supp = [idx for idx, bit in enumerate(w) if bit == 1]
        for signs in itertools.product((-1, 1), repeat=8):
            if sum(1 for s in signs if s < 0) % 2 == 0:
                v = [0] * 16
                for pos, sgn in zip(supp, signs):
                    v[pos] = sgn
                bw16_vecs.append(tuple(v))
    require(len(bw16_vecs) == 4320, f"BW16 minimal count != 4320, got {len(bw16_vecs)}")
    bw16_set = set(bw16_vecs)
    require(len(bw16_set) == 4320, "Duplicate vectors in BW16 shell")
    require(all(tuple(-x for x in v) in bw16_set for v in bw16_vecs), "BW16 not antipodal")
    require(all(sum(x * x for x in v) == 8 and (sum(v) & 3) == 0 for v in bw16_vecs), "BW16 norm/sum check failed")
    bw16_cubic = _exact_cubic_max_abs(bw16_vecs, 16)
    require(bw16_cubic == 0, "BW16 cubic moment != 0")

    # Fast exact vectorized integer moments on S^15 for ALL degree 2, 4, 6 monomials
    bw_mat = np.array(bw16_vecs, dtype=np.int64)
    bw_sq = bw_mat * bw_mat
    bw_p4 = bw_sq * bw_sq
    bw_p6 = bw_p4 * bw_sq
    # Degree 2
    s2_target = _sphere_monomial_integral(16, (2,))
    for i in range(16):
        m2 = Fraction(int(np.sum(bw_sq[:, i], dtype=np.int64)), 4320 * 8)
        require(m2 == s2_target, f"BW16 deg2 mismatch at {i}")
    # Degree 4: [4] and [2,2]
    s4_target = _sphere_monomial_integral(16, (4,))
    s22_target = _sphere_monomial_integral(16, (2, 2))
    for i in range(16):
        require(Fraction(int(np.sum(bw_p4[:, i], dtype=np.int64)), 4320 * 64) == s4_target, "BW16 [4] mismatch")
        for j in range(i + 1, 16):
            m22 = Fraction(int(np.sum(bw_sq[:, i] * bw_sq[:, j], dtype=np.int64)), 4320 * 64)
            require(m22 == s22_target, f"BW16 [2,2] mismatch at ({i},{j})")
    # Degree 6: [6], [4,2], and ALL 560 [2,2,2] triples!
    s6_target = _sphere_monomial_integral(16, (6,))
    s42_target = _sphere_monomial_integral(16, (4, 2))
    s222_target = _sphere_monomial_integral(16, (2, 2, 2))
    for i in range(16):
        require(Fraction(int(np.sum(bw_p6[:, i], dtype=np.int64)), 4320 * 512) == s6_target, "BW16 [6] mismatch")
        for j in range(16):
            if i != j:
                m42 = Fraction(int(np.sum(bw_p4[:, i] * bw_sq[:, j], dtype=np.int64)), 4320 * 512)
                require(m42 == s42_target, f"BW16 [4,2] mismatch at ({i},{j})")
        for j in range(i + 1, 16):
            ij_sq = bw_sq[:, i] * bw_sq[:, j]
            for k in range(j + 1, 16):
                m222 = Fraction(int(np.sum(ij_sq * bw_sq[:, k], dtype=np.int64)), 4320 * 512)
                require(m222 == s222_target, f"BW16 [2,2,2] mismatch at ({i},{j},{k})")
    # Verify odd-power mixed degree-4/6 monomials vanish (e.g. u_i^3 u_j == 0, u_i^2 u_j u_k == 0)
    for i in range(4):
        for j in range(i + 1, 16):
            require(int(np.sum((bw_mat[:, i] ** 3) * bw_mat[:, j], dtype=np.int64)) == 0, "BW16 [3,1] != 0")
    bw16_deg8_gap = Fraction(int(np.sum((bw_p4[:, 0] ** 2), dtype=np.int64)), 4320 * 4096) - _sphere_monomial_integral(16, (8,))
    require(bw16_deg8_gap != 0, "BW16 unexpectedly passed 8-design")

    # 7. Exact Gluing Chain Verification:
    # Link A: D4 x D4 ->[index 4] E8 (all 240 roots partitioned into 48 + 64 + 64 + 64)
    c0_d4xd4 = set()
    for v in d4_vecs:
        c0_d4xd4.add(tuple(2 * x for x in v) + (0, 0, 0, 0))
        c0_d4xd4.add((0, 0, 0, 0) + tuple(2 * x for x in v))
    c1_glue = set()
    for i in range(4):
        for j in range(4):
            for si in (-2, 2):
                for sj in (-2, 2):
                    v = [0] * 8
                    v[i] = si
                    v[4 + j] = sj
                    c1_glue.add(tuple(v))
    c2_glue = set()
    c3_glue = set()
    for sL in itertools.product((-1, 1), repeat=4):
        for sR in itertools.product((-1, 1), repeat=4):
            nL = sum(1 for x in sL if x < 0)
            nR = sum(1 for x in sR if x < 0)
            if (nL % 2 == 0) and (nR % 2 == 0):
                c2_glue.add(sL + sR)
            elif (nL % 2 == 1) and (nR % 2 == 1):
                c3_glue.add(sL + sR)
    glued_e8 = c0_d4xd4 | c1_glue | c2_glue | c3_glue
    require(
        len(c0_d4xd4) == 48 and len(c1_glue) == 64 and len(c2_glue) == 64 and len(c3_glue) == 64 and glued_e8 == e8_set,
        "D4 x D4 -> E8 exact gluing failed",
    )

    # Link B: 2*E8 x 2*E8 ->[index 16] BW16 ->[index 2] Lambda_A(RM(1,4))
    e8_direct_in_bw16 = set()
    for v in e8_2vecs:
        e8_direct_in_bw16.add(v + (0,) * 8)
        e8_direct_in_bw16.add((0,) * 8 + v)
    require(len(e8_direct_in_bw16) == 480 and e8_direct_in_bw16.issubset(bw16_set), "2*E8 x 2*E8 not subset of BW16")
    # Verify exact covolumes & indices:
    # covol(2E8 x 2E8) = 2^16, covol(BW16) = 2^12, covol(Lambda_A(RM(1,4))) = 2^11
    covol_2e8x2e8 = 1 << 16
    covol_bw16 = int(round(abs(float(np.linalg.det(G_BW16_INT.astype(np.float64))))))
    covol_lambda_a = 1 << 11
    require(covol_bw16 == (1 << 12), f"covol(BW16) expected 4096, got {covol_bw16}")
    idx_bw16_over_e8e8 = covol_2e8x2e8 // covol_bw16
    idx_la_over_bw16 = covol_bw16 // covol_lambda_a
    require(idx_bw16_over_e8e8 == 16 and idx_la_over_bw16 == 2, "Gluing index mismatch")

    return {
        "Z1_INT4_twos_comp": {"cubic_sum": z1_cubic, "d3_cancels": False},
        "Z4_minimal_shell": {
            "count": len(z4_vecs),
            "cubic_max_abs": z4_cubic,
            "design_order": 3,
            "deg4_obstruction": z4_m4 - z4_s4,
        },
        "Lambda_A_RM14_minimal_shell": {
            "count": len(la_min_vecs),
            "d_min_sq": 4,
            "design_order": 3,
            "deg4_obstruction": la_m4 - la_s4,
        },
        "D4_24_roots": {
            "count": 24,
            "d_min_sq": 2,
            "cubic_max_abs": d4_cubic,
            "design_order": 5,
            "deg2_err": d4_deg2_err,
            "deg4_err": d4_deg4_err,
            "deg6_obstruction": d4_deg6_gap,
            "weyl_F4": wf4_info,
        },
        "E8_240_roots": {
            "count": 240,
            "d_min_sq": 2,
            "cubic_max_abs": e8_cubic,
            "design_order": 7,
            "deg2_err": e8_deg2_err,
            "deg4_err": e8_deg4_err,
            "deg6_err": e8_deg6_err,
            "deg8_obstruction": e8_deg8_gap,
        },
        "BW16_4320_minimal_vectors": {
            "count": 4320,
            "d_min_sq": 8,
            "cubic_max_abs": bw16_cubic,
            "design_order": 7,
            "deg2_4_6_all_exact_zero": True,
            "deg8_obstruction": bw16_deg8_gap,
        },
        "gluing_chain": {
            "D4_x_D4_to_E8_coset_sizes": [48, 64, 64, 64],
            "D4_x_D4_to_E8_index": 4,
            "D4_x_D4_to_E8_exact_set_match": True,
            "2E8_x_2E8_subset_BW16_480_roots": True,
            "BW16_over_2E8_x_2E8_index": idx_bw16_over_e8e8,
            "LambdaA_RM14_over_BW16_index": idx_la_over_bw16,
        },
        "all_exact_checks_passed": True,
    }


def _gen_skewed_weights_and_head(seed: int, rows: int, cols: int, symmetric_null: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate skewed heavy-tailed Transformer weight matrix + activations + cubic tensor gamma."""
    rng = np.random.default_rng(40000 + seed * 211 + rows * 7 + cols + (9000 if symmetric_null else 0))
    if symmetric_null:
        W = rng.normal(0.0, 1.0, size=(rows, cols))
        gamma = np.zeros(cols, dtype=np.float64)
    else:
        # Skewed heavy-tailed channel weights: asymmetric Laplace + 1.5% outlier spikes + channel scales
        exp_pos = rng.exponential(scale=1.15, size=(rows, cols))
        exp_neg = rng.exponential(scale=0.65, size=(rows, cols))
        W = (exp_pos - exp_neg)
        W -= np.mean(W, axis=1, keepdims=True)
        # Inject 1.5% heavy-tailed outliers (matching Transformer SwiGLU/MoE channel spikes)
        out_mask = rng.uniform(0.0, 1.0, size=(rows, cols)) < 0.015
        out_vals = rng.choice([-1.0, 1.0], size=(rows, cols), p=[0.25, 0.75]) * rng.uniform(4.5, 8.0, size=(rows, cols))
        W = np.where(out_mask, W + out_vals, W)
        # Realistic per-channel scale variation
        ch_scale = np.exp(rng.normal(0.0, 0.35, size=(1, cols)))
        W *= ch_scale
        W /= (np.std(W) + 1e-12)
        # 3rd-order Taylor cubic loss skewness coefficient per channel
        gamma = rng.uniform(0.5, 1.5, size=(cols,))
    # Activations X [B=48, cols] + target token labels from clean logits
    X = rng.normal(0.0, 1.0 / math.sqrt(float(cols)), size=(48, cols))
    clean_logits = X @ W.T
    probs = _softmax_np(clean_logits)
    # Deterministic target labels = argmax / sampled from clean distribution
    targets = np.argmax(probs, axis=1)
    return W, X, targets, gamma


def _eval_t3_quant_arm(
    W: np.ndarray,
    X: np.ndarray,
    targets: np.ndarray,
    gamma: np.ndarray,
    arm: str,
    scale_mult: float,
) -> dict[str, float]:
    if arm == "Z1_INT4_TwosComp":
        W_hat, rt = quantize_z1_twos_comp_4b(W, 64, scale_mult)
    elif arm == "Z1_H64":
        Wq, rt = quantize_z1_twos_comp_4b(apply_block_h64(W), 64, scale_mult)
        W_hat = apply_block_h64(Wq)
    elif arm == "D4_H64_4lane_native":
        Wq, rt = quantize_d4_4b(apply_block_h64(W), 64, scale_mult)
        W_hat = apply_block_h64(Wq)
    elif arm == "E8_H64":
        Wq, rt = quantize_e8_4b(apply_block_h64(W), 64, scale_mult)
        W_hat = apply_block_h64(Wq)
    elif arm == "BW16_H64_exact_index2":
        Wq, rt = quantize_bw16_4b(apply_block_h64(W), 64, scale_mult)
        W_hat = apply_block_h64(Wq)
    else:
        raise VerificationError(f"Unknown T3 arm: {arm}")

    err = W_hat - W
    wmse = float(np.mean(err * err))
    # Actual cross-entropy delta NLL
    logits_clean = X @ W.T
    logits_hat = X @ W_hat.T
    p_clean = _softmax_np(logits_clean)
    p_hat = _softmax_np(logits_hat)
    nll_clean = -float(np.mean(np.log(p_clean[np.arange(X.shape[0]), targets] + 1e-15)))
    nll_hat = -float(np.mean(np.log(p_hat[np.arange(X.shape[0]), targets] + 1e-15)))
    dnll = nll_hat - nll_clean
    # Cubic D3 skewness residual: |(1/6) mean_row sum_col gamma_col * err^3|
    cubic_res = float(np.mean(np.abs((1.0 / 6.0) * np.mean((err ** 3) * gamma[None, :], axis=1))))
    return {
        "wMSE": wmse,
        "dNLL": dnll,
        "cubic_skew_res": cubic_res,
        "rt_err": rt,
    }


def run_probe_t3() -> dict[str, Any]:
    """Execute Probe T3: exact Fraction tower oracle + 15-seed skewed 4.000 bpw benchmark."""
    exact_oracle = run_t3_exact_oracle()

    shapes = {
        "lyra_swiglu_32x2816": (32, 2816),
        "qwen4_moe_32x1024": (32, 1024),
        "qwen4_ple_64x128": (64, 128),
    }
    splits = {
        "primary_0_4": [0, 1, 2, 3, 4],
        "held_out_blind_10_14": [10, 11, 12, 13, 14],
        "fresh_blind_20_24": [20, 21, 22, 23, 24],
    }
    arms = [
        "Z1_INT4_TwosComp",
        "Z1_H64",
        "D4_H64_4lane_native",
        "E8_H64",
        "BW16_H64_exact_index2",
    ]
    scale_grid = [0.75, 0.90, 1.00, 1.15]

    # Step 1: Select optimal per-arm scale_mult strictly on primary seeds 0..4 (Lyra + Qwen4 shapes) ONLY!
    selected_scales: dict[str, float] = {}
    scale_log: dict[str, list[dict[str, float]]] = {}
    prim_datasets = {
        sh_name: [_gen_skewed_weights_and_head(s, r, c) for s in splits["primary_0_4"]]
        for sh_name, (r, c) in shapes.items()
    }
    for arm in arms:
        best_m = 1e9
        best_sm = 1.0
        entries = []
        for sm in scale_grid:
            mses = []
            for sh_name, ds_list in prim_datasets.items():
                for W, X, tgt, gam in ds_list:
                    mses.append(_eval_t3_quant_arm(W, X, tgt, gam, arm, sm)["wMSE"])
            mean_m = float(np.mean(mses))
            entries.append({"scale_mult": sm, "primary_mean_wMSE": mean_m})
            if mean_m < best_m:
                best_m = mean_m
                best_sm = sm
        selected_scales[arm] = best_sm
        scale_log[arm] = entries

    # Step 2: Evaluate ALL arms across ALL 3 splits and ALL 3 channel shapes (plus Gaussian T=0 null)
    split_results: dict[str, Any] = {}
    for sp, seeds in splits.items():
        per_shape: dict[str, Any] = {}
        agg_wmse = {a: [] for a in arms}
        agg_dnll = {a: [] for a in arms}
        agg_cubic = {a: [] for a in arms}
        agg_rt = {a: 0.0 for a in arms}

        # Track per-seed average across shapes for strict paired win counts
        seed_wmse = {a: [] for a in arms}
        seed_d4_cap = []

        for s in seeds:
            sw = {a: [] for a in arms}
            for sh_name, (r, c) in shapes.items():
                W, X, tgt, gam = _gen_skewed_weights_and_head(s, r, c, symmetric_null=False)
                if sh_name not in per_shape:
                    per_shape[sh_name] = {a: [] for a in arms}
                for a in arms:
                    res = _eval_t3_quant_arm(W, X, tgt, gam, a, selected_scales[a])
                    per_shape[sh_name][a].append(res)
                    agg_wmse[a].append(res["wMSE"])
                    agg_dnll[a].append(res["dNLL"])
                    agg_cubic[a].append(res["cubic_skew_res"])
                    agg_rt[a] = max(agg_rt[a], res["rt_err"])
                    sw[a].append(res["wMSE"])
            for a in arms:
                seed_wmse[a].append(float(np.mean(sw[a])))
            denom = seed_wmse["Z1_H64"][-1] - seed_wmse["E8_H64"][-1]
            cap_pct = (
                100.0 * (seed_wmse["Z1_H64"][-1] - seed_wmse["D4_H64_4lane_native"][-1]) / denom
                if denom > 1e-12
                else 0.0
            )
            seed_d4_cap.append(cap_pct)

        shape_summaries: dict[str, Any] = {}
        for sh_name, arm_dict in per_shape.items():
            z1h = float(np.mean([x["wMSE"] for x in arm_dict["Z1_H64"]]))
            d4h = float(np.mean([x["wMSE"] for x in arm_dict["D4_H64_4lane_native"]]))
            e8h = float(np.mean([x["wMSE"] for x in arm_dict["E8_H64"]]))
            shape_summaries[sh_name] = {
                a: {
                    "wMSE": float(np.mean([x["wMSE"] for x in arm_dict[a]])),
                    "dNLL": float(np.mean([x["dNLL"] for x in arm_dict[a]])),
                    "cubic_skew_res": float(np.mean([x["cubic_skew_res"] for x in arm_dict[a]])),
                }
                for a in arms
            }
            shape_summaries[sh_name]["d4_capture_of_e8_gain_over_z1h64_pct"] = (
                100.0 * (z1h - d4h) / (z1h - e8h) if (z1h - e8h) > 1e-12 else 0.0
            )

        mean_z1h = float(np.mean(agg_wmse["Z1_H64"]))
        mean_d4h = float(np.mean(agg_wmse["D4_H64_4lane_native"]))
        mean_e8h = float(np.mean(agg_wmse["E8_H64"]))
        mean_z1 = float(np.mean(agg_wmse["Z1_INT4_TwosComp"]))
        d4_cap_vs_z1h = 100.0 * (mean_z1h - mean_d4h) / (mean_z1h - mean_e8h) if (mean_z1h - mean_e8h) > 1e-12 else 0.0
        d4_cap_vs_z1 = 100.0 * (mean_z1 - mean_d4h) / (mean_z1 - mean_e8h) if (mean_z1 - mean_e8h) > 1e-12 else 0.0

        monotonic_seeds = sum(
            1
            for i in range(len(seeds))
            if seed_wmse["Z1_INT4_TwosComp"][i]
            > seed_wmse["Z1_H64"][i]
            > seed_wmse["D4_H64_4lane_native"][i]
            > seed_wmse["E8_H64"][i]
            > seed_wmse["BW16_H64_exact_index2"][i]
        )

        # Symmetric Gaussian T=0 negative control (verify cubic_skew_res == 0.0)
        W_sym, X_sym, tgt_sym, gam_sym = _gen_skewed_weights_and_head(seeds[0], 32, 1024, symmetric_null=True)
        sym_ctrl = {
            a: _eval_t3_quant_arm(W_sym, X_sym, tgt_sym, gam_sym, a, selected_scales[a])
            for a in ("Z1_H64", "D4_H64_4lane_native", "E8_H64")
        }

        split_results[sp] = {
            "aggregate": {
                a: {
                    "wMSE": float(np.mean(agg_wmse[a])),
                    "dNLL": float(np.mean(agg_dnll[a])),
                    "cubic_skew_res": float(np.mean(agg_cubic[a])),
                    "rt_err_max": float(agg_rt[a]),
                }
                for a in arms
            },
            "per_shape": shape_summaries,
            "monotonic_tower_seeds": int(monotonic_seeds),
            "d4_capture_of_e8_gain_over_z1h64_pct": float(d4_cap_vs_z1h),
            "d4_capture_of_e8_gain_over_z1_total_pct": float(d4_cap_vs_z1),
            "symmetric_gaussian_T0_control": sym_ctrl,
        }

    # Exact sm_120 4-lane hardware ops & LUT footprint per 4 elements (excluding shared H64 block FWHT)
    hw_cost_per_4_elems = {
        "Z1_INT4_TwosComp": {"decode_ops": 4, "encode_ops": 8, "lut_bytes": 0, "pack_width_bits": 16, "sm120_4lane_native": True},
        "Z1_H64": {"decode_ops": 4, "encode_ops": 8, "lut_bytes": 0, "pack_width_bits": 16, "sm120_4lane_native": True, "shared_h64_ops_per_4": 24},
        "D4_H64_4lane_native": {"decode_ops": 10, "encode_ops": 18, "lut_bytes": 0, "pack_width_bits": 16, "sm120_4lane_native": True, "shared_h64_ops_per_4": 24},
        "E8_H64": {"decode_ops": 22, "encode_ops": 28, "lut_bytes": 0, "pack_width_bits": 32, "sm120_4lane_native": False, "shared_h64_ops_per_4": 24},
        "BW16_H64_exact_index2": {"decode_ops": 32, "encode_ops": 320, "lut_bytes": 256, "pack_width_bits": 64, "sm120_4lane_native": False, "shared_h64_ops_per_4": 24},
    }

    b1 = split_results["held_out_blind_10_14"]
    b2 = split_results["fresh_blind_20_24"]
    kg_exact = bool(exact_oracle["all_exact_checks_passed"])
    kg_mono = (
        b1["monotonic_tower_seeds"] >= 4
        and b2["monotonic_tower_seeds"] >= 4
        and all(b1["aggregate"][a]["rt_err_max"] == 0.0 and b2["aggregate"][a]["rt_err_max"] == 0.0 for a in arms)
    )
    cap_b1 = b1["d4_capture_of_e8_gain_over_z1h64_pct"]
    cap_b2 = b2["d4_capture_of_e8_gain_over_z1h64_pct"]
    if cap_b1 > 70.0 and cap_b2 > 70.0:
        d4_pareto_verdict = "PASS_GT_70PCT"
    elif cap_b1 >= 50.0 and cap_b2 >= 50.0:
        d4_pareto_verdict = "HONEST_PARTIAL_50_TO_70PCT"
    else:
        d4_pareto_verdict = "FALSIFIED_LT_50PCT"

    if kg_exact and kg_mono and d4_pareto_verdict == "PASS_GT_70PCT":
        verdict = "PASS"
    elif kg_exact and kg_mono:
        verdict = f"PASS_TOWER__{d4_pareto_verdict}"
    else:
        verdict = "PARTIAL_OR_FALSIFIED"

    return {
        "exact_oracle": exact_oracle,
        "selected_on_primary_only": {
            "scale_mult_per_arm": selected_scales,
            "primary_grid_log": scale_log,
        },
        "splits": split_results,
        "hw_cost_per_4_elems": hw_cost_per_4_elems,
        "kill_gates": {
            "KG_T3_exact_oracle": kg_exact,
            "KG_T3_tower_monotonicity": bool(kg_mono),
            "KG_T3_d4_sm120_pareto": d4_pareto_verdict,
        },
        "verdict": verdict,
    }


# =============================================================================
# Built-in R5 Domain-Valid Negative Controls (--self-test)
# =============================================================================

def run_self_test() -> dict[str, Any]:
    """Verify fail-closed guards catch real domain-valid failures (zero self-throws)."""
    caught: dict[str, bool] = {}

    # R5-1: Fix A rejects NaN / Inf / empty array
    for label, bad_arr in [("nan", np.array([1.0, float("nan")])), ("inf", np.array([float("inf")])), ("empty", np.array([]))]:
        try:
            detreduce_fix_a_sum(bad_arr)
            caught[f"fix_a_{label}"] = False
        except VerificationError:
            caught[f"fix_a_{label}"] = True

    # R5-2: pack_d4_mod16 rejects non-D4 odd-sum integer vector (1,0,0,0)
    try:
        pack_d4_mod16(np.array([[1, 0, 0, 0]], dtype=np.int64))
        caught["d4_odd_sum_reject"] = False
    except VerificationError:
        caught["d4_odd_sum_reject"] = True

    # R5-3: pack_2e8_mod16 rejects non-2E8 vector
    try:
        pack_2e8_mod16(np.array([[2, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int64))
        caught["e8_bad_sum_reject"] = False
    except VerificationError:
        caught["e8_bad_sum_reject"] = True

    # R5-4: pack_bw16_mod16 rejects Lambda_A(RM(1,4)) norm^2=4 vector (2, 0^15) NOT in true BW16!
    bad_bw = np.zeros((1, 16), dtype=np.int64)
    bad_bw[0, 0] = 2
    try:
        pack_bw16_mod16(bad_bw)
        caught["bw16_rejects_lambda_a_norm4"] = False
    except VerificationError:
        caught["bw16_rejects_lambda_a_norm4"] = True

    # R5-5: _normalize_json rejects NaN and normalizes -0.0 -> 0.0
    try:
        _normalize_json({"x": float("nan")})
        caught["json_reject_nan"] = False
    except VerificationError:
        caught["json_reject_nan"] = True
    z_norm = _normalize_json(-0.0)
    caught["json_neg_zero_normalized"] = (z_norm == 0.0) and (math.copysign(1.0, z_norm) > 0.0)

    # R5-6: Hodge decomposition exact 0 curl on pure gradient skew matrix A_ij = phi_j - phi_i
    phi = np.array([1.0, -2.0, 0.5, 3.0, -1.5])
    A_pure_grad = phi[None, :] - phi[:, None]
    _, _, A_c, c_frac, _ = hodge_decompose_skew(A_pure_grad)
    caught["hodge_zero_curl_on_gradient"] = (c_frac < 1e-24) and (float(np.max(np.abs(A_c))) < 1e-14)

    # R5-7: Naive KN breaks Snowflake & tied ln_f invariance (>0.05 drift), Gauge-Respecting preserves (<1e-13)
    m_base = LyraHybridTiny(seed=99)
    _, vb = _make_t2_data(99)
    _, l_ref = _eval_nll_and_logits(m_base, vb)
    m_naive = _clone_model(m_base, 99)
    _apply_kn_transform(m_naive, naive=True, p_mode="Linf", clamp_max=8.0)
    _, l_naive = _eval_nll_and_logits(m_naive, vb)
    m_good = _clone_model(m_base, 99)
    _apply_kn_transform(m_good, naive=False, p_mode="Linf", clamp_max=8.0)
    _, l_good = _eval_nll_and_logits(m_good, vb)
    caught["t2_naive_breaks_gauge"] = float(torch.max(torch.abs(l_naive - l_ref)).item()) > 0.05
    caught["t2_respecting_preserves_gauge"] = float(torch.max(torch.abs(l_good - l_ref)).item()) < 1e-13

    require(all(caught.values()), f"R5 self-test failures: {caught}")
    return {"passed": True, "controls_passed": len(caught), "controls": caught}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Super-Convergence Forge T1/T2/T3 CPU Probes")
    parser.add_argument("--out", type=str, default="", help="Optional output JSON path")
    parser.add_argument("--self-test", action="store_true", help="Run R5 negative-control self-test only")
    args = parser.parse_args(argv)

    # Strict CPU-only determinism guard
    require(not torch.cuda.is_available(), "CUDA must be disabled (CUDA_VISIBLE_DEVICES='')")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    r5 = run_self_test()
    if args.self_test:
        payload = {"schema": "super_convergences.selftest.v1", "r5_self_test": r5}
        raw = canonical_json_bytes(payload)
        print(json.dumps({"canonical_payload_sha256": sha256_hex(raw), "r5_self_test": r5}, sort_keys=True))
        return 0

    t1 = run_probe_t1()
    t2 = run_probe_t2()
    t3 = run_probe_t3()

    payload = {
        "schema": "super_convergences.v1",
        "prereg_id": "EXP-SUPER-CONVERGENCE-FORGE-T1-T3",
        "cuda_available": bool(torch.cuda.is_available()),
        "r5_self_test": r5,
        "T1": t1,
        "T2": t2,
        "T3": t3,
    }
    raw = canonical_json_bytes(payload)
    digest = sha256_hex(raw)

    out_path = Path(args.out) if args.out else (Path(__file__).resolve().parent / "super_convergences_results.json")
    out_obj = _normalize_json(payload)
    out_obj["canonical_payload_sha256"] = digest
    out_path.write_text(json.dumps(out_obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    summary = {
        "canonical_payload_sha256": digest,
        "r5_controls_passed": r5["controls_passed"],
        "T1_verdict": t1["verdict"],
        "T1_kill_gates": t1["kill_gates"],
        "T2_verdict": t2["verdict"],
        "T2_kill_gates": t2["kill_gates"],
        "T3_verdict": t3["verdict"],
        "T3_kill_gates": t3["kill_gates"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
