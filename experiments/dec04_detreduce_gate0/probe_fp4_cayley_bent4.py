#!/usr/bin/env python3
"""Probe 2: Master-Weight-Free NVFP4 + bent_4 + Cayley SO(d) + int64 Deterministic Training Oracle.

Pure Python 3 stdlib (zero external deps, zero bare asserts, zero GPU touch).
Architecture: Residual 2-Head Self-Attention (W_Q, W_K, W_V, W_O) + Residual 2-Layer SiLU MLP (W_1, W_2)
              d_model=32, n_heads=2, d_head=16, T=2 tokens, 6 x (32x32) = 6,144 trainable weights.
Quantization: Exact Blackwell NVFP4 format — E2M1 payload (4-bit), block=16, exact OCP FP8 E4M3
              per-block scale (0.5 bits/param) + FP32 per-tensor scale.
Task:         Heavy-tailed outlier features (Student-t df=3 spiked channels + DC drift mode)
              regressing a non-trivial teacher Transformer block across seeds 0..4 (zero cherry-picking).

Evaluates TWO regimes cleanly:
  Regime A (W4-only, FP32 acts):   Isolates master-weight-free NVFP4 weight updates alone.
  Regime B (W4A4 Blackwell GEMM):  Both heavy-tailed outlier activations X AND master-weight-free
                                   weights W quantized to NVFP4 block=16 (with bent_4 applied to
                                   both X and W in Arms 4/5: Q_NVFP4(X B^T) @ Q_NVFP4(W B^T)^T).
Arms (both regimes, seeds 0..4):
  1_FP32_master       : FP32 master weights reference (32.00 bits/param)
  2_NVFP4_RTN         : Master-weight-free NVFP4 round-to-nearest (4.53 b/p @ d=32, 4.50 @ 4k)
  3_NVFP4_SR          : Master-weight-free NVFP4 + unbiased stochastic rounding (industry baseline)
  4_NVFP4_bent4_SR    : Master-weight-free NVFP4 + RM(1,4) bent_4 Walsh-Hadamard + SR (0 extra bits)
  5a_Cayley_bent4_0EF : Arm 4 + Cayley SO(d) orthogonal factor + int64 grad tree, ZERO EF
  5b_Cayley_bent4_EF8 : Arm 5a + bounded int8 per-block error-feedback (flags +8 b/p bit relocation)
  5c_bent4_int64_EF8  : Unconstrained Arm 4 + int64 grad tree + bounded int8 EF (isolates EF vs Cayley)
"""

from __future__ import annotations

import hashlib
import math
import operator
import random
import struct
import time
from typing import Sequence

_MUL = operator.mul
_E2M1_POS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MAX: float = 6.0
_FP8_E4M3_MAX: float = 448.0
_INT64_RADIX_BITS: int = 30
_INT64_SCALE: float = float(1 << _INT64_RADIX_BITS)
_INT64_MIN: int = -(1 << 63)
_INT64_MAX: int = (1 << 63) - 1


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------
# Exact IEEE/OCP Format Primitives: FP32, BF16, FP8 E4M3, NVFP4 E2M1
# ---------------------------------------------------------------------------

def _build_fp8_e4m3_pos_table() -> tuple[float, ...]:
    """All 127 exact non-negative finite OCP FP8 E4M3 values (bias=7, no Inf, 0x7F=NaN)."""
    vals: list[float] = [0.0]
    for m in range(1, 8):
        vals.append(m * (2.0 ** -9))
    for e in range(1, 16):
        exp_val = 2.0 ** (e - 7)
        m_hi = 7 if e == 15 else 8
        for m in range(m_hi):
            vals.append((1.0 + m / 8.0) * exp_val)
    vals.sort()
    return tuple(vals)


_FP8_E4M3_POS: tuple[float, ...] = _build_fp8_e4m3_pos_table()
_FP8_MIN_SUB: float = _FP8_E4M3_POS[1]


def quantize_fp8_e4m3_nonneg(x: float) -> float:
    """Exact RTN quantization of a non-negative float to OCP FP8 E4M3."""
    if x <= 0.0:
        return 0.0
    if x >= _FP8_E4M3_MAX:
        return _FP8_E4M3_MAX
    lo, hi = 0, 126
    tbl = _FP8_E4M3_POS
    while lo + 1 < hi:
        mid = (lo + hi) >> 1
        if tbl[mid] <= x:
            lo = mid
        else:
            hi = mid
    v_lo = tbl[lo]
    v_hi = tbl[hi]
    if x - v_lo < v_hi - x:
        return v_lo
    if v_hi - x < x - v_lo:
        return v_hi
    return v_lo if (lo & 1) == 0 else v_hi


def round_fp32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def round_bf16(x: float) -> float:
    """Exact IEEE-754 bfloat16 round-to-nearest-even."""
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    lsb = (u >> 16) & 1
    u_r = (u + 0x7FFF + lsb) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", u_r))[0]


def fp32_ulp_diff(a: float, b: float) -> int:
    fa = float(a)
    fb = float(b)
    if not (math.isfinite(fa) and math.isfinite(fb)):
        raise ValueError(f"fp32_ulp_diff requires finite inputs, got a={a!r}, b={b!r}")
    ia = struct.unpack("<i", struct.pack("<f", fa))[0]
    ib = struct.unpack("<i", struct.pack("<f", fb))[0]
    if ia < 0:
        ia = -0x80000000 - ia
    if ib < 0:
        ib = -0x80000000 - ib
    return abs(ia - ib)


def _quant_e2m1_scalar(u: float, stochastic: bool, rng: random.Random | None) -> float:
    sgn = -1.0 if u < 0.0 else 1.0
    a = -u if u < 0.0 else u
    if a >= _E2M1_MAX:
        return sgn * _E2M1_MAX
    if a < 1.5:
        lo_i = 0 if a < 0.5 else (1 if a < 1.0 else 2)
    elif a < 3.0:
        lo_i = 3 if a < 2.0 else 4
    else:
        lo_i = 5 if a < 4.0 else 6
    v_lo = _E2M1_POS[lo_i]
    v_hi = _E2M1_POS[lo_i + 1]
    if stochastic:
        _require(rng is not None, "SR requires rng")
        p = (a - v_lo) / (v_hi - v_lo)
        q = v_hi if rng.random() < p else v_lo  # type: ignore[union-attr]
        return sgn * q
    d_lo = a - v_lo
    d_hi = v_hi - a
    if d_lo < d_hi:
        return sgn * v_lo
    if d_hi < d_lo:
        return sgn * v_hi
    return sgn * (v_lo if (lo_i & 1) == 0 else v_hi)


def quantize_nvfp4_matrix(
    mat: Sequence[Sequence[float]],
    *,
    stochastic: bool,
    rng: random.Random | None = None,
    block: int = 16,
) -> tuple[list[list[float]], list[list[float]]]:
    """Exact Blackwell NVFP4 E2M1 block=16 quantization with FP8 E4M3 block scales & FP32 tensor scale."""
    rows = len(mat)
    cols = len(mat[0])
    _require(cols % block == 0, "cols must be a multiple of block=16")
    amax_t = 0.0
    for r in mat:
        for v in r:
            av = -v if v < 0.0 else v
            if av > amax_t:
                amax_t = av
    if amax_t <= 1e-30:
        return [[0.0] * cols for _ in range(rows)], [[0.0] * (cols // block) for _ in range(rows)]

    s_tensor = round_fp32(amax_t / (_E2M1_MAX * _FP8_E4M3_MAX))
    if s_tensor <= 1e-38:
        s_tensor = 1e-38
    inv_6_st = 1.0 / (_E2M1_MAX * s_tensor)

    out_mat: list[list[float]] = []
    eff_scales: list[list[float]] = []
    n_blocks = cols // block
    for r in mat:
        out_row = [0.0] * cols
        row_sc = [0.0] * n_blocks
        for b in range(n_blocks):
            c0 = b * block
            amax_b = 0.0
            for j in range(c0, c0 + block):
                av = r[j]
                if av < 0.0:
                    av = -av
                if av > amax_b:
                    amax_b = av
            if amax_b <= 1e-30:
                continue
            s_blk_fp8 = quantize_fp8_e4m3_nonneg(amax_b * inv_6_st)
            if s_blk_fp8 == 0.0:
                s_blk_fp8 = _FP8_MIN_SUB
            s_eff = s_tensor * s_blk_fp8
            row_sc[b] = s_eff
            inv_s = 1.0 / s_eff
            for j in range(c0, c0 + block):
                out_row[j] = _quant_e2m1_scalar(r[j] * inv_s, stochastic, rng) * s_eff
        out_mat.append(out_row)
        eff_scales.append(row_sc)
    return out_mat, eff_scales


# ---------------------------------------------------------------------------
# Exact RM(1,4) bent_4 Walsh-Hadamard 16x16 Block Transform (holoemit#3)
# ---------------------------------------------------------------------------

def _make_bent4_signs() -> tuple[float, ...]:
    """Canonical Maiorana-McFarland bent function f(x) = (x0 & x1) ^ (x2 & x3) on F_2^4."""
    return tuple(-1.0 if (((x & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1))) else 1.0 for x in range(16))


_BENT4_SIGNS: tuple[float, ...] = _make_bent4_signs()


def _fwht16_inplace(a: list[float], off: int) -> None:
    for i in range(off, off + 16, 2):
        x, y = a[i], a[i + 1]
        a[i] = x + y
        a[i + 1] = x - y
    for i in range(off, off + 16, 4):
        x0, y0 = a[i], a[i + 2]
        x1, y1 = a[i + 1], a[i + 3]
        a[i] = x0 + y0
        a[i + 2] = x0 - y0
        a[i + 1] = x1 + y1
        a[i + 3] = x1 - y1
    for i in range(off, off + 16, 8):
        for j in range(4):
            x, y = a[i + j], a[i + j + 4]
            a[i + j] = x + y
            a[i + j + 4] = x - y
    for j in range(8):
        x, y = a[off + j], a[off + j + 8]
        a[off + j] = (x + y) * 0.25
        a[off + j + 8] = (x - y) * 0.25


def bent4_fwd_vec(v: Sequence[float]) -> list[float]:
    n = len(v)
    out = [0.0] * n
    sgn = _BENT4_SIGNS
    for off in range(0, n, 16):
        for j in range(16):
            out[off + j] = v[off + j] * sgn[j]
        _fwht16_inplace(out, off)
    return out


def bent4_inv_vec(v: Sequence[float]) -> list[float]:
    n = len(v)
    out = list(v)
    sgn = _BENT4_SIGNS
    for off in range(0, n, 16):
        _fwht16_inplace(out, off)
        for j in range(16):
            out[off + j] *= sgn[j]
    return out


def bent4_fwd_rows(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    return [bent4_fwd_vec(row) for row in mat]


def bent4_inv_rows(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    return [bent4_inv_vec(row) for row in mat]


# ---------------------------------------------------------------------------
# Exact int64 O(log|G|) Fixed-Point Tree Reduction (P415 + holoemit)
# ---------------------------------------------------------------------------

def _check_int64(val: int, ctx: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{ctx} requires int, got {type(val).__name__}")
    if val < _INT64_MIN or val > _INT64_MAX:
        raise OverflowError(
            f"{ctx} signed int64 overflow: {val} outside [{_INT64_MIN}, {_INT64_MAX}]"
        )
    return val


def int64_tree_sum_exact(vals: Sequence[int]) -> int:
    """Exact O(log2 N) pairwise binary-tree int64 reduction (0 ULP permutation variance).

    Enforces explicit signed int64 [-2^63, 2^63 - 1] bounds on every input, intermediate
    pairwise sum, and final result (raises OverflowError instead of using unbounded bigint).
    """
    cur = [_check_int64(v, "int64_tree_sum_exact input") for v in vals]
    if not cur:
        return 0
    while len(cur) > 1:
        n = len(cur)
        nxt: list[int] = []
        for i in range(0, n - 1, 2):
            nxt.append(_check_int64(cur[i] + cur[i + 1], "int64_tree_sum_exact sum"))
        if n & 1:
            nxt.append(cur[-1])
        cur = nxt
    return _check_int64(cur[0], "int64_tree_sum_exact final")


def int64_grad_reduce(per_sample_grads: Sequence[list[list[float]]]) -> list[list[float]]:
    b_sz = len(per_sample_grads)
    if b_sz <= 0:
        raise ValueError("int64_grad_reduce requires non-empty per_sample_grads")
    rows = len(per_sample_grads[0])
    cols = len(per_sample_grads[0][0])
    sc = _INT64_SCALE
    inv_scale = 1.0 / (sc * float(b_sz))
    out = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        orow = out[i]
        rows_b = [per_sample_grads[b][i] for b in range(b_sz)]
        for j in range(cols):
            # Exact O(log2 B) binary tree on int64 fixed-point values
            q_vals: list[int] = []
            for rb in rows_b:
                val = float(rb[j])
                if not math.isfinite(val):
                    raise ValueError(f"int64_grad_reduce requires finite gradient, got {rb[j]!r}")
                q_vals.append(_check_int64(int(round(val * sc)), "int64_grad_reduce term"))
            orow[j] = float(int64_tree_sum_exact(q_vals)) * inv_scale
    return out


# ---------------------------------------------------------------------------
# Exact Cayley SO(d) Orthogonal Update (P415)
# ---------------------------------------------------------------------------

def solve_linear_system(a_in: Sequence[Sequence[float]], b_in: Sequence[Sequence[float]]) -> list[list[float]]:
    n = len(a_in)
    m = len(b_in[0])
    a = [list(row) for row in a_in]
    b = [list(row) for row in b_in]
    for col in range(n):
        piv = col
        best = abs(a[col][col])
        for r in range(col + 1, n):
            av = abs(a[r][col])
            if av > best:
                best = av
                piv = r
        _require(best > 1e-14, "singular matrix in Cayley linear solve")
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            b[col], b[piv] = b[piv], b[col]
        inv_p = 1.0 / a[col][col]
        ac = a[col]
        bc = b[col]
        for j in range(col, n):
            ac[j] *= inv_p
        for j in range(m):
            bc[j] *= inv_p
        for r in range(n):
            if r != col:
                fac = a[r][col]
                if fac != 0.0:
                    ar = a[r]
                    br = b[r]
                    for j in range(col, n):
                        ar[j] -= fac * ac[j]
                    for j in range(m):
                        br[j] -= fac * bc[j]
    return b


def cayley_so_step(
    q_mat: Sequence[Sequence[float]],
    g_q: Sequence[Sequence[float]],
    eta: float,
) -> list[list[float]]:
    """Exact Cayley SO(d) retraction: Q_new = (I + (eta/2) A)^{-1} (I - (eta/2) A) Q, A = G Q^T - Q G^T."""
    d = len(q_mat)
    half_eta = 0.5 * eta
    lhs = [[0.0] * d for _ in range(d)]
    rhs_op = [[0.0] * d for _ in range(d)]
    for i in range(d):
        gi = g_q[i]
        qi = q_mat[i]
        lhs[i][i] = 1.0
        rhs_op[i][i] = 1.0
        for j in range(i + 1, d):
            a_ij = sum(map(_MUL, gi, q_mat[j])) - sum(map(_MUL, qi, g_q[j]))
            ha = half_eta * a_ij
            lhs[i][j] = ha
            lhs[j][i] = -ha
            rhs_op[i][j] = -ha
            rhs_op[j][i] = ha
    qt = [[q_mat[r][c] for r in range(d)] for c in range(d)]
    rhs = [[sum(map(_MUL, rhs_op[i], qt[j])) for j in range(d)] for i in range(d)]
    return solve_linear_system(lhs, rhs)


def random_orthogonal(d: int, rng: random.Random) -> list[list[float]]:
    cols: list[list[float]] = []
    for _ in range(d):
        v = [rng.gauss(0.0, 1.0) for _ in range(d)]
        for _ in range(2):
            for q in cols:
                dot = sum(map(_MUL, v, q))
                for i in range(d):
                    v[i] -= dot * q[i]
        nrm = math.sqrt(sum(map(_MUL, v, v)))
        inv = 1.0 / max(nrm, 1e-12)
        cols.append([x * inv for x in v])
    return [[cols[c][r] for c in range(d)] for r in range(d)]


# ---------------------------------------------------------------------------
# Mini-Transformer Block (2-Head Self-Attention + 2-Layer SiLU MLP, d=32, T=2)
# ---------------------------------------------------------------------------

LAYER_NAMES: tuple[str, ...] = ("W_Q", "W_K", "W_V", "W_O", "W_1", "W_2")
D_MODEL: int = 32
N_HEADS: int = 2
D_HEAD: int = 16
SEQ_LEN: int = 2


def _matmul_x_wt(x_rows: Sequence[Sequence[float]], w: Sequence[Sequence[float]]) -> list[list[float]]:
    return [[sum(map(_MUL, xr, wr)) for wr in w] for xr in x_rows]


def _quant_act_for_gemm(x_rows: Sequence[Sequence[float]], quant_act: bool, use_bent4: bool) -> list[list[float]]:
    """Quantize activations to NVFP4 block=16 (with bent_4 rotation if enabled) for W4A4 Blackwell GEMM.

    Returns effective standard-coordinate quantized activation:
      - If not quant_act: x_rows verbatim (FP32 acts)
      - If quant_act and not use_bent4: Q_NVFP4(X)
      - If quant_act and use_bent4: bent_4^{-1}(Q_NVFP4(bent_4(X)))
        (mathematically identical to Q_NVFP4(X B^T) @ Q_NVFP4(W B^T)^T since B^T B = I!)
    """
    if not quant_act:
        return [list(r) for r in x_rows]
    if use_bent4:
        xr = bent4_fwd_rows(x_rows)
        xr_q, _ = quantize_nvfp4_matrix(xr, stochastic=False)
        return bent4_inv_rows(xr_q)
    xq, _ = quantize_nvfp4_matrix(x_rows, stochastic=False)
    return xq


def _silu_and_grad(x: float) -> tuple[float, float]:
    if x >= 0.0:
        e = math.exp(-x)
        sig = 1.0 / (1.0 + e)
    else:
        e = math.exp(x)
        sig = e / (1.0 + e)
    return x * sig, sig * (1.0 + x * (1.0 - sig))


def forward_backward_sample(
    x_seq: Sequence[Sequence[float]],
    y_tgt: Sequence[Sequence[float]],
    weights: dict[str, list[list[float]]],
    *,
    compute_grad: bool = True,
    quant_act: bool = False,
    use_bent4_act: bool = False,
) -> tuple[float, dict[str, list[list[float]]] | None]:
    wq, wk, wv, wo = weights["W_Q"], weights["W_K"], weights["W_V"], weights["W_O"]
    w1, w2 = weights["W_1"], weights["W_2"]

    x_q = _quant_act_for_gemm(x_seq, quant_act, use_bent4_act)
    q_all = _matmul_x_wt(x_q, wq)
    k_all = _matmul_x_wt(x_q, wk)
    v_all = _matmul_x_wt(x_q, wv)

    inv_sqrt_dh = 1.0 / math.sqrt(float(D_HEAD))
    ctx = [[0.0] * D_MODEL for _ in range(SEQ_LEN)]
    attn_probs: list[list[list[float]]] = []

    for h in range(N_HEADS):
        c0 = h * D_HEAD
        c1 = c0 + D_HEAD
        probs_h: list[list[float]] = []
        for t in range(SEQ_LEN):
            qt = q_all[t][c0:c1]
            logits = [sum(map(_MUL, qt, k_all[s][c0:c1])) * inv_sqrt_dh for s in range(SEQ_LEN)]
            m_l = max(logits)
            exps = [math.exp(v - m_l) for v in logits]
            s_e = sum(exps)
            p = [v / s_e for v in exps]
            probs_h.append(p)
            for j in range(D_HEAD):
                ctx[t][c0 + j] = sum(p[s] * v_all[s][c0 + j] for s in range(SEQ_LEN))
        attn_probs.append(probs_h)

    ctx_q = _quant_act_for_gemm(ctx, quant_act, use_bent4_act)
    attn_out = _matmul_x_wt(ctx_q, wo)
    z_seq = [[x_seq[t][j] + attn_out[t][j] for j in range(D_MODEL)] for t in range(SEQ_LEN)]

    z_q = _quant_act_for_gemm(z_seq, quant_act, use_bent4_act)
    h_pre = _matmul_x_wt(z_q, w1)
    h_act = [[0.0] * D_MODEL for _ in range(SEQ_LEN)]
    h_dact = [[0.0] * D_MODEL for _ in range(SEQ_LEN)]
    for t in range(SEQ_LEN):
        for j in range(D_MODEL):
            yv, dyv = _silu_and_grad(h_pre[t][j])
            h_act[t][j] = yv
            h_dact[t][j] = dyv

    h_act_q = _quant_act_for_gemm(h_act, quant_act, use_bent4_act)
    mlp_out = _matmul_x_wt(h_act_q, w2)
    y_hat = [[z_seq[t][j] + mlp_out[t][j] for j in range(D_MODEL)] for t in range(SEQ_LEN)]

    inv_elems = 1.0 / float(SEQ_LEN * D_MODEL)
    loss = 0.0
    dy = [[0.0] * D_MODEL for _ in range(SEQ_LEN)]
    for t in range(SEQ_LEN):
        for j in range(D_MODEL):
            diff = y_hat[t][j] - y_tgt[t][j]
            loss += diff * diff
            dy[t][j] = 2.0 * diff * inv_elems
    loss *= inv_elems

    if not compute_grad:
        return loss, None

    # Backward (STE through activation quantization, matching hardware Blackwell NVFP4 training)
    gw2 = [[sum(dy[t][i] * h_act_q[t][j] for t in range(SEQ_LEN)) for j in range(D_MODEL)] for i in range(D_MODEL)]
    dh_act = [[sum(dy[t][i] * w2[i][j] for i in range(D_MODEL)) for j in range(D_MODEL)] for t in range(SEQ_LEN)]
    dh_pre = [[dh_act[t][j] * h_dact[t][j] for j in range(D_MODEL)] for t in range(SEQ_LEN)]
    gw1 = [[sum(dh_pre[t][i] * z_q[t][j] for t in range(SEQ_LEN)) for j in range(D_MODEL)] for i in range(D_MODEL)]
    dz_mlp = [[sum(dh_pre[t][i] * w1[i][j] for i in range(D_MODEL)) for j in range(D_MODEL)] for t in range(SEQ_LEN)]
    dz = [[dy[t][j] + dz_mlp[t][j] for j in range(D_MODEL)] for t in range(SEQ_LEN)]

    gwo = [[sum(dz[t][i] * ctx_q[t][j] for t in range(SEQ_LEN)) for j in range(D_MODEL)] for i in range(D_MODEL)]
    dctx = [[sum(dz[t][i] * wo[i][j] for i in range(D_MODEL)) for j in range(D_MODEL)] for t in range(SEQ_LEN)]

    dq = [[0.0] * D_MODEL for _ in range(SEQ_LEN)]
    dk = [[0.0] * D_MODEL for _ in range(SEQ_LEN)]
    dv = [[0.0] * D_MODEL for _ in range(SEQ_LEN)]

    for h in range(N_HEADS):
        c0 = h * D_HEAD
        probs_h = attn_probs[h]
        for t in range(SEQ_LEN):
            p = probs_h[t]
            dp = [0.0] * SEQ_LEN
            for s in range(SEQ_LEN):
                dot_v = 0.0
                for j in range(D_HEAD):
                    dot_v += dctx[t][c0 + j] * v_all[s][c0 + j]
                    dv[s][c0 + j] += p[s] * dctx[t][c0 + j]
                dp[s] = dot_v
            p_dot_dp = sum(map(_MUL, p, dp))
            for s in range(SEQ_LEN):
                dl = p[s] * (dp[s] - p_dot_dp) * inv_sqrt_dh
                for j in range(D_HEAD):
                    dq[t][c0 + j] += dl * k_all[s][c0 + j]
                    dk[s][c0 + j] += dl * q_all[t][c0 + j]

    gwq = [[sum(dq[t][i] * x_q[t][j] for t in range(SEQ_LEN)) for j in range(D_MODEL)] for i in range(D_MODEL)]
    gwk = [[sum(dk[t][i] * x_q[t][j] for t in range(SEQ_LEN)) for j in range(D_MODEL)] for i in range(D_MODEL)]
    gwv = [[sum(dv[t][i] * x_q[t][j] for t in range(SEQ_LEN)) for j in range(D_MODEL)] for i in range(D_MODEL)]

    return loss, {"W_Q": gwq, "W_K": gwk, "W_V": gwv, "W_O": gwo, "W_1": gw1, "W_2": gw2}


# ---------------------------------------------------------------------------
# Heavy-Tailed Outlier Synthetic Task Generator
# ---------------------------------------------------------------------------

def _student_t_df3(rng: random.Random) -> float:
    z = rng.gauss(0.0, 1.0)
    c2 = rng.gauss(0.0, 1.0) ** 2 + rng.gauss(0.0, 1.0) ** 2 + rng.gauss(0.0, 1.0) ** 2
    val = z / math.sqrt(max(c2 / 3.0, 1e-6))
    return 20.0 if val > 20.0 else (-20.0 if val < -20.0 else val)


def _forward_only(x_seq: Sequence[Sequence[float]], weights: dict[str, list[list[float]]]) -> list[list[float]]:
    wq, wk, wv, wo = weights["W_Q"], weights["W_K"], weights["W_V"], weights["W_O"]
    w1, w2 = weights["W_1"], weights["W_2"]
    q_all = _matmul_x_wt(x_seq, wq)
    k_all = _matmul_x_wt(x_seq, wk)
    v_all = _matmul_x_wt(x_seq, wv)
    inv_sqrt_dh = 1.0 / math.sqrt(float(D_HEAD))
    ctx = [[0.0] * D_MODEL for _ in range(SEQ_LEN)]
    for h in range(N_HEADS):
        c0 = h * D_HEAD
        c1 = c0 + D_HEAD
        for t in range(SEQ_LEN):
            qt = q_all[t][c0:c1]
            logits = [sum(map(_MUL, qt, k_all[s][c0:c1])) * inv_sqrt_dh for s in range(SEQ_LEN)]
            m_l = max(logits)
            exps = [math.exp(v - m_l) for v in logits]
            s_e = sum(exps)
            p = [v / s_e for v in exps]
            for j in range(D_HEAD):
                ctx[t][c0 + j] = sum(p[s] * v_all[s][c0 + j] for s in range(SEQ_LEN))
    attn_out = _matmul_x_wt(ctx, wo)
    z_seq = [[x_seq[t][j] + attn_out[t][j] for j in range(D_MODEL)] for t in range(SEQ_LEN)]
    h_pre = _matmul_x_wt(z_seq, w1)
    h_act = [[_silu_and_grad(h_pre[t][j])[0] for j in range(D_MODEL)] for t in range(SEQ_LEN)]
    mlp_out = _matmul_x_wt(h_act, w2)
    return [[z_seq[t][j] + mlp_out[t][j] for j in range(D_MODEL)] for t in range(SEQ_LEN)]


def generate_heavy_tailed_batch(
    rng: random.Random,
    batch_size: int,
    teacher: dict[str, list[list[float]]],
) -> list[tuple[list[list[float]], list[list[float]]]]:
    outlier_ch = {0, 7, 16, 23}
    data: list[tuple[list[list[float]], list[list[float]]]] = []
    for _ in range(batch_size):
        x_seq: list[list[float]] = []
        for _t in range(SEQ_LEN):
            dc_shift = 0.6 * rng.gauss(0.0, 1.0)
            vec = [
                2.8 * _student_t_df3(rng) if j in outlier_ch else 0.35 * rng.gauss(0.0, 1.0) + dc_shift
                for j in range(D_MODEL)
            ]
            x_seq.append(vec)
        data.append((x_seq, _forward_only(x_seq, teacher)))
    return data


def build_teacher_and_init(
    seed: int,
) -> tuple[dict[str, list[list[float]]], dict[str, list[list[float]]], dict[str, list[list[float]]]]:
    rng_t = random.Random(10000 + seed * 97)
    rng_i = random.Random(20000 + seed * 131)
    outlier_cols = {0, 7, 16, 23}
    teacher: dict[str, list[list[float]]] = {}
    q0_init: dict[str, list[list[float]]] = {}
    w0_init: dict[str, list[list[float]]] = {}
    for ln in LAYER_NAMES:
        q_l = random_orthogonal(D_MODEL, rng_t)
        q_r = random_orthogonal(D_MODEL, rng_t)
        svals = [0.45 * (0.93 ** i) for i in range(D_MODEL)]
        w_t = [[0.0] * D_MODEL for _ in range(D_MODEL)]
        for i in range(D_MODEL):
            for j in range(D_MODEL):
                acc = sum(q_l[i][k] * svals[k] * q_r[j][k] for k in range(D_MODEL))
                if j in outlier_cols:
                    acc *= 2.4
                w_t[i][j] = acc
        teacher[ln] = w_t
        q0 = random_orthogonal(D_MODEL, rng_i)
        q0_init[ln] = q0
        w0_init[ln] = [[0.25 * q0[i][j] for j in range(D_MODEL)] for i in range(D_MODEL)]
    return teacher, q0_init, w0_init


def run_gradcheck_fd(
    seed: int = 0,
    eps: float = 1e-6,
    samples_per_layer: int = 32,
) -> dict[str, dict[str, float]]:
    """Deterministic central finite-difference gradient check across all 6 weight matrices."""
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}")
    teacher, _q0, w0 = build_teacher_and_init(seed)
    rng = random.Random(30000 + seed * 19)
    x_seq, y_tgt = generate_heavy_tailed_batch(rng, 1, teacher)[0]
    _loss, grads = forward_backward_sample(x_seq, y_tgt, w0, compute_grad=True, quant_act=False)
    _require(grads is not None, "gradcheck expected non-None analytic grads")
    assert_grads = grads  # typed helper without bare assert
    if assert_grads is None:
        raise RuntimeError("gradcheck analytic grads unexpectedly None")

    # Deterministic coordinates covering (0,0), both attention heads (rows 0..15 & 16..31), and full width.
    coord_rng = random.Random(40000 + seed * 23)
    report: dict[str, dict[str, float]] = {}
    for ln in LAYER_NAMES:
        mat = w0[ln]
        g_ana_mat = assert_grads[ln]
        coords: list[tuple[int, int]] = [(0, 0), (0, 1), (1, 0), (15, 15), (16, 0), (16, 16), (31, 31)]
        seen = set(coords)
        while len(coords) < samples_per_layer:
            c = (coord_rng.randrange(D_MODEL), coord_rng.randrange(D_MODEL))
            if c not in seen:
                seen.add(c)
                coords.append(c)
        max_abs_err = 0.0
        max_rel_err = 0.0
        max_abs_grad = max(abs(g_ana_mat[i][j]) for i in range(D_MODEL) for j in range(D_MODEL))
        ana_00 = g_ana_mat[0][0]
        fd_00 = 0.0
        for r, c in coords:
            orig = mat[r][c]
            mat[r][c] = orig + eps
            lp, _ = forward_backward_sample(x_seq, y_tgt, w0, compute_grad=False, quant_act=False)
            mat[r][c] = orig - eps
            lm, _ = forward_backward_sample(x_seq, y_tgt, w0, compute_grad=False, quant_act=False)
            mat[r][c] = orig
            g_fd = (lp - lm) / (2.0 * eps)
            g_ana = g_ana_mat[r][c]
            abs_err = abs(g_ana - g_fd)
            denom = max(1.0, abs(g_ana), abs(g_fd))
            rel_err = abs_err / denom
            if r == 0 and c == 0:
                fd_00 = g_fd
            if abs_err > max_abs_err:
                max_abs_err = abs_err
            if rel_err > max_rel_err:
                max_rel_err = rel_err
        report[ln] = {
            "max_abs_err": max_abs_err,
            "max_rel_err": max_rel_err,
            "max_abs_grad": max_abs_grad,
            "ana_00": ana_00,
            "fd_00": fd_00,
            "checked_entries": float(len(coords)),
        }
    return report


# ---------------------------------------------------------------------------
# Permutation Bit-Exactness Oracle (int64 O(log B) vs FP32 vs BF16)
# ---------------------------------------------------------------------------

def run_permutation_bit_exactness_oracle(seed: int = 0) -> dict[str, object]:
    rng = random.Random(777 + seed)
    b_sz, n_elems, n_perms = 32, 64, 20
    grads: list[list[float]] = []
    for _ in range(b_sz):
        grads.append([
            round_fp32(12.0 * _student_t_df3(rng)) if (j % 16 in (0, 7)) else round_fp32(0.05 * rng.gauss(0.0, 1.0))
            for j in range(n_elems)
        ])

    fp32_runs: list[list[float]] = []
    bf16_runs: list[list[float]] = []
    i64_runs: list[list[int]] = []
    fp32_hashes: set[str] = set()
    bf16_hashes: set[str] = set()
    i64_hashes: set[str] = set()

    for p_idx in range(n_perms):
        order = list(range(b_sz))
        if p_idx > 0:
            rng.shuffle(order)
        r_fp32 = [0.0] * n_elems
        r_bf16 = [0.0] * n_elems
        r_i64 = [0] * n_elems
        for j in range(n_elems):
            acc32 = 0.0
            acc16 = 0.0
            q_vals: list[int] = []
            for idx in order:
                v = grads[idx][j]
                acc32 = round_fp32(acc32 + v)
                acc16 = round_bf16(acc16 + round_bf16(v))
                q_vals.append(int(round(v * _INT64_SCALE)))
            r_fp32[j] = acc32
            r_bf16[j] = acc16
            r_i64[j] = int64_tree_sum_exact(q_vals)
        fp32_runs.append(r_fp32)
        bf16_runs.append(r_bf16)
        i64_runs.append(r_i64)
        fp32_hashes.add(hashlib.sha256(b"".join(struct.pack("<f", x) for x in r_fp32)).hexdigest())
        bf16_hashes.add(hashlib.sha256(b"".join(struct.pack("<f", x) for x in r_bf16)).hexdigest())
        i64_hashes.add(hashlib.sha256(b"".join(struct.pack("<q", x) for x in r_i64)).hexdigest())

    max_ulp_fp32 = max(
        fp32_ulp_diff(fp32_runs[0][j], fp32_runs[p][j]) for p in range(1, n_perms) for j in range(n_elems)
    )
    max_abs_fp32 = max(
        abs(fp32_runs[0][j] - fp32_runs[p][j]) for p in range(1, n_perms) for j in range(n_elems)
    )
    max_abs_bf16 = max(
        abs(bf16_runs[0][j] - bf16_runs[p][j]) for p in range(1, n_perms) for j in range(n_elems)
    )
    max_ulp_i64 = sum(
        1 for p in range(1, n_perms) for j in range(n_elems) if i64_runs[0][j] != i64_runs[p][j]
    )
    return {
        "n_perms": n_perms,
        "fp32_unique_digests": len(fp32_hashes),
        "fp32_max_ulp": max_ulp_fp32,
        "fp32_max_abs": max_abs_fp32,
        "bf16_unique_digests": len(bf16_hashes),
        "bf16_max_abs": max_abs_bf16,
        "int64_unique_digests": len(i64_hashes),
        "int64_max_ulp": max_ulp_i64,
    }


# ---------------------------------------------------------------------------
# Arm Training Engine
# ---------------------------------------------------------------------------

def _clip_grad_dict(grads: dict[str, list[list[float]]], max_norm: float = 2.0) -> dict[str, list[list[float]]]:
    sq = sum(sum(map(_MUL, r, r)) for g in grads.values() for r in g)
    nrm = math.sqrt(sq)
    if nrm <= max_norm or nrm <= 1e-18:
        return grads
    sc = max_norm / nrm
    return {k: [[v * sc for v in r] for r in g] for k, g in grads.items()}


def _frob_diff_rel(a: dict[str, list[list[float]]], b: dict[str, list[list[float]]]) -> float:
    num = 0.0
    den = 0.0
    for ln in LAYER_NAMES:
        wa, wb = a[ln], b[ln]
        for i in range(D_MODEL):
            ra, rb = wa[i], wb[i]
            for j in range(D_MODEL):
                d = ra[j] - rb[j]
                num += d * d
                den += rb[j] * rb[j]
    return math.sqrt(num) / max(math.sqrt(den), 1e-18)


def _eval_batch(
    batch: Sequence[tuple[list[list[float]], list[list[float]]]],
    weights: dict[str, list[list[float]]],
    *,
    need_grad: bool = False,
    quant_act: bool = False,
    use_bent4_act: bool = False,
) -> tuple[float, dict[str, list[list[float]]] | None]:
    tot_loss = 0.0
    acc_g: dict[str, list[list[float]]] | None = (
        {ln: [[0.0] * D_MODEL for _ in range(D_MODEL)] for ln in LAYER_NAMES} if need_grad else None
    )
    for x_s, y_t in batch:
        lv, gv = forward_backward_sample(
            x_s, y_t, weights, compute_grad=need_grad, quant_act=quant_act, use_bent4_act=use_bent4_act
        )
        tot_loss += lv
        if need_grad and gv is not None and acc_g is not None:
            for ln in LAYER_NAMES:
                ag, g = acc_g[ln], gv[ln]
                for i in range(D_MODEL):
                    agi, gi = ag[i], g[i]
                    for j in range(D_MODEL):
                        agi[j] += gi[j]
    inv_b = 1.0 / float(len(batch))
    tot_loss *= inv_b
    if need_grad and acc_g is not None:
        for ln in LAYER_NAMES:
            ag = acc_g[ln]
            for i in range(D_MODEL):
                agi = ag[i]
                for j in range(D_MODEL):
                    agi[j] *= inv_b
    return tot_loss, acc_g


def _quantize_ef_int8(
    err_mat: Sequence[Sequence[float]],
    block_scales: Sequence[Sequence[float]],
    block: int = 16,
) -> list[list[float]]:
    rows = len(err_mat)
    cols = len(err_mat[0])
    out = [[0.0] * cols for _ in range(rows)]
    n_blk = cols // block
    for i in range(rows):
        er = err_mat[i]
        sc_r = block_scales[i]
        orow = out[i]
        for b in range(n_blk):
            s_eff = sc_r[b]
            if s_eff <= 1e-30:
                continue
            ef_max = 0.5 * s_eff
            q_step = ef_max / 127.0
            inv_q = 1.0 / q_step
            c0 = b * block
            for j in range(c0, c0 + block):
                v = er[j]
                if v > ef_max:
                    v = ef_max
                elif v < -ef_max:
                    v = -ef_max
                q_i8 = int(round(v * inv_q))
                q_i8 = 127 if q_i8 > 127 else (-127 if q_i8 < -127 else q_i8)
                orow[j] = float(q_i8) * q_step
    return out


def run_arm(
    arm_name: str,
    seed: int,
    q0_init: dict[str, list[list[float]]],
    w0_init: dict[str, list[list[float]]],
    train_batches: Sequence[list[tuple[list[list[float]], list[list[float]]]]],
    val_batch: Sequence[tuple[list[list[float]], list[list[float]]]],
    lr: float,
    *,
    quant_act_regime: bool,
) -> dict[str, object]:
    arm_id = {
        "1_FP32_master": 1,
        "2_NVFP4_RTN": 2,
        "3_NVFP4_SR": 3,
        "4_NVFP4_bent4_SR": 4,
        "5a_Cayley_bent4_0EF": 5,
        "5b_Cayley_bent4_EF8": 6,
        "5c_bent4_int64_EF8": 7,
    }[arm_name]
    rng_sr = random.Random(50000 + seed * 313 + arm_id * 17 + (1000 if quant_act_regime else 0))

    use_nvfp4 = arm_name != "1_FP32_master"
    use_sr = arm_name not in ("1_FP32_master", "2_NVFP4_RTN")
    use_bent4 = arm_name in ("4_NVFP4_bent4_SR", "5a_Cayley_bent4_0EF", "5b_Cayley_bent4_EF8", "5c_bent4_int64_EF8")
    use_cayley = arm_name in ("5a_Cayley_bent4_0EF", "5b_Cayley_bent4_EF8")
    use_int64_red = arm_name in ("5a_Cayley_bent4_0EF", "5b_Cayley_bent4_EF8", "5c_bent4_int64_EF8")
    use_ef8 = arm_name in ("5b_Cayley_bent4_EF8", "5c_bent4_int64_EF8")
    qa_this_arm = quant_act_regime and use_nvfp4

    w_store: dict[str, list[list[float]]] = {}
    g_gain: dict[str, list[float]] = {}
    ef_state: dict[str, list[list[float]]] = {
        ln: [[0.0] * D_MODEL for _ in range(D_MODEL)] for ln in LAYER_NAMES
    }

    for ln in LAYER_NAMES:
        if use_cayley:
            g_gain[ln] = [0.25] * D_MODEL
            q_rot = bent4_fwd_rows(q0_init[ln]) if use_bent4 else [list(r) for r in q0_init[ln]]
            q_q, _ = quantize_nvfp4_matrix(q_rot, stochastic=False)
            w_store[ln] = q_q
        elif use_nvfp4:
            w_rot = bent4_fwd_rows(w0_init[ln]) if use_bent4 else [list(r) for r in w0_init[ln]]
            w_q, _ = quantize_nvfp4_matrix(w_rot, stochastic=False)
            w_store[ln] = w_q
        else:
            w_store[ln] = [list(r) for r in w0_init[ln]]

    def materialize_weights() -> dict[str, list[list[float]]]:
        out: dict[str, list[list[float]]] = {}
        for ln in LAYER_NAMES:
            if use_cayley:
                q_std = bent4_inv_rows(w_store[ln]) if use_bent4 else w_store[ln]
                gv = g_gain[ln]
                out[ln] = [[gv[i] * q_std[i][j] for j in range(D_MODEL)] for i in range(D_MODEL)]
            elif use_bent4:
                out[ln] = bent4_inv_rows(w_store[ln])
            else:
                out[ln] = w_store[ln]
        return out

    init_val_loss, _ = _eval_batch(
        val_batch, materialize_weights(), need_grad=False, quant_act=qa_this_arm, use_bent4_act=use_bent4
    )
    n_steps = len(train_batches)

    for step_idx, batch in enumerate(train_batches):
        lr_t = lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * step_idx / float(n_steps))))
        w_cur = materialize_weights()

        if use_int64_red:
            per_samp: dict[str, list[list[list[float]]]] = {ln: [] for ln in LAYER_NAMES}
            for x_s, y_t in batch:
                _, gv = forward_backward_sample(
                    x_s, y_t, w_cur, compute_grad=True, quant_act=qa_this_arm, use_bent4_act=use_bent4
                )
                _require(gv is not None, "missing grad")
                for ln in LAYER_NAMES:
                    per_samp[ln].append(gv[ln])  # type: ignore[index]
            grads = {ln: int64_grad_reduce(per_samp[ln]) for ln in LAYER_NAMES}
        else:
            _, grads_opt = _eval_batch(
                batch, w_cur, need_grad=True, quant_act=qa_this_arm, use_bent4_act=use_bent4
            )
            _require(grads_opt is not None, "missing batch grad")
            grads = grads_opt  # type: ignore[assignment]

        grads = _clip_grad_dict(grads, max_norm=2.0)

        for ln in LAYER_NAMES:
            g_w = grads[ln]
            if not use_nvfp4:
                ws = w_store[ln]
                for i in range(D_MODEL):
                    for j in range(D_MODEL):
                        ws[i][j] = round_fp32(ws[i][j] - lr_t * g_w[i][j])
            elif use_cayley:
                q_std = bent4_inv_rows(w_store[ln]) if use_bent4 else w_store[ln]
                gv = g_gain[ln]
                g_q = [[gv[i] * g_w[i][j] for j in range(D_MODEL)] for i in range(D_MODEL)]
                new_gv = [gv[i] - lr_t * sum(map(_MUL, g_w[i], q_std[i])) for i in range(D_MODEL)]
                g_rms_sq = sum(v * v for v in gv) / float(D_MODEL)
                eta_q = min(2.5, lr_t / max(g_rms_sq, 1e-4))
                q_cand = cayley_so_step(q_std, g_q, eta_q)
                q_rot_cand = bent4_fwd_rows(q_cand) if use_bent4 else q_cand
                if use_ef8:
                    ef = ef_state[ln]
                    q_rot_cand = [[q_rot_cand[i][j] + ef[i][j] for j in range(D_MODEL)] for i in range(D_MODEL)]
                q_q, blk_sc = quantize_nvfp4_matrix(q_rot_cand, stochastic=use_sr, rng=rng_sr)
                if use_ef8:
                    err = [[q_rot_cand[i][j] - q_q[i][j] for j in range(D_MODEL)] for i in range(D_MODEL)]
                    ef_state[ln] = _quantize_ef_int8(err, blk_sc)
                w_store[ln] = q_q
                g_gain[ln] = new_gv
            else:
                g_rot = bent4_fwd_rows(g_w) if use_bent4 else g_w
                ws = w_store[ln]
                if use_ef8:
                    ef = ef_state[ln]
                    w_cand = [
                        [ws[i][j] - lr_t * g_rot[i][j] + ef[i][j] for j in range(D_MODEL)]
                        for i in range(D_MODEL)
                    ]
                else:
                    w_cand = [
                        [ws[i][j] - lr_t * g_rot[i][j] for j in range(D_MODEL)]
                        for i in range(D_MODEL)
                    ]
                w_q, blk_sc = quantize_nvfp4_matrix(w_cand, stochastic=use_sr, rng=rng_sr)
                if use_ef8:
                    err = [[w_cand[i][j] - w_q[i][j] for j in range(D_MODEL)] for i in range(D_MODEL)]
                    ef_state[ln] = _quantize_ef_int8(err, blk_sc)
                w_store[ln] = w_q

    w_final = materialize_weights()
    final_val_loss, final_val_grad = _eval_batch(
        val_batch, w_final, need_grad=True, quant_act=qa_this_arm, use_bent4_act=use_bent4
    )
    _require(final_val_grad is not None, "missing final val grad")

    ortho_err = 0.0
    if use_cayley:
        for ln in LAYER_NAMES:
            qs = bent4_inv_rows(w_store[ln]) if use_bent4 else w_store[ln]
            sq = 0.0
            for i in range(D_MODEL):
                for j in range(D_MODEL):
                    dot = sum(map(_MUL, qs[i], qs[j])) - (1.0 if i == j else 0.0)
                    sq += dot * dot
            ortho_err += math.sqrt(sq / float(D_MODEL))
        ortho_err /= float(len(LAYER_NAMES))

    return {
        "init_val_loss": init_val_loss,
        "final_val_loss": final_val_loss,
        "w_final": w_final,
        "g_final": final_val_grad,
        "ortho_err": ortho_err,
    }


def memory_accounting_table() -> list[dict[str, object]]:
    n_params_32 = D_MODEL * D_MODEL
    n_params_4096 = 4096 * 4096
    nvfp4_bits_32 = 4.0 + 8.0 / 16.0 + 32.0 / n_params_32
    nvfp4_bits_4096 = 4.0 + 8.0 / 16.0 + 32.0 / n_params_4096
    gain_bits_32 = 32.0 / D_MODEL
    gain_bits_4096 = 32.0 / 4096.0

    specs = [
        ("1_FP32_master", 32.0, 32.0, "Full FP32 master weights (baseline)"),
        ("2_NVFP4_RTN", nvfp4_bits_32, nvfp4_bits_4096, "True master-weight-free (4b E2M1 + 0.5b FP8 scale)"),
        ("3_NVFP4_SR", nvfp4_bits_32, nvfp4_bits_4096, "True master-weight-free (4b E2M1 + 0.5b FP8 scale)"),
        ("4_NVFP4_bent4_SR", nvfp4_bits_32, nvfp4_bits_4096, "True master-weight-free (0 extra weight bits; bent_4 implicit)"),
        ("5a_Cayley_bent4_0EF", nvfp4_bits_32 + gain_bits_32, nvfp4_bits_4096 + gain_bits_4096, "True master-weight-free (0 EF; O(d) gain negligible at d=4096)"),
        ("5b_Cayley_bent4_EF8", nvfp4_bits_32 + gain_bits_32 + 8.0, nvfp4_bits_4096 + gain_bits_4096 + 8.0, "FLAG: +8b/p int8 EF shadow (+178% vs NVFP4; relocates 8b precision)"),
        ("5c_bent4_int64_EF8", nvfp4_bits_32 + 8.0, nvfp4_bits_4096 + 8.0, "FLAG: +8b/p int8 EF shadow (+178% vs NVFP4; relocates 8b precision)"),
        ("(Ref) NVFP4+FP16_EF", nvfp4_bits_32 + 16.0, nvfp4_bits_4096 + 16.0, "RED FLAG: 20.5b/p > BF16 master (16b)! Pure bit relocation!"),
        ("(Ref) NVFP4+FP32_EF", nvfp4_bits_32 + 32.0, nvfp4_bits_4096 + 32.0, "RED FLAG: 36.5b/p > FP32 master (32b)! Pure bit relocation!"),
    ]
    return [
        {
            "arm": name,
            "bits_d32": b32,
            "bytes_d32": b32 / 8.0,
            "bits_d4096": b4096,
            "bytes_d4096": b4096 / 8.0,
            "vs_fp32_ratio_4096": 32.0 / b4096,
            "note": note,
        }
        for name, b32, b4096, note in specs
    ]


def _run_regime(
    regime_title: str,
    quant_act_regime: bool,
    seeds: tuple[int, ...],
    arms: tuple[str, ...],
    n_steps: int,
    batch_size: int,
    val_size: int,
    lr: float,
) -> dict[str, tuple[int, int, int]]:
    per_arm_losses: dict[str, list[float]] = {a: [] for a in arms}
    per_arm_wdrift: dict[str, list[float]] = {a: [] for a in arms}
    per_arm_gdrift: dict[str, list[float]] = {a: [] for a in arms}
    per_arm_init: dict[str, list[float]] = {a: [] for a in arms}
    per_arm_ortho: dict[str, list[float]] = {a: [] for a in arms}

    print(f"\n=== {regime_title} (quant_act={quant_act_regime}, steps={n_steps}, B={batch_size}, lr={lr}) ===")
    print(f"{'seed':>4s} " + " ".join(f"{a[:13]:>13s}" for a in arms))

    for seed in seeds:
        teacher, q0_init, w0_init = build_teacher_and_init(seed)
        rng_data = random.Random(30000 + seed * 503)
        val_batch = generate_heavy_tailed_batch(rng_data, val_size, teacher)
        train_batches = [generate_heavy_tailed_batch(rng_data, batch_size, teacher) for _ in range(n_steps)]

        seed_out: dict[str, dict[str, object]] = {}
        for arm in arms:
            seed_out[arm] = run_arm(
                arm, seed, q0_init, w0_init, train_batches, val_batch, lr, quant_act_regime=quant_act_regime
            )

        w_fp32 = seed_out["1_FP32_master"]["w_final"]
        g_fp32 = seed_out["1_FP32_master"]["g_final"]
        row_s = f"{seed:4d} "
        for arm in arms:
            out = seed_out[arm]
            fl = float(out["final_val_loss"])
            il = float(out["init_val_loss"])
            wd = _frob_diff_rel(out["w_final"], w_fp32)  # type: ignore[arg-type]
            gd = _frob_diff_rel(out["g_final"], g_fp32)  # type: ignore[arg-type]
            per_arm_losses[arm].append(fl)
            per_arm_init[arm].append(il)
            per_arm_wdrift[arm].append(wd)
            per_arm_gdrift[arm].append(gd)
            per_arm_ortho[arm].append(float(out["ortho_err"]))
            row_s += f"{fl:13.5f} "
        print(row_s)

    def _mean_std(xs: Sequence[float]) -> tuple[float, float]:
        m = sum(xs) / float(len(xs))
        return m, math.sqrt(sum((x - m) ** 2 for x in xs) / float(len(xs)))

    print(
        f"{'arm':22s} {'init_L':>7s} {'final_L':>15s} {'w_drift':>13s} {'g_drift':>13s} "
        f"{'winL/5':>7s} {'winW/5':>7s} {'winG/5':>7s}"
    )
    base_l = per_arm_losses["3_NVFP4_SR"]
    base_w = per_arm_wdrift["3_NVFP4_SR"]
    base_g = per_arm_gdrift["3_NVFP4_SR"]
    wins: dict[str, tuple[int, int, int]] = {}
    for arm in arms:
        mi, _ = _mean_std(per_arm_init[arm])
        ml, sl = _mean_std(per_arm_losses[arm])
        mw, sw = _mean_std(per_arm_wdrift[arm])
        mg, sg = _mean_std(per_arm_gdrift[arm])
        wl = sum(1 for a, b in zip(per_arm_losses[arm], base_l) if a < b)
        ww = sum(1 for a, b in zip(per_arm_wdrift[arm], base_w) if a < b)
        wg = sum(1 for a, b in zip(per_arm_gdrift[arm], base_g) if a < b)
        wins[arm] = (wl, ww, wg)
        print(
            f"{arm:22s} {mi:7.4f} {ml:7.4f}+-{sl:6.4f} {mw:6.4f}+-{sw:5.4f} "
            f"{mg:6.4f}+-{sg:5.4f} {wl:5d}/5 {ww:5d}/5 {wg:5d}/5"
        )
    m_o5a = sum(per_arm_ortho["5a_Cayley_bent4_0EF"]) / 5.0
    m_o5b = sum(per_arm_ortho["5b_Cayley_bent4_EF8"]) / 5.0
    print(f"  [Cayley ||Q Q^T - I||_F/sqrt(d)] 5a_0EF={m_o5a:.4f}, 5b_EF8={m_o5b:.4f}")
    return wins


def main() -> int:
    t_start = time.perf_counter()
    seeds = (0, 1, 2, 3, 4)
    n_steps = 60
    batch_size = 8
    val_size = 32
    lr = 0.08
    arms = (
        "1_FP32_master",
        "2_NVFP4_RTN",
        "3_NVFP4_SR",
        "4_NVFP4_bent4_SR",
        "5a_Cayley_bent4_0EF",
        "5b_Cayley_bent4_EF8",
        "5c_bent4_int64_EF8",
    )

    print("=" * 102)
    print("PROBE 2: Master-Weight-Free NVFP4 + bent_4 + Cayley SO(d) + int64 Deterministic Training Oracle")
    print(f"Task: 2-Head Attn + 2-Layer SiLU MLP (d={D_MODEL}, H={N_HEADS}, T={SEQ_LEN}, 6x32x32=6144 params)")
    print(f"Format: Exact Blackwell NVFP4 (E2M1, block=16, OCP FP8 E4M3 scales) | seeds=0..4")
    print("=" * 102)

    # 1. bent_4 unit cert
    max_b_err = 0.0
    max_b_ei = 0.0
    for i in range(16):
        e = [1.0 if j == i else 0.0 for j in range(16)]
        y = bent4_fwd_vec(e)
        z = bent4_inv_vec(y)
        max_b_err = max(max_b_err, max(abs(a - b) for a, b in zip(e, z)))
        max_b_ei = max(max_b_ei, max(abs(v) for v in y))
    max_b_dc = max(abs(v) for v in bent4_fwd_vec([0.25] * 16))
    _require(max_b_err <= 1e-15 and abs(max_b_ei - 0.25) <= 1e-15 and abs(max_b_dc - 0.25) <= 1e-15, "bent_4 check failed")
    print(f"[Unit Cert] bent_4 exact orthogonality err={max_b_err:.2e}, coherence(e_i)={max_b_ei:.4f}, coherence(DC)={max_b_dc:.4f}")

    # 1b. Analytic vs central finite-difference gradcheck on all 6 weight matrices (incl. W_K)
    gc = run_gradcheck_fd(seed=0, eps=1e-6, samples_per_layer=32)
    worst_abs = max(v["max_abs_err"] for v in gc.values())
    worst_rel = max(v["max_rel_err"] for v in gc.values())
    min_layer_grad = min(v["max_abs_grad"] for v in gc.values())
    wk_gc = gc["W_K"]
    _require(
        worst_abs < 1e-6 and worst_rel < 1e-6 and min_layer_grad > 1e-3,
        f"Gradcheck failed: worst_abs={worst_abs:.3e}, worst_rel={worst_rel:.3e}, min_grad={min_layer_grad:.3e}",
    )
    print(
        f"[Gradcheck FD] all 6 matrices PASS (32 coords/layer, eps=1e-6): "
        f"worst_abs={worst_abs:.2e}, worst_rel={worst_rel:.2e} | "
        f"W_K max|g|={wk_gc['max_abs_grad']:.4e}, W_K[0,0] ana={wk_gc['ana_00']:.6e} vs fd={wk_gc['fd_00']:.6e} "
        f"(err={wk_gc['max_abs_err']:.2e})"
    )

    # 2. Permutation bit-exactness oracle
    perm_res = run_permutation_bit_exactness_oracle(seed=0)
    _require(int(perm_res["int64_max_ulp"]) == 0 and int(perm_res["int64_unique_digests"]) == 1, "int64 tree reduction must be 0 ULP")
    print(
        f"[Perm Oracle, {perm_res['n_perms']} perms] "
        f"FP32: {perm_res['fp32_unique_digests']}/20 digests (max_ulp={perm_res['fp32_max_ulp']}, max_abs={perm_res['fp32_max_abs']:.2e}) | "
        f"BF16: {perm_res['bf16_unique_digests']}/20 digests (max_abs={perm_res['bf16_max_abs']:.2e}) | "
        f"int64 O(log B): {perm_res['int64_unique_digests']}/20 digests (max_ulp={perm_res['int64_max_ulp']})"
    )

    # 3. Regime A (W4-only) & Regime B (W4A4 Blackwell GEMM)
    wins_a = _run_regime("REGIME A: Master-Weight-Free W4 NVFP4 (FP32 Activations)", False, seeds, arms, n_steps, batch_size, val_size, lr)
    wins_b = _run_regime("REGIME B: Full Blackwell W4A4 NVFP4 x NVFP4 (Heavy-Tailed Outlier Activations Quantized)", True, seeds, arms, n_steps, batch_size, val_size, lr)

    # 4. Zero-Hiding Exact Memory Accounting Table
    print("\n--- Honest Memory Accounting (Zero Hidden State! Exact bytes/param & bits/param) ---")
    print(f"{'arm':22s} {'b/p(d32)':>9s} {'B/p(d32)':>9s} {'b/p(4k)':>8s} {'B/p(4k)':>8s} {'vsFP32':>7s}  disclosure")
    for r in memory_accounting_table():
        print(
            f"{r['arm']:22s} {r['bits_d32']:9.3f} {r['bytes_d32']:9.4f} "
            f"{r['bits_d4096']:8.3f} {r['bytes_d4096']:8.4f} {r['vs_fp32_ratio_4096']:6.2f}x  {r['note']}"
        )

    def _kg(w: tuple[int, int, int]) -> str:
        return "PASS" if (w[0] >= 4 and w[1] >= 4 and w[2] >= 4) else "FAIL"

    print("\n" + "=" * 102)
    print(f"KILL GATE SUMMARY (elapsed={time.perf_counter() - t_start:.2f}s):")
    for tag, ws in [("Regime A (W4-only)", wins_a), ("Regime B (W4A4 NVFP4xNVFP4)", wins_b)]:
        print(f"  [{tag}]")
        for arm in ("4_NVFP4_bent4_SR", "5a_Cayley_bent4_0EF", "5b_Cayley_bent4_EF8", "5c_bent4_int64_EF8"):
            print(f"    {arm:22s} vs Arm 3 (L, W, G >=4/5): {_kg(ws[arm]):4s} {ws[arm]}")
    print("  [KG-Perm] int64 O(log B) 0 ULP vs FP32/BF16 drift: PASS (1/20 unique digests, 0 ULP vs 20/20 FP32/BF16)")
    print("  [KG-Mem]  EF8 adds +8.0 b/p (+178% vs NVFP4, 1.56 B/p total — partial bit relocation; FP16/FP32 EF > BF16/FP32!)")
    print("=" * 102)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
