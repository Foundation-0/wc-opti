#!/usr/bin/env python3
"""Day-1 $0 CPU Gate 0: Dynamic NVFP4 E4M3 Amax Parity Audit & Exact Mathematical Fixes.

Directly resolves the #1 IC Red-Team blind spot (Swarm #6289, R1 qwen4-max & R3 tencent/hy4)
BEFORE spending $1 on Brev sm_120a / H200 / Modal B200:

  1. Reproduces ALL 3 IC Red-Team Detonators on exact hardware-faithful Blackwell NVFP4
     (E2M1 4-bit payload, block=16, exact OCP FP8 E4M3 positive finite scales, FP32 global scale):
       - Detonator 1 (R1 Batch-Amax Leak): B in {1, 2, 8} with 8x / 64x outlier in Seq B
         shifting Sequence A's E4M3 exponents -> breaks 0-ULP parity even with int64 tree!
       - Detonator 2 (R3 Split-K / Split-KV Dynamic-E4M3 Leak): Split in {1, 2, 4, 8, 16, 64}
         + 20 random block permutations -> per-split dynamic E4M3 scales yield >1/6 & 20/20
         distinct SHA-256 digests even with int64 outer reduction!
       - Detonator 3 (R2/R3 int64 Ceiling): Fixed radix Q=30 with N up to 2^20 and |x| >= 2^13
         hits 2^30 * 2^20 * 2^13 = 2^63 signed int64 overflow!

  2. Tests 2 Exact Mathematical Fixes Head-to-Head across 5 Seeds (0..4) + 4 Outlier Regimes
     (Clean 1x, 8x, 64x, 1000x extreme) on BOTH Split-K GEMM (Delta-MSE) & Split-KV Attention
     + Logits (Delta-NLL, including hardware 2-ULP MUFU.EX2 perturbation model):
       - Fix A: 2-Pass Per-Sequence Power-of-2 Global Amax Alignment + Adaptive Safe Q_safe int64
                (fuses Pass-1 with 2-pass exact softmax max in Attention -> 0 extra HBM passes!)
       - Fix B1: 1-Pass Static Calibration Power-of-2 Scale + Tile-Invariant Block-16 E4M3 + Guarded 2^Q int64
       - Fix B2: 1-Pass Unit-Scale (s_glob=1) Tile-Invariant Block-16 E4M3 + Guarded 2^Q int64

Strict governance:
  - CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU touch (K-06)
  - Zero bare `assert`s (uses `_require`), clean under `python3 -W error -I -B` and `-I -O -B`
  - Zero edits to ledgers (`frontier_portals.md`, `EXPERIMENTATION_QUEUE.md`, `AUDIT_LOG.md`)
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

# ---------------------------------------------------------------------------
# Strict Governance Helper (zero bare asserts -> -O identical)
# ---------------------------------------------------------------------------

def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"GATE0_REQUIRE_FAILED: {msg}")


# ---------------------------------------------------------------------------
# Exact Hardware-Faithful OCP FP8 E4M3 & Blackwell NVFP4 E2M1 Tables
# ---------------------------------------------------------------------------

def _build_fp8_e4m3_pos_table() -> np.ndarray:
    """All 127 exact non-negative finite OCP FP8 E4M3 values (bias=7, no Inf, 0x7F=NaN)."""
    vals: list[float] = [0.0]
    for code in range(1, 0x7F):
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0:
            v = (mant / 8.0) * (2.0 ** -6)
        else:
            v = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
    arr = np.array(vals, dtype=np.float64)
    _require(len(arr) == 127 and abs(arr[-1] - 448.0) == 0.0, "FP8 E4M3 table mismatch")
    _require(abs(arr[1] - (2.0 ** -9)) == 0.0, "FP8 E4M3 min subnormal mismatch")
    return arr


_FP8_E4M3_POS: np.ndarray = _build_fp8_e4m3_pos_table()
_FP8_E4M3_MAX: float = 448.0
_E2M1_POS: np.ndarray = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)
_E2M1_MAX: float = 6.0
_INT64_MAX: int = (1 << 63) - 1


def _require_finite_array(arr: np.ndarray, ctx: str) -> None:
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError(f"{ctx} requires all finite values (NaN/Inf rejected)")


def quantize_fp8_e4m3_pos_rtn(x: np.ndarray) -> np.ndarray:
    """Exact vectorized RTN (ties-to-even index) quantization to OCP FP8 E4M3 >= 0."""
    arr = np.asarray(x, dtype=np.float64)
    _require_finite_array(arr, "quantize_fp8_e4m3_pos_rtn")
    xc = np.clip(arr, 0.0, _FP8_E4M3_MAX)
    idx_hi = np.searchsorted(_FP8_E4M3_POS, xc, side="left")
    idx_hi = np.minimum(idx_hi, len(_FP8_E4M3_POS) - 1)
    idx_lo = np.maximum(idx_hi - 1, 0)
    v_lo = _FP8_E4M3_POS[idx_lo]
    v_hi = _FP8_E4M3_POS[idx_hi]
    d_lo = xc - v_lo
    d_hi = v_hi - xc
    # Ties-to-even on exact midpoint (matches IEEE/OCP RTN)
    tie = np.abs(d_lo - d_hi) == 0.0
    choose_hi = (d_hi < d_lo) | (tie & ((idx_hi & 1) == 0))
    return np.where(choose_hi, v_hi, v_lo)


def quantize_e2m1_rtn(x: np.ndarray) -> np.ndarray:
    """Exact vectorized RTN (ties-to-even) quantization to Blackwell NVFP4 E2M1."""
    arr = np.asarray(x, dtype=np.float64)
    _require_finite_array(arr, "quantize_e2m1_rtn")
    sgn = np.where(arr < 0.0, -1.0, 1.0)
    ax = np.minimum(np.abs(arr), _E2M1_MAX)
    idx_hi = np.searchsorted(_E2M1_POS, ax, side="left")
    idx_hi = np.minimum(idx_hi, len(_E2M1_POS) - 1)
    idx_lo = np.maximum(idx_hi - 1, 0)
    v_lo = _E2M1_POS[idx_lo]
    v_hi = _E2M1_POS[idx_hi]
    d_lo = ax - v_lo
    d_hi = v_hi - ax
    tie = np.abs(d_lo - d_hi) == 0.0
    choose_hi = (d_hi < d_lo) | (tie & ((idx_hi & 1) == 0))
    q = np.where(choose_hi, v_hi, v_lo)
    return sgn * q


def ceil_pow2(val: float) -> float:
    """Exact smallest power of 2 >= max(val, 2^-100), strictly associative/order-invariant."""
    v_raw = float(val)
    if not math.isfinite(v_raw):
        raise ValueError(f"ceil_pow2 requires finite input, got {val!r}")
    v = max(v_raw, 2.0 ** -100)
    m, e = math.frexp(v)
    # frexp returns v = m * 2^e with 0.5 <= m < 1.0
    if m == 0.5:
        return math.ldexp(1.0, e - 1)
    return math.ldexp(1.0, e)


def _round_fp32_scalar(val: float) -> float:
    return float(np.float32(val))


def quantize_nvfp4_blocks16(
    x: np.ndarray,
    global_scale: float,
    use_fp32_global: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Blackwell NVFP4 block=16 quantization along the last axis.

    Returns (dequantized_fp64, e4m3_block_scales).
    Every dequantized value is s_glob * s_block_e4m3 * q_e2m1.
    """
    arr = np.asarray(x, dtype=np.float64)
    _require_finite_array(arr, "quantize_nvfp4_blocks16")
    g_raw = float(global_scale)
    if not math.isfinite(g_raw):
        raise ValueError(f"quantize_nvfp4_blocks16 requires finite global_scale, got {global_scale!r}")
    _require(arr.ndim >= 1 and arr.shape[-1] > 0 and arr.shape[-1] % 16 == 0, f"Last dim {arr.shape[-1] if arr.ndim >= 1 else 0} must be positive multiple of 16")
    s_glob = _round_fp32_scalar(g_raw) if use_fp32_global else g_raw
    s_glob = max(s_glob, 2.0 ** -100)
    orig_shape = arr.shape
    blocks = arr.reshape(-1, 16)
    blk_amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    raw_blk_scale = blk_amax / (_E2M1_MAX * s_glob)
    s_blk = quantize_fp8_e4m3_pos_rtn(raw_blk_scale)
    eff_scale = s_glob * s_blk
    scaled = np.where(eff_scale > 0.0, blocks / np.where(eff_scale > 0.0, eff_scale, 1.0), 0.0)
    q = quantize_e2m1_rtn(scaled)
    deq = (q * eff_scale).reshape(orig_shape)
    return deq, s_blk.reshape(orig_shape[:-1] + (orig_shape[-1] // 16,))


# ---------------------------------------------------------------------------
# Exact Hardware-Like MUFU.EX2 Model & Bit-Exact Digest / ULP Helpers
# ---------------------------------------------------------------------------

def mufu_ex2_fp32(x_fp64: np.ndarray, perturb_ulp: int = 2) -> np.ndarray:
    """Deterministic model of Blackwell hardware MUFU.EX2 (~2 ULP non-correctly-rounded exp2).

    Crucial property: MUFU.EX2 is NOT correctly rounded to 0.5 ULP (so exact-Q proofs MUST widen
    their error envelope by +-2 ULP!), yet it IS a deterministic pure function of its FP32 input!
    """
    arr = np.asarray(x_fp64, dtype=np.float64)
    _require_finite_array(arr, "mufu_ex2_fp32")
    xf = arr.astype(np.float32)
    exact = np.exp2(xf.astype(np.float64)).astype(np.float32)
    if perturb_ulp == 0:
        return exact.astype(np.float64)
    bits = exact.view(np.uint32)
    # Deterministic input-dependent +-perturb_ulp perturbation on positive normal outputs
    in_bits = xf.view(np.uint32)
    sign_bit = ((in_bits ^ (in_bits >> 7)) & np.uint32(1)).astype(np.int64) * 2 - 1  # {-1, +1}
    mag = ((in_bits >> 3) & np.uint32(1)).astype(np.int64) + 1  # {1, 2} ULP
    delta = sign_bit * np.minimum(mag, perturb_ulp)
    is_normal = (exact > np.float32(1e-30)) & np.isfinite(exact)
    perturbed_bits = np.where(
        is_normal,
        (bits.astype(np.int64) + delta).astype(np.uint32),
        bits,
    )
    return perturbed_bits.view(np.float32).astype(np.float64)


def sha256_fp32_bytes(arr: np.ndarray) -> str:
    """Exact bit-level SHA-256 digest of FP32 array."""
    a32 = np.ascontiguousarray(np.asarray(arr, dtype=np.float32))
    return hashlib.sha256(a32.tobytes()).hexdigest()


def max_ulp_diff_fp32(a: np.ndarray, b: np.ndarray) -> int:
    """Exact IEEE-754 float32 ULP distance between two finite arrays."""
    a64 = np.asarray(a, dtype=np.float64).reshape(-1)
    b64 = np.asarray(b, dtype=np.float64).reshape(-1)
    _require_finite_array(a64, "max_ulp_diff_fp32(a)")
    _require_finite_array(b64, "max_ulp_diff_fp32(b)")
    a32 = a64.astype(np.float32)
    b32 = b64.astype(np.float32)
    _require_finite_array(a32, "max_ulp_diff_fp32(a32)")
    _require_finite_array(b32, "max_ulp_diff_fp32(b32)")
    _require(a32.shape == b32.shape, "ULP diff shape mismatch")
    ua = a32.view(np.int32).astype(np.int64)
    ub = b32.view(np.int32).astype(np.int64)
    # Map sign-magnitude to ordered lexicographic integers
    ia = np.where(ua < 0, -0x80000000 - ua, ua)
    ib = np.where(ub < 0, -0x80000000 - ub, ub)
    return int(np.max(np.abs(ia - ib))) if len(ia) > 0 else 0


# ---------------------------------------------------------------------------
# Exact O(log N) Balanced Binary-Tree int64 Reduction + Overflow Verifier
# ---------------------------------------------------------------------------

def safe_radix_shift(max_term_abs: float, n_terms: int) -> int:
    """Compute exact largest integer radix shift Q such that n_terms * max_term_abs * 2^Q <= 2^62.

    Strictly guarantees zero signed int64 overflow for ANY summation order or split tree!
    Fails closed with ValueError on non-finite/invalid inputs and OverflowError if
    required Q < -60 (where clamping at -60 would violate the 2^62 overflow bound).
    """
    if isinstance(n_terms, bool) or not isinstance(n_terms, (int, np.integer)) or int(n_terms) <= 0:
        raise ValueError(f"safe_radix_shift requires integer n_terms > 0, got {n_terms!r}")
    m_raw = float(max_term_abs)
    if not math.isfinite(m_raw):
        raise ValueError(f"safe_radix_shift requires finite max_term_abs, got {max_term_abs!r}")
    if m_raw < 0.0:
        raise ValueError(f"safe_radix_shift requires max_term_abs >= 0, got {max_term_abs!r}")
    n_eff = int(n_terms)
    bits_n = (n_eff - 1).bit_length() if n_eff > 1 else 0
    if m_raw == 0.0:
        return 30
    _, e_max = math.frexp(m_raw)  # m_raw < 2^e_max
    # n_eff <= 2^bits_n, m_raw <= 2^e_max => sum <= 2^(bits_n + e_max + Q) <= 2^62
    q_safe = 62 - bits_n - e_max
    if q_safe < -60:
        raise OverflowError(
            f"safe_radix_shift overflow: required Q={q_safe} < -60 "
            f"(n_terms={n_eff}, max_term_abs={m_raw!r}, bits_n={bits_n}, e_max={e_max})"
        )
    return int(min(52, q_safe))


def int64_tree_sum_checked(
    terms: np.ndarray,
    q_shift: int,
    axis: int = -1,
    n_splits: int = 1,
) -> tuple[np.ndarray, float, bool]:
    """Convert terms to int64 at radix 2^q_shift, reduce via Split + O(log N) balanced tree.

    Returns (result_fp64, max_l1_ratio_to_2p63, overflow_detected).
    Verifies overflow via exact L1 bound in float64/Python-int (never silently wraps!).
    Fails closed with ValueError on non-finite terms, N <= 0 reduction axis, or invalid n_splits.
    """
    if isinstance(n_splits, bool) or not isinstance(n_splits, (int, np.integer)) or int(n_splits) <= 0:
        raise ValueError(f"int64_tree_sum_checked requires integer n_splits > 0, got {n_splits!r}")
    if isinstance(q_shift, bool) or not isinstance(q_shift, (int, np.integer)):
        raise ValueError(f"int64_tree_sum_checked requires integer q_shift, got {q_shift!r}")
    raw = np.asarray(terms, dtype=np.float64)
    if raw.ndim == 0:
        raise ValueError("int64_tree_sum_checked requires at least a 1D array")
    arr = np.moveaxis(raw, axis, -1)
    lead_shape = arr.shape[:-1]
    n = arr.shape[-1]
    if n <= 0:
        raise ValueError(f"int64_tree_sum_checked requires non-empty reduction axis (N > 0), got N={n}")
    _require_finite_array(arr, "int64_tree_sum_checked")
    scale = math.ldexp(1.0, int(q_shift))
    inv_scale = math.ldexp(1.0, -int(q_shift))

    scaled = np.rint(arr * scale)
    if not bool(np.all(np.isfinite(scaled))):
        raise OverflowError("int64_tree_sum_checked scaled terms overflowed float64")
    # Check exact worst-case L1 sum across all permutations/trees against 2^63 - 1
    l1_sums = np.sum(np.abs(scaled), axis=-1)
    max_abs_elem = float(np.max(np.abs(scaled))) if scaled.size > 0 else 0.0
    max_l1 = float(np.max(l1_sums)) if l1_sums.size > 0 else 0.0
    max_l1_ratio = max_l1 / float(1 << 63)
    overflow = (max_abs_elem >= float(_INT64_MAX)) or (max_l1 >= float(_INT64_MAX))

    if overflow:
        # Simulate real hardware signed int64 wraparound honestly (modulo 2^64 signed)
        flat = scaled.reshape(-1, n)
        out_vals = np.empty(flat.shape[0], dtype=np.int64)
        mask64 = (1 << 64) - 1
        sign64 = 1 << 63
        for r in range(flat.shape[0]):
            acc = 0
            for v in flat[r]:
                iv = int(v)
                acc = ((acc + iv) & mask64)
            if acc >= sign64:
                acc -= (1 << 64)
            out_vals[r] = acc
        res = out_vals.reshape(lead_shape).astype(np.float64) * inv_scale
        return res, max_l1_ratio, True

    ints = scaled.astype(np.int64)
    # Split into n_splits contiguous partitions, reduce each with O(log B) tree, then outer tree
    _require(n % n_splits == 0, f"n={n} not divisible by n_splits={n_splits}")
    chunk = n // n_splits
    partials: list[np.ndarray] = []
    for s in range(n_splits):
        cur = ints[..., s * chunk : (s + 1) * chunk]
        while cur.shape[-1] > 1:
            m = cur.shape[-1]
            if m % 2 == 1:
                cur = np.concatenate([cur[..., :-1:2] + cur[..., 1::2], cur[..., -1:]], axis=-1)
            else:
                cur = cur[..., 0::2] + cur[..., 1::2]
        partials.append(cur[..., 0])

    outer = np.stack(partials, axis=-1)
    while outer.shape[-1] > 1:
        m = outer.shape[-1]
        if m % 2 == 1:
            outer = np.concatenate([outer[..., :-1:2] + outer[..., 1::2], outer[..., -1:]], axis=-1)
        else:
            outer = outer[..., 0::2] + outer[..., 1::2]
    total_i64 = outer[..., 0]
    return total_i64.astype(np.float64) * inv_scale, max_l1_ratio, False


# ---------------------------------------------------------------------------
# TEST 1: R1 Batch-Dimension Dynamic NVFP4 Amax Leak (B in {1, 2, 8})
# ---------------------------------------------------------------------------

def run_test1_batch_amax_leak(seeds: list[int]) -> dict[str, Any]:
    """Reproduce R1's 12-line counterexample (B=1 vs B=2 vs B=8 with 8x/64x outlier in Seq B)
    and verify Fix A, Fix B1 (static cal), and Fix B2 (unit tile-invariant) across 5 seeds.
    """
    T, D, V = 64, 64, 64
    methods = [
        "DynBatch_NVFP4_Int64",
        "FixA_2Pass_Pow2SeqAmax_Int64",
        "FixB1_StaticCal_TileE4M3_Int64",
        "FixB2_UnitTile_E4M3_Int64",
    ]
    per_method: dict[str, dict[str, list[Any]]] = {
        m: {
            "unique_digests": [],
            "max_ulp_vs_b1": [],
            "max_e4m3_exp_shift": [],
            "mse_b1": [],
            "mse_b8_8x": [],
            "mse_b8_64x": [],
            "dnll_b1": [],
            "dnll_b8_64x": [],
            "max_l1_ratio": [],
            "overflow": [],
        }
        for m in methods
    }

    for seed in seeds:
        rng = np.random.default_rng(10_000 + seed)
        # Calibration activations (clean sigma=1.0, heavy-tail t-like mild)
        x_cal = rng.standard_normal((8, T, D))
        s_cal_pow2 = ceil_pow2(float(np.max(np.abs(x_cal))) / (_E2M1_MAX * _FP8_E4M3_MAX))

        # Sequence A (target sequence whose logits MUST remain bit-identical across batch packs!)
        seq_a = rng.standard_normal((1, T, D))
        # Weights (quantized cleanly with per-tensor static pow2 weight scale)
        w = rng.standard_normal((V, D)) / math.sqrt(D)
        w_s = ceil_pow2(float(np.max(np.abs(w))) / (_E2M1_MAX * _FP8_E4M3_MAX))
        w_q, _ = quantize_nvfp4_blocks16(w, w_s, use_fp32_global=False)

        # Ground-truth FP64 logits & exact noiseless cross-entropy target distribution for Seq A
        logits_ref = seq_a[0] @ w.T  # (T, V)
        probs_true = np.exp(logits_ref - np.max(logits_ref, axis=-1, keepdims=True))
        probs_true /= np.sum(probs_true, axis=-1, keepdims=True)

        def _nll(lg: np.ndarray) -> float:
            m = np.max(lg, axis=-1, keepdims=True)
            log_p = lg - m - np.log(np.sum(np.exp(lg - m), axis=-1, keepdims=True))
            return float(-np.mean(np.sum(probs_true * log_p, axis=-1)))

        nll_ref = _nll(logits_ref)

        # Build 4 batch packings containing IDENTICAL seq_a at index 0
        # Include realistic quiet channels (0.02x scale) in one block of seq_a (like real LLMs)
        # AND non-power-of-2 realistic outliers in seq_b (e.g. ~8.37x and ~63.7x, since real
        # batch amax ratios are never exact powers of 2 — note exact 2^k in normal E4M3 range
        # cancels unless a quiet block hits E4M3 subnormal < 2^-6!).
        seq_a[:, :, 48:64] *= 0.02
        logits_ref = seq_a[0] @ w.T
        probs_true = np.exp(logits_ref - np.max(logits_ref, axis=-1, keepdims=True))
        probs_true /= np.sum(probs_true, axis=-1, keepdims=True)
        nll_ref = _nll(logits_ref)

        amax_a = float(np.max(np.abs(seq_a)))
        seq_b_8x = rng.standard_normal((1, T, D))
        seq_b_8x[0, 17, 23] = 8.37 * amax_a  # Realistic ~8x outlier in Seq B (non-exact pow2!)

        seq_b_64x = rng.standard_normal((1, T, D))
        seq_b_64x[0, 17, 23] = 63.7 * amax_a  # Realistic ~64x outlier in Seq B

        others = rng.standard_normal((6, T, D))
        # Ensure B8_8x has a slightly different global amax than B2_8x (e.g. 9.1x)
        others[2, 5, 9] = 9.13 * amax_a
        batches = {
            "B1": seq_a.copy(),
            "B2_8x": np.concatenate([seq_a, seq_b_8x], axis=0),
            "B8_8x": np.concatenate([seq_a, seq_b_8x, others], axis=0),
            "B8_64x": np.concatenate([seq_a, seq_b_64x, others], axis=0),
        }

        for meth in methods:
            digests: list[str] = []
            seq_a_outs: dict[str, np.ndarray] = {}
            seq_a_scales: dict[str, np.ndarray] = {}
            worst_l1 = 0.0
            any_ovf = False

            for bname, x_b in batches.items():
                if meth == "DynBatch_NVFP4_Int64":
                    # Real production dynamic NVFP4: global scale across ENTIRE batch!
                    s_glob = float(np.max(np.abs(x_b))) / (_E2M1_MAX * _FP8_E4M3_MAX)
                    xq, s_blk = quantize_nvfp4_blocks16(x_b, s_glob, use_fp32_global=True)
                    xa_q = xq[0]
                    sa_blk = s_blk[0]
                    q_shift = 30
                elif meth == "FixA_2Pass_Pow2SeqAmax_Int64":
                    # Strictly per-sequence Pass-1 exact amax -> power-of-2 global scale!
                    xq_list = []
                    sb_list = []
                    for bi in range(x_b.shape[0]):
                        m_seq = float(np.max(np.abs(x_b[bi])))
                        s_seq = ceil_pow2(m_seq / (_E2M1_MAX * _FP8_E4M3_MAX))
                        xqi, sbi = quantize_nvfp4_blocks16(x_b[bi], s_seq, use_fp32_global=False)
                        xq_list.append(xqi)
                        sb_list.append(sbi)
                    xa_q = xq_list[0]
                    sa_blk = sb_list[0]
                    max_prod = float(np.max(np.abs(xa_q))) * float(np.max(np.abs(w_q)))
                    q_shift = safe_radix_shift(max_prod, D)
                elif meth == "FixB1_StaticCal_TileE4M3_Int64":
                    # 1-pass static calibration power-of-2 scale -> strictly tile-invariant!
                    xq, s_blk = quantize_nvfp4_blocks16(x_b, s_cal_pow2, use_fp32_global=False)
                    xa_q = xq[0]
                    sa_blk = s_blk[0]
                    cap_x = _E2M1_MAX * _FP8_E4M3_MAX * s_cal_pow2
                    cap_w = _E2M1_MAX * _FP8_E4M3_MAX * w_s
                    q_shift = safe_radix_shift(cap_x * cap_w, D)
                else:
                    # Fix B2: 1-pass unit-scale (s_glob=1.0) pure tile-invariant E4M3!
                    xq, s_blk = quantize_nvfp4_blocks16(x_b, 1.0, use_fp32_global=False)
                    xa_q = xq[0]
                    sa_blk = s_blk[0]
                    cap_x = _E2M1_MAX * _FP8_E4M3_MAX * 1.0
                    cap_w = _E2M1_MAX * _FP8_E4M3_MAX * w_s
                    q_shift = safe_radix_shift(cap_x * cap_w, D)

                # Exact int64 O(log D) GEMM reduction for Sequence A's logits: (T, V, D) -> (T, V)
                prod = xa_q[:, None, :] * w_q[None, :, :]
                out_a, l1_r, ovf = int64_tree_sum_checked(prod, q_shift=q_shift, axis=-1, n_splits=1)
                worst_l1 = max(worst_l1, l1_r)
                any_ovf = any_ovf or ovf
                seq_a_outs[bname] = out_a
                seq_a_scales[bname] = sa_blk
                digests.append(sha256_fp32_bytes(out_a))

            ref_out = seq_a_outs["B1"]
            ref_sc = seq_a_scales["B1"]
            max_ulp = max(max_ulp_diff_fp32(ref_out, seq_a_outs[k]) for k in batches)
            # Measure E4M3 exponent shift on nonzero block scales of Sequence A
            max_exp_shift = 0.0
            for k in batches:
                nz = (ref_sc > 0.0) & (seq_a_scales[k] > 0.0)
                if np.any(nz):
                    sh = float(np.max(np.abs(np.log2(seq_a_scales[k][nz] / ref_sc[nz]))))
                    max_exp_shift = max(max_exp_shift, sh)

            rec = per_method[meth]
            rec["unique_digests"].append(len(set(digests)))
            rec["max_ulp_vs_b1"].append(max_ulp)
            rec["max_e4m3_exp_shift"].append(max_exp_shift)
            rec["mse_b1"].append(float(np.mean((seq_a_outs["B1"] - logits_ref) ** 2)))
            rec["mse_b8_8x"].append(float(np.mean((seq_a_outs["B8_8x"] - logits_ref) ** 2)))
            rec["mse_b8_64x"].append(float(np.mean((seq_a_outs["B8_64x"] - logits_ref) ** 2)))
            rec["dnll_b1"].append(_nll(seq_a_outs["B1"]) - nll_ref)
            rec["dnll_b8_64x"].append(_nll(seq_a_outs["B8_64x"]) - nll_ref)
            rec["max_l1_ratio"].append(worst_l1)
            rec["overflow"].append(any_ovf)

    summary: dict[str, Any] = {}
    for m, rec in per_method.items():
        summary[m] = {
            "unique_digests_of_4_max": int(max(rec["unique_digests"])),
            "unique_digests_per_seed": rec["unique_digests"],
            "max_ulp_vs_b1": int(max(rec["max_ulp_vs_b1"])),
            "max_e4m3_exp_shift_bits": float(max(rec["max_e4m3_exp_shift"])),
            "mse_b1_mean": float(np.mean(rec["mse_b1"])),
            "mse_b8_8x_mean": float(np.mean(rec["mse_b8_8x"])),
            "mse_b8_64x_mean": float(np.mean(rec["mse_b8_64x"])),
            "dnll_b1_mean": float(np.mean(rec["dnll_b1"])),
            "dnll_b8_64x_mean": float(np.mean(rec["dnll_b8_64x"])),
            "max_l1_ratio_to_2p63": float(max(rec["max_l1_ratio"])),
            "any_overflow": bool(any(rec["overflow"])),
            "pass_0ulp": bool(max(rec["unique_digests"]) == 1 and max(rec["max_ulp_vs_b1"]) == 0),
        }
    return summary


# ---------------------------------------------------------------------------
# TEST 2: R3 Split-K GEMM & Split-KV Attention + 20 Permutations + 4 Outlier Regimes
# ---------------------------------------------------------------------------

def run_test2_split_and_attention_parity(seeds: list[int]) -> dict[str, Any]:
    """Reproduce R3's Split-K / Split-KV dynamic-E4M3 counterexample & test Fix A vs Fix B1/B2
    across Split in {1, 2, 4, 8, 16, 64}, 20 random tile permutations, 4 outlier regimes
    (1x Clean, 8x, 64x, 1000x extreme), and 2-ULP MUFU.EX2 hardware model!
    """
    # 2A: Split-K GEMM (K=1024 = 64 blocks of 16, M=8, N=16)
    K_gemm, M_gemm, N_gemm = 1024, 8, 16
    splits_grid = [1, 2, 4, 8, 16, 64]
    n_blocks = K_gemm // 16
    n_perms = 20

    # 2B: Split-KV Attention + Logits (T_kv=256 = 16 blocks of 16, Q_len=32, D=64, V_vocab=64)
    T_kv, Q_len, D_att, V_voc = 256, 32, 64, 64
    att_splits = [1, 2, 4, 8, 16]

    regimes = [
        ("Clean_1x", 1.0),
        ("Outlier_8x", 8.0),
        ("Outlier_64x", 64.0),
        ("Extreme_1000x", 1000.0),
    ]
    methods = [
        "Baseline_FP32_NonDet",
        "Baseline_PerSplit_DynE4M3_Int64",
        "FixA_2Pass_Pow2GlobalAmax_Int64",
        "FixB1_StaticCal_TileE4M3_Int64",
        "FixB2_UnitTile_E4M3_Int64",
    ]

    results: dict[str, dict[str, Any]] = {}

    for reg_name, spike_mult in regimes:
        agg: dict[str, dict[str, list[Any]]] = {
            m: {
                "gemm_split_digests": [],
                "gemm_perm_digests": [],
                "gemm_max_ulp": [],
                "gemm_mse": [],
                "att_split_digests": [],
                "att_perm_digests": [],
                "att_max_ulp": [],
                "att_dnll": [],
                "att_mufu2_split_digests": [],
                "max_l1_ratio": [],
                "overflow": [],
            }
            for m in methods
        }

        for seed in seeds:
            rng = np.random.default_rng(20_000 + seed * 100 + int(spike_mult))
            # Calibration clean scale (calibrated on Clean_1x distribution only!)
            rng_cal = np.random.default_rng(20_000 + seed * 100)
            x_cal_g = rng_cal.standard_normal((M_gemm, K_gemm))
            s_cal_g = ceil_pow2(float(np.max(np.abs(x_cal_g))) / (_E2M1_MAX * _FP8_E4M3_MAX))
            v_cal_a = rng_cal.standard_normal((T_kv, D_att))
            s_cal_v = ceil_pow2(float(np.max(np.abs(v_cal_a))) / (_E2M1_MAX * _FP8_E4M3_MAX))

            # --- 2A Data: Split-K GEMM ---
            A = rng.standard_normal((M_gemm, K_gemm))
            B_mat = rng.standard_normal((N_gemm, K_gemm)) / math.sqrt(K_gemm)
            if spike_mult > 1.0:
                # Inject localized heavy-tail spike in a few elements (realistic LLM outlier channel!)
                A[0, 37] = spike_mult * 3.5
                A[3, 519] = -spike_mult * 2.8
                if spike_mult >= 1000.0:
                    # Also test realistic high-magnitude regime (|A| ~ 4000)
                    A[1, 777] = 4096.0
            Y_ref = A @ B_mat.T  # (M, N)
            w_s_b = ceil_pow2(float(np.max(np.abs(B_mat))) / (_E2M1_MAX * _FP8_E4M3_MAX))
            B_q, _ = quantize_nvfp4_blocks16(B_mat, w_s_b, use_fp32_global=False)

            # Generate 20 deterministic block-16 permutations
            perms_gemm = [rng.permutation(n_blocks) for _ in range(n_perms)]

            # --- 2B Data: Split-KV Attention + Logits ---
            Q_mat = rng.standard_normal((Q_len, D_att))
            K_mat = rng.standard_normal((T_kv, D_att))
            V_mat = rng.standard_normal((T_kv, D_att))
            W_head = rng.standard_normal((V_voc, D_att)) / math.sqrt(D_att)
            if spike_mult > 1.0:
                # Inject outlier into key/value memory slot (like attention-sink token!)
                V_mat[42, 11] = spike_mult * 3.0
                V_mat[191, 53] = -spike_mult * 2.5

            # Exact FP64 attention reference
            inv_sqrt_d = 1.0 / math.sqrt(D_att)
            S_ref = (Q_mat @ K_mat.T) * inv_sqrt_d  # (Q_len, T_kv)
            m_ref = np.max(S_ref, axis=-1, keepdims=True)
            P_ref = np.exp2((S_ref - m_ref) * math.log2(math.e))
            P_ref = P_ref / np.sum(P_ref, axis=-1, keepdims=True)
            O_ref = P_ref @ V_mat  # (Q_len, D_att)
            L_ref = O_ref @ W_head.T  # (Q_len, V_voc)
            pr_t = np.exp(L_ref - np.max(L_ref, axis=-1, keepdims=True))
            pr_t /= np.sum(pr_t, axis=-1, keepdims=True)

            def _nll_att(lg: np.ndarray) -> float:
                mx = np.max(lg, axis=-1, keepdims=True)
                log_p = lg - mx - np.log(np.sum(np.exp(lg - mx), axis=-1, keepdims=True))
                return float(-np.mean(np.sum(pr_t * log_p, axis=-1)))

            nll_att_ref = _nll_att(L_ref)
            n_att_blks = T_kv // 16
            perms_att = [rng.permutation(n_att_blks) for _ in range(n_perms)]

            # Helper to quantize A along K for each method
            def _eval_gemm(meth: str, n_sp: int, blk_perm: np.ndarray | None) -> tuple[np.ndarray, float, bool]:
                if blk_perm is not None:
                    idx_k = np.concatenate([np.arange(b * 16, (b + 1) * 16) for b in blk_perm])
                    A_p = A[:, idx_k]
                    Bq_p = B_q[:, idx_k]
                else:
                    A_p = A
                    Bq_p = B_q

                if meth == "Baseline_FP32_NonDet":
                    # Non-associative FP32 Split-K reduction
                    A32 = A_p.astype(np.float32)
                    B32 = Bq_p.astype(np.float32)
                    ch = K_gemm // n_sp
                    acc = np.zeros((M_gemm, N_gemm), dtype=np.float32)
                    for s in range(n_sp):
                        part = A32[:, s * ch : (s + 1) * ch] @ B32[:, s * ch : (s + 1) * ch].T
                        acc = acc + part
                    return acc.astype(np.float64), 0.0, False

                if meth == "Baseline_PerSplit_DynE4M3_Int64":
                    # R3 Counterexample: each Split-K partition computes its OWN dynamic E4M3 amax!
                    ch = K_gemm // n_sp
                    A_q_parts = []
                    for s in range(n_sp):
                        sub = A_p[:, s * ch : (s + 1) * ch]
                        s_loc = float(np.max(np.abs(sub))) / (_E2M1_MAX * _FP8_E4M3_MAX)
                        sub_q, _ = quantize_nvfp4_blocks16(sub, s_loc, use_fp32_global=True)
                        A_q_parts.append(sub_q)
                    A_q = np.concatenate(A_q_parts, axis=1)
                    prod = A_q[:, None, :] * Bq_p[None, :, :]
                    # Use safe shift here so ONLY the dynamic E4M3 scale leak is isolated!
                    q_sh = safe_radix_shift(float(np.max(np.abs(prod))), K_gemm)
                    return int64_tree_sum_checked(prod, q_shift=q_sh, axis=-1, n_splits=n_sp)

                if meth == "FixA_2Pass_Pow2GlobalAmax_Int64":
                    # Pass 1: exact associative per-row max over ALL K -> power-of-2 scale!
                    A_q = np.empty_like(A_p)
                    row_max_prod = 0.0
                    b_absmax = float(np.max(np.abs(Bq_p)))
                    for r in range(M_gemm):
                        m_row = float(np.max(np.abs(A_p[r])))
                        s_row = ceil_pow2(m_row / (_E2M1_MAX * _FP8_E4M3_MAX))
                        A_q[r], _ = quantize_nvfp4_blocks16(A_p[r], s_row, use_fp32_global=False)
                        row_max_prod = max(row_max_prod, float(np.max(np.abs(A_q[r]))) * b_absmax)
                    q_sh = safe_radix_shift(row_max_prod, K_gemm)
                    prod = A_q[:, None, :] * Bq_p[None, :, :]
                    return int64_tree_sum_checked(prod, q_shift=q_sh, axis=-1, n_splits=n_sp)

                if meth == "FixB1_StaticCal_TileE4M3_Int64":
                    # 1-pass static calibration power-of-2 scale -> tile-invariant!
                    A_q, _ = quantize_nvfp4_blocks16(A_p, s_cal_g, use_fp32_global=False)
                    cap = (_E2M1_MAX * _FP8_E4M3_MAX * s_cal_g) * (_E2M1_MAX * _FP8_E4M3_MAX * w_s_b)
                    q_sh = safe_radix_shift(cap, K_gemm)
                    prod = A_q[:, None, :] * Bq_p[None, :, :]
                    return int64_tree_sum_checked(prod, q_shift=q_sh, axis=-1, n_splits=n_sp)

                # FixB2_UnitTile_E4M3_Int64: 1-pass unit scale s_glob=1.0
                A_q, _ = quantize_nvfp4_blocks16(A_p, 1.0, use_fp32_global=False)
                cap = (_E2M1_MAX * _FP8_E4M3_MAX * 1.0) * (_E2M1_MAX * _FP8_E4M3_MAX * w_s_b)
                q_sh = safe_radix_shift(cap, K_gemm)
                prod = A_q[:, None, :] * Bq_p[None, :, :]
                return int64_tree_sum_checked(prod, q_shift=q_sh, axis=-1, n_splits=n_sp)

            # Helper to evaluate Split-KV Attention + Softmax (with optional 2-ULP MUFU.EX2)
            def _eval_attn(
                meth: str,
                n_sp: int,
                blk_perm: np.ndarray | None,
                mufu_ulp: int = 0,
            ) -> tuple[np.ndarray, float, bool]:
                if blk_perm is not None:
                    idx_t = np.concatenate([np.arange(b * 16, (b + 1) * 16) for b in blk_perm])
                    K_p = K_mat[idx_t]
                    V_p = V_mat[idx_t]
                else:
                    K_p = K_mat
                    V_p = V_mat

                # Scores: FP32 dot product along fixed D_att (not split across KV)
                scores = ((Q_mat.astype(np.float32) @ K_p.astype(np.float32).T) * np.float32(inv_sqrt_d)).astype(np.float64)

                if meth == "Baseline_FP32_NonDet":
                    # Online FlashDecoding-style Split-KV FP32 reduction (non-associative!)
                    ch = T_kv // n_sp
                    m_acc = np.full((Q_len, 1), -1e30, dtype=np.float32)
                    l_acc = np.zeros((Q_len, 1), dtype=np.float32)
                    o_acc = np.zeros((Q_len, D_att), dtype=np.float32)
                    for s in range(n_sp):
                        sc_s = scores[:, s * ch : (s + 1) * ch].astype(np.float32)
                        v_s = V_p[s * ch : (s + 1) * ch].astype(np.float32)
                        m_s = np.max(sc_s, axis=-1, keepdims=True)
                        p_s = np.exp2((sc_s - m_s) * np.float32(math.log2(math.e))).astype(np.float32)
                        l_s = np.sum(p_s, axis=-1, keepdims=True, dtype=np.float32)
                        o_s = p_s @ v_s
                        m_new = np.maximum(m_acc, m_s)
                        a_old = np.exp2((m_acc - m_new) * np.float32(math.log2(math.e))).astype(np.float32)
                        a_new = np.exp2((m_s - m_new) * np.float32(math.log2(math.e))).astype(np.float32)
                        o_acc = o_acc * a_old + o_s * a_new
                        l_acc = l_acc * a_old + l_s * a_new
                        m_acc = m_new
                    o_fin = (o_acc / l_acc).astype(np.float64)
                    return o_fin @ W_head.T, 0.0, False

                # Pass-1 exact associative global softmax max m_q = max_j scores[q, j]
                m_glob = np.max(scores, axis=-1, keepdims=True)
                ex_arg = (scores - m_glob) * math.log2(math.e)
                w_exp = mufu_ex2_fp32(ex_arg, perturb_ulp=mufu_ulp)  # in (0, 1]

                # Quantize V_p (transposed so block-16 aligns along KV/token-groups of 16!)
                if meth == "Baseline_PerSplit_DynE4M3_Int64":
                    # R3 Counterexample: each Split-KV partition computes its OWN dynamic E4M3 V scale!
                    ch = T_kv // n_sp
                    vq_parts = []
                    for s in range(n_sp):
                        sub_v = V_p[s * ch : (s + 1) * ch].T  # (D_att, ch), ch % 16 == 0
                        s_loc = float(np.max(np.abs(sub_v))) / (_E2M1_MAX * _FP8_E4M3_MAX)
                        sub_vq, _ = quantize_nvfp4_blocks16(sub_v, s_loc, use_fp32_global=True)
                        vq_parts.append(sub_vq.T)
                    V_q = np.concatenate(vq_parts, axis=0)
                    q_sh_d = safe_radix_shift(1.0, T_kv)
                    q_sh_n = safe_radix_shift(float(np.max(np.abs(V_q))), T_kv)
                elif meth == "FixA_2Pass_Pow2GlobalAmax_Int64":
                    # Pass 1 ALREADY scans KV for m_glob -> fuse exact per-sequence amax(V) at 0 extra passes!
                    s_v_glob = ceil_pow2(float(np.max(np.abs(V_p))) / (_E2M1_MAX * _FP8_E4M3_MAX))
                    V_q_t, _ = quantize_nvfp4_blocks16(V_p.T, s_v_glob, use_fp32_global=False)
                    V_q = V_q_t.T
                    q_sh_d = safe_radix_shift(1.0, T_kv)
                    q_sh_n = safe_radix_shift(float(np.max(np.abs(V_q))), T_kv)
                elif meth == "FixB1_StaticCal_TileE4M3_Int64":
                    # 1-pass static calibration scale on V blocks
                    V_q_t, _ = quantize_nvfp4_blocks16(V_p.T, s_cal_v, use_fp32_global=False)
                    V_q = V_q_t.T
                    q_sh_d = safe_radix_shift(1.0, T_kv)
                    q_sh_n = safe_radix_shift(_E2M1_MAX * _FP8_E4M3_MAX * s_cal_v, T_kv)
                else:
                    # FixB2: 1-pass unit scale s_glob=1.0
                    V_q_t, _ = quantize_nvfp4_blocks16(V_p.T, 1.0, use_fp32_global=False)
                    V_q = V_q_t.T
                    q_sh_d = safe_radix_shift(1.0, T_kv)
                    q_sh_n = safe_radix_shift(_E2M1_MAX * _FP8_E4M3_MAX * 1.0, T_kv)

                # Exact int64 O(log T_kv) reduction for denominator & numerator!
                denom, l1_d, ovf_d = int64_tree_sum_checked(w_exp, q_shift=q_sh_d, axis=-1, n_splits=n_sp)
                # (Q_len, D_att, T_kv)
                wv = w_exp[:, None, :] * V_q.T[None, :, :]
                num, l1_n, ovf_n = int64_tree_sum_checked(wv, q_shift=q_sh_n, axis=-1, n_splits=n_sp)
                out_att = (num / denom[:, None]).astype(np.float32).astype(np.float64)
                logits = (out_att.astype(np.float32) @ W_head.astype(np.float32).T).astype(np.float64)
                return logits, max(l1_d, l1_n), (ovf_d or ovf_n)

            for meth in methods:
                # GEMM Split-K sweep
                sp_outs = []
                sp_digs = []
                worst_l1 = 0.0
                any_ovf = False
                for n_sp in splits_grid:
                    o_g, l1_r, ovf = _eval_gemm(meth, n_sp, None)
                    sp_outs.append(o_g)
                    sp_digs.append(sha256_fp32_bytes(o_g))
                    worst_l1 = max(worst_l1, l1_r)
                    any_ovf = any_ovf or ovf
                # GEMM 20-permutation sweep (with Split-K=4)
                pm_outs = []
                pm_digs = []
                for perm in perms_gemm:
                    o_g, l1_r, ovf = _eval_gemm(meth, 4, perm)
                    pm_outs.append(o_g)
                    pm_digs.append(sha256_fp32_bytes(o_g))
                    worst_l1 = max(worst_l1, l1_r)
                    any_ovf = any_ovf or ovf

                ref_g0 = sp_outs[0]
                g_max_ulp = max(
                    max(max_ulp_diff_fp32(ref_g0, o) for o in sp_outs),
                    max(max_ulp_diff_fp32(ref_g0, o) for o in pm_outs),
                )
                g_mse = float(np.mean((ref_g0 - Y_ref) ** 2))

                # Attention Split-KV sweep (exact exp2 & 2-ULP MUFU.EX2)
                att_sp_outs = []
                att_sp_digs = []
                att_mufu_digs = []
                for n_sp in att_splits:
                    o_a, l1_r, ovf = _eval_attn(meth, n_sp, None, mufu_ulp=0)
                    att_sp_outs.append(o_a)
                    att_sp_digs.append(sha256_fp32_bytes(o_a))
                    worst_l1 = max(worst_l1, l1_r)
                    any_ovf = any_ovf or ovf
                    o_m, _, _ = _eval_attn(meth, n_sp, None, mufu_ulp=2)
                    att_mufu_digs.append(sha256_fp32_bytes(o_m))

                att_pm_outs = []
                att_pm_digs = []
                for perm in perms_att:
                    o_a, l1_r, ovf = _eval_attn(meth, 4, perm, mufu_ulp=0)
                    att_pm_outs.append(o_a)
                    att_pm_digs.append(sha256_fp32_bytes(o_a))
                    worst_l1 = max(worst_l1, l1_r)
                    any_ovf = any_ovf or ovf

                ref_a0 = att_sp_outs[0]
                a_max_ulp = max(
                    max(max_ulp_diff_fp32(ref_a0, o) for o in att_sp_outs),
                    max(max_ulp_diff_fp32(ref_a0, o) for o in att_pm_outs),
                )
                a_dnll = _nll_att(ref_a0) - nll_att_ref

                rec = agg[meth]
                rec["gemm_split_digests"].append(len(set(sp_digs)))
                rec["gemm_perm_digests"].append(len(set(pm_digs)))
                rec["gemm_max_ulp"].append(g_max_ulp)
                rec["gemm_mse"].append(g_mse)
                rec["att_split_digests"].append(len(set(att_sp_digs)))
                rec["att_perm_digests"].append(len(set(att_pm_digs)))
                rec["att_max_ulp"].append(a_max_ulp)
                rec["att_dnll"].append(a_dnll)
                rec["att_mufu2_split_digests"].append(len(set(att_mufu_digs)))
                rec["max_l1_ratio"].append(worst_l1)
                rec["overflow"].append(any_ovf)

        reg_summary: dict[str, Any] = {}
        for meth, rec in agg.items():
            reg_summary[meth] = {
                "gemm_split_digests_of_6_max": int(max(rec["gemm_split_digests"])),
                "gemm_perm_digests_of_20_max": int(max(rec["gemm_perm_digests"])),
                "gemm_max_ulp": int(max(rec["gemm_max_ulp"])),
                "gemm_mse_mean": float(np.mean(rec["gemm_mse"])),
                "att_split_digests_of_5_max": int(max(rec["att_split_digests"])),
                "att_perm_digests_of_20_max": int(max(rec["att_perm_digests"])),
                "att_mufu2_split_digests_of_5_max": int(max(rec["att_mufu2_split_digests"])),
                "att_max_ulp": int(max(rec["att_max_ulp"])),
                "att_dnll_mean": float(np.mean(rec["att_dnll"])),
                "att_dnll_max": float(max(rec["att_dnll"])),
                "max_l1_ratio_to_2p63": float(max(rec["max_l1_ratio"])),
                "any_overflow": bool(any(rec["overflow"])),
                "pass_0ulp_all": bool(
                    max(rec["gemm_split_digests"]) == 1
                    and max(rec["gemm_perm_digests"]) == 1
                    and max(rec["att_split_digests"]) == 1
                    and max(rec["att_perm_digests"]) == 1
                    and max(rec["att_mufu2_split_digests"]) == 1
                    and max(rec["gemm_max_ulp"]) == 0
                    and max(rec["att_max_ulp"]) == 0
                ),
            }
        results[reg_name] = reg_summary
    return results


# ---------------------------------------------------------------------------
# TEST 3: R2/R3 Exact int64 Overflow Ceiling (2^30 * 2^20 * 2^13 = 2^63)
# ---------------------------------------------------------------------------

def run_test3_int64_overflow_audit() -> dict[str, Any]:
    """Reproduce exact 2^30 * 2^20 * 2^13 = 2^63 overflow on naive Q=30 vs Fix A & Fix B."""
    cases = [
        ("N1024_x1", 1024, 1.0),
        ("N1024_x8192", 1024, 8192.0),
        ("N65536_x8192", 65536, 8192.0),
        ("N1048576_x8192_R3_CEILING", 1 << 20, 8192.0),
        ("N1048576_x100000_HEAVY", 1 << 20, 100_000.0),
    ]
    rows: list[dict[str, Any]] = []
    for name, n_elem, x_mag in cases:
        # Exact worst-case all-positive vector (every element = x_mag) to test L1 ceiling!
        # Analytical L1 sum at Q=30:
        l1_q30 = float(n_elem) * float(x_mag) * math.ldexp(1.0, 30)
        ovf_q30 = l1_q30 >= float(_INT64_MAX)

        # Fix A adaptive safe Q_safe:
        q_a = safe_radix_shift(x_mag, n_elem)
        l1_a = float(n_elem) * float(x_mag) * math.ldexp(1.0, q_a)
        ovf_a = l1_a >= float(_INT64_MAX)

        # Fix B static safe Q_fix (calibrated for cap = 2688 * 2^4 = 43008, clamping above cap):
        static_cap = 2688.0 * 16.0
        q_b = safe_radix_shift(static_cap, n_elem)
        x_clamped = min(x_mag, static_cap)
        l1_b = float(n_elem) * x_clamped * math.ldexp(1.0, q_b)
        ovf_b = l1_b >= float(_INT64_MAX)
        clamped_b = x_mag > static_cap

        # Live verification on concrete array for N <= 65536 (and exact Python int for N=1M!)
        if n_elem <= 65536:
            vec = np.full(n_elem, x_mag, dtype=np.float64)
            res_q30, r_q30, o_q30 = int64_tree_sum_checked(vec, q_shift=30, axis=0, n_splits=16)
            res_a, r_a, o_a = int64_tree_sum_checked(vec, q_shift=q_a, axis=0, n_splits=16)
            _require(o_q30 == ovf_q30 and o_a == ovf_a, f"Overflow check mismatch on {name}")
            rel_err_a = abs(float(res_a) - n_elem * x_mag) / max(1.0, n_elem * x_mag)
            rel_err_q30 = abs(float(res_q30) - n_elem * x_mag) / max(1.0, n_elem * x_mag)
        else:
            # Exact Python arbitrary-precision two's-complement wrap check for N=1,048,576
            term_q30 = int(round(x_mag * math.ldexp(1.0, 30)))
            exact_sum_q30 = n_elem * term_q30
            wrapped_q30 = exact_sum_q30 & ((1 << 64) - 1)
            if wrapped_q30 >= (1 << 63):
                wrapped_q30 -= (1 << 64)
            res_q30_val = float(wrapped_q30) * math.ldexp(1.0, -30)
            rel_err_q30 = abs(res_q30_val - n_elem * x_mag) / (n_elem * x_mag)

            term_a = int(round(x_mag * math.ldexp(1.0, q_a)))
            exact_sum_a = n_elem * term_a
            _require(abs(exact_sum_a) < _INT64_MAX, f"Fix A overflowed on {name}!")
            res_a_val = float(exact_sum_a) * math.ldexp(1.0, -q_a)
            rel_err_a = abs(res_a_val - n_elem * x_mag) / (n_elem * x_mag)

        rows.append({
            "case": name,
            "N": n_elem,
            "x_mag": x_mag,
            "naive_Q30_ratio_2p63": l1_q30 / float(1 << 63),
            "naive_Q30_overflow": ovf_q30,
            "naive_Q30_rel_err": rel_err_q30,
            "fixA_Q_safe": q_a,
            "fixA_ratio_2p63": l1_a / float(1 << 63),
            "fixA_overflow": ovf_a,
            "fixA_rel_err": rel_err_a,
            "fixB_Q_static": q_b,
            "fixB_ratio_2p63": l1_b / float(1 << 63),
            "fixB_overflow": ovf_b,
            "fixB_clamped_outlier": clamped_b,
        })
    return {"cases": rows}


# ---------------------------------------------------------------------------
# Main Driver
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    seeds = [0, 1, 2, 3, 4]

    t1 = run_test1_batch_amax_leak(seeds)
    t2 = run_test2_split_and_attention_parity(seeds)
    t3 = run_test3_int64_overflow_audit()

    # Verify strict Gate 0 assertions via _require
    _require(not t1["DynBatch_NVFP4_Int64"]["pass_0ulp"], "Expected R1 batch counterexample to FAIL")
    _require(t1["FixA_2Pass_Pow2SeqAmax_Int64"]["pass_0ulp"], "Expected Fix A to PASS Test 1")
    _require(t1["FixB1_StaticCal_TileE4M3_Int64"]["pass_0ulp"], "Expected Fix B1 to PASS Test 1")
    _require(t1["FixB2_UnitTile_E4M3_Int64"]["pass_0ulp"], "Expected Fix B2 to PASS Test 1")

    for reg_name in ("Clean_1x", "Outlier_8x", "Outlier_64x", "Extreme_1000x"):
        _require(
            not t2[reg_name]["Baseline_PerSplit_DynE4M3_Int64"]["pass_0ulp_all"],
            f"Expected R3 Split counterexample to FAIL on {reg_name}",
        )
        _require(
            t2[reg_name]["FixA_2Pass_Pow2GlobalAmax_Int64"]["pass_0ulp_all"],
            f"Expected Fix A to PASS 0-ULP on {reg_name}",
        )
        _require(
            t2[reg_name]["FixB1_StaticCal_TileE4M3_Int64"]["pass_0ulp_all"],
            f"Expected Fix B1 to PASS 0-ULP on {reg_name}",
        )
        _require(
            t2[reg_name]["FixB2_UnitTile_E4M3_Int64"]["pass_0ulp_all"],
            f"Expected Fix B2 to PASS 0-ULP on {reg_name}",
        )

    # Check Fix A satisfies IC hard Delta-NLL <= +0.002 kill gate across Clean/8x/64x
    # (and report Extreme_1000x separately alongside Baseline_PerSplit_DynE4M3!)
    fix_a_max_dnll_std = max(
        t2[r]["FixA_2Pass_Pow2GlobalAmax_Int64"]["att_dnll_max"]
        for r in ("Clean_1x", "Outlier_8x", "Outlier_64x")
    )
    fix_a_max_dnll_all = max(t2[r]["FixA_2Pass_Pow2GlobalAmax_Int64"]["att_dnll_max"] for r in t2)
    fix_a_mean_dnll_1000x = t2["Extreme_1000x"]["FixA_2Pass_Pow2GlobalAmax_Int64"]["att_dnll_mean"]
    dyn_mean_dnll_1000x = t2["Extreme_1000x"]["Baseline_PerSplit_DynE4M3_Int64"]["att_dnll_mean"]
    fix_b1_dnll_clean = t2["Clean_1x"]["FixB1_StaticCal_TileE4M3_Int64"]["att_dnll_max"]
    fix_b1_dnll_1000x = t2["Extreme_1000x"]["FixB1_StaticCal_TileE4M3_Int64"]["att_dnll_max"]
    fix_b2_dnll_64x = t2["Outlier_64x"]["FixB2_UnitTile_E4M3_Int64"]["att_dnll_max"]
    fix_b2_dnll_1000x = t2["Extreme_1000x"]["FixB2_UnitTile_E4M3_Int64"]["att_dnll_max"]

    gate0_pass_parity = (
        t1["FixA_2Pass_Pow2SeqAmax_Int64"]["pass_0ulp"]
        and all(t2[r]["FixA_2Pass_Pow2GlobalAmax_Int64"]["pass_0ulp_all"] for r in t2)
        and all(not c["fixA_overflow"] for c in t3["cases"])
    )
    gate0_pass_dnll = fix_a_max_dnll_std <= 0.002 and (fix_a_mean_dnll_1000x - dyn_mean_dnll_1000x) <= 0.002
    gate0_verdict = "PASS" if (gate0_pass_parity and gate0_pass_dnll) else "FAIL"

    payload: dict[str, Any] = {
        "gate0_verdict": gate0_verdict,
        "seeds": seeds,
        "test1_batch_amax_leak": t1,
        "test2_split_and_attention_parity": t2,
        "test3_int64_overflow_audit": t3,
        "headline": {
            "r1_batch_leak_reproduced": not t1["DynBatch_NVFP4_Int64"]["pass_0ulp"],
            "r3_split_leak_reproduced": not t2["Clean_1x"]["Baseline_PerSplit_DynE4M3_Int64"]["pass_0ulp_all"],
            "r3_overflow_2p63_reproduced": bool(t3["cases"][3]["naive_Q30_overflow"]),
            "fixA_0ulp_all_regimes": all(t2[r]["FixA_2Pass_Pow2GlobalAmax_Int64"]["pass_0ulp_all"] for r in t2),
            "fixA_max_dnll_clean_to_64x": fix_a_max_dnll_std,
            "fixA_max_dnll_all_regimes": fix_a_max_dnll_all,
            "fixA_vs_dyn_dnll_1000x": fix_a_mean_dnll_1000x - dyn_mean_dnll_1000x,
            "fixB1_dnll_clean_max": fix_b1_dnll_clean,
            "fixB1_dnll_1000x_max": fix_b1_dnll_1000x,
            "fixB2_dnll_64x_max": fix_b2_dnll_64x,
            "fixB2_dnll_1000x_max": fix_b2_dnll_1000x,
        },
    }

    det_bytes = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    det_sha = hashlib.sha256(det_bytes).hexdigest()
    elapsed = time.perf_counter() - t0
    payload["deterministic_sha256"] = det_sha
    payload["wall_sec"] = round(elapsed, 3)

    out_path = Path(__file__).resolve().parent / "detreduce_gate0_results.json"
    out_path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print(f"=== DAY-1 $0 CPU GATE 0 VERDICT: {gate0_verdict} ({elapsed:.2f}s) | det_sha256={det_sha[:16]} ===")
    print("\n--- Test 1: R1 Batch-Amax Leak (B in {1, 2_8x, 8_8x, 8_64x}, 5 seeds) ---")
    for m, v in t1.items():
        print(
            f"  {m:32s} | digs={v['unique_digests_of_4_max']}/4 | maxULP={v['max_ulp_vs_b1']:8d} "
            f"| expShift={v['max_e4m3_exp_shift_bits']:.1f}b | MSE(B1/64x)={v['mse_b1_mean']:.5f}/{v['mse_b8_64x_mean']:.5f} "
            f"| dNLL(B1/64x)={v['dnll_b1_mean']:+.5f}/{v['dnll_b8_64x_mean']:+.5f} | L1/2^63={v['max_l1_ratio_to_2p63']:.3f}"
        )

    print("\n--- Test 2: R3 Split-K / Split-KV & 20-Perm Parity + Attention dNLL (5 seeds) ---")
    for reg_name, rdict in t2.items():
        print(f"  [{reg_name}]")
        for m, v in rdict.items():
            print(
                f"    {m:32s} | GEMM sp={v['gemm_split_digests_of_6_max']}/6 pm={v['gemm_perm_digests_of_20_max']}/20 "
                f"ULP={v['gemm_max_ulp']:6d} MSE={v['gemm_mse_mean']:.5f} "
                f"| ATT sp={v['att_split_digests_of_5_max']}/5 pm={v['att_perm_digests_of_20_max']}/20 "
                f"MUFU2={v['att_mufu2_split_digests_of_5_max']}/5 dNLL={v['att_dnll_mean']:+.5f} (max {v['att_dnll_max']:+.5f})"
            )

    print("\n--- Test 3: R2/R3 Signed int64 Overflow Audit (2^30 * 2^20 * 2^13 = 2^63) ---")
    for c in t3["cases"]:
        print(
            f"  {c['case']:28s} | Q30: ratio={c['naive_Q30_ratio_2p63']:8.3f} ovf={str(c['naive_Q30_overflow']):5s} "
            f"relErr={c['naive_Q30_rel_err']:.2e} | FixA(Q={c['fixA_Q_safe']:3d}): ratio={c['fixA_ratio_2p63']:.3f} "
            f"ovf={str(c['fixA_overflow']):5s} relErr={c['fixA_rel_err']:.2e} | FixB(Q={c['fixB_Q_static']:3d}): "
            f"ovf={str(c['fixB_overflow']):5s} clamped={c['fixB_clamped_outlier']}"
        )


if __name__ == "__main__":
    main()
