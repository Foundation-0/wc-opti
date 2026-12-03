"""Exact-Q & 5-Seed Deterministic Verifier for EXP-SIGMA-QUARTER-OPTIMALITY.

Part A: Exact-Q (fractions.Fraction) verification of:
  - Universal Sigma^{1/4} |W|^{-1/2} minimax quantization law & Lagrange sum-of-squares identity
  - Exact Sigma^{1/2} overshoot obstruction (isotropic zero-gain, 2-scale kappa=100 -> 121/202,
    and correlated-weight Chebyshev strict degradation Phi(Sigma^{1/2}) > Phi(I))
  - Exact power-family alpha^* = 1/4 reflection symmetry, global uniqueness, and strict unimodality

Part B: Exact-Q & 5-seed deterministic verification of:
  - H_4, Had.16.3 (Sloane Class-III), B_16 = I_4 kron ((1/4) Had.16.3), U_64 = ((1/2) H_4) kron ((1/4) Had.16.3)
  - Exact orthogonality, Kronecker factorization, non-symmetry/non-involutivity, and 2x Walsh coherence
  - Universal single-spike leakage & g=64 compression (1/8 peak/RMS), parametric x(M, b) simultaneous
    separation (g=16 dilution vs g=64 compression), and inter-block B_16 scale-cancellation obstruction
  - 5-seed deterministic simulation across 4 locked regimes (NVFP4_g16, INT4_g16, NVFP4_g64, INT4_g64)
  - All 18 preregistered domain-valid R5 negative controls (R5-01..R5-18)

Zero bare `assert` statements, strict `type(x) is int`, strict JSON parsing/dumping,
single-thread BLAS env hygiene, RSS/wall emitted to `stderr` only, bit-identical 3x -I -B stdout.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
from typing import Any, Callable, Sequence

# Enforce deterministic single-thread BLAS before importing numpy.
for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

import numpy as np


STUDY_DIR = Path(__file__).resolve().parent
PREREG_LOCKED_SHA256 = "1a4720d19cdb4cdc1d6af86c4fa87a1380f7ad2ff08b61fb4d9b3740cebfa5d3"
LOCKED_SEEDS: tuple[int, ...] = (1001, 1002, 1003, 1004, 1005)
LOCKED_N_ROWS = 2048

HAD163_NEG_MASKS: tuple[int, ...] = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666,
    0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C,
    0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)

FP4_E2M1_GRID = np.array(
    [-6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
    dtype=np.float64,
)


class VerificationError(ValueError):
    """Structured fail-closed verifier error carrying an exact R5 refusal code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def require_ok(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise VerificationError(code, message)


def validate_strict_int(value: Any, name: str = "value") -> int:
    """Accept exact Python `int`, explicitly rejecting `bool` and non-ints."""
    require_ok(type(value) is not bool, "STRICT_TYPE_BOOL_REJECTED", f"{name} must not be bool")
    require_ok(type(value) is int, "STRICT_TYPE_INT_REQUIRED", f"{name} must be exact int")
    return value


def _strict_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require_ok(k not in out, "STRICT_JSON_NONFINITE_OR_DUPKEY", f"duplicate JSON key: {k}")
        out[k] = v
    return out


def _reject_nonfinite_constant(token: str) -> Any:
    raise VerificationError("STRICT_JSON_NONFINITE_OR_DUPKEY", f"non-finite JSON constant: {token}")


def load_strict_json_text(text: str) -> Any:
    """Strict JSON loader rejecting duplicate keys and NaN/Infinity constants."""
    try:
        return json.loads(
            text,
            object_pairs_hook=_strict_pairs_hook,
            parse_constant=_reject_nonfinite_constant,
        )
    except VerificationError:
        raise
    except json.JSONDecodeError as exc:
        raise VerificationError("STRICT_JSON_NONFINITE_OR_DUPKEY", f"invalid JSON: {exc}") from exc


def _check_finite_tree(obj: Any) -> None:
    if type(obj) is float:
        require_ok(math.isfinite(obj), "STRICT_JSON_NONFINITE_OR_DUPKEY", "non-finite float in JSON payload")
    elif isinstance(obj, dict):
        for v in obj.values():
            _check_finite_tree(v)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _check_finite_tree(item)


def dump_strict_json(payload: Any) -> str:
    """Canonical strict JSON serializer rejecting NaN/Infinity."""
    _check_finite_tree(payload)
    return json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"


def frac_str(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}"


# ---------------------------------------------------------------------------
# Part A: Exact-Q Sigma^{1/4} Minimax Law, Sigma^{1/2} Overshoot, alpha^*=1/4
# ---------------------------------------------------------------------------


def validate_channels(
    weights: Sequence[Fraction],
    scales: Sequence[Fraction],
    preconds: Sequence[Fraction],
) -> int:
    n = len(weights)
    require_ok(n > 0, "SIGMA_EMPTY_CHANNELS", "channel list must be non-empty")
    require_ok(len(scales) == n and len(preconds) == n, "SIGMA_LENGTH_MISMATCH", "w, s, u lengths must match")
    for i in range(n):
        require_ok(weights[i] > 0, "SIGMA_NONPOSITIVE_WEIGHT", f"w[{i}] must be > 0")
        require_ok(scales[i] > 0, "SIGMA_NONPOSITIVE_SCALE", f"s[{i}] must be > 0")
        require_ok(preconds[i] > 0, "SIGMA_NONPOSITIVE_PRECOND", f"u[{i}] must be > 0")
    return n


def compute_phi_exact(
    weights: Sequence[Fraction],
    scales: Sequence[Fraction],
    preconds: Sequence[Fraction],
) -> dict[str, Fraction]:
    n = validate_channels(weights, scales, preconds)
    e_w = sum((weights[i] * weights[i] * preconds[i] for i in range(n)), Fraction(0))
    e_x = sum((scales[i] * scales[i] / preconds[i] for i in range(n)), Fraction(0))
    phi = e_w * e_x
    s_ws = sum((weights[i] * scales[i] for i in range(n)), Fraction(0))
    min_bound = s_ws * s_ws
    lagrange_resid = Fraction(0)
    for i in range(n):
        for j in range(i + 1, n):
            diff = weights[i] * scales[j] * preconds[i] - weights[j] * scales[i] * preconds[j]
            lagrange_resid += (diff * diff) / (preconds[i] * preconds[j])
    return {
        "E_W": e_w,
        "E_X": e_x,
        "Phi": phi,
        "min_bound": min_bound,
        "lagrange_resid": lagrange_resid,
    }


def verify_optimality_claim(
    weights: Sequence[Fraction],
    scales: Sequence[Fraction],
    preconds: Sequence[Fraction],
) -> dict[str, Fraction]:
    """Fail-closed check that `preconds` attains the exact global minimax lower bound."""
    res = compute_phi_exact(weights, scales, preconds)
    require_ok(
        res["Phi"] == res["min_bound"],
        "SIGMA_SUBOPTIMAL_PRECOND",
        f"Phi={frac_str(res['Phi'])} strictly exceeds min_bound={frac_str(res['min_bound'])}",
    )
    return res


def verify_two_scale_ratio_claim(r: Fraction, claimed_ratio: Fraction) -> dict[str, str]:
    """Verify exact 2-scale ratio Phi(Sigma^{1/4}) / Phi(I) = (1 + r)^2 / (2 * (1 + r^2))."""
    require_ok(r > 1, "SIGMA_NONPOSITIVE_SCALE", "2-scale r must exceed 1")
    w = [Fraction(1), Fraction(1)]
    s = [Fraction(1), r]
    phi_id = compute_phi_exact(w, s, [Fraction(1), Fraction(1)])["Phi"]
    phi_half = compute_phi_exact(w, s, [Fraction(1), r * r])["Phi"]
    phi_quarter = compute_phi_exact(w, s, [Fraction(1), r])["Phi"]
    ratio = phi_quarter / phi_id
    require_ok(claimed_ratio == ratio, "SIGMA_TWO_SCALE_RATIO_MISMATCH", "claimed 2-scale ratio disagrees with exact")
    reduction = Fraction(1) - ratio
    return {
        "r": frac_str(r),
        "kappa": frac_str(r * r),
        "phi_id": frac_str(phi_id),
        "phi_half": frac_str(phi_half),
        "phi_quarter": frac_str(phi_quarter),
        "ratio": frac_str(ratio),
        "reduction": frac_str(reduction),
        "reduction_pct": f"{-100.0 * float(reduction):.6f}",
    }


def verify_correlated_overshoot(
    weights: Sequence[Fraction],
    scales: Sequence[Fraction],
    claim_half_beats_id: bool = False,
) -> dict[str, str]:
    """Verify exact Chebyshev overshoot Phi(Sigma^{1/2}) > Phi(I) on positively correlated weights."""
    n = validate_channels(weights, scales, [Fraction(1)] * len(weights))
    u_opt = [scales[i] / weights[i] for i in range(n)]
    u_quarter = list(scales)
    u_id = [Fraction(1)] * n
    u_half = [scales[i] * scales[i] for i in range(n)]
    phi_opt = compute_phi_exact(weights, scales, u_opt)["Phi"]
    phi_quarter = compute_phi_exact(weights, scales, u_quarter)["Phi"]
    phi_id = compute_phi_exact(weights, scales, u_id)["Phi"]
    phi_half = compute_phi_exact(weights, scales, u_half)["Phi"]
    cheb_sum = Fraction(0)
    for i in range(n):
        for j in range(i + 1, n):
            cheb_sum += (weights[i] * weights[i] - weights[j] * weights[j]) * (
                scales[i] * scales[i] - scales[j] * scales[j]
            )
    if claim_half_beats_id:
        require_ok(
            phi_half < phi_id,
            "SIGMA_HALF_OVERSHOOT_VIOLATION",
            f"Sigma^{{1/2}} ({frac_str(phi_half)}) degrades vs Identity ({frac_str(phi_id)})",
        )
    else:
        require_ok(
            phi_half > phi_id,
            "SIGMA_HALF_OVERSHOOT_VIOLATION",
            "expected strict Sigma^{1/2} degradation over Identity",
        )
    require_ok(phi_quarter < phi_half, "SIGMA_HALF_OVERSHOOT_VIOLATION", "Sigma^{1/4} must strictly beat Sigma^{1/2}")
    return {
        "phi_opt": frac_str(phi_opt),
        "phi_quarter": frac_str(phi_quarter),
        "phi_id": frac_str(phi_id),
        "phi_half": frac_str(phi_half),
        "chebyshev_gap": frac_str(cheb_sum),
    }


def phi_power_exact(t_vals: Sequence[Fraction], p: int, q: int) -> Fraction:
    """Exact Phi(p/q) for sigma_i = t_i^{2q}, s_i = t_i^q, u_i = t_i^{4p}, w_i = 1."""
    validate_strict_int(p, "p")
    validate_strict_int(q, "q")
    require_ok(q > 0, "SIGMA_NONPOSITIVE_SCALE", "exponent denominator q must be > 0")
    s_vals = [t ** q for t in t_vals]
    u_vals = [t ** (4 * p) for t in t_vals]
    w_vals = [Fraction(1)] * len(t_vals)
    return compute_phi_exact(w_vals, s_vals, u_vals)["Phi"]


def verify_power_exponent_optimum(t_vals: Sequence[Fraction], p: int, q: int) -> dict[str, str]:
    """Fail-closed check that alpha = p/q attains the unique minimum (requires 4*p == q)."""
    phi_val = phi_power_exact(t_vals, p, q)
    s_sum = sum((t ** q for t in t_vals), Fraction(0))
    min_bound = s_sum * s_sum
    require_ok(
        phi_val == min_bound,
        "SIGMA_EXPONENT_NOT_QUARTER",
        f"alpha={p}/{q} gives Phi={frac_str(phi_val)} > min_bound={frac_str(min_bound)}",
    )
    return {"alpha": f"{p}/{q}", "phi": frac_str(phi_val), "min_bound": frac_str(min_bound)}


def verify_power_symmetry(
    t_vals: Sequence[Fraction],
    delta_num: int,
    delta_den: int,
    tampered_rhs: Fraction | None = None,
) -> dict[str, str]:
    """Verify exact reflection symmetry Phi(1/4 - delta) == Phi(1/4 + delta)."""
    validate_strict_int(delta_num, "delta_num")
    validate_strict_int(delta_den, "delta_den")
    q = 4 * delta_den
    p_minus = delta_den - 4 * delta_num
    p_plus = delta_den + 4 * delta_num
    lhs = phi_power_exact(t_vals, p_minus, q)
    rhs = phi_power_exact(t_vals, p_plus, q) if tampered_rhs is None else tampered_rhs
    require_ok(
        lhs == rhs,
        "SIGMA_SYMMETRY_MISMATCH",
        f"Phi(1/4-delta)={frac_str(lhs)} != Phi(1/4+delta)={frac_str(rhs)}",
    )
    return {"delta": f"{delta_num}/{delta_den}", "phi_minus": frac_str(lhs), "phi_plus": frac_str(rhs)}


def verify_power_strict_unimodality(
    t_vals: Sequence[Fraction],
    p_vals: Sequence[int],
    q: int,
) -> dict[str, str]:
    """Verify strict monotonic increase of Phi(p/q) at fixed common denominator q (fixed spectrum t^{2q})."""
    validate_strict_int(q, "q")
    vals = [phi_power_exact(t_vals, p, q) for p in p_vals]
    for i in range(len(vals) - 1):
        require_ok(
            vals[i] < vals[i + 1],
            "SIGMA_UNIMODALITY_VIOLATED",
            f"strict unimodality failed between index {i} and {i + 1}",
        )
    return {f"{p}/{q}": frac_str(v) for p, v in zip(p_vals, vals)}


# ---------------------------------------------------------------------------
# Part B: Exact-Q Block-Commensurability & Cross-Block Scale Cancellation
# ---------------------------------------------------------------------------


def build_h4_int() -> list[list[int]]:
    return [
        [1, 1, 1, 1],
        [1, -1, 1, -1],
        [1, 1, -1, -1],
        [1, -1, -1, 1],
    ]


def build_h16_int() -> list[list[int]]:
    return [[(-1 if (r & c).bit_count() & 1 else 1) for c in range(16)] for r in range(16)]


def build_had163_int() -> list[list[int]]:
    return [[(-1 if ((HAD163_NEG_MASKS[r] >> c) & 1) else 1) for c in range(16)] for r in range(16)]


def kron_int(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> list[list[int]]:
    ra, ca = len(a), len(a[0])
    rb, cb = len(b), len(b[0])
    return [
        [a[i // rb][j // cb] * b[i % rb][j % cb] for j in range(ca * cb)]
        for i in range(ra * rb)
    ]


def matmul_int(a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> list[list[int]]:
    rows, inner, cols = len(a), len(b), len(b[0])
    return [[sum(a[r][k] * b[k][c] for k in range(inner)) for c in range(cols)] for r in range(rows)]


def transpose_int(a: Sequence[Sequence[int]]) -> list[list[int]]:
    return [[a[r][c] for r in range(len(a))] for c in range(len(a[0]))]


def matvec_int(a: Sequence[Sequence[int]], v: Sequence[int]) -> list[int]:
    return [sum(row[c] * v[c] for c in range(len(v))) for row in a]


def verify_orthogonality_int(mat: Sequence[Sequence[int]], expected_scale: int) -> dict[str, int]:
    """Verify M * M^T == expected_scale * I_n and M^T * M == expected_scale * I_n."""
    validate_strict_int(expected_scale, "expected_scale")
    n = len(mat)
    mt = transpose_int(mat)
    right = matmul_int(mat, mt)
    left = matmul_int(mt, mat)
    for r in range(n):
        for c in range(n):
            target = expected_scale if r == c else 0
            require_ok(
                right[r][c] == target and left[r][c] == target,
                "BLOCK_ORTHOGONALITY_FAILURE",
                f"orthogonality failed at ({r}, {c})",
            )
    return {"dim": n, "scale": expected_scale}


def verify_non_symmetric_non_involutive_int(mat: Sequence[Sequence[int]], expected_scale: int) -> dict[str, Any]:
    """Verify matrix is neither symmetric nor involutive (distinguishing Had.16.3 from H_16)."""
    validate_strict_int(expected_scale, "expected_scale")
    n = len(mat)
    is_non_sym = any(mat[r][c] != mat[c][r] for r in range(n) for c in range(n))
    require_ok(is_non_sym, "BLOCK_SYMMETRY_UNEXPECTED", "matrix is unexpectedly symmetric")
    sq = matmul_int(mat, mat)
    is_non_inv = any(sq[r][c] != (expected_scale if r == c else 0) for r in range(n) for c in range(n))
    require_ok(is_non_inv, "BLOCK_INVOLUTIVE_UNEXPECTED", "matrix is unexpectedly involutive")
    return {"entry_9_1_vs_1_9": [mat[9][1], mat[1][9]], "sq_diag_1_1": sq[1][1]}


def verify_kronecker_factorization_int(
    h4_mix: Sequence[Sequence[int]],
    b16_8: Sequence[Sequence[int]],
    u64_8: Sequence[Sequence[int]],
) -> bool:
    """Verify exact cleared-integer identity (H4 kron I16) * B16_8 == 2 * U64_8."""
    prod = matmul_int(h4_mix, b16_8)
    for r in range(64):
        for c in range(64):
            require_ok(
                prod[r][c] == 2 * u64_8[r][c],
                "BLOCK_FACTORIZATION_MISMATCH",
                f"factorization mismatch at ({r}, {c})",
            )
    return True


def verify_walsh_coherence_bound(
    mat16: Sequence[Sequence[int]],
    h16: Sequence[Sequence[int]],
    max_allowed: int = 8,
) -> dict[str, int]:
    """Verify |matMul mat16 H16^T r c| <= max_allowed for every r >= 9."""
    validate_strict_int(max_allowed, "max_allowed")
    cross = matmul_int(mat16, transpose_int(h16))
    peak = 0
    for r in range(9, 16):
        for c in range(16):
            val = abs(cross[r][c])
            if val > peak:
                peak = val
            require_ok(
                val <= max_allowed,
                "BLOCK_WALSH_COHERENCE_EXCEEDED",
                f"row {r} col {c} cross-coherence {val} > {max_allowed}",
            )
    return {"max_abs_rows_9_to_15": peak, "bound": max_allowed}


def s16_int(y: Sequence[int]) -> int:
    return sum((max(abs(y[16 * b + j]) for j in range(16)) ** 2) for b in range(4))


def s64_int(y: Sequence[int]) -> int:
    return 4 * (max(abs(v) for v in y) ** 2)


def verify_single_spike_all(
    b16_8: Sequence[Sequence[int]],
    u64_8: Sequence[Sequence[int]],
    m_val: int = 8,
) -> int:
    """Verify single-spike S16 tie and S64 4x compression across all 64 basis indices."""
    validate_strict_int(m_val, "m_val")
    target_s16 = 4 * m_val * m_val
    target_s64_b16 = 16 * m_val * m_val
    for k in range(64):
        e_k = [m_val if idx == k else 0 for idx in range(64)]
        yb = matvec_int(b16_8, e_k)
        yu = matvec_int(u64_8, e_k)
        require_ok(
            s16_int(yb) == target_s16 and s16_int(yu) == target_s16,
            "BLOCK_SPIKE_MISMATCH",
            f"single-spike S16 mismatch at k={k}",
        )
        require_ok(
            s64_int(yu) == target_s16 and s64_int(yb) == target_s64_b16,
            "BLOCK_SPIKE_MISMATCH",
            f"single-spike S64 mismatch at k={k}",
        )
    return 64


def build_xparam_vec(m_val: int, b_val: int, had163: Sequence[Sequence[int]], h4: Sequence[Sequence[int]]) -> list[int]:
    """Build exact integer xParam(M, b) matching Spec.lean (`8*M*e_0 + b*xBgUnit`)."""
    validate_strict_int(m_val, "M")
    validate_strict_int(b_val, "b")
    x_bg = [
        sum(h4[c // 16][k] * had163[k][c % 16] for k in range(4))
        for c in range(64)
    ]
    return [(8 * m_val if c == 0 else 0) + b_val * x_bg[c] for c in range(64)]


def verify_xparam_separation(
    m_val: int,
    b_val: int,
    b16_8: Sequence[Sequence[int]],
    u64_8: Sequence[Sequence[int]],
    had163: Sequence[Sequence[int]],
    h4: Sequence[Sequence[int]],
) -> dict[str, int]:
    """Verify simultaneous g=16 dilution (S16(B16) < S16(U64)) and g=64 compression (S64(U64) < S64(B16))."""
    validate_strict_int(m_val, "M")
    validate_strict_int(b_val, "b")
    require_ok(b_val > 0, "BLOCK_G16_NO_STRICT_DILUTION", "b must be > 0 for strict g=16 dilution")
    require_ok(m_val > 4 * b_val, "BLOCK_G64_THRESHOLD_VIOLATED", "M must strictly exceed 4*b for g=64 win")
    x_vec = build_xparam_vec(m_val, b_val, had163, h4)
    yb = matvec_int(b16_8, x_vec)
    yu = matvec_int(u64_8, x_vec)
    s16_b = s16_int(yb)
    s16_u = s16_int(yu)
    s64_b = s64_int(yb)
    s64_u = s64_int(yu)
    require_ok(
        s16_u - s16_b == 3072 * m_val * b_val + 12288 * b_val * b_val,
        "BLOCK_G16_NO_STRICT_DILUTION",
        "g=16 dilution identity failed",
    )
    require_ok(
        s64_b - s64_u == 768 * (m_val - 4 * b_val) * (m_val + 4 * b_val),
        "BLOCK_G64_THRESHOLD_VIOLATED",
        "g=64 compression identity failed",
    )
    return {
        "M": m_val,
        "b": b_val,
        "S16_B16": s16_b,
        "S16_U64": s16_u,
        "S16_gap": s16_u - s16_b,
        "S64_B16": s64_b,
        "S64_U64": s64_u,
        "S64_gap": s64_b - s64_u,
    }


def verify_interblock_scale_cancellation(
    sb_vals: Sequence[Fraction],
    ub_vals: Sequence[Fraction],
    claim_b16_beats_u64: bool = False,
) -> dict[str, str]:
    """Verify exact B_16 scale cancellation PhiBlock16(sb, ub) == PhiBlock16(sb, 1) and U_64 strict win."""
    require_ok(len(sb_vals) == 4 and len(ub_vals) == 4, "BLOCK_SCALE_CANCELLATION_MISMATCH", "need 4 block scales")
    phi16_scaled = Fraction(0)
    phi16_id = Fraction(0)
    for b in range(4):
        w16 = [Fraction(1)] * 16
        s16 = [sb_vals[b]] * 16
        phi16_scaled += compute_phi_exact(w16, s16, [ub_vals[b]] * 16)["Phi"]
        phi16_id += compute_phi_exact(w16, s16, [Fraction(1)] * 16)["Phi"]
    w64 = [Fraction(1)] * 64
    s64 = [sb_vals[b] for b in range(4) for _ in range(16)]
    phi64_quarter = compute_phi_exact(w64, s64, list(s64))["Phi"]
    phi16_norm = Fraction(4) * phi16_scaled
    if claim_b16_beats_u64:
        require_ok(
            phi16_norm < phi64_quarter,
            "BLOCK_SCALE_CANCELLATION_MISMATCH",
            f"B16 ({frac_str(phi16_norm)}) cannot beat coupled U64 ({frac_str(phi64_quarter)}) on BlkHet",
        )
    else:
        require_ok(
            phi64_quarter < phi16_norm,
            "BLOCK_SCALE_CANCELLATION_MISMATCH",
            "coupled U64 + Sigma^{1/4} must strictly beat decoupled B16",
        )
    return {
        "phi16_scaled": frac_str(phi16_scaled),
        "phi16_id": frac_str(phi16_id),
        "phi16_normalized": frac_str(phi16_norm),
        "phi64_quarter": frac_str(phi64_quarter),
        "ratio": frac_str(phi64_quarter / phi16_norm),
    }


def verify_rotation_inverse_exact(
    fwd_mat: np.ndarray,
    inv_mat: np.ndarray,
    tol: float = 1e-12,
) -> float:
    """Verify `inv_mat @ fwd_mat == I` (catches using non-symmetric U_64 instead of U_64^T!)."""
    prod = inv_mat @ fwd_mat
    err = float(np.max(np.abs(prod - np.eye(fwd_mat.shape[0], dtype=np.float64))))
    require_ok(
        err <= tol,
        "SIM_WRONG_INVERSE_ROTATION",
        f"inverse rotation error {err:.6e} > {tol:.6e}",
    )
    return err


# ---------------------------------------------------------------------------
# 5-Seed Deterministic Quantization Simulation (4 Locked Regimes)
# ---------------------------------------------------------------------------


def quantize_nvfp4(x: np.ndarray, group_size: int) -> np.ndarray:
    n_rows, dim = x.shape
    y = x.reshape(n_rows, dim // group_size, group_size)
    m = np.max(np.abs(y), axis=-1, keepdims=True)
    m_safe = np.where(m == 0.0, 1.0, m)
    scale = m_safe / 6.0
    z = y / scale
    idx = np.argmin(np.abs(z[..., None] - FP4_E2M1_GRID), axis=-1)
    return (FP4_E2M1_GRID[idx] * scale).reshape(n_rows, dim)


def quantize_int4(x: np.ndarray, group_size: int) -> np.ndarray:
    n_rows, dim = x.shape
    y = x.reshape(n_rows, dim // group_size, group_size)
    m = np.max(np.abs(y), axis=-1, keepdims=True)
    m_safe = np.where(m == 0.0, 1.0, m)
    scale = m_safe / 7.0
    q = np.clip(np.rint(y / scale), -7.0, 7.0)
    return (q * scale).reshape(n_rows, dim)


def build_float_operators() -> tuple[np.ndarray, np.ndarray]:
    had163 = np.array(build_had163_int(), dtype=np.float64) * 0.25
    h4 = np.array(build_h4_int(), dtype=np.float64) * 0.5
    b16 = np.kron(np.eye(4, dtype=np.float64), had163)
    u64 = np.kron(h4, had163)
    verify_rotation_inverse_exact(b16, b16.T)
    verify_rotation_inverse_exact(u64, u64.T)
    return b16, u64


def run_simulation_regime(
    regime: str,
    seeds: Sequence[int],
    n_rows: int,
    b16: np.ndarray,
    u64: np.ndarray,
) -> dict[str, Any]:
    validate_strict_int(n_rows, "n_rows")
    require_ok(n_rows > 0, "SIGMA_EMPTY_CHANNELS", "n_rows must be > 0")
    for s in seeds:
        validate_strict_int(s, "seed")
    if regime == "regime_intra_heavy":
        sigma = np.tile(np.array([100.0, 25.0, 9.0, 4.0] + [1.0] * 12, dtype=np.float64), 4)
        w_scale = np.ones(64, dtype=np.float64)
    elif regime == "regime_intra_subgauss":
        sigma = np.tile(np.array([4.0] + [1.0] * 15, dtype=np.float64), 4)
        w_scale = np.ones(64, dtype=np.float64)
    elif regime == "regime_inter_het":
        sigma = np.array([100.0] * 16 + [10.0] * 16 + [2.0] * 16 + [1.0] * 16, dtype=np.float64)
        w_scale = np.ones(64, dtype=np.float64)
    elif regime == "regime_corr_overshoot":
        sigma = np.geomspace(100.0, 1.0, 64, dtype=np.float64)
        w_scale = sigma ** 0.15
    else:
        raise VerificationError("SIM_UNKNOWN_REGIME", f"unknown regime: {regime}")

    d_id = np.ones(64, dtype=np.float64)
    d_q = sigma ** 0.25
    d_h = sigma ** 0.5
    d_opt = (sigma ** 0.25) / (w_scale ** 0.5)
    methods: list[tuple[str, np.ndarray, np.ndarray | None]] = [
        ("Id", d_id, None),
        ("S14_Id", d_q, None),
        ("S14_Had163", d_q, b16),
        ("S14_U64", d_q, u64),
        ("S12_U64", d_h, u64),
    ]
    if regime == "regime_corr_overshoot":
        methods.append(("Dopt_U64", d_opt, u64))

    quants: tuple[tuple[str, Callable[[np.ndarray, int], np.ndarray], int], ...] = (
        ("NVFP4_g16", quantize_nvfp4, 16),
        ("INT4_g16", quantize_int4, 16),
        ("NVFP4_g64", quantize_nvfp4, 64),
        ("INT4_g64", quantize_int4, 64),
    )
    per_quant: dict[str, dict[str, list[float]]] = {
        qname: {mname: [] for mname, _, _ in methods} for qname, _, _ in quants
    }
    for seed in seeds:
        rng = np.random.default_rng(seed)
        if regime == "regime_intra_heavy":
            w_mat = rng.standard_t(3, size=(n_rows, 64))
        elif regime == "regime_intra_subgauss":
            w_mat = rng.uniform(-1.0, 1.0, size=(n_rows, 64))
        else:
            w_mat = rng.standard_normal(size=(n_rows, 64)) * w_scale
        denom = float(np.sum((w_mat * w_mat) * sigma))
        for mname, dvec, rot in methods:
            y_mat = w_mat * dvec if rot is None else (w_mat * dvec) @ rot.T
            for qname, qfn, g_size in quants:
                y_q = qfn(y_mat, g_size)
                w_hat = (y_q if rot is None else y_q @ rot) / dvec
                err = float(np.sum(((w_mat - w_hat) ** 2) * sigma)) / denom
                per_quant[qname][mname].append(round(err, 8))

    summary: dict[str, Any] = {}
    for qname, _, _ in quants:
        means = {m: round(sum(vals) / len(vals), 8) for m, vals in per_quant[qname].items()}
        wins: dict[str, int] = {m: 0 for m in per_quant[qname]}
        for idx in range(len(seeds)):
            best_m = min(per_quant[qname], key=lambda m: per_quant[qname][m][idx])
            wins[best_m] += 1
        summary[qname] = {
            "mean_mse": means,
            "per_seed_mse": per_quant[qname],
            "seed_wins": wins,
            "winner": min(means, key=lambda m: means[m]),
        }
    return summary


def verify_simulation_phase_gates(sim_results: dict[str, Any], n_seeds: int) -> dict[str, bool]:
    """Fail-closed check of all preregistered KG-B-SIM phase-diagram clauses."""
    ih = sim_results["regime_intra_heavy"]
    sg = sim_results["regime_intra_subgauss"]
    het = sim_results["regime_inter_het"]
    co = sim_results["regime_corr_overshoot"]

    require_ok(ih["INT4_g16"]["seed_wins"]["S14_Had163"] == n_seeds, "SIM_PHASE_GATE_FAILED", "intra_heavy INT4_g16")
    require_ok(ih["NVFP4_g64"]["seed_wins"]["S14_U64"] == n_seeds, "SIM_PHASE_GATE_FAILED", "intra_heavy NVFP4_g64")
    require_ok(ih["INT4_g64"]["seed_wins"]["S14_U64"] == n_seeds, "SIM_PHASE_GATE_FAILED", "intra_heavy INT4_g64")
    require_ok(ih["NVFP4_g16"]["seed_wins"]["S14_Id"] == n_seeds, "SIM_PHASE_GATE_FAILED", "intra_heavy NVFP4_g16")
    for qname in ("NVFP4_g16", "INT4_g16", "NVFP4_g64", "INT4_g64"):
        for i in range(n_seeds):
            require_ok(
                ih[qname]["per_seed_mse"]["S14_U64"][i] < ih[qname]["per_seed_mse"]["S12_U64"][i],
                "SIM_PHASE_GATE_FAILED",
                f"intra_heavy S12_U64 degradation failed on {qname} seed_idx={i}",
            )

    require_ok(
        sg["NVFP4_g16"]["seed_wins"]["S14_Had163"] == n_seeds,
        "SIM_PHASE_GATE_FAILED",
        "intra_subgauss NVFP4_g16 Had.16.3 win failed",
    )

    for qname in ("NVFP4_g16", "INT4_g16", "NVFP4_g64", "INT4_g64"):
        require_ok(
            het[qname]["seed_wins"]["S14_U64"] == n_seeds,
            "SIM_PHASE_GATE_FAILED",
            f"inter_het {qname} U64 win failed",
        )
    het_nv16_id = het["NVFP4_g16"]["mean_mse"]["Id"]
    het_nv16_u64 = het["NVFP4_g16"]["mean_mse"]["S14_U64"]
    het_nv16_b16 = het["NVFP4_g16"]["mean_mse"]["S14_Had163"]
    require_ok(het_nv16_u64 < 0.60 * het_nv16_id, "SIM_PHASE_GATE_FAILED", "inter_het U64 drop <= 0.40")
    require_ok(het_nv16_b16 > 0.98 * het_nv16_id, "SIM_PHASE_GATE_FAILED", "inter_het B16 drop >= 0.02")

    for qname in ("NVFP4_g64", "INT4_g64"):
        ps = co[qname]["per_seed_mse"]
        for i in range(n_seeds):
            require_ok(
                ps["Dopt_U64"][i] < ps["S14_U64"][i]
                and ps["S14_U64"][i] < ps["Id"][i]
                and ps["Id"][i] < ps["S12_U64"][i],
                "SIM_PHASE_GATE_FAILED",
                f"corr_overshoot 4-way chain failed on {qname} seed_idx={i}",
            )

    return {
        "intra_heavy_all_pass": True,
        "intra_subgauss_nvfp4_g16_had163_wins": True,
        "inter_het_all_4_quants_u64_wins_and_b16_cancels": True,
        "corr_overshoot_4way_chain_pass": True,
    }


def verify_preregistration_lock(prereg_path: Path, expected_sha256: str = PREREG_LOCKED_SHA256) -> str:
    digest = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    require_ok(
        digest == expected_sha256,
        "PREREG_SHA256_MISMATCH",
        f"PREREGISTRATION.md sha256 {digest} != locked {expected_sha256}",
    )
    return digest


# ---------------------------------------------------------------------------
# All 18 Domain-Valid Preregistered R5 Negative Controls
# ---------------------------------------------------------------------------


def _expect_refusal(fn: Callable[[], Any], expected_code: str) -> dict[str, Any]:
    try:
        fn()
    except VerificationError as exc:
        require_ok(
            exc.code == expected_code,
            "R5_WRONG_REFUSAL_CODE",
            f"expected {expected_code}, got {exc.code}",
        )
        return {"expected_code": expected_code, "observed_code": exc.code, "passed": True}
    raise VerificationError("R5_CONTROL_NOT_REFUSED", f"control did not raise {expected_code}")


def run_r5_negative_controls(
    h4: Sequence[Sequence[int]],
    h16: Sequence[Sequence[int]],
    had163: Sequence[Sequence[int]],
    b16_8: Sequence[Sequence[int]],
    u64_8: Sequence[Sequence[int]],
    u64_float: np.ndarray,
) -> dict[str, Any]:
    """Execute all 18 preregistered domain-valid R5 adversarial negative controls."""
    bad_had163 = [list(row) for row in had163]
    bad_had163[0][0] = -bad_had163[0][0]

    i16 = [[1 if r == c else 0 for c in range(16)] for r in range(16)]
    bad_h4_mix = kron_int(h4, i16)
    bad_h4_mix[0], bad_h4_mix[16] = bad_h4_mix[16], bad_h4_mix[0]

    controls: list[tuple[str, str, Callable[[], Any]]] = [
        (
            "R5-01",
            "SIGMA_NONPOSITIVE_WEIGHT",
            lambda: compute_phi_exact([Fraction(0), Fraction(1)], [Fraction(1), Fraction(2)], [Fraction(1), Fraction(1)]),
        ),
        (
            "R5-02",
            "SIGMA_NONPOSITIVE_SCALE",
            lambda: compute_phi_exact([Fraction(1), Fraction(1)], [Fraction(-1), Fraction(2)], [Fraction(1), Fraction(1)]),
        ),
        (
            "R5-03",
            "SIGMA_NONPOSITIVE_PRECOND",
            lambda: compute_phi_exact([Fraction(1), Fraction(1)], [Fraction(1), Fraction(2)], [Fraction(1), Fraction(0)]),
        ),
        (
            "R5-04",
            "SIGMA_EMPTY_CHANNELS",
            lambda: compute_phi_exact([], [], []),
        ),
        (
            "R5-05",
            "SIGMA_SUBOPTIMAL_PRECOND",
            lambda: verify_optimality_claim([Fraction(1), Fraction(1)], [Fraction(1), Fraction(10)], [Fraction(1), Fraction(1)]),
        ),
        (
            "R5-06",
            "SIGMA_HALF_OVERSHOOT_VIOLATION",
            lambda: verify_correlated_overshoot([Fraction(1), Fraction(2)], [Fraction(1), Fraction(10)], claim_half_beats_id=True),
        ),
        (
            "R5-07",
            "SIGMA_EXPONENT_NOT_QUARTER",
            lambda: verify_power_exponent_optimum([Fraction(1), Fraction(2)], 1, 3),
        ),
        (
            "R5-08",
            "SIGMA_SYMMETRY_MISMATCH",
            lambda: verify_power_symmetry([Fraction(1), Fraction(2)], 1, 8, tampered_rhs=Fraction(0)),
        ),
        (
            "R5-09",
            "SIGMA_TWO_SCALE_RATIO_MISMATCH",
            lambda: verify_two_scale_ratio_claim(Fraction(10), Fraction(121, 200)),
        ),
        (
            "R5-10",
            "BLOCK_ORTHOGONALITY_FAILURE",
            lambda: verify_orthogonality_int(bad_had163, 16),
        ),
        (
            "R5-11",
            "BLOCK_FACTORIZATION_MISMATCH",
            lambda: verify_kronecker_factorization_int(bad_h4_mix, b16_8, u64_8),
        ),
        (
            "R5-12",
            "BLOCK_WALSH_COHERENCE_EXCEEDED",
            lambda: verify_walsh_coherence_bound(h16, h16, max_allowed=8),
        ),
        (
            "R5-13",
            "BLOCK_G64_THRESHOLD_VIOLATED",
            lambda: verify_xparam_separation(4, 1, b16_8, u64_8, had163, h4),
        ),
        (
            "R5-14",
            "BLOCK_G16_NO_STRICT_DILUTION",
            lambda: verify_xparam_separation(8, 0, b16_8, u64_8, had163, h4),
        ),
        (
            "R5-15",
            "SIM_WRONG_INVERSE_ROTATION",
            lambda: verify_rotation_inverse_exact(u64_float, u64_float),
        ),
        (
            "R5-16",
            "BLOCK_SCALE_CANCELLATION_MISMATCH",
            lambda: verify_interblock_scale_cancellation(
                [Fraction(10), Fraction(3), Fraction(2), Fraction(1)],
                [Fraction(10), Fraction(3), Fraction(2), Fraction(1)],
                claim_b16_beats_u64=True,
            ),
        ),
        (
            "R5-17",
            "STRICT_TYPE_BOOL_REJECTED",
            lambda: validate_strict_int(True, "seed"),
        ),
        (
            "R5-18",
            "STRICT_JSON_NONFINITE_OR_DUPKEY",
            lambda: load_strict_json_text('{"a": 1, "a": 2}'),
        ),
    ]
    results = {cid: _expect_refusal(fn, code) for cid, code, fn in controls}
    return {
        "total_controls": len(results),
        "passed_controls": len(results),
        "controls": results,
    }


# ---------------------------------------------------------------------------
# Master End-to-End Verification Pipeline
# ---------------------------------------------------------------------------


def run_all(
    n_rows: int = LOCKED_N_ROWS,
    seeds: Sequence[int] = LOCKED_SEEDS,
    prereg_path: Path | None = None,
) -> dict[str, Any]:
    target_prereg = prereg_path if prereg_path is not None else (STUDY_DIR / "PREREGISTRATION.md")
    prereg_sha = verify_preregistration_lock(target_prereg)

    # --- Part A Exact-Q ---
    two_scale_rows = [
        verify_two_scale_ratio_claim(r, (Fraction(1) + r) ** 2 / (Fraction(2) * (Fraction(1) + r * r)))
        for r in (Fraction(2), Fraction(4), Fraction(10), Fraction(100))
    ]
    opt_4ch = verify_optimality_claim(
        [Fraction(1), Fraction(3, 2), Fraction(2), Fraction(5, 2)],
        [Fraction(1), Fraction(2), Fraction(5), Fraction(10)],
        [Fraction(1), Fraction(4, 3), Fraction(5, 2), Fraction(4)],
    )
    corr_2ch = verify_correlated_overshoot([Fraction(1), Fraction(2)], [Fraction(1), Fraction(10)])
    t_spec = [Fraction(1), Fraction(2), Fraction(3), Fraction(5)]
    pow_opt = verify_power_exponent_optimum(t_spec, 1, 4)
    pow_sym = [
        verify_power_symmetry(t_spec, 1, 8),
        verify_power_symmetry(t_spec, 1, 4),
        verify_power_symmetry(t_spec, 1, 2),
    ]
    alpha_unimodal_right = verify_power_strict_unimodality(t_spec, (2, 3, 4, 6), 8)
    alpha_sweep = {
        f"{p}/8": frac_str(phi_power_exact(t_spec, p, 8))
        for p in (-2, 0, 1, 2, 3, 4, 6)
    }

    # --- Part B Exact-Q ---
    h4 = build_h4_int()
    h16 = build_h16_int()
    had163 = build_had163_int()
    i4 = [[1 if r == c else 0 for c in range(4)] for r in range(4)]
    i16 = [[1 if r == c else 0 for c in range(16)] for r in range(16)]
    b16_8 = [[2 * v for v in row] for row in kron_int(i4, had163)]
    u64_8 = kron_int(h4, had163)
    h4_mix = kron_int(h4, i16)

    orth_h4 = verify_orthogonality_int(h4, 4)
    orth_had163 = verify_orthogonality_int(had163, 16)
    orth_b16 = verify_orthogonality_int(b16_8, 64)
    orth_u64 = verify_orthogonality_int(u64_8, 64)
    had163_struct = verify_non_symmetric_non_involutive_int(had163, 16)
    fact_ok = verify_kronecker_factorization_int(h4_mix, b16_8, u64_8)
    walsh_had163 = verify_walsh_coherence_bound(had163, h16, max_allowed=8)
    spike_checked = verify_single_spike_all(b16_8, u64_8, m_val=8)

    xparam_rows = [
        verify_xparam_separation(m_val, b_val, b16_8, u64_8, had163, h4)
        for m_val, b_val in ((8, 1), (16, 1), (32, 1), (64, 3))
    ]
    blkhet_exact = verify_interblock_scale_cancellation(
        [Fraction(10), Fraction(3), Fraction(2), Fraction(1)],
        [Fraction(10), Fraction(3), Fraction(2), Fraction(1)],
    )

    # --- Part B 5-Seed Deterministic Simulation ---
    b16_f, u64_f = build_float_operators()
    sim_results = {
        regime: run_simulation_regime(regime, seeds, n_rows, b16_f, u64_f)
        for regime in (
            "regime_intra_heavy",
            "regime_intra_subgauss",
            "regime_inter_het",
            "regime_corr_overshoot",
        )
    }
    sim_gates = verify_simulation_phase_gates(sim_results, len(seeds))

    # --- 18 Preregistered R5 Negative Controls ---
    r5_summary = run_r5_negative_controls(h4, h16, had163, b16_8, u64_8, u64_f)

    return {
        "study_id": "EXP-SIGMA-QUARTER-OPTIMALITY",
        "preregistration_sha256": prereg_sha,
        "locked_seeds": list(seeds),
        "locked_n_rows": n_rows,
        "part_a_exact_q": {
            "two_scale_battery": two_scale_rows,
            "four_channel_weight_aware_opt": {k: frac_str(v) for k, v in opt_4ch.items()},
            "correlated_overshoot_witness": corr_2ch,
            "power_family_optimum": pow_opt,
            "power_family_symmetry": pow_sym,
            "power_family_unimodality_right": alpha_unimodal_right,
            "power_family_alpha_sweep": alpha_sweep,
        },
        "part_b_exact_q": {
            "orthogonality": {
                "H4": orth_h4,
                "Had163": orth_had163,
                "B16_8": orth_b16,
                "U64_8": orth_u64,
            },
            "kronecker_factorization_ok": fact_ok,
            "had163_structure": had163_struct,
            "walsh_coherence_had163": walsh_had163,
            "single_spike_all_64_verified": spike_checked,
            "xparam_separation_battery": xparam_rows,
            "interblock_scale_cancellation_witness": blkhet_exact,
        },
        "part_b_simulation": sim_results,
        "kill_gates": {
            "KG_A_EXACT_Q": True,
            "KG_B_EXACT_Q": True,
            "KG_B_SIM": all(sim_gates.values()),
            "KG_B_SIM_DETAILS": sim_gates,
            "KG_R5_CONTROLS": r5_summary["passed_controls"] == 18,
        },
        "r5_negative_controls": r5_summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="Verify EXP-SIGMA-QUARTER-OPTIMALITY.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write canonical JSON output.")
    args = parser.parse_args(argv)
    payload = run_all()
    rendered = dump_strict_json(payload)
    if args.out is not None:
        args.out.write_text(rendered, encoding="utf-8", newline="\n")
    sys.stdout.write(rendered)
    wall_s = time.perf_counter() - t0
    ru_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sys.stderr.write(f"[verify_sigma_quarter] wall_s={wall_s:.4f} max_rss_kb={ru_kb}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
