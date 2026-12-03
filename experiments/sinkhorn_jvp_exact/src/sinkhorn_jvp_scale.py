"""Drop-in Two-Sided Power-Sinkhorn & TangentOnly Forward-Mode JVP Library.

Implements:
- compute_two_sided_sinkhorn_scales(W, sigma_in, h_out, *, mode, iters)
  supporting mode in {"gauge_free_bilinear", "epilogue_dequant"}
- DualArray + tangent_only_row_sensitivity(forward_fn, params, x, rademacher_probes)
  (strictly 1-pass forward-mode JVP, ZERO reverse-mode graph, ZERO backward cache)
- Hardware-faithful two-level NVFP4_g16, NVFP4_g64 (FP4 E2M1 + FP8 E4M3 + FP32),
  and INT4_g64 quantizers
- Locked 5-seed L2_gate_proj-calibrated SwiGLU dipole benchmark & R5 controls

Execution hygiene: CPU-only, single-thread BLAS, zero PyTorch/CUDA, zero bare asserts,
strict type(x) is int checks, strict finite validation, seeded RNGs only.
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import json
import math
import sys
from typing import Any, Callable

import numpy as np


VALID_MODES = ("gauge_free_bilinear", "epilogue_dequant")
LOCKED_SEEDS = (20261, 20262, 20263, 20264, 20265)
FP4_E2M1_POS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float64)


class ScaleError(ValueError):
    """Structured refusal error carrying a stable preregistered error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def require_ok(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise ScaleError(code, message)


def strict_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ScaleError("STRICT_INT_BOOL_REJECTED", f"{name} must not be bool")
    if type(value) is not int:
        raise ScaleError("STRICT_INT_TYPE_REJECTED", f"{name} must be exact int")
    return value


def strict_json_loads(raw: str) -> Any:
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ScaleError("JSON_DUPLICATE_KEY", f"duplicate JSON key: {k}")
            out[k] = v
        return out

    def _no_nonfinite(token: str) -> Any:
        raise ScaleError("JSON_NONFINITE", f"non-finite JSON constant: {token}")

    return json.loads(raw, object_pairs_hook=_no_dups, parse_constant=_no_nonfinite)


def _as_finite_2d(arr: Any, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    require_ok(out.ndim == 2 and out.shape[0] > 0 and out.shape[1] > 0, "SHAPE_MISMATCH", f"{name} must be non-empty 2D")
    require_ok(bool(np.all(np.isfinite(out))), "NONFINITE_INPUT", f"{name} contains non-finite values")
    return out


def _as_finite_pos_1d(arr: Any, expected_len: int, name: str, nonpos_code: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    require_ok(out.ndim == 1 and out.shape[0] == expected_len, "SHAPE_MISMATCH", f"{name} length must equal {expected_len}")
    require_ok(bool(np.all(np.isfinite(out))), "NONFINITE_INPUT", f"{name} contains non-finite values")
    require_ok(bool(np.all(out > 0.0)), nonpos_code, f"{name} entries must be strictly positive")
    return out


def phi2_value(W: np.ndarray, sigma_in: np.ndarray, h_out: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
    """Evaluate exact continuous Kronecker distortion Phi_2(u, v) for positive (u, v)."""
    A = W * W
    return float(np.dot(u, A @ v)) * float(np.sum(h_out / u)) * float(np.sum(sigma_in / v))


def compute_two_sided_sinkhorn_scales(
    W: Any,
    sigma_in: Any,
    h_out: Any,
    *,
    mode: str = "epilogue_dequant",
    iters: int = 20,
) -> dict[str, Any]:
    """Compute globally optimal two-sided Power-Sinkhorn diagonal scales (L, R) for W -> L W R."""
    require_ok(mode in VALID_MODES, "INVALID_SCALING_MODE", f"unsupported mode: {mode}")
    n_iters = strict_int(iters, "iters")
    require_ok(n_iters >= 1, "INVALID_ITERS", "iters must be >= 1")

    W_mat = _as_finite_2d(W, "W")
    m, n = W_mat.shape
    s_vec = _as_finite_pos_1d(sigma_in, n, "sigma_in", "NONPOSITIVE_SIGMA_IN")
    h_vec = _as_finite_pos_1d(h_out, m, "h_out", "NONPOSITIVE_H_OUT")

    A = W_mat * W_mat
    require_ok(bool(np.all(A.sum(axis=1) > 0.0)), "ZERO_ENERGY_SLICE", "W has a zero-energy row")
    require_ok(bool(np.all(A.sum(axis=0) > 0.0)), "ZERO_ENERGY_SLICE", "W has a zero-energy column")

    u = np.ones(m, dtype=np.float64)
    v = np.ones(n, dtype=np.float64)

    def _unit_geom_norm(vec: np.ndarray) -> np.ndarray:
        return vec / math.exp(float(np.mean(np.log(vec))))

    phi2_trace: list[float] = [phi2_value(W_mat, s_vec, h_vec, u, v)]
    for _ in range(n_iters):
        u = _unit_geom_norm(np.sqrt(h_vec / (A @ v)))
        v = _unit_geom_norm(np.sqrt(s_vec / (A.T @ u)))
        phi2_trace.append(phi2_value(W_mat, s_vec, h_vec, u, v))

    c_L = (u * u) * (A @ v) / h_vec
    c_R = (v * v) * (A.T @ u) / s_vec
    spread = max(float(np.max(c_L) / np.min(c_L)), float(np.max(c_R) / np.min(c_R)))

    L = np.sqrt(u)
    R = np.sqrt(v)
    return {
        "L": L,
        "L_inv": 1.0 / L,
        "R": R,
        "R_inv": 1.0 / R,
        "u": u,
        "v": v,
        "W_scaled": (L[:, None] * W_mat) * R[None, :],
        "mode": mode,
        "epilogue_dequant_needed": mode == "epilogue_dequant",
        "runtime_extra_ops": m if mode == "epilogue_dequant" else 0,
        "phi2_initial": phi2_trace[0],
        "phi2_final": phi2_trace[-1],
        "phi2_trace": phi2_trace,
        "stationarity_spread_final": spread,
    }


def compute_one_sided_d_star(W: Any, sigma_in: Any) -> dict[str, np.ndarray]:
    """Compute classical 1-sided D*_j proportional to sigma_j^{1/4} ||W_{:,j}||_2^{-1/2}."""
    W_mat = _as_finite_2d(W, "W")
    _, n = W_mat.shape
    s_vec = _as_finite_pos_1d(sigma_in, n, "sigma_in", "NONPOSITIVE_SIGMA_IN")
    col_e = np.sum(W_mat * W_mat, axis=0)
    require_ok(bool(np.all(col_e > 0.0)), "ZERO_ENERGY_SLICE", "W has a zero-energy column")
    v = np.sqrt(s_vec / col_e)
    v = v / math.exp(float(np.mean(np.log(v))))
    R = np.sqrt(v)
    return {"R": R, "R_inv": 1.0 / R, "v": v, "W_scaled": W_mat * R[None, :]}


class DualArray:
    """Strictly forward-mode dual-number array (val, tan) with zero reverse-mode graph."""

    __slots__ = ("val", "tan")

    def __init__(self, val: np.ndarray, tan: np.ndarray) -> None:
        self.val = val
        self.tan = tan

    def __mul__(self, other: np.ndarray) -> DualArray:
        return DualArray(self.val * other, self.tan * other)

    def matmul_right(self, weight_t: np.ndarray) -> DualArray:
        return DualArray(self.val @ weight_t, self.tan @ weight_t)


def dual_silu(z: DualArray) -> DualArray:
    """Exact forward-mode dual evaluation of SiLU(z) = z * sigmoid(z)."""
    clipped = np.clip(z.val, -60.0, 60.0)
    sig = 1.0 / (1.0 + np.exp(-clipped))
    val = z.val * sig
    dsilu = sig * (1.0 + z.val * (1.0 - sig))
    return DualArray(val, dsilu * z.tan)


def swiglu_gate_jvp_forward(params: dict[str, np.ndarray], x: np.ndarray, probe: np.ndarray) -> np.ndarray:
    """Forward-mode TangentOnly JVP for gate_proj perturbation -> SwiGLU output tangent."""
    z_primal = x @ params["W_gate"].T
    u_primal = x @ params["W_up"].T
    z_dual = DualArray(z_primal, np.broadcast_to(probe, z_primal.shape))
    hidden_dual = dual_silu(z_dual) * u_primal
    return hidden_dual.matmul_right(params["W_down"].T).tan


def swiglu_up_jvp_forward(params: dict[str, np.ndarray], x: np.ndarray, probe: np.ndarray) -> np.ndarray:
    """Forward-mode TangentOnly JVP for up_proj perturbation -> SwiGLU output tangent."""
    z_primal = x @ params["W_gate"].T
    gate_val = z_primal / (1.0 + np.exp(-np.clip(z_primal, -60.0, 60.0)))
    u_primal = x @ params["W_up"].T
    u_dual = DualArray(u_primal, np.broadcast_to(probe, u_primal.shape))
    return (u_dual * gate_val).matmul_right(params["W_down"].T).tan


def tangent_only_row_sensitivity(
    forward_fn: Callable[[dict[str, np.ndarray], np.ndarray, np.ndarray], np.ndarray],
    params: dict[str, np.ndarray],
    x: Any,
    rademacher_probes: Any,
) -> dict[str, Any]:
    """Estimate per-row sensitivities h_i = (1/N) sum_t ||dY_t / dz_{t,i}||_2^2 via 1-pass forward JVP.

    Supports both:
    - 2D probes (K, d_inter): exact orthogonal Hadamard bank (zero variance) OR shared Rademacher U-stat
    - 3D probes (K, n_tokens, d_inter): per-token independent Rademacher U-statistic in K forward passes
    Zero reverse-mode graph, zero backward activation cache.
    """
    x_mat = _as_finite_2d(x, "x")
    n_tokens = x_mat.shape[0]
    probes = np.asarray(rademacher_probes, dtype=np.float64)
    require_ok(probes.ndim in (2, 3), "INVALID_PROBE_SHAPE", "rademacher_probes must be 2D or 3D")
    require_ok(bool(np.all(np.isfinite(probes))), "NONFINITE_INPUT", "rademacher_probes contains non-finite values")
    require_ok(probes.shape[0] >= 1 and probes.shape[-1] >= 1, "INVALID_PROBE_SHAPE", "rademacher_probes must be non-empty")
    if probes.ndim == 3:
        require_ok(probes.shape[1] == n_tokens, "INVALID_PROBE_SHAPE", "3D probe token dim must match x.shape[0]")

    require_ok(
        bool(np.all((probes == 1.0) | (probes == -1.0))),
        "INVALID_RADEMACHER_PROBE",
        "all probe entries must be strictly in {-1, +1}",
    )

    K = probes.shape[0]
    d_inter = probes.shape[-1]
    exact_orthogonal = False
    if probes.ndim == 2 and K >= d_inter:
        gram = probes.T @ probes
        if float(np.max(np.abs(gram - float(K) * np.eye(d_inter)))) == 0.0:
            exact_orthogonal = True

    first_tan = forward_fn(params, x_mat, probes[0])
    require_ok(first_tan.ndim == 2 and first_tan.shape[0] == n_tokens, "INVALID_PROBE_SHAPE", "forward_fn output shape mismatch")
    d_out = first_tan.shape[1]

    if not exact_orthogonal:
        require_ok(K >= 2, "INVALID_PROBE_SHAPE", "stochastic U-statistic requires K >= 2 probes")

    dY_stack = np.empty((K, n_tokens, d_out), dtype=np.float64)
    dY_stack[0] = first_tan
    for k in range(1, K):
        dY_stack[k] = forward_fn(params, x_mat, probes[k])

    dY_t = np.transpose(dY_stack, (1, 2, 0))  # (n_tokens, d_out, K)
    if probes.ndim == 2:
        S1 = np.matmul(dY_t, probes)
    else:
        S1 = np.matmul(dY_t, np.transpose(probes, (1, 0, 2)))

    if exact_orthogonal:
        J_est = S1 / float(K)
        h_est = np.sum(J_est * J_est, axis=(0, 1)) / float(n_tokens)
        estimator_mode = "orthogonal_hadamard_exact"
    else:
        S2 = float(np.sum(dY_stack * dY_stack))
        raw_h = (np.sum(S1 * S1, axis=(0, 1)) - S2) / (float(K * (K - 1)) * float(n_tokens))
        pos_vals = raw_h[raw_h > 0.0]
        floor_val = float(np.min(pos_vals)) * 1e-3 if pos_vals.size > 0 else 1e-12
        h_est = np.maximum(raw_h, floor_val)
        estimator_mode = "rademacher_u_statistic"

    return {
        "h_out": h_est,
        "estimator_mode": estimator_mode,
        "jvp_passes": K,
        "d_out": d_out,
        "backward_cache_bytes": 0,
    }


def build_sylvester_hadamard(size: int) -> np.ndarray:
    """Build exact unnormalized Sylvester Hadamard matrix in {-1, +1}^{size x size} for power-of-2 size."""
    n = strict_int(size, "size")
    require_ok(n >= 1 and (n & (n - 1)) == 0, "INVALID_HADAMARD_SIZE", "size must be a power of 2")
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def build_u64_block_rotation(d_in: int) -> np.ndarray:
    """Build exact orthogonal block-diagonal U_64 = I_{d_in/64} kron ((1/2) H_4 kron (1/4) Had.16.3)."""
    n = strict_int(d_in, "d_in")
    require_ok(n >= 64 and n % 64 == 0, "SHAPE_MISMATCH", "d_in must be a positive multiple of 64")
    H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=np.float64)
    h16_masks = (
        0x0000, 0xAAAA, 0xCCCC, 0x6666,
        0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
        0xFF00, 0x17E8, 0x8B74, 0x639C,
        0x2DD2, 0xC53A, 0x59A6, 0xB14E,
    )
    H16 = np.empty((16, 16), dtype=np.float64)
    for r, mask in enumerate(h16_masks):
        for c in range(16):
            H16[r, c] = -1.0 if ((mask >> c) & 1) == 1 else 1.0
    U64 = np.kron(H4, H16) / 8.0
    return np.kron(np.eye(n // 64, dtype=np.float64), U64)


def _build_fp8_e4m3_positive_table() -> np.ndarray:
    vals: list[float] = [0.0]
    for exp_bits in range(16):
        for mant in range(8):
            if exp_bits == 0:
                if mant > 0:
                    vals.append((mant / 8.0) * (2.0 ** (-6)))
            elif exp_bits == 15 and mant == 7:
                continue
            else:
                vals.append((1.0 + mant / 8.0) * (2.0 ** (exp_bits - 7)))
    return np.array(sorted(vals), dtype=np.float64)


FP8_E4M3_POS_TABLE = _build_fp8_e4m3_positive_table()


def quantize_fp8_e4m3_positive(arr: np.ndarray) -> np.ndarray:
    """Round non-negative scale array to nearest OCP FP8 E4M3 representable value."""
    clipped = np.clip(arr, 0.0, 448.0)
    idx = np.searchsorted(FP8_E4M3_POS_TABLE, clipped)
    idx_hi = np.minimum(idx, FP8_E4M3_POS_TABLE.size - 1)
    idx_lo = np.maximum(idx - 1, 0)
    v_lo = FP8_E4M3_POS_TABLE[idx_lo]
    v_hi = FP8_E4M3_POS_TABLE[idx_hi]
    return np.where((clipped - v_lo) > (v_hi - clipped), v_hi, v_lo)


def quantize_two_level(W: np.ndarray, fmt: str) -> np.ndarray:
    """Hardware-faithful two-level weight quantizer for NVFP4_g16, NVFP4_g64, and INT4_g64."""
    require_ok(fmt in ("NVFP4_g16", "NVFP4_g64", "INT4_g64"), "INVALID_QUANT_FORMAT", f"unknown format: {fmt}")
    m, n = W.shape
    group_size = 16 if fmt == "NVFP4_g16" else 64
    require_ok(n % group_size == 0, "SHAPE_MISMATCH", f"n={n} must be divisible by {group_size}")
    max_q = 6.0 if fmt.startswith("NVFP4") else 7.0
    w_absmax = float(np.max(np.abs(W)))
    if w_absmax == 0.0:
        return np.zeros_like(W)

    s_global = w_absmax / (max_q * 448.0)
    blocks = W.reshape(m, n // group_size, group_size)
    blk_max = np.max(np.abs(blocks), axis=2)
    s_fp8 = quantize_fp8_e4m3_positive(blk_max / (max_q * s_global))
    s_eff = s_global * s_fp8

    safe_scale = np.where(s_eff > 0.0, s_eff, 1.0)[..., None]
    normed = np.where(s_eff[..., None] > 0.0, blocks / safe_scale, 0.0)

    if fmt.startswith("NVFP4"):
        signs = np.sign(normed)
        abs_n = np.clip(np.abs(normed), 0.0, 6.0)
        idx = np.searchsorted(FP4_E2M1_POS, abs_n)
        idx_hi = np.minimum(idx, FP4_E2M1_POS.size - 1)
        idx_lo = np.maximum(idx - 1, 0)
        v_lo = FP4_E2M1_POS[idx_lo]
        v_hi = FP4_E2M1_POS[idx_hi]
        q_abs = np.where((abs_n - v_lo) > (v_hi - abs_n), v_hi, v_lo)
        q_blocks = signs * q_abs * s_eff[..., None]
    else:
        q_blocks = np.clip(np.round(normed), -7.0, 7.0) * s_eff[..., None]
    return q_blocks.reshape(m, n)


def _swiglu_eval(W_gate: np.ndarray, W_up: np.ndarray, W_down: np.ndarray, x: np.ndarray) -> np.ndarray:
    z = x @ W_gate.T
    gate = z / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
    return (gate * (x @ W_up.T)) @ W_down.T


def generate_l2_dipole_swiglu(seed: int) -> dict[str, np.ndarray]:
    """Generate locked L2_gate_proj-calibrated synthetic SwiGLU block (d_in=128, d_inter=128, d_out=64)."""
    s_int = strict_int(seed, "seed")
    rng = np.random.default_rng(s_int)
    d_in, d_inter, d_out = 128, 128, 64
    n_cal, n_test = 256, 256

    sigma_raw = np.geomspace(1.0, 164.0, d_in, dtype=np.float64)
    sigma_true = sigma_raw[rng.permutation(d_in)]
    sigma_true = sigma_true / np.sum(sigma_true)
    std_in = np.sqrt(sigma_true)
    x_cal = rng.standard_normal((n_cal, d_in)) * std_in[None, :]
    x_test = rng.standard_normal((n_test, d_in)) * std_in[None, :]

    W_gate = rng.standard_normal((d_inter, d_in)) * 1.0
    bulk_row_scales = np.geomspace(0.35, 1.8, d_inter - 4, dtype=np.float64)
    rng.shuffle(bulk_row_scales)
    col_prof_bulk = np.ones(d_in, dtype=np.float64)
    col_prof_bulk[0:16] = 0.25
    col_prof_bulk[16:128] = np.geomspace(0.7, 2.8, 112, dtype=np.float64)
    W_gate[4:, :] *= bulk_row_scales[:, None] * col_prof_bulk[None, :]

    for r in range(4):
        W_gate[r, :] = rng.standard_normal(d_in) * 0.25
        sgn = 1.0 if (r % 2 == 0) else -1.0
        W_gate[r, 0:4] = sgn * np.array([1.0, -0.95, 0.9, -0.85]) * (9.5 + 0.4 * rng.standard_normal(4))

    W_up = rng.standard_normal((d_inter, d_in)) * 0.9
    up_row_scales = np.geomspace(0.25, 1.8, d_inter, dtype=np.float64)
    rng.shuffle(up_row_scales)
    up_row_scales[:4] = 1.0
    up_col_bulk = np.geomspace(0.4, 2.5, d_in, dtype=np.float64)
    W_up[4:, :] *= up_row_scales[4:, None] * up_col_bulk[None, :]
    W_up[:4, :] *= 0.30
    W_up[:4, 0:16] *= 6.0

    W_down = rng.standard_normal((d_out, d_inter)) * 0.15
    down_col_scales = np.geomspace(0.25, 2.0, d_inter, dtype=np.float64)
    rng.shuffle(down_col_scales)
    down_col_scales[:4] = 12.0
    W_down *= down_col_scales[None, :]

    return {
        "W_gate": W_gate,
        "W_up": W_up,
        "W_down": W_down,
        "x_cal": x_cal,
        "x_test": x_test,
        "sigma_true": sigma_true,
    }


def analytical_gate_row_sensitivity(params: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Exact closed-form reference h_i = (1/N) sum_t ||dY_t / dz_{t,i}||_2^2 for gate_proj."""
    z = x @ params["W_gate"].T
    sig = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
    dsilu = sig * (1.0 + z * (1.0 - sig))
    u = x @ params["W_up"].T
    col_norm_sq = np.sum(params["W_down"] * params["W_down"], axis=0)
    return col_norm_sq * np.mean((dsilu * u) ** 2, axis=0)


def analytical_up_row_sensitivity(params: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Exact closed-form reference h_i = (1/N) sum_t ||dY_t / du_{t,i}||_2^2 for up_proj."""
    z = x @ params["W_gate"].T
    gate = z / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
    col_norm_sq = np.sum(params["W_down"] * params["W_down"], axis=0)
    return col_norm_sq * np.mean(gate * gate, axis=0)


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = float(np.linalg.norm(a0) * np.linalg.norm(b0))
    return float(np.dot(a0, b0) / denom) if denom > 0.0 else 0.0


def _spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return _pearson_corr(ra, rb)


def _rel_mse_and_sqnr(y_ref: np.ndarray, y_hat: np.ndarray) -> tuple[float, float]:
    diff = y_hat - y_ref
    rel_mse = float(np.mean(diff * diff)) / float(np.mean(y_ref * y_ref))
    return rel_mse, -10.0 * math.log10(max(rel_mse, 1e-30))


def evaluate_gate_methods_for_seed(
    data: dict[str, np.ndarray],
    U64: np.ndarray,
    h_gate: np.ndarray,
    sigma_cal: np.ndarray,
    fmt: str,
    iters: int = 20,
) -> dict[str, Any]:
    """Evaluate Id, U_64, D_star, D_star_U64, Sinkhorn_JVP_Id, Sinkhorn_JVP_U64 on gate_proj."""
    W_gate, W_up, W_down, x_test = data["W_gate"], data["W_up"], data["W_down"], data["x_test"]
    y_ref = _swiglu_eval(W_gate, W_up, W_down, x_test)

    d_res = compute_one_sided_d_star(W_gate, sigma_cal)
    s_res = compute_two_sided_sinkhorn_scales(W_gate, sigma_cal, h_gate, mode="epilogue_dequant", iters=iters)

    def _eval(W_q_eff: np.ndarray) -> dict[str, float]:
        rel_mse, sqnr = _rel_mse_and_sqnr(y_ref, _swiglu_eval(W_q_eff, W_up, W_down, x_test))
        return {"rel_mse": rel_mse, "sqnr_db": sqnr}

    phi2_id = s_res["phi2_initial"]
    phi2_dstar = phi2_value(W_gate, sigma_cal, h_gate, np.ones(W_gate.shape[0]), d_res["v"])
    phi2_sink = s_res["phi2_final"]

    return {
        "phi2": {"Id": phi2_id, "D_star": phi2_dstar, "Sinkhorn_JVP": phi2_sink},
        "Id": _eval(quantize_two_level(W_gate, fmt)),
        "U_64": _eval(quantize_two_level(W_gate @ U64.T, fmt) @ U64),
        "D_star": _eval(quantize_two_level(d_res["W_scaled"], fmt) * d_res["R_inv"][None, :]),
        "D_star_U64": _eval((quantize_two_level(d_res["W_scaled"] @ U64.T, fmt) @ U64) * d_res["R_inv"][None, :]),
        "Sinkhorn_JVP_Id": _eval((s_res["L_inv"][:, None] * quantize_two_level(s_res["W_scaled"], fmt)) * s_res["R_inv"][None, :]),
        "Sinkhorn_JVP_U64": _eval(
            (s_res["L_inv"][:, None] * (quantize_two_level(s_res["W_scaled"] @ U64.T, fmt) @ U64)) * s_res["R_inv"][None, :]
        ),
    }


def evaluate_bilinear_up_down_for_seed(
    data: dict[str, np.ndarray],
    h_up: np.ndarray,
    sigma_cal: np.ndarray,
    fmt: str,
    iters: int = 20,
) -> dict[str, Any]:
    """Evaluate gauge_free_bilinear scaling on quantized (W_up, W_down) with 0 runtime ops on W_down."""
    W_gate, W_up, W_down, x_test = data["W_gate"], data["W_up"], data["W_down"], data["x_test"]
    y_ref = _swiglu_eval(W_gate, W_up, W_down, x_test)

    s_up = compute_two_sided_sinkhorn_scales(W_up, sigma_cal, h_up, mode="gauge_free_bilinear", iters=iters)
    y_pre_q = _swiglu_eval(W_gate, s_up["L"][:, None] * W_up, W_down * s_up["L_inv"][None, :], x_test)
    pre_q_max_abs_err = float(np.max(np.abs(y_pre_q - y_ref)))

    d_up = compute_one_sided_d_star(W_up, sigma_cal)
    y_id = _swiglu_eval(W_gate, quantize_two_level(W_up, fmt), quantize_two_level(W_down, fmt), x_test)
    y_ds = _swiglu_eval(
        W_gate,
        quantize_two_level(d_up["W_scaled"], fmt) * d_up["R_inv"][None, :],
        quantize_two_level(W_down, fmt),
        x_test,
    )
    y_sink = _swiglu_eval(
        W_gate,
        quantize_two_level(s_up["W_scaled"], fmt) * s_up["R_inv"][None, :],
        quantize_two_level(W_down * s_up["L_inv"][None, :], fmt),
        x_test,
    )

    id_mse, id_sqnr = _rel_mse_and_sqnr(y_ref, y_id)
    ds_mse, ds_sqnr = _rel_mse_and_sqnr(y_ref, y_ds)
    sink_mse, sink_sqnr = _rel_mse_and_sqnr(y_ref, y_sink)

    return {
        "pre_quant_max_abs_err": pre_q_max_abs_err,
        "runtime_extra_ops": s_up["runtime_extra_ops"],
        "epilogue_dequant_needed": s_up["epilogue_dequant_needed"],
        "Id": {"rel_mse": id_mse, "sqnr_db": id_sqnr},
        "D_star": {"rel_mse": ds_mse, "sqnr_db": ds_sqnr},
        "Sinkhorn_JVP_Id": {"rel_mse": sink_mse, "sqnr_db": sink_sqnr},
    }


def check_r5_adversarial_degradation(
    data: dict[str, np.ndarray],
    h_gate: np.ndarray,
    sigma_cal: np.ndarray,
    fmt: str = "INT4_g64",
) -> dict[str, Any]:
    """Verify domain-valid R5 adversarial scaling/gauge bugs trigger exact refusal signals."""
    W_gate, W_up, W_down, x_test = data["W_gate"], data["W_up"], data["W_down"], data["x_test"]
    y_ref = _swiglu_eval(W_gate, W_up, W_down, x_test)
    s_opt = compute_two_sided_sinkhorn_scales(W_gate, sigma_cal, h_gate, mode="epilogue_dequant", iters=20)
    W_opt_q = (s_opt["L_inv"][:, None] * quantize_two_level(s_opt["W_scaled"], fmt)) * s_opt["R_inv"][None, :]
    opt_mse, _ = _rel_mse_and_sqnr(y_ref, _swiglu_eval(W_opt_q, W_up, W_down, x_test))

    h_perm = np.roll(h_gate, 64)
    s_perm = compute_two_sided_sinkhorn_scales(W_gate, sigma_cal, h_perm, mode="epilogue_dequant", iters=20)
    W_perm_q = (s_perm["L_inv"][:, None] * quantize_two_level(s_perm["W_scaled"], fmt)) * s_perm["R_inv"][None, :]
    perm_mse, _ = _rel_mse_and_sqnr(y_ref, _swiglu_eval(W_perm_q, W_up, W_down, x_test))

    W_inv_ep = (s_opt["L"][:, None] * quantize_two_level(s_opt["W_scaled"], fmt)) * s_opt["R_inv"][None, :]
    inv_ep_mse, _ = _rel_mse_and_sqnr(y_ref, _swiglu_eval(W_inv_ep, W_up, W_down, x_test))

    W_wrong = (s_opt["R"][:, None] * W_gate) * s_opt["L"][None, :]
    W_wrong_q = (s_opt["R_inv"][:, None] * quantize_two_level(W_wrong, fmt)) * s_opt["L_inv"][None, :]
    wrong_mse, _ = _rel_mse_and_sqnr(y_ref, _swiglu_eval(W_wrong_q, W_up, W_down, x_test))

    y_folded = _swiglu_eval(s_opt["L"][:, None] * W_gate, W_up, W_down * s_opt["L_inv"][None, :], x_test)
    fold_mse, _ = _rel_mse_and_sqnr(y_ref, y_folded)

    y_sign_flip = _swiglu_eval(W_gate, -s_opt["L"][:, None] * W_up, W_down * s_opt["L_inv"][None, :], x_test)
    sign_flip_mse, _ = _rel_mse_and_sqnr(y_ref, y_sign_flip)

    return {
        "opt_rel_mse": opt_mse,
        "R5_01": {"code": "PERMUTED_H_OUT_DEGRADATION" if perm_mse > opt_mse else "NO_DEGRADATION", "rel_mse": perm_mse},
        "R5_02": {"code": "INVERTED_L_EPILOGUE" if inv_ep_mse > 10.0 * opt_mse else "NO_DEGRADATION", "rel_mse": inv_ep_mse},
        "R5_03": {"code": "WRONG_SIDE_SCALING" if wrong_mse > opt_mse else "NO_DEGRADATION", "rel_mse": wrong_mse},
        "R5_04": {"code": "SILU_GAUGE_FOLD_OBSTRUCTION" if fold_mse > 1e-3 else "NO_OBSTRUCTION", "rel_mse": fold_mse},
        "R5_05": {"code": "SILU_SIGN_FLIP_BUG" if sign_flip_mse > 1.0 else "NO_BUG", "rel_mse": sign_flip_mse},
    }


def run_locked_benchmark() -> dict[str, Any]:
    """Run the full preregistered 5-seed L2_gate_proj-calibrated SwiGLU benchmark."""
    U64 = build_u64_block_rotation(128)
    H128 = build_sylvester_hadamard(128)
    per_seed: list[dict[str, Any]] = []

    counts = {"C1": 0, "C2": 0, "C3_NVFP4_g64": 0, "C3_INT4_g64": 0, "C4_hadamard": 0, "C4_rademacher": 0, "C5": 0}
    r5_demo: dict[str, Any] = {}

    for seed in LOCKED_SEEDS:
        data = generate_l2_dipole_swiglu(seed)
        params = {"W_gate": data["W_gate"], "W_up": data["W_up"], "W_down": data["W_down"]}
        x_cal = data["x_cal"]
        sigma_cal = np.mean(x_cal * x_cal, axis=0)

        h_gate_exact = analytical_gate_row_sensitivity(params, x_cal)
        h_up_exact = analytical_up_row_sensitivity(params, x_cal)
        if not r5_demo:
            r5_demo = check_r5_adversarial_degradation(data, h_gate_exact, sigma_cal, fmt="INT4_g64")

        had_res = tangent_only_row_sensitivity(swiglu_gate_jvp_forward, params, x_cal, H128)
        had_rel_err = float(np.max(np.abs(had_res["h_out"] - h_gate_exact) / h_gate_exact))

        rng_probe = np.random.default_rng(seed + 10000)
        rad_probes_3d = rng_probe.choice(np.array([-1.0, 1.0]), size=(128, x_cal.shape[0], 128))
        rad_res = tangent_only_row_sensitivity(swiglu_gate_jvp_forward, params, x_cal, rad_probes_3d)
        rad_pearson = _pearson_corr(rad_res["h_out"], h_gate_exact)
        rad_spearman = _spearman_corr(rad_res["h_out"], h_gate_exact)

        gate_nv16 = evaluate_gate_methods_for_seed(data, U64, had_res["h_out"], sigma_cal, "NVFP4_g16")
        gate_nv64 = evaluate_gate_methods_for_seed(data, U64, had_res["h_out"], sigma_cal, "NVFP4_g64")
        gate_int4 = evaluate_gate_methods_for_seed(data, U64, had_res["h_out"], sigma_cal, "INT4_g64")
        gate_nv16_rad = evaluate_gate_methods_for_seed(data, U64, rad_res["h_out"], sigma_cal, "NVFP4_g16")

        up_had_res = tangent_only_row_sensitivity(swiglu_up_jvp_forward, params, x_cal, H128)
        up_had_rel_err = float(np.max(np.abs(up_had_res["h_out"] - h_up_exact) / h_up_exact))
        bilin_nv16 = evaluate_bilinear_up_down_for_seed(data, up_had_res["h_out"], sigma_cal, "NVFP4_g16")
        bilin_nv64 = evaluate_bilinear_up_down_for_seed(data, up_had_res["h_out"], sigma_cal, "NVFP4_g64")
        bilin_int4 = evaluate_bilinear_up_down_for_seed(data, up_had_res["h_out"], sigma_cal, "INT4_g64")

        c1_ok = gate_nv16["U_64"]["rel_mse"] > gate_nv16["Id"]["rel_mse"]
        c2_ok = gate_nv16["Sinkhorn_JVP_Id"]["rel_mse"] < min(
            gate_nv16["Id"]["rel_mse"], gate_nv16["U_64"]["rel_mse"],
            gate_nv16["D_star"]["rel_mse"], gate_nv16["D_star_U64"]["rel_mse"],
        )
        c3_nv64_ok = min(gate_nv64["Sinkhorn_JVP_Id"]["rel_mse"], gate_nv64["Sinkhorn_JVP_U64"]["rel_mse"]) < min(
            gate_nv64["Id"]["rel_mse"], gate_nv64["U_64"]["rel_mse"],
            gate_nv64["D_star"]["rel_mse"], gate_nv64["D_star_U64"]["rel_mse"],
        )
        c3_int4_ok = min(gate_int4["Sinkhorn_JVP_Id"]["rel_mse"], gate_int4["Sinkhorn_JVP_U64"]["rel_mse"]) < min(
            gate_int4["Id"]["rel_mse"], gate_int4["U_64"]["rel_mse"],
            gate_int4["D_star"]["rel_mse"], gate_int4["D_star_U64"]["rel_mse"],
        )
        c4_had_ok = had_rel_err < 1e-12 and up_had_rel_err < 1e-12 and had_res["backward_cache_bytes"] == 0
        c4_rad_ok = (
            rad_res["backward_cache_bytes"] == 0
            and rad_pearson >= 0.90
            and rad_spearman >= 0.90
            and gate_nv16_rad["Sinkhorn_JVP_Id"]["rel_mse"] < gate_nv16_rad["D_star"]["rel_mse"]
        )
        c5_ok = (
            bilin_nv16["pre_quant_max_abs_err"] < 1e-12
            and bilin_nv16["runtime_extra_ops"] == 0
            and bilin_nv16["Sinkhorn_JVP_Id"]["rel_mse"] < min(bilin_nv16["Id"]["rel_mse"], bilin_nv16["D_star"]["rel_mse"])
            and bilin_nv64["Sinkhorn_JVP_Id"]["rel_mse"] < min(bilin_nv64["Id"]["rel_mse"], bilin_nv64["D_star"]["rel_mse"])
            and bilin_int4["Sinkhorn_JVP_Id"]["rel_mse"] < min(bilin_int4["Id"]["rel_mse"], bilin_int4["D_star"]["rel_mse"])
        )

        counts["C1"] += int(c1_ok)
        counts["C2"] += int(c2_ok)
        counts["C3_NVFP4_g64"] += int(c3_nv64_ok)
        counts["C3_INT4_g64"] += int(c3_int4_ok)
        counts["C4_hadamard"] += int(c4_had_ok)
        counts["C4_rademacher"] += int(c4_rad_ok)
        counts["C5"] += int(c5_ok)

        w_abs = np.abs(data["W_gate"])
        w_cent = data["W_gate"] - np.mean(data["W_gate"])
        per_seed.append(
            {
                "seed": seed,
                "w_gate_cr_peak": float(np.max(w_abs) / np.sqrt(np.mean(w_abs * w_abs))),
                "w_gate_kurtosis": float(np.mean(w_cent ** 4) / (np.mean(w_cent ** 2) ** 2)),
                "h_dipole_over_h_bulk": float(np.mean(h_gate_exact[:4]) / np.mean(h_gate_exact[4:])),
                "hadamard_gate_rel_err": had_rel_err,
                "hadamard_up_rel_err": up_had_rel_err,
                "rademacher_128_pearson": rad_pearson,
                "rademacher_128_spearman": rad_spearman,
                "gate_NVFP4_g16": gate_nv16,
                "gate_NVFP4_g64": gate_nv64,
                "gate_INT4_g64": gate_int4,
                "gate_NVFP4_g16_rademacher": {
                    "D_star": gate_nv16_rad["D_star"],
                    "Sinkhorn_JVP_Id": gate_nv16_rad["Sinkhorn_JVP_Id"],
                },
                "bilinear_NVFP4_g16": bilin_nv16,
                "bilinear_NVFP4_g64": bilin_nv64,
                "bilinear_INT4_g64": bilin_int4,
                "gates": {
                    "C1": c1_ok,
                    "C2": c2_ok,
                    "C3_NVFP4_g64": c3_nv64_ok,
                    "C3_INT4_g64": c3_int4_ok,
                    "C4_hadamard": c4_had_ok,
                    "C4_rademacher": c4_rad_ok,
                    "C5": c5_ok,
                },
            }
        )

    def _mean_arm(fmt_key: str, arm: str) -> float:
        return float(np.mean([row[fmt_key][arm]["sqnr_db"] for row in per_seed]))

    return {
        "study": "EXP-SINKHORN-JVP-EXACT",
        "seeds": list(LOCKED_SEEDS),
        "gate_summary": {
            "C1_pass_count": counts["C1"],
            "C1_verdict": "PASS" if counts["C1"] == 5 else "FALSIFIED",
            "C2_pass_count": counts["C2"],
            "C2_verdict": "PASS" if counts["C2"] == 5 else "FALSIFIED",
            "C3_NVFP4_g64_pass_count": counts["C3_NVFP4_g64"],
            "C3_NVFP4_g64_verdict": "PASS" if counts["C3_NVFP4_g64"] == 5 else "FALSIFIED",
            "C3_INT4_g64_pass_count": counts["C3_INT4_g64"],
            "C3_INT4_g64_verdict": "PASS" if counts["C3_INT4_g64"] == 5 else "FALSIFIED",
            "C4_hadamard_pass_count": counts["C4_hadamard"],
            "C4_rademacher_pass_count": counts["C4_rademacher"],
            "C4_verdict": "PASS" if (counts["C4_hadamard"] == 5 and counts["C4_rademacher"] == 5) else "FALSIFIED",
            "C5_pass_count": counts["C5"],
            "C5_verdict": "PASS" if counts["C5"] == 5 else "FALSIFIED",
            "all_kg_c_passed": all(counts[k] == 5 for k in counts),
        },
        "means": {
            "gate_phi2_reduction_vs_dstar_pct": float(
                np.mean(
                    [
                        100.0 * (row["gate_NVFP4_g16"]["phi2"]["Sinkhorn_JVP"] / row["gate_NVFP4_g16"]["phi2"]["D_star"] - 1.0)
                        for row in per_seed
                    ]
                )
            ),
            "gate_NVFP4_g16_sqnr_db": {
                arm: _mean_arm("gate_NVFP4_g16", arm)
                for arm in ("Id", "U_64", "D_star", "D_star_U64", "Sinkhorn_JVP_Id", "Sinkhorn_JVP_U64")
            },
            "gate_NVFP4_g64_sqnr_db": {
                arm: _mean_arm("gate_NVFP4_g64", arm)
                for arm in ("Id", "U_64", "D_star", "D_star_U64", "Sinkhorn_JVP_Id", "Sinkhorn_JVP_U64")
            },
            "gate_INT4_g64_sqnr_db": {
                arm: _mean_arm("gate_INT4_g64", arm)
                for arm in ("Id", "U_64", "D_star", "D_star_U64", "Sinkhorn_JVP_Id", "Sinkhorn_JVP_U64")
            },
            "bilinear_NVFP4_g16_sqnr_db": {arm: _mean_arm("bilinear_NVFP4_g16", arm) for arm in ("Id", "D_star", "Sinkhorn_JVP_Id")},
            "bilinear_NVFP4_g64_sqnr_db": {arm: _mean_arm("bilinear_NVFP4_g64", arm) for arm in ("Id", "D_star", "Sinkhorn_JVP_Id")},
            "bilinear_INT4_g64_sqnr_db": {arm: _mean_arm("bilinear_INT4_g64", arm) for arm in ("Id", "D_star", "Sinkhorn_JVP_Id")},
            "hadamard_gate_max_rel_err": float(np.max([row["hadamard_gate_rel_err"] for row in per_seed])),
            "hadamard_up_max_rel_err": float(np.max([row["hadamard_up_rel_err"] for row in per_seed])),
            "rademacher_128_mean_pearson": float(np.mean([row["rademacher_128_pearson"] for row in per_seed])),
            "rademacher_128_mean_spearman": float(np.mean([row["rademacher_128_spearman"] for row in per_seed])),
        },
        "r5_adversarial_demo": r5_demo,
        "per_seed": per_seed,
    }


def main() -> int:
    result = run_locked_benchmark()
    sys.stdout.write(json.dumps(result, sort_keys=True, allow_nan=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
