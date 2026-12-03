"""Zero-shared-code exact-Q oracle for EXP-SINKHORN-JVP-EXACT.

Strictly pure integer and fractions.Fraction arithmetic:
- ZERO float literals or float() calls
- ZERO math.sqrt / numpy / scipy / torch imports
- ZERO bare assert statements
- Strict type(x) is int checks (booleans rejected)
"""

from __future__ import annotations

import ast
from fractions import Fraction
import json
from pathlib import Path
import sys
from typing import Any, Sequence


class OracleError(ValueError):
    """Structured refusal error carrying a stable preregistered error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def require_ok(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise OracleError(code, message)


def strict_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise OracleError("STRICT_INT_BOOL_REJECTED", f"{name} must not be bool")
    if type(value) is not int:
        raise OracleError("STRICT_INT_TYPE_REJECTED", f"{name} must be exact int")
    return value


def as_exact_q(value: Any, name: str) -> Fraction:
    if isinstance(value, bool):
        raise OracleError("STRICT_INT_BOOL_REJECTED", f"{name} must not be bool")
    if isinstance(value, float):
        raise OracleError("EXACT_Q_FLOAT_REJECTED", f"{name} must not be float")
    if type(value) is int:
        return Fraction(value, 1)
    if type(value) is Fraction:
        return value
    raise OracleError("EXACT_Q_TYPE_REJECTED", f"{name} must be Fraction or int")


def as_pos_q(value: Any, name: str) -> Fraction:
    q = as_exact_q(value, name)
    require_ok(q > 0, "NONPOSITIVE_Q", f"{name} must be strictly positive")
    return q


def strict_json_loads(raw: str) -> Any:
    def _no_dups(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise OracleError("JSON_DUPLICATE_KEY", f"duplicate JSON key: {k}")
            out[k] = v
        return out

    def _no_nonfinite(token: str) -> Any:
        raise OracleError("JSON_NONFINITE", f"non-finite JSON constant: {token}")

    return json.loads(raw, object_pairs_hook=_no_dups, parse_constant=_no_nonfinite)


def audit_zero_float_source(source_text: str) -> dict[str, int]:
    """AST-verify zero float literals, zero float/sqrt calls, zero float imports, zero asserts."""
    tree = ast.parse(source_text)
    forbidden_imports = {"math", "cmath", "numpy", "scipy", "torch", "jax"}
    float_literals = 0
    assert_nodes = 0
    forbidden_import_hits = 0
    forbidden_call_hits = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_literals += 1
        elif isinstance(node, ast.Assert):
            assert_nodes += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_imports:
                    forbidden_import_hits += 1
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            if node.module.split(".")[0] in forbidden_imports:
                forbidden_import_hits += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in {"float", "sqrt"}:
                forbidden_call_hits += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "sqrt":
                forbidden_call_hits += 1
    require_ok(float_literals == 0, "ORACLE_FLOAT_LITERAL", "float literal found")
    require_ok(assert_nodes == 0, "ORACLE_BARE_ASSERT", "bare assert found")
    require_ok(forbidden_import_hits == 0, "ORACLE_FORBIDDEN_IMPORT", "forbidden import found")
    require_ok(forbidden_call_hits == 0, "ORACLE_FORBIDDEN_CALL", "float/sqrt call found")
    return {
        "float_literals": float_literals,
        "assert_nodes": assert_nodes,
        "forbidden_import_hits": forbidden_import_hits,
        "forbidden_call_hits": forbidden_call_hits,
    }


def phi2_objective(
    A: Sequence[Sequence[Any]],
    h: Sequence[Any],
    s: Sequence[Any],
    u: Sequence[Any],
    v: Sequence[Any],
) -> Fraction:
    """Exact Phi_2(u, v) = (sum_{i,j} u_i v_j A_{ij}) * (sum_i h_i/u_i) * (sum_j s_j/v_j)."""
    m = len(A)
    require_ok(m > 0, "EMPTY_MATRIX", "A must be non-empty")
    n = len(A[0])
    require_ok(n > 0, "EMPTY_MATRIX", "A columns must be non-empty")
    require_ok(len(h) == m and len(u) == m, "SHAPE_MISMATCH", "row vector length mismatch")
    require_ok(len(s) == n and len(v) == n, "SHAPE_MISMATCH", "col vector length mismatch")
    hq = [as_pos_q(x, "h") for x in h]
    sq = [as_pos_q(x, "s") for x in s]
    uq = [as_pos_q(x, "u") for x in u]
    vq = [as_pos_q(x, "v") for x in v]
    weighted_energy = Fraction(0, 1)
    for i in range(m):
        require_ok(len(A[i]) == n, "SHAPE_MISMATCH", "ragged matrix A")
        for j in range(n):
            aij = as_exact_q(A[i][j], "A")
            require_ok(aij >= 0, "NEGATIVE_ENERGY", "A entries must be >= 0")
            weighted_energy += uq[i] * vq[j] * aij
    return weighted_energy * sum(hq[i] / uq[i] for i in range(m)) * sum(sq[j] / vq[j] for j in range(n))


def certify_power_sinkhorn_equilibrium(
    A: Sequence[Sequence[Any]],
    h: Sequence[Any],
    s: Sequence[Any],
    u: Sequence[Any],
    v: Sequence[Any],
) -> dict[str, Fraction]:
    """Certify exact two-sided Power-Sinkhorn equilibrium (u_i^2 R_i = c_L h_i, v_j^2 C_j = c_R s_j)."""
    m = len(A)
    require_ok(m > 0, "EMPTY_MATRIX", "A must be non-empty")
    n = len(A[0])
    require_ok(n > 0, "EMPTY_MATRIX", "A columns must be non-empty")
    require_ok(len(h) == m and len(u) == m, "SHAPE_MISMATCH", "row length mismatch")
    require_ok(len(s) == n and len(v) == n, "SHAPE_MISMATCH", "col length mismatch")
    hq = [as_pos_q(x, "h") for x in h]
    sq = [as_pos_q(x, "s") for x in s]
    uq = [as_pos_q(x, "u") for x in u]
    vq = [as_pos_q(x, "v") for x in v]
    Aq = [[as_exact_q(A[i][j], "A") for j in range(n)] for i in range(m)]

    c_L_vals = [uq[i] * uq[i] * sum(vq[j] * Aq[i][j] for j in range(n)) / hq[i] for i in range(m)]
    c_R_vals = [vq[j] * vq[j] * sum(uq[i] * Aq[i][j] for i in range(m)) / sq[j] for j in range(n)]
    c_L, c_R = c_L_vals[0], c_R_vals[0]
    require_ok(c_L > 0 and c_R > 0, "SINKHORN_STATIONARITY_MISMATCH", "constants must be positive")
    for val in c_L_vals:
        require_ok(val == c_L, "SINKHORN_STATIONARITY_MISMATCH", "row stationarity constant mismatch")
    for val in c_R_vals:
        require_ok(val == c_R, "SINKHORN_STATIONARITY_MISMATCH", "col stationarity constant mismatch")
    return {"c_L": c_L, "c_R": c_R, "phi2": phi2_objective(Aq, hq, sq, uq, vq)}


def check_cross_ratio_equal(
    M_before: Sequence[Sequence[Any]],
    M_after: Sequence[Sequence[Any]],
) -> Fraction:
    """Verify exact 2x2 cross-ratio invariance (M00 * M11) / (M01 * M10)."""
    require_ok(len(M_before) == 2 and len(M_before[0]) == 2 and len(M_before[1]) == 2, "SHAPE_MISMATCH", "M_before must be 2x2")
    require_ok(len(M_after) == 2 and len(M_after[0]) == 2 and len(M_after[1]) == 2, "SHAPE_MISMATCH", "M_after must be 2x2")
    cr_before = (as_pos_q(M_before[0][0], "b00") * as_pos_q(M_before[1][1], "b11")) / (
        as_pos_q(M_before[0][1], "b01") * as_pos_q(M_before[1][0], "b10")
    )
    cr_after = (as_pos_q(M_after[0][0], "a00") * as_pos_q(M_after[1][1], "a11")) / (
        as_pos_q(M_after[0][1], "a01") * as_pos_q(M_after[1][0], "a10")
    )
    require_ok(cr_before == cr_after, "SINKHORN_CROSS_RATIO_MISMATCH", "2x2 cross-ratio drifted")
    return cr_before


def sinkhorn_exact_q_trace(
    A: Sequence[Sequence[Any]],
    r_target: Sequence[Any],
    c_target: Sequence[Any],
    steps: int,
) -> list[list[list[Fraction]]]:
    """Run exact-Fraction Sinkhorn row/column scaling for `steps` full iterations."""
    n_steps = strict_int(steps, "steps")
    require_ok(n_steps >= 1, "INVALID_STEPS", "steps must be >= 1")
    m = len(A)
    require_ok(m > 0, "EMPTY_MATRIX", "A must be non-empty")
    n = len(A[0])
    require_ok(len(r_target) == m and len(c_target) == n, "SHAPE_MISMATCH", "target length mismatch")
    M = [[as_pos_q(A[i][j], "A") for j in range(n)] for i in range(m)]
    rq = [as_pos_q(x, "r_target") for x in r_target]
    cq = [as_pos_q(x, "c_target") for x in c_target]
    require_ok(sum(rq) == sum(cq), "MARGINAL_MASS_MISMATCH", "row and col target sums must match")

    trace: list[list[list[Fraction]]] = [M]
    cur = M
    for _ in range(n_steps):
        row_scaled = [[cur[i][j] * (rq[i] / sum(cur[i])) for j in range(n)] for i in range(m)]
        col_sums = [sum(row_scaled[i][j] for i in range(m)) for j in range(n)]
        cur = [[row_scaled[i][j] * (cq[j] / col_sums[j]) for j in range(n)] for i in range(m)]
        trace.append(cur)
    return trace


def compute_dipole_rank2_witness() -> dict[str, Any]:
    """Compute exact-Q rank-2 dipole dominance (3267 < 4680 < 4761), gauge, grid, and 1-sided reduction."""
    W = [[3, 1], [2, 3]]
    det_W = W[0][0] * W[1][1] - W[0][1] * W[1][0]
    A = [[W[i][j] * W[i][j] for j in range(2)] for i in range(2)]
    h, s = [8, 1], [10, 13]
    u_opt, v_opt = [4, 1], [1, 2]
    cert = certify_power_sinkhorn_equilibrium(A, h, s, u_opt, v_opt)
    phi_opt = cert["phi2"]
    phi_1s = phi2_objective(A, h, s, [1, 1], [10, 13])
    phi_id = phi2_objective(A, h, s, [1, 1], [1, 1])
    phi_scaled = phi2_objective(A, h, s, [Fraction(3, 2) * x for x in u_opt], [Fraction(5, 7) * y for y in v_opt])

    ratios = [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1, 1), Fraction(2, 1), Fraction(4, 1), Fraction(8, 1)]
    grid_2s_ok = True
    for ru in ratios:
        for rv in ratios:
            val = phi2_objective(A, h, s, [ru, Fraction(1, 1)], [Fraction(1, 1), rv])
            if ru == Fraction(4, 1) and rv == Fraction(2, 1):
                grid_2s_ok = grid_2s_ok and (val == phi_opt)
            else:
                grid_2s_ok = grid_2s_ok and (val > phi_opt)
    grid_1s_ok = all(phi2_objective(A, h, s, [1, 1], [1, rv]) >= phi_1s for rv in ratios)

    cert_red = certify_power_sinkhorn_equilibrium([[4, 1], [2, 2]], [1, 1], [1, 2], [1, 1], [1, 2])
    return {
        "det_W": det_W,
        "c_L": str(cert["c_L"]),
        "c_R": str(cert["c_R"]),
        "phi2_opt": str(phi_opt),
        "phi2_1sided": str(phi_1s),
        "phi2_id": str(phi_id),
        "gauge_invariant": phi_scaled == phi_opt,
        "grid_2s_global_min": grid_2s_ok,
        "grid_1s_lower_bound": grid_1s_ok,
        "reduction_1sided_cL": str(cert_red["c_L"]),
        "reduction_1sided_cR": str(cert_red["c_R"]),
    }


def compute_sinkhorn_contraction_witness() -> dict[str, Any]:
    """Compute exact-Q 2x2 Cayley contraction (1/9^t), 3x3 convergence, cross-ratio, and det invariance."""
    A2 = [[4, 1], [1, 1]]
    trace2 = sinkhorn_exact_q_trace(A2, [6, 6], [6, 6], 6)
    k = Fraction(2, 1)
    factor = ((k - 1) / (k + 1)) ** 2
    cayley: list[Fraction] = []
    mass_ok = True
    for M_t in trace2[1:]:
        check_cross_ratio_equal(A2, M_t)
        mass_ok = mass_ok and (sum(M_t[i][j] for i in range(2) for j in range(2)) == Fraction(12, 1))
        r_t = M_t[0][0] / M_t[1][0]
        cayley.append((r_t - k) / (r_t + k))
    cayley_exact = all(cayley[i + 1] == factor * cayley[i] for i in range(len(cayley) - 1))

    A3 = [[4, 2, 1], [2, 4, 1], [1, 1, 1]]
    trace3 = sinkhorn_exact_q_trace(A3, [8, 8, 8], [8, 8, 8], 6)
    errs3: list[Fraction] = []
    for M3 in trace3[1:]:
        check_cross_ratio_equal([[A3[0][0], A3[0][1]], [A3[1][0], A3[1][1]]], [[M3[0][0], M3[0][1]], [M3[1][0], M3[1][1]]])
        errs3.append(max(abs(sum(M3[i]) - Fraction(8, 1)) for i in range(3)))
    monotone_3x3 = all(errs3[i + 1] < errs3[i] for i in range(len(errs3) - 1))

    u2, v2 = [Fraction(3, 2), Fraction(2, 3)], [Fraction(5, 4), Fraction(4, 5)]
    S2 = [[u2[i] * Fraction(A2[i][j], 1) * v2[j] for j in range(2)] for i in range(2)]
    det_A2 = Fraction(A2[0][0] * A2[1][1] - A2[0][1] * A2[1][0], 1)
    det_S2 = S2[0][0] * S2[1][1] - S2[0][1] * S2[1][0]
    prod_A2 = Fraction(A2[0][0] * A2[0][1] * A2[1][0] * A2[1][1], 1)
    prod_S2 = S2[0][0] * S2[0][1] * S2[1][0] * S2[1][1]
    return {
        "cayley_2x2_step1": str(cayley[0]),
        "cayley_2x2_step6": str(cayley[-1]),
        "contraction_2x2_exact": str(factor),
        "cayley_exact_all_steps": cayley_exact,
        "mass_conserved": mass_ok,
        "err_3x3_step1": str(errs3[0]),
        "err_3x3_step6": str(errs3[-1]),
        "monotone_3x3": monotone_3x3,
        "det_invariant": det_S2 == det_A2,
        "entry_prod_invariant": prod_S2 == prod_A2,
    }


def _phi_quad(z: Fraction) -> Fraction:
    az = z if z >= 0 else -z
    return (z * z) / (Fraction(1, 1) + az)


def _phi_softsign_silu(z: Fraction) -> Fraction:
    az = z if z >= 0 else -z
    return z * (Fraction(1, 1) + az + z) / (Fraction(2, 1) * (Fraction(1, 1) + az))


def compute_swiglu_gauge_witness() -> dict[str, Any]:
    """Compute exact-Q SwiGLU/Attention bilinear gauge invariance & SiLU non-homogeneity defects."""
    W_up = [[Fraction(3, 1), Fraction(-1, 2)], [Fraction(2, 1), Fraction(5, 1)]]
    W_down = [[Fraction(4, 1), Fraction(-3, 1)], [Fraction(1, 2), Fraction(7, 1)]]
    x = [Fraction(3, 2), Fraction(-2, 1)]
    a = [Fraction(5, 3), Fraction(-4, 5)]
    L = [Fraction(2, 1), Fraction(3, 5)]

    def _mv(M: list[list[Fraction]], vec: list[Fraction]) -> list[Fraction]:
        return [sum(M[i][j] * vec[j] for j in range(len(vec))) for i in range(len(M))]

    up_x = _mv(W_up, x)
    y_orig = _mv(W_down, [a[i] * up_x[i] for i in range(2)])
    W_up_s = [[L[i] * W_up[i][j] for j in range(2)] for i in range(2)]
    W_down_s = [[W_down[i][j] / L[j] for j in range(2)] for i in range(2)]
    up_x_s = _mv(W_up_s, x)
    y_gauge = _mv(W_down_s, [a[i] * up_x_s[i] for i in range(2)])
    sign_flip_y = _mv(W_down_s, [a[i] * (-up_x_s[i]) for i in range(2)])

    L_val, z_val = Fraction(2, 1), Fraction(1, 1)
    return {
        "bilinear_gauge_exact_zero": y_orig == y_gauge,
        "attn_gauge_exact_zero": _mv(W_down, up_x) == _mv(W_down_s, up_x_s),
        "phi_quad_defect_L2_z1": str(_phi_quad(L_val * z_val) - L_val * _phi_quad(z_val)),
        "phi_quad_fold_error_L2_z1": str(_phi_quad(L_val * z_val) / L_val - _phi_quad(z_val)),
        "phi_softsign_defect_L2_z1": str(_phi_softsign_silu(L_val * z_val) - L_val * _phi_softsign_silu(z_val)),
        "pre_silu_epilogue_err": str(_phi_quad((L_val * z_val) / L_val) - _phi_quad(z_val)),
        "inv_epilogue_err_L2_z1": str(_phi_quad(L_val * (L_val * z_val)) - _phi_quad(z_val)),
        "sign_flip_negates_exact": sign_flip_y == [-v for v in y_orig] and sign_flip_y != y_orig,
    }


def build_int_u64_8() -> list[list[int]]:
    """Construct exact integer 8 * U_64 = H_4 kron Had.16.3 (64x64 with entries in {-1, +1})."""
    H4 = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    h16_masks = (
        0x0000, 0xAAAA, 0xCCCC, 0x6666,
        0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
        0xFF00, 0x17E8, 0x8B74, 0x639C,
        0x2DD2, 0xC53A, 0x59A6, 0xB14E,
    )
    H16 = [[-1 if ((mask >> c) & 1) == 1 else 1 for c in range(16)] for mask in h16_masks]
    return [
        [H4[r // 16][c // 16] * H16[r % 16][c % 16] for c in range(64)]
        for r in range(64)
    ]


def compute_u64_dipole_witness() -> dict[str, Any]:
    """Compute exact 64x64 U_64 orthogonality and exact 16x g16 block-max inflation on block-0 dipoles."""
    U8 = build_int_u64_8()
    orthog_ok = all(
        sum(U8[i][k] * U8[j][k] for k in range(64)) == (64 if i == j else 0)
        for i in range(64)
        for j in range(64)
    )

    def _s16(vec: Sequence[Fraction]) -> Fraction:
        return sum(max(vec[16 * q + t] * vec[16 * q + t] for t in range(16)) for q in range(4))

    ratios: list[str] = []
    all_four_smeared = True
    for M_val, b_val in ((10, 1), (7, 0)):
        v = [Fraction(M_val, 1) if k < 16 else Fraction(b_val, 1) for k in range(64)]
        v_rot = [Fraction(sum(U8[j][k] * v[k].numerator for k in range(64)), 8) for j in range(64)]
        ratios.append(str(_s16(v_rot) / _s16(v)))
        all_four_smeared = all_four_smeared and all(v_rot[16 * q] != 0 for q in range(4))
    return {
        "u64_orthog_64x64": orthog_ok,
        "all_four_blocks_smeared": all_four_smeared,
        "dipole_g16_inflation_ratios": ratios,
    }


class _DualQ:
    __slots__ = ("val", "tan")

    def __init__(self, val: Fraction, tan: Fraction) -> None:
        self.val = val
        self.tan = tan

    def __add__(self, other: _DualQ) -> _DualQ:
        return _DualQ(self.val + other.val, self.tan + other.tan)

    def __mul__(self, other: _DualQ) -> _DualQ:
        return _DualQ(self.val * other.val, self.val * other.tan + self.tan * other.val)


def _dual_phi_quad_pos(z: _DualQ) -> _DualQ:
    denom = Fraction(1, 1) + z.val
    return _DualQ((z.val * z.val) / denom, ((z.val * (z.val + Fraction(2, 1))) / (denom * denom)) * z.tan)


def compute_tangent_jvp_witness() -> dict[str, Any]:
    """Compute exact dual-number SwiGLU JVP, Taylor remainder, full 2^4 Rademacher sums, and H_4 recovery."""
    z0, t0 = Fraction(3, 2), Fraction(1, 4)
    taylor_rem = ((z0 + t0) ** 2) / (1 + z0 + t0) - (z0 * z0) / (1 + z0) - ((z0 * (z0 + 2)) / ((1 + z0) ** 2)) * t0
    expected_rem = (t0 * t0) / (((1 + z0) ** 2) * (1 + z0 + t0))

    z_vec = [Fraction(1, 1), Fraction(2, 1), Fraction(3, 2), Fraction(1, 2)]
    u_vec = [Fraction(2, 1), Fraction(-1, 1), Fraction(3, 1), Fraction(4, 3)]
    W_down = [
        [Fraction(3, 1), Fraction(-1, 1), Fraction(2, 1), Fraction(1, 2)],
        [Fraction(-2, 1), Fraction(4, 1), Fraction(1, 1), Fraction(-3, 2)],
        [Fraction(1, 1), Fraction(2, 1), Fraction(-3, 1), Fraction(5, 1)],
    ]
    J_sym = [
        [W_down[r][i] * u_vec[i] * ((z_vec[i] * (z_vec[i] + 2)) / ((1 + z_vec[i]) ** 2)) for i in range(4)]
        for r in range(3)
    ]

    def _swiglu_jvp(tan: Sequence[Fraction]) -> list[Fraction]:
        hid = [_dual_phi_quad_pos(_DualQ(z_vec[i], tan[i])) * _DualQ(u_vec[i], Fraction(0, 1)) for i in range(4)]
        out: list[Fraction] = []
        for r in range(3):
            acc = _DualQ(Fraction(0, 1), Fraction(0, 1))
            for i in range(4):
                acc = acc + (_DualQ(W_down[r][i], Fraction(0, 1)) * hid[i])
            out.append(acc.tan)
        return out

    probes = [[Fraction(1, 1) if ((mask >> i) & 1) == 0 else Fraction(-1, 1) for i in range(4)] for mask in range(16)]
    rad_mean_zero = all(sum(v[i] for v in probes) == 0 for i in range(4))
    rad_orthog = all(
        sum(v[i] * v[j] for v in probes) == (Fraction(16, 1) if i == j else Fraction(0, 1))
        for i in range(4)
        for j in range(4)
    )
    jvps = [_swiglu_jvp(v) for v in probes]
    jvp_matches_sym = all(
        jvps[p] == [sum(J_sym[r][i] * probes[p][i] for i in range(4)) for r in range(3)]
        for p in range(16)
    )
    hutch_frob = sum(sum(jv[r] * jv[r] for r in range(3)) for jv in jvps)
    exact_frob = sum(J_sym[r][i] * J_sym[r][i] for r in range(3) for i in range(4))
    col_rec_ok = all(
        sum(probes[p][i] * jvps[p][r] for p in range(16)) == Fraction(16, 1) * J_sym[r][i]
        for i in range(4)
        for r in range(3)
    )
    split_ok = True
    col_norms: list[str] = []
    for i in range(4):
        split_sum = sum(
            sum((probes[p][i] * jvps[p][r]) * (probes[q][i] * jvps[q][r]) for r in range(3))
            for p in range(16)
            for q in range(16)
        )
        exact_col = sum(J_sym[r][i] * J_sym[r][i] for r in range(3))
        split_ok = split_ok and (split_sum == Fraction(256, 1) * exact_col)
        col_norms.append(str(exact_col))

    H4 = [
        [Fraction(1, 1), Fraction(1, 1), Fraction(1, 1), Fraction(1, 1)],
        [Fraction(1, 1), Fraction(-1, 1), Fraction(1, 1), Fraction(-1, 1)],
        [Fraction(1, 1), Fraction(1, 1), Fraction(-1, 1), Fraction(-1, 1)],
        [Fraction(1, 1), Fraction(-1, 1), Fraction(-1, 1), Fraction(1, 1)],
    ]
    h4_jvps = [_swiglu_jvp(row) for row in H4]
    h4_exact = all(
        sum(H4[k][i] * h4_jvps[k][r] for k in range(4)) / Fraction(4, 1) == J_sym[r][i]
        for i in range(4)
        for r in range(3)
    )
    return {
        "taylor_remainder_exact": str(taylor_rem),
        "taylor_matches_formula": taylor_rem == expected_rem,
        "rademacher_mean_zero": rad_mean_zero,
        "rademacher_orthog": rad_orthog,
        "jvp_matches_symbolic": jvp_matches_sym,
        "hutchinson_frob_exact": hutch_frob == Fraction(16, 1) * exact_frob,
        "hutchinson_frob_sq": str(exact_frob),
        "col_jacobian_recovery_exact": col_rec_ok,
        "split_probe_sensitivity_exact": split_ok,
        "exact_col_sensitivities_sq": col_norms,
        "hadamard4_zero_variance_exact": h4_exact,
    }


def verify_oracle_report(report: dict[str, Any]) -> None:
    """Validate every preregistered exact-Q mathematical invariant in an oracle report."""
    dr = report["dipole_rank2"]
    require_ok(
        dr["det_W"] == 7 and dr["c_L"] == "22" and dr["c_R"] == "4",
        "DIPOLE_EQUILIBRIUM_MISMATCH",
        "rank-2 dipole equilibrium witnesses mismatched",
    )
    require_ok(
        dr["phi2_opt"] == "3267" and dr["phi2_1sided"] == "4680" and dr["phi2_id"] == "4761",
        "DIPOLE_DOMINANCE_MISMATCH",
        "rank-2 dominance chain 3267 < 4680 < 4761 violated",
    )
    require_ok(
        bool(dr["gauge_invariant"]) and bool(dr["grid_2s_global_min"]) and bool(dr["grid_1s_lower_bound"]),
        "DIPOLE_OPTIMALITY_FAIL",
        "rank-2 gauge or grid optimality failed",
    )
    require_ok(
        dr["reduction_1sided_cL"] == "6" and dr["reduction_1sided_cR"] == "6",
        "REDUCTION_1SIDED_FAIL",
        "1-sided D* reduction constants mismatched",
    )

    sc = report["sinkhorn_contraction"]
    require_ok(
        sc["contraction_2x2_exact"] == "1/9" and bool(sc["cayley_exact_all_steps"]) and bool(sc["mass_conserved"]),
        "SINKHORN_2X2_FAIL",
        "2x2 exact Sinkhorn Cayley contraction or mass failed",
    )
    require_ok(
        bool(sc["monotone_3x3"]) and bool(sc["det_invariant"]) and bool(sc["entry_prod_invariant"]),
        "SINKHORN_3X3_INVARIANT_FAIL",
        "3x3 monotone convergence or unit-geom invariants failed",
    )

    sg = report["swiglu_gauge_silu"]
    require_ok(
        bool(sg["bilinear_gauge_exact_zero"]) and bool(sg["attn_gauge_exact_zero"]) and bool(sg["sign_flip_negates_exact"]),
        "GAUGE_INVARIANCE_FAIL",
        "bilinear or attention gauge witness failed",
    )
    require_ok(
        sg["phi_quad_defect_L2_z1"] == "1/3"
        and sg["phi_quad_fold_error_L2_z1"] == "1/6"
        and sg["phi_softsign_defect_L2_z1"] == "1/6"
        and sg["pre_silu_epilogue_err"] == "0"
        and sg["inv_epilogue_err_L2_z1"] == "27/10",
        "SILU_OBSTRUCTION_FAIL",
        "SiLU non-homogeneity obstruction witness failed",
    )

    u64 = report["u64_dipole_smearing"]
    require_ok(
        bool(u64["u64_orthog_64x64"]) and bool(u64["all_four_blocks_smeared"]) and u64["dipole_g16_inflation_ratios"] == ["16", "16"],
        "U64_SMEARING_FAIL",
        "U_64 orthogonality or 16x dipole smearing failed",
    )

    tj = report["tangent_only_jvp"]
    require_ok(
        bool(tj["taylor_matches_formula"])
        and bool(tj["rademacher_mean_zero"])
        and bool(tj["rademacher_orthog"])
        and bool(tj["jvp_matches_symbolic"])
        and bool(tj["hutchinson_frob_exact"])
        and bool(tj["col_jacobian_recovery_exact"])
        and bool(tj["split_probe_sensitivity_exact"])
        and bool(tj["hadamard4_zero_variance_exact"]),
        "TANGENT_JVP_FAIL",
        "TangentOnly JVP or exact Rademacher identity failed",
    )


def run_exact_q_oracle() -> dict[str, Any]:
    """Execute the full zero-float exact-Q verification suite and return a deterministic JSON-ready dict."""
    src_text = Path(__file__).read_text(encoding="utf-8")
    report = {
        "study": "EXP-SINKHORN-JVP-EXACT",
        "oracle_type": "exact_q_zero_float",
        "ast_audit": audit_zero_float_source(src_text),
        "dipole_rank2": compute_dipole_rank2_witness(),
        "sinkhorn_contraction": compute_sinkhorn_contraction_witness(),
        "swiglu_gauge_silu": compute_swiglu_gauge_witness(),
        "u64_dipole_smearing": compute_u64_dipole_witness(),
        "tangent_only_jvp": compute_tangent_jvp_witness(),
    }
    verify_oracle_report(report)
    return report


def main() -> int:
    report = run_exact_q_oracle()
    sys.stdout.write(json.dumps(report, sort_keys=True, allow_nan=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
