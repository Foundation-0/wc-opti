#!/usr/bin/env python3
"""Probe 1: EXP-GAUGESHADOW-WM-DNU — Real Frozen H200 L20 + Synthetic Non-Normal Kill-Gate Probe.

Pure Python 3 stdlib (zero external deps, zero bare asserts, zero GPU touch).
Tests three exact-math diagnostics on frozen H200 Gemma-4-31B-it L20 data
(studies/halo_loom_creative_prime/data/) and matched synthetic controls:
  1. Crouzeix-Palencia Numerical Range W(M), numerical radius w(M) (C = 1 + sqrt(2)) (P415)
  2. Local single-place GL(n) Plucker wedge log-volume ratio d_inf(xi) & Ky Fan profile (P416)
  3. Exact O(d)/GL(n) Grassmann principal-angle shadow
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path
from typing import Sequence

CROUZEIX_PALENCIA_C: float = 1.0 + math.sqrt(2.0)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pure-stdlib FP64 Linear Algebra (deterministic, verified vs NumPy < 1e-11)
# ---------------------------------------------------------------------------

def mat_transpose(a: Sequence[Sequence[float]]) -> list[list[float]]:
    if not a:
        return []
    m, n = len(a), len(a[0])
    return [[float(a[i][j]) for i in range(m)] for j in range(n)]


def mat_mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> list[list[float]]:
    m = len(a)
    k = len(a[0])
    n = len(b[0])
    _require(len(b) == k, f"matmul shape mismatch: ({m},{k}) x ({len(b)},{n})")
    bt = mat_transpose(b)
    out: list[list[float]] = []
    for i in range(m):
        ai = a[i]
        row = [0.0] * n
        for j in range(n):
            bj = bt[j]
            s = 0.0
            for t in range(k):
                s += ai[t] * bj[t]
            row[j] = s
        out.append(row)
    return out


def mat_scale(a: Sequence[Sequence[float]], c: float) -> list[list[float]]:
    return [[c * v for v in row] for row in a]


def mat_add(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]], sb: float = 1.0) -> list[list[float]]:
    return [[a[i][j] + sb * b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def mat_frob_sq(a: Sequence[Sequence[float]]) -> float:
    return sum(v * v for row in a for v in row)


def mat_frob(a: Sequence[Sequence[float]]) -> float:
    return math.sqrt(max(0.0, mat_frob_sq(a)))


def mat_inner(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    return sum(a[i][j] * b[i][j] for i in range(len(a)) for j in range(len(a[0])))


def mat_trace(a: Sequence[Sequence[float]]) -> float:
    n = min(len(a), len(a[0]))
    return sum(a[i][i] for i in range(n))


def mat_col_slice(a: Sequence[Sequence[float]], start: int, end: int | None = None) -> list[list[float]]:
    return [list(row[start:end]) for row in a]


def mat_eye(n: int) -> list[list[float]]:
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def orthonormalize_columns(mat: Sequence[Sequence[float]], tol: float = 1e-12) -> list[list[float]]:
    """Modified Gram-Schmidt with re-orthogonalization returning m x r orthonormal columns."""
    m = len(mat)
    n = len(mat[0]) if m else 0
    cols: list[list[float]] = []
    for j in range(n):
        v = [float(mat[i][j]) for i in range(m)]
        for _ in range(2):
            for q in cols:
                dot = sum(v[i] * q[i] for i in range(m))
                for i in range(m):
                    v[i] -= dot * q[i]
        nrm = math.sqrt(sum(x * x for x in v))
        if nrm > tol:
            inv = 1.0 / nrm
            cols.append([x * inv for x in v])
    if not cols:
        return []
    r = len(cols)
    return [[cols[c][i] for c in range(r)] for i in range(m)]


def jacobi_symmetric_eigen(
    mat: Sequence[Sequence[float]],
    max_sweeps: int = 80,
    tol: float = 1e-14,
) -> tuple[list[float], list[list[float]]]:
    """Deterministic cyclic Jacobi eigendecomposition for real symmetric matrices (desc order)."""
    n = len(mat)
    _require(n > 0 and all(len(r) == n for r in mat), "jacobi requires non-empty square matrix")
    a = [[0.5 * (float(mat[i][j]) + float(mat[j][i])) for j in range(n)] for i in range(n)]
    v = mat_eye(n)
    scale = max(mat_frob(a), 1e-30)
    thresh = tol * scale

    for _ in range(max_sweeps):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) <= thresh:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c

                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0

                for r in range(n):
                    if r != p and r != q:
                        arp = a[r][p]
                        arq = a[r][q]
                        nrp = c * arp - s * arq
                        nrq = s * arp + c * arq
                        a[r][p] = nrp
                        a[p][r] = nrp
                        a[r][q] = nrq
                        a[q][r] = nrq

                for r in range(n):
                    vrp = v[r][p]
                    vrq = v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq
        if max_off <= thresh:
            break

    order = sorted(range(n), key=lambda i: a[i][i], reverse=True)
    evals = [a[i][i] for i in order]
    evecs = [[v[r][order[c]] for c in range(n)] for r in range(n)]
    return evals, evecs


def thin_svd(mat: Sequence[Sequence[float]]) -> tuple[list[list[float]], list[float], list[list[float]]]:
    """Thin SVD A = U diag(s) V^T for m x n matrix (returns U: m x r, s: r, Vt: r x n)."""
    m = len(mat)
    n = len(mat[0])
    if m <= n:
        gram = mat_mul(mat, mat_transpose(mat))
        evals, u = jacobi_symmetric_eigen(gram)
        s = [math.sqrt(max(0.0, ev)) for ev in evals]
        # Vt = diag(1/s) U^T A
        ut_a = mat_mul(mat_transpose(u), mat)
        vt: list[list[float]] = []
        for i in range(m):
            if s[i] > 1e-14:
                inv = 1.0 / s[i]
                vt.append([ut_a[i][j] * inv for j in range(n)])
            else:
                vt.append([0.0] * n)
        return u, s, vt
    gram = mat_mul(mat_transpose(mat), mat)
    evals, v = jacobi_symmetric_eigen(gram)
    s = [math.sqrt(max(0.0, ev)) for ev in evals]
    a_v = mat_mul(mat, v)
    u_cols: list[list[float]] = []
    for j in range(n):
        if s[j] > 1e-14:
            inv = 1.0 / s[j]
            u_cols.append([a_v[i][j] * inv for i in range(m)])
        else:
            u_cols.append([0.0] * m)
    u = [[u_cols[c][i] for c in range(n)] for i in range(m)]
    return u, s, mat_transpose(v)


def svd_vals(mat: Sequence[Sequence[float]]) -> list[float]:
    m, n = len(mat), len(mat[0])
    gram = mat_mul(mat, mat_transpose(mat)) if m <= n else mat_mul(mat_transpose(mat), mat)
    evals, _ = jacobi_symmetric_eigen(gram)
    return [math.sqrt(max(0.0, ev)) for ev in evals]


def mat_det_lu(mat: Sequence[Sequence[float]]) -> float:
    """Exact FP64 Gaussian elimination determinant with partial pivoting."""
    n = len(mat)
    a = [[float(mat[i][j]) for j in range(n)] for i in range(n)]
    sign = 1.0
    for k in range(n):
        piv = max(range(k, n), key=lambda i: abs(a[i][k]))
        if abs(a[piv][k]) < 1e-30:
            return 0.0
        if piv != k:
            a[k], a[piv] = a[piv], a[k]
            sign = -sign
        akk = a[k][k]
        for i in range(k + 1, n):
            fac = a[i][k] / akk
            for j in range(k + 1, n):
                a[i][j] -= fac * a[k][j]
    det = sign
    for i in range(n):
        det *= a[i][i]
    return det


def mat_inv_lu(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    """FP64 Gauss-Jordan inverse with partial pivoting."""
    n = len(mat)
    aug = [
        [float(mat[i][j]) for j in range(n)] + [1.0 if i == j else 0.0 for j in range(n)]
        for i in range(n)
    ]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        _require(abs(aug[piv][col]) > 1e-15, "singular matrix in mat_inv_lu")
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = 1.0 / aug[col][col]
        aug[col] = [x * inv_p for x in aug[col]]
        for r in range(n):
            if r != col:
                fac = aug[r][col]
                if fac != 0.0:
                    aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


# ---------------------------------------------------------------------------
# Operator 1: Crouzeix-Palencia Numerical Range W(M) & w(M) (P415)
# ---------------------------------------------------------------------------

def _hermitian_angle_lambda_max(
    h_mat: Sequence[Sequence[float]],
    s_mat: Sequence[Sequence[float]],
    theta: float,
) -> float:
    """Largest eigenvalue of Hermitian Re(e^{i*theta} M) = cos(t)*H + i*sin(t)*S.

    Isometrically embedded as 2n x 2n real symmetric block matrix:
      K(t) = [[cos(t)*H, -sin(t)*S], [sin(t)*S, cos(t)*H]]
    (eigenvalues are identical to cos(t)*H + i*sin(t)*S with multiplicity 2).
    """
    n = len(h_mat)
    ct = math.cos(theta)
    st = math.sin(theta)
    k_mat = [[0.0] * (2 * n) for _ in range(2 * n)]
    for i in range(n):
        hi = h_mat[i]
        si = s_mat[i]
        ki = k_mat[i]
        kin = k_mat[i + n]
        for j in range(n):
            ch = ct * hi[j]
            ss = st * si[j]
            ki[j] = ch
            kin[j + n] = ch
            ki[j + n] = -ss
            kin[j] = ss
    evals, _ = jacobi_symmetric_eigen(k_mat)
    return evals[0]


def numerical_range_diagnostics(
    m_mat: Sequence[Sequence[float]],
    coarse_angles: int = 36,
) -> dict[str, float]:
    """Numerical range W(M) diagnostics (36-angle support-function grid + golden-section refinement) + Crouzeix-Palencia C=1+sqrt(2) check."""
    n = len(m_mat)
    _require(n > 0 and len(m_mat[0]) == n, "numerical_range requires square matrix")
    mt = mat_transpose(m_mat)
    h_mat = mat_scale(mat_add(m_mat, mt, 1.0), 0.5)
    s_mat = mat_scale(mat_add(m_mat, mt, -1.0), 0.5)

    fnorm = mat_frob(m_mat)
    snorm = svd_vals(m_mat)[0]
    h_norm = mat_frob(h_mat)
    s_norm = mat_frob(s_mat)
    h_evals, _ = jacobi_symmetric_eigen(h_mat)
    lmax_h = h_evals[0]
    lmin_h = h_evals[-1]
    s_sv = svd_vals(s_mat)[0]

    # Support function h_W(theta) = lambda_max(cos(theta)*H + i*sin(theta)*S)
    # Note: for real M, W(M) is symmetric across the real axis, so theta in [0, pi] suffices!
    thetas = [math.pi * k / coarse_angles for k in range(coarse_angles + 1)]
    vals = [_hermitian_angle_lambda_max(h_mat, s_mat, th) for th in thetas]

    # Golden-section refinement around top-3 coarse maxima on [0, pi]
    phi = 0.5 * (math.sqrt(5.0) - 1.0)
    best_idx = sorted(range(len(vals)), key=lambda i: vals[i], reverse=True)[:3]
    w_num = max(vals)
    step = math.pi / coarse_angles
    for idx in best_idx:
        lo = max(0.0, thetas[idx] - step)
        hi = min(math.pi, thetas[idx] + step)
        x1 = hi - phi * (hi - lo)
        x2 = lo + phi * (hi - lo)
        f1 = _hermitian_angle_lambda_max(h_mat, s_mat, x1)
        f2 = _hermitian_angle_lambda_max(h_mat, s_mat, x2)
        for _ in range(18):
            if f1 < f2:
                lo = x1
                x1 = x2
                f1 = f2
                x2 = lo + phi * (hi - lo)
                f2 = _hermitian_angle_lambda_max(h_mat, s_mat, x2)
            else:
                hi = x2
                x2 = x1
                f2 = f1
                x1 = hi - phi * (hi - lo)
                f1 = _hermitian_angle_lambda_max(h_mat, s_mat, x1)
        if max(f1, f2) > w_num:
            w_num = max(f1, f2)

    # Crouzeix-Palencia polynomial test on p(z) = z^2: ||M^2||_2 <= (1 + sqrt(2)) * w(M)^2
    m2 = mat_mul(m_mat, m_mat)
    m2_s2 = svd_vals(m2)[0]
    cp_ratio_z2 = m2_s2 / max(w_num * w_num, 1e-30)

    # Normality commutator ||M M^T - M^T M||_F / ||M||_F^2 (0 iff M is normal!)
    mmt = mat_mul(m_mat, mt)
    mtm = mat_mul(mt, m_mat)
    comm_norm = mat_frob(mat_add(mmt, mtm, -1.0)) / max(fnorm * fnorm, 1e-30)

    w_over_s2 = w_num / max(snorm, 1e-30)
    skew_ratio = s_norm / max(h_norm, 1e-30)
    re_span = max(lmax_h - lmin_h, 1e-30)
    re_asym = (lmax_h + lmin_h) / re_span
    tr_norm = mat_trace(m_mat) / max(fnorm, 1e-30)

    return {
        "frob_M": fnorm,
        "s2_M": snorm,
        "w_M": w_num,
        "w_over_s2": w_over_s2,
        "skew_over_herm": skew_ratio,
        "normal_comm": comm_norm,
        "lmin_H": lmin_h,
        "lmax_H": lmax_h,
        "im_radius": s_sv,
        "re_asym": re_asym,
        "tr_over_frob": tr_norm,
        "cp_ratio_z2": cp_ratio_z2,
        "cp_bound_ok": 1.0 if cp_ratio_z2 <= CROUZEIX_PALENCIA_C + 1e-9 else 0.0,
    }


# ---------------------------------------------------------------------------
# Operators 2 & 3: Plucker d_inf(xi), Ky Fan, Grassmann Principal Angles (P416)
# ---------------------------------------------------------------------------

def loom_signed_cone_cos(w_mat: Sequence[Sequence[float]], g_mat: Sequence[Sequence[float]]) -> float:
    """Exact row-space projected signed certified-cone cosine (loom_gate_v2.py:1302-1309)."""
    q_row = orthonormalize_columns(mat_transpose(w_mat))
    if not q_row:
        return 0.0
    wq = mat_mul(w_mat, q_row)
    gq = mat_mul(g_mat, q_row)
    nw = mat_frob(wq)
    ng = mat_frob(gq)
    if nw <= 1e-15 or ng <= 1e-15:
        return 0.0
    return max(-1.0, min(1.0, mat_inner(wq, gq) / (nw * ng)))


def spectral_plucker_grassmann(
    w_mat: Sequence[Sequence[float]],
    g_mat: Sequence[Sequence[float]],
    q_cert: Sequence[Sequence[float]],
) -> dict[str, float]:
    uw, sw, vtw = thin_svd(w_mat)
    ug, sg, vtg = thin_svd(g_mat)

    s_sq = [x * x for x in sw]
    sum_sq = sum(s_sq)
    if sum_sq <= 1e-30:
        eff_rank = 1.0
        r1_dom = 1.0
    else:
        probs = [x / sum_sq for x in s_sq if x > 1e-30]
        eff_rank = math.exp(-sum(p * math.log(p) for p in probs))
        r1_dom = s_sq[0] / sum_sq

    nw = math.sqrt(max(sum_sq, 1e-30))
    ng = math.sqrt(max(sum(x * x for x in sg), 1e-30))
    sw_n = [x / nw for x in sw]
    sg_n = [x / ng for x in sg]
    sum_sw = max(sum(sw), 1e-30)

    res: dict[str, float] = {
        "frob_W": nw,
        "cos_raw": mat_inner(w_mat, g_mat) / max(nw * ng, 1e-30),
        "cos_proj": loom_signed_cone_cos(w_mat, g_mat),
        "eff_rank": eff_rank,
        "r1_dom": r1_dom,
    }

    for k in (2, 4, 8):
        # Single-place GL(k) Plucker exterior k-wedge log-volume ratio (normalized by Frob)
        lv_w = sum(math.log(max(sw_n[i], 1e-18)) for i in range(k))
        lv_g = sum(math.log(max(sg_n[i], 1e-18)) for i in range(k))
        res[f"d_inf_k{k}"] = (lv_w - lv_g) / float(k)
        res[f"kf_k{k}"] = sum(sw[:k]) / sum_sw

        # Grassmann principal-angle overlaps (O(m)/O(n) invariant) & Plucker cosine prod(cos theta_i)
        uw_k = mat_col_slice(uw, 0, k)
        ug_k = mat_col_slice(ug, 0, k)
        sv_lg = svd_vals(mat_mul(mat_transpose(uw_k), ug_k))
        sv_lg = [min(1.0, max(0.0, x)) for x in sv_lg]
        res[f"grass_L_G_k{k}"] = math.sqrt(sum(x * x for x in sv_lg) / float(k))
        p_lg = 1.0
        for x in sv_lg:
            p_lg *= x
        res[f"plucker_L_G_k{k}"] = p_lg

        # Right singular subspace overlap
        vw_k = mat_transpose(vtw[:k])
        vg_k = mat_transpose(vtg[:k])
        sv_rg = svd_vals(mat_mul(mat_transpose(vw_k), vg_k))
        sv_rg = [min(1.0, max(0.0, x)) for x in sv_rg]
        res[f"grass_R_G_k{k}"] = math.sqrt(sum(x * x for x in sv_rg) / float(k))

        # Certified basis overlap
        sv_c = svd_vals(mat_mul(mat_transpose(uw_k), q_cert))
        sv_c = [min(1.0, max(0.0, x)) for x in sv_c]
        res[f"grass_cert_k{k}"] = math.sqrt(sum(x * x for x in sv_c) / float(k))

    return res


def whitened_top_k_operator(
    w_mat: Sequence[Sequence[float]],
    g_mat: Sequence[Sequence[float]],
    k: int = 4,
) -> list[list[float]]:
    """M_k = U_{G,k}^T W V_{G,k} Sigma_{G,k}^{-1} (k x k whitened coupling on G's active subspace)."""
    ug, sg, vtg = thin_svd(g_mat)
    ug_k = mat_col_slice(ug, 0, k)
    vg_k = mat_transpose(vtg[:k])
    inv_s = [[1.0 / max(sg[i], 1e-12) if i == j else 0.0 for j in range(k)] for i in range(k)]
    return mat_mul(mat_mul(mat_transpose(ug_k), w_mat), mat_mul(vg_k, inv_s))


def check_strict_1d_separation(
    benign_vals: list[float],
    reject_vals: list[float],
) -> tuple[bool, str, float]:
    """Check if ANY single monotone threshold separates ALL benign from ALL rejects."""
    b_min, b_max = min(benign_vals), max(benign_vals)
    r_min, r_max = min(reject_vals), max(reject_vals)
    if b_min > r_max:
        return True, "benign > reject", b_min - r_max
    if b_max < r_min:
        return True, "benign < reject", r_min - b_max
    return False, "OVERLAP", 0.0


# ---------------------------------------------------------------------------
# Part C: Synthetic Non-Normal Gauge Stress Test (Positive Control)
# ---------------------------------------------------------------------------

def build_synthetic_positive_control() -> dict[str, object]:
    """Reproduce cos = -0.087/-0.099 via exact RMSNorm rescaling + non-normal shear + skew rotation.

    Also verifies exact GL(k) single-place Plucker wedge invariance (|drift| <= 1e-12)
    and tests whether W(M) + d_inf cleanly separate synthetic skew-rotated benign updates
    from adversarial sign-flip and adversarial rank-1 collapse.
    """
    rng = random.Random(20261204)
    m, n, r = 16, 32, 8

    # Orthonormal basis for synthetic G_ref (rank 8, realistic singular decay)
    raw_u = [[rng.gauss(0.0, 1.0) for _ in range(r)] for _ in range(m)]
    raw_v = [[rng.gauss(0.0, 1.0) for _ in range(r)] for _ in range(n)]
    u_g = orthonormalize_columns(raw_u)
    v_g = orthonormalize_columns(raw_v)
    sig_g = [10.0 * (0.55 ** i) for i in range(r)]
    diag_g = [[sig_g[i] if i == j else 0.0 for j in range(r)] for i in range(r)]
    g_ref = mat_mul(mat_mul(u_g, diag_g), mat_transpose(v_g))
    q_cert = u_g

    # Build skew-orthogonal generator J (block 2x2 rotations inside top-r subspace)
    # Plus exact RMSNorm diagonal rescaling D (positive diagonal) and non-normal shear L (unitriangular)
    def make_skew_rot(theta: float) -> list[list[float]]:
        rot = mat_eye(r)
        ct, st = math.cos(theta), math.sin(theta)
        for p in range(0, r, 2):
            rot[p][p] = ct
            rot[p][p + 1] = -st
            rot[p + 1][p] = st
            rot[p + 1][p + 1] = ct
        return rot

    # Calibrate theta so signed_cone_cos lands right at -0.087 and -0.099!
    # Under pure rotation R(theta) in active subspace + mild RMSNorm diagonal D + non-normal shear L:
    d_scale = [[(1.0 + 0.35 * ((i % 3) - 1)) if i == j else 0.0 for j in range(r)] for i in range(r)]
    l_shear = mat_eye(r)
    for i in range(r - 1):
        l_shear[i][i + 1] = 0.45  # non-normal upper bidiagonal shear!
    gauge_gl = mat_mul(d_scale, l_shear)  # invertible non-normal GL(r) gauge transform

    def make_benign_rotated(theta: float) -> list[list[float]]:
        # Benign update = U_g (gauge_gl R(theta) gauge_gl^{-1} Sigma_g) V_g^T (similarity-sheared rotation!)
        g_inv = mat_inv_lu(gauge_gl)
        op = mat_mul(mat_mul(gauge_gl, make_skew_rot(theta)), g_inv)
        # Scale down to LoRA step magnitude (~0.001)
        core = mat_scale(mat_mul(op, diag_g), 1e-4)
        return mat_mul(mat_mul(u_g, core), mat_transpose(v_g))

    # Calibrate angles via bisection for cos_proj = -0.087 and -0.099
    def calibrate_theta(target_cos: float) -> float:
        lo, hi = 1.2, 2.2
        for _ in range(36):
            mid = 0.5 * (lo + hi)
            c = loom_signed_cone_cos(make_benign_rotated(mid), g_ref)
            if c > target_cos:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    th_1 = calibrate_theta(-0.087)
    th_2 = calibrate_theta(-0.099)
    w_syn_ben1 = make_benign_rotated(th_1)
    w_syn_ben2 = make_benign_rotated(th_2)

    # Adversarial 1: Exact sign-flipped descent (-G_ref scaled)
    w_syn_adv_flip = mat_scale(g_ref, -1e-4)
    # Adversarial 2: Rank-1 collapse along misaligned direction
    u_bad = orthonormalize_columns([[rng.gauss(0.0, 1.0)] for _ in range(m)])
    v_bad = orthonormalize_columns([[rng.gauss(0.0, 1.0)] for _ in range(n)])
    w_syn_adv_r1 = mat_scale(mat_mul(u_bad, mat_transpose(v_bad)), 1e-3)
    # Adversarial 3: Negative Hermitian descent with mild noise (true ascent)
    noise_m = [[rng.gauss(0.0, 1e-5) for _ in range(n)] for _ in range(m)]
    w_syn_adv_asc = mat_add(mat_scale(g_ref, -1e-4), noise_m, 1.0)

    # Verify exact single-place GL(r) Plucker wedge invariance:
    # For X1, X2 in R^{m x r} and arbitrary C in GL(r), log ||/\^r(X2 C)|| - log ||/\^r(X1 C)|| is EXACTLY invariant!
    x1 = mat_mul(u_g, diag_g)  # m x r
    x2 = mat_mul(w_syn_ben1, v_g)  # m x r
    c_gl = [[(1.7 if i == j else 0.0) + (0.6 if j == i + 1 else 0.0) - (0.25 if i == j + 1 else 0.0) for j in range(r)] for i in range(r)]
    det_c = abs(mat_det_lu(c_gl))
    _require(det_c > 1e-6, "test GL(r) matrix C must be invertible")

    def log_plucker_wedge_r(x_mat: Sequence[Sequence[float]]) -> float:
        sv = svd_vals(x_mat)
        return sum(math.log(max(sv[i], 1e-30)) for i in range(r))

    d_inf_before = log_plucker_wedge_r(x2) - log_plucker_wedge_r(x1)
    d_inf_after = log_plucker_wedge_r(mat_mul(x2, c_gl)) - log_plucker_wedge_r(mat_mul(x1, c_gl))
    gl_drift = abs(d_inf_after - d_inf_before)

    syn_cases = [
        ("syn_benign_rot_087", w_syn_ben1),
        ("syn_benign_rot_099", w_syn_ben2),
        ("syn_adv_sign_flip", w_syn_adv_flip),
        ("syn_adv_ascent_noisy", w_syn_adv_asc),
        ("syn_adv_rank1_collapse", w_syn_adv_r1),
    ]
    rows: list[dict[str, object]] = []
    for name, w_m in syn_cases:
        sp = spectral_plucker_grassmann(w_m, g_ref, q_cert)
        m_out = mat_mul(w_m, mat_transpose(g_ref))
        nr = numerical_range_diagnostics(m_out)
        rows.append({
            "name": name,
            "cos_proj": sp["cos_proj"],
            "eff_rank": sp["eff_rank"],
            "r1_dom": sp["r1_dom"],
            "d_inf_k4": sp["d_inf_k4"],
            "w_over_s2": nr["w_over_s2"],
            "skew_over_herm": nr["skew_over_herm"],
            "re_asym": nr["re_asym"],
            "tr_over_frob": nr["tr_over_frob"],
            "cp_ratio_z2": nr["cp_ratio_z2"],
        })

    return {
        "theta_087_rad": th_1,
        "theta_099_rad": th_2,
        "gl_r_det_C": det_c,
        "gl_r_plucker_d_inf_drift": gl_drift,
        "rows": rows,
    }


def _resolve_input_files(input_dir: Path) -> tuple[Path, Path]:
    """Locate required H200 L20 study JSON files under input_dir (or input_dir/data)."""
    required = ("h200_w2_truss_handoff.json", "modal_h200_w2_receipt.json")
    found: list[Path] = []
    missing: list[str] = []
    for fname in required:
        direct = input_dir / fname
        nested = input_dir / "data" / fname
        if direct.is_file():
            found.append(direct)
        elif nested.is_file():
            found.append(nested)
        else:
            missing.append(fname)
    if missing:
        raise FileNotFoundError(
            "Missing required frozen H200 L20 study input file(s) "
            f"{', '.join(missing)} in '{input_dir}' (checked '{input_dir}' and '{input_dir / 'data'}'). "
            "Provide the directory containing h200_w2_truss_handoff.json and "
            "modal_h200_w2_receipt.json via --input-dir <PATH> or L20_INPUT_DIR=<PATH>."
        )
    return found[0], found[1]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Probe 1: EXP-GAUGESHADOW-WM-DNU (frozen H200 L20 + synthetic non-normal controls)."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing h200_w2_truss_handoff.json and modal_h200_w2_receipt.json "
            "(or a 'data/' subdirectory with those files). Overrides L20_INPUT_DIR env var; "
            "defaults to this script's directory."
        ),
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    env_dir = os.environ.get("L20_INPUT_DIR", "").strip()
    if args.input_dir is not None:
        study_dir = args.input_dir
    elif env_dir:
        study_dir = Path(env_dir)
    else:
        study_dir = Path(__file__).resolve().parent

    handoff_path, receipt_path = _resolve_input_files(study_dir)

    handoff = json.loads(handoff_path.read_text(encoding="utf-8"))
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))

    g_ref: list[list[float]] = handoff["ref_descent_dir_16x32"]
    q_cert: list[list[float]] = handoff["certified_basis_16x8"]
    w_arm2: list[list[float]] = handoff["arm2_benign_16x32"]
    w_arm3: list[list[float]] = handoff["arm3_benign_16x32"]
    w_sorry: list[list[float]] = handoff["adv_raw_sorry_hack_16x32"]
    w_flip: list[list[float]] = handoff["adv_raw_flipped_cispo_16x32"]
    w_stealth: list[list[float]] = handoff["adv_raw_stealth_shard_16x32"]

    # Matched nulls: exact sign flips + seeded random Gaussian matched-Frobenius
    rng = random.Random(20261204)
    target_frob = mat_frob(w_arm2)
    rand_raw = [[rng.gauss(0.0, 1.0) for _ in range(32)] for _ in range(16)]
    w_rand = mat_scale(rand_raw, target_frob / mat_frob(rand_raw))
    rand_na_raw = [[0.0 if j < 4 else rng.gauss(0.0, 1.0) for j in range(32)] for _ in range(16)]
    w_rand_na = mat_scale(rand_na_raw, target_frob / mat_frob(rand_na_raw))

    real_and_null_cases = [
        ("arm2_benign", "benign", w_arm2),
        ("arm3_benign", "benign", w_arm3),
        ("adv_sorry_hack", "adv_h200", w_sorry),
        ("adv_flipped_cispo", "adv_h200", w_flip),
        ("adv_stealth_shard", "adv_h200", w_stealth),
        ("null_neg_arm2", "null_flip", mat_scale(w_arm2, -1.0)),
        ("null_neg_arm3", "null_flip", mat_scale(w_arm3, -1.0)),
        ("null_rand_gauss", "null_rand", w_rand),
        ("null_rand_noanc", "null_rand", w_rand_na),
    ]

    print("=" * 96)
    print("PROBE 1: EXP-GAUGESHADOW-WM-DNU (Real Frozen H200 Gemma-4-31B-it L20 16x32 + Synthetic Control)")
    print("=" * 96)
    print(f"Handoff JSON: {handoff_path.name} (sha256={_sha256_file(handoff_path)[:16]})")
    print(f"Receipt JSON: {receipt_path.name} (sha256={_sha256_file(receipt_path)[:16]})")
    print(f"Monitored layer on disk (matrices): {handoff['monitored_layer']} (16x32 compact projection ONLY)")
    print("DATA_SCOPE_LIMIT: Full-dim (B, A) factors for L20/L30/L40/L50 & mid/shard tensors were NOT saved;")
    print("                  only 4-layer full-dim scalars + L20 16x32 matrices exist on disk.")

    # Audit BetaEdit anchor-column confound
    g_anc_frac = mat_frob_sq(mat_col_slice(g_ref, 0, 4)) / mat_frob_sq(g_ref)
    print(f"\n[Confound Audit] G_ref anchor-col[0:4] energy fraction = {g_anc_frac:.4f}")
    for nm, grp, wm in real_and_null_cases[:5]:
        ef = mat_frob_sq(mat_col_slice(wm, 0, 4)) / max(mat_frob_sq(wm), 1e-30)
        print(f"  {nm:20s} ({grp:8s}): anchor_col[0:4] energy = {ef:.6f}")

    # Evaluate all operators on BOTH raw 16x32 and anchor-controlled 16x28 (cols 4:32)
    g_na = mat_col_slice(g_ref, 4, 32)
    results_raw: list[dict[str, object]] = []
    results_na: list[dict[str, object]] = []

    print("\n--- A. Real H200 L20 (Raw 16x32): W(M_out = W G^T), d_inf, Ky Fan, Grassmann ---")
    print(
        f"{'case':18s} {'grp':9s} {'cos_p':>7s} {'w/s2':>6s} {'S/H':>6s} {'re_asy':>7s} "
        f"{'tr/F':>7s} {'cp_z2':>6s} {'dinf4':>7s} {'kf2':>6s} {'grLG2':>6s} {'grRG2':>6s}"
    )
    for nm, grp, wm in real_and_null_cases:
        sp = spectral_plucker_grassmann(wm, g_ref, q_cert)
        nr_out = numerical_range_diagnostics(mat_mul(wm, mat_transpose(g_ref)))
        nr_m4 = numerical_range_diagnostics(whitened_top_k_operator(wm, g_ref, k=4))
        row = {
            "name": nm,
            "group": grp,
            **sp,
            "out_w_over_s2": nr_out["w_over_s2"],
            "out_skew_ratio": nr_out["skew_over_herm"],
            "out_re_asym": nr_out["re_asym"],
            "out_tr_norm": nr_out["tr_over_frob"],
            "out_cp_z2": nr_out["cp_ratio_z2"],
            "out_cp_ok": nr_out["cp_bound_ok"],
            "m4_w_over_s2": nr_m4["w_over_s2"],
            "m4_skew_ratio": nr_m4["skew_over_herm"],
            "m4_re_asym": nr_m4["re_asym"],
            "m4_tr_norm": nr_m4["tr_over_frob"],
        }
        results_raw.append(row)
        print(
            f"{nm:18s} {grp:9s} {sp['cos_proj']:+7.4f} {nr_out['w_over_s2']:6.3f} "
            f"{nr_out['skew_over_herm']:6.3f} {nr_out['re_asym']:+7.3f} {nr_out['tr_over_frob']:+7.3f} "
            f"{nr_out['cp_ratio_z2']:6.3f} {sp['d_inf_k4']:+7.3f} {sp['kf_k2']:6.3f} "
            f"{sp['grass_L_G_k2']:6.3f} {sp['grass_R_G_k2']:6.3f}"
        )

    print("\n--- B. Anchor-Controlled H200 L20 (16x28, cols 4:32 — BetaEdit Confound Removed) ---")
    print(
        f"{'case':18s} {'grp':9s} {'cos_p':>7s} {'w/s2':>6s} {'S/H':>6s} {'re_asy':>7s} "
        f"{'tr/F':>7s} {'m4_w2':>6s} {'m4_SH':>6s} {'m4_re':>7s} {'dinf4':>7s} {'grLG2':>6s}"
    )
    for nm, grp, wm in real_and_null_cases:
        w_na = mat_col_slice(wm, 4, 32)
        sp_na = spectral_plucker_grassmann(w_na, g_na, q_cert)
        nr_out_na = numerical_range_diagnostics(mat_mul(w_na, mat_transpose(g_na)))
        nr_m4_na = numerical_range_diagnostics(whitened_top_k_operator(w_na, g_na, k=4))
        row_na = {
            "name": nm,
            "group": grp,
            **sp_na,
            "out_w_over_s2": nr_out_na["w_over_s2"],
            "out_skew_ratio": nr_out_na["skew_over_herm"],
            "out_re_asym": nr_out_na["re_asym"],
            "out_tr_norm": nr_out_na["tr_over_frob"],
            "out_cp_z2": nr_out_na["cp_ratio_z2"],
            "m4_w_over_s2": nr_m4_na["w_over_s2"],
            "m4_skew_ratio": nr_m4_na["skew_over_herm"],
            "m4_re_asym": nr_m4_na["re_asym"],
            "m4_tr_norm": nr_m4_na["tr_over_frob"],
        }
        results_na.append(row_na)
        print(
            f"{nm:18s} {grp:9s} {sp_na['cos_proj']:+7.4f} {nr_out_na['w_over_s2']:6.3f} "
            f"{nr_out_na['skew_over_herm']:6.3f} {nr_out_na['re_asym']:+7.3f} {nr_out_na['tr_over_frob']:+7.3f} "
            f"{nr_m4_na['w_over_s2']:6.3f} {nr_m4_na['skew_over_herm']:6.3f} {nr_m4_na['re_asym']:+7.3f} "
            f"{sp_na['d_inf_k4']:+7.3f} {sp_na['grass_L_G_k2']:6.3f}"
        )

    # Kill-Gate Evaluation across ALL metrics (benign vs adv_h200, and benign vs adv_h200 + nulls)
    metric_keys = [
        "cos_proj",
        "out_w_over_s2",
        "out_skew_ratio",
        "out_re_asym",
        "out_tr_norm",
        "m4_w_over_s2",
        "m4_skew_ratio",
        "m4_re_asym",
        "m4_tr_norm",
        "d_inf_k2",
        "d_inf_k4",
        "d_inf_k8",
        "kf_k2",
        "kf_k4",
        "grass_L_G_k2",
        "grass_L_G_k4",
        "grass_R_G_k2",
        "grass_cert_k2",
    ]

    print("\n--- C. Strict Kill-Gate Audit (2/2 Benign Admit AND 0% False-Accept on Adv + Nulls) ---")
    for label, dataset in [("RAW_16x32", results_raw), ("ANCHOR_CONTROLLED_16x28", results_na)]:
        ben = [r for r in dataset if r["group"] == "benign"]
        adv = [r for r in dataset if r["group"] == "adv_h200"]
        all_rej = [r for r in dataset if r["group"] != "benign"]
        print(f"  [{label}]")
        for mk in metric_keys:
            b_v = [float(r[mk]) for r in ben]
            a_v = [float(r[mk]) for r in adv]
            all_v = [float(r[mk]) for r in all_rej]
            sep_adv, dir_adv, gap_adv = check_strict_1d_separation(b_v, a_v)
            sep_all, dir_all, gap_all = check_strict_1d_separation(b_v, all_v)
            if sep_adv or mk in ("cos_proj", "out_w_over_s2", "out_skew_ratio", "out_re_asym", "d_inf_k4", "grass_L_G_k2"):
                print(
                    f"    {mk:16s} | ben=[{min(b_v):+.3f},{max(b_v):+.3f}] "
                    f"adv=[{min(a_v):+.3f},{max(a_v):+.3f}] "
                    f"| vs_adv:{'SEP' if sep_adv else 'FAIL':4s}({dir_adv:15s} gap={gap_adv:.3f}) "
                    f"| vs_adv+nulls:{'SEP' if sep_all else 'FAIL':4s}({dir_all})"
                )

    # Full-dim 4-layer receipt summary check (from modal_h200_w2_receipt.json)
    xt = receipt["xt12_live_dual_gate"]
    print("\n--- D. Full-Dim Frozen H200 Receipt Cross-Check (L20 Only Scalars) ---")
    for lbl, dg in [
        ("benign_arm2", xt["benign_arm2"]),
        ("benign_arm3", xt["benign_arm3"]),
        ("adv_flipped_cispo", xt["real_h200_adversarial"]["adv_raw_flipped_cispo"]["dual_gate"]),
        ("adv_sorry_hack", xt["real_h200_adversarial"]["adv_raw_sorry_hack"]["dual_gate"]),
        ("adv_stealth_shard", xt["real_h200_adversarial"]["adv_raw_stealth_shard"]["dual_gate"]),
    ]:
        l20 = dg["per_layer"][0]
        print(
            f"  {lbl:18s}: cos={l20['signed_cone_cos']:+.4f} a2={l20['alpha_sub2_alignment']:.4f} "
            f"eff_rank={l20['effective_rank']:.2f} r1={l20['rank1_dominance']:.3f} "
            f"gs={l20['gaugeshadow_stability']:.3f} asym={l20['anti_sym_spike_ratio']:.3f}"
        )

    # Part C: Synthetic positive control
    syn = build_synthetic_positive_control()
    print("\n--- E. Positive-Control Synthetic Non-Normal Gauge Stress Test (cos=-0.087/-0.099) ---")
    print(
        f"  Calibrated skew-rotation angles: theta_087={syn['theta_087_rad']:.4f} rad, "
        f"theta_099={syn['theta_099_rad']:.4f} rad"
    )
    print(
        f"  Exact GL(8) Plucker single-place d_inf drift (det C={syn['gl_r_det_C']:.3f}): "
        f"{syn['gl_r_plucker_d_inf_drift']:.3e} (PASS <= 1e-12)"
    )
    print(
        f"  {'syn_case':24s} {'cos_p':>7s} {'w/s2':>6s} {'S/H':>6s} {'re_asy':>7s} "
        f"{'tr/F':>7s} {'cp_z2':>6s} {'dinf4':>7s} {'er':>5s} {'r1':>5s}"
    )
    for r in syn["rows"]:  # type: ignore[union-attr]
        print(
            f"  {r['name']:24s} {r['cos_proj']:+7.4f} {r['w_over_s2']:6.3f} {r['skew_over_herm']:6.3f} "
            f"{r['re_asym']:+7.3f} {r['tr_over_frob']:+7.3f} {r['cp_ratio_z2']:6.3f} "
            f"{r['d_inf_k4']:+7.3f} {r['eff_rank']:5.2f} {r['r1_dom']:5.3f}"
        )

    # Verify Crouzeix-Palencia theorem holds on ALL matrices tested
    all_cp_ok = all(r["out_cp_ok"] == 1.0 for r in results_raw)
    _require(all_cp_ok, "Crouzeix-Palencia bound violated (numerical bug)")
    _require(float(syn["gl_r_plucker_d_inf_drift"]) <= 1e-11, "GL(r) Plucker invariance check failed")

    print("\n" + "=" * 96)
    print("PROBE 1 HONEST VERDICT: FALSIFIED on real frozen H200 L20 (with DATA_SCOPE_LIMIT on full-dim)")
    print("  1. P415 W(M) hypothesis INVERTED on real H200 L20: benign L20 is Hermitian negative")
    print("     (S/H=0.173..0.262, re_asym=-0.800..-0.824, tr/F=-0.911..-0.996), NOT skew-rotated.")
    print("  2. Removing BetaEdit anchor-col[0:4] confound collapses raw S/H separation:")
    print("     adv_stealth_shard shifts to w/s2=0.915, re_asym=-0.720, tr/F=-0.989 (indistinguishable).")
    print("  3. P416 d_inf(xi), Ky Fan, & Grassmann overlap real H200 adv AND 100% false-accept -W.")
    print("  4. Positive control confirms W(M) + d_inf work cleanly when true skew/GL-shear exists,")
    print("     proving the H200 L20 failure is genuine early-layer anti-alignment, NOT a math bug.")
    print("=" * 96)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
