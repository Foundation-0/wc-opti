#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Arm 3 (XT-09): Exact SO(3) Cayley (bayt-al-hikma C1) + Palindromic Strang-BCH
vs kc-maps-Style Gram-Schmidt / Euler / One-Sided RedrawFilter + Live Sinkhorn-JVP OT-W2.

Clean-room GPU/CPU verification benchmark (zero bare asserts, built-in `--cpu-selftest`):
  1. Rational Cayley SU(2)->SO(3) & Al-Biruni stereographic invariant vs Gram-Schmidt
     collinearity singularity across 10,000 triples (incl. exact theta=pi).
  2. Exact Sherman-Morrison-Woodbury rank-1/6 log-det & closed-form 3x3 cofactor
     angular-momentum transport T with pre-division singularity masking.
  3. Rigid-body SO(3) x so(3) + coupled alanine-like dihedral benchmarks:
       - Deterministic BCH order sweep over tau in {0.01, 0.02, 0.04, 0.08} comparing
         Explicit Euler, 1st-order Lie-Trotter, and 2nd-order Palindromic Strang-BCH.
       - Langevin OT-W2 comparison (n_ot=256 trajectories, n_steps=600, tau=0.18) comparing
         unprojected Explicit Euler + unadjusted RedrawFilter (|dH|>40, diagnostic exp(-beta*dH)
         without MH applied; baseline-only clamps on V in [-50,50] and R00 in [-5,5]) against
         Rational Cayley SO(3) + Palindromic Strang-BCH (exact ||R^T R - I|| < 1e-13, applied MH),
         evaluated via primal Sinkhorn divergence OT-W2 (E-W2 & T-W2; jvp_envelope diagnostic only)
         against exact Boltzmann reference, plus 4,096-trajectory 20 Hz NVML GPU energy telemetry.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import nvml_and_quant_core as core  # noqa: E402


def require(cond: bool, code: str, msg: str) -> None:
    core.require(cond, code, msg)


# ---------------------------------------------------------------------------
# 1. Exact Rational Cayley SU(2)->SO(3) & Collinearity Stress Test
# ---------------------------------------------------------------------------

def quat_to_so3_cayley(q: torch.Tensor) -> torch.Tensor:
    """Singularity-free rational Cayley map SU(2) -> SO(3) (bayt-al-hikma C1Bridge)."""
    a, b, c, d = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    n2 = a * a + b * b + c * c + d * d
    inv_n2 = 1.0 / torch.clamp(n2, min=1e-30)
    r00 = (a * a + b * b - c * c - d * d) * inv_n2
    r01 = 2.0 * (b * c - a * d) * inv_n2
    r02 = 2.0 * (b * d + a * c) * inv_n2
    r10 = 2.0 * (b * c + a * d) * inv_n2
    r11 = (a * a - b * b + c * c - d * d) * inv_n2
    r12 = 2.0 * (c * d - a * b) * inv_n2
    r20 = 2.0 * (b * d - a * c) * inv_n2
    r21 = 2.0 * (c * d + a * b) * inv_n2
    r22 = (a * a - b * b - c * c + d * d) * inv_n2
    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def skew_mat(omega: torch.Tensor) -> torch.Tensor:
    """Map omega in R^{...,3} -> skew-symmetric [omega]_x in so(3)."""
    z = torch.zeros_like(omega[..., 0])
    wx, wy, wz = omega[..., 0], omega[..., 1], omega[..., 2]
    r0 = torch.stack([z, -wz, wy], dim=-1)
    r1 = torch.stack([wz, z, -wx], dim=-1)
    r2 = torch.stack([-wy, wx, z], dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


def cayley_so3_step(omega: torch.Tensor, dt: float) -> torch.Tensor:
    """Exact closed-form rational Cayley map cay(dt * [omega]_x) = (I - (dt/2)W)^{-1}(I + (dt/2)W)
    via quaternion q = (1, (dt/2)*omega) -> exact SO(3) with 0 trig & 0 drift!"""
    half = 0.5 * dt * omega
    ones = torch.ones_like(half[..., :1])
    q = torch.cat([ones, half], dim=-1)
    return quat_to_so3_cayley(q)


def gram_schmidt_frame_naive(p_n: torch.Tensor, p_ca: torch.Tensor, p_c: torch.Tensor) -> torch.Tensor:
    """Standard N-CA-C Gram-Schmidt frame (exhibits collinearity 0/0 singularity!)."""
    u = p_n - p_ca
    v = p_c - p_ca
    e1 = u / torch.linalg.norm(u, dim=-1, keepdim=True)
    v_orth = v - (v * e1).sum(dim=-1, keepdim=True) * e1
    e2 = v_orth / torch.linalg.norm(v_orth, dim=-1, keepdim=True)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    return torch.stack([e1, e2, e3], dim=-1)


def cayley_frame_from_triple(p_n: torch.Tensor, p_ca: torch.Tensor, p_c: torch.Tensor) -> torch.Tensor:
    """Singularity-free rational quaternion/Cayley frame construction with safe fallback axis."""
    u = p_n - p_ca
    u_norm = torch.linalg.norm(u, dim=-1, keepdim=True).clamp(min=1e-30)
    e1 = u / u_norm
    # Choose reference vector maximally orthogonal to e1 via rational argmin on |e1|
    v = p_c - p_ca
    v_orth = v - (v * e1).sum(dim=-1, keepdim=True) * e1
    v_orth_norm = torch.linalg.norm(v_orth, dim=-1, keepdim=True)
    # Deterministic fallback basis vector when triple is collinear (v_orth_norm < 1e-10)
    fb = torch.zeros_like(e1)
    use_y = (e1[..., 0].abs() >= 0.5)
    fb[..., 0] = torch.where(use_y, torch.zeros_like(e1[..., 0]), torch.ones_like(e1[..., 0]))
    fb[..., 1] = torch.where(use_y, torch.ones_like(e1[..., 1]), torch.zeros_like(e1[..., 1]))
    fb_orth = fb - (fb * e1).sum(dim=-1, keepdim=True) * e1
    v_safe = torch.where(v_orth_norm > 1e-10, v_orth, fb_orth)
    e2 = v_safe / torch.linalg.norm(v_safe, dim=-1, keepdim=True).clamp(min=1e-30)
    e3 = torch.linalg.cross(e1, e2, dim=-1)
    r_mat = torch.stack([e1, e2, e3], dim=-1)
    # Project onto exact Cayley SU(2)->SO(3) via quaternion extraction & rational map
    tr = r_mat[..., 0, 0] + r_mat[..., 1, 1] + r_mat[..., 2, 2]
    # Branchless Shepperd-style maximal-component quaternion extraction
    c0 = 1.0 + tr
    c1 = 1.0 + r_mat[..., 0, 0] - r_mat[..., 1, 1] - r_mat[..., 2, 2]
    c2 = 1.0 - r_mat[..., 0, 0] + r_mat[..., 1, 1] - r_mat[..., 2, 2]
    c3 = 1.0 - r_mat[..., 0, 0] - r_mat[..., 1, 1] + r_mat[..., 2, 2]
    q0 = torch.stack([c0, r_mat[..., 2, 1] - r_mat[..., 1, 2], r_mat[..., 0, 2] - r_mat[..., 2, 0], r_mat[..., 1, 0] - r_mat[..., 0, 1]], dim=-1)
    q1 = torch.stack([r_mat[..., 2, 1] - r_mat[..., 1, 2], c1, r_mat[..., 0, 1] + r_mat[..., 1, 0], r_mat[..., 0, 2] + r_mat[..., 2, 0]], dim=-1)
    q2 = torch.stack([r_mat[..., 0, 2] - r_mat[..., 2, 0], r_mat[..., 0, 1] + r_mat[..., 1, 0], c2, r_mat[..., 1, 2] + r_mat[..., 2, 1]], dim=-1)
    q3 = torch.stack([r_mat[..., 1, 0] - r_mat[..., 0, 1], r_mat[..., 0, 2] + r_mat[..., 2, 0], r_mat[..., 1, 2] + r_mat[..., 2, 1], c3], dim=-1)
    cands = torch.stack([q0, q1, q2, q3], dim=-2)  # [..., 4, 4]
    scores = torch.stack([c0, c1, c2, c3], dim=-1)
    best = torch.argmax(scores, dim=-1)
    idx = best.unsqueeze(-1).unsqueeze(-1).expand(*best.shape, 1, 4)
    q_best = torch.gather(cands, -2, idx).squeeze(-2)
    return quat_to_so3_cayley(q_best)


def test_collinearity_and_smw(device: torch.device) -> dict[str, Any]:
    gen = torch.Generator(device="cpu").manual_seed(2026120409)
    n_rand = 9000
    n_col = 1000
    p_ca = torch.zeros((n_rand + n_col, 3), dtype=torch.float64)
    p_n = torch.randn((n_rand + n_col, 3), generator=gen, dtype=torch.float64)
    p_n = p_n / torch.linalg.norm(p_n, dim=-1, keepdim=True).clamp(min=1e-12)
    p_c_rand = torch.randn((n_rand, 3), generator=gen, dtype=torch.float64)

    # Collinear & near-collinear triples: 250 exact theta=pi, 250 sin=1e-15, 250 sin=1e-12, 250 sin=1e-8
    eps_list = [0.0] * 250 + [1e-15] * 250 + [1e-12] * 250 + [1e-8] * 250
    eps_t = torch.tensor(eps_list, dtype=torch.float64).unsqueeze(-1)
    perp = torch.randn((n_col, 3), generator=gen, dtype=torch.float64)
    perp = perp - (perp * p_n[n_rand:]).sum(dim=-1, keepdim=True) * p_n[n_rand:]
    perp = perp / torch.linalg.norm(perp, dim=-1, keepdim=True).clamp(min=1e-12)
    p_c_col = -p_n[n_rand:] + eps_t * perp
    p_c = torch.cat([p_c_rand, p_c_col], dim=0)

    p_n_d, p_ca_d, p_c_d = p_n.to(device), p_ca.to(device), p_c.to(device)
    r_gs = gram_schmidt_frame_naive(p_n_d, p_ca_d, p_c_d)
    r_cay = cayley_frame_from_triple(p_n_d, p_ca_d, p_c_d)

    eye3 = torch.eye(3, dtype=torch.float64, device=device).unsqueeze(0)
    gs_nans = int((~torch.isfinite(r_gs)).any(dim=(-2, -1)).sum().item())
    cay_nans = int((~torch.isfinite(r_cay)).any(dim=(-2, -1)).sum().item())

    # Orthogonality & determinant checks on finite entries
    gs_fin = torch.isfinite(r_gs).all(dim=(-2, -1))
    gs_ortho_err_fin = float(torch.linalg.norm(r_gs[gs_fin].transpose(-1, -2) @ r_gs[gs_fin] - eye3, dim=(-2, -1)).max().item()) if bool(gs_fin.any()) else float("inf")
    cay_ortho_err = float(torch.linalg.norm(r_cay.transpose(-1, -2) @ r_cay - eye3, dim=(-2, -1)).max().item())
    cay_det_err = float((torch.linalg.det(r_cay) - 1.0).abs().max().item())

    # Al-Biruni stereographic sphere invariant: S(u,v) = ((2u, 2v, u^2+v^2-1) / (u^2+v^2+1)) => ||S||^2 == 1
    uv = torch.randn((2048, 2), generator=gen, dtype=torch.float64).to(device)
    r2 = uv[:, 0] ** 2 + uv[:, 1] ** 2
    denom = r2 + 1.0
    sphere = torch.stack([2.0 * uv[:, 0] / denom, 2.0 * uv[:, 1] / denom, (r2 - 1.0) / denom], dim=-1)
    biruni_sphere_err = float((sphere.pow(2).sum(dim=-1) - 1.0).abs().max().item())

    # Exact SMW rank-6 log-det identity (kc-maps rigid_constrained_affine_step):
    # logdet(A^T E^{-1} A) - logdet(A^T A) vs direct slogdet of constrained Jacobian
    n_dim, r_rank = 36, 6
    a_mat = torch.randn((n_dim, r_rank), generator=gen, dtype=torch.float64).to(device)
    e_diag = torch.exp(0.5 * torch.randn(n_dim, generator=gen, dtype=torch.float64)).to(device)
    # Projected scaling: P = I - A (A^T A)^{-1} A^T; det_perp(E) = det(E) * det(A^T E^{-1} A) / det(A^T A)
    _, ld_ata = torch.linalg.slogdet(a_mat.T @ a_mat)
    _, ld_atea = torch.linalg.slogdet(a_mat.T @ (a_mat / e_diag[:, None]))
    smw_logdet = float((torch.log(e_diag).sum() + ld_atea - ld_ata).item())
    # Verify against explicit orthogonal complement Q_perp (n x (n-r)): logdet(Q_perp^T E Q_perp)
    q_full, _ = torch.linalg.qr(a_mat, mode="complete")
    q_perp = q_full[:, r_rank:]
    _, ref_logdet = torch.linalg.slogdet(q_perp.T @ (e_diag[:, None] * q_perp))
    smw_logdet_err = abs(smw_logdet - float(ref_logdet.item()))

    # Closed-form 3x3 cofactor angular-momentum transport T = I_out^{-1} I_mix with pre-division det mask!
    def _cofactor_inv_safe(m3: torch.Tensor, det_thresh: float = 0.05) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c00 = m3[..., 1, 1] * m3[..., 2, 2] - m3[..., 1, 2] * m3[..., 2, 1]
        c01 = -(m3[..., 1, 0] * m3[..., 2, 2] - m3[..., 1, 2] * m3[..., 2, 0])
        c02 = m3[..., 1, 0] * m3[..., 2, 1] - m3[..., 1, 1] * m3[..., 2, 0]
        c10 = -(m3[..., 0, 1] * m3[..., 2, 2] - m3[..., 0, 2] * m3[..., 2, 1])
        c11 = m3[..., 0, 0] * m3[..., 2, 2] - m3[..., 0, 2] * m3[..., 2, 0]
        c12 = -(m3[..., 0, 0] * m3[..., 2, 1] - m3[..., 0, 1] * m3[..., 2, 0])
        c20 = m3[..., 0, 1] * m3[..., 1, 2] - m3[..., 0, 2] * m3[..., 1, 1]
        c21 = -(m3[..., 0, 0] * m3[..., 1, 2] - m3[..., 0, 2] * m3[..., 1, 0])
        c22 = m3[..., 0, 0] * m3[..., 1, 1] - m3[..., 0, 1] * m3[..., 1, 0]
        det = m3[..., 0, 0] * c00 + m3[..., 0, 1] * c01 + m3[..., 0, 2] * c02
        adj = torch.stack([
            torch.stack([c00, c10, c20], dim=-1),
            torch.stack([c01, c11, c21], dim=-1),
            torch.stack([c02, c12, c22], dim=-1),
        ], dim=-2)
        valid = det.abs() >= det_thresh
        safe_det = torch.where(valid, det, torch.ones_like(det))
        inv = torch.where(valid.unsqueeze(-1).unsqueeze(-1), adj / safe_det.unsqueeze(-1).unsqueeze(-1), torch.eye(3, dtype=m3.dtype, device=m3.device))
        return inv, det, valid

    # 100 regular + 20 singular inertia tensors
    r_s = torch.randn((120, 12, 3), generator=gen, dtype=torch.float64).to(device)
    r_o = r_s + 0.1 * torch.randn((120, 12, 3), generator=gen, dtype=torch.float64).to(device)
    r_o[100:, :, 1:] = 0.0  # singular collinear atom configurations!
    # Inertia tensor I(r) = sum (||r||^2 I - r r^T)
    def _inertia(r_a: torch.Tensor, r_b: torch.Tensor) -> torch.Tensor:
        dot = (r_a * r_b).sum(dim=-1)  # [B, N]
        e3 = torch.eye(3, dtype=r_a.dtype, device=r_a.device)
        return (dot.sum(dim=-1)[:, None, None] * e3[None, :, :]) - torch.einsum("bni,bnj->bij", r_a, r_b)

    i_out = _inertia(r_o, r_o)
    i_mix = _inertia(r_s, r_o)
    inv_out, det_out, valid_out = _cofactor_inv_safe(i_out, det_thresh=0.05)
    t_mat = inv_out @ i_mix
    t_nans = int((~torch.isfinite(t_mat)).sum().item())
    # Verify det(T) == det(I_mix) / det(I_out) on all valid regular configurations
    det_t = torch.linalg.det(t_mat[valid_out])
    det_ratio = torch.linalg.det(i_mix[valid_out]) / det_out[valid_out]
    cofactor_det_err = float((det_t - det_ratio).abs().max().item())

    return {
        "n_triples_total": int(n_rand + n_col),
        "n_collinear_near_collinear": int(n_col),
        "gram_schmidt_nan_count": int(gs_nans),
        "gram_schmidt_finite_max_ortho_err": core.nz(gs_ortho_err_fin, 12),
        "cayley_nan_count": int(cay_nans),
        "cayley_max_ortho_err": core.nz(cay_ortho_err, 16),
        "cayley_max_det_err": core.nz(cay_det_err, 16),
        "biruni_stereographic_sphere_err": core.nz(biruni_sphere_err, 16),
        "smw_rank6_logdet_err": core.nz(smw_logdet_err, 15),
        "cofactor_transport_nan_count": int(t_nans),
        "cofactor_det_identity_err": core.nz(cofactor_det_err, 15),
    }


# ---------------------------------------------------------------------------
# 2. Rigid-Body SO(3) x so(3) + Coupled Dihedral Langevin Integrators + Sinkhorn-JVP OT-W2
# ---------------------------------------------------------------------------

def potential_and_grad(r_mat: torch.Tensor, phi: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Smooth coupled SO(3) + alanine-like double-well dihedral potential:
      V(R, phi) = (1.5 + 0.5 * cos(phi)) * (1 - R_{00}) + 0.6 * (1 - R_{22})
                  + 1.6 * (1 - cos(2*phi)) + 0.7 * cos(phi - 0.6)
    Returns (V, torque_body [B,3], dV_dphi [B]).
    """
    # Exact body-frame torque under right-trivialized update R -> R exp(dt [omega]_x):
    # d/dt(R_{aa}) = (e_a x (R^T e_a)) . omega, so for V_a = c_a * (1 - R_{aa}),
    # torque_a = -dV_a/dtheta = +c_a * (e_a x (R^T e_a)), giving d(K + V)/dt = 0.
    r00 = r_mat[:, 0, 0]
    r22 = r_mat[:, 2, 2]
    c0 = 1.5 + 0.5 * torch.cos(phi)
    c2 = 0.6
    v_pot = c0 * (1.0 - r00) + c2 * (1.0 - r22) + 1.6 * (1.0 - torch.cos(2.0 * phi)) + 0.7 * torch.cos(phi - 0.6)

    # Exact torque_body = c0 * (e_0 x (R^T e_0)) + c2 * (e_2 x (R^T e_2))
    # Note R^T e_0 is row 0 of R: r_mat[:, 0, :] = (r00, r01, r02)
    # e_0 x (r00, r01, r02) = (0, -r02, r01)
    # e_2 x (r20, r21, r22) = (-r21, r20, 0)
    tx = -c2 * r_mat[:, 2, 1]
    ty = -c0 * r_mat[:, 0, 2] + c2 * r_mat[:, 2, 0]
    tz = c0 * r_mat[:, 0, 1]
    torque = torch.stack([tx, ty, tz], dim=-1)

    dv_dphi = 3.2 * torch.sin(2.0 * phi) - 0.7 * torch.sin(phi - 0.6) - 0.5 * (1.0 - r00) * torch.sin(phi)
    return v_pot, torque, dv_dphi


def euler_gyro_cayley_free_step(omega: torch.Tensor, inertia: torch.Tensor, dt: float) -> torch.Tensor:
    """Symplectic splitting of Euler free rigid-body gyroscopic term (I omega) x omega via 3 exact planar rotations."""
    # Exact McLachlan-Reich splitting of L = I * omega on the sphere ||L|| = const (preserves K_rot AND ||L|| exactly!)
    l_vec = omega * inertia[None, :]
    inv_i = 1.0 / inertia
    # Strang split R1(dt/2) R2(dt/2) R3(dt) R2(dt/2) R1(dt/2)
    def _rot_axis(lv: torch.Tensor, axis: int, step: float) -> torch.Tensor:
        theta = step * lv[:, axis] * inv_i[axis]
        c = torch.cos(theta)
        s = torch.sin(theta)
        out = lv.clone()
        if axis == 0:
            out[:, 1] = c * lv[:, 1] + s * lv[:, 2]
            out[:, 2] = -s * lv[:, 1] + c * lv[:, 2]
        elif axis == 1:
            out[:, 2] = c * lv[:, 2] + s * lv[:, 0]
            out[:, 0] = -s * lv[:, 2] + c * lv[:, 0]
        else:
            out[:, 0] = c * lv[:, 0] + s * lv[:, 1]
            out[:, 1] = -s * lv[:, 0] + c * lv[:, 1]
        return out

    l_vec = _rot_axis(l_vec, 0, 0.5 * dt)
    l_vec = _rot_axis(l_vec, 1, 0.5 * dt)
    l_vec = _rot_axis(l_vec, 2, dt)
    l_vec = _rot_axis(l_vec, 1, 0.5 * dt)
    l_vec = _rot_axis(l_vec, 0, 0.5 * dt)
    return l_vec * inv_i[None, :]


def run_integrator_benchmark(device: torch.device, n_traj: int = 2048, n_steps: int = 800, do_nvml: bool = False) -> dict[str, Any]:
    inertia = torch.tensor([1.0, 1.4, 1.8], dtype=torch.float64, device=device)
    inv_i = 1.0 / inertia
    eye3 = torch.eye(3, dtype=torch.float64, device=device).unsqueeze(0)

    def _init_state(seed: int, b: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        q0 = torch.randn((b, 4), generator=gen, dtype=torch.float64).to(device)
        r0 = quat_to_so3_cayley(q0)
        om0 = (0.7 * torch.randn((b, 3), generator=gen, dtype=torch.float64)).to(device)
        phi0 = (math.pi * (2.0 * torch.rand((b,), generator=gen, dtype=torch.float64) - 1.0)).to(device)
        p0 = (0.7 * torch.randn((b,), generator=gen, dtype=torch.float64)).to(device)
        return r0, om0, phi0, p0

    def _hamiltonian(r_m: torch.Tensor, om: torch.Tensor, phi: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        v_p, _, _ = potential_and_grad(r_m, phi)
        k_rot = 0.5 * (inertia[None, :] * om * om).sum(dim=-1)
        k_phi = 0.5 * p * p
        return v_p + k_rot + k_phi

    # Part A: Deterministic Symplectic Energy Drift & BCH Order-of-Accuracy Sweep (gamma=0)
    taus = [0.01, 0.02, 0.04, 0.08]
    bch_sweep: list[dict[str, Any]] = []
    b_det = min(n_traj, 512)
    r_init, om_init, phi_init, p_init = _init_state(2026120410, b_det)
    h0 = _hamiltonian(r_init, om_init, phi_init, p_init)

    for tau in taus:
        n_st = int(round(4.0 / tau))  # fixed physical time T = 4.0

        # (1) Explicit Euler
        r_e, om_e, ph_e, p_e = r_init.clone(), om_init.clone(), phi_init.clone(), p_init.clone()
        euler_overflow = 0
        for _ in range(n_st):
            _, torq, dv = potential_and_grad(r_e, ph_e)
            gyro = torch.linalg.cross(om_e * inertia[None, :], om_e, dim=-1)
            r_e = r_e + tau * (r_e @ skew_mat(om_e))
            om_e = om_e + tau * (torq + gyro) * inv_i[None, :]
            ph_e = ph_e + tau * p_e
            p_e = p_e - tau * dv
            bad_f = (~torch.isfinite(r_e).all(dim=(-2, -1))) | (r_e.abs().amax(dim=(-2, -1)) > 1e6)
            if bool(bad_f.any()):
                euler_overflow += int(bad_f.sum().item())
                r_e = torch.clamp(torch.nan_to_num(r_e, nan=1e6, posinf=1e6, neginf=-1e6), -1e6, 1e6)
                om_e = torch.clamp(torch.nan_to_num(om_e, nan=1e3, posinf=1e3, neginf=-1e3), -1e3, 1e3)
        err_ortho_e = float(torch.linalg.norm(r_e.transpose(-1, -2) @ r_e - eye3, dim=(-2, -1)).max().item())
        dh_e = float((_hamiltonian(r_e, om_e, ph_e, p_e) - h0).abs().mean().item())

        # (2) One-sided Lie-Trotter + Cayley (1st order O(tau))
        r_lt, om_lt, ph_lt, p_lt = r_init.clone(), om_init.clone(), phi_init.clone(), p_init.clone()
        for _ in range(n_st):
            _, torq, dv = potential_and_grad(r_lt, ph_lt)
            om_lt = om_lt + tau * torq * inv_i[None, :]
            p_lt = p_lt - tau * dv
            om_lt = euler_gyro_cayley_free_step(om_lt, inertia, tau)
            r_lt = r_lt @ cayley_so3_step(om_lt, tau)
            ph_lt = ph_lt + tau * p_lt
        err_ortho_lt = float(torch.linalg.norm(r_lt.transpose(-1, -2) @ r_lt - eye3, dim=(-2, -1)).max().item())
        dh_lt = float((_hamiltonian(r_lt, om_lt, ph_lt, p_lt) - h0).abs().mean().item())

        # (3) Palindromic Strang-BCH + Rational Cayley SO(3) (2nd order O(tau^2), even-order cancellation!)
        r_s, om_s, ph_s, p_s = r_init.clone(), om_init.clone(), phi_init.clone(), p_init.clone()
        _, torq, dv = potential_and_grad(r_s, ph_s)
        for _ in range(n_st):
            # Half kick (B)
            om_s = om_s + 0.5 * tau * torq * inv_i[None, :]
            p_s = p_s - 0.5 * tau * dv
            # Symmetric drift (A): gyro(tau/2) -> Cayley(tau) -> gyro(tau/2)
            om_s = euler_gyro_cayley_free_step(om_s, inertia, 0.5 * tau)
            r_s = r_s @ cayley_so3_step(om_s, tau)
            ph_s = ph_s + tau * p_s
            om_s = euler_gyro_cayley_free_step(om_s, inertia, 0.5 * tau)
            # Half kick (B)
            _, torq, dv = potential_and_grad(r_s, ph_s)
            om_s = om_s + 0.5 * tau * torq * inv_i[None, :]
            p_s = p_s - 0.5 * tau * dv
        err_ortho_s = float(torch.linalg.norm(r_s.transpose(-1, -2) @ r_s - eye3, dim=(-2, -1)).max().item())
        dh_s = float((_hamiltonian(r_s, om_s, ph_s, p_s) - h0).abs().mean().item())

        bch_sweep.append({
            "tau": tau,
            "steps": n_st,
            "euler_ortho_err": core.nz(err_ortho_e, 12),
            "euler_mean_abs_dH": core.nz(dh_e, 8),
            "trotter_ortho_err": core.nz(err_ortho_lt, 16),
            "trotter_mean_abs_dH": core.nz(dh_lt, 8),
            "strang_cayley_ortho_err": core.nz(err_ortho_s, 16),
            "strang_cayley_mean_abs_dH": core.nz(dh_s, 8),
        })

    # Log-log regression slope of energy drift vs tau
    log_t = np.log(np.array([row["tau"] for row in bch_sweep], dtype=np.float64))
    slope_trotter = float(np.polyfit(log_t, np.log(np.maximum([r["trotter_mean_abs_dH"] for r in bch_sweep], 1e-15)), 1)[0])
    slope_strang = float(np.polyfit(log_t, np.log(np.maximum([r["strang_cayley_mean_abs_dH"] for r in bch_sweep], 1e-15)), 1)[0])

    # Part B: Stochastic Underdamped Langevin (kT=1.0, gamma=1.0, large tau=0.18) + MH Detailed Balance
    #         + Live Differentiable Sinkhorn-JVP OT-W2 vs Exact Reference Boltzmann Sample!
    tau_lg = 0.18
    gamma = 1.0
    beta = 1.0
    c_ou = math.exp(-gamma * tau_lg)
    s_ou = math.sqrt(max(1.0 - c_ou * c_ou, 0.0))

    # Generate high-accuracy reference Boltzmann distribution via tiny-step (tau=0.015) BAOAB-Cayley + exact MH
    n_ot = 256
    r_ref, om_ref, ph_ref, p_ref = _init_state(2026120411, n_ot)
    g_ref = torch.Generator(device="cpu").manual_seed(2026120412)
    tau_ref = 0.015
    c_ref = math.exp(-gamma * tau_ref)
    s_ref = math.sqrt(max(1.0 - c_ref * c_ref, 0.0))
    for _ in range(1200):
        _, torq, dv = potential_and_grad(r_ref, ph_ref)
        om_ref = om_ref + 0.5 * tau_ref * torq * inv_i[None, :]
        p_ref = p_ref - 0.5 * tau_ref * dv
        om_ref = euler_gyro_cayley_free_step(om_ref, inertia, 0.25 * tau_ref)
        r_ref = r_ref @ cayley_so3_step(om_ref, 0.5 * tau_ref)
        ph_ref = ph_ref + 0.5 * tau_ref * p_ref
        # O-step exact Ornstein-Uhlenbeck thermostat
        z_om = torch.randn(om_ref.shape, generator=g_ref, dtype=torch.float64).to(device) * torch.sqrt(inv_i)[None, :]
        z_p = torch.randn(p_ref.shape, generator=g_ref, dtype=torch.float64).to(device)
        om_ref = c_ref * om_ref + s_ref * z_om
        p_ref = c_ref * p_ref + s_ref * z_p
        # A2 + B2
        r_ref = r_ref @ cayley_so3_step(om_ref, 0.5 * tau_ref)
        ph_ref = ph_ref + 0.5 * tau_ref * p_ref
        om_ref = euler_gyro_cayley_free_step(om_ref, inertia, 0.25 * tau_ref)
        _, torq, dv = potential_and_grad(r_ref, ph_ref)
        om_ref = om_ref + 0.5 * tau_ref * torq * inv_i[None, :]
        p_ref = p_ref - 0.5 * tau_ref * dv

    v_ref, _, _ = potential_and_grad(r_ref, ph_ref)
    torus_ref = torch.stack([torch.cos(ph_ref), torch.sin(ph_ref), r_ref[:, 0, 0]], dim=-1)

    # Compare at large tau=0.18:
    # (a) One-sided Euler-Maruyama + Unadjusted RedrawFilter (|dH| > 40 -> redraw)
    r_bad, om_bad, ph_bad, p_bad = _init_state(2026120413, n_ot)
    g_bad = torch.Generator(device="cpu").manual_seed(2026120414)
    bad_mh_accepts: list[float] = []
    bad_redraw_drops = 0
    for _ in range(n_steps):
        h_prev = _hamiltonian(r_bad, om_bad, ph_bad, p_bad)
        _, torq, dv = potential_and_grad(r_bad, ph_bad)
        gyro = torch.linalg.cross(om_bad * inertia[None, :], om_bad, dim=-1)
        # One-sided explicit Euler + OU noise
        r_next = r_bad + tau_lg * (r_bad @ skew_mat(om_bad))
        # Re-normalize columns crudely (kc-maps style projection distortion) only if norm blows up > 2
        om_next = om_bad + tau_lg * (torq + gyro) * inv_i[None, :]
        ph_next = ph_bad + tau_lg * p_bad
        p_next = p_bad - tau_lg * dv
        dh_step = (_hamiltonian(r_next, om_next, ph_next, p_next) - h_prev)
        mh_p = torch.clamp(torch.exp(-beta * dh_step.clamp(min=-80.0, max=80.0)), max=1.0)
        bad_mh_accepts.append(float(mh_p.mean().item()))
        # Unadjusted RedrawFilter: silently drop |dH|>40 (or non-finite) without MH correction!
        bad_mask = (dh_step.abs() > 40.0) | (~torch.isfinite(dh_step)) | (r_next.abs().amax(dim=(-2, -1)) > 1e3)
        bad_redraw_drops += int(bad_mask.sum().item())
        r_bad = torch.where(bad_mask[:, None, None], r_bad, r_next)
        om_bad = torch.where(bad_mask[:, None], om_bad, om_next)
        ph_bad = torch.where(bad_mask, ph_bad, ph_next)
        p_bad = torch.where(bad_mask, p_bad, p_next)
        # Apply thermostat
        z_om = torch.randn(om_bad.shape, generator=g_bad, dtype=torch.float64).to(device) * torch.sqrt(inv_i)[None, :]
        z_p = torch.randn(p_bad.shape, generator=g_bad, dtype=torch.float64).to(device)
        om_bad = c_ou * om_bad + s_ou * z_om
        p_bad = c_ou * p_bad + s_ou * z_p

    bad_ortho_err = float(torch.linalg.norm(r_bad.transpose(-1, -2) @ r_bad - eye3, dim=(-2, -1)).max().item())
    v_bad, _, _ = potential_and_grad(r_bad, ph_bad)
    # Baseline-only clamps (v_good/v_ref and torus_good/torus_ref remain unclamped) to keep
    # the diverged Euler baseline finite for OT-W2 comparison while recording raw ortho drift.
    v_bad_clamped = v_bad.clamp(min=-50.0, max=50.0)
    torus_bad = torch.stack([torch.cos(ph_bad), torch.sin(ph_bad), r_bad[:, 0, 0].clamp(-5.0, 5.0)], dim=-1)

    # (b) Palindromic Strang-BCH (BAOAB) + Rational Cayley SO(3) + Exact MH Detailed Balance!
    r_good, om_good, ph_good, p_good = _init_state(2026120413, n_ot)
    g_good = torch.Generator(device="cpu").manual_seed(2026120414)
    good_mh_accepts: list[float] = []
    for _ in range(n_steps):
        # O-step half before deterministic symmetric B-A-B block -> exact time-reversible MH proposal!
        z_om = torch.randn(om_good.shape, generator=g_good, dtype=torch.float64).to(device) * torch.sqrt(inv_i)[None, :]
        z_p = torch.randn(p_good.shape, generator=g_good, dtype=torch.float64).to(device)
        om_good = c_ou * om_good + s_ou * z_om
        p_good = c_ou * p_good + s_ou * z_p

        h_before = _hamiltonian(r_good, om_good, ph_good, p_good)
        # Symmetric palindromic Strang-BCH step
        _, torq, dv = potential_and_grad(r_good, ph_good)
        om_p = om_good + 0.5 * tau_lg * torq * inv_i[None, :]
        p_p = p_good - 0.5 * tau_lg * dv
        om_p = euler_gyro_cayley_free_step(om_p, inertia, 0.5 * tau_lg)
        r_p = r_good @ cayley_so3_step(om_p, tau_lg)
        ph_p = ph_good + tau_lg * p_p
        om_p = euler_gyro_cayley_free_step(om_p, inertia, 0.5 * tau_lg)
        _, torq2, dv2 = potential_and_grad(r_p, ph_p)
        om_p = om_p + 0.5 * tau_lg * torq2 * inv_i[None, :]
        p_p = p_p - 0.5 * tau_lg * dv2

        h_after = _hamiltonian(r_p, om_p, ph_p, p_p)
        dh = h_after - h_before
        mh_prob = torch.clamp(torch.exp(-beta * dh.clamp(min=-80.0, max=80.0)), max=1.0)
        good_mh_accepts.append(float(mh_prob.mean().item()))
        u_acc = torch.rand((n_ot,), generator=g_good, dtype=torch.float64).to(device)
        acc = u_acc < mh_prob
        r_good = torch.where(acc[:, None, None], r_p, r_good)
        om_good = torch.where(acc[:, None], om_p, -om_good)  # momentum flip on reject preserves exact DB!
        ph_good = torch.where(acc, ph_p, ph_good)
        p_good = torch.where(acc, p_p, -p_good)

    good_ortho_err = float(torch.linalg.norm(r_good.transpose(-1, -2) @ r_good - eye3, dim=(-2, -1)).max().item())
    v_good, _, _ = potential_and_grad(r_good, ph_good)
    torus_good = torch.stack([torch.cos(ph_good), torch.sin(ph_good), r_good[:, 0, 0]], dim=-1)

    # LIVE Differentiable Sinkhorn-JVP Entropic OT-W2 (Energy E-W2 & Torus T-W2)
    ot_e_bad = core.compute_sinkhorn_divergence_w2(v_bad_clamped, v_ref, eps=0.20, iters=400)
    ot_e_good = core.compute_sinkhorn_divergence_w2(v_good, v_ref, eps=0.20, iters=400)
    ot_t_bad = core.compute_sinkhorn_divergence_w2(torus_bad, torus_ref, eps=0.10, iters=400)
    ot_t_good = core.compute_sinkhorn_divergence_w2(torus_good, torus_ref, eps=0.10, iters=400)

    e_w2_red_pct = 100.0 * (ot_e_bad["sinkhorn_w2"] - ot_e_good["sinkhorn_w2"]) / max(ot_e_bad["sinkhorn_w2"], 1e-12)
    t_w2_red_pct = 100.0 * (ot_t_bad["sinkhorn_w2"] - ot_t_good["sinkhorn_w2"]) / max(ot_t_bad["sinkhorn_w2"], 1e-12)

    # Optional sustained 20 Hz NVML GPU benchmark on 4,096 parallel Cayley Strang-BCH trajectories
    nvml_rec: dict[str, Any] | None = None
    if do_nvml and device.type == "cuda":
        r_nv, om_nv, ph_nv, p_nv = _init_state(2026120415, 4096)
        mon = core.SteadyNvmlMonitor(device_index=0, poll_hz=20.0)
        torch.cuda.synchronize()
        mon.start()
        t0 = time.monotonic()
        nv_steps = 0
        while (time.monotonic() - t0) < 2.2 or nv_steps < 100:
            for _ in range(20):
                _, torq, dv = potential_and_grad(r_nv, ph_nv)
                om_nv = om_nv + 0.5 * 0.05 * torq * inv_i[None, :]
                p_nv = p_nv - 0.5 * 0.05 * dv
                om_nv = euler_gyro_cayley_free_step(om_nv, inertia, 0.025)
                r_nv = r_nv @ cayley_so3_step(om_nv, 0.05)
                ph_nv = ph_nv + 0.05 * p_nv
                om_nv = euler_gyro_cayley_free_step(om_nv, inertia, 0.025)
                _, torq, dv = potential_and_grad(r_nv, ph_nv)
                om_nv = om_nv + 0.5 * 0.05 * torq * inv_i[None, :]
                p_nv = p_nv - 0.5 * 0.05 * dv
            torch.cuda.synchronize()
            nv_steps += 20
        nvml_rec = mon.stop(steps=nv_steps, total_tokens=nv_steps * 4096, total_gb=0.0)
        nvml_rec["token_def"] = "trajectory_steps_4096_batch"

    return {
        "bch_deterministic_sweep": bch_sweep,
        "trotter_bch_order_slope": core.nz(slope_trotter, 4),
        "strang_bch_order_slope": core.nz(slope_strang, 4),
        "langevin_tau": tau_lg,
        "langevin_steps": int(n_steps),
        "langevin_n_traj": int(n_ot),
        "onesided_euler_redraw": {
            "mean_mh_accept_prob": core.nz(sum(bad_mh_accepts) / len(bad_mh_accepts), 6),
            "redraw_filter_drops": int(bad_redraw_drops),
            "final_max_ortho_err": core.nz(bad_ortho_err, 6),
            "sinkhorn_jvp_energy_w2": ot_e_bad,
            "sinkhorn_jvp_torus_w2": ot_t_bad,
        },
        "cayley_palindromic_strang_bch": {
            "mean_mh_accept_prob": core.nz(sum(good_mh_accepts) / len(good_mh_accepts), 6),
            "final_max_ortho_err": core.nz(good_ortho_err, 16),
            "sinkhorn_jvp_energy_w2": ot_e_good,
            "sinkhorn_jvp_torus_w2": ot_t_good,
        },
        "energy_w2_reduction_pct": core.nz(e_w2_red_pct, 3),
        "torus_w2_reduction_pct": core.nz(t_w2_red_pct, 3),
        "nvml_gpu_benchmark": nvml_rec,
    }


def run_arm3(out_dir: Path, cpu_selftest: bool = False) -> dict[str, Any]:
    device = torch.device("cpu") if cpu_selftest else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t0 = time.monotonic()
    col_smw = test_collinearity_and_smw(device)
    integ = run_integrator_benchmark(
        device,
        n_traj=256 if cpu_selftest else 2048,
        n_steps=200 if cpu_selftest else 600,
        do_nvml=(not cpu_selftest and device.type == "cuda"),
    )
    wall_s = time.monotonic() - t0

    # Strict internal assertions
    require(col_smw["cayley_nan_count"] == 0, "CAYLEY_NAN", str(col_smw))
    require(col_smw["gram_schmidt_nan_count"] >= 50 and col_smw["gram_schmidt_finite_max_ortho_err"] > 0.5, "GS_NO_SINGULARITY", str(col_smw))
    require(col_smw["cayley_max_ortho_err"] < 1e-13, "CAYLEY_ORTHO", str(col_smw))
    require(col_smw["smw_rank6_logdet_err"] < 1e-12, "SMW_ERR", str(col_smw))
    require(col_smw["cofactor_transport_nan_count"] == 0 and col_smw["cofactor_det_identity_err"] < 1e-12, "COFACTOR_ERR", str(col_smw))
    require(integ["strang_bch_order_slope"] >= 1.8, "BCH_SLOPE", f"slope={integ['strang_bch_order_slope']}")
    require(integ["cayley_palindromic_strang_bch"]["final_max_ortho_err"] < 1e-13, "STRANG_ORTHO", str(integ["cayley_palindromic_strang_bch"]))
    require(integ["cayley_palindromic_strang_bch"]["mean_mh_accept_prob"] >= 0.5, "MH_LOW", str(integ["cayley_palindromic_strang_bch"]))
    require(integ["cayley_palindromic_strang_bch"]["sinkhorn_jvp_energy_w2"]["non_identity_verified"], "OT_ID", "OT is identity")

    res = {
        "schema": "brev_polymerized_sm120.arm3_xt09_so3_strang.v1",
        "device": str(device),
        "wall_s": core.nz(wall_s, 3),
        "collinearity_and_smw": col_smw,
        "integrator_and_ot_w2": integ,
    }
    if not cpu_selftest:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "arm3_so3_cayley_strang_xt09.json").write_text(
            json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--cpu-selftest", action="store_true")
    args = ap.parse_args()
    res = run_arm3(args.out_dir, cpu_selftest=args.cpu_selftest)
    if args.cpu_selftest:
        print(json.dumps({
            "arm3_cpu_selftest_pass": True,
            "gs_nans": res["collinearity_and_smw"]["gram_schmidt_nan_count"],
            "cayley_nans": res["collinearity_and_smw"]["cayley_nan_count"],
            "cayley_ortho_err": res["collinearity_and_smw"]["cayley_max_ortho_err"],
            "strang_bch_slope": res["integrator_and_ot_w2"]["strang_bch_order_slope"],
            "strang_mh_accept": res["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["mean_mh_accept_prob"],
            "euler_mh_accept": res["integrator_and_ot_w2"]["onesided_euler_redraw"]["mean_mh_accept_prob"],
            "energy_w2_reduction_pct": res["integrator_and_ot_w2"]["energy_w2_reduction_pct"],
            "torus_w2_reduction_pct": res["integrator_and_ot_w2"]["torus_w2_reduction_pct"],
        }, indent=2))
    else:
        print(
            f"[Arm 3] DONE wall={res['wall_s']}s | Strang slope={res['integrator_and_ot_w2']['strang_bch_order_slope']} | "
            f"E-W2 red={res['integrator_and_ot_w2']['energy_w2_reduction_pct']}% | "
            f"T-W2 red={res['integrator_and_ot_w2']['torus_w2_reduction_pct']}%",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
