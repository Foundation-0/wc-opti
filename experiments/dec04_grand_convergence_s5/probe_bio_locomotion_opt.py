#!/usr/bin/env python3
"""EXP-BIO-LOCOMOTION-OPT: Evolutionary Geometric Locomotion -> Exact Optimization Probe.

Strict CPU-only, deterministic FP64 NumPy benchmark (zero GPU, zero bare asserts,
passes `python3 -W error -I -B`, `-I -O -B`, and `-I -O -B -W error`).

Part 0 — Exact Mechanical & Differential-Geometric Invariant Self-Tests (Machine Precision):
  T1. Purcell Scallop Theorem: 1-DOF reciprocal loop == 0 holonomy under nonlinear time-warping
      (both Abelian area holonomy and exact Rodrigues SO(3) Wilczek-Shapere connection, plus
      explicit O(ds^3) Cayley time-warp defect disclosure) vs. 2-DOF non-reciprocal holonomy.
  T2. Snake Sub-Riemannian Anisotropic Friction Propulsion Inequality:
      exact isotropic null (mu_perp == mu_par => v_x == 0) and exact AM-GM optimum
      tan(theta*) = sqrt(mu_par/mu_perp), peak v_x/u = (mu_perp - mu_par)/(2*sqrt(mu_par*mu_perp)).
  T3. Bayt al-Hikma Protocol-16 Al-Tusi Couple Holonomic Obstruction:
      exact rectilinear y(t)==0 with zero cycle drift vs. anisotropic friction rectification.
  T4. Cheetah Active Inertial SO(d) Rank-2 Cayley Counter-Torque Norm Preservation.
  T5. Strict O(d) Coordinate-Free Equivariance Check:
      Op A, Op B, Op C, and NormMom_Null are O(d)-equivariant (<1e-11), whereas
      coordinate-wise AdamW breaks O(d) invariance (>1.0 trajectory divergence).

Part 1 — Gradient-Call-Matched 5-Seed Empirical Falsification Benchmark:
  Baselines (dense fair LR grid tuned strictly on held-out cal_seeds 100, 101; evaluated on seeds 0..4,
  PLUS full-grid Oracle-LR fairness audit on test seeds 0..4 for all 4 baselines):
    - SGD+Mom       (classical Polyak momentum, beta=0.9)
    - Nesterov      (Nesterov accelerated gradient, beta=0.9)
    - AdamW         (beta1=0.9, beta2=0.999, eps=1e-8, fair LR x WD grid {0.0, 1e-3})
    - NormMom_Null  (coordinate-free scalar RMS-normalized momentum null control, beta=0.9)
  Locomotion Geometric Operators (STRICTLY held-out calibrated LR — zero test-seed peeking):
    - OpA_Snake_SubRiem          (physical anisotropic friction ODE mu_perp >> mu_par + wave-to-thrust)
    - OpB_Purcell_Gauge          (2-step non-reciprocal Cayley gauge commutator loop [A,B]!=0)
    - OpB_Null_Scallop           (matched 2-eval 1-DOF reciprocal scallop null control)
    - OpC_Strouhal_Spiral_Cheetah (St=tan(psi) in [0.2,0.4] thermostat + Falcon bearing morph + Cheetah SO(d) tail)

  Landscapes (all strictly gradient-eval-matched):
    - L1_Rosenbrock_Rot_K1e4   : Haar-rotated d=16 coupled Rosenbrock valley (exact kappa=10,008, 2000 evals)
    - L2_Noisy_Saddle_Plateau  : Haar-rotated d=16 non-convex quartic-saddle/steep-wall (kappa=10^4) + grad noise (2000 evals)
    - L3A_Sharp_Corner_Shift   : Haar-rotated d=16 ill-conditioned bowl (kappa=500) w/ 4 sharp ~117 deg corner shifts (2000 evals)
    - L3B_MiniMLP_Spiral       : 3-layer 626-param tanh Mini-MLP on noisy 2-spiral classification (800 mini-batch evals)
    - L1_Diag_AxisAligned      : Unrotated axis-aligned Rosenbrock diagnostic (isolating AdamW coordinate-axis advantage)

Honest Kill Gate:
  PASS      iff operator strictly beats BOTH tuned AdamW AND tuned Nesterov on >=4/5 seeds
            AND beats BOTH baselines' Oracle-LR test means (zero mistuned-baseline artifacts!).
  PARTIAL   iff operator beats AdamW OR Nesterov on >=4/5 seeds, or wins on 3/5 seeds.
  FALSIFIED otherwise (zero sugarcoating).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

# Enforce strict CPU-only & deterministic single-threaded BLAS before importing NumPy.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np


# ---------------------------------------------------------------------------
# Strict runtime guard (zero bare asserts; safe under python3 -O)
# ---------------------------------------------------------------------------

def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"REQUIRE_FAILED: {msg}")


# ---------------------------------------------------------------------------
# Deterministic Haar Orthogonal Matrix & Exact Rank-2 Cayley SO(d) Rotation
# ---------------------------------------------------------------------------

def haar_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample exact Haar-uniform orthogonal matrix Q in O(dim) via QR sign-fix."""
    mat = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(mat)
    diag = np.diag(r)
    signs = np.where(diag >= 0.0, 1.0, -1.0)
    q = q * signs[None, :]
    err = float(np.linalg.norm(q.T @ q - np.eye(dim), ord="fro"))
    require(err < 1e-12, f"Haar Q orthogonality failed: {err}")
    return q


def rank2_cayley_rotate(v: np.ndarray, e1: np.ndarray, e2: np.ndarray, angle: float) -> np.ndarray:
    """Exact O(d) rank-2 Cayley SO(d) rotation in span(e1, e2) by `angle`.

    Algebraically identical to R(t) = (I - (t/2) S)^{-1} (I + (t/2) S) with skew
    generator S = e2 e1^T - e1 e2^T and t = 2 * tan(angle / 2), preserving ||v||_2 identically.
    """
    v1 = float(np.dot(v, e1))
    v2 = float(np.dot(v, e2))
    c = math.cos(angle)
    s = math.sin(angle)
    new_v1 = c * v1 - s * v2
    new_v2 = s * v1 + c * v2
    return v + (new_v1 - v1) * e1 + (new_v2 - v2) * e2


# ---------------------------------------------------------------------------
# Part 0: Exact Mechanical & Differential-Geometric Invariant Self-Tests
# ---------------------------------------------------------------------------

def run_exact_invariant_tests() -> dict[str, Any]:
    results: dict[str, Any] = {}

    # T1: Purcell Scallop Theorem (Abelian area holonomy + Non-Abelian SO(3) Wilczek-Shapere)
    n_steps = 4096
    ts = np.linspace(0.0, 2.0 * math.pi, n_steps + 1)
    # Nonlinear time-warping phi(t) = t + 0.4 * sin(t) (asymmetric stroke speeds, still 1-DOF reciprocal)
    phi = ts + 0.4 * np.sin(ts)
    amp = 0.35

    # (a) 1-DOF Reciprocal loop: s1 = amp * sin(phi), s2 = 0
    s1_rec = amp * np.sin(phi)
    s2_rec = np.zeros_like(phi)
    ds1_rec = np.diff(s1_rec)
    ds2_rec = np.diff(s2_rec)
    s1_mid_rec = 0.5 * (s1_rec[:-1] + s1_rec[1:])
    s2_mid_rec = 0.5 * (s2_rec[:-1] + s2_rec[1:])
    abelian_rec_disp = float(np.sum(-s2_mid_rec * ds1_rec + s1_mid_rec * ds2_rec))

    lx = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    ly = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])

    def exp_so3(skew: np.ndarray) -> np.ndarray:
        """Exact Rodrigues exponential map so(3) -> SO(3) (reparameterization-invariant on 1-DOF)."""
        wx, wy, wz = skew[2, 1], skew[0, 2], skew[1, 0]
        theta = math.sqrt(wx * wx + wy * wy + wz * wz)
        if theta < 1e-15:
            return np.eye(3) + skew + 0.5 * (skew @ skew)
        return (
            np.eye(3)
            + (math.sin(theta) / theta) * skew
            + ((1.0 - math.cos(theta)) / (theta * theta)) * (skew @ skew)
        )

    def cayley_so3(skew: np.ndarray) -> np.ndarray:
        eye3 = np.eye(3)
        return np.linalg.solve(eye3 - 0.5 * skew, eye3 + 0.5 * skew)

    r_rec_exp = np.eye(3)
    r_rec_cay = np.eye(3)
    for k in range(n_steps):
        gen = ds1_rec[k] * lx + ds2_rec[k] * ly
        r_rec_exp = exp_so3(gen) @ r_rec_exp
        r_rec_cay = cayley_so3(gen) @ r_rec_cay
    nonabelian_rec_err = float(np.linalg.norm(r_rec_exp - np.eye(3), ord="fro"))
    nonabelian_rec_cayley_o3_defect = float(np.linalg.norm(r_rec_cay - np.eye(3), ord="fro"))

    # (b) 2-DOF Non-reciprocal circular loop: s1 = amp * cos(phi), s2 = amp * sin(phi)
    s1_nr = amp * np.cos(phi)
    s2_nr = amp * np.sin(phi)
    ds1_nr = np.diff(s1_nr)
    ds2_nr = np.diff(s2_nr)
    s1_mid_nr = 0.5 * (s1_nr[:-1] + s1_nr[1:])
    s2_mid_nr = 0.5 * (s2_nr[:-1] + s2_nr[1:])
    abelian_nr_disp = float(np.sum(-s2_mid_nr * ds1_nr + s1_mid_nr * ds2_nr))
    abelian_exact = 2.0 * math.pi * (amp ** 2)
    abelian_rel_err = abs(abelian_nr_disp - abelian_exact) / abelian_exact
    abelian_nr_rev = float(np.sum(-s2_mid_nr[::-1] * (-ds1_nr[::-1]) + s1_mid_nr[::-1] * (-ds2_nr[::-1])))

    r_nr = np.eye(3)
    for k in range(n_steps):
        gen = ds1_nr[k] * lx + ds2_nr[k] * ly
        r_nr = cayley_so3(gen) @ r_nr
    nonabelian_nr_holonomy = float(np.linalg.norm(r_nr - np.eye(3), ord="fro"))
    nonabelian_orth_err = float(np.linalg.norm(r_nr.T @ r_nr - np.eye(3), ord="fro"))

    require(abs(abelian_rec_disp) < 1e-14, f"Scallop Abelian null failed: {abelian_rec_disp}")
    require(nonabelian_rec_err < 1e-13, f"Scallop SO(3) exact-exp null failed: {nonabelian_rec_err}")
    require(nonabelian_rec_cayley_o3_defect < 1e-6, f"Cayley O(ds^3) defect unexpected: {nonabelian_rec_cayley_o3_defect}")
    require(abelian_rel_err < 1e-5, f"Non-reciprocal area holonomy failed: {abelian_rel_err}")
    require(abs(abelian_nr_disp + abelian_nr_rev) < 1e-14, "Orientation reversal failed")
    require(nonabelian_nr_holonomy > 0.3, f"Non-Abelian SO(3) holonomy too small: {nonabelian_nr_holonomy}")
    require(nonabelian_orth_err < 1e-13, f"SO(3) Cayley orthogonality failed: {nonabelian_orth_err}")

    results["T1_purcell_scallop_holonomy"] = {
        "abelian_1dof_reciprocal_disp": abelian_rec_disp,
        "nonabelian_so3_1dof_exp_err": nonabelian_rec_err,
        "nonabelian_so3_1dof_cayley_timewarp_o3_defect": nonabelian_rec_cayley_o3_defect,
        "abelian_2dof_nonreciprocal_disp": abelian_nr_disp,
        "abelian_2dof_exact_2pi_a2": abelian_exact,
        "abelian_rel_err": abelian_rel_err,
        "orientation_reversal_sum": abelian_nr_disp + abelian_nr_rev,
        "nonabelian_so3_2dof_holonomy_frob": nonabelian_nr_holonomy,
        "nonabelian_so3_orth_err": nonabelian_orth_err,
        "status": "PASS",
    }

    # T2: Snake Sub-Riemannian Anisotropic Friction Propulsion Inequality
    mu_par = 1.0
    mu_perp = 16.0
    u_lat = 1.0
    theta_star = math.atan(math.sqrt(mu_par / mu_perp))

    def drift_vx(theta: float, mp: float, mn: float, u: float) -> float:
        c = math.cos(theta)
        s = math.sin(theta)
        return u * (mn - mp) * s * c / (mp * c * c + mn * s * s)

    vx_iso = drift_vx(theta_star, 4.0, 4.0, u_lat)
    vx_star = drift_vx(theta_star, mu_par, mu_perp, u_lat)
    vx_exact_bound = u_lat * (mu_perp - mu_par) / (2.0 * math.sqrt(mu_par * mu_perp))
    thetas = np.linspace(1e-3, 0.5 * math.pi - 1e-3, 2001)
    vx_grid = np.array([drift_vx(float(th), mu_par, mu_perp, u_lat) for th in thetas])
    max_excess = float(np.max(vx_grid - vx_exact_bound))

    require(abs(vx_iso) < 1e-15, f"Isotropic friction must give 0 thrust: {vx_iso}")
    require(abs(vx_star - vx_exact_bound) < 1e-14, f"AM-GM optimum mismatch: {vx_star} vs {vx_exact_bound}")
    require(max_excess <= 1e-14, f"Grid exceeded AM-GM upper bound: {max_excess}")

    results["T2_snake_anisotropic_propulsion"] = {
        "mu_par": mu_par,
        "mu_perp": mu_perp,
        "isotropic_null_vx": vx_iso,
        "theta_star_rad": theta_star,
        "vx_at_theta_star": vx_star,
        "exact_amgm_bound": vx_exact_bound,
        "max_grid_excess_over_bound": max_excess,
        "status": "PASS",
    }

    # T3: Bayt al-Hikma Protocol-16 Al-Tusi Couple Holonomic Obstruction
    r2 = 1.0
    t_grid = np.linspace(0.0, 2.0 * math.pi, 4096, endpoint=False)
    dt = 2.0 * math.pi / 4096.0
    y_tusi = r2 * np.sin(t_grid) + r2 * np.sin(-t_grid)
    max_y_tusi = float(np.max(np.abs(y_tusi)))
    xdot_tusi = -2.0 * r2 * np.sin(t_grid)
    net_drift_tusi = float(np.sum(xdot_tusi) * dt)
    vy_wave = np.cos(t_grid)
    th_wave = np.arctan(0.5 * vy_wave)
    vx_rect = np.array([drift_vx(float(th_wave[i]), mu_par, mu_perp, float(vy_wave[i])) for i in range(len(t_grid))])
    net_rectified_drift = float(np.sum(vx_rect) * dt)

    require(max_y_tusi < 1e-15, f"Al-Tusi rectilinear error: {max_y_tusi}")
    require(abs(net_drift_tusi) < 1e-14, f"Al-Tusi holonomic net drift nonzero: {net_drift_tusi}")
    require(net_rectified_drift > 1.0, f"Anisotropic rectification failed: {net_rectified_drift}")

    results["T3_al_tusi_holonomic_obstruction"] = {
        "max_abs_y_rectilinear": max_y_tusi,
        "holonomic_cycle_net_drift": net_drift_tusi,
        "nonholonomic_rectified_drift": net_rectified_drift,
        "status": "PASS",
    }

    # T4: Cheetah Rank-2 Cayley SO(d) Counter-Torque Norm Preservation
    rng_t4 = np.random.default_rng(2026)
    max_norm_err = 0.0
    for dim in (4, 16, 64):
        v = rng_t4.standard_normal(dim)
        u1 = rng_t4.standard_normal(dim)
        u1 /= np.linalg.norm(u1)
        u2 = rng_t4.standard_normal(dim)
        u2 = u2 - float(np.dot(u2, u1)) * u1
        u2 /= np.linalg.norm(u2)
        for ang in (0.1, 0.7, 1.57079632679, 2.5, math.pi):
            vr = rank2_cayley_rotate(v, u1, u2, ang)
            err = abs(float(np.linalg.norm(vr)) - float(np.linalg.norm(v)))
            max_norm_err = max(max_norm_err, err)
    require(max_norm_err < 1e-13, f"Cayley SO(d) norm preservation failed: {max_norm_err}")

    results["T4_cheetah_cayley_norm_preservation"] = {
        "max_norm_err": max_norm_err,
        "status": "PASS",
    }

    return results


# ---------------------------------------------------------------------------
# Landscapes (All Deterministic, Seeded, Gradient-Eval-Counted)
# ---------------------------------------------------------------------------

@dataclass
class LandscapeInstance:
    name: str
    dim: int
    x0: np.ndarray
    grad_budget: int
    loss_and_grad: Callable[[np.ndarray, int], tuple[float, np.ndarray]]
    eval_clean: Callable[[np.ndarray], float]
    track_cumulative: bool = False
    eval_at: Callable[[np.ndarray, int], float] | None = None
    extra_metrics: Callable[[np.ndarray], dict[str, float]] | None = None


def make_l1_rosenbrock_rot(seed: int, dim: int = 16, b: float = 400.0, rotate: bool = True) -> LandscapeInstance:
    """Haar-rotated (or axis-aligned) coupled Rosenbrock valley with exact Hessian kappa=10,008 at z*=1."""
    rng = np.random.default_rng(1000 + seed)
    q = haar_orthogonal(dim, rng) if rotate else np.eye(dim)
    n_pairs = dim // 2
    z0 = np.empty(dim, dtype=np.float64)
    for j in range(n_pairs):
        z0[2 * j] = -1.2 + rng.normal(0.0, 0.15)
        z0[2 * j + 1] = 1.0 + rng.normal(0.0, 0.15)
    x0 = q.T @ z0

    def eval_clean(x: np.ndarray) -> float:
        z = q @ x
        u = z[0::2]
        v = z[1::2]
        return float(np.mean((1.0 - u) ** 2 + b * (v - u * u) ** 2))

    def loss_and_grad(x: np.ndarray, _eval_idx: int) -> tuple[float, np.ndarray]:
        z = q @ x
        u = z[0::2]
        v = z[1::2]
        diff = v - u * u
        loss = float(np.mean((1.0 - u) ** 2 + b * diff * diff))
        gz = np.empty(dim, dtype=np.float64)
        inv_n = 1.0 / n_pairs
        gz[0::2] = inv_n * (-2.0 * (1.0 - u) - 4.0 * b * u * diff)
        gz[1::2] = inv_n * (2.0 * b * diff)
        return loss, q.T @ gz

    return LandscapeInstance(
        name="L1_Rosenbrock_Rot_K1e4" if rotate else "L1_Diag_AxisAligned",
        dim=dim,
        x0=x0,
        grad_budget=2000,
        loss_and_grad=loss_and_grad,
        eval_clean=eval_clean,
    )


def make_l2_noisy_saddle_plateau(seed: int, dim: int = 16) -> LandscapeInstance:
    """Rotated non-convex quartic-saddle plateau + steep curved walls (kappa=10^4) + grad noise."""
    rng = np.random.default_rng(2000 + seed)
    q = haar_orthogonal(dim, rng)
    n_pairs = dim // 2

    c1, c2, c3 = 0.02, 0.25, 0.08
    lam_wall = 200.0
    r_star = (c2 + math.sqrt(c2 * c2 + 4.0 * c1 * c3)) / (2.0 * c3)
    phi_min = -0.5 * c1 * r_star - 0.25 * c2 * (r_star ** 2) + (1.0 / 6.0) * c3 * (r_star ** 3)

    z0 = np.empty(dim, dtype=np.float64)
    for j in range(n_pairs):
        z0[2 * j] = rng.normal(0.0, 0.02)
        z0[2 * j + 1] = rng.normal(0.0, 0.03)
    x0 = q.T @ z0

    budget = 2000
    noise_sigma = 0.15
    noise_table = rng.normal(0.0, noise_sigma, size=(budget + 64, dim))

    def eval_clean(x: np.ndarray) -> float:
        z = q @ x
        u = z[0::2]
        v = z[1::2]
        u2 = u * u
        phi = -0.5 * c1 * u2 - 0.25 * c2 * (u2 * u2) + (1.0 / 6.0) * c3 * (u2 * u2 * u2) - phi_min
        wall = 0.5 * lam_wall * ((v - 0.5 * np.sin(u)) ** 2)
        return float(np.mean(phi + wall))

    def loss_and_grad(x: np.ndarray, eval_idx: int) -> tuple[float, np.ndarray]:
        z = q @ x
        u = z[0::2]
        v = z[1::2]
        u2 = u * u
        phi = -0.5 * c1 * u2 - 0.25 * c2 * (u2 * u2) + (1.0 / 6.0) * c3 * (u2 * u2 * u2) - phi_min
        res = v - 0.5 * np.sin(u)
        wall = 0.5 * lam_wall * (res * res)
        loss = float(np.mean(phi + wall))
        inv_n = 1.0 / n_pairs
        gz = np.empty(dim, dtype=np.float64)
        gz[0::2] = inv_n * (u * (-c1 - c2 * u2 + c3 * u2 * u2) - 0.5 * lam_wall * res * np.cos(u))
        gz[1::2] = inv_n * (lam_wall * res)
        g_noisy = q.T @ gz + noise_table[eval_idx % len(noise_table)]
        return loss, g_noisy

    return LandscapeInstance(
        name="L2_Noisy_Saddle_Plateau",
        dim=dim,
        x0=x0,
        grad_budget=budget,
        loss_and_grad=loss_and_grad,
        eval_clean=eval_clean,
    )


def make_l3a_sharp_corner_shift(seed: int, dim: int = 16) -> LandscapeInstance:
    """Ill-conditioned rotated bowl (kappa=500) whose target shifts across 4 sharp ~117 deg corners."""
    rng = np.random.default_rng(3000 + seed)
    q = haar_orthogonal(dim, rng)
    eigs = np.geomspace(1.0, 500.0, dim)
    budget = 2000
    leg_len = 400

    centers = [np.zeros(dim, dtype=np.float64)]
    prev_dir = rng.standard_normal(dim)
    prev_dir /= np.linalg.norm(prev_dir)
    radius = 3.0
    for _ in range(1, 5):
        cand = rng.standard_normal(dim)
        cand = cand - float(np.dot(cand, prev_dir)) * prev_dir
        cand /= np.linalg.norm(cand)
        new_dir = -0.45 * prev_dir + math.sqrt(1.0 - 0.45 * 0.45) * cand
        new_dir /= np.linalg.norm(new_dir)
        centers.append(centers[-1] + radius * new_dir)
        prev_dir = new_dir

    x0 = centers[0] + rng.normal(0.0, 1.0, size=dim)

    def target_at(eval_idx: int) -> np.ndarray:
        leg = min(eval_idx // leg_len, len(centers) - 1)
        return centers[leg]

    def loss_and_grad(x: np.ndarray, eval_idx: int) -> tuple[float, np.ndarray]:
        c = target_at(eval_idx)
        d = q @ (x - c)
        loss = float(0.5 * np.mean(eigs * d * d))
        g = q.T @ ((eigs * d) / dim)
        return loss, g

    def eval_at(x: np.ndarray, eval_idx: int) -> float:
        c = target_at(eval_idx)
        d = q @ (x - c)
        return float(0.5 * np.mean(eigs * d * d))

    def eval_clean(x: np.ndarray) -> float:
        d = q @ (x - centers[-1])
        return float(0.5 * np.mean(eigs * d * d))

    return LandscapeInstance(
        name="L3A_Sharp_Corner_Shift",
        dim=dim,
        x0=x0,
        grad_budget=budget,
        loss_and_grad=loss_and_grad,
        eval_clean=eval_clean,
        track_cumulative=True,
        eval_at=eval_at,
    )


def make_l3b_minimlp_spiral(seed: int) -> LandscapeInstance:
    """Real 3-layer 626-parameter tanh Mini-MLP trained via mini-batch backprop on noisy 2-spiral."""
    rng = np.random.default_rng(4000 + seed)

    def gen_spirals(n_per_class: int) -> tuple[np.ndarray, np.ndarray]:
        xs, ys = [], []
        for cls in (0, 1):
            r = np.linspace(0.15, 1.0, n_per_class)
            theta = np.linspace(0.0, 2.75 * math.pi, n_per_class) + cls * math.pi
            theta += rng.normal(0.0, 0.22, size=n_per_class)
            x1 = r * np.sin(theta)
            x2 = r * np.cos(theta)
            xs.append(np.stack([x1, x2], axis=1))
            ys.append(np.full(n_per_class, cls, dtype=np.int64))
        X = np.concatenate(xs, axis=0)
        Y = np.concatenate(ys, axis=0)
        perm = rng.permutation(len(Y))
        return X[perm], Y[perm]

    x_train, y_train = gen_spirals(96)
    x_val, y_val = gen_spirals(96)

    shapes = [(2, 16), (16,), (16, 16), (16,), (16, 16), (16,), (16, 2), (2,)]
    sizes = [int(np.prod(s)) for s in shapes]
    offsets = np.cumsum([0] + sizes)
    total_dim = int(offsets[-1])
    require(total_dim == 626, f"Unexpected MLP param count: {total_dim}")

    params0 = np.zeros(total_dim, dtype=np.float64)
    for idx, sh in enumerate(shapes):
        a, b_off = int(offsets[idx]), int(offsets[idx + 1])
        if len(sh) == 2:
            scale = math.sqrt(2.0 / (sh[0] + sh[1]))
            params0[a:b_off] = rng.normal(0.0, scale, size=b_off - a)

    def unpack(theta: np.ndarray) -> list[np.ndarray]:
        return [theta[int(offsets[i]):int(offsets[i + 1])].reshape(shapes[i]) for i in range(len(shapes))]

    budget = 800
    batch_size = 64
    batch_indices = [rng.choice(len(y_train), size=batch_size, replace=False) for _ in range(budget + 32)]

    def forward_loss_grad(
        theta: np.ndarray,
        X: np.ndarray,
        Y: np.ndarray,
        need_grad: bool,
    ) -> tuple[float, np.ndarray | None, float]:
        w1, b1, w2, b2, w3, b3, w4, b4 = unpack(theta)
        a1 = np.tanh(X @ w1 + b1)
        a2 = np.tanh(a1 @ w2 + b2)
        a3 = np.tanh(a2 @ w3 + b3)
        logits = a3 @ w4 + b4
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(shifted)
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        n = len(Y)
        p_true = np.clip(probs[np.arange(n), Y], 1e-15, 1.0)
        loss = float(-np.mean(np.log(p_true)))
        acc = float(np.mean(np.argmax(logits, axis=1) == Y))
        if not need_grad:
            return loss, None, acc

        dlogits = probs.copy()
        dlogits[np.arange(n), Y] -= 1.0
        dlogits /= float(n)

        dw4 = a3.T @ dlogits
        db4 = np.sum(dlogits, axis=0)
        dz3 = (dlogits @ w4.T) * (1.0 - a3 * a3)

        dw3 = a2.T @ dz3
        db3 = np.sum(dz3, axis=0)
        dz2 = (dz3 @ w3.T) * (1.0 - a2 * a2)

        dw2 = a1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        dz1 = (dz2 @ w2.T) * (1.0 - a1 * a1)

        dw1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0)

        grad = np.concatenate([g.ravel() for g in (dw1, db1, dw2, db2, dw3, db3, dw4, db4)])
        return loss, grad, acc

    def loss_and_grad(theta: np.ndarray, eval_idx: int) -> tuple[float, np.ndarray]:
        idx = batch_indices[eval_idx % len(batch_indices)]
        loss, grad, _ = forward_loss_grad(theta, x_train[idx], y_train[idx], need_grad=True)
        require(grad is not None, "MLP grad was None")
        return loss, grad  # type: ignore[return-value]

    def eval_clean(theta: np.ndarray) -> float:
        loss, _, _ = forward_loss_grad(theta, x_val, y_val, need_grad=False)
        return loss

    def extra_metrics(theta: np.ndarray) -> dict[str, float]:
        tr_loss, _, tr_acc = forward_loss_grad(theta, x_train, y_train, need_grad=False)
        va_loss, _, va_acc = forward_loss_grad(theta, x_val, y_val, need_grad=False)
        return {"train_loss": tr_loss, "train_acc": tr_acc, "val_loss": va_loss, "val_acc": va_acc}

    return LandscapeInstance(
        name="L3B_MiniMLP_Spiral",
        dim=total_dim,
        x0=params0,
        grad_budget=budget,
        loss_and_grad=loss_and_grad,
        eval_clean=eval_clean,
        extra_metrics=extra_metrics,
    )


# ---------------------------------------------------------------------------
# Optimizers (All Strictly Gradient-Eval-Matched!)
# ---------------------------------------------------------------------------

def _safe_finite(x: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(x))) and float(np.linalg.norm(x)) < 1e8


def run_sgd_momentum(inst: LandscapeInstance, lr: float, beta: float = 0.9) -> dict[str, Any]:
    x = inst.x0.copy()
    v = np.zeros_like(x)
    cum_loss = 0.0
    for t in range(inst.grad_budget):
        loss, g = inst.loss_and_grad(x, t)
        if not math.isfinite(loss) or not _safe_finite(g):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}
        cum_loss += inst.eval_at(x, t) if (inst.track_cumulative and inst.eval_at is not None) else loss
        v = beta * v + g
        x = x - lr * v
        if not _safe_finite(x):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}
    clean = inst.eval_clean(x)
    score = (cum_loss / inst.grad_budget) if inst.track_cumulative else clean
    out: dict[str, Any] = {"score": score, "final_clean": clean, "grad_evals": inst.grad_budget, "diverged": False, "x_final": x}
    if inst.extra_metrics is not None:
        out["extra"] = inst.extra_metrics(x)
    return out


def run_nesterov(inst: LandscapeInstance, lr: float, beta: float = 0.9) -> dict[str, Any]:
    x = inst.x0.copy()
    v = np.zeros_like(x)
    cum_loss = 0.0
    for t in range(inst.grad_budget):
        x_look = x - lr * beta * v
        loss, g = inst.loss_and_grad(x_look, t)
        if not math.isfinite(loss) or not _safe_finite(g):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}
        if inst.track_cumulative:
            cum_loss += inst.eval_at(x, t) if inst.eval_at is not None else loss
        v = beta * v + g
        x = x - lr * v
        if not _safe_finite(x):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}
    clean = inst.eval_clean(x)
    score = (cum_loss / inst.grad_budget) if inst.track_cumulative else clean
    out: dict[str, Any] = {"score": score, "final_clean": clean, "grad_evals": inst.grad_budget, "diverged": False, "x_final": x}
    if inst.extra_metrics is not None:
        out["extra"] = inst.extra_metrics(x)
    return out


def run_adamw(
    inst: LandscapeInstance,
    lr: float,
    wd: float = 0.0,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> dict[str, Any]:
    x = inst.x0.copy()
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    cum_loss = 0.0
    for t in range(inst.grad_budget):
        loss, g = inst.loss_and_grad(x, t)
        if not math.isfinite(loss) or not _safe_finite(g):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}
        cum_loss += inst.eval_at(x, t) if (inst.track_cumulative and inst.eval_at is not None) else loss
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1 ** (t + 1))
        v_hat = v / (1.0 - beta2 ** (t + 1))
        if wd > 0.0:
            x = x * (1.0 - lr * wd)
        x = x - lr * m_hat / (np.sqrt(v_hat) + eps)
        if not _safe_finite(x):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}
    clean = inst.eval_clean(x)
    score = (cum_loss / inst.grad_budget) if inst.track_cumulative else clean
    out: dict[str, Any] = {"score": score, "final_clean": clean, "grad_evals": inst.grad_budget, "diverged": False, "x_final": x}
    if inst.extra_metrics is not None:
        out["extra"] = inst.extra_metrics(x)
    return out


def run_norm_mom_null(
    inst: LandscapeInstance,
    lr: float,
    beta: float = 0.90,
    gamma_s: float = 0.99,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Coordinate-free scalar-RMS normalized momentum null control (zero locomotion geometry)."""
    x = inst.x0.copy()
    v = np.zeros_like(x)
    s_rms = 0.0
    cum_loss = 0.0
    for t in range(inst.grad_budget):
        loss, g = inst.loss_and_grad(x, t)
        if not math.isfinite(loss) or not _safe_finite(g):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}
        cum_loss += inst.eval_at(x, t) if (inst.track_cumulative and inst.eval_at is not None) else loss
        gn = float(np.linalg.norm(g))
        s_rms = gamma_s * s_rms + (1.0 - gamma_s) * ((gn * gn) / float(inst.dim))
        r_rms = math.sqrt(s_rms / (1.0 - gamma_s ** (t + 1))) + eps
        v = beta * v - lr * (g / r_rms)
        x = x + v
        if not _safe_finite(x):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}
    clean = inst.eval_clean(x)
    score = (cum_loss / inst.grad_budget) if inst.track_cumulative else clean
    out: dict[str, Any] = {"score": score, "final_clean": clean, "grad_evals": inst.grad_budget, "diverged": False, "x_final": x}
    if inst.extra_metrics is not None:
        out["extra"] = inst.extra_metrics(x)
    return out


def run_op_a_snake_subriem(
    inst: LandscapeInstance,
    lr: float,
    mu_par: float = 0.08,
    mu_perp: float = 0.60,
    gamma_u: float = 0.90,
    gamma_s: float = 0.99,
    c_thrust: float = 0.50,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Op A: Snake Anisotropic Sub-Riemannian Friction ODE (mu_perp >> mu_par) + Wave-to-Thrust.

    Exact Euler discretization of v_dot + (mu_par u u^T + mu_perp P_perp) v = -g_tilde in the
    moving Frenet frame (u_hat, P_perp):
      - Longitudinal mobility = 1/mu_par = 12.5x vs transverse mobility = 1/mu_perp = 1.67x (7.5:1 ratio)
      - Coordinate-free per-DOF scalar scales r_par, r_perp (strictly O(d)-equivariant!)
      - Non-holonomic transverse-wave-to-longitudinal-thrust coupling (strictly vanishes at g_par=0).
    """
    x = inst.x0.copy()
    v = np.zeros_like(x)
    d_ema = np.zeros_like(x)
    s_par = 0.0
    s_perp = 0.0
    cum_loss = 0.0
    b_par = 1.0 - mu_par
    b_perp = 1.0 - mu_perp

    for t in range(inst.grad_budget):
        loss, g = inst.loss_and_grad(x, t)
        if not math.isfinite(loss) or not _safe_finite(g):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}
        cum_loss += inst.eval_at(x, t) if (inst.track_cumulative and inst.eval_at is not None) else loss

        dn = float(np.linalg.norm(d_ema))
        gn = float(np.linalg.norm(g))
        if dn > 1e-15:
            u_hat = d_ema / dn
        else:
            u_hat = (-g / gn) if gn > 1e-15 else np.zeros_like(x)

        g_par_scalar = float(np.dot(g, u_hat))
        g_par = g_par_scalar * u_hat
        g_perp = g - g_par
        if float(np.linalg.norm(g_perp)) <= 1e-12 * gn:
            g_perp = np.zeros_like(x)

        g_par_sq = g_par_scalar * g_par_scalar
        g_perp_sq = float(np.dot(g_perp, g_perp)) / max(1.0, float(inst.dim - 1))
        s_par = gamma_s * s_par + (1.0 - gamma_s) * g_par_sq
        s_perp = gamma_s * s_perp + (1.0 - gamma_s) * g_perp_sq
        r_par = math.sqrt(s_par / (1.0 - gamma_s ** (t + 1))) + eps
        r_perp = math.sqrt(s_perp / (1.0 - gamma_s ** (t + 1))) + eps

        # Decompose velocity in moving Frenet frame
        v_par = float(np.dot(v, u_hat)) * u_hat
        v_perp = v - v_par

        # Smooth non-holonomic wave-to-thrust conversion along coherent descent
        v_par_norm = float(np.linalg.norm(v_par))
        align = max(0.0, float(np.dot(-g_par, v_par)) / (abs(g_par_scalar) * v_par_norm + eps))
        wave = min(2.0, math.sqrt(g_perp_sq) / r_perp)
        thrust = 1.0 + c_thrust * align * wave

        v = (b_par * v_par - lr * thrust * (g_par / r_par)) + (b_perp * v_perp - lr * (g_perp / r_perp))
        x = x + v
        if not _safe_finite(x):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}

        d_ema = gamma_u * d_ema + (1.0 - gamma_u) * v

    clean = inst.eval_clean(x)
    score = (cum_loss / inst.grad_budget) if inst.track_cumulative else clean
    out: dict[str, Any] = {"score": score, "final_clean": clean, "grad_evals": inst.grad_budget, "diverged": False, "x_final": x}
    if inst.extra_metrics is not None:
        out["extra"] = inst.extra_metrics(x)
    return out


def run_op_b_purcell_gauge(
    inst: LandscapeInstance,
    lr: float,
    reciprocal_null: bool = False,
    beta: float = 0.85,
    probe_theta: float = math.pi / 3.0,
    rho_scale: float = 0.05,
    gamma_s: float = 0.99,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Op B: Purcell Non-Reciprocal 2-Step Cayley Gauge Commutator Loop ([A, B] != 0)
    and its matched 1-DOF Reciprocal Scallop Null Control (`reciprocal_null=True`).

    Strictly gradient-eval-matched (2 evals/cycle), dimensionally consistent (per-DOF r_rms),
    and strictly O(d)-equivariant.
    """
    x = inst.x0.copy()
    v = np.zeros_like(x)
    prev_g = np.zeros_like(x)
    prev_y = np.zeros_like(x)
    s_rms = 0.0
    cum_loss = 0.0
    n_cycles = inst.grad_budget // 2
    evals_used = 0
    neg_curv_triggers = 0

    for k in range(n_cycles):
        # Stroke 1 (Eval 1 at x)
        loss1, g1 = inst.loss_and_grad(x, evals_used)
        if inst.track_cumulative:
            cum_loss += inst.eval_at(x, evals_used) if inst.eval_at is not None else loss1
        evals_used += 1
        if not math.isfinite(loss1) or not _safe_finite(g1):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": evals_used, "diverged": True}

        ref1 = v if float(np.linalg.norm(v)) > 1e-12 else (-g1)
        n1 = float(np.linalg.norm(ref1))
        if n1 > 1e-15:
            e1 = ref1 / n1
        else:
            e1 = np.zeros_like(x)
            e1[0] = 1.0

        cand2 = (g1 - prev_g) if k > 0 else np.zeros_like(x)
        cand2 = cand2 - float(np.dot(cand2, e1)) * e1
        n2 = float(np.linalg.norm(cand2))
        if n2 <= 1e-12:
            cand2 = (-g1) - float(np.dot(-g1, e1)) * e1
            n2 = float(np.linalg.norm(cand2))
        if n2 <= 1e-12:
            cand2 = prev_y - float(np.dot(prev_y, e1)) * e1
            n2 = float(np.linalg.norm(cand2))
        has_e2 = n2 > 1e-12
        e2 = (cand2 / n2) if has_e2 else np.zeros_like(x)

        rho = max(1e-3, rho_scale * (1.0 + lr))
        if reciprocal_null or not has_e2:
            p_dir = e1
        else:
            ang = probe_theta if (k % 2 == 0) else -probe_theta
            p_dir = rank2_cayley_rotate(e1, e1, e2, ang)

        delta = rho * p_dir
        x_probe = x + delta

        # Stroke 2 (Eval 2 at x_probe)
        loss2, g2 = inst.loss_and_grad(x_probe, evals_used)
        if inst.track_cumulative:
            cum_loss += inst.eval_at(x, evals_used) if inst.eval_at is not None else loss2
        evals_used += 1
        if not math.isfinite(loss2) or not _safe_finite(g2):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": evals_used, "diverged": True}

        g_mid = 0.5 * (g1 + g2)
        y_diff = g2 - g1
        g_rms_sq = float(np.dot(g_mid, g_mid)) / float(inst.dim)
        s_rms = gamma_s * s_rms + (1.0 - gamma_s) * g_rms_sq
        r_rms = math.sqrt(s_rms / (1.0 - gamma_s ** (k + 1))) + eps

        if reciprocal_null:
            # 1-DOF Reciprocal Scallop Null: symmetric retraction (0 holonomy) + plain normalized momentum
            v = beta * v - (2.0 * lr) * (g_mid / r_rms)
            step = v
        else:
            delta_sq = float(np.dot(delta, delta)) + 1e-15
            kappa = float(np.dot(delta, y_diff)) / delta_sq

            sy = float(np.dot(e1, y_diff)) * e2 - float(np.dot(e2, y_diff)) * e1
            if float(np.dot(sy, g_mid)) > 0.0:
                sy = -sy
            sy_norm = float(np.linalg.norm(sy))
            comm_step = (0.15 * lr * (sy / (sy_norm + eps))) if sy_norm > 1e-12 else np.zeros_like(x)

            if kappa < -1e-4:
                neg_curv_triggers += 1
                sign_esc = -1.0 if float(np.dot(p_dir, g_mid)) >= 0.0 else 1.0
                esc_mag = min(2.0, math.sqrt(abs(kappa)) / (r_rms + 1.0))
                escape_step = (1.5 * lr * esc_mag * sign_esc) * p_dir
                v = beta * v - (2.0 * lr) * (g_mid / r_rms)
                step = v + escape_step + comm_step
            else:
                y_norm = float(np.linalg.norm(y_diff))
                if y_norm > 1e-12 and kappa > 1.0:
                    y_hat = y_diff / y_norm
                    wall_comp = float(np.dot(g_mid, y_hat)) * y_hat
                    damp = 1.0 / (1.0 + 0.1 * math.sqrt(kappa))
                    g_pre = (g_mid - wall_comp) + damp * wall_comp
                else:
                    g_pre = g_mid
                v = beta * v - (2.0 * lr) * (g_pre / r_rms)
                step = v + comm_step

        x = x + step
        if not _safe_finite(x):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": evals_used, "diverged": True}

        prev_g = g1
        prev_y = y_diff

    if evals_used < inst.grad_budget:
        loss_rem, g_rem = inst.loss_and_grad(x, evals_used)
        evals_used += 1
        cum_loss += loss_rem
        x = x - lr * (g_rem / (math.sqrt(s_rms) + eps))

    require(evals_used == inst.grad_budget, f"Op B eval budget mismatch: {evals_used} vs {inst.grad_budget}")
    clean = inst.eval_clean(x)
    score = (cum_loss / evals_used) if inst.track_cumulative else clean
    out: dict[str, Any] = {
        "score": score,
        "final_clean": clean,
        "grad_evals": evals_used,
        "diverged": False,
        "neg_curv_triggers": neg_curv_triggers,
        "x_final": x,
    }
    if inst.extra_metrics is not None:
        out["extra"] = inst.extra_metrics(x)
    return out


def run_op_c_strouhal_spiral_cheetah(
    inst: LandscapeInstance,
    lr: float,
    beta_dive: float = 0.93,
    beta_flare: float = 0.75,
    gamma_u: float = 0.85,
    gamma_s: float = 0.99,
    st_low: float = 0.20,
    st_high: float = 0.40,
    tail_gain: float = 0.70,
    eps: float = 1e-8,
    enable_tail: bool = True,
    enable_morph: bool = True,
    enable_strouhal: bool = True,
    riblet_perp_scale: float | None = None,
) -> dict[str, Any]:
    """Op C: Shark Strouhal Thermostat (St = tan(psi) = V_perp / U in [0.2, 0.4])
    + Falcon Constant-Bearing Dive/Flare Morphing + Cheetah SO(d) Cayley Tail Counter-Torque.

    Strictly O(d)-equivariant (coordinate-free), 1 gradient eval per step, dimensionally exact
    across arbitrary d.
    """
    x = inst.x0.copy()
    v = np.zeros_like(x)
    d_ema = np.zeros_like(x)
    n_ema = np.zeros_like(x)
    s_rms = 0.0
    u_speed = 0.0
    v_perp_speed = 0.0
    gain = 1.0
    cum_loss = 0.0
    st_history_in_band = 0

    for t in range(inst.grad_budget):
        loss, g = inst.loss_and_grad(x, t)
        if not math.isfinite(loss) or not _safe_finite(g):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}
        cum_loss += inst.eval_at(x, t) if (inst.track_cumulative and inst.eval_at is not None) else loss

        g_norm = float(np.linalg.norm(g))
        s_rms = gamma_s * s_rms + (1.0 - gamma_s) * ((g_norm * g_norm) / float(inst.dim))
        r_rms = math.sqrt(s_rms / (1.0 - gamma_s ** (t + 1))) + eps

        neg_g_hat = (-g / g_norm) if g_norm > 1e-15 else np.zeros_like(x)
        n_ema = 0.55 * n_ema + 0.45 * neg_g_hat
        coherence = min(1.0, float(np.linalg.norm(n_ema)))

        # 1. Falcon Constant-Bearing Cosine + Cheetah Active Inertial SO(d) Tail Counter-Torque
        v_norm = float(np.linalg.norm(v))
        if v_norm > 1e-15 and g_norm > 1e-15:
            v_hat = v / v_norm
            cos_bear = float(np.clip(np.dot(v_hat, neg_g_hat), -1.0, 1.0))
            if enable_tail and cos_bear < 0.70:
                w = neg_g_hat - cos_bear * v_hat
                w_norm = float(np.linalg.norm(w))
                if w_norm > 1e-12:
                    w_hat = w / w_norm
                    theta_turn = math.acos(cos_bear)
                    phi = tail_gain * (coherence * coherence) * theta_turn
                    v = rank2_cayley_rotate(v, v_hat, w_hat, phi)
        else:
            cos_bear = 1.0

        # 2. Falcon Regime-Dependent Dive/Flare Morphing
        if enable_morph:
            morph = max(0.0, min(1.0, (cos_bear + 0.20) / 0.90))
            beta_eff = beta_flare + morph * (beta_dive - beta_flare)
        else:
            beta_eff = 0.90

        # 3. Trajectory Tangent & Step Update
        d_norm = float(np.linalg.norm(d_ema))
        u_hat = (d_ema / d_norm) if d_norm > 1e-15 else neg_g_hat

        g_eff = g
        if riblet_perp_scale is not None:
            g_par = float(np.dot(g, u_hat)) * u_hat
            g_eff = g_par + float(riblet_perp_scale) * (g - g_par)

        v = beta_eff * v - (lr * gain) * (g_eff / r_rms)
        x = x + v
        if not _safe_finite(x):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}

        # 4. Shark Strouhal Thermostat: dimension-free St = tan(psi) = V_perp / U in [0.2, 0.4]
        if enable_strouhal:
            step_par = abs(float(np.dot(v, u_hat)))
            step_perp = float(np.linalg.norm(v - float(np.dot(v, u_hat)) * u_hat))
            u_speed = 0.85 * u_speed + 0.15 * step_par
            v_perp_speed = 0.85 * v_perp_speed + 0.15 * step_perp
            st_val = v_perp_speed / (u_speed + 1e-12)
            if t >= 10:
                if st_val > st_high:
                    gain = max(0.25, gain * 0.985)
                elif st_val < st_low:
                    gain = min(2.50, gain * 1.015)
                else:
                    st_history_in_band += 1

        d_ema = gamma_u * d_ema + (1.0 - gamma_u) * v

    clean = inst.eval_clean(x)
    score = (cum_loss / inst.grad_budget) if inst.track_cumulative else clean
    out: dict[str, Any] = {
        "score": score,
        "final_clean": clean,
        "grad_evals": inst.grad_budget,
        "diverged": False,
        "st_in_band_frac": st_history_in_band / max(1, inst.grad_budget - 10),
        "final_gain": gain,
        "x_final": x,
    }
    if inst.extra_metrics is not None:
        out["extra"] = inst.extra_metrics(x)
    return out


# ---------------------------------------------------------------------------
# T5: Strict O(d) Coordinate-Free Equivariance Verification
# ---------------------------------------------------------------------------

def run_od_equivariance_test() -> dict[str, Any]:
    """Verify exact O(d) equivariance of Op A, Op B, Op C, NormMom_Null vs non-equivariant AdamW."""
    dim = 12
    rng = np.random.default_rng(777)
    q = haar_orthogonal(dim, rng)
    eigs = np.geomspace(1.0, 200.0, dim)
    x0 = rng.standard_normal(dim)
    x0_rot = q @ x0
    budget = 60

    def make_quad(rotated: bool) -> LandscapeInstance:
        if not rotated:
            def lg(x: np.ndarray, _t: int) -> tuple[float, np.ndarray]:
                return float(0.5 * np.dot(x, eigs * x)), eigs * x
            return LandscapeInstance("quad_base", dim, x0.copy(), budget, lg, lambda x: float(0.5 * np.dot(x, eigs * x)))
        else:
            def lg_r(y: np.ndarray, _t: int) -> tuple[float, np.ndarray]:
                z = q.T @ y
                return float(0.5 * np.dot(z, eigs * z)), q @ (eigs * z)
            return LandscapeInstance("quad_rot", dim, x0_rot.copy(), budget, lg_r, lambda y: float(0.5 * np.dot(q.T @ y, eigs * (q.T @ y))))

    inst_base = make_quad(False)
    inst_rot = make_quad(True)

    checks: dict[str, Any] = {}
    runners = {
        "NormMom_Null": lambda ins: run_norm_mom_null(ins, lr=0.05),
        "OpA_Snake_SubRiem": lambda ins: run_op_a_snake_subriem(ins, lr=0.05),
        "OpB_Purcell_Gauge": lambda ins: run_op_b_purcell_gauge(ins, lr=0.05, reciprocal_null=False),
        "OpC_Strouhal_Spiral_Cheetah": lambda ins: run_op_c_strouhal_spiral_cheetah(ins, lr=0.05),
        "AdamW": lambda ins: run_adamw(ins, lr=0.05, wd=0.0),
    }
    for name, fn in runners.items():
        r_base = fn(inst_base)
        r_rot = fn(inst_rot)
        diff = float(np.linalg.norm(q @ r_base["x_final"] - r_rot["x_final"]))
        checks[name] = {"traj_equivariance_l2_err": diff, "equivariant_at_1e-10": diff < 1e-10}

    for k in ("NormMom_Null", "OpA_Snake_SubRiem", "OpB_Purcell_Gauge", "OpC_Strouhal_Spiral_Cheetah"):
        require(checks[k]["equivariant_at_1e-10"], f"{k} broke O(d) equivariance: {checks[k]}")
    require(not checks["AdamW"]["equivariant_at_1e-10"], "Expected AdamW to break O(d) equivariance")
    checks["status"] = "PASS"
    return checks


# ---------------------------------------------------------------------------
# Fair Held-Out LR Calibration + 5-Seed Evaluation Harness
# ---------------------------------------------------------------------------

def make_optimizer_configs() -> dict[str, list[dict[str, Any]]]:
    """Dense symmetric LR grids across 5+ orders of magnitude for ALL optimizers."""
    sgd_lrs = [1e-5, 3e-5, 1e-4, 2e-4, 5e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    norm_lrs = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
    return {
        "SGD+Mom": [{"lr": lr} for lr in sgd_lrs],
        "Nesterov": [{"lr": lr} for lr in sgd_lrs],
        "AdamW": [{"lr": lr, "wd": wd} for lr in norm_lrs for wd in (0.0, 1e-3)],
        "NormMom_Null": [{"lr": lr} for lr in norm_lrs],
        "OpA_Snake_SubRiem": [{"lr": lr} for lr in norm_lrs],
        "OpB_Purcell_Gauge": [{"lr": lr} for lr in norm_lrs],
        "OpB_Null_Scallop": [{"lr": lr} for lr in norm_lrs],
        "OpC_Strouhal_Spiral_Cheetah": [{"lr": lr} for lr in norm_lrs],
    }


def dispatch_opt(opt_name: str, inst: LandscapeInstance, cfg: dict[str, Any]) -> dict[str, Any]:
    if opt_name == "SGD+Mom":
        return run_sgd_momentum(inst, lr=float(cfg["lr"]))
    if opt_name == "Nesterov":
        return run_nesterov(inst, lr=float(cfg["lr"]))
    if opt_name == "AdamW":
        return run_adamw(inst, lr=float(cfg["lr"]), wd=float(cfg["wd"]))
    if opt_name == "NormMom_Null":
        return run_norm_mom_null(inst, lr=float(cfg["lr"]))
    if opt_name == "OpA_Snake_SubRiem":
        return run_op_a_snake_subriem(inst, lr=float(cfg["lr"]))
    if opt_name == "OpB_Purcell_Gauge":
        return run_op_b_purcell_gauge(inst, lr=float(cfg["lr"]), reciprocal_null=False)
    if opt_name == "OpB_Null_Scallop":
        return run_op_b_purcell_gauge(inst, lr=float(cfg["lr"]), reciprocal_null=True)
    if opt_name == "OpC_Strouhal_Spiral_Cheetah":
        return run_op_c_strouhal_spiral_cheetah(inst, lr=float(cfg["lr"]))
    raise ValueError(f"Unknown optimizer: {opt_name}")


def _json_safe(obj: Any) -> Any:
    """Convert non-finite floats to None and normalize -0.0 to 0.0 for strict RFC-8259 JSON."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            return None
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def evaluate_landscape(
    landscape_name: str,
    builder: Callable[[int], LandscapeInstance],
    cal_seeds: tuple[int, ...] = (100, 101),
    test_seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict[str, Any]:
    configs = make_optimizer_configs()
    cal_instances = [builder(s) for s in cal_seeds]
    test_instances = [builder(s) for s in test_seeds]

    opt_results: dict[str, Any] = {}
    baseline_names = ("SGD+Mom", "Nesterov", "AdamW", "NormMom_Null")

    for opt_name, grid in configs.items():
        # Step 1: Strictly held-out calibration on cal_seeds (100, 101)
        best_cfg: dict[str, Any] | None = None
        best_cal_mean = float("inf")
        for cfg in grid:
            cal_scores = [float(dispatch_opt(opt_name, ci, cfg)["score"]) for ci in cal_instances]
            mean_cal = float(np.mean(cal_scores)) if all(math.isfinite(s) for s in cal_scores) else float("inf")
            if mean_cal < best_cal_mean:
                best_cal_mean = mean_cal
                best_cfg = cfg

        require(best_cfg is not None and math.isfinite(best_cal_mean), f"{opt_name} diverged across all LRs on {landscape_name}")

        # Step 2: Evaluate locked best config on 5 fresh test seeds (0..4)
        seed_scores: list[float] = []
        seed_clean: list[float] = []
        seed_extra: list[dict[str, float]] = []
        for ti in test_instances:
            res = dispatch_opt(opt_name, ti, best_cfg)  # type: ignore[arg-type]
            require(
                bool(res["diverged"]) or int(res["grad_evals"]) == ti.grad_budget,
                f"Budget mismatch for {opt_name} on {landscape_name}",
            )
            seed_scores.append(float(res["score"]))
            seed_clean.append(float(res["final_clean"]))
            if "extra" in res:
                seed_extra.append(res["extra"])

        finite_scores = [s for s in seed_scores if math.isfinite(s)]
        mean_val = float(np.mean(seed_scores)) if len(finite_scores) == len(seed_scores) else float("inf")
        std_val = float(np.std(seed_scores, ddof=1)) if len(finite_scores) == len(seed_scores) else float("inf")
        med_val = float(np.median(finite_scores)) if finite_scores else float("inf")
        clean_mean_val = (
            float(np.mean(seed_clean)) if all(math.isfinite(s) for s in seed_clean) else float("inf")
        )

        # Step 3: Full-grid Oracle-LR fairness audit for all 4 baselines (zero test-seed peeking for locomotion ops)
        oracle_best_mean = mean_val
        oracle_best_cfg: dict[str, Any] = best_cfg  # type: ignore[assignment]
        if opt_name in baseline_names:
            oracle_best_mean = float("inf")
            for cfg in grid:
                s_list = [float(dispatch_opt(opt_name, ti, cfg)["score"]) for ti in test_instances]
                m_val = float(np.mean(s_list)) if all(math.isfinite(s) for s in s_list) else float("inf")
                if m_val < oracle_best_mean:
                    oracle_best_mean = m_val
                    oracle_best_cfg = cfg

        opt_results[opt_name] = {
            "cal_best_cfg": best_cfg,
            "cal_mean_score": best_cal_mean,
            "test_scores": seed_scores,
            "test_mean": mean_val,
            "test_std": std_val,
            "test_median": med_val,
            "test_clean_mean": clean_mean_val,
            "n_diverged": len(seed_scores) - len(finite_scores),
            "oracle_test_mean": oracle_best_mean,
            "oracle_test_cfg": oracle_best_cfg,
            "grad_budget": test_instances[0].grad_budget,
            "extra_mean": (
                {k: float(np.mean([e[k] for e in seed_extra])) for k in seed_extra[0]}
                if seed_extra
                else {}
            ),
        }

    # Compute paired win-rates and honest kill-gate verdicts for Op A, Op B, Op C
    verdicts: dict[str, Any] = {}
    adam_scores = opt_results["AdamW"]["test_scores"]
    nest_scores = opt_results["Nesterov"]["test_scores"]
    sgd_scores = opt_results["SGD+Mom"]["test_scores"]
    nm_scores = opt_results["NormMom_Null"]["test_scores"]
    null_scores = opt_results["OpB_Null_Scallop"]["test_scores"]

    for op_name in ("OpA_Snake_SubRiem", "OpB_Purcell_Gauge", "OpC_Strouhal_Spiral_Cheetah"):
        sc = opt_results[op_name]["test_scores"]
        wins_adam = sum(1 for a, b in zip(sc, adam_scores) if a < b)
        wins_nest = sum(1 for a, b in zip(sc, nest_scores) if a < b)
        wins_sgd = sum(1 for a, b in zip(sc, sgd_scores) if a < b)
        wins_nm = sum(1 for a, b in zip(sc, nm_scores) if a < b)
        wins_both = sum(1 for a, b, c in zip(sc, adam_scores, nest_scores) if a < b and a < c)
        wins_null = sum(1 for a, b in zip(sc, null_scores) if a < b)
        ratio_vs_adam = opt_results[op_name]["test_mean"] / max(1e-15, opt_results["AdamW"]["test_mean"])
        ratio_vs_nest = opt_results[op_name]["test_mean"] / max(1e-15, opt_results["Nesterov"]["test_mean"])
        ratio_vs_nm = opt_results[op_name]["test_mean"] / max(1e-15, opt_results["NormMom_Null"]["test_mean"])

        beats_oracle_both = (
            opt_results[op_name]["test_mean"] < opt_results["AdamW"]["oracle_test_mean"]
            and opt_results[op_name]["test_mean"] < opt_results["Nesterov"]["oracle_test_mean"]
        )
        if wins_both >= 4 and beats_oracle_both:
            verdict = "PASS"
        elif wins_both >= 4 and not beats_oracle_both:
            verdict = "PARTIAL_CAL_SENSITIVE"
        elif wins_adam >= 4 or wins_nest >= 4 or wins_both >= 3:
            verdict = "PARTIAL"
        else:
            verdict = "FALSIFIED"

        verdicts[op_name] = {
            "wins_vs_AdamW": f"{wins_adam}/5",
            "wins_vs_Nesterov": f"{wins_nest}/5",
            "wins_vs_SGD+Mom": f"{wins_sgd}/5",
            "wins_vs_NormMom_Null": f"{wins_nm}/5",
            "wins_vs_BOTH_AdamW_and_Nesterov": f"{wins_both}/5",
            "wins_vs_OpB_Null_Scallop": f"{wins_null}/5",
            "mean_ratio_vs_AdamW": ratio_vs_adam,
            "mean_ratio_vs_Nesterov": ratio_vs_nest,
            "mean_ratio_vs_NormMom_Null": ratio_vs_nm,
            "beats_oracle_LR_AdamW_and_Nesterov": beats_oracle_both,
            "verdict": verdict,
        }

    return {
        "landscape": landscape_name,
        "dim": test_instances[0].dim,
        "grad_budget": test_instances[0].grad_budget,
        "metric": "mean_cumulative_loss" if test_instances[0].track_cumulative else "final_clean_loss",
        "optimizers": opt_results,
        "verdicts": verdicts,
    }


def main() -> int:
    t0 = time.perf_counter()

    invariants = run_exact_invariant_tests()
    invariants["T5_od_equivariance"] = run_od_equivariance_test()

    landscapes = [
        ("L1_Rosenbrock_Rot_K1e4", lambda s: make_l1_rosenbrock_rot(s, dim=16, b=400.0, rotate=True)),
        ("L2_Noisy_Saddle_Plateau", lambda s: make_l2_noisy_saddle_plateau(s, dim=16)),
        ("L3A_Sharp_Corner_Shift", lambda s: make_l3a_sharp_corner_shift(s, dim=16)),
        ("L3B_MiniMLP_Spiral", lambda s: make_l3b_minimlp_spiral(s)),
        ("L1_Diag_AxisAligned", lambda s: make_l1_rosenbrock_rot(s, dim=16, b=400.0, rotate=False)),
    ]

    bench_results: list[dict[str, Any]] = []
    for name, builder in landscapes:
        t_l = time.perf_counter()
        res_l = evaluate_landscape(name, builder)
        bench_results.append(res_l)
        print(f"  [done] {name} in {time.perf_counter() - t_l:.1f}s", flush=True)

    elapsed = time.perf_counter() - t0
    # Keep deterministic payload separate from runtime wall-clock for 3-mode bit-identical parity!
    deterministic_payload = _json_safe(
        {
            "schema": "aletheia.bio_locomotion_opt_probe.v2",
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "exact_invariants": invariants,
            "benchmarks": bench_results,
        }
    )

    out_path = Path(__file__).resolve().parent / "bio_locomotion_opt_results.json"
    encoded = json.dumps(deterministic_payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    out_path.write_text(encoded, encoding="utf-8")
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    print(f"[EXP-BIO-LOCOMOTION-OPT] Completed in {elapsed:.2f}s | deterministic_json_sha256={digest}")
    print("\n=== PART 0: EXACT INVARIANTS ===")
    for k, v in invariants.items():
        print(f"  {k}: {v['status']}")

    print("\n=== PART 1: 5-SEED BENCHMARK SUMMARY (Primary Metric, lower is better) ===")
    for b in bench_results:
        print(f"\n[{b['landscape']}] (d={b['dim']}, budget={b['grad_budget']} grad evals, metric={b['metric']})")
        for opt_name, stats in b["optimizers"].items():
            cfg_str = ", ".join(f"{k}={v}" for k, v in stats["cal_best_cfg"].items())
            extra_str = ""
            if stats["extra_mean"]:
                extra_str = f" | val_acc={stats['extra_mean']['val_acc']:.4f}"
            m_str = f"{stats['test_mean']:10.5f}" if math.isfinite(stats["test_mean"]) else "       DIV"
            s_str = f"{stats['test_std']:9.5f}" if math.isfinite(stats["test_std"]) else "      DIV"
            o_str = f"{stats['oracle_test_mean']:10.5f}" if math.isfinite(stats["oracle_test_mean"]) else "       DIV"
            print(
                f"  {opt_name:28s} | mean={m_str} ± {s_str} "
                f"| oracle={o_str} | cfg=({cfg_str}){extra_str}"
            )
        print("  --- Kill-Gate Verdicts (vs tuned AdamW & Nesterov + NormMom_Null) ---")
        for op_name, vd in b["verdicts"].items():
            print(
                f"  {op_name:28s} => {vd['verdict']:21s} | vsAdam={vd['wins_vs_AdamW']} "
                f"vsNest={vd['wins_vs_Nesterov']} vsBOTH={vd['wins_vs_BOTH_AdamW_and_Nesterov']} "
                f"vsNM={vd['wins_vs_NormMom_Null']} vsNull={vd['wins_vs_OpB_Null_Scallop']} "
                f"| rAdam={vd['mean_ratio_vs_AdamW']:.3f}x rNest={vd['mean_ratio_vs_Nesterov']:.3f}x rNM={vd['mean_ratio_vs_NormMom_Null']:.3f}x"
            )
    return 0


def run_component_ablations(
    cal_seeds: tuple[int, ...] = (100, 101),
    test_seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict[str, Any]:
    """Reproducible 5-seed OpC component ablation suite (strictly calibrated on cal_seeds=(100,101))."""
    norm_lrs = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
    ablation_arms: dict[str, Callable[[LandscapeInstance, float], dict[str, Any]]] = {
        "NormMom_Null": lambda inst, lr: run_norm_mom_null(inst, lr=lr),
        "Only_Tail": lambda inst, lr: run_op_c_strouhal_spiral_cheetah(
            inst, lr=lr, enable_tail=True, enable_morph=False, enable_strouhal=False
        ),
        "Only_Morph": lambda inst, lr: run_op_c_strouhal_spiral_cheetah(
            inst, lr=lr, enable_tail=False, enable_morph=True, enable_strouhal=False
        ),
        "Only_Strouhal": lambda inst, lr: run_op_c_strouhal_spiral_cheetah(
            inst, lr=lr, enable_tail=False, enable_morph=False, enable_strouhal=True
        ),
        "Only_Riblet": lambda inst, lr: run_op_c_strouhal_spiral_cheetah(
            inst, lr=lr, enable_tail=False, enable_morph=False, enable_strouhal=False, riblet_perp_scale=0.6
        ),
        "Full_OpC": lambda inst, lr: run_op_c_strouhal_spiral_cheetah(
            inst, lr=lr, enable_tail=True, enable_morph=True, enable_strouhal=True
        ),
    }
    landscapes = [
        ("L1_Rosenbrock_Rot_K1e4", lambda s: make_l1_rosenbrock_rot(s, dim=16, b=400.0, rotate=True)),
        ("L2_Noisy_Saddle_Plateau", lambda s: make_l2_noisy_saddle_plateau(s, dim=16)),
        ("L3A_Sharp_Corner_Shift", lambda s: make_l3a_sharp_corner_shift(s, dim=16)),
        ("L3B_MiniMLP_Spiral", lambda s: make_l3b_minimlp_spiral(s)),
    ]
    out_landscapes: dict[str, Any] = {}
    for lname, builder in landscapes:
        cal_insts = [builder(s) for s in cal_seeds]
        test_insts = [builder(s) for s in test_seeds]
        arm_out: dict[str, Any] = {}
        for aname, fn in ablation_arms.items():
            best_lr = norm_lrs[0]
            best_cal = float("inf")
            for lr in norm_lrs:
                c_scores = [float(fn(ci, lr)["score"]) for ci in cal_insts]
                c_mean = float(np.mean(c_scores)) if all(math.isfinite(x) for x in c_scores) else float("inf")
                if c_mean < best_cal:
                    best_cal = c_mean
                    best_lr = lr
            t_runs = [fn(ti, best_lr) for ti in test_insts]
            t_scores = [float(r["score"]) for r in t_runs]
            fin = [s for s in t_scores if math.isfinite(s)]
            entry: dict[str, Any] = {
                "cal_lr": best_lr,
                "cal_mean": best_cal,
                "test_scores": t_scores,
                "test_mean": float(np.mean(fin)) if len(fin) == len(t_scores) else float("inf"),
                "test_std": float(np.std(fin, ddof=1)) if len(fin) == len(t_scores) and len(fin) > 1 else 0.0,
                "test_median": float(np.median(fin)) if len(fin) == len(t_scores) else float("inf"),
                "n_diverged": len(t_scores) - len(fin),
            }
            if all("extra" in r and "val_acc" in r["extra"] for r in t_runs):
                entry["val_acc_mean"] = float(np.mean([float(r["extra"]["val_acc"]) for r in t_runs]))
            arm_out[aname] = entry
        out_landscapes[lname] = arm_out

    payload = _json_safe(
        {
            "schema": "aletheia.bio_locomotion_ablations.v1",
            "cal_seeds": list(cal_seeds),
            "test_seeds": list(test_seeds),
            "landscapes": out_landscapes,
        }
    )
    det_bytes = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
    payload["deterministic_sha256"] = hashlib.sha256(det_bytes).hexdigest()
    out_path = Path(__file__).resolve().parent / "bio_locomotion_ablations_results.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    if "--ablations-only" in sys.argv:
        ab = run_component_ablations()
        print(f"BIO_ABLATIONS_DONE det_sha256={ab['deterministic_sha256']}")
        raise SystemExit(0)
    raise SystemExit(main())
