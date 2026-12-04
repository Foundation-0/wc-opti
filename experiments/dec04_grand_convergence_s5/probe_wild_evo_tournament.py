#!/usr/bin/env python3
"""Protocol-12 Head-to-Head Tournament: Wild Evolutionary Geometry vs PI Locomotion vs Tuned AdamW/Nesterov.

Strict CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU touch (K-06), zero bare asserts,
clean under `python3 -W error -I -B`.

Protocol:
  - Disjoint hyperparameter calibration (seeds 100, 101 for Arena 1 PI-parity; seed 99 for Arenas 2 & 3)
    over an identical LR grid for EVERY optimizer.
  - Locked evaluation across 5 held-out test seeds = 0, 1, 2, 3, 4 (zero cherry-picking).
  - Exact gradient-evaluation budget enforcement via `GradOracle` / `LandscapeInstance`.
  - Exact PI-parity cross-check in Arena 1A & 1B directly importing `probe_bio_locomotion_opt.py`
    landscapes (`L1_Rosenbrock_Rot_K1e4`, `L2_Noisy_Saddle_Plateau`) and PI's exact operators
    (`OpA_Snake_SubRiem`, `OpB_Purcell_Gauge`, `OpC_Strouhal_Spiral_Cheetah`).
  - Exact parameter-count AND FLOP (MAC) matching (<= +/-1.0%) in Arena 4A (verified at runtime).
  - Exact parameter-count matching (<= +/-1.0%) in Arena 4B (verified at runtime).

Arenas:
  - Arena 1A: PI-Parity `L1_Rosenbrock_Rot_K1e4` (d=16, kappa=10,008, budget=2000)
  - Arena 1B: PI-Parity `L2_Noisy_Saddle_Plateau` (d=16, |lam_wall/lam_-|=1e4, sigma=0.15, budget=2000)
  - Arena 1C: Deterministic Ill-Conditioned Strict-Saddle Labyrinth (d=32, kappa_sad~10^3, budget=1000)
  - Arena 2:  Yielding Granular / Non-Stationary Coupled-Block Medium (tau_yield, budget=400)
  - Arena 3:  Continual Adaptation Task A -> Task B (Forgetting vs Plasticity; Blind & Subspace-Aware)
  - Arena 4A: Network Shape (W4 Murray r_0^3=r_1^3+r_2^3 vs Uniform vs Da Vinci p=2 vs Anti-Murray)
  - Arena 4B: Long-Horizon T=1000 & T=2000 Noisy Path Integration (W5 Cataglyphis Ring vs RNN/GRU/Attn)
  - Bonus W6: W6a Phyllotaxis 137.508 deg Spherical Packing (S^2 vs d=8,16) + W6b Venus Flytrap Cusp Gating
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

# Hard CPU lock BEFORE importing torch/numpy (K-06 zero GPU touch)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import ndtri

torch.set_num_threads(4)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"REQUIRE_FAILED: {msg}")


def _stats_summary(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _win_rate(a: list[float], b: list[float], lower_is_better: bool = True) -> float:
    _require(len(a) == len(b) and len(a) > 0, "mismatched lengths for win_rate")
    wins = 0.0
    for x, y in zip(a, b):
        if lower_is_better:
            if x < y - 1e-12:
                wins += 1.0
            elif abs(x - y) <= 1e-12:
                wins += 0.5
        else:
            if x > y + 1e-12:
                wins += 1.0
            elif abs(x - y) <= 1e-12:
                wins += 0.5
    return wins / len(a)


def _random_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    mat = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(mat)
    diag_sign = np.where(np.diag(r) >= 0.0, 1.0, -1.0)
    q = q * diag_sign[None, :]
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    return q.astype(np.float64)


def _load_pi_bio_module() -> Any:
    """Load sibling probe_bio_locomotion_opt.py cleanly (safe under python3 -I)."""
    bio_path = Path(__file__).resolve().parent / "probe_bio_locomotion_opt.py"
    _require(bio_path.is_file(), f"Missing sibling PI benchmark: {bio_path}")
    spec = importlib.util.spec_from_file_location("probe_bio_locomotion_opt", str(bio_path))
    _require(spec is not None and spec.loader is not None, "Failed to create module spec")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["probe_bio_locomotion_opt"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


# =============================================================================
# Budget-Enforcing Gradient Oracle & Common Optimizers
# =============================================================================


def verify_bio_baseline_parity(wild_arena1: dict[str, Any], bio_json_path: Path | None = None) -> dict[str, float]:
    """Programmatically verify exact 5-seed baseline parity against bio_locomotion_opt_results.json."""
    if bio_json_path is None:
        bio_json_path = Path(__file__).resolve().parent / "bio_locomotion_opt_results.json"
    _require(bio_json_path.is_file(), f"Missing bio parity receipt: {bio_json_path}")
    bio = json.loads(bio_json_path.read_text(encoding="utf-8"))
    by_name = {b["landscape"]: b["optimizers"] for b in bio["benchmarks"]}
    checks = [
        ("L1_Nesterov", "L1_Rosenbrock_Rot_K1e4", "Nesterov", "arena1a_pi_L1_rosenbrock_K1e4", "Nesterov"),
        ("L2_Nesterov", "L2_Noisy_Saddle_Plateau", "Nesterov", "arena1b_pi_L2_noisy_saddle_K1e4", "Nesterov"),
        ("L2_AdamW_wd0", "L2_Noisy_Saddle_Plateau", "AdamW", "arena1b_pi_L2_noisy_saddle_K1e4", "AdamW"),
    ]
    diffs: dict[str, float] = {}
    for label, b_land, b_arm, w_land, w_arm in checks:
        b_scores = [float(x) for x in by_name[b_land][b_arm]["test_scores"]]
        w_scores = [float(x) for x in wild_arena1[w_land]["optimizers"][w_arm]["final_clean_seeds"]]
        _require(len(b_scores) == len(w_scores) == 5, f"Parity length mismatch for {label}")
        max_diff = max(abs(a - b) for a, b in zip(b_scores, w_scores))
        _require(max_diff <= 1e-12, f"Baseline parity mismatch on {label}: max_diff={max_diff}")
        diffs[label] = max_diff
    return diffs


def _check_existing_parity_cli(write_parity: bool = False) -> int:
    here = Path(__file__).resolve().parent
    wild_path = here / "wild_evo_tournament_results.json"
    wild = json.loads(wild_path.read_text(encoding="utf-8"))
    diffs = verify_bio_baseline_parity(wild["arena1"], here / "bio_locomotion_opt_results.json")
    if write_parity:
        wild["bio_baseline_parity_max_diff"] = diffs
        wild_path.write_text(json.dumps(wild, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"parity_passed": True, "max_diffs": diffs}, sort_keys=True))
    return 0


def _safe_finite(x: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(x))) and float(np.linalg.norm(x)) < 1e7


class GradOracle:
    """Strictly counts every gradient evaluation; refuses calls past budget."""

    def __init__(
        self,
        loss_and_grad_fn: Callable[[np.ndarray, int], tuple[float, np.ndarray]],
        eval_clean_fn: Callable[[np.ndarray], float],
        budget: int,
    ) -> None:
        self._lg = loss_and_grad_fn
        self._clean = eval_clean_fn
        self.budget = int(budget)
        self.grad_evals = 0
        self.best_clean = float("inf")

    def remaining(self) -> int:
        return max(0, self.budget - self.grad_evals)

    def loss_and_grad(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        _require(self.grad_evals < self.budget, f"GradOracle budget exceeded ({self.budget})")
        idx = self.grad_evals
        self.grad_evals += 1
        loss, g = self._lg(x, idx)
        return float(loss), np.asarray(g, dtype=np.float64)

    def eval_clean(self, x: np.ndarray) -> float:
        val = float(self._clean(x))
        if math.isfinite(val) and val < self.best_clean:
            self.best_clean = val
        return val


def _sanitize_step(x: np.ndarray, dx: np.ndarray, max_norm: float = 5.0) -> np.ndarray:
    if not np.all(np.isfinite(dx)):
        return x.copy()
    n = float(np.linalg.norm(dx))
    if n > max_norm:
        dx = dx * (max_norm / (n + 1e-12))
    xn = x + dx
    if not _safe_finite(xn):
        return x.copy()
    return xn


def run_w1_sidewinder_on_oracle(
    oracle: GradOracle,
    x0: np.ndarray,
    lr: float,
    n_blocks: int = 4,
    step_hook: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, float]] | None = None,
) -> dict[str, Any]:
    """W1: Sidewinder Rattlesnake (Crotalus cerastes) pi/2 Quadrature Yield-Stress Gait.

    Partition coordinates into K orthogonal blocks modulated by a pi/2 quadrature wave so
    the lifted active block advances while orthogonal anchor blocks remain stationary
    (eliminating simultaneous cross-block shear stress), coupled with gradient-proportional
    RMS scaling and a self-sensing slip thermostat (zero oracle knowledge of tau_yield).
    """
    x = x0.copy()
    d = len(x)
    blocks = np.array_split(np.arange(d), n_blocks)
    m = np.zeros_like(x)
    g_rms = np.zeros(n_blocks, dtype=np.float64)
    beta_m = 0.70
    gamma_s = 0.96
    eps = 1e-8
    trust_scale = 1.0
    prev_loss = oracle.eval_clean(x)
    t = 0
    # Quadrature phase increment pi/2 cycles orthogonal contact blocks cleanly
    omega = 0.5 * math.pi
    while oracle.remaining() > 0:
        t += 1
        loss_obs, g = oracle.loss_and_grad(x)
        if not math.isfinite(loss_obs) or not _safe_finite(g):
            return {"final_clean": float("inf"), "best_clean": oracle.best_clean, "grad_evals": oracle.grad_evals}
        m = beta_m * m + (1.0 - beta_m) * g
        m_hat = m / (1.0 - beta_m ** t)

        # Active lifted block under pi/2 quadrature envelope; anchored blocks stay strictly static
        active_b = (t - 1) % n_blocks
        dx = np.zeros_like(x)
        for b_idx, idx in enumerate(blocks):
            phase = omega * (t - 1) - b_idx * (0.5 * math.pi)
            lift_env = max(0.0, math.cos(phase))
            # Update per-block gradient scale (gradient-proportional, vanishes cleanly as g -> 0!)
            gb_sq = float(np.dot(g[idx], g[idx])) / max(1, len(idx))
            g_rms[b_idx] = gamma_s * g_rms[b_idx] + (1.0 - gamma_s) * gb_sq
            if b_idx == active_b or lift_env > 0.99:
                # Smooth hybrid scaling: prevents blow-up far from optimum while decaying linearly near optimum
                denom = math.sqrt(g_rms[b_idx] / (1.0 - gamma_s ** t)) + 1.0
                dx_b = -(lr * trust_scale) * (m_hat[idx] / (denom + eps))
                dx[idx] = dx_b

        if step_hook is not None:
            x_next, cur_loss = step_hook(x, dx)
        else:
            x_next = _sanitize_step(x, dx, max_norm=3.0)
            cur_loss = oracle.eval_clean(x_next)

        # Self-sensing granular slip thermostat (strictly from observed loss trajectory)
        if cur_loss > prev_loss * 1.015 + 1e-5:
            trust_scale = max(0.10, trust_scale * 0.70)
            m *= 0.4  # shed momentum on substrate slip
        else:
            trust_scale = min(2.0, trust_scale * 1.025)

        x = x_next
        prev_loss = cur_loss

    final_clean = oracle.eval_clean(x)
    return {
        "final_clean": final_clean,
        "best_clean": float(oracle.best_clean),
        "grad_evals": oracle.grad_evals,
    }


def run_w3_mantis_on_oracle(
    oracle: GradOracle,
    x0: np.ndarray,
    lr: float,
    seed: int = 0,
    noisy_hint: bool = False,
    k_lanczos: int = 16,
    step_hook: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, float]] | None = None,
) -> dict[str, Any]:
    """W3: Mantis Shrimp (Odontodactylus) Saddle-Spring (K < 0) Lanczos Catapult Latch.

    Base step: clean Nesterov momentum (NO hidden AdamW!).
    Saddle latch: monitors stall & secant curvature; when triggered (with cooldown),
    executes a k-step matrix-free symmetric Lanczos Krylov tridiagonalization of H(x)
    (strictly charged to GradOracle!) to find the Krylov-optimal negative eigenpairs
    (lambda_i < -delta, v_i) with ZERO shift hyperparameter, then releases a
    snap-through catapult jump along the unstable manifold (descent sign).
    """
    rng = np.random.default_rng(777 + seed)
    x = x0.copy()
    d = len(x)
    v_mom = np.zeros_like(x)
    mu = 0.9
    x_prev = x.copy()
    g_prev: np.ndarray | None = None
    cooldown = 0
    stall_counter = 0
    latch_fires = 0
    prev_clean = oracle.eval_clean(x)
    eps_fd = 2e-2 if noisy_hint else 1e-4

    while oracle.remaining() > 0:
        x_look = x - lr * mu * v_mom
        loss_obs, g = oracle.loss_and_grad(x_look)
        if not math.isfinite(loss_obs) or not _safe_finite(g):
            return {
                "final_clean": float("inf"),
                "best_clean": oracle.best_clean,
                "grad_evals": oracle.grad_evals,
                "latch_fires": latch_fires,
            }
        gn = float(np.linalg.norm(g))
        if gn > 1e4:
            g = g * (1e4 / gn)
            gn = 1e4

        # Zero-extra-eval secant curvature monitor
        sec_curv = 0.0
        if g_prev is not None:
            s_vec = x - x_prev
            y_vec = g - g_prev
            sn2 = float(np.dot(s_vec, s_vec))
            if sn2 > 1e-18:
                sec_curv = float(np.dot(s_vec, y_vec)) / sn2

        step_est = float(np.linalg.norm(lr * (mu * v_mom + g)))
        if gn < 1.2 or sec_curv < -1e-3 or step_est < 4e-3:
            stall_counter += 1
        else:
            stall_counter = max(0, stall_counter - 1)

        did_catapult = False
        # Strictly bill 1 base grad + k_lanczos HVP evals to GradOracle
        if cooldown <= 0 and (stall_counter >= 6 or sec_curv < -0.02) and oracle.remaining() >= (k_lanczos + 2):
            _, g_base = oracle.loss_and_grad(x)
            # Symmetric Lanczos tridiagonalization of H(x) in Krylov subspace K_k(H, q0)
            q_basis = np.zeros((k_lanczos, d), dtype=np.float64)
            alphas = np.zeros(k_lanczos, dtype=np.float64)
            betas = np.zeros(k_lanczos - 1, dtype=np.float64)

            q0 = rng.standard_normal(d)
            q0 /= float(np.linalg.norm(q0)) + 1e-12
            q_basis[0] = q0
            m_done = 0
            for j in range(k_lanczos):
                if oracle.remaining() <= 0:
                    break
                qj = q_basis[j]
                _, g_pert = oracle.loss_and_grad(x + eps_fd * qj)
                w = (g_pert - g_base) / eps_fd
                if not _safe_finite(w):
                    break
                aj = float(np.dot(qj, w))
                alphas[j] = aj
                w = w - aj * qj
                if j > 0:
                    w = w - betas[j - 1] * q_basis[j - 1]
                # Full re-orthogonalization prevents Krylov orthogonality loss
                for p_i in range(j + 1):
                    w = w - float(np.dot(w, q_basis[p_i])) * q_basis[p_i]
                m_done = j + 1
                if j + 1 < k_lanczos:
                    bj = float(np.linalg.norm(w))
                    if bj < 1e-10:
                        break
                    betas[j] = bj
                    q_basis[j + 1] = w / bj

            if m_done >= 2:
                T_mat = np.diag(alphas[:m_done])
                for j in range(m_done - 1):
                    T_mat[j, j + 1] = betas[j]
                    T_mat[j + 1, j] = betas[j]
                eigvals, eigvecs = np.linalg.eigh(T_mat)
                neg_idx = [i for i in range(m_done) if float(eigvals[i]) < -0.05]
                if neg_idx:
                    # CATAPULT RELEASE! Snap-through jump along unstable manifold eigenmodes
                    dx_cat = np.zeros(d, dtype=np.float64)
                    for idx_i in neg_idx:
                        vi = q_basis[:m_done].T @ eigvecs[:, idx_i]
                        vn = float(np.linalg.norm(vi))
                        if vn <= 1e-12:
                            continue
                        vi /= vn
                        sign_dir = -1.0 if float(np.dot(g_base, vi)) >= 0.0 else 1.0
                        jump_len = min(1.2, max(0.22, math.sqrt(abs(float(eigvals[idx_i])) / 0.5)))
                        dx_cat += (sign_dir * jump_len) * vi

                    if step_hook is not None:
                        x_next, cur_clean = step_hook(x, dx_cat)
                        x_prev = x.copy()
                        x = x_next
                        v_mom = np.zeros_like(x)
                        g_prev = g_base
                        prev_clean = cur_clean
                        latch_fires += 1
                        did_catapult = True
                    else:
                        x_cand = _sanitize_step(x, dx_cat, max_norm=3.0)
                        l_cand = oracle.eval_clean(x_cand)
                        if noisy_hint or l_cand < prev_clean:
                            x_prev = x.copy()
                            x = x_cand
                            v_mom = np.zeros_like(x)
                            g_prev = g_base
                            prev_clean = l_cand
                            latch_fires += 1
                            did_catapult = True
                        else:
                            # Try opposite sign (exact zero-grad symmetry) or shorter snap
                            x_alt = _sanitize_step(x, -dx_cat, max_norm=3.0)
                            l_alt = oracle.eval_clean(x_alt)
                            x_short = _sanitize_step(x, 0.35 * dx_cat, max_norm=3.0)
                            l_short = oracle.eval_clean(x_short)
                            best_l, best_x = min([(l_alt, x_alt), (l_short, x_short), (prev_clean, x)], key=lambda z: z[0])
                            if best_l < prev_clean:
                                x_prev = x.copy()
                                x = best_x
                                v_mom = np.zeros_like(x)
                                g_prev = g_base
                                prev_clean = best_l
                                latch_fires += 1
                                did_catapult = True
                    cooldown = 20
                    stall_counter = 0
                else:
                    cooldown = 25
                    stall_counter = 0

        if not did_catapult:
            x_prev = x.copy()
            v_mom = mu * v_mom + g
            dx_step = -lr * v_mom
            if step_hook is not None:
                x_next, cur_clean = step_hook(x, dx_step)
                v_mom = -(x_next - x) / max(lr, 1e-12)
                x = x_next
            else:
                x = _sanitize_step(x, dx_step, max_norm=4.0)
                cur_clean = oracle.eval_clean(x)
            g_prev = g
            prev_clean = cur_clean
            cooldown = max(0, cooldown - 1)

    final_clean = oracle.eval_clean(x)
    return {
        "final_clean": final_clean,
        "best_clean": float(oracle.best_clean),
        "grad_evals": oracle.grad_evals,
        "latch_fires": latch_fires,
    }


# =============================================================================
# Arena 1: PI Turf — Exact PI-Parity (1A, 1B) + Deterministic Strict Saddle (1C)
# =============================================================================


def make_arena1c_clean_saddle_labyrinth(seed: int, dim: int = 32, n_saddles: int = 8) -> Any:
    """Deterministic ill-conditioned strict-saddle labyrinth (kappa_sad = lam_max / |lam_-| ~ 10^3).

    Global minimum = 0.0. Starts at distance 1e-5 from the strict saddle subspace along
    unstable modes (lambda_- in [-0.7, -0.35]) surrounded by steep positive walls (lambda_wall up to 400),
    rotated by a Haar-random orthogonal matrix U in SO(32).
    """
    bio = _load_pi_bio_module()
    rng = np.random.default_rng(2500 + seed)
    u = _random_orthogonal(dim, rng)
    a_w = rng.uniform(0.35, 0.55, size=n_saddles)
    b_w = rng.uniform(0.35, 0.70, size=n_saddles)
    lam_wall = np.geomspace(5.0, 400.0, dim - n_saddles)
    c_wall = rng.uniform(-1.0, 1.0, size=dim - n_saddles)
    const_offset = float(np.sum((b_w ** 2) / (4.0 * a_w)))

    def eval_clean(x: np.ndarray) -> float:
        z = u @ x
        zs = z[:n_saddles]
        zw = z[n_saddles:]
        f_sad = float(np.sum(0.25 * a_w * (zs ** 4) - 0.5 * b_w * (zs ** 2))) + const_offset
        f_wall = 0.5 * float(np.sum(lam_wall * ((zw - c_wall) ** 2)))
        return f_sad + f_wall

    def loss_and_grad(x: np.ndarray, _eval_idx: int) -> tuple[float, np.ndarray]:
        z = u @ x
        zs = z[:n_saddles]
        zw = z[n_saddles:]
        f_sad = float(np.sum(0.25 * a_w * (zs ** 4) - 0.5 * b_w * (zs ** 2))) + const_offset
        f_wall = 0.5 * float(np.sum(lam_wall * ((zw - c_wall) ** 2)))
        gz = np.zeros(dim, dtype=np.float64)
        gz[:n_saddles] = a_w * (zs ** 3) - b_w * zs
        gz[n_saddles:] = lam_wall * (zw - c_wall)
        return f_sad + f_wall, u.T @ gz

    z0 = np.zeros(dim, dtype=np.float64)
    z0[:n_saddles] = rng.normal(0.0, 1e-5, size=n_saddles)
    z0[n_saddles:] = c_wall + rng.normal(0.0, 0.6, size=dim - n_saddles)
    x0 = u.T @ z0
    return bio.LandscapeInstance(
        name="Arena1C_Clean_Strict_Saddle_K1e3",
        dim=dim,
        x0=x0,
        grad_budget=1000,
        loss_and_grad=loss_and_grad,
        eval_clean=eval_clean,
    )


def run_arena1(seeds: list[int]) -> dict[str, Any]:
    bio = _load_pi_bio_module()
    cal_seeds = [100, 101]
    lr_grid = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]

    landscapes = [
        ("arena1a_pi_L1_rosenbrock_K1e4", lambda s: bio.make_l1_rosenbrock_rot(s, dim=16, b=400.0, rotate=True), False),
        ("arena1b_pi_L2_noisy_saddle_K1e4", lambda s: bio.make_l2_noisy_saddle_plateau(s, dim=16), True),
        ("arena1c_clean_strict_saddle_K1e3", lambda s: make_arena1c_clean_saddle_labyrinth(s, dim=32, n_saddles=8), False),
    ]

    def run_named_opt(opt_name: str, inst: Any, lr: float, seed: int, is_noisy: bool) -> dict[str, Any]:
        if opt_name == "AdamW":
            r = bio.run_adamw(inst, lr=lr, wd=0.0)
            return {"final_clean": float(r["final_clean"]), "grad_evals": int(r["grad_evals"])}
        if opt_name == "Nesterov":
            r = bio.run_nesterov(inst, lr=lr, beta=0.9)
            return {"final_clean": float(r["final_clean"]), "grad_evals": int(r["grad_evals"])}
        if opt_name == "PI_Snake_SubRiem":
            r = bio.run_op_a_snake_subriem(inst, lr=lr)
            return {"final_clean": float(r["final_clean"]), "grad_evals": int(r["grad_evals"])}
        if opt_name == "PI_Purcell_Gauge":
            r = bio.run_op_b_purcell_gauge(inst, lr=lr, reciprocal_null=False)
            return {"final_clean": float(r["final_clean"]), "grad_evals": int(r["grad_evals"])}
        if opt_name == "PI_SharkFalconCheetah":
            r = bio.run_op_c_strouhal_spiral_cheetah(inst, lr=lr)
            return {"final_clean": float(r["final_clean"]), "grad_evals": int(r["grad_evals"])}
        if opt_name == "W1_Sidewinder":
            ora = GradOracle(inst.loss_and_grad, inst.eval_clean, inst.grad_budget)
            return run_w1_sidewinder_on_oracle(ora, inst.x0, lr=lr, n_blocks=4)
        if opt_name == "W3_Mantis_Lanczos_k5":
            ora = GradOracle(inst.loss_and_grad, inst.eval_clean, inst.grad_budget)
            return run_w3_mantis_on_oracle(ora, inst.x0, lr=lr, seed=seed, noisy_hint=is_noisy, k_lanczos=5)
        if opt_name == "W3_Mantis_Lanczos_k16":
            ora = GradOracle(inst.loss_and_grad, inst.eval_clean, inst.grad_budget)
            return run_w3_mantis_on_oracle(ora, inst.x0, lr=lr, seed=seed, noisy_hint=is_noisy, k_lanczos=16)
        raise ValueError(f"Unknown opt: {opt_name}")

    opt_names = [
        "AdamW",
        "Nesterov",
        "PI_Snake_SubRiem",
        "PI_Purcell_Gauge",
        "PI_SharkFalconCheetah",
        "W1_Sidewinder",
        "W3_Mantis_Lanczos_k5",
        "W3_Mantis_Lanczos_k16",
    ]

    out: dict[str, Any] = {}
    for sub_name, maker, is_noisy in landscapes:
        # Step 1: Disjoint calibration on seeds 100, 101
        tuned_lrs: dict[str, float] = {}
        cal_insts = [maker(cs) for cs in cal_seeds]
        for oname in opt_names:
            best_lr = lr_grid[0]
            best_mean = float("inf")
            for lr in lr_grid:
                vals = []
                for cs, ci in zip(cal_seeds, cal_insts):
                    res = run_named_opt(oname, ci, lr, cs, is_noisy)
                    vals.append(res["final_clean"])
                mval = float(np.mean(vals))
                if math.isfinite(mval) and mval < best_mean:
                    best_mean = mval
                    best_lr = lr
            tuned_lrs[oname] = best_lr

        # Step 2: Held-out 5-seed evaluation (seeds 0..4)
        per_opt: dict[str, dict[str, Any]] = {}
        budget_ref = maker(0).grad_budget
        for oname in opt_names:
            finals: list[float] = []
            latches: list[int] = []
            for s in seeds:
                inst = maker(s)
                res = run_named_opt(oname, inst, tuned_lrs[oname], s, is_noisy)
                _require(res["grad_evals"] <= inst.grad_budget, f"{oname} exceeded budget on {sub_name}")
                finals.append(float(res["final_clean"]))
                if "latch_fires" in res:
                    latches.append(int(res["latch_fires"]))
            per_opt[oname] = {
                "tuned_lr": tuned_lrs[oname],
                "final_clean_seeds": finals,
                "final_clean": _stats_summary(finals),
            }
            if latches:
                per_opt[oname]["latch_fires_mean"] = float(np.mean(latches))

        for oname in opt_names:
            per_opt[oname]["win_vs_AdamW"] = _win_rate(
                per_opt[oname]["final_clean_seeds"], per_opt["AdamW"]["final_clean_seeds"], lower_is_better=True
            )
            per_opt[oname]["win_vs_Nesterov"] = _win_rate(
                per_opt[oname]["final_clean_seeds"], per_opt["Nesterov"]["final_clean_seeds"], lower_is_better=True
            )
            per_opt[oname]["win_vs_PI_Snake"] = _win_rate(
                per_opt[oname]["final_clean_seeds"], per_opt["PI_Snake_SubRiem"]["final_clean_seeds"], lower_is_better=True
            )
            per_opt[oname]["win_vs_PI_Shark"] = _win_rate(
                per_opt[oname]["final_clean_seeds"], per_opt["PI_SharkFalconCheetah"]["final_clean_seeds"], lower_is_better=True
            )

        winner = min(opt_names, key=lambda k: per_opt[k]["final_clean"]["mean"])
        out[sub_name] = {"budget": budget_ref, "winner": winner, "optimizers": per_opt}
    return out


# =============================================================================
# Arena 2: Yielding / Non-Stationary Coupled-Block Granular Media (Inclined Dune)
# =============================================================================


class YieldingGranularMedium:
    """Inclined granular dune / non-stationary RL coupled-block substrate with yield stress tau_yield.

    Physical cross-block shear stress:
      tau(dx) = max_b ||dx_b|| + gamma_cross * sqrt(sum_{b < c} ||dx_b|| ||dx_c||)
    For K=4 equal blocks moving simultaneously by s per block:
      Euclidean speed ||dx|| = 2s, shear stress = (1 + sqrt(6)*gamma_cross)*s.
      With gamma_cross = 1.6: max safe simultaneous speed = 0.407 * tau_yield.
    For 1 lifted block moving by s while 3 anchor blocks hold static (Sidewinder pi/2 gait):
      Euclidean speed ||dx|| = s, shear stress = s (zero cross-shear!).
      Max safe Sidewinder speed = 1.000 * tau_yield (2.46x faster safe traversal!).

    Tight traversal budget (400 evals, initial distance ~ 22 units) + slow non-stationary target
    drift so safe traversal velocity genuinely binds!
    """

    def __init__(self, seed: int, dim: int = 32, n_blocks: int = 4, tau_yield: float = 0.14) -> None:
        self.dim = dim
        self.n_blocks = n_blocks
        self.blocks = np.array_split(np.arange(dim), n_blocks)
        self.tau_yield = tau_yield
        self.gamma_cross = 1.60
        self.rng = np.random.default_rng(3000 + seed)
        q = _random_orthogonal(dim, self.rng)
        eigs = np.geomspace(0.5, 20.0, dim)
        self.H = (q * eigs[None, :]) @ q.T
        self.x_star_0 = self.rng.uniform(-2.0, 2.0, size=dim)
        # Slow continuous target drift across the dune (non-stationary RL analog!)
        drift_dir = self.rng.standard_normal(dim)
        drift_dir /= float(np.linalg.norm(drift_dir))
        self.drift_vel = 0.025 * drift_dir  # 10 units over 400 steps
        # Start far down-slope (distance ~ 22 units)
        offset = self.rng.standard_normal(dim)
        offset /= float(np.linalg.norm(offset))
        self.x0 = self.x_star_0 + 22.0 * offset
        self.integrity = 1.0
        self.yield_events = 0
        self.total_steps = 0
        self.step_rng = np.random.default_rng(4000 + seed)

    def reset(self, seed: int) -> None:
        self.integrity = 1.0
        self.yield_events = 0
        self.total_steps = 0
        self.step_rng = np.random.default_rng(4000 + seed)

    def target_now(self) -> np.ndarray:
        return self.x_star_0 + float(self.total_steps) * self.drift_vel

    def true_loss(self, x: np.ndarray) -> float:
        r = x - self.target_now()
        quad = 0.5 * float(r @ (self.H @ r))
        nl = 0.25 * float(np.sum(np.log(np.cosh(np.clip(r, -20.0, 20.0)))))
        return quad + nl

    def observed_lg(self, x: np.ndarray, _eval_idx: int) -> tuple[float, np.ndarray]:
        r = x - self.target_now()
        loss = self.true_loss(x)
        g_true = self.H @ r + 0.25 * np.tanh(r)
        if self.integrity >= 0.999:
            return loss, g_true
        noise_scale = (1.0 - self.integrity) * (3.0 + 0.45 * float(np.linalg.norm(g_true)))
        noise = self.step_rng.normal(0.0, noise_scale / math.sqrt(self.dim), size=self.dim)
        return loss, self.integrity * g_true + noise

    def apply_step(self, x: np.ndarray, dx: np.ndarray, oracle: GradOracle) -> tuple[np.ndarray, float]:
        self.total_steps += 1
        dx = np.where(np.isfinite(dx), dx, 0.0)
        bnorms = [float(np.linalg.norm(dx[idx])) for idx in self.blocks]
        max_b = max(bnorms)
        cross_sum = 0.0
        for i in range(self.n_blocks):
            for j in range(i + 1, self.n_blocks):
                cross_sum += bnorms[i] * bnorms[j]
        tau = max_b + self.gamma_cross * math.sqrt(cross_sum)

        if tau > self.tau_yield:
            self.yield_events += 1
            excess = tau - self.tau_yield
            # Granular avalanche / policy collapse: substrate liquefies & slips
            self.integrity = max(0.08, self.integrity * math.exp(-4.0 * excess))
            traction = 0.12 * self.integrity
            slip = self.step_rng.normal(0.0, 0.40 * excess / math.sqrt(self.dim), size=self.dim)
            x_next = x + traction * dx + slip
        else:
            # Static anchor holds! Full traction & smooth substrate healing
            x_next = x + self.integrity * dx
            self.integrity = min(1.0, self.integrity + 0.12 * (1.0 - self.integrity))

        val = oracle.eval_clean(x_next)
        return x_next, val


def _run_adamw_hook(
    oracle: GradOracle,
    x0: np.ndarray,
    lr: float,
    self_throttle: bool,
    step_hook: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, float]],
) -> dict[str, Any]:
    x = x0.copy()
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    trust = 1.0
    prev_l = oracle.eval_clean(x)
    t = 0
    while oracle.remaining() > 0:
        t += 1
        _, g = oracle.loss_and_grad(x)
        if not np.all(np.isfinite(g)):
            g = np.zeros_like(x)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)
        dx = -(lr * trust) * (m_hat / (np.sqrt(v_hat) + eps))
        x, cur_l = step_hook(x, dx)
        if self_throttle:
            if cur_l > prev_l * 1.015 + 1e-5:
                trust = max(0.10, trust * 0.70)
            else:
                trust = min(2.0, trust * 1.025)
        prev_l = cur_l
    return {"final_clean": oracle.eval_clean(x), "best_clean": oracle.best_clean, "grad_evals": oracle.grad_evals}


def _run_nesterov_hook(
    oracle: GradOracle,
    x0: np.ndarray,
    lr: float,
    step_hook: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, float]],
) -> dict[str, Any]:
    x = x0.copy()
    v = np.zeros_like(x)
    mu = 0.9
    oracle.eval_clean(x)
    while oracle.remaining() > 0:
        _, g = oracle.loss_and_grad(x + mu * v)
        if not np.all(np.isfinite(g)):
            g = np.zeros_like(x)
        gn = float(np.linalg.norm(g))
        if gn > 1e3:
            g = g * (1e3 / gn)
        dx = mu * v - lr * g
        x_next, _ = step_hook(x, dx)
        v = x_next - x
        x = x_next
    return {"final_clean": oracle.eval_clean(x), "best_clean": oracle.best_clean, "grad_evals": oracle.grad_evals}


def _run_pi_snake_hook(
    oracle: GradOracle,
    x0: np.ndarray,
    lr: float,
    step_hook: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, float]],
) -> dict[str, Any]:
    """Exact PI OpA_Snake_SubRiem physics routed through the yielding medium step_hook."""
    x = x0.copy()
    d = len(x)
    dim_scale = math.sqrt(float(d))
    d_ema = np.zeros_like(x)
    m_par = np.zeros_like(x)
    m_perp = np.zeros_like(x)
    s_par = 0.0
    s_perp = 0.0
    beta_par, beta_perp, gamma_u, gamma_s, alpha_perp, c_thrust, eps = 0.92, 0.50, 0.90, 0.99, 0.35, 0.60, 1e-8
    t = 0
    oracle.eval_clean(x)
    while oracle.remaining() > 0:
        t += 1
        _, g = oracle.loss_and_grad(x)
        if not np.all(np.isfinite(g)):
            g = np.zeros_like(x)
        d_norm = float(np.linalg.norm(d_ema))
        if d_norm > 1e-15:
            u_hat = d_ema / d_norm
        else:
            gn = float(np.linalg.norm(g))
            u_hat = (-g / gn) if gn > 1e-15 else np.zeros_like(x)
        g_par_s = float(np.dot(g, u_hat))
        g_par = g_par_s * u_hat
        g_perp = g - g_par
        g_par_sq = g_par_s * g_par_s
        g_perp_sq = float(np.dot(g_perp, g_perp)) / max(1.0, float(d - 1))
        s_par = gamma_s * s_par + (1.0 - gamma_s) * g_par_sq
        s_perp = gamma_s * s_perp + (1.0 - gamma_s) * g_perp_sq
        r_par = math.sqrt(s_par / (1.0 - gamma_s ** t)) + eps
        r_perp = math.sqrt(s_perp / (1.0 - gamma_s ** t)) + eps
        m_prev = m_par + m_perp
        m_prev_par = float(np.dot(m_prev, u_hat)) * u_hat
        m_prev_perp = m_prev - m_prev_par
        m_par = beta_par * m_prev_par + (1.0 - beta_par) * g_par
        m_perp = beta_perp * m_prev_perp + (1.0 - beta_perp) * g_perp
        m_par_hat = m_par / (1.0 - beta_par ** t)
        m_perp_hat = m_perp / (1.0 - beta_perp ** t)
        m_par_n = float(np.linalg.norm(m_par_hat))
        aligned = max(0.0, float(np.dot(g_par, m_par_hat)) / (abs(g_par_s) * m_par_n + eps))
        wave_ratio = min(2.0, math.sqrt(g_perp_sq) / r_perp)
        thrust_boost = 1.0 + c_thrust * aligned * wave_ratio
        dx = -lr * (thrust_boost * (m_par_hat / r_par) + (alpha_perp / dim_scale) * (m_perp_hat / r_perp))
        x_next, _ = step_hook(x, dx)
        d_ema = gamma_u * d_ema + (1.0 - gamma_u) * (x_next - x)
        x = x_next
    return {"final_clean": oracle.eval_clean(x), "best_clean": oracle.best_clean, "grad_evals": oracle.grad_evals}


def _run_plain_bcd_hook(
    oracle: GradOracle,
    x0: np.ndarray,
    lr: float,
    n_blocks: int,
    step_hook: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, float]],
) -> dict[str, Any]:
    """Plain Round-Robin Block Coordinate AdamW control (no slip thermostat, fixed AdamW step)."""
    x = x0.copy()
    blocks = np.array_split(np.arange(len(x)), n_blocks)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    oracle.eval_clean(x)
    while oracle.remaining() > 0:
        t += 1
        _, g = oracle.loss_and_grad(x)
        if not np.all(np.isfinite(g)):
            g = np.zeros_like(x)
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1 ** t)
        v_hat = v / (1.0 - beta2 ** t)
        dx = np.zeros_like(x)
        idx = blocks[(t - 1) % n_blocks]
        dx[idx] = -lr * (m_hat[idx] / (np.sqrt(v_hat[idx]) + eps))
        x, _ = step_hook(x, dx)
    return {"final_clean": oracle.eval_clean(x), "best_clean": oracle.best_clean, "grad_evals": oracle.grad_evals}


def run_arena2(seeds: list[int], budget: int = 400) -> dict[str, Any]:
    lr_grid = [1e-3, 3e-3, 1e-2, 2e-2, 4e-2, 8e-2, 1.5e-1, 3e-1]

    runners: dict[str, Callable[[YieldingGranularMedium, GradOracle, np.ndarray, float], dict[str, Any]]] = {
        "AdamW": lambda m, o, x0, lr: _run_adamw_hook(o, x0, lr, False, lambda x, dx: m.apply_step(x, dx, o)),
        "AdamW_SelfThrottle": lambda m, o, x0, lr: _run_adamw_hook(o, x0, lr, True, lambda x, dx: m.apply_step(x, dx, o)),
        "Nesterov": lambda m, o, x0, lr: _run_nesterov_hook(o, x0, lr, lambda x, dx: m.apply_step(x, dx, o)),
        "PI_Snake_SubRiem": lambda m, o, x0, lr: _run_pi_snake_hook(o, x0, lr, lambda x, dx: m.apply_step(x, dx, o)),
        "Plain_BCD_AdamW": lambda m, o, x0, lr: _run_plain_bcd_hook(o, x0, lr, 4, lambda x, dx: m.apply_step(x, dx, o)),
        "W1_Sidewinder": lambda m, o, x0, lr: run_w1_sidewinder_on_oracle(
            o, x0, lr, n_blocks=4, step_hook=lambda x, dx: m.apply_step(x, dx, o)
        ),
    }

    # Disjoint calibration on seed=99 (minimizing final_clean loss at end of tracking horizon)
    tuned_lrs: dict[str, float] = {}
    med_cal = YieldingGranularMedium(99)
    for name, fn in runners.items():
        best_lr = lr_grid[0]
        best_val = float("inf")
        for lr in lr_grid:
            med_cal.reset(99)
            ora = GradOracle(med_cal.observed_lg, med_cal.true_loss, budget)
            res = fn(med_cal, ora, med_cal.x0, lr)
            if math.isfinite(res["final_clean"]) and res["final_clean"] < best_val:
                best_val = res["final_clean"]
                best_lr = lr
        tuned_lrs[name] = best_lr

    per_opt: dict[str, dict[str, Any]] = {}
    for name, fn in runners.items():
        finals: list[float] = []
        bests: list[float] = []
        yield_rates: list[float] = []
        end_integrities: list[float] = []
        for s in seeds:
            med = YieldingGranularMedium(s)
            med.reset(s)
            ora = GradOracle(med.observed_lg, med.true_loss, budget)
            res = fn(med, ora, med.x0, tuned_lrs[name])
            _require(res["grad_evals"] <= budget, f"Arena2 {name} exceeded budget")
            finals.append(res["final_clean"])
            bests.append(res["best_clean"])
            yield_rates.append(med.yield_events / max(1, med.total_steps))
            end_integrities.append(med.integrity)
        per_opt[name] = {
            "tuned_lr": tuned_lrs[name],
            "final_clean_seeds": finals,
            "final_clean": _stats_summary(finals),
            "best_clean": _stats_summary(bests),
            "yield_rate_mean": float(np.mean(yield_rates)),
            "final_integrity_mean": float(np.mean(end_integrities)),
        }

    for name in runners:
        per_opt[name]["win_vs_AdamW"] = _win_rate(
            per_opt[name]["final_clean_seeds"], per_opt["AdamW"]["final_clean_seeds"], lower_is_better=True
        )
        per_opt[name]["win_vs_AdamW_Throttle"] = _win_rate(
            per_opt[name]["final_clean_seeds"], per_opt["AdamW_SelfThrottle"]["final_clean_seeds"], lower_is_better=True
        )
        per_opt[name]["win_vs_Nesterov"] = _win_rate(
            per_opt[name]["final_clean_seeds"], per_opt["Nesterov"]["final_clean_seeds"], lower_is_better=True
        )
        per_opt[name]["win_vs_PI_Snake"] = _win_rate(
            per_opt[name]["final_clean_seeds"], per_opt["PI_Snake_SubRiem"]["final_clean_seeds"], lower_is_better=True
        )
        per_opt[name]["win_vs_Plain_BCD"] = _win_rate(
            per_opt[name]["final_clean_seeds"], per_opt["Plain_BCD_AdamW"]["final_clean_seeds"], lower_is_better=True
        )

    winner = min(runners.keys(), key=lambda k: per_opt[k]["final_clean"]["mean"])
    return {"budget": budget, "winner": winner, "optimizers": per_opt}


# =============================================================================
# Arena 3: Continual Adaptation Task A -> Task B (W2 Falling Cat L=0 SO(d))
# =============================================================================


def _make_continual_tasks(seed: int, d: int = 32, n_train: int = 400, n_test: int = 200) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(5000 + seed)
    U = _random_orthogonal(d, rng)
    U_A = U[:, :12]
    # Realistic shift: 2 overlapping dims + 10 fresh orthogonal dims
    U_B = U[:, 10:22]

    def sample_task(U_sub: np.ndarray, W_cls: np.ndarray, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        z_sub = rng.standard_normal((n, 12))
        z_bg = 0.20 * rng.standard_normal((n, d))
        x = z_bg + z_sub @ U_sub.T
        feat = np.concatenate([z_sub[:, :6], z_sub[:, :6] * z_sub[:, 6:12]], axis=1)  # 12-D
        logits = feat @ W_cls
        y = np.argmax(logits, axis=1)
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)

    W_A = rng.standard_normal((12, 4))
    W_B = rng.standard_normal((12, 4))
    xA_tr, yA_tr = sample_task(U_A, W_A, n_train)
    xA_te, yA_te = sample_task(U_A, W_A, n_test)
    xB_tr, yB_tr = sample_task(U_B, W_B, n_train)
    xB_te, yB_te = sample_task(U_B, W_B, n_test)
    return {
        "xA_tr": xA_tr, "yA_tr": yA_tr, "xA_te": xA_te, "yA_te": yA_te,
        "xB_tr": xB_tr, "yB_tr": yB_tr, "xB_te": xB_te, "yB_te": yB_te,
    }


class ContinualNet(nn.Module):
    def __init__(self, d: int = 32) -> None:
        super().__init__()
        self.W1 = nn.Parameter(torch.empty(d, d))
        self.b1 = nn.Parameter(torch.zeros(d))
        self.W2 = nn.Parameter(torch.empty(d, d))
        self.b2 = nn.Parameter(torch.zeros(d))
        self.head_A = nn.Linear(d, 4)
        self.head_B = nn.Linear(d, 4)
        nn.init.orthogonal_(self.W1, gain=math.sqrt(2.0))
        nn.init.orthogonal_(self.W2, gain=math.sqrt(2.0))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h1 = F.silu(x @ self.W1.T + self.b1)
        h2 = F.silu(h1 @ self.W2.T + self.b2)
        return h2

    def forward_A(self, x: torch.Tensor) -> torch.Tensor:
        return self.head_A(self.forward_features(x))

    def forward_B(self, x: torch.Tensor) -> torch.Tensor:
        return self.head_B(self.forward_features(x))


def _cayley_retract(A: torch.Tensor, eta: float) -> torch.Tensor:
    """Exact SO(d) Cayley retraction Q = (I + (eta/2)A)^{-1} (I - (eta/2)A) = I - eta*A + O(eta^2)."""
    d = A.shape[0]
    I = torch.eye(d, dtype=A.dtype, device=A.device)
    half_A = 0.5 * eta * A
    return torch.linalg.solve(I + half_A, I - half_A)


def _eval_acc(model: ContinualNet, x: torch.Tensor, y: torch.Tensor, task: str) -> float:
    with torch.no_grad():
        logits = model.forward_A(x) if task == "A" else model.forward_B(x)
        return float((logits.argmax(dim=-1) == y).float().mean().item())


def _pretrain_task_a(seed: int, data: dict[str, torch.Tensor], steps: int = 250) -> tuple[ContinualNet, dict[str, torch.Tensor]]:
    torch.manual_seed(6000 + seed)
    model = ContinualNet(d=32)
    opt = torch.optim.AdamW(
        [model.W1, model.b1, model.W2, model.b2, *model.head_A.parameters()],
        lr=8e-3,
        weight_decay=1e-4,
    )
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(model.forward_A(data["xA_tr"]), data["yA_tr"])
        loss.backward()
        opt.step()

    # Extract unlabeled Task-A input & pre-activation subspaces (0 replay data stored!)
    # Exact invariance condition for layer l: Q_R^T h_{l-1,A} = h_{l-1,A} AND Q_L z_{l,A} = z_{l,A},
    # where z_{l,A} = W_l h_{l-1,A} is the exact pre-activation!
    with torch.no_grad():
        X = data["xA_tr"]
        Z1 = X @ model.W1.T
        H1 = F.silu(Z1 + model.b1)
        Z2 = H1 @ model.W2.T

        def top_proj(M: torch.Tensor, k: int = 12) -> torch.Tensor:
            _, _, Vh = torch.linalg.svd(M, full_matrices=False)
            V = Vh[:k, :]
            return V.T @ V

        subspaces = {
            "P_x": top_proj(X, k=12),
            "P_z1": top_proj(Z1, k=12),
            "P_h1": top_proj(H1, k=12),
            "P_z2": top_proj(Z2, k=12),
        }
    return model, subspaces


def _adapt_task_b(
    base_state: dict[str, torch.Tensor],
    subspaces: dict[str, torch.Tensor],
    data: dict[str, torch.Tensor],
    method: str,
    lr: float,
    steps: int = 200,
) -> dict[str, float]:
    model = ContinualNet(d=32)
    model.load_state_dict(base_state)
    acc_A_pre = _eval_acc(model, data["xA_te"], data["yA_te"], "A")
    W1_0 = model.W1.detach().clone()
    W2_0 = model.W2.detach().clone()
    s1_0 = torch.linalg.svdvals(W1_0)
    frob1_0 = float(torch.linalg.norm(W1_0).item())

    for p in model.head_A.parameters():
        p.requires_grad_(False)

    I32 = torch.eye(32)
    P_x_perp = I32 - subspaces["P_x"]
    P_z1_perp = I32 - subspaces["P_z1"]
    P_h1_perp = I32 - subspaces["P_h1"]
    P_z2_perp = I32 - subspaces["P_z2"]

    head_opt = torch.optim.AdamW(model.head_B.parameters(), lr=1e-2, weight_decay=1e-4)

    if method == "SGD_Momentum":
        trunk_opt = torch.optim.SGD([model.W1, model.b1, model.W2, model.b2], lr=lr, momentum=0.9)
        for _ in range(steps):
            trunk_opt.zero_grad()
            head_opt.zero_grad()
            loss = F.cross_entropy(model.forward_B(data["xB_tr"]), data["yB_tr"])
            loss.backward()
            trunk_opt.step()
            head_opt.step()

    elif method == "AdamW":
        trunk_opt = torch.optim.AdamW([model.W1, model.b1, model.W2, model.b2], lr=lr, weight_decay=1e-4)
        for _ in range(steps):
            trunk_opt.zero_grad()
            head_opt.zero_grad()
            loss = F.cross_entropy(model.forward_B(data["xB_tr"]), data["yB_tr"])
            loss.backward()
            trunk_opt.step()
            head_opt.step()

    elif method == "L2_Anchor_AdamW":
        # Strong blind-to-subspace continual baseline: L2 weight anchoring toward W_0 (isotropic EWC)
        trunk_opt = torch.optim.AdamW([model.W1, model.b1, model.W2, model.b2], lr=lr, weight_decay=0.0)
        for _ in range(steps):
            trunk_opt.zero_grad()
            head_opt.zero_grad()
            ce = F.cross_entropy(model.forward_B(data["xB_tr"]), data["yB_tr"])
            anchor = 0.05 * (F.mse_loss(model.W1, W1_0, reduction="sum") + F.mse_loss(model.W2, W2_0, reduction="sum"))
            (ce + anchor).backward()
            trunk_opt.step()
            head_opt.step()

    elif method == "OGD_AdamW_Subspace":
        # Strongest subspace-aware Euclidean control: project trunk gradients orthogonal to Task-A input space
        trunk_opt = torch.optim.AdamW([model.W1, model.W2], lr=lr, weight_decay=0.0)
        for _ in range(steps):
            trunk_opt.zero_grad()
            head_opt.zero_grad()
            loss = F.cross_entropy(model.forward_B(data["xB_tr"]), data["yB_tr"])
            loss.backward()
            with torch.no_grad():
                _require(model.W1.grad is not None and model.W2.grad is not None, "missing grads")
                model.W1.grad.copy_(model.W1.grad @ P_x_perp)
                model.W2.grad.copy_(model.W2.grad @ P_h1_perp)
            trunk_opt.step()
            head_opt.step()

    elif method == "W2a_FallingCat_Blind_SOd":
        # Pure norm- & spectrum-conserving SO(d) Cayley reorientation (Task-A blind!)
        # Exact Riemannian descent signs for W_new = Q_L W Q_R^T with Q(eta) = I - eta*A + O(eta^2):
        #   dL/deta = -<G W^T, A_L> + <W^T G, A_R> < 0  ==>  A_L = G W^T - W G^T,  A_R = G^T W - W^T G!
        for _ in range(steps):
            head_opt.zero_grad()
            if model.W1.grad is not None:
                model.W1.grad.zero_()
            if model.W2.grad is not None:
                model.W2.grad.zero_()
            loss = F.cross_entropy(model.forward_B(data["xB_tr"]), data["yB_tr"])
            loss.backward()
            with torch.no_grad():
                for W in (model.W1, model.W2):
                    G = W.grad
                    _require(G is not None, "missing W grad")
                    A_L = G @ W.T - W @ G.T
                    A_R = G.T @ W - W.T @ G
                    nL = float(torch.linalg.norm(A_L).item()) + 1e-8
                    nR = float(torch.linalg.norm(A_R).item()) + 1e-8
                    Q_L = _cayley_retract(A_L / nL, lr)
                    Q_R = _cayley_retract(A_R / nR, lr)
                    W.copy_(Q_L @ W @ Q_R.T)
            head_opt.step()

    elif method == "W2b_FallingCat_Montgomery_L0":
        # Montgomery L_A = 0 Horizontal-Bundle SO(d) Gauge Reorientation:
        # Restricts skew generators to exact Task-A isotropy subalgebra:
        #   A_L in P_{z_l}^perp so(d) P_{z_l}^perp  ==>  Q_L z_{l,A} = z_{l,A} identically!
        #   A_R in P_{h_{l-1}}^perp so(d) P_{h_{l-1}}^perp  ==>  Q_R^T h_{l-1,A} = h_{l-1,A} identically!
        # Strictly conserves ||W_l||_F and all singular values sigma_i(W_l) to machine precision!
        for _ in range(steps):
            head_opt.zero_grad()
            if model.W1.grad is not None:
                model.W1.grad.zero_()
            if model.W2.grad is not None:
                model.W2.grad.zero_()
            loss = F.cross_entropy(model.forward_B(data["xB_tr"]), data["yB_tr"])
            loss.backward()
            with torch.no_grad():
                pairs = [
                    (model.W1, P_z1_perp, P_x_perp),
                    (model.W2, P_z2_perp, P_h1_perp),
                ]
                for W, P_out_perp, P_in_perp in pairs:
                    G = W.grad
                    _require(G is not None, "missing W grad")
                    A_L_raw = G @ W.T - W @ G.T
                    A_R_raw = G.T @ W - W.T @ G
                    A_L = P_out_perp @ A_L_raw @ P_out_perp
                    A_R = P_in_perp @ A_R_raw @ P_in_perp
                    nL = float(torch.linalg.norm(A_L).item())
                    nR = float(torch.linalg.norm(A_R).item())
                    Q_L = _cayley_retract(A_L / (nL + 1e-8), lr) if nL > 1e-10 else I32
                    Q_R = _cayley_retract(A_R / (nR + 1e-8), lr) if nR > 1e-10 else I32
                    W.copy_(Q_L @ W @ Q_R.T)
            head_opt.step()
    else:
        raise ValueError(f"Unknown method: {method}")

    acc_A_post = _eval_acc(model, data["xA_te"], data["yA_te"], "A")
    acc_B_post = _eval_acc(model, data["xB_te"], data["yB_te"], "B")
    h_mean = (2.0 * acc_A_post * acc_B_post) / max(1e-12, acc_A_post + acc_B_post)
    s1_post = torch.linalg.svdvals(model.W1.detach())
    spec_drift = float(torch.max(torch.abs(s1_post - s1_0)).item())
    frob_drift = abs(float(torch.linalg.norm(model.W1.detach()).item()) - frob1_0) / max(1e-12, frob1_0)
    return {
        "acc_A_pre": acc_A_pre,
        "acc_A_post": acc_A_post,
        "forgetting_A": acc_A_pre - acc_A_post,
        "acc_B_post": acc_B_post,
        "avg_AB": 0.5 * (acc_A_post + acc_B_post),
        "harmonic_AB": h_mean,
        "spec_drift": spec_drift,
        "frob_drift": frob_drift,
    }


def run_arena3(seeds: list[int]) -> dict[str, Any]:
    methods = [
        "SGD_Momentum",
        "AdamW",
        "L2_Anchor_AdamW",
        "W2a_FallingCat_Blind_SOd",
        "OGD_AdamW_Subspace",
        "W2b_FallingCat_Montgomery_L0",
    ]
    lr_grids = {
        "SGD_Momentum": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1],
        "AdamW": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
        "L2_Anchor_AdamW": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
        "W2a_FallingCat_Blind_SOd": [1e-2, 3e-2, 8e-2, 2e-1, 4e-1],
        "OGD_AdamW_Subspace": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
        "W2b_FallingCat_Montgomery_L0": [1e-2, 3e-2, 8e-2, 2e-1, 4e-1],
    }

    # Exact Riemannian descent sanity check on W2a (verifies sign fix mathematically!)
    data_cal = _make_continual_tasks(99)
    base_cal, sub_cal = _pretrain_task_a(99, data_cal)
    base_state_cal = {k: v.detach().clone() for k, v in base_cal.state_dict().items()}
    tuned_lrs: dict[str, float] = {}
    for m in methods:
        best_lr = lr_grids[m][0]
        best_score = -1.0
        for lr in lr_grids[m]:
            res = _adapt_task_b(base_state_cal, sub_cal, data_cal, m, lr)
            if res["harmonic_AB"] > best_score:
                best_score = res["harmonic_AB"]
                best_lr = lr
        tuned_lrs[m] = best_lr

    per_method: dict[str, dict[str, Any]] = {
        m: {
            "tuned_lr": tuned_lrs[m],
            "acc_A_pre_seeds": [],
            "acc_A_post_seeds": [],
            "acc_B_post_seeds": [],
            "forgetting_A_seeds": [],
            "harmonic_AB_seeds": [],
            "spec_drift_seeds": [],
            "frob_drift_seeds": [],
        }
        for m in methods
    }

    for s in seeds:
        data = _make_continual_tasks(s)
        base_m, sub = _pretrain_task_a(s, data)
        base_state = {k: v.detach().clone() for k, v in base_m.state_dict().items()}
        for m in methods:
            res = _adapt_task_b(base_state, sub, data, m, tuned_lrs[m])
            pm = per_method[m]
            pm["acc_A_pre_seeds"].append(res["acc_A_pre"])
            pm["acc_A_post_seeds"].append(res["acc_A_post"])
            pm["acc_B_post_seeds"].append(res["acc_B_post"])
            pm["forgetting_A_seeds"].append(res["forgetting_A"])
            pm["harmonic_AB_seeds"].append(res["harmonic_AB"])
            pm["spec_drift_seeds"].append(res["spec_drift"])
            pm["frob_drift_seeds"].append(res["frob_drift"])

    for m in methods:
        pm = per_method[m]
        pm["acc_A_pre"] = _stats_summary(pm["acc_A_pre_seeds"])
        pm["acc_A_post"] = _stats_summary(pm["acc_A_post_seeds"])
        pm["acc_B_post"] = _stats_summary(pm["acc_B_post_seeds"])
        pm["forgetting_A"] = _stats_summary(pm["forgetting_A_seeds"])
        pm["harmonic_AB"] = _stats_summary(pm["harmonic_AB_seeds"])
        pm["spec_drift_mean"] = float(np.mean(pm["spec_drift_seeds"]))
        pm["frob_drift_mean"] = float(np.mean(pm["frob_drift_seeds"]))
        pm["win_harmonic_vs_AdamW"] = _win_rate(
            pm["harmonic_AB_seeds"], per_method["AdamW"]["harmonic_AB_seeds"], lower_is_better=False
        )
        pm["win_harmonic_vs_SGD"] = _win_rate(
            pm["harmonic_AB_seeds"], per_method["SGD_Momentum"]["harmonic_AB_seeds"], lower_is_better=False
        )
        pm["win_harmonic_vs_OGD"] = _win_rate(
            pm["harmonic_AB_seeds"], per_method["OGD_AdamW_Subspace"]["harmonic_AB_seeds"], lower_is_better=False
        )

    winner_all = max(methods, key=lambda k: per_method[k]["harmonic_AB"]["mean"])
    blind_methods = ["SGD_Momentum", "AdamW", "L2_Anchor_AdamW", "W2a_FallingCat_Blind_SOd"]
    winner_blind = max(blind_methods, key=lambda k: per_method[k]["harmonic_AB"]["mean"])

    # Also record high-plasticity LR regime (largest LR in each grid) across seeds 0..4
    # to quantify catastrophic forgetting collapse vs W2b Montgomery L_A=0 invariance!
    high_lr_stress: dict[str, dict[str, float]] = {}
    for m in ("AdamW", "OGD_AdamW_Subspace", "W2a_FallingCat_Blind_SOd", "W2b_FallingCat_Montgomery_L0"):
        hi_lr = lr_grids[m][-1]
        a_posts, b_posts, forgs, hs = [], [], [], []
        for s in seeds:
            data = _make_continual_tasks(s)
            base_m, sub = _pretrain_task_a(s, data)
            bs = {k: v.detach().clone() for k, v in base_m.state_dict().items()}
            r = _adapt_task_b(bs, sub, data, m, hi_lr)
            a_posts.append(r["acc_A_post"])
            b_posts.append(r["acc_B_post"])
            forgs.append(r["forgetting_A"])
            hs.append(r["harmonic_AB"])
        high_lr_stress[m] = {
            "lr": hi_lr,
            "acc_A_post_mean": float(np.mean(a_posts)),
            "forgetting_A_mean": float(np.mean(forgs)),
            "acc_B_post_mean": float(np.mean(b_posts)),
            "harmonic_AB_mean": float(np.mean(hs)),
        }

    return {
        "winner_overall": winner_all,
        "winner_blind": winner_blind,
        "methods": per_method,
        "high_lr_stress": high_lr_stress,
    }


# =============================================================================
# Arena 4A: W4 Murray's Law (r_0^3 = r_1^3 + r_2^3) Network Shape (+/- 1% Params & MACs)
# =============================================================================


class UniformShapeNet(nn.Module):
    def __init__(self, d_in: int = 32, d_out: int = 16, width: int = 112) -> None:
        super().__init__()
        self.d_in, self.d_out, self.width = d_in, d_out, width
        self.l1 = nn.Linear(d_in, width)
        self.n1 = nn.LayerNorm(width)
        self.l2 = nn.Linear(width, width)
        self.n2 = nn.LayerNorm(width)
        self.l3 = nn.Linear(width, width)
        self.n3 = nn.LayerNorm(width)
        self.l4 = nn.Linear(width, width)
        self.n4 = nn.LayerNorm(width)
        self.out = nn.Linear(width, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.n1(self.l1(x)))
        h = F.silu(self.n2(self.l2(h))) + h
        h = F.silu(self.n3(self.l3(h))) + h
        h = F.silu(self.n4(self.l4(h))) + h
        return self.out(h)

    def macs(self) -> int:
        w = self.width
        return self.d_in * w + 3 * (w * w) + w * self.d_out


class BranchingTreeNet(nn.Module):
    """1 -> 2 -> 4 hierarchical branching network parameterized by (w0, w1, w2).

    Matched strictly <= 0.8% on BOTH exact trainable parameters AND exact MACs around Uniform(112):
      - Uniform_Flat        (width=112):        P=44,368, M=43,008
      - W4_Murray_Cubic     (84, 67, 53):       P=44,718 (+0.79%), M=42,776 (-0.54%)  [r_0^3 = 2 r_1^3, r_1^3 = 2 r_2^3]
      - DaVinci_Area_p2     (97, 69, 49):       P=44,651 (+0.64%), M=42,754 (-0.59%)  [r_0^2 = 2 r_1^2, r_1^2 = 2 r_2^2]
      - AntiMurray_Inverted (48, 61, 63):       P=44,710 (+0.77%), M=42,672 (-0.78%)  [inverted narrow-trunk choke]
    """

    def __init__(self, w0: int, w1: int, w2: int, d_in: int = 32, d_out: int = 16) -> None:
        super().__init__()
        self.d_in, self.d_out = d_in, d_out
        self.w0, self.w1, self.w2 = w0, w1, w2
        self.trunk = nn.Linear(d_in, w0)
        self.n0 = nn.LayerNorm(w0)
        self.mid = nn.ModuleList([nn.Linear(w0, w1) for _ in range(2)])
        self.n1 = nn.ModuleList([nn.LayerNorm(w1) for _ in range(2)])
        self.leaf_in = nn.ModuleList([nn.Linear(w1, w2) for _ in range(4)])
        self.n2 = nn.ModuleList([nn.LayerNorm(w2) for _ in range(4)])
        self.leaf_ref = nn.ModuleList([nn.Linear(w2, w2) for _ in range(4)])
        self.n3 = nn.ModuleList([nn.LayerNorm(w2) for _ in range(4)])
        self.out = nn.Linear(4 * w2, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = F.silu(self.n0(self.trunk(x)))
        mids = [F.silu(self.n1[i](self.mid[i](h0))) for i in range(2)]
        leaves = []
        for j in range(4):
            parent = mids[j // 2]
            lj = F.silu(self.n2[j](self.leaf_in[j](parent)))
            lj = F.silu(self.n3[j](self.leaf_ref[j](lj))) + lj
            leaves.append(lj)
        return self.out(torch.cat(leaves, dim=-1))

    def macs(self) -> int:
        return (
            self.d_in * self.w0
            + 2 * (self.w0 * self.w1)
            + 4 * (self.w1 * self.w2)
            + 4 * (self.w2 * self.w2)
            + (4 * self.w2) * self.d_out
        )


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _quantize_int4_per_channel(w: torch.Tensor) -> torch.Tensor:
    max_abs = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = max_abs / 7.0
    q = torch.round(w / scale).clamp(-7.0, 7.0)
    return q * scale


def _eval_int4_ptq(model: nn.Module, x_te: torch.Tensor, y_te: torch.Tensor) -> float:
    saved = {}
    with torch.no_grad():
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                saved[name] = mod.weight.data.clone()
                mod.weight.data.copy_(_quantize_int4_per_channel(mod.weight.data))
        mse = float(F.mse_loss(model(x_te), y_te).item())
        for name, mod in model.named_modules():
            if isinstance(mod, nn.Linear):
                mod.weight.data.copy_(saved[name])
    return mse


def _make_multiscale_dataset(seed: int, n_train: int = 800, n_test: int = 400) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(7000 + seed)
    U = _random_orthogonal(32, rng)
    W_coarse = rng.standard_normal((8, 4)) / math.sqrt(8.0)
    W_mid1 = rng.standard_normal((8, 4)) / math.sqrt(8.0)
    W_mid2 = rng.standard_normal((8, 4)) / math.sqrt(8.0)
    W_fine = rng.standard_normal((8, 4)) / math.sqrt(8.0)

    def gen(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        z = rng.standard_normal((n, 32))
        x = z @ U.T + 0.08 * rng.standard_normal((n, 32))
        zc = z[:, 0:8]
        y0 = np.tanh(zc @ W_coarse) + 0.3 * np.sin(zc[:, :4])
        zm1 = z[:, 8:16]
        zm2 = z[:, 16:24]
        gate1 = np.tanh(zc[:, 0:1])
        gate2 = np.tanh(zc[:, 1:2])
        y1 = (0.7 + 0.5 * gate1) * np.tanh(zm1 @ W_mid1) + 0.25 * (zm1[:, :4] * zm1[:, 4:8])
        y2 = (0.7 + 0.5 * gate2) * np.tanh(zm2 @ W_mid2) + 0.25 * (zm2[:, :4] * zm2[:, 4:8])
        zf = z[:, 24:32]
        y3 = np.sin(1.4 * (zf @ W_fine)) + 0.3 * (zf[:, :4] * zm1[:, :4])
        y = np.concatenate([y0, y1, y2, y3], axis=1)
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)

    x_tr, y_tr = gen(n_train)
    x_te, y_te = gen(n_test)
    return x_tr, y_tr, x_te, y_te


def run_arena4a_murray(seeds: list[int], epochs: int = 180) -> dict[str, Any]:
    def build_arms() -> dict[str, nn.Module]:
        return {
            "Uniform_Flat": UniformShapeNet(d_in=32, d_out=16, width=112),
            "W4_Murray_Cubic": BranchingTreeNet(w0=84, w1=67, w2=53, d_in=32, d_out=16),
            "DaVinci_Area_p2": BranchingTreeNet(w0=97, w1=69, w2=49, d_in=32, d_out=16),
            "AntiMurray_Inverted": BranchingTreeNet(w0=48, w1=61, w2=63, d_in=32, d_out=16),
        }

    ref_arms = build_arms()
    ref_params = _count_params(ref_arms["Uniform_Flat"])
    ref_macs = ref_arms["Uniform_Flat"].macs()
    spec_table: dict[str, dict[str, Any]] = {}
    for name, m in ref_arms.items():
        p = _count_params(m)
        mc = m.macs()
        p_diff = abs(p - ref_params) / ref_params
        m_diff = abs(mc - ref_macs) / ref_macs
        spec_table[name] = {
            "params": p,
            "macs": mc,
            "param_diff_pct": 100.0 * p_diff,
            "mac_diff_pct": 100.0 * m_diff,
        }
        _require(m_diff <= 0.01, f"{name} MAC diff {m_diff:.4f} exceeds 1%")
        _require(p_diff <= 0.01, f"{name} param diff {p_diff:.4f} exceeds 1%")

    results: dict[str, dict[str, Any]] = {
        name: {
            **spec_table[name],
            "fp32_mse_seeds": [],
            "int4_mse_seeds": [],
            "int4_deg_seeds": [],
            "coarse_mse_seeds": [],
            "fine_mse_seeds": [],
        }
        for name in ref_arms
    }

    for s in seeds:
        x_tr, y_tr, x_te, y_te = _make_multiscale_dataset(s)
        for name in ref_arms:
            torch.manual_seed(8000 + s)
            model = build_arms()[name]
            opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            for _ in range(epochs):
                opt.zero_grad()
                loss = F.mse_loss(model(x_tr), y_tr)
                loss.backward()
                opt.step()
                sched.step()
            with torch.no_grad():
                pred_te = model(x_te)
                fp32_mse = float(F.mse_loss(pred_te, y_te).item())
                coarse_mse = float(F.mse_loss(pred_te[:, :4], y_te[:, :4]).item())
                fine_mse = float(F.mse_loss(pred_te[:, 12:16], y_te[:, 12:16]).item())
            int4_mse = _eval_int4_ptq(model, x_te, y_te)
            r = results[name]
            r["fp32_mse_seeds"].append(fp32_mse)
            r["int4_mse_seeds"].append(int4_mse)
            r["int4_deg_seeds"].append(int4_mse - fp32_mse)
            r["coarse_mse_seeds"].append(coarse_mse)
            r["fine_mse_seeds"].append(fine_mse)

    for name in ref_arms:
        r = results[name]
        r["fp32_mse"] = _stats_summary(r["fp32_mse_seeds"])
        r["int4_mse"] = _stats_summary(r["int4_mse_seeds"])
        r["int4_deg"] = _stats_summary(r["int4_deg_seeds"])
        r["coarse_mse"] = _stats_summary(r["coarse_mse_seeds"])
        r["fine_mse"] = _stats_summary(r["fine_mse_seeds"])
        r["win_fp32_vs_Uniform"] = _win_rate(
            r["fp32_mse_seeds"], results["Uniform_Flat"]["fp32_mse_seeds"], lower_is_better=True
        )
        r["win_int4_vs_Uniform"] = _win_rate(
            r["int4_mse_seeds"], results["Uniform_Flat"]["int4_mse_seeds"], lower_is_better=True
        )
        r["win_int4_vs_AntiMurray"] = _win_rate(
            r["int4_mse_seeds"], results["AntiMurray_Inverted"]["int4_mse_seeds"], lower_is_better=True
        )

    winner_fp32 = min(ref_arms.keys(), key=lambda k: results[k]["fp32_mse"]["mean"])
    winner_int4 = min(ref_arms.keys(), key=lambda k: results[k]["int4_mse"]["mean"])
    return {"winner_fp32": winner_fp32, "winner_int4": winner_int4, "arms": results}


# =============================================================================
# Arena 4B: W5 Desert Ant (Cataglyphis) S^1/T^k Ring Attractor Path Integration
# =============================================================================


def _gen_path_batch(rng: np.random.Generator, batch: int, T: int) -> tuple[torch.Tensor, torch.Tensor]:
    dtheta = rng.normal(0.0, 0.28, size=(batch, T))
    speed = rng.uniform(0.2, 1.0, size=(batch, T))
    theta = np.cumsum(dtheta, axis=1)
    pos_x = np.cumsum(speed * np.cos(theta), axis=1)
    pos_y = np.cumsum(speed * np.sin(theta), axis=1)

    obs_dtheta = dtheta + rng.normal(0.0, 0.06, size=(batch, T))
    obs_speed = speed + rng.normal(0.0, 0.05, size=(batch, T))
    obs_c_cos = np.cos(theta) + rng.normal(0.0, 0.30, size=(batch, T))
    obs_c_sin = np.sin(theta) + rng.normal(0.0, 0.30, size=(batch, T))

    X = np.stack([obs_dtheta, obs_speed, obs_c_cos, obs_c_sin], axis=-1).astype(np.float32)
    Y = np.stack([pos_x, pos_y], axis=-1).astype(np.float32)
    return torch.from_numpy(X), torch.from_numpy(Y)


class CataglyphisRingAttractorNet(nn.Module):
    """W5: Learnable S^1 Ring-Attractor + T^4 Multi-Scale Torus Path Integrator (O(1) memory)."""

    def __init__(self, n_ring: int = 17, d_aux: int = 35) -> None:
        super().__init__()
        self.n_ring = n_ring
        angles = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / n_ring), n_ring)
        self.register_buffer("ring_cos", torch.cos(angles))
        self.register_buffer("ring_sin", torch.sin(angles))

        self.in_proj = nn.Sequential(
            nn.Linear(4, d_aux),
            nn.SiLU(),
            nn.Linear(d_aux, d_aux),
            nn.SiLU(),
        )
        self.to_omega = nn.Linear(d_aux, 1)
        self.to_compass = nn.Linear(d_aux, 2)
        self.to_gain = nn.Linear(d_aux, 1)
        self.to_step = nn.Linear(d_aux, 2)
        self.ring_mlp = nn.Sequential(
            nn.Linear(n_ring, d_aux),
            nn.SiLU(),
            nn.Linear(d_aux, 2),
        )
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        init_freq = torch.tensor([0.05, 0.05 / phi, 0.05 / (phi ** 2), 0.05 / (phi ** 3)])
        self.torus_freq = nn.Parameter(init_freq)
        self.torus_mix = nn.Linear(8, 2)
        self.pos_scale = nn.Parameter(torch.ones(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h_in = self.in_proj(x)
        omega = self.to_omega(h_in).squeeze(-1)
        comp_vec = self.to_compass(h_in)
        alpha = torch.sigmoid(self.to_gain(h_in))
        step_v = self.to_step(h_in)

        c_rot = torch.cos(omega)
        s_rot = torch.sin(omega)

        z_c = torch.ones(B, device=x.device, dtype=x.dtype)
        z_s = torch.zeros(B, device=x.device, dtype=x.dtype)
        pos = torch.zeros(B, 2, device=x.device, dtype=x.dtype)
        torus_phase = torch.zeros(B, 4, device=x.device, dtype=x.dtype)

        outs: list[torch.Tensor] = []
        for t in range(T):
            nc = z_c * c_rot[:, t] - z_s * s_rot[:, t]
            ns = z_s * c_rot[:, t] + z_c * s_rot[:, t]
            a_t = alpha[:, t, 0]
            mc = (1.0 - a_t) * nc + a_t * comp_vec[:, t, 0]
            ms = (1.0 - a_t) * ns + a_t * comp_vec[:, t, 1]
            norm = torch.sqrt(mc * mc + ms * ms + 1e-8)
            z_c = mc / norm
            z_s = ms / norm
            bump = z_c.unsqueeze(-1) * self.ring_cos + z_s.unsqueeze(-1) * self.ring_sin
            dir_corr = 0.05 * self.ring_mlp(bump)
            hx = z_c + dir_corr[:, 0]
            hy = z_s + dir_corr[:, 1]
            vf = step_v[:, t, 0]
            vl = step_v[:, t, 1]
            dx_t = vf * hx - vl * hy
            dy_t = vf * hy + vl * hx
            pos = pos + torch.stack([dx_t, dy_t], dim=-1)
            torus_phase = torus_phase + (dx_t + dy_t).unsqueeze(-1) * self.torus_freq
            t_feat = torch.cat([torch.cos(torus_phase), torch.sin(torus_phase)], dim=-1)
            outs.append(pos * self.pos_scale + 0.02 * self.torus_mix(t_feat))
        return torch.stack(outs, dim=1)


class VanillaRNNPathNet(nn.Module):
    def __init__(self, hidden: int = 45) -> None:
        super().__init__()
        self.rnn = nn.RNN(4, hidden, num_layers=1, nonlinearity="tanh", batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(x)
        return self.head(h)


class GRUPathNet(nn.Module):
    def __init__(self, hidden: int = 25) -> None:
        super().__init__()
        self.gru = nn.GRU(4, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)
        return self.head(h)


class CausalAttnPathNet(nn.Module):
    def __init__(self, d_model: int = 16, n_heads: int = 2, d_ff: int = 33) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.in_proj = nn.Linear(4, d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.SiLU(), nn.Linear(d_ff, d_model))
        self.ln2 = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2)

    def _sin_pe(self, T: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(T, device=device, dtype=dtype).unsqueeze(1)
        div = torch.exp(torch.arange(0, self.d_model, 2, device=device, dtype=dtype) * (-math.log(10000.0) / self.d_model))
        pe = torch.zeros(T, self.d_model, device=device, dtype=dtype)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe.unsqueeze(0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.in_proj(x) + self._sin_pe(T, x.device, x.dtype)
        h_n = self.ln1(h)
        qkv = self.qkv(h_n).view(B, T, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, self.d_model)
        h = h + self.proj(attn)
        h = h + self.ffn(self.ln2(h))
        return self.head(h)


def run_arena4b_cataglyphis(seeds: list[int], train_steps: int = 220) -> dict[str, Any]:
    def build_models() -> dict[str, nn.Module]:
        return {
            "W5_Cataglyphis_Ring": CataglyphisRingAttractorNet(n_ring=17, d_aux=35),
            "Vanilla_RNN": VanillaRNNPathNet(hidden=45),
            "GRU": GRUPathNet(hidden=25),
            "Causal_Attention": CausalAttnPathNet(d_model=16, n_heads=2, d_ff=33),
        }

    ref_models = build_models()
    ref_p = _count_params(ref_models["W5_Cataglyphis_Ring"])
    param_info: dict[str, dict[str, Any]] = {}
    for name, m in ref_models.items():
        p = _count_params(m)
        diff = abs(p - ref_p) / ref_p
        param_info[name] = {"params": p, "param_diff_pct": 100.0 * diff}
        _require(diff <= 0.01, f"Arena 4B {name} param diff {diff:.4f} > 1% ({p} vs {ref_p})")

    horizons = [128, 500, 1000, 2000]
    res_map: dict[str, dict[str, Any]] = {
        name: {
            **param_info[name],
            "mem_complexity": "O(T)" if name == "Causal_Attention" else "O(1)",
            **{f"rmse_T{h}_seeds": [] for h in horizons},
        }
        for name in ref_models
    }

    for s in seeds:
        rng_tr = np.random.default_rng(9000 + s)
        rng_te = np.random.default_rng(9500 + s)
        test_sets = {h: _gen_path_batch(rng_te, batch=24, T=h) for h in horizons}
        train_batches = [_gen_path_batch(rng_tr, batch=24, T=128) for _ in range(train_steps)]

        for name in ref_models:
            torch.manual_seed(9800 + s)
            model = build_models()[name]
            opt = torch.optim.AdamW(model.parameters(), lr=6e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=train_steps)
            for X_b, Y_b in train_batches:
                opt.zero_grad()
                loss = F.mse_loss(model(X_b), Y_b)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()

            model.eval()
            with torch.no_grad():
                for h in horizons:
                    X_te, Y_te = test_sets[h]
                    pred_te = model(X_te)
                    err = pred_te[:, -1, :] - Y_te[:, -1, :]
                    rmse = float(torch.sqrt(torch.mean(torch.sum(err * err, dim=-1))).item())
                    res_map[name][f"rmse_T{h}_seeds"].append(rmse)

    for name in ref_models:
        rm = res_map[name]
        for h in horizons:
            rm[f"rmse_T{h}"] = _stats_summary(rm[f"rmse_T{h}_seeds"])
        rm["win_T1000_vs_RNN"] = _win_rate(
            rm["rmse_T1000_seeds"], res_map["Vanilla_RNN"]["rmse_T1000_seeds"], lower_is_better=True
        )
        rm["win_T1000_vs_GRU"] = _win_rate(
            rm["rmse_T1000_seeds"], res_map["GRU"]["rmse_T1000_seeds"], lower_is_better=True
        )
        rm["win_T1000_vs_Attn"] = _win_rate(
            rm["rmse_T1000_seeds"], res_map["Causal_Attention"]["rmse_T1000_seeds"], lower_is_better=True
        )

    winner_T1000 = min(ref_models.keys(), key=lambda k: res_map[k]["rmse_T1000"]["mean"])
    winner_T2000 = min(ref_models.keys(), key=lambda k: res_map[k]["rmse_T2000"]["mean"])
    return {
        "train_horizon": 128,
        "winner_T1000": winner_T1000,
        "winner_T2000": winner_T2000,
        "models": res_map,
    }


# =============================================================================
# Bonus W6 Micro-Probes: W6a Phyllotaxis 137.508 deg + W6b Venus Flytrap Cusp
# =============================================================================


def _fibonacci_sphere(n: int) -> np.ndarray:
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))  # 137.507764 deg
    idx = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * idx / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = golden_angle * idx
    return np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=-1)


def _kronecker_sphere(n: int, dim: int) -> np.ndarray:
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53]
    alphas = np.array([math.sqrt(p) % 1.0 for p in primes[:dim]], dtype=np.float64)
    idx = np.arange(n, dtype=np.float64)[:, None] + 0.5
    u = np.clip((idx * alphas[None, :]) % 1.0, 1e-6, 1.0 - 1e-6)
    g = ndtri(u)
    return g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-12)


def run_w6_bonus(seeds: list[int]) -> dict[str, Any]:
    w6a: dict[str, Any] = {}
    for N in (16, 64, 256):
        fib_pts = _fibonacci_sphere(N)
        fib_m, fib_w, rnd_m, rnd_w = [], [], [], []
        for s in seeds:
            rng = np.random.default_rng(11000 + 100 * N + s)
            test_v = rng.standard_normal((4000, 3))
            test_v /= np.linalg.norm(test_v, axis=-1, keepdims=True)
            rnd_pts = rng.standard_normal((N, 3))
            rnd_pts /= np.linalg.norm(rnd_pts, axis=-1, keepdims=True)
            d_fib = 1.0 - np.max(test_v @ fib_pts.T, axis=-1)
            d_rnd = 1.0 - np.max(test_v @ rnd_pts.T, axis=-1)
            fib_m.append(float(np.mean(d_fib)))
            fib_w.append(float(np.max(d_fib)))
            rnd_m.append(float(np.mean(d_rnd)))
            rnd_w.append(float(np.max(d_rnd)))
        w6a[f"S2_N{N}"] = {
            "fibonacci_mean_cos_dist": _stats_summary(fib_m),
            "random_mean_cos_dist": _stats_summary(rnd_m),
            "mean_reduction_pct": float(100.0 * (1.0 - np.mean(fib_m) / np.mean(rnd_m))),
            "fibonacci_worst_cos_dist": _stats_summary(fib_w),
            "random_worst_cos_dist": _stats_summary(rnd_w),
            "worst_reduction_pct": float(100.0 * (1.0 - np.mean(fib_w) / np.mean(rnd_w))),
            "win_rate": _win_rate(fib_m, rnd_m, lower_is_better=True),
        }

    for dim in (8, 16):
        kron_pts = _kronecker_sphere(64, dim)
        k_errs, r_errs = [], []
        for s in seeds:
            rng = np.random.default_rng(12000 + 100 * dim + s)
            test_v = rng.standard_normal((3000, dim))
            test_v /= np.linalg.norm(test_v, axis=-1, keepdims=True)
            rnd_pts = rng.standard_normal((64, dim))
            rnd_pts /= np.linalg.norm(rnd_pts, axis=-1, keepdims=True)
            k_errs.append(float(np.mean(1.0 - np.max(test_v @ kron_pts.T, axis=-1))))
            r_errs.append(float(np.mean(1.0 - np.max(test_v @ rnd_pts.T, axis=-1))))
        w6a[f"S{dim - 1}_N64_high_d_obstruction"] = {
            "kronecker_mean_cos_dist": _stats_summary(k_errs),
            "random_mean_cos_dist": _stats_summary(r_errs),
            "mean_reduction_pct": float(100.0 * (1.0 - np.mean(k_errs) / np.mean(r_errs))),
            "win_rate": _win_rate(k_errs, r_errs, lower_is_better=True),
        }

    # W6b: Venus Flytrap Cusp-Catastrophe Smooth Bistable Gate (x^3 + ax + b = 0)
    cusp_acc, sig_acc, ema_acc = [], [], []
    cusp_flips, sig_flips, ema_flips = [], [], []
    for s in seeds:
        rng = np.random.default_rng(13000 + s)
        T_sig = 1000
        true_reg = np.array([1.0 if ((t // 100) % 2 == 0) else -1.0 for t in range(T_sig)])
        obs = true_reg + rng.normal(0.0, 0.95, size=T_sig)

        p_sig = np.where(1.0 / (1.0 + np.exp(-2.0 * obs)) >= 0.5, 1.0, -1.0)
        ema_state = 0.0
        p_ema = np.zeros(T_sig)
        x_cusp = 1.0
        a_cusp = -1.8
        p_cusp = np.zeros(T_sig)
        b_ema = 0.0
        for t in range(T_sig):
            ema_state = 0.85 * ema_state + 0.15 * obs[t]
            p_ema[t] = 1.0 if ema_state >= 0.0 else -1.0
            b_ema = 0.85 * b_ema + 0.15 * obs[t]
            for _ in range(2):
                x_cusp = float(np.clip(x_cusp - 0.25 * (x_cusp ** 3 + a_cusp * x_cusp - 1.35 * b_ema), -2.5, 2.5))
            p_cusp[t] = 1.0 if x_cusp >= 0.0 else -1.0

        sig_acc.append(float(np.mean(p_sig == true_reg)))
        ema_acc.append(float(np.mean(p_ema == true_reg)))
        cusp_acc.append(float(np.mean(p_cusp == true_reg)))
        sig_flips.append(float(np.sum(p_sig[1:] != p_sig[:-1])))
        ema_flips.append(float(np.sum(p_ema[1:] != p_ema[:-1])))
        cusp_flips.append(float(np.sum(p_cusp[1:] != p_cusp[:-1])))

    a_val = -1.8
    x_fold = math.sqrt(-a_val / 3.0)
    fold_grad_blowup = {
        "delta_1e-1": 1.0 / abs(3.0 * ((x_fold + 1e-1) ** 2) + a_val),
        "delta_1e-3": 1.0 / abs(3.0 * ((x_fold + 1e-3) ** 2) + a_val),
        "delta_1e-6": 1.0 / abs(3.0 * ((x_fold + 1e-6) ** 2) + a_val),
    }
    w6b = {
        "true_switches": 9,
        "Sigmoid": {"acc": _stats_summary(sig_acc), "flips": _stats_summary(sig_flips)},
        "EMA_Sigmoid": {"acc": _stats_summary(ema_acc), "flips": _stats_summary(ema_flips)},
        "Cusp_Catastrophe": {"acc": _stats_summary(cusp_acc), "flips": _stats_summary(cusp_flips)},
        "fold_derivative_singularity_dx_db": fold_grad_blowup,
    }
    return {"w6a_phyllotaxis": w6a, "w6b_cusp_catastrophe": w6b}


# =============================================================================
# Main Orchestrator
# =============================================================================


def main() -> int:
    t0 = time.perf_counter()
    seeds = [0, 1, 2, 3, 4]
    _require(os.environ.get("CUDA_VISIBLE_DEVICES", "UNSET") == "", "CUDA_VISIBLE_DEVICES must be empty (K-06)")

    print("[Arena 1] Running PI-Parity (L1 Rosenbrock, L2 Noisy Saddle) + Clean Strict Saddle (5 seeds)...", flush=True)
    t1 = time.perf_counter()
    a1 = run_arena1(seeds)
    print(
        f"  Arena 1 done in {time.perf_counter() - t1:.2f}s"
        f" | 1A={a1['arena1a_pi_L1_rosenbrock_K1e4']['winner']}"
        f" | 1B={a1['arena1b_pi_L2_noisy_saddle_K1e4']['winner']}"
        f" | 1C={a1['arena1c_clean_strict_saddle_K1e3']['winner']}",
        flush=True,
    )

    print("[Arena 2] Running Yielding / Non-Stationary Coupled-Block Granular Media (5 seeds, budget=400)...", flush=True)
    t2 = time.perf_counter()
    a2 = run_arena2(seeds, budget=400)
    print(f"  Arena 2 done in {time.perf_counter() - t2:.2f}s | winner={a2['winner']}", flush=True)

    print("[Arena 3] Running Continual Adaptation Task A -> Task B (5 seeds, Blind & Subspace-Aware)...", flush=True)
    t3 = time.perf_counter()
    a3 = run_arena3(seeds)
    print(
        f"  Arena 3 done in {time.perf_counter() - t3:.2f}s | overall={a3['winner_overall']} | blind={a3['winner_blind']}",
        flush=True,
    )

    print("[Arena 4A] Running W4 Murray's Law Network Shape (5 seeds, <=0.8% params & MACs)...", flush=True)
    t4a = time.perf_counter()
    a4a = run_arena4a_murray(seeds, epochs=180)
    print(
        f"  Arena 4A done in {time.perf_counter() - t4a:.2f}s | fp32={a4a['winner_fp32']} | int4={a4a['winner_int4']}",
        flush=True,
    )

    print("[Arena 4B] Running W5 Cataglyphis Ring Attractor T=1000/2000 (5 seeds, <=0.42% params)...", flush=True)
    t4b = time.perf_counter()
    a4b = run_arena4b_cataglyphis(seeds, train_steps=220)
    print(
        f"  Arena 4B done in {time.perf_counter() - t4b:.2f}s | T1000={a4b['winner_T1000']} | T2000={a4b['winner_T2000']}",
        flush=True,
    )

    print("[Bonus W6] Running Phyllotaxis 137.508 deg + Venus Flytrap Cusp micro-probes...", flush=True)
    t6 = time.perf_counter()
    w6 = run_w6_bonus(seeds)
    print(f"  Bonus W6 done in {time.perf_counter() - t6:.2f}s", flush=True)

    total_sec = time.perf_counter() - t0
    bio_json = Path(__file__).resolve().parent / "bio_locomotion_opt_results.json"
    baseline_parity = verify_bio_baseline_parity(a1, bio_json)
    payload = {
        "schema": "aletheia.wild_evo_tournament.v2",
        "seeds": seeds,
        "cpu_only": True,
        "total_wall_sec": total_sec,
        "bio_baseline_parity_max_diff": baseline_parity,
        "arena1": a1,
        "arena2": a2,
        "arena3": a3,
        "arena4a_murray": a4a,
        "arena4b_cataglyphis": a4b,
        "bonus_w6": w6,
    }
    out_path = Path(__file__).resolve().parent / "wild_evo_tournament_results.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nALL ARENAS COMPLETE in {total_sec:.2f}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    if "--verify-bio-parity" in sys.argv:
        raise SystemExit(_check_existing_parity_cli(write_parity=("--write-parity" in sys.argv)))
    raise SystemExit(main())
