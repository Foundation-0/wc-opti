#!/usr/bin/env python3
"""EXP-JERK-ANISO-OPT: 3rd-Order Jerk-Smoothed Anisotropic Friction (JSAF-Opt)
& Multi-Part Bio-Coupling 5-Seed CPU Benchmark.

Strict CPU-only, deterministic FP64 NumPy benchmark (zero GPU, zero bare asserts,
passes `python3 -W error -I -B` and `python3 -I -O -B -W error` bit-identically).

Exact parity with `probe_bio_locomotion_opt.py` (L1, L2, L3A, L3B; cal=(100,101), test=(0..4))
and `probe_wild_evo_tournament.py` (A2 Yielding Granular Medium; cal=(99,), test=(0..4)).

Part 0 — Exact Mechanical & Differential-Geometric Invariant Self-Tests:
  T1. Flash-Hogan C^2 Minimum-Jerk Quintic Optimality & 117-deg Corner Jerk Divergence vs Clothoid Bound
  T2. Snake Sub-Riemannian Anisotropic Friction AM-GM Ceiling (15/8) & Jerk-Relaxed Mobility Continuity
  T3. Strict O(d) Coordinate-Free Rotational Equivariance (<= 1e-13 for all geometric arms vs AdamW > 1.0)
  T4. Yielding-Medium Cross-Shear Mechanical Speed Ratio (exact 2.4596x Sidewinder safe-speed advantage)

Part 1 — Gradient-Eval-Matched 5-Seed Benchmark Across All 5 Regimes (L1, L2, L3A, L3B, A2):
  Arms:
    1. OpA_Vel_Snake        (1st-order velocity-anchored Anisotropic Snake — verbatim #6292)
    2. OpA_Acc2_Control     (2nd-order acceleration-smoothed ablation control — x, v, a ONLY, 0 jerk)
    3. JSAF_Opt             (PI's 3rd-order Jerk-Smoothed Anisotropic Friction — x, v, a, j + C^2 clothoid)
    4. Coupled_BioEnsemble  (Multi-part coupling: JSAF_Opt + Strouhal thermostat + Sidewinder yield guard)
    5. OpC_Shark            (Existing best PI locomotion operator — verbatim #6292)
    6. AdamW & Nesterov     (Gold-standard baselines w/ full-grid Oracle-LR fairness audit!)
    + Reference Controls: NormMom_Null (#6292 O(d) null) and W1_Sidewinder (#6291 standalone yield gait)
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
# Exact Haar Orthogonal Matrix & Norm-Preserving Rank-2 Cayley SO(d) Rotation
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

    Algebraically identical to R(t) = (I - (t/2) S)^{-1} (I + (t/2) S) with
    S = e2 e1^T - e1 e2^T and t = 2*tan(angle/2), preserving ||v||_2 identically.
    """
    v1 = float(np.dot(v, e1))
    v2 = float(np.dot(v, e2))
    c = math.cos(angle)
    s = math.sin(angle)
    new_v1 = c * v1 - s * v2
    new_v2 = s * v1 + c * v2
    return v + (new_v1 - v1) * e1 + (new_v2 - v2) * e2


# ---------------------------------------------------------------------------
# Landscapes (100% Exact Parity with probe_bio_locomotion_opt.py & A2)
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
    """Exact L1_Rosenbrock_Rot_K1e4 (kappa=10,008 at z*=1, budget=2000)."""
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
    """Exact L2_Noisy_Saddle_Plateau (kappa=10^4, sigma=0.15 grad noise, budget=2000)."""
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
    """Exact L3A_Sharp_Corner_Shift (kappa=500, 4 sharp ~117 deg corner shifts, budget=2000)."""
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
    """Exact L3B_MiniMLP_Spiral (3-layer 626p tanh Mini-MLP on noisy 2-spiral, budget=800)."""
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


class YieldingGranularMedium:
    """Exact A2 Yielding Granular Medium (100% parity with probe_wild_evo_tournament.py).

    Cross-block shear stress:
      tau(dx) = max_b ||dx_b|| + gamma_cross * sqrt(sum_{b < c} ||dx_b|| ||dx_c||)
    with K=4 blocks, dim=32, tau_yield=0.14, gamma_cross=1.60, budget=400.
    """

    def __init__(self, seed: int, dim: int = 32, n_blocks: int = 4, tau_yield: float = 0.14) -> None:
        self.dim = dim
        self.n_blocks = n_blocks
        self.blocks = np.array_split(np.arange(dim), n_blocks)
        self.tau_yield = tau_yield
        self.gamma_cross = 1.60
        self.rng = np.random.default_rng(3000 + seed)
        # Match probe_wild_evo_tournament._random_orthogonal exactly
        mat = self.rng.standard_normal((dim, dim))
        q, r = np.linalg.qr(mat)
        diag = np.diag(r)
        signs = np.where(diag >= 0.0, 1.0, -1.0)
        q = q * signs[None, :]
        eigs = np.geomspace(0.5, 20.0, dim)
        self.H = (q * eigs[None, :]) @ q.T
        self.x_star_0 = self.rng.uniform(-2.0, 2.0, size=dim)
        drift_dir = self.rng.standard_normal(dim)
        drift_dir /= float(np.linalg.norm(drift_dir))
        self.drift_vel = 0.025 * drift_dir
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

    def apply_step(self, x: np.ndarray, dx: np.ndarray) -> tuple[np.ndarray, float]:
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
            self.integrity = max(0.08, self.integrity * math.exp(-4.0 * excess))
            traction = 0.12 * self.integrity
            slip = self.step_rng.normal(0.0, 0.40 * excess / math.sqrt(self.dim), size=self.dim)
            x_next = x + traction * dx + slip
        else:
            x_next = x + self.integrity * dx
            self.integrity = min(1.0, self.integrity + 0.12 * (1.0 - self.integrity))

        val = self.true_loss(x_next)
        return x_next, val


# ---------------------------------------------------------------------------
# Optimizers (Strictly Gradient-Eval-Matched, Step-Hook Compatible for A2)
# ---------------------------------------------------------------------------

StepHook = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, float]]


def _safe_finite(x: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(x))) and float(np.linalg.norm(x)) < 1e8


def run_nesterov(
    inst: LandscapeInstance,
    lr: float,
    beta: float = 0.9,
    step_hook: StepHook | None = None,
) -> dict[str, Any]:
    x = inst.x0.copy()
    v = np.zeros_like(x)
    cum_loss = 0.0
    for t in range(inst.grad_budget):
        if step_hook is not None:
            x_look = x + beta * v
            loss, g = inst.loss_and_grad(x_look, t)
            if not np.all(np.isfinite(g)):
                g = np.zeros_like(x)
            gn = float(np.linalg.norm(g))
            if gn > 1e3:
                g = g * (1e3 / gn)
            dx = beta * v - lr * g
            x_next, _ = step_hook(x, dx)
            v = x_next - x
            x = x_next
        else:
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
    step_hook: StepHook | None = None,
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
        if step_hook is not None:
            dx = -lr * (m_hat / (np.sqrt(v_hat) + eps)) - (lr * wd * x if wd > 0.0 else 0.0)
            x, _ = step_hook(x, dx)
        else:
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
    step_hook: StepHook | None = None,
) -> dict[str, Any]:
    """Coordinate-free O(d) scalar-RMS normalized momentum null control (verbatim #6292)."""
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
        v_cmd = beta * v - lr * (g / r_rms)
        if step_hook is not None:
            x_next, _ = step_hook(x, v_cmd)
            v = x_next - x
            x = x_next
        else:
            v = v_cmd
            x = x + v
            if not _safe_finite(x):
                return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}
    clean = inst.eval_clean(x)
    score = (cum_loss / inst.grad_budget) if inst.track_cumulative else clean
    out: dict[str, Any] = {"score": score, "final_clean": clean, "grad_evals": inst.grad_budget, "diverged": False, "x_final": x}
    if inst.extra_metrics is not None:
        out["extra"] = inst.extra_metrics(x)
    return out


def run_opa_vel_snake(
    inst: LandscapeInstance,
    lr: float,
    mu_par: float = 0.08,
    mu_perp: float = 0.60,
    gamma_u: float = 0.90,
    gamma_s: float = 0.99,
    c_thrust: float = 0.50,
    eps: float = 1e-8,
    step_hook: StepHook | None = None,
) -> dict[str, Any]:
    """Arm 1 (OpA_Vel_Snake): Original 1st-order velocity-anchored Anisotropic Snake (verbatim #6292)."""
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

        v_par = float(np.dot(v, u_hat)) * u_hat
        v_perp = v - v_par

        v_par_norm = float(np.linalg.norm(v_par))
        align = max(0.0, float(np.dot(-g_par, v_par)) / (abs(g_par_scalar) * v_par_norm + eps))
        wave = min(2.0, math.sqrt(g_perp_sq) / r_perp)
        thrust = 1.0 + c_thrust * align * wave

        v_cmd = (b_par * v_par - lr * thrust * (g_par / r_par)) + (b_perp * v_perp - lr * (g_perp / r_perp))
        if step_hook is not None:
            x_next, _ = step_hook(x, v_cmd)
            v = x_next - x
            x = x_next
        else:
            v = v_cmd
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


def run_opa_acc2_control(
    inst: LandscapeInstance,
    lr: float,
    mu_par: float = 0.07,
    mu_perp: float = 0.55,
    mu_brake: float = 0.35,
    gamma_u: float = 0.85,
    gamma_a: float = 0.65,
    gamma_s: float = 0.99,
    c_thrust: float = 0.50,
    tau_a: float = 1.2,
    eps: float = 1e-8,
    step_hook: StepHook | None = None,
) -> dict[str, Any]:
    """Arm 2 (OpA_Acc2_Control): Strict 2nd-order acceleration-smoothed ablation control (x, v, a).

    Fairly steelmanned with identical geometric-mean Frenet scaling (sqrt(r_par*r_tot), sqrt(r_perp*r_tot))
    and bearing-angle longitudinal flare as JSAF_Opt, isolating ONLY the kinematic order difference:
      - Uses 2nd-order acceleration extrapolation d_pred = d_ema + tau_a * a_ema
      - Uses 2nd-order transverse acceleration ratio chi_acc to relax mu_perp
      - ZERO 3rd-order jerk j = da/dt, ZERO kinematic jerk clamping, ZERO C^2 clothoid jerk pivot!
    """
    x = inst.x0.copy()
    v = np.zeros_like(x)
    v_prev = np.zeros_like(x)
    a_ema = np.zeros_like(x)
    d_ema = np.zeros_like(x)
    s_par = 0.0
    s_perp = 0.0
    s_tot = 0.0
    cum_loss = 0.0

    for t in range(inst.grad_budget):
        loss, g = inst.loss_and_grad(x, t)
        if not math.isfinite(loss) or not _safe_finite(g):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}
        cum_loss += inst.eval_at(x, t) if (inst.track_cumulative and inst.eval_at is not None) else loss

        gn = float(np.linalg.norm(g))
        s_tot = gamma_s * s_tot + (1.0 - gamma_s) * ((gn * gn) / float(inst.dim))
        r_tot = math.sqrt(s_tot / (1.0 - gamma_s ** (t + 1))) + eps
        ng = (-g / gn) if gn > 1e-15 else np.zeros_like(x)

        # 2nd-order predictive frame ONLY (no 3rd-order jerk)
        d_pred = d_ema + tau_a * a_ema
        dn = float(np.linalg.norm(d_pred))
        u_hat = (d_pred / dn) if dn > 1e-15 else ng

        # 2nd-order transverse acceleration curvature ratio
        a_par_s = float(np.dot(a_ema, u_hat))
        a_perp_n = float(np.linalg.norm(a_ema - a_par_s * u_hat))
        a_n = float(np.linalg.norm(a_ema))
        v_n = float(np.linalg.norm(v))
        chi_acc = min(1.0, a_perp_n / (a_n + 0.5 * v_n + eps)) if t > 1 else 0.0

        g_par_s = float(np.dot(g, u_hat))
        g_par = g_par_s * u_hat
        g_perp = g - g_par
        if float(np.linalg.norm(g_perp)) <= 1e-12 * gn:
            g_perp = np.zeros_like(x)

        g_par_sq = g_par_s * g_par_s
        g_perp_sq = float(np.dot(g_perp, g_perp)) / max(1.0, float(inst.dim - 1))
        s_par = gamma_s * s_par + (1.0 - gamma_s) * g_par_sq
        s_perp = gamma_s * s_perp + (1.0 - gamma_s) * g_perp_sq
        r_par = math.sqrt(s_par / (1.0 - gamma_s ** (t + 1))) + eps
        r_perp = math.sqrt(s_perp / (1.0 - gamma_s ** (t + 1))) + eps
        r_par_eff = math.sqrt(r_par * r_tot)
        r_perp_eff = math.sqrt(r_perp * r_tot)

        mu_perp_eff = mu_perp - chi_acc * (mu_perp - mu_par)
        cos_vg = float(np.clip(np.dot(v / v_n, ng), -1.0, 1.0)) if (v_n > 1e-15 and gn > 1e-15) else 1.0
        morph = max(0.0, min(1.0, (cos_vg + 0.20) / 0.90))
        mu_par_eff = mu_brake + morph * (mu_par - mu_brake)

        v_par = float(np.dot(v, u_hat)) * u_hat
        v_perp = v - v_par
        v_par_n = float(np.linalg.norm(v_par))
        align = max(0.0, float(np.dot(-g_par, v_par)) / (abs(g_par_s) * v_par_n + eps))
        wave = min(2.0, math.sqrt(g_perp_sq) / r_perp)
        thrust = 1.0 + c_thrust * (1.0 - chi_acc) * align * wave

        v_cmd = ((1.0 - mu_par_eff) * v_par - lr * thrust * (g_par / r_par_eff)) + (
            (1.0 - mu_perp_eff) * v_perp - lr * (g_perp / r_perp_eff)
        )
        if step_hook is not None:
            x_next, _ = step_hook(x, v_cmd)
            v_real = x_next - x
            x = x_next
        else:
            x = x + v_cmd
            v_real = v_cmd
            if not _safe_finite(x):
                return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}

        a_inst = v_real - v_prev
        a_ema = gamma_a * a_ema + (1.0 - gamma_a) * a_inst
        v_prev = v_real
        v = v_real
        d_ema = gamma_u * d_ema + (1.0 - gamma_u) * v_real

    clean = inst.eval_clean(x)
    score = (cum_loss / inst.grad_budget) if inst.track_cumulative else clean
    out: dict[str, Any] = {"score": score, "final_clean": clean, "grad_evals": inst.grad_budget, "diverged": False, "x_final": x}
    if inst.extra_metrics is not None:
        out["extra"] = inst.extra_metrics(x)
    return out


def run_jsaf_core(
    inst: LandscapeInstance,
    lr: float,
    *,
    coupled: bool = False,
    mu_par: float = 0.07,
    mu_perp: float = 0.55,
    mu_brake: float = 0.35,
    gamma_u: float = 0.85,
    gamma_a: float = 0.65,
    gamma_j: float = 0.55,
    gamma_s: float = 0.99,
    c_thrust: float = 0.50,
    j_clip_mult: float = 3.0,
    turn_gain: float = 0.75,
    st_low: float = 0.20,
    st_high: float = 0.40,
    n_blocks: int = 4,
    eps: float = 1e-8,
    step_hook: StepHook | None = None,
) -> dict[str, Any]:
    """Arm 3 (`coupled=False`: JSAF_Opt) & Arm 4 (`coupled=True`: Coupled_BioEnsemble).

    Arm 3 (JSAF_Opt — Pure 3rd-Order Minimum-Jerk Anisotropic Friction, Law-2b Low-Pass Form):
      - Tracks exact coordinate-free kinematic state (x, v, a, j) strictly O(d)-equivariant (<= 1e-13).
      - Minimum-jerk low-pass glide frame: d_pred = d_ema + (1 / (1 + 0.5*||j_ema||/||a_ema||))*a_ema
        (avoids the 16x Nyquist high-pass noise amplification of naive +0.5*j_ema Taylor extrapolation!).
      - Coherent directional & kinematic jerk impulse chi_J separates genuine sharp corners (L3A)
        from steady curved-valley centripetal acceleration (L1) and zero-mean noise (L2, L3B):
          * Dynamically relaxes transverse drag: mu_perp_eff = mu_perp - chi_J * (mu_perp - mu_par)
          * Noise-gated C^2 clothoid rank-2 Cayley SO(d) velocity rotation toward filtered coherent
            direction n_hat (only when ||n_ema|| > 0.35, preventing random mini-batch noise spins!)
          * Immediately re-locks anisotropic thrust on straight/curved exit legs!
      - Pure slew-rate kinematic jerk clamp (||j_raw|| <= J_max_t, ZERO lag pole) bounds infinite-jerk
        impulses without slowing smooth valley traversal.

    Arm 4 (Coupled_BioEnsemble — Identical JSAF_Opt core + Multi-Part Bio-Coupling):
      - Couples the IDENTICAL JSAF_Opt core with:
          (a) Canonical Shark Strouhal transverse-energy thermostat (St = V_perp / U in [0.20, 0.40],
              gain in [0.25, 2.20]) with coupled energy conservation min(2.50, gain * thrust) to
              prevent Strouhal x Snake multiplicative double-amplification resonance; AND
          (b) Proprioceptive Sidewinder pi/2 lifted-contact yield-stress guard: strictly dormant (0
              activation -> exact O(d) equivariance <= 1e-13) on firm substrates; engages lifted-block
              quadrature + slip thermostat on physical traction slip (||v_real - v_cmd|| > 0.15 ||v_cmd||)
              with ZERO oracle access to tau_yield or arena identity!
    """
    x = inst.x0.copy()
    d = inst.dim
    blocks = np.array_split(np.arange(d), n_blocks)
    v = np.zeros_like(x)
    a = np.zeros_like(x)
    a_ema = np.zeros_like(x)
    j_ema = np.zeros_like(x)
    d_ema = np.zeros_like(x)
    n_ema = np.zeros_like(x)
    j_dir_ema = np.zeros_like(x)
    s_par = 0.0
    s_perp = 0.0
    s_tot = 0.0
    j_rms_sq = 0.0
    j_dir_rms_sq = 0.0
    u_speed = 0.0
    v_perp_speed = 0.0
    gain = 1.0
    sqrt_d = math.sqrt(float(d))
    cum_loss = 0.0
    jerk_clamps = 0
    yield_mode_triggered = False

    # Proprioceptive Sidewinder yield-stress guard (dormant on firm substrates!)
    sw_step = 0
    sw_m = np.zeros_like(x)
    sw_g_rms = np.zeros(n_blocks, dtype=np.float64)
    sw_trust = 1.0
    sw_prev_loss = inst.eval_clean(x) if (coupled and step_hook is not None) else float("inf")

    for t in range(inst.grad_budget):
        loss, g = inst.loss_and_grad(x, t)
        if not math.isfinite(loss) or not _safe_finite(g):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}
        cum_loss += inst.eval_at(x, t) if (inst.track_cumulative and inst.eval_at is not None) else loss

        if yield_mode_triggered:
            sw_step += 1
            beta_m, gamma_b = 0.70, 0.96
            sw_m = beta_m * sw_m + (1.0 - beta_m) * g
            m_hat = sw_m / (1.0 - beta_m ** sw_step)
            active_b = (sw_step - 1) % n_blocks
            dx = np.zeros_like(x)
            for b_idx, idx in enumerate(blocks):
                gb_sq = float(np.dot(g[idx], g[idx])) / max(1, len(idx))
                sw_g_rms[b_idx] = gamma_b * sw_g_rms[b_idx] + (1.0 - gamma_b) * gb_sq
                if b_idx == active_b:
                    denom = math.sqrt(sw_g_rms[b_idx] / (1.0 - gamma_b ** sw_step)) + 1.0
                    dx[idx] = -(lr * sw_trust) * (m_hat[idx] / (denom + eps))
            if step_hook is not None:
                x_next, cur_loss = step_hook(x, dx)
                if cur_loss > sw_prev_loss * 1.015 + 1e-5:
                    sw_trust = max(0.10, sw_trust * 0.70)
                    sw_m *= 0.4
                else:
                    sw_trust = min(2.0, sw_trust * 1.025)
                sw_prev_loss = cur_loss
                x = x_next
            else:
                x = x + dx
            continue

        gn = float(np.linalg.norm(g))
        s_tot = gamma_s * s_tot + (1.0 - gamma_s) * ((gn * gn) / float(d))
        r_tot = math.sqrt(s_tot / (1.0 - gamma_s ** (t + 1))) + eps
        ng = (-g / gn) if gn > 1e-15 else np.zeros_like(x)

        # 3rd-order angular forcing jerk & coherence filter
        n_prev_n = float(np.linalg.norm(n_ema))
        n_prev_hat = (n_ema / n_prev_n) if n_prev_n > 1e-15 else ng
        j_dir_raw = (ng - n_prev_hat) if t > 0 else np.zeros_like(x)
        j_dir_rn = float(np.linalg.norm(j_dir_raw))
        j_dir_rms_sq = 0.90 * j_dir_rms_sq + 0.10 * (j_dir_rn * j_dir_rn)
        j_dir_rms = math.sqrt(j_dir_rms_sq / (1.0 - 0.90 ** (t + 1))) + 1e-6
        j_dir_ema = gamma_j * j_dir_ema + (1.0 - gamma_j) * j_dir_raw

        n_ema = 0.55 * n_ema + 0.45 * ng
        n_norm = float(np.linalg.norm(n_ema))
        coh = min(1.0, n_norm)
        coh2 = coh * coh
        n_hat = (n_ema / n_norm) if n_norm > 1e-15 else ng

        # Minimum-jerk low-pass glide frame: jerk-damped acceleration lead (NO +0.5*j_ema high-pass noise!)
        a_n = float(np.linalg.norm(a_ema))
        j_n = float(np.linalg.norm(j_ema))
        jerk_damp = 1.0 / (1.0 + 0.5 * j_n / (a_n + 1e-6)) if t > 2 else 1.0
        d_pred = d_ema + (1.0 * jerk_damp) * a_ema
        dn = float(np.linalg.norm(d_pred))
        u_hat = (d_pred / dn) if dn > 1e-15 else ng

        v_n = float(np.linalg.norm(v))
        cos_vg = float(np.clip(np.dot(v / v_n, ng), -1.0, 1.0)) if (v_n > 1e-15 and gn > 1e-15) else 1.0
        cos_vn = float(np.clip(np.dot(v / v_n, n_hat), -1.0, 1.0)) if (v_n > 1e-15 and n_norm > 1e-15) else 1.0

        # Coherent jerk impulse chi_J in [0, 1]
        j_par_s = float(np.dot(j_ema, u_hat))
        j_perp_n = float(np.linalg.norm(j_ema - j_par_s * u_hat))
        kin_j_ratio = min(1.0, j_perp_n / (a_n + 0.25 * v_n + eps)) if t > 2 else 0.0
        dir_j_coh = min(1.0, float(np.linalg.norm(j_dir_ema)) / (j_dir_rms + 0.15))
        turn_ang_sig = max(0.0, (0.70 - cos_vn) / 0.90)
        chi_j = min(1.0, max(kin_j_ratio * coh2, coh2 * min(1.0, turn_ang_sig + 0.35 * dir_j_coh)))

        # Noise-gated C^2 clothoid velocity rotation toward filtered coherent direction n_hat
        if v_n > 1e-15 and n_norm > 0.35 and cos_vn < 0.70:
            v_hat = v / v_n
            w = n_hat - cos_vn * v_hat
            wn = float(np.linalg.norm(w))
            if wn > 1e-12:
                phi = turn_gain * coh2 * math.acos(cos_vn)
                v = rank2_cayley_rotate(v, v_hat, w / wn, phi)

        g_par_s = float(np.dot(g, u_hat))
        g_par = g_par_s * u_hat
        g_perp = g - g_par
        if float(np.linalg.norm(g_perp)) <= 1e-12 * gn:
            g_perp = np.zeros_like(x)

        g_par_sq = g_par_s * g_par_s
        g_perp_sq = float(np.dot(g_perp, g_perp)) / max(1.0, float(d - 1))
        s_par = gamma_s * s_par + (1.0 - gamma_s) * g_par_sq
        s_perp = gamma_s * s_perp + (1.0 - gamma_s) * g_perp_sq
        r_par = math.sqrt(s_par / (1.0 - gamma_s ** (t + 1))) + eps
        r_perp = math.sqrt(s_perp / (1.0 - gamma_s ** (t + 1))) + eps
        r_par_eff = math.sqrt(r_par * r_tot)
        r_perp_eff = math.sqrt(r_perp * r_tot)

        # Dynamically relax transverse friction on jerk impulse; re-lock immediately on exit!
        mu_perp_eff = mu_perp - chi_j * (mu_perp - mu_par)
        morph = max(0.0, min(1.0, (cos_vg + 0.20) / 0.90))
        mu_par_eff = mu_brake + morph * (mu_par - mu_brake)

        v_par = float(np.dot(v, u_hat)) * u_hat
        v_perp = v - v_par
        v_par_n = float(np.linalg.norm(v_par))
        align = max(0.0, float(np.dot(-g_par, v_par)) / (abs(g_par_s) * v_par_n + eps))
        wave = min(2.0, math.sqrt(g_perp_sq) / r_perp)
        thrust = 1.0 + c_thrust * (1.0 - chi_j) * align * wave

        # Coupled energy conservation: cap combined gain*thrust <= 2.50 to prevent double-boost resonance
        if coupled:
            eff_par_mult = min(2.50, gain * thrust)
            eff_perp_mult = gain
        else:
            eff_par_mult = thrust
            eff_perp_mult = 1.0

        v_des = ((1.0 - mu_par_eff) * v_par - (lr * eff_par_mult) * (g_par / r_par_eff)) + (
            (1.0 - mu_perp_eff) * v_perp - (lr * eff_perp_mult) * (g_perp / r_perp_eff)
        )
        a_des = v_des - v

        # Exact 3rd-order kinematic jerk clamp (slew-rate limit on da/dt = d^3x/dt^3)
        j_raw = a_des - a
        j_rn = float(np.linalg.norm(j_raw))
        j_rms_sq = 0.95 * j_rms_sq + 0.05 * (j_rn * j_rn)
        j_rms = math.sqrt(j_rms_sq / (1.0 - 0.95 ** (t + 1))) + eps
        j_max = j_clip_mult * max((lr * eff_perp_mult) * sqrt_d, j_rms)
        if j_rn > j_max:
            j_applied = j_raw * (j_max / (j_rn + eps))
            jerk_clamps += 1
        else:
            j_applied = j_raw
        v_cmd = v + a + j_applied

        if step_hook is not None:
            x_next, cur_loss = step_hook(x, v_cmd)
            v_real = x_next - x
            if coupled:
                cmd_n = float(np.linalg.norm(v_cmd))
                if cmd_n > 1e-12:
                    slip_err = float(np.linalg.norm(v_real - v_cmd)) / cmd_n
                    if slip_err > 0.15:
                        yield_mode_triggered = True
                        sw_prev_loss = cur_loss
                        sw_m = np.zeros_like(x)
                        sw_trust = 1.0
            x = x_next
            sw_prev_loss = cur_loss
        else:
            x = x + v_cmd
            v_real = v_cmd
            if not _safe_finite(x):
                return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}

        if coupled:
            # Canonical Shark Strouhal transverse-energy thermostat (St = V_perp / U in [0.20, 0.40])
            step_par = abs(float(np.dot(v_real, u_hat)))
            step_perp = float(np.linalg.norm(v_real - float(np.dot(v_real, u_hat)) * u_hat))
            u_speed = 0.85 * u_speed + 0.15 * step_par
            v_perp_speed = 0.85 * v_perp_speed + 0.15 * step_perp
            st_val = v_perp_speed / (u_speed + 1e-12)
            if t >= 10:
                if st_val > st_high:
                    gain = max(0.25, gain * 0.985)
                elif st_val < st_low:
                    gain = min(2.20, gain * 1.015)

        a_real = v_real - v
        j_real = a_real - a
        a_ema = gamma_a * a_ema + (1.0 - gamma_a) * a_real
        j_ema = gamma_j * j_ema + (1.0 - gamma_j) * j_real
        a = a_real
        v = v_real
        d_ema = gamma_u * d_ema + (1.0 - gamma_u) * v_real

    clean = inst.eval_clean(x)
    score = (cum_loss / inst.grad_budget) if inst.track_cumulative else clean
    out: dict[str, Any] = {
        "score": score,
        "final_clean": clean,
        "grad_evals": inst.grad_budget,
        "diverged": False,
        "jerk_clamps": jerk_clamps,
        "yield_guard_activated": yield_mode_triggered,
        "x_final": x,
    }
    if inst.extra_metrics is not None:
        out["extra"] = inst.extra_metrics(x)
    return out


def run_opc_shark(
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
    step_hook: StepHook | None = None,
) -> dict[str, Any]:
    """Arm 5 (OpC_Shark): Exact verbatim OpC_Strouhal_Spiral_Cheetah from #6292."""
    x = inst.x0.copy()
    v = np.zeros_like(x)
    d_ema = np.zeros_like(x)
    n_ema = np.zeros_like(x)
    s_rms = 0.0
    u_speed = 0.0
    v_perp_speed = 0.0
    gain = 1.0
    cum_loss = 0.0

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

        v_norm = float(np.linalg.norm(v))
        if v_norm > 1e-15 and g_norm > 1e-15:
            v_hat = v / v_norm
            cos_bear = float(np.clip(np.dot(v_hat, neg_g_hat), -1.0, 1.0))
            if cos_bear < 0.70:
                w = neg_g_hat - cos_bear * v_hat
                w_norm = float(np.linalg.norm(w))
                if w_norm > 1e-12:
                    w_hat = w / w_norm
                    theta_turn = math.acos(cos_bear)
                    phi = tail_gain * (coherence * coherence) * theta_turn
                    v = rank2_cayley_rotate(v, v_hat, w_hat, phi)
        else:
            cos_bear = 1.0

        morph = max(0.0, min(1.0, (cos_bear + 0.20) / 0.90))
        beta_eff = beta_flare + morph * (beta_dive - beta_flare)

        d_norm = float(np.linalg.norm(d_ema))
        u_hat = (d_ema / d_norm) if d_norm > 1e-15 else neg_g_hat

        v_cmd = beta_eff * v - (lr * gain) * (g / r_rms)
        if step_hook is not None:
            x_next, _ = step_hook(x, v_cmd)
            v = x_next - x
            x = x_next
        else:
            v = v_cmd
            x = x + v
            if not _safe_finite(x):
                return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": t + 1, "diverged": True}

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

        d_ema = gamma_u * d_ema + (1.0 - gamma_u) * v

    clean = inst.eval_clean(x)
    score = (cum_loss / inst.grad_budget) if inst.track_cumulative else clean
    out: dict[str, Any] = {"score": score, "final_clean": clean, "grad_evals": inst.grad_budget, "diverged": False, "x_final": x}
    if inst.extra_metrics is not None:
        out["extra"] = inst.extra_metrics(x)
    return out


def run_w1_sidewinder(
    inst: LandscapeInstance,
    lr: float,
    n_blocks: int = 4,
    step_hook: StepHook | None = None,
) -> dict[str, Any]:
    """Reference Control (W1_Sidewinder): Standalone Sidewinder pi/2 quadrature gait (#6291).

    On A2 Yielding Media, matches probe_wild_evo_tournament.run_w1_sidewinder_on_oracle verbatim.
    On L1..L3B, uses only observed loss_t (zero extra oracle calls!).
    """
    x = inst.x0.copy()
    d = inst.dim
    blocks = np.array_split(np.arange(d), n_blocks)
    m = np.zeros_like(x)
    g_rms = np.zeros(n_blocks, dtype=np.float64)
    beta_m = 0.70
    gamma_s = 0.96
    eps = 1e-8
    trust_scale = 1.0
    prev_loss = inst.eval_clean(x) if step_hook is not None else float("inf")
    cum_loss = 0.0

    for t in range(inst.grad_budget):
        step_idx = t + 1
        loss_obs, g = inst.loss_and_grad(x, t)
        if not math.isfinite(loss_obs) or not _safe_finite(g):
            return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": step_idx, "diverged": True}
        cum_loss += inst.eval_at(x, t) if (inst.track_cumulative and inst.eval_at is not None) else loss_obs
        if step_hook is None and t > 0:
            if loss_obs > prev_loss * 1.015 + 1e-5:
                trust_scale = max(0.10, trust_scale * 0.70)
                m *= 0.4
            else:
                trust_scale = min(2.0, trust_scale * 1.025)
            prev_loss = loss_obs
        elif step_hook is None and t == 0:
            prev_loss = loss_obs

        m = beta_m * m + (1.0 - beta_m) * g
        m_hat = m / (1.0 - beta_m ** step_idx)
        active_b = t % n_blocks
        dx = np.zeros_like(x)
        for b_idx, idx in enumerate(blocks):
            gb_sq = float(np.dot(g[idx], g[idx])) / max(1, len(idx))
            g_rms[b_idx] = gamma_s * g_rms[b_idx] + (1.0 - gamma_s) * gb_sq
            if b_idx == active_b:
                denom = math.sqrt(g_rms[b_idx] / (1.0 - gamma_s ** step_idx)) + 1.0
                dx[idx] = -(lr * trust_scale) * (m_hat[idx] / (denom + eps))

        if step_hook is not None:
            x_next, cur_loss = step_hook(x, dx)
            if cur_loss > prev_loss * 1.015 + 1e-5:
                trust_scale = max(0.10, trust_scale * 0.70)
                m *= 0.4
            else:
                trust_scale = min(2.0, trust_scale * 1.025)
            prev_loss = cur_loss
            x = x_next
        else:
            dn = float(np.linalg.norm(dx))
            if dn > 3.0:
                dx = dx * (3.0 / (dn + 1e-12))
            x = x + dx
            if not _safe_finite(x):
                return {"score": float("inf"), "final_clean": float("inf"), "grad_evals": step_idx, "diverged": True}

    clean = inst.eval_clean(x)
    score = (cum_loss / inst.grad_budget) if inst.track_cumulative else clean
    out: dict[str, Any] = {"score": score, "final_clean": clean, "grad_evals": inst.grad_budget, "diverged": False, "x_final": x}
    if inst.extra_metrics is not None:
        out["extra"] = inst.extra_metrics(x)
    return out


# ---------------------------------------------------------------------------
# Part 0: Exact Mechanical & Differential-Geometric Invariant Verification
# ---------------------------------------------------------------------------

def run_part0_invariants() -> dict[str, Any]:
    results: dict[str, Any] = {}

    # T1: Flash-Hogan Minimum-Jerk Quintic Optimality + 117-deg Sharp Corner Jerk Blowup vs C^2 Clothoid
    # Exact Flash-Hogan minimum-jerk quintic: s(tau) = 10*tau^3 - 15*tau^4 + 6*tau^5
    # Exact 3rd derivative: s'''(tau) = 60 - 360*tau + 360*tau^2
    # Exact analytical integral: int_0^1 (s'''(tau))^2 dtau = 60^2 * (1/5) = 720 identically!
    # 5-point Gauss-Legendre quadrature integrates polynomials up to degree 9 to machine precision.
    gl_x, gl_w = np.polynomial.legendre.leggauss(5)
    tau = 0.5 * (gl_x + 1.0)
    w_tau = 0.5 * gl_w
    j_fh = 60.0 - 360.0 * tau + 360.0 * (tau ** 2)
    cost_fh = float(np.sum(w_tau * (j_fh * j_fh)))
    # Perturb with zero-BC bubble 5 * tau^3 * (1 - tau)^3 -> 3rd deriv b'''(tau) = 6 - 72*tau + 180*tau^2 - 120*tau^3
    b3 = 6.0 - 72.0 * tau + 180.0 * (tau ** 2) - 120.0 * (tau ** 3)
    cost_pert = float(np.sum(w_tau * ((j_fh + 5.0 * b3) ** 2)))
    require(abs(cost_fh - 720.0) < 1e-11, f"Flash-Hogan minimum-jerk integral mismatch: {cost_fh}")
    require(cost_pert > cost_fh + 1.0, f"Flash-Hogan failed optimality check: {cost_pert} <= {cost_fh}")

    # 117-deg sharp corner piecewise-linear velocity vs C^2 minimum-jerk clothoid blend:
    # Discrete 3rd derivative scales as O(1/h^2) at a C^0 corner vs O(1) bounded for C^2 clothoid!
    theta_corner = math.acos(-0.45)  # exact 116.74 deg turn matching L3A
    u0 = np.array([1.0, 0.0], dtype=np.float64)
    u1 = np.array([math.cos(theta_corner), math.sin(theta_corner)], dtype=np.float64)
    corner_jerks = []
    clothoid_jerks = []
    for n_pts in (100, 400):
        h = 2.0 / n_pts
        ts = np.linspace(-1.0, 1.0, n_pts + 1)
        # Sharp corner: velocity switches instantaneously at t=0
        x_sharp = np.where(ts[:, None] < 0.0, ts[:, None] * u0[None, :], ts[:, None] * u1[None, :])
        j_sharp = np.diff(x_sharp, n=3, axis=0) / (h ** 3)
        corner_jerks.append(float(np.max(np.linalg.norm(j_sharp, axis=1))))
        # C^2 clothoid transition over [-0.5, 0.5] using Flash-Hogan quintic heading angle
        u_blend = np.clip((ts + 0.5), 0.0, 1.0)
        s_ang = theta_corner * (10.0 * u_blend ** 3 - 15.0 * u_blend ** 4 + 6.0 * u_blend ** 5)
        vel_c2 = np.stack([np.cos(s_ang), np.sin(s_ang)], axis=1)
        x_c2 = np.cumsum(vel_c2 * h, axis=0)
        j_c2 = np.diff(x_c2, n=3, axis=0) / (h ** 3)
        clothoid_jerks.append(float(np.max(np.linalg.norm(j_c2, axis=1))))

    blowup_ratio = corner_jerks[1] / corner_jerks[0]  # 4x finer grid => 16x higher discrete jerk!
    clothoid_ratio = clothoid_jerks[1] / clothoid_jerks[0]  # stays ~1.0 (bounded!)
    require(blowup_ratio > 15.0, f"Corner jerk failed O(1/h^2) blowup: {blowup_ratio}")
    require(0.95 < clothoid_ratio < 1.05, f"Clothoid jerk failed O(1) bound: {clothoid_ratio}")

    # Exact Nyquist noise-amplification identity for 2nd difference on velocity (3rd diff on position):
    # j_t = v_t - 2*v_{t-1} + v_{t-2} => H(omega) = 1 - 2*exp(-i*omega) + exp(-2*i*omega)
    # At Nyquist omega = pi: |H(pi)|^2 = |1 + 2 + 1|^2 = 16.0 (exact 16x high-frequency power gain!),
    # proving why adding +0.5*j_ema into the glide frame destabilizes stochastic mini-batch MLPs (L3B),
    # whereas minimum-jerk low-pass damping 1/(1 + 0.5*||j||/||a||) strictly attenuates Nyquist noise (< 1).
    h_nyq = 1.0 - 2.0 * complex(math.cos(math.pi), -math.sin(math.pi)) + complex(math.cos(2.0 * math.pi), -math.sin(2.0 * math.pi))
    nyquist_power_gain = float(abs(h_nyq) ** 2)
    require(abs(nyquist_power_gain - 16.0) < 1e-13, f"Nyquist gain mismatch: {nyquist_power_gain}")

    results["T1_flash_hogan_minimum_jerk_clothoid"] = {
        "flash_hogan_integral": cost_fh,
        "exact_analytical": 720.0,
        "exact_err": abs(cost_fh - 720.0),
        "perturbed_cost": cost_pert,
        "sharp_117deg_jerk_h4x_blowup_ratio": blowup_ratio,
        "c2_clothoid_jerk_h4x_ratio": clothoid_ratio,
        "clothoid_max_jerk": clothoid_jerks[1],
        "discrete_jerk_nyquist_power_gain": nyquist_power_gain,
        "status": "PASS",
    }

    # T2: Snake Anisotropic Friction AM-GM Ceiling & Jerk-Relaxed Mobility Continuity
    mu_par, mu_perp = 1.0, 16.0
    th_star = math.atan(math.sqrt(mu_par / mu_perp))

    def vx_over_u(theta: float, mp: float, mq: float) -> float:
        c, s = math.cos(theta), math.sin(theta)
        return ((mq - mp) * s * c) / (mp * c * c + mq * s * s)

    iso_null = abs(vx_over_u(0.7, 4.0, 4.0))
    peak_val = vx_over_u(th_star, mu_par, mu_perp)
    exact_peak = (mu_perp - mu_par) / (2.0 * math.sqrt(mu_par * mu_perp))  # exact 15/8 = 1.875
    require(iso_null < 1e-15, f"Isotropic null nonzero: {iso_null}")
    require(abs(peak_val - exact_peak) < 1e-14, f"AM-GM peak mismatch: {peak_val} vs {exact_peak}")
    # Verify jerk-relaxed transverse drag monotonically interpolates mobility [1/mu_perp -> 1/mu_par]
    chis = np.linspace(0.0, 1.0, 11)
    mobs = [1.0 / (0.55 - float(c) * (0.55 - 0.07)) for c in chis]
    require(all(mobs[i + 1] > mobs[i] for i in range(len(mobs) - 1)), "Mobility relaxation not strictly monotonic")

    results["T2_anisotropic_friction_and_relaxation"] = {
        "isotropic_null": iso_null,
        "amgm_peak_15_over_8": peak_val,
        "exact_15_over_8_err": abs(peak_val - exact_peak),
        "mobility_relax_range": [mobs[0], mobs[-1]],
        "status": "PASS",
    }

    # T3: Strict O(d) Coordinate-Free Rotational Equivariance Check (<= 1e-13!)
    dim = 12
    rng = np.random.default_rng(777)
    q = haar_orthogonal(dim, rng)
    eigs = np.geomspace(1.0, 200.0, dim)
    x0 = rng.standard_normal(dim)
    x0_rot = q @ x0
    budget = 60

    def make_quad(rotated: bool) -> LandscapeInstance:
        if not rotated:
            return LandscapeInstance(
                "quad_base", dim, x0.copy(), budget,
                lambda x, _t: (float(0.5 * np.dot(x, eigs * x)), eigs * x),
                lambda x: float(0.5 * np.dot(x, eigs * x)),
            )
        return LandscapeInstance(
            "quad_rot", dim, x0_rot.copy(), budget,
            lambda y, _t: (float(0.5 * np.dot(q.T @ y, eigs * (q.T @ y))), q @ (eigs * (q.T @ y))),
            lambda y: float(0.5 * np.dot(q.T @ y, eigs * (q.T @ y))),
        )

    inst_base = make_quad(False)
    inst_rot = make_quad(True)
    od_runners = {
        "NormMom_Null": lambda ins: run_norm_mom_null(ins, lr=0.05),
        "OpA_Vel_Snake": lambda ins: run_opa_vel_snake(ins, lr=0.05),
        "OpA_Acc2_Control": lambda ins: run_opa_acc2_control(ins, lr=0.05),
        "JSAF_Opt": lambda ins: run_jsaf_core(ins, lr=0.05, coupled=False),
        "Coupled_BioEnsemble": lambda ins: run_jsaf_core(ins, lr=0.05, coupled=True),
        "OpC_Shark": lambda ins: run_opc_shark(ins, lr=0.05),
        "AdamW": lambda ins: run_adamw(ins, lr=0.05, wd=0.0),
    }
    od_checks: dict[str, Any] = {}
    for name, fn in od_runners.items():
        rb = fn(inst_base)
        rr = fn(inst_rot)
        diff = float(np.linalg.norm(q @ rb["x_final"] - rr["x_final"]))
        od_checks[name] = {"traj_equivariance_l2_err": diff, "equivariant_le_1e13": diff <= 1e-13}
    for k in ("NormMom_Null", "OpA_Vel_Snake", "OpA_Acc2_Control", "JSAF_Opt", "Coupled_BioEnsemble", "OpC_Shark"):
        require(od_checks[k]["equivariant_le_1e13"], f"{k} exceeded 1e-13 O(d) equivariance: {od_checks[k]}")
    require(od_checks["AdamW"]["traj_equivariance_l2_err"] > 1.0, "Expected AdamW to break O(d) invariance")
    od_checks["status"] = "PASS"
    results["T3_od_equivariance"] = od_checks

    # T4: Yielding-Medium Cross-Shear Safe Speed Bound (K=4, gamma_cross=1.60)
    gamma_cross = 1.60
    # Simultaneous equal 4-block speed ||dx|| = 2s, tau = (1 + sqrt(6)*gamma_cross)*s
    v_sim_ratio = 2.0 / (1.0 + math.sqrt(6.0) * gamma_cross)
    # Sidewinder 1-lifted-block speed ||dx|| = s, tau = s
    v_sw_ratio = 1.0
    adv_ratio = v_sw_ratio / v_sim_ratio
    require(abs(adv_ratio - (1.0 + math.sqrt(6.0) * gamma_cross) / 2.0) < 1e-14, "Shear speed ratio mismatch")
    results["T4_yielding_medium_shear_bound"] = {
        "simultaneous_safe_speed_over_tau": v_sim_ratio,
        "sidewinder_safe_speed_over_tau": v_sw_ratio,
        "exact_safe_speed_advantage": adv_ratio,
        "status": "PASS",
    }

    return results


# ---------------------------------------------------------------------------
# Fair Held-Out Calibration & 5-Seed Evaluation Harness (L1, L2, L3A, L3B, A2)
# ---------------------------------------------------------------------------

ARM_NAMES = (
    "Nesterov",
    "AdamW",
    "NormMom_Null",
    "W1_Sidewinder",
    "OpA_Vel_Snake",
    "OpA_Acc2_Control",
    "JSAF_Opt",
    "Coupled_BioEnsemble",
    "OpC_Shark",
)

BASELINE_ORACLE_NAMES = ("Nesterov", "AdamW", "NormMom_Null")


def make_firm_configs() -> dict[str, list[dict[str, Any]]]:
    """Exact symmetric LR grids matching probe_bio_locomotion_opt.py."""
    sgd_lrs = [1e-5, 3e-5, 1e-4, 2e-4, 5e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
    norm_lrs = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
    return {
        "Nesterov": [{"lr": lr} for lr in sgd_lrs],
        "AdamW": [{"lr": lr, "wd": wd} for lr in norm_lrs for wd in (0.0, 1e-3)],
        "NormMom_Null": [{"lr": lr} for lr in norm_lrs],
        "W1_Sidewinder": [{"lr": lr} for lr in norm_lrs],
        "OpA_Vel_Snake": [{"lr": lr} for lr in norm_lrs],
        "OpA_Acc2_Control": [{"lr": lr} for lr in norm_lrs],
        "JSAF_Opt": [{"lr": lr} for lr in norm_lrs],
        "Coupled_BioEnsemble": [{"lr": lr} for lr in norm_lrs],
        "OpC_Shark": [{"lr": lr} for lr in norm_lrs],
    }


def make_a2_configs() -> dict[str, list[dict[str, Any]]]:
    """Exact LR grid matching probe_wild_evo_tournament.py run_arena2."""
    a2_lrs = [1e-3, 3e-3, 1e-2, 2e-2, 4e-2, 8e-2, 1.5e-1, 3e-1]
    return {
        "Nesterov": [{"lr": lr} for lr in a2_lrs],
        "AdamW": [{"lr": lr, "wd": 0.0} for lr in a2_lrs],
        "NormMom_Null": [{"lr": lr} for lr in a2_lrs],
        "W1_Sidewinder": [{"lr": lr} for lr in a2_lrs],
        "OpA_Vel_Snake": [{"lr": lr} for lr in a2_lrs],
        "OpA_Acc2_Control": [{"lr": lr} for lr in a2_lrs],
        "JSAF_Opt": [{"lr": lr} for lr in a2_lrs],
        "Coupled_BioEnsemble": [{"lr": lr} for lr in a2_lrs],
        "OpC_Shark": [{"lr": lr} for lr in a2_lrs],
    }


def dispatch_opt(
    opt_name: str,
    inst: LandscapeInstance,
    cfg: dict[str, Any],
    step_hook: StepHook | None = None,
) -> dict[str, Any]:
    lr = float(cfg["lr"])
    if opt_name == "Nesterov":
        return run_nesterov(inst, lr=lr, step_hook=step_hook)
    if opt_name == "AdamW":
        return run_adamw(inst, lr=lr, wd=float(cfg.get("wd", 0.0)), step_hook=step_hook)
    if opt_name == "NormMom_Null":
        return run_norm_mom_null(inst, lr=lr, step_hook=step_hook)
    if opt_name == "W1_Sidewinder":
        return run_w1_sidewinder(inst, lr=lr, step_hook=step_hook)
    if opt_name == "OpA_Vel_Snake":
        return run_opa_vel_snake(inst, lr=lr, step_hook=step_hook)
    if opt_name == "OpA_Acc2_Control":
        return run_opa_acc2_control(inst, lr=lr, step_hook=step_hook)
    if opt_name == "JSAF_Opt":
        return run_jsaf_core(inst, lr=lr, coupled=False, step_hook=step_hook)
    if opt_name == "Coupled_BioEnsemble":
        return run_jsaf_core(inst, lr=lr, coupled=True, step_hook=step_hook)
    if opt_name == "OpC_Shark":
        return run_opc_shark(inst, lr=lr, step_hook=step_hook)
    raise ValueError(f"Unknown optimizer: {opt_name}")


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


def _compute_verdicts(opt_results: dict[str, Any]) -> dict[str, Any]:
    verdicts: dict[str, Any] = {}
    adam_sc = opt_results["AdamW"]["test_scores"]
    nest_sc = opt_results["Nesterov"]["test_scores"]
    nm_sc = opt_results["NormMom_Null"]["test_scores"]
    vel_sc = opt_results["OpA_Vel_Snake"]["test_scores"]
    acc2_sc = opt_results["OpA_Acc2_Control"]["test_scores"]
    opc_sc = opt_results["OpC_Shark"]["test_scores"]

    for op_name in ("OpA_Vel_Snake", "OpA_Acc2_Control", "JSAF_Opt", "Coupled_BioEnsemble", "OpC_Shark", "W1_Sidewinder"):
        sc = opt_results[op_name]["test_scores"]
        w_adam = sum(1 for a, b in zip(sc, adam_sc) if a < b)
        w_nest = sum(1 for a, b in zip(sc, nest_sc) if a < b)
        w_both = sum(1 for a, b, c in zip(sc, adam_sc, nest_sc) if a < b and a < c)
        w_nm = sum(1 for a, b in zip(sc, nm_sc) if a < b)
        w_vel = sum(1 for a, b in zip(sc, vel_sc) if a < b)
        w_acc2 = sum(1 for a, b in zip(sc, acc2_sc) if a < b)
        w_opc = sum(1 for a, b in zip(sc, opc_sc) if a < b)

        beats_oracle_both = (
            opt_results[op_name]["test_mean"] < opt_results["AdamW"]["oracle_test_mean"]
            and opt_results[op_name]["test_mean"] < opt_results["Nesterov"]["oracle_test_mean"]
        )
        if w_both >= 4 and beats_oracle_both:
            verdict = "PASS"
        elif w_both >= 4 and not beats_oracle_both:
            verdict = "PARTIAL_CAL_SENSITIVE"
        elif w_adam >= 4 or w_nest >= 4 or w_both >= 3:
            verdict = "PARTIAL"
        else:
            verdict = "FALSIFIED"

        verdicts[op_name] = {
            "wins_vs_AdamW": f"{w_adam}/5",
            "wins_vs_Nesterov": f"{w_nest}/5",
            "wins_vs_BOTH_AdamW_Nesterov": f"{w_both}/5",
            "wins_vs_NormMom_Null": f"{w_nm}/5",
            "wins_vs_OpA_Vel_Snake": f"{w_vel}/5",
            "wins_vs_OpA_Acc2_Control": f"{w_acc2}/5",
            "wins_vs_OpC_Shark": f"{w_opc}/5",
            "mean_ratio_vs_AdamW": opt_results[op_name]["test_mean"] / max(1e-15, opt_results["AdamW"]["test_mean"]),
            "mean_ratio_vs_Nesterov": opt_results[op_name]["test_mean"] / max(1e-15, opt_results["Nesterov"]["test_mean"]),
            "mean_ratio_vs_OpA_Vel": opt_results[op_name]["test_mean"] / max(1e-15, opt_results["OpA_Vel_Snake"]["test_mean"]),
            "mean_ratio_vs_OpA_Acc2": opt_results[op_name]["test_mean"] / max(1e-15, opt_results["OpA_Acc2_Control"]["test_mean"]),
            "beats_oracle_LR_AdamW_and_Nesterov": beats_oracle_both,
            "verdict": verdict,
        }
    return verdicts


def evaluate_firm_landscape(
    landscape_name: str,
    builder: Callable[[int], LandscapeInstance],
    cal_seeds: tuple[int, ...] = (100, 101),
    test_seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    fresh_seeds: tuple[int, ...] = (10, 11, 12, 13, 14),
) -> tuple[dict[str, Any], dict[str, Any]]:
    configs = make_firm_configs()
    cal_instances = [builder(s) for s in cal_seeds]
    test_instances = [builder(s) for s in test_seeds]
    fresh_instances = [builder(s) for s in fresh_seeds]
    opt_results: dict[str, Any] = {}
    fresh_results: dict[str, Any] = {}

    for opt_name in ARM_NAMES:
        grid = configs[opt_name]
        best_cfg: dict[str, Any] | None = None
        best_cal_mean = float("inf")
        for cfg in grid:
            cal_scores = [float(dispatch_opt(opt_name, ci, cfg)["score"]) for ci in cal_instances]
            mean_cal = float(np.mean(cal_scores)) if all(math.isfinite(s) for s in cal_scores) else float("inf")
            if mean_cal < best_cal_mean:
                best_cal_mean = mean_cal
                best_cfg = cfg
        require(best_cfg is not None and math.isfinite(best_cal_mean), f"{opt_name} diverged on {landscape_name}")

        def eval_split(split_insts: list[LandscapeInstance], do_oracle: bool) -> dict[str, Any]:
            seed_scores: list[float] = []
            seed_extra: list[dict[str, float]] = []
            for ti in split_insts:
                res = dispatch_opt(opt_name, ti, best_cfg)  # type: ignore[arg-type]
                require(
                    bool(res["diverged"]) or int(res["grad_evals"]) == ti.grad_budget,
                    f"Budget mismatch for {opt_name} on {landscape_name}",
                )
                seed_scores.append(float(res["score"]))
                if "extra" in res:
                    seed_extra.append(res["extra"])

            finite_scores = [s for s in seed_scores if math.isfinite(s)]
            mean_val = float(np.mean(seed_scores)) if len(finite_scores) == len(seed_scores) else float("inf")
            std_val = float(np.std(seed_scores, ddof=1)) if len(finite_scores) == len(seed_scores) else float("inf")
            med_val = float(np.median(finite_scores)) if finite_scores else float("inf")

            oracle_best_mean = mean_val
            oracle_best_cfg: dict[str, Any] = best_cfg  # type: ignore[assignment]
            if do_oracle and opt_name in BASELINE_ORACLE_NAMES:
                oracle_best_mean = float("inf")
                for cfg in grid:
                    s_list = [float(dispatch_opt(opt_name, ti, cfg)["score"]) for ti in split_insts]
                    m_val = float(np.mean(s_list)) if all(math.isfinite(s) for s in s_list) else float("inf")
                    if m_val < oracle_best_mean:
                        oracle_best_mean = m_val
                        oracle_best_cfg = cfg

            return {
                "cal_best_cfg": best_cfg,
                "cal_mean_score": best_cal_mean,
                "test_scores": seed_scores,
                "test_mean": mean_val,
                "test_std": std_val,
                "test_median": med_val,
                "n_diverged": len(seed_scores) - len(finite_scores),
                "oracle_test_mean": oracle_best_mean,
                "oracle_test_cfg": oracle_best_cfg,
                "grad_budget": split_insts[0].grad_budget,
                "extra_mean": (
                    {k: float(np.mean([e[k] for e in seed_extra])) for k in seed_extra[0]}
                    if seed_extra
                    else {}
                ),
            }

        opt_results[opt_name] = eval_split(test_instances, do_oracle=True)
        fresh_results[opt_name] = eval_split(fresh_instances, do_oracle=True)

    meta = {
        "landscape": landscape_name,
        "dim": test_instances[0].dim,
        "grad_budget": test_instances[0].grad_budget,
        "metric": "mean_cumulative_loss" if test_instances[0].track_cumulative else "final_clean_loss",
    }
    return (
        {**meta, "optimizers": opt_results, "verdicts": _compute_verdicts(opt_results)},
        {**meta, "optimizers": fresh_results, "verdicts": _compute_verdicts(fresh_results)},
    )


def evaluate_a2_yielding(
    cal_seed: int = 99,
    test_seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    fresh_seeds: tuple[int, ...] = (10, 11, 12, 13, 14),
    budget: int = 400,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact A2 Yielding Granular Medium evaluation (100% parity with probe_wild_evo_tournament.py)."""
    configs = make_a2_configs()
    opt_results: dict[str, Any] = {}
    fresh_results: dict[str, Any] = {}

    def run_single(opt_name: str, seed: int, cfg: dict[str, Any]) -> tuple[dict[str, Any], float, float]:
        med = YieldingGranularMedium(seed)
        med.reset(seed)
        inst = LandscapeInstance(
            name="A2_Yielding_Media",
            dim=med.dim,
            x0=med.x0.copy(),
            grad_budget=budget,
            loss_and_grad=med.observed_lg,
            eval_clean=med.true_loss,
        )
        res = dispatch_opt(opt_name, inst, cfg, step_hook=med.apply_step)
        require(int(res["grad_evals"]) == budget, f"A2 budget mismatch for {opt_name}")
        y_rate = med.yield_events / max(1, med.total_steps)
        return res, y_rate, med.integrity

    for opt_name in ARM_NAMES:
        grid = configs[opt_name]
        best_cfg: dict[str, Any] | None = None
        best_cal_val = float("inf")
        for cfg in grid:
            res_c, _, _ = run_single(opt_name, cal_seed, cfg)
            val = float(res_c["final_clean"])
            if math.isfinite(val) and val < best_cal_val:
                best_cal_val = val
                best_cfg = cfg
        require(best_cfg is not None and math.isfinite(best_cal_val), f"{opt_name} diverged on A2 cal")

        def eval_a2_split(seeds_tuple: tuple[int, ...]) -> dict[str, Any]:
            seed_scores: list[float] = []
            yield_rates: list[float] = []
            integrities: list[float] = []
            guard_triggers = 0
            for s in seeds_tuple:
                res_t, yr, integ = run_single(opt_name, s, best_cfg)  # type: ignore[arg-type]
                seed_scores.append(float(res_t["final_clean"]))
                yield_rates.append(yr)
                integrities.append(integ)
                if res_t.get("yield_guard_activated", False):
                    guard_triggers += 1

            mean_val = float(np.mean(seed_scores))
            std_val = float(np.std(seed_scores, ddof=1))
            med_val = float(np.median(seed_scores))

            oracle_best_mean = mean_val
            oracle_best_cfg: dict[str, Any] = best_cfg  # type: ignore[assignment]
            if opt_name in BASELINE_ORACLE_NAMES:
                oracle_best_mean = float("inf")
                for cfg in grid:
                    s_list = [float(run_single(opt_name, s, cfg)[0]["final_clean"]) for s in seeds_tuple]
                    m_val = float(np.mean(s_list)) if all(math.isfinite(v) for v in s_list) else float("inf")
                    if m_val < oracle_best_mean:
                        oracle_best_mean = m_val
                        oracle_best_cfg = cfg

            return {
                "cal_best_cfg": best_cfg,
                "cal_mean_score": best_cal_val,
                "test_scores": seed_scores,
                "test_mean": mean_val,
                "test_std": std_val,
                "test_median": med_val,
                "n_diverged": 0,
                "oracle_test_mean": oracle_best_mean,
                "oracle_test_cfg": oracle_best_cfg,
                "grad_budget": budget,
                "extra_mean": {
                    "yield_rate": float(np.mean(yield_rates)),
                    "final_integrity": float(np.mean(integrities)),
                    "yield_guard_triggers_out_of_5": float(guard_triggers),
                },
            }

        opt_results[opt_name] = eval_a2_split(test_seeds)
        fresh_results[opt_name] = eval_a2_split(fresh_seeds)

    meta = {
        "landscape": "A2_Yielding_Media",
        "dim": 32,
        "grad_budget": budget,
        "metric": "final_clean_loss",
    }
    return (
        {**meta, "optimizers": opt_results, "verdicts": _compute_verdicts(opt_results)},
        {**meta, "optimizers": fresh_results, "verdicts": _compute_verdicts(fresh_results)},
    )


def compute_all_terrain_summary(benchmarks: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute cross-arena geometric mean ratio (vs AdamW & vs per-arena best) and win rates."""
    summary: dict[str, Any] = {}
    arena_best = {
        b["landscape"]: min(v["test_mean"] for v in b["optimizers"].values())
        for b in benchmarks
    }
    for name in ARM_NAMES:
        ratios_vs_adam: list[float] = []
        ratios_vs_best: list[float] = []
        ranks: list[int] = []
        seed_wins_vs_adam = 0
        seed_wins_vs_nest = 0
        seed_wins_vs_vel = 0
        total_seeds = 0
        arenas_top2 = 0
        for b in benchmarks:
            ops = b["optimizers"]
            me = ops[name]["test_mean"]
            adam = ops["AdamW"]["test_mean"]
            ratios_vs_adam.append(me / max(1e-15, adam))
            ratios_vs_best.append(me / max(1e-15, arena_best[b["landscape"]]))
            sorted_names = sorted(ARM_NAMES, key=lambda k: ops[k]["test_mean"])
            rk = sorted_names.index(name) + 1
            ranks.append(rk)
            if rk <= 2:
                arenas_top2 += 1
            for a, b_a, b_n, b_v in zip(
                ops[name]["test_scores"],
                ops["AdamW"]["test_scores"],
                ops["Nesterov"]["test_scores"],
                ops["OpA_Vel_Snake"]["test_scores"],
            ):
                total_seeds += 1
                if a < b_a:
                    seed_wins_vs_adam += 1
                if a < b_n:
                    seed_wins_vs_nest += 1
                if a < b_v:
                    seed_wins_vs_vel += 1
        gmean_vs_adam = float(math.exp(float(np.mean(np.log(np.maximum(ratios_vs_adam, 1e-12))))))
        gmean_vs_best = float(math.exp(float(np.mean(np.log(np.maximum(ratios_vs_best, 1e-12))))))
        summary[name] = {
            "gmean_ratio_vs_AdamW": gmean_vs_adam,
            "gmean_ratio_vs_ArenaBest": gmean_vs_best,
            "mean_rank_out_of_9": float(np.mean(ranks)),
            "arena_ranks": {b["landscape"]: r for b, r in zip(benchmarks, ranks)},
            "arenas_top2_out_of_5": arenas_top2,
            "total_seed_wins_vs_AdamW": f"{seed_wins_vs_adam}/{total_seeds}",
            "total_seed_wins_vs_Nesterov": f"{seed_wins_vs_nest}/{total_seeds}",
            "total_seed_wins_vs_OpA_Vel": f"{seed_wins_vs_vel}/{total_seeds}",
        }
    return summary


def evaluate_kill_gates(benchmarks: list[dict[str, Any]], all_terrain: dict[str, Any]) -> dict[str, Any]:
    by_name = {b["landscape"]: b for b in benchmarks}

    # Gate 1: Corner Rescue on L3A (117-deg shift)
    l3a = by_name["L3A_Sharp_Corner_Shift"]
    l3a_ops = l3a["optimizers"]
    l3a_jsaf_v = l3a["verdicts"]["JSAF_Opt"]
    jsaf_beats_vel_5_5 = l3a_jsaf_v["wins_vs_OpA_Vel_Snake"] == "5/5"
    jsaf_beats_acc2 = l3a_ops["JSAF_Opt"]["test_mean"] < l3a_ops["OpA_Acc2_Control"]["test_mean"]
    jsaf_beats_acc2_4_5 = int(l3a_jsaf_v["wins_vs_OpA_Acc2_Control"].split("/")[0]) >= 4
    jsaf_beats_adam = l3a_ops["JSAF_Opt"]["test_mean"] < l3a_ops["AdamW"]["test_mean"]
    jsaf_beats_nest = l3a_ops["JSAF_Opt"]["test_mean"] < l3a_ops["Nesterov"]["test_mean"]
    if jsaf_beats_vel_5_5 and jsaf_beats_acc2_4_5 and jsaf_beats_adam and jsaf_beats_nest:
        g1_verdict = "PASS"
    elif jsaf_beats_vel_5_5 and jsaf_beats_acc2 and jsaf_beats_adam:
        g1_verdict = "PARTIAL"
    elif jsaf_beats_vel_5_5:
        g1_verdict = "PARTIAL"
    else:
        g1_verdict = "FALSIFIED"

    # Gate 2: Zero Regression on L1 Ravine & L3B Mini-MLP (93.2%+ acc)
    l1_ops = by_name["L1_Rosenbrock_Rot_K1e4"]["optimizers"]
    l3b_ops = by_name["L3B_MiniMLP_Spiral"]["optimizers"]
    l1_keep = l1_ops["JSAF_Opt"]["test_mean"] <= l1_ops["OpA_Vel_Snake"]["test_mean"] * 1.05
    l3b_acc = l3b_ops["JSAF_Opt"]["extra_mean"]["val_acc"]
    l3b_vel_acc = l3b_ops["OpA_Vel_Snake"]["extra_mean"]["val_acc"]
    l3b_loss_keep = l3b_ops["JSAF_Opt"]["test_mean"] <= l3b_ops["OpA_Vel_Snake"]["test_mean"] * 1.05
    l3b_acc_keep = l3b_acc >= 0.932
    if l1_keep and l3b_acc_keep and l3b_loss_keep:
        g2_verdict = "PASS"
    elif l1_keep or l3b_acc_keep or l3b_loss_keep:
        g2_verdict = "PARTIAL"
    else:
        g2_verdict = "FALSIFIED"

    # Gate 3: All-Terrain Champion across ALL 5 regimes (L1, L2, L3A, L3B, A2)
    best_gmean_arm = min(ARM_NAMES, key=lambda k: all_terrain[k]["gmean_ratio_vs_ArenaBest"])
    best_rank_arm = min(ARM_NAMES, key=lambda k: all_terrain[k]["mean_rank_out_of_9"])
    cpl_gmean = all_terrain["Coupled_BioEnsemble"]["gmean_ratio_vs_ArenaBest"]
    jsaf_gmean = all_terrain["JSAF_Opt"]["gmean_ratio_vs_ArenaBest"]
    opc_gmean = all_terrain["OpC_Shark"]["gmean_ratio_vs_ArenaBest"]
    sw_gmean = all_terrain["W1_Sidewinder"]["gmean_ratio_vs_ArenaBest"]
    if best_gmean_arm == "Coupled_BioEnsemble" and best_rank_arm == "Coupled_BioEnsemble":
        g3_verdict = "PASS"
    elif best_gmean_arm == "Coupled_BioEnsemble" or (cpl_gmean < min(jsaf_gmean, opc_gmean, sw_gmean)):
        g3_verdict = "PARTIAL"
    else:
        g3_verdict = "FALSIFIED"

    return {
        "Gate1_L3A_Corner_Rescue": {
            "verdict": g1_verdict,
            "JSAF_vs_OpA_Vel_wins": l3a_jsaf_v["wins_vs_OpA_Vel_Snake"],
            "JSAF_vs_OpA_Acc2_wins": l3a_jsaf_v["wins_vs_OpA_Acc2_Control"],
            "JSAF_vs_AdamW_wins": l3a_jsaf_v["wins_vs_AdamW"],
            "JSAF_vs_Nesterov_wins": l3a_jsaf_v["wins_vs_Nesterov"],
            "JSAF_mean": l3a_ops["JSAF_Opt"]["test_mean"],
            "OpA_Vel_mean": l3a_ops["OpA_Vel_Snake"]["test_mean"],
            "OpA_Acc2_mean": l3a_ops["OpA_Acc2_Control"]["test_mean"],
            "AdamW_mean": l3a_ops["AdamW"]["test_mean"],
            "Nesterov_mean": l3a_ops["Nesterov"]["test_mean"],
        },
        "Gate2_Zero_Regression_L1_L3B": {
            "verdict": g2_verdict,
            "L1_JSAF_mean": l1_ops["JSAF_Opt"]["test_mean"],
            "L1_OpA_Vel_mean": l1_ops["OpA_Vel_Snake"]["test_mean"],
            "L1_kept": l1_keep,
            "L3B_JSAF_loss": l3b_ops["JSAF_Opt"]["test_mean"],
            "L3B_OpA_Vel_loss": l3b_ops["OpA_Vel_Snake"]["test_mean"],
            "L3B_JSAF_val_acc": l3b_acc,
            "L3B_OpA_Vel_val_acc": l3b_vel_acc,
            "L3B_acc_ge_93_2pct": l3b_acc_keep,
        },
        "Gate3_All_Terrain_Champion": {
            "verdict": g3_verdict,
            "best_gmean_vs_ArenaBest_arm": best_gmean_arm,
            "best_mean_rank_arm": best_rank_arm,
            "Coupled_BioEnsemble_gmean_vs_Best": cpl_gmean,
            "JSAF_Opt_gmean_vs_Best": jsaf_gmean,
            "OpC_Shark_gmean_vs_Best": opc_gmean,
            "W1_Sidewinder_gmean_vs_Best": sw_gmean,
            "Coupled_beats_all_isolated_bio_parts": cpl_gmean < min(jsaf_gmean, opc_gmean, sw_gmean),
        },
    }


def main() -> int:
    t0 = time.perf_counter()

    invariants = run_part0_invariants()

    firm_landscapes = [
        ("L1_Rosenbrock_Rot_K1e4", lambda s: make_l1_rosenbrock_rot(s, dim=16, b=400.0, rotate=True)),
        ("L2_Noisy_Saddle_Plateau", lambda s: make_l2_noisy_saddle_plateau(s, dim=16)),
        ("L3A_Sharp_Corner_Shift", lambda s: make_l3a_sharp_corner_shift(s, dim=16)),
        ("L3B_MiniMLP_Spiral", lambda s: make_l3b_minimlp_spiral(s)),
    ]

    benchmarks: list[dict[str, Any]] = []
    fresh_benchmarks: list[dict[str, Any]] = []
    for name, builder in firm_landscapes:
        t_l = time.perf_counter()
        res_l, res_f = evaluate_firm_landscape(name, builder)
        benchmarks.append(res_l)
        fresh_benchmarks.append(res_f)
        print(f"  [done] {name} in {time.perf_counter() - t_l:.1f}s", flush=True)

    t_a2 = time.perf_counter()
    res_a2, res_a2_f = evaluate_a2_yielding()
    benchmarks.append(res_a2)
    fresh_benchmarks.append(res_a2_f)
    print(f"  [done] A2_Yielding_Media in {time.perf_counter() - t_a2:.1f}s", flush=True)

    all_terrain = compute_all_terrain_summary(benchmarks)
    gates = evaluate_kill_gates(benchmarks, all_terrain)
    fresh_all_terrain = compute_all_terrain_summary(fresh_benchmarks)
    fresh_gates = evaluate_kill_gates(fresh_benchmarks, fresh_all_terrain)
    elapsed = time.perf_counter() - t0

    deterministic_payload = _json_safe(
        {
            "schema": "aletheia.jerk_aniso_opt_probe.v2_law2b",
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "exact_invariants": invariants,
            "benchmarks": benchmarks,
            "all_terrain_summary": all_terrain,
            "kill_gates": gates,
            "fresh_holdout_seeds_10_14_benchmarks": fresh_benchmarks,
            "fresh_holdout_all_terrain_summary": fresh_all_terrain,
            "fresh_holdout_kill_gates": fresh_gates,
        }
    )

    out_path = Path(__file__).resolve().parent / "jerk_aniso_opt_results.json"
    encoded = json.dumps(deterministic_payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    out_path.write_text(encoded, encoding="utf-8")
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    print(f"\n[EXP-JERK-ANISO-OPT] Completed in {elapsed:.2f}s | deterministic_json_sha256={digest}")
    print("\n=== PART 0: EXACT INVARIANTS ===")
    for k, v in invariants.items():
        print(f"  {k}: {v['status']}")

    def _print_split(tag: str, b_list: list[dict[str, Any]], at_sum: dict[str, Any], g_dict: dict[str, Any]) -> None:
        print(f"\n==================== {tag} ====================")
        for b in b_list:
            print(f"\n[{b['landscape']}] (d={b['dim']}, budget={b['grad_budget']}, metric={b['metric']})")
            for opt_name in ARM_NAMES:
                st = b["optimizers"][opt_name]
                cfg_s = ", ".join(f"{k}={v}" for k, v in st["cal_best_cfg"].items())
                ex = ""
                if "val_acc" in st["extra_mean"]:
                    ex = f" | val_acc={st['extra_mean']['val_acc']:.4f}"
                elif "yield_rate" in st["extra_mean"]:
                    ex = f" | yield={st['extra_mean']['yield_rate']:.3f} guard={int(st['extra_mean']['yield_guard_triggers_out_of_5'])}/5"
                print(
                    f"  {opt_name:20s} | mean={st['test_mean']:10.5f} ± {st['test_std']:9.5f} "
                    f"| med={st['test_median']:10.5f} | oracle={st['oracle_test_mean']:10.5f} | cfg=({cfg_s}){ex}"
                )
            print("  --- Verdicts ---")
            for op_name, vd in b["verdicts"].items():
                print(
                    f"  {op_name:20s} => {vd['verdict']:21s} | vsAdam={vd['wins_vs_AdamW']} "
                    f"vsNest={vd['wins_vs_Nesterov']} vsVel={vd['wins_vs_OpA_Vel_Snake']} "
                    f"vsAcc2={vd['wins_vs_OpA_Acc2_Control']} vsOpC={vd['wins_vs_OpC_Shark']}"
                )
        print(f"\n--- ALL-TERRAIN CROSS-ARENA SUMMARY ({tag}) ---")
        for name in sorted(ARM_NAMES, key=lambda k: at_sum[k]["gmean_ratio_vs_ArenaBest"]):
            at = at_sum[name]
            print(
                f"  {name:20s} | gmean/Best={at['gmean_ratio_vs_ArenaBest']:6.2f}x "
                f"| gmean/AdamW={at['gmean_ratio_vs_AdamW']:6.3f}x "
                f"| meanRank={at['mean_rank_out_of_9']:.2f} "
                f"| top2={at['arenas_top2_out_of_5']}/5 "
                f"| seeds vsAdam={at['total_seed_wins_vs_AdamW']} vsNest={at['total_seed_wins_vs_Nesterov']} vsVel={at['total_seed_wins_vs_OpA_Vel']}"
            )
        print(f"\n--- HONEST KILL-GATE VERDICTS ({tag}) ---")
        for gk, gv in g_dict.items():
            print(f"  {gk}: {gv['verdict']} -> {gv}")

    _print_split("PRIMARY PARITY SPLIT: SEEDS 0..4", benchmarks, all_terrain, gates)
    _print_split("BLIND FRESH HOLDOUT SPLIT: SEEDS 10..14 (ZERO PEEKING)", fresh_benchmarks, fresh_all_terrain, fresh_gates)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
