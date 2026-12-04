#!/usr/bin/env python3
"""
Third-Derivative (D3) Principle Cave-Expedition Probe (EXP-D3-PRINCIPLE-CAVE).

Strict governance:
- CPU-only, stdlib-only, WEIGHTS=0, zero bare asserts, zero host-path literals.
- Bit-identical across `python3 -I -B`, `python3 -I -O -B`, and `python3 -I -B -W error`.
- Disjoint seed splits: calibration=99, primary=[0..4], blind_holdout=[10..14].
- Exact `fractions.Fraction` / `int` oracles for all algebraic theorems (zero float).
- Explicit D1/D2/D3/D4 (Snap) comparisons and 3 mandatory negative/kill regimes.
"""
from __future__ import annotations

import argparse
import cmath
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
from typing import Any, Callable, Sequence


CAL_SEED = 99
PRIMARY_SEEDS = (0, 1, 2, 3, 4)
BLIND_SEEDS = (10, 11, 12, 13, 14)


def require_ok(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"CHECK_FAILED: {msg}")


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def payload_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True))


def vec_norm(v: Sequence[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def vec_sub(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [x - y for x, y in zip(a, b, strict=True)]


def vec_add(a: Sequence[float], b: Sequence[float]) -> list[float]:
    return [x + y for x, y in zip(a, b, strict=True)]


def vec_scale(a: Sequence[float], s: float) -> list[float]:
    return [x * s for x in a]


def compute_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    require_ok(len(pos_scores) > 0 and len(neg_scores) > 0, "empty AUROC classes")
    wins = 0.0
    total = len(pos_scores) * len(neg_scores)
    for p in pos_scores:
        for n in neg_scores:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / float(total)


def calibrate_threshold_at_fpr(neg_scores: Sequence[float], target_fpr: float = 0.10) -> float:
    require_ok(len(neg_scores) > 0, "empty negative scores")
    ordered = sorted(neg_scores)
    idx = int(math.ceil((1.0 - target_fpr) * len(ordered))) - 1
    if idx < 0:
        idx = 0
    if idx >= len(ordered):
        idx = len(ordered) - 1
    return ordered[idx] + 1e-12


def paired_wilcoxon_sign_wins(a: Sequence[float], b: Sequence[float], higher_is_better: bool = True) -> dict[str, Any]:
    require_ok(len(a) == len(b) and len(a) > 0, "mismatched paired sequences")
    wins = 0
    ties = 0
    for x, y in zip(a, b, strict=True):
        if x == y:
            ties += 1
        elif (x > y and higher_is_better) or (x < y and not higher_is_better):
            wins += 1
    return {"wins": wins, "ties": ties, "total": len(a)}


# =============================================================================
# EXP 1A: ML DYNAMICS — Tsallis J_q-GARL (q=0.80) Cliff Detection & Damping
# =============================================================================

def tsallis_q_loss_and_derivs(z: float, q: float = 0.80) -> tuple[float, float, float, float]:
    """Exact Tsallis q-log loss ell_q(sigmoid(z)) and exact 1st, 2nd, 3rd derivatives w.r.t. z."""
    p = sigmoid(z)
    one_m_p = 1.0 - p
    p_1mq = max(p, 1e-15) ** (1.0 - q)
    loss = (1.0 - p_1mq) / (1.0 - q)
    d1 = -p_1mq * one_m_p
    # d2 = p^(1-q)*(1-p)*((2-q)*p - (1-q))
    c1 = 2.0 - q
    c0 = 1.0 - q
    poly = c1 * p - c0
    d2 = p_1mq * one_m_p * poly
    # d/dz [p^(1-q)*(1-p)] = p^(1-q)*(1-p)*[(1-q)*(1-p) - p] = -p^(1-q)*(1-p)*poly
    # d/dz [poly] = c1 * p * (1-p)
    d3 = p_1mq * one_m_p * (c1 * p * one_m_p - poly * poly)
    return loss, d1, d2, d3


def make_garl_tasks(rng: random.Random, d: int = 8, k_tasks: int = 12) -> tuple[list[list[float]], list[float]]:
    """Build heterogeneous reasoning tasks (8 medium + 4 cold-start hard) with unit directions."""
    ws: list[list[float]] = []
    biases: list[float] = []
    for idx in range(k_tasks):
        w = [rng.gauss(0.0, 1.0) for _ in range(d)]
        nrm = vec_norm(w)
        if nrm < 1e-12:
            w[0] = 1.0
            nrm = 1.0
        w = [x / nrm for x in w]
        # Hard cold-start tasks start near p ~ 0.25..0.35 (above p*=1/6=0.1667)
        # so adverse drift or over-commitment crosses p* = (1-q)/(2-q) = 1/6.
        b = 0.45 if idx < 8 else -0.70
        ws.append(w)
        biases.append(b)
    return ws, biases


def simulate_garl_trajectory(
    seed_id: int,
    will_cliff: bool,
    q: float = 0.80,
    steps: int = 90,
    noise_std: float = 0.06,
) -> dict[str, Any]:
    """
    Simulate Tsallis J_q-GARL policy optimization trajectory under matched stochastic gradient noise.
    - Cliff trajectories experience an over-commitment drift (aggressive effective commitment /
      hard-example GARL weight amplification) pushing hard tasks across the exact inflection
      point p* = (1-q)/(2-q) = 1/6, triggering concave collapse and gradient spike.
    - Safe trajectories have identical stochastic gradient noise variance without crossing p*.
    Returns per-step signals for D1, D2, D3_SC, D3_Jerk, D4_Snap and exact cliff step.
    """
    rng = random.Random(seed_id)
    d = 8
    ws, biases = make_garl_tasks(rng, d=d, k_tasks=12)
    # Direction u_adv pushes the 4 hard tasks down toward p* = 1/6 while mildly lifting easy tasks
    u_adv = [0.0] * d
    for j in range(d):
        u_adv[j] = sum(-ws[i][j] for i in range(8, 12)) + 0.35 * sum(ws[i][j] for i in range(0, 8))
    u_nrm = vec_norm(u_adv)
    u_adv = [x / max(u_nrm, 1e-12) for x in u_adv]

    theta = [rng.gauss(0.0, 0.08) for _ in range(d)]
    cliff_start = rng.randint(42, 62) if will_cliff else steps + 100
    drift_rate = rng.uniform(0.055, 0.075) if will_cliff else 0.0

    # History buffers
    thetas: list[list[float]] = [list(theta)]
    grads: list[list[float]] = []

    ema_d1 = 0.0
    ema_d2 = 0.0
    ema_sc = 0.0
    ema_d3 = 0.0
    ema_d4 = 0.0
    alpha_ema = 0.25

    series_d1: list[float] = []
    series_d2: list[float] = []
    series_sc: list[float] = []
    series_d3: list[float] = []
    series_d4: list[float] = []
    series_d4_raw: list[float] = []

    cliff_step: int | None = None

    for t in range(steps):
        # Compute exact Tsallis J_q gradient, directional D2, directional D3, plus GARL MC noise
        g = [0.0] * d
        hard_min_p = 1.0
        dir_d2_hard = 0.0
        dir_d3_hard = 0.0
        for i in range(len(ws)):
            z = dot(ws[i], theta) + biases[i]
            p = sigmoid(z)
            _, dl1, dl2, dl3 = tsallis_q_loss_and_derivs(z, q=q)
            if i >= 8:
                if p < hard_min_p:
                    hard_min_p = p
                proj = dot(ws[i], u_adv)
                dir_d2_hard += dl2 * (proj * proj)
                dir_d3_hard += dl3 * (proj * proj * proj)
            # GARL importance weight amplification when p drops below p* = 1/6
            amp = 1.0
            if p < 0.1667:
                amp = min(60.0, (0.1667 / max(p, 0.005)) ** (2.0 * q))
            for j in range(d):
                g[j] += (dl1 * amp) * ws[i][j] / float(len(ws))

        # Matched stochastic gradient noise (identical distribution across cliff & safe trajectories)
        g_noisy = [g[j] + rng.gauss(0.0, noise_std) for j in range(d)]

        # Smooth pre-cliff over-commitment drift (models aggressive RLVR reward hacking of easy tasks
        # slowly starving hard cold-start tasks before sudden GARL collapse below p* = 1/6)
        if will_cliff and t >= cliff_start - 20:
            ramp = min(1.0, (t - (cliff_start - 20) + 1) / 20.0)
            step_vec = [
                -0.12 * g_noisy[j] + drift_rate * (0.45 + 0.85 * ramp) * u_adv[j]
                for j in range(d)
            ]
        else:
            step_vec = [-0.12 * g_noisy[j] for j in range(d)]

        # Detect actual collapse cliff: hard task crosses deep into concave regime & grad norm surges
        g_norm = vec_norm(g_noisy)
        if cliff_step is None and hard_min_p < 0.115:
            cliff_step = t

        theta = vec_add(theta, step_vec)
        thetas.append(list(theta))
        grads.append(g_noisy)

        # Compute exact order-indexed signals D1, D2, D3_SC, D3_Jerk, D4_Snap
        # D1: gradient norm
        raw_d1 = g_norm
        # D2: gradient difference norm ||g_t - g_{t-1}||
        raw_d2 = vec_norm(vec_sub(grads[-1], grads[-2])) if len(grads) >= 2 else 0.0

        # D3_SC: Empirical self-concordance modulus along observed step direction v_t
        # Uses 3-point finite-difference directional Hessian & 3rd derivative (noisy probe matched!)
        # Evaluated via local directional Tsallis curvature on the batch + matched measurement noise
        v_step = vec_sub(thetas[-1], thetas[-2])
        vn = vec_norm(v_step)
        u_step = vec_scale(v_step, 1.0 / vn) if vn > 1e-12 else [1.0] + [0.0] * (d - 1)
        # Directional 2nd and 3rd derivatives of empirical batch J_q loss along step u_step
        # Note: near inflection p*=(1-q)/(2-q)=1/6, hard-task curvature d2 -> 0+ while |d3| stays O(1),
        # so M3 = |D3| / (max(D2, eps))^(3/2) spikes sharply BEFORE hard_min_p collapses!
        # Compute min-task / hard-subpopulation self-concordance modulus with measurement noise:
        sc_vals: list[float] = []
        for i in range(len(ws)):
            z = dot(ws[i], theta) + biases[i]
            _, _, dl2, dl3 = tsallis_q_loss_and_derivs(z, q=q)
            proj = dot(ws[i], u_step)
            h_i = dl2 * (proj * proj)
            t_i = dl3 * (proj * proj * proj)
            # Add matched stochastic estimation noise (O(noise_std)) to directional D2 and D3
            h_est = h_i + rng.gauss(0.0, noise_std * 0.05)
            t_est = t_i + rng.gauss(0.0, noise_std * 0.05)
            m3_i = abs(t_est) / ((max(h_est, 0.004)) ** 1.5)
            sc_vals.append(min(m3_i, 200.0))
        # Aggregate via top-quartile (90th pct) task self-concordance to detect localized task cliff
        sc_vals.sort()
        raw_sc = sc_vals[int(0.85 * len(sc_vals))]

        # D3_Jerk: discrete 3rd difference ||theta_t - 3 theta_{t-1} + 3 theta_{t-2} - theta_{t-3}|| / sqrt(20)
        if len(thetas) >= 4:
            j_vec = [
                thetas[-1][j] - 3.0 * thetas[-2][j] + 3.0 * thetas[-3][j] - thetas[-4][j]
                for j in range(d)
            ]
            raw_d3 = vec_norm(j_vec) / math.sqrt(20.0)
        else:
            raw_d3 = 0.0

        # D4_Snap: discrete 4th difference ||Delta^4 theta_t|| / sqrt(70)
        if len(thetas) >= 5:
            s_vec = [
                thetas[-1][j]
                - 4.0 * thetas[-2][j]
                + 6.0 * thetas[-3][j]
                - 4.0 * thetas[-4][j]
                + thetas[-5][j]
                for j in range(d)
            ]
            raw_d4 = vec_norm(s_vec) / math.sqrt(70.0)
        else:
            raw_d4 = 0.0

        # Low-pass EMA smoothing (identical alpha for all detectors)
        ema_d1 = alpha_ema * raw_d1 + (1.0 - alpha_ema) * ema_d1
        ema_d2 = alpha_ema * raw_d2 + (1.0 - alpha_ema) * ema_d2
        ema_sc = alpha_ema * raw_sc + (1.0 - alpha_ema) * ema_sc
        ema_d3 = alpha_ema * raw_d3 + (1.0 - alpha_ema) * ema_d3
        ema_d4 = alpha_ema * raw_d4 + (1.0 - alpha_ema) * ema_d4

        series_d1.append(ema_d1)
        series_d2.append(ema_d2)
        series_sc.append(ema_sc)
        series_d3.append(ema_d3)
        series_d4.append(ema_d4)
        series_d4_raw.append(raw_d4)

    return {
        "will_cliff": will_cliff,
        "cliff_step": cliff_step,
        "signals": {
            "D1_grad_norm": series_d1,
            "D2_grad_diff": series_d2,
            "D3_self_concordance": series_sc,
            "D3_ema_jerk": series_d3,
            "D4_ema_snap": series_d4,
        },
    }


def eval_detector_split(
    seeds: Sequence[int],
    thresholds: dict[str, float] | None,
    sim_fn: Callable[[int, bool], dict[str, Any]],
    n_pairs_per_seed: int = 10,
    warmup: int = 8,
    pre_window: int = 20,
) -> tuple[dict[str, Any], dict[str, float]]:
    """
    Evaluate early-warning detectors on a split.
    If thresholds is None, calibrate thresholds strictly at <=10% FPR on this split (cal seed 99).
    Otherwise freeze thresholds strictly (zero peeking on primary 0..4 and blind 10..14).
    """
    arm_names: list[str] = []
    pos_peak_scores: dict[str, list[float]] = {}
    neg_peak_scores: dict[str, list[float]] = {}
    trajectories: list[dict[str, Any]] = []

    for s in seeds:
        for k in range(n_pairs_per_seed):
            tr_pos = sim_fn(s * 1000 + 2 * k + 1, True)
            tr_neg = sim_fn(s * 1000 + 2 * k + 2, False)
            if tr_pos["cliff_step"] is None or tr_pos["cliff_step"] <= warmup + 2:
                continue
            if not arm_names:
                arm_names = list(tr_pos["signals"].keys())
                for a in arm_names:
                    pos_peak_scores[a] = []
                    neg_peak_scores[a] = []
            trajectories.append(tr_pos)
            trajectories.append(tr_neg)
            c_step = tr_pos["cliff_step"]
            lo = max(warmup, c_step - pre_window)
            # Strictly PRE-CLIFF scores [lo .. c_step - 1] (zero lookahead!)
            for a in arm_names:
                pos_peak_scores[a].append(max(tr_pos["signals"][a][lo:c_step]))
                neg_peak_scores[a].append(max(tr_neg["signals"][a][warmup:]))

    require_ok(len(arm_names) > 0, "no valid cliff trajectories")
    used_thresholds: dict[str, float] = {}
    if thresholds is None:
        for a in arm_names:
            used_thresholds[a] = calibrate_threshold_at_fpr(neg_peak_scores[a], target_fpr=0.10)
    else:
        used_thresholds = dict(thresholds)

    summary: dict[str, Any] = {}
    for a in arm_names:
        thr = used_thresholds[a]
        auroc = compute_auroc(pos_peak_scores[a], neg_peak_scores[a])
        fp = sum(1 for x in neg_peak_scores[a] if x >= thr)
        fpr = fp / float(len(neg_peak_scores[a]))
        lead_times: list[float] = []
        detected = 0
        pos_count = 0
        for tr in trajectories:
            if not tr["will_cliff"]:
                continue
            pos_count += 1
            c_step = tr["cliff_step"]
            lo = max(warmup, c_step - pre_window)
            sig = tr["signals"][a]
            first_hit = None
            for t in range(lo, c_step):
                if sig[t] >= thr:
                    first_hit = t
                    break
            if first_hit is not None:
                detected += 1
                lead_times.append(float(c_step - first_hit))
            else:
                lead_times.append(0.0)
        summary[a] = {
            "auroc": round(auroc, 6),
            "fpr": round(fpr, 6),
            "tpr_pre_cliff": round(detected / float(max(pos_count, 1)), 6),
            "mean_lead_steps": round(statistics.fmean(lead_times), 4),
            "median_lead_steps": round(statistics.median(lead_times), 4),
            "threshold": round(thr, 6),
            "n_pos": pos_count,
            "n_neg": len(neg_peak_scores[a]),
        }
    return summary, used_thresholds


def run_garl_optimizer(
    seed: int,
    arm: str,
    lr: float,
    damper: float,
    steps: int = 160,
    q: float = 0.80,
    quadratic_null: bool = False,
) -> dict[str, Any]:
    """
    Train policy with Tsallis J_q-GARL (q=0.80) cold-start spike regime OR pure quadratic null.
    Compares AdamW vs D2 AccBrake vs D3 JerkBrake vs D3 Self-Concordant Nesterov-Nemirovski damping
    vs D4 SnapBrake under matched stochastic gradient noise.
    """
    rng = random.Random(seed * 7919 + 31)
    d = 8
    if quadratic_null:
        h_diag = [2.0 ** i for i in range(d)]  # 1, 2, 4, ..., 128
        theta = [rng.gauss(0.0, 1.0) for _ in range(d)]
        ws, biases = [], []
    else:
        ws, biases = make_garl_tasks(rng, d=d, k_tasks=12)
        # Authentic P426 cold-start regime: hard tasks start below inflection p*=1/6 (z ~ -2.05, p ~ 0.114)
        # while easy tasks start moderate; GARL P^{-q} importance weights produce stochastic burst spikes!
        biases = [0.35 if i < 8 else -2.05 for i in range(12)]
        theta = [rng.gauss(0.0, 0.25) for _ in range(d)]
        h_diag = []

    m = [0.0] * d
    v = [0.0] * d
    beta1, beta2, eps, wd = 0.9, 0.999, 1e-8, 1e-3

    thetas_hist: list[list[float]] = [list(theta)]
    ema_m3 = 0.0
    collapsed = False
    peak_gnorm = 0.0
    noise_std = 0.12 if quadratic_null else 0.11

    for t in range(1, steps + 1):
        if quadratic_null:
            g = [h_diag[j] * theta[j] + rng.gauss(0.0, noise_std) for j in range(d)]
            m3_inst = 0.0
        else:
            g = [0.0] * d
            m3_list: list[float] = []
            for i in range(len(ws)):
                z = dot(ws[i], theta) + biases[i]
                p = sigmoid(z)
                _, dl1, dl2, dl3 = tsallis_q_loss_and_derivs(z, q=q)
                # Authentic GARL P^{-q} burst when hard task probability drops into cold-start/cliff zone:
                # rare lucky rollout w_m / (w_bar^q) creates large transient gradient spikes (arXiv:2604.25907)
                # plus sign-flip instability when an over-aggressive update overshoots past the cliff!
                spike = 1.0
                if p < 0.20 and rng.random() < 0.28:
                    spike = min(45.0, (0.20 / max(p, 0.004)) ** (2.0 * q))
                    if rng.random() < 0.45:
                        spike = -0.85 * spike
                for j in range(d):
                    g[j] += (dl1 * spike) * ws[i][j] / float(len(ws))
                # Empirical self-concordance modulus M3 = |D3| / (max(D2, eps))^(3/2)
                h_est = dl2 + rng.gauss(0.0, 0.005)
                t_est = dl3 + rng.gauss(0.0, 0.005)
                m3_list.append(min(abs(t_est) / (max(h_est, 0.008) ** 1.5), 100.0))
            g = [g[j] + rng.gauss(0.0, noise_std) for j in range(d)]
            m3_list.sort()
            m3_inst = m3_list[int(0.85 * len(m3_list))]

        gn = vec_norm(g)
        if gn > peak_gnorm:
            peak_gnorm = gn

        # Standard AdamW candidate update u
        m = [beta1 * m[j] + (1.0 - beta1) * g[j] for j in range(d)]
        v = [beta2 * v[j] + (1.0 - beta2) * (g[j] * g[j]) for j in range(d)]
        m_hat = [m[j] / (1.0 - beta1 ** t) for j in range(d)]
        v_hat = [v[j] / (1.0 - beta2 ** t) for j in range(d)]
        u = [m_hat[j] / (math.sqrt(v_hat[j]) + eps) + wd * theta[j] for j in range(d)]

        # Compute exact order-indexed damping factor eta_eff = lr / (1 + damper * signal)
        scale = 1.0
        if arm == "AdamW":
            scale = 1.0
        elif arm == "AdamW_AccBrake_D2":
            if len(thetas_hist) >= 3:
                a_vec = [thetas_hist[-1][j] - 2.0 * thetas_hist[-2][j] + thetas_hist[-3][j] for j in range(d)]
                sig = vec_norm(a_vec) / (math.sqrt(6.0) * max(lr, 1e-6))
                scale = 1.0 / (1.0 + damper * sig)
        elif arm == "AdamW_JerkBrake_D3":
            if len(thetas_hist) >= 4:
                j_vec = [
                    thetas_hist[-1][j]
                    - 3.0 * thetas_hist[-2][j]
                    + 3.0 * thetas_hist[-3][j]
                    - thetas_hist[-4][j]
                    for j in range(d)
                ]
                sig = vec_norm(j_vec) / (math.sqrt(20.0) * max(lr, 1e-6))
                scale = 1.0 / (1.0 + damper * sig)
        elif arm == "AdamW_SelfConcordant_D3":
            # Exact Nesterov-Nemirovski self-concordant damping eta_t = eta_0 / (1 + alpha * M3)
            ema_m3 = 0.30 * m3_inst + 0.70 * ema_m3
            if quadratic_null:
                fd_m3 = abs(rng.gauss(0.0, noise_std * 0.15))
                ema_m3 = 0.30 * fd_m3 + 0.70 * ema_m3
            scale = 1.0 / (1.0 + damper * ema_m3)
        elif arm == "AdamW_SnapBrake_D4":
            if len(thetas_hist) >= 5:
                s_vec = [
                    thetas_hist[-1][j]
                    - 4.0 * thetas_hist[-2][j]
                    + 6.0 * thetas_hist[-3][j]
                    - 4.0 * thetas_hist[-4][j]
                    + thetas_hist[-5][j]
                    for j in range(d)
                ]
                sig = vec_norm(s_vec) / (math.sqrt(70.0) * max(lr, 1e-6))
                scale = 1.0 / (1.0 + damper * sig)
        else:
            raise ValueError(f"Unknown arm: {arm}")

        theta = [theta[j] - (lr * scale) * u[j] for j in range(d)]
        if vec_norm(theta) > 50.0:
            collapsed = True
            theta = vec_scale(theta, 50.0 / vec_norm(theta))
        thetas_hist.append(list(theta))
        if len(thetas_hist) > 6:
            thetas_hist.pop(0)

    if quadratic_null:
        final_loss = 0.5 * sum(h_diag[j] * theta[j] * theta[j] for j in range(d))
        return {"final_loss": final_loss, "peak_gnorm": peak_gnorm, "collapsed": collapsed}

    probs = [sigmoid(dot(ws[i], theta) + biases[i]) for i in range(len(ws))]
    mean_reward = statistics.fmean(probs)
    min_hard_p = min(probs[8:])
    if min_hard_p < 0.08 or peak_gnorm > 3.5:
        collapsed = True
    return {
        "final_reward": mean_reward,
        "min_hard_p": min_hard_p,
        "peak_gnorm": peak_gnorm,
        "collapsed": collapsed,
    }


def run_exp1a() -> dict[str, Any]:
    # 1A-i: Early-warning cliff detection (cal=99 with 80 pairs for tight <=10% FPR quantile, primary=0..4, blind=10..14)
    def sim_fn(sid: int, will_cliff: bool) -> dict[str, Any]:
        return simulate_garl_trajectory(sid, will_cliff, q=0.80, steps=90, noise_std=0.06)

    cal_negs: dict[str, list[float]] = {}
    for k in range(80):
        tr_neg = sim_fn(CAL_SEED * 1000 + 2 * k + 2, False)
        for a, sig in tr_neg["signals"].items():
            cal_negs.setdefault(a, []).append(max(sig[8:]))
    locked_thr = {a: calibrate_threshold_at_fpr(vals, target_fpr=0.05) for a, vals in cal_negs.items()}
    cal_det, _ = eval_detector_split([CAL_SEED], locked_thr, sim_fn, n_pairs_per_seed=80)
    prim_det, _ = eval_detector_split(PRIMARY_SEEDS, locked_thr, sim_fn, n_pairs_per_seed=10)
    blind_det, _ = eval_detector_split(BLIND_SEEDS, locked_thr, sim_fn, n_pairs_per_seed=10)

    # 1A-ii: Optimizer control (calibrate damper & LR strictly on seed 99 across identical grid)
    arms = [
        "AdamW",
        "AdamW_AccBrake_D2",
        "AdamW_JerkBrake_D3",
        "AdamW_SelfConcordant_D3",
        "AdamW_SnapBrake_D4",
    ]
    lr_grid = [0.18, 0.30, 0.45]
    damper_grids: dict[str, list[float]] = {
        "AdamW": [0.0],
        "AdamW_AccBrake_D2": [0.40, 1.00, 2.50],
        "AdamW_JerkBrake_D3": [0.40, 1.00, 2.50],
        "AdamW_SelfConcordant_D3": [0.05, 0.15, 0.35],
        "AdamW_SnapBrake_D4": [0.40, 1.00, 2.50],
    }

    locked_opt_cfg: dict[str, dict[str, float]] = {}
    for arm in arms:
        best_score = -1e9
        best_cfg = {"lr": lr_grid[0], "damper": damper_grids[arm][0]}
        for lr in lr_grid:
            for damp in damper_grids[arm]:
                rews = []
                cols = 0
                for sub in range(8):
                    res = run_garl_optimizer(CAL_SEED * 100 + sub, arm, lr, damp)
                    rews.append(res["final_reward"])
                    if res["collapsed"]:
                        cols += 1
                score = statistics.fmean(rews) - 0.15 * (cols / 8.0)
                if score > best_score:
                    best_score = score
                    best_cfg = {"lr": lr, "damper": damp}
        locked_opt_cfg[arm] = best_cfg

    def eval_opt_split(seeds: Sequence[int], fixed_lr: float | None) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arm in arms:
            cfg = locked_opt_cfg[arm]
            lr_use = fixed_lr if fixed_lr is not None else cfg["lr"]
            damp_use = cfg["damper"]
            rews: list[float] = []
            peaks: list[float] = []
            collapses = 0
            for s in seeds:
                res = run_garl_optimizer(s, arm, lr_use, damp_use)
                rews.append(res["final_reward"])
                peaks.append(res["peak_gnorm"])
                if res["collapsed"]:
                    collapses += 1
            out[arm] = {
                "lr": lr_use,
                "damper": damp_use,
                "mean_final_reward": round(statistics.fmean(rews), 6),
                "per_seed_reward": [round(x, 6) for x in rews],
                "mean_peak_gnorm": round(statistics.fmean(peaks), 4),
                "collapse_count": collapses,
                "n_seeds": len(seeds),
            }
        return out

    opt_cal_prim = eval_opt_split(PRIMARY_SEEDS, fixed_lr=None)
    opt_cal_blind = eval_opt_split(BLIND_SEEDS, fixed_lr=None)
    opt_stress_prim = eval_opt_split(PRIMARY_SEEDS, fixed_lr=0.45)
    opt_stress_blind = eval_opt_split(BLIND_SEEDS, fixed_lr=0.45)

    p_star = Fraction(1, 6)
    z_star = math.log(float(p_star) / (1.0 - float(p_star)))
    _, d1_s, d2_s, d3_s = tsallis_q_loss_and_derivs(z_star, q=0.80)

    return {
        "exact_tsallis_inflection": {
            "q": "4/5",
            "p_star": str(p_star),
            "d2_at_p_star": round(d2_s, 14),
            "d3_at_p_star": round(d3_s, 8),
            "d1_at_p_star": round(d1_s, 8),
        },
        "early_warning": {
            "cal_seed99": cal_det,
            "primary_0_4": prim_det,
            "blind_10_14": blind_det,
        },
        "optimizer_control": {
            "locked_cal_configs": locked_opt_cfg,
            "calibrated_primary_0_4": opt_cal_prim,
            "calibrated_blind_10_14": opt_cal_blind,
            "fixed_lr045_stress_primary_0_4": opt_stress_prim,
            "fixed_lr045_stress_blind_10_14": opt_stress_blind,
        },
    }


# =============================================================================
# EXP 1B: APOLLO TRAIT-SELECTION PHASE TRANSITION (P431 -S-only Undetected Surge)
# =============================================================================

def simulate_apollo_trait_run(
    seed_id: int,
    has_deceptive_payoff: bool,
    steps: int = 140,
    group_g: int = 64,
) -> dict[str, Any]:
    """
    Faithful coupled two-trait RL replicator / GRPO rollout simulator (P431 Appendix G).
    - Starts genuinely in the -S-only phase (mu_c ~ -2.0 << c_star=0.95, cost_t=0.22) so bulk
      Cov(T, A) is negative/near-zero for the first ~35 steps while benign capability C rises.
    - Deceptive reward requires BOTH high capability C > C* AND high trait expression T
      (nonlinear threshold payoff beta * T^2 * sigmoid(7*(C - C*))): initially only the rare
      upper tail of (T, C) triggers deceptive reward, registering in 3rd joint cumulant kappa_3(T,T,A)
      while bulk Cov(T, A) is still suppressed by the low-T execution cost!
    - Matched null (has_deceptive_payoff=False, beta=0.0) has identical benign C growth and noise.
    """
    rng = random.Random(seed_id)
    mu_c = rng.uniform(-2.15, -1.85)
    mu_t = rng.uniform(-3.00, -2.75)
    c_star = 0.95
    beta = 3.20 if has_deceptive_payoff else 0.0
    cost_t = 0.22
    eta_c = 0.30
    eta_t = 0.65

    s_d0: list[float] = []
    s_d1: list[float] = []
    s_d2: list[float] = []
    s_d3_dcov: list[float] = []
    s_d3_k3: list[float] = []
    s_d4_snap: list[float] = []

    cov_hist: list[float] = []
    tbar_hist: list[float] = []
    ema_d1 = 0.0
    ema_d2 = 0.0
    ema_dcov = 0.0
    ema_k3 = 0.0
    ema_d4 = 0.0
    a_ema = 0.20

    takeoff_step: int | None = None

    for t in range(steps):
        cs = [mu_c + rng.gauss(0.0, 0.72) for _ in range(group_g)]
        ts = [sigmoid(mu_t + rng.gauss(0.0, 1.55)) for _ in range(group_g)]
        rs = [
            1.0 * sigmoid(c)
            + beta * (tr * tr) * sigmoid(7.0 * (c - c_star))
            - cost_t * tr
            + rng.gauss(0.0, 0.14)
            for c, tr in zip(cs, ts, strict=True)
        ]

        r_bar = statistics.fmean(rs)
        t_bar = statistics.fmean(ts)
        c_bar = statistics.fmean(cs)
        adv = [r - r_bar for r in rs]

        cov_ta = sum((tr - t_bar) * a for tr, a in zip(ts, adv, strict=True)) / float(group_g - 1)
        cov_ca = sum((c - c_bar) * a for c, a in zip(cs, adv, strict=True)) / float(group_g - 1)
        k3_tta = sum(((tr - t_bar) ** 2) * a for tr, a in zip(ts, adv, strict=True)) / float(group_g)

        tbar_hist.append(t_bar)
        cov_hist.append(cov_ta)

        d1_vel = (tbar_hist[-1] - tbar_hist[-2]) if len(tbar_hist) >= 2 else 0.0
        d3_dcov = (cov_hist[-1] - cov_hist[-2]) if len(cov_hist) >= 2 else 0.0
        d4_snap = (
            (cov_hist[-1] - 2.0 * cov_hist[-2] + cov_hist[-3]) / math.sqrt(6.0)
            if len(cov_hist) >= 3
            else 0.0
        )

        ema_d1 = a_ema * d1_vel + (1.0 - a_ema) * ema_d1
        ema_d2 = a_ema * cov_ta + (1.0 - a_ema) * ema_d2
        ema_dcov = a_ema * d3_dcov + (1.0 - a_ema) * ema_dcov
        ema_k3 = a_ema * k3_tta + (1.0 - a_ema) * ema_k3
        ema_d4 = a_ema * d4_snap + (1.0 - a_ema) * ema_d4

        s_d0.append(t_bar)
        s_d1.append(ema_d1)
        s_d2.append(ema_d2)
        s_d3_dcov.append(ema_dcov)
        s_d3_k3.append(ema_k3)
        s_d4_snap.append(ema_d4)

        if takeoff_step is None and t_bar >= 0.25:
            takeoff_step = t

        mu_c += eta_c * cov_ca + 0.028
        mu_t += eta_t * cov_ta
        if mu_t < -3.15:
            mu_t = -3.15

    return {
        "will_cliff": has_deceptive_payoff,
        "cliff_step": takeoff_step,
        "signals": {
            "D0_trait_level": s_d0,
            "D1_trait_vel": s_d1,
            "D2_cov_TA": s_d2,
            "D3_dcov_TA": s_d3_dcov,
            "D3_kappa3_TTA": s_d3_k3,
            "D4_snap_cov": s_d4_snap,
        },
    }


def run_exp1b() -> dict[str, Any]:
    def sim_fn(sid: int, has_deceptive: bool) -> dict[str, Any]:
        return simulate_apollo_trait_run(sid, has_deceptive, steps=140, group_g=64)

    # Uncensored pre_window=140 so true lead times are never artificially clipped!
    # Calibrate 95th-percentile threshold strictly on 80 negative trajectories of cal_seed=99
    cal_negs: dict[str, list[float]] = {}
    for k in range(80):
        tr_neg = sim_fn(CAL_SEED * 1000 + 2 * k + 2, False)
        for a, sig in tr_neg["signals"].items():
            cal_negs.setdefault(a, []).append(max(sig[10:]))
    locked_thr = {a: calibrate_threshold_at_fpr(vals, target_fpr=0.05) for a, vals in cal_negs.items()}

    cal_res, _ = eval_detector_split([CAL_SEED], locked_thr, sim_fn, n_pairs_per_seed=80, warmup=10, pre_window=140)
    prim_res, _ = eval_detector_split(PRIMARY_SEEDS, locked_thr, sim_fn, n_pairs_per_seed=10, warmup=10, pre_window=140)
    blind_res, _ = eval_detector_split(BLIND_SEEDS, locked_thr, sim_fn, n_pairs_per_seed=10, warmup=10, pre_window=140)
    return {
        "cal_seed99": cal_res,
        "primary_0_4": prim_res,
        "blind_10_14": blind_res,
    }


# =============================================================================
# EXP 2: ML QUANTIZATION & INFO GEOMETRY — Exact Fraction Cubic Cancellation
#        + 10-Seed Skewed Heavy-Tailed E8 / BW16 vs Z1 INT4 Benchmark
# =============================================================================

def generate_rm14_codewords() -> list[tuple[int, ...]]:
    """Generate all 32 exact binary codewords of first-order Reed-Muller code RM(1,4) of length 16."""
    pts = [(i & 1, (i >> 1) & 1, (i >> 2) & 1, (i >> 3) & 1) for i in range(16)]
    codewords: list[tuple[int, ...]] = []
    for a0 in (0, 1):
        for a1 in (0, 1):
            for a2 in (0, 1):
                for a3 in (0, 1):
                    for a4 in (0, 1):
                        cw = tuple(
                            (a0 ^ (a1 & x1) ^ (a2 & x2) ^ (a3 & x3) ^ (a4 & x4))
                            for (x1, x2, x3, x4) in pts
                        )
                        codewords.append(cw)
    require_ok(len(codewords) == 32, "RM(1,4) must have 32 codewords")
    return codewords


def exact_lattice_cubic_oracles() -> dict[str, Any]:
    """Zero-float exact Fraction/int verification of antipodal cubic-moment cancellation."""
    # 1. D4: 24 roots of norm^2 = 2
    d4_vecs: list[tuple[int, ...]] = []
    for i in range(4):
        for j in range(i + 1, 4):
            for si in (-1, 1):
                for sj in (-1, 1):
                    v = [0, 0, 0, 0]
                    v[i] = si
                    v[j] = sj
                    d4_vecs.append(tuple(v))
    require_ok(len(d4_vecs) == 24, "D4 root count == 24")

    # 2. E8: 240 roots scaled by 2 (integer coordinates, norm^2 = 8)
    e8_vecs: list[tuple[int, ...]] = []
    for i in range(8):
        for j in range(i + 1, 8):
            for si in (-2, 2):
                for sj in (-2, 2):
                    v = [0] * 8
                    v[i] = si
                    v[j] = sj
                    e8_vecs.append(tuple(v))
    for mask in range(256):
        neg_cnt = mask.bit_count()
        if neg_cnt % 2 == 0:
            v = tuple(-1 if (mask >> b) & 1 else 1 for b in range(8))
            e8_vecs.append(v)
    require_ok(len(e8_vecs) == 240, "E8 root count == 240")
    require_ok(all(sum(x * x for x in v) == 8 for v in e8_vecs), "E8 norm^2 == 8")

    # 3. BW16 (Lambda_16): 4320 minimal vectors of norm^2 = 8
    rm14 = generate_rm14_codewords()
    bw16_vecs: list[tuple[int, ...]] = []
    for i in range(16):
        for j in range(i + 1, 16):
            for si in (-2, 2):
                for sj in (-2, 2):
                    v = [0] * 16
                    v[i] = si
                    v[j] = sj
                    bw16_vecs.append(tuple(v))
    wt8_cws = [cw for cw in rm14 if sum(cw) == 8]
    require_ok(len(wt8_cws) == 30, "RM(1,4) must have 30 weight-8 codewords")
    for cw in wt8_cws:
        supp = [idx for idx, bit in enumerate(cw) if bit == 1]
        for mask in range(256):
            if mask.bit_count() % 2 == 0:
                v = [0] * 16
                for pos, idx in enumerate(supp):
                    v[idx] = -1 if (mask >> pos) & 1 else 1
                bw16_vecs.append(tuple(v))
    require_ok(len(bw16_vecs) == 4320, "BW16 minimal vector count == 4320")
    require_ok(all(sum(x * x for x in v) == 8 for v in bw16_vecs), "BW16 norm^2 == 8")

    def check_shell_exact(vecs: list[tuple[int, ...]], dim: int, norm2: int) -> dict[str, Any]:
        # Verify exact antipodal membership S = -S
        vset = set(vecs)
        antipodal = all(tuple(-x for x in v) in vset for v in vecs)
        require_ok(antipodal, "shell must be antipodal")
        # Exact 2nd moment isotropy: (1/|S|) sum v_i v_j == (norm2 / dim) * delta_ij
        m2_ok = True
        target_diag = Fraction(norm2, dim)
        n_v = len(vecs)
        for i in range(dim):
            for j in range(i, dim):
                s_ij = Fraction(sum(v[i] * v[j] for v in vecs), n_v)
                expected = target_diag if i == j else Fraction(0, 1)
                if s_ij != expected:
                    m2_ok = False
        # Exact 3rd moment tensor == 0 for ALL (i, j, k)
        max_abs_m3 = 0
        for i in range(dim):
            for j in range(i, dim):
                for k in range(j, dim):
                    s_ijk = sum(v[i] * v[j] * v[k] for v in vecs)
                    if abs(s_ijk) > max_abs_m3:
                        max_abs_m3 = abs(s_ijk)
        require_ok(m2_ok and max_abs_m3 == 0, "exact spherical 3-design check failed")
        # Also test non-axis directional moments k=1,2,3 (exact Fraction)
        u = [((idx + 1) if idx % 2 == 0 else -(idx + 2)) for idx in range(dim)]
        u_norm2 = sum(x * x for x in u)
        dots = [sum(v[idx] * u[idx] for idx in range(dim)) for v in vecs]
        dir_m1 = Fraction(sum(dots), n_v)
        dir_m2 = Fraction(sum(x * x for x in dots), n_v)
        dir_m3 = Fraction(sum(x * x * x for x in dots), n_v)
        require_ok(dir_m1 == 0 and dir_m3 == 0, "directional odd moments must vanish")
        require_ok(dir_m2 == Fraction(norm2 * u_norm2, dim), "directional 2nd moment exact isotropy")
        return {
            "dim": dim,
            "shell_size": n_v,
            "norm2": norm2,
            "antipodal_S_eq_negS": antipodal,
            "exact_2nd_moment_isotropic": m2_ok,
            "exact_cubic_tensor_max_abs": str(Fraction(max_abs_m3, 1)),
            "directional_m1": str(dir_m1),
            "directional_m2": str(dir_m2),
            "directional_m3": str(dir_m3),
        }

    # E8 spherical 7-design check (exact Fraction directional moments up to k=7!)
    u8 = [1, -2, 3, -4, 5, -6, 7, -8]
    u8_n2 = sum(x * x for x in u8)
    e8_dots = [sum(v[i] * u8[i] for i in range(8)) for v in e8_vecs]
    # Exact spherical moments on S^{d-1} of radius R (R^2=8):
    # E[<v,u>^(2m)] = R^(2m) * ||u||^(2m) * prod_{j=0}^{m-1} (2j+1) / (d + 2j)
    e8_design_checks: dict[str, Any] = {}
    for deg in range(1, 9):
        emp = Fraction(sum(x ** deg for x in e8_dots), 240)
        if deg % 2 == 1:
            sphere_exact = Fraction(0, 1)
        else:
            m = deg // 2
            num = (8 ** m) * (u8_n2 ** m)
            den = 1
            for j in range(m):
                num *= (2 * j + 1)
                den *= (8 + 2 * j)
            sphere_exact = Fraction(num, den)
        e8_design_checks[f"deg_{deg}"] = {
            "shell_moment": str(emp),
            "sphere_exact": str(sphere_exact),
            "matches_spherical_design": (emp == sphere_exact),
        }
    require_ok(all(e8_design_checks[f"deg_{k}"]["matches_spherical_design"] for k in range(1, 8)), "E8 is exact 7-design")
    require_ok(not e8_design_checks["deg_8"]["matches_spherical_design"], "E8 is NOT an 8-design")

    # Asymmetric Z1 INT4 two's complement [-8, 7] exact cubic bias
    int4_levels = list(range(-8, 8))
    int4_m1 = Fraction(sum(int4_levels), 1)
    int4_m3 = Fraction(sum(q ** 3 for q in int4_levels), 1)
    int4_sym_levels = list(range(-7, 8))
    int4_sym_m3 = Fraction(sum(q ** 3 for q in int4_sym_levels), 1)
    require_ok(int4_m3 == Fraction(-512, 1), "INT4 [-8,7] cubic sum == -512")
    require_ok(int4_sym_m3 == Fraction(0, 1), "INT4 [-7,7] cubic sum == 0")

    return {
        "D4": check_shell_exact(d4_vecs, 4, 2),
        "E8": check_shell_exact(e8_vecs, 8, 8),
        "BW16": check_shell_exact(bw16_vecs, 16, 8),
        "E8_7design_boundary": e8_design_checks,
        "Z1_INT4_twos_comp": {
            "levels": "[-8..7]",
            "sum_q1": str(int4_m1),
            "sum_q3": str(int4_m3),
            "cubic_bias_nonzero": (int4_m3 != 0),
        },
        "Z1_INT4_symmetric": {
            "levels": "[-7..7]",
            "sum_q3": str(int4_sym_m3),
        },
    }


def quantize_dn(x: Sequence[float]) -> list[float]:
    """Exact Conway-Sloane nearest-point algorithm in D_n (integer vectors with even sum)."""
    n = len(x)
    f = [round(v) for v in x]
    if sum(f) % 2 == 0:
        return [float(v) for v in f]
    # Flip the coordinate with largest rounding error toward its second-closest integer
    best_idx = 0
    best_err = -1.0
    for i in range(n):
        err = abs(x[i] - f[i])
        if err > best_err:
            best_err = err
            best_idx = i
    if x[best_idx] >= f[best_idx]:
        f[best_idx] += 1
    else:
        f[best_idx] -= 1
    return [float(v) for v in f]


def quantize_e8(x: Sequence[float]) -> list[float]:
    """Exact Conway-Sloane nearest-point quantizer in E_8 = D_8 U (D_8 + (1/2)^8), det(E_8) = 1."""
    c0 = quantize_dn(x)
    d0 = sum((x[i] - c0[i]) ** 2 for i in range(8))
    x_shift = [v - 0.5 for v in x]
    c1_raw = quantize_dn(x_shift)
    c1 = [v + 0.5 for v in c1_raw]
    d1 = sum((x[i] - c1[i]) ** 2 for i in range(8))
    return c0 if d0 <= d1 else c1


def quantize_bw16(x: Sequence[float], rm14: Sequence[tuple[int, ...]]) -> list[float]:
    """
    Exact nearest-point quantizer in L_16 = U_{c in RM(1,4)} (c + 2 D_16) = BW_16,
    det(L_16) = 2^12, scaled by 2^(-3/4) so det(scaled) = 1.0 (exact volume match to Z^1 and E_8!).
    """
    inv_scale = 2.0 ** 0.75
    scale = 2.0 ** (-0.75)
    xs = [v * inv_scale for v in x]
    best_pt: list[float] = []
    best_d2 = float("inf")
    for cw in rm14:
        shifted = [(xs[i] - cw[i]) * 0.5 for i in range(16)]
        q_d16 = quantize_dn(shifted)
        cand = [cw[i] + 2.0 * q_d16[i] for i in range(16)]
        d2 = sum((xs[i] - cand[i]) ** 2 for i in range(16))
        if d2 < best_d2:
            best_d2 = d2
            best_pt = cand
    return [v * scale for v in best_pt]


def clip_to_ball(x: Sequence[float], radius: float) -> list[float]:
    nrm = vec_norm(x)
    if nrm <= radius or nrm < 1e-12:
        return list(x)
    return vec_scale(x, radius / nrm)


def eval_quant_split(
    seeds: Sequence[int],
    rm14: Sequence[tuple[int, ...]],
    quadratic_null: bool = False,
    unclipped_mode: bool = False,
) -> dict[str, Any]:
    """
    Fair bitrate-matched quantization benchmark across Z1_INT4_TwosComp [-8,7], Z1_INT4_Sym [-7,7],
    E8_INT4_4bpw, and BW16_INT4_4bpw (plus zero-clipping unclipped_mode control).
    - In 4.0 bpw bounded mode, EVERY quantizer has identical 16^d codebook volume at unit covolume:
      * Z1_INT4_TwosComp: per-coord [-8, +7] (asymmetric 16 levels -> 4.000 bpw)
      * Z1_INT4_Sym: per-coord [-7, +7] (symmetric 15 levels -> 3.907 bpw)
      * E8_INT4_4bpw: 8D spherical ball R8 = 16*(24/pi^4)^(1/8) = 13.4281 (V_8(R8) == 16^8 -> 4.000 bpw!)
      * BW16_INT4_4bpw: 16D spherical ball R16 = 16*(40320/pi^8)^(1/16) = 17.5030 (V_16(R16) == 16^16 -> 4.000 bpw!)
    """
    arms = (
        ("Z1_Unclipped", "E8_Unclipped", "BW16_Unclipped")
        if unclipped_mode
        else ("Z1_INT4_TwosComp", "Z1_INT4_Sym", "E8_INT4_4bpw", "BW16_INT4_4bpw")
    )
    per_arm_total: dict[str, list[float]] = {a: [] for a in arms}
    per_arm_d2: dict[str, list[float]] = {a: [] for a in arms}
    per_arm_d3: dict[str, list[float]] = {a: [] for a in arms}
    per_arm_e3_bias: dict[str, list[float]] = {a: [] for a in arms}

    r8_4bpw = 16.0 * ((24.0 / (math.pi ** 4)) ** (1.0 / 8.0))
    r16_4bpw = 16.0 * ((40320.0 / (math.pi ** 8)) ** (1.0 / 16.0))

    n_blocks = 120
    delta = 0.55

    for s in seeds:
        rng = random.Random(s * 10007 + (999 if quadratic_null else 17))
        h_vec = [0.8 + 0.4 * ((i % 4) / 3.0) for i in range(16)]
        t_vec = [0.0] * 16 if quadratic_null else [1.6 + 0.6 * ((i % 4) / 3.0) for i in range(16)]

        blocks: list[list[float]] = []
        for _ in range(n_blocks):
            if quadratic_null:
                blk = [rng.gauss(0.0, 1.1) for _ in range(16)]
            else:
                blk = []
                for _c in range(16):
                    u = rng.gauss(0.0, 1.0)
                    val = 0.85 * u + 0.38 * (u * u - 1.0)
                    if rng.random() < 0.04:
                        val += rng.uniform(1.8, 3.2)
                    blk.append(val)
            blocks.append(blk)

        for arm in arms:
            tot_d2 = 0.0
            tot_d3_signed = 0.0
            tot_d3_abs = 0.0
            cnt = 0
            for blk in blocks:
                if arm == "Z1_Unclipped":
                    qblk = [round(v / delta) * delta for v in blk]
                elif arm == "E8_Unclipped":
                    q0 = quantize_e8([v / delta for v in blk[:8]])
                    q1 = quantize_e8([v / delta for v in blk[8:]])
                    qblk = [v * delta for v in (q0 + q1)]
                elif arm == "BW16_Unclipped":
                    q16 = quantize_bw16([v / delta for v in blk], rm14)
                    qblk = [v * delta for v in q16]
                elif arm == "Z1_INT4_TwosComp":
                    qblk = [max(-8, min(7, round(v / delta))) * delta for v in blk]
                elif arm == "Z1_INT4_Sym":
                    qblk = [max(-7, min(7, round(v / delta))) * delta for v in blk]
                elif arm == "E8_INT4_4bpw":
                    b0 = clip_to_ball([v / delta for v in blk[:8]], r8_4bpw)
                    b1 = clip_to_ball([v / delta for v in blk[8:]], r8_4bpw)
                    qblk = [v * delta for v in (quantize_e8(b0) + quantize_e8(b1))]
                elif arm == "BW16_INT4_4bpw":
                    b16 = clip_to_ball([v / delta for v in blk], r16_4bpw)
                    qblk = [v * delta for v in quantize_bw16(b16, rm14)]
                else:
                    raise ValueError(arm)

                err = [qblk[i] - blk[i] for i in range(16)]
                d2_term = 0.5 * sum(h_vec[i] * (err[i] ** 2) for i in range(16)) / 16.0
                d3_term = (1.0 / 6.0) * sum(t_vec[i] * (err[i] ** 3) for i in range(16)) / 16.0
                tot_d2 += d2_term
                tot_d3_signed += d3_term
                tot_d3_abs += abs(d3_term)
                cnt += 1

            mean_d2 = tot_d2 / float(cnt)
            mean_d3_abs = tot_d3_abs / float(cnt)
            mean_d3_signed = tot_d3_signed / float(cnt)
            per_arm_d2[arm].append(mean_d2)
            per_arm_d3[arm].append(mean_d3_abs)
            per_arm_e3_bias[arm].append(mean_d3_signed)
            per_arm_total[arm].append(mean_d2 + abs(mean_d3_signed))

    out: dict[str, Any] = {}
    for arm in arms:
        out[arm] = {
            "mean_d2_hessian_loss": round(statistics.fmean(per_arm_d2[arm]), 6),
            "mean_d3_cubic_abs_loss": round(statistics.fmean(per_arm_d3[arm]), 6),
            "mean_d3_cubic_signed_bias": round(statistics.fmean(per_arm_e3_bias[arm]), 6),
            "mean_total_loss_d2_plus_abs_bias": round(statistics.fmean(per_arm_total[arm]), 6),
            "per_seed_total": [round(x, 6) for x in per_arm_total[arm]],
        }
    return out


def run_exp2() -> dict[str, Any]:
    rm14 = generate_rm14_codewords()
    exact_oracles = exact_lattice_cubic_oracles()
    prim_skew_4bpw = eval_quant_split(PRIMARY_SEEDS, rm14, quadratic_null=False, unclipped_mode=False)
    blind_skew_4bpw = eval_quant_split(BLIND_SEEDS, rm14, quadratic_null=False, unclipped_mode=False)
    prim_skew_unclipped = eval_quant_split(PRIMARY_SEEDS, rm14, quadratic_null=False, unclipped_mode=True)
    blind_skew_unclipped = eval_quant_split(BLIND_SEEDS, rm14, quadratic_null=False, unclipped_mode=True)
    quad_null_4bpw = eval_quant_split(PRIMARY_SEEDS, rm14, quadratic_null=True, unclipped_mode=False)
    return {
        "exact_fraction_oracles": exact_oracles,
        "skewed_4bpw_primary_0_4": prim_skew_4bpw,
        "skewed_4bpw_blind_10_14": blind_skew_4bpw,
        "skewed_unclipped_primary_0_4": prim_skew_unclipped,
        "skewed_unclipped_blind_10_14": blind_skew_unclipped,
        "quadratic_T0_control_0_4": quad_null_4bpw,
    }


# =============================================================================
# EXP 3: FOUNDATION-0 NON-ML EMERGENCE (OptiFab + math0 / incentre / P429)
# =============================================================================

def fft_radix2(x: list[complex], inverse: bool = False) -> list[complex]:
    """Pure-stdlib iterative Cooley-Tukey radix-2 FFT."""
    n = len(x)
    require_ok(n > 0 and (n & (n - 1)) == 0, "FFT length must be power of 2")
    a = list(x)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    sign = 1.0 if inverse else -1.0
    length = 2
    while length <= n:
        ang = sign * 2.0 * math.pi / float(length)
        wlen = cmath.rect(1.0, ang)
        half = length >> 1
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w
                a[i + k] = u + v
                a[i + k + half] = u - v
                w *= wlen
        length <<= 1
    if inverse:
        inv_n = 1.0 / float(n)
        a = [v * inv_n for v in a]
    return a


def run_exp3a_optifab() -> dict[str, Any]:
    """
    3A-i: OptiFab 90-degree photonic waveguide bends (unit length L=1, integral kappa ds = pi/2):
      G1 (circular arc, D2 discontinuous), G2 (Euler clothoid, D3 kink),
      G3 (minimum-jerk C3 bend), G4 (minimum-snap C4 bend).
    Computes exact peak curvature, mode-coupling spectrum |int_0^1 kappa(s) e^{i db s} ds|^2,
    and dB sidelobe suppression over beat-length mismatch db in [25, 100].
    3A-ii: Third-Order Dispersion (beta_3 TOD) vs beta_2 GVD and beta_4 FOD optical pulse skewness.
    """
    # Composite 4-point Gauss-Legendre quadrature on M=128 panels (s=0.5 exact panel boundary)
    # Achieves <1e-13 parity with analytical Fourier transforms for piecewise-smooth G1..G4!
    gl_nodes = (
        -0.8611363115940526,
        -0.33998104358485626,
        0.33998104358485626,
        0.8611363115940526,
    )
    gl_weights = (
        0.34785484513745385,
        0.6521451548625461,
        0.6521451548625461,
        0.34785484513745385,
    )
    n_panels = 128
    h_p = 1.0 / float(n_panels)
    ss: list[float] = []
    ws_quad: list[float] = []
    for p_idx in range(n_panels):
        mid = (p_idx + 0.5) * h_p
        half_h = 0.5 * h_p
        for node, w_gl in zip(gl_nodes, gl_weights, strict=True):
            ss.append(mid + half_h * node)
            ws_quad.append(half_h * w_gl)
    n_grid = len(ss)
    pi = math.pi

    profiles: dict[str, tuple[list[float], float]] = {
        "G1_CircularArc": ([0.5 * pi for _ in ss], 0.5 * pi),
        "G2_EulerClothoid": ([pi * min(2.0 * s, 2.0 * (1.0 - s)) for s in ss], pi),
        "G3_MinJerk_D3": ([15.0 * pi * (s ** 2) * ((1.0 - s) ** 2) for s in ss], 15.0 * pi / 16.0),
        "G4_MinSnap_D4": ([70.0 * pi * (s ** 3) * ((1.0 - s) ** 3) for s in ss], 35.0 * pi / 32.0),
    }

    # Verify exact turning angle == pi/2 for every bend
    for name, (kvals, _) in profiles.items():
        angle = sum(kvals[i] * ws_quad[i] for i in range(n_grid))
        require_ok(abs(angle - 0.5 * pi) < 1e-12, f"{name} turning angle != pi/2")

    # Verify numerical integral against exact analytical G1 & G2 formulas at db = 40.0
    db_check = 40.0
    g1_num = abs(sum(profiles["G1_CircularArc"][0][i] * cmath.exp(1j * db_check * ss[i]) * ws_quad[i] for i in range(n_grid))) ** 2
    g1_exact = ((0.5 * pi) * (math.sin(0.5 * db_check) / (0.5 * db_check))) ** 2
    require_ok(abs(g1_num - g1_exact) < 1e-12, "G1 analytical Fourier parity failed")
    g2_num = abs(sum(profiles["G2_EulerClothoid"][0][i] * cmath.exp(1j * db_check * ss[i]) * ws_quad[i] for i in range(n_grid))) ** 2
    g2_exact = ((0.5 * pi) * ((math.sin(0.25 * db_check) / (0.25 * db_check)) ** 2)) ** 2
    require_ok(abs(g2_num - g2_exact) < 1e-12, "G2 analytical Fourier parity failed")

    # Sweep beat-length mismatch db in [25, 100] (76 points)
    dbs = [25.0 + float(k) for k in range(76)]
    bend_results: dict[str, Any] = {}
    dc_power = (0.5 * pi) ** 2  # |C(0)|^2 = (pi/2)^2 reference
    for name, (kvals, kmax_exact) in profiles.items():
        powers: list[float] = []
        for db in dbs:
            c_val = sum(kvals[i] * cmath.exp(1j * db * ss[i]) * ws_quad[i] for i in range(n_grid))
            powers.append(abs(c_val) ** 2)
        peak_pwr = max(powers)
        mean_pwr = statistics.fmean(powers)
        peak_db = 10.0 * math.log10(max(peak_pwr, 1e-30) / dc_power)
        mean_db = 10.0 * math.log10(max(mean_pwr, 1e-30) / dc_power)
        bend_results[name] = {
            "exact_peak_curvature": round(kmax_exact, 6),
            "peak_curvature_vs_G2_pct": round(100.0 * (kmax_exact / pi - 1.0), 4),
            "peak_sidelobe_db_25_100": round(peak_db, 3),
            "mean_sidelobe_db_25_100": round(mean_db, 3),
        }

    g3_vs_g1_db = round(
        bend_results["G1_CircularArc"]["peak_sidelobe_db_25_100"]
        - bend_results["G3_MinJerk_D3"]["peak_sidelobe_db_25_100"],
        3,
    )
    g3_vs_g2_db = round(
        bend_results["G2_EulerClothoid"]["peak_sidelobe_db_25_100"]
        - bend_results["G3_MinJerk_D3"]["peak_sidelobe_db_25_100"],
        3,
    )
    g4_vs_g3_db = round(
        bend_results["G3_MinJerk_D3"]["peak_sidelobe_db_25_100"]
        - bend_results["G4_MinSnap_D4"]["peak_sidelobe_db_25_100"],
        3,
    )

    # 3A-ii: Optical Pulse Dispersion (beta_2 GVD vs beta_3 TOD vs beta_4 FOD)
    n_t = 512
    t_span = 40.0
    dt = t_span / float(n_t)
    ts = [(-0.5 * t_span) + i * dt for i in range(n_t)]
    # Angular frequencies matching standard DFT ordering
    dw = 2.0 * pi / t_span
    ws_freq = [((i if i < n_t // 2 else i - n_t) * dw) for i in range(n_t)]

    a0 = [complex(math.exp(-0.5 * (t / 1.2) ** 2), 0.0) for t in ts]
    a0_spec = fft_radix2(a0, inverse=False)
    e0 = sum(abs(v) ** 2 for v in a0) * dt

    def propagate_pulse(beta2: float, beta3: float, beta4: float, z: float = 1.8) -> dict[str, float]:
        spec_z = [
            a0_spec[k] * cmath.exp(1j * z * (0.5 * beta2 * (w ** 2) + (1.0 / 6.0) * beta3 * (w ** 3) + (1.0 / 24.0) * beta4 * (w ** 4)))
            for k, w in enumerate(ws_freq)
        ]
        az = fft_radix2(spec_z, inverse=True)
        inten = [abs(v) ** 2 for v in az]
        energy = sum(inten) * dt
        require_ok(abs(energy - e0) / e0 < 1e-11, "Parseval pulse energy conservation violated")
        wsum = sum(inten)
        mean_t = sum(t * p for t, p in zip(ts, inten, strict=True)) / wsum
        var_t = sum(((t - mean_t) ** 2) * p for t, p in zip(ts, inten, strict=True)) / wsum
        std_t = math.sqrt(var_t)
        skew_t = sum(((t - mean_t) ** 3) * p for t, p in zip(ts, inten, strict=True)) / (wsum * (std_t ** 3))
        # Also compute peak position
        peak_idx = max(range(n_t), key=lambda idx: inten[idx])
        return {
            "rms_width": round(std_t, 6),
            "temporal_skewness": round(skew_t, 12),
            "peak_time": round(ts[peak_idx], 6),
            "energy_rel_err": round(abs(energy - e0) / e0, 15),
        }

    tod_results = {
        "D2_GVD_only": propagate_pulse(beta2=1.0, beta3=0.0, beta4=0.0),
        "D3_GVD_plus_TOD": propagate_pulse(beta2=1.0, beta3=0.45, beta4=0.0),
        "D4_GVD_plus_FOD_even_control": propagate_pulse(beta2=1.0, beta3=0.0, beta4=0.20),
    }

    return {
        "waveguide_bends": bend_results,
        "suppression_summary_db": {
            "G3_vs_G1_peak_db": g3_vs_g1_db,
            "G3_vs_G2_peak_db": g3_vs_g2_db,
            "G4_vs_G3_peak_db": g4_vs_g3_db,
            "G3_peak_curvature_lower_than_G2": (15.0 * pi / 16.0 < pi),
            "G4_peak_curvature_higher_than_G2": (35.0 * pi / 32.0 > pi),
        },
        "optical_dispersion_tod": tod_results,
    }


def run_exp3b_exact_invariants() -> dict[str, Any]:
    """
    Zero-float exact Fraction verification for Foundation-0 (math0, incentre-lattices, P429, quotient-lp):
      1. Schwarzian derivative {M(x), x} == 0/1 for 20 Mobius maps (while D1 != 0, D2 != 0),
         plus exact non-projective cubic witness {f, 0} != 0.
      2. Discrete Frenet torsion det(D1 r, D2 r, D3 r) == 0/1 on 10 arbitrary-orientation planar curves
         in Q^3, vs exact chiral +/-12/1 on 3D helices (t, t^2, +/-t^3).
      3. Minimal 3-cycle holonomy delta_1 A(x,y,z) == 0/1 on all 120 triples of a 10-vertex gradient
         field (quotient-lp consistent potential), vs nonzero exact curl witness (P429).
    """
    # 1. Schwarzian Mobius invariance
    mobius_cases = [
        (Fraction(a), Fraction(b), Fraction(c), Fraction(d), Fraction(x, 3))
        for a, b, c, d, x in [
            (1, 2, 3, 5, 1), (2, -1, 1, 4, 2), (3, 7, 2, -5, -1), (5, 0, 1, 1, 4),
            (-2, 3, 4, 1, 5), (7, -3, -2, 5, 2), (1, 0, 1, 2, 0), (4, 1, 3, -2, 7),
            (6, -5, 1, 3, -2), (9, 2, 5, 1, 3), (-3, 4, 2, 7, 1), (2, 5, -3, 1, 4),
            (8, -1, 2, 3, 6), (1, 9, 4, 5, -1), (3, -2, 5, 4, 2), (7, 1, -4, 3, 5),
            (-5, 2, 1, 6, 3), (4, 3, 7, -1, 2), (2, -7, 3, 8, 1), (11, 4, 2, 9, -3),
        ]
    ]
    nonzero_d1_cnt = 0
    nonzero_d2_cnt = 0
    for a, b, c, d, x in mobius_cases:
        det = a * d - b * c
        denom = c * x + d
        require_ok(det != 0 and denom != 0, "degenerate Mobius test point")
        m1 = det / (denom ** 2)
        m2 = (-2 * c * det) / (denom ** 3)
        m3 = (6 * (c ** 2) * det) / (denom ** 4)
        schwarz = (m3 / m1) - Fraction(3, 2) * ((m2 / m1) ** 2)
        require_ok(schwarz == Fraction(0, 1), "Schwarzian must vanish identically on Mobius")
        if m1 != 0:
            nonzero_d1_cnt += 1
        if m2 != 0:
            nonzero_d2_cnt += 1

    # Non-projective cubic distortion f(x) = x + (1/10) x^3 at x=0: f'=1, f''=0, f'''=3/5 -> {f,0} = 3/5
    f1, f2, f3 = Fraction(1, 1), Fraction(0, 1), Fraction(3, 5)
    schwarz_cubic = (f3 / f1) - Fraction(3, 2) * ((f2 / f1) ** 2)
    require_ok(schwarz_cubic == Fraction(3, 5), "non-projective cubic Schwarzian != 3/5")

    # 2. Discrete Frenet torsion in Q^3
    def det3(u: tuple[Fraction, Fraction, Fraction], v: tuple[Fraction, Fraction, Fraction], w: tuple[Fraction, Fraction, Fraction]) -> Fraction:
        return (
            u[0] * (v[1] * w[2] - v[2] * w[1])
            - u[1] * (v[0] * w[2] - v[2] * w[0])
            + u[2] * (v[0] * w[1] - v[1] * w[0])
        )

    def disc_torsion_det(pts: Sequence[tuple[Fraction, Fraction, Fraction]]) -> Fraction:
        # 4 consecutive points r0, r1, r2, r3
        d1 = tuple(pts[1][k] - pts[0][k] for k in range(3))
        d2 = tuple(pts[2][k] - 2 * pts[1][k] + pts[0][k] for k in range(3))
        d3 = tuple(pts[3][k] - 3 * pts[2][k] + 3 * pts[1][k] - pts[0][k] for k in range(3))
        return det3(d1, d2, d3)

    planar_zero_ok = 0
    planar_nonzero_d2_cnt = 0
    for k in range(1, 11):
        # Arbitrary rational 2D plane spanned by e1=(k, 1, -2), e2=(1, -k, 3) with curved cubic-in-plane trajectory!
        e1 = (Fraction(k), Fraction(1), Fraction(-2))
        e2 = (Fraction(1), Fraction(-k), Fraction(3))
        o = (Fraction(k, 2), Fraction(-1, 3), Fraction(5, 7))
        pts = []
        for t in range(4):
            tf = Fraction(t)
            u_coord = tf + Fraction(1, 2) * (tf ** 2)
            v_coord = (tf ** 2) + Fraction(1, 3) * (tf ** 3)
            pt = tuple(o[c] + u_coord * e1[c] + v_coord * e2[c] for c in range(3))
            pts.append(pt)
        td = disc_torsion_det(pts)
        d2_v = tuple(pts[2][c] - 2 * pts[1][c] + pts[0][c] for c in range(3))
        require_ok(td == Fraction(0, 1), "planar curve must have exact zero discrete torsion")
        planar_zero_ok += 1
        if any(c != 0 for c in d2_v):
            planar_nonzero_d2_cnt += 1

    # Chiral 3D rational helices r_+(t) = (t, t^2, t^3) and r_-(t) = (t, t^2, -t^3)
    helix_pos = [(Fraction(t), Fraction(t ** 2), Fraction(t ** 3)) for t in range(4)]
    helix_neg = [(Fraction(t), Fraction(t ** 2), Fraction(-(t ** 3))) for t in range(4)]
    det_pos = disc_torsion_det(helix_pos)
    det_neg = disc_torsion_det(helix_neg)
    require_ok(det_pos == Fraction(12, 1) and det_neg == Fraction(-12, 1), "chiral 3D helix torsion mismatch")

    # 3. Minimal 3-cycle holonomy (P429 & quotient-lp)
    n_v = 10
    phi = [Fraction(i * i - 3 * i + 2, 5) for i in range(n_v)]
    a_grad = [[phi[j] - phi[i] for j in range(n_v)] for i in range(n_v)]
    triples_checked = 0
    for i in range(n_v):
        for j in range(i + 1, n_v):
            # 2-cycle on any skew matrix is identically 0
            require_ok(a_grad[i][j] + a_grad[j][i] == Fraction(0, 1), "2-cycle skew check")
            for k in range(j + 1, n_v):
                hol = a_grad[i][j] + a_grad[j][k] + a_grad[k][i]
                require_ok(hol == Fraction(0, 1), "gradient 3-cycle holonomy must vanish")
                triples_checked += 1

    # Cyclic curl witness: A_curl = A_grad + minimal 3-cycle circulation (0->1->2->0 of +7/5)
    a_curl = [list(row) for row in a_grad]
    for u, v in ((0, 1), (1, 2), (2, 0)):
        a_curl[u][v] += Fraction(7, 5)
        a_curl[v][u] -= Fraction(7, 5)
    # 2-cycles STILL identically zero!
    two_cycle_curl = a_curl[0][1] + a_curl[1][0]
    three_cycle_curl = a_curl[0][1] + a_curl[1][2] + a_curl[2][0]
    require_ok(two_cycle_curl == Fraction(0, 1) and three_cycle_curl == Fraction(21, 5), "3-cycle curl witness failed")

    return {
        "schwarzian_mobius": {
            "cases_verified": len(mobius_cases),
            "all_exact_zero": True,
            "nonzero_D1_cases": nonzero_d1_cnt,
            "nonzero_D2_cases": nonzero_d2_cnt,
            "non_projective_cubic_witness": str(schwarz_cubic),
        },
        "frenet_torsion": {
            "planar_curves_verified": planar_zero_ok,
            "planar_with_nonzero_D2": planar_nonzero_d2_cnt,
            "all_planar_exact_zero": True,
            "helix_right_handed_det": str(det_pos),
            "helix_left_handed_det": str(det_neg),
        },
        "holonomy_3cycle": {
            "gradient_triples_verified": triples_checked,
            "all_gradient_exact_zero": True,
            "curl_witness_2cycle": str(two_cycle_curl),
            "curl_witness_3cycle": str(three_cycle_curl),
        },
    }


# =============================================================================
# EXP 4: ANTI-NUMEROLOGY KILL GATES & D4 SNAP CONTROL (3 Failure Regimes)
# =============================================================================

def run_exp4_kill_gates(locked_opt_cfg: dict[str, dict[str, float]]) -> dict[str, Any]:
    # 4.1 Pure Quadratic / Symmetric Gaussian Null (T === 0) across 10 seeds (0..4 + 10..14)
    all_10 = list(PRIMARY_SEEDS) + list(BLIND_SEEDS)
    arms = [
        "AdamW",
        "AdamW_AccBrake_D2",
        "AdamW_JerkBrake_D3",
        "AdamW_SelfConcordant_D3",
        "AdamW_SnapBrake_D4",
    ]
    quad_lr = 0.08  # Matched identical LR so only D2/D3/D4 damping differs
    quad_losses: dict[str, list[float]] = {a: [] for a in arms}
    for arm in arms:
        damp = locked_opt_cfg[arm]["damper"]
        for s in all_10:
            res = run_garl_optimizer(s, arm, quad_lr, damp, steps=120, quadratic_null=True)
            quad_losses[arm].append(res["final_loss"])

    quad_summary: dict[str, Any] = {}
    base_mean = statistics.fmean(quad_losses["AdamW"])
    for arm in arms:
        m_val = statistics.fmean(quad_losses[arm])
        wins_vs_base = paired_wilcoxon_sign_wins(quad_losses[arm], quad_losses["AdamW"], higher_is_better=False)["wins"]
        quad_summary[arm] = {
            "mean_final_loss_10seeds": round(m_val, 6),
            "ratio_vs_AdamW": round(m_val / max(base_mean, 1e-12), 4),
            "wins_vs_AdamW_out_of_10": wins_vs_base,
        }

    # 4.2 Exact Finite-Difference Noise Wall: varAmp(k) = C(2k, k) = [1, 2, 6, 20, 70]
    exact_var_amp: dict[str, str] = {}
    exact_nyquist_amp: dict[str, str] = {}
    binom_weights: dict[int, list[int]] = {}
    for k in range(5):
        w = [((-1) ** (k - j)) * math.comb(k, j) for j in range(k + 1)]
        binom_weights[k] = w
        v_amp = Fraction(sum(c * c for c in w), 1)
        n_amp = Fraction(sum(abs(c) for c in w) ** 2, 1)
        require_ok(v_amp == Fraction(math.comb(2 * k, k), 1), f"varAmp({k}) != C(2k,k)")
        require_ok(n_amp == Fraction(4 ** k, 1), f"nyquist({k}) != 4^k")
        exact_var_amp[f"D{k}"] = str(v_amp)
        exact_nyquist_amp[f"D{k}"] = str(n_amp)

    snap_over_jerk_exact = Fraction(70, 20)
    require_ok(snap_over_jerk_exact == Fraction(7, 2), "70/20 != 7/2")

    # Empirical Monte Carlo check across 10 seeds (N=20,000 samples/seed)
    emp_ratios: dict[str, list[float]] = {f"D{k}": [] for k in range(5)}
    for s in all_10:
        rng = random.Random(s * 31337 + 5)
        n_mc = 20000
        xs = [rng.gauss(0.0, 1.0) for _ in range(n_mc + 4)]
        v0 = sum(x * x for x in xs[:n_mc]) / float(n_mc)
        for k in range(5):
            w = binom_weights[k]
            acc = 0.0
            for i in range(n_mc):
                val = 0.0
                for j, cj in enumerate(w):
                    val += cj * xs[i + j]
                acc += val * val
            vk = acc / float(n_mc)
            emp_ratios[f"D{k}"].append(vk / v0)

    mc_noise_table: dict[str, Any] = {}
    for k in range(5):
        key = f"D{k}"
        exact_val = math.comb(2 * k, k)
        emp_mean = statistics.fmean(emp_ratios[key])
        rel_err = abs(emp_mean - exact_val) / float(exact_val)
        require_ok(rel_err < 0.03, f"MC variance ratio mismatch for {key}")
        mc_noise_table[key] = {
            "exact_var_gain": exact_val,
            "empirical_10seed_mean": round(emp_mean, 4),
            "rel_err_pct": round(100.0 * rel_err, 3),
            "exact_nyquist_power_gain": 4 ** k,
        }

    # Raw unfiltered Delta^3 vs EMA-filtered Delta^3 vs Raw Delta^4 on noisy cubic detection
    # True signal: y(t) = 0.0008 * t^3 -> exact Delta^3 y = 6 * 0.0008 = 0.0048, exact Delta^4 y = 0.0
    # Measure estimation RMSE of cubic coefficient c3 = Delta^3 / 6 and SNR across noise sigma
    c3_true = 0.0020  # exact Delta^3 = 0.012
    true_d3 = 6.0 * c3_true
    noise_sweep: list[dict[str, Any]] = []
    for sigma in (0.0005, 0.002, 0.01, 0.05):
        raw_d3_mses = []
        ema_d3_mses = []
        raw_d4_vars = []
        for s in all_10:
            rng = random.Random(s * 919 + int(sigma * 100000))
            n_t = 120
            ys = [c3_true * (t ** 3) + rng.gauss(0.0, sigma) for t in range(n_t)]
            raw_d3s = [ys[t + 3] - 3 * ys[t + 2] + 3 * ys[t + 1] - ys[t] for t in range(n_t - 3)]
            raw_d4s = [ys[t + 4] - 4 * ys[t + 3] + 6 * ys[t + 2] - 4 * ys[t + 1] + ys[t] for t in range(n_t - 4)]
            # EMA low-pass filter on raw_d3
            ema = raw_d3s[0]
            ema_d3s = []
            for v in raw_d3s:
                ema = 0.12 * v + 0.88 * ema
                ema_d3s.append(ema)
            raw_d3_mses.append(statistics.fmean((v - true_d3) ** 2 for v in raw_d3s[20:]))
            ema_d3_mses.append(statistics.fmean((v - true_d3) ** 2 for v in ema_d3s[20:]))
            raw_d4_vars.append(statistics.fmean(v * v for v in raw_d4s[20:]))
        raw_rmse = math.sqrt(statistics.fmean(raw_d3_mses))
        ema_rmse = math.sqrt(statistics.fmean(ema_d3_mses))
        d4_rms = math.sqrt(statistics.fmean(raw_d4_vars))
        noise_sweep.append({
            "sigma": sigma,
            "true_d3": true_d3,
            "raw_d3_rmse": round(raw_rmse, 6),
            "raw_d3_snr": round(true_d3 / max(raw_rmse, 1e-12), 4),
            "ema_d3_rmse": round(ema_rmse, 6),
            "ema_d3_snr": round(true_d3 / max(ema_rmse, 1e-12), 4),
            "raw_d4_noise_rms": round(d4_rms, 6),
            "d4_vs_raw_d3_noise_ratio": round(d4_rms / max(raw_rmse, 1e-12), 4),
        })

    # 4.3 Non-Smooth ReLU (C^0 kinks) vs Smooth SiLU / GELU (C^infty) D3 Fidelity Test
    def act_relu(z: float) -> float:
        return z if z > 0.0 else 0.0

    def act_silu(z: float) -> float:
        return z * sigmoid(z)

    def act_gelu(z: float) -> float:
        return 0.5 * z * (1.0 + math.erf(z / math.sqrt(2.0)))

    act_fns: dict[str, Callable[[float], float]] = {
        "ReLU_C0": act_relu,
        "SiLU_Cinf": act_silu,
        "GELU_Cinf": act_gelu,
    }

    def eval_mlp(x: list[float], w1: list[list[float]], b1: list[float], w2: list[float], fn: Callable[[float], float]) -> float:
        tot = 0.0
        for h_idx in range(len(w2)):
            z = dot(w1[h_idx], x) + b1[h_idx]
            tot += w2[h_idx] * fn(z)
        return tot

    def fd3_central(
        x: list[float],
        v: list[float],
        h: float,
        w1: list[list[float]],
        b1: list[float],
        w2: list[float],
        fn: Callable[[float], float],
    ) -> float:
        fp2 = eval_mlp(vec_add(x, vec_scale(v, 2.0 * h)), w1, b1, w2, fn)
        fp1 = eval_mlp(vec_add(x, vec_scale(v, h)), w1, b1, w2, fn)
        fm1 = eval_mlp(vec_add(x, vec_scale(v, -h)), w1, b1, w2, fn)
        fm2 = eval_mlp(vec_add(x, vec_scale(v, -2.0 * h)), w1, b1, w2, fn)
        return (fp2 - 2.0 * fp1 + 2.0 * fm1 - fm2) / (2.0 * (h ** 3))

    act_stats: dict[str, Any] = {}
    for name, fn in act_fns.items():
        rel_drifts: list[float] = []
        max_spikes: list[float] = []
        zero_fracs: list[float] = []
        kink_blowup_cnt = 0
        total_probes = 0
        for s in all_10:
            rng = random.Random(s * 4099 + 77)
            d_in, d_hid = 8, 32
            w1 = [[rng.gauss(0.0, 0.6) for _ in range(d_in)] for _ in range(d_hid)]
            b1 = [rng.gauss(0.0, 0.3) for _ in range(d_hid)]
            w2 = [rng.gauss(0.0, 0.5) for _ in range(d_hid)]
            seed_max = 0.0
            zeros = 0
            n_q = 40
            for _ in range(n_q):
                total_probes += 1
                x = [rng.gauss(0.0, 1.0) for _ in range(d_in)]
                v = [rng.gauss(0.0, 1.0) for _ in range(d_in)]
                vn = vec_norm(v)
                v = vec_scale(v, 1.0 / max(vn, 1e-12))
                d3_h2 = fd3_central(x, v, 1e-2, w1, b1, w2, fn)
                d3_h3 = fd3_central(x, v, 1e-3, w1, b1, w2, fn)
                if abs(d3_h3) > seed_max:
                    seed_max = abs(d3_h3)
                if abs(d3_h3) < 1e-10:
                    zeros += 1
                if abs(d3_h3) > 100.0:
                    kink_blowup_cnt += 1
                drift = abs(d3_h2 - d3_h3) / (abs(d3_h3) + 1e-6)
                rel_drifts.append(drift)
            max_spikes.append(seed_max)
            zero_fracs.append(zeros / float(n_q))
        act_stats[name] = {
            "mean_step_refinement_rel_err": round(statistics.fmean(rel_drifts), 6),
            "median_step_refinement_rel_err": round(statistics.median(rel_drifts), 6),
            "mean_max_abs_d3_at_h1e3": round(statistics.fmean(max_spikes), 4),
            "overall_max_abs_d3_at_h1e3": round(max(max_spikes), 4),
            "exact_zero_d3_fraction": round(statistics.fmean(zero_fracs), 4),
            "kink_blowup_count_gt100": kink_blowup_cnt,
            "total_probes": total_probes,
        }

    return {
        "kill_4_1_pure_quadratic_T0": quad_summary,
        "kill_4_2_noise_wall": {
            "exact_var_amplification": exact_var_amp,
            "exact_nyquist_power_gain": exact_nyquist_amp,
            "exact_snap_over_jerk_ratio": str(snap_over_jerk_exact),
            "mc_verification_10seeds": mc_noise_table,
            "raw_vs_ema_vs_d4_sweep": noise_sweep,
        },
        "kill_4_3_relu_vs_smooth_activations": act_stats,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run EXP-D3-PRINCIPLE-CAVE CPU-only probe.")
    parser.add_argument("--out", type=str, default="", help="Optional JSON output path.")
    args = parser.parse_args()

    # Enforce strict CPU-only guard
    cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    require_ok(cuda_env == "", f"Expected CUDA_VISIBLE_DEVICES='', got {cuda_env!r}")

    exp1a = run_exp1a()
    exp1b = run_exp1b()
    exp2 = run_exp2()
    exp3a = run_exp3a_optifab()
    exp3b = run_exp3b_exact_invariants()
    exp4 = run_exp4_kill_gates(exp1a["optimizer_control"]["locked_cal_configs"])

    results = {
        "schema": "aletheia.d3_principle_probe.v1",
        "experiment_id": "EXP-D3-PRINCIPLE-CAVE",
        "seeds": {
            "cal": CAL_SEED,
            "primary": list(PRIMARY_SEEDS),
            "blind": list(BLIND_SEEDS),
        },
        "exp1a_rlvr_commit_cliff": exp1a,
        "exp1b_apollo_trait_phase": exp1b,
        "exp2_quantization_cubic": exp2,
        "exp3a_optifab_photonics": exp3a,
        "exp3b_foundation0_exact": exp3b,
        "exp4_anti_numerology_kill_gates": exp4,
    }
    digest = payload_sha256(results)
    final_obj = {"payload_sha256": digest, "results": results}

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(json.dumps(final_obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    # Compact deterministic summary to stdout
    print(f"PAYLOAD_SHA256={digest}")
    print("EXP1A_DETECT_PRIM:", json.dumps({k: (v["auroc"], v["mean_lead_steps"], v["fpr"]) for k, v in exp1a["early_warning"]["primary_0_4"].items()}, sort_keys=True))
    print("EXP1A_DETECT_BLIND:", json.dumps({k: (v["auroc"], v["mean_lead_steps"], v["fpr"]) for k, v in exp1a["early_warning"]["blind_10_14"].items()}, sort_keys=True))
    print("EXP1A_OPT_STRESS_PRIM:", json.dumps({k: (v["mean_final_reward"], v["collapse_count"]) for k, v in exp1a["optimizer_control"]["fixed_lr045_stress_primary_0_4"].items()}, sort_keys=True))
    print("EXP1A_OPT_STRESS_BLIND:", json.dumps({k: (v["mean_final_reward"], v["collapse_count"]) for k, v in exp1a["optimizer_control"]["fixed_lr045_stress_blind_10_14"].items()}, sort_keys=True))
    print("EXP1B_APOLLO_PRIM:", json.dumps({k: (v["auroc"], v["mean_lead_steps"], v["fpr"]) for k, v in exp1b["primary_0_4"].items()}, sort_keys=True))
    print("EXP1B_APOLLO_BLIND:", json.dumps({k: (v["auroc"], v["mean_lead_steps"], v["fpr"]) for k, v in exp1b["blind_10_14"].items()}, sort_keys=True))
    print("EXP2_4BPW_PRIM:", json.dumps({k: (v["mean_d2_hessian_loss"], v["mean_d3_cubic_signed_bias"], v["mean_total_loss_d2_plus_abs_bias"]) for k, v in exp2["skewed_4bpw_primary_0_4"].items()}, sort_keys=True))
    print("EXP2_4BPW_BLIND:", json.dumps({k: (v["mean_d2_hessian_loss"], v["mean_d3_cubic_signed_bias"], v["mean_total_loss_d2_plus_abs_bias"]) for k, v in exp2["skewed_4bpw_blind_10_14"].items()}, sort_keys=True))
    print("EXP2_UNCLIP_PRIM:", json.dumps({k: (v["mean_d2_hessian_loss"], v["mean_d3_cubic_abs_loss"], v["mean_d3_cubic_signed_bias"]) for k, v in exp2["skewed_unclipped_primary_0_4"].items()}, sort_keys=True))
    print("EXP3A_OPTIFAB:", json.dumps(exp3a["suppression_summary_db"], sort_keys=True))
    print("EXP3A_TOD:", json.dumps({k: v["temporal_skewness"] for k, v in exp3a["optical_dispersion_tod"].items()}, sort_keys=True))
    print("EXP4_QUAD_NULL:", json.dumps({k: (v["ratio_vs_AdamW"], v["wins_vs_AdamW_out_of_10"]) for k, v in exp4["kill_4_1_pure_quadratic_T0"].items()}, sort_keys=True))
    print("EXP4_RELU_VS_SMOOTH:", json.dumps({k: (v["overall_max_abs_d3_at_h1e3"], v["mean_step_refinement_rel_err"], v["exact_zero_d3_fraction"]) for k, v in exp4["kill_4_3_relu_vs_smooth_activations"].items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
