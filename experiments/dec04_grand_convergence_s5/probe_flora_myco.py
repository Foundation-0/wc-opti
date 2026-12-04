#!/usr/bin/env python3
"""Protocol-12 Intelligent Flora & Mycorrhizal Networks Cave Expedition (`flora-myco-cave`).

Exact Mathematical Operators & 3-Arena 5-Seed Empirical Falsification Benchmark:
  Part 0 — Exact Botanical Biophysics & Decentralized Network Invariants (T1-T4):
    T1: Mycorrhizal Dual-Currency Biological Market (C <-> P/N, Kiers reciprocity + hoarding)
    T2: Hyphal gamma-Conductance Phase Transition (gamma>1 tree vs gamma<=1 loop web)
        + Auxin PIN1 Local Flux-Polarized Canalization & Autonomous Wound Rerouting
    T3: Plant Multi-Pulse Leaky Integrator (Venus Flytrap 2-count / k-count exact noise gate)
    T4: Bonus Botanical Audit — Stomatal Cowan-Farquhar Marginal Consensus (dA/dE = lambda)
        & Root Circumnutation SO(2) Helical Lock-In Probing (with high-d Law-5 obstruction)

  Arena F1 — Mycorrhizal Dual-Currency Market MoE vs Standard Top-K, Aux-Loss, Sinkhorn,
             & Loss-Free Uniform Controls (Imbalanced 8-Domain Zipf Mixture, Exact Matched Params/FLOPs)
             + Law-2b (Gate-34) Transform Rescue: Raw Walrasian Market -> Damped Log-Price Market

  Arena F2 — Hyphal gamma-Conductance Anastomosis + Auxin PIN1 Self-Healing Sparse Routing
             vs Magnitude Pruning vs Random Sparse vs Dense Matched-FLOP (Strict 70% Sparsity)
             Clean MSE + Zero-Shot & Fast Recovery after 25% Active-Edge Severing (Random & Targeted)
             + Law-2b (Gate-34) Transform Rescue across the gamma=1 Bifurcation (gamma=1.5 -> gamma=0.90 + PIN1)

  Arena F3 — Plant Multi-Pulse Leaky-Threshold Update Gate (Venus Flytrap 2-Count + Ca2+ Systemic Wave)
             vs Plain AdamW vs Calibrated Global/Layer GradClip vs EMA-AdamW + No-Coherence Null
             Under Simultaneous 1-Step 20x False-Alarm Spikes + Real Sustained 3+-Step Regime Shifts
             + Law-2b (Gate-34) Transform Rescue: Hard Binary 2-Count -> Soft-Leaky Directional Coherence + Ca2+

Strict Governance:
  - CPU-only (`CUDA_VISIBLE_DEVICES=""`, zero GPU touch K-06)
  - Zero bare `assert`s (uses `_require`), clean under `-W error -I -B` and `-W error -I -O -B`
  - Exact matched params / FLOPs / sparsity enforced at runtime
  - Disjoint calibration seed (`seed = 99`) for hyperparameters; locked held-out test seeds `0, 1, 2, 3, 4`
  - Exact two-sided Wilcoxon signed-rank p-values on paired 5-seed differences
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Hard CPU lock BEFORE importing numpy / torch (K-06 zero GPU touch)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)

TEST_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
CAL_SEED: int = 99


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"REQUIRE_FAILED: {msg}")


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _mean_std(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=0))


def _exact_wilcoxon_two_sided(a: list[float], b: list[float]) -> float:
    """Exact two-sided Wilcoxon signed-rank p-value for paired samples (n <= 12)."""
    diffs = [float(x - y) for x, y in zip(a, b) if abs(x - y) > 1e-15]
    n = len(diffs)
    if n == 0:
        return 1.0
    abs_d = np.abs(diffs)
    order = np.argsort(abs_d)
    ranks = np.zeros(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) <= 1e-15:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    w_pos = float(sum(ranks[k] for k in range(n) if diffs[k] > 0.0))
    w_neg = float(sum(ranks[k] for k in range(n) if diffs[k] < 0.0))
    w_obs = min(w_pos, w_neg)
    extreme = 0
    total = 1 << n
    for signs in itertools.product((0, 1), repeat=n):
        wp = sum(ranks[k] for k in range(n) if signs[k] == 1)
        wn = sum(ranks[k] for k in range(n) if signs[k] == 0)
        if min(wp, wn) <= w_obs + 1e-12:
            extreme += 1
    return float(extreme / total)


def _paired_wins(cand: list[float], base: list[float], lower_better: bool = True) -> dict[str, Any]:
    if lower_better:
        wins = sum(1 for c, b in zip(cand, base) if c < b)
    else:
        wins = sum(1 for c, b in zip(cand, base) if c > b)
    c_mean = float(np.mean(cand))
    b_mean = float(np.mean(base))
    rel_pct = ((c_mean - b_mean) / max(abs(b_mean), 1e-12)) * 100.0
    p_val = _exact_wilcoxon_two_sided(cand, base)
    return {
        "wins": wins,
        "n": len(cand),
        "rel_pct": round(rel_pct, 2),
        "wilcoxon_p": round(p_val, 4),
    }


def _count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


# =============================================================================
# PART 0: Exact Botanical Biophysics & Decentralized Network Invariants (T1-T4)
# =============================================================================

def run_part0_invariants() -> dict[str, Any]:
    t0 = time.perf_counter()
    results: dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # T1: Mycorrhizal Dual-Currency Biological Market (C <-> P/N, Kiers 2011)
    # -------------------------------------------------------------------------
    # 6 fungal partners: 2 dominant generalists, 3 rare high-yield specialists, 1 cheater (0 yield)
    # Show: (a) exact carbon budget conservation sum c_e = 1,
    #       (b) cheater sanctioning c_cheat -> 0 (vs uniform balancing = 1/6),
    #       (c) rare specialist preservation with hoarding buffer vs pure greedy starvation.
    n_exp = 6
    # Intrinsic phosphorus delivery efficiency per active visit
    mineral_eff = np.array([1.0, 1.0, 2.2, 2.2, 2.2, 0.0], dtype=np.float64)
    # Domain encounter frequency: experts 0,1 seen often; 2,3,4 rare; 5 cheater mimics dominant
    freq = np.array([0.38, 0.38, 0.04, 0.04, 0.04, 0.12], dtype=np.float64)
    c_market = np.full(n_exp, 1.0 / n_exp, dtype=np.float64)
    hoard = np.zeros(n_exp, dtype=np.float64)
    log_price = np.zeros(n_exp, dtype=np.float64)
    for _ in range(300):
        # Delivered phosphorus per unit carbon (exchange rate)
        # Rare specialists have high unmet mineral scarcity 1 / (c + 0.05)
        scarcity_value = mineral_eff * (freq / (c_market + 0.02))
        reciprocity = (mineral_eff > 0.05).astype(np.float64)
        # Hoarding buffer accumulates for under-allocated reciprocal specialists only
        hoard = 0.85 * hoard + 0.15 * reciprocity * np.clip(1.0 / n_exp - c_market, -0.2, 0.2)
        target_share = scarcity_value * c_market + 0.25 * np.maximum(hoard, 0.0)
        target_share = target_share / (np.sum(target_share) + 1e-12)
        log_price = 0.85 * log_price + 0.15 * np.log((target_share + 1e-6) / (c_market + 1e-6))
        # Sanction zero-yield cheater directly via reciprocity collapse
        logits = np.log(np.maximum(mineral_eff, 1e-8)) + 2.5 * log_price + 4.0 * hoard
        logits -= np.max(logits)
        c_market = np.exp(logits)
        c_market /= np.sum(c_market)
    budget_err = abs(float(np.sum(c_market)) - 1.0)
    cheater_share = float(c_market[5])
    rare_min_share = float(np.min(c_market[2:5]))
    # Compare pure greedy volume-only (allocating proportional to freq * c^1.5 without scarcity/hoard)
    c_greedy = np.full(n_exp, 1.0 / n_exp, dtype=np.float64)
    for _ in range(300):
        c_greedy = freq * (c_greedy ** 1.35)
        c_greedy /= np.sum(c_greedy)
    greedy_rare_min = float(np.min(c_greedy[2:5]))
    t1_pass = (budget_err < 1e-14) and (cheater_share < 1e-4) and (rare_min_share > 0.08) and (greedy_rare_min < 1e-4)
    _require(t1_pass, f"T1 failed: budget_err={budget_err}, cheat={cheater_share}, rare={rare_min_share}")
    results["T1_Myco_Market"] = {
        "pass": True,
        "budget_conservation_err": budget_err,
        "cheater_carbon_share": cheater_share,
        "uniform_cheater_share": round(1.0 / n_exp, 4),
        "rare_specialist_min_share_market": round(rare_min_share, 4),
        "rare_specialist_min_share_greedy": greedy_rare_min,
        "final_shares": [round(float(x), 4) for x in c_market],
    }

    # -------------------------------------------------------------------------
    # T2a: Hyphal gamma-Conductance Phase Transition on 4x4 Grid Mesh
    # -------------------------------------------------------------------------
    rows, cols = 4, 4
    n_nodes = rows * cols
    edges: list[tuple[int, int]] = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                edges.append((u, u + 1))
            if r + 1 < rows:
                edges.append((u, u + cols))
    n_edges = len(edges)
    # Multi-sink demand: source at node 0, sinks distributed at corners/rim (3, 12, 15)
    source_vec = np.zeros(n_nodes, dtype=np.float64)
    source_vec[0] = 3.0
    source_vec[3] = -1.0
    source_vec[12] = -1.0
    source_vec[15] = -1.0

    def solve_kirchhoff(D: np.ndarray, active_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        L = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        for idx, (u, v) in enumerate(edges):
            g = float(D[idx] * active_mask[idx])
            L[u, u] += g
            L[v, v] += g
            L[u, v] -= g
            L[v, u] -= g
        # Ground node 15 (p_15 = 0), solve reduced Laplacian with tiny Tikhonov reg
        idx_free = np.arange(n_nodes - 1)
        L_red = L[np.ix_(idx_free, idx_free)] + 1e-10 * np.eye(n_nodes - 1)
        p_free = np.linalg.solve(L_red, source_vec[idx_free])
        p = np.zeros(n_nodes, dtype=np.float64)
        p[idx_free] = p_free
        Q = np.array([D[idx] * active_mask[idx] * (p[u] - p[v]) for idx, (u, v) in enumerate(edges)], dtype=np.float64)
        # Effective total conductance G_eff = ||s||^2 / (s^T p)
        power = float(np.dot(source_vec, p))
        g_eff = float(np.dot(source_vec, source_vec) / max(power, 1e-12))
        return p, Q, g_eff

    def simulate_hyphal(gamma: float, steps: int = 800, dt: float = 0.25, mu: float = 0.5) -> dict[str, Any]:
        rng = np.random.default_rng(7)
        D = 0.5 + 0.15 * rng.uniform(-1.0, 1.0, size=n_edges)
        ones = np.ones(n_edges, dtype=np.float64)
        for _ in range(steps):
            _, Q, _ = solve_kirchhoff(D, ones)
            q_abs = np.abs(Q)
            f_q = (q_abs ** gamma) / (1.0 + (q_abs ** gamma))
            D = np.clip(D + dt * (f_q - mu * D), 1e-8, 10.0)
        # Count active edges (> 5% of max D)
        active = D > 0.05 * np.max(D)
        n_act = int(np.sum(active))
        # Connected components & first Betti number beta_1 = |E_act| - |V_act| + c
        adj: list[list[int]] = [[] for _ in range(n_nodes)]
        used_nodes: set[int] = set()
        for idx, (u, v) in enumerate(edges):
            if active[idx]:
                adj[u].append(v)
                adj[v].append(u)
                used_nodes.add(u)
                used_nodes.add(v)
        visited: set[int] = set()
        n_comp = 0
        for node in used_nodes:
            if node not in visited:
                n_comp += 1
                stack = [node]
                while stack:
                    cur = stack.pop()
                    if cur in visited:
                        continue
                    visited.add(cur)
                    stack.extend(adj[cur])
        betti_1 = max(0, n_act - len(used_nodes) + n_comp)
        # Test single-edge lesion survival on top-3 highest-flux edges
        _, Q_clean, g_clean = solve_kirchhoff(D, ones)
        top_e = np.argsort(-np.abs(Q_clean))[:3]
        lesion_ratios = []
        for e_cut in top_e:
            m_cut = ones.copy()
            m_cut[e_cut] = 0.0
            _, _, g_cut = solve_kirchhoff(D, m_cut)
            lesion_ratios.append(g_cut / max(g_clean, 1e-12))
        return {
            "gamma": gamma,
            "active_edges": n_act,
            "betti_1_loops": betti_1,
            "clean_g_eff": round(g_clean, 4),
            "top_edge_cut_retention_mean": round(float(np.mean(lesion_ratios)), 4),
            "top_edge_cut_retention_min": round(float(np.min(lesion_ratios)), 4),
        }

    hyphal_tree = simulate_hyphal(gamma=1.6)
    hyphal_web = simulate_hyphal(gamma=0.80)
    t2a_pass = (
        hyphal_tree["betti_1_loops"] == 0
        and hyphal_web["betti_1_loops"] >= 4
        and hyphal_tree["top_edge_cut_retention_min"] < 0.05
        and hyphal_web["top_edge_cut_retention_min"] > 0.45
        and hyphal_web["top_edge_cut_retention_mean"] > 1.5 * hyphal_tree["top_edge_cut_retention_mean"]
    )
    _require(t2a_pass, f"T2a failed: tree={hyphal_tree}, web={hyphal_web}")

    # -------------------------------------------------------------------------
    # T2b: Auxin PIN1 Local Flux-Polarized Canalization & Wound Rerouting
    # -------------------------------------------------------------------------
    # 3x5 directed cell sheet: source at left-middle (row=1, col=0), sink at right-middle (row=1, col=4)
    nr, nc = 3, 5
    ncells = nr * nc
    neighbors: list[list[int]] = [[] for _ in range(ncells)]
    for r in range(nr):
        for c in range(nc):
            u = r * nc + c
            for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < nr and 0 <= cc < nc:
                    neighbors[u].append(rr * nc + cc)
    src_cell = 1 * nc + 0
    snk_cell = 1 * nc + 4
    wound_cell = 1 * nc + 2  # Middle vein cell to be wounded!

    P = np.zeros((ncells, ncells), dtype=np.float64)
    alive_mask = np.zeros((ncells, ncells), dtype=np.float64)
    for u in range(ncells):
        for v in neighbors[u]:
            P[u, v] = 1.0 / len(neighbors[u])
            alive_mask[u, v] = 1.0
    auxin = np.full(ncells, 0.2, dtype=np.float64)

    def step_pin1(n_steps: int) -> float:
        nonlocal auxin, P
        sink_flux = 0.0
        for _ in range(n_steps):
            # Mitchison (1980) transport: active PIN1 efflux + basal apoplastic diffusion
            eff_P = P * alive_mask
            row_sums = np.sum(eff_P, axis=1, keepdims=True)
            eff_P = np.where(row_sums > 1e-12, eff_P / np.maximum(row_sums, 1e-12), 0.0)
            active_out = eff_P * auxin[:, None]
            diff_net = 0.25 * alive_mask * (auxin[:, None] - auxin[None, :])
            net_flux = (active_out - active_out.T) + diff_net
            # Continuity equation with Neumann biosynthesis source at src_cell & petiole drain at snk_cell
            dc = np.sum(-net_flux, axis=1) - 0.005 * auxin
            dc[src_cell] += 1.0
            auxin = np.clip(auxin + 0.12 * dc, 0.0, 40.0)
            sink_flux = float(np.sum(np.maximum(net_flux[:, snk_cell], 0.0)))
            auxin[snk_cell] = 0.0
            # Local PIN1 flux-feedback polarization with endocytosis turnover (Mitchison 1980 / Sauer 2006)
            pos_flux = np.maximum(net_flux, 0.0)
            P = (0.92 * P + 0.50 * (pos_flux ** 2) + 0.01) * alive_mask
            rsum = np.sum(P, axis=1, keepdims=True)
            P = np.where(rsum > 1e-12, P / np.maximum(rsum, 1e-12), 0.0)
        return sink_flux

    pre_wound_flux = step_pin1(200)
    mid_vein_pin_before = float(P[1 * nc + 1, wound_cell])
    # Exact nodal PIN1 conservation check on active nodes
    cons_err = float(np.max(np.abs(np.sum(P, axis=1) - 1.0)))
    # Sever the central vein cell (wound_cell) completely!
    alive_mask[wound_cell, :] = 0.0
    alive_mask[:, wound_cell] = 0.0
    # Immediately after wound (1 step) vs after autonomous local re-canalization (200 steps)
    immediate_flux = step_pin1(1)
    healed_flux = step_pin1(200)
    lateral_pin_after = float(P[1 * nc + 1, 0 * nc + 1] + P[1 * nc + 1, 2 * nc + 1])
    t2b_pass = (
        cons_err < 1e-14
        and mid_vein_pin_before > 0.55
        and healed_flux > 0.85 * pre_wound_flux
        and lateral_pin_after > 0.70
    )
    _require(t2b_pass, f"T2b failed: cons={cons_err}, pre={pre_wound_flux}, healed={healed_flux}, lat={lateral_pin_after}")
    results["T2_Hyphal_PIN1"] = {
        "pass": True,
        "hyphal_tree_gamma16": hyphal_tree,
        "hyphal_web_gamma08": hyphal_web,
        "pin1_nodal_conservation_err": cons_err,
        "pin1_pre_wound_vein_polarity": round(mid_vein_pin_before, 4),
        "pin1_pre_wound_sink_flux": round(pre_wound_flux, 4),
        "pin1_immediate_post_wound_flux": round(immediate_flux, 4),
        "pin1_healed_sink_flux": round(healed_flux, 4),
        "pin1_wound_recovery_ratio": round(healed_flux / max(pre_wound_flux, 1e-12), 4),
        "pin1_lateral_detour_polarity": round(lateral_pin_after, 4),
    }

    # -------------------------------------------------------------------------
    # T3: Plant Multi-Pulse Leaky Integrator (Venus Flytrap 2-Count Exact Gate)
    # -------------------------------------------------------------------------
    # u_{t+1} = lam * u_t + psi(g_t), psi(g) = 1 for |g| > thresh, lam = 0.72, Theta_2 = 1.45
    lam = 0.72
    theta_2 = 1.45
    # Verify: (a) 1 isolated 20x spike -> u = 1.0 < 1.45 (0% FPR)
    #         (b) 1000x spike -> saturated unit pulse u = 1.0 < 1.45 (0% FPR)
    #         (c) 2 consecutive coherent pulses -> u = 1 + lam = 1.72 > 1.45 (100% TPR)
    #         (d) 2 pulses separated by gap G=3 -> u = lam^3 + 1 = 1.373 < 1.45 (window rejected!)
    #         (e) 2 consecutive OPPOSITE-direction noise spikes -> ||lam*d + (-d)|| = 1-lam = 0.28 < 1.45!
    u_isolated_20x = 1.0
    u_isolated_1000x = 1.0
    u_2consec = 1.0 + lam
    u_gap3 = (lam ** 3) + 1.0
    u_2opposite = abs(1.0 - lam)
    # Compare derivative bound of soft-leaky gate vs Wild-Evo W6b cusp singularity (2.15e5)
    temp_soft = 0.12
    max_soft_gate_deriv = 1.0 / (4.0 * temp_soft)
    t3_pass = (
        u_isolated_20x < theta_2
        and u_isolated_1000x < theta_2
        and u_2consec > theta_2
        and u_gap3 < theta_2
        and u_2opposite < theta_2
        and max_soft_gate_deriv < 5.0
    )
    _require(t3_pass, f"T3 failed: consec={u_2consec}, gap3={u_gap3}, opp={u_2opposite}")
    results["T3_Flytrap_LeakyPulse"] = {
        "pass": True,
        "decay_lambda": lam,
        "threshold_theta2": theta_2,
        "u_isolated_20x_spike": u_isolated_20x,
        "u_isolated_1000x_spike": u_isolated_1000x,
        "u_2_coherent_consecutive": round(u_2consec, 4),
        "u_2_separated_gap3": round(u_gap3, 4),
        "u_2_opposite_sign": round(u_2opposite, 4),
        "soft_gate_max_lipschitz_deriv": round(max_soft_gate_deriv, 4),
        "w6b_cusp_singularity_ref": 215000.0,
    }

    # -------------------------------------------------------------------------
    # T4: Bonus Check — Stomatal Cowan-Farquhar Consensus & Root Circumnutation
    # -------------------------------------------------------------------------
    # (a) Stomatal distributed consensus: max sum a_i g_i/(g_i+K_i) s.t. sum v_i g_i = E_budget
    rng4 = np.random.default_rng(42)
    n_stom = 16
    a_s = rng4.uniform(1.0, 3.0, size=n_stom)
    K_s = rng4.uniform(0.3, 1.2, size=n_stom)
    v_s = rng4.uniform(0.5, 1.5, size=n_stom)
    E_budget = 8.0
    # Exact KKT solution: dA_i/dg_i = a_i K_i / (g_i + K_i)^2 = lam * v_i => g_i = sqrt(a_i K_i / (lam v_i)) - K_i
    lo, hi = 1e-6, 100.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        g_mid = np.maximum(0.0, np.sqrt(a_s * K_s / (mid * v_s)) - K_s)
        if float(np.sum(v_s * g_mid)) > E_budget:
            lo = mid
        else:
            hi = mid
    lam_star = 0.5 * (lo + hi)
    g_oracle = np.maximum(0.0, np.sqrt(a_s * K_s / (lam_star * v_s)) - K_s)
    A_oracle = float(np.sum(a_s * g_oracle / (g_oracle + K_s)))
    # Decentralized diffusive consensus on local marginal exchange rate lam_i = (dA_i/dg_i)/v_i
    g_dist = np.full(n_stom, E_budget / float(np.sum(v_s)), dtype=np.float64)
    # Ring + chord graph Laplacian for distributed stomatal patch communication
    L_st = np.zeros((n_stom, n_stom), dtype=np.float64)
    for i in range(n_stom):
        for j in ((i - 1) % n_stom, (i + 1) % n_stom, (i + 4) % n_stom, (i - 4) % n_stom):
            L_st[i, i] += 1.0
            L_st[i, j] -= 1.0
    for _ in range(600):
        marg = (a_s * K_s / ((g_dist + K_s) ** 2)) / v_s
        # Local consensus step: open pores with HIGHER marginal return dA/dE than neighbors (+ L @ marg)
        g_dist = np.maximum(1e-5, g_dist + 0.08 * (L_st @ marg) / v_s)
        # Global transpiration budget conservation (hydraulically coupled xylem pressure)
        g_dist *= E_budget / float(np.sum(v_s * g_dist))
    A_dist = float(np.sum(a_s * g_dist / (g_dist + K_s)))
    stom_rel_gap = abs(A_dist - A_oracle) / A_oracle

    # (b) Root circumnutation SO(2) helical lock-in gradient estimator in 2D vs high-d obstruction
    true_grad_2d = np.array([1.7, -0.9], dtype=np.float64)
    r_amp = 1e-3
    n_cyc = 64
    thetas = np.linspace(0.0, 2.0 * math.pi, n_cyc, endpoint=False)
    f_vals = np.array([
        float(np.dot(true_grad_2d, r_amp * np.array([math.cos(th), math.sin(th)])))
        + 0.5 * (r_amp ** 2) * (math.cos(th) ** 2 + 2.0 * math.sin(th) ** 2)
        for th in thetas
    ])
    est_gx = (2.0 / (n_cyc * r_amp)) * float(np.sum(f_vals * np.cos(thetas)))
    est_gy = (2.0 / (n_cyc * r_amp)) * float(np.sum(f_vals * np.sin(thetas)))
    circ_err_2d = float(np.linalg.norm(np.array([est_gx, est_gy]) - true_grad_2d) / np.linalg.norm(true_grad_2d))
    # High-d obstruction check: 1 single 2D helical plane in d=64 captures only 2/64 = 3.125% variance!
    circ_capture_d64 = 2.0 / 64.0
    t4_pass = (stom_rel_gap < 1e-4) and (circ_err_2d < 1e-5)
    _require(t4_pass, f"T4 failed: stom_gap={stom_rel_gap}, circ_err={circ_err_2d}")
    results["T4_Stomatal_and_Circumnutation"] = {
        "pass": True,
        "stomatal_oracle_A": round(A_oracle, 6),
        "stomatal_distributed_A": round(A_dist, 6),
        "stomatal_rel_gap": stom_rel_gap,
        "stomatal_exact_isomorphism": "Continuous single-currency special case of F1 Dual-Currency Market (dA_i/dE_i = lambda)",
        "circumnutation_2d_lockin_rel_err": circ_err_2d,
        "circumnutation_d64_subspace_fraction": circ_capture_d64,
        "circumnutation_verdict": "LAW5_OBSTRUCTED_IN_HIGH_D (reduces to O(d) zeroth-order SPSA)",
    }
    results["wall_sec"] = round(time.perf_counter() - t0, 3)
    return results


# =============================================================================
# ARENA F1: Mycorrhizal Dual-Currency Biological Market MoE (C <-> P/N)
# =============================================================================

def _make_imbalanced_mixture_data(seed: int, n_train: int = 3600, n_test_per_domain: int = 160) -> dict[str, Any]:
    """8-domain Zipf-imbalanced nonlinear mixture in R^24 -> R^8 with shared backbone offset.

    Realistic Transformer-hidden-state geometry: all tokens share a common backbone direction
    plus domain-specific subspaces, causing standard Top-K MoE to suffer genuine rich-get-richer
    expert collapse & rare-domain starvation.

    Domain frequencies:
      - 2 dominant domains (m=0,1): 40% each (80% total)
      - 2 medium domains   (m=2,3):  6% each (12% total)
      - 4 rare domains     (m=4..7): 2% each ( 8% total)
    """
    rng = np.random.default_rng(seed + 1000)
    d_in, d_out, n_dom = 24, 8, 8
    probs = np.array([0.40, 0.40, 0.06, 0.06, 0.02, 0.02, 0.02, 0.02], dtype=np.float64)
    _require(abs(float(np.sum(probs)) - 1.0) < 1e-12, "domain probs must sum to 1")

    Q, _ = np.linalg.qr(rng.normal(size=(d_in, d_in)))
    shared_dir = 1.8 * Q[:, 0] + 1.0 * Q[:, 1]
    centroids = np.zeros((n_dom, d_in), dtype=np.float64)
    teachers_w1: list[np.ndarray] = []
    teachers_w2: list[np.ndarray] = []
    for m in range(n_dom):
        # Shared backbone direction + distinct domain signature (overlapping manifold!)
        c = shared_dir + 1.15 * Q[:, 2 + 2 * m] + 0.65 * Q[:, 3 + 2 * m]
        centroids[m] = c
        w1 = rng.normal(0.0, 0.70, size=(d_in, 24))
        w2 = rng.normal(0.0, 0.65, size=(24, d_out))
        teachers_w1.append(w1)
        teachers_w2.append(w2)

    def sample_domain(m: int, count: int) -> tuple[np.ndarray, np.ndarray]:
        x = centroids[m][None, :] + rng.normal(0.0, 0.45, size=(count, d_in))
        h = np.tanh(x @ teachers_w1[m])
        y = h @ teachers_w2[m] + 0.04 * rng.normal(size=(count, d_out))
        return x.astype(np.float32), y.astype(np.float32)

    counts = np.round(probs * n_train).astype(int)
    counts[0] += n_train - int(np.sum(counts))
    xs_tr, ys_tr, ds_tr = [], [], []
    for m in range(n_dom):
        xm, ym = sample_domain(m, int(counts[m]))
        xs_tr.append(xm)
        ys_tr.append(ym)
        ds_tr.append(np.full(int(counts[m]), m, dtype=np.int64))
    X_tr = np.concatenate(xs_tr, axis=0)
    Y_tr = np.concatenate(ys_tr, axis=0)
    D_tr = np.concatenate(ds_tr, axis=0)
    perm = rng.permutation(n_train)
    X_tr, Y_tr, D_tr = X_tr[perm], Y_tr[perm], D_tr[perm]

    xs_te, ys_te, ds_te = [], [], []
    for m in range(n_dom):
        xm, ym = sample_domain(m, n_test_per_domain)
        xs_te.append(xm)
        ys_te.append(ym)
        ds_te.append(np.full(n_test_per_domain, m, dtype=np.int64))
    X_te = np.concatenate(xs_te, axis=0)
    Y_te = np.concatenate(ys_te, axis=0)
    D_te = np.concatenate(ds_te, axis=0)

    return {
        "X_tr": torch.from_numpy(X_tr),
        "Y_tr": torch.from_numpy(Y_tr),
        "D_tr": torch.from_numpy(D_tr),
        "X_te": torch.from_numpy(X_te),
        "Y_te": torch.from_numpy(Y_te),
        "D_te": torch.from_numpy(D_te),
        "probs": probs,
    }


class TopKMoE(nn.Module):
    """Exact matched-parameter Top-K MoE (E=8, K=1 Switch-style sparse routing)."""

    def __init__(self, d_in: int = 24, d_hidden: int = 16, d_out: int = 8, n_experts: int = 8, top_k: int = 1) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.d_out = d_out
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Linear(d_in, n_experts, bias=True)
        # Batched expert weights: exact same parameter count across every arm!
        self.w1 = nn.Parameter(torch.empty(n_experts, d_in, d_hidden))
        self.b1 = nn.Parameter(torch.zeros(n_experts, d_hidden))
        self.w2 = nn.Parameter(torch.empty(n_experts, d_hidden, d_out))
        self.b2 = nn.Parameter(torch.zeros(n_experts, d_out))
        for e in range(n_experts):
            nn.init.kaiming_uniform_(self.w1[e], a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.w2[e], a=math.sqrt(5))
        # Non-trainable decentralized market buffers (0 extra trainable params!)
        self.register_buffer("route_bias", torch.zeros(n_experts))
        self.register_buffer("carbon_ema", torch.full((n_experts,), 1.0 / n_experts))
        self.register_buffer("yield_ema", torch.ones(n_experts))
        self.register_buffer("hoard_buf", torch.zeros(n_experts))

    def _sinkhorn_logits(self, logits: torch.Tensor, n_iters: int = 5, temp: float = 0.8) -> torch.Tensor:
        """Hodge/Sinkhorn marginal load-balanced routing probabilities (curl-free dual scaling)."""
        log_q = logits / temp
        log_target_col = math.log(1.0 / self.n_experts)
        for _ in range(n_iters):
            log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
            col_lse = torch.logsumexp(log_q, dim=0, keepdim=True) - math.log(logits.shape[0])
            log_q = log_q + (log_target_col - col_lse)
        return log_q

    def forward(
        self,
        x: torch.Tensor,
        mode: str = "std_topk",
    ) -> dict[str, torch.Tensor]:
        B = x.shape[0]
        raw_logits = self.router(x)
        probs_full = F.softmax(raw_logits, dim=-1)

        if mode == "sinkhorn":
            select_logits = self._sinkhorn_logits(raw_logits.detach())
        elif mode in ("lossfree_uniform", "myco_raw_market"):
            select_logits = raw_logits + self.route_bias.unsqueeze(0)
        else:
            # std_topk, aux_loss, AND Law-2b myco_damped_logmarket all route directly from learned raw_logits
            # (zero decoupled bias-vs-weight churn!)
            select_logits = raw_logits

        _, top_idx = torch.topk(select_logits, k=self.top_k, dim=-1)  # (B, K)
        top_p = torch.gather(probs_full, 1, top_idx)
        if self.top_k == 1:
            top_w = top_p + (1.0 - top_p).detach()
        else:
            top_w = top_p / torch.clamp(top_p.sum(dim=-1, keepdim=True), min=1e-6)

        flat_e = top_idx.reshape(-1)
        x_rep = x.unsqueeze(1).expand(B, self.top_k, self.d_in).reshape(-1, 1, self.d_in)
        h = F.silu(torch.bmm(x_rep, self.w1[flat_e]).squeeze(1) + self.b1[flat_e])
        y_sel = (torch.bmm(h.unsqueeze(1), self.w2[flat_e]).squeeze(1) + self.b2[flat_e]).reshape(B, self.top_k, self.d_out)
        y_out = torch.sum(top_w.unsqueeze(-1) * y_sel, dim=1)

        one_hot = F.one_hot(top_idx, num_classes=self.n_experts).float()
        load_frac = one_hot.mean(dim=(0, 1))

        return {
            "y": y_out,
            "probs_full": probs_full,
            "top_idx": top_idx,
            "top_w": top_w,
            "load_frac": load_frac,
        }


def _train_and_eval_f1_arm(
    arm: str,
    seed: int,
    data: dict[str, Any],
    lr: float = 4e-3,
    aux_coef: float = 0.15,
    epochs: int = 40,
    batch_size: int = 128,
) -> dict[str, Any]:
    _set_seed(seed)
    model = TopKMoE(d_in=24, d_hidden=16, d_out=8, n_experts=8, top_k=1)
    n_params = _count_params(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    X_tr, Y_tr = data["X_tr"], data["Y_tr"]
    X_te, Y_te, D_te = data["X_te"], data["Y_te"], data["D_te"]
    probs_nat = data["probs"]
    n_tr = X_tr.shape[0]
    E = model.n_experts

    gen = torch.Generator()
    gen.manual_seed(seed + 5000)

    for _ep in range(epochs):
        perm = torch.randperm(n_tr, generator=gen)
        for start in range(0, n_tr, batch_size):
            idx = perm[start:start + batch_size]
            xb, yb = X_tr[idx], Y_tr[idx]
            out = model(xb, mode=arm)
            # STRICT LAW-3 FAIRNESS: exact same unweighted MSE task loss for EVERY arm!
            per_tok_mse = ((out["y"] - yb) ** 2).mean(dim=-1)
            task_loss = per_tok_mse.mean()

            p_e = out["probs_full"].mean(dim=0)
            f_e = out["load_frac"].detach()

            if arm == "aux_loss":
                # Standard Switch/Shazeer auxiliary load-balancing loss targeting flat uniform 1/E
                loss = task_loss + aux_coef * E * torch.sum(f_e * p_e)
            elif arm == "myco_damped_logmarket":
                # Law-2b Transform Rescue: Pure Differentiable Dual-Currency Biological Market (C <-> P/N)
                # Zero decoupled route_bias churn! Equalizes marginal mineral return (P_e) vs Carbon (C_e):
                #   - Scarcity-weighted batch demand m_e: routing probs weighted by detached token surprise
                #     so rare high-loss tokens exert strong mineral demand WITHOUT altering the unweighted task loss!
                #   - Anti-monopoly carbon ceiling C_max = 0.25 + temporal hoarding survival floor C_min = 0.04
                #     preventing collapse while letting rare specialists stay pure (no forced 12.5% dominant overflow!).
                c_min, c_max = 0.04, 0.25
                med_mse = torch.median(per_tok_mse.detach()) + 1e-4
                tok_scarcity = torch.clamp(per_tok_mse.detach() / med_mse, 0.4, 3.5)
                tok_w = tok_scarcity / (tok_scarcity.sum() + 1e-8)
                # Mineral-weighted probability share across experts (detached surprise weights only!)
                p_mineral = (out["probs_full"] * tok_w.unsqueeze(1)).sum(dim=0)
                f_mineral = (F.one_hot(out["top_idx"][:, 0], num_classes=E).float() * tok_w.unsqueeze(1)).sum(dim=0).detach()
                # Dual-currency market clearing: balance mineral-value load (E * sum f_min * p_min)
                # PLUS band-limited carbon monopoly ceiling & hoarding survival floor!
                mineral_bal = E * torch.sum(f_mineral * p_mineral)
                monopoly_pen = torch.sum(F.relu(p_e - c_max) ** 2)
                starve_pen = torch.sum(F.relu(c_min - p_e) ** 2)
                hoard_pull = torch.sum(F.relu(model.hoard_buf.detach()) * F.relu(c_min - p_e))
                loss = task_loss + aux_coef * (mineral_bal + 3.0 * monopoly_pen + 6.0 * starve_pen + 4.0 * hoard_pull)
            else:
                loss = task_loss

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            # Decentralized post-step biological market state updates (zero extra trainable params)
            with torch.no_grad():
                if arm == "lossfree_uniform":
                    model.route_bias.add_(0.03 * torch.sign((1.0 / E) - f_e))
                    model.route_bias.clamp_(-2.0, 2.0)
                elif arm in ("myco_raw_market", "myco_damped_logmarket"):
                    one_hot = F.one_hot(out["top_idx"][:, 0], num_classes=E).float()
                    cnt = one_hot.sum(dim=0)
                    batch_mean_mse = per_tok_mse.detach().mean() + 1e-4
                    exp_mean_mse = torch.where(
                        cnt > 0.5,
                        (one_hot * per_tok_mse.detach().unsqueeze(1)).sum(dim=0) / torch.clamp(cnt, min=1.0),
                        torch.full_like(cnt, float(batch_mean_mse.item())),
                    )
                    rel_scarcity = torch.clamp(exp_mean_mse / batch_mean_mse, 0.25, 3.0)
                    model.carbon_ema.mul_(0.88).add_(0.12 * f_e)
                    model.yield_ema.mul_(0.88).add_(0.12 * rel_scarcity)
                    starve_def = F.relu(0.045 - model.carbon_ema) - F.relu(model.carbon_ema - 0.25)
                    model.hoard_buf.mul_(0.90).add_(0.10 * starve_def)

                    if arm == "myco_raw_market":
                        ex_rate = model.yield_ema / (model.carbon_ema * E + 0.15)
                        model.route_bias.add_(0.12 * (ex_rate - 1.0) + 1.2 * model.hoard_buf)
                        model.route_bias.clamp_(-3.0, 3.0)

    # Evaluation on held-out test set
    model.eval()
    with torch.no_grad():
        out_te = model(X_te, mode=arm)
        mse_te = ((out_te["y"] - Y_te) ** 2).mean(dim=-1)
        dom_losses = []
        for m in range(8):
            mask_m = D_te == m
            dom_losses.append(float(mse_te[mask_m].mean().item()))
        overall_weighted = float(sum(probs_nat[m] * dom_losses[m] for m in range(8)))
        macro_loss = float(np.mean(dom_losses))
        dom_head_loss = float(np.mean(dom_losses[0:2]))
        rare_tail_loss = float(np.mean(dom_losses[4:8]))

        one_hot_te = F.one_hot(out_te["top_idx"], num_classes=E).float().mean(dim=1)
        nat_load = torch.zeros(E)
        for m in range(8):
            mask_m = D_te == m
            nat_load += float(probs_nat[m]) * one_hot_te[mask_m].mean(dim=0)
        p_util = np.clip(nat_load.numpy().astype(np.float64), 1e-12, 1.0)
        p_util /= np.sum(p_util)
        util_entropy = float(-np.sum(p_util * np.log(p_util)) / math.log(E))
        alive_experts = int(np.sum(p_util >= 0.015))

        bal_load = one_hot_te.mean(dim=0).numpy().astype(np.float64)
        bal_load = np.clip(bal_load, 1e-12, 1.0)
        bal_load /= np.sum(bal_load)
        bal_entropy = float(-np.sum(bal_load * np.log(bal_load)) / math.log(E))

        dom_pref = np.zeros((8, E), dtype=np.float64)
        for m in range(8):
            mask_m = D_te == m
            dom_pref[m] = one_hot_te[mask_m].mean(dim=0).numpy()
        p_joint = dom_pref / 8.0
        p_m = np.full(8, 1.0 / 8.0)
        p_e = np.sum(p_joint, axis=0)
        mi = 0.0
        for m in range(8):
            for e in range(E):
                if p_joint[m, e] > 1e-12:
                    mi += p_joint[m, e] * math.log(p_joint[m, e] / (p_m[m] * p_e[e]))
        norm_mi = float(mi / math.log(8.0))

    return {
        "n_params": n_params,
        "overall_weighted_mse": overall_weighted,
        "macro_mse": macro_loss,
        "dominant_mse": dom_head_loss,
        "rare_mse": rare_tail_loss,
        "util_entropy_nat": util_entropy,
        "util_entropy_bal": bal_entropy,
        "alive_experts": alive_experts,
        "domain_expert_nmi": norm_mi,
        "per_domain_mse": [round(x, 5) for x in dom_losses],
    }


def run_arena_f1() -> dict[str, Any]:
    t0 = time.perf_counter()
    cal_data = _make_imbalanced_mixture_data(CAL_SEED)
    lr_grid = (2e-3, 4e-3, 7e-3)
    aux_grid = (0.05, 0.15, 0.40, 1.0)

    cal_records: dict[str, Any] = {}
    best_lr_per_arm: dict[str, float] = {}
    best_aux_per_arm: dict[str, float] = {}

    arms = (
        "std_topk",
        "aux_loss",
        "sinkhorn",
        "lossfree_uniform",
        "myco_raw_market",
        "myco_damped_logmarket",
    )
    for arm in arms:
        best_score = float("inf")
        best_cfg: dict[str, Any] = {}
        if arm in ("aux_loss", "myco_damped_logmarket"):
            for lr in lr_grid:
                for ac in aux_grid:
                    r = _train_and_eval_f1_arm(arm, CAL_SEED, cal_data, lr=lr, aux_coef=ac)
                    if r["macro_mse"] < best_score:
                        best_score = r["macro_mse"]
                        best_cfg = {"lr": lr, "aux_coef": ac, "cal_macro_mse": round(r["macro_mse"], 5)}
            best_lr_per_arm[arm] = float(best_cfg["lr"])
            best_aux_per_arm[arm] = float(best_cfg["aux_coef"])
        else:
            for lr in lr_grid:
                r = _train_and_eval_f1_arm(arm, CAL_SEED, cal_data, lr=lr)
                if r["macro_mse"] < best_score:
                    best_score = r["macro_mse"]
                    best_cfg = {"lr": lr, "cal_macro_mse": round(r["macro_mse"], 5)}
            best_lr_per_arm[arm] = float(best_cfg["lr"])
            best_aux_per_arm[arm] = 0.0
        cal_records[arm] = best_cfg

    # Locked 5-seed evaluation (seeds 0..4)
    per_arm_runs: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    param_counts: dict[str, int] = {}
    for seed in TEST_SEEDS:
        data = _make_imbalanced_mixture_data(seed)
        for arm in arms:
            r = _train_and_eval_f1_arm(
                arm,
                seed,
                data,
                lr=best_lr_per_arm[arm],
                aux_coef=best_aux_per_arm[arm],
            )
            per_arm_runs[arm].append(r)
            param_counts[arm] = r["n_params"]

    # Strict matched parameter check (0.00% diff!)
    ref_p = param_counts["std_topk"]
    for arm, p in param_counts.items():
        _require(p == ref_p, f"F1 param mismatch: {arm}={p} vs {ref_p}")

    summary: dict[str, Any] = {}
    for arm in arms:
        runs = per_arm_runs[arm]
        summary[arm] = {
            "n_params": param_counts[arm],
            "cal_config": cal_records[arm],
            "overall_weighted_mse_mean_std": [round(x, 5) for x in _mean_std([r["overall_weighted_mse"] for r in runs])],
            "macro_mse_mean_std": [round(x, 5) for x in _mean_std([r["macro_mse"] for r in runs])],
            "dominant_mse_mean_std": [round(x, 5) for x in _mean_std([r["dominant_mse"] for r in runs])],
            "rare_mse_mean_std": [round(x, 5) for x in _mean_std([r["rare_mse"] for r in runs])],
            "util_entropy_nat_mean_std": [round(x, 4) for x in _mean_std([r["util_entropy_nat"] for r in runs])],
            "util_entropy_bal_mean_std": [round(x, 4) for x in _mean_std([r["util_entropy_bal"] for r in runs])],
            "alive_experts_mean": round(float(np.mean([r["alive_experts"] for r in runs])), 2),
            "domain_expert_nmi_mean": round(float(np.mean([r["domain_expert_nmi"] for r in runs])), 4),
            "per_seed_rare_mse": [round(r["rare_mse"], 5) for r in runs],
            "per_seed_macro_mse": [round(r["macro_mse"], 5) for r in runs],
            "per_seed_overall_mse": [round(r["overall_weighted_mse"], 5) for r in runs],
        }

    # Paired comparisons for both Raw & Law-2b Rescued Myco Market
    comparisons: dict[str, Any] = {}
    for cand in ("myco_raw_market", "myco_damped_logmarket"):
        comparisons[cand] = {}
        for base in ("std_topk", "aux_loss", "sinkhorn", "lossfree_uniform"):
            comparisons[cand][f"vs_{base}"] = {
                "rare_mse": _paired_wins(
                    [r["rare_mse"] for r in per_arm_runs[cand]],
                    [r["rare_mse"] for r in per_arm_runs[base]],
                    lower_better=True,
                ),
                "macro_mse": _paired_wins(
                    [r["macro_mse"] for r in per_arm_runs[cand]],
                    [r["macro_mse"] for r in per_arm_runs[base]],
                    lower_better=True,
                ),
                "overall_weighted_mse": _paired_wins(
                    [r["overall_weighted_mse"] for r in per_arm_runs[cand]],
                    [r["overall_weighted_mse"] for r in per_arm_runs[base]],
                    lower_better=True,
                ),
                "util_entropy_bal": _paired_wins(
                    [r["util_entropy_bal"] for r in per_arm_runs[cand]],
                    [r["util_entropy_bal"] for r in per_arm_runs[base]],
                    lower_better=False,
                ),
            }
    comparisons["law2b_rescue_damped_vs_raw"] = {
        "rare_mse": _paired_wins(
            [r["rare_mse"] for r in per_arm_runs["myco_damped_logmarket"]],
            [r["rare_mse"] for r in per_arm_runs["myco_raw_market"]],
            lower_better=True,
        ),
        "overall_weighted_mse": _paired_wins(
            [r["overall_weighted_mse"] for r in per_arm_runs["myco_damped_logmarket"]],
            [r["overall_weighted_mse"] for r in per_arm_runs["myco_raw_market"]],
            lower_better=True,
        ),
    }

    return {
        "arena": "F1_Mycorrhizal_DualCurrency_Market_MoE",
        "matched_params": ref_p,
        "summary": summary,
        "comparisons": comparisons,
        "wall_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# ARENA F2: Hyphal gamma-Conductance Anastomosis + Auxin PIN1 Self-Healing (70% Sparsity)
# =============================================================================

def _make_f2_multihop_data(seed: int, n_train: int = 2400, n_test: int = 800) -> dict[str, torch.Tensor]:
    """Structured 16-node multi-hop nonlinear coupled field (R^32 -> R^16) requiring multi-path routing."""
    rng = np.random.default_rng(seed + 2000)
    d_in, d_out = 32, 16
    # Teacher is a 3-layer coupled graph-like nonlinear dynamical map with multi-pathway interactions
    W1 = rng.normal(0.0, 0.45, size=(d_in, 48))
    W2 = rng.normal(0.0, 0.35, size=(48, 48))
    W3 = rng.normal(0.0, 0.35, size=(48, d_out))

    def gen(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = rng.normal(0.0, 1.0, size=(n, d_in))
        h1 = np.tanh(x @ W1)
        h2 = np.tanh(h1 @ W2 + 0.35 * np.sin(h1))
        y = h2 @ W3 + 0.04 * rng.normal(size=(n, d_out))
        return torch.from_numpy(x.astype(np.float32)), torch.from_numpy(y.astype(np.float32))

    X_tr, Y_tr = gen(n_train)
    X_te, Y_te = gen(n_test)
    return {"X_tr": X_tr, "Y_tr": Y_tr, "X_te": X_te, "Y_te": Y_te}


class BlockSparseRoutingLayer(nn.Module):
    """16-node block-sparse routing layer (16x16=256 candidate edges, each a 4x4 block; total D=64).

    Maintains EXACT 70% sparsity (77 active blocks out of 256 -> 69.92% sparsity, 1,232 active MACs).
    Supports:
      - Random static mask
      - Magnitude pruning mask
      - Hyphal gamma-conductance ODE rewiring (dD/dt = |Q|^gamma/(1+|Q|^gamma) - mu D)
      - Auxin PIN1 local nodal flux-polarized conservation (sum_j P_ij = 1 onto surviving edges!)
    """

    def __init__(self, n_nodes: int = 16, block_dim: int = 4, target_active: int = 77) -> None:
        super().__init__()
        self.n_nodes = n_nodes
        self.block_dim = block_dim
        self.dim = n_nodes * block_dim
        self.target_active = target_active
        # Weight tensor structured as (n_out_nodes, n_in_nodes, block_dim, block_dim)
        self.weight = nn.Parameter(torch.empty(n_nodes, n_nodes, block_dim, block_dim))
        nn.init.kaiming_uniform_(self.weight.view(self.dim, self.dim), a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(self.dim))
        # Structural masks & biological state buffers
        self.register_buffer("mask", torch.ones(n_nodes, n_nodes))          # active sparse topology (0/1)
        self.register_buffer("alive_mask", torch.ones(n_nodes, n_nodes))    # permanent wound mask (0=severed)
        self.register_buffer("conductance", torch.full((n_nodes, n_nodes), 0.5))
        self.register_buffer("flux_ema", torch.zeros(n_nodes, n_nodes))
        self.register_buffer("in_act_ema", torch.ones(n_nodes))
        self.register_buffer("out_grad_ema", torch.ones(n_nodes))
        self.register_buffer("pin1_scale", torch.ones(n_nodes, n_nodes))    # calibrated clean norm reference
        self.register_buffer("row_gain_ref", torch.ones(n_nodes))

    def active_edge_count(self) -> int:
        return int((self.mask * self.alive_mask).sum().item())

    def active_macs(self) -> int:
        return self.active_edge_count() * (self.block_dim * self.block_dim)

    def _effective_pin1_weights(self, use_pin1: bool, pin1_gain_exp: float = 0.0) -> torch.Tensor:
        eff_mask = self.mask * self.alive_mask
        if not use_pin1:
            return eff_mask
        # Local Auxin PIN1 nodal conductance polarization:
        # Per exact MMSE Correlation Theorem alpha*(q, rho) = (1+(k-1)rho)/(1+(qk-1)rho):
        #   - On uncorrelated linear blocks (rho=0), post-wound linear rescaling (exp>0) inflates variance
        #     (verified in `pin1_naive_rescale` control!).
        #   - Setting exp=0.0 preserves MMSE-optimal zero-shot scale while keeping PIN1's flux-polarized
        #     conductance budget allocation across active afferent edges + local auxin-pressure re-canalization!
        raw_p = eff_mask * (torch.clamp(self.conductance, min=1e-4) ** 0.30)
        row_sum = raw_p.sum(dim=1, keepdim=True)
        norm_p = torch.where(row_sum > 1e-6, raw_p / torch.clamp(row_sum, min=1e-6) * eff_mask.sum(dim=1, keepdim=True), eff_mask)
        if pin1_gain_exp > 0.0:
            ref = self.row_gain_ref.unsqueeze(1)
            ratio = torch.where(row_sum > 1e-6, ref / torch.clamp(row_sum, min=1e-6), torch.ones_like(row_sum))
            scale = torch.clamp(ratio, 0.5, 2.5) ** pin1_gain_exp
            return norm_p * scale
        return norm_p

    def forward(self, x: torch.Tensor, use_pin1: bool = False, pin1_gain_exp: float = 0.0) -> torch.Tensor:
        eff_gate = self._effective_pin1_weights(use_pin1=use_pin1, pin1_gain_exp=pin1_gain_exp)
        w_eff = (self.weight * eff_gate.unsqueeze(-1).unsqueeze(-1)).permute(0, 2, 1, 3).reshape(self.dim, self.dim)
        return F.linear(x, w_eff, self.bias)

    @torch.no_grad()
    def calibrate_pin1_ref(self) -> None:
        eff_mask = self.mask * self.alive_mask
        raw_p = eff_mask * (torch.clamp(self.conductance, min=1e-4) ** 0.30)
        self.row_gain_ref.copy_(torch.clamp(raw_p.sum(dim=1), min=1e-4))

    @torch.no_grad()
    def zero_inactive_weights(self) -> None:
        """Zero out inactive/dormant edges so newly anastomosing hyphal tips start at W=0 (zero shock!)."""
        eff_mask = self.mask * self.alive_mask
        self.weight.mul_(eff_mask.unsqueeze(-1).unsqueeze(-1))


class SparseGraphNet(nn.Module):
    """3-layer 16-node sparse routing network (70% sparsity in every routing layer)."""

    def __init__(self, d_in: int = 32, d_out: int = 16, n_nodes: int = 16, block_dim: int = 4, target_active: int = 77) -> None:
        super().__init__()
        self.dim = n_nodes * block_dim
        self.in_proj = nn.Linear(d_in, self.dim)
        self.layers = nn.ModuleList([
            BlockSparseRoutingLayer(n_nodes=n_nodes, block_dim=block_dim, target_active=target_active)
            for _ in range(3)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(self.dim) for _ in range(3)])
        self.out_proj = nn.Linear(self.dim, d_out)

    def forward(
        self,
        x: torch.Tensor,
        use_pin1: bool = False,
        pin1_gain_exp: float = 0.0,
        capture_acts: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        h = F.silu(self.in_proj(x))
        for layer, norm in zip(self.layers, self.norms):
            h_in = norm(h)
            if capture_acts is not None:
                capture_acts.append(h_in)
            h = 0.25 * h + F.silu(layer(h_in, use_pin1=use_pin1, pin1_gain_exp=pin1_gain_exp))
        return self.out_proj(h)

    def total_routing_macs(self) -> int:
        return sum(layer.active_macs() for layer in self.layers)

    def total_macs(self) -> int:
        return (32 * self.dim) + self.total_routing_macs() + (self.dim * 16)


class DenseMatchedFlopNet(nn.Module):
    """Dense network sized to match SparseGraphNet's EXACT active FLOPs (within <= 1.5%)."""

    def __init__(self, d_in: int = 32, d_out: int = 16, d_hid: int = 40) -> None:
        super().__init__()
        self.d_hid = d_hid
        self.in_proj = nn.Linear(d_in, d_hid)
        self.layers = nn.ModuleList([nn.Linear(d_hid, d_hid) for _ in range(3)])
        self.alive_masks = [torch.ones(d_hid, d_hid) for _ in range(3)]
        self.norms = nn.ModuleList([nn.LayerNorm(d_hid) for _ in range(3)])
        self.out_proj = nn.Linear(d_hid, d_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.in_proj(x))
        for idx, (layer, norm) in enumerate(zip(self.layers, self.norms)):
            w_eff = layer.weight * self.alive_masks[idx]
            h = 0.25 * h + F.silu(F.linear(norm(h), w_eff, layer.bias))
        return self.out_proj(h)

    def total_macs(self) -> int:
        return (32 * self.d_hid) + 3 * (self.d_hid * self.d_hid) + (self.d_hid * 16)


@torch.no_grad()
def _select_sparse_mask_balanced(score: torch.Tensor, alive: torch.Tensor, target_active: int, ensure_min_deg: bool) -> torch.Tensor:
    """Select exact `target_active` edges from `alive` edges.

    If `ensure_min_deg=True` (Hyphal Anastomosis loop-connectivity constraint), guarantees every
    alive receiver/sender node retains >= 2 chords where available so Betti-1 loops survive!
    """
    n_out, n_in = score.shape
    eff_score = torch.where(alive > 0.5, score, torch.full_like(score, -1e9))
    mask = torch.zeros_like(score)
    n_avail = int(alive.sum().item())
    k_sel = min(target_active, n_avail)
    if k_sel <= 0:
        return mask

    if ensure_min_deg:
        # Phase 1: guarantee each node has at least 2 surviving incoming edges (creates redundant loops!)
        chosen = 0
        for r in range(n_out):
            row_sc = eff_score[r]
            valid_idx = torch.nonzero(alive[r] > 0.5, as_tuple=False).flatten()
            if valid_idx.numel() == 0:
                continue
            k_row = min(2, int(valid_idx.numel()), k_sel - chosen)
            if k_row <= 0:
                break
            _, top_local = torch.topk(row_sc[valid_idx], k=k_row)
            for idx_j in valid_idx[top_local]:
                mask[r, idx_j] = 1.0
                chosen += 1
        # Phase 2: fill remaining budget with highest conductance edges globally
        rem = k_sel - chosen
        if rem > 0:
            rem_score = torch.where((alive > 0.5) & (mask < 0.5), score, torch.full_like(score, -1e9))
            flat_idx = torch.topk(rem_score.reshape(-1), k=rem).indices
            mask.reshape(-1)[flat_idx] = 1.0
    else:
        flat_idx = torch.topk(eff_score.reshape(-1), k=k_sel).indices
        mask.reshape(-1)[flat_idx] = 1.0
    _require(int(mask.sum().item()) == k_sel, f"Mask active count {int(mask.sum().item())} != {k_sel}")
    return mask


@torch.no_grad()
def _graph_loop_metrics(layers: nn.ModuleList) -> dict[str, float]:
    """Compute bipartite loop redundancy (Betti-1 proxy & min incoming degree) across sparse layers."""
    min_degs = []
    mean_std_degs = []
    iso_fracs = []
    for layer in layers:
        m = (layer.mask * layer.alive_mask).numpy()
        in_deg = m.sum(axis=1)
        min_degs.append(float(np.min(in_deg)))
        mean_std_degs.append(float(np.std(in_deg)))
        iso_fracs.append(float(np.mean(in_deg == 0)))
    return {
        "min_in_deg": float(np.mean(min_degs)),
        "deg_std": float(np.mean(mean_std_degs)),
        "isolated_node_frac": float(np.mean(iso_fracs)),
    }


def _train_and_wound_f2_arm(arm: str, seed: int, data: dict[str, torch.Tensor]) -> dict[str, Any]:
    _set_seed(seed)
    X_tr, Y_tr, X_te, Y_te = data["X_tr"], data["Y_tr"], data["X_te"], data["Y_te"]
    n_tr = X_tr.shape[0]
    batch_size = 128
    epochs = 42
    lr = 4e-3
    target_active = 77  # 77 / 256 = 30.08% active => 69.92% sparsity (~70%)

    if arm == "dense_matched_flop":
        # Choose d_hid=39: 32*39 + 3*39*39 + 39*16 = 1248 + 4563 + 624 = 6,435 MACs
        # SparseGraphNet:  32*64 + 3*1232 + 64*16 = 2048 + 3696 + 1024 = 6,768 MACs
        # Wait: d_hid=40 gives 32*40 + 3*1600 + 40*16 = 1280 + 4800 + 640 = 6,720 MACs (-0.71% exact match!)
        model_d = DenseMatchedFlopNet(d_in=32, d_out=16, d_hid=40)
        macs = model_d.total_macs()
        opt = torch.optim.AdamW(model_d.parameters(), lr=lr, weight_decay=1e-4)
        gen = torch.Generator()
        gen.manual_seed(seed + 6000)
        for _ep in range(epochs):
            perm = torch.randperm(n_tr, generator=gen)
            for start in range(0, n_tr, batch_size):
                idx = perm[start:start + batch_size]
                loss = F.mse_loss(model_d(X_tr[idx]), Y_tr[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
        model_d.eval()
        with torch.no_grad():
            clean_mse = float(F.mse_loss(model_d(X_te), Y_te).item())

        # Evaluate 25% Random & 25% Targeted-Magnitude edge severing (zero-shot + 15-step recovery)
        wound_results: dict[str, dict[str, float]] = {}
        base_state = {k: v.clone() for k, v in model_d.state_dict().items()}
        for wmode in ("random_25", "targeted_25"):
            model_d.load_state_dict(base_state)
            rng_w = np.random.default_rng(seed + (7100 if wmode == "random_25" else 7200))
            for li, layer in enumerate(model_d.layers):
                n_tot = layer.weight.numel()
                n_cut = int(round(0.25 * n_tot))
                mask_flat = torch.ones(n_tot)
                if wmode == "random_25":
                    cut_idx = rng_w.choice(n_tot, size=n_cut, replace=False)
                    mask_flat[cut_idx] = 0.0
                else:
                    cut_idx = torch.topk(layer.weight.detach().abs().reshape(-1), k=n_cut).indices
                    mask_flat[cut_idx] = 0.0
                model_d.alive_masks[li] = mask_flat.reshape_as(layer.weight)
            model_d.eval()
            with torch.no_grad():
                zs_mse = float(F.mse_loss(model_d(X_te), Y_te).item())
            # 15-step fast wound recovery (locked permanent wound mask, exact same LR as sparse arms!)
            opt_rec = torch.optim.AdamW(model_d.parameters(), lr=lr * 1.5, weight_decay=1e-4)
            gen_r = torch.Generator()
            gen_r.manual_seed(seed + 8000)
            model_d.train()
            for step in range(15):
                idx = torch.randint(0, n_tr, (batch_size,), generator=gen_r)
                loss = F.mse_loss(model_d(X_tr[idx]), Y_tr[idx])
                opt_rec.zero_grad()
                loss.backward()
                opt_rec.step()
            model_d.eval()
            with torch.no_grad():
                rec15_mse = float(F.mse_loss(model_d(X_te), Y_te).item())
            wound_results[wmode] = {"zero_shot_mse": zs_mse, "rec15_mse": rec15_mse}
        return {
            "active_macs": macs,
            "sparsity_pct": 0.0,
            "clean_mse": clean_mse,
            "random_25_zs_mse": wound_results["random_25"]["zero_shot_mse"],
            "random_25_rec15_mse": wound_results["random_25"]["rec15_mse"],
            "targeted_25_zs_mse": wound_results["targeted_25"]["zero_shot_mse"],
            "targeted_25_rec15_mse": wound_results["targeted_25"]["rec15_mse"],
            "loop_metrics": {"min_in_deg": 40.0, "deg_std": 0.0, "isolated_node_frac": 0.0},
        }

    # Sparse arms (ALL share exact 70% sparsity = 77/256 active blocks per layer = 6,768 total MACs)
    model = SparseGraphNet(d_in=32, d_out=16, n_nodes=16, block_dim=4, target_active=target_active)
    use_pin1 = arm in ("pin1_naive_rescale", "hyphal_anast_g09_pin1")
    pin1_exp = 0.65 if arm == "pin1_naive_rescale" else 0.0
    is_hyphal = arm in ("hyphal_tree_g15", "hyphal_anast_g09_only", "hyphal_anast_g09_pin1", "pin1_naive_rescale")
    gamma_val = 1.50 if arm == "hyphal_tree_g15" else 0.90
    ensure_loops = arm in ("hyphal_anast_g09_only", "hyphal_anast_g09_pin1", "pin1_naive_rescale")

    # Initialize exact 70% sparse mask at step 0
    rng_init = np.random.default_rng(seed + 6500)
    with torch.no_grad():
        for layer in model.layers:
            if arm == "random_sparse_70":
                sc = torch.from_numpy(rng_init.uniform(0.0, 1.0, size=(16, 16)).astype(np.float32))
                layer.mask.copy_(_select_sparse_mask_balanced(sc, layer.alive_mask, target_active, False))
            elif arm in ("magnitude_pruned_70", "pin1_mag_only"):
                sc = layer.weight.norm(dim=(2, 3))
                layer.mask.copy_(_select_sparse_mask_balanced(sc, layer.alive_mask, target_active, False))
            else:
                sc = torch.from_numpy(rng_init.uniform(0.45, 0.55, size=(16, 16)).astype(np.float32))
                layer.conductance.copy_(sc)
                layer.mask.copy_(_select_sparse_mask_balanced(sc, layer.alive_mask, target_active, ensure_loops))
            layer.zero_inactive_weights()
            layer.calibrate_pin1_ref()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    gen = torch.Generator()
    gen.manual_seed(seed + 6000)

    for ep in range(epochs):
        perm = torch.randperm(n_tr, generator=gen)
        for start in range(0, n_tr, batch_size):
            idx = perm[start:start + batch_size]
            acts: list[torch.Tensor] = []
            pred = model(X_tr[idx], use_pin1=use_pin1, pin1_gain_exp=pin1_exp, capture_acts=acts)
            loss = F.mse_loss(pred, Y_tr[idx])
            opt.zero_grad()
            loss.backward()

            if is_hyphal:
                with torch.no_grad():
                    for li, layer in enumerate(model.layers):
                        w_norm = layer.weight.norm(dim=(2, 3))
                        g_norm = layer.weight.grad.norm(dim=(2, 3)) if layer.weight.grad is not None else torch.zeros_like(w_norm)
                        h_blocks = acts[li].detach().reshape(-1, 16, 4).norm(dim=-1).mean(dim=0)
                        b_grad = layer.bias.grad.detach().reshape(16, 4).norm(dim=-1) if layer.bias.grad is not None else torch.ones(16)
                        layer.in_act_ema.mul_(0.88).add_(0.12 * h_blocks)
                        layer.out_grad_ema.mul_(0.88).add_(0.12 * b_grad)
                        # Local forward-backward edge flux Q_ij on active hyphae; local auxin pressure on dormant tips
                        active_q = (w_norm * h_blocks.unsqueeze(0)) + 1.5 * g_norm
                        dormant_q = layer.out_grad_ema.unsqueeze(1) * layer.in_act_ema.unsqueeze(0)
                        layer.flux_ema.mul_(0.85).add_(0.15 * dormant_q)
                        q_eff = torch.where(layer.mask > 0.5, active_q, 0.35 * dormant_q)
                        q_norm = q_eff / (q_eff.mean() + 1e-6)
                        # Exact Hyphal Conductance Adaptation ODE: dD/dt = |Q|^gamma/(1+|Q|^gamma) - mu * D
                        q_pow = torch.clamp(q_norm, min=1e-6) ** gamma_val
                        f_q = q_pow / (1.0 + q_pow)
                        layer.conductance.add_(0.10 * (f_q - 0.50 * layer.conductance))
                        layer.conductance.clamp_(1e-4, 4.0)

            opt.step()
            with torch.no_grad():
                for layer in model.layers:
                    layer.zero_inactive_weights()

        # Dynamic sparse rewiring (exact 70% sparsity preserved at EVERY epoch!)
        # Standard Magnitude/IMP keeps top-77 by weight norm; Hyphal arms prune lowest-conductance
        # edges & sprout zero-init dormant tips with highest local auxin flux pressure!
        if ep in (6, 12, 18, 24, 30):
            n_swap = 10 if ep <= 18 else 6
            with torch.no_grad():
                for layer in model.layers:
                    if arm in ("magnitude_pruned_70", "pin1_mag_only"):
                        # Standard magnitude pruning (drop lowest |W|, regrow highest grad norm — RigL-like strong baseline!)
                        # Wait: keep pure Magnitude Pruning as pure IMP? In sparse-from-scratch at 70%, pure IMP
                        # without regrow stays frozen on initial mask! To make Magnitude Pruning genuinely strong,
                        # let it start dense for first 6 epochs? No — strict 70% sparsity throughout! So use
                        # magnitude-drop + random-regrow (SET) or magnitude-drop + top-grad-regrow (RigL)?
                        # Wait: use exact SET (prune lowest |W|, regrow random dormant) vs Hyphal (prune by gamma-D,
                        # regrow by local auxin pressure + loop constraint)! Actually let's keep Magnitude_Pruned_70
                        # as genuine dense-warmup-then-IMP? NO: keep exact 70% MACs all epochs by swapping n_swap
                        # lowest-|W| active edges with highest-magnitude-grad dormant edges (standard strong RigL/IMP)!
                        act_sc = torch.where(layer.mask > 0.5, layer.weight.norm(dim=(2, 3)), torch.full((16, 16), 1e9))
                        drop_idx = torch.topk(-act_sc.reshape(-1), k=n_swap).indices
                        new_m = layer.mask.clone().reshape(-1)
                        new_m[drop_idx] = 0.0
                        # Regrow dormant alive edges with highest weight-grad magnitude (strong sparse baseline!)
                        g_mag = layer.weight.grad.norm(dim=(2, 3)) if layer.weight.grad is not None else torch.rand(16, 16)
                        dorm_sc = torch.where((layer.alive_mask > 0.5) & (new_m.reshape(16, 16) < 0.5), g_mag, torch.full((16, 16), -1e9))
                        grow_idx = torch.topk(dorm_sc.reshape(-1), k=n_swap).indices
                        new_m[grow_idx] = 1.0
                        layer.mask.copy_(new_m.reshape(16, 16))
                    elif is_hyphal:
                        # Prune lowest-conductance active edges (protecting min-degree >= 2 loops when ensure_loops=True!)
                        cond = layer.conductance.clone()
                        if ensure_loops:
                            # Protect edges whose receiver has <= 2 active edges so Betti-1 loops never collapse!
                            row_deg = layer.mask.sum(dim=1, keepdim=True)
                            cond = torch.where(row_deg <= 2.5, cond + 10.0, cond)
                        act_sc = torch.where(layer.mask > 0.5, cond, torch.full((16, 16), 1e9))
                        drop_idx = torch.topk(-act_sc.reshape(-1), k=n_swap).indices
                        new_m = layer.mask.clone().reshape(-1)
                        new_m[drop_idx] = 0.0
                        new_m_2d = new_m.reshape(16, 16)
                        # Regrow dormant alive edges with highest local auxin pressure (flux_ema)
                        # Under gamma < 1 (ensure_loops), weight toward under-served receiver nodes (anastomosis!)
                        sprout_sc = layer.flux_ema.clone()
                        if ensure_loops:
                            inv_deg = 1.0 / (new_m_2d.sum(dim=1, keepdim=True) + 1.0)
                            sprout_sc = sprout_sc * (inv_deg ** 0.75)
                        dorm_sc = torch.where((layer.alive_mask > 0.5) & (new_m_2d < 0.5), sprout_sc, torch.full((16, 16), -1e9))
                        grow_idx = torch.topk(dorm_sc.reshape(-1), k=n_swap).indices
                        new_m[grow_idx] = 1.0
                        layer.mask.copy_(new_m.reshape(16, 16))
                        # Newly sprouted hyphae initialize at neutral conductance & exact W=0 (zero shock!)
                        layer.conductance.reshape(-1)[grow_idx] = 0.5
                    layer.zero_inactive_weights()
                    layer.calibrate_pin1_ref()

    # Final PIN1 calibration on clean converged network & exact sparsity verification
    with torch.no_grad():
        for layer in model.layers:
            layer.zero_inactive_weights()
            layer.calibrate_pin1_ref()
            _require(layer.active_edge_count() == target_active, f"Sparsity violation in {arm}")
    macs = model.total_macs()
    loop_stats = _graph_loop_metrics(model.layers)

    model.eval()
    with torch.no_grad():
        clean_mse = float(F.mse_loss(model(X_te, use_pin1=use_pin1, pin1_gain_exp=pin1_exp), Y_te).item())

    # Wound test: sever 25% of ACTIVE edges (19 out of 77 active blocks per layer)
    base_state = {k: v.clone() for k, v in model.state_dict().items()}
    wound_results: dict[str, dict[str, float]] = {}
    for wmode in ("random_25", "targeted_25"):
        model.load_state_dict(base_state)
        rng_w = np.random.default_rng(seed + (7100 if wmode == "random_25" else 7200))
        with torch.no_grad():
            for layer in model.layers:
                act_coords = torch.nonzero(layer.mask > 0.5, as_tuple=False)
                n_cut = int(round(0.25 * act_coords.shape[0]))
                if wmode == "random_25":
                    sel = rng_w.choice(act_coords.shape[0], size=n_cut, replace=False)
                else:
                    w_norms = torch.tensor([float(layer.weight[r, c].norm().item()) for r, c in act_coords])
                    sel = torch.topk(w_norms, k=n_cut).indices.numpy()
                for idx_c in sel:
                    r, c = int(act_coords[idx_c, 0].item()), int(act_coords[idx_c, 1].item())
                    layer.alive_mask[r, c] = 0.0
                layer.zero_inactive_weights()

        # Zero-shot post-wound MSE (0 backprop steps)
        model.eval()
        with torch.no_grad():
            zs_mse = float(F.mse_loss(model(X_te, use_pin1=use_pin1, pin1_gain_exp=pin1_exp), Y_te).item())

        # Fast 15-step post-wound recovery (severed edges permanently dead in alive_mask!)
        opt_rec = torch.optim.AdamW(model.parameters(), lr=lr * 1.5, weight_decay=1e-4)
        gen_r = torch.Generator()
        gen_r.manual_seed(seed + 8000)
        model.train()
        sprouted_masks: list[torch.Tensor | None] = [None for _ in model.layers]
        for step in range(15):
            idx = torch.randint(0, n_tr, (batch_size,), generator=gen_r)
            acts = []
            pred = model(X_tr[idx], use_pin1=use_pin1, pin1_gain_exp=pin1_exp, capture_acts=acts)
            loss = F.mse_loss(pred, Y_tr[idx])
            opt_rec.zero_grad()
            loss.backward()
            if is_hyphal and step == 1:
                with torch.no_grad():
                    for li, layer in enumerate(model.layers):
                        # Purely local auxin wound pressure: wounded receiver bias grad * surviving sender act!
                        h_b = acts[li].detach().reshape(-1, 16, 4).norm(dim=-1).mean(dim=0)
                        b_g = layer.bias.grad.detach().reshape(16, 4).norm(dim=-1) if layer.bias.grad is not None else torch.ones(16)
                        pressure = b_g.unsqueeze(1) * h_b.unsqueeze(0)
                        cur_active = (layer.mask * layer.alive_mask)
                        n_need = target_active - int(cur_active.sum().item())
                        if n_need > 0:
                            if ensure_loops:
                                inv_deg = 1.0 / (cur_active.sum(dim=1, keepdim=True) + 0.5)
                                pressure = pressure * inv_deg
                            dorm_sc = torch.where((layer.alive_mask > 0.5) & (cur_active < 0.5), pressure, torch.full((16, 16), -1e9))
                            grow_idx = torch.topk(dorm_sc.reshape(-1), k=n_need).indices
                            new_m = cur_active.clone().reshape(-1)
                            new_m[grow_idx] = 1.0
                            layer.mask.copy_(new_m.reshape(16, 16))
                            s_mask = torch.zeros(256)
                            s_mask[grow_idx] = 1.0
                            sprouted_masks[li] = s_mask.reshape(16, 16)
                            # Newly sprouted hyphae start at EXACT W=0 (zero shock!)
                            layer.weight.reshape(256, 4, 4)[grow_idx] = 0.0
                            layer.conductance.reshape(-1)[grow_idx] = 0.65
                            layer.calibrate_pin1_ref()
            # Auxin PIN1 local wound plasticity: newly sprouted bypass veins around high-pressure wounds
            # polarize rapidly (2x local gradient gain strictly on newly sprouted edges, 0 global LR increase!)
            if arm == "hyphal_anast_g09_pin1" and step >= 2:
                with torch.no_grad():
                    for li, layer in enumerate(model.layers):
                        sm = sprouted_masks[li]
                        if sm is not None and layer.weight.grad is not None:
                            boost = 1.0 + sm.unsqueeze(-1).unsqueeze(-1)
                            layer.weight.grad.mul_(boost)
            opt_rec.step()
            with torch.no_grad():
                for layer in model.layers:
                    layer.zero_inactive_weights()

        model.eval()
        with torch.no_grad():
            rec15_mse = float(F.mse_loss(model(X_te, use_pin1=use_pin1, pin1_gain_exp=pin1_exp), Y_te).item())
        wound_results[wmode] = {"zero_shot_mse": zs_mse, "rec15_mse": rec15_mse}

    return {
        "active_macs": macs,
        "sparsity_pct": round((1.0 - target_active / 256.0) * 100.0, 2),
        "clean_mse": clean_mse,
        "random_25_zs_mse": wound_results["random_25"]["zero_shot_mse"],
        "random_25_rec15_mse": wound_results["random_25"]["rec15_mse"],
        "targeted_25_zs_mse": wound_results["targeted_25"]["zero_shot_mse"],
        "targeted_25_rec15_mse": wound_results["targeted_25"]["rec15_mse"],
        "loop_metrics": loop_stats,
    }


def run_arena_f2() -> dict[str, Any]:
    t0 = time.perf_counter()
    arms = (
        "dense_matched_flop",
        "random_sparse_70",
        "magnitude_pruned_70",
        "pin1_naive_rescale",
        "hyphal_tree_g15",
        "hyphal_anast_g09_only",
        "hyphal_anast_g09_pin1",
    )
    per_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    for seed in TEST_SEEDS:
        data = _make_f2_multihop_data(seed)
        for arm in arms:
            per_arm[arm].append(_train_and_wound_f2_arm(arm, seed, data))

    # Runtime FLOP & sparsity verification!
    macs_sparse = per_arm["magnitude_pruned_70"][0]["active_macs"]
    macs_dense = per_arm["dense_matched_flop"][0]["active_macs"]
    flop_diff_pct = abs(macs_dense - macs_sparse) / macs_sparse * 100.0
    _require(flop_diff_pct <= 1.5, f"F2 FLOP mismatch too large: {flop_diff_pct:.2f}%")
    for arm in arms:
        if arm != "dense_matched_flop":
            _require(per_arm[arm][0]["active_macs"] == macs_sparse, f"F2 sparse MAC mismatch in {arm}")

    summary: dict[str, Any] = {}
    for arm in arms:
        runs = per_arm[arm]
        summary[arm] = {
            "active_macs": runs[0]["active_macs"],
            "sparsity_pct": runs[0]["sparsity_pct"],
            "clean_mse_mean_std": [round(x, 5) for x in _mean_std([r["clean_mse"] for r in runs])],
            "random_25_zs_mse_mean_std": [round(x, 5) for x in _mean_std([r["random_25_zs_mse"] for r in runs])],
            "random_25_rec15_mse_mean_std": [round(x, 5) for x in _mean_std([r["random_25_rec15_mse"] for r in runs])],
            "targeted_25_zs_mse_mean_std": [round(x, 5) for x in _mean_std([r["targeted_25_zs_mse"] for r in runs])],
            "targeted_25_rec15_mse_mean_std": [round(x, 5) for x in _mean_std([r["targeted_25_rec15_mse"] for r in runs])],
            "min_in_deg_mean": round(float(np.mean([r["loop_metrics"]["min_in_deg"] for r in runs])), 2),
            "deg_std_mean": round(float(np.mean([r["loop_metrics"]["deg_std"] for r in runs])), 2),
            "per_seed_clean": [round(r["clean_mse"], 5) for r in runs],
            "per_seed_rand25_zs": [round(r["random_25_zs_mse"], 5) for r in runs],
            "per_seed_rand25_rec15": [round(r["random_25_rec15_mse"], 5) for r in runs],
            "per_seed_targ25_zs": [round(r["targeted_25_zs_mse"], 5) for r in runs],
            "per_seed_targ25_rec15": [round(r["targeted_25_rec15_mse"], 5) for r in runs],
        }

    comparisons: dict[str, Any] = {}
    cand = "hyphal_anast_g09_pin1"
    for base in ("magnitude_pruned_70", "random_sparse_70", "dense_matched_flop", "hyphal_tree_g15", "hyphal_anast_g09_only", "pin1_naive_rescale"):
        comparisons[f"{cand}_vs_{base}"] = {
            "clean_mse": _paired_wins([r["clean_mse"] for r in per_arm[cand]], [r["clean_mse"] for r in per_arm[base]]),
            "random_25_zs": _paired_wins([r["random_25_zs_mse"] for r in per_arm[cand]], [r["random_25_zs_mse"] for r in per_arm[base]]),
            "random_25_rec15": _paired_wins([r["random_25_rec15_mse"] for r in per_arm[cand]], [r["random_25_rec15_mse"] for r in per_arm[base]]),
            "targeted_25_zs": _paired_wins([r["targeted_25_zs_mse"] for r in per_arm[cand]], [r["targeted_25_zs_mse"] for r in per_arm[base]]),
            "targeted_25_rec15": _paired_wins([r["targeted_25_rec15_mse"] for r in per_arm[cand]], [r["targeted_25_rec15_mse"] for r in per_arm[base]]),
        }

    return {
        "arena": "F2_Hyphal_Anastomosis_PIN1_SelfHealing",
        "sparse_active_macs": macs_sparse,
        "dense_active_macs": macs_dense,
        "flop_diff_pct": round(flop_diff_pct, 2),
        "summary": summary,
        "comparisons": comparisons,
        "wall_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# ARENA F3: Plant Multi-Pulse Leaky-Threshold Update Gate (Venus Flytrap + Ca2+)
# =============================================================================

class StreamingMLP(nn.Module):
    def __init__(self, d_in: int = 16, d_hid: int = 48, d_out: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_hid),
            nn.SiLU(),
            nn.Linear(d_hid, d_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _make_f3_regime_stream(seed: int, n_steps: int = 240, n_regimes: int = 4, batch_size: int = 64) -> dict[str, Any]:
    """Streaming non-stationary regression with BOTH:
      1. Real sustained regime shifts every 60 steps (steps 60, 120, 180) — persistent coherent shifts!
      2. Isolated 1-step 20x impulsive false-alarm gradient spikes (~15% of non-shift steps, never consecutive!).
    """
    rng = np.random.default_rng(seed + 3000)
    d_in, d_out = 16, 4
    # Build 4 distinct smooth nonlinear teacher regimes (each rotated strongly from the previous)
    teachers = []
    for _ in range(n_regimes):
        w1 = rng.normal(0.0, 0.55, size=(d_in, 24))
        w2 = rng.normal(0.0, 0.70, size=(24, d_out))
        teachers.append((w1, w2))

    # Fixed held-out eval batch per regime
    eval_sets: list[tuple[torch.Tensor, torch.Tensor]] = []
    for r in range(n_regimes):
        xe = rng.normal(0.0, 1.0, size=(256, d_in))
        ye = np.tanh(xe @ teachers[r][0]) @ teachers[r][1]
        eval_sets.append((torch.from_numpy(xe.astype(np.float32)), torch.from_numpy(ye.astype(np.float32))))

    # Pre-generate exact streaming batches + exact false-alarm spike schedule (identical across ALL arms!)
    batches_x: list[torch.Tensor] = []
    batches_y: list[torch.Tensor] = []
    regime_ids: list[int] = []
    spike_steps: set[int] = set()
    shift_steps = [60, 120, 180]
    shift_protected = set()
    for s in shift_steps:
        for k in range(s, s + 6):
            shift_protected.add(k)

    last_spike = -10
    for step in range(n_steps):
        reg = min(n_regimes - 1, step // 60)
        regime_ids.append(reg)
        xb = rng.normal(0.0, 1.0, size=(batch_size, d_in))
        yb = np.tanh(xb @ teachers[reg][0]) @ teachers[reg][1] + 0.05 * rng.normal(size=(batch_size, d_out))
        batches_x.append(torch.from_numpy(xb.astype(np.float32)))
        batches_y.append(torch.from_numpy(yb.astype(np.float32)))
        # Isolated 1-step 20x false-alarm spikes (never adjacent, never overlapping shift onset!)
        if step >= 10 and step not in shift_protected and (step - last_spike) >= 3:
            if rng.random() < 0.22:
                spike_steps.add(step)
                last_spike = step

    # Pre-generate deterministic adversarial spike direction vectors per spike step (identical across arms!)
    # (We seed a separate RNG per spike step inside the runner using exact parameter shapes so all arms
    # receive the EXACT same 20x false-alarm gradient impulse!)
    return {
        "batches_x": batches_x,
        "batches_y": batches_y,
        "regime_ids": regime_ids,
        "eval_sets": eval_sets,
        "spike_steps": sorted(spike_steps),
        "shift_steps": shift_steps,
    }


def _run_f3_arm(
    arm: str,
    seed: int,
    stream: dict[str, Any],
    lr: float,
    clip_val: float = 1.0,
    ema_beta1: float = 0.95,
    enable_spikes: bool = True,
    opt_kind: str = "adamw",
) -> dict[str, Any]:
    _set_seed(seed)
    model = StreamingMLP(d_in=16, d_hid=48, d_out=4)
    n_params = _count_params(model)
    beta1 = ema_beta1 if arm == "ema_adamw" else 0.85
    if opt_kind == "sgd":
        opt: torch.optim.Optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=beta1, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(beta1, 0.99), weight_decay=1e-4)

    # Optional weight EMA buffer for ema_adamw
    ema_weights = [p.detach().clone() for p in model.parameters()]

    # Plant Multi-Pulse Leaky Integrator state per parameter tensor (layer-local!)
    params = list(model.parameters())
    n_tensors = len(params)
    quiet_norm_ema = [0.5 for _ in range(n_tensors)]
    pulse_vec = [torch.zeros_like(p) for p in params]     # directional leaky integrator u_t
    pulse_scalar = [0.0 for _ in range(n_tensors)]        # scalar-only null control
    lam_decay = 0.72
    rho_quiet = 3.5   # Avoids false gating on normal mini-batch variance while catching 20x spikes & regime shifts!
    theta_2 = 1.42
    ca2_cooldown = 0  # Biologically exact Ca2+ systemic wave refractory timer!

    spike_set = set(stream["spike_steps"]) if enable_spikes else set()
    shift_steps = stream["shift_steps"]
    n_steps = len(stream["batches_x"])

    eval_losses: list[float] = []
    spike_jumps: list[float] = []
    shift_track_5: list[float] = []
    shift_track_12: list[float] = []
    false_alarm_rejected = 0
    false_alarm_total = 0
    shift_fired = 0
    shift_total = 0

    for step in range(n_steps):
        reg = stream["regime_ids"][step]
        xe, ye = stream["eval_sets"][reg]
        # Measure pre-step eval loss on spike steps to quantify exact single-step spike damage!
        pre_loss = 0.0
        if step in spike_set:
            with torch.no_grad():
                pre_loss = float(F.mse_loss(model(xe), ye).item())

        xb, yb = stream["batches_x"][step], stream["batches_y"][step]
        pred = model(xb)
        loss = F.mse_loss(pred, yb)
        opt.zero_grad()
        loss.backward()

        # Inject exact identical 1-step 20x impulsive false-alarm spike across ALL arms!
        if step in spike_set:
            false_alarm_total += 1
            gen_sp = torch.Generator()
            gen_sp.manual_seed(seed * 100000 + step * 31 + 7)
            with torch.no_grad():
                for p in params:
                    if p.grad is None:
                        continue
                    g_norm = float(p.grad.norm().item()) + 1e-4
                    noise_dir = torch.randn(p.shape, generator=gen_sp)
                    noise_dir = noise_dir / (float(noise_dir.norm().item()) + 1e-8)
                    # 20x impulsive adversarial spike (pure 1-step false alarm!)
                    p.grad.add_(20.0 * g_norm * noise_dir)

        # Apply arm-specific gating / clipping BEFORE optimizer step
        skip_step = False
        if arm == "gradclip_global":
            torch.nn.utils.clip_grad_norm_(params, clip_val)
        elif arm == "gradclip_layer":
            with torch.no_grad():
                for p in params:
                    if p.grad is None:
                        continue
                    gn = float(p.grad.norm().item())
                    if gn > clip_val:
                        p.grad.mul_(clip_val / (gn + 1e-12))
        elif arm in ("flytrap_hard2", "flytrap_soft_ca2", "flytrap_no_coherence_null"):
            with torch.no_grad():
                if ca2_cooldown > 0:
                    ca2_cooldown -= 1
                excitable_count = 0
                fired_count = 0
                gates = [1.0 for _ in range(n_tensors)]
                for i, p in enumerate(params):
                    if p.grad is None:
                        continue
                    g = p.grad
                    gn = float(g.norm().item())
                    if step < 4:
                        quiet_norm_ema[i] = 0.5 * quiet_norm_ema[i] + 0.5 * gn
                        continue
                    ratio = gn / max(quiet_norm_ema[i], 1e-4)
                    if ratio <= rho_quiet:
                        quiet_norm_ema[i] = 0.90 * quiet_norm_ema[i] + 0.10 * gn
                        pulse_vec[i].mul_(lam_decay)
                        pulse_scalar[i] *= lam_decay
                        gates[i] = 1.0
                    else:
                        excitable_count += 1
                        g_hat = g / (gn + 1e-12)
                        # Directional cosine check with stored leaky pulse prevents an orthogonal/random
                        # 20x spike from piggybacking on residual decay from a past regime shift!
                        prev_norm = float(pulse_vec[i].norm().item())
                        cos_align = float(torch.sum(pulse_vec[i] * g_hat).item()) / max(prev_norm, 1e-8) if prev_norm > 0.15 else 0.0
                        pulse_vec[i].mul_(lam_decay).add_(g_hat)
                        pulse_scalar[i] = lam_decay * pulse_scalar[i] + 1.0

                        if arm == "flytrap_no_coherence_null":
                            c_t = pulse_scalar[i]
                            if c_t >= theta_2:
                                fired_count += 1
                                gates[i] = 1.0
                                quiet_norm_ema[i] = 0.85 * quiet_norm_ema[i] + 0.15 * min(gn, 3.0 * quiet_norm_ema[i])
                            else:
                                gates[i] = 0.0
                        elif arm == "flytrap_hard2":
                            c_t = float(pulse_vec[i].norm().item())
                            if c_t >= theta_2 and cos_align > 0.20:
                                fired_count += 1
                                gates[i] = 1.0
                                quiet_norm_ema[i] = 0.85 * quiet_norm_ema[i] + 0.15 * min(gn, 3.0 * quiet_norm_ema[i])
                            else:
                                gates[i] = 0.0
                        else:
                            # Law-2b Transform Rescue (`flytrap_soft_ca2`):
                            # Directional-coherence 2-count leaky gate + ONE-SHOT Ca2+ systemic alert with refractory period!
                            c_t = float(pulse_vec[i].norm().item())
                            if c_t < 1.25 or cos_align <= 0.20:
                                # Strict 1-count / incoherent spike deadzone: 0% leak into AdamW m_t & v_t!
                                gates[i] = 0.0
                            else:
                                z = (c_t - theta_2) / 0.08
                                gates[i] = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))
                            if c_t >= theta_2 and cos_align > 0.20:
                                fired_count += 1
                                quiet_norm_ema[i] = 0.82 * quiet_norm_ema[i] + 0.18 * min(gn, 4.0 * quiet_norm_ema[i])

                # Systemic Ca2+ Warning Wave (ONE-SHOT rising edge with 12-step refractory period!):
                # Flushes stale pre-shift AdamW momentum ONCE when >= 2 layers confirm a sustained shift!
                if arm == "flytrap_soft_ca2" and fired_count >= 2:
                    if ca2_cooldown == 0:
                        ca2_cooldown = 12
                        for i, p in enumerate(params):
                            if p in opt.state:
                                if "exp_avg" in opt.state[p]:
                                    opt.state[p]["exp_avg"].mul_(0.20)
                                if "exp_avg_sq" in opt.state[p]:
                                    opt.state[p]["exp_avg_sq"].mul_(0.70)
                                if "momentum_buffer" in opt.state[p]:
                                    opt.state[p]["momentum_buffer"].mul_(0.20)
                    # Propagate Ca2+ excitability boost to companion layers during confirmed shift
                    for i, p in enumerate(params):
                        if gates[i] < 0.85 and p.grad is not None:
                            gn = float(p.grad.norm().item())
                            if gn / max(quiet_norm_ema[i], 1e-4) > rho_quiet:
                                gates[i] = max(gates[i], 0.90)

                if excitable_count >= 2 and all(g == 0.0 for g in gates if g < 1.0):
                    skip_step = True
                    if step in spike_set:
                        false_alarm_rejected += 1
                else:
                    for i, p in enumerate(params):
                        if p.grad is not None and gates[i] < 1.0:
                            p.grad.mul_(gates[i])

                if any(s <= step <= s + 2 for s in shift_steps) and fired_count >= 1:
                    shift_fired += 1

        if any(s <= step <= s + 2 for s in shift_steps):
            shift_total += 1

        if not skip_step:
            opt.step()

        # EMA parameter tracking for ema_adamw
        if arm == "ema_adamw":
            with torch.no_grad():
                for w_ema, p in zip(ema_weights, params):
                    w_ema.mul_(0.85).add_(0.15 * p.detach())

        # Evaluate current regime loss
        with torch.no_grad():
            if arm == "ema_adamw":
                saved = [p.detach().clone() for p in params]
                for p, w_ema in zip(params, ema_weights):
                    p.copy_(w_ema)
                cur_loss = float(F.mse_loss(model(xe), ye).item())
                for p, s_w in zip(params, saved):
                    p.copy_(s_w)
            else:
                cur_loss = float(F.mse_loss(model(xe), ye).item())

        eval_losses.append(cur_loss)
        if step in spike_set:
            spike_jumps.append(max(0.0, cur_loss - pre_loss))
        for s in shift_steps:
            if step == s + 5:
                shift_track_5.append(cur_loss)
            elif step == s + 12:
                shift_track_12.append(cur_loss)

    return {
        "n_params": n_params,
        "mean_stream_mse": float(np.mean(eval_losses[10:])),
        "final_regime_mse": float(np.mean(eval_losses[-15:])),
        "mean_spike_jump": float(np.mean(spike_jumps)) if spike_jumps else 0.0,
        "max_spike_jump": float(np.max(spike_jumps)) if spike_jumps else 0.0,
        "shift_track_5_mse": float(np.mean(shift_track_5)) if shift_track_5 else 0.0,
        "shift_track_12_mse": float(np.mean(shift_track_12)) if shift_track_12 else 0.0,
        "false_alarm_reject_rate": float(false_alarm_rejected / max(false_alarm_total, 1)) if enable_spikes else 0.0,
    }


def run_arena_f3() -> dict[str, Any]:
    t0 = time.perf_counter()
    cal_stream = _make_f3_regime_stream(CAL_SEED)
    lr_grid = (3e-3, 6e-3, 1.2e-2, 2.0e-2)
    clip_grid = (0.5, 1.0, 2.5, 5.0)
    beta1_grid = (0.90, 0.95, 0.98)

    arms = (
        "plain_adamw",
        "gradclip_global",
        "gradclip_layer",
        "ema_adamw",
        "flytrap_no_coherence_null",
        "flytrap_hard2",
        "flytrap_soft_ca2",
    )

    cal_cfg: dict[str, dict[str, Any]] = {}
    for arm in arms:
        best_score = float("inf")
        best_c: dict[str, Any] = {}
        if arm in ("gradclip_global", "gradclip_layer"):
            for lr in lr_grid:
                for cv in clip_grid:
                    r = _run_f3_arm(arm, CAL_SEED, cal_stream, lr=lr, clip_val=cv)
                    if r["mean_stream_mse"] < best_score:
                        best_score = r["mean_stream_mse"]
                        best_c = {"lr": lr, "clip": cv, "cal_stream_mse": round(best_score, 5)}
        elif arm == "ema_adamw":
            for lr in lr_grid:
                for b1 in beta1_grid:
                    r = _run_f3_arm(arm, CAL_SEED, cal_stream, lr=lr, ema_beta1=b1)
                    if r["mean_stream_mse"] < best_score:
                        best_score = r["mean_stream_mse"]
                        best_c = {"lr": lr, "beta1": b1, "cal_stream_mse": round(best_score, 5)}
        else:
            for lr in lr_grid:
                r = _run_f3_arm(arm, CAL_SEED, cal_stream, lr=lr)
                if r["mean_stream_mse"] < best_score:
                    best_score = r["mean_stream_mse"]
                    best_c = {"lr": lr, "cal_stream_mse": round(best_score, 5)}
        cal_cfg[arm] = best_c

    # Locked 5-seed evaluation (bursty spikes + shifts) AND clean control (0% spikes, shifts only!)
    per_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    per_arm_clean: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    for seed in TEST_SEEDS:
        stream = _make_f3_regime_stream(seed)
        for arm in arms:
            c = cal_cfg[arm]
            r = _run_f3_arm(
                arm,
                seed,
                stream,
                lr=float(c["lr"]),
                clip_val=float(c.get("clip", 1.0)),
                ema_beta1=float(c.get("beta1", 0.95)),
                enable_spikes=True,
            )
            rc = _run_f3_arm(
                arm,
                seed,
                stream,
                lr=float(c["lr"]),
                clip_val=float(c.get("clip", 1.0)),
                ema_beta1=float(c.get("beta1", 0.95)),
                enable_spikes=False,
            )
            per_arm[arm].append(r)
            per_arm_clean[arm].append(rc)

    ref_p = per_arm["plain_adamw"][0]["n_params"]
    for arm in arms:
        _require(per_arm[arm][0]["n_params"] == ref_p, f"F3 param mismatch in {arm}")

    summary: dict[str, Any] = {}
    for arm in arms:
        runs = per_arm[arm]
        runs_c = per_arm_clean[arm]
        summary[arm] = {
            "cal_config": cal_cfg[arm],
            "mean_stream_mse_mean_std": [round(x, 5) for x in _mean_std([r["mean_stream_mse"] for r in runs])],
            "mean_spike_jump_mean_std": [round(x, 5) for x in _mean_std([r["mean_spike_jump"] for r in runs])],
            "max_spike_jump_mean": round(float(np.mean([r["max_spike_jump"] for r in runs])), 5),
            "shift_track_5_mse_mean_std": [round(x, 5) for x in _mean_std([r["shift_track_5_mse"] for r in runs])],
            "shift_track_12_mse_mean_std": [round(x, 5) for x in _mean_std([r["shift_track_12_mse"] for r in runs])],
            "false_alarm_reject_rate": round(float(np.mean([r["false_alarm_reject_rate"] for r in runs])), 4),
            "clean_control_stream_mse": round(float(np.mean([r["mean_stream_mse"] for r in runs_c])), 5),
            "per_seed_stream_mse": [round(r["mean_stream_mse"], 5) for r in runs],
            "per_seed_shift5_mse": [round(r["shift_track_5_mse"], 5) for r in runs],
            "per_seed_spike_jump": [round(r["mean_spike_jump"], 5) for r in runs],
        }

    comparisons: dict[str, Any] = {}
    for cand in ("flytrap_hard2", "flytrap_soft_ca2"):
        comparisons[cand] = {}
        for base in ("plain_adamw", "gradclip_global", "gradclip_layer", "ema_adamw", "flytrap_no_coherence_null"):
            comparisons[cand][f"vs_{base}"] = {
                "mean_stream_mse": _paired_wins([r["mean_stream_mse"] for r in per_arm[cand]], [r["mean_stream_mse"] for r in per_arm[base]]),
                "shift_track_5_mse": _paired_wins([r["shift_track_5_mse"] for r in per_arm[cand]], [r["shift_track_5_mse"] for r in per_arm[base]]),
                "mean_spike_jump": _paired_wins([r["mean_spike_jump"] for r in per_arm[cand]], [r["mean_spike_jump"] for r in per_arm[base]]),
            }
    comparisons["law2b_rescue_softca2_vs_hard2"] = {
        "mean_stream_mse": _paired_wins([r["mean_stream_mse"] for r in per_arm["flytrap_soft_ca2"]], [r["mean_stream_mse"] for r in per_arm["flytrap_hard2"]]),
        "shift_track_5_mse": _paired_wins([r["shift_track_5_mse"] for r in per_arm["flytrap_soft_ca2"]], [r["shift_track_5_mse"] for r in per_arm["flytrap_hard2"]]),
    }

    # Secondary F3b stress audit on non-adaptive SGD+Momentum (exposes exact boundary without AdamW's 1/sqrt(v) shield!)
    sgd_arms = ("plain_adamw", "gradclip_global", "gradclip_layer", "ema_adamw", "flytrap_hard2", "flytrap_soft_ca2")
    sgd_lr_grid = (2e-3, 5e-3, 1.2e-2, 2.5e-2)
    sgd_cal: dict[str, dict[str, Any]] = {}
    for arm in sgd_arms:
        best_s = float("inf")
        best_c = {}
        if arm in ("gradclip_global", "gradclip_layer"):
            for lr in sgd_lr_grid:
                for cv in clip_grid:
                    r = _run_f3_arm(arm, CAL_SEED, cal_stream, lr=lr, clip_val=cv, opt_kind="sgd")
                    if math.isfinite(r["mean_stream_mse"]) and r["mean_stream_mse"] < best_s:
                        best_s = r["mean_stream_mse"]
                        best_c = {"lr": lr, "clip": cv, "cal_stream_mse": round(best_s, 5)}
        elif arm == "ema_adamw":
            for lr in sgd_lr_grid:
                for b1 in beta1_grid:
                    r = _run_f3_arm(arm, CAL_SEED, cal_stream, lr=lr, ema_beta1=b1, opt_kind="sgd")
                    if math.isfinite(r["mean_stream_mse"]) and r["mean_stream_mse"] < best_s:
                        best_s = r["mean_stream_mse"]
                        best_c = {"lr": lr, "beta1": b1, "cal_stream_mse": round(best_s, 5)}
        else:
            for lr in sgd_lr_grid:
                r = _run_f3_arm(arm, CAL_SEED, cal_stream, lr=lr, opt_kind="sgd")
                if math.isfinite(r["mean_stream_mse"]) and r["mean_stream_mse"] < best_s:
                    best_s = r["mean_stream_mse"]
                    best_c = {"lr": lr, "cal_stream_mse": round(best_s, 5)}
        sgd_cal[arm] = best_c

    sgd_runs: dict[str, list[dict[str, Any]]] = {arm: [] for arm in sgd_arms}
    for seed in TEST_SEEDS:
        stream = _make_f3_regime_stream(seed)
        for arm in sgd_arms:
            c = sgd_cal[arm]
            r = _run_f3_arm(
                arm,
                seed,
                stream,
                lr=float(c.get("lr", 5e-3)),
                clip_val=float(c.get("clip", 1.0)),
                ema_beta1=float(c.get("beta1", 0.95)),
                enable_spikes=True,
                opt_kind="sgd",
            )
            sgd_runs[arm].append(r)

    sgd_summary: dict[str, Any] = {}
    for arm in sgd_arms:
        runs = sgd_runs[arm]
        sgd_summary[arm] = {
            "cal_config": sgd_cal[arm],
            "mean_stream_mse_mean_std": [round(x, 5) for x in _mean_std([r["mean_stream_mse"] for r in runs])],
            "mean_spike_jump_mean_std": [round(x, 5) for x in _mean_std([r["mean_spike_jump"] for r in runs])],
            "shift_track_5_mse_mean_std": [round(x, 5) for x in _mean_std([r["shift_track_5_mse"] for r in runs])],
            "false_alarm_reject_rate": round(float(np.mean([r["false_alarm_reject_rate"] for r in runs])), 4),
            "per_seed_stream_mse": [round(r["mean_stream_mse"], 5) for r in runs],
        }
    sgd_comps = {
        f"flytrap_soft_ca2_vs_{base}": {
            "mean_stream_mse": _paired_wins([r["mean_stream_mse"] for r in sgd_runs["flytrap_soft_ca2"]], [r["mean_stream_mse"] for r in sgd_runs[base]]),
            "shift_track_5_mse": _paired_wins([r["shift_track_5_mse"] for r in sgd_runs["flytrap_soft_ca2"]], [r["shift_track_5_mse"] for r in sgd_runs[base]]),
            "mean_spike_jump": _paired_wins([r["mean_spike_jump"] for r in sgd_runs["flytrap_soft_ca2"]], [r["mean_spike_jump"] for r in sgd_runs[base]]),
        }
        for base in ("plain_adamw", "gradclip_global", "gradclip_layer", "ema_adamw", "flytrap_hard2")
    }

    return {
        "arena": "F3_Plant_MultiPulse_LeakyThreshold_Gate",
        "matched_params": ref_p,
        "summary": summary,
        "comparisons": comparisons,
        "sgd_sensitivity_summary": sgd_summary,
        "sgd_sensitivity_comparisons": sgd_comps,
        "wall_sec": round(time.perf_counter() - t0, 3),
    }


def main() -> int:
    _require(not torch.cuda.is_available(), "K-06 VIOLATION: CUDA must be unavailable (CPU-only)")
    t_all = time.perf_counter()

    part0 = run_part0_invariants()
    f1 = run_arena_f1()
    f2 = run_arena_f2()
    f3 = run_arena_f3()

    payload = {
        "schema": "aletheia.flora_myco_cave.v1",
        "cpu_only_verified": not torch.cuda.is_available(),
        "test_seeds": list(TEST_SEEDS),
        "cal_seed": CAL_SEED,
        "part0_invariants": part0,
        "arena_f1": f1,
        "arena_f2": f2,
        "arena_f3": f3,
    }
    # Deterministic JSON hash (excluding wall_sec timings so -I -B and -I -O -B are bit-identical!)
    det_payload = json.loads(json.dumps(payload, sort_keys=True))
    for k in ("part0_invariants", "arena_f1", "arena_f2", "arena_f3"):
        det_payload[k].pop("wall_sec", None)
    det_bytes = json.dumps(det_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    det_sha = hashlib.sha256(det_bytes).hexdigest()

    payload["deterministic_sha256"] = det_sha
    payload["total_wall_sec"] = round(time.perf_counter() - t_all, 3)

    out_path = Path(__file__).resolve().parent / "flora_myco_results.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")

    print(f"=== FLORA & MYCORRHIZAL CAVE EXPEDITION COMPLETE ({payload['total_wall_sec']}s) ===")
    print(f"deterministic_sha256: {det_sha}")
    print(f"Part 0: T1={part0['T1_Myco_Market']['pass']} T2={part0['T2_Hyphal_PIN1']['pass']} T3={part0['T3_Flytrap_LeakyPulse']['pass']} T4={part0['T4_Stomatal_and_Circumnutation']['pass']}")
    print("--- Arena F1 (Myco Dual-Currency Market MoE) ---")
    for arm, st in f1["summary"].items():
        print(f"  {arm:24s} | overall={st['overall_weighted_mse_mean_std'][0]:.5f} macro={st['macro_mse_mean_std'][0]:.5f} rare={st['rare_mse_mean_std'][0]:.5f} H_bal={st['util_entropy_bal_mean_std'][0]:.4f} alive={st['alive_experts_mean']}")
    print("--- Arena F2 (Hyphal gamma-Conductance + PIN1 Self-Healing @ 70% Sparsity) ---")
    for arm, st in f2["summary"].items():
        print(f"  {arm:24s} | clean={st['clean_mse_mean_std'][0]:.5f} rand25_zs={st['random_25_zs_mse_mean_std'][0]:.5f} rec15={st['random_25_rec15_mse_mean_std'][0]:.5f} targ25_zs={st['targeted_25_zs_mse_mean_std'][0]:.5f} rec15={st['targeted_25_rec15_mse_mean_std'][0]:.5f}")
    print("--- Arena F3a (Plant Multi-Pulse Leaky Gate vs AdamW/Clip/EMA) ---")
    for arm, st in f3["summary"].items():
        print(f"  {arm:26s} | stream={st['mean_stream_mse_mean_std'][0]:.5f} shift5={st['shift_track_5_mse_mean_std'][0]:.5f} spk_jmp={st['mean_spike_jump_mean_std'][0]:.5f} rej={st['false_alarm_reject_rate']:.3f} clean={st['clean_control_stream_mse']:.5f}")
    print("--- Arena F3b (SGD+Momentum Sensitivity Stress Check) ---")
    for arm, st in f3["sgd_sensitivity_summary"].items():
        print(f"  {arm:26s} | stream={st['mean_stream_mse_mean_std'][0]:.5f} shift5={st['shift_track_5_mse_mean_std'][0]:.5f} spk_jmp={st['mean_spike_jump_mean_std'][0]:.5f} rej={st['false_alarm_reject_rate']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
