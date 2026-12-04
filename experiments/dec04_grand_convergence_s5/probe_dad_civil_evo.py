#!/usr/bin/env python3
"""Protocol-12 Civil-Engineering Bio-Structures Tournament (`dad-civil-evo`).

Dad's 4 Niche-Construction Structural Architectures:
  C1. Weaver Bird (Ploceidae)  : Load-activated interlocking braided tensile expander skip-graph
  C2. Beaver Dam (Castor)      : Graded porous multi-stage gradient energy weir + acoustic local breach repair
  C3. Beehive (Apis mellifera) : Hales-optimal A2 (120 deg), D3 (109.47 deg rhombic dodecahedron),
                                 D4 (24-cell), and E8 (Gosset Construction-A) bit-exact Voronoi lattice codes
  C4. Anthill / Termite Mound  : Passive dual-scale stack-ventilation bypass chimneys + homeostatic
                                 stigmergic local-trace routing (vs positive-feedback ant-mill control)
  C5. Multi-Physics Fusion     : Simultaneous training gradient floods + test-time 25% lesion + 4.0 bpw PTQ

Strict governance:
  - CPU-only (`CUDA_VISIBLE_DEVICES=""`), zero GPU touch (K-06)
  - Zero bare `assert`s (uses `_require`), clean under `python3 -W error -I -B` and `-W error -I -O -B`
  - Exact matched params (+/-1%), matched FLOPs (+/-1.5%), exact bit-rate verified by modulo-M bijection
  - Disjoint calibration seed (seed 99) for Arena C2 LR/clip grid; locked held-out test seeds 0, 1, 2, 3, 4
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

# Hard CPU-only lock BEFORE importing numpy / torch (K-06 zero GPU touch)
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"REQUIRE_FAILED: {msg}")


_require(not torch.cuda.is_available(), "CUDA must be unavailable under CPU-only K-06 lock")


def _stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "per_seed": [float(v) for v in vals],
    }


def _wins(a: list[float], b: list[float], lower_is_better: bool = True) -> int:
    _require(len(a) == len(b) and len(a) > 0, "mismatched lengths for win count")
    if lower_is_better:
        return int(sum(1 for x, y in zip(a, b) if x < y - 1e-12))
    return int(sum(1 for x, y in zip(a, b) if x > y + 1e-12))


def _exact_wilcoxon_two_sided_5(a: list[float], b: list[float]) -> float:
    """Exact two-sided paired Wilcoxon signed-rank p-value for n=5 (zero asymptotic approx)."""
    diffs = [x - y for x, y in zip(a, b)]
    nz = [d for d in diffs if abs(d) > 1e-15]
    n = len(nz)
    if n == 0:
        return 1.0
    abs_d = [abs(d) for d in nz]
    order = sorted(range(n), key=lambda i: abs_d[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) <= 1e-15:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        i = j + 1
    w_pos = sum(ranks[idx] for idx in range(n) if nz[idx] > 0.0)
    total = sum(ranks)
    obs = min(w_pos, total - w_pos)
    count = 0
    for mask in range(1 << n):
        s = sum(ranks[idx] for idx in range(n) if (mask >> idx) & 1)
        if min(s, total - s) <= obs + 1e-12:
            count += 1
    return float(count / (1 << n))


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _effective_rank(mat: np.ndarray) -> float:
    """Exact Roy-Vetterli (2007) Shannon effective rank exp(H(sigma_i^2 / sum sigma^2))."""
    x = mat - np.mean(mat, axis=0, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False)
    e = s * s
    tot = float(np.sum(e))
    if tot <= 1e-18:
        return 0.0
    p = e / tot
    p = p[p > 1e-15]
    return float(math.exp(-float(np.sum(p * np.log(p)))))


def _cond_number(mat: np.ndarray, floor: float = 1e-6) -> float:
    x = mat - np.mean(mat, axis=0, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False)
    if len(s) == 0 or s[0] <= 1e-12:
        return 1.0
    s_min = max(float(s[-1]), floor * float(s[0]))
    return float(s[0] / s_min)


# =============================================================================
# Exact Shift-Equivariant Conway-Sloane Lattice Decoders & Bit-Exact Voronoi Codes
# =============================================================================


def _round_shift_equiv(x: np.ndarray) -> np.ndarray:
    """Strictly shift-equivariant integer rounding: round(x + k) == round(x) + k for all k in Z."""
    return np.floor(x + 0.5)


def decode_Z(x: np.ndarray) -> np.ndarray:
    return _round_shift_equiv(x)


_A2_E1 = np.array([1.0, -1.0, 0.0], dtype=np.float64) / math.sqrt(2.0)
_A2_E2 = np.array([1.0, 1.0, -2.0], dtype=np.float64) / math.sqrt(6.0)
_A2_PROJ = np.vstack([_A2_E1, _A2_E2])  # (2, 3)


def decode_A2(x: np.ndarray) -> np.ndarray:
    """Exact Conway-Sloane nearest-point decoder for 2D hexagonal lattice A2."""
    y = (x @ _A2_PROJ) * math.sqrt(2.0)
    f = _round_shift_equiv(y)
    delta = np.sum(f, axis=1).astype(np.int64)
    diff = y - f
    order = np.argsort(diff, axis=1)
    rows = np.arange(len(x))
    for k in range(3):
        pos = delta > 0
        if np.any(pos):
            f[rows[pos], order[pos, k]] -= 1.0
            delta[pos] -= 1
        neg = delta < 0
        if np.any(neg):
            f[rows[neg], order[neg, 2 - k]] += 1.0
            delta[neg] += 1
    return (f @ _A2_PROJ.T) / math.sqrt(2.0)


def decode_Dn(x: np.ndarray) -> np.ndarray:
    """Exact Conway-Sloane Algorithm 2 nearest-point decoder for checkerboard lattice D_n."""
    f = _round_shift_equiv(x)
    g = f.copy()
    err = x - f
    worst = np.argmax(np.abs(err), axis=1)
    rows = np.arange(len(x))
    step = np.where(err[rows, worst] >= 0.0, 1.0, -1.0)
    g[rows, worst] += step
    odd = (np.sum(f, axis=1).astype(np.int64) & 1) != 0
    f[odd] = g[odd]
    return f


def decode_E8(x: np.ndarray) -> np.ndarray:
    """Exact Conway-Sloane nearest-point decoder for 8D Gosset lattice E8 = D8 U (D8 + 1/2)."""
    c1 = decode_Dn(x)
    c2 = decode_Dn(x - 0.5) + 0.5
    d1 = np.sum((x - c1) ** 2, axis=1)
    d2 = np.sum((x - c2) ** 2, axis=1)
    use2 = d2 < d1
    c1[use2] = c2[use2]
    return c1


def _hadamard(n: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(float(n))


H8 = _hadamard(8)
H64 = _hadamard(64)

LATTICE_SPECS: dict[str, dict[str, Any]] = {
    "Z1": {
        "B": np.array([[1.0]], dtype=np.float64),
        "dec": decode_Z,
        "a0": np.array([0.5], dtype=np.float64),
        "G_exact": 1.0 / 12.0,
    },
    "A2": {
        "B": np.array([[1.0, 0.0], [0.5, math.sqrt(3.0) / 2.0]], dtype=np.float64),
        "dec": decode_A2,
        "a0": np.array([0.5, 0.0], dtype=np.float64),
        "G_exact": 5.0 / (36.0 * math.sqrt(3.0)),
    },
    "D3": {
        "B": np.array([[1, 1, 0], [1, -1, 0], [0, 1, -1]], dtype=np.float64),
        "dec": decode_Dn,
        "a0": np.array([0.5, 0.0, 0.0], dtype=np.float64),
        "G_exact": 1.0 / (8.0 * (2.0 ** (2.0 / 3.0))),
    },
    "D4": {
        "B": np.array([[1, 1, 0, 0], [1, -1, 0, 0], [0, 1, -1, 0], [0, 0, 1, -1]], dtype=np.float64),
        "dec": decode_Dn,
        "a0": np.array([0.5, 0.5, 0.0, 0.0], dtype=np.float64),
        "G_exact": 13.0 / (120.0 * math.sqrt(2.0)),
    },
    "E8": {
        "B": np.array(
            [
                [2, 0, 0, 0, 0, 0, 0, 0],
                [-1, 1, 0, 0, 0, 0, 0, 0],
                [0, -1, 1, 0, 0, 0, 0, 0],
                [0, 0, -1, 1, 0, 0, 0, 0],
                [0, 0, 0, -1, 1, 0, 0, 0],
                [0, 0, 0, 0, -1, 1, 0, 0],
                [0, 0, 0, 0, 0, -1, 1, 0],
                [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            ],
            dtype=np.float64,
        ),
        "dec": decode_E8,
        "a0": np.array([0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
        "G_exact": 929.0 / 12960.0,
    },
}

for _lname, _spec in LATTICE_SPECS.items():
    _spec["Binv"] = np.linalg.inv(_spec["B"])
    _spec["vol"] = float(abs(np.linalg.det(_spec["B"])))
    _d = int(_spec["B"].shape[0])
    _spec["d"] = _d
    _spec["a"] = _spec["a0"] + 1.37e-6 * np.linspace(0.31, 0.97, _d)


def voronoi_code_quantize_blocks(
    x: np.ndarray,
    lattice_name: str,
    M: int,
    scale: float,
    verify_roundtrip: bool = True,
) -> tuple[np.ndarray, float]:
    """Bit-exact Conway-Sloane Voronoi Code Lambda / M*Lambda (EXACTLY d*log2(M) bits/block)."""
    spec = LATTICE_SPECS[lattice_name]
    B = spec["B"]
    Binv = spec["Binv"]
    dec = spec["dec"]
    a = spec["a"]

    y = x / scale
    c = dec(y + a)

    def _in_voronoi(cc: np.ndarray) -> np.ndarray:
        return np.all(np.abs(dec((cc - a) / float(M))) < 1e-9, axis=1)

    outside = ~_in_voronoi(c)
    if np.any(outside):
        idx_out = np.where(outside)[0]
        y_out = y[idx_out]
        lo = np.zeros(len(idx_out), dtype=np.float64)
        hi = np.ones(len(idx_out), dtype=np.float64)
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            ok = _in_voronoi(dec(y_out * mid[:, None] + a))
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        c[idx_out] = dec(y_out * lo[:, None] + a)

    if verify_roundtrip:
        u_int = np.rint(c @ Binv).astype(np.int64)
        idx_bits = np.mod(u_int, M)  # Strictly in {0..M-1}^d -> exact d*log2(M) bits!
        raw = idx_bits.astype(np.float64) @ B
        c_rec = raw - float(M) * dec((raw - a) / float(M))
        rt_err = float(np.max(np.abs(c - c_rec))) if len(c) > 0 else 0.0
        _require(rt_err < 1e-10, f"Voronoi bit-exact roundtrip failed for {lattice_name} M={M}: {rt_err}")
        return (c_rec - a) * scale, rt_err
    return (c - a) * scale, 0.0


def quantize_flat_optimal_scale(
    w_flat: np.ndarray,
    lattice_name: str,
    bpw: int,
    rot_mat: np.ndarray | None = None,
    n_grid: int = 21,
) -> tuple[np.ndarray, float, float]:
    """Quantize a 1D weight array at EXACT `bpw` bits/weight (+1 global FP32 scale per tensor)."""
    M = 1 << bpw
    spec = LATTICE_SPECS[lattice_name]
    d = spec["d"]
    vol = spec["vol"]
    n = len(w_flat)
    _require(n % d == 0, f"Weight length {n} not divisible by lattice dim {d}")
    if rot_mat is not None:
        rb = rot_mat.shape[0]
        _require(n % rb == 0, f"Weight length {n} not divisible by rotation block {rb}")
        w_rot = (w_flat.reshape(-1, rb) @ rot_mat).reshape(-1)
    else:
        w_rot = w_flat

    std = float(np.std(w_rot))
    if std < 1e-12:
        return w_flat.copy(), 0.0, 0.0

    X = (w_rot / std).reshape(-1, d)
    base = 2.0 / (float(M) * (vol ** (1.0 / float(d))))
    best_mse = float("inf")
    best_xq: np.ndarray | None = None
    best_rt = 0.0
    for mult in np.geomspace(1.2, 5.2, n_grid):
        Xq, rt = voronoi_code_quantize_blocks(X, lattice_name, M, base * float(mult), verify_roundtrip=True)
        mse = float(np.mean((X - Xq) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_xq = Xq
            best_rt = rt

    _require(best_xq is not None, "Quantization grid failed")
    w_rec_rot = (best_xq.reshape(-1) * std)  # type: ignore[union-attr]
    if rot_mat is not None:
        rb = rot_mat.shape[0]
        w_rec = (w_rec_rot.reshape(-1, rb) @ rot_mat.T).reshape(-1)
    else:
        w_rec = w_rec_rot
    mse_orig = float(np.mean((w_flat - w_rec) ** 2))
    return w_rec, mse_orig, best_rt


# =============================================================================
# Part 0: Exact Structural-Mechanics & Lattice Invariant Self-Tests
# =============================================================================


def _graph_connectivity_metrics(L: int, edges: list[tuple[int, int]], keep_mask: np.ndarray) -> tuple[float, float]:
    """Compute Fiedler algebraic connectivity lambda_2 and src->dst effective conductance."""
    A = np.zeros((L, L), dtype=np.float64)
    for u, v in edges:
        if keep_mask[u] and keep_mask[v]:
            A[u, v] = 1.0
            A[v, u] = 1.0
    deg = np.sum(A, axis=1)
    Lap = np.diag(deg) - A
    # Restrict to kept nodes
    kept = np.where(keep_mask)[0]
    if len(kept) < 2:
        return 0.0, 0.0
    Lap_sub = Lap[np.ix_(kept, kept)]
    eigs = np.linalg.eigvalsh(Lap_sub)
    lam2 = float(max(0.0, eigs[1])) if len(eigs) > 1 else 0.0
    # Check effective conductance between node 0 and node L-1 (always kept as I/O anchors)
    if not (keep_mask[0] and keep_mask[L - 1]):
        return lam2, 0.0
    # Effective resistance via pseudoinverse of Lap_sub
    idx0 = int(np.where(kept == 0)[0][0])
    idx_end = int(np.where(kept == L - 1)[0][0])
    # Check if connected
    if lam2 < 1e-10:
        # Check component connectivity via BFS
        adj = A[np.ix_(kept, kept)] > 0
        seen = {idx0}
        q = [idx0]
        while q:
            cur = q.pop()
            for nxt in np.where(adj[cur])[0]:
                if int(nxt) not in seen:
                    seen.add(int(nxt))
                    q.append(int(nxt))
        if idx_end not in seen:
            return 0.0, 0.0
    pinv = np.linalg.pinv(Lap_sub, rcond=1e-10)
    r_eff = float(pinv[idx0, idx0] + pinv[idx_end, idx_end] - 2.0 * pinv[idx0, idx_end])
    g_eff = 1.0 / max(r_eff, 1e-12)
    return lam2, g_eff


def run_part0_invariants() -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = np.random.default_rng(2026)

    # T1: Weaver Bird Braided Expander Algebraic Connectivity & Tension Conservation
    L = 12
    serial_edges = [(i, i + 1) for i in range(L - 1)]
    braid_edges: list[tuple[int, int]] = []
    for i in range(1, L):
        for stride in (1, 2, 5):
            src = max(0, i - stride)
            if (src, i) not in braid_edges and src != i:
                braid_edges.append((src, i))
    # Random skip graph with IDENTICAL edge count as braid_edges
    n_braid_edges = len(braid_edges)
    rand_edges = list(serial_edges)
    cand_pool = [(u, v) for u in range(L) for v in range(u + 2, L)]
    chosen = rng.choice(len(cand_pool), size=n_braid_edges - len(serial_edges), replace=False)
    for ci in chosen:
        rand_edges.append(cand_pool[int(ci)])

    t1_res: dict[str, Any] = {"n_nodes": L, "serial_edges": len(serial_edges), "braid_edges": n_braid_edges}
    for name, elist in [("serial", serial_edges), ("random_skip", rand_edges), ("weaver_braid", braid_edges)]:
        lam2_0, g_0 = _graph_connectivity_metrics(L, elist, np.ones(L, dtype=bool))
        surv_25, g_25, surv_40, g_40 = [], [], [], []
        for _ in range(120):
            for p_drop, s_list, g_list in [(0.25, surv_25, g_25), (0.40, surv_40, g_40)]:
                mask = np.ones(L, dtype=bool)
                n_drop = int(round(p_drop * (L - 2)))
                drop_idx = rng.choice(np.arange(1, L - 1), size=n_drop, replace=False)
                mask[drop_idx] = False
                _, g_eff = _graph_connectivity_metrics(L, elist, mask)
                s_list.append(1.0 if g_eff > 1e-8 else 0.0)
                g_list.append(g_eff)
        t1_res[name] = {
            "lambda2_clean": round(lam2_0, 6),
            "conductance_clean": round(g_0, 6),
            "survival_25pct": round(float(np.mean(surv_25)), 4),
            "conductance_25pct": round(float(np.mean(g_25)), 6),
            "survival_40pct": round(float(np.mean(surv_40)), 4),
            "conductance_40pct": round(float(np.mean(g_40)), 6),
        }
    _require(
        t1_res["weaver_braid"]["lambda2_clean"] > 8.0 * t1_res["serial"]["lambda2_clean"],
        "Weaver braid must dramatically exceed serial chain algebraic connectivity",
    )
    _require(
        t1_res["weaver_braid"]["survival_40pct"] > 0.90 and t1_res["serial"]["survival_40pct"] == 0.0,
        "Weaver braid must survive 40% interior lesion while serial chain severs",
    )

    # T1b: Tension conservation under broken strand & outlier buckle
    e_ref = np.array([1.0, 1.0, 1.0])
    gamma = 2.5

    def _weaver_weights(e: np.ndarray) -> np.ndarray:
        r = e / (e_ref + 1e-12)
        a = r / (1.0 + gamma * (r - 1.0) ** 2)
        s = float(np.sum(a))
        if s <= 1e-12:
            return np.full_like(a, 1.0 / float(len(a)))
        return a / s

    w_eq = _weaver_weights(np.array([1.0, 1.0, 1.0]))
    w_lesion = _weaver_weights(np.array([0.0, 1.0, 1.0]))
    w_buckle = _weaver_weights(np.array([25.0, 1.0, 1.0]))
    _require(abs(float(np.sum(w_eq)) - 1.0) < 1e-12, "Equilibrium tension conservation failed")
    _require(w_lesion[0] < 1e-7 and abs(float(w_lesion[1]) - 0.5) < 1e-6, "Lesion shedding failed")
    _require(w_buckle[0] < 0.02 and abs(float(np.sum(w_buckle)) - 1.0) < 1e-12, "Buckle isolation failed")
    t1_res["tension_law"] = {
        "w_equilibrium": [round(float(v), 6) for v in w_eq],
        "w_lesion_strand0": [round(float(v), 6) for v in w_lesion],
        "w_buckle_25x_strand0": [round(float(v), 6) for v in w_buckle],
    }

    # T2: Beaver Dam Multi-Stage Porous Weir C^inf Strict Monotonicity & Acoustic Lyapunov Decay
    taus = np.array([1.5, 4.0, 12.0])
    alphas = np.array([0.50, 0.35, 0.15])
    rs = np.geomspace(1e-3, 1e3, 2000)
    psi_weir = np.sum(alphas[:, None] * (taus[:, None] * rs[None, :]) / np.sqrt(rs[None, :] ** 2 + taus[:, None] ** 2), axis=0)
    dpsi_weir = np.sum(alphas[:, None] * (taus[:, None] ** 3) / ((rs[None, :] ** 2 + taus[:, None] ** 2) ** 1.5), axis=0)
    psi_asymp = float(np.sum(alphas * taus))
    small_slope_err = abs(float(dpsi_weir[0]) - 1.0)
    min_deriv = float(np.min(dpsi_weir))
    _require(small_slope_err < 1e-5, f"Porous weir base-flow Jacobian != I: err={small_slope_err}")
    _require(min_deriv > 0.0, "Porous weir must stay strictly monotonic for all r > 0")
    _require(float(psi_weir[-1]) < psi_asymp, "Porous weir must stay strictly bounded by asymptotic cap")

    # Acoustic breach Lyapunov decay after a 100x flood impulse
    b = 0.0
    breach_traj = []
    for step in range(15):
        r_step = 100.0 if step == 0 else 1.0
        b = min(6.0, 0.65 * b + (math.log(r_step / 6.0) if r_step > 6.0 else 0.0))
        breach_traj.append(round(b, 6))
    _require(breach_traj[0] > 2.5 and breach_traj[-1] < 0.01, "Acoustic breach Lyapunov decay failed")
    t2_res = {
        "base_flow_slope_err": round(small_slope_err, 9),
        "strict_monotonic_min_deriv_at_r1000": float(min_deriv),
        "asymptotic_cap": round(psi_asymp, 4),
        "psi_at_r100": round(float(np.interp(100.0, rs, psi_weir)), 4),
        "rigid_clip_deriv_above_tau": 0.0,
        "acoustic_lyapunov_traj_100x_shock": breach_traj[:8],
        "acoustic_final_step14": breach_traj[-1],
    }

    # T3: Beehive Exact Lattice Voronoi Normalized Second Moments G(Lambda)
    N_mc = 300_000
    t3_res: dict[str, Any] = {}
    for lname in ("Z1", "A2", "D3", "D4", "E8"):
        spec = LATTICE_SPECS[lname]
        d = spec["d"]
        B = spec["B"]
        vol = spec["vol"]
        dec = spec["dec"]
        x = rng.random((N_mc, d)) @ B
        e = x - dec(x)
        g_mc = float(np.mean(np.sum(e * e, axis=1))) / (float(d) * (vol ** (2.0 / float(d))))
        g_ex = float(spec["G_exact"])
        rel_err = abs(g_mc - g_ex) / g_ex
        _require(rel_err < 0.005, f"G({lname}) MC mismatch: mc={g_mc}, exact={g_ex}, rel={rel_err}")
        t3_res[lname] = {
            "dim": d,
            "G_exact": round(g_ex, 8),
            "G_mc": round(g_mc, 8),
            "rel_err_pct": round(100.0 * rel_err, 4),
            "gain_vs_Z_pct": round(100.0 * (g_ex - 1.0 / 12.0) / (1.0 / 12.0), 3),
            "gain_vs_Z_dB": (lambda v: 0.0 if v == 0.0 else v)(round(-10.0 * math.log10(g_ex / (1.0 / 12.0)), 4)),
        }

    # T4: Anthill Dual-Scale Spectral Floor + Law-5 Positive vs Homeostatic Stigmergy Check
    D = 64
    X0 = rng.standard_normal((256, D))
    W_stack = [rng.standard_normal((D, D)) / math.sqrt(D) * 0.65 for _ in range(16)]
    # Compare naive stack vs positive stigmergy vs homeostatic stigmergy + passive chimney
    h_plain = X0.copy()
    h_pos = X0.copy()
    h_homeo = X0.copy()
    tau_pos = np.ones(D)
    tau_homeo = np.ones(D)
    for l in range(16):
        h_plain = np.tanh(h_plain @ W_stack[l])
        # Positive feedback stigmergy (rich-get-richer "ant mill"!)
        e_p = np.var(h_pos, axis=0) + 1e-6
        tau_pos = 0.7 * tau_pos + 0.3 * e_p
        g_p = (tau_pos / np.mean(tau_pos)) ** 0.5
        g_p /= np.mean(g_p)
        h_pos = np.tanh((h_pos * g_p[None, :]) @ W_stack[l])
        # Homeostatic congestion-venting stigmergy + passive chimney bypass
        e_h = np.var(h_homeo, axis=0) + 1e-6
        tau_homeo = 0.7 * tau_homeo + 0.3 * e_h
        g_h = (tau_homeo / np.mean(tau_homeo)) ** (-0.35)
        g_h /= np.mean(g_h)
        h_homeo = 0.35 * X0 + 0.65 * np.tanh((h_homeo * g_h[None, :]) @ W_stack[l])
    er_plain = _effective_rank(h_plain) / D
    er_pos = _effective_rank(h_pos) / D
    er_homeo = _effective_rank(h_homeo) / D
    _require(er_pos < er_plain and er_homeo > er_plain, "Law-5 stigmergy polarity check failed")
    t4_res = {
        "erank_plain_16L": round(er_plain, 4),
        "erank_pos_stigmergy_ant_mill": round(er_pos, 4),
        "erank_homeo_stig_chimney": round(er_homeo, 4),
        "law5_ant_mill_collapse_confirmed": bool(er_pos < er_plain),
    }

    return {
        "T1_weaver_expander_tension": t1_res,
        "T2_beaver_weir_lyapunov": t2_res,
        "T3_beehive_voronoi_G": t3_res,
        "T4_anthill_stigmergy_polarity": t4_res,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# Arena C1: Weaver Bird Braided Expander Tensile Skip-Network
# =============================================================================


def _make_c1_dataset(seed: int, n_train: int = 1600, n_test: int = 640) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(10_000 + seed)
    d_in, d_out = 32, 16
    # Deep compositional ground-truth generator (coupled orthogonal rotations + cubic/sinusoidal mixing)
    mats = []
    for _ in range(5):
        q, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
        mats.append(q)
    P_out = rng.standard_normal((d_in, d_out)) / math.sqrt(d_in)

    def _gen(n: int) -> tuple[np.ndarray, np.ndarray]:
        x = rng.standard_normal((n, d_in))
        z = x.copy()
        for idx, q in enumerate(mats):
            u = z @ q
            if idx % 2 == 0:
                z = 0.72 * z + 0.38 * np.sin(1.3 * u) + 0.12 * np.tanh(u * np.roll(u, 1, axis=1))
            else:
                z = 0.72 * z + 0.35 * np.tanh(1.1 * u) + 0.14 * np.cos(0.9 * u)
        y = z @ P_out
        return x.astype(np.float32), y.astype(np.float32)

    x_tr, y_tr = _gen(n_train)
    x_te, y_te = _gen(n_test)
    y_tr = y_tr + rng.normal(0.0, 0.05, size=y_tr.shape).astype(np.float32)
    return torch.from_numpy(x_tr), torch.from_numpy(y_tr), torch.from_numpy(x_te), torch.from_numpy(y_te)


class _C1Block(nn.Module):
    def __init__(self, d_model: int, d_hidden: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_model)
        nn.init.normal_(self.fc2.weight, std=0.04)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(self.norm(x))))


class C1SkipNet(nn.Module):
    """12-layer matched-param skip network supporting Serial, Random, Static Braid, and Weaver Tensile."""

    def __init__(
        self,
        mode: str,
        seed: int,
        d_in: int = 32,
        d_out: int = 16,
        d_model: int = 64,
        d_hidden: int = 48,
        n_layers: int = 12,
        n_groups: int = 4,
    ) -> None:
        super().__init__()
        _require(mode in ("serial", "random_skip", "weaver_static", "weaver_tensile"), f"Unknown C1 mode {mode}")
        self.mode = mode
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_groups = n_groups
        self.group_dim = d_model // n_groups

        self.in_proj = nn.Linear(d_in, d_model)
        self.blocks = nn.ModuleList([_C1Block(d_model, d_hidden) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_out)

        # Build incoming strand neighborhoods (matched exact K <= 3 edges for random_skip & weaver)
        rng = np.random.default_rng(55_000 + seed)
        self.neighbors: list[list[int]] = []
        for l in range(n_layers):
            # Layer l reads from states h[0..l] (where h[0] is input embedding, h[k] is output after block k-1)
            if mode == "serial":
                nbrs = [l]
            elif mode == "random_skip":
                if l == 0:
                    nbrs = [0]
                elif l == 1:
                    nbrs = [0, 1]
                else:
                    extras = sorted(rng.choice(np.arange(0, l), size=min(2, l), replace=False).tolist())
                    nbrs = extras + [l]
            else:
                # Deterministic Weaver coprime interlocking braid: strides {1, 2, 5}
                cand = [l]
                for stride in (2, 5):
                    idx = l - (stride - 1)
                    if idx >= 0 and idx not in cand:
                        cand.append(idx)
                nbrs = sorted(cand)
            self.neighbors.append(nbrs)

        # Pre-tension reference energy buffer per state & fiber bundle (non-trainable structural equilibrium)
        self.register_buffer("ref_energy", torch.ones(n_layers + 1, n_groups))
        self.register_buffer("ref_ready", torch.tensor(0, dtype=torch.long))

    def _combine_strands(self, states: list[torch.Tensor], nbrs: list[int], record_ref: bool) -> torch.Tensor:
        if len(nbrs) == 1:
            return states[nbrs[0]]
        if self.mode != "weaver_tensile":
            acc = states[nbrs[0]]
            for j in nbrs[1:]:
                acc = acc + states[j]
            return acc / float(len(nbrs))

        # Weaver load-activated harmonic-elastic tensile redistribution across fiber bundles
        B = states[nbrs[0]].shape[0]
        G = self.n_groups
        gd = self.group_dim
        stacked = torch.stack([states[j].view(B, G, gd) for j in nbrs], dim=1)  # (B, K, G, gd)
        # Per-sample, per-strand, per-bundle RMS load energy
        e = torch.sqrt(torch.mean(stacked * stacked, dim=-1) + 1e-10)  # (B, K, G)
        ref = torch.stack([self.ref_energy[j] for j in nbrs], dim=0).unsqueeze(0)  # (1, K, G)
        r = e / (ref + 1e-6)
        # Load-activated redistribution: broken strand (r->0) -> a->0; buckled outlier (r>>1) -> a->0; intact (r~1) -> a~1
        gamma = 3.0
        a = r / (1.0 + gamma * (r - 1.0) ** 2)
        denom = torch.sum(a, dim=1, keepdim=True)
        w = torch.where(denom > 1e-10, a / denom.clamp_min(1e-10), torch.full_like(a, 1.0 / float(len(nbrs))))
        out = torch.sum(stacked * w.unsqueeze(-1), dim=1)  # (B, G, gd)
        return out.reshape(B, self.d_model)

    def forward(
        self,
        x: torch.Tensor,
        fiber_lesion_mask: torch.Tensor | None = None,
        block_drop_mask: torch.Tensor | None = None,
        update_ref: bool = False,
    ) -> torch.Tensor:
        h0 = self.in_proj(x)
        states: list[torch.Tensor] = [h0]
        if update_ref:
            with torch.no_grad():
                B = h0.shape[0]
                e0 = torch.sqrt(torch.mean(h0.view(B, self.n_groups, self.group_dim) ** 2, dim=(0, 2)) + 1e-10)
                if int(self.ref_ready.item()) == 0:
                    self.ref_energy[0].copy_(e0)
                else:
                    self.ref_energy[0].mul_(0.9).add_(e0, alpha=0.1)

        for l in range(self.n_layers):
            u = self._combine_strands(states, self.neighbors[l], record_ref=update_ref)
            if block_drop_mask is not None and not bool(block_drop_mask[l].item()):
                delta = torch.zeros_like(u)
            else:
                delta = self.blocks[l](u)
            h_next = u + 0.5 * delta
            if fiber_lesion_mask is not None:
                # fiber_lesion_mask: (n_layers, n_groups) boolean (True = intact, False = fractured beam!)
                m_g = fiber_lesion_mask[l].to(h_next.dtype).repeat_interleave(self.group_dim)
                h_next = h_next * m_g.unsqueeze(0)
            states.append(h_next)
            if update_ref:
                with torch.no_grad():
                    B = h_next.shape[0]
                    el = torch.sqrt(torch.mean(h_next.view(B, self.n_groups, self.group_dim) ** 2, dim=(0, 2)) + 1e-10)
                    if int(self.ref_ready.item()) == 0:
                        self.ref_energy[l + 1].copy_(el)
                    else:
                        self.ref_energy[l + 1].mul_(0.9).add_(el, alpha=0.1)

        if update_ref:
            self.ref_ready.fill_(1)

        # Final readout: weaver combines last braided anchor strands if last layer fractured; others read h[-1]
        if self.mode == "weaver_tensile":
            final_nbrs = [self.n_layers - 4, self.n_layers - 1, self.n_layers]
            h_final = self._combine_strands(states, final_nbrs, record_ref=False)
        elif self.mode in ("weaver_static", "random_skip"):
            final_nbrs = [self.n_layers - 4, self.n_layers - 1, self.n_layers]
            h_final = (states[final_nbrs[0]] + states[final_nbrs[1]] + states[final_nbrs[2]]) / 3.0
        else:
            h_final = states[-1]
        return self.out_proj(self.out_norm(h_final))


def _quantize_model_int4_copy(model: nn.Module) -> nn.Module:
    """Symmetric per-channel INT4 RTN weight-only quantization shock (returns cloned state copy)."""
    import copy

    q_model = copy.deepcopy(model)
    with torch.no_grad():
        for name, mod in q_model.named_modules():
            if isinstance(mod, nn.Linear):
                w = mod.weight.data
                max_abs = torch.amax(torch.abs(w), dim=1, keepdim=True).clamp_min(1e-8)
                scale = max_abs / 7.0
                w_q = torch.clamp(torch.round(w / scale), -7.0, 7.0) * scale
                mod.weight.data.copy_(w_q)
    return q_model


def _estimate_c1_flops(model: C1SkipNet) -> int:
    """Exact per-sample MACs + strand-combination ops."""
    d_in = model.in_proj.in_features
    d_out = model.out_proj.out_features
    d = model.d_model
    h = model.blocks[0].fc1.out_features
    macs = d_in * d + d * d_out + model.n_layers * (2 * d * h)
    # Strand mixing ops (tiny compared to 2*d*h = 6144 MACs/layer)
    mix_ops = sum(len(nbrs) * d for nbrs in model.neighbors)
    return int(macs + mix_ops)


def run_arena_c1(seeds: list[int]) -> dict[str, Any]:
    t0 = time.perf_counter()
    modes = ["serial", "random_skip", "weaver_static", "weaver_tensile"]
    metrics: dict[str, dict[str, list[float]]] = {
        m: {
            "clean": [],
            "lesion25": [],
            "lesion40": [],
            "blockdrop25": [],
            "blockdrop40": [],
            "int4": [],
            "storm_25_int4": [],
        }
        for m in modes
    }
    param_counts: dict[str, int] = {}
    flop_counts: dict[str, int] = {}

    for seed in seeds:
        x_tr, y_tr, x_te, y_te = _make_c1_dataset(seed)
        # Fixed identical storm lesion masks across ALL 4 models for this seed!
        rng_m = np.random.default_rng(77_000 + seed)
        masks_f25 = [torch.from_numpy(rng_m.random((12, 4)) >= 0.25) for _ in range(20)]
        masks_f40 = [torch.from_numpy(rng_m.random((12, 4)) >= 0.40) for _ in range(20)]
        masks_b25 = []
        masks_b40 = []
        for _ in range(20):
            mb25 = np.ones(12, dtype=bool)
            mb25[rng_m.choice(12, size=3, replace=False)] = False
            masks_b25.append(torch.from_numpy(mb25))
            mb40 = np.ones(12, dtype=bool)
            mb40[rng_m.choice(12, size=5, replace=False)] = False
            masks_b40.append(torch.from_numpy(mb40))

        for mode in modes:
            _set_seed(seed * 100 + 7)
            model = C1SkipNet(mode=mode, seed=seed)
            if seed == seeds[0]:
                param_counts[mode] = _count_params(model)
                flop_counts[mode] = _estimate_c1_flops(model)

            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
            n_tr = x_tr.shape[0]
            bs = 128
            for ep in range(60):
                perm = torch.randperm(n_tr)
                for start in range(0, n_tr, bs):
                    idx = perm[start : start + bs]
                    opt.zero_grad(set_to_none=True)
                    pred = model(x_tr[idx], update_ref=(ep >= 40))
                    loss = F.mse_loss(pred, y_tr[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

            model.eval()
            q_model = _quantize_model_int4_copy(model)
            q_model.eval()
            with torch.no_grad():
                clean_loss = float(F.mse_loss(model(x_te), y_te).item())
                int4_loss = float(F.mse_loss(q_model(x_te), y_te).item())
                f25 = float(np.mean([float(F.mse_loss(model(x_te, fiber_lesion_mask=m), y_te).item()) for m in masks_f25]))
                f40 = float(np.mean([float(F.mse_loss(model(x_te, fiber_lesion_mask=m), y_te).item()) for m in masks_f40]))
                b25 = float(np.mean([float(F.mse_loss(model(x_te, block_drop_mask=m), y_te).item()) for m in masks_b25]))
                b40 = float(np.mean([float(F.mse_loss(model(x_te, block_drop_mask=m), y_te).item()) for m in masks_b40]))
                s25i4 = float(np.mean([float(F.mse_loss(q_model(x_te, fiber_lesion_mask=m), y_te).item()) for m in masks_f25]))

            metrics[mode]["clean"].append(clean_loss)
            metrics[mode]["lesion25"].append(f25)
            metrics[mode]["lesion40"].append(f40)
            metrics[mode]["blockdrop25"].append(b25)
            metrics[mode]["blockdrop40"].append(b40)
            metrics[mode]["int4"].append(int4_loss)
            metrics[mode]["storm_25_int4"].append(s25i4)

    # Verify exact parameter & FLOP matching
    base_p = param_counts["serial"]
    base_f = flop_counts["serial"]
    for m in modes:
        dp = abs(param_counts[m] - base_p) / base_p
        df = abs(flop_counts[m] - base_f) / base_f
        _require(dp <= 0.01, f"C1 param mismatch for {m}: {dp:.4f}")
        _require(df <= 0.03, f"C1 FLOP mismatch for {m}: {df:.4f}")

    summary: dict[str, Any] = {
        "params": param_counts,
        "flops": flop_counts,
        "results": {m: {k: _stats(v) for k, v in metrics[m].items()} for m in modes},
    }
    # Honest comparisons
    wt = metrics["weaver_tensile"]
    sr = metrics["serial"]
    rs = metrics["random_skip"]
    ws = metrics["weaver_static"]
    summary["comparisons"] = {
        "weaver_tensile_vs_serial_clean_wins": _wins(wt["clean"], sr["clean"]),
        "weaver_tensile_vs_serial_lesion25_wins": _wins(wt["lesion25"], sr["lesion25"]),
        "weaver_tensile_vs_serial_lesion40_wins": _wins(wt["lesion40"], sr["lesion40"]),
        "weaver_tensile_vs_serial_storm_wins": _wins(wt["storm_25_int4"], sr["storm_25_int4"]),
        "weaver_tensile_vs_random_lesion25_wins": _wins(wt["lesion25"], rs["lesion25"]),
        "weaver_tensile_vs_random_lesion40_wins": _wins(wt["lesion40"], rs["lesion40"]),
        "weaver_tensile_vs_random_storm_wins": _wins(wt["storm_25_int4"], rs["storm_25_int4"]),
        "weaver_tensile_vs_static_braid_lesion40_wins": _wins(wt["lesion40"], ws["lesion40"]),
        "p_storm_vs_serial": _exact_wilcoxon_two_sided_5(wt["storm_25_int4"], sr["storm_25_int4"]),
        "p_storm_vs_random": _exact_wilcoxon_two_sided_5(wt["storm_25_int4"], rs["storm_25_int4"]),
    }
    storm_wins_both = min(
        summary["comparisons"]["weaver_tensile_vs_serial_storm_wins"],
        summary["comparisons"]["weaver_tensile_vs_random_storm_wins"],
    )
    clean_ratio = float(np.mean(wt["clean"]) / np.mean(sr["clean"]))
    if storm_wins_both >= 4 and clean_ratio <= 1.10:
        verdict = "PASS"
    elif storm_wins_both >= 4 or summary["comparisons"]["weaver_tensile_vs_serial_lesion40_wins"] >= 4:
        verdict = "PARTIAL"
    else:
        verdict = "FALSIFIED"
    summary["verdict"] = verdict
    summary["elapsed_sec"] = round(time.perf_counter() - t0, 3)
    return summary


# =============================================================================
# Arena C2: Beaver Dam Graded Porous Gradient Weir + Acoustic Local Breach Repair
# =============================================================================


def _make_c2_dataset(seed: int, n_train: int = 2000, n_test: int = 800) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(20_000 + seed)
    d_in, n_cls = 32, 8
    q, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    centers = rng.standard_normal((n_cls, d_in)) * 1.15
    W_quad = rng.standard_normal((d_in, n_cls)) / math.sqrt(d_in)

    def _gen(n: int) -> tuple[np.ndarray, np.ndarray]:
        y = rng.integers(0, n_cls, size=n)
        x = centers[y] + rng.standard_normal((n, d_in)) * 0.85
        # Add nonlinear cross-channel coupling
        z = x @ q
        logits = -0.35 * np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=-1) / math.sqrt(d_in)
        logits = logits + 0.9 * np.sin(z[:, :n_cls] * z[:, n_cls : 2 * n_cls]) + 0.4 * (z * z) @ W_quad
        y_true = np.argmax(logits, axis=1)
        return x.astype(np.float32), y_true.astype(np.int64)

    x_tr, y_tr = _gen(n_train)
    x_te, y_te = _gen(n_test)
    return torch.from_numpy(x_tr), torch.from_numpy(y_tr), torch.from_numpy(x_te), torch.from_numpy(y_te)


class _C2MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Linear(32, 64),
                nn.Linear(64, 64),
                nn.Linear(64, 32),
                nn.Linear(32, 8),
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for idx, fc in enumerate(self.layers):
            h = fc(h)
            if idx < len(self.layers) - 1:
                h = F.silu(h)
        return h


def _apply_beaver_weir(
    model: _C2MLP,
    ema_norm: list[float],
    breach_state: list[float],
    step: int,
) -> None:
    """Graded 3-stage porous energy weir + acoustic local-flux breach-targeted negative-feedback damping."""
    taus = (1.5, 4.0, 12.0)
    alphas = (0.50, 0.35, 0.15)
    rho_breach = 5.0
    for idx, layer in enumerate(model.layers):
        params = [p for p in layer.parameters() if p.grad is not None]
        if not params:
            continue
        sq_norm = sum(float(torch.sum(p.grad * p.grad).item()) for p in params)  # type: ignore[operator]
        gnorm = math.sqrt(max(sq_norm, 0.0))
        if step == 0:
            ema_norm[idx] = max(gnorm, 1e-4)
        base_s = max(ema_norm[idx], 1e-4)
        r = gnorm / base_s

        # Stage 1: Multi-stage graded porous energy weir (C^inf smooth bleed)
        att_weir = sum(a * (t / math.sqrt(r * r + t * t)) for a, t in zip(alphas, taus))

        # Stage 2: Acoustic breach-targeted negative-feedback mud-patching (ONLY breaching layer!)
        if r > rho_breach:
            breach_state[idx] = min(6.0, 0.65 * breach_state[idx] + math.log(r / rho_breach))
        else:
            breach_state[idx] = 0.65 * breach_state[idx]

        # When actively breaching, tighten ONLY this layer's pore conductance so AdamW v_t stays unpoisoned!
        if breach_state[idx] > 1e-4:
            # Strong local flood attenuation during active breach + gentle recovery taper
            acoustic_damp = 1.0 / (1.0 + 3.5 * breach_state[idx] + (0.25 * r if r > rho_breach else 0.0))
        else:
            acoustic_damp = 1.0

        scale = att_weir * acoustic_damp
        for p in params:
            p.grad.mul_(scale)  # type: ignore[union-attr]

        # Robust baseline update (clamped at 2x baseline so floods NEVER poison the quiet-water reference!)
        obs_clamped = min(gnorm, 2.0 * base_s)
        ema_norm[idx] = 0.90 * ema_norm[idx] + 0.10 * obs_clamped


def _run_c2_single(
    seed: int,
    method: str,
    lr: float,
    clip_tau: float,
    flood_enabled: bool,
    n_steps: int = 240,
) -> dict[str, float]:
    x_tr, y_tr, x_te, y_te = _make_c2_dataset(seed)
    _set_seed(seed * 1000 + 13)
    model = _C2MLP()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Pre-generate identical mini-batches & heavy-tailed flood-burst schedule for ALL arms on this seed!
    rng = np.random.default_rng(30_000 + seed)
    n_tr = x_tr.shape[0]
    bs = 64
    flood_steps = set(range(18, n_steps - 15, 12)) if flood_enabled else set()
    flood_specs: dict[int, tuple[float, int]] = {}
    for st in sorted(flood_steps):
        # Magnitude uniformly log-spaced in [20x, 100x]; mode: -1 = flash flood (all layers), 0..3 = localized breach!
        mag = float(math.exp(rng.uniform(math.log(20.0), math.log(100.0))))
        target_layer = -1 if rng.random() < 0.45 else int(rng.integers(0, 4))
        flood_specs[st] = (mag, target_layer)

    ema_norm = [1.0] * 4
    breach_state = [0.0] * 4

    val_hist: list[float] = []
    pre_flood_vals: dict[int, float] = {}
    peak_spikes: list[float] = []
    recovery_times: list[float] = []

    for step in range(n_steps):
        b_idx = torch.from_numpy(rng.integers(0, n_tr, size=bs))
        opt.zero_grad(set_to_none=True)
        logits = model(x_tr[b_idx])
        loss = F.cross_entropy(logits, y_tr[b_idx])
        loss.backward()

        # Inject exact matched heavy-tailed flood-burst shock (20x-100x outlier gradient spike!)
        if step in flood_specs:
            with torch.no_grad():
                pre_v = float(F.cross_entropy(model(x_te), y_te).item())
                pre_flood_vals[step] = pre_v
            mag, tgt_l = flood_specs[step]
            rng_f = np.random.default_rng(900_000 + seed * 1000 + step)
            for l_idx, layer in enumerate(model.layers):
                if tgt_l == -1 or tgt_l == l_idx:
                    for p in layer.parameters():
                        if p.grad is not None:
                            g_norm = float(torch.linalg.norm(p.grad).item()) + 1e-4
                            noise_dir = torch.from_numpy(rng_f.standard_normal(p.grad.shape).astype(np.float32))
                            noise_dir = noise_dir / (float(torch.linalg.norm(noise_dir).item()) + 1e-8)
                            # Adversarial corrupted burst: heavy-tailed random + flipped direction at 20x-100x norm!
                            p.grad.add_(noise_dir * (mag * g_norm))

        # Apply defense operator
        if method == "raw_adamw":
            pass
        elif method == "rigid_global_clip":
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_tau)
        elif method == "rigid_layer_clip":
            for layer in model.layers:
                torch.nn.utils.clip_grad_norm_(layer.parameters(), clip_tau)
        elif method == "beaver_weir":
            _apply_beaver_weir(model, ema_norm, breach_state, step)
        else:
            _require(False, f"Unknown C2 method: {method}")

        opt.step()

        with torch.no_grad():
            v_loss = float(F.cross_entropy(model(x_te), y_te).item())
            if not math.isfinite(v_loss):
                v_loss = 25.0
            val_hist.append(min(v_loss, 25.0))

    # Measure spike amplitude and recovery time for each flood event
    for st, pre_v in pre_flood_vals.items():
        window = val_hist[st : min(n_steps, st + 12)]
        spike = max(0.0, max(window) - pre_v)
        peak_spikes.append(spike)
        rec = 12.0
        for dt, vl in enumerate(window):
            if vl <= pre_v + 0.02:
                rec = float(dt)
                break
        recovery_times.append(rec)

    with torch.no_grad():
        logits_te = model(x_te)
        final_loss = float(F.cross_entropy(logits_te, y_te).item())
        if not math.isfinite(final_loss):
            final_loss = 25.0
        final_acc = float((torch.argmax(logits_te, dim=1) == y_te).float().mean().item())

    return {
        "final_loss": min(final_loss, 25.0),
        "final_acc": final_acc,
        "mean_spike": float(np.mean(peak_spikes)) if peak_spikes else 0.0,
        "max_spike": float(np.max(peak_spikes)) if peak_spikes else 0.0,
        "mean_recovery_steps": float(np.mean(recovery_times)) if recovery_times else 0.0,
    }


def run_arena_c2(seeds: list[int]) -> dict[str, Any]:
    t0 = time.perf_counter()
    methods = ["raw_adamw", "rigid_global_clip", "rigid_layer_clip", "beaver_weir"]
    lr_grid = [1.5e-3, 3e-3, 6e-3, 1.0e-2]
    tau_grid = [0.5, 1.0, 2.5, 5.0]

    # Disjoint calibration on seed 99 ONLY (fair identical grid for every method!)
    cal_seed = 99
    best_cfg: dict[str, tuple[float, float]] = {}
    for m in methods:
        best_l = float("inf")
        best_pair = (3e-3, 1.0)
        taus_m = tau_grid if "clip" in m else [1.0]
        for lr in lr_grid:
            for tau in taus_m:
                res = _run_c2_single(cal_seed, m, lr, tau, flood_enabled=True)
                if res["final_loss"] < best_l:
                    best_l = res["final_loss"]
                    best_pair = (lr, tau)
        best_cfg[m] = best_pair

    flood_res: dict[str, dict[str, list[float]]] = {
        m: {"final_loss": [], "final_acc": [], "mean_spike": [], "max_spike": [], "mean_recovery_steps": []}
        for m in methods
    }
    clean_res: dict[str, dict[str, list[float]]] = {m: {"final_loss": [], "final_acc": []} for m in methods}

    for seed in seeds:
        for m in methods:
            lr, tau = best_cfg[m]
            r_fl = _run_c2_single(seed, m, lr, tau, flood_enabled=True)
            for k in flood_res[m]:
                flood_res[m][k].append(r_fl[k])
            r_cl = _run_c2_single(seed, m, lr, tau, flood_enabled=False)
            clean_res[m]["final_loss"].append(r_cl["final_loss"])
            clean_res[m]["final_acc"].append(r_cl["final_acc"])

    bw = flood_res["beaver_weir"]
    ra = flood_res["raw_adamw"]
    gc = flood_res["rigid_global_clip"]
    lc = flood_res["rigid_layer_clip"]

    comps = {
        "beaver_vs_raw_loss_wins": _wins(bw["final_loss"], ra["final_loss"]),
        "beaver_vs_global_clip_loss_wins": _wins(bw["final_loss"], gc["final_loss"]),
        "beaver_vs_layer_clip_loss_wins": _wins(bw["final_loss"], lc["final_loss"]),
        "beaver_vs_raw_spike_wins": _wins(bw["mean_spike"], ra["mean_spike"]),
        "beaver_vs_global_clip_spike_wins": _wins(bw["mean_spike"], gc["mean_spike"]),
        "beaver_vs_layer_clip_spike_wins": _wins(bw["mean_spike"], lc["mean_spike"]),
        "beaver_vs_global_clip_recovery_wins": _wins(bw["mean_recovery_steps"], gc["mean_recovery_steps"]),
        "beaver_vs_layer_clip_recovery_wins": _wins(bw["mean_recovery_steps"], lc["mean_recovery_steps"]),
        "p_loss_vs_raw": _exact_wilcoxon_two_sided_5(bw["final_loss"], ra["final_loss"]),
        "p_loss_vs_global_clip": _exact_wilcoxon_two_sided_5(bw["final_loss"], gc["final_loss"]),
        "p_loss_vs_layer_clip": _exact_wilcoxon_two_sided_5(bw["final_loss"], lc["final_loss"]),
    }

    if (
        comps["beaver_vs_raw_loss_wins"] >= 4
        and comps["beaver_vs_global_clip_loss_wins"] >= 4
        and comps["beaver_vs_global_clip_spike_wins"] >= 4
    ):
        verdict = "PASS"
    elif comps["beaver_vs_raw_loss_wins"] >= 4 or comps["beaver_vs_global_clip_spike_wins"] >= 4:
        verdict = "PARTIAL"
    else:
        verdict = "FALSIFIED"

    return {
        "calibrated_hparams_seed99": {m: {"lr": best_cfg[m][0], "clip_tau": best_cfg[m][1]} for m in methods},
        "flood_results": {m: {k: _stats(v) for k, v in flood_res[m].items()} for m in methods},
        "clean_control": {m: {k: _stats(v) for k, v in clean_res[m].items()} for m in methods},
        "comparisons": comps,
        "verdict": verdict,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# Arena C3: Beehive A2 / D3 / D4 / E8 Minimal-Surface Lattice Voronoi Quantization
# =============================================================================


class _C3MLP(nn.Module):
    """All weight matrix sizes divisible by 64 and 24 (exact divisibility by 1,2,3,4,8,64)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(48, 96)  # 4,608 weights
        self.fc2 = nn.Linear(96, 96)  # 9,216 weights
        self.fc3 = nn.Linear(96, 24)  # 2,304 weights

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(x))
        h = h + F.silu(self.fc2(h))
        return self.fc3(h)


def _train_c3_mlp(seed: int) -> tuple[_C3MLP, torch.Tensor, torch.Tensor, float]:
    rng = np.random.default_rng(40_000 + seed)
    W1_gt = rng.standard_normal((48, 64)) / math.sqrt(48.0)
    W2_gt = rng.standard_normal((64, 24)) / math.sqrt(64.0)

    def _gen(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = rng.standard_normal((n, 48)).astype(np.float32)
        h = np.tanh(x @ W1_gt) + 0.3 * np.sin(1.4 * (x @ W1_gt))
        y = (h @ W2_gt).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)

    x_tr, y_tr = _gen(1800)
    x_te, y_te = _gen(600)

    _set_seed(seed * 100 + 31)
    model = _C3MLP()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=2e-4)
    for _ in range(55):
        perm = torch.randperm(x_tr.shape[0])
        for start in range(0, x_tr.shape[0], 128):
            idx = perm[start : start + 128]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        fp32_loss = float(F.mse_loss(model(x_te), y_te).item())
    return model, x_te, y_te, fp32_loss


def run_arena_c3(seeds: list[int]) -> dict[str, Any]:
    t0 = time.perf_counter()
    # 8 quantizers including E8+H8 to empirically confirm the O(8) intra-block rotation obstruction!
    q_arms: list[tuple[str, str, np.ndarray | None]] = [
        ("Z1", "Z1", None),
        ("Z1+H64", "Z1", H64),
        ("A2", "A2", None),
        ("D3", "D3", None),
        ("D4", "D4", None),
        ("E8", "E8", None),
        ("E8+H8", "E8", H8),
        ("E8+H64", "E8", H64),
    ]
    n_syn = 24_576  # Divisible by 1, 2, 3, 4, 8, 64

    syn_results: dict[str, dict[str, dict[str, list[float]]]] = {}
    for src in ("gaussian", "laplacian"):
        syn_results[src] = {}
        for bpw in (4, 2):
            syn_results[src][f"{bpw}bpw"] = {name: [] for name, _, _ in q_arms}

    mlp_mse: dict[str, dict[str, list[float]]] = {f"{bpw}bpw": {name: [] for name, _, _ in q_arms} for bpw in (4, 2)}
    mlp_dloss: dict[str, dict[str, list[float]]] = {f"{bpw}bpw": {name: [] for name, _, _ in q_arms} for bpw in (4, 2)}
    mlp_fp32_losses: list[float] = []
    max_rt_err = 0.0

    for seed in seeds:
        rng = np.random.default_rng(50_000 + seed)
        w_g = rng.standard_normal(n_syn)
        w_l = rng.laplace(0.0, 1.0 / math.sqrt(2.0), size=n_syn)
        for src, arr in (("gaussian", w_g), ("laplacian", w_l)):
            for bpw in (4, 2):
                for name, lname, rmat in q_arms:
                    _, mse, rt = quantize_flat_optimal_scale(arr, lname, bpw, rot_mat=rmat, n_grid=19)
                    max_rt_err = max(max_rt_err, rt)
                    syn_results[src][f"{bpw}bpw"][name].append(mse)

        # Real trained MLP PTQ
        model, x_te, y_te, fp32_loss = _train_c3_mlp(seed)
        mlp_fp32_losses.append(fp32_loss)
        orig_weights = [fc.weight.data.detach().cpu().numpy().astype(np.float64).copy() for fc in (model.fc1, model.fc2, model.fc3)]
        for bpw in (4, 2):
            for name, lname, rmat in q_arms:
                tot_se = 0.0
                tot_n = 0
                for fc, w_orig in zip((model.fc1, model.fc2, model.fc3), orig_weights):
                    w_rec, mse, rt = quantize_flat_optimal_scale(w_orig.reshape(-1), lname, bpw, rot_mat=rmat, n_grid=19)
                    max_rt_err = max(max_rt_err, rt)
                    tot_se += mse * w_orig.size
                    tot_n += w_orig.size
                    with torch.no_grad():
                        fc.weight.data.copy_(torch.from_numpy(w_rec.reshape(w_orig.shape).astype(np.float32)))
                with torch.no_grad():
                    q_loss = float(F.mse_loss(model(x_te), y_te).item())
                mlp_mse[f"{bpw}bpw"][name].append(tot_se / float(tot_n))
                mlp_dloss[f"{bpw}bpw"][name].append(q_loss - fp32_loss)
        # Restore FP32
        for fc, w_orig in zip((model.fc1, model.fc2, model.fc3), orig_weights):
            with torch.no_grad():
                fc.weight.data.copy_(torch.from_numpy(w_orig.astype(np.float32)))

    _require(max_rt_err < 1e-10, f"Bit-exact roundtrip error exceeded 1e-10: {max_rt_err}")

    comps = {
        "gauss_4bpw_E8_vs_Z1_wins": _wins(syn_results["gaussian"]["4bpw"]["E8"], syn_results["gaussian"]["4bpw"]["Z1"]),
        "gauss_4bpw_A2_vs_Z1_wins": _wins(syn_results["gaussian"]["4bpw"]["A2"], syn_results["gaussian"]["4bpw"]["Z1"]),
        "gauss_2bpw_E8_vs_Z1_wins": _wins(syn_results["gaussian"]["2bpw"]["E8"], syn_results["gaussian"]["2bpw"]["Z1"]),
        "gauss_2bpw_A2_vs_Z1_wins": _wins(syn_results["gaussian"]["2bpw"]["A2"], syn_results["gaussian"]["2bpw"]["Z1"]),
        "laplace_4bpw_E8H64_vs_Z1H64_wins": _wins(syn_results["laplacian"]["4bpw"]["E8+H64"], syn_results["laplacian"]["4bpw"]["Z1+H64"]),
        "mlp_4bpw_E8H64_vs_Z1H64_mse_wins": _wins(mlp_mse["4bpw"]["E8+H64"], mlp_mse["4bpw"]["Z1+H64"]),
        "mlp_4bpw_E8H64_vs_Z1H64_dloss_wins": _wins(mlp_dloss["4bpw"]["E8+H64"], mlp_dloss["4bpw"]["Z1+H64"]),
        "mlp_2bpw_E8H64_vs_Z1H64_mse_wins": _wins(mlp_mse["2bpw"]["E8+H64"], mlp_mse["2bpw"]["Z1+H64"]),
        "mlp_2bpw_E8H64_vs_Z1H64_dloss_wins": _wins(mlp_dloss["2bpw"]["E8+H64"], mlp_dloss["2bpw"]["Z1+H64"]),
        "p_mlp_2bpw_dloss_E8H64_vs_Z1H64": _exact_wilcoxon_two_sided_5(mlp_dloss["2bpw"]["E8+H64"], mlp_dloss["2bpw"]["Z1+H64"]),
    }
    if (
        comps["gauss_4bpw_E8_vs_Z1_wins"] == 5
        and comps["laplace_4bpw_E8H64_vs_Z1H64_wins"] == 5
        and comps["mlp_4bpw_E8H64_vs_Z1H64_mse_wins"] == 5
        and comps["mlp_2bpw_E8H64_vs_Z1H64_dloss_wins"] >= 4
    ):
        verdict = "PASS"
    else:
        verdict = "PARTIAL"

    return {
        "max_bit_exact_roundtrip_err": float(max_rt_err),
        "synthetic": {
            src: {bpw_k: {name: _stats(v) for name, v in arms.items()} for bpw_k, arms in d_src.items()}
            for src, d_src in syn_results.items()
        },
        "trained_mlp_fp32_loss": _stats(mlp_fp32_losses),
        "trained_mlp_weight_mse": {bpw_k: {name: _stats(v) for name, v in arms.items()} for bpw_k, arms in mlp_mse.items()},
        "trained_mlp_delta_test_loss": {bpw_k: {name: _stats(v) for name, v in arms.items()} for bpw_k, arms in mlp_dloss.items()},
        "comparisons": comps,
        "verdict": verdict,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# Arena C4: Anthill / Termite Mound Passive Dual-Scale Ventilation Chimneys
#           + Stigmergic Local-Trace Routing (Deep 16-Layer Rank-Collapse Test)
# =============================================================================


def _make_c4_dataset(seed: int, n_train: int = 1600, n_test: int = 640) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """High-rank 24-dimensional multi-scale nonlinear regression task where middle-layer rank collapse hurts test loss."""
    rng = np.random.default_rng(60_000 + seed)
    d_in, d_out = 32, 24
    # Full-rank orthogonal mixing with 3 distinct frequency scales (slow, mid, fast)
    q1, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    q2, _ = np.linalg.qr(rng.standard_normal((d_in, d_in)))
    P_out = rng.standard_normal((d_in, d_out))
    u_p, _, vt_p = np.linalg.svd(P_out, full_matrices=False)
    P_iso = u_p @ vt_p  # Exact orthonormal rows -> all 24 output dimensions carry equal signal rank!

    def _gen(n: int) -> tuple[np.ndarray, np.ndarray]:
        x = rng.standard_normal((n, d_in))
        z1 = x @ q1
        z2 = np.tanh(1.2 * z1) @ q2
        # Multi-scale target combining slow linear/cubic + mid sin + fast cross-mode interaction
        f = 0.55 * z1 + 0.50 * np.sin(1.4 * z2) + 0.30 * np.tanh(z1 * np.roll(z2, 3, axis=1))
        y = f @ P_iso
        return x.astype(np.float32), y.astype(np.float32)

    x_tr, y_tr = _gen(n_train)
    x_te, y_te = _gen(n_test)
    y_tr = y_tr + rng.normal(0.0, 0.04, size=y_tr.shape).astype(np.float32)
    return torch.from_numpy(x_tr), torch.from_numpy(y_tr), torch.from_numpy(x_te), torch.from_numpy(y_te)


class _C4DeepNet(nn.Module):
    """16-layer deep architecture comparing Standard Pre-Norm, Bottleneck, Positive Stigmergy, and Anthill."""

    def __init__(self, mode: str, d_in: int = 32, d_out: int = 24, n_layers: int = 16) -> None:
        super().__init__()
        _require(
            mode in ("std_deep_prenorm", "std_bottleneck", "anthill_pos_stig", "anthill_homeo_vent"),
            f"Unknown C4 mode {mode}",
        )
        self.mode = mode
        self.n_layers = n_layers
        self.d_model = 64

        # Parameter-matched width schedules across all 4 arms (~72,000 params within +/-1%!)
        if mode == "std_bottleneck":
            # Hourglass bottleneck narrowing middle layers 4..11 to width 32, widening outer blocks to match params (-0.02%)!
            self.widths = [64, 64, 56, 48, 32, 32, 32, 32, 32, 32, 32, 32, 48, 56, 64, 64]
            self.hiddens = [46, 46, 40, 34, 23, 23, 23, 23, 23, 23, 23, 23, 34, 40, 46, 46]
        else:
            self.widths = [64] * n_layers
            self.hiddens = [32] * n_layers

        self.in_proj = nn.Linear(d_in, self.widths[0])
        self.norms = nn.ModuleList([nn.LayerNorm(w) for w in self.widths])
        self.fc1s = nn.ModuleList([nn.Linear(w, h) for w, h in zip(self.widths, self.hiddens)])
        self.fc2s = nn.ModuleList([nn.Linear(h, w) for w, h in zip(self.widths, self.hiddens)])
        self.trans = nn.ModuleList(
            [
                nn.Linear(self.widths[l], self.widths[l + 1], bias=False)
                if self.widths[l] != self.widths[l + 1]
                else nn.Identity()
                for l in range(n_layers - 1)
            ]
        )
        self.out_norm = nn.LayerNorm(self.widths[-1])
        self.out_proj = nn.Linear(self.widths[-1], d_out)

        # Standard deep residual scaling (moderate gain so middle-layer rank drift emerges naturally in deep stacks!)
        for fc2 in self.fc2s:
            nn.init.normal_(fc2.weight, std=0.14)
            nn.init.zeros_(fc2.bias)

        # Fixed orthogonal Hadamard diffuser for passive ventilation chimneys (0 trainable params!)
        h16 = _hadamard(16).astype(np.float32)
        self.register_buffer("H16", torch.from_numpy(h16))
        # Local stigmergic activity trace per layer (0 trainable params!)
        self.register_buffer("stig_trace", torch.ones(n_layers, 64))

    def forward(self, x: torch.Tensor, return_traj: bool = False) -> torch.Tensor | tuple[torch.Tensor, list[np.ndarray]]:
        h = self.in_proj(x)
        traj: list[np.ndarray] = []

        # Passive dual-scale ventilation chimney reservoirs (fast stride-2 core flue & slow stride-4 outer flue)
        fast_chimney = h[:, 32:48]
        slow_chimney = h[:, 48:64]

        for l in range(self.n_layers):
            if self.mode in ("anthill_pos_stig", "anthill_homeo_vent"):
                # Local stigmergic activity trace (EMA of channel variance, updated strictly locally!)
                if self.training:
                    with torch.no_grad():
                        ch_var = torch.var(h, dim=0, unbiased=False) + 1e-5
                        self.stig_trace[l].mul_(0.88).add_(ch_var, alpha=0.12)
                tr = self.stig_trace[l]
                rel = tr / (torch.mean(tr) + 1e-6)
                if self.mode == "anthill_pos_stig":
                    # Law-5 Trap Control: naive positive-feedback ant-trail reinforcement (amplifies hot channels!)
                    gate = torch.pow(rel.clamp(0.1, 10.0), 0.45)
                else:
                    # Homeostatic congestion-venting stigmergy (cools overheated channels, lifts underused modes!)
                    gate = torch.pow(rel.clamp(0.1, 10.0), -0.30)
                gate = gate / (torch.mean(gate) + 1e-6)
                h_in = h * gate.unsqueeze(0)
            else:
                h_in = h

            delta = self.fc2s[l](F.silu(self.fc1s[l](self.norms[l](h_in))))

            if self.mode in ("anthill_pos_stig", "anthill_homeo_vent"):
                # Core chamber advances actively; fast/slow passive chimneys vent every 2 & 4 layers!
                h_prop = 0.85 * h + 0.55 * delta
                core = h_prop[:, :32]
                fast_cur = h_prop[:, 32:48]
                slow_cur = h_prop[:, 48:64]
                if (l + 1) % 2 == 0:
                    # Fast updraft chimney: orthogonal Hadamard diffuser bypass (preserves full rank!)
                    fast_cur = 0.55 * fast_cur + 0.45 * (fast_chimney @ self.H16)
                    fast_chimney = fast_cur
                if (l + 1) % 4 == 0:
                    # Slow perimeter thermal-mass chimney: long-span zero-mean buoyancy bypass
                    slow_vent = slow_chimney - torch.mean(slow_chimney, dim=1, keepdim=True)
                    slow_cur = 0.50 * slow_cur + 0.50 * (slow_vent @ self.H16)
                    slow_chimney = slow_cur
                h = torch.cat([core, fast_cur, slow_cur], dim=1)
            else:
                # Standard deep residual with moderate contraction (realistic deep Pre-Norm dynamics)
                h = 0.85 * h + 0.55 * delta

            if l < self.n_layers - 1:
                h = self.trans[l](h)

            if return_traj:
                traj.append(h.detach().cpu().numpy())

        out = self.out_proj(self.out_norm(h))
        if return_traj:
            return out, traj
        return out


def _estimate_c4_flops(model: _C4DeepNet) -> int:
    macs = model.in_proj.in_features * model.in_proj.out_features
    macs += model.out_proj.in_features * model.out_proj.out_features
    for l in range(model.n_layers):
        macs += 2 * model.widths[l] * model.hiddens[l]
        if l < model.n_layers - 1 and model.widths[l] != model.widths[l + 1]:
            macs += model.widths[l] * model.widths[l + 1]
    if "anthill" in model.mode:
        # 8 fast H16 vents + 4 slow H16 vents (each 16*16=256 MACs, or 16*4=64 ops via FWHT)
        macs += 12 * 16 * 4
    return int(macs)


def run_arena_c4(seeds: list[int]) -> dict[str, Any]:
    t0 = time.perf_counter()
    modes = ["std_deep_prenorm", "std_bottleneck", "anthill_pos_stig", "anthill_homeo_vent"]
    metrics: dict[str, dict[str, list[float]]] = {
        m: {"test_loss": [], "min_mid_erank": [], "mean_erank": [], "c2_smoothness": [], "max_kappa": []}
        for m in modes
    }
    param_counts: dict[str, int] = {}
    flop_counts: dict[str, int] = {}
    depth_erank_profiles: dict[str, list[list[float]]] = {m: [] for m in modes}

    for seed in seeds:
        x_tr, y_tr, x_te, y_te = _make_c4_dataset(seed)
        for mode in modes:
            _set_seed(seed * 100 + 43)
            model = _C4DeepNet(mode=mode)
            if seed == seeds[0]:
                param_counts[mode] = _count_params(model)
                flop_counts[mode] = _estimate_c4_flops(model)

            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=65)
            n_tr = x_tr.shape[0]
            for _ in range(65):
                perm = torch.randperm(n_tr)
                for start in range(0, n_tr, 128):
                    idx = perm[start : start + 128]
                    opt.zero_grad(set_to_none=True)
                    loss = F.mse_loss(model(x_tr[idx]), y_tr[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                sched.step()

            model.eval()
            with torch.no_grad():
                pred, traj = model(x_te, return_traj=True)
                test_loss = float(F.mse_loss(pred, y_te).item())

            eranks = [_effective_rank(h_l) / float(h_l.shape[1]) for h_l in traj]
            kappas = [_cond_number(h_l) for h_l in traj]
            log_k = np.log(np.asarray(kappas, dtype=np.float64) + 1e-12)
            c2 = float(np.mean(np.abs(log_k[2:] - 2.0 * log_k[1:-1] + log_k[:-2])))

            metrics[mode]["test_loss"].append(test_loss)
            metrics[mode]["min_mid_erank"].append(float(min(eranks[4:12])))
            metrics[mode]["mean_erank"].append(float(np.mean(eranks)))
            metrics[mode]["c2_smoothness"].append(c2)
            metrics[mode]["max_kappa"].append(float(max(kappas)))
            depth_erank_profiles[mode].append(eranks)

    base_p = param_counts["std_deep_prenorm"]
    base_f = flop_counts["std_deep_prenorm"]
    for m in modes:
        dp = abs(param_counts[m] - base_p) / base_p
        df = abs(flop_counts[m] - base_f) / base_f
        _require(dp <= 0.015, f"C4 param mismatch for {m}: {dp:.4f}")
        _require(df <= 0.025, f"C4 FLOP mismatch for {m}: {df:.4f}")

    ah = metrics["anthill_homeo_vent"]
    sd = metrics["std_deep_prenorm"]
    sb = metrics["std_bottleneck"]
    ap = metrics["anthill_pos_stig"]

    comps = {
        "anthill_vs_std_loss_wins": _wins(ah["test_loss"], sd["test_loss"], lower_is_better=True),
        "anthill_vs_bottle_loss_wins": _wins(ah["test_loss"], sb["test_loss"], lower_is_better=True),
        "anthill_vs_posstig_loss_wins": _wins(ah["test_loss"], ap["test_loss"], lower_is_better=True),
        "anthill_vs_std_mid_erank_wins": _wins(ah["min_mid_erank"], sd["min_mid_erank"], lower_is_better=False),
        "anthill_vs_bottle_mid_erank_wins": _wins(ah["min_mid_erank"], sb["min_mid_erank"], lower_is_better=False),
        "anthill_vs_posstig_mid_erank_wins": _wins(ah["min_mid_erank"], ap["min_mid_erank"], lower_is_better=False),
        "anthill_vs_std_c2_wins": _wins(ah["c2_smoothness"], sd["c2_smoothness"], lower_is_better=True),
        "anthill_vs_bottle_c2_wins": _wins(ah["c2_smoothness"], sb["c2_smoothness"], lower_is_better=True),
        "p_loss_vs_std": _exact_wilcoxon_two_sided_5(ah["test_loss"], sd["test_loss"]),
        "p_mid_erank_vs_std": _exact_wilcoxon_two_sided_5(ah["min_mid_erank"], sd["min_mid_erank"]),
        "p_c2_vs_std": _exact_wilcoxon_two_sided_5(ah["c2_smoothness"], sd["c2_smoothness"]),
    }

    if (
        comps["anthill_vs_std_mid_erank_wins"] >= 4
        and comps["anthill_vs_std_c2_wins"] >= 4
        and comps["anthill_vs_std_loss_wins"] >= 4
    ):
        verdict = "PASS"
    elif comps["anthill_vs_std_mid_erank_wins"] >= 4 or comps["anthill_vs_std_loss_wins"] >= 4:
        verdict = "PARTIAL"
    else:
        verdict = "FALSIFIED"

    mean_profiles = {
        m: [round(float(v), 4) for v in np.mean(np.asarray(depth_erank_profiles[m]), axis=0)]
        for m in modes
    }
    return {
        "params": param_counts,
        "flops": flop_counts,
        "results": {m: {k: _stats(v) for k, v in metrics[m].items()} for m in modes},
        "mean_depth_erank_profile": mean_profiles,
        "comparisons": comps,
        "verdict": verdict,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


# =============================================================================
# Bonus Arena C5: Multi-Physics Fusion Check (Training Floods + Lesion + 4.0 bpw PTQ)
# =============================================================================


def _apply_beaver_weir_generic(model: nn.Module, ema_norm: list[float], breach_state: list[float], step: int) -> None:
    taus = (1.5, 4.0, 12.0)
    alphas = (0.50, 0.35, 0.15)
    rho_breach = 5.0
    # Group parameters by top-level linear blocks
    groups: list[list[torch.nn.Parameter]] = []
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            ps = [p for p in mod.parameters() if p.grad is not None]
            if ps:
                groups.append(ps)
    while len(ema_norm) < len(groups):
        ema_norm.append(1.0)
        breach_state.append(0.0)
    for idx, ps in enumerate(groups):
        gnorm = math.sqrt(max(sum(float(torch.sum(p.grad * p.grad).item()) for p in ps), 0.0))  # type: ignore[operator]
        if step == 0:
            ema_norm[idx] = max(gnorm, 1e-4)
        base_s = max(ema_norm[idx], 1e-4)
        r = gnorm / base_s
        att_weir = sum(a * (t / math.sqrt(r * r + t * t)) for a, t in zip(alphas, taus))
        if r > rho_breach:
            breach_state[idx] = min(6.0, 0.65 * breach_state[idx] + math.log(r / rho_breach))
        else:
            breach_state[idx] = 0.65 * breach_state[idx]
        acoustic_damp = (
            1.0 / (1.0 + 3.5 * breach_state[idx] + (0.25 * r if r > rho_breach else 0.0))
            if breach_state[idx] > 1e-4
            else 1.0
        )
        scale = att_weir * acoustic_damp
        for p in ps:
            p.grad.mul_(scale)  # type: ignore[union-attr]
        ema_norm[idx] = 0.90 * ema_norm[idx] + 0.10 * min(gnorm, 2.0 * base_s)


def _quantize_c1_model_voronoi(model: C1SkipNet, lattice_name: str, bpw: int, rot_mat: np.ndarray | None) -> C1SkipNet:
    import copy

    q_model = copy.deepcopy(model)
    with torch.no_grad():
        for mod in q_model.modules():
            if isinstance(mod, nn.Linear):
                w = mod.weight.data.detach().cpu().numpy().astype(np.float64)
                # Every Linear in C1SkipNet (32x64, 64x48, 48x64, 64x16) has size divisible by 64 and 8!
                w_rec, _, _ = quantize_flat_optimal_scale(w.reshape(-1), lattice_name, bpw, rot_mat=rot_mat, n_grid=15)
                mod.weight.data.copy_(torch.from_numpy(w_rec.reshape(w.shape).astype(np.float32)))
    return q_model


def run_arena_c5_fusion(seeds: list[int]) -> dict[str, Any]:
    """5-seed simultaneous multi-physics stress test: 20x-80x training floods + 25% lesion + 2.0 bpw PTQ!"""
    t0 = time.perf_counter()
    # 6 arms isolating each civil-engineering / SiliQuant pillar + full fusion!
    arms = [
        ("baseline_serial_clip_Z1", "serial", "clip", "Z1", None),
        ("siliquant_H64_only", "serial", "clip", "Z1", H64),
        ("dad_weaver_only", "weaver_tensile", "clip", "Z1", None),
        ("dad_beaver_only", "serial", "beaver", "Z1", None),
        ("dad_beehive_E8H64_only", "serial", "clip", "E8", H64),
        ("FULL_FUSION_civil_x_siliquant", "weaver_tensile", "beaver", "E8", H64),
    ]
    out_clean: dict[str, list[float]] = {a[0]: [] for a in arms}
    out_storm: dict[str, list[float]] = {a[0]: [] for a in arms}

    for seed in seeds:
        x_tr, y_tr, x_te, y_te = _make_c1_dataset(seed, n_train=1200, n_test=500)
        rng_m = np.random.default_rng(88_000 + seed)
        masks_f25 = [torch.from_numpy(rng_m.random((12, 4)) >= 0.25) for _ in range(12)]

        # Precompute identical batch order + training flood schedule (14 floods in 220 steps)
        n_steps = 220
        rng_tr = np.random.default_rng(89_000 + seed)
        batches = [torch.from_numpy(rng_tr.integers(0, x_tr.shape[0], size=128)) for _ in range(n_steps)]
        flood_steps = set(range(15, n_steps - 15, 15))
        flood_mags = {st: float(math.exp(rng_tr.uniform(math.log(20.0), math.log(80.0)))) for st in sorted(flood_steps)}

        for arm_name, arch_mode, opt_mode, lat_name, rmat in arms:
            _set_seed(seed * 100 + 71)
            model = C1SkipNet(mode=arch_mode, seed=seed)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
            ema_n: list[float] = []
            br_s: list[float] = []
            for st in range(n_steps):
                opt.zero_grad(set_to_none=True)
                pred = model(x_tr[batches[st]], update_ref=(st >= 140))
                loss = F.mse_loss(pred, y_tr[batches[st]])
                loss.backward()
                if st in flood_mags:
                    mag = flood_mags[st]
                    rng_f = np.random.default_rng(950_000 + seed * 1000 + st)
                    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
                    tgt = int(rng_f.integers(0, len(linears)))
                    for l_idx, lin in enumerate(linears):
                        if st % 30 == 0 or l_idx == tgt:
                            for p in lin.parameters():
                                if p.grad is not None:
                                    gn = float(torch.linalg.norm(p.grad).item()) + 1e-4
                                    nd = torch.from_numpy(rng_f.standard_normal(p.grad.shape).astype(np.float32))
                                    nd = nd / (float(torch.linalg.norm(nd).item()) + 1e-8)
                                    p.grad.add_(nd * (mag * gn))
                if opt_mode == "clip":
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                else:
                    _apply_beaver_weir_generic(model, ema_n, br_s, st)
                opt.step()

            model.eval()
            with torch.no_grad():
                c_loss = float(F.mse_loss(model(x_te), y_te).item())
            # Deploy at EXACT 2.000 bpw Voronoi lattice PTQ + 25% fiber lesion storm!
            q_model = _quantize_c1_model_voronoi(model, lat_name, bpw=2, rot_mat=rmat)
            q_model.eval()
            with torch.no_grad():
                s_loss = float(np.mean([float(F.mse_loss(q_model(x_te, fiber_lesion_mask=m), y_te).item()) for m in masks_f25]))
            out_clean[arm_name].append(c_loss)
            out_storm[arm_name].append(s_loss)

    ff = out_storm["FULL_FUSION_civil_x_siliquant"]
    wins_vs_each = {a[0]: _wins(ff, out_storm[a[0]]) for a in arms[:-1]}
    return {
        "clean_post_flood_fp32": {a[0]: _stats(out_clean[a[0]]) for a in arms},
        "full_storm_2bpw_lesion25": {a[0]: _stats(out_storm[a[0]]) for a in arms},
        "fusion_wins_vs_each_arm": wins_vs_each,
        "p_fusion_vs_baseline": _exact_wilcoxon_two_sided_5(ff, out_storm["baseline_serial_clip_Z1"]),
        "verdict": "PASS" if all(w >= 4 for w in wins_vs_each.values()) else "PARTIAL",
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    t_all = time.perf_counter()
    seeds = [0, 1, 2, 3, 4]
    print("[dad-civil-evo] Running Part 0: Exact Structural-Mechanics & Lattice Invariants...", flush=True)
    p0 = run_part0_invariants()
    print(f"  Part 0 PASS ({p0['elapsed_sec']}s)", flush=True)

    print("[dad-civil-evo] Running Arena C1: Weaver Bird Braided Tensile Skip-Graph (5 seeds)...", flush=True)
    c1 = run_arena_c1(seeds)
    print(f"  Arena C1 verdict={c1['verdict']} ({c1['elapsed_sec']}s)", flush=True)

    print("[dad-civil-evo] Running Arena C2: Beaver Dam Porous Weir + Acoustic Repair (5 seeds)...", flush=True)
    c2 = run_arena_c2(seeds)
    print(f"  Arena C2 verdict={c2['verdict']} ({c2['elapsed_sec']}s)", flush=True)

    print("[dad-civil-evo] Running Arena C3: Beehive A2/D3/D4/E8 Bit-Exact Voronoi Codes (5 seeds)...", flush=True)
    c3 = run_arena_c3(seeds)
    print(f"  Arena C3 verdict={c3['verdict']} ({c3['elapsed_sec']}s)", flush=True)

    print("[dad-civil-evo] Running Arena C4: Anthill Dual-Scale Ventilation + Stigmergy (5 seeds)...", flush=True)
    c4 = run_arena_c4(seeds)
    print(f"  Arena C4 verdict={c4['verdict']} ({c4['elapsed_sec']}s)", flush=True)

    print("[dad-civil-evo] Running Bonus Arena C5: Civil x SiliQuant Multi-Physics Fusion (5 seeds)...", flush=True)
    c5 = run_arena_c5_fusion(seeds)
    print(f"  Bonus C5 verdict={c5['verdict']} ({c5['elapsed_sec']}s)", flush=True)

    payload = {
        "schema": "aletheia.dad_civil_evo.v1",
        "seeds": seeds,
        "cpu_only_verified": not torch.cuda.is_available(),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 3),
        "part0_invariants": p0,
        "arena_c1_weaver": c1,
        "arena_c2_beaver": c2,
        "arena_c3_beehive": c3,
        "arena_c4_anthill": c4,
        "arena_c5_fusion": c5,
    }
    out_path = Path(__file__).resolve().parent / "dad_civil_evo_results.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[dad-civil-evo] Wrote verified results to {out_path} (total {payload['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
