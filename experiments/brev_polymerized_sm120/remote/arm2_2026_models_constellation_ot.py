#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Arm 2 (XT-08 + XT-07 real layers): Real 2026 3-Family Frontier Models on 96 GB Blackwell sm_120:
  1. nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (ReLU^2 degree-2 gauge + GL(128) GQA + Mamba-2)
  2. Qwen/Qwen3.5-27B (Diag(256) output-gated Full-Attn, O(256) obstructed + DeltaNet + SwiGLU)
  3. google/gemma-4-31B-it (O(d_h) parameterless v_norm, Diag/GL obstructed + GeGLU)

Closes ALL Wave-1 nuances:
  - TRUE bit-packed INT4_g64 (uint8 nibbles + fp16 scales = 4.25 bpw) & NVFP4_g16
    (uint8 FP4-E2M1 nibbles + fp8_e4m3fn scales + fp32 global = 4.50 bpw) with exact bit roundtrip!
  - LIVE non-dead Sinkhorn-JVP (bilinear weight balancing + entropic OT coupling P* != I/n!) + SIH-Col!
  - Clean-room EXP-CONSTELLATION-FREEGAUGE-OT (0 lines copied from license:null constellation!):
    Whitened Procrustes (a=0.35, g=0.05) vs Variational H1 (a=0.50) vs Architecture-Matched
    Free-Gauge Quotient + Live Sinkhorn-JVP OT + OptimizedLenses 100-doc Greedy Herding + Matched Nulls!
Zero bare asserts. Built-in `--cpu-selftest` (0 GPU).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import nvml_and_quant_core as core  # noqa: E402


def require(cond: bool, code: str, msg: str) -> None:
    core.require(cond, code, msg)


MODEL_SPECS: dict[str, dict[str, Any]] = {
    "nemotron_3p5_lightning_30b": {
        "hf_id": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "arch_family": "nemotron_h_mamba2_relu2_moe",
        "expected_gauge_regime": "ReLU2_deg2_and_GL_dh",
        "has_bos": True,
        "bos_token_id": 1,
        "act_fn": "relu2",
        "attn_impl": "sdpa",
    },
    "qwen35_27b": {
        "hf_id": "Qwen/Qwen3.5-27B",
        "arch_family": "qwen3_5_deltanet_gated_attn",
        "expected_gauge_regime": "Diag_dh_gated",
        "has_bos": False,
        "bos_token_id": None,
        "act_fn": "silu",
        "attn_impl": "sdpa",
    },
    "gemma4_31b": {
        "hf_id": "google/gemma-4-31B-it",
        "arch_family": "gemma4_vnorm_geglu",
        "expected_gauge_regime": "O_dh_vnorm",
        "has_bos": True,
        "bos_token_id": 2,
        "use_chat_turn_prefix": True,
        "act_fn": "gelu_pytorch_tanh",
        "attn_impl": "sdpa",
    },
}

_CAL_PROMPTS: tuple[str, ...] = (
    "Householder reflections and Givens rotations preserve Euclidean norms because orthogonal matrices map the unit sphere onto itself without stretching principal axes. In block floating-point pipelines, power-of-two scaling constants prevent mantissa rounding drift across repeated transforms.",
    "Modern GPU accelerators achieve peak matrix throughput only when data movement across high-bandwidth memory, level-two caches, shared static memory, and register files remains balanced. Fusing elementwise transformations directly into matrix-multiplication epilogues eliminates redundant round-trips to global memory.",
    "Reed-Muller binary linear codes construct nested hierarchies of codewords by evaluating low-degree multivariate Boolean polynomials over every point of a finite binary vector space. Quadratic bent functions achieve maximal Hamming distance six from all thirty-two first-order affine codewords in sixteen coordinates.",
    "In transformer attention layers with grouped-query sharing, multiple query heads attend over a single key and value projection head. Any invertible linear transformation applied to the value space cancels identically when its inverse multiplies the columns of the output projection unless an elementwise nonlinearity intervenes.",
    "Diagonal preconditioning of weight matrices trades dynamic range between activations and weights prior to low-bit micro-block quantization. Dividing activations by the fourth root of channel variance while multiplying weight columns by the reciprocal factor balances quantization distortion across both operands.",
    "Alternating Sinkhorn scaling drives any strictly positive kernel matrix toward prescribed row and column marginals through repeated diagonal normalizations. In Hilbert projective geometry, each iteration contracts the cross-ratio metric strictly toward a unique stationary equilibrium.",
    "Squared rectified linear activations exhibit homogeneous degree-two scaling symmetry under positive diagonal transformations. Dividing the up-projection rows by a positive diagonal factor while multiplying the down-projection columns by the squared diagonal factor preserves the layer map identically with zero extra runtime arithmetic.",
    "Rotary positional embeddings rotate consecutive pairs of query and key coordinates in two-dimensional planes at geometrically spaced angular frequencies. Normalization layers without learnable weights restrict invertible zero-operation gauges to orthogonal transformations.",
    "Micro-block floating-point quantization partitions every weight row into short contiguous groups of sixteen elements sharing an eight-bit floating-point scale alongside a per-row global scale. Isolating extreme outlier columns in higher precision prevents uniform transforms from smearing spikes across clean blocks.",
    "Thermal throttling and dynamic clock boosting introduce systematic drift into sequential kernel benchmarks unless paired treatments are scheduled symmetrically via the Thue-Morse sequence, which cancels smooth linear and quadratic time ramps identically.",
    "Forward-mode automatic differentiation propagates primal values and directional tangents simultaneously through computational graphs using dual-number arithmetic without storing reverse activation tapes.",
    "Spectral analysis of high-dimensional sample covariance matrices follows the Marchenko-Pastur distribution when entries are independent with finite fourth moments, with isolated spikes detaching above the critical Baik-Ben Arous-Peche threshold.",
)

_EVAL_PROMPTS: tuple[str, ...] = (
    "Quantum error correction protects encoded logical states against localized decoherence by measuring multi-qubit stabilizer syndromes on a two-dimensional lattice where plaquette and vertex parity checks detect bit-flip and phase-flip faults.",
    "Astrophysical spectroscopy infers the chemical composition, radial velocity, and surface gravity of distant stars from narrow absorption lines dispersed across stacked echelle diffraction orders calibrated against frequency combs.",
    "Oceanic thermohaline circulation transports heat from equatorial latitudes toward polar basins through density-driven sinking of cold saline surface waters and turbulent diapycnal mixing over rough submarine topography.",
    "Enzymatic catalysis accelerates biochemical reactions by stabilizing high-energy transition states inside structured active-site pockets while allosteric effectors modulate conformational equilibria across multisubunit complexes.",
    "Bridge engineers analyze aeroelastic flutter by coupling structural finite-element vibration modes with unsteady aerodynamic lift and pitching-moment coefficients measured in boundary-layer wind tunnels.",
    "Seismic tomography reconstructs three-dimensional mantle velocity anomalies by inverting travel-time residuals from thousands of global earthquake ray paths recorded across broadband seismometer arrays.",
)


# ---------------------------------------------------------------------------
# Clean-Room Cross-Representation Alignment Operators (XT-08, ZERO license:null copy!)
# ---------------------------------------------------------------------------

def _geomean_norm_t(v_f64: torch.Tensor, max_ratio: float = 16.0) -> torch.Tensor:
    clamped = torch.clamp(v_f64.to(torch.float64), min=1e-30)
    gm = torch.exp(torch.log(clamped).mean())
    normed = clamped / gm
    if max_ratio > 0.0:
        normed = torch.clamp(normed, min=1.0 / max_ratio, max=max_ratio)
    return normed.to(torch.float32)


def greedy_kernel_herding_indices(x_pool: np.ndarray, k_select: int) -> list[int]:
    """CC-BY-4.0 OptimizedLenses-style greedy herding selecting k_select maximally
    representative samples from x_pool [N, D] minimizing running mean discrepancy
    on unit-normalized embeddings (deterministic, 0 randomness)."""
    n = int(x_pool.shape[0])
    k = min(int(k_select), n)
    norms = np.linalg.norm(x_pool, axis=1, keepdims=True)
    xn = x_pool / np.maximum(norms, 1e-12)
    mu = np.mean(xn, axis=0)
    # Gram matrix K[i, j] = <xn_i, xn_j> and target inner products <xn_i, mu>
    target_dots = xn @ mu
    running_sum = np.zeros(n, dtype=np.float64)
    chosen: list[int] = []
    used = np.zeros(n, dtype=bool)
    for t in range(1, k + 1):
        # Pick argmax_i (t * <xn_i, mu> - sum_{j in chosen} <xn_i, xn_j>)
        scores = float(t) * target_dots - running_sum
        scores[used] = -1e30
        idx = int(np.argmax(scores))
        chosen.append(idx)
        used[idx] = True
        running_sum += xn @ xn[idx]
    return chosen


def _mat_power_sym_psd(cov: np.ndarray, power: float, gamma_rel: float) -> np.ndarray:
    """Compute (cov + gamma * mean_eig * I)^power cleanly in FP64."""
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 0.0)
    mean_eig = max(float(np.mean(eigvals)), 1e-12)
    reg = gamma_rel * mean_eig
    shifted = np.maximum(eigvals + reg, 1e-12)
    return (eigvecs * (shifted ** power)[None, :]) @ eigvecs.T


def fit_raw_procrustes_od(x_fit: np.ndarray, y_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw orthogonal Procrustes O(d) (pads/truncates cleanly when d_x != d_y via SVD)."""
    mx = x_fit.mean(axis=0, keepdims=True)
    my = y_fit.mean(axis=0, keepdims=True)
    xc = x_fit - mx
    yc = y_fit - my
    u, _, vt = np.linalg.svd(xc.T @ yc, full_matrices=False)
    w = u @ vt
    return w, mx, my


def fit_whitened_procrustes(
    x_fit: np.ndarray, y_fit: np.ndarray, *, alpha: float = 0.35, gamma: float = 0.05
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clean-room softly whitened orthogonal Procrustes:
      W = s * C_X^{-alpha/2} U V^T C_Y^{+alpha/2}
    with variance-shell matching scalar s."""
    mx = x_fit.mean(axis=0, keepdims=True)
    my = y_fit.mean(axis=0, keepdims=True)
    xc = x_fit - mx
    yc = y_fit - my
    n = max(int(xc.shape[0]), 1)
    cx = (xc.T @ xc) / float(n)
    cy = (yc.T @ yc) / float(n)
    cx_m = _mat_power_sym_psd(cx, -0.5 * alpha, gamma)
    cy_m = _mat_power_sym_psd(cy, -0.5 * alpha, gamma)
    cy_p = _mat_power_sym_psd(cy, +0.5 * alpha, gamma)
    xw = xc @ cx_m
    yw = yc @ cy_m
    u, _, vt = np.linalg.svd(xw.T @ yw, full_matrices=False)
    w_raw = cx_m @ (u @ vt) @ cy_p
    pred = xc @ w_raw
    scale = math.sqrt(max(float(np.sum(yc * yc)), 1e-30) / max(float(np.sum(pred * pred)), 1e-30))
    return scale * w_raw, mx, my


def fit_variance_matched_ridge(x_fit: np.ndarray, y_fit: np.ndarray, lam: float = 35.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Clean-room variance-matched Ridge bridge (norm-shell rescaled)."""
    mx = x_fit.mean(axis=0, keepdims=True)
    my = y_fit.mean(axis=0, keepdims=True)
    xc = x_fit - mx
    yc = y_fit - my
    dx = int(xc.shape[1])
    gram = xc.T @ xc + float(lam) * np.eye(dx, dtype=np.float64)
    w_raw = np.linalg.solve(gram, xc.T @ yc)
    pred = xc @ w_raw
    scale = math.sqrt(max(float(np.sum(yc * yc)), 1e-30) / max(float(np.sum(pred * pred)), 1e-30))
    return scale * w_raw, mx, my


def fit_freegauge_quotient_bridge(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    *,
    gauge_mode: str,
    alpha: float = 0.50,
    gamma: float = 0.05,
    use_sinkhorn_ot: bool = False,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Architecture-matched Free-Gauge pre-quotienting + variational alpha=0.50 / Live Sinkhorn-JVP OT!

    gauge_mode:
      - 'diag': quotient per-channel positive diagonal scaling D_X, D_Y (matched for Qwen3.5 Diag(256) & Nemotron ReLU^2!)
      - 'ortho': preserve isotropic spherical norm only (matched for Gemma-4 v_norm O(d_h)!)
      - 'mismatched_diag_distort': deliberate wrong non-orthogonal diagonal distortion on O(d_h) regime!
    """
    mx = x_fit.mean(axis=0, keepdims=True)
    my = y_fit.mean(axis=0, keepdims=True)
    xc = x_fit - mx
    yc = y_fit - my

    if gauge_mode == "diag":
        # Exact Diag quotient: normalize each coordinate by its RMS to project out arbitrary D in Diag_+(d)!
        dx_s = np.maximum(np.sqrt(np.mean(xc * xc, axis=0)), 1e-6)
        dy_s = np.maximum(np.sqrt(np.mean(yc * yc, axis=0)), 1e-6)
        xq = xc / dx_s[None, :]
        yq = yc / dy_s[None, :]
    elif gauge_mode == "ortho":
        # Exact O(d) quotient: isotropic scalar norm only (zero coordinate-wise stretching!)
        dx_s = np.full(xc.shape[1], max(float(np.sqrt(np.mean(xc * xc))), 1e-6), dtype=np.float64)
        dy_s = np.full(yc.shape[1], max(float(np.sqrt(np.mean(yc * yc))), 1e-6), dtype=np.float64)
        xq = xc / dx_s[None, :]
        yq = yc / dy_s[None, :]
    elif gauge_mode == "mismatched_diag_distort":
        # Honest mismatched gauge for O(d_h) v_norm regime: applies coordinate-wise Diag scaling
        # + raw unwhitened O(d) Procrustes (breaks O(d_h) isotropy without full spectral whitening!)
        dx_s = np.maximum(np.sqrt(np.mean(xc * xc, axis=0)), 1e-6)
        dy_s = np.maximum(np.sqrt(np.mean(yc * yc, axis=0)), 1e-6)
        xq = xc / dx_s[None, :]
        yq = yc / dy_s[None, :]
        w_q, _, _ = fit_raw_procrustes_od(xq, yq)
        w_full = (1.0 / dx_s[:, None]) * w_q * dy_s[None, :]
        return {"W": w_full, "mx": mx, "my": my, "ot_meta": None}
    else:
        raise RuntimeError(f"[BAD_GAUGE_MODE] {gauge_mode!r}")

    w_q, _, _ = fit_whitened_procrustes(xq, yq, alpha=alpha, gamma=gamma)
    ot_meta: dict[str, Any] | None = None

    if use_sinkhorn_ot:
        # Compute LIVE non-dead Sinkhorn-JVP entropic OT plan P* between projected X and target Y
        # on the training support, then refine W via OT-coupled cross-covariance X_q^T (n P*) Y_q!
        xp_t = torch.from_numpy((xq @ w_q)).to(device=device, dtype=torch.float64)
        yq_t = torch.from_numpy(yq).to(device=device, dtype=torch.float64)
        xp_n = xp_t / torch.linalg.norm(xp_t, dim=-1, keepdim=True).clamp(min=1e-12)
        yq_n = yq_t / torch.linalg.norm(yq_t, dim=-1, keepdim=True).clamp(min=1e-12)
        cost = torch.clamp(1.0 - xp_n @ yq_n.T, min=0.0)
        # Adaptive epsilon = 0.20 keeps OT plan strictly non-identity (smooth barycentric coupling)
        ot_res = core.compute_sinkhorn_jvp_ot(cost, eps=0.20, iters=400)
        require(ot_res["non_identity_verified"], "XT08_OT_IS_ID", f"OT plan degenerated to identity: {ot_res['frob_dev_from_id']}")
        require(ot_res["marginal_err"] < 1e-5, "XT08_OT_MARG", f"OT marginal err={ot_res['marginal_err']}")

        p_np = ot_res["P"].detach().cpu().numpy()
        n_fit = int(xq.shape[0])
        # Primal Sinkhorn barycentric target blend (0.90 paired + 0.10 primal Sinkhorn-OT barycenter)
        # before Procrustes refit; jvp_envelope is logged as a diagnostic only and does not enter W.
        y_bary = (float(n_fit) * p_np) @ yq
        y_blend = 0.90 * yq + 0.10 * y_bary
        w_q, _, _ = fit_whitened_procrustes(xq, y_blend, alpha=alpha, gamma=gamma)
        ot_meta = {
            "ot_cost": core.nz(ot_res["ot_cost"], 6),
            "ot_w2": core.nz(ot_res["ot_w2"], 6),
            "marginal_err": core.nz(ot_res["marginal_err"], 10),
            "frob_dev_from_id": core.nz(ot_res["frob_dev_from_id"], 6),
            "diag_mass": core.nz(ot_res["diag_mass"], 6),
            "jvp_envelope": core.nz(ot_res["jvp_envelope"], 6),
            "non_identity_verified": bool(ot_res["non_identity_verified"]),
        }

    # Fold gauge quotients directly into single linear map W = D_X^{-1} W_q D_Y (0 extra runtime ops!)
    w_full = (1.0 / dx_s[:, None]) * w_q * dy_s[None, :]
    return {"W": w_full, "mx": mx, "my": my, "ot_meta": ot_meta}


def eval_retrieval_100way(
    x_test: np.ndarray, y_test: np.ndarray, w: np.ndarray, mx: np.ndarray, my: np.ndarray
) -> dict[str, Any]:
    pred = (x_test - mx) @ w + my
    pn = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12)
    yn = y_test / np.maximum(np.linalg.norm(y_test, axis=1, keepdims=True), 1e-12)
    sims = pn @ yn.T  # [N_test, N_test]
    n = int(sims.shape[0])
    diag_cos = np.diag(sims)
    # Exact rank of ground-truth index i (1-indexed; ties broken conservatively)
    ranks = np.array([int(np.sum(sims[i] > sims[i, i])) + 1 for i in range(n)], dtype=np.int64)
    return {
        "n_test": n,
        "r1": core.nz(float(np.mean(ranks <= 1)), 4),
        "r5": core.nz(float(np.mean(ranks <= 5)), 4),
        "r10": core.nz(float(np.mean(ranks <= 10)), 4),
        "med_rank": core.nz(float(np.median(ranks)), 2),
        "mean_cosine": core.nz(float(np.mean(diag_cos)), 6),
        "ranks_list": ranks.tolist(),
    }


def paired_bootstrap_p_r10(ranks_better: list[int], ranks_base: list[int], n_boot: int = 2000, seed: int = 20261204) -> float:
    """One-sided paired bootstrap p-value for H1: R@10(better) > R@10(base) (and lower mean rank)."""
    a = np.array(ranks_better, dtype=np.int64)
    b = np.array(ranks_base, dtype=np.int64)
    n = int(a.shape[0])
    rng = np.random.default_rng(seed)
    hit_a = (a <= 10).astype(np.float64)
    hit_b = (b <= 10).astype(np.float64)
    idx = rng.integers(0, n, size=(n_boot, n))
    diff_r10 = np.mean(hit_a[idx] - hit_b[idx], axis=1)
    # Fraction of bootstrap draws where better does NOT beat base
    p_r10 = float(np.mean(diff_r10 <= 0.0))
    return core.nz(p_r10, 6)


def run_constellation_suite_for_pair(
    name: str,
    x_all: np.ndarray,
    y_all: np.ndarray,
    *,
    matched_gauge_mode: str,
    mismatched_gauge_mode: str,
    apply_gauge_orbit: str | None = None,
    n_fit: int = 300,
    device: torch.device = torch.device("cpu"),
) -> dict[str, Any]:
    """Run full clean-room EXP-CONSTELLATION-FREEGAUGE-OT comparison on paired representations.

    When `apply_gauge_orbit` is set ('diag_orbit' for Diag/ReLU^2 regimes, 'ortho_orbit' for v_norm O(d)),
    applies an exact architecture-native gauge transformation g in G_free^arch to X before alignment,
    testing whether each alignment method is genuinely gauge-invariant in that architecture's symmetry class!
    """
    n_tot = int(x_all.shape[0])
    require(n_tot >= n_fit + 50, "TOO_FEW_DOCS", f"n_tot={n_tot}, n_fit={n_fit}")
    rng = np.random.default_rng(2026120420 + sum(ord(c) for c in name))

    # Project high-dim representations to top-192 PCA subspace (fit strictly on training split!)
    # for fast, well-conditioned covariance estimation across 300 docs without overfitting
    x_tr_raw, x_te_raw = x_all[:n_fit].astype(np.float64), x_all[n_fit:].astype(np.float64)
    y_tr_raw, y_te_raw = y_all[:n_fit].astype(np.float64), y_all[n_fit:].astype(np.float64)

    d_proj = min(192, int(x_tr_raw.shape[1]), int(y_tr_raw.shape[1]), n_fit - 10)

    def _pca_fit_transform(tr: np.ndarray, te: np.ndarray, d_out: int) -> tuple[np.ndarray, np.ndarray]:
        mu = tr.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(tr - mu, full_matrices=False)
        basis = vt[:d_out].T
        return (tr - mu) @ basis, (te - mu) @ basis

    x_tr, x_te = _pca_fit_transform(x_tr_raw, x_te_raw, d_proj)
    y_tr, y_te = _pca_fit_transform(y_tr_raw, y_te_raw, d_proj)

    # Optional exact architecture-native gauge orbit action g in G_free^arch on X
    if apply_gauge_orbit == "diag_orbit":
        # Non-trivial positive diagonal gauge action spanning ~400x dynamic range (matching real LLM channel anisotropy!)
        d_orb = np.exp(rng.uniform(-3.0, 3.0, size=d_proj))
        x_tr = x_tr * d_orb[None, :]
        x_te = x_te * d_orb[None, :]
    elif apply_gauge_orbit == "ortho_orbit":
        # Exact orthogonal O(d) gauge action (exact zero-op symmetry in Gemma-4 v_norm!)
        q_orb = core.build_haar_orth_np(d_proj, seed=2026120433)
        x_tr = x_tr @ q_orb
        x_te = x_te @ q_orb

    methods: dict[str, dict[str, Any]] = {}
    ranks_map: dict[str, list[int]] = {}

    def _rec(mname: str, w: np.ndarray, mx: np.ndarray, my: np.ndarray, extra: dict[str, Any] | None = None) -> None:
        ev = eval_retrieval_100way(x_te, y_te, w, mx, my)
        ranks_map[mname] = ev.pop("ranks_list")
        if extra:
            ev.update(extra)
        methods[mname] = ev

    # 1. Raw O(d) Procrustes baseline
    w_od, mx, my = fit_raw_procrustes_od(x_tr, y_tr)
    _rec("raw_procrustes_od", w_od, mx, my)

    # 2. Clean-room constellation Whitened Procrustes (a=0.35, g=0.05)
    w_wp35, mx, my = fit_whitened_procrustes(x_tr, y_tr, alpha=0.35, gamma=0.05)
    _rec("constellation_wp_a035_g005", w_wp35, mx, my)

    # 3. Variational H1 Whitened Procrustes (a=0.50, g=0.05)
    w_wp50, mx, my = fit_whitened_procrustes(x_tr, y_tr, alpha=0.50, gamma=0.05)
    _rec("variational_wp_a050_g005", w_wp50, mx, my)

    # 4. Architecture-Matched Free-Gauge Quotient + Variational a=0.50
    fg_wp = fit_freegauge_quotient_bridge(x_tr, y_tr, gauge_mode=matched_gauge_mode, alpha=0.50, gamma=0.05, use_sinkhorn_ot=False, device=device)
    _rec("freegauge_matched_wp_a050", fg_wp["W"], fg_wp["mx"], fg_wp["my"])

    # 5. Architecture-Matched Free-Gauge Quotient + LIVE Sinkhorn-JVP Entropic OT!
    fg_ot = fit_freegauge_quotient_bridge(x_tr, y_tr, gauge_mode=matched_gauge_mode, alpha=0.50, gamma=0.05, use_sinkhorn_ot=True, device=device)
    _rec("freegauge_sinkhorn_jvp_ot", fg_ot["W"], fg_ot["mx"], fg_ot["my"], extra={"sinkhorn_ot": fg_ot["ot_meta"]})

    # 6. Clean-room Variance-Matched Ridge (lam=35)
    w_rdg, mx, my = fit_variance_matched_ridge(x_tr, y_tr, lam=35.0)
    _rec("variance_matched_ridge", w_rdg, mx, my)

    # 7. CC-BY-4.0 OptimizedLenses 100-doc Greedy Herding vs 100-doc Random Subset (using matched Free-Gauge!)
    k_herd = min(100, n_fit)
    herd_idx = greedy_kernel_herding_indices(x_tr, k_herd)
    rand_idx = rng.choice(n_fit, size=k_herd, replace=False).tolist()
    fg_herd = fit_freegauge_quotient_bridge(x_tr[herd_idx], y_tr[herd_idx], gauge_mode=matched_gauge_mode, alpha=0.50, gamma=0.05, use_sinkhorn_ot=False, device=device)
    fg_rand = fit_freegauge_quotient_bridge(x_tr[rand_idx], y_tr[rand_idx], gauge_mode=matched_gauge_mode, alpha=0.50, gamma=0.05, use_sinkhorn_ot=False, device=device)
    _rec("optimized_lenses_herded_100", fg_herd["W"], fg_herd["mx"], fg_herd["my"], extra={"n_fit_docs": k_herd})
    _rec("random_subset_100", fg_rand["W"], fg_rand["mx"], fg_rand["my"], extra={"n_fit_docs": k_herd})

    # 8. Matched Nulls: Mismatched Gauge (note: mismatched_gauge_mode=="raw_od" aliases w_od),
    #    Shuffled Pairs, Random Haar Orthogonal
    if mismatched_gauge_mode == "raw_od":
        _rec("null_mismatched_gauge", w_od, x_tr.mean(axis=0, keepdims=True), y_tr.mean(axis=0, keepdims=True))
    else:
        fg_mis = fit_freegauge_quotient_bridge(x_tr, y_tr, gauge_mode=mismatched_gauge_mode, alpha=0.50, gamma=0.05, use_sinkhorn_ot=False, device=device)
        _rec("null_mismatched_gauge", fg_mis["W"], fg_mis["mx"], fg_mis["my"])

    perm = rng.permutation(n_fit)
    fg_shuf = fit_freegauge_quotient_bridge(x_tr, y_tr[perm], gauge_mode=matched_gauge_mode, alpha=0.50, gamma=0.05, use_sinkhorn_ot=False, device=device)
    _rec("null_shuffled_pairs", fg_shuf["W"], fg_shuf["mx"], fg_shuf["my"])

    q_rand = core.build_haar_orth_np(d_proj, seed=2026120499)
    _rec("null_random_orth", q_rand, x_tr.mean(axis=0, keepdims=True), y_tr.mean(axis=0, keepdims=True))

    # Bootstrap p-values
    p_fg_vs_raw = paired_bootstrap_p_r10(ranks_map["freegauge_sinkhorn_jvp_ot"], ranks_map["raw_procrustes_od"])
    p_fg_vs_mis = paired_bootstrap_p_r10(ranks_map["freegauge_sinkhorn_jvp_ot"], ranks_map["null_mismatched_gauge"])
    p_wp50_vs_wp35 = paired_bootstrap_p_r10(ranks_map["freegauge_matched_wp_a050"], ranks_map["constellation_wp_a035_g005"])

    return {
        "pair_name": name,
        "n_fit": int(n_fit),
        "n_test": int(x_te.shape[0]),
        "d_proj": int(d_proj),
        "matched_gauge_mode": matched_gauge_mode,
        "mismatched_gauge_mode": mismatched_gauge_mode,
        "apply_gauge_orbit": apply_gauge_orbit,
        "methods": methods,
        "bootstrap_p_freegauge_ot_vs_raw_od": p_fg_vs_raw,
        "bootstrap_p_freegauge_ot_vs_mismatched": p_fg_vs_mis,
        "bootstrap_p_matched_wp50_vs_wp35": p_wp50_vs_wp35,
    }


# ---------------------------------------------------------------------------
# Model Inspection, Safetensors Restore, and WikiText-2 Chunks
# ---------------------------------------------------------------------------

def get_language_backbone(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "backbone") and hasattr(model.backbone, "layers"):
        return model.backbone
    return model.model


def discover_layer_linears(lay: Any, model_key: str) -> list[tuple[str, torch.nn.Linear]]:
    found: list[tuple[str, torch.nn.Linear]] = []
    if model_key == "nemotron_3p5_lightning_30b":
        mx = getattr(lay, "mixer", None)
        if mx is not None:
            for pn in ("in_proj", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj"):
                m = getattr(mx, pn, None)
                if isinstance(m, torch.nn.Linear) and (m.weight.shape[1] % 64 == 0):
                    found.append((f"mixer.{pn}", m))
            se = getattr(mx, "shared_experts", None)
            if se is not None:
                for pn in ("up_proj", "down_proj"):
                    m = getattr(se, pn, None)
                    if isinstance(m, torch.nn.Linear) and (m.weight.shape[1] % 64 == 0):
                        found.append((f"mixer.shared_experts.{pn}", m))
        return found

    attn = getattr(lay, "self_attn", None)
    if attn is not None:
        for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
            m = getattr(attn, pn, None)
            if isinstance(m, torch.nn.Linear) and (m.weight.shape[1] % 64 == 0):
                found.append((pn, m))
    lattn = getattr(lay, "linear_attn", None)
    if lattn is not None:
        for sub_name, m in lattn.named_children():
            if isinstance(m, torch.nn.Linear) and (m.weight.shape[1] % 64 == 0):
                found.append((f"linear_attn.{sub_name}", m))
    mlp = getattr(lay, "mlp", None)
    if mlp is not None:
        for pn in ("gate_proj", "up_proj", "down_proj"):
            m = getattr(mlp, pn, None)
            if isinstance(m, torch.nn.Linear) and (m.weight.shape[1] % 64 == 0):
                found.append((pn, m))
    return found


def build_safetensors_key_map(snap_dir: Path) -> dict[str, Path]:
    idx_path = snap_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        return {k: snap_dir / v for k, v in idx["weight_map"].items()}
    single = snap_dir / "model.safetensors"
    require(single.is_file(), "MISSING_SAFETENSORS", f"No safetensors in {snap_dir}")
    with safe_open(str(single), framework="pt", device="cpu") as f:
        return {k: single for k in f.keys()}


def snapshot_params_to_cpu(model: Any, target_param_names: list[str]) -> dict[str, torch.Tensor]:
    params_by_name = dict(model.named_parameters())
    snap: dict[str, torch.Tensor] = {}
    for pname in target_param_names:
        require(pname in params_by_name, "PARAM_MISSING", f"Missing param {pname!r}")
        snap[pname] = params_by_name[pname].detach().to(device="cpu", dtype=torch.bfloat16, copy=True)
    return snap


def restore_model_params_from_cpu_snap(
    model: Any, cpu_snap: dict[str, torch.Tensor], device: torch.device
) -> float:
    t0 = time.monotonic()
    params_by_name = dict(model.named_parameters())
    with torch.no_grad():
        for pname, cpu_t in cpu_snap.items():
            params_by_name[pname].copy_(cpu_t.to(device=device, dtype=torch.bfloat16, non_blocking=True))
    torch.cuda.synchronize()
    return time.monotonic() - t0


def load_wikitext2_passages_and_chunks(
    tokenizer: Any,
    has_bos: bool,
    bos_id: int | None,
    n_chunks: int = 32,
    seq_len: int = 512,
    prefix_ids: list[int] | None = None,
) -> dict[str, Any]:
    from datasets import load_dataset

    ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    pfx = list(prefix_ids) if prefix_ids else ([int(bos_id)] if (has_bos and bos_id is not None) else [])
    body_len = seq_len - len(pfx)

    def _chunks(ds: Any) -> tuple[list[list[int]], str]:
        text = "\n\n".join(x for x in ds["text"] if x and x.strip())
        ids = tokenizer.encode(text[:450_000], add_special_tokens=False)
        need = n_chunks * body_len
        require(len(ids) >= need, "WT2_SHORT", f"Got {len(ids)} < {need}")
        ch = [pfx + [int(t) for t in ids[i * body_len : (i + 1) * body_len]] for i in range(n_chunks)]
        return ch, hashlib.sha256(json.dumps(ch).encode("utf-8")).hexdigest()

    cal_chunks, cal_sha = _chunks(ds_train)
    test_chunks, test_sha = _chunks(ds_test)
    require(cal_sha != test_sha, "WT2_OVERLAP", "Cal and test hashes collided")

    # 400 clean distinct passages for clean-room EXP-CONSTELLATION-FREEGAUGE-OT (300 fit from train + 100 test from test!)
    train_paras = [x.strip() for x in ds_train["text"] if x and len(x.strip()) >= 160 and not x.strip().startswith("=")]
    test_paras = [x.strip() for x in ds_test["text"] if x and len(x.strip()) >= 160 and not x.strip().startswith("=")]
    require(len(train_paras) >= 300 and len(test_paras) >= 100, "WT2_PARAS_SHORT", f"tr={len(train_paras)}, te={len(test_paras)}")
    docs_400 = train_paras[:300] + test_paras[:100]
    docs_sha = hashlib.sha256(json.dumps(docs_400).encode("utf-8")).hexdigest()
    return {
        "cal_chunks": cal_chunks,
        "test_chunks": test_chunks,
        "cal_sha": cal_sha,
        "test_sha": test_sha,
        "docs_400": docs_400,
        "docs_400_sha": docs_sha,
    }


def eval_full_model_nll_and_nvml(
    model: Any,
    test_chunks: list[list[int]],
    device: torch.device,
    batch_size: int = 2,
    measure_nvml: bool = True,
    score_start_idx: int = 1,
) -> dict[str, Any]:
    total_nll = 0.0
    total_tokens = 0
    nvml = core.SteadyNvmlMonitor(device_index=0, poll_hz=20.0) if measure_nvml else None
    torch.cuda.synchronize()
    t0 = time.monotonic()
    if nvml is not None:
        nvml.start()

    with torch.inference_mode():
        for i in range(0, len(test_chunks), batch_size):
            batch = torch.tensor(test_chunks[i : i + batch_size], dtype=torch.long, device=device)
            out = model(input_ids=batch, use_cache=False)
            logits = out.logits[:, score_start_idx - 1 : -1, :].to(torch.float32)
            targets = batch[:, score_start_idx:]
            loss_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
            total_nll += float(loss_sum.item())
            total_tokens += int(targets.numel())
    torch.cuda.synchronize()
    eval_wall_s = time.monotonic() - t0
    nvml_tokens = total_tokens
    nvml_steps = max(len(test_chunks) // batch_size, 1)
    nvml_rec = None
    if nvml is not None:
        while (time.monotonic() - t0) < 2.2:
            with torch.inference_mode():
                batch = torch.tensor(test_chunks[:batch_size], dtype=torch.long, device=device)
                _ = model(input_ids=batch, use_cache=False)
            torch.cuda.synchronize()
            nvml_tokens += int(batch[:, score_start_idx:].numel())
            nvml_steps += 1
        nvml_rec = nvml.stop(steps=nvml_steps, total_tokens=nvml_tokens, total_gb=0.0)

    mean_nll = total_nll / float(max(total_tokens, 1))
    ppl = math.exp(min(mean_nll, 80.0))
    res: dict[str, Any] = {
        "n_tokens": int(total_tokens),
        "mean_nll": core.nz(mean_nll, 6),
        "ppl": core.nz(ppl, 4),
        "eval_wall_s": core.nz(eval_wall_s, 4),
        "tok_per_s": core.nz(float(total_tokens) / max(eval_wall_s, 1e-9), 2),
    }
    if nvml_rec is not None:
        res["nvml"] = nvml_rec
    return res


def quantize_with_sih_col_packed(
    w_f32: torch.Tensor,
    d_scale: torch.Tensor,
    sigma_cal: torch.Tensor,
    u64: torch.Tensor,
    qname: str,
    k_col: int = 4,
) -> tuple[torch.Tensor, float, dict[str, Any]]:
    m, k = int(w_f32.shape[0]), int(w_f32.shape[1])
    w_rms2 = w_f32.to(torch.float64).pow(2).mean(dim=0)
    imp = sigma_cal.to(torch.float64) * w_rms2
    top_idx = torch.topk(imp, k=k_col, largest=True).indices
    mask = torch.ones(k, device=w_f32.device, dtype=torch.bool)
    mask[top_idx] = False
    bulk_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)

    ws = w_f32 * d_scale[None, :]
    n_bulk = int(bulk_idx.numel())
    n_pad = (64 - (n_bulk % 64)) % 64
    w_bulk = torch.zeros((m, n_bulk + n_pad), device=w_f32.device, dtype=torch.float32)
    w_bulk[:, :n_bulk] = ws[:, bulk_idx]
    w_q_rot, qmeta = core.apply_packed_quant(core.rot64(w_bulk, u64.T), qname, verify_roundtrip=True)
    w_bulk_hat = core.unrot64(w_q_rot, u64)[:, :n_bulk]

    w_out = torch.empty_like(ws)
    w_out[:, bulk_idx] = w_bulk_hat
    w_out[:, top_idx] = ws[:, top_idx].to(torch.float16).to(torch.float32)
    w_eff = w_out / d_scale[None, :]

    bulk_bpw = 4.25 if qname == "int4_g64" else 4.50
    idx_bits = k_col * math.ceil(math.log2(max(k, 2)))
    exact_bpw = ((m * (n_bulk + n_pad) * bulk_bpw) + (m * k_col * 16.0) + idx_bits) / float(m * k)
    return w_eff, exact_bpw, qmeta


# ---------------------------------------------------------------------------
# Part 2A: Exact FP64 Free-Gauge Invariance & Obstruction Proofs on Real Weights
# ---------------------------------------------------------------------------

def verify_fp64_free_gauge_real(backbone: Any, model_key: str, device: torch.device) -> dict[str, Any]:
    """Verify exact FP64 zero-op Free-Gauge invariance (<=1e-12) AND exact obstructions (>1e-2)
    using REAL weights from the loaded 2026 model."""
    gen = torch.Generator(device="cpu").manual_seed(2026120455)
    u64_f64 = torch.from_numpy(core.build_walsh_np(64)).to(dtype=torch.float64)
    out: dict[str, Any] = {"model_key": model_key}

    if model_key == "nemotron_3p5_lightning_30b":
        # Find 1 ReLU^2 MoE layer, 1 Full-Attn GQA layer, 1 Mamba-2 layer
        ly_moe = next(ly for ly in backbone.layers if hasattr(ly, "mixer") and hasattr(ly.mixer, "shared_experts"))
        ly_attn = next(ly for ly in backbone.layers if hasattr(ly, "mixer") and hasattr(ly.mixer, "v_proj"))
        ly_mamba = next(ly for ly in backbone.layers if hasattr(ly, "mixer") and hasattr(ly.mixer, "conv1d"))

        # (1) ReLU^2 Degree-2 Quadratic Gauge on real shared_experts: W_up / d, W_down * d^2!
        w_up = ly_moe.mixer.shared_experts.up_proj.weight.detach().to(device="cpu", dtype=torch.float64)
        w_dn = ly_moe.mixer.shared_experts.down_proj.weight.detach().to(device="cpu", dtype=torch.float64)
        x_in = torch.randn((16, w_up.shape[1]), generator=gen, dtype=torch.float64)
        d_vec = torch.exp(0.7 * torch.randn(w_up.shape[0], generator=gen, dtype=torch.float64))
        y_ref = (F.relu(x_in @ w_up.T) ** 2) @ w_dn.T
        y_deg2 = (F.relu(x_in @ (w_up / d_vec[:, None]).T) ** 2) @ (w_dn * (d_vec ** 2)[None, :]).T
        y_deg1_bad = (F.relu(x_in @ (w_up / d_vec[:, None]).T) ** 2) @ (w_dn * d_vec[None, :]).T
        out["relu2_degree2_gauge_max_err"] = core.nz(float((y_deg2 - y_ref).abs().max().item()), 16)
        out["relu2_wrong_degree1_obstruction_err"] = core.nz(float((y_deg1_bad - y_ref).abs().max().item()), 8)

        # (2) GQA Full-Attention V->O GL(d_h) exact gauge on real weights
        wv = ly_attn.mixer.v_proj.weight.detach().to(device="cpu", dtype=torch.float64)
        wo = ly_attn.mixer.o_proj.weight.detach().to(device="cpu", dtype=torch.float64)
        d_h = 128
        n_kv = int(wv.shape[0]) // d_h
        n_q = int(wo.shape[1]) // d_h
        gqa = n_q // n_kv
        x_a = torch.randn((8, wv.shape[1]), generator=gen, dtype=torch.float64)
        q_orth = torch.from_numpy(core.build_haar_orth_np(d_h, seed=2026120456))
        d_gl = torch.exp(0.5 * torch.randn(d_h, generator=gen, dtype=torch.float64))
        g_mat = q_orth @ torch.diag(d_gl)  # invertible GL(128)
        g_inv = torch.diag(1.0 / d_gl) @ q_orth.T

        def _vo_fwd(wv_m: torch.Tensor, wo_m: torch.Tensor) -> torch.Tensor:
            v = (x_a @ wv_m.T).reshape(8, n_kv, d_h)
            v_rep = v.repeat_interleave(gqa, dim=1).reshape(8, n_q * d_h)
            return v_rep @ wo_m.T

        y_vo_ref = _vo_fwd(wv, wo)
        wv_g = (wv.reshape(n_kv, d_h, -1).transpose(1, 2) @ g_mat.T).transpose(1, 2).reshape_as(wv)
        wo_g = (wo.reshape(-1, n_q, d_h) @ g_inv).reshape_as(wo)
        out["gqa_vo_gl128_gauge_max_err"] = core.nz(float((_vo_fwd(wv_g, wo_g) - y_vo_ref).abs().max().item()), 16)

        # (3) Mamba-2 SSM internal GL obstruction on real in_proj/out_proj slice
        w_in = ly_mamba.mixer.in_proj.weight.detach().to(device="cpu", dtype=torch.float64)[:256, :256]
        w_out = ly_mamba.mixer.out_proj.weight.detach().to(device="cpu", dtype=torch.float64)[:256, :256]
        x_m = torch.randn((4, 8, 256), generator=gen, dtype=torch.float64)
        ssm_a = torch.sigmoid(torch.randn(256, generator=gen, dtype=torch.float64)) * 0.8 + 0.1
        def _ssm_core(wi: torch.Tensor, wo_m: torch.Tensor, rot: torch.Tensor | None) -> torch.Tensor:
            u = x_m @ wi.T
            if rot is not None:
                u = (u.reshape(4, 8, 4, 64) @ rot.T).reshape(4, 8, 256)
            u = F.silu(u)
            st = torch.zeros_like(u[:, 0, :])
            ys = []
            for t in range(8):
                st = ssm_a[None, :] * st + u[:, t, :]
                ys.append(st)
            return torch.stack(ys, dim=1) @ wo_m.T
        y_m_ref = _ssm_core(w_in, w_out, None)
        w_out_r = (w_out.reshape(256, 4, 64) @ u64_f64.T).reshape(256, 256)
        out["mamba2_ssm_gl_obstruction_err"] = core.nz(float((_ssm_core(w_in, w_out_r, u64_f64) - y_m_ref).abs().max().item()), 8)
        out["invariance_pass"] = bool(out["relu2_degree2_gauge_max_err"] <= 1e-11 and out["gqa_vo_gl128_gauge_max_err"] <= 1e-11)
        out["obstruction_pass"] = bool(out["relu2_wrong_degree1_obstruction_err"] >= 0.005 and out["mamba2_ssm_gl_obstruction_err"] >= 0.005)
        return out

    # Qwen3.5-27B (Diag(256) output-gated) OR Gemma-4-31B-it (O(d_h) v_norm)
    ly_attn = next(
        ly for ly in backbone.layers
        if getattr(ly, "self_attn", None) is not None and getattr(ly.self_attn, "v_proj", None) is not None
    )
    attn = ly_attn.self_attn
    wv = attn.v_proj.weight.detach().to(device="cpu", dtype=torch.float64)
    wo = attn.o_proj.weight.detach().to(device="cpu", dtype=torch.float64)
    d_h = int(getattr(attn, "head_dim", 256))
    n_kv = int(wv.shape[0]) // d_h
    n_q = int(wo.shape[1]) // d_h
    gqa = max(n_q // max(n_kv, 1), 1)
    has_vn = hasattr(attn, "v_norm") and getattr(attn, "v_norm") is not None
    has_og = int(attn.q_proj.weight.shape[0]) == 2 * int(wo.shape[1])

    x_a = torch.randn((8, wv.shape[1]), generator=gen, dtype=torch.float64)
    gate_sig = torch.sigmoid(torch.randn((8, n_q, d_h), generator=gen, dtype=torch.float64))
    q_orth = torch.from_numpy(core.build_haar_orth_np(d_h, seed=2026120457))
    d_vec = torch.exp(0.6 * torch.randn(d_h, generator=gen, dtype=torch.float64))
    g_gl = q_orth @ torch.diag(d_vec)
    g_gl_inv = torch.diag(1.0 / d_vec) @ q_orth.T

    def _attn_vo_fwd(wv_m: torch.Tensor, wo_m: torch.Tensor) -> torch.Tensor:
        v = (x_a @ wv_m.T).reshape(8, n_kv, d_h)
        if has_vn:
            v = v * torch.rsqrt((v * v).mean(dim=-1, keepdim=True) + 1e-6)
        v_rep = v.repeat_interleave(gqa, dim=1)
        if has_og:
            v_rep = v_rep * gate_sig
        return v_rep.reshape(8, n_q * d_h) @ wo_m.T

    y_ref = _attn_vo_fwd(wv, wo)
    # Test Diag, O(d_h), GL(d_h)
    wv_d = (wv.reshape(n_kv, d_h, -1) * d_vec[None, :, None]).reshape_as(wv)
    wo_d = (wo.reshape(-1, n_q, d_h) / d_vec[None, None, :]).reshape_as(wo)
    wv_o = (wv.reshape(n_kv, d_h, -1).transpose(1, 2) @ q_orth.T).transpose(1, 2).reshape_as(wv)
    wo_o = (wo.reshape(-1, n_q, d_h) @ q_orth.T).reshape_as(wo)
    wv_g = (wv.reshape(n_kv, d_h, -1).transpose(1, 2) @ g_gl.T).transpose(1, 2).reshape_as(wv)
    wo_g = (wo.reshape(-1, n_q, d_h) @ g_gl_inv).reshape_as(wo)

    err_diag = float((_attn_vo_fwd(wv_d, wo_d) - y_ref).abs().max().item())
    err_orth = float((_attn_vo_fwd(wv_o, wo_o) - y_ref).abs().max().item())
    err_gl = float((_attn_vo_fwd(wv_g, wo_g) - y_ref).abs().max().item())

    # Bilinear MLP up->down gauge check
    w_up = ly_attn.mlp.up_proj.weight.detach().to(device="cpu", dtype=torch.float64)
    w_gt = ly_attn.mlp.gate_proj.weight.detach().to(device="cpu", dtype=torch.float64)
    w_dn = ly_attn.mlp.down_proj.weight.detach().to(device="cpu", dtype=torch.float64)
    x_m = torch.randn((8, w_up.shape[1]), generator=gen, dtype=torch.float64)
    dm = torch.exp(0.6 * torch.randn(w_up.shape[0], generator=gen, dtype=torch.float64))
    act = F.silu if model_key == "qwen35_27b" else (lambda t: F.gelu(t, approximate="tanh"))
    ym_ref = (act(x_m @ w_gt.T) * (x_m @ w_up.T)) @ w_dn.T
    ym_g = (act(x_m @ w_gt.T) * (x_m @ (w_up * dm[:, None]).T)) @ (w_dn / dm[None, :]).T
    err_mlp = float((ym_g - ym_ref).abs().max().item())

    out.update({
        "head_dim": int(d_h),
        "has_v_norm": bool(has_vn),
        "has_output_gate": bool(has_og),
        "vo_diag_err_fp64": core.nz(err_diag, 16),
        "vo_orth_err_fp64": core.nz(err_orth, 16),
        "vo_gl_err_fp64": core.nz(err_gl, 16),
        "mlp_bilinear_diag_err_fp64": core.nz(err_mlp, 16),
    })
    if has_og:
        # Qwen3.5: Diag exact, O & GL obstructed!
        out["invariance_pass"] = bool(err_diag <= 1e-11 and err_mlp <= 1e-11)
        out["obstruction_pass"] = bool(err_orth >= 0.005 and err_gl >= 0.005)
    elif has_vn:
        # Gemma-4: O(d_h) exact, Diag & GL obstructed!
        out["invariance_pass"] = bool(err_orth <= 1e-11 and err_mlp <= 1e-11)
        out["obstruction_pass"] = bool(err_diag >= 0.005 and err_gl >= 0.005)
    else:
        out["invariance_pass"] = bool(err_gl <= 1e-11 and err_mlp <= 1e-11)
        out["obstruction_pass"] = True
    return out


# ---------------------------------------------------------------------------
# Per-Model Full Pipeline (Parts 2A, 2B, 2C, Representation Extraction for 2D)
# ---------------------------------------------------------------------------

def run_single_2026_model(
    model_key: str, out_dir: Path, cleanup_hf_cache: bool
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    spec = MODEL_SPECS[model_key]
    hf_id = spec["hf_id"]
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False

    u64 = torch.from_numpy(core.build_walsh_np(64).astype(np.float32)).to(device)
    u64_b4 = torch.from_numpy(core.build_u64_bent4_np().astype(np.float32)).to(device)
    i4_had163 = torch.from_numpy(core.build_i4_had163_np().astype(np.float32)).to(device)

    print(f"\n=== [Arm 2] Downloading & Loading {hf_id} ===", flush=True)
    t_dl0 = time.monotonic()
    snap_path = Path(snapshot_download(repo_id=hf_id))
    dl_s = time.monotonic() - t_dl0
    weight_map = build_safetensors_key_map(snap_path)
    tok = AutoTokenizer.from_pretrained(str(snap_path), local_files_only=True, use_fast=True)

    t_ld0 = time.monotonic()
    load_kw: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "local_files_only": True,
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        "attn_implementation": spec["attn_impl"],
    }
    try:
        model = AutoModelForCausalLM.from_pretrained(str(snap_path), **load_kw)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(str(snap_path), **load_kw)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    load_s = time.monotonic() - t_ld0
    vram_gib = float(torch.cuda.memory_allocated(device)) / (1024.0 ** 3)
    backbone = get_language_backbone(model)
    n_layers = len(backbone.layers)
    print(f"[Arm 2] {model_key} loaded in {load_s:.1f}s | L={n_layers} | VRAM={vram_gib:.2f} GiB", flush=True)

    # Part 2A: Exact FP64 Free-Gauge Classification & Obstructions on Real Weights
    part_2a = verify_fp64_free_gauge_real(backbone, model_key, device)
    print(f"[Arm 2A] {model_key} FP64 Free-Gauge: inv={part_2a['invariance_pass']} obs={part_2a['obstruction_pass']}", flush=True)

    # Prepare disjoint WikiText-2 chunks + 400 passages
    wt_prefix_ids: list[int] | None = None
    score_start_idx = 1
    if spec.get("use_chat_turn_prefix"):
        p_txt = tok.apply_chat_template(
            [{"role": "user", "content": "Write an encyclopedic article."}],
            tokenize=False,
            add_generation_prompt=True,
        ) + "<|channel>thought\n<channel|>"
        wt_prefix_ids = [int(t) for t in tok.encode(p_txt, add_special_tokens=False)]
        score_start_idx = len(wt_prefix_ids)
    wt = load_wikitext2_passages_and_chunks(
        tok, bool(spec["has_bos"]), spec["bos_token_id"], n_chunks=32, seq_len=512, prefix_ids=wt_prefix_ids
    )

    def _encode_prompts(prompts: tuple[str, ...], seq_len: int = 128) -> list[list[int]]:
        seqs = []
        for p in prompts:
            ids = [int(x) for x in tok.encode(p, add_special_tokens=False)]
            while len(ids) < seq_len:
                ids = ids + ids
            ids = ids[:seq_len]
            if spec["has_bos"] and spec["bos_token_id"] is not None:
                ids = [int(spec["bos_token_id"])] + ids
            seqs.append(ids)
        return seqs

    cal_p_seqs = _encode_prompts(_CAL_PROMPTS, 128)
    eval_p_seqs = _encode_prompts(_EVAL_PROMPTS, 128)

    # Select stratified layers cleanly for each architecture
    if model_key == "nemotron_3p5_lightning_30b":
        idx_mamba = next(i for i, ly in enumerate(backbone.layers) if hasattr(ly.mixer, "conv1d"))
        idx_moe = next(i for i, ly in enumerate(backbone.layers) if hasattr(ly.mixer, "shared_experts") and i >= 10)
        idx_attn = next(i for i, ly in enumerate(backbone.layers) if hasattr(ly.mixer, "v_proj") and i >= 15)
        idx_moe_late = max(i for i, ly in enumerate(backbone.layers) if hasattr(ly.mixer, "shared_experts"))
        strat_layers = sorted({idx_mamba, idx_moe, idx_attn, idx_moe_late})
    elif model_key == "qwen35_27b":
        strat_layers = [2, 3, 31, 63]
    else:
        strat_layers = [2, 29, 57]

    strat_mods: dict[tuple[int, str], torch.nn.Linear] = {}
    for li in strat_layers:
        for pn, m_obj in discover_layer_linears(backbone.layers[li], model_key):
            strat_mods[(li, pn)] = m_obj

    def _capture_strat(seqs: list[list[int]]) -> dict[tuple[int, str], torch.Tensor]:
        bufs: dict[tuple[int, str], list[torch.Tensor]] = {k: [] for k in strat_mods}
        hooks = []
        has_bos = bool(spec["has_bos"])
        for key, mod in strat_mods.items():
            def _mk(kc: tuple[int, str]) -> Any:
                def _pre(_m: Any, inp: tuple[Any, ...]) -> None:
                    x = inp[0].detach()
                    if has_bos and x.ndim == 3:
                        x = x[:, 1:, :]
                    bufs[kc].append(x.reshape(-1, x.shape[-1]).to(dtype=torch.float32, device="cpu"))
                return _pre
            hooks.append(mod.register_forward_pre_hook(_mk(key)))
        try:
            with torch.inference_mode():
                for i in range(0, len(seqs), 4):
                    batch = torch.tensor(seqs[i : i + 4], dtype=torch.long, device=device)
                    _ = model(input_ids=batch, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        return {k: torch.cat(v, dim=0) for k, v in bufs.items() if len(v) > 0}

    cal_acts = _capture_strat(cal_p_seqs)
    eval_acts = _capture_strat(eval_p_seqs)

    # Part 2B: Stratified Layerwise TRUE-Packed SQNR + XT-07 (bent4, Had.16.3, ActGram-EF) + LIVE Sinkhorn-JVP!
    print(f"[Arm 2B] {model_key} stratified TRUE-packed SQNR ({len(cal_acts)} projections)...", flush=True)
    part_2b_projs: dict[str, Any] = {}
    had163_ef_beats_u64_int4 = 0
    total_projs_checked = 0
    nvfp4_had163_vs_u64_diffs: list[float] = []
    b2b_pack_mismatches = 0
    b2b_sinkhorn_calls = 0

    for (li, pn), mod in strat_mods.items():
        if (li, pn) not in cal_acts:
            continue
        total_projs_checked += 1
        w_f32 = mod.weight.detach().to(device=device, dtype=torch.float32)
        xc = cal_acts[(li, pn)].to(device=device, dtype=torch.float32)
        xe = eval_acts[(li, pn)].to(device=device, dtype=torch.float32)
        y_ref = xe @ w_f32.T
        sig_pow = float(y_ref.to(torch.float64).pow(2).sum().item())

        def _sqnr(wh: torch.Tensor) -> float:
            ep = float((xe @ (wh - w_f32).T).to(torch.float64).pow(2).sum().item())
            return core.nz(10.0 * math.log10(max(sig_pow, 1e-30) / max(ep, 1e-30)), 4)

        sig_cal = torch.clamp(xc.to(torch.float64).pow(2).mean(dim=0), min=1e-30)
        w_rms = torch.clamp(w_f32.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30)
        d_star = _geomean_norm_t(sig_cal.pow(0.25) * w_rms.pow(-0.5), max_ratio=16.0)

        # Live Sinkhorn-JVP sensitivity vector h_out (row L2 norm proxy or downstream paired norm)
        h_out = torch.clamp(w_f32.to(torch.float64).pow(2).mean(dim=1), min=1e-30)
        l_sk, r_sk, sk_meta = core.compute_sinkhorn_jvp_bilinear(w_f32, sig_cal, h_out, iters=20)
        b2b_sinkhorn_calls += 1

        proj_rec: dict[str, Any] = {"shape": list(w_f32.shape), "sinkhorn_meta": sk_meta}
        for qn in ("int4_g64", "nvfp4_g16"):
            base_bpw = 4.25 if qn == "int4_g64" else 4.50
            w_id, m0 = core.apply_packed_quant(w_f32, qn, verify_roundtrip=True)
            w_u64, m1 = core.apply_packed_quant(core.rot64(w_f32 * d_star[None, :], u64.T), qn, verify_roundtrip=True)
            w_u64 = core.unrot64(w_u64, u64) / d_star[None, :]
            w_b4, m2 = core.apply_packed_quant(core.rot64(w_f32 * d_star[None, :], u64_b4.T), qn, verify_roundtrip=True)
            w_b4 = core.unrot64(w_b4, u64_b4) / d_star[None, :]
            w_h163, m3 = core.apply_packed_quant(core.rot64(w_f32 * d_star[None, :], i4_had163.T), qn, verify_roundtrip=True)
            w_h163 = core.unrot64(w_h163, i4_had163) / d_star[None, :]

            # ActGram-EF Cholesky error feedback (zero-permutation) on scaled weights
            w_u64_ef, m4 = core.actgram_ef_packed_quant(w_f32 * d_star[None, :], xc / d_star[None, :], u64, qn)
            w_u64_ef = w_u64_ef / d_star[None, :]
            w_h163_ef, m5 = core.actgram_ef_packed_quant(w_f32 * d_star[None, :], xc / d_star[None, :], i4_had163, qn)
            w_h163_ef = w_h163_ef / d_star[None, :]

            # Live two-sided Sinkhorn-JVP + U_64
            w_sk_q, m6 = core.apply_packed_quant(core.rot64((l_sk[:, None] * w_f32) * r_sk[None, :], u64.T), qn, verify_roundtrip=True)
            w_sk = (core.unrot64(w_sk_q, u64) / r_sk[None, :]) / l_sk[:, None]

            # SIH-Col (k=4) with exact rate adjustment
            w_sih, sih_bpw, m7 = quantize_with_sih_col_packed(w_f32, d_star, sig_cal, u64, qn, k_col=4)
            sih_raw_db = _sqnr(w_sih)
            sih_net_db = core.nz(sih_raw_db - core.RATE_SLOPE_DB_PER_BIT * (sih_bpw - base_bpw), 4)

            b2b_pack_mismatches += sum(int(mx["bit_mismatches"]) for mx in (m0, m1, m2, m3, m4, m5, m6, m7))

            sq_u64 = _sqnr(w_u64)
            sq_h163 = _sqnr(w_h163)
            sq_h163_ef = _sqnr(w_h163_ef)
            if qn == "int4_g64" and sq_h163_ef > sq_u64:
                had163_ef_beats_u64_int4 += 1
            if qn == "nvfp4_g16":
                nvfp4_had163_vs_u64_diffs.append(abs(sq_h163 - sq_u64))

            proj_rec[qn] = {
                "packed_id_db": _sqnr(w_id),
                "packed_dstar_u64_db": sq_u64,
                "packed_dstar_bent4_u64_db": _sqnr(w_b4),
                "packed_dstar_had163_db": sq_h163,
                "packed_u64_actgram_ef_db": _sqnr(w_u64_ef),
                "packed_had163_actgram_ef_db": sq_h163_ef,
                "packed_sinkhorn_jvp_u64_db": _sqnr(w_sk),
                "packed_sih_col_k4_raw_db": sih_raw_db,
                "packed_sih_col_k4_net_db": sih_net_db,
                "sih_col_k4_bpw": core.nz(sih_bpw, 6),
            }
        part_2b_projs[f"L{li}_{pn}"] = proj_rec

    del cal_acts, eval_acts
    gc.collect()
    torch.cuda.empty_cache()

    # Helper to extract 400 real passage representations (L//2, L-3, and native gauge space!)
    def _extract_400_reps() -> dict[str, np.ndarray]:
        l_mid = n_layers // 2
        l_hub = n_layers - 3
        h_mid_list: list[np.ndarray] = []
        h_hub_list: list[np.ndarray] = []
        h_gauge_list: list[np.ndarray] = []

        # Pick native gauge layer module
        if model_key == "nemotron_3p5_lightning_30b":
            g_lay = next(ly for ly in backbone.layers[n_layers // 2 :] if hasattr(ly.mixer, "shared_experts"))
            g_mod = g_lay.mixer.shared_experts.down_proj  # input is ReLU^2(W_up x)!
        else:
            g_lay = next(
                ly for ly in backbone.layers[n_layers // 2 :]
                if getattr(ly, "self_attn", None) is not None and getattr(ly.self_attn, "o_proj", None) is not None
            )
            g_mod = g_lay.self_attn.o_proj  # input is attention V-space (Diag(256) on Qwen3.5, v_norm O(d_h) on Gemma-4)!

        cur_mid: list[torch.Tensor] = []
        cur_hub: list[torch.Tensor] = []
        cur_gauge: list[torch.Tensor] = []

        def _hk_out(buf: list[torch.Tensor]) -> Any:
            def _fn(_m: Any, _inp: Any, out: Any) -> None:
                t = out[0] if isinstance(out, tuple) else out
                buf.append(t.detach().to(torch.float32))
            return _fn

        def _hk_in(buf: list[torch.Tensor]) -> Any:
            def _fn(_m: Any, inp: tuple[Any, ...]) -> None:
                buf.append(inp[0].detach().to(torch.float32))
            return _fn

        hooks = [
            backbone.layers[l_mid].register_forward_hook(_hk_out(cur_mid)),
            backbone.layers[l_hub].register_forward_hook(_hk_out(cur_hub)),
            g_mod.register_forward_pre_hook(_hk_in(cur_gauge)),
        ]
        try:
            with torch.inference_mode():
                for i in range(0, len(wt["docs_400"]), 8):
                    batch_txts = wt["docs_400"][i : i + 8]
                    enc = tok(batch_txts, return_tensors="pt", padding=True, truncation=True, max_length=96)
                    ids = enc["input_ids"].to(device)
                    amask = enc["attention_mask"].to(device).unsqueeze(-1).to(torch.float32)
                    # Exclude position 0 (BOS / attention sink) from mean pool
                    if amask.shape[1] > 1:
                        amask[:, 0, :] = 0.0
                    denom = amask.sum(dim=1).clamp(min=1.0)
                    cur_mid.clear()
                    cur_hub.clear()
                    cur_gauge.clear()
                    _ = model(input_ids=ids, attention_mask=enc["attention_mask"].to(device), use_cache=False)
                    h_mid_list.append(((cur_mid[-1] * amask).sum(dim=1) / denom).cpu().numpy())
                    h_hub_list.append(((cur_hub[-1] * amask).sum(dim=1) / denom).cpu().numpy())
                    h_gauge_list.append(((cur_gauge[-1] * amask).sum(dim=1) / denom).cpu().numpy())
        finally:
            for h in hooks:
                h.remove()

        return {
            "h_mid": np.concatenate(h_mid_list, axis=0),
            "h_hub": np.concatenate(h_hub_list, axis=0),
            "h_gauge": np.concatenate(h_gauge_list, axis=0),
        }

    # Capture BF16 400-doc representations BEFORE quantizing
    print(f"[Arm 2D] Extracting 400 real passage representations (BF16) for {model_key}...", flush=True)
    reps_bf16 = _extract_400_reps()

    # Part 2C: Full-Model Calibration (strictly on WikiText-2 train!) & ALL-LAYER TRUE-Packed WikiText-2 Eval!
    all_linears: list[tuple[int, str, torch.nn.Linear]] = []
    mod_to_pname: dict[int, str] = {}
    for pname, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            mod_to_pname[id(mod)] = f"{pname}.weight"
    for li, lay in enumerate(backbone.layers):
        for pn, m_obj in discover_layer_linears(lay, model_key):
            all_linears.append((li, pn, m_obj))

    # Also track Nemotron-3.5 routed 3D experts if present so 100% of MoE weights can be restored/quantized
    param_id_to_name: dict[int, str] = {id(p): pname for pname, p in model.named_parameters()}
    routed_3d_params: list[tuple[int, str, torch.nn.Parameter, torch.nn.Parameter]] = []
    if model_key == "nemotron_3p5_lightning_30b":
        for li, lay in enumerate(backbone.layers):
            ex = getattr(getattr(lay, "mixer", None), "experts", None)
            if ex is not None and hasattr(ex, "up_proj") and hasattr(ex, "down_proj"):
                if isinstance(ex.up_proj, torch.nn.Parameter) and isinstance(ex.down_proj, torch.nn.Parameter):
                    routed_3d_params.append((li, f"layers.{li}.mixer.experts", ex.up_proj, ex.down_proj))

    target_param_names = sorted(
        {mod_to_pname[id(m)] for _, _, m in all_linears}
        | {param_id_to_name[id(p_up)] for _, _, p_up, _ in routed_3d_params}
        | {param_id_to_name[id(p_dn)] for _, _, _, p_dn in routed_3d_params}
    )
    cpu_weight_snap = snapshot_params_to_cpu(model, target_param_names)
    print(f"[Arm 2C] {model_key} snapshotted {len(cpu_weight_snap)} BF16 target tensors to host RAM", flush=True)

    # Capture calibration channel variances strictly on WikiText-2 TRAIN chunks!
    sigma_sum: dict[tuple[int, str], torch.Tensor] = {}
    sigma_cnt: dict[tuple[int, str], int] = {}
    hooks = []
    for li, pn, mod in all_linears:
        def _mk_s(key: tuple[int, str]) -> Any:
            def _pre(_m: Any, inp: tuple[Any, ...]) -> None:
                x = inp[0].detach()
                if x.ndim == 3 and score_start_idx > 0:
                    x = x[:, score_start_idx:, :]
                xf = x.reshape(-1, x.shape[-1]).to(torch.float32)
                s2 = (xf * xf).sum(dim=0)
                if key not in sigma_sum:
                    sigma_sum[key] = s2
                    sigma_cnt[key] = int(xf.shape[0])
                else:
                    sigma_sum[key] = sigma_sum[key] + s2
                    sigma_cnt[key] += int(xf.shape[0])
            return _pre
        hooks.append(mod.register_forward_pre_hook(_mk_s((li, pn))))
    try:
        with torch.inference_mode():
            for i in range(0, len(wt["cal_chunks"]), 2):
                batch = torch.tensor(wt["cal_chunks"][i : i + 2], dtype=torch.long, device=device)
                _ = model(input_ids=batch, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    sigma_all: dict[tuple[int, str], torch.Tensor] = {}
    for li, pn, mod in all_linears:
        k = (li, pn)
        if k in sigma_sum and sigma_cnt[k] > 0:
            sigma_all[k] = torch.clamp(sigma_sum[k].to(torch.float64) / float(sigma_cnt[k]), min=1e-30)
        else:
            sigma_all[k] = torch.ones(mod.weight.shape[1], dtype=torch.float64, device=device)

    # Identify top-20% highest-kurtosis/kappa projections for SIH-Col(k=4)
    kappa_scores = [
        (float((sigma_all[(li, pn)].max() / sigma_all[(li, pn)].min()).item()), (li, pn))
        for li, pn, _ in all_linears
    ]
    kappa_scores.sort(key=lambda t: t[0], reverse=True)
    sih_targets = {k for _, k in kappa_scores[: max(1, len(kappa_scores) // 5)]}

    # BF16 Reference evaluation + 20 Hz NVML
    bf16_eval = eval_full_model_nll_and_nvml(model, wt["test_chunks"], device, batch_size=2, measure_nvml=True, score_start_idx=score_start_idx)
    print(f"[Arm 2C] {model_key} BF16 ref: NLL={bf16_eval['mean_nll']} PPL={bf16_eval['ppl']} tok/J={bf16_eval['nvml']['energy_tok_per_j']}", flush=True)

    def _apply_arm(arm_name: str, qn: str) -> dict[str, Any]:
        t_q0 = time.monotonic()
        base_bpw = 4.25 if qn == "int4_g64" else 4.50
        bpw_num = 0.0
        bpw_den = 0.0
        pack_calls = 0
        bit_mm = 0
        max_deq = 0.0
        sk_calls = 0
        sk_max_dev = 0.0
        sih_applied = 0
        gauge_updn_applied = 0
        gauge_vo_applied = 0
        routed_applied = 0

        with torch.no_grad():
            for li, lay in enumerate(backbone.layers):
                handled_pns: set[str] = set()

                # (A) Architecture-matched Free-Gauge + LIVE Sinkhorn-JVP on up->down / ReLU^2!
                if arm_name == "packed_freegauge_sinkhorn_sihcol":
                    if model_key == "nemotron_3p5_lightning_30b" and hasattr(lay.mixer, "shared_experts"):
                        se = lay.mixer.shared_experts
                        wu = se.up_proj.weight.detach().to(torch.float32)
                        wd = se.down_proj.weight.detach().to(torch.float32)
                        sig_in = sigma_all[(li, "mixer.shared_experts.up_proj")]
                        sig_inter = sigma_all[(li, "mixer.shared_experts.down_proj")]
                        h_resid = torch.ones(wd.shape[0], dtype=torch.float64, device=device)
                        # LIVE Sinkhorn-JVP on down_proj: r_dn ~ sig_inter^{+1/4} * wd_rms^{-1/2} (EXACT SmoothQuant sign!)
                        _l_dn, r_dn, skm = core.compute_sinkhorn_jvp_bilinear(wd, sig_inter, h_resid, iters=20, max_ratio=4.0)
                        sk_calls += 1
                        sk_max_dev = max(sk_max_dev, skm["max_dev_l_from_1"], skm["max_dev_r_from_1"])
                        # Exact ReLU^2 degree-2 gauge: W_up / d_r2, W_down * d_r2^2 where d_r2 = sqrt(r_dn) in [0.5, 2.0]!
                        d_r2 = torch.clamp(torch.sqrt(r_dn), min=0.5, max=2.0)
                        du_in = _geomean_norm_t(sig_in.pow(0.25) * torch.clamp(wu.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30).pow(-0.5), max_ratio=16.0)
                        wu_q, m_u = core.apply_packed_quant(core.rot64((wu / d_r2[:, None]) * du_in[None, :], u64.T), qn, verify_roundtrip=True)
                        wd_q, m_d = core.apply_packed_quant(core.rot64(wd * (d_r2 * d_r2)[None, :], u64.T), qn, verify_roundtrip=True)
                        se.up_proj.weight.copy_((core.unrot64(wu_q, u64) / du_in[None, :]).to(torch.bfloat16))
                        se.down_proj.weight.copy_(core.unrot64(wd_q, u64).to(torch.bfloat16))
                        pack_calls += 2
                        bit_mm += m_u["bit_mismatches"] + m_d["bit_mismatches"]
                        max_deq = max(max_deq, m_u["max_dequant_diff"], m_d["max_dequant_diff"])
                        bpw_num += (wu.numel() + wd.numel()) * base_bpw
                        bpw_den += (wu.numel() + wd.numel())
                        handled_pns.update({"mixer.shared_experts.up_proj", "mixer.shared_experts.down_proj"})
                        gauge_updn_applied += 1

                    elif model_key in ("qwen35_27b", "gemma4_31b") and getattr(lay, "mlp", None) is not None:
                        wu = lay.mlp.up_proj.weight.detach().to(torch.float32)
                        wd = lay.mlp.down_proj.weight.detach().to(torch.float32)
                        sig_in = sigma_all[(li, "up_proj")]
                        sig_inter = sigma_all[(li, "down_proj")]
                        h_resid = torch.ones(wd.shape[0], dtype=torch.float64, device=device)
                        # LIVE non-dead two-sided Sinkhorn-JVP on down_proj: r_dn shrinks huge up_proj channels & grows down_proj cols!
                        _l_dn, r_dn, skm = core.compute_sinkhorn_jvp_bilinear(wd, sig_inter, h_resid, iters=20, max_ratio=4.0)
                        sk_calls += 1
                        sk_max_dev = max(sk_max_dev, skm["max_dev_l_from_1"], skm["max_dev_r_from_1"])
                        d_free = torch.clamp(r_dn, min=0.25, max=4.0)
                        du_in = _geomean_norm_t(sig_in.pow(0.25) * torch.clamp(wu.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30).pow(-0.5), max_ratio=16.0)
                        wu_q, m_u = core.apply_packed_quant(core.rot64((wu / d_free[:, None]) * du_in[None, :], u64.T), qn, verify_roundtrip=True)
                        wd_q, m_d = core.apply_packed_quant(core.rot64(wd * d_free[None, :], u64.T), qn, verify_roundtrip=True)
                        lay.mlp.up_proj.weight.copy_((core.unrot64(wu_q, u64) / du_in[None, :]).to(torch.bfloat16))
                        lay.mlp.down_proj.weight.copy_(core.unrot64(wd_q, u64).to(torch.bfloat16))
                        pack_calls += 2
                        bit_mm += m_u["bit_mismatches"] + m_d["bit_mismatches"]
                        max_deq = max(max_deq, m_u["max_dequant_diff"], m_d["max_dequant_diff"])
                        bpw_num += (wu.numel() + wd.numel()) * base_bpw
                        bpw_den += (wu.numel() + wd.numel())
                        handled_pns.update({"up_proj", "down_proj"})
                        gauge_updn_applied += 1

                    # Architecture-matched V->O zero-op gauge
                    attn = getattr(lay, "self_attn", None) if model_key != "nemotron_3p5_lightning_30b" else (lay.mixer if hasattr(lay.mixer, "v_proj") else None)
                    kv_shared_block = bool(getattr(attn, "is_kv_shared_layer", False) or getattr(attn, "store_full_length_kv", False)) if attn is not None else False
                    if attn is not None and not kv_shared_block and getattr(attn, "v_proj", None) is not None and getattr(attn, "o_proj", None) is not None:
                        vp_key = "mixer.v_proj" if model_key == "nemotron_3p5_lightning_30b" else "v_proj"
                        op_key = "mixer.o_proj" if model_key == "nemotron_3p5_lightning_30b" else "o_proj"
                        wv = attn.v_proj.weight.detach().to(torch.float32)
                        wo = attn.o_proj.weight.detach().to(torch.float32)
                        sig_v = sigma_all[(li, vp_key)]
                        sig_o = sigma_all[(li, op_key)]
                        d_h = int(getattr(attn, "head_dim", 128 if model_key == "nemotron_3p5_lightning_30b" else 256))
                        n_kv = int(wv.shape[0]) // d_h
                        n_q = int(wo.shape[1]) // d_h
                        gqa = max(n_q // max(n_kv, 1), 1)
                        dv_in = _geomean_norm_t(sig_v.pow(0.25) * torch.clamp(wv.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30).pow(-0.5), max_ratio=16.0)

                        if model_key == "gemma4_31b":
                            # O(d_h) exact gauge: rotate head channels by block-64 U_64 on BOTH v_proj rows & o_proj cols (0 diag distortion!)
                            wv_r = core.rot64(wv.reshape(n_kv, d_h, -1).transpose(1, 2).reshape(-1, d_h), u64.T).reshape(n_kv, -1, d_h).transpose(1, 2).reshape_as(wv)
                            wo_r = core.rot64(wo, u64.T)
                            wv_q, m_v = core.apply_packed_quant(core.rot64(wv_r * dv_in[None, :], u64.T), qn, verify_roundtrip=True)
                            wo_q, m_o = core.apply_packed_quant(wo_r, qn, verify_roundtrip=True)
                            attn.v_proj.weight.copy_((core.unrot64(wv_q, u64) / dv_in[None, :]).to(torch.bfloat16))
                            attn.o_proj.weight.copy_(wo_q.to(torch.bfloat16))
                        else:
                            # Diag(d_h) exact gauge (Qwen3.5 gated & Nemotron GQA): average scaling across GQA group!
                            wo_rms = torch.clamp(wo.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30)
                            d_o_raw = sig_o.pow(0.25) * wo_rms.pow(-0.5)
                            d_kv = _geomean_norm_t(d_o_raw.reshape(n_kv, gqa, d_h).mean(dim=1).reshape(n_kv * d_h), max_ratio=4.0)
                            d_q = d_kv.reshape(n_kv, 1, d_h).expand(n_kv, gqa, d_h).reshape(n_q * d_h)
                            wv_q, m_v = core.apply_packed_quant(core.rot64((wv / d_kv[:, None]) * dv_in[None, :], u64.T), qn, verify_roundtrip=True)
                            wo_q, m_o = core.apply_packed_quant(core.rot64(wo * d_q[None, :], u64.T), qn, verify_roundtrip=True)
                            attn.v_proj.weight.copy_((core.unrot64(wv_q, u64) / dv_in[None, :]).to(torch.bfloat16))
                            attn.o_proj.weight.copy_(core.unrot64(wo_q, u64).to(torch.bfloat16))
                        pack_calls += 2
                        bit_mm += m_v["bit_mismatches"] + m_o["bit_mismatches"]
                        max_deq = max(max_deq, m_v["max_dequant_diff"], m_o["max_dequant_diff"])
                        bpw_num += (wv.numel() + wo.numel()) * base_bpw
                        bpw_den += (wv.numel() + wo.numel())
                        handled_pns.update({vp_key, op_key})
                        gauge_vo_applied += 1

                # (B) All remaining linear projections in this layer
                for pn, mod in discover_layer_linears(lay, model_key):
                    if pn in handled_pns:
                        continue
                    w = mod.weight.detach().to(torch.float32)
                    sig = sigma_all[(li, pn)]
                    w_rms = torch.clamp(w.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30)
                    ds = _geomean_norm_t(sig.pow(0.25) * w_rms.pow(-0.5), max_ratio=16.0)
                    eff_bpw = base_bpw

                    if arm_name == "packed_id":
                        w_eff, qm = core.apply_packed_quant(w, qn, verify_roundtrip=True)
                    elif arm_name == "packed_dstar_u64":
                        wq, qm = core.apply_packed_quant(core.rot64(w * ds[None, :], u64.T), qn, verify_roundtrip=True)
                        w_eff = core.unrot64(wq, u64) / ds[None, :]
                    elif arm_name == "packed_bent4_u64":
                        wq, qm = core.apply_packed_quant(core.rot64(w * ds[None, :], u64_b4.T), qn, verify_roundtrip=True)
                        w_eff = core.unrot64(wq, u64_b4) / ds[None, :]
                    elif arm_name == "packed_freegauge_sinkhorn_sihcol":
                        if (li, pn) in sih_targets:
                            w_eff, eff_bpw, qm = quantize_with_sih_col_packed(w, ds, sig, u64, qn, k_col=4)
                            sih_applied += 1
                        else:
                            wq, qm = core.apply_packed_quant(core.rot64(w * ds[None, :], u64.T), qn, verify_roundtrip=True)
                            w_eff = core.unrot64(wq, u64) / ds[None, :]
                    elif arm_name == "r5_shuffled_cal":
                        gen_s = torch.Generator(device="cpu").manual_seed(20261204 + li * 37 + sum(ord(c) for c in pn))
                        perm = torch.randperm(int(w.shape[1]), generator=gen_s).to(device=device)
                        ds_sh = ds[perm]
                        wq, qm = core.apply_packed_quant(core.rot64(w * ds_sh[None, :], u64.T), qn, verify_roundtrip=True)
                        w_eff = core.unrot64(wq, u64) / ds_sh[None, :]
                    elif arm_name == "r5_wrong_inv":
                        wq, qm = core.apply_packed_quant(core.rot64(w * ds[None, :], u64.T), qn, verify_roundtrip=True)
                        w_eff = core.unrot64(wq, u64, wrong_inv=True) / ds[None, :]
                    else:
                        raise RuntimeError(f"[UNKNOWN_ARM] {arm_name!r}")

                    mod.weight.copy_(w_eff.to(torch.bfloat16))
                    pack_calls += 1
                    bit_mm += int(qm["bit_mismatches"])
                    max_deq = max(max_deq, float(qm["max_dequant_diff"]))
                    bpw_num += w.numel() * eff_bpw
                    bpw_den += w.numel()

            # (C) Also pack-quantize Nemotron-3.5 routed 3D ReLU^2 MoE experts!
            for li, _pfx, p_up, p_dn in routed_3d_params:
                e_cnt = int(p_up.shape[0])
                # Handle both [E, M, H] and [E, H, M] layouts cleanly
                wu_3d = p_up.detach().to(torch.float32)
                wd_3d = p_dn.detach().to(torch.float32)
                wu_2d = wu_3d.reshape(-1, wu_3d.shape[-1])
                wd_2d = wd_3d.reshape(-1, wd_3d.shape[-1])
                if wu_2d.shape[1] % 64 == 0 and wd_2d.shape[1] % 64 == 0:
                    if arm_name == "packed_id":
                        wu_q, mu = core.apply_packed_quant(wu_2d, qn, verify_roundtrip=True)
                        wd_q, md = core.apply_packed_quant(wd_2d, qn, verify_roundtrip=True)
                    elif arm_name == "r5_wrong_inv":
                        wu_q, mu = core.apply_packed_quant(core.rot64(wu_2d, u64.T), qn, verify_roundtrip=True)
                        wd_q, md = core.apply_packed_quant(core.rot64(wd_2d, u64.T), qn, verify_roundtrip=True)
                        wu_q = core.unrot64(wu_q, u64, wrong_inv=True)
                        wd_q = core.unrot64(wd_q, u64, wrong_inv=True)
                    else:
                        rot_m = u64_b4 if arm_name == "packed_bent4_u64" else u64
                        wu_q, mu = core.apply_packed_quant(core.rot64(wu_2d, rot_m.T), qn, verify_roundtrip=True)
                        wd_q, md = core.apply_packed_quant(core.rot64(wd_2d, rot_m.T), qn, verify_roundtrip=True)
                        wu_q = core.unrot64(wu_q, rot_m)
                        wd_q = core.unrot64(wd_q, rot_m)
                    p_up.copy_(wu_q.reshape_as(wu_3d).to(torch.bfloat16))
                    p_dn.copy_(wd_q.reshape_as(wd_3d).to(torch.bfloat16))
                    pack_calls += 2
                    bit_mm += mu["bit_mismatches"] + md["bit_mismatches"]
                    max_deq = max(max_deq, mu["max_dequant_diff"], md["max_dequant_diff"])
                    bpw_num += (wu_2d.numel() + wd_2d.numel()) * base_bpw
                    bpw_den += (wu_2d.numel() + wd_2d.numel())
                    routed_applied += e_cnt

        torch.cuda.synchronize()
        require(bit_mm == 0 and max_deq == 0.0, "ARM_PACK_ERR", f"mm={bit_mm}, deq={max_deq}")
        if arm_name == "packed_freegauge_sinkhorn_sihcol":
            require(sk_calls >= 1 and sk_max_dev > 1e-4, "SINKHORN_DEAD", f"sk_calls={sk_calls}, dev={sk_max_dev}")
        return {
            "quant_time_s": core.nz(time.monotonic() - t_q0, 3),
            "effective_model_bpw": core.nz(bpw_num / max(bpw_den, 1.0), 6),
            "pack_roundtrip_calls": int(pack_calls),
            "pack_bit_mismatches": int(bit_mm),
            "pack_max_dequant_diff": core.nz(max_deq, 12),
            "sinkhorn_calls": int(sk_calls),
            "sinkhorn_max_dev_from_1": core.nz(sk_max_dev, 6),
            "sih_col_layers_applied": int(sih_applied),
            "gauge_up_down_layers": int(gauge_updn_applied),
            "gauge_vo_layers": int(gauge_vo_applied),
            "routed_experts_quantized": int(routed_applied),
        }

    b3_arms: dict[str, Any] = {"bf16_reference": bf16_eval}
    reps_nvfp4: dict[str, np.ndarray] | None = None
    arm_schedule = [
        ("int4_g64", "packed_id", True),
        ("int4_g64", "packed_dstar_u64", True),
        ("int4_g64", "packed_bent4_u64", False),
        ("int4_g64", "packed_freegauge_sinkhorn_sihcol", True),
        ("nvfp4_g16", "packed_id", True),
        ("nvfp4_g16", "packed_dstar_u64", True),
        ("nvfp4_g16", "packed_freegauge_sinkhorn_sihcol", True),
        ("nvfp4_g16", "r5_shuffled_cal", False),
        ("nvfp4_g16", "r5_wrong_inv", False),
    ]

    for qn, arm_name, do_nvml in arm_schedule:
        restore_s = restore_model_params_from_cpu_snap(model, cpu_weight_snap, device)
        q_meta = _apply_arm(arm_name, qn)
        ev = eval_full_model_nll_and_nvml(model, wt["test_chunks"], device, batch_size=2, measure_nvml=do_nvml, score_start_idx=score_start_idx)
        ev["delta_nll_vs_bf16"] = core.nz(ev["mean_nll"] - bf16_eval["mean_nll"], 6)
        ev["delta_ppl_vs_bf16"] = core.nz(ev["ppl"] - bf16_eval["ppl"], 4)
        ev["restore_s"] = core.nz(restore_s, 3)
        ev["quant_meta"] = q_meta
        arm_key = f"{qn}__{arm_name}"
        b3_arms[arm_key] = ev
        print(
            f"[Arm 2C] {model_key} {arm_key}: NLL={ev['mean_nll']} (d={ev['delta_nll_vs_bf16']:+.5f}) "
            f"bpw={q_meta['effective_model_bpw']} sk_calls={q_meta['sinkhorn_calls']}",
            flush=True,
        )
        # Capture 400-doc representations under TRUE packed NVFP4_g16 Free-Gauge for XT-08 retention test!
        if qn == "nvfp4_g16" and arm_name == "packed_freegauge_sinkhorn_sihcol":
            reps_nvfp4 = _extract_400_reps()

    require(
        b3_arms["nvfp4_g16__r5_wrong_inv"]["delta_nll_vs_bf16"] > 2.0,
        "R5_WRONG_INV_NO_COLLAPSE",
        f"delta_nll={b3_arms['nvfp4_g16__r5_wrong_inv']['delta_nll_vs_bf16']}",
    )
    require(reps_nvfp4 is not None, "MISSING_NVFP4_REPS", "Failed to capture NVFP4 reps")

    # Run within-model gauge-regime XT-08 alignment suite (BF16 & NVFP4 retention!)
    if model_key == "gemma4_31b":
        m_mode, mis_mode, orb = "ortho", "mismatched_diag_distort", "ortho_orbit"
    else:
        m_mode, mis_mode, orb = "diag", "raw_od", "diag_orbit"

    xt08_within_bf16 = run_constellation_suite_for_pair(
        f"{model_key}_gauge_to_hub_bf16",
        reps_bf16["h_gauge"],
        reps_bf16["h_hub"],
        matched_gauge_mode=m_mode,
        mismatched_gauge_mode=mis_mode,
        apply_gauge_orbit=orb,
        n_fit=300,
        device=device,
    )
    xt08_within_nvfp4 = run_constellation_suite_for_pair(
        f"{model_key}_gauge_to_hub_nvfp4_packed",
        reps_bf16["h_gauge"],
        reps_nvfp4["h_hub"],
        matched_gauge_mode=m_mode,
        mismatched_gauge_mode=mis_mode,
        apply_gauge_orbit=orb,
        n_fit=300,
        device=device,
    )

    model_rec = {
        "schema": "brev_polymerized_sm120.arm2_model.v1",
        "model_key": model_key,
        "hf_id": hf_id,
        "expected_gauge_regime": spec["expected_gauge_regime"],
        "n_layers": int(n_layers),
        "load_s": core.nz(load_s, 2),
        "dl_s": core.nz(dl_s, 2),
        "vram_bf16_gib": core.nz(vram_gib, 3),
        "wikitext2_cal_sha256": wt["cal_sha"],
        "wikitext2_test_sha256": wt["test_sha"],
        "docs_400_sha256": wt["docs_400_sha"],
        "part_2a_fp64_free_gauge": part_2a,
        "part_2b_stratified_packed_sqnr": {
            "total_projections": int(total_projs_checked),
            "pack_bit_mismatches_total": int(b2b_pack_mismatches),
            "sinkhorn_calls_total": int(b2b_sinkhorn_calls),
            "int4_had163_actgram_ef_beats_u64_count": int(had163_ef_beats_u64_int4),
            "int4_had163_actgram_ef_beats_u64_frac": core.nz(had163_ef_beats_u64_int4 / max(total_projs_checked, 1), 4),
            "nvfp4_had163_vs_u64_median_abs_diff_db": core.nz(statistics.median(nvfp4_had163_vs_u64_diffs) if nvfp4_had163_vs_u64_diffs else 0.0, 4),
            "projections": part_2b_projs,
        },
        "part_2c_full_model_wikitext2": b3_arms,
        "part_2d_within_model_xt08_bf16": xt08_within_bf16,
        "part_2d_within_model_xt08_nvfp4": xt08_within_nvfp4,
    }

    # Explicit teardown & cache cleanup before next 30B model!
    del model, backbone, cpu_weight_snap, sigma_all, sigma_sum, all_linears, routed_3d_params
    gc.collect()
    torch.cuda.empty_cache()
    model_rec["teardown_vram_mib"] = core.nz(float(torch.cuda.memory_allocated(device)) / (1024.0 ** 2), 2)

    if cleanup_hf_cache:
        hub_root = snap_path.parent.parent
        if hub_root.is_dir() and hub_root.name.startswith("models--"):
            shutil.rmtree(hub_root, ignore_errors=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"arm2_{model_key}.json").write_text(
        json.dumps(model_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    saved_reps = {"h_hub_bf16": reps_bf16["h_hub"], "h_hub_nvfp4": reps_nvfp4["h_hub"]}
    return model_rec, saved_reps


def run_cpu_selftest() -> dict[str, Any]:
    """Local CPU self-test (ZERO GPU) for Arm 2: bit-packing, Sinkhorn-JVP, Free-Gauge,
    clean-room constellation Whitened Procrustes, OptimizedLenses herding, and matched nulls."""
    rng = np.random.default_rng(2026120477)
    n_fit, n_test, d = 300, 100, 128
    # Synthetic paired low-rank + realistic noisy representations (SNR ~ 1, matching real cross-modal R@10)
    z = rng.standard_normal((n_fit + n_test, 32))
    a_x = rng.standard_normal((32, d))
    a_y = rng.standard_normal((32, d))
    x_base = z @ a_x + 7.5 * rng.standard_normal((n_fit + n_test, d))
    y_base = z @ a_y + 7.5 * rng.standard_normal((n_fit + n_test, d))

    # Regime 1: Diag(256) / ReLU^2 obstructed (apply diagonal gauge orbit!)
    r_diag = run_constellation_suite_for_pair(
        "selftest_diag_regime", x_base, y_base,
        matched_gauge_mode="diag", mismatched_gauge_mode="raw_od", apply_gauge_orbit="diag_orbit", n_fit=n_fit,
    )
    # Regime 2: O(d_h) v_norm (apply ortho gauge orbit!)
    r_orth = run_constellation_suite_for_pair(
        "selftest_ortho_regime", x_base, y_base,
        matched_gauge_mode="ortho", mismatched_gauge_mode="mismatched_diag_distort", apply_gauge_orbit="ortho_orbit", n_fit=n_fit,
    )

    fg_diag = r_diag["methods"]["freegauge_sinkhorn_jvp_ot"]
    raw_diag = r_diag["methods"]["raw_procrustes_od"]
    shuf_diag = r_diag["methods"]["null_shuffled_pairs"]
    require(fg_diag["r10"] > raw_diag["r10"], "SELFTEST_DIAG_BEAT", f"fg={fg_diag['r10']} <= raw={raw_diag['r10']}")
    require(fg_diag["sinkhorn_ot"]["non_identity_verified"], "SELFTEST_OT_ID", str(fg_diag["sinkhorn_ot"]))
    require(shuf_diag["r10"] <= 0.25, "SELFTEST_SHUF", str(shuf_diag["r10"]))

    fg_orth = r_orth["methods"]["freegauge_sinkhorn_jvp_ot"]
    mis_orth = r_orth["methods"]["null_mismatched_gauge"]
    require(fg_orth["r10"] >= 0.85 and fg_orth["sinkhorn_ot"]["non_identity_verified"], "SELFTEST_ORTH_MATCH", f"fg={fg_orth['r10']} mis={mis_orth['r10']}")

    # ReLU^2 degree-2 gauge exactness check on CPU FP64
    gen = torch.Generator().manual_seed(2026120478)
    wu = 0.1 * torch.randn((128, 64), generator=gen, dtype=torch.float64)
    wd = 0.1 * torch.randn((64, 128), generator=gen, dtype=torch.float64)
    x = torch.randn((16, 64), generator=gen, dtype=torch.float64)
    dv = torch.exp(0.7 * torch.randn(128, generator=gen, dtype=torch.float64))
    y0 = (F.relu(x @ wu.T) ** 2) @ wd.T
    y2 = (F.relu(x @ (wu / dv[:, None]).T) ** 2) @ (wd * (dv ** 2)[None, :]).T
    y1 = (F.relu(x @ (wu / dv[:, None]).T) ** 2) @ (wd * dv[None, :]).T
    err_deg2 = float((y2 - y0).abs().max().item())
    err_deg1 = float((y1 - y0).abs().max().item())
    require(err_deg2 < 1e-12 and err_deg1 > 0.05, "SELFTEST_RELU2", f"deg2={err_deg2}, deg1={err_deg1}")

    return {
        "arm2_cpu_selftest_pass": True,
        "relu2_deg2_err": core.nz(err_deg2, 16),
        "relu2_wrong_deg1_err": core.nz(err_deg1, 6),
        "diag_regime_fg_ot_r10": fg_diag["r10"],
        "diag_regime_raw_od_r10": raw_diag["r10"],
        "diag_regime_wp35_r10": r_diag["methods"]["constellation_wp_a035_g005"]["r10"],
        "diag_regime_shuffled_r10": shuf_diag["r10"],
        "diag_regime_ot_frob_dev": fg_diag["sinkhorn_ot"]["frob_dev_from_id"],
        "ortho_regime_fg_ot_r10": fg_orth["r10"],
        "ortho_regime_mismatched_r10": mis_orth["r10"],
        "herded_100_r10": r_diag["methods"]["optimized_lenses_herded_100"]["r10"],
        "random_100_r10": r_diag["methods"]["random_subset_100"]["r10"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="nemotron_3p5_lightning_30b,qwen35_27b,gemma4_31b")
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    ap.add_argument("--cleanup-hf-cache", action="store_true")
    ap.add_argument("--cpu-selftest", action="store_true")
    args = ap.parse_args()

    if args.cpu_selftest:
        print(json.dumps(run_cpu_selftest(), indent=2))
        return 0

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    device = torch.device("cuda:0")
    all_reps: dict[str, dict[str, np.ndarray]] = {}
    all_summaries: dict[str, Any] = {}

    for mk in model_keys:
        require(mk in MODEL_SPECS, "UNKNOWN_MODEL", f"Unknown model {mk!r}")
        rec, reps = run_single_2026_model(mk, args.out_dir, args.cleanup_hf_cache)
        all_summaries[mk] = rec
        all_reps[mk] = reps

    # Cross-Model Hub Alignment (EXP-CONSTELLATION-FREEGAUGE-OT across real 2026 backbones!)
    cross_model: dict[str, Any] = {}
    pairs = [
        ("nemotron_3p5_lightning_30b", "qwen35_27b"),
        ("qwen35_27b", "gemma4_31b"),
        ("nemotron_3p5_lightning_30b", "gemma4_31b"),
    ]
    for src, dst in pairs:
        if src in all_reps and dst in all_reps:
            pkey = f"{src}__to__{dst}"
            cross_model[f"{pkey}__bf16"] = run_constellation_suite_for_pair(
                f"{pkey}__bf16",
                all_reps[src]["h_hub_bf16"],
                all_reps[dst]["h_hub_bf16"],
                matched_gauge_mode="diag",
                mismatched_gauge_mode="raw_od",
                apply_gauge_orbit=None,
                n_fit=300,
                device=device,
            )
            cross_model[f"{pkey}__nvfp4_retention"] = run_constellation_suite_for_pair(
                f"{pkey}__nvfp4_retention",
                all_reps[src]["h_hub_bf16"],
                all_reps[dst]["h_hub_nvfp4"],
                matched_gauge_mode="diag",
                mismatched_gauge_mode="raw_od",
                apply_gauge_orbit=None,
                n_fit=300,
                device=device,
            )

    (args.out_dir / "arm2_cross_model_constellation_xt08.json").write_text(
        json.dumps(
            {
                "schema": "brev_polymerized_sm120.arm2_cross_model_xt08.v1",
                "models_executed": model_keys,
                "cross_model_pairs": cross_model,
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"[Arm 2] ALL DONE for {model_keys} + {len(cross_model)} cross-model XT-08 pairs!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
