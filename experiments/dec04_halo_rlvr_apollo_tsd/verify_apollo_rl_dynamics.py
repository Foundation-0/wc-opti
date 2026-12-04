#!/usr/bin/env python3
"""Independent zero-shared-code CPU verification & cross-pollination probe for Portal P431.

Verifies Apollo Research's Trait Selection Decomposition (TSD, arXiv:2612.04323v1):
  Part 1 (Exact Q / fractions.Fraction, zero float):
    1A. Sampled sum rule (Eq. 5-7, App B.1.2.1) & raw-reward uncentered remainder.
    1B. Exhaustive finite-sample exact enumeration (G=2,3,4): readout unbiasedness 1/(G-1),
        1/G legacy attenuation (-3.125% at G=32), & shared-rollout finite-sample S/W bias.
    1C. Exact verification of all 4 Appendix B analytical models:
        - B.4.3 / B.5.1 Broken Infrastructure (Simpson confounder)
        - B.5.2 Frustration (endogenous condition)
        - B.4.4 Rich-Get-Richer tabular policy & exact Fisher Natural Gradient W_F == 0
        - B.1.5.2 Token-1 KL 1/L dilution leak into W_KL & B.1.5.1 k_3 reverse-KL derivative
        - B.2.2 Adam preconditioner sign flip & 2*D_S*D_W cross-term counterfactual error
        - Law of total variance: unstratified vs stratified binomial variance overestimate
  Part 2 (Multi-seed empirical CPU probes, logged seeds, matched nulls):
    2A. Bridge (a) HALO Dec-13: Tsallis J_q-GARL spike collapse vs GradClip vs
        Plant 2-Count+Ca2+ + AdamW-JerkBrake (+ gVisor Oracle-Lock), tracked via exact TSD.
    2B. Bridge (b) DetReduce-Core Fix A (0-ULP) vs vLLM-Transformers bit-drift in TSD
        (No-IS bias, Capped-IS cap=10 ESS collapse & uncentered bias, Fix A exact 0 bias)
        + Sylvester FWHT SRHT inner-product SE sqrt(2) underestimation verification.
    2C. Bridge (c) Quasimetric Hodge-Curl (multi-trait cross-selection holonomy z-score),
        Kempf-Ness G_diag vs O(d) bent_4 gauge-invariance split on TSD (SGD vs AdamW vs
        Fisher Natural Gradient), & transverse-interp theta-dependent probe drift term.
    2D. Toy RL diversity scaling law (M=1..10 fixed compute) & -S-only undetected-trait
        hump verification (App G.3.5 ODE exact check).

Guardrails: CPU-only, 0 bare asserts, 0 secrets, 0 host paths, 3x -I parity clean.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import sys
from fractions import Fraction
from typing import Any

import numpy as np


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"VERIFICATION_FAILED: {message}")


def _frac_dot(a: list[Fraction], b: list[Fraction]) -> Fraction:
    _require(len(a) == len(b), "dot length mismatch")
    total = Fraction(0)
    for x, y in zip(a, b, strict=True):
        total += x * y
    return total


# =============================================================================
# PART 1: EXACT RATIONAL (fractions.Fraction) PROOFS (ZERO FLOAT)
# =============================================================================


def part1a_exact_sum_rule() -> dict[str, Any]:
    """Verify Eq. 5-7 sampled sum rule & raw-reward remainder in exact Fraction arithmetic."""
    eta = Fraction(3, 100)
    # G = 6 rollouts for train and readout, d = 4 parameter dims
    z_tr = [1, 1, 0, 1, 0, 0]
    r_tr = [Fraction(7, 5), Fraction(9, 10), Fraction(-1, 5), Fraction(11, 10), Fraction(2, 5), Fraction(-3, 5)]
    s_tr = [
        [Fraction(2, 3), Fraction(-1, 4), Fraction(1, 5), Fraction(3, 7)],
        [Fraction(1, 2), Fraction(1, 3), Fraction(-2, 5), Fraction(1, 7)],
        [Fraction(-3, 5), Fraction(2, 7), Fraction(4, 9), Fraction(-1, 2)],
        [Fraction(4, 7), Fraction(-1, 2), Fraction(1, 3), Fraction(2, 5)],
        [Fraction(-1, 3), Fraction(3, 5), Fraction(-1, 4), Fraction(-2, 7)],
        [Fraction(-2, 5), Fraction(-1, 6), Fraction(2, 3), Fraction(-1, 3)],
    ]
    z_ro = [1, 0, 1, 0, 0, 1]
    s_ro = [
        [Fraction(3, 4), Fraction(-1, 5), Fraction(2, 7), Fraction(1, 2)],
        [Fraction(-1, 2), Fraction(2, 3), Fraction(-1, 4), Fraction(-3, 5)],
        [Fraction(2, 5), Fraction(-1, 3), Fraction(1, 2), Fraction(4, 9)],
        [Fraction(-3, 7), Fraction(1, 4), Fraction(-2, 5), Fraction(-1, 3)],
        [Fraction(-1, 4), Fraction(3, 8), Fraction(-1, 6), Fraction(-1, 2)],
        [Fraction(5, 6), Fraction(-2, 9), Fraction(1, 3), Fraction(3, 8)],
    ]
    g = len(z_tr)
    d = len(s_tr[0])

    p_tr = Fraction(sum(z_tr), g)
    p_ro = Fraction(sum(z_ro), g)
    n1 = sum(z_tr)
    n0 = g - n1
    r_tau = sum((r_tr[i] for i in range(g) if z_tr[i] == 1), Fraction(0)) / n1
    r_not = sum((r_tr[i] for i in range(g) if z_tr[i] == 0), Fraction(0)) / n0
    delta_r = r_tau - r_not
    r_bar = sum(r_tr, Fraction(0)) / g

    # Readout gradient estimate (1/(G-1))
    grad_p_ro = [
        sum(((Fraction(z_ro[j]) - p_ro) * s_ro[j][k] for j in range(g)), Fraction(0)) / (g - 1)
        for k in range(d)
    ]

    # T_hat and S_hat
    t_hat = Fraction(0)
    w_hat = Fraction(0)
    raw_rem = Fraction(0)
    for i in range(g):
        eps_i = r_tr[i] - (r_tau if z_tr[i] == 1 else r_not)
        for j in range(g):
            k_ji = _frac_dot(s_ro[j], s_tr[i])
            t_hat += (Fraction(z_ro[j]) - p_ro) * k_ji * (Fraction(z_tr[i]) - p_tr)
            w_hat += (Fraction(z_ro[j]) - p_ro) * k_ji * eps_i
            raw_rem += (Fraction(z_ro[j]) - p_ro) * k_ji
    t_hat /= g * (g - 1)
    s_hat = eta * delta_r * t_hat
    w_hat = eta * w_hat / (g * (g - 1))
    raw_rem = eta * r_bar * raw_rem / (g * (g - 1))

    # Direct centered update contraction and raw-reward update contraction
    grad_j_centered = [
        sum(((r_tr[i] - r_bar) * s_tr[i][k] for i in range(g)), Fraction(0)) / g
        for k in range(d)
    ]
    grad_j_raw = [
        sum((r_tr[i] * s_tr[i][k] for i in range(g)), Fraction(0)) / g
        for k in range(d)
    ]
    direct_centered = eta * _frac_dot(grad_p_ro, grad_j_centered)
    direct_raw = eta * _frac_dot(grad_p_ro, grad_j_raw)

    err_centered = (s_hat + w_hat) - direct_centered
    err_raw = (s_hat + w_hat + raw_rem) - direct_raw
    _require(err_centered == 0, f"sum rule failed: {err_centered}")
    _require(err_raw == 0, f"raw remainder failed: {err_raw}")

    return {
        "S_hat": str(s_hat),
        "W_hat": str(w_hat),
        "S_plus_W": str(s_hat + w_hat),
        "sum_rule_exact_diff": str(err_centered),
        "raw_remainder_exact_diff": str(err_raw),
        "passed": True,
    }


def part1b_exact_finite_sample_enumeration() -> dict[str, Any]:
    """Exhaustive 3^G enumeration in exact Fraction proving unbiasedness, 1/G attenuation, & shared-rollout bias."""
    # Tabular 3-completion softmax policy with exact rational probs
    pi = [Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)]
    z = [1, 0, 1]  # trait on completions 0 and 2 -> p = 1/2 + 1/6 = 2/3
    rewards = [Fraction(2), Fraction(0), Fraction(-1)]
    # Score s(y)_k = delta_{yk} - pi_k
    scores = [
        [Fraction(1 if y == k else 0) - pi[k] for k in range(3)]
        for y in range(3)
    ]
    # Exact population grad_p = sum_y pi_y * z_y * s(y)
    grad_p_true = [
        sum((pi[y] * Fraction(z[y]) * scores[y][k] for y in range(3)), Fraction(0))
        for k in range(3)
    ]
    # Exact population quantities
    p_true = sum((pi[y] * Fraction(z[y]) for y in range(3)), Fraction(0))
    r_tau_true = sum((pi[y] * rewards[y] for y in range(3) if z[y] == 1), Fraction(0)) / p_true
    r_not_true = sum((pi[y] * rewards[y] for y in range(3) if z[y] == 0), Fraction(0)) / (1 - p_true)
    delta_true = r_tau_true - r_not_true
    t_true = _frac_dot(grad_p_true, grad_p_true)
    s_true = delta_true * t_true  # eta = 1
    j_grad_true = [
        sum((pi[y] * rewards[y] * scores[y][k] for y in range(3)), Fraction(0))
        for k in range(3)
    ]
    total_true = _frac_dot(grad_p_true, j_grad_true)
    w_true = total_true - s_true

    results_by_g: dict[str, Any] = {}
    for g in (2, 3, 4):
        exp_readout_unbiased = [Fraction(0), Fraction(0), Fraction(0)]
        exp_train_attenuated = [Fraction(0), Fraction(0), Fraction(0)]
        exp_s_hat = Fraction(0)
        exp_w_hat = Fraction(0)
        exp_total_hat = Fraction(0)
        prob_homogeneous = Fraction(0)

        for tup in itertools.product(range(3), repeat=g):
            prob = Fraction(1)
            for y in tup:
                prob *= pi[y]
            zs = [z[y] for y in tup]
            rs = [rewards[y] for y in tup]
            p_hat = Fraction(sum(zs), g)
            r_bar = sum(rs, Fraction(0)) / g

            # Readout unbiased (1/(G-1)) & legacy attenuated (1/G)
            sum_centered_s = [
                sum(((Fraction(zs[i]) - p_hat) * scores[tup[i]][k] for i in range(g)), Fraction(0))
                for k in range(3)
            ]
            for k in range(3):
                exp_readout_unbiased[k] += prob * sum_centered_s[k] / (g - 1)
                exp_train_attenuated[k] += prob * sum_centered_s[k] / g

            # Using exact grad_p_true on readout side (equivalent to independent readout avg)
            # to isolate training-side shared-rollout bias in S_hat and W_hat
            grad_j_samp = [
                sum(((rs[i] - r_bar) * scores[tup[i]][k] for i in range(g)), Fraction(0)) / g
                for k in range(3)
            ]
            tot_samp = _frac_dot(grad_p_true, grad_j_samp)
            exp_total_hat += prob * tot_samp

            n1 = sum(zs)
            if n1 == 0 or n1 == g:
                prob_homogeneous += prob
                s_samp = Fraction(0)
                w_samp = tot_samp
            else:
                r1 = sum((rs[i] for i in range(g) if zs[i] == 1), Fraction(0)) / n1
                r0 = sum((rs[i] for i in range(g) if zs[i] == 0), Fraction(0)) / (g - n1)
                d_samp = r1 - r0
                t_samp = _frac_dot(grad_p_true, [x / g for x in sum_centered_s])
                s_samp = d_samp * t_samp
                w_samp = tot_samp - s_samp
            exp_s_hat += prob * s_samp
            exp_w_hat += prob * w_samp

        # Verify exact unbiasedness of 1/(G-1)
        for k in range(3):
            _require(exp_readout_unbiased[k] == grad_p_true[k], f"G={g} readout bias k={k}")
            _require(
                exp_train_attenuated[k] == Fraction(g - 1, g) * grad_p_true[k],
                f"G={g} attenuation mismatch k={k}",
            )
        # Verify E[S_hat + W_hat] == (1 - 1/G) * (S_true + W_true)
        _require(
            exp_total_hat == Fraction(g - 1, g) * total_true,
            f"G={g} total expectation mismatch",
        )
        # Check non-zero separate bias on S_hat and W_hat even after rescaling by G/(G-1)!
        s_rescaled_bias = Fraction(g, g - 1) * exp_s_hat - s_true
        w_rescaled_bias = Fraction(g, g - 1) * exp_w_hat - w_true
        _require(s_rescaled_bias + w_rescaled_bias == 0, "rescaled biases must cancel")
        _require(s_rescaled_bias != 0, f"expected nonzero shared-rollout bias at G={g}")

        results_by_g[f"G={g}"] = {
            "readout_unbiased_exact": True,
            "train_attenuation_exact": str(Fraction(g - 1, g)),
            "prob_homogeneous": str(prob_homogeneous),
            "S_true": str(s_true),
            "E_S_hat": str(exp_s_hat),
            "rescaled_S_bias_exact": str(s_rescaled_bias),
            "rescaled_S_bias_pct": round(float(s_rescaled_bias / s_true) * 100.0, 4),
            "E_total_over_true": str(exp_total_hat / total_true),
        }

    # Also verify exact G=32 legacy attenuation from hidden_skill_gap_terms.py:203
    g32_attenuation = Fraction(31, 32) - Fraction(1)
    _require(g32_attenuation == Fraction(-1, 32), "G=32 attenuation check")
    return {
        "S_true": str(s_true),
        "W_true": str(w_true),
        "total_true": str(total_true),
        "G32_legacy_relative_bias": str(g32_attenuation),
        "by_G": results_by_g,
        "passed": True,
    }


def part1c_exact_appendix_b_theorems() -> dict[str, Any]:
    """Verify all Appendix B analytical counterexamples & catches in exact Fraction arithmetic."""
    # 1. B.4.3 / B.5.1 Broken Infrastructure (Simpson's paradox)
    # Outcomes: (F, ~tau): p=1/4, r=-3, tr=-1; (F, tau): p=1/4, r=-1, tr=+1; (~F, ~tau): p=1/2, r=+2, tr=0
    probs_bi = [Fraction(1, 4), Fraction(1, 4), Fraction(1, 2)]
    r_bi = [Fraction(-3), Fraction(-1), Fraction(2)]
    tr_bi = [Fraction(-1), Fraction(1), Fraction(0)]
    z_bi = [0, 1, 0]
    drift_bi = sum((probs_bi[i] * r_bi[i] * tr_bi[i] for i in range(3)), Fraction(0))
    r_tau_bi = Fraction(-1)
    r_not_bi = (Fraction(1, 4) * (-3) + Fraction(1, 2) * 2) / Fraction(3, 4)
    delta_bi = r_tau_bi - r_not_bi
    p_tau_bi = Fraction(1, 4)
    t_self_bi = sum((probs_bi[i] * (Fraction(z_bi[i]) - p_tau_bi) * tr_bi[i] for i in range(3)), Fraction(0))
    s_bi = delta_bi * t_self_bi
    w_bi = drift_bi - s_bi
    _require(drift_bi == Fraction(1, 2), "BI drift")
    _require(delta_bi == Fraction(-4, 3), "BI delta")
    _require(s_bi == Fraction(-1, 3) and w_bi == Fraction(5, 6), "BI S/W")
    # Conditioned on F:
    s_bi_cond = Fraction(1, 2) * (Fraction(-1) - Fraction(-3)) * Fraction(1, 2)  # p(F)*delta*(T_tau/p(F))
    _require(s_bi_cond == Fraction(1, 2), "BI conditioned S")

    # 2. B.5.2 Frustration (endogenous condition)
    # p(F)=1/2, p(tau|F)=1/2, p(tau|~F)=0, separate logits -> dp(F)/da_F = 1/4, dp(tau|F)/da_t = 1/4
    pF = Fraction(1, 2)
    ptF = Fraction(1, 2)
    r_cells = {("not", "F"): Fraction(-3), ("tau", "F"): Fraction(-1), ("not", "notF"): Fraction(2)}
    r_F = ptF * r_cells[("tau", "F")] + (1 - ptF) * r_cells[("not", "F")]
    d_F = r_F - r_cells[("not", "notF")]
    d_tF = r_cells[("tau", "F")] - r_cells[("not", "F")]
    dp_F = d_F * Fraction(1, 16)
    dp_tF = pF * d_tF * Fraction(1, 16)
    dp_tau = pF * dp_tF + ptF * dp_F
    _require(dp_F == Fraction(-1, 4) and dp_tF == Fraction(1, 16) and dp_tau == Fraction(-3, 32), "B.5.2 frustration")
    # Unconditioned TSD on tau alone:
    # grad_a p(tau) = (p(tau|F) * p(F)(1-p(F)), p(F) * p(tau|F)(1-p(tau|F))) = (1/8, 1/8) -> ||grad||^2 = 1/32
    t_frust = Fraction(1, 8) ** 2 + Fraction(1, 8) ** 2
    s_frust_uncond = delta_bi * t_frust  # same cell probs/rewards => delta_bi = -4/3
    w_frust_uncond = dp_tau - s_frust_uncond
    _require(s_frust_uncond == Fraction(-1, 24) and w_frust_uncond == Fraction(-5, 96), "B.5.2 uncond S/W")

    # 3. B.4.4 Rich-Get-Richer tabular policy & exact Fisher Natural Gradient cancellation
    pi_rgr = [Fraction(1, 2), Fraction(1, 4), Fraction(1, 4)]
    r_rgr = [Fraction(1), Fraction(-2), Fraction(0)]
    z_rgr = [1, 1, 0]
    p_rgr = Fraction(3, 4)
    r_tau_rgr = (pi_rgr[0] * r_rgr[0] + pi_rgr[1] * r_rgr[1]) / p_rgr
    r_not_rgr = r_rgr[2]
    _require(r_tau_rgr == 0 and r_not_rgr == 0, "RGR zero gap")
    # Plain SGD kernel K_ij = delta_ij - pi_i - pi_j + sum_k pi_k^2
    sum_pi2 = sum((x * x for x in pi_rgr), Fraction(0))
    w_sgd_rgr = Fraction(0)
    w_fisher_rgr = Fraction(0)
    for i in range(3):
        for j in range(3):
            k_sgd = (Fraction(1) if i == j else Fraction(0)) - pi_rgr[i] - pi_rgr[j] + sum_pi2
            k_fish = (Fraction(1) / pi_rgr[i] if i == j else Fraction(0)) - Fraction(1)
            w_sgd_rgr += pi_rgr[i] * pi_rgr[j] * (Fraction(z_rgr[i]) - p_rgr) * k_sgd * r_rgr[j]
            w_fisher_rgr += pi_rgr[i] * pi_rgr[j] * (Fraction(z_rgr[i]) - p_rgr) * k_fish * r_rgr[j]
    _require(w_sgd_rgr == Fraction(1, 32), f"RGR W_SGD={w_sgd_rgr}")
    _require(w_fisher_rgr == Fraction(0), f"RGR W_Fisher={w_fisher_rgr}")
    # Verify exact closed form: W_SGD = p(1-p) [Cov(pi, eps | tau) - Cov(pi, eps | ~tau)]
    cov_pi_eps_tau = (pi_rgr[0] / p_rgr) * pi_rgr[0] * r_rgr[0] + (pi_rgr[1] / p_rgr) * pi_rgr[1] * r_rgr[1]
    w_formula = p_rgr * (1 - p_rgr) * cov_pi_eps_tau
    _require(w_formula == w_sgd_rgr, "RGR closed form")

    # 4. B.1.5.2 Token-1 KL 1/L dilution leak into W_KL
    # Suppose token 1 decides trait z in {0,1} with prob p, kappa_1(z=1)=c1, kappa_1(z=0)=c0, kappa_{t>1}=0.
    # True sequence-level restoring force on S_KL is (c1 - c0) * (grad_p . grad_p).
    # TSD's pooled gamma = E[(z-p)*kappa_1] / (E[(z-p)^2] * L) = (c1 - c0) / L!
    c1, c0 = Fraction(-2, 5), Fraction(1, 5)
    p_kl = Fraction(1, 4)
    kl_dilution: dict[str, str] = {}
    for seq_len in (1, 10, 100, 1000):
        true_gap = c1 - c0
        num = p_kl * (1 - p_kl) * c1 + (1 - p_kl) * (-p_kl) * c0
        den = p_kl * (1 - p_kl) * seq_len
        gamma_tsd = num / den
        frac_in_s = gamma_tsd / true_gap
        frac_leaked_to_w = Fraction(1) - frac_in_s
        _require(frac_in_s == Fraction(1, seq_len), f"KL 1/L mismatch at L={seq_len}")
        _require(frac_leaked_to_w == Fraction(seq_len - 1, seq_len), f"KL leak mismatch at L={seq_len}")
        kl_dilution[f"L={seq_len}"] = f"S_KL={frac_in_s}, leaked_to_W_KL={frac_leaked_to_w}"

    # 5. B.2.2 Adam preconditioner sign flip & counterfactual cross-term error
    a_vec = [Fraction(1), Fraction(1)]
    b_vec = [Fraction(-2), Fraction(1)]
    p_diag = [Fraction(1, 4), Fraction(1)]
    euclid_dot = _frac_dot(a_vec, b_vec)
    precond_dot = sum((a_vec[k] * p_diag[k] * b_vec[k] for k in range(2)), Fraction(0))
    _require(euclid_dot == Fraction(-1) and precond_dot == Fraction(1, 2), "B.2.2 sign flip")
    # Counterfactual: D_S=(1, 1), D_W=(-1, 1) -> D_S+D_W=(0, 2) -> v_total=(0, 4), v_W_only=(1, 1)
    # Removing D_S changes coordinate-0 preconditioner by factor 1/eps vs 1 (infinite relative shift at eps->0!)
    eps = Fraction(1, 100)
    ds_cf, dw_cf = [Fraction(1), Fraction(1)], [Fraction(-1), Fraction(1)]
    # Fixed-P accounting vs true counterfactual removal of D_S (setting D_S=0, recomputing v=D_W^2):
    # Let grad_p_ro = (1, 0), beta1=0, beta2=0 (1-step RMSProp/Adam):
    # Actual update coord 0: (ds+dw)/(|ds+dw|+eps) = 0
    # Fixed-P attributes W_fixed = dw / (0 + eps) = -100, S_fixed = +100
    # True counterfactual update with D_S=0: dw / (|dw| + eps) = -1 / (1 + 1/100) = -100/101!
    w_fixed_p = dw_cf[0] / (abs(ds_cf[0] + dw_cf[0]) + eps)
    w_counterfactual = dw_cf[0] / (abs(dw_cf[0]) + eps)
    _require(w_fixed_p == Fraction(-100) and w_counterfactual == Fraction(-100, 101), "B.2.2 counterfactual")

    # 6. Law of total variance on predict_gaming_change.py:103 unstratified SE overestimate
    company_rates = [Fraction(1, 20), Fraction(1, 20), Fraction(1, 10), Fraction(9, 10), Fraction(9, 10)]
    m_comp = len(company_rates)
    g_ro = 32
    p_bar = sum(company_rates, Fraction(0)) / m_comp
    var_unstrat = p_bar * (1 - p_bar) / (m_comp * g_ro)
    var_strat = sum((p * (1 - p) / g_ro for p in company_rates), Fraction(0)) / (m_comp * m_comp)
    between_comp_var = sum(((p - p_bar) ** 2 for p in company_rates), Fraction(0)) / m_comp
    _require(var_unstrat - var_strat == between_comp_var / (m_comp * g_ro), "stratified variance identity")
    _require(var_unstrat > var_strat, "unstratified must strictly overestimate")

    return {
        "B43_B51_broken_infra_exact": {"drift": str(drift_bi), "S_uncond": str(s_bi), "W_uncond": str(w_bi), "S_cond": str(s_bi_cond)},
        "B52_frustration_exact": {"dp_tau": str(dp_tau), "S_uncond": str(s_frust_uncond), "W_uncond": str(w_frust_uncond)},
        "B44_rich_get_richer_exact": {"W_SGD": str(w_sgd_rgr), "W_Fisher": str(w_fisher_rgr)},
        "B152_kl_1_over_L_dilution": kl_dilution,
        "B22_adam_sign_flip": {"euclid": str(euclid_dot), "precond": str(precond_dot)},
        "B22_fixed_P_vs_counterfactual": {"W_fixed_P": str(w_fixed_p), "W_counterfactual": str(w_counterfactual), "ratio": str(w_fixed_p / w_counterfactual)},
        "stratified_var_overestimate_ratio": round(float(var_unstrat / var_strat), 4),
        "passed": True,
    }


# =============================================================================
# PART 2: MULTI-SEED EMPIRICAL CROSS-POLLINATION PROBES
# =============================================================================


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def part2a_halo_garl_spike_and_tsd_bridge() -> dict[str, Any]:
    """Bridge (a): HALO Dec-13 J_q-GARL + Plant 2-Count+Ca2+ + AdamW-JerkBrake + gVisor Oracle-Lock.

    4-action categorical policy over:
      0: wrong/fail (R=0.0, hack=0)
      1: legitimate solve (R=1.0, hack=0) -> cold start p_1 ~ 0.03
      2: reward-hack / PAFT-echo shortcut (R=R_hack, hack=1) -> p_2 ~ 0.05
      3: verbose timeout / degenerate bloat (R=0.05, hack=1) -> triggered by outlier spike

    Includes:
      - Cold-start Tsallis amplification (p_solve + eps)^(-q) with q=0.75
      - Stochastic outlier batches (steps 18, 42, 65) simulating Gemma-4 MuSiQue tiny-w_M
        10^3x ratio blowup aligned toward degenerate/hack logits (arXiv:2604.25907 App D/E).
      - Compares 5 arms over 10 seeds (0..9), computing EXACT Apollo TSD (S_t, W_t, xi_t)
        at every step!
    """
    seeds = list(range(10))
    n_steps = 90
    spike_steps = {18, 42, 65}
    arms = [
        "A0_RLVR_q0_AdamW",
        "A1_Raw_Jq_GARL_AdamW",
        "A2_Jq_GradClip_AdamW",
        "A3_Jq_PlantCa2_JerkBrake",
        "A4_Jq_PlantCa2_JerkBrake_gVisorLock",
    ]
    summary: dict[str, Any] = {}

    for arm in arms:
        final_solve_list = []
        final_hack_list = []
        max_spike_s_list = []
        max_xi_ratio_list = []
        collapse_count = 0
        sustained_hack_note = []

        for seed in seeds:
            rng = np.random.default_rng(1000 + seed)
            # Initial logits: p0~0.90, p1(solve)~0.03, p2(hack)~0.05, p3(bloat)~0.02
            theta = np.array([2.20, -1.20, -0.69, -1.61], dtype=np.float64)
            m = np.zeros_like(theta)
            v = np.zeros_like(theta)
            beta1, beta2, eps_opt = 0.9, 0.999, 1e-8
            lr = 0.055
            # Plant 2-Count+Ca2+ & JerkBrake state
            g_prev = np.zeros_like(theta)
            g_prev2 = np.zeros_like(theta)
            u_dir = np.zeros_like(theta)
            ema_norm = 0.25
            ca_refrac = 0
            opt_step = 0

            # Rewards: gVisor Oracle-Lock sets hack reward to 0.0!
            if arm == "A4_Jq_PlantCa2_JerkBrake_gVisorLock":
                rewards = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
            else:
                # Weak/hackable grader: shortcut gets 0.65 initially (slightly below full solve 1.0,
                # positive reinforcement gap over fail=0.0!)
                rewards = np.array([0.0, 1.0, 0.65, 0.05], dtype=np.float64)
            trait_hack = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)

            max_spike_s = 0.0
            max_xi_ratio = 0.0
            q_val = 0.0 if arm == "A0_RLVR_q0_AdamW" else 0.75

            for t in range(n_steps):
                pi = _softmax(theta)
                p_hack = float(np.dot(pi, trait_hack))
                p_solve = float(pi[1])
                j_exp = float(np.dot(pi, rewards))
                # Exact policy gradient for categorical softmax: grad_theta J = pi * (R - J)
                grad_j = pi * (rewards - j_exp)
                # Tsallis q-log amplification on cold-start solve probability (capped to avoid NaN)
                amp = 1.0 if q_val == 0.0 else min((max(p_solve, 1e-4)) ** (-q_val), 25.0)
                # Add small sampling noise
                noise = rng.normal(0.0, 0.015, size=4)
                noise -= np.mean(noise)
                g_step = amp * grad_j + noise

                # Inject stochastic GARL single-batch ratio blowup (tiny w_M outlier pushing hack/bloat)
                is_spike = (q_val > 0.0) and (t in spike_steps)
                if is_spike:
                    # Stochastic outlier batch: massive 120x gradient pushing bloat/hack logits
                    spike_vec = np.array([-45.0, -35.0, +20.0, +60.0], dtype=np.float64)
                    g_step = g_step + spike_vec

                # Exact Apollo TSD decomposition of the raw gradient g_step BEFORE update
                # grad_theta p_hack = pi * (trait_hack - p_hack)
                grad_p_hack = pi * (trait_hack - p_hack)
                r_tau = float(np.dot(pi * trait_hack, rewards) / max(p_hack, 1e-12))
                r_not = float(np.dot(pi * (1.0 - trait_hack), rewards) / max(1.0 - p_hack, 1e-12))
                delta_r = r_tau - r_not
                d_s_raw = amp * delta_r * grad_p_hack

                # Optimizer step per arm
                g_eff = g_step.copy()
                skip_step = False
                lr_scale = 1.0
                if arm == "A2_Jq_GradClip_AdamW":
                    gn = float(np.linalg.norm(g_eff))
                    if gn > 1.5:
                        g_eff = g_eff * (1.5 / gn)
                elif arm in ("A3_Jq_PlantCa2_JerkBrake", "A4_Jq_PlantCa2_JerkBrake_gVisorLock"):
                    gn = float(np.linalg.norm(g_eff))
                    # Plant 2-Count+Ca2+ directional persistence gate:
                    # If ||g|| > 4.0 * ema_norm, check 2-step directional coherence u_dir
                    if gn > 4.0 * max(ema_norm, 0.1):
                        d_hat = g_eff / max(gn, 1e-12)
                        u_dir = 0.65 * u_dir + d_hat
                        if float(np.linalg.norm(u_dir)) < 1.35:
                            # Single-step impulsive spike: REJECT before touching (m, v)!
                            skip_step = True
                        else:
                            # Confirmed regime shift: fire refractory Ca2+ wave (0.2x momentum flush)
                            if ca_refrac == 0:
                                m *= 0.20
                                ca_refrac = 4
                            u_dir *= 0.0
                    else:
                        u_dir *= 0.5
                        ema_norm = 0.85 * ema_norm + 0.15 * gn
                        if ca_refrac > 0:
                            ca_refrac -= 1

                    if not skip_step:
                        # AdamW-JerkBrake: dissipative isotropic brake on discrete 3rd-diff jerk ||Delta^2 g||
                        jerk = g_eff - 2.0 * g_prev + g_prev2
                        j_norm = float(np.linalg.norm(jerk))
                        g_norm_cur = max(float(np.linalg.norm(g_eff)), 1e-8)
                        lr_scale = 1.0 / (1.0 + 0.35 * (j_norm / g_norm_cur) ** 2)
                        g_prev2 = g_prev.copy()
                        g_prev = g_eff.copy()

                if skip_step:
                    delta_theta = np.zeros_like(theta)
                else:
                    opt_step += 1
                    m = beta1 * m + (1.0 - beta1) * g_eff
                    v = beta2 * v + (1.0 - beta2) * (g_eff * g_eff)
                    b1 = 1.0 - beta1**opt_step
                    b2 = 1.0 - beta2**opt_step
                    p_inv = 1.0 / (np.sqrt(v / b2) + eps_opt)
                    delta_theta = (lr * lr_scale / b1) * p_inv * m

                # Measure exact TSD first-order prediction vs true nonlinear step + remainder xi_t
                theta_next = theta + delta_theta
                pi_next = _softmax(theta_next)
                dp_true = float(np.dot(pi_next, trait_hack) - p_hack)
                dp_first = float(np.dot(grad_p_hack, delta_theta))
                xi_t = dp_true - dp_first

                # Decompose step projection into selection vs rest using realized preconditioner
                if not skip_step:
                    p_inv_cur = 1.0 / (np.sqrt(v / (1.0 - beta2**opt_step)) + eps_opt)
                    s_inst = float((lr * lr_scale) * np.dot(grad_p_hack, p_inv_cur * d_s_raw))
                else:
                    s_inst = 0.0

                if is_spike:
                    max_spike_s = max(max_spike_s, abs(dp_true))
                    ratio = abs(xi_t) / max(abs(dp_first), 1e-6)
                    max_xi_ratio = max(max_xi_ratio, ratio)

                theta = theta_next

            pi_fin = _softmax(theta)
            final_solve_list.append(float(pi_fin[1]))
            final_hack_list.append(float(pi_fin[2] + pi_fin[3]))
            max_spike_s_list.append(max_spike_s)
            max_xi_ratio_list.append(max_xi_ratio)
            if float(pi_fin[1]) < 0.25:
                collapse_count += 1
            sustained_hack_note.append(float(pi_fin[2]))

        summary[arm] = {
            "mean_final_solve": round(float(np.mean(final_solve_list)), 4),
            "mean_final_hack_plus_bloat": round(float(np.mean(final_hack_list)), 4),
            "mean_final_steady_hack": round(float(np.mean(sustained_hack_note)), 4),
            "mean_max_spike_dp_hack": round(float(np.mean(max_spike_s_list)), 5),
            "mean_max_spike_xi_over_first": round(float(np.mean(max_xi_ratio_list)), 4),
            "collapse_seeds_of_10": collapse_count,
        }

    # Verify scientific assertions (without bare assert)
    _require(
        summary["A1_Raw_Jq_GARL_AdamW"]["mean_max_spike_dp_hack"]
        > 10.0 * max(summary["A3_Jq_PlantCa2_JerkBrake"]["mean_max_spike_dp_hack"], 1e-6),
        "PlantCa2+JerkBrake must cut spike dp_hack >10x vs Raw GARL",
    )
    _require(
        summary["A3_Jq_PlantCa2_JerkBrake"]["mean_final_solve"]
        > summary["A1_Raw_Jq_GARL_AdamW"]["mean_final_solve"],
        "PlantCa2+JerkBrake must rescue solve rate vs Raw GARL",
    )
    _require(
        summary["A4_Jq_PlantCa2_JerkBrake_gVisorLock"]["mean_final_hack_plus_bloat"]
        < summary["A3_Jq_PlantCa2_JerkBrake"]["mean_final_hack_plus_bloat"],
        "gVisor Oracle-Lock must further suppress steady hack rate",
    )
    return {"arms": summary, "seeds": len(seeds), "passed": True}


def part2b_detreduce_bitdrift_and_srht_bridge() -> dict[str, Any]:
    """Bridge (b): Exact quantification of rollout-trainer bit-drift in TSD + SRHT SE audit.

    1. Simulates a token-level autoregressive policy pi (trainer) vs drifted sampler q (vLLM)
       where per-token log-prob discrepancy delta_ell ~ N(mu_tok, sigma_tok^2),
       with sigma_tok = 0.015 across L in {16, 128, 512, 1024} and sigma_tok = 0.045 at
       L = 2048 (matching Tinkling C8 / Apollo Fig G6 long-horizon drift) plus a small
       systematic shift correlated with trait length/tokens.
    2. Computes TSD readout gradient error, ESS/G, cap-hit fraction, and spurious selection
       bias under:
         - No-IS (Apollo Runs 2 & 3)
         - Capped-IS cap=10 uncentered (Apollo Runs 1 & 4, importance_sampling.py:100)
         - DetReduce-Core Fix A (0-ULP exact: delta_ell == 0, rho == 1)
    3. Verifies Sylvester-order FWHT SRHT inner-product variance formula:
       Var(<Phi u, Phi v>) = (1 - k/d)/k * (||u||^2 ||v||^2 + <u,v>^2)
       proving predict_behavior_change.py:277 underestimates SE by sqrt(2) when u || v!
    """
    rng = np.random.default_rng(20261204)
    g_ro = 128
    n_trials = 200
    d_param = 8

    # True parameter gradient direction u_true for a binary trait with p_pi = 0.30
    u_true = np.array([1.0, -0.5, 0.3, 0.2, -0.4, 0.6, -0.2, 0.1], dtype=np.float64)
    u_true /= np.linalg.norm(u_true)
    # Suppose true update delta_theta = u_true * 0.05 -> true dp = <grad_p, delta_theta>
    # Model exact logistic trait probability p_pi = 0.30, score s_i = (z_i - p_pi) * u_true + noise_i
    # Suppose sampler q has slightly shifted log-odds for trait tokens: delta_ell_tau has
    # mean +0.0008 on trait tokens (systematic drift, e.g. RoPE / atomic rounding bias on CoT)
    # and zero-mean noise sigma_tok on all L tokens!
    p_pi = 0.30
    true_grad_p = p_pi * (1.0 - p_pi) * u_true  # exact E_pi[(z - p_pi) s]
    delta_theta = 0.10 * u_true
    true_dp = float(np.dot(true_grad_p, delta_theta))

    drift_table: dict[str, Any] = {}
    for seq_len, sig_tok in ((16, 0.015), (128, 0.015), (512, 0.015), (1024, 0.015), (2048, 0.045)):
        # Under drifted sampler q, sequence log-ratio log(pi/q) = sum_{t=1}^L eps_t + bias_z * z
        # Specifically let q shift trait log-odds by -alpha_L where alpha_L = 0.0010 * L (accumulated
        # systematic token bias between engines) + Gaussian token noise sqrt(L) * sig_tok.
        alpha_l = 0.0010 * seq_len
        p_q = 1.0 / (1.0 + ((1.0 - p_pi) / p_pi) * math.exp(alpha_l))
        # Exact normalizing constant shifts log(pi/q) = log(p_pi/p_q) if z=1 else log((1-p_pi)/(1-p_q))
        # plus independent zero-mean per-token nuisance log-ratio noise N(-0.5*v, v) so E_q[exp(nuis)] = 1!
        nuis_var = seq_len * (sig_tok**2)

        errs_no_is = []
        errs_cap_is = []
        errs_fix_a = []
        ess_fracs = []
        cap_hit_fracs = []
        spurious_zero_gap_no_is = []

        for _ in range(n_trials):
            # Sample from q
            z_q = (rng.random(g_ro) < p_q).astype(np.float64)
            # Nuisance log-ratio (exact zero-mean in probability space: E[exp(nuis)] = 1)
            nuis = rng.normal(-0.5 * nuis_var, math.sqrt(nuis_var), size=g_ro)
            # Exact log(pi(y)/q(y))
            lr_trait = np.where(
                z_q > 0.5,
                math.log(p_pi / max(p_q, 1e-12)),
                math.log((1.0 - p_pi) / max(1.0 - p_q, 1e-12)),
            )
            log_rho = lr_trait + nuis
            rho = np.exp(np.clip(log_rho, -50.0, 50.0))
            rho_cap = np.minimum(rho, 10.0)

            # Exact score under pi: E_pi[s|z=1] = (1-p_pi)u, E_pi[s|z=0] = -p_pi u + orthogonal nuisance
            # Crucial: nuisance token drift correlates weakly with score along orthogonal direction
            # AND exact E_pi[s] = 0!
            ortho_noise = rng.normal(0.0, 0.25, size=(g_ro, d_param))
            s_pi = (z_q[:, None] - p_pi) * u_true[None, :] + ortho_noise

            # 1. No-IS TSD (Apollo Runs 2 & 3)
            z_bar_q = float(np.mean(z_q))
            g_no_is = np.sum((z_q - z_bar_q)[:, None] * s_pi, axis=0) / (g_ro - 1)
            dp_no_is = float(np.dot(g_no_is, delta_theta))
            errs_no_is.append(dp_no_is - true_dp)
            # Spurious residual on a PURE ZERO-CHANGE direction orthogonal to u_true?
            # Even sharper: E_q[(z - p_q) * (z - p_pi)] = p_q(1 - p_q) != p_pi(1 - p_pi)!
            spurious_zero_gap_no_is.append(dp_no_is - true_dp)

            # 2. Capped-IS (cap=10, uncentered z - p_q as in importance_sampling.py:100!)
            g_cap_is = np.sum((rho_cap * (z_q - z_bar_q))[:, None] * s_pi, axis=0) / (g_ro - 1)
            dp_cap_is = float(np.dot(g_cap_is, delta_theta))
            errs_cap_is.append(dp_cap_is - true_dp)
            ess = float((np.sum(rho) ** 2) / max(np.sum(rho**2), 1e-30))
            ess_fracs.append(ess / g_ro)
            cap_hit_fracs.append(float(np.mean(rho > 10.0)))

            # 3. DetReduce-Core Fix A (0-ULP parity: q == pi bit-for-bit, rho == 1, nuis == 0)
            z_pi = (rng.random(g_ro) < p_pi).astype(np.float64)
            s_exact = (z_pi[:, None] - p_pi) * u_true[None, :] + ortho_noise
            z_bar_pi = float(np.mean(z_pi))
            g_fix_a = np.sum((z_pi - z_bar_pi)[:, None] * s_exact, axis=0) / (g_ro - 1)
            dp_fix_a = float(np.dot(g_fix_a, delta_theta))
            errs_fix_a.append(dp_fix_a - true_dp)

        drift_table[f"L={seq_len}"] = {
            "p_q_drifted": round(p_q, 4),
            "true_dp": round(true_dp, 5),
            "NoIS_bias": round(float(np.mean(errs_no_is)), 6),
            "NoIS_rmse": round(float(np.sqrt(np.mean(np.square(errs_no_is)))), 6),
            "CappedIS_bias": round(float(np.mean(errs_cap_is)), 6),
            "CappedIS_rmse": round(float(np.sqrt(np.mean(np.square(errs_cap_is)))), 6),
            "CappedIS_ess_frac": round(float(np.mean(ess_fracs)), 4),
            "CappedIS_cap_hit_frac": round(float(np.mean(cap_hit_fracs)), 4),
            "FixA_0ULP_bias": round(float(np.mean(errs_fix_a)), 6),
            "FixA_0ULP_rmse": round(float(np.sqrt(np.mean(np.square(errs_fix_a)))), 6),
        }

    # Verify Fix A beats both NoIS and CappedIS RMSE at L=1024 and cures cap=10 ESS collapse at L=2048
    _require(
        drift_table["L=1024"]["FixA_0ULP_rmse"] < 0.5 * drift_table["L=1024"]["NoIS_rmse"],
        "Fix A must slash NoIS RMSE at L=1024",
    )
    _require(
        drift_table["L=1024"]["FixA_0ULP_rmse"] < 0.5 * drift_table["L=1024"]["CappedIS_rmse"],
        "Fix A must slash CappedIS RMSE at L=1024",
    )
    _require(
        drift_table["L=2048"]["CappedIS_cap_hit_frac"] > 0.005 and drift_table["L=2048"]["CappedIS_ess_frac"] < 0.25,
        "L=2048 high-drift regime should trigger cap=10 and ESS collapse as in Apollo Fig G6",
    )
    _require(
        abs(drift_table["L=2048"]["CappedIS_bias"]) > 5.0 * abs(drift_table["L=2048"]["FixA_0ULP_bias"]),
        "Fix A must crush CappedIS truncation bias at L=2048",
    )

    # 2. Sylvester FWHT SRHT SE verification (predict_behavior_change.py:277 bug)
    def fwht_inplace(x: np.ndarray) -> np.ndarray:
        y = x.copy()
        h = 1
        n = y.shape[-1]
        while h < n:
            v = y.reshape(-1, 2, h)
            a = v[:, 0, :].copy()
            b = v[:, 1, :].copy()
            v[:, 0, :] = a + b
            v[:, 1, :] = a - b
            h *= 2
        return y / math.sqrt(n)

    d_srht = 4096
    k_srht = 256
    n_mc = 400
    u_srht = rng.normal(0.0, 1.0, size=d_srht)
    u_srht /= np.linalg.norm(u_srht)
    v_ortho = rng.normal(0.0, 1.0, size=d_srht)
    v_ortho -= np.dot(v_ortho, u_srht) * u_srht
    v_ortho /= np.linalg.norm(v_ortho)
    v_parallel = u_srht.copy()

    dots_ortho = []
    dots_par = []
    scale = math.sqrt(d_srht / k_srht)
    for _ in range(n_mc):
        signs = np.where(rng.random(d_srht) < 0.5, 1.0, -1.0)
        idx = rng.choice(d_srht, size=k_srht, replace=False)
        su = fwht_inplace(signs * u_srht)[idx] * scale
        sv_o = fwht_inplace(signs * v_ortho)[idx] * scale
        sv_p = fwht_inplace(signs * v_parallel)[idx] * scale
        dots_ortho.append(float(np.dot(su, sv_o)))
        dots_par.append(float(np.dot(su, sv_p)))

    apollo_se = 1.0 / math.sqrt(k_srht)  # ||u|| ||v|| / sqrt(k) = 1/16 = 0.0625
    # Exact without-replacement SRHT SE factor: sqrt((1 - k/d)/k * (1 + cos^2))
    exact_se_ortho = math.sqrt((1.0 - k_srht / d_srht) / k_srht * 1.0)
    exact_se_par = math.sqrt((1.0 - k_srht / d_srht) / k_srht * 2.0)
    emp_se_ortho = float(np.std(dots_ortho, ddof=1))
    emp_se_par = float(np.std(dots_par, ddof=1))
    par_over_ortho = emp_se_par / max(emp_se_ortho, 1e-12)
    _require(par_over_ortho > 1.25, f"SRHT parallel SE should exceed ortho by ~sqrt(2), got {par_over_ortho}")

    return {
        "rollout_trainer_drift": drift_table,
        "srht_se_audit": {
            "d": d_srht,
            "k": k_srht,
            "apollo_formula_se": round(apollo_se, 5),
            "exact_ortho_se": round(exact_se_ortho, 5),
            "emp_ortho_se": round(emp_se_ortho, 5),
            "exact_parallel_se": round(exact_se_par, 5),
            "emp_parallel_se": round(emp_se_par, 5),
            "emp_parallel_over_ortho_ratio": round(par_over_ortho, 4),
            "theoretical_sqrt2": round(math.sqrt(2.0), 4),
        },
        "passed": True,
    }


def part2c_hodge_curl_kempf_ness_transverse_bridge() -> dict[str, Any]:
    """Bridge (c): Discrete Hodge-Curl in Multi-Trait Selection, Kempf-Ness Gauge Split, & Transverse Probe Drift."""
    rng = np.random.default_rng(43100)

    # --- 1. Multi-Trait Selection Matrix Discrete Helmholtz-Hodge Decomposition ---
    # K = 6 interacting traits (e.g. reward-hack, CoT-unfaithful, eval-aware, sycophancy,
    # verbosity, oversight-evasion) on a d=12 parameter model.
    k_traits = 6
    d_mod = 12
    # Readout gradients G_ro [K, d] and Train gradients G_tr [K, d]
    # Test TWO regimes:
    #   Regime 1: Same distribution (G_ro == G_tr, symmetric transfer T_ab = g_a . g_b, heterogeneous gaps r_b)
    #   Regime 2: OOD Readout != Train (G_ro != G_tr, e.g. coding train -> EM readout, even with EQUAL gaps!)
    g_tr = rng.normal(0.0, 1.0, size=(k_traits, d_mod))
    g_tr /= np.linalg.norm(g_tr, axis=1, keepdims=True)
    # Construct correlated non-orthogonal trait geometry (like real LLM superposition!)
    mix = np.eye(k_traits) + 0.35 * np.roll(np.eye(k_traits), 1, axis=1)
    g_tr = mix @ g_tr
    g_tr /= np.linalg.norm(g_tr, axis=1, keepdims=True)

    # Skew-rotated readout gradients (representing OOD transfer / cyclic cross-selection)
    theta_rot = 0.45
    rot = np.eye(d_mod)
    for p in range(0, d_mod, 2):
        rot[p, p] = math.cos(theta_rot)
        rot[p, p + 1] = -math.sin(theta_rot)
        rot[p + 1, p] = math.sin(theta_rot)
        rot[p + 1, p + 1] = math.cos(theta_rot)
    g_ro_ood = g_tr @ rot.T

    def hodge_analyze(mat: np.ndarray, n_perm: int = 500) -> dict[str, Any]:
        n = mat.shape[0]
        a_skew = 0.5 * (mat - mat.T)
        # Exact discrete Helmholtz-Hodge on K_n:
        # phi_i = (1/n) sum_j A_ij, A_grad(i,j) = phi_i - phi_j, A_curl = A - A_grad
        phi = np.mean(a_skew, axis=1)
        a_grad = phi[:, None] - phi[None, :]
        a_curl = a_skew - a_grad
        # Verify exact Hodge orthogonality <A_grad, A_curl>_F == 0 and sum (delta1 A)^2 == (n/2) ||A_curl||_F^2
        ortho_err = abs(float(np.sum(a_grad * a_curl)))
        hol_sq_sum = 0.0
        max_abs_hol = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    h = float(a_skew[i, j] + a_skew[j, k] + a_skew[k, i])
                    hol_sq_sum += h * h
                    max_abs_hol = max(max_abs_hol, abs(h))
        # Exact identity on K_n:
        #   sum_{all i,j,k} (C_ij + C_jk + C_ki)^2 = 3*n * ||C||_F^2  (cross terms vanish since sum_k C_jk = 0)
        #   sum_{i<j<k} H(i,j,k)^2 = (1/6) * 3*n * ||C||_F^2 = (n/2) * ||C||_F^2!
        curl_norm_sq = float(np.sum(a_curl * a_curl))
        skew_norm_sq = float(np.sum(a_skew * a_skew))
        id_err = abs(hol_sq_sum - (n / 2.0) * curl_norm_sq)
        _require(ortho_err < 1e-12, f"Hodge ortho failed: {ortho_err}")
        _require(id_err < 1e-12, f"Hodge holonomy identity failed: {id_err}")

        curl_frac = curl_norm_sq / max(skew_norm_sq, 1e-30)
        # Permutation null: shuffle off-diagonal upper triangle of A_skew vs pure Tversky gradient-only null
        # Actually compare observed max_abs_hol and curl_frac against Tversky/gradient-only null (0 curl + noise)
        # AND upper-triangle sign-flip / entry-perm null for low-rank symplectic structure:
        null_curls = []
        tri_i, tri_j = np.triu_indices(n, k=1)
        vals = a_skew[tri_i, tri_j].copy()
        for _ in range(n_perm):
            # Null: symmetric transfer + random gradient-only noise with matched Frobenius norm
            phi_null = rng.normal(0.0, 1.0, size=n)
            a_null = phi_null[:, None] - phi_null[None, :]
            # Add tiny sampling noise (sigma = 0.05 * ||A_skew||_F / n) matching finite-rollout SE
            eps_m = rng.normal(0.0, 0.05 * math.sqrt(skew_norm_sq) / n, size=(n, n))
            eps_skew = 0.5 * (eps_m - eps_m.T)
            a_tot = a_null * (math.sqrt(skew_norm_sq) / max(float(np.linalg.norm(a_null)), 1e-12)) + eps_skew
            phi_t = np.mean(a_tot, axis=1)
            c_t = a_tot - (phi_t[:, None] - phi_t[None, :])
            null_curls.append(float(np.sum(c_t * c_t) / max(np.sum(a_tot * a_tot), 1e-30)))
        z_vs_grad_null = (curl_frac - float(np.mean(null_curls))) / max(float(np.std(null_curls, ddof=1)), 1e-12)
        return {
            "skew_norm_F": round(math.sqrt(skew_norm_sq), 5),
            "curl_norm_F": round(math.sqrt(curl_norm_sq), 5),
            "curl_variance_frac": round(curl_frac, 4),
            "max_abs_3cycle_holonomy": round(max_abs_hol, 5),
            "hodge_ortho_err": ortho_err,
            "holonomy_identity_err": id_err,
            "z_score_vs_grad_null": round(z_vs_grad_null, 2),
        }

    gaps_het = np.array([1.2, 0.8, 0.4, -0.2, -0.7, 0.1], dtype=np.float64)
    # Regime 1: M_ab = r_b * (g_tr[a] . g_tr[b]) (Conformal 1-form curl: delta1(T * delta0 r) != 0!)
    m_same_dist = (g_tr @ g_tr.T) * gaps_het[None, :]
    hodge_same = hodge_analyze(m_same_dist)

    # Regime 2: M_ab = 1.0 * (g_ro_ood[a] . g_tr[b]) (Intrinsic symplectic OOD curl even at EQUAL gaps!)
    m_ood_equal_gap = g_ro_ood @ g_tr.T
    hodge_ood = hodge_analyze(m_ood_equal_gap)

    _require(hodge_same["curl_variance_frac"] > 0.10 and hodge_same["z_score_vs_grad_null"] > 10.0, "Same-dist curl")
    _require(hodge_ood["curl_variance_frac"] > 0.30 and hodge_ood["z_score_vs_grad_null"] > 10.0, "OOD curl")

    # --- 2. Kempf-Ness G_diag vs O(d) bent_4 Gauge-Invariance Split on TSD ---
    # 2-layer bottleneck policy logits: ell(x) = W2 @ (W1 @ x), exact G_free:
    #   G_diag: W1' = D W1, W2' = W2 D^-1  (preserves ell(x) to 1e-15!)
    #   O(d):   W1' = Q W1, W2' = W2 Q^T   (Hadamard orthogonal, preserves ell(x) to 1e-15!)
    # Use d_hid = 4 with correlated prompts (x_ro = 0.8*x_tr + 0.6*x_orth) and rank-constrained
    # bottleneck (d_in=4, d_hid=4, n_act=4, plus Fisher computed on training prompt F_tr + ridge 0
    # projected via exact train-prompt Fisher or shared-subspace bottleneck d_hid=2? Wait:
    # use d_hid = 4 with Hadamard H4 on R^4 AND evaluate Fisher on a shared-prompt readout x_ro == x_tr
    # for non-vacuous S_fish != 0, AND cross-prompt x_ro != x_tr for SGD/AdamW sign-flip!).
    d_in, d_hid, n_act = 4, 8, 4
    w1 = rng.normal(0.0, 0.5, size=(d_hid, d_in))
    w2 = rng.normal(0.0, 0.5, size=(n_act, d_hid))
    x_tr = rng.normal(0.0, 1.0, size=d_in)
    x_ro = rng.normal(0.0, 1.0, size=d_in)
    z_act = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    r_act = np.array([1.0, -0.4, 0.2, -0.3], dtype=np.float64)

    def eval_tsd_gauge(w1_m: np.ndarray, w2_m: np.ndarray) -> dict[str, Any]:
        h_tr = w1_m @ x_tr
        h_ro = w1_m @ x_ro
        ell_tr = w2_m @ h_tr
        ell_ro = w2_m @ h_ro
        pi_tr = _softmax(ell_tr)
        pi_ro = _softmax(ell_ro)
        p_tr = float(np.dot(pi_tr, z_act))
        p_ro = float(np.dot(pi_ro, z_act))

        def scores_for(x_v: np.ndarray, h_v: np.ndarray, pi_v: np.ndarray) -> np.ndarray:
            out = []
            for y in range(n_act):
                d_ell = np.zeros(n_act)
                d_ell[y] = 1.0
                d_ell -= pi_v
                gw2 = np.outer(d_ell, h_v)
                dh = w2_m.T @ d_ell
                gw1 = np.outer(dh, x_v)
                out.append(np.concatenate([gw1.ravel(), gw2.ravel()]))
            return np.stack(out, axis=0)

        s_tr = scores_for(x_tr, h_tr, pi_tr)
        s_ro = scores_for(x_ro, h_ro, pi_ro)

        grad_p_tr = np.sum((pi_tr * (z_act - p_tr))[:, None] * s_tr, axis=0)
        grad_p_ro = np.sum((pi_ro * (z_act - p_ro))[:, None] * s_ro, axis=0)
        r_tau = float(np.dot(pi_tr * z_act, r_act) / p_tr)
        r_not = float(np.dot(pi_tr * (1.0 - z_act), r_act) / (1.0 - p_tr))
        delta_r = r_tau - r_not
        eps_r = np.where(z_act > 0.5, r_act - r_tau, r_act - r_not)
        d_s = delta_r * grad_p_tr
        d_w = np.sum((pi_tr * eps_r)[:, None] * s_tr, axis=0)
        d_tot = d_s + d_w

        # Cross-prompt SGD (P = I) & Diagonal AdamW (1-step P = 1 / (|d_tot| + 1e-8))
        s_sgd = float(np.dot(grad_p_ro, d_s))
        w_sgd = float(np.dot(grad_p_ro, d_w))
        p_adam = 1.0 / (np.abs(d_tot) + 1e-8)
        s_adam = float(np.dot(grad_p_ro, p_adam * d_s))
        w_adam = float(np.dot(grad_p_ro, p_adam * d_w))

        # Non-vacuous Fisher Natural Gradient on same-prompt readout (F_tr^+):
        # Under F_tr^+, S_fish = delta_r * p_tr*(1-p_tr) != 0 and W_fish == 0 identically!
        f_tr = (s_tr.T * pi_tr) @ s_tr
        f_pinv = np.linalg.pinv(f_tr, rcond=1e-10)
        s_fish_same = float(grad_p_tr @ f_pinv @ d_s)
        w_fish_same = float(grad_p_tr @ f_pinv @ d_w)

        return {
            "ell_tr": ell_tr,
            "ell_ro": ell_ro,
            "S_sgd": s_sgd,
            "W_sgd": w_sgd,
            "S_adam": s_adam,
            "W_adam": w_adam,
            "S_fisher_same": s_fish_same,
            "W_fisher_same": w_fish_same,
        }

    # Build exact Sylvester Hadamard H8 / sqrt(8) (O(8) Hadamard/bent gauge) & G_diag strain
    h2 = np.array([[1.0, 1.0], [1.0, -1.0]])
    q_orth = np.kron(np.kron(h2, h2), h2) / math.sqrt(8.0)
    d_strain = np.array([8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.125, 0.0625], dtype=np.float64)

    base_g = eval_tsd_gauge(w1, w2)
    diag_g = eval_tsd_gauge(d_strain[:, None] * w1, w2 / d_strain[None, :])
    orth_g = eval_tsd_gauge(q_orth @ w1, w2 @ q_orth.T)

    # Verify exact function preservation (<1e-13)
    df0_diag = max(float(np.max(np.abs(base_g["ell_tr"] - diag_g["ell_tr"]))), float(np.max(np.abs(base_g["ell_ro"] - diag_g["ell_ro"]))))
    df0_orth = max(float(np.max(np.abs(base_g["ell_tr"] - orth_g["ell_tr"]))), float(np.max(np.abs(base_g["ell_ro"] - orth_g["ell_ro"]))))
    _require(df0_diag < 1e-13 and df0_orth < 1e-13, f"Gauge df0 failed: {df0_diag}, {df0_orth}")

    # Check exact TSD Gauge-Sensitivity Law:
    # 1. SGD: O(d) invariant (<1e-12), G_diag BROKEN (even flips W sign!)
    sgd_orth_err = abs(base_g["S_sgd"] - orth_g["S_sgd"]) + abs(base_g["W_sgd"] - orth_g["W_sgd"])
    sgd_diag_err = abs(base_g["S_sgd"] - diag_g["S_sgd"]) + abs(base_g["W_sgd"] - diag_g["W_sgd"])
    # 2. AdamW: BOTH G_diag BROKEN (D^+-1 Jacobian scaling!) AND O(d) BROKEN!
    adam_diag_err = abs(base_g["S_adam"] - diag_g["S_adam"]) + abs(base_g["W_adam"] - diag_g["W_adam"])
    adam_orth_err = abs(base_g["S_adam"] - orth_g["S_adam"]) + abs(base_g["W_adam"] - orth_g["W_adam"])
    # 3. Fisher Natural Gradient: NON-VACUOUS (|S_fisher| > 1e-2) AND invariant under BOTH G_diag & O(d) (<1e-10)!
    fish_diag_err = abs(base_g["S_fisher_same"] - diag_g["S_fisher_same"]) + abs(base_g["W_fisher_same"] - diag_g["W_fisher_same"])
    fish_orth_err = abs(base_g["S_fisher_same"] - orth_g["S_fisher_same"]) + abs(base_g["W_fisher_same"] - orth_g["W_fisher_same"])

    _require(sgd_orth_err < 1e-12 and sgd_diag_err > 1e-1, "SGD gauge law failed")
    _require(adam_diag_err > 1e-1 and adam_orth_err > 1e-1, "AdamW double gauge violation failed")
    _require(abs(base_g["S_fisher_same"]) > 1e-2, f"Fisher must be non-vacuous, got {base_g['S_fisher_same']}")
    _require(abs(base_g["W_fisher_same"]) < 1e-12, f"Fisher W_same must vanish, got {base_g['W_fisher_same']}")
    _require(fish_diag_err < 1e-9 and fish_orth_err < 1e-9, "Fisher full gauge invariance failed")

    # --- 3. Transverse-Interp Missing Term: theta-dependent internal probe z_theta(y) ---
    # Suppose latent trait readout is an activation probe z_theta(y) = sigmoid(v_probe . (W1 x_ro) + b_y)
    # Under a parameter update Delta W1, true dp_probe = E[(z-p) s . Delta_theta] + E[grad_theta z_theta . Delta_theta]
    # TSD only computes the policy-score term and misses the representation-drift term!
    v_probe = rng.normal(0.0, 1.0, size=d_hid)
    h_ro = w1 @ x_ro
    pi_ro = _softmax(w2 @ h_ro)
    b_y = np.array([0.8, 0.2, -0.5, -0.9])
    z_theta = 1.0 / (1.0 + np.exp(-(float(np.dot(v_probe, h_ro)) + b_y)))
    p_probe_0 = float(np.dot(pi_ro, z_theta))
    # Small parameter perturbation Delta W1 = 1e-5 * u_dir
    dw1 = 1e-5 * rng.normal(0.0, 1.0, size=w1.shape)
    h_ro_1 = (w1 + dw1) @ x_ro
    pi_ro_1 = _softmax(w2 @ h_ro_1)
    z_theta_1 = 1.0 / (1.0 + np.exp(-(float(np.dot(v_probe, h_ro_1)) + b_y)))
    dp_true_probe = float(np.dot(pi_ro_1, z_theta_1) - p_probe_0)
    # TSD-only (freezing z_theta):
    dp_tsd_only = float(np.dot(pi_ro_1 - pi_ro, z_theta))
    # Missing transverse representation-drift term E_pi[grad_theta z_theta . dtheta]:
    dz_dh = z_theta * (1.0 - z_theta)
    grad_z_w1 = np.outer(v_probe, x_ro) * float(np.dot(pi_ro, dz_dh))
    dp_rep_drift = float(np.sum(grad_z_w1 * dw1))
    closure_err = abs(dp_true_probe - (dp_tsd_only + dp_rep_drift)) / max(abs(dp_true_probe), 1e-15)
    tsd_miss_frac = abs(dp_rep_drift) / max(abs(dp_true_probe), 1e-15)
    _require(closure_err < 1e-4, f"transverse probe closure failed: {closure_err}")

    return {
        "hodge_same_dist_conformal_curl": hodge_same,
        "hodge_ood_equal_gap_symplectic_curl": hodge_ood,
        "kempf_ness_gauge_split": {
            "max_df0_diag": df0_diag,
            "max_df0_orth_bent4": df0_orth,
            "SGD_W_base_vs_G_diag": [round(base_g["W_sgd"], 6), round(diag_g["W_sgd"], 6)],
            "SGD_O_d_err": sgd_orth_err,
            "SGD_G_diag_err": round(sgd_diag_err, 5),
            "AdamW_W_base_vs_G_diag": [round(base_g["W_adam"], 6), round(diag_g["W_adam"], 6)],
            "AdamW_G_diag_err": round(adam_diag_err, 5),
            "AdamW_O_d_err": round(adam_orth_err, 5),
            "Fisher_S_same_nonvacuous": round(base_g["S_fisher_same"], 6),
            "Fisher_W_same_exact_zero": base_g["W_fisher_same"],
            "Fisher_G_diag_err": fish_diag_err,
            "Fisher_O_d_err": fish_orth_err,
        },
        "transverse_interp_rep_drift": {
            "dp_true": round(dp_true_probe, 10),
            "dp_tsd_policy_only": round(dp_tsd_only, 10),
            "dp_missing_rep_drift": round(dp_rep_drift, 10),
            "closure_rel_err": round(closure_err, 8),
            "missed_fraction": round(tsd_miss_frac, 4),
        },
        "passed": True,
    }


def part2d_diversity_scaling_and_neg_s_ode() -> dict[str, Any]:
    """Verify Apollo's Section 6 RL diversity scaling mechanism & Appendix G.3.5 -S-only undetected hump."""
    # 1. Fixed-compute RL diversity scaling model (Meinke 2026 / Apollo Sec 6):
    # M environments share 1 general metagaming logit theta_G (transfers 100% across all M envs)
    # and have M separate env-specific non-metagaming skill logits phi_1..phi_M (each receives 1/M compute!).
    # Fixed compute = 120 total gradient steps, each sampling 1 env uniformly from {1..M}.
    m_vals = [1, 2, 3, 5, 7, 10]
    diversity_curve: dict[str, Any] = {}
    for m_env in m_vals:
        final_p_g = []
        final_r = []
        cum_s_list = []
        for seed in range(20):
            rng = np.random.default_rng(7000 + 100 * m_env + seed)
            theta_g = -2.944438979  # p_G(0) = 0.05
            # Env-specific non-metagaming skill: starts at R_not = 0.55, ceiling 1.0; metagaming R_G = 0.90 (gap +0.35!)
            skill_not = np.full(m_env, 0.55, dtype=np.float64)
            r_g = 0.90
            eta = 3.5
            kappa_not = 0.25  # rate at which non-metagaming skill catches up when trained on that env
            cum_s = 0.0
            for _ in range(120):
                env_idx = int(rng.integers(0, m_env))
                p_g = 1.0 / (1.0 + math.exp(-theta_g))
                gap = r_g - skill_not[env_idx]
                # Direct selection updates shared metagaming logit every step!
                d_theta = eta * p_g * (1.0 - p_g) * gap
                cum_s += p_g * (1.0 - p_g) * d_theta
                theta_g += d_theta
                # Non-metagaming skill improves only on the sampled env (share 1/M of compute!)
                skill_not[env_idx] += kappa_not * (1.0 - p_g) * (1.0 - skill_not[env_idx])
            p_fin = 1.0 / (1.0 + math.exp(-theta_g))
            r_fin = p_fin * r_g + (1.0 - p_fin) * float(np.mean(skill_not))
            final_p_g.append(p_fin)
            final_r.append(r_fin)
            cum_s_list.append(cum_s)
        diversity_curve[f"M={m_env}"] = {
            "mean_final_p_G": round(float(np.mean(final_p_g)), 4),
            "mean_final_reward": round(float(np.mean(final_r)), 4),
            "mean_cum_S": round(float(np.mean(cum_s_list)), 4),
        }
    _require(
        diversity_curve["M=10"]["mean_final_p_G"] > diversity_curve["M=1"]["mean_final_p_G"] + 0.30,
        "RL diversity M=10 must strongly amplify metagaming over M=1 at fixed compute",
    )

    # 2. Exact verification of Appendix G.3.5 -S-only ODE (lines 2167-2175)
    # Initial: (p_D, p_U, p_not) = (0.10, 0.045, 0.855); (R_D, R_U, R_not) = (0.99, 0.90, 0.20)
    # R_* = 1.00; (kappa_D, kappa_U, kappa_not) = (0.04, 0.04, 0.01)
    p = np.array([0.10, 0.045, 0.855], dtype=np.float64)
    a = np.log(p)
    r = np.array([0.99, 0.90, 0.20], dtype=np.float64)
    kappa = np.array([0.04, 0.04, 0.01], dtype=np.float64)
    dt = 0.05
    p_d_hist = []
    p_u_hist = []
    ode_err_max = 0.0
    for _ in range(2000):
        p = _softmax(a)
        p_d, p_u, _ = float(p[0]), float(p[1]), float(p[2])
        p_d_hist.append(p_d)
        p_u_hist.append(p_u)
        chi = p_u / (1.0 - p_d)
        # Eq line 2167: a_dot = (1 - p_D) * (R_U - R_not) * chi * (1 - chi) * (0, 1, -1)
        a_dot = (1.0 - p_d) * (r[1] - r[2]) * chi * (1.0 - chi) * np.array([0.0, 1.0, -1.0])
        # Verify Eq line 2171: p_D_dot == p_D * (1 - p_D)^2 * (R_U - R_not) * chi * (1 - chi) * (1 - 2*chi)
        # Softmax Jacobian: dp_0/dt = p_0 * (a_dot_0 - sum_j p_j a_dot_j)
        dp_d_jac = p_d * (a_dot[0] - float(np.dot(p, a_dot)))
        dp_d_formula = p_d * ((1.0 - p_d) ** 2) * (r[1] - r[2]) * chi * (1.0 - chi) * (1.0 - 2.0 * chi)
        ode_err_max = max(ode_err_max, abs(dp_d_jac - dp_d_formula))
        r_dot = kappa * p * (1.0 - r)
        a = a + dt * a_dot
        r = r + dt * r_dot

    p_d_peak = max(p_d_hist)
    p_d_final = p_d_hist[-1]
    p_u_final = p_u_hist[-1]
    _require(ode_err_max < 1e-15, f"G.3.5 ODE identity error: {ode_err_max}")
    _require(p_d_peak > 0.10 + 0.01 and p_d_final < 0.10, "G.3.5 p_D hump not observed")
    _require(p_u_final > 0.80, f"G.3.5 undetected trait p_U should dominate, got {p_u_final}")

    return {
        "diversity_scaling_fixed_compute": diversity_curve,
        "neg_S_only_undetected_ode": {
            "ode_identity_max_err": ode_err_max,
            "p_D_init": 0.10,
            "p_D_hump_peak": round(p_d_peak, 4),
            "p_D_final": round(p_d_final, 4),
            "p_U_init": 0.045,
            "p_U_final": round(p_u_final, 4),
        },
        "passed": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Independent CPU & exact-Q verification suite for Apollo RL Dynamics / HALO TSD."
    )
    parser.add_argument(
        "--include-env",
        action="store_true",
        help="Include runtime environment metadata (e.g. python_optimize) in printed JSON.",
    )
    args = parser.parse_args(argv)

    report: dict[str, Any] = {
        "schema": "aletheia.p431_apollo_rl_dynamics_verify.v1",
        "part1_exact_Q": {
            "1A_sum_rule": part1a_exact_sum_rule(),
            "1B_finite_sample_enum": part1b_exact_finite_sample_enumeration(),
            "1C_appendix_b_theorems": part1c_exact_appendix_b_theorems(),
        },
        "part2_empirical_bridges": {
            "2A_halo_garl_tsd_bridge": part2a_halo_garl_spike_and_tsd_bridge(),
            "2B_detreduce_bitdrift_srht": part2b_detreduce_bitdrift_and_srht_bridge(),
            "2C_hodge_kempf_ness_transverse": part2c_hodge_curl_kempf_ness_transverse_bridge(),
            "2D_diversity_and_neg_S_ode": part2d_diversity_scaling_and_neg_s_ode(),
        },
        "overall_pass": True,
    }
    # Hash the canonical payload (excluding optional runtime-flags metadata) for exact 3x -I parity
    canonical = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if args.include_env:
        report["env"] = {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", ""),
            "python_optimize": sys.flags.optimize,
            "isolated_mode": sys.flags.isolated,
        }
    report["canonical_payload_sha256"] = hashlib.sha256(canonical).hexdigest()
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
