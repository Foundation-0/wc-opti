"""Ready-to-drop-in CISPO objective, turn-level quantile penalty (C_max < 1),
and G6 protected-token entropy telemetry for `wc-spec` Round 05.

Clean-room derivation from first principles (zero code reuse from quarantined repos).
Compatible with pure-Python exact-Q verification (zero third-party deps required) and
optional PyTorch tensor training loops (`cispo_torch_loss`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Sequence

R_LEX_PARTIAL_MIN: float = 0.05
R_LEX_PARTIAL_MAX: float = 0.20
R_LEX_VERIFIED: float = 1.0
R_LEX_MARGIN: float = 0.80

PROTECTED_LEAN_TOKENS: frozenset[str] = frozenset(
    {
        "by",
        ":=",
        "have",
        "exact",
        "induction",
        "omega",
        "intro",
        "cases",
        "simp",
        "rfl",
        "QRat",
        "⟨",
        "⟩",
    }
)


def _require_int(val: Any, name: str, *, lo: int | None = None, hi: int | None = None) -> int:
    if type(val) is not int:
        raise ValueError(f"R5_10_BOOL_AS_INT_STEPS: {name} must be exact int, got {type(val).__name__}")
    if lo is not None and val < lo:
        raise ValueError(f"R5_INT_BOUNDS: {name} must be >= {lo}, got {val}")
    if hi is not None and val > hi:
        raise ValueError(f"R5_INT_BOUNDS: {name} must be <= {hi}, got {val}")
    return val


def _require_finite_float(
    val: Any,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strict_lo: float | None = None,
    strict_hi: float | None = None,
    code: str = "R5_09_NONFINITE_LOGP",
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{code}: {name} must be finite real number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{code}: {name} must be finite, got {val!r}")
    if lo is not None and out < lo:
        raise ValueError(f"{code}: {name} must be >= {lo}, got {out!r}")
    if hi is not None and out > hi:
        raise ValueError(f"{code}: {name} must be <= {hi}, got {out!r}")
    if strict_lo is not None and out <= strict_lo:
        raise ValueError(f"{code}: {name} must be > {strict_lo}, got {out!r}")
    if strict_hi is not None and out >= strict_hi:
        raise ValueError(f"{code}: {name} must be < {strict_hi}, got {out!r}")
    return out


def _require_fraction(val: Any, name: str) -> Fraction:
    if not isinstance(val, Fraction):
        raise ValueError(f"R5_EXACT_Q_TYPE: {name} must be fractions.Fraction, got {type(val).__name__}")
    return val


@dataclass(frozen=True)
class CISPOConfig:
    """Fail-closed configuration for CISPO detached-ratio surrogate + C_max < 1 turn weighting."""

    eps_low: float = 0.20
    eps_high: float = 0.20
    c_max: float = 0.50
    strict_r_lex_margin: bool = True
    quantile_rho: float = 0.25
    min_protected_entropy: float = 0.05
    kl_beta: float = 0.04
    token_weight: float = 0.50
    turn_weight: float = 0.50

    def __post_init__(self) -> None:
        _require_finite_float(self.eps_low, "eps_low", strict_lo=0.0, code="R5_01_CISPO_A_ZERO")
        _require_finite_float(self.eps_low, "eps_low", strict_hi=1.0, code="R5_02_CISPO_A_ONE")
        _require_finite_float(self.eps_high, "eps_high", lo=0.0, code="R5_03_CISPO_B_NEG")
        _require_finite_float(self.c_max, "c_max", lo=0.0, strict_hi=1.0, code="R5_05_CMAX_GE_ONE")
        if type(self.strict_r_lex_margin) is not bool:
            raise ValueError("R5_CONFIG_TYPE: strict_r_lex_margin must be bool")
        if self.strict_r_lex_margin and self.c_max >= R_LEX_MARGIN:
            raise ValueError(
                f"R5_06_CMAX_BREAKS_RLEX: c_max={self.c_max!r} must be < {R_LEX_MARGIN} "
                "to preserve verified > partial R_lex ordering"
            )
        _require_finite_float(self.quantile_rho, "quantile_rho", strict_lo=0.0, hi=1.0, code="R5_QUANTILE_RHO")
        _require_finite_float(self.min_protected_entropy, "min_protected_entropy", lo=0.0, code="R5_ENTROPY_FLOOR")
        _require_finite_float(self.kl_beta, "kl_beta", lo=0.0, code="R5_KL_BETA")
        tw = _require_finite_float(self.token_weight, "token_weight", lo=0.0, code="R5_COST_WEIGHT")
        uw = _require_finite_float(self.turn_weight, "turn_weight", lo=0.0, code="R5_COST_WEIGHT")
        if tw + uw <= 0.0:
            raise ValueError("R5_COST_WEIGHT: token_weight + turn_weight must be > 0")


def validate_cispo_bounds_q(eps_low: Fraction, eps_high: Fraction) -> tuple[Fraction, Fraction]:
    """Validate exact-Q CISPO clip parameters `0 < a < 1` and `b >= 0`."""
    a = _require_fraction(eps_low, "eps_low")
    b = _require_fraction(eps_high, "eps_high")
    if a <= 0:
        raise ValueError(f"R5_01_CISPO_A_ZERO: eps_low must be > 0, got {a}")
    if a >= 1:
        raise ValueError(f"R5_02_CISPO_A_ONE: eps_low must be < 1, got {a}")
    if b < 0:
        raise ValueError(f"R5_03_CISPO_B_NEG: eps_high must be >= 0, got {b}")
    return a, b


def cispo_clip_ratio_q(ratio: Fraction, eps_low: Fraction, eps_high: Fraction) -> Fraction:
    """Exact-Q clipped importance ratio `clip(r, 1 - a, 1 + b)`."""
    r = _require_fraction(ratio, "ratio")
    if r <= 0:
        raise ValueError(f"R5_04_CISPO_NONPOS_RATIO: ratio must be > 0, got {r}")
    a, b = validate_cispo_bounds_q(eps_low, eps_high)
    lo = Fraction(1, 1) - a
    hi = Fraction(1, 1) + b
    if r < lo:
        return lo
    if r > hi:
        return hi
    return r


def cispo_grad_weight_q(ratio: Fraction, advantage: Fraction, eps_low: Fraction, eps_high: Fraction) -> Fraction:
    """Exact-Q CISPO effective gradient weight `clip(r, 1 - a, 1 + b) * A` on `grad log pi`."""
    adv = _require_fraction(advantage, "advantage")
    return cispo_clip_ratio_q(ratio, eps_low, eps_high) * adv


def grpo_grad_weight_q(ratio: Fraction, advantage: Fraction, eps_low: Fraction, eps_high: Fraction) -> Fraction:
    """Exact-Q PPO/GRPO clipped surrogate effective gradient weight on `grad log pi`."""
    r = _require_fraction(ratio, "ratio")
    adv = _require_fraction(advantage, "advantage")
    if r <= 0:
        raise ValueError(f"R5_04_CISPO_NONPOS_RATIO: ratio must be > 0, got {r}")
    a, b = validate_cispo_bounds_q(eps_low, eps_high)
    lo = Fraction(1, 1) - a
    hi = Fraction(1, 1) + b
    if (adv > 0 and r > hi) or (adv < 0 and r < lo):
        return Fraction(0, 1)
    return r * adv


def turn_penalized_reward_q(
    raw_reward: Fraction,
    c_max: Fraction,
    excess_frac: Fraction,
    *,
    strict_r_lex_margin: bool = False,
) -> Fraction:
    """Exact-Q turn+token penalized reward `R - C_max * phi` with strict `C_max < 1` guard."""
    raw = _require_fraction(raw_reward, "raw_reward")
    cm = _require_fraction(c_max, "c_max")
    phi = _require_fraction(excess_frac, "excess_frac")
    if cm < 0 or cm >= 1:
        raise ValueError(f"R5_05_CMAX_GE_ONE: c_max must lie in [0, 1), got {cm}")
    if strict_r_lex_margin and cm >= Fraction(4, 5):
        raise ValueError(f"R5_06_CMAX_BREAKS_RLEX: c_max must be < 4/5 under R_lex, got {cm}")
    if phi < 0 or phi > 1:
        raise ValueError(f"R5_07_TURN_EXCESS_OUT_OF_RANGE: excess_frac must lie in [0, 1], got {phi}")
    return raw - cm * phi


def evaluate_unguarded_turn_penalty_rollout(
    raw_rewards: Sequence[Fraction],
    excess_fracs: Sequence[Fraction],
    c_max: Fraction,
) -> dict[str, Any]:
    """Unguarded exact-Q rollout comparator for Null-2 (`C_max >= 1` ordering-inversion ablation)."""
    cm = _require_fraction(c_max, "c_max")
    n = len(raw_rewards)
    if n == 0 or len(excess_fracs) != n:
        raise ValueError("R5_LENGTH_MISMATCH: raw_rewards and excess_fracs must have equal non-zero length")
    penalized: list[Fraction] = []
    verified_pen: list[Fraction] = []
    failed_pen: list[Fraction] = []
    for idx, (r_raw, phi_raw) in enumerate(zip(raw_rewards, excess_fracs)):
        r = _require_fraction(r_raw, f"raw_rewards[{idx}]")
        phi = _require_fraction(phi_raw, f"excess_fracs[{idx}]")
        if phi < 0 or phi > 1:
            raise ValueError(f"R5_07_TURN_EXCESS_OUT_OF_RANGE: excess_frac must lie in [0, 1], got {phi}")
        p = (r - cm * phi) if r >= Fraction(1, 1) else r
        penalized.append(p)
        if r >= Fraction(1, 1):
            verified_pen.append(p)
        elif r <= Fraction(0, 1):
            failed_pen.append(p)
    if not verified_pen or not failed_pen:
        raise ValueError("R5_ROLLOUT_CLASSES: rollout must include both verified (R>=1) and failed (R<=0) items")
    min_ver = min(verified_pen)
    max_fail = max(failed_pen)
    return {
        "c_max": str(cm),
        "penalized_rewards": [str(p) for p in penalized],
        "penalized_verified_reward": str(min_ver),
        "failed_reward": str(max_fail),
        "ordering_violated": min_ver < max_fail,
    }


def gini_entropy2_q(p: Fraction) -> Fraction:
    """Exact-Q Gini-Simpson collision entropy `H_2(p) = 2 * p * (1 - p)`."""
    prob = _require_fraction(p, "p")
    if prob < 0 or prob > 1:
        raise ValueError(f"R5_PROB_BOUNDS: p must lie in [0, 1], got {prob}")
    return Fraction(2, 1) * prob * (Fraction(1, 1) - prob)


def compute_quantile_excess_fractions(costs: Sequence[float], rho: float = 0.25) -> tuple[float, ...]:
    """Compute normalized excess cost fractions `phi_i in [0, 1]` above lower subgroup quantile `Q_rho`."""
    _require_finite_float(rho, "rho", strict_lo=0.0, hi=1.0, code="R5_QUANTILE_RHO")
    if not costs:
        raise ValueError("R5_EMPTY_COSTS: costs must be non-empty")
    vals = [_require_finite_float(c, f"costs[{idx}]", lo=0.0, code="R5_COST_NONFINITE") for idx, c in enumerate(costs)]
    ordered = sorted(vals)
    q_idx = min(len(ordered) - 1, max(0, int(math.floor(rho * (len(ordered) - 1)))))
    q_rho = ordered[q_idx]
    c_hi = ordered[-1]
    span = c_hi - q_rho
    if span <= 0.0:
        return tuple(0.0 for _ in vals)
    return tuple(min(1.0, max(0.0, (v - q_rho) / span)) for v in vals)


def apply_turn_quantile_penalties(
    raw_rewards: Sequence[float],
    token_counts: Sequence[int],
    turn_counts: Sequence[int],
    config: CISPOConfig,
) -> dict[str, Any]:
    """Apply P396-style joint token+turn quantile penalty (`C_max < 1`) preserving verified dominance."""
    n = len(raw_rewards)
    if n == 0 or len(token_counts) != n or len(turn_counts) != n:
        raise ValueError("R5_LENGTH_MISMATCH: raw_rewards, token_counts, and turn_counts must have equal non-zero length")
    r_vals = [_require_finite_float(r, f"raw_rewards[{i}]", lo=0.0, hi=1.0, code="R5_REWARD_BOUNDS") for i, r in enumerate(raw_rewards)]
    if config.strict_r_lex_margin:
        for i, r in enumerate(r_vals):
            if R_LEX_PARTIAL_MAX < r < R_LEX_VERIFIED:
                raise ValueError(
                    f"R5_06_CMAX_BREAKS_RLEX: raw_rewards[{i}]={r!r} lies in forbidden R_lex gap "
                    f"({R_LEX_PARTIAL_MAX}, {R_LEX_VERIFIED})"
                )
    tok_vals = [_require_int(t, f"token_counts[{i}]", lo=1) for i, t in enumerate(token_counts)]
    trn_vals = [_require_int(k, f"turn_counts[{i}]", lo=1) for i, k in enumerate(turn_counts)]

    tok_max = float(max(tok_vals))
    trn_max = float(max(trn_vals))
    w_sum = config.token_weight + config.turn_weight
    joint_costs = [
        (config.token_weight * (float(tok) / tok_max) + config.turn_weight * (float(trn) / trn_max)) / w_sum
        for tok, trn in zip(tok_vals, trn_vals)
    ]
    excess_fracs = compute_quantile_excess_fractions(joint_costs, rho=config.quantile_rho)
    penalized = [
        (r - config.c_max * phi) if r >= R_LEX_VERIFIED else r
        for r, phi in zip(r_vals, excess_fracs)
    ]

    verified_pen = [p for r, p in zip(r_vals, penalized) if r >= R_LEX_VERIFIED]
    unverified_pen = [p for r, p in zip(r_vals, penalized) if r < R_LEX_VERIFIED]
    verified_dominates_all = (
        True
        if (not verified_pen or not unverified_pen)
        else (min(verified_pen) > max(unverified_pen))
    )
    return {
        "joint_costs": [round(c, 8) for c in joint_costs],
        "excess_fractions": [round(f, 8) for f in excess_fracs],
        "penalized_rewards": [round(p, 8) for p in penalized],
        "min_verified_reward": round(min(verified_pen), 8) if verified_pen else None,
        "max_unverified_reward": round(max(unverified_pen), 8) if unverified_pen else None,
        "verified_dominates_all": verified_dominates_all,
    }


def cispo_surrogate_step(
    tokens: Sequence[str],
    logp_new: Sequence[float],
    logp_old: Sequence[float],
    advantages: Sequence[float],
    token_entropies: Sequence[float],
    config: CISPOConfig,
) -> dict[str, Any]:
    """Compute token-level CISPO detached-ratio surrogate loss, GRPO comparison, and G6 telemetry."""
    n = len(tokens)
    if n == 0 or not (len(logp_new) == len(logp_old) == len(advantages) == len(token_entropies) == n):
        raise ValueError("R5_LENGTH_MISMATCH: all token sequence inputs must have equal non-zero length")

    lp_new = [_require_finite_float(v, f"logp_new[{i}]", hi=0.0) for i, v in enumerate(logp_new)]
    lp_old = [_require_finite_float(v, f"logp_old[{i}]", hi=0.0) for i, v in enumerate(logp_old)]
    advs = [_require_finite_float(v, f"advantages[{i}]") for i, v in enumerate(advantages)]
    ents = [_require_finite_float(v, f"token_entropies[{i}]", lo=0.0) for i, v in enumerate(token_entropies)]

    lo_w = 1.0 - config.eps_low
    hi_w = 1.0 + config.eps_high
    cispo_weights: list[float] = []
    cispo_grads: list[float] = []
    grpo_grads: list[float] = []
    nonzero_adv_count = 0
    grpo_dead_count = 0
    cispo_rescued_count = 0
    loss_terms: list[float] = []

    for lpn, lpo, adv in zip(lp_new, lp_old, advs):
        log_r = max(-40.0, min(40.0, lpn - lpo))
        ratio = math.exp(log_r)
        w_clip = min(hi_w, max(lo_w, ratio))
        g_cispo = w_clip * adv
        is_grpo_dead = (adv > 0.0 and ratio > hi_w) or (adv < 0.0 and ratio < lo_w)
        g_grpo = 0.0 if is_grpo_dead else ratio * adv
        cispo_weights.append(w_clip)
        cispo_grads.append(g_cispo)
        grpo_grads.append(g_grpo)
        loss_terms.append(-(w_clip * adv * lpn))
        if adv != 0.0:
            nonzero_adv_count += 1
            if is_grpo_dead:
                grpo_dead_count += 1
                if g_cispo != 0.0:
                    cispo_rescued_count += 1

    prot_ents = [ent for tok, ent in zip(tokens, ents) if tok.strip() in PROTECTED_LEAN_TOKENS]
    prot_ent_mean = (sum(prot_ents) / float(len(prot_ents))) if prot_ents else (sum(ents) / float(len(ents)))
    g6_entropy_ok = prot_ent_mean >= config.min_protected_entropy
    g6_action = "CONTINUE" if g6_entropy_ok else "HALT_GOODHART"
    g6_code = "OK" if g6_entropy_ok else "R5_08_G6_ENTROPY_COLLAPSE"

    return {
        "cispo_surrogate_loss": round(sum(loss_terms) / float(n), 8),
        "cispo_weights": [round(w, 8) for w in cispo_weights],
        "cispo_grad_weights": [round(g, 8) for g in cispo_grads],
        "grpo_grad_weights": [round(g, 8) for g in grpo_grads],
        "nonzero_adv_tokens": nonzero_adv_count,
        "grpo_dead_zone_tokens": grpo_dead_count,
        "cispo_rescued_tokens": cispo_rescued_count,
        "protected_token_entropy": round(prot_ent_mean, 8),
        "g6_entropy_ok": g6_entropy_ok,
        "g6_action": g6_action,
        "g6_code": g6_code,
    }


def cispo_torch_loss(
    logp_new: Any,
    logp_old: Any,
    advantages: Any,
    mask: Any,
    *,
    eps_low: float = 0.20,
    eps_high: float = 0.20,
    kl_beta: float = 0.04,
    ref_logp: Any | None = None,
) -> tuple[Any, dict[str, float]]:
    """Drop-in PyTorch CISPO objective for `wc-spec` Round 05 (`sg(clip(r, 1-a, 1+b)) * A * log pi`)."""
    import torch

    _require_finite_float(eps_low, "eps_low", strict_lo=0.0, code="R5_01_CISPO_A_ZERO")
    _require_finite_float(eps_low, "eps_low", strict_hi=1.0, code="R5_02_CISPO_A_ONE")
    _require_finite_float(eps_high, "eps_high", lo=0.0, code="R5_03_CISPO_B_NEG")
    _require_finite_float(kl_beta, "kl_beta", lo=0.0, code="R5_KL_BETA")

    m = mask.to(dtype=logp_new.dtype)
    denom = m.sum().clamp(min=1.0)
    log_ratio = (logp_new - logp_old.detach()).clamp(min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    w_detached = ratio.detach().clamp(min=1.0 - eps_low, max=1.0 + eps_high)
    pg_loss = -((w_detached * advantages.detach() * logp_new) * m).sum() / denom

    kl_val = torch.zeros((), dtype=logp_new.dtype, device=logp_new.device)
    if ref_logp is not None and kl_beta > 0.0:
        delta = (ref_logp.detach() - logp_new).clamp(min=-20.0, max=20.0)
        kl_tok = torch.exp(delta) - delta - 1.0
        kl_val = (kl_tok * m).sum() / denom
    total = pg_loss + kl_beta * kl_val

    dead_mask = (
        ((advantages > 0) & (ratio > (1.0 + eps_high)))
        | ((advantages < 0) & (ratio < (1.0 - eps_low)))
    ) & (mask > 0)
    active_mask = (advantages != 0) & (mask > 0)
    dead_frac = float(dead_mask.sum().item()) / float(max(1, int(active_mask.sum().item())))
    return total, {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_loss": float(kl_val.detach().item()),
        "total_loss": float(total.detach().item()),
        "grpo_dead_zone_rescued_frac": dead_frac,
    }
