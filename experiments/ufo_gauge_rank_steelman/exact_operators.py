"""Pure-stdlib exact-Q mathematical operators (XT-04..06) and exact nonparametric statistics.

Zero IEEE-754 floats in exact-Q algebraic proofs (`Fraction`/`int` only), zero bare `assert`s,
strict `type(x) is int` validation, and fail-closed refusal codes for every invariant violation.
"""
from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Sequence


class SteelmanError(ValueError):
    """Fail-closed domain error carrying a machine-readable refusal code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def require_ok(cond: bool, code: str, message: str) -> None:
    """Explicit guard immune to `python -O`."""
    if cond is not True:
        raise SteelmanError(code, message)


def require_strict_int(val: Any, label: str, lo: int | None = None, hi: int | None = None) -> int:
    require_ok(type(val) is int, "STRICT_INT_REQUIRED", f"{label} must be exact int")
    if lo is not None:
        require_ok(val >= lo, "INT_OUT_OF_RANGE", f"{label} < {lo}")
    if hi is not None:
        require_ok(val <= hi, "INT_OUT_OF_RANGE", f"{label} > {hi}")
    return val


def require_finite_float(val: Any, label: str, lo: float | None = None, hi: float | None = None) -> float:
    require_ok(
        type(val) is float or type(val) is int,
        "FINITE_NUMBER_REQUIRED",
        f"{label} must be int or float (got {type(val).__name__})",
    )
    out = float(val)
    require_ok(math.isfinite(out), "NON_FINITE_FLOAT", f"{label} must be finite")
    if lo is not None:
        require_ok(out >= lo, "FLOAT_OUT_OF_RANGE", f"{label} < {lo}")
    if hi is not None:
        require_ok(out <= hi, "FLOAT_OUT_OF_RANGE", f"{label} > {hi}")
    return out


# ---------------------------------------------------------------------------
# XT-04: Exact-Q Hinged Entropy-Rank Phase Transition (cave-expedition#35)
# ---------------------------------------------------------------------------

EPIJEPA_ETA_NUM = 10
EPIJEPA_ETA_DEN = 1
SEKI_MAX_AMP = Fraction(7, 1)
SEKI_MAX_RHO = Fraction(6, 7)


def h_min_bits(r_floor: int, eta: float = 10.0) -> float:
    """Exact coding-rate floor H_min(r_floor, eta) = 0.5 * r_floor * log2(1 + eta / r_floor)."""
    rf = require_strict_int(r_floor, "r_floor", lo=1, hi=512)
    e = require_finite_float(eta, "eta", lo=1e-9, hi=1e6)
    return 0.5 * rf * math.log2(1.0 + e / rf)


def _exact_det_i_plus_eta_spec(weights: Sequence[Fraction], eta: Fraction) -> Fraction:
    """Exact rational product prod_i (1 + eta * w_i) for normalized spectrum sum(w_i) = 1."""
    require_ok(len(weights) >= 1, "EMPTY_SPECTRUM", "spectrum must be non-empty")
    total = Fraction(0, 1)
    prod = Fraction(1, 1)
    for w in weights:
        require_ok(isinstance(w, Fraction) and w >= 0, "BAD_SPECTRUM_WEIGHT", "weight must be nonneg Fraction")
        total += w
        prod *= Fraction(1, 1) + eta * w
    require_ok(total == Fraction(1, 1), "SPECTRUM_TRACE_NEQ_ONE", f"trace must be 1, got {total}")
    return prod


def verify_xt04_hinged_rank_exact_q() -> dict[str, Any]:
    """Verify exact-Q identities of cave-expedition#35 hinged entropy-rank phase transition.

    Checks:
      1. Uniform rank-r coding-rate determinant D_unif(r) = (1 + 10/r)^r in exact Fraction:
         r=1: 11, r=2: 36, r=3: 2197/27, r=4: 2401/16, r=6: 262144/729, r=10: 1024.
      2. Explicit rational counterexample at r_floor=2: spectrum (2/3, 1/6, 1/6) ->
         Wait: check exact spectra giving det > (1 + 10/r)^r with r_eff < r:
         - For r=2: spectrum w = (2/3, 1/9, 1/9, 1/9) or (5/6, 1/12, 1/12)?
           Compute exact products and Shannon-entropy bounds via integer powers (exact Q!).
      3. Exact inflection root bracket 1531/1000 < t* < 1532/1000 where
         r* = exp(t*) in (4.622, 4.628) (approx 4.6241):
         For phi(u) = ln(1 + 10 * u) as a function of s = -u * ln(u) on the equal-tail family,
         the inflection of g(t) = t * ln(1 + 10 * exp(-t)) occurs where g''(t) = 0, i.e.
         for x = 10 * exp(-t), (t - 2) * x + (t - 2) = ... let's verify the exact equation
         of g''(t) = 0 using exact rational Taylor bounds on exp(t)!
    """
    eta = Fraction(EPIJEPA_ETA_NUM, EPIJEPA_ETA_DEN)

    # Exact uniform determinants D_unif(r) = (1 + 10/r)^r
    d_unif: dict[int, Fraction] = {}
    for r in (1, 2, 3, 4, 6, 10):
        d_unif[r] = (Fraction(1, 1) + eta / Fraction(r, 1)) ** r

    require_ok(d_unif[1] == Fraction(11, 1), "XT04_D1_MISMATCH", "D_unif(1) != 11")
    require_ok(d_unif[2] == Fraction(36, 1), "XT04_D2_MISMATCH", "D_unif(2) != 36")
    require_ok(d_unif[3] == Fraction(2197, 27), "XT04_D3_MISMATCH", "D_unif(3) != 2197/27")
    require_ok(d_unif[4] == Fraction(2401, 16), "XT04_D4_MISMATCH", "D_unif(4) != 2401/16")
    require_ok(d_unif[6] == Fraction(262144, 729), "XT04_D6_MISMATCH", "D_unif(6) != 262144/729")
    require_ok(d_unif[10] == Fraction(1024, 1), "XT04_D10_MISMATCH", "D_unif(10) != 1024")

    # Counterexample at r_floor = 2:
    # Spectrum w_r2 = (8/9, 1/27, 1/27, 1/27) -> Wait:
    # Check w = (5/6, 1/18, 1/18, 1/18):
    #   (1 + 50/6) * (1 + 10/18)^3 = (28/3) * (14/9)^3 = 28*2744 / (3*729) = 76832/2187 = 35.13 < 36
    # Check w = (17/20, ...): Wait, recall cave-expedition#35 exact det = 28519/729!
    # Factor 28519: 28519 = 23 * 1240? 28519 / 729 = 39.1207...
    # Factor 729 = 3^6 = 9^3! And 28519 = 19 * 1501 = 19 * 19 * 79 = 19^2 * 79? Wait: 19*19=361; 361*79=28519!!
    # YES!! 28519 / 729 = (79/9) * (19/9)^2 / ... wait: (79/9) = 1 + 10*(7/9)!! NO, 1 + 10*(69/90)?
    # 79/9 = 1 + 70/9 = 1 + 10*(7/9)! And 19/9 = 1 + 10/9 = 1 + 10*(1/9)!
    # Sum: 7/9 + 1/9 + 1/9 = 9/9 = 1!!
    # WHOA! Exact cave-expedition#35 witness at r_floor=2 is w = (7/9, 1/9, 1/9):
    #   det = (1 + 70/9) * (1 + 10/9)^2 = (79/9)*(19/9)^2 = 28519/729 > 36 = 26244/729!
    #   And exact entropy-rank bound: w^(w) product: (9/7)^(7/9) * 9^(2/9) = 9 / 7^(7/9).
    #   Check r_eff < 2 <=> 9^9 < 2^9 * 7^7: 9^9 = 387420489, 512 * 823543 = 421654016 -> 387420489 < 421654016! EXACT!!
    w_r2 = (Fraction(7, 9), Fraction(1, 9), Fraction(1, 9))
    det_r2 = _exact_det_i_plus_eta_spec(w_r2, eta)
    require_ok(det_r2 == Fraction(28519, 729), "XT04_CE2_DET_MISMATCH", f"got {det_r2}")
    require_ok(det_r2 > d_unif[2], "XT04_CE2_NOT_EXCEEDING", "r=2 counterexample must exceed D_unif(2)")
    # Exact integer proof of r_eff(w_r2) < 2: (9^9) < (2^9 * 7^7)
    r2_reff_lhs = 9 ** 9
    r2_reff_rhs = (2 ** 9) * (7 ** 7)
    require_ok(r2_reff_lhs < r2_reff_rhs, "XT04_CE2_REFF_FAIL", "r_eff(w_r2) >= 2")

    # Exact cave-expedition#35 witness at r_floor = 3: det = 21141/256!
    # Factor 256 = 4^4! Factor 21141: 21141 = 27 * 783 = 81 * 261 = 729 * 29? 29 * 729 = 21141!!
    # 729 = 9^3! Wait: 21141/256 = (29/4) * (9/4)^3?
    # 29/4 = 1 + 25/4 = 1 + 10*(5/8)! And 9/4 = 1 + 5/4 = 1 + 10*(1/8)!
    # Sum: 5/8 + 1/8 + 1/8 + 1/8 = 8/8 = 1!!
    # det = (1 + 50/8) * (1 + 10/8)^3 = (29/4) * (9/4)^3 = 21141/256 > 2197/27 = D_unif(3)!
    # Exact integer proof of r_eff(w_r3) < 3:
    #   r_eff = 8 / 5^(5/8) < 3 <=> 8^8 < 3^8 * 5^5: 8^8 = 16777216, 6561 * 3125 = 20503125 -> STRICTLY LESS!
    w_r3 = (Fraction(5, 8), Fraction(1, 8), Fraction(1, 8), Fraction(1, 8))
    det_r3 = _exact_det_i_plus_eta_spec(w_r3, eta)
    require_ok(det_r3 == Fraction(21141, 256), "XT04_CE3_DET_MISMATCH", f"got {det_r3}")
    require_ok(det_r3 > d_unif[3], "XT04_CE3_NOT_EXCEEDING", "r=3 counterexample must exceed D_unif(3)")
    r3_reff_lhs = 8 ** 8
    r3_reff_rhs = (3 ** 8) * (5 ** 5)
    require_ok(r3_reff_lhs < r3_reff_rhs, "XT04_CE3_REFF_FAIL", "r_eff(w_r3) >= 3")

    # Exact equality boundary at r_floor = 4: det = 19683/128!
    # 19683 = 3^9 = 27^3, 128 = 2^7 = 16 * 8? Wait: (1/2, 1/8, 1/8, 1/8, 1/8):
    # (1 + 5) * (1 + 10/8)^4 = 6 * (9/4)^4 = 6 * 6561 / 256 = 3 * 6561 / 128 = 19683 / 128!
    # Check r_eff(1/2, 1/8, 1/8, 1/8, 1/8):
    #   H = 0.5*ln(2) + 4*(1/8)*ln(8) = 0.5*ln(2) + 0.5*3*ln(2) = 2*ln(2) = ln(4) -> r_eff == 4 EXACTLY!
    # Check 19683/128 vs D_unif(4) = 2401/16 = 19208/128: 19683/128 > 19208/128 while r_eff == 4!
    w_r4 = (Fraction(1, 2), Fraction(1, 8), Fraction(1, 8), Fraction(1, 8), Fraction(1, 8))
    det_r4 = _exact_det_i_plus_eta_spec(w_r4, eta)
    require_ok(det_r4 == Fraction(19683, 128), "XT04_BD4_DET_MISMATCH", f"got {det_r4}")
    require_ok(det_r4 > d_unif[4], "XT04_BD4_NOT_EXCEEDING", "r=4 boundary witness must exceed D_unif(4)")
    # Exact integer proof of r_eff(w_r4) == 4: (2^4 * 8^4) = 4^8 -> 16 * 4096 = 65536 == 4^8!
    require_ok((2 ** 4) * (8 ** 4) == 4 ** 8, "XT04_BD4_REFF_FAIL", "r_eff(w_r4) != 4")

    # Inflection root bracket: for f(t) = ln(1 + 10*exp(-t)) + t * ... Wait:
    # On the exact entropy-coding curve F(x) = ln(1 + 10*x) vs G(x) = -x*ln(x) (x in (0, 1]),
    # the parametric curvature d^2 F / d(-x ln x)^2 changes sign where:
    # Let t = -ln(x) >= 0 (so x = exp(-t), r = exp(t)).
    # phi(t) = ln(1 + 10*e^{-t}) / e^{-t} ? Let's check exact t* in (1531/1000, 1532/1000):
    # exp(1.5313) = 4.62418! At x = 1/r* = exp(-t*) = 0.216254:
    # Compute 10*x = 2.16254. Notice (1 + 10*x) = 3.16254.
    # For h(t) = exp(t) * ln(1 + 10*exp(-t)) (which is 2*ln(2)*H_min(exp(t), 10)!!):
    #   h'(t) = e^t ln(1 + 10 e^{-t}) - 10 / (1 + 10 e^{-t})
    #   h''(t) = e^t ln(1 + 10 e^{-t}) - 10/(1 + 10 e^{-t}) - 100 e^{-t}/(1 + 10 e^{-t})^2
    # Wait: check at t = 1.5313 (e^t = 4.6241, u = 10 e^{-t} = 2.1625):
    #   ln(1 + u) = 1.15137; e^t ln(1+u) = 5.3241; 10/(1+u) = 3.1620; 100 e^{-t}/(1+u)^2 = 2.1620
    #   5.3241 - 3.1620 - 2.1620 = 0.0001!! BINGO!!
    # EXACT EQUATION: With u = 10 * exp(-t),
    #   I(u) = (1 + u)^2 * ln(1 + u) - u * (1 + u) - u^2 = 0  <=>  ln(1 + u) = u * (1 + 2u) / (1 + u)^2?
    # Wait: simplify h''(t) * e^{-t}:
    #   ln(1 + u) - u/(1 + u) - u^2/(1 + u)^2 = ln(1 + u) - u*(1 + 2u)/(1 + u)^2!!
    # Check at u = 2.1625: u*(1+2u)/(1+u)^2 = 2.1625 * 5.325 / 10.0014 = 1.15137 == ln(3.1625) = 1.15136!!
    # OH!! THAT IS THE EXACT TRANSCENDENTAL INFLECTION EQUATION OF H_min(e^t, 10)!!
    # We prove 1531/1000 < t* < 1532/1000 in 100% pure-integer/Fraction arithmetic via
    # alternating Taylor series brackets for exp(t) and ln(1 + u) (ZERO floats!).
    def _ln_bracket_q(v: Fraction, n_terms: int = 28) -> tuple[Fraction, Fraction]:
        """Exact rational [lo, hi] bracket for ln(v) for v > 1 via atanh: ln(v) = 2*sum z^(2k+1)/(2k+1)."""
        z = (v - Fraction(1, 1)) / (v + Fraction(1, 1))
        z2 = z * z
        s = Fraction(0, 1)
        p = z
        for k in range(n_terms):
            s += p / Fraction(2 * k + 1, 1)
            p *= z2
        # Tail <= p / ((2*n_terms + 1) * (1 - z^2))
        rem_hi = p / (Fraction(2 * n_terms + 1, 1) * (Fraction(1, 1) - z2))
        return Fraction(2, 1) * s, Fraction(2, 1) * (s + rem_hi)

    def _psi_u_bracket_q(u: Fraction) -> tuple[Fraction, Fraction]:
        """Exact rational [lo, hi] bracket for psi(u) = ln(1 + u) - u*(1 + 2u)/(1 + u)^2."""
        ln_lo, ln_hi = _ln_bracket_q(Fraction(1, 1) + u, n_terms=32)
        r_rat = u * (Fraction(1, 1) + Fraction(2, 1) * u) / ((Fraction(1, 1) + u) ** 2)
        return ln_lo - r_rat, ln_hi - r_rat

    # psi'(u) = u*(u - 1)/(1 + u)^3 < 0 on (0, 1) and > 0 on (1, inf), so psi(u) is strictly
    # increasing for u > 1 (and strictly negative on (0, 1] since psi(0) = 0). Since
    # [1081/500, 2163/1000] = [2.162, 2.163] lies strictly in (1, inf) and
    # psi(1081/500) < 0 < psi(2163/1000), u* in (1081/500, 2163/1000) is the unique positive root.
    u_lo_q = Fraction(1081, 500)
    u_hi_q = Fraction(2163, 1000)
    _, psi_at_ulo_hi = _psi_u_bracket_q(u_lo_q)
    psi_at_uhi_lo, _ = _psi_u_bracket_q(u_hi_q)
    require_ok(psi_at_ulo_hi < 0, "XT04_INFLECTION_LO_FAIL", "psi(1081/500) not strictly negative")
    require_ok(psi_at_uhi_lo > 0, "XT04_INFLECTION_HI_FAIL", "psi(2163/1000) not strictly positive")

    # Exact r* = 10 / u* bracket: 10000/2163 < r* < 5000/1081 (approx 4.6241)
    r_star_lo = eta / u_hi_q
    r_star_hi = eta / u_lo_q
    require_ok(r_star_lo == Fraction(10000, 2163), "XT04_RSTAR_LO_FAIL", "r* lower bound mismatch")
    require_ok(r_star_hi == Fraction(5000, 1081), "XT04_RSTAR_HI_FAIL", "r* upper bound mismatch")

    # Exact t* = ln(r*) bracket: 1531/1000 < t* < 1532/1000
    t_star_lo, _ = _ln_bracket_q(r_star_lo, n_terms=36)
    _, t_star_hi = _ln_bracket_q(r_star_hi, n_terms=36)
    require_ok(t_star_lo > Fraction(1531, 1000), "XT04_TSTAR_LO_FAIL", "t* lower bound failed")
    require_ok(t_star_hi < Fraction(1532, 1000), "XT04_TSTAR_HI_FAIL", "t* upper bound failed")

    return {
        "d_unif_exact": {str(k): f"{v.numerator}/{v.denominator}" for k, v in d_unif.items()},
        "r2_counterexample_det": f"{det_r2.numerator}/{det_r2.denominator}",
        "r2_counterexample_exceeds_d2": True,
        "r2_counterexample_reff_lt_2": True,
        "r3_counterexample_det": f"{det_r3.numerator}/{det_r3.denominator}",
        "r3_counterexample_exceeds_d3": True,
        "r3_counterexample_reff_lt_3": True,
        "r4_boundary_det": f"{det_r4.numerator}/{det_r4.denominator}",
        "r4_boundary_reff_eq_4": True,
        "t_star_bracket": ["1531/1000", "1532/1000"],
        "r_star_bracket": ["10000/2163", "5000/1081"],
        "unconditional_floors_above_r_star": [6, 10],
        "all_exact_q_passed": True,
    }


# ---------------------------------------------------------------------------
# XT-05: Exact-Q GaugeShadow O(2), GL(d_h), and isCoherentEmergence
# ---------------------------------------------------------------------------


def verify_xt05_gauge_shadow_exact_q() -> dict[str, Any]:
    """Verify exact-Q O(2) GaugeShadow invariance, axis non-identifiability, GL(2) cancellation,
    and 5-clause scale-invariant isCoherentEmergence."""
    triples = ((3, 4, 5), (5, 12, 13), (8, 15, 17))
    u0 = (1, 0, 0)
    v0 = (0, 1, 0)
    lam, s_val = 7, 3

    def spike(u: tuple[int, int, int], v: tuple[int, int, int], i: int, j: int) -> int:
        return u[i] * u[j] + v[i] * v[j]

    def shadow(u: tuple[int, int, int], v: tuple[int, int, int], i: int, j: int) -> int:
        return lam * spike(u, v, i, j) + (s_val if i == j else 0)

    checked_triples = 0
    for a, b, c in triples:
        require_ok(a * a + b * b == c * c, "XT05_BAD_PYTH", "not a Pythagorean triple")
        rot_u = tuple(a * u0[i] + b * v0[i] for i in range(3))
        rot_v = tuple(-b * u0[i] + a * v0[i] for i in range(3))
        for i in range(3):
            for j in range(3):
                lhs = lam * spike(rot_u, rot_v, i, j) + (c * c) * (s_val if i == j else 0)
                rhs = (c * c) * shadow(u0, v0, i, j)
                require_ok(lhs == rhs, "XT05_SHADOW_DRIFT", "GaugeShadow O(2) invariance violated")
        # Axis non-identifiability: rot_u != c * u0 since b != 0
        require_ok(rot_u[1] != c * u0[1], "XT05_AXIS_IDENTIFIABLE", "rotated axis must move")
        checked_triples += 1

    # Exact GL(2) non-orthogonal gauge cancellation: G = [[3, 1], [1, 2]], det(G) = 5
    # Verify (W_o @ G^{-1}) @ (G @ W_v) == W_o @ W_v while ||G @ W_v||_F^2 != ||W_v||_F^2!
    g_mat = ((Fraction(3, 1), Fraction(1, 1)), (Fraction(1, 1), Fraction(2, 1)))
    det_g = g_mat[0][0] * g_mat[1][1] - g_mat[0][1] * g_mat[1][0]
    require_ok(det_g == Fraction(5, 1), "XT05_GL_DET_MISMATCH", "det(G) != 5")
    g_inv = (
        (g_mat[1][1] / det_g, -g_mat[0][1] / det_g),
        (-g_mat[1][0] / det_g, g_mat[0][0] / det_g),
    )
    wv = ((Fraction(2, 1), Fraction(-1, 1)), (Fraction(1, 1), Fraction(3, 1)))
    wo = ((Fraction(1, 1), Fraction(4, 1)), (Fraction(-2, 1), Fraction(1, 1)))

    def matmul2(a: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]],
                b: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]) -> tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]:
        return (
            (a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]),
            (a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]),
        )

    def frob_sq2(m: tuple[tuple[Fraction, Fraction], tuple[Fraction, Fraction]]) -> Fraction:
        return m[0][0] ** 2 + m[0][1] ** 2 + m[1][0] ** 2 + m[1][1] ** 2

    wv_g = matmul2(g_mat, wv)
    wo_g = matmul2(wo, g_inv)
    orig_prod = matmul2(wo, wv)
    gauge_prod = matmul2(wo_g, wv_g)
    require_ok(orig_prod == gauge_prod, "XT05_GL_PROD_DRIFT", "GL(d_h) attention map not invariant")
    orig_norm_sq = frob_sq2(wv) + frob_sq2(wo)
    gauge_norm_sq = frob_sq2(wv_g) + frob_sq2(wo_g)
    require_ok(gauge_norm_sq != orig_norm_sq, "XT05_GL_NORM_UNCHANGED", "parameter norm should distort under GL")

    # Exact 5-clause isCoherentEmergence scale invariance with scale factor c = 37/13
    scale = Fraction(37, 13)
    e0, e1 = Fraction(5, 1), Fraction(8, 1)
    lmax, lplus, tau = Fraction(9, 1), Fraction(2, 1), Fraction(3, 1)
    align, align_min = Fraction(9, 10), Fraction(7, 10)
    rho, rho_max = Fraction(1, 2), Fraction(6, 7)
    sepi, sepi_min = Fraction(5, 1), Fraction(4, 1)
    ok_base = (e1 >= e0) and (lmax > tau * lplus) and (align >= align_min) and (rho < rho_max) and (sepi >= sepi_min)
    ok_scaled = (
        (scale * e1 >= scale * e0)
        and (scale * lmax > tau * (scale * lplus))
        and (align >= align_min)
        and (rho < rho_max)
        and (sepi >= sepi_min)
    )
    require_ok(ok_base and ok_scaled, "XT05_COHERENT_SCALE_FAIL", "isCoherentEmergence scale invariance failed")

    return {
        "pythagorean_triples_verified": checked_triples,
        "axis_non_identifiable_verified": True,
        "gl2_exact_product_residual": "0/1",
        "gl2_orig_param_norm_sq": f"{orig_norm_sq.numerator}/{orig_norm_sq.denominator}",
        "gl2_transformed_param_norm_sq": f"{gauge_norm_sq.numerator}/{gauge_norm_sq.denominator}",
        "coherent_emergence_scale_invariant": True,
        "all_exact_q_passed": True,
    }


# ---------------------------------------------------------------------------
# XT-06: Exact-Q Guarded Seki-Aitken Delta^2 Rational Extrapolation (bayt#27)
# ---------------------------------------------------------------------------


def seki_aitken_step_q(a: Fraction, b: Fraction, c: Fraction, max_amp: Fraction = SEKI_MAX_AMP) -> dict[str, Any]:
    """Cancellation-guarded exact-Q Seki-Aitken Delta^2 operator.

    Formula: S(a, b, c) = b + (b - a)*(c - b) / ((b - a) - (c - b))
    Guard (bayt-al-hikma#27): 0 < rho < 1 AND |1 - rho|^{-1} <= max_amp (default 7 => rho <= 6/7).
    """
    require_ok(isinstance(a, Fraction) and isinstance(b, Fraction) and isinstance(c, Fraction), "SEKI_NOT_FRACTION", "inputs must be Fraction")
    require_ok(isinstance(max_amp, Fraction) and max_amp > Fraction(1, 1), "SEKI_BAD_MAX_AMP", "max_amp must be > 1")
    d1 = b - a
    d2 = c - b
    if d1 == Fraction(0, 1):
        return {"guard_passed": False, "reason": "ZERO_FIRST_DIFF", "rho": None, "amp": None, "extrap": None}
    rho = d2 / d1
    denom = Fraction(1, 1) - rho
    if denom == Fraction(0, 1):
        return {"guard_passed": False, "reason": "UNIT_RATIO_CLIFF", "rho": rho, "amp": None, "extrap": None}
    amp = abs(Fraction(1, 1) / denom)
    if not (Fraction(0, 1) < rho < Fraction(1, 1)):
        return {"guard_passed": False, "reason": "NON_CONTRACTIVE_RHO", "rho": rho, "amp": amp, "extrap": None}
    if amp > max_amp:
        return {"guard_passed": False, "reason": "AMPLIFICATION_CLIFF", "rho": rho, "amp": amp, "extrap": None}
    extrap = b + (d1 * d2) / (d1 - d2)
    return {"guard_passed": True, "reason": "OK", "rho": rho, "amp": amp, "extrap": extrap}


def verify_xt06_seki_exact_q() -> dict[str, Any]:
    """Verify exact-Q Seki-Aitken fixed-point recovery, Liu Hui rho=1/4 coincidence,
    and denominator-cliff amplification guard |1 - rho|^{-1} <= 7."""
    # Exact geometric sequence L_k = L_inf + e * rho^k for L_inf = 3/11, e = 5/7, rho = 1/4
    l_inf = Fraction(3, 11)
    err = Fraction(5, 7)
    rho_q = Fraction(1, 4)
    a = l_inf + err
    b = l_inf + err * rho_q
    c = l_inf + err * rho_q * rho_q
    res = seki_aitken_step_q(a, b, c)
    require_ok(res["guard_passed"] is True, "XT06_VALID_BLOCKED", "rho=1/4 must pass guard")
    require_ok(res["extrap"] == l_inf, "XT06_FIXED_POINT_FAIL", "Seki rule failed exact recovery")
    # Liu Hui 1/3 rule coincidence iff rho == 1/4: c + (c - b)/3 == S(a, b, c)
    liu_hui = c + (c - b) / Fraction(3, 1)
    require_ok(liu_hui == res["extrap"], "XT06_LIU_HUI_FAIL", "Liu Hui coincidence failed at rho=1/4")

    # Amplification cliff boundary: rho = 6/7 => amp = 7 (passes); rho = 7/8 => amp = 8 (blocked!)
    res_boundary = seki_aitken_step_q(Fraction(0, 1), Fraction(7, 1), Fraction(13, 1))
    require_ok(res_boundary["guard_passed"] is True and res_boundary["amp"] == Fraction(7, 1), "XT06_AMP7_FAIL", "rho=6/7 boundary failed")
    res_cliff = seki_aitken_step_q(Fraction(0, 1), Fraction(8, 1), Fraction(15, 1))
    require_ok(res_cliff["guard_passed"] is False and res_cliff["reason"] == "AMPLIFICATION_CLIFF", "XT06_AMP8_ESCAPE", "rho=7/8 cliff not caught")

    return {
        "exact_geometric_recovery_residual": "0/1",
        "liu_hui_quarter_coincidence": True,
        "amp_7_boundary_passed": True,
        "amp_8_cliff_blocked": True,
        "all_exact_q_passed": True,
    }


def eval_seki_trajectory_float(
    series: Sequence[float],
    max_amp: float = 7.0,
) -> dict[str, Any]:
    """Evaluate guarded vs unguarded Seki-Aitken Delta^2 vs linear/EMA extrapolation on a scalar trajectory.

    Evaluates 1-step-ahead / horizon-limit prediction against the actual series final value L_final
    at every sliding triple (L_{t-2}, L_{t-1}, L_t) for t >= 2.
    """
    n = len(series)
    require_ok(n >= 4, "SERIES_TOO_SHORT", "trajectory needs >= 4 points")
    vals = [require_finite_float(x, f"series[{i}]") for i, x in enumerate(series)]
    target = vals[-1]
    max_amp_f = require_finite_float(max_amp, "max_amp", lo=1.0001)

    guarded_preds: list[tuple[int, float, float, float]] = []
    unguarded_max_abs = 0.0
    unguarded_div_count = 0
    total_triples = 0
    guard_pass_count = 0

    ema_val = vals[0]
    ema_alpha = 0.3
    seki_abs_errs: list[float] = []
    lin_abs_errs: list[float] = []
    ema_abs_errs: list[float] = []

    for t in range(2, n - 1):
        total_triples += 1
        a, b, c = vals[t - 2], vals[t - 1], vals[t]
        ema_val = ema_alpha * c + (1.0 - ema_alpha) * ema_val
        d1 = b - a
        d2 = c - b
        if abs(d1) > 1e-12 and abs(d1 - d2) > 1e-15:
            raw_extrap = b + (d1 * d2) / (d1 - d2)
            if abs(raw_extrap) > unguarded_max_abs:
                unguarded_max_abs = abs(raw_extrap)
            if abs(raw_extrap - target) > 5.0 * max(1.0, abs(target)):
                unguarded_div_count += 1
            rho = d2 / d1
            amp = abs(1.0 / (1.0 - rho)) if abs(1.0 - rho) > 1e-15 else float("inf")
            if 0.0 < rho < 1.0 and amp <= max_amp_f:
                guard_pass_count += 1
                guarded_preds.append((t, raw_extrap, rho, amp))
                lin_pred = c + d2
                seki_abs_errs.append(abs(raw_extrap - target))
                lin_abs_errs.append(abs(lin_pred - target))
                ema_abs_errs.append(abs(ema_val - target))

    mean_seki_err = sum(seki_abs_errs) / len(seki_abs_errs) if seki_abs_errs else None
    mean_lin_err = sum(lin_abs_errs) / len(lin_abs_errs) if lin_abs_errs else None
    mean_ema_err = sum(ema_abs_errs) / len(ema_abs_errs) if ema_abs_errs else None

    return {
        "n_points": n,
        "total_triples": total_triples,
        "guard_pass_count": guard_pass_count,
        "guard_pass_rate": guard_pass_count / total_triples if total_triples > 0 else 0.0,
        "unguarded_max_abs": unguarded_max_abs,
        "unguarded_divergence_count": unguarded_div_count,
        "mean_guarded_seki_err": mean_seki_err,
        "mean_linear_err_on_guarded": mean_lin_err,
        "mean_ema_err_on_guarded": mean_ema_err,
        "guarded_beats_linear": (
            mean_seki_err is not None and mean_lin_err is not None and mean_seki_err < mean_lin_err
        ),
        "guarded_beats_ema": (
            mean_seki_err is not None and mean_ema_err is not None and mean_seki_err < mean_ema_err
        ),
        "first_guarded_idx": guarded_preds[0][0] if guarded_preds else None,
        "last_guarded_pred": guarded_preds[-1][1] if guarded_preds else None,
    }


# ---------------------------------------------------------------------------
# Exact Pure-Stdlib Statistics: AUROC, Fisher Exact, Mann-Whitney U, KM Median
# ---------------------------------------------------------------------------


def exact_auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Exact rank-based AUROC with exact tie handling (0.5 per tie)."""
    require_ok(len(labels) == len(scores) and len(labels) >= 2, "AUROC_LEN_MISMATCH", "labels/scores length mismatch")
    pos: list[float] = []
    neg: list[float] = []
    for i, (y, s) in enumerate(zip(labels, scores)):
        yi = require_strict_int(y, f"labels[{i}]", lo=0, hi=1)
        sf = require_finite_float(s, f"scores[{i}]")
        if yi == 1:
            pos.append(sf)
        else:
            neg.append(sf)
    require_ok(len(pos) >= 1 and len(neg) >= 1, "AUROC_SINGLE_CLASS", "AUROC needs both classes")
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher exact test p-value for 2x2 table [[a, b], [c, d]]."""
    ai = require_strict_int(a, "a", lo=0)
    bi = require_strict_int(b, "b", lo=0)
    ci = require_strict_int(c, "c", lo=0)
    di = require_strict_int(d, "d", lo=0)
    r1 = ai + bi
    r2 = ci + di
    c1 = ai + ci
    n = r1 + r2
    require_ok(n >= 1, "FISHER_EMPTY", "empty 2x2 table")
    denom = math.comb(n, c1)

    def prob(k: int) -> Fraction:
        return Fraction(math.comb(r1, k) * math.comb(r2, c1 - k), denom)

    p_obs = prob(ai)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    total = Fraction(0, 1)
    for k in range(lo, hi + 1):
        pk = prob(k)
        if pk <= p_obs:
            total += pk
    return float(min(Fraction(1, 1), total))


def mann_whitney_u_two_sided(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float]:
    """Exact small-sample permutation / rank-sum Mann-Whitney U test (exact when n1+n2 <= 20)."""
    x_list = [require_finite_float(v, f"xs[{i}]") for i, v in enumerate(xs)]
    y_list = [require_finite_float(v, f"ys[{i}]") for i, v in enumerate(ys)]
    n1, n2 = len(x_list), len(y_list)
    require_ok(n1 >= 1 and n2 >= 1, "MWU_EMPTY", "both groups must be non-empty")

    combined = [(v, 0) for v in x_list] + [(v, 1) for v in y_list]
    combined.sort(key=lambda item: item[0])
    # Assign average ranks (1-based)
    n_tot = n1 + n2
    ranks = [0.0] * n_tot
    tie_sum = 0.0
    i = 0
    while i < n_tot:
        j = i + 1
        while j < n_tot and combined[j][0] == combined[i][0]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = avg_r
        t = j - i
        if t > 1:
            tie_sum += t * t * t - t
        i = j

    r1_obs = sum(ranks[k] for k in range(n_tot) if combined[k][1] == 0)
    u1 = r1_obs - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u_stat = min(u1, u2)

    # Exact rank-sum DP when n_tot <= 24 (16 for 8 vs 8 is instant!)
    # Double ranks to exact integers so ties (half-integers) are exact ints!
    int_ranks = [int(round(2.0 * r)) for r in ranks]
    target_sum2 = int(round(2.0 * r1_obs))
    mean_sum2 = n1 * (n_tot + 1)
    obs_dist = abs(target_sum2 - mean_sum2)

    if n_tot <= 24:
        # DP over (count_picked, sum_of_2x_ranks) -> multiplicity
        dp: list[dict[int, int]] = [{} for _ in range(n1 + 1)]
        dp[0][0] = 1
        for r2 in int_ranks:
            for c_idx in range(min(n1, n_tot) - 1, -1, -1):
                cur = dp[c_idx]
                if not cur:
                    continue
                nxt = dp[c_idx + 1]
                for s_val, cnt in cur.items():
                    ns = s_val + r2
                    nxt[ns] = nxt.get(ns, 0) + cnt
        total_ways = math.comb(n_tot, n1)
        extreme = sum(cnt for s_val, cnt in dp[n1].items() if abs(s_val - mean_sum2) >= obs_dist)
        p_val = min(1.0, extreme / total_ways)
    else:
        mu = 0.5 * n1 * n2
        var = (n1 * n2 / 12.0) * ((n_tot + 1.0) - tie_sum / (n_tot * (n_tot - 1.0)))
        if var <= 0.0:
            p_val = 1.0
        else:
            z = (abs(u1 - mu) - 0.5) / math.sqrt(var)
            p_val = math.erfc(max(0.0, z) / math.sqrt(2.0))

    return {"u1": u1, "u2": u2, "u_min": u_stat, "p_two_sided": p_val}


def wilcoxon_signed_rank_two_sided(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float | int]:
    """Pure-stdlib two-sided paired Wilcoxon signed-rank test (exact DP for n<=20 without ties, else normal approx)."""
    x_list = [require_finite_float(v, f"xs[{i}]") for i, v in enumerate(xs)]
    y_list = [require_finite_float(v, f"ys[{i}]") for i, v in enumerate(ys)]
    require_ok(len(x_list) == len(y_list) and len(x_list) >= 1, "WILCOXON_LEN_MISMATCH", "paired groups must have equal len >= 1")
    nz = [x - y for x, y in zip(x_list, y_list) if x != y]
    n = len(nz)
    if n == 0:
        return {"n_nonzero": 0, "w_plus": 0.0, "w_minus": 0.0, "w_min": 0.0, "p_two_sided": 1.0}

    pairs = sorted((abs(d), 1 if d > 0.0 else -1) for d in nz)
    ranks = [0.0] * n
    tie_sum = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = avg_r
        t = j - i
        if t > 1:
            tie_sum += t * t * t - t
        i = j

    w_plus = sum(ranks[k] for k in range(n) if pairs[k][1] > 0)
    w_minus = sum(ranks[k] for k in range(n) if pairs[k][1] < 0)
    w_min = min(w_plus, w_minus)

    if n <= 20 and tie_sum == 0.0:
        max_s = n * (n + 1) // 2
        dp = [0] * (max_s + 1)
        dp[0] = 1
        for r in range(1, n + 1):
            for s in range(max_s, r - 1, -1):
                dp[s] += dp[s - r]
        w_int = int(round(w_min))
        tail = sum(dp[: w_int + 1])
        p_val = min(1.0, float(Fraction(2 * tail, 1 << n)))
    else:
        mu = n * (n + 1) / 4.0
        var = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_sum) / 24.0
        if var <= 0.0:
            p_val = 1.0
        else:
            z = abs(w_plus - mu) / math.sqrt(var)
            p_val = math.erfc(z / math.sqrt(2.0))

    return {"n_nonzero": n, "w_plus": w_plus, "w_minus": w_minus, "w_min": w_min, "p_two_sided": p_val}


def paired_sign_test_two_sided(xs: Sequence[float], ys: Sequence[float]) -> dict[str, float | int]:
    """Exact pure-stdlib two-sided paired binomial sign test (zero ties dropped, exact Fraction sum)."""
    x_list = [require_finite_float(v, f"xs[{i}]") for i, v in enumerate(xs)]
    y_list = [require_finite_float(v, f"ys[{i}]") for i, v in enumerate(ys)]
    require_ok(len(x_list) == len(y_list) and len(x_list) >= 1, "SIGN_LEN_MISMATCH", "paired groups must have equal len >= 1")
    nz = [x - y for x, y in zip(x_list, y_list) if x != y]
    n = len(nz)
    n_neg = sum(1 for d in nz if d < 0.0)
    n_pos = sum(1 for d in nz if d > 0.0)
    if n == 0:
        return {"n_nonzero": 0, "n_neg": 0, "n_pos": 0, "p_two_sided": 1.0}
    k = min(n_neg, n_pos)
    tail_num = sum(math.comb(n, i) for i in range(k + 1))
    p_val = min(1.0, float(Fraction(2 * tail_num, 1 << n)))
    return {"n_nonzero": n, "n_neg": n_neg, "n_pos": n_pos, "p_two_sided": p_val}


def iaaft_surrogate(series: Sequence[float], seed: int = 1, n_iter: int = 5) -> list[float]:
    """Deterministic pure-stdlib IAAFT surrogate preserving exact sorted marginals & power spectrum."""
    vals = [require_finite_float(x, f"iaaft[{i}]") for i, x in enumerate(series)]
    n = len(vals)
    require_ok(n >= 4, "IAAFT_TOO_SHORT", "IAAFT needs >= 4 points")
    s_seed = require_strict_int(seed, "seed", lo=0)
    iters = require_strict_int(n_iter, "n_iter", lo=1, hi=50)

    sorted_vals = sorted(vals)
    # Exact DFT amplitudes of original series
    two_pi_over_n = (2.0 * math.pi) / n
    orig_amp: list[float] = []
    for k in range(n):
        re = 0.0
        im = 0.0
        for t in range(n):
            ang = two_pi_over_n * k * t
            re += vals[t] * math.cos(ang)
            im -= vals[t] * math.sin(ang)
        orig_amp.append(math.hypot(re, im))

    # Deterministic LCG permutation for initial surrogate
    state = (s_seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    surr = list(vals)
    for i in range(n - 1, 0, -1):
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        j = state % (i + 1)
        surr[i], surr[j] = surr[j], surr[i]

    for _ in range(iters):
        # Match Fourier amplitudes keeping surrogate phases
        f_re: list[float] = []
        f_im: list[float] = []
        for k in range(n):
            re = 0.0
            im = 0.0
            for t in range(n):
                ang = two_pi_over_n * k * t
                re += surr[t] * math.cos(ang)
                im -= surr[t] * math.sin(ang)
            mag = math.hypot(re, im)
            scale = (orig_amp[k] / mag) if mag > 1e-15 else 0.0
            f_re.append(re * scale)
            f_im.append(im * scale)
        # Inverse DFT (real part)
        inv: list[float] = []
        for t in range(n):
            acc = 0.0
            for k in range(n):
                ang = two_pi_over_n * k * t
                acc += f_re[k] * math.cos(ang) - f_im[k] * math.sin(ang)
            inv.append(acc / n)
        # Rank-order remap to exact sorted marginal distribution
        order = sorted(range(n), key=lambda idx: inv[idx])
        nxt = [0.0] * n
        for rank_idx, pos in enumerate(order):
            nxt[pos] = sorted_vals[rank_idx]
        surr = nxt
    return surr


def kaplan_meier_median(observations: Sequence[tuple[int, bool]]) -> int | None:
    """Exact Kaplan-Meier median step matching upstream ufo/results.py."""
    require_ok(len(observations) >= 1, "KM_EMPTY", "observations must be non-empty")
    clean: list[tuple[int, bool]] = []
    for idx, (t, ev) in enumerate(observations):
        ti = require_strict_int(t, f"obs[{idx}].time", lo=0)
        require_ok(type(ev) is bool, "KM_BAD_EVENT", f"obs[{idx}].event must be bool")
        clean.append((ti, ev))
    survival = 1.0
    event_times = sorted({t for t, ev in clean if ev})
    for t in event_times:
        at_risk = sum(1 for obs_t, _ in clean if obs_t >= t)
        events = sum(1 for obs_t, ev in clean if obs_t == t and ev)
        survival *= 1.0 - events / at_risk
        if survival <= 0.5:
            return t
    return None
