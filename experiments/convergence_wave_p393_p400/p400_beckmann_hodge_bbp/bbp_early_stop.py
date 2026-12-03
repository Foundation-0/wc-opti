"""Zero-dependency G10_BBP spectral early-stopping gate and exact-Q BBP oracle.

Clean-room pure-stdlib module designed for `EXP-P400-BECKMANN-BBP-EXACT` and
drop-in integration into `wc-spec` Round 05 LoRA telemetry (`G10_BBP`).
Zero third-party dependencies, zero bare `assert` statements, strict integer
type validation, deterministic cyclic Jacobi eigensolver, and exact Gavish-Donoho
Marchenko-Pastur median bulk calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Any, Sequence


class BBPGateError(ValueError):
    """Typed fail-closed exception carrying a stable refusal code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require_bbp(cond: bool, code: str, message: str) -> None:
    """Fail-closed guard replacing bare `assert` statements."""
    if not cond:
        raise BBPGateError(code, message)


def require_strict_int(value: Any, name: str) -> int:
    """Reject booleans and non-integers under strict `type(x) is int`."""
    if type(value) is not int:
        raise BBPGateError(
            "STRICT_INT_BOOL_REJECTED",
            f"{name} must be strict int (got {type(value).__name__})",
        )
    return value


def _require_finite_number(value: Any, name: str, code: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BBPGateError(code, f"{name} must be finite real number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise BBPGateError(code, f"{name} overflows IEEE-754 float64") from exc
    if not math.isfinite(out):
        raise BBPGateError(code, f"{name} must be finite (got {value!r})")
    return out


# ---------------------------------------------------------------------------
# Exact-Q (fractions.Fraction) BBP Algebraic Oracle
# ---------------------------------------------------------------------------


def bbp_exact_q(theta: Fraction, s: Fraction) -> dict[str, Any]:
    """Evaluate exact rational BBP phase-transition quantities for gamma = s^2.

    For aspect ratio `gamma = s^2` (`s > 0`) and signal-to-noise ratio `theta > 0`:
      - MP upper bulk edge:        lambda_+(s^2) = (1 + s)^2
      - MP lower bulk edge:        lambda_-(s^2) = (1 - s)^2
      - Supercritical branch:      lambda_out(theta, s^2) = (1 + theta)(theta + s^2) / theta
      - Exact gap identity:        lambda_out - lambda_+ = (theta - s)^2 / theta
      - Exact derivative:          d(lambda_out)/d(theta) = (theta^2 - s^2) / theta^2
      - Left squared overlap:      (theta^2 - s^2) / (theta * (theta + s^2))  if theta > s else 0
      - Right squared overlap:     (theta^2 - s^2) / (theta * (theta + 1))    if theta > s else 0
    """
    require_bbp(
        isinstance(theta, Fraction) and isinstance(s, Fraction),
        "BBP_NONPOSITIVE_PARAM",
        "theta and s must be exact Fraction instances",
    )
    require_bbp(
        theta > 0 and s > 0,
        "BBP_NONPOSITIVE_PARAM",
        f"theta and s must be strictly positive (got theta={theta}, s={s})",
    )
    gamma = s * s
    lambda_plus = (1 + s) * (1 + s)
    lambda_minus = (1 - s) * (1 - s)
    lambda_out_branch = (1 + theta) * (theta + gamma) / theta
    gap_branch = lambda_out_branch - lambda_plus
    gap_identity = (theta - s) * (theta - s) / theta
    deriv = (theta * theta - gamma) / (theta * theta)
    is_supercritical = theta > s
    if is_supercritical:
        lambda_bbp = lambda_out_branch
        left_overlap = (theta * theta - gamma) / (theta * (theta + gamma))
        right_overlap = (theta * theta - gamma) / (theta * (theta + 1))
    else:
        lambda_bbp = lambda_plus
        left_overlap = Fraction(0)
        right_overlap = Fraction(0)
    return {
        "theta": theta,
        "s": s,
        "gamma": gamma,
        "is_supercritical": is_supercritical,
        "lambda_plus": lambda_plus,
        "lambda_minus": lambda_minus,
        "lambda_out_branch": lambda_out_branch,
        "lambda_bbp": lambda_bbp,
        "gap_branch": gap_branch,
        "gap_identity": gap_identity,
        "derivative": deriv,
        "left_overlap": left_overlap,
        "right_overlap": right_overlap,
        "bulk_edge_ratio": lambda_bbp / lambda_plus,
    }


def bbp_exact_q_supercritical(theta: Fraction, s: Fraction) -> dict[str, Any]:
    """Strict supercritical exact-Q BBP evaluation, refusing theta <= s."""
    res = bbp_exact_q(theta, s)
    require_bbp(
        res["is_supercritical"],
        "BBP_NOT_SUPERCRITICAL",
        f"theta={theta} is not strictly supercritical above s={s}",
    )
    return res


def bbp_inverse_snr(rho: float, gamma: float) -> tuple[float, float]:
    """Invert normalized outlier ratio `rho = lambda / sigma^2` to `(theta_hat, overlap_L)`.

    Returns `(0.0, 0.0)` when `rho <= (1 + sqrt(gamma))^2` (subcritical bulk).
    """
    rho_f = _require_finite_number(rho, "rho", "BBP_INVALID_SPECTRUM")
    gam_f = _require_finite_number(gamma, "gamma", "BBP_NONPOSITIVE_PARAM")
    require_bbp(gam_f > 0.0, "BBP_NONPOSITIVE_PARAM", "gamma must be > 0")
    s = math.sqrt(gam_f)
    lam_plus = (1.0 + s) * (1.0 + s)
    if rho_f <= lam_plus:
        return (0.0, 0.0)
    lam_minus = (1.0 - s) * (1.0 - s)
    disc = max(0.0, (rho_f - lam_plus) * (rho_f - lam_minus))
    theta_hat = 0.5 * ((rho_f - 1.0 - gam_f) + math.sqrt(disc))
    if theta_hat <= s:
        return (0.0, 0.0)
    overlap_left = (theta_hat * theta_hat - gam_f) / (theta_hat * (theta_hat + gam_f))
    return (theta_hat, overlap_left)


# ---------------------------------------------------------------------------
# Exact Gavish-Donoho Marchenko-Pastur Median (Singularity-Free Quadrature)
# ---------------------------------------------------------------------------


def _mp_cdf_angle(theta: float, gamma: float, sqrt_gamma: float, panels: int = 128) -> float:
    """Compute MP CDF F_gamma(u(theta)) via composite Simpson's rule on [0, theta].

    Under u(t) = 1 + gamma - 2*sqrt(gamma)*cos(t), the endpoint square-root
    singularities cancel analytically:
        f_gamma(u) du = (2 / pi) * sin^2(t) / (1 + gamma - 2*sqrt(gamma)*cos(t)) dt.
    """
    if theta <= 0.0:
        return 0.0
    if theta >= math.pi:
        return 1.0
    n = panels if (panels % 2 == 0) else panels + 1
    h = theta / n
    one_minus_sg_sq = (1.0 - sqrt_gamma) * (1.0 - sqrt_gamma)
    four_sg = 4.0 * sqrt_gamma

    def integrand(t: float) -> float:
        half = 0.5 * t
        sh = math.sin(half)
        ch = math.cos(half)
        sh2 = sh * sh
        ch2 = ch * ch
        if one_minus_sg_sq == 0.0:
            return ch2
        return (4.0 * sh2 * ch2) / (one_minus_sg_sq + four_sg * sh2)

    acc = integrand(0.0) + integrand(theta)
    for i in range(1, n):
        coeff = 4.0 if (i & 1) else 2.0
        acc += coeff * integrand(i * h)
    return (2.0 / math.pi) * (h / 3.0) * acc


def mp_median(gamma: float) -> float:
    """Compute the exact Marchenko-Pastur median mu_MP(gamma) for gamma in (0, 1]."""
    gam = _require_finite_number(gamma, "gamma", "BBP_NONPOSITIVE_PARAM")
    require_bbp(0.0 < gam <= 1.0, "BBP_NONPOSITIVE_PARAM", f"gamma must be in (0, 1], got {gam}")
    if gam < 1e-12:
        return 1.0
    sg = math.sqrt(gam)
    lo = 0.0
    hi = math.pi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _mp_cdf_angle(mid, gam, sg) < 0.5:
            lo = mid
        else:
            hi = mid
    theta_med = 0.5 * (lo + hi)
    return 1.0 + gam - 2.0 * sg * math.cos(theta_med)


# ---------------------------------------------------------------------------
# Pure-Stdlib Deterministic Cyclic Jacobi Symmetric Eigensolver
# ---------------------------------------------------------------------------


def symmetric_eigenvalues(
    matrix: Sequence[Sequence[float]],
    *,
    max_sweeps: int = 40,
    tol: float = 1e-12,
) -> list[float]:
    """Compute eigenvalues of a real symmetric matrix (descending) via cyclic Jacobi."""
    sweeps = require_strict_int(max_sweeps, "max_sweeps")
    require_bbp(sweeps >= 1, "BBP_INVALID_GATE_CONFIG", "max_sweeps must be >= 1")
    tol_f = _require_finite_number(tol, "tol", "BBP_INVALID_GATE_CONFIG")
    require_bbp(tol_f > 0.0, "BBP_INVALID_GATE_CONFIG", "tol must be > 0")
    m = len(matrix)
    require_bbp(m > 0, "BBP_INVALID_SHAPE", "symmetric matrix must be non-empty")
    a: list[list[float]] = []
    scale = 0.0
    for i in range(m):
        row = matrix[i]
        require_bbp(len(row) == m, "BBP_INVALID_SHAPE", "symmetric matrix must be square")
        cur: list[float] = []
        for j in range(m):
            v = _require_finite_number(row[j], f"matrix[{i}][{j}]", "BBP_INVALID_SPECTRUM")
            cur.append(v)
            av = abs(v)
            if av > scale:
                scale = av
        a.append(cur)

    sym_tol = 1e-9 * max(1.0, scale)
    for i in range(m):
        for j in range(i + 1, m):
            require_bbp(
                abs(a[i][j] - a[j][i]) <= sym_tol,
                "BBP_ASYMMETRIC_MATRIX",
                f"matrix[{i}][{j}]={a[i][j]} != matrix[{j}][{i}]={a[j][i]}",
            )

    if scale == 0.0:
        return [0.0] * m

    eps = tol_f * scale
    converged = False
    for _ in range(sweeps):
        max_off = 0.0
        for p in range(m - 1):
            row_p = a[p]
            for q in range(p + 1, m):
                apq = row_p[q]
                abs_apq = abs(apq)
                if abs_apq > max_off:
                    max_off = abs_apq
                if abs_apq <= eps:
                    continue
                app = row_p[p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.hypot(1.0, tau))
                else:
                    t = -1.0 / (-tau + math.hypot(1.0, tau))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                row_q = a[q]
                row_p[p] = app - t * apq
                row_q[q] = aqq + t * apq
                row_p[q] = 0.0
                row_q[p] = 0.0
                for k in range(m):
                    if k == p or k == q:
                        continue
                    akp = a[k][p]
                    akq = a[k][q]
                    new_p = c * akp - s * akq
                    new_q = s * akp + c * akq
                    a[k][p] = new_p
                    row_p[k] = new_p
                    a[k][q] = new_q
                    row_q[k] = new_q
        if max_off <= eps:
            converged = True
            break

    if not converged:
        final_max_off = 0.0
        for p in range(m - 1):
            row_p = a[p]
            for q in range(p + 1, m):
                abs_apq = abs(row_p[q])
                if abs_apq > final_max_off:
                    final_max_off = abs_apq
        require_bbp(
            final_max_off <= eps,
            "BBP_JACOBI_NOT_CONVERGED",
            f"cyclic Jacobi did not converge in {sweeps} sweeps (max_off={final_max_off:.3e} > {eps:.3e})",
        )

    eigs = [a[i][i] for i in range(m)]
    eigs.sort(reverse=True)
    return eigs


def gram_eigenvalues(delta_w: Sequence[Sequence[float]]) -> tuple[list[float], int, int]:
    """Compute descending eigenvalues of G = (1/n) X X^T (transposing if rows > cols)."""
    rows = len(delta_w)
    require_bbp(rows > 0, "BBP_INVALID_SHAPE", "delta_w must have at least 1 row")
    cols = len(delta_w[0])
    require_bbp(cols > 0, "BBP_INVALID_SHAPE", "delta_w must have at least 1 col")
    mat: list[list[float]] = []
    for i in range(rows):
        row = delta_w[i]
        require_bbp(len(row) == cols, "BBP_INVALID_SHAPE", "delta_w must be rectangular")
        mat.append([
            _require_finite_number(row[j], f"delta_w[{i}][{j}]", "BBP_INVALID_SPECTRUM")
            for j in range(cols)
        ])

    if rows <= cols:
        m, n = rows, cols
        work = mat
    else:
        m, n = cols, rows
        work = [[mat[r][c] for r in range(rows)] for c in range(cols)]

    inv_n = 1.0 / float(n)
    gram: list[list[float]] = [[0.0] * m for _ in range(m)]
    for i in range(m):
        wi = work[i]
        for j in range(i, m):
            wj = work[j]
            dot = 0.0
            for k in range(n):
                dot += wi[k] * wj[k]
            val = dot * inv_n
            gram[i][j] = val
            gram[j][i] = val

    raw_eigs = symmetric_eigenvalues(gram)
    eig_scale = max(1.0, abs(raw_eigs[0]))
    neg_tol = 1e-10 * eig_scale
    clamped = [0.0 if (-neg_tol < v < 0.0) else v for v in raw_eigs]
    return (clamped, m, n)


# ---------------------------------------------------------------------------
# G10_BBP Gate Configuration, Step Telemetry & Stateful Early-Stopping Monitor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BBPGateConfig:
    """Preregistered configuration for the `G10_BBP` spectral early-stopping gate."""

    z_tw: float = 3.5
    arm_min_signal_fraction: float = 0.08
    arm_min_bulk_edge_ratio: float = 1.25
    arm_patience: int = 2
    stop_rel_drop: float = 0.08
    stop_patience: int = 3

    def __post_init__(self) -> None:
        z_tw = _require_finite_number(self.z_tw, "z_tw", "BBP_INVALID_GATE_CONFIG")
        f_min = _require_finite_number(
            self.arm_min_signal_fraction, "arm_min_signal_fraction", "BBP_INVALID_GATE_CONFIG"
        )
        r_min = _require_finite_number(
            self.arm_min_bulk_edge_ratio, "arm_min_bulk_edge_ratio", "BBP_INVALID_GATE_CONFIG"
        )
        drop = _require_finite_number(
            self.stop_rel_drop, "stop_rel_drop", "BBP_INVALID_GATE_CONFIG"
        )
        arm_p = require_strict_int(self.arm_patience, "arm_patience")
        stop_p = require_strict_int(self.stop_patience, "stop_patience")
        require_bbp(z_tw >= 0.0, "BBP_INVALID_GATE_CONFIG", "z_tw must be >= 0")
        require_bbp(
            0.0 < f_min < 1.0,
            "BBP_INVALID_GATE_CONFIG",
            "arm_min_signal_fraction must be in (0, 1)",
        )
        require_bbp(
            r_min > 1.0,
            "BBP_INVALID_GATE_CONFIG",
            "arm_min_bulk_edge_ratio must be > 1",
        )
        require_bbp(
            0.0 < drop < 1.0,
            "BBP_INVALID_GATE_CONFIG",
            "stop_rel_drop must be in (0, 1)",
        )
        require_bbp(arm_p >= 1, "BBP_INVALID_GATE_CONFIG", "arm_patience must be >= 1")
        require_bbp(stop_p >= 1, "BBP_INVALID_GATE_CONFIG", "stop_patience must be >= 1")


@dataclass(frozen=True)
class BBPStepTelemetry:
    """Single-checkpoint spectral telemetry emitted by `G10_BBP`."""

    step: int
    m: int
    n: int
    gamma: float
    mp_median: float
    emp_median: float
    sigma2_hat: float
    lambda_plus_hat: float
    sigma_tw: float
    tau_edge: float
    lambda_max: float
    supercritical_count: int
    signal_fraction: float
    bulk_edge_ratio: float
    top_snr_hat: float
    top_overlap_hat: float
    armed: bool
    should_stop: bool
    peak_step: int | None
    peak_signal_fraction: float


def _sorted_median(desc_vals: list[float]) -> float:
    m = len(desc_vals)
    mid = m // 2
    if m % 2 == 1:
        return desc_vals[mid]
    return 0.5 * (desc_vals[mid - 1] + desc_vals[mid])


def analyze_spectrum(
    eigenvalues: Sequence[float],
    m: int,
    n: int,
    *,
    step: int = 0,
    config: BBPGateConfig | None = None,
    require_sorted: bool = False,
) -> BBPStepTelemetry:
    """Analyze Gram eigenvalues of an (m x n) LoRA weight delta under MP/BBP theory."""
    cfg = config if config is not None else BBPGateConfig()
    m_i = require_strict_int(m, "m")
    n_i = require_strict_int(n, "n")
    step_i = require_strict_int(step, "step")
    require_bbp(
        m_i > 0 and n_i >= m_i,
        "BBP_INVALID_SHAPE",
        f"require 0 < m <= n (got m={m_i}, n={n_i})",
    )
    require_bbp(
        len(eigenvalues) == m_i,
        "BBP_INVALID_SHAPE",
        f"eigenvalues length {len(eigenvalues)} != m={m_i}",
    )

    vals: list[float] = []
    for idx, raw in enumerate(eigenvalues):
        v = _require_finite_number(raw, f"eigenvalues[{idx}]", "BBP_INVALID_SPECTRUM")
        require_bbp(
            v >= 0.0,
            "BBP_INVALID_SPECTRUM",
            f"eigenvalues[{idx}]={v} must be non-negative",
        )
        vals.append(v)

    if require_sorted:
        for idx in range(len(vals) - 1):
            require_bbp(
                vals[idx] >= vals[idx + 1],
                "BBP_UNSORTED_SPECTRUM",
                f"eigenvalues must be sorted descending at index {idx}",
            )
    else:
        vals.sort(reverse=True)

    gamma = float(m_i) / float(n_i)
    sg = math.sqrt(gamma)
    mp_med = mp_median(gamma)
    emp_med = _sorted_median(vals)
    sigma2_hat = (emp_med / mp_med) if mp_med > 0.0 else 0.0
    lam_plus_unit = (1.0 + sg) * (1.0 + sg)
    lambda_plus_hat = sigma2_hat * lam_plus_unit
    sigma_tw = (
        sigma2_hat
        * ((1.0 + sg) ** (4.0 / 3.0))
        * (gamma ** (-1.0 / 6.0))
        * (float(n_i) ** (-2.0 / 3.0))
    )
    tau_edge = lambda_plus_hat + cfg.z_tw * sigma_tw

    total_energy = sum(vals)
    if sigma2_hat > 0.0:
        sup_eigs = [v for v in vals if v > tau_edge]
        sup_count = len(sup_eigs)
        excess_energy = sum(v - lambda_plus_hat for v in sup_eigs)
        bulk_edge_ratio = vals[0] / lambda_plus_hat if lambda_plus_hat > 0.0 else 0.0
        if vals[0] > tau_edge:
            top_snr_hat, top_overlap_hat = bbp_inverse_snr(vals[0] / sigma2_hat, gamma)
        else:
            top_snr_hat, top_overlap_hat = (0.0, 0.0)
    else:
        sup_count = 0
        excess_energy = 0.0
        bulk_edge_ratio = 0.0
        top_snr_hat, top_overlap_hat = (0.0, 0.0)

    signal_fraction = (excess_energy / total_energy) if total_energy > 0.0 else 0.0
    return BBPStepTelemetry(
        step=step_i,
        m=m_i,
        n=n_i,
        gamma=gamma,
        mp_median=mp_med,
        emp_median=emp_med,
        sigma2_hat=sigma2_hat,
        lambda_plus_hat=lambda_plus_hat,
        sigma_tw=sigma_tw,
        tau_edge=tau_edge,
        lambda_max=vals[0],
        supercritical_count=sup_count,
        signal_fraction=signal_fraction,
        bulk_edge_ratio=bulk_edge_ratio,
        top_snr_hat=top_snr_hat,
        top_overlap_hat=top_overlap_hat,
        armed=False,
        should_stop=False,
        peak_step=None,
        peak_signal_fraction=0.0,
    )


class BBPEarlyStoppingGate:
    """Stateful `G10_BBP` monitor detecting BBP bulk-noise overfitting crossover."""

    def __init__(self, config: BBPGateConfig | None = None) -> None:
        self.config = config if config is not None else BBPGateConfig()
        self.armed: bool = False
        self.stopped: bool = False
        self.arm_streak: int = 0
        self.stop_streak: int = 0
        self.stop_step: int | None = None
        self.peak_step: int | None = None
        self.peak_signal_fraction: float = 0.0
        self.peak_bulk_edge_ratio: float = 0.0
        self.sigma2_at_peak: float = 0.0
        self.history: list[BBPStepTelemetry] = []

    def update_from_eigenvalues(
        self,
        step: int,
        eigenvalues: Sequence[float],
        m: int,
        n: int,
        *,
        require_sorted: bool = False,
    ) -> BBPStepTelemetry:
        """Ingest Gram eigenvalues at `step` and update the `G10_BBP` gate state."""
        base = analyze_spectrum(
            eigenvalues,
            m,
            n,
            step=step,
            config=self.config,
            require_sorted=require_sorted,
        )
        cfg = self.config
        if not self.armed:
            is_signal_step = (
                base.supercritical_count >= 1
                and base.signal_fraction >= cfg.arm_min_signal_fraction
                and base.bulk_edge_ratio >= cfg.arm_min_bulk_edge_ratio
            )
            if is_signal_step:
                self.arm_streak += 1
                if self.arm_streak >= cfg.arm_patience:
                    self.armed = True
                    self.peak_step = base.step
                    self.peak_signal_fraction = base.signal_fraction
                    self.peak_bulk_edge_ratio = base.bulk_edge_ratio
                    self.sigma2_at_peak = base.sigma2_hat
            else:
                self.arm_streak = 0
        elif not self.stopped:
            if base.signal_fraction >= self.peak_signal_fraction:
                self.peak_step = base.step
                self.peak_signal_fraction = base.signal_fraction
                if base.bulk_edge_ratio > self.peak_bulk_edge_ratio:
                    self.peak_bulk_edge_ratio = base.bulk_edge_ratio
                self.sigma2_at_peak = base.sigma2_hat
                self.stop_streak = 0
            else:
                if base.bulk_edge_ratio > self.peak_bulk_edge_ratio:
                    self.peak_bulk_edge_ratio = base.bulk_edge_ratio
                is_bulk_inflation = (
                    base.signal_fraction <= (1.0 - cfg.stop_rel_drop) * self.peak_signal_fraction
                    and base.bulk_edge_ratio < self.peak_bulk_edge_ratio
                    and base.sigma2_hat > self.sigma2_at_peak
                )
                if is_bulk_inflation:
                    self.stop_streak += 1
                    if self.stop_streak >= cfg.stop_patience:
                        self.stopped = True
                        self.stop_step = base.step
                else:
                    self.stop_streak = 0

        rec = BBPStepTelemetry(
            step=base.step,
            m=base.m,
            n=base.n,
            gamma=base.gamma,
            mp_median=base.mp_median,
            emp_median=base.emp_median,
            sigma2_hat=base.sigma2_hat,
            lambda_plus_hat=base.lambda_plus_hat,
            sigma_tw=base.sigma_tw,
            tau_edge=base.tau_edge,
            lambda_max=base.lambda_max,
            supercritical_count=base.supercritical_count,
            signal_fraction=base.signal_fraction,
            bulk_edge_ratio=base.bulk_edge_ratio,
            top_snr_hat=base.top_snr_hat,
            top_overlap_hat=base.top_overlap_hat,
            armed=self.armed,
            should_stop=self.stopped,
            peak_step=self.peak_step,
            peak_signal_fraction=self.peak_signal_fraction,
        )
        self.history.append(rec)
        return rec

    def update_from_singular_values(
        self,
        step: int,
        singular_values: Sequence[float],
        m: int,
        n: int,
        *,
        require_sorted: bool = False,
    ) -> BBPStepTelemetry:
        """Drop-in `wc-spec` telemetry entrypoint accepting `svdvals(delta_W)`."""
        m_i = require_strict_int(m, "m")
        n_i = require_strict_int(n, "n")
        require_bbp(
            m_i > 0 and n_i >= m_i,
            "BBP_INVALID_SHAPE",
            f"require 0 < m <= n (got m={m_i}, n={n_i})",
        )
        require_bbp(
            len(singular_values) == m_i,
            "BBP_INVALID_SHAPE",
            f"singular_values length {len(singular_values)} != m={m_i}",
        )
        svs: list[float] = []
        for idx, raw in enumerate(singular_values):
            s_val = _require_finite_number(raw, f"singular_values[{idx}]", "BBP_INVALID_SPECTRUM")
            require_bbp(
                s_val >= 0.0,
                "BBP_INVALID_SPECTRUM",
                f"singular_values[{idx}]={s_val} must be non-negative",
            )
            svs.append(s_val)
        if require_sorted:
            for idx in range(len(svs) - 1):
                require_bbp(
                    svs[idx] >= svs[idx + 1],
                    "BBP_UNSORTED_SPECTRUM",
                    f"singular_values must be sorted descending at index {idx}",
                )
        inv_n = 1.0 / float(n_i)
        eigs = [(s_val * s_val) * inv_n for s_val in svs]
        return self.update_from_eigenvalues(
            step, eigs, m_i, n_i, require_sorted=require_sorted
        )

    def update_from_matrix(
        self,
        step: int,
        delta_w: Sequence[Sequence[float]],
    ) -> BBPStepTelemetry:
        """Pure-Python zero-dependency entrypoint accepting a raw 2D matrix `DeltaW`."""
        eigs, m_i, n_i = gram_eigenvalues(delta_w)
        return self.update_from_eigenvalues(step, eigs, m_i, n_i, require_sorted=True)
