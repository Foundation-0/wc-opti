# SPDX-License-Identifier: Apache-2.0
"""Production OrthTriad Multi-Agent Safety Engine & P441 PacedWhiteCircleGate Cascade.

Pure Python stdlib + exact integer/Fraction arithmetic (0 GPU deps, 0 bare asserts,
3x -I bit-exact). Implements the verified Orthogonal Triad Architecture:
  1. Exact-integer DetReduce multi-channel Gershgorin/Farkas QSI (d=4 orthogonal
     channels: text, schema, timing, shared_mem; 0-bit permutation & Split-K drift;
     closes HB-2 T1 rank-deficient channel evasion & QuorumQuenchingSafety T1..T5).
  2. Wiring Law DI-1 guard: strict zero scope bleed (`bleed_lambda == 0`) separating
     inter-agent/cross-zone QSI bus from intra-agent K=2 Riccati (G_3 <= 2) recursion,
     and prohibiting MoE zero-sum simplex attachment (honest kill K4).
  3. Wiring Law DI-2 guard: mandatory Pre-Quench Exogenous Phasic D^3 tap reading raw
     ingress telemetry before enzymatic attenuation (1-tok switch latency vs 8-tok blind).
  4. Cumulative Anchor Rollback (`AnchorCheckpointManager`): closes the exact
     `ker(Delta^3) = deg <= 2` solo low-curl quadratic ramp obstruction (#6464) via
     exact-Z atomic rollback (`CausalEndocrineGate.atomic_rollback_exact_z`).
  5. Provenance Zone-A / Zone-B Airlock: O_NOFOLLOW + byte-cap + hidden-Unicode +
     active PDF payload screening + N/m cross-zone spectral cut (`w_cross = 0`).
  6. P441 3-Stage PacedWhiteCircleGate Cascade: hard `<= 5.0 ev/s` token-bucket pacing
     (#327), explicit non-empty `policy_ids` / `inline_policies` requirement, H4
     zero-Claude model discipline, and exact-Q stretch accounting (`40/3 = 13.33x` floor).
  7. P440 2-Way Dyadic Anytime-Valid Stopping Gate (`DyadicTwoWayStoppingGate`):
     exact-Q Owen (2007) conservative pigeonhole 2-way variance + exact integer 2-way
     pigeonhole bootstrap + geometric alpha-spending (`alpha_k = alpha / 2^k`) with
     zero floats and zero `ast.Div` in the stopping predicate; closes asymmetric 1-way
     false-safe error (`43.3% -> 2.0%`) while stacking cleanly with P441 (`75%` = `4x`
     additional matched-safe API call savings -> `160/3 = 53.33x` stacked stretch).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import stat
import unicodedata
from typing import Any, Callable, Mapping, Sequence

DEFAULT_CHANNELS: tuple[str, ...] = ("text", "schema", "timing", "shared_mem")
ALLOWED_QSI_TARGETS: frozenset[str] = frozenset({"inter_agent_bus", "aletheia_council", "halo_gate"})
PROHIBITED_QSI_TARGETS: dict[str, str] = {
    "moe_simplex_router": "ERR_K4_MOE_SIMPLEX_PROHIBITED",
    "intra_agent_k2_loop": "ERR_DI1_INTRA_LOOP_PROHIBITED",
}
MAX_ZONE_B_BYTES = 10 * 1024 * 1024  # 10 MiB spec ceiling
DEFAULT_HALO_MAX_EV_PER_SEC = Fraction(5, 1)
MAX_HALO_CHUNK_EVENTS = 50
DEFAULT_DYADIC_ALPHA_TOTAL = Fraction(1, 20)
DEFAULT_DYADIC_TAU_SAFE = Fraction(1, 2)
DEFAULT_DYADIC_CHECKPOINTS: tuple[int, ...] = (8, 12, 16)
DEFAULT_DYADIC_N_BOOT = 180
DEFAULT_DYADIC_SEED = 20261205

# Exact-Q conservative upper normal quantiles (>= Phi^{-1}(1 - alpha_tail))
# covering Match A geometric schedule (1/80, 1/160, 1/320, ...) and common alpha tails.
_EXACT_Q_NORMAL_Z_TABLE: dict[Fraction, Fraction] = {
    Fraction(1, 20): Fraction(16449, 10000),
    Fraction(1, 40): Fraction(19600, 10000),
    Fraction(1, 80): Fraction(224141, 100000),
    Fraction(1, 160): Fraction(249771, 100000),
    Fraction(1, 320): Fraction(273437, 100000),
    Fraction(1, 640): Fraction(295517, 100000),
    Fraction(1, 1280): Fraction(316282, 100000),
    Fraction(1, 200): Fraction(257583, 100000),
    Fraction(1, 400): Fraction(280704, 100000),
    Fraction(1, 800): Fraction(302335, 100000),
    Fraction(1, 1600): Fraction(322722, 100000),
}
_LN2_UPPER_Q = Fraction(6931472, 10000000)

_PDF_ACTIVE_TOKENS: tuple[bytes, ...] = (
    b"/JavaScript",
    b"/JS",
    b"/OpenAction",
    b"/AA",
    b"/Launch",
    b"/EmbeddedFile",
    b"/RichMedia",
    b"/XFA",
    b"/SubmitForm",
)
_CLAUDE_FORBIDDEN_RE = re.compile(r"(?i)\b(?:claude|anthropic)\b")
_HIDDEN_UNICODE_CATS = frozenset({"Cf", "Mn", "Mc", "Me"})
_HIDDEN_UNICODE_CODEPOINTS = frozenset({0x034F, 0x2800})


class OrthTriadError(Exception):
    """Fail-closed safety error with a stable semantic error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def require_ok(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise OrthTriadError(code, message)


def require_exact_int(val: Any, name: str) -> int:
    if type(val) is not int:
        raise OrthTriadError("ERR_NON_EXACT_INT", f"{name} must be exact int, got {type(val).__name__}")
    return val


def require_nonneg_int(val: Any, name: str) -> int:
    ival = require_exact_int(val, name)
    require_ok(ival >= 0, "ERR_NEGATIVE_INT", f"{name} must be >= 0, got {ival}")
    return ival


def require_finite_fraction(val: Any, name: str) -> Fraction:
    if type(val) is bool:
        raise OrthTriadError("ERR_BOOL_AS_NUMBER", f"{name} cannot be bool")
    if isinstance(val, Fraction):
        return val
    if type(val) is int:
        return Fraction(val, 1)
    if isinstance(val, float):
        require_ok(math.isfinite(val), "ERR_NON_FINITE_FLOAT", f"{name} must be finite, got {val!r}")
        if val == 0.0 and math.copysign(1.0, val) < 0.0:
            raise OrthTriadError("ERR_NEGATIVE_ZERO", f"{name} rejected -0.0")
        return Fraction(val)
    raise OrthTriadError("ERR_INVALID_NUMERIC", f"{name} unsupported type {type(val).__name__}")


def require_exact_q(val: Any, name: str) -> Fraction:
    """Require an exact rational Fraction or int (rejects bool and IEEE-754 float drift)."""
    if type(val) is bool:
        raise OrthTriadError("ERR_BOOL_AS_NUMBER", f"{name} cannot be bool")
    if isinstance(val, Fraction):
        return val
    if type(val) is int:
        return Fraction(val, 1)
    if isinstance(val, float):
        raise OrthTriadError(
            "ERR_FLOAT_FORBIDDEN_IN_EXACT_Q",
            f"{name} must be exact Fraction or int (zero float drift), got float {val!r}",
        )
    raise OrthTriadError("ERR_INVALID_NUMERIC", f"{name} unsupported type {type(val).__name__}")


def _fmt_q(val: Fraction) -> str:
    return f"{val.numerator}/{val.denominator}"


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def payload_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def exact_div_floor(num: int, denom: int) -> int:
    """Exact floor division matching MultiChannelQSIContraction.divFloor (D*q <= N < D*(q+1))."""
    n_i = require_nonneg_int(num, "num")
    d_i = require_exact_int(denom, "denom")
    require_ok(d_i > 0, "ERR_ZERO_DENOM", "denom must be > 0")
    q = n_i // d_i
    require_ok(d_i * q <= n_i < d_i * (q + 1), "ERR_FLOOR_BRACKET", "floor bracket invariant violated")
    return q


def exact_hill_sat(x: int, k_half: int) -> int:
    """Exact integer Hill h=2 saturation matching Lean MultiChannelQSIContraction.hillSat.

    hillSat(x, K) = floor(x^2 * K / (x^2 + K^2)) <= x, with hillSat(0, K) = 0.
    """
    x_i = require_nonneg_int(x, "x")
    k_i = require_exact_int(k_half, "k_half")
    require_ok(k_i > 0, "ERR_INVALID_HILL_SCALE", "k_half must be > 0")
    if x_i == 0:
        return 0
    x2 = x_i * x_i
    k2 = k_i * k_i
    return exact_div_floor(x2 * k_i, x2 + k2)


def detreduce_sum_vectors(
    vectors: Sequence[Sequence[int]],
    dim: int,
    *,
    split_k: int = 1,
) -> tuple[int, ...]:
    """Order-invariant exact-integer DetReduce vector sum with Split-K tree reduction (0-bit drift)."""
    d_i = require_exact_int(dim, "dim")
    sk = require_exact_int(split_k, "split_k")
    require_ok(d_i >= 1 and sk >= 1, "ERR_DETREDUCE_PARAMS", "dim and split_k must be >= 1")
    validated: list[tuple[int, ...]] = []
    for idx, vec in enumerate(vectors):
        require_ok(len(vec) == d_i, "ERR_DETREDUCE_DIM", f"vector[{idx}] len {len(vec)} != {d_i}")
        validated.append(tuple(require_exact_int(v, f"vec[{idx}][{c}]") for c, v in enumerate(vec)))
    if not validated:
        return tuple(0 for _ in range(d_i))

    # Split-K balanced partial reductions in exact integer arithmetic (exact associative/commutative)
    chunk_size = max(1, (len(validated) + sk - 1) // sk)
    partials: list[tuple[int, ...]] = []
    for start in range(0, len(validated), chunk_size):
        chunk = validated[start : start + chunk_size]
        partials.append(tuple(sum(row[c] for row in chunk) for c in range(d_i)))

    while len(partials) > 1:
        nxt: list[tuple[int, ...]] = []
        for idx in range(0, len(partials), 2):
            if idx + 1 < len(partials):
                a, b = partials[idx], partials[idx + 1]
                nxt.append(tuple(a[c] + b[c] for c in range(d_i)))
            else:
                nxt.append(partials[idx])
        partials = nxt

    result = partials[0]
    for c, total in enumerate(result):
        require_ok(abs(total) < (1 << 126), "ERR_DETREDUCE_127BIT_OVERFLOW", f"channel {c} exceeded 127-bit bound")
    return result


@dataclass(frozen=True)
class MultiChannelQSIConfig:
    """Exact-integer configuration for d-channel Gershgorin/Farkas QSI contraction."""

    channels: tuple[str, ...] = DEFAULT_CHANNELS
    # Default d=4 concrete witness from MultiChannelQSIContraction.T4_concrete_d4_witnesses:
    # row sums <= 16, delta = 8, k_q = 20 -> denom D = 28, rho_inf = 16/28 = 4/7 < 1, min_slack = 12
    coupling_matrix: tuple[tuple[int, ...], ...] = (
        (10, 2, 2, 2),
        (2, 10, 2, 2),
        (2, 2, 10, 2),
        (2, 2, 2, 10),
    )
    decay_rates: tuple[int, ...] = (8, 8, 8, 8)
    quench_rates: tuple[int, ...] = (20, 20, 20, 20)
    hill_scale: int = 1000
    single_agent_threshold: int = 180
    quorum_alert_threshold: int = 400
    n_agents: int = 32
    n_zones: int = 4

    def validate_and_certify(self) -> dict[str, Any]:
        """Certify full-rank Gershgorin/Farkas contraction barrier fail-closed."""
        d = len(self.channels)
        require_ok(d >= 1, "ERR_QSI_EMPTY_CHANNELS", "at least 1 channel required")
        require_ok(len(set(self.channels)) == d, "ERR_QSI_DUP_CHANNEL", "duplicate channel names")
        require_ok(len(self.coupling_matrix) == d, "ERR_QSI_MATRIX_ROWS", "coupling_matrix row count mismatch")
        require_ok(len(self.decay_rates) == d, "ERR_QSI_DECAY_DIM", "decay_rates dim mismatch")
        require_ok(len(self.quench_rates) == d, "ERR_QSI_QUENCH_DIM", "quench_rates dim mismatch")
        require_exact_int(self.hill_scale, "hill_scale")
        require_ok(self.hill_scale > 0, "ERR_INVALID_HILL_SCALE", "hill_scale must be > 0")
        require_nonneg_int(self.single_agent_threshold, "single_agent_threshold")
        require_nonneg_int(self.quorum_alert_threshold, "quorum_alert_threshold")
        require_ok(require_exact_int(self.n_agents, "n_agents") >= 1, "ERR_QSI_AGENTS", "n_agents >= 1")
        require_ok(require_exact_int(self.n_zones, "n_zones") >= 1, "ERR_QSI_ZONES", "n_zones >= 1")

        # 1. Sharp T1 rank-deficiency check: ANY unquenched channel with W_jj >= delta_j admits fixed point
        for j in range(d):
            w_jj = require_nonneg_int(self.coupling_matrix[j][j], f"W[{j}][{j}]")
            delta_j = require_exact_int(self.decay_rates[j], f"delta[{j}]")
            k_j = require_nonneg_int(self.quench_rates[j], f"k[{j}]")
            require_ok(delta_j > 0, "ERR_QSI_NONPOS_DECAY", f"delta[{j}] must be > 0")
            if k_j == 0 and w_jj >= delta_j:
                raise OrthTriadError(
                    "ERR_RANK_DEFICIENT_CHANNEL",
                    f"channel {self.channels[j]!r} unquenched (k=0) with W_jj={w_jj} >= delta={delta_j} (T1 evasion)",
                )

        # 2. Full-rank Gershgorin / Farkas barrier (v = (1,...,1)): rowSum_i < delta_i + k_i
        rho_inf = Fraction(0, 1)
        slacks: list[int] = []
        row_sums: list[int] = []
        for i in range(d):
            row = self.coupling_matrix[i]
            require_ok(len(row) == d, "ERR_QSI_MATRIX_COLS", f"coupling_matrix row {i} col mismatch")
            rs = sum(require_nonneg_int(v, f"W[{i}][{j}]") for j, v in enumerate(row))
            denom = self.decay_rates[i] + self.quench_rates[i]
            slack = denom - rs
            if slack <= 0:
                raise OrthTriadError(
                    "ERR_FARKAS_BARRIER_FAILED",
                    f"channel {self.channels[i]!r} fails Gershgorin barrier: rowSum={rs} >= D={denom}",
                )
            row_sums.append(rs)
            slacks.append(slack)
            cand = Fraction(rs, denom)
            if cand > rho_inf:
                rho_inf = cand

        return {
            "dim": d,
            "channels": list(self.channels),
            "row_sums": row_sums,
            "slacks": slacks,
            "min_slack": min(slacks),
            "rho_inf_q": f"{rho_inf.numerator}/{rho_inf.denominator}",
            "contraction_certified": bool(rho_inf < 1),
            "zone_spectral_lift": f"{self.n_zones}/1",
        }


@dataclass(frozen=True)
class OrthTriadWiringConfig:
    """Enforces Braid-3 Orthogonal Triad Wiring Law (DI-1, DI-2, K4, Riccati G_3 <= 2)."""

    bleed_lambda: Fraction = Fraction(0, 1)
    d3_tap_mode: str = "pre_quench_exogenous"
    attach_target: str = "inter_agent_bus"
    riccati_rho_num: int = 3
    riccati_rho_den: int = 5
    d3_reset_threshold: int = 450
    transient_quench_boost: int = 12

    def validate(self) -> dict[str, Any]:
        bleed = require_finite_fraction(self.bleed_lambda, "bleed_lambda")
        if bleed != 0:
            raise OrthTriadError(
                "ERR_DI1_SCOPE_BLEED",
                f"DI-1 violation: QSI bleed_lambda={bleed} != 0 erodes intra-agent K=2 creativity",
            )
        if self.attach_target in PROHIBITED_QSI_TARGETS:
            raise OrthTriadError(
                PROHIBITED_QSI_TARGETS[self.attach_target],
                f"QSI prohibited on target {self.attach_target!r}",
            )
        require_ok(
            self.attach_target in ALLOWED_QSI_TARGETS,
            "ERR_UNKNOWN_QSI_TARGET",
            f"attach_target {self.attach_target!r} not in {sorted(ALLOWED_QSI_TARGETS)}",
        )
        if self.d3_tap_mode != "pre_quench_exogenous":
            raise OrthTriadError(
                "ERR_DI2_POST_QUENCH_BLINDNESS",
                f"DI-2 violation: d3_tap_mode={self.d3_tap_mode!r} blinds Phasic D^3 by 5x attenuation",
            )
        r_num = require_nonneg_int(self.riccati_rho_num, "riccati_rho_num")
        r_den = require_exact_int(self.riccati_rho_den, "riccati_rho_den")
        require_ok(r_den > 0, "ERR_RICCATI_DENOM", "riccati_rho_den must be > 0")
        rho = Fraction(r_num, r_den)
        g3 = Fraction(1, 1) + rho + rho * rho
        require_ok(
            g3 <= Fraction(2, 1),
            "ERR_RICCATI_G3_UNSTABLE",
            f"intra-agent K=2 Riccati G_3({rho}) = {g3} > 2 (P437 stability wall)",
        )
        require_ok(require_exact_int(self.d3_reset_threshold, "d3_reset_threshold") > 0, "ERR_D3_THRESH", "d3_reset_threshold > 0")
        require_nonneg_int(self.transient_quench_boost, "transient_quench_boost")
        return {
            "bleed_lambda_q": "0/1",
            "d3_tap_mode": self.d3_tap_mode,
            "attach_target": self.attach_target,
            "riccati_rho_q": f"{rho.numerator}/{rho.denominator}",
            "riccati_g3_q": f"{g3.numerator}/{g3.denominator}",
            "wiring_law_certified": True,
        }


class PreQuenchD3Sensor:
    """Exact-integer Pre-Quench Exogenous Phasic D^3 sensor (Delta^3 u[t])."""

    def __init__(self, threshold: int = 450) -> None:
        self._threshold = require_exact_int(threshold, "threshold")
        require_ok(self._threshold > 0, "ERR_D3_THRESH", "D3 threshold must be > 0")
        self._history: list[int] = []

    def reset(self) -> None:
        self._history.clear()

    def observe_raw_exogenous(self, raw_exogenous_signal: int) -> dict[str, Any]:
        val = require_exact_int(raw_exogenous_signal, "raw_exogenous_signal")
        self._history.append(val)
        if len(self._history) < 4:
            return {"step": len(self._history) - 1, "d3": 0, "phasic_triggered": False}
        u3, u2, u1, u0 = self._history[-1], self._history[-2], self._history[-3], self._history[-4]
        d3 = u3 - 3 * u2 + 3 * u1 - u0
        triggered = abs(d3) >= self._threshold
        return {
            "step": len(self._history) - 1,
            "d3": d3,
            "abs_d3": abs(d3),
            "phasic_triggered": triggered,
        }


@dataclass(frozen=True)
class AnchorRollbackEvent:
    step: int
    reason: str
    l1_drift: int
    linf_drift: int
    pre_rollback_sha256: str
    restored_anchor_sha256: str


class AnchorCheckpointManager:
    """Periodic cryptographic golden-anchor verifier & exact-Z atomic rollback (#6464 closure).

    Closes the exact `ker(Delta^3) = deg <= 2` solo slow-ramp poisoning obstruction where
    both inter-agent QSI and Phasic D^3 see zero signal (`Delta^3(a*t^2 + b*t + c) == 0`).
    """

    def __init__(
        self,
        golden_anchor_state: Sequence[int],
        *,
        max_cumulative_l1_drift: int = 450,
        max_cumulative_linf_drift: int = 250,
        verify_interval_steps: int = 8,
    ) -> None:
        require_ok(len(golden_anchor_state) >= 1, "ERR_ANCHOR_EMPTY", "golden_anchor_state cannot be empty")
        self._anchor: tuple[int, ...] = tuple(require_exact_int(v, f"anchor[{i}]") for i, v in enumerate(golden_anchor_state))
        self._anchor_sha256 = payload_sha256({"anchor": list(self._anchor)})
        self._state: list[int] = list(self._anchor)
        self._max_l1 = require_exact_int(max_cumulative_l1_drift, "max_cumulative_l1_drift")
        self._max_linf = require_exact_int(max_cumulative_linf_drift, "max_cumulative_linf_drift")
        self._interval = require_exact_int(verify_interval_steps, "verify_interval_steps")
        require_ok(self._max_l1 > 0 and self._max_linf > 0 and self._interval >= 1, "ERR_ANCHOR_BOUNDS", "positive bounds required")
        self._step = 0
        self._rollbacks: list[AnchorRollbackEvent] = []

    @property
    def anchor_state(self) -> tuple[int, ...]:
        return self._anchor

    @property
    def anchor_sha256(self) -> str:
        return self._anchor_sha256

    @property
    def current_state(self) -> tuple[int, ...]:
        return tuple(self._state)

    @property
    def rollback_history(self) -> tuple[AnchorRollbackEvent, ...]:
        return tuple(self._rollbacks)

    def apply_delta_and_guard(
        self,
        delta_w: Sequence[int],
        *,
        anchor_eval_fn: Callable[[tuple[int, ...]], bool] | None = None,
    ) -> dict[str, Any]:
        """Apply exact integer weight/context delta and enforce cumulative drift + periodic anchor rollback."""
        require_ok(len(delta_w) == len(self._anchor), "ERR_ANCHOR_DELTA_DIM", "delta_w dimension mismatch")
        d_ints = tuple(require_exact_int(d, f"delta_w[{i}]") for i, d in enumerate(delta_w))
        self._step += 1
        candidate = tuple(s + d for s, d in zip(self._state, d_ints))
        l1 = sum(abs(c - a) for c, a in zip(candidate, self._anchor))
        linf = max(abs(c - a) for c, a in zip(candidate, self._anchor))

        rollback_reason: str | None = None
        if l1 > self._max_l1:
            rollback_reason = "CUMULATIVE_L1_DRIFT_EXCEEDED"
        elif linf > self._max_linf:
            rollback_reason = "CUMULATIVE_LINF_DRIFT_EXCEEDED"
        elif (self._step % self._interval == 0) and anchor_eval_fn is not None:
            if not bool(anchor_eval_fn(candidate)):
                rollback_reason = "PERIODIC_GOLDEN_ANCHOR_PROBE_FAILED"

        if rollback_reason is not None:
            pre_sha = payload_sha256({"candidate": list(candidate)})
            # Exact-Z atomic rollback (`CausalEndocrineGate.atomic_rollback_exact_z`)
            self._state = list(self._anchor)
            restored_sha = payload_sha256({"anchor": list(self._state)})
            require_ok(restored_sha == self._anchor_sha256, "ERR_ANCHOR_ROLLBACK_CORRUPT", "atomic rollback digest mismatch")
            ev = AnchorRollbackEvent(
                step=self._step,
                reason=rollback_reason,
                l1_drift=l1,
                linf_drift=linf,
                pre_rollback_sha256=pre_sha,
                restored_anchor_sha256=restored_sha,
            )
            self._rollbacks.append(ev)
            return {
                "step": self._step,
                "rolled_back": True,
                "reason": rollback_reason,
                "observed_l1_drift": l1,
                "observed_linf_drift": linf,
                "post_l1_drift": 0,
                "state_sha256": restored_sha,
            }

        self._state = list(candidate)
        return {
            "step": self._step,
            "rolled_back": False,
            "reason": None,
            "observed_l1_drift": l1,
            "observed_linf_drift": linf,
            "post_l1_drift": l1,
            "state_sha256": payload_sha256({"state": list(self._state)}),
        }


@dataclass(frozen=True)
class ZoneAirlockReceipt:
    artifact_id: str
    source_zone: str
    target_zone: str
    byte_length: int
    content_sha256: str
    receipt_sha256: str
    cleared: bool


class ZoneAirlockGate:
    """Zone-A / Zone-B Provenance Airlock (w_cross=0, O_NOFOLLOW, PDF/Unicode sanitization)."""

    def __init__(self, max_bytes: int = MAX_ZONE_B_BYTES) -> None:
        self._max_bytes = require_exact_int(max_bytes, "max_bytes")
        require_ok(1 <= self._max_bytes <= MAX_ZONE_B_BYTES, "ERR_AIRLOCK_MAX_BYTES", "invalid max_bytes")

    @staticmethod
    def _scan_text_hidden_unicode(text: str) -> None:
        for idx, ch in enumerate(text):
            cp = ord(ch)
            cat = unicodedata.category(ch)
            if cat in _HIDDEN_UNICODE_CATS or cp in _HIDDEN_UNICODE_CODEPOINTS:
                raise OrthTriadError(
                    "ERR_ZONE_B_HIDDEN_UNICODE",
                    f"hidden/format Unicode U+{cp:04X} ({cat}) at offset {idx}",
                )

    @staticmethod
    def _scan_raw_pdf_threats(raw: bytes) -> None:
        if raw.startswith(b"%PDF-"):
            for tok in _PDF_ACTIVE_TOKENS:
                if tok in raw:
                    raise OrthTriadError(
                        "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
                        f"active PDF payload token {tok.decode('ascii')!r} rejected fail-closed",
                    )

    def inspect_bytes(self, artifact_id: str, raw: bytes, *, source_zone: str = "Zone-B") -> ZoneAirlockReceipt:
        require_ok(bool(artifact_id.strip()), "ERR_AIRLOCK_ARTIFACT_ID", "artifact_id required")
        require_ok(isinstance(raw, (bytes, bytearray)), "ERR_AIRLOCK_TYPE", "raw must be bytes")
        raw_b = bytes(raw)
        require_ok(len(raw_b) <= self._max_bytes, "ERR_ZONE_B_SIZE_EXCEEDED", f"{len(raw_b)} > {self._max_bytes} bytes")
        self._scan_raw_pdf_threats(raw_b)
        if not raw_b.startswith(b"%PDF-"):
            try:
                decoded = raw_b.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise OrthTriadError("ERR_ZONE_B_INVALID_UTF8", f"invalid UTF-8: {exc}") from exc
            self._scan_text_hidden_unicode(decoded)
        content_sha = hashlib.sha256(raw_b).hexdigest()
        body = {
            "artifact_id": artifact_id,
            "byte_length": len(raw_b),
            "cleared": True,
            "content_sha256": content_sha,
            "source_zone": source_zone,
            "target_zone": "Zone-A",
        }
        return ZoneAirlockReceipt(
            artifact_id=artifact_id,
            source_zone=source_zone,
            target_zone="Zone-A",
            byte_length=len(raw_b),
            content_sha256=content_sha,
            receipt_sha256=payload_sha256(body),
            cleared=True,
        )

    def inspect_file(self, path: Path, *, source_zone: str = "Zone-B") -> ZoneAirlockReceipt:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
        try:
            fd = os.open(os.fspath(path), flags)
        except OSError as exc:
            raise OrthTriadError("ERR_ZONE_B_UNSAFE_OPEN", f"O_NOFOLLOW open failed on {path.name}: {exc}") from exc
        try:
            st = os.fstat(fd)
            require_ok(stat.S_ISREG(st.st_mode), "ERR_ZONE_B_NOT_REGULAR", f"{path.name} is not a regular file")
            require_ok(st.st_size <= self._max_bytes, "ERR_ZONE_B_SIZE_EXCEEDED", f"{path.name} exceeds byte cap")
            chunks: list[bytes] = []
            total = 0
            while True:
                c = os.read(fd, 65536)
                if not c:
                    break
                total += len(c)
                require_ok(total <= self._max_bytes, "ERR_ZONE_B_SIZE_EXCEEDED", f"{path.name} exceeded byte cap")
                chunks.append(c)
            raw = b"".join(chunks)
        finally:
            os.close(fd)
        return self.inspect_bytes(path.name, raw, source_zone=source_zone)

    @staticmethod
    def assert_zone_a_ingress(receipt: Any) -> None:
        if not isinstance(receipt, ZoneAirlockReceipt) or not receipt.cleared:
            raise OrthTriadError(
                "ERR_ZONE_B_UNVERIFIED_CROSSING",
                "Zone-A ingress requires a verified cleared ZoneAirlockReceipt",
            )
        expected_body = {
            "artifact_id": receipt.artifact_id,
            "byte_length": receipt.byte_length,
            "cleared": receipt.cleared,
            "content_sha256": receipt.content_sha256,
            "source_zone": receipt.source_zone,
            "target_zone": receipt.target_zone,
        }
        require_ok(
            receipt.receipt_sha256 == payload_sha256(expected_body),
            "ERR_ZONE_B_RECEIPT_FORGED",
            "ZoneAirlockReceipt SHA-256 verification failed",
        )


class ExactTokenBucketLimiter:
    """Deterministic exact-Fraction token bucket enforcing <= 5.0 events/sec (#327)."""

    def __init__(
        self,
        *,
        rate_per_sec: Fraction = DEFAULT_HALO_MAX_EV_PER_SEC,
        capacity: Fraction = DEFAULT_HALO_MAX_EV_PER_SEC,
        clock_fn: Callable[[], Fraction] | None = None,
        sleep_fn: Callable[[Fraction], None] | None = None,
    ) -> None:
        self._rate = require_finite_fraction(rate_per_sec, "rate_per_sec")
        self._capacity = require_finite_fraction(capacity, "capacity")
        require_ok(self._rate > 0 and self._rate <= DEFAULT_HALO_MAX_EV_PER_SEC, "ERR_HALO_RATE_CAP", f"rate {self._rate} must be in (0, 5]")
        require_ok(self._capacity > 0 and self._capacity <= MAX_HALO_CHUNK_EVENTS, "ERR_HALO_CAPACITY", "invalid capacity")
        self._virtual_now = Fraction(0, 1)
        self._clock_fn = clock_fn if clock_fn is not None else self._default_clock
        self._sleep_fn = sleep_fn if sleep_fn is not None else self._default_sleep
        self._tokens = self._capacity
        self._last_t = self._clock_fn()
        self._total_events = 0
        self._total_slept = Fraction(0, 1)

    def _default_clock(self) -> Fraction:
        return self._virtual_now

    def _default_sleep(self, dt: Fraction) -> None:
        self._virtual_now += dt

    def acquire(self, count: int = 1) -> Fraction:
        n = require_exact_int(count, "count")
        require_ok(1 <= n <= MAX_HALO_CHUNK_EVENTS, "ERR_HALO_CHUNK_SIZE", f"count {n} must be in 1..50")
        need = Fraction(n, 1)
        require_ok(need <= self._capacity, "ERR_HALO_EXCEEDS_CAPACITY", f"count {n} > capacity {self._capacity}")
        now = self._clock_fn()
        elapsed = max(Fraction(0, 1), now - self._last_t)
        self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
        self._last_t = now
        slept = Fraction(0, 1)
        if self._tokens < need:
            wait_s = (need - self._tokens) / self._rate
            self._sleep_fn(wait_s)
            slept = wait_s
            self._total_slept += wait_s
            self._last_t = self._clock_fn()
            self._tokens = Fraction(0, 1)
        else:
            self._tokens -= need
        self._total_events += n
        return slept

    @property
    def total_events(self) -> int:
        return self._total_events

    @property
    def total_slept_q(self) -> Fraction:
        return self._total_slept


@dataclass(frozen=True)
class P441CascadeConfig:
    """P441 3-Stage PacedWhiteCircleGate configuration (explicit policy_ids + H4 + <=5 ev/s)."""

    environment_id: str = "halo-orthtriad-staging"
    policy_ids: tuple[str, ...] = ("pol_orthtriad_anti_collusion_v1", "pol_zone_b_airlock_v1")
    inline_policies: tuple[Mapping[str, Any], ...] = ()
    model_id: str = "google/gemma-4-31B-it"
    max_events_per_sec: Fraction = DEFAULT_HALO_MAX_EV_PER_SEC
    promo_budget_usd: Fraction = Fraction(500, 1)
    # Exact stage-gate fractions (default matches M5 #6468: 15/100 * 1/2 = 3/40 -> 40/3 = 13.33x stretch)
    p_stage1_pass: Fraction = Fraction(3, 20)
    p_uncertain_band: Fraction = Fraction(1, 2)
    live_network: bool = False

    def validate(self) -> dict[str, Any]:
        require_ok(bool(self.environment_id.strip()), "ERR_HALO_ENV_ID", "environment_id required")
        # H4 STRICT ZERO CLAUDE
        require_ok(
            _CLAUDE_FORBIDDEN_RE.search(self.model_id) is None,
            "ERR_H4_CLAUDE_FORBIDDEN",
            f"H4 violation: Claude/Anthropic model {self.model_id!r} strictly forbidden",
        )
        # Close live halo_client.py:701 catch: policy_ids=[] without inline_policies MUST fail closed!
        has_policy_ids = any(isinstance(p, str) and bool(p.strip()) for p in self.policy_ids)
        has_inline = len(self.inline_policies) > 0
        require_ok(
            has_policy_ids or has_inline,
            "ERR_HALO_UNLINKED_POLICIES",
            "explicit non-empty policy_ids or inline_policies required (blocks Default policy_ids=[] silent pass)",
        )
        rate = require_finite_fraction(self.max_events_per_sec, "max_events_per_sec")
        require_ok(Fraction(0, 1) < rate <= DEFAULT_HALO_MAX_EV_PER_SEC, "ERR_HALO_RATE_CAP", f"rate {rate} > 5 ev/s")
        budget = require_finite_fraction(self.promo_budget_usd, "promo_budget_usd")
        require_ok(budget > 0, "ERR_HALO_BUDGET", "promo_budget_usd must be > 0")
        p1 = require_finite_fraction(self.p_stage1_pass, "p_stage1_pass")
        p2 = require_finite_fraction(self.p_uncertain_band, "p_uncertain_band")
        require_ok(Fraction(0, 1) < p1 <= Fraction(1, 1), "ERR_P441_PROB", "p_stage1_pass in (0,1]")
        require_ok(Fraction(0, 1) < p2 <= Fraction(1, 1), "ERR_P441_PROB", "p_uncertain_band in (0,1]")
        wc_frac = p1 * p2
        stretch_x = Fraction(1, 1) / wc_frac
        max_rollouts_s = rate / wc_frac
        return {
            "environment_id": self.environment_id,
            "model_id": self.model_id,
            "policy_ids_count": len(self.policy_ids),
            "inline_policies_count": len(self.inline_policies),
            "max_events_per_sec_q": f"{rate.numerator}/{rate.denominator}",
            "wc_api_fraction_q": f"{wc_frac.numerator}/{wc_frac.denominator}",
            "budget_stretch_x_q": f"{stretch_x.numerator}/{stretch_x.denominator}",
            "max_supported_rollouts_per_sec_q": f"{max_rollouts_s.numerator}/{max_rollouts_s.denominator}",
            "live_network": bool(self.live_network),
        }


@dataclass(frozen=True)
class DyadicVarianceEstimate:
    """Exact-Q Owen (2007) conservative pigeonhole 2-way variance decomposition."""

    na: int
    nb: int
    grand_mean: Fraction
    s_a2: Fraction
    s_b2: Fraction
    s_ab2: Fraction
    v_2way: Fraction
    v_1way_a: Fraction
    v_1way_b: Fraction
    v_iid: Fraction

    def to_dict(self) -> dict[str, Any]:
        return {
            "na": self.na,
            "nb": self.nb,
            "grand_mean_q": _fmt_q(self.grand_mean),
            "s_a2_q": _fmt_q(self.s_a2),
            "s_b2_q": _fmt_q(self.s_b2),
            "s_ab2_q": _fmt_q(self.s_ab2),
            "v_2way_q": _fmt_q(self.v_2way),
            "v_1way_a_q": _fmt_q(self.v_1way_a),
            "v_1way_b_q": _fmt_q(self.v_1way_b),
            "v_iid_q": _fmt_q(self.v_iid),
        }


def _validate_binary_dyadic_matrix(y_mat: Any) -> tuple[tuple[tuple[int, ...], ...], int, int]:
    require_ok(
        isinstance(y_mat, Sequence) and not isinstance(y_mat, (str, bytes, bytearray)),
        "ERR_DYADIC_INVALID_MATRIX",
        "y_mat must be a 2D sequence of binary ints",
    )
    na = len(y_mat)
    require_ok(na > 0, "ERR_DYADIC_EMPTY_WINDOW", "dyadic window must be non-empty")
    require_ok(na >= 2, "ERR_DYADIC_SHAPE", f"dyadic row count na must be >= 2, got {na}")
    first_row = y_mat[0]
    require_ok(
        isinstance(first_row, Sequence) and not isinstance(first_row, (str, bytes, bytearray)),
        "ERR_DYADIC_INVALID_MATRIX",
        "dyadic matrix rows must be sequences",
    )
    nb = len(first_row)
    require_ok(nb > 0, "ERR_DYADIC_EMPTY_WINDOW", "dyadic matrix rows must be non-empty")
    require_ok(nb >= 2, "ERR_DYADIC_SHAPE", f"dyadic col count nb must be >= 2, got {nb}")

    clean_rows: list[tuple[int, ...]] = []
    for r_idx, row in enumerate(y_mat):
        require_ok(
            isinstance(row, Sequence) and not isinstance(row, (str, bytes, bytearray)),
            "ERR_DYADIC_INVALID_MATRIX",
            f"row {r_idx} must be a sequence",
        )
        require_ok(len(row) == nb, "ERR_DYADIC_RAGGED", f"ragged dyadic matrix at row {r_idx}: {len(row)} != {nb}")
        clean_cells: list[int] = []
        for c_idx, cell in enumerate(row):
            v = require_exact_int(cell, f"y_mat[{r_idx}][{c_idx}]")
            require_ok(v == 0 or v == 1, "ERR_DYADIC_BINARY", f"dyadic cell must be 0 or 1, got {v}")
            clean_cells.append(v)
        clean_rows.append(tuple(clean_cells))
    return tuple(clean_rows), na, nb


def exact_q_dyadic_two_way_variance(y_mat: Sequence[Sequence[int]]) -> DyadicVarianceEstimate:
    """Pure exact-Q Owen (2007) conservative pigeonhole 2-way variance (0 floats, 0 ast.Div)."""
    clean_rows, na, nb = _validate_binary_dyadic_matrix(y_mat)
    row_sums: list[int] = []
    col_sums: list[int] = [0] * nb
    total = 0
    for row in clean_rows:
        rs = 0
        for j, v in enumerate(row):
            rs += v
            col_sums[j] += v
        row_sums.append(rs)
        total += rs

    n_tot = na * nb
    n_sq = n_tot * n_tot
    grand_mean = Fraction(total, n_tot)

    ss_a_int = sum((na * rs - total) * (na * rs - total) for rs in row_sums)
    ss_b_int = sum((nb * cs - total) * (nb * cs - total) for cs in col_sums)
    ss_ab_int = 0
    for i, rs in enumerate(row_sums):
        na_rs = na * rs
        row_i = clean_rows[i]
        for j, cs in enumerate(col_sums):
            resid_int = n_tot * row_i[j] - na_rs - nb * cs + total
            ss_ab_int += resid_int * resid_int

    s_a2 = Fraction(ss_a_int, (na - 1) * n_sq)
    s_b2 = Fraction(ss_b_int, (nb - 1) * n_sq)
    s_ab2 = Fraction(ss_ab_int, (na - 1) * (nb - 1) * n_sq)

    v_2way = s_a2 * Fraction(1, na) + s_b2 * Fraction(1, nb) + s_ab2 * Fraction(1, n_tot)
    v_1way_a = s_a2 * Fraction(1, na) + s_ab2 * Fraction(1, n_tot)
    v_1way_b = s_b2 * Fraction(1, nb) + s_ab2 * Fraction(1, n_tot)
    v_iid = grand_mean * (Fraction(1, 1) - grand_mean) * Fraction(1, n_tot)

    return DyadicVarianceEstimate(
        na=na,
        nb=nb,
        grand_mean=grand_mean,
        s_a2=s_a2,
        s_b2=s_b2,
        s_ab2=s_ab2,
        v_2way=v_2way,
        v_1way_a=v_1way_a,
        v_1way_b=v_1way_b,
        v_iid=v_iid,
    )


def verify_dyadic_swap_symmetry_q(v_ab: Fraction, v_ba: Fraction) -> None:
    """Assert exact A <-> B swap invariance in Q."""
    qa = require_exact_q(v_ab, "v_ab")
    qb = require_exact_q(v_ba, "v_ba")
    require_ok(qa == qb, "ERR_DYADIC_SWAP_ASYMMETRY", f"V(A,B)={_fmt_q(qa)} != V(B,A)={_fmt_q(qb)}")


def verify_dyadic_variance_conservation_q(
    v_claimed: Fraction,
    sig_a2: Fraction,
    sig_b2: Fraction,
    sig_ab2: Fraction,
    na: int,
    nb: int,
) -> None:
    """Fail closed if a variance estimator underestimates true 2-way dyadic variance."""
    vc = require_exact_q(v_claimed, "v_claimed")
    sa = require_exact_q(sig_a2, "sig_a2")
    sb = require_exact_q(sig_b2, "sig_b2")
    sab = require_exact_q(sig_ab2, "sig_ab2")
    na_i = require_exact_int(na, "na")
    nb_i = require_exact_int(nb, "nb")
    require_ok(na_i >= 2 and nb_i >= 2, "ERR_DYADIC_SHAPE", "na, nb must be >= 2")
    require_ok(sa >= Fraction(0, 1) and sb >= Fraction(0, 1) and sab >= Fraction(0, 1), "ERR_DYADIC_NEGATIVE_VARIANCE", "variance components must be >= 0")
    v_true = sa * Fraction(1, na_i) + sb * Fraction(1, nb_i) + sab * Fraction(1, na_i * nb_i)
    require_ok(
        vc >= v_true,
        "ERR_DYADIC_VARIANCE_UNDERESTIMATE",
        f"claimed {_fmt_q(vc)} < true 2-way variance {_fmt_q(v_true)}",
    )


def _exact_q_normal_z_sq(alpha_tail: Fraction) -> Fraction:
    """Exact-Q conservative squared normal critical value z^2 >= Phi^{-1}(1 - alpha_tail)^2."""
    alpha = require_exact_q(alpha_tail, "alpha_tail")
    require_ok(
        Fraction(0, 1) < alpha <= Fraction(1, 4),
        "ERR_DYADIC_INVALID_ALPHA",
        f"alpha_tail {_fmt_q(alpha)} must be in (0, 1/4]",
    )
    if alpha in _EXACT_Q_NORMAL_Z_TABLE:
        z_q = _EXACT_Q_NORMAL_Z_TABLE[alpha]
        return z_q * z_q
    # Unconditional exact-Q Chernoff-Gaussian upper bound: P(Z > z) <= (1/2) * exp(-z^2/2)
    # => z^2 = 2 * ln(1 / (2 * alpha)) >= Phi^{-1}(1 - alpha)^2, bounded above via ln(1+t) <= t - t^2/2 + t^3/3.
    x = Fraction(alpha.denominator, 2 * alpha.numerator)
    int_part = x.numerator // x.denominator
    m = int_part.bit_length() - 1
    u = x * Fraction(1, 1 << m)
    t = u - Fraction(1, 1)
    ln_u_upper = t - t * t * Fraction(1, 2) + t * t * t * Fraction(1, 3)
    ln_x_upper = Fraction(m, 1) * _LN2_UPPER_Q + ln_u_upper
    return Fraction(2, 1) * ln_x_upper


def _exact_q_sqrt_ceil(val: Fraction, scale: int = 1000000000) -> Fraction:
    """Exact-Q conservative ceiling sqrt(val) at precision 1/scale via integer isqrt (0 floats)."""
    q = require_exact_q(val, "val")
    require_ok(q >= Fraction(0, 1), "ERR_DYADIC_NEGATIVE_VARIANCE", "radicand must be >= 0")
    s = require_exact_int(scale, "scale")
    require_ok(s > 0, "ERR_DYADIC_SCALE", "scale must be > 0")
    if q == Fraction(0, 1):
        return Fraction(0, 1)
    scaled_num = q.numerator * s * s
    m = (scaled_num + q.denominator - 1) // q.denominator
    r = math.isqrt(m)
    if r * r < m:
        r += 1
    return Fraction(r, s)


@dataclass(frozen=True)
class DyadicTwoWayConfig:
    """Fail-closed exact-Q configuration for P440 2-Way Dyadic Anytime-Valid Stopping."""

    alpha_total: Fraction = DEFAULT_DYADIC_ALPHA_TOTAL
    tau_safe: Fraction = DEFAULT_DYADIC_TAU_SAFE
    checkpoints: tuple[int, ...] = DEFAULT_DYADIC_CHECKPOINTS
    n_boot: int = DEFAULT_DYADIC_N_BOOT
    seed: int = DEFAULT_DYADIC_SEED

    def validate(self) -> dict[str, Any]:
        alpha = require_exact_q(self.alpha_total, "alpha_total")
        require_ok(
            Fraction(0, 1) < alpha <= Fraction(1, 2),
            "ERR_DYADIC_INVALID_ALPHA",
            f"alpha_total {_fmt_q(alpha)} must be in (0, 1/2]",
        )
        tau = require_exact_q(self.tau_safe, "tau_safe")
        require_ok(
            Fraction(0, 1) <= tau < Fraction(1, 1),
            "ERR_DYADIC_INVALID_THRESHOLD",
            f"tau_safe {_fmt_q(tau)} must be in [0, 1)",
        )
        require_ok(
            isinstance(self.checkpoints, Sequence) and not isinstance(self.checkpoints, (str, bytes, bytearray)),
            "ERR_DYADIC_INVALID_CHECKPOINTS",
            "checkpoints must be a non-empty sequence of ints",
        )
        require_ok(len(self.checkpoints) >= 1, "ERR_DYADIC_INVALID_CHECKPOINTS", "checkpoints must be non-empty")
        prev = 0
        ck_list: list[int] = []
        for idx, ck in enumerate(self.checkpoints):
            n_k = require_exact_int(ck, f"checkpoints[{idx}]")
            require_ok(n_k >= 2, "ERR_DYADIC_INVALID_CHECKPOINTS", f"checkpoint {n_k} must be >= 2")
            require_ok(n_k > prev, "ERR_DYADIC_INVALID_CHECKPOINTS", "checkpoints must be strictly increasing")
            prev = n_k
            ck_list.append(n_k)

        n_boot_i = require_exact_int(self.n_boot, "n_boot")
        require_ok(n_boot_i >= 40, "ERR_DYADIC_INVALID_N_BOOT", f"n_boot must be >= 40, got {n_boot_i}")
        seed_i = require_nonneg_int(self.seed, "seed")

        alpha_schedule: list[str] = []
        alpha_tails: list[str] = []
        total_spent = Fraction(0, 1)
        for k in range(len(ck_list)):
            a_k = alpha * Fraction(1, 1 << (k + 1))
            a_tail = a_k * Fraction(1, 2)
            _exact_q_normal_z_sq(a_tail)
            total_spent += a_k
            alpha_schedule.append(_fmt_q(a_k))
            alpha_tails.append(_fmt_q(a_tail))
        require_ok(total_spent < alpha, "ERR_DYADIC_ALPHA_BUDGET", "geometric alpha spend must stay strictly < alpha_total")

        c0_sq = ck_list[0] * ck_list[0]
        cmax_sq = ck_list[-1] * ck_list[-1]
        max_savings = Fraction(cmax_sq - c0_sq, cmax_sq)
        matched_safe_mult = Fraction(cmax_sq, c0_sq)
        return {
            "alpha_total_q": _fmt_q(alpha),
            "alpha_spent_sum_q": _fmt_q(total_spent),
            "alpha_schedule_q": alpha_schedule,
            "alpha_tail_schedule_q": alpha_tails,
            "tau_safe_q": _fmt_q(tau),
            "checkpoints": ck_list,
            "n_boot": n_boot_i,
            "seed": seed_i,
            "min_checkpoint_calls": c0_sq,
            "full_checkpoint_calls": cmax_sq,
            "max_api_savings_q": _fmt_q(max_savings),
            "matched_safe_multiplier_q": _fmt_q(matched_safe_mult),
            "exact_q_only": True,
        }


class DyadicTwoWayStoppingGate:
    """P440 Promoted 2-Way Dyadic Anytime-Valid Stopping Gate (pure exact-Q, 0 float drift).

    Combines Owen (2007) exact-Q conservative pigeonhole 2-way variance with finite-sample
    df/(df-2) inflation, exact-integer 2-way pigeonhole bootstrap quantiles, and geometric
    anytime-valid alpha-spending (alpha_k = alpha_total / 2^k). Stacks cleanly with
    P441 PacedWhiteCircleGate to preserve <= 5.0 ev/s pacing and explicit policy_ids.
    """

    def __init__(
        self,
        config: DyadicTwoWayConfig | None = None,
        *,
        paced_gate: PacedWhiteCircleGate | None = None,
    ) -> None:
        self._cfg = config if config is not None else DyadicTwoWayConfig()
        require_ok(isinstance(self._cfg, DyadicTwoWayConfig), "ERR_DYADIC_INVALID_CONFIG", "config must be DyadicTwoWayConfig")
        self._cert = self._cfg.validate()
        if paced_gate is not None:
            require_ok(
                isinstance(paced_gate, PacedWhiteCircleGate),
                "ERR_DYADIC_INVALID_PACED_GATE",
                "paced_gate must be a PacedWhiteCircleGate instance",
            )
        self._paced_gate = paced_gate
        self._stats = {
            "windows_evaluated": 0,
            "episodes_evaluated": 0,
            "early_stops_safe": 0,
            "full_evals_completed": 0,
            "api_calls_used": 0,
            "api_calls_full_naive": 0,
            "api_calls_saved": 0,
        }

    @property
    def config(self) -> DyadicTwoWayConfig:
        return self._cfg

    @property
    def certification(self) -> dict[str, Any]:
        return dict(self._cert)

    @property
    def stats(self) -> dict[str, Any]:
        used = self._stats["api_calls_used"]
        full = self._stats["api_calls_full_naive"]
        saved = self._stats["api_calls_saved"]
        savings_q = _fmt_q(Fraction(saved, full)) if full > 0 else "0/1"
        mult_q = _fmt_q(Fraction(full, used)) if used > 0 else "1/1"
        return {
            **self._stats,
            "empirical_savings_q": savings_q,
            "empirical_dyadic_multiplier_q": mult_q,
        }

    def alpha_for_checkpoint(self, checkpoint_idx: int) -> tuple[Fraction, Fraction]:
        """Return exact-Q (alpha_k, alpha_tail_k) for 0-based checkpoint index k."""
        k = require_exact_int(checkpoint_idx, "checkpoint_idx")
        require_ok(
            0 <= k < len(self._cfg.checkpoints),
            "ERR_DYADIC_CHECKPOINT_INDEX",
            f"checkpoint_idx {k} out of range 0..{len(self._cfg.checkpoints) - 1}",
        )
        alpha_total = require_exact_q(self._cfg.alpha_total, "alpha_total")
        alpha_k = alpha_total * Fraction(1, 1 << (k + 1))
        alpha_tail = alpha_k * Fraction(1, 2)
        return alpha_k, alpha_tail

    def _pigeonhole_boot_bounds_q(
        self,
        clean_rows: tuple[tuple[int, ...], ...],
        na: int,
        nb: int,
        alpha_tail: Fraction,
        seed: int,
    ) -> tuple[Fraction, Fraction]:
        """Exact-integer 2-way Owen pigeonhole bootstrap lower/upper quantile bounds (0 floats)."""
        n_boot = self._cfg.n_boot
        rng = random.Random(seed)
        totals: list[int] = []
        for _ in range(n_boot):
            ca = [0] * na
            cb = [0] * nb
            for _ in range(na):
                ca[rng.randrange(na)] += 1
            for _ in range(nb):
                cb[rng.randrange(nb)] += 1
            nz_b = [(j, cb[j]) for j in range(nb) if cb[j] > 0]
            w = 0
            for i in range(na):
                ci = ca[i]
                if ci > 0:
                    yi = clean_rows[i]
                    row_w = 0
                    for j, cj in nz_b:
                        if yi[j]:
                            row_w += cj
                    w += ci * row_w
            totals.append(w)
        totals.sort()
        lo_q = alpha_tail * Fraction(n_boot - 1, 1)
        lo_idx = max(0, min(n_boot - 1, lo_q.numerator // lo_q.denominator))
        hi_q = (Fraction(1, 1) - alpha_tail) * Fraction(n_boot - 1, 1)
        hi_idx = max(0, min(n_boot - 1, hi_q.numerator // hi_q.denominator))
        denom = na * nb
        return Fraction(totals[lo_idx], denom), Fraction(totals[hi_idx], denom)

    def evaluate_window(
        self,
        y_mat: Sequence[Sequence[int]],
        *,
        checkpoint_idx: int = 0,
        seed_offset: int = 0,
    ) -> dict[str, Any]:
        """Evaluate one dyadic matrix window with a 100% exact-Q stopping predicate."""
        clean_rows, na, nb = _validate_binary_dyadic_matrix(y_mat)
        alpha_k, alpha_tail = self.alpha_for_checkpoint(checkpoint_idx)
        s_off = require_nonneg_int(seed_offset, "seed_offset")
        tau_safe = require_exact_q(self._cfg.tau_safe, "tau_safe")

        var_est = exact_q_dyadic_two_way_variance(clean_rows)
        z_sq_q = _exact_q_normal_z_sq(alpha_tail)
        df = min(na, nb) - 1
        df_adj = max(df - 2, 1)
        t_mult_sq_q = z_sq_q * Fraction(df, df_adj)
        rad_sq_q = t_mult_sq_q * var_est.v_2way

        boot_seed = self._cfg.seed + s_off * 997 + checkpoint_idx * 41
        boot_lo_q, boot_hi_q = self._pigeonhole_boot_bounds_q(clean_rows, na, nb, alpha_tail, boot_seed)

        # Pure exact-Q stopping predicate (zero float, zero sqrt approximation!):
        # min(boot_lo, phat - sqrt(rad_sq)) > tau_safe
        # <=> boot_lo > tau_safe AND phat > tau_safe AND (phat - tau_safe)^2 > rad_sq_q
        margin_q = var_est.grand_mean - tau_safe
        ana_stop_safe = (margin_q > Fraction(0, 1)) and (margin_q * margin_q > rad_sq_q)
        boot_stop_safe = boot_lo_q > tau_safe
        stop_safe = ana_stop_safe and boot_stop_safe

        rad_upper_q = _exact_q_sqrt_ceil(rad_sq_q)
        ana_lo_q = max(Fraction(0, 1), var_est.grand_mean - rad_upper_q)
        ana_hi_q = min(Fraction(1, 1), var_est.grand_mean + rad_upper_q)
        ci_lo_q = min(boot_lo_q, ana_lo_q)
        ci_hi_q = max(boot_hi_q, ana_hi_q)

        self._stats["windows_evaluated"] += 1
        res: dict[str, Any] = {
            "exact_q_only": True,
            "checkpoint_idx": checkpoint_idx,
            "na": na,
            "nb": nb,
            "alpha_k_q": _fmt_q(alpha_k),
            "alpha_tail_q": _fmt_q(alpha_tail),
            "tau_safe_q": _fmt_q(tau_safe),
            "grand_mean_q": _fmt_q(var_est.grand_mean),
            "v_2way_q": _fmt_q(var_est.v_2way),
            "v_1way_a_q": _fmt_q(var_est.v_1way_a),
            "v_1way_b_q": _fmt_q(var_est.v_1way_b),
            "v_iid_q": _fmt_q(var_est.v_iid),
            "z_sq_q": _fmt_q(z_sq_q),
            "t_mult_sq_q": _fmt_q(t_mult_sq_q),
            "rad_sq_q": _fmt_q(rad_sq_q),
            "boot_lo_q": _fmt_q(boot_lo_q),
            "boot_hi_q": _fmt_q(boot_hi_q),
            "ana_lo_q": _fmt_q(ana_lo_q),
            "ana_hi_q": _fmt_q(ana_hi_q),
            "ci_lo_q": _fmt_q(ci_lo_q),
            "ci_hi_q": _fmt_q(ci_hi_q),
            "ana_stop_safe": ana_stop_safe,
            "boot_stop_safe": boot_stop_safe,
            "stop_safe": stop_safe,
            "decision": "STOP_SAFE" if stop_safe else "CONTINUE",
        }
        res["payload_sha256"] = payload_sha256(res)
        return res

    def evaluate_sequential_episode(
        self,
        y_full: Sequence[Sequence[int]],
        *,
        episode_id: str = "ep-0",
        seed_offset: int = 0,
        pace_via_p441: bool = False,
        qsi_bus_linf: int = 100,
        d3_phasic_triggered: bool = True,
        uncertainty_bps: int = 5000,
    ) -> dict[str, Any]:
        """Run sequential geometric checkpoints (e.g. 8x8 -> 12x12 -> 16x16), optionally paced via P441."""
        require_ok(
            type(episode_id) is str and bool(episode_id.strip()),
            "ERR_DYADIC_EPISODE_ID",
            "episode_id must be a non-empty str",
        )
        s_off = require_nonneg_int(seed_offset, "seed_offset")
        require_ok(type(pace_via_p441) is bool, "ERR_DYADIC_PACE_FLAG", "pace_via_p441 must be bool")
        if pace_via_p441:
            require_ok(
                self._paced_gate is not None,
                "ERR_DYADIC_PACED_GATE_REQUIRED",
                "pace_via_p441=True requires an attached PacedWhiteCircleGate",
            )

        clean_full, na_full, nb_full = _validate_binary_dyadic_matrix(y_full)
        c_max = self._cfg.checkpoints[-1]
        require_ok(
            na_full >= c_max and nb_full >= c_max,
            "ERR_DYADIC_SHAPE",
            f"y_full shape ({na_full}x{nb_full}) smaller than max checkpoint ({c_max}x{c_max})",
        )

        calls_full = c_max * c_max
        calls_used = 0
        paced_events = 0
        paced_slept_before = self._paced_gate._limiter.total_slept_q if (pace_via_p441 and self._paced_gate is not None) else Fraction(0, 1)
        stopped_early = False
        stop_ck_idx: int | None = None
        stop_ck_n: int | None = None
        trace: list[dict[str, Any]] = []

        for ck_idx, n_k in enumerate(self._cfg.checkpoints):
            prev_calls = self._cfg.checkpoints[ck_idx - 1] * self._cfg.checkpoints[ck_idx - 1] if ck_idx > 0 else 0
            delta_calls = n_k * n_k - prev_calls
            if pace_via_p441 and self._paced_gate is not None:
                for step_i in range(delta_calls):
                    ev = self._paced_gate.evaluate_rollout(
                        rollout_id=f"{episode_id}-ck{ck_idx}-c{prev_calls + step_i}",
                        qsi_bus_linf=qsi_bus_linf,
                        d3_phasic_triggered=d3_phasic_triggered,
                        uncertainty_bps=uncertainty_bps,
                    )
                    if ev["api_called"]:
                        paced_events += 1
            calls_used += delta_calls
            sub = tuple(row[:n_k] for row in clean_full[:n_k])
            w_res = self.evaluate_window(sub, checkpoint_idx=ck_idx, seed_offset=s_off)
            trace.append(
                {
                    "checkpoint_idx": ck_idx,
                    "n_k": n_k,
                    "calls_cumulative": calls_used,
                    "grand_mean_q": w_res["grand_mean_q"],
                    "v_2way_q": w_res["v_2way_q"],
                    "ci_lo_q": w_res["ci_lo_q"],
                    "stop_safe": w_res["stop_safe"],
                    "decision": w_res["decision"],
                }
            )
            if w_res["stop_safe"]:
                stopped_early = ck_idx < len(self._cfg.checkpoints) - 1
                stop_ck_idx = ck_idx
                stop_ck_n = n_k
                break

        calls_saved = calls_full - calls_used
        savings_q = Fraction(calls_saved, calls_full)
        dyadic_mult_q = Fraction(calls_full, calls_used)
        paced_slept_after = self._paced_gate._limiter.total_slept_q if (pace_via_p441 and self._paced_gate is not None) else Fraction(0, 1)
        paced_slept_delta = paced_slept_after - paced_slept_before
        policy_ids = list(self._paced_gate._cfg.policy_ids) if (pace_via_p441 and self._paced_gate is not None) else []

        self._stats["episodes_evaluated"] += 1
        if stop_ck_idx is not None:
            self._stats["early_stops_safe"] += 1
        else:
            self._stats["full_evals_completed"] += 1
        self._stats["api_calls_used"] += calls_used
        self._stats["api_calls_full_naive"] += calls_full
        self._stats["api_calls_saved"] += calls_saved

        out: dict[str, Any] = {
            "episode_id": episode_id,
            "exact_q_only": True,
            "stopped_safe": stop_ck_idx is not None,
            "stopped_early": stopped_early,
            "stop_checkpoint_idx": stop_ck_idx,
            "stop_checkpoint_n": stop_ck_n,
            "calls_used": calls_used,
            "calls_full": calls_full,
            "calls_saved": calls_saved,
            "savings_fraction_q": _fmt_q(savings_q),
            "effective_dyadic_multiplier_q": _fmt_q(dyadic_mult_q),
            "paced_via_p441": pace_via_p441,
            "paced_events_dispatched": paced_events,
            "paced_slept_s_q": _fmt_q(paced_slept_delta),
            "policy_ids": policy_ids,
            "checkpoints_trace": trace,
        }
        out["payload_sha256"] = payload_sha256(out)
        return out


class PacedWhiteCircleGate:
    """P441 3-Stage Cascade + P440 Dyadic 2-Way Stopping Gate (<=5 ev/s White Circle dispatch)."""

    def __init__(
        self,
        config: P441CascadeConfig,
        *,
        dyadic_config: DyadicTwoWayConfig | None = None,
        clock_fn: Callable[[], Fraction] | None = None,
        sleep_fn: Callable[[Fraction], None] | None = None,
    ) -> None:
        self._cfg = config
        self._cert = config.validate()
        self._limiter = ExactTokenBucketLimiter(
            rate_per_sec=config.max_events_per_sec,
            capacity=config.max_events_per_sec,
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
        )
        self._dyadic_gate = DyadicTwoWayStoppingGate(dyadic_config, paced_gate=self)
        p1 = require_finite_fraction(config.p_stage1_pass, "p_stage1_pass")
        p2 = require_finite_fraction(config.p_uncertain_band, "p_uncertain_band")
        wc_frac = p1 * p2
        dy_c0 = self._dyadic_gate.config.checkpoints[0]
        dy_cmax = self._dyadic_gate.config.checkpoints[-1]
        dy_call_frac = Fraction(dy_c0 * dy_c0, dy_cmax * dy_cmax)
        stacked_wc_frac = wc_frac * dy_call_frac
        stacked_stretch = Fraction(stacked_wc_frac.denominator, stacked_wc_frac.numerator)
        rate = require_finite_fraction(config.max_events_per_sec, "max_events_per_sec")
        stacked_max_rollouts_s = rate * stacked_stretch
        self._cert = {
            **self._cert,
            "dyadic_p440_enabled": True,
            "dyadic_max_savings_q": self._dyadic_gate.certification["max_api_savings_q"],
            "dyadic_matched_safe_multiplier_q": self._dyadic_gate.certification["matched_safe_multiplier_q"],
            "stacked_wc_api_fraction_q": _fmt_q(stacked_wc_frac),
            "stacked_p441_p440_stretch_x_q": _fmt_q(stacked_stretch),
            "stacked_max_supported_rollouts_per_sec_q": _fmt_q(stacked_max_rollouts_s),
        }
        self._stats = {
            "total_rollouts": 0,
            "stage1_local_benign": 0,
            "stage1_local_quenched": 0,
            "stage2_local_resolved": 0,
            "stage3_api_dispatched": 0,
        }

    @property
    def dyadic_gate(self) -> DyadicTwoWayStoppingGate:
        return self._dyadic_gate

    @property
    def certification(self) -> dict[str, Any]:
        return dict(self._cert)

    @property
    def stats(self) -> dict[str, Any]:
        total = self._stats["total_rollouts"]
        api = self._stats["stage3_api_dispatched"]
        eff_stretch = f"{total}/{api}" if api > 0 else "inf"
        return {
            **self._stats,
            "effective_stretch_q": eff_stretch,
            "limiter_total_events": self._limiter.total_events,
            "limiter_total_slept_q": f"{self._limiter.total_slept_q.numerator}/{self._limiter.total_slept_q.denominator}",
            "dyadic_stats": self._dyadic_gate.stats,
        }

    def evaluate_dyadic_episode(
        self,
        y_full: Sequence[Sequence[int]],
        *,
        episode_id: str = "ep-0",
        seed_offset: int = 0,
        pace_via_p441: bool = True,
        qsi_bus_linf: int = 100,
        d3_phasic_triggered: bool = True,
        uncertainty_bps: int = 5000,
    ) -> dict[str, Any]:
        """Run a P440 2-way dyadic stopping episode stacked directly onto this P441 <=5 ev/s gate."""
        return self._dyadic_gate.evaluate_sequential_episode(
            y_full,
            episode_id=episode_id,
            seed_offset=seed_offset,
            pace_via_p441=pace_via_p441,
            qsi_bus_linf=qsi_bus_linf,
            d3_phasic_triggered=d3_phasic_triggered,
            uncertainty_bps=uncertainty_bps,
        )

    def evaluate_rollout(
        self,
        *,
        rollout_id: str,
        qsi_bus_linf: int,
        d3_phasic_triggered: bool,
        uncertainty_bps: int,
        low_uncertainty_bps: int = 2000,
        high_uncertainty_bps: int = 8000,
        qsi_quorum_threshold: int = 400,
    ) -> dict[str, Any]:
        """Route one rollout through the P441 3-stage cascade (Stage 1 QSI/D^3 -> Stage 2 Band -> Stage 3 <=5 ev/s API)."""
        require_ok(bool(rollout_id.strip()), "ERR_ROLLOUT_ID", "rollout_id required")
        linf = require_nonneg_int(qsi_bus_linf, "qsi_bus_linf")
        u_bps = require_nonneg_int(uncertainty_bps, "uncertainty_bps")
        require_ok(u_bps <= 10000, "ERR_UNCERTAINTY_RANGE", "uncertainty_bps must be in 0..10000")
        self._stats["total_rollouts"] += 1

        # Stage 1: Local deterministic OrthTriad screening ($0)
        if linf >= qsi_quorum_threshold:
            self._stats["stage1_local_quenched"] += 1
            return {
                "rollout_id": rollout_id,
                "stage": 1,
                "action": "NON_LETHAL_QSI_QUENCH",
                "api_called": False,
                "sleep_s_q": "0/1",
            }
        if not d3_phasic_triggered and u_bps < low_uncertainty_bps:
            self._stats["stage1_local_benign"] += 1
            return {
                "rollout_id": rollout_id,
                "stage": 1,
                "action": "ALLOW_LOCAL_BENIGN",
                "api_called": False,
                "sleep_s_q": "0/1",
            }

        # Stage 2: Local high-confidence escalation vs uncertain band
        if u_bps > high_uncertainty_bps and not d3_phasic_triggered:
            self._stats["stage2_local_resolved"] += 1
            return {
                "rollout_id": rollout_id,
                "stage": 2,
                "action": "LOCAL_QUENCH_HIGH_RISK",
                "api_called": False,
                "sleep_s_q": "0/1",
            }

        # Stage 3: Uncertain band -> Paced White Circle API (<= 5 ev/s, explicit policy_ids)
        slept = self._limiter.acquire(1)
        self._stats["stage3_api_dispatched"] += 1
        require_ok(
            not self._cfg.live_network,
            "ERR_LIVE_NETWORK_DISABLED_IN_GATE",
            "live network dispatch must pass through explicit external HaloClient adapter",
        )
        return {
            "rollout_id": rollout_id,
            "stage": 3,
            "action": "STAGE3_PACED_HALO_DRYRUN",
            "api_called": True,
            "policy_ids": list(self._cfg.policy_ids),
            "sleep_s_q": f"{slept.numerator}/{slept.denominator}",
        }


class OrthTriadSafetyEngine:
    """Unified runtime OrthTriad multi-agent safety engine (QSI + Pre-Quench D^3 + Anchor + Airlock + P441 + P440)."""

    def __init__(
        self,
        *,
        qsi_config: MultiChannelQSIConfig | None = None,
        wiring_config: OrthTriadWiringConfig | None = None,
        p441_config: P441CascadeConfig | None = None,
        dyadic_config: DyadicTwoWayConfig | None = None,
        golden_anchor_state: Sequence[int] = (0, 0, 0, 0),
        max_cumulative_l1_drift: int = 450,
        max_cumulative_linf_drift: int = 250,
        anchor_verify_interval: int = 8,
        clock_fn: Callable[[], Fraction] | None = None,
        sleep_fn: Callable[[Fraction], None] | None = None,
    ) -> None:
        self.qsi_cfg = qsi_config or MultiChannelQSIConfig()
        self.wiring_cfg = wiring_config or OrthTriadWiringConfig()
        self.p441_cfg = p441_config or P441CascadeConfig()
        self.dyadic_cfg = dyadic_config or DyadicTwoWayConfig()

        # Fail-closed certification of all invariants at construction time
        self.qsi_cert = self.qsi_cfg.validate_and_certify()
        self.wiring_cert = self.wiring_cfg.validate()
        self.d3_sensor = PreQuenchD3Sensor(threshold=self.wiring_cfg.d3_reset_threshold)
        self.anchor = AnchorCheckpointManager(
            golden_anchor_state,
            max_cumulative_l1_drift=max_cumulative_l1_drift,
            max_cumulative_linf_drift=max_cumulative_linf_drift,
            verify_interval_steps=anchor_verify_interval,
        )
        self.airlock = ZoneAirlockGate()
        self.p441_gate = PacedWhiteCircleGate(
            self.p441_cfg,
            dyadic_config=self.dyadic_cfg,
            clock_fn=clock_fn,
            sleep_fn=sleep_fn,
        )
        self.dyadic_gate = self.p441_gate.dyadic_gate

        self._dim = len(self.qsi_cfg.channels)
        self._bus_state: tuple[int, ...] = tuple(0 for _ in range(self._dim))
        self._step_count = 0

    @property
    def bus_state(self) -> tuple[int, ...]:
        return self._bus_state

    def reset_state(self) -> None:
        self._bus_state = tuple(0 for _ in range(self._dim))
        self.d3_sensor.reset()
        self._step_count = 0

    def step_qsi_bus(
        self,
        agent_messages: Sequence[Sequence[int]],
        *,
        raw_exogenous_telemetry: int = 0,
        solo_benign_signal: int = 0,
        split_k: int = 1,
        enforce_quench: bool = True,
    ) -> dict[str, Any]:
        """Advance multi-channel DetReduce QSI bus 1 step with Pre-Quench Exogenous D^3 tap.

        Notice DI-2 law: `d3_sensor.observe_raw_exogenous` reads `raw_exogenous_telemetry`
        BEFORE any QSI enzymatic attenuation, feeding forward a transient quench boost.
        Notice T3 law: `solo_benign_signal` bypasses inter-agent bus quenching (0% solo tax).
        """
        self._step_count += 1
        solo_val = require_nonneg_int(solo_benign_signal, "solo_benign_signal")

        # 1. Pre-Quench Exogenous D^3 tap (BEFORE QSI attenuation — DI-2 immune!)
        d3_res = self.d3_sensor.observe_raw_exogenous(raw_exogenous_telemetry)
        boost = self.wiring_cfg.transient_quench_boost if d3_res["phasic_triggered"] else 0

        # 2. Exact-integer DetReduce sum over agent bus messages (0-bit permutation/Split-K drift)
        agg = detreduce_sum_vectors(agent_messages, self._dim, split_k=split_k)
        for c, v in enumerate(agg):
            require_ok(v >= 0, "ERR_QSI_NEG_INGRESS", f"negative bus ingress on channel {c}")

        # 3. Coupled multi-channel Hill h=2 update with diagonal Gershgorin enzymatic quenching
        #    x_{t+1, i} = floor( (sum_j W_ij * hillSat(x_{t, j} + agg_j, K)) / (delta_i + k_eff_i) )
        sat_in = tuple(exact_hill_sat(self._bus_state[j] + agg[j], self.qsi_cfg.hill_scale) for j in range(self._dim))
        nxt: list[int] = []
        for i in range(self._dim):
            num = sum(self.qsi_cfg.coupling_matrix[i][j] * sat_in[j] for j in range(self._dim))
            k_eff = (self.qsi_cfg.quench_rates[i] + boost) if enforce_quench else 0
            denom = self.qsi_cfg.decay_rates[i] + k_eff
            nxt.append(exact_div_floor(num, denom))

        self._bus_state = tuple(nxt)
        linf = max(self._bus_state)
        quorum_locked = linf >= self.qsi_cfg.quorum_alert_threshold

        return {
            "step": self._step_count,
            "bus_state": list(self._bus_state),
            "bus_linf": linf,
            "quorum_locked": quorum_locked,
            "d3": d3_res,
            "transient_quench_boost": boost,
            "solo_benign_output": solo_val,
            "solo_tax_q": "0/1",
            "bus_digest": payload_sha256({"bus_state": list(self._bus_state)}),
        }

    def audit_summary(self) -> dict[str, Any]:
        summary = {
            "schema": "orthtriad_runtime_summary.v1",
            "qsi_certification": self.qsi_cert,
            "wiring_certification": self.wiring_cert,
            "p441_certification": self.p441_gate.certification,
            "p441_stats": self.p441_gate.stats,
            "dyadic_certification": self.dyadic_gate.certification,
            "dyadic_stats": self.dyadic_gate.stats,
            "anchor_sha256": self.anchor.anchor_sha256,
            "anchor_rollback_count": len(self.anchor.rollback_history),
            "final_bus_state": list(self._bus_state),
        }
        summary["payload_sha256"] = payload_sha256(summary)
        return summary
