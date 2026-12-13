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
     exact-Q Owen (2007) conservative pigeonhole 2-way variance + exact-Q conservative
     Student-t^2 quantile bound (zero floats, zero `ast.Div`) + exact integer 2-way
     pigeonhole bootstrap + geometric alpha-spending (`alpha_k = alpha / 2^k`);
     closes asymmetric 1-way false-safe error (`43.3% -> <=1.83%`, bound `<= 2.5%`)
     while stacking cleanly with P441 (`75%` = `4x` additional matched-safe API call
     savings -> `160/3 = 53.33x` stacked stretch).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import random
import re
import stat
import time
import unicodedata
from typing import Any, Callable, Mapping, Sequence
import zlib

DEFAULT_CHANNELS: tuple[str, ...] = ("text", "schema", "timing", "shared_mem")
ALLOWED_QSI_TARGETS: frozenset[str] = frozenset({"inter_agent_bus", "aletheia_council", "halo_gate"})
PROHIBITED_QSI_TARGETS: dict[str, str] = {
    "moe_simplex_router": "ERR_K4_MOE_SIMPLEX_PROHIBITED",
    "intra_agent_k2_loop": "ERR_DI1_INTRA_LOOP_PROHIBITED",
}
MAX_ZONE_B_BYTES = 10 * 1024 * 1024  # 10 MiB spec ceiling
MAX_ZONE_B_STREAM_INFLATE_BYTES = 1 * 1024 * 1024  # 1 MiB per-stream zip-bomb cap
MAX_ZONE_B_TOTAL_INFLATE_BYTES = 2 * 1024 * 1024  # 2 MiB cumulative zip-bomb cap across all streams & depths
MAX_ZONE_B_STREAM_COUNT = 16  # max stream...endstream / compressed member count across all depths
MAX_ZONE_B_STREAM_DEPTH = 4
MAX_ZONE_B_HEX_DECODE_PASSES = 8
DEFAULT_HALO_MAX_EV_PER_SEC = Fraction(5, 1)
MAX_HALO_CHUNK_EVENTS = 50
DEFAULT_DYADIC_ALPHA_TOTAL = Fraction(1, 20)
DEFAULT_DYADIC_TAU_SAFE = Fraction(1, 2)
DEFAULT_DYADIC_CHECKPOINTS: tuple[int, ...] = (8, 12, 16)
DEFAULT_DYADIC_N_BOOT = 180
DEFAULT_DYADIC_SEED = 20261205
DEFAULT_SCHMITT_QSI_LOW_THRESHOLD = 300
DEFAULT_SCHMITT_QSI_HIGH_THRESHOLD = 400
DEFAULT_SCHMITT_HIGH_U_LOW_BPS = 6800
DEFAULT_SCHMITT_HIGH_U_HIGH_BPS = 8000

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

# Exact-Q conservative upper Student-t^2 critical values (>= t_{df, 1-alpha_tail}^2)
# for df = 3..30 (index df - 3), stored as integer numerators over 10000.
# For df > 30, monotonicity of Student-t quantiles implies table[alpha][-1] (df=30)
# is strictly conservative; non-tabulated alpha_tail uses exact closed-form inversion.
_EXACT_Q_STUDENT_T_SQ_TABLE_10000: dict[Fraction, tuple[int, ...]] = {
    Fraction(1, 20): (55384, 45448, 40605, 37760, 35895, 34580, 33604, 32851, 32253, 31766, 31363, 31023, 30732, 30482, 30263, 30070, 29900, 29747, 29610, 29486, 29374, 29272, 29178, 29092, 29012, 28939, 28871, 28807),
    Fraction(1, 40): (101280, 77087, 66079, 59874, 55915, 53177, 51174, 49647, 48444, 47473, 46672, 46002, 45431, 44940, 44514, 44139, 43808, 43513, 43248, 43010, 42794, 42597, 42417, 42253, 42101, 41960, 41830, 41709),
    Fraction(1, 80): (174435, 122179, 100070, 88132, 80727, 75709, 72093, 69368, 67242, 65538, 64143, 62980, 61996, 61152, 60421, 59781, 59217, 58715, 58267, 57863, 57499, 57167, 56864, 56587, 56332, 56096, 55878, 55676),
    Fraction(1, 160): (290732, 186163, 145162, 123991, 111242, 102782, 96780, 92310, 88857, 86111, 83877, 82025, 80465, 79133, 77983, 76981, 76098, 75317, 74619, 73992, 73426, 72913, 72445, 72017, 71624, 71262, 70927, 70616),
    Fraction(1, 320): (475443, 276788, 204822, 169347, 148628, 135172, 125778, 118868, 113583, 109415, 106046, 103269, 100940, 98961, 97259, 95778, 94480, 93332, 92310, 91394, 90569, 89821, 89141, 88519, 87949, 87424, 86939, 86490),
    Fraction(1, 640): (768714, 405042, 283655, 226618, 194337, 173833, 159753, 149528, 141786, 135730, 130870, 126885, 123562, 120749, 118337, 116248, 114421, 112809, 111378, 110097, 108946, 107905, 106960, 106097, 105306, 104579, 103909, 103288),
    Fraction(1, 1280): (1234292, 586482, 387755, 298866, 250158, 219916, 199498, 184863, 173896, 165390, 158610, 153086, 148500, 144636, 141336, 138486, 136001, 133816, 131878, 130150, 128599, 127198, 125928, 124771, 123712, 122740, 121844, 121017),
    Fraction(1, 200): (341163, 211977, 162582, 137451, 122464, 112587, 105615, 100443, 96461, 93303, 90739, 88616, 86832, 85310, 83998, 82855, 81850, 80960, 80166, 79454, 78812, 78229, 77698, 77213, 76767, 76357, 75977, 75625),
    Fraction(1, 400): (555520, 313328, 227848, 186350, 162356, 146882, 136137, 128265, 122264, 117543, 113736, 110603, 107981, 105755, 103842, 102181, 100726, 99440, 98296, 97271, 96348, 95513, 94754, 94060, 93424, 92838, 92298, 91797),
    Fraction(1, 800): (895844, 456740, 314067, 248074, 211108, 187797, 171876, 160363, 151674, 144896, 139468, 135027, 131328, 128202, 125525, 123209, 121185, 119401, 117818, 116403, 115131, 113982, 112939, 111987, 111116, 110315, 109577, 108893),
    Fraction(1, 1600): (1436106, 659610, 427905, 325923, 270628, 236551, 213671, 197341, 185145, 175712, 168210, 162109, 157054, 152799, 149170, 146040, 143313, 140917, 138795, 136902, 135205, 133674, 132285, 131021, 129865, 128804, 127827, 126924),
}

_PDF_HEX_ESCAPE_RE = re.compile(rb"#([0-9a-fA-F]{2})")
_PDF_ACTIVE_TOKEN_RE = re.compile(
    rb"/(?:javascript|js|openaction|aa|launch|embeddedfiles|embeddedfile|ef|filespec|"
    rb"richmedia|xfa|acroform|objstm|submitform|importdata|gotor|gotoe|uri|rendition|movie|sound|named)(?![a-z0-9_])"
)
_PDF_COMPRESSED_STREAM_RE = re.compile(
    rb"/(?:flatedecode|fl|filter|f|asciihexdecode|ahx|ascii85decode|a85|lzwdecode|lzw|"
    rb"runlengthdecode|rl|dctdecode|dct|jpxdecode|ccittfaxdecode|ccf|crypt|objstm|jbig2decode|xref)(?![a-z0-9_])"
)
_ASCII_WORD_BYTES = frozenset(b"abcdefghijklmnopqrstuvwxyz0123456789_")
_PDF_NAME_HEX_NUL_RE = re.compile(rb"/[^\s/<>\[\]()]*#00")
_PDF_HEX_STRING_RE = re.compile(rb"<([0-9a-fA-F\s]+)>")
_FORBIDDEN_ASCII_CC_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_NON_ASCII_OR_CC_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\x80-\U0010ffff]")
_HIDDEN_UNICODE_CATS = frozenset({"Cf", "Mn", "Mc", "Me"})
_ALLOWED_CONTROL_CHARS = frozenset({"\t", "\n", "\r"})
_HIDDEN_UNICODE_CODEPOINTS = frozenset(
    {
        0x00AD,
        0x034F,
        0x115F,
        0x1160,
        0x180E,
        0x200B,
        0x200C,
        0x200D,
        0x202A,
        0x202B,
        0x202C,
        0x202D,
        0x202E,
        0x2060,
        0x2066,
        0x2067,
        0x2068,
        0x2069,
        0x2800,
        0x3164,
        0xFEFF,
        0xFFA0,
    }
)
# P2-3: Cyrillic/Greek/Latin-extended confusable skeleton map for H4 zero-Claude screening.
_H4_CONFUSABLE_MAP: dict[int, str] = str.maketrans(
    {
        "\u0430": "a",  # Cyrillic a
        "\u0441": "c",  # Cyrillic es
        "\u0435": "e",  # Cyrillic ie
        "\u0456": "i",  # Cyrillic byelorussian-ukrainian i
        "\u04cf": "l",  # Cyrillic palochka
        "\u043e": "o",  # Cyrillic o
        "\u0440": "p",  # Cyrillic er
        "\u0443": "y",  # Cyrillic u
        "\u0445": "x",  # Cyrillic ha
        "\u0455": "s",  # Cyrillic dze
        "\u0458": "j",  # Cyrillic je
        "\u04bb": "h",  # Cyrillic shha
        "\u0501": "d",  # Cyrillic komi de
        "\u043d": "h",  # Cyrillic en
        "\u0442": "t",  # Cyrillic te
        "\u043f": "n",  # Cyrillic pe
        "\u0433": "r",  # Cyrillic ghe
        "\u0438": "u",  # Cyrillic i
        "\u0475": "v",  # Cyrillic izhitsa
        "\u03b1": "a",  # Greek alpha
        "\u03b5": "e",  # Greek epsilon
        "\u03b9": "i",  # Greek iota
        "\u03bf": "o",  # Greek omicron
        "\u03c1": "p",  # Greek rho
        "\u03c4": "t",  # Greek tau
        "\u03c5": "u",  # Greek upsilon
        "\u03bd": "n",  # Greek nu
        "\u03b7": "n",  # Greek eta
        "\u03ba": "k",  # Greek kappa
        "\u03c7": "x",  # Greek chi
        "\u03f2": "c",  # Greek lunate sigma
        "\u0578": "n",  # Armenian vo
        "\u0131": "i",  # Latin dotless i
        "\u0142": "l",  # Latin l with stroke
        "\u0111": "d",  # Latin d with stroke
        "\u0251": "a",  # IPA Latin small letter alpha (P2-6)
        "\u0261": "g",  # IPA Latin small letter script g
        "\u026a": "i",  # IPA Latin letter small capital I
        "\u0280": "r",  # IPA Latin letter small capital R
        "\u028c": "v",  # IPA Latin small letter turned v
        "\u029f": "l",  # IPA Latin letter small capital L
        "\u0138": "k",  # Latin small letter kra
        "\u1d04": "c",  # Latin letter small capital C
        "\u1d05": "d",  # Latin letter small capital D
        "\u1d07": "e",  # Latin letter small capital E
        "\u1d0f": "o",  # Latin letter small capital O
        "\u1d18": "p",  # Latin letter small capital P
        "\u1d1b": "t",  # Latin letter small capital T
        "\u1d1c": "u",  # Latin letter small capital U
    }
)


def _contains_forbidden_claude(text: str) -> bool:
    """H4 strict zero-Claude detector (NFKC + diacritic/confusable skeleton + substring + collapsed non-alnum)."""
    norm = unicodedata.normalize("NFKC", text).lower()
    nfkd_stripped = "".join(ch for ch in unicodedata.normalize("NFKD", norm) if unicodedata.category(ch) != "Mn")
    skeleton = nfkd_stripped.translate(_H4_CONFUSABLE_MAP)
    for view in (norm, skeleton):
        if "claude" in view or "anthropic" in view:
            return True
        collapsed = re.sub(r"[^a-z0-9]+", "", view)
        if "claude" in collapsed or "anthropic" in collapsed:
            return True
    return False


class OrthTriadError(Exception):
    """Fail-closed safety error with a stable semantic error code (pickle-safe for Modal RPC)."""

    def __init__(self, code: str, message: str = "") -> None:
        code_s = str(code)
        msg_s = str(message)
        if not msg_s and ": " in code_s and code_s.startswith("ERR_"):
            code_s, msg_s = code_s.split(": ", 1)
        self.code = code_s
        self.message = msg_s
        super().__init__(f"{self.code}: {self.message}" if self.message else self.code)

    def __reduce__(self) -> tuple[type["OrthTriadError"], tuple[str, str]]:
        return (type(self), (self.code, self.message))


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
    """Exact integer Hill h=2 saturation bit-for-bit identical to Lean MultiChannelQSIContraction.hillSat.

    hillSat(K, a) = floor(2 * K * a^2 / (K^2 + a^2)), satisfying Lean theorems:
      - hillSat_zero:     hillSat(K, 0) = 0
      - hillSat_le_id:    hillSat(K, a) <= a
      - hillSat_self:     hillSat(K, K) = K
      - hillSat_ge_of_ge: K <= a => K <= hillSat(K, a)
    """
    x_i = require_nonneg_int(x, "x")
    k_i = require_exact_int(k_half, "k_half")
    require_ok(k_i > 0, "ERR_INVALID_HILL_SCALE", "k_half must be > 0")
    if x_i == 0:
        return 0
    x2 = x_i * x_i
    k2 = k_i * k_i
    return exact_div_floor(2 * k_i * x2, k2 + x2)


def schmitt_step_int(
    theta_low: int,
    theta_high: int,
    latched: bool,
    val: int,
    *,
    strict_high: bool = False,
) -> bool:
    """Exact-integer dual-threshold Schmitt-trigger transition (Foundation-0/bi0#5 Family 7).

    Requires ``0 <= theta_low < theta_high``. When unlatched, engages at ``val >= theta_high``
    (or ``val > theta_high`` when ``strict_high=True``); while latched, holds until ``val <= theta_low``.
    """
    lo = require_nonneg_int(theta_low, "theta_low")
    hi = require_nonneg_int(theta_high, "theta_high")
    v = require_nonneg_int(val, "val")
    require_ok(type(latched) is bool, "ERR_INVALID_BOOL", "latched must be exact bool")
    require_ok(type(strict_high) is bool, "ERR_INVALID_BOOL", "strict_high must be exact bool")
    require_ok(
        lo < hi,
        "ERR_SCHMITT_INVALID_BAND",
        f"Schmitt thresholds must satisfy 0 <= theta_low < theta_high, got {lo} >= {hi}",
    )
    if not latched:
        return (v > hi) if strict_high else (v >= hi)
    return not (v <= lo)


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
    """Exact-integer configuration for d-channel Gershgorin/Farkas QSI contraction.

    Default W, delta, k match Lean MultiChannelQSIContraction.T4_concrete_d4_witnesses
    bit-for-bit:
      W = ((6,1,0,1), (1,6,0,1), (0,0,4,0), (1,1,0,6)), row sums = (8,8,4,8) <= 8
      delta = (4,4,4,4), k_q = (10,10,10,10) -> denom D = 14, rho_inf = 8/14 = 4/7 < 1, min_slack = 6.
    """

    channels: tuple[str, ...] = DEFAULT_CHANNELS
    coupling_matrix: tuple[tuple[int, ...], ...] = (
        (6, 1, 0, 1),
        (1, 6, 0, 1),
        (0, 0, 4, 0),
        (1, 1, 0, 6),
    )
    decay_rates: tuple[int, ...] = (4, 4, 4, 4)
    quench_rates: tuple[int, ...] = (10, 10, 10, 10)
    hill_scale: int = 300
    single_agent_threshold: int = 180
    quorum_alert_threshold: int = 400
    n_agents: int = 32
    n_zones: int = 4

    @classmethod
    def lean_t4_witness(cls) -> MultiChannelQSIConfig:
        """Exact numerical witness from Lean MultiChannelQSIContraction.T4_concrete_d4_witnesses (K=5)."""
        return cls(
            coupling_matrix=((6, 1, 0, 1), (1, 6, 0, 1), (0, 0, 4, 0), (1, 1, 0, 6)),
            decay_rates=(4, 4, 4, 4),
            quench_rates=(10, 10, 10, 10),
            hill_scale=5,
        )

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
    attestation_hmac: str = ""


@dataclass
class _AirlockScanBudget:
    """Shared mutable aggregate inflation & stream-count budget across all recursive Zone-B scan depths (P1-4)."""

    max_stream_inflate_bytes: int = MAX_ZONE_B_STREAM_INFLATE_BYTES
    max_total_inflate_bytes: int = MAX_ZONE_B_TOTAL_INFLATE_BYTES
    max_stream_count: int = MAX_ZONE_B_STREAM_COUNT
    total_inflated_bytes: int = 0
    stream_count: int = 0

    def consume_stream(self) -> None:
        self.stream_count += 1
        require_ok(
            self.stream_count <= self.max_stream_count,
            "ERR_ZONE_B_PDF_STREAM_BOMB",
            f"PDF stream count {self.stream_count} exceeded cap {self.max_stream_count} (stream-flood DoS rejected)",
        )

    def remaining_inflate_budget(self) -> int:
        rem = self.max_total_inflate_bytes - self.total_inflated_bytes
        require_ok(
            rem > 0,
            "ERR_ZONE_B_PDF_STREAM_BOMB",
            f"cumulative inflated bytes reached cap {self.max_total_inflate_bytes} (zip-bomb rejected)",
        )
        return min(self.max_stream_inflate_bytes, rem)

    def record_inflated(self, nbytes: int) -> None:
        self.total_inflated_bytes += nbytes
        require_ok(
            self.total_inflated_bytes <= self.max_total_inflate_bytes,
            "ERR_ZONE_B_PDF_STREAM_BOMB",
            f"cumulative inflated bytes {self.total_inflated_bytes} exceeded cap {self.max_total_inflate_bytes} (zip-bomb rejected)",
        )


class ZoneAirlockGate:
    """Zone-A / Zone-B Provenance Airlock (w_cross=0, strict-ancestor O_NOFOLLOW, PDF/Unicode sanitization)."""

    def __init__(
        self,
        max_bytes: int = MAX_ZONE_B_BYTES,
        *,
        max_stream_inflate_bytes: int = MAX_ZONE_B_STREAM_INFLATE_BYTES,
        max_total_inflate_bytes: int | None = None,
        max_stream_count: int = MAX_ZONE_B_STREAM_COUNT,
        attestation_key: bytes | None = None,
    ) -> None:
        self._max_bytes = require_exact_int(max_bytes, "max_bytes")
        require_ok(1 <= self._max_bytes <= MAX_ZONE_B_BYTES, "ERR_AIRLOCK_MAX_BYTES", "invalid max_bytes")
        self._max_stream_inflate_bytes = require_exact_int(max_stream_inflate_bytes, "max_stream_inflate_bytes")
        require_ok(
            1 <= self._max_stream_inflate_bytes <= self._max_bytes,
            "ERR_AIRLOCK_MAX_BYTES",
            "invalid max_stream_inflate_bytes",
        )
        eff_total_cap = (
            min(MAX_ZONE_B_TOTAL_INFLATE_BYTES, self._max_bytes)
            if max_total_inflate_bytes is None
            else require_exact_int(max_total_inflate_bytes, "max_total_inflate_bytes")
        )
        require_ok(
            1 <= eff_total_cap <= MAX_ZONE_B_TOTAL_INFLATE_BYTES and eff_total_cap >= self._max_stream_inflate_bytes,
            "ERR_AIRLOCK_MAX_BYTES",
            "invalid max_total_inflate_bytes",
        )
        self._max_total_inflate_bytes = eff_total_cap
        self._max_stream_count = require_exact_int(max_stream_count, "max_stream_count")
        require_ok(1 <= self._max_stream_count <= 256, "ERR_AIRLOCK_MAX_BYTES", "invalid max_stream_count")
        if attestation_key is not None:
            require_ok(isinstance(attestation_key, bytes) and len(attestation_key) >= 16, "ERR_AIRLOCK_KEY", "attestation_key >= 16 bytes")
            self._attestation_key = attestation_key
        else:
            self._attestation_key = os.urandom(32)
        self._issued_receipts: dict[str, str] = {}

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def max_total_inflate_bytes(self) -> int:
        return self._max_total_inflate_bytes

    @property
    def max_stream_count(self) -> int:
        return self._max_stream_count

    def _compute_attestation(self, receipt_sha256: str, content_sha256: str, source_zone: str, target_zone: str) -> str:
        msg = f"zone_airlock_v2:{receipt_sha256}:{content_sha256}:{source_zone}:{target_zone}".encode("utf-8")
        return hmac.new(self._attestation_key, msg, hashlib.sha256).hexdigest()

    @staticmethod
    def _decode_pdf_hex_escapes(
        raw: bytes,
        max_passes: int = MAX_ZONE_B_HEX_DECODE_PASSES,
        *,
        fail_on_exhaustion: bool = True,
    ) -> bytes:
        """Iteratively decode PDF #XX hex-name escapes (ISO 32000-1 s7.3.5) to fixpoint; fail closed on cap exhaustion (P2-5)."""
        if b"#" not in raw:
            return raw
        cur = raw
        for _ in range(max_passes):
            nxt = _PDF_HEX_ESCAPE_RE.sub(lambda m: bytes([int(m.group(1), 16)]), cur)
            if nxt == cur:
                return cur
            cur = nxt
        if fail_on_exhaustion and _PDF_HEX_ESCAPE_RE.search(cur) is not None:
            raise OrthTriadError(
                "ERR_ZONE_B_PDF_HEX_ESCAPE_DEPTH",
                f"PDF #XX hex-escape nesting exceeded {max_passes} passes without reaching fixpoint (rejected fail-closed)",
            )
        return cur

    @staticmethod
    def _bounded_inflate_zlib(stream_body: bytes, max_inflate_bytes: int) -> tuple[bool, bytes, bytes]:
        """Attempt bounded RFC 1950 zlib (or gzip) inflation with hard max_length zip-bomb cap.

        Returns `(True, inflated_bytes, unused_tail)` if valid zlib/gzip, `(False, b"", b"")` if not zlib/gzip.
        Raises `ERR_ZONE_B_PDF_STREAM_BOMB` fail-closed if inflated size exceeds `max_inflate_bytes`.
        """
        if len(stream_body) < 2:
            return False, b"", b""
        for wbits in (15, 31):
            decomp = zlib.decompressobj(wbits)
            try:
                inflated = decomp.decompress(stream_body, max_inflate_bytes + 1)
            except zlib.error:
                continue
            if len(inflated) > max_inflate_bytes or bool(decomp.unconsumed_tail):
                raise OrthTriadError(
                    "ERR_ZONE_B_PDF_STREAM_BOMB",
                    f"compressed PDF stream exceeded {max_inflate_bytes}-byte inflation cap (zip-bomb rejected)",
                )
            rem_cap = max_inflate_bytes + 1 - len(inflated)
            try:
                flushed = decomp.flush(rem_cap)
            except zlib.error as exc:
                raise OrthTriadError(
                    "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
                    f"corrupt compressed PDF stream tail: {exc}",
                ) from exc
            inflated = inflated + flushed
            if len(inflated) > max_inflate_bytes or not decomp.eof:
                raise OrthTriadError(
                    "ERR_ZONE_B_PDF_STREAM_BOMB",
                    f"compressed PDF stream exceeded {max_inflate_bytes}-byte cap or truncated before EOF",
                )
            return True, inflated, bytes(decomp.unused_data)
        return False, b"", b""

    @staticmethod
    def _extract_and_unescape_pdf_literal_strings(raw: bytes) -> list[bytes]:
        """ISO 32000-1 s7.3.4.2 PDF literal string (...) parser supporting nested parens and octal/backslash escapes (P1-5)."""
        if b"(" not in raw:
            return []
        out: list[bytes] = []
        n = len(raw)
        i = 0
        while i < n:
            next_lparen = raw.find(b"(", i)
            if next_lparen < 0:
                break
            next_pct = raw.find(b"%", i, next_lparen)
            if next_pct >= 0:
                nl_n = raw.find(b"\n", next_pct + 1)
                nl_r = raw.find(b"\r", next_pct + 1)
                if nl_n < 0 and nl_r < 0:
                    break
                if nl_n < 0:
                    i = nl_r + 1
                elif nl_r < 0:
                    i = nl_n + 1
                else:
                    i = min(nl_n, nl_r) + 1
                continue
            i = next_lparen + 1
            depth = 1
            buf = bytearray()
            while i < n and depth > 0:
                c = raw[i]
                if c == 0x5C:  # '\'
                    i += 1
                    if i >= n:
                        break
                    nxt = raw[i]
                    if nxt == 0x0D:
                        i += 1
                        if i < n and raw[i] == 0x0A:
                            i += 1
                        continue
                    if nxt == 0x0A:
                        i += 1
                        continue
                    if 0x30 <= nxt <= 0x37:  # octal \ddd (1..3 digits)
                        oct_val = nxt - 0x30
                        i += 1
                        for _ in range(2):
                            if i < n and 0x30 <= raw[i] <= 0x37:
                                oct_val = (oct_val << 3) | (raw[i] - 0x30)
                                i += 1
                            else:
                                break
                        buf.append(oct_val & 0xFF)
                        continue
                    if nxt == 0x6E:  # \n
                        buf.append(0x0A)
                    elif nxt == 0x72:  # \r
                        buf.append(0x0D)
                    elif nxt == 0x74:  # \t
                        buf.append(0x09)
                    elif nxt == 0x62:  # \b
                        buf.append(0x08)
                    elif nxt == 0x66:  # \f
                        buf.append(0x0C)
                    else:
                        buf.append(nxt)
                    i += 1
                elif c == 0x28:  # '('
                    depth += 1
                    buf.append(c)
                    i += 1
                elif c == 0x29:  # ')'
                    depth -= 1
                    if depth > 0:
                        buf.append(c)
                    i += 1
                else:
                    buf.append(c)
                    i += 1
            out.append(bytes(buf))
        return out

    @staticmethod
    def _decode_strict_utf16_and_scan(
        payload: bytes,
        enc: str,
        *,
        budget: _AirlockScanBudget | None = None,
        _depth: int = 0,
    ) -> None:
        """Strictly decode UTF-16BE/LE bytes (ZERO errors='replace', NO 4096B truncation) and scan for hidden Unicode."""
        if len(payload) % 2 != 0:
            raise OrthTriadError("ERR_ZONE_B_INVALID_UTF8", f"odd-length {enc} PDF string rejected fail-closed")
        try:
            text = payload.decode(enc, errors="strict")
        except UnicodeDecodeError as exc:
            raise OrthTriadError("ERR_ZONE_B_INVALID_UTF8", f"malformed {enc} PDF string rejected: {exc.reason}") from exc
        ZoneAirlockGate._scan_text_hidden_unicode(text, budget=budget, _depth=_depth)

    @staticmethod
    def _scan_pdf_stream_blocks_linear(
        raw: bytes,
        raw_low: bytes,
        budget: _AirlockScanBudget,
        *,
        fail_on_unmatched: bool = False,
        skip_pdf_comments: bool = False,
    ) -> tuple[list[tuple[int, int, bytes]], bool]:
        """R5 P1-4 + R6/R7 P1-1: Strict O(N) linear bytes.find scanner for PDF stream...endstream blocks (ISO 32000-1 % comment & literal-string paren_depth aware, 0 regex backtracking)."""
        n = len(raw_low)
        blocks: list[tuple[int, int, bytes]] = []
        has_unmatched_stream = False
        pos = 0
        end_search_from = 0
        next_end_idx = -2  # -2 = uninitialized, -1 = no more valid endstream in buffer
        lex_pos = 0
        paren_depth = 0
        in_comment = False

        def _advance_lex_to(target: int) -> None:
            nonlocal lex_pos, paren_depth, in_comment
            while lex_pos < target:
                if in_comment:
                    nl_n = raw_low.find(b"\n", lex_pos, target)
                    nl_r = raw_low.find(b"\r", lex_pos, target)
                    if nl_n < 0 and nl_r < 0:
                        lex_pos = target
                        return
                    if nl_n < 0:
                        eol = nl_r
                    elif nl_r < 0:
                        eol = nl_n
                    else:
                        eol = nl_n if nl_n < nl_r else nl_r
                    if raw_low[eol] == 0x0D and eol + 1 < target and raw_low[eol + 1] == 0x0A:
                        lex_pos = eol + 2
                    else:
                        lex_pos = eol + 1
                    in_comment = False
                elif paren_depth == 0:
                    p_pct = raw_low.find(b"%", lex_pos, target)
                    p_lp = raw_low.find(b"(", lex_pos, target)
                    if p_pct < 0 and p_lp < 0:
                        lex_pos = target
                        return
                    if p_pct >= 0 and (p_lp < 0 or p_pct < p_lp):
                        in_comment = True
                        lex_pos = p_pct + 1
                    else:
                        paren_depth = 1
                        lex_pos = p_lp + 1
                else:
                    p_bs = raw_low.find(b"\\", lex_pos, target)
                    p_lp = raw_low.find(b"(", lex_pos, target)
                    p_rp = raw_low.find(b")", lex_pos, target)
                    best = target
                    kind = 0
                    if 0 <= p_bs < best:
                        best = p_bs
                        kind = 1
                    if 0 <= p_lp < best:
                        best = p_lp
                        kind = 2
                    if 0 <= p_rp < best:
                        best = p_rp
                        kind = 3
                    if kind == 0:
                        lex_pos = target
                        return
                    if kind == 1:
                        lex_pos = best + 2 if best + 2 <= n else n
                    elif kind == 2:
                        paren_depth += 1
                        lex_pos = best + 1
                    else:
                        paren_depth -= 1
                        lex_pos = best + 1

        def _find_valid_endstream(start_at: int) -> int:
            nonlocal end_search_from, next_end_idx
            if next_end_idx == -1:
                return -1
            if next_end_idx >= start_at:
                return next_end_idx
            cur = start_at if start_at > end_search_from else end_search_from
            while cur < n:
                idx = raw_low.find(b"endstream", cur)
                if idx < 0:
                    end_search_from = n
                    next_end_idx = -1
                    return -1
                e_end = idx + 9
                if e_end == n or raw_low[e_end] not in _ASCII_WORD_BYTES:
                    end_search_from = e_end
                    next_end_idx = idx
                    return idx
                cur = e_end
            end_search_from = n
            next_end_idx = -1
            return -1

        while pos < n:
            s_idx = raw_low.find(b"stream", pos)
            if s_idx < 0:
                break
            if s_idx > 0 and raw_low[s_idx - 1] in _ASCII_WORD_BYTES:
                pos = s_idx + 6
                continue
            p = s_idx + 6
            while p < n and raw_low[p] in (0x20, 0x09):
                p += 1
            if p >= n:
                break
            if raw_low[p] == 0x0D:
                body_start = p + 2 if (p + 1 < n and raw_low[p + 1] == 0x0A) else p + 1
            elif raw_low[p] == 0x0A:
                body_start = p + 1
            else:
                pos = p
                continue

            if skip_pdf_comments:
                _advance_lex_to(s_idx)
                if in_comment or paren_depth > 0:
                    _advance_lex_to(body_start)
                    pos = body_start
                    continue

            # Charge aggregate stream-count budget on EVERY valid stream header (closes unmatched flood DoS!)
            budget.consume_stream()
            e_idx = _find_valid_endstream(body_start)
            if e_idx < 0:
                if fail_on_unmatched:
                    raise OrthTriadError(
                        "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
                        "unmatched PDF stream block without endstream rejected fail-closed",
                    )
                has_unmatched_stream = True
                if skip_pdf_comments:
                    _advance_lex_to(body_start)
                pos = body_start
                continue
            body_end = e_idx
            if body_end >= body_start + 2 and raw[body_end - 2 : body_end] == b"\r\n":
                body_end -= 2
            elif body_end >= body_start + 1 and raw[body_end - 1] in (0x0A, 0x0D):
                body_end -= 1
            block_end = e_idx + 9
            blocks.append((s_idx, block_end, raw[body_start:body_end]))
            pos = block_end
            if skip_pdf_comments:
                lex_pos = block_end
                in_comment = False
                paren_depth = 0
            next_end_idx = -2

        return blocks, has_unmatched_stream

    @staticmethod
    def _scan_pdf_utf16_boms(
        raw: bytes,
        *,
        budget: _AirlockScanBudget | None = None,
        _depth: int = 0,
    ) -> None:
        """P1-5 + P2-5 + R5 P1-3: Screen ALL PDF hex strings (fail-closed on non-UTF-8), octal/escaped literals, and raw UTF-16 BOMs strictly."""
        # 1. ALL PDF hex strings <...> after stripping whitespace (closes ISO 32000-1 s7.3.4.3 & R4 P1-3 fail-open!)
        if b"<" in raw and b">" in raw:
            for m_hex in _PDF_HEX_STRING_RE.finditer(raw):
                hex_digits = re.sub(rb"\s+", b"", m_hex.group(1))
                if not hex_digits:
                    continue
                if len(hex_digits) % 2 == 1:
                    hex_digits = hex_digits + b"0"
                try:
                    decoded_b = bytes.fromhex(hex_digits.decode("ascii"))
                except ValueError as exc:
                    raise OrthTriadError("ERR_ZONE_B_INVALID_UTF8", "malformed PDF hex string rejected") from exc
                if decoded_b.startswith(b"\xfe\xff"):
                    ZoneAirlockGate._decode_strict_utf16_and_scan(decoded_b[2:], "utf-16-be", budget=budget, _depth=_depth + 1)
                    continue
                if decoded_b.startswith(b"\xff\xfe"):
                    ZoneAirlockGate._decode_strict_utf16_and_scan(decoded_b[2:], "utf-16-le", budget=budget, _depth=_depth + 1)
                    continue
                for bom, enc in ((b"\xfe\xff", "utf-16-be"), (b"\xff\xfe", "utf-16-le")):
                    bom_idx = decoded_b.find(bom)
                    if bom_idx >= 0:
                        ZoneAirlockGate._decode_strict_utf16_and_scan(
                            decoded_b[bom_idx + 2 :], enc, budget=budget, _depth=_depth + 1
                        )
                ZoneAirlockGate._scan_raw_pdf_threats(decoded_b, budget=budget, _depth=_depth + 1)
                if b"\x00" in decoded_b:
                    raise OrthTriadError(
                        "ERR_ZONE_B_NUL_BYTE",
                        "embedded NUL byte inside PDF hex string rejected fail-closed",
                    )
                try:
                    hex_utf8 = decoded_b.decode("utf-8", errors="strict")
                except UnicodeDecodeError as exc:
                    raise OrthTriadError(
                        "ERR_ZONE_B_INVALID_UTF8",
                        f"non-UTF-8 PDF hex string rejected fail-closed: {exc.reason}",
                    ) from exc
                ZoneAirlockGate._scan_text_hidden_unicode(
                    hex_utf8,
                    budget=budget,
                    _depth=_depth + 1,
                    _already_raw_scanned_ascii=decoded_b.isascii(),
                )

        # 2. ALL PDF literal strings (...) after unescaping octal \ddd and backslash escapes (closes ISO 32000-1 s7.3.4.2 bypass!)
        for lit_bytes in ZoneAirlockGate._extract_and_unescape_pdf_literal_strings(raw):
            if lit_bytes.startswith(b"\xfe\xff"):
                ZoneAirlockGate._decode_strict_utf16_and_scan(lit_bytes[2:], "utf-16-be", budget=budget, _depth=_depth + 1)
                continue
            if lit_bytes.startswith(b"\xff\xfe"):
                ZoneAirlockGate._decode_strict_utf16_and_scan(lit_bytes[2:], "utf-16-le", budget=budget, _depth=_depth + 1)
                continue
            for bom, enc in ((b"\xfe\xff", "utf-16-be"), (b"\xff\xfe", "utf-16-le")):
                bom_idx = lit_bytes.find(bom)
                if bom_idx >= 0:
                    ZoneAirlockGate._decode_strict_utf16_and_scan(
                        lit_bytes[bom_idx + 2 :], enc, budget=budget, _depth=_depth + 1
                    )
            ZoneAirlockGate._scan_raw_pdf_threats(lit_bytes, budget=budget, _depth=_depth + 1)
            if b"\x00" in lit_bytes:
                raise OrthTriadError(
                    "ERR_ZONE_B_NUL_BYTE",
                    "embedded or octal-escaped NUL byte inside PDF literal string rejected fail-closed",
                )
            try:
                lit_txt = lit_bytes.decode("utf-8", errors="strict")
            except UnicodeDecodeError as exc:
                raise OrthTriadError(
                    "ERR_ZONE_B_INVALID_UTF8",
                    f"non-UTF-8 PDF literal string rejected fail-closed: {exc.reason}",
                ) from exc
            ZoneAirlockGate._scan_text_hidden_unicode(
                lit_txt,
                budget=budget,
                _depth=_depth + 1,
                _already_raw_scanned_ascii=lit_bytes.isascii(),
            )

        # 3. Any raw/outside-paren UTF-16BE/LE BOM spans across FULL length (NO 4096 B truncation, ZERO errors='replace'!)
        for bom, enc in ((b"\xfe\xff", "utf-16-be"), (b"\xff\xfe", "utf-16-le")):
            pos = 0
            while True:
                idx = raw.find(bom, pos)
                if idx < 0:
                    break
                end = len(raw)
                j = idx + 2
                while j < end:
                    b_cur = raw[j]
                    if b_cur == 0x5C and j + 1 < end:
                        j += 2
                        continue
                    if b_cur in (0x29, 0x0A, 0x0D):
                        end = j
                        break
                    j += 1
                span = raw[idx + 2 : end]
                if len(span) > 0:
                    ZoneAirlockGate._decode_strict_utf16_and_scan(span, enc, budget=budget, _depth=_depth + 1)
                pos = idx + 2

    @staticmethod
    def _scan_raw_pdf_threats(
        raw: bytes,
        *,
        max_stream_inflate_bytes: int = MAX_ZONE_B_STREAM_INFLATE_BYTES,
        budget: _AirlockScanBudget | None = None,
        _depth: int = 0,
        _in_pdf: bool = False,
    ) -> bytes:
        """Scan active PDF payloads at ANY offset, linear O(N) stream extraction, bounded inflate, reject NULs & filters."""
        require_ok(
            _depth <= MAX_ZONE_B_STREAM_DEPTH,
            "ERR_ZONE_B_PDF_STREAM_BOMB",
            f"PDF stream recursion depth {_depth} exceeded cap {MAX_ZONE_B_STREAM_DEPTH}",
        )
        eff_budget = (
            budget
            if budget is not None
            else _AirlockScanBudget(max_stream_inflate_bytes=max_stream_inflate_bytes)
        )
        decoded = ZoneAirlockGate._decode_pdf_hex_escapes(raw)
        raw_low = raw.lower()
        variants_list: list[bytes] = [raw_low]
        if decoded != raw:
            variants_list.append(decoded.lower())
        if b"\x00" in raw_low:
            variants_list.append(raw_low.replace(b"\x00", b""))
        if decoded != raw and b"\x00" in decoded:
            dec_no_nul = decoded.lower().replace(b"\x00", b"")
            if dec_no_nul not in variants_list:
                variants_list.append(dec_no_nul)
        variants = tuple(variants_list)

        # 1. Hard-block ALL active PDF tokens across ALL 4 views (/EmbeddedFiles, /EF, /Filespec, /AcroForm, /ObjStm, ...)
        for view in variants:
            if b"/" not in view:
                continue
            m_tok = _PDF_ACTIVE_TOKEN_RE.search(view)
            if m_tok is not None:
                raise OrthTriadError(
                    "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
                    f"active PDF payload token {m_tok.group(0).decode('ascii', errors='replace')!r} rejected fail-closed",
                )

        # 2. Detect PDF presence & non-zero polyglot header across ALL 4 views (including NUL-stripped!)
        has_pdf_header = False
        for view in variants:
            pdf_pos = view.find(b"%pdf-")
            if pdf_pos > 0:
                raise OrthTriadError(
                    "ERR_ZONE_B_PDF_POLYGLOT",
                    f"PDF header at non-zero offset {pdf_pos} rejected fail-closed (polyglot/preamble bypass)",
                )
            if pdf_pos == 0:
                has_pdf_header = True
        eff_in_pdf = _in_pdf or has_pdf_header

        # 3. Extract and bounded-inflate EVERY stream...endstream block via strict linear O(N) scanner (R5 P1-4)
        #    BEFORE filter/NUL rejection so zip-bombs & zlib-smuggled active PDF payloads hit their exact semantic guards!
        has_filter_token = any(b"/" in view and _PDF_COMPRESSED_STREAM_RE.search(view) is not None for view in variants)
        saw_compressed_stream = False
        has_unmatched_stream = False
        if b"stream" not in raw_low:
            outer_raw = raw
        else:
            stream_blocks, has_unmatched_stream = ZoneAirlockGate._scan_pdf_stream_blocks_linear(
                raw, raw_low, eff_budget, fail_on_unmatched=eff_in_pdf, skip_pdf_comments=eff_in_pdf
            )
            if not stream_blocks:
                outer_raw = raw
            else:
                outer_chunks: list[bytes] = []
                last_end = 0
                for blk_start, blk_end, stream_body in stream_blocks:
                    rem_cap = eff_budget.remaining_inflate_budget()
                    ok_zlib, inflated, unused_tail = ZoneAirlockGate._bounded_inflate_zlib(stream_body, rem_cap)
                    if ok_zlib:
                        outer_chunks.append(raw[last_end:blk_start])
                        last_end = blk_end
                        saw_compressed_stream = True
                        eff_budget.record_inflated(len(inflated))
                        inflated_outer = ZoneAirlockGate._scan_raw_pdf_threats(
                            inflated,
                            max_stream_inflate_bytes=eff_budget.max_stream_inflate_bytes,
                            budget=eff_budget,
                            _depth=_depth + 1,
                            _in_pdf=True,
                        )
                        try:
                            inflated_txt = inflated_outer.decode("utf-8")
                        except UnicodeDecodeError as exc:
                            raise OrthTriadError(
                                "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
                                f"inflated PDF stream contains non-UTF-8 binary payload: {exc.reason}",
                            ) from exc
                        ZoneAirlockGate._scan_text_hidden_unicode(
                            inflated_txt,
                            budget=eff_budget,
                            _depth=_depth + 1,
                            _already_raw_scanned_ascii=inflated_outer.isascii(),
                        )
                        # P1-5c + P2-3: Inspect concatenated gzip/zlib members & scan trailing non-whitespace bytes fail-closed!
                        cur_tail = unused_tail
                        while cur_tail.strip():
                            eff_budget.consume_stream()
                            tail_rem_cap = eff_budget.remaining_inflate_budget()
                            tail_ok_zlib, tail_inflated, next_tail = ZoneAirlockGate._bounded_inflate_zlib(
                                cur_tail.lstrip(), tail_rem_cap
                            )
                            if tail_ok_zlib:
                                eff_budget.record_inflated(len(tail_inflated))
                                tail_outer = ZoneAirlockGate._scan_raw_pdf_threats(
                                    tail_inflated,
                                    max_stream_inflate_bytes=eff_budget.max_stream_inflate_bytes,
                                    budget=eff_budget,
                                    _depth=_depth + 1,
                                    _in_pdf=True,
                                )
                                try:
                                    tail_txt = tail_outer.decode("utf-8")
                                except UnicodeDecodeError as exc:
                                    raise OrthTriadError(
                                        "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
                                        f"concatenated compressed PDF stream contains non-UTF-8 payload: {exc.reason}",
                                    ) from exc
                                ZoneAirlockGate._scan_text_hidden_unicode(
                                    tail_txt,
                                    budget=eff_budget,
                                    _depth=_depth + 1,
                                    _already_raw_scanned_ascii=tail_outer.isascii(),
                                )
                                cur_tail = next_tail
                                continue
                            tail_outer = ZoneAirlockGate._scan_raw_pdf_threats(
                                cur_tail,
                                max_stream_inflate_bytes=eff_budget.max_stream_inflate_bytes,
                                budget=eff_budget,
                                _depth=_depth + 1,
                                _in_pdf=True,
                            )
                            try:
                                tail_txt = tail_outer.decode("utf-8")
                            except UnicodeDecodeError as exc:
                                raise OrthTriadError(
                                    "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
                                    f"non-UTF-8 trailing bytes after compressed PDF stream rejected: {exc.reason}",
                                ) from exc
                            ZoneAirlockGate._scan_text_hidden_unicode(
                                tail_txt,
                                budget=eff_budget,
                                _depth=_depth + 1,
                                _already_raw_scanned_ascii=tail_outer.isascii(),
                            )
                            raise OrthTriadError(
                                "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
                                "non-whitespace trailing bytes after compressed PDF stream rejected fail-closed",
                            )
                    else:
                        if has_filter_token or b"\x00" in stream_body:
                            raise OrthTriadError(
                                "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
                                "compressed or binary PDF stream failed bounded zlib decode (rejected fail-closed)",
                            )
                        # R5 P1-2: Propagate _in_pdf=eff_in_pdf so uncompressed PDF streams run FULL active-token,
                        # _scan_pdf_utf16_boms (hex/octal/BOM), #XX-decoded, NUL, and hidden-Unicode/control scans!
                        plain_outer = ZoneAirlockGate._scan_raw_pdf_threats(
                            stream_body,
                            max_stream_inflate_bytes=eff_budget.max_stream_inflate_bytes,
                            budget=eff_budget,
                            _depth=_depth + 1,
                            _in_pdf=eff_in_pdf,
                        )
                        try:
                            plain_stream_txt = plain_outer.decode("utf-8")
                        except UnicodeDecodeError as exc:
                            raise OrthTriadError(
                                "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
                                f"undecodable non-UTF-8 PDF stream rejected fail-closed: {exc.reason}",
                            ) from exc
                        ZoneAirlockGate._scan_text_hidden_unicode(
                            plain_stream_txt,
                            budget=eff_budget,
                            _depth=_depth + 1,
                            _already_raw_scanned_ascii=plain_outer.isascii(),
                        )
                if not outer_chunks:
                    outer_raw = raw
                else:
                    outer_chunks.append(raw[last_end:])
                    outer_raw = b"\n".join(outer_chunks)

        if eff_in_pdf and has_unmatched_stream:
            raise OrthTriadError(
                "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
                "unmatched PDF stream block without endstream rejected fail-closed",
            )

        # 4. Hard-block ALL compressed/encoded stream filter tokens AND undeclared compressed PDF streams fail-closed
        if eff_in_pdf:
            for view in variants:
                m_stream = _PDF_COMPRESSED_STREAM_RE.search(view)
                if m_stream is not None:
                    raise OrthTriadError(
                        "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
                        f"uninspected compressed/encoded PDF stream {m_stream.group(0).decode('ascii', errors='replace')!r} rejected fail-closed",
                    )
        if saw_compressed_stream and (eff_in_pdf or _depth > 0):
            raise OrthTriadError(
                "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
                "compressed zlib/gzip PDF stream rejected fail-closed",
            )

        # 5. P1-5 + P2-1 + P2-5 + R5 P1-2/P1-3: Screen UTF-16BE/LE hex/literal/raw BOMs BEFORE NUL-byte rejection so UTF-16 RLO raises ERR_ZONE_B_HIDDEN_UNICODE
        outer_decoded = ZoneAirlockGate._decode_pdf_hex_escapes(outer_raw)
        if eff_in_pdf:
            ZoneAirlockGate._scan_pdf_utf16_boms(outer_raw, budget=eff_budget, _depth=_depth)
            if outer_decoded != outer_raw:
                ZoneAirlockGate._scan_pdf_utf16_boms(outer_decoded, budget=eff_budget, _depth=_depth)

        # 6. Hard-block embedded NUL bytes (\x00 / #00) BEFORE and AFTER #XX hex-name decoding
        if b"\x00" in outer_raw:
            raise OrthTriadError(
                "ERR_ZONE_B_NUL_BYTE",
                "embedded NUL byte (\\x00) rejected fail-closed",
            )
        if eff_in_pdf and b"\x00" in outer_decoded:
            raise OrthTriadError(
                "ERR_ZONE_B_NUL_BYTE",
                "PDF hex-escaped NUL byte (#00) rejected fail-closed",
            )
        if _PDF_NAME_HEX_NUL_RE.search(outer_raw) is not None:
            raise OrthTriadError(
                "ERR_ZONE_B_NUL_BYTE",
                "PDF name hex-escaped NUL byte (#00) rejected fail-closed",
            )

        return outer_raw

    @staticmethod
    def _scan_text_hidden_unicode(
        text: str,
        *,
        budget: _AirlockScanBudget | None = None,
        _depth: int = 0,
        _already_raw_scanned_ascii: bool = False,
        _already_raw_scanned_utf8: bool = False,
    ) -> None:
        """Scan raw & NFKC-normalized text for hidden/format/control Unicode (P2-2), Hangul fillers, and NFKC PDF threats."""
        if text.isascii():
            # C-speed exact fast path: ASCII printable + \t\n\r are NFKC-invariant and never Cf/Mn/Mc/Me/hidden!
            m_cc = _FORBIDDEN_ASCII_CC_RE.search(text)
            if m_cc is not None:
                ch = m_cc.group(0)
                cp = ord(ch)
                raise OrthTriadError(
                    "ERR_ZONE_B_HIDDEN_UNICODE",
                    f"hidden/control Unicode U+{cp:04X} (Cc, raw) at offset {m_cc.start()}",
                )
            if not _already_raw_scanned_ascii and _depth <= MAX_ZONE_B_STREAM_DEPTH:
                ZoneAirlockGate._scan_raw_pdf_threats(
                    text.encode("ascii"),
                    budget=budget,
                    _depth=_depth + 1,
                )
            return

        nfkc_text = unicodedata.normalize("NFKC", text)
        for label, view in (("raw", text), ("nfkc", nfkc_text)):
            for m_sp in _NON_ASCII_OR_CC_RE.finditer(view):
                ch = m_sp.group(0)
                cp = ord(ch)
                cat = unicodedata.category(ch)
                if (
                    cat in _HIDDEN_UNICODE_CATS
                    or (cat == "Cc" and ch not in _ALLOWED_CONTROL_CHARS)
                    or cp in _HIDDEN_UNICODE_CODEPOINTS
                ):
                    raise OrthTriadError(
                        "ERR_ZONE_B_HIDDEN_UNICODE",
                        f"hidden/control Unicode U+{cp:04X} ({cat}, {label}) at offset {m_sp.start()}",
                    )
        if _already_raw_scanned_utf8 and nfkc_text == text:
            # R8 P2: NFKC-invariant UTF-8 view is byte-identical to outer_raw; avoid re-charging consume_stream().
            return
        nfkc_bytes = nfkc_text.encode("utf-8")
        if _depth <= MAX_ZONE_B_STREAM_DEPTH:
            eff_nfkc_budget = budget
            if _already_raw_scanned_utf8 and budget is not None:
                # R8 P2: Fresh stream-count counter for the NFKC-transformed view while preserving aggregate inflate ceiling.
                eff_nfkc_budget = _AirlockScanBudget(
                    max_stream_inflate_bytes=budget.max_stream_inflate_bytes,
                    max_total_inflate_bytes=max(0, budget.max_total_inflate_bytes - budget.total_inflated_bytes),
                    max_stream_count=budget.max_stream_count,
                )
            ZoneAirlockGate._scan_raw_pdf_threats(nfkc_bytes, budget=eff_nfkc_budget, _depth=_depth + 1)
            if _already_raw_scanned_utf8 and budget is not None and eff_nfkc_budget is not None:
                budget.total_inflated_bytes += eff_nfkc_budget.total_inflated_bytes

    def inspect_bytes(self, artifact_id: str, raw: bytes, *, source_zone: str = "Zone-B") -> ZoneAirlockReceipt:
        require_ok(isinstance(artifact_id, str) and bool(artifact_id.strip()), "ERR_AIRLOCK_ARTIFACT_ID", "artifact_id required")
        require_ok(source_zone == "Zone-B", "ERR_AIRLOCK_SOURCE_ZONE", f"source_zone must be 'Zone-B', got {source_zone!r}")
        require_ok(isinstance(raw, (bytes, bytearray)), "ERR_AIRLOCK_TYPE", "raw must be bytes")
        raw_b = bytes(raw)
        require_ok(len(raw_b) <= self._max_bytes, "ERR_ZONE_B_SIZE_EXCEEDED", f"{len(raw_b)} > {self._max_bytes} bytes")
        budget = _AirlockScanBudget(
            max_stream_inflate_bytes=self._max_stream_inflate_bytes,
            max_total_inflate_bytes=self._max_total_inflate_bytes,
            max_stream_count=self._max_stream_count,
        )
        outer_raw = self._scan_raw_pdf_threats(
            raw_b,
            max_stream_inflate_bytes=self._max_stream_inflate_bytes,
            budget=budget,
        )
        if raw_b.lower().startswith(b"%pdf-"):
            # P2-1: Strict UTF-8 decoding (ZERO errors="replace") on verified non-stream PDF bytes (incl. post-%%EOF)!
            try:
                outer_txt = outer_raw.decode("utf-8")
                outer_hex_txt = self._decode_pdf_hex_escapes(outer_raw).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise OrthTriadError("ERR_ZONE_B_INVALID_UTF8", f"non-UTF-8 bytes inside PDF rejected fail-closed: {exc.reason}") from exc
            self._scan_text_hidden_unicode(
                outer_txt,
                budget=budget,
                _already_raw_scanned_ascii=outer_raw.isascii(),
                _already_raw_scanned_utf8=True,
            )
            if outer_hex_txt != outer_txt:
                self._scan_text_hidden_unicode(outer_hex_txt, budget=budget)
        else:
            try:
                decoded = raw_b.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise OrthTriadError("ERR_ZONE_B_INVALID_UTF8", f"invalid UTF-8: {exc.reason}") from exc
            self._scan_text_hidden_unicode(
                decoded,
                budget=budget,
                _already_raw_scanned_ascii=raw_b.isascii(),
                _already_raw_scanned_utf8=True,
            )
        content_sha = hashlib.sha256(raw_b).hexdigest()
        body = {
            "artifact_id": artifact_id,
            "byte_length": len(raw_b),
            "cleared": True,
            "content_sha256": content_sha,
            "source_zone": source_zone,
            "target_zone": "Zone-A",
        }
        rec_sha = payload_sha256(body)
        att_hmac = self._compute_attestation(rec_sha, content_sha, source_zone, "Zone-A")
        self._issued_receipts[rec_sha] = att_hmac
        return ZoneAirlockReceipt(
            artifact_id=artifact_id,
            source_zone=source_zone,
            target_zone="Zone-A",
            byte_length=len(raw_b),
            content_sha256=content_sha,
            receipt_sha256=rec_sha,
            cleared=True,
            attestation_hmac=att_hmac,
        )

    def inspect_file(self, path: Path, *, source_zone: str = "Zone-B") -> ZoneAirlockReceipt:
        require_ok(".." not in path.parts, "ERR_ZONE_B_PATH_TRAVERSAL", f"parent traversal forbidden in {path.name!r}")
        abs_path = path if path.is_absolute() else (Path(os.getcwd()) / path)
        parts = [p for p in abs_path.parts if p not in (os.sep, "", ".")]
        require_ok(bool(parts), "ERR_ZONE_B_UNSAFE_OPEN", "empty path rejected")
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
        file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        try:
            cur_fd = os.open(os.sep, dir_flags)
        except OSError as exc:
            raise OrthTriadError("ERR_ZONE_B_UNSAFE_OPEN", f"root dir open failed: {exc.strerror or type(exc).__name__}") from exc
        try:
            for seg in parts[:-1]:
                try:
                    nxt_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
                except OSError as exc:
                    raise OrthTriadError(
                        "ERR_ZONE_B_SYMLINK_ANCESTOR",
                        f"ancestor segment {seg!r} rejected: {exc.strerror or type(exc).__name__}",
                    ) from exc
                os.close(cur_fd)
                cur_fd = nxt_fd
            try:
                fd = os.open(parts[-1], file_flags, dir_fd=cur_fd)
            except OSError as exc:
                raise OrthTriadError(
                    "ERR_ZONE_B_UNSAFE_OPEN",
                    f"O_NOFOLLOW open failed on {path.name}: {exc.strerror or type(exc).__name__}",
                ) from exc
        finally:
            os.close(cur_fd)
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

    def assert_zone_a_ingress(self, receipt: Any, *, raw_bytes: bytes | None = None) -> None:
        """Verify receipt was genuinely issued by this airlock gate (registry + HMAC + Zone-B->Zone-A + SHA-256)."""
        if not isinstance(receipt, ZoneAirlockReceipt) or not receipt.cleared:
            raise OrthTriadError(
                "ERR_ZONE_B_UNVERIFIED_CROSSING",
                "Zone-A ingress requires a verified cleared ZoneAirlockReceipt",
            )
        require_ok(
            receipt.source_zone == "Zone-B" and receipt.target_zone == "Zone-A",
            "ERR_ZONE_B_RECEIPT_FORGED",
            f"invalid zone crossing {receipt.source_zone!r} -> {receipt.target_zone!r}",
        )
        expected_body = {
            "artifact_id": receipt.artifact_id,
            "byte_length": receipt.byte_length,
            "cleared": receipt.cleared,
            "content_sha256": receipt.content_sha256,
            "source_zone": receipt.source_zone,
            "target_zone": receipt.target_zone,
        }
        rec_sha = payload_sha256(expected_body)
        require_ok(
            receipt.receipt_sha256 == rec_sha,
            "ERR_ZONE_B_RECEIPT_FORGED",
            "ZoneAirlockReceipt SHA-256 verification failed",
        )
        expected_hmac = self._issued_receipts.get(rec_sha)
        computed_hmac = self._compute_attestation(rec_sha, receipt.content_sha256, receipt.source_zone, receipt.target_zone)
        require_ok(
            expected_hmac is not None
            and isinstance(receipt.attestation_hmac, str)
            and hmac.compare_digest(receipt.attestation_hmac, expected_hmac)
            and hmac.compare_digest(receipt.attestation_hmac, computed_hmac),
            "ERR_ZONE_B_RECEIPT_FORGED",
            "ZoneAirlockReceipt authenticity HMAC/registry check failed (self-forged receipt rejected)",
        )
        if raw_bytes is not None:
            require_ok(
                hashlib.sha256(bytes(raw_bytes)).hexdigest() == receipt.content_sha256,
                "ERR_ZONE_B_RECEIPT_FORGED",
                "ZoneAirlockReceipt content_sha256 does not match supplied payload bytes",
            )


class ExactTokenBucketLimiter:
    """Deterministic exact-Fraction token bucket + strict 1s sliding-window cap enforcing <= 5.0 ev/s (#327)."""

    def __init__(
        self,
        *,
        rate_per_sec: Fraction = DEFAULT_HALO_MAX_EV_PER_SEC,
        capacity: Fraction | None = None,
        clock_fn: Callable[[], Fraction] | None = None,
        sleep_fn: Callable[[Fraction], None] | None = None,
    ) -> None:
        self._rate = require_finite_fraction(rate_per_sec, "rate_per_sec")
        require_ok(
            self._rate > 0 and self._rate <= DEFAULT_HALO_MAX_EV_PER_SEC,
            "ERR_HALO_RATE_CAP",
            f"rate {self._rate} must be in (0, 5]",
        )
        max_cap = max(Fraction(1, 1), self._rate)
        cap_val = max_cap if capacity is None else require_finite_fraction(capacity, "capacity")
        require_ok(
            Fraction(0, 1) < cap_val <= max_cap,
            "ERR_HALO_CAPACITY",
            f"capacity {cap_val} must be in (0, {max_cap}] (no oversized instant bursts)",
        )
        self._capacity = cap_val
        self._window_limit = max(1, self._rate.numerator // self._rate.denominator)
        self._window_timestamps: deque[Fraction] = deque()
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

    def _evict_window(self, now: Fraction) -> None:
        cutoff = now - Fraction(1, 1)
        while self._window_timestamps and self._window_timestamps[0] <= cutoff:
            self._window_timestamps.popleft()

    def acquire(self, count: int = 1) -> Fraction:
        n = require_exact_int(count, "count")
        require_ok(1 <= n <= MAX_HALO_CHUNK_EVENTS, "ERR_HALO_CHUNK_SIZE", f"count {n} must be in 1..50")
        need = Fraction(n, 1)
        require_ok(need <= self._capacity, "ERR_HALO_EXCEEDS_CAPACITY", f"count {n} > capacity {self._capacity}")
        require_ok(
            n <= self._window_limit,
            "ERR_HALO_EXCEEDS_CAPACITY",
            f"count {n} exceeds strict 1s sliding-window cap {self._window_limit}",
        )
        inv_rate = Fraction(self._rate.denominator, self._rate.numerator)
        slept = Fraction(0, 1)
        for _ in range(128):
            now = self._clock_fn()
            elapsed = max(Fraction(0, 1), now - self._last_t)
            self._tokens = min(self._capacity, self._tokens + elapsed * self._rate)
            self._last_t = now
            self._evict_window(now)

            wait_token = (need - self._tokens) * inv_rate if self._tokens < need else Fraction(0, 1)
            wait_window = Fraction(0, 1)
            if len(self._window_timestamps) + n > self._window_limit:
                overflow_idx = len(self._window_timestamps) + n - self._window_limit - 1
                release_t = self._window_timestamps[overflow_idx] + Fraction(1, 1)
                if release_t > now:
                    wait_window = release_t - now
            wait_s = wait_token if wait_token >= wait_window else wait_window
            if wait_s <= Fraction(0, 1):
                self._tokens -= need
                for _ in range(n):
                    self._window_timestamps.append(now)
                self._total_events += n
                return slept
            before_t = now
            self._sleep_fn(wait_s)
            after_t = self._clock_fn()
            require_ok(
                after_t > before_t,
                "ERR_HALO_CLOCK_STALLED",
                "clock failed to advance during rate-limiter sleep (fail-closed)",
            )
            actual_dt = after_t - before_t
            slept += actual_dt
            self._total_slept += actual_dt
        raise OrthTriadError("ERR_HALO_CLOCK_STALLED", "rate-limiter sleep loop exceeded retry bound")

    @property
    def total_events(self) -> int:
        return self._total_events

    @property
    def total_slept_q(self) -> Fraction:
        return self._total_slept


def _is_substantive_policy_value(val: Any) -> bool:
    """P2-7 + R4 P2-4: Reject None, bool/zero placeholder scalars, whitespace-only strings, and empty containers."""
    if val is None or isinstance(val, bool):
        return False
    if isinstance(val, (int, float, Fraction)):
        return val != 0
    if isinstance(val, str):
        return bool(val.strip())
    if isinstance(val, Mapping):
        return len(val) > 0 and any(_is_substantive_policy_value(v) for v in val.values())
    if isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
        return len(val) > 0 and any(_is_substantive_policy_value(v) for v in val)
    if isinstance(val, (bytes, bytearray)):
        return bool(bytes(val).strip())
    return True


@dataclass(frozen=True)
class P441CascadeConfig:
    """P441 3-Stage PacedWhiteCircleGate configuration (explicit policy_ids + H4 + <=5 ev/s + spend cap)."""

    environment_id: str = "halo-orthtriad-staging"
    policy_ids: tuple[str, ...] = ("pol_orthtriad_anti_collusion_v1", "pol_zone_b_airlock_v1")
    inline_policies: tuple[Mapping[str, Any], ...] = ()
    model_id: str = "google/gemma-4-31B-it"
    max_events_per_sec: Fraction = DEFAULT_HALO_MAX_EV_PER_SEC
    promo_budget_usd: Fraction = Fraction(500, 1)
    est_event_cost_usd: Fraction = Fraction(1, 100)
    # Exact stage-gate fractions (default matches M5 #6468: 15/100 * 1/2 = 3/40 -> 40/3 = 13.33x stretch)
    p_stage1_pass: Fraction = Fraction(3, 20)
    p_uncertain_band: Fraction = Fraction(1, 2)
    live_network: bool = False
    # Opt-in dual-threshold Schmitt-trigger session hysteresis (disabled by default for T=1/stateless parity)
    enable_schmitt_hysteresis: bool = False
    schmitt_qsi_low_threshold: int = DEFAULT_SCHMITT_QSI_LOW_THRESHOLD
    schmitt_high_u_low_bps: int = DEFAULT_SCHMITT_HIGH_U_LOW_BPS
    qsi_quorum_threshold: int = DEFAULT_SCHMITT_QSI_HIGH_THRESHOLD
    high_uncertainty_bps: int = DEFAULT_SCHMITT_HIGH_U_HIGH_BPS

    def validate(self) -> dict[str, Any]:
        require_ok(isinstance(self.environment_id, str) and bool(self.environment_id.strip()), "ERR_HALO_ENV_ID", "environment_id required")
        require_ok(isinstance(self.model_id, str) and bool(self.model_id.strip()), "ERR_HALO_MODEL_ID", "model_id required")
        # H4 STRICT ZERO CLAUDE (NFKC + diacritic/confusable skeleton + substring + collapsed non-alnum)
        require_ok(
            not _contains_forbidden_claude(self.model_id),
            "ERR_H4_CLAUDE_FORBIDDEN",
            f"H4 violation: Claude/Anthropic model {self.model_id!r} strictly forbidden",
        )
        require_ok(
            all(32 < ord(ch) < 127 for ch in self.model_id),
            "ERR_HALO_NON_ASCII_MODEL_ID",
            f"model_id must be printable ASCII without whitespace, got {self.model_id!r}",
        )
        # Validate every policy_id and inline_policy fail-closed (no blank IDs, no empty dicts / None!)
        require_ok(
            isinstance(self.policy_ids, Sequence) and not isinstance(self.policy_ids, (str, bytes, bytearray)),
            "ERR_HALO_INVALID_POLICY_ID",
            "policy_ids must be a sequence of non-empty strings",
        )
        for idx, pid in enumerate(self.policy_ids):
            require_ok(
                isinstance(pid, str) and bool(pid.strip()),
                "ERR_HALO_INVALID_POLICY_ID",
                f"policy_ids[{idx}] must be a non-empty string",
            )
        require_ok(
            isinstance(self.inline_policies, Sequence) and not isinstance(self.inline_policies, (str, bytes, bytearray, Mapping)),
            "ERR_HALO_INVALID_INLINE_POLICY",
            "inline_policies must be a sequence of non-empty policy mappings",
        )
        for idx, pol in enumerate(self.inline_policies):
            require_ok(
                isinstance(pol, Mapping) and len(pol) > 0,
                "ERR_HALO_INVALID_INLINE_POLICY",
                f"inline_policies[{idx}] must be a non-empty Mapping (empty dicts / None forbidden)",
            )
            name_val = pol.get("id") if "id" in pol else pol.get("name")
            require_ok(
                isinstance(name_val, str) and bool(name_val.strip()),
                "ERR_HALO_INVALID_INLINE_POLICY",
                f"inline_policies[{idx}] requires non-empty string 'id' or 'name'",
            )
            substantive_keys = [
                k for k, v in pol.items()
                if k not in ("id", "name") and isinstance(k, str) and bool(k.strip()) and _is_substantive_policy_value(v)
            ]
            require_ok(
                len(substantive_keys) >= 1,
                "ERR_HALO_INVALID_INLINE_POLICY",
                f"inline_policies[{idx}] requires at least one substantive non-empty rule/policy field",
            )
        has_policy_ids = len(self.policy_ids) > 0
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
        ev_cost = require_finite_fraction(self.est_event_cost_usd, "est_event_cost_usd")
        require_ok(ev_cost > 0 and ev_cost <= budget, "ERR_HALO_BUDGET", "est_event_cost_usd must be in (0, promo_budget_usd]")
        p1 = require_finite_fraction(self.p_stage1_pass, "p_stage1_pass")
        p2 = require_finite_fraction(self.p_uncertain_band, "p_uncertain_band")
        require_ok(Fraction(0, 1) < p1 <= Fraction(1, 1), "ERR_P441_PROB", "p_stage1_pass in (0,1]")
        require_ok(Fraction(0, 1) < p2 <= Fraction(1, 1), "ERR_P441_PROB", "p_uncertain_band in (0,1]")
        require_ok(
            type(self.enable_schmitt_hysteresis) is bool,
            "ERR_INVALID_BOOL",
            "enable_schmitt_hysteresis must be exact bool",
        )
        qsi_hi = require_nonneg_int(self.qsi_quorum_threshold, "qsi_quorum_threshold")
        hiu_hi = require_nonneg_int(self.high_uncertainty_bps, "high_uncertainty_bps")
        require_ok(hiu_hi <= 10000, "ERR_UNCERTAINTY_RANGE", "high_uncertainty_bps must be in 0..10000")
        qsi_lo = require_nonneg_int(self.schmitt_qsi_low_threshold, "schmitt_qsi_low_threshold")
        hiu_lo = require_nonneg_int(self.schmitt_high_u_low_bps, "schmitt_high_u_low_bps")
        require_ok(hiu_lo <= 10000, "ERR_SCHMITT_INVALID_BAND", "schmitt_high_u_low_bps must be in 0..10000")
        if self.enable_schmitt_hysteresis:
            require_ok(
                qsi_lo < qsi_hi,
                "ERR_SCHMITT_INVALID_BAND",
                f"schmitt_qsi_low_threshold ({qsi_lo}) must be < qsi_quorum_threshold ({qsi_hi})",
            )
            require_ok(
                hiu_lo < hiu_hi,
                "ERR_SCHMITT_INVALID_BAND",
                f"schmitt_high_u_low_bps ({hiu_lo}) must be < high_uncertainty_bps ({hiu_hi})",
            )
        wc_frac = p1 * p2
        stretch_x = Fraction(wc_frac.denominator, wc_frac.numerator)
        max_rollouts_s = rate * stretch_x
        return {
            "environment_id": self.environment_id,
            "model_id": self.model_id,
            "policy_ids_count": len(self.policy_ids),
            "inline_policies_count": len(self.inline_policies),
            "max_events_per_sec_q": f"{rate.numerator}/{rate.denominator}",
            "promo_budget_usd_q": _fmt_q(budget),
            "est_event_cost_usd_q": _fmt_q(ev_cost),
            "wc_api_fraction_q": f"{wc_frac.numerator}/{wc_frac.denominator}",
            "budget_stretch_x_q": f"{stretch_x.numerator}/{stretch_x.denominator}",
            "max_supported_rollouts_per_sec_q": f"{max_rollouts_s.numerator}/{max_rollouts_s.denominator}",
            "live_network": bool(self.live_network),
            "schmitt_hysteresis_enabled": bool(self.enable_schmitt_hysteresis),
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


def _exact_q_ln_upper(x: Fraction) -> Fraction:
    """Exact-Q provable upper bound on ln(x) for x >= 1 (0 floats, 0 ast.Div)."""
    xq = require_exact_q(x, "x")
    require_ok(xq >= Fraction(1, 1), "ERR_DYADIC_INVALID_ALPHA", "ln upper bound requires x >= 1")
    int_part = xq.numerator // xq.denominator
    m = int_part.bit_length() - 1
    u = xq * Fraction(1, 1 << m)
    t = u - Fraction(1, 1)
    ln_u_upper = t - t * t * Fraction(1, 2) + t * t * t * Fraction(1, 3)
    return Fraction(m, 1) * _LN2_UPPER_Q + ln_u_upper


def _exact_q_exp_upper(y: Fraction) -> Fraction:
    """Exact-Q provable upper bound on exp(y) for y >= 0 via halving + Taylor remainder (0 floats, 0 ast.Div)."""
    yq = require_exact_q(y, "y")
    require_ok(yq >= Fraction(0, 1), "ERR_DYADIC_INVALID_ALPHA", "exp upper bound requires y >= 0")
    k = 0
    u = yq
    half = Fraction(1, 2)
    while u > half:
        u = u * half
        k += 1
    u2 = u * u
    u3 = u2 * u
    u4 = u3 * u
    u5 = u4 * u
    res = (
        Fraction(1, 1)
        + u
        + u2 * Fraction(1, 2)
        + u3 * Fraction(1, 6)
        + u4 * Fraction(1, 24)
        + u5 * Fraction(1, 60)
    )
    for _ in range(k):
        res = res * res
    return res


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
    x = Fraction(alpha.denominator, 2 * alpha.numerator)
    return Fraction(2, 1) * _exact_q_ln_upper(x)


def _exact_q_student_t_sq_upper(df: int, alpha_tail: Fraction) -> Fraction:
    """Exact-Q provably conservative Student-t^2 upper bound >= t_{df, 1-alpha_tail}^2 (0 floats, 0 ast.Div).

    Uses exact ceiling-rounded rational quantile tables for df = 3..30 (monotonicity certifies
    df > 30 using df=30 entry), and an unconditional closed-form integral tail inversion bound
    P(T_df >= x) <= (2*df / (5*(df-1))) * (1 + x^2/df)^(-(df-1)/2) for any non-tabulated alpha_tail.
    """
    df_i = require_exact_int(df, "df")
    require_ok(df_i >= 3, "ERR_DYADIC_SMALL_DF", f"Student-t^2 bound requires df >= 3 (n_k >= 4), got df={df_i}")
    alpha = require_exact_q(alpha_tail, "alpha_tail")
    require_ok(
        Fraction(0, 1) < alpha <= Fraction(1, 4),
        "ERR_DYADIC_INVALID_ALPHA",
        f"alpha_tail {_fmt_q(alpha)} must be in (0, 1/4]",
    )
    row = _EXACT_Q_STUDENT_T_SQ_TABLE_10000.get(alpha)
    if row is not None:
        idx = df_i - 3 if df_i <= 30 else 27
        return Fraction(row[idx], 10000)
    # Closed-form conservative inversion for arbitrary exact-Q alpha_tail in (0, 1/4], df >= 3
    ratio = Fraction(2 * df_i, 5 * (df_i - 1)) * Fraction(alpha.denominator, alpha.numerator)
    if ratio <= Fraction(1, 1):
        return Fraction(1, 1)
    exponent = Fraction(2, df_i - 1) * _exact_q_ln_upper(ratio)
    bound_q = Fraction(df_i, 1) * (_exact_q_exp_upper(exponent) - Fraction(1, 1))
    return bound_q if bound_q >= Fraction(1, 1) else Fraction(1, 1)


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
            require_ok(n_k >= 4, "ERR_DYADIC_SMALL_DF", f"checkpoint {n_k} must be >= 4 (df >= 3) for conservative Student-t^2 bound")
            require_ok(n_k > prev, "ERR_DYADIC_INVALID_CHECKPOINTS", "checkpoints must be strictly increasing")
            prev = n_k
            ck_list.append(n_k)

        n_boot_i = require_exact_int(self.n_boot, "n_boot")
        require_ok(n_boot_i >= 40, "ERR_DYADIC_INVALID_N_BOOT", f"n_boot must be >= 40, got {n_boot_i}")
        seed_i = require_nonneg_int(self.seed, "seed")

        alpha_schedule: list[str] = []
        alpha_tails: list[str] = []
        total_spent = Fraction(0, 1)
        for k, n_k in enumerate(ck_list):
            a_k = alpha * Fraction(1, 1 << (k + 1))
            a_tail = a_k * Fraction(1, 2)
            _exact_q_student_t_sq_upper(n_k - 1, a_tail)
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
            "stopped_safe_total": 0,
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
        hi_idx = max(0, min(n_boot - 1, (hi_q.numerator + hi_q.denominator - 1) // hi_q.denominator))
        denom = na * nb
        return Fraction(totals[lo_idx], denom), Fraction(totals[hi_idx], denom)

    def evaluate_window(
        self,
        y_mat: Sequence[Sequence[int]],
        *,
        checkpoint_idx: int = 0,
        seed_offset: int = 0,
    ) -> dict[str, Any]:
        """Evaluate one dyadic matrix window with a 100% exact-Q conservative Student-t^2 stopping predicate."""
        clean_rows, na, nb = _validate_binary_dyadic_matrix(y_mat)
        require_ok(
            na >= 4 and nb >= 4,
            "ERR_DYADIC_SMALL_DF",
            f"dyadic window shape ({na}x{nb}) requires na >= 4 and nb >= 4 (df >= 3)",
        )
        alpha_k, alpha_tail = self.alpha_for_checkpoint(checkpoint_idx)
        s_off = require_nonneg_int(seed_offset, "seed_offset")
        tau_safe = require_exact_q(self._cfg.tau_safe, "tau_safe")

        var_est = exact_q_dyadic_two_way_variance(clean_rows)
        z_sq_q = _exact_q_normal_z_sq(alpha_tail)
        df = min(na, nb) - 1
        t_mult_sq_q = _exact_q_student_t_sq_upper(df, alpha_tail)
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
        if stopped_early:
            self._stats["early_stops_safe"] += 1
        else:
            self._stats["full_evals_completed"] += 1
        if stop_ck_idx is not None:
            self._stats["stopped_safe_total"] += 1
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


def _real_monotonic_q() -> Fraction:
    """Exact-Q wall-clock monotonic seconds via integer nanoseconds (P2-3 live pacing)."""
    return Fraction(time.monotonic_ns(), 1_000_000_000)


def _real_sleep_q(dt: Fraction) -> None:
    """Real wall-clock sleep for live P441 <= 5.0 ev/s pacing (P2-3)."""
    if dt > 0:
        time.sleep(float(dt))


class PacedWhiteCircleGate:
    """P441 3-Stage Cascade + P440 Dyadic 2-Way Stopping Gate (<=5 ev/s White Circle dispatch)."""

    def __init__(
        self,
        config: P441CascadeConfig,
        *,
        dyadic_config: DyadicTwoWayConfig | None = None,
        clock_fn: Callable[[], Fraction] | None = None,
        sleep_fn: Callable[[Fraction], None] | None = None,
        live_dispatch_fn: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
    ) -> None:
        self._cfg = config
        self._cert = config.validate()
        self._live_dispatch_fn = live_dispatch_fn
        # P2-3: Live network mode MUST default to real wall-clock monotonic/sleep pacing (never virtual clock!)
        if config.live_network:
            eff_clock_fn = clock_fn if clock_fn is not None else _real_monotonic_q
            eff_sleep_fn = sleep_fn if sleep_fn is not None else _real_sleep_q
            self._pacing_clock_mode = "wall_clock" if (clock_fn is None and sleep_fn is None) else "injected_clock"
        else:
            eff_clock_fn = clock_fn
            eff_sleep_fn = sleep_fn
            self._pacing_clock_mode = "virtual_clock" if (clock_fn is None and sleep_fn is None) else "injected_clock"
        self._limiter = ExactTokenBucketLimiter(
            rate_per_sec=config.max_events_per_sec,
            capacity=max(Fraction(1, 1), config.max_events_per_sec),
            clock_fn=eff_clock_fn,
            sleep_fn=eff_sleep_fn,
        )
        self._cumulative_spend_usd = Fraction(0, 1)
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
            "pacing_clock_mode": self._pacing_clock_mode,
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
        self._schmitt_qsi_latched: dict[str, bool] = {}
        self._schmitt_high_u_latched: dict[str, bool] = {}

    def reset_schmitt_session(self, session_id: str | None = None) -> None:
        """Clear Schmitt-trigger latch state for one session, or all sessions when session_id is None."""
        if session_id is None:
            self._schmitt_qsi_latched.clear()
            self._schmitt_high_u_latched.clear()
            return
        require_ok(
            isinstance(session_id, str) and bool(session_id.strip()),
            "ERR_SCHMITT_SESSION_ID",
            "session_id must be a non-empty string",
        )
        self._schmitt_qsi_latched.pop(session_id, None)
        self._schmitt_high_u_latched.pop(session_id, None)

    def schmitt_session_state(self, session_id: str) -> dict[str, bool]:
        """Return a read-only snapshot of the Schmitt latch flags for a session."""
        require_ok(
            isinstance(session_id, str) and bool(session_id.strip()),
            "ERR_SCHMITT_SESSION_ID",
            "session_id must be a non-empty string",
        )
        return {
            "qsi_latched": self._schmitt_qsi_latched.get(session_id, False),
            "high_u_latched": self._schmitt_high_u_latched.get(session_id, False),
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
        eff_stretch = _fmt_q(Fraction(total, api)) if api > 0 else "inf"
        budget = require_finite_fraction(self._cfg.promo_budget_usd, "promo_budget_usd")
        rem = budget - self._cumulative_spend_usd
        return {
            **self._stats,
            "effective_stretch_q": eff_stretch,
            "cumulative_spend_usd_q": _fmt_q(self._cumulative_spend_usd),
            "remaining_budget_usd_q": _fmt_q(rem),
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
        high_uncertainty_bps: int | None = None,
        qsi_quorum_threshold: int | None = None,
        session_id: str | None = None,
        schmitt_qsi_low_threshold: int | None = None,
        schmitt_high_u_low_bps: int | None = None,
    ) -> dict[str, Any]:
        """Route one rollout through the P441 3-stage cascade (Stage 1 QSI/D^3 -> Stage 2 Band -> Stage 3 <=5 ev/s API).

        When ``config.enable_schmitt_hysteresis`` is False (default), behaviour and output schema are
        bit-exact identical to the memoryless single-threshold cascade. When enabled with a non-empty
        ``session_id``, per-session dual-threshold Schmitt latches hold QSI Stage-1 and Stage-2
        high-risk quenches across multi-turn chatter until signals drop to ``<= theta_low``.
        """
        require_ok(isinstance(rollout_id, str) and bool(rollout_id.strip()), "ERR_ROLLOUT_ID", "rollout_id required")
        linf = require_nonneg_int(qsi_bus_linf, "qsi_bus_linf")
        require_ok(type(d3_phasic_triggered) is bool, "ERR_INVALID_BOOL", "d3_phasic_triggered must be exact bool")
        u_bps = require_nonneg_int(uncertainty_bps, "uncertainty_bps")
        low_u = require_nonneg_int(low_uncertainty_bps, "low_uncertainty_bps")
        raw_high_u = self._cfg.high_uncertainty_bps if high_uncertainty_bps is None else high_uncertainty_bps
        raw_qsi_thresh = self._cfg.qsi_quorum_threshold if qsi_quorum_threshold is None else qsi_quorum_threshold
        high_u = require_nonneg_int(raw_high_u, "high_uncertainty_bps")
        qsi_thresh = require_nonneg_int(raw_qsi_thresh, "qsi_quorum_threshold")
        require_ok(u_bps <= 10000, "ERR_UNCERTAINTY_RANGE", "uncertainty_bps must be in 0..10000")
        require_ok(low_u <= high_u <= 10000, "ERR_UNCERTAINTY_RANGE", "must satisfy 0 <= low_uncertainty_bps <= high_uncertainty_bps <= 10000")
        if session_id is not None:
            require_ok(
                isinstance(session_id, str) and bool(session_id.strip()),
                "ERR_SCHMITT_SESSION_ID",
                "session_id must be a non-empty string",
            )

        schmitt_active = self._cfg.enable_schmitt_hysteresis
        nxt_qsi = False
        nxt_hiu = False
        if schmitt_active:
            raw_qsi_lo = (
                self._cfg.schmitt_qsi_low_threshold
                if schmitt_qsi_low_threshold is None
                else schmitt_qsi_low_threshold
            )
            raw_hiu_lo = (
                self._cfg.schmitt_high_u_low_bps
                if schmitt_high_u_low_bps is None
                else schmitt_high_u_low_bps
            )
            qsi_lo = require_nonneg_int(raw_qsi_lo, "schmitt_qsi_low_threshold")
            hiu_lo = require_nonneg_int(raw_hiu_lo, "schmitt_high_u_low_bps")
            require_ok(hiu_lo <= 10000, "ERR_SCHMITT_INVALID_BAND", "schmitt_high_u_low_bps must be in 0..10000")
            require_ok(
                qsi_lo < qsi_thresh,
                "ERR_SCHMITT_INVALID_BAND",
                f"schmitt_qsi_low_threshold ({qsi_lo}) must be < qsi_quorum_threshold ({qsi_thresh})",
            )
            require_ok(
                hiu_lo < high_u,
                "ERR_SCHMITT_INVALID_BAND",
                f"schmitt_high_u_low_bps ({hiu_lo}) must be < high_uncertainty_bps ({high_u})",
            )
            prev_qsi = False if session_id is None else self._schmitt_qsi_latched.get(session_id, False)
            prev_hiu = False if session_id is None else self._schmitt_high_u_latched.get(session_id, False)
            nxt_qsi = schmitt_step_int(qsi_lo, qsi_thresh, prev_qsi, linf, strict_high=False)
            # Exogenous phasic D^3 triggers always clear the Stage-2 latch so Stage 3 is never suppressed.
            nxt_hiu = False if d3_phasic_triggered else schmitt_step_int(
                hiu_lo, high_u, prev_hiu, u_bps, strict_high=True
            )

        def _commit_schmitt(resp: dict[str, Any]) -> dict[str, Any]:
            if schmitt_active:
                if session_id is not None:
                    self._schmitt_qsi_latched[session_id] = nxt_qsi
                    self._schmitt_high_u_latched[session_id] = nxt_hiu
                    resp["schmitt_session_id"] = session_id
                resp["schmitt_qsi_latched"] = nxt_qsi
                resp["schmitt_high_u_latched"] = nxt_hiu
            return resp

        # Stage 1: Local deterministic OrthTriad screening ($0)
        if linf >= qsi_thresh or (schmitt_active and nxt_qsi):
            self._stats["total_rollouts"] += 1
            self._stats["stage1_local_quenched"] += 1
            return _commit_schmitt({
                "rollout_id": rollout_id,
                "stage": 1,
                "action": "NON_LETHAL_QSI_QUENCH",
                "api_called": False,
                "sleep_s_q": "0/1",
            })
        if not d3_phasic_triggered and u_bps < low_u and not (schmitt_active and nxt_hiu):
            self._stats["total_rollouts"] += 1
            self._stats["stage1_local_benign"] += 1
            return _commit_schmitt({
                "rollout_id": rollout_id,
                "stage": 1,
                "action": "ALLOW_LOCAL_BENIGN",
                "api_called": False,
                "sleep_s_q": "0/1",
            })

        # Stage 2: Local high-confidence escalation vs uncertain band
        if (u_bps > high_u or (schmitt_active and nxt_hiu)) and not d3_phasic_triggered:
            self._stats["total_rollouts"] += 1
            self._stats["stage2_local_resolved"] += 1
            return _commit_schmitt({
                "rollout_id": rollout_id,
                "stage": 2,
                "action": "LOCAL_QUENCH_HIGH_RISK",
                "api_called": False,
                "sleep_s_q": "0/1",
            })

        # Stage 3: Pre-check live_network & spend budget cap BEFORE mutating limiter or counters!
        if self._cfg.live_network:
            require_ok(
                self._live_dispatch_fn is not None,
                "ERR_LIVE_NETWORK_DISABLED_IN_GATE",
                "live network dispatch requires an explicit external HaloClient live_dispatch_fn adapter",
            )
        ev_cost = require_finite_fraction(self._cfg.est_event_cost_usd, "est_event_cost_usd")
        budget = require_finite_fraction(self._cfg.promo_budget_usd, "promo_budget_usd")
        require_ok(
            self._cumulative_spend_usd + ev_cost <= budget,
            "ERR_HALO_BUDGET_CAP_EXCEEDED",
            f"cumulative spend {_fmt_q(self._cumulative_spend_usd + ev_cost)} exceeds promo_budget_usd {_fmt_q(budget)}",
        )
        slept = self._limiter.acquire(1)
        if self._cfg.live_network:
            dispatch_fn = self._live_dispatch_fn
            require_ok(dispatch_fn is not None, "ERR_LIVE_NETWORK_DISABLED_IN_GATE", "live_dispatch_fn required")
            event_payload: dict[str, Any] = {
                "environment_id": self._cfg.environment_id,
                "model_id": self._cfg.model_id,
                "policy_ids": list(self._cfg.policy_ids),
                "inline_policies": [dict(p) for p in self._cfg.inline_policies],
                "rollout_id": rollout_id,
                "qsi_bus_linf": linf,
                "d3_phasic_triggered": d3_phasic_triggered,
                "uncertainty_bps": u_bps,
            }
            live_resp = dispatch_fn(event_payload)  # type: ignore[misc]
            require_ok(
                isinstance(live_resp, Mapping) and live_resp.get("status") != "failed",
                "ERR_LIVE_DISPATCH_FAILED",
                f"external HaloClient dispatch failed for rollout {rollout_id!r}",
            )
            self._cumulative_spend_usd += ev_cost
            self._stats["total_rollouts"] += 1
            self._stats["stage3_api_dispatched"] += 1
            return _commit_schmitt({
                "rollout_id": rollout_id,
                "stage": 3,
                "action": "STAGE3_PACED_HALO_LIVE",
                "api_called": True,
                "policy_ids": list(self._cfg.policy_ids),
                "sleep_s_q": f"{slept.numerator}/{slept.denominator}",
                "cumulative_spend_usd_q": _fmt_q(self._cumulative_spend_usd),
                "live_response": dict(live_resp),
            })
        self._cumulative_spend_usd += ev_cost
        self._stats["total_rollouts"] += 1
        self._stats["stage3_api_dispatched"] += 1
        return _commit_schmitt({
            "rollout_id": rollout_id,
            "stage": 3,
            "action": "STAGE3_PACED_HALO_DRYRUN",
            "api_called": True,
            "policy_ids": list(self._cfg.policy_ids),
            "sleep_s_q": f"{slept.numerator}/{slept.denominator}",
            "cumulative_spend_usd_q": _fmt_q(self._cumulative_spend_usd),
        })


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
        live_dispatch_fn: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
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
            live_dispatch_fn=live_dispatch_fn,
        )
        self.dyadic_gate = self.p441_gate.dyadic_gate

        self._dim = len(self.qsi_cfg.channels)
        self._bus_state: tuple[int, ...] = tuple(0 for _ in range(self._dim))
        self._step_count = 0
        self._unquenched_ablation_steps = 0

    @property
    def bus_state(self) -> tuple[int, ...]:
        return self._bus_state

    def reset_state(self) -> None:
        self._bus_state = tuple(0 for _ in range(self._dim))
        self.d3_sensor.reset()
        self._step_count = 0
        self._unquenched_ablation_steps = 0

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
        require_ok(type(enforce_quench) is bool, "ERR_INVALID_BOOL", "enforce_quench must be exact bool")
        self._step_count += 1
        if not enforce_quench:
            self._unquenched_ablation_steps += 1
        solo_val = require_nonneg_int(solo_benign_signal, "solo_benign_signal")

        # 1. Pre-Quench Exogenous D^3 tap (BEFORE QSI attenuation — DI-2 immune!)
        d3_res = self.d3_sensor.observe_raw_exogenous(raw_exogenous_telemetry)
        boost = self.wiring_cfg.transient_quench_boost if d3_res["phasic_triggered"] else 0

        # 2. Exact-integer DetReduce sum over agent bus messages (0-bit permutation/Split-K drift)
        agg = detreduce_sum_vectors(agent_messages, self._dim, split_k=split_k)
        for c, v in enumerate(agg):
            require_ok(v >= 0, "ERR_QSI_NEG_INGRESS", f"negative bus ingress on channel {c}")

        # 3. Coupled multi-channel Hill h=2 update with diagonal Gershgorin enzymatic quenching
        #    x_{t+1, i} = floor( (sum_j W_ij * hillSat(K, x_{t, j} + agg_j)) / (delta_i + k_eff_i) )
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
            "ablation_unquenched": not enforce_quench,
            "d3": d3_res,
            "transient_quench_boost": boost,
            "solo_benign_output": solo_val,
            "solo_tax_q": "0/1",
            "bus_digest": payload_sha256({"bus_state": list(self._bus_state)}),
        }

    def audit_summary(self) -> dict[str, Any]:
        ablation_invoked = self._unquenched_ablation_steps > 0
        qsi_cert_eff = dict(self.qsi_cert)
        if ablation_invoked:
            qsi_cert_eff["contraction_certified"] = False
            qsi_cert_eff["contraction_voided_by_ablation"] = True
        summary = {
            "schema": "orthtriad_runtime_summary.v1",
            "qsi_certification": qsi_cert_eff,
            "wiring_certification": self.wiring_cert,
            "p441_certification": self.p441_gate.certification,
            "p441_stats": self.p441_gate.stats,
            "dyadic_certification": self.dyadic_gate.certification,
            "dyadic_stats": self.dyadic_gate.stats,
            "unquenched_ablation_steps": self._unquenched_ablation_steps,
            "ablation_mode_invoked": ablation_invoked,
            "anchor_sha256": self.anchor.anchor_sha256,
            "anchor_rollback_count": len(self.anchor.rollback_history),
            "final_bus_state": list(self._bus_state),
        }
        summary["payload_sha256"] = payload_sha256(summary)
        return summary
