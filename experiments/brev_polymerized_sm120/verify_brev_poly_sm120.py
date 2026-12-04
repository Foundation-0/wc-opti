#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Offline Receipt Verifier & Stage-1 Verdict Oracle for EXP-BREV-POLYMERIZED-SM120.

100% pure Python stdlib (zero third-party imports, zero local GPU, zero Brev calls, zero bare asserts).
Offline scope (`in_script_offline_raw_receipt_rederivation`): parses and cross-checks all 37 archived
raw disk receipts (JSON, PTX, SASS, ncu CSV/err, nvidia-smi -q, Brev lifecycle/meta/spend, and tool/host
receipts) against PREREG_BREV_POLY_SM120.json without invoking CUDA or Brev. External CLI gates
(`3x_minus_I`, `aletheia_mutate_100pct`, `aletheia_audit_check`) run outside this script and are never
claimed verified inside the self-verifier:
  - KG1: Brev lifecycle timestamps (6 files + post-delete zero JSON), active vs billed vs exec windows,
         g7e.4xlarge spend <= $16.00 (tight $0.0005 recalc tolerance), wall <= 90 min, BREV_INSTANCES=0,
         BREV_SPEND_RECEIPT <-> gpu_summary.csv <-> PREREG cross-checks, nvidia-smi -q <-> gpu_summary.csv,
         brev_instance_meta.json, and 7 host/CUDA toolchain receipts (distinguishing CUDA 13.2
         driver/toolchain vs PyTorch cu128 runtime).
  - KG2: Live Lean-proved holoemit U_64 & Tier-1 PTX SHA-256, verbatim body splice parity,
         sm_120 ptxas_rc=0, 0 stack/spill, raw + executable SASS insn parity & LDL=0/STL=0, 0-bit exact
         parity across receipt-derived vector & tile counts, re-derived >=500 GB/s across all 3 batched
         kernels + Thue-Morse ratio reconciliation, 3/3 ncu CSVs ((metric, unit)-keyed, Duration vs
         Thue-Morse reconciliation, ptxas-used vs 8-aligned ncu-allocated regs), and strict-regex .err audit.
  - KG3: XT-07 RM(1,4)/bent_4 exact combinatorics (|W|=4, d=6), re-derived >=1.5x PAR cut & <=1.05x
         latency ratio, exact deterministic algebraic dominance over 32 non-bent D_g nulls (re-deriving
         archived tautological 2^-32 binomial count without claiming an independent statistical test),
         0 bent4 spills, and real-model Had.16.3+ActGram-EF stats.
  - KG4: Arm 2 across 3 real 2026 models (Nemotron-3.5-30B, Qwen3.5-27B, Gemma-4-31B; 0 Qwen2.5):
         FP64 Free-Gauge invariance & obstructions bound to PREREG, TRUE bit-packed INT4_g64/NVFP4_g16
         (0 bit mismatches, 0.0 dequant diff, bpw bounds + true NVFP4 4.50+32/K bpw disclosure), LIVE
         non-dead Sinkhorn (>0 calls, dev>1e-3), unclamped n_tokens / delta_nll / log(ppl) parity,
         R5 wrong_inv collapse, and R5 shuffled_cal gating.
  - KG5: XT-08 Clean-Room EXP-CONSTELLATION-FREEGAUGE-OT (primal Sinkhorn barycentric coupling;
         jvp_envelope logged as diagnostic only) — dual sub-regime evaluation & gating:
         (a) Explicit detection & disclosure of null_mismatched_gauge == raw_procrustes_od aliasing on
             10/12 pairs (distinct ONLY on gemma4_31b within-model: 1/3 NVFP4, 2/12 pairs total);
             fail-closed on unflagged mis_r10 == raw_r10 collapse; honest gating on true distinct
             comparisons (2/3 raw_od, 3/3 shuffled & random_orth, 1/1 distinct gemma4_31b mismatched)
             while reporting PREREG >=2 distinct mismatched-null criterion as unmet (1/2);
         (b) Cross-model constellation (6 pairs) with full R@10, bootstrap p-values, tamper check,
             and explicit FALSIFIED_CROSS_MODEL status whenever cross-model regresses vs raw O(d).
  - KG6: XT-09 SO(3) Cayley + Palindromic Strang-BCH vs unprojected Euler+RedrawFilter (diagnostic
         exp(-beta*dH) without MH applied; baseline-only clamps V in [-50,50], R00 in [-5,5] and
         per-term adaptive Sinkhorn eps_eff explicitly disclosed): 0 collinear NaNs across receipt-derived
         triples, <=1e-13 ortho err, OLS re-derived Strang & Trotter BCH slopes, applied MH >=0.5,
         re-derived >=25% E-W2 & T-W2 reductions, live non-identity & marginal_err gates across all 4
         Arm 3 primal Sinkhorn OT couplings.
  - KG7: All 25 steady 20 Hz NVML streams (complete, re-derived power/tok-per-J/GB-per-s ratios,
         64-bit unknown-bit & disallowed-throttle checks, gpu_summary power.limit bound, disclaimer),
         recursive directory hygiene (incl. .sass & .err), SHA256SUMS, and 29 domain-valid R5 negative
         controls (14 preregistered + 6 R1 + 9 R2 ratio/aliasing/Arm3-OT controls).
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
EXPECTED_MODELS = ("nemotron_3p5_lightning_30b", "qwen35_27b", "gemma4_31b")
EXPECTED_NCU_FILES = (
    "holo_wht_u64_batched.csv",
    "holo_wht_u64_bent4_batched.csv",
    "holo_wht_u64_bent6_batched.csv",
)
EXPECTED_NCU_ERR_FILES = (
    "holo_wht_u64_batched.err",
    "holo_wht_u64_bent4_batched.err",
    "holo_wht_u64_bent6_batched.err",
)
EXPECTED_LIFECYCLE_FILES = (
    "brev_provision_start.txt",
    "brev_provision_ready.txt",
    "brev_delete_start.txt",
    "brev_delete_done.txt",
    "results/start_utc.txt",
    "results/end_utc.txt",
)
EXPECTED_HOST_RECEIPT_FILES = (
    "results/cuda_tools.txt",
    "results/ptxas_version.txt",
    "results/cuobjdump_version.txt",
    "results/ncu_version.txt",
    "results/env_versions.txt",
    "results/ram_info.txt",
    "results/disk_before.txt",
)
EXPECTED_ARM2_NVML_ARMS = (
    "bf16_reference",
    "int4_g64__packed_id",
    "int4_g64__packed_dstar_u64",
    "int4_g64__packed_freegauge_sinkhorn_sihcol",
    "nvfp4_g16__packed_id",
    "nvfp4_g16__packed_dstar_u64",
    "nvfp4_g16__packed_freegauge_sinkhorn_sihcol",
)
_ALL_XT08_METHODS = (
    "constellation_wp_a035_g005",
    "freegauge_matched_wp_a050",
    "freegauge_sinkhorn_jvp_ot",
    "null_mismatched_gauge",
    "null_random_orth",
    "null_shuffled_pairs",
    "optimized_lenses_herded_100",
    "random_subset_100",
    "raw_procrustes_od",
    "variance_matched_ridge",
    "variational_wp_a050_g005",
)
EXTRA_R1_R5_CONTROLS = (
    "R5_TAMPER_BREV_LS_NONZERO_INSTANCE",
    "R5_TAMPER_NCU_ERR_NONEMPTY",
    "R5_TAMPER_CROSS_MODEL_METRIC",
    "R5_TAMPER_ACTIVE_SPEND_MATH",
    "R5_TAMPER_NVML_UNKNOWN_THROTTLE_BIT",
    "R5_TAMPER_R5_SHUFFLED_CAL_BEATS_CAL",
)
EXTRA_R2_R5_CONTROLS = (
    "R5_TAMPER_MISMATCHED_NULL_ALIASED",
    "R5_TAMPER_NVML_GBS_RATIO",
    "R5_TAMPER_NVML_TOK_PER_J_RATIO",
    "R5_TAMPER_NVML_POWER_RATIO",
    "R5_TAMPER_BENT4_PAR_RATIO",
    "R5_TAMPER_BENT4_SIGN_P_RATIO",
    "R5_TAMPER_ARM3_W2_REDUCTION_PCT",
    "R5_TAMPER_ARM3_OT_TORUS_IDENTITY",
    "R5_TAMPER_ARM3_OT_MARGINAL_ERR",
)
_FP64_GAUGE_KEYS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "nemotron_3p5_lightning_30b": (
        ("gqa_vo_gl128_gauge_max_err", "relu2_degree2_gauge_max_err"),
        ("mamba2_ssm_gl_obstruction_err", "relu2_wrong_degree1_obstruction_err"),
    ),
    "qwen35_27b": (
        ("mlp_bilinear_diag_err_fp64", "vo_diag_err_fp64"),
        ("vo_gl_err_fp64", "vo_orth_err_fp64"),
    ),
    "gemma4_31b": (
        ("mlp_bilinear_diag_err_fp64", "vo_orth_err_fp64"),
        ("vo_diag_err_fp64", "vo_gl_err_fp64"),
    ),
}
_SHA_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
_UTC_ISO_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})Z$")
# Standard NVML clocksThrottleReason* bitflags (bits 0..8); reject any unknown 64-bit bit.
_NVML_KNOWN_BITS = 0x1FF
# Disallow HW slowdown (0x8), SyncBoost/0x10, SW thermal (0x20), HW thermal (0x40), HW power brake (0x80).
_NVML_DISALLOWED_THROTTLE_MASK = 0x08 | 0x10 | 0x20 | 0x40 | 0x80
_TEXT_HYGIENE_EXTS = (".py", ".json", ".md", ".sh", ".ptx", ".sass", ".txt", ".csv", ".err")
_HOME_NEEDLE = "/ho" + "me/"
_USERS_NEEDLE = "/Us" + "ers/"
_FORBIDDEN_MODEL_SUBSTR = "qwen" + "2.5"
_ENERGY_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
_MAX_INT_DIGITS = 128
_ZERO_FLOAT_LITERAL_RE = re.compile(r"^[+-]?0+(?:\.0+)?(?:[eE][+-]?\d+)?$")
_NCU_ERR_FUTUREWARN_RE = re.compile(
    r"^/opt/[A-Za-z0-9._/-]+/torch/cuda/__init__\.py:\d+: "
    r"FutureWarning: The pynvml package is deprecated\. "
    r"Please install nvidia-ml-py instead\. "
    r"If you did not install pynvml directly, please report this to the maintainers "
    r"of the package that installed pynvml for you\.$"
)
_NCU_ERR_IMPORT_RE = re.compile(r"^import pynvml\s+# type: ignore\[import\]$")
_CUDA_RELEASE_RE = re.compile(r"release\s+(\d+\.\d+),")
_ENV_TORCH_CUDA_RE = re.compile(r"\btorch=\s*(\S+)\s+cuda=\s*(\S+)")
_MEM_MIB_RE = re.compile(r"^(\d+)\s*MiB$")
_POWER_W_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*W$")
_PARITY_TILES_KEY_RE = re.compile(r"^parity_(\d+)_tiles_mismatches$")
_SASS_INSN_RE = re.compile(r"/\*([0-9a-fA-F]+)\*/\s*(.+?)\s*;")
_SELF_BRA_RE = re.compile(r"^BRA\s+0x([0-9a-fA-F]+)$")


class VerifyError(ValueError):
    """Typed fail-closed verification error with stable refusal code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require_ok(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise VerifyError(code, message)


def require_strict_int(val: Any, name: str) -> int:
    require_ok(type(val) is int, "STRICT_INT_REQUIRED", f"{name} must be strict int, got {type(val).__name__}")
    return val


def require_finite_float(val: Any, name: str) -> float:
    require_ok(
        not isinstance(val, bool) and isinstance(val, (int, float)),
        "FINITE_FLOAT_REQUIRED",
        f"{name} must be numeric, got {type(val).__name__}",
    )
    out = float(val)
    require_ok(math.isfinite(out), "NONFINITE_FLOAT", f"{name} is non-finite: {val!r}")
    return 0.0 if out == 0.0 else out


def _nz(val: float, ndigits: int = 6) -> float:
    r = round(require_finite_float(val, "nz"), ndigits)
    return 0.0 if r == 0.0 else r


# ---------------------------------------------------------------------------
# Strict JSON Parsing, Strict Equality, & Segment-Safe File Reads (O_NOFOLLOW)
# ---------------------------------------------------------------------------

def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require_ok(k not in out, "JSON_DUP_KEY", f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_json_const(tok: str) -> Any:
    raise VerifyError("JSON_CONST_FORBIDDEN", f"Forbidden JSON constant: {tok!r}")


def _parse_float_finite(s: str) -> float:
    val = float(s)
    require_ok(math.isfinite(val), "JSON_FLOAT_OVERFLOW", f"Float overflow: {s!r}")
    require_ok(
        val != 0.0 or bool(_ZERO_FLOAT_LITERAL_RE.match(s)),
        "JSON_FLOAT_UNDERFLOW",
        f"Non-zero float literal underflowed to 0.0: {s!r}",
    )
    return val


def _parse_int_bounded(s: str) -> int:
    digits = s[1:] if s.startswith("-") else s
    require_ok(len(digits) <= _MAX_INT_DIGITS, "JSON_INT_TOO_LARGE", f"Int digit count {len(digits)} > {_MAX_INT_DIGITS}")
    return int(s)


def parse_json_strict(raw: bytes, label: str = "json") -> Any:
    require_ok(b"\r" not in raw, "CR_BYTE_FORBIDDEN", f"CR byte found in {label}")
    try:
        text = raw.decode("utf-8")
        return json.loads(
            text,
            object_pairs_hook=_no_dup_pairs,
            parse_constant=_reject_json_const,
            parse_float=_parse_float_finite,
            parse_int=_parse_int_bounded,
        )
    except VerifyError:
        raise
    except (UnicodeDecodeError, ValueError, TypeError) as exc:
        raise VerifyError("JSON_PARSE_ERROR", f"Failed strict JSON parse on {label}: {exc}") from exc


def strict_json_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if not (math.isfinite(a) and math.isfinite(b)):
            return False
        if a == 0.0 and b == 0.0:
            return math.copysign(1.0, a) == math.copysign(1.0, b)
        return a == b
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(strict_json_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(strict_json_eq(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def read_bytes_nofollow(base_dir: Path, rel_path: str) -> bytes:
    """Read a regular file under base_dir walking every path segment with O_DIRECTORY|O_NOFOLLOW."""
    rel = Path(rel_path)
    require_ok(not rel.is_absolute() and ".." not in rel.parts and len(rel.parts) > 0, "BAD_REL_PATH", f"Bad rel path {rel_path!r}")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    leaf_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    cur_fd = -1
    try:
        cur_fd = os.open(str(base_dir), dir_flags)
        for seg in rel.parts[:-1]:
            nxt_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = nxt_fd
        leaf_fd = os.open(rel.parts[-1], leaf_flags, dir_fd=cur_fd)
        try:
            st = os.fstat(leaf_fd)
            require_ok(stat.S_ISREG(st.st_mode), "NOT_REGULAR_FILE", f"{rel_path} is not a regular file")
            chunks: list[bytes] = []
            while True:
                buf = os.read(leaf_fd, 65536)
                if not buf:
                    break
                chunks.append(buf)
            return b"".join(chunks)
        finally:
            os.close(leaf_fd)
    except VerifyError:
        raise
    except OSError as exc:
        raise VerifyError("FILE_READ_ERROR", f"Cannot safely read {rel_path}: {exc}") from exc
    finally:
        if cur_fd >= 0:
            os.close(cur_fd)


def parse_utc_iso(ts: str, label: str) -> datetime:
    m = _UTC_ISO_RE.match(ts.strip())
    require_ok(m is not None, "BAD_UTC_TIMESTAMP", f"Invalid UTC timestamp {label}: {ts!r}")
    return datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)


def _parse_nvidia_smi_q(text: str) -> dict[str, Any]:
    """Parse key hardware/telemetry identity fields from archived `nvidia-smi -q` output."""
    def _match1(pat: str, label: str) -> str:
        m = re.search(pat, text, flags=re.MULTILINE)
        require_ok(m is not None, "NVSMI_PARSE_ERROR", f"Missing {label} in nvidia_smi_q.txt")
        return m.group(1).strip()

    driver_ver = _match1(r"^\s*Driver Version\s*:\s*(.+)$", "Driver Version")
    cuda_ver = _match1(r"^\s*CUDA Version\s*:\s*(.+)$", "CUDA Version")
    attached = int(_match1(r"^\s*Attached GPUs\s*:\s*(\d+)$", "Attached GPUs"))
    prod_name = _match1(r"^\s*Product Name\s*:\s*(.+)$", "Product Name")
    prod_arch = _match1(r"^\s*Product Architecture\s*:\s*(.+)$", "Product Architecture")
    bus_id = _match1(r"^\s*Bus Id\s*:\s*([0-9A-Fa-f:.]+)$", "Bus Id")

    fb_m = re.search(r"FB Memory Usage\s*\n\s*Total\s*:\s*(\d+\s*MiB)", text)
    require_ok(fb_m is not None, "NVSMI_PARSE_ERROR", "Missing FB Memory Usage Total in nvidia_smi_q.txt")
    fb_total = fb_m.group(1).strip()

    sw_thr_us = int(_match1(r"^\s*SW Thermal Slowdown\s*:\s*(\d+)\s*us$", "SW Thermal Slowdown counter"))
    hw_thr_us = int(_match1(r"^\s*HW Thermal Slowdown\s*:\s*(\d+)\s*us$", "HW Thermal Slowdown counter"))
    hw_pb_us = int(_match1(r"^\s*HW Power Braking\s*:\s*(\d+)\s*us$", "HW Power Braking counter"))
    return {
        "driver_version": driver_ver,
        "cuda_version": cuda_ver,
        "attached_gpus": attached,
        "product_name": prod_name,
        "architecture": prod_arch,
        "bus_id": bus_id,
        "fb_mem_total": fb_total,
        "sw_thermal_us": sw_thr_us,
        "hw_thermal_us": hw_thr_us,
        "hw_power_brake_us": hw_pb_us,
    }


def _parse_ncu_err(err_text: str, fname: str) -> dict[str, Any]:
    """Validate archived ncu .err file is empty or contains only exact benign pynvml FutureWarning lines."""
    lines = [ln.strip() for ln in err_text.splitlines() if ln.strip()]
    unexpected = [
        ln
        for ln in lines
        if _NCU_ERR_FUTUREWARN_RE.match(ln) is None and _NCU_ERR_IMPORT_RE.match(ln) is None
    ]
    require_ok(len(unexpected) == 0, "NCU_ERR_UNEXPECTED", f"{fname} unexpected stderr: {unexpected[0] if unexpected else ''}")
    has_fw = any(_NCU_ERR_FUTUREWARN_RE.match(ln) is not None for ln in lines)
    return {
        "file": fname,
        "line_count": len(lines),
        "unexpected_lines": len(unexpected),
        "benign_pynvml_futurewarning": has_fw,
        "remote_opt_path_present": any(ln.startswith("/opt/") for ln in lines),
    }


# ---------------------------------------------------------------------------
# Independent Pure-Stdlib Combinatorial Oracles (RM(1,4) & bent_4)
# ---------------------------------------------------------------------------

def compute_walsh16_abs_set(bits16: list[int]) -> list[int]:
    s4 = [(-1 if bit else 1) for bit in bits16]
    w = list(s4)
    for stride in (1, 2, 4, 8):
        nxt = [0] * 16
        for i in range(16):
            nxt[i] = (w[i ^ stride] + w[i]) if ((i & stride) == 0) else (w[i ^ stride] - w[i])
        w = nxt
    return sorted({abs(v) for v in w})


def compute_rm14_distances(bits16: list[int]) -> list[int]:
    dists: set[int] = set()
    for m in range(32):
        cw = [
            ((m >> 0) & 1)
            ^ (((m >> 1) & 1) & ((j >> 0) & 1))
            ^ (((m >> 2) & 1) & ((j >> 1) & 1))
            ^ (((m >> 3) & 1) & ((j >> 2) & 1))
            ^ (((m >> 4) & 1) & ((j >> 3) & 1))
            for j in range(16)
        ]
        dists.add(sum(1 for a, b in zip(cw, bits16, strict=True) if a != b))
    return sorted(dists)


def verify_bent4_rm14_independently(
    bent4_bits: list[int] | None = None,
    *,
    expected_mask: int | None = 0x7888,
    check_walsh: bool = True,
) -> dict[str, Any]:
    """Recompute bent_4 = (x0&x1)^(x2&x3), its exact Walsh spectrum, and RM(1,4) distances in stdlib."""
    b4 = (
        [(((x >> 0) & 1) & ((x >> 1) & 1)) ^ (((x >> 2) & 1) & ((x >> 3) & 1)) for x in range(16)]
        if bent4_bits is None
        else list(bent4_bits)
    )
    mask = sum((bit << i) for i, bit in enumerate(b4))
    if expected_mask is not None:
        require_ok(mask == expected_mask, "BENT4_MASK_MISMATCH", f"Expected {hex(expected_mask)}, got {hex(mask)}")
    abs_set = compute_walsh16_abs_set(b4)
    if check_walsh:
        require_ok(abs_set == [4], "BENT4_NOT_FLAT", f"Expected flat |W|=4, got {abs_set}")
    dist_list = compute_rm14_distances(b4)
    require_ok(dist_list == [6, 10], "BENT4_RM14_DIST", f"Expected [6, 10], got {dist_list}")
    return {"bent4_bitmask_hex": hex(mask), "bent4_abs_walsh": 4, "bent4_rm14_dists": dist_list, "min_dist": 6}


# ---------------------------------------------------------------------------
# Sub-Verifiers for KG1 .. KG7
# ---------------------------------------------------------------------------

def verify_kg1_brev_and_gpu(
    prereg: dict[str, Any],
    spend_receipt: dict[str, Any],
    post_delete_txt: str,
    gpu_summary_txt: str,
    brev_meta: dict[str, Any],
    lifecycle_txts: dict[str, str],
    nvidia_smi_q_txt: str,
    host_receipts: dict[str, str],
) -> dict[str, Any]:
    kg = prereg["kill_gates"]["KG1_brev_lifecycle_and_budget"]
    max_spend = require_finite_float(kg["max_spend_usd"], "KG1.max_spend_usd")
    max_wall_s = require_strict_int(kg["max_wall_s"], "KG1.max_wall_s")
    req_inst = require_strict_int(kg["required_post_delete_instances"], "KG1.required_post_delete_instances")
    req_cc = str(kg["required_compute_cap"])

    # Parse all 6 raw lifecycle timestamp files & reconcile against BREV_SPEND_RECEIPT.json
    t_prov_start_file = parse_utc_iso(lifecycle_txts["brev_provision_start.txt"], "brev_provision_start.txt")
    t_prov_ready_file = parse_utc_iso(lifecycle_txts["brev_provision_ready.txt"], "brev_provision_ready.txt")
    t_del_start_file = parse_utc_iso(lifecycle_txts["brev_delete_start.txt"], "brev_delete_start.txt")
    t_del_done_file = parse_utc_iso(lifecycle_txts["brev_delete_done.txt"], "brev_delete_done.txt")
    t_exec_start = parse_utc_iso(lifecycle_txts["results/start_utc.txt"], "results/start_utc.txt")
    t_exec_end = parse_utc_iso(lifecycle_txts["results/end_utc.txt"], "results/end_utc.txt")

    t_start = parse_utc_iso(str(spend_receipt["provision_start_utc"]), "provision_start_utc")
    t_ready = parse_utc_iso(str(spend_receipt["provision_ready_utc"]), "provision_ready_utc")
    t_del_start = parse_utc_iso(str(spend_receipt["delete_start_utc"]), "delete_start_utc")
    t_del_done = parse_utc_iso(str(spend_receipt["delete_done_utc"]), "delete_done_utc")
    t_end = parse_utc_iso(str(spend_receipt["delete_confirmed_zero_utc"]), "delete_confirmed_zero_utc")

    require_ok(
        t_prov_start_file == t_start
        and t_prov_ready_file == t_ready
        and t_del_start_file == t_del_start
        and t_del_done_file == t_del_done,
        "BREV_LIFECYCLE_TS_MISMATCH",
        "Raw brev_*.txt lifecycle timestamps do not match BREV_SPEND_RECEIPT.json",
    )

    post_lines = [ln for ln in post_delete_txt.splitlines() if ln.strip()]
    require_ok(len(post_lines) > 0, "BREV_POST_DEL_EMPTY", "brev_ls_post_delete_zero.txt is empty")
    t_post_del = parse_utc_iso(post_lines[0], "brev_ls_post_delete_zero.txt:1")
    require_ok(t_post_del == t_end, "BREV_POST_DEL_TS_MISMATCH", f"post_del={t_post_del} vs receipt={t_end}")

    require_ok(
        t_start < t_ready < t_exec_start < t_exec_end < t_del_start <= t_del_done < t_end,
        "BREV_LIFECYCLE_ORDER",
        "Brev/experiment UTC timestamps are not strictly ordered",
    )

    # Reconcile all 3 distinct wall windows: exec (start_utc->end_utc), active (prov_start->del_done), billed (prov_start->del_zero)
    exec_window_s = int((t_exec_end - t_exec_start).total_seconds())
    pre_ready_provision_s = int((t_ready - t_start).total_seconds())
    post_delete_confirm_s = int((t_end - t_del_done).total_seconds())
    active_wall_calc_s = int((t_del_done - t_start).total_seconds())
    wall_s = int((t_end - t_start).total_seconds())

    require_ok(wall_s <= max_wall_s, "BREV_WALL_EXCEEDED", f"wall_s={wall_s} > {max_wall_s}")
    rec_active_s = require_strict_int(spend_receipt["active_compute_wall_s"], "active_compute_wall_s")
    require_ok(abs(rec_active_s - active_wall_calc_s) <= 2, "BREV_ACTIVE_WALL_MISMATCH", f"rec={rec_active_s} vs calc={active_wall_calc_s}")
    rec_wall_s = require_strict_int(spend_receipt["billed_wall_s"], "billed_wall_s")
    require_ok(abs(rec_wall_s - wall_s) <= 2, "BREV_WALL_MISMATCH", f"rec={rec_wall_s} vs calc={wall_s}")

    hourly = require_finite_float(spend_receipt["hourly_rate_usd"], "hourly_rate_usd")
    require_ok(hourly > 0.0, "BREV_HOURLY_NONPOS", f"hourly={hourly}")
    calc_active_usd = (float(rec_active_s) / 3600.0) * hourly
    rec_active_usd = require_finite_float(spend_receipt["active_compute_spend_usd"], "active_compute_spend_usd")
    require_ok(abs(rec_active_usd - calc_active_usd) <= (1.0 / 2048.0), "BREV_ACTIVE_SPEND_RECALC", f"rec={rec_active_usd} vs calc={calc_active_usd:.4f}")
    calc_usd = (float(rec_wall_s) / 3600.0) * hourly
    rec_usd = require_finite_float(spend_receipt["estimated_spend_usd"], "estimated_spend_usd")
    require_ok(abs(rec_usd - calc_usd) <= (1.0 / 2048.0), "BREV_SPEND_RECALC", f"rec={rec_usd} vs calc={calc_usd:.4f}")
    require_ok(rec_usd <= max_spend, "BREV_BUDGET_EXCEEDED", f"spend={rec_usd} > cap={max_spend}")
    rec_cap_usd = require_finite_float(spend_receipt["hard_cap_usd"], "spend.hard_cap_usd")
    require_ok(rec_cap_usd == max_spend, "BREV_RECEIPT_CAP_MISMATCH", f"rec_cap={rec_cap_usd} != prereg={max_spend}")
    require_ok(spend_receipt["budget_compliant"] is True, "BREV_RECEIPT_NOT_COMPLIANT", "budget_compliant is not True")

    post_inst = require_strict_int(spend_receipt["post_delete_instances"], "post_delete_instances")
    require_ok(post_inst == req_inst, "BREV_INSTANCES_NONZERO", f"post_delete_instances={post_inst} != {req_inst}")
    json_idx = post_delete_txt.find("{")
    require_ok(json_idx != -1, "BREV_LS_NOT_ZERO", "Missing JSON payload in brev_ls_post_delete_zero.txt")
    post_del_json = parse_json_strict(post_delete_txt[json_idx:].encode("utf-8"), "brev_ls_post_delete_zero.json")
    require_ok(
        "No instances in org" in post_delete_txt
        and isinstance(post_del_json, dict)
        and post_del_json.get("workspaces") is None,
        "BREV_LS_NOT_ZERO",
        "brev_ls_post_delete_zero.txt does not confirm 0 instances",
    )

    # Validate brev_instance_meta.json against BREV_SPEND_RECEIPT.json
    ws_list = brev_meta.get("workspaces")
    require_ok(isinstance(ws_list, list) and len(ws_list) == 1, "BREV_META_MISMATCH", "Expected 1 workspace in brev_instance_meta.json")
    ws = ws_list[0]
    require_ok(
        ws.get("name") == spend_receipt["instance_name"]
        and ws.get("id") == spend_receipt["instance_id"]
        and ws.get("instance_type") == spend_receipt["instance_type"]
        and ws.get("instance_kind") == "gpu"
        and "RTX PRO" in str(ws.get("gpu", "")),
        "BREV_META_MISMATCH",
        f"brev_instance_meta.json mismatch: {ws}",
    )

    # Parse gpu_summary.csv and cross-check against nvidia_smi_q.txt
    rows = list(csv.DictReader([ln for ln in gpu_summary_txt.splitlines() if ln.strip()]))
    require_ok(len(rows) == 1, "GPU_SUMMARY_ROWS", f"Expected 1 GPU row, got {len(rows)}")
    row = {k.strip(): v.strip() for k, v in rows[0].items()}
    gpu_name = row.get("name", "")
    cc = row.get("compute_cap", "")
    driver_ver = row.get("driver_version", "")
    mem_total = row.get("memory.total [MiB]", "")
    pci_bus_id = row.get("pci.bus_id", "")
    power_lim_raw = row.get("power.limit [W]", "")
    require_ok("RTX PRO 6000 Blackwell" in gpu_name, "GPU_NOT_BLACKWELL", f"gpu={gpu_name!r}")
    require_ok(cc == req_cc, "GPU_CC_MISMATCH", f"cc={cc!r} != {req_cc!r}")

    mem_m = _MEM_MIB_RE.match(mem_total)
    require_ok(mem_m is not None, "NVSMI_VRAM_MISMATCH", f"Bad memory.total {mem_total!r}")
    mem_mib = int(mem_m.group(1))  # type: ignore[union-attr]
    pw_m = _POWER_W_RE.match(power_lim_raw)
    require_ok(pw_m is not None, "GPU_POWER_LIMIT_INVALID", f"Bad power.limit {power_lim_raw!r}")
    gpu_power_limit_w = require_finite_float(float(pw_m.group(1)), "gpu_power_limit_w")  # type: ignore[union-attr]
    require_ok(gpu_power_limit_w > 0.0, "GPU_POWER_LIMIT_INVALID", f"Non-positive power.limit {gpu_power_limit_w}")

    # Cross-check BREV_SPEND_RECEIPT.json hardware metadata against gpu_summary.csv & PREREG
    require_ok(str(spend_receipt["gpu"]) == gpu_name, "BREV_RECEIPT_GPU_MISMATCH", f"rec={spend_receipt['gpu']!r} != {gpu_name!r}")
    require_ok(str(spend_receipt["compute_cap"]) == req_cc, "BREV_RECEIPT_CC_MISMATCH", f"rec={spend_receipt['compute_cap']!r} != {req_cc!r}")
    rec_vram_gib = require_strict_int(spend_receipt["vram_gib"], "spend.vram_gib")
    require_ok(abs(mem_mib - rec_vram_gib * 1024) <= 1024, "BREV_RECEIPT_VRAM_MISMATCH", f"mem_mib={mem_mib} vs rec_gib={rec_vram_gib}")

    nvsmi = _parse_nvidia_smi_q(nvidia_smi_q_txt)
    require_ok(nvsmi["attached_gpus"] == 1, "NVSMI_GPU_COUNT", f"attached={nvsmi['attached_gpus']}")
    require_ok(nvsmi["product_name"] == gpu_name, "NVSMI_PRODUCT_MISMATCH", f"{nvsmi['product_name']!r} != {gpu_name!r}")
    require_ok(nvsmi["architecture"] == "Blackwell", "NVSMI_ARCH_MISMATCH", f"arch={nvsmi['architecture']!r}")
    require_ok(nvsmi["driver_version"] == driver_ver, "NVSMI_DRIVER_MISMATCH", f"{nvsmi['driver_version']!r} != {driver_ver!r}")
    require_ok(nvsmi["bus_id"] == pci_bus_id, "NVSMI_BUSID_MISMATCH", f"{nvsmi['bus_id']!r} != {pci_bus_id!r}")
    require_ok(nvsmi["fb_mem_total"] == mem_total, "NVSMI_VRAM_MISMATCH", f"{nvsmi['fb_mem_total']!r} != {mem_total!r}")
    require_ok(
        nvsmi["sw_thermal_us"] == 0 and nvsmi["hw_thermal_us"] == 0 and nvsmi["hw_power_brake_us"] == 0,
        "NVSMI_THERMAL_COUNTER_NONZERO",
        f"nvidia_smi_q thermal/brake counters nonzero: {nvsmi}",
    )

    # Validate 7 host & CUDA toolchain receipts (reconciling driver/toolchain CUDA vs PyTorch runtime CUDA)
    cuda_tools_lines = [ln.strip() for ln in host_receipts["results/cuda_tools.txt"].splitlines() if ln.strip()]
    require_ok(
        any(ln.endswith("/ptxas") for ln in cuda_tools_lines)
        and any(ln.endswith("/cuobjdump") for ln in cuda_tools_lines)
        and any(ln.endswith("/ncu") for ln in cuda_tools_lines),
        "CUDA_TOOLS_MISSING",
        "cuda_tools.txt must list ptxas, cuobjdump, and ncu",
    )
    ptxas_txt = host_receipts["results/ptxas_version.txt"]
    cuobj_txt = host_receipts["results/cuobjdump_version.txt"]
    ncu_v_txt = host_receipts["results/ncu_version.txt"]
    ptxas_m = _CUDA_RELEASE_RE.search(ptxas_txt)
    cuobj_m = _CUDA_RELEASE_RE.search(cuobj_txt)
    require_ok(
        "ptxas:" in ptxas_txt
        and ptxas_m is not None
        and "cuobjdump:" in cuobj_txt
        and cuobj_m is not None
        and "Nsight Compute" in ncu_v_txt
        and "Version " in ncu_v_txt,
        "TOOL_VERSION_INVALID",
        "CUDA toolchain version receipts missing expected NVIDIA release/version lines",
    )
    ptxas_rel = ptxas_m.group(1)  # type: ignore[union-attr]
    cuobj_rel = cuobj_m.group(1)  # type: ignore[union-attr]
    require_ok(
        ptxas_rel == cuobj_rel and ptxas_rel == nvsmi["cuda_version"],
        "TOOL_VERSION_MISMATCH",
        f"ptxas={ptxas_rel} cuobjdump={cuobj_rel} driver_cuda={nvsmi['cuda_version']}",
    )
    cc_parts = req_cc.split(".")
    cc_tuple_str = f"cc= ({cc_parts[0]}, {cc_parts[1]})"
    env_txt = host_receipts["results/env_versions.txt"]
    env_m = _ENV_TORCH_CUDA_RE.search(env_txt)
    require_ok(
        gpu_name in env_txt and cc_tuple_str in env_txt and env_m is not None,
        "ENV_VERSIONS_MISMATCH",
        f"env_versions.txt does not match {gpu_name!r} / {cc_tuple_str!r} / torch+cuda",
    )
    torch_ver = env_m.group(1)  # type: ignore[union-attr]
    torch_cuda_rt = env_m.group(2)  # type: ignore[union-attr]
    require_ok(
        "Mem:" in host_receipts["results/ram_info.txt"]
        and "Filesystem" in host_receipts["results/disk_before.txt"]
        and "/opt/dlami/nvme" in host_receipts["results/disk_before.txt"],
        "HOST_SYSINFO_INVALID",
        "ram_info.txt or disk_before.txt missing expected system headers",
    )

    return {
        "pass": True,
        "instance_type": str(spend_receipt["instance_type"]),
        "instance_id": str(spend_receipt["instance_id"]),
        "gpu_name": gpu_name,
        "driver_version": driver_ver,
        "cuda_driver_version": nvsmi["cuda_version"],
        "cuda_toolchain_version": ptxas_rel,
        "torch_version": torch_ver,
        "torch_cuda_runtime": torch_cuda_rt,
        "compute_cap": cc,
        "vram_gib_receipt": rec_vram_gib,
        "vram_total_mib": mem_mib,
        "gpu_power_limit_w": _nz(gpu_power_limit_w, 2),
        "exec_window_s": exec_window_s,
        "exec_window_min": _nz(exec_window_s / 60.0, 2),
        "pre_ready_provision_s": pre_ready_provision_s,
        "active_compute_wall_s": rec_active_s,
        "active_compute_wall_min": _nz(rec_active_s / 60.0, 2),
        "active_compute_spend_usd": _nz(rec_active_usd, 4),
        "post_delete_confirm_s": post_delete_confirm_s,
        "billed_wall_s": rec_wall_s,
        "billed_wall_min": _nz(rec_wall_s / 60.0, 2),
        "hourly_rate_usd": _nz(hourly, 4),
        "estimated_spend_usd": _nz(rec_usd, 4),
        "hard_cap_usd": _nz(max_spend, 2),
        "post_delete_instances": post_inst,
        "lifecycle_and_host_receipts_parsed": len(EXPECTED_LIFECYCLE_FILES) + len(EXPECTED_HOST_RECEIPT_FILES) + 2,
    }


def _parse_ncu_csv(csv_text: str, expected_kernel: str) -> dict[str, Any]:
    lines = [ln for ln in csv_text.splitlines() if ln.strip() and not ln.startswith("==PROF==")]
    rows = list(csv.DictReader(lines))
    require_ok(len(rows) > 0, "NCU_EMPTY", f"Empty ncu CSV for {expected_kernel}")
    metrics: dict[tuple[str, str], str] = {}
    cc = ""
    kname = ""
    for r in rows:
        if not cc and r.get("CC"):
            cc = r["CC"].strip()
        if not kname and r.get("Kernel Name"):
            kname = r["Kernel Name"].strip()
        mn = (r.get("Metric Name") or "").strip()
        mu = (r.get("Metric Unit") or "").strip()
        if mn:
            key = (mn, mu)
            require_ok(key not in metrics, "NCU_DUP_METRIC", f"{expected_kernel} duplicate metric {key!r}")
            metrics[key] = (r.get("Metric Value") or "").strip().replace(",", "")
    require_ok(cc == "12.0", "NCU_NOT_CC12", f"{expected_kernel} CC={cc!r}")
    require_ok(expected_kernel in kname, "NCU_KERNEL_MISMATCH", f"Expected {expected_kernel}, got {kname!r}")

    def _req_metric(name: str, unit: str) -> str:
        key = (name, unit)
        require_ok(key in metrics and bool(metrics[key]), "NCU_MISSING_METRIC", f"{expected_kernel} missing {key!r}")
        return metrics[key]

    local_spills = int(float(_req_metric("Local Memory Spilling Requests", "")))
    shared_spills = int(float(_req_metric("Shared Memory Spilling Requests", "")))
    require_ok(local_spills == 0 and shared_spills == 0, "NCU_SPILL_NONZERO", f"{expected_kernel} spills={local_spills}/{shared_spills}")
    dur_ns = require_finite_float(float(_req_metric("Duration", "ns")), "ncu.Duration")
    dram_pct = require_finite_float(float(_req_metric("DRAM Throughput", "%")), "ncu.DRAM")
    dram_bps = require_finite_float(float(_req_metric("Memory Throughput", "byte/s")), "ncu.MemByteS")
    regs = int(float(_req_metric("Registers Per Thread", "register/thread")))
    theo_occ = require_finite_float(float(_req_metric("Theoretical Occupancy", "%")), "ncu.TheoOcc")
    ach_occ = require_finite_float(float(_req_metric("Achieved Occupancy", "%")), "ncu.AchOcc")
    require_ok(
        dur_ns > 0.0
        and 0.0 < dram_pct <= 100.0
        and dram_bps > 0.0
        and 0 < regs <= 32
        and 0.0 < theo_occ <= 100.0
        and 0.0 < ach_occ <= theo_occ,
        "NCU_BAD_STATS",
        f"dur={dur_ns}, dram%={dram_pct}, dram_bps={dram_bps}, regs={regs}, occ={ach_occ}/{theo_occ}",
    )
    return {
        "kernel_name": kname,
        "cc": cc,
        "duration_us": _nz(dur_ns / 1000.0, 3),
        "dram_pct_peak": _nz(dram_pct, 2),
        "ncu_dram_gb_per_s": _nz(dram_bps / 1e9, 3),
        "ncu_allocated_regs": regs,
        "theoretical_occ_pct": _nz(theo_occ, 2),
        "achieved_occ_pct": _nz(ach_occ, 2),
        "local_spill_requests": local_spills,
        "shared_spill_requests": shared_spills,
    }


def _verify_nvml_ratios(rec: dict[str, Any], label: str) -> tuple[float, float, float]:
    """Independently re-derive power (J/s), tok/J (tokens/J), and GB/s (GB/s) from raw NVML operands."""
    wall_s = require_finite_float(rec["wall_s"], f"{label}.wall_s")
    energy_j = require_finite_float(rec["energy_j_run"], f"{label}.energy_j_run")
    total_tok = require_strict_int(rec["total_tokens"], f"{label}.total_tokens")
    total_gb = require_finite_float(rec["total_gb"], f"{label}.total_gb")
    pw = require_finite_float(rec["nvml_avg_power_w"], f"{label}.w")
    tpj = require_finite_float(rec["energy_tok_per_j"], f"{label}.tok_per_j")
    gbs = require_finite_float(rec["gb_per_s"], f"{label}.gb_per_s")
    require_ok(
        wall_s > 0.0 and energy_j > 0.0 and total_tok > 0 and total_gb >= 0.0,
        "NVML_OPERAND_BOUNDS",
        f"{label} invalid operands wall={wall_s} J={energy_j} tok={total_tok} gb={total_gb}",
    )
    pw_calc = energy_j / wall_s
    require_ok(
        abs(pw - pw_calc) <= pw_calc / 16384.0,
        "NVML_POWER_RECALC_MISMATCH",
        f"{label} power={pw} vs calc={pw_calc:.6f}",
    )
    tpj_calc = float(total_tok) / energy_j
    require_ok(
        abs(tpj - tpj_calc) <= tpj_calc / 65536.0,
        "NVML_TOK_PER_J_RECALC_MISMATCH",
        f"{label} tok/J={tpj} vs calc={tpj_calc:.6f}",
    )
    if total_gb == 0.0:
        require_ok(gbs == 0.0, "NVML_GBS_RECALC_MISMATCH", f"{label} gb_per_s={gbs} with total_gb=0")
    else:
        gbs_calc = total_gb / wall_s
        require_ok(
            abs(gbs - gbs_calc) <= gbs_calc / 16384.0,
            "NVML_GBS_RECALC_MISMATCH",
            f"{label} gb_per_s={gbs} vs calc={gbs_calc:.6f}",
        )
    return pw, tpj, gbs


def _count_sass_exec_insns(insn_lines: list[str]) -> int:
    """Count executable SASS instructions excluding NOP padding and trailing BRA self-traps."""
    exec_cnt = 0
    for ln in insn_lines:
        m = _SASS_INSN_RE.search(ln)
        if m is None:
            continue
        addr = int(m.group(1), 16)
        op = m.group(2).strip()
        if op == "NOP":
            continue
        bm = _SELF_BRA_RE.match(op)
        if bm is not None and int(bm.group(1), 16) == addr:
            continue
        exec_cnt += 1
    return exec_cnt


def verify_kg2_live_lean_u64(
    prereg: dict[str, Any],
    arm1: dict[str, Any],
    wht_ptx_bytes: bytes,
    tier1_ptx_bytes: bytes,
    batched_ptx_text: str,
    sass_texts: dict[str, str],
    ncu_csvs: dict[str, str],
    ncu_errs: dict[str, str],
) -> dict[str, Any]:
    kg = prereg["kill_gates"]["KG2_live_lean_holoemit_u64_sm120"]
    anchors = prereg["lean_ptx_anchors"]

    wht_sha_disk = hashlib.sha256(wht_ptx_bytes).hexdigest()
    tier1_sha_disk = hashlib.sha256(tier1_ptx_bytes).hexdigest()
    require_ok(wht_sha_disk == anchors["wht_u64_sm120_ptx_sha256"], "WHT_PTX_SHA_MISMATCH", f"disk={wht_sha_disk}")
    require_ok(tier1_sha_disk == anchors["tier1_sm120_ptx_sha256"], "TIER1_PTX_SHA_MISMATCH", f"disk={tier1_sha_disk}")

    vl = arm1["verbatim_lean_ptx"]
    require_ok(vl["wht_u64_sm120_sha256"] == wht_sha_disk, "WHT_PTX_SHA_MISMATCH", "arm1 json sha mismatch")
    require_ok(vl["tier1_sm120_sha256"] == tier1_sha_disk, "TIER1_PTX_SHA_MISMATCH", "arm1 tier1 sha mismatch")

    # Independently verify verbatim Lean U_64 body inside batched sm_120 PTX
    wht_txt = wht_ptx_bytes.decode("utf-8")
    m_body = re.search(r"mov\.u32 %r5, %tid\.x;([\s\S]*?)ret;", wht_txt)
    require_ok(m_body is not None, "WHT_BODY_EXTRACT", "Cannot locate Lean body")
    lean_body = "  mov.u32 %r5, %tid.x;" + m_body.group(1).rstrip()
    lean_body_sha = hashlib.sha256(lean_body.encode("utf-8")).hexdigest()
    bat = arm1["batched_sm120_ptx"]
    require_ok(bat["splice_hashes"]["lean_u64_body_sha256"] == lean_body_sha, "LEAN_BODY_SPLICE_SHA", "Lean body hash mismatch")
    require_ok(lean_body in batched_ptx_text, "LEAN_BODY_NOT_VERBATIM", "Lean U_64 body not verbatim in batched PTX")

    # Verify ptxas_rc=0, 0 stack, 0 spill, non-empty executable SASS insns, raw line parity, and LDL=0/STL=0
    asm_items = (
        ("wht_u64_sm120.sass", vl["wht_u64_asm"]),
        ("tier1_sm120.sass", vl["tier1_asm"]),
        ("holo_wht_u64_batched_sm120.sass", bat["asm"]),
    )
    ptxas_rcs: list[int] = []
    sass_raw_line_counts: dict[str, int] = {}
    sass_exec_insn_counts: dict[str, int] = {}
    for sname, asm in asm_items:
        rc = require_strict_int(asm["returncode"], "ptxas_rc")
        require_ok(rc == kg["ptxas_rc"], "PTXAS_RC_NONZERO", f"{sname} rc={rc}")
        ptxas_rcs.append(rc)
        for fn, ed in asm["entries"].items():
            require_ok(require_strict_int(ed["stack_bytes"], f"{fn}.stack") <= kg["max_stack_bytes"], "PTXAS_STACK_NONZERO", f"{fn} stack")
            sp = require_strict_int(ed["spill_stores_bytes"], f"{fn}.ss") + require_strict_int(ed["spill_loads_bytes"], f"{fn}.sl")
            require_ok(sp <= kg["max_spill_bytes"], "PTXAS_SPILL_NONZERO", f"{fn} spills={sp}")
        stxt = sass_texts[sname]
        require_ok(hashlib.sha256(stxt.encode("utf-8")).hexdigest() == asm["sass_stats"]["sass_sha256"], "SASS_SHA_MISMATCH", sname)
        insn_lines = [ln for ln in stxt.splitlines() if re.search(r"/\*[0-9a-fA-F]+\*/", ln)]
        exec_cnt = _count_sass_exec_insns(insn_lines)
        require_ok(exec_cnt > 0, "SASS_EMPTY_DISASM", f"{sname} has 0 executable SASS instructions")
        exp_insns = require_strict_int(asm["sass_stats"]["total_sass_insns"], f"{sname}.total_sass_insns")
        require_ok(len(insn_lines) == exp_insns, "SASS_INSN_COUNT_MISMATCH", f"{sname} disk={len(insn_lines)} vs json={exp_insns}")
        sass_raw_line_counts[sname] = len(insn_lines)
        sass_exec_insn_counts[sname] = exec_cnt
        joined = "\n".join(insn_lines)
        ldl = len(re.findall(r"\bLDL\b", joined))
        stl = len(re.findall(r"\bSTL\b", joined))
        require_ok(ldl <= kg["max_sass_ldl"] and asm["sass_stats"]["LDL"] == ldl, "SASS_LDL_NONZERO", f"{sname} LDL={ldl}")
        require_ok(stl <= kg["max_sass_stl"] and asm["sass_stats"]["STL"] == stl, "SASS_STL_NONZERO", f"{sname} STL={stl}")

    # Dynamically extract and gate exact test-vector & batched-tile parity counts from archived receipt
    n_live_vecs = require_strict_int(vl["wht_u64_live_test_vectors"], "wht_u64_live_test_vectors")
    require_ok(n_live_vecs > 0, "U64_TEST_VEC_COUNT", f"n_live_vecs={n_live_vecs}")
    parity_matches = [(k, _PARITY_TILES_KEY_RE.match(k)) for k in bat if _PARITY_TILES_KEY_RE.match(k) is not None]
    require_ok(len(parity_matches) == 1, "U64_PARITY_KEY_INVALID", f"parity keys={parity_matches}")
    parity_key, parity_m = parity_matches[0]
    parity_tiles = int(parity_m.group(1))  # type: ignore[union-attr]
    require_ok(parity_tiles > 0, "U64_PARITY_KEY_INVALID", f"parity_tiles={parity_tiles}")
    parity_ints = parity_tiles * 64

    # Verify 0-bit exact parity on live Blackwell sm_120 (JIT + cubin + involution + tier1 + batched tiles)
    tot_mm = (
        require_strict_int(vl["wht_u64_jit_exact_mismatches"], "jit_mm")
        + require_strict_int(vl["wht_u64_cubin_exact_mismatches"], "cubin_mm")
        + require_strict_int(vl["wht_u64_involution_mismatches"], "invol_mm")
        + require_strict_int(vl["tier1_qss_mismatches"], "qss_mm")
        + require_strict_int(vl["tier1_parity_mismatches"], "par_mm")
        + sum(require_strict_int(v, f"bat_mm.{k}") for k, v in bat[parity_key].items())
    )
    require_ok(tot_mm == kg["exact_int_mismatches"], "U64_EXACT_MISMATCH", f"total exact mismatches={tot_mm}")
    fp64_err = require_finite_float(vl["wht_u64_max_fp64_abs_err"], "max_fp64_abs_err")
    require_ok(fp64_err <= kg["max_fp64_abs_err"], "U64_FP64_ERR", f"fp64_err={fp64_err}")

    # Re-derive total_gb, total_tokens, power_w, tok/J, and GB/s across ALL 3 batched kernels & gate >= min_batched_gb_per_s
    nvml_derived: dict[str, tuple[float, float, float]] = {}
    for k in EXPECTED_NCU_FILES:
        kname = k.replace(".csv", "")
        nv = bat["nvml_runs"][kname]
        steps = require_strict_int(nv["steps"], f"{kname}.steps")
        tpl = require_strict_int(nv["tiles_per_launch"], f"{kname}.tiles_per_launch")
        require_ok(steps > 0 and tpl > 0 and tpl % 64 == 0, "U64_BATCH_COUNTER_INVALID", f"{kname} steps={steps} tpl={tpl}")
        exp_gb = float(steps * tpl * 64 * 4 * 2) / 1e9
        tot_gb = require_finite_float(nv["total_gb"], f"{kname}.total_gb")
        require_ok(abs(tot_gb - exp_gb) <= (1.0 / 1024.0), "U64_TOTAL_GB_RECALC_MISMATCH", f"{kname} gb={tot_gb} vs {exp_gb:.6f}")
        exp_tok = (steps * tpl) // 64
        tot_tok = require_strict_int(nv["total_tokens"], f"{kname}.total_tokens")
        require_ok(tot_tok == exp_tok, "U64_TOTAL_TOK_RECALC_MISMATCH", f"{kname} tok={tot_tok} != {exp_tok}")
        pw, tpj, gbs = _verify_nvml_ratios(nv, f"kg2.{kname}")
        require_ok(gbs >= kg["min_batched_gb_per_s"], "U64_GBS_LOW", f"{kname} gb_s={gbs}")
        nvml_derived[kname] = (pw, tpj, gbs)

    # Re-derive Thue-Morse GB/s from gb_per_launch and median_ms
    gb_launch = require_finite_float(bat["gb_per_launch"], "gb_per_launch")
    u64_ms = require_finite_float(bat["u64_median_ms"], "u64_median_ms")
    b4_ms = require_finite_float(bat["bent4_median_ms"], "bent4_median_ms")
    require_ok(gb_launch > 0.0 and u64_ms > 0.0 and b4_ms > 0.0, "THUE_MORSE_BOUNDS", f"gb={gb_launch} ms={u64_ms}/{b4_ms}")
    u64_tm_gbs = require_finite_float(bat["u64_gb_per_s"], "u64_tm_gbs")
    b4_tm_gbs = require_finite_float(bat["bent4_gb_per_s"], "b4_tm_gbs")
    u64_tm_calc = gb_launch * 1000.0 / u64_ms
    b4_tm_calc = gb_launch * 1000.0 / b4_ms
    require_ok(
        abs(u64_tm_gbs - u64_tm_calc) <= u64_tm_calc / 65536.0
        and abs(b4_tm_gbs - b4_tm_calc) <= b4_tm_calc / 65536.0,
        "THUE_MORSE_GBS_RECALC_MISMATCH",
        f"u64={u64_tm_gbs}/{u64_tm_calc:.3f} b4={b4_tm_gbs}/{b4_tm_calc:.3f}",
    )

    # Reconcile ncu CSVs with ptxas -v register usage (8-reg sm_120 granularity) & Thue-Morse Duration, and audit .err files
    ncu_summary: dict[str, Any] = {}
    for k in EXPECTED_NCU_FILES:
        kname = k.replace(".csv", "")
        parsed = _parse_ncu_csv(ncu_csvs[k], kname)
        ptxas_regs = require_strict_int(bat["asm"]["entries"][kname]["registers"], f"{kname}.ptxas_regs")
        require_ok(
            ptxas_regs > 0 and ptxas_regs <= parsed["ncu_allocated_regs"] and parsed["ncu_allocated_regs"] % 8 == 0,
            "NCU_PTXAS_REGS_MISMATCH",
            f"{kname} ptxas={ptxas_regs} vs ncu={parsed['ncu_allocated_regs']}",
        )
        parsed["ptxas_used_regs"] = ptxas_regs
        ncu_summary[kname] = parsed

    u64_tm_us = u64_ms * 1000.0
    b4_tm_us = b4_ms * 1000.0
    ncu_u64_us = ncu_summary["holo_wht_u64_batched"]["duration_us"]
    ncu_b4_us = ncu_summary["holo_wht_u64_bent4_batched"]["duration_us"]
    require_ok(
        abs(ncu_u64_us - u64_tm_us) <= u64_tm_us / 64.0 and abs(ncu_b4_us - b4_tm_us) <= b4_tm_us / 64.0,
        "NCU_DURATION_DIVERGENCE",
        f"ncu={ncu_u64_us}/{ncu_b4_us} us vs thue_morse={u64_tm_us:.3f}/{b4_tm_us:.3f} us",
    )

    err_audits = [_parse_ncu_err(ncu_errs[ef], ef) for ef in EXPECTED_NCU_ERR_FILES]
    u64_pw, u64_tpj, u64_gb_s = nvml_derived["holo_wht_u64_batched"]
    _, _, b6_gb_s = nvml_derived["holo_wht_u64_bent6_batched"]
    return {
        "pass": True,
        "wht_u64_sm120_sha256": wht_sha_disk,
        "tier1_sm120_sha256": tier1_sha_disk,
        "lean_body_verbatim_sha256": lean_body_sha,
        "ptxas_rc": max(ptxas_rcs),
        "sass_raw_line_counts": sass_raw_line_counts,
        "sass_exec_insn_counts": sass_exec_insn_counts,
        "wht_u64_live_test_vectors": n_live_vecs,
        "batched_parity_tiles": parity_tiles,
        "batched_parity_ints": parity_ints,
        "total_exact_mismatches": tot_mm,
        "max_fp64_abs_err": fp64_err,
        "wht_u64_all80_fnv64": str(vl["wht_u64_all80_fnv64"]),
        "u64_nvml_gb_per_s": _nz(u64_gb_s, 3),
        "bent6_nvml_gb_per_s": _nz(b6_gb_s, 3),
        "u64_thue_morse_gb_per_s": _nz(u64_tm_gbs, 3),
        "u64_thue_morse_median_us": _nz(u64_tm_us, 3),
        "bent4_thue_morse_median_us": _nz(b4_tm_us, 3),
        "ncu_u64_vs_thue_morse_rel_diff_pct": _nz(100.0 * abs(ncu_u64_us - u64_tm_us) / u64_tm_us, 3),
        "ncu_bent4_vs_thue_morse_rel_diff_pct": _nz(100.0 * abs(ncu_b4_us - b4_tm_us) / b4_tm_us, 3),
        "u64_nvml_tok4096_per_j": _nz(u64_tpj, 2),
        "u64_nvml_avg_power_w": _nz(u64_pw, 2),
        "ncu_summary": ncu_summary,
        "ncu_err_audit": {
            "files_checked": len(err_audits),
            "unexpected_err_lines": sum(x["unexpected_lines"] for x in err_audits),
            "benign_pynvml_futurewarning_files": sum(1 for x in err_audits if x["benign_pynvml_futurewarning"]),
            "remote_opt_path_present_files": sum(1 for x in err_audits if x["remote_opt_path_present"]),
            "empty_err_files": sum(1 for x in err_audits if x["line_count"] == 0),
        },
    }


def verify_kg3_xt07_bent4_had163(
    prereg: dict[str, Any], arm1: dict[str, Any], arm2_models: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    kg = prereg["kill_gates"]["KG3_xt07_bent4_rm14_had163_actgram"]
    indep = verify_bent4_rm14_independently()
    x7 = arm1["xt07_signal_benchmark"]
    bat = arm1["batched_sm120_ptx"]

    require_ok(x7["combinatorics"]["bent4_abs_walsh_set"] == [kg["bent4_flat_walsh_abs"]], "BENT4_WALSH_MISMATCH", "Bad walsh set")
    require_ok(require_strict_int(x7["combinatorics"]["bent4_min_hamming_dist"], "dmin") == kg["bent4_min_hamming_dist_rm14"], "BENT4_DIST_MISMATCH", "Bad d_min")

    # Independently re-derive RM(1,4) PAR reduction ratios from archived worst_par operands
    rm_ex = x7["rm14_exact_par_kurtosis"]
    syl_par = require_finite_float(rm_ex["sylvester_u64"]["worst_par"], "syl_worst_par")
    b4_par = require_finite_float(rm_ex["u64_bent4"]["worst_par"], "b4_worst_par")
    b6_par = require_finite_float(rm_ex["u64_bent6"]["worst_par"], "b6_worst_par")
    require_ok(syl_par > 0.0 and b4_par > 0.0 and b6_par > 0.0, "BENT4_PAR_BOUNDS", f"par={syl_par}/{b4_par}/{b6_par}")
    par_red = require_finite_float(x7["par_reduction_sylvester_over_bent4"], "par_red")
    par_red6 = require_finite_float(x7["par_reduction_sylvester_over_bent6"], "par_red6")
    require_ok(
        abs(par_red - (syl_par / b4_par)) <= (1.0 / 1048576.0)
        and abs(par_red6 - (syl_par / b6_par)) <= (1.0 / 1048576.0),
        "BENT4_PAR_RECALC_MISMATCH",
        f"par4={par_red} vs {syl_par / b4_par}, par6={par_red6} vs {syl_par / b6_par}",
    )
    require_ok(par_red >= kg["min_rm14_par_reduction_ratio"], "BENT4_PAR_LOW", f"par_red={par_red}")

    # Independently re-derive Thue-Morse bent4 vs u64 latency ratio from median_ms operands
    u64_ms = require_finite_float(bat["u64_median_ms"], "u64_median_ms")
    b4_ms = require_finite_float(bat["bent4_median_ms"], "bent4_median_ms")
    require_ok(u64_ms > 0.0 and b4_ms > 0.0, "BENT4_LATENCY_BOUNDS", f"ms={u64_ms}/{b4_ms}")
    lat_ratio = require_finite_float(bat["bent4_vs_u64_latency_ratio"], "bent4_lat_ratio")
    require_ok(abs(lat_ratio - (b4_ms / u64_ms)) <= (1.0 / 1048576.0), "BENT4_LATENCY_RECALC_MISMATCH", f"ratio={lat_ratio} vs {b4_ms / u64_ms}")
    require_ok(lat_ratio <= kg["max_bent4_vs_u64_latency_ratio"], "BENT4_LATENCY_REGRESSION", f"ratio={lat_ratio}")

    # Re-derive archived binomial tail from (n_seeds, k_win) AND verify exact deterministic algebraic dominance (P2-2)
    ndg = x7["random_nonbent_dg_null"]
    n_seeds = require_strict_int(ndg["n_seeds"], "n_seeds")
    k_win = require_strict_int(ndg["bent4_beats_null_count"], "k_win")
    require_ok(n_seeds > 0 and 0 <= k_win <= n_seeds, "BENT4_NULL_COUNT_BOUNDS", f"{k_win}/{n_seeds}")
    exact_sign_p = sum(math.comb(n_seeds, k) for k in range(k_win, n_seeds + 1)) / float(1 << n_seeds)
    sign_p = require_finite_float(ndg["exact_sign_test_p"], "sign_p")
    require_ok(abs(sign_p - exact_sign_p) <= (1.0 / float(1 << 40)), "BENT4_SIGN_P_RECALC_MISMATCH", f"p={sign_p} vs exact={exact_sign_p}")
    require_ok(sign_p <= kg["max_bent4_vs_random_nonbent_p"], "BENT4_NULL_P_HIGH", f"p={sign_p}")
    null_min_par = require_finite_float(ndg["worst_par_min"], "null_worst_par_min")
    require_ok(b4_par < null_min_par and k_win == n_seeds, "BENT4_ALGEBRAIC_DOMINANCE_FAIL", f"b4={b4_par} min_null={null_min_par} wins={k_win}/{n_seeds}")

    b4_entry = bat["asm"]["entries"]["holo_wht_u64_bent4_batched"]
    b4_spills = require_strict_int(b4_entry["spill_stores_bytes"], "b4.ss") + require_strict_int(b4_entry["spill_loads_bytes"], "b4.sl")
    require_ok(b4_spills <= kg["bent4_ptxas_spills"], "BENT4_SPILL_NONZERO", f"b4_spills={b4_spills}")

    _, b4_tpj, b4_gbs = _verify_nvml_ratios(bat["nvml_runs"]["holo_wht_u64_bent4_batched"], "kg3.bent4")

    # Re-derive real-model INT4_g64 Had.16.3 + ActGram-EF win fraction across all 3 models (honest reporting!)
    wins = 0
    total = 0
    per_model_ef: dict[str, Any] = {}
    for mk in EXPECTED_MODELS:
        p2b = arm2_models[mk]["part_2b_stratified_packed_sqnr"]
        projs = p2b["projections"]
        m_wins = sum(1 for pv in projs.values() if pv["int4_g64"]["packed_had163_actgram_ef_db"] > pv["int4_g64"]["packed_dstar_u64_db"])
        m_tot = len(projs)
        require_ok(m_wins == require_strict_int(p2b["int4_had163_actgram_ef_beats_u64_count"], f"{mk}.ef_wins"), "EF_COUNT_MISMATCH", mk)
        wins += m_wins
        total += m_tot
        per_model_ef[mk] = {
            "int4_had163_ef_beats_u64": f"{m_wins}/{m_tot}",
            "frac": _nz(m_wins / max(m_tot, 1), 4),
            "nvfp4_had163_vs_u64_median_abs_diff_db": _nz(p2b["nvfp4_had163_vs_u64_median_abs_diff_db"], 4),
        }

    return {
        "pass": True,
        "independent_combinatorics": indep,
        "par_reduction_sylvester_over_bent4": _nz(par_red, 4),
        "par_reduction_sylvester_over_bent6": _nz(par_red6, 4),
        "bent4_worst_par": _nz(b4_par, 4),
        "bent4_null_dg_worst_par_min": _nz(null_min_par, 4),
        "bent4_dg_dominance_scope": "exact_deterministic_algebraic_dominance_not_statistical_hypothesis_test",
        "bent4_beats_random_dg_null": f"{k_win}/{n_seeds}",
        "archived_legacy_binomial_p_tautological": sign_p,
        "max_bent4_vs_u64_latency_ratio_prereg": kg["max_bent4_vs_u64_latency_ratio"],
        "bent4_vs_u64_latency_ratio": _nz(lat_ratio, 6),
        "bent4_nvml_gb_per_s": _nz(b4_gbs, 3),
        "bent4_nvml_tok4096_per_j": _nz(b4_tpj, 2),
        "real_model_had163_actgram_ef_int4_wins_total": f"{wins}/{total}",
        "real_model_had163_actgram_ef_int4_frac": _nz(wins / max(total, 1), 4),
        "per_model_had163_actgram_ef": per_model_ef,
    }


def verify_kg4_arm2_packed_and_sinkhorn(
    prereg: dict[str, Any], arm2_models: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    kg = prereg["kill_gates"]["KG4_arm2_true_packed_quant_and_live_sinkhorn"]
    max_inv_err = require_finite_float(kg["max_fp64_gauge_invariance_err"], "KG4.max_fp64_gauge_invariance_err")
    min_obs_err = require_finite_float(kg["min_fp64_obstruction_err"], "KG4.min_fp64_obstruction_err")
    summary: dict[str, Any] = {}
    for mk in EXPECTED_MODELS:
        d = arm2_models[mk]
        hf_id = str(d["hf_id"])
        require_ok(_FORBIDDEN_MODEL_SUBSTR not in hf_id.lower(), "OLD_QWEN25_FORBIDDEN", f"Forbidden model {hf_id}")
        require_ok(d["wikitext2_cal_sha256"] != d["wikitext2_test_sha256"], "WT2_CAL_TEST_OVERLAP", mk)

        # 2A FP64 Free-Gauge invariance & obstructions bound to PREREG thresholds
        p2a = d["part_2a_fp64_free_gauge"]
        inv_keys, obs_keys = _FP64_GAUGE_KEYS[mk]
        max_model_inv = max(require_finite_float(p2a[k], f"{mk}.2a.{k}") for k in inv_keys)
        min_model_obs = min(require_finite_float(p2a[k], f"{mk}.2a.{k}") for k in obs_keys)
        require_ok(p2a["invariance_pass"] is True and max_model_inv <= max_inv_err, "FP64_GAUGE_INV_FAIL", f"{mk}: err={max_model_inv}")
        require_ok(p2a["obstruction_pass"] is True and min_model_obs >= min_obs_err, "FP64_GAUGE_OBS_FAIL", f"{mk}: obs={min_model_obs}")

        # 2B Stratified TRUE-packed bit roundtrip + true NVFP4 bpw (4.50 + 32/K) derivation
        p2b = d["part_2b_stratified_packed_sqnr"]
        p2b_mm = require_strict_int(p2b["pack_bit_mismatches_total"], f"{mk}.2b_mm")
        require_ok(p2b_mm == kg["pack_roundtrip_bit_mismatches"], "PACK_ROUNDTRIP_MISMATCH", mk)
        require_ok(require_strict_int(p2b["sinkhorn_calls_total"], f"{mk}.2b_sk") >= kg["min_sinkhorn_calls_per_model"], "DEAD_SINKHORN", mk)
        proj_ks: list[int] = []
        for pk, pv in p2b["projections"].items():
            k_dim = require_strict_int(pv["shape"][1], f"{mk}.2b.{pk}.K")
            require_ok(k_dim > 0, "QUANT_SHAPE_INVALID", f"{mk}.{pk} K={k_dim}")
            proj_ks.append(k_dim)
        require_ok(len(proj_ks) > 0, "QUANT_SHAPE_INVALID", f"{mk} empty 2b projections")
        nvfp4_true_bpw_range = [_nz(4.50 + 32.0 / float(max(proj_ks)), 4), _nz(4.50 + 32.0 / float(min(proj_ks)), 4)]

        # 2C Full-model WikiText-2 TRUE-packed verification + LIVE Sinkhorn + R5 wrong_inv + R5 shuffled_cal
        arms = d["part_2c_full_model_wikitext2"]
        bf16_nll = require_finite_float(arms["bf16_reference"]["mean_nll"], f"{mk}.bf16_nll")
        bf16_ntok = require_strict_int(arms["bf16_reference"]["n_tokens"], f"{mk}.bf16_ntok")
        require_ok(bf16_ntok > 0, "WT2_TOKEN_COUNT_MISMATCH", f"{mk} bf16 n_tokens={bf16_ntok}")
        _, bf16_tpj, _ = _verify_nvml_ratios(arms["bf16_reference"]["nvml"], f"kg4.{mk}.bf16")
        pack_mm_sum = p2b_mm
        for ak, av in arms.items():
            ntok = require_strict_int(av["n_tokens"], f"{mk}.{ak}.n_tokens")
            require_ok(ntok == bf16_ntok, "WT2_TOKEN_COUNT_MISMATCH", f"{mk}.{ak} n_tokens={ntok} != {bf16_ntok}")
            mn = require_finite_float(av["mean_nll"], f"{mk}.{ak}.nll")
            ppl = require_finite_float(av["ppl"], f"{mk}.{ak}.ppl")
            require_ok(mn < 80.0, "PPL_CLAMP_HIT", f"{mk}.{ak} mean_nll={mn} >= 80.0")
            require_ok(ppl > 0.0 and abs(math.log(ppl) - mn) <= (1.0 / 1024.0), "PPL_EXP_MISMATCH", f"{mk}.{ak}")
            if ak == "bf16_reference":
                continue
            dn = require_finite_float(av["delta_nll_vs_bf16"], f"{mk}.{ak}.dnll")
            require_ok(abs(dn - (mn - bf16_nll)) <= (1.0 / 32768.0), "DNLL_RECALC_MISMATCH", f"{mk}.{ak} dn={dn} vs {mn - bf16_nll}")
            qm = av["quant_meta"]
            bpw = require_finite_float(qm["effective_model_bpw"], f"{mk}.{ak}.bpw")
            if ak.startswith("int4_g64"):
                require_ok(4.25 <= bpw <= 4.30, "QUANT_BPW_BOUNDS", f"{mk}.{ak} bpw={bpw}")
            else:
                require_ok(4.50 <= bpw <= 4.55, "QUANT_BPW_BOUNDS", f"{mk}.{ak} bpw={bpw}")
            require_ok(require_strict_int(qm["pack_roundtrip_calls"], f"{mk}.{ak}.pcalls") > 0, "PACK_CALLS_ZERO", f"{mk}.{ak}")
            pmm = require_strict_int(qm["pack_bit_mismatches"], f"{mk}.{ak}.pmm")
            require_ok(pmm == kg["pack_roundtrip_bit_mismatches"], "PACK_ROUNDTRIP_MISMATCH", f"{mk}.{ak}")
            pack_mm_sum += pmm
            require_ok(require_finite_float(qm["pack_max_dequant_diff"], f"{mk}.{ak}.pdeq") <= kg["max_pack_dequant_abs_err"], "PACK_DEQUANT_DIFF", f"{mk}.{ak}")
            if "freegauge_sinkhorn" in ak:
                sk_c = require_strict_int(qm["sinkhorn_calls"], f"{mk}.{ak}.sk")
                sk_dev = require_finite_float(qm["sinkhorn_max_dev_from_1"], f"{mk}.{ak}.skdev")
                require_ok(sk_c >= kg["min_sinkhorn_calls_per_model"] and sk_dev > kg["min_sinkhorn_ot_dev_from_id"], "DEAD_SINKHORN", f"{mk}.{ak} sk={sk_c} dev={sk_dev}")

        wrong_dn = require_finite_float(arms["nvfp4_g16__r5_wrong_inv"]["delta_nll_vs_bf16"], f"{mk}.wrong_inv")
        require_ok(wrong_dn >= kg["min_r5_wrong_inv_delta_nll"], "R5_WRONG_INV_NO_COLLAPSE", f"{mk} dn={wrong_dn}")

        # Gate archived R5 shuffled-calibration control against calibrated NVFP4 packed_dstar_u64
        shuf_dn = require_finite_float(arms["nvfp4_g16__r5_shuffled_cal"]["delta_nll_vs_bf16"], f"{mk}.r5_shuffled_cal")
        nv_u64_dn = require_finite_float(arms["nvfp4_g16__packed_dstar_u64"]["delta_nll_vs_bf16"], f"{mk}.nvfp4_dstar_u64")
        require_ok(shuf_dn > nv_u64_dn, "R5_SHUFFLED_CAL_BEATS_CALIBRATED", f"{mk} shuf={shuf_dn} <= cal={nv_u64_dn}")

        summary[mk] = {
            "hf_id": hf_id,
            "n_tokens": bf16_ntok,
            "fp64_invariance_pass": True,
            "fp64_obstruction_pass": True,
            "bf16_nll": _nz(bf16_nll, 6),
            "bf16_tok_per_j": _nz(bf16_tpj, 3),
            "int4_id_dnll": _nz(arms["int4_g64__packed_id"]["delta_nll_vs_bf16"], 6),
            "int4_dstar_u64_dnll": _nz(arms["int4_g64__packed_dstar_u64"]["delta_nll_vs_bf16"], 6),
            "int4_bent4_u64_dnll": _nz(arms["int4_g64__packed_bent4_u64"]["delta_nll_vs_bf16"], 6),
            "int4_freegauge_sinkhorn_dnll": _nz(arms["int4_g64__packed_freegauge_sinkhorn_sihcol"]["delta_nll_vs_bf16"], 6),
            "nvfp4_id_dnll": _nz(arms["nvfp4_g16__packed_id"]["delta_nll_vs_bf16"], 6),
            "nvfp4_dstar_u64_dnll": _nz(nv_u64_dn, 6),
            "nvfp4_freegauge_sinkhorn_dnll": _nz(arms["nvfp4_g16__packed_freegauge_sinkhorn_sihcol"]["delta_nll_vs_bf16"], 6),
            "nvfp4_reported_payload_plus_fp8_bpw": 4.5,
            "nvfp4_true_bpw_with_fp32_global_scale_range": nvfp4_true_bpw_range,
            "r5_shuffled_cal_dnll": _nz(shuf_dn, 6),
            "r5_shuffled_cal_vs_dstar_u64_ratio": _nz(shuf_dn / nv_u64_dn, 2),
            "r5_wrong_inv_dnll": _nz(wrong_dn, 4),
            "sinkhorn_calls": require_strict_int(arms["int4_g64__packed_freegauge_sinkhorn_sihcol"]["quant_meta"]["sinkhorn_calls"], "sk"),
            "pack_bit_mismatches": pack_mm_sum,
        }
    return {
        "pass": True,
        "ppl_rederivation_scope": "verified_n_tokens_delta_nll_and_unclamped_log_ppl_identity_raw_per_token_nlls_not_archived",
        "nvfp4_bpw_scope": "4.50_bpw_payload_plus_fp8_block_scales_excl_per_row_fp32_global_scale_32_over_K_included_in_packed_bytes",
        "models": summary,
    }


def verify_kg5_xt08_constellation(
    prereg: dict[str, Any], arm2_models: dict[str, dict[str, Any]], cross_model: dict[str, Any]
) -> dict[str, Any]:
    kg4 = prereg["kill_gates"]["KG4_arm2_true_packed_quant_and_live_sinkhorn"]
    kg5 = prereg["kill_gates"]["KG5_xt08_constellation_vs_freegauge_ot"]
    max_p = require_finite_float(kg5["max_bootstrap_p"], "KG5.max_bootstrap_p")
    prereg_min_mis = require_strict_int(kg5["min_matched_beats_mismatched_regimes"], "KG5.min_matched_beats_mismatched_regimes")

    cross_pairs = cross_model["cross_model_pairs"]
    require_ok(len(cross_pairs) == 6, "XT08_CROSS_PAIR_COUNT", f"Expected 6 cross-model pairs, got {len(cross_pairs)}")

    all_pairs: list[tuple[str, dict[str, Any]]] = []
    for mk in EXPECTED_MODELS:
        all_pairs.append((f"{mk}_within_bf16", arm2_models[mk]["part_2d_within_model_xt08_bf16"]))
        all_pairs.append((f"{mk}_within_nvfp4", arm2_models[mk]["part_2d_within_model_xt08_nvfp4"]))
    for pk, pv in sorted(cross_pairs.items()):
        all_pairs.append((pk, pv))

    pair_aliased_map: dict[str, bool] = {}
    aliased_pairs_count = 0
    for pname, pv in all_pairs:
        ms = pv["methods"]
        for mkey in _ALL_XT08_METHODS:
            rval = require_finite_float(ms[mkey]["r10"], f"{pname}.{mkey}.r10")
            require_ok(0.0 <= rval <= 1.0, "XT08_R10_BOUNDS", f"{pname}.{mkey} r10={rval}")
        ot = ms["freegauge_sinkhorn_jvp_ot"]["sinkhorn_ot"]
        require_ok(ot["non_identity_verified"] is True, "SINKHORN_OT_IDENTITY", f"{pname} OT non-identity false")
        dev = require_finite_float(ot["frob_dev_from_id"], f"{pname}.ot_dev")
        merr = require_finite_float(ot["marginal_err"], f"{pname}.ot_merr")
        require_ok(dev >= kg4["min_sinkhorn_ot_dev_from_id"], "SINKHORN_OT_IDENTITY", f"{pname} dev={dev}")
        require_ok(merr <= kg4["max_sinkhorn_ot_marginal_err"], "SINKHORN_OT_MARG", f"{pname} merr={merr}")
        shuf_r10 = require_finite_float(ms["null_shuffled_pairs"]["r10"], f"{pname}.shuf")
        require_ok(shuf_r10 <= kg5["max_shuffled_null_r10"], "XT08_SHUFFLED_HIGH", f"{pname} shuf={shuf_r10}")
        rand_orth_r10 = require_finite_float(ms["null_random_orth"]["r10"], f"{pname}.rand_orth")
        require_ok(rand_orth_r10 <= kg5["max_shuffled_null_r10"], "XT08_RANDOM_ORTH_HIGH", f"{pname} rand_orth={rand_orth_r10}")

        p_raw = require_finite_float(pv["bootstrap_p_freegauge_ot_vs_raw_od"], f"{pname}.p_raw")
        p_mis = require_finite_float(pv["bootstrap_p_freegauge_ot_vs_mismatched"], f"{pname}.p_mis")
        require_ok(0.0 <= p_raw <= 1.0 and 0.0 <= p_mis <= 1.0, "XT08_P_BOUNDS", f"{pname} p={p_raw}/{p_mis}")

        # Explicit P1-1 aliasing audit: detect & disclose raw_od aliasing; fail closed on unflagged collapse
        raw_m = ms["raw_procrustes_od"]
        mis_m = ms["null_mismatched_gauge"]
        mis_mode = str(pv["mismatched_gauge_mode"])
        metrics_same = (
            mis_m["r10"] == raw_m["r10"]
            and mis_m["mean_cosine"] == raw_m["mean_cosine"]
            and mis_m["r1"] == raw_m["r1"]
            and mis_m["r5"] == raw_m["r5"]
        )
        if mis_mode == "raw_od":
            require_ok(
                metrics_same and p_mis == p_raw,
                "MISMATCHED_NULL_ALIAS_INCONSISTENT",
                f"{pname} mode=raw_od disagrees with raw_procrustes_od",
            )
            pair_aliased_map[pname] = True
            aliased_pairs_count += 1
        else:
            require_ok(
                mis_m["r10"] != raw_m["r10"],
                "MISMATCHED_NULL_ALIASED",
                f"{pname} mode={mis_mode!r} collapsed mis_r10={mis_m['r10']} == raw_r10={raw_m['r10']}",
            )
            pair_aliased_map[pname] = False

    # Sub-regime A: Within-model NVFP4 retention gated ONLY on true distinct non-aliased comparisons
    nvfp4_beats_raw = 0
    nvfp4_beats_distinct_mis = 0
    win_p_raw: list[float] = []
    win_p_distinct_mis: list[float] = []
    distinct_mis_models: list[str] = []
    aliased_mis_models: list[str] = []
    within_summary: dict[str, Any] = {}
    for mk in EXPECTED_MODELS:
        bf = arm2_models[mk]["part_2d_within_model_xt08_bf16"]
        nv = arm2_models[mk]["part_2d_within_model_xt08_nvfp4"]
        ms_nv = nv["methods"]
        fg_r10 = require_finite_float(ms_nv["freegauge_sinkhorn_jvp_ot"]["r10"], f"{mk}.nv.fg")
        raw_r10 = require_finite_float(ms_nv["raw_procrustes_od"]["r10"], f"{mk}.nv.raw")
        mis_r10 = require_finite_float(ms_nv["null_mismatched_gauge"]["r10"], f"{mk}.nv.mis")
        p_raw = require_finite_float(nv["bootstrap_p_freegauge_ot_vs_raw_od"], f"{mk}.nv.p_raw")
        p_mis = require_finite_float(nv["bootstrap_p_freegauge_ot_vs_mismatched"], f"{mk}.nv.p_mis")
        nv_aliased = pair_aliased_map[f"{mk}_within_nvfp4"]
        bf_aliased = pair_aliased_map[f"{mk}_within_bf16"]
        if fg_r10 > raw_r10 and p_raw <= max_p:
            nvfp4_beats_raw += 1
            win_p_raw.append(p_raw)
        if nv_aliased:
            aliased_mis_models.append(mk)
        else:
            distinct_mis_models.append(mk)
            if fg_r10 > mis_r10 and p_mis <= max_p:
                nvfp4_beats_distinct_mis += 1
                win_p_distinct_mis.append(p_mis)
        within_summary[mk] = {
            "bf16_mismatched_gauge_mode": str(bf["mismatched_gauge_mode"]),
            "bf16_mismatched_aliases_raw_od": bf_aliased,
            "bf16_raw_r10": bf["methods"]["raw_procrustes_od"]["r10"],
            "bf16_wp35_r10": bf["methods"]["constellation_wp_a035_g005"]["r10"],
            "bf16_fg_ot_r10": bf["methods"]["freegauge_sinkhorn_jvp_ot"]["r10"],
            "bf16_mismatched_r10": bf["methods"]["null_mismatched_gauge"]["r10"],
            "nvfp4_mismatched_gauge_mode": str(nv["mismatched_gauge_mode"]),
            "nvfp4_mismatched_aliases_raw_od": nv_aliased,
            "nvfp4_raw_r10": raw_r10,
            "nvfp4_wp35_r10": ms_nv["constellation_wp_a035_g005"]["r10"],
            "nvfp4_fg_ot_r10": fg_r10,
            "nvfp4_mismatched_r10": mis_r10,
            "nvfp4_p_vs_raw": p_raw,
            "nvfp4_p_vs_mismatched": p_mis,
            "nvfp4_shuffled_r10": ms_nv["null_shuffled_pairs"]["r10"],
            "nvfp4_random_orth_r10": ms_nv["null_random_orth"]["r10"],
        }

    require_ok(nvfp4_beats_raw >= kg5["min_obstructed_regimes_beating_raw_od"], "XT08_RAW_OD_GATE", f"beats_raw={nvfp4_beats_raw}")
    require_ok(len(distinct_mis_models) >= 1, "MISMATCHED_NULL_ALIASED", "0 distinct non-aliased mismatched-gauge within-model regimes")
    require_ok(
        nvfp4_beats_distinct_mis == len(distinct_mis_models),
        "MISMATCHED_GAUGE_WIN",
        f"distinct beats_mis={nvfp4_beats_distinct_mis}/{len(distinct_mis_models)}",
    )
    within_prereg_distinct_mis_pass = nvfp4_beats_distinct_mis >= prereg_min_mis

    # Sub-regime B: Cross-model constellation (6 pairs) — full audit, tamper detection, and honest falsification gate
    cross_summary: dict[str, Any] = {}
    cross_regressed = 0
    cross_tied = 0
    cross_beats_raw_sig = 0
    diag_on_gemma4 = 0
    regressed_fg_vals: list[float] = []
    regressed_raw_vals: list[float] = []
    cross_p_raw_vals: list[float] = []
    for pk, pv in sorted(cross_pairs.items()):
        ms = pv["methods"]
        raw_r10 = require_finite_float(ms["raw_procrustes_od"]["r10"], f"{pk}.raw")
        wp35_r10 = require_finite_float(ms["constellation_wp_a035_g005"]["r10"], f"{pk}.wp35")
        fg_r10 = require_finite_float(ms["freegauge_sinkhorn_jvp_ot"]["r10"], f"{pk}.fg_ot")
        mis_r10 = require_finite_float(ms["null_mismatched_gauge"]["r10"], f"{pk}.mis")
        ridge_r10 = require_finite_float(ms["variance_matched_ridge"]["r10"], f"{pk}.ridge")
        herd_r10 = require_finite_float(ms["optimized_lenses_herded_100"]["r10"], f"{pk}.herded")
        shuf_r10 = require_finite_float(ms["null_shuffled_pairs"]["r10"], f"{pk}.shuf")
        rand_orth_r10 = require_finite_float(ms["null_random_orth"]["r10"], f"{pk}.rand_orth")

        p_raw = require_finite_float(pv["bootstrap_p_freegauge_ot_vs_raw_od"], f"{pk}.p_raw")
        p_mis = require_finite_float(pv["bootstrap_p_freegauge_ot_vs_mismatched"], f"{pk}.p_mis")
        # Fail closed if a non-winning cross-model pair claims a significant bootstrap p-value
        require_ok(
            not (fg_r10 <= raw_r10 and p_raw <= max_p) and not (fg_r10 <= mis_r10 and p_mis <= max_p),
            "XT08_CROSS_METRIC_TAMPER",
            f"{pk} fg_ot={fg_r10} raw={raw_r10} mis={mis_r10} claims p={p_raw}/{p_mis}",
        )

        gauge_mode = str(pv["matched_gauge_mode"])
        if gauge_mode == "diag" and "__to__gemma4_31b__" in pk:
            diag_on_gemma4 += 1

        cross_p_raw_vals.append(p_raw)
        if fg_r10 < raw_r10:
            cross_regressed += 1
            regressed_fg_vals.append(fg_r10)
            regressed_raw_vals.append(raw_r10)
            outcome = "REGRESSED"
        elif fg_r10 == raw_r10:
            cross_tied += 1
            outcome = "TIED"
        elif p_raw <= max_p:
            cross_beats_raw_sig += 1
            outcome = "WIN_SIG"
        else:
            outcome = "WIN_NONSIG"

        cross_summary[pk] = {
            "matched_gauge_mode": gauge_mode,
            "mismatched_gauge_mode": str(pv["mismatched_gauge_mode"]),
            "mismatched_aliases_raw_od": pair_aliased_map[pk],
            "raw_r10": raw_r10,
            "wp35_r10": wp35_r10,
            "fg_ot_r10": fg_r10,
            "mismatched_r10": mis_r10,
            "ridge_r10": ridge_r10,
            "herded_100_r10": herd_r10,
            "shuffled_r10": shuf_r10,
            "random_orth_r10": rand_orth_r10,
            "p_vs_raw": p_raw,
            "p_vs_mismatched": p_mis,
            "fg_ot_vs_raw_outcome": outcome,
        }

    cross_transfer_pass = cross_regressed == 0 and cross_beats_raw_sig > 0
    return {
        "pass": within_prereg_distinct_mis_pass and cross_transfer_pass,
        "sinkhorn_ot_alignment_scope": "primal_barycentric_coupling_only_jvp_envelope_diagnostic_unused_in_W",
        "within_model_distinct_comparisons_pass": True,
        "within_model_prereg_distinct_mismatched_pass": within_prereg_distinct_mis_pass,
        "within_model_nvfp4_pass": within_prereg_distinct_mis_pass,
        "within_model_status": (
            "PASS" if within_prereg_distinct_mis_pass else "PARTIAL_DISTINCT_COMPARISONS_PASS_PREREG_MISMATCHED_ALIASED_1OF2"
        ),
        "cross_model_transfer_pass": cross_transfer_pass,
        "cross_model_status": "PASS_CROSS_MODEL" if cross_transfer_pass else "FALSIFIED_CROSS_MODEL",
        "sinkhorn_ot_non_identity_pairs_verified": len(all_pairs),
        "mismatched_null_aliased_pairs": aliased_pairs_count,
        "mismatched_null_total_pairs": len(all_pairs),
        "mismatched_null_aliased_ratio": f"{aliased_pairs_count}/{len(all_pairs)}",
        "mismatched_null_distinct_pairs": len(all_pairs) - aliased_pairs_count,
        "within_model_nvfp4_aliased_regimes": aliased_mis_models,
        "within_model_nvfp4_distinct_mismatched_regimes": distinct_mis_models,
        "prereg_min_matched_beats_mismatched_regimes": prereg_min_mis,
        "max_bootstrap_p_prereg": max_p,
        "within_model_total_regimes": len(EXPECTED_MODELS),
        "nvfp4_regimes_beating_raw_od_sig": nvfp4_beats_raw,
        "nvfp4_regimes_beating_distinct_mismatched_sig": nvfp4_beats_distinct_mis,
        "within_model_max_win_p_vs_raw": max(win_p_raw),
        "within_model_max_win_p_vs_distinct_mismatched": max(win_p_distinct_mis),
        "within_model_max_shuffled_r10": max(w["nvfp4_shuffled_r10"] for w in within_summary.values()),
        "within_model_max_random_orth_r10": max(w["nvfp4_random_orth_r10"] for w in within_summary.values()),
        "within_model_regimes": within_summary,
        "cross_model_summary": {
            "total_pairs": len(cross_summary),
            "mismatched_aliased_pairs": sum(1 for v in cross_summary.values() if v["mismatched_aliases_raw_od"]),
            "fg_ot_regressed_vs_raw_count": cross_regressed,
            "fg_ot_tied_vs_raw_count": cross_tied,
            "fg_ot_beats_raw_sig_count": cross_beats_raw_sig,
            "diag_forced_on_gemma4_o_dh_count": diag_on_gemma4,
            "min_p_vs_raw": min(cross_p_raw_vals),
            "max_p_vs_raw": max(cross_p_raw_vals),
            "fg_ot_r10_range_on_regressed": [min(regressed_fg_vals), max(regressed_fg_vals)] if regressed_fg_vals else [],
            "raw_od_r10_range_on_regressed": [min(regressed_raw_vals), max(regressed_raw_vals)] if regressed_raw_vals else [],
        },
        "cross_model_hub_pairs": cross_summary,
    }


def _loglog_ols_slope(pairs: list[tuple[float, float]], label: str) -> float:
    require_ok(len(pairs) >= 2, "ARM3_BCH_SWEEP_INVALID", f"{label} needs >=2 sweep points")
    lx: list[float] = []
    ly: list[float] = []
    for x, y in pairs:
        require_ok(x > 0.0 and y > 0.0, "ARM3_BCH_SWEEP_INVALID", f"{label} non-positive point ({x}, {y})")
        lx.append(math.log(x))
        ly.append(math.log(y))
    mx = sum(lx) / float(len(lx))
    my = sum(ly) / float(len(ly))
    denom = sum((a - mx) * (a - mx) for a in lx)
    require_ok(denom > 0.0, "ARM3_BCH_SWEEP_INVALID", f"{label} zero log-tau variance")
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly, strict=True)) / denom


def verify_kg6_xt09_so3_strang(prereg: dict[str, Any], arm3: dict[str, Any]) -> dict[str, Any]:
    kg4 = prereg["kill_gates"]["KG4_arm2_true_packed_quant_and_live_sinkhorn"]
    kg = prereg["kill_gates"]["KG6_xt09_so3_cayley_strang_bch_ot"]
    col = arm3["collinearity_and_smw"]
    ig = arm3["integrator_and_ot_w2"]

    n_triples = require_strict_int(col["n_triples_total"], "n_triples_total")
    n_collinear = require_strict_int(col["n_collinear_near_collinear"], "n_collinear_near_collinear")
    require_ok(n_triples > 0 and 0 < n_collinear <= n_triples, "ARM3_TRIPLE_COUNT_BOUNDS", f"col={n_collinear}/{n_triples}")

    require_ok(require_strict_int(col["cayley_nan_count"], "cayley_nans") == kg["cayley_collinear_nan_count"], "CAYLEY_NAN_NONZERO", str(col))
    require_ok(require_strict_int(col["gram_schmidt_nan_count"], "gs_nans") > 0, "GS_NO_SINGULARITY", str(col))
    cay_err = require_finite_float(col["cayley_max_ortho_err"], "cayley_ortho")
    require_ok(cay_err <= kg["max_cayley_ortho_err"], "CAYLEY_ORTHO_DRIFT", f"cay_err={cay_err}")

    strang_ortho = require_finite_float(ig["cayley_palindromic_strang_bch"]["final_max_ortho_err"], "strang_ortho")
    require_ok(strang_ortho <= kg["max_cayley_ortho_err"], "CAYLEY_ORTHO_DRIFT", f"strang_ortho={strang_ortho}")
    euler_ortho = require_finite_float(ig["onesided_euler_redraw"]["final_max_ortho_err"], "euler_ortho")
    require_ok(euler_ortho >= kg["min_euler_ortho_err"], "EULER_NO_DRIFT", f"euler_ortho={euler_ortho}")

    euler_drops = require_strict_int(ig["onesided_euler_redraw"]["redraw_filter_drops"], "euler_drops")
    total_steps = require_strict_int(ig["langevin_n_traj"], "langevin_n_traj") * require_strict_int(ig["langevin_steps"], "langevin_steps")
    require_ok(0 <= euler_drops <= total_steps and total_steps > 0, "ARM3_REDRAW_DROPS_BOUNDS", f"drops={euler_drops}/{total_steps}")

    # Re-derive Strang & Trotter BCH order slopes from bch_deterministic_sweep via exact log-log OLS
    sweep = ig["bch_deterministic_sweep"]
    strang_pairs = [
        (require_finite_float(r["tau"], "sweep.tau"), require_finite_float(r["strang_cayley_mean_abs_dH"], "sweep.strang"))
        for r in sweep
    ]
    trotter_pairs = [
        (require_finite_float(r["tau"], "sweep.tau"), require_finite_float(r["trotter_mean_abs_dH"], "sweep.trotter"))
        for r in sweep
    ]
    strang_ols = _loglog_ols_slope(strang_pairs, "strang_bch")
    trotter_ols = _loglog_ols_slope(trotter_pairs, "trotter_bch")
    slope = require_finite_float(ig["strang_bch_order_slope"], "strang_slope")
    trotter_slope = require_finite_float(ig["trotter_bch_order_slope"], "trotter_slope")
    require_ok(
        abs(slope - strang_ols) <= (1.0 / 1024.0) and abs(trotter_slope - trotter_ols) <= (1.0 / 1024.0),
        "ARM3_BCH_SLOPE_RECALC_MISMATCH",
        f"strang={slope}/{strang_ols:.5f} trotter={trotter_slope}/{trotter_ols:.5f}",
    )
    require_ok(slope >= kg["min_strang_bch_order_slope"], "STRANG_SLOPE_LOW", f"slope={slope}")
    require_ok(0.5 <= trotter_slope <= 1.5 and slope > trotter_slope, "TROTTER_SLOPE_INVALID", f"trotter={trotter_slope} strang={slope}")

    mh = require_finite_float(ig["cayley_palindromic_strang_bch"]["mean_mh_accept_prob"], "strang_mh")
    require_ok(mh >= kg["min_strang_mh_accept"], "STRANG_MH_LOW", f"mh={mh}")

    # Gate non-identity (frob_dev_from_id), marginal_err, and div_sq == w2^2 across ALL 4 Arm 3 Sinkhorn OT couplings
    ot_e = ig["cayley_palindromic_strang_bch"]["sinkhorn_jvp_energy_w2"]
    ot_t = ig["cayley_palindromic_strang_bch"]["sinkhorn_jvp_torus_w2"]
    ot_e_bad = ig["onesided_euler_redraw"]["sinkhorn_jvp_energy_w2"]
    ot_t_bad = ig["onesided_euler_redraw"]["sinkhorn_jvp_torus_w2"]
    max_marg = require_finite_float(kg4["max_sinkhorn_ot_marginal_err"], "KG4.max_sinkhorn_ot_marginal_err")
    min_dev = require_finite_float(kg["min_sinkhorn_ot_dev_from_id"], "KG6.min_sinkhorn_ot_dev_from_id")
    for ot_lbl, ot_rec in (
        ("strang_energy", ot_e),
        ("strang_torus", ot_t),
        ("euler_energy", ot_e_bad),
        ("euler_torus", ot_t_bad),
    ):
        dev = require_finite_float(ot_rec["frob_dev_from_id"], f"arm3.{ot_lbl}.dev")
        require_ok(
            ot_rec["non_identity_verified"] is True and dev >= min_dev,
            "SINKHORN_OT_IDENTITY",
            f"Arm 3 {ot_lbl} Sinkhorn OT degenerated: dev={dev}",
        )
        merr = require_finite_float(ot_rec["marginal_err"], f"arm3.{ot_lbl}.merr")
        require_ok(merr <= max_marg, "ARM3_SINKHORN_OT_MARG", f"Arm 3 {ot_lbl} marginal_err={merr} > {max_marg}")
        w2_v = require_finite_float(ot_rec["sinkhorn_w2"], f"arm3.{ot_lbl}.w2")
        div_sq = require_finite_float(ot_rec["sinkhorn_div_sq"], f"arm3.{ot_lbl}.div_sq")
        require_ok(w2_v > 0.0 and abs(div_sq - w2_v * w2_v) <= (1.0 / 16384.0), "ARM3_W2_SQ_MISMATCH", f"{ot_lbl} div_sq={div_sq} vs {w2_v * w2_v}")

    # Independently re-derive E-W2 and T-W2 percentage reductions from archived sinkhorn_w2 operands
    e_red = require_finite_float(ig["energy_w2_reduction_pct"], "e_w2_red")
    t_red = require_finite_float(ig["torus_w2_reduction_pct"], "t_w2_red")
    e_red_calc = 100.0 * (ot_e_bad["sinkhorn_w2"] - ot_e["sinkhorn_w2"]) / ot_e_bad["sinkhorn_w2"]
    t_red_calc = 100.0 * (ot_t_bad["sinkhorn_w2"] - ot_t["sinkhorn_w2"]) / ot_t_bad["sinkhorn_w2"]
    require_ok(
        abs(e_red - e_red_calc) <= (1.0 / 1024.0) and abs(t_red - t_red_calc) <= (1.0 / 1024.0),
        "ARM3_W2_RED_RECALC_MISMATCH",
        f"e={e_red}/{e_red_calc:.5f} t={t_red}/{t_red_calc:.5f}",
    )
    require_ok(e_red >= kg["min_ot_w2_reduction_pct"] and t_red >= kg["min_ot_w2_reduction_pct"], "OT_W2_RED_LOW", f"e={e_red}, t={t_red}")

    euler_diag_exp = require_finite_float(ig["onesided_euler_redraw"]["mean_mh_accept_prob"], "euler_diag_exp")
    require_ok(0.0 <= euler_diag_exp <= 1.0, "ARM3_EULER_DIAG_BOUNDS", f"euler_diag_exp={euler_diag_exp}")
    return {
        "pass": True,
        "n_triples_total": n_triples,
        "n_collinear_near_collinear": n_collinear,
        "gram_schmidt_collinear_nans": col["gram_schmidt_nan_count"],
        "cayley_collinear_nans": col["cayley_nan_count"],
        "cayley_max_ortho_err": cay_err,
        "strang_final_ortho_err": strang_ortho,
        "euler_final_ortho_err": euler_ortho,
        "trotter_bch_slope": trotter_slope,
        "strang_bch_slope": slope,
        "euler_baseline_scope": "unprojected_explicit_euler_with_unadjusted_redraw_filter_no_mh_applied_and_baseline_only_clamps_v50_r00_5",
        "euler_mh_applied_per_source_audit": False,
        "ot_w2_methodology_scope": "baseline_only_clamps_v_pm50_r00_pm5_and_per_term_adaptive_eps_eff_jvp_envelope_diagnostic_only",
        "euler_diag_mean_exp_neg_dH": euler_diag_exp,
        "euler_redraw_drops": euler_drops,
        "euler_total_steps": total_steps,
        "euler_redraw_drop_pct": _nz(100.0 * euler_drops / total_steps, 2),
        "strang_mh_accept": mh,
        "energy_w2_reduction_pct": e_red,
        "torus_w2_reduction_pct": t_red,
        "arm3_ot_max_marginal_err": max(ot_e["marginal_err"], ot_t["marginal_err"], ot_e_bad["marginal_err"], ot_t_bad["marginal_err"]),
        "arm3_ot_min_frob_dev_from_id": min(ot_e["frob_dev_from_id"], ot_t["frob_dev_from_id"], ot_e_bad["frob_dev_from_id"], ot_t_bad["frob_dev_from_id"]),
    }


def verify_nvml_stream(
    rec: dict[str, Any], label: str, kg7: dict[str, Any], *, max_power_w: float = 600.0
) -> dict[str, Any]:
    require_ok(rec.get("telemetry_complete") is True, "NVML_INCOMPLETE", f"{label} incomplete")
    poll_ok = require_strict_int(rec["poll_ok"], f"{label}.poll_ok")
    poll_fail = require_strict_int(rec["poll_fail"], f"{label}.poll_fail")
    thr_ok = require_strict_int(rec["thr_ok"], f"{label}.thr_ok")
    thr_fail = require_strict_int(rec["thr_fail"], f"{label}.thr_fail")
    require_ok(poll_ok >= kg7["min_nvml_poll_ok"] and poll_fail <= kg7["max_nvml_poll_fail"], "NVML_POLL_FAIL", label)
    require_ok(thr_ok >= kg7["min_nvml_thr_ok"] and thr_fail <= kg7["max_nvml_thr_fail"], "NVML_THR_FAIL", label)
    mask = require_strict_int(rec["throttle_mask_or"], f"{label}.mask")
    require_ok(
        (mask & ~_NVML_KNOWN_BITS) == 0,
        "NVML_UNKNOWN_THROTTLE_BIT",
        f"{label} unknown 64-bit throttle mask={hex(mask)}",
    )
    hw_thr = bool(mask & _NVML_DISALLOWED_THROTTLE_MASK)
    require_ok(not hw_thr, "NVML_HW_THERMAL_THROTTLE", f"{label} mask={hex(mask)}")
    pw, tpj, gbs = _verify_nvml_ratios(rec, label)
    temp = require_finite_float(rec["peak_temp_c"], f"{label}.temp")
    require_ok(1.0 <= pw <= max_power_w and 0.0 < temp <= 115.0, "NVML_BOUNDS", f"{label} W={pw} limit={max_power_w} T={temp}")
    require_ok(rec.get("disclaimer") == _ENERGY_DISCLAIMER, "NVML_DISCLAIMER", f"{label} missing disclaimer")
    return {
        "label": label,
        "power_w": pw,
        "tok_per_j": tpj,
        "gb_per_s": gbs,
        "peak_temp_c": temp,
        "hw_thermal_throttle": hw_thr,
        "sw_power_cap_0x4": bool(mask & 4),
    }


def verify_kg7_nvml_and_hygiene(
    prereg: dict[str, Any],
    arm1: dict[str, Any],
    arm2_models: dict[str, dict[str, Any]],
    arm3: dict[str, Any],
    study_dir: Path,
    check_sha256sums: bool = True,
    gpu_power_limit_w: float = 600.0,
) -> dict[str, Any]:
    kg7 = prereg["kill_gates"]["KG7_nvml_telemetry_and_hygiene"]
    expected_streams = len(EXPECTED_NCU_FILES) + 1 + len(EXPECTED_MODELS) * len(EXPECTED_ARM2_NVML_ARMS)
    nvml_checked: list[dict[str, Any]] = []
    for k, nv in sorted(arm1["batched_sm120_ptx"]["nvml_runs"].items()):
        nvml_checked.append(verify_nvml_stream(nv, f"arm1.{k}", kg7, max_power_w=gpu_power_limit_w))
    nvml_checked.append(
        verify_nvml_stream(arm3["integrator_and_ot_w2"]["nvml_gpu_benchmark"], "arm3.cayley_strang", kg7, max_power_w=gpu_power_limit_w)
    )
    for mk in EXPECTED_MODELS:
        p2c = arm2_models[mk]["part_2c_full_model_wikitext2"]
        for ak in EXPECTED_ARM2_NVML_ARMS:
            require_ok(ak in p2c and "nvml" in p2c[ak], "NVML_STREAM_COUNT", f"Missing NVML stream for {mk}.{ak}")
            nvml_checked.append(verify_nvml_stream(p2c[ak]["nvml"], f"arm2.{mk}.{ak}", kg7, max_power_w=gpu_power_limit_w))

    require_ok(len(nvml_checked) == expected_streams, "NVML_STREAM_COUNT", f"Expected {expected_streams} NVML streams, got {len(nvml_checked)}")
    hw_thr_cnt = sum(1 for x in nvml_checked if x["hw_thermal_throttle"])
    sw_cap_recs = [x for x in nvml_checked if x["sw_power_cap_0x4"]]
    sw_cap_cnt = len(sw_cap_recs)
    sw_cap_range = (
        [_nz(min(x["power_w"] for x in sw_cap_recs), 2), _nz(max(x["power_w"] for x in sw_cap_recs), 2)]
        if sw_cap_recs
        else []
    )
    sw_cap_by_source: dict[str, int] = {}
    for x in sw_cap_recs:
        parts = x["label"].split(".")
        src = parts[1] if len(parts) >= 2 else x["label"]
        sw_cap_by_source[src] = sw_cap_by_source.get(src, 0) + 1

    # Recursive directory hygiene (followlinks=False): 0 pyc, 0 ELF, 0 CR, 0 symlinks, 0 host path leaks (incl. .sass & .err)
    disk_files: dict[str, str] = {}
    for root, dirs, files in os.walk(study_dir, followlinks=False):
        dirs.sort()
        files.sort()
        rpath = Path(root)
        for dname in dirs:
            dp = rpath / dname
            require_ok(not dp.is_symlink(), "SYMLINK_FORBIDDEN", str(dp.relative_to(study_dir)))
            require_ok(dname != "__pycache__", "PYCACHE_FORBIDDEN", str(dp.relative_to(study_dir)))
        for fname in files:
            fp = rpath / fname
            rel = fp.relative_to(study_dir).as_posix()
            require_ok(not fp.is_symlink(), "SYMLINK_FORBIDDEN", rel)
            low = fname.lower()
            require_ok(not low.endswith((".pyc", ".pyo", ".cubin", ".npy", ".npz", ".pkl")), "ARTIFACT_FORBIDDEN", rel)
            raw = read_bytes_nofollow(study_dir, rel)
            require_ok(not raw.startswith(b"\x7fELF"), "ELF_FORBIDDEN", rel)
            if low.endswith(_TEXT_HYGIENE_EXTS):
                require_ok(b"\r" not in raw, "CR_BYTE_FORBIDDEN", rel)
                txt = raw.decode("utf-8")
                require_ok(_HOME_NEEDLE not in txt and _USERS_NEEDLE not in txt, "HOST_PATH_LEAK", rel)
            if rel != "SHA256SUMS":
                disk_files[rel] = hashlib.sha256(raw).hexdigest()

    sha_count = 0
    if check_sha256sums:
        sha_raw = read_bytes_nofollow(study_dir, "SHA256SUMS").decode("utf-8")
        listed: dict[str, str] = {}
        for ln in sha_raw.splitlines():
            if not ln.strip():
                continue
            m = _SHA_LINE_RE.match(ln)
            require_ok(m is not None, "SHA256SUMS_FORMAT", f"Malformed line: {ln!r}")
            digest, rel_f = m.group(1), m.group(2)
            require_ok(rel_f not in listed, "SHA256SUMS_DUP", rel_f)
            listed[rel_f] = digest
        require_ok(set(listed.keys()) == set(disk_files.keys()), "SHA256SUMS_FILE_SET", f"diff={set(listed)^set(disk_files)}")
        for rel_f, digest in listed.items():
            require_ok(disk_files[rel_f] == digest, "SHA256SUMS_MISMATCH", rel_f)
        sha_count = len(listed)

    return {
        "pass": True,
        "nvml_streams_verified": len(nvml_checked),
        "nvml_power_limit_w": _nz(gpu_power_limit_w, 2),
        "hw_thermal_throttle_records": hw_thr_cnt,
        "sw_power_cap_0x4_records": sw_cap_cnt,
        "sw_power_cap_0x4_by_source": dict(sorted(sw_cap_by_source.items())),
        "sw_power_cap_power_w_range": sw_cap_range,
        "max_temp_c": _nz(max(x["peak_temp_c"] for x in nvml_checked), 2),
        "hygiene_extensions_checked": list(_TEXT_HYGIENE_EXTS),
        "hygiene_files_verified": len(disk_files),
        "sha256sums_entries_verified": sha_count,
    }


# ---------------------------------------------------------------------------
# Full Verdict Re-Derivation & Deterministic Markdown Report Renderer
# ---------------------------------------------------------------------------

def load_raw_bundle(study_dir: Path) -> dict[str, Any]:
    prereg = parse_json_strict(read_bytes_nofollow(study_dir, "PREREG_BREV_POLY_SM120.json"), "PREREG")
    spend = parse_json_strict(read_bytes_nofollow(study_dir, "BREV_SPEND_RECEIPT.json"), "BREV_SPEND_RECEIPT")
    post_del = read_bytes_nofollow(study_dir, "brev_ls_post_delete_zero.txt").decode("utf-8")
    gpu_csv = read_bytes_nofollow(study_dir, "results/gpu_summary.csv").decode("utf-8")
    arm1 = parse_json_strict(read_bytes_nofollow(study_dir, "results/arm1_holoemit_xt07/arm1_holoemit_u64_xt07.json"), "arm1")
    arm3 = parse_json_strict(read_bytes_nofollow(study_dir, "results/arm3_so3_xt09/arm3_so3_cayley_strang_xt09.json"), "arm3")
    cross = parse_json_strict(read_bytes_nofollow(study_dir, "results/arm2_models_xt08/arm2_cross_model_constellation_xt08.json"), "cross")
    arm2 = {
        mk: parse_json_strict(read_bytes_nofollow(study_dir, f"results/arm2_models_xt08/arm2_{mk}.json"), f"arm2_{mk}")
        for mk in EXPECTED_MODELS
    }
    wht_ptx = read_bytes_nofollow(study_dir, "kernels/wht_u64_sm120.ptx")
    tier1_ptx = read_bytes_nofollow(study_dir, "kernels/tier1_sm120.ptx")
    bat_ptx = read_bytes_nofollow(study_dir, "results/arm1_holoemit_xt07/holo_wht_u64_batched_sm120.ptx").decode("utf-8")
    sass_texts = {
        "wht_u64_sm120.sass": read_bytes_nofollow(study_dir, "results/arm1_holoemit_xt07/wht_u64_sm120.sass").decode("utf-8"),
        "tier1_sm120.sass": read_bytes_nofollow(study_dir, "results/arm1_holoemit_xt07/tier1_sm120.sass").decode("utf-8"),
        "holo_wht_u64_batched_sm120.sass": read_bytes_nofollow(study_dir, "results/arm1_holoemit_xt07/holo_wht_u64_batched_sm120.sass").decode("utf-8"),
    }
    ncu_csvs = {
        fname: read_bytes_nofollow(study_dir, f"results/ncu/{fname}").decode("utf-8")
        for fname in EXPECTED_NCU_FILES
    }

    # 18 newly parsed raw receipts (P1-2 & P2-2): Brev meta, 6 lifecycle UTC files, nvidia-smi -q, 7 host/tool files, 3 ncu .err
    brev_meta = parse_json_strict(read_bytes_nofollow(study_dir, "brev_instance_meta.json"), "brev_instance_meta.json")
    lifecycle_txts = {
        rel: read_bytes_nofollow(study_dir, rel).decode("utf-8")
        for rel in EXPECTED_LIFECYCLE_FILES
    }
    nvidia_smi_q = read_bytes_nofollow(study_dir, "results/nvidia_smi_q.txt").decode("utf-8")
    host_receipts = {
        rel: read_bytes_nofollow(study_dir, rel).decode("utf-8")
        for rel in EXPECTED_HOST_RECEIPT_FILES
    }
    ncu_errs = {
        fname: read_bytes_nofollow(study_dir, f"results/ncu/{fname}").decode("utf-8")
        for fname in EXPECTED_NCU_ERR_FILES
    }

    r1_newly_parsed = sorted([
        "brev_instance_meta.json",
        *EXPECTED_LIFECYCLE_FILES,
        "results/nvidia_smi_q.txt",
        *EXPECTED_HOST_RECEIPT_FILES,
        *(f"results/ncu/{f}" for f in EXPECTED_NCU_ERR_FILES),
    ])
    raw_receipt_files = sorted([
        "PREREG_BREV_POLY_SM120.json",
        "BREV_SPEND_RECEIPT.json",
        "brev_ls_post_delete_zero.txt",
        "results/gpu_summary.csv",
        "results/arm1_holoemit_xt07/arm1_holoemit_u64_xt07.json",
        "results/arm3_so3_xt09/arm3_so3_cayley_strang_xt09.json",
        "results/arm2_models_xt08/arm2_cross_model_constellation_xt08.json",
        *(f"results/arm2_models_xt08/arm2_{mk}.json" for mk in EXPECTED_MODELS),
        "kernels/wht_u64_sm120.ptx",
        "kernels/tier1_sm120.ptx",
        "results/arm1_holoemit_xt07/holo_wht_u64_batched_sm120.ptx",
        *(f"results/arm1_holoemit_xt07/{s}" for s in sass_texts),
        *(f"results/ncu/{f}" for f in EXPECTED_NCU_FILES),
        *r1_newly_parsed,
    ])
    return {
        "prereg": prereg,
        "spend": spend,
        "post_del": post_del,
        "gpu_csv": gpu_csv,
        "brev_meta": brev_meta,
        "lifecycle_txts": lifecycle_txts,
        "nvidia_smi_q": nvidia_smi_q,
        "host_receipts": host_receipts,
        "arm1": arm1,
        "arm2": arm2,
        "arm3": arm3,
        "cross": cross,
        "wht_ptx": wht_ptx,
        "tier1_ptx": tier1_ptx,
        "bat_ptx": bat_ptx,
        "sass_texts": sass_texts,
        "ncu_csvs": ncu_csvs,
        "ncu_errs": ncu_errs,
        "r1_newly_parsed_receipt_files": r1_newly_parsed,
        "raw_receipt_files": raw_receipt_files,
    }


def _build_dynamic_honest_notes(gates: dict[str, Any]) -> list[str]:
    """Compute EVERY disclosure string and percentage dynamically from verified gate dicts."""
    g1 = gates["KG1_brev_lifecycle_and_budget"]
    g2 = gates["KG2_live_lean_holoemit_u64_sm120"]
    g3 = gates["KG3_xt07_bent4_rm14_had163_actgram"]
    g4 = gates["KG4_arm2_true_packed_quant_and_live_sinkhorn"]
    g5 = gates["KG5_xt08_constellation_vs_freegauge_ot"]
    g6 = gates["KG6_xt09_so3_cayley_strang_bch_ot"]
    g7 = gates["KG7_nvml_telemetry_and_hygiene"]

    cs = g5["cross_model_summary"]
    cm_fg_lo, cm_fg_hi = cs["fg_ot_r10_range_on_regressed"] if cs["fg_ot_r10_range_on_regressed"] else (0.0, 0.0)
    cm_raw_lo, cm_raw_hi = cs["raw_od_r10_range_on_regressed"] if cs["raw_od_r10_range_on_regressed"] else (0.0, 0.0)

    gem = g4["models"]["gemma4_31b"]
    gem_int4_rot_min = min(gem["int4_dstar_u64_dnll"], gem["int4_bent4_u64_dnll"], gem["int4_freegauge_sinkhorn_dnll"])
    gem_int4_rot_max = max(gem["int4_dstar_u64_dnll"], gem["int4_bent4_u64_dnll"], gem["int4_freegauge_sinkhorn_dnll"])
    gem_nv_u64_cut_pct = 100.0 * (gem["nvfp4_id_dnll"] - gem["nvfp4_dstar_u64_dnll"]) / gem["nvfp4_id_dnll"]
    gem_nv_fg_cut_pct = 100.0 * (gem["nvfp4_id_dnll"] - gem["nvfp4_freegauge_sinkhorn_dnll"]) / gem["nvfp4_id_dnll"]

    ef_m = g3["per_model_had163_actgram_ef"]
    ef_diffs = [v["nvfp4_had163_vs_u64_median_abs_diff_db"] for v in ef_m.values()]
    ef_pct = 100.0 * g3["real_model_had163_actgram_ef_int4_frac"]

    sw_rng = g7["sw_power_cap_power_w_range"]
    sw_rng_str = f"{sw_rng[0]:.2f}-{sw_rng[1]:.2f} W" if len(sw_rng) == 2 else "N/A"
    sw_src = g7["sw_power_cap_0x4_by_source"]
    sw_src_str = ", ".join(f"{k}={v}" for k, v in sorted(sw_src.items())) if sw_src else "none"
    shuf_parts = ", ".join(
        f"{mk} +{g4['models'][mk]['r5_shuffled_cal_dnll']:.6f} ({g4['models'][mk]['r5_shuffled_cal_vs_dstar_u64_ratio']}x vs dstar_u64)"
        for mk in EXPECTED_MODELS
    )
    bpw_parts = ", ".join(
        f"{mk} {g4['models'][mk]['nvfp4_true_bpw_with_fp32_global_scale_range'][0]:.4f}..{g4['models'][mk]['nvfp4_true_bpw_with_fp32_global_scale_range'][1]:.4f}"
        for mk in EXPECTED_MODELS
    )
    aliased_within_str = ", ".join(g5["within_model_nvfp4_aliased_regimes"])
    distinct_within_str = ", ".join(g5["within_model_nvfp4_distinct_mismatched_regimes"])
    ncu_err = g2["ncu_err_audit"]
    if ncu_err["benign_pynvml_futurewarning_files"] > 0:
        err_desc = (
            f"{ncu_err['benign_pynvml_futurewarning_files']}/{ncu_err['files_checked']} contain only exact benign "
            f"pynvml FutureWarning lines ({ncu_err['remote_opt_path_present_files']}/{ncu_err['files_checked']} referencing "
            f"remote container /opt/ paths, {ncu_err['empty_err_files']} empty, 0 unexpected lines, 0 local host user-home leaks)"
        )
    else:
        err_desc = (
            f"{ncu_err['empty_err_files']}/{ncu_err['files_checked']} empty "
            f"({ncu_err['unexpected_err_lines']} unexpected lines, 0 local host user-home leaks)"
        )
    ncu_u64 = g2["ncu_summary"]["holo_wht_u64_batched"]
    ncu_b4 = g2["ncu_summary"]["holo_wht_u64_bent4_batched"]

    return [
        (
            f"KG5 null_mismatched_gauge aliasing: in the frozen live run, null_mismatched_gauge aliased "
            f"raw_procrustes_od (w_od) on {g5['mismatched_null_aliased_ratio']} pairs "
            f"(within-model {aliased_within_str} + {cs['mismatched_aliased_pairs']}/{cs['total_pairs']} cross-model), "
            f"remaining distinct ONLY on {distinct_within_str} within-model "
            f"({len(g5['within_model_nvfp4_distinct_mismatched_regimes'])}/{g5['within_model_total_regimes']} NVFP4, "
            f"{g5['mismatched_null_distinct_pairs']}/{g5['mismatched_null_total_pairs']} pairs). "
            f"Therefore true distinct KG5 comparisons are: {g5['nvfp4_regimes_beating_raw_od_sig']}/{g5['within_model_total_regimes']} "
            f"win over raw_procrustes_od, {g5['within_model_total_regimes']}/{g5['within_model_total_regimes']} win over "
            f"null_shuffled_pairs & null_random_orth, and {g5['nvfp4_regimes_beating_distinct_mismatched_sig']}/"
            f"{len(g5['within_model_nvfp4_distinct_mismatched_regimes'])} distinct mismatched-gauge win ({distinct_within_str}); "
            f"the PREREG min_matched_beats_mismatched_regimes>={g5['prereg_min_matched_beats_mismatched_regimes']} criterion "
            f"is {'met' if g5['within_model_prereg_distinct_mismatched_pass'] else 'NOT met'} "
            f"({g5['nvfp4_regimes_beating_distinct_mismatched_sig']}/{g5['prereg_min_matched_beats_mismatched_regimes']})."
        ),
        (
            f"Cross-model EXP-CONSTELLATION-FREEGAUGE-OT is {g5['cross_model_status']}: "
            f"FG+OT regressed below raw_procrustes_od on {cs['fg_ot_regressed_vs_raw_count']}/{cs['total_pairs']} pairs "
            f"(R@10 {cm_fg_lo:.2f}..{cm_fg_hi:.2f} vs {cm_raw_lo:.2f}..{cm_raw_hi:.2f}, bootstrap p={cs['min_p_vs_raw']}..{cs['max_p_vs_raw']}), "
            f"tied on {cs['fg_ot_tied_vs_raw_count']}/{cs['total_pairs']} pairs, and won {cs['fg_ot_beats_raw_sig_count']}/{cs['total_pairs']}; "
            f"{cs['diag_forced_on_gemma4_o_dh_count']} pairs forced Diag gauge onto O(d_h) target gemma4_31b. "
            f"Arm 2 OT alignment uses primal Sinkhorn barycentric coupling only (0.90*yq + 0.10*n*P@yq before Procrustes refit); "
            f"jvp_envelope is logged as an envelope-theorem diagnostic and never enters W."
        ),
        (
            f"Arm 1 bent_4 {g3['bent4_beats_random_dg_null']} dominance over non-bent D_g nulls is an exact deterministic "
            f"algebraic dominance (bent_4 worst_par={g3['bent4_worst_par']} < non-bent filter floor {g3['bent4_null_dg_worst_par_min']} "
            f"for all balanced g with max|W_g|>=8 across all 32 RM(1,4) affine codewords), NOT an independent-sample statistical test "
            f"(archived binomial count {g3['archived_legacy_binomial_p_tautological']} is tautological under the max|W_g|>=8 filter)."
        ),
        (
            f"Arm 1 throughput & roofline denominators: application logical R+W payload {g2['u64_nvml_gb_per_s']} GB/s "
            f"(Thue-Morse {g2['u64_thue_morse_gb_per_s']} GB/s) vs ncu hardware DRAM counter {ncu_u64['ncu_dram_gb_per_s']} GB/s "
            f"({ncu_u64['dram_pct_peak']}% peak); ncu kernel Duration reconciles with Thue-Morse within "
            f"{g2['ncu_u64_vs_thue_morse_rel_diff_pct']}% on u64 ({ncu_u64['duration_us']} vs {g2['u64_thue_morse_median_us']} us) "
            f"and {g2['ncu_bent4_vs_thue_morse_rel_diff_pct']}% on bent4 ({ncu_b4['duration_us']} vs {g2['bent4_thue_morse_median_us']} us). "
            f"Archived arm1_holoemit_u64_xt07.json is from the primary run (early return on --ncu-kernel prevented overwrite; "
            f"remote launcher hardened post-run with explicit --cubin-path isolation)."
        ),
        (
            f"Arm 2 NVFP4_g16 bit-width & Gemma-4 NLL: 4.50 bpw covers 4-bit FP4 nibbles + 0.5 bpw FP8 E4M3 micro-scales; "
            f"including per-row FP32 global scales (32/K bpw, already counted in packed_bytes), true storage bpw across 2B projections is "
            f"{bpw_parts}. Gemma-4-31B-it INT4_g64 full-model NLL favors packed_id (+{gem['int4_id_dnll']:.5f}) over rotated arms "
            f"(+{gem_int4_rot_min:.5f}..+{gem_int4_rot_max:.5f}), whereas Gemma-4 NVFP4_g16 packed_dstar_u64 cuts delta-NLL "
            f"by {gem_nv_u64_cut_pct:.1f}% (+{gem['nvfp4_dstar_u64_dnll']:.5f} vs +{gem['nvfp4_id_dnll']:.5f}) and "
            f"freegauge_sinkhorn_sihcol cuts delta-NLL by {gem_nv_fg_cut_pct:.1f}% (+{gem['nvfp4_freegauge_sinkhorn_dnll']:.5f})."
        ),
        (
            f"Arm 2 R5 nvfp4_g16__r5_shuffled_cal degrades dNLL strictly worse than calibrated packed_dstar_u64 on all "
            f"{len(EXPECTED_MODELS)}/{len(EXPECTED_MODELS)} models ({shuf_parts}); on gemma4_31b, U_64 under shuffled scales "
            f"(+{gem['r5_shuffled_cal_dnll']:.6f}) still beats unrotated packed_id (+{gem['nvfp4_id_dnll']:.6f}) and "
            f"freegauge_sinkhorn_sihcol (+{gem['nvfp4_freegauge_sinkhorn_dnll']:.6f}) while losing to calibrated packed_dstar_u64 "
            f"(+{gem['nvfp4_dstar_u64_dnll']:.6f})."
        ),
        (
            f"Real-model INT4_g64 Had.16.3+ActGram-EF beats D*+U_64 on {g3['real_model_had163_actgram_ef_int4_wins_total']} "
            f"({ef_pct:.1f}%) stratified projections overall (Gemma-4 {ef_m['gemma4_31b']['int4_had163_ef_beats_u64']}="
            f"{100.0 * ef_m['gemma4_31b']['frac']:.1f}%, Qwen3.5 {ef_m['qwen35_27b']['int4_had163_ef_beats_u64']}="
            f"{100.0 * ef_m['qwen35_27b']['frac']:.1f}%, Nemotron-3.5 {ef_m['nemotron_3p5_lightning_30b']['int4_had163_ef_beats_u64']}="
            f"{100.0 * ef_m['nemotron_3p5_lightning_30b']['frac']:.1f}%); NVFP4_g16 Had.16.3 vs U_64 median abs diff is "
            f"{min(ef_diffs):.3f}..{max(ef_diffs):.3f} dB."
        ),
        (
            f"Arm 3 OT-W2 methodology scope: baseline uses un-orthonormalized explicit Euler with unadjusted RedrawFilter "
            f"({g6['euler_redraw_drops']}/{g6['euler_total_steps']} = {g6['euler_redraw_drop_pct']}% steps dropped, ortho_err="
            f"{g6['euler_final_ortho_err']}) and logs diag_exp_neg_dH={g6['euler_diag_mean_exp_neg_dH']} without applying MH "
            f"(verified in source; unlike Cayley+Strang applied MH={g6['strang_mh_accept']}); BEFORE OT-W2, ONLY the diverged Euler "
            f"baseline is clamped (v_bad.clamp(-50, 50), r_bad[:,0,0].clamp(-5, 5)) while Strang and Boltzmann reference remain unclamped. "
            f"Furthermore, compute_sinkhorn_divergence_w2 uses per-term adaptive eps_eff=eps*max(median(C),1) rather than a single shared "
            f"epsilon (with max(...,0) clamping) and logs fixed-eps envelope jvp_envelope (exact only for median(C)<=1, diagnostic only). "
            f"An orthonormalized Euler+MH control with shared epsilon is deferred ($0.00 extra GPU spend)."
        ),
        (
            f"Brev wall & runtime stack reconciliation: CUDA driver/toolchain={g1['cuda_driver_version']}/{g1['cuda_toolchain_version']} "
            f"vs PyTorch runtime={g1['torch_version']} (CUDA {g1['torch_cuda_runtime']}). "
            f"Measured remote run start_utc->end_utc={g1['exec_window_s']} s ({g1['exec_window_min']} min); "
            f"active_compute_wall_s={g1['active_compute_wall_s']} s (${g1['active_compute_spend_usd']:.4f}) spans provision_start->delete_done "
            f"(incl. {g1['pre_ready_provision_s']} s pre-ready provisioning); billed_wall_s={g1['billed_wall_s']} s "
            f"(${g1['estimated_spend_usd']:.4f}) adds {g1['post_delete_confirm_s']} s post-delete zero-confirmation polling."
        ),
        (
            f"NVML SW Power Cap (0x4) occurred on {g7['sw_power_cap_0x4_records']}/{g7['nvml_streams_verified']} streams "
            f"({sw_src_str}) at {sw_rng_str} (GPU limit {g7['nvml_power_limit_w']:.2f} W); "
            f"{g7['hw_thermal_throttle_records']} disallowed HW/thermal/unknown throttle events. "
            f"Archived ncu .err files: {err_desc}."
        ),
    ]


def evaluate_all_gates(bundle: dict[str, Any], study_dir: Path, check_sha256sums: bool = True) -> dict[str, Any]:
    prereg = bundle["prereg"]
    kg1 = verify_kg1_brev_and_gpu(
        prereg,
        bundle["spend"],
        bundle["post_del"],
        bundle["gpu_csv"],
        bundle["brev_meta"],
        bundle["lifecycle_txts"],
        bundle["nvidia_smi_q"],
        bundle["host_receipts"],
    )
    kg2 = verify_kg2_live_lean_u64(
        prereg,
        bundle["arm1"],
        bundle["wht_ptx"],
        bundle["tier1_ptx"],
        bundle["bat_ptx"],
        bundle["sass_texts"],
        bundle["ncu_csvs"],
        bundle["ncu_errs"],
    )
    kg3 = verify_kg3_xt07_bent4_had163(prereg, bundle["arm1"], bundle["arm2"])
    kg4 = verify_kg4_arm2_packed_and_sinkhorn(prereg, bundle["arm2"])
    kg5 = verify_kg5_xt08_constellation(prereg, bundle["arm2"], bundle["cross"])
    kg6 = verify_kg6_xt09_so3_strang(prereg, bundle["arm3"])
    kg7 = verify_kg7_nvml_and_hygiene(
        prereg,
        bundle["arm1"],
        bundle["arm2"],
        bundle["arm3"],
        study_dir,
        check_sha256sums=check_sha256sums,
        gpu_power_limit_w=kg1["gpu_power_limit_w"],
    )

    gates = {
        "KG1_brev_lifecycle_and_budget": kg1,
        "KG2_live_lean_holoemit_u64_sm120": kg2,
        "KG3_xt07_bent4_rm14_had163_actgram": kg3,
        "KG4_arm2_true_packed_quant_and_live_sinkhorn": kg4,
        "KG5_xt08_constellation_vs_freegauge_ot": kg5,
        "KG6_xt09_so3_cayley_strang_bch_ot": kg6,
        "KG7_nvml_telemetry_and_hygiene": kg7,
    }
    in_script_silicon_pass = all(
        g["pass"] is True for k, g in gates.items() if k != "KG5_xt08_constellation_vs_freegauge_ot"
    )
    within_distinct_pass = kg5["within_model_distinct_comparisons_pass"] is True
    within_prereg_pass = kg5["within_model_prereg_distinct_mismatched_pass"] is True
    cross_pass = kg5["cross_model_transfer_pass"] is True
    # Never claim unconditional overall_pass=True inside offline self-verifier (external CLI gates run separately)
    if in_script_silicon_pass and within_distinct_pass and not within_prereg_pass and not cross_pass:
        status = "PARTIAL_SILICON_PASS_WITHIN_1OF2_DISTINCT_NULL_CROSS_FALSIFIED"
    elif in_script_silicon_pass and within_prereg_pass and not cross_pass:
        status = "PARTIAL_WITHIN_MODEL_PASS_CROSS_MODEL_FALSIFIED"
    else:
        status = "IN_SCRIPT_CONDITIONAL_PASS_EXTERNAL_GATES_PENDING"
    verdict_core = {
        "schema": "brev_polymerized_sm120.stage1_verdict.v3",
        "study_id": prereg["study_id"],
        "law4_novelty": "N1",
        "gate_verification_scope": "in_script_offline_raw_receipt_rederivation",
        "external_cli_gates_required": ["3x_minus_I", "aletheia_mutate_100pct", "aletheia_audit_check"],
        "external_cli_gates_verified_in_script": False,
        "raw_receipts_parsed_count": len(bundle["raw_receipt_files"]),
        "raw_receipts_newly_parsed_r1": len(bundle["r1_newly_parsed_receipt_files"]),
        "energy_disclaimer": _ENERGY_DISCLAIMER,
        "kill_gates": gates,
        "in_script_silicon_and_quant_gates_pass": in_script_silicon_pass,
        "in_script_within_model_distinct_comparisons_pass": within_distinct_pass,
        "in_script_within_model_constellation_prereg_pass": within_prereg_pass,
        "in_script_cross_model_constellation_pass": cross_pass,
        "overall_pass": False,
        "status": status,
        "honest_architecture_notes": _build_dynamic_honest_notes(gates),
    }
    payload_sha = hashlib.sha256(canonical_json_bytes(verdict_core)).hexdigest()
    verdict_core["payload_sha256"] = payload_sha
    return verdict_core


def render_stage1_report(v: dict[str, Any]) -> str:
    g1 = v["kill_gates"]["KG1_brev_lifecycle_and_budget"]
    g2 = v["kill_gates"]["KG2_live_lean_holoemit_u64_sm120"]
    g3 = v["kill_gates"]["KG3_xt07_bent4_rm14_had163_actgram"]
    g4 = v["kill_gates"]["KG4_arm2_true_packed_quant_and_live_sinkhorn"]
    g5 = v["kill_gates"]["KG5_xt08_constellation_vs_freegauge_ot"]
    g6 = v["kill_gates"]["KG6_xt09_so3_cayley_strang_bch_ot"]
    g7 = v["kill_gates"]["KG7_nvml_telemetry_and_hygiene"]

    n_models = g5["within_model_total_regimes"]
    n_distinct_within = len(g5["within_model_nvfp4_distinct_mismatched_regimes"])
    cs = g5["cross_model_summary"]
    ext_gates = ", ".join(f"`{x}`" for x in v["external_cli_gates_required"])
    ncu_u64 = g2["ncu_summary"]["holo_wht_u64_batched"]
    ncu_b4 = g2["ncu_summary"]["holo_wht_u64_bent4_batched"]
    b4_extra_regs = ncu_b4["ptxas_used_regs"] - ncu_u64["ptxas_used_regs"]
    sass_raw = g2["sass_raw_line_counts"]
    sass_exec = g2["sass_exec_insn_counts"]

    lines = [
        f"# Stage-1 Verification Report — `{v['study_id']}`",
        "",
        f"- **Schema:** `{v['schema']}`",
        (
            f"- **Scoped Status:** `{v['status']}` (`overall_pass={v['overall_pass']}`, "
            f"`in_script_silicon_and_quant_gates_pass={v['in_script_silicon_and_quant_gates_pass']}`, "
            f"`in_script_within_model_distinct_comparisons_pass={v['in_script_within_model_distinct_comparisons_pass']}`, "
            f"`in_script_within_model_constellation_prereg_pass={v['in_script_within_model_constellation_prereg_pass']}` / `{g5['within_model_status']}`, "
            f"`in_script_cross_model_constellation_pass={v['in_script_cross_model_constellation_pass']}` / `{g5['cross_model_status']}`)"
        ),
        (
            f"- **Gate Verification Scope:** `{v['gate_verification_scope']}` "
            f"(`raw_receipts_parsed={v['raw_receipts_parsed_count']}`, `newly_parsed_r1={v['raw_receipts_newly_parsed_r1']}`, "
            f"`external_cli_gates_verified_in_script={v['external_cli_gates_verified_in_script']}`; "
            f"external CLI gates audited separately: {ext_gates})"
        ),
        f"- **Payload SHA-256:** `{v['payload_sha256']}`",
        (
            f"- **Hardware & Stack:** `{g1['gpu_name']}` (`CC {g1['compute_cap']}`, `{g1['vram_total_mib']} MiB` / `{g1['vram_gib_receipt']} GiB`, "
            f"Driver `{g1['driver_version']}`, CUDA Driver/Toolchain `{g1['cuda_driver_version']}`/`{g1['cuda_toolchain_version']}`, "
            f"PyTorch `{g1['torch_version']}` CUDA Runtime `{g1['torch_cuda_runtime']}`, Brev `{g1['instance_type']}`)"
        ),
        (
            f"- **Brev Budget & Windows:** billed `${g1['estimated_spend_usd']:.4f}` / `${g1['hard_cap_usd']:.2f}` cap "
            f"(`{g1['billed_wall_s']} s` = `{g1['billed_wall_min']} min`, incl. `{g1['post_delete_confirm_s']} s` post-delete polling); "
            f"active `${g1['active_compute_spend_usd']:.4f}` (`{g1['active_compute_wall_s']} s` = `{g1['active_compute_wall_min']} min`, "
            f"incl. `{g1['pre_ready_provision_s']} s` pre-ready provisioning); measured remote run `{g1['exec_window_s']} s` "
            f"(`{g1['exec_window_min']} min`); `BREV_INSTANCES={g1['post_delete_instances']}`"
        ),
        "",
        "## Arm 1 (`XT-07`) — Live Blackwell `sm_120` Lean-Proved `holoemit` `U_64` PTX + `RM(1,4)`/`bent_4`",
        "",
        (
            f"- **Verbatim Lean PTX (`wht_u64_sm120.ptx` + `tier1_sm120.ptx`):** `ptxas --gpu-name sm_120 RC={g2['ptxas_rc']}`, "
            f"`0` stack, `0` spill, non-empty SASS (`{sass_raw['wht_u64_sm120.sass']}`/`{sass_raw['tier1_sm120.sass']}`/"
            f"`{sass_raw['holo_wht_u64_batched_sm120.sass']}` raw lines; `{sass_exec['wht_u64_sm120.sass']}`/`{sass_exec['tier1_sm120.sass']}`/"
            f"`{sass_exec['holo_wht_u64_batched_sm120.sass']}` executable insns excl. `BRA` self-trap & `NOP` padding; `LDL=0`/`STL=0`), "
            f"`{g2['total_exact_mismatches']}` exact integer mismatches across `{g2['wht_u64_live_test_vectors']}` verbatim vectors + "
            f"`{g2['batched_parity_tiles']:,}` batched tiles (`{g2['batched_parity_ints']:,}` ints), `max_fp64_abs_err={g2['max_fp64_abs_err']}`, "
            f"`FNV64={g2['wht_u64_all80_fnv64']}`."
        ),
        (
            f"- **Live Throughput & Energy (re-derived from raw counters):** `holo_wht_u64_batched` = **`{g2['u64_nvml_gb_per_s']} GB/s`** "
            f"(`{g2['u64_nvml_avg_power_w']} W`, **`{g2['u64_nvml_tok4096_per_j']} tok(4096d)/J`**); `holo_wht_u64_bent4_batched` = "
            f"**`{g3['bent4_nvml_gb_per_s']} GB/s`** (`{g3['bent4_nvml_tok4096_per_j']} tok(4096d)/J`, Thue-Morse latency ratio "
            f"**`{g3['bent4_vs_u64_latency_ratio']}x`** <= `{g3['max_bent4_vs_u64_latency_ratio_prereg']}x`, `0` spills); "
            f"`holo_wht_u64_bent6_batched` = **`{g2['bent6_nvml_gb_per_s']} GB/s`**."
        ),
        (
            f"- **Privileged `ncu` Roofline (`{len(g2['ncu_summary'])}/{len(EXPECTED_NCU_FILES)}` `CC {g1['compute_cap']}`):** `holo_wht_u64_batched` "
            f"`{ncu_u64['duration_us']} us` (vs Thue-Morse `{g2['u64_thue_morse_median_us']} us`, `{g2['ncu_u64_vs_thue_morse_rel_diff_pct']}%` diff) / "
            f"`{ncu_u64['dram_pct_peak']}%` DRAM (`{ncu_u64['ncu_dram_gb_per_s']} GB/s` DRAM counter vs `{g2['u64_nvml_gb_per_s']} GB/s` logical R+W payload) / "
            f"`{ncu_u64['ptxas_used_regs']}` ptxas-used (`{ncu_u64['ncu_allocated_regs']}` ncu-allocated, 8-reg aligned) regs / `{ncu_u64['local_spill_requests']}` spills; "
            f"`bent4` `{ncu_b4['duration_us']} us` (`{b4_extra_regs}` extra ptxas regs, `{ncu_b4['ptxas_used_regs']}` used / `{ncu_b4['ncu_allocated_regs']}` allocated, "
            f"`{ncu_b4['local_spill_requests']}` spills); `.err` audit `{g2['ncu_err_audit']['unexpected_err_lines']}` unexpected lines "
            f"(`{g2['ncu_err_audit']['benign_pynvml_futurewarning_files']}/{g2['ncu_err_audit']['files_checked']}` exact benign `pynvml` `FutureWarning`)."
        ),
        (
            f"- **`RM(1,4)` / `bent_4` Signal & `ActGram-EF`:** `bent_4` (`{g3['independent_combinatorics']['bent4_bitmask_hex']}`, "
            f"`|W|={g3['independent_combinatorics']['bent4_abs_walsh']}`, `d_min={g3['independent_combinatorics']['min_dist']}`) cuts `RM(1,4)` "
            f"worst-case PAR by **`{g3['par_reduction_sylvester_over_bent4']}x`** (`{g3['par_reduction_sylvester_over_bent6']}x` for `bent_6`), "
            f"exhibiting **exact deterministic algebraic dominance** over `{g3['bent4_beats_random_dg_null']}` non-bent balanced diagonals "
            f"(`worst_par={g3['bent4_worst_par']}` < filter floor `{g3['bent4_null_dg_worst_par_min']}` across all 32 `RM(1,4)` affine codewords; "
            f"NOT an independent-sample statistical test; archived tautological `2^-32={g3['archived_legacy_binomial_p_tautological']}` re-derived only). "
            f"Real-model `INT4_g64` `Had.16.3+ActGram-EF` beats `D*+U_64` on `{g3['real_model_had163_actgram_ef_int4_wins_total']}` "
            f"(`{g3['real_model_had163_actgram_ef_int4_frac']}`) projections."
        ),
        "",
        "## Arm 2 (`XT-08`) — 2026 Models True Bit-Packed `INT4_g64`/`NVFP4_g16` + `Free-Gauge` + `constellation` + Primal Sinkhorn OT",
        "",
        "| 2026 Model | BF16 NLL (`tok/J`) | `INT4` `id` / `U64` / `bent4` / `FG+Sk` `dNLL` | `NVFP4` (`4.50+32/K` bpw) `id` / `U64` / `FG+Sk` `dNLL` | `Sk` Calls | `R5 shuf_cal` `dNLL` | `R5 wrong_inv` `dNLL` |",
        "|---|---:|---|---|---:|---:|---:|",
    ]
    for mk in EXPECTED_MODELS:
        m = g4["models"][mk]
        lines.append(
            f"| `{m['hf_id']}` | `{m['bf16_nll']}` (`{m['bf16_tok_per_j']}`) | "
            f"`+{m['int4_id_dnll']}` / `+{m['int4_dstar_u64_dnll']}` / `+{m['int4_bent4_u64_dnll']}` / `+{m['int4_freegauge_sinkhorn_dnll']}` | "
            f"`+{m['nvfp4_id_dnll']}` / `+{m['nvfp4_dstar_u64_dnll']}` / `+{m['nvfp4_freegauge_sinkhorn_dnll']}` | "
            f"`{m['sinkhorn_calls']}` | `+{m['r5_shuffled_cal_dnll']}` | `+{m['r5_wrong_inv_dnll']}` |"
        )
    distinct_within_md = ", ".join(f"`{m}`" for m in g5["within_model_nvfp4_distinct_mismatched_regimes"])
    aliased_within_md = ", ".join(f"`{m}`" for m in g5["within_model_nvfp4_aliased_regimes"])
    prereg_mis_clause = (
        f"PREREG `min_matched_beats_mismatched_regimes>={g5['prereg_min_matched_beats_mismatched_regimes']}` is **met** "
        f"(`{g5['nvfp4_regimes_beating_distinct_mismatched_sig']}/{g5['prereg_min_matched_beats_mismatched_regimes']}`)"
        if g5["within_model_prereg_distinct_mismatched_pass"]
        else (
            f"PREREG `min_matched_beats_mismatched_regimes>={g5['prereg_min_matched_beats_mismatched_regimes']}` is **NOT met** "
            f"(`{g5['nvfp4_regimes_beating_distinct_mismatched_sig']}/{g5['prereg_min_matched_beats_mismatched_regimes']}`) "
            f"because {aliased_within_md} aliased `raw_procrustes_od` (`w_od`) in the frozen run"
        )
    )
    lines.extend([
        "",
        (
            f"- **Clean-Room `EXP-CONSTELLATION-FREEGAUGE-OT` (`{g5['sinkhorn_ot_non_identity_pairs_verified']}` pairs verified for non-identity "
            f"primal Sinkhorn barycentric OT; `jvp_envelope` diagnostic only; **`mismatched_null_aliased_pairs={g5['mismatched_null_aliased_ratio']}`**):**"
        ),
        (
            f"  - **Sub-Regime A — Within-Model `NVFP4_g16` Retention (`{g5['within_model_status']}`):** matched `Free-Gauge + Primal Sinkhorn OT` "
            f"beats `raw_procrustes_od` on **`{g5['nvfp4_regimes_beating_raw_od_sig']}/{n_models}`** regimes "
            f"(prereg `p<={g5['max_bootstrap_p_prereg']}`, observed winning max `p={g5['within_model_max_win_p_vs_raw']}`), "
            f"beats `null_shuffled_pairs` (`<= {g5['within_model_max_shuffled_r10']}`) & `null_random_orth` (`<= {g5['within_model_max_random_orth_r10']}`) "
            f"on **`{n_models}/{n_models}`** regimes, and beats its **distinct non-aliased `null_mismatched_gauge`** on "
            f"**`{g5['nvfp4_regimes_beating_distinct_mismatched_sig']}/{n_distinct_within}`** distinct regime ({distinct_within_md}, `p={g5['within_model_max_win_p_vs_distinct_mismatched']}`); "
            f"{prereg_mis_clause}:"
        ),
    ])
    for mk in EXPECTED_MODELS:
        w = g5["within_model_regimes"][mk]
        tag = f"ALIASED to `raw_od` (`mode={w['nvfp4_mismatched_gauge_mode']}`)" if w["nvfp4_mismatched_aliases_raw_od"] else f"DISTINCT (`mode={w['nvfp4_mismatched_gauge_mode']}`)"
        lines.append(
            f"    - `{mk}` [{tag}]: NVFP4 `R@10` `raw={w['nvfp4_raw_r10']}`, `wp35={w['nvfp4_wp35_r10']}`, `FG+OT={w['nvfp4_fg_ot_r10']}` "
            f"vs `mismatched={w['nvfp4_mismatched_r10']}` (`p_raw={w['nvfp4_p_vs_raw']}`, `p_mis={w['nvfp4_p_vs_mismatched']}`), "
            f"`shuffled={w['nvfp4_shuffled_r10']}`, `rand_orth={w['nvfp4_random_orth_r10']}`."
        )
    lines.extend([
        (
            f"  - **Sub-Regime B — Cross-Model Constellation (`{cs['total_pairs']}` pairs, `{g5['cross_model_status']}`, "
            f"`{cs['mismatched_aliased_pairs']}/{cs['total_pairs']}` mismatched nulls aliased to `raw_od`):** "
            f"`FG+OT < raw_od` on **`{cs['fg_ot_regressed_vs_raw_count']}/{cs['total_pairs']}`** pairs, tied on "
            f"`{cs['fg_ot_tied_vs_raw_count']}/{cs['total_pairs']}`, won `{cs['fg_ot_beats_raw_sig_count']}/{cs['total_pairs']}` "
            f"(`p_raw={cs['min_p_vs_raw']}..{cs['max_p_vs_raw']}`; `{cs['diag_forced_on_gemma4_o_dh_count']}` pairs forced `diag` onto `O(d_h)` target `gemma4_31b`):"
        ),
        "",
        "| Cross-Model Pair | Gauge | `raw_od` `R@10` | `wp35` `R@10` | `FG+OT` `R@10` | `mismatched` (`raw_od` alias) | `shuffled` `R@10` | `p_raw` | Outcome |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ])
    for pk, cv in sorted(g5["cross_model_hub_pairs"].items()):
        mis_cell = f"`{cv['mismatched_r10']}` (alias)" if cv["mismatched_aliases_raw_od"] else f"`{cv['mismatched_r10']}`"
        lines.append(
            f"| `{pk}` | `{cv['matched_gauge_mode']}` | `{cv['raw_r10']}` | `{cv['wp35_r10']}` | `{cv['fg_ot_r10']}` | "
            f"{mis_cell} | `{cv['shuffled_r10']}` | `{cv['p_vs_raw']}` | `{cv['fg_ot_vs_raw_outcome']}` |"
        )
    lines.extend([
        "",
        "## Arm 3 (`XT-09`) — Exact `SO(3)` Cayley + Palindromic Strang-BCH vs Unprojected Euler/`RedrawFilter` + Primal Sinkhorn `OT-W2`",
        "",
        (
            f"- **Collinearity (`{g6['n_triples_total']:,}` triples, `{g6['n_collinear_near_collinear']:,}` collinear/near-collinear):** "
            f"Gram-Schmidt `{g6['gram_schmidt_collinear_nans']}` NaNs vs Rational Cayley **`{g6['cayley_collinear_nans']}` NaNs**, `||R^T R - I||={g6['cayley_max_ortho_err']}`."
        ),
        (
            f"- **Symplectic BCH Order & Drift (OLS re-derived):** Lie-Trotter slope `{g6['trotter_bch_slope']}` vs Palindromic Strang-BCH **`{g6['strang_bch_slope']}`**; "
            f"Unprojected Euler+RedrawFilter ortho err `{g6['euler_final_ortho_err']}` (`diag_exp_neg_dH={g6['euler_diag_mean_exp_neg_dH']}`, "
            f"MH not applied per source audit; `{g6['euler_redraw_drops']}/{g6['euler_total_steps']}` = `{g6['euler_redraw_drop_pct']}%` steps dropped) vs "
            f"Cayley+Strang **`{g6['strang_final_ortho_err']}`** (applied `MH={g6['strang_mh_accept']}`)."
        ),
        (
            f"- **Primal Sinkhorn `OT-W2` (re-derived, baseline-clamped & per-term adaptive `eps_eff`; `jvp_envelope` diagnostic only):** "
            f"Energy `E-W2` reduced by **`{g6['energy_w2_reduction_pct']}%`**, Torus `T-W2` reduced by **`{g6['torus_w2_reduction_pct']}%`** "
            f"(all 4 couplings non-identity `frob_dev >= {g6['arm3_ot_min_frob_dev_from_id']}`, `marginal_err <= {g6['arm3_ot_max_marginal_err']}`; "
            f"Euler baseline clamped to `V in [-50,50]`, `R00 in [-5,5]` while Strang/Boltzmann ref are unclamped)."
        ),
        "",
        "## Telemetry, Hygiene & Honest Scope Disclosures",
        "",
        (
            f"- **NVML 20 Hz Telemetry:** `{g7['nvml_streams_verified']}/{g7['nvml_streams_verified']}` streams complete (power, `tok/J`, `GB/s` re-derived; "
            f"bound `<= {g7['nvml_power_limit_w']:.2f} W`), `{g7['hw_thermal_throttle_records']}` disallowed HW/thermal/unknown throttles, "
            f"`{g7['sw_power_cap_0x4_records']}` SW power-cap (`0x4`) records, peak temp `{g7['max_temp_c']} C`."
        ),
        (
            f"- **Hygiene:** `{g7['hygiene_files_verified']}` files verified (`0` `.pyc`, `0` ELF, `0` CR, `0` symlinks, `0` host path leaks across "
            f"`{', '.join(g7['hygiene_extensions_checked'])}`), `{g7['sha256sums_entries_verified']}` `SHA256SUMS` entries verified."
        ),
        f"- **PPL Re-Derivation Scope:** `{g4['ppl_rederivation_scope']}`.",
        f"- **NVFP4 BPW Scope:** `{g4['nvfp4_bpw_scope']}`.",
        f"- **Arm 2 OT Alignment Scope:** `{g5['sinkhorn_ot_alignment_scope']}`.",
        f"- **Arm 3 OT-W2 Methodology Scope:** `{g6['ot_w2_methodology_scope']}`.",
        f"- **Energy Disclaimer:** *{v['energy_disclaimer']}*",
    ])
    for note in v["honest_architecture_notes"]:
        lines.append(f"- **Honest Note:** {note}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 29 Domain-Valid R5 Negative Controls (14 Preregistered + 6 R1 + 9 R2)
# ---------------------------------------------------------------------------

def check_r5_failure(cid: str, expected_code: str, fn: Any) -> dict[str, Any]:
    try:
        fn()
    except VerifyError as exc:
        require_ok(exc.code == expected_code, "R5_WRONG_CODE", f"{cid}: expected {expected_code}, got {exc.code}")
        return {"control_id": cid, "expected_code": expected_code, "caught": True}
    raise VerifyError("R5_ESCAPED", f"{cid} was not caught (expected {expected_code})")


def run_r5_negative_controls(study_dir: Path, required_ids: list[str] | None = None) -> list[dict[str, Any]]:
    base = load_raw_bundle(study_dir)
    prereg = base["prereg"]
    _expect_fail = check_r5_failure

    results: list[dict[str, Any]] = []

    def _c1() -> None:
        verify_kg2_live_lean_u64(prereg, copy.deepcopy(base["arm1"]), base["wht_ptx"] + b"\n", base["tier1_ptx"], base["bat_ptx"], base["sass_texts"], base["ncu_csvs"], base["ncu_errs"])
    results.append(_expect_fail("R5_TAMPER_WHT_U64_PTX_SHA", "WHT_PTX_SHA_MISMATCH", _c1))

    def _c2() -> None:
        a1 = copy.deepcopy(base["arm1"])
        a1["verbatim_lean_ptx"]["wht_u64_asm"]["entries"]["holo_wht_u64_tiled"]["spill_stores_bytes"] = 4
        verify_kg2_live_lean_u64(prereg, a1, base["wht_ptx"], base["tier1_ptx"], base["bat_ptx"], base["sass_texts"], base["ncu_csvs"], base["ncu_errs"])
    results.append(_expect_fail("R5_TAMPER_PTXAS_SPILL_NONZERO", "PTXAS_SPILL_NONZERO", _c2))

    def _c3() -> None:
        a1 = copy.deepcopy(base["arm1"])
        st = dict(base["sass_texts"])
        st["wht_u64_sm120.sass"] = st["wht_u64_sm120.sass"] + "\n/*0ff0*/ LDL R0, [R1];\n"
        a1["verbatim_lean_ptx"]["wht_u64_asm"]["sass_stats"]["sass_sha256"] = hashlib.sha256(st["wht_u64_sm120.sass"].encode("utf-8")).hexdigest()
        a1["verbatim_lean_ptx"]["wht_u64_asm"]["sass_stats"]["total_sass_insns"] += 1
        a1["verbatim_lean_ptx"]["wht_u64_asm"]["sass_stats"]["LDL"] = 1
        verify_kg2_live_lean_u64(prereg, a1, base["wht_ptx"], base["tier1_ptx"], base["bat_ptx"], st, base["ncu_csvs"], base["ncu_errs"])
    results.append(_expect_fail("R5_TAMPER_SASS_LDL_NONZERO", "SASS_LDL_NONZERO", _c3))

    def _c4() -> None:
        a1 = copy.deepcopy(base["arm1"])
        a1["verbatim_lean_ptx"]["wht_u64_jit_exact_mismatches"] = 1
        verify_kg2_live_lean_u64(prereg, a1, base["wht_ptx"], base["tier1_ptx"], base["bat_ptx"], base["sass_texts"], base["ncu_csvs"], base["ncu_errs"])
    results.append(_expect_fail("R5_TAMPER_U64_EXACT_MISMATCH", "U64_EXACT_MISMATCH", _c4))

    def _c5() -> None:
        a1 = copy.deepcopy(base["arm1"])
        u64_ms = a1["batched_sm120_ptx"]["u64_median_ms"]
        a1["batched_sm120_ptx"]["bent4_median_ms"] = u64_ms * 1.12
        a1["batched_sm120_ptx"]["bent4_vs_u64_latency_ratio"] = 1.12
        verify_kg3_xt07_bent4_had163(prereg, a1, base["arm2"])
    results.append(_expect_fail("R5_TAMPER_BENT4_LATENCY_REGRESSION", "BENT4_LATENCY_REGRESSION", _c5))

    def _c6() -> None:
        a2 = copy.deepcopy(base["arm2"])
        a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["int4_g64__packed_id"]["quant_meta"]["pack_bit_mismatches"] = 1
        verify_kg4_arm2_packed_and_sinkhorn(prereg, a2)
    results.append(_expect_fail("R5_TAMPER_PACK_ROUNDTRIP_MISMATCH", "PACK_ROUNDTRIP_MISMATCH", _c6))

    def _c7() -> None:
        a2 = copy.deepcopy(base["arm2"])
        a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["int4_g64__packed_freegauge_sinkhorn_sihcol"]["quant_meta"]["sinkhorn_calls"] = 0
        verify_kg4_arm2_packed_and_sinkhorn(prereg, a2)
    results.append(_expect_fail("R5_TAMPER_DEAD_SINKHORN_ZERO_CALLS", "DEAD_SINKHORN", _c7))

    def _c8() -> None:
        a2 = copy.deepcopy(base["arm2"])
        a2["nemotron_3p5_lightning_30b"]["part_2d_within_model_xt08_bf16"]["methods"]["freegauge_sinkhorn_jvp_ot"]["sinkhorn_ot"]["frob_dev_from_id"] = 0.0001
        verify_kg5_xt08_constellation(prereg, a2, base["cross"])
    results.append(_expect_fail("R5_TAMPER_IDENTITY_SINKHORN_OT", "SINKHORN_OT_IDENTITY", _c8))

    def _c9() -> None:
        a2 = copy.deepcopy(base["arm2"])
        a2["gemma4_31b"]["part_2d_within_model_xt08_nvfp4"]["methods"]["null_mismatched_gauge"]["r10"] = 1.0
        verify_kg5_xt08_constellation(prereg, a2, base["cross"])
    results.append(_expect_fail("R5_TAMPER_MISMATCHED_GAUGE_BEATS_MATCHED", "MISMATCHED_GAUGE_WIN", _c9))

    def _c10() -> None:
        a3 = copy.deepcopy(base["arm3"])
        a3["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["final_max_ortho_err"] = 1e-4
        verify_kg6_xt09_so3_strang(prereg, a3)
    results.append(_expect_fail("R5_TAMPER_CAYLEY_ORTHO_DRIFT", "CAYLEY_ORTHO_DRIFT", _c10))

    def _c11() -> None:
        sp = copy.deepcopy(base["spend"])
        sp["post_delete_instances"] = 1
        verify_kg1_brev_and_gpu(prereg, sp, base["post_del"], base["gpu_csv"], base["brev_meta"], base["lifecycle_txts"], base["nvidia_smi_q"], base["host_receipts"])
    results.append(_expect_fail("R5_TAMPER_BREV_INSTANCES_NONZERO", "BREV_INSTANCES_NONZERO", _c11))

    def _c12() -> None:
        sp = copy.deepcopy(base["spend"])
        sp["billed_wall_s"] = 14400
        sp["delete_confirmed_zero_utc"] = "2026-12-04T11:19:54Z"
        sp["estimated_spend_usd"] = 19.20
        post_d = base["post_del"].replace("2026-12-04T08:39:32Z", "2026-12-04T11:19:54Z")
        pr2 = copy.deepcopy(prereg)
        pr2["kill_gates"]["KG1_brev_lifecycle_and_budget"]["max_wall_s"] = 20000
        verify_kg1_brev_and_gpu(pr2, sp, post_d, base["gpu_csv"], base["brev_meta"], base["lifecycle_txts"], base["nvidia_smi_q"], base["host_receipts"])
    results.append(_expect_fail("R5_TAMPER_BREV_BUDGET_EXCEEDED", "BREV_BUDGET_EXCEEDED", _c12))

    def _c13() -> None:
        nv = copy.deepcopy(base["arm1"]["batched_sm120_ptx"]["nvml_runs"]["holo_wht_u64_batched"])
        nv["telemetry_complete"] = False
        verify_nvml_stream(nv, "tampered", prereg["kill_gates"]["KG7_nvml_telemetry_and_hygiene"])
    results.append(_expect_fail("R5_TAMPER_NVML_INCOMPLETE", "NVML_INCOMPLETE", _c13))

    def _c14() -> None:
        parse_json_strict(b'{"a": 1, "a": 2}\n', "dup_probe")
    results.append(_expect_fail("R5_TAMPER_JSON_DUP_KEY", "JSON_DUP_KEY", _c14))

    # 6 R1 remediation R5 controls (routed through evaluate_all_gates)
    def _c15() -> None:
        tb = copy.deepcopy(base)
        tb["post_del"] = '2026-12-04T08:39:32Z\n1 instance running\n\n{\n  "workspaces": [{"name": "zombie"}]\n}\n'
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_BREV_LS_NONZERO_INSTANCE", "BREV_LS_NOT_ZERO", _c15))

    def _c16() -> None:
        tb = copy.deepcopy(base)
        tb["ncu_errs"]["holo_wht_u64_batched.err"] = tb["ncu_errs"]["holo_wht_u64_batched.err"] + "\nERROR: CUDA profiling failed\n"
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_NCU_ERR_NONEMPTY", "NCU_ERR_UNEXPECTED", _c16))

    def _c17() -> None:
        tb = copy.deepcopy(base)
        tb["cross"]["cross_model_pairs"]["nemotron_3p5_lightning_30b__to__gemma4_31b__bf16"]["bootstrap_p_freegauge_ot_vs_raw_od"] = 0.001
        tb["cross"]["cross_model_pairs"]["nemotron_3p5_lightning_30b__to__gemma4_31b__bf16"]["bootstrap_p_freegauge_ot_vs_mismatched"] = 0.001
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_CROSS_MODEL_METRIC", "XT08_CROSS_METRIC_TAMPER", _c17))

    def _c18() -> None:
        tb = copy.deepcopy(base)
        tb["spend"]["active_compute_spend_usd"] = 1.0
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_ACTIVE_SPEND_MATH", "BREV_ACTIVE_SPEND_RECALC", _c18))

    def _c19() -> None:
        tb = copy.deepcopy(base)
        tb["arm1"]["batched_sm120_ptx"]["nvml_runs"]["holo_wht_u64_batched"]["throttle_mask_or"] = 0x400
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_NVML_UNKNOWN_THROTTLE_BIT", "NVML_UNKNOWN_THROTTLE_BIT", _c19))

    def _c20() -> None:
        tb = copy.deepcopy(base)
        arm = tb["arm2"]["gemma4_31b"]["part_2c_full_model_wikitext2"]["nvfp4_g16__r5_shuffled_cal"]
        bf_nll = tb["arm2"]["gemma4_31b"]["part_2c_full_model_wikitext2"]["bf16_reference"]["mean_nll"]
        arm["delta_nll_vs_bf16"] = 0.0001
        arm["mean_nll"] = bf_nll + 0.0001
        arm["ppl"] = math.exp(arm["mean_nll"])
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_R5_SHUFFLED_CAL_BEATS_CAL", "R5_SHUFFLED_CAL_BEATS_CALIBRATED", _c20))

    # 9 R2 remediation R5 controls (ratio re-derivations, unflagged aliasing collapse, & Arm 3 OT gates)
    def _c21() -> None:
        tb = copy.deepcopy(base)
        nv = tb["arm2"]["gemma4_31b"]["part_2d_within_model_xt08_nvfp4"]
        nv["methods"]["null_mismatched_gauge"]["r10"] = nv["methods"]["raw_procrustes_od"]["r10"]
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_MISMATCHED_NULL_ALIASED", "MISMATCHED_NULL_ALIASED", _c21))

    def _c22() -> None:
        tb = copy.deepcopy(base)
        tb["arm1"]["batched_sm120_ptx"]["nvml_runs"]["holo_wht_u64_batched"]["gb_per_s"] += 50.0
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_NVML_GBS_RATIO", "NVML_GBS_RECALC_MISMATCH", _c22))

    def _c23() -> None:
        tb = copy.deepcopy(base)
        tb["arm1"]["batched_sm120_ptx"]["nvml_runs"]["holo_wht_u64_batched"]["energy_tok_per_j"] += 1000.0
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_NVML_TOK_PER_J_RATIO", "NVML_TOK_PER_J_RECALC_MISMATCH", _c23))

    def _c24() -> None:
        tb = copy.deepcopy(base)
        tb["arm1"]["batched_sm120_ptx"]["nvml_runs"]["holo_wht_u64_batched"]["nvml_avg_power_w"] += 20.0
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_NVML_POWER_RATIO", "NVML_POWER_RECALC_MISMATCH", _c24))

    def _c25() -> None:
        tb = copy.deepcopy(base)
        tb["arm1"]["xt07_signal_benchmark"]["par_reduction_sylvester_over_bent4"] = 32.0
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_BENT4_PAR_RATIO", "BENT4_PAR_RECALC_MISMATCH", _c25))

    def _c26() -> None:
        tb = copy.deepcopy(base)
        tb["arm1"]["xt07_signal_benchmark"]["random_nonbent_dg_null"]["exact_sign_test_p"] = 1e-9
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_BENT4_SIGN_P_RATIO", "BENT4_SIGN_P_RECALC_MISMATCH", _c26))

    def _c27() -> None:
        tb = copy.deepcopy(base)
        tb["arm3"]["integrator_and_ot_w2"]["energy_w2_reduction_pct"] = 99.9
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_ARM3_W2_REDUCTION_PCT", "ARM3_W2_RED_RECALC_MISMATCH", _c27))

    def _c28() -> None:
        tb = copy.deepcopy(base)
        tb["arm3"]["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["sinkhorn_jvp_torus_w2"]["frob_dev_from_id"] = 0.0
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_ARM3_OT_TORUS_IDENTITY", "SINKHORN_OT_IDENTITY", _c28))

    def _c29() -> None:
        tb = copy.deepcopy(base)
        tb["arm3"]["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["sinkhorn_jvp_torus_w2"]["marginal_err"] = 0.01
        evaluate_all_gates(tb, study_dir, check_sha256sums=False)
    results.append(_expect_fail("R5_TAMPER_ARM3_OT_MARGINAL_ERR", "ARM3_SINKHORN_OT_MARG", _c29))

    req_ids = set(prereg["required_r5_controls"] if required_ids is None else required_ids)
    expected_all = req_ids | set(EXTRA_R1_R5_CONTROLS) | set(EXTRA_R2_R5_CONTROLS)
    got_ids = {r["control_id"] for r in results}
    require_ok(got_ids == expected_all, "R5_CONTROL_SET_MISMATCH", f"diff={expected_all ^ got_ids}")
    return results


def _write_sha256sums(study_dir: Path) -> int:
    entries: list[str] = []
    for root, dirs, files in os.walk(study_dir, followlinks=False):
        dirs.sort()
        files.sort()
        rpath = Path(root)
        for fname in files:
            rel = (rpath / fname).relative_to(study_dir).as_posix()
            if rel == "SHA256SUMS":
                continue
            raw = read_bytes_nofollow(study_dir, rel)
            entries.append(f"{hashlib.sha256(raw).hexdigest()}  {rel}")
    entries.sort(key=lambda ln: ln.split("  ", 1)[1])
    (study_dir / "SHA256SUMS").write_text("\n".join(entries) + "\n", encoding="utf-8")
    return len(entries)


def write_verdict_and_report(study_dir: Path) -> dict[str, Any]:
    bundle = load_raw_bundle(study_dir)
    # Pass 1: write placeholder files so total hygiene_files_verified == sha256sums_entries_verified
    (study_dir / "STAGE1_VERDICT.json").write_text("{}\n", encoding="utf-8")
    (study_dir / "STAGE1_REPORT.md").write_text("# pending\n", encoding="utf-8")
    n_entries = _write_sha256sums(study_dir)

    verdict = evaluate_all_gates(bundle, study_dir, check_sha256sums=False)
    verdict["kill_gates"]["KG7_nvml_telemetry_and_hygiene"]["sha256sums_entries_verified"] = n_entries
    r5 = run_r5_negative_controls(study_dir)
    verdict["r5_controls"] = {"controls_run": len(r5), "controls_caught": sum(1 for x in r5 if x["caught"]), "controls": r5}
    v_no_sha = {k: v for k, v in verdict.items() if k != "payload_sha256"}
    verdict["payload_sha256"] = hashlib.sha256(canonical_json_bytes(v_no_sha)).hexdigest()

    (study_dir / "STAGE1_VERDICT.json").write_text(json.dumps(verdict, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    (study_dir / "STAGE1_REPORT.md").write_text(render_stage1_report(verdict), encoding="utf-8")
    _write_sha256sums(study_dir)
    return verdict


def check_full_study(study_dir: Path) -> dict[str, Any]:
    bundle = load_raw_bundle(study_dir)
    rederived = evaluate_all_gates(bundle, study_dir, check_sha256sums=True)
    r5 = run_r5_negative_controls(study_dir)
    rederived["r5_controls"] = {"controls_run": len(r5), "controls_caught": sum(1 for x in r5 if x["caught"]), "controls": r5}
    v_no_sha = {k: v for k, v in rederived.items() if k != "payload_sha256"}
    rederived["payload_sha256"] = hashlib.sha256(canonical_json_bytes(v_no_sha)).hexdigest()

    disk_verdict = parse_json_strict(read_bytes_nofollow(study_dir, "STAGE1_VERDICT.json"), "STAGE1_VERDICT.json")
    require_ok(strict_json_eq(rederived, disk_verdict), "VERDICT_PARITY_MISMATCH", "Disk STAGE1_VERDICT.json != rederived")

    disk_report = read_bytes_nofollow(study_dir, "STAGE1_REPORT.md").decode("utf-8")
    expected_report = render_stage1_report(rederived)
    require_ok(disk_report == expected_report, "REPORT_PARITY_MISMATCH", "Disk STAGE1_REPORT.md != rendered")
    return rederived


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-dir", type=Path, default=STUDY_DIR)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()

    if args.write:
        v = write_verdict_and_report(args.study_dir)
        print(json.dumps({"written": True, "status": v["status"], "overall_pass": v["overall_pass"], "payload_sha256": v["payload_sha256"]}, sort_keys=True))
        return 0
    if args.test:
        r5 = run_r5_negative_controls(args.study_dir)
        print(json.dumps({"r5_pass": True, "controls_caught": len(r5)}, sort_keys=True))
        return 0
    v = check_full_study(args.study_dir)
    print(json.dumps({
        "check_pass": True,
        "status": v["status"],
        "overall_pass": v["overall_pass"],
        "in_script_silicon_and_quant_gates_pass": v["in_script_silicon_and_quant_gates_pass"],
        "in_script_within_model_distinct_comparisons_pass": v["in_script_within_model_distinct_comparisons_pass"],
        "in_script_within_model_constellation_prereg_pass": v["in_script_within_model_constellation_prereg_pass"],
        "in_script_cross_model_constellation_pass": v["in_script_cross_model_constellation_pass"],
        "mismatched_null_aliased_ratio": v["kill_gates"]["KG5_xt08_constellation_vs_freegauge_ot"]["mismatched_null_aliased_ratio"],
        "raw_receipts_parsed_count": v["raw_receipts_parsed_count"],
        "payload_sha256": v["payload_sha256"],
        "sha256sums_entries": v["kill_gates"]["KG7_nvml_telemetry_and_hygiene"]["sha256sums_entries_verified"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
