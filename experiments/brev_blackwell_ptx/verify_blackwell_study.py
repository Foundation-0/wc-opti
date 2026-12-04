#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Offline Verifier & Stage-1 Verdict Oracle for EXP-BREV-BLACKWELL-PTX.

100% pure Python stdlib (zero third-party imports, zero local GPU, zero bare asserts).
Re-derives and cross-checks EVERY claim from raw disk receipts:
  - G1: SHA256SUMS full-directory verification (0 skipped), gpu_summary.csv,
        nvidia_smi_q.txt, brev_ls_post_delete_zero.txt, UTC/epoch consistency,
        cuda_tools/env_versions, and Brev cost/wall-time caps.
  - G2: HoloEmit PTX SHA-256, exact 3-kernel Lean body preservation in vec PTX,
        sm_120 ptxas_rc==0, SASS instruction/spill counts, and 65,536-word FNV-1a.
  - G3: Arm A2 parity, 16 fused + 3 quant ABBABAAB Thue-Morse & speedup rederivation,
        explicit ptxas_rc provenance (bw16_int_cuda rc=0 vs 5/5 Triton sm_120a rc=255),
        and honest FP32 22 B/el cast + Had.16.3 vs Walsh-16 disclosures.
  - G4: All 8 privileged root ncu CSV captures (CC 12.0, 0 local spill requests).
  - G5: All 59 steady 20 Hz NVML streams (38 A2 + 21 B3), non-tautological rate/JPT/
        sample checks, dynamic hw/thermal throttle & SW power-cap bitmask accounting,
        and Ministral-3 B3 NVML padding disclosure.
  - G6: 3-family 2026 zero-op V->O symmetry breaking & MLP bilinear FP64/GFB parity.
  - G7: 3-family Part B1 (NVFP4 + INT4 + BW16) orderings & R5 controls, Part B3
        WikiText-2 PPL/R5/dead-Sinkhorn-sih=0 checks, headlined cuts, and explicit
        programmatic gating of every regression row (honest PARTIAL verdict).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
EXPECTED_HOLOEMIT_PTX_SHA256 = "725bbc64eff05e9d0baa4a028752c4d4d00211be92b1ba26dabbf8c13d9395fc"
EXPECTED_HOLOEMIT_FNV64 = "efff5bc400f37d25"
BREV_HOURLY_USD = 4.035744
BUDGET_CAP_USD = 12.00
MAX_WALL_S = 9000
THUE_MORSE_SCHEDULE = "ABBABAAB"
MODELS = ("ministral3_14b", "qwen35_27b", "gemma4_31b")
TRITON_KERNELS = ("dstar_u64_bf16", "dstar_u64_f32", "dstar_had163_bf16", "dstar_had163_f32", "nvfp4_g16")
EXPECTED_QUANT_BENCHMARKS = ("nvfp4_g16_2048x5120", "nvfp4_g16_8192x14336", "bw16_int_2048x5120")
EXPECTED_B3_ARMS = (
    "bf16_reference",
    "nvfp4_g16__baseline_id",
    "nvfp4_g16__s14_u64",
    "nvfp4_g16__d_star_u64",
    "nvfp4_g16__d_star_u64_zero_op_gauge",
    "nvfp4_g16__full_stack_sih_col_sinkhorn",
    "bw16_g16__full_stack_bw16",
    "int4_g64__baseline_id",
    "int4_g64__s14_u64",
    "int4_g64__d_star_u64",
    "int4_g64__d_star_u64_zero_op_gauge",
    "int4_g64__full_stack_sih_col_sinkhorn",
    "nvfp4_g16__r5_shuffled_cal",
    "nvfp4_g16__r5_wrong_inv",
)
EXPECTED_NCU_FILES = (
    "holoemit_holo_a16_folded_parity_vec.csv",
    "holoemit_holo_a16_syndrome_vec.csv",
    "holoemit_holo_a16_secded_heal_vec.csv",
    "triton_dstar_u64_bf16.csv",
    "triton_dstar_had163_bf16.csv",
    "triton_dstar_u64_f32.csv",
    "triton_nvfp4_g16.csv",
    "triton_bw16_int.csv",
)
_SHA_LINE_RE = re.compile(r"^([0-9a-f]{64})  (.+)$")
_UTC_ISO_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})Z$")
_PTX_ENTRY_RE = re.compile(r"\.visible\s+\.entry\s+(\w+)\s*\([^)]*\)\s*\{([\s\S]*?)\n\}", re.MULTILINE)
_HW_THERMAL_THROTTLE_MASK = 8 | 32 | 64 | 128
SPEEDUP_TOL = 1.0 / 2048.0
GFB_DB_TOL = 1.0 / 4096.0
PPL_REL_TOL = 1.0 / 1024.0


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
    if type(val) is not int:
        raise VerifyError("STRICT_INT_REQUIRED", f"{name} must be strict int, got {type(val).__name__}")
    return val


def require_finite_float(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise VerifyError("FINITE_FLOAT_REQUIRED", f"{name} must be numeric, got {type(val).__name__}")
    out = float(val)
    if not math.isfinite(out):
        raise VerifyError("NONFINITE_FLOAT", f"{name} is non-finite: {val!r}")
    return 0.0 if out == 0.0 else out


def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise VerifyError("JSON_DUP_KEY", f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def strict_json_loads(raw: str) -> Any:
    if "\r" in raw:
        raise VerifyError("JSON_CRLF_FORBIDDEN", "CRLF detected in JSON artifact")

    def _reject_const(tok: str) -> Any:
        raise VerifyError("JSON_NONFINITE_CONST", f"Forbidden JSON constant: {tok!r}")

    return json.loads(raw, object_pairs_hook=_no_dup_pairs, parse_constant=_reject_const)


def _read_utf8_exact(path: Path) -> str:
    return path.read_bytes().decode("utf-8")


def strict_json_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(strict_json_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(strict_json_eq(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _nz(v: float, ndigits: int = 6) -> float:
    val = require_finite_float(v, "nz_val")
    r = round(val, ndigits)
    return 0.0 if r == 0.0 else r


def _geomean(vals: list[float]) -> float:
    require_ok(len(vals) > 0, "EMPTY_GEOMEAN", "geomean requires >=1 value")
    log_sum = 0.0
    for v in vals:
        fv = require_finite_float(v, "geomean_elem")
        require_ok(fv > 0.0, "NONPOS_GEOMEAN", f"geomean element must be >0, got {fv}")
        log_sum += math.log(fv)
    return math.exp(log_sum / float(len(vals)))


def sha256_file(path: Path) -> str:
    require_ok(path.is_file(), "MISSING_FILE", f"Missing required file: {path.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_utc_iso_epoch(ts_str: str, label: str) -> int:
    s = ts_str.strip()
    m = _UTC_ISO_RE.match(s)
    require_ok(m is not None, "BAD_UTC_ISO", f"{label}: invalid UTC timestamp {ts_str!r}")
    assert_free_dt = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    return int(assert_free_dt.timestamp())


def parse_brev_epoch_file(path: Path) -> tuple[str, int]:
    require_ok(path.is_file(), "MISSING_BREV_TS", f"Missing {path.name}")
    parts = path.read_text(encoding="utf-8").strip().split()
    require_ok(len(parts) == 2 and parts[1].isdigit(), "BAD_BREV_TS_LINE", f"Malformed {path.name}")
    iso_s, ep_s = parts[0], parts[1]
    iso_ep = parse_utc_iso_epoch(iso_s, path.name)
    ep = int(ep_s)
    require_ok(iso_ep == ep, "BREV_TS_EPOCH_MISMATCH", f"{path.name}: {iso_s} ({iso_ep}) != {ep}")
    return iso_s, ep


def validate_brev_timeline_and_budget(
    t_start: int,
    t_ready: int,
    t_work_start: int,
    t_work_end: int,
    t_del: int,
    t_done: int,
    t_ls: int,
    hourly_usd: float = BREV_HOURLY_USD,
) -> dict[str, Any]:
    require_ok(t_start < t_ready, "G1_ORDER_START_READY", f"t_start={t_start} >= t_ready={t_ready}")
    require_ok(t_ready <= t_work_start, "G1_ORDER_READY_WORK", f"t_ready={t_ready} > t_work_start={t_work_start}")
    require_ok(t_work_start < t_work_end, "G1_ORDER_WORK_WINDOW", f"t_work_start={t_work_start} >= t_work_end={t_work_end}")
    require_ok(t_work_end <= t_del, "G1_ORDER_WORK_DEL", f"t_work_end={t_work_end} > t_del={t_del}")
    require_ok(t_del <= t_done, "G1_ORDER_DEL_DONE", f"t_del={t_del} > t_done={t_done}")
    require_ok(t_ls >= t_done, "G1_ORDER_LS_DONE", f"t_ls={t_ls} < t_done={t_done}")

    wall_to_delete_s = t_del - t_start
    wall_to_done_s = t_done - t_start
    setup_plus_workload_s = t_work_end - t_work_start
    usd_to_delete = (wall_to_delete_s / 3600.0) * hourly_usd
    usd_to_done = (wall_to_done_s / 3600.0) * hourly_usd
    require_ok(usd_to_done <= BUDGET_CAP_USD, "G1_BUDGET_EXCEEDED", f"usd_to_done={usd_to_done:.4f} > {BUDGET_CAP_USD}")
    require_ok(wall_to_done_s <= MAX_WALL_S, "G1_WALL_EXCEEDED", f"wall_to_done_s={wall_to_done_s} > {MAX_WALL_S}")
    return {
        "wall_to_delete_s": wall_to_delete_s,
        "wall_to_done_s": wall_to_done_s,
        "setup_plus_workload_s": setup_plus_workload_s,
        "usd_to_delete": _nz(usd_to_delete, 4),
        "usd_to_done": _nz(usd_to_done, 4),
    }


def verify_sha256sums(study_dir: Path) -> dict[str, Any]:
    manifest_path = study_dir / "SHA256SUMS"
    require_ok(
        manifest_path.is_file() and not manifest_path.is_symlink(),
        "MISSING_SHA256SUMS",
        "Missing or symlinked SHA256SUMS manifest",
    )
    raw_bytes = manifest_path.read_bytes()
    require_ok(b"\r" not in raw_bytes, "SHA256SUMS_CRLF", "CRLF detected in SHA256SUMS")
    raw = raw_bytes.decode("utf-8")
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    require_ok(len(lines) > 0, "EMPTY_SHA256SUMS", "SHA256SUMS is empty")

    entries: dict[str, str] = {}
    for ln in lines:
        m = _SHA_LINE_RE.match(ln)
        require_ok(m is not None, "SHA256SUMS_BAD_LINE", f"Malformed SHA256SUMS line: {ln!r}")
        digest, rel = m.group(1), m.group(2)
        rel_p = Path(rel)
        require_ok(
            not rel_p.is_absolute() and ".." not in rel_p.parts and rel != "SHA256SUMS",
            "SHA256SUMS_UNSAFE_PATH",
            f"Unsafe path in SHA256SUMS: {rel!r}",
        )
        require_ok(rel not in entries, "SHA256SUMS_DUP_ENTRY", f"Duplicate SHA256SUMS entry: {rel!r}")
        entries[rel] = digest

    for rel, expected_sha in entries.items():
        target = study_dir / rel
        require_ok(
            target.is_file() and not target.is_symlink(),
            "SHA256SUMS_MISSING_FILE",
            f"Missing or symlinked pinned file: {rel}",
        )
        got_sha = hashlib.sha256(target.read_bytes()).hexdigest()
        require_ok(got_sha == expected_sha, "SHA256SUMS_MISMATCH", f"Digest mismatch for {rel}")

    disk_files: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(study_dir, followlinks=False):
        dp = Path(dirpath)
        for dn in dirnames:
            require_ok(not (dp / dn).is_symlink(), "SHA256SUMS_SYMLINK_FORBIDDEN", f"Symlink dir: {dn}")
        for fn in filenames:
            fp = dp / fn
            require_ok(not fp.is_symlink(), "SHA256SUMS_SYMLINK_FORBIDDEN", f"Symlink file: {fn}")
            rel_s = fp.relative_to(study_dir).as_posix()
            if rel_s != "SHA256SUMS":
                disk_files.add(rel_s)

    require_ok(
        disk_files == set(entries.keys()),
        "SHA256SUMS_UNTRACKED_FILE",
        f"Untracked files not in SHA256SUMS: {sorted(disk_files - set(entries.keys()))}",
    )
    return {"entries_verified": len(entries), "skipped": 0}


def verify_thue_morse_moments(schedule: str) -> dict[str, int]:
    require_ok(len(schedule) == 8 and set(schedule) == {"A", "B"}, "BAD_TM_SCHED", f"Bad schedule: {schedule!r}")
    a_idx = [i for i, c in enumerate(schedule) if c == "A"]
    b_idx = [i for i, c in enumerate(schedule) if c == "B"]
    require_ok(len(a_idx) == 4 and len(b_idx) == 4, "UNBALANCED_TM", f"Schedule counts unbalanced: {schedule!r}")
    lin_diff = sum(a_idx) - sum(b_idx)
    quad_diff = sum(i * i for i in a_idx) - sum(i * i for i in b_idx)
    require_ok(lin_diff == 0 and quad_diff == 0, "TM_MOMENT_NONZERO", f"lin={lin_diff}, quad={quad_diff}")
    return {"linear_moment_diff": lin_diff, "quadratic_moment_diff": quad_diff}


def compute_holoemit_fnv64_ref() -> str:
    masks = (0xFFFF, 0xAAAA, 0xCCCC, 0xF0F0, 0xFF00)
    fnv = 14695981039346656037
    for w in range(65536):
        fp = ((w >> 1) ^ (w >> 2) ^ (w >> 3)) & 1
        syn = 0
        for b_idx, m in enumerate(masks):
            syn |= ((w & m).bit_count() & 1) << b_idx
        p_all = syn & 1
        pos = (syn >> 1) & 0xF
        is_sec = 1 if p_all == 1 else 0
        is_ded = 1 if (p_all == 0 and pos != 0) else 0
        healed = (w ^ (1 << pos)) if is_sec else w
        sh = (is_ded << 17) | (is_sec << 16) | healed
        mix = (fp << 32) ^ (syn << 24) ^ sh
        fnv = ((fnv ^ mix) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{fnv:016x}"


def extract_holoemit_lean_bodies(ptx_text: str) -> dict[str, str]:
    found = _PTX_ENTRY_RE.findall(ptx_text)
    require_ok(len(found) == 3, "G2_PTX_ENTRY_COUNT", f"Expected 3 entries in holoemit.ptx, got {len(found)}")
    bodies: dict[str, str] = {}
    for fn_name, raw_body in found:
        lines = raw_body.splitlines()
        idx_load = [i for i, ln in enumerate(lines) if ln.strip() == "ld.param.u32 %r0, [param_0];"]
        idx_store = [i for i, ln in enumerate(lines) if re.match(r"^st\.global\.u32\s+\[%rd0\],\s*%r\d+;$", ln.strip())]
        require_ok(
            len(idx_load) == 1 and len(idx_store) == 1 and idx_load[0] < idx_store[0],
            "G2_PTX_BODY_BOUNDS",
            f"Malformed kernel body markers in {fn_name}",
        )
        bodies[fn_name] = "\n".join(lines[idx_load[0] + 1 : idx_store[0]])
    return bodies


def parse_sass_counts(sass_path: Path) -> dict[str, Any]:
    require_ok(sass_path.is_file(), "MISSING_SASS", f"Missing SASS file: {sass_path.name}")
    raw = sass_path.read_text(encoding="utf-8")
    insn_lines = [ln for ln in raw.splitlines() if re.search(r"/\*[0-9a-fA-F]+\*/", ln)]
    joined = "\n".join(insn_lines)
    return {
        "total_sass_insns": len(insn_lines),
        "LOP3_LUT": len(re.findall(r"\bLOP3\.LUT\b", joined)),
        "ULOP3_LUT": len(re.findall(r"\bULOP3\.LUT\b", joined)),
        "POPC": len(re.findall(r"\bPOPC\b", joined)),
        "UPOPC": len(re.findall(r"\bUPOPC\b", joined)),
        "LDL": len(re.findall(r"\bLDL\b", joined)),
        "STL": len(re.findall(r"\bSTL\b", joined)),
        "sass_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
    }


def parse_ncu_csv(csv_path: Path) -> dict[str, Any]:
    require_ok(csv_path.is_file(), "MISSING_NCU_CSV", f"Missing NCU CSV: {csv_path.name}")
    raw_lines = [ln for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln.startswith('"')]
    require_ok(len(raw_lines) >= 20, "NCU_CSV_TOO_SHORT", f"{csv_path.name} has only {len(raw_lines)} CSV rows")
    rows = list(csv.DictReader(raw_lines))
    kernel_name = rows[0]["Kernel Name"]
    cc = rows[0]["CC"]
    require_ok(cc == "12.0", "NCU_NOT_BLACKWELL", f"{csv_path.name} CC={cc!r} != '12.0'")

    def _get(metric_name: str, unit_filter: str | None = None) -> float:
        for r in rows:
            if r.get("Metric Name") == metric_name:
                if unit_filter is not None and r.get("Metric Unit") != unit_filter:
                    continue
                val_s = r.get("Metric Value", "").replace(",", "").strip()
                if val_s:
                    return require_finite_float(float(val_s), f"{csv_path.name}:{metric_name}")
        raise VerifyError("NCU_MISSING_METRIC", f"Missing metric {metric_name!r} ({unit_filter}) in {csv_path.name}")

    dram_bps = _get("Memory Throughput", "byte/s")
    return {
        "kernel_name": kernel_name,
        "cc": cc,
        "duration_us": _nz(_get("Duration", "ns") / 1000.0, 3),
        "dram_gb_per_s": _nz(dram_bps / 1e9, 2),
        "dram_pct_peak": _nz(_get("DRAM Throughput", "%"), 2),
        "mem_pct_peak": _nz(_get("Memory Throughput", "%"), 2),
        "compute_sm_pct_peak": _nz(_get("Compute (SM) Throughput", "%"), 2),
        "l2_hit_rate_pct": _nz(_get("L2 Hit Rate", "%"), 2),
        "regs_per_thread": require_strict_int(int(round(_get("Registers Per Thread", "register/thread"))), "regs"),
        "local_spill_requests": require_strict_int(int(round(_get("Local Memory Spilling Requests", ""))), "spills"),
        "theoretical_occ_pct": _nz(_get("Theoretical Occupancy", "%"), 2),
        "achieved_occ_pct": _nz(_get("Achieved Occupancy", "%"), 2),
        "cpi_cycles": _nz(_get("Warp Cycles Per Issued Instruction", "cycle"), 2),
        "active_threads_per_warp": _nz(_get("Avg. Active Threads Per Warp", ""), 2),
        "csv_sha256": sha256_file(csv_path),
    }


def verify_nvml_record(rec: dict[str, Any], label: str) -> tuple[int, float]:
    require_ok(rec.get("telemetry_complete") is True, "NVML_INCOMPLETE", f"{label}: telemetry_complete != True")
    poll_ok = require_strict_int(rec.get("poll_ok"), f"{label}.poll_ok")
    poll_fail = require_strict_int(rec.get("poll_fail"), f"{label}.poll_fail")
    thr_ok = require_strict_int(rec.get("thr_ok"), f"{label}.thr_ok")
    thr_fail = require_strict_int(rec.get("thr_fail"), f"{label}.thr_fail")
    sample_count = require_strict_int(rec.get("sample_count"), f"{label}.sample_count")
    steps = require_strict_int(rec.get("steps"), f"{label}.steps")
    thr_mask = require_strict_int(rec.get("throttle_mask_or"), f"{label}.throttle_mask_or")
    require_ok(poll_ok >= 35 and poll_fail == 0, "NVML_POLL_FAIL", f"{label}: poll_ok={poll_ok}, poll_fail={poll_fail}")
    require_ok(thr_ok >= 35 and thr_fail == 0, "NVML_THR_FAIL", f"{label}: thr_ok={thr_ok}, thr_fail={thr_fail}")
    require_ok(
        sample_count == poll_ok and sample_count == thr_ok,
        "NVML_SAMPLE_COUNT_MISMATCH",
        f"{label}: sample_count={sample_count}, poll_ok={poll_ok}, thr_ok={thr_ok}",
    )
    require_ok(steps > 0, "NVML_STEPS_BAD", f"{label}: steps={steps}")
    require_ok((thr_mask & _HW_THERMAL_THROTTLE_MASK) == 0, "NVML_HW_THERMAL_THROTTLE", f"{label}: thr_mask={thr_mask}")

    wall_s = require_finite_float(rec.get("wall_s"), f"{label}.wall_s")
    avg_w = require_finite_float(rec.get("nvml_avg_power_w"), f"{label}.nvml_avg_power_w")
    e_j = require_finite_float(rec.get("energy_joules"), f"{label}.energy_joules")
    tok_per_j = require_finite_float(rec.get("energy_tok_per_j"), f"{label}.energy_tok_per_j")
    j_per_tok = require_finite_float(rec.get("energy_j_per_tok"), f"{label}.energy_j_per_tok")
    peak_temp_c = require_finite_float(rec.get("peak_temp_c"), f"{label}.peak_temp_c")
    total_tok = require_strict_int(rec.get("total_tokens"), f"{label}.total_tokens")
    require_ok(total_tok > 0, "NVML_TOKENS_BAD", f"{label}: total_tokens={total_tok}")
    require_ok(1.9 <= wall_s <= 15.0 and 50.0 <= avg_w <= 650.0, "NVML_RANGE_BAD", f"{label}: wall_s={wall_s}, avg_w={avg_w}")
    rate_hz = float(sample_count) / wall_s
    require_ok(10.0 <= rate_hz <= 30.0, "NVML_POLL_RATE_BAD", f"{label}: rate_hz={rate_hz:.2f}")
    require_ok(20.0 <= peak_temp_c <= 95.0, "NVML_TEMP_BAD", f"{label}: peak_temp_c={peak_temp_c}")
    gpu_name = rec.get("gpu_name")
    require_ok(isinstance(gpu_name, str) and "Blackwell" in gpu_name, "NVML_GPU_NAME_BAD", f"{label}: gpu_name={gpu_name!r}")
    require_ok(abs(e_j - avg_w * wall_s) <= max(0.05 * e_j, 0.2), "NVML_ENERGY_MISMATCH", f"{label}: e_j={e_j} vs {avg_w * wall_s}")
    exp_tpj = float(total_tok) / e_j
    require_ok(abs(tok_per_j - exp_tpj) <= max(0.005 * exp_tpj, 0.05), "NVML_TPJ_MISMATCH", f"{label}: {tok_per_j} vs {exp_tpj}")
    exp_jpt = e_j / float(total_tok)
    require_ok(abs(j_per_tok - exp_jpt) <= max(0.005 * exp_jpt, 1e-9), "NVML_JPT_MISMATCH", f"{label}: {j_per_tok} vs {exp_jpt}")
    return thr_mask, peak_temp_c


def verify_g1_silicon_budget_teardown(
    study_dir: Path,
    res_dir: Path,
    manifest_info: dict[str, Any],
) -> dict[str, Any]:
    _, t_start = parse_brev_epoch_file(study_dir / "brev_provision_start.txt")
    _, t_ready = parse_brev_epoch_file(study_dir / "brev_provision_ready.txt")
    _, t_del = parse_brev_epoch_file(study_dir / "brev_delete_start.txt")
    _, t_done = parse_brev_epoch_file(study_dir / "brev_delete_done.txt")

    start_utc_p = res_dir / "start_utc.txt"
    end_utc_p = res_dir / "end_utc.txt"
    require_ok(start_utc_p.is_file() and end_utc_p.is_file(), "G1_MISSING_WORKLOAD_UTC", "Missing start_utc.txt or end_utc.txt")
    t_work_start = parse_utc_iso_epoch(start_utc_p.read_text(encoding="utf-8"), "start_utc.txt")
    t_work_end = parse_utc_iso_epoch(end_utc_p.read_text(encoding="utf-8"), "end_utc.txt")

    brev_ls_p = study_dir / "brev_ls_post_delete_zero.txt"
    require_ok(brev_ls_p.is_file(), "G1_MISSING_BREV_LS", "Missing brev_ls_post_delete_zero.txt")
    brev_ls_raw = brev_ls_p.read_text(encoding="utf-8")
    brev_ls_lines = brev_ls_raw.splitlines()
    require_ok(len(brev_ls_lines) >= 3, "G1_BAD_BREV_LS", "Truncated brev_ls_post_delete_zero.txt")
    t_ls = parse_utc_iso_epoch(brev_ls_lines[0], "brev_ls_post_delete_zero.txt")
    require_ok("No instances in org aska" in brev_ls_raw, "G1_BREV_LS_NONZERO", "brev_ls does not report zero instances")
    json_idx = brev_ls_raw.find("{")
    require_ok(json_idx != -1, "G1_BREV_LS_NO_JSON", "Missing JSON payload in brev_ls_post_delete_zero.txt")
    brev_ls_obj = strict_json_loads(brev_ls_raw[json_idx:])
    require_ok(brev_ls_obj == {"workspaces": None}, "G1_BREV_LS_WORKSPACES", f"Unexpected workspaces: {brev_ls_obj!r}")

    timeline = validate_brev_timeline_and_budget(t_start, t_ready, t_work_start, t_work_end, t_del, t_done, t_ls)

    gpu_csv_p = res_dir / "gpu_summary.csv"
    require_ok(gpu_csv_p.is_file(), "G1_MISSING_GPU_CSV", "Missing results/gpu_summary.csv")
    gpu_rows = list(csv.DictReader(gpu_csv_p.read_text(encoding="utf-8").splitlines()))
    require_ok(len(gpu_rows) == 1, "G1_GPU_CSV_ROW_COUNT", f"Expected 1 GPU row, got {len(gpu_rows)}")
    row = {k.strip(): v.strip() for k, v in gpu_rows[0].items() if k is not None}
    gpu_name = row.get("name", "")
    compute_cap = row.get("compute_cap", "")
    mem_total = row.get("memory.total [MiB]", "")
    driver_ver = row.get("driver_version", "")
    power_limit = row.get("power.limit [W]", "")
    require_ok(
        "Blackwell" in gpu_name and compute_cap == "12.0" and mem_total == "97887 MiB" and power_limit == "600.00 W",
        "G1_GPU_SUMMARY_MISMATCH",
        f"Unexpected gpu_summary.csv row: {row!r}",
    )

    smi_p = res_dir / "nvidia_smi_q.txt"
    require_ok(smi_p.is_file(), "G1_MISSING_NVIDIA_SMI", "Missing results/nvidia_smi_q.txt")
    smi_raw = smi_p.read_text(encoding="utf-8")
    require_ok(
        gpu_name in smi_raw and driver_ver in smi_raw and "Product Architecture" in smi_raw and "Attached GPUs" in smi_raw and ": 1" in smi_raw,
        "G1_NVIDIA_SMI_MISMATCH",
        "nvidia_smi_q.txt does not corroborate gpu_summary.csv",
    )

    tools_p = res_dir / "cuda_tools.txt"
    env_p = res_dir / "env_versions.txt"
    require_ok(tools_p.is_file() and env_p.is_file(), "G1_MISSING_ENV_RECEIPTS", "Missing cuda_tools.txt or env_versions.txt")
    tools_raw = tools_p.read_text(encoding="utf-8")
    env_raw = env_p.read_text(encoding="utf-8")
    require_ok(
        "ptxas" in tools_raw and "cuobjdump" in tools_raw and "ncu" in tools_raw,
        "G1_CUDA_TOOLS_MISSING",
        "cuda_tools.txt missing required tool paths",
    )
    require_ok(gpu_name in env_raw and "cc= (12, 0)" in env_raw, "G1_ENV_VERSIONS_MISMATCH", "env_versions.txt mismatch")

    return {
        "pass": True,
        "status": "PASS",
        "gpu_from_csv": f"{gpu_name} ({mem_total}, cc={compute_cap}, {power_limit}, driver {driver_ver})",
        "driver_version": driver_ver,
        "compute_cap": compute_cap,
        "memory_total": mem_total,
        "power_limit": power_limit,
        "brev_instances_post_delete": 0,
        "wall_to_delete_s": timeline["wall_to_delete_s"],
        "wall_to_done_s": timeline["wall_to_done_s"],
        "setup_plus_workload_s": timeline["setup_plus_workload_s"],
        "usd_to_delete": timeline["usd_to_delete"],
        "usd_to_done": timeline["usd_to_done"],
        "budget_cap_usd": BUDGET_CAP_USD,
        "billing_rate_usd_per_hr": BREV_HOURLY_USD,
        "billing_rate_provenance": "declared_verifier_constant_no_brev_billing_api_receipt",
        "nvdisasm_recorded_in_cuda_tools": ("nvdisasm" in tools_raw),
        "sha256sums_entries_verified": manifest_info["entries_verified"],
        "sha256sums_skipped": manifest_info["skipped"],
    }


def verify_g2_holoemit(study_dir: Path, res_dir: Path) -> tuple[dict[str, Any], str]:
    ptx_path = study_dir / "kernels/holoemit.ptx"
    ptx_sha = sha256_file(ptx_path)
    require_ok(ptx_sha == EXPECTED_HOLOEMIT_PTX_SHA256, "G2_PTX_SHA_MISMATCH", f"holoemit.ptx sha={ptx_sha}")

    a1 = strict_json_loads(_read_utf8_exact(res_dir / "arm_a1_holoemit/holoemit_blackwell_receipt.json"))
    require_ok(a1["hardware"]["sm_arch"] == "sm_120", "G2_SM_ARCH", f"sm_arch={a1['hardware']['sm_arch']!r}")

    vec_ptx_path = res_dir / "arm_a1_holoemit/holoemit_vec_sm_120.ptx"
    require_ok(vec_ptx_path.is_file(), "G2_MISSING_VEC_PTX", "Missing holoemit_vec_sm_120.ptx")
    vec_ptx_text = vec_ptx_path.read_text(encoding="utf-8")
    lean_bodies = extract_holoemit_lean_bodies(ptx_path.read_text(encoding="utf-8"))
    for kname, body_text in lean_bodies.items():
        b_sha = hashlib.sha256(body_text.encode("utf-8")).hexdigest()
        require_ok(a1["lean_body_sha256"].get(kname) == b_sha, "G2_LEAN_BODY_SHA_MISMATCH", f"{kname} body sha mismatch")
        require_ok(body_text in vec_ptx_text, "G2_VEC_BODY_ALTERED", f"{kname} body not verbatim in vec PTX")

    unmod_c = a1["unmodified_ptx_compile_and_sass"]
    vec_c = a1["vectorized_exact_body_ptx_compile_and_sass"]
    require_ok(unmod_c["returncode"] == 0 and vec_c["returncode"] == 0, "G2_PTXAS_RC", "Nonzero ptxas rc in Arm A1")

    unmod_entries = unmod_c["entries"]
    vec_entries = vec_c["entries"]
    require_ok(
        len(unmod_entries) == 3
        and all(
            e["registers"] <= 12 and e["stack_bytes"] == 0 and e["spill_stores_bytes"] == 0 and e["spill_loads_bytes"] == 0
            for e in unmod_entries.values()
        ),
        "G2_UNMOD_REGS",
        "Unmodified holoemit register/spill budget exceeded",
    )
    require_ok(
        len(vec_entries) == 3
        and all(
            e["registers"] <= 16 and e["stack_bytes"] == 0 and e["spill_stores_bytes"] == 0 and e["spill_loads_bytes"] == 0
            for e in vec_entries.values()
        ),
        "G2_VEC_REGS",
        "Vectorized holoemit register/spill budget exceeded",
    )

    unmod_sass = parse_sass_counts(res_dir / "arm_a1_holoemit/holoemit_unmodified_sm_120.sass.txt")
    vec_sass = parse_sass_counts(res_dir / "arm_a1_holoemit/holoemit_vec_sm_120.sass.txt")
    require_ok(
        unmod_sass["sass_sha256"] == unmod_c["sass_stats"]["sass_sha256"]
        and vec_sass["sass_sha256"] == vec_c["sass_stats"]["sass_sha256"],
        "G2_SASS_SHA_MISMATCH",
        "Arm A1 SASS SHA mismatch against receipt",
    )
    require_ok(
        unmod_sass["LDL"] == 0 and unmod_sass["STL"] == 0 and vec_sass["LDL"] == 0 and vec_sass["STL"] == 0,
        "G2_SASS_SPILL",
        "Nonzero LDL/STL in Arm A1 SASS",
    )
    require_ok(
        unmod_sass["LOP3_LUT"] == 21 and unmod_sass["ULOP3_LUT"] == 9 and unmod_sass["POPC"] == 6 and unmod_sass["UPOPC"] == 4,
        "G2_SASS_OPS",
        "Unexpected unmodified holoemit SASS opcode counts",
    )

    ref_fnv = compute_holoemit_fnv64_ref()
    live = a1["live_execution"]
    require_ok(
        ref_fnv == EXPECTED_HOLOEMIT_FNV64
        and live["bit_exact_parity"] is True
        and live["fnv64_gpu"] == EXPECTED_HOLOEMIT_FNV64
        and live["exhaustive_65536_mismatches"] == 0
        and live["unmodified_mismatches"] == 0
        and live["unmodified_stratified_words_tested"] == 3072
        and live["exhaustive_65536_total_evals"] == 196608,
        "G2_LIVE_PARITY",
        "Arm A1 live execution parity check failed",
    )

    gate = {
        "pass": True,
        "status": "PASS",
        "holoemit_ptx_sha256": ptx_sha,
        "lean_body_sha256_verified_3_of_3": True,
        "unmodified_ptxas_rc": unmod_c["returncode"],
        "vectorized_ptxas_rc": vec_c["returncode"],
        "unmodified_head_tail_words": 1024,
        "unmodified_head_tail_total_evals": live["unmodified_stratified_words_tested"],
        "vectorized_exhaustive_words": 65536,
        "vectorized_exhaustive_total_evals": live["exhaustive_65536_total_evals"],
        "fnv64_gpu": live["fnv64_gpu"],
        "unmod_regs": {k: v["registers"] for k, v in unmod_entries.items()},
        "vec_regs": {k: v["registers"] for k, v in vec_entries.items()},
        "unmod_sass": unmod_sass,
        "throughput_timing_method": "host_perf_counter_plus_cuCtxSynchronize_l2_warm_zero_cuEvent",
        "lean_provenance_scope": "external_repo_cross_ref_Moissanite-Labs_holoemit_e0e843e3a118_zero_local_lean_files",
    }
    return gate, ptx_sha


def verify_g3_arm_a2_kernels(res_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    a2 = strict_json_loads(_read_utf8_exact(res_dir / "arm_a2_kernels/arm_a_blackwell_kernels_receipt.json"))
    require_ok(a2["hardware"]["sm_arch"] == "sm_120", "G3_SM_ARCH", f"sm_arch={a2['hardware']['sm_arch']!r}")

    par = a2["parity"]
    require_ok(
        par["bf16_ortho_errors"]["had163"] == 0.0 and par["bf16_ortho_errors"]["u64"] == 0.0,
        "G3_BF16_ORTHO",
        "Nonzero BF16 orthogonality error",
    )
    require_ok(
        par["f32_ieee_dstar_u64_max_abs_err"] <= 1e-5
        and par["f32_ieee_dstar_had163_max_abs_err"] <= 1e-5
        and par["f32_ieee_dstar_u64_roundtrip_max_abs_err"] <= 1e-5,
        "G3_F32_PARITY",
        "FP32 IEEE parity exceeded 1e-5",
    )
    require_ok(par["nvfp4_g16_triton_vs_ref_max_abs_err"] == 0.0, "G3_NVFP4_PARITY", "NVFP4 parity != 0.0")
    require_ok(
        par["bw16_int_cuda_exact_lattice_membership_rate"] == 1.0
        and par["bw16_int_cuda_vs_ref_sqdist_max_diff"] <= 1e-6,
        "G3_BW16_CUDA_PARITY",
        "Native CUDA BW16 parity failed",
    )
    triton_bw16_rate = require_finite_float(
        par["bw16_int_triton36_sm120_warp_slice_diag_membership_rate"],
        "bw16_triton_rate",
    )
    require_ok(0.0 < triton_bw16_rate < 1.0, "G3_BW16_TRITON_DIAG_RANGE", f"Unexpected rate {triton_bw16_rate}")

    tm_moments = verify_thue_morse_moments(THUE_MORSE_SCHEDULE)
    shapes = ("2048x5120", "2048x14336", "8192x5120", "8192x14336")
    pairs = (
        "bf16_dstar_u64_vs_gsr64",
        "bf16_dstar_u64_vs_unfused_u64",
        "bf16_dstar_had163_vs_block16",
        "f32_dstar_u64_vs_gsr64",
    )
    nvml_checked = 0
    a2_sw_power_cap_0x4 = 0
    a2_any_thr = 0
    a2_hw_thermal = 0
    a2_temps: list[float] = []
    rederived_geomeans: dict[str, float] = {}
    receipt_geomeans: dict[str, float] = {}
    f32_unfused_22b_gbps: dict[str, float] = {}

    for pk in pairs:
        spds: list[float] = []
        for sk in shapes:
            rec = a2["benchmarks"][sk][pk]
            verify_thue_morse_moments(rec["schedule"])
            slots = rec["slot_median_ms"]
            a_tm = statistics.mean([slots[i] for i, ch in enumerate(rec["schedule"]) if ch == "A"])
            b_tm = statistics.mean([slots[i] for i, ch in enumerate(rec["schedule"]) if ch == "B"])
            spd = a_tm / b_tm
            require_ok(abs(spd - rec["speedup_x"]) < SPEEDUP_TOL, "G3_SPEEDUP_MISMATCH", f"{sk}.{pk}: {spd} vs {rec['speedup_x']}")
            spds.append(spd)
            if pk == "f32_dstar_u64_vs_gsr64":
                m_dim, k_dim = (int(x) for x in sk.split("x"))
                f32_unfused_22b_gbps[sk] = _nz((m_dim * k_dim * 22 / 1e9) / (a_tm / 1000.0), 2)
            for side in ("nvml_unfused", "nvml_fused"):
                tmask, ptemp = verify_nvml_record(rec[side], f"a2.{sk}.{pk}.{side}")
                nvml_checked += 1
                a2_temps.append(ptemp)
                if tmask & 4:
                    a2_sw_power_cap_0x4 += 1
                if tmask != 0:
                    a2_any_thr += 1
                if tmask & _HW_THERMAL_THROTTLE_MASK:
                    a2_hw_thermal += 1
        gm = _nz(_geomean(spds), 4)
        rec_gm = require_finite_float(a2["thue_morse_geomeans"][pk], f"thue_morse_geomeans.{pk}")
        require_ok(abs(gm - rec_gm) < SPEEDUP_TOL, "G3_GEOMEAN_MISMATCH", f"{pk}: {gm} vs {rec_gm}")
        require_ok(gm > 1.5, "G3_GEOMEAN_LOW", f"{pk}: geomean {gm} <= 1.5")
        rederived_geomeans[pk] = gm
        receipt_geomeans[pk] = rec_gm

    quant_map = a2["quant_benchmarks"]
    require_ok(set(quant_map.keys()) == set(EXPECTED_QUANT_BENCHMARKS), "G3_QUANT_KEYS", f"Unexpected quant keys: {sorted(quant_map)}")
    rederived_quant_speedups: dict[str, float] = {}
    for qk in EXPECTED_QUANT_BENCHMARKS:
        qrec = quant_map[qk]
        verify_thue_morse_moments(qrec["schedule"])
        slots = qrec["slot_median_ms"]
        a_tm = statistics.mean([slots[i] for i, ch in enumerate(qrec["schedule"]) if ch == "A"])
        b_tm = statistics.mean([slots[i] for i, ch in enumerate(qrec["schedule"]) if ch == "B"])
        spd = a_tm / b_tm
        require_ok(abs(spd - qrec["speedup_x"]) < SPEEDUP_TOL, "G3_QUANT_SPEEDUP_MISMATCH", f"{qk}: {spd} vs {qrec['speedup_x']}")
        require_ok(spd > 10.0, "G3_QUANT_SPEEDUP_LOW", f"{qk}: speedup {spd} <= 10.0")
        rederived_quant_speedups[qk] = _nz(spd, 4)
        for side in ("nvml_unfused", "nvml_fused"):
            tmask, ptemp = verify_nvml_record(qrec[side], f"a2.quant.{qk}.{side}")
            nvml_checked += 1
            a2_temps.append(ptemp)
            if tmask & 4:
                a2_sw_power_cap_0x4 += 1
            if tmask != 0:
                a2_any_thr += 1
            if tmask & _HW_THERMAL_THROTTLE_MASK:
                a2_hw_thermal += 1

    # PTX / ptxas / SASS provenance verification (P1-3)
    sass_dir = res_dir / "arm_a2_kernels/triton_sass"
    cuda_aud = a2["sass_audits"]["bw16_int_cuda"]
    cuda_ptx_sha = sha256_file(sass_dir / "bw16_int_cvp_sm_120.ptx")
    cuda_sass = parse_sass_counts(sass_dir / "bw16_int_cvp_sm_120.sass.txt")
    require_ok(
        cuda_aud["ptxas_rc"] == 0
        and cuda_aud["ptxas_spill_loads_bytes"] == 0
        and cuda_aud["ptxas_spill_stores_bytes"] == 0
        and cuda_aud["ptx_sha256"] == cuda_ptx_sha
        and cuda_aud["sass_stats"]["sass_sha256"] == cuda_sass["sass_sha256"],
        "G3_CUDA_PTXAS",
        "Native CUDA bw16_int_cuda ptxas/SASS verification failed",
    )

    triton_ptxas_rc255: list[str] = []
    triton_ptxas_rc0: list[str] = []
    for tn in TRITON_KERNELS:
        aud = a2["sass_audits"][tn]
        ptx_p = sass_dir / f"{tn}_sm_120.ptx"
        ptx_sha = sha256_file(ptx_p)
        require_ok(aud["ptx_sha256"] == ptx_sha, "G3_TRITON_PTX_SHA", f"{tn} PTX sha mismatch")
        ptx_head = ptx_p.read_text(encoding="utf-8")[:512]
        require_ok(".target sm_120a" in ptx_head, "G3_TRITON_TARGET_SM120A", f"{tn} PTX missing .target sm_120a")
        sc = parse_sass_counts(sass_dir / f"{tn}_sm_120.sass.txt")
        require_ok(aud["sass_stats"]["sass_sha256"] == sc["sass_sha256"], "G3_TRITON_SASS_SHA", f"{tn} SASS sha mismatch")
        require_ok(sc["LDL"] == 0 and sc["STL"] == 0, "G3_TRITON_SASS_SPILL", f"{tn} nonzero LDL/STL in SASS")
        n_regs = require_strict_int(aud["triton_n_regs"], f"{tn}.triton_n_regs")
        p_regs = require_strict_int(aud["ptxas_registers"], f"{tn}.ptxas_registers")
        n_spills = require_strict_int(aud["triton_n_spills"], f"{tn}.triton_n_spills")
        require_ok(n_regs > 0 and n_regs == p_regs and n_spills == 0, "G3_TRITON_REGS", f"{tn} bad Triton reg/spill metadata")
        rc = require_strict_int(aud["ptxas_rc"], f"{tn}.ptxas_rc")
        require_ok(rc in (0, 255), "G3_TRITON_PTXAS_RC_UNEXPECTED", f"{tn} unexpected ptxas_rc={rc}")
        if rc == 0:
            triton_ptxas_rc0.append(tn)
        else:
            triton_ptxas_rc255.append(tn)

    standalone_ptxas_all_pass = len(triton_ptxas_rc255) == 0
    gate = {
        "pass": standalone_ptxas_all_pass,
        "status": "PASS" if standalone_ptxas_all_pass else "PARTIAL_TRITON_PTXAS_SM120A_MISMATCH",
        "kernel_parity_and_thue_morse_pass": True,
        "standalone_ptxas_sm120_all_pass": standalone_ptxas_all_pass,
        "standalone_ptxas_sm120_passed_arm_a2": ["bw16_int_cuda"] + triton_ptxas_rc0,
        "triton_ptxas_sm120_target_mismatch_rc255": triton_ptxas_rc255,
        "triton_register_provenance": "triton_compiled_n_regs_and_cubin_cuobjdump_sass_plus_ncu_fallback",
        "thue_morse_moments": tm_moments,
        "rederived_geomeans": rederived_geomeans,
        "receipt_geomeans": receipt_geomeans,
        "f32_geomean_rounding_note": "slot_median_rederived=3.580640->3.5806 vs receipt_per_shape_rounded=3.580652->3.5807",
        "f32_dstar_u64_vs_gsr64_cast_disclosure": "unfused_includes_bf16_to_f32_alloc_cast_22B_per_el_vs_14B_logged",
        "f32_unfused_22b_effective_gb_per_s": f32_unfused_22b_gbps,
        "bf16_dstar_had163_vs_block16_transform_disclosure": "cross_transform_fused_had163_vs_unfused_walsh16",
        "bf16_dstar_u64_vs_unfused_u64_precision_disclosure": "unfused_uses_bf16_d_b_vs_fused_fp32_d_f",
        "rederived_quant_speedups": rederived_quant_speedups,
        "bw16_triton36_scalar_membership_rate": triton_bw16_rate,
        "bw16_triton36_localization_receipted": False,
        "bw16_triton36_ptx_sass_archived": False,
    }
    nvml_meta = {
        "checked": nvml_checked,
        "sw_power_cap_0x4": a2_sw_power_cap_0x4,
        "any_thr": a2_any_thr,
        "hw_thermal": a2_hw_thermal,
        "temp_min_c": min(a2_temps),
        "temp_max_c": max(a2_temps),
    }
    return gate, nvml_meta


def verify_g4_ncu(res_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    ncu_summary: dict[str, Any] = {}
    for fname in EXPECTED_NCU_FILES:
        rec = parse_ncu_csv(res_dir / "ncu" / fname)
        require_ok(rec["local_spill_requests"] == 0, "G4_NCU_SPILL", f"{fname}: local_spill_requests={rec['local_spill_requests']}")
        ncu_summary[fname[:-4]] = rec
    gate = {
        "pass": True,
        "status": "PASS",
        "kernels_profiled": len(ncu_summary),
        "peak_dram_gb_per_s": max(v["dram_gb_per_s"] for v in ncu_summary.values()),
        "peak_dram_pct": max(v["dram_pct_peak"] for v in ncu_summary.values()),
    }
    return gate, ncu_summary


def verify_arm_b_models(res_dir: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    arm_b_summary: dict[str, Any] = {}
    b3_nvml_checked = 0
    b3_sw_power_cap_0x4 = 0
    b3_hw_thermal = 0
    b3_temps: list[float] = []
    b3_pad_pct_by_model: dict[str, float] = {}
    b3_regression_rows: list[str] = []
    b3_per_model_status: dict[str, dict[str, Any]] = {}
    bw16_beats_nvfp4_id_count = 0
    bw16_confounded_models: list[str] = []
    max_r05_gfb_diff_all = 0.0

    for mk in MODELS:
        d = strict_json_loads(_read_utf8_exact(res_dir / f"arm_b_models/arm_b_{mk}_receipt.json"))
        csha = d["corpora_sha256"]
        require_ok(
            csha["cal_prompts_16x128"] != csha["eval_prompts_8x128"]
            and csha["wikitext2_train_cal_32x512"] != csha["wikitext2_test_eval_32x512"],
            "G7_CORPUS_OVERLAP",
            f"{mk}: calibration and eval corpus SHA collided",
        )

        b1_nv = d["part_b1_stratified_sqnr"]["summary"]["nvfp4_g16"]
        b1_bw = d["part_b1_stratified_sqnr"]["summary"]["bw16_g16"]
        b1_i4 = d["part_b1_stratified_sqnr"]["summary"]["int4_g64"]
        require_ok(
            b1_nv["d_star_u64"]["mean_net_sqnr_db"] > b1_nv["s14_u64"]["mean_net_sqnr_db"]
            and b1_nv["s14_u64"]["mean_net_sqnr_db"] > b1_nv["id"]["mean_net_sqnr_db"] + 1.0
            and b1_nv["d_star_sih_col_k4"]["mean_net_sqnr_db"] > b1_nv["d_star_u64"]["mean_net_sqnr_db"],
            "G7_B1_NVFP4_ORDER",
            f"{mk}: B1 NVFP4 ordering failed",
        )
        require_ok(
            b1_i4["d_star_u64"]["mean_net_sqnr_db"] > b1_i4["s14_u64"]["mean_net_sqnr_db"]
            and b1_i4["s14_u64"]["mean_net_sqnr_db"] > b1_i4["id"]["mean_net_sqnr_db"] + 2.0
            and b1_i4["d_star_sih_col_k4"]["mean_net_sqnr_db"] > b1_i4["d_star_u64"]["mean_net_sqnr_db"],
            "G7_B1_INT4_ORDER",
            f"{mk}: B1 INT4 ordering failed",
        )
        require_ok(
            b1_bw["d_star_u64"]["mean_net_sqnr_db"] > b1_bw["s14_u64"]["mean_net_sqnr_db"]
            and b1_bw["s14_u64"]["mean_net_sqnr_db"] > b1_bw["id"]["mean_net_sqnr_db"] + 2.0
            and b1_bw["d_star_sih_col_k4"]["mean_net_sqnr_db"] > b1_bw["d_star_u64"]["mean_net_sqnr_db"]
            and b1_bw["d_star_u64"]["mean_net_sqnr_db"] > b1_nv["d_star_u64"]["mean_net_sqnr_db"] + 1.5,
            "G7_B1_BW16_ORDER",
            f"{mk}: B1 BW16 ordering failed",
        )
        require_ok(
            b1_nv["r5_wrong_inv"]["mean_net_sqnr_db"] < 5.0
            and b1_nv["r5_shuffled_cal"]["mean_net_sqnr_db"] < b1_nv["d_star_u64"]["mean_net_sqnr_db"] - 2.0,
            "G7_B1_R5_FAIL",
            f"{mk}: B1 R5 negative controls failed",
        )

        b2 = d["part_b2_zero_op_gauge_blocks"]
        max_mlp_f64 = max(bv["mlp_bilinear_up_down"]["pre_quant_max_abs_err_dstar_f64"] for bv in b2.values())
        require_ok(max_mlp_f64 < 1e-10, "G6_MLP_F64_ERR", f"{mk}: max_mlp_f64={max_mlp_f64}")
        max_r05_gfb = max(
            abs(
                bv["mlp_bilinear_up_down"]["quantizers"]["nvfp4_g16"]["d_star_u64_r05_sqnr_db"]
                - bv["mlp_bilinear_up_down"]["quantizers"]["nvfp4_g16"]["d_star_u64_plus_gfb_zero_down_scale_sqnr_db"]
            )
            for bv in b2.values()
        )
        require_ok(max_r05_gfb < GFB_DB_TOL, "G6_MLP_GFB_DIFF", f"{mk}: max_r05_gfb={max_r05_gfb}")
        max_r05_gfb_diff_all = max(max_r05_gfb_diff_all, max_r05_gfb)

        vo_checks: dict[str, Any] = {}
        for lk, bv in b2.items():
            a = bv["attn_v_to_o"]
            if "quantizers" not in a:
                continue
            sym = a["vo_symmetry"]
            require_ok(a["r5_gqa_rigidity_err"] > 0.1, "G6_VO_R5_RIGIDITY", f"{mk}.{lk}: rigidity={a['r5_gqa_rigidity_err']}")
            if sym == "GL_dh":
                require_ok(a["active_subgroup_exact_f64_err"] < 1e-10, "G6_VO_GL_ERR", f"{mk}.{lk}: GL err")
            elif sym == "Diag_dh_gated":
                require_ok(
                    a["active_subgroup_exact_f64_err"] <= 1e-10
                    and a["output_gate_obstructs_nondiagonal_O"] is True
                    and a["pre_quant_max_abs_err_O_dh_f32"] > 10.0,
                    "G6_VO_DIAG_ERR",
                    f"{mk}.{lk}: Diag gated obstruction check failed",
                )
            elif sym == "O_dh_vnorm":
                require_ok(
                    a["v_norm_obstructs_nonorthogonal_D"] is True
                    and a["pre_quant_max_abs_err_Diag_dh_f32"] > 10.0
                    and a["pre_quant_max_abs_err_O_dh_f32"] < 0.25,
                    "G6_VO_ORTH_ERR",
                    f"{mk}.{lk}: O_dh v_norm obstruction check failed",
                )
            vo_checks[lk] = {
                "sym": sym,
                "active_f64_err": a["active_subgroup_exact_f64_err"],
                "O_err_f32": a["pre_quant_max_abs_err_O_dh_f32"],
                "Diag_err_f32": a["pre_quant_max_abs_err_Diag_dh_f32"],
                "GL_err_f32": a["pre_quant_max_abs_err_GL_dh_f32"],
                "r5_rigidity_err": a["r5_gqa_rigidity_err"],
            }

        b3 = d["part_b3_full_model_wikitext2"]
        require_ok(set(b3.keys()) == set(EXPECTED_B3_ARMS), "G7_B3_ARMS_MISMATCH", f"{mk}: unexpected B3 arms")
        bf16 = b3["bf16_reference"]
        require_ok(bf16["ppl"] < 40.0, "G7_B3_BF16_PPL", f"{mk}: bf16 ppl={bf16['ppl']}")
        require_ok(
            b3["nvfp4_g16__r5_wrong_inv"]["mean_nll"] > bf16["mean_nll"] + 5.0,
            "G7_B3_R5_WRONG_INV",
            f"{mk}: r5_wrong_inv did not collapse",
        )
        require_ok(
            b3["nvfp4_g16__r5_shuffled_cal"]["mean_nll"] > b3["nvfp4_g16__d_star_u64"]["mean_nll"],
            "G7_B3_R5_SHUF_CAL",
            f"{mk}: r5_shuffled_cal not worse than d_star_u64",
        )

        model_pad_pct = 0.0
        for ak in EXPECTED_B3_ARMS:
            av = b3[ak]
            exp_ppl = math.exp(min(av["mean_nll"], 80.0))
            require_ok(
                abs(av["ppl"] - exp_ppl) < max(PPL_REL_TOL * exp_ppl, PPL_REL_TOL),
                "G7_B3_PPL_FORMULA",
                f"{mk}.{ak}: ppl={av['ppl']} vs exp={exp_ppl}",
            )
            if "nvml" in av:
                tmask, ptemp = verify_nvml_record(av["nvml"], f"b3.{mk}.{ak}")
                b3_nvml_checked += 1
                b3_temps.append(ptemp)
                if tmask & 4:
                    b3_sw_power_cap_0x4 += 1
                if tmask & _HW_THERMAL_THROTTLE_MASK:
                    b3_hw_thermal += 1
                n_eval_tok = require_strict_int(av["n_tokens"], f"b3.{mk}.{ak}.n_tokens")
                nvml_tok = require_strict_int(av["nvml"]["total_tokens"], f"b3.{mk}.{ak}.nvml.total_tokens")
                require_ok(nvml_tok >= n_eval_tok, "G5_B3_NVML_TOK_LT_EVAL", f"{mk}.{ak}: nvml_tok < n_tokens")
                pad_pct = _nz(100.0 * float(nvml_tok - n_eval_tok) / float(nvml_tok), 2)
                model_pad_pct = max(model_pad_pct, pad_pct)
        b3_pad_pct_by_model[mk] = model_pad_pct

        # Empirical check of dead Sinkhorn branch when sih_col_layers_applied == 0 (P1-4)
        sih_nv = require_strict_int(
            b3["nvfp4_g16__full_stack_sih_col_sinkhorn"]["quant_meta"]["sih_col_layers_applied"],
            f"{mk}.sih_nv",
        )
        sih_bw = require_strict_int(
            b3["bw16_g16__full_stack_bw16"]["quant_meta"]["sih_col_layers_applied"],
            f"{mk}.sih_bw",
        )
        require_ok(sih_nv == sih_bw, "G7_B3_SIH_COUNT_MISMATCH", f"{mk}: sih_nv={sih_nv} != sih_bw={sih_bw}")
        if sih_nv == 0:
            require_ok(
                b3["nvfp4_g16__full_stack_sih_col_sinkhorn"]["mean_nll"] == b3["nvfp4_g16__d_star_u64_zero_op_gauge"]["mean_nll"]
                and b3["int4_g64__full_stack_sih_col_sinkhorn"]["mean_nll"] == b3["int4_g64__d_star_u64_zero_op_gauge"]["mean_nll"],
                "G7_B3_SIH0_DEAD_SINKHORN_PARITY",
                f"{mk}: sih=0 arm diverged from zero_op_gauge despite dead Sinkhorn branch",
            )
        else:
            bw16_confounded_models.append(mk)

        bf_nll = bf16["mean_nll"]
        nv_id = b3["nvfp4_g16__baseline_id"]["mean_nll"]
        nv_zg = b3["nvfp4_g16__d_star_u64_zero_op_gauge"]["mean_nll"]
        nv_s14 = b3["nvfp4_g16__s14_u64"]["mean_nll"]
        i4_id = b3["int4_g64__baseline_id"]["mean_nll"]
        i4_zg = b3["int4_g64__d_star_u64_zero_op_gauge"]["mean_nll"]
        i4_s14 = b3["int4_g64__s14_u64"]["mean_nll"]
        bw_nll = b3["bw16_g16__full_stack_bw16"]["mean_nll"]

        nv_zg_cut = _nz(100.0 * (1.0 - (nv_zg - bf_nll) / (nv_id - bf_nll)), 2)
        i4_zg_cut = _nz(100.0 * (1.0 - (i4_zg - bf_nll) / (i4_id - bf_nll)), 2)
        nv_s14_cut = _nz(100.0 * (1.0 - (nv_s14 - bf_nll) / (nv_id - bf_nll)), 2)
        i4_s14_cut = _nz(100.0 * (1.0 - (i4_s14 - bf_nll) / (i4_id - bf_nll)), 2)
        nv_zg_beats = nv_zg < nv_id
        i4_zg_beats = i4_zg < i4_id
        bw_beats = bw_nll < nv_id
        if not nv_zg_beats:
            b3_regression_rows.append(f"{mk}:nvfp4_g16__d_star_u64_zero_op_gauge")
        if not i4_zg_beats:
            b3_regression_rows.append(f"{mk}:int4_g64__d_star_u64_zero_op_gauge")
        if bw_beats:
            bw16_beats_nvfp4_id_count += 1
        else:
            b3_regression_rows.append(f"{mk}:bw16_g16__full_stack_bw16")

        b3_per_model_status[mk] = {
            "nvfp4_zero_op_beats_id": nv_zg_beats,
            "nvfp4_zero_op_excess_nll_cut_pct": nv_zg_cut,
            "nvfp4_s14_u64_excess_nll_cut_pct": nv_s14_cut,
            "int4_zero_op_beats_id": i4_zg_beats,
            "int4_zero_op_excess_nll_cut_pct": i4_zg_cut,
            "int4_s14_u64_excess_nll_cut_pct": i4_s14_cut,
            "bw16_full_stack_beats_nvfp4_id": bw_beats,
            "bw16_full_stack_sih_col_layers": sih_bw,
        }

        arm_b_summary[mk] = {
            "hf_id": d["architecture"]["hf_id"],
            "n_layers": d["architecture"]["n_layers"],
            "vram_bf16_gb": d["architecture"]["vram_bf16_gb"],
            "vo_symmetry_classes": d["architecture"]["vo_symmetry_classes"],
            "b1_nvfp4_id_db": b1_nv["id"]["mean_net_sqnr_db"],
            "b1_nvfp4_s14_u64_db": b1_nv["s14_u64"]["mean_net_sqnr_db"],
            "b1_nvfp4_dstar_u64_db": b1_nv["d_star_u64"]["mean_net_sqnr_db"],
            "b1_nvfp4_sih_col_k4_db": b1_nv["d_star_sih_col_k4"]["mean_net_sqnr_db"],
            "b1_int4_id_db": b1_i4["id"]["mean_net_sqnr_db"],
            "b1_int4_s14_u64_db": b1_i4["s14_u64"]["mean_net_sqnr_db"],
            "b1_int4_dstar_u64_db": b1_i4["d_star_u64"]["mean_net_sqnr_db"],
            "b1_int4_sih_col_k4_db": b1_i4["d_star_sih_col_k4"]["mean_net_sqnr_db"],
            "b1_bw16_id_db": b1_bw["id"]["mean_net_sqnr_db"],
            "b1_bw16_dstar_u64_db": b1_bw["d_star_u64"]["mean_net_sqnr_db"],
            "b1_bw16_sih_col_k4_db": b1_bw["d_star_sih_col_k4"]["mean_net_sqnr_db"],
            "b2_max_mlp_f64_err": max_mlp_f64,
            "b2_max_r05_vs_gfb_diff_db": _nz(max_r05_gfb, 4),
            "b2_vo_checks": vo_checks,
            "b3_bf16_nll": bf_nll,
            "b3_bf16_ppl": bf16["ppl"],
            "b3_bf16_tok_per_s": bf16["tok_per_s"],
            "b3_bf16_tok_per_j": bf16["nvml"]["energy_tok_per_j"],
            "b3_nvml_pad_pct": model_pad_pct,
            "b3_nvfp4_id_nll": nv_id,
            "b3_nvfp4_s14_u64_nll": nv_s14,
            "b3_nvfp4_dstar_u64_nll": b3["nvfp4_g16__d_star_u64"]["mean_nll"],
            "b3_nvfp4_zero_op_gauge_nll": nv_zg,
            "b3_nvfp4_sih_col_dstar_nll": b3["nvfp4_g16__full_stack_sih_col_sinkhorn"]["mean_nll"],
            "b3_bw16_nll": bw_nll,
            "b3_int4_id_nll": i4_id,
            "b3_int4_s14_u64_nll": i4_s14,
            "b3_int4_dstar_u64_nll": b3["int4_g64__d_star_u64"]["mean_nll"],
            "b3_int4_zero_op_gauge_nll": i4_zg,
            "b3_int4_sih_col_dstar_nll": b3["int4_g64__full_stack_sih_col_sinkhorn"]["mean_nll"],
            "b3_r5_shuf_nll": b3["nvfp4_g16__r5_shuffled_cal"]["mean_nll"],
            "b3_r5_wrong_inv_nll": b3["nvfp4_g16__r5_wrong_inv"]["mean_nll"],
            "teardown_vram_mib": d["teardown_vram_mib"],
        }

    require_ok(
        arm_b_summary["ministral3_14b"]["vo_symmetry_classes"] == ["GL_dh"]
        and "Diag_dh_gated" in arm_b_summary["qwen35_27b"]["vo_symmetry_classes"]
        and "O_dh_vnorm" in arm_b_summary["gemma4_31b"]["vo_symmetry_classes"],
        "G6_SYM_CLASSES",
        "3-way V->O symmetry classes mismatch",
    )

    qwen_nv_cut = b3_per_model_status["qwen35_27b"]["nvfp4_zero_op_excess_nll_cut_pct"]
    gemma_i4_cut = b3_per_model_status["gemma4_31b"]["int4_zero_op_excess_nll_cut_pct"]
    qwen_i4_cut = b3_per_model_status["qwen35_27b"]["int4_zero_op_excess_nll_cut_pct"]
    require_ok(qwen_nv_cut > 50.0, "G7_QWEN_NVFP4_CUT_LOW", f"qwen35 nvfp4 cut={qwen_nv_cut}%")
    require_ok(gemma_i4_cut > 50.0, "G7_GEMMA_INT4_CUT_LOW", f"gemma4 int4 cut={gemma_i4_cut}%")
    require_ok(qwen_i4_cut > 0.0, "G7_QWEN_INT4_CUT_NONPOS", f"qwen35 int4 cut={qwen_i4_cut}%")

    universal_b3_pass = len(b3_regression_rows) == 0
    g6_gate = {
        "pass": True,
        "status": "PASS",
        "models_verified": list(MODELS),
        "b2_fp64_check_row_subset": 16,
        "b2_max_r05_vs_gfb_diff_db": _nz(max_r05_gfb_diff_all, 4),
    }
    g7_gate = {
        "pass": universal_b3_pass,
        "status": "PASS" if universal_b3_pass else "PARTIAL_ARCHITECTURE_CONDITIONAL",
        "b1_sqnr_all9_pass": True,
        "b3_r5_and_ppl_integrity_pass": True,
        "b3_headlined_cuts_pass": True,
        "b3_universal_zero_op_and_bw16_beats_baseline_id": universal_b3_pass,
        "qwen35_27b_nvfp4_nll_loss_cut_pct": qwen_nv_cut,
        "gemma4_31b_int4_nll_loss_cut_pct": gemma_i4_cut,
        "qwen35_27b_int4_nll_loss_cut_pct": qwen_i4_cut,
        "bw16_beats_nvfp4_baseline_id_count": bw16_beats_nvfp4_id_count,
        "b3_sinkhorn_branch_dead_arm_b_line_1141": True,
        "b3_bw16_confounded_with_sih_col_models": bw16_confounded_models,
        "b3_quantized_module_scope": "decoder_layers_self_attn_linear_attn_mlp_linears_only_bf16_embed_lm_head",
        "per_model_b3_status": b3_per_model_status,
        "regression_rows": b3_regression_rows,
    }
    b3_nvml_meta = {
        "checked": b3_nvml_checked,
        "sw_power_cap_0x4": b3_sw_power_cap_0x4,
        "hw_thermal": b3_hw_thermal,
        "temp_min_c": min(b3_temps),
        "temp_max_c": max(b3_temps),
        "pad_pct_by_model": b3_pad_pct_by_model,
    }
    return g6_gate, g7_gate, arm_b_summary, b3_nvml_meta


def verify_study(study_dir: Path = STUDY_DIR) -> dict[str, Any]:
    res_dir = study_dir / "results"
    require_ok(res_dir.is_dir(), "MISSING_RESULTS_DIR", f"Missing {res_dir}")

    manifest_info = verify_sha256sums(study_dir)
    g1_gate = verify_g1_silicon_budget_teardown(study_dir, res_dir, manifest_info)
    g2_gate, ptx_sha = verify_g2_holoemit(study_dir, res_dir)
    g3_gate, a2_nvml = verify_g3_arm_a2_kernels(res_dir)
    g4_gate, ncu_summary = verify_g4_ncu(res_dir)
    g6_gate, g7_gate, arm_b_summary, b3_nvml = verify_arm_b_models(res_dir)

    require_ok(
        a2_nvml["checked"] == 38 and b3_nvml["checked"] == 21,
        "G5_NVML_COUNT_MISMATCH",
        f"Expected 38+21 NVML records, got {a2_nvml['checked']}+{b3_nvml['checked']}",
    )
    hw_thermal_total = a2_nvml["hw_thermal"] + b3_nvml["hw_thermal"]
    g5_gate = {
        "pass": True,
        "status": "PASS_WITH_DISCLOSED_SW_POWER_CAP_AND_B3_PAD",
        "arm_a2_records_verified": a2_nvml["checked"],
        "arm_a2_sw_power_cap_0x4_records": a2_nvml["sw_power_cap_0x4"],
        "arm_a2_any_throttle_records": a2_nvml["any_thr"],
        "arm_a2_peak_temp_c_range": [a2_nvml["temp_min_c"], a2_nvml["temp_max_c"]],
        "arm_b3_records_verified": b3_nvml["checked"],
        "arm_b3_sw_power_cap_0x4_records": b3_nvml["sw_power_cap_0x4"],
        "arm_b3_peak_temp_c_range": [b3_nvml["temp_min_c"], b3_nvml["temp_max_c"]],
        "arm_b3_nvml_pad_pct_by_model": b3_nvml["pad_pct_by_model"],
        "hw_or_thermal_throttles": hw_thermal_total,
    }

    kill_gates = {
        "G1_blackwell_sm120_silicon_and_budget": g1_gate,
        "G2_holoemit_lean_to_blackwell_sm120_parity": g2_gate,
        "G3_blackwell_fused_kernels_parity_and_thue_morse": g3_gate,
        "G4_privileged_root_ncu_8_of_8": g4_gate,
        "G5_steady_20hz_nvml_complete": g5_gate,
        "G6_3family_2026_zero_op_gauge_classification": g6_gate,
        "G7_3family_real_wikitext2_and_r5_controls": g7_gate,
    }
    overall_pass = all(g["pass"] is True for g in kill_gates.values())
    verdict_label = "PASS" if overall_pass else "PARTIAL_ARCHITECTURE_CONDITIONAL"

    return {
        "schema": "brev_blackwell_ptx_verdict.v2",
        "engineering_integrity_passed": True,
        "overall_pass": overall_pass,
        "verdict": verdict_label,
        "gates_full_pass_count": sum(1 for g in kill_gates.values() if g["pass"] is True),
        "gates_total_count": len(kill_gates),
        "law4_novelty": "N1",
        "kill_gates": kill_gates,
        "arm_a3_ncu_summary": ncu_summary,
        "arm_b_models_summary": arm_b_summary,
        "source_receipt_sha256": {
            "holoemit_ptx": ptx_sha,
            "arm_a1_holoemit": sha256_file(res_dir / "arm_a1_holoemit/holoemit_blackwell_receipt.json"),
            "arm_a2_kernels": sha256_file(res_dir / "arm_a2_kernels/arm_a_blackwell_kernels_receipt.json"),
            "arm_b_ministral3_14b": sha256_file(res_dir / "arm_b_models/arm_b_ministral3_14b_receipt.json"),
            "arm_b_qwen35_27b": sha256_file(res_dir / "arm_b_models/arm_b_qwen35_27b_receipt.json"),
            "arm_b_gemma4_31b": sha256_file(res_dir / "arm_b_models/arm_b_gemma4_31b_receipt.json"),
        },
    }


def check_verdict_file(verdict: dict[str, Any], verdict_path: Path) -> None:
    require_ok(verdict_path.is_file(), "MISSING_VERDICT_FILE", f"Missing {verdict_path.name}")
    disk_text = _read_utf8_exact(verdict_path)
    disk_obj = strict_json_loads(disk_text)
    require_ok(strict_json_eq(verdict, disk_obj), "CHECK_VERDICT_SEMANTIC_DRIFT", "Verdict semantic mismatch vs disk")
    canonical = json.dumps(verdict, indent=2, sort_keys=True, allow_nan=False) + "\n"
    require_ok(disk_text == canonical, "CHECK_VERDICT_BYTE_DRIFT", "Verdict formatting/byte mismatch vs canonical JSON")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-dir", type=Path, default=STUDY_DIR)
    ap.add_argument("--emit", type=Path, default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    verdict = verify_study(args.study_dir)
    payload = json.dumps(verdict, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.emit is not None:
        args.emit.write_text(payload, encoding="utf-8")
    if args.check:
        check_verdict_file(verdict, args.study_dir / "STAGE1_VERDICT.json")
    if args.json:
        sys.stdout.write(payload)
    else:
        print(
            f"VERDICT={verdict['verdict']} INTEGRITY={verdict['engineering_integrity_passed']} "
            f"OVERALL_PASS={verdict['overall_pass']} "
            f"GATES_FULL_PASS={verdict['gates_full_pass_count']}/{verdict['gates_total_count']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
