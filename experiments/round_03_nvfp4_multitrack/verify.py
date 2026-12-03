# SPDX-License-Identifier: Apache-2.0
"""Deterministic 3x -I -B verifier & R5 self-test suite for Round 03 live Modal H200/CPU16 bundle."""
from __future__ import annotations

import argparse
import copy
import json
import math
import re
import statistics
import unittest
from pathlib import Path
from typing import Any, Callable, NoReturn

HERE = Path(__file__).resolve().parent
RESULTS_PATH = HERE / "results.json"
REPORT_PATH = HERE / "REPORT.md"
DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_NUM_RE = re.compile(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?")


def require(cond: bool, code: str, msg: str) -> None:
    """Fail-closed semantic invariant guard."""
    if not cond:
        raise ValueError(f"{code}: {msg}")


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require(k not in out, "DUP_JSON_KEY", f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _parse_float_finite(raw: str) -> float:
    val = float(raw)
    require(math.isfinite(val), "NON_FINITE_FLOAT", f"Non-finite float in JSON: {raw!r}")
    require(
        not (val == 0.0 and any(ch in raw for ch in "123456789")),
        "UNDERFLOW_FLOAT",
        f"Underflowed float in JSON: {raw!r}",
    )
    return val


def _reject_json_constant(raw: str) -> NoReturn:
    raise ValueError(f"INVALID_JSON_CONST: Invalid JSON constant: {raw!r}")


def _is_num(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val))


def _strict_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_eq(a[k], b[k]) for k in a)
    if isinstance(a, float):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)
    return bool(a == b)


def _strip_md(cell: str) -> str:
    return cell.replace("**", "").replace("`", "").strip()


def _nums(cell: str) -> list[float]:
    return [float(m.replace(",", "")) for m in _NUM_RE.findall(_strip_md(cell))]


def _parse_md_tables(report_txt: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    cur: list[list[str]] = []
    for raw_line in report_txt.splitlines():
        line = raw_line.strip()
        if line.startswith("|") and line.endswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                cur.append(cells)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return tables


def parse_results_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """Parse results.json bytes fail-closed (LF-only UTF-8, finite floats, unique keys)."""
    require(b"\r" not in raw_bytes, "CRLF_DETECTED", "CRLF detected in results.json")
    data = json.loads(
        raw_bytes.decode("utf-8"),
        object_pairs_hook=_reject_dup_keys,
        parse_float=_parse_float_finite,
        parse_constant=_reject_json_constant,
    )
    require(isinstance(data, dict), "TOP_TYPE", "Top-level results.json must be a dict")
    return data


def _verify_honest_scope(data: dict[str, Any]) -> None:
    require(
        data.get("schema") == "wc-opti-round03-nvfp4-multitrack-results/v1",
        "SCHEMA_MISMATCH",
        "Unexpected schema ID",
    )
    require(data.get("energy_disclaimer") == DISCLAIMER, "DISCLAIMER_MISMATCH", "Energy disclaimer mismatch")
    hs = data.get("honest_scope")
    require(isinstance(hs, dict) and hs.get("novelty_tier") == "N0", "NOVELTY_TIER", "honest_scope.novelty_tier != N0")
    require(hs.get("local_gpu_used") is False, "LOCAL_GPU_FLAG", "honest_scope.local_gpu_used must be False")
    require(
        hs.get("signals_measured") is False and hs.get("pinned_cpu_limit_measured") is False,
        "UNMEASURED_GATE_FLAGS",
        "Unmeasured prereg kill-gate booleans must be explicitly False",
    )
    req_disclosures: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("ep1_nvfp4_disclosure", ("ep_size>=2", "HALO_OPT_EP1_FROZEN_NVFP4=1")),
        ("row0_audit_scope_disclosure", ("bank.data[:8]", "128", "mxfp8")),
        ("nvml_window_disclosure", ("wall_s", "76.381432", "[first_ts, last_ts]")),
        ("unmeasured_prereg_gates_disclosure", ("signals <= 1.25%", "PINNED_CPU_LIMIT <= 1.05", "cpu_count=32")),
        ("cpu16_hardware_disclosure", ("cpu=16", "cpu_count=32", "sched_affinity=32")),
        ("b1_cpu16_scope_and_miss_disclosure", ("datasets.map(num_proc=16)", "1.2252x", "1.50x", "add_special_tokens=False")),
        ("rounding_and_precision_notes", ("1112.41", "1.1540x")),
        ("microbench_telemetry_notes", ("sample_count=1", "total_tokens=8192", "tier1_hits=408")),
        ("hook_telemetry_scope_note", ("glu_combine", "fused_head")),
        ("timeout_provenance", ("28.2 min", "1,226.0 s", "240 s")),
    )
    for key, needles in req_disclosures:
        val = hs.get(key)
        require(
            isinstance(val, str) and all(n in val for n in needles),
            "HONEST_SCOPE_DISCLOSURE",
            f"Missing or incomplete honest_scope.{key}",
        )
    deferred = hs.get("deferred_preregistration_arms")
    deferred_joined = " | ".join(deferred) if isinstance(deferred, list) else ""
    require(
        isinstance(deferred, list)
        and len(deferred) >= 5
        and all(tok in deferred_joined for tok in ("Arm A1", "Arm A3", "Arm A4", "--repeats 3", "datasets.map")),
        "DEFERRED_ARMS_DISCLOSURE",
        "honest_scope.deferred_preregistration_arms incomplete",
    )
    hw_cpu = data.get("hardware", {}).get("cpu16", {})
    require(
        type(hw_cpu.get("cpu_count")) is int
        and hw_cpu.get("cpu_count") == 32
        and type(hw_cpu.get("sched_affinity")) is int
        and hw_cpu.get("sched_affinity") == 32,
        "CPU16_HW_METADATA",
        "hardware.cpu16 must preserve live cpu_count=32, sched_affinity=32",
    )


def _verify_e2e_waterfall(data: dict[str, Any]) -> tuple[dict[str, dict[str, dict[str, float]]], bool]:
    e2e = data["e2e_inkling2_mini_nvfp4_waterfall"]
    derived_e2e: dict[str, dict[str, dict[str, float]]] = {}
    halo_gates_ok = True
    expected_stages = {
        "8192x1": {
            "bf16_stock_halo",
            "nvfp4_baseline",
            "nvfp4_glu_head",
            "nvfp4_glu_head_p2b",
            "nvfp4_glu_head_p2a",
            "nvfp4_full_stack",
        },
        "1024x1": {"bf16_stock_halo", "nvfp4_baseline", "nvfp4_full_stack"},
        "16384x1": {"bf16_stock_halo", "nvfp4_full_stack", "nvfp4_full_stack_tier0"},
    }
    for pt, req_stages in expected_stages.items():
        pt_map = e2e[pt]
        require(set(pt_map.keys()) == req_stages, "E2E_STAGE_SET", f"Unexpected stage keys for {pt}")
        seq_len, batch_size = (int(x) for x in pt.split("x"))
        b_bf = pt_map["bf16_stock_halo"]
        b_nv = pt_map.get("nvfp4_baseline")

        bf_steady = b_bf["raw_step_times_s"][5:]
        bf_tok_raw = (len(bf_steady) * seq_len * batch_size) / sum(bf_steady)
        bf_s1, bf_m = b_bf["raw_losses"][0], statistics.mean(b_bf["raw_losses"][1:])
        bf_j_step = b_bf["nvml"]["energy_joules"] / b_bf["num_steps"]

        nv_tok_raw = 0.0
        nv_s1 = nv_m = nv_j_step = 0.0
        if b_nv is not None:
            nv_steady = b_nv["raw_step_times_s"][5:]
            nv_tok_raw = (len(nv_steady) * seq_len * batch_size) / sum(nv_steady)
            nv_s1, nv_m = b_nv["raw_losses"][0], statistics.mean(b_nv["raw_losses"][1:])
            nv_j_step = b_nv["nvml"]["energy_joules"] / b_nv["num_steps"]

        derived_e2e[pt] = {}
        for st_name, st in pt_map.items():
            require(type(st["returncode"]) is int and st["returncode"] == 0, "E2E_RETURNCODE", f"{pt}/{st_name}")
            raw_t = st["raw_step_times_s"]
            raw_l = st["raw_losses"]
            require(
                type(st["num_steps"]) is int and st["num_steps"] == len(raw_t) == len(raw_l) == 25,
                "E2E_NUM_STEPS",
                f"{pt}/{st_name} expected 25 raw step times & losses",
            )
            steady = raw_t[5:]
            steady_tok = len(steady) * seq_len * batch_size
            require(
                type(st["steady_n"]) is int
                and st["steady_n"] == len(steady) == 20
                and type(st["steady_tokens"]) is int
                and st["steady_tokens"] == steady_tok,
                "E2E_STEADY_WINDOW",
                f"{pt}/{st_name} steady window mismatch",
            )
            tok_s_raw = steady_tok / sum(steady)
            med_ms = statistics.median(steady) * 1000.0
            mean_ms = statistics.mean(steady) * 1000.0
            std_ms = statistics.stdev(steady) * 1000.0
            require(
                math.isclose(tok_s_raw, st["tokens_per_second_per_gpu"], rel_tol=0.0, abs_tol=0.01),
                "E2E_TOK_S",
                f"{pt}/{st_name} tok/s {tok_s_raw:.4f} vs {st['tokens_per_second_per_gpu']}",
            )
            require(
                math.isclose(med_ms, st["median_step_ms"], rel_tol=0.0, abs_tol=0.02)
                and math.isclose(mean_ms, st["mean_step_ms"], rel_tol=0.0, abs_tol=0.02)
                and math.isclose(std_ms, st["std_step_ms"], rel_tol=0.0, abs_tol=0.02),
                "E2E_STEP_STATS",
                f"{pt}/{st_name} median/mean/std mismatch",
            )
            sp_bf = tok_s_raw / bf_tok_raw
            require(
                math.isclose(sp_bf, st["speedup_vs_bf16_stock_halo"], rel_tol=0.0, abs_tol=2e-4),
                "E2E_SPEEDUP_BF16",
                f"{pt}/{st_name} speedup_vs_bf16 {sp_bf:.6f} vs {st['speedup_vs_bf16_stock_halo']}",
            )
            res_delta_bf = st["peak_mem_reserved_gib"] - b_bf["peak_mem_reserved_gib"]
            alloc_delta_bf = st["peak_mem_allocated_gib"] - b_bf["peak_mem_allocated_gib"]
            require(
                math.isclose(res_delta_bf, st["vram_reserved_delta_vs_bf16_gib"], rel_tol=0.0, abs_tol=1e-3)
                and math.isclose(alloc_delta_bf, st["vram_alloc_delta_vs_bf16_gib"], rel_tol=0.0, abs_tol=1e-3)
                and st["fits_80gib_h100"] is (st["peak_mem_reserved_gib"] <= 80.0)
                and st["fits_94gib_cap"] is (st["peak_mem_reserved_gib"] <= 94.0),
                "E2E_VRAM_DELTA",
                f"{pt}/{st_name} VRAM delta or fit-flag mismatch",
            )
            mean_loss_raw = statistics.mean(raw_l[1:])
            max_abs_bf = max(abs(a - b) for a, b in zip(raw_l, b_bf["raw_losses"], strict=True))
            d1_bf = abs(raw_l[0] - bf_s1) / abs(bf_s1) * 100.0
            dm_bf = abs(mean_loss_raw - bf_m) / abs(bf_m) * 100.0
            require(
                math.isclose(raw_l[0], st["step1_loss"], rel_tol=0.0, abs_tol=1e-6)
                and math.isclose(mean_loss_raw, st["mean_loss_2_25"], rel_tol=0.0, abs_tol=1e-6)
                and math.isclose(max_abs_bf, st["max_abs_loss_diff_vs_bf16"], rel_tol=0.0, abs_tol=1e-6)
                and math.isclose(d1_bf, st["step1_loss_rel_diff_vs_bf16_pct"], rel_tol=0.0, abs_tol=2e-4)
                and math.isclose(dm_bf, st["mean_loss_rel_diff_vs_bf16_pct"], rel_tol=0.0, abs_tol=2e-4),
                "E2E_LOSS_DERIVATION",
                f"{pt}/{st_name} loss metrics mismatch vs raw_losses",
            )
            nv = st["nvml"]
            tot_tok = st["num_steps"] * seq_len * batch_size
            require(
                nv.get("backend") == "pynvml"
                and type(nv.get("sample_count")) is int
                and nv["sample_count"] >= 10
                and _is_num(nv.get("energy_joules"))
                and nv["energy_joules"] > 0.0
                and _is_num(st.get("wall_s"))
                and st["wall_s"] > 0.0,
                "E2E_NVML_VALID",
                f"{pt}/{st_name} invalid NVML metadata",
            )
            e_j = float(nv["energy_joules"])
            j_step = e_j / st["num_steps"]
            j_delta_bf = (j_step / bf_j_step - 1.0) * 100.0
            require(
                math.isclose(j_step, nv["joules_per_step"], rel_tol=0.0, abs_tol=0.01)
                and math.isclose(e_j / 3600.0, nv["energy_wh_run"], rel_tol=0.0, abs_tol=1e-4)
                and math.isclose(e_j / tot_tok, nv["energy_j_per_tok"], rel_tol=0.0, abs_tol=2e-6)
                and math.isclose(tot_tok / e_j, nv["energy_tok_per_j"], rel_tol=0.0, abs_tol=2e-3)
                and math.isclose(e_j / st["wall_s"], nv["nvml_avg_power_w"], rel_tol=0.0, abs_tol=0.05)
                and math.isclose(j_delta_bf, nv["joules_delta_vs_bf16_pct"], rel_tol=0.0, abs_tol=0.02),
                "E2E_NVML_MATH",
                f"{pt}/{st_name} NVML physics mismatch",
            )
            entry_d: dict[str, float] = {
                "tok_s": round(tok_s_raw, 2),
                "sp_bf": round(round(tok_s_raw, 2) / round(bf_tok_raw, 2), 4),
                "res_delta_bf": round(res_delta_bf, 3),
                "j_delta_bf": round(j_delta_bf, 2),
            }
            if b_nv is not None:
                sp_nv = tok_s_raw / nv_tok_raw
                j_delta_nv = (j_step / nv_j_step - 1.0) * 100.0
                d1_nv = abs(raw_l[0] - nv_s1) / abs(nv_s1) * 100.0
                dm_nv = abs(mean_loss_raw - nv_m) / abs(nv_m) * 100.0
                max_abs_nv = max(abs(a - b) for a, b in zip(raw_l, b_nv["raw_losses"], strict=True))
                res_delta_nv = st["peak_mem_reserved_gib"] - b_nv["peak_mem_reserved_gib"]
                alloc_delta_nv = st["peak_mem_allocated_gib"] - b_nv["peak_mem_allocated_gib"]
                require(
                    math.isclose(sp_nv, st["speedup_vs_nvfp4_baseline"], rel_tol=0.0, abs_tol=2e-4)
                    and math.isclose(j_delta_nv, st["joules_delta_vs_nvfp4_pct"], rel_tol=0.0, abs_tol=0.02)
                    and math.isclose(res_delta_nv, st["vram_reserved_delta_vs_nvfp4_gib"], rel_tol=0.0, abs_tol=1e-3)
                    and math.isclose(alloc_delta_nv, st["vram_alloc_delta_vs_nvfp4_gib"], rel_tol=0.0, abs_tol=1e-3)
                    and math.isclose(max_abs_nv, st["max_abs_loss_diff_vs_nvfp4"], rel_tol=0.0, abs_tol=1e-6)
                    and math.isclose(d1_nv, st["step1_loss_rel_diff_vs_nvfp4_pct"], rel_tol=0.0, abs_tol=2e-4)
                    and math.isclose(dm_nv, st["mean_loss_rel_diff_vs_nvfp4_pct"], rel_tol=0.0, abs_tol=2e-4),
                    "E2E_VS_NVFP4_DERIVATION",
                    f"{pt}/{st_name} vs-NVFP4 metrics mismatch",
                )
                entry_d["sp_nv"] = round(round(tok_s_raw, 2) / round(nv_tok_raw, 2), 4)
                entry_d["j_delta_nv"] = round(j_delta_nv, 2)
            derived_e2e[pt][st_name] = entry_d
            if not (
                d1_bf <= 1.0
                and dm_bf <= 0.5
                and st["batch_digests_exact_match"] is True
                and st["data_verification"] == "exact match"
            ):
                halo_gates_ok = False

    # 6-decimal live-step loss identity invariants across P2a/K128 toggles
    e8, e16 = e2e["8192x1"], e2e["16384x1"]
    require(
        e8["nvfp4_glu_head"]["raw_losses"] == e8["nvfp4_glu_head_p2a"]["raw_losses"]
        and e8["nvfp4_glu_head_p2b"]["raw_losses"] == e8["nvfp4_full_stack"]["raw_losses"]
        and e16["nvfp4_full_stack"]["raw_losses"] == e16["nvfp4_full_stack_tier0"]["raw_losses"],
        "E2E_P2A_LOSS_IDENTITY",
        "Expected bit-identical 6-decimal loss trajectories across P2a/K128 toggles",
    )
    return derived_e2e, halo_gates_ok


def _verify_budget(data: dict[str, Any]) -> tuple[float, float, float]:
    bud = data["budget_and_cost"]
    require(bud.get("local_gpu_used") is False, "BUDGET_LOCAL_GPU", "budget_and_cost.local_gpu_used must be False")
    require(len(bud["gpu_runs"]) > 0 and len(bud["cpu16_runs"]) > 0, "BUDGET_EMPTY_RUNS", "Empty run ledger")
    gpu_tot = round(sum(float(r["est_cost_usd"]) for r in bud["gpu_runs"]), 4)
    cpu_tot = round(sum(float(r["est_cost_usd"]) for r in bud["cpu16_runs"]), 4)
    grand_tot = round(gpu_tot + cpu_tot, 4)
    require(
        math.isclose(gpu_tot, bud["gpu_total_cost_usd"], rel_tol=0.0, abs_tol=1e-6)
        and math.isclose(cpu_tot, bud["cpu16_total_cost_usd"], rel_tol=0.0, abs_tol=1e-6)
        and math.isclose(grand_tot, bud["total_modal_cost_usd"], rel_tol=0.0, abs_tol=1e-6),
        "BUDGET_LEDGER",
        f"Budget sum mismatch: gpu={gpu_tot}, cpu={cpu_tot}, total={grand_tot}",
    )
    return gpu_tot, cpu_tot, grand_tot


def _verify_part1_and_part3(data: dict[str, Any]) -> dict[str, Any]:
    p1 = data["nvfp4_audit_and_k128_h200"]
    audits = p1["row0_audits"]
    require(len(audits) == 3, "ROW0_AUDIT_COUNT", f"Expected 3 row0_audits, got {len(audits)}")
    for aname, ares in audits.items():
        require(
            ares["passed"] is True
            and ares["quant_format"] == "nvfp4"
            and ares["full_128e_bit_exact_vs_stock_halo"] is True
            and ares["full_128e_max_abs_vs_stock_halo"] == 0.0
            and ares["row0_ref_max_abs"] == 0.0
            and ares["boundary_tile_max_abs"] == 0.0
            and ares["failure_codes"] == [],
            "ROW0_AUDIT",
            f"Row-0 audit failed for {aname}",
        )

    r5 = p1["r5_fault_injection_gpu"]
    r5_details = r5["details"]
    require(
        type(r5["total_faults"]) is int
        and type(r5["caught_count"]) is int
        and r5["total_faults"] == 6
        and r5["caught_count"] == r5["total_faults"]
        and len(r5_details) == 6
        and all(d["caught"] is True and len(d["codes"]) > 0 for d in r5_details.values()),
        "R5_GPU_FAULTS",
        "r5_fault_injection_gpu must catch 6/6 faults with non-empty codes",
    )

    k1 = p1["k1152_single_dequant"]
    k1_sp = round(k1["stock_eager_ms"] / k1["k128_triton_ms"], 3)
    require(
        math.isclose(k1_sp, k1["speedup_x"], rel_tol=0.0, abs_tol=1e-3)
        and k1["stock_eager_warnings"] >= 1
        and k1["quant_format"] == "nvfp4"
        and all(
            k1[k_nv]["backend"] == "pynvml"
            and k1[k_nv]["energy_joules"] > 0.0
            and math.isclose(k1[k_nv]["energy_joules"] / 3600.0, k1[k_nv]["energy_wh_run"], rel_tol=0.0, abs_tol=1e-4)
            for k_nv in ("nvml_stock_eager", "nvml_k128_triton")
        ),
        "K1152_DERIVATION",
        f"k1152_single_dequant speedup/NVML mismatch: {k1_sp} vs {k1['speedup_x']}",
    )

    l24 = p1["full_24l_real_nvfp4_lifecycle"]
    stock_ms = l24["stock_uncached_k256_eager"]["dequant_wall_ms"]
    l24_sp: dict[str, float] = {}
    for name, row in l24.items():
        sp = round(stock_ms / row["dequant_wall_ms"], 3)
        cut = round((1.0 - row["actual_dequants"] / row["total_bank_calls"]) * 100.0, 2)
        nv = row["nvml"]
        e_j = float(nv["energy_joules"])
        j_step = float(nv["joules_per_step"])
        require(
            math.isclose(sp, row["speedup_vs_stock_x"], rel_tol=0.0, abs_tol=1e-3)
            and math.isclose(cut, row["dequant_cut_pct"], rel_tol=0.0, abs_tol=0.01)
            and nv["backend"] == "pynvml"
            and math.isclose(e_j / 3600.0, nv["energy_wh_run"], rel_tol=0.0, abs_tol=1e-4)
            and math.isclose(j_step / 8192.0, nv["energy_j_per_tok"], rel_tol=0.0, abs_tol=2e-6)
            and math.isclose(8192.0 / j_step, nv["energy_tok_per_j"], rel_tol=0.0, abs_tol=0.02),
            "L24_DERIVATION",
            f"24L lifecycle derivation mismatch for {name}",
        )
        if name.startswith("p2a_"):
            require(
                type(row["max_inter_layer_tier0_bytes"]) is int
                and row["max_inter_layer_tier0_bytes"] == 0
                and type(row["tier1_evictions"]) is int
                and row["tier1_evictions"] == 0,
                "L24_KIRCHHOFF_TIER0",
                f"24L Kirchhoff/Tier-0 invariant violated for {name}",
            )
        l24_sp[name] = sp

    q3 = data["qwen3_4b_p3_grpo_h200"]["shapes"]
    q3_sp: dict[str, float] = {}
    for sname, s in q3.items():
        sp = round(s["flat_fwd_bwd_ms"] / s["tree_fwd_bwd_ms"], 3)
        comp = round(s["flat_tokens"] / s["tree_tokens"], 3)
        vram = round(s["flat_peak_mib"] - s["tree_peak_mib"], 1)
        require(
            s["flat_tokens"] == s["G"] * (s["P"] + s["L"])
            and s["tree_tokens"] == s["P"] + s["G"] * s["L"]
            and math.isclose(comp, s["token_compression_x"], rel_tol=0.0, abs_tol=1e-3)
            and math.isclose(sp, s["speedup_x"], rel_tol=0.0, abs_tol=1e-3)
            and math.isclose(vram, s["vram_saved_mib"], rel_tol=0.0, abs_tol=0.2)
            and s["sibling_c1_mutated_drift"] > 1.0,
            "QWEN3_P3_DERIVATION",
            f"Qwen3-4B P3 derivation mismatch for {sname}",
        )
        for k_nv in ("nvml_flat", "nvml_tree"):
            nv = s[k_nv]
            e_j = float(nv["energy_joules"])
            steps_n = round(e_j / float(nv["joules_per_step"]))
            tot_tok = steps_n * s["flat_tokens"]
            require(
                nv["backend"] == "pynvml"
                and steps_n == 10
                and math.isclose(e_j / 3600.0, nv["energy_wh_run"], rel_tol=0.0, abs_tol=1e-4)
                and math.isclose(e_j / tot_tok, nv["energy_j_per_tok"], rel_tol=0.0, abs_tol=2e-6)
                and math.isclose(tot_tok / e_j, nv["energy_tok_per_j"], rel_tol=0.0, abs_tol=0.02),
                "QWEN3_P3_NVML",
                f"Qwen3-4B P3 NVML physics mismatch for {sname}/{k_nv}",
            )
        q3_sp[sname] = sp

    return {
        "k1152_speedup_x": k1_sp,
        "k1152_bit_exact_delta0": k1["bit_exact_delta0"] is True,
        "k1152_eager_warnings_zero": k1["k128_eager_warnings"] == 0,
        "l24_steady_speedup_x": l24_sp["p2a_kirchhoff_24g_k128_steady"],
        "l24_tier0_speedup_x": l24_sp["p2a_tier0_0b_crosslayer_k128"],
        "r5_caught_all6": True,
        "q3_p512_speedup_x": q3_sp["qwen3_4b_grpo_g8_p512_l328"],
        "q3_p1024_speedup_x": q3_sp["qwen3_4b_grpo_g8_p1024_l512"],
        "q3_sibling_leak_zero": bool(
            q3["qwen3_4b_grpo_g8_p512_l328"]["sibling_c0_leak"] == 0.0
            and q3["qwen3_4b_grpo_g8_p1024_l512"]["sibling_c0_leak"] == 0.0
        ),
    }


def _verify_cpu16(data: dict[str, Any]) -> dict[str, Any]:
    c16 = data["p1_cpu16_all16_tracks"]
    rows = c16["rows"]
    require(len(rows) == 16, "CPU16_ROW_COUNT", f"Expected 16 *-cpu16 rows, got {len(rows)}")
    raw_1t_all: list[float] = []
    raw_1t_p14: list[float] = []
    raw_1t_dp: list[float] = []
    raw_1t_tok: list[float] = []
    raw_16t_all: list[float] = []

    for r in rows:
        p1t, r16 = r["pinned_1t"], r["rayon_16t"]
        sp1_raw = p1t["ref_s"] / p1t["opt_s"]
        ref_rps = p1t["n_docs"] / p1t["ref_s"]
        opt_rps = p1t["n_docs"] / p1t["opt_s"]
        ray_rps = r16["n_docs"] / r16["wall_s"]
        sp16_raw = ray_rps / ref_rps
        mt1_raw = p1t["total_tokens"] / (p1t["opt_s"] * 1e6)
        mt16_raw = r16["total_tokens"] / (r16["wall_s"] * 1e6)
        require(
            math.isclose(sp1_raw, p1t["speedup_x"], rel_tol=0.0, abs_tol=0.002)
            and math.isclose(sp16_raw, r16["speedup_vs_1t_ref_x"], rel_tol=0.0, abs_tol=0.002)
            and math.isclose(ref_rps, p1t["ref_rows_per_s"], rel_tol=0.0, abs_tol=0.5)
            and math.isclose(opt_rps, p1t["opt_rows_per_s"], rel_tol=0.0, abs_tol=0.5)
            and math.isclose(ray_rps, r16["rows_per_s"], rel_tol=0.0, abs_tol=0.5)
            and math.isclose(mt1_raw, p1t["opt_mtok_per_s"], rel_tol=0.0, abs_tol=0.002)
            and math.isclose(mt16_raw, r16["mtok_per_s"], rel_tol=0.0, abs_tol=0.002)
            and type(r16["threads"]) is int
            and r16["threads"] == 16
            and bool(_HEX64_RE.match(str(p1t["content_sha256"]))),
            "CPU16_ROW_DERIVATION",
            f"CPU16 per-row derivation failed for {r['row_id']}",
        )
        raw_1t_all.append(sp1_raw)
        raw_16t_all.append(sp16_raw)
        if r["primary"] is True:
            raw_1t_p14.append(sp1_raw)
        if r["mode"] == "data-processing":
            raw_1t_dp.append(sp1_raw)
        else:
            raw_1t_tok.append(sp1_raw)

    def _geo(vals: list[float]) -> float:
        return math.exp(statistics.fmean(math.log(v) for v in vals))

    g_1t_all = round(_geo([r["pinned_1t"]["speedup_x"] for r in rows]), 4)
    g_1t_p14 = round(_geo([r["pinned_1t"]["speedup_x"] for r in rows if r["primary"] is True]), 4)
    g_1t_dp = round(_geo([r["pinned_1t"]["speedup_x"] for r in rows if r["mode"] == "data-processing"]), 4)
    g_1t_tok = round(_geo([r["pinned_1t"]["speedup_x"] for r in rows if r["mode"] == "tokenization"]), 4)
    g_16t = round(_geo([r["rayon_16t"]["speedup_vs_1t_ref_x"] for r in rows]), 4)

    require(
        math.isclose(g_1t_all, _geo(raw_1t_all), rel_tol=0.0, abs_tol=5e-4)
        and math.isclose(g_1t_p14, _geo(raw_1t_p14), rel_tol=0.0, abs_tol=5e-4)
        and math.isclose(g_1t_dp, _geo(raw_1t_dp), rel_tol=0.0, abs_tol=5e-4)
        and math.isclose(g_1t_tok, _geo(raw_1t_tok), rel_tol=0.0, abs_tol=5e-4)
        and math.isclose(g_16t, _geo(raw_16t_all), rel_tol=0.0, abs_tol=5e-4),
        "CPU16_RAW_GEOMEAN",
        "CPU16 geomeans diverged from raw ref_s/opt_s ratios",
    )

    all_1t_exact = all(
        r["pinned_1t"]["digest_bit_exact"] is True and r["pinned_1t"]["batch_digests_exact"] is True for r in rows
    )
    all_16t_exact = all(r["rayon_16t"]["parity_bit_exact"] is True for r in rows)
    rederived_summary = {
        "total_rows": len(rows),
        "primary_rows": len(raw_1t_p14),
        "all_pinned_1t_bit_exact": all_1t_exact,
        "all_rayon_16t_bit_exact": all_16t_exact,
        "geomean_pinned_1t_all16_x": g_1t_all,
        "geomean_pinned_1t_primary14_x": g_1t_p14,
        "geomean_pinned_1t_tokenization_x": g_1t_tok,
        "geomean_pinned_1t_data_processing_x": g_1t_dp,
        "geomean_rayon_16t_vs_1t_ref_x": g_16t,
    }
    require(
        _strict_eq(rederived_summary, c16["summary"]),
        "CPU16_SUMMARY_PARITY",
        "p1_cpu16_all16_tracks.summary mismatch against re-derived values",
    )
    gb = c16["gemma4_bos_contract"]
    require(
        type(gb["bos_token_id"]) is int
        and gb["bos_token_id"] == 2
        and gb["explicit_bos2_contract_passed"] is True
        and type(gb["validated_tokens"]) is int
        and gb["validated_tokens"] > 0,
        "GEMMA4_BOS_CONTRACT",
        "Invalid gemma4_bos_contract metadata",
    )
    return {
        "total_rows": len(rows),
        "all16_bit_exact": bool(all_1t_exact and all_16t_exact),
        "g_1t_all": g_1t_all,
        "g_1t_dp": g_1t_dp,
        "g_16t": g_16t,
        "gemma4_caught": gb["raw_add_special_tokens_caught_missing_bos"] is True,
    }


def _verify_report_tables(report_txt: str, data: dict[str, Any]) -> None:
    require("\r" not in report_txt, "REPORT_CRLF", "CRLF detected in REPORT.md")
    tables = _parse_md_tables(report_txt)
    require(len(tables) == 6, "REPORT_TABLE_COUNT", f"Expected 6 Markdown tables in REPORT.md, found {len(tables)}")

    # Table 1 (§2.1: 8192x1 waterfall, 6 rows)
    t_8k = tables[1][1:]
    e8 = data["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]
    require(len(t_8k) == 6, "REPORT_T8K_COUNT", f"Expected 6 rows in §2.1 table, got {len(t_8k)}")
    for row in t_8k:
        st_name = _strip_md(row[0]).split()[0]
        st = e8[st_name]
        nv = st["nvml"]
        med_mean_std = _nums(row[4])
        alloc_res = _nums(row[5])
        loss_pcts = _nums(row[7])
        nv_nums = _nums(row[8])
        require(
            math.isclose(_nums(row[1])[0], st["tokens_per_second_per_gpu"], abs_tol=0.01)
            and math.isclose(_nums(row[2])[0], st["speedup_vs_nvfp4_baseline"], abs_tol=1e-4)
            and math.isclose(_nums(row[3])[0], st["speedup_vs_bf16_stock_halo"], abs_tol=1e-4)
            and math.isclose(med_mean_std[0], st["median_step_ms"], abs_tol=0.01)
            and math.isclose(med_mean_std[1], st["mean_step_ms"], abs_tol=0.01)
            and math.isclose(med_mean_std[2], st["std_step_ms"], abs_tol=0.01)
            and math.isclose(alloc_res[0], st["peak_mem_allocated_gib"], abs_tol=1e-3)
            and math.isclose(alloc_res[1], st["peak_mem_reserved_gib"], abs_tol=1e-3)
            and math.isclose(_nums(row[6])[0], st["vram_reserved_delta_vs_bf16_gib"], abs_tol=1e-3)
            and math.isclose(loss_pcts[0], round(st["step1_loss_rel_diff_vs_bf16_pct"], 3), abs_tol=1e-3)
            and math.isclose(loss_pcts[1], round(st["mean_loss_rel_diff_vs_bf16_pct"], 3), abs_tol=1e-3)
            and math.isclose(nv_nums[0], nv["nvml_avg_power_w"], abs_tol=0.01)
            and math.isclose(nv_nums[1], round(nv["joules_per_step"], 2), abs_tol=0.01)
            and math.isclose(nv_nums[-2], nv["energy_tok_per_j"], abs_tol=1e-3)
            and math.isclose(nv_nums[-1], round(nv["energy_wh_run"], 3), abs_tol=1e-3),
            "REPORT_T8K_PARITY",
            f"REPORT.md §2.1 table mismatch on {st_name}",
        )

    # Table 2 (§2.2: 1024x1 & 16384x1 cells, 6 rows)
    t_22 = tables[2][1:]
    e2e = data["e2e_inkling2_mini_nvfp4_waterfall"]
    require(len(t_22) == 6, "REPORT_T22_COUNT", f"Expected 6 rows in §2.2 table, got {len(t_22)}")
    for row in t_22:
        pt, st_name = _strip_md(row[0]).split()[:2]
        st = e2e[pt][st_name]
        nv = st["nvml"]
        alloc_res = _nums(row[5])
        loss_pcts = _nums(row[8])
        nv_nums = _nums(row[9])
        sp_nv_ok = (
            math.isclose(_nums(row[2])[0], st["speedup_vs_nvfp4_baseline"], abs_tol=1e-4)
            if "speedup_vs_nvfp4_baseline" in st
            else "—" in row[2]
        )
        require(
            sp_nv_ok
            and math.isclose(_nums(row[1])[0], st["tokens_per_second_per_gpu"], abs_tol=0.01)
            and math.isclose(_nums(row[3])[0], st["speedup_vs_bf16_stock_halo"], abs_tol=1e-4)
            and math.isclose(_nums(row[4])[0], st["median_step_ms"], abs_tol=0.01)
            and math.isclose(alloc_res[0], st["peak_mem_allocated_gib"], abs_tol=1e-3)
            and math.isclose(alloc_res[1], st["peak_mem_reserved_gib"], abs_tol=1e-3)
            and math.isclose(_nums(row[6])[0], st["vram_reserved_delta_vs_bf16_gib"], abs_tol=1e-3)
            and math.isclose(loss_pcts[0], round(st["step1_loss_rel_diff_vs_bf16_pct"], 3), abs_tol=1e-3)
            and math.isclose(loss_pcts[1], round(st["mean_loss_rel_diff_vs_bf16_pct"], 3), abs_tol=1e-3)
            and math.isclose(nv_nums[0], nv["nvml_avg_power_w"], abs_tol=0.01)
            and math.isclose(nv_nums[1], round(nv["joules_per_step"], 2), abs_tol=0.01)
            and math.isclose(nv_nums[-2], nv["energy_tok_per_j"], abs_tol=1e-3)
            and math.isclose(nv_nums[-1], round(nv["energy_wh_run"], 3), abs_tol=1e-3),
            "REPORT_T22_PARITY",
            f"REPORT.md §2.2 table mismatch on {pt}/{st_name}",
        )

    # Table 3 (§3.1: 24L real NVFP4/MXFP8 lifecycle, 5 rows)
    t_24l = tables[3][1:]
    l24 = data["nvfp4_audit_and_k128_h200"]["full_24l_real_nvfp4_lifecycle"]
    require(len(t_24l) == 5, "REPORT_T24L_COUNT", f"Expected 5 rows in §3.1 table, got {len(t_24l)}")
    for row in t_24l:
        st_name = _strip_md(row[0]).split()[0]
        entry = l24[st_name]
        deq_nums = _nums(row[3])
        require(
            math.isclose(_nums(row[1])[0], entry["dequant_wall_ms"], abs_tol=1e-3)
            and math.isclose(_nums(row[2])[0], entry["speedup_vs_stock_x"], abs_tol=1e-3)
            and int(deq_nums[0]) == entry["actual_dequants"]
            and math.isclose(abs(deq_nums[1]), entry["dequant_cut_pct"], abs_tol=0.01)
            and math.isclose(_nums(row[4])[0], entry["peak_alloc_gib"], abs_tol=1e-3),
            "REPORT_T24L_PARITY",
            f"REPORT.md §3.1 24L table mismatch on {st_name}",
        )

    # Table 4 (§3.2: Qwen3-4B P3 GRPO, 2 rows)
    t_q3 = tables[4][1:]
    q3 = data["qwen3_4b_p3_grpo_h200"]["shapes"]
    require(len(t_q3) == 2, "REPORT_TQ3_COUNT", f"Expected 2 rows in §3.2 table, got {len(t_q3)}")
    for row, sname in zip(t_q3, ("qwen3_4b_grpo_g8_p512_l328", "qwen3_4b_grpo_g8_p1024_l512"), strict=True):
        s = q3[sname]
        nv_nums = _nums(row[6])
        leak_nums = _nums(row[7])
        logp_nums = _nums(row[8])
        require(
            math.isclose(_nums(row[1])[0], s["token_compression_x"], abs_tol=1e-3)
            and math.isclose(_nums(row[2])[0], s["flat_fwd_bwd_ms"], abs_tol=1e-3)
            and math.isclose(_nums(row[3])[0], s["tree_fwd_bwd_ms"], abs_tol=1e-3)
            and math.isclose(_nums(row[4])[0], s["speedup_x"], abs_tol=1e-3)
            and math.isclose(_nums(row[5])[0], -s["vram_saved_mib"], abs_tol=0.1)
            and math.isclose(nv_nums[0], round(s["nvml_flat"]["joules_per_step"], 2), abs_tol=0.01)
            and math.isclose(nv_nums[1], round(s["nvml_tree"]["joules_per_step"], 2), abs_tol=0.01)
            and math.isclose(leak_nums[0], s["sibling_c0_leak"], abs_tol=1e-6)
            and math.isclose(logp_nums[0], s["mean_abs_logp_diff_bf16"], abs_tol=1e-6)
            and math.isclose(logp_nums[1], s["max_abs_logp_diff_bf16"], abs_tol=1e-6),
            "REPORT_TQ3_PARITY",
            f"REPORT.md §3.2 Qwen3 table mismatch on {sname}",
        )

    # Table 5 (§4: 16/16 *-cpu16 tracks, 16 rows)
    t_c16 = tables[5][1:]
    c16_by_id = {r["row_id"]: r for r in data["p1_cpu16_all16_tracks"]["rows"]}
    require(len(t_c16) == 16, "REPORT_TC16_COUNT", f"Expected 16 rows in §4 table, got {len(t_c16)}")
    seen_ids: set[str] = set()
    for row in t_c16:
        rid = _strip_md(row[0]).rstrip("*")
        seen_ids.add(rid)
        r = c16_by_id[rid]
        p1t, r16 = r["pinned_1t"], r["rayon_16t"]
        ref_opt = _nums(row[2])
        require(
            _strip_md(row[1]) == r["track"]
            and math.isclose(ref_opt[0], p1t["ref_s"], abs_tol=1e-4)
            and math.isclose(ref_opt[1], p1t["opt_s"], abs_tol=1e-4)
            and math.isclose(_nums(row[3])[0], p1t["speedup_x"], abs_tol=1e-3)
            and math.isclose(_nums(row[4])[0], p1t["opt_mtok_per_s"], abs_tol=1e-3)
            and math.isclose(_nums(row[5])[0], r16["wall_s"], abs_tol=1e-4)
            and math.isclose(_nums(row[6])[0], r16["speedup_vs_1t_ref_x"], abs_tol=1e-3)
            and math.isclose(_nums(row[7])[0], r16["mtok_per_s"], abs_tol=1e-3)
            and p1t["content_sha256"][:12] in row[8],
            "REPORT_TC16_PARITY",
            f"REPORT.md §4 CPU16 table mismatch on {rid}",
        )
    require(seen_ids == set(c16_by_id.keys()), "REPORT_TC16_KEYS", "REPORT.md §4 row IDs mismatch results.json")

    # Required verbatim disclaimer, headline summaries, and Law-4 honest disclosures in REPORT.md
    req_report_needles = (
        DISCLAIMER,
        "$2.6463",
        "$0.5465",
        "$3.1928",
        "3.0563x",
        "1.1653x",
        "1.1664x",
        "11.930x",
        "bank.data[:8]",
        "mxfp8",
        "76.381432 s",
        "[first_ts, last_ts]",
        "signals <= 1.25%",
        "PINNED_CPU_LIMIT <= 1.05",
        "cpu_count=32",
        "sched_affinity=32",
        "datasets.map(num_proc=16)",
        "1.2252x",
        "< 1.50x",
        "5.6567x",
        "Arm A1",
        "Arm A3",
        "Arm A4",
        "--repeats 3",
        "add_special_tokens=False",
    )
    missing = [n for n in req_report_needles if n not in report_txt]
    require(not missing, "REPORT_DISCLOSURES_MISSING", f"REPORT.md missing required entries: {missing}")


def verify_bundle(raw_results_bytes: bytes, report_txt: str) -> dict[str, Any]:
    """Full fail-closed Round 03 bundle verification from raw bytes and report text."""
    data = parse_results_bytes(raw_results_bytes)
    _verify_honest_scope(data)
    d_e2e, halo_gates_ok = _verify_e2e_waterfall(data)
    gpu_tot, cpu_tot, grand_tot = _verify_budget(data)
    p13 = _verify_part1_and_part3(data)
    c16 = _verify_cpu16(data)

    e2e = data["e2e_inkling2_mini_nvfp4_waterfall"]
    ht8 = e2e["8192x1"]["nvfp4_full_stack"]["hook_telemetry"]
    all_four_live = bool(
        ht8["p2a_calls"] > 0
        and ht8["p2a_evict"] == 0
        and ht8["p2b_attnres_calls"] > 0
        and ht8["p2b_msggate_calls"] > 0
        and ht8["k1152_eager_warnings"] == 0
    )

    d8 = d_e2e["8192x1"]["nvfp4_full_stack"]
    d1 = d_e2e["1024x1"]["nvfp4_full_stack"]
    d16 = d_e2e["16384x1"]["nvfp4_full_stack"]
    d16_t0 = d_e2e["16384x1"]["nvfp4_full_stack_tier0"]
    sp1_bf_clamped = 1.0 if abs(d1["sp_bf"] - 1.0) < 0.01 else d1["sp_bf"]

    rederived = {
        "e2e_8192x1_nvfp4_full_tok_s": d8["tok_s"],
        "e2e_8192x1_speedup_vs_nvfp4_x": d8["sp_nv"],
        "e2e_8192x1_speedup_vs_bf16_x": d8["sp_bf"],
        "e2e_8192x1_vram_res_delta_vs_bf16_gib": d8["res_delta_bf"],
        "e2e_8192x1_joules_delta_vs_nvfp4_pct": d8["j_delta_nv"],
        "e2e_8192x1_joules_delta_vs_bf16_pct": d8["j_delta_bf"],
        "e2e_1024x1_speedup_vs_nvfp4_x": d1["sp_nv"],
        "e2e_1024x1_speedup_vs_bf16_x": d1["sp_bf"],
        "e2e_16384x1_bf16_res_gib": e2e["16384x1"]["bf16_stock_halo"]["peak_mem_reserved_gib"],
        "e2e_16384x1_nvfp4_full_tok_s": d16["tok_s"],
        "e2e_16384x1_nvfp4_full_speedup_vs_bf16_x": d16["sp_bf"],
        "e2e_16384x1_nvfp4_full_res_gib": e2e["16384x1"]["nvfp4_full_stack"]["peak_mem_reserved_gib"],
        "e2e_16384x1_nvfp4_full_vram_delta_vs_bf16_gib": d16["res_delta_bf"],
        "e2e_16384x1_tier0_speedup_vs_bf16_x": d16_t0["sp_bf"],
        "e2e_16384x1_tier0_res_gib": e2e["16384x1"]["nvfp4_full_stack_tier0"]["peak_mem_reserved_gib"],
        "e2e_16384x1_tier0_vram_delta_vs_bf16_gib": d16_t0["res_delta_bf"],
        "e2e_2pt_geomean_vs_nvfp4_x": round(math.sqrt(d8["sp_nv"] * d1["sp_nv"]), 4),
        "e2e_3pt_geomean_vs_bf16_raw_x": round((d1["sp_bf"] * d8["sp_bf"] * d16["sp_bf"]) ** (1.0 / 3.0), 4),
        "e2e_3pt_geomean_vs_bf16_clamped_x": round((sp1_bf_clamped * d8["sp_bf"] * d16["sp_bf"]) ** (1.0 / 3.0), 4),
        "all_four_hooks_fired_live": all_four_live,
        "k1152_single_dequant_speedup_x": p13["k1152_speedup_x"],
        "k1152_bit_exact_delta0": p13["k1152_bit_exact_delta0"],
        "k1152_eager_warnings_zero": p13["k1152_eager_warnings_zero"],
        "p2a_24l_real_steady_speedup_x": p13["l24_steady_speedup_x"],
        "p2a_24l_real_tier0_speedup_x": p13["l24_tier0_speedup_x"],
        "row0_gpu_r5_caught_all6": p13["r5_caught_all6"],
        "qwen3_4b_p3_p512_speedup_x": p13["q3_p512_speedup_x"],
        "qwen3_4b_p3_p1024_speedup_x": p13["q3_p1024_speedup_x"],
        "qwen3_4b_p3_sibling_leak_zero": p13["q3_sibling_leak_zero"],
        "cpu16_total_rows": c16["total_rows"],
        "cpu16_all16_bit_exact": c16["all16_bit_exact"],
        "cpu16_geomean_pinned_1t_all16_x": c16["g_1t_all"],
        "cpu16_geomean_pinned_1t_data_processing_x": c16["g_1t_dp"],
        "cpu16_geomean_rayon_16t_vs_1t_ref_x": c16["g_16t"],
        "gemma4_bos_contract_caught_live": c16["gemma4_caught"],
        "gpu_total_cost_usd": gpu_tot,
        "cpu16_total_cost_usd": cpu_tot,
        "total_modal_cost_usd": grand_tot,
        "within_gpu_3usd_cap": gpu_tot <= 3.0,
        "within_total_3_50usd_cap": grand_tot <= 3.5,
        "all_halo_parity_gates_pass": halo_gates_ok,
    }
    require(
        _strict_eq(rederived, data["derived_summary"]),
        "DERIVED_SUMMARY_PARITY",
        "Re-derived summary mismatch against results.json['derived_summary']",
    )

    hard_gates = (
        "all_four_hooks_fired_live",
        "k1152_bit_exact_delta0",
        "k1152_eager_warnings_zero",
        "row0_gpu_r5_caught_all6",
        "qwen3_4b_p3_sibling_leak_zero",
        "cpu16_all16_bit_exact",
        "gemma4_bos_contract_caught_live",
        "within_gpu_3usd_cap",
        "within_total_3_50usd_cap",
        "all_halo_parity_gates_pass",
    )
    failed = [g for g in hard_gates if rederived[g] is not True]
    require(not failed, "HARD_GATES_FAILED", f"Hard verification gates failed: {failed}")

    _verify_report_tables(report_txt, data)
    return {"status": "PASS", "schema": "wc-opti-round03-verify/v1", "derived_summary": rederived}


def verify() -> dict[str, Any]:
    return verify_bundle(RESULTS_PATH.read_bytes(), REPORT_PATH.read_text(encoding="utf-8"))


def run_r5_self_tests() -> dict[str, Any]:
    """Domain-valid R5 negative-control suite exercising every trust-path guard in memory."""
    tc = unittest.TestCase()
    raw_bytes = RESULTS_PATH.read_bytes()
    report_txt = REPORT_PATH.read_text(encoding="utf-8")
    base_data = parse_results_bytes(raw_bytes)

    pos = verify_bundle(raw_bytes, report_txt)
    tc.assertEqual(pos["status"], "PASS")

    def _expect_bytes(code: str, mut_bytes: bytes, rep: str = report_txt) -> None:
        with tc.assertRaisesRegex(ValueError, rf"^{re.escape(code)}:"):
            verify_bundle(mut_bytes, rep)

    def _expect_mut(code: str, mutator: Callable[[dict[str, Any]], None], rep: str = report_txt) -> None:
        cloned = copy.deepcopy(base_data)
        mutator(cloned)
        payload = json.dumps(cloned, allow_nan=False).encode("utf-8")
        _expect_bytes(code, payload, rep)

    controls: list[str] = []

    def _reg(name: str, fn: Callable[[], None]) -> None:
        fn()
        controls.append(name)

    # 1. Raw JSON parsing & strict-type controls
    _reg("r5_crlf_results", lambda: _expect_bytes("CRLF_DETECTED", raw_bytes.replace(b"\n", b"\r\n", 1)))
    _reg("r5_dup_json_key", lambda: _expect_bytes("DUP_JSON_KEY", b'{"a": 1, "a": 2}'))
    _reg("r5_non_finite_float", lambda: _expect_bytes("NON_FINITE_FLOAT", b'{"x": 1e999}'))
    _reg("r5_underflow_float", lambda: _expect_bytes("UNDERFLOW_FLOAT", b'{"x": 1e-999}'))
    _reg("r5_json_nan_const", lambda: _expect_bytes("INVALID_JSON_CONST", b'{"x": NaN}'))
    _reg("r5_top_level_list", lambda: _expect_bytes("TOP_TYPE", b"[1, 2, 3]"))

    # 2. Schema, disclaimer, hardware & honest-scope controls
    _reg("r5_schema_mismatch", lambda: _expect_mut("SCHEMA_MISMATCH", lambda d: d.__setitem__("schema", "bad/v0")))
    _reg("r5_disclaimer_mismatch", lambda: _expect_mut("DISCLAIMER_MISMATCH", lambda d: d.__setitem__("energy_disclaimer", "ok")))
    _reg("r5_novelty_tier", lambda: _expect_mut("NOVELTY_TIER", lambda d: d["honest_scope"].__setitem__("novelty_tier", "N1")))
    _reg("r5_local_gpu_flag", lambda: _expect_mut("LOCAL_GPU_FLAG", lambda d: d["honest_scope"].__setitem__("local_gpu_used", True)))
    _reg("r5_unmeasured_gate_flags", lambda: _expect_mut("UNMEASURED_GATE_FLAGS", lambda d: d["honest_scope"].__setitem__("signals_measured", True)))
    _reg("r5_honest_scope_disclosure", lambda: _expect_mut("HONEST_SCOPE_DISCLOSURE", lambda d: d["honest_scope"].__setitem__("nvml_window_disclosure", "short")))
    _reg("r5_deferred_arms", lambda: _expect_mut("DEFERRED_ARMS_DISCLOSURE", lambda d: d["honest_scope"].__setitem__("deferred_preregistration_arms", ["Arm A1"])))
    _reg("r5_cpu16_hw_meta", lambda: _expect_mut("CPU16_HW_METADATA", lambda d: d["hardware"]["cpu16"].__setitem__("cpu_count", 16)))

    # 3. E2E raw re-derivation controls
    _reg("r5_e2e_stage_set", lambda: _expect_mut("E2E_STAGE_SET", lambda d: d["e2e_inkling2_mini_nvfp4_waterfall"]["1024x1"].pop("nvfp4_baseline")))
    _reg("r5_e2e_returncode", lambda: _expect_mut("E2E_RETURNCODE", lambda d: d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_full_stack"].__setitem__("returncode", 1)))
    _reg("r5_e2e_num_steps", lambda: _expect_mut("E2E_NUM_STEPS", lambda d: d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_full_stack"]["raw_step_times_s"].pop()))
    _reg("r5_e2e_steady_window", lambda: _expect_mut("E2E_STEADY_WINDOW", lambda d: d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_full_stack"].__setitem__("steady_n", 19)))
    _reg("r5_e2e_tok_s", lambda: _expect_mut("E2E_TOK_S", lambda d: d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_full_stack"].__setitem__("tokens_per_second_per_gpu", 3999.99)))
    _reg("r5_e2e_step_stats", lambda: _expect_mut("E2E_STEP_STATS", lambda d: d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_full_stack"].__setitem__("mean_step_ms", 2500.0)))
    _reg("r5_e2e_speedup_bf16", lambda: _expect_mut("E2E_SPEEDUP_BF16", lambda d: d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_full_stack"].__setitem__("speedup_vs_bf16_stock_halo", 1.5000)))
    _reg("r5_e2e_vram_delta", lambda: _expect_mut("E2E_VRAM_DELTA", lambda d: d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_full_stack"].__setitem__("vram_reserved_delta_vs_bf16_gib", -40.0)))
    _reg("r5_e2e_loss_deriv", lambda: _expect_mut("E2E_LOSS_DERIVATION", lambda d: d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_full_stack"].__setitem__("mean_loss_2_25", 0.999)))
    _reg("r5_e2e_nvml_valid", lambda: _expect_mut("E2E_NVML_VALID", lambda d: d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_full_stack"]["nvml"].__setitem__("sample_count", 2)))
    _reg("r5_e2e_nvml_math", lambda: _expect_mut("E2E_NVML_MATH", lambda d: d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_full_stack"]["nvml"].__setitem__("energy_wh_run", 99.0)))
    _reg("r5_e2e_vs_nvfp4", lambda: _expect_mut("E2E_VS_NVFP4_DERIVATION", lambda d: d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_full_stack"].__setitem__("speedup_vs_nvfp4_baseline", 3.0)))

    def _corrupt_p2a_loss_identity(d: dict[str, Any]) -> None:
        st = d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_glu_head_p2a"]
        st["raw_losses"][5] = round(st["raw_losses"][5] + 0.0001, 6)
        st["mean_loss_2_25"] = round(statistics.mean(st["raw_losses"][1:]), 6)
        bf = d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["bf16_stock_halo"]["raw_losses"]
        nv = d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_baseline"]["raw_losses"]
        st["max_abs_loss_diff_vs_bf16"] = round(max(abs(a - b) for a, b in zip(st["raw_losses"], bf)), 6)
        st["max_abs_loss_diff_vs_nvfp4"] = round(max(abs(a - b) for a, b in zip(st["raw_losses"], nv)), 6)
        st["mean_loss_rel_diff_vs_bf16_pct"] = round(abs(st["mean_loss_2_25"] - statistics.mean(bf[1:])) / abs(statistics.mean(bf[1:])) * 100.0, 4)
        st["mean_loss_rel_diff_vs_nvfp4_pct"] = round(abs(st["mean_loss_2_25"] - statistics.mean(nv[1:])) / abs(statistics.mean(nv[1:])) * 100.0, 4)

    _reg("r5_e2e_p2a_loss_identity", lambda: _expect_mut("E2E_P2A_LOSS_IDENTITY", _corrupt_p2a_loss_identity))

    # 4. Budget ledger controls
    _reg("r5_budget_local_gpu", lambda: _expect_mut("BUDGET_LOCAL_GPU", lambda d: d["budget_and_cost"].__setitem__("local_gpu_used", True)))
    _reg("r5_budget_empty_runs", lambda: _expect_mut("BUDGET_EMPTY_RUNS", lambda d: d["budget_and_cost"].__setitem__("gpu_runs", [])))
    _reg("r5_budget_ledger_sum", lambda: _expect_mut("BUDGET_LEDGER", lambda d: d["budget_and_cost"].__setitem__("total_modal_cost_usd", 1.0)))

    # 5. Part 1 & Part 3 raw re-derivation controls
    _reg("r5_row0_count", lambda: _expect_mut("ROW0_AUDIT_COUNT", lambda d: d["nvfp4_audit_and_k128_h200"]["row0_audits"].pop("layer6_down_k1152")))
    _reg("r5_row0_audit_fail", lambda: _expect_mut("ROW0_AUDIT", lambda d: d["nvfp4_audit_and_k128_h200"]["row0_audits"]["layer0_down_k1152"].__setitem__("boundary_tile_max_abs", 0.01)))
    _reg("r5_gpu_faults_count", lambda: _expect_mut("R5_GPU_FAULTS", lambda d: d["nvfp4_audit_and_k128_h200"]["r5_fault_injection_gpu"].__setitem__("caught_count", 5)))
    _reg("r5_k1152_tautology", lambda: _expect_mut("K1152_DERIVATION", lambda d: d["nvfp4_audit_and_k128_h200"]["k1152_single_dequant"].__setitem__("speedup_x", 15.0)))
    _reg("r5_l24_tautology", lambda: _expect_mut("L24_DERIVATION", lambda d: d["nvfp4_audit_and_k128_h200"]["full_24l_real_nvfp4_lifecycle"]["p2a_kirchhoff_24g_k128_steady"].__setitem__("speedup_vs_stock_x", 60.0)))
    _reg("r5_l24_tier0_bytes", lambda: _expect_mut("L24_KIRCHHOFF_TIER0", lambda d: d["nvfp4_audit_and_k128_h200"]["full_24l_real_nvfp4_lifecycle"]["p2a_tier0_0b_crosslayer_k128"].__setitem__("max_inter_layer_tier0_bytes", 1024)))
    _reg("r5_qwen3_tautology", lambda: _expect_mut("QWEN3_P3_DERIVATION", lambda d: d["qwen3_4b_p3_grpo_h200"]["shapes"]["qwen3_4b_grpo_g8_p1024_l512"].__setitem__("speedup_x", 2.0)))
    _reg("r5_qwen3_nvml", lambda: _expect_mut("QWEN3_P3_NVML", lambda d: d["qwen3_4b_p3_grpo_h200"]["shapes"]["qwen3_4b_grpo_g8_p1024_l512"]["nvml_tree"].__setitem__("energy_wh_run", 9.99)))

    # 6. CPU16 per-row & summary geomean controls
    _reg("r5_cpu16_row_count", lambda: _expect_mut("CPU16_ROW_COUNT", lambda d: d["p1_cpu16_all16_tracks"]["rows"].pop()))
    _reg("r5_cpu16_row_deriv", lambda: _expect_mut("CPU16_ROW_DERIVATION", lambda d: d["p1_cpu16_all16_tracks"]["rows"][0]["pinned_1t"].__setitem__("speedup_x", 1.999)))

    def _corrupt_cpu16_raw_geo(d: dict[str, Any]) -> None:
        for r in d["p1_cpu16_all16_tracks"]["rows"]:
            p1t = r["pinned_1t"]
            p1t["speedup_x"] = round(p1t["ref_s"] / p1t["opt_s"] + 0.0015, 3)

    _reg("r5_cpu16_raw_geo", lambda: _expect_mut("CPU16_RAW_GEOMEAN", _corrupt_cpu16_raw_geo))
    _reg("r5_cpu16_summary", lambda: _expect_mut("CPU16_SUMMARY_PARITY", lambda d: d["p1_cpu16_all16_tracks"]["summary"].__setitem__("geomean_pinned_1t_tokenization_x", 1.5)))
    _reg("r5_gemma4_bos", lambda: _expect_mut("GEMMA4_BOS_CONTRACT", lambda d: d["p1_cpu16_all16_tracks"]["gemma4_bos_contract"].__setitem__("bos_token_id", 1)))

    # 7. Derived summary (_strict_eq type, dict-key, float) & hard-gates controls
    _reg("r5_summary_bool_as_int", lambda: _expect_mut("DERIVED_SUMMARY_PARITY", lambda d: d["derived_summary"].__setitem__("all_four_hooks_fired_live", 1)))
    _reg("r5_summary_extra_key", lambda: _expect_mut("DERIVED_SUMMARY_PARITY", lambda d: d["derived_summary"].__setitem__("extra_key", True)))
    _reg("r5_summary_float_drift", lambda: _expect_mut("DERIVED_SUMMARY_PARITY", lambda d: d["derived_summary"].__setitem__("e2e_2pt_geomean_vs_nvfp4_x", 3.5)))

    def _fail_hard_gate(d: dict[str, Any]) -> None:
        d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_full_stack"]["hook_telemetry"]["p2a_evict"] = 1
        d["derived_summary"]["all_four_hooks_fired_live"] = False

    def _fail_halo_parity(d: dict[str, Any]) -> None:
        d["e2e_inkling2_mini_nvfp4_waterfall"]["8192x1"]["nvfp4_full_stack"]["batch_digests_exact_match"] = False
        d["derived_summary"]["all_halo_parity_gates_pass"] = False

    _reg("r5_hard_gate_fail", lambda: _expect_mut("HARD_GATES_FAILED", _fail_hard_gate))
    _reg("r5_halo_parity_fail", lambda: _expect_mut("HARD_GATES_FAILED", _fail_halo_parity))

    # 8. Programmatic REPORT.md table parity & disclosure controls
    _reg("r5_report_crlf", lambda: _expect_bytes("REPORT_CRLF", raw_bytes, report_txt.replace("\n", "\r\n", 1)))
    _reg("r5_report_table_count", lambda: _expect_bytes("REPORT_TABLE_COUNT", raw_bytes, report_txt.split("## 4.")[0]))
    _reg("r5_report_t8k_count", lambda: _expect_bytes("REPORT_T8K_COUNT", raw_bytes, "\n".join(l for l in report_txt.splitlines() if "nvfp4_glu_head_p2a" not in l)))
    _reg("r5_report_t8k_cell", lambda: _expect_bytes("REPORT_T8K_PARITY", raw_bytes, report_txt.replace("3,443.67", "3,555.00", 1)))
    _reg("r5_report_t22_count", lambda: _expect_bytes("REPORT_T22_COUNT", raw_bytes, "\n".join(l for l in report_txt.splitlines() if "nvfp4_full_stack_tier0" not in l)))
    _reg("r5_report_t22_cell", lambda: _expect_bytes("REPORT_T22_PARITY", raw_bytes, report_txt.replace("3,287.45", "3,999.00", 1)))
    _reg("r5_report_t24l_count", lambda: _expect_bytes("REPORT_T24L_COUNT", raw_bytes, "\n".join(l for l in report_txt.splitlines() if "| `uncached_k128_only`" not in l)))
    _reg("r5_report_t24l_cell", lambda: _expect_bytes("REPORT_T24L_PARITY", raw_bytes, report_txt.replace("57.222x", "99.999x", 1)))
    _reg("r5_report_tq3_count", lambda: _expect_bytes("REPORT_TQ3_COUNT", raw_bytes, "\n".join(l for l in report_txt.splitlines() if "G=8, P=1024, L=512" not in l)))
    _reg("r5_report_tq3_cell", lambda: _expect_bytes("REPORT_TQ3_PARITY", raw_bytes, report_txt.replace("1.560x", "2.560x", 1)))
    _reg("r5_report_tc16_count", lambda: _expect_bytes("REPORT_TC16_COUNT", raw_bytes, "\n".join(l for l in report_txt.splitlines() if "| `muse-spark-open-data-processing-cpu16`" not in l)))
    _reg("r5_report_tc16_cell", lambda: _expect_bytes("REPORT_TC16_PARITY", raw_bytes, report_txt.replace("1.359x", "1.999x", 1)))
    glim_row = next(l for l in report_txt.splitlines() if "| `muse-glimmer-30b-data-processing-cpu16`" in l)
    spark_row = next(l for l in report_txt.splitlines() if "| `muse-spark-open-data-processing-cpu16`" in l)
    _reg("r5_report_tc16_dup_id", lambda: _expect_bytes("REPORT_TC16_KEYS", raw_bytes, report_txt.replace(spark_row, glim_row, 1)))
    _reg("r5_report_disclosure", lambda: _expect_bytes("REPORT_DISCLOSURES_MISSING", raw_bytes, report_txt.replace("76.381432 s", "0.0 s")))

    return {
        "status": "PASS",
        "schema": "wc-opti-round03-verify-r5-selftest/v1",
        "r5_controls_passed": len(controls),
        "r5_controls_total": len(controls),
        "controls": controls,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Round 03 deterministic verifier & R5 self-test suite.")
    parser.add_argument("--test", action="store_true", help="Run in-memory R5 negative-control self-tests.")
    args = parser.parse_args(argv)
    out = run_r5_self_tests() if args.test else verify()
    print(json.dumps(out, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
