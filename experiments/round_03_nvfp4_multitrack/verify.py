# SPDX-License-Identifier: Apache-2.0
"""Deterministic 3x -I -B verifier for Round 03 live Modal 1x H200 NVFP4 waterfall & 16-track CPU16 sweep."""
from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RESULTS_PATH = HERE / "results.json"
REPORT_PATH = HERE / "REPORT.md"
DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _parse_float_finite(raw: str) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float in JSON: {raw!r}")
    if val == 0.0 and any(ch in raw for ch in "123456789"):
        raise ValueError(f"Underflowed float in JSON: {raw!r}")
    return val


def _strict_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_eq(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)
    return a == b


def verify() -> dict[str, Any]:
    raw_bytes = RESULTS_PATH.read_bytes()
    if b"\r" in raw_bytes:
        raise ValueError("CRLF detected in results.json")
    data = json.loads(
        raw_bytes.decode("utf-8"),
        object_pairs_hook=_reject_dup_keys,
        parse_float=_parse_float_finite,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant: {c}")),
    )
    if data.get("schema") != "wc-opti-round03-nvfp4-multitrack-results/v1":
        raise ValueError("Unexpected schema ID")
    if data.get("energy_disclaimer") != DISCLAIMER:
        raise ValueError("Energy disclaimer mismatch in results.json")
    if data.get("honest_scope", {}).get("novelty_tier") != "N0":
        raise ValueError("Missing or unexpected honest_scope.novelty_tier")

    # 1. Re-derive and verify E2E Inkling-2-Mini NVFP4 waterfall across 8192x1, 1024x1, 16384x1
    e2e = data["e2e_inkling2_mini_nvfp4_waterfall"]
    halo_gates_ok = True
    for pt in ("8192x1", "1024x1", "16384x1"):
        pt_map = e2e[pt]
        b_bf = pt_map["bf16_stock_halo"]
        b_nv = pt_map.get("nvfp4_baseline")
        bf_tok = b_bf["tokens_per_second_per_gpu"]
        bf_s1, bf_m = b_bf["raw_losses"][0], statistics.mean(b_bf["raw_losses"][1:])
        for st_name, st in pt_map.items():
            if type(st["returncode"]) is not int or st["returncode"] != 0:
                raise ValueError(f"Non-zero returncode for {pt}/{st_name}")
            raw_t = st["raw_step_times_s"]
            steady = raw_t[5:] if len(raw_t) > 5 else raw_t
            if type(st["steady_n"]) is not int or len(steady) != st["steady_n"]:
                raise ValueError(f"steady_n mismatch for {pt}/{st_name}")
            if not math.isclose(round(statistics.median(steady) * 1000.0, 2), st["median_step_ms"], abs_tol=0.02):
                raise ValueError(f"median_step_ms mismatch for {pt}/{st_name}")
            if not math.isclose(round(st["tokens_per_second_per_gpu"] / bf_tok, 4), st["speedup_vs_bf16_stock_halo"], abs_tol=2e-4):
                raise ValueError(f"speedup_vs_bf16 mismatch for {pt}/{st_name}")
            d1_bf = abs(st["raw_losses"][0] - bf_s1) / abs(bf_s1) * 100.0
            dm_bf = abs(statistics.mean(st["raw_losses"][1:]) - bf_m) / abs(bf_m) * 100.0
            if not math.isclose(round(d1_bf, 4), st["step1_loss_rel_diff_vs_bf16_pct"], abs_tol=2e-4):
                raise ValueError(f"step1_loss_rel_diff_vs_bf16 mismatch for {pt}/{st_name}")
            if not math.isclose(round(dm_bf, 4), st["mean_loss_rel_diff_vs_bf16_pct"], abs_tol=2e-4):
                raise ValueError(f"mean_loss_rel_diff_vs_bf16 mismatch for {pt}/{st_name}")
            nv = st["nvml"]
            for req_nv in ("nvml_avg_power_w", "energy_j_per_tok", "energy_tok_per_j", "energy_wh_run"):
                if req_nv not in nv or not isinstance(nv[req_nv], (int, float)) or isinstance(nv[req_nv], bool):
                    raise ValueError(f"Missing NVML field {req_nv} for {pt}/{st_name}")
            if nv["backend"] != "pynvml" or nv["sample_count"] < 10 or nv["nvml_avg_power_w"] <= 0.0:
                raise ValueError(f"Invalid NVML telemetry for {pt}/{st_name}")
            if not (d1_bf <= 1.0 and dm_bf <= 0.5 and st["batch_digests_exact_match"] is True and st["data_verification"] == "exact match"):
                halo_gates_ok = False
            if b_nv is not None:
                nv_tok = b_nv["tokens_per_second_per_gpu"]
                if not math.isclose(round(st["tokens_per_second_per_gpu"] / nv_tok, 4), st["speedup_vs_nvfp4_baseline"], abs_tol=2e-4):
                    raise ValueError(f"speedup_vs_nvfp4 mismatch for {pt}/{st_name}")

    # 2. Verify live hook firing & zero-drift P2a/K128 invariants
    st8 = e2e["8192x1"]["nvfp4_full_stack"]
    st1 = e2e["1024x1"]["nvfp4_full_stack"]
    st16 = e2e["16384x1"]["nvfp4_full_stack"]
    st16_t0 = e2e["16384x1"]["nvfp4_full_stack_tier0"]
    ht8 = st8["hook_telemetry"]
    all_four_live = bool(
        ht8["p2a_calls"] > 0 and ht8["p2a_evict"] == 0 and ht8["p2b_attnres_calls"] > 0
        and ht8["p2b_msggate_calls"] > 0 and ht8["k1152_eager_warnings"] == 0
    )

    # 3. Re-derive budget & cost ledger
    bud = data["budget_and_cost"]
    if bud["local_gpu_used"] is not False:
        raise ValueError("local_gpu_used must be False")
    gpu_tot = round(sum(float(r["est_cost_usd"]) for r in bud["gpu_runs"]), 4)
    cpu_tot = round(sum(float(r["est_cost_usd"]) for r in bud["cpu16_runs"]), 4)
    grand_tot = round(gpu_tot + cpu_tot, 4)
    if not (math.isclose(gpu_tot, bud["gpu_total_cost_usd"], abs_tol=1e-6) and math.isclose(cpu_tot, bud["cpu16_total_cost_usd"], abs_tol=1e-6) and math.isclose(grand_tot, bud["total_modal_cost_usd"], abs_tol=1e-6)):
        raise ValueError("Budget cost ledger sum mismatch")

    # 4. Verify Part 1 (row-0 audit, K128, 24L real NVFP4), Part 3 (Qwen3-4B P3), and Arm C (16/16 CPU16)
    p1_aud = data["nvfp4_audit_and_k128_h200"]
    for aname, ares in p1_aud["row0_audits"].items():
        if not (ares["passed"] is True and ares["full_128e_bit_exact_vs_stock_halo"] is True and ares["row0_ref_max_abs"] == 0.0 and ares["boundary_tile_max_abs"] == 0.0):
            raise ValueError(f"Row-0 audit failed for {aname}")
    k1 = p1_aud["k1152_single_dequant"]
    l24 = p1_aud["full_24l_real_nvfp4_lifecycle"]
    q3 = data["qwen3_4b_p3_grpo_h200"]["shapes"]
    c16 = data["p1_cpu16_all16_tracks"]
    c16_rows = c16["rows"]
    if len(c16_rows) != 16:
        raise ValueError(f"Expected 16 *-cpu16 rows, got {len(c16_rows)}")
    c16_1t_geo = round(math.exp(statistics.fmean(math.log(r["pinned_1t"]["speedup_x"]) for r in c16_rows)), 4)
    c16_dp_geo = round(math.exp(statistics.fmean(math.log(r["pinned_1t"]["speedup_x"]) for r in c16_rows if r["mode"] == "data-processing")), 4)
    c16_ray_geo = round(math.exp(statistics.fmean(math.log(r["rayon_16t"]["speedup_vs_1t_ref_x"]) for r in c16_rows)), 4)
    c16_exact = all(r["pinned_1t"]["digest_bit_exact"] is True and r["pinned_1t"]["batch_digests_exact"] is True and r["rayon_16t"]["parity_bit_exact"] is True for r in c16_rows)

    sp8_nv, sp1_nv = st8["speedup_vs_nvfp4_baseline"], st1["speedup_vs_nvfp4_baseline"]
    sp8_bf, sp1_bf, sp16_bf = st8["speedup_vs_bf16_stock_halo"], st1["speedup_vs_bf16_stock_halo"], st16["speedup_vs_bf16_stock_halo"]
    sp1_bf_clamped = 1.0 if abs(sp1_bf - 1.0) < 0.01 else sp1_bf

    rederived = {
        "e2e_8192x1_nvfp4_full_tok_s": st8["tokens_per_second_per_gpu"],
        "e2e_8192x1_speedup_vs_nvfp4_x": sp8_nv,
        "e2e_8192x1_speedup_vs_bf16_x": sp8_bf,
        "e2e_8192x1_vram_res_delta_vs_bf16_gib": st8["vram_reserved_delta_vs_bf16_gib"],
        "e2e_8192x1_joules_delta_vs_nvfp4_pct": st8["joules_delta_vs_nvfp4_pct"],
        "e2e_8192x1_joules_delta_vs_bf16_pct": st8["nvml"]["joules_delta_vs_bf16_pct"],
        "e2e_1024x1_speedup_vs_nvfp4_x": sp1_nv,
        "e2e_1024x1_speedup_vs_bf16_x": sp1_bf,
        "e2e_16384x1_bf16_res_gib": e2e["16384x1"]["bf16_stock_halo"]["peak_mem_reserved_gib"],
        "e2e_16384x1_nvfp4_full_tok_s": st16["tokens_per_second_per_gpu"],
        "e2e_16384x1_nvfp4_full_speedup_vs_bf16_x": sp16_bf,
        "e2e_16384x1_nvfp4_full_res_gib": st16["peak_mem_reserved_gib"],
        "e2e_16384x1_nvfp4_full_vram_delta_vs_bf16_gib": st16["vram_reserved_delta_vs_bf16_gib"],
        "e2e_16384x1_tier0_speedup_vs_bf16_x": st16_t0["speedup_vs_bf16_stock_halo"],
        "e2e_16384x1_tier0_res_gib": st16_t0["peak_mem_reserved_gib"],
        "e2e_16384x1_tier0_vram_delta_vs_bf16_gib": st16_t0["vram_reserved_delta_vs_bf16_gib"],
        "e2e_2pt_geomean_vs_nvfp4_x": round(math.sqrt(sp8_nv * sp1_nv), 4),
        "e2e_3pt_geomean_vs_bf16_raw_x": round((sp1_bf * sp8_bf * sp16_bf) ** (1.0 / 3.0), 4),
        "e2e_3pt_geomean_vs_bf16_clamped_x": round((sp1_bf_clamped * sp8_bf * sp16_bf) ** (1.0 / 3.0), 4),
        "all_four_hooks_fired_live": all_four_live,
        "k1152_single_dequant_speedup_x": k1["speedup_x"],
        "k1152_bit_exact_delta0": bool(k1["bit_exact_delta0"]),
        "k1152_eager_warnings_zero": k1["k128_eager_warnings"] == 0,
        "p2a_24l_real_steady_speedup_x": l24["p2a_kirchhoff_24g_k128_steady"]["speedup_vs_stock_x"],
        "p2a_24l_real_tier0_speedup_x": l24["p2a_tier0_0b_crosslayer_k128"]["speedup_vs_stock_x"],
        "row0_gpu_r5_caught_all6": p1_aud["r5_fault_injection_gpu"]["caught_count"] == 6,
        "qwen3_4b_p3_p512_speedup_x": q3["qwen3_4b_grpo_g8_p512_l328"]["speedup_x"],
        "qwen3_4b_p3_p1024_speedup_x": q3["qwen3_4b_grpo_g8_p1024_l512"]["speedup_x"],
        "qwen3_4b_p3_sibling_leak_zero": bool(
            q3["qwen3_4b_grpo_g8_p512_l328"]["sibling_c0_leak"] == 0.0
            and q3["qwen3_4b_grpo_g8_p1024_l512"]["sibling_c0_leak"] == 0.0
        ),
        "cpu16_total_rows": len(c16_rows),
        "cpu16_all16_bit_exact": c16_exact,
        "cpu16_geomean_pinned_1t_all16_x": c16_1t_geo,
        "cpu16_geomean_pinned_1t_data_processing_x": c16_dp_geo,
        "cpu16_geomean_rayon_16t_vs_1t_ref_x": c16_ray_geo,
        "gemma4_bos_contract_caught_live": bool(c16["gemma4_bos_contract"]["raw_add_special_tokens_caught_missing_bos"]),
        "gpu_total_cost_usd": gpu_tot,
        "cpu16_total_cost_usd": cpu_tot,
        "total_modal_cost_usd": grand_tot,
        "within_gpu_3usd_cap": gpu_tot <= 3.0,
        "within_total_3_50usd_cap": grand_tot <= 3.5,
        "all_halo_parity_gates_pass": halo_gates_ok,
    }
    if not _strict_eq(rederived, data["derived_summary"]):
        raise ValueError("Rederived summary mismatch against results.json['derived_summary']")

    hard_gates = (
        "all_four_hooks_fired_live", "k1152_bit_exact_delta0", "k1152_eager_warnings_zero",
        "row0_gpu_r5_caught_all6", "qwen3_4b_p3_sibling_leak_zero", "cpu16_all16_bit_exact",
        "gemma4_bos_contract_caught_live", "within_gpu_3usd_cap", "within_total_3_50usd_cap",
        "all_halo_parity_gates_pass",
    )
    failed = [g for g in hard_gates if rederived[g] is not True]
    if failed:
        raise ValueError(f"Hard verification gates failed: {failed}")

    report_txt = REPORT_PATH.read_text(encoding="utf-8")
    for needle in (
        DISCLAIMER, "3,443.67", "2.4836x", "1.2637x", "-32.074", "3.0563x",
        "3,287.45", "1.2558x", "-57.722", "46.297", "-79.695", "1.1664x",
        "11.930x", "57.222x", "1.560x", "1.2252x", "5.6567x", "$3.1928", "$2.6463",
    ):
        if needle not in report_txt:
            raise ValueError(f"REPORT.md missing required verified figure/disclaimer: {needle!r}")

    return {"status": "PASS", "schema": "wc-opti-round03-verify/v1", "derived_summary": rederived}


def main() -> int:
    print(json.dumps(verify(), indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
