# SPDX-License-Identifier: Apache-2.0
"""Deterministic 3x -I -B verifier for Round 02 live Modal H200 Day-2 waterfall."""
from __future__ import annotations

import json
import math
import statistics
import sys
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
    return val


def _strict_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_strict_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9)
    return a == b


def verify() -> dict[str, Any]:
    data = json.loads(
        RESULTS_PATH.read_text(encoding="utf-8"),
        object_pairs_hook=_reject_dup_keys,
        parse_float=_parse_float_finite,
        parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Invalid constant: {c}")),
    )
    if data.get("schema") != "wc-opti-round02-modal-h200-results/v1":
        raise ValueError("Unexpected schema ID")
    if data.get("energy_disclaimer") != DISCLAIMER:
        raise ValueError("Energy disclaimer mismatch in results.json")

    e2e = data["e2e_inkling2_mini"]
    halo_gates_ok = True
    for pt in ("8192x1", "1024x1"):
        base = e2e[pt]["baseline_warm"]
        base_tok = base["tokens_per_second_per_gpu"]
        base_losses = base["raw_losses"]
        base_s1 = base_losses[0]
        base_m = statistics.mean(base_losses[1:])
        for st_name, st in e2e[pt].items():
            if st["returncode"] != 0:
                raise ValueError(f"Non-zero returncode for {pt}/{st_name}")
            raw_t = st["raw_step_times_s"]
            steady = raw_t[5:] if len(raw_t) > 5 else raw_t
            if len(steady) != st["steady_n"]:
                raise ValueError(f"steady_n mismatch for {pt}/{st_name}")
            if not math.isclose(round(statistics.median(steady) * 1000.0, 2), st["median_step_ms"], abs_tol=0.02):
                raise ValueError(f"median_step_ms mismatch for {pt}/{st_name}")
            if not math.isclose(round(st["tokens_per_second_per_gpu"] / base_tok, 4), st["speedup_vs_baseline"], abs_tol=1e-4):
                raise ValueError(f"speedup mismatch for {pt}/{st_name}")
            d1 = abs(st["raw_losses"][0] - base_s1) / abs(base_s1) * 100.0
            dm = abs(statistics.mean(st["raw_losses"][1:]) - base_m) / abs(base_m) * 100.0
            if not math.isclose(round(d1, 4), st["step1_loss_rel_diff_pct"], abs_tol=2e-4):
                raise ValueError(f"step1_loss_rel_diff_pct mismatch for {pt}/{st_name}")
            if not math.isclose(round(dm, 4), st["mean_loss_rel_diff_pct"], abs_tol=2e-4):
                raise ValueError(f"mean_loss_rel_diff_pct mismatch for {pt}/{st_name}")
            if not (d1 <= 1.0 and dm <= 0.5 and st["batch_digests_exact_match"] is True and st["data_verification"] == "exact match"):
                halo_gates_ok = False

    sp_8k = e2e["8192x1"]["day2_stacked"]["speedup_vs_baseline"]
    sp_1k = e2e["1024x1"]["day2_stacked"]["speedup_vs_baseline"]
    sp_1k_clamped = 1.0 if abs(sp_1k - 1.0) < 0.01 else sp_1k
    bud = data["budget_and_cost"]
    tot_cost = round(bud["cpu16_est_cost_usd"] + bud["h200_run1_est_cost_usd"], 4)
    if bud["local_gpu_used"] is not False or bud["gpu_invocations"] > bud["gpu_invocations_cap"]:
        raise ValueError("Budget/local-GPU guardrail violated")

    kw = data["kernel_waterfall_h200"]
    p2a_24 = kw["p2a_frozen_bank_v2"]["full_24l_inkling2_mini_kirchhoff"]
    p2b_ar = kw["p2b_tiled_attnres"]["attnres"]
    p2b_mg = kw["p2b_tiled_attnres"]["msggate"]
    p3 = kw["p3_grpo_tree_plan"]
    p1 = data["p1_cpu16_arrow_tok_pack"]

    rederived = {
        "e2e_8192x1_day2_tok_s": e2e["8192x1"]["day2_stacked"]["tokens_per_second_per_gpu"],
        "e2e_8192x1_day2_speedup_x": sp_8k,
        "e2e_8192x1_day2_vram_alloc_delta_gib": e2e["8192x1"]["day2_stacked"]["vram_alloc_delta_gib"],
        "e2e_8192x1_day2_vram_res_delta_gib": e2e["8192x1"]["day2_stacked"]["vram_reserved_delta_gib"],
        "e2e_8192x1_day2_joules_delta_pct": e2e["8192x1"]["day2_stacked"]["nvml"]["joules_delta_pct"],
        "e2e_1024x1_day2_tok_s": e2e["1024x1"]["day2_stacked"]["tokens_per_second_per_gpu"],
        "e2e_1024x1_day2_speedup_x": sp_1k,
        "e2e_1024x1_day2_vram_res_delta_gib": e2e["1024x1"]["day2_stacked"]["vram_reserved_delta_gib"],
        "e2e_2pt_geomean_raw_x": round(math.sqrt(sp_8k * sp_1k), 4),
        "e2e_2pt_geomean_halo_clamped_x": round(math.sqrt(sp_8k * sp_1k_clamped), 4),
        "p1_pinned_1t_speedup_x": p1["pinned_1t"]["speedup_x"],
        "p1_rayon_16t_rows_per_s": p1["rayon_16t_single_proc"]["rows_per_s"],
        "p1_digest_bit_exact": bool(p1["pinned_1t"]["digest_bit_exact"] and p1["mp_16_workers_pinned_1t"]["digest_bit_exact"]),
        "p2a_24l_step1_speedup_x": p2a_24["day2_v2_24g_step1"]["speedup_vs_uncached"],
        "p2a_24l_steady_speedup_x": p2a_24["day2_v2_24g_steady_step2"]["speedup_vs_uncached"],
        "p2a_24l_16g_vs_day1_lru_x": round(p2a_24["day1_lru_16g"]["dequant_ms"] / p2a_24["day2_v2_16g"]["dequant_ms"], 3),
        "p2a_delta_zero_exact": bool(p2a_24["delta_exact_parity"]),
        "p2b_block_ar_8192_speedup_x": p2b_ar["block_ar_8192_lora"]["speedup_x"],
        "p2b_msg_ar_8192_speedup_x": p2b_ar["msg_ar_8192_lora"]["speedup_x"],
        "p2b_msg_ar_12800_speedup_x": p2b_ar["msg_ar_12800_lora"]["speedup_x"],
        "p2b_msggate_8192_speedup_x": p2b_mg["N8192_H2304"]["speedup_x"],
        "p3_speedup_vs_naive_full_x": p3["speedup_vs_naive_full_x"],
        "p3_speedup_vs_naive_leaf_x": p3["speedup_vs_naive_leaf_x"],
        "p3_sibling_leak_zero": bool(p3["sibling_leak_logit_c0"] == 0.0 and p3["sibling_leak_logp_c0"] == 0.0),
        "total_modal_cost_usd": tot_cost,
        "within_4usd_cap": tot_cost <= 4.0,
        "all_halo_parity_gates_pass": halo_gates_ok,
    }
    if not _strict_eq(rederived, data["derived_summary"]):
        raise ValueError("Rederived summary mismatch against results.json['derived_summary']")

    # Check parity & report text consistency
    if not (rederived["p1_digest_bit_exact"] and rederived["p2a_delta_zero_exact"] and rederived["p3_sibling_leak_zero"] and rederived["within_4usd_cap"] and rederived["all_halo_parity_gates_pass"]):
        raise ValueError("One or more hard verification gates failed")
    report_txt = REPORT_PATH.read_text(encoding="utf-8")
    for needle in (DISCLAIMER, "3,564.00", "1.3004x", "-25.002", "$1.1131", "6.011x", "1.709x", "1.654x"):
        if needle not in report_txt:
            raise ValueError(f"REPORT.md missing required verified figure/disclaimer: {needle!r}")

    return {"status": "PASS", "schema": "wc-opti-round02-verify/v1", "derived_summary": rederived}


def main() -> int:
    res = verify()
    print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
