# SPDX-License-Identifier: Apache-2.0
"""Deterministic 3x -I -B verifier for Round 01 Day-1 live Modal H200 baseline backfill."""
from __future__ import annotations

import json
import math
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
    if data.get("schema") != "wc-opti-round01-day1-baseline-results/v1":
        raise ValueError("Unexpected schema ID")
    if data.get("energy_disclaimer") != DISCLAIMER:
        raise ValueError("Energy disclaimer mismatch in results.json")

    bud = data["budget_and_cost"]
    tot_cost = round(bud["run1_est_cost_usd"] + bud["run2_est_cost_usd"], 4)
    if not math.isclose(tot_cost, bud["total_est_gpu_cost_usd"], abs_tol=1e-4):
        raise ValueError("Total GPU cost sum mismatch")
    if bud["local_gpu_used"] is not False or bud["gpu_invocations"] > bud["gpu_invocations_cap"]:
        raise ValueError("Budget/local-GPU guardrail violated")

    e2e = data["e2e_inkling2_mini"]
    halo_ok = True
    ref_keys = {"1024x1": "baseline", "8192x1": "baseline_warm_r2"}
    for pt, base_k in ref_keys.items():
        base = e2e[pt][base_k]
        base_tok = base["tokens_per_second_per_gpu"]
        base_s1, base_m = base["step1_loss"], base["mean_loss_steps_2_25"]
        for st_name, st in e2e[pt].items():
            sp = round(st["tokens_per_second_per_gpu"] / base_tok, 4)
            if not math.isclose(sp, st["speedup_vs_baseline"], abs_tol=1e-4):
                raise ValueError(f"speedup mismatch for {pt}/{st_name}: {sp} vs {st['speedup_vs_baseline']}")
            d1 = abs(st["step1_loss"] - base_s1) / abs(base_s1) * 100.0
            dm = abs(st["mean_loss_steps_2_25"] - base_m) / abs(base_m) * 100.0
            if not math.isclose(round(d1, 4), st["step1_loss_rel_diff_pct"], abs_tol=2e-4):
                raise ValueError(f"step1_loss_rel_diff_pct mismatch for {pt}/{st_name}")
            if not math.isclose(round(dm, 4), st["mean_loss_rel_diff_pct"], abs_tol=2e-4):
                raise ValueError(f"mean_loss_rel_diff_pct mismatch for {pt}/{st_name}")
            if not (d1 <= 1.0 and dm <= 0.5 and st["batch_digests_exact_match"] is True and st["data_verification"] == "exact match"):
                halo_ok = False

    b8 = e2e["8192x1"]["baseline_warm_r2"]
    a8 = e2e["8192x1"]["all_glu_plus_fused_head"]
    g8 = e2e["8192x1"]["glu_combine"]
    g1 = e2e["1024x1"]["glu_combine"]
    u1 = e2e["1024x1"]["all_r2_unguarded_fused_head"]
    j_base = b8["nvml_20hz"]["joules_per_step"]
    j_all = a8["nvml_20hz"]["joules_per_step"]
    tj_base = b8["nvml_20hz"]["tokens_per_joule"]
    tj_all = a8["nvml_20hz"]["tokens_per_joule"]
    ka = data["kernel_ablations_h200"]

    rederived = {
        "e2e_8192x1_all_tok_s": a8["tokens_per_second_per_gpu"],
        "e2e_8192x1_all_speedup_x": a8["speedup_vs_baseline"],
        "e2e_8192x1_all_vram_alloc_delta_gib": round(a8["peak_mem_allocated_gib"] - b8["peak_mem_allocated_gib"], 3),
        "e2e_8192x1_all_vram_res_delta_gib": round(a8["peak_mem_reserved_gib"] - b8["peak_mem_reserved_gib"], 3),
        "e2e_8192x1_all_joules_delta_pct": round((j_all - j_base) / j_base * 100.0, 2),
        "e2e_8192x1_all_tok_per_joule_delta_pct": round((tj_all - tj_base) / tj_base * 100.0, 2),
        "e2e_1024x1_glu_speedup_x": g1["speedup_vs_baseline"],
        "e2e_1024x1_unguarded_head_speedup_x": u1["speedup_vs_baseline"],
        "e2e_2pt_geomean_glu_measured_x": round(math.sqrt(g1["speedup_vs_baseline"] * g8["speedup_vs_baseline"]), 4),
        "e2e_2pt_geomean_shape_guarded_projected_x": round(math.sqrt(g1["speedup_vs_baseline"] * a8["speedup_vs_baseline"]), 4),
        "cross_container_median_delta_ms": round(abs(e2e["8192x1"]["baseline_r1"]["median_step_ms"] - b8["median_step_ms"]), 3),
        "total_modal_cost_usd": tot_cost,
        "within_5usd_cap": tot_cost <= bud["budget_cap_usd"],
        "all_halo_parity_gates_pass": halo_ok,
        "silitok_digest_bit_exact": bool(ka["silitok_pack_digest_bit_exact"] is True),
    }
    if not _strict_eq(rederived, data["derived_summary"]):
        raise ValueError(f"Rederived summary mismatch: {rederived} vs {data['derived_summary']}")
    if not (rederived["within_5usd_cap"] and rederived["all_halo_parity_gates_pass"] and rederived["silitok_digest_bit_exact"]):
        raise ValueError("One or more hard Round 01 verification gates failed")

    report_txt = REPORT_PATH.read_text(encoding="utf-8")
    for needle in (DISCLAIMER, "3,062.87", "1.1153x", "-17.012", "-8.13%", "0.9418x", "$1.4237", "6.025x"):
        if needle not in report_txt:
            raise ValueError(f"REPORT.md missing required verified figure/disclaimer: {needle!r}")
    return {"status": "PASS", "schema": "wc-opti-round01-verify/v1", "derived_summary": rederived}


def main() -> int:
    print(json.dumps(verify(), indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
