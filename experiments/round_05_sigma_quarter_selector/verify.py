#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic offline verifier (pure stdlib, 3x -I -B bit-identical) for Round 05 H200 bundle."""
from __future__ import annotations

import os

for _blas_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    if not os.environ.get(_blas_env):
        os.environ[_blas_env] = "1"

import argparse
import copy
import hashlib
import json
import math
import random
import re
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any, NoReturn

HERE = Path(__file__).resolve().parent
PREREG_PATH = HERE / "PREREGISTRATION.md"
RAW_PATH = HERE / "round5_modal_raw.json"
RESULTS_PATH = HERE / "results.json"
REPORT_PATH = HERE / "REPORT.md"

PREREG_SHA256 = "11ca81691611acaa30969982c27b6897b28960924d1f631cbf149492c83289ad"
HALO_PINNED_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
EXPECTED_CAL_PROMPTS_SHA256 = "5b87552468e3874353612a3019e8e0a5d7daa12aadceb3253fe2c27c2d22b9dd"
EXPECTED_EVAL_PROMPTS_SHA256 = "7d5dc03d355677a821c1339bb1bf7362a42812a6e90da0c52f2f92da90535793"
H200_HOURLY_USD = 4.54
SPEND_CAP_USD = 2.00
WALL_CAP_S = 1200.0
MAX_TEARDOWN_BYTES = 52428800  # 50 MiB

DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

MODEL_ORDER = ("qwen3_14b", "gemma4_26b_a4b", "gemma4_31b")
MODEL_LAYERS: dict[str, list[int]] = {
    "qwen3_14b": [2, 20, 37],
    "gemma4_26b_a4b": [2, 14, 27],
    "gemma4_31b": [2, 30, 57],
}
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
QUANTIZERS = ("nvfp4_g16", "nvfp4_g64", "int4_g64")
ARM_A_OPERATORS = (
    "id",
    "s14_id",
    "d_star_id",
    "s14_had163",
    "d_star_had163",
    "s14_u64",
    "d_star_u64",
    "s12_u64",
    "d_star_u64_wrong_inv_r5",
)
SELECTOR_POOL = (
    "id",
    "s14_id",
    "d_star_id",
    "s14_had163",
    "d_star_had163",
    "s14_u64",
    "d_star_u64",
)
SHUFFLE_NULL_N_PERMS = 100
SHUFFLE_NULL_BASE_SEED = 20260501
THUE_MORSE_SCHEDULE = "ABBABAAB"
KERNEL_SHAPES = ("2048x5120", "2048x14336", "8192x5120", "8192x14336")
KERNEL_PAIRS = ("bf16_dstar_u64", "bf16_dstar_had163", "f32_dstar_u64", "f32_dstar_had163")
GATE_NAMES = (
    "G1_dstar_and_s12_overshoot",
    "G2_had163_vs_u64_block_split",
    "G3_cal_frozen_selector",
    "G4_l2_gate_dipole_and_controls",
    "G5_triton_fp32_exact_parity",
    "G6_thue_morse_fused_speedup",
    "G7_steady_nvml_and_budget",
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_NUM_RE = re.compile(r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?", re.IGNORECASE)


def require(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise ValueError(f"{code}: {msg}")


def _is_int(val: Any) -> bool:
    return type(val) is int


def _is_num(val: Any) -> bool:
    return type(val) in (int, float)


def _nz(val: float, ndigits: int = 6) -> float:
    require(math.isfinite(val), "NON_FINITE_FLOAT", f"Non-finite float: {val!r}")
    out = round(float(val), ndigits)
    return 0.0 if out == 0.0 else out


def _geomean(vals: list[float]) -> float:
    require(len(vals) > 0 and all(v > 0.0 and math.isfinite(v) for v in vals), "BAD_GEOMEAN", f"{vals}")
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require(k not in out, "DUP_JSON_KEY", f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _parse_float_finite(raw: str) -> float:
    val = float(raw)
    require(math.isfinite(val), "NON_FINITE_FLOAT", f"Non-finite float: {raw!r}")
    require(
        not (val == 0.0 and any(ch in raw for ch in "123456789")),
        "UNDERFLOW_FLOAT",
        f"Underflowed float: {raw!r}",
    )
    require(
        not (val == 0.0 and math.copysign(1.0, val) == -1.0),
        "NEG_ZERO_FLOAT",
        f"Negative zero float: {raw!r}",
    )
    return val


def _reject_json_constant(raw: str) -> NoReturn:
    raise ValueError(f"INVALID_JSON_CONST: {raw!r}")


def _read_lf_utf8(path: Path) -> str:
    raw = path.read_bytes()
    require(b"\r" not in raw, "CRLF_FORBIDDEN", f"CR byte found in {path.name}")
    return raw.decode("utf-8")


def load_strict_json_text(text: str) -> Any:
    require("\r" not in text, "CRLF_FORBIDDEN", "CR character in JSON text")
    return json.loads(
        text,
        object_pairs_hook=_reject_dup_keys,
        parse_float=_parse_float_finite,
        parse_constant=_reject_json_constant,
    )


def load_strict_json(path: Path) -> Any:
    return load_strict_json_text(_read_lf_utf8(path))


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n").encode("utf-8")


def strict_json_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(strict_json_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(strict_json_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return math.isfinite(a) and math.isfinite(b) and a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    return a == b


def _check_nvml_record(rec: dict[str, Any], label: str) -> None:
    require(type(rec) is dict, "NVML_TYPE", f"{label} not dict")
    require(_is_int(rec["sample_count"]) and rec["sample_count"] >= 35, "NVML_SAMPLES", f"{label}")
    require(_is_int(rec["poll_ok"]) and rec["poll_ok"] >= 35, "NVML_POLL_OK", f"{label}")
    require(_is_int(rec["poll_fail"]) and rec["poll_fail"] == 0, "NVML_POLL_FAIL", f"{label}")
    require(_is_int(rec["thr_ok"]) and rec["thr_ok"] >= 35, "NVML_THR_OK", f"{label}")
    require(_is_int(rec["thr_fail"]) and rec["thr_fail"] == 0, "NVML_THR_FAIL", f"{label}")
    require(_is_int(rec["throttle_mask_or"]) and rec["throttle_mask_or"] >= 0, "NVML_THR_MASK", f"{label}")
    require(_is_int(rec["steps"]) and rec["steps"] > 0, "NVML_STEPS", f"{label}")
    require(_is_int(rec["total_tokens"]) and rec["total_tokens"] > 0, "NVML_TOKENS", f"{label}")
    require(rec["telemetry_complete"] is True, "NVML_INCOMPLETE", f"{label}")
    require(_is_num(rec["wall_s"]) and rec["wall_s"] >= 1.9, "NVML_WALL", f"{label}")
    require(_is_num(rec["nvml_avg_power_w"]) and rec["nvml_avg_power_w"] > 50.0, "NVML_POWER", f"{label}")
    require(_is_num(rec["energy_joules"]) and rec["energy_joules"] > 0.0, "NVML_ENERGY", f"{label}")
    require(_is_num(rec["tok_per_j"]) and rec["tok_per_j"] > 0.0, "NVML_TOK_J", f"{label}")
    require(rec["disclaimer"] == DISCLAIMER, "NVML_DISCLAIMER", f"{label}")
    exp_e = rec["nvml_avg_power_w"] * rec["wall_s"]
    require(math.isclose(rec["energy_joules"], exp_e, rel_tol=0.0, abs_tol=max(0.05 * exp_e, 1.0)), "NVML_PHYSICS", f"{label}")
    exp_tj = rec["total_tokens"] / rec["energy_joules"]
    require(math.isclose(rec["tok_per_j"], exp_tj, rel_tol=0.0, abs_tol=max(0.01 * exp_tj, 0.05)), "NVML_TOK_J_PARITY", f"{label}")


def verify_and_derive_results(
    raw: dict[str, Any],
    *,
    prereg_sha256: str,
    raw_sha256: str,
) -> dict[str, Any]:
    """Fail-closed re-derivation of every Round 05 summary, selector, Thue-Morse metric, and gate."""
    require(raw["schema_version"] == "wc_opti_round05.v1", "BAD_SCHEMA", f"{raw.get('schema_version')!r}")
    require(raw["preregistration_sha256"] == PREREG_SHA256, "PREREG_RAW_MISMATCH", "raw prereg sha mismatch")
    require(prereg_sha256 == PREREG_SHA256, "PREREG_DISK_MISMATCH", "PREREGISTRATION.md sha mismatch")
    require(raw["halo_pinned_commit"] == HALO_PINNED_COMMIT, "BAD_HALO_COMMIT", "halo commit mismatch")
    require(bool(_HEX64_RE.match(raw_sha256)), "BAD_RAW_SHA", "invalid raw sha256")

    # Meta & budget checks.
    meta = raw["meta"]
    require(meta["local_gpu_used"] is False, "LOCAL_GPU_USED", "local GPU forbidden")
    require(meta["scale_volume_read_only"] is True, "VOL_NOT_RO", "scale cache must be RO")
    require(meta["offline_mode"] is True, "NOT_OFFLINE", "offline mode required")
    require(meta["disclaimer"] == DISCLAIMER, "META_DISCLAIMER", "missing energy disclaimer")
    require(_is_int(meta["final_gpu_alloc_bytes"]) and meta["final_gpu_alloc_bytes"] >= 0, "BAD_ALLOC_INT", "alloc")
    require(_is_num(meta["gpu_wall_s"]) and meta["gpu_wall_s"] > 0.0, "BAD_GPU_WALL", "gpu_wall_s")
    require(meta["h200_hourly_usd"] == H200_HOURLY_USD, "BAD_HOURLY_USD", "h200_hourly_usd")
    exp_usd = _nz(meta["gpu_wall_s"] * H200_HOURLY_USD / 3600.0, 4)
    require(math.isclose(meta["estimated_usd"], exp_usd, rel_tol=0.0, abs_tol=1e-4), "USD_PARITY", f"{meta['estimated_usd']} vs {exp_usd}")

    # Disjoint prompt SHA checks.
    pr = raw["prompts"]
    require(_is_int(pr["cal_prompt_count"]) and pr["cal_prompt_count"] == 16, "BAD_CAL_CNT", "cal_prompt_count")
    require(_is_int(pr["eval_prompt_count"]) and pr["eval_prompt_count"] == 8, "BAD_EVAL_CNT", "eval_prompt_count")
    require(pr["cal_prompts_sha256"] == EXPECTED_CAL_PROMPTS_SHA256, "BAD_CAL_SHA", "cal sha mismatch")
    require(pr["eval_prompts_sha256"] == EXPECTED_EVAL_PROMPTS_SHA256, "BAD_EVAL_SHA", "eval sha mismatch")
    cal_items = pr["cal_prompt_item_sha256s"]
    eval_items = pr["eval_prompt_item_sha256s"]
    require(len(cal_items) == 16 and len(eval_items) == 8, "BAD_ITEM_LEN", "prompt item counts")
    require(all(bool(_HEX64_RE.match(x)) for x in cal_items + eval_items), "BAD_ITEM_HEX", "prompt item hex")
    require(len(set(cal_items)) == 16 and len(set(eval_items)) == 8, "DUP_PROMPT_ITEM", "dup prompt item")
    require(len(set(cal_items) & set(eval_items)) == 0, "PROMPT_OVERLAP", "cal/eval prompt overlap")

    # Arm A & Arm B re-derivation from raw per-projection records.
    arm_a_models = raw["arm_a"]["models"]
    arm_b_models = raw["arm_b"]["models"]
    require(tuple(arm_a_models.keys()) == MODEL_ORDER or set(arm_a_models.keys()) == set(MODEL_ORDER),
            "BAD_MODELS", "arm_a models")
    require(set(arm_b_models.keys()) == set(MODEL_ORDER), "BAD_B_MODELS", "arm_b models")
    require(tuple(raw["arm_b"]["selector_pool"]) == SELECTOR_POOL, "BAD_POOL", "selector_pool")
    require(_is_int(raw["arm_b"]["shuffle_null_n_perms"]) and raw["arm_b"]["shuffle_null_n_perms"] == SHUFFLE_NULL_N_PERMS,
            "BAD_SHUF_N", "shuffle_null_n_perms")

    arm_a_summary_derived: dict[str, Any] = {}
    channel_stats_derived: dict[str, Any] = {}
    arm_b_summary_derived: dict[str, Any] = {}

    for m_idx, mk in enumerate(MODEL_ORDER):
        ma = arm_a_models[mk]
        mb = arm_b_models[mk]
        require(ma["layers"] == MODEL_LAYERS[mk], "BAD_LAYERS", f"{mk}")
        require(_is_int(ma["projection_count"]) and ma["projection_count"] == 21, "BAD_PROJ_CNT", f"{mk}")
        require(_is_int(ma["post_teardown_alloc_bytes"]) and ma["post_teardown_alloc_bytes"] < MAX_TEARDOWN_BYTES,
                "MODEL_TEARDOWN", f"{mk}")
        projs = ma["projections"]
        expected_pkeys = sorted(f"L{l_i}_{p}" for l_i in MODEL_LAYERS[mk] for p in PROJECTIONS)
        require(sorted(projs.keys()) == expected_pkeys, "BAD_PROJ_KEYS", f"{mk}")

        for pk in expected_pkeys:
            rec = projs[pk]
            require(_is_int(rec["n_cal_tokens"]) and rec["n_cal_tokens"] == 2048, "BAD_CAL_TOK", f"{mk}/{pk}")
            require(_is_int(rec["n_eval_tokens"]) and rec["n_eval_tokens"] == 1024, "BAD_EVAL_TOK", f"{mk}/{pk}")
            require(set(rec["operators"].keys()) == set(ARM_A_OPERATORS), "BAD_OPS", f"{mk}/{pk}")
            for op in ARM_A_OPERATORS:
                require(set(rec["operators"][op].keys()) == set(QUANTIZERS), "BAD_QUANTS", f"{mk}/{pk}/{op}")

        # Re-derive Arm A summary and verify exact match with raw.
        derived_a: dict[str, Any] = {}
        for op in ARM_A_OPERATORS:
            derived_a[op] = {}
            for q in QUANTIZERS:
                cal_l2 = _nz(statistics.mean(projs[pk]["operators"][op][q]["cal_rel_out_l2"] for pk in expected_pkeys), 6)
                eval_l2 = _nz(statistics.mean(projs[pk]["operators"][op][q]["eval_rel_out_l2"] for pk in expected_pkeys), 6)
                eval_sq = _nz(statistics.mean(projs[pk]["operators"][op][q]["eval_out_sqnr_db"] for pk in expected_pkeys), 6)
                stored = ma["summary"][op][q]
                require(math.isclose(stored["mean_cal_rel_out_l2"], cal_l2, rel_tol=0.0, abs_tol=1e-6), "ARM_A_CAL_PARITY", f"{mk}/{op}/{q}")
                require(math.isclose(stored["mean_eval_rel_out_l2"], eval_l2, rel_tol=0.0, abs_tol=1e-6), "ARM_A_EVAL_PARITY", f"{mk}/{op}/{q}")
                require(math.isclose(stored["mean_eval_out_sqnr_db"], eval_sq, rel_tol=0.0, abs_tol=1e-6), "ARM_A_SQNR_PARITY", f"{mk}/{op}/{q}")
                derived_a[op][q] = {
                    "mean_cal_rel_out_l2": cal_l2,
                    "mean_eval_rel_out_l2": eval_l2,
                    "mean_eval_out_sqnr_db": eval_sq,
                }
        arm_a_summary_derived[mk] = derived_a

        corrs = [projs[pk]["corr_log_sigma_log_wsq"] for pk in expected_pkeys]
        wcvs = [projs[pk]["w_rms_cv"] for pk in expected_pkeys]
        scvs = [projs[pk]["sigma_cv"] for pk in expected_pkeys]
        channel_stats_derived[mk] = {
            "mean_corr_log_sigma_log_wsq": _nz(statistics.mean(corrs), 4),
            "min_corr_log_sigma_log_wsq": _nz(min(corrs), 4),
            "max_corr_log_sigma_log_wsq": _nz(max(corrs), 4),
            "mean_w_rms_cv": _nz(statistics.mean(wcvs), 4),
            "mean_sigma_cv": _nz(statistics.mean(scvs), 4),
        }

        # Re-derive Arm B selector, shuffled null, and oracle ceiling from raw projections.
        derived_b_m: dict[str, Any] = {}
        for q_idx, q in enumerate(QUANTIZERS):
            bq = mb[q]
            require(_is_int(bq["projection_count"]) and bq["projection_count"] == 21, "ARM_B_CNT", f"{mk}/{q}")
            cal_map: dict[str, str] = {}
            ora_map: dict[str, str] = {}
            sel_l2s: list[float] = []
            sel_sqs: list[float] = []
            ora_l2s: list[float] = []
            ora_sqs: list[float] = []
            wins_id = 0
            wins_s14u = 0
            wins_dsu = 0
            agree = 0
            op_counts: dict[str, int] = {op: 0 for op in SELECTOR_POOL}

            for pk in expected_pkeys:
                ops_q = projs[pk]["operators"]
                best_cal = min(SELECTOR_POOL, key=lambda op: (ops_q[op][q]["cal_rel_out_l2"], SELECTOR_POOL.index(op)))
                best_ev = min(SELECTOR_POOL, key=lambda op: (ops_q[op][q]["eval_rel_out_l2"], SELECTOR_POOL.index(op)))
                require(bq["cal_selected_map"][pk] == best_cal, "ARM_B_CAL_MAP", f"{mk}/{q}/{pk}")
                require(bq["oracle_map"][pk] == best_ev, "ARM_B_ORA_MAP", f"{mk}/{q}/{pk}")
                cal_map[pk] = best_cal
                ora_map[pk] = best_ev
                op_counts[best_cal] += 1
                if best_cal == best_ev:
                    agree += 1
                sl2 = ops_q[best_cal][q]["eval_rel_out_l2"]
                ssq = ops_q[best_cal][q]["eval_out_sqnr_db"]
                ol2 = ops_q[best_ev][q]["eval_rel_out_l2"]
                osq = ops_q[best_ev][q]["eval_out_sqnr_db"]
                il2 = ops_q["id"][q]["eval_rel_out_l2"]
                s14l2 = ops_q["s14_u64"][q]["eval_rel_out_l2"]
                dsul2 = ops_q["d_star_u64"][q]["eval_rel_out_l2"]
                sel_l2s.append(sl2)
                sel_sqs.append(ssq)
                ora_l2s.append(ol2)
                ora_sqs.append(osq)
                if sl2 < il2:
                    wins_id += 1
                if sl2 < s14l2:
                    wins_s14u += 1
                if sl2 < dsul2:
                    wins_dsu += 1
                pp = bq["per_projection"][pk]
                require(pp["cal_selected_op"] == best_cal and pp["oracle_op"] == best_ev, "ARM_B_PP_OP", f"{mk}/{q}/{pk}")
                require(math.isclose(pp["cal_selected_eval_rel_out_l2"], sl2, rel_tol=0.0, abs_tol=1e-6), "ARM_B_PP_L2", f"{mk}/{q}/{pk}")
                require(math.isclose(pp["cal_selected_eval_out_sqnr_db"], ssq, rel_tol=0.0, abs_tol=1e-6), "ARM_B_PP_SQ", f"{mk}/{q}/{pk}")

            # Re-derive exact 100-permutation shuffled null.
            sel_list = [cal_map[pk] for pk in expected_pkeys]
            n_dist = len(set(sel_list))
            cell_seed = SHUFFLE_NULL_BASE_SEED + m_idx * 100 + q_idx * 10
            require(bq["shuffled_null"]["seed"] == cell_seed, "ARM_B_SHUF_SEED", f"{mk}/{q}")
            rng = random.Random(cell_seed)
            perm_l2s: list[float] = []
            perm_sqs: list[float] = []
            for _ in range(SHUFFLE_NULL_N_PERMS):
                po = list(sel_list)
                rng.shuffle(po)
                if n_dist >= 2 and po == sel_list:
                    po = po[1:] + po[:1]
                perm_l2s.append(statistics.mean(projs[pk]["operators"][po[i]][q]["eval_rel_out_l2"] for i, pk in enumerate(expected_pkeys)))
                perm_sqs.append(statistics.mean(projs[pk]["operators"][po[i]][q]["eval_out_sqnr_db"] for i, pk in enumerate(expected_pkeys)))

            m_sel_l2 = _nz(statistics.mean(sel_l2s), 6)
            m_sel_sq = _nz(statistics.mean(sel_sqs), 6)
            m_ora_l2 = _nz(statistics.mean(ora_l2s), 6)
            m_ora_sq = _nz(statistics.mean(ora_sqs), 6)
            m_shuf_l2 = _nz(statistics.mean(perm_l2s), 6)
            m_shuf_sq = _nz(statistics.mean(perm_sqs), 6)
            m_shuf_deg = _nz(statistics.mean(perm_l2s) - statistics.mean(sel_l2s), 6)
            m_ora_gap = _nz(statistics.mean(sel_l2s) - statistics.mean(ora_l2s), 6)

            require(math.isclose(bq["cal_selected_mean_eval_rel_out_l2"], m_sel_l2, rel_tol=0.0, abs_tol=1e-6), "ARM_B_SEL_L2", f"{mk}/{q}")
            require(math.isclose(bq["cal_selected_mean_eval_out_sqnr_db"], m_sel_sq, rel_tol=0.0, abs_tol=1e-6), "ARM_B_SEL_SQ", f"{mk}/{q}")
            require(math.isclose(bq["shuffled_null"]["mean_eval_rel_out_l2"], m_shuf_l2, rel_tol=0.0, abs_tol=1e-6), "ARM_B_SHUF_L2", f"{mk}/{q}")
            require(math.isclose(bq["oracle_upper_bound"]["mean_eval_rel_out_l2"], m_ora_l2, rel_tol=0.0, abs_tol=1e-6), "ARM_B_ORA_L2", f"{mk}/{q}")
            require(bq["oracle_upper_bound"]["scope_label"] == "CEILING_LEAKAGE_DIAGNOSTIC_ONLY", "ARM_B_ORA_LBL", f"{mk}/{q}")
            require(bq["wins_vs_id"] == wins_id and bq["wins_vs_s14_u64"] == wins_s14u, "ARM_B_WINS", f"{mk}/{q}")
            require(bq["oracle_upper_bound"]["exact_agreement_count"] == agree, "ARM_B_AGREE", f"{mk}/{q}")
            require(bq["n_distinct_selected_ops"] == n_dist, "ARM_B_NDIST", f"{mk}/{q}")

            derived_b_m[q] = {
                "projection_count": 21,
                "n_distinct_selected_ops": n_dist,
                "selected_op_counts": op_counts,
                "id_mean_eval_rel_out_l2": derived_a["id"][q]["mean_eval_rel_out_l2"],
                "s14_u64_mean_eval_rel_out_l2": derived_a["s14_u64"][q]["mean_eval_rel_out_l2"],
                "d_star_u64_mean_eval_rel_out_l2": derived_a["d_star_u64"][q]["mean_eval_rel_out_l2"],
                "cal_selected_mean_eval_rel_out_l2": m_sel_l2,
                "cal_selected_mean_eval_out_sqnr_db": m_sel_sq,
                "wins_vs_id": wins_id,
                "wins_vs_s14_u64": wins_s14u,
                "wins_vs_d_star_u64": wins_dsu,
                "shuffled_null_mean_eval_rel_out_l2": m_shuf_l2,
                "shuffled_null_mean_eval_out_sqnr_db": m_shuf_sq,
                "shuffled_null_degradation_rel_l2": m_shuf_deg,
                "oracle_scope_label": "CEILING_LEAKAGE_DIAGNOSTIC_ONLY",
                "oracle_mean_eval_rel_out_l2": m_ora_l2,
                "oracle_mean_eval_out_sqnr_db": m_ora_sq,
                "oracle_generalization_gap_rel_l2": m_ora_gap,
                "oracle_exact_agreement_count": agree,
            }
        arm_b_summary_derived[mk] = derived_b_m

    # Spotlight L2_gate_proj & L2_down_proj on qwen3_14b.
    q14_spotlight: dict[str, Any] = {}
    for pk in ("L2_gate_proj", "L2_down_proj"):
        q14_spotlight[pk] = {}
        for q in QUANTIZERS:
            pp = arm_b_models["qwen3_14b"][q]["per_projection"][pk]
            q14_spotlight[pk][q] = {
                "cal_selected_op": pp["cal_selected_op"],
                "oracle_op": pp["oracle_op"],
                "id_eval_rel_out_l2": pp["id_eval_rel_out_l2"],
                "id_eval_out_sqnr_db": pp["id_eval_out_sqnr_db"],
                "s14_u64_eval_rel_out_l2": pp["s14_u64_eval_rel_out_l2"],
                "s14_u64_eval_out_sqnr_db": pp["s14_u64_eval_out_sqnr_db"],
                "cal_selected_eval_rel_out_l2": pp["cal_selected_eval_rel_out_l2"],
                "cal_selected_eval_out_sqnr_db": pp["cal_selected_eval_out_sqnr_db"],
                "delta_sqnr_vs_s14_u64": _nz(pp["cal_selected_eval_out_sqnr_db"] - pp["s14_u64_eval_out_sqnr_db"], 6),
                "delta_sqnr_vs_id": _nz(pp["cal_selected_eval_out_sqnr_db"] - pp["id_eval_out_sqnr_db"], 6),
            }

    # Arm C re-derivation: Thue-Morse moments, speedups, bandwidth, geomeans, NVML (32/32).
    arm_c = raw["arm_c"]
    sched = arm_c["thue_morse_schedule"]
    a_idx = [i for i, ch in enumerate(sched) if ch == "A"]
    b_idx = [i for i, ch in enumerate(sched) if ch == "B"]
    lin_diff = sum(a_idx) - sum(b_idx)
    quad_diff = sum(i * i for i in a_idx) - sum(i * i for i in b_idx)
    require(sched == THUE_MORSE_SCHEDULE and lin_diff == 0 and quad_diff == 0, "BAD_TM_SCHED", f"{sched!r}")
    require(arm_c["thue_morse_moments"]["linear_moment_diff"] == 0, "TM_LIN_STORED", "lin diff")
    require(arm_c["thue_morse_moments"]["quadratic_moment_diff"] == 0, "TM_QUAD_STORED", "quad diff")
    require(_is_int(arm_c["post_teardown_alloc_bytes"]) and arm_c["post_teardown_alloc_bytes"] < MAX_TEARDOWN_BYTES,
            "ARM_C_TEARDOWN", "arm c teardown")

    shapes = arm_c["shapes"]
    require(set(shapes.keys()) == set(KERNEL_SHAPES), "BAD_SHAPES", "kernel shapes")
    pair_sps: dict[str, list[float]] = {p: [] for p in KERNEL_PAIRS}
    arm_c_shapes_derived: dict[str, Any] = {}
    nvml_count = 0

    for sh in KERNEL_SHAPES:
        srec = shapes[sh]
        m_r, k_c = srec["shape"]
        require(f"{m_r}x{k_c}" == sh and _is_int(m_r) and _is_int(k_c), "BAD_SHAPE_DIM", sh)
        require(set(srec["pairs"].keys()) == set(KERNEL_PAIRS), "BAD_PAIRS", sh)
        arm_c_shapes_derived[sh] = {}
        for pn in KERNEL_PAIRS:
            pr_rec = srec["pairs"][pn]
            require(pr_rec["schedule"] == THUE_MORSE_SCHEDULE, "PAIR_SCHED", f"{sh}/{pn}")
            slots = pr_rec["slot_median_ms"]
            require(len(slots) == 8, "PAIR_SLOTS", f"{sh}/{pn}")
            a_tm = statistics.mean(slots[i] for i in a_idx)
            b_tm = statistics.mean(slots[i] for i in b_idx)
            sp = a_tm / b_tm
            exp_rwb = m_r * k_c * (4 if pn.startswith("bf16_") else 6)
            require(pr_rec["rw_bytes_fused"] == exp_rwb, "BAD_RW_BYTES", f"{sh}/{pn}")
            fbw = (float(exp_rwb) / 1e9) / (b_tm / 1000.0)
            require(math.isclose(pr_rec["unfused_tm_ms"], a_tm, rel_tol=0.0, abs_tol=2e-5), "TM_A_PARITY", f"{sh}/{pn}")
            require(math.isclose(pr_rec["fused_tm_ms"], b_tm, rel_tol=0.0, abs_tol=2e-5), "TM_B_PARITY", f"{sh}/{pn}")
            require(math.isclose(pr_rec["speedup_x"], sp, rel_tol=0.0, abs_tol=2e-4), "TM_SP_PARITY", f"{sh}/{pn}")
            require(math.isclose(pr_rec["fused_gb_per_s"], fbw, rel_tol=0.0, abs_tol=0.15), "TM_BW_PARITY", f"{sh}/{pn}")
            _check_nvml_record(pr_rec["nvml_unfused"], f"{sh}/{pn}/unfused")
            _check_nvml_record(pr_rec["nvml_fused"], f"{sh}/{pn}/fused")
            nvml_count += 2
            tj_rat = pr_rec["nvml_fused"]["tok_per_j"] / pr_rec["nvml_unfused"]["tok_per_j"]
            require(math.isclose(pr_rec["tok_per_j_ratio_fused_over_unfused"], tj_rat, rel_tol=0.0, abs_tol=2e-4), "TOKJ_RATIO", f"{sh}/{pn}")
            pair_sps[pn].append(sp)
            arm_c_shapes_derived[sh][pn] = {
                "unfused_tm_ms": _nz(a_tm, 5),
                "fused_tm_ms": _nz(b_tm, 5),
                "speedup_x": _nz(sp, 4),
                "fused_gb_per_s": _nz(fbw, 2),
                "nvml_unfused_w": pr_rec["nvml_unfused"]["nvml_avg_power_w"],
                "nvml_fused_w": pr_rec["nvml_fused"]["nvml_avg_power_w"],
                "nvml_unfused_tok_per_j": pr_rec["nvml_unfused"]["tok_per_j"],
                "nvml_fused_tok_per_j": pr_rec["nvml_fused"]["tok_per_j"],
                "tok_per_j_ratio": _nz(tj_rat, 4),
                "nvml_fused_samples": pr_rec["nvml_fused"]["sample_count"],
                "nvml_unfused_samples": pr_rec["nvml_unfused"]["sample_count"],
            }

    geomeans_derived: dict[str, float] = {}
    for pn in KERNEL_PAIRS:
        gm = _nz(_geomean(pair_sps[pn]), 4)
        require(math.isclose(arm_c["geomean_speedup_x"][pn], gm, rel_tol=0.0, abs_tol=2e-4), "GEOMEAN_PARITY", pn)
        geomeans_derived[pn] = gm

    # Re-derive ALL 7 preregistered kill gates G1..G7 strictly from re-derived metrics!
    dstar_nv64 = sum(
        arm_a_summary_derived[m]["d_star_u64"]["nvfp4_g64"]["mean_eval_rel_out_l2"]
        < arm_a_summary_derived[m]["s14_u64"]["nvfp4_g64"]["mean_eval_rel_out_l2"]
        for m in MODEL_ORDER
    )
    dstar_i64 = sum(
        arm_a_summary_derived[m]["d_star_u64"]["int4_g64"]["mean_eval_rel_out_l2"]
        < arm_a_summary_derived[m]["s14_u64"]["int4_g64"]["mean_eval_rel_out_l2"]
        for m in MODEL_ORDER
    )
    dstar_vs_id = all(
        arm_a_summary_derived[m]["d_star_u64"][q]["mean_eval_rel_out_l2"]
        < arm_a_summary_derived[m]["id"][q]["mean_eval_rel_out_l2"]
        for m in MODEL_ORDER for q in ("nvfp4_g64", "int4_g64")
    )
    s12_over = all(
        arm_a_summary_derived[m]["s12_u64"][q]["mean_eval_rel_out_l2"]
        > arm_a_summary_derived[m]["s14_u64"][q]["mean_eval_rel_out_l2"]
        for m in MODEL_ORDER for q in QUANTIZERS
    )
    r5_winv = all(
        arm_a_summary_derived[m]["d_star_u64_wrong_inv_r5"][q]["mean_eval_rel_out_l2"] > 0.50
        and arm_a_summary_derived[m]["d_star_u64_wrong_inv_r5"][q]["mean_eval_out_sqnr_db"] < 6.0
        for m in MODEL_ORDER for q in QUANTIZERS
    )
    g1 = bool(dstar_nv64 >= 2 and dstar_i64 >= 2 and dstar_vs_id and s12_over and r5_winv)

    g16_had = all(
        arm_a_summary_derived[m]["d_star_had163"]["nvfp4_g16"]["mean_eval_rel_out_l2"]
        < arm_a_summary_derived[m]["d_star_u64"]["nvfp4_g16"]["mean_eval_rel_out_l2"]
        and arm_a_summary_derived[m]["s14_had163"]["nvfp4_g16"]["mean_eval_rel_out_l2"]
        < arm_a_summary_derived[m]["s14_u64"]["nvfp4_g16"]["mean_eval_rel_out_l2"]
        for m in MODEL_ORDER
    )
    g64_u64 = all(
        arm_a_summary_derived[m]["d_star_u64"][q]["mean_eval_rel_out_l2"]
        < arm_a_summary_derived[m]["d_star_had163"][q]["mean_eval_rel_out_l2"]
        and arm_a_summary_derived[m]["s14_u64"][q]["mean_eval_rel_out_l2"]
        < arm_a_summary_derived[m]["s14_had163"][q]["mean_eval_rel_out_l2"]
        for m in MODEL_ORDER for q in ("nvfp4_g64", "int4_g64")
    )
    g2 = bool(g16_had and g64_u64)

    g3 = all(
        arm_b_summary_derived[m][q]["cal_selected_mean_eval_rel_out_l2"] < arm_a_summary_derived[m]["id"][q]["mean_eval_rel_out_l2"]
        and arm_b_summary_derived[m][q]["cal_selected_mean_eval_out_sqnr_db"] > arm_a_summary_derived[m]["id"][q]["mean_eval_out_sqnr_db"]
        and arm_b_summary_derived[m][q]["cal_selected_mean_eval_rel_out_l2"] < arm_a_summary_derived[m]["s14_u64"][q]["mean_eval_rel_out_l2"]
        and arm_b_summary_derived[m][q]["cal_selected_mean_eval_out_sqnr_db"] > arm_a_summary_derived[m]["s14_u64"][q]["mean_eval_out_sqnr_db"]
        for m in MODEL_ORDER for q in ("nvfp4_g16", "nvfp4_g64")
    )

    l2g = q14_spotlight["L2_gate_proj"]["nvfp4_g16"]
    l2_ok = bool(
        l2g["cal_selected_eval_out_sqnr_db"] >= l2g["id_eval_out_sqnr_db"] - 0.50
        and l2g["delta_sqnr_vs_s14_u64"] >= 2.0
        and l2g["cal_selected_eval_rel_out_l2"] < l2g["s14_u64_eval_rel_out_l2"]
    )
    shuf_ok = all(
        arm_b_summary_derived[m][q]["n_distinct_selected_ops"] < 2
        or arm_b_summary_derived[m][q]["shuffled_null_mean_eval_rel_out_l2"]
        > arm_b_summary_derived[m][q]["cal_selected_mean_eval_rel_out_l2"]
        for m in MODEL_ORDER for q in QUANTIZERS
    )
    ora_ok = all(
        arm_b_summary_derived[m][q]["oracle_mean_eval_rel_out_l2"]
        <= arm_b_summary_derived[m][q]["cal_selected_mean_eval_rel_out_l2"]
        for m in MODEL_ORDER for q in QUANTIZERS
    )
    g4 = bool(l2_ok and shuf_ok and ora_ok)

    par = arm_c["parity"]
    orth = arm_c["bf16_matrix_ortho_errors"]
    g5 = bool(
        par["all_finite"] is True
        and par["u64_f32in_to_f32_max_abs_err"] <= 1e-5
        and par["u64_bf16in_to_f32_max_abs_err"] <= 1e-5
        and par["u64_f32_roundtrip_max_abs_err"] <= 1e-5
        and par["had163_f32in_to_f32_max_abs_err"] <= 1e-5
        and par["had163_bf16in_to_f32_max_abs_err"] <= 1e-5
        and par["had163_f32_roundtrip_max_abs_err"] <= 1e-5
        and par["u64_bf16io_vs_f32_max_abs_err"] <= 2e-2
        and par["had163_bf16io_vs_f32_max_abs_err"] <= 2e-2
        and orth["u64"] == 0.0
        and orth["had163"] == 0.0
    )

    g6 = bool(
        geomeans_derived["bf16_dstar_u64"] >= 1.25
        and all(arm_c_shapes_derived[s]["bf16_dstar_u64"]["speedup_x"] > 1.0 for s in KERNEL_SHAPES)
        and arm_c_shapes_derived["8192x14336"]["bf16_dstar_u64"]["fused_gb_per_s"] >= 1500.0
        and geomeans_derived["bf16_dstar_had163"] >= 1.25
        and geomeans_derived["f32_dstar_u64"] >= 1.25
        and geomeans_derived["f32_dstar_had163"] >= 1.25
    )

    tokj_ok = bool(
        arm_c_shapes_derived["8192x14336"]["bf16_dstar_u64"]["nvml_fused_tok_per_j"]
        > arm_c_shapes_derived["8192x14336"]["bf16_dstar_u64"]["nvml_unfused_tok_per_j"]
    )
    g7 = bool(
        nvml_count == 32
        and tokj_ok
        and meta["final_gpu_alloc_bytes"] < MAX_TEARDOWN_BYTES
        and meta["estimated_usd"] <= SPEND_CAP_USD
        and meta["gpu_wall_s"] <= WALL_CAP_S
        and meta["local_gpu_used"] is False
    )

    gates_derived = {
        "G1_dstar_and_s12_overshoot": "PROMOTE" if g1 else "FALSIFIED",
        "G2_had163_vs_u64_block_split": "PROMOTE" if g2 else "FALSIFIED",
        "G3_cal_frozen_selector": "PROMOTE" if g3 else "FALSIFIED",
        "G4_l2_gate_dipole_and_controls": "PROMOTE" if g4 else "FALSIFIED",
        "G5_triton_fp32_exact_parity": "PROMOTE" if g5 else "FALSIFIED",
        "G6_thue_morse_fused_speedup": "PROMOTE" if g6 else "FALSIFIED",
        "G7_steady_nvml_and_budget": "PROMOTE" if g7 else "FALSIFIED",
    }
    require(raw["kill_gates"]["gates"] == gates_derived, "GATE_PARITY", f"{raw['kill_gates']['gates']} != {gates_derived}")
    promoted = sum(1 for v in gates_derived.values() if v == "PROMOTE")
    require(raw["kill_gates"]["promoted_count"] == promoted, "PROMOTED_CNT_PARITY", "promoted_count")

    return {
        "schema_version": "wc_opti_round05_verified.v1",
        "run_id": raw["run_id"],
        "preregistration_sha256": prereg_sha256,
        "raw_modal_sha256": raw_sha256,
        "halo_pinned_commit": HALO_PINNED_COMMIT,
        "container_image": raw["container_image"],
        "hardware": raw["hardware"],
        "meta": {
            "gpu_wall_s": meta["gpu_wall_s"],
            "h200_hourly_usd": H200_HOURLY_USD,
            "estimated_usd": exp_usd,
            "spend_cap_usd": SPEND_CAP_USD,
            "wall_cap_s": WALL_CAP_S,
            "local_gpu_used": False,
            "final_gpu_alloc_bytes": meta["final_gpu_alloc_bytes"],
            "final_gpu_alloc_mib": _nz(meta["final_gpu_alloc_bytes"] / (1024.0 ** 2), 2),
            "disclaimer": DISCLAIMER,
        },
        "prompts": {
            "cal_prompt_count": 16,
            "eval_prompt_count": 8,
            "cal_prompts_sha256": EXPECTED_CAL_PROMPTS_SHA256,
            "eval_prompts_sha256": EXPECTED_EVAL_PROMPTS_SHA256,
            "disjoint_verified": True,
        },
        "arm_a": {
            "summary": arm_a_summary_derived,
            "channel_stats": channel_stats_derived,
        },
        "arm_b": {
            "selector_pool": list(SELECTOR_POOL),
            "shuffle_null_n_perms": SHUFFLE_NULL_N_PERMS,
            "summary": arm_b_summary_derived,
            "qwen3_14b_dipole_spotlight": q14_spotlight,
        },
        "arm_c": {
            "bf16_matrix_ortho_errors": orth,
            "thue_morse_schedule": THUE_MORSE_SCHEDULE,
            "thue_morse_linear_moment_diff": 0,
            "thue_morse_quadratic_moment_diff": 0,
            "parity": par,
            "shapes": arm_c_shapes_derived,
            "geomean_speedup_x": geomeans_derived,
            "nvml_records_verified": nvml_count,
        },
        "kill_gates": {
            "gates": gates_derived,
            "promoted_count": promoted,
            "total_gates": len(GATE_NAMES),
            "overall_status": "ALL_PROMOTED" if promoted == len(GATE_NAMES) else "PARTIAL_OR_FALSIFIED",
        },
    }


# =============================================================================
# Section 2: REPORT.md Table 0..6 & Prose Exact Parity Verification
# =============================================================================


def _parse_md_tables(md_text: str) -> list[list[list[str]]]:
    tables: list[list[list[str]]] = []
    cur: list[list[str]] = []
    for line in md_text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s[1:-1].split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            cur.append(cells)
        else:
            if cur:
                tables.append(cur)
                cur = []
    if cur:
        tables.append(cur)
    return tables


def _strip_md(cell: str) -> str:
    return cell.replace("`", "").replace("**", "").strip()


def _nums(cell: str) -> list[float]:
    return [float(m.group(0)) for m in _NUM_RE.finditer(cell.replace(",", ""))]


def verify_report_parity(md_text: str, res: dict[str, Any]) -> None:
    require(DISCLAIMER in md_text, "REPORT_DISCLAIMER", "Missing verbatim energy variance disclaimer")
    require("[PRE-AUDIT / TEAM-OPEN]" in md_text, "REPORT_TAG", "Missing [PRE-AUDIT / TEAM-OPEN] tag")
    require(res["preregistration_sha256"] in md_text, "REPORT_PREREG_SHA", "Missing preregistration sha256")
    require(res["raw_modal_sha256"] in md_text, "REPORT_RAW_SHA", "Missing raw_modal_sha256")

    tables = _parse_md_tables(md_text)
    require(len(tables) == 7, "REPORT_TABLE_COUNT", f"Expected 7 tables (0..6), got {len(tables)}")

    # Table 0: Kill-Gate Scorecard (7 gates).
    t0 = tables[0][1:]
    require(len(t0) == 7, "REPORT_T0_ROWS", f"Expected 7 gate rows, got {len(t0)}")
    seen_g: set[str] = set()
    for row in t0:
        gn = _strip_md(row[0])
        ver = _strip_md(row[2])
        require(gn in res["kill_gates"]["gates"], "REPORT_T0_KEY", f"Unknown gate {gn}")
        require(ver == res["kill_gates"]["gates"][gn], "REPORT_T0_VERDICT", f"{gn}: {ver}")
        seen_g.add(gn)
    require(len(seen_g) == 7, "REPORT_T0_DUP", "Duplicate gate row")

    # Table 1: Arm A (27 rows = 3 models x 9 operators).
    t1 = tables[1][1:]
    require(len(t1) == 27, "REPORT_T1_ROWS", f"Expected 27 Arm A rows, got {len(t1)}")
    seen_a: set[tuple[str, str]] = set()
    for row in t1:
        mk, op = _strip_md(row[0]), _strip_md(row[1])
        seen_a.add((mk, op))
        sm = res["arm_a"]["summary"][mk][op]
        require(
            abs(_nums(row[2])[0] - sm["nvfp4_g16"]["mean_eval_rel_out_l2"]) <= 2e-6
            and abs(_nums(row[3])[0] - sm["nvfp4_g16"]["mean_eval_out_sqnr_db"]) <= 2e-2
            and abs(_nums(row[4])[0] - sm["nvfp4_g64"]["mean_eval_rel_out_l2"]) <= 2e-6
            and abs(_nums(row[5])[0] - sm["nvfp4_g64"]["mean_eval_out_sqnr_db"]) <= 2e-2
            and abs(_nums(row[6])[0] - sm["int4_g64"]["mean_eval_rel_out_l2"]) <= 2e-6
            and abs(_nums(row[7])[0] - sm["int4_g64"]["mean_eval_out_sqnr_db"]) <= 2e-2,
            "REPORT_T1_PARITY",
            f"{mk}/{op}",
        )
    require(len(seen_a) == 27, "REPORT_T1_DUP", "Duplicate Arm A row")

    # Table 2: Channel stats & D* vs S14 deltas (3 models).
    t2 = tables[2][1:]
    require(len(t2) == 3, "REPORT_T2_ROWS", f"Expected 3 channel stat rows, got {len(t2)}")
    seen_ch: set[str] = set()
    for row in t2:
        mk = _strip_md(row[0])
        seen_ch.add(mk)
        cs = res["arm_a"]["channel_stats"][mk]
        sm = res["arm_a"]["summary"][mk]
        d16 = sm["d_star_u64"]["nvfp4_g16"]["mean_eval_rel_out_l2"] - sm["s14_u64"]["nvfp4_g16"]["mean_eval_rel_out_l2"]
        d64 = sm["d_star_u64"]["nvfp4_g64"]["mean_eval_rel_out_l2"] - sm["s14_u64"]["nvfp4_g64"]["mean_eval_rel_out_l2"]
        di64 = sm["d_star_u64"]["int4_g64"]["mean_eval_rel_out_l2"] - sm["s14_u64"]["int4_g64"]["mean_eval_rel_out_l2"]
        require(
            abs(_nums(row[1])[0] - cs["mean_corr_log_sigma_log_wsq"]) <= 2e-4
            and abs(_nums(row[2])[0] - cs["mean_w_rms_cv"]) <= 2e-4
            and abs(_nums(row[3])[0] - cs["mean_sigma_cv"]) <= 2e-4
            and abs(_nums(row[4])[0] - d16) <= 2e-6
            and abs(_nums(row[5])[0] - d64) <= 2e-6
            and abs(_nums(row[6])[0] - di64) <= 2e-6,
            "REPORT_T2_PARITY",
            mk,
        )
    require(len(seen_ch) == 3, "REPORT_T2_DUP", "Duplicate Table 2 row")

    # Table 3: Arm B Selector (9 rows = 3 models x 3 quantizers).
    t3 = tables[3][1:]
    require(len(t3) == 9, "REPORT_T3_ROWS", f"Expected 9 Arm B rows, got {len(t3)}")
    seen_b: set[tuple[str, str]] = set()
    for row in t3:
        mk, q = _strip_md(row[0]), _strip_md(row[1])
        seen_b.add((mk, q))
        bs = res["arm_b"]["summary"][mk][q]
        require(
            abs(_nums(row[2])[0] - bs["id_mean_eval_rel_out_l2"]) <= 2e-6
            and abs(_nums(row[3])[0] - bs["s14_u64_mean_eval_rel_out_l2"]) <= 2e-6
            and abs(_nums(row[4])[0] - bs["cal_selected_mean_eval_rel_out_l2"]) <= 2e-6
            and abs(_nums(row[5])[0] - bs["cal_selected_mean_eval_out_sqnr_db"]) <= 2e-2
            and abs(_nums(row[6])[0] - bs["shuffled_null_mean_eval_rel_out_l2"]) <= 2e-6
            and abs(_nums(row[7])[0] - bs["oracle_mean_eval_rel_out_l2"]) <= 2e-6
            and int(_nums(row[8])[0]) == bs["wins_vs_id"]
            and int(_nums(row[8])[1]) == 21
            and int(_nums(row[8])[2]) == bs["wins_vs_s14_u64"]
            and int(_nums(row[8])[3]) == 21
            and int(_nums(row[9])[0]) == bs["oracle_exact_agreement_count"]
            and int(_nums(row[9])[1]) == 21,
            "REPORT_T3_PARITY",
            f"{mk}/{q}",
        )
    require(len(seen_b) == 9, "REPORT_T3_DUP", "Duplicate Arm B row")

    # Table 4: Qwen3-14B L2_gate_proj & L2_down_proj Spotlight (6 rows).
    t4 = tables[4][1:]
    require(len(t4) == 6, "REPORT_T4_ROWS", f"Expected 6 spotlight rows, got {len(t4)}")
    seen_sp: set[tuple[str, str]] = set()
    for row in t4:
        pk, q = _strip_md(row[0]), _strip_md(row[1])
        seen_sp.add((pk, q))
        sp = res["arm_b"]["qwen3_14b_dipole_spotlight"][pk][q]
        require(
            _strip_md(row[2]) == sp["cal_selected_op"]
            and _strip_md(row[3]) == sp["oracle_op"]
            and abs(_nums(row[4])[0] - sp["id_eval_out_sqnr_db"]) <= 2e-2
            and abs(_nums(row[5])[0] - sp["s14_u64_eval_out_sqnr_db"]) <= 2e-2
            and abs(_nums(row[6])[0] - sp["cal_selected_eval_out_sqnr_db"]) <= 2e-2
            and abs(_nums(row[7])[0] - sp["delta_sqnr_vs_s14_u64"]) <= 2e-2,
            "REPORT_T4_PARITY",
            f"{pk}/{q}",
        )
    require(len(seen_sp) == 6, "REPORT_T4_DUP", "Duplicate Table 4 row")

    # Table 5: Arm C Parity & BF16 Orthogonality (11 rows).
    t5 = tables[5][1:]
    require(len(t5) == 11, "REPORT_T5_ROWS", f"Expected 11 parity/ortho rows, got {len(t5)}")
    par = res["arm_c"]["parity"]
    orth = res["arm_c"]["bf16_matrix_ortho_errors"]
    p_lookup = {
        "u64_f32in_to_f32_max_abs_err": par["u64_f32in_to_f32_max_abs_err"],
        "u64_bf16in_to_f32_max_abs_err": par["u64_bf16in_to_f32_max_abs_err"],
        "u64_f32_roundtrip_max_abs_err": par["u64_f32_roundtrip_max_abs_err"],
        "had163_f32in_to_f32_max_abs_err": par["had163_f32in_to_f32_max_abs_err"],
        "had163_bf16in_to_f32_max_abs_err": par["had163_bf16in_to_f32_max_abs_err"],
        "had163_f32_roundtrip_max_abs_err": par["had163_f32_roundtrip_max_abs_err"],
        "u64_bf16io_vs_f32_max_abs_err": par["u64_bf16io_vs_f32_max_abs_err"],
        "had163_bf16io_vs_f32_max_abs_err": par["had163_bf16io_vs_f32_max_abs_err"],
        "bf16_ortho_u64": orth["u64"],
        "bf16_ortho_had163": orth["had163"],
        "bf16_ortho_gsr64": orth["gsr64"],
    }
    seen_p: set[str] = set()
    for row in t5:
        k = _strip_md(row[0])
        require(k in p_lookup, "REPORT_T5_KEY", k)
        seen_p.add(k)
        require(math.isclose(_nums(row[1])[0], p_lookup[k], rel_tol=0.0, abs_tol=2e-6), "REPORT_T5_PARITY", k)
    require(len(seen_p) == 11, "REPORT_T5_DUP", "Duplicate Table 5 row")

    # Table 6: Arm C Thue-Morse Co-Timing & Steady NVML (16 rows = 4 shapes x 4 pairs).
    t6 = tables[6][1:]
    require(len(t6) == 16, "REPORT_T6_ROWS", f"Expected 16 Arm C rows, got {len(t6)}")
    seen_c: set[tuple[str, str]] = set()
    for row in t6:
        sh, pn = _strip_md(row[0]), _strip_md(row[1])
        seen_c.add((sh, pn))
        cr = res["arm_c"]["shapes"][sh][pn]
        require(
            abs(_nums(row[2])[0] - cr["unfused_tm_ms"]) <= 2e-5
            and abs(_nums(row[3])[0] - cr["fused_tm_ms"]) <= 2e-5
            and abs(_nums(row[4])[0] - cr["speedup_x"]) <= 2e-4
            and abs(_nums(row[5])[0] - cr["fused_gb_per_s"]) <= 2e-2
            and abs(_nums(row[6])[0] - cr["nvml_fused_w"]) <= 2e-2
            and abs(_nums(row[7])[0] - cr["nvml_fused_tok_per_j"]) <= 2e-1
            and abs(_nums(row[8])[0] - cr["tok_per_j_ratio"]) <= 2e-4
            and int(_nums(row[9])[0]) == cr["nvml_fused_samples"],
            "REPORT_T6_PARITY",
            f"{sh}/{pn}",
        )
    require(len(seen_c) == 16, "REPORT_T6_DUP", "Duplicate Table 6 row")

    # Prose headline numbers check (spend, wall, teardown, geomeans).
    m = res["meta"]
    gm = res["arm_c"]["geomean_speedup_x"]
    for needle, code in (
        (f"${m['estimated_usd']:.4f}", "PROSE_USD"),
        (f"{m['gpu_wall_s']:.2f}", "PROSE_WALL"),
        (f"{m['final_gpu_alloc_mib']:.2f} MiB", "PROSE_TEARDOWN"),
        (f"{gm['bf16_dstar_u64']:.4f}x", "PROSE_GM_BF16_U64"),
        (f"{gm['bf16_dstar_had163']:.4f}x", "PROSE_GM_BF16_H163"),
        (f"{gm['f32_dstar_u64']:.4f}x", "PROSE_GM_F32_U64"),
        (f"{gm['f32_dstar_had163']:.4f}x", "PROSE_GM_F32_H163"),
    ):
        require(needle in md_text, code, f"Missing headline prose value {needle!r}")


# =============================================================================
# Section 3: R5 Adversarial Negative Controls (>= 18 Domain-Valid Controls)
# =============================================================================


def _expect_fail(fn: Any, expected_code: str) -> str:
    try:
        fn()
    except ValueError as exc:
        msg = str(exc)
        require(msg.startswith(f"{expected_code}:"), "WRONG_REFUSAL_CODE", f"expected {expected_code}, got {msg}")
        return expected_code
    raise ValueError(f"CONTROL_DID_NOT_FAIL: expected {expected_code}")


def run_r5_negative_controls(raw: dict[str, Any], res: dict[str, Any], md_text: str) -> list[str]:
    prereg_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
    raw_sha = hashlib.sha256(RAW_PATH.read_bytes()).hexdigest()
    caught: list[str] = []

    # R5-01..06: Strict JSON parser controls.
    caught.append(_expect_fail(lambda: load_strict_json_text('{"a": 1, "a": 2}'), "DUP_JSON_KEY"))
    caught.append(_expect_fail(lambda: load_strict_json_text('{"a": NaN}'), "INVALID_JSON_CONST"))
    caught.append(_expect_fail(lambda: load_strict_json_text('{"a": 1e999}'), "NON_FINITE_FLOAT"))
    caught.append(_expect_fail(lambda: load_strict_json_text('{"a": 1e-999}'), "UNDERFLOW_FLOAT"))
    caught.append(_expect_fail(lambda: load_strict_json_text('{"a": -0.0}'), "NEG_ZERO_FLOAT"))
    caught.append(_expect_fail(lambda: load_strict_json_text('{"a": 1}\r\n'), "CRLF_FORBIDDEN"))

    # R5-07: Bool masquerading as int (`type(x) is int` guard).
    b_bool = copy.deepcopy(raw)
    b_bool["meta"]["final_gpu_alloc_bytes"] = True
    caught.append(_expect_fail(lambda: verify_and_derive_results(b_bool, prereg_sha256=prereg_sha, raw_sha256=raw_sha), "BAD_ALLOC_INT"))

    # R5-08: Preregistration SHA-256 tamper.
    caught.append(_expect_fail(lambda: verify_and_derive_results(raw, prereg_sha256="0" * 64, raw_sha256=raw_sha), "PREREG_DISK_MISMATCH"))

    # R5-09: Local GPU flag violation.
    b_gpu = copy.deepcopy(raw)
    b_gpu["meta"]["local_gpu_used"] = True
    caught.append(_expect_fail(lambda: verify_and_derive_results(b_gpu, prereg_sha256=prereg_sha, raw_sha256=raw_sha), "LOCAL_GPU_USED"))

    # R5-10: Prompt overlap leakage between cal & eval.
    b_ov = copy.deepcopy(raw)
    b_ov["prompts"]["eval_prompt_item_sha256s"][0] = b_ov["prompts"]["cal_prompt_item_sha256s"][0]
    caught.append(_expect_fail(lambda: verify_and_derive_results(b_ov, prereg_sha256=prereg_sha, raw_sha256=raw_sha), "PROMPT_OVERLAP"))

    # R5-11: Arm A mean summary tamper.
    b_ma = copy.deepcopy(raw)
    b_ma["arm_a"]["models"]["qwen3_14b"]["summary"]["d_star_u64"]["nvfp4_g64"]["mean_eval_rel_out_l2"] += 0.01
    caught.append(_expect_fail(lambda: verify_and_derive_results(b_ma, prereg_sha256=prereg_sha, raw_sha256=raw_sha), "ARM_A_EVAL_PARITY"))

    # R5-12: Arm B calibration-selector argmin tamper (eval leakage injection).
    b_sel = copy.deepcopy(raw)
    b_sel["arm_b"]["models"]["qwen3_14b"]["nvfp4_g16"]["cal_selected_map"]["L2_gate_proj"] = "d_star_u64"
    caught.append(_expect_fail(lambda: verify_and_derive_results(b_sel, prereg_sha256=prereg_sha, raw_sha256=raw_sha), "ARM_B_CAL_MAP"))

    # R5-13: Arm B shuffled-null value tamper.
    b_sh = copy.deepcopy(raw)
    b_sh["arm_b"]["models"]["qwen3_14b"]["nvfp4_g16"]["shuffled_null"]["mean_eval_rel_out_l2"] -= 0.01
    caught.append(_expect_fail(lambda: verify_and_derive_results(b_sh, prereg_sha256=prereg_sha, raw_sha256=raw_sha), "ARM_B_SHUF_L2"))

    # R5-14: Arm B oracle ceiling label strip.
    b_or = copy.deepcopy(raw)
    b_or["arm_b"]["models"]["qwen3_14b"]["nvfp4_g16"]["oracle_upper_bound"]["scope_label"] = "PRODUCTION"
    caught.append(_expect_fail(lambda: verify_and_derive_results(b_or, prereg_sha256=prereg_sha, raw_sha256=raw_sha), "ARM_B_ORA_LBL"))

    # R5-15: Arm C non-cancelling schedule (AAAABBBB instead of ABBABAAB).
    b_tm = copy.deepcopy(raw)
    b_tm["arm_c"]["thue_morse_schedule"] = "AAAABBBB"
    caught.append(_expect_fail(lambda: verify_and_derive_results(b_tm, prereg_sha256=prereg_sha, raw_sha256=raw_sha), "BAD_TM_SCHED"))

    # R5-16: Arm C Thue-Morse speedup tamper.
    b_sp = copy.deepcopy(raw)
    b_sp["arm_c"]["shapes"]["8192x14336"]["pairs"]["bf16_dstar_u64"]["speedup_x"] += 0.5
    caught.append(_expect_fail(lambda: verify_and_derive_results(b_sp, prereg_sha256=prereg_sha, raw_sha256=raw_sha), "TM_SP_PARITY"))

    # R5-17: Arm C NVML poll_fail > 0 fail-closed rejection.
    b_nv = copy.deepcopy(raw)
    b_nv["arm_c"]["shapes"]["8192x14336"]["pairs"]["bf16_dstar_u64"]["nvml_fused"]["poll_fail"] = 1
    caught.append(_expect_fail(lambda: verify_and_derive_results(b_nv, prereg_sha256=prereg_sha, raw_sha256=raw_sha), "NVML_POLL_FAIL"))

    # R5-18: Arm C NVML sample_count < 35 rejection.
    b_ns = copy.deepcopy(raw)
    b_ns["arm_c"]["shapes"]["8192x14336"]["pairs"]["bf16_dstar_u64"]["nvml_fused"]["sample_count"] = 20
    caught.append(_expect_fail(lambda: verify_and_derive_results(b_ns, prereg_sha256=prereg_sha, raw_sha256=raw_sha), "NVML_SAMPLES"))

    # R5-19: Kill-gate verdict whitewashing (flipping FALSIFIED -> PROMOTE).
    b_kg = copy.deepcopy(raw)
    b_kg["kill_gates"]["gates"]["G2_had163_vs_u64_block_split"] = "PROMOTE"
    caught.append(_expect_fail(lambda: verify_and_derive_results(b_kg, prereg_sha256=prereg_sha, raw_sha256=raw_sha), "GATE_PARITY"))

    # R5-20: Spend calculation drift tamper.
    b_us = copy.deepcopy(raw)
    b_us["meta"]["estimated_usd"] = 0.01
    caught.append(_expect_fail(lambda: verify_and_derive_results(b_us, prereg_sha256=prereg_sha, raw_sha256=raw_sha), "USD_PARITY"))

    # R5-21..24: REPORT.md disclaimer, table, and prose parity tampers.
    caught.append(_expect_fail(lambda: verify_report_parity(md_text.replace(DISCLAIMER, "redacted"), res), "REPORT_DISCLAIMER"))
    caught.append(_expect_fail(lambda: verify_report_parity(md_text.replace("| **`PROMOTE`** |", "| **`FALSIFIED`** |", 1), res), "REPORT_T0_VERDICT"))
    caught.append(_expect_fail(lambda: verify_report_parity(md_text.replace("[PRE-AUDIT / TEAM-OPEN]", "[AUDITED]"), res), "REPORT_TAG"))
    caught.append(_expect_fail(lambda: verify_report_parity(md_text.replace(f"${res['meta']['estimated_usd']:.4f}", "$9.9999"), res), "PROSE_USD"))

    return caught


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    parser = argparse.ArgumentParser(description="Deterministic offline verifier for Round 05 H200 bundle.")
    parser.add_argument("--build", action="store_true", help="Derive canonical results.json from round5_modal_raw.json.")
    parser.add_argument("--test", action="store_true", help="Run full verification plus R5 adversarial negative controls.")
    args = parser.parse_args(argv)

    prereg_sha = hashlib.sha256(_read_lf_utf8(PREREG_PATH).encode("utf-8")).hexdigest()
    raw_sha = hashlib.sha256(_read_lf_utf8(RAW_PATH).encode("utf-8")).hexdigest()
    raw = load_strict_json(RAW_PATH)
    derived = verify_and_derive_results(raw, prereg_sha256=prereg_sha, raw_sha256=raw_sha)

    if args.build:
        RESULTS_PATH.write_bytes(canonical_json_bytes(derived))

    stored_results = load_strict_json(RESULTS_PATH)
    require(strict_json_eq(derived, stored_results), "RESULTS_JSON_MISMATCH", "results.json differs from re-derived output")
    require(
        hashlib.sha256(canonical_json_bytes(derived)).hexdigest()
        == hashlib.sha256(RESULTS_PATH.read_bytes()).hexdigest(),
        "RESULTS_BYTES_MISMATCH",
        "results.json canonical byte SHA-256 mismatch",
    )

    md_text = _read_lf_utf8(REPORT_PATH)
    verify_report_parity(md_text, derived)

    out_summary: dict[str, Any] = {
        "status": "PASS",
        "schema_version": derived["schema_version"],
        "preregistration_sha256": prereg_sha,
        "raw_modal_sha256": raw_sha,
        "results_sha256": hashlib.sha256(RESULTS_PATH.read_bytes()).hexdigest(),
        "promoted_count": derived["kill_gates"]["promoted_count"],
        "total_gates": derived["kill_gates"]["total_gates"],
        "gates": derived["kill_gates"]["gates"],
        "nvml_records_verified": derived["arm_c"]["nvml_records_verified"],
        "report_tables_verified": 7,
    }

    if args.test:
        caught = run_r5_negative_controls(raw, derived, md_text)
        out_summary["r5_controls_passed"] = len(caught)
        out_summary["r5_control_codes"] = caught

    sys.stdout.write(json.dumps(out_summary, sort_keys=True, allow_nan=False, indent=2) + "\n")
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    wall_s = time.monotonic() - t0
    sys.stderr.write(f"[verify-r5] ok wall_s={wall_s:.4f} max_rss_kb={rss_kb}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
