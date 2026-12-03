#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic offline verifier (pure stdlib, 3x -I -B bit-identical) for Round 04 H200 bundle."""
from __future__ import annotations

import os

for _blas_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    if not os.environ.get(_blas_env):
        os.environ[_blas_env] = "1"

import argparse
import hashlib
import json
import math
import re
import resource
import statistics
import sys
import time
from pathlib import Path
from typing import Any, NoReturn

HERE = Path(__file__).resolve().parent
PREREG_PATH = HERE / "PREREGISTRATION.md"
RESULTS_PATH = HERE / "results.json"
REPORT_PATH = HERE / "REPORT.md"

HALO_PINNED_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_NUM_RE = re.compile(r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?", re.IGNORECASE)

ARM_A_MODELS = ("gemma4_26b_a4b", "qwen3_14b", "gemma4_31b")
ARM_BC_MODELS = ("qwen3_14b", "gemma4_31b")
ARM_A_OPERATORS = (
    "identity", "block_h4", "block_h16", "block_h64", "had163", "u64", "gsr64",
    "u64_shuffled_null", "u64_wrong_inv_r5",
)
ARM_A_QUANTIZERS = ("nvfp4_g16", "nvfp4_g64", "int4_g64")
ARM_C_METHODS = (
    "identity", "block_h16", "u64",
    "w_white_diag", "w_white_diag_u64", "w_white_diag_half_u64",
    "w_white_zca64", "w_white_zca64_u64", "w_white_zca64_opt", "w_white_zca64_opt_u64",
    "w_white_diag_shuffled_null", "w_white_zca64_opt_u64_wrong_inv_r5",
)
ARM_C_QUANTIZERS = ("nvfp4_g16", "nvfp4_g64")
KERNEL_SHAPES = ("5120x5120", "17408x5120", "5376x21504")
KERNEL_NAMES = (
    "triton_u64_kron", "triton_block_h64_kron", "triton_block_h16", "triton_had163",
    "pytorch_u64_factored", "pytorch_block_h64_dense", "pytorch_gsr64_dense",
)
DYADIC_OPS = ("identity", "block_h4", "block_h16", "block_h64", "had163", "u64")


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
    require(math.isfinite(val), "NON_FINITE_FLOAT", f"Non-finite float: {raw!r}")
    require(
        not (val == 0.0 and any(ch in raw for ch in "123456789")),
        "UNDERFLOW_FLOAT",
        f"Underflowed float: {raw!r}",
    )
    return val


def _reject_json_constant(raw: str) -> NoReturn:
    raise ValueError(f"INVALID_JSON_CONST: {raw!r}")


def _is_int(val: Any) -> bool:
    return type(val) is int


def _strict_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_strict_eq(a[k], b[k]) for k in a)
    return bool(a == b)


def _geomean(vals: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in vals) / float(len(vals)))


def _strip_md(cell: str) -> str:
    return cell.replace("**", "").replace("`", "").strip()


def _nums(cell: str) -> list[float]:
    return [float(m) for m in _NUM_RE.findall(_strip_md(cell).replace(",", ""))]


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
    """Parse results.json fail-closed (LF-only UTF-8, finite non-underflowing floats, unique keys)."""
    require(b"\r" not in raw_bytes, "CRLF_DETECTED", "CRLF detected in results.json")
    data = json.loads(
        raw_bytes.decode("utf-8"),
        object_pairs_hook=_reject_dup_keys,
        parse_float=_parse_float_finite,
        parse_constant=_reject_json_constant,
    )
    require(isinstance(data, dict), "ROOT_NOT_DICT", "Root JSON must be an object")
    return data


def _verify_nvml(nv: dict[str, Any], tag: str, *, expect_tokens: bool, expect_gb: bool) -> None:
    require(
        _is_int(nv["sample_count"])
        and _is_int(nv["poll_ok"])
        and _is_int(nv["poll_fail"])
        and _is_int(nv["thr_ok"])
        and _is_int(nv["thr_fail"])
        and _is_int(nv["steps"])
        and _is_int(nv["total_tokens"])
        and nv["steps"] > 0
        and nv["telemetry_complete"] is True
        and nv["backend"] == "pynvml"
        and nv["sample_count"] >= 35
        and nv["poll_fail"] == 0
        and nv["thr_fail"] == 0
        and nv["wall_s"] >= 1.9
        and nv["nvml_avg_power_w"] > 50.0
        and nv["disclaimer"] == DISCLAIMER,
        "NVML_INTEGRITY",
        f"NVML integrity failed for {tag}",
    )
    exp_w = nv["energy_joules"] / nv["wall_s"]
    exp_jps = nv["energy_joules"] / float(nv["steps"])
    exp_wh = nv["energy_joules"] / 3600.0
    require(
        math.isclose(nv["nvml_avg_power_w"], exp_w, rel_tol=0.0, abs_tol=0.02)
        and math.isclose(nv["joules_per_step"], exp_jps, rel_tol=0.0, abs_tol=6e-4)
        and math.isclose(nv["energy_wh_run"], exp_wh, rel_tol=0.0, abs_tol=2e-6),
        "NVML_PHYSICS",
        f"NVML energy/power mismatch for {tag}",
    )
    if expect_tokens:
        exp_tpj = float(nv["total_tokens"]) / nv["energy_joules"]
        require(
            nv["total_tokens"] > 0 and math.isclose(nv["tok_per_j"], exp_tpj, rel_tol=0.0, abs_tol=2e-2),
            "NVML_TOK_PER_J",
            f"NVML tok/J mismatch for {tag}",
        )
    if expect_gb:
        require(nv["gb_per_j"] > 0.0, "NVML_GB_PER_J", f"Non-positive gb_per_j for {tag}")


def verify_meta(data: dict[str, Any], prereg_bytes: bytes) -> None:
    require(b"\r" not in prereg_bytes, "PREREG_CRLF", "CRLF in PREREGISTRATION.md")
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    require(
        data["schema_version"] == "wc_opti_round04.v1"
        and data["halo_pinned_commit"] == HALO_PINNED_COMMIT
        and data["preregistration_sha256"] == prereg_sha,
        "META_PROVENANCE",
        "Schema, HALO commit, or preregistration SHA-256 mismatch",
    )
    meta = data["meta"]
    require(
        _is_int(meta["wall_cap_s"])
        and _is_int(meta["final_gpu_alloc_bytes"])
        and meta["local_gpu_used"] is False
        and meta["scale_volume_read_only"] is True
        and meta["offline_mode"] is True
        and meta["disclaimer"] == DISCLAIMER
        and meta["gpu_wall_s"] > 0.0
        and meta["gpu_wall_s"] <= float(meta["wall_cap_s"])
        and meta["estimated_usd"] > 0.0
        and meta["estimated_usd"] <= meta["spend_cap_usd"],
        "META_BUDGET_SCOPE",
        "Meta scope/budget/wall invariant failed",
    )
    exp_usd = meta["gpu_wall_s"] * meta["h200_hourly_usd"] / 3600.0
    require(
        math.isclose(meta["estimated_usd"], exp_usd, rel_tol=0.0, abs_tol=2e-4),
        "META_USD_MATH",
        f"estimated_usd={meta['estimated_usd']} != {exp_usd}",
    )


def verify_arm_a(data: dict[str, Any]) -> None:
    arm_a = data["arm_a"]
    ortho = arm_a["bf16_matrix_ortho_errors"]
    require(
        set(ortho.keys()) == set(DYADIC_OPS) | {"gsr64"}
        and all(ortho[k] == 0.0 for k in DYADIC_OPS)
        and ortho["gsr64"] > 1e-3,
        "ARM_A_ORTHO",
        "BF16 matrix orthogonality invariant failed",
    )

    models = arm_a["models"]
    require(set(models.keys()) == set(ARM_A_MODELS), "ARM_A_MODELS", "Arm A model set mismatch")
    for mk in ARM_A_MODELS:
        md = models[mk]
        mats = md["matrices"]
        require(
            _is_int(md["matrix_count"]) and md["matrix_count"] == 21 and len(mats) == 21,
            "ARM_A_MAT_COUNT",
            f"{mk} matrix count != 21",
        )
        sm = md["summary"]
        for op in ARM_A_OPERATORS:
            crs: list[float] = []
            kus: list[float] = []
            q_sq: dict[str, list[float]] = {q: [] for q in ARM_A_QUANTIZERS}
            q_rf: dict[str, list[float]] = {q: [] for q in ARM_A_QUANTIZERS}
            q_cd: dict[str, list[float]] = {q: [] for q in ARM_A_QUANTIZERS}
            for mat in mats.values():
                op_d = mat["operators"][op]
                crs.append(op_d["cr_peak"])
                kus.append(op_d["kurtosis"])
                for qn in ARM_A_QUANTIZERS:
                    qd = op_d["quantizers"][qn]
                    exp_sq = -20.0 * math.log10(qd["rel_frob_err"])
                    require(
                        math.isclose(qd["sqnr_db"], exp_sq, rel_tol=0.0, abs_tol=5e-3),
                        "ARM_A_SQNR_FROB",
                        f"{mk}/{op}/{qn} SQNR vs rel_frob mismatch",
                    )
                    q_sq[qn].append(qd["sqnr_db"])
                    q_rf[qn].append(qd["rel_frob_err"])
                    q_cd[qn].append(qd["cov_spectral_drift"])
            so = sm[op]
            require(
                math.isclose(so["mean_cr_peak"], statistics.mean(crs), rel_tol=0.0, abs_tol=2e-5)
                and math.isclose(so["mean_kurtosis"], statistics.mean(kus), rel_tol=0.0, abs_tol=2e-5),
                "ARM_A_DIST_MEAN",
                f"{mk}/{op} mean cr_peak/kurtosis mismatch",
            )
            for qn in ARM_A_QUANTIZERS:
                sq_s = so["quantizers"][qn]
                require(
                    math.isclose(sq_s["mean_sqnr_db"], statistics.mean(q_sq[qn]), rel_tol=0.0, abs_tol=2e-5)
                    and math.isclose(sq_s["mean_rel_frob_err"], statistics.mean(q_rf[qn]), rel_tol=0.0, abs_tol=2e-5)
                    and math.isclose(sq_s["mean_cov_spectral_drift"], statistics.mean(q_cd[qn]), rel_tol=0.0, abs_tol=2e-5),
                    "ARM_A_Q_MEAN",
                    f"{mk}/{op}/{qn} summary mean mismatch",
                )

    kb = arm_a["h200_kernel_benchmarks"]
    kp = kb["parity"]
    require(kp["all_finite"] is True and kp["triton_vs_dense_bf16_max_abs"] == 0.0, "KERNEL_PARITY", "Kernel parity failed")
    sp_list: list[float] = []
    h16_list: list[float] = []
    for slug in KERNEL_SHAPES:
        sd = kb["shapes"][slug]
        rw = sd["rw_bytes"]
        for kname in KERNEL_NAMES:
            kv = sd["kernels"][kname]
            exp_gbs = (float(rw) / 1e9) / (kv["median_ms"] / 1000.0)
            require(math.isclose(kv["gb_per_s"], exp_gbs, rel_tol=0.0, abs_tol=0.2), "KERNEL_GBS", f"{slug}/{kname} GB/s mismatch")
            _verify_nvml(kv["nvml"], f"kernel:{slug}/{kname}", expect_tokens=False, expect_gb=True)
        t_u64 = sd["kernels"]["triton_u64_kron"]["median_ms"]
        t_gsr = sd["kernels"]["pytorch_gsr64_dense"]["median_ms"]
        t_h16 = sd["kernels"]["triton_block_h16"]["median_ms"]
        sp = t_gsr / t_u64
        rat = t_u64 / t_h16
        require(
            math.isclose(sd["u64_vs_gsr64_speedup_x"], sp, rel_tol=0.0, abs_tol=2e-3)
            and math.isclose(sd["u64_vs_block_h16_latency_ratio"], rat, rel_tol=0.0, abs_tol=2e-3),
            "KERNEL_RATIOS",
            f"{slug} kernel ratio mismatch",
        )
        sp_list.append(sp)
        h16_list.append(rat)
    require(
        math.isclose(kb["geomean_u64_vs_gsr64_speedup_x"], _geomean(sp_list), rel_tol=0.0, abs_tol=2e-3)
        and math.isclose(kb["max_u64_vs_block_h16_latency_ratio"], max(h16_list), rel_tol=0.0, abs_tol=2e-3),
        "KERNEL_GEOMEAN",
        "Kernel geomean/max ratio mismatch",
    )


def verify_arm_b(data: dict[str, Any]) -> None:
    models = data["arm_b"]["models"]
    require(set(models.keys()) == set(ARM_BC_MODELS), "ARM_B_MODELS", "Arm B model set mismatch")
    for mk in ARM_BC_MODELS:
        mb = models[mk]
        n_blk = mb["n_blocks"]
        require(_is_int(n_blk) and n_blk == 32768, "ARM_B_NBLOCKS", f"{mk} n_blocks != 32768")
        um = mb["unclipped_rate_matched"]
        for lat in ("bw16_int", "lambda_a_rm14", "z16_scalar"):
            lv = um[lat]
            exp_diff = abs(lv["sqnr_db_orig"] - lv["sqnr_db_q16"])
            require(
                math.isclose(lv["abs_sqnr_diff_db"], exp_diff, rel_tol=0.0, abs_tol=1e-7),
                "ARM_B_Q16_DIFF",
                f"{mk}/{lat} abs_sqnr_diff_db mismatch",
            )
            if lat != "z16_scalar":
                for side in ("membership_orig", "membership_q16"):
                    mm = lv[side]
                    require(
                        _is_int(mm["valid_count"])
                        and mm["valid_count"] == n_blk
                        and mm["non_integer_count"] == 0
                        and mm["bad_rm14_coset_count"] == 0
                        and mm["bad_d16_parity_count"] == 0,
                        "ARM_B_MEMBERSHIP",
                        f"{mk}/{lat}/{side} lattice membership failed",
                    )
        exp_g_rm = um["bw16_int"]["sqnr_db_orig"] - um["lambda_a_rm14"]["sqnr_db_orig"]
        exp_g_z = um["bw16_int"]["sqnr_db_orig"] - um["z16_scalar"]["sqnr_db_orig"]
        require(
            math.isclose(mb["bw16_gain_over_rm14_db"], exp_g_rm, rel_tol=0.0, abs_tol=2e-5)
            and math.isclose(mb["bw16_gain_over_z16_db"], exp_g_z, rel_tol=0.0, abs_tol=2e-5),
            "ARM_B_GAINS",
            f"{mk} lattice gain mismatch",
        )


def verify_arm_c(data: dict[str, Any]) -> None:
    arm_c = data["arm_c"]
    require(
        _is_int(arm_c["cal_prompt_count"])
        and _is_int(arm_c["test_prompt_count"])
        and arm_c["cal_prompt_count"] == 16
        and arm_c["test_prompt_count"] == 8
        and bool(_HEX64_RE.match(arm_c["cal_prompts_sha256"]))
        and bool(_HEX64_RE.match(arm_c["test_prompts_sha256"]))
        and arm_c["cal_prompts_sha256"] != arm_c["test_prompts_sha256"],
        "ARM_C_PROMPTS",
        "Arm C prompt split integrity failed",
    )
    models = arm_c["models"]
    require(set(models.keys()) == set(ARM_BC_MODELS), "ARM_C_MODELS", "Arm C model set mismatch")
    for mk in ARM_BC_MODELS:
        mc = models[mk]
        projs = mc["projections"]
        exp_bos = None if mk == "qwen3_14b" else 2
        require(
            _is_int(mc["projection_count"])
            and mc["projection_count"] == 12
            and len(projs) == 12
            and mc["bos_token_id"] == exp_bos,
            "ARM_C_SHAPE_BOS",
            f"{mk} projection count or BOS contract mismatch",
        )
        sm = mc["summary"]
        for mn in ARM_C_METHODS:
            for qn in ARM_C_QUANTIZERS:
                l2s = [p["methods"][mn][qn]["rel_out_l2"] for p in projs.values()]
                sqs = [p["methods"][mn][qn]["out_sqnr_db"] for p in projs.values()]
                require(
                    math.isclose(sm[mn][qn]["mean_rel_out_l2"], statistics.mean(l2s), rel_tol=0.0, abs_tol=2e-5)
                    and math.isclose(sm[mn][qn]["mean_out_sqnr_db"], statistics.mean(sqs), rel_tol=0.0, abs_tol=2e-5),
                    "ARM_C_MEAN",
                    f"{mk}/{mn}/{qn} summary mean mismatch",
                )


def verify_arm_d(data: dict[str, Any]) -> None:
    ad = data["arm_d"]
    auds = ad["mxfp8_row0_audits"]
    require(
        _is_int(ad["nvfp4_bank_count"])
        and _is_int(ad["mxfp8_bank_count"])
        and ad["nvfp4_bank_count"] == 40
        and ad["mxfp8_bank_count"] == 8
        and len(auds) == 8,
        "ARM_D_BANK_COUNTS",
        "Arm D bank counts mismatch",
    )
    for bname, au in auds.items():
        require(
            au["passed"] is True
            and au["full_128e_bit_exact_vs_stock_halo"] is True
            and au["row0_ref_max_abs"] == 0.0
            and au["boundary_tile_max_abs"] == 0.0
            and len(au["failure_codes"]) == 0,
            "ARM_D_MXFP8_AUDIT",
            f"mxfp8 audit failed on {bname}",
        )

    r5 = ad["mxfp8_r5_fault_injection_gpu"]
    rederived_caught = sum(1 for f in r5["faults"].values() if f["caught"] is True)
    require(
        _is_int(r5["caught_count"])
        and r5["total_faults"] == 6
        and r5["caught_count"] == 6
        and rederived_caught == 6,
        "ARM_D_R5_FAULTS",
        "Arm D mxfp8 R5 fault count mismatch",
    )

    k1 = ad["mxfp8_k1152_single_dequant"]
    exp_sp = k1["stock_eager"]["median_ms"] / k1["k128_triton"]["median_ms"]
    require(
        k1["bit_exact_delta0"] is True
        and _is_int(k1["stock_eager_warnings"])
        and _is_int(k1["k128_eager_warnings"])
        and k1["stock_eager_warnings"] >= 1
        and k1["k128_eager_warnings"] == 0
        and math.isclose(k1["speedup_x"], exp_sp, rel_tol=0.0, abs_tol=2e-3),
        "ARM_D_K1152",
        "Arm D mxfp8 K=1152 single-dequant invariant failed",
    )
    for tag in ("stock_eager", "k128_triton", "k2304_triton_ref"):
        _verify_nvml(k1[tag]["nvml"], f"mxfp8:{tag}", expect_tokens=False, expect_gb=True)

    l24 = ad["full_24l_steady_nvml_lifecycle"]
    base_ms = l24["stock_uncached_k256_eager"]["dequant_wall_ms"]
    for tag in ("stock_uncached_k256_eager", "uncached_k128_only", "p2a_kirchhoff_24g_k128_steady"):
        entry = l24[tag]
        require(
            math.isclose(entry["speedup_vs_stock_x"], base_ms / entry["dequant_wall_ms"], rel_tol=0.0, abs_tol=2e-3),
            "ARM_D_24L_SPEEDUP",
            f"24L speedup mismatch for {tag}",
        )
        _verify_nvml(entry["nvml_steady"], f"24l:{tag}", expect_tokens=True, expect_gb=False)

    st_d = l24["p2a_kirchhoff_24g_k128_steady"]["per_pass_cache_deltas"]
    require(
        st_d["tier1_hits"] + st_d["tier0_hits"] + st_d["misses"] == 288
        and st_d["misses"] == l24["p2a_kirchhoff_24g_k128_steady"]["actual_dequants_per_pass"]
        and st_d["evictions"] == 0
        and st_d["max_inter_layer_tier0_bytes"] == 0,
        "ARM_D_24L_CACHE",
        "24L Kirchhoff cache per-pass delta invariant failed",
    )


def rederive_kill_gates(data: dict[str, Any]) -> dict[str, Any]:
    """Independently re-derive all 7 preregistered kill gates G1..G7 from verified metrics."""
    arm_a = data["arm_a"]
    arm_b = data["arm_b"]
    arm_c = data["arm_c"]
    arm_d = data["arm_d"]
    meta = data["meta"]
    ortho = arm_a["bf16_matrix_ortho_errors"]

    # G1
    g1_ok = ortho["u64"] == 0.0
    for mk in ARM_A_MODELS:
        sm = arm_a["models"][mk]["summary"]
        for qn in ("int4_g64", "nvfp4_g64"):
            u_sq = sm["u64"]["quantizers"][qn]["mean_sqnr_db"]
            g1_ok = g1_ok and all(u_sq > sm[b]["quantizers"][qn]["mean_sqnr_db"] for b in ("identity", "block_h4", "block_h16", "had163"))
            g1_ok = g1_ok and (sm["u64"]["quantizers"][qn]["mean_cov_spectral_drift"] < sm["identity"]["quantizers"][qn]["mean_cov_spectral_drift"])
        g1_ok = g1_ok and all(sm["u64"]["mean_cr_peak"] < sm[b]["mean_cr_peak"] for b in ("identity", "block_h4", "block_h16", "had163"))
        g1_ok = g1_ok and (sm["u64"]["quantizers"]["nvfp4_g16"]["mean_sqnr_db"] >= sm["identity"]["quantizers"]["nvfp4_g16"]["mean_sqnr_db"])

    # G2
    g2_ok = all(ortho[k] == 0.0 for k in DYADIC_OPS) and (ortho["gsr64"] > 1e-3)
    for mk in ARM_A_MODELS:
        sm = arm_a["models"][mk]["summary"]
        for qn in ARM_A_QUANTIZERS:
            u_sq = sm["u64"]["quantizers"][qn]["mean_sqnr_db"]
            bad_sq = sm["u64_wrong_inv_r5"]["quantizers"][qn]["mean_sqnr_db"]
            g2_ok = g2_ok and ((u_sq - bad_sq) >= 15.0) and (bad_sq < 5.0)

    # G3
    kb = arm_a["h200_kernel_benchmarks"]
    kp = kb["parity"]
    g3_ok = (
        kp["triton_vs_dense_f32_max_abs"] <= 2e-2
        and kb["geomean_u64_vs_gsr64_speedup_x"] >= 1.25
        and kb["max_u64_vs_block_h16_latency_ratio"] <= 1.35
        and kb["shapes"]["5376x21504"]["kernels"]["triton_u64_kron"]["gb_per_s"] > 1000.0
    )

    # G4
    g4_ok = all(
        arm_b["models"][mk]["bw16_gain_over_rm14_db"] >= 0.030
        and arm_b["models"][mk]["paired_z_bw16_vs_rm14"] >= 5.0
        and arm_b["models"][mk]["bw16_gain_over_z16_db"] >= 0.70
        for mk in ARM_BC_MODELS
    )

    # G5
    g5_ok = all(
        arm_b["models"][mk]["unclipped_rate_matched"]["bw16_int"]["abs_sqnr_diff_db"] <= 1e-9
        and arm_b["models"][mk]["unclipped_rate_matched"]["bw16_int"]["max_block_rel_err_diff"] <= 1e-9
        and arm_b["models"][mk]["unclipped_rate_matched"]["bw16_int"]["broken_block_fraction_1e6"] == 0.0
        and arm_b["models"][mk]["unclipped_rate_matched"]["lambda_a_rm14"]["abs_sqnr_diff_db"] > 1e-6
        and arm_b["models"][mk]["unclipped_rate_matched"]["lambda_a_rm14"]["mean_block_rel_err_diff"] >= 1e-3
        and arm_b["models"][mk]["unclipped_rate_matched"]["lambda_a_rm14"]["broken_block_fraction_1e6"] >= 0.50
        for mk in ARM_BC_MODELS
    )

    # G6
    g6_ok = True
    for mk in ARM_BC_MODELS:
        sc = arm_c["models"][mk]["summary"]
        for qn in ARM_C_QUANTIZERS:
            cand = sc["w_white_zca64_opt_u64"][qn]["mean_rel_out_l2"]
            g6_ok = g6_ok and all(cand < sc[b][qn]["mean_rel_out_l2"] for b in ("u64", "w_white_zca64_opt", "block_h16"))
            if mk == "qwen3_14b":
                h16 = sc["block_h16"][qn]["mean_rel_out_l2"]
                g6_ok = g6_ok and ((h16 - cand) / h16 >= 0.05)
            g6_ok = g6_ok and (sc["w_white_zca64_opt_u64_wrong_inv_r5"][qn]["mean_rel_out_l2"] > 0.50)
            g6_ok = g6_ok and (sc["w_white_diag_shuffled_null"][qn]["mean_rel_out_l2"] > sc["w_white_diag_half_u64"][qn]["mean_rel_out_l2"])

    # G7
    g7_ok = (
        arm_d["mxfp8_k1152_single_dequant"]["speedup_x"] >= 2.5
        and meta["estimated_usd"] <= 2.50
        and meta["gpu_wall_s"] <= 1500.0
    )

    gates = {
        "G1_arm_a_u64_accuracy_cov": "PROMOTE" if g1_ok else "FALSIFIED",
        "G2_arm_a_ortho_and_r5_wrong_inv": "PROMOTE" if g2_ok else "FALSIFIED",
        "G3_arm_a_h200_triton_speed": "PROMOTE" if g3_ok else "FALSIFIED",
        "G4_arm_b_bw16_lattice_gain": "PROMOTE" if g4_ok else "FALSIFIED",
        "G5_arm_b_q16_automorphism": "PROMOTE" if g5_ok else "FALSIFIED",
        "G6_arm_c_w_white_u64_layer_mse": "PROMOTE" if g6_ok else "FALSIFIED",
        "G7_arm_d_mxfp8_and_steady_nvml": "PROMOTE" if g7_ok else "FALSIFIED",
    }
    promoted = sum(1 for v in gates.values() if v == "PROMOTE")
    return {
        "gates": gates,
        "promoted_count": promoted,
        "total_gates": len(gates),
        "overall_status": "ALL_PROMOTED" if promoted == len(gates) else "MIXED_PARTIAL_FALSIFICATION",
    }


def verify_report_parity(data: dict[str, Any], report_bytes: bytes) -> None:
    require(b"\r" not in report_bytes, "REPORT_CRLF", "CRLF detected in REPORT.md")
    txt = report_bytes.decode("utf-8")
    tables = _parse_md_tables(txt)
    require(len(tables) == 7, "REPORT_TABLE_COUNT", f"Expected 7 tables in REPORT.md, got {len(tables)}")

    # Table 1: Kill-gate ledger (7 rows)
    t_kg = tables[1][1:]
    require(len(t_kg) == 7, "REPORT_KG_ROWS", f"Expected 7 kill-gate rows, got {len(t_kg)}")
    for row in t_kg:
        gkey = _strip_md(row[0])
        verdict = _strip_md(row[2])
        require(data["kill_gates"]["gates"][gkey] == verdict, "REPORT_KG_PARITY", f"Kill-gate mismatch on {gkey}")

    # Table 2: Arm A summary (27 rows)
    t_a = tables[2][1:]
    require(len(t_a) == 27, "REPORT_A_ROWS", f"Expected 27 Arm A rows, got {len(t_a)}")
    for row in t_a:
        mk, op = _strip_md(row[0]), _strip_md(row[1])
        so = data["arm_a"]["models"][mk]["summary"][op]
        require(
            math.isclose(_nums(row[2])[0], so["mean_cr_peak"], rel_tol=0.0, abs_tol=2e-4)
            and math.isclose(_nums(row[3])[0], so["mean_kurtosis"], rel_tol=0.0, abs_tol=2e-4)
            and math.isclose(_nums(row[4])[0], so["quantizers"]["nvfp4_g16"]["mean_sqnr_db"], rel_tol=0.0, abs_tol=2e-4)
            and math.isclose(_nums(row[6])[0], so["quantizers"]["nvfp4_g64"]["mean_sqnr_db"], rel_tol=0.0, abs_tol=2e-4)
            and math.isclose(_nums(row[8])[0], so["quantizers"]["int4_g64"]["mean_sqnr_db"], rel_tol=0.0, abs_tol=2e-4),
            "REPORT_A_PARITY",
            f"Arm A table mismatch on {mk}/{op}",
        )

    # Table 3: Arm A H200 kernels (21 rows)
    t_k = tables[3][1:]
    require(len(t_k) == 21, "REPORT_K_ROWS", f"Expected 21 kernel rows, got {len(t_k)}")
    for row in t_k:
        slug, kname = _strip_md(row[0]), _strip_md(row[1])
        kv = data["arm_a"]["h200_kernel_benchmarks"]["shapes"][slug]["kernels"][kname]
        require(
            math.isclose(_nums(row[2])[0], kv["median_ms"], rel_tol=0.0, abs_tol=2e-5)
            and math.isclose(_nums(row[3])[0], kv["gb_per_s"], rel_tol=0.0, abs_tol=2e-2)
            and math.isclose(_nums(row[4])[0], kv["nvml"]["nvml_avg_power_w"], rel_tol=0.0, abs_tol=2e-2)
            and int(_nums(row[5])[0]) == kv["nvml"]["sample_count"],
            "REPORT_K_PARITY",
            f"Kernel table mismatch on {slug}/{kname}",
        )

    # Table 4: Arm B lattice & Q_16 (6 rows)
    t_b = tables[4][1:]
    require(len(t_b) == 6, "REPORT_B_ROWS", f"Expected 6 Arm B rows, got {len(t_b)}")
    for row in t_b:
        mk, lat = _strip_md(row[0]), _strip_md(row[1])
        lv = data["arm_b"]["models"][mk]["unclipped_rate_matched"][lat]
        require(
            math.isclose(_nums(row[2])[0], lv["sqnr_db_orig"], rel_tol=0.0, abs_tol=2e-6)
            and math.isclose(_nums(row[3])[0], lv["sqnr_db_q16"], rel_tol=0.0, abs_tol=2e-6)
            and math.isclose(_nums(row[7])[0], lv["broken_block_fraction_1e6"] * 100.0, rel_tol=0.0, abs_tol=2e-2),
            "REPORT_B_PARITY",
            f"Arm B table mismatch on {mk}/{lat}",
        )

    # Table 5: Arm C W_white (24 rows)
    t_c = tables[5][1:]
    require(len(t_c) == 24, "REPORT_C_ROWS", f"Expected 24 Arm C rows, got {len(t_c)}")
    for row in t_c:
        mk, mn = _strip_md(row[0]), _strip_md(row[1])
        sm = data["arm_c"]["models"][mk]["summary"][mn]
        require(
            math.isclose(_nums(row[2])[0], sm["nvfp4_g16"]["mean_rel_out_l2"], rel_tol=0.0, abs_tol=2e-6)
            and math.isclose(_nums(row[4])[0], sm["nvfp4_g64"]["mean_rel_out_l2"], rel_tol=0.0, abs_tol=2e-6),
            "REPORT_C_PARITY",
            f"Arm C table mismatch on {mk}/{mn}",
        )

    # Table 6: Arm D mxfp8 & 24L steady NVML (6 rows)
    t_d = tables[6][1:]
    require(len(t_d) == 6, "REPORT_D_ROWS", f"Expected 6 Arm D rows, got {len(t_d)}")
    k1 = data["arm_d"]["mxfp8_k1152_single_dequant"]
    l24 = data["arm_d"]["full_24l_steady_nvml_lifecycle"]
    d_lookup = {
        "mxfp8_k1152_stock_eager": (k1["stock_eager"]["median_ms"], k1["stock_eager"]["nvml"]["nvml_avg_power_w"], k1["stock_eager"]["nvml"]["sample_count"]),
        "mxfp8_k1152_k128_triton": (k1["k128_triton"]["median_ms"], k1["k128_triton"]["nvml"]["nvml_avg_power_w"], k1["k128_triton"]["nvml"]["sample_count"]),
        "mxfp8_k2304_triton_ref": (k1["k2304_triton_ref"]["median_ms"], k1["k2304_triton_ref"]["nvml"]["nvml_avg_power_w"], k1["k2304_triton_ref"]["nvml"]["sample_count"]),
        "24l_stock_uncached_k256_eager": (l24["stock_uncached_k256_eager"]["dequant_wall_ms"], l24["stock_uncached_k256_eager"]["nvml_steady"]["nvml_avg_power_w"], l24["stock_uncached_k256_eager"]["nvml_steady"]["sample_count"]),
        "24l_uncached_k128_only": (l24["uncached_k128_only"]["dequant_wall_ms"], l24["uncached_k128_only"]["nvml_steady"]["nvml_avg_power_w"], l24["uncached_k128_only"]["nvml_steady"]["sample_count"]),
        "24l_p2a_kirchhoff_24g_k128_steady": (l24["p2a_kirchhoff_24g_k128_steady"]["dequant_wall_ms"], l24["p2a_kirchhoff_24g_k128_steady"]["nvml_steady"]["nvml_avg_power_w"], l24["p2a_kirchhoff_24g_k128_steady"]["nvml_steady"]["sample_count"]),
    }
    for row in t_d:
        lbl = _strip_md(row[0])
        exp_ms, exp_w, exp_n = d_lookup[lbl]
        require(
            math.isclose(_nums(row[1])[0], exp_ms, rel_tol=0.0, abs_tol=2e-3)
            and math.isclose(_nums(row[3])[0], exp_w, rel_tol=0.0, abs_tol=2e-2)
            and int(_nums(row[5])[0]) == exp_n,
            "REPORT_D_PARITY",
            f"Arm D table mismatch on {lbl}",
        )

    require(
        DISCLAIMER in txt
        and data["preregistration_sha256"] in txt
        and f"${data['meta']['estimated_usd']:.4f}" in txt,
        "REPORT_NEEDLES",
        "Missing disclaimer, prereg SHA-256, or spend ledger in REPORT.md",
    )


def verify_bundle(results_bytes: bytes, prereg_bytes: bytes, report_bytes: bytes) -> dict[str, Any]:
    """Run complete fail-closed verification across results.json, PREREGISTRATION.md, and REPORT.md."""
    data = parse_results_bytes(results_bytes)
    verify_meta(data, prereg_bytes)
    verify_arm_a(data)
    verify_arm_b(data)
    verify_arm_c(data)
    verify_arm_d(data)
    rederived_kg = rederive_kill_gates(data)
    require(_strict_eq(rederived_kg, data["kill_gates"]), "KILL_GATE_MISMATCH", "Kill-gate re-derivation mismatch")
    verify_report_parity(data, report_bytes)
    return {
        "schema_version": data["schema_version"],
        "preregistration_sha256": data["preregistration_sha256"],
        "results_sha256": hashlib.sha256(results_bytes).hexdigest(),
        "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "gpu_wall_s": data["meta"]["gpu_wall_s"],
        "estimated_usd": data["meta"]["estimated_usd"],
        "kill_gates": rederived_kg,
        "engineering_integrity_passed": True,
    }


def _peak_rss_mib() -> float:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return float(int(line.split()[1])) / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    parser = argparse.ArgumentParser(description="Round 04 deterministic offline verifier.")
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--prereg", type=Path, default=PREREG_PATH)
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    args = parser.parse_args(argv)

    summary = verify_bundle(args.results.read_bytes(), args.prereg.read_bytes(), args.report.read_bytes())
    print(json.dumps(summary, sort_keys=True, indent=2))
    print(f"[verify] wall_s={time.monotonic()-t0:.4f} peak_rss_mib={_peak_rss_mib():.2f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
