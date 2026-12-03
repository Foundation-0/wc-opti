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
EXPECTED_CAL_PROMPTS_SHA256 = "5b87552468e3874353612a3019e8e0a5d7daa12aadceb3253fe2c27c2d22b9dd"
EXPECTED_TEST_PROMPTS_SHA256 = "7d5dc03d355677a821c1339bb1bf7362a42812a6e90da0c52f2f92da90535793"
MAX_FINAL_GPU_ALLOC_BYTES = 67108864  # 64 MiB persistent cuBLAS workspace ceiling
MAX_ARM_D_TEARDOWN_BYTES = 2147483648  # 2 GiB frame-local teardown ceiling (vs 14.6 GiB Inkling-2-Mini)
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
    require(
        not (val == 0.0 and math.copysign(1.0, val) == -1.0),
        "NEG_ZERO_FLOAT",
        f"Negative zero float: {raw!r}",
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
        and 0 <= meta["final_gpu_alloc_bytes"] <= MAX_FINAL_GPU_ALLOC_BYTES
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
        rt = md["bf16_mid_q_proj_roundtrip"]
        require(
            set(rt.keys()) == set(DYADIC_OPS) | {"gsr64"}
            and rt["identity"] == 0.0
            and all(0.0 < rt[k] < rt["gsr64"] for k in ("block_h4", "block_h16", "block_h64", "had163", "u64"))
            and (rt["gsr64"] / rt["u64"]) >= 1.5,
            "ARM_A_BF16_RT",
            f"{mk} bf16_mid_q_proj_roundtrip invariant failed",
        )
        require(
            _is_int(md["post_teardown_alloc_bytes"]) and md["post_teardown_alloc_bytes"] >= 0,
            "ARM_A_TEARDOWN",
            f"{mk} invalid post_teardown_alloc_bytes",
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


def verify_arm_b(data: dict[str, Any]) -> str:
    models = data["arm_b"]["models"]
    require(set(models.keys()) == set(ARM_BC_MODELS), "ARM_B_MODELS", "Arm B model set mismatch")
    all_suff = True
    for mk in ARM_BC_MODELS:
        mb = models[mk]
        n_blk = mb["n_blocks"]
        require(
            _is_int(n_blk) and n_blk == 32768 and mb["c_rate"] == 4.0,
            "ARM_B_NBLOCKS",
            f"{mk} n_blocks != 32768 or c_rate != 4.0",
        )
        require(
            0.0 <= mb["max_q16_rms_diff"] <= 1e-12
            and mb["sig_pow_orig"] > 0.0
            and math.isclose(mb["sig_pow_orig"], mb["sig_pow_q16"], rel_tol=0.0, abs_tol=1e-6),
            "ARM_B_Q16_ISOMETRY",
            f"{mk} Q_16 RMS/Parseval energy conservation failed",
        )
        um = mb["unclipped_rate_matched"]
        require(
            set(um.keys()) == {"bw16_int", "lambda_a_rm14", "z16_scalar"},
            "ARM_B_LATTICES",
            f"{mk} lattice set mismatch",
        )
        for lat in ("bw16_int", "lambda_a_rm14", "z16_scalar"):
            lv = um[lat]
            exp_diff = abs(lv["sqnr_db_orig"] - lv["sqnr_db_q16"])
            require(
                math.isclose(lv["abs_sqnr_diff_db"], exp_diff, rel_tol=0.0, abs_tol=1e-7),
                "ARM_B_Q16_DIFF",
                f"{mk}/{lat} abs_sqnr_diff_db mismatch",
            )
            max_d = lv["max_block_rel_err_diff"]
            mean_d = lv["mean_block_rel_err_diff"]
            frac = lv["broken_block_fraction_1e6"]
            grid_k = round(frac * n_blk)
            require(
                0.0 <= mean_d <= max_d
                and 0.0 <= frac <= 1.0
                and math.isclose(frac, float(grid_k) / float(n_blk), rel_tol=0.0, abs_tol=1e-6)
                and mean_d >= frac * 1e-6
                and mean_d <= frac * max_d + (1.0 - frac) * 1e-6
                and ((max_d <= 1e-6 and frac == 0.0) or (max_d > 1e-6 and grid_k >= 1)),
                "ARM_B_SYM_BOUNDS",
                f"{mk}/{lat} symmetry distribution inequality violated",
            )
            if lat != "z16_scalar":
                for side in ("membership_orig", "membership_q16"):
                    mm = lv[side]
                    require(
                        _is_int(mm["n_points"])
                        and _is_int(mm["valid_count"])
                        and _is_int(mm["non_integer_count"])
                        and _is_int(mm["bad_rm14_coset_count"])
                        and _is_int(mm["bad_d16_parity_count"])
                        and mm["n_points"] == n_blk
                        and mm["valid_count"] == n_blk
                        and mm["non_integer_count"] == 0
                        and mm["bad_rm14_coset_count"] == 0
                        and mm["bad_d16_parity_count"] == 0,
                        "ARM_B_MEMBERSHIP",
                        f"{mk}/{lat}/{side} lattice membership failed",
                    )
            if "broken_block_count_1e6" in lv:
                bc = lv["broken_block_count_1e6"]
                require(
                    _is_int(bc)
                    and 0 <= bc <= n_blk
                    and math.isclose(frac, float(bc) / float(n_blk), rel_tol=0.0, abs_tol=1e-6)
                    and math.isclose(mean_d, lv["rel_err_diff_sum"] / float(n_blk), rel_tol=0.0, abs_tol=1e-12)
                    and math.isclose(
                        lv["sqnr_db_orig"],
                        10.0 * math.log10(mb["sig_pow_orig"] / lv["err_pow_orig"]),
                        rel_tol=0.0,
                        abs_tol=1e-4,
                    )
                    and math.isclose(
                        lv["sqnr_db_q16"],
                        10.0 * math.log10(mb["sig_pow_q16"] / lv["err_pow_q16"]),
                        rel_tol=0.0,
                        abs_tol=1e-4,
                    ),
                    "ARM_B_SUFF_STATS",
                    f"{mk}/{lat} sufficient-stat rederivation mismatch",
                )
            else:
                all_suff = False
        z16 = um["z16_scalar"]
        require(
            z16["sqnr_db_orig"] < um["lambda_a_rm14"]["sqnr_db_orig"] < um["bw16_int"]["sqnr_db_orig"]
            and z16["broken_block_fraction_1e6"] >= 0.90
            and z16["mean_block_rel_err_diff"] >= 1e-3,
            "ARM_B_Z16_BOUNDS",
            f"{mk} z16_scalar baseline bounds violated",
        )
        clip = mb["clipped_4bit_comparison"]
        require(
            set(clip.keys()) == {"bw16_int_clipped", "lambda_a_rm14_clipped", "nvfp4_g16"}
            and clip["bw16_int_clipped"]["sqnr_db_orig"] > clip["lambda_a_rm14_clipped"]["sqnr_db_orig"] > clip["nvfp4_g16"]["sqnr_db_orig"] > 0.0
            and clip["bw16_int_clipped"]["sqnr_db_q16"] > clip["lambda_a_rm14_clipped"]["sqnr_db_q16"] > clip["nvfp4_g16"]["sqnr_db_q16"] > 0.0
            and math.isclose(
                clip["nvfp4_g16"]["abs_sqnr_diff_db"],
                abs(clip["nvfp4_g16"]["sqnr_db_orig"] - clip["nvfp4_g16"]["sqnr_db_q16"]),
                rel_tol=0.0,
                abs_tol=2e-6,
            ),
            "ARM_B_CLIPPED",
            f"{mk} clipped_4bit_comparison invariant failed",
        )
        exp_g_rm = um["bw16_int"]["sqnr_db_orig"] - um["lambda_a_rm14"]["sqnr_db_orig"]
        exp_g_z = um["bw16_int"]["sqnr_db_orig"] - um["z16_scalar"]["sqnr_db_orig"]
        require(
            math.isclose(mb["bw16_gain_over_rm14_db"], exp_g_rm, rel_tol=0.0, abs_tol=2e-5)
            and math.isclose(mb["bw16_gain_over_z16_db"], exp_g_z, rel_tol=0.0, abs_tol=2e-5)
            and ((mb["bw16_gain_over_rm14_db"] > 0.0) == (mb["paired_z_bw16_vs_rm14"] > 0.0)),
            "ARM_B_GAINS",
            f"{mk} lattice gain or paired_z sign mismatch",
        )
        if "paired_delta_stats" in mb:
            ps = mb["paired_delta_stats"]
            n_p = ps["n"]
            mean_p = ps["sum"] / float(n_p)
            var_p = (ps["sum_sq"] - float(n_p) * mean_p * mean_p) / float(n_p - 1)
            require(
                _is_int(n_p)
                and n_p == n_blk
                and var_p > 0.0
                and math.isclose(ps["mean"], mean_p, rel_tol=0.0, abs_tol=1e-12)
                and math.isclose(ps["std_unbiased"], math.sqrt(var_p), rel_tol=0.0, abs_tol=1e-12)
                and math.isclose(
                    mb["paired_z_bw16_vs_rm14"],
                    mean_p / (math.sqrt(var_p) / math.sqrt(float(n_p))),
                    rel_tol=0.0,
                    abs_tol=2e-3,
                ),
                "ARM_B_PAIRED_Z_STATS",
                f"{mk} paired_z sufficient-stat rederivation mismatch",
            )
        else:
            all_suff = False
    return (
        "sufficient_stats_rederived"
        if all_suff
        else "summary_identities_and_inequalities_only_no_raw_32768_block_vectors"
    )


def verify_arm_c(data: dict[str, Any]) -> None:
    arm_c = data["arm_c"]
    require(
        _is_int(arm_c["cal_prompt_count"])
        and _is_int(arm_c["test_prompt_count"])
        and arm_c["cal_prompt_count"] == 16
        and arm_c["test_prompt_count"] == 8
        and arm_c["cal_prompts_sha256"] == EXPECTED_CAL_PROMPTS_SHA256
        and arm_c["test_prompts_sha256"] == EXPECTED_TEST_PROMPTS_SHA256,
        "ARM_C_PROMPTS",
        "Arm C prompt split integrity failed",
    )
    if "cal_prompt_item_sha256s" in arm_c or "test_prompt_item_sha256s" in arm_c:
        cal_items = arm_c.get("cal_prompt_item_sha256s", [])
        tst_items = arm_c.get("test_prompt_item_sha256s", [])
        require(
            len(cal_items) == 16
            and len(tst_items) == 8
            and len(set(cal_items)) == 16
            and len(set(tst_items)) == 8
            and set(cal_items).isdisjoint(set(tst_items))
            and all(isinstance(h, str) and bool(_HEX64_RE.match(h)) for h in cal_items + tst_items),
            "ARM_C_PROMPT_DISJOINT",
            "Arm C per-prompt structural disjointness failed",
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
            and _is_int(mc["n_cal_prompts"])
            and mc["n_cal_prompts"] == 16
            and _is_int(mc["n_test_prompts"])
            and mc["n_test_prompts"] == 8
            and _is_int(mc["n_cal_tokens"])
            and mc["n_cal_tokens"] == 2048
            and _is_int(mc["n_test_tokens"])
            and mc["n_test_tokens"] == 1024
            and all(
                _is_int(p["n_cal_tokens"])
                and p["n_cal_tokens"] == 2048
                and _is_int(p["n_test_tokens"])
                and p["n_test_tokens"] == 1024
                for p in projs.values()
            )
            and mc["bos_token_id"] == exp_bos,
            "ARM_C_SHAPE_BOS",
            f"{mk} projection count, token count, or BOS contract mismatch",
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
    dn_out_bytes = k1["shape"][0] * k1["shape"][1] * k1["shape"][2] * 2
    gu_out_bytes = dn_out_bytes * 2
    for tag, out_b in (("stock_eager", dn_out_bytes), ("k128_triton", dn_out_bytes), ("k2304_triton_ref", gu_out_bytes)):
        exp_gbs = (float(out_b) / 1e9) / (k1[tag]["median_ms"] / 1000.0)
        require(
            math.isclose(k1[tag]["gb_per_s"], exp_gbs, rel_tol=0.0, abs_tol=0.1),
            "ARM_D_GBS",
            f"mxfp8 {tag} output GB/s mismatch",
        )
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
    require(
        _is_int(ad["post_teardown_alloc_bytes"]) and 0 <= ad["post_teardown_alloc_bytes"] < MAX_ARM_D_TEARDOWN_BYTES,
        "ARM_D_TEARDOWN",
        "Arm D post_teardown_alloc_bytes out of bounds",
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
        md = arm_a["models"][mk]
        sm = md["summary"]
        g2_ok = g2_ok and (md["matrix_count"] == 21) and (len(md["matrices"]) == 21)
        for qn in ARM_A_QUANTIZERS:
            u_sq = sm["u64"]["quantizers"][qn]["mean_sqnr_db"]
            bad_sq = sm["u64_wrong_inv_r5"]["quantizers"][qn]["mean_sqnr_db"]
            shuf_sq = sm["u64_shuffled_null"]["quantizers"][qn]["mean_sqnr_db"]
            g2_ok = g2_ok and ((u_sq - bad_sq) >= 15.0) and (bad_sq < 5.0) and math.isfinite(shuf_sq)

    # G3 (exact PREREGISTRATION.md:81 thresholds: <= 2e-2 BF16 / <= 1e-5 FP32)
    kb = arm_a["h200_kernel_benchmarks"]
    kp = kb["parity"]
    g3_ok = (
        kp["all_finite"] is True
        and kp["triton_vs_dense_bf16_max_abs"] <= 2e-2
        and kp["triton_vs_dense_f32_max_abs"] <= 1e-5
        and kb["geomean_u64_vs_gsr64_speedup_x"] >= 1.25
        and kb["max_u64_vs_block_h16_latency_ratio"] <= 1.35
        and kb["shapes"]["5376x21504"]["kernels"]["triton_u64_kron"]["gb_per_s"] > 1000.0
    )

    # G4
    g4_ok = all(
        arm_b["models"][mk]["n_blocks"] == 32768
        and arm_b["models"][mk]["bw16_gain_over_rm14_db"] >= 0.030
        and arm_b["models"][mk]["paired_z_bw16_vs_rm14"] >= 5.0
        and arm_b["models"][mk]["bw16_gain_over_z16_db"] >= 0.70
        and all(
            arm_b["models"][mk]["unclipped_rate_matched"][lat][side]["valid_count"] == arm_b["models"][mk]["n_blocks"]
            for lat in ("bw16_int", "lambda_a_rm14")
            for side in ("membership_orig", "membership_q16")
        )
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

    # G7 (all PREREGISTRATION.md:85 clauses enforced standalone)
    m_aud = arm_d["mxfp8_row0_audits"]
    r5_d = arm_d["mxfp8_r5_fault_injection_gpu"]
    k1_d = arm_d["mxfp8_k1152_single_dequant"]
    l24_d = arm_d["full_24l_steady_nvml_lifecycle"]
    nvml_all = [
        k1_d["stock_eager"]["nvml"],
        k1_d["k128_triton"]["nvml"],
        k1_d["k2304_triton_ref"]["nvml"],
        l24_d["stock_uncached_k256_eager"]["nvml_steady"],
        l24_d["uncached_k128_only"]["nvml_steady"],
        l24_d["p2a_kirchhoff_24g_k128_steady"]["nvml_steady"],
    ] + [
        kb["shapes"][slug]["kernels"][kname]["nvml"]
        for slug in KERNEL_SHAPES
        for kname in KERNEL_NAMES
    ]
    g7_ok = (
        len(m_aud) == 8
        and all(
            au["passed"] is True
            and au["full_128e_bit_exact_vs_stock_halo"] is True
            and au["row0_ref_max_abs"] == 0.0
            and au["boundary_tile_max_abs"] == 0.0
            and len(au["failure_codes"]) == 0
            for au in m_aud.values()
        )
        and r5_d["caught_count"] == 6
        and sum(1 for f in r5_d["faults"].values() if f["caught"] is True) == 6
        and k1_d["bit_exact_delta0"] is True
        and k1_d["k128_eager_warnings"] == 0
        and k1_d["stock_eager_warnings"] >= 1
        and k1_d["speedup_x"] >= 2.5
        and all(
            nv["telemetry_complete"] is True
            and nv["sample_count"] >= 35
            and nv["wall_s"] >= 1.9
            and nv["poll_fail"] == 0
            and nv["thr_fail"] == 0
            and nv["nvml_avg_power_w"] > 50.0
            and nv["disclaimer"] == DISCLAIMER
            for nv in nvml_all
        )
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

    # Table 0: Environment, Provenance, Spend & Teardown (7 rows)
    t0 = tables[0][1:]
    require(len(t0) == 7, "REPORT_T0_ROWS", f"Expected 7 Table 0 rows, got {len(t0)}")
    meta = data["meta"]
    hw = data["hardware"]
    kg = data["kill_gates"]
    spend_pct = meta["estimated_usd"] / meta["spend_cap_usd"] * 100.0
    t0_wall_nums = _nums(t0[4][1])
    t0_stat_nums = _nums(t0[5][1])
    final_mib = float(meta["final_gpu_alloc_bytes"]) / 1048576.0
    arm_d_mib = float(data["arm_d"]["post_teardown_alloc_bytes"]) / 1048576.0
    require(
        data["preregistration_sha256"] in t0[0][1]
        and data["container_image"] in t0[1][1]
        and data["halo_pinned_commit"] in t0[1][1]
        and hw["nvidia_smi"] in t0[2][1]
        and hw["torch"] in t0[2][1]
        and hw["triton"] in t0[2][1]
        and "READ-ONLY" in t0[3][1]
        and "HF_HUB_OFFLINE=1" in t0[3][1]
        and len(t0_wall_nums) >= 6
        and math.isclose(t0_wall_nums[0], meta["gpu_wall_s"], rel_tol=0.0, abs_tol=2e-3)
        and math.isclose(t0_wall_nums[1], meta["client_wall_s"], rel_tol=0.0, abs_tol=2e-2)
        and math.isclose(t0_wall_nums[2], meta["estimated_usd"], rel_tol=0.0, abs_tol=2e-4)
        and math.isclose(t0_wall_nums[3], spend_pct, rel_tol=0.0, abs_tol=0.1)
        and math.isclose(t0_wall_nums[4], meta["spend_cap_usd"], rel_tol=0.0, abs_tol=1e-2)
        and math.isclose(t0_wall_nums[5], float(meta["wall_cap_s"]), rel_tol=0.0, abs_tol=1.0)
        and kg["overall_status"] in t0[5][1]
        and len(t0_stat_nums) >= 4
        and int(t0_stat_nums[0]) == kg["promoted_count"]
        and int(t0_stat_nums[1]) == kg["total_gates"]
        and int(t0_stat_nums[2]) == (kg["total_gates"] - kg["promoted_count"])
        and int(t0_stat_nums[3]) == kg["total_gates"]
        and str(meta["final_gpu_alloc_bytes"]) in t0[6][1]
        and f"{final_mib:.1f} MiB" in t0[6][1]
        and str(data["arm_d"]["post_teardown_alloc_bytes"]) in t0[6][1]
        and f"{arm_d_mib:.1f} MiB" in t0[6][1],
        "REPORT_T0_PARITY",
        "Table 0 environment/spend/teardown mismatch",
    )

    # Table 1: Kill-gate ledger (7 unique rows)
    t_kg = tables[1][1:]
    require(len(t_kg) == 7, "REPORT_KG_ROWS", f"Expected 7 kill-gate rows, got {len(t_kg)}")
    seen_kg: set[str] = set()
    for row in t_kg:
        gkey = _strip_md(row[0])
        verdict = _strip_md(row[2])
        seen_kg.add(gkey)
        require(kg["gates"][gkey] == verdict, "REPORT_KG_PARITY", f"Kill-gate mismatch on {gkey}")
    require(seen_kg == set(kg["gates"].keys()), "REPORT_KG_PARITY", "Duplicate or missing kill-gate row")

    # Table 2: Arm A summary (27 unique rows, ALL 8 numeric columns cols 2..9)
    t_a = tables[2][1:]
    require(len(t_a) == 27, "REPORT_A_ROWS", f"Expected 27 Arm A rows, got {len(t_a)}")
    seen_a: set[tuple[str, str]] = set()
    for row in t_a:
        mk, op = _strip_md(row[0]), _strip_md(row[1])
        seen_a.add((mk, op))
        so = data["arm_a"]["models"][mk]["summary"][op]
        require(
            math.isclose(_nums(row[2])[0], so["mean_cr_peak"], rel_tol=0.0, abs_tol=2e-4)
            and math.isclose(_nums(row[3])[0], so["mean_kurtosis"], rel_tol=0.0, abs_tol=2e-4)
            and math.isclose(_nums(row[4])[0], so["quantizers"]["nvfp4_g16"]["mean_sqnr_db"], rel_tol=0.0, abs_tol=2e-4)
            and math.isclose(_nums(row[5])[0], so["quantizers"]["nvfp4_g16"]["mean_cov_spectral_drift"], rel_tol=0.0, abs_tol=2e-4)
            and math.isclose(_nums(row[6])[0], so["quantizers"]["nvfp4_g64"]["mean_sqnr_db"], rel_tol=0.0, abs_tol=2e-4)
            and math.isclose(_nums(row[7])[0], so["quantizers"]["nvfp4_g64"]["mean_cov_spectral_drift"], rel_tol=0.0, abs_tol=2e-4)
            and math.isclose(_nums(row[8])[0], so["quantizers"]["int4_g64"]["mean_sqnr_db"], rel_tol=0.0, abs_tol=2e-4)
            and math.isclose(_nums(row[9])[0], so["quantizers"]["int4_g64"]["mean_cov_spectral_drift"], rel_tol=0.0, abs_tol=2e-4),
            "REPORT_A_PARITY",
            f"Arm A table mismatch on {mk}/{op}",
        )
    require(len(seen_a) == 27, "REPORT_A_PARITY", "Duplicate Arm A table row")

    # Table 3: Arm A H200 kernels (21 unique rows, ALL 5 numeric columns cols 2..6 + R+W 4 B/elem header)
    require("4 B/elem" in tables[3][0][3], "REPORT_K_PARITY", "Table 3 missing 4 B/elem R+W header qualifier")
    t_k = tables[3][1:]
    require(len(t_k) == 21, "REPORT_K_ROWS", f"Expected 21 kernel rows, got {len(t_k)}")
    seen_k: set[tuple[str, str]] = set()
    for row in t_k:
        slug, kname = _strip_md(row[0]), _strip_md(row[1])
        seen_k.add((slug, kname))
        kv = data["arm_a"]["h200_kernel_benchmarks"]["shapes"][slug]["kernels"][kname]
        require(
            math.isclose(_nums(row[2])[0], kv["median_ms"], rel_tol=0.0, abs_tol=2e-5)
            and math.isclose(_nums(row[3])[0], kv["gb_per_s"], rel_tol=0.0, abs_tol=2e-2)
            and math.isclose(_nums(row[4])[0], kv["nvml"]["nvml_avg_power_w"], rel_tol=0.0, abs_tol=2e-2)
            and int(_nums(row[5])[0]) == kv["nvml"]["sample_count"]
            and math.isclose(_nums(row[6])[0], kv["nvml"]["gb_per_j"], rel_tol=0.0, abs_tol=2e-3),
            "REPORT_K_PARITY",
            f"Kernel table mismatch on {slug}/{kname}",
        )
    require(len(seen_k) == 21, "REPORT_K_PARITY", "Duplicate kernel table row")

    # Table 4: Arm B lattice & Q_16 (6 unique rows, ALL 6 numeric columns cols 2..7)
    t_b = tables[4][1:]
    require(len(t_b) == 6, "REPORT_B_ROWS", f"Expected 6 Arm B rows, got {len(t_b)}")
    seen_b: set[tuple[str, str]] = set()
    for row in t_b:
        mk, lat = _strip_md(row[0]), _strip_md(row[1])
        seen_b.add((mk, lat))
        lv = data["arm_b"]["models"][mk]["unclipped_rate_matched"][lat]
        require(
            math.isclose(_nums(row[2])[0], lv["sqnr_db_orig"], rel_tol=0.0, abs_tol=2e-6)
            and math.isclose(_nums(row[3])[0], lv["sqnr_db_q16"], rel_tol=0.0, abs_tol=2e-6)
            and math.isclose(_nums(row[4])[0], lv["abs_sqnr_diff_db"], rel_tol=2e-3, abs_tol=1e-12)
            and math.isclose(_nums(row[5])[0], lv["max_block_rel_err_diff"], rel_tol=2e-3, abs_tol=1e-18)
            and math.isclose(_nums(row[6])[0], lv["mean_block_rel_err_diff"], rel_tol=2e-3, abs_tol=1e-18)
            and math.isclose(_nums(row[7])[0], lv["broken_block_fraction_1e6"] * 100.0, rel_tol=0.0, abs_tol=2e-2),
            "REPORT_B_PARITY",
            f"Arm B table mismatch on {mk}/{lat}",
        )
    require(len(seen_b) == 6, "REPORT_B_PARITY", "Duplicate Arm B table row")

    # Table 5: Arm C W_white (24 unique rows, ALL 4 numeric columns cols 2..5)
    t_c = tables[5][1:]
    require(len(t_c) == 24, "REPORT_C_ROWS", f"Expected 24 Arm C rows, got {len(t_c)}")
    seen_c: set[tuple[str, str]] = set()
    for row in t_c:
        mk, mn = _strip_md(row[0]), _strip_md(row[1])
        seen_c.add((mk, mn))
        sm = data["arm_c"]["models"][mk]["summary"][mn]
        require(
            math.isclose(_nums(row[2])[0], sm["nvfp4_g16"]["mean_rel_out_l2"], rel_tol=0.0, abs_tol=2e-6)
            and math.isclose(_nums(row[3])[0], sm["nvfp4_g16"]["mean_out_sqnr_db"], rel_tol=0.0, abs_tol=2e-4)
            and math.isclose(_nums(row[4])[0], sm["nvfp4_g64"]["mean_rel_out_l2"], rel_tol=0.0, abs_tol=2e-6)
            and math.isclose(_nums(row[5])[0], sm["nvfp4_g64"]["mean_out_sqnr_db"], rel_tol=0.0, abs_tol=2e-4),
            "REPORT_C_PARITY",
            f"Arm C table mismatch on {mk}/{mn}",
        )
    require(len(seen_c) == 24, "REPORT_C_PARITY", "Duplicate Arm C table row")

    # Table 6: Arm D mxfp8 & 24L steady NVML (6 unique rows, ALL 6 numeric columns cols 1..6 + output GB/s header)
    require(
        "output GB/s" in tables[6][0][6] and "2 B/elem" in tables[6][0][6],
        "REPORT_D_PARITY",
        "Table 6 missing output GB/s [2 B/elem] qualifier",
    )
    t_d = tables[6][1:]
    require(len(t_d) == 6, "REPORT_D_ROWS", f"Expected 6 Arm D rows, got {len(t_d)}")
    k1 = data["arm_d"]["mxfp8_k1152_single_dequant"]
    l24 = data["arm_d"]["full_24l_steady_nvml_lifecycle"]
    k2304_sp = k1["stock_eager"]["median_ms"] / k1["k2304_triton_ref"]["median_ms"]
    d_lookup = {
        "mxfp8_k1152_stock_eager": (
            k1["stock_eager"]["median_ms"], 1.0, k1["stock_eager"]["nvml"]["nvml_avg_power_w"],
            k1["stock_eager"]["nvml"]["joules_per_step"], k1["stock_eager"]["nvml"]["sample_count"],
            k1["stock_eager"]["gb_per_s"], "output GB/s",
        ),
        "mxfp8_k1152_k128_triton": (
            k1["k128_triton"]["median_ms"], k1["speedup_x"], k1["k128_triton"]["nvml"]["nvml_avg_power_w"],
            k1["k128_triton"]["nvml"]["joules_per_step"], k1["k128_triton"]["nvml"]["sample_count"],
            k1["k128_triton"]["gb_per_s"], "output GB/s",
        ),
        "mxfp8_k2304_triton_ref": (
            k1["k2304_triton_ref"]["median_ms"], k2304_sp, k1["k2304_triton_ref"]["nvml"]["nvml_avg_power_w"],
            k1["k2304_triton_ref"]["nvml"]["joules_per_step"], k1["k2304_triton_ref"]["nvml"]["sample_count"],
            k1["k2304_triton_ref"]["gb_per_s"], "output GB/s",
        ),
        "24l_stock_uncached_k256_eager": (
            l24["stock_uncached_k256_eager"]["dequant_wall_ms"], l24["stock_uncached_k256_eager"]["speedup_vs_stock_x"],
            l24["stock_uncached_k256_eager"]["nvml_steady"]["nvml_avg_power_w"],
            l24["stock_uncached_k256_eager"]["nvml_steady"]["joules_per_step"],
            l24["stock_uncached_k256_eager"]["nvml_steady"]["sample_count"],
            l24["stock_uncached_k256_eager"]["nvml_steady"]["tok_per_j"], "tok/J",
        ),
        "24l_uncached_k128_only": (
            l24["uncached_k128_only"]["dequant_wall_ms"], l24["uncached_k128_only"]["speedup_vs_stock_x"],
            l24["uncached_k128_only"]["nvml_steady"]["nvml_avg_power_w"],
            l24["uncached_k128_only"]["nvml_steady"]["joules_per_step"],
            l24["uncached_k128_only"]["nvml_steady"]["sample_count"],
            l24["uncached_k128_only"]["nvml_steady"]["tok_per_j"], "tok/J",
        ),
        "24l_p2a_kirchhoff_24g_k128_steady": (
            l24["p2a_kirchhoff_24g_k128_steady"]["dequant_wall_ms"], l24["p2a_kirchhoff_24g_k128_steady"]["speedup_vs_stock_x"],
            l24["p2a_kirchhoff_24g_k128_steady"]["nvml_steady"]["nvml_avg_power_w"],
            l24["p2a_kirchhoff_24g_k128_steady"]["nvml_steady"]["joules_per_step"],
            l24["p2a_kirchhoff_24g_k128_steady"]["nvml_steady"]["sample_count"],
            l24["p2a_kirchhoff_24g_k128_steady"]["nvml_steady"]["tok_per_j"], "tok/J",
        ),
    }
    seen_d: set[str] = set()
    for row in t_d:
        lbl = _strip_md(row[0])
        seen_d.add(lbl)
        exp_ms, exp_sp, exp_w, exp_j, exp_n, exp_eff, exp_unit = d_lookup[lbl]
        require(
            math.isclose(_nums(row[1])[0], exp_ms, rel_tol=0.0, abs_tol=2e-3)
            and math.isclose(_nums(row[2])[0], exp_sp, rel_tol=0.0, abs_tol=2e-3)
            and math.isclose(_nums(row[3])[0], exp_w, rel_tol=0.0, abs_tol=2e-2)
            and math.isclose(_nums(row[4])[0], exp_j, rel_tol=0.0, abs_tol=2e-2)
            and int(_nums(row[5])[0]) == exp_n
            and math.isclose(_nums(row[6])[0], exp_eff, rel_tol=0.0, abs_tol=2e-2)
            and exp_unit in row[6],
            "REPORT_D_PARITY",
            f"Arm D table mismatch on {lbl}",
        )
    require(len(seen_d) == 6, "REPORT_D_PARITY", "Duplicate Arm D table row")

    # Headline prose ranges, percentages, ratios & scope disclosures derived directly from data
    arm_a_models = data["arm_a"]["models"]
    rot_ops = ("block_h4", "block_h16", "block_h64", "had163", "u64", "gsr64")
    all_d16 = [
        arm_a_models[mk]["summary"][op]["quantizers"]["nvfp4_g16"]["mean_sqnr_db"]
        - arm_a_models[mk]["summary"]["identity"]["quantizers"]["nvfp4_g16"]["mean_sqnr_db"]
        for mk in ARM_A_MODELS
        for op in rot_ops
    ]
    u64_d16 = [
        arm_a_models[mk]["summary"]["u64"]["quantizers"]["nvfp4_g16"]["mean_sqnr_db"]
        - arm_a_models[mk]["summary"]["identity"]["quantizers"]["nvfp4_g16"]["mean_sqnr_db"]
        for mk in ARM_A_MODELS
    ]
    u64_int4 = [
        arm_a_models[mk]["summary"]["u64"]["quantizers"]["int4_g64"]["mean_sqnr_db"]
        - arm_a_models[mk]["summary"]["identity"]["quantizers"]["int4_g64"]["mean_sqnr_db"]
        for mk in ARM_A_MODELS
    ]
    r5_drops = [
        arm_a_models[mk]["summary"]["u64"]["quantizers"][qn]["mean_sqnr_db"]
        - arm_a_models[mk]["summary"]["u64_wrong_inv_r5"]["quantizers"][qn]["mean_sqnr_db"]
        for mk in ARM_A_MODELS
        for qn in ARM_A_QUANTIZERS
    ]
    rt_u64 = [arm_a_models[mk]["bf16_mid_q_proj_roundtrip"]["u64"] for mk in ARM_A_MODELS]
    rt_gsr = [arm_a_models[mk]["bf16_mid_q_proj_roundtrip"]["gsr64"] for mk in ARM_A_MODELS]
    rt_ratio = statistics.mean([g / u for g, u in zip(rt_gsr, rt_u64)])

    kb = data["arm_a"]["h200_kernel_benchmarks"]
    sh_big = kb["shapes"]["5376x21504"]["kernels"]
    factored_sp = sh_big["pytorch_u64_factored"]["median_ms"] / sh_big["triton_u64_kron"]["median_ms"]

    b_q = data["arm_b"]["models"]["qwen3_14b"]
    b_g = data["arm_b"]["models"]["gemma4_31b"]
    clip_q_o = b_q["clipped_4bit_comparison"]["bw16_int_clipped"]["sqnr_db_orig"] - b_q["clipped_4bit_comparison"]["nvfp4_g16"]["sqnr_db_orig"]
    clip_q_q = b_q["clipped_4bit_comparison"]["bw16_int_clipped"]["sqnr_db_q16"] - b_q["clipped_4bit_comparison"]["nvfp4_g16"]["sqnr_db_q16"]
    clip_g_o = b_g["clipped_4bit_comparison"]["bw16_int_clipped"]["sqnr_db_orig"] - b_g["clipped_4bit_comparison"]["nvfp4_g16"]["sqnr_db_orig"]
    clip_g_q = b_g["clipped_4bit_comparison"]["bw16_int_clipped"]["sqnr_db_q16"] - b_g["clipped_4bit_comparison"]["nvfp4_g16"]["sqnr_db_q16"]

    sc31 = data["arm_c"]["models"]["gemma4_31b"]["summary"]
    sc14 = data["arm_c"]["models"]["qwen3_14b"]["summary"]
    c31_16_cut = (sc31["w_white_zca64_opt_u64"]["nvfp4_g16"]["mean_rel_out_l2"] - sc31["block_h16"]["nvfp4_g16"]["mean_rel_out_l2"]) / sc31["block_h16"]["nvfp4_g16"]["mean_rel_out_l2"] * 100.0
    c31_64_cut = (sc31["w_white_zca64_opt_u64"]["nvfp4_g64"]["mean_rel_out_l2"] - sc31["block_h16"]["nvfp4_g64"]["mean_rel_out_l2"]) / sc31["block_h16"]["nvfp4_g64"]["mean_rel_out_l2"] * 100.0
    c31_16_sq = sc31["w_white_zca64_opt_u64"]["nvfp4_g16"]["mean_out_sqnr_db"] - sc31["block_h16"]["nvfp4_g16"]["mean_out_sqnr_db"]
    c31_64_sq = sc31["w_white_zca64_opt_u64"]["nvfp4_g64"]["mean_out_sqnr_db"] - sc31["block_h16"]["nvfp4_g64"]["mean_out_sqnr_db"]
    c14_16_cut = (sc14["w_white_zca64_opt_u64"]["nvfp4_g16"]["mean_rel_out_l2"] - sc14["block_h16"]["nvfp4_g16"]["mean_rel_out_l2"]) / sc14["block_h16"]["nvfp4_g16"]["mean_rel_out_l2"] * 100.0
    c14_64_cut = (sc14["w_white_zca64_opt_u64"]["nvfp4_g64"]["mean_rel_out_l2"] - sc14["block_h16"]["nvfp4_g64"]["mean_rel_out_l2"]) / sc14["block_h16"]["nvfp4_g64"]["mean_rel_out_l2"] * 100.0
    c14_dh16_cut = (sc14["w_white_diag_half_u64"]["nvfp4_g16"]["mean_rel_out_l2"] - sc14["block_h16"]["nvfp4_g16"]["mean_rel_out_l2"]) / sc14["block_h16"]["nvfp4_g16"]["mean_rel_out_l2"] * 100.0
    c14_dh64_cut = (sc14["w_white_diag_half_u64"]["nvfp4_g64"]["mean_rel_out_l2"] - sc14["block_h16"]["nvfp4_g64"]["mean_rel_out_l2"]) / sc14["block_h16"]["nvfp4_g64"]["mean_rel_out_l2"] * 100.0
    c14_g6_gap = sc14["w_white_zca64_opt_u64"]["nvfp4_g16"]["mean_rel_out_l2"] - sc14["w_white_zca64_opt"]["nvfp4_g16"]["mean_rel_out_l2"]
    c14_g6_pct = c14_g6_gap / sc14["w_white_zca64_opt"]["nvfp4_g16"]["mean_rel_out_l2"] * 100.0

    k1_j_cut = (k1["k128_triton"]["nvml"]["joules_per_step"] - k1["stock_eager"]["nvml"]["joules_per_step"]) / k1["stock_eager"]["nvml"]["joules_per_step"] * 100.0
    l24_j_cut = (l24["p2a_kirchhoff_24g_k128_steady"]["nvml_steady"]["joules_per_step"] - l24["stock_uncached_k256_eager"]["nvml_steady"]["joules_per_step"]) / l24["stock_uncached_k256_eager"]["nvml_steady"]["joules_per_step"] * 100.0

    prose_needles = (
        f"{max(all_d16):.3f}..{min(all_d16):.3f} dB",
        f"`{max(all_d16):.3f}` to `{min(all_d16):.3f} dB`",
        f"{max(u64_d16):.3f}..{min(u64_d16):.3f} dB",
        f"`{max(u64_d16):.3f}` to `{min(u64_d16):.3f} dB`",
        f"+{min(u64_int4):.3f}..+{max(u64_int4):.3f} dB",
        f"{min(r5_drops):.1f}–{max(r5_drops):.1f} dB",
        f"{data['arm_a']['bf16_matrix_ortho_errors']['gsr64']:.8f}",
        f"{rt_ratio:.2f}x",
        f"{rt_u64[0]:.6f} / {rt_u64[1]:.6f} / {rt_u64[2]:.6f}",
        f"{rt_gsr[0]:.6f} / {rt_gsr[1]:.6f} / {rt_gsr[2]:.6f}",
        f"triton_vs_dense_f32_max_abs = {kb['parity']['triton_vs_dense_f32_max_abs']:.6f} > 1e-5",
        f"`triton_vs_dense_f32_max_abs = {kb['parity']['triton_vs_dense_f32_max_abs']:.6f}` (**independently falsifies `G3`",
        "<= 1e-5",
        f"{kb['geomean_u64_vs_gsr64_speedup_x']:.4f}x",
        f"{kb['max_u64_vs_block_h16_latency_ratio']:.4f}x",
        f"{sh_big['triton_u64_kron']['gb_per_s']:,.1f} GB/s",
        f"{factored_sp:.2f}x",
        f"+{b_q['bw16_gain_over_rm14_db']:.4f} dB",
        f"+{b_g['bw16_gain_over_rm14_db']:.4f} dB",
        f"z = +{b_q['paired_z_bw16_vs_rm14']:.3f}σ",
        f"z = +{b_g['paired_z_bw16_vs_rm14']:.3f}σ",
        f"+{b_q['bw16_gain_over_z16_db']:.4f} dB",
        f"+{b_g['bw16_gain_over_z16_db']:.4f} dB",
        f"+{clip_q_o:.2f} dB",
        f"+{clip_q_q:.2f} dB",
        f"+{clip_g_o:.2f} dB",
        f"+{clip_g_q:.2f} dB",
        "Offline Verification Scope Note",
        f"{c31_16_cut:.1f}%",
        f"{c31_64_cut:.1f}%",
        f"+{c31_16_sq:.2f} dB",
        f"+{c31_64_sq:.2f} dB",
        f"{c14_16_cut:.1f}%",
        f"{c14_64_cut:.1f}%",
        f"{c14_dh16_cut:.1f}% / {c14_dh64_cut:.1f}%",
        f"+{c14_g6_gap:.5f}",
        f"+{c14_g6_pct:.2f}%",
        "first `8` experts (`[:8]` vs exact CPU reference)",
        f"{k1_j_cut:.1f}%",
        f"{l24_j_cut:.2f}%",
    )
    for needle in prose_needles:
        require(needle in txt, "REPORT_PROSE_PARITY", f"Missing or mismatched prose claim in REPORT.md: {needle!r}")

    require(
        DISCLAIMER in txt
        and data["preregistration_sha256"] in txt
        and f"${meta['estimated_usd']:.4f}" in txt,
        "REPORT_NEEDLES",
        "Missing disclaimer, prereg SHA-256, or spend ledger in REPORT.md",
    )


def verify_bundle(results_bytes: bytes, prereg_bytes: bytes, report_bytes: bytes) -> dict[str, Any]:
    """Run complete fail-closed verification across results.json, PREREGISTRATION.md, and REPORT.md."""
    data = parse_results_bytes(results_bytes)
    verify_meta(data, prereg_bytes)
    verify_arm_a(data)
    arm_b_scope = verify_arm_b(data)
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
        "arm_b_verification_scope": arm_b_scope,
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
