#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic offline test & R5 adversarial negative-control suite for Round 04 verifier."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import sys
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import verify as v


def _load_clean() -> tuple[bytes, bytes, bytes, dict[str, Any]]:
    res_b = v.RESULTS_PATH.read_bytes()
    pre_b = v.PREREG_PATH.read_bytes()
    rep_b = v.REPORT_PATH.read_bytes()
    data = v.parse_results_bytes(res_b)
    return res_b, pre_b, rep_b, data


def _dump(data: dict[str, Any]) -> bytes:
    return (json.dumps(data, indent=2) + "\n").encode("utf-8")


class TestRound04Verifier(unittest.TestCase):
    def setUp(self) -> None:
        self.res_b, self.pre_b, self.rep_b, self.data = _load_clean()

    def _expect_fail(self, fn: Any, code: str) -> None:
        with self.assertRaises(ValueError) as ctx:
            fn()
        self.assertIn(code, str(ctx.exception))

    # --- Positive Path & CLI ---

    def test_01_positive_bundle_and_strict_eq(self) -> None:
        out = v.verify_bundle(self.res_b, self.pre_b, self.rep_b)
        self.assertTrue(out["engineering_integrity_passed"])
        self.assertEqual(out["kill_gates"]["promoted_count"], 3)
        self.assertEqual(out["kill_gates"]["total_gates"], 7)
        self.assertEqual(out["kill_gates"]["overall_status"], "MIXED_PARTIAL_FALSIFICATION")
        self.assertEqual(
            out["arm_b_verification_scope"],
            "summary_identities_and_inequalities_only_no_raw_32768_block_vectors",
        )
        self.assertFalse(v._strict_eq(True, 1))
        self.assertFalse(v._strict_eq({"a": 1}, {"a": 1, "b": 2}))
        self.assertTrue(v._strict_eq({"a": {"b": 2}}, {"a": {"b": 2}}))

    # --- R5 JSON / File Hygiene Controls ---

    def test_02_r5_json_crlf_dup_nonfinite_underflow_negzero_root(self) -> None:
        self._expect_fail(lambda: v.parse_results_bytes(b"{\r\n}"), "CRLF_DETECTED")
        self._expect_fail(lambda: v.parse_results_bytes(b'{"a": 1, "a": 2}'), "DUP_JSON_KEY")
        self._expect_fail(lambda: v.parse_results_bytes(b'{"a": NaN}'), "INVALID_JSON_CONST")
        self._expect_fail(lambda: v.parse_results_bytes(b'{"a": Infinity}'), "INVALID_JSON_CONST")
        self._expect_fail(lambda: v.parse_results_bytes(b'{"a": 1e999}'), "NON_FINITE_FLOAT")
        self._expect_fail(lambda: v.parse_results_bytes(b'{"a": 1e-999}'), "UNDERFLOW_FLOAT")
        self._expect_fail(lambda: v.parse_results_bytes(b'{"a": -0.0}'), "NEG_ZERO_FLOAT")
        self._expect_fail(lambda: v.parse_results_bytes(b"[1, 2]"), "ROOT_NOT_DICT")
        # Positive +0.0 and negative non-zero must pass
        parsed = v.parse_results_bytes(b'{"z": 0.0, "n": -0.5}')
        self.assertEqual(parsed["z"], 0.0)
        self.assertEqual(parsed["n"], -0.5)

    # --- R5 Meta, Preregistration Lock, Cost & Scope Controls ---

    def test_03_r5_meta_prereg_budget_boundaries(self) -> None:
        self._expect_fail(lambda: v.verify_meta(self.data, self.pre_b + b"\r\n"), "PREREG_CRLF")
        self._expect_fail(lambda: v.verify_meta(self.data, self.pre_b + b" "), "META_PROVENANCE")

        d = copy.deepcopy(self.data)
        d["meta"]["local_gpu_used"] = True
        self._expect_fail(lambda: v.verify_meta(d, self.pre_b), "META_BUDGET_SCOPE")

        d = copy.deepcopy(self.data)
        d["meta"]["wall_cap_s"] = True
        self._expect_fail(lambda: v.verify_meta(d, self.pre_b), "META_BUDGET_SCOPE")

        d = copy.deepcopy(self.data)
        d["meta"]["gpu_wall_s"] = 0.0
        self._expect_fail(lambda: v.verify_meta(d, self.pre_b), "META_BUDGET_SCOPE")

        d = copy.deepcopy(self.data)
        d["meta"]["gpu_wall_s"] = 1500.0
        d["meta"]["estimated_usd"] = round(1500.0 * 4.54 / 3600.0, 4)
        v.verify_meta(d, self.pre_b)  # exact upper wall boundary allowed

        d["meta"]["gpu_wall_s"] = 1500.01
        self._expect_fail(lambda: v.verify_meta(d, self.pre_b), "META_BUDGET_SCOPE")

        d = copy.deepcopy(self.data)
        d["meta"]["estimated_usd"] = 2.50
        d["meta"]["gpu_wall_s"] = 2.50 * 3600.0 / 4.54
        d["meta"]["wall_cap_s"] = 2500
        v.verify_meta(d, self.pre_b)  # exact spend cap boundary allowed

        d["meta"]["estimated_usd"] = 2.5001
        self._expect_fail(lambda: v.verify_meta(d, self.pre_b), "META_BUDGET_SCOPE")

        d = copy.deepcopy(self.data)
        d["meta"]["estimated_usd"] = 0.0
        self._expect_fail(lambda: v.verify_meta(d, self.pre_b), "META_BUDGET_SCOPE")

        d = copy.deepcopy(self.data)
        d["meta"]["estimated_usd"] = 0.50
        self._expect_fail(lambda: v.verify_meta(d, self.pre_b), "META_USD_MATH")

        # final_gpu_alloc_bytes exact bounds [0, MAX_FINAL_GPU_ALLOC_BYTES]
        d = copy.deepcopy(self.data)
        d["meta"]["final_gpu_alloc_bytes"] = 0
        v.verify_meta(d, self.pre_b)
        d["meta"]["final_gpu_alloc_bytes"] = v.MAX_FINAL_GPU_ALLOC_BYTES
        v.verify_meta(d, self.pre_b)
        d["meta"]["final_gpu_alloc_bytes"] = -1
        self._expect_fail(lambda: v.verify_meta(d, self.pre_b), "META_BUDGET_SCOPE")
        d["meta"]["final_gpu_alloc_bytes"] = v.MAX_FINAL_GPU_ALLOC_BYTES + 1
        self._expect_fail(lambda: v.verify_meta(d, self.pre_b), "META_BUDGET_SCOPE")
        d["meta"]["final_gpu_alloc_bytes"] = True
        self._expect_fail(lambda: v.verify_meta(d, self.pre_b), "META_BUDGET_SCOPE")

    # --- R5 Arm A Controls (Ortho, Raw Re-Derivation, Kernels, NVML) ---

    def test_04_r5_arm_a_ortho_and_raw_rederivation(self) -> None:
        d = copy.deepcopy(self.data)
        d["arm_a"]["bf16_matrix_ortho_errors"]["u64"] = 1e-4
        self._expect_fail(lambda: v.verify_arm_a(d), "ARM_A_ORTHO")

        d = copy.deepcopy(self.data)
        d["arm_a"]["bf16_matrix_ortho_errors"]["gsr64"] = 1e-3
        self._expect_fail(lambda: v.verify_arm_a(d), "ARM_A_ORTHO")

        d = copy.deepcopy(self.data)
        del d["arm_a"]["models"]["qwen3_14b"]
        self._expect_fail(lambda: v.verify_arm_a(d), "ARM_A_MODELS")

        d = copy.deepcopy(self.data)
        d["arm_a"]["models"]["qwen3_14b"]["matrix_count"] = 20
        self._expect_fail(lambda: v.verify_arm_a(d), "ARM_A_MAT_COUNT")

        d = copy.deepcopy(self.data)
        m0 = next(iter(d["arm_a"]["models"]["qwen3_14b"]["matrices"].values()))
        m0["operators"]["u64"]["quantizers"]["int4_g64"]["sqnr_db"] += 0.5
        self._expect_fail(lambda: v.verify_arm_a(d), "ARM_A_SQNR_FROB")

        d = copy.deepcopy(self.data)
        d["arm_a"]["models"]["qwen3_14b"]["summary"]["u64"]["mean_cr_peak"] += 0.1
        self._expect_fail(lambda: v.verify_arm_a(d), "ARM_A_DIST_MEAN")

        d = copy.deepcopy(self.data)
        d["arm_a"]["models"]["qwen3_14b"]["summary"]["u64"]["quantizers"]["nvfp4_g64"]["mean_sqnr_db"] += 0.1
        self._expect_fail(lambda: v.verify_arm_a(d), "ARM_A_Q_MEAN")

        # Arm A bf16_mid_q_proj_roundtrip & post_teardown_alloc_bytes controls (P2-2, P2-3)
        d = copy.deepcopy(self.data)
        d["arm_a"]["models"]["qwen3_14b"]["bf16_mid_q_proj_roundtrip"]["identity"] = 1e-6
        self._expect_fail(lambda: v.verify_arm_a(d), "ARM_A_BF16_RT")

        d = copy.deepcopy(self.data)
        d["arm_a"]["models"]["qwen3_14b"]["bf16_mid_q_proj_roundtrip"]["u64"] = 0.0
        self._expect_fail(lambda: v.verify_arm_a(d), "ARM_A_BF16_RT")

        d = copy.deepcopy(self.data)
        rt_q = d["arm_a"]["models"]["qwen3_14b"]["bf16_mid_q_proj_roundtrip"]
        rt_q["had163"] = rt_q["gsr64"]
        self._expect_fail(lambda: v.verify_arm_a(d), "ARM_A_BF16_RT")

        d = copy.deepcopy(self.data)
        rt_q = d["arm_a"]["models"]["qwen3_14b"]["bf16_mid_q_proj_roundtrip"]
        rt_q["u64"] = 0.001953125  # exact 2^-9
        rt_q["block_h4"] = 0.001953125
        rt_q["gsr64"] = 0.0029296875  # exact 1.5 * 2^-9
        v.verify_arm_a(d)  # exact 1.5x lower boundary passes
        rt_q["gsr64"] = rt_q["u64"] * 1.499
        self._expect_fail(lambda: v.verify_arm_a(d), "ARM_A_BF16_RT")

        d = copy.deepcopy(self.data)
        d["arm_a"]["models"]["qwen3_14b"]["post_teardown_alloc_bytes"] = 0
        v.verify_arm_a(d)
        d["arm_a"]["models"]["qwen3_14b"]["post_teardown_alloc_bytes"] = -1
        self._expect_fail(lambda: v.verify_arm_a(d), "ARM_A_TEARDOWN")
        d["arm_a"]["models"]["qwen3_14b"]["post_teardown_alloc_bytes"] = False
        self._expect_fail(lambda: v.verify_arm_a(d), "ARM_A_TEARDOWN")

    def test_05_r5_arm_a_kernels_and_nvml_boundaries(self) -> None:
        d = copy.deepcopy(self.data)
        d["arm_a"]["h200_kernel_benchmarks"]["parity"]["triton_vs_dense_bf16_max_abs"] = 0.001
        self._expect_fail(lambda: v.verify_arm_a(d), "KERNEL_PARITY")

        d = copy.deepcopy(self.data)
        d["arm_a"]["h200_kernel_benchmarks"]["shapes"]["5120x5120"]["kernels"]["triton_u64_kron"]["gb_per_s"] += 10.0
        self._expect_fail(lambda: v.verify_arm_a(d), "KERNEL_GBS")

        d = copy.deepcopy(self.data)
        d["arm_a"]["h200_kernel_benchmarks"]["shapes"]["5120x5120"]["u64_vs_gsr64_speedup_x"] += 0.05
        self._expect_fail(lambda: v.verify_arm_a(d), "KERNEL_RATIOS")

        d = copy.deepcopy(self.data)
        d["arm_a"]["h200_kernel_benchmarks"]["geomean_u64_vs_gsr64_speedup_x"] += 0.05
        self._expect_fail(lambda: v.verify_arm_a(d), "KERNEL_GEOMEAN")

        # Exact NVML boundaries (sample_count=35, wall_s=1.9, power>50, steps>0, gb_per_j>0)
        nv_ok = copy.deepcopy(self.data["arm_a"]["h200_kernel_benchmarks"]["shapes"]["5120x5120"]["kernels"]["triton_u64_kron"]["nvml"])
        nv_ok["sample_count"] = 35
        nv_ok["wall_s"] = 1.9
        nv_ok["nvml_avg_power_w"] = round(nv_ok["energy_joules"] / 1.9, 2)
        v._verify_nvml(nv_ok, "boundary_ok", expect_tokens=False, expect_gb=True)

        nv_bad = copy.deepcopy(nv_ok)
        nv_bad["sample_count"] = 34
        self._expect_fail(lambda: v._verify_nvml(nv_bad, "bad_n", expect_tokens=False, expect_gb=True), "NVML_INTEGRITY")

        nv_bad = copy.deepcopy(nv_ok)
        nv_bad["wall_s"] = 1.89
        self._expect_fail(lambda: v._verify_nvml(nv_bad, "bad_w", expect_tokens=False, expect_gb=True), "NVML_INTEGRITY")

        nv_bad = copy.deepcopy(nv_ok)
        nv_bad["nvml_avg_power_w"] = 50.0
        nv_bad["energy_joules"] = 50.0 * nv_bad["wall_s"]
        self._expect_fail(lambda: v._verify_nvml(nv_bad, "bad_p", expect_tokens=False, expect_gb=True), "NVML_INTEGRITY")

        nv_bad = copy.deepcopy(nv_ok)
        nv_bad["steps"] = 0
        self._expect_fail(lambda: v._verify_nvml(nv_bad, "bad_s", expect_tokens=False, expect_gb=True), "NVML_INTEGRITY")

        nv_bad = copy.deepcopy(nv_ok)
        nv_bad["energy_wh_run"] += 0.01
        self._expect_fail(lambda: v._verify_nvml(nv_bad, "bad_phys", expect_tokens=False, expect_gb=True), "NVML_PHYSICS")

        nv_bad = copy.deepcopy(nv_ok)
        nv_bad["gb_per_j"] = 0.0
        self._expect_fail(lambda: v._verify_nvml(nv_bad, "bad_gb", expect_tokens=False, expect_gb=True), "NVML_GB_PER_J")

    # --- R5 Arm B Controls ---

    def test_06_r5_arm_b_lattice_membership_bounds_and_suff_stats(self) -> None:
        d = copy.deepcopy(self.data)
        del d["arm_b"]["models"]["qwen3_14b"]
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_MODELS")

        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["n_blocks"] = 1024
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_NBLOCKS")

        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["c_rate"] = 3.0
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_NBLOCKS")

        # Q_16 RMS / Parseval isometry exact boundaries
        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["max_q16_rms_diff"] = 0.0
        v.verify_arm_b(d)
        d["arm_b"]["models"]["qwen3_14b"]["max_q16_rms_diff"] = 1e-12
        v.verify_arm_b(d)
        d["arm_b"]["models"]["qwen3_14b"]["max_q16_rms_diff"] = -1e-15
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_Q16_ISOMETRY")
        d["arm_b"]["models"]["qwen3_14b"]["max_q16_rms_diff"] = 1.01e-12
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_Q16_ISOMETRY")

        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["sig_pow_orig"] = 0.0
        d["arm_b"]["models"]["qwen3_14b"]["sig_pow_q16"] = 0.0
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_Q16_ISOMETRY")

        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["sig_pow_q16"] += 1e-4
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_Q16_ISOMETRY")

        d = copy.deepcopy(self.data)
        del d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["z16_scalar"]
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_LATTICES")

        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["bw16_int"]["abs_sqnr_diff_db"] = 0.01
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_Q16_DIFF")

        # Markov / tail / 1/n_blocks grid bounds on symmetry stats
        d = copy.deepcopy(self.data)
        bw = d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["bw16_int"]
        bw["max_block_rel_err_diff"] = 1e-6
        bw["mean_block_rel_err_diff"] = 0.0
        bw["broken_block_fraction_1e6"] = 0.0
        v.verify_arm_b(d)  # exact 0 <= mean <= max == 1e-6 with frac == 0 passes
        bw["mean_block_rel_err_diff"] = 1e-6
        v.verify_arm_b(d)  # exact mean == max == (1 - 0)*1e-6 passes
        bw["mean_block_rel_err_diff"] = -1e-12
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_SYM_BOUNDS")
        bw["mean_block_rel_err_diff"] = 1.1e-6
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_SYM_BOUNDS")
        bw["max_block_rel_err_diff"] = 1e-6
        bw["mean_block_rel_err_diff"] = 1e-6
        bw["broken_block_fraction_1e6"] = round(1.0 / 32768.0, 6)
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_SYM_BOUNDS")  # max <= 1e-6 requires frac == 0

        d = copy.deepcopy(self.data)
        bw = d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["bw16_int"]
        bw["max_block_rel_err_diff"] = 2e-6
        bw["broken_block_fraction_1e6"] = round(1.0 / 32768.0, 6)
        bw["mean_block_rel_err_diff"] = bw["broken_block_fraction_1e6"] * 1e-6
        v.verify_arm_b(d)  # exact lower Markov boundary with grid_k == 1 passes
        bw["mean_block_rel_err_diff"] = bw["broken_block_fraction_1e6"] * 2e-6 + (1.0 - bw["broken_block_fraction_1e6"]) * 1e-6
        v.verify_arm_b(d)  # exact upper tail boundary passes
        bw["mean_block_rel_err_diff"] = bw["broken_block_fraction_1e6"] * 2e-6 + (1.0 - bw["broken_block_fraction_1e6"]) * 1e-6 + 1e-9
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_SYM_BOUNDS")
        bw["mean_block_rel_err_diff"] = bw["broken_block_fraction_1e6"] * 1e-6 * 0.5
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_SYM_BOUNDS")
        bw["broken_block_fraction_1e6"] = 0.0
        bw["mean_block_rel_err_diff"] = 5e-7
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_SYM_BOUNDS")  # max > 1e-6 requires grid_k >= 1
        bw["broken_block_fraction_1e6"] = 0.000015  # off 1/32768 grid
        bw["mean_block_rel_err_diff"] = 5e-7
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_SYM_BOUNDS")
        bw["broken_block_fraction_1e6"] = -0.000031
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_SYM_BOUNDS")
        bw["broken_block_fraction_1e6"] = 1.000031
        bw["max_block_rel_err_diff"] = 1.0
        bw["mean_block_rel_err_diff"] = 0.5
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_SYM_BOUNDS")

        # exact frac == 1.0 boundary passes
        d = copy.deepcopy(self.data)
        rm = d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["lambda_a_rm14"]
        rm["broken_block_fraction_1e6"] = 1.0
        rm["mean_block_rel_err_diff"] = rm["max_block_rel_err_diff"]
        v.verify_arm_b(d)

        # Membership checks (incl. n_points)
        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["bw16_int"]["membership_orig"]["n_points"] = 100
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_MEMBERSHIP")

        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["bw16_int"]["membership_orig"]["bad_d16_parity_count"] = 1
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_MEMBERSHIP")

        # z16_scalar baseline bounds
        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["z16_scalar"]["broken_block_fraction_1e6"] = 0.90
        # snap to exact 1/32768 grid >= 0.90: 29492 / 32768 = 0.900024
        d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["z16_scalar"]["broken_block_fraction_1e6"] = round(29492 / 32768, 6)
        d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["z16_scalar"]["mean_block_rel_err_diff"] = 1e-3
        v.verify_arm_b(d)
        d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["z16_scalar"]["broken_block_fraction_1e6"] = round(29491 / 32768, 6)
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_Z16_BOUNDS")

        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["z16_scalar"]["mean_block_rel_err_diff"] = 9.9e-4
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_Z16_BOUNDS")

        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["z16_scalar"]["sqnr_db_orig"] = (
            d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["lambda_a_rm14"]["sqnr_db_orig"]
        )
        d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["z16_scalar"]["abs_sqnr_diff_db"] = abs(
            d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["z16_scalar"]["sqnr_db_orig"]
            - d["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["z16_scalar"]["sqnr_db_q16"]
        )
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_Z16_BOUNDS")

        # Clipped 4-bit comparison checks
        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["clipped_4bit_comparison"]["nvfp4_g16"]["abs_sqnr_diff_db"] += 0.05
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_CLIPPED")

        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["clipped_4bit_comparison"]["bw16_int_clipped"]["sqnr_db_orig"] = 20.0
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_CLIPPED")

        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["clipped_4bit_comparison"]["nvfp4_g16"]["sqnr_db_q16"] = 22.5
        d["arm_b"]["models"]["qwen3_14b"]["clipped_4bit_comparison"]["nvfp4_g16"]["abs_sqnr_diff_db"] = abs(
            d["arm_b"]["models"]["qwen3_14b"]["clipped_4bit_comparison"]["nvfp4_g16"]["sqnr_db_orig"] - 22.5
        )
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_CLIPPED")

        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["bw16_gain_over_rm14_db"] += 0.1
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_GAINS")

        d = copy.deepcopy(self.data)
        d["arm_b"]["models"]["qwen3_14b"]["paired_z_bw16_vs_rm14"] = -10.134
        self._expect_fail(lambda: v.verify_arm_b(d), "ARM_B_GAINS")

        # Sufficient-statistics rederivation path (positive + R5 tampered controls)
        d_suff = copy.deepcopy(self.data)
        for mk in v.ARM_BC_MODELS:
            mb = d_suff["arm_b"]["models"][mk]
            n_b = mb["n_blocks"]
            for lat in ("bw16_int", "lambda_a_rm14", "z16_scalar"):
                lv = mb["unclipped_rate_matched"][lat]
                lv["broken_block_count_1e6"] = int(round(lv["broken_block_fraction_1e6"] * n_b))
                lv["rel_err_diff_sum"] = lv["mean_block_rel_err_diff"] * float(n_b)
                lv["err_pow_orig"] = mb["sig_pow_orig"] / (10.0 ** (lv["sqnr_db_orig"] / 10.0))
                lv["err_pow_q16"] = mb["sig_pow_q16"] / (10.0 ** (lv["sqnr_db_q16"] / 10.0))
            z_t = mb["paired_z_bw16_vs_rm14"]
            s_t = 0.002
            m_t = z_t * (s_t / math.sqrt(float(n_b)))
            sum_t = m_t * float(n_b)
            sum_sq_t = (n_b - 1) * (s_t * s_t) + float(n_b) * (m_t * m_t)
            mb["paired_delta_stats"] = {
                "n": n_b,
                "sum": sum_t,
                "sum_sq": sum_sq_t,
                "mean": m_t,
                "std_unbiased": s_t,
            }
        self.assertEqual(v.verify_arm_b(d_suff), "sufficient_stats_rederived")

        # Tamper each sufficient-stat field -> fail-closed
        d_bad = copy.deepcopy(d_suff)
        d_bad["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["lambda_a_rm14"]["broken_block_count_1e6"] += 50
        self._expect_fail(lambda: v.verify_arm_b(d_bad), "ARM_B_SUFF_STATS")

        d_bad = copy.deepcopy(d_suff)
        d_bad["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["lambda_a_rm14"]["rel_err_diff_sum"] += 1.0
        self._expect_fail(lambda: v.verify_arm_b(d_bad), "ARM_B_SUFF_STATS")

        d_bad = copy.deepcopy(d_suff)
        d_bad["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["bw16_int"]["err_pow_orig"] *= 1.1
        self._expect_fail(lambda: v.verify_arm_b(d_bad), "ARM_B_SUFF_STATS")

        d_bad = copy.deepcopy(d_suff)
        d_bad["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["bw16_int"]["err_pow_q16"] *= 1.1
        self._expect_fail(lambda: v.verify_arm_b(d_bad), "ARM_B_SUFF_STATS")

        d_bad = copy.deepcopy(d_suff)
        d_bad["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["bw16_int"]["broken_block_count_1e6"] = -1
        self._expect_fail(lambda: v.verify_arm_b(d_bad), "ARM_B_SUFF_STATS")

        d_bad = copy.deepcopy(d_suff)
        d_bad["arm_b"]["models"]["qwen3_14b"]["paired_z_bw16_vs_rm14"] += 0.5
        self._expect_fail(lambda: v.verify_arm_b(d_bad), "ARM_B_PAIRED_Z_STATS")

        d_bad = copy.deepcopy(d_suff)
        d_bad["arm_b"]["models"]["qwen3_14b"]["paired_delta_stats"]["sum_sq"] = (
            d_bad["arm_b"]["models"]["qwen3_14b"]["paired_delta_stats"]["n"]
            * (d_bad["arm_b"]["models"]["qwen3_14b"]["paired_delta_stats"]["mean"] ** 2)
        )
        self._expect_fail(lambda: v.verify_arm_b(d_bad), "ARM_B_PAIRED_Z_STATS")

        d_bad = copy.deepcopy(d_suff)
        d_bad["arm_b"]["models"]["qwen3_14b"]["paired_delta_stats"]["n"] = 100
        self._expect_fail(lambda: v.verify_arm_b(d_bad), "ARM_B_PAIRED_Z_STATS")

    # --- R5 Arm C Controls ---

    def test_07_r5_arm_c_prompts_tokens_disjointness_bos_and_means(self) -> None:
        # Structural cross-check against runner prompt corpus (pure stdlib import when repo infra/ is present)
        self.assertNotEqual(v.EXPECTED_CAL_PROMPTS_SHA256, v.EXPECTED_TEST_PROMPTS_SHA256)
        infra_file = REPO_ROOT / "infra" / "modal_round4_h200.py"
        if infra_file.is_file():
            infra_dir = str(REPO_ROOT / "infra")
            if infra_dir not in sys.path:
                sys.path.insert(0, infra_dir)
            import modal_round4_h200 as mr4

            cal_list = [[k, mr4._full_prompt_text(k, t)] for k, t in mr4._CAL_TOPICS]
            tst_list = [[k, mr4._full_prompt_text(k, t)] for k, t in mr4._TEST_TOPICS]
            cal_texts = {x[1] for x in cal_list}
            tst_texts = {x[1] for x in tst_list}
            self.assertEqual(len(cal_texts), 16)
            self.assertEqual(len(tst_texts), 8)
            self.assertTrue(cal_texts.isdisjoint(tst_texts))
            self.assertEqual(
                hashlib.sha256(json.dumps(cal_list).encode("utf-8")).hexdigest(),
                v.EXPECTED_CAL_PROMPTS_SHA256,
            )
            self.assertEqual(
                hashlib.sha256(json.dumps(tst_list).encode("utf-8")).hexdigest(),
                v.EXPECTED_TEST_PROMPTS_SHA256,
            )
            cal_item_shas = [hashlib.sha256(x[1].encode("utf-8")).hexdigest() for x in cal_list]
            tst_item_shas = [hashlib.sha256(x[1].encode("utf-8")).hexdigest() for x in tst_list]
        else:
            cal_item_shas = [hashlib.sha256(f"cal-{i}".encode("utf-8")).hexdigest() for i in range(16)]
            tst_item_shas = [hashlib.sha256(f"tst-{i}".encode("utf-8")).hexdigest() for i in range(8)]

        # Optional per-item SHA-256 structural disjointness path (positive + tampered)
        d_dis = copy.deepcopy(self.data)
        d_dis["arm_c"]["cal_prompt_item_sha256s"] = list(cal_item_shas)
        d_dis["arm_c"]["test_prompt_item_sha256s"] = list(tst_item_shas)
        v.verify_arm_c(d_dis)
        d_dis["arm_c"]["test_prompt_item_sha256s"][0] = d_dis["arm_c"]["cal_prompt_item_sha256s"][0]
        self._expect_fail(lambda: v.verify_arm_c(d_dis), "ARM_C_PROMPT_DISJOINT")

        d = copy.deepcopy(self.data)
        d["arm_c"]["test_prompts_sha256"] = d["arm_c"]["cal_prompts_sha256"]
        self._expect_fail(lambda: v.verify_arm_c(d), "ARM_C_PROMPTS")

        d = copy.deepcopy(self.data)
        del d["arm_c"]["models"]["gemma4_31b"]
        self._expect_fail(lambda: v.verify_arm_c(d), "ARM_C_MODELS")

        d = copy.deepcopy(self.data)
        d["arm_c"]["models"]["gemma4_31b"]["bos_token_id"] = None
        self._expect_fail(lambda: v.verify_arm_c(d), "ARM_C_SHAPE_BOS")

        # Token counts (2048/1024) & prompt counts (16/8) at model + projection levels (P2-3)
        d = copy.deepcopy(self.data)
        d["arm_c"]["models"]["qwen3_14b"]["n_cal_tokens"] = 1024
        self._expect_fail(lambda: v.verify_arm_c(d), "ARM_C_SHAPE_BOS")

        d = copy.deepcopy(self.data)
        d["arm_c"]["models"]["qwen3_14b"]["n_test_tokens"] = 512
        self._expect_fail(lambda: v.verify_arm_c(d), "ARM_C_SHAPE_BOS")

        d = copy.deepcopy(self.data)
        p0 = next(iter(d["arm_c"]["models"]["qwen3_14b"]["projections"].values()))
        p0["n_cal_tokens"] = 1024
        self._expect_fail(lambda: v.verify_arm_c(d), "ARM_C_SHAPE_BOS")

        d = copy.deepcopy(self.data)
        p0 = next(iter(d["arm_c"]["models"]["qwen3_14b"]["projections"].values()))
        p0["n_test_tokens"] = 512
        self._expect_fail(lambda: v.verify_arm_c(d), "ARM_C_SHAPE_BOS")

        d = copy.deepcopy(self.data)
        d["arm_c"]["models"]["qwen3_14b"]["summary"]["w_white_zca64_opt_u64"]["nvfp4_g64"]["mean_rel_out_l2"] += 0.01
        self._expect_fail(lambda: v.verify_arm_c(d), "ARM_C_MEAN")

    # --- R5 Arm D Controls ---

    def test_08_r5_arm_d_mxfp8_r5_24l_and_tok_per_j(self) -> None:
        d = copy.deepcopy(self.data)
        d["arm_d"]["mxfp8_bank_count"] = 7
        self._expect_fail(lambda: v.verify_arm_d(d), "ARM_D_BANK_COUNTS")

        d = copy.deepcopy(self.data)
        d["arm_d"]["mxfp8_row0_audits"]["layer20_dn_k1152"]["row0_ref_max_abs"] = 1e-4
        self._expect_fail(lambda: v.verify_arm_d(d), "ARM_D_MXFP8_AUDIT")

        d = copy.deepcopy(self.data)
        d["arm_d"]["mxfp8_r5_fault_injection_gpu"]["faults"]["non_finite_output"]["caught"] = False
        self._expect_fail(lambda: v.verify_arm_d(d), "ARM_D_R5_FAULTS")

        d = copy.deepcopy(self.data)
        d["arm_d"]["mxfp8_k1152_single_dequant"]["stock_eager_warnings"] = 0
        self._expect_fail(lambda: v.verify_arm_d(d), "ARM_D_K1152")

        d = copy.deepcopy(self.data)
        d["arm_d"]["full_24l_steady_nvml_lifecycle"]["uncached_k128_only"]["speedup_vs_stock_x"] += 0.5
        self._expect_fail(lambda: v.verify_arm_d(d), "ARM_D_24L_SPEEDUP")

        d = copy.deepcopy(self.data)
        d["arm_d"]["full_24l_steady_nvml_lifecycle"]["p2a_kirchhoff_24g_k128_steady"]["nvml_steady"]["total_tokens"] = 0
        self._expect_fail(lambda: v.verify_arm_d(d), "NVML_TOK_PER_J")

        d = copy.deepcopy(self.data)
        d["arm_d"]["full_24l_steady_nvml_lifecycle"]["p2a_kirchhoff_24g_k128_steady"]["nvml_steady"]["tok_per_j"] += 5.0
        self._expect_fail(lambda: v.verify_arm_d(d), "NVML_TOK_PER_J")

        d = copy.deepcopy(self.data)
        d["arm_d"]["full_24l_steady_nvml_lifecycle"]["p2a_kirchhoff_24g_k128_steady"]["per_pass_cache_deltas"]["evictions"] = 1
        self._expect_fail(lambda: v.verify_arm_d(d), "ARM_D_24L_CACHE")

        # Arm D output GB/s rederivation & post_teardown_alloc_bytes bounds (P2-2, P2-4)
        d = copy.deepcopy(self.data)
        d["arm_d"]["mxfp8_k1152_single_dequant"]["k128_triton"]["gb_per_s"] += 5.0
        self._expect_fail(lambda: v.verify_arm_d(d), "ARM_D_GBS")

        d = copy.deepcopy(self.data)
        d["arm_d"]["post_teardown_alloc_bytes"] = 0
        v.verify_arm_d(d)
        d["arm_d"]["post_teardown_alloc_bytes"] = v.MAX_ARM_D_TEARDOWN_BYTES - 1
        v.verify_arm_d(d)
        d["arm_d"]["post_teardown_alloc_bytes"] = -1
        self._expect_fail(lambda: v.verify_arm_d(d), "ARM_D_TEARDOWN")
        d["arm_d"]["post_teardown_alloc_bytes"] = v.MAX_ARM_D_TEARDOWN_BYTES
        self._expect_fail(lambda: v.verify_arm_d(d), "ARM_D_TEARDOWN")
        d["arm_d"]["post_teardown_alloc_bytes"] = True
        self._expect_fail(lambda: v.verify_arm_d(d), "ARM_D_TEARDOWN")

    # --- R5 Kill-Gate Exact Boundary & Flip Controls (G1..G7) ---

    def test_09_r5_kill_gate_boundaries_all_seven(self) -> None:
        # 1. Tampered stored verdict rejected by verify_bundle
        d = copy.deepcopy(self.data)
        d["kill_gates"]["gates"]["G1_arm_a_u64_accuracy_cov"] = "PROMOTE"
        self._expect_fail(lambda: v.verify_bundle(_dump(d), self.pre_b, self.rep_b), "KILL_GATE_MISMATCH")

        # 2. Construct an all-PROMOTE synthetic clone & test EVERY boundary right on the razor edge!
        p = copy.deepcopy(self.data)
        # Make G1 pass right on NVFP4_g16 equality boundary (>=) and cov/cr/sqnr strict boundaries (>)
        for mk in v.ARM_A_MODELS:
            sm = p["arm_a"]["models"][mk]["summary"]
            sm["u64"]["quantizers"]["nvfp4_g16"]["mean_sqnr_db"] = sm["identity"]["quantizers"]["nvfp4_g16"]["mean_sqnr_db"]
            sm["u64"]["quantizers"]["nvfp4_g64"]["mean_cov_spectral_drift"] = sm["identity"]["quantizers"]["nvfp4_g64"]["mean_cov_spectral_drift"] - 1e-4
        # Make G3 pass right on every exact PREREGISTRATION.md:81 boundary (<= 2e-2 BF16, <= 1e-5 FP32, >= 1.25, <= 1.35, > 1000)
        kb = p["arm_a"]["h200_kernel_benchmarks"]
        kb["parity"]["triton_vs_dense_bf16_max_abs"] = 2e-2
        kb["parity"]["triton_vs_dense_f32_max_abs"] = 1e-5
        kb["geomean_u64_vs_gsr64_speedup_x"] = 1.25
        kb["max_u64_vs_block_h16_latency_ratio"] = 1.35
        kb["shapes"]["5376x21504"]["kernels"]["triton_u64_kron"]["gb_per_s"] = 1000.1
        # Make G6 pass right on exact 0.05 relative L2 cut boundary
        sc_q = p["arm_c"]["models"]["qwen3_14b"]["summary"]
        sc_q["w_white_zca64_opt_u64"]["nvfp4_g16"]["mean_rel_out_l2"] = 0.05800
        # Make G7 pass right on exact boundaries (>= 2.5, <= 2.50, <= 1500.0, stock_warnings >= 1, nvml sample >= 35, wall >= 1.9, power > 50)
        p["arm_d"]["mxfp8_k1152_single_dequant"]["speedup_x"] = 2.5
        p["arm_d"]["mxfp8_k1152_single_dequant"]["stock_eager_warnings"] = 1
        p["arm_d"]["mxfp8_k1152_single_dequant"]["stock_eager"]["nvml"]["sample_count"] = 35
        p["arm_d"]["mxfp8_k1152_single_dequant"]["stock_eager"]["nvml"]["wall_s"] = 1.9
        p["meta"]["estimated_usd"] = 2.50
        p["meta"]["gpu_wall_s"] = 1500.0
        # Set G2/G4/G5 right onto their exact boundaries too
        sm0 = p["arm_a"]["models"]["qwen3_14b"]["summary"]
        sm0["u64_wrong_inv_r5"]["quantizers"]["int4_g64"]["mean_sqnr_db"] = sm0["u64"]["quantizers"]["int4_g64"]["mean_sqnr_db"] - 15.0
        mb0 = p["arm_b"]["models"]["qwen3_14b"]
        mb0["bw16_gain_over_rm14_db"] = 0.030
        mb0["paired_z_bw16_vs_rm14"] = 5.0
        mb0["bw16_gain_over_z16_db"] = 0.70
        mb0["unclipped_rate_matched"]["bw16_int"]["abs_sqnr_diff_db"] = 1e-9
        mb0["unclipped_rate_matched"]["bw16_int"]["max_block_rel_err_diff"] = 1e-9
        mb0["unclipped_rate_matched"]["lambda_a_rm14"]["mean_block_rel_err_diff"] = 1e-3
        mb0["unclipped_rate_matched"]["lambda_a_rm14"]["broken_block_fraction_1e6"] = 0.50

        kg_all = v.rederive_kill_gates(p)
        self.assertEqual(kg_all["overall_status"], "ALL_PROMOTED")
        self.assertEqual(kg_all["promoted_count"], 7)

        # Now flip each strict/inclusive boundary one at a time and assert gate flips to FALSIFIED!
        def _flip_check(mut_fn: Any, gkey: str) -> None:
            q = copy.deepcopy(p)
            mut_fn(q)
            self.assertEqual(v.rederive_kill_gates(q)["gates"][gkey], "FALSIFIED", f"{gkey} failed to flip")

        # G1 boundaries
        _flip_check(lambda q: q["arm_a"]["models"]["qwen3_14b"]["summary"]["u64"]["quantizers"]["int4_g64"].__setitem__("mean_sqnr_db", q["arm_a"]["models"]["qwen3_14b"]["summary"]["had163"]["quantizers"]["int4_g64"]["mean_sqnr_db"]), "G1_arm_a_u64_accuracy_cov")
        _flip_check(lambda q: q["arm_a"]["models"]["qwen3_14b"]["summary"]["u64"]["quantizers"]["nvfp4_g64"].__setitem__("mean_cov_spectral_drift", q["arm_a"]["models"]["qwen3_14b"]["summary"]["identity"]["quantizers"]["nvfp4_g64"]["mean_cov_spectral_drift"]), "G1_arm_a_u64_accuracy_cov")
        _flip_check(lambda q: q["arm_a"]["models"]["qwen3_14b"]["summary"]["u64"].__setitem__("mean_cr_peak", q["arm_a"]["models"]["qwen3_14b"]["summary"]["had163"]["mean_cr_peak"]), "G1_arm_a_u64_accuracy_cov")
        _flip_check(lambda q: q["arm_a"]["models"]["qwen3_14b"]["summary"]["u64"]["quantizers"]["nvfp4_g16"].__setitem__("mean_sqnr_db", q["arm_a"]["models"]["qwen3_14b"]["summary"]["identity"]["quantizers"]["nvfp4_g16"]["mean_sqnr_db"] - 1e-4), "G1_arm_a_u64_accuracy_cov")
        # G2 boundaries (incl. matrix_count, len(matrices), u64_shuffled_null finiteness)
        _flip_check(lambda q: q["arm_a"]["bf16_matrix_ortho_errors"].__setitem__("gsr64", 1e-3), "G2_arm_a_ortho_and_r5_wrong_inv")
        _flip_check(lambda q: q["arm_a"]["models"]["qwen3_14b"].__setitem__("matrix_count", 20), "G2_arm_a_ortho_and_r5_wrong_inv")
        _flip_check(lambda q: q["arm_a"]["models"]["qwen3_14b"]["matrices"].pop(next(iter(q["arm_a"]["models"]["qwen3_14b"]["matrices"]))), "G2_arm_a_ortho_and_r5_wrong_inv")
        _flip_check(lambda q: q["arm_a"]["models"]["qwen3_14b"]["summary"]["u64_wrong_inv_r5"]["quantizers"]["int4_g64"].__setitem__("mean_sqnr_db", 5.0), "G2_arm_a_ortho_and_r5_wrong_inv")
        _flip_check(lambda q: q["arm_a"]["models"]["qwen3_14b"]["summary"]["u64_wrong_inv_r5"]["quantizers"]["int4_g64"].__setitem__("mean_sqnr_db", q["arm_a"]["models"]["qwen3_14b"]["summary"]["u64"]["quantizers"]["int4_g64"]["mean_sqnr_db"] - 14.99), "G2_arm_a_ortho_and_r5_wrong_inv")
        _flip_check(lambda q: q["arm_a"]["models"]["qwen3_14b"]["summary"]["u64_shuffled_null"]["quantizers"]["int4_g64"].__setitem__("mean_sqnr_db", float("nan")), "G2_arm_a_ortho_and_r5_wrong_inv")
        # G3 boundaries (P1-1: exact <= 1e-5 FP32 + <= 2e-2 BF16 + all_finite + actual 0.015526 rejection!)
        _flip_check(lambda q: q["arm_a"]["h200_kernel_benchmarks"]["parity"].__setitem__("all_finite", False), "G3_arm_a_h200_triton_speed")
        _flip_check(lambda q: q["arm_a"]["h200_kernel_benchmarks"]["parity"].__setitem__("triton_vs_dense_bf16_max_abs", 2.01e-2), "G3_arm_a_h200_triton_speed")
        _flip_check(lambda q: q["arm_a"]["h200_kernel_benchmarks"]["parity"].__setitem__("triton_vs_dense_f32_max_abs", 1.01e-5), "G3_arm_a_h200_triton_speed")
        _flip_check(lambda q: q["arm_a"]["h200_kernel_benchmarks"]["parity"].__setitem__("triton_vs_dense_f32_max_abs", 0.015526), "G3_arm_a_h200_triton_speed")
        _flip_check(lambda q: q["arm_a"]["h200_kernel_benchmarks"].__setitem__("geomean_u64_vs_gsr64_speedup_x", 1.249), "G3_arm_a_h200_triton_speed")
        _flip_check(lambda q: q["arm_a"]["h200_kernel_benchmarks"].__setitem__("max_u64_vs_block_h16_latency_ratio", 1.351), "G3_arm_a_h200_triton_speed")
        _flip_check(lambda q: q["arm_a"]["h200_kernel_benchmarks"]["shapes"]["5376x21504"]["kernels"]["triton_u64_kron"].__setitem__("gb_per_s", 1000.0), "G3_arm_a_h200_triton_speed")
        # G4 boundaries (incl. n_blocks & 100% membership)
        _flip_check(lambda q: q["arm_b"]["models"]["qwen3_14b"].__setitem__("n_blocks", 16384), "G4_arm_b_bw16_lattice_gain")
        _flip_check(lambda q: q["arm_b"]["models"]["qwen3_14b"].__setitem__("bw16_gain_over_rm14_db", 0.0299), "G4_arm_b_bw16_lattice_gain")
        _flip_check(lambda q: q["arm_b"]["models"]["qwen3_14b"].__setitem__("paired_z_bw16_vs_rm14", 4.99), "G4_arm_b_bw16_lattice_gain")
        _flip_check(lambda q: q["arm_b"]["models"]["qwen3_14b"].__setitem__("bw16_gain_over_z16_db", 0.699), "G4_arm_b_bw16_lattice_gain")
        _flip_check(lambda q: q["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["bw16_int"]["membership_q16"].__setitem__("valid_count", 32767), "G4_arm_b_bw16_lattice_gain")
        # G5 boundaries
        _flip_check(lambda q: q["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["bw16_int"].__setitem__("abs_sqnr_diff_db", 1.1e-9), "G5_arm_b_q16_automorphism")
        _flip_check(lambda q: q["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["bw16_int"].__setitem__("max_block_rel_err_diff", 1.1e-9), "G5_arm_b_q16_automorphism")
        _flip_check(lambda q: q["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["lambda_a_rm14"].__setitem__("abs_sqnr_diff_db", 1e-6), "G5_arm_b_q16_automorphism")
        _flip_check(lambda q: q["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["lambda_a_rm14"].__setitem__("mean_block_rel_err_diff", 9.9e-4), "G5_arm_b_q16_automorphism")
        _flip_check(lambda q: q["arm_b"]["models"]["qwen3_14b"]["unclipped_rate_matched"]["lambda_a_rm14"].__setitem__("broken_block_fraction_1e6", 0.499), "G5_arm_b_q16_automorphism")
        # G6 boundaries
        _flip_check(lambda q: q["arm_c"]["models"]["qwen3_14b"]["summary"]["w_white_zca64_opt_u64"]["nvfp4_g16"].__setitem__("mean_rel_out_l2", q["arm_c"]["models"]["qwen3_14b"]["summary"]["w_white_zca64_opt"]["nvfp4_g16"]["mean_rel_out_l2"]), "G6_arm_c_w_white_u64_layer_mse")
        # Exact 5% cut boundary on qwen3_14b: set cand = h16 * 0.95 (passes), then h16 * 0.951 (fails)
        p_g6 = copy.deepcopy(p)
        h16_val = p_g6["arm_c"]["models"]["qwen3_14b"]["summary"]["block_h16"]["nvfp4_g64"]["mean_rel_out_l2"]
        p_g6["arm_c"]["models"]["qwen3_14b"]["summary"]["w_white_zca64_opt_u64"]["nvfp4_g64"]["mean_rel_out_l2"] = h16_val * 0.95
        self.assertEqual(v.rederive_kill_gates(p_g6)["gates"]["G6_arm_c_w_white_u64_layer_mse"], "PROMOTE")
        _flip_check(lambda q: q["arm_c"]["models"]["qwen3_14b"]["summary"]["w_white_zca64_opt_u64"]["nvfp4_g64"].__setitem__("mean_rel_out_l2", h16_val * 0.951), "G6_arm_c_w_white_u64_layer_mse")
        _flip_check(lambda q: q["arm_c"]["models"]["qwen3_14b"]["summary"]["w_white_zca64_opt_u64_wrong_inv_r5"]["nvfp4_g64"].__setitem__("mean_rel_out_l2", 0.50), "G6_arm_c_w_white_u64_layer_mse")
        _flip_check(lambda q: q["arm_c"]["models"]["qwen3_14b"]["summary"]["w_white_diag_shuffled_null"]["nvfp4_g64"].__setitem__("mean_rel_out_l2", q["arm_c"]["models"]["qwen3_14b"]["summary"]["w_white_diag_half_u64"]["nvfp4_g64"]["mean_rel_out_l2"]), "G6_arm_c_w_white_u64_layer_mse")
        # G7 boundaries (all standalone PREREGISTRATION.md:85 clauses!)
        _flip_check(lambda q: q["arm_d"]["mxfp8_row0_audits"].pop("layer20_dn_k1152"), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_row0_audits"]["layer20_dn_k1152"].__setitem__("passed", False), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_row0_audits"]["layer20_dn_k1152"].__setitem__("full_128e_bit_exact_vs_stock_halo", False), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_row0_audits"]["layer20_dn_k1152"].__setitem__("row0_ref_max_abs", 1e-6), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_row0_audits"]["layer20_dn_k1152"].__setitem__("boundary_tile_max_abs", 1e-6), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_row0_audits"]["layer20_dn_k1152"].__setitem__("failure_codes", ["ERR"]), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_r5_fault_injection_gpu"].__setitem__("caught_count", 5), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_r5_fault_injection_gpu"]["faults"]["non_finite_output"].__setitem__("caught", False), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_k1152_single_dequant"].__setitem__("bit_exact_delta0", False), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_k1152_single_dequant"].__setitem__("k128_eager_warnings", 1), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_k1152_single_dequant"].__setitem__("stock_eager_warnings", 0), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_k1152_single_dequant"].__setitem__("speedup_x", 2.499), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_k1152_single_dequant"]["stock_eager"]["nvml"].__setitem__("telemetry_complete", False), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_k1152_single_dequant"]["stock_eager"]["nvml"].__setitem__("sample_count", 34), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_k1152_single_dequant"]["stock_eager"]["nvml"].__setitem__("wall_s", 1.89), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_k1152_single_dequant"]["stock_eager"]["nvml"].__setitem__("poll_fail", 1), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_k1152_single_dequant"]["stock_eager"]["nvml"].__setitem__("thr_fail", 1), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_k1152_single_dequant"]["stock_eager"]["nvml"].__setitem__("nvml_avg_power_w", 50.0), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["arm_d"]["mxfp8_k1152_single_dequant"]["stock_eager"]["nvml"].__setitem__("disclaimer", "bad"), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["meta"].__setitem__("estimated_usd", 2.501), "G7_arm_d_mxfp8_and_steady_nvml")
        _flip_check(lambda q: q["meta"].__setitem__("gpu_wall_s", 1500.1), "G7_arm_d_mxfp8_and_steady_nvml")

    # --- R5 REPORT.md Table Parity Controls ---

    def test_10_r5_report_parity_every_table(self) -> None:
        self._expect_fail(lambda: v.verify_report_parity(self.data, self.rep_b + b"\r\n"), "REPORT_CRLF")
        txt = self.rep_b.decode("utf-8")

        # Trailing table EOF flush branch in _parse_md_tables
        self.assertEqual(len(v._parse_md_tables("| a | b |\n|---|---|\n| 1 | 2 |")), 1)

        # Wrong table count
        self._expect_fail(lambda: v.verify_report_parity(self.data, b"| a |\n|---|\n| 1 |\n"), "REPORT_TABLE_COUNT")

        def _sub(old: str, new: str) -> bytes:
            self.assertIn(old, txt, f"Needle missing in REPORT.md: {old!r}")
            return txt.replace(old, new, 1).encode("utf-8")

        def _dup_row(victim_prefix: str, clone_prefix: str) -> bytes:
            lines = txt.splitlines()
            clone_line = next(ln for ln in lines if ln.startswith(clone_prefix))
            replaced = False
            out_lines = []
            for ln in lines:
                if (not replaced) and ln.startswith(victim_prefix):
                    out_lines.append(clone_line)
                    replaced = True
                else:
                    out_lines.append(ln)
            self.assertTrue(replaced, f"Missing victim row: {victim_prefix!r}")
            return ("\n".join(out_lines) + "\n").encode("utf-8")

        # Duplicate-row R5 controls for Tables 1..6 (same row count & valid per-row values, caught by unique-key set!)
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _dup_row("| `G7_arm_d_mxfp8_and_steady_nvml` |", "| `G1_arm_a_u64_accuracy_cov` |")),
            "REPORT_KG_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _dup_row("| `gemma4_31b` | `u64_wrong_inv_r5` |", "| `gemma4_26b_a4b` | `identity` |")),
            "REPORT_A_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _dup_row("| `5376x21504` | `pytorch_gsr64_dense` |", "| `5120x5120` | `triton_u64_kron` |")),
            "REPORT_K_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _dup_row("| `gemma4_31b` | `z16_scalar` |", "| `qwen3_14b` | `bw16_int` |")),
            "REPORT_B_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _dup_row("| `gemma4_31b` | `w_white_zca64_opt_u64_wrong_inv_r5` |", "| `qwen3_14b` | `w_white_diag` |")),
            "REPORT_C_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _dup_row("| `24l_p2a_kirchhoff_24g_k128_steady` |", "| `mxfp8_k1152_stock_eager` |")),
            "REPORT_D_PARITY",
        )

        # Table 0 row drop + numeric/teardown tamper (P1-3, P2-2)
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| Teardown Residual Allocation |", "dropped")),
            "REPORT_T0_ROWS",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("**`185.946 s`**", "**`199.999 s`**")),
            "REPORT_T0_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("`700.6 MiB`", "`999.9 MiB`")),
            "REPORT_T0_PARITY",
        )

        # Tamper each table: row drop & numeric tamper (ALL columns incl. previously skipped 11 cols!)
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `G7_arm_d_mxfp8_and_steady_nvml` |", "dropped")),
            "REPORT_KG_ROWS",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `G1_arm_a_u64_accuracy_cov` | Arm A | **`FALSIFIED`** |", "| `G1_arm_a_u64_accuracy_cov` | Arm A | **`PROMOTE`** |")),
            "REPORT_KG_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `gemma4_31b` | `u64_wrong_inv_r5` |", "dropped")),
            "REPORT_A_ROWS",
        )
        cr_q = f"{self.data['arm_a']['models']['qwen3_14b']['summary']['u64']['mean_cr_peak']:.4f}"
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub(f"| `qwen3_14b` | `u64` | `{cr_q}` |", "| `qwen3_14b` | `u64` | `99.9999` |")),
            "REPORT_A_PARITY",
        )
        # Table 2 cov_spectral_drift columns 5, 7, 9
        self._expect_fail(
            lambda: v.verify_report_parity(
                self.data,
                _sub("| `qwen3_14b` | `u64` | `14.0779` | `1.0333` | `20.4278` | `0.0046` |", "| `qwen3_14b` | `u64` | `14.0779` | `1.0333` | `20.4278` | `0.9999` |"),
            ),
            "REPORT_A_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(
                self.data,
                _sub("| `19.4935` | `0.0083` | `19.3963` | `0.0162` |", "| `19.4935` | `0.9999` | `19.3963` | `0.0162` |"),
            ),
            "REPORT_A_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(
                self.data,
                _sub("| `19.4935` | `0.0083` | `19.3963` | `0.0162` |", "| `19.4935` | `0.0083` | `19.3963` | `0.9999` |"),
            ),
            "REPORT_A_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `5376x21504` | `pytorch_gsr64_dense` |", "dropped")),
            "REPORT_K_ROWS",
        )
        ms_k = f"{self.data['arm_a']['h200_kernel_benchmarks']['shapes']['5376x21504']['kernels']['triton_u64_kron']['median_ms']:.5f}"
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub(f"| `5376x21504` | `triton_u64_kron` | `{ms_k}` |", "| `5376x21504` | `triton_u64_kron` | `9.99999` |")),
            "REPORT_K_PARITY",
        )
        # Table 3 col 6 (GB/J) & 4 B/elem header
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `41` | `5.387` |", "| `41` | `9.999` |")),
            "REPORT_K_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("R+W `GB/s` (4 B/elem)", "Effective `GB/s`")),
            "REPORT_K_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `gemma4_31b` | `z16_scalar` |", "dropped")),
            "REPORT_B_ROWS",
        )
        sq_b = f"{self.data['arm_b']['models']['qwen3_14b']['unclipped_rate_matched']['bw16_int']['sqnr_db_orig']:.6f}"
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub(f"| `qwen3_14b` | `bw16_int` | `{sq_b}` |", "| `qwen3_14b` | `bw16_int` | `10.000000` |")),
            "REPORT_B_PARITY",
        )
        # Table 4 cols 4, 5, 6 (|ΔSQNR|, Max |Δrel_err|, Mean |Δrel_err|)
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `5.868e-03` | `5.801e-02` | `3.079e-03` |", "| `9.999e-03` | `5.801e-02` | `3.079e-03` |")),
            "REPORT_B_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `5.868e-03` | `5.801e-02` | `3.079e-03` |", "| `5.868e-03` | `9.999e-02` | `3.079e-03` |")),
            "REPORT_B_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `5.868e-03` | `5.801e-02` | `3.079e-03` |", "| `5.868e-03` | `5.801e-02` | `9.999e-03` |")),
            "REPORT_B_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `gemma4_31b` | `w_white_zca64_opt_u64_wrong_inv_r5` |", "dropped")),
            "REPORT_C_ROWS",
        )
        l2_c = f"{self.data['arm_c']['models']['gemma4_31b']['summary']['w_white_zca64_opt_u64']['nvfp4_g16']['mean_rel_out_l2']:.6f}"
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub(f"| `gemma4_31b` | `w_white_zca64_opt_u64` | `{l2_c}` |", "| `gemma4_31b` | `w_white_zca64_opt_u64` | `0.999999` |")),
            "REPORT_C_PARITY",
        )
        # Table 5 cols 3, 5 (Out SQNR)
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `0.032900` | `30.2771` | `0.037222` | `29.1422` |", "| `0.032900` | `10.0000` | `0.037222` | `29.1422` |")),
            "REPORT_C_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `0.032900` | `30.2771` | `0.037222` | `29.1422` |", "| `0.032900` | `30.2771` | `0.037222` | `10.0000` |")),
            "REPORT_C_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `24l_p2a_kirchhoff_24g_k128_steady` |", "dropped")),
            "REPORT_D_ROWS",
        )
        ms_d = f"{self.data['arm_d']['mxfp8_k1152_single_dequant']['k128_triton']['median_ms']:.4f}"
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub(f"| `mxfp8_k1152_k128_triton` | `{ms_d}` |", "| `mxfp8_k1152_k128_triton` | `9.9999` |")),
            "REPORT_D_PARITY",
        )
        # Table 6 cols 2, 4, 6 (Speedup, Energy J, output GB/s or tok/J) & header qualifier
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `1.6462` | `2.280x` | `335.11` | `0.5401` | `42` | `412.74 output GB/s` |", "| `1.6462` | `9.999x` | `335.11` | `0.5401` | `42` | `412.74 output GB/s` |")),
            "REPORT_D_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `1.6462` | `2.280x` | `335.11` | `0.5401` | `42` | `412.74 output GB/s` |", "| `1.6462` | `2.280x` | `335.11` | `9.9999` | `42` | `412.74 output GB/s` |")),
            "REPORT_D_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("| `1.6462` | `2.280x` | `335.11` | `0.5401` | `42` | `412.74 output GB/s` |", "| `1.6462` | `2.280x` | `335.11` | `0.5401` | `42` | `999.99 output GB/s` |")),
            "REPORT_D_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("`412.74 output GB/s`", "`412.74 GB/s`")),
            "REPORT_D_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("Efficiency (`output GB/s` [2 B/elem] or `tok/J`)", "Efficiency (`GB/s` or `tok/J`)")),
            "REPORT_D_PARITY",
        )
        # Headline prose tamper controls (P1-3, P2-1, P1-1, P2-6)
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("`-0.042` to `-0.108 dB`", "`-0.044` to `-0.093 dB`")),
            "REPORT_PROSE_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("triton_vs_dense_f32_max_abs = 0.015526 > 1e-5", "triton_vs_dense_f32_max_abs = 0.000001 > 1e-5")),
            "REPORT_PROSE_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("`triton_vs_dense_f32_max_abs = 0.015526` (**independently", "`triton_vs_dense_f32_max_abs = 0.000001` (**independently")),
            "REPORT_PROSE_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub("first `8` experts (`[:8]` vs exact CPU reference)", "all experts")),
            "REPORT_PROSE_PARITY",
        )
        self._expect_fail(
            lambda: v.verify_report_parity(self.data, _sub(v.DISCLAIMER, "redacted")),
            "REPORT_NEEDLES",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
