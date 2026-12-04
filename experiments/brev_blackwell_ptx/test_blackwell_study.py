#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic 3x -I -B Test & R5 Negative-Control Suite for EXP-BREV-BLACKWELL-PTX."""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))
import verify_blackwell_study as vmod  # noqa: E402


def _make_synced_study_copy(dst: Path) -> Path:
    """Copy STUDY_DIR to dst and sync ONLY verify_blackwell_study.py in dst/SHA256SUMS.

    This keeps all 60 other pinned hashes verbatim while preventing ast.unparse
    null-mutant false kills during `aletheia mutate`.
    """
    shutil.copytree(STUDY_DIR, dst)
    manifest_p = dst / "SHA256SUMS"
    verifier_sha = hashlib.sha256((dst / "verify_blackwell_study.py").read_bytes()).hexdigest()
    new_lines: list[str] = []
    for ln in manifest_p.read_text(encoding="utf-8").splitlines():
        if ln.endswith("  verify_blackwell_study.py"):
            new_lines.append(f"{verifier_sha}  verify_blackwell_study.py")
        else:
            new_lines.append(ln)
    manifest_p.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return dst


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


class TestBlackwellStudyVerifier(unittest.TestCase):
    def _expect_err(self, code: str, fn: Any, *args: Any, **kwargs: Any) -> None:
        with self.assertRaises(vmod.VerifyError) as ctx:
            fn(*args, **kwargs)
        self.assertEqual(ctx.exception.code, code)

    def test_01_live_study_passes_integrity_and_honest_partial_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_study = _make_synced_study_copy(Path(td) / "study")
            v = vmod.verify_study(tmp_study)
            self.assertTrue(v["engineering_integrity_passed"])
            self.assertFalse(v["overall_pass"])
            self.assertEqual(v["verdict"], "PARTIAL_ARCHITECTURE_CONDITIONAL")
            self.assertEqual(v["gates_full_pass_count"], 5)
            self.assertEqual(v["gates_total_count"], 7)

            kg = v["kill_gates"]
            for gk in (
                "G1_blackwell_sm120_silicon_and_budget",
                "G2_holoemit_lean_to_blackwell_sm120_parity",
                "G4_privileged_root_ncu_8_of_8",
                "G5_steady_20hz_nvml_complete",
                "G6_3family_2026_zero_op_gauge_classification",
            ):
                self.assertIs(kg[gk]["pass"], True, msg=f"Expected PASS on {gk}")
            self.assertIs(kg["G3_blackwell_fused_kernels_parity_and_thue_morse"]["pass"], False)
            self.assertIs(kg["G7_3family_real_wikitext2_and_r5_controls"]["pass"], False)

            g1 = kg["G1_blackwell_sm120_silicon_and_budget"]
            self.assertEqual(g1["sha256sums_entries_verified"], 61)
            self.assertEqual(g1["sha256sums_skipped"], 0)
            self.assertLessEqual(g1["usd_to_done"], 12.00)
            self.assertEqual(g1["brev_instances_post_delete"], 0)

            g3 = kg["G3_blackwell_fused_kernels_parity_and_thue_morse"]
            self.assertEqual(len(g3["triton_ptxas_sm120_target_mismatch_rc255"]), 5)
            self.assertIs(g3["bw16_triton36_localization_receipted"], False)
            self.assertAlmostEqual(g3["rederived_geomeans"]["f32_dstar_u64_vs_gsr64"], 3.5806, places=4)

            g5 = kg["G5_steady_20hz_nvml_complete"]
            self.assertEqual(g5["arm_a2_peak_temp_c_range"], [37.0, 51.0])
            self.assertEqual(g5["arm_b3_nvml_pad_pct_by_model"]["ministral3_14b"], 40.74)
            self.assertEqual(g5["hw_or_thermal_throttles"], 0)

            g7 = kg["G7_3family_real_wikitext2_and_r5_controls"]
            self.assertEqual(len(g7["regression_rows"]), 6)
            self.assertIs(g7["b3_sinkhorn_branch_dead_arm_b_line_1141"], True)
            self.assertEqual(len(v["arm_a3_ncu_summary"]), 8)
            self.assertEqual(set(v["arm_b_models_summary"].keys()), set(vmod.MODELS))

    def test_02_r5_strict_types_json_and_strict_json_eq(self) -> None:
        self._expect_err("STRICT_INT_REQUIRED", vmod.require_strict_int, True, "b")
        self._expect_err("STRICT_INT_REQUIRED", vmod.require_strict_int, 1.0, "f")
        self.assertEqual(vmod.require_strict_int(7, "ok"), 7)

        self._expect_err("FINITE_FLOAT_REQUIRED", vmod.require_finite_float, False, "b")
        self._expect_err("FINITE_FLOAT_REQUIRED", vmod.require_finite_float, "1.0", "s")
        self._expect_err("NONFINITE_FLOAT", vmod.require_finite_float, float("nan"), "nan")
        self._expect_err("NONFINITE_FLOAT", vmod.require_finite_float, float("inf"), "inf")
        self.assertEqual(math.copysign(1.0, vmod.require_finite_float(-0.0, "nz")), 1.0)
        self.assertEqual(math.copysign(1.0, vmod._nz(-0.0, 4)), 1.0)

        self._expect_err("JSON_CRLF_FORBIDDEN", vmod.strict_json_loads, '{"a": 1}\r\n')
        self._expect_err("JSON_DUP_KEY", vmod.strict_json_loads, '{"a": 1, "a": 2}')
        self._expect_err("JSON_NONFINITE_CONST", vmod.strict_json_loads, '{"a": NaN}')
        self.assertEqual(vmod.strict_json_loads('{"a": 1}'), {"a": 1})

        self.assertTrue(vmod.strict_json_eq({"a": [1, True, "x"]}, {"a": [1, True, "x"]}))
        self.assertFalse(vmod.strict_json_eq(True, 1))
        self.assertFalse(vmod.strict_json_eq({"a": 1}, {"b": 1}))
        self.assertFalse(vmod.strict_json_eq([1, 2], [1]))
        self.assertFalse(vmod.strict_json_eq([1, 2], [1, 3]))

    def test_03_r5_geomean_thue_morse_and_timestamps(self) -> None:
        self._expect_err("EMPTY_GEOMEAN", vmod._geomean, [])
        self._expect_err("NONPOS_GEOMEAN", vmod._geomean, [1.0, 0.0])
        self._expect_err("NONPOS_GEOMEAN", vmod._geomean, [1.0, -1.0])
        self.assertAlmostEqual(vmod._geomean([2.0, 8.0]), 4.0, places=9)

        tm = vmod.verify_thue_morse_moments("ABBABAAB")
        self.assertEqual(tm, {"linear_moment_diff": 0, "quadratic_moment_diff": 0})
        self._expect_err("BAD_TM_SCHED", vmod.verify_thue_morse_moments, "ABBA")
        self._expect_err("UNBALANCED_TM", vmod.verify_thue_morse_moments, "AAAAABBB")
        self._expect_err("TM_MOMENT_NONZERO", vmod.verify_thue_morse_moments, "AAAABBBB")

        self.assertEqual(vmod.parse_utc_iso_epoch("2026-12-03T22:19:04Z", "t"), 1796336344)
        self._expect_err("BAD_UTC_ISO", vmod.parse_utc_iso_epoch, "2026-12-03 22:19:04", "bad")

        with tempfile.TemporaryDirectory() as td:
            p_ts = Path(td) / "ts.txt"
            self._expect_err("MISSING_BREV_TS", vmod.parse_brev_epoch_file, p_ts)
            p_ts.write_text("2026-12-03T22:19:04Z\n", encoding="utf-8")
            self._expect_err("BAD_BREV_TS_LINE", vmod.parse_brev_epoch_file, p_ts)
            p_ts.write_text("2026-12-03T22:19:04Z 1796336345\n", encoding="utf-8")
            self._expect_err("BREV_TS_EPOCH_MISMATCH", vmod.parse_brev_epoch_file, p_ts)

        # Exact boundaries for validate_brev_timeline_and_budget
        r_eq = vmod.validate_brev_timeline_and_budget(0, 10, 10, 20, 20, 20, 20)
        self.assertEqual(r_eq["wall_to_done_s"], 20)
        r_maxw = vmod.validate_brev_timeline_and_budget(0, 10, 10, 20, 9000, 9000, 9000)
        self.assertEqual(r_maxw["wall_to_done_s"], 9000)
        r_maxb = vmod.validate_brev_timeline_and_budget(0, 10, 10, 20, 7200, 7200, 7200, hourly_usd=6.0)
        self.assertEqual(r_maxb["usd_to_done"], 12.0)

        self._expect_err("G1_ORDER_START_READY", vmod.validate_brev_timeline_and_budget, 10, 10, 10, 20, 20, 20, 20)
        self._expect_err("G1_ORDER_READY_WORK", vmod.validate_brev_timeline_and_budget, 0, 11, 10, 20, 20, 20, 20)
        self._expect_err("G1_ORDER_WORK_WINDOW", vmod.validate_brev_timeline_and_budget, 0, 10, 20, 20, 30, 30, 30)
        self._expect_err("G1_ORDER_WORK_DEL", vmod.validate_brev_timeline_and_budget, 0, 10, 10, 21, 20, 20, 20)
        self._expect_err("G1_ORDER_DEL_DONE", vmod.validate_brev_timeline_and_budget, 0, 10, 10, 20, 21, 20, 25)
        self._expect_err("G1_ORDER_LS_DONE", vmod.validate_brev_timeline_and_budget, 0, 10, 10, 20, 20, 20, 19)
        self._expect_err("G1_BUDGET_EXCEEDED", vmod.validate_brev_timeline_and_budget, 0, 10, 10, 20, 7201, 7201, 7201, hourly_usd=6.0)
        self._expect_err("G1_WALL_EXCEEDED", vmod.validate_brev_timeline_and_budget, 0, 10, 10, 20, 9001, 9001, 9001)

    def test_04_r5_sha256sums_full_manifest_verification(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "manifest_case"
            d.mkdir()
            self._expect_err("MISSING_SHA256SUMS", vmod.verify_sha256sums, d)

            f1 = d / "a.txt"
            f1.write_text("hello\n", encoding="utf-8")
            sha1 = hashlib.sha256(b"hello\n").hexdigest()
            m_p = d / "SHA256SUMS"

            m_p.write_bytes(f"{sha1}  a.txt\r\n".encode("utf-8"))
            self._expect_err("SHA256SUMS_CRLF", vmod.verify_sha256sums, d)

            m_p.write_text("\n", encoding="utf-8")
            self._expect_err("EMPTY_SHA256SUMS", vmod.verify_sha256sums, d)

            m_p.write_text("not_a_sha  a.txt\n", encoding="utf-8")
            self._expect_err("SHA256SUMS_BAD_LINE", vmod.verify_sha256sums, d)

            m_p.write_text(f"{sha1}  ../escape.txt\n", encoding="utf-8")
            self._expect_err("SHA256SUMS_UNSAFE_PATH", vmod.verify_sha256sums, d)

            m_p.write_text(f"{sha1}  a.txt\n{sha1}  a.txt\n", encoding="utf-8")
            self._expect_err("SHA256SUMS_DUP_ENTRY", vmod.verify_sha256sums, d)

            m_p.write_text(f"{sha1}  a.txt\n{sha1}  missing.txt\n", encoding="utf-8")
            self._expect_err("SHA256SUMS_MISSING_FILE", vmod.verify_sha256sums, d)

            bad_sha = "0" * 64
            m_p.write_text(f"{bad_sha}  a.txt\n", encoding="utf-8")
            self._expect_err("SHA256SUMS_MISMATCH", vmod.verify_sha256sums, d)

            m_p.write_text(f"{sha1}  a.txt\n", encoding="utf-8")
            (d / "extra.txt").write_text("untracked\n", encoding="utf-8")
            self._expect_err("SHA256SUMS_UNTRACKED_FILE", vmod.verify_sha256sums, d)
            (d / "extra.txt").unlink()

            sym_f = d / "sym.txt"
            os.symlink(f1, sym_f)
            self._expect_err("SHA256SUMS_SYMLINK_FORBIDDEN", vmod.verify_sha256sums, d)
            sym_f.unlink()

            sub = d / "sub"
            sub.mkdir()
            sym_d = d / "symdir"
            os.symlink(sub, sym_d)
            self._expect_err("SHA256SUMS_SYMLINK_FORBIDDEN", vmod.verify_sha256sums, d)
            sym_d.unlink()
            sub.rmdir()

            res = vmod.verify_sha256sums(d)
            self.assertEqual(res, {"entries_verified": 1, "skipped": 0})

    def test_05_r5_nvml_guards_and_exact_boundaries(self) -> None:
        good = {
            "telemetry_complete": True,
            "poll_ok": 35,
            "poll_fail": 0,
            "thr_ok": 35,
            "thr_fail": 0,
            "sample_count": 35,
            "steps": 1,
            "throttle_mask_or": 4,
            "wall_s": 1.9,
            "nvml_avg_power_w": 50.0,
            "energy_joules": 95.0,
            "energy_tok_per_j": 100.0,
            "energy_j_per_tok": 0.01,
            "peak_temp_c": 20.0,
            "gpu_name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
            "total_tokens": 9500,
        }
        self.assertEqual(vmod.verify_nvml_record(good, "exact_lower_bound"), (4, 20.0))
        good_hi = dict(
            good,
            nvml_avg_power_w=650.0,
            energy_joules=1235.0,
            total_tokens=123500,
            peak_temp_c=95.0,
        )
        self.assertEqual(vmod.verify_nvml_record(good_hi, "exact_upper_bound"), (4, 95.0))
        # Exact poll rate boundaries: 10.0 Hz (35 / 3.5) and 30.0 Hz (60 / 2.0)
        good_r10 = dict(good, wall_s=3.5, energy_joules=175.0, total_tokens=17500)
        vmod.verify_nvml_record(good_r10, "exact_10hz")
        good_r30 = dict(good, poll_ok=60, thr_ok=60, sample_count=60, wall_s=2.0, energy_joules=100.0, total_tokens=10000)
        vmod.verify_nvml_record(good_r30, "exact_30hz")
        # Exact tolerance boundaries for e_j (<=0.05*e_j), tpj (<=0.005*exp_tpj), jpt (<=0.005*exp_jpt)
        good_etol = dict(
            good,
            energy_joules=100.0,
            total_tokens=10000,
            energy_tok_per_j=100.5,
            energy_j_per_tok=0.01005,
        )
        vmod.verify_nvml_record(good_etol, "exact_tol_bound")
        good_jpt_exact = dict(
            good,
            poll_ok=40,
            thr_ok=40,
            sample_count=40,
            wall_s=4.0,
            nvml_avg_power_w=50.0,
            energy_joules=200.0,
            total_tokens=1,
            energy_tok_per_j=0.005,
            energy_j_per_tok=201.0,
        )
        vmod.verify_nvml_record(good_jpt_exact, "exact_jpt_bound")

        self._expect_err("NVML_INCOMPLETE", vmod.verify_nvml_record, dict(good, telemetry_complete=False), "inc")
        self._expect_err("NVML_POLL_FAIL", vmod.verify_nvml_record, dict(good, poll_ok=34, sample_count=34), "p34")
        self._expect_err("NVML_POLL_FAIL", vmod.verify_nvml_record, dict(good, poll_fail=1), "pf")
        self._expect_err("NVML_THR_FAIL", vmod.verify_nvml_record, dict(good, thr_ok=34), "t34")
        self._expect_err("NVML_THR_FAIL", vmod.verify_nvml_record, dict(good, thr_fail=1), "tf")
        self._expect_err("NVML_SAMPLE_COUNT_MISMATCH", vmod.verify_nvml_record, dict(good, sample_count=36), "sc")
        self._expect_err("NVML_STEPS_BAD", vmod.verify_nvml_record, dict(good, steps=0), "st0")
        self._expect_err("NVML_HW_THERMAL_THROTTLE", vmod.verify_nvml_record, dict(good, throttle_mask_or=64), "hw")
        self._expect_err("NVML_TOKENS_BAD", vmod.verify_nvml_record, dict(good, total_tokens=0), "tok0")
        self._expect_err("NVML_RANGE_BAD", vmod.verify_nvml_record, dict(good, wall_s=1.89), "ws")
        self._expect_err("NVML_RANGE_BAD", vmod.verify_nvml_record, dict(good, nvml_avg_power_w=49.9), "wlo")
        self._expect_err("NVML_RANGE_BAD", vmod.verify_nvml_record, dict(good, nvml_avg_power_w=650.1), "whi")
        self._expect_err("NVML_POLL_RATE_BAD", vmod.verify_nvml_record, dict(good, wall_s=3.6, energy_joules=180.0, total_tokens=18000), "rlo")
        self._expect_err("NVML_POLL_RATE_BAD", vmod.verify_nvml_record, dict(good, poll_ok=61, thr_ok=61, sample_count=61, wall_s=2.0, energy_joules=100.0, total_tokens=10000), "rhi")
        self._expect_err("NVML_TEMP_BAD", vmod.verify_nvml_record, dict(good, peak_temp_c=19.9), "tlo")
        self._expect_err("NVML_TEMP_BAD", vmod.verify_nvml_record, dict(good, peak_temp_c=95.1), "thi")
        self._expect_err("NVML_GPU_NAME_BAD", vmod.verify_nvml_record, dict(good, gpu_name="NVIDIA H100"), "gpu")
        self._expect_err("NVML_ENERGY_MISMATCH", vmod.verify_nvml_record, dict(good, energy_joules=80.0), "ej")
        self._expect_err("NVML_TPJ_MISMATCH", vmod.verify_nvml_record, dict(good, energy_tok_per_j=101.0), "tpj")
        self._expect_err("NVML_JPT_MISMATCH", vmod.verify_nvml_record, dict(good, energy_j_per_tok=0.011), "jpt")

    def test_06_r5_holoemit_sass_and_ncu_unit_guards(self) -> None:
        self.assertEqual(vmod.compute_holoemit_fnv64_ref(), vmod.EXPECTED_HOLOEMIT_FNV64)
        self._expect_err("G2_PTX_ENTRY_COUNT", vmod.extract_holoemit_lean_bodies, ".visible .entry a() {\n}\n")
        bad_ptx = "\n".join(f".visible .entry f{i}() {{\n  ret;\n}}" for i in range(3))
        self._expect_err("G2_PTX_BODY_BOUNDS", vmod.extract_holoemit_lean_bodies, bad_ptx)

        with tempfile.TemporaryDirectory() as td:
            p_sass = Path(td) / "bad.sass.txt"
            p_sass.write_text("/*0008*/ LOP3.LUT R1, R2, R3, R4, 0x96;\n/*0010*/ LDL R5, [R6];\n", encoding="utf-8")
            sc = vmod.parse_sass_counts(p_sass)
            self.assertEqual(sc["LOP3_LUT"], 1)
            self.assertEqual(sc["LDL"], 1)
            self._expect_err("MISSING_SASS", vmod.parse_sass_counts, Path(td) / "nope.sass")
            self._expect_err("MISSING_FILE", vmod.sha256_file, Path(td) / "nope.bin")

            src = STUDY_DIR / "results/ncu/triton_nvfp4_g16.csv"
            self._expect_err("MISSING_NCU_CSV", vmod.parse_ncu_csv, Path(td) / "absent.csv")
            p_cc = Path(td) / "wrong_cc.csv"
            p_cc.write_text(src.read_text(encoding="utf-8").replace('"12.0"', '"9.0"'), encoding="utf-8")
            self._expect_err("NCU_NOT_BLACKWELL", vmod.parse_ncu_csv, p_cc)
            p_short = Path(td) / "short.csv"
            p_short.write_text("\n".join(['"A","B"'] * 19) + "\n", encoding="utf-8")
            self._expect_err("NCU_CSV_TOO_SHORT", vmod.parse_ncu_csv, p_short)
            quoted = [ln for ln in src.read_text(encoding="utf-8").splitlines() if ln.startswith('"')]
            p_20 = Path(td) / "exact20.csv"
            p_20.write_text("\n".join(quoted[:20]) + "\n", encoding="utf-8")
            self._expect_err("NCU_MISSING_METRIC", vmod.parse_ncu_csv, p_20)

    def test_07_r5_g1_and_g2_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sd = Path(td) / "g1g2"
            rd = sd / "results"
            rd.mkdir(parents=True)
            shutil.copytree(STUDY_DIR / "kernels", sd / "kernels")
            shutil.copytree(STUDY_DIR / "results/arm_a1_holoemit", rd / "arm_a1_holoemit")
            for fn in (
                "brev_provision_start.txt",
                "brev_provision_ready.txt",
                "brev_delete_start.txt",
                "brev_delete_done.txt",
                "brev_ls_post_delete_zero.txt",
            ):
                shutil.copy2(STUDY_DIR / fn, sd / fn)
            for fn in ("start_utc.txt", "end_utc.txt", "gpu_summary.csv", "nvidia_smi_q.txt", "cuda_tools.txt", "env_versions.txt"):
                shutil.copy2(STUDY_DIR / "results" / fn, rd / fn)
            mi = {"entries_verified": 61, "skipped": 0}

            # G1 minimal 3-line brev_ls passes (kills >=3 -> >3 boundary flip)
            orig_ls = (sd / "brev_ls_post_delete_zero.txt").read_text(encoding="utf-8")
            (sd / "brev_ls_post_delete_zero.txt").write_text(
                '2026-12-03T23:26:09Z\nNo instances in org aska\n{"workspaces": null}\n', encoding="utf-8"
            )
            self.assertTrue(vmod.verify_g1_silicon_budget_teardown(sd, rd, mi)["pass"])
            (sd / "brev_ls_post_delete_zero.txt").write_text(orig_ls, encoding="utf-8")

            # G1 tamper cases
            (rd / "start_utc.txt").unlink()
            self._expect_err("G1_MISSING_WORKLOAD_UTC", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            shutil.copy2(STUDY_DIR / "results/start_utc.txt", rd / "start_utc.txt")

            (sd / "brev_ls_post_delete_zero.txt").unlink()
            self._expect_err("G1_MISSING_BREV_LS", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            (sd / "brev_ls_post_delete_zero.txt").write_text("2026-12-03T23:26:09Z\nshort\n", encoding="utf-8")
            self._expect_err("G1_BAD_BREV_LS", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            (sd / "brev_ls_post_delete_zero.txt").write_text("2026-12-03T23:26:09Z\n1 instance running\n{}\n", encoding="utf-8")
            self._expect_err("G1_BREV_LS_NONZERO", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            (sd / "brev_ls_post_delete_zero.txt").write_text("2026-12-03T23:26:09Z\nNo instances in org aska\nnojson\n", encoding="utf-8")
            self._expect_err("G1_BREV_LS_NO_JSON", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            (sd / "brev_ls_post_delete_zero.txt").write_text(
                '2026-12-03T23:26:09Z\nNo instances in org aska\n{"workspaces": ["active"]}\n', encoding="utf-8"
            )
            self._expect_err("G1_BREV_LS_WORKSPACES", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            (sd / "brev_ls_post_delete_zero.txt").write_text(orig_ls, encoding="utf-8")

            orig_csv = (rd / "gpu_summary.csv").read_text(encoding="utf-8")
            (rd / "gpu_summary.csv").unlink()
            self._expect_err("G1_MISSING_GPU_CSV", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            (rd / "gpu_summary.csv").write_text(orig_csv.splitlines()[0] + "\n", encoding="utf-8")
            self._expect_err("G1_GPU_CSV_ROW_COUNT", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            (rd / "gpu_summary.csv").write_text(orig_csv.replace("12.0", "9.0"), encoding="utf-8")
            self._expect_err("G1_GPU_SUMMARY_MISMATCH", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            (rd / "gpu_summary.csv").write_text(orig_csv, encoding="utf-8")

            orig_smi = (rd / "nvidia_smi_q.txt").read_text(encoding="utf-8")
            (rd / "nvidia_smi_q.txt").unlink()
            self._expect_err("G1_MISSING_NVIDIA_SMI", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            (rd / "nvidia_smi_q.txt").write_text("no gpu info\n", encoding="utf-8")
            self._expect_err("G1_NVIDIA_SMI_MISMATCH", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            (rd / "nvidia_smi_q.txt").write_text(orig_smi, encoding="utf-8")

            orig_tools = (rd / "cuda_tools.txt").read_text(encoding="utf-8")
            orig_env = (rd / "env_versions.txt").read_text(encoding="utf-8")
            (rd / "cuda_tools.txt").unlink()
            self._expect_err("G1_MISSING_ENV_RECEIPTS", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            (rd / "cuda_tools.txt").write_text("/usr/local/cuda/bin/ptxas\n", encoding="utf-8")
            self._expect_err("G1_CUDA_TOOLS_MISSING", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            (rd / "cuda_tools.txt").write_text(orig_tools, encoding="utf-8")
            (rd / "env_versions.txt").write_text("cc= (9, 0)\n", encoding="utf-8")
            self._expect_err("G1_ENV_VERSIONS_MISMATCH", vmod.verify_g1_silicon_budget_teardown, sd, rd, mi)
            (rd / "env_versions.txt").write_text(orig_env, encoding="utf-8")

            # G2 tamper cases
            ptx_p = sd / "kernels/holoemit.ptx"
            orig_ptx = ptx_p.read_text(encoding="utf-8")
            ptx_p.write_text(orig_ptx + "\n", encoding="utf-8")
            self._expect_err("G2_PTX_SHA_MISMATCH", vmod.verify_g2_holoemit, sd, rd)
            ptx_p.write_text(orig_ptx, encoding="utf-8")

            a1_p = rd / "arm_a1_holoemit/holoemit_blackwell_receipt.json"
            orig_a1 = a1_p.read_text(encoding="utf-8")
            d1 = json.loads(orig_a1)
            d1["hardware"]["sm_arch"] = "sm_90"
            _write_json(a1_p, d1)
            self._expect_err("G2_SM_ARCH", vmod.verify_g2_holoemit, sd, rd)
            a1_p.write_text(orig_a1, encoding="utf-8")

            vec_p = rd / "arm_a1_holoemit/holoemit_vec_sm_120.ptx"
            orig_vec = vec_p.read_text(encoding="utf-8")
            vec_p.unlink()
            self._expect_err("G2_MISSING_VEC_PTX", vmod.verify_g2_holoemit, sd, rd)
            vec_p.write_text("// tampered body\n", encoding="utf-8")
            self._expect_err("G2_VEC_BODY_ALTERED", vmod.verify_g2_holoemit, sd, rd)
            vec_p.write_text(orig_vec, encoding="utf-8")

            d1 = json.loads(orig_a1)
            d1["lean_body_sha256"]["holo_a16_syndrome"] = "0" * 64
            _write_json(a1_p, d1)
            self._expect_err("G2_LEAN_BODY_SHA_MISMATCH", vmod.verify_g2_holoemit, sd, rd)

            d1 = json.loads(orig_a1)
            d1["unmodified_ptx_compile_and_sass"]["returncode"] = 255
            _write_json(a1_p, d1)
            self._expect_err("G2_PTXAS_RC", vmod.verify_g2_holoemit, sd, rd)

            d1 = json.loads(orig_a1)
            d1["unmodified_ptx_compile_and_sass"]["entries"]["holo_a16_syndrome"]["registers"] = 13
            _write_json(a1_p, d1)
            self._expect_err("G2_UNMOD_REGS", vmod.verify_g2_holoemit, sd, rd)

            d1 = json.loads(orig_a1)
            d1["vectorized_exact_body_ptx_compile_and_sass"]["entries"]["holo_a16_syndrome_vec"]["registers"] = 17
            _write_json(a1_p, d1)
            self._expect_err("G2_VEC_REGS", vmod.verify_g2_holoemit, sd, rd)

            d1 = json.loads(orig_a1)
            d1["unmodified_ptx_compile_and_sass"]["sass_stats"]["sass_sha256"] = "0" * 64
            _write_json(a1_p, d1)
            self._expect_err("G2_SASS_SHA_MISMATCH", vmod.verify_g2_holoemit, sd, rd)

            sass_p = rd / "arm_a1_holoemit/holoemit_unmodified_sm_120.sass.txt"
            orig_sass = sass_p.read_text(encoding="utf-8")
            bad_sass = orig_sass + "\n/*0ff0*/ LDL R0, [R1];\n"
            sass_p.write_text(bad_sass, encoding="utf-8")
            d1 = json.loads(orig_a1)
            d1["unmodified_ptx_compile_and_sass"]["sass_stats"]["sass_sha256"] = hashlib.sha256(bad_sass.encode("utf-8")).hexdigest()
            _write_json(a1_p, d1)
            self._expect_err("G2_SASS_SPILL", vmod.verify_g2_holoemit, sd, rd)

            bad_ops = orig_sass.replace("LOP3.LUT", "XOR", 1)
            sass_p.write_text(bad_ops, encoding="utf-8")
            d1 = json.loads(orig_a1)
            d1["unmodified_ptx_compile_and_sass"]["sass_stats"]["sass_sha256"] = hashlib.sha256(bad_ops.encode("utf-8")).hexdigest()
            _write_json(a1_p, d1)
            self._expect_err("G2_SASS_OPS", vmod.verify_g2_holoemit, sd, rd)
            sass_p.write_text(orig_sass, encoding="utf-8")

            d1 = json.loads(orig_a1)
            d1["live_execution"]["fnv64_gpu"] = "0000000000000000"
            _write_json(a1_p, d1)
            self._expect_err("G2_LIVE_PARITY", vmod.verify_g2_holoemit, sd, rd)

    def test_08_r5_g3_arm_a2_and_g4_ncu_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td) / "results"
            shutil.copytree(STUDY_DIR / "results/arm_a2_kernels", rd / "arm_a2_kernels")
            shutil.copytree(STUDY_DIR / "results/ncu", rd / "ncu")

            a2_p = rd / "arm_a2_kernels/arm_a_blackwell_kernels_receipt.json"
            orig_a2 = a2_p.read_text(encoding="utf-8")

            def _tamper_a2(code: str, mut_fn: Any) -> None:
                d = json.loads(orig_a2)
                mut_fn(d)
                _write_json(a2_p, d)
                self._expect_err(code, vmod.verify_g3_arm_a2_kernels, rd)
                a2_p.write_text(orig_a2, encoding="utf-8")

            _tamper_a2("G3_SM_ARCH", lambda d: d["hardware"].__setitem__("sm_arch", "sm_90"))
            _tamper_a2("G3_BF16_ORTHO", lambda d: d["parity"]["bf16_ortho_errors"].__setitem__("u64", 1e-4))
            _tamper_a2("G3_F32_PARITY", lambda d: d["parity"].__setitem__("f32_ieee_dstar_u64_max_abs_err", 1e-4))
            _tamper_a2("G3_NVFP4_PARITY", lambda d: d["parity"].__setitem__("nvfp4_g16_triton_vs_ref_max_abs_err", 1e-3))
            _tamper_a2("G3_BW16_CUDA_PARITY", lambda d: d["parity"].__setitem__("bw16_int_cuda_exact_lattice_membership_rate", 0.99))
            _tamper_a2("G3_BW16_TRITON_DIAG_RANGE", lambda d: d["parity"].__setitem__("bw16_int_triton36_sm120_warp_slice_diag_membership_rate", 0.0))
            _tamper_a2("G3_BW16_TRITON_DIAG_RANGE", lambda d: d["parity"].__setitem__("bw16_int_triton36_sm120_warp_slice_diag_membership_rate", 1.0))

            # Exact dyadic boundary tests for speedups/geomeans (< 1/2048, > 1.5, > 10.0)
            def _mut_spd_exact(d: dict[str, Any]) -> None:
                rec = d["benchmarks"]["2048x5120"]["bf16_dstar_u64_vs_gsr64"]
                rec["slot_median_ms"] = [2.0 if c == "A" else 1.0 for c in rec["schedule"]]
                rec["speedup_x"] = 2.0 + vmod.SPEEDUP_TOL

            _tamper_a2("G3_SPEEDUP_MISMATCH", _mut_spd_exact)

            def _mut_gm_exact(d: dict[str, Any]) -> None:
                for sk in ("2048x5120", "2048x14336", "8192x5120", "8192x14336"):
                    rec = d["benchmarks"][sk]["bf16_dstar_u64_vs_gsr64"]
                    rec["slot_median_ms"] = [2.0 if c == "A" else 1.0 for c in rec["schedule"]]
                    rec["speedup_x"] = 2.0
                d["thue_morse_geomeans"]["bf16_dstar_u64_vs_gsr64"] = 2.0 + vmod.SPEEDUP_TOL

            _tamper_a2("G3_GEOMEAN_MISMATCH", _mut_gm_exact)

            def _mut_gm_low(d: dict[str, Any]) -> None:
                for sk in ("2048x5120", "2048x14336", "8192x5120", "8192x14336"):
                    rec = d["benchmarks"][sk]["bf16_dstar_had163_vs_block16"]
                    rec["slot_median_ms"] = [1.5 if c == "A" else 1.0 for c in rec["schedule"]]
                    rec["speedup_x"] = 1.5
                d["thue_morse_geomeans"]["bf16_dstar_had163_vs_block16"] = 1.5

            _tamper_a2("G3_GEOMEAN_LOW", _mut_gm_low)

            _tamper_a2("G3_QUANT_KEYS", lambda d: d["quant_benchmarks"].pop("bw16_int_2048x5120"))

            def _mut_qspd_exact(d: dict[str, Any]) -> None:
                qrec = d["quant_benchmarks"]["bw16_int_2048x5120"]
                qrec["slot_median_ms"] = [16.0 if c == "A" else 1.0 for c in qrec["schedule"]]
                qrec["speedup_x"] = 16.0 + vmod.SPEEDUP_TOL

            _tamper_a2("G3_QUANT_SPEEDUP_MISMATCH", _mut_qspd_exact)

            def _mut_qspd_low(d: dict[str, Any]) -> None:
                qrec = d["quant_benchmarks"]["bw16_int_2048x5120"]
                qrec["slot_median_ms"] = [10.0 if c == "A" else 1.0 for c in qrec["schedule"]]
                qrec["speedup_x"] = 10.0

            _tamper_a2("G3_QUANT_SPEEDUP_LOW", _mut_qspd_low)
            _tamper_a2("G3_CUDA_PTXAS", lambda d: d["sass_audits"]["bw16_int_cuda"].__setitem__("ptxas_rc", 255))
            _tamper_a2("G3_TRITON_PTX_SHA", lambda d: d["sass_audits"]["nvfp4_g16"].__setitem__("ptx_sha256", "0" * 64))
            _tamper_a2("G3_TRITON_SASS_SHA", lambda d: d["sass_audits"]["nvfp4_g16"]["sass_stats"].__setitem__("sass_sha256", "0" * 64))
            _tamper_a2("G3_TRITON_REGS", lambda d: d["sass_audits"]["nvfp4_g16"].__setitem__("triton_n_spills", 1))
            _tamper_a2("G3_TRITON_PTXAS_RC_UNEXPECTED", lambda d: d["sass_audits"]["nvfp4_g16"].__setitem__("ptxas_rc", 1))

            # Triton PTX missing .target sm_120a
            tptx_p = rd / "arm_a2_kernels/triton_sass/nvfp4_g16_sm_120.ptx"
            orig_tptx = tptx_p.read_text(encoding="utf-8")
            bad_tptx = orig_tptx.replace(".target sm_120a", ".target sm_90")
            tptx_p.write_text(bad_tptx, encoding="utf-8")
            _tamper_a2("G3_TRITON_TARGET_SM120A", lambda d: d["sass_audits"]["nvfp4_g16"].__setitem__("ptx_sha256", hashlib.sha256(bad_tptx.encode("utf-8")).hexdigest()))
            tptx_p.write_text(orig_tptx, encoding="utf-8")

            # Triton SASS LDL spill
            tsass_p = rd / "arm_a2_kernels/triton_sass/nvfp4_g16_sm_120.sass.txt"
            orig_tsass = tsass_p.read_text(encoding="utf-8")
            bad_tsass = orig_tsass + "\n/*0ff0*/ LDL R0, [R1];\n"
            tsass_p.write_text(bad_tsass, encoding="utf-8")
            _tamper_a2("G3_TRITON_SASS_SPILL", lambda d: d["sass_audits"]["nvfp4_g16"]["sass_stats"].__setitem__("sass_sha256", hashlib.sha256(bad_tsass.encode("utf-8")).hexdigest()))
            tsass_p.write_text(orig_tsass, encoding="utf-8")

            # G4 NCU spill rejection
            ncu_p = rd / "ncu/triton_dstar_u64_bf16.csv"
            orig_ncu = ncu_p.read_text(encoding="utf-8")
            ncu_p.write_text(orig_ncu.replace('"Local Memory Spilling Requests","","0"', '"Local Memory Spilling Requests","","4"'), encoding="utf-8")
            self._expect_err("G4_NCU_SPILL", vmod.verify_g4_ncu, rd)
            ncu_p.write_text(orig_ncu, encoding="utf-8")

    def test_09_r5_g6_and_g7_arm_b_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td) / "results"
            shutil.copytree(STUDY_DIR / "results/arm_b_models", rd / "arm_b_models")

            def _tamper_model(mk: str, code: str, mut_fn: Any) -> None:
                p = rd / f"arm_b_models/arm_b_{mk}_receipt.json"
                orig = p.read_text(encoding="utf-8")
                d = json.loads(orig)
                mut_fn(d)
                _write_json(p, d)
                self._expect_err(code, vmod.verify_arm_b_models, rd)
                p.write_text(orig, encoding="utf-8")

            _tamper_model("qwen35_27b", "G7_CORPUS_OVERLAP", lambda d: d["corpora_sha256"].__setitem__("eval_prompts_8x128", d["corpora_sha256"]["cal_prompts_16x128"]))
            _tamper_model("qwen35_27b", "G7_B1_NVFP4_ORDER", lambda d: d["part_b1_stratified_sqnr"]["summary"]["nvfp4_g16"]["d_star_u64"].__setitem__("mean_net_sqnr_db", 20.0))
            _tamper_model("qwen35_27b", "G7_B1_INT4_ORDER", lambda d: d["part_b1_stratified_sqnr"]["summary"]["int4_g64"]["d_star_u64"].__setitem__("mean_net_sqnr_db", 20.0))
            _tamper_model("qwen35_27b", "G7_B1_BW16_ORDER", lambda d: d["part_b1_stratified_sqnr"]["summary"]["bw16_g16"]["d_star_u64"].__setitem__("mean_net_sqnr_db", 26.5))
            _tamper_model("qwen35_27b", "G7_B1_R5_FAIL", lambda d: d["part_b1_stratified_sqnr"]["summary"]["nvfp4_g16"]["r5_wrong_inv"].__setitem__("mean_net_sqnr_db", 10.0))

            _tamper_model("ministral3_14b", "G6_MLP_F64_ERR", lambda d: d["part_b2_zero_op_gauge_blocks"]["L2"]["mlp_bilinear_up_down"].__setitem__("pre_quant_max_abs_err_dstar_f64", 1e-10))
            def _mut_gfb_exact(d: dict[str, Any]) -> None:
                q = d["part_b2_zero_op_gauge_blocks"]["L2"]["mlp_bilinear_up_down"]["quantizers"]["nvfp4_g16"]
                q["d_star_u64_r05_sqnr_db"] = 20.5
                q["d_star_u64_plus_gfb_zero_down_scale_sqnr_db"] = 20.5 + vmod.GFB_DB_TOL

            _tamper_model("ministral3_14b", "G6_MLP_GFB_DIFF", _mut_gfb_exact)
            _tamper_model("ministral3_14b", "G6_VO_R5_RIGIDITY", lambda d: d["part_b2_zero_op_gauge_blocks"]["L2"]["attn_v_to_o"].__setitem__("r5_gqa_rigidity_err", 0.1))
            _tamper_model("ministral3_14b", "G6_VO_GL_ERR", lambda d: d["part_b2_zero_op_gauge_blocks"]["L2"]["attn_v_to_o"].__setitem__("active_subgroup_exact_f64_err", 1e-10))
            _tamper_model("qwen35_27b", "G6_VO_DIAG_ERR", lambda d: d["part_b2_zero_op_gauge_blocks"]["L3"]["attn_v_to_o"].__setitem__("pre_quant_max_abs_err_O_dh_f32", 1.0))
            _tamper_model("gemma4_31b", "G6_VO_ORTH_ERR", lambda d: d["part_b2_zero_op_gauge_blocks"]["L2"]["attn_v_to_o"].__setitem__("pre_quant_max_abs_err_Diag_dh_f32", 1.0))
            _tamper_model("ministral3_14b", "G6_SYM_CLASSES", lambda d: d["architecture"].__setitem__("vo_symmetry_classes", ["O_dh_vnorm"]))

            _tamper_model("qwen35_27b", "G7_B3_ARMS_MISMATCH", lambda d: d["part_b3_full_model_wikitext2"].pop("nvfp4_g16__s14_u64"))
            _tamper_model("qwen35_27b", "G7_B3_BF16_PPL", lambda d: d["part_b3_full_model_wikitext2"]["bf16_reference"].__setitem__("ppl", 40.0))

            def _mut_wrong_inv_exact(d: dict[str, Any]) -> None:
                b3 = d["part_b3_full_model_wikitext2"]
                nll = b3["bf16_reference"]["mean_nll"] + 5.0
                b3["nvfp4_g16__r5_wrong_inv"]["mean_nll"] = nll
                b3["nvfp4_g16__r5_wrong_inv"]["ppl"] = round(math.exp(nll), 4)

            _tamper_model("qwen35_27b", "G7_B3_R5_WRONG_INV", _mut_wrong_inv_exact)

            def _mut_shuf_exact(d: dict[str, Any]) -> None:
                b3 = d["part_b3_full_model_wikitext2"]
                b3["nvfp4_g16__r5_shuffled_cal"]["mean_nll"] = b3["nvfp4_g16__d_star_u64"]["mean_nll"]
                b3["nvfp4_g16__r5_shuffled_cal"]["ppl"] = b3["nvfp4_g16__d_star_u64"]["ppl"]

            _tamper_model("qwen35_27b", "G7_B3_R5_SHUF_CAL", _mut_shuf_exact)

            def _mut_ppl_exact(d: dict[str, Any]) -> None:
                av = d["part_b3_full_model_wikitext2"]["nvfp4_g16__s14_u64"]
                av["mean_nll"] = 0.0
                av["ppl"] = 1.0 + vmod.PPL_REL_TOL

            _tamper_model("qwen35_27b", "G7_B3_PPL_FORMULA", _mut_ppl_exact)

            def _mut_nvml_tok_lt(d: dict[str, Any]) -> None:
                av = d["part_b3_full_model_wikitext2"]["bf16_reference"]
                nv = av["nvml"]
                nv["total_tokens"] = av["n_tokens"] - 1
                nv["energy_tok_per_j"] = round(nv["total_tokens"] / nv["energy_joules"], 3)
                nv["energy_j_per_tok"] = nv["energy_joules"] / nv["total_tokens"]

            _tamper_model("qwen35_27b", "G5_B3_NVML_TOK_LT_EVAL", _mut_nvml_tok_lt)
            _tamper_model("qwen35_27b", "G7_B3_SIH_COUNT_MISMATCH", lambda d: d["part_b3_full_model_wikitext2"]["bw16_g16__full_stack_bw16"]["quant_meta"].__setitem__("sih_col_layers_applied", 0))

            def _mut_gemma_sih0_diverge(d: dict[str, Any]) -> None:
                av = d["part_b3_full_model_wikitext2"]["nvfp4_g16__full_stack_sih_col_sinkhorn"]
                av["mean_nll"] = av["mean_nll"] + 0.001
                av["ppl"] = round(math.exp(av["mean_nll"]), 4)

            _tamper_model("gemma4_31b", "G7_B3_SIH0_DEAD_SINKHORN_PARITY", _mut_gemma_sih0_diverge)

            def _mut_cut_exact(mk: str, q_prefix: str, target_cut: float) -> Any:
                def _fn(d: dict[str, Any]) -> None:
                    b3 = d["part_b3_full_model_wikitext2"]
                    bf = b3["bf16_reference"]["mean_nll"]
                    id_nll = b3[f"{q_prefix}__baseline_id"]["mean_nll"]
                    new_nll = bf + (1.0 - target_cut / 100.0) * (id_nll - bf)
                    b3[f"{q_prefix}__d_star_u64_zero_op_gauge"]["mean_nll"] = new_nll
                    b3[f"{q_prefix}__d_star_u64_zero_op_gauge"]["ppl"] = round(math.exp(new_nll), 4)
                    if mk == "gemma4_31b":
                        b3[f"{q_prefix}__full_stack_sih_col_sinkhorn"]["mean_nll"] = new_nll
                        b3[f"{q_prefix}__full_stack_sih_col_sinkhorn"]["ppl"] = round(math.exp(new_nll), 4)
                return _fn

            _tamper_model("qwen35_27b", "G7_QWEN_NVFP4_CUT_LOW", _mut_cut_exact("qwen35_27b", "nvfp4_g16", 50.0))
            _tamper_model("gemma4_31b", "G7_GEMMA_INT4_CUT_LOW", _mut_cut_exact("gemma4_31b", "int4_g64", 50.0))
            _tamper_model("qwen35_27b", "G7_QWEN_INT4_CUT_NONPOS", _mut_cut_exact("qwen35_27b", "int4_g64", 0.0))

    def test_10_r5_verify_study_nvml_count_and_check_verdict_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            self._expect_err("MISSING_RESULTS_DIR", vmod.verify_study, Path(td) / "absent")

            tmp_study = _make_synced_study_copy(Path(td) / "study")
            b3_p = tmp_study / "results/arm_b_models/arm_b_qwen35_27b_receipt.json"
            d = json.loads(b3_p.read_text(encoding="utf-8"))
            d["part_b3_full_model_wikitext2"]["nvfp4_g16__d_star_u64"].pop("nvml")
            _write_json(b3_p, d)
            # Re-pin modified b3_p in tmp_study/SHA256SUMS so we hit G5_NVML_COUNT_MISMATCH
            new_sha = hashlib.sha256(b3_p.read_bytes()).hexdigest()
            m_p = tmp_study / "SHA256SUMS"
            m_lines = [
                f"{new_sha}  results/arm_b_models/arm_b_qwen35_27b_receipt.json"
                if ln.endswith("  results/arm_b_models/arm_b_qwen35_27b_receipt.json")
                else ln
                for ln in m_p.read_text(encoding="utf-8").splitlines()
            ]
            m_p.write_text("\n".join(m_lines) + "\n", encoding="utf-8")
            self._expect_err("G5_NVML_COUNT_MISMATCH", vmod.verify_study, tmp_study)

            # check_verdict_file tests (missing, semantic drift, byte drift, exact pass)
            vp = Path(td) / "verdict.json"
            sample = {"a": 1, "b": True}
            self._expect_err("MISSING_VERDICT_FILE", vmod.check_verdict_file, sample, vp)
            vp.write_text(json.dumps({"a": 1, "b": 1}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            self._expect_err("CHECK_VERDICT_SEMANTIC_DRIFT", vmod.check_verdict_file, sample, vp)
            vp.write_text('{"a":1,"b":true}\n', encoding="utf-8")
            self._expect_err("CHECK_VERDICT_BYTE_DRIFT", vmod.check_verdict_file, sample, vp)
            vp.write_text(json.dumps(sample, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            vmod.check_verdict_file(sample, vp)


if __name__ == "__main__":
    unittest.main()
