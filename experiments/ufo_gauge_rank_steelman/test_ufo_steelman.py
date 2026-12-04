#!/usr/bin/env python3
"""Assertion-free unittest & mutation-killing test suite for verify_ufo_steelman.py.

Designed for 3x -I parity (-I -B, -I -O -B, -I -B -W error) and 100.0% kill rate
under `aletheia mutate --guards require` using self-contained temporary fixtures
(zero dependency on committed STAGE1_VERDICT.json on disk).
"""
from __future__ import annotations

import copy
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import exact_operators as eo  # noqa: E402
import verify_ufo_steelman as vus  # noqa: E402


def _make_seed_entry(
    seed: int,
    grokked: bool,
    grok_step: int | None,
    max_steps: int,
    final_acc: float,
    sepi_val: float,
    cgs_val: float,
    bbp_val: float,
    param_l2: float,
) -> dict:
    steps = [0, 1000, 2000, 3000, 4000, 5000]
    if grokked and grok_step is not None:
        steps[-1] = grok_step
    stop_step = grok_step if (grokked and grok_step is not None) else max_steps
    # Construct geometrically decaying tail for grokked, oscillating for non-grokked
    if grokked:
        tail = [0.95, 0.70, 0.55, 0.475, 0.4375, 0.41875]
    else:
        tail = [0.95, 0.96, 0.94, 0.97, 0.93, 0.95]
    return {
        "seed": seed,
        "grok_step_95": grok_step if grokked else None,
        "grok_step_99": grok_step if grokked else None,
        "grokked_95": grokked,
        "grokked_99": grokked,
        "final": {
            "stop_step": stop_step,
            "val_acc": final_acc,
            "val_loss": 0.01 if grokked else 4.5,
            "mlp_r_eff": 12.0 if sepi_val > 3.5 else 1.2,
            "mlp_s_epi": sepi_val,
            "resid_r_eff": 10.0,
            "bbp_ratio": bbp_val,
            "gs_overlap": 0.95 if grokked else 0.15,
            "c_gs_score": cgs_val,
            "param_l2": param_l2,
        },
        "trajectory": {
            "steps": steps,
            "val_acc": [1.0, 2.0, 10.0, 50.0, 90.0, final_acc] if grokked else [1.0, 1.1, 1.0, 1.2, 1.1, final_acc],
            "val_loss": [4.6, 4.0, 3.0, 1.5, 0.3, 0.01] if grokked else [4.6, 4.5, 4.6, 4.5, 4.6, 4.5],
            "train_loss": [4.6, 1.0, 0.1, 0.01, 0.001, 0.0001],
            "param_l2": [100.0, 105.0, 110.0, 115.0, 118.0, param_l2],
            "mlp_r_eff": [40.0, 30.0, 20.0, 15.0, 13.0, 12.0 if sepi_val > 3.5 else 1.2],
            "mlp_s_epi": [6.0, 5.5, 5.0, 4.8, 4.6, sepi_val],
            "mlp_kyfan_tail2": tail,
            "mlp_lam1_frac": [0.1, 0.15, 0.2, 0.22, 0.24, 0.25],
            "resid_r_eff": [30.0, 25.0, 20.0, 15.0, 12.0, 10.0],
            "resid_s_epi": [5.5, 5.2, 5.0, 4.9, 4.8, 4.7],
            "bbp_ratio": [1.0, 2.0, 5.0, 10.0, 18.0, bbp_val],
            "k_sup": [0.0, 1.0, 2.0, 3.0, 4.0, 4.0],
            "wishart_r42": [1.2, 1.5, 2.0, 2.5, 3.0, 3.2],
            "gs_overlap": [0.0, 0.4, 0.7, 0.85, 0.92, 0.95 if grokked else 0.15],
            "raw_axis_cos": [0.0, 0.2, 0.3, 0.4, 0.5, 0.55],
            "c_gs_score": [0.0, 0.1, 0.3, 0.5, 0.7, cgs_val] if grokked else [0.0, 0.05, 0.08, 0.06, 0.07, cgs_val],
        },
    }


def _build_fixture_dir(root: Path) -> tuple[dict, dict, dict, str, str]:
    prereg_src = STUDY_DIR / "PREREGISTRATION.json"
    prereg_bytes = prereg_src.read_bytes()
    prereg = json.loads(prereg_bytes.decode("utf-8"))
    (root / "PREREGISTRATION.json").write_bytes(prereg_bytes)
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()

    # Copy 3 minimal valid .py files into fixture for hygiene check
    for name in ("exact_operators.py", "verify_ufo_steelman.py", "a_dummy.py"):
        if name == "a_dummy.py":
            (root / name).write_text("X = 1\n", encoding="utf-8")
        else:
            (root / name).write_bytes((STUDY_DIR / name).read_bytes())

    grok_plan = {
        "wd003_baseline": (5, 84000),
        "wd000_baseline": (0, None),
        "wd003_inter_attn_scheduled": (8, 12000),
        "wd003_inter_attn_updates0": (7, 18000),
        "wd003_inter_attn_updates1": (3, 20000),
        "wd000_inter_attn_scheduled": (5, 16000),
        "wd000_inter_attn_updates0": (0, None),
        "wd000_inter_attn_updates1": (0, None),
        "wd003_inter_attn_svd": (6, 20000),
        "wd000_inter_attn_svd": (2, 22000),
        "wd003_intra_mlp_scheduled": (0, None),
        "wd000_intra_mlp_scheduled": (0, None),
        "wd003_xt04_intra_mlp_r6": (0, None),
        "wd000_xt04_intra_mlp_r6": (4, 4000),
        "r5_wrong_sign_hinge": (0, None),
        "r5_shuffled_labels": (0, None),
    }

    arms_out = []
    for acfg in prereg["arms"]:
        aid = acfg["arm_id"]
        n_grok, base_step = grok_plan[aid]
        seeds_data = []
        for idx, sid in enumerate(prereg["seeds"]):
            gr = idx < n_grok
            gstep = (base_step + idx * 500) if (gr and base_step is not None) else None
            if aid == "r5_shuffled_labels":
                acc, sepi, cgs, bbp = 1.2, 5.2, 0.08, 2.0
            elif aid == "r5_wrong_sign_hinge":
                acc, sepi, cgs, bbp = 2.0, 1.8, 0.02, 25.0
            elif gr:
                acc, sepi, cgs, bbp = 99.5, 4.9, 0.78, 22.0
            else:
                acc, sepi, cgs, bbp = 3.0, 2.4, 0.12, 8.0
            seeds_data.append(
                _make_seed_entry(sid, gr, gstep, int(acfg["max_steps"]), acc, sepi, cgs, bbp, 120.0 if gr else 140.0)
            )
        arms_out.append(
            {
                "arm_id": aid,
                "config": {k: v for k, v in acfg.items() if k != "group_id"},
                "group_elapsed_s": 10.0,
                "amortized_elapsed_s": 5.0,
                "steps_executed": int(acfg["max_steps"]),
                "gauge_audit": {
                    "o2_proj_drift": 1e-16,
                    "o2_raw_axis_cos": 0.6,
                    "gl_logit_max_drift_fp64": 1e-15,
                    "gl_param_l2_orig": 180.0,
                    "gl_param_l2_transformed": 212.0,
                    "gl_param_l2_rel_distort": 0.18,
                    "gl_vo_l2_rel_distort": 7.5,
                },
                "seeds": seeds_data,
            }
        )

    raw_obj = {
        "schema": "ufo_steelman_sweep_raw.v1",
        "prereg_sha256": prereg_sha,
        "gpu_name": "NVIDIA H100 80GB HBM3",
        "torch_version": "2.15.0",
        "cuda_version": "13.2",
        "seeds": prereg["seeds"],
        "peak_vram_mib": 5000.0,
        "total_gpu_s": 420.0,
        "arms": arms_out,
    }
    (root / "results").mkdir(parents=True, exist_ok=True)
    raw_text = json.dumps(raw_obj, indent=2, sort_keys=True) + "\n"
    (root / "results" / "sweep_raw.json").write_text(raw_text, encoding="utf-8")
    raw_sha = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

    receipt_obj = {
        "schema": "modal_spend_receipt.v1",
        "modal_profile": "ahraz-arifuddin",
        "gpu_type": "H100",
        "gpu_name": "NVIDIA H100 80GB HBM3",
        "timeout_cap_s": 900,
        "hard_cap_usd": 5.0,
        "prior_bench_gpu_s": 100.0,
        "sweep_gpu_s": 420.0,
        "total_gpu_s": 520.0,
        "client_wall_s": 430.0,
        "rate_usd_per_hr": 3.95,
        "conservative_rate_usd_per_hr": 4.5,
        "estimated_usd": 0.5706,
        "conservative_usd": 0.65,
        "within_hard_cap": True,
        "peak_vram_mib": 5000.0,
        "active_containers_post_teardown": 0,
        "teardown_verified_zero": True,
        "raw_results_sha256": raw_sha,
        "prereg_sha256": prereg_sha,
    }
    (root / "MODAL_SPEND_RECEIPT.json").write_text(
        json.dumps(receipt_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return prereg, raw_obj, receipt_obj, prereg_sha, raw_sha


class TestUfoSteelmanVerifier(unittest.TestCase):
    def _expect_code(self, code: str, fn) -> None:
        with self.assertRaises((vus.VerifierError, eo.SteelmanError)) as ctx:
            fn()
        self.assertEqual(ctx.exception.code, code)

    def test_primitives_and_strict_json(self) -> None:
        self.assertEqual(vus.require_int(5, "x", lo=5, hi=5), 5)
        self._expect_code("STRICT_INT_REQUIRED", lambda: vus.require_int(True, "x"))
        self._expect_code("STRICT_INT_REQUIRED", lambda: vus.require_int(1.0, "x"))
        self._expect_code("INT_OUT_OF_RANGE", lambda: vus.require_int(4, "x", lo=5))
        self._expect_code("INT_OUT_OF_RANGE", lambda: vus.require_int(6, "x", hi=5))

        self.assertEqual(vus.require_num(1.5, "x", lo=1.5, hi=1.5), 1.5)
        self.assertEqual(vus.require_num(2, "x", lo=1.0, hi=3.0), 2.0)
        self._expect_code("FINITE_NUM_REQUIRED", lambda: vus.require_num(False, "x"))
        self._expect_code("FINITE_NUM_REQUIRED", lambda: vus.require_num("1", "x"))
        self._expect_code("NON_FINITE_FLOAT", lambda: vus.require_num(float("inf"), "x"))
        self._expect_code("FLOAT_OUT_OF_RANGE", lambda: vus.require_num(0.9, "x", lo=1.0))
        self._expect_code("FLOAT_OUT_OF_RANGE", lambda: vus.require_num(1.1, "x", hi=1.0))

        h64 = "a" * 64
        self.assertEqual(vus.require_hex64(h64, "h"), h64)
        self._expect_code("HEX64_TYPE", lambda: vus.require_hex64(123, "h"))
        self._expect_code("HEX64_INVALID", lambda: vus.require_hex64("a" * 63, "h"))
        self._expect_code("HEX64_INVALID", lambda: vus.require_hex64("A" * 64, "h"))

        # Strict JSON edge cases
        self.assertEqual(vus.strict_json_loads('{"a":0.0,"b":-5,"c":"ok"}'), {"a": 0.0, "b": -5, "c": "ok"})
        self._expect_code("JSON_NOT_STR", lambda: vus.strict_json_loads(b"{}"))
        self._expect_code("CRLF_NOT_ALLOWED", lambda: vus.strict_json_loads('{"a":1}\r\n'))
        self._expect_code("JSON_DUP_KEY", lambda: vus.strict_json_loads('{"a":1,"a":2}'))
        self._expect_code("JSON_NON_FINITE", lambda: vus.strict_json_loads('{"a":NaN}'))
        self._expect_code("JSON_NON_FINITE", lambda: vus.strict_json_loads('{"a":Infinity}'))
        self._expect_code("JSON_FLOAT_OVERFLOW", lambda: vus.strict_json_loads('{"a":1e999}'))
        self._expect_code("JSON_FLOAT_UNDERFLOW", lambda: vus.strict_json_loads('{"a":1e-999}'))
        self._expect_code("JSON_NEG_ZERO", lambda: vus.strict_json_loads('{"a":-0.0}'))
        self._expect_code("JSON_INT_TOO_LARGE", lambda: vus.strict_json_loads('{"a":' + "9" * 129 + "}"))
        self.assertEqual(vus.strict_json_loads('{"a":' + "9" * 128 + "}")["a"], int("9" * 128))
        self._expect_code("JSON_DECODE_ERROR", lambda: vus.strict_json_loads("{bad"))

        # Strict JSON eq
        self.assertTrue(vus.strict_json_eq({"a": [1, 2.0, True, "s"]}, {"a": [1, 2.0, True, "s"]}))
        self.assertFalse(vus.strict_json_eq(True, 1))
        self.assertFalse(vus.strict_json_eq(0.0, -0.0))
        self.assertFalse(vus.strict_json_eq({"a": 1}, {"a": 1, "b": 2}))
        self.assertFalse(vus.strict_json_eq({"a": 1}, {"b": 1}))
        self.assertFalse(vus.strict_json_eq([1, 2], [1]))
        self.assertFalse(vus.strict_json_eq([1, 2], [1, 3]))
        self.assertFalse(vus.strict_json_eq(float("nan"), float("nan")))

        self.assertEqual(vus._mean([3.0]), 3.0)
        self.assertEqual(vus._mean([2.0, 4.0]), 3.0)
        self.assertEqual(vus._median([3.0]), 3.0)
        self.assertEqual(vus._median([3.0, 1.0, 2.0]), 2.0)
        self.assertEqual(vus._median([1.0, 2.0, 3.0, 4.0]), 2.5)
        self._expect_code("EMPTY_MEAN", lambda: vus._mean([]))
        self._expect_code("EMPTY_MEDIAN", lambda: vus._median([]))
        self.assertEqual(vus._round_p_sig(1.0), 1.0)
        self.assertEqual(vus._round_p_sig(0.2), 0.2)
        self.assertAlmostEqual(vus._round_p_sig(1.108347e-07), 1.10835e-07, places=14)
        self._expect_code("PVAL_ROUNDED_TO_ZERO", lambda: vus._round_p_sig(0.0))
        self._expect_code("FLOAT_OUT_OF_RANGE", lambda: vus._round_p_sig(1.01))
        self._expect_code("FLOAT_OUT_OF_RANGE", lambda: vus._round_p_sig(-0.01))
        self.assertEqual(vus._fmt_p(1.10835e-07), "1.108e-07")
        self.assertEqual(vus._fmt_p(0.2), "0.200000")
        self._expect_code(
            "R5_WRONG_CODE",
            lambda: vus._must_fail_with_code("p", "EXPECTED_X", lambda: vus.require(False, "ACTUAL_Y", "m")),
        )
        self._expect_code(
            "R5_CONTROL_ESCAPED",
            lambda: vus._must_fail_with_code("p", "EXPECTED_X", lambda: None),
        )

    def test_exact_operators_and_stats(self) -> None:
        q4 = eo.verify_xt04_hinged_rank_exact_q()
        q5 = eo.verify_xt05_gauge_shadow_exact_q()
        q6 = eo.verify_xt06_seki_exact_q()
        self.assertTrue(q4["all_exact_q_passed"] and q5["all_exact_q_passed"] and q6["all_exact_q_passed"])
        self.assertAlmostEqual(eo.h_min_bits(10, 10.0), 5.0, places=12)
        self.assertAlmostEqual(eo.exact_auroc([1, 1, 0, 0], [0.9, 0.5, 0.5, 0.1]), 0.875, places=12)
        self.assertAlmostEqual(eo.fisher_exact_two_sided(8, 0, 0, 8), 1.0 / math.comb(16, 8) * 2.0, places=12)
        mwu = eo.mann_whitney_u_two_sided([1.0, 2.0, 3.0], [10.0, 11.0, 12.0])
        self.assertAlmostEqual(mwu["p_two_sided"], 0.1, places=12)
        w_ex = eo.wilcoxon_signed_rank_two_sided([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [1.5, 2.8, 3.9, 4.1, 5.2, 6.7])
        self.assertAlmostEqual(float(w_ex["p_two_sided"]), 0.03125, places=12)
        self.assertEqual(eo.wilcoxon_signed_rank_two_sided([1.0, 2.0], [1.0, 2.0])["p_two_sided"], 1.0)
        w_lg = eo.wilcoxon_signed_rank_two_sided([float(i) for i in range(25)], [float(i) + 1.0 for i in range(25)])
        self.assertLess(float(w_lg["p_two_sided"]), 1e-4)
        self._expect_code("WILCOXON_LEN_MISMATCH", lambda: eo.wilcoxon_signed_rank_two_sided([1.0], [1.0, 2.0]))
        st = eo.paired_sign_test_two_sided([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
        self.assertAlmostEqual(float(st["p_two_sided"]), 0.03125, places=12)
        self.assertEqual(eo.paired_sign_test_two_sided([1.0, 2.0], [1.0, 2.0])["p_two_sided"], 1.0)
        self._expect_code("SIGN_LEN_MISMATCH", lambda: eo.paired_sign_test_two_sided([1.0], [1.0, 2.0]))

        # Common-horizon censoring and fail-closed mismatched-horizon rejection
        arm_24k_cens = {
            "arm_id": "svd_24k",
            "max_steps": 24000,
            "n_seeds": 8,
            "grokked_95": 3,
            "km_median_95": None,
            "_obs95": [(10000, True), (14000, True), (23000, True)] + [(24000, False)] * 5,
        }
        arm_24k_full = {
            "arm_id": "sched_24k",
            "max_steps": 24000,
            "n_seeds": 8,
            "grokked_95": 8,
            "km_median_95": 9000,
            "_obs95": [(8000, True), (9000, True), (9000, True), (9000, True), (10000, True), (12000, True), (15000, True), (23000, True)],
        }
        arm_96k_base = {
            "arm_id": "base_96k",
            "max_steps": 96000,
            "n_seeds": 8,
            "grokked_95": 5,
            "km_median_95": 92000,
            "_obs95": [(74000, True), (76000, True), (88000, True), (92000, True), (96000, True)] + [(96000, False)] * 3,
        }
        cmp_svd = vus.compare_arms_common_horizon(arm_24k_cens, arm_96k_base)
        self.assertEqual(cmp_svd["common_horizon"], 24000)
        self.assertEqual(cmp_svd["grok95_at_eval_horizon_a"], 3)
        self.assertEqual(cmp_svd["grok95_at_eval_horizon_b"], 0)
        self.assertEqual(cmp_svd["fisher_p_two_sided"], 0.2)
        self.assertEqual(cmp_svd["mwu_p_two_sided"], 0.2)
        self._expect_code(
            "HORIZON_MISMATCH_IMPUTATION",
            lambda: vus.compare_arms_common_horizon(arm_24k_cens, arm_96k_base, eval_horizon=96000),
        )
        cmp_sch24 = vus.compare_arms_common_horizon(arm_24k_full, arm_96k_base, eval_horizon=24000)
        self.assertEqual(cmp_sch24["fisher_p_two_sided"], 0.000155)
        self.assertEqual(cmp_sch24["mwu_p_two_sided"], 0.000155)
        cmp_sch96 = vus.compare_arms_common_horizon(arm_24k_full, arm_96k_base, eval_horizon=96000)
        self.assertEqual(cmp_sch96["grok95_at_eval_horizon_a"], 8)
        self.assertEqual(cmp_sch96["grok95_at_eval_horizon_b"], 5)
        self.assertEqual(cmp_sch96["fisher_p_two_sided"], 0.2)
        self.assertEqual(cmp_sch96["mwu_p_two_sided"], 0.000155)
        self._expect_code(
            "HORIZON_OUT_OF_RANGE",
            lambda: vus.compare_arms_common_horizon(arm_24k_full, arm_96k_base, eval_horizon=96001),
        )
        # Boundary: arm_24k_cens evaluated at exact h_eval == 24000 passes
        k_eq, _ = vus.censor_arm_obs_at_horizon(arm_24k_cens["_obs95"], 24000, 24000)
        self.assertEqual(k_eq, 3)
        self.assertEqual(eo.kaplan_meier_median([(10, True), (20, True), (30, False), (40, False)]), 20)
        self.assertIsNone(eo.kaplan_meier_median([(10, False), (20, False)]))
        surr = eo.iaaft_surrogate([1.0, 0.8, 0.6, 0.5, 0.45, 0.42], seed=7, n_iter=3)
        self.assertEqual(sorted(surr), sorted([1.0, 0.8, 0.6, 0.5, 0.45, 0.42]))
        # Guard failures in seki_aitken_step_q
        self.assertEqual(eo.seki_aitken_step_q(Fraction(1), Fraction(1), Fraction(2))["reason"], "ZERO_FIRST_DIFF")
        self.assertEqual(eo.seki_aitken_step_q(Fraction(0), Fraction(1), Fraction(2))["reason"], "UNIT_RATIO_CLIFF")
        self.assertEqual(eo.seki_aitken_step_q(Fraction(0), Fraction(1), Fraction(0))["reason"], "NON_CONTRACTIVE_RHO")

    def test_hygiene_and_ast_guards(self) -> None:
        self.assertGreater(vus.audit_python_ast_no_asserts("x = 1\n", "ok.py"), 0)
        self._expect_code("HYGIENE_BARE_ASSERT", lambda: vus.audit_python_ast_no_asserts("assert True\n", "bad.py"))
        self._expect_code("HYGIENE_SYNTAX_ERROR", lambda: vus.audit_python_ast_no_asserts("def (\n", "bad.py"))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._expect_code("HYGIENE_BAD_DIR", lambda: vus.audit_study_hygiene(root / "missing"))
            for i in range(3):
                (root / f"m{i}.py").write_text(f"V = {i}\n", encoding="utf-8")
            h = vus.audit_study_hygiene(root)
            self.assertTrue(h["hygiene_passed"] and h["py_files"] == 3)

            # Too few py files
            (root / "m2.py").unlink()
            self._expect_code("HYGIENE_TOO_FEW_PY", lambda: vus.audit_study_hygiene(root))
            (root / "m2.py").write_text("V = 2\n", encoding="utf-8")

            # Forbidden ext
            (root / "bad.pyc").write_bytes(b"123")
            self._expect_code("HYGIENE_FORBIDDEN_EXT", lambda: vus.audit_study_hygiene(root))
            (root / "bad.pyc").unlink()

            # __pycache__ dir
            (root / "__pycache__").mkdir()
            self._expect_code("HYGIENE_PYCACHE", lambda: vus.audit_study_hygiene(root))
            (root / "__pycache__").rmdir()

            # ELF binary
            (root / "binfile").write_bytes(b"\x7fELF000")
            self._expect_code("HYGIENE_ELF_BINARY", lambda: vus.audit_study_hygiene(root))
            (root / "binfile").unlink()

            # CRLF
            (root / "cr.txt").write_bytes(b"abc\r\n")
            self._expect_code("CRLF_NOT_ALLOWED", lambda: vus.audit_study_hygiene(root))
            (root / "cr.txt").unlink()

            # Host path leaks (home and Users)
            (root / "leak1.txt").write_text("/ho" + "me/alice/x\n", encoding="utf-8")
            self._expect_code("HYGIENE_HOST_PATH_LEAK", lambda: vus.audit_study_hygiene(root))
            (root / "leak1.txt").unlink()
            (root / "leak2.txt").write_text("/Us" + "ers/bob/x\n", encoding="utf-8")
            self._expect_code("HYGIENE_HOST_PATH_LEAK", lambda: vus.audit_study_hygiene(root))
            (root / "leak2.txt").unlink()

            # Symlink file & dir
            os.symlink(root / "m0.py", root / "sym.py")
            self._expect_code("HYGIENE_SYMLINK", lambda: vus.audit_study_hygiene(root))
            (root / "sym.py").unlink()
            (root / "sub").mkdir()
            os.symlink(root / "sub", root / "symdir")
            self._expect_code("HYGIENE_SYMLINK", lambda: vus.audit_study_hygiene(root))
            (root / "symdir").unlink()

    def test_modal_receipt_and_arm_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prereg, raw, rec, psha, rsha = _build_fixture_dir(root)
            ms = vus.validate_modal_receipt(rec, prereg, psha, rsha)
            self.assertTrue(ms["within_hard_cap"] and ms["teardown_verified_zero"])
            # Exact timeout & cap equality boundary must pass
            rec_eq = copy.deepcopy(rec)
            rec_eq["sweep_gpu_s"] = 900.0
            rec_eq["total_gpu_s"] = 900.0
            rec_eq["estimated_usd"] = 5.0
            rec_eq["conservative_usd"] = 5.0
            self.assertTrue(vus.validate_modal_receipt(rec_eq, prereg, psha, rsha)["within_hard_cap"])
            # Live R5 exact boundary must pass
            vus.validate_live_r5_metrics(5.0, 0, prereg["kill_gates"])

            self._expect_code("MODAL_BAD_TYPE", lambda: vus.validate_modal_receipt([], prereg, psha, rsha))  # type: ignore[arg-type]
            for field, val, code in [
                ("schema", "bad", "MODAL_BAD_SCHEMA"),
                ("modal_profile", "other", "MODAL_BAD_PROFILE"),
                ("gpu_type", "T4", "MODAL_BAD_GPU"),
                ("sweep_gpu_s", 901.0, "MODAL_TIMEOUT_EXCEEDED"),
                ("conservative_usd", 5.01, "MODAL_CAP_EXCEEDED"),
                ("active_containers_post_teardown", 1, "MODAL_CONTAINERS_NONZERO"),
                ("teardown_verified_zero", False, "MODAL_TEARDOWN_FALSE"),
                ("within_hard_cap", False, "MODAL_CAP_FLAG_FALSE"),
                ("prereg_sha256", "0" * 64, "PREREG_SHA_MISMATCH"),
                ("raw_results_sha256", "0" * 64, "RAW_SHA_MISMATCH"),
            ]:
                bad = copy.deepcopy(rec)
                bad[field] = val
                if field == "sweep_gpu_s":
                    bad["total_gpu_s"] = 950.0
                self._expect_code(code, lambda b=bad: vus.validate_modal_receipt(b, prereg, psha, rsha))

            # Exact gauge_audit boundary values must pass
            arm0 = copy.deepcopy(raw["arms"][0])
            arm_eq = copy.deepcopy(arm0)
            arm_eq["gauge_audit"]["o2_proj_drift"] = 1e-12
            arm_eq["gauge_audit"]["o2_raw_axis_cos"] = 0.599
            arm_eq["gauge_audit"]["gl_logit_max_drift_fp64"] = 1e-10
            arm_eq["gauge_audit"]["gl_vo_l2_rel_distort"] = 5.0
            self.assertEqual(vus.summarize_arm(arm_eq, prereg["operators"])["arm_id"], arm0["arm_id"])
            arm_eq["gauge_audit"]["o2_raw_axis_cos"] = 0.601
            self.assertEqual(vus.summarize_arm(arm_eq, prereg["operators"])["arm_id"], arm0["arm_id"])

            # Arm guard failures
            self._expect_code("ARM_NOT_DICT", lambda: vus.summarize_arm([], prereg["operators"]))  # type: ignore[arg-type]
            a_bad_id = copy.deepcopy(arm0)
            a_bad_id["arm_id"] = ""
            self._expect_code("ARM_BAD_ID", lambda: vus.summarize_arm(a_bad_id, prereg["operators"]))

            a_few = copy.deepcopy(arm0)
            a_few["seeds"] = a_few["seeds"][:7]
            self._expect_code("ARM_FEW_SEEDS", lambda: vus.summarize_arm(a_few, prereg["operators"]))

            a_noga = copy.deepcopy(arm0)
            a_noga["gauge_audit"] = None
            self._expect_code("ARM_MISSING_GAUGE", lambda: vus.summarize_arm(a_noga, prereg["operators"]))

            for gfield, gval, code in [
                ("o2_proj_drift", 1e-6, "O2_GAUGE_DRIFT_FAIL"),
                ("o2_raw_axis_cos", 0.7, "O2_AXIS_COS_FAIL"),
                ("gl_logit_max_drift_fp64", 1e-5, "GL_GAUGE_DRIFT_FAIL"),
                ("gl_vo_l2_rel_distort", 1.0, "GL_VO_DISTORT_FAIL"),
            ]:
                ab = copy.deepcopy(arm0)
                ab["gauge_audit"][gfield] = gval
                self._expect_code(code, lambda x=ab: vus.summarize_arm(x, prereg["operators"]))

            a_snotdict = copy.deepcopy(arm0)
            a_snotdict["seeds"][0] = "bad"
            self._expect_code("SEED_NOT_DICT", lambda: vus.summarize_arm(a_snotdict, prereg["operators"]))

            a_gbool = copy.deepcopy(arm0)
            a_gbool["seeds"][0]["grokked_95"] = 1
            self._expect_code("GROK_BOOL", lambda: vus.summarize_arm(a_gbool, prereg["operators"]))

            a_g95m = copy.deepcopy(arm0)
            a_g95m["seeds"][0]["grokked_95"] = True
            a_g95m["seeds"][0]["grok_step_95"] = None
            self._expect_code("GROK95_MISMATCH", lambda: vus.summarize_arm(a_g95m, prereg["operators"]))

            a_g99m = copy.deepcopy(arm0)
            a_g99m["seeds"][0]["grokked_99"] = False
            a_g99m["seeds"][0]["grok_step_99"] = 1000
            self._expect_code("GROK99_MISMATCH", lambda: vus.summarize_arm(a_g99m, prereg["operators"]))

            # Trajectory bad length in evaluate_xt05_discrimination
            a_tlen = copy.deepcopy(raw["arms"])
            a_tlen[0]["seeds"][0]["trajectory"]["steps"] = [0]
            self._expect_code("TRAJ_BAD_LEN", lambda: vus.evaluate_xt05_discrimination(a_tlen))

    def test_end_to_end_write_check_and_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            prereg, raw, rec, psha, rsha = _build_fixture_dir(root)
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = vus.main(["--write", "--study-dir", str(root)])
            self.assertEqual(rc, 0)
            out_w = json.loads(buf.getvalue())
            self.assertTrue(out_w["valid"] and out_w["integrity_pass"])
            self.assertEqual(out_w["offline_r5_passed"], 19)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = vus.main(["--check", "--study-dir", str(root)])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["payload_sha256"], out_w["payload_sha256"])

            # Tamper verdict -> VERDICT_PARITY_MISMATCH
            vp = root / "STAGE1_VERDICT.json"
            v_orig = json.loads(vp.read_text(encoding="utf-8"))
            v_bad = copy.deepcopy(v_orig)
            v_bad["payload"]["integrity_pass"] = False
            vp.write_text(json.dumps(v_bad, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            self._expect_code("VERDICT_PARITY_MISMATCH", lambda: vus.verify_committed(root))
            vp.write_text(json.dumps(v_orig, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            # Tamper report -> REPORT_PARITY_MISMATCH
            rp = root / "STAGE1_REPORT.md"
            r_orig = rp.read_text(encoding="utf-8")
            rp.write_text(r_orig + "\nextra\n", encoding="utf-8")
            self._expect_code("REPORT_PARITY_MISMATCH", lambda: vus.verify_committed(root))
            rp.write_text(r_orig, encoding="utf-8")

            # Tamper raw schema & arm order & prereg sha
            raw_p = root / "results" / "sweep_raw.json"
            raw_orig = raw_p.read_text(encoding="utf-8")
            raw_bad_schema = copy.deepcopy(raw)
            raw_bad_schema["schema"] = "wrong"
            raw_p.write_text(json.dumps(raw_bad_schema) + "\n", encoding="utf-8")
            self._expect_code("RAW_BAD_SCHEMA", lambda: vus.build_verdict_from_disk(root))

            raw_bad_sha = copy.deepcopy(raw)
            raw_bad_sha["prereg_sha256"] = "1" * 64
            raw_p.write_text(json.dumps(raw_bad_sha) + "\n", encoding="utf-8")
            self._expect_code("PREREG_SHA_MISMATCH", lambda: vus.build_verdict_from_disk(root))

            raw_bad_order = copy.deepcopy(raw)
            raw_bad_order["arms"] = list(reversed(raw_bad_order["arms"]))
            raw_ord_text = json.dumps(raw_bad_order) + "\n"
            raw_p.write_text(raw_ord_text, encoding="utf-8")
            rec_ord = copy.deepcopy(rec)
            rec_ord["raw_results_sha256"] = hashlib.sha256(raw_ord_text.encode("utf-8")).hexdigest()
            (root / "MODAL_SPEND_RECEIPT.json").write_text(json.dumps(rec_ord) + "\n", encoding="utf-8")
            self._expect_code("ARM_ORDER_MISMATCH", lambda: vus.build_verdict_from_disk(root))
            raw_p.write_text(raw_orig, encoding="utf-8")

            # Offline R5 exact equality (19 == 19) must pass, 20 must fail
            pr_eq_r5 = copy.deepcopy(prereg)
            pr_eq_r5["kill_gates"]["KG5_min_offline_r5_controls"] = 19
            self.assertTrue(vus.run_offline_r5_controls(pr_eq_r5, rec, psha, rsha, raw["arms"][0])["all_r5_caught"])
            pr_high_r5 = copy.deepcopy(prereg)
            pr_high_r5["kill_gates"]["KG5_min_offline_r5_controls"] = 20
            self._expect_code(
                "R5_TOO_FEW_CONTROLS",
                lambda: vus.run_offline_r5_controls(pr_high_r5, rec, psha, rsha, raw["arms"][0]),
            )


if __name__ == "__main__":
    unittest.main(verbosity=0)
