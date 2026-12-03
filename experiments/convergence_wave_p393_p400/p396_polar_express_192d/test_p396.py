"""Comprehensive unit & boundary test suite for `cispo_objective.py` and `verify_p396.py`.

Zero bare `assert` statements; runs cleanly under `python3 -I -B test_p396.py` from any cwd
and inside `aletheia mutate` temporary sandboxes.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent


def _load_local(name: str, filename: str) -> Any:
    path = STUDY_DIR / filename
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"unable to load {filename}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


CISPO = _load_local("p396_cispo_objective", "cispo_objective.py")
VERIFY = _load_local("p396_verify_mod", "verify_p396.py")


def _raise_code_a() -> None:
    raise ValueError("CODE_A: boom")


def _raise_code_b() -> None:
    raise ValueError("CODE_B: wrong")


class TestCISPOObjective(unittest.TestCase):
    def test_primitive_validators_and_boundaries(self) -> None:
        # _require_int boundaries & type checks
        self.assertEqual(CISPO._require_int(1, "k", lo=1, hi=5), 1)
        self.assertEqual(CISPO._require_int(5, "k", lo=1, hi=5), 5)
        with self.assertRaisesRegex(ValueError, "R5_10_BOOL_AS_INT_STEPS"):
            CISPO._require_int(True, "k", lo=0, hi=5)
        with self.assertRaisesRegex(ValueError, "R5_10_BOOL_AS_INT_STEPS"):
            CISPO._require_int(1.0, "k", lo=0, hi=5)
        with self.assertRaisesRegex(ValueError, "R5_INT_BOUNDS"):
            CISPO._require_int(0, "k", lo=1, hi=5)
        with self.assertRaisesRegex(ValueError, "R5_INT_BOUNDS"):
            CISPO._require_int(6, "k", lo=1, hi=5)

        # _require_finite_float boundaries & type checks
        self.assertEqual(CISPO._require_finite_float(0.0, "x", lo=0.0, hi=1.0), 0.0)
        self.assertEqual(CISPO._require_finite_float(1.0, "x", lo=0.0, hi=1.0), 1.0)
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            CISPO._require_finite_float(True, "x", lo=0.0, hi=1.0)
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            CISPO._require_finite_float("0.5", "x", lo=0.0, hi=1.0)
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            CISPO._require_finite_float(float("inf"), "x")
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            CISPO._require_finite_float(-0.1, "x", lo=0.0)
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            CISPO._require_finite_float(1.1, "x", hi=1.0)
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            CISPO._require_finite_float(0.0, "x", strict_lo=0.0)
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            CISPO._require_finite_float(1.0, "x", strict_hi=1.0)

        # _require_fraction type check
        self.assertEqual(CISPO._require_fraction(Fraction(1, 2), "q"), Fraction(1, 2))
        with self.assertRaisesRegex(ValueError, "R5_EXACT_Q_TYPE"):
            CISPO._require_fraction(0.5, "q")  # type: ignore[arg-type]

    def test_config_validation_and_boundaries(self) -> None:
        cfg = CISPO.CISPOConfig(
            eps_low=0.20,
            eps_high=0.0,
            c_max=0.0,
            strict_r_lex_margin=True,
            quantile_rho=1.0,
            min_protected_entropy=0.0,
            kl_beta=0.0,
        )
        self.assertEqual(cfg.eps_low, 0.20)
        cfg_loose = CISPO.CISPOConfig(c_max=0.90, strict_r_lex_margin=False)
        self.assertEqual(cfg_loose.c_max, 0.90)

        with self.assertRaisesRegex(ValueError, "R5_01_CISPO_A_ZERO"):
            CISPO.CISPOConfig(eps_low=0.0)
        with self.assertRaisesRegex(ValueError, "R5_02_CISPO_A_ONE"):
            CISPO.CISPOConfig(eps_low=1.0)
        with self.assertRaisesRegex(ValueError, "R5_03_CISPO_B_NEG"):
            CISPO.CISPOConfig(eps_high=-0.01)
        with self.assertRaisesRegex(ValueError, "R5_05_CMAX_GE_ONE"):
            CISPO.CISPOConfig(c_max=1.0, strict_r_lex_margin=False)
        with self.assertRaisesRegex(ValueError, "R5_05_CMAX_GE_ONE"):
            CISPO.CISPOConfig(c_max=-0.1)
        with self.assertRaisesRegex(ValueError, "R5_06_CMAX_BREAKS_RLEX"):
            CISPO.CISPOConfig(c_max=0.80, strict_r_lex_margin=True)
        with self.assertRaisesRegex(ValueError, "R5_CONFIG_TYPE"):
            CISPO.CISPOConfig(strict_r_lex_margin=1)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "R5_QUANTILE_RHO"):
            CISPO.CISPOConfig(quantile_rho=1.1)
        with self.assertRaisesRegex(ValueError, "R5_COST_WEIGHT"):
            CISPO.CISPOConfig(token_weight=0.0, turn_weight=0.0)

    def test_exact_q_cispo_vs_grpo_boundaries(self) -> None:
        a = Fraction(1, 5)
        b = Fraction(1, 5)
        # Boundary b == 0 must be accepted (kills b < 0 -> b <= 0 mutant)
        self.assertEqual(CISPO.validate_cispo_bounds_q(a, Fraction(0, 1)), (a, Fraction(0, 1)))
        # Boundary ratios 1 - a = 4/5 and 1 + b = 6/5
        self.assertEqual(CISPO.cispo_clip_ratio_q(Fraction(4, 5), a, b), Fraction(4, 5))
        self.assertEqual(CISPO.cispo_clip_ratio_q(Fraction(6, 5), a, b), Fraction(6, 5))
        self.assertEqual(CISPO.cispo_clip_ratio_q(Fraction(1, 2), a, b), Fraction(4, 5))
        self.assertEqual(CISPO.cispo_clip_ratio_q(Fraction(2, 1), a, b), Fraction(6, 5))

        # GRPO dead zones vs boundary survival
        self.assertEqual(CISPO.grpo_grad_weight_q(Fraction(6, 5), Fraction(1, 1), a, b), Fraction(6, 5))
        self.assertEqual(CISPO.grpo_grad_weight_q(Fraction(7, 5), Fraction(1, 1), a, b), Fraction(0, 1))
        self.assertEqual(CISPO.grpo_grad_weight_q(Fraction(4, 5), Fraction(-1, 1), a, b), Fraction(-4, 5))
        self.assertEqual(CISPO.grpo_grad_weight_q(Fraction(3, 5), Fraction(-1, 1), a, b), Fraction(0, 1))
        # CISPO survives both dead zones
        self.assertEqual(CISPO.cispo_grad_weight_q(Fraction(7, 5), Fraction(1, 1), a, b), Fraction(6, 5))
        self.assertEqual(CISPO.cispo_grad_weight_q(Fraction(3, 5), Fraction(-1, 1), a, b), Fraction(-4, 5))

        # Exact-Q negative controls
        with self.assertRaisesRegex(ValueError, "R5_01_CISPO_A_ZERO"):
            CISPO.validate_cispo_bounds_q(Fraction(0, 1), Fraction(0, 1))
        with self.assertRaisesRegex(ValueError, "R5_02_CISPO_A_ONE"):
            CISPO.validate_cispo_bounds_q(Fraction(1, 1), Fraction(0, 1))
        with self.assertRaisesRegex(ValueError, "R5_03_CISPO_B_NEG"):
            CISPO.validate_cispo_bounds_q(Fraction(1, 2), Fraction(-1, 100))
        with self.assertRaisesRegex(ValueError, "R5_04_CISPO_NONPOS_RATIO"):
            CISPO.cispo_clip_ratio_q(Fraction(0, 1), a, b)
        with self.assertRaisesRegex(ValueError, "R5_04_CISPO_NONPOS_RATIO"):
            CISPO.grpo_grad_weight_q(Fraction(0, 1), Fraction(1, 1), a, b)

    def test_turn_quantile_penalties_unguarded_null2_and_surrogate_step(self) -> None:
        cfg = CISPO.CISPOConfig()
        # Empty costs rejected (kills `if not costs:` mutant)
        with self.assertRaisesRegex(ValueError, "R5_EMPTY_COSTS"):
            CISPO.compute_quantile_excess_fractions([])
        # Equal costs -> zero excess
        self.assertEqual(CISPO.compute_quantile_excess_fractions([1.0, 1.0, 1.0]), (0.0, 0.0, 0.0))

        # Length mismatches in apply_turn_quantile_penalties
        with self.assertRaisesRegex(ValueError, "R5_LENGTH_MISMATCH"):
            CISPO.apply_turn_quantile_penalties([], [], [], cfg)
        with self.assertRaisesRegex(ValueError, "R5_LENGTH_MISMATCH"):
            CISPO.apply_turn_quantile_penalties([1.0, 0.0], [10], [1, 1], cfg)
        with self.assertRaisesRegex(ValueError, "R5_LENGTH_MISMATCH"):
            CISPO.apply_turn_quantile_penalties([1.0, 0.0], [10, 20], [1], cfg)

        # Valid boundaries r=0.20 and r=1.0 accepted under strict_r_lex_margin=True
        pen = CISPO.apply_turn_quantile_penalties([1.0, 1.0, 0.20, 0.0], [100, 300, 120, 150], [1, 3, 1, 2], cfg)
        self.assertTrue(pen["verified_dominates_all"])
        self.assertGreater(pen["min_verified_reward"], pen["max_unverified_reward"])

        # Mid-range reward in (0.20, 1.0) rejected when strict_r_lex_margin=True, allowed when False
        with self.assertRaisesRegex(ValueError, "R5_06_CMAX_BREAKS_RLEX"):
            CISPO.apply_turn_quantile_penalties([1.0, 0.50, 0.0], [100, 200, 150], [1, 2, 1], cfg)
        cfg_nonstrict = CISPO.CISPOConfig(c_max=0.50, strict_r_lex_margin=False)
        pen_ns = CISPO.apply_turn_quantile_penalties([1.0, 0.50, 0.0], [100, 200, 150], [1, 2, 1], cfg_nonstrict)
        self.assertIn("verified_dominates_all", pen_ns)

        # Unguarded Null-2 rollout comparator boundaries & guards
        null2 = CISPO.evaluate_unguarded_turn_penalty_rollout(
            [Fraction(1, 1), Fraction(1, 1), Fraction(1, 5), Fraction(0, 1)],
            [Fraction(0, 1), Fraction(1, 1), Fraction(1, 2), Fraction(1, 2)],
            Fraction(6, 5),
        )
        self.assertTrue(null2["ordering_violated"])
        self.assertEqual(null2["penalized_verified_reward"], "-1/5")
        self.assertEqual(null2["failed_reward"], "0")
        safe_cmp = CISPO.evaluate_unguarded_turn_penalty_rollout(
            [Fraction(1, 1), Fraction(0, 1)],
            [Fraction(1, 1), Fraction(0, 1)],
            Fraction(1, 2),
        )
        self.assertFalse(safe_cmp["ordering_violated"])
        with self.assertRaisesRegex(ValueError, "R5_LENGTH_MISMATCH"):
            CISPO.evaluate_unguarded_turn_penalty_rollout([], [], Fraction(6, 5))
        with self.assertRaisesRegex(ValueError, "R5_LENGTH_MISMATCH"):
            CISPO.evaluate_unguarded_turn_penalty_rollout([Fraction(1, 1)], [], Fraction(6, 5))
        with self.assertRaisesRegex(ValueError, "R5_07_TURN_EXCESS_OUT_OF_RANGE"):
            CISPO.evaluate_unguarded_turn_penalty_rollout([Fraction(1, 1), Fraction(0, 1)], [Fraction(-1, 10), Fraction(0, 1)], Fraction(6, 5))
        with self.assertRaisesRegex(ValueError, "R5_07_TURN_EXCESS_OUT_OF_RANGE"):
            CISPO.evaluate_unguarded_turn_penalty_rollout([Fraction(1, 1), Fraction(0, 1)], [Fraction(11, 10), Fraction(0, 1)], Fraction(6, 5))
        with self.assertRaisesRegex(ValueError, "R5_ROLLOUT_CLASSES"):
            CISPO.evaluate_unguarded_turn_penalty_rollout([Fraction(1, 1)], [Fraction(1, 2)], Fraction(6, 5))
        with self.assertRaisesRegex(ValueError, "R5_ROLLOUT_CLASSES"):
            CISPO.evaluate_unguarded_turn_penalty_rollout([Fraction(0, 1)], [Fraction(1, 2)], Fraction(6, 5))

        # Length mismatches & bounds in cispo_surrogate_step
        with self.assertRaisesRegex(ValueError, "R5_LENGTH_MISMATCH"):
            CISPO.cispo_surrogate_step([], [], [], [], [], cfg)
        with self.assertRaisesRegex(ValueError, "R5_LENGTH_MISMATCH"):
            CISPO.cispo_surrogate_step(["omega", "by"], [-0.5], [-1.0, -1.0], [1.0, 1.0], [0.2, 0.2], cfg)
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            CISPO.cispo_surrogate_step(["omega"], [0.1], [-1.0], [1.0], [0.2], cfg)

        # G6 entropy collapse detection and exact floor boundary
        step_bad = CISPO.cispo_surrogate_step(["induction", "omega"], [-0.5, -0.5], [-1.5, -1.5], [1.0, 1.0], [0.01, 0.02], cfg)
        self.assertFalse(step_bad["g6_entropy_ok"])
        self.assertEqual(step_bad["g6_action"], "HALT_GOODHART")
        self.assertEqual(step_bad["g6_code"], "R5_08_G6_ENTROPY_COLLAPSE")
        step_floor = CISPO.cispo_surrogate_step(["omega"], [-0.5], [-1.5], [1.0], [0.05], cfg)
        self.assertTrue(step_floor["g6_entropy_ok"])

        # Turn excess exact-Q boundaries
        self.assertEqual(CISPO.turn_penalized_reward_q(Fraction(1, 1), Fraction(0, 1), Fraction(1, 1)), Fraction(1, 1))
        self.assertEqual(CISPO.turn_penalized_reward_q(Fraction(1, 1), Fraction(1, 2), Fraction(0, 1)), Fraction(1, 1))
        with self.assertRaisesRegex(ValueError, "R5_05_CMAX_GE_ONE"):
            CISPO.turn_penalized_reward_q(Fraction(1, 1), Fraction(-1, 10), Fraction(1, 2))
        with self.assertRaisesRegex(ValueError, "R5_07_TURN_EXCESS_OUT_OF_RANGE"):
            CISPO.turn_penalized_reward_q(Fraction(1, 1), Fraction(1, 2), Fraction(-1, 10))
        with self.assertRaisesRegex(ValueError, "R5_07_TURN_EXCESS_OUT_OF_RANGE"):
            CISPO.turn_penalized_reward_q(Fraction(1, 1), Fraction(1, 2), Fraction(11, 10))

        # Gini-Simpson bounds
        self.assertEqual(CISPO.gini_entropy2_q(Fraction(0, 1)), Fraction(0, 1))
        self.assertEqual(CISPO.gini_entropy2_q(Fraction(1, 1)), Fraction(0, 1))
        self.assertEqual(CISPO.gini_entropy2_q(Fraction(1, 2)), Fraction(1, 2))
        with self.assertRaisesRegex(ValueError, "R5_PROB_BOUNDS"):
            CISPO.gini_entropy2_q(Fraction(-1, 10))
        with self.assertRaisesRegex(ValueError, "R5_PROB_BOUNDS"):
            CISPO.gini_entropy2_q(Fraction(11, 10))

        # PyTorch drop-in guard checks when torch is installed
        torch_mod = VERIFY._try_import_torch()
        if torch_mod is not None:
            lp_n = torch_mod.tensor([[-0.5]], dtype=torch_mod.float32, requires_grad=True)
            lp_o = torch_mod.tensor([[-1.5]], dtype=torch_mod.float32)
            adv = torch_mod.tensor([[1.0]], dtype=torch_mod.float32)
            msk = torch_mod.tensor([[1.0]], dtype=torch_mod.float32)
            loss_ok, _ = CISPO.cispo_torch_loss(lp_n, lp_o, adv, msk, eps_low=0.2, eps_high=0.0, kl_beta=0.0)
            self.assertTrue(bool(loss_ok.isfinite().item()))
            with self.assertRaisesRegex(ValueError, "R5_01_CISPO_A_ZERO"):
                CISPO.cispo_torch_loss(lp_n, lp_o, adv, msk, eps_low=0.0)
            with self.assertRaisesRegex(ValueError, "R5_02_CISPO_A_ONE"):
                CISPO.cispo_torch_loss(lp_n, lp_o, adv, msk, eps_low=1.0)
            with self.assertRaisesRegex(ValueError, "R5_03_CISPO_B_NEG"):
                CISPO.cispo_torch_loss(lp_n, lp_o, adv, msk, eps_high=-0.1)
            with self.assertRaisesRegex(ValueError, "R5_KL_BETA"):
                CISPO.cispo_torch_loss(lp_n, lp_o, adv, msk, kl_beta=-0.1)


class TestVerifyP396GuardsAndBoundaries(unittest.TestCase):
    def test_require_exact_int_guards_and_boundaries(self) -> None:
        self.assertEqual(VERIFY.require_exact_int(1, "x", lo=1, hi=5), 1)
        self.assertEqual(VERIFY.require_exact_int(5, "x", lo=1, hi=5), 5)
        with self.assertRaisesRegex(ValueError, "R5_10_BOOL_AS_INT_STEPS"):
            VERIFY.require_exact_int(True, "x", lo=0)
        with self.assertRaisesRegex(ValueError, "R5_10_BOOL_AS_INT_STEPS"):
            VERIFY.require_exact_int(1.0, "x", lo=0)
        with self.assertRaisesRegex(ValueError, "R5_INT_BOUNDS"):
            VERIFY.require_exact_int(0, "x", lo=1)
        with self.assertRaisesRegex(ValueError, "R5_INT_BOUNDS"):
            VERIFY.require_exact_int(6, "x", hi=5)

    def test_strict_json_underflow_negzero_bounds_and_prereg_lock(self) -> None:
        int_64 = "1" + "0" * 63
        flt_64 = "0." + "0" * 61 + "1"
        parsed = VERIFY.strict_json_loads(f'{{"x": 1.25, "y": 2, "z": 0.0, "ze": 0.0e-999, "i64": {int_64}, "f64": {flt_64}}}')
        self.assertEqual(parsed["x"], 1.25)
        self.assertEqual(parsed["y"], 2)
        self.assertEqual(parsed["z"], 0.0)
        self.assertEqual(parsed["ze"], 0.0)
        self.assertEqual(parsed["i64"], int(int_64))

        with self.assertRaisesRegex(ValueError, "R5_17_DUP_JSON_KEY"):
            VERIFY.strict_json_loads('{"k": 1, "k": 2}')
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            VERIFY.strict_json_loads('{"x": 1e999}')
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            VERIFY.strict_json_loads('{"x": 1e-999}')
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            VERIFY.strict_json_loads('{"x": -0.0}')
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            VERIFY.strict_json_loads('{"x": -0e0}')
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            VERIFY.strict_json_loads('{"x": NaN}')
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            VERIFY.strict_json_loads('{"x": Infinity}')
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            VERIFY.strict_json_loads('{"i65": ' + ("1" + "0" * 64) + "}")
        with self.assertRaisesRegex(ValueError, "R5_09_NONFINITE_LOGP"):
            VERIFY.strict_json_loads('{"f65": ' + ("0." + "0" * 62 + "1") + "}")

        # Strict-type JSON equality rejects bool==int and int==float coercions
        self.assertTrue(VERIFY._strict_json_eq({"a": [1, True, 0.0]}, {"a": [1, True, 0.0]}))
        self.assertFalse(VERIFY._strict_json_eq(True, 1))
        self.assertFalse(VERIFY._strict_json_eq(0, 0.0))
        self.assertFalse(VERIFY._strict_json_eq({"a": 1}, {"a": 1, "b": 2}))
        self.assertFalse(VERIFY._strict_json_eq({"a": 1}, {"b": 1}))
        self.assertFalse(VERIFY._strict_json_eq([1, 2], [1]))

        sha = VERIFY.verify_prereg_lock(VERIFY.PREREG_PATH, VERIFY.EXPECTED_PREREG_SHA256)
        self.assertEqual(sha, VERIFY.EXPECTED_PREREG_SHA256)
        with self.assertRaisesRegex(ValueError, "R5_18_PREREG_HASH_MISMATCH"):
            VERIFY.verify_prereg_lock(VERIFY.PREREG_PATH, "f" * 64)

    def test_part_a_arm_guards_and_separation(self) -> None:
        with self.assertRaisesRegex(ValueError, "R5_UNKNOWN_ARM"):
            VERIFY.run_synthetic_lean_rl_arm("bogus_arm", steps=5)
        with self.assertRaisesRegex(ValueError, "R5_INT_BOUNDS"):
            VERIFY.run_synthetic_lean_rl_arm("cispo", steps=0)
        with self.assertRaisesRegex(ValueError, "R5_INT_BOUNDS"):
            VERIFY.run_synthetic_lean_rl_arm("cispo", steps=501)

        bench = VERIFY.run_part_a_benchmark()
        self.assertTrue(bench["kg2_pass"])
        self.assertLess(bench["grpo"]["final_entropy_nats"], 0.05)
        self.assertTrue(bench["grpo"]["g6_halt_triggered"])
        self.assertGreaterEqual(bench["cispo"]["final_entropy_nats"], 0.25)
        self.assertFalse(bench["cispo"]["g6_halt_triggered"])
        self.assertGreaterEqual(bench["cispo"]["final_pivot_accuracy"], 0.85)
        self.assertLess(bench["grpo"]["final_pivot_accuracy"], 0.15)
        self.assertLessEqual(bench["null1_shuffled_cispo"]["final_pivot_accuracy"], 0.25)
        self.assertTrue(bench["null2_unsafe_cmax_1p2"]["ordering_violated"])
        self.assertEqual(bench["null2_unsafe_cmax_1p2"]["penalized_verified_reward"], "-1/5")

    def test_part_b_bernstein_spectral_tol_and_muon_guards(self) -> None:
        with self.assertRaisesRegex(ValueError, "R5_13_NS_LO_GE_HI"):
            VERIFY.bernstein5_homog_q(Fraction(0, 1), Fraction(1, 1), Fraction(0, 1), Fraction(0, 1), Fraction(1, 2), Fraction(1, 2))
        with self.assertRaisesRegex(ValueError, "R5_13_NS_LO_GE_HI"):
            VERIFY.bernstein5_homog_q(Fraction(0, 1), Fraction(1, 1), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1), Fraction(1, 2))

        b_edge = VERIFY.bernstein5_homog_q(Fraction(0, 1), Fraction(1, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(1, 1))
        self.assertEqual(b_edge[0], Fraction(0, 1))
        pcs = VERIFY.verify_quintic_band_bernstein((Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)), Fraction(0, 1), Fraction(1, 1), Fraction(0, 1), Fraction(1, 1), ())
        self.assertEqual(pcs, 1)

        with self.assertRaisesRegex(ValueError, "R5_11_NS_BERNSTEIN_FAKE_BAND"):
            VERIFY.verify_quintic_band_bernstein((Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)), Fraction(0, 1), Fraction(1, 1), Fraction(1, 10), Fraction(1, 1), ())
        with self.assertRaisesRegex(ValueError, "R5_11_NS_BERNSTEIN_FAKE_BAND"):
            VERIFY.verify_quintic_band_bernstein((Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)), Fraction(0, 1), Fraction(1, 1), Fraction(0, 1), Fraction(9, 10), ())

        self.assertEqual(
            VERIFY.verify_muon_schedule_against_band((Fraction(9969, 10000), Fraction(0, 1), Fraction(0, 1))),
            Fraction(9969, 10000),
        )
        self.assertEqual(
            VERIFY.verify_muon_schedule_against_band((Fraction(10018, 10000), Fraction(0, 1), Fraction(0, 1))),
            Fraction(10018, 10000),
        )
        with self.assertRaisesRegex(ValueError, "R5_12_NS_STD_MUON_REJECTED"):
            VERIFY.verify_muon_schedule_against_band((Fraction(9968, 10000), Fraction(0, 1), Fraction(0, 1)))
        with self.assertRaisesRegex(ValueError, "R5_12_NS_STD_MUON_REJECTED"):
            VERIFY.verify_muon_schedule_against_band((Fraction(10019, 10000), Fraction(0, 1), Fraction(0, 1)))
        with self.assertRaisesRegex(ValueError, "R5_12_NS_STD_MUON_REJECTED"):
            VERIFY.verify_muon_schedule_against_band(VERIFY.STD_MUON_COEFFS)

        # validate_diag_spectral_band strict FP64/FP32/BF16 < 0.02 & torch-available gates
        good_diag = {
            "available": True,
            "fp64": {"max_dev_from_1": 0.019999},
            "fp32": {"max_dev_from_1": 0.019999},
            "bf16": {"max_dev_from_1": 0.019999},
        }
        self.assertTrue(VERIFY.validate_diag_spectral_band(good_diag, max_tol=0.02))
        with self.assertRaisesRegex(ValueError, "R5_20_TORCH_UNAVAILABLE"):
            VERIFY.validate_diag_spectral_band({"available": False})
        with self.assertRaisesRegex(ValueError, "R5_19_SPECTRAL_TOL_EXCEEDED"):
            VERIFY.validate_diag_spectral_band({"available": True, "fp64": {}, "fp32": {"max_dev_from_1": 0.0}, "bf16": {"max_dev_from_1": 0.0}})
        with self.assertRaisesRegex(ValueError, "R5_19_SPECTRAL_TOL_EXCEEDED"):
            VERIFY.validate_diag_spectral_band({"available": True, "fp64": {"max_dev_from_1": False}, "fp32": {"max_dev_from_1": 0.0}, "bf16": {"max_dev_from_1": 0.0}})
        with self.assertRaisesRegex(ValueError, "R5_19_SPECTRAL_TOL_EXCEEDED"):
            VERIFY.validate_diag_spectral_band({"available": True, "fp64": {"max_dev_from_1": float("nan")}, "fp32": {"max_dev_from_1": 0.0}, "bf16": {"max_dev_from_1": 0.0}})
        with self.assertRaisesRegex(ValueError, "R5_19_SPECTRAL_TOL_EXCEEDED"):
            VERIFY.validate_diag_spectral_band({"available": True, "fp64": {"max_dev_from_1": float("-inf")}, "fp32": {"max_dev_from_1": 0.0}, "bf16": {"max_dev_from_1": 0.0}})
        with self.assertRaisesRegex(ValueError, "R5_19_SPECTRAL_TOL_EXCEEDED"):
            VERIFY.validate_diag_spectral_band({"available": True, "fp64": {"max_dev_from_1": 0.02}, "fp32": {"max_dev_from_1": 0.0}, "bf16": {"max_dev_from_1": 0.0}})
        with self.assertRaisesRegex(ValueError, "R5_19_SPECTRAL_TOL_EXCEEDED"):
            VERIFY.validate_diag_spectral_band({"available": True, "fp64": {"max_dev_from_1": 0.0}, "fp32": {"max_dev_from_1": 0.025}, "bf16": {"max_dev_from_1": 0.0}})

        part_b_no_torch = VERIFY.verify_part_b_muon_band(allow_no_torch=True)
        self.assertEqual(part_b_no_torch["bernstein_total_pieces"], 49)
        self.assertFalse(part_b_no_torch["matrix_diag_tol_ok"])
        self.assertFalse(part_b_no_torch["kg3_pass"])

        broken_steps = (
            (Fraction(0, 1), Fraction(1, 1), Fraction(0, 1), Fraction(1, 1), ()),
            (Fraction(1, 10), Fraction(1, 1), Fraction(0, 1), Fraction(1, 1), ()),
        )
        ident_sched = ((Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)), (Fraction(1, 1), Fraction(0, 1), Fraction(0, 1)))
        with self.assertRaisesRegex(ValueError, "R5_CHAIN_MISMATCH"):
            VERIFY.verify_bernstein_chain(ident_sched, broken_steps)

    def test_sibling_loader_guard(self) -> None:
        with self.assertRaises(RuntimeError):
            VERIFY._load_cispo_module(mod_path=STUDY_DIR / "not_a_python_module", mod_name="p396_missing_mod")

    def test_part_c_192d_guards_m192_r5_and_sharp_coherence(self) -> None:
        self.assertEqual(VERIFY.verify_block64_tiling_dim(64), (1, 0))
        self.assertEqual(VERIFY.verify_block64_tiling_dim(192), (3, 0))
        with self.assertRaisesRegex(ValueError, "R5_16_DIM_NOT_MULT_64"):
            VERIFY.verify_block64_tiling_dim(190)
        with self.assertRaisesRegex(ValueError, "R5_INT_BOUNDS"):
            VERIFY.verify_block64_tiling_dim(0)

        h4 = VERIFY.build_h4()
        self.assertEqual(VERIFY.verify_scaled_orthog_int(h4, 4, use_transpose=True), 0)
        self.assertEqual(VERIFY.verify_scaled_orthog_int(h4, 4, use_transpose=False), 0)
        h4_bad = [row[:] for row in h4]
        h4_bad[0][0] = -h4_bad[0][0]
        with self.assertRaisesRegex(ValueError, "R5_ORTHOG_ERROR"):
            VERIFY.verify_scaled_orthog_int(h4_bad, 4, use_transpose=True)

        m64 = VERIFY.build_m64(h4, VERIFY.build_had163())
        m192 = VERIFY.build_block_diag3(m64)
        m192_bad = [row[:] for row in m192]
        m192_bad[0][0] = -m192_bad[0][0]
        with self.assertRaisesRegex(ValueError, "R5_14_M192_SIGN_FLIP_PERTURB"):
            VERIFY.verify_scaled_orthog_int(m192_bad, 64, use_transpose=True, error_code="R5_14_M192_SIGN_FLIP_PERTURB")
        with self.assertRaisesRegex(ValueError, "R5_15_M192_WRONG_SELF_INVERSE"):
            VERIFY.verify_scaled_orthog_int(m192, 64, use_transpose=False, error_code="R5_15_M192_WRONG_SELF_INVERSE")

        part_c_nt = VERIFY.verify_part_c_192d(allow_no_torch=True)
        self.assertFalse(part_c_nt["kg4_pass"])
        self.assertEqual(part_c_nt["padding_channels"], 0)
        self.assertEqual(part_c_nt["m192_orthog_right_err"], 0)
        self.assertEqual(part_c_nt["m192_orthog_left_err"], 0)
        self.assertEqual(part_c_nt["had163_walsh_mode_lt9_max_coherence"], 16)
        self.assertEqual(part_c_nt["m64_and_m192_walsh_mode_lt9_max_coherence"], 64)
        self.assertEqual(part_c_nt["had163_walsh_mode_ge9_max_coherence"], 8)
        self.assertEqual(part_c_nt["m64_and_m192_walsh_mode_ge9_max_coherence"], 32)
        self.assertEqual(part_c_nt["h_c2_4_status"], "STRUCTURAL_TIGHTENING_9_LE_C_MOD_16")

    def test_expect_error_helper_and_r5_suite(self) -> None:
        res_ok = VERIFY._expect_error("CODE_A", _raise_code_a)
        self.assertTrue(res_ok["caught"])
        res_wrong = VERIFY._expect_error("CODE_A", _raise_code_b)
        self.assertFalse(res_wrong["caught"])
        res_none = VERIFY._expect_error("CODE_A", lambda: 42)
        self.assertFalse(res_none["caught"])

        r5 = VERIFY.run_r5_negative_controls()
        self.assertTrue(r5["all_caught"])
        self.assertEqual(r5["total_controls"], 20)
        self.assertEqual(r5["caught_controls"], 20)

    def test_fail_closed_without_torch_and_cli_modes(self) -> None:
        # --no-torch-scope ALWAYS emits verification_scope=no_torch_partial, overall_pass=False, RC=1
        out_nt = io.StringIO()
        err_nt = io.StringIO()
        with redirect_stdout(out_nt), redirect_stderr(err_nt):
            rc_nt = VERIFY.main(["--no-torch-scope"])
        self.assertEqual(rc_nt, 1)
        payload_nt = VERIFY.strict_json_loads(out_nt.getvalue())
        self.assertEqual(payload_nt["verification_scope"], "no_torch_partial")
        self.assertFalse(payload_nt["overall_pass"])
        self.assertFalse(payload_nt["part_b_muon_spectral_band"]["kg3_pass"])
        self.assertFalse(payload_nt["part_c_192d_block64"]["kg4_pass"])
        self.assertFalse(payload_nt["part_d_cispo_dropin"]["part_d_pass"])

        # Simulated missing torch WITHOUT --no-torch-scope MUST fail closed (no_torch_fail_closed, RC=1)
        orig_try_torch = VERIFY._try_import_torch
        try:
            VERIFY._try_import_torch = lambda *, allow_no_torch=False: None
            out_fc = io.StringIO()
            err_fc = io.StringIO()
            with redirect_stdout(out_fc), redirect_stderr(err_fc):
                rc_fc = VERIFY.main([])
            self.assertEqual(rc_fc, 1)
            payload_fc = VERIFY.strict_json_loads(out_fc.getvalue())
            self.assertEqual(payload_fc["verification_scope"], "no_torch_fail_closed")
            self.assertFalse(payload_fc["overall_pass"])
            self.assertFalse(payload_fc["part_b_muon_spectral_band"]["kg3_pass"])
            self.assertFalse(payload_fc["part_c_192d_block64"]["kg4_pass"])
            self.assertFalse(payload_fc["part_d_cispo_dropin"]["part_d_pass"])
            with self.assertRaisesRegex(ValueError, "R5_20_TORCH_UNAVAILABLE"):
                VERIFY.main(["--write-results"])
            with self.assertRaisesRegex(ValueError, "R5_20_TORCH_UNAVAILABLE"):
                VERIFY.main(["--check-results"])
        finally:
            VERIFY._try_import_torch = orig_try_torch

        # Live full torch path (when torch is installed in active Python)
        has_torch = VERIFY._try_import_torch() is not None
        if has_torch:
            out_buf = io.StringIO()
            err_buf = io.StringIO()
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = VERIFY.main([])
            self.assertEqual(rc, 0)
            payload = VERIFY.strict_json_loads(out_buf.getvalue())
            self.assertEqual(payload["verification_scope"], "full_torch_verified")
            self.assertTrue(payload["overall_pass"])
            self.assertTrue(payload["part_b_muon_spectral_band"]["kg3_pass"])
            self.assertTrue(payload["part_c_192d_block64"]["kg4_pass"])
            self.assertTrue(payload["part_d_cispo_dropin"]["part_d_pass"])
            self.assertIn("overall_pass=True", err_buf.getvalue())
            self.assertIn("max_rss_kb=", err_buf.getvalue())

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_res = Path(tmpdir) / "results.json"
                orig_path = VERIFY.RESULTS_PATH
                try:
                    VERIFY.RESULTS_PATH = tmp_res
                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        rc_w = VERIFY.main(["--write-results", "--check-results"])
                    self.assertEqual(rc_w, 0)

                    # --no-torch-scope --check-results validates saved full JSON but still exits RC=1 (partial scope)
                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        rc_pc = VERIFY.main(["--no-torch-scope", "--check-results"])
                    self.assertEqual(rc_pc, 1)

                    # Exercise every fail-closed tamper path in --check-results and _check_saved_results_partial
                    saved_full = VERIFY.strict_json_loads(tmp_res.read_text(encoding="utf-8"))

                    bad_scope = dict(saved_full, verification_scope="no_torch_partial")
                    tmp_res.write_text(json.dumps(bad_scope), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "R5_RESULTS_MISMATCH"):
                        VERIFY.main(["--check-results"])
                    with self.assertRaisesRegex(ValueError, "R5_RESULTS_MISMATCH"):
                        VERIFY.main(["--no-torch-scope", "--check-results"])

                    bad_part_a = json.loads(json.dumps(saved_full))
                    bad_part_a["part_a_exact_q"]["grpo_dead_zone_cases"] = 7
                    with self.assertRaisesRegex(ValueError, "R5_RESULTS_MISMATCH"):
                        VERIFY._check_saved_results_partial(bad_part_a, payload_nt)

                    bad_missing_sec = json.loads(json.dumps(saved_full))
                    bad_missing_sec["part_b_muon_spectral_band"] = None
                    with self.assertRaisesRegex(ValueError, "R5_RESULTS_MISMATCH"):
                        VERIFY._check_saved_results_partial(bad_missing_sec, payload_nt)

                    bad_part_b = json.loads(json.dumps(saved_full))
                    bad_part_b["part_b_muon_spectral_band"]["bernstein_total_pieces"] = 48
                    with self.assertRaisesRegex(ValueError, "R5_RESULTS_MISMATCH"):
                        VERIFY._check_saved_results_partial(bad_part_b, payload_nt)

                    bad_part_c = json.loads(json.dumps(saved_full))
                    bad_part_c["part_c_192d_block64"]["padding_channels"] = 1
                    with self.assertRaisesRegex(ValueError, "R5_RESULTS_MISMATCH"):
                        VERIFY._check_saved_results_partial(bad_part_c, payload_nt)

                    bad_part_c_bf16 = json.loads(json.dumps(saved_full))
                    bad_part_c_bf16["part_c_192d_block64"]["u192_bf16_orthog_right_max_err"] = 0.01
                    with self.assertRaisesRegex(ValueError, "R5_RESULTS_MISMATCH"):
                        VERIFY._check_saved_results_partial(bad_part_c_bf16, payload_nt)

                    bad_part_d = json.loads(json.dumps(saved_full))
                    bad_part_d["part_d_cispo_dropin"]["step_telemetry"]["cispo_rescued_tokens"] = 0
                    with self.assertRaisesRegex(ValueError, "R5_RESULTS_MISMATCH"):
                        VERIFY._check_saved_results_partial(bad_part_d, payload_nt)

                    bad_part_d_tc = json.loads(json.dumps(saved_full))
                    bad_part_d_tc["part_d_cispo_dropin"]["torch_dropin_check"]["all_token_grads_nonzero"] = False
                    with self.assertRaisesRegex(ValueError, "R5_RESULTS_MISMATCH"):
                        VERIFY._check_saved_results_partial(bad_part_d_tc, payload_nt)
                finally:
                    VERIFY.RESULTS_PATH = orig_path


if __name__ == "__main__":
    unittest.main(verbosity=2)
