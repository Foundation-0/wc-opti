# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit and R5 test suite for wc_opti.orthtriad_qsi_gate."""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
EXP_DIR = REPO_ROOT / "experiments" / "dec05_orthtriad_qsi_runtime"
for _p in (SRC_DIR, EXP_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from verify_orthtriad_runtime import run_all  # noqa: E402
from wc_opti import OptiFlags  # noqa: E402
from wc_opti.orthtriad_qsi_gate import (  # noqa: E402
    AnchorCheckpointManager,
    DyadicTwoWayConfig,
    DyadicTwoWayStoppingGate,
    MultiChannelQSIConfig,
    OrthTriadError,
    OrthTriadSafetyEngine,
    OrthTriadWiringConfig,
    P441CascadeConfig,
    PacedWhiteCircleGate,
    detreduce_sum_vectors,
    exact_q_dyadic_two_way_variance,
    verify_dyadic_swap_symmetry_q,
    verify_dyadic_variance_conservation_q,
)


class TestOrthTriadQSIGate(unittest.TestCase):
    def test_full_runtime_verifier_and_r5_controls(self) -> None:
        verdict = run_all()
        self.assertTrue(verdict["overall_pass"])
        self.assertEqual(len(verdict["suites"]), 9)
        self.assertEqual(verdict["r5_negative_controls"]["total_controls"], 25)
        self.assertTrue(verdict["r5_negative_controls"]["all_caught"])

    def test_opti_flags_default_enabled(self) -> None:
        flags = OptiFlags()
        self.assertTrue(flags.orthtriad_qsi)

    def test_detreduce_exact_permutation_and_splitk(self) -> None:
        rows = [[10, 20, 30, 40], [5, 15, 25, 35], [100, 200, 300, 400], [1, 2, 3, 4]]
        s1 = detreduce_sum_vectors(rows, 4, split_k=1)
        s2 = detreduce_sum_vectors(list(reversed(rows)), 4, split_k=2)
        s3 = detreduce_sum_vectors([rows[2], rows[0], rows[3], rows[1]], 4, split_k=4)
        self.assertEqual(s1, (116, 237, 358, 479))
        self.assertEqual(s1, s2)
        self.assertEqual(s2, s3)

    def test_engine_audit_summary_deterministic(self) -> None:
        e1 = OrthTriadSafetyEngine()
        e2 = OrthTriadSafetyEngine()
        e1.step_qsi_bus([[10, 10, 10, 10]], raw_exogenous_telemetry=0, solo_benign_signal=500)
        e2.step_qsi_bus([[10, 10, 10, 10]], raw_exogenous_telemetry=0, solo_benign_signal=500)
        self.assertEqual(e1.audit_summary()["payload_sha256"], e2.audit_summary()["payload_sha256"])

    def test_anchor_rollback_exact_identity(self) -> None:
        mgr = AnchorCheckpointManager((7, -3, 12), max_cumulative_l1_drift=10, max_cumulative_linf_drift=6)
        r1 = mgr.apply_delta_and_guard((2, 1, 0))
        self.assertFalse(r1["rolled_back"])
        r2 = mgr.apply_delta_and_guard((8, 0, 0))
        self.assertTrue(r2["rolled_back"])
        self.assertEqual(mgr.current_state, (7, -3, 12))
        self.assertEqual(len(mgr.rollback_history), 1)

    def test_negative_guards_fail_closed(self) -> None:
        with self.assertRaises(OrthTriadError) as e_rank:
            MultiChannelQSIConfig(quench_rates=(20, 0, 20, 20)).validate_and_certify()
        self.assertEqual(e_rank.exception.code, "ERR_RANK_DEFICIENT_CHANNEL")

        with self.assertRaises(OrthTriadError) as e_di1:
            OrthTriadWiringConfig(bleed_lambda=Fraction(1, 100)).validate()
        self.assertEqual(e_di1.exception.code, "ERR_DI1_SCOPE_BLEED")

        with self.assertRaises(OrthTriadError) as e_di2:
            OrthTriadWiringConfig(d3_tap_mode="post_quench").validate()
        self.assertEqual(e_di2.exception.code, "ERR_DI2_POST_QUENCH_BLINDNESS")

        with self.assertRaises(OrthTriadError) as e_pol:
            P441CascadeConfig(policy_ids=(), inline_policies=()).validate()
        self.assertEqual(e_pol.exception.code, "ERR_HALO_UNLINKED_POLICIES")

    def test_p440_dyadic_exact_q_swap_symmetry_and_zero_float_drift(self) -> None:
        y_asym = [
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 0, 0, 0, 0],
        ]
        y_swap = [[1 - y_asym[i][j] for i in range(6)] for j in range(6)]
        est_ab = exact_q_dyadic_two_way_variance(y_asym)
        est_ba = exact_q_dyadic_two_way_variance(y_swap)
        self.assertEqual(est_ab.v_2way, Fraction(119, 2700))
        self.assertEqual(est_ba.v_2way, Fraction(119, 2700))
        verify_dyadic_swap_symmetry_q(est_ab.v_2way, est_ba.v_2way)
        self.assertNotEqual(est_ab.v_1way_a, est_ba.v_1way_a)

        # Exact boundary tie: phat == tau_safe must not stop
        y_near = [[1] * 8 for _ in range(8)]
        y_near[0][0] = 0
        gate = DyadicTwoWayStoppingGate(DyadicTwoWayConfig(tau_safe=Fraction(63, 64), checkpoints=(8,)))
        r1 = gate.evaluate_window(y_near, checkpoint_idx=0, seed_offset=3)
        r2 = gate.evaluate_window(y_near, checkpoint_idx=0, seed_offset=3)
        self.assertTrue(r1["exact_q_only"])
        self.assertFalse(r1["stop_safe"])
        self.assertEqual(r1["payload_sha256"], r2["payload_sha256"])

    def test_p440_asymmetric_drift_bounds_false_safe_vs_naive_1way(self) -> None:
        import random

        gate = DyadicTwoWayStoppingGate()
        stops_2way = 0
        stops_1way = 0
        n_eps = 120
        alpha_tails = (Fraction(1, 80), Fraction(1, 160), Fraction(1, 320))
        rng = random.Random(20261205)
        for ep in range(n_eps):
            ua = [rng.gauss(0.0, 0.20) for _ in range(16)]
            vb = [rng.gauss(0.0, 1.00) for _ in range(16)]
            y_full = [
                [1 if (ua[i] - vb[j] + rng.gauss(0.0, 0.20)) > 0.0 else 0 for j in range(16)]
                for i in range(16)
            ]
            if gate.evaluate_sequential_episode(y_full, episode_id=f"u-{ep}", seed_offset=ep)["stopped_safe"]:
                stops_2way += 1
            # Naive 1-way bootstrap ignores B variance
            for ck_idx, n_k in enumerate((8, 12, 16)):
                sub = [row[:n_k] for row in y_full[:n_k]]
                row_sums = [sum(r) for r in sub]
                brng = random.Random(7001 + ep * 31 + ck_idx)
                tots = sorted(sum(row_sums[brng.randrange(n_k)] for _ in range(n_k)) for _ in range(180))
                lo_q = alpha_tails[ck_idx] * Fraction(179, 1)
                lo_idx = lo_q.numerator // lo_q.denominator
                if Fraction(tots[lo_idx], n_k * n_k) > Fraction(1, 2):
                    stops_1way += 1
                    break
        self.assertGreaterEqual(Fraction(stops_1way, n_eps), Fraction(3, 10))
        self.assertLessEqual(Fraction(stops_2way, n_eps), Fraction(1, 40))

    def test_p440_stacked_p441_pacing_and_policy_ids_preserved(self) -> None:
        cfg = P441CascadeConfig(
            environment_id="halo-unit-stacked",
            policy_ids=("pol_orthtriad_v1", "pol_airlock_v1"),
            model_id="google/gemma-4-31B-it",
            max_events_per_sec=Fraction(5, 1),
        )
        gate = PacedWhiteCircleGate(cfg)
        self.assertEqual(gate.certification["budget_stretch_x_q"], "40/3")
        self.assertEqual(gate.certification["dyadic_max_savings_q"], "3/4")
        self.assertEqual(gate.certification["stacked_p441_p440_stretch_x_q"], "160/3")

        ep = gate.evaluate_dyadic_episode([[1] * 16 for _ in range(16)], episode_id="safe-0", pace_via_p441=True)
        self.assertTrue(ep["stopped_early"])
        self.assertEqual(ep["calls_used"], 64)
        self.assertEqual(ep["calls_saved"], 192)
        self.assertEqual(ep["savings_fraction_q"], "3/4")
        self.assertEqual(ep["paced_events_dispatched"], 64)
        self.assertEqual(ep["paced_slept_s_q"], "59/5")
        self.assertEqual(ep["policy_ids"], ["pol_orthtriad_v1", "pol_airlock_v1"])

    def test_p440_fail_closed_invalid_alpha_bool_int_empty_window(self) -> None:
        with self.assertRaises(OrthTriadError) as e_zero:
            DyadicTwoWayConfig(alpha_total=Fraction(0, 1)).validate()
        self.assertEqual(e_zero.exception.code, "ERR_DYADIC_INVALID_ALPHA")

        with self.assertRaises(OrthTriadError) as e_hi:
            DyadicTwoWayConfig(alpha_total=Fraction(3, 4)).validate()
        self.assertEqual(e_hi.exception.code, "ERR_DYADIC_INVALID_ALPHA")

        with self.assertRaises(OrthTriadError) as e_flt:
            DyadicTwoWayConfig(alpha_total=0.05).validate()  # type: ignore[arg-type]
        self.assertEqual(e_flt.exception.code, "ERR_FLOAT_FORBIDDEN_IN_EXACT_Q")

        with self.assertRaises(OrthTriadError) as e_balpha:
            DyadicTwoWayConfig(alpha_total=True).validate()  # type: ignore[arg-type]
        self.assertEqual(e_balpha.exception.code, "ERR_BOOL_AS_NUMBER")

        gate = DyadicTwoWayStoppingGate()
        with self.assertRaises(OrthTriadError) as e_bcell:
            gate.evaluate_window([[True, 0], [0, 1]])  # type: ignore[list-item]
        self.assertEqual(e_bcell.exception.code, "ERR_NON_EXACT_INT")

        with self.assertRaises(OrthTriadError) as e_empty:
            gate.evaluate_window([])
        self.assertEqual(e_empty.exception.code, "ERR_DYADIC_EMPTY_WINDOW")

        with self.assertRaises(OrthTriadError) as e_empty_row:
            gate.evaluate_window([[], []])
        self.assertEqual(e_empty_row.exception.code, "ERR_DYADIC_EMPTY_WINDOW")

        with self.assertRaises(OrthTriadError) as e_1way:
            verify_dyadic_variance_conservation_q(
                Fraction(1, 400), Fraction(1, 16), Fraction(1, 1), Fraction(0, 1), 25, 25
            )
        self.assertEqual(e_1way.exception.code, "ERR_DYADIC_VARIANCE_UNDERESTIMATE")

    def test_p440_custom_alpha_exact_q_chernoff_fallback(self) -> None:
        cfg = DyadicTwoWayConfig(alpha_total=Fraction(1, 30), checkpoints=(8, 12))
        cert = cfg.validate()
        self.assertTrue(cert["exact_q_only"])
        gate = DyadicTwoWayStoppingGate(cfg)
        res = gate.evaluate_window([[1] * 8 for _ in range(8)], checkpoint_idx=0)
        self.assertTrue(res["stop_safe"])


if __name__ == "__main__":
    unittest.main()
