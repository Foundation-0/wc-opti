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
    MultiChannelQSIConfig,
    OrthTriadError,
    OrthTriadSafetyEngine,
    OrthTriadWiringConfig,
    P441CascadeConfig,
    detreduce_sum_vectors,
)


class TestOrthTriadQSIGate(unittest.TestCase):
    def test_full_runtime_verifier_and_r5_controls(self) -> None:
        verdict = run_all()
        self.assertTrue(verdict["overall_pass"])
        self.assertEqual(len(verdict["suites"]), 8)
        self.assertEqual(verdict["r5_negative_controls"]["total_controls"], 16)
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


if __name__ == "__main__":
    unittest.main()
