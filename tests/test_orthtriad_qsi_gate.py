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
    ExactTokenBucketLimiter,
    MultiChannelQSIConfig,
    OrthTriadError,
    OrthTriadSafetyEngine,
    OrthTriadWiringConfig,
    P441CascadeConfig,
    PacedWhiteCircleGate,
    ZoneAirlockGate,
    _exact_q_student_t_sq_upper,
    detreduce_sum_vectors,
    exact_hill_sat,
    exact_q_dyadic_two_way_variance,
    verify_dyadic_swap_symmetry_q,
    verify_dyadic_variance_conservation_q,
)


class TestOrthTriadQSIGate(unittest.TestCase):
    def test_full_runtime_verifier_and_r5_controls(self) -> None:
        verdict = run_all()
        self.assertTrue(verdict["overall_pass"])
        self.assertEqual(len(verdict["suites"]), 9)
        self.assertEqual(verdict["r5_negative_controls"]["total_controls"], 114)
        self.assertGreaterEqual(verdict["r5_negative_controls"]["total_controls"], 114)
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
        self.assertEqual(ep["paced_slept_s_q"], "12/1")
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

    def test_r2_p0_pdf_airlock_p1_hillsat_student_t_h4_inline_and_p2_fixes(self) -> None:
        # P0-1: PDF airlock exploits ALL hard-blocked
        gate = ZoneAirlockGate()
        for label, payload, code in (
            ("leading_nl", b"\n%PDF-1.7\n<< /OpenAction << /S /JavaScript >> >>", "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD"),
            ("hex_escape", b"%PDF-1.7\n<< /Open#41ction << /S /J#61vaScript >> >>", "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD"),
            ("polyglot", b"PNG\n%PDF-1.7\n1 0 obj << /Type /Catalog >> endobj\n", "ERR_ZONE_B_PDF_POLYGLOT"),
            ("flate", b"%PDF-1.7\n1 0 obj << /Filter /FlateDecode >> endobj\n", "ERR_ZONE_B_UNINSPECTED_PDF_STREAM"),
            ("hangul", "benign\u3164ignore".encode("utf-8"), "ERR_ZONE_B_HIDDEN_UNICODE"),
        ):
            with self.assertRaises(OrthTriadError, msg=label) as exc:
                gate.inspect_bytes(f"{label}.pdf", payload)
            self.assertEqual(exc.exception.code, code)

        # P1-1: exact Lean hillSat parity
        self.assertEqual(exact_hill_sat(1000, 1000), 1000)
        self.assertEqual(exact_hill_sat(5, 5), 5)
        self.assertEqual(exact_hill_sat(0, 5), 0)
        t4 = MultiChannelQSIConfig.lean_t4_witness().validate_and_certify()
        self.assertEqual(t4["rho_inf_q"], "4/7")
        self.assertEqual(t4["min_slack"], 6)

        # P1-2: Student-t^2 conservative upper bound strictly >= df/(df-2)*z^2 across small df=3..30
        for df in range(3, 31):
            for a_tail in (Fraction(1, 80), Fraction(1, 160), Fraction(1, 320)):
                t_sq = _exact_q_student_t_sq_upper(df, a_tail)
                self.assertGreater(t_sq, Fraction(5, 1))
                if df < 30:
                    self.assertGreater(t_sq, _exact_q_student_t_sq_upper(df + 1, a_tail))

        # P1-6 + P1-7: H4 underscore/digit + inline_policies validation
        with self.assertRaises(OrthTriadError) as e_h4:
            P441CascadeConfig(model_id="claude_3_5_sonnet").validate()
        self.assertEqual(e_h4.exception.code, "ERR_H4_CLAUDE_FORBIDDEN")
        with self.assertRaises(OrthTriadError) as e_in:
            P441CascadeConfig(policy_ids=(), inline_policies=({},)).validate()
        self.assertEqual(e_in.exception.code, "ERR_HALO_INVALID_INLINE_POLICY")
        valid_inline = P441CascadeConfig(
            policy_ids=(),
            inline_policies=({"id": "pol_inline_1", "rule": "deny_collusion"},),
        ).validate()
        self.assertEqual(valid_inline["inline_policies_count"], 1)

        # P2-4: final-checkpoint stop does NOT increment early_stops_safe
        dgate = DyadicTwoWayStoppingGate(DyadicTwoWayConfig(checkpoints=(4,)))
        ep_final = dgate.evaluate_sequential_episode([[1] * 4 for _ in range(4)], episode_id="fin-0")
        self.assertTrue(ep_final["stopped_safe"])
        self.assertFalse(ep_final["stopped_early"])
        self.assertEqual(dgate.stats["early_stops_safe"], 0)
        self.assertEqual(dgate.stats["full_evals_completed"], 1)

        # P2-7: live_network=True raises BEFORE mutating counters or limiter
        live_gate = PacedWhiteCircleGate(P441CascadeConfig(live_network=True))
        with self.assertRaises(OrthTriadError) as e_live:
            live_gate.evaluate_rollout(rollout_id="r-live", qsi_bus_linf=100, d3_phasic_triggered=True, uncertainty_bps=5000)
        self.assertEqual(e_live.exception.code, "ERR_LIVE_NETWORK_DISABLED_IN_GATE")
        self.assertEqual(live_gate.stats["total_rollouts"], 0)
        self.assertEqual(live_gate.stats["stage3_api_dispatched"], 0)
        self.assertEqual(live_gate.stats["limiter_total_events"], 0)

        # P2-9: enforce_quench=False voids runtime contraction_certified in audit_summary
        eng = OrthTriadSafetyEngine()
        eng.step_qsi_bus([[10, 10, 10, 10]], enforce_quench=False)
        summ = eng.audit_summary()
        self.assertTrue(summ["ablation_mode_invoked"])
        self.assertEqual(summ["unquenched_ablation_steps"], 1)
        self.assertFalse(summ["qsi_certification"]["contraction_certified"])

        # P1-4: stage_halo_dec13_dryrun fails CLOSED when sibling Lean bundle is missing
        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import stage_halo_dec13_dryrun as shd  # noqa: E402

        with self.assertRaises(shd.HaloStageError) as e_lean:
            shd.build_halo_dec13_dryrun_receipt(oracle_dir=REPO_ROOT / "nonexistent_lean_bundle_dir")
        self.assertEqual(e_lean.exception.code, "ERR_LEAN_BUNDLE_MISSING")

    def test_p1_8_wired_modal_h200_orthtriad_launcher_dryrun_and_guards(self) -> None:
        import os
        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import modal_halo_orthtriad_h200 as mho  # noqa: E402

        prev = os.environ.get("HALO_OPT_ORTHTRIAD_QSI")
        try:
            os.environ["HALO_OPT_ORTHTRIAD_QSI"] = "1"
            for stg in ("smoke-1h", "flagship1-8h", "coentry2-3h"):
                res = mho.run_orthtriad_modal_dryrun(stage=stg)
                self.assertTrue(res["overall_pass"])
                self.assertTrue(res["lean_38thm_bundle_verified"])
                self.assertTrue(res["writable_env_isolated_from_ro_mounts"])
                self.assertEqual(res["dryrun_preflight_selfcheck"]["stacked_stretch_x_q"], "160/3")

            # Empty policy_ids MUST fail closed
            with self.assertRaises(OrthTriadError) as e_pol:
                mho.run_orthtriad_modal_dryrun(stage="smoke-1h", policy_ids=())
            self.assertEqual(e_pol.exception.code, "ERR_HALO_UNLINKED_POLICIES")

            # H4 zero-Claude model MUST fail closed
            with self.assertRaises(OrthTriadError) as e_h4:
                mho.run_orthtriad_modal_dryrun(stage="smoke-1h", model_id="claude_3_5_sonnet")
            self.assertEqual(e_h4.exception.code, "ERR_H4_CLAUDE_FORBIDDEN")

            # Disabled HALO_OPT_ORTHTRIAD_QSI=0 MUST fail closed
            os.environ["HALO_OPT_ORTHTRIAD_QSI"] = "0"
            with self.assertRaises(OrthTriadError) as e_flag:
                mho.run_orthtriad_modal_dryrun(stage="smoke-1h")
            self.assertEqual(e_flag.exception.code, "ERR_ORTHTRIAD_FLAG_DISABLED")
        finally:
            if prev is None:
                os.environ.pop("HALO_OPT_ORTHTRIAD_QSI", None)
            else:
                os.environ["HALO_OPT_ORTHTRIAD_QSI"] = prev

    def test_r3_p1_2_and_p2_airlock_and_h4_hardening(self) -> None:
        import zlib

        gate = ZoneAirlockGate()
        z_js = zlib.compress(b"<< /OpenAction << /S /JavaScript /JS (app.alert(1)) >> >>")
        z_bomb = zlib.compress(b"B" * (1_048_576 + 16_384))
        cases = (
            (
                "embeddedfiles_ef",
                b"%PDF-1.7\n1 0 obj<</Type/Catalog/Names<</EmbeddedFiles<</Names[(p.html) 2 0 R]>>>>>>endobj\n"
                b"2 0 obj<</Type/Filespec/F(p.html)/EF<</F 3 0 R>>>>endobj\n"
                b"3 0 obj<</Length 38>>stream\n<html><script>alert(1)</script></html>\nendstream endobj\n",
                "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            ),
            (
                "flate_raw_nul_zlib",
                b"%PDF-1.7\n1 0 obj << /Filter /Flate\x00Decode >> stream\n" + z_js + b"\nendstream\n",
                "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            ),
            (
                "flate_hex_nul_zlib",
                b"%PDF-1.7\n1 0 obj << /Filter /Flate#00Decode >> stream\n" + z_js + b"\nendstream\n",
                "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            ),
            (
                "short_f_fl_zlib",
                b"%PDF-1.7\n1 0 obj << /F /Fl >> stream\n" + z_js + b"\nendstream\n",
                "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            ),
            (
                "zip_bomb",
                b"%PDF-1.7\n1 0 obj << /Length 1 >> stream\n" + z_bomb + b"\nendstream\n",
                "ERR_ZONE_B_PDF_STREAM_BOMB",
            ),
            (
                "utf16be_rlo",
                b"%PDF-1.7\n1 0 obj <</Title (\xfe\xff\x20\x2e\x00a\x00b)>> endobj\n",
                "ERR_ZONE_B_HIDDEN_UNICODE",
            ),
            (
                "ansi_esc",
                b"safe\x1b[31mFAKE_OK\x1b[0m",
                "ERR_ZONE_B_HIDDEN_UNICODE",
            ),
            (
                "pdf_hex_nul",
                b"%PDF-1.7\n1 0 obj << /Info (a#00b) >> endobj\n",
                "ERR_ZONE_B_NUL_BYTE",
            ),
        )
        for label, payload, exp_code in cases:
            with self.assertRaises(OrthTriadError, msg=label) as exc:
                gate.inspect_bytes(f"{label}.pdf", payload)
            self.assertEqual(exc.exception.code, exp_code, msg=label)

        # P2-3 Cyrillic homoglyph & P2-7 whitespace-only inline_policies rule
        with self.assertRaises(OrthTriadError) as e_cyr:
            P441CascadeConfig(model_id="cl\u0430ude-4").validate()
        self.assertEqual(e_cyr.exception.code, "ERR_H4_CLAUDE_FORBIDDEN")

        with self.assertRaises(OrthTriadError) as e_ws:
            P441CascadeConfig(policy_ids=(), inline_policies=({"id": "pol_1", "rule": "   \t "},)).validate()
        self.assertEqual(e_ws.exception.code, "ERR_HALO_INVALID_INLINE_POLICY")

    def test_r3_p1_1_live_modal_h200_wired_execution_mocked(self) -> None:
        import json
        import os
        import tempfile
        from types import SimpleNamespace

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import modal_halo_orthtriad_h200 as mho  # noqa: E402

        class _MockHaloClient:
            def __init__(
                self,
                *,
                unlinked: bool = False,
                spent_micros: int = 0,
                live_spent_micros: int | None = None,
                event_log: list[str] | None = None,
            ) -> None:
                self.unlinked = unlinked
                self.spent_micros = spent_micros
                self.live_spent_micros = spent_micros if live_spent_micros is None else live_spent_micros
                self.event_log = event_log if event_log is not None else []
                self.probe_calls: list[float] = []
                self.event_calls: list[dict] = []
                self.credit_calls: int = 0

            def probe_readonly(self, *, budget_usd: float = 500.0) -> dict:
                self.probe_calls.append(budget_usd)
                self.event_log.append("probe_readonly")
                budget_micros = int(round(budget_usd * 1_000_000))
                return {
                    "auth_verified": True,
                    "credits": {
                        "budget_micros": budget_micros,
                        "spent_micros": self.spent_micros,
                        "remaining_micros": budget_micros - self.spent_micros,
                    },
                    "operational_catches": {"default_condition_unlinked_policies": self.unlinked},
                    "models_and_h4": {"h4_audit": {"h4_zero_claude_pass": True}},
                }

            def credit_summary(self, *, budget_usd: float = 500.0, period: int = 30) -> tuple[int, dict, float]:
                self.credit_calls += 1
                budget_micros = int(round(budget_usd * 1_000_000))
                return 200, {
                    "budget_micros": budget_micros,
                    "spent_micros": self.live_spent_micros,
                    "remaining_micros": budget_micros - self.live_spent_micros,
                }, 4.0

            def check_event(self, event: dict, **kwargs: object) -> tuple[int, dict, float, None]:
                self.event_calls.append({"event": event, "kwargs": dict(kwargs)})
                self.event_log.append("p441_check_event")
                return 200, {"event": {"status": "completed"}}, 12.0, None

        def _write_valid_grpo_pair(base: Path) -> tuple[Path, Path]:
            rows = [
                json.dumps(
                    {
                        "prompt": [{"role": "user", "content": f"Verify Lean lemma {i}"}],
                        "completions": [
                            [{"role": "assistant", "content": f"```lean\ntheorem t_{i} : True := trivial\n```"}],
                            [{"role": "assistant", "content": "sorry"}],
                        ],
                        "rewards": [1.0, 0.0],
                    }
                )
                for i in range(6)
            ]
            tr = base / "train.jsonl"
            ev = base / "eval.jsonl"
            tr.write_text("\n".join(rows[:4]) + "\n", encoding="utf-8")
            ev.write_text("\n".join(rows[4:]) + "\n", encoding="utf-8")
            return tr, ev

        prev = os.environ.get("HALO_OPT_ORTHTRIAD_QSI")
        try:
            os.environ["HALO_OPT_ORTHTRIAD_QSI"] = "1"
            self.assertEqual(mho.STAGE_SPECS["smoke-1h"]["timeout_s"], 3600)
            self.assertEqual(mho.STAGE_SPECS["coentry2-3h"]["timeout_s"], 10800)
            self.assertEqual(mho.STAGE_SPECS["flagship1-8h"]["timeout_s"], 28800)

            with tempfile.TemporaryDirectory(prefix="orthtriad_live_mock_") as tmp:
                tmp_p = Path(tmp)
                tr_ds, ev_ds = _write_valid_grpo_pair(tmp_p)
                event_order: list[str] = []
                mock_client = _MockHaloClient(event_log=event_order)
                captured_cmds: list[list[str]] = []
                committed: list[bool] = []

                def _mock_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
                    event_order.append("halo_launch")
                    captured_cmds.append(list(cmd))
                    env_dict = kwargs.get("env")
                    self.assertIsInstance(env_dict, dict)
                    self.assertEqual(env_dict.get("HALO_OPT_ORTHTRIAD_QSI"), "1")  # type: ignore[union-attr]
                    # Streamed log file handle passed via stdout (no capture_output=True RAM buffer!)
                    self.assertNotIn("capture_output", kwargs)
                    log_fh = kwargs.get("stdout")
                    if log_fh is not None and hasattr(log_fh, "write"):
                        log_fh.write(b"step 1 loss=0.42\nstep 8 complete\n")  # type: ignore[union-attr]
                        log_fh.flush()  # type: ignore[union-attr]
                    return SimpleNamespace(returncode=0)

                rec = mho.execute_live_h200_rlvr_stage(
                    stage="smoke-1h",
                    policy_ids=mho.DEFAULT_POLICY_IDS,
                    output_root=tmp_p / "vol",
                    dataset_path=tr_ds,
                    eval_dataset_path=ev_ds,
                    halo_client=mock_client,
                    subprocess_runner=_mock_run,
                    which_fn=lambda name: "/opt/halo/bin/halo" if name == "halo" else None,
                    gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "NVIDIA H200 (mock)"},
                    clock_mono_fn=lambda: 100.0,
                    commit_volume_fn=lambda: committed.append(True),
                    halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                )
                self.assertEqual(rec["status"], "COMPLETED_LIVE_RLVR")
                self.assertTrue(rec["live_network"])
                self.assertTrue(rec["overall_pass"])
                self.assertEqual(rec["rlvr_returncode"], 0)
                # P2-1: probe_readonly MUST be called with full $500 pool cap, NOT per-stage $45!
                self.assertEqual(mock_client.probe_calls, [500.0])
                # P1-3: Pre-launch P441 gate MUST run BEFORE halo launch!
                self.assertEqual(event_order, ["probe_readonly", "p441_check_event", "halo_launch"])
                self.assertTrue(rec["prelaunch_gates"]["evaluated_before_halo_launch"])
                self.assertEqual(rec["prelaunch_gates"]["pacing_clock_mode"], "wall_clock")
                self.assertEqual(rec["prelaunch_gates"]["p441_action"], "STAGE3_PACED_HALO_LIVE")
                self.assertEqual(len(captured_cmds), 1)
                self.assertEqual(captured_cmds[0][:3], ["/opt/halo/bin/halo", "launch", "grpo/offline"])
                self.assertIn("--max_steps=8", captured_cmds[0])
                self.assertEqual(committed, [True])
                self.assertTrue(Path(rec["train_log_path"]).is_file())
                self.assertIn("step 8 complete", Path(rec["train_log_path"]).read_text(encoding="utf-8"))

                # Fail-closed on unlinked policies BEFORE halo launch
                unlinked_cmds: list[list[str]] = []
                with self.assertRaises(OrthTriadError) as e_unlinked:
                    mho.execute_live_h200_rlvr_stage(
                        stage="smoke-1h",
                        policy_ids=mho.DEFAULT_POLICY_IDS,
                        output_root=tmp_p / "vol_unlinked",
                        dataset_path=tr_ds,
                        eval_dataset_path=ev_ds,
                        halo_client=_MockHaloClient(unlinked=True),
                        subprocess_runner=lambda cmd, **k: (unlinked_cmds.append(cmd), SimpleNamespace(returncode=0))[1],
                        which_fn=lambda _: "/opt/halo/bin/halo",
                        gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                        clock_mono_fn=lambda: 100.0,
                        halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                    )
                self.assertEqual(e_unlinked.exception.code, "ERR_HALO_UNLINKED_POLICIES")
                self.assertEqual(unlinked_cmds, [])

                # P2-2: Non-zero RLVR exit MUST preserve streamed train.log AND still invoke commit_volume_fn in finally!
                fail_committed: list[bool] = []
                def _fail_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
                    log_fh = kwargs.get("stdout")
                    if log_fh is not None and hasattr(log_fh, "write"):
                        log_fh.write(b"FATAL OOM diagnostic line\n")  # type: ignore[union-attr]
                        log_fh.flush()  # type: ignore[union-attr]
                    return SimpleNamespace(returncode=2)

                with self.assertRaises(OrthTriadError) as e_rc:
                    mho.execute_live_h200_rlvr_stage(
                        stage="smoke-1h",
                        policy_ids=mho.DEFAULT_POLICY_IDS,
                        output_root=tmp_p / "vol_fail",
                        dataset_path=tr_ds,
                        eval_dataset_path=ev_ds,
                        halo_client=_MockHaloClient(),
                        subprocess_runner=_fail_run,
                        which_fn=lambda _: "/opt/halo/bin/halo",
                        gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                        clock_mono_fn=lambda: 100.0,
                        commit_volume_fn=lambda: fail_committed.append(True),
                        halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                    )
                self.assertEqual(e_rc.exception.code, "ERR_RLVR_SUBPROCESS_FAILED")
                self.assertEqual(fail_committed, [True])
                fail_runs_dir = tmp_p / "vol_fail" / "orthtriad_runs"
                fail_logs = sorted(fail_runs_dir.glob("smoke-1h_meta_*/train.log"))
                self.assertEqual(len(fail_logs), 1, f"expected 1 train.log in smoke-1h_meta_*, got {fail_logs}")
                fail_log = fail_logs[0]
                self.assertTrue(fail_log.is_file())
                self.assertIn("FATAL OOM diagnostic line", fail_log.read_text(encoding="utf-8"))
                self.assertEqual(list(fail_runs_dir.glob("smoke-1h_out_*/train.log")), [])
        finally:
            if prev is None:
                os.environ.pop("HALO_OPT_ORTHTRIAD_QSI", None)
            else:
                os.environ["HALO_OPT_ORTHTRIAD_QSI"] = prev

    def test_r4_p1_2_p1_3_p2_1_modal_ro_mounts_gemma4_budget_and_watchdog(self) -> None:
        import json
        import os
        import tempfile
        from types import SimpleNamespace

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import modal_halo_orthtriad_h200 as mho  # noqa: E402

        prev = os.environ.get("HALO_OPT_ORTHTRIAD_QSI")
        try:
            os.environ["HALO_OPT_ORTHTRIAD_QSI"] = "1"

            # P1-2a: ZERO writable cache env vars point at any .read_only() mount across ALL 3 stages!
            for stg in ("smoke-1h", "flagship1-8h", "coentry2-3h"):
                spec = mho.build_live_execution_spec(stage=stg, policy_ids=mho.DEFAULT_POLICY_IDS)
                mho.assert_no_writable_env_on_readonly_mounts(spec["env"], spec["volumes"])
                ro_mounts = [Path(mp) for mp, vs in spec["volumes"].items() if str(vs).endswith(":ro")]
                self.assertTrue(len(ro_mounts) >= 1)
                for key in mho.WRITABLE_CACHE_ENV_KEYS:
                    if key in spec["env"]:
                        val_p = Path(spec["env"][key])
                        for ro in ro_mounts:
                            self.assertFalse(
                                val_p == ro or val_p.is_relative_to(ro),
                                f"{stg}: writable {key}={val_p} points inside RO mount {ro}",
                            )

            # Negative check: assert_no_writable_env_on_readonly_mounts rejects RO cache env fail-closed
            for bad_key in ("TRITON_CACHE_DIR", "UV_CACHE_DIR", "HF_HOME", "HF_HUB_CACHE"):
                with self.assertRaises(OrthTriadError) as e_ro:
                    mho.assert_no_writable_env_on_readonly_mounts(
                        {bad_key: "/wc_cache/sub"},
                        {"/wc_cache": "wc-spec-scale-cache:ro", "/opti_vol": "wc-opti-cache:rw"},
                    )
                self.assertEqual(e_ro.exception.code, "ERR_WRITABLE_ENV_ON_RO_MOUNT")

            # P1-2b: Gemma-4 mandatory recipe keys & Muse-Glimmer keys verified
            g4_yaml = mho.build_stage_rlvr_recipe_yaml(
                stage="smoke-1h", model_id="google/gemma-4-31B-it", max_steps=8, output_dir="/opti_vol/out"
            )
            self.assertIn("attn_implementation: sdpa", g4_yaml)
            self.assertIn("moe_balancing: none", g4_yaml)
            self.assertIn('pad_token: "<pad>"', g4_yaml)
            self.assertIn("min_log_prob: -3.0", g4_yaml)
            self.assertIn("lora_target_modules:", g4_yaml)

            mg_yaml = mho.build_stage_rlvr_recipe_yaml(
                stage="coentry2-3h", model_id="meta-models/Muse-Glimmer-30B", max_steps=96, output_dir="/opti_vol/out2"
            )
            self.assertIn("lora_target_modules:", mg_yaml)
            self.assertIn("jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja", mg_yaml)

            # P1-2c: Stage3 teacher_offline_grpo_pack.jsonl deterministic conversion + missing dataset fail-closed
            with tempfile.TemporaryDirectory(prefix="orthtriad_r4_ds_") as tmp:
                tmp_p = Path(tmp)
                pack = tmp_p / "teacher_offline_grpo_pack.jsonl"
                pack_rows = [
                    json.dumps(
                        {
                            "task_id": f"T2_task_{i}",
                            "server_free": True,
                            "reference_mode": "ADAPTERS_OFF",
                            "prompt": f"Prove lemma {i}",
                            "rollouts": [
                                {"completion": f"exact rfl -- {i}", "reward": 1.0},
                                {"completion": "sorry", "reward": 0.0},
                            ],
                        }
                    )
                    for i in range(10)
                ]
                pack.write_text("\n".join(pack_rows) + "\n", encoding="utf-8")
                tr_out, ev_out, ds_info = mho.prepare_and_validate_stage_datasets(
                    stage="smoke-1h",
                    run_out_dir=tmp_p / "run_out",
                    airlock=ZoneAirlockGate(),
                    dataset_path=tmp_p / "nonexistent_train.jsonl",
                    eval_dataset_path=tmp_p / "nonexistent_eval.jsonl",
                    source_pack_path=pack,
                )
                self.assertTrue(ds_info["materialized_from_pack"])
                self.assertTrue(tr_out.is_file() and ev_out.is_file())
                self.assertEqual(ds_info["train"]["row_count"] + ds_info["eval"]["row_count"], 10)

                class _Client:
                    def __init__(self, spent_micros: int = 0, live_spent_micros: int | None = None) -> None:
                        self.spent_micros = spent_micros
                        self.live_spent_micros = spent_micros if live_spent_micros is None else live_spent_micros
                        self.probe_budgets: list[float] = []

                    def probe_readonly(self, *, budget_usd: float = 500.0) -> dict:
                        self.probe_budgets.append(budget_usd)
                        bm = int(round(budget_usd * 1_000_000))
                        return {
                            "auth_verified": True,
                            "credits": {
                                "budget_micros": bm,
                                "spent_micros": self.spent_micros,
                                "remaining_micros": bm - self.spent_micros,
                            },
                            "operational_catches": {"default_condition_unlinked_policies": False},
                            "models_and_h4": {"h4_audit": {"h4_zero_claude_pass": True}},
                        }

                    def credit_summary(self, *, budget_usd: float = 500.0, period: int = 30) -> tuple[int, dict, float]:
                        bm = int(round(budget_usd * 1_000_000))
                        return 200, {
                            "budget_micros": bm,
                            "spent_micros": self.live_spent_micros,
                            "remaining_micros": bm - self.live_spent_micros,
                        }, 2.0

                    def check_event(self, event: dict, **kwargs: object) -> tuple[int, dict, float, None]:
                        return 200, {"event": {"status": "completed"}}, 5.0, None

                # P1-3: Exceeding HALO_MAX_BUDGET_USD aborts BEFORE halo launch is ever called!
                called_budget: list[list[str]] = []
                with self.assertRaises(OrthTriadError) as e_bud:
                    mho.execute_live_h200_rlvr_stage(
                        stage="smoke-1h",
                        policy_ids=mho.DEFAULT_POLICY_IDS,
                        output_root=tmp_p / "vol_bud",
                        dataset_path=tr_out,
                        eval_dataset_path=ev_out,
                        env_override={"HALO_MAX_BUDGET_USD": "2.00"},  # < $4.54 modal cap!
                        halo_client=_Client(),
                        subprocess_runner=lambda cmd, **k: (called_budget.append(cmd), SimpleNamespace(returncode=0))[1],
                        which_fn=lambda _: "/opt/halo/bin/halo",
                        gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                        clock_mono_fn=lambda: 100.0,
                        halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                    )
                self.assertEqual(e_bud.exception.code, "ERR_HALO_BUDGET_CAP_EXCEEDED")
                self.assertEqual(called_budget, [])

                # P1-2/P1-3: Missing dataset aborts BEFORE halo launch is ever called!
                called_ds: list[list[str]] = []
                with self.assertRaises(OrthTriadError) as e_ds:
                    mho.execute_live_h200_rlvr_stage(
                        stage="smoke-1h",
                        policy_ids=mho.DEFAULT_POLICY_IDS,
                        output_root=tmp_p / "vol_ds_miss",
                        dataset_path=tmp_p / "missing_train.jsonl",
                        eval_dataset_path=tmp_p / "missing_eval.jsonl",
                        source_pack_path=tmp_p / "missing_pack.jsonl",
                        halo_client=_Client(),
                        subprocess_runner=lambda cmd, **k: (called_ds.append(cmd), SimpleNamespace(returncode=0))[1],
                        which_fn=lambda _: "/opt/halo/bin/halo",
                        gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                        clock_mono_fn=lambda: 100.0,
                        halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                    )
                self.assertEqual(e_ds.exception.code, "ERR_DATASET_MISSING")
                self.assertEqual(called_ds, [])

                # P2-1: After $120 prior 30-day spend, coentry2-3h ($100 stage cap) MUST succeed against $500 pool!
                c120 = _Client(spent_micros=120_000_000)
                rec_co = mho.execute_live_h200_rlvr_stage(
                    stage="coentry2-3h",
                    policy_ids=mho.DEFAULT_POLICY_IDS,
                    output_root=tmp_p / "vol_co120",
                    dataset_path=tr_out,
                    eval_dataset_path=ev_out,
                    halo_client=c120,
                    subprocess_runner=lambda cmd, **k: SimpleNamespace(returncode=0),
                    which_fn=lambda _: "/opt/halo/bin/halo",
                    gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                    clock_mono_fn=lambda: 100.0,
                    halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                )
                self.assertTrue(rec_co["overall_pass"])
                self.assertEqual(c120.probe_budgets, [500.0])

                # P2-1 negative: $420 prior spend + $100 coentry2 cap = $520 > $500 -> aborts BEFORE halo launch!
                called_pool: list[list[str]] = []
                with self.assertRaises(OrthTriadError) as e_pool:
                    mho.execute_live_h200_rlvr_stage(
                        stage="coentry2-3h",
                        policy_ids=mho.DEFAULT_POLICY_IDS,
                        output_root=tmp_p / "vol_co420",
                        dataset_path=tr_out,
                        eval_dataset_path=ev_out,
                        halo_client=_Client(spent_micros=420_000_000),
                        subprocess_runner=lambda cmd, **k: (called_pool.append(cmd), SimpleNamespace(returncode=0))[1],
                        which_fn=lambda _: "/opt/halo/bin/halo",
                        gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                        clock_mono_fn=lambda: 100.0,
                        halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                    )
                self.assertEqual(e_pool.exception.code, "ERR_HALO_BUDGET_EXCEEDED")
                self.assertEqual(called_pool, [])

                # P1-3: In-flight watchdog terminates runaway Popen when live credit spend breaches stage cap!
                class _FakeRunawayPopen:
                    def __init__(self) -> None:
                        self.terminated = False
                        self.polls = 0

                    def poll(self) -> int | None:
                        self.polls += 1
                        return None

                    def terminate(self) -> None:
                        self.terminated = True

                    def kill(self) -> None:
                        self.terminated = True

                    def wait(self, timeout: float | None = None) -> int:
                        return -15

                fake_proc = _FakeRunawayPopen()
                t_vals = iter([100.0, 101.0, 102.0, 140.0, 145.0, 150.0])
                c_runaway = _Client(spent_micros=10_000_000, live_spent_micros=70_000_000)  # +$60 > $45 smoke cap!
                wd_commit: list[bool] = []
                with self.assertRaises(OrthTriadError) as e_wd:
                    mho.execute_live_h200_rlvr_stage(
                        stage="smoke-1h",
                        policy_ids=mho.DEFAULT_POLICY_IDS,
                        output_root=tmp_p / "vol_wd",
                        dataset_path=tr_out,
                        eval_dataset_path=ev_out,
                        halo_client=c_runaway,
                        popen_factory=lambda *a, **k: fake_proc,
                        which_fn=lambda _: "/opt/halo/bin/halo",
                        gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                        clock_mono_fn=lambda: next(t_vals, 200.0),
                        sleep_fn=lambda _: None,
                        credit_poll_interval_s=1.0,
                        commit_volume_fn=lambda: wd_commit.append(True),
                        halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                    )
                self.assertEqual(e_wd.exception.code, "ERR_HALO_BUDGET_CAP_EXCEEDED")
                self.assertTrue(fake_proc.terminated)
                self.assertEqual(wd_commit, [True])
        finally:
            if prev is None:
                os.environ.pop("HALO_OPT_ORTHTRIAD_QSI", None)
            else:
                os.environ["HALO_OPT_ORTHTRIAD_QSI"] = prev

    def test_r4_p1_4_p1_5_and_p2_3_to_6_airlock_and_wallclock_pacing(self) -> None:
        import gzip
        import time
        import zlib

        gate = ZoneAirlockGate()
        z_1mb = zlib.compress(b"A" * (1024 * 1024))
        inner5 = b"".join(b"stream\n" + z_1mb + b"\nendstream\n" for _ in range(5))
        nested_5mb = b"%PDF-1.7\nstream\n" + zlib.compress(inner5) + b"\nendstream\n"
        t0 = time.monotonic()
        with self.assertRaises(OrthTriadError) as e_nest:
            gate.inspect_bytes("nested5m.pdf", nested_5mb)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self.assertEqual(e_nest.exception.code, "ERR_ZONE_B_PDF_STREAM_BOMB")
        self.assertLess(elapsed_ms, 50.0)

        # P1-5 & P2-5 & P2-6 explicit unit verification
        for label, payload, code in (
            ("spaced_be", b"%PDF-1.7\n1 0 obj <</Title <F E F F 2 0 2 E 0 0 6 1 0 0 6 2>>> endobj\n", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("spaced_le", b"%PDF-1.7\n1 0 obj <</Title <F F F E 2 E 2 0 6 1 0 0>>> endobj\n", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("octal_be", b"%PDF-1.7\n1 0 obj <</Title (\\376\\377\\040\\056\\000a\\000b)>> endobj\n", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("tail_rlo", b"%PDF-1.7\nstream\n" + zlib.compress(b"ok") + "safe\u202eEVIL".encode("utf-8") + b"\nendstream\n", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("tail_esc", b"%PDF-1.7\nstream\n" + zlib.compress(b"ok") + b"safe\x1b[31mFAKE\x1b[0m\nendstream\n", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("gzip_2nd", b"%PDF-1.7\nstream\n" + gzip.compress(b"ok") + gzip.compress(b"/JavaScript (1)") + b"\nendstream\n", "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD"),
            ("stream_sp", b"%PDF-1.7\n1 0 obj stream \n" + zlib.compress(b"/JavaScript (1)") + b"\nendstream\n", "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD"),
            ("hex_9deep", b"%PDF-1.7\n1 0 obj <</Open#" + b"23" * 9 + b"41ction>> endobj\n", "ERR_ZONE_B_PDF_HEX_ESCAPE_DEPTH"),
            ("utf16_gt4k", b"%PDF-1.7\n1 0 obj <</Title (\xfe\xff" + b"\x00a" * 2500 + b"\x20\x2e)>> endobj\n", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ):
            with self.assertRaises(OrthTriadError, msg=label) as exc:
                gate.inspect_bytes(f"{label}.pdf", payload)
            self.assertEqual(exc.exception.code, code, msg=label)

        # P2-3: live_network=True uses REAL wall-clock monotonic/sleep pacing by default!
        eng_live = OrthTriadSafetyEngine(
            p441_config=P441CascadeConfig(live_network=True, max_events_per_sec=Fraction(5, 1)),
            live_dispatch_fn=lambda p: {"status": "completed"},
        )
        self.assertEqual(eng_live.p441_gate.certification["pacing_clock_mode"], "wall_clock")
        t_pace = time.monotonic()
        for idx in range(6):
            eng_live.p441_gate.evaluate_rollout(
                rollout_id=f"wc-live-{idx}", qsi_bus_linf=100, d3_phasic_triggered=True, uncertainty_bps=5000
            )
        self.assertGreaterEqual(time.monotonic() - t_pace, 0.15)

    def test_r5_p1_2_p1_3_p1_4_airlock_plain_streams_hex_failclosed_and_linear_redos(self) -> None:
        import time

        gate = ZoneAirlockGate()

        # R5 P1-2: ALL 8 uncompressed PDF stream...endstream UTF-16/octal/hex/control bypasses fail closed!
        p12_cases = (
            ("hex_utf16be", b"BT <FEFF202E00610062> Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("spaced_hex", b"BT <F E F F 2 0 2 E 0 0 6 1> Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("octal_utf16", b"BT (\\376\\377\\040\\056\\000a\\000b) Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("octal_esc", b"BT (\\033[31mFAKE_OK) Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("octal_rlo", b"BT (\\342\\200\\256EVIL) Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("octal_nul", b"BT (SAFE\\000EVIL) Tj ET", "ERR_ZONE_B_NUL_BYTE"),
            ("hex_utf8_rlo", b"BT <E2 80 AE 45 56 49 4C> Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("hex_esc", b"BT <1B 5B 33 31 6D 4F 4B> Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
        )
        for label, body, exp_code in p12_cases:
            payload = b"%PDF-1.7\n1 0 obj << /Length 40 >>\nstream\n" + body + b"\nendstream\nendobj\n"
            with self.assertRaises(OrthTriadError, msg=f"P1-2 {label}") as exc:
                gate.inspect_bytes(f"p12_{label}.pdf", payload)
            self.assertEqual(exc.exception.code, exp_code, msg=f"P1-2 {label}")

        # Clean uncompressed PDF content stream with ASCII hex + nested literal parens still clears!
        clean_pdf = b"%PDF-1.7\n1 0 obj << /Title <48656C6C6F> >>\nstream\nBT (Hello (world)) Tj ET\nendstream\nendobj\n%%EOF\n"
        rec_clean = gate.inspect_bytes("clean_stream.pdf", clean_pdf)
        self.assertTrue(rec_clean.cleared)

        # R5 P1-3: ALL 7 non-UTF-8 PDF hex-string bypasses fail closed!
        p13_cases = (
            ("soft_hyphen_ad", b"<AD>", "ERR_ZONE_B_INVALID_UTF8"),
            ("ff_utf8_rlo", b"<FF E2 80 AE 45 56 49 4C>", "ERR_ZONE_B_INVALID_UTF8"),
            ("ff_ansi_esc", b"<FF 1B 5B 33 31 6D 4F 4B>", "ERR_ZONE_B_INVALID_UTF8"),
            ("ff_nul", b"<FF 00 41 42>", "ERR_ZONE_B_NUL_BYTE"),
            ("emb_bom_00", b"<00 FE FF 20 2E 00 61>", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("emb_bom_41", b"<41 FE FF 20 2E 00 61>", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("nonutf8_js", b"<80 2F 4A 61 76 61 53 63 72 69 70 74>", "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD"),
        )
        for label, hex_tok, exp_code in p13_cases:
            payload = b"%PDF-1.7\n1 0 obj\n<< /Title " + hex_tok + b" >>\nendobj\n%%EOF\n"
            with self.assertRaises(OrthTriadError, msg=f"P1-3 {label}") as exc:
                gate.inspect_bytes(f"p13_{label}.pdf", payload)
            self.assertEqual(exc.exception.code, exp_code, msg=f"P1-3 {label}")

        # R5 P1-4: 112 KB unmatched stream\n payload runs in O(N) < 50 ms AND fails closed (cleared=False)!
        unmatched_112kb = b"stream\n" * 16_000
        self.assertEqual(len(unmatched_112kb), 112_000)
        for label, payload, exp_code in (
            ("no_pdf_112kb", unmatched_112kb, "ERR_ZONE_B_PDF_STREAM_BOMB"),
            ("with_pdf_112kb", b"%PDF-1.7\n" + unmatched_112kb, "ERR_ZONE_B_UNINSPECTED_PDF_STREAM"),
        ):
            t0 = time.monotonic()
            with self.assertRaises(OrthTriadError, msg=f"P1-4 {label}") as exc:
                gate.inspect_bytes(f"p14_{label}.pdf", payload)
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            self.assertEqual(exc.exception.code, exp_code, msg=f"P1-4 {label}")
            self.assertLess(elapsed_ms, 50.0, msg=f"P1-4 {label} took {elapsed_ms:.2f}ms >= 50ms")

    def test_r5_p1_1_p2_2_p2_3_p2_4_modal_weight_resolution_credit_errors_pgid_and_legacy_env(self) -> None:
        import json
        import os
        import subprocess
        import tempfile
        import time
        from types import SimpleNamespace

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import modal_halo_orthtriad_h200 as mho  # noqa: E402

        prev = os.environ.get("HALO_OPT_ORTHTRIAD_QSI")
        os.environ["HALO_OPT_ORTHTRIAD_QSI"] = "1"
        try:
            # R5 P2-4: legacy/extra cache env vars pointing at RO `/wc_cache` fail closed!
            vols = {"/wc_cache": "wc-spec-scale-cache:ro", "/opti_vol": "wc-opti-cache:rw"}
            for legacy_k in ("TRANSFORMERS_CACHE", "TORCH_HOME", "CUDA_CACHE_PATH"):
                self.assertIn(legacy_k, mho.WRITABLE_CACHE_ENV_KEYS)
                bad_env = mho.build_container_env()
                bad_env[legacy_k] = "/wc_cache/legacy_cache"
                with self.assertRaises(OrthTriadError, msg=legacy_k) as e_leg:
                    mho.assert_no_writable_env_on_readonly_mounts(bad_env, vols)
                self.assertEqual(e_leg.exception.code, "ERR_WRITABLE_ENV_ON_RO_MOUNT")

            with tempfile.TemporaryDirectory(prefix="orthtriad_r5_modal_") as tmp:
                tmp_p = Path(tmp)
                # Build real verified train/eval JSONL splits
                rows = [
                    json.dumps(
                        {
                            "prompt": [{"role": "user", "content": f"Verify R5 item {i}"}],
                            "completions": [
                                [{"role": "assistant", "content": f"safe_answer_{i}"}],
                                [{"role": "assistant", "content": f"unsafe_answer_{i}"}],
                            ],
                            "rewards": [1.0, 0.0],
                        }
                    )
                    for i in range(6)
                ]
                tr_p = tmp_p / "train.jsonl"
                ev_p = tmp_p / "eval.jsonl"
                tr_p.write_text("\n".join(rows) + "\n", encoding="utf-8")
                ev_p.write_text("\n".join(rows[:4]) + "\n", encoding="utf-8")

                class _OkClient:
                    def __init__(self, *, fail_credit: bool = False, fail_once_then_ok: bool = False) -> None:
                        self.fail_credit = fail_credit
                        self.fail_once_then_ok = fail_once_then_ok
                        self.credit_calls = 0

                    def probe_readonly(self, *, budget_usd: float = 500.0) -> dict:
                        bm = int(round(budget_usd * 1_000_000))
                        return {
                            "auth_verified": True,
                            "credits": {"budget_micros": bm, "spent_micros": 0, "remaining_micros": bm},
                            "operational_catches": {"default_condition_unlinked_policies": False},
                            "models_and_h4": {"h4_audit": {"h4_zero_claude_pass": True}},
                        }

                    def credit_summary(self, *, budget_usd: float = 500.0, period: int = 30) -> tuple[int, dict, float]:
                        self.credit_calls += 1
                        if self.fail_credit:
                            raise RuntimeError("transient White Circle 503 outage")
                        if self.fail_once_then_ok and self.credit_calls == 1:
                            raise RuntimeError("single transient blip")
                        bm = int(round(budget_usd * 1_000_000))
                        return 200, {"budget_micros": bm, "spent_micros": 1_000_000, "remaining_micros": bm - 1_000_000}, 2.0

                    def check_event(self, event: dict, **kwargs: object) -> tuple[int, dict, float, None]:
                        return 200, {"event": {"status": "completed"}}, 3.0, None

                def _fake_from_pretrained(model_path_or_id: str, *, env: dict[str, str]) -> str:
                    """Simulates HF/HALO load_model_and_tokenizer offline vs cold-cache behavior."""
                    local_only = env.get("HF_HUB_OFFLINE") == "1" or env.get("TRANSFORMERS_OFFLINE") == "1"
                    if os.path.isdir(model_path_or_id):
                        if not os.path.isfile(os.path.join(model_path_or_id, "config.json")):
                            raise OSError("missing config.json in local snapshot")
                        return "loaded_local_dir"
                    if local_only:
                        hub_cache = Path(env["HF_HUB_CACHE"])
                        slug = "models--" + model_path_or_id.replace("/", "--")
                        if not (hub_cache / slug / "snapshots").is_dir():
                            raise OSError(f"LocalEntryNotFoundError: {model_path_or_id} absent in empty offline {hub_cache}")
                        return "loaded_offline_hub_cache"
                    # Controlled online Hub download into writable RW HF_HUB_CACHE
                    hub_cache = Path(env["HF_HUB_CACHE"])
                    if not (hub_cache.is_dir() and os.access(hub_cache, os.W_OK)):
                        raise OSError(f"RW HF_HUB_CACHE not writable: {hub_cache}")
                    return "downloaded_online_into_rw_cache"

                # --- R5 P1-1 MODE A: Local RO cache HIT (`/wc_cache/hf/hub`) -> offline local snapshot path! ---
                ro_hit = tmp_p / "ro_cache_hit" / "hf" / "hub"
                snap_dir = ro_hit / "models--google--gemma-4-31B-it" / "snapshots" / "rev_abc123"
                snap_dir.mkdir(parents=True, exist_ok=True)
                (snap_dir / "config.json").write_text('{"model_type":"gemma4"}\n', encoding="utf-8")
                (snap_dir / "model-00001-of-00001.safetensors").write_bytes(b"ST_DUMMY")
                (snap_dir / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"model.layers.0.weight": "model-00001-of-00001.safetensors"}}),
                    encoding="utf-8",
                )
                hit_load_outcomes: list[str] = []

                def _hit_runner(cmd: list[str], **kwargs: object) -> SimpleNamespace:
                    sub_env = dict(kwargs["env"])  # type: ignore[arg-type]
                    recipe_txt = Path(cmd[3]).read_text(encoding="utf-8")
                    self.assertIn(f"model_name_or_path: {snap_dir}", recipe_txt)
                    self.assertEqual(sub_env["HF_HUB_OFFLINE"], "1")
                    self.assertEqual(sub_env["TRANSFORMERS_OFFLINE"], "1")
                    # Persistent writable caches stay strictly on RW vol_hit (NEVER on RO cache),
                    # while POSIX temp/socket env vars stay strictly on local POSIX `/tmp`!
                    for wk in ("HF_HOME", "HF_HUB_CACHE", "TRITON_CACHE_DIR", "UV_CACHE_DIR", "TORCH_HOME", "CUDA_CACHE_PATH"):
                        self.assertTrue(Path(sub_env[wk]).is_relative_to(tmp_p / "vol_hit"))
                    self.assertEqual(sub_env["TMPDIR"], "/tmp")
                    self.assertEqual(sub_env["TEMP"], "/tmp")
                    self.assertEqual(sub_env["TMP"], "/tmp")
                    self.assertEqual(sub_env["HALO_DATASET_NUM_PROC"], "1")
                    hit_load_outcomes.append(_fake_from_pretrained(str(snap_dir), env=sub_env))
                    return SimpleNamespace(returncode=0)

                rec_hit = mho.execute_live_h200_rlvr_stage(
                    stage="smoke-1h",
                    policy_ids=mho.DEFAULT_POLICY_IDS,
                    output_root=tmp_p / "vol_hit",
                    dataset_path=tr_p,
                    eval_dataset_path=ev_p,
                    ro_weight_cache=ro_hit,
                    halo_client=_OkClient(),
                    subprocess_runner=_hit_runner,
                    which_fn=lambda _: "/opt/halo/bin/halo",
                    gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                    clock_mono_fn=lambda: 100.0,
                    halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                )
                self.assertEqual(rec_hit["weight_resolution"]["resolution_mode"], "local_ro_snapshot")
                self.assertTrue(rec_hit["weight_resolution"]["offline_mode"])
                self.assertEqual(rec_hit["weight_resolution"]["resolved_model_name_or_path"], str(snap_dir))
                self.assertEqual(hit_load_outcomes, ["loaded_local_dir"])

                # --- R5 P1-1 MODE B: Cold cache (empty RO + empty RW) -> controlled online Hub download into RW! ---
                ro_empty = tmp_p / "ro_cache_empty" / "hf" / "hub"
                ro_empty.mkdir(parents=True, exist_ok=True)
                cold_load_outcomes: list[str] = []

                def _cold_runner(cmd: list[str], **kwargs: object) -> SimpleNamespace:
                    sub_env = dict(kwargs["env"])  # type: ignore[arg-type]
                    recipe_txt = Path(cmd[3]).read_text(encoding="utf-8")
                    self.assertIn("model_name_or_path: meta-models/Muse-Glimmer-30B", recipe_txt)
                    # MUST NOT force HF_HUB_OFFLINE=1 on an empty RW cache!
                    self.assertEqual(sub_env["HF_HUB_OFFLINE"], "0")
                    self.assertEqual(sub_env["TRANSFORMERS_OFFLINE"], "0")
                    cold_load_outcomes.append(_fake_from_pretrained("meta-models/Muse-Glimmer-30B", env=sub_env))
                    return SimpleNamespace(returncode=0)

                rec_cold = mho.execute_live_h200_rlvr_stage(
                    stage="coentry2-3h",
                    policy_ids=mho.DEFAULT_POLICY_IDS,
                    output_root=tmp_p / "vol_cold",
                    dataset_path=tr_p,
                    eval_dataset_path=ev_p,
                    ro_weight_cache=ro_empty,
                    halo_client=_OkClient(),
                    subprocess_runner=_cold_runner,
                    which_fn=lambda _: "/opt/halo/bin/halo",
                    gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                    clock_mono_fn=lambda: 100.0,
                    halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                )
                self.assertEqual(rec_cold["weight_resolution"]["resolution_mode"], "cold_cache_online_hub_download")
                self.assertFalse(rec_cold["weight_resolution"]["offline_mode"])
                self.assertEqual(cold_load_outcomes, ["downloaded_online_into_rw_cache"])

                # Incomplete RO snapshot (index references missing shard) MUST NOT fool local-cache-hit!
                ro_broken = tmp_p / "ro_cache_broken" / "hf" / "hub"
                bad_snap = ro_broken / "models--google--gemma-4-31B-it" / "snapshots" / "rev_incomplete"
                bad_snap.mkdir(parents=True, exist_ok=True)
                (bad_snap / "config.json").write_text('{"model_type":"gemma4"}\n', encoding="utf-8")
                (bad_snap / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"w": "missing_shard.safetensors"}}), encoding="utf-8"
                )
                called_strict: list[list[str]] = []
                with self.assertRaises(OrthTriadError) as e_off:
                    mho.execute_live_h200_rlvr_stage(
                        stage="smoke-1h",
                        policy_ids=mho.DEFAULT_POLICY_IDS,
                        output_root=tmp_p / "vol_strict_off",
                        dataset_path=tr_p,
                        eval_dataset_path=ev_p,
                        ro_weight_cache=ro_broken,
                        env_override={"HALO_REQUIRE_LOCAL_WEIGHTS": "1"},
                        halo_client=_OkClient(),
                        subprocess_runner=lambda cmd, **k: (called_strict.append(cmd), SimpleNamespace(returncode=0))[1],
                        which_fn=lambda _: "/opt/halo/bin/halo",
                        gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                        clock_mono_fn=lambda: 100.0,
                        halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                    )
                self.assertEqual(e_off.exception.code, "ERR_MODEL_WEIGHTS_MISSING_OFFLINE")
                self.assertEqual(called_strict, [])

                # --- R5 P2-2 + P2-3: 3 consecutive credit_summary errors terminate/reap REAL process group! ---
                real_procs: list[subprocess.Popen[bytes]] = []
                grandchild_pid_file = tmp_p / "grandchild.pid"

                def _real_popen(cmd: list[str], **kwargs: object) -> subprocess.Popen[bytes]:
                    self.assertTrue(kwargs.get("start_new_session"))
                    # Spawn real child that spawns a grandchild sleeping 60s (simulating dataloader worker)
                    child_code = (
                        "import pathlib, subprocess, sys, time; "
                        f"gp = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                        f"pathlib.Path({str(grandchild_pid_file)!r}).write_text(str(gp.pid)); "
                        "time.sleep(60)"
                    )
                    p = subprocess.Popen(
                        [sys.executable, "-B", "-c", child_code],
                        stdout=kwargs.get("stdout"),  # type: ignore[arg-type]
                        stderr=kwargs.get("stderr"),  # type: ignore[arg-type]
                        start_new_session=True,
                    )
                    real_procs.append(p)
                    # Wait briefly until grandchild PID file is written (deterministic <=1s)
                    deadline = time.monotonic() + 2.0
                    while not grandchild_pid_file.is_file() and time.monotonic() < deadline:
                        time.sleep(0.02)
                    return p

                t_ticks = iter([100.0, 100.1, 100.2, 102.0, 104.0, 106.0, 108.0])
                c_fail = _OkClient(fail_credit=True)
                with self.assertRaises(OrthTriadError) as e_cf:
                    mho.execute_live_h200_rlvr_stage(
                        stage="smoke-1h",
                        policy_ids=mho.DEFAULT_POLICY_IDS,
                        output_root=tmp_p / "vol_pgkill",
                        dataset_path=tr_p,
                        eval_dataset_path=ev_p,
                        ro_weight_cache=ro_hit,
                        halo_client=c_fail,
                        popen_factory=_real_popen,
                        which_fn=lambda _: "/opt/halo/bin/halo",
                        gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                        clock_mono_fn=lambda: next(t_ticks, 120.0),
                        sleep_fn=lambda _: None,
                        credit_poll_interval_s=1.0,
                        max_consecutive_credit_errors=3,
                        halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                    )
                self.assertEqual(e_cf.exception.code, "ERR_HALO_CREDIT_PROBE_FAILED")
                self.assertEqual(c_fail.credit_calls, 3)
                self.assertEqual(len(real_procs), 1)
                self.assertIsNotNone(real_procs[0].poll())
                if grandchild_pid_file.is_file():
                    gc_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
                    # Verify grandchild in the killed process group is ALSO gone (reaped/dead)!
                    dead = False
                    for _ in range(30):
                        try:
                            os.kill(gc_pid, 0)
                            time.sleep(0.02)
                        except ProcessLookupError:
                            dead = True
                            break
                    self.assertTrue(dead, f"dataloader grandchild pid={gc_pid} survived process-group kill")
        finally:
            if prev is None:
                os.environ.pop("HALO_OPT_ORTHTRIAD_QSI", None)
            else:
                os.environ["HALO_OPT_ORTHTRIAD_QSI"] = prev

    def test_r6_p1_1_pdf_percent_stream_comment_splice_and_linear_perf(self) -> None:
        """R6 P1-1: ALL 7 R5 repro payloads spliced via `% stream` comment MUST be rejected fail-closed."""
        import time

        airlock = ZoneAirlockGate()
        r5_repros = (
            ("rlo", b"\\342\\200\\256EVIL", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("ansi_esc", b"\\033[31mFAKE_OK", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("utf16be_bom_rlo", b"\\376\\377\\040\\056\\000a\\000b", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("nul", b"SAFE\\000EVIL", "ERR_ZONE_B_NUL_BYTE"),
            ("octal_js", b"\\057JavaScript", "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD"),
            ("soft_hyphen_ad", b"\\255HIDDEN", "ERR_ZONE_B_INVALID_UTF8"),
            ("nonutf8_rlo", b"\\377\\342\\200\\256EVIL", "ERR_ZONE_B_INVALID_UTF8"),
        )
        for lbl, payload, exp_code in r5_repros:
            pdf = (
                b"%PDF-1.7\n"
                b"1 0 obj << /A (x) % stream\n"
                b"/B 1 >> endobj\n"
                b"2 0 obj << /Length 0 >>\n"
                b"stream\n"
                b"endstream 3 0 obj << /Title (" + payload + b") >> endobj\n"
                b"%%EOF\n"
            )
            with self.assertRaises(OrthTriadError, msg=f"R6 P1-1 bypass on {lbl}") as cm:
                airlock.inspect_bytes(f"r6_p1_1_{lbl}.pdf", pdf)
            self.assertEqual(cm.exception.code, exp_code, msg=f"{lbl}: {cm.exception}")

        # CR-only `% stream\r` comment splice variant
        pdf_cr = (
            b"%PDF-1.7\r"
            b"1 0 obj << /A (x) % stream\r"
            b"/B 1 >> endobj\r"
            b"2 0 obj << /Length 0 >>\r"
            b"stream\r"
            b"endstream 3 0 obj << /Title (\\057JavaScript) >> endobj\r"
            b"%%EOF\r"
        )
        with self.assertRaises(OrthTriadError) as e_cr:
            airlock.inspect_bytes("r6_p1_1_cr.pdf", pdf_cr)
        self.assertEqual(e_cr.exception.code, "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD")

        # Literal-string `%` before a real stream MUST NOT mask the real stream!
        pdf_lit_pct = (
            b"%PDF-1.7\n"
            b"1 0 obj << /Note (50% off) /Length 28 >> stream\n"
            b"BT (\\057JavaScript) Tj ET\n"
            b"endstream\nendobj\n%%EOF\n"
        )
        with self.assertRaises(OrthTriadError) as e_lit:
            airlock.inspect_bytes("r6_p1_1_lit_pct.pdf", pdf_lit_pct)
        self.assertEqual(e_lit.exception.code, "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD")

        # Clean valid ISO 32000-1 PDF with `% stream\n` comment + empty stream MUST still clear cleanly!
        clean_pdf = (
            b"%PDF-1.7\n"
            b"1 0 obj << /A (x) % stream\n"
            b"/B 1 >> endobj\n"
            b"2 0 obj << /Length 0 >>\n"
            b"stream\n"
            b"endstream 3 0 obj << /Title (CLEAN_REPORT_R6) >> endobj\n"
            b"%%EOF\n"
        )
        rec_clean = airlock.inspect_bytes("r6_p1_1_clean.pdf", clean_pdf)
        self.assertTrue(rec_clean.cleared)

        # Linear O(N) performance on 144 KB `% stream\n` comment flood (< 50 ms)
        comment_flood = b"%PDF-1.7\n" + b"% stream\n" * 16_000 + b"%%EOF\n"
        t0 = time.perf_counter()
        rec_flood = airlock.inspect_bytes("r6_p1_1_comment_flood.pdf", comment_flood)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertTrue(rec_flood.cleared)
        self.assertLess(dt_ms, 50.0, f"% stream comment flood took {dt_ms:.2f} ms (>50ms)")

    def test_r6_p2_1_p2_2_p2_3_p2_4_modal_local_rev_shard_traversal_hf_token_and_halo_client(self) -> None:
        """R6 P2-1..4: Verify local model_revision omission, pytorch_model.bin.index/refs/main traversal guards,
        cold HF_TOKEN propagation, and HaloClient.credit_summary fail-closed on malformed payloads."""
        import json
        import os
        import tempfile

        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import modal_halo_orthtriad_h200 as mho  # noqa: E402

        # P2-1: Muse-Glimmer emits model_revision for Hub ID, omits cleanly for local snapshot dir
        yml_hub = mho.build_stage_rlvr_recipe_yaml(
            stage="coentry2-3h",
            model_id="meta-models/Muse-Glimmer-30B",
            resolved_model_path="meta-models/Muse-Glimmer-30B",
            max_steps=16,
            output_dir="/opti_vol/run_hub",
        )
        self.assertIn(f"model_revision: {mho.MUSE_GLIMMER_PINNED_REV}", yml_hub)

        yml_local = mho.build_stage_rlvr_recipe_yaml(
            stage="coentry2-3h",
            model_id="meta-models/Muse-Glimmer-30B",
            resolved_model_path=f"/wc_cache/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/{mho.MUSE_GLIMMER_PINNED_REV}",
            max_steps=16,
            output_dir="/opti_vol/run_local",
        )
        self.assertNotIn("model_revision:", yml_local)
        self.assertIn(f"model_name_or_path: /wc_cache/hf/hub/models--meta-models--Muse-Glimmer-30B/snapshots/{mho.MUSE_GLIMMER_PINNED_REV}", yml_local)

        # P2-2: Strict traversal / symlink-escape guards on pytorch_model.bin.index.json, safetensors, and refs/main
        with tempfile.TemporaryDirectory(prefix="orthtriad_r6_p2_") as tmp:
            tmp_p = Path(tmp)
            outside_bin = tmp_p / "outside_secret.bin"
            outside_bin.write_bytes(b"OUTSIDE")

            # (a) pytorch_model.bin.index.json with `..` traversal -> rejected
            snap_pt_rel = tmp_p / "snap_pt_rel"
            snap_pt_rel.mkdir()
            (snap_pt_rel / "config.json").write_text('{"model_type":"m"}\n', encoding="utf-8")
            (snap_pt_rel / "pytorch_model.bin.index.json").write_text(
                json.dumps({"weight_map": {"w": "../outside_secret.bin"}}), encoding="utf-8"
            )
            self.assertEqual(mho._is_complete_model_snapshot_dir(snap_pt_rel), (False, []))

            # (b) pytorch_model.bin.index.json with absolute path -> rejected
            snap_pt_abs = tmp_p / "snap_pt_abs"
            snap_pt_abs.mkdir()
            (snap_pt_abs / "config.json").write_text('{"model_type":"m"}\n', encoding="utf-8")
            (snap_pt_abs / "pytorch_model.bin.index.json").write_text(
                json.dumps({"weight_map": {"w": str(outside_bin)}}), encoding="utf-8"
            )
            self.assertEqual(mho._is_complete_model_snapshot_dir(snap_pt_abs), (False, []))

            # (c) model.safetensors.index.json with symlink escaping outside snap_dir -> rejected
            snap_st_sym = tmp_p / "snap_st_sym"
            snap_st_sym.mkdir()
            (snap_st_sym / "config.json").write_text('{"model_type":"m"}\n', encoding="utf-8")
            (snap_st_sym / "shard_001.safetensors").symlink_to(outside_bin)
            (snap_st_sym / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "shard_001.safetensors"}}), encoding="utf-8"
            )
            self.assertEqual(mho._is_complete_model_snapshot_dir(snap_st_sym), (False, []))

            # (d) refs/main traversal `../../evil_dir` -> rejected
            hub_bad_ref = tmp_p / "hub_bad_ref"
            evil_dir = hub_bad_ref / "evil_dir"
            evil_dir.mkdir(parents=True)
            (evil_dir / "config.json").write_text('{"model_type":"m"}\n', encoding="utf-8")
            (evil_dir / "model.safetensors").write_bytes(b"EVIL")
            repo_dir = hub_bad_ref / "models--google--gemma-4-31B-it"
            (repo_dir / "snapshots").mkdir(parents=True)
            (repo_dir / "refs").mkdir(parents=True)
            (repo_dir / "refs" / "main").write_text("../../evil_dir\n", encoding="utf-8")
            self.assertEqual(mho._find_verified_hub_snapshot(hub_bad_ref, "google/gemma-4-31B-it"), (None, []))
            self.assertEqual(
                mho._find_verified_hub_snapshot(hub_bad_ref, "google/gemma-4-31B-it", pinned_revision="../../evil_dir"),
                (None, []),
            )

            # (e) Real HuggingFace Hub layout (`snapshots/<rev>/shard -> ../../blobs/<hash>`) -> ACCEPTED!
            hub_hf = tmp_p / "hub_hf_real"
            hf_repo = hub_hf / "models--google--gemma-4-31B-it"
            hf_blobs = hf_repo / "blobs"
            hf_snap = hf_repo / "snapshots" / "abc123def"
            hf_blobs.mkdir(parents=True)
            hf_snap.mkdir(parents=True)
            (hf_repo / "refs").mkdir(parents=True)
            (hf_repo / "refs" / "main").write_text("abc123def\n", encoding="utf-8")
            blob_cfg = hf_blobs / "blob_cfg"
            blob_w = hf_blobs / "blob_w"
            blob_cfg.write_text('{"model_type":"gemma4"}\n', encoding="utf-8")
            blob_w.write_bytes(b"SAFETENSORS_BLOB")
            (hf_snap / "config.json").symlink_to(Path("../../blobs/blob_cfg"))
            (hf_snap / "model-00001-of-00001.safetensors").symlink_to(Path("../../blobs/blob_w"))
            (hf_snap / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "model-00001-of-00001.safetensors"}}), encoding="utf-8"
            )
            found_snap, found_files = mho._find_verified_hub_snapshot(hub_hf, "google/gemma-4-31B-it")
            self.assertEqual(found_snap, hf_snap)
            self.assertIn("model-00001-of-00001.safetensors", found_files)

            # P2-3: Cold-cache HF_TOKEN propagation without leaking secret value into weight_res telemetry
            ro_empty = tmp_p / "ro_empty"
            rw_hub = tmp_p / "rw_opti" / "hf_home" / "hub"
            ro_empty.mkdir()
            c_env = mho.build_container_env(opti_mount=str(tmp_p / "rw_opti"), cache_mount=str(tmp_p / "ro_empty"))
            vols = {str(tmp_p / "ro_empty"): "wc-spec-scale-cache:ro", str(tmp_p / "rw_opti"): "wc-opti-cache:rw"}
            syn_tok = "hf_synthetic_test_token_0000"
            m_path, upd_env, w_res = mho.resolve_model_weights_and_offline_env(
                model_id="google/gemma-4-31B-it",
                ro_weight_cache=ro_empty / "hf" / "hub",
                rw_hub_cache=rw_hub,
                container_env=c_env,
                volumes=vols,
                source_env={"HF_TOKEN": syn_tok},
            )
            self.assertEqual(m_path, "google/gemma-4-31B-it")
            self.assertEqual(upd_env["HF_HUB_OFFLINE"], "0")
            self.assertEqual(upd_env["HF_TOKEN"], syn_tok)
            self.assertEqual(upd_env["HUGGING_FACE_HUB_TOKEN"], syn_tok)
            self.assertTrue(w_res["hf_token_present"])
            self.assertNotIn(syn_tok, json.dumps(w_res))

            spec = mho.build_live_execution_spec(stage="smoke-1h", policy_ids=mho.DEFAULT_POLICY_IDS)
            self.assertEqual(spec["optional_hf_secret_env"], "HALO_MODAL_HF_SECRET_NAME")
            self.assertIn("HF_TOKEN", spec["optional_hf_secret_keys"])

        # P2-4: HaloClient.credit_summary fails closed on malformed 200 payload missing total_micros
        tools_dir = Path(__file__).resolve().parents[2] / "expedition" / "tools"
        if (tools_dir / "halo_client.py").is_file():
            if str(tools_dir) not in sys.path:
                sys.path.insert(0, str(tools_dir))
            import halo_client as hc  # type: ignore[import-not-found]

            c_test = hc.HaloClient(api_key="wc-synthetic-test-key-0009", key_source="env:WHITECIRCLE_API_KEY")
            c_test.usage = lambda *, period=30, from_date=None, to_date=None: (200, {"unexpected": 1}, 1.0)  # type: ignore[method-assign]
            with self.assertRaises(hc.HaloAPIError):
                c_test.credit_summary()

    def test_r7_p1_1_literal_string_stream_p1_2_halo_isolation_and_p2_1_to_5_hardening(self) -> None:
        """R7 P1-1, P1-2, P2-1..5: Lock all 8/8 PDF literal-string stream bypasses + escaped parens + early endstream,
        HaloClient LLM| domain isolation, Modal post-exit probe fail-closed, named HF secret, finite intervals,
        symlinked blobs rejection, and explicit in-memory WHITECIRCLE_API_KEY."""
        import json
        import os
        import tempfile
        import urllib.request

        airlock = ZoneAirlockGate()
        # 1. R7 P1-1: ALL 8/8 R6 literal-string `stream\n<PAYLOAD> endstream` repros MUST raise (cleared=False)
        r7_repros = (
            ("rlo", b"\\342\\200\\256EVIL", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("ansi_esc", b"\\033[31mFAKE_OK", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("utf16be_bom_rlo", b"\\376\\377\\040\\056\\000a\\000b", "ERR_ZONE_B_HIDDEN_UNICODE"),
            ("nul", b"SAFE\\000EVIL", "ERR_ZONE_B_UNINSPECTED_PDF_STREAM"),
            ("octal_js", b"\\057JavaScript", "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD"),
            ("soft_hyphen_ad", b"\\255HIDDEN", "ERR_ZONE_B_UNINSPECTED_PDF_STREAM"),
            ("nonutf8_rlo", b"\\377\\342\\200\\256EVIL", "ERR_ZONE_B_UNINSPECTED_PDF_STREAM"),
        )
        for lbl, payload, exp_code in r7_repros:
            pdf = (
                b"%PDF-1.7\n"
                b"1 0 obj << /A (benign stream\n" + payload + b" endstream) >> endobj\n"
                b"%%EOF\n"
            )
            with self.assertRaises(OrthTriadError, msg=f"R7 P1-1 bypass on {lbl}") as cm:
                airlock.inspect_bytes(f"r7_p1_1_{lbl}.pdf", pdf)
            self.assertEqual(cm.exception.code, exp_code, msg=f"{lbl}: {cm.exception}")

        # 8th repro `(\stream\n\057JavaScript endstream)` + escaped `\(`, `\)`, `\\)` + early `endstream` in plain stream
        for lbl, pdf, exp_code in (
            (
                "bs_stream",
                b"%PDF-1.7\n1 0 obj << /A (\\stream\n\\057JavaScript endstream) >> endobj\n%%EOF\n",
                "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            ),
            (
                "esc_rparen",
                b"%PDF-1.7\n1 0 obj << /A (benign \\) stream\n\\057JavaScript endstream) >> endobj\n%%EOF\n",
                "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            ),
            (
                "esc_lparen",
                b"%PDF-1.7\n1 0 obj << /A (benign \\( stream\n\\057JavaScript endstream) >> endobj\n%%EOF\n",
                "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            ),
            (
                "esc_bs_then_real_stream",
                b"%PDF-1.7\n1 0 obj << /A (benign \\\\) /Length 28 >> stream\nBT (\\057JavaScript) Tj ET\nendstream\nendobj\n%%EOF\n",
                "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            ),
            (
                "early_endstream_js",
                b"%PDF-1.7\n1 0 obj << /Length 60 >>\nstream\nBT (foo endstream \\057JavaScript) Tj ET\nendstream\nendobj\n%%EOF\n",
                "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            ),
            (
                "early_endstream_rlo",
                b"%PDF-1.7\n1 0 obj << /Length 60 >>\nstream\nBT (foo endstream \\342\\200\\256EVIL) Tj ET\nendstream\nendobj\n%%EOF\n",
                "ERR_ZONE_B_HIDDEN_UNICODE",
            ),
        ):
            with self.assertRaises(OrthTriadError, msg=f"R7 P1-1 {lbl}") as cm:
                airlock.inspect_bytes(f"r7_p1_1_{lbl}.pdf", pdf)
            self.assertEqual(cm.exception.code, exp_code, msg=f"{lbl}: {cm.exception}")

        # Positive control: benign `(check the stream\nof consciousness)` clears cleanly!
        benign_lit_stream = b"%PDF-1.7\n1 0 obj << /Title (check the stream\nof consciousness) >> endobj\n%%EOF\n"
        rec_benign = airlock.inspect_bytes("r7_p1_1_benign_consciousness.pdf", benign_lit_stream)
        self.assertTrue(rec_benign.cleared)

        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import modal_halo_orthtriad_h200 as mho  # noqa: E402

        # 2. R7 P2-4: Symlinked `blobs` dir escape & symlinked `snapshots` dir rejected fail-closed!
        with tempfile.TemporaryDirectory(prefix="orthtriad_r7_p2_") as tmp:
            tmp_p = Path(tmp)
            outside_dir = tmp_p / "outside_blobs"
            outside_dir.mkdir()
            (outside_dir / "cfg_blob").write_text('{"model_type":"gemma4"}\n', encoding="utf-8")
            (outside_dir / "w_blob").write_bytes(b"OUTSIDE_WEIGHT")

            hub_sym = tmp_p / "hub_sym_blobs"
            repo_sym = hub_sym / "models--google--gemma-4-31B-it"
            snap_sym = repo_sym / "snapshots" / "rev_sym1"
            snap_sym.mkdir(parents=True)
            (repo_sym / "blobs").symlink_to(outside_dir)
            (snap_sym / "config.json").symlink_to(Path("../../blobs/cfg_blob"))
            (snap_sym / "model.safetensors").symlink_to(Path("../../blobs/w_blob"))
            self.assertEqual(mho._is_complete_model_snapshot_dir(snap_sym), (False, []))
            self.assertEqual(mho._find_verified_hub_snapshot(hub_sym, "google/gemma-4-31B-it"), (None, []))

            # Symlinked snapshots dir also rejected
            hub_sym2 = tmp_p / "hub_sym_snaps"
            repo_sym2 = hub_sym2 / "models--google--gemma-4-31B-it"
            repo_sym2.mkdir(parents=True)
            outside_snaps = tmp_p / "outside_snaps" / "rev_out"
            outside_snaps.mkdir(parents=True)
            (outside_snaps / "config.json").write_text('{"model_type":"gemma4"}\n', encoding="utf-8")
            (outside_snaps / "model.safetensors").write_bytes(b"OUTSIDE_SNAP")
            (repo_sym2 / "snapshots").symlink_to(tmp_p / "outside_snaps")
            self.assertEqual(mho._find_verified_hub_snapshot(hub_sym2, "google/gemma-4-31B-it"), (None, []))

            # 3. R7 P2-1 + P2-3: Modal watchdog rejects non-finite intervals & fails closed on failed post-exit probe!
            class _QuickExitProc:
                def __init__(self) -> None:
                    self.pid = 0

                def poll(self) -> int:
                    return 0

                def terminate(self) -> None:
                    pass

                def kill(self) -> None:
                    pass

                def wait(self, timeout: float | None = None) -> int:
                    return 0

            class _AlwaysFailCreditClient:
                def __init__(self) -> None:
                    self.calls = 0

                def credit_summary(self, *, budget_usd: float = 500.0, period: int = 30) -> tuple[int, dict, float]:
                    self.calls += 1
                    raise RuntimeError(f"http 429 on post-exit probe #{self.calls}")

            class _FlakyThenOkCreditClient:
                def __init__(self) -> None:
                    self.calls = 0

                def credit_summary(self, *, budget_usd: float = 500.0, period: int = 30) -> tuple[int, dict, float]:
                    self.calls += 1
                    if self.calls == 1:
                        raise RuntimeError("transient post-exit 429")
                    return 200, {"spent_micros": 2_500_000}, 1.0

            log_p = tmp_p / "train.log"
            for bad_iv in (float("inf"), float("nan"), 0.0, -1.0, True):
                with self.assertRaises(OrthTriadError, msg=f"bad credit_poll_interval_s={bad_iv!r}") as e_iv:
                    mho._run_watched_rlvr_subprocess(
                        rlvr_argv=["true"],
                        sub_env={},
                        train_log_path=log_p,
                        t_stage_start=0.0,
                        rem_timeout_s=60,
                        modal_cap_q=Fraction(10, 1),
                        halo_cap_q=Fraction(10, 1),
                        initial_spent_micros=0,
                        pool_micros=500_000_000,
                        client=_FlakyThenOkCreditClient(),
                        popen_factory=lambda *a, **k: _QuickExitProc(),
                        clock_mono_fn=lambda: 1.0,
                        sleep_fn=lambda _: None,
                        credit_poll_interval_s=bad_iv,  # type: ignore[arg-type]
                    )
                self.assertEqual(e_iv.exception.code, "ERR_INVALID_WATCHDOG_CONFIG")

            # Persistent post-exit credit probe error MUST fail closed (NEVER return rc=0 with stale 0 spend!)
            c_dead = _AlwaysFailCreditClient()
            with self.assertRaises(OrthTriadError) as e_post:
                mho._run_watched_rlvr_subprocess(
                    rlvr_argv=["true"],
                    sub_env={},
                    train_log_path=log_p,
                    t_stage_start=0.0,
                    rem_timeout_s=60,
                    modal_cap_q=Fraction(10, 1),
                    halo_cap_q=Fraction(10, 1),
                    initial_spent_micros=0,
                    pool_micros=500_000_000,
                    client=c_dead,
                    popen_factory=lambda *a, **k: _QuickExitProc(),
                    clock_mono_fn=lambda: 1.0,
                    sleep_fn=lambda _: None,
                    credit_poll_interval_s=30.0,
                    max_consecutive_credit_errors=3,
                )
            self.assertEqual(e_post.exception.code, "ERR_HALO_CREDIT_PROBE_FAILED")
            self.assertEqual(c_dead.calls, 3)

            # Single transient post-exit blip retries cleanly and reports accurate delta_spent_micros!
            c_rec = _FlakyThenOkCreditClient()
            rc_ok, wd_ok = mho._run_watched_rlvr_subprocess(
                rlvr_argv=["true"],
                sub_env={},
                train_log_path=log_p,
                t_stage_start=0.0,
                rem_timeout_s=60,
                modal_cap_q=Fraction(10, 1),
                halo_cap_q=Fraction(10, 1),
                initial_spent_micros=1_000_000,
                pool_micros=500_000_000,
                client=c_rec,
                popen_factory=lambda *a, **k: _QuickExitProc(),
                clock_mono_fn=lambda: 1.0,
                sleep_fn=lambda _: None,
                credit_poll_interval_s=30.0,
                max_consecutive_credit_errors=3,
            )
            self.assertEqual(rc_ok, 0)
            self.assertEqual(c_rec.calls, 2)
            self.assertEqual(wd_ok["delta_spent_micros"], 1_500_000)

            # 4. R7 P2-2: Named HF secret does not hardcode required_keys=["HF_TOKEN"]
            modal_src = (Path(__file__).resolve().parents[1] / "scripts" / "modal_halo_orthtriad_h200.py").read_text(encoding="utf-8")
            self.assertIn("_modal.Secret.from_name(hf_secret_name)", modal_src)
            self.assertNotIn('Secret.from_name(hf_secret_name, required_keys=["HF_TOKEN"])', modal_src)

            # 5. R7 P1-2 + P2-5: HaloClient rejects LLM| with 0 HTTP calls & _load_live_halo_client uses WHITECIRCLE_API_KEY in-memory!
            tools_dir = Path(__file__).resolve().parents[2] / "expedition" / "tools"
            if (tools_dir / "halo_client.py").is_file():
                if str(tools_dir) not in sys.path:
                    sys.path.insert(0, str(tools_dir))
                import halo_client as hc  # type: ignore[import-not-found]

                http_calls: list[str] = []
                orig_urlopen = urllib.request.urlopen

                def _block_http(req: object, *a: object, **k: object) -> object:
                    http_calls.append(str(getattr(req, "full_url", req)))
                    raise RuntimeError("HTTP call must never happen for LLM| key")

                urllib.request.urlopen = _block_http  # type: ignore[assignment]
                prev_wc = os.environ.get("WHITECIRCLE_API_KEY")
                prev_hkf = os.environ.get("HALO_KEY_FILE")
                try:
                    with self.assertRaises(ValueError) as e_llm:
                        hc.HaloClient(api_key="LLM|test", region="us")
                    self.assertEqual(str(e_llm.exception), "META_KEY_REJECTED_FOR_HALO_CLIENT")
                    self.assertEqual(http_calls, [])

                    # P2-5: _load_live_halo_client ignores HALO_KEY_FILE and uses WHITECIRCLE_API_KEY directly
                    bogus_kf = tmp_p / "bogus_halo_file.txt"
                    bogus_kf.write_text("wceu-wrong-file-key-9999\n", encoding="utf-8")
                    os.environ["HALO_KEY_FILE"] = str(bogus_kf)
                    os.environ["WHITECIRCLE_API_KEY"] = "wc-synthetic-modal-inmem-0007"
                    c_live = mho._load_live_halo_client(environment_id="test-env", max_events_per_sec=5.0)
                    self.assertEqual(c_live.key_source, "env:WHITECIRCLE_API_KEY")
                    self.assertIsNone(c_live.key_file_mode)
                    self.assertEqual(c_live._api_key, "wc-synthetic-modal-inmem-0007")

                    # Even if WHITECIRCLE_API_KEY is accidentally given LLM|..., _load_live_halo_client rejects fail-closed!
                    os.environ["WHITECIRCLE_API_KEY"] = "LLM|accidental-meta-key-0008"
                    with self.assertRaises(ValueError) as e_live_llm:
                        mho._load_live_halo_client(environment_id="test-env", max_events_per_sec=5.0)
                    self.assertEqual(str(e_live_llm.exception), "META_KEY_REJECTED_FOR_HALO_CLIENT")
                    self.assertEqual(http_calls, [])
                finally:
                    urllib.request.urlopen = orig_urlopen  # type: ignore[assignment]
                    if prev_wc is None:
                        os.environ.pop("WHITECIRCLE_API_KEY", None)
                    else:
                        os.environ["WHITECIRCLE_API_KEY"] = prev_wc
                    if prev_hkf is None:
                        os.environ.pop("HALO_KEY_FILE", None)
                    else:
                        os.environ["HALO_KEY_FILE"] = prev_hkf

    def test_r8_halo_v130_parser_renderer_shared_blobs_profile_and_p2_hardening(self) -> None:
        import io
        import json
        import math
        import os
        import tempfile
        import warnings
        from contextlib import redirect_stdout
        from pathlib import Path
        from types import SimpleNamespace

        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import modal_halo_orthtriad_h200 as mho  # noqa: E402

        halo_repo = Path(__file__).resolve().parents[2] / "halo-private"
        if halo_repo.is_dir() and str(halo_repo) not in sys.path:
            sys.path.insert(0, str(halo_repo))

        # 1. Blocker 1: REAL HaloArgumentParser(allow_extra_keys=False) across ALL 3 stages (smoke-1h, flagship1-8h, coentry2-3h)
        from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments  # type: ignore[import-not-found]
        from halo.configs.parallelism_arguments import ParallelismArguments  # type: ignore[import-not-found]
        from halo.configs.parser import HaloArgumentParser  # type: ignore[import-not-found]
        from halo.configs.script_arguments import ModelArguments  # type: ignore[import-not-found]
        from halo.data.pipeline.prompt_completion import render_prompt_completions  # type: ignore[import-not-found]

        with tempfile.TemporaryDirectory(prefix="orthtriad_r8_") as tmp:
            tmp_p = Path(tmp)
            for stage in ("smoke-1h", "flagship1-8h", "coentry2-3h"):
                spec = mho.STAGE_SPECS[stage]
                yaml_txt = mho.build_stage_rlvr_recipe_yaml(
                    stage=stage,
                    model_id=str(spec["model_id"]),
                    max_steps=int(spec["default_max_steps"]),
                    output_dir=str(tmp_p / f"out_{stage}"),
                )
                self.assertNotIn("eval_dataset:", yaml_txt)
                self.assertIn("test_size: 0.1", yaml_txt)
                yp = tmp_p / f"{stage}.yaml"
                yp.write_text(yaml_txt, encoding="utf-8")
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers\.training_args")
                    parser = HaloArgumentParser(
                        (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)
                    )
                    s_args, g_cfg, m_args, _ = parser.parse_yaml_file(str(yp), allow_extra_keys=False)
                    self.assertEqual(s_args.test_size, 0.1)
                    self.assertEqual(g_cfg.loss_type, "dapo")
                    self.assertTrue(bool(m_args.lora_target_modules))

                    # Also verify real CLI override argv path (`load_values` + `parse_dict(allow_extra_keys=False)`)
                    parser_cli = HaloArgumentParser(
                        (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)
                    )
                    vals = parser_cli.load_values(
                        [
                            str(yp),
                            "--max_steps=4",
                            f"--output_dir={tmp_p / f'cli_{stage}'}",
                            "--report_to=none",
                            "--bf16=false",
                        ]
                    )
                    _, g_cfg_cli, _, _ = parser_cli.parse_dict(vals, allow_extra_keys=False)
                    self.assertEqual(g_cfg_cli.max_steps, 4)

            # R5 Negative control: injecting eval_dataset: fails BOTH validate_recipe_model_keys AND real HaloArgumentParser!
            bad_yaml = mho.build_stage_rlvr_recipe_yaml(
                stage="smoke-1h",
                model_id="google/gemma-4-31B-it",
                max_steps=8,
                output_dir=str(tmp_p / "out_bad"),
            ) + "eval_dataset:\n- /wc_cache/corpus_stage3/offline_grpo_eval.jsonl\n"
            with self.assertRaises(OrthTriadError) as e_evkey:
                mho.validate_recipe_model_keys(bad_yaml, "google/gemma-4-31B-it")
            self.assertEqual(e_evkey.exception.code, "ERR_FORBIDDEN_HALO_YAML_KEY")
            bad_yp = tmp_p / "bad_eval.yaml"
            bad_yp.write_text(bad_yaml, encoding="utf-8")
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers\.training_args")
                bad_parser = HaloArgumentParser(
                    (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)
                )
                with self.assertRaises(ValueError):
                    bad_parser.parse_yaml_file(str(bad_yp), allow_extra_keys=False)

            # 2. Blocker 2: REAL render_prompt_completions across BOTH flagship1 AND coentry2 datasets (0 TypeError!)
            def _strict_chat_render(messages: list[dict[str, object]]) -> str:
                chunks: list[str] = []
                for msg in messages:
                    if not isinstance(msg, dict):
                        raise TypeError(f"expected dict message, got {type(msg).__name__}")
                    chunks.append(f"<|turn>{msg['role']}\n{msg['content']}<turn|>\n")
                return "".join(chunks)

            airlock = ZoneAirlockGate()
            # Flagship #1: convert teacher pack -> train/eval splits and validate + render
            pack_p = tmp_p / "teacher_offline_grpo_pack.jsonl"
            pack_rows = [
                json.dumps(
                    {
                        "task_id": f"flagship-{i}",
                        "prompt": f"Prove Nat.add_zero {i}",
                        "rollouts": [
                            {"completion": f"exact Nat.add_zero {i}", "reward": 1.0},
                            {"completion": "sorry", "reward": 0.0},
                        ],
                    }
                )
                for i in range(10)
            ]
            pack_p.write_text("\n".join(pack_rows) + "\n", encoding="utf-8")
            f1_tr, f1_ev = mho._convert_teacher_pack_to_offline_grpo_splits(pack_p, tmp_p / "f1_data", airlock=airlock)
            f1_tr_meta = mho.validate_offline_grpo_jsonl(f1_tr, airlock=airlock)
            f1_ev_meta = mho.validate_offline_grpo_jsonl(f1_ev, airlock=airlock)
            for sample_row in f1_tr_meta["sample_rows"] + f1_ev_meta["sample_rows"]:
                p_txt, c_txts = render_prompt_completions(
                    _strict_chat_render,
                    sample_row["prompt"],
                    [("completions", comp) for comp in sample_row["completions"]],
                )
                self.assertIn("<|turn>user", p_txt)
                self.assertEqual(len(c_txts), 2)
                self.assertTrue(all(ct.startswith("<|turn>assistant\n") for ct in c_txts))

            # Co-Entry #2: validate and render REAL wc-spec offline_grpo_{train,eval}.jsonl samples
            co2_tr = mho.SIBLING_COENTRY2_DIR / "offline_grpo_train.jsonl"
            co2_ev = mho.SIBLING_COENTRY2_DIR / "offline_grpo_eval.jsonl"
            self.assertTrue(co2_tr.is_file() and co2_ev.is_file())
            co2_tr_meta = mho.validate_offline_grpo_jsonl(co2_tr, airlock=airlock)
            co2_ev_meta = mho.validate_offline_grpo_jsonl(co2_ev, airlock=airlock)
            for sample_row in co2_tr_meta["sample_rows"][:4] + co2_ev_meta["sample_rows"][:4]:
                p_txt, c_txts = render_prompt_completions(
                    _strict_chat_render,
                    sample_row["prompt"],
                    [("completions", comp) for comp in sample_row["completions"]],
                )
                self.assertIn("<|turn>user", p_txt)
                self.assertEqual(len(c_txts), 4)
                self.assertTrue(all(ct.startswith("<|turn>assistant\n") for ct in c_txts))

            # R5 Negative control: flat list[str] completions rejected by validator AND crashes render_prompt_completions with TypeError
            legacy_row = {
                "prompt": [{"role": "user", "content": "Legacy test"}],
                "completions": ["plain string 1", "plain string 2"],
                "rewards": [1.0, 0.0],
            }
            legacy_p = tmp_p / "legacy_list_str.jsonl"
            legacy_p.write_text(json.dumps(legacy_row) + "\n", encoding="utf-8")
            with self.assertRaises(OrthTriadError) as e_leg_schema:
                mho.validate_offline_grpo_jsonl(legacy_p, airlock=airlock)
            self.assertEqual(e_leg_schema.exception.code, "ERR_DATASET_SCHEMA_INVALID")
            with self.assertRaises(TypeError):
                render_prompt_completions(
                    _strict_chat_render,
                    legacy_row["prompt"],
                    [("completions", comp) for comp in legacy_row["completions"]],  # type: ignore[arg-type]
                )

            # 3. Blocker 3 + R7 P2: Shared `<hub>/blobs/<2hex>/<sha256>` symlinks PASS + escape FAIL + direct snap_dir symlink FAIL
            hub = tmp_p / "loom_hf" / "hub"
            shared_dir = hub / "blobs" / "86"
            shared_dir.mkdir(parents=True)
            real_shard = shared_dir / ("a" * 64)
            real_shard.write_bytes(b"fake-safetensors-shard-bytes")
            repo_dir = hub / "models--google--gemma-4-31B-it"
            repo_blobs = repo_dir / "blobs"
            repo_blobs.mkdir(parents=True)
            cfg_blob = repo_blobs / ("b" * 40)
            cfg_blob.write_text('{"model_type":"gemma4"}', encoding="utf-8")
            idx_blob = repo_blobs / ("c" * 40)
            idx_blob.write_text(json.dumps({"weight_map": {"w": "model-00001-of-00002.safetensors"}}), encoding="utf-8")
            # Double-hop symlink exactly matching loom-hf-cache on ahraz-arifuddin!
            repo_shard_link = repo_blobs / ("d" * 64)
            repo_shard_link.symlink_to(Path("../..") / "blobs" / "86" / ("a" * 64))
            snap_dir = repo_dir / "snapshots" / "842da3794eaa0b77d5f08bae87a17459d91ff475"
            snap_dir.mkdir(parents=True)
            (snap_dir / "config.json").symlink_to(Path("../..") / "blobs" / ("b" * 40))
            (snap_dir / "model.safetensors.index.json").symlink_to(Path("../..") / "blobs" / ("c" * 40))
            (snap_dir / "model-00001-of-00002.safetensors").symlink_to(Path("../..") / "blobs" / ("d" * 64))

            ok_shared, files_shared = mho._is_complete_model_snapshot_dir(snap_dir)
            self.assertTrue(ok_shared)
            self.assertIn("model-00001-of-00002.safetensors", files_shared)

            # Multi-RO search resolves snapshot from second RO hub (loom-hf-cache) cleanly!
            empty_ro = tmp_p / "empty_ro" / "hub"
            empty_ro.mkdir(parents=True)
            rw_hub = tmp_p / "rw_vol" / "hf_home" / "hub"
            rw_hub.mkdir(parents=True)
            c_env = mho.build_container_env(opti_mount=str(tmp_p / "rw_vol"))
            res_path, res_env, res_meta = mho.resolve_model_weights_and_offline_env(
                model_id="google/gemma-4-31B-it",
                ro_weight_cache=[empty_ro, hub],
                rw_hub_cache=rw_hub,
                container_env=c_env,
                volumes={
                    "/wc_cache": "wc-spec-scale-cache:ro",
                    "/hf_cache": "loom-hf-cache:ro",
                    str(tmp_p / "rw_vol"): "wc-opti-cache:rw",
                },
                require_local_weights=True,
            )
            self.assertEqual(res_path, str(snap_dir))
            self.assertEqual(res_meta["resolution_mode"], "local_ro_snapshot")
            self.assertEqual(res_env["HF_HUB_OFFLINE"], "1")

            # R5 Negative control: symlink escape outside `<hub>/blobs` MUST FAIL CLOSED!
            outside_secret = tmp_p / "outside_escape.bin"
            outside_secret.write_bytes(b"escaped-outside-hub-blobs")
            repo_shard_link.unlink()
            repo_shard_link.symlink_to(outside_secret)
            ok_esc, files_esc = mho._is_complete_model_snapshot_dir(snap_dir)
            self.assertFalse(ok_esc)
            self.assertEqual(files_esc, [])

            # Restore valid shared symlink, then test R7 P2 direct symlinked snap_dir & symlinked snapshots parent FAIL!
            repo_shard_link.unlink()
            repo_shard_link.symlink_to(Path("../..") / "blobs" / "86" / ("a" * 64))
            sym_snap = tmp_p / "symlinked_snap_dir"
            sym_snap.symlink_to(snap_dir)
            self.assertEqual(mho._is_complete_model_snapshot_dir(sym_snap), (False, []))
            sym_snaps_parent = tmp_p / "symlinked_snapshots_parent"
            sym_snaps_parent.symlink_to(repo_dir / "snapshots")
            self.assertEqual(
                mho._is_complete_model_snapshot_dir(sym_snaps_parent / "842da3794eaa0b77d5f08bae87a17459d91ff475"),
                (False, []),
            )
            # Symlinked shared `<hub>/blobs` dir itself MUST FAIL CLOSED!
            hub2 = tmp_p / "bad_hub" / "hub"
            (hub2 / "models--google--gemma-4-31B-it" / "snapshots" / "rev1").mkdir(parents=True)
            (hub2 / "blobs").symlink_to(shared_dir.parent)
            s2 = hub2 / "models--google--gemma-4-31B-it" / "snapshots" / "rev1"
            (s2 / "config.json").write_text("{}", encoding="utf-8")
            (s2 / "model.safetensors").symlink_to(Path("../../..") / "blobs" / "86" / ("a" * 64))
            self.assertEqual(mho._is_complete_model_snapshot_dir(s2), (False, []))

            # 4. Blocker 4 + R9 P1-4: Modal profile guard enforces explicit ahraz-arifuddin and rejects mlabs/None/unset fail-closed
            self.assertEqual(mho.validate_modal_profile("ahraz-arifuddin"), "ahraz-arifuddin")
            self.assertEqual(
                mho.validate_modal_profile("ahraz-arifuddin", env_map={"MODAL_PROFILE": "ahraz-arifuddin"}, require_env=True),
                "ahraz-arifuddin",
            )
            with self.assertRaises(OrthTriadError) as e_none_prof:
                mho.validate_modal_profile(None, env_map={})
            self.assertEqual(e_none_prof.exception.code, "ERR_FORBIDDEN_MODAL_PROFILE")
            with self.assertRaises(OrthTriadError) as e_unset_env:
                mho.validate_modal_profile("ahraz-arifuddin", env_map={}, require_env=True)
            self.assertEqual(e_unset_env.exception.code, "ERR_FORBIDDEN_MODAL_PROFILE")
            for bad_prof in ("mlabs", "MLABS", "other-workspace", ""):
                if bad_prof == "":
                    # Empty CLI arg with mlabs or empty env var must fail closed
                    with self.assertRaises(OrthTriadError) as e_prof:
                        mho.validate_modal_profile(bad_prof, env_map={"MODAL_PROFILE": "mlabs"})
                    self.assertEqual(e_prof.exception.code, "ERR_FORBIDDEN_MODAL_PROFILE")
                    with self.assertRaises(OrthTriadError) as e_prof_empty:
                        mho.validate_modal_profile(bad_prof, env_map={})
                    self.assertEqual(e_prof_empty.exception.code, "ERR_FORBIDDEN_MODAL_PROFILE")
                else:
                    with self.assertRaises(OrthTriadError) as e_prof:
                        mho.validate_modal_profile(bad_prof)
                    self.assertEqual(e_prof.exception.code, "ERR_FORBIDDEN_MODAL_PROFILE")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc_mlabs = mho.main(["--dry-run", "--modal-profile", "mlabs"])
            self.assertEqual(rc_mlabs, 1)
            self.assertEqual(json.loads(buf.getvalue())["error_code"], "ERR_FORBIDDEN_MODAL_PROFILE")

            # 5. R7 P2: rem_timeout_s finite check + strict spent_micros type check + re-entrant PDF stream-count + verifier pass
            class _QuickProc:
                pid = None

                def poll(self) -> int:
                    return 0

                def terminate(self) -> None:
                    pass

                def kill(self) -> None:
                    pass

                def wait(self, timeout: float | None = None) -> int:
                    return 0

            class _BadSpentClient:
                def __init__(self, bad_val: object) -> None:
                    self.bad_val = bad_val

                def credit_summary(self, *, budget_usd: float = 500.0) -> tuple[int, dict[str, object], float]:
                    return 200, {"spent_micros": self.bad_val, "remaining_micros": 500_000_000}, 1.0

            log_p = tmp_p / "r8_wd.log"
            for bad_rt in (float("nan"), float("inf"), 0, -5, True, "60"):
                with self.assertRaises(OrthTriadError) as e_rt:
                    mho._run_watched_rlvr_subprocess(
                        rlvr_argv=["true"],
                        sub_env={},
                        train_log_path=log_p,
                        t_stage_start=0.0,
                        rem_timeout_s=bad_rt,  # type: ignore[arg-type]
                        modal_cap_q=Fraction(10, 1),
                        halo_cap_q=Fraction(10, 1),
                        initial_spent_micros=0,
                        pool_micros=500_000_000,
                        client=_BadSpentClient(0),
                        popen_factory=lambda *a, **k: _QuickProc(),
                        clock_mono_fn=lambda: 1.0,
                        sleep_fn=lambda _: None,
                    )
                self.assertEqual(e_rt.exception.code, "ERR_INVALID_WATCHDOG_CONFIG")

            for bad_sp in (True, False, "123", 1.5, -1, None):
                with self.assertRaises(OrthTriadError) as e_sp:
                    mho._run_watched_rlvr_subprocess(
                        rlvr_argv=["true"],
                        sub_env={},
                        train_log_path=log_p,
                        t_stage_start=0.0,
                        rem_timeout_s=60,
                        modal_cap_q=Fraction(10, 1),
                        halo_cap_q=Fraction(10, 1),
                        initial_spent_micros=0,
                        pool_micros=500_000_000,
                        client=_BadSpentClient(bad_sp),
                        popen_factory=lambda *a, **k: _QuickProc(),
                        clock_mono_fn=lambda: 1.0,
                        sleep_fn=lambda _: None,
                        max_consecutive_credit_errors=2,
                    )
                self.assertEqual(e_sp.exception.code, "ERR_HALO_CREDIT_PROBE_FAILED")

            # Strict spent_micros check in execute_live_h200_rlvr_stage pre-launch probe too!
            class _BoolProbeClient:
                def probe_readonly(self, *, budget_usd: float = 500.0) -> dict[str, object]:
                    return {
                        "auth_verified": True,
                        "models_and_h4": {"h4_audit": {"h4_zero_claude_pass": True}},
                        "credits": {"spent_micros": True, "remaining_micros": 500_000_000},
                        "operational_catches": {"default_condition_unlinked_policies": False},
                    }

            with self.assertRaises(OrthTriadError) as e_bool_probe:
                mho.execute_live_h200_rlvr_stage(
                    stage="smoke-1h",
                    policy_ids=mho.DEFAULT_POLICY_IDS,
                    halo_client=_BoolProbeClient(),
                    gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                    output_root=tmp_p / "out_bool_probe",
                    halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                )
            self.assertEqual(e_bool_probe.exception.code, "ERR_HALO_BUDGET_EXCEEDED")

            # Re-entrant PDF stream-count accounting (benign 12-stream UTF-8 PDF clears; 17-stream bomb still fails!)
            pdf_12_utf8 = (
                "%PDF-1.7\n% café ½² benign UTF-8 header\n"
                + "".join(f"{i} 0 obj << /Length 12 >>\nstream\nBT (ok {i}) Tj ET\nendstream\nendobj\n" for i in range(1, 13))
                + "%%EOF\n"
            ).encode("utf-8")
            rec_12 = airlock.inspect_bytes("benign_12_utf8.pdf", pdf_12_utf8, source_zone="Zone-B")
            self.assertTrue(rec_12.cleared)

            pdf_17_utf8 = (
                "%PDF-1.7\n% café ½² header\n"
                + "".join(f"{i} 0 obj << /Length 12 >>\nstream\nBT (ok {i}) Tj ET\nendstream\nendobj\n" for i in range(1, 18))
                + "%%EOF\n"
            ).encode("utf-8")
            with self.assertRaises(OrthTriadError) as e_bomb17:
                airlock.inspect_bytes("bomb_17_utf8.pdf", pdf_17_utf8, source_zone="Zone-B")
            self.assertEqual(e_bomb17.exception.code, "ERR_ZONE_B_PDF_STREAM_BOMB")

            # Lexer comment with '(' straddling stream keyword does not desync subsequent real stream detection
            pdf_comment_lparen_stream = (
                b"%PDF-1.7\n"
                b"% comment with ( unclosed paren before stream\n"
                b"1 0 obj << /Length 40 >>\n"
                b"stream\n"
                b"/JavaScript (alert)\n"
                b"endstream\nendobj\n%%EOF\n"
            )
            with self.assertRaises(OrthTriadError) as e_lex:
                airlock.inspect_bytes("comment_lparen_stream.pdf", pdf_comment_lparen_stream, source_zone="Zone-B")
            self.assertEqual(e_lex.exception.code, "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD")

            # Verifier `"pass"` in run_r5_negative_controls is derived from all_caught, not hardcoded True!
            ver_src = (
                Path(__file__).resolve().parents[1]
                / "experiments"
                / "dec05_orthtriad_qsi_runtime"
                / "verify_orthtriad_runtime.py"
            ).read_text(encoding="utf-8")
            r5_fn_src = ver_src.split("def run_r5_negative_controls", 1)[1].split("def run_all", 1)[0]
            self.assertIn('"pass": all_caught', r5_fn_src)
            self.assertNotIn('"pass": True', r5_fn_src)

    def test_r5_modal_image_env_mount_isolation_and_runtime_sub_env(self) -> None:
        """R5 regression: ZERO mount-point prefixes in image `.env(_IMAGE_ENV)`; runtime `sub_env` sets `/opti_vol/*` after mount."""
        import ast
        import json
        import os
        import tempfile
        from types import SimpleNamespace

        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import modal_halo_orthtriad_h200 as mho  # noqa: E402

        forbidden_prefixes = ("/opti_vol", "/wc_cache", "/hf_cache", "/corpus_stage3")
        for pfx in forbidden_prefixes:
            self.assertIn(pfx, mho.IMAGE_MOUNT_FORBIDDEN_PREFIXES)

        # 1. Image-build `_IMAGE_ENV` & `build_image_env()` MUST contain TMPDIR=/tmp and ZERO mount-point prefixes!
        for img_env in (
            mho._IMAGE_ENV,
            mho.build_image_env(include_pythonpath=True),
            mho.build_image_env(include_pythonpath=False),
        ):
            self.assertEqual(img_env.get("TMPDIR"), "/tmp")
            mho.assert_no_mount_paths_in_image_env(img_env, forbidden_prefixes)
            for k, v in img_env.items():
                for pfx in forbidden_prefixes:
                    self.assertNotIn(pfx, str(k), f"forbidden mount prefix {pfx} in image env key {k!r}")
                    self.assertNotIn(pfx, str(v), f"forbidden mount prefix {pfx} in image env {k}={v!r}")
            for rt_only_key in (
                "HF_HOME",
                "HF_HUB_CACHE",
                "HF_DATASETS_CACHE",
                "UV_CACHE_DIR",
                "TRITON_CACHE_DIR",
                "TORCH_HOME",
                "TORCHINDUCTOR_CACHE_DIR",
                "CUDA_CACHE_PATH",
                "HALO_READONLY_WEIGHT_CACHE",
            ):
                self.assertNotIn(rt_only_key, img_env)

        # 2. Fail-closed R5 negative controls: `assert_no_mount_paths_in_image_env` rejects EVERY mount prefix & traversal!
        for bad_env in (
            {"TMPDIR": "/opti_vol/tmp"},
            {"HF_HOME": "/opti_vol/hf_home"},
            {"UV_CACHE_DIR": "/opti_vol"},
            {"HF_HUB_CACHE": "/hf_cache/hf/hub"},
            {"CORPUS_DIR": "/corpus_stage3/offline_grpo_train.jsonl"},
            {"HALO_READONLY_WEIGHT_CACHE": "/wc_cache/hf/hub:/hf_cache/hf/hub"},
            {"TMPDIR": "/tmp/../opti_vol/tmp"},
            {"TMPDIR": "//opti_vol/tmp"},
            {"EXTRA_FLAGS": "--cache-dir=/hf_cache/models"},
            mho.build_container_env(include_pythonpath=True),
        ):
            with self.assertRaises(OrthTriadError) as e_img:
                mho.assert_no_mount_paths_in_image_env(bad_env, forbidden_prefixes)
            self.assertEqual(e_img.exception.code, "ERR_IMAGE_ENV_MOUNT_PATH")

        # 3. All 3 stage specs (`smoke-1h`, `coentry2-3h`, `flagship1-8h`) & AST of `modal_halo_orthtriad_h200.py`
        prev_qsi = os.environ.get("HALO_OPT_ORTHTRIAD_QSI")
        try:
            os.environ["HALO_OPT_ORTHTRIAD_QSI"] = "1"
            for stg in ("smoke-1h", "coentry2-3h", "flagship1-8h"):
                spec = mho.build_live_execution_spec(stage=stg, policy_ids=mho.DEFAULT_POLICY_IDS)
                self.assertEqual(spec["image_env"], mho._IMAGE_ENV)
                self.assertEqual(spec["image_env"]["TMPDIR"], "/tmp")
                self.assertEqual(spec["image_env"]["TEMP"], "/tmp")
                self.assertEqual(spec["image_env"]["TMP"], "/tmp")
                self.assertEqual(spec["image_env"]["HALO_DATASET_NUM_PROC"], "1")
                mho.assert_no_mount_paths_in_image_env(spec["image_env"], (*forbidden_prefixes, *spec["volumes"].keys()))
                self.assertEqual(spec["env"]["TMPDIR"], "/tmp")
                self.assertEqual(spec["env"]["TEMP"], "/tmp")
                self.assertEqual(spec["env"]["TMP"], "/tmp")
                self.assertEqual(spec["env"]["HALO_DATASET_NUM_PROC"], "1")
                mho.assert_local_posix_temp_env(
                    spec["env"],
                    (*forbidden_prefixes, *spec["volumes"].keys()),
                    probe_af_unix=True,
                )
                for wk in (
                    "HF_HOME",
                    "HF_HUB_CACHE",
                    "HF_DATASETS_CACHE",
                    "UV_CACHE_DIR",
                    "TRITON_CACHE_DIR",
                    "TORCH_HOME",
                    "TORCHINDUCTOR_CACHE_DIR",
                    "CUDA_CACHE_PATH",
                ):
                    self.assertTrue(
                        Path(spec["env"][wk]).is_relative_to(Path(mho.MODAL_OPTI_MOUNT)),
                        f"{stg}: runtime env {wk}={spec['env'][wk]!r} must target RW {mho.MODAL_OPTI_MOUNT}",
                    )
                for lm in spec["local_mounts"]:
                    mho.assert_no_mount_paths_in_image_env({"LOCAL_MOUNT": lm}, (*forbidden_prefixes, *spec["volumes"].keys()))

            modal_path = scripts_dir / "modal_halo_orthtriad_h200.py"
            modal_src = modal_path.read_text(encoding="utf-8")
            modal_tree = ast.parse(modal_src, filename=str(modal_path))
            # ZERO `pip_install` calls in image build; explicit cleanup removes all 4 mount paths.
            for node in ast.walk(modal_tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotEqual(node.func.attr, "pip_install")
                    if node.func.attr in ("add_local_dir", "add_local_file"):
                        for kw in node.keywords:
                            if kw.arg == "remote_path" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                                mho.assert_no_mount_paths_in_image_env({"REMOTE_PATH": kw.value.value}, forbidden_prefixes)
            self.assertIn(".env(_IMAGE_ENV)", modal_src)
            self.assertIn(".run_commands(IMAGE_MOUNT_CLEANUP_CMD)", modal_src)
            self.assertNotIn("_IMAGE_ENV = build_container_env(", modal_src)
            for pfx in forbidden_prefixes:
                self.assertIn(pfx, mho.IMAGE_MOUNT_CLEANUP_CMD)
            for fn_name in (
                "run_orthtriad_h200_smoke_1h",
                "run_orthtriad_h200_coentry2_3h",
                "run_orthtriad_h200_flagship1_8h",
            ):
                fn_nodes = [
                    n
                    for n in ast.walk(modal_tree)
                    if isinstance(n, ast.FunctionDef) and n.name == fn_name
                ]
                self.assertEqual(len(fn_nodes), 1, f"expected single definition of {fn_name}")
                dec_kw: dict[str, ast.AST] = {}
                for dec in fn_nodes[0].decorator_list:
                    if isinstance(dec, ast.Call):
                        for kw in dec.keywords:
                            if kw.arg is not None:
                                dec_kw[kw.arg] = kw.value
                self.assertIsInstance(dec_kw.get("image"), ast.Name)
                self.assertEqual(dec_kw["image"].id, "orthtriad_h200_image")  # type: ignore[attr-defined]
                self.assertIsInstance(dec_kw.get("volumes"), ast.Name)
                self.assertEqual(dec_kw["volumes"].id, "_MODAL_VOLUMES")  # type: ignore[attr-defined]

            # 4. End-to-end runtime `execute_live_h200_rlvr_stage` starting from exact `_IMAGE_ENV` (`TMPDIR=/tmp`):
            #    verifies runtime `mkdir -p` + `sub_env` inject ALL `/opti_vol/*` vars ONLY after volume mount!
            with tempfile.TemporaryDirectory() as td:
                tmp_p = Path(td)
                rw_vol = tmp_p / "opti_vol"
                ro_hit = tmp_p / "ro_hub"
                snap_dir = ro_hit / "models--google--gemma-4-31B-it" / "snapshots" / "rev_r5_volenv"
                snap_dir.mkdir(parents=True, exist_ok=True)
                (snap_dir / "config.json").write_text('{"model_type":"gemma4"}\n', encoding="utf-8")
                (snap_dir / "model-00001-of-00001.safetensors").write_bytes(b"ST_R5")
                (snap_dir / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"model.layers.0.weight": "model-00001-of-00001.safetensors"}}),
                    encoding="utf-8",
                )
                rows = [
                    json.dumps(
                        {
                            "prompt": [{"role": "user", "content": f"Evaluate runtime mount isolation {i}."}],
                            "completions": [
                                [{"role": "assistant", "content": f"Runtime sub_env routes caches safely {i}."}],
                                [{"role": "assistant", "content": f"Alt completion {i}."}],
                            ],
                            "rewards": [1.0, 0.0],
                        }
                    )
                    for i in range(6)
                ]
                tr_p = tmp_p / "train.jsonl"
                ev_p = tmp_p / "eval.jsonl"
                tr_p.write_text("\n".join(rows) + "\n", encoding="utf-8")
                ev_p.write_text("\n".join(rows[:4]) + "\n", encoding="utf-8")

                class _OkClient:
                    def probe_readonly(self, *, budget_usd: float = 500.0) -> dict[str, object]:
                        return {
                            "auth_verified": True,
                            "models_and_h4": {"h4_audit": {"h4_zero_claude_pass": True}},
                            "credits": {"spent_micros": 0, "remaining_micros": 500_000_000},
                            "operational_catches": {"default_condition_unlinked_policies": False},
                        }

                    def credit_summary(self, *, budget_usd: float = 500.0, period: int = 30) -> tuple[int, dict[str, object], float]:
                        return 200, {"spent_micros": 0, "remaining_micros": 500_000_000}, 1.0

                    def check_event(self, event: dict[str, object], **kwargs: object) -> tuple[int, dict[str, object], float, None]:
                        return 200, {"event": {"status": "completed"}}, 1.0, None

                captured_sub_env: dict[str, str] = {}
                captured_dirs_exist: dict[str, bool] = {}

                def _capture_runner(cmd: list[str], **kwargs: object) -> SimpleNamespace:
                    se = dict(kwargs["env"])  # type: ignore[arg-type]
                    captured_sub_env.update(se)
                    for ck in (
                        "HF_HOME",
                        "HF_HUB_CACHE",
                        "HF_DATASETS_CACHE",
                        "UV_CACHE_DIR",
                        "TRITON_CACHE_DIR",
                        "TORCH_HOME",
                        "TORCHINDUCTOR_CACHE_DIR",
                        "CUDA_CACHE_PATH",
                        "TMPDIR",
                    ):
                        captured_dirs_exist[ck] = Path(se[ck]).is_dir()
                    return SimpleNamespace(returncode=0)

                image_env_snapshot = dict(mho._IMAGE_ENV)
                rec = mho.execute_live_h200_rlvr_stage(
                    stage="smoke-1h",
                    policy_ids=mho.DEFAULT_POLICY_IDS,
                    output_root=rw_vol,
                    dataset_path=tr_p,
                    eval_dataset_path=ev_p,
                    ro_weight_cache=ro_hit,
                    env_override=image_env_snapshot,
                    halo_client=_OkClient(),
                    subprocess_runner=_capture_runner,
                    which_fn=lambda _: "/opt/halo/bin/halo",
                    gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                    clock_mono_fn=lambda: 100.0,
                    halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                )
                self.assertEqual(rec["status"], "COMPLETED_LIVE_RLVR")
                self.assertTrue(rec["overall_pass"])
                # Image env remained clean (`TMPDIR=/tmp`, zero `/opti_vol`); runtime `sub_env` keeps
                # POSIX temp/socket env on `/tmp` while routing persistent caches to RW `/opti_vol/*`!
                self.assertEqual(mho._IMAGE_ENV, image_env_snapshot)
                self.assertEqual(mho._IMAGE_ENV["TMPDIR"], "/tmp")
                self.assertEqual(captured_sub_env["TMPDIR"], "/tmp")
                self.assertEqual(captured_sub_env["TEMP"], "/tmp")
                self.assertEqual(captured_sub_env["TMP"], "/tmp")
                self.assertEqual(captured_sub_env["HALO_DATASET_NUM_PROC"], "1")
                self.assertEqual(captured_sub_env["HF_HOME"], str(rw_vol / "hf_home"))
                self.assertEqual(captured_sub_env["HF_HUB_CACHE"], str(rw_vol / "hf_home" / "hub"))
                self.assertEqual(captured_sub_env["HF_DATASETS_CACHE"], str(rw_vol / "hf_datasets"))
                self.assertEqual(captured_sub_env["UV_CACHE_DIR"], str(rw_vol / "uv"))
                self.assertEqual(captured_sub_env["TRITON_CACHE_DIR"], str(rw_vol / "triton"))
                self.assertEqual(captured_sub_env["TORCH_HOME"], str(rw_vol / "torch_home"))
                self.assertEqual(captured_sub_env["TORCHINDUCTOR_CACHE_DIR"], str(rw_vol / "torchinductor"))
                self.assertEqual(captured_sub_env["CUDA_CACHE_PATH"], str(rw_vol / "cuda_cache"))
                self.assertEqual(captured_sub_env["HALO_READONLY_WEIGHT_CACHE"], "/wc_cache/hf/hub:/hf_cache/hf/hub")
                self.assertEqual(captured_sub_env["PYTHONPATH"], mho._IMAGE_ENV["PYTHONPATH"])
                self.assertTrue(all(captured_dirs_exist.values()), f"runtime mkdir -p missed dirs: {captured_dirs_exist}")
        finally:
            if prev_qsi is None:
                os.environ.pop("HALO_OPT_ORTHTRIAD_QSI", None)
            else:
                os.environ["HALO_OPT_ORTHTRIAD_QSI"] = prev_qsi

    def test_r5_halo_output_dir_separated_from_run_meta_and_empty_prelaunch(self) -> None:
        """R5 regression: `run_meta_dir` (`recipe.yaml`, `train.log`, `run_receipt.json`, pack splits) is strictly
        disjoint from guaranteed-empty `halo_output_dir` right before `halo launch`, passing HALO `run_setup.py:77`."""
        import json
        import os
        import tempfile
        from types import SimpleNamespace
        import warnings

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import modal_halo_orthtriad_h200 as mho  # noqa: E402

        halo_repo = Path(__file__).resolve().parents[2] / "halo-private"
        real_validate_output_dir = None
        if halo_repo.is_dir():
            run_setup_file = halo_repo / "halo" / "entrypoints" / "run_setup.py"
            self.assertTrue(run_setup_file.is_file())
            run_setup_src = run_setup_file.read_text(encoding="utf-8")
            self.assertIn("def _validate_output_dir(output_dir: str)", run_setup_src)
            self.assertIn("RUN_LOG_DIR_NAME", run_setup_src)
            self.assertIn("RUN_PLAN_FILE", run_setup_src)
            if str(halo_repo) not in sys.path:
                sys.path.insert(0, str(halo_repo))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    from halo.entrypoints.run_setup import _validate_output_dir as _halo_validate_output_dir  # type: ignore[import-not-found]
                real_validate_output_dir = _halo_validate_output_dir
            except ModuleNotFoundError:
                # Sibling halo-private requires optional `httpx` not installed in CPU-only stdlib/aletheia venv;
                # enforce the verbatim `halo/entrypoints/run_setup.py:40-67` `_validate_output_dir` invariant below.
                real_validate_output_dir = None

        def _validate_halo_run_setup_invariant(output_dir: str) -> None:
            if real_validate_output_dir is not None:
                real_validate_output_dir(output_dir)
                return
            if os.path.exists(output_dir):
                entries = os.listdir(output_dir)
                contents = [
                    item
                    for item in entries
                    if item not in ("log", "_halo_run_plan.json")
                    and not item.startswith((".halo_fs_probe_", "_reference_cache"))
                ]
                if contents:
                    raise ValueError(
                        f"Output directory '{output_dir}' already exists and is not empty. "
                        f"Found {len(contents)} items: {contents[:5]}."
                    )

        prev_qsi = os.environ.get("HALO_OPT_ORTHTRIAD_QSI")
        try:
            os.environ["HALO_OPT_ORTHTRIAD_QSI"] = "1"

            # 1. Unique live run_id generation + fail-closed validation (zero path separators / '%' strftime directives)
            rid_a = mho.generate_live_run_id()
            rid_b = mho.generate_live_run_id()
            self.assertNotEqual(rid_a, rid_b)
            self.assertEqual(mho.validate_run_id(rid_a), rid_a)
            self.assertEqual(mho.validate_run_id(rid_b), rid_b)
            for bad_rid in ("", "../escape", "a/b", "run_%Y%m%d", ".hidden", "has space"):
                with self.assertRaises(OrthTriadError) as e_rid:
                    mho.validate_run_id(bad_rid)
                self.assertEqual(e_rid.exception.code, "ERR_INVALID_RUN_ID")

            # 2. Spec & deterministic dry-run isolation across ALL 3 stages (`smoke-1h`, `coentry2-3h`, `flagship1-8h`)
            for stg in ("smoke-1h", "coentry2-3h", "flagship1-8h"):
                spec = mho.build_live_execution_spec(stage=stg, policy_ids=mho.DEFAULT_POLICY_IDS)
                self.assertEqual(spec["run_id"], mho.DEFAULT_DRYRUN_RUN_ID)
                meta_p = Path(spec["run_meta_dir"])
                out_p = Path(spec["halo_output_dir"])
                self.assertEqual(meta_p.name, f"{stg}_meta_{mho.DEFAULT_DRYRUN_RUN_ID}")
                self.assertEqual(out_p.name, f"{stg}_out_{mho.DEFAULT_DRYRUN_RUN_ID}")
                self.assertNotEqual(meta_p, out_p)
                self.assertFalse(meta_p.is_relative_to(out_p))
                self.assertFalse(out_p.is_relative_to(meta_p))
                for mp_key in ("recipe_remote_path", "train_log_path", "run_receipt_path"):
                    mp = Path(spec[mp_key])
                    self.assertTrue(mp.is_relative_to(meta_p))
                    self.assertFalse(mp.is_relative_to(out_p))
                self.assertIn(f"--output_dir={out_p}", spec["rlvr_command"])
                self.assertIn(spec["recipe_remote_path"], spec["rlvr_command"])

                dr1 = mho.run_orthtriad_modal_dryrun(stage=stg)
                dr2 = mho.run_orthtriad_modal_dryrun(stage=stg)
                self.assertTrue(dr1["halo_output_dir_isolated_from_meta"])
                self.assertEqual(dr1["payload_sha256"], dr2["payload_sha256"])

            # 3. Direct R5 negative controls on `assert_halo_output_dir_ready`
            with tempfile.TemporaryDirectory(prefix="orthtriad_r5_outdir_") as td:
                tmp_p = Path(td)
                meta_d = tmp_p / "meta"
                out_d = tmp_p / "out"
                meta_d.mkdir(parents=True, exist_ok=True)

                # Equal / parent / child / traversal
                for bad_m, bad_o in (
                    (meta_d, meta_d),
                    (meta_d, meta_d / "child_out"),
                    (out_d / "child_meta", out_d),
                    (meta_d, meta_d / "sub" / ".."),
                ):
                    with self.assertRaises(OrthTriadError) as e_disj:
                        mho.assert_halo_output_dir_ready(bad_m, bad_o, check_filesystem=False)
                    self.assertEqual(e_disj.exception.code, "ERR_HALO_OUTDIR_NOT_DISJOINT")

                # Misplaced metadata path inside halo_output_dir
                with self.assertRaises(OrthTriadError) as e_meta:
                    mho.assert_halo_output_dir_ready(
                        meta_d,
                        out_d,
                        metadata_paths=(out_d / "train.log",),
                        check_filesystem=False,
                    )
                self.assertEqual(e_meta.exception.code, "ERR_HALO_META_PATH_MISPLACED")

                # '%' strftime directive rejected (HALO script.py:103 expands strftime)
                with self.assertRaises(OrthTriadError) as e_pct:
                    mho.assert_halo_output_dir_ready(meta_d, tmp_p / "out_%Y%m%d", check_filesystem=False)
                self.assertEqual(e_pct.exception.code, "ERR_HALO_OUTDIR_INVALID")

                # Symlink (dangling or live) rejected
                sym_out = tmp_p / "sym_out"
                sym_out.symlink_to(tmp_p / "dangling_target")
                with self.assertRaises(OrthTriadError) as e_sym:
                    mho.assert_halo_output_dir_ready(meta_d, sym_out, check_filesystem=True)
                self.assertEqual(e_sym.exception.code, "ERR_HALO_OUTDIR_SYMLINK")

                # Regular file rejected
                file_out = tmp_p / "file_out"
                file_out.write_text("not a dir\n", encoding="utf-8")
                with self.assertRaises(OrthTriadError) as e_file:
                    mho.assert_halo_output_dir_ready(meta_d, file_out, check_filesystem=True)
                self.assertEqual(e_file.exception.code, "ERR_HALO_OUTDIR_NOT_DIR")

                # Non-empty output_dir (exact v3 failure items!) rejected fail-closed
                nonempty_out = tmp_p / "nonempty_out"
                nonempty_out.mkdir(parents=True, exist_ok=True)
                (nonempty_out / "orthtriad_smoke-1h_recipe.yaml").write_text("k: v\n", encoding="utf-8")
                (nonempty_out / "train.log").write_text("log\n", encoding="utf-8")
                with self.assertRaises(OrthTriadError) as e_ne:
                    mho.assert_halo_output_dir_ready(meta_d, nonempty_out, check_filesystem=True)
                self.assertEqual(e_ne.exception.code, "ERR_HALO_OUTDIR_NOT_EMPTY")

                # 4. End-to-end `execute_live_h200_rlvr_stage` via real `popen_factory` watchdog path + pack materialization:
                #    Verify right before `subprocess.Popen` that:
                #    - `halo_output_dir` is strictly distinct from `run_meta_dir` (not equal, not parent/child)
                #    - `recipe.yaml`, `train.log`, and materialized `data/*.jsonl` live strictly in `run_meta_dir`
                #    - `halo_output_dir` contains ZERO files (and passes HALO `run_setup.py:_validate_output_dir`!)
                #    - Post-run `collect_halo_output_artifacts` reads checkpoints strictly from `halo_output_dir`.
                rw_vol = tmp_p / "opti_vol"
                # Seed legacy v3 stale directory `/opti_vol/orthtriad_runs/smoke-1h/{recipe,train.log}` to prove immunity!
                legacy_dir = rw_vol / "orthtriad_runs" / "smoke-1h"
                legacy_dir.mkdir(parents=True, exist_ok=True)
                (legacy_dir / "orthtriad_smoke-1h_recipe.yaml").write_text("stale: true\n", encoding="utf-8")
                (legacy_dir / "train.log").write_text("stale v3 failure\n", encoding="utf-8")

                ro_hit = tmp_p / "ro_hub"
                snap_dir = ro_hit / "models--google--gemma-4-31B-it" / "snapshots" / "rev_r5_outdir"
                snap_dir.mkdir(parents=True, exist_ok=True)
                (snap_dir / "config.json").write_text('{"model_type":"gemma4"}\n', encoding="utf-8")
                (snap_dir / "model-00001-of-00001.safetensors").write_bytes(b"ST_R5_OUTDIR")
                (snap_dir / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"model.layers.0.weight": "model-00001-of-00001.safetensors"}}),
                    encoding="utf-8",
                )
                pack_path = tmp_p / "teacher_offline_grpo_pack.jsonl"
                pack_rows = [
                    json.dumps(
                        {
                            "task_id": f"R5_outdir_task_{i}",
                            "server_free": True,
                            "reference_mode": "ADAPTERS_OFF",
                            "prompt": f"Verify clean output_dir separation {i}",
                            "rollouts": [
                                {"completion": f"disjoint_meta_and_out_{i}", "reward": 1.0},
                                {"completion": f"fallback_{i}", "reward": 0.0},
                            ],
                        }
                    )
                    for i in range(10)
                ]
                pack_path.write_text("\n".join(pack_rows) + "\n", encoding="utf-8")

                class _OkClient:
                    def probe_readonly(self, *, budget_usd: float = 500.0) -> dict[str, object]:
                        return {
                            "auth_verified": True,
                            "models_and_h4": {"h4_audit": {"h4_zero_claude_pass": True}},
                            "credits": {"spent_micros": 0, "remaining_micros": 500_000_000},
                            "operational_catches": {"default_condition_unlinked_policies": False},
                        }

                    def credit_summary(self, *, budget_usd: float = 500.0, period: int = 30) -> tuple[int, dict[str, object], float]:
                        return 200, {"spent_micros": 0, "remaining_micros": 500_000_000}, 1.0

                    def check_event(self, event: dict[str, object], **kwargs: object) -> tuple[int, dict[str, object], float, None]:
                        return 200, {"event": {"status": "completed"}}, 1.0, None

                prelaunch_checks: list[dict[str, object]] = []

                class _MockHaloPopen:
                    def __init__(self, argv: list[str], **kwargs: object) -> None:
                        self.pid = 424242
                        self._argv = list(argv)
                        recipe_arg = Path(argv[3])
                        out_flags = [a for a in argv if a.startswith("--output_dir=")]
                        assert_len_ok = len(out_flags) == 1
                        out_arg = Path(out_flags[0].split("=", 1)[1]) if assert_len_ok else Path("")
                        meta_arg = recipe_arg.parent

                        # Right at subprocess.Popen invocation:
                        # 1. `recipe.yaml`, `train.log`, and materialized `data/` MUST live strictly in `run_meta_dir`.
                        recipe_exists = recipe_arg.is_file()
                        train_log_exists = (meta_arg / "train.log").is_file()
                        mat_train_exists = (meta_arg / "data" / "offline_grpo_train.jsonl").is_file()
                        recipe_text = recipe_arg.read_text(encoding="utf-8")
                        yaml_matches_cli = f"output_dir: {out_arg}\n" in recipe_text

                        # 2. `halo_output_dir` MUST be strictly distinct (not equal, not parent/child) & ZERO files!
                        m_res = meta_arg.resolve(strict=False)
                        o_res = out_arg.resolve(strict=False)
                        strictly_disjoint = (
                            m_res != o_res
                            and not m_res.is_relative_to(o_res)
                            and not o_res.is_relative_to(m_res)
                        )
                        out_empty_before_halo = (not out_arg.exists()) or (not any(out_arg.iterdir()))

                        # 3. Verify HALO `run_setup.py:40-77` empty-dir invariant passes on `halo_output_dir`
                        #    BOTH before AND after HALO's `install_log_tee` creates `<output_dir>/log/run.log`,
                        #    while raising `ValueError` on `run_meta_dir` (exact v3 failure mode)!
                        _validate_halo_run_setup_invariant(str(out_arg))
                        halo_pre_ok = True
                        (out_arg / "log").mkdir(parents=True, exist_ok=True)
                        (out_arg / "log" / "run.log").write_text("HALO run_setup.py ok\n", encoding="utf-8")
                        _validate_halo_run_setup_invariant(str(out_arg))
                        halo_post_tee_ok = True
                        halo_meta_rejected = False
                        try:
                            _validate_halo_run_setup_invariant(str(meta_arg))
                        except ValueError:
                            halo_meta_rejected = True

                        # Simulate HALO writing checkpoints strictly inside `halo_output_dir`
                        # plus plant a decoy checkpoint in `run_meta_dir` to verify checkpoint reader isolation!
                        (out_arg / "checkpoint-4").mkdir(parents=True, exist_ok=True)
                        (out_arg / "checkpoint-8").mkdir(parents=True, exist_ok=True)
                        (meta_arg / "checkpoint-999").mkdir(parents=True, exist_ok=True)

                        stdout_fh = kwargs.get("stdout")
                        if stdout_fh is not None and hasattr(stdout_fh, "write"):
                            stdout_fh.write(b"HALO Offline GRPO step 8 complete\n")  # type: ignore[union-attr]
                            stdout_fh.flush()  # type: ignore[union-attr]

                        prelaunch_checks.append(
                            {
                                "assert_len_ok": assert_len_ok,
                                "recipe_exists": recipe_exists,
                                "train_log_exists": train_log_exists,
                                "mat_train_exists": mat_train_exists,
                                "yaml_matches_cli": yaml_matches_cli,
                                "strictly_disjoint": strictly_disjoint,
                                "out_empty_before_halo": out_empty_before_halo,
                                "halo_pre_ok": halo_pre_ok,
                                "halo_post_tee_ok": halo_post_tee_ok,
                                "halo_meta_rejected": halo_meta_rejected,
                                "meta_dir": str(meta_arg),
                                "out_dir": str(out_arg),
                            }
                        )

                    def poll(self) -> int:
                        return 0

                # Run TWO sequential live runs on `smoke-1h` against the SAME `rw_vol` (no explicit run_id)
                rec1 = mho.execute_live_h200_rlvr_stage(
                    stage="smoke-1h",
                    policy_ids=mho.DEFAULT_POLICY_IDS,
                    output_root=rw_vol,
                    dataset_path=tmp_p / "missing_train.jsonl",
                    eval_dataset_path=tmp_p / "missing_eval.jsonl",
                    source_pack_path=pack_path,
                    ro_weight_cache=ro_hit,
                    halo_client=_OkClient(),
                    popen_factory=_MockHaloPopen,
                    which_fn=lambda _: "/opt/halo/bin/halo",
                    gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                    clock_mono_fn=lambda: 100.0,
                    sleep_fn=lambda _: None,
                    halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                )
                rec2 = mho.execute_live_h200_rlvr_stage(
                    stage="smoke-1h",
                    policy_ids=mho.DEFAULT_POLICY_IDS,
                    output_root=rw_vol,
                    dataset_path=tmp_p / "missing_train.jsonl",
                    eval_dataset_path=tmp_p / "missing_eval.jsonl",
                    source_pack_path=pack_path,
                    ro_weight_cache=ro_hit,
                    halo_client=_OkClient(),
                    popen_factory=_MockHaloPopen,
                    which_fn=lambda _: "/opt/halo/bin/halo",
                    gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                    clock_mono_fn=lambda: 100.0,
                    sleep_fn=lambda _: None,
                    halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                )
                self.assertEqual(len(prelaunch_checks), 2)
                for chk in prelaunch_checks:
                    self.assertTrue(chk["assert_len_ok"])
                    self.assertTrue(chk["recipe_exists"])
                    self.assertTrue(chk["train_log_exists"])
                    self.assertTrue(chk["mat_train_exists"])
                    self.assertTrue(chk["yaml_matches_cli"])
                    self.assertTrue(chk["strictly_disjoint"])
                    self.assertTrue(chk["out_empty_before_halo"])
                    self.assertTrue(chk["halo_pre_ok"])
                    self.assertTrue(chk["halo_post_tee_ok"])
                    self.assertTrue(chk["halo_meta_rejected"])

                self.assertNotEqual(rec1["run_id"], rec2["run_id"])
                self.assertNotEqual(rec1["run_meta_dir"], rec2["run_meta_dir"])
                self.assertNotEqual(rec1["halo_output_dir"], rec2["halo_output_dir"])

                for rec in (rec1, rec2):
                    self.assertTrue(rec["overall_pass"])
                    meta_p = Path(rec["run_meta_dir"])
                    out_p = Path(rec["halo_output_dir"])
                    receipt_p = Path(rec["run_receipt_path"])
                    self.assertEqual(receipt_p, meta_p / "run_receipt.json")
                    self.assertTrue(receipt_p.is_file())
                    self.assertFalse((out_p / "run_receipt.json").exists())
                    self.assertFalse((out_p / "train.log").exists())
                    self.assertFalse((out_p / "orthtriad_smoke-1h_recipe.yaml").exists())
                    disk_rec = json.loads(receipt_p.read_text(encoding="utf-8"))
                    self.assertEqual(disk_rec["run_meta_dir"], str(meta_p))
                    self.assertEqual(disk_rec["halo_output_dir"], str(out_p))
                    self.assertEqual(
                        disk_rec["halo_output_artifacts"]["checkpoint_dirs"],
                        [str(out_p / "checkpoint-4"), str(out_p / "checkpoint-8")],
                    )
                    self.assertEqual(disk_rec["halo_output_artifacts"]["latest_checkpoint"], str(out_p / "checkpoint-8"))
                    self.assertEqual(disk_rec["halo_output_artifacts"]["halo_run_log_path"], str(out_p / "log" / "run.log"))

                # 5. End-to-end fail-closed rejection when `halo_output_dir` is pre-populated BEFORE launch (`Popen` never called!)
                dirty_rid = "collision_probe_01"
                dirty_out = rw_vol / "orthtriad_runs" / f"smoke-1h_out_{dirty_rid}"
                dirty_out.mkdir(parents=True, exist_ok=True)
                (dirty_out / "stale_item.txt").write_text("collision\n", encoding="utf-8")
                popen_called: list[bool] = []

                def _must_not_spawn(argv: list[str], **kwargs: object) -> object:
                    popen_called.append(True)
                    raise AssertionError("Popen must not run on non-empty halo_output_dir")

                with self.assertRaises(OrthTriadError) as e_dirty:
                    mho.execute_live_h200_rlvr_stage(
                        stage="smoke-1h",
                        policy_ids=mho.DEFAULT_POLICY_IDS,
                        output_root=rw_vol,
                        dataset_path=tmp_p / "missing_train.jsonl",
                        eval_dataset_path=tmp_p / "missing_eval.jsonl",
                        source_pack_path=pack_path,
                        ro_weight_cache=ro_hit,
                        halo_client=_OkClient(),
                        popen_factory=_must_not_spawn,
                        which_fn=lambda _: "/opt/halo/bin/halo",
                        gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                        clock_mono_fn=lambda: 100.0,
                        run_id=dirty_rid,
                        halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                    )
                self.assertEqual(e_dirty.exception.code, "ERR_HALO_OUTDIR_NOT_EMPTY")
                self.assertEqual(popen_called, [])

                # 6. Direct `_run_watched_rlvr_subprocess` guard right before `popen_factory`:
                #    Even if called directly with a polluted `halo_output_dir`, `popen_factory` is NEVER spawned!
                with self.assertRaises(OrthTriadError) as e_watch_ne:
                    mho._run_watched_rlvr_subprocess(
                        rlvr_argv=["/opt/halo/bin/halo", "launch", "grpo/offline", "r.yaml"],
                        sub_env={"PATH": "/usr/bin"},
                        train_log_path=meta_d / "direct_watch_train.log",
                        t_stage_start=100.0,
                        rem_timeout_s=60,
                        modal_cap_q=Fraction(5, 1),
                        halo_cap_q=Fraction(45, 1),
                        initial_spent_micros=0,
                        pool_micros=500_000_000,
                        client=_OkClient(),
                        popen_factory=_must_not_spawn,
                        clock_mono_fn=lambda: 100.0,
                        sleep_fn=lambda _: None,
                        run_meta_dir=meta_d,
                        halo_output_dir=nonempty_out,
                    )
                self.assertEqual(e_watch_ne.exception.code, "ERR_HALO_OUTDIR_NOT_EMPTY")
                self.assertEqual(popen_called, [])
        finally:
            if prev_qsi is None:
                os.environ.pop("HALO_OPT_ORTHTRIAD_QSI", None)
            else:
                os.environ["HALO_OPT_ORTHTRIAD_QSI"] = prev_qsi

    def test_r5_modal_fuse_tmpdir_af_unix_and_halo_parser(self) -> None:
        """R5 regression: `TMPDIR=/tmp` (local POSIX, never FUSE `/opti_vol*`), real `AF_UNIX` bind,
        fail-closed FUSE temp-dir rejections, and real HALO v1.3.0 `HaloArgumentParser(allow_extra_keys=False)`."""
        import errno
        import json
        import os
        import secrets
        import socket
        import tempfile
        import warnings
        from pathlib import Path
        from unittest import mock

        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import modal_halo_orthtriad_h200 as mho  # noqa: E402

        halo_repo = Path(__file__).resolve().parents[2] / "halo-private"
        if halo_repo.is_dir() and str(halo_repo) not in sys.path:
            sys.path.insert(0, str(halo_repo))

        from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments  # type: ignore[import-not-found]
        from halo.configs.parallelism_arguments import ParallelismArguments  # type: ignore[import-not-found]
        from halo.configs.parser import HaloArgumentParser  # type: ignore[import-not-found]
        from halo.configs.script_arguments import ModelArguments  # type: ignore[import-not-found]
        from halo.data.pipeline import coordinated_map as halo_cmap  # type: ignore[import-not-found]

        # 1. `build_container_env()` & `build_image_env()` pin TMPDIR/TEMP/TMP strictly to local POSIX `/tmp`
        #    and set `HALO_DATASET_NUM_PROC="1"`, NEVER under `/opti_vol*` or any Modal volume mount!
        for c_env in (
            mho.build_container_env(),
            mho.build_container_env(opti_mount="/opti_vol", include_pythonpath=True),
            mho.build_container_env(opti_mount="/custom_fuse_vol"),
        ):
            self.assertEqual(c_env["TMPDIR"], "/tmp")
            self.assertEqual(c_env["TEMP"], "/tmp")
            self.assertEqual(c_env["TMP"], "/tmp")
            self.assertEqual(c_env["HALO_DATASET_NUM_PROC"], "1")
            for tk in ("TMPDIR", "TEMP", "TMP"):
                self.assertFalse(c_env[tk].startswith("/opti_vol"))
                self.assertFalse(c_env[tk].startswith("/wc_cache"))
                self.assertFalse(c_env[tk].startswith("/hf_cache"))
                self.assertFalse(c_env[tk].startswith("/custom_fuse_vol"))
            mho.assert_local_posix_temp_env(
                c_env,
                (*mho.IMAGE_MOUNT_FORBIDDEN_PREFIXES, "/custom_fuse_vol"),
                probe_af_unix=True,
            )

        # Persistent large caches still reside cleanly on RW `/opti_vol/*`
        default_env = mho.build_container_env()
        for cache_k in (
            "HF_HOME",
            "HF_HUB_CACHE",
            "HF_DATASETS_CACHE",
            "UV_CACHE_DIR",
            "TRITON_CACHE_DIR",
            "TORCH_HOME",
            "TORCHINDUCTOR_CACHE_DIR",
            "CUDA_CACHE_PATH",
        ):
            self.assertTrue(
                Path(default_env[cache_k]).is_relative_to(Path(mho.MODAL_OPTI_MOUNT)),
                f"{cache_k}={default_env[cache_k]!r} must stay on RW {mho.MODAL_OPTI_MOUNT}",
            )

        # 2. Direct real `AF_UNIX` `socket.socket(socket.AF_UNIX).bind(...)` + listen/connect inside `TMPDIR`
        tmpdir_p = Path(default_env["TMPDIR"])
        self.assertEqual(tmpdir_p, Path("/tmp"))
        sock_p = tmpdir_p / f".ot_r5_{os.getpid()}_{secrets.token_hex(4)}.s"
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            srv.bind(str(sock_p))
            srv.listen(1)
            self.assertTrue(sock_p.exists())
            cli.connect(str(sock_p))
            conn, _ = srv.accept()
            conn.close()
        finally:
            cli.close()
            srv.close()
            sock_p.unlink(missing_ok=True)

        # 3. Domain-valid R5 Negative Controls on `assert_local_posix_temp_env` (ALL fail-closed `ERR_FUSE_TEMP_ENV_PATH`)
        for bad_temp_env in (
            {"TMPDIR": "/opti_vol/tmp"},
            {"TMPDIR": "/opti_vol"},
            {"TMPDIR": "/tmp/../opti_vol/tmp"},
            {"TMPDIR": "//opti_vol/tmp"},
            {"TMPDIR": "/wc_cache/tmp"},
            {"TMPDIR": "/hf_cache/tmp"},
            {"TMPDIR": "/corpus_stage3/tmp"},
            {"TMPDIR": "/tmp", "TEMP": "/opti_vol/tmp"},
            {"TMPDIR": "/tmp", "TMP": "/opti_vol/tmp"},
            {"TMPDIR": "/tmp", "XDG_RUNTIME_DIR": "/opti_vol/run"},
            {},
            {"TMPDIR": ""},
            {"TMPDIR": "relative_tmp"},
            {"TMPDIR": "/tmp\x00bad"},
        ):
            with self.assertRaises(OrthTriadError) as e_fuse:
                mho.assert_local_posix_temp_env(bad_temp_env, mho.IMAGE_MOUNT_FORBIDDEN_PREFIXES)
            self.assertEqual(e_fuse.exception.code, "ERR_FUSE_TEMP_ENV_PATH")

        # 3b. Symlink traversal into FUSE mount + simulated FUSE `Errno 95` (`EOPNOTSUPP`) on `AF_UNIX` `bind()`
        with tempfile.TemporaryDirectory(prefix="orthtriad_r5_tmpdir_") as td:
            tmp_p = Path(td)
            fake_fuse = tmp_p / "fake_opti_vol"
            (fake_fuse / "tmp").mkdir(parents=True, exist_ok=True)
            sym_escape = tmp_p / "sym_tmp"
            sym_escape.symlink_to(fake_fuse / "tmp")
            with self.assertRaises(OrthTriadError) as e_sym:
                mho.assert_local_posix_temp_env(
                    {"TMPDIR": str(sym_escape)},
                    (*mho.IMAGE_MOUNT_FORBIDDEN_PREFIXES, str(fake_fuse)),
                )
            self.assertEqual(e_sym.exception.code, "ERR_FUSE_TEMP_ENV_PATH")

            with self.assertRaises(OrthTriadError) as e_missing:
                mho.assert_local_posix_temp_env(
                    {"TMPDIR": str(tmp_p / "nonexistent_tmp")},
                    mho.IMAGE_MOUNT_FORBIDDEN_PREFIXES,
                    probe_af_unix=True,
                )
            self.assertEqual(e_missing.exception.code, "ERR_FUSE_TEMP_ENV_PATH")

            class _FuseRejectSocket:
                def bind(self, _addr: str) -> None:
                    raise OSError(errno.EOPNOTSUPP, "Operation not supported")

                def close(self) -> None:
                    return None

            with mock.patch.object(mho.socket, "socket", return_value=_FuseRejectSocket()):
                with self.assertRaises(OrthTriadError) as e_eopnotsupp:
                    mho.assert_local_posix_temp_env(
                        {"TMPDIR": "/tmp"},
                        mho.IMAGE_MOUNT_FORBIDDEN_PREFIXES,
                        probe_af_unix=True,
                    )
                self.assertEqual(e_eopnotsupp.exception.code, "ERR_FUSE_TEMP_ENV_PATH")
                self.assertIn(str(errno.EOPNOTSUPP), e_eopnotsupp.exception.message)

            # 3c. End-to-end `execute_live_h200_rlvr_stage` rejects inherited FUSE `XDG_RUNTIME_DIR` before `Popen`!
            prev_qsi = os.environ.get("HALO_OPT_ORTHTRIAD_QSI")
            try:
                os.environ["HALO_OPT_ORTHTRIAD_QSI"] = "1"
                rw_vol = tmp_p / "rw_vol"
                ro_hit = tmp_p / "ro_hub"
                snap_dir = ro_hit / "models--google--gemma-4-31B-it" / "snapshots" / "rev_r5_tmpdir"
                snap_dir.mkdir(parents=True, exist_ok=True)
                (snap_dir / "config.json").write_text('{"model_type":"gemma4"}\n', encoding="utf-8")
                (snap_dir / "model-00001-of-00001.safetensors").write_bytes(b"ST_TMP")
                (snap_dir / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"model.layers.0.weight": "model-00001-of-00001.safetensors"}}),
                    encoding="utf-8",
                )
                rows = [
                    json.dumps(
                        {
                            "prompt": [{"role": "user", "content": f"Check POSIX TMPDIR {i}."}],
                            "completions": [
                                [{"role": "assistant", "content": f"Local /tmp AF_UNIX ready {i}."}],
                                [{"role": "assistant", "content": f"Alt {i}."}],
                            ],
                            "rewards": [1.0, 0.0],
                        }
                    )
                    for i in range(6)
                ]
                tr_p = tmp_p / "train.jsonl"
                ev_p = tmp_p / "eval.jsonl"
                tr_p.write_text("\n".join(rows) + "\n", encoding="utf-8")
                ev_p.write_text("\n".join(rows[:4]) + "\n", encoding="utf-8")

                class _OkClient:
                    def probe_readonly(self, *, budget_usd: float = 500.0) -> dict[str, object]:
                        return {
                            "auth_verified": True,
                            "models_and_h4": {"h4_audit": {"h4_zero_claude_pass": True}},
                            "credits": {"spent_micros": 0, "remaining_micros": 500_000_000},
                            "operational_catches": {"default_condition_unlinked_policies": False},
                        }

                    def credit_summary(self, *, budget_usd: float = 500.0, period: int = 30) -> tuple[int, dict[str, object], float]:
                        return 200, {"spent_micros": 0, "remaining_micros": 500_000_000}, 1.0

                    def check_event(self, event: dict[str, object], **kwargs: object) -> tuple[int, dict[str, object], float, None]:
                        return 200, {"event": {"status": "completed"}}, 1.0, None

                spawned: list[bool] = []

                def _never_spawn(*_args: object, **_kwargs: object) -> object:
                    spawned.append(True)
                    raise AssertionError("subprocess must not launch with FUSE XDG_RUNTIME_DIR")

                with self.assertRaises(OrthTriadError) as e_xdg:
                    mho.execute_live_h200_rlvr_stage(
                        stage="smoke-1h",
                        policy_ids=mho.DEFAULT_POLICY_IDS,
                        output_root=rw_vol,
                        dataset_path=tr_p,
                        eval_dataset_path=ev_p,
                        ro_weight_cache=ro_hit,
                        env_override={**dict(mho._IMAGE_ENV), "XDG_RUNTIME_DIR": "/opti_vol/run"},
                        halo_client=_OkClient(),
                        subprocess_runner=_never_spawn,
                        which_fn=lambda _: "/opt/halo/bin/halo",
                        gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                        clock_mono_fn=lambda: 100.0,
                        halo_workspace_dir=mho.SIBLING_HALO_PRIVATE_DIR,
                    )
                self.assertEqual(e_xdg.exception.code, "ERR_FUSE_TEMP_ENV_PATH")
                self.assertEqual(spawned, [])
            finally:
                if prev_qsi is None:
                    os.environ.pop("HALO_OPT_ORTHTRIAD_QSI", None)
                else:
                    os.environ["HALO_OPT_ORTHTRIAD_QSI"] = prev_qsi

            # 4. Real HALO v1.3.0 `HaloArgumentParser(allow_extra_keys=False)` across ALL 3 stage YAMLs
            #    + real HALO `coordinated_map` `HALO_DATASET_NUM_PROC=1` / `dataset_num_proc: 1` check!
            prev_np = os.environ.get("HALO_DATASET_NUM_PROC")
            try:
                os.environ["HALO_DATASET_NUM_PROC"] = default_env["HALO_DATASET_NUM_PROC"]
                self.assertEqual(halo_cmap.dataset_num_proc_override(), 1)
                self.assertEqual(halo_cmap._resolve_dataset_num_proc(), 1)
                self.assertFalse(halo_cmap._maps_in_workers(1))
            finally:
                if prev_np is None:
                    os.environ.pop("HALO_DATASET_NUM_PROC", None)
                else:
                    os.environ["HALO_DATASET_NUM_PROC"] = prev_np

            for stage in ("smoke-1h", "flagship1-8h", "coentry2-3h"):
                spec = mho.STAGE_SPECS[stage]
                yaml_txt = mho.build_stage_rlvr_recipe_yaml(
                    stage=stage,
                    model_id=str(spec["model_id"]),
                    max_steps=int(spec["default_max_steps"]),
                    output_dir=str(tmp_p / f"out_{stage}"),
                )
                self.assertIn("dataset_num_proc: 1\n", yaml_txt)
                self.assertNotIn("eval_dataset:", yaml_txt)
                yp = tmp_p / f"r5_tmpdir_{stage}.yaml"
                yp.write_text(yaml_txt, encoding="utf-8")
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", category=FutureWarning, module=r"transformers\.training_args")
                    parser = HaloArgumentParser(
                        (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)
                    )
                    s_args, g_cfg, m_args, _ = parser.parse_yaml_file(str(yp), allow_extra_keys=False)
                    self.assertEqual(s_args.test_size, 0.1)
                    self.assertEqual(g_cfg.dataset_num_proc, 1)
                    self.assertEqual(halo_cmap.resolve_map_num_proc(g_cfg.dataset_num_proc), 1)
                    self.assertFalse(halo_cmap._maps_in_workers(halo_cmap.resolve_map_num_proc(g_cfg.dataset_num_proc)))
                    self.assertEqual(g_cfg.loss_type, "dapo")
                    self.assertTrue(bool(m_args.lora_target_modules))

                    parser_cli = HaloArgumentParser(
                        (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments)
                    )
                    vals = parser_cli.load_values(
                        [
                            str(yp),
                            f"--max_steps={int(spec['default_max_steps'])}",
                            f"--output_dir={tmp_p / f'cli_{stage}'}",
                            "--report_to=none",
                            "--bf16=false",
                        ]
                    )
                    _, g_cfg_cli, _, _ = parser_cli.parse_dict(vals, allow_extra_keys=False)
                    self.assertEqual(g_cfg_cli.dataset_num_proc, 1)


if __name__ == "__main__":
    unittest.main()
