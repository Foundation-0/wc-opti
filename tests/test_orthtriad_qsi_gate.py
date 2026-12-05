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
        self.assertEqual(verdict["r5_negative_controls"]["total_controls"], 57)
        self.assertGreaterEqual(verdict["r5_negative_controls"]["total_controls"], 50)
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
                self.assertEqual(res["wired_hooks_exercised"]["stacked_stretch_x_q"], "160/3")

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
        import os
        import tempfile
        from types import SimpleNamespace

        scripts_dir = REPO_ROOT / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        import modal_halo_orthtriad_h200 as mho  # noqa: E402

        class _MockHaloClient:
            def __init__(self, *, unlinked: bool = False) -> None:
                self.unlinked = unlinked
                self.probe_calls: list[float] = []
                self.event_calls: list[dict] = []

            def probe_readonly(self, *, budget_usd: float = 500.0) -> dict:
                self.probe_calls.append(budget_usd)
                return {
                    "auth_verified": True,
                    "credits": {"remaining_micros": 500_000_000},
                    "operational_catches": {"default_condition_unlinked_policies": self.unlinked},
                    "models_and_h4": {"h4_audit": {"h4_zero_claude_pass": True}},
                }

            def check_event(self, event: dict, **kwargs: object) -> tuple[int, dict, float, None]:
                self.event_calls.append({"event": event, "kwargs": dict(kwargs)})
                return 200, {"event": {"status": "completed"}}, 12.0, None

        prev = os.environ.get("HALO_OPT_ORTHTRIAD_QSI")
        try:
            os.environ["HALO_OPT_ORTHTRIAD_QSI"] = "1"
            # Verify per-stage timeouts & live spec single source of truth
            self.assertEqual(mho.STAGE_SPECS["smoke-1h"]["timeout_s"], 3600)
            self.assertEqual(mho.STAGE_SPECS["coentry2-3h"]["timeout_s"], 10800)
            self.assertEqual(mho.STAGE_SPECS["flagship1-8h"]["timeout_s"], 28800)

            with tempfile.TemporaryDirectory(prefix="orthtriad_live_mock_") as tmp:
                mock_client = _MockHaloClient()
                captured_cmds: list[list[str]] = []
                committed: list[bool] = []

                def _mock_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
                    captured_cmds.append(list(cmd))
                    self.assertEqual(kwargs.get("env", {}).get("HALO_OPT_ORTHTRIAD_QSI"), "1")  # type: ignore[union-attr]
                    return SimpleNamespace(returncode=0, stdout="ok", stderr="")

                rec = mho.execute_live_h200_rlvr_stage(
                    stage="smoke-1h",
                    policy_ids=mho.DEFAULT_POLICY_IDS,
                    output_root=Path(tmp),
                    halo_client=mock_client,
                    subprocess_runner=_mock_run,
                    which_fn=lambda name: "/opt/halo/bin/halo" if name == "halo" else None,
                    gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "NVIDIA H200 (mock)"},
                    clock_mono_fn=lambda: 100.0,
                    commit_volume_fn=lambda: committed.append(True),
                )
                self.assertEqual(rec["status"], "COMPLETED_LIVE_RLVR")
                self.assertTrue(rec["live_network"])
                self.assertTrue(rec["overall_pass"])
                self.assertEqual(rec["rlvr_returncode"], 0)
                self.assertEqual(len(mock_client.probe_calls), 1)
                self.assertGreaterEqual(len(mock_client.event_calls), 2)
                self.assertEqual(len(captured_cmds), 1)
                self.assertEqual(captured_cmds[0][:3], ["/opt/halo/bin/halo", "launch", "grpo/offline"])
                self.assertIn("--max_steps=8", captured_cmds[0])
                self.assertEqual(committed, [True])
                self.assertEqual(rec["live_hooks_executed"]["p441_action"], "STAGE3_PACED_HALO_LIVE")

                # Fail-closed on unlinked policies reported by HaloClient.probe_readonly
                with self.assertRaises(OrthTriadError) as e_unlinked:
                    mho.execute_live_h200_rlvr_stage(
                        stage="smoke-1h",
                        policy_ids=mho.DEFAULT_POLICY_IDS,
                        output_root=Path(tmp),
                        halo_client=_MockHaloClient(unlinked=True),
                        subprocess_runner=_mock_run,
                        which_fn=lambda _: "/opt/halo/bin/halo",
                        gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                        clock_mono_fn=lambda: 100.0,
                    )
                self.assertEqual(e_unlinked.exception.code, "ERR_HALO_UNLINKED_POLICIES")

                # Fail-closed on non-zero RLVR subprocess returncode
                with self.assertRaises(OrthTriadError) as e_rc:
                    mho.execute_live_h200_rlvr_stage(
                        stage="smoke-1h",
                        policy_ids=mho.DEFAULT_POLICY_IDS,
                        output_root=Path(tmp),
                        halo_client=_MockHaloClient(),
                        subprocess_runner=lambda *a, **k: SimpleNamespace(returncode=2, stdout="", stderr="boom"),
                        which_fn=lambda _: "/opt/halo/bin/halo",
                        gpu_probe_fn=lambda: {"cuda_available": True, "device_count": 1, "device_name": "H200"},
                        clock_mono_fn=lambda: 100.0,
                    )
                self.assertEqual(e_rc.exception.code, "ERR_RLVR_SUBPROCESS_FAILED")
        finally:
            if prev is None:
                os.environ.pop("HALO_OPT_ORTHTRIAD_QSI", None)
            else:
                os.environ["HALO_OPT_ORTHTRIAD_QSI"] = prev


if __name__ == "__main__":
    unittest.main()
