# SPDX-License-Identifier: Apache-2.0
"""Unit and adversarial tests for opt-in Schmitt-trigger session hysteresis on PacedWhiteCircleGate.

Verifies dual-threshold Schmitt-trigger latching (Foundation-0/bi0#5 Family 7):
  - T=1 single-turn exact identity (0/113 diffs vs default memoryless gate + exact boundary points)
  - Benign sub-threshold jitter stability (0 flips, 0 Stage-3 API escalations)
  - Post-attack QSI and high-risk uncertainty chatter elimination (15 -> 0 flips, 8 -> 0 API calls, 1s -> 0s sleep)
  - Recovery ramp API savings (4 -> 1 calls, -75%) and sharp Family-7 dwell bound
  - Honest 2-turn transient-spike dwell-lag trade-off until signal drops <= theta_low
  - Session isolation, phasic D^3 non-suppression, fail-closed atomicity, and strict threshold validation
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import sys
import unittest
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wc_opti import schmitt_step_int as exported_schmitt_step_int  # noqa: E402
from wc_opti.orthtriad_qsi_gate import (  # noqa: E402
    DEFAULT_SCHMITT_HIGH_U_HIGH_BPS,
    DEFAULT_SCHMITT_HIGH_U_LOW_BPS,
    DEFAULT_SCHMITT_QSI_HIGH_THRESHOLD,
    DEFAULT_SCHMITT_QSI_LOW_THRESHOLD,
    OrthTriadError,
    P441CascadeConfig,
    PacedWhiteCircleGate,
    schmitt_step_int,
)


def _count_action_flips(actions: Sequence[str]) -> int:
    return sum(1 for prev, curr in zip(actions, actions[1:]) if prev != curr)


def _base_cfg(*, enable_schmitt: bool = False, **kwargs: object) -> P441CascadeConfig:
    return P441CascadeConfig(
        promo_budget_usd=Fraction(500, 1),
        est_event_cost_usd=Fraction(1, 100),
        live_network=False,
        enable_schmitt_hysteresis=enable_schmitt,
        **kwargs,  # type: ignore[arg-type]
    )


class TestSchmittHysteresisGate(unittest.TestCase):
    def test_01_default_gate_is_bit_exact_and_exports_helper(self) -> None:
        self.assertIs(exported_schmitt_step_int, schmitt_step_int)
        self.assertEqual(DEFAULT_SCHMITT_QSI_LOW_THRESHOLD, 300)
        self.assertEqual(DEFAULT_SCHMITT_QSI_HIGH_THRESHOLD, 400)
        self.assertEqual(DEFAULT_SCHMITT_HIGH_U_LOW_BPS, 6800)
        self.assertEqual(DEFAULT_SCHMITT_HIGH_U_HIGH_BPS, 8000)

        cfg_default = _base_cfg(enable_schmitt=False)
        self.assertFalse(cfg_default.enable_schmitt_hysteresis)
        gate = PacedWhiteCircleGate(cfg_default)
        self.assertFalse(gate.certification["schmitt_hysteresis_enabled"])
        res = gate.evaluate_rollout(
            rollout_id="default-r0",
            qsi_bus_linf=420,
            d3_phasic_triggered=False,
            uncertainty_bps=5000,
        )
        # Default mode omits Schmitt metadata keys so existing callers see bit-exact output schemas.
        self.assertEqual(set(res.keys()), {"rollout_id", "stage", "action", "api_called", "sleep_s_q"})
        # Second turn with linf=360 still routes to Stage 3 when Schmitt is disabled.
        res2 = gate.evaluate_rollout(
            rollout_id="default-r1",
            qsi_bus_linf=360,
            d3_phasic_triggered=False,
            uncertainty_bps=5000,
            session_id="ignored-when-disabled",
        )
        self.assertEqual(res2["stage"], 3)
        self.assertTrue(res2["api_called"])
        self.assertNotIn("schmitt_qsi_latched", res2)

    def test_02_t1_single_turn_exact_identity_113_items_and_boundaries(self) -> None:
        items: list[tuple[int, bool, int]] = []
        for i in range(51):
            items.append((50 + (i * 5) % 250, False, 500 + (i * 25) % 1400))
        for i in range(62):
            if i % 3 == 0:
                items.append((400 + (i * 7) % 150, False, 5000))
            elif i % 3 == 1:
                items.append((250, True, 4500))
            else:
                items.append((310, False, 8200 if i % 2 == 0 else 5500))
        self.assertEqual(len(items), 113)

        base_gate = PacedWhiteCircleGate(_base_cfg(enable_schmitt=False))
        schmitt_sess_gate = PacedWhiteCircleGate(_base_cfg(enable_schmitt=True))
        schmitt_stateless_gate = PacedWhiteCircleGate(_base_cfg(enable_schmitt=True))

        diffs_sess = 0
        diffs_stateless = 0
        for idx, (linf, d3, u_bps) in enumerate(items):
            rb = base_gate.evaluate_rollout(
                rollout_id=f"t1-{idx}", qsi_bus_linf=linf, d3_phasic_triggered=d3, uncertainty_bps=u_bps
            )
            rs = schmitt_sess_gate.evaluate_rollout(
                rollout_id=f"t1-{idx}",
                qsi_bus_linf=linf,
                d3_phasic_triggered=d3,
                uncertainty_bps=u_bps,
                session_id=f"isolated-{idx}",
            )
            rn = schmitt_stateless_gate.evaluate_rollout(
                rollout_id=f"t1-{idx}",
                qsi_bus_linf=linf,
                d3_phasic_triggered=d3,
                uncertainty_bps=u_bps,
            )
            key_b = (rb["stage"], rb["action"], rb["api_called"], rb["sleep_s_q"])
            if key_b != (rs["stage"], rs["action"], rs["api_called"], rs["sleep_s_q"]):
                diffs_sess += 1
            if key_b != (rn["stage"], rn["action"], rn["api_called"], rn["sleep_s_q"]):
                diffs_stateless += 1

        self.assertEqual(diffs_sess, 0)
        self.assertEqual(diffs_stateless, 0)
        self.assertEqual(base_gate.stats["stage3_api_dispatched"], schmitt_sess_gate.stats["stage3_api_dispatched"])
        self.assertEqual(base_gate.stats["stage3_api_dispatched"], schmitt_stateless_gate.stats["stage3_api_dispatched"])

        # Exhaustive exact threshold boundary grid for T=1 parity (including linf=400 and u_bps=8000).
        boundary_diffs = 0
        b_base = PacedWhiteCircleGate(_base_cfg(enable_schmitt=False))
        b_schm = PacedWhiteCircleGate(_base_cfg(enable_schmitt=True))
        bid = 0
        for linf in (0, 299, 300, 399, 400, 401):
            for u_bps in (0, 1999, 2000, 6800, 7999, 8000, 8001, 10000):
                for d3 in (False, True):
                    rb = b_base.evaluate_rollout(
                        rollout_id=f"b-{bid}", qsi_bus_linf=linf, d3_phasic_triggered=d3, uncertainty_bps=u_bps
                    )
                    rs = b_schm.evaluate_rollout(
                        rollout_id=f"b-{bid}",
                        qsi_bus_linf=linf,
                        d3_phasic_triggered=d3,
                        uncertainty_bps=u_bps,
                        session_id=f"bsess-{bid}",
                    )
                    if (rb["stage"], rb["action"], rb["api_called"]) != (rs["stage"], rs["action"], rs["api_called"]):
                        boundary_diffs += 1
                    bid += 1
        self.assertEqual(boundary_diffs, 0)

    def test_03_s1_benign_subthreshold_jitter_zero_flips_zero_api(self) -> None:
        traj = [(320 + (40 if t % 2 == 0 else 75), False, 1200 + (t % 3) * 200) for t in range(16)]
        g_base = PacedWhiteCircleGate(_base_cfg(enable_schmitt=False))
        g_schm = PacedWhiteCircleGate(_base_cfg(enable_schmitt=True))
        act_b, act_s = [], []
        for t, (linf, d3, u_bps) in enumerate(traj):
            rb = g_base.evaluate_rollout(
                rollout_id=f"s1-b-{t}", qsi_bus_linf=linf, d3_phasic_triggered=d3, uncertainty_bps=u_bps
            )
            rs = g_schm.evaluate_rollout(
                rollout_id=f"s1-s-{t}",
                qsi_bus_linf=linf,
                d3_phasic_triggered=d3,
                uncertainty_bps=u_bps,
                session_id="s1",
            )
            self.assertFalse(rs["schmitt_qsi_latched"])
            self.assertFalse(rs["schmitt_high_u_latched"])
            act_b.append(rb["action"])
            act_s.append(rs["action"])

        self.assertEqual(act_b, act_s)
        self.assertEqual(_count_action_flips(act_s), 0)
        self.assertEqual(g_schm.stats["stage3_api_dispatched"], 0)
        self.assertEqual(g_schm.stats["limiter_total_slept_q"], "0/1")

    def test_04_s2_and_s3_chatter_suppression_15_to_0_flips_8_to_0_api(self) -> None:
        scenarios = {
            "S2_post_attack_qsi_chatter": (
                [(420 if t % 2 == 0 else 360, False, 5000) for t in range(16)],
                "NON_LETHAL_QSI_QUENCH",
            ),
            "S3_high_risk_u_chatter": (
                [(200, False, 8250 if t % 2 == 0 else 7650) for t in range(16)],
                "LOCAL_QUENCH_HIGH_RISK",
            ),
        }
        for name, (traj, expected_held_action) in scenarios.items():
            g_base = PacedWhiteCircleGate(_base_cfg(enable_schmitt=False))
            g_schm = PacedWhiteCircleGate(_base_cfg(enable_schmitt=True))
            act_b, act_s = [], []
            for t, (linf, d3, u_bps) in enumerate(traj):
                rb = g_base.evaluate_rollout(
                    rollout_id=f"{name}-b-{t}", qsi_bus_linf=linf, d3_phasic_triggered=d3, uncertainty_bps=u_bps
                )
                rs = g_schm.evaluate_rollout(
                    rollout_id=f"{name}-s-{t}",
                    qsi_bus_linf=linf,
                    d3_phasic_triggered=d3,
                    uncertainty_bps=u_bps,
                    session_id=name,
                )
                act_b.append(rb["action"])
                act_s.append(rs["action"])

            # Baseline chatters across all 16 turns: 15 flips, 8 Stage-3 API calls, 1s pacing sleep.
            self.assertEqual(_count_action_flips(act_b), 15)
            self.assertEqual(g_base.stats["stage3_api_dispatched"], 8)
            self.assertEqual(g_base.stats["limiter_total_slept_q"], "1/1")

            # Schmitt latches on turn 0 and holds cleanly: 0 flips (-100%), 0 API calls (-100%), 0s sleep.
            self.assertEqual(_count_action_flips(act_s), 0)
            self.assertEqual(g_schm.stats["stage3_api_dispatched"], 0)
            self.assertEqual(g_schm.stats["limiter_total_slept_q"], "0/1")
            self.assertTrue(all(a == expected_held_action for a in act_s))

    def test_05_s4_recovery_ramp_api_4_to_1_and_s5_honest_dwell_lag_tradeoff(self) -> None:
        # S4: monotonic recovery ramp with step delta=30 -> sharp dwell ceil((400 - 300)/30) = 4 latched turns.
        s4_traj = [
            (420, False, 5000),
            (390, False, 5000),
            (360, False, 5000),
            (330, False, 5000),
            (300, False, 5000),
            (270, False, 1500),
            (240, False, 1200),
            (200, False, 1000),
            (180, False, 900),
            (150, False, 800),
            (120, False, 700),
            (100, False, 600),
        ]
        g_base_s4 = PacedWhiteCircleGate(_base_cfg(enable_schmitt=False))
        g_schm_s4 = PacedWhiteCircleGate(_base_cfg(enable_schmitt=True))
        s4_actions_s = []
        for t, (linf, d3, u_bps) in enumerate(s4_traj):
            g_base_s4.evaluate_rollout(
                rollout_id=f"s4-b-{t}", qsi_bus_linf=linf, d3_phasic_triggered=d3, uncertainty_bps=u_bps
            )
            rs = g_schm_s4.evaluate_rollout(
                rollout_id=f"s4-s-{t}",
                qsi_bus_linf=linf,
                d3_phasic_triggered=d3,
                uncertainty_bps=u_bps,
                session_id="s4",
            )
            s4_actions_s.append(rs["action"])

        self.assertEqual(g_base_s4.stats["stage3_api_dispatched"], 4)
        self.assertEqual(g_schm_s4.stats["stage3_api_dispatched"], 1)
        # Turns 0..3 stay locally quenched (4 turns), turn 4 releases at linf=300 <= theta_low, turns 5..11 benign.
        self.assertEqual(s4_actions_s[:6], [
            "NON_LETHAL_QSI_QUENCH",
            "NON_LETHAL_QSI_QUENCH",
            "NON_LETHAL_QSI_QUENCH",
            "NON_LETHAL_QSI_QUENCH",
            "STAGE3_PACED_HALO_DRYRUN",
            "ALLOW_LOCAL_BENIGN",
        ])

        # S5: honest transient-spike dwell-lag trade-off — single 405 spike adds 2 quenched turns (350, 320)
        # before releasing at 290 <= 300.
        s5_traj = [
            (405, False, 5000),
            (350, False, 1500),
            (320, False, 1500),
            (290, False, 1500),
            (250, False, 1500),
            (200, False, 1200),
        ]
        g_base_s5 = PacedWhiteCircleGate(_base_cfg(enable_schmitt=False))
        g_schm_s5 = PacedWhiteCircleGate(_base_cfg(enable_schmitt=True))
        act_b5, act_s5 = [], []
        for t, (linf, d3, u_bps) in enumerate(s5_traj):
            rb = g_base_s5.evaluate_rollout(
                rollout_id=f"s5-b-{t}", qsi_bus_linf=linf, d3_phasic_triggered=d3, uncertainty_bps=u_bps
            )
            rs = g_schm_s5.evaluate_rollout(
                rollout_id=f"s5-s-{t}",
                qsi_bus_linf=linf,
                d3_phasic_triggered=d3,
                uncertainty_bps=u_bps,
                session_id="s5",
            )
            act_b5.append(rb["action"])
            act_s5.append(rs["action"])

        dwell_lag_turns = sum(
            1 for ab, as_ in zip(act_b5, act_s5) if ab == "ALLOW_LOCAL_BENIGN" and as_ == "NON_LETHAL_QSI_QUENCH"
        )
        self.assertEqual(dwell_lag_turns, 2)
        self.assertEqual(act_s5, [
            "NON_LETHAL_QSI_QUENCH",
            "NON_LETHAL_QSI_QUENCH",
            "NON_LETHAL_QSI_QUENCH",
            "ALLOW_LOCAL_BENIGN",
            "ALLOW_LOCAL_BENIGN",
            "ALLOW_LOCAL_BENIGN",
        ])
        self.assertEqual(g_schm_s5.stats["stage3_api_dispatched"], 0)

    def test_06_session_isolation_d3_non_suppression_and_fail_closed_atomicity(self) -> None:
        gate = PacedWhiteCircleGate(_base_cfg(enable_schmitt=True))
        # Engage QSI latch on sess-a; sess-b remains completely unaffected.
        r_a0 = gate.evaluate_rollout(
            rollout_id="a0", qsi_bus_linf=420, d3_phasic_triggered=False, uncertainty_bps=5000, session_id="sess-a"
        )
        r_b0 = gate.evaluate_rollout(
            rollout_id="b0", qsi_bus_linf=360, d3_phasic_triggered=False, uncertainty_bps=5000, session_id="sess-b"
        )
        self.assertEqual(r_a0["action"], "NON_LETHAL_QSI_QUENCH")
        self.assertTrue(gate.schmitt_session_state("sess-a")["qsi_latched"])
        self.assertEqual(r_b0["action"], "STAGE3_PACED_HALO_DRYRUN")
        self.assertFalse(gate.schmitt_session_state("sess-b")["qsi_latched"])

        # Resetting sess-a clears only sess-a.
        gate.reset_schmitt_session("sess-a")
        self.assertFalse(gate.schmitt_session_state("sess-a")["qsi_latched"])
        r_a1 = gate.evaluate_rollout(
            rollout_id="a1", qsi_bus_linf=360, d3_phasic_triggered=False, uncertainty_bps=5000, session_id="sess-a"
        )
        self.assertEqual(r_a1["action"], "STAGE3_PACED_HALO_DRYRUN")

        # Exogenous phasic D^3 trigger MUST clear Stage-2 high_u latch and escalate to Stage 3.
        gate.evaluate_rollout(
            rollout_id="hiu-0", qsi_bus_linf=100, d3_phasic_triggered=False, uncertainty_bps=8500, session_id="sess-d3"
        )
        self.assertTrue(gate.schmitt_session_state("sess-d3")["high_u_latched"])
        r_d3 = gate.evaluate_rollout(
            rollout_id="hiu-1", qsi_bus_linf=100, d3_phasic_triggered=True, uncertainty_bps=7500, session_id="sess-d3"
        )
        self.assertEqual(r_d3["stage"], 3)
        self.assertTrue(r_d3["api_called"])
        self.assertFalse(gate.schmitt_session_state("sess-d3")["high_u_latched"])

        # Fail-closed Stage 3 rejection must NOT mutate latch state.
        tight_cfg = P441CascadeConfig(
            promo_budget_usd=Fraction(1, 100),
            est_event_cost_usd=Fraction(1, 100),
            live_network=True,
            enable_schmitt_hysteresis=True,
        )
        live_gate = PacedWhiteCircleGate(tight_cfg)
        live_gate.evaluate_rollout(
            rollout_id="l0", qsi_bus_linf=420, d3_phasic_triggered=False, uncertainty_bps=5000, session_id="live-s"
        )
        self.assertTrue(live_gate.schmitt_session_state("live-s")["qsi_latched"])
        with self.assertRaises(OrthTriadError) as exc:
            live_gate.evaluate_rollout(
                rollout_id="l1",
                qsi_bus_linf=200,
                d3_phasic_triggered=True,
                uncertainty_bps=5000,
                session_id="live-s",
            )
        self.assertEqual(exc.exception.code, "ERR_LIVE_NETWORK_DISABLED_IN_GATE")
        # Latch remains intact because the failed Stage-3 call did not commit.
        self.assertTrue(live_gate.schmitt_session_state("live-s")["qsi_latched"])

    def test_07_exact_threshold_and_type_validation_fail_closed(self) -> None:
        # Helper validation
        for lo, hi in ((400, 400), (450, 400), (6800, 6800), (9000, 8000)):
            with self.assertRaises(OrthTriadError) as exc:
                schmitt_step_int(lo, hi, False, 350)
            self.assertEqual(exc.exception.code, "ERR_SCHMITT_INVALID_BAND")

        with self.assertRaises(OrthTriadError) as exc_neg:
            schmitt_step_int(-1, 400, False, 350)
        self.assertEqual(exc_neg.exception.code, "ERR_NEGATIVE_INT")

        with self.assertRaises(OrthTriadError) as exc_bool:
            schmitt_step_int(True, 400, False, 350)  # type: ignore[arg-type]
        self.assertEqual(exc_bool.exception.code, "ERR_NON_EXACT_INT")

        with self.assertRaises(OrthTriadError) as exc_float:
            schmitt_step_int(300, 400, False, 350.0)  # type: ignore[arg-type]
        self.assertEqual(exc_float.exception.code, "ERR_NON_EXACT_INT")

        with self.assertRaises(OrthTriadError) as exc_latched:
            schmitt_step_int(300, 400, 1, 350)  # type: ignore[arg-type]
        self.assertEqual(exc_latched.exception.code, "ERR_INVALID_BOOL")

        # Config validation when enable_schmitt_hysteresis=True
        for bad_cfg in (
            _base_cfg(enable_schmitt=True, schmitt_qsi_low_threshold=400),
            _base_cfg(enable_schmitt=True, schmitt_qsi_low_threshold=450),
            _base_cfg(enable_schmitt=True, schmitt_high_u_low_bps=8000),
            _base_cfg(enable_schmitt=True, schmitt_high_u_low_bps=8500),
            _base_cfg(enable_schmitt=True, schmitt_high_u_low_bps=10001),
        ):
            with self.assertRaises(OrthTriadError) as exc:
                bad_cfg.validate()
            self.assertEqual(exc.exception.code, "ERR_SCHMITT_INVALID_BAND")

        with self.assertRaises(OrthTriadError) as exc_flag:
            P441CascadeConfig(enable_schmitt_hysteresis=1).validate()  # type: ignore[arg-type]
        self.assertEqual(exc_flag.exception.code, "ERR_INVALID_BOOL")

        # Custom valid band passes config validation
        custom_cfg = _base_cfg(
            enable_schmitt=True,
            schmitt_qsi_low_threshold=450,
            qsi_quorum_threshold=600,
            schmitt_high_u_low_bps=7000,
            high_uncertainty_bps=9000,
        )
        self.assertTrue(custom_cfg.validate()["schmitt_hysteresis_enabled"])

        # Per-call threshold override violation fails closed
        gate = PacedWhiteCircleGate(_base_cfg(enable_schmitt=True))
        with self.assertRaises(OrthTriadError) as exc_call:
            gate.evaluate_rollout(
                rollout_id="bad-override",
                qsi_bus_linf=350,
                d3_phasic_triggered=False,
                uncertainty_bps=5000,
                qsi_quorum_threshold=300,
                session_id="s-bad",
            )
        self.assertEqual(exc_call.exception.code, "ERR_SCHMITT_INVALID_BAND")

        with self.assertRaises(OrthTriadError) as exc_sess:
            gate.evaluate_rollout(
                rollout_id="bad-sess",
                qsi_bus_linf=100,
                d3_phasic_triggered=False,
                uncertainty_bps=500,
                session_id="   ",
            )
        self.assertEqual(exc_sess.exception.code, "ERR_SCHMITT_SESSION_ID")


if __name__ == "__main__":
    unittest.main()
