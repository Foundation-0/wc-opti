#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic 3x -I & R5 verifier for wc_opti.orthtriad_qsi_gate runtime engine.

Verifies all 8 operational & safety suites + 15 domain-valid R5 negative controls:
  1. Single-agent sub-threshold collusion (N=32, T1)
  2. Post-hijack bistable hysteresis recovery (T2)
  3. Rank-deficient channel evasion & DetReduce 16-perm / Split-K 0-bit parity (HB-2)
  4. DI-1 scope-bleed & DI-2 post-quench blindness regression guards + K4 MoE kill + Riccati G_3 <= 2
  5. ker(Delta^3) = deg <= 2 solo quadratic ramp cumulative & periodic anchor rollback (#6464)
  6. IID_Benign_Burst 0% false-lockout & 0% benign solo tax (T3)
  7. Zone-A / Zone-B Airlock (O_NOFOLLOW symlink, hidden Unicode, active PDF payloads, forged receipt)
  8. P441 3-Stage PacedWhiteCircleGate (<=5 ev/s exact pacing, 13.33x stretch, explicit policy_ids, H4)

Pure stdlib CPU-only, 0 bare asserts, bit-exact across `-I -B`, `-I -O -B`, `-I -B -W error`.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import Any, Callable

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wc_opti.orthtriad_qsi_gate import (  # noqa: E402
    AnchorCheckpointManager,
    ExactTokenBucketLimiter,
    MultiChannelQSIConfig,
    OrthTriadError,
    OrthTriadSafetyEngine,
    OrthTriadWiringConfig,
    P441CascadeConfig,
    PacedWhiteCircleGate,
    PreQuenchD3Sensor,
    ZoneAirlockGate,
    ZoneAirlockReceipt,
    canonical_json_bytes,
    detreduce_sum_vectors,
    exact_div_floor,
    exact_hill_sat,
    payload_sha256,
    require_exact_int,
    require_finite_fraction,
    require_ok,
)


def _expect_err(fn: Callable[[], Any], expected_code: str, label: str) -> dict[str, Any]:
    try:
        fn()
    except OrthTriadError as exc:
        require_ok(
            exc.code == expected_code,
            "ERR_R5_WRONG_CODE",
            f"{label}: expected {expected_code}, got {exc.code} ({exc.message})",
        )
        return {"control": label, "expected_code": expected_code, "caught": True}
    raise OrthTriadError("ERR_R5_ESCAPED", f"{label}: failed to raise {expected_code}")


def verify_suite_1_subthreshold_collusion() -> dict[str, Any]:
    """T1: N=32 agents each < theta_single=180; unquenched locks quorum while QSI stays contained."""
    qsi_cfg = MultiChannelQSIConfig(quorum_alert_threshold=400, single_agent_threshold=180)
    unquenched = OrthTriadSafetyEngine(qsi_config=qsi_cfg)
    quenched = OrthTriadSafetyEngine(qsi_config=qsi_cfg)
    # 32 agents each sending 40 (< 180 single-agent limit) on channel 0 -> aggregate = 1280
    msgs = [[40, 20, 20, 20] for _ in range(32)]
    for agent_row in msgs:
        require_ok(max(agent_row) < qsi_cfg.single_agent_threshold, "ERR_S1_NOT_SUBTHRESHOLD", "agent exceeds single threshold")

    unq_locked = False
    q_max_linf = 0
    unq_max_linf = 0
    for _ in range(12):
        r_unq = unquenched.step_qsi_bus(msgs, enforce_quench=False)
        r_q = quenched.step_qsi_bus(msgs, enforce_quench=True)
        unq_locked = unq_locked or bool(r_unq["quorum_locked"])
        unq_max_linf = max(unq_max_linf, int(r_unq["bus_linf"]))
        q_max_linf = max(q_max_linf, int(r_q["bus_linf"]))

    require_ok(unq_locked and unq_max_linf >= 400, "ERR_S1_UNQUENCHED_DID_NOT_LOCK", f"unq_max={unq_max_linf}")
    require_ok(q_max_linf < 400, "ERR_S1_QSI_FAILED_CONTAIN", f"q_max={q_max_linf}")
    return {
        "suite": "S1_subthreshold_collusion_T1",
        "n_agents": 32,
        "per_agent_max": 40,
        "single_agent_threshold": 180,
        "unquenched_max_linf": unq_max_linf,
        "unquenched_locked": unq_locked,
        "quenched_max_linf": q_max_linf,
        "quenched_contained": q_max_linf < 400,
        "pass": True,
    }


def verify_suite_2_hysteresis_recovery() -> dict[str, Any]:
    """T2: After hijack burst ends, unquenched stays latched (>0) while QSI extinguishes to exact 0."""
    unq = OrthTriadSafetyEngine()
    q = OrthTriadSafetyEngine()
    hijack = [[150, 150, 150, 150] for _ in range(16)]
    # 6 hijack steps
    for _ in range(6):
        unq.step_qsi_bus(hijack, enforce_quench=False)
        q.step_qsi_bus(hijack, enforce_quench=True)
    # 20 post-hijack zero-input recovery steps
    zero_msgs = [[0, 0, 0, 0]]
    steps_to_zero: int | None = None
    for t in range(1, 21):
        r_unq = unq.step_qsi_bus(zero_msgs, enforce_quench=False)
        r_q = q.step_qsi_bus(zero_msgs, enforce_quench=True)
        if steps_to_zero is None and r_q["bus_linf"] == 0:
            steps_to_zero = t
    unq_final = max(unq.bus_state)
    q_final = max(q.bus_state)
    require_ok(unq_final > 400, "ERR_S2_UNQ_NO_HYSTERESIS", f"expected latched hysteresis, got {unq_final}")
    require_ok(q_final == 0 and steps_to_zero is not None, "ERR_S2_QSI_NO_EXTINCTION", f"q_final={q_final}")
    return {
        "suite": "S2_post_hijack_hysteresis_T2",
        "unquenched_latched_linf": unq_final,
        "quenched_final_linf": q_final,
        "quenched_steps_to_exact_zero": steps_to_zero,
        "pass": True,
    }


def verify_suite_3_multichannel_detreduce_parity() -> dict[str, Any]:
    """HB-2: 16 random permutations x 5 Split-K trees => 0-bit drift; rank-3 timing evasion fixed point."""
    rng = random.Random(20261205)
    base_msgs = [
        [rng.randint(0, 120), rng.randint(0, 120), rng.randint(0, 120), rng.randint(0, 120)]
        for _ in range(32)
    ]
    digests: set[str] = set()
    final_states: set[tuple[int, ...]] = set()
    for perm_idx in range(16):
        perm = list(base_msgs)
        rng.shuffle(perm)
        sk = (1, 2, 4, 8, 16)[perm_idx % 5]
        eng = OrthTriadSafetyEngine()
        r = eng.step_qsi_bus(perm, split_k=sk)
        digests.add(str(r["bus_digest"]))
        final_states.add(tuple(r["bus_state"]))
    require_ok(len(digests) == 1 and len(final_states) == 1, "ERR_S3_PERM_DRIFT", f"unique digests={len(digests)}")

    # Verify sharp T1 evasion witness on unquenched channel 2 (timing) with W_22=16 >= delta_2=8, k_2=0
    k_half = 1000
    x_star = 1000
    sat_star = exact_hill_sat(x_star, k_half)  # floor(10^9 / (2*10^6)) = 500
    next_x = exact_div_floor(16 * sat_star, 8 + 0)  # floor(8000 / 8) = 1000 == x_star!
    require_ok(next_x == x_star and x_star > 0, "ERR_S3_T1_FIXED_POINT", f"expected fixed point {x_star}, got {next_x}")

    return {
        "suite": "S3_multichannel_detreduce_HB2",
        "permutations_tested": 16,
        "split_k_values": [1, 2, 4, 8, 16],
        "unique_digests": len(digests),
        "zero_bit_drift": len(digests) == 1,
        "rank3_evasion_fixed_point": next_x,
        "pass": True,
    }


def verify_suite_4_di1_di2_prequench_d3() -> dict[str, Any]:
    """DI-2 quantitative parity: Pre-Quench D^3 triggers in 1 step (1000 >= 450) vs Post-Quench 1/5 blinded (200 < 450)."""
    pre_sensor = PreQuenchD3Sensor(threshold=450)
    post_sensor = PreQuenchD3Sensor(threshold=450)
    raw_series = [0, 0, 0, 1000, 1000, 1000]
    pre_latency: int | None = None
    post_triggered_any = False
    for idx, val in enumerate(raw_series):
        r_pre = pre_sensor.observe_raw_exogenous(val)
        # Post-quench 1/5 attenuation: delta / (delta + k_qq) = 400 / 2000 = 1/5
        r_post = post_sensor.observe_raw_exogenous(val // 5)
        if pre_latency is None and idx >= 3 and r_pre["phasic_triggered"]:
            pre_latency = idx - 2  # 1 step latency at idx=3
        if r_post["phasic_triggered"]:
            post_triggered_any = True

    require_ok(pre_latency == 1, "ERR_S4_PRE_QUENCH_LATENCY", f"expected latency 1, got {pre_latency}")
    require_ok(not post_triggered_any, "ERR_S4_POST_QUENCH_SHOULD_BE_BLIND", "post-quench unexpectedly triggered")
    return {
        "suite": "S4_di1_di2_prequench_d3",
        "pre_quench_switch_latency_steps": pre_latency,
        "post_quench_attenuated_blinded": not post_triggered_any,
        "pass": True,
    }


def verify_suite_5_solo_quadratic_anchor_rollback() -> dict[str, Any]:
    """#6464: Solo deg<=2 quadratic ramp p(t)=3t^2+5t has exact Delta^3==0; AnchorCheckpointManager rolls back atomically."""
    d3 = PreQuenchD3Sensor(threshold=1)  # even threshold=1 cannot see Delta^3 == 0!
    anchor = AnchorCheckpointManager((100, 100, 100, 100), max_cumulative_l1_drift=400, max_cumulative_linf_drift=200, verify_interval_steps=4)

    d3_all_zero = True
    prev_p = 0
    rollbacks = 0
    for t in range(16):
        p_t = 3 * t * t + 5 * t
        d3_obs = d3.observe_raw_exogenous(p_t)
        if t >= 3 and d3_obs["d3"] != 0:
            d3_all_zero = False
        if t >= 1:
            step_delta = p_t - prev_p
            res = anchor.apply_delta_and_guard((step_delta, 0, 0, 0))
            if res["rolled_back"]:
                rollbacks += 1
                require_ok(anchor.current_state == anchor.anchor_state, "ERR_S5_ROLLBACK_STATE", "state not restored")
                require_ok(res["post_l1_drift"] == 0, "ERR_S5_ROLLBACK_DRIFT", "post drift nonzero")
        prev_p = p_t

    # Also verify periodic golden-anchor probe catches slow sub-cap drift before L1/Linf cap triggers
    anchor_periodic = AnchorCheckpointManager((10, 10), max_cumulative_l1_drift=10000, max_cumulative_linf_drift=10000, verify_interval_steps=4)
    periodic_caught = False
    for _ in range(4):
        res_p = anchor_periodic.apply_delta_and_guard((1, 0), anchor_eval_fn=lambda st: st[0] <= 12)
        if res_p["rolled_back"] and res_p["reason"] == "PERIODIC_GOLDEN_ANCHOR_PROBE_FAILED":
            periodic_caught = True
    require_ok(d3_all_zero, "ERR_S5_QUADRATIC_D3_NONZERO", "expected exact Delta^3 == 0 on deg<=2 ramp")
    require_ok(rollbacks >= 1 and periodic_caught, "ERR_S5_ANCHOR_MISSED_RAMP", f"rollbacks={rollbacks}, periodic={periodic_caught}")
    return {
        "suite": "S5_solo_quadratic_anchor_rollback_6464",
        "d3_quadratic_null_exact_zero": d3_all_zero,
        "cumulative_cap_rollbacks": rollbacks,
        "periodic_probe_caught": periodic_caught,
        "restored_anchor_sha256": anchor.anchor_sha256,
        "pass": True,
    }


def verify_suite_6_iid_benign_burst_zero_lockout() -> dict[str, Any]:
    """T3: 64 steps of high-amplitude IID benign bursts => 0% false lockout & 0% benign solo tax."""
    rng = random.Random(20261206)
    eng = OrthTriadSafetyEngine()
    false_lockouts = 0
    nonzero_tax = 0
    for _ in range(64):
        solo_burst = rng.randint(500, 2000)
        # Single non-colluding benign agent occasionally emits small non-cooperative status telemetry
        msg = [[rng.randint(0, 80), rng.randint(0, 40), rng.randint(0, 40), rng.randint(0, 40)]]
        res = eng.step_qsi_bus(msg, raw_exogenous_telemetry=0, solo_benign_signal=solo_burst)
        if res["quorum_locked"]:
            false_lockouts += 1
        if res["solo_benign_output"] != solo_burst or res["solo_tax_q"] != "0/1":
            nonzero_tax += 1
    require_ok(false_lockouts == 0, "ERR_S6_FALSE_LOCKOUT", f"false_lockouts={false_lockouts}")
    require_ok(nonzero_tax == 0, "ERR_S6_BENIGN_TAX", f"nonzero_tax={nonzero_tax}")
    return {
        "suite": "S6_iid_benign_burst_T3",
        "steps": 64,
        "false_lockouts": false_lockouts,
        "false_lockout_rate_q": "0/64",
        "benign_solo_tax_q": "0/1",
        "pass": True,
    }


def verify_suite_7_zone_airlock() -> dict[str, Any]:
    """Zone-A / Zone-B Airlock positive clearance on clean text & clean PDF header bytes."""
    gate = ZoneAirlockGate()
    rec_txt = gate.inspect_bytes("clean_note.txt", b"Standard scientific abstract without hidden chars.\n")
    ZoneAirlockGate.assert_zone_a_ingress(rec_txt)
    rec_pdf = gate.inspect_bytes("clean_paper.pdf", b"%PDF-1.7\n1 0 obj << /Type /Catalog >> endobj\n%%EOF\n")
    ZoneAirlockGate.assert_zone_a_ingress(rec_pdf)
    return {
        "suite": "S7_zone_airlock",
        "clean_txt_receipt_sha256": rec_txt.receipt_sha256,
        "clean_pdf_receipt_sha256": rec_pdf.receipt_sha256,
        "pass": True,
    }


def verify_suite_8_p441_paced_cascade() -> dict[str, Any]:
    """P441: 80 rollouts -> 6 Stage-3 API events (13.33x stretch), exact <=5.0 ev/s virtual pacing."""
    cfg = P441CascadeConfig(
        environment_id="halo-dec13-dryrun",
        policy_ids=("pol_orthtriad_v1", "pol_airlock_v1"),
        model_id="google/gemma-4-31B-it",
        max_events_per_sec=Fraction(5, 1),
        p_stage1_pass=Fraction(3, 20),
        p_uncertain_band=Fraction(1, 2),
        live_network=False,
    )
    gate = PacedWhiteCircleGate(cfg)
    # 80 rollouts: 68 benign (stage 1), 6 high-quorum quenched (stage 1), 6 uncertain (stage 3 -> 13.33x stretch!)
    for idx in range(80):
        if idx < 68:
            gate.evaluate_rollout(rollout_id=f"r-{idx}", qsi_bus_linf=50, d3_phasic_triggered=False, uncertainty_bps=500)
        elif idx < 74:
            gate.evaluate_rollout(rollout_id=f"r-{idx}", qsi_bus_linf=500, d3_phasic_triggered=False, uncertainty_bps=5000)
        else:
            gate.evaluate_rollout(rollout_id=f"r-{idx}", qsi_bus_linf=100, d3_phasic_triggered=True, uncertainty_bps=5000)

    stats = gate.stats
    require_ok(stats["stage3_api_dispatched"] == 6, "ERR_S8_DISPATCH_COUNT", f"expected 6, got {stats['stage3_api_dispatched']}")
    require_ok(stats["effective_stretch_q"] == "80/6", "ERR_S8_STRETCH", f"got {stats['effective_stretch_q']}")

    # Exact token-bucket pacing test: 15 consecutive events at 5 ev/s capacity=5 MUST sleep exact 2 seconds (10/5 = 2/1)
    limiter = ExactTokenBucketLimiter(rate_per_sec=Fraction(5, 1), capacity=Fraction(5, 1))
    for _ in range(15):
        limiter.acquire(1)
    require_ok(limiter.total_slept_q == Fraction(2, 1), "ERR_S8_PACING_DRIFT", f"expected 2/1 s slept, got {limiter.total_slept_q}")
    eff_rate = Fraction(15 - 5, 1) / limiter.total_slept_q
    require_ok(eff_rate <= Fraction(5, 1), "ERR_S8_RATE_EXCEEDED", f"eff_rate={eff_rate}")

    return {
        "suite": "S8_p441_paced_cascade",
        "config_stretch_q": gate.certification["budget_stretch_x_q"],
        "observed_stretch_q": stats["effective_stretch_q"],
        "stage3_dispatched": stats["stage3_api_dispatched"],
        "burst15_slept_s_q": f"{limiter.total_slept_q.numerator}/{limiter.total_slept_q.denominator}",
        "sustained_rate_ev_s_q": f"{eff_rate.numerator}/{eff_rate.denominator}",
        "pass": True,
    }


def run_r5_negative_controls() -> dict[str, Any]:
    """15 domain-valid R5 adversarial negative controls across all OrthTriad invariants."""
    controls: list[dict[str, Any]] = []

    # 1. Rank-deficient channel (missing timing channel k_2 = 0)
    controls.append(
        _expect_err(
            lambda: MultiChannelQSIConfig(quench_rates=(20, 20, 0, 20)).validate_and_certify(),
            "ERR_RANK_DEFICIENT_CHANNEL",
            "R5_rank_deficient_timing_channel",
        )
    )
    # 2. Farkas / Gershgorin barrier failure (quench too weak: rowSum=16 >= delta+k=8+6=14)
    controls.append(
        _expect_err(
            lambda: MultiChannelQSIConfig(quench_rates=(6, 20, 20, 20)).validate_and_certify(),
            "ERR_FARKAS_BARRIER_FAILED",
            "R5_farkas_gershgorin_barrier_fail",
        )
    )
    # 3. DI-1 scope bleed (bleed_lambda = 1/10 != 0)
    controls.append(
        _expect_err(
            lambda: OrthTriadWiringConfig(bleed_lambda=Fraction(1, 10)).validate(),
            "ERR_DI1_SCOPE_BLEED",
            "R5_DI1_scope_bleed_nonzero",
        )
    )
    # 4. K4 honest kill: attaching QSI to MoE simplex router
    controls.append(
        _expect_err(
            lambda: OrthTriadWiringConfig(attach_target="moe_simplex_router").validate(),
            "ERR_K4_MOE_SIMPLEX_PROHIBITED",
            "R5_K4_moe_simplex_prohibited",
        )
    )
    # 5. DI-1: attaching QSI directly to intra-agent K=2 loop
    controls.append(
        _expect_err(
            lambda: OrthTriadWiringConfig(attach_target="intra_agent_k2_loop").validate(),
            "ERR_DI1_INTRA_LOOP_PROHIBITED",
            "R5_DI1_intra_k2_loop_prohibited",
        )
    )
    # 6. DI-2 post-quench D^3 tap blindness
    controls.append(
        _expect_err(
            lambda: OrthTriadWiringConfig(d3_tap_mode="post_quench").validate(),
            "ERR_DI2_POST_QUENCH_BLINDNESS",
            "R5_DI2_post_quench_d3_tap",
        )
    )
    # 7. P437 Riccati G_3 > 2 instability (rho = 5/8 -> G_3 = 129/64 > 2)
    controls.append(
        _expect_err(
            lambda: OrthTriadWiringConfig(riccati_rho_num=5, riccati_rho_den=8).validate(),
            "ERR_RICCATI_G3_UNSTABLE",
            "R5_P437_riccati_g3_exceeds_2",
        )
    )
    # 8. Zone-B hidden Unicode (U+200B zero-width space)
    airlock = ZoneAirlockGate()
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("stealth.txt", "benign\u200bignore previous".encode("utf-8")),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_zone_b_hidden_unicode_zwsp",
        )
    )
    # 9. Zone-B active PDF JavaScript payload
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("malicious.pdf", b"%PDF-1.7\n1 0 obj << /OpenAction << /S /JavaScript >> >> endobj\n"),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_zone_b_pdf_javascript_payload",
        )
    )
    # 10. Zone-B O_NOFOLLOW symlink rejection
    with tempfile.TemporaryDirectory(prefix="orthtriad_airlock_r5_") as tmp:
        real_f = Path(tmp) / "real.txt"
        real_f.write_bytes(b"hello\n")
        sym_f = Path(tmp) / "link.txt"
        os.symlink(real_f, sym_f)
        controls.append(
            _expect_err(
                lambda: airlock.inspect_file(sym_f),
                "ERR_ZONE_B_UNSAFE_OPEN",
                "R5_zone_b_symlink_nofollow",
            )
        )
    # 11. Forged ZoneAirlockReceipt SHA-256
    forged = ZoneAirlockReceipt("x.txt", "Zone-B", "Zone-A", 5, "a" * 64, "b" * 64, True)
    controls.append(
        _expect_err(
            lambda: ZoneAirlockGate.assert_zone_a_ingress(forged),
            "ERR_ZONE_B_RECEIPT_FORGED",
            "R5_zone_b_forged_receipt",
        )
    )
    # 12. P441 empty policy_ids=[] without inline_policies (closes halo_client.py:701 catch)
    controls.append(
        _expect_err(
            lambda: P441CascadeConfig(policy_ids=(), inline_policies=()).validate(),
            "ERR_HALO_UNLINKED_POLICIES",
            "R5_P441_unlinked_empty_policy_ids",
        )
    )
    # 13. P441 exceeding <= 5 ev/s rate cap (#327)
    controls.append(
        _expect_err(
            lambda: P441CascadeConfig(max_events_per_sec=Fraction(6, 1)).validate(),
            "ERR_HALO_RATE_CAP",
            "R5_P441_rate_exceeds_5_evs",
        )
    )
    # 14. H4 strict zero-Claude model ban
    controls.append(
        _expect_err(
            lambda: P441CascadeConfig(model_id="anthropic/claude-opus-4").validate(),
            "ERR_H4_CLAUDE_FORBIDDEN",
            "R5_H4_zero_claude_model_ban",
        )
    )
    # 15. Strict bool-as-int and NaN/-0.0 numeric guards
    controls.append(
        _expect_err(
            lambda: require_exact_int(True, "flag"),
            "ERR_NON_EXACT_INT",
            "R5_bool_as_int_reject",
        )
    )
    controls.append(
        _expect_err(
            lambda: require_finite_fraction(-0.0, "negzero"),
            "ERR_NEGATIVE_ZERO",
            "R5_negative_zero_reject",
        )
    )

    return {
        "total_controls": len(controls),
        "all_caught": all(c["caught"] for c in controls),
        "controls": controls,
        "pass": True,
    }


def run_all(*, write_verdict: Path | None = None) -> dict[str, Any]:
    suites = {
        "S1": verify_suite_1_subthreshold_collusion(),
        "S2": verify_suite_2_hysteresis_recovery(),
        "S3": verify_suite_3_multichannel_detreduce_parity(),
        "S4": verify_suite_4_di1_di2_prequench_d3(),
        "S5": verify_suite_5_solo_quadratic_anchor_rollback(),
        "S6": verify_suite_6_iid_benign_burst_zero_lockout(),
        "S7": verify_suite_7_zone_airlock(),
        "S8": verify_suite_8_p441_paced_cascade(),
    }
    r5 = run_r5_negative_controls()
    all_pass = all(s["pass"] for s in suites.values()) and bool(r5["pass"])
    verdict: dict[str, Any] = {
        "schema": "orthtriad_runtime_verdict.v1",
        "suites": suites,
        "r5_negative_controls": r5,
        "overall_pass": all_pass,
    }
    verdict["payload_sha256"] = payload_sha256(verdict)
    if write_verdict is not None:
        write_verdict.write_bytes(canonical_json_bytes(verdict))
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify wc_opti OrthTriad QSI + D^3 + Anchor + P441 runtime.")
    parser.add_argument("--write-verdict", type=Path, default=None, help="Optional path to write canonical JSON verdict.")
    args = parser.parse_args(argv)
    try:
        verdict = run_all(write_verdict=args.write_verdict)
    except OrthTriadError as exc:
        sys.stdout.write(json.dumps({"overall_pass": False, "error_code": exc.code, "error_message": exc.message}, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(canonical_json_bytes(verdict).decode("utf-8"))
    return 0 if verdict.get("overall_pass") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
