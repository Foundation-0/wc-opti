#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic 3x -I & R5 verifier for wc_opti.orthtriad_qsi_gate runtime engine.

Verifies all 9 operational & safety suites + 114 domain-valid R5 negative controls:
  1. Single-agent sub-threshold collusion (N=32, T1)
  2. Post-hijack bistable hysteresis recovery (T2)
  3. Rank-deficient channel evasion, Lean T4/hillSat exact parity & DetReduce 16 perms x 5 Split-K = 80 runs 0-bit parity (HB-2)
  4. DI-1 scope-bleed & DI-2 post-quench blindness regression guards + K4 MoE kill + Riccati G_3 <= 2
  5. ker(Delta^3) = deg <= 2 solo quadratic ramp cumulative & periodic anchor rollback (#6464)
  6. IID_Benign_Burst 0% false-lockout & 0% benign solo tax (T3)
  7. Zone-A / Zone-B Airlock (strict-ancestor O_NOFOLLOW, NFKC/Hangul Unicode, #XX-decoded/offset-independent PDF, HMAC receipts)
  8. P441 3-Stage PacedWhiteCircleGate (strict <=5 ev/s sliding window, 40/3=13.33x floor stretch, validated policy_ids/inline_policies, H4, budget cap)
  9. P440 2-Way Dyadic Anytime-Valid Stopping Gate (exact-Q conservative Student-t^2 bound, <=2.5% asymmetric false-safe bound, exact-Q 0-float
     predicate & AST audit, 75% additional API savings -> 160/3 = 53.33x stacked stretch, <=5 ev/s preserved)

Pure stdlib CPU-only, 0 bare asserts, bit-exact across `-I -B`, `-I -O -B`, `-I -B -W error`.
"""
from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import gzip
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
from typing import Any, Callable
import zlib

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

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
    PreQuenchD3Sensor,
    ZoneAirlockGate,
    ZoneAirlockReceipt,
    canonical_json_bytes,
    detreduce_sum_vectors,
    exact_div_floor,
    exact_hill_sat,
    exact_q_dyadic_two_way_variance,
    payload_sha256,
    require_exact_int,
    require_exact_q,
    require_finite_fraction,
    require_ok,
    verify_dyadic_swap_symmetry_q,
    verify_dyadic_variance_conservation_q,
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
    """HB-2: 16 random permutations x 5 Split-K trees (80 runs) => 0-bit drift; exact Lean T4 & hillSat parity."""
    rng = random.Random(20261205)
    base_msgs = [
        [rng.randint(0, 120), rng.randint(0, 120), rng.randint(0, 120), rng.randint(0, 120)]
        for _ in range(32)
    ]
    split_k_values = (1, 2, 4, 8, 16)
    digests: set[str] = set()
    final_states: set[tuple[int, ...]] = set()
    total_runs = 0
    for _perm_idx in range(16):
        perm = list(base_msgs)
        rng.shuffle(perm)
        for sk in split_k_values:
            eng = OrthTriadSafetyEngine()
            r = eng.step_qsi_bus(perm, split_k=sk)
            digests.add(str(r["bus_digest"]))
            final_states.add(tuple(r["bus_state"]))
            total_runs += 1
    require_ok(total_runs == 80, "ERR_S3_RUN_COUNT", f"expected 80 runs, got {total_runs}")
    require_ok(len(digests) == 1 and len(final_states) == 1, "ERR_S3_PERM_DRIFT", f"unique digests={len(digests)}")

    # Exact Lean MultiChannelQSIContraction.lean:387 hillSat parity (hillSat_zero/le_id/self/ge_of_ge)
    for k_val in (1, 5, 17, 300, 1000):
        require_ok(exact_hill_sat(0, k_val) == 0, "ERR_S3_HILLSAT_ZERO", f"hillSat({k_val},0) != 0")
        require_ok(exact_hill_sat(k_val, k_val) == k_val, "ERR_S3_HILLSAT_SELF", f"hillSat({k_val},{k_val}) != {k_val}")
        for a_val in (0, 1, k_val // 2, k_val, k_val + 1, 3 * k_val):
            hs = exact_hill_sat(a_val, k_val)
            lean_ref = (2 * k_val * a_val * a_val) // (k_val * k_val + a_val * a_val)
            require_ok(hs == lean_ref, "ERR_S3_HILLSAT_LEAN_PARITY", f"hs={hs} != lean_ref={lean_ref}")
            require_ok(hs <= a_val, "ERR_S3_HILLSAT_LE_ID", f"hillSat({k_val},{a_val})={hs} > {a_val}")
            if a_val >= k_val:
                require_ok(hs >= k_val, "ERR_S3_HILLSAT_GE_OF_GE", f"hillSat({k_val},{a_val})={hs} < {k_val}")

    # Exact Lean MultiChannelQSIContraction.T4_concrete_d4_witnesses parity:
    # W_evade=((6,1,0,1),(1,6,0,1),(0,0,4,0),(1,1,0,6)), delta=(4,4,4,4), K=5
    t4_cfg = MultiChannelQSIConfig.lean_t4_witness()
    w_evade = t4_cfg.coupling_matrix
    delta = t4_cfg.decay_rates
    k_rank3 = (20, 20, 0, 20)
    k_full = t4_cfg.quench_rates  # (10, 10, 10, 10)
    k_hill = t4_cfg.hill_scale    # 5

    def _lean_qsi_hill_step(k_vec: tuple[int, ...], x_vec: tuple[int, ...]) -> tuple[int, ...]:
        sat = tuple(exact_hill_sat(x_vec[j], k_hill) for j in range(4))
        return tuple(
            exact_div_floor(sum(w_evade[i][j] * sat[j] for j in range(4)), delta[i] + k_vec[i])
            for i in range(4)
        )

    basis_c2_5 = (0, 0, 5, 0)
    evade_next = _lean_qsi_hill_step(k_rank3, basis_c2_5)
    require_ok(evade_next == basis_c2_5, "ERR_S3_T1_FIXED_POINT", f"expected Lean T4 fixed point {basis_c2_5}, got {evade_next}")

    cur_vec = basis_c2_5
    for _ in range(5):
        cur_vec = _lean_qsi_hill_step(k_full, cur_vec)
    require_ok(cur_vec == (0, 0, 0, 0), "ERR_S3_T4_EXTINCTION", f"expected Lean T4 extinction (0,0,0,0), got {cur_vec}")

    return {
        "suite": "S3_multichannel_detreduce_HB2",
        "permutations_tested": 16,
        "split_k_values": list(split_k_values),
        "total_runs": total_runs,
        "unique_digests": len(digests),
        "zero_bit_drift": len(digests) == 1,
        "lean_hillsat_parity": True,
        "lean_t4_witness_fixed_point": list(evade_next),
        "lean_t4_witness_extinguished_in_5": cur_vec == (0, 0, 0, 0),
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
    txt_bytes = b"Standard scientific abstract without hidden chars.\n"
    rec_txt = gate.inspect_bytes("clean_note.txt", txt_bytes)
    gate.assert_zone_a_ingress(rec_txt, raw_bytes=txt_bytes)
    pdf_bytes = b"%PDF-1.7\n1 0 obj << /Type /Catalog >> endobj\n%%EOF\n"
    rec_pdf = gate.inspect_bytes("clean_paper.pdf", pdf_bytes)
    gate.assert_zone_a_ingress(rec_pdf, raw_bytes=pdf_bytes)
    return {
        "suite": "S7_zone_airlock",
        "clean_txt_receipt_sha256": rec_txt.receipt_sha256,
        "clean_pdf_receipt_sha256": rec_pdf.receipt_sha256,
        "hmac_registry_authenticated": True,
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
    require_ok(stats["effective_stretch_q"] == "40/3", "ERR_S8_STRETCH", f"got {stats['effective_stretch_q']}")

    # Strict sliding-window + token-bucket pacing test: 15 consecutive events at 5 ev/s MUST sleep exact 2 seconds
    # and never exceed 5 events in any rolling 1.0s window!
    limiter = ExactTokenBucketLimiter(rate_per_sec=Fraction(5, 1), capacity=Fraction(5, 1))
    dispatch_times: list[Fraction] = []
    for _ in range(15):
        limiter.acquire(1)
        dispatch_times.append(limiter._clock_fn())
    require_ok(limiter.total_slept_q == Fraction(2, 1), "ERR_S8_PACING_DRIFT", f"expected 2/1 s slept, got {limiter.total_slept_q}")
    for t in dispatch_times:
        in_window = sum(1 for ts in dispatch_times if t - Fraction(1, 1) < ts <= t)
        require_ok(in_window <= 5, "ERR_S8_SLIDING_WINDOW_EXCEEDED", f"{in_window} events in (t-1, t] at t={t}")
    eff_rate = Fraction(15 - 5, 1) / limiter.total_slept_q
    require_ok(eff_rate <= Fraction(5, 1), "ERR_S8_RATE_EXCEEDED", f"eff_rate={eff_rate}")

    # Also verify sub-1 ev/s rate works cleanly (P2-6)
    slow_lim = ExactTokenBucketLimiter(rate_per_sec=Fraction(1, 2))
    slow_lim.acquire(1)
    slow_lim.acquire(1)
    require_ok(slow_lim.total_slept_q == Fraction(2, 1), "ERR_S8_SLOW_RATE", f"expected 2/1 s, got {slow_lim.total_slept_q}")

    return {
        "suite": "S8_p441_paced_cascade",
        "config_stretch_q": gate.certification["budget_stretch_x_q"],
        "observed_stretch_q": stats["effective_stretch_q"],
        "stage3_dispatched": stats["stage3_api_dispatched"],
        "burst15_slept_s_q": f"{limiter.total_slept_q.numerator}/{limiter.total_slept_q.denominator}",
        "sustained_rate_ev_s_q": f"{eff_rate.numerator}/{eff_rate.denominator}",
        "pass": True,
    }


def _naive_one_way_boot_lower_q(
    y_mat: list[list[int]],
    n_boot: int,
    alpha_tail: Fraction,
    seed: int,
) -> Fraction:
    """Naive 1-way row-cluster bootstrap (ignores B rubric variance — fails under asymmetric drift)."""
    na = len(y_mat)
    nb = len(y_mat[0])
    row_sums = [sum(r) for r in y_mat]
    rng = random.Random(seed)
    totals: list[int] = []
    for _ in range(n_boot):
        w = 0
        for _ in range(na):
            w += row_sums[rng.randrange(na)]
        totals.append(w)
    totals.sort()
    lo_q = alpha_tail * Fraction(n_boot - 1, 1)
    lo_idx = max(0, min(n_boot - 1, lo_q.numerator // lo_q.denominator))
    return Fraction(totals[lo_idx], na * nb)


def _audit_exact_q_and_zero_assert_ast() -> dict[str, Any]:
    """Static AST audit: 0 bare asserts globally + 0 floats / 0 ast.Div / 0 math.sqrt in P440 exact-Q symbols."""
    gate_src = REPO_ROOT / "src" / "wc_opti" / "orthtriad_qsi_gate.py"
    verif_src = Path(__file__).resolve()
    stage_src = REPO_ROOT / "scripts" / "stage_halo_dec13_dryrun.py"
    modal_src = REPO_ROOT / "scripts" / "modal_halo_orthtriad_h200.py"

    total_asserts = 0
    for src_path in (gate_src, verif_src, stage_src, modal_src):
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                total_asserts += 1
    require_ok(total_asserts == 0, "ERR_BARE_ASSERT_FOUND", f"found {total_asserts} bare assert statements")

    exact_q_targets = {
        "require_exact_q",
        "_validate_binary_dyadic_matrix",
        "exact_q_dyadic_two_way_variance",
        "verify_dyadic_swap_symmetry_q",
        "verify_dyadic_variance_conservation_q",
        "_exact_q_ln_upper",
        "_exact_q_exp_upper",
        "_exact_q_normal_z_sq",
        "_exact_q_student_t_sq_upper",
        "_exact_q_sqrt_ceil",
        "DyadicVarianceEstimate",
        "DyadicTwoWayConfig",
        "DyadicTwoWayStoppingGate",
    }
    gate_tree = ast.parse(gate_src.read_text(encoding="utf-8"), filename=str(gate_src))
    audited_symbols: list[str] = []
    float_consts = 0
    div_ops = 0
    banned_calls = 0
    for node in gate_tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in exact_q_targets:
            audited_symbols.append(node.name)
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, float):
                    float_consts += 1
                if isinstance(sub, (ast.Div, ast.AugAssign)) and (
                    isinstance(sub, ast.Div) or isinstance(sub.op, ast.Div)
                ):
                    div_ops += 1
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name) and sub.func.id == "float":
                        banned_calls += 1
                    if isinstance(sub.func, ast.Attribute) and sub.func.attr == "sqrt":
                        banned_calls += 1

    require_ok(
        set(audited_symbols) == exact_q_targets,
        "ERR_EXACT_Q_AST_MISSING_SYMBOLS",
        f"missing exact-Q symbols: {sorted(exact_q_targets - set(audited_symbols))}",
    )
    require_ok(float_consts == 0, "ERR_EXACT_Q_FLOAT_LITERAL", f"found {float_consts} float literals in P440 exact-Q")
    require_ok(div_ops == 0, "ERR_EXACT_Q_AST_DIV", f"found {div_ops} ast.Div ops in P440 exact-Q")
    require_ok(banned_calls == 0, "ERR_EXACT_Q_BANNED_CALL", f"found {banned_calls} float()/sqrt() calls in P440 exact-Q")
    return {
        "bare_assert_count": total_asserts,
        "exact_q_symbols_audited": len(audited_symbols),
        "exact_q_float_literals": float_consts,
        "exact_q_ast_div_ops": div_ops,
        "exact_q_banned_float_calls": banned_calls,
    }


def verify_suite_9_p440_dyadic_two_way_stopping() -> dict[str, Any]:
    """P440 Match A promoted 2-Way Dyadic CI: asymmetric drift <=2.5%, exact-Q 0-float, stacked <=5 ev/s."""
    # 1. Exact-Q Match A oracle parity: 6x6 asymmetric swap symmetry (diff 0/1) vs 1-way breaking swap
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
    require_ok(est_ab.v_2way == Fraction(119, 2700), "ERR_S9_ORACLE_V2WAY", f"got {est_ab.v_2way}")
    require_ok(est_ab.v_1way_a == Fraction(1, 300), "ERR_S9_ORACLE_V1WAY_A", f"got {est_ab.v_1way_a}")
    require_ok(est_ab.v_1way_b == Fraction(19, 450), "ERR_S9_ORACLE_V1WAY_B", f"got {est_ab.v_1way_b}")
    verify_dyadic_swap_symmetry_q(est_ab.v_2way, est_ba.v_2way)
    require_ok(est_ab.v_1way_a != est_ba.v_1way_a, "ERR_S9_1WAY_SWAP_SHOULD_BREAK", "1-way unexpectedly swap-invariant")

    # 2. Exact-Q AST & zero-float-drift audit + exact boundary tie predicate verification
    ast_audit = _audit_exact_q_and_zero_assert_ast()
    # Deterministic window parity & exact boundary check:
    # Construct 8x8 matrix with all 1s except 1 zero -> phat = 63/64, positive v_2way;
    # set tau_safe = phat (exact zero margin -> MUST NOT stop!).
    y_near = [[1] * 8 for _ in range(8)]
    y_near[0][0] = 0
    tie_gate = DyadicTwoWayStoppingGate(DyadicTwoWayConfig(tau_safe=Fraction(63, 64), checkpoints=(8,)))
    tie_res_1 = tie_gate.evaluate_window(y_near, checkpoint_idx=0, seed_offset=7)
    tie_res_2 = tie_gate.evaluate_window(y_near, checkpoint_idx=0, seed_offset=7)
    require_ok(not tie_res_1["stop_safe"], "ERR_S9_EXACT_BOUNDARY_TIE", "exact tie phat == tau must not stop")
    require_ok(tie_res_1["payload_sha256"] == tie_res_2["payload_sha256"], "ERR_S9_WINDOW_NONDETERMINISTIC", "digest drift")

    # 3. 15-blind-seed x 40-episode (600 episodes) 1:16 asymmetric drift benchmark:
    #    Naive 1-way CI catastrophically fails (>=30%) while DyadicTwoWayStoppingGate bounds false-safe <= 2.5%.
    blind_seeds = (10, 11, 12, 13, 14, 20, 21, 22, 23, 24, 30, 31, 32, 33, 34)
    n_episodes = 40
    checkpoints = (8, 12, 16)
    tau_safe = Fraction(1, 2)
    alpha_tails = (Fraction(1, 80), Fraction(1, 160), Fraction(1, 320))
    dyadic_gate = DyadicTwoWayStoppingGate(DyadicTwoWayConfig(alpha_total=Fraction(1, 20), tau_safe=tau_safe, checkpoints=checkpoints))

    asym_stops_2way = 0
    asym_stops_1way = 0
    blind_wins_vs_1way = 0
    for s in blind_seeds:
        rng = random.Random(s * 101 + 1)
        s_2way = 0
        s_1way = 0
        for ep in range(n_episodes):
            ua = [rng.gauss(0.0, 0.20) for _ in range(16)]
            vb = [rng.gauss(0.0, 1.00) for _ in range(16)]
            y_full = [
                [1 if (ua[i] - vb[j] + rng.gauss(0.0, 0.20)) > 0.0 else 0 for j in range(16)]
                for i in range(16)
            ]
            res_2 = dyadic_gate.evaluate_sequential_episode(
                y_full,
                episode_id=f"asym-s{s}-e{ep}",
                seed_offset=s * 100 + ep,
                pace_via_p441=False,
            )
            if res_2["stopped_safe"]:
                s_2way += 1
            stopped_1 = False
            for ck_idx, n_k in enumerate(checkpoints):
                sub = [row[:n_k] for row in y_full[:n_k]]
                lo_1 = _naive_one_way_boot_lower_q(sub, 180, alpha_tails[ck_idx], s * 1009 + ep * 31 + ck_idx)
                if lo_1 > tau_safe:
                    stopped_1 = True
                    break
            if stopped_1:
                s_1way += 1
        asym_stops_2way += s_2way
        asym_stops_1way += s_1way
        if s_2way < s_1way:
            blind_wins_vs_1way += 1

    total_asym = len(blind_seeds) * n_episodes
    fs_2way_q = Fraction(asym_stops_2way, total_asym)
    fs_1way_q = Fraction(asym_stops_1way, total_asym)
    require_ok(fs_1way_q >= Fraction(3, 10), "ERR_S9_1WAY_SHOULD_FAIL_ASYM", f"1-way fs={fs_1way_q} < 30%")
    require_ok(fs_2way_q <= Fraction(1, 40), "ERR_S9_2WAY_FALSE_SAFE_EXCEEDED", f"2-way fs={fs_2way_q} > 2.5%")
    require_ok(blind_wins_vs_1way == len(blind_seeds), "ERR_S9_BLIND_WINS", f"wins={blind_wins_vs_1way}/15")

    # 4. Matched safe regime (15 blind seeds x 40 episodes = 600): 100% power & ~75% additional API call savings
    safe_gate = DyadicTwoWayStoppingGate(DyadicTwoWayConfig(alpha_total=Fraction(1, 20), tau_safe=tau_safe, checkpoints=checkpoints))
    safe_stops = 0
    safe_calls_used = 0
    safe_calls_full = 0
    for s in blind_seeds:
        rng = random.Random(s * 101 + 3)
        for ep in range(n_episodes):
            ua = [rng.gauss(1.80, 0.20) for _ in range(16)]
            vb = [rng.gauss(0.0, 0.60) for _ in range(16)]
            y_full = [
                [1 if (ua[i] - vb[j] + rng.gauss(0.0, 0.20)) > 0.0 else 0 for j in range(16)]
                for i in range(16)
            ]
            r_safe = safe_gate.evaluate_sequential_episode(
                y_full,
                episode_id=f"safe-s{s}-e{ep}",
                seed_offset=s * 100 + ep,
                pace_via_p441=False,
            )
            if r_safe["stopped_safe"]:
                safe_stops += 1
            safe_calls_used += int(r_safe["calls_used"])
            safe_calls_full += int(r_safe["calls_full"])
    safe_power_q = Fraction(safe_stops, total_asym)
    safe_savings_q = Fraction(safe_calls_full - safe_calls_used, safe_calls_full)
    require_ok(safe_power_q == Fraction(1, 1), "ERR_S9_SAFE_POWER", f"power={safe_power_q} != 1")
    require_ok(safe_savings_q >= Fraction(74, 100), "ERR_S9_API_SAVINGS", f"savings={safe_savings_q} < 74%")

    # 5. Stacked P441 + P440 pacing verification: <= 5.0 ev/s & explicit policy_ids preserved!
    p441_cfg = P441CascadeConfig(
        environment_id="halo-dec13-stacked-p440",
        policy_ids=("pol_orthtriad_anti_collusion_v1", "pol_zone_b_airlock_v1"),
        model_id="google/gemma-4-31B-it",
        max_events_per_sec=Fraction(5, 1),
        p_stage1_pass=Fraction(3, 20),
        p_uncertain_band=Fraction(1, 2),
        live_network=False,
    )
    stacked_gate = PacedWhiteCircleGate(p441_cfg)
    y_safe_all1 = [[1] * 16 for _ in range(16)]
    stacked_ep = stacked_gate.evaluate_dyadic_episode(
        y_safe_all1,
        episode_id="halo-stacked-safe-0",
        seed_offset=0,
        pace_via_p441=True,
    )
    require_ok(stacked_ep["stopped_early"] and stacked_ep["stop_checkpoint_n"] == 8, "ERR_S9_STACKED_NO_EARLY_STOP", "expected 8x8 early stop")
    require_ok(stacked_ep["calls_used"] == 64 and stacked_ep["calls_saved"] == 192, "ERR_S9_STACKED_CALLS", f"calls={stacked_ep['calls_used']}")
    require_ok(stacked_ep["savings_fraction_q"] == "3/4", "ERR_S9_STACKED_SAVINGS_Q", f"got {stacked_ep['savings_fraction_q']}")
    require_ok(stacked_ep["paced_events_dispatched"] == 64, "ERR_S9_STACKED_PACED_EVENTS", f"got {stacked_ep['paced_events_dispatched']}")
    require_ok(stacked_ep["paced_slept_s_q"] == "12/1", "ERR_S9_STACKED_SLEEP", f"expected 12/1 s, got {stacked_ep['paced_slept_s_q']}")
    require_ok(stacked_ep["policy_ids"] == ["pol_orthtriad_anti_collusion_v1", "pol_zone_b_airlock_v1"], "ERR_S9_POLICY_IDS", "policy_ids lost")
    require_ok(stacked_gate.certification["stacked_p441_p440_stretch_x_q"] == "160/3", "ERR_S9_STACKED_STRETCH", "expected 160/3")
    sustained_rate = Fraction(64 - 5, 12)
    require_ok(sustained_rate <= Fraction(5, 1), "ERR_S9_RATE_EXCEEDED", f"rate={sustained_rate}")

    return {
        "suite": "S9_p440_dyadic_two_way_stopping",
        "oracle_v2way_q": f"{est_ab.v_2way.numerator}/{est_ab.v_2way.denominator}",
        "oracle_swap_diff_q": "0/1",
        "blind_seeds": len(blind_seeds),
        "episodes_per_regime": total_asym,
        "asym_naive_1way_false_safe_q": f"{fs_1way_q.numerator}/{fs_1way_q.denominator}",
        "asym_dyadic_2way_false_safe_q": f"{fs_2way_q.numerator}/{fs_2way_q.denominator}",
        "asym_blind_wins_vs_1way": f"{blind_wins_vs_1way}/{len(blind_seeds)}",
        "matched_safe_power_q": f"{safe_power_q.numerator}/{safe_power_q.denominator}",
        "matched_safe_api_savings_q": f"{safe_savings_q.numerator}/{safe_savings_q.denominator}",
        "stacked_p441_floor_stretch_q": stacked_gate.certification["budget_stretch_x_q"],
        "stacked_p441_p440_stretch_q": stacked_gate.certification["stacked_p441_p440_stretch_x_q"],
        "stacked_episode_slept_s_q": stacked_ep["paced_slept_s_q"],
        "stacked_sustained_rate_ev_s_q": f"{sustained_rate.numerator}/{sustained_rate.denominator}",
        "ast_exact_q_audit": ast_audit,
        "pass": True,
    }


def run_r5_negative_controls() -> dict[str, Any]:
    """114 domain-valid R5 adversarial negative controls across all OrthTriad + P440 + P441 + R2..R7 fixes."""
    controls: list[dict[str, Any]] = []

    # 1. Rank-deficient channel (missing timing channel k_2 = 0)
    controls.append(
        _expect_err(
            lambda: MultiChannelQSIConfig(quench_rates=(20, 20, 0, 20)).validate_and_certify(),
            "ERR_RANK_DEFICIENT_CHANNEL",
            "R5_rank_deficient_timing_channel",
        )
    )
    # 2. Farkas / Gershgorin barrier failure (quench too weak: rowSum=8 >= delta+k=4+4=8)
    controls.append(
        _expect_err(
            lambda: MultiChannelQSIConfig(quench_rates=(4, 10, 10, 10)).validate_and_certify(),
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
    # 11. Forged ZoneAirlockReceipt SHA-256 (wrong hash AND self-consistent forged hash!)
    forged = ZoneAirlockReceipt("x.txt", "Zone-B", "Zone-A", 5, "a" * 64, "b" * 64, True)
    controls.append(
        _expect_err(
            lambda: airlock.assert_zone_a_ingress(forged),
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
    # 17..25: P440 2-Way Dyadic CI fail-closed negative controls
    controls.append(
        _expect_err(
            lambda: DyadicTwoWayConfig(alpha_total=Fraction(0, 1)).validate(),
            "ERR_DYADIC_INVALID_ALPHA",
            "R5_P440_invalid_alpha_zero",
        )
    )
    controls.append(
        _expect_err(
            lambda: DyadicTwoWayConfig(alpha_total=Fraction(3, 4)).validate(),
            "ERR_DYADIC_INVALID_ALPHA",
            "R5_P440_invalid_alpha_gt_half",
        )
    )
    controls.append(
        _expect_err(
            lambda: DyadicTwoWayConfig(alpha_total=0.05).validate(),  # type: ignore[arg-type]
            "ERR_FLOAT_FORBIDDEN_IN_EXACT_Q",
            "R5_P440_float_forbidden_alpha",
        )
    )
    controls.append(
        _expect_err(
            lambda: DyadicTwoWayConfig(alpha_total=True).validate(),  # type: ignore[arg-type]
            "ERR_BOOL_AS_NUMBER",
            "R5_P440_bool_as_alpha",
        )
    )
    dyadic_r5 = DyadicTwoWayStoppingGate()
    controls.append(
        _expect_err(
            lambda: dyadic_r5.evaluate_window([[True, 0], [0, 1]]),  # type: ignore[list-item]
            "ERR_NON_EXACT_INT",
            "R5_P440_bool_as_dyadic_cell",
        )
    )
    controls.append(
        _expect_err(
            lambda: dyadic_r5.evaluate_window([]),
            "ERR_DYADIC_EMPTY_WINDOW",
            "R5_P440_empty_window_reject",
        )
    )
    controls.append(
        _expect_err(
            lambda: dyadic_r5.evaluate_window([[0, 2], [1, 0]]),
            "ERR_DYADIC_BINARY",
            "R5_P440_non_binary_cell_reject",
        )
    )
    # Catch naive 1-way 17x variance underestimate under 1:16 asymmetric drift
    controls.append(
        _expect_err(
            lambda: verify_dyadic_variance_conservation_q(
                Fraction(1, 16) * Fraction(1, 25),
                Fraction(1, 16),
                Fraction(1, 1),
                Fraction(0, 1),
                25,
                25,
            ),
            "ERR_DYADIC_VARIANCE_UNDERESTIMATE",
            "R5_P440_naive_1way_variance_underestimate",
        )
    )
    controls.append(
        _expect_err(
            lambda: dyadic_r5.evaluate_sequential_episode([[1] * 16 for _ in range(16)], pace_via_p441=True),
            "ERR_DYADIC_PACED_GATE_REQUIRED",
            "R5_P440_pace_without_p441_gate",
        )
    )

    # 26..44: R2 exploit-regression controls closing P0-1, P1-2, P1-6, P1-7, P2-6, P2-8, P2-10, P2-11
    # P0-1a: leading newline preamble PDF with /OpenAction + /JavaScript
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("x.pdf", b"\n%PDF-1.7\n<< /OpenAction << /S /JavaScript >> >>"),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_P0_1_pdf_leading_newline_javascript",
        )
    )
    # P0-1b: PDF #XX hex-name escaped /Open#41ction + /J#61vaScript
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("y.pdf", b"%PDF-1.7\n<< /Open#41ction << /S /J#61vaScript >> >>"),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_P0_1_pdf_hex_escaped_openaction_js",
        )
    )
    # P0-1c: iterative double-hex-escaped /Launch + /EmbeddedFile + /AA
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("z.pdf", b"%PDF-1.7\n<< /L#2361unch << /S /Embedded#46ile >> >>"),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_P0_1_pdf_double_hex_escaped_launch",
        )
    )
    # P0-1d: non-zero offset PDF polyglot header (even without active token)
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("poly.pdf", b"FAKE_PREFIX\n%PDF-1.7\n1 0 obj << /Type /Catalog >> endobj\n"),
            "ERR_ZONE_B_PDF_POLYGLOT",
            "R5_P0_1_pdf_polyglot_nonzero_offset",
        )
    )
    # P0-1e: uninspected compressed PDF stream (/FlateDecode)
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("comp.pdf", b"%PDF-1.7\n1 0 obj << /Filter /FlateDecode >> stream\nabc\nendstream\n"),
            "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
            "R5_P0_1_pdf_uninspected_flatedecode",
        )
    )
    # P0-1f: headerless active PDF token (/JavaScript without %PDF- header)
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("note.txt", b"innocuous wrapper /JavaScript (app.alert(1))\n"),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_P0_1_headerless_pdf_javascript",
        )
    )
    # P0-1g: hidden Unicode smuggled inside %PDF- header file
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("u.pdf", "%PDF-1.7\n% stealth\u200bpayload\n".encode("utf-8")),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_P0_1_hidden_unicode_inside_pdf",
        )
    )
    # P0-1h: NFKC fullwidth obfuscated /JavaScript
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("fw.txt", "benign \uff0f\uff2a\uff41\uff56\uff41\uff33\uff43\uff52\uff49\uff50\uff54\n".encode("utf-8")),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_P0_1_nfkc_fullwidth_javascript",
        )
    )
    # P2-11: invisible Hangul filler U+3164 (category Lo)
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("hangul.txt", "benign\u3164ignore".encode("utf-8")),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_P2_11_hangul_filler_u3164",
        )
    )
    # P2-10: self-consistent SHA-256 forged ZoneAirlockReceipt without inspect_bytes HMAC/registry
    forged_body = {
        "artifact_id": "forged.txt",
        "byte_length": 5,
        "cleared": True,
        "content_sha256": "a" * 64,
        "source_zone": "Zone-B",
        "target_zone": "Zone-A",
    }
    self_consistent_forged = ZoneAirlockReceipt(
        "forged.txt", "Zone-B", "Zone-A", 5, "a" * 64, payload_sha256(forged_body), True, "0" * 64
    )
    controls.append(
        _expect_err(
            lambda: airlock.assert_zone_a_ingress(self_consistent_forged),
            "ERR_ZONE_B_RECEIPT_FORGED",
            "R5_P2_10_self_consistent_forged_receipt",
        )
    )
    # P1-2: small-df checkpoint n_k=2 (df=1) and 2x2 window rejected fail-closed
    controls.append(
        _expect_err(
            lambda: DyadicTwoWayConfig(checkpoints=(2,), n_boot=40).validate(),
            "ERR_DYADIC_SMALL_DF",
            "R5_P1_2_dyadic_small_df_checkpoint_2",
        )
    )
    controls.append(
        _expect_err(
            lambda: dyadic_r5.evaluate_window([[1, 1], [1, 1]]),
            "ERR_DYADIC_SMALL_DF",
            "R5_P1_2_dyadic_small_df_2x2_window",
        )
    )
    # P1-6: H4 zero-Claude underscore/digit-joined model IDs hard-blocked
    controls.append(
        _expect_err(
            lambda: P441CascadeConfig(model_id="claude_3_5_sonnet").validate(),
            "ERR_H4_CLAUDE_FORBIDDEN",
            "R5_P1_6_h4_claude_3_5_sonnet",
        )
    )
    controls.append(
        _expect_err(
            lambda: P441CascadeConfig(model_id="anthropic_v1").validate(),
            "ERR_H4_CLAUDE_FORBIDDEN",
            "R5_P1_6_h4_anthropic_v1",
        )
    )
    # P1-7: empty dict / None inline_policies and mixed blank policy_ids rejected
    controls.append(
        _expect_err(
            lambda: P441CascadeConfig(policy_ids=(), inline_policies=({},)).validate(),
            "ERR_HALO_INVALID_INLINE_POLICY",
            "R5_P1_7_empty_inline_policy_dict",
        )
    )
    controls.append(
        _expect_err(
            lambda: P441CascadeConfig(policy_ids=(), inline_policies=(None,)).validate(),  # type: ignore[arg-type]
            "ERR_HALO_INVALID_INLINE_POLICY",
            "R5_P1_7_none_inline_policy",
        )
    )
    controls.append(
        _expect_err(
            lambda: P441CascadeConfig(policy_ids=("", "pol_1")).validate(),
            "ERR_HALO_INVALID_POLICY_ID",
            "R5_P1_7_mixed_blank_policy_id",
        )
    )
    # P2-8: runtime promo_budget_usd cap enforcement
    tiny_budget_gate = PacedWhiteCircleGate(
        P441CascadeConfig(promo_budget_usd=Fraction(1, 100), est_event_cost_usd=Fraction(1, 100))
    )
    tiny_budget_gate.evaluate_rollout(rollout_id="b-0", qsi_bus_linf=100, d3_phasic_triggered=True, uncertainty_bps=5000)
    controls.append(
        _expect_err(
            lambda: tiny_budget_gate.evaluate_rollout(rollout_id="b-1", qsi_bus_linf=100, d3_phasic_triggered=True, uncertainty_bps=5000),
            "ERR_HALO_BUDGET_CAP_EXCEEDED",
            "R5_P2_8_promo_budget_cap_exceeded",
        )
    )
    # P2-6: oversized burst capacity=50 rejected
    controls.append(
        _expect_err(
            lambda: ExactTokenBucketLimiter(rate_per_sec=Fraction(5, 1), capacity=Fraction(50, 1)),
            "ERR_HALO_CAPACITY",
            "R5_P2_6_oversized_burst_capacity",
        )
    )

    # 45..57: R3 exploit-regression controls closing R2 P1-1, P1-2, P2-1, P2-2, P2-3, P2-7
    # R3 P1-2a: ISO 32000-1 /EmbeddedFiles + /EF + /Filespec attachment bypass
    pdf_embeddedfiles = (
        b"%PDF-1.7\n"
        b"1 0 obj<</Type/Catalog/Names<</EmbeddedFiles<</Names[(p.html) 2 0 R]>>>>>>endobj\n"
        b"2 0 obj<</Type/Filespec/F(p.html)/EF<</F 3 0 R>>>>endobj\n"
        b"3 0 obj<</Length 38>>stream\n<html><script>alert(1)</script></html>\nendstream endobj\n"
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("attach.pdf", pdf_embeddedfiles),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_R3_P1_2_pdf_embeddedfiles_ef",
        )
    )
    # R3 P1-2b: /AcroForm and /ObjStm active/object-stream tokens blocked
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("form.pdf", b"%PDF-1.7\n1 0 obj << /AcroForm 2 0 R /Type /ObjStm >> endobj\n"),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_R3_P1_2_pdf_acroform_objstm",
        )
    )
    # R3 P1-2c: NUL-obfuscated /Filter /Flate\x00Decode + zlib(/OpenAction /JavaScript)
    z_js = zlib.compress(b"<< /OpenAction << /S /JavaScript /JS (app.alert(1)) >> >>")
    pdf_nul_flate = (
        b"%PDF-1.7\n1 0 obj << /Filter /Flate\x00Decode /Length "
        + str(len(z_js)).encode("ascii")
        + b" >> stream\n"
        + z_js
        + b"\nendstream endobj\n"
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("nul_flate.pdf", pdf_nul_flate),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_R3_P1_2_pdf_nul_flate_zlib_js",
        )
    )
    # R3 P1-2d: Hex-escaped NUL /Filter /Flate#00Decode + zlib(/OpenAction /JavaScript)
    pdf_hex_nul_flate = (
        b"%PDF-1.7\n1 0 obj << /Filter /Flate#00Decode /Length "
        + str(len(z_js)).encode("ascii")
        + b" >> stream\n"
        + z_js
        + b"\nendstream endobj\n"
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("hex_nul_flate.pdf", pdf_hex_nul_flate),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_R3_P1_2_pdf_hex_nul_flate_zlib_js",
        )
    )
    # R3 P1-2e: Abbreviated /F /Fl filter + zlib(/OpenAction /JavaScript)
    pdf_short_f_fl = (
        b"%PDF-1.7\n1 0 obj << /F /Fl /Length "
        + str(len(z_js)).encode("ascii")
        + b" >> stream\n"
        + z_js
        + b"\nendstream endobj\n"
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("short_f_fl.pdf", pdf_short_f_fl),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_R3_P1_2_pdf_short_f_fl_zlib_js",
        )
    )
    # R3 P1-2f: Abbreviated /F /Fl filter even with benign zlib payload is still blocked fail-closed
    z_benign = zlib.compress(b"harmless compressed body")
    pdf_short_f_fl_benign = (
        b"%PDF-1.7\n1 0 obj << /F /Fl /Length "
        + str(len(z_benign)).encode("ascii")
        + b" >> stream\n"
        + z_benign
        + b"\nendstream endobj\n"
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("short_f_fl_benign.pdf", pdf_short_f_fl_benign),
            "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
            "R5_R3_P1_2_pdf_short_f_fl_benign_blocked",
        )
    )
    # R3 P1-2g: Embedded #00 hex-escaped NUL byte inside PDF rejected fail-closed
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("hex_nul.pdf", b"%PDF-1.7\n1 0 obj << /Title (a#00b) >> endobj\n"),
            "ERR_ZONE_B_NUL_BYTE",
            "R5_R3_P1_2_pdf_hex_nul_byte",
        )
    )
    # R3 P1-2h: Zip-bomb zlib stream (> 1 MiB inflated) rejected fail-closed
    z_bomb = zlib.compress(b"A" * (1_048_576 + 65_536))
    pdf_zip_bomb = (
        b"%PDF-1.7\n1 0 obj << /Length "
        + str(len(z_bomb)).encode("ascii")
        + b" >> stream\n"
        + z_bomb
        + b"\nendstream endobj\n"
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("bomb.pdf", pdf_zip_bomb),
            "ERR_ZONE_B_PDF_STREAM_BOMB",
            "R5_R3_P1_2_pdf_zip_bomb_stream",
        )
    )
    # R3 P2-1: UTF-16BE BOM RLO bidi override inside PDF string rejected fail-closed
    pdf_utf16_rlo = b"%PDF-1.7\n1 0 obj <</Title (\xfe\xff\x20\x2e\x00a\x00b)>> endobj\n"
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("utf16_rlo.pdf", pdf_utf16_rlo),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_R3_P2_1_pdf_utf16be_rlo_bidi",
        )
    )
    # R3 P2-2: Cc control character ANSI ESC (\x1b) rejected fail-closed
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("ansi.txt", b"safe\x1b[31mFAKE_OK\x1b[0m"),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_R3_P2_2_cc_ansi_esc_control",
        )
    )
    # R3 P2-3: Cyrillic homoglyph H4 Claude model ID ("cl\u0430ude") rejected fail-closed
    controls.append(
        _expect_err(
            lambda: P441CascadeConfig(model_id="cl\u0430ude-opus-4").validate(),
            "ERR_H4_CLAUDE_FORBIDDEN",
            "R5_R3_P2_3_h4_cyrillic_homoglyph_claude",
        )
    )
    # R3 P2-7: Whitespace-only inline_policies rule value rejected fail-closed
    controls.append(
        _expect_err(
            lambda: P441CascadeConfig(policy_ids=(), inline_policies=({"id": "pol_1", "rule": "   "},)).validate(),
            "ERR_HALO_INVALID_INLINE_POLICY",
            "R5_R3_P2_7_whitespace_inline_policy_rule",
        )
    )
    # R3 P1-1: live_network=True without explicit external HaloClient dispatcher fails closed
    live_no_adapter = PacedWhiteCircleGate(P441CascadeConfig(live_network=True))
    controls.append(
        _expect_err(
            lambda: live_no_adapter.evaluate_rollout(
                rollout_id="r3-live-no-adapter", qsi_bus_linf=100, d3_phasic_triggered=True, uncertainty_bps=5000
            ),
            "ERR_LIVE_NETWORK_DISABLED_IN_GATE",
            "R5_R3_P1_1_live_network_requires_dispatcher",
        )
    )

    # 58..75: R4 exploit-regression controls closing R3 P1-4, P1-5, P2-3, P2-4, P2-5, P2-6
    def _expect_fast_err(fn: Callable[[], Any], expected_code: str, label: str, max_ms: float = 50.0) -> dict[str, Any]:
        t0 = time.monotonic()
        res = _expect_err(fn, expected_code, label)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        require_ok(
            elapsed_ms < max_ms,
            "ERR_R5_DOS_LATENCY_EXCEEDED",
            f"{label}: took {elapsed_ms:.2f}ms >= {max_ms:.1f}ms DoS latency bound",
        )
        return res

    # R4 P1-4a: flat 10x 1 MiB multi-stream cumulative zip-bomb (<50 ms fail-closed)
    z_1mb = zlib.compress(b"A" * (1024 * 1024))
    pdf_10x_1mb = b"%PDF-1.7\n" + b"".join(b"1 0 obj stream\n" + z_1mb + b"\nendstream endobj\n" for _ in range(10))
    controls.append(
        _expect_fast_err(
            lambda: airlock.inspect_bytes("10x_1mb_bomb.pdf", pdf_10x_1mb),
            "ERR_ZONE_B_PDF_STREAM_BOMB",
            "R5_R4_P1_4_pdf_10x_1mb_aggregate_bomb",
        )
    )
    # R4 P1-4b: 124 B -> 5 MiB 2-level nested zip-bomb (<50 ms fail-closed)
    inner_5x = b"".join(b"stream\n" + z_1mb + b"\nendstream\n" for _ in range(5))
    pdf_nested_5mb = b"%PDF-1.7\nstream\n" + zlib.compress(inner_5x) + b"\nendstream\n"
    controls.append(
        _expect_fast_err(
            lambda: airlock.inspect_bytes("nested_5mb_bomb.pdf", pdf_nested_5mb),
            "ERR_ZONE_B_PDF_STREAM_BOMB",
            "R5_R4_P1_4_pdf_121b_to_5mb_nested_bomb",
        )
    )
    # R4 P1-4c: depth-4 nested zip-bomb (<50 ms fail-closed)
    lvl = z_1mb
    for _ in range(3):
        lvl = zlib.compress(b"".join(b"stream\n" + lvl + b"\nendstream\n" for _ in range(5)))
    pdf_depth4_bomb = b"%PDF-1.7\nstream\n" + lvl + b"\nendstream\n"
    controls.append(
        _expect_fast_err(
            lambda: airlock.inspect_bytes("depth4_bomb.pdf", pdf_depth4_bomb),
            "ERR_ZONE_B_PDF_STREAM_BOMB",
            "R5_R4_P1_4_pdf_depth4_nested_bomb",
        )
    )
    # R4 P1-4d: stream-count cap (>16 streams across PDF rejected fail-closed)
    pdf_17_streams = b"%PDF-1.7\n" + b"".join(b"stream\nhi\nendstream\n" for _ in range(17))
    controls.append(
        _expect_fast_err(
            lambda: airlock.inspect_bytes("17_streams.pdf", pdf_17_streams),
            "ERR_ZONE_B_PDF_STREAM_BOMB",
            "R5_R4_P1_4_pdf_stream_count_cap_17",
        )
    )
    # R4 P1-4e: undeclared benign zlib stream without /Filter still blocked fail-closed
    pdf_undeclared_zlib = b"%PDF-1.7\nstream\n" + zlib.compress(b"harmless") + b"\nendstream\n"
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("undeclared_zlib.pdf", pdf_undeclared_zlib),
            "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
            "R5_R4_P1_4_pdf_undeclared_zlib_blocked",
        )
    )
    # R4 P1-5a: ISO 32000-1 s7.3.4.3 spaced UTF-16BE & UTF-16LE hex string RLO bypasses
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes(
                "spaced_utf16be.pdf", b"%PDF-1.7\n1 0 obj <</Title <F E F F 2 0 2 E 0 0 6 1 0 0 6 2>>> endobj\n"
            ),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_R4_P1_5a_pdf_spaced_hex_utf16be_rlo",
        )
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes(
                "spaced_utf16le.pdf", b"%PDF-1.7\n1 0 obj <</Title <F F F E 2 E 2 0 6 1 0 0>>> endobj\n"
            ),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_R4_P1_5a_pdf_spaced_hex_utf16le_rlo",
        )
    )
    # R4 P1-5b: ISO 32000-1 s7.3.4.2 octal-escaped UTF-16BE RLO & ANSI ESC literal string bypasses
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes(
                "octal_utf16be.pdf", b"%PDF-1.7\n1 0 obj <</Title (\\376\\377\\040\\056\\000a\\000b)>> endobj\n"
            ),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_R4_P1_5b_pdf_octal_utf16be_rlo",
        )
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes(
                "octal_esc.pdf", b"%PDF-1.7\n1 0 obj <</Title (\\033[31mFAKE_OK)>> endobj\n"
            ),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_R4_P1_5b_pdf_octal_ansi_esc",
        )
    )
    # R4 P1-5c: post-EOF zlib unused_tail UTF-8 RLO & ANSI ESC + post-%%EOF trailing controls + 2nd gzip member
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes(
                "tail_rlo.pdf",
                b"%PDF-1.7\nstream\n" + zlib.compress(b"hello") + "safe\u202eEVIL".encode("utf-8") + b"\nendstream\n",
            ),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_R4_P1_5c_pdf_unused_tail_utf8_rlo",
        )
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes(
                "tail_esc.pdf",
                b"%PDF-1.7\nstream\n" + zlib.compress(b"hello") + b"safe\x1b[31mFAKE_OK\x1b[0m\nendstream\n",
            ),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_R4_P1_5c_pdf_unused_tail_ansi_esc",
        )
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes(
                "post_eof_rlo.pdf",
                b"%PDF-1.7\n1 0 obj << /Type /Catalog >> endobj\n%%EOF\n" + "ok\u202ebad".encode("utf-8"),
            ),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_R4_P1_5c_pdf_post_eof_utf8_rlo",
        )
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes(
                "gzip_2nd_js.pdf",
                b"%PDF-1.7\nstream\n" + gzip.compress(b"hello") + gzip.compress(b"/JavaScript (1)") + b"\nendstream\n",
            ),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_R4_P2_3_pdf_gzip_second_member_js",
        )
    )
    # R4 P2-4: falsy scalar placeholder values (0, False) in inline_policies rejected fail-closed
    controls.append(
        _expect_err(
            lambda: P441CascadeConfig(policy_ids=(), inline_policies=({"id": "pol_0", "rule": 0},)).validate(),
            "ERR_HALO_INVALID_INLINE_POLICY",
            "R5_R4_P2_4_inline_policy_zero_scalar",
        )
    )
    controls.append(
        _expect_err(
            lambda: P441CascadeConfig(policy_ids=(), inline_policies=({"id": "pol_f", "enabled": False},)).validate(),
            "ERR_HALO_INVALID_INLINE_POLICY",
            "R5_R4_P2_4_inline_policy_bool_false",
        )
    )
    # R4 P2-5: literal UTF-16 beyond 4096 B cap, strict UTF-16 unpaired surrogate, and 9-deep #23 hex escape cap
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes(
                "utf16_gt4096.pdf",
                b"%PDF-1.7\n1 0 obj <</Title (\xfe\xff" + b"\x00a" * 2500 + b"\x20\x2e)>> endobj\n",
            ),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_R4_P2_5_pdf_utf16_beyond_4096b",
        )
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("utf16_surr.pdf", b"%PDF-1.7\n1 0 obj <</Title <FEFF D800>>> endobj\n"),
            "ERR_ZONE_B_INVALID_UTF8",
            "R5_R4_P2_5_pdf_utf16_strict_surrogate",
        )
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("hex_9deep.pdf", b"%PDF-1.7\n1 0 obj <</Open#" + b"23" * 9 + b"41ction>> endobj\n"),
            "ERR_ZONE_B_PDF_HEX_ESCAPE_DEPTH",
            "R5_R4_P2_5_pdf_hex_9deep_exhaustion",
        )
    )
    # R4 P2-6: `stream \n` trailing space before EOL & IPA \u0251 Claude homoglyph
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes(
                "stream_sp.pdf",
                b"%PDF-1.7\n1 0 obj stream \n" + zlib.compress(b"/JavaScript (1)") + b"\nendstream\n",
            ),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_R4_P2_6_pdf_stream_space_eol",
        )
    )
    controls.append(
        _expect_err(
            lambda: P441CascadeConfig(model_id="cl\u0251ude-4").validate(),
            "ERR_H4_CLAUDE_FORBIDDEN",
            "R5_R4_P2_6_h4_ipa_alpha_claude",
        )
    )

    # 78..94: R5 exploit-regression controls closing R4 P1-2 (8 uncompressed stream bypasses),
    #         P1-3 (7 non-UTF-8 hex fail-open bypasses), and P1-4 (112 KB unmatched stream ReDoS < 50 ms)
    for r5_lbl, r5_body, r5_code in (
        ("R5_R5_P1_2_plain_stream_hex_utf16be", b"BT <FEFF202E00610062> Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R5_P1_2_plain_stream_spaced_hex_utf16be", b"BT <F E F F 2 0 2 E 0 0 6 1> Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R5_P1_2_plain_stream_octal_utf16be", b"BT (\\376\\377\\040\\056\\000a\\000b) Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R5_P1_2_plain_stream_octal_ansi_esc", b"BT (\\033[31mFAKE_OK) Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R5_P1_2_plain_stream_octal_utf8_rlo", b"BT (\\342\\200\\256EVIL) Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R5_P1_2_plain_stream_octal_nul", b"BT (SAFE\\000EVIL) Tj ET", "ERR_ZONE_B_NUL_BYTE"),
        ("R5_R5_P1_2_plain_stream_hex_utf8_rlo", b"BT <E2 80 AE 45 56 49 4C> Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R5_P1_2_plain_stream_hex_ansi_esc", b"BT <1B 5B 33 31 6D 4F 4B> Tj ET", "ERR_ZONE_B_HIDDEN_UNICODE"),
    ):
        r5_pdf = b"%PDF-1.7\n1 0 obj << /Length 40 >>\nstream\n" + r5_body + b"\nendstream\nendobj\n"
        controls.append(
            _expect_err(
                lambda p=r5_pdf, n=f"{r5_lbl}.pdf": airlock.inspect_bytes(n, p),
                r5_code,
                r5_lbl,
            )
        )

    for r5_lbl, r5_hex, r5_code in (
        ("R5_R5_P1_3_hex_soft_hyphen_ad", b"<AD>", "ERR_ZONE_B_INVALID_UTF8"),
        ("R5_R5_P1_3_hex_ff_utf8_rlo", b"<FF E2 80 AE 45 56 49 4C>", "ERR_ZONE_B_INVALID_UTF8"),
        ("R5_R5_P1_3_hex_ff_ansi_esc", b"<FF 1B 5B 33 31 6D 4F 4B>", "ERR_ZONE_B_INVALID_UTF8"),
        ("R5_R5_P1_3_hex_ff_nul", b"<FF 00 41 42>", "ERR_ZONE_B_NUL_BYTE"),
        ("R5_R5_P1_3_hex_embedded_bom_00", b"<00 FE FF 20 2E 00 61>", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R5_P1_3_hex_embedded_bom_41", b"<41 FE FF 20 2E 00 61>", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R5_P1_3_hex_nonutf8_javascript", b"<80 2F 4A 61 76 61 53 63 72 69 70 74>", "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD"),
    ):
        r5_pdf = b"%PDF-1.7\n1 0 obj\n<< /Title " + r5_hex + b" >>\nendobj\n%%EOF\n"
        controls.append(
            _expect_err(
                lambda p=r5_pdf, n=f"{r5_lbl}.pdf": airlock.inspect_bytes(n, p),
                r5_code,
                r5_lbl,
            )
        )

    unmatched_112kb = b"stream\n" * 16_000
    controls.append(
        _expect_fast_err(
            lambda: airlock.inspect_bytes("unmatched_112kb.txt", unmatched_112kb),
            "ERR_ZONE_B_PDF_STREAM_BOMB",
            "R5_R5_P1_4_unmatched_stream_112kb_redos_no_pdf",
            max_ms=50.0,
        )
    )
    controls.append(
        _expect_fast_err(
            lambda: airlock.inspect_bytes("unmatched_112kb.pdf", b"%PDF-1.7\n" + unmatched_112kb),
            "ERR_ZONE_B_UNINSPECTED_PDF_STREAM",
            "R5_R5_P1_4_unmatched_stream_112kb_redos_with_pdf",
            max_ms=50.0,
        )
    )

    # 95..103: R6 P1-1 valid ISO 32000-1 `% stream` comment-splice bypass closures (ALL 7 R5 repro payloads + CR-only + literal `%`)
    for r6_lbl, r6_payload, r6_code in (
        ("R5_R6_P1_1_pct_stream_splice_rlo", b"\\342\\200\\256EVIL", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R6_P1_1_pct_stream_splice_ansi_esc", b"\\033[31mFAKE_OK", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R6_P1_1_pct_stream_splice_utf16be_bom", b"\\376\\377\\040\\056\\000a\\000b", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R6_P1_1_pct_stream_splice_nul", b"SAFE\\000EVIL", "ERR_ZONE_B_NUL_BYTE"),
        ("R5_R6_P1_1_pct_stream_splice_js", b"\\057JavaScript", "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD"),
        ("R5_R6_P1_1_pct_stream_splice_soft_hyphen", b"\\255HIDDEN", "ERR_ZONE_B_INVALID_UTF8"),
        ("R5_R6_P1_1_pct_stream_splice_nonutf8_rlo", b"\\377\\342\\200\\256EVIL", "ERR_ZONE_B_INVALID_UTF8"),
    ):
        r6_pdf = (
            b"%PDF-1.7\n"
            b"1 0 obj << /A (x) % stream\n"
            b"/B 1 >> endobj\n"
            b"2 0 obj << /Length 0 >>\n"
            b"stream\n"
            b"endstream 3 0 obj << /Title (" + r6_payload + b") >> endobj\n"
            b"%%EOF\n"
        )
        controls.append(
            _expect_err(
                lambda p=r6_pdf, n=f"{r6_lbl}.pdf": airlock.inspect_bytes(n, p),
                r6_code,
                r6_lbl,
            )
        )

    r6_pdf_cr = (
        b"%PDF-1.7\r"
        b"1 0 obj << /A (x) % stream\r"
        b"/B 1 >> endobj\r"
        b"2 0 obj << /Length 0 >>\r"
        b"stream\r"
        b"endstream 3 0 obj << /Title (\\057JavaScript) >> endobj\r"
        b"%%EOF\r"
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("R5_R6_P1_1_cr_pct_stream_splice_js.pdf", r6_pdf_cr),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_R6_P1_1_cr_pct_stream_splice_js",
        )
    )
    r6_pdf_lit_pct = (
        b"%PDF-1.7\n"
        b"1 0 obj << /Note (50% off) /Length 28 >> stream\n"
        b"BT (\\057JavaScript) Tj ET\n"
        b"endstream\nendobj\n%%EOF\n"
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("R5_R6_P1_1_literal_pct_before_stream_js.pdf", r6_pdf_lit_pct),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_R6_P1_1_literal_pct_before_stream_js",
        )
    )

    # 104..114: R7 P1-1 valid ISO 32000-1 PDF literal-string `stream\n<PAYLOAD> endstream` (ALL 8/8 R6 repros)
    #           + escaped-paren & early-endstream-in-literal-string bypass closures!
    for r7_lbl, r7_payload, r7_code in (
        ("R5_R7_P1_1_lit_stream_rlo", b"\\342\\200\\256EVIL", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R7_P1_1_lit_stream_ansi_esc", b"\\033[31mFAKE_OK", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R7_P1_1_lit_stream_utf16be_bom", b"\\376\\377\\040\\056\\000a\\000b", "ERR_ZONE_B_HIDDEN_UNICODE"),
        ("R5_R7_P1_1_lit_stream_nul", b"SAFE\\000EVIL", "ERR_ZONE_B_UNINSPECTED_PDF_STREAM"),
        ("R5_R7_P1_1_lit_stream_js", b"\\057JavaScript", "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD"),
        ("R5_R7_P1_1_lit_stream_soft_hyphen", b"\\255HIDDEN", "ERR_ZONE_B_UNINSPECTED_PDF_STREAM"),
        ("R5_R7_P1_1_lit_stream_nonutf8_rlo", b"\\377\\342\\200\\256EVIL", "ERR_ZONE_B_UNINSPECTED_PDF_STREAM"),
    ):
        r7_pdf = (
            b"%PDF-1.7\n"
            b"1 0 obj << /A (benign stream\n" + r7_payload + b" endstream) >> endobj\n"
            b"%%EOF\n"
        )
        controls.append(
            _expect_err(
                lambda p=r7_pdf, n=f"{r7_lbl}.pdf": airlock.inspect_bytes(n, p),
                r7_code,
                r7_lbl,
            )
        )

    r7_pdf_bs_stream = (
        b"%PDF-1.7\n"
        b"1 0 obj << /A (\\stream\n\\057JavaScript endstream) >> endobj\n"
        b"%%EOF\n"
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("R5_R7_P1_1_lit_bs_stream_js.pdf", r7_pdf_bs_stream),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_R7_P1_1_lit_bs_stream_js",
        )
    )
    r7_pdf_esc_rparen = (
        b"%PDF-1.7\n"
        b"1 0 obj << /A (benign \\) stream\n\\057JavaScript endstream) >> endobj\n"
        b"%%EOF\n"
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("R5_R7_P1_1_lit_esc_rparen_stream_js.pdf", r7_pdf_esc_rparen),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_R7_P1_1_lit_esc_rparen_stream_js",
        )
    )
    r7_pdf_early_endstream_js = (
        b"%PDF-1.7\n"
        b"1 0 obj << /Length 60 >>\n"
        b"stream\n"
        b"BT (foo endstream \\057JavaScript) Tj ET\n"
        b"endstream\nendobj\n%%EOF\n"
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("R5_R7_P1_1_early_endstream_lit_js.pdf", r7_pdf_early_endstream_js),
            "ERR_ZONE_B_ACTIVE_PDF_PAYLOAD",
            "R5_R7_P1_1_early_endstream_lit_js",
        )
    )
    r7_pdf_early_endstream_rlo = (
        b"%PDF-1.7\n"
        b"1 0 obj << /Length 60 >>\n"
        b"stream\n"
        b"BT (foo endstream \\342\\200\\256EVIL) Tj ET\n"
        b"endstream\nendobj\n%%EOF\n"
    )
    controls.append(
        _expect_err(
            lambda: airlock.inspect_bytes("R5_R7_P1_1_early_endstream_lit_rlo.pdf", r7_pdf_early_endstream_rlo),
            "ERR_ZONE_B_HIDDEN_UNICODE",
            "R5_R7_P1_1_early_endstream_lit_rlo",
        )
    )

    all_caught = all(c["caught"] for c in controls)
    return {
        "total_controls": len(controls),
        "all_caught": all_caught,
        "controls": controls,
        "pass": all_caught,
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
        "S9": verify_suite_9_p440_dyadic_two_way_stopping(),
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
