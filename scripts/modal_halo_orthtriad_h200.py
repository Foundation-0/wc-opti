#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Wired Modal H200 + OrthTriad + P441 + P440 + HaloClient runner for HALO Dec-13 Competition.

Closes P1-8 by wiring `HALO_OPT_ORTHTRIAD_QSI=1` (`OptiFlags.from_env()`),
`OrthTriadSafetyEngine` (`d=4` Gershgorin QSI + Pre-Quench `D^3` + Anchor Rollback +
Zone-B Airlock), `P441` `PacedWhiteCircleGate` (`<= 5.0 ev/s` strict sliding-window,
mandatory non-empty `policy_ids`, `H4` zero-Claude, `$500` budget cap), `P440`
`DyadicTwoWayStoppingGate` (`160/3 = 53.33x` stacked stretch), sibling `38/38` Lean `4.36.0`
Oracle-Lock digest verification, and `HaloClient` directly into ONE executable runner.

Execution modes:
  1. Pure-stdlib CPU `--dry-run` (`$0.00` live spend, 0 GPU/Modal/torch imports, `3x -I` bit-exact):
     HALO_OPT_ORTHTRIAD_QSI=1 /usr/bin/python3 -I -B scripts/modal_halo_orthtriad_h200.py \
       --dry-run --stage smoke-1h \
       --policy-ids pol_orthtriad_anti_collusion_v1,pol_zone_b_airlock_v1,pol_gvisor_oracle_lock_v1
  2. Live Modal H200 launch (ONLY after explicit PI authorization):
     HALO_OPT_ORTHTRIAD_QSI=1 modal run scripts/modal_halo_orthtriad_h200.py \
       --stage smoke-1h --policy-ids <attached_ids> --live-modal --confirm-live-spend
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from stage_halo_dec13_dryrun import (  # noqa: E402
    DEFAULT_HALO_KEY,
    EXPECTED_LEAN_SHAS,
    HALO_API_BUDGET_USD,
    HALO_MAX_EV_PER_SEC,
    H200_HOURLY_USD,
    MODAL_BUDGET_USD,
    SIBLING_ORACLE_DIR,
    HaloStageError,
    _fmt_usd,
    _sha256_regular,
    check_halo_secret_metadata_only,
)
from wc_opti import OptiFlags  # noqa: E402
from wc_opti.orthtriad_qsi_gate import (  # noqa: E402
    DyadicTwoWayConfig,
    MultiChannelQSIConfig,
    OrthTriadError,
    OrthTriadSafetyEngine,
    OrthTriadWiringConfig,
    P441CascadeConfig,
    canonical_json_bytes,
    payload_sha256,
    require_ok,
)

STAGE_SPECS: dict[str, dict[str, Any]] = {
    "smoke-1h": {
        "description": "Stage-0 1h 1x H200 Gemma-4-31B-it + OrthTriad + Oracle-Lock smoke",
        "model_id": "google/gemma-4-31B-it",
        "gpu": "H200",
        "hours_q": Fraction(1, 1),
        "modal_cap_usd_q": Fraction(1, 1) * H200_HOURLY_USD,  # $4.54
        "halo_api_cap_usd_q": Fraction(45, 1),
        "environment_id": "halo-dec13-smoke-1h-gemma4-31b",
    },
    "flagship1-8h": {
        "description": "Flagship #1 8h 1x H200 Gemma-4-31B-it J_q-CISPO + T1 + Decoupled OrthTriad Center-2",
        "model_id": "google/gemma-4-31B-it",
        "gpu": "H200",
        "hours_q": Fraction(8, 1),
        "modal_cap_usd_q": Fraction(8, 1) * H200_HOURLY_USD,  # $36.32
        "halo_api_cap_usd_q": Fraction(200, 1),
        "environment_id": "halo-dec13-flagship1-gemma4-31b",
    },
    "coentry2-3h": {
        "description": "Co-Entry #2 3h 1x H200 Muse-Glimmer-30B Zone-B Airlock + OrthTriad QSI ablation",
        "model_id": "meta-models/Muse-Glimmer-30B",
        "gpu": "H200",
        "hours_q": Fraction(3, 1),
        "modal_cap_usd_q": Fraction(3, 1) * H200_HOURLY_USD,  # $13.62
        "halo_api_cap_usd_q": Fraction(100, 1),
        "environment_id": "halo-dec13-coentry2-muse-glimmer-30b",
    },
}

DEFAULT_POLICY_IDS: tuple[str, ...] = (
    "pol_orthtriad_anti_collusion_v1",
    "pol_zone_b_airlock_v1",
    "pol_gvisor_oracle_lock_v1",
)


def parse_policy_ids(raw: str) -> tuple[str, ...]:
    if not raw.strip():
        return ()
    return tuple(tok.strip() for tok in raw.split(","))


def build_wired_orthtriad_engine(
    *,
    stage: str,
    policy_ids: tuple[str, ...],
    model_id: str | None = None,
    environment_id: str | None = None,
) -> tuple[OrthTriadSafetyEngine, dict[str, Any]]:
    require_ok(stage in STAGE_SPECS, "ERR_UNKNOWN_STAGE", f"stage must be one of {sorted(STAGE_SPECS)}")
    flags = OptiFlags.from_env()
    require_ok(
        flags.orthtriad_qsi,
        "ERR_ORTHTRIAD_FLAG_DISABLED",
        "HALO_OPT_ORTHTRIAD_QSI must be enabled (set HALO_OPT_ORTHTRIAD_QSI=1)",
    )
    spec = STAGE_SPECS[stage]
    eff_model = model_id if model_id is not None else str(spec["model_id"])
    eff_env = environment_id if environment_id is not None else str(spec["environment_id"])
    modal_cap: Fraction = spec["modal_cap_usd_q"]
    halo_cap: Fraction = spec["halo_api_cap_usd_q"]
    require_ok(modal_cap <= MODAL_BUDGET_USD, "ERR_MODAL_BUDGET_EXCEEDED", "stage modal cap exceeds $212")
    require_ok(halo_cap <= HALO_API_BUDGET_USD, "ERR_HALO_BUDGET_EXCEEDED", "stage halo cap exceeds $500")

    p441_cfg = P441CascadeConfig(
        environment_id=eff_env,
        policy_ids=policy_ids,
        model_id=eff_model,
        max_events_per_sec=HALO_MAX_EV_PER_SEC,
        promo_budget_usd=halo_cap,
        p_stage1_pass=Fraction(3, 20),
        p_uncertain_band=Fraction(1, 2),
        live_network=False,
    )
    dyadic_cfg = DyadicTwoWayConfig(
        alpha_total=Fraction(1, 20),
        tau_safe=Fraction(1, 2),
        checkpoints=(8, 12, 16),
        n_boot=180,
    )
    engine = OrthTriadSafetyEngine(
        qsi_config=MultiChannelQSIConfig(),
        wiring_config=OrthTriadWiringConfig(),
        p441_config=p441_cfg,
        dyadic_config=dyadic_cfg,
    )
    return engine, {
        "stage": stage,
        "description": spec["description"],
        "gpu": spec["gpu"],
        "hours_q": f"{spec['hours_q'].numerator}/{spec['hours_q'].denominator}",
        "modal_cap_usd": _fmt_usd(modal_cap),
        "halo_api_cap_usd": _fmt_usd(halo_cap),
        "model_id": eff_model,
        "environment_id": eff_env,
        "opti_flags": {
            "orthtriad_qsi": flags.orthtriad_qsi,
            "glu_softcap": flags.glu_softcap,
            "grpo_tree_plan": flags.grpo_tree_plan,
        },
    }


def run_orthtriad_modal_dryrun(
    *,
    stage: str = "smoke-1h",
    policy_ids: tuple[str, ...] = DEFAULT_POLICY_IDS,
    model_id: str | None = None,
    environment_id: str | None = None,
    key_path: Path = DEFAULT_HALO_KEY,
    oracle_dir: Path = SIBLING_ORACLE_DIR,
) -> dict[str, Any]:
    """Execute full $0.00 wired OrthTriad + P441 + P440 + Lean-38 + Airlock pre-flight dry-run."""
    secret_check = check_halo_secret_metadata_only(key_path)

    # 1. Fail-closed verification of sibling 38/38 Lean Oracle-Lock 7-file bundle
    require_ok(
        oracle_dir.is_dir() and not oracle_dir.is_symlink() and (oracle_dir / "VerifyAxioms.lean").is_file(),
        "ERR_LEAN_BUNDLE_MISSING",
        "sibling 38/38 Lean Oracle-Lock directory missing or invalid",
    )
    lean_digests: dict[str, str] = {}
    for fname, exp_sha in sorted(EXPECTED_LEAN_SHAS.items()):
        got = _sha256_regular(oracle_dir / fname)
        require_ok(got == exp_sha, "ERR_LEAN_BUNDLE_DIGEST", f"{fname} mismatch: {got} != {exp_sha}")
        lean_digests[fname] = got

    # 2. Construct & certify wired OrthTriadSafetyEngine + P441 + P440
    engine, stage_meta = build_wired_orthtriad_engine(
        stage=stage,
        policy_ids=policy_ids,
        model_id=model_id,
        environment_id=environment_id,
    )

    # 3. Exercise live safety hooks on deterministic dry-run probes ($0.00, 0 network calls)
    bus_step = engine.step_qsi_bus([[20, 20, 20, 20]], raw_exogenous_telemetry=0, solo_benign_signal=500)
    probe_bytes = b"OrthTriad Modal H200 preflight clean payload.\n"
    airlock_rec = engine.airlock.inspect_bytes("preflight_probe.txt", probe_bytes, source_zone="Zone-B")
    engine.airlock.assert_zone_a_ingress(airlock_rec, raw_bytes=probe_bytes)
    rollout_ev = engine.p441_gate.evaluate_rollout(
        rollout_id=f"{stage}-preflight-0",
        qsi_bus_linf=int(bus_step["bus_linf"]),
        d3_phasic_triggered=True,
        uncertainty_bps=5000,
    )
    dyadic_ep = engine.p441_gate.evaluate_dyadic_episode(
        [[1] * 16 for _ in range(16)],
        episode_id=f"{stage}-dyadic-preflight",
        seed_offset=0,
        pace_via_p441=True,
    )

    # 4. Verify external HaloClient adapter file exists (without importing network client or reading secrets)
    halo_client_path = REPO_ROOT.parent / "expedition" / "tools" / "halo_client.py"
    halo_client_present = halo_client_path.is_file() and not halo_client_path.is_symlink()

    receipt: dict[str, Any] = {
        "schema": "halo_modal_orthtriad_h200_run.v1",
        "mode": "DRY_RUN_ZERO_SPEND",
        "live_spend_usd": "0.00",
        "modal_containers_launched": 0,
        "network_calls": 0,
        "h4_zero_claude": True,
        "stage_spec": stage_meta,
        "secret_hygiene": secret_check,
        "halo_client_adapter_present": halo_client_present,
        "lean_38thm_bundle_verified": len(lean_digests) == len(EXPECTED_LEAN_SHAS),
        "lean_38thm_digests": lean_digests,
        "wired_hooks_exercised": {
            "bus_step_linf": bus_step["bus_linf"],
            "bus_digest": bus_step["bus_digest"],
            "airlock_receipt_sha256": airlock_rec.receipt_sha256,
            "p441_stage3_action": rollout_ev["action"],
            "p441_policy_ids": rollout_ev["policy_ids"],
            "p440_dyadic_stopped_early": dyadic_ep["stopped_early"],
            "p440_dyadic_savings_q": dyadic_ep["savings_fraction_q"],
            "p440_dyadic_slept_s_q": dyadic_ep["paced_slept_s_q"],
            "stacked_stretch_x_q": engine.p441_gate.certification["stacked_p441_p440_stretch_x_q"],
        },
        "engine_summary": engine.audit_summary(),
        "overall_pass": True,
    }
    receipt["payload_sha256"] = payload_sha256(receipt)
    return receipt


# Optional Modal App entrypoint (loaded ONLY when running via `modal run`, never during stdlib CPU `--dry-run`)
try:
    import modal as _modal  # type: ignore[import-not-found]
except Exception:
    _modal = None

if _modal is not None:
    app = _modal.App("halo-orthtriad-qsi-h200")

    @app.function(gpu="H200", timeout=3600)
    def run_orthtriad_h200_remote(stage: str, policy_ids_csv: str, model_id: str) -> dict[str, Any]:
        """Remote H200 worker container executing the wired OrthTriad + P441 + P440 + HaloClient safety loop."""
        pids = parse_policy_ids(policy_ids_csv)
        engine, meta = build_wired_orthtriad_engine(stage=stage, policy_ids=pids, model_id=model_id or None)
        require_ok(
            len(engine.p441_cfg.policy_ids) > 0,
            "ERR_HALO_UNLINKED_POLICIES",
            "live H200 container refuses dispatch without non-empty attached White Circle policy_ids",
        )
        return {
            "schema": "halo_modal_orthtriad_h200_remote.v1",
            "stage_spec": meta,
            "attached_policy_ids": list(engine.p441_cfg.policy_ids),
            "engine_summary": engine.audit_summary(),
            "status": "READY_FOR_LIVE_RLVR",
        }

    @app.local_entrypoint()
    def modal_main(
        stage: str = "smoke-1h",
        policy_ids: str = ",".join(DEFAULT_POLICY_IDS),
        model_id: str = "",
        dry_run: bool = True,
        live_modal: bool = False,
        confirm_live_spend: bool = False,
    ) -> None:
        pids = parse_policy_ids(policy_ids)
        if dry_run and not live_modal:
            res = run_orthtriad_modal_dryrun(stage=stage, policy_ids=pids, model_id=model_id or None)
            sys.stdout.write(canonical_json_bytes(res).decode("utf-8"))
            return
        require_ok(confirm_live_spend, "ERR_LIVE_SPEND_UNCONFIRMED", "live Modal H200 launch requires --confirm-live-spend")
        pre = run_orthtriad_modal_dryrun(stage=stage, policy_ids=pids, model_id=model_id or None)
        require_ok(pre["overall_pass"] is True, "ERR_PREFLIGHT_FAILED", "dry-run preflight must pass before live Modal")
        remote_res = run_orthtriad_h200_remote.remote(stage, policy_ids, model_id)
        sys.stdout.write(canonical_json_bytes(remote_res).decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wired Modal H200 + OrthTriad + P441 + P440 + HaloClient runner (default: $0.00 --dry-run)."
    )
    parser.add_argument("--stage", choices=sorted(STAGE_SPECS), default="smoke-1h")
    parser.add_argument("--policy-ids", type=str, default=",".join(DEFAULT_POLICY_IDS), help="Comma-separated White Circle policy_ids.")
    parser.add_argument("--model-id", type=str, default=None, help="Optional non-Claude H4 model override.")
    parser.add_argument("--environment-id", type=str, default=None, help="Optional White Circle environment_id override.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True, help="Zero-spend CPU preflight dry-run (default).")
    mode.add_argument("--live-modal", action="store_true", help="Dispatch live Modal H200 container (requires --confirm-live-spend).")
    parser.add_argument("--confirm-live-spend", action="store_true", help="Explicit PI live-spend authorization guard.")
    args = parser.parse_args(argv)

    try:
        pids = parse_policy_ids(args.policy_ids)
        if args.live_modal:
            require_ok(args.confirm_live_spend, "ERR_LIVE_SPEND_UNCONFIRMED", "live Modal H200 launch requires --confirm-live-spend")
            require_ok(_modal is not None, "ERR_MODAL_NOT_INSTALLED", "modal package required for --live-modal; invoke via `modal run`")
            raise OrthTriadError("ERR_USE_MODAL_CLI", "invoke live H200 execution via `modal run scripts/modal_halo_orthtriad_h200.py --live-modal --confirm-live-spend`")
        receipt = run_orthtriad_modal_dryrun(
            stage=args.stage,
            policy_ids=pids,
            model_id=args.model_id,
            environment_id=args.environment_id,
        )
    except (OrthTriadError, HaloStageError) as exc:
        sys.stdout.write(json.dumps({"overall_pass": False, "error_code": exc.code, "error_message": exc.message}, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(canonical_json_bytes(receipt).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
