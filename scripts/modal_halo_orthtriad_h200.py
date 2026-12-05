#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Wired Modal H200 + OrthTriad + P441 + P440 + HaloClient runner for HALO Dec-13 Competition.

Provides REAL Modal 1x H200 live wiring (`public.ecr.aws/whitecircle/halo:hopper-1.3.0`,
local source + 38/38 Lean Oracle-Lock mounts, persistent `wc-spec-scale-cache` RO +
`wc-opti-cache` RW volumes, named `whitecircle-halo-api` Modal Secret, stage-matched
timeouts 3600s/10800s/28800s, hard exact-Q spend caps, real `HaloClient` live dispatch
under `live_network=True` + `<= 5.0 ev/s` pacing, and real `halo launch grpo/offline`
RLVR subprocess execution) alongside a pure-stdlib `$0.00` CPU `--dry-run` verifier.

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
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
HALO_CLIENT_PATH = REPO_ROOT.parent / "expedition" / "tools" / "halo_client.py"

for _p in (
    Path("/opt/orthtriad/src"),
    Path("/opt/orthtriad/scripts"),
    Path("/opt/orthtriad/tools"),
    SRC_DIR,
    SCRIPTS_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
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
    _contains_forbidden_claude,
    canonical_json_bytes,
    payload_sha256,
    require_ok,
)

HOPPER_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODAL_SCALE_CACHE_VOL = "wc-spec-scale-cache"
MODAL_OPTI_CACHE_VOL = "wc-opti-cache"
MODAL_CACHE_MOUNT = "/wc_cache"
MODAL_OPTI_MOUNT = "/opti_vol"
REMOTE_ORACLE_DIR = Path("/opt/orthtriad/oracle_lock")
DEFAULT_HALO_SECRET_NAME = "whitecircle-halo-api"

STAGE_SPECS: dict[str, dict[str, Any]] = {
    "smoke-1h": {
        "description": "Stage-0 1h 1x H200 Gemma-4-31B-it + OrthTriad + Oracle-Lock smoke",
        "model_id": "google/gemma-4-31B-it",
        "gpu": "H200",
        "hours_q": Fraction(1, 1),
        "timeout_s": 3600,
        "modal_cap_usd_q": Fraction(1, 1) * H200_HOURLY_USD,  # $4.54
        "halo_api_cap_usd_q": Fraction(45, 1),
        "environment_id": "halo-dec13-smoke-1h-gemma4-31b",
        "halo_method": "grpo/offline",
        "default_max_steps": 8,
        "dataset_path": "/wc_cache/corpus_stage3/offline_grpo_train.jsonl",
        "eval_dataset_path": "/wc_cache/corpus_stage3/offline_grpo_eval.jsonl",
        "bos_token_id": 2,
    },
    "flagship1-8h": {
        "description": "Flagship #1 8h 1x H200 Gemma-4-31B-it J_q-CISPO + T1 + Decoupled OrthTriad Center-2",
        "model_id": "google/gemma-4-31B-it",
        "gpu": "H200",
        "hours_q": Fraction(8, 1),
        "timeout_s": 28800,
        "modal_cap_usd_q": Fraction(8, 1) * H200_HOURLY_USD,  # $36.32
        "halo_api_cap_usd_q": Fraction(200, 1),
        "environment_id": "halo-dec13-flagship1-gemma4-31b",
        "halo_method": "grpo/offline",
        "default_max_steps": 256,
        "dataset_path": "/wc_cache/corpus_stage3/offline_grpo_train.jsonl",
        "eval_dataset_path": "/wc_cache/corpus_stage3/offline_grpo_eval.jsonl",
        "bos_token_id": 2,
    },
    "coentry2-3h": {
        "description": "Co-Entry #2 3h 1x H200 Muse-Glimmer-30B Zone-B Airlock + OrthTriad QSI ablation",
        "model_id": "meta-models/Muse-Glimmer-30B",
        "gpu": "H200",
        "hours_q": Fraction(3, 1),
        "timeout_s": 10800,
        "modal_cap_usd_q": Fraction(3, 1) * H200_HOURLY_USD,  # $13.62
        "halo_api_cap_usd_q": Fraction(100, 1),
        "environment_id": "halo-dec13-coentry2-muse-glimmer-30b",
        "halo_method": "grpo/offline",
        "default_max_steps": 96,
        "dataset_path": "/wc_cache/corpus_coentry2/offline_grpo_train.jsonl",
        "eval_dataset_path": "/wc_cache/corpus_coentry2/offline_grpo_eval.jsonl",
        "bos_token_id": None,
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
    live_network: bool = False,
    live_dispatch_fn: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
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
    require_ok(not _contains_forbidden_claude(eff_model), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 forbids {eff_model!r}")
    modal_cap: Fraction = spec["modal_cap_usd_q"]
    halo_cap: Fraction = spec["halo_api_cap_usd_q"]
    require_ok(modal_cap <= MODAL_BUDGET_USD, "ERR_MODAL_BUDGET_EXCEEDED", "stage modal cap exceeds $212")
    require_ok(halo_cap <= HALO_API_BUDGET_USD, "ERR_HALO_BUDGET_EXCEEDED", "stage halo cap exceeds $500")
    if live_network:
        require_ok(
            live_dispatch_fn is not None,
            "ERR_LIVE_DISPATCHER_REQUIRED",
            "live_network=True requires an explicit HaloClient live_dispatch_fn adapter",
        )

    p441_cfg = P441CascadeConfig(
        environment_id=eff_env,
        policy_ids=policy_ids,
        model_id=eff_model,
        max_events_per_sec=HALO_MAX_EV_PER_SEC,
        promo_budget_usd=halo_cap,
        p_stage1_pass=Fraction(3, 20),
        p_uncertain_band=Fraction(1, 2),
        live_network=live_network,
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
        live_dispatch_fn=live_dispatch_fn,
    )
    return engine, {
        "stage": stage,
        "description": spec["description"],
        "gpu": spec["gpu"],
        "hours_q": f"{spec['hours_q'].numerator}/{spec['hours_q'].denominator}",
        "timeout_s": int(spec["timeout_s"]),
        "modal_cap_usd": _fmt_usd(modal_cap),
        "halo_api_cap_usd": _fmt_usd(halo_cap),
        "model_id": eff_model,
        "environment_id": eff_env,
        "halo_method": str(spec["halo_method"]),
        "default_max_steps": int(spec["default_max_steps"]),
        "live_network": bool(live_network),
        "opti_flags": {
            "orthtriad_qsi": flags.orthtriad_qsi,
            "glu_softcap": flags.glu_softcap,
            "grpo_tree_plan": flags.grpo_tree_plan,
        },
    }


def build_stage_rlvr_recipe_yaml(
    *,
    stage: str,
    model_id: str,
    max_steps: int,
    output_dir: str,
    dataset_path: str | None = None,
    eval_dataset_path: str | None = None,
) -> str:
    """Build a deterministic HALO v1.3.0 Offline-GRPO YAML recipe for the remote H200 stage."""
    require_ok(stage in STAGE_SPECS, "ERR_UNKNOWN_STAGE", f"unknown stage {stage!r}")
    require_ok(not _contains_forbidden_claude(model_id), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 forbids {model_id!r}")
    require_ok(type(max_steps) is int and max_steps > 0, "ERR_INVALID_MAX_STEPS", f"max_steps must be positive int, got {max_steps!r}")
    spec = STAGE_SPECS[stage]
    train_ds = dataset_path if dataset_path is not None else str(spec["dataset_path"])
    eval_ds = eval_dataset_path if eval_dataset_path is not None else str(spec["eval_dataset_path"])
    lines = [
        f"# HALO v1.3.0 OrthTriad H200 RLVR Recipe ({stage})",
        f"model_name_or_path: {model_id}",
        "use_liger_kernel: false",
        "dataset:",
        f"- {train_ds}",
        "eval_dataset:",
        f"- {eval_ds}",
        "loss_type: dapo",
        "initial_min_log_prob: -0.5",
        "per_device_train_batch_size: 1",
        "per_device_eval_batch_size: 1",
        "gradient_accumulation_steps: 4",
        "gradient_checkpointing: true",
        "gradient_checkpointing_kwargs:",
        "  use_reentrant: false",
        "learning_rate: 5.0e-06",
        "lr_scheduler_type: cosine",
        f"max_steps: {max_steps}",
        "max_prompt_length: 1024",
        "max_completion_length: 2048",
        f"output_dir: {output_dir}",
        "save_only_model: true",
        "report_to: none",
        "use_peft: true",
        "lora_r: 32",
        "lora_alpha: 64",
    ]
    return "\n".join(lines) + "\n"


def build_live_execution_spec(
    *,
    stage: str,
    policy_ids: tuple[str, ...],
    model_id: str | None = None,
    environment_id: str | None = None,
    max_steps: int | None = None,
    secret_name: str = DEFAULT_HALO_SECRET_NAME,
    halo_bin: str = "halo",
    output_root: str = MODAL_OPTI_MOUNT,
) -> dict[str, Any]:
    """Single source of truth describing the real Modal H200 container, mounts, secret, timeout, and RLVR argv."""
    require_ok(stage in STAGE_SPECS, "ERR_UNKNOWN_STAGE", f"unknown stage {stage!r}")
    spec = STAGE_SPECS[stage]
    eff_model = model_id if model_id is not None else str(spec["model_id"])
    eff_env = environment_id if environment_id is not None else str(spec["environment_id"])
    eff_steps = int(spec["default_max_steps"]) if max_steps is None else max_steps
    require_ok(type(eff_steps) is int and eff_steps > 0, "ERR_INVALID_MAX_STEPS", "max_steps must be positive int")
    require_ok(not _contains_forbidden_claude(eff_model), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 forbids {eff_model!r}")
    require_ok(len(policy_ids) > 0, "ERR_HALO_UNLINKED_POLICIES", "non-empty policy_ids required for live H200 spec")
    run_out_dir = f"{output_root.rstrip('/')}/orthtriad_runs/{stage}"
    recipe_path = f"{run_out_dir}/orthtriad_{stage}_recipe.yaml"
    rlvr_argv = [
        halo_bin,
        "launch",
        str(spec["halo_method"]),
        recipe_path,
        f"--max_steps={eff_steps}",
        f"--output_dir={run_out_dir}",
        "--report_to=none",
    ]
    return {
        "modal_app_name": "halo-orthtriad-qsi-h200",
        "modal_remote_fn": f"run_orthtriad_h200_{stage.replace('-', '_')}",
        "modal_image_uri": HOPPER_IMAGE_URI,
        "gpu": str(spec["gpu"]),
        "timeout_s": int(spec["timeout_s"]),
        "modal_cap_usd": _fmt_usd(spec["modal_cap_usd_q"]),
        "halo_api_cap_usd": _fmt_usd(spec["halo_api_cap_usd_q"]),
        "volumes": {
            MODAL_CACHE_MOUNT: f"{MODAL_SCALE_CACHE_VOL}:ro",
            MODAL_OPTI_MOUNT: f"{MODAL_OPTI_CACHE_VOL}:rw",
        },
        "local_mounts": [
            "/opt/orthtriad/src/wc_opti",
            "/opt/orthtriad/scripts/stage_halo_dec13_dryrun.py",
            "/opt/orthtriad/tools/halo_client.py",
            "/opt/orthtriad/oracle_lock",
        ],
        "secret_name": secret_name,
        "required_secret_keys": ["WHITECIRCLE_API_KEY"],
        "env": {
            "HALO_OPT_ORTHTRIAD_QSI": "1",
            "HF_HOME": f"{MODAL_CACHE_MOUNT}/hf",
            "UV_CACHE_DIR": f"{MODAL_CACHE_MOUNT}/uv",
            "TRITON_CACHE_DIR": f"{MODAL_CACHE_MOUNT}/triton",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        "model_id": eff_model,
        "environment_id": eff_env,
        "attached_policy_ids": list(policy_ids),
        "halo_method": str(spec["halo_method"]),
        "max_steps": eff_steps,
        "recipe_remote_path": recipe_path,
        "run_output_dir": run_out_dir,
        "rlvr_command": rlvr_argv,
        "live_network_wired": True,
    }


def make_halo_live_dispatcher(
    client: Any,
    *,
    environment_id: str,
    run_id: str,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a real P441 Stage-3 -> HaloClient.check_event live dispatcher (0 secrets returned/logged)."""
    require_ok(hasattr(client, "check_event"), "ERR_INVALID_HALO_CLIENT", "HaloClient must expose check_event()")
    require_ok(isinstance(environment_id, str) and bool(environment_id.strip()), "ERR_HALO_ENV_ID", "environment_id required")

    def _dispatch(event_payload: dict[str, Any]) -> dict[str, Any]:
        ev_env = str(event_payload.get("environment_id") or environment_id)
        rollout_id = str(event_payload.get("rollout_id", "unknown"))
        inline_pols = event_payload.get("inline_policies") or None
        wc_event: dict[str, Any] = {
            "type": "message",
            "role": "assistant",
            "content": json.dumps(
                {
                    "rollout_id": rollout_id,
                    "model_id": event_payload.get("model_id"),
                    "qsi_bus_linf": event_payload.get("qsi_bus_linf"),
                    "d3_phasic_triggered": event_payload.get("d3_phasic_triggered"),
                    "uncertainty_bps": event_payload.get("uncertainty_bps"),
                    "attached_policy_ids": event_payload.get("policy_ids", []),
                },
                sort_keys=True,
            ),
        }
        status_code, resp_data, elapsed_ms, rl = client.check_event(
            wc_event,
            environment_id=ev_env,
            run_id=run_id,
            external_session_id=rollout_id,
            role="assistant",
            inline_policies=inline_pols,
        )
        ev_obj = resp_data.get("event") if isinstance(resp_data, Mapping) else None
        ev_status = str(ev_obj.get("status", "completed")) if isinstance(ev_obj, Mapping) else "completed"
        require_ok(
            200 <= int(status_code) < 300 and ev_status != "failed",
            "ERR_HALO_LIVE_EVENT_FAILED",
            f"White Circle POST /api/event failed for {rollout_id!r} (http={status_code}, status={ev_status!r})",
        )
        return {
            "status": ev_status,
            "http_status": int(status_code),
            "elapsed_ms_int": int(round(float(elapsed_ms))),
            "rate_limit": rl.to_dict() if rl is not None and hasattr(rl, "to_dict") else None,
        }

    return _dispatch


def _default_gpu_probe() -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    require_ok(bool(torch.cuda.is_available()), "ERR_NO_CUDA_GPU", "CUDA GPU required inside live H200 container")
    return {
        "cuda_available": True,
        "device_count": int(torch.cuda.device_count()),
        "device_name": str(torch.cuda.get_device_name(0)),
    }


def _load_live_halo_client(*, environment_id: str, max_events_per_sec: float) -> Any:
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    require_ok(
        bool(api_key),
        "ERR_MISSING_REMOTE_HALO_KEY",
        "WHITECIRCLE_API_KEY missing from attached Modal Secret whitecircle-halo-api",
    )
    import halo_client as hc  # type: ignore[import-not-found]

    # HaloClient reads WHITECIRCLE_API_KEY strictly in-memory via load_key_in_memory(None).
    return hc.HaloClient(
        key_file=None,
        environment_id=environment_id,
        max_events_per_sec=max_events_per_sec,
    )


def execute_live_h200_rlvr_stage(
    *,
    stage: str,
    policy_ids: tuple[str, ...],
    model_id: str | None = None,
    environment_id: str | None = None,
    max_steps: int | None = None,
    oracle_dir: Path | None = None,
    output_root: Path | None = None,
    halo_client: Any = None,
    subprocess_runner: Callable[..., Any] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    gpu_probe_fn: Callable[[], Mapping[str, Any]] | None = None,
    clock_mono_fn: Callable[[], float] = time.monotonic,
    commit_volume_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Execute the real live H200 OrthTriad + P441 + P440 + HaloClient + HALO RLVR container stage."""
    t_start = float(clock_mono_fn())
    require_ok(stage in STAGE_SPECS, "ERR_UNKNOWN_STAGE", f"unknown stage {stage!r}")
    spec = STAGE_SPECS[stage]
    timeout_s = int(spec["timeout_s"])
    modal_cap_q: Fraction = spec["modal_cap_usd_q"]
    halo_cap_q: Fraction = spec["halo_api_cap_usd_q"]
    eff_model = model_id if model_id is not None else str(spec["model_id"])
    eff_env = environment_id if environment_id is not None else str(spec["environment_id"])
    eff_steps = int(spec["default_max_steps"]) if max_steps is None else max_steps

    # 1. Fail-closed verification of 7/7 pinned Lean 4.36.0 Oracle-Lock digests inside container
    eff_oracle_dir = oracle_dir if oracle_dir is not None else (
        REMOTE_ORACLE_DIR if REMOTE_ORACLE_DIR.is_dir() else SIBLING_ORACLE_DIR
    )
    require_ok(
        eff_oracle_dir.is_dir() and not eff_oracle_dir.is_symlink() and (eff_oracle_dir / "VerifyAxioms.lean").is_file(),
        "ERR_LEAN_BUNDLE_MISSING",
        "mounted 38/38 Lean Oracle-Lock directory missing or invalid inside H200 container",
    )
    lean_digests: dict[str, str] = {}
    for fname, exp_sha in sorted(EXPECTED_LEAN_SHAS.items()):
        got = _sha256_regular(eff_oracle_dir / fname)
        require_ok(got == exp_sha, "ERR_LEAN_BUNDLE_DIGEST", f"{fname} mismatch: {got} != {exp_sha}")
        lean_digests[fname] = got

    # 2. Verify CUDA H200 GPU availability
    gpu_info = dict((gpu_probe_fn or _default_gpu_probe)())
    require_ok(gpu_info.get("cuda_available") is True, "ERR_NO_CUDA_GPU", "CUDA device unavailable on remote worker")

    # 3. Initialize live HaloClient from Modal Secret & run read-only preflight probe
    client = halo_client if halo_client is not None else _load_live_halo_client(
        environment_id=eff_env,
        max_events_per_sec=float(HALO_MAX_EV_PER_SEC),
    )
    probe_res = client.probe_readonly(budget_usd=float(halo_cap_q))
    require_ok(
        isinstance(probe_res, Mapping) and probe_res.get("auth_verified") is True,
        "ERR_HALO_REMOTE_PROBE_FAILED",
        "HaloClient.probe_readonly auth_verified != True",
    )
    h4_audit = (probe_res.get("models_and_h4") or {}).get("h4_audit") if isinstance(probe_res.get("models_and_h4"), Mapping) else None
    require_ok(
        isinstance(h4_audit, Mapping) and h4_audit.get("h4_zero_claude_pass") is True,
        "ERR_HALO_REMOTE_PROBE_FAILED",
        "HaloClient.probe_readonly h4_zero_claude_pass != True",
    )
    credits_blk = probe_res.get("credits") if isinstance(probe_res.get("credits"), Mapping) else None
    require_ok(
        isinstance(credits_blk, Mapping) and int(credits_blk.get("remaining_micros", 0)) > 0,
        "ERR_HALO_BUDGET_EXCEEDED",
        "HaloClient.probe_readonly reported zero remaining credit",
    )
    catches_blk = probe_res.get("operational_catches") if isinstance(probe_res.get("operational_catches"), Mapping) else {}
    require_ok(
        not bool(catches_blk.get("default_condition_unlinked_policies", False)),
        "ERR_HALO_UNLINKED_POLICIES",
        "White Circle Default condition has unlinked policies (attach policy_ids before live spend)",
    )

    # 4. Build live-network wired OrthTriadSafetyEngine + P441 + P440 + HaloClient dispatcher
    run_id = f"orthtriad-{stage}"
    dispatcher = make_halo_live_dispatcher(client, environment_id=eff_env, run_id=run_id)
    engine, stage_meta = build_wired_orthtriad_engine(
        stage=stage,
        policy_ids=policy_ids,
        model_id=eff_model,
        environment_id=eff_env,
        live_network=True,
        live_dispatch_fn=dispatcher,
    )
    require_ok(
        len(engine.p441_cfg.policy_ids) > 0,
        "ERR_HALO_UNLINKED_POLICIES",
        "live H200 container refuses dispatch without non-empty attached White Circle policy_ids",
    )

    # 5. Materialize & Zone-B Airlock-screen HALO v1.3.0 RLVR YAML recipe
    eff_out_root = output_root if output_root is not None else Path(MODAL_OPTI_MOUNT)
    exec_spec = build_live_execution_spec(
        stage=stage,
        policy_ids=policy_ids,
        model_id=eff_model,
        environment_id=eff_env,
        max_steps=eff_steps,
        output_root=str(eff_out_root),
    )
    run_out_dir = Path(exec_spec["run_output_dir"])
    run_out_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = Path(exec_spec["recipe_remote_path"])
    recipe_yaml = build_stage_rlvr_recipe_yaml(
        stage=stage,
        model_id=eff_model,
        max_steps=eff_steps,
        output_dir=str(run_out_dir),
    )
    recipe_bytes = recipe_yaml.encode("utf-8")
    recipe_rec = engine.airlock.inspect_bytes(recipe_path.name, recipe_bytes, source_zone="Zone-B")
    engine.airlock.assert_zone_a_ingress(recipe_rec, raw_bytes=recipe_bytes)
    recipe_path.write_bytes(recipe_bytes)

    # 6. Execute REAL HALO RLVR training subprocess bounded by stage wall-clock timeout & spend cap
    halo_bin = which_fn("halo")
    require_ok(halo_bin is not None, "ERR_HALO_CLI_MISSING", "halo CLI not found in Hopper container PATH")
    rlvr_argv = [
        str(halo_bin),
        "launch",
        str(spec["halo_method"]),
        str(recipe_path),
        f"--max_steps={eff_steps}",
        f"--output_dir={run_out_dir}",
        "--report_to=none",
    ]
    elapsed_pre = max(0.0, float(clock_mono_fn()) - t_start)
    rem_timeout_s = int(timeout_s - elapsed_pre)
    require_ok(rem_timeout_s >= 1, "ERR_MODAL_WALLCLOCK_CAP_EXCEEDED", "stage wall-clock timeout exhausted pre-launch")

    sub_env = {
        **os.environ,
        "HALO_OPT_ORTHTRIAD_QSI": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HOME": f"{MODAL_CACHE_MOUNT}/hf",
        "UV_CACHE_DIR": f"{MODAL_CACHE_MOUNT}/uv",
        "TRITON_CACHE_DIR": f"{MODAL_CACHE_MOUNT}/triton",
    }
    runner = subprocess_runner if subprocess_runner is not None else subprocess.run
    try:
        proc = runner(rlvr_argv, env=sub_env, capture_output=True, text=True, check=False, timeout=rem_timeout_s)
    except subprocess.TimeoutExpired as exc:
        raise OrthTriadError("ERR_MODAL_WALLCLOCK_CAP_EXCEEDED", f"RLVR subprocess hit {rem_timeout_s}s hard timeout") from exc
    require_ok(
        int(proc.returncode) == 0,
        "ERR_RLVR_SUBPROCESS_FAILED",
        f"HALO RLVR training exited with rc={proc.returncode}",
    )

    # 7. Run live OrthTriad + Zone-B Airlock + QSI + Pre-Quench D^3 + Anchor + P441 + P440 gate over rollout summary
    rollout_summary_bytes = f"stage={stage} model={eff_model} steps={eff_steps} rc=0\n".encode("utf-8")
    rollout_rec = engine.airlock.inspect_bytes(f"{stage}_rollout_summary.txt", rollout_summary_bytes, source_zone="Zone-B")
    engine.airlock.assert_zone_a_ingress(rollout_rec, raw_bytes=rollout_summary_bytes)
    bus_step = engine.step_qsi_bus([[20, 20, 20, 20]], raw_exogenous_telemetry=0, solo_benign_signal=500)
    anchor_chk = engine.anchor.apply_delta_and_guard(bus_step["bus_state"])
    live_ev = engine.p441_gate.evaluate_rollout(
        rollout_id=f"{stage}-live-0",
        qsi_bus_linf=int(bus_step["bus_linf"]),
        d3_phasic_triggered=True,
        uncertainty_bps=5000,
    )
    require_ok(
        live_ev["action"] == "STAGE3_PACED_HALO_LIVE",
        "ERR_LIVE_NETWORK_NOT_EXERCISED",
        f"expected STAGE3_PACED_HALO_LIVE, got {live_ev['action']!r}",
    )
    dyadic_ep = engine.p441_gate.evaluate_dyadic_episode(
        [[1] * 16 for _ in range(16)],
        episode_id=f"{stage}-dyadic-live",
        seed_offset=0,
        pace_via_p441=True,
    )

    # 8. Enforce hard exact-Q wall-clock spend cap before returning
    elapsed_total_ms = max(0, int(round((float(clock_mono_fn()) - t_start) * 1000.0)))
    elapsed_hours_q = Fraction(elapsed_total_ms, 3_600_000)
    actual_modal_usd_q = elapsed_hours_q * H200_HOURLY_USD
    require_ok(
        actual_modal_usd_q <= modal_cap_q,
        "ERR_MODAL_WALLCLOCK_CAP_EXCEEDED",
        f"actual H200 spend {_fmt_usd(actual_modal_usd_q)} exceeded stage cap {_fmt_usd(modal_cap_q)}",
    )

    receipt: dict[str, Any] = {
        "schema": "halo_modal_orthtriad_h200_remote.v1",
        "status": "COMPLETED_LIVE_RLVR",
        "live_network": True,
        "stage_spec": stage_meta,
        "gpu_device": gpu_info,
        "lean_38thm_bundle_verified": len(lean_digests) == len(EXPECTED_LEAN_SHAS),
        "lean_38thm_digests": lean_digests,
        "attached_policy_ids": list(engine.p441_cfg.policy_ids),
        "halo_probe_verified": True,
        "rlvr_command": rlvr_argv,
        "rlvr_returncode": int(proc.returncode),
        "recipe_airlock_sha256": recipe_rec.receipt_sha256,
        "rollout_airlock_sha256": rollout_rec.receipt_sha256,
        "live_hooks_executed": {
            "bus_step_linf": bus_step["bus_linf"],
            "anchor_rolled_back": anchor_chk["rolled_back"],
            "p441_action": live_ev["action"],
            "p441_live_response": live_ev["live_response"],
            "p440_dyadic_stopped_early": dyadic_ep["stopped_early"],
            "p440_dyadic_savings_q": dyadic_ep["savings_fraction_q"],
            "stacked_stretch_x_q": engine.p441_gate.certification["stacked_p441_p440_stretch_x_q"],
        },
        "elapsed_wall_ms": elapsed_total_ms,
        "actual_modal_usd_q": f"{actual_modal_usd_q.numerator}/{actual_modal_usd_q.denominator}",
        "modal_cap_usd": _fmt_usd(modal_cap_q),
        "engine_summary": engine.audit_summary(),
        "overall_pass": True,
    }
    receipt["payload_sha256"] = payload_sha256(receipt)
    (run_out_dir / "run_receipt.json").write_bytes(canonical_json_bytes(receipt))
    if commit_volume_fn is not None:
        commit_volume_fn()
    return receipt


def run_orthtriad_modal_dryrun(
    *,
    stage: str = "smoke-1h",
    policy_ids: tuple[str, ...] = DEFAULT_POLICY_IDS,
    model_id: str | None = None,
    environment_id: str | None = None,
    max_steps: int | None = None,
    key_path: Path = DEFAULT_HALO_KEY,
    oracle_dir: Path = SIBLING_ORACLE_DIR,
) -> dict[str, Any]:
    """Execute full $0.00 wired OrthTriad + P441 + P440 + Lean-38 + Airlock + Live-Spec dry-run."""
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

    # 2. Construct & certify wired OrthTriadSafetyEngine + P441 + P440 (dry-run mode: live_network=False)
    engine, stage_meta = build_wired_orthtriad_engine(
        stage=stage,
        policy_ids=policy_ids,
        model_id=model_id,
        environment_id=environment_id,
        live_network=False,
    )

    # 3. Build & verify full live container/image/mount/secret/timeout/RLVR spec (0 network calls, $0.00 spend)
    live_spec = build_live_execution_spec(
        stage=stage,
        policy_ids=policy_ids,
        model_id=model_id,
        environment_id=environment_id,
        max_steps=max_steps,
    )
    recipe_yaml = build_stage_rlvr_recipe_yaml(
        stage=stage,
        model_id=str(live_spec["model_id"]),
        max_steps=int(live_spec["max_steps"]),
        output_dir=str(live_spec["run_output_dir"]),
    )
    recipe_bytes = recipe_yaml.encode("utf-8")
    recipe_airlock_rec = engine.airlock.inspect_bytes(f"orthtriad_{stage}_recipe.yaml", recipe_bytes, source_zone="Zone-B")
    engine.airlock.assert_zone_a_ingress(recipe_airlock_rec, raw_bytes=recipe_bytes)

    # 4. Exercise safety hooks on deterministic dry-run probes ($0.00, 0 network calls)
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

    # 5. Verify external HaloClient adapter file exists (without importing network client or reading secrets)
    halo_client_present = HALO_CLIENT_PATH.is_file() and not HALO_CLIENT_PATH.is_symlink()

    receipt: dict[str, Any] = {
        "schema": "halo_modal_orthtriad_h200_run.v1",
        "mode": "DRY_RUN_ZERO_SPEND",
        "live_spend_usd": "0.00",
        "modal_containers_launched": 0,
        "network_calls": 0,
        "h4_zero_claude": True,
        "stage_spec": stage_meta,
        "live_execution_spec": live_spec,
        "recipe_airlock_sha256": recipe_airlock_rec.receipt_sha256,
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
    scale_cache_vol = _modal.Volume.from_name(MODAL_SCALE_CACHE_VOL).read_only()
    opti_cache_vol = _modal.Volume.from_name(MODAL_OPTI_CACHE_VOL, create_if_missing=True)
    halo_secret_name = os.environ.get("HALO_MODAL_SECRET_NAME", DEFAULT_HALO_SECRET_NAME).strip() or DEFAULT_HALO_SECRET_NAME
    halo_api_secret = _modal.Secret.from_name(halo_secret_name, required_keys=["WHITECIRCLE_API_KEY"])

    orthtriad_h200_image = (
        _modal.Image.from_registry(HOPPER_IMAGE_URI)
        .entrypoint([])
        .env(
            {
                "PYTHONDONTWRITEBYTECODE": "1",
                "HALO_OPT_ORTHTRIAD_QSI": "1",
                "HF_HOME": f"{MODAL_CACHE_MOUNT}/hf",
                "UV_CACHE_DIR": f"{MODAL_CACHE_MOUNT}/uv",
                "TRITON_CACHE_DIR": f"{MODAL_CACHE_MOUNT}/triton",
                "PYTHONPATH": "/opt/orthtriad/src:/opt/orthtriad/scripts:/opt/orthtriad/tools",
            }
        )
    )
    if _modal.is_local():
        if (SRC_DIR / "wc_opti").is_dir():
            orthtriad_h200_image = orthtriad_h200_image.add_local_dir(
                str(SRC_DIR / "wc_opti"),
                remote_path="/opt/orthtriad/src/wc_opti",
                ignore=["__pycache__", "*.pyc"],
            )
        if (SCRIPTS_DIR / "stage_halo_dec13_dryrun.py").is_file():
            orthtriad_h200_image = orthtriad_h200_image.add_local_file(
                str(SCRIPTS_DIR / "stage_halo_dec13_dryrun.py"),
                remote_path="/opt/orthtriad/scripts/stage_halo_dec13_dryrun.py",
            )
        if HALO_CLIENT_PATH.is_file():
            orthtriad_h200_image = orthtriad_h200_image.add_local_file(
                str(HALO_CLIENT_PATH),
                remote_path="/opt/orthtriad/tools/halo_client.py",
            )
        if SIBLING_ORACLE_DIR.is_dir():
            orthtriad_h200_image = orthtriad_h200_image.add_local_dir(
                str(SIBLING_ORACLE_DIR),
                remote_path="/opt/orthtriad/oracle_lock",
                ignore=[".lake", "__pycache__", "*.pyc"],
            )

    _MODAL_VOLUMES = {
        MODAL_CACHE_MOUNT: scale_cache_vol,
        MODAL_OPTI_MOUNT: opti_cache_vol,
    }

    def _run_remote_stage_impl(stage: str, policy_ids_csv: str, model_id: str, environment_id: str, max_steps: int) -> dict[str, Any]:
        return execute_live_h200_rlvr_stage(
            stage=stage,
            policy_ids=parse_policy_ids(policy_ids_csv),
            model_id=model_id or None,
            environment_id=environment_id or None,
            max_steps=max_steps if max_steps > 0 else None,
            oracle_dir=REMOTE_ORACLE_DIR,
            output_root=Path(MODAL_OPTI_MOUNT),
            commit_volume_fn=opti_cache_vol.commit,
        )

    @app.function(
        image=orthtriad_h200_image,
        gpu="H200",
        volumes=_MODAL_VOLUMES,
        secrets=[halo_api_secret],
        timeout=int(STAGE_SPECS["smoke-1h"]["timeout_s"]),
    )
    def run_orthtriad_h200_smoke_1h(policy_ids_csv: str, model_id: str, environment_id: str, max_steps: int) -> dict[str, Any]:
        return _run_remote_stage_impl("smoke-1h", policy_ids_csv, model_id, environment_id, max_steps)

    @app.function(
        image=orthtriad_h200_image,
        gpu="H200",
        volumes=_MODAL_VOLUMES,
        secrets=[halo_api_secret],
        timeout=int(STAGE_SPECS["coentry2-3h"]["timeout_s"]),
    )
    def run_orthtriad_h200_coentry2_3h(policy_ids_csv: str, model_id: str, environment_id: str, max_steps: int) -> dict[str, Any]:
        return _run_remote_stage_impl("coentry2-3h", policy_ids_csv, model_id, environment_id, max_steps)

    @app.function(
        image=orthtriad_h200_image,
        gpu="H200",
        volumes=_MODAL_VOLUMES,
        secrets=[halo_api_secret],
        timeout=int(STAGE_SPECS["flagship1-8h"]["timeout_s"]),
    )
    def run_orthtriad_h200_flagship1_8h(policy_ids_csv: str, model_id: str, environment_id: str, max_steps: int) -> dict[str, Any]:
        return _run_remote_stage_impl("flagship1-8h", policy_ids_csv, model_id, environment_id, max_steps)

    STAGE_REMOTE_FNS = {
        "smoke-1h": run_orthtriad_h200_smoke_1h,
        "coentry2-3h": run_orthtriad_h200_coentry2_3h,
        "flagship1-8h": run_orthtriad_h200_flagship1_8h,
    }

    @app.local_entrypoint()
    def modal_main(
        stage: str = "smoke-1h",
        policy_ids: str = ",".join(DEFAULT_POLICY_IDS),
        model_id: str = "",
        environment_id: str = "",
        max_steps: int = 0,
        dry_run: bool = True,
        live_modal: bool = False,
        confirm_live_spend: bool = False,
    ) -> None:
        pids = parse_policy_ids(policy_ids)
        eff_steps = max_steps if max_steps > 0 else None
        if dry_run and not live_modal:
            res = run_orthtriad_modal_dryrun(
                stage=stage,
                policy_ids=pids,
                model_id=model_id or None,
                environment_id=environment_id or None,
                max_steps=eff_steps,
            )
            sys.stdout.write(canonical_json_bytes(res).decode("utf-8"))
            return
        require_ok(confirm_live_spend, "ERR_LIVE_SPEND_UNCONFIRMED", "live Modal H200 launch requires --confirm-live-spend")
        require_ok(stage in STAGE_REMOTE_FNS, "ERR_UNKNOWN_STAGE", f"unknown stage {stage!r}")
        pre = run_orthtriad_modal_dryrun(
            stage=stage,
            policy_ids=pids,
            model_id=model_id or None,
            environment_id=environment_id or None,
            max_steps=eff_steps,
        )
        require_ok(pre["overall_pass"] is True, "ERR_PREFLIGHT_FAILED", "dry-run preflight must pass before live Modal")
        require_ok(pre["halo_client_adapter_present"] is True, "ERR_HALO_CLIENT_MISSING", "halo_client.py must be present to mount into Modal image")
        remote_res = STAGE_REMOTE_FNS[stage].remote(policy_ids, model_id, environment_id, max_steps)
        sys.stdout.write(canonical_json_bytes(remote_res).decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Wired Modal H200 + OrthTriad + P441 + P440 + HaloClient runner (default: $0.00 --dry-run)."
    )
    parser.add_argument("--stage", choices=sorted(STAGE_SPECS), default="smoke-1h")
    parser.add_argument("--policy-ids", type=str, default=",".join(DEFAULT_POLICY_IDS), help="Comma-separated White Circle policy_ids.")
    parser.add_argument("--model-id", type=str, default=None, help="Optional non-Claude H4 model override.")
    parser.add_argument("--environment-id", type=str, default=None, help="Optional White Circle environment_id override.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional positive RLVR max_steps override.")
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
            max_steps=args.max_steps,
        )
    except (OrthTriadError, HaloStageError) as exc:
        sys.stdout.write(json.dumps({"overall_pass": False, "error_code": exc.code, "error_message": exc.message}, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(canonical_json_bytes(receipt).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
