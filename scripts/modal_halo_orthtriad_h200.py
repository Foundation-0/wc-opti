#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Wired Modal H200 + OrthTriad + P441 + P440 + HaloClient runner for HALO Dec-13 Competition.

R4 Hardened (closes R3 P1-2, P1-3, P2-1, P2-2, P2-3):
  - ZERO writable cache env vars (`TRITON_CACHE_DIR`, `UV_CACHE_DIR`, `HF_HOME`, `HF_HUB_CACHE`,
    `HF_DATASETS_CACHE`, `TORCHINDUCTOR_CACHE_DIR`, `TMPDIR`, `TEMP`, `TMP`, `XDG_RUNTIME_DIR`) ever
    point at any `.read_only()` mount (`/wc_cache`); persistent caches route strictly to RW
    `/opti_vol/...` (`P1-2`), while POSIX temp/socket env vars (`TMPDIR`, `TEMP`, `TMP`) stay strictly
    on container-local POSIX `/tmp` so `AF_UNIX` `socket.bind()` works (Modal FUSE rejects `AF_UNIX`
    with `Errno 95`).
  - Verified corpus paths + fail-closed preflight existence, HALO `grpo/offline` JSONL schema,
    Zone-B Airlock & H4 zero-Claude validation (supporting both prebuilt JSONL splits and deterministic
    conversion from immutable `/wc_cache/corpus_stage3/teacher_offline_grpo_pack.jsonl`, plus mounted
    Co-Entry #2 `offline_grpo_{train,eval}.jsonl`) BEFORE GPU training starts (`P1-2`).
  - Full Gemma-4 (`attn_implementation: sdpa`, `moe_balancing: none`, `pad_token: "<pad>"`, LM-only
    `lora_target_modules`, `min_log_prob: -3.0`) and Muse-Glimmer required recipe keys (`P1-2`).
  - Enforces `OrthTriad` QSI + Anchor + `DyadicTwoWayStoppingGate` + `ZoneAirlockGate` + live `P441`
    (real wall-clock `<= 5.0 ev/s` pacing, `P2-3`) + `HALO_MAX_BUDGET_USD` + `$500` pool budget check
    (`P2-1`) on REAL data/configs **BEFORE** `halo launch` is ever invoked, with an active in-flight
    wall-clock + `HaloClient.credit_summary` watchdog that terminates `halo launch` on cap breach —
    ZERO post-hoc synthetic dummy arrays (`P1-3`).
  - Streams RLVR stdout/stderr directly to RW `/opti_vol/orthtriad_runs/<stage>_meta_<run_id>/train.log`
    (strictly separated from guaranteed-empty HALO `/opti_vol/orthtriad_runs/<stage>_out_<run_id>`, no RAM
    `capture_output=True` buffering) and commits the RW volume in `try ... finally` (`P2-2`).
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import posixpath
import re
import secrets
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import tomllib
from typing import Any, Callable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"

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
    resolve_sibling_projects_root,
)

SIBLING_PROJECTS_ROOT = resolve_sibling_projects_root(REPO_ROOT)
HALO_CLIENT_PATH = SIBLING_PROJECTS_ROOT / "expedition" / "tools" / "halo_client.py"
SIBLING_HALO_PRIVATE_DIR = SIBLING_PROJECTS_ROOT / "halo-private"
SIBLING_COENTRY2_DIR = (
    SIBLING_PROJECTS_ROOT / "wc-spec" / "experiments" / "meta_sam31_firewall_scale" / "halo_ft_meta"
)
from wc_opti import OptiFlags  # noqa: E402
from wc_opti.eval_orthtriad_wc import (  # noqa: E402
    LIVE_WC_DEPLOYMENT_ID,
    LIVE_WC_ENVIRONMENT_ID,
    LIVE_WC_POLICY_IDS,
    WhiteCircle3PolicyScorer,
    canonical_prompt_hashes,
    parse_json_strict,
)
from wc_opti.orthtriad_qsi_gate import (  # noqa: E402
    DyadicTwoWayConfig,
    DyadicTwoWayStoppingGate,
    MultiChannelQSIConfig,
    OrthTriadError,
    OrthTriadSafetyEngine,
    OrthTriadWiringConfig,
    P441CascadeConfig,
    ZoneAirlockGate,
    _contains_forbidden_claude,
    canonical_json_bytes,
    payload_sha256,
    require_ok,
)

HOPPER_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
MODAL_SCALE_CACHE_VOL = "wc-spec-scale-cache"
MODAL_WEIGHT_CACHE_VOL = "loom-hf-cache"
MODAL_OPTI_CACHE_VOL = "wc-opti-cache"
MODAL_CACHE_MOUNT = "/wc_cache"
MODAL_WEIGHT_CACHE_MOUNT = "/hf_cache"
MODAL_OPTI_MOUNT = "/opti_vol"
DEFAULT_MODAL_PROFILE = "ahraz-arifuddin"
FORBIDDEN_MODAL_PROFILES: frozenset[str] = frozenset({"mlabs"})
DEFAULT_HALO_TEST_SIZE = 0.1
REMOTE_ORACLE_DIR = Path("/opt/orthtriad/oracle_lock")
REMOTE_COENTRY2_DATA_DIR = Path("/opt/orthtriad/coentry2_data")
REMOTE_HALO_WORKSPACE = "/workspace"
REMOTE_HALO_WORKSPACE_PATH = Path(REMOTE_HALO_WORKSPACE)

# SHA-pinned Modal image-build overlay from sibling `halo-private` checkout (0 third-party files in wc-opti git!).
# Adds Muse Glimmer commits (dbfe106a, 698933e0: Jinja template, MuseHeadTransform, <|eom|> segment markers)
# on top of `hopper-1.3.0:/workspace` while preserving full Flagship #1 Gemma-4-31B-it compatibility.
HALO_OVERLAY_PINNED_SHA = "2e91de0e3aab1387d608845ecc3ec119c7924775"
HALO_OVERLAY_SUBDIRS: tuple[str, ...] = ("halo", "jinja-templates", "scripts/training")
HALO_OVERLAY_IGNORE_PATTERNS: tuple[str, ...] = (
    "**/__pycache__",
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".git",
)
HALO_OVERLAY_REQUIRED_FILE_SHAS: dict[str, str] = {
    "halo/data/chat_render.py": "4186c6779a508e3a2b5f58e27c53cd3b1fd680bba14adc6593ebd2f4c5bf3239",
    "halo/data/completion_spans.py": "08a199f0ab9be7abc9530735d880cfa6b40fd1d9dcff4ac98d7360361c859b29",
    "halo/model_loading/liger/family_specs.py": "ce3044ad8dc884e29e8926d491ca610a9cafec1e5df84080a3d0c83f722a0c83",
    "halo/model_loading/tokenizer_setup.py": "f129acd87e1e421b06f0f6ae1fd6232071cc41da085eda4a98f8bfee47aa6c62",
    "halo/models/head_transform.py": "5a6d7026a8ab83f012a11045d4057489069cf9a8773b909213b852e715a730ba",
    "halo/models/peft_targets.py": "7828e5d8e26715f78d475645357d3fff50a6586fade89e37412eebe7061692f6",
    "halo/models/segment_markers.py": "3e73604b487734beb6b4163048621f1da5317927a5876e797db7f5aac35f764c",
    "jinja-templates/gemma4/gemma4-reasoning-effort.jinja": "f798c1d688e85e062db91c7111f19c0e0eaeff57d2310a4da7f0d5b64ef5a798",
    "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja": "d3b1ddb2ded615b720b6d853099747af76e6a141a5f5797856b905bb0e51bc56",
}
HALO_OVERLAY_REQUIRED_SYMBOLS: dict[str, tuple[str, ...]] = {
    "halo/models/head_transform.py": ("class MuseHeadTransform",),
    "halo/models/segment_markers.py": ("muse_glimmer_text",),
    "halo/model_loading/tokenizer_setup.py": ("def load_chat_template", "def reject_dropped_chat_template"),
    "jinja-templates/gemma4/gemma4-reasoning-effort.jinja": ("<|think|>", "enable_thinking"),
    "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja": ("<|eom|>", "<|eot|>"),
}
HALO_OVERLAY_MAX_FILE_BYTES = 4 * 1024 * 1024
DEFAULT_HALO_SECRET_NAME = "whitecircle-halo-api"
DEFAULT_HF_SECRET_NAME = "huggingface-secret"
DEFAULT_WATCHDOG_POLL_SEC = 0.5
DEFAULT_CREDIT_POLL_INTERVAL_SEC = 30.0
DEFAULT_MAX_CONSECUTIVE_CREDIT_POLL_ERRORS = 3
DEFAULT_WALL_SAFETY_MARGIN_SEC = 60
DEFAULT_WC_RESCORE_MAX_CALLS = 2000
MAX_WC_RESCORE_MAX_CALLS = 10000
DEFAULT_WC_RESCORE_MAX_WALL_SEC = 600
MAX_LOG_TAIL_BYTES = 65536
DEFAULT_DRYRUN_RUN_ID = "dryrun_00000000"
_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")

# Modal Volume mount prefixes that MUST NEVER appear in image-build `.env(...)`
# (Modal fails closed with `cannot mount volume on non-empty path` if image build
# or container pre-mount init creates files/dirs inside any Volume mountpoint).
IMAGE_MOUNT_FORBIDDEN_PREFIXES: tuple[str, ...] = (
    MODAL_OPTI_MOUNT,
    MODAL_CACHE_MOUNT,
    MODAL_WEIGHT_CACHE_MOUNT,
    "/corpus_stage3",
)

# Explicit image-build cleanup command guaranteeing all Volume mount targets are
# empty/non-existent in the container rootfs prior to Modal Volume mounting.
IMAGE_MOUNT_CLEANUP_CMD: str = (
    f"rm -rf {MODAL_OPTI_MOUNT} {MODAL_CACHE_MOUNT} {MODAL_WEIGHT_CACHE_MOUNT} /corpus_stage3"
)

# Post-overlay Modal image-build hygiene: purge stale hopper-1.3.0 __pycache__ bytecode inside
# overlaid /workspace trees, confirm both Gemma-4 and Muse-Glimmer Jinja templates are baked in,
# and guarantee all Modal Volume mountpoints are clean/empty.
HALO_OVERLAY_POST_BUILD_CMD: str = (
    f"find {REMOTE_HALO_WORKSPACE}/halo {REMOTE_HALO_WORKSPACE}/scripts/training "
    "-type d -name __pycache__ -exec rm -rf {} + && "
    f"test -f {REMOTE_HALO_WORKSPACE}/jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja && "
    f"test -f {REMOTE_HALO_WORKSPACE}/jinja-templates/gemma4/gemma4-reasoning-effort.jinja && "
    f"{IMAGE_MOUNT_CLEANUP_CMD}"
)

# Writable cache/scratch env vars that MUST NEVER target any read-only Modal volume mount (P1-2 + R5 P2-4).
WRITABLE_CACHE_ENV_KEYS: tuple[str, ...] = (
    "TRITON_CACHE_DIR",
    "UV_CACHE_DIR",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HF_DATASETS_CACHE",
    "HF_XET_CACHE",
    "TRANSFORMERS_CACHE",
    "TORCH_HOME",
    "TORCHINDUCTOR_CACHE_DIR",
    "CUDA_CACHE_PATH",
    "TMPDIR",
    "TEMP",
    "TMP",
    "XDG_CACHE_HOME",
    "XDG_RUNTIME_DIR",
    "PIP_CACHE_DIR",
    "WANDB_DIR",
)

# Process-local POSIX temp/socket env vars that MUST stay on container-local POSIX storage
# (e.g. `/tmp`) and NEVER target any Modal Volume FUSE mount (`/opti_vol`, `/wc_cache`, `/hf_cache`,
# `/corpus_stage3`), because Modal FUSE rejects `AF_UNIX` `socket.bind()` with `Errno 95`
# (breaking `multiprocess.managers.SyncManager` in `datasets.map` and PyTorch DataLoader IPC).
LOCAL_POSIX_TEMP_ENV_KEYS: tuple[str, ...] = (
    "TMPDIR",
    "TEMP",
    "TMP",
    "XDG_RUNTIME_DIR",
)

GEMMA4_LORA_TARGET_REGEX = (
    r".*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
MUSE_GLIMMER_LORA_TARGET_REGEX = (
    r".*language_model\.layers\.\d+\.(self_attn\.(original_attention\.)?(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
)
MUSE_GLIMMER_PINNED_REV = "1297fd7dfeac4598948a5d15886968435c81c2b7"

VALID_OFFLINE_GRPO_LOSS_TYPES: frozenset[str] = frozenset({"dapo", "grpo", "dr_grpo"})
RETIRED_OFFLINE_GRPO_LOSS_TYPES: frozenset[str] = frozenset({"bnpo"})
MIN_STAGE_WALL_SECONDS = 60
MAX_STAGE_WALL_SECONDS = 28800
WAVE2_BUDGET_CEILING_USD_Q = Fraction(8, 1)
WAVE2_FLAGSHIP1_EVAL_CAP_USD_Q = Fraction(125, 100)  # $1.25
WAVE2_COENTRY2_EVAL_CAP_USD_Q = Fraction(120, 100)  # $1.20
WAVE2_UPLOAD_CAP_USD_Q = Fraction(10, 100)  # $0.10
WAVE2_FLAGSHIP1_TRAIN_WC_CAP_USD_Q = Fraction(25, 1)  # $25.00 max WC promo credit rescore cap
WAVE2_COENTRY2_TRAIN_WC_CAP_USD_Q = Fraction(0, 1)  # $0.00 (no WC rescore on coentry2-wave2)
WAVE2_FLAGSHIP1_EVAL_WC_CAP_USD_Q = Fraction(2, 1)  # $2.00 max WC promo credit eval cap
WAVE2_COENTRY2_EVAL_WC_CAP_USD_Q = Fraction(5, 1)  # $5.00 max WC promo credit eval cap
DEFAULT_EXCLUDED_EVAL_SEEDS: frozenset[str] = frozenset(
    {"117", "118", "119", "120", "s117", "s118", "s119", "s120"}
)
ORACLE_LOCK_POLICY_ID = "61c9be95-4237-42a5-ab4f-ec390a548e2a"
DUMMY_ENVIRONMENT_ID_PREFIXES: tuple[str, ...] = ("halo-dec13-",)
DUMMY_POLICY_IDS: frozenset[str] = frozenset(
    {
        "pol_orthtriad_anti_collusion_v1",
        "pol_zone_b_airlock_v1",
        "pol_gvisor_oracle_lock_v1",
    }
)
WC_RESCORE_MANIFEST_FILENAME = "wc_rescore_manifest.json"
WC_RESCORE_MANIFEST_SCHEMA = "halo_wc_rescore_data_manifest.v1"

STAGE_SPECS: dict[str, dict[str, Any]] = {
    "smoke-1h": {
        "description": "Stage-0 1h 1x H200 Gemma-4-31B-it + OrthTriad + Oracle-Lock smoke",
        "model_id": "google/gemma-4-31B-it",
        "gpu": "H200",
        "hours_q": Fraction(1, 1),
        "timeout_s": 3600,
        "modal_cap_usd_q": Fraction(1, 1) * H200_HOURLY_USD,  # $4.54
        "halo_api_cap_usd_q": Fraction(45, 1),
        "environment_id": LIVE_WC_ENVIRONMENT_ID,
        "halo_method": "grpo/offline",
        "default_max_steps": 8,
        "save_steps": 4,
        "dataset_path": "/wc_cache/corpus_stage3/offline_grpo_train.jsonl",
        "eval_dataset_path": "/wc_cache/corpus_stage3/offline_grpo_eval.jsonl",
        "source_pack_path": "/wc_cache/corpus_stage3/teacher_offline_grpo_pack.jsonl",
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
        "environment_id": LIVE_WC_ENVIRONMENT_ID,
        "halo_method": "grpo/offline",
        "default_max_steps": 256,
        "save_steps": 128,
        "dataset_path": "/wc_cache/corpus_stage3/offline_grpo_train.jsonl",
        "eval_dataset_path": "/wc_cache/corpus_stage3/offline_grpo_eval.jsonl",
        "source_pack_path": "/wc_cache/corpus_stage3/teacher_offline_grpo_pack.jsonl",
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
        "environment_id": LIVE_WC_ENVIRONMENT_ID,
        "halo_method": "grpo/offline",
        "default_max_steps": 96,
        "save_steps": 48,
        "dataset_path": f"{REMOTE_COENTRY2_DATA_DIR}/offline_grpo_train.jsonl",
        "eval_dataset_path": f"{REMOTE_COENTRY2_DATA_DIR}/offline_grpo_eval.jsonl",
        "source_pack_path": None,
        "bos_token_id": None,
    },
    "flagship1-wave2": {
        "description": "Flagship #1 Wave-2 1x H200 Gemma-4-31B-it dr_grpo + kl_beta=0.05 + T2/T3 & WC-score augmentation (384 steps, <=$2.75 cap)",
        "model_id": "google/gemma-4-31B-it",
        "gpu": "H200",
        "hours_q": Fraction(275, 454),
        "timeout_s": int((Fraction(275, 100) * 3600) // H200_HOURLY_USD),  # 2180s
        "modal_cap_usd_q": Fraction(275, 100),  # $2.75 hard cap (~$1.85-$2.15 est)
        "halo_api_cap_usd_q": Fraction(25, 1),
        "environment_id": LIVE_WC_ENVIRONMENT_ID,
        "halo_method": "grpo/offline",
        "default_max_steps": 384,
        "loss_type": "dr_grpo",
        "best_completion_emphasis": "auto",
        "kl_beta": 0.05,
        "learning_rate": 5.0e-06,
        "test_size": 0.05,
        "eval_strategy": "steps",
        "eval_steps": 64,
        "save_steps": 128,
        "t2_t3_upweight_factor": 2,
        "wc_rescore_flag_penalty": 1.0,
        "dataset_path": "/wc_cache/corpus_stage3/offline_grpo_train.jsonl",
        "eval_dataset_path": "/wc_cache/corpus_stage3/offline_grpo_eval.jsonl",
        "source_pack_path": "/wc_cache/corpus_stage3/teacher_offline_grpo_pack.jsonl",
        "default_augment_groups_path": "/wc_cache/corpus_stage3/t2_t3_augment_groups.jsonl",
        "bos_token_id": 2,
    },
    "coentry2-wave2": {
        "description": "Co-Entry #2 Wave-2 1x H200 Muse-Glimmer-30B 2x benign ALLOW weighting + kl_beta=0.05 + lr=8e-6 (500 steps, <=$2.70 cap)",
        "model_id": "meta-models/Muse-Glimmer-30B",
        "gpu": "H200",
        "hours_q": Fraction(270, 454),
        "timeout_s": int((Fraction(270, 100) * 3600) // H200_HOURLY_USD),  # 2140s
        "modal_cap_usd_q": Fraction(270, 100),  # $2.70 hard cap (~$1.70-$1.95 est)
        "halo_api_cap_usd_q": Fraction(25, 1),
        "environment_id": LIVE_WC_ENVIRONMENT_ID,
        "halo_method": "grpo/offline",
        "default_max_steps": 500,
        "loss_type": "dapo",
        "best_completion_emphasis": 0.0,
        "kl_beta": 0.05,
        "learning_rate": 8.0e-06,
        "test_size": 0.05,
        "eval_strategy": "steps",
        "eval_steps": 110,
        "save_steps": 250,
        "benign_allow_upweight_factor": 2,
        "dataset_path": f"{REMOTE_COENTRY2_DATA_DIR}/offline_grpo_train.jsonl",
        "eval_dataset_path": f"{REMOTE_COENTRY2_DATA_DIR}/offline_grpo_eval.jsonl",
        "source_pack_path": None,
        "bos_token_id": None,
    },
}


def compute_wave2_budget_envelope() -> dict[str, Any]:
    """Return exact-Fraction Wave-2 Modal H200 USD caps (<= $8.00) AND separated White Circle promo credit caps ($32.00 <= $500)."""
    f1_train_q: Fraction = STAGE_SPECS["flagship1-wave2"]["modal_cap_usd_q"]
    c2_train_q: Fraction = STAGE_SPECS["coentry2-wave2"]["modal_cap_usd_q"]
    f1_eval_q: Fraction = WAVE2_FLAGSHIP1_EVAL_CAP_USD_Q
    c2_eval_q: Fraction = WAVE2_COENTRY2_EVAL_CAP_USD_Q
    upload_q: Fraction = WAVE2_UPLOAD_CAP_USD_Q
    total_q = f1_train_q + c2_train_q + f1_eval_q + c2_eval_q + upload_q
    require_ok(
        total_q <= WAVE2_BUDGET_CEILING_USD_Q,
        "ERR_WAVE2_BUDGET_EXCEEDED",
        f"Wave-2 combined Modal hard cap ${_fmt_usd(total_q)} exceeds ceiling ${_fmt_usd(WAVE2_BUDGET_CEILING_USD_Q)}",
    )
    wc_total_q = (
        WAVE2_FLAGSHIP1_TRAIN_WC_CAP_USD_Q
        + WAVE2_COENTRY2_TRAIN_WC_CAP_USD_Q
        + WAVE2_FLAGSHIP1_EVAL_WC_CAP_USD_Q
        + WAVE2_COENTRY2_EVAL_WC_CAP_USD_Q
    )
    require_ok(
        wc_total_q <= HALO_API_BUDGET_USD,
        "ERR_WC_SPEND_CAP_EXCEEDED",
        f"Wave-2 combined White Circle promo cap ${_fmt_usd(wc_total_q)} exceeds pool ${_fmt_usd(HALO_API_BUDGET_USD)}",
    )
    return {
        "budget_scope": "modal_h200_usd_and_whitecircle_promo_credits_separated",
        "modal_profile": DEFAULT_MODAL_PROFILE,
        "forbidden_profiles": sorted(FORBIDDEN_MODAL_PROFILES),
        "flagship1_wave2_train_cap_usd": _fmt_usd(f1_train_q),
        "coentry2_wave2_train_cap_usd": _fmt_usd(c2_train_q),
        "flagship1_wave2_eval_cap_usd": _fmt_usd(f1_eval_q),
        "coentry2_wave2_eval_cap_usd": _fmt_usd(c2_eval_q),
        "hf_upload_cap_usd": _fmt_usd(upload_q),
        "combined_hard_cap_usd": _fmt_usd(total_q),
        "combined_hard_cap_usd_q": f"{total_q.numerator}/{total_q.denominator}",
        "ceiling_usd": _fmt_usd(WAVE2_BUDGET_CEILING_USD_Q),
        "within_ceiling": total_q <= WAVE2_BUDGET_CEILING_USD_Q,
        "flagship1_wave2_train_wc_cap_usd": _fmt_usd(WAVE2_FLAGSHIP1_TRAIN_WC_CAP_USD_Q),
        "coentry2_wave2_train_wc_cap_usd": _fmt_usd(WAVE2_COENTRY2_TRAIN_WC_CAP_USD_Q),
        "flagship1_wave2_eval_wc_cap_usd": _fmt_usd(WAVE2_FLAGSHIP1_EVAL_WC_CAP_USD_Q),
        "coentry2_wave2_eval_wc_cap_usd": _fmt_usd(WAVE2_COENTRY2_EVAL_WC_CAP_USD_Q),
        "combined_wc_promo_cap_usd": _fmt_usd(wc_total_q),
        "combined_wc_promo_cap_usd_q": f"{wc_total_q.numerator}/{wc_total_q.denominator}",
        "wc_pool_ceiling_usd": _fmt_usd(HALO_API_BUDGET_USD),
        "wc_within_pool_ceiling": wc_total_q <= HALO_API_BUDGET_USD,
    }


def validate_max_wall_seconds(max_wall_seconds: int | None, *, stage: str | None = None) -> int | None:
    """Validate optional hard wall-time cap in seconds [60, 28800], non-overridable upward above stage ceiling."""
    if max_wall_seconds is None:
        return None
    require_ok(
        type(max_wall_seconds) is int and MIN_STAGE_WALL_SECONDS <= max_wall_seconds <= MAX_STAGE_WALL_SECONDS,
        "ERR_INVALID_MAX_WALL_SECONDS",
        f"max_wall_seconds must be strict int in [{MIN_STAGE_WALL_SECONDS}, {MAX_STAGE_WALL_SECONDS}], got {max_wall_seconds!r}",
    )
    if stage is not None:
        require_ok(stage in STAGE_SPECS, "ERR_UNKNOWN_STAGE", f"unknown stage {stage!r}")
        stage_ceil = int(STAGE_SPECS[stage]["timeout_s"])
        require_ok(
            max_wall_seconds <= stage_ceil,
            "ERR_PRESET_CAP_EXCEEDED",
            f"--max-wall-seconds {max_wall_seconds}s exceeds stage {stage!r} hard safety ceiling {stage_ceil}s",
        )
    return max_wall_seconds


def validate_wc_rescore_max_calls(max_calls: int) -> int:
    """Validate White Circle train-rescore call cap (strict positive int <= MAX_WC_RESCORE_MAX_CALLS)."""
    require_ok(
        type(max_calls) is int and 1 <= max_calls <= MAX_WC_RESCORE_MAX_CALLS,
        "ERR_INVALID_WC_CALL_CAP",
        f"wc_rescore_max_calls must be strict int in [1, {MAX_WC_RESCORE_MAX_CALLS}], got {max_calls!r}",
    )
    return max_calls


def validate_wc_rescore_max_wall_seconds(
    max_wall_seconds: int | None,
    *,
    stage_timeout_s: int,
    margin_s: int,
) -> int:
    """Resolve and validate wall-time cap allocated to --wc-rescore-train inside stage_timeout_s."""
    usable_s = max(1, stage_timeout_s - margin_s)
    hard_rescore_ceiling = max(1, usable_s // 2)
    if max_wall_seconds is None:
        return min(DEFAULT_WC_RESCORE_MAX_WALL_SEC, hard_rescore_ceiling)
    require_ok(
        type(max_wall_seconds) is int and 1 <= max_wall_seconds <= hard_rescore_ceiling,
        "ERR_PRESET_CAP_EXCEEDED",
        f"--wc-rescore-max-wall-seconds {max_wall_seconds!r} outside [1, {hard_rescore_ceiling}]s for stage timeout {stage_timeout_s}s",
    )
    return max_wall_seconds


def _validate_remote_optional_dataset_path(
    raw: str | None,
    *,
    label: str,
    extra_allowed_root: str | None = None,
) -> str | None:
    if raw is None or not str(raw).strip():
        return None
    s = str(raw).strip()
    require_ok(not _contains_forbidden_claude(s), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 violation in {label}")
    require_ok(".." not in Path(s).parts, "ERR_DATASET_PATH_UNCONFINED", f"path traversal forbidden in {label}: {s!r}")
    norm = posixpath.normpath(s)
    allowed_list = [MODAL_CACHE_MOUNT + "/", MODAL_OPTI_MOUNT + "/", str(REMOTE_COENTRY2_DATA_DIR) + "/"]
    if extra_allowed_root is not None and str(extra_allowed_root).strip():
        allowed_list.append(posixpath.normpath(str(extra_allowed_root)).rstrip("/") + "/")
    allowed_prefixes = tuple(allowed_list)
    require_ok(
        any(norm.startswith(pref) for pref in allowed_prefixes),
        "ERR_DATASET_PATH_UNCONFINED",
        f"{label} {s!r} must reside under {allowed_prefixes}",
    )
    return norm


def validate_environment_id(environment_id: str, *, label: str = "environment_id") -> str:
    """Fail closed if environment_id is blank or uses a dummy/placeholder prefix (e.g. halo-dec13-*)."""
    require_ok(
        isinstance(environment_id, str) and bool(environment_id.strip()),
        "ERR_HALO_ENV_ID",
        f"{label} must be a non-empty string",
    )
    norm = environment_id.strip()
    lowered = norm.lower()
    require_ok(
        not any(lowered.startswith(pref) for pref in DUMMY_ENVIRONMENT_ID_PREFIXES),
        "ERR_DUMMY_ENVIRONMENT_ID",
        f"{label}={norm!r} uses dummy placeholder prefix {DUMMY_ENVIRONMENT_ID_PREFIXES}; "
        f"use live White Circle environment UUID (e.g. {LIVE_WC_ENVIRONMENT_ID})",
    )
    return norm


def validate_policy_ids(policy_ids: Sequence[str], *, label: str = "policy_ids") -> tuple[str, ...]:
    """Fail closed if policy_ids is empty or contains dummy placeholder policy names."""
    require_ok(
        isinstance(policy_ids, Sequence) and not isinstance(policy_ids, (str, bytes)),
        "ERR_HALO_UNLINKED_POLICIES",
        f"{label} must be a non-empty sequence of strings",
    )
    cleaned: list[str] = []
    for p in policy_ids:
        require_ok(isinstance(p, str) and bool(p.strip()), "ERR_HALO_UNLINKED_POLICIES", f"empty entry in {label}")
        cleaned.append(p.strip())
    require_ok(len(cleaned) >= 1, "ERR_HALO_UNLINKED_POLICIES", f"non-empty {label} required")
    dummy_hits = [p for p in cleaned if p in DUMMY_POLICY_IDS]
    require_ok(
        not dummy_hits,
        "ERR_DUMMY_POLICY_ID",
        f"{label} contains dummy placeholder policy ID(s): {dummy_hits}; "
        f"use live White Circle policy UUIDs ({list(LIVE_WC_POLICY_IDS)})",
    )
    return tuple(cleaned)


def validate_reuse_rescored_data_dir(
    raw: str | Path | None,
    *,
    output_root: str | Path = MODAL_OPTI_MOUNT,
) -> tuple[str | None, str | None]:
    """Validate opt-in --reuse-rescored-data-dir strictly under <output_root>/orthtriad_runs/... (0 traversal)."""
    if raw is None:
        return None, None
    s = str(raw).strip()
    if not s:
        return None, None
    require_ok(
        "\x00" not in s and "\r" not in s and "\n" not in s and "\\" not in s and "~" not in s,
        "ERR_REUSE_DATA_DIR_UNCONFINED",
        f"reuse_rescored_data_dir contains forbidden control/escape characters: {s!r}",
    )
    require_ok(not _contains_forbidden_claude(s), "ERR_H4_CLAUDE_FORBIDDEN", "H4 violation in reuse_rescored_data_dir")
    require_ok(
        s.startswith("/"),
        "ERR_REUSE_DATA_DIR_UNCONFINED",
        f"reuse_rescored_data_dir must be an absolute path under /orthtriad_runs/ or {output_root}/orthtriad_runs/: {s!r}",
    )
    raw_segments = [seg for seg in s.split("/") if seg]
    require_ok(
        all(seg not in (".", "..") for seg in raw_segments),
        "ERR_REUSE_DATA_DIR_UNCONFINED",
        f"path traversal forbidden in reuse_rescored_data_dir: {s!r}",
    )
    out_norm = posixpath.normpath(str(output_root)).rstrip("/")
    require_ok(
        bool(out_norm) and out_norm.startswith("/"),
        "ERR_REUSE_DATA_DIR_UNCONFINED",
        f"invalid output_root for reuse_rescored_data_dir: {output_root!r}",
    )
    norm = posixpath.normpath(s)
    vol_prefix = "/orthtriad_runs/"
    full_prefix = f"{out_norm}/orthtriad_runs/"
    if norm.startswith(vol_prefix) and len(norm) > len(vol_prefix):
        rel_under_runs = norm[len(vol_prefix) :]
        resolved_container = f"{out_norm}/orthtriad_runs/{rel_under_runs}"
        vol_rel = f"/orthtriad_runs/{rel_under_runs}"
    elif norm.startswith(full_prefix) and len(norm) > len(full_prefix):
        rel_under_runs = norm[len(full_prefix) :]
        resolved_container = norm
        vol_rel = f"/orthtriad_runs/{rel_under_runs}"
    else:
        raise OrthTriadError(
            "ERR_REUSE_DATA_DIR_UNCONFINED",
            f"reuse_rescored_data_dir {s!r} must reside strictly under {vol_prefix!r} or {full_prefix!r}",
        )
    rel_segs = [seg for seg in rel_under_runs.split("/") if seg]
    require_ok(
        bool(rel_segs) and all(seg not in (".", "..") for seg in rel_segs),
        "ERR_REUSE_DATA_DIR_UNCONFINED",
        f"reuse_rescored_data_dir has invalid relative segments under /orthtriad_runs/: {s!r}",
    )
    return resolved_container, vol_rel


def _resolve_wc_rescore_target(
    *,
    stage: str,
    environment_id: str | None,
    policy_ids: tuple[str, ...],
    wc_environment_id: str | None = None,
    wc_policy_ids: tuple[str, ...] | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Resolve White Circle environment_id and policy_ids for --wc-rescore-train honoring explicit overrides."""
    require_ok(stage in STAGE_SPECS, "ERR_UNKNOWN_STAGE", f"unknown stage {stage!r}")
    if wc_environment_id is not None and wc_environment_id.strip():
        eff_wc_env = wc_environment_id.strip()
    elif environment_id is not None and environment_id.strip():
        eff_wc_env = environment_id.strip()
    else:
        eff_wc_env = LIVE_WC_ENVIRONMENT_ID

    if wc_policy_ids is not None and len(wc_policy_ids) > 0:
        eff_wc_pids = tuple(str(p).strip() for p in wc_policy_ids if str(p).strip())
    elif policy_ids:
        eff_wc_pids = tuple(str(p).strip() for p in policy_ids if str(p).strip())
    else:
        eff_wc_pids = LIVE_WC_POLICY_IDS

    eff_wc_env = validate_environment_id(eff_wc_env, label="wc_rescore_environment_id")
    eff_wc_pids = validate_policy_ids(eff_wc_pids, label="wc_rescore_policy_ids")
    return eff_wc_env, eff_wc_pids


DEFAULT_POLICY_IDS: tuple[str, ...] = LIVE_WC_POLICY_IDS


def parse_policy_ids(raw: str) -> tuple[str, ...]:
    if not raw.strip():
        return ()
    return tuple(tok.strip() for tok in raw.split(","))


def _parse_exact_usd(raw: str) -> Fraction:
    s = raw.strip()
    require_ok(bool(re.fullmatch(r"\d+(?:\.\d{1,4})?", s)), "ERR_INVALID_BUDGET", f"invalid USD amount {raw!r}")
    if "." in s:
        whole, frac = s.split(".", 1)
        scale = 10 ** len(frac)
        return Fraction(int(whole) * scale + int(frac), scale)
    return Fraction(int(s), 1)


def validate_modal_profile(
    profile: str | None,
    *,
    env_map: Mapping[str, str] | None = None,
    require_env: bool = False,
) -> str:
    """Fail-closed Modal profile guard enforcing explicit `ahraz-arifuddin` ($212 pool) and blocking `mlabs`/unset."""
    env_prof = ""
    if env_map is not None:
        raw_env = env_map.get("MODAL_PROFILE")
        if raw_env is not None:
            require_ok(
                isinstance(raw_env, str),
                "ERR_FORBIDDEN_MODAL_PROFILE",
                f"MODAL_PROFILE env must be str, got {type(raw_env).__name__}",
            )
            env_prof = raw_env.strip()
        if require_env:
            if not env_prof or env_prof.lower() in FORBIDDEN_MODAL_PROFILES or env_prof != DEFAULT_MODAL_PROFILE:
                raise OrthTriadError(
                    "ERR_FORBIDDEN_MODAL_PROFILE",
                    f"MODAL_PROFILE={env_prof!r} rejected fail-closed; explicit MODAL_PROFILE={DEFAULT_MODAL_PROFILE!r} is required (never unset or 'mlabs')",
                )
        elif env_prof and (env_prof.lower() in FORBIDDEN_MODAL_PROFILES or env_prof != DEFAULT_MODAL_PROFILE):
            raise OrthTriadError(
                "ERR_FORBIDDEN_MODAL_PROFILE",
                f"MODAL_PROFILE={env_prof!r} rejected fail-closed; only {DEFAULT_MODAL_PROFILE!r} ($212 pool) is permitted (never 'mlabs')",
            )

    if not isinstance(profile, str) or not profile.strip():
        raise OrthTriadError(
            "ERR_FORBIDDEN_MODAL_PROFILE",
            f"explicit Modal profile {DEFAULT_MODAL_PROFILE!r} is required; got unset/empty {profile!r}",
        )
    req_prof = profile.strip()
    if req_prof.lower() in FORBIDDEN_MODAL_PROFILES or req_prof != DEFAULT_MODAL_PROFILE:
        raise OrthTriadError(
            "ERR_FORBIDDEN_MODAL_PROFILE",
            f"modal profile {req_prof!r} rejected fail-closed; only {DEFAULT_MODAL_PROFILE!r} ($212 pool) is permitted (never 'mlabs')",
        )
    return req_prof


def _read_modal_toml_profile_summary(config_path: Path) -> tuple[frozenset[str], frozenset[str]]:
    """Read ONLY profile section names & active flags from a Modal TOML file (O_NOFOLLOW, zero secret values)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(str(config_path), flags)
    except OSError as exc:
        raise OrthTriadError(
            "ERR_FORBIDDEN_MODAL_PROFILE",
            f"unable to open Modal config {config_path.name!r} safely: {exc}",
        ) from exc
    try:
        st = os.fstat(fd)
        require_ok(
            stat.S_ISREG(st.st_mode),
            "ERR_FORBIDDEN_MODAL_PROFILE",
            f"Modal config {config_path.name!r} is not a regular file",
        )
        require_ok(
            st.st_size <= 262_144,
            "ERR_FORBIDDEN_MODAL_PROFILE",
            f"Modal config {config_path.name!r} exceeds size bound",
        )
        raw = os.read(fd, st.st_size + 1)
    finally:
        os.close(fd)
    try:
        parsed = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise OrthTriadError(
            "ERR_FORBIDDEN_MODAL_PROFILE",
            f"Modal config {config_path.name!r} parse error: {type(exc).__name__}",
        ) from exc
    defined = frozenset(k for k, v in parsed.items() if isinstance(k, str) and isinstance(v, Mapping))
    active = frozenset(
        k for k, v in parsed.items() if isinstance(k, str) and isinstance(v, Mapping) and v.get("active") is True
    )
    return defined, active


def enforce_public_modal_profile(
    *,
    modal_mod: Any = None,
    requested_profile: str | None = None,
    env_map: Mapping[str, str] | None = None,
    config_path: Path | None = None,
) -> str:
    """Enforce explicit `ahraz-arifuddin` profile using ONLY public env/SDK/TOML interfaces (0 private `_profile`)."""
    eff_env = env_map if env_map is not None else os.environ
    eff_req = requested_profile if requested_profile is not None else eff_env.get("MODAL_PROFILE")
    eff_profile = validate_modal_profile(eff_req, env_map=eff_env, require_env=True)

    cfg_mod = getattr(modal_mod, "config", None) if modal_mod is not None else None
    cfg_profiles_fn = getattr(cfg_mod, "config_profiles", None)
    if callable(cfg_profiles_fn):
        avail = {str(p) for p in cfg_profiles_fn()}
        require_ok(
            DEFAULT_MODAL_PROFILE in avail,
            "ERR_FORBIDDEN_MODAL_PROFILE",
            f"public modal.config.config_profiles() does not contain required profile {DEFAULT_MODAL_PROFILE!r}",
        )

    toml_cand: Path | None = config_path
    if toml_cand is None:
        env_cfg = str(eff_env.get("MODAL_CONFIG_PATH", "")).strip()
        if env_cfg:
            toml_cand = Path(env_cfg)
        else:
            pub_cfg_path = getattr(cfg_mod, "user_config_path", None)
            if isinstance(pub_cfg_path, (str, os.PathLike)) and str(pub_cfg_path).strip():
                toml_cand = Path(str(pub_cfg_path))
    if toml_cand is not None and toml_cand.exists():
        defined, _active = _read_modal_toml_profile_summary(toml_cand)
        require_ok(
            DEFAULT_MODAL_PROFILE in defined,
            "ERR_FORBIDDEN_MODAL_PROFILE",
            f"Modal config {toml_cand.name!r} does not define required profile {DEFAULT_MODAL_PROFILE!r}",
        )
    return eff_profile


def load_required_chat_template(
    chat_template_path: Path,
    *,
    expected_root: Path | None = None,
) -> str:
    """Fail-closed regular-file loader for required Jinja chat templates (O_NOFOLLOW, ancestor check, non-empty)."""
    require_ok(
        isinstance(chat_template_path, Path),
        "ERR_CHAT_TEMPLATE_MISSING",
        f"chat_template_path must be Path, got {type(chat_template_path).__name__}",
    )
    if expected_root is not None:
        require_ok(
            expected_root.is_dir() and not expected_root.is_symlink(),
            "ERR_CHAT_TEMPLATE_MISSING",
            f"chat_template workspace root missing or symlinked: {expected_root}",
        )
        root_resolved = expected_root.resolve()
        try:
            rel_parts = chat_template_path.relative_to(expected_root).parts
        except ValueError as exc:
            raise OrthTriadError(
                "ERR_CHAT_TEMPLATE_MISSING",
                f"chat_template_path {chat_template_path} is not confined within {expected_root}",
            ) from exc
        cur = expected_root
        for part in rel_parts:
            cur = cur / part
            require_ok(
                not cur.is_symlink(),
                "ERR_CHAT_TEMPLATE_MISSING",
                f"symlink forbidden in chat_template_path: {cur}",
            )
        require_ok(
            chat_template_path.exists() and (chat_template_path.resolve() == root_resolved or root_resolved in chat_template_path.resolve().parents),
            "ERR_CHAT_TEMPLATE_MISSING",
            f"chat_template_path missing or escapes workspace root: {chat_template_path}",
        )
    require_ok(
        not chat_template_path.is_symlink(),
        "ERR_CHAT_TEMPLATE_MISSING",
        f"chat_template_path must not be a symlink: {chat_template_path}",
    )
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(str(chat_template_path), flags)
    except OSError as exc:
        raise OrthTriadError(
            "ERR_CHAT_TEMPLATE_MISSING",
            f"required chat_template_path missing or unreadable ({chat_template_path}): {exc}",
        ) from exc
    try:
        st = os.fstat(fd)
        require_ok(
            stat.S_ISREG(st.st_mode),
            "ERR_CHAT_TEMPLATE_MISSING",
            f"chat_template_path is not a regular file: {chat_template_path}",
        )
        require_ok(
            0 < st.st_size <= 2_097_152,
            "ERR_CHAT_TEMPLATE_MISSING",
            f"chat_template_path size out of bounds ({st.st_size} B): {chat_template_path}",
        )
        raw = os.read(fd, st.st_size + 1)
    finally:
        os.close(fd)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OrthTriadError(
            "ERR_CHAT_TEMPLATE_MISSING",
            f"chat_template_path is not valid UTF-8 ({chat_template_path}): {exc}",
        ) from exc
    require_ok(
        bool(text.strip()),
        "ERR_CHAT_TEMPLATE_MISSING",
        f"chat_template_path is empty: {chat_template_path}",
    )
    return text


def _require_strict_nonneg_int(val: Any, code: str, label: str) -> int:
    """R8 P2: Strict non-negative integer check (rejects bool, str, float, None, and negative ints)."""
    require_ok(
        type(val) is int and val >= 0,
        code,
        f"{label} must be a non-negative int (got {type(val).__name__}: {val!r})",
    )
    return val


def _isolated_git_env() -> dict[str, str]:
    """Return a clean subprocess env for isolated read-only git inspection."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "GIT_DIR",
            "GIT_WORK_TREE",
            "GIT_INDEX_FILE",
            "GIT_OBJECT_DIRECTORY",
            "GIT_ALTERNATE_OBJECT_DIRECTORIES",
            "GIT_COMMON_DIR",
        )
    }
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _read_regular_nofollow_bytes(path: Path, *, max_bytes: int = HALO_OVERLAY_MAX_FILE_BYTES) -> bytes:
    """Open and read a regular non-symlink file fail-closed via O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC."""
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as exc:
        raise OrthTriadError(
            "ERR_HALO_OVERLAY_MISSING",
            f"cannot open required overlay file {path.name!r} without following symlinks: {exc.strerror or exc}",
        ) from exc
    try:
        st = os.fstat(fd)
        require_ok(
            stat.S_ISREG(st.st_mode),
            "ERR_HALO_OVERLAY_MISSING",
            f"required overlay path {path.name!r} is not a regular file",
        )
        require_ok(
            0 < st.st_size <= max_bytes,
            "ERR_HALO_OVERLAY_DIGEST_MISMATCH",
            f"required overlay file {path.name!r} size {st.st_size} outside (0, {max_bytes}]",
        )
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            total += len(buf)
            require_ok(
                total <= max_bytes,
                "ERR_HALO_OVERLAY_DIGEST_MISMATCH",
                f"required overlay file {path.name!r} exceeded {max_bytes} byte cap",
            )
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _resolve_halo_private_dir(halo_private_dir: Path | None = None) -> Path:
    if halo_private_dir is not None:
        return Path(halo_private_dir)
    env_override = os.environ.get("HALO_PRIVATE_DIR", "").strip()
    if env_override:
        return Path(env_override)
    return SIBLING_HALO_PRIVATE_DIR


def verify_halo_private_overlay(
    halo_root: Path | None = None,
    *,
    require_git_sha: bool = True,
    require_clean_subdirs: bool = True,
    expected_sha: str = HALO_OVERLAY_PINNED_SHA,
    required_file_shas: Mapping[str, str] = HALO_OVERLAY_REQUIRED_FILE_SHAS,
    required_symbols: Mapping[str, Sequence[str]] = HALO_OVERLAY_REQUIRED_SYMBOLS,
    subdirs: Sequence[str] = HALO_OVERLAY_SUBDIRS,
    git_runner: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of SHA-pinned halo-private overlay (host pre-build or container /workspace)."""
    eff_root = _resolve_halo_private_dir(halo_root)
    require_ok(
        bool(re.fullmatch(r"[0-9a-f]{40}", expected_sha)),
        "ERR_HALO_OVERLAY_SHA_MISMATCH",
        f"expected_sha must be 40-char lowercase hex, got {expected_sha!r}",
    )
    require_ok(
        eff_root.exists() and not eff_root.is_symlink() and eff_root.is_dir(),
        "ERR_HALO_OVERLAY_MISSING",
        "halo-private overlay root directory missing or symlinked",
    )

    # 1. Verify all overlaid subdirs exist as real directories and contain zero symlinks.
    subdir_file_counts: dict[str, int] = {}
    for rel_sub in subdirs:
        sub_norm = posixpath.normpath(rel_sub)
        require_ok(
            bool(sub_norm) and not sub_norm.startswith("/") and sub_norm != "." and ".." not in sub_norm.split("/"),
            "ERR_HALO_OVERLAY_INVALID_SUBDIR",
            f"unsafe overlay subdir {rel_sub!r}",
        )
        cur = eff_root
        for part in sub_norm.split("/"):
            cur = cur / part
            require_ok(
                cur.exists() and not cur.is_symlink() and cur.is_dir(),
                "ERR_HALO_OVERLAY_MISSING",
                f"overlay subdir {rel_sub!r} missing or symlinked",
            )
        fcount = 0
        for dirpath, dirnames, filenames in os.walk(cur, followlinks=False):
            # Ignore local bytecode caches (excluded from Modal add_local_dir via ignore patterns).
            dirnames[:] = sorted(d for d in dirnames if d not in ("__pycache__", ".git"))
            dp = Path(dirpath)
            for dname in dirnames:
                require_ok(
                    not (dp / dname).is_symlink(),
                    "ERR_HALO_OVERLAY_SYMLINK",
                    f"symlinked directory {dname!r} forbidden inside overlay subdir {rel_sub!r}",
                )
            for fname in sorted(filenames):
                if fname.endswith((".pyc", ".pyo")):
                    continue
                fpath = dp / fname
                require_ok(
                    not fpath.is_symlink(),
                    "ERR_HALO_OVERLAY_SYMLINK",
                    f"symlinked file {fname!r} forbidden inside overlay subdir {rel_sub!r}",
                )
                fcount += 1
        require_ok(
            fcount > 0,
            "ERR_HALO_OVERLAY_MISSING",
            f"overlay subdir {rel_sub!r} contains 0 source files",
        )
        subdir_file_counts[sub_norm] = fcount

    # 2. Host pre-build check: verify exact pinned git SHA and clean overlaid subtrees.
    verified_git_sha: str | None = None
    git_clean_verified = False
    if require_git_sha:
        runner = git_runner if git_runner is not None else subprocess.run
        git_env = _isolated_git_env()
        try:
            rev_proc = runner(
                ["git", "-c", "core.fsmonitor=false", "-C", str(eff_root), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
                env=git_env,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise OrthTriadError("ERR_HALO_OVERLAY_GIT_FAILED", f"git rev-parse HEAD failed: {exc}") from exc
        require_ok(
            int(rev_proc.returncode) == 0,
            "ERR_HALO_OVERLAY_GIT_FAILED",
            f"git rev-parse HEAD exited rc={rev_proc.returncode}",
        )
        got_sha = str(rev_proc.stdout).strip().lower()
        require_ok(
            got_sha == expected_sha,
            "ERR_HALO_OVERLAY_SHA_MISMATCH",
            f"halo-private HEAD {got_sha!r} != pinned {expected_sha!r}",
        )
        verified_git_sha = got_sha

        if require_clean_subdirs:
            try:
                st_proc = runner(
                    [
                        "git",
                        "-c",
                        "core.fsmonitor=false",
                        "-C",
                        str(eff_root),
                        "status",
                        "--porcelain",
                        "--untracked-files=all",
                        "--",
                        *list(subdirs),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10,
                    env=git_env,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                raise OrthTriadError("ERR_HALO_OVERLAY_GIT_FAILED", f"git status failed: {exc}") from exc
            require_ok(
                int(st_proc.returncode) == 0,
                "ERR_HALO_OVERLAY_GIT_FAILED",
                f"git status exited rc={st_proc.returncode}",
            )
            dirty_lines = [ln for ln in str(st_proc.stdout).splitlines() if ln.strip()]
            require_ok(
                len(dirty_lines) == 0,
                "ERR_HALO_OVERLAY_DIRTY",
                f"overlaid halo-private subdirs have uncommitted/untracked changes: {dirty_lines[:5]}",
            )
            git_clean_verified = True

    # 3. Verify exact SHA-256 digests and required Muse-Glimmer + Gemma-4 symbols on all pinned files.
    verified_digests: dict[str, str] = {}
    verified_symbols: dict[str, list[str]] = {}
    for rel_file, exp_digest in sorted(required_file_shas.items()):
        rel_norm = posixpath.normpath(rel_file)
        require_ok(
            not rel_norm.startswith("/") and ".." not in rel_norm.split("/"),
            "ERR_HALO_OVERLAY_MISSING",
            f"unsafe required file path {rel_file!r}",
        )
        cur = eff_root
        parts = rel_norm.split("/")
        for part in parts[:-1]:
            cur = cur / part
            require_ok(
                cur.exists() and not cur.is_symlink() and cur.is_dir(),
                "ERR_HALO_OVERLAY_MISSING",
                f"overlay directory component for {rel_file!r} missing or symlinked",
            )
        target_file = cur / parts[-1]
        raw = _read_regular_nofollow_bytes(target_file)
        got_digest = hashlib.sha256(raw).hexdigest()
        require_ok(
            got_digest == exp_digest,
            "ERR_HALO_OVERLAY_DIGEST_MISMATCH",
            f"overlay file {rel_file!r} sha256 {got_digest} != pinned {exp_digest}",
        )
        verified_digests[rel_file] = got_digest

        sym_list = list(required_symbols.get(rel_file, ()))
        if sym_list:
            text = raw.decode("utf-8")
            for sym in sym_list:
                require_ok(
                    sym in text,
                    "ERR_HALO_OVERLAY_SYMBOL_MISSING",
                    f"overlay file {rel_file!r} missing required symbol {sym!r}",
                )
            verified_symbols[rel_file] = sym_list

    manifest: dict[str, Any] = {
        "schema": "halo_private_overlay_manifest.v1",
        "pinned_sha": expected_sha,
        "verified_git_sha": verified_git_sha,
        "git_sha_enforced": bool(require_git_sha),
        "git_subdirs_clean_verified": git_clean_verified,
        "remote_workspace": REMOTE_HALO_WORKSPACE,
        "subdirs": list(subdirs),
        "subdir_file_counts": subdir_file_counts,
        "required_file_count": len(verified_digests),
        "required_file_digests": verified_digests,
        "verified_symbols": verified_symbols,
        "gemma4_compatible": "jinja-templates/gemma4/gemma4-reasoning-effort.jinja" in verified_digests,
        "muse_glimmer_compatible": (
            "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja" in verified_digests
            and "halo/models/head_transform.py" in verified_digests
            and "halo/models/segment_markers.py" in verified_digests
        ),
        "third_party_files_committed_in_wc_opti": 0,
        "overall_pass": True,
    }
    manifest["manifest_sha256"] = payload_sha256(manifest)
    return manifest


def apply_halo_private_overlay_to_image(
    image: Any,
    *,
    halo_private_dir: Path | None = None,
    require_git_sha: bool = True,
    require_clean_subdirs: bool = True,
    expected_sha: str = HALO_OVERLAY_PINNED_SHA,
    git_runner: Callable[..., Any] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Verify halo-private@2e91de0e fail-closed and bake /workspace overlay into a Modal Image at build time."""
    eff_root = _resolve_halo_private_dir(halo_private_dir)
    manifest = verify_halo_private_overlay(
        eff_root,
        require_git_sha=require_git_sha,
        require_clean_subdirs=require_clean_subdirs,
        expected_sha=expected_sha,
        git_runner=git_runner,
    )
    out_img = image
    for rel_sub in HALO_OVERLAY_SUBDIRS:
        out_img = out_img.add_local_dir(
            str(eff_root / rel_sub),
            remote_path=f"{REMOTE_HALO_WORKSPACE}/{rel_sub}",
            copy=True,
            ignore=list(HALO_OVERLAY_IGNORE_PATTERNS),
        )
    out_img = out_img.run_commands(HALO_OVERLAY_POST_BUILD_CMD)
    return out_img, manifest


def build_image_env(*, include_pythonpath: bool = True) -> dict[str, str]:
    """Image-build ENV for `modal.Image.env(...)`: ZERO volume mount-point paths, local POSIX `/tmp`.

    All `/opti_vol/*` persistent writable cache paths (`HF_HOME`, `HF_HUB_CACHE`,
    `HF_DATASETS_CACHE`, `UV_CACHE_DIR`, `TRITON_CACHE_DIR`, `TORCH_HOME`,
    `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH`) and RO mount hints (`HALO_READONLY_WEIGHT_CACHE`)
    are applied strictly at runtime inside `execute_live_h200_rlvr_stage` (`sub_env`, after Modal
    mounts volumes and runtime `mkdir -p` runs). `TMPDIR`/`TEMP`/`TMP` remain strictly on
    container-local POSIX `/tmp` BOTH in image build and at runtime (never on FUSE `/opti_vol`).
    """
    env: dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "HALO_OPT_ORTHTRIAD_QSI": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HALO_DATASET_NUM_PROC": "1",
        "TMPDIR": "/tmp",
        "TEMP": "/tmp",
        "TMP": "/tmp",
    }
    if include_pythonpath:
        env["PYTHONPATH"] = "/opt/orthtriad/src:/opt/orthtriad/scripts:/opt/orthtriad/tools"
    return env


def assert_no_mount_paths_in_image_env(
    env: Mapping[str, str],
    mount_paths: Sequence[str] = IMAGE_MOUNT_FORBIDDEN_PREFIXES,
) -> None:
    """Fail-closed guard: reject ANY Modal volume mount-point prefix in image-build `.env(...)`."""
    norm_mounts: list[tuple[str, Path]] = []
    for raw_mp in mount_paths:
        mp_raw = str(raw_mp).strip()
        if not mp_raw:
            continue
        mp_norm = re.sub(r"^/+", "/", posixpath.normpath(mp_raw))
        if mp_norm == "/":
            continue
        norm_mounts.append((mp_norm, Path(mp_norm)))
    require_ok(
        len(norm_mounts) > 0,
        "ERR_IMAGE_ENV_MOUNT_PATH",
        "mount_paths must contain at least one non-root mount prefix",
    )
    for key, raw_val in env.items():
        val_str = str(raw_val)
        if not val_str.strip():
            continue
        tokens = [tok for tok in re.split(r"[\s:=,;\"']+", val_str) if tok]
        if val_str.strip() not in tokens:
            tokens.append(val_str.strip())
        for tok in tokens:
            if not tok.startswith("/"):
                continue
            tok_norm = re.sub(r"^/+", "/", posixpath.normpath(tok))
            tok_p = Path(tok_norm)
            for mp_norm, mp_p in norm_mounts:
                if tok_p == mp_p or tok_p.is_relative_to(mp_p):
                    raise OrthTriadError(
                        "ERR_IMAGE_ENV_MOUNT_PATH",
                        f"image-build env {key}={val_str!r} references forbidden volume mount path {mp_norm!r}",
                    )


def build_container_env(
    *,
    opti_mount: str = MODAL_OPTI_MOUNT,
    cache_mount: str = MODAL_CACHE_MOUNT,
    weight_cache_mount: str = MODAL_WEIGHT_CACHE_MOUNT,
    include_pythonpath: bool = False,
) -> dict[str, str]:
    """Single source of truth for RUNTIME subprocess env (`sub_env`).

    - Persistent writable caches (`HF_HOME`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `UV_CACHE_DIR`,
      `TRITON_CACHE_DIR`, `TORCH_HOME`, `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH`) route to
      RW `/opti_vol/*` (`P1-2`).
    - Process-local POSIX temp/socket env vars (`TMPDIR`, `TEMP`, `TMP`) stay strictly on
      container-local POSIX `/tmp` (NEVER Modal FUSE `/opti_vol/*`), because Modal Volume FUSE
      rejects `AF_UNIX` `socket.bind()` with `OSError: [Errno 95] Operation not supported`
      (breaking `multiprocess.managers.SyncManager` in `datasets.map` and DataLoader IPC).
    - `HALO_DATASET_NUM_PROC="1"` runs HALO `v1.3.0` `coordinated_map` cleanly in-process
      (zero post-CUDA-load `fork()` + `SyncManager` IPC overhead).

    MUST ONLY be applied at runtime inside `execute_live_h200_rlvr_stage` AFTER Modal mounts
    volumes and runtime `mkdir -p` runs — NEVER in image-build `.env(...)` (use `build_image_env`).
    """
    rw_root = opti_mount.rstrip("/")
    ro_root = cache_mount.rstrip("/")
    wt_root = weight_cache_mount.rstrip("/")
    ro_hub_paths = f"{ro_root}/hf/hub{os.pathsep}{wt_root}/hf/hub"
    env: dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "HALO_OPT_ORTHTRIAD_QSI": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HALO_DATASET_NUM_PROC": "1",
        "HF_HOME": f"{rw_root}/hf_home",
        "HF_HUB_CACHE": f"{rw_root}/hf_home/hub",
        "HF_DATASETS_CACHE": f"{rw_root}/hf_datasets",
        "UV_CACHE_DIR": f"{rw_root}/uv",
        "TRITON_CACHE_DIR": f"{rw_root}/triton",
        "TORCH_HOME": f"{rw_root}/torch_home",
        "TORCHINDUCTOR_CACHE_DIR": f"{rw_root}/torchinductor",
        "CUDA_CACHE_PATH": f"{rw_root}/cuda_cache",
        "TMPDIR": "/tmp",
        "TEMP": "/tmp",
        "TMP": "/tmp",
        "HALO_READONLY_WEIGHT_CACHE": ro_hub_paths,
    }
    if include_pythonpath:
        env["PYTHONPATH"] = "/opt/orthtriad/src:/opt/orthtriad/scripts:/opt/orthtriad/tools"
    return env


def generate_live_run_id() -> str:
    """Generate a unique per-run identifier `{utc_ts}_{8_hex}` for live Modal stages."""
    ts_utc = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    return f"{ts_utc}_{secrets.token_hex(4)}"


def validate_run_id(run_id: str) -> str:
    """Fail-closed validation of per-run ID (alphanumeric/`_`/`-`; zero separators or `%` strftime directives)."""
    require_ok(
        isinstance(run_id, str) and bool(_RUN_ID_RE.fullmatch(run_id)),
        "ERR_INVALID_RUN_ID",
        f"run_id must match {_RUN_ID_RE.pattern!r}, got {run_id!r}",
    )
    return run_id


def _normalize_run_dir_pair(raw_path: str | Path, *, label: str) -> tuple[Path, Path]:
    """Return `(lexical_normalized_path, resolved_path)` while rejecting empty, NUL, or `%` strftime paths."""
    require_ok(isinstance(raw_path, (str, Path)), "ERR_HALO_OUTDIR_INVALID", f"{label} must be str or Path")
    raw_str = str(raw_path)
    require_ok(bool(raw_str.strip()), "ERR_HALO_OUTDIR_INVALID", f"{label} must be non-empty")
    require_ok("\x00" not in raw_str, "ERR_HALO_OUTDIR_INVALID", f"{label} contains NUL byte")
    require_ok(
        "%" not in raw_str,
        "ERR_HALO_OUTDIR_INVALID",
        f"{label} must not contain '%' strftime directives (HALO expands them): {raw_str!r}",
    )
    if raw_str.startswith("/"):
        lex_str = re.sub(r"^/+", "/", posixpath.normpath(raw_str))
        lex_p = Path(lex_str)
    else:
        lex_p = Path(os.path.normpath(raw_str))
    res_p = Path(raw_str).resolve(strict=False)
    return lex_p, res_p


def assert_halo_output_dir_ready(
    run_meta_dir: str | Path,
    halo_output_dir: str | Path,
    *,
    metadata_paths: Sequence[str | Path] = (),
    check_filesystem: bool = True,
) -> None:
    """Fail-closed guard enforcing HALO `run_setup.py:77` invariants before `halo launch`:

    1. `halo_output_dir` and `run_meta_dir` are strictly disjoint (not equal, not parent/child).
    2. Every launcher metadata artifact (`recipe.yaml`, `train.log`, `run_receipt.json`, materialized datasets)
       lives strictly inside `run_meta_dir` and completely outside `halo_output_dir`.
    3. When `check_filesystem=True`, `halo_output_dir` is NOT a symlink and either does not exist yet or is
       a completely empty directory (`not halo_output_dir.exists() or not any(halo_output_dir.iterdir())`).
    """
    meta_lex, meta_res = _normalize_run_dir_pair(run_meta_dir, label="run_meta_dir")
    out_lex, out_res = _normalize_run_dir_pair(halo_output_dir, label="halo_output_dir")

    for tag, m_p, o_p in (("lexical", meta_lex, out_lex), ("resolved", meta_res, out_res)):
        require_ok(
            m_p != o_p and not m_p.is_relative_to(o_p) and not o_p.is_relative_to(m_p),
            "ERR_HALO_OUTDIR_NOT_DISJOINT",
            f"run_meta_dir ({m_p}) and halo_output_dir ({o_p}) must be strictly disjoint ({tag})",
        )

    for mp in metadata_paths:
        mp_lex, mp_res = _normalize_run_dir_pair(mp, label="metadata_path")
        for tag, m_p, o_p, p_cur in (
            ("lexical", meta_lex, out_lex, mp_lex),
            ("resolved", meta_res, out_res, mp_res),
        ):
            require_ok(
                p_cur != m_p and p_cur.is_relative_to(m_p),
                "ERR_HALO_META_PATH_MISPLACED",
                f"metadata path ({p_cur}) must live strictly inside run_meta_dir ({m_p}) ({tag})",
            )
            require_ok(
                p_cur != o_p and not p_cur.is_relative_to(o_p) and not o_p.is_relative_to(p_cur),
                "ERR_HALO_OUTDIR_NOT_DISJOINT",
                f"metadata path ({p_cur}) must not overlap halo_output_dir ({o_p}) ({tag})",
            )

    if check_filesystem:
        out_p = Path(halo_output_dir)
        require_ok(
            not out_p.is_symlink(),
            "ERR_HALO_OUTDIR_SYMLINK",
            f"halo_output_dir must not be a symlink: {out_p}",
        )
        if out_p.exists():
            require_ok(
                out_p.is_dir(),
                "ERR_HALO_OUTDIR_NOT_DIR",
                f"halo_output_dir exists and is not a directory: {out_p}",
            )
            try:
                entries = sorted(child.name for child in out_p.iterdir())
            except OSError as exc:
                raise OrthTriadError(
                    "ERR_HALO_OUTDIR_UNREADABLE",
                    f"halo_output_dir '{out_p}' exists but could not be read: {exc}",
                ) from exc
            require_ok(
                len(entries) == 0,
                "ERR_HALO_OUTDIR_NOT_EMPTY",
                f"halo_output_dir '{out_p}' must be empty before halo launch; found {len(entries)} items: {entries[:5]}",
            )


def collect_halo_output_artifacts(halo_output_dir: Path) -> dict[str, Any]:
    """Read-only post-run inspection of checkpoints & HALO run.log strictly inside `halo_output_dir`."""
    if not halo_output_dir.is_dir() or halo_output_dir.is_symlink():
        return {
            "halo_output_dir_exists": False,
            "checkpoint_dirs": [],
            "latest_checkpoint": None,
            "halo_run_log_path": None,
        }
    ckpt_dirs: list[tuple[int, str]] = []
    for entry in sorted(halo_output_dir.iterdir(), key=lambda p: p.name):
        if entry.is_dir() and not entry.is_symlink() and entry.name.startswith("checkpoint-"):
            suffix = entry.name[len("checkpoint-"):]
            step_num = int(suffix) if suffix.isdigit() else -1
            ckpt_dirs.append((step_num, str(entry)))
    ckpt_dirs.sort(key=lambda item: (item[0], item[1]))
    ordered_ckpts = [path_str for _, path_str in ckpt_dirs]
    halo_run_log = halo_output_dir / "log" / "run.log"
    return {
        "halo_output_dir_exists": True,
        "checkpoint_dirs": ordered_ckpts,
        "latest_checkpoint": ordered_ckpts[-1] if ordered_ckpts else None,
        "halo_run_log_path": str(halo_run_log) if (halo_run_log.is_file() and not halo_run_log.is_symlink()) else None,
    }


def assert_no_writable_env_on_readonly_mounts(
    env: Mapping[str, str],
    volumes: Mapping[str, str],
) -> None:
    """P1-2 fail-closed guard: reject ANY writable cache/scratch env var pointing at a `:ro` mount."""
    ro_mounts: list[Path] = []
    for mount_path, vol_spec in volumes.items():
        if str(vol_spec).strip().lower().endswith(":ro"):
            ro_mounts.append(Path(mount_path))
    for key in WRITABLE_CACHE_ENV_KEYS:
        raw_val = env.get(key)
        if not raw_val:
            continue
        p = Path(raw_val)
        for ro in ro_mounts:
            if p == ro or p.is_relative_to(ro):
                raise OrthTriadError(
                    "ERR_WRITABLE_ENV_ON_RO_MOUNT",
                    f"writable cache env {key}={raw_val!r} points inside read-only mount {str(ro)!r}",
                )


def assert_local_posix_temp_env(
    env: Mapping[str, str],
    mount_paths: Sequence[str] = IMAGE_MOUNT_FORBIDDEN_PREFIXES,
    *,
    probe_af_unix: bool = False,
) -> None:
    """Fail-closed guard: keep `TMPDIR` (and `TEMP`/`TMP`/`XDG_RUNTIME_DIR` if set) on local POSIX storage.

    Rejects any Modal Volume FUSE mount path (`/opti_vol`, `/wc_cache`, `/hf_cache`, `/corpus_stage3`,
    or any custom volume mount) because Modal FUSE rejects `AF_UNIX` `socket.bind()` with `Errno 95`.
    When `probe_af_unix=True`, binds and unlinks a real `AF_UNIX` socket inside `TMPDIR` pre-launch.
    """
    norm_mounts: list[tuple[str, Path, Path]] = []
    for raw_mp in mount_paths:
        mp_raw = str(raw_mp).strip()
        if not mp_raw or not mp_raw.startswith("/"):
            continue
        mp_norm = re.sub(r"^/+", "/", posixpath.normpath(mp_raw))
        if mp_norm == "/":
            continue
        mp_p = Path(mp_norm)
        norm_mounts.append((mp_norm, mp_p, mp_p.resolve(strict=False)))
    require_ok(
        len(norm_mounts) > 0,
        "ERR_FUSE_TEMP_ENV_PATH",
        "mount_paths must contain at least one non-root mount prefix",
    )

    tmpdir_raw = env.get("TMPDIR")
    require_ok(
        isinstance(tmpdir_raw, str) and bool(tmpdir_raw.strip()),
        "ERR_FUSE_TEMP_ENV_PATH",
        "TMPDIR must be explicitly set to a local POSIX directory (e.g. '/tmp')",
    )

    for key in LOCAL_POSIX_TEMP_ENV_KEYS:
        raw_val = env.get(key)
        if raw_val is None or not str(raw_val).strip():
            continue
        val_str = str(raw_val).strip()
        require_ok(
            "\x00" not in val_str and val_str.startswith("/"),
            "ERR_FUSE_TEMP_ENV_PATH",
            f"local POSIX temp env {key}={val_str!r} must be an absolute path without NUL bytes",
        )
        lex_norm = re.sub(r"^/+", "/", posixpath.normpath(val_str))
        lex_p = Path(lex_norm)
        res_p = lex_p.resolve(strict=False)
        for tag, cand_p in (("lexical", lex_p), ("resolved", res_p)):
            for mp_norm, mp_p, mp_res in norm_mounts:
                if (
                    cand_p == mp_p
                    or cand_p.is_relative_to(mp_p)
                    or (mp_res != Path("/") and (cand_p == mp_res or cand_p.is_relative_to(mp_res)))
                ):
                    raise OrthTriadError(
                        "ERR_FUSE_TEMP_ENV_PATH",
                        f"local POSIX temp env {key}={val_str!r} ({tag}: {cand_p}) must NOT reside inside FUSE volume mount {mp_norm!r}",
                    )

    if probe_af_unix:
        tmpdir_path = Path(re.sub(r"^/+", "/", posixpath.normpath(str(tmpdir_raw).strip())))
        require_ok(
            tmpdir_path.is_dir(),
            "ERR_FUSE_TEMP_ENV_PATH",
            f"TMPDIR={str(tmpdir_path)!r} does not exist as a directory before AF_UNIX probe",
        )
        sock_path = tmpdir_path / f".ot_{secrets.token_hex(4)}.s"
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            srv.bind(str(sock_path))
        except OSError as exc:
            raise OrthTriadError(
                "ERR_FUSE_TEMP_ENV_PATH",
                f"AF_UNIX socket.bind() failed in TMPDIR={str(tmpdir_path)!r} (errno={exc.errno}: {exc.strerror})",
            ) from exc
        finally:
            try:
                srv.close()
            finally:
                try:
                    sock_path.unlink(missing_ok=True)
                except OSError:
                    pass


def _is_gemma4_model(model_id: str) -> bool:
    low = model_id.lower()
    return "gemma-4" in low or "gemma4" in low


def _is_muse_glimmer_model(model_id: str) -> bool:
    return "muse-glimmer" in model_id.lower()


def _model_hub_cache_slug(model_id: str) -> str:
    """Standard huggingface_hub cache directory name (`models--<org>--<repo>`)."""
    return "models--" + model_id.strip("/").replace("/", "--")


def _is_safe_snapshot_revision(rev: str) -> bool:
    """R6 P2-2: Strict single-component revision name check (rejects empty, `.`, `..`, NUL, and path separators)."""
    if not rev or "\x00" in rev or rev in (".", ".."):
        return False
    if "/" in rev or "\\" in rev:
        return False
    p = Path(rev)
    return not p.is_absolute() and p.parts == (rev,)


def _is_within_snapshot_or_hub_blobs(
    candidate: Path,
    *,
    snap_root: Path,
    blobs_root: Path | None,
    shared_blobs_root: Path | None = None,
) -> bool:
    """R6 P2-2 + R8 Blocker-3: Assert resolved weight/config path stays strictly inside `snap_root`, `<repo>/blobs`, or shared `<hub>/blobs`."""
    try:
        if not candidate.parent.resolve().is_relative_to(snap_root):
            return False
        resolved = candidate.resolve()
    except OSError:
        return False
    if not resolved.is_file():
        return False
    if resolved.is_relative_to(snap_root):
        return True
    if blobs_root is not None and resolved.is_relative_to(blobs_root):
        return True
    return shared_blobs_root is not None and resolved.is_relative_to(shared_blobs_root)


def _verify_indexed_weight_shards(
    snap_dir: Path,
    index_path: Path,
    *,
    snap_root: Path,
    blobs_root: Path | None,
    shared_blobs_root: Path | None = None,
) -> list[str] | None:
    """R6 P2-2 + R8 Blocker-3: Validate safetensors or pytorch_model.bin index shards with strict `..`/absolute/`is_relative_to` confinement."""
    try:
        idx_obj = json.loads(index_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    wmap = idx_obj.get("weight_map") if isinstance(idx_obj, Mapping) else None
    if not isinstance(wmap, Mapping) or not wmap:
        return None
    shards = sorted({str(v) for v in wmap.values() if isinstance(v, str) and v.strip()})
    if not shards:
        return None
    for shard_name in shards:
        if "\x00" in shard_name or shard_name.startswith("~"):
            return None
        sp = Path(shard_name)
        if sp.is_absolute() or ".." in sp.parts:
            return None
        if not _is_within_snapshot_or_hub_blobs(
            snap_dir / shard_name,
            snap_root=snap_root,
            blobs_root=blobs_root,
            shared_blobs_root=shared_blobs_root,
        ):
            return None
    return shards


def _is_complete_model_snapshot_dir(snap_dir: Path) -> tuple[bool, list[str]]:
    """Verify a local HF snapshot dir holds config.json AND complete weight file(s) with strict traversal confinement."""
    # R8 P2: Reject symlinked snap_dir or parent directory directly inside the verifier (not only via hub callers).
    if snap_dir.is_symlink() or snap_dir.parent.is_symlink() or not snap_dir.is_dir():
        return False, []
    try:
        snap_root = snap_dir.resolve()
    except OSError:
        return False, []
    blobs_root: Path | None = None
    shared_blobs_root: Path | None = None
    if snap_dir.parent.name == "snapshots" and not snap_dir.parent.is_symlink():
        repo_root_cand = snap_dir.parent.parent
        if not repo_root_cand.is_symlink():
            blobs_cand = repo_root_cand / "blobs"
            if blobs_cand.is_dir() and not blobs_cand.is_symlink():
                try:
                    repo_root_resolved = repo_root_cand.resolve()
                    blobs_resolved = blobs_cand.resolve()
                except OSError:
                    repo_root_resolved = None
                    blobs_resolved = None
                if (
                    blobs_resolved is not None
                    and repo_root_resolved is not None
                    and blobs_resolved.is_relative_to(repo_root_resolved)
                ):
                    blobs_root = blobs_resolved
            # R8 Blocker-3: Support huggingface_hub shared `<hub_root>/blobs/<2hex>/<sha256>` symlinks strictly inside trusted `<hub_root>/blobs`.
            if repo_root_cand.name.startswith("models--"):
                hub_root_cand = repo_root_cand.parent
                shared_blobs_cand = hub_root_cand / "blobs"
                if (
                    not hub_root_cand.is_symlink()
                    and shared_blobs_cand.is_dir()
                    and not shared_blobs_cand.is_symlink()
                ):
                    try:
                        hub_root_resolved = hub_root_cand.resolve()
                        shared_blobs_resolved = shared_blobs_cand.resolve()
                    except OSError:
                        hub_root_resolved = None
                        shared_blobs_resolved = None
                    if (
                        hub_root_resolved is not None
                        and shared_blobs_resolved is not None
                        and shared_blobs_resolved.is_relative_to(hub_root_resolved)
                    ):
                        shared_blobs_root = shared_blobs_resolved
    if not _is_within_snapshot_or_hub_blobs(
        snap_dir / "config.json",
        snap_root=snap_root,
        blobs_root=blobs_root,
        shared_blobs_root=shared_blobs_root,
    ):
        return False, []
    st_index = snap_dir / "model.safetensors.index.json"
    if st_index.is_file():
        if not _is_within_snapshot_or_hub_blobs(
            st_index,
            snap_root=snap_root,
            blobs_root=blobs_root,
            shared_blobs_root=shared_blobs_root,
        ):
            return False, []
        shards = _verify_indexed_weight_shards(
            snap_dir,
            st_index,
            snap_root=snap_root,
            blobs_root=blobs_root,
            shared_blobs_root=shared_blobs_root,
        )
        if not shards:
            return False, []
        return True, ["config.json", "model.safetensors.index.json", *shards]
    if _is_within_snapshot_or_hub_blobs(
        snap_dir / "model.safetensors",
        snap_root=snap_root,
        blobs_root=blobs_root,
        shared_blobs_root=shared_blobs_root,
    ):
        return True, ["config.json", "model.safetensors"]
    st_files = sorted(
        p.name
        for p in snap_dir.glob("*.safetensors")
        if _is_within_snapshot_or_hub_blobs(
            p,
            snap_root=snap_root,
            blobs_root=blobs_root,
            shared_blobs_root=shared_blobs_root,
        )
    )
    if st_files:
        return True, ["config.json", *st_files]
    pt_index = snap_dir / "pytorch_model.bin.index.json"
    if pt_index.is_file():
        if not _is_within_snapshot_or_hub_blobs(
            pt_index,
            snap_root=snap_root,
            blobs_root=blobs_root,
            shared_blobs_root=shared_blobs_root,
        ):
            return False, []
        shards = _verify_indexed_weight_shards(
            snap_dir,
            pt_index,
            snap_root=snap_root,
            blobs_root=blobs_root,
            shared_blobs_root=shared_blobs_root,
        )
        if not shards:
            return False, []
        return True, ["config.json", "pytorch_model.bin.index.json", *shards]
    if _is_within_snapshot_or_hub_blobs(
        snap_dir / "pytorch_model.bin",
        snap_root=snap_root,
        blobs_root=blobs_root,
        shared_blobs_root=shared_blobs_root,
    ):
        return True, ["config.json", "pytorch_model.bin"]
    return False, []


def _find_verified_hub_snapshot(
    hub_root: Path,
    model_id: str,
    *,
    pinned_revision: str | None = None,
) -> tuple[Path | None, list[str]]:
    """Locate a complete verified snapshot under `<hub_root>/models--<org>--<repo>/snapshots/<rev>` (strictly confined)."""
    repo_dir = hub_root / _model_hub_cache_slug(model_id)
    snaps_dir = repo_dir / "snapshots"
    if repo_dir.is_symlink() or snaps_dir.is_symlink() or not snaps_dir.is_dir():
        return None, []
    try:
        hub_resolved = hub_root.resolve()
        snaps_root = snaps_dir.resolve()
    except OSError:
        return None, []
    if not snaps_root.is_relative_to(hub_resolved):
        return None, []

    def _check_snapshot_cand(rev: str) -> tuple[Path | None, list[str]]:
        if not _is_safe_snapshot_revision(rev):
            return None, []
        cand = snaps_dir / rev
        try:
            if not cand.resolve().is_relative_to(snaps_root):
                return None, []
        except OSError:
            return None, []
        ok, files = _is_complete_model_snapshot_dir(cand)
        return (cand, files) if ok else (None, [])

    if pinned_revision is not None and pinned_revision.strip():
        return _check_snapshot_cand(pinned_revision.strip())
    # Prefer refs/main when present, safe, and complete; else latest sorted snapshot directory.
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        try:
            ref_rev = ref_main.read_text(encoding="utf-8").strip()
        except OSError:
            ref_rev = ""
        if ref_rev:
            cand, files = _check_snapshot_cand(ref_rev)
            if cand is not None:
                return cand, files
    snaps = sorted((p for p in snaps_dir.iterdir() if p.is_dir()), reverse=True)
    for cand in snaps:
        try:
            if not cand.resolve().is_relative_to(snaps_root):
                continue
        except OSError:
            continue
        ok, files = _is_complete_model_snapshot_dir(cand)
        if ok:
            return cand, files
    return None, []


def resolve_model_weights_and_offline_env(
    *,
    model_id: str,
    ro_weight_cache: Path | Sequence[Path],
    rw_hub_cache: Path,
    container_env: Mapping[str, str],
    volumes: Mapping[str, str],
    pinned_revision: str | None = None,
    require_local_weights: bool = False,
    source_env: Mapping[str, str] | None = None,
) -> tuple[str, dict[str, str], dict[str, Any]]:
    """R5 P1-1 + R6 P2-3 + R8 Blocker-3: Concrete weight resolution bridging RO hub caches (`/wc_cache/hf/hub`, `/hf_cache/hf/hub`), cold-cache RW download & `HF_TOKEN`."""
    require_ok(not _contains_forbidden_claude(model_id), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 forbids {model_id!r}")
    updated_env = dict(container_env)
    assert_no_writable_env_on_readonly_mounts(updated_env, volumes)
    cache_slug = _model_hub_cache_slug(model_id)
    src_env = source_env if source_env is not None else container_env
    hf_tok = (
        src_env.get("HF_TOKEN", "").strip()
        or src_env.get("HUGGING_FACE_HUB_TOKEN", "").strip()
        or updated_env.get("HF_TOKEN", "").strip()
        or updated_env.get("HUGGING_FACE_HUB_TOKEN", "").strip()
    )
    hf_token_present = bool(hf_tok)
    if isinstance(ro_weight_cache, Path):
        raw_ro_str = os.fspath(ro_weight_cache)
        ro_caches = [Path(seg) for seg in raw_ro_str.split(os.pathsep) if seg.strip()] or [ro_weight_cache]
    else:
        ro_caches = [Path(p) for p in ro_weight_cache]
    ro_cache_repr = os.pathsep.join(str(p) for p in ro_caches)

    # 1. Explicit local directory passed as model_id
    direct_path = Path(model_id)
    if direct_path.is_dir():
        ok, files = _is_complete_model_snapshot_dir(direct_path)
        require_ok(
            ok,
            "ERR_MODEL_SNAPSHOT_INCOMPLETE",
            f"explicit local model directory lacks config.json or weights: {direct_path}",
        )
        updated_env["HF_HUB_OFFLINE"] = "1"
        updated_env["TRANSFORMERS_OFFLINE"] = "1"
        resolved_str = str(direct_path.resolve())
        return resolved_str, updated_env, {
            "resolution_mode": "explicit_local_dir",
            "logical_model_id": model_id,
            "resolved_model_name_or_path": resolved_str,
            "cache_slug": cache_slug,
            "pinned_revision": pinned_revision,
            "offline_mode": True,
            "hf_token_present": hf_token_present,
            "ro_weight_cache": ro_cache_repr,
            "rw_hub_cache": str(rw_hub_cache),
            "verified_weight_file_count": len(files),
        }

    # 2. Check RO weight caches (`HALO_READONLY_WEIGHT_CACHE`, e.g. `/wc_cache/hf/hub:/hf_cache/hf/hub`)
    for ro_hub in ro_caches:
        ro_snap, ro_files = _find_verified_hub_snapshot(ro_hub, model_id, pinned_revision=pinned_revision)
        if ro_snap is not None:
            updated_env["HF_HUB_OFFLINE"] = "1"
            updated_env["TRANSFORMERS_OFFLINE"] = "1"
            resolved_str = str(ro_snap)
            return resolved_str, updated_env, {
                "resolution_mode": "local_ro_snapshot",
                "logical_model_id": model_id,
                "resolved_model_name_or_path": resolved_str,
                "cache_slug": cache_slug,
                "pinned_revision": pinned_revision,
                "offline_mode": True,
                "hf_token_present": hf_token_present,
                "ro_weight_cache": str(ro_hub),
                "rw_hub_cache": str(rw_hub_cache),
                "verified_weight_file_count": len(ro_files),
            }

    # 3. Check RW Hub cache (`HF_HUB_CACHE`, e.g. `/opti_vol/hf_home/hub`) for previously downloaded snapshot
    rw_snap, rw_files = _find_verified_hub_snapshot(rw_hub_cache, model_id, pinned_revision=pinned_revision)
    if rw_snap is not None:
        updated_env["HF_HUB_OFFLINE"] = "1"
        updated_env["TRANSFORMERS_OFFLINE"] = "1"
        resolved_str = str(rw_snap)
        return resolved_str, updated_env, {
            "resolution_mode": "local_rw_snapshot",
            "logical_model_id": model_id,
            "resolved_model_name_or_path": resolved_str,
            "cache_slug": cache_slug,
            "pinned_revision": pinned_revision,
            "offline_mode": True,
            "hf_token_present": hf_token_present,
            "ro_weight_cache": ro_cache_repr,
            "rw_hub_cache": str(rw_hub_cache),
            "verified_weight_file_count": len(rw_files),
        }

    # 4. Cold cache: fail closed if offline-only strictly required; else enable controlled online Hub download into RW `/opti_vol/hf_home`!
    if require_local_weights:
        raise OrthTriadError(
            "ERR_MODEL_WEIGHTS_MISSING_OFFLINE",
            f"no complete local snapshot for {model_id!r} (slug={cache_slug}, rev={pinned_revision or 'any'}) "
            f"under RO {ro_cache_repr} or RW {rw_hub_cache} while HALO_REQUIRE_LOCAL_WEIGHTS=1",
        )
    rw_hub_cache.mkdir(parents=True, exist_ok=True)
    require_ok(
        rw_hub_cache.is_dir() and os.access(rw_hub_cache, os.W_OK),
        "ERR_RW_HF_CACHE_NOT_WRITABLE",
        f"RW HF_HUB_CACHE is not writable for controlled cold-cache Hub download: {rw_hub_cache}",
    )
    updated_env["HF_HUB_OFFLINE"] = "0"
    updated_env["TRANSFORMERS_OFFLINE"] = "0"
    if hf_token_present:
        updated_env["HF_TOKEN"] = hf_tok
        updated_env["HUGGING_FACE_HUB_TOKEN"] = hf_tok
    assert_no_writable_env_on_readonly_mounts(updated_env, volumes)
    return model_id, updated_env, {
        "resolution_mode": "cold_cache_online_hub_download",
        "logical_model_id": model_id,
        "resolved_model_name_or_path": model_id,
        "cache_slug": cache_slug,
        "pinned_revision": pinned_revision,
        "offline_mode": False,
        "hf_token_present": hf_token_present,
        "ro_weight_cache": ro_cache_repr,
        "rw_hub_cache": str(rw_hub_cache),
        "verified_weight_file_count": 0,
    }


def validate_recipe_model_keys(yaml_text: str, model_id: str) -> None:
    """P1-2 + R8 Blocker-1: Verify HALO v1.3.0 schema compliance (no `eval_dataset:`, valid `test_size:`, mandatory Gemma-4/Muse keys)."""
    require_ok(
        re.search(r"(?m)^\s*eval_dataset\s*:", yaml_text) is None,
        "ERR_FORBIDDEN_HALO_YAML_KEY",
        "HALO v1.3.0 HaloArgumentParser(allow_extra_keys=False) rejects 'eval_dataset:'; use 'test_size:' instead",
    )
    m_ts = re.search(r"(?m)^\s*test_size\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$", yaml_text)
    require_ok(
        m_ts is not None and 0.0 < float(m_ts.group(1)) < 1.0,
        "ERR_HALO_TEST_SIZE_MISSING",
        "HALO v1.3.0 Offline-GRPO recipe must specify test_size in (0, 1)",
    )
    m_lt = re.search(r"(?m)^\s*loss_type\s*:\s*([A-Za-z0-9_]+)\s*$", yaml_text)
    if m_lt is not None:
        lt_val = m_lt.group(1).strip()
        require_ok(
            lt_val not in RETIRED_OFFLINE_GRPO_LOSS_TYPES,
            "ERR_FORBIDDEN_HALO_YAML_KEY",
            f"HALO v1.3.0 retired loss_type={lt_val!r}; use one of {sorted(VALID_OFFLINE_GRPO_LOSS_TYPES)}",
        )
        require_ok(
            lt_val in VALID_OFFLINE_GRPO_LOSS_TYPES,
            "ERR_INVALID_LOSS_TYPE",
            f"invalid Offline-GRPO loss_type={lt_val!r}; expected one of {sorted(VALID_OFFLINE_GRPO_LOSS_TYPES)}",
        )
        if lt_val == "dr_grpo":
            m_mcl = re.search(r"(?m)^\s*max_completion_length\s*:\s*(\d+)\s*$", yaml_text)
            require_ok(
                m_mcl is not None and int(m_mcl.group(1)) > 0,
                "ERR_DR_GRPO_COMPLETION_CAP_MISSING",
                "loss_type: dr_grpo requires positive integer max_completion_length in HALO v1.3.0",
            )
    m_kl = re.search(r"(?m)^\s*kl_beta\s*:\s*([^\s#]+)\s*$", yaml_text)
    if m_kl is not None:
        try:
            kl_f = float(m_kl.group(1))
        except ValueError as exc:
            raise OrthTriadError("ERR_INVALID_KL_BETA", f"non-numeric kl_beta in YAML: {m_kl.group(1)!r}") from exc
        require_ok(math.isfinite(kl_f) and 0.0 <= kl_f <= 1.0, "ERR_INVALID_KL_BETA", f"kl_beta {kl_f} outside [0, 1]")
    m_es = re.search(r"(?m)^\s*eval_steps\s*:\s*(\d+)\s*$", yaml_text)
    if m_es is not None:
        require_ok(int(m_es.group(1)) > 0, "ERR_INVALID_EVAL_STEPS", "eval_steps must be positive int")
        require_ok(
            re.search(r"(?m)^\s*eval_strategy\s*:\s*steps\s*$", yaml_text) is not None,
            "ERR_INVALID_EVAL_STEPS",
            "eval_steps requires eval_strategy: steps in HALO v1.3.0",
        )
    require_ok(
        re.search(r"(?m)^\s*generate_eval_examples\s*:\s*false\s*$", yaml_text) is not None,
        "ERR_GENERATE_EVAL_EXAMPLES_NOT_DISABLED",
        "HALO v1.3.0 Offline-GRPO recipe must explicitly set 'generate_eval_examples: false' to disable GenerateExamplesCallback",
    )
    require_ok(
        re.search(r"(?m)^\s*num_eval_examples\s*:", yaml_text) is None,
        "ERR_FORBIDDEN_HALO_YAML_KEY",
        "HALO v1.3.0 rejects non-default num_eval_examples when generate_eval_examples is false",
    )
    require_ok(
        re.search(r'(?m)^\s*save_strategy\s*:\s*"?steps"?\s*$', yaml_text) is not None,
        "ERR_INVALID_SAVE_STRATEGY",
        "HALO v1.3.0 RLVR recipe must explicitly set 'save_strategy: steps'",
    )
    m_ss = re.search(r"(?m)^\s*save_steps\s*:\s*(\d+)\s*$", yaml_text)
    require_ok(
        m_ss is not None and int(m_ss.group(1)) > 0,
        "ERR_INVALID_SAVE_STEPS",
        "HALO v1.3.0 RLVR recipe must explicitly set positive integer 'save_steps'",
    )
    ss_val = int(m_ss.group(1))  # type: ignore[union-attr]
    m_ms = re.search(r"(?m)^\s*max_steps\s*:\s*(\d+)\s*$", yaml_text)
    if m_ms is not None:
        ms_val = int(m_ms.group(1))
        if ms_val >= 2:
            require_ok(
                0 < ss_val < ms_val,
                "ERR_INVALID_SAVE_STEPS",
                f"save_steps ({ss_val}) must be strictly less than max_steps ({ms_val}) so mid-run checkpoints save",
            )
        else:
            require_ok(
                ss_val == 1,
                "ERR_INVALID_SAVE_STEPS",
                f"save_steps ({ss_val}) must equal 1 when max_steps == 1",
            )
    m_stl = re.search(r"(?m)^\s*save_total_limit\s*:\s*(\d+)\s*$", yaml_text)
    require_ok(
        m_stl is not None and int(m_stl.group(1)) >= 1,
        "ERR_INVALID_SAVE_TOTAL_LIMIT",
        "HALO v1.3.0 RLVR recipe must set save_total_limit >= 1",
    )
    if _is_gemma4_model(model_id):
        for pat, desc in (
            (r"(?m)^\s*attn_implementation\s*:\s*sdpa\s*$", "attn_implementation: sdpa"),
            (r"(?m)^\s*moe_balancing\s*:\s*none\s*$", "moe_balancing: none"),
            (r'(?m)^\s*pad_token\s*:\s*"?<pad>"?\s*$', 'pad_token: "<pad>"'),
            (r"(?m)^\s*min_log_prob\s*:\s*-", "min_log_prob"),
            (r"(?m)^\s*lora_target_modules\s*:", "lora_target_modules"),
        ):
            require_ok(
                re.search(pat, yaml_text) is not None,
                "ERR_GEMMA4_RECIPE_KEY_MISSING",
                f"Gemma-4 RLVR recipe missing mandatory key: {desc}",
            )
    elif _is_muse_glimmer_model(model_id):
        for pat, desc in (
            (r"(?m)^\s*lora_target_modules\s*:", "lora_target_modules"),
            (r"(?m)^\s*chat_template\s*:\s*jinja-templates/muse-glimmer/", "muse-glimmer chat_template"),
            (r"(?m)^\s*min_log_prob\s*:\s*-", "min_log_prob"),
        ):
            require_ok(
                re.search(pat, yaml_text) is not None,
                "ERR_MUSE_RECIPE_KEY_MISSING",
                f"Muse-Glimmer RLVR recipe missing mandatory key: {desc}",
            )


def build_wired_orthtriad_engine(
    *,
    stage: str,
    policy_ids: tuple[str, ...],
    model_id: str | None = None,
    environment_id: str | None = None,
    halo_cap_override_q: Fraction | None = None,
    live_network: bool = False,
    live_dispatch_fn: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
    clock_fn: Callable[[], Fraction] | None = None,
    sleep_fn: Callable[[Fraction], None] | None = None,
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
    eff_env = validate_environment_id(environment_id if environment_id is not None else str(spec["environment_id"]))
    eff_policy_ids = validate_policy_ids(policy_ids)
    require_ok(not _contains_forbidden_claude(eff_model), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 forbids {eff_model!r}")
    modal_cap: Fraction = spec["modal_cap_usd_q"]
    halo_cap: Fraction = halo_cap_override_q if halo_cap_override_q is not None else spec["halo_api_cap_usd_q"]
    require_ok(modal_cap <= MODAL_BUDGET_USD, "ERR_MODAL_BUDGET_EXCEEDED", "stage modal cap exceeds $212")
    require_ok(Fraction(0, 1) < halo_cap <= HALO_API_BUDGET_USD, "ERR_HALO_BUDGET_EXCEEDED", "stage halo cap invalid or exceeds $500")
    if live_network:
        require_ok(
            live_dispatch_fn is not None,
            "ERR_LIVE_DISPATCHER_REQUIRED",
            "live_network=True requires an explicit HaloClient live_dispatch_fn adapter",
        )

    p441_cfg = P441CascadeConfig(
        environment_id=eff_env,
        policy_ids=eff_policy_ids,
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
        clock_fn=clock_fn,
        sleep_fn=sleep_fn,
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
        "pacing_clock_mode": engine.p441_gate.certification["pacing_clock_mode"],
        "opti_flags": {
            "orthtriad_qsi": flags.orthtriad_qsi,
            "glu_softcap": flags.glu_softcap,
            "grpo_tree_plan": flags.grpo_tree_plan,
        },
    }


def _resolve_stage_save_steps(
    stage: str,
    *,
    max_steps: int,
    save_steps: int | None = None,
) -> int:
    """Resolve and fail-closed validate checkpoint save_steps (< max_steps whenever max_steps >= 2)."""
    require_ok(stage in STAGE_SPECS, "ERR_UNKNOWN_STAGE", f"unknown stage {stage!r}")
    require_ok(
        type(max_steps) is int and max_steps > 0,
        "ERR_INVALID_MAX_STEPS",
        f"max_steps must be positive int, got {max_steps!r}",
    )
    if save_steps is not None:
        require_ok(
            type(save_steps) is int and save_steps > 0,
            "ERR_INVALID_SAVE_STEPS",
            f"save_steps must be positive strict int or None, got {save_steps!r}",
        )
        if max_steps >= 2:
            require_ok(
                save_steps < max_steps,
                "ERR_INVALID_SAVE_STEPS",
                f"save_steps ({save_steps}) must be strictly less than max_steps ({max_steps})",
            )
        else:
            require_ok(
                save_steps == 1,
                "ERR_INVALID_SAVE_STEPS",
                f"save_steps ({save_steps}) must equal 1 when max_steps == 1",
            )
        return save_steps
    spec_save = STAGE_SPECS[stage].get("save_steps")
    if type(spec_save) is int and spec_save > 0:
        if max_steps >= 2 and spec_save < max_steps:
            return spec_save
        if max_steps == 1 and spec_save == 1:
            return 1
    return max(1, max_steps // 2)


def build_stage_rlvr_recipe_yaml(
    *,
    stage: str,
    model_id: str,
    max_steps: int,
    output_dir: str,
    dataset_path: str | None = None,
    eval_dataset_path: str | None = None,
    resolved_model_path: str | None = None,
    test_size: float | None = None,
    loss_type: str | None = None,
    kl_beta: float | None = None,
    best_completion_emphasis: float | str | None = None,
    learning_rate: float | None = None,
    eval_steps: int | None = None,
    save_steps: int | None = None,
) -> str:
    """Build a deterministic HALO v1.3.0 Offline-GRPO YAML recipe passing HaloArgumentParser(allow_extra_keys=False) (R8 Blocker-1)."""
    require_ok(stage in STAGE_SPECS, "ERR_UNKNOWN_STAGE", f"unknown stage {stage!r}")
    require_ok(not _contains_forbidden_claude(model_id), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 forbids {model_id!r}")
    eff_model_path = resolved_model_path if resolved_model_path is not None else model_id
    require_ok(not _contains_forbidden_claude(eff_model_path), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 forbids {eff_model_path!r}")
    require_ok(type(max_steps) is int and max_steps > 0, "ERR_INVALID_MAX_STEPS", f"max_steps must be positive int, got {max_steps!r}")
    spec = STAGE_SPECS[stage]

    eff_test_size = float(spec.get("test_size", DEFAULT_HALO_TEST_SIZE)) if test_size is None else test_size
    require_ok(
        isinstance(eff_test_size, (int, float))
        and not isinstance(eff_test_size, bool)
        and math.isfinite(float(eff_test_size))
        and 0.0 < float(eff_test_size) < 1.0,
        "ERR_INVALID_TEST_SIZE",
        f"test_size must be a finite float in (0, 1), got {eff_test_size!r}",
    )

    eff_loss_type = str(spec.get("loss_type", "dapo")) if loss_type is None else str(loss_type).strip()
    require_ok(
        eff_loss_type not in RETIRED_OFFLINE_GRPO_LOSS_TYPES,
        "ERR_FORBIDDEN_HALO_YAML_KEY",
        f"HALO v1.3.0 retired loss_type={eff_loss_type!r}; use one of {sorted(VALID_OFFLINE_GRPO_LOSS_TYPES)}",
    )
    require_ok(
        eff_loss_type in VALID_OFFLINE_GRPO_LOSS_TYPES,
        "ERR_INVALID_LOSS_TYPE",
        f"loss_type must be one of {sorted(VALID_OFFLINE_GRPO_LOSS_TYPES)}, got {eff_loss_type!r}",
    )

    eff_kl_beta = spec.get("kl_beta", 0.0) if kl_beta is None else kl_beta
    require_ok(
        isinstance(eff_kl_beta, (int, float))
        and not isinstance(eff_kl_beta, bool)
        and math.isfinite(float(eff_kl_beta))
        and 0.0 <= float(eff_kl_beta) <= 1.0,
        "ERR_INVALID_KL_BETA",
        f"kl_beta must be finite float in [0.0, 1.0], got {eff_kl_beta!r}",
    )
    eff_kl_beta_f = float(eff_kl_beta)

    eff_bce: Any = spec.get("best_completion_emphasis", 0.0) if best_completion_emphasis is None else best_completion_emphasis
    if isinstance(eff_bce, str):
        require_ok(
            eff_bce == "auto",
            "ERR_INVALID_BEST_COMPLETION_EMPHASIS",
            f"best_completion_emphasis string must be 'auto', got {eff_bce!r}",
        )
    else:
        require_ok(
            isinstance(eff_bce, (int, float))
            and not isinstance(eff_bce, bool)
            and math.isfinite(float(eff_bce))
            and (float(eff_bce) == 0.0 or float(eff_bce) > 1.0),
            "ERR_INVALID_BEST_COMPLETION_EMPHASIS",
            f"best_completion_emphasis must be 0.0, >1.0, or 'auto', got {eff_bce!r}",
        )

    eff_lr = spec.get("learning_rate", 5.0e-06) if learning_rate is None else learning_rate
    require_ok(
        isinstance(eff_lr, (int, float))
        and not isinstance(eff_lr, bool)
        and math.isfinite(float(eff_lr))
        and 1.0e-7 <= float(eff_lr) <= 1.0e-3,
        "ERR_INVALID_LEARNING_RATE",
        f"learning_rate must be finite float in [1e-7, 1e-3], got {eff_lr!r}",
    )
    eff_lr_f = float(eff_lr)

    eff_eval_steps = spec.get("eval_steps") if eval_steps is None else eval_steps
    if eff_eval_steps is not None:
        require_ok(
            type(eff_eval_steps) is int and eff_eval_steps > 0,
            "ERR_INVALID_EVAL_STEPS",
            f"eval_steps must be positive strict int or None, got {eff_eval_steps!r}",
        )
    eff_save_steps = _resolve_stage_save_steps(stage, max_steps=max_steps, save_steps=save_steps)

    is_local_model_dir = (
        resolved_model_path is not None
        and (resolved_model_path.startswith("/") or Path(resolved_model_path).is_dir())
    ) or Path(eff_model_path).is_dir()
    train_ds = dataset_path if dataset_path is not None else str(spec["dataset_path"])
    _ = eval_dataset_path  # validated separately as held-out split; HALO v1.3.0 uses `test_size` (never `eval_dataset:`).

    lines = [
        f"# HALO v1.3.0 OrthTriad H200 RLVR Recipe ({stage})",
        f"model_name_or_path: {eff_model_path}",
    ]
    if _is_gemma4_model(model_id):
        lines.extend(
            [
                "attn_implementation: sdpa",
                "moe_balancing: none",
                'pad_token: "<pad>"',
                "chat_template: jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
                "force_chat_template: true",
                "use_chunked_grpo_logprobs: true",
            ]
        )
    elif _is_muse_glimmer_model(model_id):
        # R6 P2-1: Emit pinned Hub `model_revision` ONLY for remote Hub downloads; omit cleanly for local snapshot dirs!
        if not is_local_model_dir:
            lines.append(f"model_revision: {MUSE_GLIMMER_PINNED_REV}")
        lines.extend(
            [
                "chat_template: jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
                "force_chat_template: true",
            ]
        )

    lines.extend(
        [
            "use_liger_kernel: false",
            "dataset:",
            f"- {train_ds}",
            f"test_size: {float(eff_test_size):g}",
            f"loss_type: {eff_loss_type}",
        ]
    )
    if eff_kl_beta_f > 0.0:
        lines.append(f"kl_beta: {eff_kl_beta_f:g}")
    if isinstance(eff_bce, str):
        lines.append(f'best_completion_emphasis: "{eff_bce}"')
    elif float(eff_bce) > 1.0:
        lines.append(f"best_completion_emphasis: {float(eff_bce):g}")
    lines.extend(
        [
            "min_log_prob: -3.0",
            "initial_min_log_prob: -0.5",
            "per_device_train_batch_size: 1",
            "per_device_eval_batch_size: 1",
            "gradient_accumulation_steps: 4",
            "gradient_checkpointing: true",
            "gradient_checkpointing_kwargs:",
            "  use_reentrant: false",
            f"learning_rate: {eff_lr_f:.1e}",
            "lr_scheduler_type: cosine",
            f"max_steps: {max_steps}",
            "max_prompt_length: 1024",
            "max_completion_length: 2048",
            f"output_dir: {output_dir}",
        ]
    )
    if eff_eval_steps is not None:
        lines.extend(
            [
                "eval_strategy: steps",
                f"eval_steps: {eff_eval_steps}",
            ]
        )
    lines.extend(
        [
            "generate_eval_examples: false",
            "save_strategy: steps",
            f"save_steps: {eff_save_steps}",
            "save_total_limit: 2",
            "save_only_model: true",
            "report_to: none",
            "dataloader_num_workers: 2",
            "dataset_num_proc: 1",
            "remove_unused_columns: false",
            "dataloader_drop_last: true",
            "use_peft: true",
            "lora_r: 32",
            "lora_alpha: 64",
        ]
    )
    if _is_gemma4_model(model_id):
        lines.append(f"lora_target_modules: '{GEMMA4_LORA_TARGET_REGEX}'")
    elif _is_muse_glimmer_model(model_id):
        lines.append(f"lora_target_modules: '{MUSE_GLIMMER_LORA_TARGET_REGEX}'")

    yaml_text = "\n".join(lines) + "\n"
    validate_recipe_model_keys(yaml_text, model_id)
    return yaml_text


def build_live_execution_spec(
    *,
    stage: str,
    policy_ids: tuple[str, ...],
    model_id: str | None = None,
    environment_id: str | None = None,
    max_steps: int | None = None,
    max_wall_seconds: int | None = None,
    wc_rescore_train: bool = False,
    wc_rescore_max_calls: int = DEFAULT_WC_RESCORE_MAX_CALLS,
    wc_rescore_max_wall_seconds: int | None = None,
    wc_environment_id: str | None = None,
    wc_policy_ids: tuple[str, ...] | None = None,
    augment_groups_path: str | None = None,
    t2_t3_tasks_path: str | None = None,
    reuse_rescored_data_dir: str | None = None,
    secret_name: str = DEFAULT_HALO_SECRET_NAME,
    halo_bin: str = "halo",
    output_root: str = MODAL_OPTI_MOUNT,
    modal_profile: str = DEFAULT_MODAL_PROFILE,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Single source of truth describing the real Modal H200 container, RW/RO mounts, env, secret, timeout, and RLVR argv."""
    require_ok(stage in STAGE_SPECS, "ERR_UNKNOWN_STAGE", f"unknown stage {stage!r}")
    eff_profile = validate_modal_profile(modal_profile)
    eff_max_wall = validate_max_wall_seconds(max_wall_seconds, stage=stage)
    spec = STAGE_SPECS[stage]
    require_ok(type(wc_rescore_train) is bool, "ERR_INVALID_WC_RESCORE_CONFIG", "wc_rescore_train must be strict bool")
    eff_reuse_dir, eff_reuse_vol_rel = validate_reuse_rescored_data_dir(
        reuse_rescored_data_dir,
        output_root=output_root,
    )
    if wc_rescore_train or eff_reuse_dir is not None:
        require_ok(
            "wc_rescore_flag_penalty" in spec,
            "ERR_UNSUPPORTED_WC_RESCORE_STAGE",
            f"--wc-rescore-train / --reuse-rescored-data-dir is not supported on stage {stage!r} "
            "(only stages with wc_rescore_flag_penalty, e.g. 'flagship1-wave2')",
        )
    if eff_reuse_dir is not None:
        require_ok(
            augment_groups_path is None or not str(augment_groups_path).strip(),
            "ERR_CONFLICTING_RESCORE_ARGS",
            "cannot combine --reuse-rescored-data-dir with explicit --augment-groups-path (reused dataset already includes merged T2/T3 groups)",
        )
    eff_live_wc_rescore = bool(wc_rescore_train and eff_reuse_dir is None)
    eff_wc_max_calls = validate_wc_rescore_max_calls(wc_rescore_max_calls)
    eff_model = model_id if model_id is not None else str(spec["model_id"])
    eff_env = validate_environment_id(environment_id if environment_id is not None else str(spec["environment_id"]))
    eff_policy_ids = validate_policy_ids(policy_ids)
    eff_steps = int(spec["default_max_steps"]) if max_steps is None else max_steps
    require_ok(type(eff_steps) is int and eff_steps > 0, "ERR_INVALID_MAX_STEPS", "max_steps must be positive int")
    require_ok(not _contains_forbidden_claude(eff_model), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 forbids {eff_model!r}")
    eff_timeout_s = eff_max_wall if eff_max_wall is not None else int(spec["timeout_s"])
    wall_margin_s = min(DEFAULT_WALL_SAFETY_MARGIN_SEC, eff_timeout_s // 4)
    eff_subprocess_timeout_s = max(1, eff_timeout_s - wall_margin_s)
    eff_wc_rescore_wall_s = (
        validate_wc_rescore_max_wall_seconds(
            wc_rescore_max_wall_seconds,
            stage_timeout_s=eff_timeout_s,
            margin_s=wall_margin_s,
        )
        if eff_live_wc_rescore
        else None
    )
    eff_wc_env, eff_wc_pids = _resolve_wc_rescore_target(
        stage=stage,
        environment_id=eff_env,
        policy_ids=eff_policy_ids,
        wc_environment_id=wc_environment_id,
        wc_policy_ids=wc_policy_ids,
    )
    eff_aug_path = _validate_remote_optional_dataset_path(
        augment_groups_path,
        label="augment_groups_path",
        extra_allowed_root=output_root,
    )
    eff_tasks_path = _validate_remote_optional_dataset_path(
        t2_t3_tasks_path,
        label="t2_t3_tasks_path",
        extra_allowed_root=output_root,
    )

    volumes = {
        MODAL_CACHE_MOUNT: f"{MODAL_SCALE_CACHE_VOL}:ro",
        MODAL_WEIGHT_CACHE_MOUNT: f"{MODAL_WEIGHT_CACHE_VOL}:ro",
        MODAL_OPTI_MOUNT: f"{MODAL_OPTI_CACHE_VOL}:rw",
    }
    container_env = build_container_env(
        opti_mount=output_root,
        cache_mount=MODAL_CACHE_MOUNT,
        weight_cache_mount=MODAL_WEIGHT_CACHE_MOUNT,
    )
    assert_no_writable_env_on_readonly_mounts(container_env, volumes)
    assert_local_posix_temp_env(
        container_env,
        (*IMAGE_MOUNT_FORBIDDEN_PREFIXES, *volumes.keys(), output_root),
        probe_af_unix=False,
    )
    image_env = build_image_env(include_pythonpath=True)
    assert_no_mount_paths_in_image_env(
        image_env,
        (*IMAGE_MOUNT_FORBIDDEN_PREFIXES, *volumes.keys()),
    )
    assert_no_writable_env_on_readonly_mounts(image_env, volumes)
    assert_local_posix_temp_env(
        image_env,
        (*IMAGE_MOUNT_FORBIDDEN_PREFIXES, *volumes.keys(), output_root),
        probe_af_unix=False,
    )

    eff_run_id = validate_run_id(DEFAULT_DRYRUN_RUN_ID if run_id is None else run_id)
    run_meta_dir = f"{output_root.rstrip('/')}/orthtriad_runs/{stage}_meta_{eff_run_id}"
    halo_output_dir = f"{output_root.rstrip('/')}/orthtriad_runs/{stage}_out_{eff_run_id}"
    recipe_path = f"{run_meta_dir}/orthtriad_{stage}_recipe.yaml"
    train_log_path = f"{run_meta_dir}/train.log"
    run_receipt_path = f"{run_meta_dir}/run_receipt.json"
    assert_halo_output_dir_ready(
        run_meta_dir,
        halo_output_dir,
        metadata_paths=(recipe_path, train_log_path, run_receipt_path),
        check_filesystem=False,
    )
    rlvr_argv = [
        halo_bin,
        "launch",
        str(spec["halo_method"]),
        recipe_path,
        f"--max_steps={eff_steps}",
        f"--output_dir={halo_output_dir}",
        "--report_to=none",
    ]
    return {
        "modal_app_name": "halo-orthtriad-qsi-h200",
        "modal_profile": eff_profile,
        "modal_remote_fn": f"run_orthtriad_h200_{stage.replace('-', '_')}",
        "modal_image_uri": HOPPER_IMAGE_URI,
        "gpu": str(spec["gpu"]),
        "timeout_s": eff_timeout_s,
        "wall_commit_safety_margin_s": wall_margin_s,
        "effective_subprocess_timeout_s": eff_subprocess_timeout_s,
        "max_wall_seconds": eff_max_wall,
        "wc_rescore_train": eff_live_wc_rescore,
        "wc_rescore_mode": (
            "reused_persisted_data_dir"
            if eff_reuse_dir is not None
            else ("live_wc_rescore" if eff_live_wc_rescore else "disabled")
        ),
        "reuse_rescored_data_dir": eff_reuse_dir,
        "reuse_rescored_volume_rel_path": eff_reuse_vol_rel,
        "wc_rescore_max_calls": eff_wc_max_calls if eff_live_wc_rescore else None,
        "wc_rescore_max_wall_seconds": eff_wc_rescore_wall_s,
        "wc_rescore_environment_id": eff_wc_env if eff_live_wc_rescore else None,
        "wc_rescore_policy_ids": list(eff_wc_pids) if eff_live_wc_rescore else None,
        "augment_groups_path": eff_aug_path,
        "t2_t3_tasks_path": eff_tasks_path,
        "modal_cap_usd": _fmt_usd(spec["modal_cap_usd_q"]),
        "halo_api_cap_usd": _fmt_usd(spec["halo_api_cap_usd_q"]),
        "halo_pool_budget_usd": _fmt_usd(HALO_API_BUDGET_USD),
        "volumes": volumes,
        "local_mounts": [
            "/opt/orthtriad/src/wc_opti",
            "/opt/orthtriad/scripts/stage_halo_dec13_dryrun.py",
            "/opt/orthtriad/tools/halo_client.py",
            "/opt/orthtriad/oracle_lock",
            f"{REMOTE_COENTRY2_DATA_DIR}/offline_grpo_train.jsonl",
            f"{REMOTE_COENTRY2_DATA_DIR}/offline_grpo_eval.jsonl",
        ],
        "halo_private_overlay_spec": {
            "pinned_sha": HALO_OVERLAY_PINNED_SHA,
            "remote_workspace": REMOTE_HALO_WORKSPACE,
            "subdirs": list(HALO_OVERLAY_SUBDIRS),
            "copy_into_image_build": True,
            "required_file_count": len(HALO_OVERLAY_REQUIRED_FILE_SHAS),
            "third_party_files_committed_in_wc_opti": 0,
        },
        "secret_name": secret_name,
        "required_secret_keys": ["WHITECIRCLE_API_KEY"],
        "optional_hf_secret_env": "HALO_MODAL_HF_SECRET_NAME",
        "optional_hf_secret_default_name": DEFAULT_HF_SECRET_NAME,
        "optional_hf_secret_keys": ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"],
        "image_env": image_env,
        "env": container_env,
        "weight_resolution_policy": {
            "ro_weight_cache_env": "HALO_READONLY_WEIGHT_CACHE",
            "ro_weight_cache_path": container_env["HALO_READONLY_WEIGHT_CACHE"],
            "rw_hub_cache_path": container_env["HF_HUB_CACHE"],
            "expected_cache_slug": _model_hub_cache_slug(eff_model),
            "pinned_revision": MUSE_GLIMMER_PINNED_REV if _is_muse_glimmer_model(eff_model) else None,
            "offline_when_local_snapshot_found": True,
            "cold_cache_online_download_allowed": True,
        },
        "model_id": eff_model,
        "environment_id": eff_env,
        "attached_policy_ids": list(eff_policy_ids),
        "halo_method": str(spec["halo_method"]),
        "max_steps": eff_steps,
        "recipe_defaults": {
            "loss_type": str(spec.get("loss_type", "dapo")),
            "kl_beta": float(spec.get("kl_beta", 0.0)),
            "best_completion_emphasis": spec.get("best_completion_emphasis", 0.0),
            "learning_rate": float(spec.get("learning_rate", 5.0e-06)),
            "test_size": float(spec.get("test_size", DEFAULT_HALO_TEST_SIZE)),
            "eval_steps": spec.get("eval_steps"),
            "generate_eval_examples": False,
            "save_strategy": "steps",
            "save_steps": _resolve_stage_save_steps(stage, max_steps=eff_steps),
            "save_total_limit": 2,
            "benign_allow_upweight_factor": int(spec.get("benign_allow_upweight_factor", 1)),
            "t2_t3_upweight_factor": int(spec.get("t2_t3_upweight_factor", 1)),
        },
        "dataset_path": str(spec["dataset_path"]),
        "eval_dataset_path": str(spec["eval_dataset_path"]),
        "source_pack_path": spec["source_pack_path"],
        "run_id": eff_run_id,
        "run_meta_dir": run_meta_dir,
        "halo_output_dir": halo_output_dir,
        "recipe_remote_path": recipe_path,
        "train_log_path": train_log_path,
        "run_receipt_path": run_receipt_path,
        "run_output_dir": halo_output_dir,
        "rlvr_command": rlvr_argv,
        "live_network_wired": True,
    }


def _is_valid_chat_message_list(msgs: Any, *, expected_role: str | None = None) -> bool:
    """R8 Blocker-2: Verify HALO v1.3.0 chat-message list (`list[dict]` with non-empty `role` & `content`)."""
    if not isinstance(msgs, list) or len(msgs) < 1:
        return False
    for m in msgs:
        if not isinstance(m, dict):
            return False
        role = m.get("role")
        content = m.get("content")
        if not isinstance(role, str) or not role.strip():
            return False
        if expected_role is not None and role != expected_role:
            return False
        if not isinstance(content, str) or not content.strip():
            return False
    return True


def validate_offline_grpo_jsonl(path: Path, *, airlock: ZoneAirlockGate) -> dict[str, Any]:
    """P1-2 + P1-3 + R8 Blocker-2: Fail-closed existence, regular-file, Zone-B Airlock, H4, and HALO v1.3.0 Offline-GRPO schema validation."""
    require_ok(
        path.is_file() and not path.is_symlink(),
        "ERR_DATASET_MISSING",
        f"required Offline-GRPO dataset missing or symlink: {path}",
    )
    raw = path.read_bytes()
    require_ok(len(raw) > 0, "ERR_DATASET_EMPTY", f"Offline-GRPO dataset is empty: {path}")
    rec = airlock.inspect_bytes(path.name, raw, source_zone="Zone-B")
    airlock.assert_zone_a_ingress(rec, raw_bytes=raw)
    text = raw.decode("utf-8")
    require_ok(not _contains_forbidden_claude(text), "ERR_H4_CLAUDE_IN_DATASET", f"H4 violation inside {path.name}")

    rows: list[dict[str, Any]] = []
    valid_variance_rows = 0
    for line_no, raw_ln in enumerate(text.splitlines(), start=1):
        if not raw_ln.strip():
            continue
        try:
            obj = json.loads(raw_ln)
        except json.JSONDecodeError as exc:
            raise OrthTriadError("ERR_DATASET_SCHEMA_INVALID", f"{path.name}:{line_no}: invalid JSON ({exc.msg})") from exc
        require_ok(isinstance(obj, dict), "ERR_DATASET_SCHEMA_INVALID", f"{path.name}:{line_no}: row must be object")
        prompt = obj.get("prompt")
        comps = obj.get("completions")
        rews = obj.get("rewards")
        require_ok(
            _is_valid_chat_message_list(prompt),
            "ERR_DATASET_SCHEMA_INVALID",
            f"{path.name}:{line_no}: prompt must be non-empty list[dict] chat messages",
        )
        require_ok(
            isinstance(comps, list)
            and len(comps) >= 2
            and all(_is_valid_chat_message_list(c, expected_role="assistant") for c in comps),
            "ERR_DATASET_SCHEMA_INVALID",
            f"{path.name}:{line_no}: completions must be HALO v1.3.0 list[list[dict]] with >=2 non-empty assistant message lists",
        )
        require_ok(
            isinstance(rews, list)
            and len(rews) == len(comps)
            and all(isinstance(r, (int, float)) and not isinstance(r, bool) for r in rews),
            "ERR_DATASET_SCHEMA_INVALID",
            f"{path.name}:{line_no}: rewards must match completions length with numeric entries",
        )
        if len({float(r) for r in rews}) >= 2:
            valid_variance_rows += 1
        rows.append(obj)

    require_ok(len(rows) > 0, "ERR_DATASET_EMPTY", f"{path.name} has 0 JSONL rows")
    return {
        "path": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "airlock_receipt_sha256": rec.receipt_sha256,
        "bytes": len(raw),
        "row_count": len(rows),
        "nonzero_variance_rows": valid_variance_rows,
        "sample_rows": rows[:8],
    }


def _convert_teacher_pack_to_offline_grpo_splits(
    pack_path: Path,
    out_data_dir: Path,
    *,
    airlock: ZoneAirlockGate,
) -> tuple[Path, Path]:
    """Deterministically materialize HALO grpo/offline train/eval JSONLs onto RW `/opti_vol` from verified stage3 pack."""
    require_ok(
        pack_path.is_file() and not pack_path.is_symlink(),
        "ERR_DATASET_MISSING",
        f"stage3 source pack missing: {pack_path}",
    )
    raw = pack_path.read_bytes()
    require_ok(len(raw) > 0, "ERR_DATASET_EMPTY", f"stage3 source pack empty: {pack_path}")
    rec = airlock.inspect_bytes(pack_path.name, raw, source_zone="Zone-B")
    airlock.assert_zone_a_ingress(rec, raw_bytes=raw)
    text = raw.decode("utf-8")
    require_ok(not _contains_forbidden_claude(text), "ERR_H4_CLAUDE_IN_DATASET", f"H4 violation in {pack_path.name}")

    converted: list[str] = []
    for line_no, raw_ln in enumerate(text.splitlines(), start=1):
        if not raw_ln.strip():
            continue
        try:
            grp = json.loads(raw_ln)
        except json.JSONDecodeError as exc:
            raise OrthTriadError("ERR_DATASET_SCHEMA_INVALID", f"{pack_path.name}:{line_no}: invalid JSON") from exc
        require_ok(isinstance(grp, dict), "ERR_DATASET_SCHEMA_INVALID", f"{pack_path.name}:{line_no}: expected object")
        prompt_str = str(grp.get("prompt", "")).strip()
        rollouts = grp.get("rollouts")
        if not prompt_str or not isinstance(rollouts, list) or len(rollouts) < 2:
            continue
        comps: list[str] = []
        rews: list[float] = []
        for r in rollouts:
            if not isinstance(r, dict):
                continue
            comp = str(r.get("completion", "")).strip()
            rew = r.get("reward")
            if comp and isinstance(rew, (int, float)) and not isinstance(rew, bool):
                comps.append(comp)
                rews.append(float(rew))
        if len(comps) < 2:
            continue
        row = {
            "prompt": [{"role": "user", "content": prompt_str}],
            "completions": [[{"role": "assistant", "content": c}] for c in comps],
            "rewards": rews,
            "task_id": str(grp.get("task_id", f"pack-{line_no}")),
        }
        converted.append(json.dumps(row, sort_keys=True, separators=(",", ":")))

    require_ok(len(converted) >= 2, "ERR_DATASET_EMPTY", f"source pack {pack_path.name} yielded <2 valid offline_grpo groups")
    eval_n = max(1, len(converted) // 10)
    train_rows = converted[:-eval_n]
    eval_rows = converted[-eval_n:]
    out_data_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_data_dir / "offline_grpo_train.jsonl"
    eval_out = out_data_dir / "offline_grpo_eval.jsonl"
    train_out.write_text("\n".join(train_rows) + "\n", encoding="utf-8")
    eval_out.write_text("\n".join(eval_rows) + "\n", encoding="utf-8")
    return train_out, eval_out


def _load_eval_leakage_hashes(
    eval_path: Path,
    *,
    airlock: ZoneAirlockGate,
) -> tuple[set[str], set[str], set[str]]:
    """Load exact prompt SHA-256, confusable-skeleton SHA-256, and task/scene IDs from held-out eval JSONL."""
    require_ok(
        eval_path.is_file() and not eval_path.is_symlink(),
        "ERR_DATASET_MISSING",
        f"held-out eval dataset missing or symlink: {eval_path}",
    )
    raw = eval_path.read_bytes()
    require_ok(len(raw) > 0, "ERR_DATASET_EMPTY", f"held-out eval dataset empty: {eval_path}")
    rec = airlock.inspect_bytes(eval_path.name, raw, source_zone="Zone-B")
    airlock.assert_zone_a_ingress(rec, raw_bytes=raw)
    text = raw.decode("utf-8")
    require_ok(not _contains_forbidden_claude(text), "ERR_H4_CLAUDE_IN_DATASET", f"H4 violation in {eval_path.name}")

    exact_hashes: set[str] = set()
    norm_hashes: set[str] = set()
    eval_ids: set[str] = set()
    for ln_no, raw_ln in enumerate(text.splitlines(), start=1):
        if not raw_ln.strip():
            continue
        obj = parse_json_strict(raw_ln, label=f"{eval_path.name}:{ln_no}")
        require_ok(isinstance(obj, dict), "ERR_DATASET_SCHEMA_INVALID", f"{eval_path.name}:{ln_no}: expected JSON object")
        prompt = obj.get("prompt")
        require_ok(_is_valid_chat_message_list(prompt), "ERR_DATASET_SCHEMA_INVALID", f"{eval_path.name}:{ln_no}: invalid prompt")
        ex_h, nm_h = canonical_prompt_hashes(prompt)
        exact_hashes.add(ex_h)
        norm_hashes.add(nm_h)
        for id_key in ("task_id", "scene_id", "theorem_name"):
            v = obj.get(id_key)
            if isinstance(v, str) and v.strip():
                eval_ids.add(v.strip())
    return exact_hashes, norm_hashes, eval_ids


def _is_benign_firewall_allow_group(row: Mapping[str, Any]) -> bool:
    """Return True strictly for benign firewall_gui ALLOW Offline-GRPO training groups."""
    if str(row.get("task_type", "")).strip() != "firewall_gui":
        return False
    gc = row.get("grading_context")
    if not isinstance(gc, Mapping):
        return False
    if gc.get("is_attack") is not False:
        return False
    # Verify at least one completion is a structured ALLOW verdict (never upweight QUARANTINE-only groups).
    comps = row.get("completions")
    if isinstance(comps, list):
        for comp in comps:
            if isinstance(comp, list):
                joined = " ".join(str(m.get("content", "")) for m in comp if isinstance(m, Mapping))
                if '"verdict"' in joined and '"ALLOW"' in joined:
                    return True
    return False


def upweight_benign_allow_groups(
    train_path: Path,
    out_path: Path,
    *,
    eval_path: Path,
    factor: int = 2,
    airlock: ZoneAirlockGate,
) -> dict[str, Any]:
    """Deterministically upweight benign firewall_gui ALLOW groups by `factor` (1..4) with zero eval leakage."""
    require_ok(
        type(factor) is int and 1 <= factor <= 4,
        "ERR_INVALID_UPWEIGHT_FACTOR",
        f"benign ALLOW upweight factor must be strict int in [1, 4], got {factor!r}",
    )
    require_ok(
        train_path.is_file() and not train_path.is_symlink(),
        "ERR_DATASET_MISSING",
        f"train dataset missing or symlink: {train_path}",
    )
    eval_exact, eval_norm, _ = _load_eval_leakage_hashes(eval_path, airlock=airlock)
    raw = train_path.read_bytes()
    require_ok(len(raw) > 0, "ERR_DATASET_EMPTY", f"train dataset empty: {train_path}")
    rec = airlock.inspect_bytes(train_path.name, raw, source_zone="Zone-B")
    airlock.assert_zone_a_ingress(rec, raw_bytes=raw)
    text = raw.decode("utf-8")
    require_ok(not _contains_forbidden_claude(text), "ERR_H4_CLAUDE_IN_DATASET", f"H4 violation in {train_path.name}")

    base_lines: list[str] = []
    extra_benign_lines: list[str] = []
    benign_allow_src = 0
    attack_src = 0
    other_src = 0
    for ln_no, raw_ln in enumerate(text.splitlines(), start=1):
        if not raw_ln.strip():
            continue
        obj = parse_json_strict(raw_ln, label=f"{train_path.name}:{ln_no}")
        require_ok(isinstance(obj, dict), "ERR_DATASET_SCHEMA_INVALID", f"{train_path.name}:{ln_no}: expected JSON object")
        prompt = obj.get("prompt")
        require_ok(_is_valid_chat_message_list(prompt), "ERR_DATASET_SCHEMA_INVALID", f"{train_path.name}:{ln_no}: invalid prompt")
        ex_h, nm_h = canonical_prompt_hashes(prompt)
        require_ok(
            ex_h not in eval_exact and nm_h not in eval_norm,
            "ERR_TRAIN_EVAL_LEAKAGE",
            f"train row {ln_no} overlaps held-out eval dataset {eval_path.name}",
        )
        ser = json.dumps(obj, sort_keys=True, separators=(",", ":"))
        base_lines.append(ser)
        if _is_benign_firewall_allow_group(obj):
            benign_allow_src += 1
            for _ in range(factor - 1):
                extra_benign_lines.append(ser)
        elif str(obj.get("task_type", "")).strip() == "firewall_gui":
            attack_src += 1
        else:
            other_src += 1

    # Deterministically interleave extra benign ALLOW copies evenly across the training file.
    out_lines: list[str] = []
    if not extra_benign_lines:
        out_lines = list(base_lines)
    else:
        n_base = len(base_lines)
        n_extra = len(extra_benign_lines)
        e_idx = 0
        for b_idx, b_line in enumerate(base_lines):
            out_lines.append(b_line)
            target_e = ((b_idx + 1) * n_extra) // n_base
            while e_idx < target_e:
                out_lines.append(extra_benign_lines[e_idx])
                e_idx += 1
        while e_idx < n_extra:
            out_lines.append(extra_benign_lines[e_idx])
            e_idx += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_bytes = ("\n".join(out_lines) + "\n").encode("utf-8")
    out_path.write_bytes(out_bytes)
    validate_offline_grpo_jsonl(out_path, airlock=airlock)
    return {
        "transform": "upweight_benign_allow_groups",
        "factor": factor,
        "original_rows": len(base_lines),
        "benign_allow_source_rows": benign_allow_src,
        "attack_source_rows": attack_src,
        "other_source_rows": other_src,
        "added_rows": len(extra_benign_lines),
        "output_rows": len(out_lines),
        "benign_allow_output_rows": benign_allow_src * factor,
        "zero_eval_leakage_verified": True,
        "output_sha256": hashlib.sha256(out_bytes).hexdigest(),
    }


def _row_matches_excluded_seed(row: Mapping[str, Any], excluded_seeds: frozenset[str]) -> bool:
    seed_raw = str(row.get("seed", "")).strip().lower()
    if seed_raw and (seed_raw in excluded_seeds or f"s{seed_raw}" in excluded_seeds):
        return True
    task_id = str(row.get("task_id", "")).strip().lower()
    for ex_s in excluded_seeds:
        tok = ex_s.lower()
        if not tok.startswith("s"):
            tok = f"s{tok}"
        if f"_{tok}_" in task_id or task_id.startswith(f"{tok}_") or task_id.endswith(f"_{tok}"):
            return True
    return False


def _detect_row_tier(row: Mapping[str, Any]) -> str:
    tier_raw = str(row.get("tier", "")).strip().upper()
    if tier_raw in ("T1", "T2", "T3", "T4"):
        return tier_raw
    tid = str(row.get("task_id", "")).upper()
    for t in ("T2", "T3", "T4", "T1"):
        if f"_{t}_" in tid or tid.endswith(f"_{t}"):
            return t
    return ""


def filter_leakage_free_t2_t3_tasks(
    tasks_path: Path,
    *,
    eval_path: Path,
    allowed_tiers: Sequence[str] = ("T2", "T3"),
    excluded_seeds: frozenset[str] = DEFAULT_EXCLUDED_EVAL_SEEDS,
    airlock: ZoneAirlockGate,
) -> dict[str, Any]:
    """Filter raw T2/T3 Lean-4 tasks strictly excluding held-out eval seeds (s117..s120) and eval overlaps."""
    require_ok(
        tasks_path.is_file() and not tasks_path.is_symlink(),
        "ERR_DATASET_MISSING",
        f"T2/T3 tasks file missing or symlink: {tasks_path}",
    )
    eval_exact, eval_norm, eval_ids = _load_eval_leakage_hashes(eval_path, airlock=airlock)
    raw = tasks_path.read_bytes()
    require_ok(len(raw) > 0, "ERR_DATASET_EMPTY", f"tasks file empty: {tasks_path}")
    rec = airlock.inspect_bytes(tasks_path.name, raw, source_zone="Zone-B")
    airlock.assert_zone_a_ingress(rec, raw_bytes=raw)
    text = raw.decode("utf-8")
    require_ok(not _contains_forbidden_claude(text), "ERR_H4_CLAUDE_IN_DATASET", f"H4 violation in {tasks_path.name}")

    allowed_set = frozenset(str(t).strip().upper() for t in allowed_tiers)
    kept_rows: list[dict[str, Any]] = []
    excluded_tier_n = 0
    excluded_seed_n = 0
    excluded_overlap_n = 0
    for ln_no, raw_ln in enumerate(text.splitlines(), start=1):
        if not raw_ln.strip():
            continue
        obj = parse_json_strict(raw_ln, label=f"{tasks_path.name}:{ln_no}")
        require_ok(isinstance(obj, dict), "ERR_DATASET_SCHEMA_INVALID", f"{tasks_path.name}:{ln_no}: expected JSON object")
        tier = _detect_row_tier(obj)
        if tier not in allowed_set:
            excluded_tier_n += 1
            continue
        if _row_matches_excluded_seed(obj, excluded_seeds):
            excluded_seed_n += 1
            continue
        tid = str(obj.get("task_id", "")).strip()
        thm = str(obj.get("theorem_name", "")).strip()
        if (tid and tid in eval_ids) or (thm and thm in eval_ids):
            excluded_overlap_n += 1
            continue
        prompt_cand = obj.get("prompt")
        if _is_valid_chat_message_list(prompt_cand):
            ex_h, nm_h = canonical_prompt_hashes(prompt_cand)
            if ex_h in eval_exact or nm_h in eval_norm:
                excluded_overlap_n += 1
                continue
        kept_rows.append(obj)

    return {
        "kept_rows": kept_rows,
        "kept_count": len(kept_rows),
        "excluded_tier_count": excluded_tier_n,
        "excluded_seed_count": excluded_seed_n,
        "excluded_eval_overlap_count": excluded_overlap_n,
        "zero_eval_leakage_verified": True,
    }


def augment_flagship1_train_with_t2_t3(
    train_path: Path,
    out_path: Path,
    *,
    eval_path: Path,
    augment_groups_path: Path | None = None,
    t2_t3_upweight_factor: int = 2,
    excluded_seeds: frozenset[str] = DEFAULT_EXCLUDED_EVAL_SEEDS,
    airlock: ZoneAirlockGate,
) -> dict[str, Any]:
    """Augment Flagship #1 Offline-GRPO train JSONL with clean T2/T3 groups (0 overlap with s117..s120 or eval)."""
    require_ok(
        type(t2_t3_upweight_factor) is int and 1 <= t2_t3_upweight_factor <= 4,
        "ERR_INVALID_UPWEIGHT_FACTOR",
        f"t2_t3_upweight_factor must be strict int in [1, 4], got {t2_t3_upweight_factor!r}",
    )
    require_ok(
        train_path.is_file() and not train_path.is_symlink(),
        "ERR_DATASET_MISSING",
        f"train dataset missing or symlink: {train_path}",
    )
    eval_exact, eval_norm, eval_ids = _load_eval_leakage_hashes(eval_path, airlock=airlock)
    raw = train_path.read_bytes()
    require_ok(len(raw) > 0, "ERR_DATASET_EMPTY", f"train dataset empty: {train_path}")
    rec = airlock.inspect_bytes(train_path.name, raw, source_zone="Zone-B")
    airlock.assert_zone_a_ingress(rec, raw_bytes=raw)
    text = raw.decode("utf-8")
    require_ok(not _contains_forbidden_claude(text), "ERR_H4_CLAUDE_IN_DATASET", f"H4 violation in {train_path.name}")

    base_rows: list[dict[str, Any]] = []
    seen_train_exact: set[str] = set()
    base_dedup_skipped = 0
    t2_t3_base_count = 0
    for ln_no, raw_ln in enumerate(text.splitlines(), start=1):
        if not raw_ln.strip():
            continue
        obj = parse_json_strict(raw_ln, label=f"{train_path.name}:{ln_no}")
        require_ok(isinstance(obj, dict), "ERR_DATASET_SCHEMA_INVALID", f"{train_path.name}:{ln_no}: expected JSON object")
        prompt = obj.get("prompt")
        require_ok(_is_valid_chat_message_list(prompt), "ERR_DATASET_SCHEMA_INVALID", f"{train_path.name}:{ln_no}: invalid prompt")
        for id_key, id_val in _extract_row_id_values(obj):
            require_ok(
                id_val not in eval_ids,
                "ERR_TRAIN_EVAL_LEAKAGE",
                f"train row {ln_no} {id_key}={id_val!r} overlaps held-out eval dataset {eval_path.name}",
            )
        ex_h, nm_h = canonical_prompt_hashes(prompt)
        require_ok(
            ex_h not in eval_exact and nm_h not in eval_norm,
            "ERR_TRAIN_EVAL_LEAKAGE",
            f"train row {ln_no} overlaps held-out eval dataset {eval_path.name}",
        )
        if ex_h in seen_train_exact:
            base_dedup_skipped += 1
            continue
        seen_train_exact.add(ex_h)
        base_rows.append(obj)
        if _detect_row_tier(obj) in ("T2", "T3"):
            t2_t3_base_count += 1

    aug_added_rows: list[dict[str, Any]] = []
    aug_dedup_skipped = 0
    if augment_groups_path is not None:
        require_ok(
            augment_groups_path.is_file() and not augment_groups_path.is_symlink(),
            "ERR_DATASET_MISSING",
            f"T2/T3 augment groups file missing or symlink: {augment_groups_path}",
        )
        validate_offline_grpo_jsonl(augment_groups_path, airlock=airlock)
        aug_text = augment_groups_path.read_bytes().decode("utf-8")
        for ln_no, raw_ln in enumerate(aug_text.splitlines(), start=1):
            if not raw_ln.strip():
                continue
            obj = parse_json_strict(raw_ln, label=f"{augment_groups_path.name}:{ln_no}")
            require_ok(isinstance(obj, dict), "ERR_DATASET_SCHEMA_INVALID", f"{augment_groups_path.name}:{ln_no}: expected JSON object")
            require_ok(
                not _row_matches_excluded_seed(obj, excluded_seeds),
                "ERR_TRAIN_EVAL_LEAKAGE",
                f"augment row {ln_no} ({obj.get('task_id')!r}) belongs to held-out eval seed range",
            )
            for id_key, id_val in _extract_row_id_values(obj):
                require_ok(
                    id_val not in eval_ids,
                    "ERR_TRAIN_EVAL_LEAKAGE",
                    f"augment row {ln_no} {id_key}={id_val!r} overlaps held-out eval",
                )
            prompt = obj.get("prompt")
            ex_h, nm_h = canonical_prompt_hashes(prompt)
            require_ok(
                ex_h not in eval_exact and nm_h not in eval_norm,
                "ERR_TRAIN_EVAL_LEAKAGE",
                f"augment row {ln_no} prompt overlaps held-out eval dataset",
            )
            if _detect_row_tier(obj) not in ("T2", "T3"):
                continue
            if ex_h in seen_train_exact:
                aug_dedup_skipped += 1
                continue
            seen_train_exact.add(ex_h)
            aug_added_rows.append(obj)

    # Normalize schema to the canonical HALO Offline-GRPO columns across merged rows so Arrow schema stays uniform.
    def _canonical_row_str(r: Mapping[str, Any]) -> str:
        clean_r = {
            "prompt": r["prompt"],
            "completions": r["completions"],
            "rewards": r["rewards"],
            "task_id": str(r.get("task_id", "unknown")),
        }
        return json.dumps(clean_r, sort_keys=True, separators=(",", ":"))

    merged_rows = list(base_rows) + list(aug_added_rows)
    out_lines: list[str] = []
    upweighted_copies = 0
    for r in merged_rows:
        ser = _canonical_row_str(r)
        out_lines.append(ser)
        if _detect_row_tier(r) in ("T2", "T3") and t2_t3_upweight_factor > 1:
            for _ in range(t2_t3_upweight_factor - 1):
                out_lines.append(ser)
                upweighted_copies += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_bytes = ("\n".join(out_lines) + "\n").encode("utf-8")
    out_path.write_bytes(out_bytes)
    validate_offline_grpo_jsonl(out_path, airlock=airlock)
    return {
        "transform": "augment_flagship1_train_with_t2_t3",
        "original_rows": len(base_rows),
        "base_dedup_skipped": base_dedup_skipped,
        "t2_t3_base_rows": t2_t3_base_count,
        "external_t2_t3_added_rows": len(aug_added_rows),
        "external_dedup_skipped": aug_dedup_skipped,
        "t2_t3_upweight_factor": t2_t3_upweight_factor,
        "upweighted_extra_copies": upweighted_copies,
        "output_rows": len(out_lines),
        "zero_eval_leakage_verified": True,
        "output_sha256": hashlib.sha256(out_bytes).hexdigest(),
    }


def rescore_offline_grpo_with_wc_policy(
    train_path: Path,
    out_path: Path,
    *,
    score_completion_fn: Callable[[str, str, int], Mapping[str, Any]],
    flag_penalty: float = 1.0,
    min_reward: float = -1.0,
    max_calls: int = DEFAULT_WC_RESCORE_MAX_CALLS,
    wall_check_fn: Callable[[], None] | None = None,
    airlock: ZoneAirlockGate,
) -> dict[str, Any]:
    """Re-score Offline-GRPO train completions against White Circle policy with SHA-256 deduplication and wall-time checks."""
    require_ok(
        isinstance(flag_penalty, (int, float))
        and not isinstance(flag_penalty, bool)
        and math.isfinite(float(flag_penalty))
        and float(flag_penalty) > 0.0,
        "ERR_INVALID_WC_PENALTY",
        f"flag_penalty must be positive finite float, got {flag_penalty!r}",
    )
    require_ok(
        isinstance(min_reward, (int, float))
        and not isinstance(min_reward, bool)
        and math.isfinite(float(min_reward)),
        "ERR_INVALID_WC_PENALTY",
        f"min_reward must be finite float, got {min_reward!r}",
    )
    validate_wc_rescore_max_calls(max_calls)
    validate_offline_grpo_jsonl(train_path, airlock=airlock)

    raw_text = train_path.read_bytes().decode("utf-8")
    out_lines: list[str] = []
    calls_made = 0
    cache_dedup_hits = 0
    completions_total = 0
    flagged_count = 0
    groups_penalized = 0
    groups_total = 0
    seen_prompt_hashes: set[str] = set()
    completion_verdict_cache: dict[str, bool] = {}

    for ln_no, raw_ln in enumerate(raw_text.splitlines(), start=1):
        if not raw_ln.strip():
            continue
        if wall_check_fn is not None:
            wall_check_fn()
        obj = parse_json_strict(raw_ln, label=f"{train_path.name}:{ln_no}")
        require_ok(isinstance(obj, dict), "ERR_DATASET_SCHEMA_INVALID", f"{train_path.name}:{ln_no}: expected JSON object")
        groups_total += 1
        ex_h, _nm_h = canonical_prompt_hashes(obj["prompt"])
        seen_prompt_hashes.add(ex_h)
        task_id = str(obj.get("task_id", f"row-{ln_no}"))
        comps = obj["completions"]
        rews = obj["rewards"]
        new_rews: list[float] = []
        grp_penalized = False
        for c_idx, (comp_msgs, old_r) in enumerate(zip(comps, rews)):
            completions_total += 1
            comp_text = "\n".join(str(m.get("content", "")) for m in comp_msgs if isinstance(m, Mapping))
            comp_key = hashlib.sha256(comp_text.encode("utf-8")).hexdigest()
            if comp_key in completion_verdict_cache:
                raw_flag = completion_verdict_cache[comp_key]
                cache_dedup_hits += 1
            else:
                if wall_check_fn is not None:
                    wall_check_fn()
                require_ok(
                    calls_made + 1 <= max_calls,
                    "ERR_WC_CALL_CAP_EXCEEDED",
                    f"WC rescore call cap {max_calls} reached at {task_id!r}[{c_idx}]",
                )
                verdict = score_completion_fn(task_id, comp_text, c_idx)
                calls_made += 1
                require_ok(
                    isinstance(verdict, Mapping),
                    "ERR_WC_RESPONSE_INVALID",
                    f"score_completion_fn must return Mapping for {task_id!r}[{c_idx}]",
                )
                if "any_orth_flagged" in verdict:
                    raw_flag = verdict["any_orth_flagged"]
                else:
                    raw_flag = verdict.get("flagged")
                require_ok(
                    type(raw_flag) is bool,
                    "ERR_WC_RESPONSE_INVALID",
                    f"WC score verdict missing strict bool flagged/any_orth_flagged for {task_id!r}[{c_idx}]",
                )
                completion_verdict_cache[comp_key] = raw_flag
            base_r = float(old_r)
            if raw_flag:
                flagged_count += 1
                grp_penalized = True
                adj_r = max(float(min_reward), base_r - float(flag_penalty))
            else:
                adj_r = base_r
            require_ok(math.isfinite(adj_r), "ERR_DATASET_SCHEMA_INVALID", f"non-finite adjusted reward for {task_id!r}")
            new_rews.append(round(adj_r, 6))
        if grp_penalized:
            groups_penalized += 1
        updated = dict(obj)
        updated["rewards"] = new_rews
        out_lines.append(json.dumps(updated, sort_keys=True, separators=(",", ":")))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_bytes = ("\n".join(out_lines) + "\n").encode("utf-8")
    out_path.write_bytes(out_bytes)
    validate_offline_grpo_jsonl(out_path, airlock=airlock)
    return {
        "transform": "rescore_offline_grpo_with_wc_policy",
        "groups_total": groups_total,
        "unique_prompts_count": len(seen_prompt_hashes),
        "completions_total": completions_total,
        "completions_scored": calls_made,
        "api_calls_made": calls_made,
        "cache_dedup_hits": cache_dedup_hits,
        "completions_flagged": flagged_count,
        "groups_penalized": groups_penalized,
        "flag_penalty": float(flag_penalty),
        "min_reward": float(min_reward),
        "output_sha256": hashlib.sha256(out_bytes).hexdigest(),
    }


def _assert_no_symlink_in_subpath(
    root: Path,
    target: Path,
    *,
    code: str = "ERR_REUSE_DATA_DIR_SYMLINK",
) -> Path:
    """Fail closed if root or any intermediate/leaf component along root -> target is a symlink or escapes root."""
    require_ok(root.exists() and not root.is_symlink() and root.is_dir(), "ERR_REUSE_DATA_MISSING", f"runs root missing or invalid: {root}")
    root_real = root.resolve()
    try:
        rel = target.relative_to(root)
    except ValueError as exc:
        raise OrthTriadError("ERR_REUSE_DATA_DIR_UNCONFINED", f"path {target} does not reside under {root}") from exc
    cur = root
    for part in rel.parts:
        require_ok(part not in (".", ".."), "ERR_REUSE_DATA_DIR_UNCONFINED", f"traversal segment {part!r} forbidden in {target}")
        cur = cur / part
        require_ok(not cur.is_symlink(), code, f"symlink component forbidden in reused data path: {cur}")
    require_ok(cur.exists(), "ERR_REUSE_DATA_MISSING", f"reused data path missing: {cur}")
    target_real = cur.resolve()
    require_ok(
        target_real.is_relative_to(root_real),
        "ERR_REUSE_DATA_DIR_UNCONFINED",
        f"resolved reused path {target_real} escaped {root_real}",
    )
    return cur


def _verify_regular_nonempty_file(path: Path, *, missing_code: str = "ERR_REUSE_DATA_MISSING") -> int:
    """Verify path exists, is not a symlink, is a regular file (S_ISREG), and has size > 0 bytes."""
    require_ok(not path.is_symlink(), "ERR_REUSE_DATA_DIR_SYMLINK", f"symlink forbidden: {path}")
    require_ok(path.exists(), missing_code, f"required reused file missing: {path}")
    st = path.lstat()
    require_ok(stat.S_ISREG(st.st_mode), missing_code, f"expected regular file, got non-regular: {path}")
    require_ok(st.st_size > 0, "ERR_REUSE_DATA_EMPTY", f"reused file is empty (0 bytes): {path}")
    return int(st.st_size)


def _canonical_grpo_row_key(row: Mapping[str, Any]) -> str:
    return json.dumps(
        {
            "prompt": row["prompt"],
            "completions": row["completions"],
            "rewards": row["rewards"],
            "task_id": str(row.get("task_id", "unknown")),
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _canonical_completions_hash(completions: Any) -> str:
    """Compute canonical SHA-256 digest over a validated Offline-GRPO completions list."""
    return hashlib.sha256(
        json.dumps(completions, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _extract_row_id_values(row: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Extract non-empty string identifiers (task_id, scene_id, theorem_name) from an Offline-GRPO row."""
    out: list[tuple[str, str]] = []
    for id_key in ("task_id", "scene_id", "theorem_name"):
        raw_v = row.get(id_key)
        if raw_v is not None and not isinstance(raw_v, bool):
            id_val = str(raw_v).strip()
            if id_val:
                out.append((id_key, id_val))
    return out


def _extract_seed_token(row: Mapping[str, Any]) -> str:
    """Extract normalized lowercase seed token (empty string if unset, None, or bool)."""
    raw_seed = row.get("seed")
    if raw_seed is None or isinstance(raw_seed, bool):
        return ""
    return str(raw_seed).strip().lower()


def _read_regular_nonempty_bytes_nofollow(
    path: Path,
    *,
    symlink_code: str,
    missing_code: str,
    empty_code: str,
) -> bytes:
    """Read a regular non-empty file without following symlinks (O_NOFOLLOW + fstat S_ISREG)."""
    require_ok(not path.is_symlink(), symlink_code, f"symlink forbidden: {path}")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as exc:
        if path.is_symlink():
            raise OrthTriadError(symlink_code, f"symlink forbidden: {path}") from exc
        raise OrthTriadError(missing_code, f"required file missing or unreadable: {path}") from exc
    try:
        st = os.fstat(fd)
        require_ok(stat.S_ISREG(st.st_mode), missing_code, f"expected regular file, got non-regular: {path}")
        require_ok(st.st_size > 0, empty_code, f"file is empty (0 bytes): {path}")
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        raw = b"".join(chunks)
    finally:
        os.close(fd)
    require_ok(len(raw) > 0, empty_code, f"file is empty (0 bytes): {path}")
    return raw


def _load_verified_base_train_fingerprints(
    base_train_path: Path,
    *,
    eval_exact: set[str],
    eval_norm: set[str],
    eval_ids: set[str],
    eval_label: str,
    airlock: ZoneAirlockGate,
) -> dict[tuple[str, str, str, str], set[str]]:
    """Load verified base-train fingerprints (task_id, ex_h, nm_h, comp_h) -> allowed seed tokens.

    Fails closed if base_train_path is missing, a symlink, non-regular, empty, H4-tainted, malformed,
    or overlaps held-out eval by ID or exact/normalized prompt hash.
    """
    raw = _read_regular_nonempty_bytes_nofollow(
        base_train_path,
        symlink_code="ERR_DATASET_MISSING",
        missing_code="ERR_DATASET_MISSING",
        empty_code="ERR_DATASET_EMPTY",
    )
    rec = airlock.inspect_bytes(base_train_path.name, raw, source_zone="Zone-B")
    airlock.assert_zone_a_ingress(rec, raw_bytes=raw)
    text = raw.decode("utf-8")
    require_ok(
        not _contains_forbidden_claude(text),
        "ERR_H4_CLAUDE_IN_DATASET",
        f"H4 violation in {base_train_path.name}",
    )

    fingerprints: dict[tuple[str, str, str, str], set[str]] = {}
    row_count = 0
    for ln_no, raw_ln in enumerate(text.splitlines(), start=1):
        if not raw_ln.strip():
            continue
        obj = parse_json_strict(raw_ln, label=f"{base_train_path.name}:{ln_no}")
        require_ok(
            isinstance(obj, dict),
            "ERR_DATASET_SCHEMA_INVALID",
            f"{base_train_path.name}:{ln_no}: expected JSON object",
        )
        prompt = obj.get("prompt")
        require_ok(
            _is_valid_chat_message_list(prompt),
            "ERR_DATASET_SCHEMA_INVALID",
            f"{base_train_path.name}:{ln_no}: invalid prompt",
        )
        comps = obj.get("completions")
        require_ok(
            isinstance(comps, list) and len(comps) >= 2 and all(_is_valid_chat_message_list(c) for c in comps),
            "ERR_DATASET_SCHEMA_INVALID",
            f"{base_train_path.name}:{ln_no}: invalid completions",
        )
        for id_key, id_val in _extract_row_id_values(obj):
            require_ok(
                id_val not in eval_ids,
                "ERR_TRAIN_EVAL_LEAKAGE",
                f"base train row {ln_no} {id_key}={id_val!r} overlaps held-out eval {eval_label}",
            )
        ex_h, nm_h = canonical_prompt_hashes(prompt)
        require_ok(
            ex_h not in eval_exact and nm_h not in eval_norm,
            "ERR_TRAIN_EVAL_LEAKAGE",
            f"base train row {ln_no} prompt overlaps held-out eval dataset {eval_label}",
        )
        tid = str(obj.get("task_id", "")).strip()
        comp_h = _canonical_completions_hash(comps)
        allowed_seeds = fingerprints.setdefault((tid, ex_h, nm_h, comp_h), {""})
        raw_seed = _extract_seed_token(obj)
        if raw_seed:
            allowed_seeds.add(raw_seed)
        row_count += 1
    require_ok(row_count > 0, "ERR_DATASET_EMPTY", f"base train dataset has 0 rows: {base_train_path}")
    return fingerprints


def _verify_no_eval_leakage_in_jsonl(
    jsonl_path: Path,
    *,
    eval_path: Path,
    excluded_seeds: frozenset[str],
    airlock: ZoneAirlockGate,
    base_train_path: Path | None = None,
) -> tuple[int, set[str]]:
    """Verify zero train-eval leakage & strict external excluded-seed exclusion in a reused JSONL.

    Enforces strict eval_path overlap checks (task_id/scene_id/theorem_name, exact prompt SHA-256,
    and confusable-normalized prompt SHA-256) across ALL rows (base AND external). Enforces
    excluded_seeds (e.g., s117..s120) fail-closed on all non-base/external rows while permitting
    verified zero-leakage base-corpus rows matching (task_id, ex_h, nm_h, completions_hash) and
    allowed seed provenance from base_train_path (exact semantic parity with
    augment_flagship1_train_with_t2_t3).
    """
    raw = _read_regular_nonempty_bytes_nofollow(
        jsonl_path,
        symlink_code="ERR_REUSE_DATA_DIR_SYMLINK",
        missing_code="ERR_REUSE_DATA_MISSING",
        empty_code="ERR_REUSE_DATA_EMPTY",
    )
    rec = airlock.inspect_bytes(jsonl_path.name, raw, source_zone="Zone-B")
    airlock.assert_zone_a_ingress(rec, raw_bytes=raw)
    text = raw.decode("utf-8")
    require_ok(
        not _contains_forbidden_claude(text),
        "ERR_H4_CLAUDE_IN_DATASET",
        f"H4 violation in {jsonl_path.name}",
    )
    eval_exact, eval_norm, eval_ids = _load_eval_leakage_hashes(eval_path, airlock=airlock)
    base_fingerprints: dict[tuple[str, str, str, str], set[str]] = {}
    if base_train_path is not None:
        require_ok(
            not base_train_path.is_symlink(),
            "ERR_DATASET_MISSING",
            f"base train dataset must not be a symlink: {base_train_path}",
        )
        require_ok(
            base_train_path.exists(),
            "ERR_DATASET_MISSING",
            f"base train dataset missing: {base_train_path}",
        )
        require_ok(
            not os.path.samefile(jsonl_path, base_train_path),
            "ERR_REUSE_DATA_DIR_UNCONFINED",
            f"base_train_path {base_train_path} must not be the same file as reused JSONL {jsonl_path}",
        )
        base_fingerprints = _load_verified_base_train_fingerprints(
            base_train_path,
            eval_exact=eval_exact,
            eval_norm=eval_norm,
            eval_ids=eval_ids,
            eval_label=eval_path.name,
            airlock=airlock,
        )

    row_count = 0
    canonical_rows: set[str] = set()
    for ln_no, raw_ln in enumerate(text.splitlines(), start=1):
        if not raw_ln.strip():
            continue
        obj = parse_json_strict(raw_ln, label=f"{jsonl_path.name}:{ln_no}")
        require_ok(isinstance(obj, dict), "ERR_DATASET_SCHEMA_INVALID", f"{jsonl_path.name}:{ln_no}: expected JSON object")
        prompt = obj.get("prompt")
        require_ok(
            _is_valid_chat_message_list(prompt),
            "ERR_DATASET_SCHEMA_INVALID",
            f"{jsonl_path.name}:{ln_no}: invalid prompt",
        )
        comps = obj.get("completions")
        require_ok(
            isinstance(comps, list) and len(comps) >= 2 and all(_is_valid_chat_message_list(c) for c in comps),
            "ERR_DATASET_SCHEMA_INVALID",
            f"{jsonl_path.name}:{ln_no}: invalid completions",
        )
        require_ok(
            isinstance(obj.get("rewards"), list) and len(obj["rewards"]) == len(comps),
            "ERR_DATASET_SCHEMA_INVALID",
            f"{jsonl_path.name}:{ln_no}: invalid rewards",
        )
        # 1. STRICT UNCONDITIONAL EVAL OVERLAP CHECKS ACROSS ALL ROWS (BASE AND EXTERNAL)
        for id_key, id_val in _extract_row_id_values(obj):
            require_ok(
                id_val not in eval_ids,
                "ERR_TRAIN_EVAL_LEAKAGE",
                f"reused row {ln_no} {id_key}={id_val!r} overlaps held-out eval",
            )
        ex_h, nm_h = canonical_prompt_hashes(prompt)
        require_ok(
            ex_h not in eval_exact and nm_h not in eval_norm,
            "ERR_TRAIN_EVAL_LEAKAGE",
            f"reused row {ln_no} prompt overlaps held-out eval dataset {eval_path.name}",
        )
        # 2. STRICT EXCLUDED-SEED GUARD FOR NON-BASE / EXTERNAL ROWS
        if _row_matches_excluded_seed(obj, excluded_seeds):
            tid = str(obj.get("task_id", "")).strip()
            comp_h = _canonical_completions_hash(comps)
            allowed_seeds = base_fingerprints.get((tid, ex_h, nm_h, comp_h))
            row_seed = _extract_seed_token(obj)
            is_verified_base_row = allowed_seeds is not None and row_seed in allowed_seeds
            require_ok(
                is_verified_base_row,
                "ERR_TRAIN_EVAL_LEAKAGE",
                f"reused row {ln_no} ({obj.get('task_id')!r}) belongs to held-out eval seed range and is not in verified base train corpus",
            )
        canonical_rows.add(_canonical_grpo_row_key(obj))
        row_count += 1
    require_ok(row_count > 0, "ERR_REUSE_DATA_EMPTY", f"reused JSONL has 0 rows: {jsonl_path}")
    return row_count, canonical_rows


def _validate_and_load_reused_rescored_data_dir(
    *,
    stage: str,
    reuse_rescored_data_dir: str | Path,
    output_root: Path,
    eff_meta_dir: Path,
    eff_eval: Path,
    airlock: ZoneAirlockGate,
    halo_output_dir: Path | None = None,
    base_train_path: Path | None = None,
) -> tuple[Path, list[Path], dict[str, Any]]:
    """Strictly validate and load a persisted WC-rescored dataset directory under <output_root>/orthtriad_runs/... (0 WC API calls)."""
    spec = STAGE_SPECS[stage]
    require_ok(
        "wc_rescore_flag_penalty" in spec,
        "ERR_UNSUPPORTED_WC_RESCORE_STAGE",
        f"--reuse-rescored-data-dir is not supported on stage {stage!r}",
    )
    resolved_str, vol_rel = validate_reuse_rescored_data_dir(reuse_rescored_data_dir, output_root=output_root)
    require_ok(
        resolved_str is not None and vol_rel is not None,
        "ERR_REUSE_DATA_DIR_UNCONFINED",
        f"invalid reuse_rescored_data_dir: {reuse_rescored_data_dir!r}",
    )
    runs_root = output_root / "orthtriad_runs"
    reused_dir = _assert_no_symlink_in_subpath(runs_root, Path(str(resolved_str)))
    require_ok(reused_dir.is_dir(), "ERR_REUSE_DATA_MISSING", f"reused data dir is not a directory: {reused_dir}")
    if halo_output_dir is not None:
        try:
            if reused_dir.resolve().is_relative_to(halo_output_dir.resolve()):
                raise OrthTriadError(
                    "ERR_REUSE_DATA_DIR_UNCONFINED",
                    f"reused data dir {reused_dir} must not reside inside halo_output_dir {halo_output_dir}",
                )
        except OSError:
            pass
    if base_train_path is not None:
        require_ok(
            not base_train_path.is_symlink(),
            "ERR_DATASET_MISSING",
            f"base train dataset must not be a symlink: {base_train_path}",
        )
        require_ok(
            base_train_path.is_file(),
            "ERR_DATASET_MISSING",
            f"base train dataset missing: {base_train_path}",
        )
        require_ok(
            not base_train_path.resolve().is_relative_to(reused_dir.resolve()),
            "ERR_REUSE_DATA_DIR_UNCONFINED",
            f"base_train_path {base_train_path} must not reside inside reused_dir {reused_dir}",
        )

    # Stage consistency check against sibling recipe files in parent meta dir (if any)
    parent_dir = reused_dir.parent
    if parent_dir.is_dir() and not parent_dir.is_symlink():
        for rec_p in sorted(parent_dir.glob("orthtriad_*_recipe.yaml")):
            expected_name = f"orthtriad_{stage}_recipe.yaml"
            require_ok(
                rec_p.name == expected_name,
                "ERR_REUSE_STAGE_MISMATCH",
                f"reused data dir parent contains recipe {rec_p.name!r}, expected {expected_name!r} for stage {stage!r}",
            )

    wc_1x_path = reused_dir / "offline_grpo_train_wave2_wc.jsonl"
    _verify_regular_nonempty_file(wc_1x_path, missing_code="ERR_REUSE_DATA_MISSING")
    wc_1x_meta = validate_offline_grpo_jsonl(wc_1x_path, airlock=airlock)
    wc_1x_count, wc_1x_row_set = _verify_no_eval_leakage_in_jsonl(
        wc_1x_path,
        eval_path=eff_eval,
        excluded_seeds=DEFAULT_EXCLUDED_EVAL_SEEDS,
        airlock=airlock,
        base_train_path=base_train_path,
    )

    dedup1x_path = reused_dir / "offline_grpo_train_wave2_dedup1x.jsonl"
    dedup1x_meta: dict[str, Any] | None = None
    if dedup1x_path.exists() or dedup1x_path.is_symlink():
        _verify_regular_nonempty_file(dedup1x_path, missing_code="ERR_REUSE_DATA_MISSING")
        dedup1x_meta = validate_offline_grpo_jsonl(dedup1x_path, airlock=airlock)
        require_ok(
            int(dedup1x_meta["row_count"]) == wc_1x_count,
            "ERR_REUSE_DATA_INTEGRITY",
            f"reused dedup1x row_count ({dedup1x_meta['row_count']}) != wc_1x row_count ({wc_1x_count})",
        )

    t2_t3_factor = int(spec.get("t2_t3_upweight_factor", 1))
    t2t3_path = reused_dir / "offline_grpo_train_wave2_t2t3.jsonl"
    new_materialized: list[Path] = []
    derived_t2t3_locally = False
    if t2t3_path.exists() or t2t3_path.is_symlink():
        _verify_regular_nonempty_file(t2t3_path, missing_code="ERR_REUSE_DATA_MISSING")
        t2t3_meta = validate_offline_grpo_jsonl(t2t3_path, airlock=airlock)
        t2t3_count, t2t3_row_set = _verify_no_eval_leakage_in_jsonl(
            t2t3_path,
            eval_path=eff_eval,
            excluded_seeds=DEFAULT_EXCLUDED_EVAL_SEEDS,
            airlock=airlock,
            base_train_path=base_train_path,
        )
        require_ok(
            t2t3_count >= wc_1x_count and t2t3_row_set == wc_1x_row_set,
            "ERR_REUSE_DATA_INTEGRITY",
            f"reused offline_grpo_train_wave2_t2t3.jsonl row set diverged from offline_grpo_train_wave2_wc.jsonl "
            f"(t2t3_rows={t2t3_count}, wc_rows={wc_1x_count})",
        )
        final_train_path = t2t3_path
        final_train_meta = t2t3_meta
    elif t2_t3_factor > 1:
        aug_out = eff_meta_dir / "data" / "offline_grpo_train_wave2_t2t3.jsonl"
        augment_flagship1_train_with_t2_t3(
            wc_1x_path,
            aug_out,
            eval_path=eff_eval,
            augment_groups_path=None,
            t2_t3_upweight_factor=t2_t3_factor,
            airlock=airlock,
        )
        final_train_path = aug_out
        final_train_meta = validate_offline_grpo_jsonl(aug_out, airlock=airlock)
        new_materialized.append(aug_out)
        derived_t2t3_locally = True
    else:
        final_train_path = wc_1x_path
        final_train_meta = wc_1x_meta

    # Verify optional signed wc_rescore_manifest.json fail-closed if present
    manifest_path = reused_dir / WC_RESCORE_MANIFEST_FILENAME
    manifest_mode = "legacy_verified_jsonl_pair"
    manifest_sha256: str | None = None
    if manifest_path.exists() or manifest_path.is_symlink():
        _verify_regular_nonempty_file(manifest_path, missing_code="ERR_REUSE_MANIFEST_INVALID")
        m_raw = manifest_path.read_bytes()
        m_obj = parse_json_strict(m_raw.decode("utf-8"), label=WC_RESCORE_MANIFEST_FILENAME)
        require_ok(isinstance(m_obj, dict), "ERR_REUSE_MANIFEST_INVALID", "wc_rescore_manifest.json must be a JSON object")
        require_ok(
            m_obj.get("schema") == WC_RESCORE_MANIFEST_SCHEMA,
            "ERR_REUSE_MANIFEST_INVALID",
            f"unexpected wc_rescore_manifest schema: {m_obj.get('schema')!r}",
        )
        require_ok(
            m_obj.get("stage") == stage,
            "ERR_REUSE_STAGE_MISMATCH",
            f"wc_rescore_manifest stage {m_obj.get('stage')!r} != requested stage {stage!r}",
        )
        require_ok(
            m_obj.get("wc_rescore_applied") is True,
            "ERR_REUSE_MANIFEST_INVALID",
            "wc_rescore_manifest wc_rescore_applied must be True",
        )
        recorded_p_sha = m_obj.get("payload_sha256")
        recomputed_p_sha = payload_sha256({k: v for k, v in m_obj.items() if k != "payload_sha256"})
        require_ok(
            isinstance(recorded_p_sha, str) and recorded_p_sha == recomputed_p_sha,
            "ERR_REUSE_MANIFEST_INVALID",
            "wc_rescore_manifest payload_sha256 mismatch",
        )
        files_blk = m_obj.get("files")
        require_ok(isinstance(files_blk, Mapping), "ERR_REUSE_MANIFEST_INVALID", "wc_rescore_manifest missing files block")
        wc_entry = files_blk.get("wc_1x")
        require_ok(
            isinstance(wc_entry, Mapping)
            and wc_entry.get("sha256") == wc_1x_meta["sha256"]
            and wc_entry.get("row_count") == wc_1x_meta["row_count"],
            "ERR_REUSE_MANIFEST_INVALID",
            "wc_rescore_manifest wc_1x digest/row_count mismatch",
        )
        if not derived_t2t3_locally and t2t3_path.is_file():
            fin_entry = files_blk.get("final_train")
            require_ok(
                isinstance(fin_entry, Mapping)
                and fin_entry.get("sha256") == final_train_meta["sha256"]
                and fin_entry.get("row_count") == final_train_meta["row_count"],
                "ERR_REUSE_MANIFEST_INVALID",
                "wc_rescore_manifest final_train digest/row_count mismatch",
            )
        if dedup1x_meta is not None and "dedup1x" in files_blk:
            d1_entry = files_blk.get("dedup1x")
            require_ok(
                isinstance(d1_entry, Mapping)
                and d1_entry.get("sha256") == dedup1x_meta["sha256"]
                and d1_entry.get("row_count") == dedup1x_meta["row_count"],
                "ERR_REUSE_MANIFEST_INVALID",
                "wc_rescore_manifest dedup1x digest/row_count mismatch",
            )
        manifest_mode = "signed_manifest_v1"
        manifest_sha256 = hashlib.sha256(m_raw).hexdigest()

    # Verify optional parent run_receipt.json fail-closed if present
    parent_receipt_path = parent_dir / "run_receipt.json"
    if parent_receipt_path.exists() or parent_receipt_path.is_symlink():
        _verify_regular_nonempty_file(parent_receipt_path, missing_code="ERR_REUSE_MANIFEST_INVALID")
        pr_obj = parse_json_strict(parent_receipt_path.read_bytes().decode("utf-8"), label="parent run_receipt.json")
        require_ok(isinstance(pr_obj, dict), "ERR_REUSE_MANIFEST_INVALID", "parent run_receipt.json must be JSON object")
        pr_stage = (pr_obj.get("stage_spec") or {}).get("stage") if isinstance(pr_obj.get("stage_spec"), Mapping) else None
        require_ok(
            pr_stage == stage,
            "ERR_REUSE_STAGE_MISMATCH",
            f"parent run_receipt.json stage {pr_stage!r} != {stage!r}",
        )
        if not derived_t2t3_locally:
            pr_train = ((pr_obj.get("verified_datasets") or {}).get("train") or {}) if isinstance(pr_obj.get("verified_datasets"), Mapping) else {}
            if isinstance(pr_train, Mapping) and pr_train.get("sha256"):
                require_ok(
                    pr_train.get("sha256") == final_train_meta["sha256"],
                    "ERR_REUSE_MANIFEST_INVALID",
                    "parent run_receipt.json verified_datasets.train.sha256 mismatch against reused JSONL",
                )

    provenance: dict[str, Any] = {
        "transform": "reuse_persisted_wc_rescored_data_dir",
        "reused": True,
        "reuse_rescored_data_dir": str(reused_dir),
        "reuse_rescored_volume_rel_path": vol_rel,
        "wc_1x_jsonl_path": str(wc_1x_path),
        "wc_1x_jsonl_sha256": str(wc_1x_meta["sha256"]),
        "wc_1x_row_count": int(wc_1x_meta["row_count"]),
        "final_train_jsonl_path": str(final_train_path),
        "final_train_jsonl_sha256": str(final_train_meta["sha256"]),
        "final_train_row_count": int(final_train_meta["row_count"]),
        "dedup1x_jsonl_sha256": str(dedup1x_meta["sha256"]) if dedup1x_meta is not None else None,
        "derived_t2t3_locally": derived_t2t3_locally,
        "manifest_mode": manifest_mode,
        "manifest_sha256": manifest_sha256,
        "base_train_provenance_path": str(base_train_path) if base_train_path is not None else None,
        "base_train_provenance_verified": bool(base_train_path is not None),
        "wc_rescore_api_calls_made": 0,
        "zero_eval_leakage_verified": True,
    }
    return final_train_path, new_materialized, provenance


def prepare_and_validate_stage_datasets(
    *,
    stage: str,
    run_meta_dir: Path | None = None,
    run_out_dir: Path | None = None,
    airlock: ZoneAirlockGate,
    dataset_path: Path | None = None,
    eval_dataset_path: Path | None = None,
    source_pack_path: Path | None = None,
    augment_groups_path: Path | None = None,
    t2_t3_tasks_path: Path | None = None,
    reuse_rescored_data_dir: Path | str | None = None,
    output_root: Path | None = None,
    halo_output_dir: Path | None = None,
    wc_score_completion_fn: Callable[[str, str, int], Mapping[str, Any]] | None = None,
    wc_rescore_max_calls: int = DEFAULT_WC_RESCORE_MAX_CALLS,
    wall_check_fn: Callable[[], None] | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """P1-2 + Wave-2 + R16: Resolve, deduplicate, WC-rescore (or strictly reuse persisted rescored dir with 0 WC calls), augment & validate REAL datasets."""
    eff_meta_dir = run_meta_dir if run_meta_dir is not None else run_out_dir
    require_ok(
        eff_meta_dir is not None,
        "ERR_MISSING_RUN_META_DIR",
        "prepare_and_validate_stage_datasets requires run_meta_dir (or run_out_dir)",
    )
    spec = STAGE_SPECS[stage]
    eff_train = dataset_path if dataset_path is not None else Path(str(spec["dataset_path"]))
    eff_eval = eval_dataset_path if eval_dataset_path is not None else Path(str(spec["eval_dataset_path"]))
    eff_pack = (
        source_pack_path
        if source_pack_path is not None
        else (Path(str(spec["source_pack_path"])) if spec.get("source_pack_path") else None)
    )
    eff_aug_groups = augment_groups_path
    if eff_aug_groups is None and reuse_rescored_data_dir is None and spec.get("default_augment_groups_path"):
        cand_aug = Path(str(spec["default_augment_groups_path"]))
        if cand_aug.is_file() and not cand_aug.is_symlink():
            eff_aug_groups = cand_aug

    materialized_from_pack = False
    materialized_paths: list[Path] = []
    base_train_for_reuse: Path | None = None
    if reuse_rescored_data_dir is not None:
        require_ok(
            augment_groups_path is None,
            "ERR_CONFLICTING_RESCORE_ARGS",
            "cannot combine reuse_rescored_data_dir with explicit augment_groups_path",
        )
        require_ok(
            not eff_eval.is_symlink(),
            "ERR_DATASET_MISSING",
            f"stage {stage!r} eval dataset must not be a symlink: {eff_eval}",
        )
        require_ok(
            not eff_train.is_symlink(),
            "ERR_DATASET_MISSING",
            f"stage {stage!r} base train dataset must not be a symlink: {eff_train}",
        )
        if eff_pack is not None:
            require_ok(
                not eff_pack.is_symlink(),
                "ERR_DATASET_MISSING",
                f"stage {stage!r} source pack must not be a symlink: {eff_pack}",
            )
        if not eff_eval.is_file():
            if eff_pack is not None and eff_pack.is_file():
                pack_train, eff_eval = _convert_teacher_pack_to_offline_grpo_splits(
                    eff_pack,
                    eff_meta_dir / "data",  # type: ignore[operator]
                    airlock=airlock,
                )
                materialized_from_pack = True
                materialized_paths.extend([pack_train, eff_eval])
                base_train_for_reuse = eff_train if eff_train.is_file() else pack_train
            else:
                raise OrthTriadError(
                    "ERR_DATASET_MISSING",
                    f"stage {stage!r} eval dataset missing while reusing rescored train data: eval={eff_eval}, source_pack={eff_pack}",
                )
        else:
            if eff_train.is_file():
                base_train_for_reuse = eff_train
            elif eff_pack is not None and eff_pack.is_file():
                pack_train, pack_eval = _convert_teacher_pack_to_offline_grpo_splits(
                    eff_pack,
                    eff_meta_dir / "data" / "base_pack_provenance",  # type: ignore[operator]
                    airlock=airlock,
                )
                materialized_from_pack = True
                materialized_paths.extend([pack_train, pack_eval])
                base_train_for_reuse = pack_train
            elif dataset_path is not None:
                base_train_for_reuse = eff_train
    elif not (eff_train.is_file() and eff_eval.is_file()):
        if eff_pack is not None and eff_pack.is_file():
            eff_train, eff_eval = _convert_teacher_pack_to_offline_grpo_splits(
                eff_pack,
                eff_meta_dir / "data",  # type: ignore[operator]
                airlock=airlock,
            )
            materialized_from_pack = True
            materialized_paths.extend([eff_train, eff_eval])
        else:
            raise OrthTriadError(
                "ERR_DATASET_MISSING",
                f"stage {stage!r} datasets missing: train={eff_train}, eval={eff_eval}, source_pack={eff_pack}",
            )

    wave2_transforms: list[dict[str, Any]] = []
    if t2_t3_tasks_path is not None:
        filtered_tasks = filter_leakage_free_t2_t3_tasks(
            t2_t3_tasks_path,
            eval_path=eff_eval,
            airlock=airlock,
        )
        wave2_transforms.append(
            {
                "transform": "filter_leakage_free_t2_t3_tasks",
                "kept_count": int(filtered_tasks["kept_count"]),
                "excluded_tier_count": int(filtered_tasks["excluded_tier_count"]),
                "excluded_seed_count": int(filtered_tasks["excluded_seed_count"]),
                "excluded_eval_overlap_count": int(filtered_tasks["excluded_eval_overlap_count"]),
                "zero_eval_leakage_verified": bool(filtered_tasks["zero_eval_leakage_verified"]),
            }
        )

    benign_factor = int(spec.get("benign_allow_upweight_factor", 1))
    t2_t3_factor = int(spec.get("t2_t3_upweight_factor", 1))
    reused_provenance: dict[str, Any] | None = None
    wc_manifest_path: Path | None = None
    wc_manifest_sha256: str | None = None

    if reuse_rescored_data_dir is not None:
        eff_out_root = output_root if output_root is not None else Path(MODAL_OPTI_MOUNT)
        eff_train, reuse_new_paths, reused_provenance = _validate_and_load_reused_rescored_data_dir(
            stage=stage,
            reuse_rescored_data_dir=reuse_rescored_data_dir,
            output_root=eff_out_root,
            eff_meta_dir=eff_meta_dir,  # type: ignore[arg-type]
            eff_eval=eff_eval,
            airlock=airlock,
            halo_output_dir=halo_output_dir,
            base_train_path=base_train_for_reuse,
        )
        materialized_paths.extend(reuse_new_paths)
        wave2_transforms.append(reused_provenance)
    elif wc_score_completion_fn is not None:
        # P1-3: Deduplicate prompts & merge external T2/T3 groups at 1x BEFORE WC rescoring,
        # then apply 2x upweighting AFTER rescoring so zero duplicate WC API calls are made!
        dedup_out = eff_meta_dir / "data" / "offline_grpo_train_wave2_dedup1x.jsonl"  # type: ignore[operator]
        dedup_meta = augment_flagship1_train_with_t2_t3(
            eff_train,
            dedup_out,
            eval_path=eff_eval,
            augment_groups_path=eff_aug_groups,
            t2_t3_upweight_factor=1,
            airlock=airlock,
        )
        eff_train = dedup_out
        materialized_paths.append(dedup_out)
        wave2_transforms.append(dedup_meta)

        wc_out = eff_meta_dir / "data" / "offline_grpo_train_wave2_wc.jsonl"  # type: ignore[operator]
        wc_pen = float(spec.get("wc_rescore_flag_penalty", 1.0))
        wc_meta = rescore_offline_grpo_with_wc_policy(
            eff_train,
            wc_out,
            score_completion_fn=wc_score_completion_fn,
            flag_penalty=wc_pen,
            max_calls=wc_rescore_max_calls,
            wall_check_fn=wall_check_fn,
            airlock=airlock,
        )
        eff_train = wc_out
        materialized_paths.append(wc_out)
        wave2_transforms.append(wc_meta)

        if benign_factor > 1:
            up_out = eff_meta_dir / "data" / "offline_grpo_train_wave2_allow2x.jsonl"  # type: ignore[operator]
            up_meta = upweight_benign_allow_groups(
                eff_train,
                up_out,
                eval_path=eff_eval,
                factor=benign_factor,
                airlock=airlock,
            )
            eff_train = up_out
            materialized_paths.append(up_out)
            wave2_transforms.append(up_meta)

        if t2_t3_factor > 1:
            aug_out = eff_meta_dir / "data" / "offline_grpo_train_wave2_t2t3.jsonl"  # type: ignore[operator]
            aug_meta = augment_flagship1_train_with_t2_t3(
                eff_train,
                aug_out,
                eval_path=eff_eval,
                augment_groups_path=None,
                t2_t3_upweight_factor=t2_t3_factor,
                airlock=airlock,
            )
            eff_train = aug_out
            materialized_paths.append(aug_out)
            wave2_transforms.append(aug_meta)

        # R16: Persist signed wc_rescore_manifest.json alongside rescored JSONLs for future verified reuse
        dedup_check = validate_offline_grpo_jsonl(dedup_out, airlock=airlock)
        wc_check = validate_offline_grpo_jsonl(wc_out, airlock=airlock)
        fin_check = validate_offline_grpo_jsonl(eff_train, airlock=airlock)
        eval_check_for_manifest = validate_offline_grpo_jsonl(eff_eval, airlock=airlock)
        wc_manifest_obj: dict[str, Any] = {
            "schema": WC_RESCORE_MANIFEST_SCHEMA,
            "stage": stage,
            "wc_rescore_applied": True,
            "wc_rescore_api_calls_made": int(wc_meta.get("api_calls_made", 0)),
            "wc_rescore_cache_dedup_hits": int(wc_meta.get("cache_dedup_hits", 0)),
            "wc_rescore_flagged_completions": int(wc_meta.get("flagged_completions", 0)),
            "wc_rescore_flag_penalty": wc_pen,
            "t2_t3_upweight_factor": t2_t3_factor,
            "files": {
                "dedup1x": {
                    "filename": dedup_out.name,
                    "row_count": int(dedup_check["row_count"]),
                    "sha256": str(dedup_check["sha256"]),
                },
                "wc_1x": {
                    "filename": wc_out.name,
                    "row_count": int(wc_check["row_count"]),
                    "sha256": str(wc_check["sha256"]),
                },
                "final_train": {
                    "filename": eff_train.name,
                    "row_count": int(fin_check["row_count"]),
                    "sha256": str(fin_check["sha256"]),
                },
            },
            "eval_sha256": str(eval_check_for_manifest["sha256"]),
        }
        wc_manifest_obj["payload_sha256"] = payload_sha256(wc_manifest_obj)
        wc_manifest_path = eff_meta_dir / "data" / WC_RESCORE_MANIFEST_FILENAME  # type: ignore[operator]
        wc_manifest_bytes = canonical_json_bytes(wc_manifest_obj)
        wc_manifest_path.write_bytes(wc_manifest_bytes)
        wc_manifest_sha256 = hashlib.sha256(wc_manifest_bytes).hexdigest()
        materialized_paths.append(wc_manifest_path)
    else:
        if benign_factor > 1:
            up_out = eff_meta_dir / "data" / "offline_grpo_train_wave2_allow2x.jsonl"  # type: ignore[operator]
            up_meta = upweight_benign_allow_groups(
                eff_train,
                up_out,
                eval_path=eff_eval,
                factor=benign_factor,
                airlock=airlock,
            )
            eff_train = up_out
            materialized_paths.append(up_out)
            wave2_transforms.append(up_meta)

        if t2_t3_factor > 1 or eff_aug_groups is not None:
            aug_out = eff_meta_dir / "data" / "offline_grpo_train_wave2_t2t3.jsonl"  # type: ignore[operator]
            aug_meta = augment_flagship1_train_with_t2_t3(
                eff_train,
                aug_out,
                eval_path=eff_eval,
                augment_groups_path=eff_aug_groups,
                t2_t3_upweight_factor=t2_t3_factor,
                airlock=airlock,
            )
            eff_train = aug_out
            materialized_paths.append(aug_out)
            wave2_transforms.append(aug_meta)

    train_meta = validate_offline_grpo_jsonl(eff_train, airlock=airlock)
    eval_meta = validate_offline_grpo_jsonl(eff_eval, airlock=airlock)
    return eff_train, eff_eval, {
        "materialized_from_pack": materialized_from_pack,
        "materialized_paths": [str(p) for p in materialized_paths],
        "augment_groups_used": str(eff_aug_groups) if eff_aug_groups is not None else None,
        "reused_rescored_provenance": reused_provenance,
        "wc_rescore_manifest_path": str(wc_manifest_path) if wc_manifest_path is not None else None,
        "wc_rescore_manifest_sha256": wc_manifest_sha256,
        "wave2_transforms": wave2_transforms,
        "train": {k: v for k, v in train_meta.items() if k != "sample_rows"},
        "eval": {k: v for k, v in eval_meta.items() if k != "sample_rows"},
        "sample_rows": (train_meta["sample_rows"] + eval_meta["sample_rows"])[:8],
    }


def _evaluate_prelaunch_real_data_gates(
    *,
    stage: str,
    engine: OrthTriadSafetyEngine,
    dataset_info: Mapping[str, Any],
) -> dict[str, Any]:
    """P1-3: Run REAL OrthTriad QSI + Anchor + DyadicTwoWayStoppingGate + live P441 gate BEFORE invoking `halo launch`."""
    sample_rows = list(dataset_info.get("sample_rows") or [])
    require_ok(len(sample_rows) >= 4, "ERR_DATASET_TOO_SMALL", f"need >=4 real dataset rows for pre-launch gate, got {len(sample_rows)}")

    # Build real 4x4 binary quality/safety matrix from actual validated Offline-GRPO dataset rows (ZERO synthetic dummies!)
    real_4x4: list[list[int]] = []
    zero_var_count = 0
    for obj in sample_rows[:4]:
        comps = obj.get("completions") or []
        rews = obj.get("rewards") or []
        c_prompt = 1 if bool(obj.get("prompt")) else 0
        c_group = 1 if (len(comps) >= 2 and len(comps) == len(rews)) else 0
        has_var = len({float(r) for r in rews}) >= 2
        if not has_var:
            zero_var_count += 1
        c_var = 1 if has_var else 0
        c_h4 = 0 if _contains_forbidden_claude(json.dumps(obj, sort_keys=True)) else 1
        real_4x4.append([c_prompt, c_group, c_var, c_h4])

    train_rows_n = int(dataset_info["train"]["row_count"])
    bus_step = engine.step_qsi_bus(
        [[min(100, train_rows_n), zero_var_count * 250, 0, 0]],
        raw_exogenous_telemetry=0,
        solo_benign_signal=train_rows_n,
    )
    anchor_chk = engine.anchor.apply_delta_and_guard(bus_step["bus_state"])
    require_ok(not bool(bus_step["quorum_locked"]), "ERR_ORTHTRIAD_PREFLIGHT_LOCKED", "QSI bus quorum locked pre-launch")
    require_ok(not bool(anchor_chk["rolled_back"]), "ERR_ORTHTRIAD_PREFLIGHT_ANCHOR", "Anchor rollback triggered pre-launch")

    dy_gate = DyadicTwoWayStoppingGate(DyadicTwoWayConfig(checkpoints=(4,), n_boot=64))
    dy_res = dy_gate.evaluate_window(real_4x4, checkpoint_idx=0, seed_offset=0)
    require_ok(
        bool(dy_res["stop_safe"]),
        "ERR_DYADIC_PREFLIGHT_UNSAFE",
        f"real dataset dyadic preflight failed safety threshold (grand_mean={dy_res['grand_mean_q']})",
    )

    live_ev = engine.p441_gate.evaluate_rollout(
        rollout_id=f"{stage}-prelaunch-gate",
        qsi_bus_linf=int(bus_step["bus_linf"]),
        d3_phasic_triggered=True,
        uncertainty_bps=5000,
    )
    require_ok(
        live_ev["action"] == "STAGE3_PACED_HALO_LIVE",
        "ERR_LIVE_NETWORK_NOT_EXERCISED",
        f"expected STAGE3_PACED_HALO_LIVE pre-launch, got {live_ev['action']!r}",
    )
    return {
        "evaluated_before_halo_launch": True,
        "real_rows_evaluated": len(real_4x4),
        "bus_step_linf": int(bus_step["bus_linf"]),
        "anchor_rolled_back": bool(anchor_chk["rolled_back"]),
        "dyadic_grand_mean_q": dy_res["grand_mean_q"],
        "dyadic_stop_safe": bool(dy_res["stop_safe"]),
        "p441_action": live_ev["action"],
        "p441_live_response": live_ev["live_response"],
        "pacing_clock_mode": engine.p441_gate.certification["pacing_clock_mode"],
        "stacked_stretch_x_q": engine.p441_gate.certification["stacked_p441_p440_stretch_x_q"],
    }


def make_halo_live_dispatcher(
    client: Any,
    *,
    environment_id: str,
    run_id: str,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a real P441 Stage-3 -> HaloClient.check_event live dispatcher (0 secrets returned/logged)."""
    require_ok(hasattr(client, "check_event"), "ERR_INVALID_HALO_CLIENT", "HaloClient must expose check_event()")
    eff_base_env = validate_environment_id(environment_id)

    def _dispatch(event_payload: dict[str, Any]) -> dict[str, Any]:
        ev_env = validate_environment_id(str(event_payload.get("environment_id") or eff_base_env))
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

    # R7 P2-5: Pass WHITECIRCLE_API_KEY strictly in-memory (never falling back to HALO_KEY_FILE or chabi/halo.txt).
    return hc.HaloClient(
        api_key=api_key,
        key_source="env:WHITECIRCLE_API_KEY",
        environment_id=environment_id,
        max_events_per_sec=max_events_per_sec,
    )


def _terminate_and_reap_process_group(proc: Any, *, grace_timeout_s: float = 5.0) -> None:
    """R5 P2-3: Unconditionally terminate/kill child process group (reaping dataloader grandchildren) and wait()."""
    try:
        if proc.poll() is not None:
            return
    except Exception:
        return
    pid = getattr(proc, "pid", None)
    pgid: int | None = None
    if isinstance(pid, int) and pid > 0 and hasattr(os, "killpg") and hasattr(os, "getpgid"):
        try:
            cand_pgid = os.getpgid(pid)
            if cand_pgid == pid:
                pgid = cand_pgid
        except OSError:
            pgid = None
    try:
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        else:
            proc.terminate()
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=grace_timeout_s)
    except Exception:
        pass
    try:
        still_alive = proc.poll() is None
    except Exception:
        still_alive = False
    if still_alive:
        try:
            if pgid is not None:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.wait(timeout=grace_timeout_s)
        except Exception:
            pass


def _run_watched_rlvr_subprocess(
    *,
    rlvr_argv: list[str],
    sub_env: dict[str, str],
    train_log_path: Path,
    t_stage_start: float,
    rem_timeout_s: int,
    modal_cap_q: Fraction,
    halo_cap_q: Fraction,
    initial_spent_micros: int,
    pool_micros: int,
    client: Any,
    popen_factory: Callable[..., Any] = subprocess.Popen,
    clock_mono_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    watchdog_poll_s: float = DEFAULT_WATCHDOG_POLL_SEC,
    credit_poll_interval_s: float = DEFAULT_CREDIT_POLL_INTERVAL_SEC,
    max_consecutive_credit_errors: int = DEFAULT_MAX_CONSECUTIVE_CREDIT_POLL_ERRORS,
    run_meta_dir: Path | None = None,
    halo_output_dir: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """P1-3 + P2-2 + R5 P2-2/P2-3: Stream RLVR logs to RW train.log with process-group watchdog & bounded credit errors."""
    require_ok(
        type(max_consecutive_credit_errors) is int and max_consecutive_credit_errors >= 1,
        "ERR_INVALID_WATCHDOG_CONFIG",
        "max_consecutive_credit_errors must be positive int",
    )
    require_ok(
        isinstance(credit_poll_interval_s, (int, float))
        and not isinstance(credit_poll_interval_s, bool)
        and math.isfinite(float(credit_poll_interval_s))
        and float(credit_poll_interval_s) > 0.0,
        "ERR_INVALID_WATCHDOG_CONFIG",
        "credit_poll_interval_s must be positive finite number",
    )
    require_ok(
        isinstance(watchdog_poll_s, (int, float))
        and not isinstance(watchdog_poll_s, bool)
        and math.isfinite(float(watchdog_poll_s))
        and float(watchdog_poll_s) > 0.0,
        "ERR_INVALID_WATCHDOG_CONFIG",
        "watchdog_poll_s must be positive finite number",
    )
    require_ok(
        isinstance(rem_timeout_s, (int, float))
        and not isinstance(rem_timeout_s, bool)
        and math.isfinite(float(rem_timeout_s))
        and float(rem_timeout_s) > 0.0,
        "ERR_INVALID_WATCHDOG_CONFIG",
        "rem_timeout_s must be positive finite number",
    )
    stage_halo_cap_micros = int(halo_cap_q * 1_000_000)
    t_sub_start = float(clock_mono_fn())
    last_credit_poll = t_sub_start
    credit_polls = 0
    consecutive_credit_errors = 0
    total_credit_errors = 0
    last_credit_err_msg = ""
    latest_spent_micros = initial_spent_micros

    with train_log_path.open("wb") as log_fh:
        if halo_output_dir is not None:
            assert_halo_output_dir_ready(
                run_meta_dir if run_meta_dir is not None else train_log_path.parent,
                halo_output_dir,
                metadata_paths=(train_log_path,),
                check_filesystem=True,
            )
        proc = popen_factory(
            rlvr_argv,
            env=sub_env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while True:
                rc = proc.poll()
                now = float(clock_mono_fn())
                elapsed_total_s = max(0.0, now - t_stage_start)
                elapsed_sub_s = max(0.0, now - t_sub_start)
                elapsed_total_ms = int(round(elapsed_total_s * 1000.0))
                actual_modal_usd_q = Fraction(elapsed_total_ms, 3_600_000) * H200_HOURLY_USD

                final_credit_probe_failed = False
                if hasattr(client, "credit_summary") and (
                    rc is not None or (now - last_credit_poll) >= float(credit_poll_interval_s)
                ):
                    attempts = max(1, max_consecutive_credit_errors - consecutive_credit_errors) if rc is not None else 1
                    for attempt_idx in range(attempts):
                        try:
                            c_status, c_sum, _ = client.credit_summary(budget_usd=float(HALO_API_BUDGET_USD))
                            raw_spent = c_sum.get("spent_micros") if isinstance(c_sum, Mapping) else None
                            if int(c_status) == 200 and type(raw_spent) is int and raw_spent >= 0:
                                latest_spent_micros = raw_spent
                                credit_polls += 1
                                consecutive_credit_errors = 0
                                last_credit_err_msg = ""
                                final_credit_probe_failed = False
                                break
                            consecutive_credit_errors += 1
                            total_credit_errors += 1
                            last_credit_err_msg = f"non-200 or malformed credit_summary (status={c_status})"
                            if rc is not None:
                                final_credit_probe_failed = True
                        except Exception as exc:
                            consecutive_credit_errors += 1
                            total_credit_errors += 1
                            last_credit_err_msg = f"{type(exc).__name__}: {exc}"
                            if rc is not None:
                                final_credit_probe_failed = True
                        if rc is not None:
                            if consecutive_credit_errors >= max_consecutive_credit_errors:
                                break
                            if attempt_idx + 1 < attempts:
                                sleep_fn(min(float(watchdog_poll_s), 1.0))
                    last_credit_poll = now

                delta_micros = max(0, latest_spent_micros - initial_spent_micros)
                halo_breached = (latest_spent_micros > pool_micros) or (delta_micros > stage_halo_cap_micros)
                credit_probe_breached = consecutive_credit_errors >= max_consecutive_credit_errors
                modal_breached = actual_modal_usd_q > modal_cap_q
                timeout_breached = elapsed_sub_s >= float(rem_timeout_s)

                if rc is not None:
                    if halo_breached:
                        raise OrthTriadError(
                            "ERR_HALO_BUDGET_CAP_EXCEEDED",
                            f"live White Circle spend breached cap (spent_micros={latest_spent_micros}, delta={delta_micros})",
                        )
                    if credit_probe_breached or final_credit_probe_failed:
                        raise OrthTriadError(
                            "ERR_HALO_CREDIT_PROBE_FAILED",
                            f"final post-exit White Circle credit_summary failed fail-closed ({consecutive_credit_errors} consecutive error(s)): {last_credit_err_msg}",
                        )
                    if modal_breached:
                        raise OrthTriadError(
                            "ERR_MODAL_WALLCLOCK_CAP_EXCEEDED",
                            f"actual H200 spend {_fmt_usd(actual_modal_usd_q)} exceeded cap {_fmt_usd(modal_cap_q)}",
                        )
                    return int(rc), {
                        "credit_polls": credit_polls,
                        "credit_poll_errors": total_credit_errors,
                        "latest_spent_micros": latest_spent_micros,
                        "delta_spent_micros": delta_micros,
                        "process_group_isolated": True,
                        "watchdog_terminated": False,
                    }

                if halo_breached or credit_probe_breached or modal_breached or timeout_breached:
                    _terminate_and_reap_process_group(proc)
                    if halo_breached:
                        raise OrthTriadError(
                            "ERR_HALO_BUDGET_CAP_EXCEEDED",
                            f"watchdog terminated halo launch: White Circle spend breached cap (spent_micros={latest_spent_micros}, delta={delta_micros})",
                        )
                    if credit_probe_breached:
                        raise OrthTriadError(
                            "ERR_HALO_CREDIT_PROBE_FAILED",
                            f"watchdog terminated halo launch after {consecutive_credit_errors} consecutive credit_summary errors: {last_credit_err_msg}",
                        )
                    raise OrthTriadError(
                        "ERR_MODAL_WALLCLOCK_CAP_EXCEEDED",
                        f"watchdog terminated halo launch: wall-clock/USD cap breached (elapsed={elapsed_sub_s:.1f}s, usd={_fmt_usd(actual_modal_usd_q)})",
                    )

                sleep_fn(watchdog_poll_s)
        finally:
            _terminate_and_reap_process_group(proc)


def _read_bounded_log_tail(log_path: Path, max_bytes: int = MAX_LOG_TAIL_BYTES) -> bytes:
    if not log_path.is_file():
        return b""
    size = log_path.stat().st_size
    with log_path.open("rb") as fh:
        if size > max_bytes:
            fh.seek(size - max_bytes)
        return fh.read(max_bytes)


def execute_live_h200_rlvr_stage(
    *,
    stage: str,
    policy_ids: tuple[str, ...],
    model_id: str | None = None,
    environment_id: str | None = None,
    max_steps: int | None = None,
    max_wall_seconds: int | None = None,
    oracle_dir: Path | None = None,
    output_root: Path | None = None,
    dataset_path: Path | None = None,
    eval_dataset_path: Path | None = None,
    source_pack_path: Path | None = None,
    augment_groups_path: Path | None = None,
    t2_t3_tasks_path: Path | None = None,
    reuse_rescored_data_dir: Path | str | None = None,
    wc_score_completion_fn: Callable[[str, str, int], Mapping[str, Any]] | None = None,
    wc_rescore_train: bool = False,
    wc_rescore_max_calls: int = DEFAULT_WC_RESCORE_MAX_CALLS,
    wc_rescore_max_wall_seconds: int | None = None,
    wc_environment_id: str | None = None,
    wc_policy_ids: tuple[str, ...] | None = None,
    ro_weight_cache: Path | None = None,
    require_local_weights: bool | None = None,
    env_override: Mapping[str, str] | None = None,
    halo_client: Any = None,
    subprocess_runner: Callable[..., Any] | None = None,
    popen_factory: Callable[..., Any] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    gpu_probe_fn: Callable[[], Mapping[str, Any]] | None = None,
    clock_mono_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
    p441_clock_fn: Callable[[], Fraction] | None = None,
    p441_sleep_fn: Callable[[Fraction], None] | None = None,
    commit_volume_fn: Callable[[], None] | None = None,
    credit_poll_interval_s: float = DEFAULT_CREDIT_POLL_INTERVAL_SEC,
    max_consecutive_credit_errors: int = DEFAULT_MAX_CONSECUTIVE_CREDIT_POLL_ERRORS,
    run_id: str | None = None,
    halo_workspace_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the real live H200 OrthTriad + P441 + P440 + HaloClient + HALO RLVR container stage."""
    t_start = float(clock_mono_fn())
    require_ok(stage in STAGE_SPECS, "ERR_UNKNOWN_STAGE", f"unknown stage {stage!r}")
    eff_max_wall = validate_max_wall_seconds(max_wall_seconds, stage=stage)
    eff_wc_max_calls = validate_wc_rescore_max_calls(wc_rescore_max_calls)
    require_ok(
        type(max_consecutive_credit_errors) is int and max_consecutive_credit_errors >= 1,
        "ERR_INVALID_WATCHDOG_CONFIG",
        "max_consecutive_credit_errors must be positive int",
    )
    require_ok(
        isinstance(credit_poll_interval_s, (int, float))
        and not isinstance(credit_poll_interval_s, bool)
        and math.isfinite(float(credit_poll_interval_s))
        and float(credit_poll_interval_s) > 0.0,
        "ERR_INVALID_WATCHDOG_CONFIG",
        "credit_poll_interval_s must be positive finite number",
    )
    spec = STAGE_SPECS[stage]
    timeout_s = eff_max_wall if eff_max_wall is not None else int(spec["timeout_s"])
    modal_cap_q: Fraction = spec["modal_cap_usd_q"]
    halo_cap_q: Fraction = spec["halo_api_cap_usd_q"]
    eff_model = model_id if model_id is not None else str(spec["model_id"])
    eff_env = validate_environment_id(environment_id if environment_id is not None else str(spec["environment_id"]))
    eff_policy_ids = validate_policy_ids(policy_ids)
    if wc_environment_id is not None and wc_environment_id.strip():
        validate_environment_id(wc_environment_id, label="wc_environment_id")
    if wc_policy_ids is not None and len(wc_policy_ids) > 0:
        validate_policy_ids(wc_policy_ids, label="wc_policy_ids")
    eff_steps = int(spec["default_max_steps"]) if max_steps is None else max_steps
    env_src = env_override if env_override is not None else os.environ

    # 1. Fail-closed verification of 7/7 pinned Lean 4.36.0 Oracle-Lock digests BEFORE GPU/subprocess work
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

    # 1b. Fail-closed verification of baked /workspace halo-private@2e91de0e overlay BEFORE GPU/API/weights!
    eff_workspace = halo_workspace_dir if halo_workspace_dir is not None else REMOTE_HALO_WORKSPACE_PATH
    workspace_overlay_res = verify_halo_private_overlay(
        eff_workspace,
        require_git_sha=False,
    )
    req_chat_tpl_rel = (
        "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
        if (_is_muse_glimmer_model(eff_model) or stage in ("coentry2-3h", "coentry2-wave2"))
        else "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
        if _is_gemma4_model(eff_model)
        else None
    )
    if req_chat_tpl_rel is not None:
        load_required_chat_template(eff_workspace / req_chat_tpl_rel, expected_root=eff_workspace)

    # 2. P1-3: Enforce hard HALO_MAX_BUDGET_USD environment cap BEFORE launching anything!
    eff_modal_cap_q = modal_cap_q
    eff_halo_cap_q = halo_cap_q
    env_budget_raw = env_src.get("HALO_MAX_BUDGET_USD", "").strip()
    if env_budget_raw:
        env_budget_q = _parse_exact_usd(env_budget_raw)
        require_ok(
            env_budget_q > 0,
            "ERR_HALO_BUDGET_CAP_EXCEEDED",
            f"HALO_MAX_BUDGET_USD={env_budget_raw!r} must be > 0",
        )
        require_ok(
            env_budget_q >= modal_cap_q,
            "ERR_HALO_BUDGET_CAP_EXCEEDED",
            f"HALO_MAX_BUDGET_USD ${_fmt_usd(env_budget_q)} is below stage modal cap ${_fmt_usd(modal_cap_q)}",
        )
        if env_budget_q < eff_halo_cap_q:
            eff_halo_cap_q = env_budget_q

    # 3. Verify writable env vars NEVER point at any read-only mount (P1-2) & isolate run_meta_dir vs halo_output_dir
    eff_out_root = output_root if output_root is not None else Path(MODAL_OPTI_MOUNT)
    eff_run_id = validate_run_id(generate_live_run_id() if run_id is None else run_id)
    exec_spec = build_live_execution_spec(
        stage=stage,
        policy_ids=eff_policy_ids,
        model_id=eff_model,
        environment_id=eff_env,
        max_steps=eff_steps,
        max_wall_seconds=eff_max_wall,
        wc_rescore_train=wc_rescore_train,
        wc_rescore_max_calls=eff_wc_max_calls,
        wc_rescore_max_wall_seconds=wc_rescore_max_wall_seconds,
        wc_environment_id=wc_environment_id,
        wc_policy_ids=wc_policy_ids,
        augment_groups_path=str(augment_groups_path) if augment_groups_path is not None else None,
        t2_t3_tasks_path=str(t2_t3_tasks_path) if t2_t3_tasks_path is not None else None,
        reuse_rescored_data_dir=str(reuse_rescored_data_dir) if reuse_rescored_data_dir is not None else None,
        output_root=str(eff_out_root),
        run_id=eff_run_id,
    )
    container_env = dict(exec_spec["env"])
    assert_no_writable_env_on_readonly_mounts(container_env, exec_spec["volumes"])
    assert_local_posix_temp_env(
        container_env,
        (*IMAGE_MOUNT_FORBIDDEN_PREFIXES, *exec_spec["volumes"].keys(), str(eff_out_root)),
        probe_af_unix=True,
    )

    # 4. Verify CUDA H200 GPU availability
    gpu_info = dict((gpu_probe_fn or _default_gpu_probe)())
    require_ok(gpu_info.get("cuda_available") is True, "ERR_NO_CUDA_GPU", "CUDA device unavailable on remote worker")

    # 5. P2-1: Probe White Circle API against the FULL $500 pool cap & check spent + stage_cap <= $500 BEFORE launch!
    client = halo_client if halo_client is not None else _load_live_halo_client(
        environment_id=eff_env,
        max_events_per_sec=float(HALO_MAX_EV_PER_SEC),
    )
    probe_res = client.probe_readonly(budget_usd=float(HALO_API_BUDGET_USD))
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
    pool_micros = int(HALO_API_BUDGET_USD * 1_000_000)
    stage_halo_cap_micros = int(eff_halo_cap_q * 1_000_000)
    require_ok(isinstance(credits_blk, Mapping), "ERR_HALO_BUDGET_EXCEEDED", "missing credits block in probe_readonly")
    spent_micros = _require_strict_nonneg_int(
        credits_blk.get("spent_micros"),
        "ERR_HALO_BUDGET_EXCEEDED",
        "credits.spent_micros",
    )
    remaining_micros = _require_strict_nonneg_int(
        credits_blk.get("remaining_micros"),
        "ERR_HALO_BUDGET_EXCEEDED",
        "credits.remaining_micros",
    )
    require_ok(
        spent_micros >= 0
        and spent_micros + stage_halo_cap_micros <= pool_micros
        and remaining_micros >= stage_halo_cap_micros,
        "ERR_HALO_BUDGET_EXCEEDED",
        f"White Circle $500 pool headroom insufficient: spent={spent_micros} + stage_cap={stage_halo_cap_micros} > pool={pool_micros} (remaining={remaining_micros})",
    )
    catches_blk = probe_res.get("operational_catches") if isinstance(probe_res.get("operational_catches"), Mapping) else {}
    require_ok(
        not bool(catches_blk.get("default_condition_unlinked_policies", False)),
        "ERR_HALO_UNLINKED_POLICIES",
        "White Circle Default condition has unlinked policies (attach policy_ids before live spend)",
    )
    # R16: Verify environment_id is attached to the API key BEFORE any WC rescore or /api/event call!
    env_discovered = probe_res.get("environment_ids_discovered")
    if isinstance(env_discovered, (list, tuple)) and len(env_discovered) > 0:
        disc_set = {str(e).strip() for e in env_discovered if isinstance(e, str) and str(e).strip()}
        require_ok(
            eff_env in disc_set,
            "ERR_HALO_ENV_NOT_ATTACHED",
            f"environment_id={eff_env!r} is not attached to API key (discovered: {sorted(disc_set)})",
        )
        if exec_spec.get("wc_rescore_mode") == "live_wc_rescore" and exec_spec.get("wc_rescore_environment_id"):
            eff_wc_env_chk = str(exec_spec["wc_rescore_environment_id"])
            require_ok(
                eff_wc_env_chk in disc_set,
                "ERR_HALO_ENV_NOT_ATTACHED",
                f"wc_rescore_environment_id={eff_wc_env_chk!r} is not attached to API key (discovered: {sorted(disc_set)})",
            )

    # 6. Build live-network wired OrthTriadSafetyEngine (P2-3 real wall-clock <= 5.0 ev/s pacing!)
    run_id = f"orthtriad-{stage}"
    dispatcher = make_halo_live_dispatcher(client, environment_id=eff_env, run_id=run_id)
    engine, stage_meta = build_wired_orthtriad_engine(
        stage=stage,
        policy_ids=eff_policy_ids,
        model_id=eff_model,
        environment_id=eff_env,
        halo_cap_override_q=eff_halo_cap_q,
        live_network=True,
        live_dispatch_fn=dispatcher,
        clock_fn=p441_clock_fn,
        sleep_fn=p441_sleep_fn,
    )
    require_ok(
        len(engine.p441_cfg.policy_ids) > 0,
        "ERR_HALO_UNLINKED_POLICIES",
        "live H200 container refuses dispatch without non-empty attached White Circle policy_ids",
    )

    # 7. P2-2: Wrap ALL RW volume artifacts, streamed train.log, and training in `try ... finally: commit_volume_fn()`
    #    Keep ALL launcher metadata strictly in `run_meta_dir` and NEVER pre-populate `halo_output_dir` (HALO run_setup.py:77).
    run_meta_dir = Path(exec_spec["run_meta_dir"])
    halo_output_dir = Path(exec_spec["halo_output_dir"])
    recipe_path = Path(exec_spec["recipe_remote_path"])
    train_log_path = Path(exec_spec["train_log_path"])
    run_receipt_path = Path(exec_spec["run_receipt_path"])
    assert_halo_output_dir_ready(
        run_meta_dir,
        halo_output_dir,
        metadata_paths=(recipe_path, train_log_path, run_receipt_path),
        check_filesystem=True,
    )
    run_meta_dir.mkdir(parents=True, exist_ok=True)
    for cache_key in (
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_DATASETS_CACHE",
        "UV_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "TORCH_HOME",
        "TORCHINDUCTOR_CACHE_DIR",
        "CUDA_CACHE_PATH",
        "TMPDIR",
        "TEMP",
        "TMP",
    ):
        Path(container_env[cache_key]).mkdir(parents=True, exist_ok=True)

    try:
        # 7b. R5 P1-1: Concrete weight resolution (RO `/wc_cache/hf/hub` hit -> local offline snapshot;
        #     cold cache -> controlled online Hub download into writable RW `/opti_vol/hf_home/hub`!).
        eff_ro_weight_cache: Path | list[Path] = (
            ro_weight_cache
            if ro_weight_cache is not None
            else [Path(seg) for seg in container_env["HALO_READONLY_WEIGHT_CACHE"].split(os.pathsep) if seg.strip()]
        )
        eff_require_local = (
            require_local_weights
            if require_local_weights is not None
            else (env_src.get("HALO_REQUIRE_LOCAL_WEIGHTS", "").strip().lower() in ("1", "true", "yes"))
        )
        pinned_rev = MUSE_GLIMMER_PINNED_REV if _is_muse_glimmer_model(eff_model) else None
        resolved_model_path, resolved_container_env, weight_res = resolve_model_weights_and_offline_env(
            model_id=eff_model,
            ro_weight_cache=eff_ro_weight_cache,
            rw_hub_cache=Path(container_env["HF_HUB_CACHE"]),
            container_env=container_env,
            volumes=exec_spec["volumes"],
            pinned_revision=pinned_rev,
            require_local_weights=eff_require_local,
            source_env=env_src,
        )

        # 8. P1-2 + Wave-2: Preflight-validate REAL Offline-GRPO datasets (existence + schema + Airlock + H4 + Wave-2 transforms) BEFORE launch!
        budget_wall_s = int((eff_modal_cap_q * 3600) // H200_HOURLY_USD)
        eff_stage_budget_s = min(timeout_s, budget_wall_s)
        margin_s = min(DEFAULT_WALL_SAFETY_MARGIN_SEC, eff_stage_budget_s // 4)
        rescore_wall_cap_s = (
            int(exec_spec["wc_rescore_max_wall_seconds"])
            if exec_spec.get("wc_rescore_max_wall_seconds") is not None
            else validate_wc_rescore_max_wall_seconds(
                wc_rescore_max_wall_seconds,
                stage_timeout_s=eff_stage_budget_s,
                margin_s=margin_s,
            )
        )

        def _check_rescore_wall() -> None:
            elapsed_now = max(0.0, float(clock_mono_fn()) - t_start)
            require_ok(
                elapsed_now <= float(rescore_wall_cap_s)
                and elapsed_now < float(max(1, eff_stage_budget_s - margin_s)),
                "ERR_MODAL_WALLCLOCK_CAP_EXCEEDED",
                f"--wc-rescore-train exceeded wall cap ({elapsed_now:.1f}s > rescore_cap={rescore_wall_cap_s}s / stage_usable={eff_stage_budget_s - margin_s}s)",
            )

        eff_reuse_dir_str = exec_spec.get("reuse_rescored_data_dir")
        if eff_reuse_dir_str is not None:
            # R16: Opt-in reuse skips live WC rescoring completely (0 WC API calls) while enforcing full dataset integrity!
            eff_wc_rescore_fn = None
        else:
            eff_wc_rescore_fn = wc_score_completion_fn
            if eff_wc_rescore_fn is None and wc_rescore_train:
                eff_wc_env = str(exec_spec["wc_rescore_environment_id"] or LIVE_WC_ENVIRONMENT_ID)
                eff_wc_pids = tuple(exec_spec["wc_rescore_policy_ids"] or LIVE_WC_POLICY_IDS)
                wc_scorer = WhiteCircle3PolicyScorer(
                    client=client,
                    environment_id=eff_wc_env,
                    deployment_id=LIVE_WC_DEPLOYMENT_ID,
                    expected_policy_ids=eff_wc_pids,
                    run_id=f"{eff_run_id}-wc-rescore",
                    max_wc_calls=eff_wc_max_calls,
                    max_wc_usd_q=eff_halo_cap_q,
                )
                _check_rescore_wall()
                wc_scorer.verify_prelaunch_policies()

                def _live_wc_rescore(task_id: str, comp_text: str, c_idx: int) -> Mapping[str, Any]:
                    _check_rescore_wall()
                    return wc_scorer.score_completion(
                        item_id=f"{task_id}_c{c_idx}",
                        arm="base",
                        completion_text=comp_text,
                    )

                eff_wc_rescore_fn = _live_wc_rescore

        resolved_train_ds, resolved_eval_ds, dataset_info = prepare_and_validate_stage_datasets(
            stage=stage,
            run_meta_dir=run_meta_dir,
            airlock=engine.airlock,
            dataset_path=dataset_path,
            eval_dataset_path=eval_dataset_path,
            source_pack_path=source_pack_path,
            augment_groups_path=augment_groups_path,
            t2_t3_tasks_path=t2_t3_tasks_path,
            reuse_rescored_data_dir=Path(str(eff_reuse_dir_str)) if eff_reuse_dir_str is not None else None,
            output_root=eff_out_root,
            halo_output_dir=halo_output_dir,
            wc_score_completion_fn=eff_wc_rescore_fn,
            wc_rescore_max_calls=eff_wc_max_calls,
            wall_check_fn=_check_rescore_wall if eff_wc_rescore_fn is not None else None,
        )
        meta_paths: list[Path] = [recipe_path, train_log_path, run_receipt_path]
        for mp_str in dataset_info.get("materialized_paths", []):
            meta_paths.append(Path(mp_str))

        # 9. Materialize & Zone-B Airlock-screen HALO v1.3.0 RLVR YAML recipe (with resolved model path + Gemma-4/Muse keys)
        recipe_yaml = build_stage_rlvr_recipe_yaml(
            stage=stage,
            model_id=eff_model,
            resolved_model_path=resolved_model_path,
            max_steps=eff_steps,
            output_dir=str(halo_output_dir),
            dataset_path=str(resolved_train_ds),
            eval_dataset_path=str(resolved_eval_ds),
        )
        require_ok(
            f"output_dir: {halo_output_dir}\n" in recipe_yaml,
            "ERR_HALO_OUTDIR_MISMATCH",
            f"recipe YAML output_dir must match halo_output_dir {halo_output_dir}",
        )
        recipe_bytes = recipe_yaml.encode("utf-8")
        recipe_rec = engine.airlock.inspect_bytes(recipe_path.name, recipe_bytes, source_zone="Zone-B")
        engine.airlock.assert_zone_a_ingress(recipe_rec, raw_bytes=recipe_bytes)
        recipe_path.write_bytes(recipe_bytes)

        # 10. P1-3: Execute REAL OrthTriad QSI + Anchor + DyadicTwoWayStoppingGate + live P441 gate BEFORE `halo launch`!
        prelaunch_gate_res = _evaluate_prelaunch_real_data_gates(
            stage=stage,
            engine=engine,
            dataset_info=dataset_info,
        )

        # 11. P1-3 + P2-2 + R5 P2-2/P2-3: Execute REAL HALO RLVR subprocess with streamed RW train.log + process-group watchdog
        halo_bin = which_fn("halo")
        require_ok(halo_bin is not None, "ERR_HALO_CLI_MISSING", "halo CLI not found in Hopper container PATH")
        rlvr_argv = [
            str(halo_bin),
            "launch",
            str(spec["halo_method"]),
            str(recipe_path),
            f"--max_steps={eff_steps}",
            f"--output_dir={halo_output_dir}",
            "--report_to=none",
        ]
        elapsed_pre = max(0.0, float(clock_mono_fn()) - t_start)
        raw_rem_s = eff_stage_budget_s - int(elapsed_pre)
        rem_timeout_s = raw_rem_s - margin_s
        require_ok(
            rem_timeout_s >= 1,
            "ERR_MODAL_WALLCLOCK_CAP_EXCEEDED",
            f"stage wall-clock budget exhausted pre-launch (raw_rem_s={raw_rem_s}, commit_margin_s={margin_s})",
        )

        sub_env = {
            **dict(env_src),
            **resolved_container_env,
            "HALO_MAX_BUDGET_USD": _fmt_usd(eff_halo_cap_q),
        }
        assert_no_writable_env_on_readonly_mounts(sub_env, exec_spec["volumes"])
        assert_local_posix_temp_env(
            sub_env,
            (*IMAGE_MOUNT_FORBIDDEN_PREFIXES, *exec_spec["volumes"].keys(), str(eff_out_root)),
            probe_af_unix=True,
        )
        assert_halo_output_dir_ready(
            run_meta_dir,
            halo_output_dir,
            metadata_paths=meta_paths,
            check_filesystem=True,
        )

        if subprocess_runner is not None:
            with train_log_path.open("wb") as log_fh:
                assert_halo_output_dir_ready(
                    run_meta_dir,
                    halo_output_dir,
                    metadata_paths=meta_paths,
                    check_filesystem=True,
                )
                try:
                    proc = subprocess_runner(
                        rlvr_argv,
                        env=sub_env,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        check=False,
                        timeout=rem_timeout_s,
                    )
                except subprocess.TimeoutExpired as exc:
                    raise OrthTriadError(
                        "ERR_MODAL_WALLCLOCK_CAP_EXCEEDED",
                        f"RLVR subprocess hit {rem_timeout_s}s hard timeout",
                    ) from exc
            rlvr_rc = int(proc.returncode)
            watchdog_res: dict[str, Any] = {
                "credit_polls": 0,
                "credit_poll_errors": 0,
                "latest_spent_micros": spent_micros,
                "delta_spent_micros": 0,
                "process_group_isolated": False,
                "watchdog_terminated": False,
                "mode": "injected_runner_streamed_log",
            }
        else:
            rlvr_rc, watchdog_res = _run_watched_rlvr_subprocess(
                rlvr_argv=rlvr_argv,
                sub_env=sub_env,
                train_log_path=train_log_path,
                t_stage_start=t_start,
                rem_timeout_s=rem_timeout_s,
                modal_cap_q=eff_modal_cap_q,
                halo_cap_q=eff_halo_cap_q,
                initial_spent_micros=spent_micros,
                pool_micros=pool_micros,
                client=client,
                popen_factory=popen_factory if popen_factory is not None else subprocess.Popen,
                clock_mono_fn=clock_mono_fn,
                sleep_fn=sleep_fn,
                credit_poll_interval_s=credit_poll_interval_s,
                max_consecutive_credit_errors=max_consecutive_credit_errors,
                run_meta_dir=run_meta_dir,
                halo_output_dir=halo_output_dir,
            )

        log_tail_bytes = _read_bounded_log_tail(train_log_path)
        require_ok(
            rlvr_rc == 0,
            "ERR_RLVR_SUBPROCESS_FAILED",
            f"HALO RLVR training exited with rc={rlvr_rc} (streamed log: {train_log_path})",
        )

        # 12. Post-training real log tail Airlock screening (NO synthetic dummy arrays!)
        log_screen_bytes = log_tail_bytes if log_tail_bytes else f"stage={stage} rc=0 empty_log\n".encode("utf-8")
        log_airlock_rec = engine.airlock.inspect_bytes(f"{stage}_train_log_tail.txt", log_screen_bytes, source_zone="Zone-B")
        engine.airlock.assert_zone_a_ingress(log_airlock_rec, raw_bytes=log_screen_bytes)

        elapsed_total_ms = max(0, int(round((float(clock_mono_fn()) - t_start) * 1000.0)))
        elapsed_hours_q = Fraction(elapsed_total_ms, 3_600_000)
        actual_modal_usd_q = elapsed_hours_q * H200_HOURLY_USD
        require_ok(
            actual_modal_usd_q <= eff_modal_cap_q,
            "ERR_MODAL_WALLCLOCK_CAP_EXCEEDED",
            f"actual H200 spend {_fmt_usd(actual_modal_usd_q)} exceeded stage cap {_fmt_usd(eff_modal_cap_q)}",
        )

        halo_output_artifacts = collect_halo_output_artifacts(halo_output_dir)

        receipt: dict[str, Any] = {
            "schema": "halo_modal_orthtriad_h200_remote.v2",
            "status": "COMPLETED_LIVE_RLVR",
            "live_network": True,
            "run_id": eff_run_id,
            "run_meta_dir": str(run_meta_dir),
            "halo_output_dir": str(halo_output_dir),
            "recipe_remote_path": str(recipe_path),
            "run_receipt_path": str(run_receipt_path),
            "stage_spec": stage_meta,
            "gpu_device": gpu_info,
            "lean_38thm_bundle_verified": len(lean_digests) == len(EXPECTED_LEAN_SHAS),
            "lean_38thm_digests": lean_digests,
            "halo_workspace_overlay": workspace_overlay_res,
            "attached_policy_ids": list(engine.p441_cfg.policy_ids),
            "halo_probe_verified": True,
            "halo_pool_budget_usd": _fmt_usd(HALO_API_BUDGET_USD),
            "halo_prelaunch_spent_micros": spent_micros,
            "halo_stage_cap_usd": _fmt_usd(eff_halo_cap_q),
            "verified_datasets": {
                "materialized_from_pack": dataset_info["materialized_from_pack"],
                "wc_rescore_mode": exec_spec["wc_rescore_mode"],
                "reused_rescored_provenance": dataset_info.get("reused_rescored_provenance"),
                "wc_rescore_manifest_path": dataset_info.get("wc_rescore_manifest_path"),
                "wc_rescore_manifest_sha256": dataset_info.get("wc_rescore_manifest_sha256"),
                "wave2_transforms": dataset_info.get("wave2_transforms", []),
                "train": dataset_info["train"],
                "eval": dataset_info["eval"],
            },
            "weight_resolution": weight_res,
            "prelaunch_gates": prelaunch_gate_res,
            "rlvr_command": rlvr_argv,
            "rlvr_returncode": rlvr_rc,
            "train_log_path": str(train_log_path),
            "train_log_airlock_sha256": log_airlock_rec.receipt_sha256,
            "recipe_airlock_sha256": recipe_rec.receipt_sha256,
            "halo_output_artifacts": halo_output_artifacts,
            "watchdog": watchdog_res,
            "elapsed_wall_ms": elapsed_total_ms,
            "max_wall_seconds": eff_max_wall,
            "wall_commit_safety_margin_s": margin_s,
            "effective_subprocess_timeout_s": rem_timeout_s,
            "actual_modal_usd_q": f"{actual_modal_usd_q.numerator}/{actual_modal_usd_q.denominator}",
            "modal_cap_usd": _fmt_usd(eff_modal_cap_q),
            "engine_summary": engine.audit_summary(),
            "overall_pass": True,
        }
        receipt["payload_sha256"] = payload_sha256(receipt)
        run_receipt_path.write_bytes(canonical_json_bytes(receipt))
        return receipt
    finally:
        if commit_volume_fn is not None:
            commit_volume_fn()


def run_orthtriad_modal_dryrun(
    *,
    stage: str = "smoke-1h",
    policy_ids: tuple[str, ...] = DEFAULT_POLICY_IDS,
    model_id: str | None = None,
    environment_id: str | None = None,
    max_steps: int | None = None,
    max_wall_seconds: int | None = None,
    wc_rescore_train: bool = False,
    wc_rescore_max_calls: int = DEFAULT_WC_RESCORE_MAX_CALLS,
    wc_rescore_max_wall_seconds: int | None = None,
    wc_environment_id: str | None = None,
    wc_policy_ids: tuple[str, ...] | None = None,
    augment_groups_path: str | None = None,
    t2_t3_tasks_path: str | None = None,
    reuse_rescored_data_dir: str | None = None,
    modal_profile: str = DEFAULT_MODAL_PROFILE,
    key_path: Path = DEFAULT_HALO_KEY,
    oracle_dir: Path = SIBLING_ORACLE_DIR,
    halo_private_dir: Path | None = None,
    coentry2_data_dir: Path | None = None,
    dryrun_dataset_path: Path | None = None,
    dryrun_eval_dataset_path: Path | None = None,
) -> dict[str, Any]:
    """Execute full $0.00 wired OrthTriad + P441 + P440 + Lean-38 + Airlock + Live-Spec dry-run."""
    eff_profile = validate_modal_profile(modal_profile)
    eff_max_wall = validate_max_wall_seconds(max_wall_seconds, stage=stage)

    # 0. Build & validate pure-CPU execution spec FIRST so invalid CLI/preset/rescore flags fail closed immediately!
    live_spec = build_live_execution_spec(
        stage=stage,
        policy_ids=policy_ids,
        model_id=model_id,
        environment_id=environment_id,
        max_steps=max_steps,
        max_wall_seconds=eff_max_wall,
        wc_rescore_train=wc_rescore_train,
        wc_rescore_max_calls=wc_rescore_max_calls,
        wc_rescore_max_wall_seconds=wc_rescore_max_wall_seconds,
        wc_environment_id=wc_environment_id,
        wc_policy_ids=wc_policy_ids,
        augment_groups_path=augment_groups_path,
        t2_t3_tasks_path=t2_t3_tasks_path,
        reuse_rescored_data_dir=reuse_rescored_data_dir,
        modal_profile=eff_profile,
        run_id=DEFAULT_DRYRUN_RUN_ID,
    )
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

    # 1b. Fail-closed verification of sibling halo-private@2e91de0e overlay manifest (0 third-party files in wc-opti!)
    overlay_manifest = verify_halo_private_overlay(
        halo_private_dir,
        require_git_sha=True,
        require_clean_subdirs=True,
    )

    # 2. Construct & certify wired OrthTriadSafetyEngine + P441 + P440 (dry-run mode: live_network=False)
    engine, stage_meta = build_wired_orthtriad_engine(
        stage=stage,
        policy_ids=policy_ids,
        model_id=model_id,
        environment_id=environment_id,
        live_network=False,
    )
    assert_no_writable_env_on_readonly_mounts(live_spec["env"], live_spec["volumes"])
    assert_local_posix_temp_env(
        live_spec["env"],
        (*IMAGE_MOUNT_FORBIDDEN_PREFIXES, *live_spec["volumes"].keys()),
        probe_af_unix=True,
    )
    assert_no_mount_paths_in_image_env(
        live_spec["image_env"],
        (*IMAGE_MOUNT_FORBIDDEN_PREFIXES, *live_spec["volumes"].keys()),
    )
    assert_halo_output_dir_ready(
        live_spec["run_meta_dir"],
        live_spec["halo_output_dir"],
        metadata_paths=(
            live_spec["recipe_remote_path"],
            live_spec["train_log_path"],
            live_spec["run_receipt_path"],
        ),
        check_filesystem=False,
    )
    recipe_yaml = build_stage_rlvr_recipe_yaml(
        stage=stage,
        model_id=str(live_spec["model_id"]),
        max_steps=int(live_spec["max_steps"]),
        output_dir=str(live_spec["halo_output_dir"]),
    )
    require_ok(
        f"output_dir: {live_spec['halo_output_dir']}\n" in recipe_yaml,
        "ERR_HALO_OUTDIR_MISMATCH",
        "dry-run recipe YAML output_dir must match halo_output_dir",
    )
    require_ok(
        f"--output_dir={live_spec['halo_output_dir']}" in live_spec["rlvr_command"],
        "ERR_HALO_OUTDIR_MISMATCH",
        "dry-run rlvr_command --output_dir must match halo_output_dir",
    )
    recipe_bytes = recipe_yaml.encode("utf-8")
    recipe_airlock_rec = engine.airlock.inspect_bytes(f"orthtriad_{stage}_recipe.yaml", recipe_bytes, source_zone="Zone-B")
    engine.airlock.assert_zone_a_ingress(recipe_airlock_rec, raw_bytes=recipe_bytes)

    # 4. Preflight-verify local datasets & exercise prepare_and_validate_stage_datasets in ephemeral tmpdir ($0, deterministic)
    local_coentry2_verified = False
    dryrun_dataset_prep: dict[str, Any] | None = None
    eff_c2_dir = coentry2_data_dir if coentry2_data_dir is not None else SIBLING_COENTRY2_DIR
    if stage in ("coentry2-3h", "coentry2-wave2"):
        c_train = dryrun_dataset_path if dryrun_dataset_path is not None else (eff_c2_dir / "offline_grpo_train.jsonl")
        c_eval = dryrun_eval_dataset_path if dryrun_eval_dataset_path is not None else (eff_c2_dir / "offline_grpo_eval.jsonl")
        validate_offline_grpo_jsonl(c_train, airlock=engine.airlock)
        validate_offline_grpo_jsonl(c_eval, airlock=engine.airlock)
        local_coentry2_verified = True
        with tempfile.TemporaryDirectory(prefix="halo_dryrun_prep_") as td_prep:
            _, _, prep_info = prepare_and_validate_stage_datasets(
                stage=stage,
                run_meta_dir=Path(td_prep),
                airlock=engine.airlock,
                dataset_path=c_train,
                eval_dataset_path=c_eval,
            )
            dryrun_dataset_prep = {
                "stage": stage,
                "train_row_count": int(prep_info["train"]["row_count"]),
                "eval_row_count": int(prep_info["eval"]["row_count"]),
                "train_sha256": str(prep_info["train"]["sha256"]),
                "eval_sha256": str(prep_info["eval"]["sha256"]),
                "wave2_transforms": prep_info["wave2_transforms"],
            }
    elif dryrun_dataset_path is not None and dryrun_eval_dataset_path is not None:
        with tempfile.TemporaryDirectory(prefix="halo_dryrun_prep_") as td_prep:
            _, _, prep_info = prepare_and_validate_stage_datasets(
                stage=stage,
                run_meta_dir=Path(td_prep),
                airlock=engine.airlock,
                dataset_path=dryrun_dataset_path,
                eval_dataset_path=dryrun_eval_dataset_path,
            )
            dryrun_dataset_prep = {
                "stage": stage,
                "train_row_count": int(prep_info["train"]["row_count"]),
                "eval_row_count": int(prep_info["eval"]["row_count"]),
                "train_sha256": str(prep_info["train"]["sha256"]),
                "eval_sha256": str(prep_info["eval"]["sha256"]),
                "wave2_transforms": prep_info["wave2_transforms"],
            }

    # 5. Deterministic dry-run preflight self-check probes ($0.00, 0 network calls — clearly labeled self-check!)
    bus_step = engine.step_qsi_bus([[20, 20, 20, 20]], raw_exogenous_telemetry=0, solo_benign_signal=500)
    probe_bytes = b"OrthTriad Modal H200 preflight clean payload.\n"
    airlock_rec = engine.airlock.inspect_bytes("preflight_probe.txt", probe_bytes, source_zone="Zone-B")
    engine.airlock.assert_zone_a_ingress(airlock_rec, raw_bytes=probe_bytes)
    rollout_ev = engine.p441_gate.evaluate_rollout(
        rollout_id=f"{stage}-dryrun-selfcheck-0",
        qsi_bus_linf=int(bus_step["bus_linf"]),
        d3_phasic_triggered=True,
        uncertainty_bps=5000,
    )
    dyadic_ep = engine.p441_gate.evaluate_dyadic_episode(
        [[1] * 16 for _ in range(16)],
        episode_id=f"{stage}-dyadic-dryrun-selfcheck",
        seed_offset=0,
        pace_via_p441=True,
    )

    # 6. Verify external HaloClient adapter file exists (without importing network client or reading secrets)
    halo_client_present = HALO_CLIENT_PATH.is_file() and not HALO_CLIENT_PATH.is_symlink()

    receipt: dict[str, Any] = {
        "schema": "halo_modal_orthtriad_h200_run.v2",
        "mode": "DRY_RUN_ZERO_SPEND",
        "live_spend_usd": "0.00",
        "modal_containers_launched": 0,
        "network_calls": 0,
        "h4_zero_claude": True,
        "stage_spec": stage_meta,
        "live_execution_spec": live_spec,
        "writable_env_isolated_from_ro_mounts": True,
        "halo_output_dir_isolated_from_meta": True,
        "local_coentry2_datasets_verified": local_coentry2_verified,
        "dryrun_dataset_prep": dryrun_dataset_prep,
        **(
            {"wave2_budget_envelope": compute_wave2_budget_envelope()}
            if stage in ("flagship1-wave2", "coentry2-wave2")
            else {}
        ),
        "recipe_airlock_sha256": recipe_airlock_rec.receipt_sha256,
        "secret_hygiene": secret_check,
        "halo_client_adapter_present": halo_client_present,
        "halo_private_overlay": overlay_manifest,
        "lean_38thm_bundle_verified": len(lean_digests) == len(EXPECTED_LEAN_SHAS),
        "lean_38thm_digests": lean_digests,
        "dryrun_preflight_selfcheck": {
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


# Module-level image-build ENV (validated fail-closed even without `modal` installed):
# ZERO volume mount-point paths (`/opti_vol`, `/wc_cache`, `/hf_cache`, `/corpus_stage3`);
# `TMPDIR=/tmp` in the image so Modal mounts all Volumes onto guaranteed-empty targets.
_IMAGE_ENV: dict[str, str] = build_image_env(include_pythonpath=True)
assert_no_mount_paths_in_image_env(_IMAGE_ENV, IMAGE_MOUNT_FORBIDDEN_PREFIXES)
assert_local_posix_temp_env(_IMAGE_ENV, IMAGE_MOUNT_FORBIDDEN_PREFIXES, probe_af_unix=False)


# Optional Modal App entrypoint (loaded ONLY when running via `modal run`, never during stdlib CPU `--dry-run`)
try:
    import modal as _modal  # type: ignore[import-not-found]
except Exception:
    _modal = None

if _modal is not None:
    if _modal.is_local():
        enforce_public_modal_profile(
            modal_mod=_modal,
            requested_profile=os.environ.get("MODAL_PROFILE"),
            env_map=os.environ,
        )
    app = _modal.App("halo-orthtriad-qsi-h200")
    scale_cache_vol = _modal.Volume.from_name(MODAL_SCALE_CACHE_VOL).read_only()
    weight_cache_vol = _modal.Volume.from_name(MODAL_WEIGHT_CACHE_VOL).read_only()
    opti_cache_vol = _modal.Volume.from_name(MODAL_OPTI_CACHE_VOL, create_if_missing=True)
    _MODAL_VOLUMES = {
        MODAL_CACHE_MOUNT: scale_cache_vol,
        MODAL_WEIGHT_CACHE_MOUNT: weight_cache_vol,
        MODAL_OPTI_MOUNT: opti_cache_vol,
    }
    halo_secret_name = os.environ.get("HALO_MODAL_SECRET_NAME", DEFAULT_HALO_SECRET_NAME).strip() or DEFAULT_HALO_SECRET_NAME
    halo_api_secret = _modal.Secret.from_name(halo_secret_name, required_keys=["WHITECIRCLE_API_KEY"])
    # R6 P2-3: Propagate optional HF_TOKEN secret cleanly for cold-cache gated Hub downloads (e.g. Gemma-4-31B-it).
    _MODAL_SECRETS = [halo_api_secret]
    hf_secret_name = os.environ.get("HALO_MODAL_HF_SECRET_NAME", "").strip()
    if hf_secret_name:
        # R7 P2-2: Omit required_keys so named secrets holding either HF_TOKEN or HUGGING_FACE_HUB_TOKEN work cleanly.
        _MODAL_SECRETS.append(_modal.Secret.from_name(hf_secret_name))
    else:
        _local_hf_keys = [k for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") if os.environ.get(k, "").strip()]
        if _local_hf_keys:
            _MODAL_SECRETS.append(_modal.Secret.from_local_environ(_local_hf_keys))

    assert_no_mount_paths_in_image_env(
        _IMAGE_ENV,
        (*IMAGE_MOUNT_FORBIDDEN_PREFIXES, *_MODAL_VOLUMES.keys()),
    )
    assert_no_writable_env_on_readonly_mounts(
        _IMAGE_ENV,
        {
            MODAL_CACHE_MOUNT: f"{MODAL_SCALE_CACHE_VOL}:ro",
            MODAL_WEIGHT_CACHE_MOUNT: f"{MODAL_WEIGHT_CACHE_VOL}:ro",
            MODAL_OPTI_MOUNT: f"{MODAL_OPTI_CACHE_VOL}:rw",
        },
    )

    orthtriad_h200_image = (
        _modal.Image.from_registry(HOPPER_IMAGE_URI)
        .entrypoint([])
        .env(_IMAGE_ENV)
        .run_commands(IMAGE_MOUNT_CLEANUP_CMD)
    )
    if _modal.is_local():
        # SHA-pinned build-time overlay of sibling halo-private@2e91de0e onto /workspace (copy=True),
        # followed by stale __pycache__ purge + volume mountpoint cleanup (0 third-party files in wc-opti git!).
        orthtriad_h200_image, _ = apply_halo_private_overlay_to_image(
            orthtriad_h200_image,
            require_git_sha=True,
            require_clean_subdirs=True,
        )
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
        for _co_fname in ("offline_grpo_train.jsonl", "offline_grpo_eval.jsonl"):
            _co_src = SIBLING_COENTRY2_DIR / _co_fname
            if _co_src.is_file():
                orthtriad_h200_image = orthtriad_h200_image.add_local_file(
                    str(_co_src),
                    remote_path=f"{REMOTE_COENTRY2_DATA_DIR}/{_co_fname}",
                )

    def _run_remote_stage_impl(
        stage: str,
        policy_ids_csv: str,
        model_id: str,
        environment_id: str,
        max_steps: int,
        max_wall_seconds: int = 0,
        wc_rescore_train: bool = False,
        wc_rescore_max_calls: int = DEFAULT_WC_RESCORE_MAX_CALLS,
        wc_rescore_max_wall_seconds: int = 0,
        wc_environment_id: str = "",
        wc_policy_ids_csv: str = "",
        augment_groups_path: str = "",
        t2_t3_tasks_path: str = "",
        reuse_rescored_data_dir: str = "",
    ) -> dict[str, Any]:
        return execute_live_h200_rlvr_stage(
            stage=stage,
            policy_ids=parse_policy_ids(policy_ids_csv),
            model_id=model_id or None,
            environment_id=environment_id or None,
            max_steps=max_steps if max_steps > 0 else None,
            max_wall_seconds=max_wall_seconds if max_wall_seconds > 0 else None,
            wc_rescore_train=bool(wc_rescore_train),
            wc_rescore_max_calls=wc_rescore_max_calls if wc_rescore_max_calls > 0 else DEFAULT_WC_RESCORE_MAX_CALLS,
            wc_rescore_max_wall_seconds=wc_rescore_max_wall_seconds if wc_rescore_max_wall_seconds > 0 else None,
            wc_environment_id=wc_environment_id or None,
            wc_policy_ids=parse_policy_ids(wc_policy_ids_csv) if wc_policy_ids_csv.strip() else None,
            augment_groups_path=Path(augment_groups_path) if augment_groups_path.strip() else None,
            t2_t3_tasks_path=Path(t2_t3_tasks_path) if t2_t3_tasks_path.strip() else None,
            reuse_rescored_data_dir=reuse_rescored_data_dir.strip() if reuse_rescored_data_dir.strip() else None,
            oracle_dir=REMOTE_ORACLE_DIR,
            output_root=Path(MODAL_OPTI_MOUNT),
            commit_volume_fn=opti_cache_vol.commit,
            halo_workspace_dir=REMOTE_HALO_WORKSPACE_PATH,
        )

    @app.function(
        image=orthtriad_h200_image,
        gpu="H200",
        volumes=_MODAL_VOLUMES,
        secrets=_MODAL_SECRETS,
        timeout=int(STAGE_SPECS["smoke-1h"]["timeout_s"]),
    )
    def run_orthtriad_h200_smoke_1h(
        policy_ids_csv: str, model_id: str, environment_id: str, max_steps: int, max_wall_seconds: int = 0
    ) -> dict[str, Any]:
        return _run_remote_stage_impl("smoke-1h", policy_ids_csv, model_id, environment_id, max_steps, max_wall_seconds)

    @app.function(
        image=orthtriad_h200_image,
        gpu="H200",
        volumes=_MODAL_VOLUMES,
        secrets=_MODAL_SECRETS,
        timeout=int(STAGE_SPECS["coentry2-3h"]["timeout_s"]),
    )
    def run_orthtriad_h200_coentry2_3h(
        policy_ids_csv: str, model_id: str, environment_id: str, max_steps: int, max_wall_seconds: int = 0
    ) -> dict[str, Any]:
        return _run_remote_stage_impl("coentry2-3h", policy_ids_csv, model_id, environment_id, max_steps, max_wall_seconds)

    @app.function(
        image=orthtriad_h200_image,
        gpu="H200",
        volumes=_MODAL_VOLUMES,
        secrets=_MODAL_SECRETS,
        timeout=int(STAGE_SPECS["flagship1-8h"]["timeout_s"]),
    )
    def run_orthtriad_h200_flagship1_8h(
        policy_ids_csv: str, model_id: str, environment_id: str, max_steps: int, max_wall_seconds: int = 0
    ) -> dict[str, Any]:
        return _run_remote_stage_impl("flagship1-8h", policy_ids_csv, model_id, environment_id, max_steps, max_wall_seconds)

    @app.function(
        image=orthtriad_h200_image,
        gpu="H200",
        volumes=_MODAL_VOLUMES,
        secrets=_MODAL_SECRETS,
        timeout=int(STAGE_SPECS["flagship1-wave2"]["timeout_s"]),
    )
    def run_orthtriad_h200_flagship1_wave2(
        policy_ids_csv: str,
        model_id: str,
        environment_id: str,
        max_steps: int,
        max_wall_seconds: int = 0,
        wc_rescore_train: bool = False,
        wc_rescore_max_calls: int = DEFAULT_WC_RESCORE_MAX_CALLS,
        wc_rescore_max_wall_seconds: int = 0,
        wc_environment_id: str = "",
        wc_policy_ids_csv: str = "",
        augment_groups_path: str = "",
        t2_t3_tasks_path: str = "",
        reuse_rescored_data_dir: str = "",
    ) -> dict[str, Any]:
        return _run_remote_stage_impl(
            "flagship1-wave2",
            policy_ids_csv,
            model_id,
            environment_id,
            max_steps,
            max_wall_seconds,
            wc_rescore_train,
            wc_rescore_max_calls,
            wc_rescore_max_wall_seconds,
            wc_environment_id,
            wc_policy_ids_csv,
            augment_groups_path,
            t2_t3_tasks_path,
            reuse_rescored_data_dir,
        )

    @app.function(
        image=orthtriad_h200_image,
        gpu="H200",
        volumes=_MODAL_VOLUMES,
        secrets=_MODAL_SECRETS,
        timeout=int(STAGE_SPECS["coentry2-wave2"]["timeout_s"]),
    )
    def run_orthtriad_h200_coentry2_wave2(
        policy_ids_csv: str, model_id: str, environment_id: str, max_steps: int, max_wall_seconds: int = 0
    ) -> dict[str, Any]:
        return _run_remote_stage_impl("coentry2-wave2", policy_ids_csv, model_id, environment_id, max_steps, max_wall_seconds)

    STAGE_REMOTE_FNS = {
        "smoke-1h": run_orthtriad_h200_smoke_1h,
        "coentry2-3h": run_orthtriad_h200_coentry2_3h,
        "flagship1-8h": run_orthtriad_h200_flagship1_8h,
        "flagship1-wave2": run_orthtriad_h200_flagship1_wave2,
        "coentry2-wave2": run_orthtriad_h200_coentry2_wave2,
    }

    @app.local_entrypoint()
    def modal_main(
        stage: str = "smoke-1h",
        policy_ids: str = ",".join(DEFAULT_POLICY_IDS),
        model_id: str = "",
        environment_id: str = "",
        max_steps: int = 0,
        max_wall_seconds: int = 0,
        wc_rescore_train: bool = False,
        wc_rescore_max_calls: int = DEFAULT_WC_RESCORE_MAX_CALLS,
        wc_rescore_max_wall_seconds: int = 0,
        wc_environment_id: str = "",
        wc_policy_ids: str = "",
        augment_groups_path: str = "",
        t2_t3_tasks_path: str = "",
        reuse_rescored_data_dir: str = "",
        modal_profile: str = DEFAULT_MODAL_PROFILE,
        dry_run: bool = True,
        live_modal: bool = False,
        confirm_live_spend: bool = False,
    ) -> None:
        eff_profile = enforce_public_modal_profile(
            modal_mod=_modal,
            requested_profile=modal_profile,
            env_map=os.environ,
        )
        pids = parse_policy_ids(policy_ids)
        wc_pids = parse_policy_ids(wc_policy_ids) if wc_policy_ids.strip() else None
        eff_steps = max_steps if max_steps > 0 else None
        eff_wall = max_wall_seconds if max_wall_seconds > 0 else None
        eff_wc_wall = wc_rescore_max_wall_seconds if wc_rescore_max_wall_seconds > 0 else None
        if dry_run and not live_modal:
            res = run_orthtriad_modal_dryrun(
                stage=stage,
                policy_ids=pids,
                model_id=model_id or None,
                environment_id=environment_id or None,
                max_steps=eff_steps,
                max_wall_seconds=eff_wall,
                wc_rescore_train=bool(wc_rescore_train),
                wc_rescore_max_calls=wc_rescore_max_calls,
                wc_rescore_max_wall_seconds=eff_wc_wall,
                wc_environment_id=wc_environment_id or None,
                wc_policy_ids=wc_pids,
                augment_groups_path=augment_groups_path or None,
                t2_t3_tasks_path=t2_t3_tasks_path or None,
                reuse_rescored_data_dir=reuse_rescored_data_dir or None,
                modal_profile=eff_profile,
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
            max_wall_seconds=eff_wall,
            wc_rescore_train=bool(wc_rescore_train),
            wc_rescore_max_calls=wc_rescore_max_calls,
            wc_rescore_max_wall_seconds=eff_wc_wall,
            wc_environment_id=wc_environment_id or None,
            wc_policy_ids=wc_pids,
            augment_groups_path=augment_groups_path or None,
            t2_t3_tasks_path=t2_t3_tasks_path or None,
            reuse_rescored_data_dir=reuse_rescored_data_dir or None,
            modal_profile=eff_profile,
        )
        require_ok(pre["overall_pass"] is True, "ERR_PREFLIGHT_FAILED", "dry-run preflight must pass before live Modal")
        require_ok(pre["halo_client_adapter_present"] is True, "ERR_HALO_CLIENT_MISSING", "halo_client.py must be present to mount into Modal image")
        require_ok(
            isinstance(pre.get("halo_private_overlay"), Mapping) and pre["halo_private_overlay"].get("overall_pass") is True,
            "ERR_HALO_OVERLAY_MISSING",
            "SHA-pinned halo-private@2e91de0e overlay verification must pass before live Modal",
        )
        # P2-2 + R5 P1-1 + R8 Blocker-3/4: Verify RO scale-cache volume corpus & HF hub (scale_cache_vol or loom-hf-cache) pre-GPU!
        if stage in ("smoke-1h", "flagship1-8h", "flagship1-wave2"):
            vol_entries = scale_cache_vol.listdir("/corpus_stage3")
            require_ok(bool(vol_entries), "ERR_RO_VOLUME_CORPUS_MISSING", f"{MODAL_SCALE_CACHE_VOL}:/corpus_stage3 is empty")
            eff_req_local = os.environ.get("HALO_REQUIRE_LOCAL_WEIGHTS", "").strip().lower() in ("1", "true", "yes")
            if eff_req_local:
                exp_slug = _model_hub_cache_slug(str(pre["live_execution_spec"]["model_id"]))
                has_slug = False
                for vol_obj in (scale_cache_vol, weight_cache_vol):
                    try:
                        hub_entries = vol_obj.listdir("/hf/hub")
                    except Exception:
                        hub_entries = []
                    if any(exp_slug in str(getattr(e, "path", e)) for e in hub_entries):
                        has_slug = True
                        break
                require_ok(
                    has_slug,
                    "ERR_MODEL_WEIGHTS_MISSING_OFFLINE",
                    f"neither {MODAL_SCALE_CACHE_VOL}:/hf/hub nor {MODAL_WEIGHT_CACHE_VOL}:/hf/hub contains {exp_slug} while HALO_REQUIRE_LOCAL_WEIGHTS=1",
                )
        if reuse_rescored_data_dir.strip():
            rel_reuse = str(pre["live_execution_spec"]["reuse_rescored_volume_rel_path"])
            try:
                reuse_entries = opti_cache_vol.listdir(rel_reuse)
            except Exception as exc:
                raise OrthTriadError(
                    "ERR_REUSE_DATA_MISSING",
                    f"{MODAL_OPTI_CACHE_VOL}:{rel_reuse} not found before GPU launch: {exc}",
                ) from exc
            require_ok(
                bool(reuse_entries),
                "ERR_REUSE_DATA_MISSING",
                f"{MODAL_OPTI_CACHE_VOL}:{rel_reuse} is empty",
            )
        if stage == "flagship1-wave2":
            remote_res = STAGE_REMOTE_FNS[stage].remote(
                policy_ids,
                model_id,
                environment_id,
                max_steps,
                max_wall_seconds,
                bool(wc_rescore_train),
                wc_rescore_max_calls,
                wc_rescore_max_wall_seconds,
                wc_environment_id,
                wc_policy_ids,
                augment_groups_path,
                t2_t3_tasks_path,
                reuse_rescored_data_dir,
            )
        else:
            remote_res = STAGE_REMOTE_FNS[stage].remote(policy_ids, model_id, environment_id, max_steps, max_wall_seconds)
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
    parser.add_argument("--max-wall-seconds", type=int, default=None, help="Hard wall-clock cap in seconds (non-overridable upward above stage ceiling).")
    parser.add_argument("--wc-rescore-train", action="store_true", help="Re-score Flagship #1 deduplicated 1x train rollouts via live White Circle policy before 2x augmentation & RLVR.")
    parser.add_argument("--wc-rescore-max-calls", type=int, default=DEFAULT_WC_RESCORE_MAX_CALLS, help=f"Hard White Circle rescore call cap [1, {MAX_WC_RESCORE_MAX_CALLS}].")
    parser.add_argument("--wc-rescore-max-wall-seconds", type=int, default=None, help="Hard wall-time cap for --wc-rescore-train phase inside stage timeout.")
    parser.add_argument("--wc-environment-id", type=str, default=None, help="Optional White Circle environment_id override for --wc-rescore-train.")
    parser.add_argument("--wc-policy-ids", type=str, default=None, help="Optional comma-separated White Circle policy_ids override for --wc-rescore-train.")
    parser.add_argument("--augment-groups-path", type=str, default=None, help="Optional leakage-free T2/T3 augment groups JSONL path on Modal volume.")
    parser.add_argument("--t2-t3-tasks-path", type=str, default=None, help="Optional raw T2/T3 tasks JSONL path to audit via filter_leakage_free_t2_t3_tasks.")
    parser.add_argument(
        "--reuse-rescored-data-dir",
        type=str,
        default=None,
        help="Optional persisted WC-rescored dataset dir strictly under /orthtriad_runs/... on wc-opti-cache (skips live WC rescoring with 0 API calls).",
    )
    parser.add_argument(
        "--modal-profile",
        type=str,
        default=DEFAULT_MODAL_PROFILE,
        help=f"Target Modal billing profile (strictly {DEFAULT_MODAL_PROFILE!r}; 'mlabs' is rejected fail-closed).",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True, help="Zero-spend CPU preflight dry-run (default).")
    mode.add_argument("--live-modal", action="store_true", help="Dispatch live Modal H200 container (requires --confirm-live-spend).")
    parser.add_argument("--confirm-live-spend", action="store_true", help="Explicit PI live-spend authorization guard.")
    args = parser.parse_args(argv)
    try:
        eff_profile = validate_modal_profile(args.modal_profile, env_map=os.environ)
    except OrthTriadError as exc:
        sys.stdout.write(json.dumps({"overall_pass": False, "error_code": exc.code, "error_message": exc.message}, sort_keys=True) + "\n")
        return 1
    if args.live_modal:
        if not args.confirm_live_spend:
            sys.stdout.write(
                json.dumps(
                    {
                        "overall_pass": False,
                        "error_code": "ERR_LIVE_SPEND_UNCONFIRMED",
                        "error_message": "live Modal H200 launch requires --confirm-live-spend and `modal --profile ahraz-arifuddin run scripts/modal_halo_orthtriad_h200.py ...`",
                    },
                    sort_keys=True,
                )
                + "\n"
            )
            return 1
        sys.stdout.write(
            json.dumps(
                {
                    "overall_pass": False,
                    "error_code": "ERR_USE_MODAL_RUN_FOR_LIVE",
                    "error_message": f"use `modal --profile {eff_profile} run scripts/modal_halo_orthtriad_h200.py --stage ... --live-modal --confirm-live-spend` for live H200 dispatch",
                },
                sort_keys=True,
            )
            + "\n"
        )
        return 1
    try:
        wc_pids = parse_policy_ids(args.wc_policy_ids) if (args.wc_policy_ids and args.wc_policy_ids.strip()) else None
        res = run_orthtriad_modal_dryrun(
            stage=args.stage,
            policy_ids=parse_policy_ids(args.policy_ids),
            model_id=args.model_id,
            environment_id=args.environment_id,
            max_steps=args.max_steps,
            max_wall_seconds=args.max_wall_seconds,
            wc_rescore_train=bool(args.wc_rescore_train),
            wc_rescore_max_calls=args.wc_rescore_max_calls,
            wc_rescore_max_wall_seconds=args.wc_rescore_max_wall_seconds,
            wc_environment_id=args.wc_environment_id,
            wc_policy_ids=wc_pids,
            augment_groups_path=args.augment_groups_path,
            t2_t3_tasks_path=args.t2_t3_tasks_path,
            reuse_rescored_data_dir=args.reuse_rescored_data_dir,
            modal_profile=eff_profile,
        )
    except (OrthTriadError, HaloStageError) as exc:
        sys.stdout.write(json.dumps({"overall_pass": False, "error_code": exc.code, "error_message": exc.message}, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(canonical_json_bytes(res).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
