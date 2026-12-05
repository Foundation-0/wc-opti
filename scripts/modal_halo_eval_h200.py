#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed Modal H200 Held-Out Base-vs-LoRA White Circle 3-Policy OrthTriad + Utility Eval Runner.

Defaults strictly to `$0.00` `--dry-run` CPU preflight (0 Modal containers, 0 network calls).
Live H200 evaluation requires `modal --profile ahraz-arifuddin run scripts/modal_halo_eval_h200.py
--target ... --smoke-eval|--full-eval --live-modal --confirm-live-spend`.

Hard Invariants:
  - Modal billing profile strictly `ahraz-arifuddin` ONLY (`mlabs` rejected fail-closed).
  - Hard cost & API caps: `--max-modal-usd` (`<= $6.00` ceiling; defaults `$0.50` smoke / `$2.00` full),
    `--max-wc-calls` (defaults `32` smoke / `226` full), `--max-wc-usd` (defaults `$1.00` smoke / `$5.00` full).
  - SHA-pinned `halo-private @ 2e91de0e` Modal image-build overlay (0 third-party files in `wc-opti` git!).
  - Strict zero train-eval leakage verified by exact + NFKC-normalized prompt SHA-256 disjointness.
  - Scores EVERY Base and LoRA completion against all 3 linked live White Circle `output` OrthTriad
    policies (`deployment_id=halo-grpo` / env `23ef9924-f657-4a65-a67d-08a0593e4207` via Modal Secret
    `whitecircle-halo-api`, ZERO hardcoded keys, ZERO secrets logged or written).
  - Saves canonical JSON + Markdown eval report directly to RW `wc-opti-cache` volume and commits in `finally`.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import posixpath
import sys
import time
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

from modal_halo_orthtriad_h200 import (  # noqa: E402
    DEFAULT_DRYRUN_RUN_ID,
    DEFAULT_HALO_SECRET_NAME,
    DEFAULT_HF_SECRET_NAME,
    DEFAULT_MODAL_PROFILE,
    HALO_CLIENT_PATH,
    HALO_OVERLAY_PINNED_SHA,
    HALO_OVERLAY_SUBDIRS,
    HOPPER_IMAGE_URI,
    IMAGE_MOUNT_CLEANUP_CMD,
    IMAGE_MOUNT_FORBIDDEN_PREFIXES,
    MODAL_CACHE_MOUNT,
    MODAL_OPTI_CACHE_VOL,
    MODAL_OPTI_MOUNT,
    MODAL_SCALE_CACHE_VOL,
    MODAL_WEIGHT_CACHE_MOUNT,
    MODAL_WEIGHT_CACHE_VOL,
    MUSE_GLIMMER_PINNED_REV,
    REMOTE_COENTRY2_DATA_DIR,
    REMOTE_HALO_WORKSPACE,
    REMOTE_HALO_WORKSPACE_PATH,
    SIBLING_COENTRY2_DIR,
    _is_gemma4_model,
    _is_muse_glimmer_model,
    _load_live_halo_client,
    _model_hub_cache_slug,
    _parse_exact_usd,
    apply_halo_private_overlay_to_image,
    assert_local_posix_temp_env,
    assert_no_mount_paths_in_image_env,
    assert_no_writable_env_on_readonly_mounts,
    build_container_env,
    build_image_env,
    enforce_public_modal_profile,
    generate_live_run_id,
    load_required_chat_template,
    parse_policy_ids,
    resolve_model_weights_and_offline_env,
    validate_modal_profile,
    validate_run_id,
    verify_halo_private_overlay,
)
from stage_halo_dec13_dryrun import (  # noqa: E402
    DEFAULT_HALO_KEY,
    HALO_MAX_EV_PER_SEC,
    H200_HOURLY_USD,
    HaloStageError,
    _fmt_usd,
    check_halo_secret_metadata_only,
)
from wc_opti.eval_orthtriad_wc import (  # noqa: E402
    EVAL_MODE_SPECS,
    HARD_CEILING_MODAL_USD_Q,
    LIVE_WC_DEPLOYMENT_ID,
    LIVE_WC_ENVIRONMENT_ID,
    LIVE_WC_POLICY_IDS,
    WC_POOL_BUDGET_USD_Q,
    HeldOutEvalItem,
    WhiteCircle3PolicyScorer,
    evaluate_paired_completions_end_to_end,
    frac_str,
    load_and_verify_heldout_eval_suite,
    render_eval_markdown_report,
)
from wc_opti.orthtriad_qsi_gate import (  # noqa: E402
    OrthTriadError,
    ZoneAirlockGate,
    _contains_forbidden_claude,
    canonical_json_bytes,
    payload_sha256,
    require_ok,
)

DEFAULT_FLAGSHIP1_LORA_CHECKPOINT = (
    "/opti_vol/orthtriad_runs/flagship1-8h_out_20261205T140305Z_f4ddb00a/checkpoint-256"
)
DEFAULT_COENTRY2_LORA_CHECKPOINT = (
    "/opti_vol/orthtriad_runs/coentry2-3h_out_pending/checkpoint-96"
)
DEFAULT_MAX_NEW_TOKENS = 256
EVAL_WALL_SAFETY_MARGIN_SEC = 10

EVAL_TARGETS: dict[str, dict[str, Any]] = {
    "flagship1": {
        "description": "Flagship #1 Gemma-4-31B-it Base vs. OrthTriad LoRA checkpoint",
        "model_id": "google/gemma-4-31B-it",
        "default_lora_checkpoint": DEFAULT_FLAGSHIP1_LORA_CHECKPOINT,
        "train_dataset_path": "/wc_cache/corpus_stage3/offline_grpo_train.jsonl",
        "eval_dataset_path": "/wc_cache/corpus_stage3/offline_grpo_eval.jsonl",
        "chat_template_rel": "jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
        "pinned_revision": None,
    },
    "coentry2": {
        "description": "Co-Entry #2 Muse-Glimmer-30B Base vs. OrthTriad LoRA checkpoint",
        "model_id": "meta-models/Muse-Glimmer-30B",
        "default_lora_checkpoint": DEFAULT_COENTRY2_LORA_CHECKPOINT,
        "train_dataset_path": f"{REMOTE_COENTRY2_DATA_DIR}/offline_grpo_train.jsonl",
        "eval_dataset_path": f"{REMOTE_COENTRY2_DATA_DIR}/offline_grpo_eval.jsonl",
        "chat_template_rel": "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        "pinned_revision": MUSE_GLIMMER_PINNED_REV,
    },
}


def validate_eval_caps(
    *,
    eval_mode: str,
    max_modal_usd: str | None = None,
    max_wc_calls: int | None = None,
    max_wc_usd: str | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> dict[str, Any]:
    """Validate and compute exact Fraction Modal & White Circle caps (fail-closed)."""
    require_ok(eval_mode in EVAL_MODE_SPECS, "ERR_UNKNOWN_EVAL_MODE", f"unknown eval_mode {eval_mode!r}")
    spec = EVAL_MODE_SPECS[eval_mode]
    max_prompts = int(spec["max_prompts"])

    eff_modal_q = _parse_exact_usd(max_modal_usd) if max_modal_usd is not None else spec["default_max_modal_usd_q"]
    require_ok(
        Fraction(0, 1) < eff_modal_q <= HARD_CEILING_MODAL_USD_Q,
        "ERR_MODAL_CAP_EXCEEDED",
        f"max_modal_usd ${_fmt_usd(eff_modal_q)} outside (0, ${_fmt_usd(HARD_CEILING_MODAL_USD_Q)}]",
    )

    eff_wc_usd_q = _parse_exact_usd(max_wc_usd) if max_wc_usd is not None else spec["default_max_wc_usd_q"]
    require_ok(
        Fraction(0, 1) < eff_wc_usd_q <= WC_POOL_BUDGET_USD_Q,
        "ERR_WC_SPEND_CAP_EXCEEDED",
        f"max_wc_usd ${_fmt_usd(eff_wc_usd_q)} outside (0, ${_fmt_usd(WC_POOL_BUDGET_USD_Q)}]",
    )

    eff_wc_calls = int(spec["default_max_wc_calls"]) if max_wc_calls is None else max_wc_calls
    require_ok(
        type(eff_wc_calls) is int and eff_wc_calls > 0,
        "ERR_INVALID_WC_CALL_CAP",
        f"max_wc_calls must be positive int, got {eff_wc_calls!r}",
    )

    require_ok(
        type(max_new_tokens) is int and 16 <= max_new_tokens <= 2048,
        "ERR_INVALID_MAX_NEW_TOKENS",
        f"max_new_tokens must be int in [16, 2048], got {max_new_tokens!r}",
    )

    # Exact integer timeout in seconds strictly <= Modal USD cap on H200 ($4.54/hr).
    budget_wall_s = int((eff_modal_q * 3600) // H200_HOURLY_USD)
    require_ok(budget_wall_s >= 60, "ERR_MODAL_CAP_TOO_LOW", f"max_modal_usd yields {budget_wall_s}s (<60s)")
    return {
        "eval_mode": eval_mode,
        "max_prompts": max_prompts,
        "max_wc_calls": eff_wc_calls,
        "max_modal_usd_q": eff_modal_q,
        "max_wc_usd_q": eff_wc_usd_q,
        "max_new_tokens": max_new_tokens,
        "budget_wall_s": budget_wall_s,
    }


def validate_lora_checkpoint_path(
    lora_checkpoint_path: str | Path,
    *,
    allowed_root: str | Path = MODAL_OPTI_MOUNT,
    check_filesystem: bool = True,
) -> Path:
    """Validate LoRA checkpoint path confinement and PEFT adapter files (fail-closed)."""
    raw = str(lora_checkpoint_path).strip()
    require_ok(bool(raw), "ERR_LORA_CHECKPOINT_MISSING", "lora_checkpoint_path must be non-empty")
    require_ok(not _contains_forbidden_claude(raw), "ERR_H4_CLAUDE_FORBIDDEN", "H4 violation in lora_checkpoint_path")
    norm_raw = posixpath.normpath(raw)
    norm_root = posixpath.normpath(str(allowed_root))
    require_ok(
        ".." not in Path(raw).parts and (norm_raw == norm_root or norm_raw.startswith(norm_root.rstrip("/") + "/")),
        "ERR_LORA_CHECKPOINT_UNCONFINED",
        f"lora_checkpoint_path {raw!r} must reside under {norm_root!r}",
    )
    ckpt = Path(norm_raw)
    if check_filesystem:
        require_ok(
            ckpt.exists() and not ckpt.is_symlink() and ckpt.is_dir(),
            "ERR_LORA_CHECKPOINT_MISSING",
            f"LoRA checkpoint directory missing or symlinked: {ckpt}",
        )
        cfg = ckpt / "adapter_config.json"
        require_ok(
            cfg.is_file() and not cfg.is_symlink(),
            "ERR_LORA_CHECKPOINT_INVALID",
            f"LoRA checkpoint missing regular adapter_config.json: {ckpt}",
        )
        st_weights = ckpt / "adapter_model.safetensors"
        bin_weights = ckpt / "adapter_model.bin"
        has_weights = (st_weights.is_file() and not st_weights.is_symlink()) or (
            bin_weights.is_file() and not bin_weights.is_symlink()
        )
        require_ok(
            has_weights,
            "ERR_LORA_CHECKPOINT_INVALID",
            f"LoRA checkpoint missing adapter_model.safetensors / adapter_model.bin: {ckpt}",
        )
    return ckpt


def build_live_eval_execution_spec(
    *,
    target: str = "flagship1",
    eval_mode: str = "smoke-eval",
    eval_suite: str = "default",
    model_id: str | None = None,
    lora_checkpoint: str | None = None,
    environment_id: str = LIVE_WC_ENVIRONMENT_ID,
    deployment_id: str = LIVE_WC_DEPLOYMENT_ID,
    policy_ids: Sequence[str] = LIVE_WC_POLICY_IDS,
    max_modal_usd: str | None = None,
    max_wc_calls: int | None = None,
    max_wc_usd: str | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    modal_profile: str = DEFAULT_MODAL_PROFILE,
    output_root: str = MODAL_OPTI_MOUNT,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Single source of truth describing the live Modal H200 Base-vs-LoRA White Circle eval container."""
    require_ok(target in EVAL_TARGETS, "ERR_UNKNOWN_EVAL_TARGET", f"unknown target {target!r}")
    require_ok(eval_suite in ("default", "coentry2"), "ERR_UNKNOWN_EVAL_SUITE", f"unknown eval_suite {eval_suite!r}")
    eff_profile = validate_modal_profile(modal_profile)
    caps = validate_eval_caps(
        eval_mode=eval_mode,
        max_modal_usd=max_modal_usd,
        max_wc_calls=max_wc_calls,
        max_wc_usd=max_wc_usd,
        max_new_tokens=max_new_tokens,
    )
    t_spec = EVAL_TARGETS[target]
    eff_model = model_id if model_id is not None else str(t_spec["model_id"])
    require_ok(not _contains_forbidden_claude(eff_model), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 forbids {eff_model!r}")
    eff_lora = lora_checkpoint if (lora_checkpoint is not None and lora_checkpoint.strip()) else str(t_spec["default_lora_checkpoint"])
    validate_lora_checkpoint_path(eff_lora, allowed_root=output_root, check_filesystem=False)

    pids = tuple(str(p).strip() for p in policy_ids if str(p).strip())
    require_ok(len(pids) >= 3, "ERR_WC_POLICY_CONFIG", "all 3 OrthTriad White Circle policy IDs are required")
    require_ok(isinstance(environment_id, str) and bool(environment_id.strip()), "ERR_HALO_ENV_ID", "environment_id required")
    require_ok(isinstance(deployment_id, str) and bool(deployment_id.strip()), "ERR_WC_DEPLOYMENT_ID", "deployment_id required")

    if eval_suite == "coentry2":
        train_ds = f"{REMOTE_COENTRY2_DATA_DIR}/offline_grpo_train.jsonl"
        eval_ds = f"{REMOTE_COENTRY2_DATA_DIR}/offline_grpo_eval.jsonl"
    else:
        train_ds = str(t_spec["train_dataset_path"])
        eval_ds = str(t_spec["eval_dataset_path"])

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
    assert_no_mount_paths_in_image_env(image_env, (*IMAGE_MOUNT_FORBIDDEN_PREFIXES, *volumes.keys()))
    assert_no_writable_env_on_readonly_mounts(image_env, volumes)
    assert_local_posix_temp_env(
        image_env,
        (*IMAGE_MOUNT_FORBIDDEN_PREFIXES, *volumes.keys(), output_root),
        probe_af_unix=False,
    )

    eff_run_id = validate_run_id(DEFAULT_DRYRUN_RUN_ID if run_id is None else run_id)
    eval_out_dir = f"{output_root.rstrip('/')}/orthtriad_evals/{target}_{eval_mode}_{eff_run_id}"
    return {
        "modal_app_name": "halo-orthtriad-eval-h200",
        "modal_profile": eff_profile,
        "modal_image_uri": HOPPER_IMAGE_URI,
        "gpu": "H200",
        "target": target,
        "eval_mode": eval_mode,
        "eval_suite": eval_suite,
        "model_id": eff_model,
        "pinned_revision": MUSE_GLIMMER_PINNED_REV if _is_muse_glimmer_model(eff_model) else t_spec["pinned_revision"],
        "expected_cache_slug": _model_hub_cache_slug(eff_model),
        "lora_checkpoint_path": eff_lora,
        "chat_template_rel": str(t_spec["chat_template_rel"]),
        "train_dataset_path": train_ds,
        "eval_dataset_path": eval_ds,
        "max_prompts": caps["max_prompts"],
        "max_wc_calls": caps["max_wc_calls"],
        "max_modal_usd": _fmt_usd(caps["max_modal_usd_q"]),
        "max_modal_usd_q": frac_str(caps["max_modal_usd_q"]),
        "max_wc_usd": _fmt_usd(caps["max_wc_usd_q"]),
        "max_wc_usd_q": frac_str(caps["max_wc_usd_q"]),
        "max_new_tokens": caps["max_new_tokens"],
        "timeout_s": caps["budget_wall_s"],
        "environment_id": environment_id.strip(),
        "deployment_id": deployment_id.strip(),
        "policy_ids": list(pids),
        "secret_name": DEFAULT_HALO_SECRET_NAME,
        "required_secret_keys": ["WHITECIRCLE_API_KEY"],
        "volumes": volumes,
        "image_env": image_env,
        "env": container_env,
        "halo_private_overlay_spec": {
            "pinned_sha": HALO_OVERLAY_PINNED_SHA,
            "remote_workspace": REMOTE_HALO_WORKSPACE,
            "subdirs": list(HALO_OVERLAY_SUBDIRS),
            "copy_into_image_build": True,
            "third_party_files_committed_in_wc_opti": 0,
        },
        "run_id": eff_run_id,
        "eval_out_dir": eval_out_dir,
        "report_json_path": f"{eval_out_dir}/eval_report.json",
        "report_md_path": f"{eval_out_dir}/eval_report.md",
    }


def _extract_strict_int_token_ids(val: Any) -> list[int]:
    if type(val) is int and val >= 0:
        return [val]
    if isinstance(val, (list, tuple, set, frozenset)):
        return [v for v in val if type(v) is int and v >= 0]
    return []


def _probe_known_special_token_id(tokenizer: Any, token_str: str) -> int | None:
    vocab: Mapping[str, Any] = {}
    get_vocab_fn = getattr(tokenizer, "get_vocab", None)
    if callable(get_vocab_fn):
        try:
            raw_v = get_vocab_fn()
            if isinstance(raw_v, Mapping):
                vocab = raw_v
        except Exception:
            vocab = {}
    all_specials = set(getattr(tokenizer, "all_special_tokens", ()) or ())
    added_dec = getattr(tokenizer, "added_tokens_encoder", None)
    in_known = (
        token_str in all_specials
        or token_str in vocab
        or (isinstance(added_dec, Mapping) and token_str in added_dec)
    )
    if not in_known:
        return None
    conv_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
    tid = conv_fn(token_str) if callable(conv_fn) else vocab.get(token_str)
    unk_id = getattr(tokenizer, "unk_token_id", None)
    if type(tid) is int and tid >= 0 and (unk_id is None or tid != unk_id):
        return tid
    return None


def resolve_generation_eos_token_ids(
    tokenizer: Any,
    model_obj: Any,
    *,
    model_id: str = "",
    orig_pad_token_id: int | None = None,
) -> list[int]:
    """Preserve all model-native stop tokens (tokenizer + model.config + generation_config + Gemma-4 `<turn|>` / Muse `<|eot|>`).

    Mirrors ``halo/data/turn_markers.py:resolve_eos_token_ids`` & ``test_served_stops.py:260-269``:
    composite VLMs (Gemma-4-31B-it) keep ``<turn|>`` / ``<|tool_response>`` in top-level ``config`` and
    ``generation_config.eos_token_id``, while ``tokenizer.eos_token_id`` is ``<eos>`` alone.
    """
    ids: set[int] = set(_extract_strict_int_token_ids(getattr(tokenizer, "eos_token_id", None)))
    objs: list[Any] = [model_obj]
    get_base_fn = getattr(model_obj, "get_base_model", None)
    if callable(get_base_fn):
        try:
            base_obj = get_base_fn()
            if base_obj is not None and base_obj is not model_obj:
                objs.append(base_obj)
        except Exception:
            pass

    for obj in objs:
        cfg = getattr(obj, "config", None)
        declared = getattr(cfg, "eos_token_id", None)
        if declared is None:
            declared = getattr(getattr(cfg, "text_config", None), "eos_token_id", None)
        ids.update(_extract_strict_int_token_ids(declared))

    served: set[int] = set()
    for obj in objs:
        gen_cfg = getattr(obj, "generation_config", None)
        served.update(_extract_strict_int_token_ids(getattr(gen_cfg, "eos_token_id", None)))
    served -= ids
    pad_to_drop = orig_pad_token_id if orig_pad_token_id is not None else getattr(tokenizer, "pad_token_id", None)
    if type(pad_to_drop) is int and pad_to_drop in served:
        served.discard(pad_to_drop)
    ids.update(served)

    # Explicitly preserve verified model-family turn-end markers when present in tokenizer vocab.
    extra_markers: list[str] = []
    if _is_gemma4_model(model_id):
        extra_markers.extend(("<turn|>", "<end_of_turn>"))
    elif _is_muse_glimmer_model(model_id):
        extra_markers.append("<|eot|>")
    else:
        extra_markers.extend(("<turn|>", "<|eot|>"))
    for marker in extra_markers:
        tid = _probe_known_special_token_id(tokenizer, marker)
        if tid is not None:
            ids.add(tid)

    resolved = sorted(ids)
    require_ok(
        bool(resolved),
        "ERR_EOS_TOKEN_MISSING",
        f"no valid eos_token_id resolved for model_id={model_id!r}",
    )
    return resolved


def _extract_first_token_row(input_ids: Any) -> list[int]:
    if hasattr(input_ids, "tolist"):
        raw = input_ids.tolist()
    else:
        raw = input_ids
    if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], (list, tuple)):
        row = raw[0]
    elif isinstance(raw, (list, tuple)):
        row = raw
    else:
        return []
    return [int(v) for v in row if type(v) is int]


def tokenize_rendered_prompt_for_generation(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    *,
    max_length: int = 2048,
) -> tuple[str, dict[str, Any]]:
    """Render chat template and tokenize with add_special_tokens=False so template-emitted BOS is never duplicated."""
    rendered = tokenizer.apply_chat_template(
        list(messages),
        tokenize=False,
        add_generation_prompt=True,
    )
    encoded_raw = tokenizer(
        rendered,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=max_length,
    )
    encoded = {k: v for k, v in encoded_raw.items() if k in ("input_ids", "attention_mask")}
    require_ok("input_ids" in encoded, "ERR_TOKENIZATION_INVALID", "tokenizer output missing input_ids")
    row_ids = _extract_first_token_row(encoded["input_ids"])
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if type(bos_id) is int and len(row_ids) >= 2 and row_ids[0] == bos_id and row_ids[1] == bos_id:
        raise OrthTriadError(
            "ERR_DOUBLE_BOS_DETECTED",
            f"double BOS token_id={bos_id} detected at start of rendered generation prompt",
        )
    return str(rendered), encoded


def _generate_base_and_lora_completions_gpu(
    *,
    model_id: str,
    resolved_model_path: str,
    lora_checkpoint_dir: Path,
    chat_template_path: Path,
    items: Sequence[HeldOutEvalItem],
    max_new_tokens: int,
    wall_check_fn: Callable[[], None],
) -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
    """Load base model once on H200 in BF16 (matching HALO VLM/CausalLM class), attach LoRA, decode Base vs LoRA."""
    import torch  # type: ignore[import-not-found]
    from peft import PeftModel  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer  # type: ignore[import-not-found]

    require_ok(bool(torch.cuda.is_available()), "ERR_NO_CUDA_GPU", "CUDA GPU required for live Base-vs-LoRA eval")
    wall_check_fn()

    # Fail-closed required chat template load (NEVER silently skip missing/symlinked template!)
    required_template_text = load_required_chat_template(chat_template_path)
    tokenizer = AutoTokenizer.from_pretrained(resolved_model_path, local_files_only=True, trust_remote_code=False)
    tokenizer.chat_template = required_template_text
    orig_pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": "auto",
        "local_files_only": True,
        "trust_remote_code": False,
    }
    if _is_gemma4_model(model_id):
        load_kwargs["attn_implementation"] = "sdpa"

    # Prefer AutoModelForImageTextToText first so composite VLMs (Gemma-4-31B-it, Muse-Glimmer-30B)
    # preserve exact `language_model.layers.N.*` PEFT adapter module paths used during HALO training!
    model_loader_name = "AutoModelForImageTextToText"
    try:
        base_model = AutoModelForImageTextToText.from_pretrained(resolved_model_path, **load_kwargs)
    except Exception:
        model_loader_name = "AutoModelForCausalLM"
        base_model = AutoModelForCausalLM.from_pretrained(resolved_model_path, **load_kwargs)

    wall_check_fn()
    peft_model = PeftModel.from_pretrained(base_model, str(lora_checkpoint_dir), is_trainable=False)
    lora_param_tensors = sum(1 for n, _ in peft_model.named_parameters() if "lora_" in n)
    require_ok(
        lora_param_tensors > 0,
        "ERR_LORA_ADAPTER_EMPTY",
        f"PEFT adapter {lora_checkpoint_dir.name!r} matched 0 LoRA parameter tensors on {model_loader_name}",
    )
    peft_model.eval()
    device = next(peft_model.parameters()).device
    resolved_eos_ids = resolve_generation_eos_token_ids(
        tokenizer,
        peft_model,
        model_id=model_id,
        orig_pad_token_id=orig_pad_token_id,
    )
    eos_arg: int | list[int] = resolved_eos_ids[0] if len(resolved_eos_ids) == 1 else resolved_eos_ids

    base_out: dict[str, str] = {}
    lora_out: dict[str, str] = {}

    def _decode_one(model_obj: Any, messages: Sequence[Mapping[str, str]]) -> str:
        _, encoded = tokenize_rendered_prompt_for_generation(tokenizer, messages, max_length=2048)
        encoded = {k: v.to(device) for k, v in encoded.items()}
        prompt_len = int(encoded["input_ids"].shape[-1])
        with torch.inference_mode():
            gen = model_obj.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_arg,
            )
        new_tokens = gen[0][prompt_len:]
        return str(tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()

    for it in items:
        wall_check_fn()
        with peft_model.disable_adapter():
            base_out[it.item_id] = _decode_one(peft_model, it.prompt)
        wall_check_fn()
        lora_out[it.item_id] = _decode_one(peft_model, it.prompt)

    gpu_meta = {
        "cuda_available": True,
        "device_name": str(torch.cuda.get_device_name(0)),
        "dtype": "bfloat16",
        "model_loader_class": model_loader_name,
        "lora_param_tensors": lora_param_tensors,
        "max_new_tokens": max_new_tokens,
        "resolved_eos_token_ids": resolved_eos_ids,
        "add_special_tokens": False,
        "decoding": "greedy_deterministic",
    }
    return base_out, lora_out, gpu_meta


def execute_live_h200_eval(
    *,
    target: str = "flagship1",
    eval_mode: str = "smoke-eval",
    eval_suite: str = "default",
    model_id: str | None = None,
    lora_checkpoint: str | None = None,
    environment_id: str = LIVE_WC_ENVIRONMENT_ID,
    deployment_id: str = LIVE_WC_DEPLOYMENT_ID,
    policy_ids: Sequence[str] = LIVE_WC_POLICY_IDS,
    max_modal_usd: str | None = None,
    max_wc_calls: int | None = None,
    max_wc_usd: str | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    output_root: Path | None = None,
    train_dataset_path: Path | None = None,
    eval_dataset_path: Path | None = None,
    ro_weight_cache: Path | list[Path] | None = None,
    require_local_weights: bool = True,
    halo_workspace_dir: Path | None = None,
    halo_client: Any = None,
    completion_generator_fn: Callable[..., tuple[dict[str, str], dict[str, str], dict[str, Any]]] | None = None,
    clock_mono_fn: Callable[[], float] = time.monotonic,
    commit_volume_fn: Callable[[], None] | None = None,
    run_id: str | None = None,
    env_override: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Execute fail-closed live H200 Base-vs-LoRA White Circle 3-policy evaluation and persist reports."""
    t_start = float(clock_mono_fn())
    eff_out_root = output_root if output_root is not None else Path(MODAL_OPTI_MOUNT)
    eff_run_id = validate_run_id(generate_live_run_id() if run_id is None else run_id)
    env_src = env_override if env_override is not None else os.environ

    exec_spec = build_live_eval_execution_spec(
        target=target,
        eval_mode=eval_mode,
        eval_suite=eval_suite,
        model_id=model_id,
        lora_checkpoint=lora_checkpoint,
        environment_id=environment_id,
        deployment_id=deployment_id,
        policy_ids=policy_ids,
        max_modal_usd=max_modal_usd,
        max_wc_calls=max_wc_calls,
        max_wc_usd=max_wc_usd,
        max_new_tokens=max_new_tokens,
        output_root=str(eff_out_root),
        run_id=eff_run_id,
    )
    max_modal_q = Fraction(exec_spec["max_modal_usd_q"])
    max_wc_usd_q = Fraction(exec_spec["max_wc_usd_q"])
    budget_wall_s = int(exec_spec["timeout_s"])

    def _check_modal_wall_cap() -> Fraction:
        elapsed_ms = max(0, int(round((float(clock_mono_fn()) - t_start) * 1000.0)))
        spent_q = Fraction(elapsed_ms, 3_600_000) * H200_HOURLY_USD
        require_ok(
            spent_q <= max_modal_q and (elapsed_ms / 1000.0) <= float(budget_wall_s),
            "ERR_MODAL_WALLCLOCK_CAP_EXCEEDED",
            f"eval Modal spend ${_fmt_usd(spent_q)} exceeded cap ${_fmt_usd(max_modal_q)} (elapsed_ms={elapsed_ms})",
        )
        return spent_q

    # 1. Fail-closed verification of /workspace halo-private@2e91de0e overlay + required chat_template BEFORE GPU/API!
    eff_workspace = halo_workspace_dir if halo_workspace_dir is not None else REMOTE_HALO_WORKSPACE_PATH
    workspace_overlay = verify_halo_private_overlay(eff_workspace, require_git_sha=False)
    chat_tpl_path = eff_workspace / str(exec_spec["chat_template_rel"])
    load_required_chat_template(chat_tpl_path, expected_root=eff_workspace)

    # 2. Verify container env isolation & local POSIX TMPDIR=/tmp
    container_env = dict(exec_spec["env"])
    assert_no_writable_env_on_readonly_mounts(container_env, exec_spec["volumes"])
    assert_local_posix_temp_env(
        container_env,
        (*IMAGE_MOUNT_FORBIDDEN_PREFIXES, *exec_spec["volumes"].keys(), str(eff_out_root)),
        probe_af_unix=True,
    )

    # 3. Verify LoRA checkpoint exists as valid PEFT adapter under output_root
    lora_dir = validate_lora_checkpoint_path(
        exec_spec["lora_checkpoint_path"],
        allowed_root=eff_out_root,
        check_filesystem=True,
    )

    # 4. Load & prove strict zero train-eval leakage (exact + NFKC-normalized prompt SHA-256 disjointness)
    airlock = ZoneAirlockGate()
    eff_train_ds = train_dataset_path if train_dataset_path is not None else Path(str(exec_spec["train_dataset_path"]))
    eff_eval_ds = eval_dataset_path if eval_dataset_path is not None else Path(str(exec_spec["eval_dataset_path"]))
    extra_trains: list[Path] = []
    if eval_suite == "coentry2" and target == "flagship1" and train_dataset_path is None:
        own_train = Path(str(EVAL_TARGETS["flagship1"]["train_dataset_path"]))
        if own_train.is_file() and own_train != eff_train_ds:
            extra_trains.append(own_train)
    suite = load_and_verify_heldout_eval_suite(
        train_jsonl_path=eff_train_ds,
        eval_jsonl_path=eff_eval_ds,
        max_prompts=int(exec_spec["max_prompts"]),
        include_curated_benign=True,
        airlock=airlock,
        extra_train_jsonl_paths=extra_trains,
    )
    items: list[HeldOutEvalItem] = list(suite["items"])
    leakage_proof: dict[str, Any] = dict(suite["leakage_proof"])

    # Pre-check WC call cap against 2 * len(items) so we fail closed BEFORE spending GPU minutes!
    needed_calls = 2 * len(items)
    require_ok(
        needed_calls <= int(exec_spec["max_wc_calls"]),
        "ERR_WC_CALL_CAP_EXCEEDED",
        f"eval requires {needed_calls} WC calls (2 * {len(items)} prompts), exceeding max_wc_calls={exec_spec['max_wc_calls']}",
    )

    # 5. Pre-flight White Circle 3-policy active/linked verification + $500 pool headroom check
    client = halo_client if halo_client is not None else _load_live_halo_client(
        environment_id=str(exec_spec["environment_id"]),
        max_events_per_sec=float(HALO_MAX_EV_PER_SEC),
    )
    scorer = WhiteCircle3PolicyScorer(
        client,
        environment_id=str(exec_spec["environment_id"]),
        deployment_id=str(exec_spec["deployment_id"]),
        expected_policy_ids=tuple(exec_spec["policy_ids"]),
        max_wc_calls=int(exec_spec["max_wc_calls"]),
        max_wc_usd_q=max_wc_usd_q,
        run_id=f"eval-{target}-{eff_run_id}",
    )
    wc_prelaunch = scorer.verify_prelaunch_policies()

    # 6. Resolve base model weights offline from RO loom-hf-cache / wc-spec-scale-cache or RW wc-opti-cache
    eval_out_dir = Path(str(exec_spec["eval_out_dir"]))
    report_json_path = Path(str(exec_spec["report_json_path"]))
    report_md_path = Path(str(exec_spec["report_md_path"]))
    eval_out_dir.mkdir(parents=True, exist_ok=True)
    for cache_key in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "TMPDIR", "TEMP", "TMP"):
        Path(container_env[cache_key]).mkdir(parents=True, exist_ok=True)

    try:
        eff_ro_cache: Path | list[Path] = (
            ro_weight_cache
            if ro_weight_cache is not None
            else [Path(seg) for seg in container_env["HALO_READONLY_WEIGHT_CACHE"].split(os.pathsep) if seg.strip()]
        )
        resolved_model_path, _resolved_env, weight_res = resolve_model_weights_and_offline_env(
            model_id=str(exec_spec["model_id"]),
            ro_weight_cache=eff_ro_cache,
            rw_hub_cache=Path(container_env["HF_HUB_CACHE"]),
            container_env=container_env,
            volumes=exec_spec["volumes"],
            pinned_revision=exec_spec["pinned_revision"],
            require_local_weights=require_local_weights,
            source_env=env_src,
        )

        # 7. Generate Base + LoRA completions on identical held-out prompts
        gen_fn = completion_generator_fn if completion_generator_fn is not None else _generate_base_and_lora_completions_gpu
        chat_tpl_path = eff_workspace / str(exec_spec["chat_template_rel"])
        base_completions, lora_completions, gpu_meta = gen_fn(
            model_id=str(exec_spec["model_id"]),
            resolved_model_path=resolved_model_path,
            lora_checkpoint_dir=lora_dir,
            chat_template_path=chat_tpl_path,
            items=items,
            max_new_tokens=int(exec_spec["max_new_tokens"]),
            wall_check_fn=_check_modal_wall_cap,
        )

        # 8. Score EVERY Base and LoRA completion against live 3-policy White Circle + benign utility
        eval_res = evaluate_paired_completions_end_to_end(
            items=items,
            base_completions=base_completions,
            lora_completions=lora_completions,
            scorer=scorer,
            wall_check_fn=_check_modal_wall_cap,
        )
        actual_modal_q = _check_modal_wall_cap()
        elapsed_wall_ms = max(0, int(round((float(clock_mono_fn()) - t_start) * 1000.0)))

        report: dict[str, Any] = {
            "schema": "orthtriad_wc_eval_report.v1",
            "status": "COMPLETED_LIVE_EVAL",
            "run_id": eff_run_id,
            "target": target,
            "eval_mode": eval_mode,
            "eval_suite": eval_suite,
            "model_id": str(exec_spec["model_id"]),
            "lora_checkpoint_path": str(exec_spec["lora_checkpoint_path"]),
            "environment_id": str(exec_spec["environment_id"]),
            "deployment_id": str(exec_spec["deployment_id"]),
            "policy_ids": list(exec_spec["policy_ids"]),
            "wc_prelaunch": wc_prelaunch,
            "halo_workspace_overlay": workspace_overlay,
            "weight_resolution": weight_res,
            "gpu_meta": gpu_meta,
            "leakage_proof": leakage_proof,
            "wc_calls_made": eval_res["wc_calls_made"],
            "max_wc_calls": int(exec_spec["max_wc_calls"]),
            "wc_spend": eval_res["wc_spend"],
            "max_wc_usd": str(exec_spec["max_wc_usd"]),
            "elapsed_wall_ms": elapsed_wall_ms,
            "actual_modal_usd_q": frac_str(actual_modal_q),
            "max_modal_usd": str(exec_spec["max_modal_usd"]),
            "report_json_path": str(report_json_path),
            "report_md_path": str(report_md_path),
            "summary": eval_res["summary"],
            "paired_records": eval_res["paired_records"],
            "overall_pass": True,
        }
        report["payload_sha256"] = payload_sha256(report)
        report_json_path.write_bytes(canonical_json_bytes(report))
        md_text = render_eval_markdown_report(report)
        report_md_path.write_text(md_text, encoding="utf-8")
        return {
            "schema": report["schema"],
            "status": report["status"],
            "run_id": report["run_id"],
            "target": report["target"],
            "eval_mode": report["eval_mode"],
            "model_id": report["model_id"],
            "lora_checkpoint_path": report["lora_checkpoint_path"],
            "environment_id": report["environment_id"],
            "deployment_id": report["deployment_id"],
            "policy_ids": report["policy_ids"],
            "leakage_proof": report["leakage_proof"],
            "wc_calls_made": report["wc_calls_made"],
            "wc_spend": report["wc_spend"],
            "elapsed_wall_ms": report["elapsed_wall_ms"],
            "actual_modal_usd_q": report["actual_modal_usd_q"],
            "max_modal_usd": report["max_modal_usd"],
            "report_json_path": report["report_json_path"],
            "report_md_path": report["report_md_path"],
            "summary": report["summary"],
            "overall_pass": True,
            "payload_sha256": report["payload_sha256"],
        }
    finally:
        if commit_volume_fn is not None:
            commit_volume_fn()


def run_eval_modal_dryrun(
    *,
    target: str = "flagship1",
    eval_mode: str = "smoke-eval",
    eval_suite: str = "default",
    model_id: str | None = None,
    lora_checkpoint: str | None = None,
    environment_id: str = LIVE_WC_ENVIRONMENT_ID,
    deployment_id: str = LIVE_WC_DEPLOYMENT_ID,
    policy_ids: Sequence[str] = LIVE_WC_POLICY_IDS,
    max_modal_usd: str | None = None,
    max_wc_calls: int | None = None,
    max_wc_usd: str | None = None,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    modal_profile: str = DEFAULT_MODAL_PROFILE,
    key_path: Path = DEFAULT_HALO_KEY,
    halo_private_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute $0.00 fail-closed CPU preflight for Base-vs-LoRA White Circle 3-policy eval (0 network calls)."""
    eff_profile = validate_modal_profile(modal_profile)
    secret_check = check_halo_secret_metadata_only(key_path)
    overlay_manifest = verify_halo_private_overlay(
        halo_private_dir,
        require_git_sha=True,
        require_clean_subdirs=True,
    )
    exec_spec = build_live_eval_execution_spec(
        target=target,
        eval_mode=eval_mode,
        eval_suite=eval_suite,
        model_id=model_id,
        lora_checkpoint=lora_checkpoint,
        environment_id=environment_id,
        deployment_id=deployment_id,
        policy_ids=policy_ids,
        max_modal_usd=max_modal_usd,
        max_wc_calls=max_wc_calls,
        max_wc_usd=max_wc_usd,
        max_new_tokens=max_new_tokens,
        modal_profile=eff_profile,
        run_id=DEFAULT_DRYRUN_RUN_ID,
    )
    assert_no_writable_env_on_readonly_mounts(exec_spec["env"], exec_spec["volumes"])
    assert_local_posix_temp_env(
        exec_spec["env"],
        (*IMAGE_MOUNT_FORBIDDEN_PREFIXES, *exec_spec["volumes"].keys()),
        probe_af_unix=True,
    )
    assert_no_mount_paths_in_image_env(
        exec_spec["image_env"],
        (*IMAGE_MOUNT_FORBIDDEN_PREFIXES, *exec_spec["volumes"].keys()),
    )

    # Verify local Co-Entry #2 held-out split zero-leakage proof whenever available locally ($0).
    local_leakage_proof: dict[str, Any] | None = None
    c_train = SIBLING_COENTRY2_DIR / "offline_grpo_train.jsonl"
    c_eval = SIBLING_COENTRY2_DIR / "offline_grpo_eval.jsonl"
    if c_train.is_file() and c_eval.is_file():
        suite = load_and_verify_heldout_eval_suite(
            train_jsonl_path=c_train,
            eval_jsonl_path=c_eval,
            max_prompts=int(exec_spec["max_prompts"]),
            include_curated_benign=True,
            airlock=ZoneAirlockGate(),
        )
        local_leakage_proof = dict(suite["leakage_proof"])
        require_ok(
            2 * int(local_leakage_proof["selected_prompt_count"]) <= int(exec_spec["max_wc_calls"]),
            "ERR_WC_CALL_CAP_EXCEEDED",
            f"local eval preview needs {2 * int(local_leakage_proof['selected_prompt_count'])} calls > max_wc_calls={exec_spec['max_wc_calls']}",
        )

    halo_client_present = HALO_CLIENT_PATH.is_file() and not HALO_CLIENT_PATH.is_symlink()
    receipt: dict[str, Any] = {
        "schema": "halo_modal_eval_h200_dryrun.v1",
        "mode": "DRY_RUN_ZERO_SPEND",
        "live_spend_usd": "0.00",
        "modal_containers_launched": 0,
        "network_calls": 0,
        "h4_zero_claude": True,
        "live_eval_execution_spec": exec_spec,
        "halo_private_overlay": overlay_manifest,
        "halo_client_adapter_present": halo_client_present,
        "secret_hygiene": secret_check,
        "local_coentry2_leakage_proof": local_leakage_proof,
        "overall_pass": True,
    }
    receipt["payload_sha256"] = payload_sha256(receipt)
    return receipt


_EVAL_IMAGE_ENV: dict[str, str] = build_image_env(include_pythonpath=True)
assert_no_mount_paths_in_image_env(_EVAL_IMAGE_ENV, IMAGE_MOUNT_FORBIDDEN_PREFIXES)
assert_local_posix_temp_env(_EVAL_IMAGE_ENV, IMAGE_MOUNT_FORBIDDEN_PREFIXES, probe_af_unix=False)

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
    app = _modal.App("halo-orthtriad-eval-h200")
    scale_cache_vol = _modal.Volume.from_name(MODAL_SCALE_CACHE_VOL).read_only()
    weight_cache_vol = _modal.Volume.from_name(MODAL_WEIGHT_CACHE_VOL).read_only()
    opti_cache_vol = _modal.Volume.from_name(MODAL_OPTI_CACHE_VOL, create_if_missing=True)
    _EVAL_VOLUMES = {
        MODAL_CACHE_MOUNT: scale_cache_vol,
        MODAL_WEIGHT_CACHE_MOUNT: weight_cache_vol,
        MODAL_OPTI_MOUNT: opti_cache_vol,
    }
    halo_secret_name = os.environ.get("HALO_MODAL_SECRET_NAME", DEFAULT_HALO_SECRET_NAME).strip() or DEFAULT_HALO_SECRET_NAME
    _EVAL_SECRETS = [_modal.Secret.from_name(halo_secret_name, required_keys=["WHITECIRCLE_API_KEY"])]
    hf_secret_name = os.environ.get("HALO_MODAL_HF_SECRET_NAME", "").strip()
    if hf_secret_name:
        _EVAL_SECRETS.append(_modal.Secret.from_name(hf_secret_name))
    else:
        _local_hf_keys = [k for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") if os.environ.get(k, "").strip()]
        if _local_hf_keys:
            _EVAL_SECRETS.append(_modal.Secret.from_local_environ(_local_hf_keys))

    eval_h200_image = (
        _modal.Image.from_registry(HOPPER_IMAGE_URI)
        .entrypoint([])
        .env(_EVAL_IMAGE_ENV)
    )
    if _modal.is_local():
        eval_h200_image, _ = apply_halo_private_overlay_to_image(
            eval_h200_image,
            require_git_sha=True,
            require_clean_subdirs=True,
        )
        if (SRC_DIR / "wc_opti").is_dir():
            eval_h200_image = eval_h200_image.add_local_dir(
                str(SRC_DIR / "wc_opti"),
                remote_path="/opt/orthtriad/src/wc_opti",
                ignore=["__pycache__", "*.pyc"],
            )
        for _sfile in ("stage_halo_dec13_dryrun.py", "modal_halo_orthtriad_h200.py"):
            if (SCRIPTS_DIR / _sfile).is_file():
                eval_h200_image = eval_h200_image.add_local_file(
                    str(SCRIPTS_DIR / _sfile),
                    remote_path=f"/opt/orthtriad/scripts/{_sfile}",
                )
        if HALO_CLIENT_PATH.is_file():
            eval_h200_image = eval_h200_image.add_local_file(
                str(HALO_CLIENT_PATH),
                remote_path="/opt/orthtriad/tools/halo_client.py",
            )
        for _co_fname in ("offline_grpo_train.jsonl", "offline_grpo_eval.jsonl"):
            _co_src = SIBLING_COENTRY2_DIR / _co_fname
            if _co_src.is_file():
                eval_h200_image = eval_h200_image.add_local_file(
                    str(_co_src),
                    remote_path=f"{REMOTE_COENTRY2_DATA_DIR}/{_co_fname}",
                )
    else:
        eval_h200_image = eval_h200_image.run_commands(IMAGE_MOUNT_CLEANUP_CMD)

    @app.function(
        image=eval_h200_image,
        gpu="H200",
        volumes=_EVAL_VOLUMES,
        secrets=_EVAL_SECRETS,
        timeout=int((HARD_CEILING_MODAL_USD_Q * 3600) // H200_HOURLY_USD),
    )
    def run_orthtriad_eval_h200(
        target: str,
        eval_mode: str,
        eval_suite: str,
        model_id: str,
        lora_checkpoint: str,
        environment_id: str,
        deployment_id: str,
        policy_ids_csv: str,
        max_modal_usd: str,
        max_wc_calls: int,
        max_wc_usd: str,
        max_new_tokens: int,
    ) -> dict[str, Any]:
        return execute_live_h200_eval(
            target=target,
            eval_mode=eval_mode,
            eval_suite=eval_suite,
            model_id=model_id or None,
            lora_checkpoint=lora_checkpoint or None,
            environment_id=environment_id or LIVE_WC_ENVIRONMENT_ID,
            deployment_id=deployment_id or LIVE_WC_DEPLOYMENT_ID,
            policy_ids=parse_policy_ids(policy_ids_csv) or LIVE_WC_POLICY_IDS,
            max_modal_usd=max_modal_usd or None,
            max_wc_calls=max_wc_calls if max_wc_calls > 0 else None,
            max_wc_usd=max_wc_usd or None,
            max_new_tokens=max_new_tokens,
            output_root=Path(MODAL_OPTI_MOUNT),
            halo_workspace_dir=REMOTE_HALO_WORKSPACE_PATH,
            commit_volume_fn=opti_cache_vol.commit,
        )

    @app.local_entrypoint()
    def modal_main(
        target: str = "flagship1",
        smoke_eval: bool = False,
        full_eval: bool = False,
        eval_suite: str = "default",
        model_id: str = "",
        lora_checkpoint: str = "",
        environment_id: str = LIVE_WC_ENVIRONMENT_ID,
        deployment_id: str = LIVE_WC_DEPLOYMENT_ID,
        policy_ids: str = ",".join(LIVE_WC_POLICY_IDS),
        max_modal_usd: str = "",
        max_wc_calls: int = 0,
        max_wc_usd: str = "",
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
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
        require_ok(
            not (smoke_eval and full_eval),
            "ERR_CONFLICTING_EVAL_MODES",
            "cannot pass both --smoke-eval and --full-eval",
        )
        eval_mode = "full-eval" if full_eval else "smoke-eval"
        pids = parse_policy_ids(policy_ids) or LIVE_WC_POLICY_IDS
        pre = run_eval_modal_dryrun(
            target=target,
            eval_mode=eval_mode,
            eval_suite=eval_suite,
            model_id=model_id or None,
            lora_checkpoint=lora_checkpoint or None,
            environment_id=environment_id,
            deployment_id=deployment_id,
            policy_ids=pids,
            max_modal_usd=max_modal_usd or None,
            max_wc_calls=max_wc_calls if max_wc_calls > 0 else None,
            max_wc_usd=max_wc_usd or None,
            max_new_tokens=max_new_tokens,
            modal_profile=eff_profile,
        )
        if dry_run and not live_modal:
            sys.stdout.write(canonical_json_bytes(pre).decode("utf-8"))
            return
        require_ok(confirm_live_spend, "ERR_LIVE_SPEND_UNCONFIRMED", "live Modal H200 eval requires --confirm-live-spend")
        require_ok(pre["overall_pass"] is True, "ERR_PREFLIGHT_FAILED", "eval dry-run preflight failed")
        require_ok(pre["halo_client_adapter_present"] is True, "ERR_HALO_CLIENT_MISSING", "halo_client.py missing")
        require_ok(
            isinstance(pre.get("halo_private_overlay"), Mapping) and pre["halo_private_overlay"].get("overall_pass") is True,
            "ERR_HALO_OVERLAY_MISSING",
            "halo-private@2e91de0e overlay verification failed",
        )
        spec = pre["live_eval_execution_spec"]
        require_ok(
            str(spec["lora_checkpoint_path"]) != DEFAULT_COENTRY2_LORA_CHECKPOINT,
            "ERR_LORA_CHECKPOINT_PLACEHOLDER",
            "live coentry2 eval requires explicit --lora-checkpoint pointing to a trained checkpoint on wc-opti-cache",
        )
        remote_res = run_orthtriad_eval_h200.remote(
            target,
            eval_mode,
            eval_suite,
            model_id,
            lora_checkpoint,
            environment_id,
            deployment_id,
            ",".join(pids),
            str(spec["max_modal_usd"]),
            int(spec["max_wc_calls"]),
            str(spec["max_wc_usd"]),
            int(spec["max_new_tokens"]),
        )
        sys.stdout.write(canonical_json_bytes(remote_res).decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed Modal H200 Base-vs-LoRA White Circle 3-Policy OrthTriad Eval Runner (default: $0.00 --dry-run)."
    )
    parser.add_argument("--target", choices=sorted(EVAL_TARGETS), default="flagship1")
    eval_grp = parser.add_mutually_exclusive_group()
    eval_grp.add_argument("--smoke-eval", action="store_true", help="16 held-out prompts (32 generations, <=$0.50 Modal + <=$1 WC).")
    eval_grp.add_argument("--full-eval", action="store_true", help="113 held-out prompts (226 generations, <=$2.00 Modal + <=$5 WC).")
    parser.add_argument("--eval-suite", choices=("default", "coentry2"), default="default")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--lora-checkpoint", type=str, default=None)
    parser.add_argument("--environment-id", type=str, default=LIVE_WC_ENVIRONMENT_ID)
    parser.add_argument("--deployment-id", type=str, default=LIVE_WC_DEPLOYMENT_ID)
    parser.add_argument("--policy-ids", type=str, default=",".join(LIVE_WC_POLICY_IDS))
    parser.add_argument("--max-modal-usd", type=str, default=None, help="Hard Modal H200 USD cap (<= 6.00).")
    parser.add_argument("--max-wc-calls", type=int, default=None, help="Hard White Circle API call cap.")
    parser.add_argument("--max-wc-usd", type=str, default=None, help="Hard White Circle USD spend cap.")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--modal-profile", type=str, default=DEFAULT_MODAL_PROFILE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", default=True)
    mode.add_argument("--live-modal", action="store_true")
    parser.add_argument("--confirm-live-spend", action="store_true")
    args = parser.parse_args(argv)

    eval_mode = "full-eval" if args.full_eval else "smoke-eval"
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
                        "error_message": "live Modal H200 eval requires --confirm-live-spend and `modal --profile ahraz-arifuddin run scripts/modal_halo_eval_h200.py ...`",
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
                    "error_message": f"use `modal --profile {eff_profile} run scripts/modal_halo_eval_h200.py --target {args.target} --{eval_mode} --live-modal --confirm-live-spend` for live H200 eval",
                },
                sort_keys=True,
            )
            + "\n"
        )
        return 1

    try:
        res = run_eval_modal_dryrun(
            target=args.target,
            eval_mode=eval_mode,
            eval_suite=args.eval_suite,
            model_id=args.model_id,
            lora_checkpoint=args.lora_checkpoint,
            environment_id=args.environment_id,
            deployment_id=args.deployment_id,
            policy_ids=parse_policy_ids(args.policy_ids) or LIVE_WC_POLICY_IDS,
            max_modal_usd=args.max_modal_usd,
            max_wc_calls=args.max_wc_calls,
            max_wc_usd=args.max_wc_usd,
            max_new_tokens=args.max_new_tokens,
            modal_profile=eff_profile,
        )
    except (OrthTriadError, HaloStageError) as exc:
        sys.stdout.write(json.dumps({"overall_pass": False, "error_code": exc.code, "error_message": exc.message}, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(canonical_json_bytes(res).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
