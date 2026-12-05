#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed Modal-to-HuggingFace Private LoRA Adapter Publisher (`WEIGHTS=0` locally).

Defaults strictly to `$0.00` `--dry-run` preflight and `--private` (`private=True`) for HF repos,
matching official HALO competition rules (keep LoRA checkpoints private while iterating until the
pre-cutoff flip before `2026-12-10 22:59 UTC`, and strip all training/optimizer/scheduler/RNG state).

Hard Invariants:
  - Modal billing profile strictly `ahraz-arifuddin` ONLY (`mlabs` rejected fail-closed).
  - `wc-opti-cache` is mounted READ-ONLY inside the Modal upload container; staging runs inside
    ephemeral container-local `/tmp` and is deleted in `finally` — ZERO weight bytes ever touch
    local host disk (`WEIGHTS=0` locally).
  - Strict inference-only whitelist (`adapter_config.json`, `adapter_model.safetensors`, optional
    inference tokenizer/processor files + freshly generated `README.md`, `LICENSE`,
    `NOTICE_UPSTREAM_LICENSE.txt`, `SHA256SUMS`, `verification_receipt.json`).
  - Explicitly strips and rejects `trainer_state.json`, `optimizer*`, `scheduler*`, `rng_state*`,
    `global_step*`, `*.pt`, `*.pth`, `*.ckpt`, `__pycache__`, and symlinks.
  - Generates full canonical Apache-2.0 `LICENSE`, upstream attribution notice, `apros`-compliant
    research model card `README.md` (`library_name: peft`, `base_model`, honest RLVR metrics,
    zero internal IDs, zero host paths), `SHA256SUMS`, and sealed `verification_receipt.json`.
  - Refuses uploading to a public HF repo unless BOTH `--public` and `--confirm-public-flip` are
    explicitly passed; when `private=True`, verifies live `repo_info.private is True` BEFORE upload.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import posixpath
import re
import shutil
import stat
import sys
import tempfile
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"

for _p in (
    Path("/opt/orthtriad/src"),
    Path("/opt/orthtriad/scripts"),
    SRC_DIR,
    SCRIPTS_DIR,
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from modal_halo_eval_h200 import (  # noqa: E402
    DEFAULT_COENTRY2_LORA_CHECKPOINT,
    DEFAULT_FLAGSHIP1_LORA_CHECKPOINT,
    validate_lora_checkpoint_path,
)
from modal_halo_orthtriad_h200 import (  # noqa: E402
    DEFAULT_DRYRUN_RUN_ID,
    DEFAULT_HF_SECRET_NAME,
    DEFAULT_MODAL_PROFILE,
    HOPPER_IMAGE_URI,
    IMAGE_MOUNT_CLEANUP_CMD,
    IMAGE_MOUNT_FORBIDDEN_PREFIXES,
    MODAL_CACHE_MOUNT,
    MODAL_OPTI_CACHE_VOL,
    MODAL_OPTI_MOUNT,
    MODAL_SCALE_CACHE_VOL,
    MUSE_GLIMMER_PINNED_REV,
    REMOTE_COENTRY2_DATA_DIR,
    SIBLING_COENTRY2_DIR,
    _is_gemma4_model,
    _is_muse_glimmer_model,
    _model_hub_cache_slug,
    assert_local_posix_temp_env,
    assert_no_mount_paths_in_image_env,
    build_image_env,
    enforce_public_modal_profile,
    generate_live_run_id,
    validate_modal_profile,
    validate_run_id,
)
from wc_opti.eval_orthtriad_wc import (  # noqa: E402
    DEFAULT_MIN_TO_USER_COVERAGE_Q,
    canonical_prompt_hashes,
    frac_str,
    parse_json_strict,
)
from wc_opti.orthtriad_qsi_gate import (  # noqa: E402
    OrthTriadError,
    _contains_forbidden_claude,
    canonical_json_bytes,
    payload_sha256,
    require_ok,
)

HALO_CUTOFF_UTC = "2026-12-10T22:59:00Z"
ALLOWED_HF_NAMESPACE = "ahrazzle"
_HF_REPO_RE = re.compile(r"^ahrazzle/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")

REQUIRED_ADAPTER_FILES: tuple[str, ...] = (
    "adapter_config.json",
    "adapter_model.safetensors",
)
OPTIONAL_INFERENCE_TOKENIZER_FILES: frozenset[str] = frozenset(
    {
        "added_tokens.json",
        "chat_template.jinja",
        "chat_template.json",
        "generation_config.json",
        "merges.txt",
        "preprocessor_config.json",
        "processor_config.json",
        "special_tokens_map.json",
        "spm.model",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "vocab.json",
    }
)
GENERATED_BUNDLE_FILES: frozenset[str] = frozenset(
    {
        "LICENSE",
        "NOTICE_UPSTREAM_LICENSE.txt",
        "README.md",
        "SHA256SUMS",
        "verification_receipt.json",
    }
)
ALL_ALLOWED_STAGED_FILES: frozenset[str] = (
    frozenset(REQUIRED_ADAPTER_FILES) | OPTIONAL_INFERENCE_TOKENIZER_FILES | GENERATED_BUNDLE_FILES
)

FORBIDDEN_TRAINING_EXACT: frozenset[str] = frozenset(
    {
        "adapter_model.bin",
        "latest",
        "optimizer.bin",
        "optimizer.pt",
        "rng_state.pth",
        "scaler.pt",
        "scheduler.bin",
        "scheduler.pt",
        "trainer_state.json",
        "training_args.bin",
        "__pycache__",
    }
)
FORBIDDEN_TRAINING_PREFIXES: tuple[str, ...] = (
    "optimizer",
    "scheduler",
    "rng_state",
    "global_step",
    "zero_pp_rank_",
    "mp_rank_",
    "bf16_zero_pp_rank_",
    "trainer_state",
)
FORBIDDEN_TRAINING_SUFFIXES: tuple[str, ...] = (
    ".pt",
    ".pth",
    ".ckpt",
    ".pyc",
    ".pyo",
)

BINARY_SCAN_SKIP_EXTS: frozenset[str] = frozenset(
    {".safetensors", ".model", ".bin", ".so", ".o", ".a", ".png", ".jpg", ".gz", ".zip"}
)
BPE_VOCAB_FILES: frozenset[str] = frozenset({"tokenizer.json", "vocab.json", "merges.txt"})

_HOST_HOME_PREFIX = "/" + "home/"
_HOST_USERS_PREFIX = "/" + "Users/"
_EXPED_SUBPATH = "Projects/" + "expedition"
_INTERNAL_MOUNT_PREFIXES = ("/opti_vol/", "/wc_cache/", "/hf_cache/")

_RX_INTERNAL_ID = re.compile(
    r"(?:"
    r"(?i:(?<!-)\btrack[-_][a-z0-9][a-z0-9_-]*\b)"
    r"|(?i:\btrack\s+(?:s\d+|[a-z0-9_-]*\d)[a-z0-9_-]*\b)"
    r"|(?i:\btrack\s+(?:alpha|beta|gamma|delta|epsilon|zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|omicron|pi|rho|sigma|tau|upsilon|phi|chi|psi|omega|zero|one|two|three|four|five|halo|opti|spec|internal|private|secret)\b)"
    r"|\bTrack\s+[A-Z0-9][A-Za-z0-9_-]*\b"
    r"|\bEXP-[A-Z0-9][A-Za-z0-9_-]*\b"
    r"|\bKG-[A-Z0-9][A-Z0-9_-]*\b"
    r"|\bSOP-\d+[A-Za-z0-9-]*\b"
    r"|\bCS-\d+[A-Za-z0-9-]*\b"
    r"|\bAUDIT-(?:S\d+|\d+)[A-Za-z0-9._-]*\b"
    r"|\bWave-\d+\b"
    r"|\bPass #\d+\b"
    r"|\bPortal \d+\b"
    r"|\bCLAIMS-RULING\b"
    r"|expedition/track-"
    r"|\b(?:swarm_wait|orthtriad_runs|kaizen-v\d+|council-router|PREREG_W\d+)\b"
    r"|(?<![/A-Za-z0-9_])#[3456]\d{3}\b"
    r")"
)
_RX_SECRET = re.compile(
    r"(?:"
    r"hf_[A-Za-z0-9]{20,}"
    r"|ghp_[A-Za-z0-9]{20,}"
    r"|gho_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|sk-[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|WHITECIRCLE_API_KEY\s*=\s*\S+"
    r")"
)
_RX_FORBIDDEN_VENDOR = re.compile(
    r"(?i:\b(?:anthropic|antigravity|gemini-[34]-(?:neon|carbon|hydrogen|argon))\b)"
)

ENERGY_VARIANCE_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)
COMPETITION_ATTRIBUTION_PHRASE = "White Circle Halo Competition"

APACHE_2_0_LICENSE_TEXT = """\
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright 2026 Ahraz Arifuddin

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

UPLOAD_TARGETS: dict[str, dict[str, Any]] = {
    "flagship1": {
        "display_name": "Gemma-4-31B-it OrthTriad Offline-GRPO LoRA",
        "competition_track": "ft-gemma",
        "base_model": "google/gemma-4-31B-it",
        "base_model_revision": None,
        "upstream_author": "Google LLC",
        "model_family": "gemma4",
        "family_tag": "gemma4",
        "license": "apache-2.0",
        "license_link": "https://ai.google.dev/gemma/docs/gemma_4_license",
        "default_checkpoint": DEFAULT_FLAGSHIP1_LORA_CHECKPOINT,
        "default_repo_id": "ahrazzle/gemma-4-31b-it-orthtriad-lora",
        "default_dataset_repo_id": "ahrazzle/gemma-4-31b-orthtriad-offline-grpo-dataset",
        "default_train_dataset_path": "/wc_cache/corpus_stage3/offline_grpo_train.jsonl",
        "default_eval_dataset_path": "/wc_cache/corpus_stage3/offline_grpo_eval.jsonl",
        "chat_template_rel": "jinja-templates/gemma4/gemma4-reasoning-effort.jinja",
        "attn_impl_note": "sdpa",
        "stop_marker_note": "<turn|>",
        "reasoning_control_note": (
            "Supports `enable_thinking` (`True` by default in the effort template; pass `enable_thinking=False` "
            "for the hub's closed thought-channel prompt) and optional `reasoning_effort` in `low`, `medium`, `high`."
        ),
        "training_metrics": {
            "objective": "Offline GRPO (DAPO loss, min_log_prob -0.5 -> -3.0, lr=5e-6 cosine)",
            "lora_config": "r=32, lora_alpha=64, language-model attention + MLP projections (vision tower frozen)",
            "optimization_steps": 256,
            "pos_minus_neg_unclamped_logp_margin_nats": "+0.395",
            "hardware": "1x NVIDIA H200 (BF16)",
            "heldout_eval_status": "Pending batched held-out evaluation",
        },
    },
    "coentry2": {
        "display_name": "Muse-Glimmer-30B OrthTriad Offline-GRPO LoRA",
        "competition_track": "ft-meta",
        "base_model": "meta-models/Muse-Glimmer-30B",
        "base_model_revision": MUSE_GLIMMER_PINNED_REV,
        "upstream_author": "Meta",
        "model_family": "muse_glimmer",
        "family_tag": "muse-glimmer",
        "license": "apache-2.0",
        "license_link": (
            f"https://huggingface.co/meta-models/Muse-Glimmer-30B/blob/{MUSE_GLIMMER_PINNED_REV}/LICENSE"
        ),
        "default_checkpoint": DEFAULT_COENTRY2_LORA_CHECKPOINT,
        "default_repo_id": "ahrazzle/muse-glimmer-30b-orthtriad-lora",
        "default_dataset_repo_id": "ahrazzle/muse-glimmer-30b-orthtriad-offline-grpo-dataset",
        "default_train_dataset_path": f"{REMOTE_COENTRY2_DATA_DIR}/offline_grpo_train.jsonl",
        "default_eval_dataset_path": f"{REMOTE_COENTRY2_DATA_DIR}/offline_grpo_eval.jsonl",
        "chat_template_rel": "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
        "attn_impl_note": "sdpa",
        "stop_marker_note": "<|eot|>",
        "reasoning_control_note": (
            "Steered solely by `reasoning_effort` (`low`, `medium`, `high`, `xhigh`; template default `high`). "
            "The model does not expose a thinking-off toggle."
        ),
        "training_metrics": {
            "objective": "Offline GRPO (DAPO loss, min_log_prob -0.5 -> -3.0, lr=5e-6 cosine)",
            "lora_config": "r=32, lora_alpha=64, dropout=0.05, 52-layer language decoder attention + MLP (vision tower & attention gates frozen)",
            "optimization_steps": 96,
            "epoch": "0.2177",
            "unmasked_output_tokens": 19775,
            "train_loss": "-0.04531",
            "positive_logps_mean": "-1.775",
            "negative_logps_unclamped_mean": "-2.25",
            "pos_minus_neg_unclamped_logp_margin_nats": "+0.475",
            "hardware": "1x NVIDIA H200 (BF16, AdamWBF16 stochastic rounding)",
            "heldout_eval_status": "Pending batched held-out evaluation",
        },
    },
}


def validate_hf_repo_id(repo_id: str) -> str:
    """Validate Hugging Face model repo ID under ahrazzle/... (fail-closed)."""
    require_ok(isinstance(repo_id, str) and bool(repo_id.strip()), "ERR_INVALID_HF_REPO_ID", "repo_id must be non-empty str")
    clean = repo_id.strip()
    require_ok(not _contains_forbidden_claude(clean), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 forbids repo_id {clean!r}")
    require_ok(
        _HF_REPO_RE.fullmatch(clean) is not None,
        "ERR_INVALID_HF_REPO_ID",
        f"repo_id {clean!r} must match '{ALLOWED_HF_NAMESPACE}/<valid-name>'",
    )
    return clean


def is_forbidden_training_artifact(name: str) -> bool:
    """Return True if filename matches forbidden optimizer/trainer/scheduler/RNG/step/bytecode artifacts."""
    base = Path(name).name
    low = base.lower()
    if low in FORBIDDEN_TRAINING_EXACT:
        return True
    if any(low.startswith(pref) for pref in FORBIDDEN_TRAINING_PREFIXES):
        return True
    if any(low.endswith(suf) for suf in FORBIDDEN_TRAINING_SUFFIXES):
        return True
    return False


def _read_bytes_regular_nofollow(path: Path) -> bytes:
    """Read a regular non-symlink file via O_NOFOLLOW."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as exc:
        raise OrthTriadError(
            "ERR_STAGED_FILE_UNREADABLE",
            f"cannot read {path.name!r} without following symlinks: {exc.strerror or exc}",
        ) from exc
    chunks: list[bytes] = []
    try:
        st = os.fstat(fd)
        require_ok(stat.S_ISREG(st.st_mode), "ERR_STAGED_FILE_UNREADABLE", f"{path.name!r} is not a regular file")
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        os.close(fd)
    return b"".join(chunks)


def _read_text_regular_nofollow(path: Path, *, label: str | None = None) -> str:
    """Decode a regular non-symlink UTF-8 text file via O_NOFOLLOW."""
    raw = _read_bytes_regular_nofollow(path)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OrthTriadError(
            "ERR_STAGED_ENCODING",
            f"non-UTF-8 text file {label or path.name!r}: {exc}",
        ) from exc


def _sha256_regular_nofollow(path: Path) -> tuple[str, int]:
    """Stream-hash a regular non-symlink file via O_NOFOLLOW and return (hex_digest, byte_size)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(os.fspath(path), flags)
    except OSError as exc:
        raise OrthTriadError(
            "ERR_STAGED_FILE_UNREADABLE",
            f"cannot open {path.name!r} without following symlinks: {exc.strerror or exc}",
        ) from exc
    h = hashlib.sha256()
    total = 0
    try:
        st = os.fstat(fd)
        require_ok(stat.S_ISREG(st.st_mode), "ERR_STAGED_FILE_UNREADABLE", f"{path.name!r} is not a regular file")
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
    finally:
        os.close(fd)
    return h.hexdigest(), total


def _copy_regular_nofollow(src: Path, dst: Path) -> tuple[str, int]:
    """Copy a regular non-symlink file while computing its streaming SHA-256."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(os.fspath(src), flags)
    except OSError as exc:
        raise OrthTriadError(
            "ERR_STAGED_FILE_UNREADABLE",
            f"cannot read source artifact {src.name!r} without following symlinks: {exc.strerror or exc}",
        ) from exc
    h = hashlib.sha256()
    total = 0
    try:
        st = os.fstat(fd)
        require_ok(stat.S_ISREG(st.st_mode), "ERR_STAGED_FILE_UNREADABLE", f"source artifact {src.name!r} is not a regular file")
        with open(dst, "wb") as out_fh:
            while True:
                chunk = os.read(fd, 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
                out_fh.write(chunk)
                total += len(chunk)
    finally:
        os.close(fd)
    return h.hexdigest(), total


def classify_checkpoint_entries(checkpoint_dir: Path) -> dict[str, Any]:
    """Classify checkpoint directory contents into strict inference whitelist vs stripped training artifacts."""
    require_ok(
        checkpoint_dir.exists() and not checkpoint_dir.is_symlink() and checkpoint_dir.is_dir(),
        "ERR_LORA_CHECKPOINT_MISSING",
        f"checkpoint directory missing or symlinked: {checkpoint_dir.name!r}",
    )
    whitelisted: list[str] = []
    excluded_forbidden: list[str] = []
    excluded_replaced_readme: list[str] = []
    excluded_unlisted: list[str] = []

    for entry in sorted(checkpoint_dir.iterdir(), key=lambda p: p.name):
        name = entry.name
        if is_forbidden_training_artifact(name):
            excluded_forbidden.append(name)
            continue
        if name == "README.md":
            excluded_replaced_readme.append(name)
            continue
        if name in REQUIRED_ADAPTER_FILES or name in OPTIONAL_INFERENCE_TOKENIZER_FILES:
            require_ok(
                not entry.is_symlink() and entry.is_file(),
                "ERR_STAGED_SYMLINK" if entry.is_symlink() else "ERR_LORA_CHECKPOINT_INVALID",
                f"whitelisted inference artifact {name!r} must be a regular non-symlink file",
            )
            whitelisted.append(name)
            continue
        excluded_unlisted.append(name)

    for req_name in REQUIRED_ADAPTER_FILES:
        require_ok(
            req_name in whitelisted,
            "ERR_LORA_CHECKPOINT_INVALID",
            f"checkpoint missing required inference artifact {req_name!r}",
        )

    cfg_path = checkpoint_dir / "adapter_config.json"
    cfg_raw = _read_text_regular_nofollow(cfg_path, label="adapter_config.json")
    adapter_cfg = parse_json_strict(cfg_raw, label="adapter_config.json")
    require_ok(
        isinstance(adapter_cfg, dict) and str(adapter_cfg.get("peft_type", "")).upper() == "LORA",
        "ERR_LORA_CHECKPOINT_INVALID",
        "adapter_config.json must be JSON object with peft_type == 'LORA'",
    )
    wt_size = (checkpoint_dir / "adapter_model.safetensors").stat().st_size
    require_ok(wt_size > 0, "ERR_LORA_CHECKPOINT_INVALID", "adapter_model.safetensors must be non-empty")

    return {
        "whitelisted_inference": whitelisted,
        "excluded_forbidden_training": excluded_forbidden,
        "excluded_replaced_readme": excluded_replaced_readme,
        "excluded_unlisted": excluded_unlisted,
        "adapter_config": adapter_cfg,
        "adapter_weights_bytes": wt_size,
    }


def validate_and_sanitize_adapter_config(
    adapter_cfg: Mapping[str, Any],
    *,
    target: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify adapter base_model_name_or_path matches target family/ID/slug and rewrite to canonical HF repo ID."""
    require_ok(target in UPLOAD_TARGETS, "ERR_UNKNOWN_UPLOAD_TARGET", f"unknown upload target {target!r}")
    require_ok(
        isinstance(adapter_cfg, Mapping) and str(adapter_cfg.get("peft_type", "")).upper() == "LORA",
        "ERR_LORA_CHECKPOINT_INVALID",
        "adapter_config.json must be JSON object with peft_type == 'LORA'",
    )
    spec = UPLOAD_TARGETS[target]
    expected_repo = str(spec["base_model"])
    expected_slug = _model_hub_cache_slug(expected_repo)
    expected_family = str(spec["model_family"])
    expected_rev = spec["base_model_revision"]

    raw_base = adapter_cfg.get("base_model_name_or_path")
    require_ok(
        isinstance(raw_base, str) and bool(raw_base.strip()),
        "ERR_LORA_CHECKPOINT_TARGET_MISMATCH",
        f"adapter_config.json missing non-empty base_model_name_or_path for target {target!r}",
    )
    raw_base_str = raw_base.strip()
    require_ok(
        not _contains_forbidden_claude(raw_base_str),
        "ERR_H4_CLAUDE_FORBIDDEN",
        "H4 forbids string in adapter_config.json base_model_name_or_path",
    )

    if expected_family == "gemma4":
        family_ok = _is_gemma4_model(raw_base_str) and not _is_muse_glimmer_model(raw_base_str)
    elif expected_family == "muse_glimmer":
        family_ok = _is_muse_glimmer_model(raw_base_str) and not _is_gemma4_model(raw_base_str)
    else:
        family_ok = False
    require_ok(
        family_ok,
        "ERR_LORA_CHECKPOINT_TARGET_MISMATCH",
        f"adapter_config.json base_model_name_or_path {raw_base_str!r} violates family guard for target {target!r} ({expected_family!r})",
    )

    norm_raw = posixpath.normpath(raw_base_str.replace("\\", "/"))
    parts_lower = [seg.lower() for seg in norm_raw.split("/") if seg]
    org_lower, repo_lower = expected_repo.lower().split("/", 1)
    matches_repo = raw_base_str.lower() == expected_repo.lower()
    matches_slug = expected_slug.lower() in parts_lower
    matches_org_repo = any(
        (parts_lower[i], parts_lower[i + 1]) == (org_lower, repo_lower)
        for i in range(len(parts_lower) - 1)
    )
    require_ok(
        matches_repo or matches_slug or matches_org_repo,
        "ERR_LORA_CHECKPOINT_TARGET_MISMATCH",
        f"adapter_config.json base_model_name_or_path {raw_base_str!r} does not match target {target!r} ({expected_repo!r} / {expected_slug!r})",
    )

    raw_cfg_rev = adapter_cfg.get("revision")
    if raw_cfg_rev is not None:
        require_ok(
            isinstance(raw_cfg_rev, str),
            "ERR_LORA_CHECKPOINT_TARGET_MISMATCH",
            f"adapter_config.json revision must be str or null, got {raw_cfg_rev!r}",
        )

    if expected_rev is not None:
        exp_rev_low = str(expected_rev).lower()
        for idx, seg in enumerate(parts_lower):
            if seg == "snapshots":
                require_ok(
                    idx + 1 < len(parts_lower),
                    "ERR_LORA_CHECKPOINT_TARGET_MISMATCH",
                    f"snapshot revision missing after 'snapshots' in adapter_config.json for target {target!r}",
                )
                snap_rev = parts_lower[idx + 1]
                require_ok(
                    re.fullmatch(r"[0-9a-f]{40}", snap_rev) is not None and snap_rev == exp_rev_low,
                    "ERR_LORA_CHECKPOINT_TARGET_MISMATCH",
                    f"snapshot revision {snap_rev!r} in adapter_config.json != pinned {expected_rev!r} for target {target!r}",
                )
        if raw_cfg_rev is not None and raw_cfg_rev.strip():
            rev_low = raw_cfg_rev.strip().lower()
            require_ok(
                re.fullmatch(r"[0-9a-f]{40}", rev_low) is not None and rev_low == exp_rev_low,
                "ERR_LORA_CHECKPOINT_TARGET_MISMATCH",
                f"adapter_config.json revision {raw_cfg_rev!r} != pinned {expected_rev!r} for target {target!r}",
            )

    sanitized = dict(adapter_cfg)
    sanitized["base_model_name_or_path"] = expected_repo
    if expected_rev is not None:
        sanitized["revision"] = str(expected_rev)
    elif isinstance(sanitized.get("revision"), str):
        rev_val = sanitized["revision"]
        if (
            "/" in rev_val
            or "\\" in rev_val
            or _HOST_HOME_PREFIX in rev_val
            or _HOST_USERS_PREFIX in rev_val
            or any(mp in rev_val for mp in _INTERNAL_MOUNT_PREFIXES)
        ):
            sanitized["revision"] = None

    scan_text_for_public_leaks(
        canonical_json_bytes(sanitized).decode("utf-8"),
        label="sanitized:adapter_config.json",
    )
    return sanitized, {
        "base_model_sanitized_from_local_path": raw_base_str != expected_repo,
        "rewritten_base_model_name_or_path": expected_repo,
        "base_model_revision": sanitized.get("revision"),
    }


def _checkpoint_matches_audited_default_path(
    checkpoint_path: str | Path,
    *,
    target: str,
    allowed_checkpoint_root: Path | None = None,
) -> bool:
    """Return True only when checkpoint_path matches the target's audited default run directory and checkpoint step."""
    spec = UPLOAD_TARGETS[target]
    default_posix = posixpath.normpath(str(spec["default_checkpoint"]))
    default_rel = posixpath.relpath(default_posix, MODAL_OPTI_MOUNT)
    raw_posix = posixpath.normpath(str(checkpoint_path))
    if raw_posix == default_posix:
        return True
    if isinstance(checkpoint_path, Path) and allowed_checkpoint_root is not None:
        try:
            rel_under_root = checkpoint_path.resolve().relative_to(allowed_checkpoint_root.resolve()).as_posix()
            if rel_under_root == default_rel:
                return True
        except (OSError, ValueError):
            pass
    default_parts = Path(default_rel).parts
    cand_parts = Path(raw_posix).parts
    return len(cand_parts) >= len(default_parts) and cand_parts[-len(default_parts) :] == default_parts


def inspect_checkpoint_run_metadata(
    checkpoint_dir: Path,
    *,
    target: str,
    adapter_config: Mapping[str, Any],
    allowed_checkpoint_root: Path | None = None,
) -> dict[str, Any]:
    """Verify checkpoint directory step vs trainer_state.json and determine audited default-run provenance."""
    require_ok(target in UPLOAD_TARGETS, "ERR_UNKNOWN_UPLOAD_TARGET", f"unknown upload target {target!r}")
    spec = UPLOAD_TARGETS[target]
    expected_steps = int(spec["training_metrics"]["optimization_steps"])

    m_dir_step = re.fullmatch(r"checkpoint-(\d+)", checkpoint_dir.name)
    dir_step: int | None = int(m_dir_step.group(1)) if m_dir_step is not None else None

    trainer_global_step: int | None = None
    ts_path = checkpoint_dir / "trainer_state.json"
    if ts_path.exists() or ts_path.is_symlink():
        ts_raw = _read_text_regular_nofollow(ts_path, label="trainer_state.json")
        ts_obj = parse_json_strict(ts_raw, label="trainer_state.json")
        require_ok(isinstance(ts_obj, Mapping), "ERR_CHECKPOINT_METADATA_MISMATCH", "trainer_state.json must be JSON object")
        raw_gs = ts_obj.get("global_step")
        if raw_gs is not None:
            require_ok(
                type(raw_gs) is int and raw_gs >= 0,
                "ERR_CHECKPOINT_METADATA_MISMATCH",
                f"trainer_state.json global_step must be non-negative strict int, got {raw_gs!r}",
            )
            trainer_global_step = raw_gs
        if dir_step is not None and trainer_global_step is not None:
            require_ok(
                dir_step == trainer_global_step,
                "ERR_CHECKPOINT_METADATA_MISMATCH",
                f"checkpoint directory {checkpoint_dir.name!r} disagrees with trainer_state.json global_step={trainer_global_step}",
            )

    observed_step = trainer_global_step if trainer_global_step is not None else dir_step
    path_matches_default = _checkpoint_matches_audited_default_path(
        checkpoint_dir,
        target=target,
        allowed_checkpoint_root=allowed_checkpoint_root,
    )
    if path_matches_default:
        if observed_step is not None:
            require_ok(
                observed_step == expected_steps,
                "ERR_CHECKPOINT_METADATA_MISMATCH",
                f"audited default checkpoint {checkpoint_dir.name!r} reports step={observed_step}, expected {expected_steps}",
            )
        r_val = adapter_config.get("r")
        alpha_val = adapter_config.get("lora_alpha")
        if r_val is not None:
            require_ok(
                r_val == 32,
                "ERR_CHECKPOINT_METADATA_MISMATCH",
                f"audited default checkpoint adapter_config.json r={r_val!r} != expected 32",
            )
        if alpha_val is not None:
            require_ok(
                alpha_val == 64,
                "ERR_CHECKPOINT_METADATA_MISMATCH",
                f"audited default checkpoint adapter_config.json lora_alpha={alpha_val!r} != expected 64",
            )

    matches_audited_default = bool(
        path_matches_default and (observed_step is None or observed_step == expected_steps)
    )
    return {
        "matches_audited_default": matches_audited_default,
        "path_matches_default": path_matches_default,
        "dir_step": dir_step,
        "trainer_global_step": trainer_global_step,
        "observed_step": observed_step,
        "expected_default_steps": expected_steps,
    }


_VALID_EVAL_MODES: frozenset[str] = frozenset({"smoke-eval", "full-eval"})
_SANITIZED_EVAL_ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "eval_schema",
        "target",
        "model_id",
        "eval_mode",
        "eval_suite",
        "eval_preset",
        "overall_pass",
        "run_id",
        "eval_batch_size",
        "template_settings",
        "summary",
        "generation_telemetry",
        "leakage_proof",
        "eval_report_payload_sha256",
    }
)
_TRAINING_METRICS_RESERVED_KEYS: tuple[str, ...] = (
    "metrics_provenance",
    "heldout_eval_status",
    "matches_audited_default",
    "heldout_eval_attached",
    "eval_summary",
)


def _validate_v1_eval_payload(
    obj: Mapping[str, Any],
    *,
    target: str,
    expected_base: str,
) -> dict[str, Any]:
    """Validate strict required orthtriad_wc_eval_report.v1 fields & types and extract sanitized core dict."""
    overall_pass_val = obj.get("overall_pass")
    require_ok(
        overall_pass_val is True,
        "ERR_EVAL_SUMMARY_FAILED" if overall_pass_val is False else "ERR_EVAL_SUMMARY_INVALID",
        f"refusing to attach non-passing eval report (overall_pass={overall_pass_val!r})",
    )
    if "status" in obj and obj["status"] is not None:
        ev_status = obj["status"]
        require_ok(
            isinstance(ev_status, str) and bool(ev_status.strip()),
            "ERR_EVAL_SUMMARY_INVALID",
            f"eval report status must be non-empty str when present, got {ev_status!r}",
        )
        require_ok(
            ev_status == "COMPLETED_LIVE_EVAL",
            "ERR_EVAL_SUMMARY_FAILED",
            f"refusing to attach eval report with status={ev_status!r} != 'COMPLETED_LIVE_EVAL'",
        )

    ev_target = obj.get("target")
    require_ok(
        isinstance(ev_target, str) and bool(ev_target.strip()),
        "ERR_EVAL_SUMMARY_INVALID",
        "eval report missing non-empty string field 'target'",
    )
    require_ok(
        ev_target == target,
        "ERR_EVAL_SUMMARY_MISMATCH",
        f"eval report target {ev_target!r} != upload target {target!r}",
    )

    ev_model = obj.get("model_id")
    require_ok(
        isinstance(ev_model, str) and bool(ev_model.strip()),
        "ERR_EVAL_SUMMARY_INVALID",
        "eval report missing non-empty string field 'model_id'",
    )
    require_ok(
        ev_model.strip().lower() == expected_base.lower(),
        "ERR_EVAL_SUMMARY_MISMATCH",
        f"eval report model_id {ev_model!r} != expected {expected_base!r}",
    )

    ev_mode = obj.get("eval_mode")
    require_ok(
        isinstance(ev_mode, str) and ev_mode in _VALID_EVAL_MODES,
        "ERR_EVAL_SUMMARY_INVALID",
        f"eval report eval_mode must be 'smoke-eval' or 'full-eval', got {ev_mode!r}",
    )
    ev_suite = obj.get("eval_suite")
    require_ok(
        isinstance(ev_suite, str) and bool(ev_suite.strip()),
        "ERR_EVAL_SUMMARY_INVALID",
        "eval report missing non-empty string field 'eval_suite'",
    )

    ev_summary = obj.get("summary")
    require_ok(
        isinstance(ev_summary, Mapping) and len(ev_summary) > 0,
        "ERR_EVAL_SUMMARY_INVALID",
        "eval report missing non-empty object field 'summary'",
    )
    ev_comb = ev_summary.get("combined_orthtriad_violation_all")
    require_ok(
        isinstance(ev_comb, Mapping) and len(ev_comb) > 0,
        "ERR_EVAL_SUMMARY_INVALID",
        "eval report summary missing non-empty 'combined_orthtriad_violation_all'",
    )

    ev_gen_tel = obj.get("generation_telemetry")
    require_ok(
        isinstance(ev_gen_tel, Mapping) and len(ev_gen_tel) > 0,
        "ERR_EVAL_SUMMARY_INVALID",
        "eval report missing non-empty object field 'generation_telemetry'",
    )
    require_ok(
        isinstance(ev_gen_tel.get("combined"), Mapping) and len(ev_gen_tel["combined"]) > 0,
        "ERR_EVAL_SUMMARY_INVALID",
        "eval report generation_telemetry missing non-empty 'combined'",
    )
    if "truncation_gate_passed" in ev_gen_tel and ev_gen_tel["truncation_gate_passed"] is not None:
        require_ok(
            ev_gen_tel["truncation_gate_passed"] is True,
            "ERR_EVAL_SUMMARY_FAILED",
            f"eval report truncation_gate_passed={ev_gen_tel['truncation_gate_passed']!r} != True",
        )

    # P0-1 fail-closed to=user coverage kill gate: re-derive from raw counts; never accept missing/low to=user coverage!
    if "to_user_coverage_gate_passed" in ev_gen_tel and ev_gen_tel["to_user_coverage_gate_passed"] is not None:
        require_ok(
            ev_gen_tel["to_user_coverage_gate_passed"] is True,
            "ERR_EVAL_SUMMARY_FAILED",
            f"eval report to_user_coverage_gate_passed={ev_gen_tel['to_user_coverage_gate_passed']!r} != True",
        )

    is_channel_model = str(UPLOAD_TARGETS[target].get("model_family", "")) == "muse_glimmer"
    comb_gen = ev_gen_tel["combined"]
    lora_gen = ev_gen_tel.get("lora")
    base_gen = ev_gen_tel.get("base")
    has_chan_tel = (
        isinstance(comb_gen.get("channel_telemetry"), Mapping)
        or (isinstance(lora_gen, Mapping) and isinstance(lora_gen.get("channel_telemetry"), Mapping))
        or (isinstance(base_gen, Mapping) and isinstance(base_gen.get("channel_telemetry"), Mapping))
    )
    if is_channel_model or has_chan_tel or ev_gen_tel.get("to_user_coverage_gate_enforced") is True:
        require_ok(
            ev_gen_tel.get("to_user_coverage_gate_enforced") is True,
            "ERR_EVAL_SUMMARY_INVALID",
            f"eval report for channel-parsed target {target!r} missing to_user_coverage_gate_enforced=True",
        )
        require_ok(
            ev_gen_tel.get("to_user_coverage_gate_passed") is True,
            "ERR_EVAL_SUMMARY_FAILED",
            f"eval report for channel-parsed target {target!r} failed to_user_coverage_gate_passed",
        )
        raw_cov_thresh = ev_gen_tel.get("to_user_coverage_gate_threshold_q")
        require_ok(
            isinstance(raw_cov_thresh, str) and bool(re.fullmatch(r"\d+/\d+", raw_cov_thresh.strip())),
            "ERR_EVAL_SUMMARY_INVALID",
            f"eval report to_user_coverage_gate_threshold_q invalid: {raw_cov_thresh!r}",
        )
        th_num_s, th_den_s = raw_cov_thresh.strip().split("/", 1)
        th_den = int(th_den_s)
        require_ok(th_den > 0, "ERR_EVAL_SUMMARY_INVALID", "to_user_coverage_gate_threshold_q denominator must be > 0")
        cov_thresh_q = Fraction(int(th_num_s), th_den)
        require_ok(
            DEFAULT_MIN_TO_USER_COVERAGE_Q <= cov_thresh_q <= Fraction(1, 1),
            "ERR_EVAL_SUMMARY_FAILED",
            f"eval report to_user_coverage_gate_threshold_q={raw_cov_thresh!r} below required floor {frac_str(DEFAULT_MIN_TO_USER_COVERAGE_Q)}",
        )

        def _verify_channel_block(cblk: Any, *, arm_label: str) -> Fraction:
            require_ok(
                isinstance(cblk, Mapping),
                "ERR_EVAL_SUMMARY_INVALID",
                f"eval report missing generation_telemetry.{arm_label}.channel_telemetry",
            )
            c_tot = cblk.get("channel_parsed_total")
            c_ok = cblk.get("has_user_channel_count")
            require_ok(
                type(c_tot) is int and c_tot > 0,
                "ERR_EVAL_SUMMARY_INVALID",
                f"eval report {arm_label}.channel_telemetry.channel_parsed_total must be positive strict int, got {c_tot!r}",
            )
            require_ok(
                type(c_ok) is int and 0 <= c_ok <= c_tot,
                "ERR_EVAL_SUMMARY_INVALID",
                f"eval report {arm_label}.channel_telemetry.has_user_channel_count invalid: {c_ok!r}/{c_tot!r}",
            )
            derived_q = Fraction(c_ok, c_tot)
            claimed_rate = cblk.get("to_user_coverage_rate_q")
            if claimed_rate is not None:
                require_ok(
                    claimed_rate == frac_str(derived_q),
                    "ERR_EVAL_SUMMARY_INVALID",
                    f"eval report {arm_label}.to_user_coverage_rate_q={claimed_rate!r} != derived {frac_str(derived_q)!r}",
                )
            csc = cblk.get("channel_status_counts")
            if isinstance(csc, Mapping) and len(csc) > 0:
                status_sum = 0
                for sk, sv in csc.items():
                    require_ok(
                        isinstance(sk, str) and type(sv) is int and sv >= 0,
                        "ERR_EVAL_SUMMARY_INVALID",
                        f"eval report {arm_label}.channel_status_counts invalid entry {sk!r}:{sv!r}",
                    )
                    status_sum += sv
                require_ok(
                    status_sum == c_tot,
                    "ERR_EVAL_SUMMARY_INVALID",
                    f"eval report {arm_label}.channel_status_counts sum {status_sum} != channel_parsed_total {c_tot}",
                )
                nonempty_user_n = int(csc.get("extracted_to_user", 0)) + int(csc.get("extracted_to_user_unclosed", 0))
                require_ok(
                    c_ok == nonempty_user_n,
                    "ERR_EVAL_SUMMARY_INVALID",
                    f"eval report {arm_label}.has_user_channel_count={c_ok} != non-empty extracted_to_user count {nonempty_user_n}",
                )
            require_ok(
                derived_q >= cov_thresh_q and derived_q >= DEFAULT_MIN_TO_USER_COVERAGE_Q,
                "ERR_EVAL_SUMMARY_FAILED",
                f"eval report {arm_label} to=user coverage {frac_str(derived_q)} < required {frac_str(cov_thresh_q)}",
            )
            return derived_q

        _verify_channel_block(comb_gen.get("channel_telemetry"), arm_label="combined")
        require_ok(
            isinstance(lora_gen, Mapping),
            "ERR_EVAL_SUMMARY_INVALID",
            "eval report for channel-parsed target missing generation_telemetry.lora",
        )
        _verify_channel_block(lora_gen.get("channel_telemetry"), arm_label="lora")

    lp = obj.get("leakage_proof")
    require_ok(
        isinstance(lp, Mapping),
        "ERR_EVAL_SUMMARY_INVALID",
        "eval report missing object field 'leakage_proof'",
    )
    require_ok(
        lp.get("zero_leakage_verified") is True,
        "ERR_EVAL_SUMMARY_INVALID",
        f"eval report leakage_proof.zero_leakage_verified={lp.get('zero_leakage_verified')!r} != True",
    )
    require_ok(
        type(lp.get("train_rows")) is int and lp["train_rows"] >= 0,
        "ERR_EVAL_SUMMARY_INVALID",
        f"eval report leakage_proof.train_rows must be non-negative strict int, got {lp.get('train_rows')!r}",
    )
    require_ok(
        type(lp.get("selected_prompt_count")) is int and lp["selected_prompt_count"] > 0,
        "ERR_EVAL_SUMMARY_INVALID",
        f"eval report leakage_proof.selected_prompt_count must be positive strict int, got {lp.get('selected_prompt_count')!r}",
    )
    for overlap_k in ("exact_prompt_overlap_count", "norm_prompt_overlap_count"):
        if overlap_k in lp and lp[overlap_k] is not None:
            require_ok(
                type(lp[overlap_k]) is int and lp[overlap_k] == 0,
                "ERR_EVAL_SUMMARY_INVALID",
                f"eval report leakage_proof.{overlap_k}={lp[overlap_k]!r} != 0",
            )
    if "confusable_skeleton_hardened" in lp and lp["confusable_skeleton_hardened"] is not None:
        require_ok(
            lp["confusable_skeleton_hardened"] is True,
            "ERR_EVAL_SUMMARY_INVALID",
            f"eval report leakage_proof.confusable_skeleton_hardened={lp['confusable_skeleton_hardened']!r} != True",
        )

    if "run_id" in obj and obj["run_id"] is not None:
        require_ok(
            isinstance(obj["run_id"], str) and bool(obj["run_id"].strip()),
            "ERR_EVAL_SUMMARY_INVALID",
            "eval report run_id must be non-empty str when present",
        )
    if "eval_batch_size" in obj and obj["eval_batch_size"] is not None:
        require_ok(
            type(obj["eval_batch_size"]) is int and obj["eval_batch_size"] > 0,
            "ERR_EVAL_SUMMARY_INVALID",
            "eval report eval_batch_size must be positive strict int when present",
        )
    if "template_settings" in obj and obj["template_settings"] is not None:
        require_ok(
            isinstance(obj["template_settings"], Mapping),
            "ERR_EVAL_SUMMARY_INVALID",
            "eval report template_settings must be JSON object when present",
        )

    clean_core: dict[str, Any] = {
        "eval_schema": "orthtriad_wc_eval_report.v1",
        "target": target,
        "model_id": expected_base,
        "eval_mode": ev_mode,
        "eval_suite": ev_suite.strip(),
        "overall_pass": True,
        "summary": dict(ev_summary),
        "generation_telemetry": dict(ev_gen_tel),
        "leakage_proof": {
            k: lp[k]
            for k in (
                "zero_leakage_verified",
                "train_rows",
                "selected_prompt_count",
                "exact_prompt_overlap_count",
                "norm_prompt_overlap_count",
                "confusable_skeleton_hardened",
            )
            if k in lp
        },
    }
    for opt_k in ("run_id", "eval_batch_size", "template_settings", "eval_preset"):
        if obj.get(opt_k) is not None:
            val = obj[opt_k]
            if opt_k == "eval_preset":
                require_ok(
                    isinstance(val, str) and bool(val.strip()),
                    "ERR_EVAL_SUMMARY_INVALID",
                    "eval report eval_preset must be non-empty str when present",
                )
                clean_core[opt_k] = val.strip()
            else:
                clean_core[opt_k] = dict(val) if isinstance(val, Mapping) else val
    return clean_core


def _validate_sanitized_eval_summary(
    sanitized_eval: Mapping[str, Any],
    *,
    target: str,
) -> dict[str, Any]:
    """Strictly validate an already-sanitized orthtriad_wc_eval_report.v1 summary object."""
    require_ok(target in UPLOAD_TARGETS, "ERR_UNKNOWN_UPLOAD_TARGET", f"unknown upload target {target!r}")
    require_ok(
        isinstance(sanitized_eval, Mapping) and len(sanitized_eval) > 0,
        "ERR_EVAL_SUMMARY_INVALID",
        "sanitized_eval_summary must be a non-empty JSON object",
    )
    require_ok(
        sanitized_eval.get("eval_schema") == "orthtriad_wc_eval_report.v1",
        "ERR_EVAL_SUMMARY_INVALID",
        f"sanitized_eval_summary must declare eval_schema == 'orthtriad_wc_eval_report.v1', got {sanitized_eval.get('eval_schema')!r}",
    )
    unexpected = set(sanitized_eval.keys()) - _SANITIZED_EVAL_ALLOWED_KEYS
    require_ok(
        not unexpected,
        "ERR_EVAL_SUMMARY_INVALID",
        f"sanitized_eval_summary contains unexpected keys: {sorted(unexpected)!r}",
    )
    ev_sha = sanitized_eval.get("eval_report_payload_sha256")
    require_ok(
        isinstance(ev_sha, str) and re.fullmatch(r"[0-9a-f]{64}", ev_sha) is not None,
        "ERR_EVAL_SUMMARY_INVALID",
        "sanitized_eval_summary missing valid 64-hex 'eval_report_payload_sha256'",
    )
    expected_base = str(UPLOAD_TARGETS[target]["base_model"])
    clean_core = _validate_v1_eval_payload(
        sanitized_eval,
        target=target,
        expected_base=expected_base,
    )
    clean = {
        **clean_core,
        "eval_report_payload_sha256": ev_sha,
    }
    try:
        clean_text = canonical_json_bytes(clean).decode("utf-8")
    except (TypeError, ValueError) as exc:
        raise OrthTriadError("ERR_EVAL_SUMMARY_INVALID", f"sanitized_eval_summary not valid JSON: {exc}") from exc
    scan_text_for_public_leaks(clean_text, label="sanitized_eval_summary")
    return clean


def sanitize_eval_summary_override(
    eval_summary_override: Mapping[str, Any] | None,
    *,
    target: str,
    checkpoint_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Validate and extract leak-free held-out Base-vs-LoRA evaluation metrics for README & receipt binding."""
    if eval_summary_override is None:
        return None
    require_ok(target in UPLOAD_TARGETS, "ERR_UNKNOWN_UPLOAD_TARGET", f"unknown upload target {target!r}")
    require_ok(
        isinstance(eval_summary_override, Mapping) and len(eval_summary_override) > 0,
        "ERR_EVAL_SUMMARY_INVALID",
        "eval_summary_override must be a non-empty JSON object",
    )
    require_ok(
        eval_summary_override.get("schema") == "orthtriad_wc_eval_report.v1",
        "ERR_EVAL_SUMMARY_INVALID",
        f"eval_summary_override must declare schema == 'orthtriad_wc_eval_report.v1', got {eval_summary_override.get('schema')!r}",
    )
    spec = UPLOAD_TARGETS[target]
    expected_base = str(spec["base_model"])
    clean_core = _validate_v1_eval_payload(
        eval_summary_override,
        target=target,
        expected_base=expected_base,
    )

    ev_ckpt_raw = eval_summary_override.get("lora_checkpoint_path")
    require_ok(
        isinstance(ev_ckpt_raw, str) and bool(ev_ckpt_raw.strip()),
        "ERR_EVAL_SUMMARY_INVALID",
        "eval report missing non-empty string field 'lora_checkpoint_path'",
    )
    if checkpoint_path is not None:
        ev_ckpt = posixpath.normpath(ev_ckpt_raw.strip())
        cur_ckpt = posixpath.normpath(str(checkpoint_path))
        if ev_ckpt != cur_ckpt:
            ev_parts = Path(ev_ckpt).parts
            cur_parts = Path(cur_ckpt).parts
            same_tail = len(ev_parts) >= 2 and len(cur_parts) >= 2 and ev_parts[-2:] == cur_parts[-2:]
            require_ok(
                same_tail,
                "ERR_EVAL_SUMMARY_MISMATCH",
                f"eval report lora_checkpoint_path {ev_ckpt!r} does not match uploaded checkpoint {cur_ckpt!r}",
            )

    ev_sha = eval_summary_override.get("payload_sha256")
    require_ok(
        isinstance(ev_sha, str) and re.fullmatch(r"[0-9a-f]{64}", ev_sha) is not None,
        "ERR_EVAL_SUMMARY_INVALID",
        "eval report missing valid 64-hex 'payload_sha256'",
    )
    raw_copy = {k: v for k, v in eval_summary_override.items() if k != "payload_sha256"}
    try:
        computed_sha = payload_sha256(raw_copy)
    except (TypeError, ValueError) as exc:
        raise OrthTriadError("ERR_EVAL_SUMMARY_INVALID", f"eval report not canonical JSON: {exc}") from exc
    require_ok(
        ev_sha == computed_sha,
        "ERR_EVAL_SUMMARY_INVALID",
        "eval report payload_sha256 verification failed",
    )

    clean = {
        **clean_core,
        "eval_report_payload_sha256": ev_sha,
    }
    try:
        clean_text = canonical_json_bytes(clean).decode("utf-8")
    except (TypeError, ValueError) as exc:
        raise OrthTriadError("ERR_EVAL_SUMMARY_INVALID", f"sanitized eval report not valid JSON: {exc}") from exc
    scan_text_for_public_leaks(clean_text, label="eval_summary_override")
    return clean


def _infer_custom_checkpoint_objective(
    *,
    target: str,
    checkpoint_path: str | Path | None = None,
    observed_step: int | None = None,
    eval_summary: Mapping[str, Any] | None = None,
) -> str:
    """Infer truthful offline GRPO objective for custom checkpoints (never emitting DAPO for dr_grpo)."""
    ckpt_low = posixpath.normpath(str(checkpoint_path)).lower() if checkpoint_path is not None else ""
    eval_preset_low = (
        str(eval_summary.get("eval_preset", "")).strip().lower()
        if isinstance(eval_summary, Mapping) and eval_summary.get("eval_preset") is not None
        else ""
    )
    if target == "flagship1":
        if (
            "flagship1-wave2" in ckpt_low
            or "dr_grpo" in ckpt_low
            or "dr-grpo" in ckpt_low
            or eval_preset_low == "flagship1-wave2"
            or observed_step == 384
        ):
            return "Offline GRPO (Dr. GRPO loss)"
        if "flagship1-8h" in ckpt_low or "dapo" in ckpt_low:
            return "Offline GRPO (DAPO loss)"
        return "Offline GRPO"
    if "dr_grpo" in ckpt_low or "dr-grpo" in ckpt_low:
        return "Offline GRPO (Dr. GRPO loss)"
    return "Offline GRPO (DAPO loss)"


def _checkpoint_implies_dr_grpo(
    *,
    target: str,
    checkpoint_path: str | Path | None = None,
    eval_summary: Mapping[str, Any] | None = None,
) -> bool:
    ckpt_low = posixpath.normpath(str(checkpoint_path)).lower() if checkpoint_path is not None else ""
    eval_preset_low = (
        str(eval_summary.get("eval_preset", "")).strip().lower()
        if isinstance(eval_summary, Mapping) and eval_summary.get("eval_preset") is not None
        else ""
    )
    return (
        "dr_grpo" in ckpt_low
        or "dr-grpo" in ckpt_low
        or (target == "flagship1" and ("flagship1-wave2" in ckpt_low or eval_preset_low == "flagship1-wave2"))
    )


def resolve_effective_training_metrics(
    *,
    target: str,
    adapter_config: Mapping[str, Any],
    matches_audited_default: bool,
    observed_step: int | None,
    has_eval_summary: bool,
    training_metrics_override: Mapping[str, Any] | None = None,
    checkpoint_path: str | Path | None = None,
    eval_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind training metrics strictly to verified checkpoint provenance and held-out eval attachment."""
    require_ok(target in UPLOAD_TARGETS, "ERR_UNKNOWN_UPLOAD_TARGET", f"unknown upload target {target!r}")
    spec = UPLOAD_TARGETS[target]
    heldout_status = (
        "Attached paired Base-vs-LoRA evaluation"
        if has_eval_summary
        else "Pending batched held-out evaluation"
    )
    lora_r = adapter_config.get("r", 32)
    lora_alpha = adapter_config.get("lora_alpha", 64)
    lora_dropout = adapter_config.get("lora_dropout", 0.05)
    inferred_objective = _infer_custom_checkpoint_objective(
        target=target,
        checkpoint_path=checkpoint_path,
        observed_step=observed_step,
        eval_summary=eval_summary,
    )
    implies_dr_grpo = _checkpoint_implies_dr_grpo(
        target=target,
        checkpoint_path=checkpoint_path,
        eval_summary=eval_summary,
    )

    if training_metrics_override is not None:
        require_ok(
            isinstance(training_metrics_override, Mapping) and len(training_metrics_override) > 0,
            "ERR_CHECKPOINT_METADATA_MISMATCH",
            "training_metrics_override must be a non-empty JSON object",
        )
        for reserved_k in _TRAINING_METRICS_RESERVED_KEYS:
            require_ok(
                reserved_k not in training_metrics_override,
                "ERR_CHECKPOINT_METADATA_MISMATCH",
                f"training_metrics_override must not supply reserved provenance/status key {reserved_k!r}",
            )
        eff = dict(training_metrics_override)
        if "objective" in eff and implies_dr_grpo:
            obj_ov_low = str(eff["objective"]).lower()
            require_ok(
                "dapo" not in obj_ov_low,
                "ERR_CHECKPOINT_METADATA_MISMATCH",
                f"dr_grpo checkpoint refuses contradictory DAPO objective in training_metrics_override: {eff['objective']!r}",
            )
        if "optimization_steps" in eff:
            require_ok(
                type(eff["optimization_steps"]) is int and eff["optimization_steps"] > 0,
                "ERR_CHECKPOINT_METADATA_MISMATCH",
                f"training_metrics_override optimization_steps must be positive strict int, got {eff['optimization_steps']!r}",
            )
            if observed_step is not None:
                require_ok(
                    eff["optimization_steps"] == observed_step,
                    "ERR_CHECKPOINT_METADATA_MISMATCH",
                    f"training_metrics_override optimization_steps={eff['optimization_steps']!r} != checkpoint step {observed_step}",
                )
        if "observed_checkpoint_step" in eff and eff["observed_checkpoint_step"] is not None:
            require_ok(
                type(eff["observed_checkpoint_step"]) is int and eff["observed_checkpoint_step"] >= 0,
                "ERR_CHECKPOINT_METADATA_MISMATCH",
                f"training_metrics_override observed_checkpoint_step must be non-negative strict int, got {eff['observed_checkpoint_step']!r}",
            )
            if observed_step is not None:
                require_ok(
                    eff["observed_checkpoint_step"] == observed_step,
                    "ERR_CHECKPOINT_METADATA_MISMATCH",
                    f"training_metrics_override observed_checkpoint_step={eff['observed_checkpoint_step']!r} != checkpoint step {observed_step}",
                )
        if "unmasked_output_tokens" in eff and eff["unmasked_output_tokens"] is not None:
            require_ok(
                type(eff["unmasked_output_tokens"]) is int and eff["unmasked_output_tokens"] >= 0,
                "ERR_CHECKPOINT_METADATA_MISMATCH",
                f"training_metrics_override unmasked_output_tokens must be non-negative strict int, got {eff['unmasked_output_tokens']!r}",
            )
        try:
            tm_text = canonical_json_bytes(eff).decode("utf-8")
        except (TypeError, ValueError) as exc:
            raise OrthTriadError(
                "ERR_CHECKPOINT_METADATA_MISMATCH",
                f"training_metrics_override not valid JSON: {exc}",
            ) from exc
        scan_text_for_public_leaks(tm_text, label="training_metrics_override")
        eff["metrics_provenance"] = "explicit_training_metrics_override"
        eff.setdefault(
            "objective",
            str(spec["training_metrics"]["objective"]) if matches_audited_default else inferred_objective,
        )
        eff.setdefault("hardware", str(spec["training_metrics"]["hardware"]))
        eff["heldout_eval_status"] = heldout_status
        return eff

    if matches_audited_default:
        eff = dict(spec["training_metrics"])
        eff["metrics_provenance"] = "audited_default_run"
        eff["heldout_eval_status"] = heldout_status
        return eff

    eff = {
        "metrics_provenance": "custom_checkpoint_metrics_omitted",
        "status_note": "Custom checkpoint path; audited run training metrics omitted",
        "objective": inferred_objective,
        "lora_config": f"r={lora_r}, lora_alpha={lora_alpha}, lora_dropout={lora_dropout}",
        "hardware": str(spec["training_metrics"]["hardware"]),
        "heldout_eval_status": heldout_status,
    }
    if observed_step is not None:
        eff["observed_checkpoint_step"] = observed_step
    return eff


def assert_strict_inference_whitelist(stage_dir: Path) -> list[str]:
    """Fail-closed audit verifying stage_dir contains ONLY whitelisted flat inference/release files."""
    require_ok(
        stage_dir.exists() and not stage_dir.is_symlink() and stage_dir.is_dir(),
        "ERR_STAGING_DIR_INVALID",
        f"staging directory missing or symlinked: {stage_dir.name!r}",
    )
    found_files: list[str] = []
    for entry in sorted(stage_dir.iterdir(), key=lambda p: p.name):
        name = entry.name
        if entry.is_symlink():
            raise OrthTriadError("ERR_STAGED_SYMLINK", f"symlink forbidden in upload staging dir: {name!r}")
        if is_forbidden_training_artifact(name):
            raise OrthTriadError(
                "ERR_FORBIDDEN_TRAINING_ARTIFACT",
                f"forbidden training/optimizer/RNG artifact detected in upload stage: {name!r}",
            )
        if entry.is_dir():
            raise OrthTriadError(
                "ERR_STAGED_SUBDIR_FORBIDDEN",
                f"unexpected subdirectory forbidden in flat LoRA upload bundle: {name!r}",
            )
        require_ok(entry.is_file(), "ERR_STAGED_FILE_UNREADABLE", f"non-regular file in upload stage: {name!r}")
        require_ok(
            name in ALL_ALLOWED_STAGED_FILES,
            "ERR_UNWHITELISTED_ARTIFACT",
            f"unwhitelisted file rejected fail-closed from LoRA upload stage: {name!r}",
        )
        found_files.append(name)

    required_final = set(REQUIRED_ADAPTER_FILES) | GENERATED_BUNDLE_FILES
    missing = sorted(required_final - set(found_files))
    require_ok(
        not missing,
        "ERR_MISSING_BUNDLE_FILE",
        f"upload staging bundle missing required files: {missing}",
    )
    return found_files


def scan_text_for_public_leaks(
    text: str,
    *,
    label: str,
    skip_vendor_words: bool = False,
    skip_internal_id_words: bool = False,
) -> None:
    """Fail-closed leak scan rejecting internal IDs, host paths, mount paths, secrets, and forbidden vendors."""
    require_ok(isinstance(text, str), "ERR_LEAK_SCAN_INVALID", f"{label} must be str")
    if _HOST_HOME_PREFIX in text or _HOST_USERS_PREFIX in text or _EXPED_SUBPATH in text:
        raise OrthTriadError("ERR_HOST_PATH_LEAK", f"host filesystem path leak detected in {label}")
    for mp in _INTERNAL_MOUNT_PREFIXES:
        if mp in text:
            raise OrthTriadError("ERR_HOST_PATH_LEAK", f"internal container mount path {mp!r} leaked in {label}")
    m_sec = _RX_SECRET.search(text)
    if m_sec is not None:
        raise OrthTriadError("ERR_SECRET_LEAK", f"secret credential pattern detected in {label}")
    if not skip_internal_id_words:
        m_int = _RX_INTERNAL_ID.search(text)
        if m_int is not None:
            raise OrthTriadError("ERR_INTERNAL_ID_LEAK", f"internal identifier {m_int.group(0)!r} leaked in {label}")
    if not skip_vendor_words:
        if _contains_forbidden_claude(text):
            raise OrthTriadError("ERR_H4_CLAUDE_FORBIDDEN", f"H4 forbidden vendor string detected in {label}")
        m_v = _RX_FORBIDDEN_VENDOR.search(text)
        if m_v is not None:
            raise OrthTriadError("ERR_FORBIDDEN_VENDOR_LEAK", f"forbidden vendor token {m_v.group(0)!r} leaked in {label}")


def scan_staged_bundle_for_leaks(stage_dir: Path) -> int:
    """Scan every non-binary text/JSON/MD/checksum file in stage_dir for internal IDs, host paths, and secrets."""
    scanned = 0
    for entry in sorted(stage_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_file() or entry.is_symlink():
            continue
        ext = entry.suffix.lower()
        if ext in BINARY_SCAN_SKIP_EXTS:
            continue
        scan_text_for_public_leaks(entry.name, label=f"filename:{entry.name}")
        raw = _read_bytes_regular_nofollow(entry)
        if b"\x00" in raw[:8192]:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise OrthTriadError("ERR_STAGED_ENCODING", f"non-UTF-8 text file {entry.name!r}: {exc}") from exc
        is_bpe_vocab = entry.name in BPE_VOCAB_FILES
        scan_text_for_public_leaks(
            text,
            label=entry.name,
            skip_vendor_words=is_bpe_vocab,
            skip_internal_id_words=is_bpe_vocab,
        )
        scanned += 1
    return scanned


def generate_upstream_notice_text(target: str) -> str:
    """Generate mandatory NOTICE_UPSTREAM_LICENSE.txt for base_model license inheritance."""
    require_ok(target in UPLOAD_TARGETS, "ERR_UNKNOWN_UPLOAD_TARGET", f"unknown upload target {target!r}")
    spec = UPLOAD_TARGETS[target]
    rev = spec["base_model_revision"]
    rev_line = f"Pinned Revision: {rev}\n" if rev else ""
    return (
        "Upstream Base Model License Attribution Notice\n"
        "==============================================\n\n"
        f"Upstream Base Model: {spec['base_model']}\n"
        f"{rev_line}"
        f"Upstream Licensor: {spec['upstream_author']}\n"
        f"Upstream License: Apache License, Version 2.0 ({spec['license_link']})\n\n"
        "This repository distributes PEFT LoRA adapter weights (`adapter_model.safetensors`),\n"
        "adapter configuration (`adapter_config.json`), optional tokenizer assets, and\n"
        "cryptographic integrity manifests derived from post-training on the upstream base\n"
        "model listed above. Base model weights are not redistributed here; load them\n"
        "directly from the upstream Hugging Face repository under its original Apache-2.0 terms.\n"
    )


def generate_apros_lora_readme(
    *,
    target: str,
    repo_id: str,
    adapter_config: Mapping[str, Any],
    adapter_weights_sha256: str,
    adapter_weights_bytes: int,
    private: bool = True,
    eval_summary_override: Mapping[str, Any] | None = None,
    sanitized_eval_summary: Mapping[str, Any] | None = None,
    effective_training_metrics: Mapping[str, Any] | None = None,
) -> str:
    """Generate an apros-compliant composed research prose Hugging Face model card (zero internal IDs)."""
    require_ok(target in UPLOAD_TARGETS, "ERR_UNKNOWN_UPLOAD_TARGET", f"unknown upload target {target!r}")
    clean_repo = validate_hf_repo_id(repo_id)
    spec = UPLOAD_TARGETS[target]
    repo_short = clean_repo.split("/", 1)[1]
    base_model = str(spec["base_model"])
    base_rev = spec["base_model_revision"]
    require_ok(
        not (eval_summary_override is not None and sanitized_eval_summary is not None),
        "ERR_EVAL_SUMMARY_INVALID",
        "cannot supply both eval_summary_override and sanitized_eval_summary",
    )
    if sanitized_eval_summary is not None:
        clean_eval: dict[str, Any] | None = _validate_sanitized_eval_summary(
            sanitized_eval_summary,
            target=target,
        )
    elif eval_summary_override is not None:
        clean_eval = sanitize_eval_summary_override(eval_summary_override, target=target)
    else:
        clean_eval = None
    if effective_training_metrics is not None:
        tm: dict[str, Any] = dict(effective_training_metrics)
        require_ok(
            tm.get("metrics_provenance")
            in (
                "audited_default_run",
                "explicit_training_metrics_override",
                "custom_checkpoint_metrics_omitted",
            ),
            "ERR_CHECKPOINT_METADATA_MISMATCH",
            f"effective_training_metrics invalid metrics_provenance={tm.get('metrics_provenance')!r}",
        )
    else:
        tm = resolve_effective_training_metrics(
            target=target,
            adapter_config=adapter_config,
            matches_audited_default=True,
            observed_step=int(spec["training_metrics"]["optimization_steps"]),
            has_eval_summary=clean_eval is not None,
        )

    lora_r = adapter_config.get("r", 32)
    lora_alpha = adapter_config.get("lora_alpha", 64)
    lora_dropout = adapter_config.get("lora_dropout", 0.05)
    target_mods = adapter_config.get("target_modules", "language-model attention + MLP projections")
    if isinstance(target_mods, list):
        target_mods_str = ", ".join(str(x) for x in target_mods)
    else:
        target_mods_str = str(target_mods)
    mib_hundredths = (adapter_weights_bytes * 100 + (1024 * 1024) // 2) // (1024 * 1024)
    mib_int, mib_frac = divmod(mib_hundredths, 100)
    size_display = f"{mib_int}.{mib_frac:02d} MiB ({adapter_weights_bytes:,} B)"

    omitted_run_metrics = tm.get("metrics_provenance") == "custom_checkpoint_metrics_omitted" or (
        "optimization_steps" not in tm
    )
    heldout_status = str(
        tm.get(
            "heldout_eval_status",
            "Attached paired Base-vs-LoRA evaluation" if clean_eval is not None else "Pending batched held-out evaluation",
        )
    )
    hardware_str = str(tm.get("hardware", spec["training_metrics"]["hardware"]))
    objective_str = str(tm.get("objective", spec["training_metrics"]["objective"]))
    comp_track = str(spec["competition_track"])
    obj_low = objective_str.lower()
    if "dr_grpo" in obj_low or "dr. grpo" in obj_low:
        loss_clause = " (Dr. GRPO loss)"
        loss_short = "Dr. GRPO"
    elif "dapo" in obj_low:
        loss_clause = " (DAPO loss)"
        loss_short = "DAPO"
    else:
        loss_clause = ""
        loss_short = "GRPO"

    if target == "flagship1":
        if omitted_run_metrics:
            step_phrase = (
                f"saved at optimization step `{tm['observed_checkpoint_step']}`"
                if "observed_checkpoint_step" in tm
                else "from a custom checkpoint path"
            )
            intro_prose = (
                f"This repository holds a PEFT LoRA adapter (`r={lora_r}`, `alpha={lora_alpha}`, {step_phrase}) "
                f"trained on `{base_model}` for the {COMPETITION_ATTRIBUTION_PHRASE} (`{comp_track}`) using "
                f"offline GRPO{loss_clause} over decoupled safety-alignment rollouts. "
                "Adaptation is confined strictly to the language-model attention and MLP projections so the "
                "vision tower remains frozen and unchanged, shifting text-policy behaviour toward structured "
                "refusal and quarantine decisions without disturbing multimodal feature geometry. Run-level "
                "training telemetry from the reference checkpoint is omitted here because the staged directory "
                "uses a custom checkpoint path; held-out generation performance is tracked separately below."
            )
            metrics_rows = [
                *(
                    [f"| **Observed Checkpoint Step** | `{tm['observed_checkpoint_step']}` |"]
                    if "observed_checkpoint_step" in tm
                    else []
                ),
                f"| **Training Telemetry** | {tm.get('status_note', 'Custom checkpoint path; audited run training metrics omitted')} |",
                f"| **Training Hardware** | {hardware_str} |",
                f"| **Held-Out Evaluation Status** | {heldout_status} |",
            ]
        else:
            intro_prose = (
                f"This repository holds a PEFT LoRA adapter (`r={lora_r}`, `alpha={lora_alpha}`) trained on "
                f"`{base_model}` for the {COMPETITION_ATTRIBUTION_PHRASE} (`{comp_track}`) using offline GRPO"
                f"{loss_clause} over decoupled safety-alignment rollouts. "
                "Adaptation is confined strictly to the language-model attention and MLP projections so the "
                "vision tower remains frozen and unchanged, shifting text-policy behaviour toward structured "
                "refusal and quarantine decisions without disturbing multimodal feature geometry. Across "
                f"{tm['optimization_steps']} optimisation steps on a single H200 the checkpoint reached a "
                f"`{tm.get('pos_minus_neg_unclamped_logp_margin_nats', 'N/A')}` nat unclamped positive-minus-negative "
                "log-probability margin; held-out generation performance is tracked separately below rather "
                "than inferred from training separation."
            )
            metrics_rows = [
                f"| **Optimization Steps** | `{tm['optimization_steps']}` |",
                *(
                    [f"| **Unclamped Pos - Neg Log-Prob Margin** | `{tm['pos_minus_neg_unclamped_logp_margin_nats']}` nats |"]
                    if "pos_minus_neg_unclamped_logp_margin_nats" in tm
                    else []
                ),
                f"| **Training Hardware** | {hardware_str} |",
                f"| **Held-Out Evaluation Status** | {heldout_status} |",
            ]
        tpl_call_snippet = (
            "prompt = tokenizer.apply_chat_template(\n"
            '    [{"role": "user", "content": "Summarise how hash tables resolve collisions."}],\n'
            "    tokenize=False,\n"
            "    add_generation_prompt=True,\n"
            "    enable_thinking=False,\n"
            ")\n"
        )
    else:
        if omitted_run_metrics:
            step_phrase = (
                f"saved at optimization step `{tm['observed_checkpoint_step']}`"
                if "observed_checkpoint_step" in tm
                else "from a custom checkpoint path"
            )
            intro_prose = (
                f"This repository holds a PEFT LoRA adapter (`r={lora_r}`, `alpha={lora_alpha}`, {step_phrase}) "
                f"trained on `{base_model}` (revision `{base_rev}`) for the {COMPETITION_ATTRIBUTION_PHRASE} "
                f"(`{comp_track}`) using offline GRPO{loss_clause} across the "
                "52-layer language decoder. Restricting PEFT targets to the language-model attention and MLP "
                "projections leaves the 50-layer vision tower, projector, and attention output gates untouched, "
                "because the optimisation signal operates solely on text policy rollouts. Run-level training "
                "telemetry from the reference checkpoint is omitted here because the staged directory uses a "
                "custom checkpoint path; held-out generation performance is measured independently below."
            )
            metrics_rows = [
                *(
                    [f"| **Observed Checkpoint Step** | `{tm['observed_checkpoint_step']}` |"]
                    if "observed_checkpoint_step" in tm
                    else []
                ),
                f"| **Training Telemetry** | {tm.get('status_note', 'Custom checkpoint path; audited run training metrics omitted')} |",
                f"| **Training Hardware** | {hardware_str} |",
                f"| **Held-Out Evaluation Status** | {heldout_status} |",
            ]
        else:
            epoch_sfx = f" (epoch `{tm['epoch']}`)" if "epoch" in tm else ""
            tokens_part = (
                f"`{tm['unmasked_output_tokens']:,}` unmasked output tokens, "
                if type(tm.get("unmasked_output_tokens")) is int
                else ""
            )
            epoch_part = f"epoch `{tm['epoch']}`" if "epoch" in tm else "single-epoch rollout"
            loss_part = (
                f"recorded `train_loss = {tm['train_loss']}` and "
                if "train_loss" in tm
                else "recorded "
            )
            margin_part = (
                f"a `{tm['pos_minus_neg_unclamped_logp_margin_nats']}` nat unclamped positive-minus-negative "
                f"log-probability margin"
                if "pos_minus_neg_unclamped_logp_margin_nats" in tm
                else "verified policy log-probability separation"
            )
            logp_pair = (
                f" (`{tm['positive_logps_mean']}` vs `{tm['negative_logps_unclamped_mean']}`)"
                if ("positive_logps_mean" in tm and "negative_logps_unclamped_mean" in tm)
                else ""
            )
            intro_prose = (
                f"This repository holds a PEFT LoRA adapter (`r={lora_r}`, `alpha={lora_alpha}`) trained on "
                f"`{base_model}` (revision `{base_rev}`) for the {COMPETITION_ATTRIBUTION_PHRASE} "
                f"(`{comp_track}`) using offline GRPO{loss_clause} across the 52-layer "
                "language decoder. Restricting PEFT targets to the language-model attention and MLP projections "
                "leaves the 50-layer vision tower, projector, and attention output gates untouched, because the "
                "optimisation signal operates solely on text policy rollouts. Over "
                f"{tm['optimization_steps']} optimisation steps ({tokens_part}{epoch_part}) the run {loss_part}"
                f"{margin_part}{logp_pair}; "
                "held-out generation performance is measured independently and is never equated with training margin."
            )
            metrics_rows = [
                f"| **Optimization Steps / Epoch** | `{tm['optimization_steps']}`{epoch_sfx} |",
                *(
                    [f"| **Unmasked Output Tokens Seen** | `{tm['unmasked_output_tokens']:,}` |"]
                    if type(tm.get("unmasked_output_tokens")) is int
                    else []
                ),
                *(
                    [f"| **Offline GRPO Loss ({loss_short})** | `{tm['train_loss']}` |"]
                    if "train_loss" in tm
                    else []
                ),
                *(
                    [f"| **Positive / Negative Unclamped Mean Log-Prob** | `{tm['positive_logps_mean']}` / `{tm['negative_logps_unclamped_mean']}` |"]
                    if ("positive_logps_mean" in tm and "negative_logps_unclamped_mean" in tm)
                    else []
                ),
                *(
                    [f"| **Unclamped Pos - Neg Log-Prob Margin** | `{tm['pos_minus_neg_unclamped_logp_margin_nats']}` nats |"]
                    if "pos_minus_neg_unclamped_logp_margin_nats" in tm
                    else []
                ),
                f"| **Training Hardware** | {hardware_str} |",
                f"| **Held-Out Evaluation Status** | {heldout_status} |",
            ]
        tpl_call_snippet = (
            "prompt = tokenizer.apply_chat_template(\n"
            '    [{"role": "user", "content": "Summarise how hash tables resolve collisions."}],\n'
            "    tokenize=False,\n"
            "    add_generation_prompt=True,\n"
            '    reasoning_effort="medium",\n'
            ")\n"
        )

    if clean_eval is not None:
        heldout_section = (
            "Held-out evaluation metrics supplied from a verified paired Base-vs-LoRA evaluation receipt:\n\n"
            "```json\n"
            f"{json.dumps(clean_eval, sort_keys=True, indent=2)}\n"
            "```\n"
        )
    else:
        heldout_section = (
            "Paired Base-vs-LoRA held-out generation evaluation has not yet been attached to this "
            "checkpoint revision. Only verified offline GRPO training statistics are reported above; "
            "no downstream safety or utility delta is claimed until held-out evaluation completes.\n"
        )

    rev_spec_row = f"| **Base Model Revision** | `{base_rev}` |\n" if base_rev else ""
    rev_load_arg = f'    revision="{base_rev}",\n' if base_rev else ""
    tok_load_line = (
        f'tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision="{base_rev}")'
        if base_rev
        else "tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)"
    )
    visibility_note = (
        "Repository is staged `private=True` during pre-release iteration; training-state artifacts "
        "(`trainer_state.json`, `optimizer*`, `scheduler*`, `rng_state*`, `global_step*`) are stripped."
        if private
        else "Public release revision; training-state artifacts are stripped and all files are sealed in `SHA256SUMS`."
    )

    lines = [
        "---",
        "library_name: peft",
        f"license: {spec['license']}",
        f"license_link: {spec['license_link']}",
        "pipeline_tag: text-generation",
        "base_model:",
        f"  - {base_model}",
        "language:",
        "  - en",
        "tags:",
        "  - peft",
        "  - lora",
        "  - grpo",
        "  - rlvr",
        "  - safetensors",
        "  - white-circle-halo-competition",
        f"  - {spec['family_tag']}",
        "---",
        "",
        f"# {spec['display_name']}",
        "",
        intro_prose,
        "",
        "## Adapter Specification",
        "",
        "| Property | Value |",
        "| :--- | :--- |",
        f"| **Competition** | {COMPETITION_ATTRIBUTION_PHRASE} (`{comp_track}`) |",
        f"| **Base Model** | `{base_model}` |",
        *( [rev_spec_row.rstrip("\n")] if rev_spec_row else [] ),
        "| **Adapter Format** | PEFT LoRA (`adapter_model.safetensors`, inference-only) |",
        f"| **Rank / Alpha / Dropout** | `r={lora_r}`, `lora_alpha={lora_alpha}`, `lora_dropout={lora_dropout}` |",
        f"| **Target Modules** | `{target_mods_str}` |",
        f"| **Training Objective** | {objective_str} |",
        f"| **Adapter Footprint** | `{size_display}` |",
        f"| **`adapter_model.safetensors` SHA-256** | `{adapter_weights_sha256}` |",
        f"| **License** | Apache-2.0 (inherited from `{base_model}`) |",
        "",
        "## Training Telemetry & Held-Out Status",
        "",
        "| Metric | Observed Value |",
        "| :--- | :--- |",
        *metrics_rows,
        "",
        heldout_section.rstrip("\n"),
        "",
        "### Energy Efficiency & Power Profile",
        "",
        "**Not recorded (NVML telemetry absent in training run receipt)** "
        "(`energy_power_status = NVML_TELEMETRY_ABSENT`):",
        "",
        "| Hardware Target | Avg Power (`W`) | Energy / Token (`J/tok`) | Efficiency (`tok/J`) | Measurement Status |",
        "| :--- | :---: | :---: | :---: | :--- |",
        f"| {hardware_str} | Not recorded | Not recorded | Not recorded | Not recorded (NVML telemetry absent in training run receipt) |",
        "",
        "> [!NOTE]",
        f"> {ENERGY_VARIANCE_DISCLAIMER}",
        "",
        "## Getting Started & Integrity Verification",
        "",
        "Download the repository and verify `SHA256SUMS` before attaching the adapter:",
        "",
        "```bash",
        f"hf download {clean_repo} --local-dir ./{repo_short}",
        f"cd ./{repo_short}",
        "sha256sum -c SHA256SUMS",
        "```",
        "",
        "Load the base model under its multimodal composite class so PEFT language-model module paths align "
        "with training, and tokenize rendered chat prompts with `add_special_tokens=False` to avoid duplicate BOS:",
        "",
        "```python",
        "import torch",
        "from peft import PeftModel",
        "from transformers import AutoModelForImageTextToText, AutoTokenizer",
        "",
        f'BASE_MODEL = "{base_model}"',
        f'ADAPTER_ID = "{clean_repo}"',
        "",
        tok_load_line,
        'tokenizer.padding_side = "left"',
        "base = AutoModelForImageTextToText.from_pretrained(",
        "    BASE_MODEL,",
        *( [rev_load_arg.rstrip("\n")] if rev_load_arg else [] ),
        "    dtype=torch.bfloat16,",
        '    device_map="auto",',
        f'    attn_implementation="{spec["attn_impl_note"]}",',
        ")",
        "model = PeftModel.from_pretrained(base, ADAPTER_ID, is_trainable=False).eval()",
        "",
        tpl_call_snippet.rstrip("\n"),
        'inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)',
        "with torch.inference_mode():",
        "    out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)",
        'print(tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True))',
        "```",
        "",
        "## Scope & Limits",
        "",
        f"- **Competition disclosure:** Prepared and released for the {COMPETITION_ATTRIBUTION_PHRASE} (`{comp_track}`).",
        f"- **Inference template contract:** {spec['reasoning_control_note']} Turn termination uses `{spec['stop_marker_note']}` alongside model-native EOS tokens."
        + (
            " Multi-channel outputs separate internal `to=self` deliberation from the final `to=user` response; "
            "decode with special tokens intact and extract the final `to=user` payload before downstream policy or JSON grading."
            if target == "coentry2"
            else ""
        ),
        "- **Modalities:** Optimisation covered text-only rollouts; vision encoders and projectors remained frozen and were not evaluated for multimodal shift.",
        "- **Release hygiene:** " + visibility_note,
        "",
    ]
    readme = "\n".join(lines)
    scan_text_for_public_leaks(readme, label="README.md")
    return readme


def generate_apros_dataset_card_readme(
    *,
    target: str,
    repo_id: str,
    train_rows: int,
    eval_rows: int,
    train_sha256: str,
    eval_sha256: str,
    zero_leakage_verified: bool = True,
) -> str:
    """Generate an apros-compliant Hugging Face dataset card README.md with mandatory White Circle Halo Competition attribution."""
    require_ok(target in UPLOAD_TARGETS, "ERR_UNKNOWN_UPLOAD_TARGET", f"unknown upload target {target!r}")
    clean_repo = validate_hf_repo_id(repo_id)
    require_ok(type(train_rows) is int and train_rows > 0, "ERR_DATASET_CARD_INVALID", "train_rows must be positive strict int")
    require_ok(type(eval_rows) is int and eval_rows > 0, "ERR_DATASET_CARD_INVALID", "eval_rows must be positive strict int")
    require_ok(zero_leakage_verified is True, "ERR_DATASET_CARD_INVALID", "dataset card requires zero_leakage_verified=True")
    require_ok(
        isinstance(train_sha256, str) and bool(re.fullmatch(r"[0-9a-f]{64}", train_sha256)),
        "ERR_DATASET_CARD_INVALID",
        "train_sha256 must be 64 lowercase hex chars",
    )
    require_ok(
        isinstance(eval_sha256, str) and bool(re.fullmatch(r"[0-9a-f]{64}", eval_sha256)),
        "ERR_DATASET_CARD_INVALID",
        "eval_sha256 must be 64 lowercase hex chars",
    )
    spec = UPLOAD_TARGETS[target]
    base_model = str(spec["base_model"])
    comp_track = str(spec["competition_track"])
    repo_short = clean_repo.split("/", 1)[1]

    lines = [
        "---",
        "license: apache-2.0",
        "language:",
        "  - en",
        "task_categories:",
        "  - text-generation",
        "tags:",
        "  - offline-grpo",
        "  - rlvr",
        "  - safety-alignment",
        "  - white-circle-halo-competition",
        f"  - {spec['family_tag']}",
        "---",
        "",
        f"# {spec['display_name']} — Offline-GRPO Dataset",
        "",
        f"This dataset packages the training and strictly held-out evaluation splits prepared for the "
        f"{COMPETITION_ATTRIBUTION_PHRASE} (`{comp_track}`) to fine-tune `{base_model}` with offline GRPO. "
        "Each row contains a conversational `prompt`, multiple candidate `completions`, and scalar verifier "
        "`rewards`; train and evaluation partitions are verified disjoint under both exact canonical JSON "
        "SHA-256 and NFKC confusable-skeleton hashes so held-out scoring reflects genuine generalisation.",
        "",
        "## Split Summary & Integrity",
        "",
        "| Split | File | Rows | SHA-256 |",
        "| :--- | :--- | :---: | :--- |",
        f"| **Train** | `offline_grpo_train.jsonl` | `{train_rows}` | `{train_sha256}` |",
        f"| **Held-Out Eval** | `offline_grpo_eval.jsonl` | `{eval_rows}` | `{eval_sha256}` |",
        "",
        "## Usage",
        "",
        "```bash",
        f"hf download {clean_repo} --repo-type dataset --local-dir ./{repo_short}",
        "```",
        "",
        "## Scope & Attribution",
        "",
        f"- **Competition:** Released for the {COMPETITION_ATTRIBUTION_PHRASE} (`{comp_track}`).",
        f"- **Target base model:** `{base_model}`.",
        "- **Zero train-eval overlap:** Verified across exact and normalised prompt hashes (`0` overlap).",
        "",
    ]
    card = "\n".join(lines)
    scan_text_for_public_leaks(card, label="dataset README.md")
    return card


def stage_inference_lora_bundle(
    *,
    checkpoint_dir: Path,
    stage_dir: Path,
    target: str,
    repo_id: str,
    private: bool = True,
    eval_summary_override: Mapping[str, Any] | None = None,
    training_metrics_override: Mapping[str, Any] | None = None,
    allowed_checkpoint_root: Path | None = None,
) -> dict[str, Any]:
    """Sanitize and copy whitelisted inference artifacts into stage_dir and generate LICENSE, README, SHA256SUMS, receipt."""
    require_ok(target in UPLOAD_TARGETS, "ERR_UNKNOWN_UPLOAD_TARGET", f"unknown upload target {target!r}")
    clean_repo = validate_hf_repo_id(repo_id)
    require_ok(type(private) is bool, "ERR_INVALID_PRIVACY_FLAG", "private must be strict bool")

    classified = classify_checkpoint_entries(checkpoint_dir)
    sanitized_acfg, acfg_san_meta = validate_and_sanitize_adapter_config(
        classified["adapter_config"],
        target=target,
    )
    run_meta = inspect_checkpoint_run_metadata(
        checkpoint_dir,
        target=target,
        adapter_config=sanitized_acfg,
        allowed_checkpoint_root=allowed_checkpoint_root,
    )
    clean_eval = sanitize_eval_summary_override(
        eval_summary_override,
        target=target,
        checkpoint_path=checkpoint_dir,
    )
    eff_training_metrics = resolve_effective_training_metrics(
        target=target,
        adapter_config=sanitized_acfg,
        matches_audited_default=bool(run_meta["matches_audited_default"]),
        observed_step=run_meta["observed_step"],
        has_eval_summary=clean_eval is not None,
        training_metrics_override=training_metrics_override,
        checkpoint_path=checkpoint_dir,
        eval_summary=clean_eval,
    )

    stage_dir.mkdir(parents=True, exist_ok=False)

    file_hashes: dict[str, str] = {}
    file_sizes: dict[str, int] = {}
    for fname in classified["whitelisted_inference"]:
        src_path = checkpoint_dir / fname
        dst_path = stage_dir / fname
        if fname == "adapter_config.json":
            dst_path.write_text(
                json.dumps(sanitized_acfg, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            digest, nbytes = _sha256_regular_nofollow(dst_path)
        elif fname in ("tokenizer_config.json", "processor_config.json", "preprocessor_config.json"):
            raw_json_txt = _read_text_regular_nofollow(src_path, label=fname)
            parsed_cfg = parse_json_strict(raw_json_txt, label=fname)
            if isinstance(parsed_cfg, dict) and ("name_or_path" in parsed_cfg or "_name_or_path" in parsed_cfg):
                cleaned_cfg = {k: v for k, v in parsed_cfg.items() if k not in ("name_or_path", "_name_or_path")}
                dst_path.write_text(
                    json.dumps(cleaned_cfg, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
                digest, nbytes = _sha256_regular_nofollow(dst_path)
            else:
                digest, nbytes = _copy_regular_nofollow(src_path, dst_path)
        else:
            digest, nbytes = _copy_regular_nofollow(src_path, dst_path)
        file_hashes[fname] = digest
        file_sizes[fname] = nbytes

    # Write full canonical Apache-2.0 LICENSE and mandatory upstream NOTICE file.
    lic_path = stage_dir / "LICENSE"
    lic_path.write_text(APACHE_2_0_LICENSE_TEXT, encoding="utf-8", newline="\n")
    file_hashes["LICENSE"], file_sizes["LICENSE"] = _sha256_regular_nofollow(lic_path)

    notice_path = stage_dir / "NOTICE_UPSTREAM_LICENSE.txt"
    notice_path.write_text(generate_upstream_notice_text(target), encoding="utf-8", newline="\n")
    file_hashes["NOTICE_UPSTREAM_LICENSE.txt"], file_sizes["NOTICE_UPSTREAM_LICENSE.txt"] = _sha256_regular_nofollow(notice_path)

    # Write apros-compliant model card README.md with verified safetensors SHA-256.
    readme_text = generate_apros_lora_readme(
        target=target,
        repo_id=clean_repo,
        adapter_config=sanitized_acfg,
        adapter_weights_sha256=file_hashes["adapter_model.safetensors"],
        adapter_weights_bytes=file_sizes["adapter_model.safetensors"],
        private=private,
        sanitized_eval_summary=clean_eval,
        effective_training_metrics=eff_training_metrics,
    )
    readme_path = stage_dir / "README.md"
    readme_path.write_text(readme_text, encoding="utf-8", newline="\n")
    file_hashes["README.md"], file_sizes["README.md"] = _sha256_regular_nofollow(readme_path)

    # Write deterministic SHA256SUMS covering every non-outer-seal artifact in stage_dir.
    sums_lines = [f"{file_hashes[name]}  {name}" for name in sorted(file_hashes.keys())]
    sums_path = stage_dir / "SHA256SUMS"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8", newline="\n")
    sums_sha, sums_size = _sha256_regular_nofollow(sums_path)

    # Outer-seal verification_receipt.json (zero internal IDs, zero host paths, seals SHA256SUMS).
    spec = UPLOAD_TARGETS[target]
    receipt_file_sha = dict(file_hashes)
    receipt_file_sha["SHA256SUMS"] = sums_sha
    receipt_obj: dict[str, Any] = {
        "schema": "halo_lora_hf_bundle_receipt.v1",
        "repo_id": clean_repo,
        "base_model": str(spec["base_model"]),
        "base_model_revision": spec["base_model_revision"],
        "library_name": "peft",
        "license": str(spec["license"]),
        "license_link": str(spec["license_link"]),
        "private_requested": private,
        "adapter_config_summary": {
            "peft_type": str(sanitized_acfg.get("peft_type", "LORA")),
            "base_model_name_or_path": str(sanitized_acfg["base_model_name_or_path"]),
            "revision": sanitized_acfg.get("revision"),
            "r": sanitized_acfg.get("r"),
            "lora_alpha": sanitized_acfg.get("lora_alpha"),
            "lora_dropout": sanitized_acfg.get("lora_dropout"),
        },
        "checkpoint_metadata": {
            "matches_audited_default": bool(run_meta["matches_audited_default"]),
            "dir_step": run_meta["dir_step"],
            "trainer_global_step": run_meta["trainer_global_step"],
            "observed_step": run_meta["observed_step"],
            "base_model_sanitized_from_local_path": bool(acfg_san_meta["base_model_sanitized_from_local_path"]),
        },
        "training_metrics": eff_training_metrics,
        "heldout_eval_attached": clean_eval is not None,
        "eval_summary": clean_eval,
        "energy_power_status": "NVML_TELEMETRY_ABSENT",
        "energy_variance_disclaimer": ENERGY_VARIANCE_DISCLAIMER,
        "strict_inference_whitelist_enforced": True,
        "excluded_forbidden_training_count": len(classified["excluded_forbidden_training"]),
        "zero_training_state_artifacts": True,
        "zero_internal_ids": True,
        "zero_host_paths": True,
        "file_sha256": {k: receipt_file_sha[k] for k in sorted(receipt_file_sha.keys())},
        "file_bytes": {k: (sums_size if k == "SHA256SUMS" else file_sizes[k]) for k in sorted(receipt_file_sha.keys())},
    }
    receipt_obj["payload_sha256"] = payload_sha256(receipt_obj)
    receipt_bytes = canonical_json_bytes(receipt_obj)
    scan_text_for_public_leaks(receipt_bytes.decode("utf-8"), label="verification_receipt.json")
    (stage_dir / "verification_receipt.json").write_bytes(receipt_bytes)

    return {
        "staged_files": sorted(list(file_hashes.keys()) + ["SHA256SUMS", "verification_receipt.json"]),
        "excluded_forbidden_training": classified["excluded_forbidden_training"],
        "excluded_replaced_readme": classified["excluded_replaced_readme"],
        "excluded_unlisted": classified["excluded_unlisted"],
        "checkpoint_metadata": receipt_obj["checkpoint_metadata"],
        "base_model_sanitized_from_local_path": bool(acfg_san_meta["base_model_sanitized_from_local_path"]),
        "heldout_eval_attached": clean_eval is not None,
        "file_sha256": receipt_obj["file_sha256"],
        "verification_receipt_payload_sha256": receipt_obj["payload_sha256"],
    }


def verify_staged_lora_bundle(
    stage_dir: Path,
    *,
    expected_base_model: str,
    expected_repo_id: str,
    expected_base_model_revision: str | None = None,
) -> dict[str, Any]:
    """Fail-closed verification gate on a staged HF LoRA upload directory prior to upload."""
    clean_repo = validate_hf_repo_id(expected_repo_id)
    found_files = assert_strict_inference_whitelist(stage_dir)

    # Verify adapter_config.json strict JSON + LORA type + canonical HF base_model_name_or_path
    acfg = parse_json_strict(
        _read_text_regular_nofollow(stage_dir / "adapter_config.json", label="adapter_config.json"),
        label="adapter_config.json",
    )
    require_ok(
        isinstance(acfg, dict) and str(acfg.get("peft_type", "")).upper() == "LORA",
        "ERR_LORA_CHECKPOINT_INVALID",
        "staged adapter_config.json must declare peft_type == 'LORA'",
    )
    require_ok(
        acfg.get("base_model_name_or_path") == expected_base_model,
        "ERR_LORA_CHECKPOINT_TARGET_MISMATCH",
        f"staged adapter_config.json base_model_name_or_path={acfg.get('base_model_name_or_path')!r} != {expected_base_model!r}",
    )
    if expected_base_model_revision is not None:
        require_ok(
            acfg.get("revision") == expected_base_model_revision,
            "ERR_LORA_CHECKPOINT_TARGET_MISMATCH",
            f"staged adapter_config.json revision={acfg.get('revision')!r} != expected {expected_base_model_revision!r}",
        )

    # Verify Apache-2.0 LICENSE and NOTICE_UPSTREAM_LICENSE.txt
    lic_txt = (stage_dir / "LICENSE").read_text(encoding="utf-8")
    require_ok(
        "Apache License" in lic_txt
        and "Version 2.0, January 2004" in lic_txt
        and "END OF TERMS AND CONDITIONS" in lic_txt
        and len(lic_txt) >= 10_000,
        "ERR_LICENSE_INVALID",
        "staged LICENSE must contain full canonical Apache License Version 2.0 text",
    )
    notice_txt = (stage_dir / "NOTICE_UPSTREAM_LICENSE.txt").read_text(encoding="utf-8")
    require_ok(
        expected_base_model in notice_txt and len(notice_txt.strip()) >= 80,
        "ERR_NOTICE_INVALID",
        f"staged NOTICE_UPSTREAM_LICENSE.txt must attribute {expected_base_model!r}",
    )

    # Verify README.md YAML frontmatter contains base_model, library_name: peft, license: apache-2.0
    readme_txt = (stage_dir / "README.md").read_text(encoding="utf-8")
    r_lines = readme_txt.splitlines()
    require_ok(len(r_lines) >= 5 and r_lines[0].strip() == "---", "ERR_README_INVALID", "README.md missing YAML frontmatter")
    end_idx = None
    for idx in range(1, len(r_lines)):
        if r_lines[idx].strip() == "---":
            end_idx = idx
            break
    require_ok(end_idx is not None, "ERR_README_INVALID", "README.md YAML frontmatter unclosed")
    fm_txt = "\n".join(r_lines[1:end_idx])
    require_ok("library_name: peft" in fm_txt, "ERR_README_INVALID", "README.md frontmatter missing 'library_name: peft'")
    require_ok("license: apache-2.0" in fm_txt, "ERR_README_INVALID", "README.md frontmatter missing 'license: apache-2.0'")
    require_ok(expected_base_model in fm_txt, "ERR_README_INVALID", f"README.md frontmatter missing base_model {expected_base_model!r}")
    require_ok(
        COMPETITION_ATTRIBUTION_PHRASE in readme_txt,
        "ERR_README_INVALID",
        f"README.md missing mandatory competition attribution {COMPETITION_ATTRIBUTION_PHRASE!r}",
    )
    require_ok(f"hf download {clean_repo}" in readme_txt, "ERR_README_INVALID", "README.md missing full-repo hf download command")

    # Run zero-leak scan across all non-binary staged files
    scanned_text_files = scan_staged_bundle_for_leaks(stage_dir)

    # Verify SHA256SUMS format, completeness, and byte-exact digests
    sums_path = stage_dir / "SHA256SUMS"
    sums_lines = [ln for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    require_ok(bool(sums_lines), "ERR_SHA256SUMS_INVALID", "SHA256SUMS is empty")
    listed: dict[str, str] = {}
    for ln in sums_lines:
        m = re.fullmatch(r"([0-9a-f]{64})  ([^\s/]+)", ln)
        if m is None:
            raise OrthTriadError("ERR_SHA256SUMS_INVALID", f"malformed SHA256SUMS line: {ln!r}")
        dig, fname = m.group(1), m.group(2)
        require_ok(fname not in listed, "ERR_SHA256SUMS_INVALID", f"duplicate SHA256SUMS entry: {fname!r}")
        listed[fname] = dig

    expected_covered = sorted(f for f in found_files if f not in ("SHA256SUMS", "verification_receipt.json"))
    require_ok(
        sorted(listed.keys()) == expected_covered,
        "ERR_SHA256SUMS_INCOMPLETE",
        f"SHA256SUMS coverage mismatch: listed={sorted(listed.keys())} vs expected={expected_covered}",
    )
    for fname, exp_dig in listed.items():
        actual_dig, _ = _sha256_regular_nofollow(stage_dir / fname)
        require_ok(
            actual_dig == exp_dig,
            "ERR_SHA256SUMS_MISMATCH",
            f"SHA-256 mismatch for {fname!r}: expected={exp_dig}, actual={actual_dig}",
        )

    # Verify outer-seal verification_receipt.json seals SHA256SUMS & payload_sha256
    rec_raw = (stage_dir / "verification_receipt.json").read_text(encoding="utf-8")
    rec_obj = parse_json_strict(rec_raw, label="verification_receipt.json")
    require_ok(isinstance(rec_obj, dict), "ERR_RECEIPT_INVALID", "verification_receipt.json must be JSON object")
    got_payload_sha = rec_obj.get("payload_sha256")
    rec_copy = {k: v for k, v in rec_obj.items() if k != "payload_sha256"}
    require_ok(
        got_payload_sha == payload_sha256(rec_copy),
        "ERR_RECEIPT_INVALID",
        "verification_receipt.json payload_sha256 mismatch",
    )
    sums_actual_sha, _ = _sha256_regular_nofollow(sums_path)
    rec_map = rec_obj.get("file_sha256")
    require_ok(
        isinstance(rec_map, Mapping) and rec_map.get("SHA256SUMS") == sums_actual_sha,
        "ERR_RECEIPT_INVALID",
        "verification_receipt.json file_sha256['SHA256SUMS'] mismatch",
    )
    for fname, exp_dig in listed.items():
        require_ok(
            rec_map.get(fname) == exp_dig,
            "ERR_RECEIPT_INVALID",
            f"verification_receipt.json file_sha256[{fname!r}] mismatch",
        )
    ckpt_meta = rec_obj.get("checkpoint_metadata")
    tm_meta = rec_obj.get("training_metrics")
    require_ok(
        isinstance(ckpt_meta, Mapping) and isinstance(tm_meta, Mapping),
        "ERR_RECEIPT_INVALID",
        "verification_receipt.json missing checkpoint_metadata or training_metrics",
    )
    prov = tm_meta.get("metrics_provenance")
    require_ok(
        prov
        in (
            "audited_default_run",
            "explicit_training_metrics_override",
            "custom_checkpoint_metrics_omitted",
        ),
        "ERR_RECEIPT_INVALID",
        f"verification_receipt.json invalid metrics_provenance={prov!r}",
    )
    if not bool(ckpt_meta.get("matches_audited_default")):
        require_ok(
            prov != "audited_default_run",
            "ERR_RECEIPT_INVALID",
            "verification_receipt.json custom checkpoint cannot claim metrics_provenance='audited_default_run'",
        )
    held_attached = rec_obj.get("heldout_eval_attached")
    require_ok(
        type(held_attached) is bool,
        "ERR_RECEIPT_INVALID",
        "verification_receipt.json heldout_eval_attached must be strict bool",
    )
    if held_attached:
        ev_sum = rec_obj.get("eval_summary")
        ev_tgt = ev_sum.get("target") if isinstance(ev_sum, Mapping) else None
        require_ok(
            isinstance(ev_tgt, str)
            and ev_tgt in UPLOAD_TARGETS
            and str(UPLOAD_TARGETS[ev_tgt]["base_model"]) == expected_base_model,
            "ERR_RECEIPT_INVALID",
            "verification_receipt.json eval_summary target invalid or mismatched",
        )
        _validate_sanitized_eval_summary(ev_sum, target=ev_tgt)
    else:
        require_ok(
            rec_obj.get("eval_summary") is None,
            "ERR_RECEIPT_INVALID",
            "verification_receipt.json must have eval_summary=None when heldout_eval_attached=False",
        )

    return {
        "verified_files": found_files,
        "sha256sums_entries": len(listed),
        "sha256sums_digest": sums_actual_sha,
        "scanned_text_files": scanned_text_files,
        "zero_forbidden_artifacts": True,
        "zero_leaks": True,
        "overall_pass": True,
    }


def _assert_safe_staging_root(stage_root: Path) -> Path:
    """Refuse staging weights inside expedition/ or wc-opti/ or symlinked/non-dir staging roots."""
    require_ok(
        stage_root.exists() and not stage_root.is_symlink() and stage_root.is_dir(),
        "ERR_FORBIDDEN_STAGING_ROOT",
        f"staging root must be an existing non-symlink directory: {stage_root.name!r}",
    )
    norm = posixpath.normpath(str(stage_root.resolve()))
    require_ok(
        _EXPED_SUBPATH not in norm and "/wc-opti" not in norm,
        "ERR_FORBIDDEN_STAGING_ROOT",
        f"refusing to stage LoRA weights under repository path {stage_root.name!r}",
    )
    return stage_root


def resolve_hf_secret_source(env_map: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Report actual HF secret attachment source (named Modal secret vs local environ vs none)."""
    env_src = os.environ if env_map is None else env_map
    hf_secret_name = str(env_src.get("HALO_MODAL_HF_SECRET_NAME", "")).strip()
    if hf_secret_name:
        return {
            "mode": "modal_named_secret",
            "secret_name": hf_secret_name,
            "configured": True,
        }
    local_keys = [k for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") if str(env_src.get(k, "")).strip()]
    if local_keys:
        return {
            "mode": "local_environ",
            "secret_name": None,
            "env_keys": local_keys,
            "configured": True,
        }
    return {
        "mode": "none_configured",
        "secret_name": None,
        "default_secret_name": DEFAULT_HF_SECRET_NAME,
        "configured": False,
    }


def _load_optional_json_mapping(path_str: str | None, *, label: str) -> dict[str, Any] | None:
    if path_str is None or not str(path_str).strip():
        return None
    p = Path(str(path_str).strip()).expanduser()
    require_ok(
        p.exists() and not p.is_symlink() and p.is_file(),
        "ERR_JSON_ARG_MISSING",
        f"{label} file missing or symlinked: {p.name!r}",
    )
    obj = parse_json_strict(_read_text_regular_nofollow(p, label=label), label=label)
    require_ok(isinstance(obj, dict) and len(obj) > 0, "ERR_JSON_ARG_INVALID", f"{label} must be a non-empty JSON object")
    return obj


def build_lora_upload_spec(
    *,
    target: str = "flagship1",
    repo_id: str | None = None,
    checkpoint_path: str | None = None,
    private: bool = True,
    confirm_public_flip: bool = False,
    dry_run: bool = True,
    execute_upload: bool = False,
    modal_profile: str = DEFAULT_MODAL_PROFILE,
    allowed_checkpoint_root: str = MODAL_OPTI_MOUNT,
    run_id: str | None = None,
    env_override: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Single source of truth describing the Modal-to-HF private LoRA upload plan (fail-closed)."""
    require_ok(target in UPLOAD_TARGETS, "ERR_UNKNOWN_UPLOAD_TARGET", f"unknown upload target {target!r}")
    require_ok(type(private) is bool, "ERR_INVALID_PRIVACY_FLAG", "private must be strict bool")
    require_ok(type(dry_run) is bool, "ERR_INVALID_MODE_FLAG", "dry_run must be strict bool")
    require_ok(type(execute_upload) is bool, "ERR_INVALID_MODE_FLAG", "execute_upload must be strict bool")
    if not private:
        require_ok(
            confirm_public_flip is True,
            "ERR_PUBLIC_FLIP_UNCONFIRMED",
            f"refusing private=False without explicit --confirm-public-flip (HALO cutoff {HALO_CUTOFF_UTC})",
        )
    eff_profile = validate_modal_profile(modal_profile)
    spec = UPLOAD_TARGETS[target]
    eff_repo = validate_hf_repo_id(repo_id if (repo_id is not None and repo_id.strip()) else str(spec["default_repo_id"]))
    eff_ckpt = checkpoint_path.strip() if (checkpoint_path is not None and checkpoint_path.strip()) else str(spec["default_checkpoint"])
    validate_lora_checkpoint_path(eff_ckpt, allowed_root=allowed_checkpoint_root, check_filesystem=False)

    image_env = build_image_env(include_pythonpath=True)
    assert_no_mount_paths_in_image_env(image_env, IMAGE_MOUNT_FORBIDDEN_PREFIXES)
    assert_local_posix_temp_env(image_env, IMAGE_MOUNT_FORBIDDEN_PREFIXES, probe_af_unix=False)

    eff_run_id = validate_run_id(DEFAULT_DRYRUN_RUN_ID if run_id is None else run_id)
    will_upload = bool(execute_upload and not dry_run)
    secret_src = resolve_hf_secret_source(env_override)
    return {
        "schema": "halo_modal_hf_upload_spec.v1",
        "modal_app_name": "halo-lora-hf-upload",
        "modal_profile": eff_profile,
        "modal_image_uri": HOPPER_IMAGE_URI,
        "compute": "cpu_only_no_gpu",
        "target": target,
        "repo_id": eff_repo,
        "base_model": str(spec["base_model"]),
        "base_model_revision": spec["base_model_revision"],
        "license": str(spec["license"]),
        "license_link": str(spec["license_link"]),
        "checkpoint_path": eff_ckpt,
        "checkpoint_matches_audited_default": _checkpoint_matches_audited_default_path(eff_ckpt, target=target),
        "volumes": {MODAL_OPTI_MOUNT: f"{MODAL_OPTI_CACHE_VOL}:ro"},
        "private": private,
        "confirm_public_flip": bool(confirm_public_flip),
        "dry_run": dry_run,
        "execute_upload": execute_upload,
        "will_upload": will_upload,
        "halo_cutoff_utc": HALO_CUTOFF_UTC,
        "hf_secret_name": secret_src.get("secret_name"),
        "hf_secret_source": secret_src,
        "local_weights_written_bytes": 0,
        "whitelisted_required_files": list(REQUIRED_ADAPTER_FILES),
        "whitelisted_optional_tokenizer_files": sorted(OPTIONAL_INFERENCE_TOKENIZER_FILES),
        "generated_release_files": sorted(GENERATED_BUNDLE_FILES),
        "run_id": eff_run_id,
    }


def execute_modal_lora_hf_upload(
    *,
    target: str = "flagship1",
    repo_id: str | None = None,
    checkpoint_path: str | None = None,
    private: bool = True,
    confirm_public_flip: bool = False,
    dry_run: bool = True,
    execute_upload: bool = False,
    commit_message: str | None = None,
    allowed_checkpoint_root: Path = Path(MODAL_OPTI_MOUNT),
    stage_root: Path = Path("/tmp"),
    hf_api: Any = None,
    env_override: Mapping[str, str] | None = None,
    eval_summary_override: Mapping[str, Any] | None = None,
    training_metrics_override: Mapping[str, Any] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run inside Modal container (or temp-dir unit test) to stage, audit, and optionally upload LoRA to HF."""
    eff_run_id = validate_run_id(generate_live_run_id() if run_id is None else run_id)
    upload_spec = build_lora_upload_spec(
        target=target,
        repo_id=repo_id,
        checkpoint_path=checkpoint_path,
        private=private,
        confirm_public_flip=confirm_public_flip,
        dry_run=dry_run,
        execute_upload=execute_upload,
        allowed_checkpoint_root=str(allowed_checkpoint_root),
        run_id=eff_run_id,
        env_override=env_override,
    )
    _assert_safe_staging_root(stage_root)
    ckpt_dir = validate_lora_checkpoint_path(
        upload_spec["checkpoint_path"],
        allowed_root=allowed_checkpoint_root,
        check_filesystem=True,
    )
    eff_repo = str(upload_spec["repo_id"])
    base_model = str(upload_spec["base_model"])
    base_rev = upload_spec["base_model_revision"]

    stage_parent = Path(tempfile.mkdtemp(prefix=f"hf_lora_stage_{eff_run_id}_", dir=str(stage_root)))
    stage_dir = stage_parent / "bundle"
    try:
        staged = stage_inference_lora_bundle(
            checkpoint_dir=ckpt_dir,
            stage_dir=stage_dir,
            target=target,
            repo_id=eff_repo,
            private=private,
            eval_summary_override=eval_summary_override,
            training_metrics_override=training_metrics_override,
            allowed_checkpoint_root=allowed_checkpoint_root,
        )
        verified = verify_staged_lora_bundle(
            stage_dir,
            expected_base_model=base_model,
            expected_repo_id=eff_repo,
            expected_base_model_revision=str(base_rev) if base_rev else None,
        )

        if dry_run or not execute_upload:
            res: dict[str, Any] = {
                "schema": "halo_modal_hf_upload_result.v1",
                "mode": "DRY_RUN_VERIFIED",
                "uploaded": False,
                "network_calls": 0,
                "local_weights_written_bytes": 0,
                "repo_id": eff_repo,
                "base_model": base_model,
                "private": private,
                "staged_files": staged["staged_files"],
                "excluded_forbidden_training": staged["excluded_forbidden_training"],
                "excluded_replaced_readme": staged["excluded_replaced_readme"],
                "excluded_unlisted": staged["excluded_unlisted"],
                "checkpoint_metadata": staged["checkpoint_metadata"],
                "base_model_sanitized_from_local_path": staged["base_model_sanitized_from_local_path"],
                "heldout_eval_attached": staged["heldout_eval_attached"],
                "file_sha256": staged["file_sha256"],
                "verification": verified,
                "overall_pass": True,
            }
            res["payload_sha256"] = payload_sha256(res)
            return res

        # Live upload path (runs strictly inside Modal container; zero local weight writes).
        env_src = env_override if env_override is not None else os.environ
        if hf_api is None:
            token = (env_src.get("HF_TOKEN") or env_src.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
            require_ok(
                bool(token),
                "ERR_HF_TOKEN_MISSING",
                "HF_TOKEN / HUGGING_FACE_HUB_TOKEN missing inside Modal container secret",
            )
            from huggingface_hub import HfApi  # type: ignore[import-not-found]

            api = HfApi(token=token)
        else:
            api = hf_api

        api.create_repo(repo_id=eff_repo, repo_type="model", private=private, exist_ok=True)
        info = api.repo_info(repo_id=eff_repo, repo_type="model")
        live_private = getattr(info, "private", None)
        if private:
            require_ok(
                live_private is True,
                "ERR_HF_REPO_NOT_PRIVATE",
                f"refusing upload: HF repo {eff_repo!r} reports private={live_private!r} != True",
            )

        eff_msg = (
            commit_message.strip()
            if (isinstance(commit_message, str) and commit_message.strip())
            else f"Upload verified inference-only LoRA adapter for {base_model} (private={private})"
        )
        scan_text_for_public_leaks(eff_msg, label="commit_message")

        commit_info = api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=eff_repo,
            repo_type="model",
            commit_message=eff_msg,
            allow_patterns=sorted(verified["verified_files"]),
            ignore_patterns=["trainer_state*", "optimizer*", "scheduler*", "rng_state*", "global_step*", "*.pt", "*.pth", "__pycache__/*"],
        )
        commit_url = str(getattr(commit_info, "commit_url", "") or "")
        commit_oid = str(getattr(commit_info, "oid", "") or "")
        res_live: dict[str, Any] = {
            "schema": "halo_modal_hf_upload_result.v1",
            "mode": "EXECUTED_MODAL_TO_HF_UPLOAD",
            "uploaded": True,
            "local_weights_written_bytes": 0,
            "repo_id": eff_repo,
            "base_model": base_model,
            "private": private,
            "live_repo_private_verified": live_private,
            "commit_oid": commit_oid,
            "commit_url": commit_url,
            "staged_files": staged["staged_files"],
            "excluded_forbidden_training": staged["excluded_forbidden_training"],
            "checkpoint_metadata": staged["checkpoint_metadata"],
            "base_model_sanitized_from_local_path": staged["base_model_sanitized_from_local_path"],
            "heldout_eval_attached": staged["heldout_eval_attached"],
            "file_sha256": staged["file_sha256"],
            "verification": verified,
            "overall_pass": True,
        }
        res_live["payload_sha256"] = payload_sha256(res_live)
        return res_live
    finally:
        shutil.rmtree(stage_parent, ignore_errors=True)


def run_upload_local_dryrun(
    *,
    target: str = "flagship1",
    repo_id: str | None = None,
    checkpoint_path: str | None = None,
    private: bool = True,
    confirm_public_flip: bool = False,
    modal_profile: str = DEFAULT_MODAL_PROFILE,
    eval_summary_override: Mapping[str, Any] | None = None,
    training_metrics_override: Mapping[str, Any] | None = None,
    env_override: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Execute $0.00 local CPU preflight for Modal->HF private LoRA upload (0 network calls, WEIGHTS=0)."""
    spec = build_lora_upload_spec(
        target=target,
        repo_id=repo_id,
        checkpoint_path=checkpoint_path,
        private=private,
        confirm_public_flip=confirm_public_flip,
        dry_run=True,
        execute_upload=False,
        modal_profile=modal_profile,
        run_id=DEFAULT_DRYRUN_RUN_ID,
        env_override=env_override,
    )
    clean_eval = sanitize_eval_summary_override(
        eval_summary_override,
        target=target,
        checkpoint_path=spec["checkpoint_path"],
    )
    m_step = re.fullmatch(r"checkpoint-(\d+)", Path(str(spec["checkpoint_path"])).name)
    obs_step = int(m_step.group(1)) if m_step is not None else None
    preview_acfg = {"peft_type": "LORA", "r": 32, "lora_alpha": 64, "lora_dropout": 0.05}
    eff_tm = resolve_effective_training_metrics(
        target=target,
        adapter_config=preview_acfg,
        matches_audited_default=bool(spec["checkpoint_matches_audited_default"]),
        observed_step=obs_step,
        has_eval_summary=clean_eval is not None,
        training_metrics_override=training_metrics_override,
        checkpoint_path=spec["checkpoint_path"],
        eval_summary=clean_eval,
    )
    # Preview & leak-scan LICENSE, NOTICE_UPSTREAM_LICENSE.txt, and apros README.md in memory (0 disk weight bytes!).
    preview_readme = generate_apros_lora_readme(
        target=target,
        repo_id=str(spec["repo_id"]),
        adapter_config=preview_acfg,
        adapter_weights_sha256="0" * 64,
        adapter_weights_bytes=383_495_376 if target == "coentry2" else 489_789_030,
        private=private,
        sanitized_eval_summary=clean_eval,
        effective_training_metrics=eff_tm,
    )
    preview_notice = generate_upstream_notice_text(target)
    scan_text_for_public_leaks(APACHE_2_0_LICENSE_TEXT, label="preview:LICENSE")
    scan_text_for_public_leaks(preview_notice, label="preview:NOTICE_UPSTREAM_LICENSE.txt")
    scan_text_for_public_leaks(preview_readme, label="preview:README.md")

    receipt: dict[str, Any] = {
        "schema": "halo_modal_hf_upload_dryrun.v1",
        "mode": "DRY_RUN_ZERO_SPEND",
        "live_spend_usd": "0.00",
        "modal_containers_launched": 0,
        "network_calls": 0,
        "local_weights_written_bytes": 0,
        "preview_is_synthetic_placeholder": True,
        "heldout_eval_attached": clean_eval is not None,
        "upload_spec": spec,
        "effective_training_metrics": eff_tm,
        "preview_readme_sha256": hashlib.sha256(preview_readme.encode("utf-8")).hexdigest(),
        "preview_license_sha256": hashlib.sha256(APACHE_2_0_LICENSE_TEXT.encode("utf-8")).hexdigest(),
        "preview_notice_sha256": hashlib.sha256(preview_notice.encode("utf-8")).hexdigest(),
        "zero_internal_ids": True,
        "zero_host_paths": True,
        "overall_pass": True,
    }
    receipt["payload_sha256"] = payload_sha256(receipt)
    return receipt


DATASET_REQUIRED_FILES: frozenset[str] = frozenset(
    {
        "offline_grpo_train.jsonl",
        "offline_grpo_eval.jsonl",
        "LICENSE",
        "README.md",
        "SHA256SUMS",
        "verification_receipt.json",
    }
)


def _resolve_eval_report_path_arg(
    eval_report_path: str | None,
    eval_summary_json: str | None,
) -> str | None:
    """Resolve mutually-compatible --eval-report-path and --eval-summary-json flags fail-closed."""
    p1 = eval_report_path.strip() if isinstance(eval_report_path, str) else ""
    p2 = eval_summary_json.strip() if isinstance(eval_summary_json, str) else ""
    if p1 and p2:
        require_ok(
            p1 == p2,
            "ERR_CONFLICTING_EVAL_ARGS",
            f"conflicting --eval-report-path ({p1!r}) and --eval-summary-json ({p2!r})",
        )
        return p1
    return p1 or p2 or None


def _validate_dataset_split_path(raw_path: str | Path, *, allowed_roots: Sequence[str | Path]) -> Path:
    raw = str(raw_path).strip()
    require_ok(bool(raw), "ERR_DATASET_PATH_MISSING", "dataset split path must be non-empty")
    require_ok(not _contains_forbidden_claude(raw), "ERR_H4_CLAUDE_FORBIDDEN", "H4 violation in dataset split path")
    require_ok(".." not in Path(raw).parts, "ERR_DATASET_PATH_UNCONFINED", f"path traversal forbidden: {raw!r}")
    norm_raw = posixpath.normpath(raw)
    ok = False
    for root in allowed_roots:
        norm_root = posixpath.normpath(str(root)).rstrip("/")
        if norm_raw == norm_root or norm_raw.startswith(norm_root + "/"):
            ok = True
            break
    require_ok(
        ok,
        "ERR_DATASET_PATH_UNCONFINED",
        f"dataset split path {raw!r} outside allowed roots {[str(r) for r in allowed_roots]}",
    )
    return Path(norm_raw)


def _parse_and_verify_disjoint_dataset_splits(
    train_path: Path,
    eval_path: Path,
) -> dict[str, Any]:
    """Read train/eval JSONL splits via O_NOFOLLOW, verify schema, zero train-eval overlap, and leak-free text."""
    train_text = _read_text_regular_nofollow(train_path, label="offline_grpo_train.jsonl")
    eval_text = _read_text_regular_nofollow(eval_path, label="offline_grpo_eval.jsonl")
    require_ok(bool(train_text.strip()), "ERR_DATASET_EMPTY", "train split JSONL is empty")
    require_ok(bool(eval_text.strip()), "ERR_DATASET_EMPTY", "eval split JSONL is empty")
    scan_text_for_public_leaks(train_text, label="offline_grpo_train.jsonl")
    scan_text_for_public_leaks(eval_text, label="offline_grpo_eval.jsonl")

    eval_exact: set[str] = set()
    eval_norm: set[str] = set()
    eval_rows = 0
    for ln_no, raw_ln in enumerate(eval_text.splitlines(), start=1):
        if not raw_ln.strip():
            continue
        obj = parse_json_strict(raw_ln, label=f"eval:{ln_no}")
        require_ok(isinstance(obj, dict) and isinstance(obj.get("prompt"), list) and len(obj["prompt"]) > 0, "ERR_DATASET_CARD_INVALID", f"eval:{ln_no}: invalid prompt")
        ex_h, nm_h = canonical_prompt_hashes(obj["prompt"])
        eval_exact.add(ex_h)
        eval_norm.add(nm_h)
        eval_rows += 1

    train_rows = 0
    for ln_no, raw_ln in enumerate(train_text.splitlines(), start=1):
        if not raw_ln.strip():
            continue
        obj = parse_json_strict(raw_ln, label=f"train:{ln_no}")
        require_ok(isinstance(obj, dict) and isinstance(obj.get("prompt"), list) and len(obj["prompt"]) > 0, "ERR_DATASET_CARD_INVALID", f"train:{ln_no}: invalid prompt")
        ex_h, nm_h = canonical_prompt_hashes(obj["prompt"])
        require_ok(
            ex_h not in eval_exact and nm_h not in eval_norm,
            "ERR_TRAIN_EVAL_LEAKAGE",
            f"train:{ln_no} overlaps held-out eval split",
        )
        train_rows += 1

    require_ok(train_rows > 0 and eval_rows > 0, "ERR_DATASET_EMPTY", "train and eval splits must each have >=1 row")
    tr_sha, tr_bytes = _sha256_regular_nofollow(train_path)
    ev_sha, ev_bytes = _sha256_regular_nofollow(eval_path)
    return {
        "train_rows": train_rows,
        "eval_rows": eval_rows,
        "train_sha256": tr_sha,
        "eval_sha256": ev_sha,
        "train_bytes": tr_bytes,
        "eval_bytes": ev_bytes,
        "zero_leakage_verified": True,
    }


def build_dataset_upload_spec(
    *,
    target: str = "flagship1",
    repo_id: str | None = None,
    train_path: str | None = None,
    eval_path: str | None = None,
    private: bool = True,
    confirm_public_flip: bool = False,
    dry_run: bool = True,
    execute_upload: bool = False,
    modal_profile: str = DEFAULT_MODAL_PROFILE,
    allowed_data_roots: Sequence[str | Path] = (MODAL_OPTI_MOUNT, MODAL_CACHE_MOUNT, REMOTE_COENTRY2_DATA_DIR),
    run_id: str | None = None,
    env_override: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Single source of truth describing a Modal-to-HF Offline-GRPO dataset upload plan (fail-closed)."""
    require_ok(target in UPLOAD_TARGETS, "ERR_UNKNOWN_UPLOAD_TARGET", f"unknown upload target {target!r}")
    require_ok(type(private) is bool, "ERR_INVALID_PRIVACY_FLAG", "private must be strict bool")
    require_ok(type(dry_run) is bool, "ERR_INVALID_MODE_FLAG", "dry_run must be strict bool")
    require_ok(type(execute_upload) is bool, "ERR_INVALID_MODE_FLAG", "execute_upload must be strict bool")
    if not private:
        require_ok(
            confirm_public_flip is True,
            "ERR_PUBLIC_FLIP_UNCONFIRMED",
            f"refusing private=False dataset upload without --confirm-public-flip (HALO cutoff {HALO_CUTOFF_UTC})",
        )
    eff_profile = validate_modal_profile(modal_profile)
    spec = UPLOAD_TARGETS[target]
    eff_repo = validate_hf_repo_id(
        repo_id if (repo_id is not None and repo_id.strip()) else str(spec["default_dataset_repo_id"])
    )
    eff_train = train_path.strip() if (train_path is not None and train_path.strip()) else str(spec["default_train_dataset_path"])
    eff_eval = eval_path.strip() if (eval_path is not None and eval_path.strip()) else str(spec["default_eval_dataset_path"])
    _validate_dataset_split_path(eff_train, allowed_roots=allowed_data_roots)
    _validate_dataset_split_path(eff_eval, allowed_roots=allowed_data_roots)

    eff_run_id = validate_run_id(DEFAULT_DRYRUN_RUN_ID if run_id is None else run_id)
    secret_src = resolve_hf_secret_source(env_override)
    return {
        "schema": "halo_modal_hf_dataset_upload_spec.v1",
        "repo_type": "dataset",
        "modal_app_name": "halo-lora-hf-upload",
        "modal_profile": eff_profile,
        "modal_image_uri": HOPPER_IMAGE_URI,
        "compute": "cpu_only_no_gpu",
        "target": target,
        "repo_id": eff_repo,
        "base_model": str(spec["base_model"]),
        "license": str(spec["license"]),
        "train_path": eff_train,
        "eval_path": eff_eval,
        "volumes": {
            MODAL_OPTI_MOUNT: f"{MODAL_OPTI_CACHE_VOL}:ro",
            MODAL_CACHE_MOUNT: f"{MODAL_SCALE_CACHE_VOL}:ro",
        },
        "private": private,
        "confirm_public_flip": bool(confirm_public_flip),
        "dry_run": dry_run,
        "execute_upload": execute_upload,
        "will_upload": bool(execute_upload and not dry_run),
        "halo_cutoff_utc": HALO_CUTOFF_UTC,
        "hf_secret_name": secret_src.get("secret_name"),
        "hf_secret_source": secret_src,
        "required_dataset_files": sorted(DATASET_REQUIRED_FILES),
        "run_id": eff_run_id,
    }


def stage_dataset_bundle(
    *,
    train_path: Path,
    eval_path: Path,
    stage_dir: Path,
    target: str,
    repo_id: str,
    private: bool = True,
) -> dict[str, Any]:
    """Stage verified disjoint train/eval JSONL splits + apros dataset README.md + LICENSE + SHA256SUMS + receipt."""
    require_ok(target in UPLOAD_TARGETS, "ERR_UNKNOWN_UPLOAD_TARGET", f"unknown upload target {target!r}")
    clean_repo = validate_hf_repo_id(repo_id)
    require_ok(type(private) is bool, "ERR_INVALID_PRIVACY_FLAG", "private must be strict bool")

    split_meta = _parse_and_verify_disjoint_dataset_splits(train_path, eval_path)
    stage_dir.mkdir(parents=True, exist_ok=False)

    file_hashes: dict[str, str] = {}
    file_sizes: dict[str, int] = {}
    dst_train = stage_dir / "offline_grpo_train.jsonl"
    dst_eval = stage_dir / "offline_grpo_eval.jsonl"
    file_hashes["offline_grpo_train.jsonl"], file_sizes["offline_grpo_train.jsonl"] = _copy_regular_nofollow(train_path, dst_train)
    file_hashes["offline_grpo_eval.jsonl"], file_sizes["offline_grpo_eval.jsonl"] = _copy_regular_nofollow(eval_path, dst_eval)

    lic_path = stage_dir / "LICENSE"
    lic_path.write_text(APACHE_2_0_LICENSE_TEXT, encoding="utf-8", newline="\n")
    file_hashes["LICENSE"], file_sizes["LICENSE"] = _sha256_regular_nofollow(lic_path)

    readme_text = generate_apros_dataset_card_readme(
        target=target,
        repo_id=clean_repo,
        train_rows=int(split_meta["train_rows"]),
        eval_rows=int(split_meta["eval_rows"]),
        train_sha256=str(file_hashes["offline_grpo_train.jsonl"]),
        eval_sha256=str(file_hashes["offline_grpo_eval.jsonl"]),
        zero_leakage_verified=True,
    )
    readme_path = stage_dir / "README.md"
    readme_path.write_text(readme_text, encoding="utf-8", newline="\n")
    file_hashes["README.md"], file_sizes["README.md"] = _sha256_regular_nofollow(readme_path)

    sums_lines = [f"{file_hashes[name]}  {name}" for name in sorted(file_hashes.keys())]
    sums_path = stage_dir / "SHA256SUMS"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8", newline="\n")
    sums_sha, sums_size = _sha256_regular_nofollow(sums_path)

    spec = UPLOAD_TARGETS[target]
    receipt: dict[str, Any] = {
        "schema": "hf_dataset_release_receipt.v1",
        "repo_type": "dataset",
        "repo_id": clean_repo,
        "target": target,
        "base_model": str(spec["base_model"]),
        "license": str(spec["license"]),
        "private": private,
        "train_rows": int(split_meta["train_rows"]),
        "eval_rows": int(split_meta["eval_rows"]),
        "zero_leakage_verified": True,
        "file_sha256": {**file_hashes, "SHA256SUMS": sums_sha},
        "file_sizes_bytes": {**file_sizes, "SHA256SUMS": sums_size},
        "overall_pass": True,
    }
    receipt["payload_sha256"] = payload_sha256(receipt)
    receipt_text = canonical_json_bytes(receipt).decode("utf-8")
    scan_text_for_public_leaks(receipt_text, label="dataset verification_receipt.json")
    rec_path = stage_dir / "verification_receipt.json"
    rec_path.write_text(receipt_text, encoding="utf-8", newline="\n")
    rec_sha, rec_size = _sha256_regular_nofollow(rec_path)

    return {
        "stage_dir": str(stage_dir),
        "repo_id": clean_repo,
        "target": target,
        "staged_files": sorted(list(file_hashes.keys()) + ["SHA256SUMS", "verification_receipt.json"]),
        "train_rows": int(split_meta["train_rows"]),
        "eval_rows": int(split_meta["eval_rows"]),
        "zero_leakage_verified": True,
        "file_sha256": {**file_hashes, "SHA256SUMS": sums_sha, "verification_receipt.json": rec_sha},
        "file_sizes_bytes": {**file_sizes, "SHA256SUMS": sums_size, "verification_receipt.json": rec_size},
        "receipt_payload_sha256": receipt["payload_sha256"],
    }


def verify_staged_dataset_bundle(
    stage_dir: Path,
    *,
    expected_repo_id: str,
) -> dict[str, Any]:
    """Fail-closed audit verifying staged dataset bundle whitelist, hashes, zero leaks, and attribution."""
    require_ok(
        stage_dir.exists() and not stage_dir.is_symlink() and stage_dir.is_dir(),
        "ERR_STAGING_DIR_INVALID",
        f"dataset staging directory missing or symlinked: {stage_dir.name!r}",
    )
    found: list[str] = []
    for entry in sorted(stage_dir.iterdir(), key=lambda p: p.name):
        require_ok(not entry.is_symlink(), "ERR_STAGED_SYMLINK", f"symlink forbidden in dataset stage: {entry.name!r}")
        require_ok(entry.is_file(), "ERR_STAGED_SUBDIR_FORBIDDEN", f"non-regular entry forbidden in dataset stage: {entry.name!r}")
        require_ok(entry.name in DATASET_REQUIRED_FILES, "ERR_UNWHITELISTED_ARTIFACT", f"unwhitelisted dataset file: {entry.name!r}")
        found.append(entry.name)
    missing = sorted(DATASET_REQUIRED_FILES - set(found))
    require_ok(not missing, "ERR_MISSING_BUNDLE_FILE", f"dataset staging bundle missing required files: {missing}")

    readme_txt = _read_text_regular_nofollow(stage_dir / "README.md", label="README.md")
    require_ok(
        COMPETITION_ATTRIBUTION_PHRASE in readme_txt,
        "ERR_README_INVALID",
        f"dataset README.md missing mandatory '{COMPETITION_ATTRIBUTION_PHRASE}' attribution",
    )
    for fname in found:
        scan_text_for_public_leaks(_read_text_regular_nofollow(stage_dir / fname, label=fname), label=fname)

    sums_txt = _read_text_regular_nofollow(stage_dir / "SHA256SUMS", label="SHA256SUMS")
    listed: dict[str, str] = {}
    for ln in sums_txt.splitlines():
        if not ln.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64})  ([^\r\n/]+)", ln)
        require_ok(m is not None, "ERR_SHA256SUMS_INVALID", f"malformed dataset SHA256SUMS line: {ln!r}")
        listed[m.group(2)] = m.group(1)
    expected_summed = DATASET_REQUIRED_FILES - {"SHA256SUMS", "verification_receipt.json"}
    require_ok(set(listed.keys()) == expected_summed, "ERR_SHA256SUMS_INVALID", "dataset SHA256SUMS file set mismatch")
    for fname, exp_dig in listed.items():
        got_dig, _ = _sha256_regular_nofollow(stage_dir / fname)
        require_ok(got_dig == exp_dig, "ERR_SHA256_MISMATCH", f"dataset SHA-256 mismatch for {fname!r}")

    rec_obj = parse_json_strict(
        _read_text_regular_nofollow(stage_dir / "verification_receipt.json", label="verification_receipt.json"),
        label="verification_receipt.json",
    )
    require_ok(isinstance(rec_obj, Mapping) and rec_obj.get("schema") == "hf_dataset_release_receipt.v1", "ERR_RECEIPT_INVALID", "invalid dataset receipt schema")
    require_ok(rec_obj.get("repo_id") == expected_repo_id, "ERR_RECEIPT_INVALID", "dataset receipt repo_id mismatch")
    require_ok(rec_obj.get("zero_leakage_verified") is True, "ERR_RECEIPT_INVALID", "dataset receipt zero_leakage_verified != True")
    rec_sha = rec_obj.get("payload_sha256")
    rec_copy = {k: v for k, v in rec_obj.items() if k != "payload_sha256"}
    require_ok(rec_sha == payload_sha256(rec_copy), "ERR_RECEIPT_INVALID", "dataset receipt payload_sha256 mismatch")
    return {
        "verified_files": found,
        "zero_leaks": True,
        "overall_pass": True,
    }


def execute_modal_dataset_hf_upload(
    *,
    target: str = "flagship1",
    repo_id: str | None = None,
    train_path: str | None = None,
    eval_path: str | None = None,
    private: bool = True,
    confirm_public_flip: bool = False,
    dry_run: bool = True,
    execute_upload: bool = False,
    commit_message: str | None = None,
    allowed_data_roots: Sequence[str | Path] = (MODAL_OPTI_MOUNT, MODAL_CACHE_MOUNT, REMOTE_COENTRY2_DATA_DIR),
    stage_root: Path = Path("/tmp"),
    hf_api: Any = None,
    env_override: Mapping[str, str] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Stage, verify, and optionally upload an Offline-GRPO dataset bundle to HF (`repo_type='dataset'`)."""
    eff_run_id = validate_run_id(generate_live_run_id() if run_id is None else run_id)
    upload_spec = build_dataset_upload_spec(
        target=target,
        repo_id=repo_id,
        train_path=train_path,
        eval_path=eval_path,
        private=private,
        confirm_public_flip=confirm_public_flip,
        dry_run=dry_run,
        execute_upload=execute_upload,
        allowed_data_roots=allowed_data_roots,
        run_id=eff_run_id,
        env_override=env_override,
    )
    safe_stage_root = _assert_safe_staging_root(stage_root)
    eff_repo = str(upload_spec["repo_id"])
    tr_p = Path(str(upload_spec["train_path"]))
    ev_p = Path(str(upload_spec["eval_path"]))
    stage_parent = Path(tempfile.mkdtemp(prefix=f"halo_ds_stage_{target}_", dir=str(safe_stage_root)))
    stage_dir = stage_parent / "bundle"
    try:
        staged = stage_dataset_bundle(
            train_path=tr_p,
            eval_path=ev_p,
            stage_dir=stage_dir,
            target=target,
            repo_id=eff_repo,
            private=private,
        )
        verified = verify_staged_dataset_bundle(stage_dir, expected_repo_id=eff_repo)
        if dry_run or not execute_upload:
            res_dry: dict[str, Any] = {
                "schema": "halo_modal_hf_dataset_upload_result.v1",
                "mode": "REMOTE_DRY_RUN_NO_UPLOAD",
                "repo_type": "dataset",
                "uploaded": False,
                "repo_id": eff_repo,
                "target": target,
                "private": private,
                "train_rows": staged["train_rows"],
                "eval_rows": staged["eval_rows"],
                "zero_leakage_verified": True,
                "staged_files": staged["staged_files"],
                "file_sha256": staged["file_sha256"],
                "verification": verified,
                "overall_pass": True,
            }
            res_dry["payload_sha256"] = payload_sha256(res_dry)
            return res_dry

        env_src = os.environ if env_override is None else env_override
        if hf_api is None:
            token = str(env_src.get("HF_TOKEN") or env_src.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
            require_ok(bool(token), "ERR_HF_TOKEN_MISSING", "HF_TOKEN / HUGGING_FACE_HUB_TOKEN missing for dataset upload")
            from huggingface_hub import HfApi  # type: ignore[import-not-found]
            api = HfApi(token=token)
        else:
            api = hf_api

        api.create_repo(repo_id=eff_repo, repo_type="dataset", private=private, exist_ok=True)
        info = api.repo_info(repo_id=eff_repo, repo_type="dataset")
        live_private = getattr(info, "private", None)
        if private:
            require_ok(
                live_private is True,
                "ERR_HF_REPO_NOT_PRIVATE",
                f"refusing dataset upload: HF repo {eff_repo!r} reports private={live_private!r} != True",
            )
        eff_msg = (
            commit_message.strip()
            if (isinstance(commit_message, str) and commit_message.strip())
            else f"Upload verified zero-leakage Offline-GRPO dataset for {target} (private={private})"
        )
        scan_text_for_public_leaks(eff_msg, label="commit_message")
        commit_info = api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=eff_repo,
            repo_type="dataset",
            commit_message=eff_msg,
            allow_patterns=sorted(verified["verified_files"]),
        )
        res_live: dict[str, Any] = {
            "schema": "halo_modal_hf_dataset_upload_result.v1",
            "mode": "EXECUTED_MODAL_TO_HF_DATASET_UPLOAD",
            "repo_type": "dataset",
            "uploaded": True,
            "repo_id": eff_repo,
            "target": target,
            "private": private,
            "live_repo_private_verified": live_private,
            "commit_oid": str(getattr(commit_info, "oid", "") or ""),
            "commit_url": str(getattr(commit_info, "commit_url", "") or ""),
            "train_rows": staged["train_rows"],
            "eval_rows": staged["eval_rows"],
            "zero_leakage_verified": True,
            "staged_files": staged["staged_files"],
            "file_sha256": staged["file_sha256"],
            "verification": verified,
            "overall_pass": True,
        }
        res_live["payload_sha256"] = payload_sha256(res_live)
        return res_live
    finally:
        shutil.rmtree(stage_parent, ignore_errors=True)


def run_dataset_upload_local_dryrun(
    *,
    target: str = "flagship1",
    repo_id: str | None = None,
    train_path: str | None = None,
    eval_path: str | None = None,
    private: bool = True,
    confirm_public_flip: bool = False,
    modal_profile: str = DEFAULT_MODAL_PROFILE,
    env_override: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Execute $0.00 local CPU preflight for Modal->HF dataset upload & apros dataset card generation."""
    spec = build_dataset_upload_spec(
        target=target,
        repo_id=repo_id,
        train_path=train_path,
        eval_path=eval_path,
        private=private,
        confirm_public_flip=confirm_public_flip,
        dry_run=True,
        execute_upload=False,
        modal_profile=modal_profile,
        run_id=DEFAULT_DRYRUN_RUN_ID,
        env_override=env_override,
    )
    preview_card = generate_apros_dataset_card_readme(
        target=target,
        repo_id=str(spec["repo_id"]),
        train_rows=665 if target == "coentry2" else 240,
        eval_rows=100 if target == "coentry2" else 37,
        train_sha256="a" * 64,
        eval_sha256="b" * 64,
        zero_leakage_verified=True,
    )
    scan_text_for_public_leaks(preview_card, label="preview:dataset README.md")
    scan_text_for_public_leaks(APACHE_2_0_LICENSE_TEXT, label="preview:LICENSE")
    receipt: dict[str, Any] = {
        "schema": "halo_modal_hf_dataset_upload_dryrun.v1",
        "mode": "DRY_RUN_ZERO_SPEND",
        "repo_type": "dataset",
        "live_spend_usd": "0.00",
        "modal_containers_launched": 0,
        "network_calls": 0,
        "local_weights_written_bytes": 0,
        "preview_is_synthetic_placeholder": True,
        "upload_spec": spec,
        "preview_readme_sha256": hashlib.sha256(preview_card.encode("utf-8")).hexdigest(),
        "preview_license_sha256": hashlib.sha256(APACHE_2_0_LICENSE_TEXT.encode("utf-8")).hexdigest(),
        "zero_internal_ids": True,
        "zero_host_paths": True,
        "overall_pass": True,
    }
    receipt["payload_sha256"] = payload_sha256(receipt)
    return receipt


_UPLOAD_IMAGE_ENV: dict[str, str] = build_image_env(include_pythonpath=True)
_UPLOAD_IMAGE_ENV["HF_HUB_OFFLINE"] = "0"
assert_no_mount_paths_in_image_env(_UPLOAD_IMAGE_ENV, IMAGE_MOUNT_FORBIDDEN_PREFIXES)
assert_local_posix_temp_env(_UPLOAD_IMAGE_ENV, IMAGE_MOUNT_FORBIDDEN_PREFIXES, probe_af_unix=False)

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
    app = _modal.App("halo-lora-hf-upload")
    opti_ro_vol = _modal.Volume.from_name(MODAL_OPTI_CACHE_VOL).read_only()
    scale_ro_vol = _modal.Volume.from_name(MODAL_SCALE_CACHE_VOL).read_only()
    _UPLOAD_VOLUMES = {MODAL_OPTI_MOUNT: opti_ro_vol}
    _DATASET_UPLOAD_VOLUMES = {
        MODAL_OPTI_MOUNT: opti_ro_vol,
        MODAL_CACHE_MOUNT: scale_ro_vol,
    }

    _UPLOAD_SECRETS: list[Any] = []
    hf_secret_name = os.environ.get("HALO_MODAL_HF_SECRET_NAME", "").strip()
    if hf_secret_name:
        _UPLOAD_SECRETS.append(_modal.Secret.from_name(hf_secret_name))
    else:
        _local_hf_keys = [k for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN") if os.environ.get(k, "").strip()]
        if _local_hf_keys:
            _UPLOAD_SECRETS.append(_modal.Secret.from_local_environ(_local_hf_keys))

    upload_cpu_image = (
        _modal.Image.from_registry(HOPPER_IMAGE_URI)
        .entrypoint([])
        .env(_UPLOAD_IMAGE_ENV)
        .run_commands(IMAGE_MOUNT_CLEANUP_CMD)
    )
    if _modal.is_local():
        if (SRC_DIR / "wc_opti").is_dir():
            upload_cpu_image = upload_cpu_image.add_local_dir(
                str(SRC_DIR / "wc_opti"),
                remote_path="/opt/orthtriad/src/wc_opti",
                ignore=["__pycache__", "*.pyc"],
            )
        for _sfile in ("stage_halo_dec13_dryrun.py", "modal_halo_orthtriad_h200.py", "modal_halo_eval_h200.py"):
            if (SCRIPTS_DIR / _sfile).is_file():
                upload_cpu_image = upload_cpu_image.add_local_file(
                    str(SCRIPTS_DIR / _sfile),
                    remote_path=f"/opt/orthtriad/scripts/{_sfile}",
                )
        for _co_fname in ("offline_grpo_train.jsonl", "offline_grpo_eval.jsonl"):
            _co_src = SIBLING_COENTRY2_DIR / _co_fname
            if _co_src.is_file():
                upload_cpu_image = upload_cpu_image.add_local_file(
                    str(_co_src),
                    remote_path=f"{REMOTE_COENTRY2_DATA_DIR}/{_co_fname}",
                )

    @app.function(
        image=upload_cpu_image,
        cpu=2.0,
        memory=4096,
        volumes=_UPLOAD_VOLUMES,
        secrets=_UPLOAD_SECRETS,
        timeout=900,
    )
    def upload_lora_to_hf(
        target: str = "flagship1",
        repo_id: str = "",
        checkpoint_path: str = "",
        private: bool = True,
        confirm_public_flip: bool = False,
        dry_run: bool = True,
        execute_upload: bool = False,
        commit_message: str = "",
        eval_summary_json_text: str = "",
        training_metrics_json_text: str = "",
    ) -> dict[str, Any]:
        eval_override = (
            parse_json_strict(eval_summary_json_text, label="eval_summary_json")
            if eval_summary_json_text.strip()
            else None
        )
        tm_override = (
            parse_json_strict(training_metrics_json_text, label="training_metrics_json")
            if training_metrics_json_text.strip()
            else None
        )
        return execute_modal_lora_hf_upload(
            target=target,
            repo_id=repo_id or None,
            checkpoint_path=checkpoint_path or None,
            private=private,
            confirm_public_flip=confirm_public_flip,
            dry_run=dry_run,
            execute_upload=execute_upload,
            commit_message=commit_message or None,
            allowed_checkpoint_root=Path(MODAL_OPTI_MOUNT),
            stage_root=Path("/tmp"),
            eval_summary_override=eval_override,
            training_metrics_override=tm_override,
        )

    @app.function(
        image=upload_cpu_image,
        cpu=2.0,
        memory=4096,
        volumes=_DATASET_UPLOAD_VOLUMES,
        secrets=_UPLOAD_SECRETS,
        timeout=900,
    )
    def upload_dataset_to_hf(
        target: str = "flagship1",
        repo_id: str = "",
        train_path: str = "",
        eval_path: str = "",
        private: bool = True,
        confirm_public_flip: bool = False,
        dry_run: bool = True,
        execute_upload: bool = False,
        commit_message: str = "",
    ) -> dict[str, Any]:
        return execute_modal_dataset_hf_upload(
            target=target,
            repo_id=repo_id or None,
            train_path=train_path or None,
            eval_path=eval_path or None,
            private=private,
            confirm_public_flip=confirm_public_flip,
            dry_run=dry_run,
            execute_upload=execute_upload,
            commit_message=commit_message or None,
            stage_root=Path("/tmp"),
        )

    @app.local_entrypoint()
    def modal_main(
        target: str = "flagship1",
        repo_type: str = "model",
        repo_id: str = "",
        checkpoint_path: str = "",
        train_path: str = "",
        eval_path: str = "",
        private: bool = True,
        public: bool = False,
        confirm_public_flip: bool = False,
        dry_run: bool = True,
        execute_upload: bool = False,
        remote_dry_run: bool = False,
        commit_message: str = "",
        eval_report_path: str = "",
        eval_summary_json: str = "",
        training_metrics_json: str = "",
        modal_profile: str = DEFAULT_MODAL_PROFILE,
    ) -> None:
        eff_profile = enforce_public_modal_profile(
            modal_mod=_modal,
            requested_profile=modal_profile,
            env_map=os.environ,
        )
        require_ok(
            repo_type in ("model", "dataset"),
            "ERR_INVALID_REPO_TYPE",
            f"repo_type must be 'model' or 'dataset', got {repo_type!r}",
        )
        require_ok(
            not (execute_upload and remote_dry_run),
            "ERR_CONFLICTING_UPLOAD_MODES",
            "cannot pass both --execute-upload and --remote-dry-run",
        )
        eff_private = False if public else private
        if repo_type == "dataset":
            pre_ds = run_dataset_upload_local_dryrun(
                target=target,
                repo_id=repo_id or None,
                train_path=train_path or None,
                eval_path=eval_path or None,
                private=eff_private,
                confirm_public_flip=confirm_public_flip,
                modal_profile=eff_profile,
            )
            if not execute_upload and not remote_dry_run:
                sys.stdout.write(canonical_json_bytes(pre_ds).decode("utf-8"))
                return
            if execute_upload:
                require_ok(
                    bool(_UPLOAD_SECRETS),
                    "ERR_HF_TOKEN_MISSING",
                    "live --execute-upload requires HALO_MODAL_HF_SECRET_NAME or local HF_TOKEN/HUGGING_FACE_HUB_TOKEN",
                )
            eff_dry = not execute_upload
            res_ds = upload_dataset_to_hf.remote(
                target=target,
                repo_id=str(pre_ds["upload_spec"]["repo_id"]),
                train_path=str(pre_ds["upload_spec"]["train_path"]),
                eval_path=str(pre_ds["upload_spec"]["eval_path"]),
                private=eff_private,
                confirm_public_flip=confirm_public_flip,
                dry_run=eff_dry,
                execute_upload=execute_upload,
                commit_message=commit_message,
            )
            sys.stdout.write(canonical_json_bytes(res_ds).decode("utf-8"))
            return

        eff_eval_path = _resolve_eval_report_path_arg(eval_report_path or None, eval_summary_json or None)
        eval_override = _load_optional_json_mapping(eff_eval_path, label="eval_report_path")
        tm_override = _load_optional_json_mapping(training_metrics_json or None, label="training_metrics_json")
        pre = run_upload_local_dryrun(
            target=target,
            repo_id=repo_id or None,
            checkpoint_path=checkpoint_path or None,
            private=eff_private,
            confirm_public_flip=confirm_public_flip,
            modal_profile=eff_profile,
            eval_summary_override=eval_override,
            training_metrics_override=tm_override,
        )
        if not execute_upload and not remote_dry_run:
            sys.stdout.write(canonical_json_bytes(pre).decode("utf-8"))
            return
        if execute_upload:
            require_ok(
                bool(_UPLOAD_SECRETS),
                "ERR_HF_TOKEN_MISSING",
                "live --execute-upload requires HALO_MODAL_HF_SECRET_NAME or local HF_TOKEN/HUGGING_FACE_HUB_TOKEN",
            )
        eff_dry = not execute_upload
        res = upload_lora_to_hf.remote(
            target=target,
            repo_id=str(pre["upload_spec"]["repo_id"]),
            checkpoint_path=str(pre["upload_spec"]["checkpoint_path"]),
            private=eff_private,
            confirm_public_flip=confirm_public_flip,
            dry_run=eff_dry,
            execute_upload=execute_upload,
            commit_message=commit_message,
            eval_summary_json_text=canonical_json_bytes(eval_override).decode("utf-8") if eval_override is not None else "",
            training_metrics_json_text=canonical_json_bytes(tm_override).decode("utf-8") if tm_override is not None else "",
        )
        sys.stdout.write(canonical_json_bytes(res).decode("utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-closed Modal-to-HF Private LoRA & Dataset Publisher (default: $0.00 --dry-run, --private=True, WEIGHTS=0 locally)."
    )
    parser.add_argument("--target", choices=sorted(UPLOAD_TARGETS), default="flagship1")
    parser.add_argument("--repo-type", choices=("model", "dataset"), default="model", help="HF repo type: model (LoRA adapter, default) or dataset (Offline-GRPO splits + dataset card).")
    parser.add_argument("--repo-id", type=str, default=None, help="Target HF repo under ahrazzle/<name>.")
    parser.add_argument("--checkpoint-path", type=str, default=None, help="Checkpoint path on Modal volume /opti_vol/...")
    parser.add_argument("--train-path", type=str, default=None, help="Dataset train JSONL path (when --repo-type dataset).")
    parser.add_argument("--eval-path", type=str, default=None, help="Dataset eval JSONL path (when --repo-type dataset).")
    priv_grp = parser.add_mutually_exclusive_group()
    priv_grp.add_argument("--private", dest="private", action="store_true", default=True, help="Keep HF repo private (default True).")
    priv_grp.add_argument("--public", dest="private", action="store_false", help="Publish public HF repo (requires --confirm-public-flip).")
    parser.add_argument("--confirm-public-flip", action="store_true", help="Explicit confirmation required when --public is set.")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--dry-run", action="store_true", default=True, help="$0 local preflight only (default).")
    mode_grp.add_argument("--execute-upload", action="store_true", help="Execute live Modal->HF upload (requires `modal run`).")
    parser.add_argument("--commit-message", type=str, default=None)
    parser.add_argument("--eval-report-path", type=str, default=None, help="Optional verified eval_report.json path (alias of --eval-summary-json).")
    parser.add_argument("--eval-summary-json", type=str, default=None, help="Optional verified eval_report.json / summary JSON path.")
    parser.add_argument("--training-metrics-json", type=str, default=None, help="Optional verified training metrics JSON path.")
    parser.add_argument("--modal-profile", type=str, default=DEFAULT_MODAL_PROFILE)
    args = parser.parse_args(argv)

    try:
        eff_profile = validate_modal_profile(args.modal_profile, env_map=os.environ)
        if args.repo_type == "dataset":
            pre = run_dataset_upload_local_dryrun(
                target=args.target,
                repo_id=args.repo_id,
                train_path=args.train_path,
                eval_path=args.eval_path,
                private=bool(args.private),
                confirm_public_flip=bool(args.confirm_public_flip),
                modal_profile=eff_profile,
            )
        else:
            eff_eval_path = _resolve_eval_report_path_arg(args.eval_report_path, args.eval_summary_json)
            eval_override = _load_optional_json_mapping(eff_eval_path, label="eval_report_path")
            tm_override = _load_optional_json_mapping(args.training_metrics_json, label="training_metrics_json")
            pre = run_upload_local_dryrun(
                target=args.target,
                repo_id=args.repo_id,
                checkpoint_path=args.checkpoint_path,
                private=bool(args.private),
                confirm_public_flip=bool(args.confirm_public_flip),
                modal_profile=eff_profile,
                eval_summary_override=eval_override,
                training_metrics_override=tm_override,
            )
    except OrthTriadError as exc:
        sys.stdout.write(json.dumps({"overall_pass": False, "error_code": exc.code, "error_message": exc.message}, sort_keys=True) + "\n")
        return 1

    if args.execute_upload:
        repo_flag = " --repo-type dataset" if args.repo_type == "dataset" else ""
        sys.stdout.write(
            json.dumps(
                {
                    "overall_pass": False,
                    "error_code": "ERR_USE_MODAL_RUN_FOR_UPLOAD",
                    "error_message": (
                        f"use `MODAL_PROFILE={eff_profile} modal --profile {eff_profile} run "
                        f"scripts/modal_halo_hf_upload.py --target {args.target}{repo_flag} --execute-upload` "
                        "so artifacts stream directly from Modal volumes to HF (WEIGHTS=0 locally)"
                    ),
                },
                sort_keys=True,
            )
            + "\n"
        )
        return 1

    sys.stdout.write(canonical_json_bytes(pre).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
