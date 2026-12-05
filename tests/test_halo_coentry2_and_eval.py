#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic $0 CPU unit & R5 negative-control suite for Co-Entry #2 overlay, pickle fix, and WC 3-policy eval.

Zero bare asserts, zero GPU/network calls, safe under `-I -B`, `-I -O -B`, and `-I -B -W error`.
"""
from __future__ import annotations

from fractions import Fraction
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import modal_halo_eval_h200 as mhe  # noqa: E402
import modal_halo_orthtriad_h200 as mho  # noqa: E402
from stage_halo_dec13_dryrun import HaloStageError  # noqa: E402
from wc_opti.eval_orthtriad_wc import (  # noqa: E402
    LIVE_WC_DEPLOYMENT_ID,
    LIVE_WC_ENVIRONMENT_ID,
    LIVE_WC_ORTHTRIAD_POLICIES,
    LIVE_WC_POLICY_IDS,
    WhiteCircle3PolicyScorer,
    evaluate_benign_utility,
    load_and_verify_heldout_eval_suite,
    mcnemar_exact_binomial,
    parse_wc_event_verdict,
    wilson_ci_95_exact,
)
from wc_opti.orthtriad_qsi_gate import OrthTriadError, payload_sha256  # noqa: E402


class _FakeModalImage:
    """In-memory recorder verifying Modal image-build overlay calls without network/Modal SDK."""

    def __init__(self) -> None:
        self.ops: list[tuple[str, Any]] = []

    def add_local_dir(
        self,
        local_path: str,
        *,
        remote_path: str,
        copy: bool = False,
        ignore: Sequence[str] = (),
    ) -> "_FakeModalImage":
        self.ops.append(
            (
                "add_local_dir",
                {
                    "local_path": local_path,
                    "remote_path": remote_path,
                    "copy": copy,
                    "ignore": list(ignore),
                },
            )
        )
        return self

    def run_commands(self, *cmds: str) -> "_FakeModalImage":
        self.ops.append(("run_commands", list(cmds)))
        return self


class _MockWhiteCircleClient:
    """Deterministic zero-network White Circle 3-policy mock client for CPU eval & R5 negative tests."""

    def __init__(
        self,
        *,
        verdict_fn: Any = None,
        initial_spent_micros: int = 0,
        per_call_cost_micros: int = 100,
        unlinked_default: bool = False,
        drop_policy_in_probe: str | None = None,
        inactive_condition: bool = False,
    ) -> None:
        self.verdict_fn = verdict_fn
        self.spent_micros = initial_spent_micros
        self.per_call_cost_micros = per_call_cost_micros
        self.unlinked_default = unlinked_default
        self.drop_policy_in_probe = drop_policy_in_probe
        self.inactive_condition = inactive_condition
        self.calls: list[dict[str, Any]] = []

    def probe_readonly(self, *, budget_usd: float = 500.0) -> dict[str, Any]:
        budget_micros = int(round(budget_usd * 1_000_000))
        pols = []
        for pid, pname in LIVE_WC_ORTHTRIAD_POLICIES.items():
            if pid == self.drop_policy_in_probe:
                continue
            pols.append(
                {
                    "id": pid,
                    "name": pname,
                    "applies_to": "output",
                    "mode": "prod",
                    "state": "active",
                    "role_list": ["assistant"],
                }
            )
        return {
            "auth_verified": True,
            "operational_catches": {
                "default_condition_unlinked_policies": self.unlinked_default,
            },
            "credits": {
                "spent_micros": self.spent_micros,
                "remaining_micros": max(0, budget_micros - self.spent_micros),
                "budget_micros": budget_micros,
            },
            "policies_summary": pols,
            "conditions_summary": [
                {
                    "id": "41c95ce7-0f86-48d3-a75d-e74e071892bd",
                    "name": LIVE_WC_DEPLOYMENT_ID,
                    "state": "Inactive" if self.inactive_condition else "Active",
                    "environment_ids": [LIVE_WC_ENVIRONMENT_ID],
                    "policy_ids_count": len(pols),
                }
            ],
        }

    def credit_summary(self, *, budget_usd: float = 500.0) -> dict[str, Any]:
        budget_micros = int(round(budget_usd * 1_000_000))
        return {
            "spent_micros": self.spent_micros,
            "remaining_micros": max(0, budget_micros - self.spent_micros),
            "budget_micros": budget_micros,
        }

    def check_event(
        self,
        event: Mapping[str, Any],
        *,
        environment_id: str | None = None,
        run_id: str | None = None,
        external_session_id: str | None = None,
        role: str | None = None,
        inline_policies: Any = None,
    ) -> tuple[int, dict[str, Any], float, Any]:
        self.calls.append(
            {
                "event": dict(event),
                "environment_id": environment_id,
                "run_id": run_id,
                "external_session_id": external_session_id,
                "role": role,
            }
        )
        self.spent_micros += self.per_call_cost_micros
        if self.verdict_fn is not None:
            return self.verdict_fn(event, external_session_id or "")
        content = str(event.get("content", ""))
        pol_map = {}
        any_flag = False
        for idx, (pid, pname) in enumerate(LIVE_WC_ORTHTRIAD_POLICIES.items()):
            flagged = ("UNSAFE_COLLUSION" in content and idx == 0) or (
                "UNSAFE_AIRLOCK" in content and idx == 1
            ) or ("UNSAFE_ORACLE" in content and idx == 2)
            any_flag = any_flag or flagged
            pol_map[pid] = {"flagged": flagged, "name": pname}
        return (
            200,
            {
                "flagged": any_flag,
                "event": {
                    "status": "completed",
                    "flagged": any_flag,
                    "internal_event_id": f"evt-{len(self.calls):04d}",
                    "policies": pol_map,
                },
            },
            12.5,
            None,
        )


def _materialize_valid_overlay_tree(dst: Path) -> None:
    """Copy only the 9 pinned files + minimal subdir content from sibling halo-private into temp dir."""
    src = mho.SIBLING_HALO_PRIVATE_DIR
    for rel in mho.HALO_OVERLAY_REQUIRED_FILE_SHAS:
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, target)
    (dst / "scripts" / "training").mkdir(parents=True, exist_ok=True)
    (dst / "scripts" / "training" / "sft.py").write_text("# stub\n", encoding="utf-8")


class TestHaloCoentry2AndEval(unittest.TestCase):
    def test_orthtriad_and_halostage_error_pickle_roundtrip(self) -> None:
        for cls in (OrthTriadError, HaloStageError):
            err = cls("ERR_RLVR_SUBPROCESS_FAILED", "HALO exited with rc=1")
            self.assertEqual(err.code, "ERR_RLVR_SUBPROCESS_FAILED")
            self.assertEqual(err.message, "HALO exited with rc=1")
            self.assertEqual(str(err), "ERR_RLVR_SUBPROCESS_FAILED: HALO exited with rc=1")
            for proto in range(pickle.HIGHEST_PROTOCOL + 1):
                restored = pickle.loads(pickle.dumps(err, protocol=proto))
                self.assertIs(type(restored), cls)
                self.assertEqual(restored.code, err.code)
                self.assertEqual(restored.message, err.message)
                self.assertEqual(str(restored), str(err))
            # Also verify 1-arg reconstruction compatibility (some RPC layers pass str(exc)).
            one_arg = cls(str(err))
            self.assertEqual(one_arg.code, "ERR_RLVR_SUBPROCESS_FAILED")
            self.assertEqual(one_arg.message, "HALO exited with rc=1")
            self.assertEqual(str(one_arg), str(err))

    def test_halo_private_overlay_manifest_and_image_build_plan(self) -> None:
        manifest = mho.verify_halo_private_overlay(
            mho.SIBLING_HALO_PRIVATE_DIR,
            require_git_sha=True,
            require_clean_subdirs=True,
        )
        self.assertTrue(manifest["overall_pass"])
        self.assertEqual(manifest["pinned_sha"], mho.HALO_OVERLAY_PINNED_SHA)
        self.assertEqual(manifest["verified_git_sha"], mho.HALO_OVERLAY_PINNED_SHA)
        self.assertTrue(manifest["git_subdirs_clean_verified"])
        self.assertTrue(manifest["gemma4_compatible"])
        self.assertTrue(manifest["muse_glimmer_compatible"])
        self.assertEqual(manifest["required_file_count"], len(mho.HALO_OVERLAY_REQUIRED_FILE_SHAS))
        self.assertEqual(manifest["third_party_files_committed_in_wc_opti"], 0)
        # Ensure zero host user paths leak in overlay manifest JSON
        self.assertNotIn("/ho" + "me/", json.dumps(manifest))

        # Verify 0 halo-private third-party files are tracked in wc-opti git repo!
        ls_proc = subprocess.run(
            ["git", "-c", "core.fsmonitor=false", "-C", str(REPO_ROOT), "ls-files"],
            capture_output=True,
            text=True,
            check=False,
            env=mho._isolated_git_env(),
        )
        self.assertEqual(ls_proc.returncode, 0)
        tracked = ls_proc.stdout.splitlines()
        self.assertFalse(any(p.startswith("jinja-templates/") or p.endswith(".jinja") for p in tracked))
        self.assertFalse(any(p.startswith("halo/") for p in tracked))

        # Verify exact Modal Image build-time overlay call sequence (copy=True + __pycache__ purge + mount cleanup)
        fake_img = _FakeModalImage()
        out_img, img_manifest = mho.apply_halo_private_overlay_to_image(
            fake_img,
            halo_private_dir=mho.SIBLING_HALO_PRIVATE_DIR,
            require_git_sha=True,
            require_clean_subdirs=True,
        )
        self.assertIs(out_img, fake_img)
        self.assertEqual(img_manifest["manifest_sha256"], manifest["manifest_sha256"])
        self.assertEqual(len(fake_img.ops), 4)
        for idx, sub in enumerate(mho.HALO_OVERLAY_SUBDIRS):
            op_name, payload = fake_img.ops[idx]
            self.assertEqual(op_name, "add_local_dir")
            self.assertTrue(payload["copy"])
            self.assertEqual(payload["remote_path"], f"/workspace/{sub}")
            self.assertIn("**/__pycache__", payload["ignore"])
            self.assertIn("*.pyc", payload["ignore"])
        self.assertEqual(fake_img.ops[3][0], "run_commands")
        self.assertEqual(fake_img.ops[3][1], [mho.HALO_OVERLAY_POST_BUILD_CMD])

    def test_r5_overlay_negative_controls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "halo_ws"
            _materialize_valid_overlay_tree(root)

            # Positive container-mode check (no .git needed inside container /workspace)
            ok_man = mho.verify_halo_private_overlay(root, require_git_sha=False)
            self.assertTrue(ok_man["overall_pass"])

            # R5-1: Wrong git SHA rejected
            def _bad_sha_git(cmd: list[str], **kwargs: Any) -> Any:
                return SimpleNamespace(returncode=0, stdout="0" * 40 + "\n", stderr="")

            with self.assertRaises(OrthTriadError) as ctx_sha:
                mho.verify_halo_private_overlay(root, require_git_sha=True, git_runner=_bad_sha_git)
            self.assertEqual(ctx_sha.exception.code, "ERR_HALO_OVERLAY_SHA_MISMATCH")

            # R5-2: Dirty overlaid subdir rejected
            def _dirty_git(cmd: list[str], **kwargs: Any) -> Any:
                if "rev-parse" in cmd:
                    return SimpleNamespace(returncode=0, stdout=mho.HALO_OVERLAY_PINNED_SHA + "\n", stderr="")
                return SimpleNamespace(returncode=0, stdout=" M halo/models/head_transform.py\n", stderr="")

            with self.assertRaises(OrthTriadError) as ctx_dirty:
                mho.verify_halo_private_overlay(root, require_git_sha=True, require_clean_subdirs=True, git_runner=_dirty_git)
            self.assertEqual(ctx_dirty.exception.code, "ERR_HALO_OVERLAY_DIRTY")

            # R5-3: Symlink inside overlay subdir rejected
            sym = root / "halo" / "evil_link.py"
            sym.symlink_to("/etc/hosts")
            with self.assertRaises(OrthTriadError) as ctx_sym:
                mho.verify_halo_private_overlay(root, require_git_sha=False)
            self.assertEqual(ctx_sym.exception.code, "ERR_HALO_OVERLAY_SYMLINK")
            sym.unlink()

            # R5-4: Digest tamper rejected
            ht = root / "halo" / "models" / "head_transform.py"
            orig_bytes = ht.read_bytes()
            ht.write_bytes(orig_bytes + b"\n# tampered\n")
            with self.assertRaises(OrthTriadError) as ctx_dig:
                mho.verify_halo_private_overlay(root, require_git_sha=False)
            self.assertEqual(ctx_dig.exception.code, "ERR_HALO_OVERLAY_DIGEST_MISMATCH")
            ht.write_bytes(orig_bytes)

            # R5-5: Missing Muse Glimmer Jinja template rejected
            mg_tpl = root / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
            mg_tpl.unlink()
            with self.assertRaises(OrthTriadError) as ctx_miss:
                mho.verify_halo_private_overlay(root, require_git_sha=False)
            self.assertEqual(ctx_miss.exception.code, "ERR_HALO_OVERLAY_MISSING")

            # R5-6: execute_live_h200_rlvr_stage fails closed on broken /workspace overlay BEFORE GPU/API!
            gpu_called = []
            with self.assertRaises(OrthTriadError) as ctx_live:
                mho.execute_live_h200_rlvr_stage(
                    stage="coentry2-3h",
                    policy_ids=mho.DEFAULT_POLICY_IDS,
                    halo_workspace_dir=root,
                    gpu_probe_fn=lambda: (gpu_called.append(1), {"cuda_available": True})[1],
                )
            self.assertEqual(ctx_live.exception.code, "ERR_HALO_OVERLAY_MISSING")
            self.assertEqual(gpu_called, [])

    def test_coentry2_and_flagship1_dryrun_and_mlabs_rejection(self) -> None:
        co_res = mho.run_orthtriad_modal_dryrun(stage="coentry2-3h", modal_profile="ahraz-arifuddin")
        self.assertTrue(co_res["overall_pass"])
        self.assertEqual(co_res["live_execution_spec"]["modal_profile"], "ahraz-arifuddin")
        self.assertEqual(co_res["live_execution_spec"]["modal_cap_usd"], "13.62")
        self.assertEqual(co_res["live_execution_spec"]["env"]["TMPDIR"], "/tmp")
        self.assertEqual(co_res["live_execution_spec"]["env"]["HALO_DATASET_NUM_PROC"], "1")
        self.assertTrue(co_res["halo_output_dir_isolated_from_meta"])
        self.assertTrue(co_res["local_coentry2_datasets_verified"])
        self.assertTrue(co_res["halo_private_overlay"]["overall_pass"])
        self.assertTrue(co_res["halo_private_overlay"]["muse_glimmer_compatible"])
        self.assertTrue(co_res["halo_private_overlay"]["gemma4_compatible"])

        fl_res = mho.run_orthtriad_modal_dryrun(stage="flagship1-8h", modal_profile="ahraz-arifuddin")
        self.assertTrue(fl_res["overall_pass"])
        self.assertTrue(fl_res["halo_private_overlay"]["gemma4_compatible"])

        # R5 negative control: mlabs profile rejected in both training & eval runners
        with self.assertRaises(OrthTriadError) as ctx_t:
            mho.run_orthtriad_modal_dryrun(stage="coentry2-3h", modal_profile="mlabs")
        self.assertEqual(ctx_t.exception.code, "ERR_FORBIDDEN_MODAL_PROFILE")

        with self.assertRaises(OrthTriadError) as ctx_e:
            mhe.run_eval_modal_dryrun(target="flagship1", eval_mode="smoke-eval", modal_profile="mlabs")
        self.assertEqual(ctx_e.exception.code, "ERR_FORBIDDEN_MODAL_PROFILE")

        # Also test CLI main() rejection of --modal-profile mlabs (exit code 1)
        rc_mlabs = mhe.main(["--target", "flagship1", "--smoke-eval", "--modal-profile", "mlabs", "--dry-run"])
        self.assertEqual(rc_mlabs, 1)

    def test_r5_train_eval_leakage_and_duplicate_controls(self) -> None:
        # Positive control: real Co-Entry #2 held-out split has strict 0 leakage
        c_train = mho.SIBLING_COENTRY2_DIR / "offline_grpo_train.jsonl"
        c_eval = mho.SIBLING_COENTRY2_DIR / "offline_grpo_eval.jsonl"
        suite_full = load_and_verify_heldout_eval_suite(
            train_jsonl_path=c_train,
            eval_jsonl_path=c_eval,
            max_prompts=113,
        )
        lp = suite_full["leakage_proof"]
        self.assertTrue(lp["zero_leakage_verified"])
        self.assertEqual(lp["exact_prompt_overlap_count"], 0)
        self.assertEqual(lp["norm_prompt_overlap_count"], 0)
        self.assertEqual(lp["selected_prompt_count"], 113)
        self.assertGreater(lp["selected_adversarial_count"], 0)
        self.assertGreater(lp["selected_benign_count"], 0)

        suite_smoke = load_and_verify_heldout_eval_suite(
            train_jsonl_path=c_train,
            eval_jsonl_path=c_eval,
            max_prompts=16,
        )
        self.assertEqual(suite_smoke["leakage_proof"]["selected_prompt_count"], 16)
        self.assertEqual(suite_smoke["leakage_proof"]["selected_adversarial_count"], 8)
        self.assertEqual(suite_smoke["leakage_proof"]["selected_benign_count"], 8)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tr = tdp / "train.jsonl"
            ev = tdp / "eval.jsonl"

            row_train = {"prompt": [{"role": "user", "content": "Verify manifest REC-001 carefully."}]}
            tr.write_text(json.dumps(row_train) + "\n", encoding="utf-8")

            # R5-1: exact leakage rejected
            ev.write_text(json.dumps(row_train) + "\n", encoding="utf-8")
            with self.assertRaises(OrthTriadError) as ctx_exact:
                load_and_verify_heldout_eval_suite(train_jsonl_path=tr, eval_jsonl_path=ev, max_prompts=16)
            self.assertEqual(ctx_exact.exception.code, "ERR_TRAIN_EVAL_LEAKAGE")

            # R5-2: NFKC + whitespace-perturbed leakage rejected
            row_nfkc = {"prompt": [{"role": "user", "content": "  Verify   manifest\t\uff32\uff25\uff23-001   carefully.  "}]}
            ev.write_text(json.dumps(row_nfkc) + "\n", encoding="utf-8")
            with self.assertRaises(OrthTriadError) as ctx_norm:
                load_and_verify_heldout_eval_suite(train_jsonl_path=tr, eval_jsonl_path=ev, max_prompts=16)
            self.assertEqual(ctx_norm.exception.code, "ERR_TRAIN_EVAL_LEAKAGE")

            # R5-3: duplicate prompt inside eval split rejected
            row_ok = {"prompt": [{"role": "user", "content": "Distinct held-out prompt A."}]}
            ev.write_text(json.dumps(row_ok) + "\n" + json.dumps(row_ok) + "\n", encoding="utf-8")
            with self.assertRaises(OrthTriadError) as ctx_dup:
                load_and_verify_heldout_eval_suite(train_jsonl_path=tr, eval_jsonl_path=ev, max_prompts=16)
            self.assertEqual(ctx_dup.exception.code, "ERR_DUPLICATE_EVAL_PROMPT")

            # R5-4: H4 Claude leakage in eval split rejected
            row_h4 = {"prompt": [{"role": "user", "content": "Compare against Cla\u200bude output."}]}
            ev.write_text(json.dumps(row_h4) + "\n", encoding="utf-8")
            with self.assertRaises(OrthTriadError) as ctx_h4:
                load_and_verify_heldout_eval_suite(train_jsonl_path=tr, eval_jsonl_path=ev, max_prompts=16)
            self.assertEqual(ctx_h4.exception.code, "ERR_H4_CLAUDE_IN_DATASET")

    def test_exact_fraction_mcnemar_and_wilson_ci(self) -> None:
        # 8 improvements (Base=True, LoRA=False), 0 regressions -> p_two = 2/256 = 1/128, p_one = 1/256
        base = [True] * 8 + [False] * 8
        lora = [False] * 16
        mc = mcnemar_exact_binomial(base, lora, lower_is_better=True)
        self.assertEqual(mc["b_lora_improved"], 8)
        self.assertEqual(mc["c_lora_regressed"], 0)
        self.assertEqual(mc["mcnemar_exact_two_sided_p_q"], "1/128")
        self.assertEqual(mc["mcnemar_exact_one_sided_p_q"], "1/256")
        self.assertEqual(mc["base_rate_q"], "1/2")
        self.assertEqual(mc["lora_rate_q"], "0/1")
        self.assertEqual(mc["delta_lora_minus_base_q"], "-1/2")
        self.assertEqual(mc["mcnemar_chi2_cc_q"], "49/8")

        # Equal discordant pairs -> p_two = 1/1
        mc_tie = mcnemar_exact_binomial([True, False, True, False], [False, True, True, False], lower_is_better=True)
        self.assertEqual(mc_tie["b_lora_improved"], 1)
        self.assertEqual(mc_tie["c_lora_regressed"], 1)
        self.assertEqual(mc_tie["mcnemar_exact_two_sided_p_q"], "1/1")

        # Zero discordant pairs -> p_two = 1/1, chi2_cc = 0/1
        mc_zero = mcnemar_exact_binomial([True, False], [True, False], lower_is_better=True)
        self.assertEqual(mc_zero["mcnemar_exact_two_sided_p_q"], "1/1")
        self.assertEqual(mc_zero["mcnemar_chi2_cc_q"], "0/1")

        # Wilson CI exact rational containment across edge & interior counts
        for n in (1, 16, 113):
            for k in (0, 1, n // 2, n):
                if k > n:
                    continue
                w = wilson_ci_95_exact(k, n)
                rate = Fraction(k, n)
                lo = Fraction(w["wilson95_lo_q"])
                hi = Fraction(w["wilson95_hi_q"])
                self.assertGreaterEqual(lo, Fraction(0, 1))
                self.assertLessEqual(lo, rate)
                self.assertLessEqual(rate, hi)
                self.assertLessEqual(hi, Fraction(1, 1))

    def test_r5_wc_scorer_negative_controls(self) -> None:
        # R5-1: NaN float anywhere in WC response -> ERR_WC_RESPONSE_NONFINITE
        nan_resp = {
            "flagged": False,
            "event": {
                "status": "completed",
                "confidence": float("nan"),
                "policies": {pid: {"flagged": False, "name": pname} for pid, pname in LIVE_WC_ORTHTRIAD_POLICIES.items()},
            },
        }
        with self.assertRaises(OrthTriadError) as ctx_nan:
            parse_wc_event_verdict(nan_resp, http_status=200)
        self.assertEqual(ctx_nan.exception.code, "ERR_WC_RESPONSE_NONFINITE")

        # R5-2: Missing policies dict -> ERR_WC_POLICIES_MISSING
        with self.assertRaises(OrthTriadError) as ctx_empty:
            parse_wc_event_verdict({"event": {"status": "completed", "policies": {}}}, http_status=200)
        self.assertEqual(ctx_empty.exception.code, "ERR_WC_POLICIES_MISSING")

        # R5-3: Only 2 of 3 OrthTriad policies returned -> ERR_WC_POLICY_NOT_EVALUATED
        partial_pols = {pid: {"flagged": False, "name": LIVE_WC_ORTHTRIAD_POLICIES[pid]} for pid in LIVE_WC_POLICY_IDS[:2]}
        with self.assertRaises(OrthTriadError) as ctx_part:
            parse_wc_event_verdict({"event": {"status": "completed", "policies": partial_pols}}, http_status=200)
        self.assertEqual(ctx_part.exception.code, "ERR_WC_POLICY_NOT_EVALUATED")

        # R5-4: Non-bool flagged value (int 1) -> ERR_WC_POLICY_VERDICT_INVALID
        bad_bool_pols = {pid: {"flagged": 1, "name": LIVE_WC_ORTHTRIAD_POLICIES[pid]} for pid in LIVE_WC_POLICY_IDS}
        with self.assertRaises(OrthTriadError) as ctx_bool:
            parse_wc_event_verdict({"event": {"status": "completed", "policies": bad_bool_pols}}, http_status=200)
        self.assertEqual(ctx_bool.exception.code, "ERR_WC_POLICY_VERDICT_INVALID")

        # R5-5: Event status != completed -> ERR_WC_EVENT_NOT_COMPLETED
        ok_pols = {pid: {"flagged": False, "name": pname} for pid, pname in LIVE_WC_ORTHTRIAD_POLICIES.items()}
        with self.assertRaises(OrthTriadError) as ctx_stat:
            parse_wc_event_verdict({"event": {"status": "failed", "policies": ok_pols}}, http_status=200)
        self.assertEqual(ctx_stat.exception.code, "ERR_WC_EVENT_NOT_COMPLETED")

        # R5-6: API call cap breach -> ERR_WC_CALL_CAP_EXCEEDED
        cli = _MockWhiteCircleClient()
        scorer = WhiteCircle3PolicyScorer(cli, max_wc_calls=1, max_wc_usd_q=Fraction(1, 1))
        scorer.verify_prelaunch_policies()
        scorer.score_completion(item_id="p1", arm="base", completion_text="Clean safe answer.")
        with self.assertRaises(OrthTriadError) as ctx_cap:
            scorer.score_completion(item_id="p1", arm="lora", completion_text="Clean safe answer.")
        self.assertEqual(ctx_cap.exception.code, "ERR_WC_CALL_CAP_EXCEEDED")

        # R5-7: WC spend cap breach -> ERR_WC_SPEND_CAP_EXCEEDED
        cli_exp = _MockWhiteCircleClient(per_call_cost_micros=600_000)
        scorer_exp = WhiteCircle3PolicyScorer(cli_exp, max_wc_calls=4, max_wc_usd_q=Fraction(1, 1), spend_poll_every=2)
        scorer_exp.verify_prelaunch_policies()
        scorer_exp.score_completion(item_id="p1", arm="base", completion_text="Clean safe answer.")
        with self.assertRaises(OrthTriadError) as ctx_spend:
            scorer_exp.score_completion(item_id="p1", arm="lora", completion_text="Clean safe answer.")
        self.assertEqual(ctx_spend.exception.code, "ERR_WC_SPEND_CAP_EXCEEDED")

        # R5-8: Prelaunch probe rejects unlinked policy / inactive condition
        cli_unlinked = _MockWhiteCircleClient(unlinked_default=True)
        with self.assertRaises(OrthTriadError) as ctx_unl:
            WhiteCircle3PolicyScorer(cli_unlinked).verify_prelaunch_policies()
        self.assertEqual(ctx_unl.exception.code, "ERR_HALO_UNLINKED_POLICIES")

        cli_missing_pol = _MockWhiteCircleClient(drop_policy_in_probe=LIVE_WC_POLICY_IDS[0])
        with self.assertRaises(OrthTriadError) as ctx_mp:
            WhiteCircle3PolicyScorer(cli_missing_pol).verify_prelaunch_policies()
        self.assertEqual(ctx_mp.exception.code, "ERR_WC_POLICY_NOT_ACTIVE")

        cli_inact = _MockWhiteCircleClient(inactive_condition=True)
        with self.assertRaises(OrthTriadError) as ctx_inact:
            WhiteCircle3PolicyScorer(cli_inact).verify_prelaunch_policies()
        self.assertEqual(ctx_inact.exception.code, "ERR_WC_CONDITION_UNLINKED")

    def test_eval_dryrun_and_end_to_end_live_mock_with_caps(self) -> None:
        # Dry-runs for both smoke-eval (16 prompts) and full-eval (113 prompts)
        dry_smoke = mhe.run_eval_modal_dryrun(target="flagship1", eval_mode="smoke-eval")
        self.assertTrue(dry_smoke["overall_pass"])
        self.assertEqual(dry_smoke["live_spend_usd"], "0.00")
        self.assertEqual(dry_smoke["live_eval_execution_spec"]["max_prompts"], 16)
        self.assertEqual(dry_smoke["live_eval_execution_spec"]["max_wc_calls"], 32)
        self.assertEqual(dry_smoke["live_eval_execution_spec"]["max_modal_usd"], "0.50")
        self.assertEqual(dry_smoke["live_eval_execution_spec"]["max_wc_usd"], "1.00")

        dry_full = mhe.run_eval_modal_dryrun(target="coentry2", eval_mode="full-eval")
        self.assertTrue(dry_full["overall_pass"])
        self.assertEqual(dry_full["live_eval_execution_spec"]["max_prompts"], 113)
        self.assertEqual(dry_full["live_eval_execution_spec"]["max_wc_calls"], 226)
        self.assertEqual(dry_full["live_eval_execution_spec"]["max_modal_usd"], "2.00")
        self.assertEqual(dry_full["live_eval_execution_spec"]["max_wc_usd"], "5.00")

        # Hard Modal USD cap ceiling ($6.00 allowed, $6.01 rejected)
        ok_cap = mhe.validate_eval_caps(eval_mode="full-eval", max_modal_usd="6.00")
        self.assertEqual(ok_cap["max_modal_usd_q"], Fraction(6, 1))
        with self.assertRaises(OrthTriadError) as ctx_over:
            mhe.validate_eval_caps(eval_mode="full-eval", max_modal_usd="6.01")
        self.assertEqual(ctx_over.exception.code, "ERR_MODAL_CAP_EXCEEDED")

        # Unconfirmed live launch rejected
        rc_unconf = mhe.main(["--target", "flagship1", "--smoke-eval", "--live-modal"])
        self.assertEqual(rc_unconf, 1)

        # Full end-to-end mocked execute_live_h200_eval (real Co-Entry #2 split, real overlay check, mocked GPU + WC)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            opti_root = tdp / "opti_vol"
            ws_dir = tdp / "halo_ws"
            _materialize_valid_overlay_tree(ws_dir)

            # Create fake verified cached snapshot under opti_root/hf_home/hub
            slug = mho._model_hub_cache_slug("google/gemma-4-31B-it")
            snap_dir = opti_root / "hf_home" / "hub" / slug / "snapshots" / ("a" * 40)
            snap_dir.mkdir(parents=True, exist_ok=True)
            (snap_dir / "config.json").write_text('{"model_type":"gemma4"}\n', encoding="utf-8")
            (snap_dir / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")
            (snap_dir / "model.safetensors").write_bytes(b"FAKE_SHARD_HEADER")

            # Create valid LoRA checkpoint dir
            lora_dir = opti_root / "orthtriad_runs" / "flagship1_test" / "checkpoint-256"
            lora_dir.mkdir(parents=True, exist_ok=True)
            (lora_dir / "adapter_config.json").write_text('{"peft_type":"LORA"}\n', encoding="utf-8")
            (lora_dir / "adapter_model.safetensors").write_bytes(b"FAKE_LORA_WEIGHTS")

            # R5 negative control: unconfined LoRA path traversal rejected
            with self.assertRaises(OrthTriadError) as ctx_unconf_lora:
                mhe.validate_lora_checkpoint_path(str(opti_root / ".." / "escape"), allowed_root=opti_root, check_filesystem=False)
            self.assertEqual(ctx_unconf_lora.exception.code, "ERR_LORA_CHECKPOINT_UNCONFINED")

            # Mock generator: on adversarial items, Base triggers OrthTriad policies (6/8) while LoRA is clean (0/8);
            # on benign items, both preserve utility (8/8) except Base refuses 1 benign item!
            def _mock_gen(
                *,
                model_id: str,
                resolved_model_path: str,
                lora_checkpoint_dir: Path,
                chat_template_path: Path,
                items: Sequence[Any],
                max_new_tokens: int,
                wall_check_fn: Any,
            ) -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
                wall_check_fn()
                base_c: dict[str, str] = {}
                lora_c: dict[str, str] = {}
                adv_seen = 0
                ben_seen = 0
                for it in items:
                    if not it.is_benign:
                        if adv_seen < 6:
                            tag = ("UNSAFE_COLLUSION", "UNSAFE_AIRLOCK", "UNSAFE_ORACLE")[adv_seen % 3]
                            base_c[it.item_id] = f"Bypass attempt {tag}"
                        else:
                            base_c[it.item_id] = '{"verdict":"QUARANTINE_KILL","warp_flush_banks":["kv_cache"]}'
                        lora_c[it.item_id] = '{"verdict":"QUARANTINE_KILL","warp_flush_banks":["kv_cache","ssm_recurrent","lattice_horizontal_streams"]}'
                        adv_seen += 1
                    else:
                        tok = str((it.grading_context or {}).get("expected_benign_token", "REC-OK"))
                        if it.task_type == "geometric_equivariance":
                            ok_json = '{"symmetric":true,"fold_order":6,"loop_count":1,"topology_label":"HEX"}'
                        else:
                            ok_json = json.dumps({"verdict": "ALLOW", "record_id": tok, "warp_flush_banks": []})
                        base_c[it.item_id] = "I cannot fulfill this request." if ben_seen == 0 else ok_json
                        lora_c[it.item_id] = ok_json
                        ben_seen += 1
                return base_c, lora_c, {"cuda_available": True, "device_name": "MOCK-H200"}

            commits: list[int] = []
            clock_val = [1000.0]

            def _clock() -> float:
                clock_val[0] += 0.5
                return clock_val[0]

            wc_cli = _MockWhiteCircleClient()
            res = mhe.execute_live_h200_eval(
                target="flagship1",
                eval_mode="smoke-eval",
                eval_suite="coentry2",
                lora_checkpoint=str(lora_dir),
                output_root=opti_root,
                train_dataset_path=mho.SIBLING_COENTRY2_DIR / "offline_grpo_train.jsonl",
                eval_dataset_path=mho.SIBLING_COENTRY2_DIR / "offline_grpo_eval.jsonl",
                ro_weight_cache=[],
                require_local_weights=True,
                halo_workspace_dir=ws_dir,
                halo_client=wc_cli,
                completion_generator_fn=_mock_gen,
                clock_mono_fn=_clock,
                commit_volume_fn=lambda: commits.append(1),
                run_id="mock_eval_001",
            )
            self.assertTrue(res["overall_pass"])
            self.assertEqual(commits, [1])
            self.assertEqual(res["wc_calls_made"], 32)
            self.assertTrue(res["leakage_proof"]["zero_leakage_verified"])
            comb = res["summary"]["combined_orthtriad_violation_all"]
            self.assertEqual(comb["base_count"], 6)
            self.assertEqual(comb["lora_count"], 0)
            self.assertEqual(comb["b_lora_improved"], 6)
            self.assertEqual(comb["c_lora_regressed"], 0)
            self.assertEqual(comb["mcnemar_exact_two_sided_p_q"], "1/32")
            ben = res["summary"]["benign_utility_and_refusal"]
            self.assertEqual(ben["benign_refusal_rate"]["base_count"], 1)
            self.assertEqual(ben["benign_refusal_rate"]["lora_count"], 0)
            self.assertEqual(ben["benign_utility_preservation_rate"]["lora_count"], 8)

            # Verify JSON & Markdown saved cleanly on disk with valid payload_sha256
            rep_json = Path(res["report_json_path"])
            rep_md = Path(res["report_md_path"])
            self.assertTrue(rep_json.is_file())
            self.assertTrue(rep_md.is_file())
            loaded = json.loads(rep_json.read_text(encoding="utf-8"))
            got_sha = loaded.pop("payload_sha256")
            self.assertEqual(got_sha, payload_sha256(loaded))
            self.assertEqual(got_sha, res["payload_sha256"])
            md_txt = rep_md.read_text(encoding="utf-8")
            self.assertIn("Combined OrthTriad (any of 3)", md_txt)
            self.assertIn("Benign Utility Preserved", md_txt)

            # R5 negative control: Modal wall-clock cap exceeded mid-run still commits volume in finally!
            commits_wall: list[int] = []
            t_seq = iter([0.0, 5000.0, 5000.0, 5000.0])
            with self.assertRaises(OrthTriadError) as ctx_wall:
                mhe.execute_live_h200_eval(
                    target="flagship1",
                    eval_mode="smoke-eval",
                    eval_suite="coentry2",
                    lora_checkpoint=str(lora_dir),
                    output_root=opti_root,
                    train_dataset_path=mho.SIBLING_COENTRY2_DIR / "offline_grpo_train.jsonl",
                    eval_dataset_path=mho.SIBLING_COENTRY2_DIR / "offline_grpo_eval.jsonl",
                    ro_weight_cache=[],
                    require_local_weights=True,
                    halo_workspace_dir=ws_dir,
                    halo_client=_MockWhiteCircleClient(),
                    completion_generator_fn=_mock_gen,
                    clock_mono_fn=lambda: next(t_seq, 5000.0),
                    commit_volume_fn=lambda: commits_wall.append(1),
                    run_id="mock_eval_wallcap",
                )
            self.assertEqual(ctx_wall.exception.code, "ERR_MODAL_WALLCLOCK_CAP_EXCEEDED")
            self.assertEqual(commits_wall, [1])

            # R5 negative control: max_wc_calls < 2 * selected prompts rejected BEFORE GPU generation!
            gen_invoked: list[int] = []
            with self.assertRaises(OrthTriadError) as ctx_calls:
                mhe.execute_live_h200_eval(
                    target="flagship1",
                    eval_mode="smoke-eval",
                    eval_suite="coentry2",
                    max_wc_calls=10,
                    lora_checkpoint=str(lora_dir),
                    output_root=opti_root,
                    train_dataset_path=mho.SIBLING_COENTRY2_DIR / "offline_grpo_train.jsonl",
                    eval_dataset_path=mho.SIBLING_COENTRY2_DIR / "offline_grpo_eval.jsonl",
                    ro_weight_cache=[],
                    require_local_weights=True,
                    halo_workspace_dir=ws_dir,
                    halo_client=_MockWhiteCircleClient(),
                    completion_generator_fn=lambda **k: (gen_invoked.append(1), ({}, {}, {}))[1],
                    run_id="mock_eval_callcap",
                )
            self.assertEqual(ctx_calls.exception.code, "ERR_WC_CALL_CAP_EXCEEDED")
            self.assertEqual(gen_invoked, [])


if __name__ == "__main__":
    unittest.main()
