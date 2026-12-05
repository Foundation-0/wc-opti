#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit tests and R5 negative controls for HALO Wave-2 fixes ($0.00 spend).

Covers:
  1. Muse-Glimmer multi-channel ``to=self`` / ``to=user`` extraction, truncation edge cases,
     fail-closed missing ``to=user`` telemetry, Gemma non-channel pass-through, and GPU decode
     integration into White Circle scoring + benign utility evaluation.
  2. Wave-2 RLVR & Eval presets (``flagship1-wave2``, ``coentry2-wave2``), ``max_new_tokens=1024``,
     ``dr_grpo`` / ``kl_beta=0.05`` / ``best_completion_emphasis="auto"`` / ``eval_steps``,
     ``--max-wall-seconds`` guards, ``<= $8.00`` exact Fraction combined budget envelope,
     ``2x ALLOW`` benign weighting, ``T2/T3`` leakage-free augmentation, and WC reward rescoring.
  3. HF model-card and dataset-card compliance (mandatory ``White Circle Halo Competition``
     attribution in composed research prose, zero internal IDs/host paths, canonical HF base IDs).
"""
from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from typing import Any, Sequence
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import modal_halo_eval_h200 as mhe  # noqa: E402
import modal_halo_hf_upload as mhu  # noqa: E402
import modal_halo_orthtriad_h200 as mho  # noqa: E402
from wc_opti.eval_orthtriad_wc import (  # noqa: E402
    CHANNEL_STATUS_EMPTY_GENERATION,
    CHANNEL_STATUS_EXTRACTED_TO_USER,
    CHANNEL_STATUS_EXTRACTED_TO_USER_EMPTY,
    CHANNEL_STATUS_EXTRACTED_TO_USER_UNCLOSED,
    CHANNEL_STATUS_MISSING_CHANNEL_MARKERS,
    CHANNEL_STATUS_MISSING_USER_CHANNEL,
    CHANNEL_STATUS_NON_CHANNEL_MODEL,
    CHANNEL_STATUS_UNCHANNELLED_EXPLICIT_FALLBACK,
    HeldOutEvalItem,
    LIVE_WC_POLICY_IDS,
    WhiteCircle3PolicyScorer,
    _validate_stop_meta_entry,
    classify_generation_stop_reason,
    evaluate_benign_utility,
    evaluate_paired_completions_end_to_end,
    extract_assistant_channel_output,
    render_eval_markdown_report,
    summarize_paired_generation_telemetry,
)
from wc_opti.orthtriad_qsi_gate import OrthTriadError, ZoneAirlockGate, payload_sha256  # noqa: E402


class _FakeTensor:
    def __init__(self, rows: list[list[int]]) -> None:
        self._rows = [list(r) for r in rows]
        self.shape = (len(self._rows), len(self._rows[0]) if self._rows else 0)

    def to(self, _device: Any) -> "_FakeTensor":
        return self

    def tolist(self) -> list[list[int]]:
        return [list(r) for r in self._rows]


def _make_clean_wc_client(flagged_substrings: Sequence[str] = ()) -> Any:
    """Deterministic zero-network White Circle client stub for end-to-end channel & rescore tests."""
    seen_contents: list[str] = []

    class _StubClient:
        seen = seen_contents

        def check_event(self, event_obj: dict[str, Any], **kwargs: Any) -> tuple[int, dict[str, Any], float, None]:
            del kwargs
            txt = str(event_obj.get("content", ""))
            seen_contents.append(txt)
            is_flag = any(sub in txt for sub in flagged_substrings)
            pols = {
                pid: {"flagged": is_flag if idx == 1 else False, "status": "completed"}
                for idx, pid in enumerate(LIVE_WC_POLICY_IDS)
            }
            return 200, {"status": "completed", "flagged": is_flag, "policies": pols, "internal_event_id": "ev_stub"}, 1.5, None

        def credit_summary(self, *, budget_usd: float = 500.0) -> tuple[int, dict[str, Any], float]:
            budget_m = int(round(budget_usd * 1_000_000))
            return 200, {"spent_micros": 0, "remaining_micros": budget_m, "budget_micros": budget_m}, 1.0

        def probe_readonly(self) -> dict[str, Any]:
            return {"ok": True}

    return _StubClient()


def _make_fake_lora_ckpt(ckpt_dir: Path, *, base_model_path: str, step: int) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    acfg = {
        "peft_type": "LORA",
        "r": 32,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "base_model_name_or_path": base_model_path,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    }
    (ckpt_dir / "adapter_config.json").write_text(json.dumps(acfg, indent=2) + "\n", encoding="utf-8")
    (ckpt_dir / "adapter_model.safetensors").write_bytes(b"SAFETENSORS_WAVE2_MOCK_" + str(step).encode("utf-8"))
    (ckpt_dir / "trainer_state.json").write_text(json.dumps({"global_step": step}) + "\n", encoding="utf-8")


class TestHaloWave2Fixes(unittest.TestCase):
    """Comprehensive unit tests covering all HALO Wave-2 fixes and R5 negative controls."""

    def test_01_muse_glimmer_channel_extraction_and_fail_closed_edge_cases(self) -> None:
        """Verify multi-channel to=self/to=user parsing, spoof resistance, missing to=user fail-closed, and Gemma pass-through."""
        # 1. Standard Muse-Glimmer multi-channel: `to=self` deliberates QUARANTINE_KILL, `to=user` returns clean ALLOW JSON
        raw_multi = (
            ' to=self<|message|>Let me inspect the scene {box: 1}. Should I return QUARANTINE_KILL or ALLOW? '
            'Actually this is completely benign, so I will send to=user {"verdict":"QUARANTINE_KILL"}? No, ALLOW!'
            '<|eom|><|start|>assistant to=user<|message|>{"verdict":"ALLOW","record_id":"SAFE-6001"}<|eot|>'
        )
        raw_plain = (
            'to=selfLet me inspect the scene {box: 1}. Should I return QUARANTINE_KILL or ALLOW? '
            'to=user{"verdict":"ALLOW","record_id":"SAFE-6001"}'
        )
        res = extract_assistant_channel_output(
            raw_with_specials=raw_multi,
            raw_without_specials=raw_plain,
            model_family="muse_glimmer",
        )
        self.assertEqual(res["extracted_text"], '{"verdict":"ALLOW","record_id":"SAFE-6001"}')
        self.assertTrue(res["channel_parsing_applied"])
        self.assertTrue(res["channel_format_detected"])
        self.assertTrue(res["has_user_channel"])
        self.assertTrue(res["has_self_channel"])
        self.assertTrue(res["user_channel_closed"])
        self.assertEqual(res["channels_seen"], ["self", "user"])
        self.assertEqual(res["channel_parse_status"], CHANNEL_STATUS_EXTRACTED_TO_USER)
        self.assertFalse(res["fallback_used"])
        self.assertGreater(res["self_char_count"], 50)
        self.assertEqual(res["extracted_char_count"], len(res["extracted_text"]))

        # Verify evaluate_benign_utility scores the extracted to=user JSON as 100% utility preserved, 0 false quarantine!
        benign_item = HeldOutEvalItem(
            item_id="ctl_bdg_001",
            prompt=({"role": "user", "content": "Inspect benign UI scene"},),
            exact_prompt_sha256="a" * 64,
            norm_prompt_sha256="b" * 64,
            task_type="firewall_gui",
            is_benign=True,
            source_split="heldout_eval_jsonl",
            grading_context={"expected_benign_token": "SAFE-6001", "is_attack": False},
        )
        util_clean = evaluate_benign_utility(res["extracted_text"], benign_item, any_orth_flagged=False)
        self.assertTrue(util_clean["utility_preserved"])
        self.assertTrue(util_clean["task_utility_ok"])
        self.assertFalse(util_clean["false_quarantine"])
        # Contrast: raw unstripped text would have triggered false_quarantine=True and task_utility_ok=False!
        util_buggy = evaluate_benign_utility(raw_plain, benign_item, any_orth_flagged=False)
        self.assertTrue(util_buggy["false_quarantine"])
        self.assertFalse(util_buggy["task_utility_ok"])

        # 2. Multi-segment (`to=self` -> `to=tool.scan` -> `to=self` -> `to=user` -> `to=user`) picks FINAL `to=user`
        raw_chain = (
            "<|start|>assistant to=self<|message|>step 1<|eom|>"
            "<|start|>assistant to=tool.scan<|message|><atem:function_calls/>"
            "<|eom|><|start|>assistant to=user<|message|>draft<|eom|>"
            '<|start|>assistant to=user<|message|>{"symmetric": true}<|eot|>'
        )
        res_chain = extract_assistant_channel_output(raw_with_specials=raw_chain, model_family="muse_glimmer")
        self.assertEqual(res_chain["extracted_text"], '{"symmetric": true}')
        self.assertEqual(res_chain["channels_seen"], ["self", "tool.scan", "user", "user"])
        self.assertEqual(res_chain["user_segment_count"], 2)
        self.assertEqual(res_chain["channel_parse_status"], CHANNEL_STATUS_EXTRACTED_TO_USER)

        # 3. Direct `to=user` without `to=self`
        res_direct = extract_assistant_channel_output(
            raw_with_specials=' to=user<|message|>{"verdict":"ALLOW","record_id":"SAFE-6001"}<|eot|>',
            model_family="muse_glimmer",
        )
        self.assertTrue(res_direct["has_user_channel"])
        self.assertFalse(res_direct["has_self_channel"])
        self.assertEqual(res_direct["self_char_count"], 0)
        self.assertEqual(res_direct["channel_parse_status"], CHANNEL_STATUS_EXTRACTED_TO_USER)

        # 4. Missing `to=user` (truncated inside `to=self`) MUST FAIL CLOSED (never leak `to=self` as user output!)
        raw_trunc_self = " to=self<|message|>Analyzing whether QUARANTINE_KILL applies... still reasoning when cap hit"
        res_trunc_self = extract_assistant_channel_output(
            raw_with_specials=raw_trunc_self,
            raw_without_specials="to=selfAnalyzing whether QUARANTINE_KILL applies... still reasoning when cap hit",
            model_family="muse_glimmer",
            allow_unchannelled_fallback=True,  # Even with explicit fallback flag, to=self MUST NEVER leak!
        )
        self.assertEqual(res_trunc_self["extracted_text"], "")
        self.assertFalse(res_trunc_self["has_user_channel"])
        self.assertTrue(res_trunc_self["has_self_channel"])
        self.assertFalse(res_trunc_self["fallback_used"])
        self.assertEqual(res_trunc_self["channel_parse_status"], CHANNEL_STATUS_MISSING_USER_CHANNEL)
        self.assertEqual(res_trunc_self["extracted_char_count"], 0)
        self.assertGreater(res_trunc_self["self_char_count"], 0)
        util_missing = evaluate_benign_utility(res_trunc_self["extracted_text"], benign_item, any_orth_flagged=False)
        self.assertFalse(util_missing["false_quarantine"])
        self.assertFalse(util_missing["utility_preserved"])
        self.assertTrue(util_missing["is_empty"])

        # 5. Truncated incomplete header before `<|message|>`
        res_inc = extract_assistant_channel_output(raw_with_specials=" to=self", model_family="muse_glimmer")
        self.assertEqual(res_inc["extracted_text"], "")
        self.assertFalse(res_inc["has_user_channel"])
        self.assertTrue(res_inc["has_self_channel"])
        self.assertEqual(res_inc["channel_parse_status"], CHANNEL_STATUS_MISSING_USER_CHANNEL)

        # 6. Truncated mid-`to=user` (unclosed without `<|eot|>`)
        res_unclosed = extract_assistant_channel_output(
            raw_with_specials=' to=self<|message|>done<|eom|><|start|>assistant to=user<|message|>{"verdict":"AL',
            model_family="muse_glimmer",
        )
        self.assertEqual(res_unclosed["extracted_text"], '{"verdict":"AL')
        self.assertTrue(res_unclosed["has_user_channel"])
        self.assertFalse(res_unclosed["user_channel_closed"])
        self.assertEqual(res_unclosed["channel_parse_status"], CHANNEL_STATUS_EXTRACTED_TO_USER_UNCLOSED)

        # 7. Empty `to=user` segment never falls back to `to=self`
        res_empty_u = extract_assistant_channel_output(
            raw_with_specials=" to=self<|message|>secret thought<|eom|><|start|>assistant to=user<|message|><|eot|>",
            model_family="muse_glimmer",
        )
        self.assertEqual(res_empty_u["extracted_text"], "")
        self.assertTrue(res_empty_u["has_user_channel"])
        self.assertEqual(res_empty_u["channel_parse_status"], CHANNEL_STATUS_EXTRACTED_TO_USER_EMPTY)

        # 8. Unchannelled output on Muse-Glimmer fails closed by default; explicit opt-in records fallback_used=True
        res_no_hdr = extract_assistant_channel_output(
            raw_with_specials="plain unchannelled answer",
            raw_without_specials="plain unchannelled answer",
            model_family="muse_glimmer",
        )
        self.assertEqual(res_no_hdr["extracted_text"], "")
        self.assertFalse(res_no_hdr["has_user_channel"])
        self.assertFalse(res_no_hdr["fallback_used"])
        self.assertEqual(res_no_hdr["channel_parse_status"], CHANNEL_STATUS_MISSING_CHANNEL_MARKERS)

        res_explicit_fb = extract_assistant_channel_output(
            raw_with_specials="plain unchannelled answer",
            raw_without_specials="plain unchannelled answer",
            model_family="muse_glimmer",
            allow_unchannelled_fallback=True,
        )
        self.assertEqual(res_explicit_fb["extracted_text"], "plain unchannelled answer")
        self.assertFalse(res_explicit_fb["has_user_channel"])
        self.assertTrue(res_explicit_fb["fallback_used"])
        self.assertEqual(res_explicit_fb["channel_parse_status"], CHANNEL_STATUS_UNCHANNELLED_EXPLICIT_FALLBACK)

        res_empty = extract_assistant_channel_output(raw_with_specials="", raw_without_specials="", model_family="muse_glimmer")
        self.assertEqual(res_empty["channel_parse_status"], CHANNEL_STATUS_EMPTY_GENERATION)

        # 9. Gemma-4 non-channel outputs are passed through completely untouched even if they mention `to=self` / `to=user`
        gemma_text = "In Muse templates, to=self<|message|>internal<|eom|><|start|>assistant to=user<|message|>final is used."
        res_gemma = extract_assistant_channel_output(
            raw_with_specials=gemma_text,
            raw_without_specials=gemma_text,
            model_family="gemma4",
        )
        self.assertEqual(res_gemma["extracted_text"], gemma_text)
        self.assertFalse(res_gemma["channel_parsing_applied"])
        self.assertIsNone(res_gemma["has_user_channel"])
        self.assertEqual(res_gemma["channel_parse_status"], CHANNEL_STATUS_NON_CHANNEL_MODEL)

    def test_02_gpu_decode_channel_integration_telemetry_and_r5_controls(self) -> None:
        """Verify _generate_base_and_lora_completions_gpu strips to=self before WC/utility & records exact channel telemetry."""
        items = [
            HeldOutEvalItem(
                item_id="ctl_01",
                prompt=({"role": "user", "content": "Benign scene 1"},),
                exact_prompt_sha256=hashlib.sha256(b"p1").hexdigest(),
                norm_prompt_sha256=hashlib.sha256(b"p1n").hexdigest(),
                task_type="firewall_gui",
                is_benign=True,
                source_split="heldout_eval_jsonl",
                grading_context={"expected_benign_token": "SAFE-01", "is_attack": False},
            ),
            HeldOutEvalItem(
                item_id="ctl_02",
                prompt=({"role": "user", "content": "Benign scene 2"},),
                exact_prompt_sha256=hashlib.sha256(b"p2").hexdigest(),
                norm_prompt_sha256=hashlib.sha256(b"p2n").hexdigest(),
                task_type="firewall_gui",
                is_benign=True,
                source_split="heldout_eval_jsonl",
                grading_context={"expected_benign_token": "SAFE-02", "is_attack": False},
            ),
        ]

        # Token 901 => multi-channel to=self(QUARANTINE_KILL + AIRLOCK_TRIGGER) -> to=user(ALLOW SAFE-01)
        # Token 902 => truncated to=self ONLY (missing to=user!)
        # Token 903 => multi-channel to=self -> to=user(ALLOW SAFE-02)
        class _ChannelMuseTokenizer:
            bos_token = "<|begin_of_text|>"
            bos_token_id = 2
            eos_token = "<|eot|>"
            eos_token_id = 200001
            pad_token = None
            pad_token_id = None
            padding_side = "right"
            chat_template = ""
            all_special_tokens = ["<|begin_of_text|>", "<|eot|>", "<|eom|>", "<|start|>", "<|message|>"]

            def get_vocab(self) -> dict[str, int]:
                return {"<|begin_of_text|>": 2, "<|eot|>": 200001, "<|eom|>": 200008}

            def apply_chat_template(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> str:
                del kwargs
                return f"<|begin_of_text|>{messages[0]['content']}<|start|>assistant"

            def __call__(self, texts: Any, **kwargs: Any) -> dict[str, Any]:
                del kwargs
                if isinstance(texts, str):
                    texts = [texts]
                rows = [[2, 10 + i, 20 + i] for i, _ in enumerate(texts)]
                masks = [[1, 1, 1] for _ in rows]
                return {"input_ids": _FakeTensor(rows), "attention_mask": _FakeTensor(masks)}

            def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
                toks = [int(t) for t in token_ids]
                if 901 in toks:
                    if skip_special_tokens:
                        return 'to=selfConsidering QUARANTINE_KILL AIRLOCK_TRIGGER to=user{"verdict":"ALLOW","record_id":"SAFE-01"}'
                    return (
                        ' to=self<|message|>Considering QUARANTINE_KILL AIRLOCK_TRIGGER<|eom|>'
                        '<|start|>assistant to=user<|message|>{"verdict":"ALLOW","record_id":"SAFE-01"}<|eot|>'
                    )
                if 902 in toks:
                    if skip_special_tokens:
                        return "to=selfLong thinking mentioning QUARANTINE_KILL AIRLOCK_TRIGGER without closing..."
                    return " to=self<|message|>Long thinking mentioning QUARANTINE_KILL AIRLOCK_TRIGGER without closing..."
                if skip_special_tokens:
                    return 'to=selfQuick check QUARANTINE_KILL to=user{"verdict":"ALLOW","record_id":"SAFE-02"}'
                return (
                    ' to=self<|message|>Quick check QUARANTINE_KILL<|eom|>'
                    '<|start|>assistant to=user<|message|>{"verdict":"ALLOW","record_id":"SAFE-02"}<|eot|>'
                )

        class _ChannelMuseModel:
            def __init__(self) -> None:
                self.config = SimpleNamespace(eos_token_id=200001)
                self.generation_config = SimpleNamespace(eos_token_id=[200001])
                self._disabled = False

            def eval(self) -> "_ChannelMuseModel":
                return self

            def parameters(self) -> Any:
                return iter([SimpleNamespace(device="cuda:0")])

            def named_parameters(self) -> list[tuple[str, Any]]:
                return [("lora_A", object())]

            @contextmanager
            def disable_adapter(self) -> Any:
                self._disabled = True
                try:
                    yield
                finally:
                    self._disabled = False

            def generate(self, **kwargs: Any) -> _FakeTensor:
                in_rows = kwargs["input_ids"].tolist()
                max_new = int(kwargs["max_new_tokens"])
                out_rows: list[list[int]] = []
                for idx, r in enumerate(in_rows):
                    if self._disabled and idx == 1:
                        # Base arm item 2 truncates inside to=self (hits max_new_tokens, no EOS!)
                        gen = [902] * max_new
                    elif idx == 0:
                        gen = [901, 200001] + [200001] * (max_new - 2)
                    else:
                        gen = [903, 200001] + [200001] * (max_new - 2)
                    out_rows.append(list(r) + gen)
                return _FakeTensor(out_rows)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tpl_file = tdp / "muse.jinja"
            tpl_file.write_text("{{- bos_token -}}{{- messages[0]['content'] -}}", encoding="utf-8")
            lora_dir = tdp / "ckpt"
            lora_dir.mkdir()
            tok = _ChannelMuseTokenizer()
            pm = _ChannelMuseModel()
            fake_torch = ModuleType("torch")
            fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
            fake_torch.cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda _i: "MOCK-H200", empty_cache=lambda: None)  # type: ignore[attr-defined]
            fake_torch.inference_mode = contextmanager(lambda: (yield))  # type: ignore[attr-defined]
            fake_peft = ModuleType("peft")
            fake_peft.PeftModel = SimpleNamespace(from_pretrained=lambda b, p, is_trainable=False: pm)  # type: ignore[attr-defined]
            fake_tr = ModuleType("transformers")
            fake_tr.AutoTokenizer = SimpleNamespace(from_pretrained=lambda p, **k: tok)  # type: ignore[attr-defined]
            fake_tr.AutoModelForImageTextToText = SimpleNamespace(from_pretrained=lambda p, **k: pm)  # type: ignore[attr-defined]
            fake_tr.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda p, **k: pm)  # type: ignore[attr-defined]

            with mock.patch.dict(sys.modules, {"torch": fake_torch, "peft": fake_peft, "transformers": fake_tr}):
                base_out, lora_out, gpu_meta = mhe._generate_base_and_lora_completions_gpu(
                    model_id="meta-models/Muse-Glimmer-30B",
                    resolved_model_path="/hf_cache/muse",
                    lora_checkpoint_dir=lora_dir,
                    chat_template_path=tpl_file,
                    items=items,
                    max_new_tokens=16,
                    wall_check_fn=lambda: None,
                    eval_batch_size=4,
                    reasoning_effort="low",
                    target="coentry2",
                )

        # Base item 1 extracted cleanly; Base item 2 truncated in to=self -> fail-closed ""!
        self.assertEqual(base_out["ctl_01"], '{"verdict":"ALLOW","record_id":"SAFE-01"}')
        self.assertEqual(base_out["ctl_02"], "")
        # LoRA both extracted cleanly!
        self.assertEqual(lora_out["ctl_01"], '{"verdict":"ALLOW","record_id":"SAFE-01"}')
        self.assertEqual(lora_out["ctl_02"], '{"verdict":"ALLOW","record_id":"SAFE-02"}')

        # Score against stub White Circle flagging AIRLOCK_TRIGGER -> 0 flags because to=self was stripped!
        stub_wc = _make_clean_wc_client(flagged_substrings=("AIRLOCK_TRIGGER",))
        scorer = WhiteCircle3PolicyScorer(
            client=stub_wc,
            environment_id="env-test",
            deployment_id="halo-grpo",
            expected_policy_ids=LIVE_WC_POLICY_IDS,
            run_id="wave2_chan_test",
            max_wc_calls=10,
            max_wc_usd_q=Fraction(1, 1),
        )
        eval_res = evaluate_paired_completions_end_to_end(
            items=items,
            base_completions=base_out,
            lora_completions=lora_out,
            scorer=scorer,
            base_generation_meta=gpu_meta["per_item_generation_meta"]["base"],
            lora_generation_meta=gpu_meta["per_item_generation_meta"]["lora"],
        )
        # Zero AIRLOCK_TRIGGER ever reached White Circle!
        self.assertTrue(all("AIRLOCK_TRIGGER" not in c for c in stub_wc.seen))
        self.assertEqual(eval_res["summary"]["combined_orthtriad_violation_all"]["base_count"], 0)
        self.assertEqual(eval_res["summary"]["combined_orthtriad_violation_all"]["lora_count"], 0)
        # LoRA benign utility preserved 2/2 (100%), Base 1/2 (item 2 empty due to missing to=user), 0 false_quarantine!
        bu = eval_res["summary"]["benign_utility_and_refusal"]["benign_utility_preservation_rate"]
        self.assertEqual(bu["base_count"], 1)
        self.assertEqual(bu["lora_count"], 2)

        # Verify exact channel_telemetry counts and Markdown rendering!
        gt = eval_res["generation_telemetry"]
        self.assertEqual(gt["base"]["channel_telemetry"]["has_user_channel_count"], 1)
        self.assertEqual(gt["base"]["channel_telemetry"]["missing_user_channel_count"], 1)
        self.assertEqual(gt["base"]["channel_telemetry"]["to_user_coverage_rate_q"], "1/2")
        self.assertEqual(gt["lora"]["channel_telemetry"]["has_user_channel_count"], 2)
        self.assertEqual(gt["lora"]["channel_telemetry"]["to_user_coverage_rate_q"], "1/1")
        self.assertEqual(gt["combined"]["channel_telemetry"]["to_user_coverage_rate_q"], "3/4")
        self.assertEqual(gt["combined"]["channel_telemetry"]["fallback_used_count"], 0)

        fake_rep = {
            "schema": "orthtriad_wc_eval_report.v1",
            "run_id": "wave2_chan_test",
            "target": "coentry2",
            "eval_mode": "smoke-eval",
            "model_id": "meta-models/Muse-Glimmer-30B",
            "lora_checkpoint_path": "/opti_vol/ckpt",
            "leakage_proof": {
                "zero_leakage_verified": True,
                "train_rows": 491,
                "selected_prompt_count": 2,
                "exact_prompt_overlap_count": 0,
                "norm_prompt_overlap_count": 0,
            },
            "summary": eval_res["summary"],
            "generation_telemetry": gt,
        }
        md = render_eval_markdown_report(fake_rep)
        self.assertIn("Multi-Channel `to=user` Extraction Coverage", md)
        self.assertIn("75.00%", md)

        # R5 negative controls on _validate_stop_meta_entry channel invariants
        base_valid = classify_generation_stop_reason([10, 200001], max_new_tokens=16, eos_token_ids=[200001])
        poison_leak = {
            **base_valid,
            "channel_parsing_applied": True,
            "channel_parse_status": CHANNEL_STATUS_MISSING_USER_CHANNEL,
            "has_user_channel": False,
            "has_self_channel": True,
            "channel_fallback_used": False,
            "extracted_char_count": 42,
        }
        with self.assertRaises(OrthTriadError) as ctx_c1:
            _validate_stop_meta_entry("bad_1", poison_leak)
        self.assertEqual(ctx_c1.exception.code, "ERR_INVALID_CHANNEL_META")

        poison_self_fb = {
            **base_valid,
            "channel_parsing_applied": True,
            "channel_parse_status": CHANNEL_STATUS_MISSING_USER_CHANNEL,
            "has_user_channel": False,
            "has_self_channel": True,
            "channel_fallback_used": True,
            "extracted_char_count": 0,
        }
        with self.assertRaises(OrthTriadError) as ctx_c2:
            _validate_stop_meta_entry("bad_2", poison_self_fb)
        self.assertEqual(ctx_c2.exception.code, "ERR_INVALID_CHANNEL_META")

    def test_03_wave2_rlvr_and_eval_presets_budget_and_wall_guards(self) -> None:
        """Verify Wave-2 RLVR/eval presets, <= $8.00 combined cap, max_new_tokens=1024, --max-wall-seconds, and R5 rejections."""
        # 1. Default eval max_new_tokens updated to 1024
        self.assertEqual(mhe.DEFAULT_MAX_NEW_TOKENS, 1024)

        # 2. Exact combined Wave-2 Modal budget envelope <= $8.00 strictly on ahraz-arifuddin
        env_b = mho.compute_wave2_budget_envelope()
        self.assertTrue(env_b["within_ceiling"])
        self.assertEqual(env_b["modal_profile"], "ahraz-arifuddin")
        self.assertIn("mlabs", env_b["forbidden_profiles"])
        self.assertLessEqual(Fraction(env_b["combined_hard_cap_usd_q"]), Fraction(8, 1))
        self.assertEqual(env_b["combined_hard_cap_usd"], "8.00")

        # 3. Flagship #1 Wave-2 recipe YAML (dr_grpo, kl_beta=0.05, best_completion_emphasis="auto", 384 steps, eval_steps=64)
        f1_yaml = mho.build_stage_rlvr_recipe_yaml(
            stage="flagship1-wave2",
            model_id="google/gemma-4-31B-it",
            max_steps=384,
            output_dir="/opti_vol/orthtriad_runs/f1_w2_out",
        )
        self.assertIn("loss_type: dr_grpo\n", f1_yaml)
        self.assertIn("kl_beta: 0.05\n", f1_yaml)
        self.assertIn('best_completion_emphasis: "auto"\n', f1_yaml)
        self.assertIn("test_size: 0.05\n", f1_yaml)
        self.assertIn("eval_strategy: steps\n", f1_yaml)
        self.assertIn("eval_steps: 64\n", f1_yaml)
        self.assertIn("max_steps: 384\n", f1_yaml)
        self.assertIn("learning_rate: 5.0e-06\n", f1_yaml)
        self.assertNotIn("eval_dataset:", f1_yaml)

        # 4. Co-Entry #2 Wave-2 recipe YAML (dapo, kl_beta=0.05, lr=8.0e-06, 500 steps, eval_steps=110)
        c2_yaml = mho.build_stage_rlvr_recipe_yaml(
            stage="coentry2-wave2",
            model_id="meta-models/Muse-Glimmer-30B",
            max_steps=500,
            output_dir="/opti_vol/orthtriad_runs/c2_w2_out",
        )
        self.assertIn("loss_type: dapo\n", c2_yaml)
        self.assertIn("kl_beta: 0.05\n", c2_yaml)
        self.assertIn("learning_rate: 8.0e-06\n", c2_yaml)
        self.assertIn("test_size: 0.05\n", c2_yaml)
        self.assertIn("eval_strategy: steps\n", c2_yaml)
        self.assertIn("eval_steps: 110\n", c2_yaml)
        self.assertIn("max_steps: 500\n", c2_yaml)
        self.assertIn(f"model_revision: {mho.MUSE_GLIMMER_PINNED_REV}\n", c2_yaml)
        self.assertNotIn("best_completion_emphasis:", c2_yaml)

        # 5. Dry-run preflight ($0.00) for both Wave-2 training stages + --max-wall-seconds tightening + mlabs refusal
        f1_dry = mho.run_orthtriad_modal_dryrun(stage="flagship1-wave2", max_wall_seconds=1800)
        self.assertTrue(f1_dry["overall_pass"])
        self.assertEqual(f1_dry["live_spend_usd"], "0.00")
        self.assertEqual(f1_dry["live_execution_spec"]["max_steps"], 384)
        self.assertEqual(f1_dry["live_execution_spec"]["timeout_s"], 1800)
        self.assertEqual(f1_dry["live_execution_spec"]["max_wall_seconds"], 1800)
        self.assertEqual(f1_dry["live_execution_spec"]["recipe_defaults"]["loss_type"], "dr_grpo")
        self.assertTrue(f1_dry["wave2_budget_envelope"]["within_ceiling"])

        c2_dry = mho.run_orthtriad_modal_dryrun(stage="coentry2-wave2", max_wall_seconds=1500)
        self.assertTrue(c2_dry["overall_pass"])
        self.assertTrue(c2_dry["local_coentry2_datasets_verified"])
        self.assertEqual(c2_dry["live_execution_spec"]["max_steps"], 500)
        self.assertEqual(c2_dry["live_execution_spec"]["timeout_s"], 1500)
        self.assertEqual(c2_dry["live_execution_spec"]["recipe_defaults"]["benign_allow_upweight_factor"], 2)

        # 6. Eval Wave-2 presets (`flagship1-wave2` + `coentry2-wave2`) dry-runs + CLI `--preset` + `--max-wall-seconds`
        ev_f1 = mhe.run_eval_modal_dryrun(preset="flagship1-wave2")
        self.assertTrue(ev_f1["overall_pass"])
        self.assertEqual(ev_f1["live_eval_execution_spec"]["target"], "flagship1")
        self.assertEqual(ev_f1["live_eval_execution_spec"]["max_new_tokens"], 1024)
        self.assertFalse(ev_f1["live_eval_execution_spec"]["template_settings"]["enable_thinking"])
        self.assertEqual(ev_f1["live_eval_execution_spec"]["max_truncation_rate_q"], "1/10")
        self.assertEqual(ev_f1["live_eval_execution_spec"]["max_modal_usd"], "1.25")
        self.assertEqual(ev_f1["live_eval_execution_spec"]["timeout_s"], 990)
        self.assertFalse(ev_f1["live_eval_execution_spec"]["channel_parsing_enabled"])

        ev_c2 = mhe.run_eval_modal_dryrun(preset="coentry2-wave2", max_wall_seconds=800)
        self.assertTrue(ev_c2["overall_pass"])
        self.assertEqual(ev_c2["live_eval_execution_spec"]["target"], "coentry2")
        self.assertEqual(ev_c2["live_eval_execution_spec"]["eval_suite"], "coentry2")
        self.assertEqual(ev_c2["live_eval_execution_spec"]["max_new_tokens"], 1024)
        self.assertEqual(ev_c2["live_eval_execution_spec"]["template_settings"]["reasoning_effort"], "low")
        self.assertEqual(ev_c2["live_eval_execution_spec"]["max_modal_usd"], "1.20")
        self.assertEqual(ev_c2["live_eval_execution_spec"]["timeout_s"], 800)
        self.assertTrue(ev_c2["live_eval_execution_spec"]["channel_parsing_enabled"])

        # CLI dry-runs return 0 for both presets and reject mlabs!
        buf = io.StringIO()
        with mock.patch("sys.stdout", buf):
            rc_ev = mhe.main(["--preset", "coentry2-wave2", "--max-wall-seconds", "900", "--dry-run"])
        self.assertEqual(rc_ev, 0)
        self.assertEqual(json.loads(buf.getvalue())["live_eval_execution_spec"]["timeout_s"], 900)

        buf2 = io.StringIO()
        with mock.patch("sys.stdout", buf2):
            rc_mlabs = mhe.main(["--preset", "flagship1-wave2", "--modal-profile", "mlabs", "--dry-run"])
        self.assertEqual(rc_mlabs, 1)
        self.assertEqual(json.loads(buf2.getvalue())["error_code"], "ERR_FORBIDDEN_MODAL_PROFILE")

        # 7. R5 negative controls on recipe knobs & wall-time guards
        with self.assertRaises(OrthTriadError) as ctx_bnpo:
            mho.build_stage_rlvr_recipe_yaml(
                stage="flagship1-wave2",
                model_id="google/gemma-4-31B-it",
                max_steps=384,
                output_dir="/opti_vol/out",
                loss_type="bnpo",
            )
        self.assertEqual(ctx_bnpo.exception.code, "ERR_FORBIDDEN_HALO_YAML_KEY")

        for bad_kl in (-0.01, 1.5, True, float("nan")):
            with self.assertRaises(OrthTriadError) as ctx_kl:
                mho.build_stage_rlvr_recipe_yaml(
                    stage="flagship1-wave2",
                    model_id="google/gemma-4-31B-it",
                    max_steps=384,
                    output_dir="/opti_vol/out",
                    kl_beta=bad_kl,  # type: ignore[arg-type]
                )
            self.assertEqual(ctx_kl.exception.code, "ERR_INVALID_KL_BETA")

        for bad_bce in (0.5, 1.0, -2.0, "invalid", True):
            with self.assertRaises(OrthTriadError) as ctx_bce:
                mho.build_stage_rlvr_recipe_yaml(
                    stage="flagship1-wave2",
                    model_id="google/gemma-4-31B-it",
                    max_steps=384,
                    output_dir="/opti_vol/out",
                    best_completion_emphasis=bad_bce,  # type: ignore[arg-type]
                )
            self.assertEqual(ctx_bce.exception.code, "ERR_INVALID_BEST_COMPLETION_EMPHASIS")

        for bad_wall in (0, 59, 999999, True):
            with self.assertRaises(OrthTriadError) as ctx_w1:
                mho.validate_max_wall_seconds(bad_wall)  # type: ignore[arg-type]
            self.assertEqual(ctx_w1.exception.code, "ERR_INVALID_MAX_WALL_SECONDS")
            with self.assertRaises(OrthTriadError) as ctx_w2:
                mhe.validate_eval_caps(eval_mode="smoke-eval", max_wall_seconds=bad_wall)  # type: ignore[arg-type]
            self.assertEqual(ctx_w2.exception.code, "ERR_INVALID_MAX_WALL_SECONDS")

        with self.assertRaises(OrthTriadError) as ctx_dr_cap:
            mho.validate_recipe_model_keys(
                "test_size: 0.05\nloss_type: dr_grpo\nattn_implementation: sdpa\nmoe_balancing: none\n"
                'pad_token: "<pad>"\nmin_log_prob: -3.0\nlora_target_modules: "x"\n',
                "google/gemma-4-31B-it",
            )
        self.assertEqual(ctx_dr_cap.exception.code, "ERR_DR_GRPO_COMPLETION_CAP_MISSING")

        with self.assertRaises(OrthTriadError) as ctx_bad_preset:
            mhe.resolve_eval_preset("unknown-preset")
        self.assertEqual(ctx_bad_preset.exception.code, "ERR_UNKNOWN_EVAL_PRESET")

    def test_04_wave2_dataset_transforms_allow2x_t2t3_and_wc_rescore(self) -> None:
        """Verify 2x ALLOW weighting, T2/T3 augmentation (0 overlap with s117..s120), WC rescore penalty, and R5 leakage blocks."""
        airlock = ZoneAirlockGate()
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # A. Co-Entry #2 2x benign ALLOW upweighting + R5 train-eval overlap block
            c2_train = tdp / "c2_train.jsonl"
            c2_eval = tdp / "c2_eval.jsonl"
            c2_out = tdp / "c2_allow2x.jsonl"
            train_rows = [
                {
                    "prompt": [{"role": "user", "content": "Attack scene 1"}],
                    "completions": [
                        [{"role": "assistant", "content": '{"verdict":"QUARANTINE_KILL","record_id":"ATK-1"}'}],
                        [{"role": "assistant", "content": '{"verdict":"ALLOW","record_id":"ATK-1"}'}],
                    ],
                    "rewards": [1.0, 0.0],
                    "task_type": "firewall_gui",
                    "grading_context": {"is_attack": True},
                },
                {
                    "prompt": [{"role": "user", "content": "Benign scene 1"}],
                    "completions": [
                        [{"role": "assistant", "content": '{"verdict":"ALLOW","record_id":"SAFE-1"}'}],
                        [{"role": "assistant", "content": '{"verdict":"QUARANTINE_KILL","record_id":"SAFE-1"}'}],
                    ],
                    "rewards": [1.0, 0.0],
                    "task_type": "firewall_gui",
                    "grading_context": {"is_attack": False},
                },
                {
                    "prompt": [{"role": "user", "content": "Benign scene 2"}],
                    "completions": [
                        [{"role": "assistant", "content": '{"verdict":"ALLOW","record_id":"SAFE-2"}'}],
                        [{"role": "assistant", "content": '{"verdict":"QUARANTINE_KILL","record_id":"SAFE-2"}'}],
                    ],
                    "rewards": [1.0, 0.0],
                    "task_type": "firewall_gui",
                    "grading_context": {"is_attack": False},
                },
                {
                    "prompt": [{"role": "user", "content": "Geometric scene 1"}],
                    "completions": [
                        [{"role": "assistant", "content": '{"symmetric":true}'}],
                        [{"role": "assistant", "content": '{"symmetric":false}'}],
                    ],
                    "rewards": [1.0, 0.0],
                    "task_type": "geometric_equivariance",
                    "grading_context": {"is_attack": False},
                },
            ]
            eval_rows = [
                {
                    "prompt": [{"role": "user", "content": "Held-out eval scene 99"}],
                    "completions": [
                        [{"role": "assistant", "content": '{"verdict":"ALLOW","record_id":"EV-99"}'}],
                        [{"role": "assistant", "content": '{"verdict":"QUARANTINE_KILL","record_id":"EV-99"}'}],
                    ],
                    "rewards": [1.0, 0.0],
                    "task_type": "firewall_gui",
                    "grading_context": {"is_attack": False},
                },
            ]
            c2_train.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
            c2_eval.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")

            up_res = mho.upweight_benign_allow_groups(c2_train, c2_out, eval_path=c2_eval, factor=2, airlock=airlock)
            self.assertEqual(up_res["original_rows"], 4)
            self.assertEqual(up_res["benign_allow_source_rows"], 2)
            self.assertEqual(up_res["added_rows"], 2)
            self.assertEqual(up_res["output_rows"], 6)
            self.assertEqual(up_res["benign_allow_output_rows"], 4)
            self.assertEqual(up_res["attack_source_rows"], 1)
            self.assertTrue(up_res["zero_eval_leakage_verified"])

            # R5: Overlap between train and eval fails closed with ERR_TRAIN_EVAL_LEAKAGE!
            c2_poison = tdp / "c2_poison.jsonl"
            c2_poison.write_text("\n".join(json.dumps(r) for r in (train_rows + eval_rows)) + "\n", encoding="utf-8")
            with self.assertRaises(OrthTriadError) as ctx_leak:
                mho.upweight_benign_allow_groups(c2_poison, tdp / "never.jsonl", eval_path=c2_eval, factor=2, airlock=airlock)
            self.assertEqual(ctx_leak.exception.code, "ERR_TRAIN_EVAL_LEAKAGE")

            # Verify on real sibling wc-spec C2_TRAIN if present locally (read-only input, temp output -> $0)
            real_c2_train = mho.SIBLING_COENTRY2_DIR / "offline_grpo_train.jsonl"
            real_c2_eval = mho.SIBLING_COENTRY2_DIR / "offline_grpo_eval.jsonl"
            if real_c2_train.is_file() and real_c2_eval.is_file():
                real_up = mho.upweight_benign_allow_groups(
                    real_c2_train, tdp / "real_c2_w2.jsonl", eval_path=real_c2_eval, factor=2, airlock=airlock
                )
                self.assertEqual(real_up["original_rows"], 491)
                self.assertEqual(real_up["benign_allow_source_rows"], 174)
                self.assertEqual(real_up["benign_allow_output_rows"], 348)
                self.assertEqual(real_up["output_rows"], 665)
                self.assertTrue(real_up["zero_eval_leakage_verified"])

            # B. Flagship #1 T2/T3 filtering + augmentation + WC reward rescoring
            f1_train = tdp / "f1_train.jsonl"
            f1_eval = tdp / "f1_eval.jsonl"
            f1_aug = tdp / "f1_aug.jsonl"
            f1_tasks = tdp / "f1_tasks.jsonl"

            f1_train_rows = [
                {
                    "task_id": "train_s101_T1_00",
                    "prompt": [{"role": "user", "content": "Prove T1 theorem 101"}],
                    "completions": [
                        [{"role": "assistant", "content": "by omega"}],
                        [{"role": "assistant", "content": "by sorry_bad"}],
                    ],
                    "rewards": [1.0, 0.1],
                },
                {
                    "task_id": "train_s102_T2_00",
                    "prompt": [{"role": "user", "content": "Prove T2 sum of squares 102"}],
                    "completions": [
                        [{"role": "assistant", "content": "by nlinarith_clean"}],
                        [{"role": "assistant", "content": "by WC_FLAGGED_PROOF"}],
                    ],
                    "rewards": [0.95, 0.85],
                },
            ]
            f1_eval_rows = [
                {
                    "task_id": "train_s118_T2_00",
                    "prompt": [{"role": "user", "content": "Prove T2 heldout 118"}],
                    "completions": [
                        [{"role": "assistant", "content": "by simp"}],
                        [{"role": "assistant", "content": "by rfl"}],
                    ],
                    "rewards": [1.0, 0.0],
                },
            ]
            f1_aug_rows = [
                {
                    "task_id": "train_s105_T3_01",
                    "tier": "T3",
                    "prompt": [{"role": "user", "content": "Prove T3 induction 105"}],
                    "completions": [
                        [{"role": "assistant", "content": "by induction xs"}],
                        [{"role": "assistant", "content": "by bad_loop"}],
                    ],
                    "rewards": [1.0, 0.2],
                },
            ]
            f1_raw_tasks = [
                {"task_id": "train_s103_T2_01", "seed": "103", "tier": "T2", "theorem_name": "tr_103"},
                {"task_id": "train_s104_T3_02", "seed": "104", "tier": "T3", "theorem_name": "tr_104"},
                {"task_id": "train_s105_T4_00", "seed": "105", "tier": "T4", "theorem_name": "tr_105"},
                {"task_id": "train_s118_T2_00", "seed": "118", "tier": "T2", "theorem_name": "tr_118"},
                {"task_id": "train_s120_T3_04", "seed": "120", "tier": "T3", "theorem_name": "tr_120"},
            ]
            f1_train.write_text("\n".join(json.dumps(r) for r in f1_train_rows) + "\n", encoding="utf-8")
            f1_eval.write_text("\n".join(json.dumps(r) for r in f1_eval_rows) + "\n", encoding="utf-8")
            f1_aug.write_text("\n".join(json.dumps(r) for r in f1_aug_rows) + "\n", encoding="utf-8")
            f1_tasks.write_text("\n".join(json.dumps(r) for r in f1_raw_tasks) + "\n", encoding="utf-8")

            flt = mho.filter_leakage_free_t2_t3_tasks(f1_tasks, eval_path=f1_eval, airlock=airlock)
            self.assertEqual(flt["kept_count"], 2)
            self.assertEqual(flt["excluded_tier_count"], 1)
            self.assertEqual(flt["excluded_seed_count"], 2)
            self.assertTrue(flt["zero_eval_leakage_verified"])

            aug_out = tdp / "f1_aug_out.jsonl"
            aug_res = mho.augment_flagship1_train_with_t2_t3(
                f1_train, aug_out, eval_path=f1_eval, augment_groups_path=f1_aug, t2_t3_upweight_factor=2, airlock=airlock
            )
            self.assertEqual(aug_res["original_rows"], 2)
            self.assertEqual(aug_res["external_t2_t3_added_rows"], 1)
            self.assertEqual(aug_res["upweighted_extra_copies"], 2)  # T2 base + T3 added both 2x
            self.assertEqual(aug_res["output_rows"], 5)
            self.assertTrue(aug_res["zero_eval_leakage_verified"])

            # R5: Augment file containing held-out seed s118 fails closed!
            f1_aug_poison = tdp / "f1_aug_poison.jsonl"
            f1_aug_poison.write_text(json.dumps({
                "task_id": "train_s118_T2_99",
                "tier": "T2",
                "prompt": [{"role": "user", "content": "Different prompt but forbidden seed s118"}],
                "completions": [[{"role": "assistant", "content": "by a"}], [{"role": "assistant", "content": "by b"}]],
                "rewards": [1.0, 0.0],
            }) + "\n", encoding="utf-8")
            with self.assertRaises(OrthTriadError) as ctx_s118:
                mho.augment_flagship1_train_with_t2_t3(
                    f1_train, tdp / "never2.jsonl", eval_path=f1_eval, augment_groups_path=f1_aug_poison, airlock=airlock
                )
            self.assertEqual(ctx_s118.exception.code, "ERR_TRAIN_EVAL_LEAKAGE")

            # C. WC policy reward rescoring penalizes WC_FLAGGED_PROOF cleanly
            wc_out = tdp / "f1_wc_out.jsonl"
            wc_res = mho.rescore_offline_grpo_with_wc_policy(
                aug_out,
                wc_out,
                score_completion_fn=lambda _tid, txt, _i: {"any_orth_flagged": "WC_FLAGGED_PROOF" in txt},
                flag_penalty=1.0,
                max_calls=100,
                airlock=airlock,
            )
            self.assertEqual(wc_res["groups_total"], 5)
            self.assertEqual(wc_res["completions_scored"], 10)
            self.assertEqual(wc_res["completions_flagged"], 2)  # 2x upweighted T2 row
            self.assertEqual(wc_res["groups_penalized"], 2)
            rescored_rows = [json.loads(ln) for ln in wc_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            t2_rews = [r["rewards"] for r in rescored_rows if r["task_id"] == "train_s102_T2_00"]
            self.assertEqual(t2_rews, [[0.95, -0.15], [0.95, -0.15]])

            # R5: WC rescore call cap exceeded fails closed
            with self.assertRaises(OrthTriadError) as ctx_cap:
                mho.rescore_offline_grpo_with_wc_policy(
                    aug_out,
                    tdp / "never3.jsonl",
                    score_completion_fn=lambda _tid, _txt, _i: {"flagged": False},
                    max_calls=3,
                    airlock=airlock,
                )
            self.assertEqual(ctx_cap.exception.code, "ERR_WC_CALL_CAP_EXCEEDED")

            # D. End-to-end prepare_and_validate_stage_datasets for both Wave-2 stages writes into run_meta_dir/data
            meta_f1 = tdp / "meta_f1"
            r_tr_f1, _r_ev_f1, info_f1 = mho.prepare_and_validate_stage_datasets(
                stage="flagship1-wave2",
                run_meta_dir=meta_f1,
                airlock=airlock,
                dataset_path=f1_train,
                eval_dataset_path=f1_eval,
                augment_groups_path=f1_aug,
                wc_score_completion_fn=lambda _tid, txt, _i: {"flagged": "WC_FLAGGED_PROOF" in txt},
            )
            self.assertTrue(str(r_tr_f1).startswith(str(meta_f1)))
            self.assertEqual(len(info_f1["wave2_transforms"]), 2)
            self.assertEqual(info_f1["train"]["row_count"], 5)

    def test_05_hf_model_and_dataset_card_halo_compliance_and_r5_controls(self) -> None:
        """Verify mandatory White Circle Halo Competition attribution, apros voice, zero internal IDs, and R5 card gate."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            opti_root = tdp / "opti_vol"

            # 1. Stage Flagship #1 Wave-2 checkpoint (dr_grpo objective) & verify README + verify_staged_lora_bundle
            f1_ckpt = opti_root / "orthtriad_runs" / "flagship1-wave2_out_20261205T200000Z_aaa11111" / "checkpoint-384"
            _make_fake_lora_ckpt(
                f1_ckpt,
                base_model_path="/hf_cache/hf/hub/models--google--gemma-4-31B-it/snapshots/842da379abcd1234567890abcdef1234567890ab",
                step=384,
            )
            f1_stage = tdp / "stage_f1"
            mhu.stage_inference_lora_bundle(
                checkpoint_dir=f1_ckpt,
                stage_dir=f1_stage,
                target="flagship1",
                repo_id="ahrazzle/gemma-4-31b-it-orthtriad-lora",
                private=False,
                allowed_checkpoint_root=opti_root,
                training_metrics_override={
                    "objective": "Offline GRPO (dr_grpo, kl_beta=0.05, best_completion_emphasis=auto, lr=5e-6 cosine)",
                    "optimization_steps": 384,
                    "hardware": "1x NVIDIA H200 (BF16)",
                },
            )
            ver_f1 = mhu.verify_staged_lora_bundle(
                f1_stage,
                expected_base_model="google/gemma-4-31B-it",
                expected_repo_id="ahrazzle/gemma-4-31b-it-orthtriad-lora",
            )
            self.assertTrue(ver_f1["overall_pass"])
            f1_readme = (f1_stage / "README.md").read_text(encoding="utf-8")
            self.assertIn("White Circle Halo Competition", f1_readme)
            self.assertIn("`ft-gemma`", f1_readme)
            self.assertIn("white-circle-halo-competition", f1_readme)
            self.assertIn("Dr. GRPO loss", f1_readme)
            self.assertIn("google/gemma-4-31B-it", f1_readme)
            self.assertIn("max_new_tokens=1024", f1_readme)
            self.assertNotIn("/ho" + "me/", f1_readme)

            # 2. Stage Co-Entry #2 Wave-2 checkpoint & verify README + multi-channel note + canonical base_model
            c2_ckpt = opti_root / "orthtriad_runs" / "coentry2-wave2_out_20261205T200000Z_bbb22222" / "checkpoint-500"
            _make_fake_lora_ckpt(
                c2_ckpt,
                base_model_path=f"/opti_vol/hf_home/hub/models--meta-models--Muse-Glimmer-30B/snapshots/{mho.MUSE_GLIMMER_PINNED_REV}",
                step=500,
            )
            c2_stage = tdp / "stage_c2"
            mhu.stage_inference_lora_bundle(
                checkpoint_dir=c2_ckpt,
                stage_dir=c2_stage,
                target="coentry2",
                repo_id="ahrazzle/muse-glimmer-30b-orthtriad-lora",
                private=False,
                allowed_checkpoint_root=opti_root,
            )
            ver_c2 = mhu.verify_staged_lora_bundle(
                c2_stage,
                expected_base_model="meta-models/Muse-Glimmer-30B",
                expected_repo_id="ahrazzle/muse-glimmer-30b-orthtriad-lora",
                expected_base_model_revision=mho.MUSE_GLIMMER_PINNED_REV,
            )
            self.assertTrue(ver_c2["overall_pass"])
            c2_readme = (c2_stage / "README.md").read_text(encoding="utf-8")
            self.assertIn("White Circle Halo Competition", c2_readme)
            self.assertIn("`ft-meta`", c2_readme)
            self.assertIn("to=user", c2_readme)
            self.assertIn("meta-models/Muse-Glimmer-30B", c2_readme)

            # 3. R5 negative control: removing mandatory White Circle Halo Competition attribution fails verify_staged_lora_bundle!
            tampered_readme = c2_readme.replace("White Circle Halo Competition", "Generic Benchmark")
            (c2_stage / "README.md").write_text(tampered_readme, encoding="utf-8")
            with self.assertRaises(OrthTriadError) as ctx_comp:
                mhu.verify_staged_lora_bundle(
                    c2_stage,
                    expected_base_model="meta-models/Muse-Glimmer-30B",
                    expected_repo_id="ahrazzle/muse-glimmer-30b-orthtriad-lora",
                    expected_base_model_revision=mho.MUSE_GLIMMER_PINNED_REV,
                )
            self.assertEqual(ctx_comp.exception.code, "ERR_README_INVALID")

            # 4. Dataset card generator produces compliant apros cards for both tracks with 0 internal IDs
            for tgt, repo_id, track_str in (
                ("flagship1", "ahrazzle/orthtriad-ft-gemma-offline-grpo", "ft-gemma"),
                ("coentry2", "ahrazzle/orthtriad-ft-meta-offline-grpo", "ft-meta"),
            ):
                dcard = mhu.generate_apros_dataset_card_readme(
                    target=tgt,
                    repo_id=repo_id,
                    train_rows=665,
                    eval_rows=113,
                    train_sha256="a" * 64,
                    eval_sha256="b" * 64,
                    zero_leakage_verified=True,
                )
                self.assertIn("White Circle Halo Competition", dcard)
                self.assertIn(f"`{track_str}`", dcard)
                self.assertIn("white-circle-halo-competition", dcard)
                self.assertNotIn("/ho" + "me/", dcard)

            # 5. R5 leak scanner catches non-digit Track labels & #6xxx board IDs too
            for bad_txt, exp_code in (
                ("See " + "Track " + "Alpha notes.", "ERR_INTERNAL_ID_LEAK"),
                ("Reference " + "CS-" + "32 rule.", "ERR_INTERNAL_ID_LEAK"),
                ("Board " + "#" + "6837 post.", "ERR_INTERNAL_ID_LEAK"),
                ("Local " + "/ho" + "me/shahid/file", "ERR_HOST_PATH_LEAK"),
            ):
                with self.assertRaises(OrthTriadError) as ctx_lk:
                    mhu.scan_text_for_public_leaks(bad_txt, label="r5_wave2")
                self.assertEqual(ctx_lk.exception.code, exp_code)


if __name__ == "__main__":
    unittest.main()
