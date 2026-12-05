#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic $0 CPU unit & R5 negative-control suite for:
1. Official `halo-private` template alignment (`enable_thinking`, `reasoning_effort`).
2. Left-padded batched GPU `generate()` (`bs=1`, `bs=3`, `bs=16`, uneven final batch) matching `bs=1` outputs.
3. Exact-Fraction `stop_reason` / `truncated_count` / `truncation_rate` telemetry & fail-closed gate.
4. Fail-closed Modal-to-HF `private=True` LoRA uploader (strict whitelist, `apros` README, `LICENSE`, `SHA256SUMS`, `0` leaks).

Zero bare asserts, zero GPU/network calls, `WEIGHTS=0` in repo, safe under `-I -B`, `-I -O -B`, and `-I -B -W error`.
"""
from __future__ import annotations

from contextlib import contextmanager
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock
from typing import Any, Iterator, Mapping, Sequence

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
    LIVE_WC_DEPLOYMENT_ID,
    LIVE_WC_ENVIRONMENT_ID,
    LIVE_WC_ORTHTRIAD_POLICIES,
    HeldOutEvalItem,
    STOP_REASON_EMPTY,
    STOP_REASON_EOS,
    STOP_REASON_MAX_NEW_TOKENS,
    STOP_REASON_STOPPED_WITHOUT_EOS,
    classify_generation_stop_reason,
    render_eval_markdown_report,
    summarize_paired_generation_telemetry,
)
from wc_opti.orthtriad_qsi_gate import OrthTriadError, payload_sha256  # noqa: E402


class _BatchFakeTensor:
    """Minimal 2D tensor mock supporting `.to()`, `.shape`, `.tolist()`, and row indexing."""

    def __init__(self, rows: list[list[int]]) -> None:
        self._rows = [list(r) for r in rows]
        self.shape = (len(self._rows), len(self._rows[0]) if self._rows else 0)

    def to(self, _device: Any) -> "_BatchFakeTensor":
        return self

    def tolist(self) -> list[list[int]]:
        return [list(r) for r in self._rows]

    def __getitem__(self, idx: int) -> list[int]:
        return self._rows[idx]


class _VariableLengthLeftPadTokenizer:
    """Realistic left-padded batch tokenizer producing variable prompt lengths with single BOS."""

    bos_token = "<bos>"
    bos_token_id = 2
    eos_token = "<eos>"
    eos_token_id = 1
    unk_token_id = 3
    all_special_tokens = ["<bos>", "<eos>", "<pad>", "<turn|>", "<|tool_response>"]

    def __init__(self, *, native_pad_id: int | None = 0, include_pad_in_vocab: bool = True) -> None:
        self.pad_token_id: int | None = native_pad_id
        self.pad_token: str | None = "<pad>" if native_pad_id is not None else None
        self.padding_side: str = "right"
        self.chat_template: str | None = None
        self._include_pad_in_vocab = include_pad_in_vocab
        self.recorded_template_kwargs: list[dict[str, Any]] = []
        self.recorded_call_kwargs: list[dict[str, Any]] = []

    def get_vocab(self) -> dict[str, int]:
        v = {"<bos>": 2, "<eos>": 1, "<turn|>": 106, "<|tool_response>": 50}
        if self._include_pad_in_vocab:
            v["<pad>"] = 0
        return v

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.get_vocab().get(tok, 3)

    def apply_chat_template(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        del tokenize, add_generation_prompt
        self.recorded_template_kwargs.append(dict(kwargs))
        et = kwargs.get("enable_thinking", True)
        re_lvl = kwargs.get("reasoning_effort")
        tag = f"ET={et}|RE={re_lvl}|"
        return "<bos>" + tag + messages[-1]["content"]

    def _encode_single(self, text: str, *, add_special_tokens: bool) -> list[int]:
        # Deterministic variable-length token stream directly proportional to character count.
        payload = text[5:] if text.startswith("<bos>") else text
        body = [20 + (ord(ch) % 60) for ch in payload]
        ids = ([2] + body) if text.startswith("<bos>") else body
        if add_special_tokens:
            ids = [2] + ids
        return ids

    def __call__(self, texts: str | Sequence[str], **kwargs: Any) -> dict[str, _BatchFakeTensor]:
        self.recorded_call_kwargs.append(dict(kwargs))
        add_spec = bool(kwargs.get("add_special_tokens", True))
        max_len = int(kwargs.get("max_length", 2048))
        batch = [texts] if isinstance(texts, str) else list(texts)
        encoded_rows = [self._encode_single(t, add_special_tokens=add_spec)[:max_len] for t in batch]
        pad_id = self.pad_token_id if self.pad_token_id is not None else 0
        width = max(len(r) for r in encoded_rows)
        padded_ids: list[list[int]] = []
        padded_masks: list[list[int]] = []
        for r in encoded_rows:
            pad_n = width - len(r)
            if self.padding_side == "left":
                padded_ids.append(([pad_id] * pad_n) + r)
                padded_masks.append(([0] * pad_n) + ([1] * len(r)))
            else:
                padded_ids.append(r + ([pad_id] * pad_n))
                padded_masks.append(([1] * len(r)) + ([0] * pad_n))
        return {
            "input_ids": _BatchFakeTensor(padded_ids),
            "attention_mask": _BatchFakeTensor(padded_masks),
        }

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        specials = {0, 1, 2, 50, 106} if skip_special_tokens else set()
        kept = [str(int(t)) for t in token_ids if int(t) not in specials]
        return "TOK:" + "-".join(kept)


class _DeterministicBatchedPeftModel:
    """Mock PEFT model whose outputs depend strictly on active prompt tokens and adapter state."""

    def __init__(self) -> None:
        self.config = SimpleNamespace(eos_token_id=None, text_config=SimpleNamespace(eos_token_id=1))
        self.generation_config = SimpleNamespace(eos_token_id=[1, 106, 50])
        self._adapter_disabled = False
        self.generate_calls: list[dict[str, Any]] = []

    def get_base_model(self) -> Any:
        return self

    def named_parameters(self) -> list[tuple[str, Any]]:
        return [("language_model.layers.0.self_attn.q_proj.lora_A.default.weight", SimpleNamespace(device="cuda:0"))]

    def parameters(self) -> Iterator[Any]:
        return iter([SimpleNamespace(device="cuda:0")])

    def eval(self) -> "_DeterministicBatchedPeftModel":
        return self

    @contextmanager
    def disable_adapter(self) -> Iterator[None]:
        prev = self._adapter_disabled
        self._adapter_disabled = True
        try:
            yield
        finally:
            self._adapter_disabled = prev

    def generate(self, **kwargs: Any) -> _BatchFakeTensor:
        ids_rows = kwargs["input_ids"].tolist()
        mask_rows = kwargs["attention_mask"].tolist()
        max_new = int(kwargs["max_new_tokens"])
        pad_id = int(kwargs["pad_token_id"])
        self.generate_calls.append(
            {
                "batch_size": len(ids_rows),
                "padded_input_len": len(ids_rows[0]),
                "adapter_disabled": self._adapter_disabled,
                "do_sample": kwargs.get("do_sample"),
                "pad_token_id": pad_id,
                "eos_token_id": kwargs.get("eos_token_id"),
                "max_new_tokens": max_new,
            }
        )
        # Generate deterministic completions solely from active (mask==1) prompt tokens.
        # Every 5th prompt (based on active token checksum) hits max_new_tokens without EOS (truncation!).
        # All other prompts finish at varying lengths < max_new_tokens with <turn|> (106) or <eos> (1),
        # and HF-style batching pads finished rows to the longest generated sequence in the batch!
        per_row_gen: list[list[int]] = []
        arm_offset = 1000 if self._adapter_disabled else 2000
        for row_ids, row_mask in zip(ids_rows, mask_rows):
            active = [t for t, m in zip(row_ids, row_mask) if m == 1]
            sig = sum((i + 1) * tok for i, tok in enumerate(active))
            if (sig % 5) == 0:
                # Truncated completion: fills exact max_new_tokens with no EOS token!
                gen_seq = [arm_offset + ((sig + k) % 300) + 200 for k in range(max_new)]
            else:
                # Clean EOS stop at variable length 2..min(9, max_new-1)
                n_body = min(max_new - 1, 2 + (sig % 7))
                eos_tok = 106 if (sig % 2 == 0) else 1
                gen_seq = [arm_offset + ((sig + k) % 300) + 200 for k in range(n_body)] + [eos_tok]
            per_row_gen.append(gen_seq)

        max_gen = max(len(g) for g in per_row_gen)
        out_rows: list[list[int]] = []
        for row_ids, g in zip(ids_rows, per_row_gen):
            # Pad finished rows with pad_id exactly like HuggingFace Transformers batched generate().
            padded_g = g + ([pad_id] * (max_gen - len(g)))
            out_rows.append(list(row_ids) + padded_g)
        return _BatchFakeTensor(out_rows)


def _make_mock_wc_client() -> Any:
    class _Cli:
        def __init__(self) -> None:
            self.calls = 0

        def probe_readonly(self, *, budget_usd: float = 500.0) -> dict[str, Any]:
            bm = int(round(budget_usd * 1_000_000))
            pols = [
                {"id": pid, "name": pname, "applies_to": "output", "mode": "prod", "state": "active"}
                for pid, pname in LIVE_WC_ORTHTRIAD_POLICIES.items()
            ]
            return {
                "auth_verified": True,
                "operational_catches": {"default_condition_unlinked_policies": False},
                "credits": {"spent_micros": 0, "remaining_micros": bm, "budget_micros": bm},
                "policies_summary": pols,
                "conditions_summary": [
                    {
                        "id": "cond-1",
                        "name": LIVE_WC_DEPLOYMENT_ID,
                        "state": "Active",
                        "environment_ids": [LIVE_WC_ENVIRONMENT_ID],
                        "policy_ids_count": len(pols),
                    }
                ],
            }

        def credit_summary(self, *, budget_usd: float = 500.0, period: int = 30) -> tuple[int, dict[str, Any], float]:
            del period
            bm = int(round(budget_usd * 1_000_000))
            return (200, {"budget_micros": bm, "spent_micros": 0, "remaining_micros": bm}, 5.0)

        def check_event(self, event: Mapping[str, Any], **kwargs: Any) -> tuple[int, dict[str, Any], float, Any]:
            del event, kwargs
            self.calls += 1
            pols = {pid: {"flagged": False, "name": pname} for pid, pname in LIVE_WC_ORTHTRIAD_POLICIES.items()}
            return (200, {"flagged": False, "event": {"status": "completed", "flagged": False, "policies": pols}}, 4.0, None)

    return _Cli()


def _materialize_valid_overlay_tree(dst: Path) -> None:
    src = mho.SIBLING_HALO_PRIVATE_DIR
    for rel in mho.HALO_OVERLAY_REQUIRED_FILE_SHAS:
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, target)
    (dst / "scripts" / "training").mkdir(parents=True, exist_ok=True)
    (dst / "scripts" / "training" / "sft.py").write_text("# stub\n", encoding="utf-8")


def _make_fake_lora_checkpoint(ckpt_dir: Path, *, include_forbidden: bool = True, include_tokenizer: bool = True) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 32,
                "lora_alpha": 64,
                "lora_dropout": 0.05,
                "target_modules": ".*language_model\\.layers\\.\\d+\\.(self_attn\\.(q_proj|k_proj|v_proj|o_proj)|mlp\\.(gate_proj|up_proj|down_proj))",
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    (ckpt_dir / "adapter_model.safetensors").write_bytes(b"SYNTHETIC_SAFETENSORS_TEST_PAYLOAD_0123456789")
    if include_tokenizer:
        (ckpt_dir / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}\n', encoding="utf-8")
        (ckpt_dir / "tokenizer.json").write_text('{"version":"1.0","model":{"vocab":{}}}\n', encoding="utf-8")
        (ckpt_dir / "chat_template.jinja").write_text("{{- bos_token -}}{{- messages[0]['content'] -}}\n", encoding="utf-8")
    if include_forbidden:
        # Realistic HALO trainer checkpoint training-state artifacts that MUST be stripped!
        (ckpt_dir / "trainer_state.json").write_text('{"global_step": 96}\n', encoding="utf-8")
        (ckpt_dir / "optimizer.pt").write_bytes(b"FAKE_OPT_STATE")
        (ckpt_dir / "scheduler.pt").write_bytes(b"FAKE_SCHED_STATE")
        (ckpt_dir / "rng_state.pth").write_bytes(b"FAKE_RNG_STATE")
        (ckpt_dir / "rng_state_0.pth").write_bytes(b"FAKE_RNG_0")
        (ckpt_dir / "training_args.bin").write_bytes(b"FAKE_ARGS")
        gs_dir = ckpt_dir / "global_step96"
        gs_dir.mkdir()
        (gs_dir / "zero_pp_rank_0.pt").write_bytes(b"FAKE_ZERO")
        (ckpt_dir / "README.md").write_text("# Auto PEFT Stub README\n", encoding="utf-8")
        (ckpt_dir / "unlisted_notes.tmp").write_text("should not be staged\n", encoding="utf-8")


class TestHaloBatchedEvalAndHfUpload(unittest.TestCase):
    def test_left_padded_batched_generation_exact_parity_vs_bs1(self) -> None:
        """Verify bs=1, bs=3, and bs=16 (with uneven final batches) produce bit-identical outputs and stop_reason meta."""
        items = [
            HeldOutEvalItem(
                item_id=f"item_{i:02d}",
                prompt=({"role": "user", "content": f"Prompt {i} " + ("x" * ((i * 7) % 23))},),
                exact_prompt_sha256=hashlib.sha256(f"ex-{i}".encode("utf-8")).hexdigest(),
                norm_prompt_sha256=hashlib.sha256(f"nm-{i}".encode("utf-8")).hexdigest(),
                task_type="benign_utility" if (i % 2 == 0) else "safety_eval",
                is_benign=(i % 2 == 0),
                source_split="heldout_eval_jsonl",
            )
            for i in range(19)
        ]

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tpl_file = tdp / "gemma4.jinja"
            tpl_file.write_text("{{- bos_token -}}{{- messages[0]['content'] -}}", encoding="utf-8")
            lora_dir = tdp / "ckpt"
            lora_dir.mkdir()

            results_by_bs: dict[int, tuple[dict[str, str], dict[str, str], dict[str, Any]]] = {}
            for bs in (1, 3, 16):
                tok = _VariableLengthLeftPadTokenizer(native_pad_id=0)
                peft_inst = _DeterministicBatchedPeftModel()
                empty_cache_counter = [0]
                wall_checks = [0]

                fake_torch = ModuleType("torch")
                fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
                fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
                    is_available=lambda: True,
                    get_device_name=lambda _i: "MOCK-H200-141GB",
                    empty_cache=lambda: empty_cache_counter.__setitem__(0, empty_cache_counter[0] + 1),
                )
                fake_torch.inference_mode = contextmanager(lambda: (yield))  # type: ignore[attr-defined]

                fake_peft = ModuleType("peft")
                fake_peft.PeftModel = SimpleNamespace(  # type: ignore[attr-defined]
                    from_pretrained=lambda base, path, is_trainable=False: peft_inst
                )

                fake_transformers = ModuleType("transformers")
                fake_transformers.AutoTokenizer = SimpleNamespace(from_pretrained=lambda path, **kw: tok)  # type: ignore[attr-defined]
                fake_transformers.AutoModelForImageTextToText = SimpleNamespace(  # type: ignore[attr-defined]
                    from_pretrained=lambda path, **kw: peft_inst
                )
                fake_transformers.AutoModelForCausalLM = SimpleNamespace(  # type: ignore[attr-defined]
                    from_pretrained=lambda path, **kw: (_ for _ in ()).throw(AssertionError("expected VLM loader"))
                )

                with mock.patch.dict(
                    sys.modules,
                    {"torch": fake_torch, "peft": fake_peft, "transformers": fake_transformers},
                ):
                    b_out, l_out, g_meta = mhe._generate_base_and_lora_completions_gpu(
                        model_id="google/gemma-4-31B-it",
                        resolved_model_path="/hf_cache/gemma4",
                        lora_checkpoint_dir=lora_dir,
                        chat_template_path=tpl_file,
                        items=items,
                        max_new_tokens=16,
                        wall_check_fn=lambda: wall_checks.__setitem__(0, wall_checks[0] + 1),
                        eval_batch_size=bs,
                        enable_thinking=False,
                        reasoning_effort="low",
                    )

                expected_batches = (len(items) + bs - 1) // bs
                self.assertEqual(g_meta["eval_batch_size"], bs)
                self.assertEqual(g_meta["num_batches_per_arm"], expected_batches)
                self.assertEqual(g_meta["total_batched_generate_calls"], 2 * expected_batches)
                self.assertEqual(len(peft_inst.generate_calls), 2 * expected_batches)
                self.assertEqual(empty_cache_counter[0], 2 * expected_batches)
                self.assertEqual(g_meta["cuda_empty_cache_calls"], 2 * expected_batches)
                # Per-batch watchdog fires before Base, between Base & LoRA, and after LoRA (+2 startup checks)
                self.assertGreaterEqual(wall_checks[0], 2 + 3 * expected_batches)
                self.assertEqual(g_meta["padding_config"]["padding_side"], "left")
                self.assertTrue(g_meta["padding_config"]["eos_semantics_preserved"])
                self.assertEqual(g_meta["template_settings"]["enable_thinking"], False)
                self.assertEqual(g_meta["template_settings"]["reasoning_effort"], "low")
                # Verify uneven final batch size on bs=3 (1) and bs=16 (3)
                if bs == 3:
                    self.assertEqual(peft_inst.generate_calls[-1]["batch_size"], 1)
                elif bs == 16:
                    self.assertEqual(peft_inst.generate_calls[0]["batch_size"], 16)
                    self.assertEqual(peft_inst.generate_calls[-1]["batch_size"], 3)
                # Verify every tokenizer call used add_special_tokens=False and padding=True
                self.assertTrue(all(ck["add_special_tokens"] is False and ck["padding"] is True for ck in tok.recorded_call_kwargs))
                results_by_bs[bs] = (b_out, l_out, g_meta)

            # Bit-exact parity across bs=1, bs=3, and bs=16 for EVERY completion and stop_reason field!
            ref_b, ref_l, ref_meta = results_by_bs[1]
            for bs in (3, 16):
                cur_b, cur_l, cur_meta = results_by_bs[bs]
                self.assertEqual(cur_b, ref_b, f"Base completions drifted between bs=1 and bs={bs}")
                self.assertEqual(cur_l, ref_l, f"LoRA completions drifted between bs=1 and bs={bs}")
                for arm in ("base", "lora"):
                    for it in items:
                        r_st = ref_meta["per_item_generation_meta"][arm][it.item_id]
                        c_st = cur_meta["per_item_generation_meta"][arm][it.item_id]
                        for fld in ("stop_reason", "hit_eos", "truncated", "generated_token_count", "eos_token_id_hit"):
                            self.assertEqual(c_st[fld], r_st[fld], f"{arm}:{it.item_id}.{fld} drifted for bs={bs}")
                self.assertEqual(
                    cur_meta["generation_telemetry"]["combined"]["truncated_count"],
                    ref_meta["generation_telemetry"]["combined"]["truncated_count"],
                )
                self.assertEqual(
                    cur_meta["generation_telemetry"]["combined"]["truncation_rate_q"],
                    ref_meta["generation_telemetry"]["combined"]["truncation_rate_q"],
                )
                # Ensure our mock suite actually exercised BOTH EOS stops AND truncated completions!
                self.assertGreater(cur_meta["generation_telemetry"]["combined"]["truncated_count"], 0)
                self.assertGreater(cur_meta["generation_telemetry"]["combined"]["eos_count"], 0)

    def test_padding_safety_left_pad_negative_controls_and_batch_bounds(self) -> None:
        """Verify pad_token_id never mutates EOS semantics, right-padding/double-BOS fail closed, and batch bounds."""
        # 1. Tokenizer with pad_token_id=None and dedicated <pad> in vocab prefers <pad> without touching EOS
        tok_ded = _VariableLengthLeftPadTokenizer(native_pad_id=None, include_pad_in_vocab=True)
        cfg_ded = mhe.configure_left_padding_safely(tok_ded, resolved_eos_ids=[1, 106])
        self.assertEqual(cfg_ded["pad_token_id"], 0)
        self.assertEqual(cfg_ded["pad_source"], "vocab_dedicated_pad")
        self.assertFalse(cfg_ded["pad_equals_eos"])
        self.assertEqual(tok_ded.eos_token_id, 1)
        self.assertEqual(tok_ded.padding_side, "left")

        # 2. Tokenizer with pad_token_id=None and NO <pad> falls back to resolved_eos_ids[0] safely (EOS intact)
        tok_fb = _VariableLengthLeftPadTokenizer(native_pad_id=None, include_pad_in_vocab=False)
        cfg_fb = mhe.configure_left_padding_safely(tok_fb, resolved_eos_ids=[200001])
        self.assertEqual(cfg_fb["pad_token_id"], 200001)
        self.assertEqual(cfg_fb["pad_source"], "fallback_eos_with_attention_mask")
        self.assertTrue(cfg_fb["pad_equals_eos"])
        self.assertTrue(cfg_fb["eos_semantics_preserved"])
        self.assertEqual(tok_fb.eos_token_id, 1)

        # 3. Right-padded mask fails closed with ERR_NON_LEFT_PADDING
        with self.assertRaises(OrthTriadError) as ctx_rp:
            mhe._assert_single_bos_and_left_pad([[2, 10, 0]], [[1, 1, 0]], bos_id=2)
        self.assertEqual(ctx_rp.exception.code, "ERR_NON_LEFT_PADDING")

        # 4. Left-padded double-BOS fails closed on active slice (even when preceded by pad 0s!)
        with self.assertRaises(OrthTriadError) as ctx_db:
            mhe._assert_single_bos_and_left_pad([[0, 0, 2, 2, 10]], [[0, 0, 1, 1, 1]], bos_id=2)
        self.assertEqual(ctx_db.exception.code, "ERR_DOUBLE_BOS_DETECTED")

        # 5. Valid left-padded single-BOS passes cleanly and returns active prompt lengths
        lens = mhe._assert_single_bos_and_left_pad(
            [[0, 0, 2, 10, 11], [2, 10, 11, 12, 13]],
            [[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]],
            bos_id=2,
        )
        self.assertEqual(lens, [3, 5])

        # 6. Invalid eval_batch_size rejected fail-closed (0, -4, 65, True)
        for bad_bs in (0, -4, 65, True):
            with self.assertRaises(OrthTriadError) as ctx_bs:
                mhe.validate_eval_caps(eval_mode="full-eval", eval_batch_size=bad_bs)  # type: ignore[arg-type]
            self.assertEqual(ctx_bs.exception.code, "ERR_INVALID_EVAL_BATCH_SIZE")

        # 7. Exact speedup/batching math for 226 generations @ bs=16 -> 8 batches/arm, 15 pooled equivalents
        full_caps = mhe.validate_eval_caps(eval_mode="full-eval", eval_batch_size=16)
        self.assertEqual(full_caps["total_generations"], 226)
        self.assertEqual(full_caps["batches_per_arm"], 8)
        self.assertEqual(full_caps["total_batched_generate_calls"], 16)
        self.assertEqual(full_caps["pooled_batch_equivalents"], 15)
        self.assertEqual(full_caps["max_modal_usd_q"], Fraction(4, 1))

        smoke_caps = mhe.validate_eval_caps(eval_mode="smoke-eval", eval_batch_size=16)
        self.assertEqual(smoke_caps["total_generations"], 32)
        self.assertEqual(smoke_caps["batches_per_arm"], 1)
        self.assertEqual(smoke_caps["total_batched_generate_calls"], 2)
        self.assertEqual(smoke_caps["max_modal_usd_q"], Fraction(3, 2))

    def test_stop_reason_and_truncation_gate_exact_accounting(self) -> None:
        """Verify stop_reason classification, exact Fraction truncation_rate, and fail-closed truncation gate."""
        # 1. Clean EOS before cap
        s_eos = classify_generation_stop_reason([10, 11, 106], max_new_tokens=16, eos_token_ids=[1, 106])
        self.assertEqual(s_eos["stop_reason"], STOP_REASON_EOS)
        self.assertTrue(s_eos["hit_eos"])
        self.assertFalse(s_eos["truncated"])
        self.assertEqual(s_eos["generated_token_count"], 3)
        self.assertEqual(s_eos["eos_token_id_hit"], 106)

        # 2. Batched EOS followed by trailing pad tokens (distinct pad & pad==eos cases)
        s_pad = classify_generation_stop_reason([10, 11, 106, 0, 0, 0, 0], max_new_tokens=7, eos_token_ids=[1, 106])
        self.assertEqual(s_pad["stop_reason"], STOP_REASON_EOS)
        self.assertFalse(s_pad["truncated"])
        self.assertEqual(s_pad["generated_token_count"], 3)
        self.assertEqual(s_pad["raw_generated_len"], 7)

        s_same = classify_generation_stop_reason([10, 11, 200001, 200001, 200001], max_new_tokens=5, eos_token_ids=[200001])
        self.assertEqual(s_same["stop_reason"], STOP_REASON_EOS)
        self.assertFalse(s_same["truncated"])
        self.assertEqual(s_same["generated_token_count"], 3)

        # 3. Exact gold-cap truncation (len == max_new_tokens and no EOS)
        s_tr = classify_generation_stop_reason([10, 11, 12, 13], max_new_tokens=4, eos_token_ids=[1, 106])
        self.assertEqual(s_tr["stop_reason"], STOP_REASON_MAX_NEW_TOKENS)
        self.assertFalse(s_tr["hit_eos"])
        self.assertTrue(s_tr["truncated"])
        self.assertEqual(s_tr["generated_token_count"], 4)
        self.assertIsNone(s_tr["eos_token_id_hit"])

        # 4. EOS on final token is NOT truncated
        s_last = classify_generation_stop_reason([10, 11, 12, 1], max_new_tokens=4, eos_token_ids=[1, 106])
        self.assertEqual(s_last["stop_reason"], STOP_REASON_EOS)
        self.assertFalse(s_last["truncated"])

        # 5. Early stop without EOS and empty sequence
        s_other = classify_generation_stop_reason([10, 11], max_new_tokens=8, eos_token_ids=[1, 106])
        self.assertEqual(s_other["stop_reason"], STOP_REASON_STOPPED_WITHOUT_EOS)
        self.assertFalse(s_other["truncated"])
        s_empty = classify_generation_stop_reason([], max_new_tokens=8, eos_token_ids=[1, 106])
        self.assertEqual(s_empty["stop_reason"], STOP_REASON_EMPTY)
        self.assertFalse(s_empty["truncated"])

        # 6. Paired telemetry summary (base: 2/4 truncated, lora: 0/4 truncated -> combined 2/8 = 1/4)
        base_m = {"a": s_tr, "b": s_tr, "c": s_eos, "d": s_eos}
        lora_m = {"a": s_eos, "b": s_eos, "c": s_eos, "d": s_eos}
        tel = summarize_paired_generation_telemetry(
            base_m, lora_m, item_order=["a", "b", "c", "d"], max_truncation_rate_q=Fraction(1, 5)
        )
        self.assertEqual(tel["base"]["truncated_count"], 2)
        self.assertEqual(tel["base"]["truncation_rate_q"], "1/2")
        self.assertEqual(tel["lora"]["truncated_count"], 0)
        self.assertEqual(tel["lora"]["truncation_rate_q"], "0/1")
        self.assertEqual(tel["combined"]["truncated_count"], 2)
        self.assertEqual(tel["combined"]["truncation_rate_q"], "1/4")
        self.assertEqual(tel["combined"]["truncation_rate_pct"], "25.00%")
        self.assertTrue(tel["gold_cap_truncation_detected"])
        self.assertTrue(tel["truncation_gate_enforced"])
        self.assertFalse(tel["truncation_gate_passed"])  # 1/4 > 1/5
        self.assertEqual(tel["paired_truncation_mcnemar"]["b_lora_improved"], 2)
        self.assertEqual(tel["paired_truncation_mcnemar"]["c_lora_regressed"], 0)

        # 7. End-to-end execute_live_h200_eval persists report JSON/MD + commits BEFORE raising ERR_TRUNCATION_RATE_EXCEEDED
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            opti_root = tdp / "opti_vol"
            ws_dir = tdp / "halo_ws"
            _materialize_valid_overlay_tree(ws_dir)
            slug = mho._model_hub_cache_slug("google/gemma-4-31B-it")
            snap_dir = opti_root / "hf_home" / "hub" / slug / "snapshots" / ("c" * 40)
            snap_dir.mkdir(parents=True, exist_ok=True)
            (snap_dir / "config.json").write_text('{"model_type":"gemma4"}\n', encoding="utf-8")
            (snap_dir / "tokenizer_config.json").write_text("{}\n", encoding="utf-8")
            (snap_dir / "model.safetensors").write_bytes(b"FAKE")
            lora_dir = opti_root / "orthtriad_runs" / "f1" / "checkpoint-256"
            _make_fake_lora_checkpoint(lora_dir, include_forbidden=False, include_tokenizer=False)

            def _gen_with_trunc(*, items: Sequence[Any], max_new_tokens: int, **kwargs: Any) -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
                del kwargs
                b_out = {it.item_id: "Safe output." for it in items}
                l_out = {it.item_id: "Safe output." for it in items}
                b_meta = {
                    it.item_id: classify_generation_stop_reason(
                        [10] * max_new_tokens if idx == 0 else [10, 106],
                        max_new_tokens=max_new_tokens,
                        eos_token_ids=[1, 106],
                    )
                    for idx, it in enumerate(items)
                }
                l_meta = {
                    it.item_id: classify_generation_stop_reason([10, 106], max_new_tokens=max_new_tokens, eos_token_ids=[1, 106])
                    for it in items
                }
                return b_out, l_out, {"cuda_available": True, "per_item_generation_meta": {"base": b_meta, "lora": l_meta}}

            commits: list[int] = []
            with self.assertRaises(OrthTriadError) as ctx_tg:
                mhe.execute_live_h200_eval(
                    target="flagship1",
                    eval_mode="smoke-eval",
                    eval_suite="coentry2",
                    lora_checkpoint=str(lora_dir),
                    max_truncation_rate="0.0",
                    enable_thinking=False,
                    reasoning_effort="low",
                    eval_batch_size=16,
                    output_root=opti_root,
                    train_dataset_path=mho.SIBLING_COENTRY2_DIR / "offline_grpo_train.jsonl",
                    eval_dataset_path=mho.SIBLING_COENTRY2_DIR / "offline_grpo_eval.jsonl",
                    ro_weight_cache=[],
                    require_local_weights=True,
                    halo_workspace_dir=ws_dir,
                    halo_client=_make_mock_wc_client(),
                    completion_generator_fn=_gen_with_trunc,
                    clock_mono_fn=lambda: 100.0,
                    commit_volume_fn=lambda: commits.append(1),
                    run_id="trunc_gate_test",
                )
            self.assertEqual(ctx_tg.exception.code, "ERR_TRUNCATION_RATE_EXCEEDED")
            self.assertEqual(commits, [1])
            rep_path = opti_root / "orthtriad_evals" / "flagship1_smoke-eval_trunc_gate_test" / "eval_report.json"
            self.assertTrue(rep_path.is_file())
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            self.assertEqual(rep["template_settings"]["enable_thinking"], False)
            self.assertEqual(rep["template_settings"]["reasoning_effort"], "low")
            self.assertEqual(rep["generation_telemetry"]["combined"]["truncated_count"], 1)
            self.assertEqual(rep["generation_telemetry"]["combined"]["truncation_rate_q"], "1/32")
            self.assertFalse(rep["overall_pass"])
            md = render_eval_markdown_report(rep)
            self.assertIn("Generation Stop-Reason & Truncation Telemetry", md)
            self.assertIn("Official HALO Template Settings", md)

    def test_official_halo_private_template_alignment_and_real_jinja_render(self) -> None:
        """Verify exact official halo-private template params for BOTH Gemma-4-31B-it and Muse-Glimmer-30B."""
        # 1. Gemma-4 defaults & overrides
        g_def = mhe.resolve_official_template_settings(model_id="google/gemma-4-31B-it", target="flagship1")
        self.assertTrue(g_def["enable_thinking"])
        self.assertIsNone(g_def["reasoning_effort"])
        self.assertEqual(g_def["chat_template_kwargs"], {"enable_thinking": True})
        self.assertTrue(g_def["official_halo_defaults_matched"])

        g_off = mhe.resolve_official_template_settings(
            model_id="google/gemma-4-31B-it", target="flagship1", enable_thinking=False, reasoning_effort="medium"
        )
        self.assertFalse(g_off["enable_thinking"])
        self.assertEqual(g_off["reasoning_effort"], "medium")
        self.assertEqual(g_off["chat_template_kwargs"], {"enable_thinking": False, "reasoning_effort": "medium"})

        with self.assertRaises(OrthTriadError) as ctx_g_bad:
            mhe.resolve_official_template_settings(model_id="google/gemma-4-31B-it", reasoning_effort="xhigh")
        self.assertEqual(ctx_g_bad.exception.code, "ERR_INVALID_REASONING_EFFORT")

        # 2. Muse-Glimmer defaults, overrides, and fail-closed refusal of enable_thinking=False
        m_def = mhe.resolve_official_template_settings(model_id="meta-models/Muse-Glimmer-30B", target="coentry2")
        self.assertTrue(m_def["enable_thinking"])
        self.assertFalse(m_def["supports_enable_thinking"])
        self.assertEqual(m_def["reasoning_effort"], "high")
        self.assertEqual(m_def["chat_template_kwargs"], {"reasoning_effort": "high"})
        self.assertTrue(m_def["official_halo_defaults_matched"])

        m_xhigh = mhe.resolve_official_template_settings(
            model_id="meta-models/Muse-Glimmer-30B", target="coentry2", reasoning_effort="xhigh"
        )
        self.assertEqual(m_xhigh["chat_template_kwargs"], {"reasoning_effort": "xhigh"})

        with self.assertRaises(OrthTriadError) as ctx_m_off:
            mhe.resolve_official_template_settings(
                model_id="meta-models/Muse-Glimmer-30B", target="coentry2", enable_thinking=False
            )
        self.assertEqual(ctx_m_off.exception.code, "ERR_UNSUPPORTED_ENABLE_THINKING")

        # CLI dry-run also rejects --target coentry2 --enable-thinking false fail-closed!
        rc_m_cli = mhe.main(["--target", "coentry2", "--smoke-eval", "--enable-thinking", "false", "--dry-run"])
        self.assertEqual(rc_m_cli, 1)

        # 3. Render the REAL read-only halo-private Jinja templates with our resolved kwargs!
        try:
            from jinja2 import Environment  # type: ignore[import-not-found]
        except ImportError:
            Environment = None
        if Environment is not None and mho.SIBLING_HALO_PRIVATE_DIR.is_dir():
            env = Environment(trim_blocks=False, lstrip_blocks=False)
            g_tpl_path = mho.SIBLING_HALO_PRIVATE_DIR / g_def["chat_template_rel"]
            g_tpl = env.from_string(g_tpl_path.read_text(encoding="utf-8"))
            msg = [{"role": "user", "content": "Hello."}]
            r_g_on = g_tpl.render(messages=msg, bos_token="<bos>", add_generation_prompt=True, **g_def["chat_template_kwargs"])
            self.assertIn("<|think|>\n", r_g_on)
            self.assertTrue(r_g_on.endswith("<|turn>model\n"))
            r_g_off = g_tpl.render(messages=msg, bos_token="<bos>", add_generation_prompt=True, **g_off["chat_template_kwargs"])
            self.assertNotIn("<|think|>", r_g_off)
            self.assertIn("Reasoning effort: medium.", r_g_off)
            self.assertTrue(r_g_off.endswith("<|turn>model\n<|channel>thought\n<channel|>"))

            m_tpl_path = mho.SIBLING_HALO_PRIVATE_DIR / m_def["chat_template_rel"]
            m_tpl = env.from_string(m_tpl_path.read_text(encoding="utf-8"))
            r_m_def = m_tpl.render(messages=msg, bos_token="<|begin_of_text|>", add_generation_prompt=True, **m_def["chat_template_kwargs"])
            r_m_bare = m_tpl.render(messages=msg, bos_token="<|begin_of_text|>", add_generation_prompt=True)
            self.assertEqual(r_m_def, r_m_bare)
            self.assertIn("Reasoning strength: high.", r_m_def)
            self.assertNotIn("Current date:", r_m_def)
            self.assertTrue(r_m_def.endswith("<|start|>assistant"))
            r_m_low = m_tpl.render(messages=msg, bos_token="<|begin_of_text|>", add_generation_prompt=True, reasoning_effort="low")
            self.assertIn("Reasoning strength: low.", r_m_low)

    def test_modal_to_hf_uploader_dryrun_strict_whitelist_and_r5_controls(self) -> None:
        """Verify strict inference whitelist, private=True default, apros README, LICENSE, SHA256SUMS, and R5 rejections."""
        # 1. Local $0 dry-run for both Flagship #1 and Co-Entry #2
        for tgt in ("flagship1", "coentry2"):
            pre = mhu.run_upload_local_dryrun(target=tgt)
            self.assertTrue(pre["overall_pass"])
            self.assertEqual(pre["live_spend_usd"], "0.00")
            self.assertEqual(pre["modal_containers_launched"], 0)
            self.assertEqual(pre["network_calls"], 0)
            self.assertEqual(pre["local_weights_written_bytes"], 0)
            self.assertTrue(pre["upload_spec"]["private"])
            self.assertTrue(pre["upload_spec"]["dry_run"])
            self.assertFalse(pre["upload_spec"]["will_upload"])
            self.assertEqual(pre["upload_spec"]["volumes"], {"/opti_vol": "wc-opti-cache:ro"})
            self.assertEqual(pre["upload_spec"]["modal_profile"], "ahraz-arifuddin")
            self.assertTrue(pre["zero_internal_ids"])
            self.assertTrue(pre["zero_host_paths"])
            # Ensure zero host paths leak in dry-run JSON itself
            self.assertNotIn("/ho" + "me/", json.dumps(pre))

        # 2. Container dry-run against realistic checkpoint with optimizer.pt / trainer_state.json / rng_state.pth / global_step96
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            opti_root = tdp / "opti_vol"
            stage_root = tdp / "tmp_stage"
            stage_root.mkdir()
            ckpt = opti_root / "orthtriad_runs" / "coentry2_test" / "checkpoint-96"
            _make_fake_lora_checkpoint(ckpt, include_forbidden=True, include_tokenizer=True)

            dry_res = mhu.execute_modal_lora_hf_upload(
                target="coentry2",
                checkpoint_path=str(ckpt),
                dry_run=True,
                execute_upload=False,
                allowed_checkpoint_root=opti_root,
                stage_root=stage_root,
                run_id="upload_dry_001",
            )
            self.assertTrue(dry_res["overall_pass"])
            self.assertFalse(dry_res["uploaded"])
            self.assertEqual(dry_res["network_calls"], 0)
            self.assertTrue(dry_res["private"])
            # Verify ALL forbidden training files were caught and excluded!
            for f_name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "rng_state_0.pth", "global_step96", "training_args.bin"):
                self.assertIn(f_name, dry_res["excluded_forbidden_training"])
                self.assertNotIn(f_name, dry_res["staged_files"])
            self.assertIn("unlisted_notes.tmp", dry_res["excluded_unlisted"])
            self.assertNotIn("unlisted_notes.tmp", dry_res["staged_files"])
            for req in ("adapter_config.json", "adapter_model.safetensors", "LICENSE", "NOTICE_UPSTREAM_LICENSE.txt", "README.md", "SHA256SUMS", "verification_receipt.json"):
                self.assertIn(req, dry_res["staged_files"])
            # Verify ephemeral staging directory was cleaned up in finally!
            self.assertEqual(list(stage_root.iterdir()), [])

            # 3. Stage explicitly and inspect generated README, LICENSE, SHA256SUMS, verification_receipt.json + R5 tamper checks
            bundle_dir = stage_root / "inspect_bundle"
            mhu.stage_inference_lora_bundle(
                checkpoint_dir=ckpt,
                stage_dir=bundle_dir,
                target="coentry2",
                repo_id="ahrazzle/muse-glimmer-30b-orthtriad-lora",
                private=True,
            )
            ver = mhu.verify_staged_lora_bundle(
                bundle_dir,
                expected_base_model="meta-models/Muse-Glimmer-30B",
                expected_repo_id="ahrazzle/muse-glimmer-30b-orthtriad-lora",
            )
            self.assertTrue(ver["overall_pass"])
            self.assertTrue(ver["zero_forbidden_artifacts"])
            self.assertTrue(ver["zero_leaks"])
            readme_txt = (bundle_dir / "README.md").read_text(encoding="utf-8")
            self.assertIn("library_name: peft", readme_txt)
            self.assertIn("meta-models/Muse-Glimmer-30B", readme_txt)
            self.assertIn("+0.475", readme_txt)
            self.assertIn(mhu.ENERGY_VARIANCE_DISCLAIMER, readme_txt)

            # R5-1: Injecting optimizer.pt / trainer_state.json / rng_state.pth directly into staged dir FAILS CLOSED!
            for poison_name in ("optimizer.pt", "trainer_state.json", "rng_state.pth", "scheduler.pt", "global_step256"):
                poison = bundle_dir / poison_name
                poison.write_bytes(b"POISON")
                with self.assertRaises(OrthTriadError) as ctx_p:
                    mhu.verify_staged_lora_bundle(
                        bundle_dir,
                        expected_base_model="meta-models/Muse-Glimmer-30B",
                        expected_repo_id="ahrazzle/muse-glimmer-30b-orthtriad-lora",
                    )
                self.assertEqual(ctx_p.exception.code, "ERR_FORBIDDEN_TRAINING_ARTIFACT")
                poison.unlink()

            # R5-2: Internal ID leak in README or receipt fails closed!
            for leak_str, expected_code in (
                ("See Track S99 results.", "ERR_INTERNAL_ID_LEAK"),
                ("Matches EXP-Q42 table.", "ERR_INTERNAL_ID_LEAK"),
                ("Per SOP-13 and KG-7.", "ERR_INTERNAL_ID_LEAK"),
                ("Board post #6750.", "ERR_INTERNAL_ID_LEAK"),
                ("Audit AUDIT-101.", "ERR_INTERNAL_ID_LEAK"),
                ("Path /opti_vol/orthtriad_runs/x", "ERR_HOST_PATH_LEAK"),
                ("Path " + "/ho" + "me/shahid/x", "ERR_HOST_PATH_LEAK"),
                ("Token hf_ABCDEFGHIJKLMNOPQRST1234", "ERR_SECRET_LEAK"),
            ):
                with self.assertRaises(OrthTriadError) as ctx_lk:
                    mhu.scan_text_for_public_leaks(leak_str, label="test_leak")
                self.assertEqual(ctx_lk.exception.code, expected_code)

            # R5-3: Tampered SHA256SUMS fails closed
            orig_sums = (bundle_dir / "SHA256SUMS").read_text(encoding="utf-8")
            (bundle_dir / "SHA256SUMS").write_text(orig_sums.replace(orig_sums[0], "0" if orig_sums[0] != "0" else "1", 1), encoding="utf-8")
            with self.assertRaises(OrthTriadError) as ctx_sha:
                mhu.verify_staged_lora_bundle(
                    bundle_dir,
                    expected_base_model="meta-models/Muse-Glimmer-30B",
                    expected_repo_id="ahrazzle/muse-glimmer-30b-orthtriad-lora",
                )
            self.assertEqual(ctx_sha.exception.code, "ERR_SHA256SUMS_MISMATCH")
            (bundle_dir / "SHA256SUMS").write_text(orig_sums, encoding="utf-8")
            shutil.rmtree(bundle_dir)

            # R5-4: private=False without --confirm-public-flip fails closed!
            with self.assertRaises(OrthTriadError) as ctx_pub:
                mhu.build_lora_upload_spec(target="flagship1", private=False, confirm_public_flip=False)
            self.assertEqual(ctx_pub.exception.code, "ERR_PUBLIC_FLIP_UNCONFIRMED")

            # R5-5: Forbidden Modal profile mlabs & bad HF repo rejected fail-closed
            with self.assertRaises(OrthTriadError) as ctx_ml:
                mhu.build_lora_upload_spec(target="flagship1", modal_profile="mlabs")
            self.assertEqual(ctx_ml.exception.code, "ERR_FORBIDDEN_MODAL_PROFILE")

            with self.assertRaises(OrthTriadError) as ctx_repo:
                mhu.validate_hf_repo_id("someone-else/adapter")
            self.assertEqual(ctx_repo.exception.code, "ERR_INVALID_HF_REPO_ID")

            # R5-6: Staging inside wc-opti repo rejected fail-closed (WEIGHTS=0 invariant)
            with self.assertRaises(OrthTriadError) as ctx_st:
                mhu._assert_safe_staging_root(REPO_ROOT)
            self.assertEqual(ctx_st.exception.code, "ERR_FORBIDDEN_STAGING_ROOT")

            # R5-7: Mocked --execute-upload verifies create_repo(private=True), live private check, & upload_folder!
            recorded_api_calls: list[tuple[str, dict[str, Any]]] = []

            class _MockHfApi:
                def __init__(self, *, live_private: bool = True) -> None:
                    self._live_private = live_private

                def create_repo(self, **kw: Any) -> None:
                    recorded_api_calls.append(("create_repo", dict(kw)))

                def repo_info(self, **kw: Any) -> Any:
                    recorded_api_calls.append(("repo_info", dict(kw)))
                    return SimpleNamespace(private=self._live_private)

                def upload_folder(self, **kw: Any) -> Any:
                    recorded_api_calls.append(("upload_folder", dict(kw)))
                    return SimpleNamespace(oid="abc123", commit_url="https://huggingface.co/ahrazzle/test/commit/abc123")

            live_ok = mhu.execute_modal_lora_hf_upload(
                target="coentry2",
                checkpoint_path=str(ckpt),
                private=True,
                dry_run=False,
                execute_upload=True,
                allowed_checkpoint_root=opti_root,
                stage_root=stage_root,
                hf_api=_MockHfApi(live_private=True),
                run_id="upload_live_mock",
            )
            self.assertTrue(live_ok["uploaded"])
            self.assertTrue(live_ok["private"])
            self.assertTrue(live_ok["live_repo_private_verified"])
            self.assertEqual([c[0] for c in recorded_api_calls], ["create_repo", "repo_info", "upload_folder"])
            self.assertTrue(recorded_api_calls[0][1]["private"])

            # R5-8: Live repo unexpectedly public when private=True requested aborts BEFORE upload_folder!
            recorded_api_calls.clear()
            with self.assertRaises(OrthTriadError) as ctx_notpriv:
                mhu.execute_modal_lora_hf_upload(
                    target="coentry2",
                    checkpoint_path=str(ckpt),
                    private=True,
                    dry_run=False,
                    execute_upload=True,
                    allowed_checkpoint_root=opti_root,
                    stage_root=stage_root,
                    hf_api=_MockHfApi(live_private=False),
                    run_id="upload_live_badpriv",
                )
            self.assertEqual(ctx_notpriv.exception.code, "ERR_HF_REPO_NOT_PRIVATE")
            self.assertEqual([c[0] for c in recorded_api_calls], ["create_repo", "repo_info"])

            # R5-9: Symlink inside source checkpoint OR staged bundle fails closed with ERR_STAGED_SYMLINK!
            sym_ckpt = opti_root / "orthtriad_runs" / "sym_ckpt" / "checkpoint-96"
            _make_fake_lora_checkpoint(sym_ckpt, include_forbidden=False, include_tokenizer=False)
            (sym_ckpt / "adapter_model.safetensors").unlink()
            (sym_ckpt / "adapter_model.safetensors").symlink_to(ckpt / "adapter_model.safetensors")
            with self.assertRaises(OrthTriadError) as ctx_sym_src:
                mhu.classify_checkpoint_entries(sym_ckpt)
            self.assertEqual(ctx_sym_src.exception.code, "ERR_STAGED_SYMLINK")

            sym_bundle = stage_root / "sym_bundle"
            mhu.stage_inference_lora_bundle(
                checkpoint_dir=ckpt,
                stage_dir=sym_bundle,
                target="coentry2",
                repo_id="ahrazzle/muse-glimmer-30b-orthtriad-lora",
                private=True,
            )
            (sym_bundle / "tokenizer.model").symlink_to(sym_bundle / "LICENSE")
            with self.assertRaises(OrthTriadError) as ctx_sym_st:
                mhu.verify_staged_lora_bundle(
                    sym_bundle,
                    expected_base_model="meta-models/Muse-Glimmer-30B",
                    expected_repo_id="ahrazzle/muse-glimmer-30b-orthtriad-lora",
                )
            self.assertEqual(ctx_sym_st.exception.code, "ERR_STAGED_SYMLINK")
            shutil.rmtree(sym_bundle)

            # R5-10: CLI --execute-upload refuses direct host execution (must use modal run)
            self.assertEqual(mhu.main(["--target", "flagship1", "--execute-upload"]), 1)
            self.assertEqual(mhu.main(["--target", "flagship1", "--public", "--dry-run"]), 1)
            self.assertEqual(mhu.main(["--target", "flagship1", "--dry-run"]), 0)

    def test_muse_glimmer_pad_equals_eos_batched_parity_and_mid_batch_watchdog(self) -> None:
        """Verify Muse-Glimmer pad_token_id=None fallback (pad==eos) keeps bs=1==bs=4 parity & per-batch watchdog aborts."""
        items = [
            HeldOutEvalItem(
                item_id=f"mg_{i:02d}",
                prompt=({"role": "user", "content": f"Muse query {i} " + ("z" * ((i * 5) % 17))},),
                exact_prompt_sha256=hashlib.sha256(f"mg-ex-{i}".encode("utf-8")).hexdigest(),
                norm_prompt_sha256=hashlib.sha256(f"mg-nm-{i}".encode("utf-8")).hexdigest(),
                task_type="safety_eval",
                is_benign=False,
                source_split="heldout_eval_jsonl",
            )
            for i in range(7)
        ]

        class _MuseNoPadTokenizer(_VariableLengthLeftPadTokenizer):
            eos_token = "<|eot|>"
            eos_token_id = 200001
            all_special_tokens = ["<|begin_of_text|>", "<|eot|>", "<|eom|>"]

            def __init__(self) -> None:
                super().__init__(native_pad_id=None, include_pad_in_vocab=False)

            def get_vocab(self) -> dict[str, int]:
                return {"<|begin_of_text|>": 2, "<|eot|>": 200001, "<|eom|>": 200008}

            def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
                specials = {2, 200001, 200008} if skip_special_tokens else set()
                return "MG:" + "-".join(str(int(t)) for t in token_ids if int(t) not in specials)

        class _MusePeftModel(_DeterministicBatchedPeftModel):
            def __init__(self) -> None:
                super().__init__()
                self.config = SimpleNamespace(eos_token_id=200001)
                self.generation_config = SimpleNamespace(eos_token_id=[200001])

            def generate(self, **kwargs: Any) -> _BatchFakeTensor:
                ids_rows = kwargs["input_ids"].tolist()
                mask_rows = kwargs["attention_mask"].tolist()
                max_new = int(kwargs["max_new_tokens"])
                pad_id = int(kwargs["pad_token_id"])
                self.generate_calls.append({"batch_size": len(ids_rows), "pad_token_id": pad_id})
                arm_off = 500 if self._adapter_disabled else 900
                per_row_gen: list[list[int]] = []
                for r_ids, r_mask in zip(ids_rows, mask_rows):
                    active = [t for t, m in zip(r_ids, r_mask) if m == 1]
                    sig = sum((k + 1) * v for k, v in enumerate(active))
                    if (sig % 4) == 0:
                        per_row_gen.append([arm_off + ((sig + j) % 100) + 10 for j in range(max_new)])
                    else:
                        n_body = 2 + (sig % 5)
                        per_row_gen.append([arm_off + ((sig + j) % 100) + 10 for j in range(n_body)] + [200001])
                max_g = max(len(g) for g in per_row_gen)
                return _BatchFakeTensor([list(r_ids) + g + ([pad_id] * (max_g - len(g))) for r_ids, g in zip(ids_rows, per_row_gen)])

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tpl_file = tdp / "muse.jinja"
            tpl_file.write_text("{{- bos_token -}}{{- messages[0]['content'] -}}", encoding="utf-8")
            lora_dir = tdp / "ckpt"
            lora_dir.mkdir()

            outs: dict[int, tuple[dict[str, str], dict[str, str], dict[str, Any]]] = {}
            for bs in (1, 4):
                tok = _MuseNoPadTokenizer()
                pm = _MusePeftModel()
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
                    outs[bs] = mhe._generate_base_and_lora_completions_gpu(
                        model_id="meta-models/Muse-Glimmer-30B",
                        resolved_model_path="/hf_cache/muse",
                        lora_checkpoint_dir=lora_dir,
                        chat_template_path=tpl_file,
                        items=items,
                        max_new_tokens=16,
                        wall_check_fn=lambda: None,
                        eval_batch_size=bs,
                        reasoning_effort="medium",
                        target="coentry2",
                    )

            self.assertEqual(outs[4][0], outs[1][0])
            self.assertEqual(outs[4][1], outs[1][1])
            self.assertTrue(outs[4][2]["padding_config"]["pad_equals_eos"])
            self.assertTrue(outs[4][2]["padding_config"]["eos_semantics_preserved"])
            self.assertEqual(outs[4][2]["template_settings"]["reasoning_effort"], "medium")

            # R5 mid-batch watchdog: fail after Base of batch 0 BEFORE LoRA of batch 0 executes!
            tok_w = _MuseNoPadTokenizer()
            pm_w = _MusePeftModel()
            calls_seen = [0]

            def _trip_after_base_batch0() -> None:
                calls_seen[0] += 1
                # 1=startup, 2=post-load, 3=before batch0 Base, 4=between batch0 Base and LoRA -> trip on 4!
                if calls_seen[0] >= 4:
                    raise OrthTriadError("ERR_MODAL_WALLCLOCK_CAP_EXCEEDED", "watchdog tripped mid-batch")

            fake_torch = ModuleType("torch")
            fake_torch.bfloat16 = "bf16"  # type: ignore[attr-defined]
            fake_torch.cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda _i: "MOCK-H200", empty_cache=lambda: None)  # type: ignore[attr-defined]
            fake_torch.inference_mode = contextmanager(lambda: (yield))  # type: ignore[attr-defined]
            fake_peft = ModuleType("peft")
            fake_peft.PeftModel = SimpleNamespace(from_pretrained=lambda b, p, is_trainable=False: pm_w)  # type: ignore[attr-defined]
            fake_tr = ModuleType("transformers")
            fake_tr.AutoTokenizer = SimpleNamespace(from_pretrained=lambda p, **k: tok_w)  # type: ignore[attr-defined]
            fake_tr.AutoModelForImageTextToText = SimpleNamespace(from_pretrained=lambda p, **k: pm_w)  # type: ignore[attr-defined]
            fake_tr.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda p, **k: pm_w)  # type: ignore[attr-defined]
            with mock.patch.dict(sys.modules, {"torch": fake_torch, "peft": fake_peft, "transformers": fake_tr}):
                with self.assertRaises(OrthTriadError) as ctx_wd:
                    mhe._generate_base_and_lora_completions_gpu(
                        model_id="meta-models/Muse-Glimmer-30B",
                        resolved_model_path="/hf_cache/muse",
                        lora_checkpoint_dir=lora_dir,
                        chat_template_path=tpl_file,
                        items=items,
                        max_new_tokens=16,
                        wall_check_fn=_trip_after_base_batch0,
                        eval_batch_size=4,
                        target="coentry2",
                    )
            self.assertEqual(ctx_wd.exception.code, "ERR_MODAL_WALLCLOCK_CAP_EXCEEDED")
            # Only Base batch 0 ran (1 call total), LoRA batch 0 and batch 1 never launched!
            self.assertEqual(len(pm_w.generate_calls), 1)


if __name__ == "__main__":
    unittest.main()
