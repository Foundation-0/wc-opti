# SPDX-License-Identifier: Apache-2.0
"""Round-03 local CPU unit tests: K128 subnormals, EP=1 NVFP4 hook, and P1 batched tokenize."""
from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import torch

from wc_opti.frozen_bank_k128 import dequantize_bank_k128, dequantize_bank_tiled_cpu
from wc_opti.round3_hooks import (
    _p1_text_batch,
    maybe_patch_dequant_k128_standalone,
    maybe_patch_ep1_frozen_nvfp4,
    maybe_patch_p1_tokenization,
)


class _FakeFastBackend:
    def encode_batch(self, texts: list[str], add_special_tokens: bool = False) -> list[Any]:
        out = []
        for t in texts:
            ids = [10 + (ord(w[0]) % 97) for w in t.split()]
            out.append(types.SimpleNamespace(ids=ids))
        return out


class _FakeTok:
    eos_token_id = 200006

    def __init__(self) -> None:
        self._tokenizer = _FakeFastBackend()


class TestOptiRound3Hooks(unittest.TestCase):
    """Fail-closed local CPU tests for Round-03 hooks and K=1152 subnormal parity."""

    def test_01_loc_budget_strict_under_150(self) -> None:
        non_hook_engines = frozenset({"eval_orthtriad_wc.py", "orthtriad_qsi_gate.py"})
        hook_files = [p for p in sorted((REPO_ROOT / "src" / "wc_opti").glob("*.py")) if p.name not in non_hook_engines]
        self.assertGreaterEqual(len(hook_files), 17)
        for p in hook_files:
            n = len(p.read_text(encoding="utf-8").splitlines())
            self.assertLess(n, 150, f"{p.name} has {n} lines (must be <150)")

    def test_02_mxfp8_subnormal_e8m0_code0_and_k1152_parity(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(202603)
        data = torch.randn((2, 4, 1152), generator=gen, dtype=torch.float32).to(torch.bfloat16)
        scales = torch.randint(120, 134, (2, 4, 1152 // 32), generator=gen, dtype=torch.uint8)
        scales[0, 0, 0] = 0  # 2^-127 subnormal scale
        scales[1, 3, -1] = 255  # NaN boundary tile
        w128 = dequantize_bank_k128(data, scales, None, "mxfp8", out_dtype=torch.bfloat16)
        w32 = dequantize_bank_tiled_cpu(data, scales, None, "mxfp8", block_k=32, out_dtype=torch.bfloat16)
        self.assertTrue(torch.isnan(w128[1, 3, -32:]).all().item())
        self.assertTrue(torch.equal(torch.nan_to_num(w128, nan=0.0), torch.nan_to_num(w32, nan=0.0)))

    def test_03_p1_text_batch_inline_reject_and_eos(self) -> None:
        tok = _FakeTok()
        batch = {"text": ["alpha beta", "", None, "gamma delta epsilon", "x"]}
        res_pack = _p1_text_batch(
            batch, tokenizer=tok, text_field="text", max_length=4, append_eos=True, truncate=False, include_mask=False
        )
        self.assertEqual(set(res_pack.keys()), {"input_ids"})
        self.assertEqual(len(res_pack["input_ids"]), 3)
        self.assertTrue(all(r[-1] == 200006 for r in res_pack["input_ids"]))

        res_trunc = _p1_text_batch(
            batch, tokenizer=tok, text_field="text", max_length=3, append_eos=True, truncate=True, include_mask=True
        )
        self.assertEqual(set(res_trunc.keys()), {"input_ids", "attention_mask"})
        self.assertEqual([len(r) for r in res_trunc["input_ids"]], [3, 3, 2])
        self.assertEqual([len(m) for m in res_trunc["attention_mask"]], [3, 3, 2])

    def test_04_ep1_frozen_nvfp4_and_k128_standalone_toggles(self) -> None:
        class _FakePC:
            def __init__(self, ep_size: int = 1, world_size: int = 1, lazy: bool = True) -> None:
                self.ep_size = ep_size
                self.world_size = world_size
                self.expert_tp_size = 1
                self.ep_lazy_loading = lazy
                self.merge_expert_lora_on_save = False
                self.frozen_quantized_experts = False
                self.lowp = types.SimpleNamespace(enabled=False, apply_moe_experts=False)
                self.has_ep_group = ep_size > 1
                self.is_pp_mode = self.is_tp_mode = self.is_cp_mode = False

            def _validate_field_values(self) -> None:
                if self.frozen_quantized_experts and self.ep_size < 2:
                    raise ValueError("expert_parallel_size >= 2 required")

        pc_mod = types.SimpleNamespace(ParallelismConfig=_FakePC)
        called: list[str] = []
        loader_mod = types.SimpleNamespace(
            load_ep_model=lambda *a, **kw: called.append("ep") or "ep_model",
            _dispatch_model_loading=lambda *a, **kw: called.append("orig") or "orig_model",
        )
        dq_mod, fb_mod = types.SimpleNamespace(), types.SimpleNamespace()
        tok_mod = types.SimpleNamespace(tokenize_dataset=lambda *a, **kw: "orig_tok")

        old = {k: os.environ.get(k) for k in ("HALO_OPT_EP1_FROZEN_NVFP4", "HALO_OPT_DEQUANT_K128", "HALO_OPT_ARROW_TOK")}
        try:
            os.environ["HALO_OPT_EP1_FROZEN_NVFP4"] = "0"
            os.environ["HALO_OPT_DEQUANT_K128"] = "0"
            os.environ["HALO_OPT_ARROW_TOK"] = "0"
            self.assertFalse(maybe_patch_ep1_frozen_nvfp4(pc_mod, loader_mod))
            self.assertFalse(maybe_patch_dequant_k128_standalone(dq_mod, fb_mod))
            self.assertFalse(maybe_patch_p1_tokenization(tok_mod))

            os.environ["HALO_OPT_EP1_FROZEN_NVFP4"] = "1"
            os.environ["HALO_OPT_DEQUANT_K128"] = "1"
            os.environ["HALO_OPT_ARROW_TOK"] = "1"
            self.assertTrue(maybe_patch_ep1_frozen_nvfp4(pc_mod))
            self.assertTrue(maybe_patch_ep1_frozen_nvfp4(pc_mod, loader_mod))
            self.assertFalse(maybe_patch_ep1_frozen_nvfp4(pc_mod, loader_mod))
            self.assertTrue(maybe_patch_dequant_k128_standalone(dq_mod, fb_mod))
            prep_mod = types.SimpleNamespace(tokenize_dataset=tok_mod.tokenize_dataset)
            self.assertTrue(maybe_patch_p1_tokenization(tok_mod))
            self.assertTrue(maybe_patch_p1_tokenization(tok_mod, prep_mod))
            self.assertIs(prep_mod.tokenize_dataset, tok_mod.tokenize_dataset)

            pc_ok = _FakePC(ep_size=1, world_size=1, lazy=True)
            pc_ok._validate_field_values()
            self.assertTrue(pc_ok.frozen_quantized_experts)
            src = types.SimpleNamespace(revision="abc")
            out = loader_mod._dispatch_model_loading(
                src, pc_ok, object, object(), torch.bfloat16,
                attn_implementation="sdpa", trust_remote_code=True, quantization_config=None,
                preserve_checkpoint_precision=False, wraps_experts=True, model_kwargs={},
            )
            self.assertEqual(out, "ep_model")
            self.assertEqual(called, ["ep"])

            # Fail-closed R5 negative: ep_lazy_loading=False must raise even under EP=1 override
            pc_bad = _FakePC(ep_size=1, world_size=1, lazy=False)
            with self.assertRaises(ValueError):
                pc_bad._validate_field_values()
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
