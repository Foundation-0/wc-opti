# SPDX-License-Identifier: Apache-2.0
"""Day-2 P1/P2a/P2b/P3 synthesis parity, R5 negative-control & readiness tests."""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F

from check_submission_readiness import check_repo_readiness, validate_submission_yaml
from wc_opti import (
    GEMMA4_CONTRACT,
    INKLING2_CONTRACT,
    BankCacheKey,
    TwoTierFrozenBankCache,
    attnres_eager,
    build_causal_tree_mask,
    build_grpo_tree_plan,
    build_single_group_tree_plan,
    fused_msg_gate_combine,
    halo_digest_rows,
    msg_gate_combine_eager,
    pinned_worker_env,
    reference_three_pass_tokenize_pack,
    score_completion_logprobs_tree,
    tiled_attnres,
    tokenize_and_pack_arrow,
    tree_causal_attention,
)
from wc_opti.frozen_bank_cache import compute_bank_digest, dequantize_nvfp4_row


def _build_in_memory_rust_tokenizer(vocab_size: int = 2048, eos_id: int = 200006):
    """Build a deterministic in-memory Rust WordLevel tokenizer (zero network I/O)."""
    try:
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
    except ImportError:
        return None
    vocab = {"<unk>": 3, "<bos>": 2}
    for idx in range(vocab_size):
        vocab[f"tok{idx}"] = 10 + idx
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()

    class _RustTokAdapter:
        eos_token_id = eos_id
        def encode_one(self, text: str) -> list[int]:
            return tok.encode(text, add_special_tokens=False).ids
        def encode_batch(self, texts: list[str]) -> list[list[int]]:
            return [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]
    return _RustTokAdapter()


class _PyWhitespaceTokenizer:
    eos_token_id = 1
    def __init__(self, prepend_bos: bool = True) -> None:
        self.prepend_bos = prepend_bos
    def encode_one(self, text: str) -> list[int]:
        ids = [10 + (int(w[3:]) if w.startswith("tok") else len(w)) for w in text.split()]
        return ([2] + ids) if (self.prepend_bos and ids) else ids
    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [self.encode_one(t) for t in texts]


class TestOptiSynthV2(unittest.TestCase):
    """Comprehensive CPU parity, R5 negative-control, Triton-parse & readiness gates."""

    def test_01_p1_arrow_tok_pack_bit_exact_and_r5_neg(self) -> None:
        env = pinned_worker_env()
        self.assertEqual(env["TOKENIZERS_PARALLELISM"], "false")
        self.assertEqual(env["RAYON_NUM_THREADS"], "1")

        rng = random.Random(2026)
        texts: list[str | None] = []
        for i in range(600):
            if i % 25 == 0:
                texts.append("")
            elif i % 40 == 0:
                texts.append(None)
            else:
                n_w = rng.randint(12, 180)
                texts.append(" ".join(f"tok{rng.randint(0, 1023)}" for _ in range(n_w)))

        # Verify bit-exact parity with Gemma-4 BOS=2 contract (packed & unpacked)
        py_tok = _PyWhitespaceTokenizer(prepend_bos=True)
        ref_tbl, ref_st = reference_three_pass_tokenize_pack(texts, py_tok, max_length=256, pack_sequences=True, pack_batch_rows=100)
        opt_tbl, opt_st = tokenize_and_pack_arrow(texts, py_tok, max_length=256, batch_size=64, pack_sequences=True, pack_batch_rows=100, contract=GEMMA4_CONTRACT)
        self.assertEqual(halo_digest_rows(opt_tbl.column("input_ids"), opt_tbl.column("seq_lengths")),
                         halo_digest_rows(ref_tbl.column("input_ids"), ref_tbl.column("seq_lengths")))
        self.assertEqual(opt_st.kept_rows, ref_st.kept_rows)
        self.assertEqual(opt_st.rejected_rows, ref_st.rejected_rows)
        self.assertEqual(opt_st.total_tokens, ref_st.total_tokens)
        self.assertEqual(opt_st.arrow_passes, 1)
        self.assertLess(opt_st.tokenizer_calls, ref_st.tokenizer_calls)

        # Unpacked mode parity (exact truncation + EOS reservation + attention_mask)
        ref_u, _ = reference_three_pass_tokenize_pack(texts[:120], py_tok, max_length=64, pack_sequences=False)
        opt_u, _ = tokenize_and_pack_arrow(texts[:120], py_tok, max_length=64, batch_size=32, pack_sequences=False, contract=GEMMA4_CONTRACT)
        self.assertEqual(opt_u.column("input_ids").to_pylist(), ref_u.column("input_ids").to_pylist())
        self.assertEqual(opt_u.column("attention_mask").to_pylist(), ref_u.column("attention_mask").to_pylist())

        # Rust tokenizers backend parity (if installed)
        rust_tok = _build_in_memory_rust_tokenizer()
        if rust_tok is not None:
            rt_ref, _ = reference_three_pass_tokenize_pack(texts, rust_tok, max_length=256, pack_sequences=True, pack_batch_rows=100)
            rt_opt, rt_st = tokenize_and_pack_arrow(texts, rust_tok, max_length=256, batch_size=128, pack_sequences=True, pack_batch_rows=100, contract=INKLING2_CONTRACT)
            self.assertEqual(halo_digest_rows(rt_opt.column("input_ids"), rt_opt.column("seq_lengths")),
                             halo_digest_rows(rt_ref.column("input_ids"), rt_ref.column("seq_lengths")))
            self.assertEqual(rt_st.arrow_passes, 1)

        # R5 negative control: missing BOS=2 under GEMMA4_CONTRACT MUST raise ValueError
        bad_tok = _PyWhitespaceTokenizer(prepend_bos=False)
        with self.assertRaises(ValueError):
            tokenize_and_pack_arrow(["tok1 tok2 tok3"], bad_tok, max_length=64, contract=GEMMA4_CONTRACT)

        # Regression test: UserDict (HuggingFace BatchEncoding) Mapping adapter parity
        from collections import UserDict
        class _MappingTok:
            eos_token_id = 1
            def __call__(self, inp, **kw):
                if isinstance(inp, str):
                    return UserDict({"input_ids": py_tok.encode_one(inp)})
                return UserDict({"input_ids": [py_tok.encode_one(s) for s in inp]})
        m_ref, _ = reference_three_pass_tokenize_pack(texts[:120], _MappingTok(), max_length=256, pack_sequences=True)
        m_opt, _ = tokenize_and_pack_arrow(texts[:120], _MappingTok(), max_length=256, batch_size=32, pack_sequences=True, contract=GEMMA4_CONTRACT)
        self.assertEqual(halo_digest_rows(m_opt.column("input_ids"), m_opt.column("seq_lengths")),
                         halo_digest_rows(m_ref.column("input_ids"), m_ref.column("seq_lengths")))

    def test_02_p2a_two_tier_frozen_bank_lifo_kirchhoff_and_delta0(self) -> None:
        # Simulate Inkling-2-Mini 24L: L0..5 (m=1), L6..17 (m=3 loop), L18..23 (m=1), 2 banks/layer
        n_layers = 24
        loop_layers = set(range(6, 18))
        bank_bytes = 512  # unit bank size for deterministic Kirchhoff budget math
        # Budget fits all 12 looped layers * 2 banks = 24 banks (strictly within 17 GiB analog)
        cache = TwoTierFrozenBankCache(tier1_budget_bytes=24 * bank_bytes, tier0_slots=2, min_loop_multiplicity=2)
        raw_banks: dict[tuple[int, str], tuple[bytes, BankCacheKey]] = {}
        scales = [0.25, 0.75]
        for layer in range(n_layers):
            for proj in ("gate_up", "down"):
                raw = bytes(((layer * 13 + (0 if proj == "gate_up" else 7) + j) % 256) for j in range(16))
                key = BankCacheKey(f"L{layer}.{proj}", compute_bank_digest(raw, b"s"), "nvfp4", "bf16", True)
                raw_banks[(layer, proj)] = (raw, key)

        deq_calls = {"looped": 0, "outer": 0}
        def _run_bank(layer: int, proj: str, phase: str) -> list[float]:
            raw, key = raw_banks[(layer, proj)]
            mult = 3 if layer in loop_layers else 1
            def _do() -> list[float]:
                deq_calls["looped" if mult == 3 else "outer"] += 1
                return dequantize_nvfp4_row(raw, scales, 1.0)
            got = cache.get_or_dequant(key, _do, phase=phase, loop_multiplicity=mult, size_fn=lambda _: bank_bytes)
            ref = dequantize_nvfp4_row(raw, scales, 1.0)
            self.assertEqual(got, ref)  # exact Delta=0 parity
            return got

        exec_seq = list(range(0, 6)) + list(range(6, 18)) * 3 + list(range(18, 24))
        # Forward pass (activation checkpointing enabled)
        for layer in exec_seq:
            _run_bank(layer, "gate_up", "fwd")
            _run_bank(layer, "down", "fwd")
        # Backward pass: per layer, recompute (gate_up, down) -> bwd (down, gate_up) LIFO!
        for layer in reversed(exec_seq):
            _run_bank(layer, "gate_up", "recompute")
            _run_bank(layer, "down", "recompute")
            _run_bank(layer, "down", "bwd")
            _run_bank(layer, "gate_up", "bwd")
            self.assertEqual(cache.end_layer_backward(), 0)

        cache.verify_kirchhoff_invariants(require_zero_boundary=True)
        # Outer layers (12 layers * 2 banks = 24 banks): 3 phases -> 2 dequants/bank (-33.3%)!
        self.assertEqual(deq_calls["outer"], 24 * 2)
        # Looped layers (12 layers * 2 banks = 24 banks): 9 calls/bank -> 1 dequant/bank (-88.9%)!
        self.assertEqual(deq_calls["looped"], 24 * 1)
        self.assertEqual(cache.stats.tier1_evictions, 0)
        self.assertEqual(cache.stats.max_inter_layer_tier0_bytes, 0)
        self.assertGreater(cache.stats.dequant_reduction_ratio, 0.72)

        # R5 negative control: m=1 outer layer MUST NEVER evict an m=3 looped bank even when Tier-1 is full
        extra_key = BankCacheKey("L99.outer", "deadbeef", "nvfp4", "bf16", True)
        cache.get_or_dequant(extra_key, lambda: [1.0], phase="fwd", loop_multiplicity=1, size_fn=lambda _: bank_bytes)
        self.assertEqual(cache.stats.tier1_evictions, 0)
        cache.verify_kirchhoff_invariants(require_zero_boundary=True)

        # R5 negative control: unbalanced Tier-0 leak across layer boundary trips fail-closed invariant
        leaky = TwoTierFrozenBankCache(tier1_budget_bytes=0, tier0_slots=2)
        leaky.get_or_dequant(extra_key, lambda: [1.0], phase="recompute", loop_multiplicity=1, size_fn=lambda _: 64)
        self.assertEqual(leaky.end_layer_backward(), 64)
        with self.assertRaises(RuntimeError):
            leaky.verify_kirchhoff_invariants(require_zero_boundary=True)

    def test_03_p2b_tiled_attnres_and_msggate_fwd_bwd_parity(self) -> None:
        # Confirm Triton kernel symbols parsed cleanly when triton is installed
        ta_mod = sys.modules["wc_opti.tiled_attnres"]
        if ta_mod.triton is not None:
            self.assertTrue(hasattr(ta_mod, "_tiled_attnres_fwd_kernel"))
            self.assertTrue(hasattr(ta_mod, "_tiled_msggate_fwd_kernel"))
            self.assertTrue(hasattr(ta_mod, "_tiled_msggate_bwd_kernel"))

        gen = torch.Generator().manual_seed(314)
        b_states = torch.randn((2, 37, 5, 64), generator=gen, dtype=torch.float32)
        partial = torch.randn((2, 37, 64), generator=gen, dtype=torch.float32)
        query = torch.randn((4, 64), generator=gen, dtype=torch.float32)
        nw = torch.randn((64,), generator=gen, dtype=torch.float32) + 1.0
        grad_out = torch.randn((2, 37, 4, 64), generator=gen, dtype=torch.float32)

        b1, p1, q1, nw1 = [t.clone().requires_grad_(True) for t in (b_states, partial, query, nw)]
        y_ref = attnres_eager(b1, p1, q1, nw1, eps=1e-6)
        y_ref.backward(grad_out)

        b2, p2, q2, nw2 = [t.clone().requires_grad_(True) for t in (b_states, partial, query, nw)]
        y_opt = tiled_attnres(b2, p2, q2, nw2, eps=1e-6, tile_tokens=11)
        y_opt.backward(grad_out)

        self.assertLess(float((y_opt - y_ref).abs().max().item()), 1e-6)
        for g_opt, g_ref in ((b2.grad, b1.grad), (p2.grad, p1.grad), (q2.grad, q1.grad), (nw2.grad, nw1.grad)):
            abs_err = float((g_opt - g_ref).abs().max().item())
            rel_err = abs_err / max(float(g_ref.abs().max().item()), 1e-8)
            cos = float(F.cosine_similarity(g_opt.reshape(1, -1), g_ref.reshape(1, -1)).item())
            self.assertLess(abs_err, 2e-5)
            self.assertLess(rel_err, 1e-5)
            self.assertGreater(cos, 0.999999)

        # MsgGate fwd + bwd exact parity
        h0 = torch.randn((2, 37, 64), generator=gen, dtype=torch.float32)
        m0 = torch.randn((2, 37, 64), generator=gen, dtype=torch.float32)
        fg0 = torch.randn((2, 37, 64), generator=gen, dtype=torch.float32)
        mg0 = torch.randn((2, 37, 64), generator=gen, dtype=torch.float32)
        dm_out = torch.randn((2, 37, 64), generator=gen, dtype=torch.float32)

        hr, mr, fgr, mgr = [t.clone().requires_grad_(True) for t in (h0, m0, fg0, mg0)]
        ym_ref = msg_gate_combine_eager(hr, mr, fgr, mgr)
        ym_ref.backward(dm_out)

        ho, mo, fgo, mgo = [t.clone().requires_grad_(True) for t in (h0, m0, fg0, mg0)]
        ym_opt = fused_msg_gate_combine(ho, mo, fgo, mgo)
        ym_opt.backward(dm_out)

        self.assertLess(float((ym_opt - ym_ref).abs().max().item()), 1e-6)
        for g_opt, g_ref in ((ho.grad, hr.grad), (mo.grad, mr.grad), (fgo.grad, fgr.grad), (mgo.grad, mgr.grad)):
            self.assertLess(float((g_opt - g_ref).abs().max().item()), 1e-6)

        # R5 negative control: swapping hidden & message breaks MsgGate parity
        y_bad = fused_msg_gate_combine(m0, h0, fg0, mg0)
        self.assertGreater(float((y_bad - ym_ref).abs().max().item()), 1.0)

        # Unweighted Inkling-2 AttnRes (norm_weight=None, K_prev=0, out_dtype=fp32) + day2_hooks gating
        b_empty = torch.empty((1, 16, 0, 64), dtype=torch.bfloat16)
        p_bf = torch.randn((1, 16, 64), generator=gen, dtype=torch.bfloat16)
        q_1 = torch.randn((1, 64), generator=gen, dtype=torch.float32)
        dy_1 = torch.randn((1, 16, 1, 64), generator=gen, dtype=torch.float32)
        pr0, qr0 = p_bf.clone().requires_grad_(True), q_1.clone().requires_grad_(True)
        yr0 = attnres_eager(b_empty, pr0, qr0, None, eps=1e-6, out_dtype=torch.float32)
        yr0.backward(dy_1)
        po0, qo0 = p_bf.clone().requires_grad_(True), q_1.clone().requires_grad_(True)
        yo0 = tiled_attnres(b_empty, po0, qo0, None, eps=1e-6, tile_tokens=5, out_dtype=torch.float32)
        yo0.backward(dy_1)
        self.assertEqual(yo0.dtype, torch.float32)
        self.assertLess(float((yo0 - yr0).abs().max().item()), 1e-5)
        self.assertLess(float((po0.grad.float() - pr0.grad.float()).abs().max().item()), 1e-2)
        from wc_opti.day2_hooks import maybe_patch_frozen_bank_v2, maybe_patch_inkling2_attnres
        os.environ["HALO_OPT_FROZEN_V2"] = "0"
        os.environ["HALO_OPT_TILED_ATTNRES"] = "0"
        self.assertFalse(maybe_patch_frozen_bank_v2(type("DummyMod", (), {})()))
        self.assertFalse(maybe_patch_inkling2_attnres(type("DummyInk", (), {})()))

    def test_04_p3_grpo_tree_plan_2_4x_cut_and_exact_logit_parity(self) -> None:
        # 1. Verify exact 2.40x compression at G=8, P=1024, L=512 (12,288 -> 5,120)
        big_plan = build_single_group_tree_plan(list(range(1024)), [list(range(512)) for _ in range(8)])
        self.assertEqual(big_plan.flat_tokens, 12288)
        self.assertEqual(big_plan.tree_tokens, 5120)
        self.assertAlmostEqual(big_plan.compression_ratio, 2.4, places=6)

        # 2. Multi-group exact transformer block + leaf-only LM head equivalence vs flat expanded batch
        gen = torch.Generator().manual_seed(999)
        vocab, d_model, n_heads = 97, 32, 4
        head_dim = d_model // n_heads
        emb = torch.randn((vocab, d_model), generator=gen) * 0.2
        pos_emb = torch.randn((128, d_model), generator=gen) * 0.2
        wq = torch.randn((d_model, d_model), generator=gen) * 0.2
        wk = torch.randn((d_model, d_model), generator=gen) * 0.2
        wv = torch.randn((d_model, d_model), generator=gen) * 0.2
        wo = torch.randn((d_model, d_model), generator=gen) * 0.2
        lm_head = torch.randn((vocab, d_model), generator=gen) * 0.2

        groups = [
            ([5, 11, 23, 41, 7, 19], [[12, 34, 56, 78], [9, 10, 11], [80, 81, 82, 83, 84]]),
            ([3, 14, 15, 92], [[65, 35, 89], [79, 32]]),
        ]
        plan = build_grpo_tree_plan(groups)
        mask = build_causal_tree_mask(plan)
        self.assertEqual(tuple(mask.shape), (plan.tree_tokens, plan.tree_tokens))

        # Verify split tree_causal_attention matches dense build_causal_tree_mask exactly
        x_dbg = emb[plan.input_ids] + pos_emb[plan.position_ids]
        q_d = (x_dbg @ wq).view(-1, n_heads, head_dim).transpose(0, 1)
        k_d = (x_dbg @ wk).view(-1, n_heads, head_dim).transpose(0, 1)
        v_d = (x_dbg @ wv).view(-1, n_heads, head_dim).transpose(0, 1)
        dense_sc = torch.matmul(q_d, k_d.transpose(-2, -1)) * (head_dim ** -0.5)
        dense_attn = torch.matmul(F.softmax(dense_sc.masked_fill(~mask.unsqueeze(0), float("-inf")), dim=-1), v_d)
        split_attn = tree_causal_attention(q_d, k_d, v_d, plan)
        self.assertLess(float((split_attn - dense_attn).abs().max().item()), 1e-6)

        def _tree_forward(p) -> tuple[torch.Tensor, torch.Tensor]:
            x = emb[p.input_ids] + pos_emb[p.position_ids]
            q = (x @ wq).view(-1, n_heads, head_dim).transpose(0, 1)
            k = (x @ wk).view(-1, n_heads, head_dim).transpose(0, 1)
            v = (x @ wv).view(-1, n_heads, head_dim).transpose(0, 1)
            h = tree_causal_attention(q, k, v, p).transpose(0, 1).contiguous().view(-1, d_model) @ wo + x
            return score_completion_logprobs_tree(h, lm_head, p)

        tree_lp, tree_logits = _tree_forward(plan)

        # Reference naive expanded batch: run each (prompt + completion) independently
        ref_lps, ref_logits_list = [], []
        for prompt, comps in groups:
            p_len = len(prompt)
            for comp in comps:
                seq = torch.tensor(list(prompt) + list(comp), dtype=torch.long)
                pos = torch.arange(len(seq), dtype=torch.long)
                x = emb[seq] + pos_emb[pos]
                q = (x @ wq).view(-1, n_heads, head_dim).transpose(0, 1)
                k = (x @ wk).view(-1, n_heads, head_dim).transpose(0, 1)
                v = (x @ wv).view(-1, n_heads, head_dim).transpose(0, 1)
                cmask = torch.tril(torch.ones((len(seq), len(seq)), dtype=torch.bool))
                sc = torch.matmul(q, k.transpose(-2, -1)) * (head_dim ** -0.5)
                attn = torch.matmul(F.softmax(sc.masked_fill(~cmask.unsqueeze(0), float("-inf")), dim=-1), v)
                h = attn.transpose(0, 1).contiguous().view(-1, d_model) @ wo + x
                logits = F.linear(h[p_len - 1 : -1], lm_head)
                lp = F.log_softmax(logits, dim=-1).gather(1, seq[p_len:].unsqueeze(1)).squeeze(1)
                ref_lps.append(lp)
                ref_logits_list.append(logits)

        ref_lp_all = torch.cat(ref_lps, dim=0)
        ref_logits_all = torch.cat(ref_logits_list, dim=0)
        self.assertLess(float((tree_logits - ref_logits_all).abs().max().item()), 1e-5)
        self.assertLess(float((tree_lp - ref_lp_all).abs().max().item()), 1e-5)

        # R5 negative control: mutating sibling completion c_2 must cause EXACTLY 0.0 drift in c_1
        groups_mut = [
            (groups[0][0], [groups[0][1][0], [95, 96, 94], groups[0][1][2]]),
            groups[1],
        ]
        mut_plan = build_grpo_tree_plan(groups_mut)
        mut_lp, mut_logits = _tree_forward(mut_plan)
        c1_len = len(groups[0][1][0])
        self.assertEqual(float((mut_logits[:c1_len] - tree_logits[:c1_len]).abs().max().item()), 0.0)
        self.assertEqual(float((mut_lp[:c1_len] - tree_lp[:c1_len]).abs().max().item()), 0.0)
        # And sibling c_2 itself MUST change!
        self.assertGreater(float((mut_lp[c1_len : c1_len + 3] - tree_lp[c1_len : c1_len + 3]).abs().max().item()), 1e-3)

    def test_05_submission_readiness_pass_and_r5_neg_controls(self) -> None:
        rep = check_repo_readiness(REPO_ROOT)
        self.assertTrue(rep["passed"], f"Readiness failed: {rep['errors']}")
        self.assertEqual(len(rep["manifests_checked"]), 2)

        # CLI JSON execution check
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(REPO_ROOT / "scripts" / "check_submission_readiness.py"), "--json"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        cli_rep = json.loads(proc.stdout)
        self.assertTrue(cli_rep["passed"])

        # R5 negative controls on isolated temp staging dir
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            sim = troot / "simulated_submission"
            sim.mkdir()
            good_yaml = REPO_ROOT / "simulated_submission" / "submission_opt_gpu.yaml"
            bad_yaml = sim / "submission_bad.yaml"
            # Inject unknown schema key -> must FAIL
            bad_yaml.write_text(good_yaml.read_text(encoding="utf-8") + "\nunknown_extra_key: 1\n", encoding="utf-8")
            self.assertTrue(len(validate_submission_yaml(bad_yaml)) > 0)
            # Clean yaml + forbidden internal ID -> strict_all check MUST FAIL
            shutil.copy2(good_yaml, bad_yaml)
            (troot / "docs").mkdir()
            (troot / "docs" / "leak.md").write_text("Leaked " + "SOP" + "-99 reference\n", encoding="utf-8")
            bad_rep = check_repo_readiness(troot, strict_all=True)
            self.assertFalse(bad_rep["passed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
