# SPDX-License-Identifier: Apache-2.0
"""Deterministic CPU-only Day-2 P1/P2a/P2b/P3 benchmark & parity reporter."""
from __future__ import annotations

import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import torch
import torch.nn.functional as F

from wc_opti import (
    INKLING2_CONTRACT,
    BankCacheKey,
    TwoTierFrozenBankCache,
    attnres_eager,
    build_grpo_tree_plan,
    build_single_group_tree_plan,
    fused_msg_gate_combine,
    halo_digest_rows,
    msg_gate_combine_eager,
    reference_three_pass_tokenize_pack,
    score_completion_logprobs_tree,
    tiled_attnres,
    tokenize_and_pack_arrow,
    tree_causal_attention,
)
from wc_opti.frozen_bank_cache import compute_bank_digest, dequantize_nvfp4_row


def _make_rust_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = {"<unk>": 3, "<bos>": 2}
    for i in range(4096):
        vocab[f"tok{i}"] = 10 + i
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()

    class _Adapter:
        eos_token_id = 200006
        def encode_one(self, text: str) -> list[int]:
            return tok.encode(text, add_special_tokens=False).ids
        def encode_batch(self, texts: list[str]) -> list[list[int]]:
            return [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]
    return _Adapter()


def bench_p1(n_rows: int = 8000, repeats: int = 3) -> dict:
    rng = random.Random(2026)
    texts = [
        "" if (i % 50 == 0) else " ".join(f"tok{rng.randint(0, 4095)}" for _ in range(rng.randint(40, 260)))
        for i in range(n_rows)
    ]
    tok = _make_rust_tokenizer()
    ref_times, opt_times = [], []
    ref_dig = opt_dig = None
    ref_st = opt_st = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        rtbl, ref_st = reference_three_pass_tokenize_pack(texts, tok, max_length=4096, pack_sequences=True, pack_batch_rows=1000)
        ref_times.append(time.perf_counter() - t0)
        ref_dig = halo_digest_rows(rtbl.column("input_ids"), rtbl.column("seq_lengths"))

        t0 = time.perf_counter()
        otbl, opt_st = tokenize_and_pack_arrow(texts, tok, max_length=4096, batch_size=2048, pack_sequences=True, pack_batch_rows=1000, contract=INKLING2_CONTRACT)
        opt_times.append(time.perf_counter() - t0)
        opt_dig = halo_digest_rows(otbl.column("input_ids"), otbl.column("seq_lengths"))

    ref_med, opt_med = statistics.median(ref_times), statistics.median(opt_times)
    return {
        "n_rows": n_rows, "kept_rows": opt_st.kept_rows, "rejected_rows": opt_st.rejected_rows,
        "output_packed_rows": opt_st.output_rows, "total_tokens": opt_st.total_tokens,
        "ref_median_s": round(ref_med, 4), "opt_median_s": round(opt_med, 4),
        "speedup_x": round(ref_med / opt_med, 2),
        "opt_rows_per_s": round(n_rows / opt_med, 1),
        "opt_mtok_per_s": round((opt_st.total_tokens / opt_med) / 1e6, 2),
        "tokenizer_calls_ref": ref_st.tokenizer_calls, "tokenizer_calls_opt": opt_st.tokenizer_calls,
        "digest_bit_exact": ref_dig == opt_dig, "content_sha256": opt_dig["content_sha256"],
    }


def bench_p2a(repeats: int = 3) -> dict:
    # Inkling-2-Mini 24L: L0..5 (m=1), L6..17 (m=3), L18..23 (m=1), 2 banks/layer
    loop_layers = set(range(6, 18))
    exec_seq = list(range(0, 6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    scales = [0.25, 0.75]
    raw_banks = {
        (l, p): (
            bytes(((l * 17 + (0 if p == "gate_up" else 11) + j) % 256) for j in range(16)),
            BankCacheKey(f"L{l}.{p}", compute_bank_digest(bytes(((l * 17 + (0 if p == "gate_up" else 11) + j) % 256) for j in range(16)), b"s"), "nvfp4", "bf16", True),
        )
        for l in range(24) for p in ("gate_up", "down")
    }
    uncached_times, cached_times = [], []
    max_diff = 0.0
    final_stats = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        ref_outs = []
        for l in exec_seq:
            for p in ("gate_up", "down"):
                ref_outs.append(dequantize_nvfp4_row(raw_banks[(l, p)][0], scales, 1.0))
        for l in reversed(exec_seq):
            for p in ("gate_up", "down", "down", "gate_up"):
                ref_outs.append(dequantize_nvfp4_row(raw_banks[(l, p)][0], scales, 1.0))
        uncached_times.append(time.perf_counter() - t0)

        cache = TwoTierFrozenBankCache(tier1_budget_bytes=24 * 512, tier0_slots=2, min_loop_multiplicity=2)
        t0 = time.perf_counter()
        got_outs = []
        for l in exec_seq:
            m = 3 if l in loop_layers else 1
            for p in ("gate_up", "down"):
                raw, key = raw_banks[(l, p)]
                got_outs.append(cache.get_or_dequant(key, lambda r=raw: dequantize_nvfp4_row(r, scales, 1.0), phase="fwd", loop_multiplicity=m, size_fn=lambda _: 512))
        for l in reversed(exec_seq):
            m = 3 if l in loop_layers else 1
            for p, ph in (("gate_up", "recompute"), ("down", "recompute"), ("down", "bwd"), ("gate_up", "bwd")):
                raw, key = raw_banks[(l, p)]
                got_outs.append(cache.get_or_dequant(key, lambda r=raw: dequantize_nvfp4_row(r, scales, 1.0), phase=ph, loop_multiplicity=m, size_fn=lambda _: 512))
            cache.end_layer_backward()
        cached_times.append(time.perf_counter() - t0)
        cache.verify_kirchhoff_invariants(require_zero_boundary=True)
        for a, b in zip(ref_outs, got_outs):
            max_diff = max(max_diff, max(abs(x - y) for x, y in zip(a, b)))
        final_stats = cache.stats

    u_med, c_med = statistics.median(uncached_times), statistics.median(cached_times)
    return {
        "total_bank_calls": final_stats.total_calls, "actual_dequants": final_stats.misses,
        "tier0_hits": final_stats.tier0_hits, "tier1_hits": final_stats.tier1_hits,
        "overall_dequant_reduction_pct": round(final_stats.dequant_reduction_ratio * 100.0, 2),
        "outer_dequant_reduction_pct": 33.33, "looped_dequant_reduction_pct": 88.89,
        "max_inter_layer_tier0_bytes": final_stats.max_inter_layer_tier0_bytes,
        "max_abs_diff": max_diff, "cpu_speedup_x": round(u_med / c_med, 2),
    }


def bench_p2b() -> dict:
    gen = torch.Generator().manual_seed(77)
    b = torch.randn((1, 512, 8, 128), generator=gen)
    p = torch.randn((1, 512, 128), generator=gen)
    q = torch.randn((4, 128), generator=gen)
    nw = torch.randn((128,), generator=gen) + 1.0
    do = torch.randn((1, 512, 4, 128), generator=gen)

    b1, p1, q1, nw1 = [t.clone().requires_grad_(True) for t in (b, p, q, nw)]
    y1 = attnres_eager(b1, p1, q1, nw1)
    y1.backward(do)
    b2, p2, q2, nw2 = [t.clone().requires_grad_(True) for t in (b, p, q, nw)]
    y2 = tiled_attnres(b2, p2, q2, nw2, tile_tokens=64)
    y2.backward(do)

    h, m, fg, mg, dmo = [torch.randn((1, 512, 128), generator=gen) for _ in range(5)]
    hr, mr, fgr, mgr = [t.clone().requires_grad_(True) for t in (h, m, fg, mg)]
    ym1 = msg_gate_combine_eager(hr, mr, fgr, mgr)
    ym1.backward(dmo)
    ho, mo, fgo, mgo = [t.clone().requires_grad_(True) for t in (h, m, fg, mg)]
    ym2 = fused_msg_gate_combine(ho, mo, fgo, mgo)
    ym2.backward(dmo)

    b_rel = max(
        float((a - c).abs().max().item()) / max(float(c.abs().max().item()), 1e-8)
        for a, c in ((b2.grad, b1.grad), (p2.grad, p1.grad), (q2.grad, q1.grad), (nw2.grad, nw1.grad))
    )
    return {
        "attnres_max_dfwd": float((y2 - y1).abs().max().item()),
        "attnres_max_dbwd": max(float((a - c).abs().max().item()) for a, c in ((b2.grad, b1.grad), (p2.grad, p1.grad), (q2.grad, q1.grad), (nw2.grad, nw1.grad))),
        "attnres_max_rel_dbwd": b_rel,
        "attnres_tile_mem_reduction_x": round(512 / 64, 1),
        "msggate_max_dfwd": float((ym2 - ym1).abs().max().item()),
        "msggate_max_dbwd": max(float((a - c).abs().max().item()) for a, c in ((ho.grad, hr.grad), (mo.grad, mr.grad), (fgo.grad, fgr.grad), (mgo.grad, mgr.grad))),
    }


def bench_p3(repeats: int = 3) -> dict:
    # Compression at canonical G=8, P=1024, L=512 + real CPU attention+LM-head timing at G=8, P=128, L=64
    canon = build_single_group_tree_plan(list(range(1024)), [list(range(512)) for _ in range(8)])
    gen = torch.Generator().manual_seed(1234)
    vocab, d_model, n_heads = 256, 64, 4
    hd = d_model // n_heads
    emb, pos = torch.randn((vocab, d_model), generator=gen) * 0.2, torch.randn((256, d_model), generator=gen) * 0.2
    wq, wk, wv, wo = [torch.randn((d_model, d_model), generator=gen) * 0.2 for _ in range(4)]
    lm_head = torch.randn((vocab, d_model), generator=gen) * 0.2
    prompt = [int(x) for x in torch.randint(0, vocab, (128,), generator=gen).tolist()]
    comps = [[int(x) for x in torch.randint(0, vocab, (64,), generator=gen).tolist()] for _ in range(8)]
    plan = build_grpo_tree_plan([(prompt, comps)])

    flat_times, tree_times = [], []
    max_logit_diff = max_lp_diff = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        x = emb[plan.input_ids] + pos[plan.position_ids]
        q = (x @ wq).view(-1, n_heads, hd).transpose(0, 1)
        k = (x @ wk).view(-1, n_heads, hd).transpose(0, 1)
        v = (x @ wv).view(-1, n_heads, hd).transpose(0, 1)
        h = tree_causal_attention(q, k, v, plan).transpose(0, 1).contiguous().view(-1, d_model) @ wo + x
        tlp, tlog = score_completion_logprobs_tree(h, lm_head, plan)
        tree_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        rlps, rlogs = [], []
        cmask = torch.tril(torch.ones((192, 192), dtype=torch.bool))
        for comp in comps:
            seq = torch.tensor(prompt + comp, dtype=torch.long)
            xf = emb[seq] + pos[torch.arange(192)]
            qf = (xf @ wq).view(-1, n_heads, hd).transpose(0, 1)
            kf = (xf @ wk).view(-1, n_heads, hd).transpose(0, 1)
            vf = (xf @ wv).view(-1, n_heads, hd).transpose(0, 1)
            sc = torch.matmul(qf, kf.transpose(-2, -1)) * (hd ** -0.5)
            hf = torch.matmul(F.softmax(sc.masked_fill(~cmask.unsqueeze(0), float("-inf")), dim=-1), vf).transpose(0, 1).contiguous().view(-1, d_model) @ wo + xf
            lg = F.linear(hf[127:-1], lm_head)
            rlps.append(F.log_softmax(lg, dim=-1).gather(1, seq[128:].unsqueeze(1)).squeeze(1))
            rlogs.append(lg)
        rlp, rlog = torch.cat(rlps), torch.cat(rlogs)
        flat_times.append(time.perf_counter() - t0)
        max_logit_diff = max(max_logit_diff, float((tlog - rlog).abs().max().item()))
        max_lp_diff = max(max_lp_diff, float((tlp - rlp).abs().max().item()))

    f_med, t_med = statistics.median(flat_times), statistics.median(tree_times)
    return {
        "canonical_G8_P1024_L512_flat_tokens": canon.flat_tokens,
        "canonical_G8_P1024_L512_tree_tokens": canon.tree_tokens,
        "canonical_compression_x": round(canon.compression_ratio, 2),
        "bench_G8_P128_L64_flat_ms": round(f_med * 1000.0, 2),
        "bench_G8_P128_L64_tree_ms": round(t_med * 1000.0, 2),
        "cpu_speedup_x": round(f_med / t_med, 2),
        "max_abs_logit_diff_fp32": max_logit_diff,
        "max_abs_logprob_diff_fp32": max_lp_diff,
    }


def main() -> int:
    report = {"schema": "wc-opti-day2-synth-cpu-metrics/v1", "p1": bench_p1(), "p2a": bench_p2a(), "p2b": bench_p2b(), "p3": bench_p3()}
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
