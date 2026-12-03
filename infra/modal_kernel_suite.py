# SPDX-License-Identifier: Apache-2.0
"""Live HALO v1.3.0 CPU parity/pack checks and H100/H200/B200 CUDA kernel ablations."""

from __future__ import annotations

import inspect
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any


def _ensure_paths(halo_dir: str) -> None:
    for p in (halo_dir, str(Path(halo_dir) / "wc_opti"), "/opt"):
        if p not in sys.path:
            sys.path.insert(0, p)


def run_cpu_prep_checks(halo_dir: str) -> dict[str, Any]:
    """Verify transformers Inkling2SoftcappedSwiGLU parity, hook installation, and real HALO BFD pack."""
    _ensure_paths(halo_dir)
    import numpy as np
    import pyarrow as pa
    import torch
    from datasets import Dataset
    from scripts.benchmarks.reference.preparation import digest_rows
    from trl.data_utils import _pack_bfd
    from wc_opti.glu_combine import softcapped_silu_eager, softcapped_silu_packed
    from wc_opti.silitok_pack import GEMMA4_CONTRACT, pack_bfd_arrow

    report: dict[str, Any] = {}

    # 1. Inspect real transformers Inkling2LoopSoftcappedSwiGLU & verify exact parity
    try:
        import transformers.models.inkling2_loop.modeling_inkling2_loop as m_loop

        cls = getattr(m_loop, "Inkling2LoopSoftcappedSwiGLU", None)
        if cls is None:
            import transformers.models.inkling2.modeling_inkling2 as m_ink
            cls = getattr(m_ink, "Inkling2SoftcappedSwiGLU", None)
        src = inspect.getsource(cls) if cls is not None else "NOT_FOUND"
        cfg = m_loop.Inkling2LoopTextConfig()
        act = cls(cfg) if cls is not None else None
        parity_res: dict[str, Any] = {
            "class_name": cls.__name__ if cls is not None else None,
            "source_lines": src.splitlines(),
            "softcap_source": inspect.getsource(type(act.gate_softcap)).splitlines() if act is not None and hasattr(act, "gate_softcap") else [],
            "attrs": {k: repr(v) for k, v in vars(act).items() if not k.startswith("_")} if act is not None else {},
            "cfg_caps": {"mlp_gate_softcap": getattr(cfg, "mlp_gate_softcap", None), "mlp_up_softcap": getattr(cfg, "mlp_up_softcap", None)},
        }
        if act is not None:
            from wc_opti.halo_overlay import _extract_softcaps
            gen = torch.Generator().manual_seed(42)
            g0 = torch.randn((32, 128), generator=gen, dtype=torch.float32) * 3.0
            u0 = torch.randn((32, 128), generator=gen, dtype=torch.float32) * 10.0
            do = torch.randn((32, 128), generator=gen, dtype=torch.float32)
            g1, u1 = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
            y_ref = act(g1, u1)
            y_ref.backward(do)
            gu = torch.cat((g0, u0), dim=-1).clone().requires_grad_(True)
            gcap, ucap = _extract_softcaps(act, type("Dummy", (), {"config": cfg})())
            y_opt = softcapped_silu_packed(gu, gcap, ucap)
            y_opt.backward(do)
            y_eag = softcapped_silu_eager(g0, u0, gcap, ucap)
            parity_res["caps"] = {"gate_cap": gcap, "up_cap": ucap}
            parity_res["max_abs_fwd_vs_hf"] = float((y_opt - y_ref).abs().max().item())
            parity_res["max_abs_eager_vs_hf"] = float((y_eag - y_ref).abs().max().item())
            parity_res["max_abs_grad_vs_hf"] = float((gu.grad - torch.cat((g1.grad, u1.grad), dim=-1)).abs().max().item())
        lm_cls = getattr(m_loop, "Inkling2LoopForConditionalGeneration", None)
        parity_res["lm_forward_source"] = inspect.getsource(lm_cls.forward).splitlines() if lm_cls is not None else []
        report["inkling2_swiglu_check"] = parity_res
    except Exception as exc:
        report["inkling2_swiglu_check"] = {"error": f"{type(exc).__name__}: {exc}"}

    # 2. Real HALO TRL _pack_bfd vs wc_opti.silitok_pack.pack_bfd_arrow + official digest_rows()
    rng = np.random.default_rng(42)
    n_docs, seq_length, batch_rows = 20_000, 4096, 1000
    lens = rng.integers(64, 1800, size=n_docs)
    total_toks = int(lens.sum())
    vals = rng.integers(3, 50_000, size=total_toks, dtype=np.int32)
    offsets = np.empty(n_docs + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(lens, out=offsets[1:])
    vals[offsets[:-1]] = 2  # Gemma 4 BOS=2
    tbl = pa.table({"input_ids": pa.ListArray.from_arrays(pa.array(offsets, type=pa.int32()), pa.array(vals))})

    def _run_trl() -> pa.Table:
        return pa.concat_tables([
            _pack_bfd(tbl.slice(s, min(batch_rows, n_docs - s)), seq_length, on_seq_length_overflow="truncate")
            for s in range(0, n_docs, batch_rows)
        ])

    def _run_opt() -> pa.Table:
        return pack_bfd_arrow(tbl, seq_length, batch_rows=batch_rows, contract=GEMMA4_CONTRACT)

    t_base, t_opt = [], []
    ref_tbl = opt_tbl = None
    for _ in range(3):
        t0 = time.perf_counter()
        ref_tbl = _run_trl()
        t_base.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        opt_tbl = _run_opt()
        t_opt.append(time.perf_counter() - t0)

    ref_dig = digest_rows(Dataset(ref_tbl), ("input_ids", "seq_lengths"))
    opt_dig = digest_rows(Dataset(opt_tbl), ("input_ids", "seq_lengths"))
    med_base, med_opt = statistics.median(t_base), statistics.median(t_opt)
    report["silitok_halo_bfd_cpu"] = {
        "n_docs": n_docs,
        "total_tokens": total_toks,
        "seq_length": seq_length,
        "trl_bfd_median_s": round(med_base, 4),
        "wc_opti_median_s": round(med_opt, 4),
        "trl_rows_per_s": round(n_docs / med_base, 1),
        "wc_opti_rows_per_s": round(n_docs / med_opt, 1),
        "wc_opti_mtok_per_s": round(total_toks / med_opt / 1e6, 3),
        "speedup": round(med_base / med_opt, 3),
        "halo_digest_sha256_match": ref_dig["content_sha256"] == opt_dig["content_sha256"],
        "halo_digest_sha256": opt_dig["content_sha256"],
        "packed_rows": opt_dig["rows"],
        "packed_tokens": opt_dig["tokens"],
    }
    return report


def _cuda_time_ms(fn: Any, *, warmup: int = 5, iters: int = 20) -> tuple[float, float, dict[str, Any]]:
    import torch
    from wc_opti.nvml_harness import NvmlTelemetryHarness

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    nvml = NvmlTelemetryHarness(sample_hz=20.0)
    nvml.start()
    times: list[float] = []
    for _ in range(iters):
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(ev0.elapsed_time(ev1))
    rep = nvml.stop(steps=iters, total_tokens=0)
    peak_mib = torch.cuda.max_memory_allocated() / (1024 * 1024)
    return statistics.median(times), peak_mib, {
        "mean_watts": round(rep.mean_watts, 2),
        "joules_per_iter": round(rep.joules_per_step, 4),
        "sample_count": rep.sample_count,
        "backend": rep.backend,
    }


def run_gpu_kernel_ablations(halo_dir: str) -> dict[str, Any]:
    """Run live CUDA H100/H200/B200 ablations against real HALO v1.3.0 kernels."""
    _ensure_paths(halo_dir)
    import torch
    import torch.nn.functional as F
    import transformers.models.inkling2_loop.modeling_inkling2_loop as m_loop
    from halo.kernels.fused_glu import GluCombine
    from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_grouped_mm
    from halo.kernels.moe_permute import MoEExpertBiasGather
    from wc_opti.frozen_bank_cache import BankCacheKey, FrozenBankCache
    from wc_opti.glu_combine import deinterleave_concat_gate_up, softcapped_silu_packed

    device = torch.device("cuda")
    out: dict[str, Any] = {"gpu_name": torch.cuda.get_device_name(0)}

    # 1. Inkling2SoftcappedSwiGLU eager vs wc_opti fused Triton kernel (fwd + bwd, BF16)
    from wc_opti.halo_overlay import _extract_softcaps
    cfg = m_loop.Inkling2LoopTextConfig()
    hf_act = m_loop.Inkling2LoopSoftcappedSwiGLU(cfg).to(device)
    gcap, ucap = _extract_softcaps(hf_act, type("Dummy", (), {"config": cfg})())
    glu_rows = {}
    for label, n_rows, width in (("1024xtop8", 8192, 2304), ("8192xtop8", 65536, 2304)):
        torch.manual_seed(42)
        gu0 = torch.randn((n_rows, 2 * width), device=device, dtype=torch.bfloat16) * 2.0
        do0 = torch.randn((n_rows, width), device=device, dtype=torch.bfloat16) * 0.1

        # Parity check
        gu_e = gu0.clone().requires_grad_(True)
        g_e, u_e = gu_e.chunk(2, dim=-1)
        y_e = hf_act(g_e, u_e)
        y_e.backward(do0)

        gu_f = gu0.clone().requires_grad_(True)
        y_f = softcapped_silu_packed(gu_f, gcap, ucap)
        y_f.backward(do0)

        fwd_diff = float((y_f.float() - y_e.float()).abs().max().item())
        grad_diff = float((gu_f.grad.float() - gu_e.grad.float()).abs().max().item())
        cos = float(F.cosine_similarity(y_f.float().flatten(), y_e.float().flatten(), dim=0).item())
        gcos = float(F.cosine_similarity(gu_f.grad.float().flatten(), gu_e.grad.float().flatten(), dim=0).item())
        del gu_e, g_e, u_e, y_e, gu_f, y_f
        torch.cuda.empty_cache()

        def _run_eager() -> None:
            gu = gu0.detach().requires_grad_(True)
            g, u = gu.chunk(2, dim=-1)
            y = hf_act(g, u)
            y.backward(do0)

        def _run_fused() -> None:
            gu = gu0.detach().requires_grad_(True)
            y = softcapped_silu_packed(gu, gcap, ucap)
            y.backward(do0)

        ms_e, mem_e, nv_e = _cuda_time_ms(_run_eager, warmup=8, iters=30)
        ms_f, mem_f, nv_f = _cuda_time_ms(_run_fused, warmup=8, iters=30)
        glu_rows[label] = {
            "n_rows": n_rows,
            "width": width,
            "eager_ms": round(ms_e, 4),
            "fused_ms": round(ms_f, 4),
            "speedup": round(ms_e / ms_f, 3),
            "eager_peak_mib": round(mem_e, 1),
            "fused_peak_mib": round(mem_f, 1),
            "vram_saved_mib": round(mem_e - mem_f, 1),
            "max_abs_fwd": fwd_diff,
            "max_abs_grad": grad_diff,
            "fwd_cosine": round(cos, 8),
            "grad_cosine": round(gcos, 8),
            "nvml_eager": nv_e,
            "nvml_fused": nv_f,
        }
        del gu0, do0
        torch.cuda.empty_cache()
    out["glu_combine_inkling2"] = glu_rows

    # 2. GptOss #267 1-GEMM [gate|up] + 1 bias gather + GluCombine.gptoss.packed vs dual-GEMM
    E, H, M, T = 32, 2880, 2880, 32768
    torch.manual_seed(42)
    x0 = torch.randn((T, H), device=device, dtype=torch.bfloat16) * 0.2
    w_inter = torch.randn((E, H, 2 * M), device=device, dtype=torch.bfloat16) * 0.02
    b_inter = torch.randn((E, 2 * M), device=device, dtype=torch.bfloat16) * 0.02
    do_g = torch.randn((T, M), device=device, dtype=torch.bfloat16) * 0.1
    offs = torch.arange(1, E + 1, device=device, dtype=torch.int32) * (T // E)
    eids = torch.arange(T, device=device, dtype=torch.long) // (T // E)
    wg = w_inter[..., 0::2].contiguous()
    wu = w_inter[..., 1::2].contiguous()
    bg = b_inter[..., 0::2].contiguous()
    bu = b_inter[..., 1::2].contiguous()
    w1g = deinterleave_concat_gate_up(w_inter)
    b1g = deinterleave_concat_gate_up(b_inter)
    glu_gpt = GluCombine.gptoss(1.702, 7.0)

    # Parity
    x_2 = x0.clone().requires_grad_(True)
    wg_p, wu_p = wg.clone().requires_grad_(True), wu.clone().requires_grad_(True)
    bg_p, bu_p = bg.clone().requires_grad_(True), bu.clone().requires_grad_(True)
    g2 = F.grouped_mm(x_2, wg_p, offs=offs) + MoEExpertBiasGather.apply(bg_p, eids)
    u2 = F.grouped_mm(x_2, wu_p, offs=offs) + MoEExpertBiasGather.apply(bu_p, eids)
    y2 = glu_gpt(g2, u2)
    y2.backward(do_g)

    x_1 = x0.clone().requires_grad_(True)
    w1_p, b1_p = w1g.clone().requires_grad_(True), b1g.clone().requires_grad_(True)
    gu1 = F.grouped_mm(x_1, w1_p, offs=offs) + MoEExpertBiasGather.apply(b1_p, eids)
    y1 = glu_gpt.packed(gu1)
    y1.backward(do_g)

    gpt_fwd_diff = float((y1.float() - y2.float()).abs().max().item())
    gpt_gx_diff = float((x_1.grad.float() - x_2.grad.float()).abs().max().item())
    gpt_cos = float(F.cosine_similarity(y1.float().flatten(), y2.float().flatten(), dim=0).item())
    del x_2, wg_p, wu_p, bg_p, bu_p, g2, u2, y2, x_1, w1_p, b1_p, gu1, y1
    torch.cuda.empty_cache()

    def _run_2gemm() -> None:
        xa = x0.detach().requires_grad_(True)
        wga, wua = wg.detach().requires_grad_(True), wu.detach().requires_grad_(True)
        bga, bua = bg.detach().requires_grad_(True), bu.detach().requires_grad_(True)
        ga = F.grouped_mm(xa, wga, offs=offs) + MoEExpertBiasGather.apply(bga, eids)
        ua = F.grouped_mm(xa, wua, offs=offs) + MoEExpertBiasGather.apply(bua, eids)
        glu_gpt(ga, ua).backward(do_g)

    def _run_1gemm() -> None:
        xa = x0.detach().requires_grad_(True)
        wa, ba = w1g.detach().requires_grad_(True), b1g.detach().requires_grad_(True)
        gua = F.grouped_mm(xa, wa, offs=offs) + MoEExpertBiasGather.apply(ba, eids)
        glu_gpt.packed(gua).backward(do_g)

    ms_2g, mem_2g, nv_2g = _cuda_time_ms(_run_2gemm, warmup=5, iters=20)
    ms_1g, mem_1g, nv_1g = _cuda_time_ms(_run_1gemm, warmup=5, iters=20)
    out["gptoss_1gemm_267"] = {
        "shape": {"E": E, "H": H, "M": M, "T": T},
        "dual_gemm_ms": round(ms_2g, 4),
        "single_gemm_ms": round(ms_1g, 4),
        "speedup": round(ms_2g / ms_1g, 3),
        "dual_peak_mib": round(mem_2g, 1),
        "single_peak_mib": round(mem_1g, 1),
        "max_abs_fwd": gpt_fwd_diff,
        "max_abs_grad_x": gpt_gx_diff,
        "fwd_cosine": round(gpt_cos, 8),
        "nvml_dual": nv_2g,
        "nvml_single": nv_1g,
    }
    del x0, w_inter, b_inter, do_g, wg, wu, bg, bu, w1g, b1g, offs, eids
    torch.cuda.empty_cache()

    # 3. FrozenExpertBank 3-pass (fwd + recompute + bwd) uncached vs FrozenBankCache on real HALO Triton dequant
    frozen_res = {}
    for label, qfmt, Eb, Nb, Kb, Tb, passes in (
        ("inkling2_mini_nvfp4_3pass", "nvfp4", 64, 4608, 2304, 8192, 3),
        ("inkling2_mini_nvfp4_6pass_loop", "nvfp4", 64, 4608, 2304, 8192, 6),
        ("inkling2_small_nvfp4_3pass", "nvfp4", 16, 4608, 4608, 8192, 3),
        ("inkling2_mini_mxfp8_3pass", "mxfp8", 64, 4608, 2304, 8192, 3),
    ):
        torch.manual_seed(42)
        if qfmt == "nvfp4":
            data = torch.randint(0, 256, (Eb, Nb, Kb // 2), device=device, dtype=torch.uint8)
            scales = (torch.rand((Eb, Nb, Kb // 16), device=device, dtype=torch.float32) * 0.5 + 0.25).to(torch.float8_e4m3fn)
            gscale = torch.ones((Eb,), device=device, dtype=torch.float32) * 0.25
        else:
            data = (torch.randn((Eb, Nb, Kb), device=device, dtype=torch.float32) * 0.1).to(torch.float8_e4m3fn)
            scales = torch.randint(120, 132, (Eb, Nb, Kb // 32), device=device, dtype=torch.uint8)
            gscale = None
        bank = FrozenExpertBank(qfmt, data, scales, gscale)
        mat_a = torch.randn((Tb, Kb), device=device, dtype=torch.bfloat16) * 0.1
        grad_o = torch.randn((Tb, Nb), device=device, dtype=torch.bfloat16) * 0.1
        offs_b = torch.arange(1, Eb + 1, device=device, dtype=torch.int32) * (Tb // Eb)
        # Warm Triton dequant
        _ = bank.dequantize_linear(0, 1)

        # Parity check: uncached HALO frozen_bank_grouped_mm vs cached
        a_u = mat_a.clone().requires_grad_(True)
        y_u = frozen_bank_grouped_mm(a_u, bank, offs=offs_b)
        y_u.backward(grad_o)

        cache = FrozenBankCache(max_bytes=4 * 1024**3, enabled=True)
        key = BankCacheKey(label, "v0", qfmt, "bf16", True)
        a_c = mat_a.clone().requires_grad_(True)
        w_c = cache.get_or_dequant(key, lambda: bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2))
        y_c = F.grouped_mm(a_c, w_c, offs=offs_b)
        y_c.backward(grad_o)
        out_diff = float((y_c.float() - y_u.float()).abs().max().item())
        grad_diff = float((a_c.grad.float() - a_u.grad.float()).abs().max().item())
        del a_u, y_u, a_c, y_c, w_c
        cache.invalidate()
        torch.cuda.empty_cache()

        # Real 3-pass (fwd + recompute + bwd) comparison with live FrozenBankCache stats
        last_stats = {"hits": 0, "misses": 0, "hit_rate": 0.0}

        def _uncached_exact() -> None:
            from halo.kernels.grouped_mm import grouped_mm_grads

            n_cycles = passes // 3
            for _ in range(n_cycles):
                with torch.no_grad():
                    _ = F.grouped_mm(mat_a, bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2), offs=offs_b)
                    _ = F.grouped_mm(mat_a, bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2), offs=offs_b)
                    _ = grouped_mm_grads(
                        None, bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2), grad_o, offs_b, needs_a=True, needs_b=False
                    )

        def _cached_exact() -> None:
            from halo.kernels.grouped_mm import grouped_mm_grads

            c = FrozenBankCache(max_bytes=4 * 1024**3, enabled=True)
            k = BankCacheKey(label, "v0", qfmt, "bf16", True)
            n_cycles = passes // 3
            for _ in range(n_cycles):
                with torch.no_grad():
                    w1 = c.get_or_dequant(k, lambda: bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2))
                    _ = F.grouped_mm(mat_a, w1, offs=offs_b)
                w2 = c.get_or_dequant(k, lambda: bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2))
                _ = F.grouped_mm(mat_a, w2, offs=offs_b)
                w3 = c.get_or_dequant(k, lambda: bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2))
                _ = grouped_mm_grads(None, w3, grad_o, offs_b, needs_a=True, needs_b=False)
            last_stats["hits"] = c.stats.hits
            last_stats["misses"] = c.stats.misses
            last_stats["hit_rate"] = round(c.stats.hit_rate, 4)

        ms_u, mem_u, nv_u = _cuda_time_ms(_uncached_exact, warmup=3, iters=12)
        ms_c, mem_c, nv_c = _cuda_time_ms(_cached_exact, warmup=3, iters=12)
        # Measure standalone single dequant ms too
        ms_deq, _, _ = _cuda_time_ms(lambda: bank.dequantize_linear(), warmup=5, iters=20)
        frozen_res[label] = {
            "quant_format": qfmt,
            "shape": [Eb, Nb, Kb],
            "tokens": Tb,
            "passes": passes,
            "single_dequant_ms": round(ms_deq, 4),
            "uncached_ms": round(ms_u, 4),
            "cached_ms": round(ms_c, 4),
            "speedup": round(ms_u / ms_c, 3),
            "uncached_peak_mib": round(mem_u, 1),
            "cached_peak_mib": round(mem_c, 1),
            "cache_hits": last_stats["hits"],
            "cache_misses": last_stats["misses"],
            "hit_rate": last_stats["hit_rate"],
            "max_abs_out": out_diff,
            "max_abs_grad": grad_diff,
            "nvml_uncached": nv_u,
            "nvml_cached": nv_c,
        }
        del bank, data, scales, gscale, mat_a, grad_o, offs_b
        torch.cuda.empty_cache()
    out["frozen_bank_cache"] = frozen_res

    # 4. Inkling-2-Mini Softcapped LM Head + CE (8192 x 2304 -> 200058, softcap=30.0)
    from halo.models.head_transform import HeadTransform
    from wc_opti.fused_head import compute_fused_softcap_ce

    S_hd, H_hd, V_hd = 8192, 2304, 200058
    torch.manual_seed(42)
    h_hd = torch.randn((1, S_hd, H_hd), device=device, dtype=torch.bfloat16) * 0.2
    lm_head = torch.nn.Linear(H_hd, V_hd, bias=False, device=device, dtype=torch.bfloat16)
    lm_head.weight.requires_grad_(False)
    labels_hd = torch.randint(0, V_hd, (1, S_hd), device=device, dtype=torch.long)
    labels_hd[:, :2048] = -100  # completion-only mask proxy
    tfm = HeadTransform(softcap=30.0, vocab_size=V_hd)

    # Parity check
    h_e = h_hd.clone().requires_grad_(True)
    logits_e = torch.tanh(lm_head(h_e).float() / 30.0) * 30.0
    loss_e = F.cross_entropy(logits_e[:, :-1, :].reshape(-1, V_hd), labels_hd[:, 1:].reshape(-1), ignore_index=-100)
    loss_e.backward()

    h_f = h_hd.clone().requires_grad_(True)
    loss_f, _ = compute_fused_softcap_ce(lm_head, tfm, h_f, labels_hd)
    loss_f.backward()

    hd_loss_diff = abs(float(loss_f.item()) - float(loss_e.item()))
    hd_grad_diff = float((h_f.grad.float() - h_e.grad.float()).abs().max().item())
    hd_grad_cos = float(F.cosine_similarity(h_f.grad.float().flatten(), h_e.grad.float().flatten(), dim=0).item())
    del h_e, logits_e, loss_e, h_f, loss_f
    torch.cuda.empty_cache()

    def _head_eager() -> None:
        hx = h_hd.detach().requires_grad_(True)
        lg = torch.tanh(lm_head(hx).float() / 30.0) * 30.0
        F.cross_entropy(lg[:, :-1, :].reshape(-1, V_hd), labels_hd[:, 1:].reshape(-1), ignore_index=-100).backward()

    def _head_fused() -> None:
        hx = h_hd.detach().requires_grad_(True)
        lf, _ = compute_fused_softcap_ce(lm_head, tfm, hx, labels_hd)
        lf.backward()

    ms_he, mem_he, nv_he = _cuda_time_ms(_head_eager, warmup=3, iters=10)
    ms_hf, mem_hf, nv_hf = _cuda_time_ms(_head_fused, warmup=3, iters=10)
    out["fused_head_softcap"] = {
        "shape": {"seq": S_hd, "hidden": H_hd, "vocab": V_hd, "softcap": 30.0},
        "eager_ms": round(ms_he, 4),
        "fused_ms": round(ms_hf, 4),
        "speedup": round(ms_he / ms_hf, 3),
        "eager_peak_mib": round(mem_he, 1),
        "fused_peak_mib": round(mem_hf, 1),
        "vram_saved_gib": round((mem_he - mem_hf) / 1024.0, 2),
        "abs_loss_diff": hd_loss_diff,
        "max_abs_grad": hd_grad_diff,
        "grad_cosine": round(hd_grad_cos, 8),
        "nvml_eager": nv_he,
        "nvml_fused": nv_hf,
    }
    del h_hd, lm_head, labels_hd
    torch.cuda.empty_cache()
    return out
