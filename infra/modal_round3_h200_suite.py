# SPDX-License-Identifier: Apache-2.0
"""Round-03 live 1x H200 suite: Row-0 NVFP4 audit, K=1152 cure, 24L P2a, and real Qwen3-4B P3."""
from __future__ import annotations

import gc
import logging
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any


def _ensure_paths(halo_dir: str) -> None:
    for p in (halo_dir, "/opt", "/opt/infra"):
        if p not in sys.path:
            sys.path.insert(0, p)


def _find_cached_snapshot(model_slug_dir: str) -> str | None:
    base = Path("/vol/hf/hub") / model_slug_dir / "snapshots"
    if base.is_dir():
        snaps = sorted(p for p in base.iterdir() if p.is_dir())
        if snaps:
            return str(snaps[-1])
    return None


def _nvml_dict(rep: Any) -> dict[str, Any]:
    j_per_tok = (rep.energy_joules / rep.total_tokens) if rep.total_tokens > 0 else 0.0
    return {
        "nvml_avg_power_w": round(rep.mean_watts, 2),
        "energy_joules": round(rep.energy_joules, 2),
        "joules_per_step": round(rep.joules_per_step, 3),
        "energy_j_per_tok": round(j_per_tok, 6),
        "energy_tok_per_j": round(rep.tokens_per_joule, 3),
        "energy_wh_run": round(rep.energy_joules / 3600.0, 5),
        "sample_count": rep.sample_count,
        "backend": rep.backend,
    }


def _cuda_time_ms(fn: Any, *, warmup: int = 4, iters: int = 12, tokens_per_iter: int = 0) -> tuple[float, float, dict[str, Any]]:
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
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times.append(float(ev0.elapsed_time(ev1)))
    rep = nvml.stop(steps=iters, total_tokens=tokens_per_iter * iters)
    peak_mib = torch.cuda.max_memory_allocated() / (1024.0**2)
    return statistics.median(times), peak_mib, _nvml_dict(rep)


def _load_real_inkling2_banks(snap_dir: str, device: Any, layer_indices: list[int]) -> dict[tuple[int, str], Any]:
    """Load real NVFP4 frozen expert banks directly from cached thinkingmachines/Inkling-2-Mini safetensors."""
    import torch
    from safetensors import safe_open
    from halo.checkpoint.reading import resolve_checkpoint_weights
    from halo.kernels.lowp.frozen_bank import FrozenExpertBank
    from halo.models.moe.family_specs import INKLING2_LOOP

    cw = resolve_checkpoint_weights(snap_dir)
    handles: dict[str, Any] = {}

    def _read(key: str) -> torch.Tensor:
        shard = cw.weight_map[key]
        if shard not in handles:
            handles[shard] = safe_open(cw.path(shard), framework="pt", device=str(device))
        return handles[shard].get_tensor(key)

    slots = {slot.weight: slot for slot in INKLING2_LOOP.frozen_expert_slots}
    gu_slot = slots["gate_up_proj"]
    sample_gu = next(k for k in cw.weight_map if "layers.0." in k and k.endswith(f".{gu_slot.hub_stem}"))
    prefix = sample_gu.split("layers.0.")[0]
    mid = sample_gu.split("layers.0.")[1][: -len(gu_slot.hub_stem)]

    banks: dict[tuple[int, str], FrozenExpertBank] = {}
    for layer in layer_indices:
        for short, weight_name in (("gu", "gate_up_proj"), ("dn", "down_proj")):
            slot = slots[weight_name]
            sc = slot.sidecars
            w_key = f"{prefix}layers.{layer}.{mid}{slot.hub_stem}"
            data = _read(w_key).contiguous()
            scales = _read(f"{w_key}{sc.block_scale}").contiguous()
            gscale = None
            if data.dtype == torch.uint8:
                gscale = _read(f"{w_key}{sc.global_scale}").float()
                if sc.global_denominator is not None and f"{w_key}{sc.global_denominator}" in cw.weight_map:
                    gscale = gscale / _read(f"{w_key}{sc.global_denominator}").float()
                gscale = gscale.contiguous()
            qfmt = "nvfp4" if data.dtype == torch.uint8 else "mxfp8"
            banks[(layer, short)] = FrozenExpertBank(qfmt, data, scales, gscale)
    handles.clear()
    return banks


class _WarningCounter(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "eager path" in msg or "K=1152" in msg:
            self.messages.append(msg)


def run_h200_nvfp4_audit_and_k128(halo_dir: str) -> dict[str, Any]:
    """Live H200: real Inkling-2-Mini NVFP4 row-0 audit, R5 fault suite, K=1152 cure, and 24L P2a."""
    _ensure_paths(halo_dir)
    import torch
    import halo.kernels.lowp.dequant_triton as dq_mod
    import halo.kernels.lowp.frozen_bank as fb_mod
    from halo.kernels.lowp.frozen_bank import FrozenExpertBank
    from wc_opti.frozen_bank_cache import BankCacheKey
    from wc_opti.frozen_bank_k128 import dequantize_bank_k128, supports_fused_dequant_k128
    from wc_opti.frozen_bank_v2 import TwoTierFrozenBankCache
    from wc_opti.quant_row0_audit import audit_nvfp4_bank_row0, audit_quant_linear_row0

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _ = torch.empty((1,), device=device)
    del _

    snap_dir = _find_cached_snapshot("models--thinkingmachines--Inkling-2-Mini")
    if not snap_dir:
        raise RuntimeError("Inkling-2-Mini snapshot missing from /vol/hf/hub")

    # Load ALL 24 layers' real NVFP4 frozen banks directly from Inkling-2-Mini checkpoint (~12.8 GiB)
    real_banks = _load_real_inkling2_banks(snap_dir, device, list(range(24)))
    b_gu0: FrozenExpertBank = real_banks[(0, "gu")]
    b_dn0: FrozenExpertBank = real_banks[(0, "dn")]
    b_dn6: FrozenExpertBank = real_banks[(6, "dn")]
    packed_gib = round(torch.cuda.memory_allocated(device) / (1024.0**3), 3)

    # 1. Live H200 quant_row0_audit on REAL Inkling-2-Mini NVFP4 weights (K=2304 & K=1152) + bit-exact vs stock HALO
    # Audit first 8 experts (full K=1152 / K=2304, full N=2304) so CPU reference compare stays fast & exact
    def _audit_bank(bank: FrozenExpertBank, tile_k: int, n_exp: int = 8) -> dict[str, Any]:
        d, s = bank.data[:n_exp].contiguous(), bank.scales[:n_exp].contiguous()
        g = None if bank.global_scale is None else bank.global_scale[:n_exp].contiguous()
        res = audit_nvfp4_bank_row0(d, s, g, dequantize_bank_k128, quant_format=bank.quant_format, tile_k=tile_k, atol=0.0, rtol=0.0, seed=2026)
        # Also verify bit-exact match of FULL 128-expert CUDA K128 kernel vs stock HALO dequantize_linear()
        orig_sup, orig_dq = fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton
        fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = dq_mod.supports_fused_dequant, dq_mod.dequantize_bank_triton
        try:
            w_stock = bank.dequantize_linear()
        finally:
            fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = orig_sup, orig_dq
        w_k128 = dequantize_bank_k128(bank.data, bank.scales, bank.global_scale, bank.quant_format)
        full_bit_exact = bool(torch.equal(w_stock, w_k128))
        full_max_abs = float((w_stock.float() - w_k128.float()).abs().max().item())
        del w_stock, w_k128
        return {
            "shape": [bank.num_experts, bank.out_features, bank.in_features],
            "quant_format": bank.quant_format,
            "tile_k": tile_k,
            "passed": res.passed,
            "bitwise_deterministic": res.bitwise_deterministic,
            "row0_batch_invariant": res.row0_batch_invariant,
            "row0_singleton_invariant": res.row0_singleton_invariant,
            "all_finite": res.all_finite,
            "row0_ref_max_abs": res.row0_ref_max_abs,
            "boundary_tile_max_abs": res.boundary_tile_max_abs,
            "failure_codes": list(res.failure_codes),
            "full_128e_bit_exact_vs_stock_halo": full_bit_exact,
            "full_128e_max_abs_vs_stock_halo": full_max_abs,
        }

    audit_gu0 = _audit_bank(b_gu0, tile_k=256)
    audit_dn0 = _audit_bank(b_dn0, tile_k=128)
    audit_dn6 = _audit_bank(b_dn6, tile_k=128)

    # 2. Live H200 R5 Fault-Injection Controls (6/6 domain-valid faults on real K=1152 bank)
    nvfp4_dn = next((b for (l, k), b in real_banks.items() if k == "dn" and b.quant_format == "nvfp4"), b_dn0)
    d4, s4 = nvfp4_dn.data[:4].contiguous(), nvfp4_dn.scales[:4].contiguous()
    g4 = None if nvfp4_dn.global_scale is None else nvfp4_dn.global_scale[:4].contiguous()
    qfmt4 = nvfp4_dn.quant_format
    w_ref4 = dequantize_bank_k128(d4, s4, g4, qfmt4)
    ref_lin = lambda x: torch.matmul(x, w_ref4[0].transpose(0, 1))
    r5_faults: dict[str, Any] = {}

    def _f_r0_scale(d, s, g, fmt):
        w = dequantize_bank_k128(d, s, g, fmt).clone()
        w[1, 0, :] = (w[1, 0, :].float() * 1.25).to(w.dtype)
        return w

    def _f_boundary(d, s, g, fmt):
        w = dequantize_bank_k128(d, s, g, fmt).clone()
        w[0, 1, -16:] = (w[0, 1, -16:].float() + 0.5).to(w.dtype)
        return w

    f1 = audit_nvfp4_bank_row0(d4, s4, g4, _f_r0_scale, quant_format=qfmt4, tile_k=128)
    f2 = audit_nvfp4_bank_row0(d4, s4, g4, _f_boundary, quant_format=qfmt4, tile_k=128)
    f3 = audit_quant_linear_row0(lambda x: ref_lin(x) + x.mean() * 0.25, in_features=1152, ref_linear_fn=ref_lin, tile_k=128, dtype=torch.bfloat16, device=device)
    f4 = audit_quant_linear_row0(lambda x: ref_lin(x) + (0.25 if x.shape[0] == 1 else 0.0), in_features=1152, ref_linear_fn=ref_lin, tile_k=128, dtype=torch.bfloat16, device=device)
    _ctr = {"n": 0}
    def _f_nondet(x):
        _ctr["n"] += 1
        return ref_lin(x) + (0.5 if _ctr["n"] % 2 == 0 else 0.0)
    f5 = audit_quant_linear_row0(_f_nondet, in_features=1152, ref_linear_fn=ref_lin, tile_k=128, dtype=torch.bfloat16, device=device)
    def _f_nan(x):
        y = ref_lin(x).clone()
        y[0, 0] = float("nan")
        return y
    f6 = audit_quant_linear_row0(_f_nan, in_features=1152, ref_linear_fn=ref_lin, tile_k=128, dtype=torch.bfloat16, device=device)
    for name, res, expected in (
        ("row0_scale_corrupt", f1, "ROW0_SCALE_PARITY_FAIL"),
        ("boundary_tile_corrupt", f2, "BOUNDARY_TILE_PARITY_FAIL"),
        ("row0_batch_drift", f3, "ROW0_BATCH_DRIFT"),
        ("row0_singleton_drift", f4, "ROW0_SINGLETON_DRIFT"),
        ("non_deterministic", f5, "NON_DETERMINISTIC"),
        ("non_finite_output", f6, "NON_FINITE_OUTPUT"),
    ):
        r5_faults[name] = {"caught": (not res.passed) and (expected in res.failure_codes), "codes": list(res.failure_codes)}
    del w_ref4, d4, s4, g4
    torch.cuda.empty_cache()

    # 3. Live H200 K=1152 Single-Dequant Benchmark: Stock HALO Eager Fallback vs frozen_bank_k128 Triton
    fb_logger = logging.getLogger("halo.kernels.lowp.frozen_bank")
    warn_stock = _WarningCounter()
    fb_mod._eager_cuda_banks_warned.clear()
    fb_logger.addHandler(warn_stock)
    try:
        ms_k1152_eager, mem_k1152_eager, nv_k1152_eager = _cuda_time_ms(lambda: nvfp4_dn.dequantize_linear(), warmup=3, iters=15)
    finally:
        fb_logger.removeHandler(warn_stock)

    # Now patch K128 and measure K=1152 fused Triton (0 eager warnings!)
    orig_sup_fb, orig_dq_fb = fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton
    fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = supports_fused_dequant_k128, dequantize_bank_k128
    warn_k128 = _WarningCounter()
    fb_mod._eager_cuda_banks_warned.clear()
    fb_logger.addHandler(warn_k128)
    try:
        ms_k1152_triton, mem_k1152_triton, nv_k1152_triton = _cuda_time_ms(lambda: nvfp4_dn.dequantize_linear(), warmup=5, iters=25)
        ms_k2304_triton, mem_k2304_triton, nv_k2304_triton = _cuda_time_ms(lambda: b_gu0.dequantize_linear(), warmup=5, iters=25)
    finally:
        fb_logger.removeHandler(warn_k128)
        fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = orig_sup_fb, orig_dq_fb

    # 4. Full 24-Layer REAL Inkling-2-Mini NVFP4 Lifecycle (48 real banks, 288 calls)
    exec_seq = list(range(0, 6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    loop_layers = set(range(6, 18))
    keys = {(l, k): BankCacheKey(f"L{l}.{k}", f"real_{l}_{k}", real_banks[(l, k)].quant_format, "bf16", True) for l in range(24) for k in ("gu", "dn")}

    def _run_24l(use_k128: bool, cache_obj: Any) -> dict[str, Any]:
        orig_s, orig_d = fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton
        if use_k128:
            fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = supports_fused_dequant_k128, dequantize_bank_k128
        deq_calls = 0
        try:
            def _fetch(layer: int, kind: str, phase: str) -> torch.Tensor:
                nonlocal deq_calls
                b = real_banks[(layer, kind)]
                def _do() -> torch.Tensor:
                    nonlocal deq_calls
                    deq_calls += 1
                    return b.dequantize_linear().to(torch.bfloat16).transpose(1, 2)
                if cache_obj is None:
                    return _do()
                return cache_obj.get_or_dequant(keys[(layer, kind)], _do, phase=phase, loop_multiplicity=3 if layer in loop_layers else 1)

            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            from wc_opti.nvml_harness import NvmlTelemetryHarness
            nvml = NvmlTelemetryHarness(sample_hz=20.0)
            nvml.start()
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            with torch.no_grad():
                for layer in exec_seq:
                    _ = _fetch(layer, "gu", "fwd")
                    _ = _fetch(layer, "dn", "fwd")
                for layer in reversed(exec_seq):
                    _ = _fetch(layer, "gu", "recompute")
                    _ = _fetch(layer, "dn", "recompute")
                    _ = _fetch(layer, "dn", "bwd")
                    _ = _fetch(layer, "gu", "bwd")
                    if cache_obj is not None:
                        cache_obj.end_layer_backward()
            ev1.record()
            torch.cuda.synchronize()
            nv_rep = nvml.stop(steps=1, total_tokens=8192)
            wall_ms = float(ev0.elapsed_time(ev1))
            peak_gib = torch.cuda.max_memory_allocated() / (1024.0**3)
            out: dict[str, Any] = {
                "dequant_wall_ms": round(wall_ms, 3),
                "actual_dequants": deq_calls,
                "total_bank_calls": 288,
                "dequant_cut_pct": round((1.0 - deq_calls / 288.0) * 100.0, 2),
                "peak_alloc_gib": round(peak_gib, 3),
                "nvml": _nvml_dict(nv_rep),
            }
            if cache_obj is not None:
                cache_obj.verify_kirchhoff_invariants(require_zero_boundary=True)
                st = cache_obj.stats
                out.update({
                    "tier1_hits": st.tier1_hits,
                    "tier0_hits": st.tier0_hits,
                    "misses": st.misses,
                    "tier1_evictions": st.tier1_evictions,
                    "max_inter_layer_tier0_bytes": st.max_inter_layer_tier0_bytes,
                    "tier1_peak_gib": round(st.tier1_peak_bytes / (1024.0**3), 3),
                })
            return out
        finally:
            fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = orig_s, orig_d

    # Warm kernels once across all present (quant_format, K) variants
    warmed_v: set[tuple[str, int]] = set()
    for b in real_banks.values():
        v = (b.quant_format, b.in_features)
        if v not in warmed_v:
            warmed_v.add(v)
            g1 = None if b.global_scale is None else b.global_scale[:1]
            _ = dequantize_bank_k128(b.data[:1], b.scales[:1], g1, b.quant_format)
    format_counts: dict[str, int] = {}
    for (_, k), b in real_banks.items():
        tag = f"{k}:{b.quant_format}:K{b.in_features}"
        format_counts[tag] = format_counts.get(tag, 0) + 1
    torch.cuda.synchronize()

    s_stock = _run_24l(False, None)
    s_k128_only = _run_24l(True, None)
    c_t0 = TwoTierFrozenBankCache(tier1_budget_bytes=0, tier0_slots=2)
    s_t0_k128 = _run_24l(True, c_t0)
    del c_t0
    torch.cuda.empty_cache()

    c_24g = TwoTierFrozenBankCache(tier1_budget_bytes=24 * 1024**3, tier0_slots=2)
    s_24g_step1 = _run_24l(True, c_24g)
    s_24g_steady = _run_24l(True, c_24g)
    del c_24g, real_banks
    gc.collect()
    torch.cuda.empty_cache()

    base_ms = s_stock["dequant_wall_ms"]
    for entry in (s_stock, s_k128_only, s_t0_k128, s_24g_step1, s_24g_steady):
        entry["speedup_vs_stock_x"] = round(base_ms / entry["dequant_wall_ms"], 3)

    return {
        "schema": "wc-opti-round03-h200-nvfp4-audit-k128/v1",
        "checkpoint": "thinkingmachines/Inkling-2-Mini",
        "real_packed_24l_gib": packed_gib,
        "real_bank_format_counts": format_counts,
        "row0_audits": {"layer0_gate_up_k2304": audit_gu0, "layer0_down_k1152": audit_dn0, "layer6_down_k1152": audit_dn6},
        "r5_fault_injection_gpu": {
            "caught_count": sum(1 for v in r5_faults.values() if v["caught"]),
            "total_faults": len(r5_faults),
            "details": r5_faults,
        },
        "k1152_single_dequant": {
            "shape": [nvfp4_dn.num_experts, nvfp4_dn.out_features, nvfp4_dn.in_features],
            "quant_format": nvfp4_dn.quant_format,
            "stock_eager_ms": round(ms_k1152_eager, 4),
            "k128_triton_ms": round(ms_k1152_triton, 4),
            "speedup_x": round(ms_k1152_eager / ms_k1152_triton, 3),
            "stock_eager_peak_mib": round(mem_k1152_eager, 1),
            "k128_triton_peak_mib": round(mem_k1152_triton, 1),
            "stock_eager_warnings": len(warn_stock.messages),
            "k128_eager_warnings": len(warn_k128.messages),
            "bit_exact_delta0": audit_dn0["full_128e_bit_exact_vs_stock_halo"],
            "nvml_stock_eager": nv_k1152_eager,
            "nvml_k128_triton": nv_k1152_triton,
            "k2304_triton_ref_ms": round(ms_k2304_triton, 4),
        },
        "full_24l_real_nvfp4_lifecycle": {
            "stock_uncached_k256_eager": s_stock,
            "uncached_k128_only": s_k128_only,
            "p2a_tier0_0b_crosslayer_k128": s_t0_k128,
            "p2a_kirchhoff_24g_k128_step1": s_24g_step1,
            "p2a_kirchhoff_24g_k128_steady": s_24g_steady,
        },
    }


def run_h200_qwen3_4b_p3_grpo(halo_dir: str) -> dict[str, Any]:
    """Live H200 opt-hf track: REAL Qwen/Qwen3-4B-Instruct-2507 (36L, V=151936) P3 GrpoTreePlan vs flat."""
    _ensure_paths(halo_dir)
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    from wc_opti.grpo_tree_plan import build_causal_tree_mask, build_single_group_tree_plan

    device = torch.device("cuda:0")
    snap = _find_cached_snapshot("models--Qwen--Qwen3-4B-Instruct-2507")
    model_src = snap if snap else "Qwen/Qwen3-4B-Instruct-2507"
    model = AutoModelForCausalLM.from_pretrained(
        model_src, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=bool(snap)
    ).to(device)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def _selective_logps(logits: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits.float(), dim=-1)
        return log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)

    shapes = [
        {"name": "qwen3_4b_grpo_g8_p512_l328", "G": 8, "P": 512, "L": 328},
        {"name": "qwen3_4b_grpo_g8_p1024_l512", "G": 8, "P": 1024, "L": 512},
    ]
    out_shapes: dict[str, Any] = {}

    for spec in shapes:
        G, P, L = spec["G"], spec["P"], spec["L"]
        gen = torch.Generator(device="cpu").manual_seed(202603 + P)
        prompt = torch.randint(100, 50000, (P,), generator=gen).tolist()
        comps = [torch.randint(100, 50000, (L,), generator=gen).tolist() for _ in range(G)]
        plan = build_single_group_tree_plan(prompt, comps)

        flat_ids = torch.tensor([prompt + c for c in comps], dtype=torch.long, device=device)
        flat_mask = torch.ones_like(flat_ids)
        comp_targets = flat_ids[:, P:]  # [G, L]

        tree_ids = plan.input_ids.to(device).unsqueeze(0)
        tree_pos = plan.position_ids.to(device).unsqueeze(0)
        mask_bool = build_causal_tree_mask(plan).to(device)
        mask_4d = torch.zeros((1, 1, plan.tree_tokens, plan.tree_tokens), dtype=torch.bfloat16, device=device)
        mask_4d.masked_fill_(~mask_bool.unsqueeze(0).unsqueeze(0), torch.finfo(torch.bfloat16).min)
        gather_idx = plan.logit_gather_idx.to(device)
        tree_targets = plan.target_ids.to(device)

        def _flat_step(do_bwd: bool = True) -> torch.Tensor:
            model.zero_grad(set_to_none=True)
            out = model(input_ids=flat_ids, attention_mask=flat_mask, logits_to_keep=L + 1, use_cache=False)
            logits = out.logits[:, :-1, :]  # [G, L, V]
            logps = _selective_logps(logits, comp_targets)
            if do_bwd:
                (-logps.mean()).backward()
            return logps

        def _tree_step(do_bwd: bool = True, custom_ids: torch.Tensor | None = None) -> torch.Tensor:
            model.zero_grad(set_to_none=True)
            ids_in = tree_ids if custom_ids is None else custom_ids
            body = model.model(input_ids=ids_in, position_ids=tree_pos, attention_mask=mask_4d, use_cache=False)
            h_leaf = body.last_hidden_state[0, gather_idx, :]  # [G*L, H]
            logits = model.lm_head(h_leaf)  # [G*L, V]
            logps = _selective_logps(logits, tree_targets).view(G, L)
            if do_bwd:
                (-logps.mean()).backward()
            return logps

        # Exact parity & sibling isolation check (eval / no_grad first)
        with torch.no_grad():
            lp_flat = _flat_step(do_bwd=False)
            lp_tree = _tree_step(do_bwd=False)
            max_abs_logp = float((lp_flat - lp_tree).abs().max().item())
            mean_abs_logp = float((lp_flat - lp_tree).abs().mean().item())
            # Mutate completion c1 tokens and assert c0 logps have EXACT 0.0 drift
            mut_ids = tree_ids.clone()
            c1_st, c1_en = plan.leaf_spans[1]
            mut_ids[0, c1_st:c1_en] = (mut_ids[0, c1_st:c1_en] + 17) % 50000 + 100
            lp_mut = _tree_step(do_bwd=False, custom_ids=mut_ids)
            sibling_c0_drift = float((lp_tree[0] - lp_mut[0]).abs().max().item())
            sibling_c1_drift = float((lp_tree[1] - lp_mut[1]).abs().max().item())

        # Timed fwd+bwd benchmark with 20 Hz NVML
        flat_tok = G * (P + L)
        ms_flat, mem_flat, nv_flat = _cuda_time_ms(lambda: _flat_step(True), warmup=3, iters=10, tokens_per_iter=flat_tok)
        ms_tree, mem_tree, nv_tree = _cuda_time_ms(lambda: _tree_step(True), warmup=3, iters=10, tokens_per_iter=flat_tok)

        out_shapes[spec["name"]] = {
            "G": G, "P": P, "L": L,
            "flat_tokens": plan.flat_tokens,
            "tree_tokens": plan.tree_tokens,
            "token_compression_x": round(plan.compression_ratio, 3),
            "flat_fwd_bwd_ms": round(ms_flat, 3),
            "tree_fwd_bwd_ms": round(ms_tree, 3),
            "speedup_x": round(ms_flat / ms_tree, 3),
            "flat_peak_mib": round(mem_flat, 1),
            "tree_peak_mib": round(mem_tree, 1),
            "vram_saved_mib": round(mem_flat - mem_tree, 1),
            "max_abs_logp_diff_bf16": round(max_abs_logp, 6),
            "mean_abs_logp_diff_bf16": round(mean_abs_logp, 6),
            "sibling_c0_leak": sibling_c0_drift,
            "sibling_c1_mutated_drift": round(sibling_c1_drift, 4),
            "nvml_flat": nv_flat,
            "nvml_tree": nv_tree,
        }

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "schema": "wc-opti-round03-h200-qwen3-4b-p3/v1",
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "track": "opt-hf",
        "shapes": out_shapes,
    }
