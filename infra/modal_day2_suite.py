# SPDX-License-Identifier: Apache-2.0
"""Live Modal Day-2 benchmark suite: 16-vCPU P1 + H200 P2a/P2b/P3 kernel waterfall."""

from __future__ import annotations

import concurrent.futures
import inspect
import json
import multiprocessing
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any


def _ensure_paths(halo_dir: str) -> None:
    for p in (halo_dir, str(Path(halo_dir) / "wc_opti"), "/opt"):
        if p not in sys.path:
            sys.path.insert(0, p)


def _find_cached_inkling2_dir() -> str | None:
    root = Path("/vol/hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots")
    if root.is_dir():
        snaps = sorted(p for p in root.iterdir() if p.is_dir())
        if snaps:
            return str(snaps[-1])
    return None


def _p1_worker_chunk(args: tuple[str, list[Any], str, int, int, int]) -> tuple[bytes, int, int, int, int]:
    """Worker entrypoint for pinned-1T 16-vCPU P1 benchmark (zero Rayon oversubscription)."""
    mode, texts, tok_dir, max_length, batch_size, pack_batch_rows = args
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for p in ("/vol/halo-src", "/opt"):
        if p not in sys.path:
            sys.path.insert(0, p)
    import pyarrow as pa
    from transformers import AutoTokenizer
    from wc_opti.arrow_tok_pack import reference_three_pass_tokenize_pack, tokenize_and_pack_arrow

    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True, use_fast=True)
    if mode == "ref":
        tbl, st = reference_three_pass_tokenize_pack(
            texts, tok, max_length=max_length, append_eos=True, pack_sequences=True, pack_batch_rows=pack_batch_rows
        )
    else:
        tbl, st = tokenize_and_pack_arrow(
            texts, tok, max_length=max_length, batch_size=batch_size, append_eos=True,
            pack_sequences=True, pack_batch_rows=pack_batch_rows,
        )
    sink = pa.BufferOutputStream()
    with pa.ipc.new_stream(sink, tbl.schema) as writer:
        writer.write_table(tbl)
    return sink.getvalue().to_pybytes(), st.kept_rows, st.rejected_rows, st.total_tokens, st.tokenizer_calls


def run_cpu16_p1_and_inspect(halo_dir: str) -> dict[str, Any]:
    """Inspect live HALO/Inkling-2-Mini classes & run real 16-vCPU P1 benchmark."""
    _ensure_paths(halo_dir)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import pyarrow as pa
    from datasets import Dataset
    from scripts.benchmarks.reference.preparation import digest_rows
    from transformers import AutoTokenizer
    from wc_opti.arrow_tok_pack import (
        pinned_worker_env,
        reference_three_pass_tokenize_pack,
        tokenize_and_pack_arrow,
    )

    out: dict[str, Any] = {
        "schema": "wc-opti-day2-cpu16/v1",
        "cpu_count": os.cpu_count(),
        "sched_affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
    }

    # 1. Inspect Inkling-2-Mini config, modeling classes, and HALO hooks/rows
    insp: dict[str, Any] = {}
    model_dir = _find_cached_inkling2_dir()
    insp["model_dir"] = model_dir
    if model_dir and (Path(model_dir) / "config.json").is_file():
        cfg_json = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        insp["model_config"] = cfg_json
    try:
        import transformers.models.inkling2_loop.modeling_inkling2_loop as m_loop

        cls_names = [
            n for n, obj in inspect.getmembers(m_loop, inspect.isclass)
            if obj.__module__ == m_loop.__name__
        ]
        insp["inkling2_loop_classes"] = cls_names
        for target in (
            "Inkling2LoopBlockAttentionResidual",
            "Inkling2LoopMessageGate",
            "Inkling2LoopDecoderLayer",
            "Inkling2LoopTextModel",
            "Inkling2LoopModel",
        ):
            c = getattr(m_loop, target, None)
            if c is not None:
                src_lines = inspect.getsource(c).splitlines()
                insp[f"src_{target}"] = src_lines[:90]
    except Exception as exc:
        insp["inkling2_loop_error"] = f"{type(exc).__name__}: {exc}"

    halo_p = Path(halo_dir)
    for rel in (
        "halo/models/families/inkling2.py",
        "halo/distributed/expert_parallel/families/inkling2.py",
        "halo/kernels/lowp/frozen_bank.py",
        "halo/data/preprocessed/tokenization.py",
    ):
        fp = halo_p / rel
        if fp.is_file():
            insp[f"halo_{rel}"] = fp.read_text(encoding="utf-8").splitlines()[:110]

    rows_yaml = halo_p / "scripts/benchmarks/reference/rows.yaml"
    if rows_yaml.is_file():
        lines = rows_yaml.read_text(encoding="utf-8").splitlines()
        for key in ("inkling2-mini-sft-lora-1gpu", "inkling2-small-data-processing-cpu16"):
            for i, ln in enumerate(lines):
                if key in ln:
                    insp[f"rows_{key}"] = lines[max(0, i - 1) : i + 25]
                    break
    # Check what datasets/files exist in /vol/ref-root
    ref_root = Path("/vol/ref-root")
    if ref_root.is_dir():
        insp["vol_ref_root"] = sorted(str(p.relative_to(ref_root)) for p in ref_root.rglob("*") if p.is_file())[:40]
    out["inspection"] = insp

    # 2. Real 16-vCPU P1 (arrow_tok_pack.py) vs stock 3-pass HALO tokenization + BFD pack
    if not model_dir:
        out["p1_bench"] = {"error": "Inkling-2-Mini tokenizer not found on /vol/hf"}
        return out

    # Build deterministic FineWeb-style corpus (~3.8M tokens across 16,000 rows, 2% rejected)
    rng = random.Random(202604)
    vocab_words = [
        "attention", "residual", "kernel", "transformer", "gradient", "throughput", "memory",
        "quantization", "hopper", "tensor", "routing", "expert", "checkpoint", "packing",
        "benchmark", "schedule", "sequence", "context", "inference", "optimization", "vector",
        "matrix", "compute", "bandwidth", "register", "shared", "fusion", "latency", "epoch",
        "learning", "decoder", "encoder", "projection", "layer", "normalization", "softmax",
        "activation", "parallel", "distributed", "pipeline", "compiler", "triton", "arrow",
        "buffer", "stream", "cache", "prefix", "completion", "reward", "policy", "verifiable",
        "theorem", "proof", "invariant", "budget", "energy", "power", "scaling", "accuracy",
        "deterministic", "reproducible", "baseline", "ablation", "speedup",
    ]
    n_docs_16 = 16_000
    docs_16: list[str | None] = []
    for i in range(n_docs_16):
        if i % 100 == 0:
            docs_16.append("")
        elif i % 100 == 50:
            docs_16.append(None)
        else:
            n_words = rng.randint(60, 260)
            docs_16.append(" ".join(rng.choices(vocab_words, k=n_words)))

    n_docs_1t = 4_000
    docs_1t = docs_16[:n_docs_1t]
    max_length = 4096
    pack_batch_rows = 1000

    # 2a. Pinned 1T comparison (TOKENIZERS_PARALLELISM=false, RAYON_NUM_THREADS=1)
    os.environ.update(pinned_worker_env())
    tok_1t = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)

    # Warmup small slice
    _ = tokenize_and_pack_arrow(docs_1t[:64], tok_1t, max_length=max_length, batch_size=64)

    t_ref_1t, t_opt_1t = [], []
    ref_tbl_1t = opt_tbl_1t = None
    ref_st_1t = opt_st_1t = None
    for _ in range(3):
        t0 = time.perf_counter()
        ref_tbl_1t, ref_st_1t = reference_three_pass_tokenize_pack(
            docs_1t, tok_1t, max_length=max_length, append_eos=True, pack_sequences=True, pack_batch_rows=pack_batch_rows
        )
        t_ref_1t.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        opt_tbl_1t, opt_st_1t = tokenize_and_pack_arrow(
            docs_1t, tok_1t, max_length=max_length, batch_size=2048, append_eos=True,
            pack_sequences=True, pack_batch_rows=pack_batch_rows,
        )
        t_opt_1t.append(time.perf_counter() - t0)

    dig_ref_1t = digest_rows(Dataset(ref_tbl_1t), ("input_ids", "seq_lengths"))
    dig_opt_1t = digest_rows(Dataset(opt_tbl_1t), ("input_ids", "seq_lengths"))
    med_ref_1t, med_opt_1t = statistics.median(t_ref_1t), statistics.median(t_opt_1t)

    # 2b. Real 16-worker multiprocessing (num_proc=16, pinned 1T/worker, exact 16-shard parity)
    n_workers = min(16, out["sched_affinity"] or 16)
    shard_size = (n_docs_16 + n_workers - 1) // n_workers
    shards = [docs_16[i * shard_size : (i + 1) * shard_size] for i in range(n_workers)]
    shards = [s for s in shards if s]
    ctx = multiprocessing.get_context("spawn")

    def _run_mp(mode: str) -> tuple[pa.Table, float, int, int, int, int]:
        t0 = time.perf_counter()
        tasks = [(mode, sh, model_dir, max_length, 2048, pack_batch_rows) for sh in shards]
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(shards), mp_context=ctx) as ex:
            res = list(ex.map(_p1_worker_chunk, tasks))
        tables = []
        kept = rej = toks = calls = 0
        for raw_ipc, k, r, tk, cl in res:
            with pa.ipc.open_stream(raw_ipc) as reader:
                tables.append(reader.read_all())
            kept += k
            rej += r
            toks += tk
            calls += cl
        combined = pa.concat_tables(tables)
        return combined, time.perf_counter() - t0, kept, rej, toks, calls

    # Warm pool once with tiny shard
    ref_mp_times, opt_mp_times = [], []
    ref_mp_tbl = opt_mp_tbl = None
    ref_mp_meta = opt_mp_meta = (0, 0, 0, 0)
    for _ in range(3):
        ref_mp_tbl, dt_r, *ref_mp_meta = _run_mp("ref")
        ref_mp_times.append(dt_r)
        opt_mp_tbl, dt_o, *opt_mp_meta = _run_mp("opt")
        opt_mp_times.append(dt_o)

    dig_ref_mp = digest_rows(Dataset(ref_mp_tbl), ("input_ids", "seq_lengths"))
    dig_opt_mp = digest_rows(Dataset(opt_mp_tbl), ("input_ids", "seq_lengths"))
    med_ref_mp, med_opt_mp = statistics.median(ref_mp_times), statistics.median(opt_mp_times)

    # 2c. Stock HuggingFace datasets.Dataset.map(batched=False, num_proc=16) + filter + _pack_bfd vs P1 16-worker
    # Also measure single-process Rayon 16T (TOKENIZERS_PARALLELISM=true) in a fresh spawned subprocess
    import subprocess
    rayon_script = (
        "import os, time, json, sys; "
        "os.environ['TOKENIZERS_PARALLELISM']='true'; "
        f"os.environ['RAYON_NUM_THREADS']='{n_workers}'; "
        "sys.path.insert(0, '/vol/halo-src'); sys.path.insert(0, '/opt'); "
        "import random; from transformers import AutoTokenizer; "
        "from wc_opti.arrow_tok_pack import tokenize_and_pack_arrow; "
        f"tok = AutoTokenizer.from_pretrained({model_dir!r}, local_files_only=True, use_fast=True); "
        f"rng = random.Random(202604); vocab = {vocab_words!r}; "
        f"docs = ['' if i%100==0 else (None if i%100==50 else ' '.join(rng.choices(vocab, k=rng.randint(60,260)))) for i in range({n_docs_16})]; "
        "t0 = time.perf_counter(); tbl, st = tokenize_and_pack_arrow(docs, tok, max_length=4096, batch_size=2048); dt = time.perf_counter()-t0; "
        "print(json.dumps({'wall_s': round(dt, 4), 'rows_per_s': round(len(docs)/dt, 1), 'mtok_per_s': round(st.total_tokens/dt/1e6, 3), 'tokens': st.total_tokens, 'calls': st.tokenizer_calls}))"
    )
    rayon_proc = subprocess.run([sys.executable, "-B", "-c", rayon_script], capture_output=True, text=True, check=False)
    rayon_res = json.loads(rayon_proc.stdout.strip()) if rayon_proc.returncode == 0 and rayon_proc.stdout.strip() else {"error": rayon_proc.stderr[-300:]}

    out["p1_bench"] = {
        "tokenizer": "thinkingmachines/Inkling-2-Mini (fast Rust)",
        "max_length": max_length,
        "pack_batch_rows": pack_batch_rows,
        "pinned_1t": {
            "n_docs": n_docs_1t,
            "kept_rows": opt_st_1t.kept_rows if opt_st_1t else 0,
            "rejected_rows": opt_st_1t.rejected_rows if opt_st_1t else 0,
            "total_tokens": opt_st_1t.total_tokens if opt_st_1t else 0,
            "ref_calls": ref_st_1t.tokenizer_calls if ref_st_1t else 0,
            "opt_calls": opt_st_1t.tokenizer_calls if opt_st_1t else 0,
            "ref_median_s": round(med_ref_1t, 4),
            "opt_median_s": round(med_opt_1t, 4),
            "speedup_x": round(med_ref_1t / med_opt_1t, 3),
            "ref_rows_per_s": round(n_docs_1t / med_ref_1t, 1),
            "opt_rows_per_s": round(n_docs_1t / med_opt_1t, 1),
            "opt_mtok_per_s": round((opt_st_1t.total_tokens if opt_st_1t else 0) / med_opt_1t / 1e6, 3),
            "digest_bit_exact": dig_ref_1t["content_sha256"] == dig_opt_1t["content_sha256"],
            "content_sha256": dig_opt_1t["content_sha256"],
        },
        "mp_16_workers_pinned_1t": {
            "workers": len(shards),
            "n_docs": n_docs_16,
            "kept_rows": opt_mp_meta[0],
            "rejected_rows": opt_mp_meta[1],
            "total_tokens": opt_mp_meta[2],
            "ref_calls": ref_mp_meta[3],
            "opt_calls": opt_mp_meta[3],
            "ref_median_s": round(med_ref_mp, 4),
            "opt_median_s": round(med_opt_mp, 4),
            "speedup_x": round(med_ref_mp / med_opt_mp, 3),
            "ref_rows_per_s": round(n_docs_16 / med_ref_mp, 1),
            "opt_rows_per_s": round(n_docs_16 / med_opt_mp, 1),
            "opt_mtok_per_s": round(opt_mp_meta[2] / med_opt_mp / 1e6, 3),
            "digest_bit_exact": dig_ref_mp["content_sha256"] == dig_opt_mp["content_sha256"],
            "content_sha256": dig_opt_mp["content_sha256"],
        },
        "rayon_16t_single_proc": rayon_res,
    }
    return out


def _cuda_time_ms(fn: Any, *, warmup: int = 4, iters: int = 12) -> tuple[float, float, dict[str, Any]]:
    import torch
    from wc_opti.nvml_harness import NvmlTelemetryHarness

    dev = torch.device("cuda:0")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    nvml = NvmlTelemetryHarness(sample_hz=20.0)
    nvml.start()
    times: list[float] = []
    for _ in range(iters):
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize(dev)
        times.append(ev0.elapsed_time(ev1))
    rep = nvml.stop(steps=iters, total_tokens=0)
    peak_mib = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
    return statistics.median(times), peak_mib, {
        "mean_watts": round(rep.mean_watts, 2),
        "joules_per_iter": round(rep.joules_per_step, 4),
        "sample_count": rep.sample_count,
        "backend": rep.backend,
    }


def _bench_p2a_frozen_v2(device: Any) -> dict[str, Any]:
    """Live H200 P2a TwoTierFrozenBankCache vs Uncached & Day-1 LRU on real HALO NVFP4 banks."""
    import gc
    import torch
    import torch.nn.functional as F
    from halo.kernels.grouped_mm import grouped_mm_grads
    from halo.kernels.lowp.frozen_bank import FrozenExpertBank
    from wc_opti.frozen_bank_cache import BankCacheKey, FrozenBankCache
    from wc_opti.frozen_bank_v2 import TwoTierFrozenBankCache

    res: dict[str, Any] = {}

    def _make_nvfp4_bank(E: int, N: int, K: int, seed: int) -> FrozenExpertBank:
        gen = torch.Generator(device=device).manual_seed(seed)
        data = torch.randint(0, 256, (E, N, K // 2), generator=gen, device=device, dtype=torch.uint8)
        scales = (torch.rand((E, N, K // 16), generator=gen, device=device, dtype=torch.float32) * 0.5 + 0.25).to(torch.float8_e4m3fn)
        gscale = torch.ones((E,), device=device, dtype=torch.float32) * 0.25
        return FrozenExpertBank("nvfp4", data, scales, gscale)

    # 1. Single-bank 9-pass looped (3x fwd + 3x recompute + 3x bwd) exact Inkling-2-Mini gate_up [128, 2304, 2304]
    E, N, K, T = 128, 2304, 2304, 8192
    bank = _make_nvfp4_bank(E, N, K, 42)
    mat_a = torch.randn((T, K), device=device, dtype=torch.bfloat16) * 0.1
    grad_o = torch.randn((T, N), device=device, dtype=torch.bfloat16) * 0.1
    offs = torch.arange(1, E + 1, device=device, dtype=torch.int32) * (T // E)
    _ = bank.dequantize_linear(0, 1)

    # Exact bit-parity check
    w_ref = bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2)
    y_ref = F.grouped_mm(mat_a, w_ref, offs=offs)
    ga_ref, _ = grouped_mm_grads(None, w_ref, grad_o, offs, needs_a=True, needs_b=False)
    c2_chk = TwoTierFrozenBankCache(tier1_budget_bytes=4 * 1024**3, tier0_slots=2)
    k_chk = BankCacheKey("mini_gu", "v0", "nvfp4", "bf16", True)
    w_c2 = c2_chk.get_or_dequant(k_chk, lambda: bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2), phase="fwd", loop_multiplicity=3)
    w_c2_hit = c2_chk.get_or_dequant(k_chk, lambda: bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2), phase="bwd", loop_multiplicity=3)
    y_c2 = F.grouped_mm(mat_a, w_c2_hit, offs=offs)
    ga_c2, _ = grouped_mm_grads(None, w_c2_hit, grad_o, offs, needs_a=True, needs_b=False)
    out_diff = float((y_c2.float() - y_ref.float()).abs().max().item())
    grad_diff = float((ga_c2.float() - ga_ref.float()).abs().max().item())
    del w_ref, y_ref, ga_ref, w_c2, w_c2_hit, y_c2, ga_c2, c2_chk
    torch.cuda.empty_cache()

    def _run_9pass_uncached() -> None:
        with torch.no_grad():
            for _ in range(3):
                _ = F.grouped_mm(mat_a, bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2), offs=offs)
            for _ in range(3):
                _ = F.grouped_mm(mat_a, bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2), offs=offs)
                _ = grouped_mm_grads(None, bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2), grad_o, offs, needs_a=True, needs_b=False)

    def _run_9pass_v2() -> None:
        c = TwoTierFrozenBankCache(tier1_budget_bytes=4 * 1024**3, tier0_slots=2)
        k = BankCacheKey("mini_gu", "v0", "nvfp4", "bf16", True)
        with torch.no_grad():
            for _ in range(3):
                w = c.get_or_dequant(k, lambda: bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2), phase="fwd", loop_multiplicity=3)
                _ = F.grouped_mm(mat_a, w, offs=offs)
            for _ in range(3):
                w = c.get_or_dequant(k, lambda: bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2), phase="recompute", loop_multiplicity=3)
                _ = F.grouped_mm(mat_a, w, offs=offs)
                w = c.get_or_dequant(k, lambda: bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2), phase="bwd", loop_multiplicity=3)
                _ = grouped_mm_grads(None, w, grad_o, offs, needs_a=True, needs_b=False)

    ms_deq, _, _ = _cuda_time_ms(lambda: bank.dequantize_linear(), warmup=4, iters=15)
    ms_9u, mem_9u, nv_9u = _cuda_time_ms(_run_9pass_uncached, warmup=2, iters=8)
    ms_9v2, mem_9v2, nv_9v2 = _cuda_time_ms(_run_9pass_v2, warmup=2, iters=8)
    res["single_bank_9pass_inkling2_mini"] = {
        "shape": [E, N, K],
        "tokens": T,
        "single_dequant_ms": round(ms_deq, 4),
        "uncached_9pass_ms": round(ms_9u, 4),
        "v2_kirchhoff_9pass_ms": round(ms_9v2, 4),
        "speedup_x": round(ms_9u / ms_9v2, 3),
        "ms_saved": round(ms_9u - ms_9v2, 4),
        "uncached_peak_mib": round(mem_9u, 1),
        "v2_peak_mib": round(mem_9v2, 1),
        "max_abs_out": out_diff,
        "max_abs_grad": grad_diff,
        "nvml_uncached": nv_9u,
        "nvml_v2": nv_9v2,
    }
    del bank, mat_a, grad_o, offs
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Full 24-layer Inkling-2-Mini NVFP4 lifecycle (L0..5 m=1, L6..17 3x loop m=3, L18..23 m=1; 288 calls)
    # Build 48 real NVFP4 banks (24 layers x gate_up [128,2304,2304] + down [128,2304,1152], ~12.8 GiB packed)
    banks: dict[tuple[int, str], tuple[FrozenExpertBank, BankCacheKey]] = {}
    loop_layers = set(range(6, 18))
    exec_seq = list(range(0, 6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    for layer in range(24):
        b_gu = _make_nvfp4_bank(128, 2304, 2304, 100 + layer * 2)
        b_dn = _make_nvfp4_bank(128, 2304, 1152, 101 + layer * 2)
        banks[(layer, "gu")] = (b_gu, BankCacheKey(f"L{layer}.gu", f"d{layer}a", "nvfp4", "bf16", True))
        banks[(layer, "dn")] = (b_dn, BankCacheKey(f"L{layer}.dn", f"d{layer}b", "nvfp4", "bf16", True))
    torch.cuda.synchronize(device)
    base_packed_gib = torch.cuda.memory_allocated(device) / (1024**3)

    def _run_24l_schedule(policy: str, persistent_cache: Any = None) -> dict[str, Any]:
        deq_count = 0
        if policy == "uncached":
            cache_obj = None
        elif policy == "day1_lru_16g":
            cache_obj = FrozenBankCache(max_bytes=16 * 1024**3, enabled=True)
        elif policy == "day2_v2_16g":
            cache_obj = TwoTierFrozenBankCache(tier1_budget_bytes=16 * 1024**3, tier0_slots=2)
        elif policy == "day2_v2_24g":
            cache_obj = persistent_cache if persistent_cache is not None else TwoTierFrozenBankCache(tier1_budget_bytes=24 * 1024**3, tier0_slots=2)
        else:
            raise ValueError(policy)

        def _get(layer: int, kind: str, phase: str) -> torch.Tensor:
            nonlocal deq_count
            b, k = banks[(layer, kind)]
            def _do() -> torch.Tensor:
                nonlocal deq_count
                deq_count += 1
                return b.dequantize_linear().to(torch.bfloat16).transpose(1, 2)
            if cache_obj is None:
                return _do()
            if isinstance(cache_obj, FrozenBankCache):
                return cache_obj.get_or_dequant(k, _do)
            mult = 3 if layer in loop_layers else 1
            return cache_obj.get_or_dequant(k, _do, phase=phase, loop_multiplicity=mult)

        t0_pre = cache_obj.stats.tier0_hits if isinstance(cache_obj, TwoTierFrozenBankCache) else 0
        t1_pre = cache_obj.stats.tier1_hits if isinstance(cache_obj, TwoTierFrozenBankCache) else 0
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        with torch.no_grad():
            for layer in exec_seq:
                _ = _get(layer, "gu", "fwd")
                _ = _get(layer, "dn", "fwd")
            for layer in reversed(exec_seq):
                _ = _get(layer, "gu", "recompute")
                _ = _get(layer, "dn", "recompute")
                _ = _get(layer, "dn", "bwd")
                _ = _get(layer, "gu", "bwd")
                if isinstance(cache_obj, TwoTierFrozenBankCache):
                    cache_obj.end_layer_backward()
        ev1.record()
        torch.cuda.synchronize(device)
        ms = ev0.elapsed_time(ev1)
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        extra: dict[str, Any] = {
            "dequant_ms": round(ms, 3),
            "total_calls": 288,
            "actual_dequants": deq_count,
            "dequant_reduction_pct": round((1.0 - deq_count / 288.0) * 100.0, 2),
            "peak_total_gib": round(peak_gib, 3),
            "cache_overhead_gib": round(max(peak_gib - base_packed_gib, 0.0), 3),
        }
        if isinstance(cache_obj, FrozenBankCache):
            extra["hits"] = cache_obj.stats.hits
            extra["evictions"] = cache_obj.stats.evictions
        elif isinstance(cache_obj, TwoTierFrozenBankCache):
            cache_obj.verify_kirchhoff_invariants(require_zero_boundary=True)
            extra["tier0_hits"] = cache_obj.stats.tier0_hits - t0_pre
            extra["tier1_hits"] = cache_obj.stats.tier1_hits - t1_pre
            extra["tier1_evictions"] = cache_obj.stats.tier1_evictions
            extra["max_inter_layer_tier0_bytes"] = cache_obj.stats.max_inter_layer_tier0_bytes
            extra["tier1_peak_gib"] = round(cache_obj.stats.tier1_peak_bytes / (1024**3), 3)
        if persistent_cache is None:
            del cache_obj
            gc.collect()
            torch.cuda.empty_cache()
        return extra

    # Warm once
    _ = _run_24l_schedule("uncached")
    u_runs = [_run_24l_schedule("uncached") for _ in range(3)]
    u_med = sorted(u_runs, key=lambda r: r["dequant_ms"])[1]

    d1_16 = _run_24l_schedule("day1_lru_16g")
    d2_16 = _run_24l_schedule("day2_v2_16g")
    p_cache = TwoTierFrozenBankCache(tier1_budget_bytes=24 * 1024**3, tier0_slots=2)
    d2_24_s1 = _run_24l_schedule("day2_v2_24g", persistent_cache=p_cache)
    d2_24_s2 = _run_24l_schedule("day2_v2_24g", persistent_cache=p_cache)
    del p_cache
    gc.collect()
    torch.cuda.empty_cache()

    base_ms = u_med["dequant_ms"]
    for item in (u_med, d1_16, d2_16, d2_24_s1, d2_24_s2):
        item["speedup_vs_uncached"] = round(base_ms / item["dequant_ms"], 3)
        item["ms_saved_vs_uncached"] = round(base_ms - item["dequant_ms"], 3)

    res["full_24l_inkling2_mini_kirchhoff"] = {
        "base_packed_nvfp4_gib": round(base_packed_gib, 3),
        "uncached": u_med,
        "day1_lru_16g": d1_16,
        "day2_v2_16g": d2_16,
        "day2_v2_24g_step1": d2_24_s1,
        "day2_v2_24g_steady_step2": d2_24_s2,
        "delta_exact_parity": out_diff == 0.0 and grad_diff == 0.0,
    }
    del banks
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _bench_p2b_tiled_attnres(device: Any) -> dict[str, Any]:
    """Live H200 P2b Triton AttnRes & MsgGate speedup, VRAM savings, and exact parity."""
    import gc
    import torch
    import torch.nn.functional as F
    from wc_opti.tiled_attnres import (
        attnres_eager,
        fused_msg_gate_combine,
        msg_gate_combine_eager,
        tiled_attnres,
    )

    out: dict[str, Any] = {"attnres": {}, "msggate": {}, "edge_cases": {}}
    H = 2304

    # Edge-case parity: K_prev=0 (layer 0) and weighted RMSNorm (nw != None)
    torch.manual_seed(7)
    b0 = torch.empty((1, 1024, 0, H), device=device, dtype=torch.bfloat16)
    p0 = torch.randn((1, 1024, H), device=device, dtype=torch.bfloat16)
    q0 = torch.randn((1, H), device=device, dtype=torch.float32)
    dy0 = torch.randn((1, 1024, 1, H), device=device, dtype=torch.float32)
    pr, qr = p0.clone().requires_grad_(True), q0.clone().requires_grad_(True)
    yr = attnres_eager(b0, pr, qr, None, eps=1e-6, out_dtype=torch.float32)
    yr.backward(dy0)
    po, qo = p0.clone().requires_grad_(True), q0.clone().requires_grad_(True)
    yo = tiled_attnres(b0, po, qo, None, eps=1e-6, out_dtype=torch.float32)
    yo.backward(dy0)
    out["edge_cases"]["k_prev_0_N1024"] = {
        "max_abs_fwd": float((yo - yr).abs().max().item()),
        "max_abs_dp": float((po.grad.float() - pr.grad.float()).abs().max().item()),
        "max_abs_dq": float((qo.grad.float() - qr.grad.float()).abs().max().item()),
    }
    del b0, p0, q0, dy0, pr, qr, yr, po, qo, yo

    # Weighted RMSNorm (nw != None, full grads) at N=4096, K_prev=5, Q=4
    bw = torch.randn((1, 4096, 5, H), device=device, dtype=torch.float32) * 0.5
    pw = torch.randn((1, 4096, H), device=device, dtype=torch.float32) * 0.5
    qw = torch.randn((4, H), device=device, dtype=torch.float32) * 0.2
    nww = torch.randn((H,), device=device, dtype=torch.float32) + 1.0
    dyw = torch.randn((1, 4096, 4, H), device=device, dtype=torch.float32) * 0.1
    b1, p1, q1, nw1 = [t.clone().requires_grad_(True) for t in (bw, pw, qw, nww)]
    yr = attnres_eager(b1, p1, q1, nw1, eps=1e-6, out_dtype=torch.float32)
    yr.backward(dyw)
    b2, p2, q2, nw2 = [t.clone().requires_grad_(True) for t in (bw, pw, qw, nww)]
    yo = tiled_attnres(b2, p2, q2, nw2, eps=1e-6, out_dtype=torch.float32)
    yo.backward(dyw)
    out["edge_cases"]["weighted_fp32_N4096_K6_Q4"] = {
        "max_abs_fwd": float((yo - yr).abs().max().item()),
        "max_abs_db": float((b2.grad - b1.grad).abs().max().item()),
        "max_abs_dp": float((p2.grad - p1.grad).abs().max().item()),
        "max_abs_dq": float((q2.grad - q1.grad).abs().max().item()),
        "max_abs_dnw": float((nw2.grad - nw1.grad).abs().max().item()),
        "rel_dq": float((q2.grad - q1.grad).abs().max().item() / max(q1.grad.abs().max().item(), 1e-8)),
        "rel_dnw": float((nw2.grad - nw1.grad).abs().max().item() / max(nw1.grad.abs().max().item(), 1e-8)),
    }
    del bw, pw, qw, nww, dyw, b1, p1, q1, nw1, yr, b2, p2, q2, nw2, yo
    gc.collect()
    torch.cuda.empty_cache()

    # Main Inkling-2-Mini AttnRes sweep: N in (1024, 8192, 12800), BlockAR (K=5, Q=1) & MsgAR (K=4, Q=4)
    for label, N, K_prev, Q, q_grad in (
        ("block_ar_1024_lora", 1024, 4, 1, False),
        ("block_ar_8192_lora", 8192, 4, 1, False),
        ("block_ar_12800_lora", 12800, 4, 1, False),
        ("msg_ar_1024_lora", 1024, 3, 4, False),
        ("msg_ar_8192_lora", 8192, 3, 4, False),
        ("msg_ar_8192_full", 8192, 3, 4, True),
        ("msg_ar_12800_lora", 12800, 3, 4, False),
    ):
        torch.manual_seed(42)
        b = torch.randn((1, N, K_prev, H), device=device, dtype=torch.bfloat16) * 0.5
        p = torch.randn((1, N, H), device=device, dtype=torch.bfloat16) * 0.5
        q = torch.randn((Q, H), device=device, dtype=torch.float32) * 0.2
        dy = torch.randn((1, N, Q, H), device=device, dtype=torch.float32) * 0.1

        # Parity check
        br, pr, qr = b.clone().requires_grad_(True), p.clone().requires_grad_(True), q.clone().requires_grad_(q_grad)
        yr = attnres_eager(br, pr, qr, None, eps=1e-6, out_dtype=torch.float32)
        yr.backward(dy)
        bo, po, qo = b.clone().requires_grad_(True), p.clone().requires_grad_(True), q.clone().requires_grad_(q_grad)
        yo = tiled_attnres(bo, po, qo, None, eps=1e-6, out_dtype=torch.float32)
        yo.backward(dy)
        dfwd = float((yo - yr).abs().max().item())
        ddb = float((bo.grad.float() - br.grad.float()).abs().max().item())
        ddp = float((po.grad.float() - pr.grad.float()).abs().max().item())
        ddq = float((qo.grad.float() - qr.grad.float()).abs().max().item()) if q_grad else 0.0
        cos_f = float(F.cosine_similarity(yo.flatten(), yr.flatten(), dim=0).item())
        cos_b = float(F.cosine_similarity(bo.grad.float().flatten(), br.grad.float().flatten(), dim=0).item())
        del br, pr, qr, yr, bo, po, qo, yo
        torch.cuda.empty_cache()

        def _eager() -> None:
            bx, px, qx = b.detach().requires_grad_(True), p.detach().requires_grad_(True), q.detach().requires_grad_(q_grad)
            attnres_eager(bx, px, qx, None, eps=1e-6, out_dtype=torch.float32).backward(dy)

        def _triton() -> None:
            bx, px, qx = b.detach().requires_grad_(True), p.detach().requires_grad_(True), q.detach().requires_grad_(q_grad)
            tiled_attnres(bx, px, qx, None, eps=1e-6, out_dtype=torch.float32).backward(dy)

        ms_e, mem_e, nv_e = _cuda_time_ms(_eager, warmup=5, iters=20)
        ms_t, mem_t, nv_t = _cuda_time_ms(_triton, warmup=5, iters=20)
        base_mib = (b.nbytes + p.nbytes + q.nbytes + dy.nbytes) / (1024 * 1024)
        out["attnres"][label] = {
            "N": N, "K": K_prev + 1, "Q": Q, "H": H, "q_grad": q_grad,
            "eager_ms": round(ms_e, 4),
            "triton_ms": round(ms_t, 4),
            "speedup_x": round(ms_e / ms_t, 3),
            "eager_peak_mib": round(mem_e, 1),
            "triton_peak_mib": round(mem_t, 1),
            "eager_extra_mib": round(max(mem_e - base_mib, 0.0), 1),
            "triton_extra_mib": round(max(mem_t - base_mib, 0.0), 1),
            "vram_saved_mib": round(mem_e - mem_t, 1),
            "vram_extra_cut_x": round(max(mem_e - base_mib, 0.1) / max(mem_t - base_mib, 0.1), 2),
            "max_abs_fwd": dfwd,
            "max_abs_db": ddb,
            "max_abs_dp": ddp,
            "max_abs_dq": ddq,
            "fwd_cos": round(cos_f, 8),
            "bwd_cos": round(cos_b, 8),
        }
        del b, p, q, dy
        torch.cuda.empty_cache()

    # MessageGate combine sweep: N in (1024, 8192, 12800), H=2304, FP32 (matching halo inkling2.py)
    for N in (1024, 8192, 12800):
        torch.manual_seed(42)
        h = torch.randn((1, N, H), device=device, dtype=torch.float32) * 0.5
        m = torch.randn((1, N, H), device=device, dtype=torch.float32) * 0.5
        fg = torch.randn((1, N, H), device=device, dtype=torch.float32) * 0.5
        mg = torch.randn((1, N, H), device=device, dtype=torch.float32) * 0.5
        do = torch.randn((1, N, H), device=device, dtype=torch.float32) * 0.1

        hr, mr, fgr, mgr = [t.clone().requires_grad_(True) for t in (h, m, fg, mg)]
        yr = msg_gate_combine_eager(hr, mr, fgr, mgr, out_dtype=torch.float32)
        yr.backward(do)
        ho, mo, fgo, mgo = [t.clone().requires_grad_(True) for t in (h, m, fg, mg)]
        yo = fused_msg_gate_combine(ho, mo, fgo, mgo, out_dtype=torch.float32)
        yo.backward(do)
        dfwd = float((yo - yr).abs().max().item())
        dbwd = max(float((a.grad - b.grad).abs().max().item()) for a, b in ((ho, hr), (mo, mr), (fgo, fgr), (mgo, mgr)))
        del hr, mr, fgr, mgr, yr, ho, mo, fgo, mgo, yo
        torch.cuda.empty_cache()

        def _mg_eager() -> None:
            hx, mx, fx, gx = [t.detach().requires_grad_(True) for t in (h, m, fg, mg)]
            msg_gate_combine_eager(hx, mx, fx, gx, out_dtype=torch.float32).backward(do)

        def _mg_triton() -> None:
            hx, mx, fx, gx = [t.detach().requires_grad_(True) for t in (h, m, fg, mg)]
            fused_msg_gate_combine(hx, mx, fx, gx, out_dtype=torch.float32).backward(do)

        ms_e, mem_e, _ = _cuda_time_ms(_mg_eager, warmup=5, iters=20)
        ms_t, mem_t, _ = _cuda_time_ms(_mg_triton, warmup=5, iters=20)
        out["msggate"][f"N{N}_H{H}"] = {
            "N": N, "H": H,
            "eager_ms": round(ms_e, 4),
            "triton_ms": round(ms_t, 4),
            "speedup_x": round(ms_e / ms_t, 3),
            "eager_peak_mib": round(mem_e, 1),
            "triton_peak_mib": round(mem_t, 1),
            "vram_saved_mib": round(mem_e - mem_t, 1),
            "max_abs_fwd": dfwd,
            "max_abs_bwd": dbwd,
        }
        del h, m, fg, mg, do
        torch.cuda.empty_cache()
    return out


def _bench_p3_grpo_tree(device: Any) -> dict[str, Any]:
    """Live H200 P3 GrpoTreePlan (G=8, P=1024, L=512) forward+logprob speedup, VRAM & 0.0 leak."""
    import gc
    import torch
    import torch.nn.functional as F
    from wc_opti.grpo_tree_plan import (
        build_single_group_tree_plan,
        score_completion_logprobs_tree,
        tree_causal_attention,
    )

    G, P, L = 8, 1024, 512
    n_layers, H, n_heads, head_dim, ffn, V = 6, 2304, 18, 128, 4608, 65536
    rng = random.Random(2026)
    prompt = [rng.randint(10, V - 1) for _ in range(P)]
    comps = [[rng.randint(10, V - 1) for _ in range(L)] for _ in range(G)]
    plan = build_single_group_tree_plan(prompt, comps)

    torch.manual_seed(42)
    emb = torch.randn((V, H), device=device, dtype=torch.bfloat16) * 0.02
    pos_emb = torch.randn((P + L, H), device=device, dtype=torch.bfloat16) * 0.02
    layers = []
    for _ in range(n_layers):
        layers.append((
            torch.randn((H, 3 * H), device=device, dtype=torch.bfloat16) * 0.02,
            torch.randn((H, H), device=device, dtype=torch.bfloat16) * 0.02,
            torch.randn((H, 2 * ffn), device=device, dtype=torch.bfloat16) * 0.02,
            torch.randn((ffn, H), device=device, dtype=torch.bfloat16) * 0.02,
        ))
    lm_head = torch.randn((V, H), device=device, dtype=torch.bfloat16) * 0.02

    flat_ids = torch.tensor([prompt + c for c in comps], device=device, dtype=torch.long)  # [G, P+L]
    flat_pos = torch.arange(P + L, device=device, dtype=torch.long).unsqueeze(0).expand(G, -1)
    tree_ids = plan.input_ids.to(device)
    tree_pos = plan.position_ids.to(device)

    @torch.no_grad()
    def _run_naive(leaf_only_head: bool) -> tuple[torch.Tensor, torch.Tensor]:
        x = emb[flat_ids] + pos_emb[flat_pos]  # [G, S, H]
        for wqkv, wo, wgu, wd in layers:
            qkv = (x @ wqkv).view(G, P + L, 3, n_heads, head_dim)
            q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(G, P + L, H)
            x = x + attn @ wo
            gu = x @ wgu
            g, u = gu.chunk(2, dim=-1)
            x = x + (F.silu(g) * u) @ wd
        if leaf_only_head:
            h_leaf = x[:, P - 1 : -1, :].reshape(G * L, H)
            logits = F.linear(h_leaf, lm_head).float()
        else:
            logits_all = F.linear(x.reshape(G * (P + L), H), lm_head).float().view(G, P + L, V)
            logits = logits_all[:, P - 1 : -1, :].reshape(G * L, V)
        targets = flat_ids[:, P:].reshape(-1)
        lp = F.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
        return lp, logits

    @torch.no_grad()
    def _run_tree(p_obj: Any, tids: torch.Tensor, tpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = emb[tids] + pos_emb[tpos]  # [N_tree, H]
        for wqkv, wo, wgu, wd in layers:
            qkv = (x @ wqkv).view(-1, 3, n_heads, head_dim)
            q, k, v = qkv[:, 0].transpose(0, 1), qkv[:, 1].transpose(0, 1), qkv[:, 2].transpose(0, 1)
            attn = tree_causal_attention(q, k, v, p_obj).transpose(0, 1).contiguous().view(-1, H)
            x = x + attn @ wo
            gu = x @ wgu
            g, u = gu.chunk(2, dim=-1)
            x = x + (F.silu(g) * u) @ wd
        return score_completion_logprobs_tree(x, lm_head, p_obj)

    # BF16 parity + 0.0 sibling leak test on H200
    lp_ref, lg_ref = _run_naive(leaf_only_head=True)
    lp_tree, lg_tree = _run_tree(plan, tree_ids, tree_pos)
    bf16_dlogit = float((lg_tree - lg_ref).abs().max().item())
    bf16_dlogp = float((lp_tree - lp_ref).abs().max().item())

    comps_mut = [list(c) for c in comps]
    comps_mut[1] = [(t + 17) % (V - 10) + 10 for t in comps_mut[1]]
    plan_mut = build_single_group_tree_plan(prompt, comps_mut)
    lp_mut, lg_mut = _run_tree(plan_mut, plan_mut.input_ids.to(device), plan_mut.position_ids.to(device))
    sib0_dlogit = float((lg_mut[:L] - lg_tree[:L]).abs().max().item())
    sib0_dlogp = float((lp_mut[:L] - lp_tree[:L]).abs().max().item())
    sib1_drift = float((lp_mut[L : 2 * L] - lp_tree[L : 2 * L]).abs().max().item())
    del lp_ref, lg_ref, lp_tree, lg_tree, lp_mut, lg_mut
    torch.cuda.empty_cache()

    ms_nf, mem_nf, nv_nf = _cuda_time_ms(lambda: _run_naive(False), warmup=3, iters=12)
    ms_nl, mem_nl, nv_nl = _cuda_time_ms(lambda: _run_naive(True), warmup=3, iters=12)
    ms_tr, mem_tr, nv_tr = _cuda_time_ms(lambda: _run_tree(plan, tree_ids, tree_pos), warmup=3, iters=12)

    del emb, pos_emb, layers, lm_head, flat_ids, flat_pos, tree_ids, tree_pos
    gc.collect()
    torch.cuda.empty_cache()

    # Also measure FP32 exact parity on 2-layer H=512, V=4096 at G=8, P=1024, L=512
    H32, nh32, hd32, V32 = 512, 8, 64, 4096
    p32 = [t % V32 for t in prompt]
    c32 = [[t % V32 for t in c] for c in comps]
    pl32 = build_single_group_tree_plan(p32, c32)
    e32 = torch.randn((V32, H32), device=device, dtype=torch.float32) * 0.05
    wqkv32 = torch.randn((H32, 3 * H32), device=device, dtype=torch.float32) * 0.05
    wo32 = torch.randn((H32, H32), device=device, dtype=torch.float32) * 0.05
    hdw32 = torch.randn((V32, H32), device=device, dtype=torch.float32) * 0.05
    with torch.no_grad():
        fids32 = torch.tensor([p32 + c for c in c32], device=device, dtype=torch.long)
        xf = e32[fids32]
        qkvf = (xf @ wqkv32).view(G, P + L, 3, nh32, hd32)
        af = F.scaled_dot_product_attention(qkvf[:, :, 0].transpose(1, 2), qkvf[:, :, 1].transpose(1, 2), qkvf[:, :, 2].transpose(1, 2), is_causal=True).transpose(1, 2).contiguous().view(G, P + L, H32)
        xf = xf + af @ wo32
        lgf32 = F.linear(xf[:, P - 1 : -1, :].reshape(G * L, H32), hdw32)
        lpf32 = F.log_softmax(lgf32, dim=-1).gather(1, fids32[:, P:].reshape(-1, 1)).squeeze(1)

        xt = e32[pl32.input_ids.to(device)]
        qkvt = (xt @ wqkv32).view(-1, 3, nh32, hd32)
        at = tree_causal_attention(qkvt[:, 0].transpose(0, 1), qkvt[:, 1].transpose(0, 1), qkvt[:, 2].transpose(0, 1), pl32).transpose(0, 1).contiguous().view(-1, H32)
        xt = xt + at @ wo32
        lpt32, lgt32 = score_completion_logprobs_tree(xt, hdw32, pl32)
        fp32_dlogit = float((lgt32 - lgf32).abs().max().item())
        fp32_dlogp = float((lpt32 - lpf32).abs().max().item())
    del e32, wqkv32, wo32, hdw32, fids32, xf, qkvf, af, lgf32, lpf32, xt, qkvt, at, lpt32, lgt32
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "shape": {"G": G, "P": P, "L": L, "layers": n_layers, "H": H, "V": V, "dtype": "bfloat16"},
        "flat_tokens": plan.flat_tokens,
        "tree_tokens": plan.tree_tokens,
        "compression_x": round(plan.compression_ratio, 3),
        "naive_full_lmhead_ms": round(ms_nf, 4),
        "naive_leaf_lmhead_ms": round(ms_nl, 4),
        "tree_plan_ms": round(ms_tr, 4),
        "speedup_vs_naive_full_x": round(ms_nf / ms_tr, 3),
        "speedup_vs_naive_leaf_x": round(ms_nl / ms_tr, 3),
        "naive_full_peak_mib": round(mem_nf, 1),
        "naive_leaf_peak_mib": round(mem_nl, 1),
        "tree_peak_mib": round(mem_tr, 1),
        "vram_saved_vs_full_mib": round(mem_nf - mem_tr, 1),
        "vram_saved_vs_leaf_mib": round(mem_nl - mem_tr, 1),
        "bf16_max_abs_logit_diff": bf16_dlogit,
        "bf16_max_abs_logp_diff": bf16_dlogp,
        "fp32_max_abs_logit_diff": fp32_dlogit,
        "fp32_max_abs_logp_diff": fp32_dlogp,
        "sibling_leak_logit_c0": sib0_dlogit,
        "sibling_leak_logp_c0": sib0_dlogp,
        "mutated_sibling_c1_drift": sib1_drift,
        "nvml_naive_full": nv_nf,
        "nvml_naive_leaf": nv_nl,
        "nvml_tree": nv_tr,
    }


def run_day2_gpu_kernel_waterfall(halo_dir: str) -> dict[str, Any]:
    """Run bundled live H200 Day-2 kernel waterfall: P2a FrozenBank v2 + P2b Triton AttnRes/MsgGate + P3 GRPO Tree."""
    _ensure_paths(halo_dir)
    import torch

    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _ = torch.empty((1,), device=dev)
    del _
    t0 = time.monotonic()
    p2b = _bench_p2b_tiled_attnres(dev)
    p3 = _bench_p3_grpo_tree(dev)
    p2a = _bench_p2a_frozen_v2(dev)
    return {
        "schema": "wc-opti-day2-gpu-kernels/v1",
        "gpu_name": str(torch.cuda.get_device_name(0)),
        "wall_s": round(time.monotonic() - t0, 2),
        "p2a_frozen_bank_v2": p2a,
        "p2b_tiled_attnres": p2b,
        "p3_grpo_tree_plan": p3,
    }
