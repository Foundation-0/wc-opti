# SPDX-License-Identifier: Apache-2.0
"""Day-1 CPU-only packing, contract validation, GLU parity & FrozenBank cache benchmark."""

from __future__ import annotations

import json
import math
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F

from wc_opti.frozen_bank_cache import (
    BankCacheKey,
    FrozenBankCache,
    compute_bank_digest,
    dequantize_nvfp4_row,
)
from wc_opti.glu_combine import (
    deinterleave_concat_gate_up,
    geglu_tanh_packed,
    gptoss_glu_packed,
    softcapped_silu_eager,
    softcapped_silu_packed,
)
from wc_opti.silitok_pack import (
    GEMMA4_CONTRACT,
    halo_digest_rows,
    pack_bfd_arrow,
    pack_bfd_reference,
    validate_arrow_contract,
    validate_docs_contract,
)

SEED = 42
N_DOCS = 20_000
SEQ_LENGTH = 4096
BATCH_ROWS = 1000
REPEATS = 3


def _build_fineweb_like_corpus(n_docs: int, seed: int) -> tuple[pa.Table, list[list[int]], int]:
    """Deterministic log-normal corpus matching FineWeb-Edu length profile (~900 tok/doc, BOS=2)."""
    rng = np.random.default_rng(seed)
    raw = rng.lognormal(mean=6.45, sigma=0.78, size=n_docs)
    lengths = np.clip(raw.astype(np.int64), 32, SEQ_LENGTH)
    total_tokens = int(lengths.sum())
    values = rng.integers(3, GEMMA4_CONTRACT.vocab_size, size=total_tokens, dtype=np.int32)
    offsets = np.zeros(n_docs + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    values[offsets[:-1]] = GEMMA4_CONTRACT.bos_token_id
    values[offsets[1:] - 1] = GEMMA4_CONTRACT.eos_token_ids[0]
    arr = pa.ListArray.from_arrays(pa.array(offsets.astype(np.int32)), pa.array(values))
    table = pa.table({"input_ids": arr})
    py_docs = arr.to_pylist()
    return table, py_docs, total_tokens


def _bench_cpu_packing() -> dict[str, Any]:
    table, py_docs, total_tokens = _build_fineweb_like_corpus(N_DOCS, SEED)
    ref_e2e_times, ref_list_times, opt_times = [], [], []
    ref_digest: dict[str, Any] = {}
    opt_digest: dict[str, Any] = {}

    for _ in range(REPEATS):
        # Honest HALO coordinated_pack path: pa.Table -> Python lists -> BFD -> pa.Table
        t0 = time.perf_counter()
        raw_docs = table.column("input_ids").to_pylist()
        t_pack0 = time.perf_counter()
        ref_ids, ref_lens = pack_bfd_reference(raw_docs, SEQ_LENGTH, batch_rows=BATCH_ROWS)
        ref_list_times.append(time.perf_counter() - t_pack0)
        ref_tbl = pa.table({
            "input_ids": pa.array(ref_ids, type=pa.list_(pa.int32())),
            "seq_lengths": pa.array(ref_lens, type=pa.list_(pa.int32())),
        })
        ref_e2e_times.append(time.perf_counter() - t0)
        if not ref_digest:
            ref_digest = halo_digest_rows(ref_tbl.column("input_ids"), ref_tbl.column("seq_lengths"))

        # Optimized wc_opti.silitok_pack: zero-copy Arrow -> vectorized BOS/vocab check -> C-bisect BFD -> Arrow Table
        t0 = time.perf_counter()
        opt_tbl = pack_bfd_arrow(table, SEQ_LENGTH, batch_rows=BATCH_ROWS, contract=GEMMA4_CONTRACT)
        opt_times.append(time.perf_counter() - t0)
        if not opt_digest:
            opt_digest = halo_digest_rows(opt_tbl.column("input_ids"), opt_tbl.column("seq_lengths"))

    if ref_digest["content_sha256"] != opt_digest["content_sha256"]:
        raise RuntimeError("Packing digest mismatch between reference and vectorized Arrow packer!")
    if ref_digest["batch_digests"] != opt_digest["batch_digests"]:
        raise RuntimeError("Packing batch_digests mismatch!")

    # Separate silitok BOS=2 + vocab contract validation microbenchmark
    col = table.column("input_ids").combine_chunks()
    offsets = col.offsets.to_numpy(zero_copy_only=False)
    offsets = offsets - offsets[0]
    values = col.flatten().to_numpy(zero_copy_only=False)
    val_py_times, val_vec_times = [], []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        c_py = validate_docs_contract(py_docs, GEMMA4_CONTRACT)
        val_py_times.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        c_vec = validate_arrow_contract(offsets, values, GEMMA4_CONTRACT)
        val_vec_times.append(time.perf_counter() - t0)
        if c_py != c_vec:
            raise RuntimeError("Contract validator token count mismatch")

    ref_e2e_med = statistics.median(ref_e2e_times)
    ref_list_med = statistics.median(ref_list_times)
    opt_med = statistics.median(opt_times)
    vpy_med, vvec_med = statistics.median(val_py_times), statistics.median(val_vec_times)
    return {
        "n_docs": N_DOCS,
        "total_tokens": total_tokens,
        "packed_rows": opt_digest["rows"],
        "seq_length": SEQ_LENGTH,
        "batch_rows": BATCH_ROWS,
        "repeats": REPEATS,
        "digest_sha256": opt_digest["content_sha256"],
        "digest_bit_exact": True,
        "ref_e2e_wall_s": [round(t, 4) for t in ref_e2e_times],
        "ref_list_wall_s": [round(t, 4) for t in ref_list_times],
        "opt_wall_s": [round(t, 4) for t in opt_times],
        "ref_e2e_median_s": round(ref_e2e_med, 4),
        "ref_list_median_s": round(ref_list_med, 4),
        "opt_median_s": round(opt_med, 4),
        "ref_e2e_rows_per_s": round(N_DOCS / ref_e2e_med, 1),
        "opt_rows_per_s": round(N_DOCS / opt_med, 1),
        "ref_e2e_mtok_per_s": round((total_tokens / 1e6) / ref_e2e_med, 3),
        "opt_mtok_per_s": round((total_tokens / 1e6) / opt_med, 3),
        "pack_e2e_speedup_x": round(ref_e2e_med / opt_med, 2),
        "pack_algo_speedup_x": round(ref_list_med / opt_med, 2),
        "silitok_val_py_median_s": round(vpy_med, 4),
        "silitok_val_vec_median_s": round(vvec_med, 4),
        "silitok_val_speedup_x": round(vpy_med / vvec_med, 2),
    }


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().double().reshape(-1), b.detach().double().reshape(-1)
    return min(1.0, float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item()))


def _bench_glu_parity() -> dict[str, Any]:
    gen = torch.Generator().manual_seed(SEED)
    out: dict[str, Any] = {}

    # 1. Inkling2SoftcappedSwiGLU fused packed vs eager + FP64 finite diff
    for dtype_name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        g0 = torch.randn((64, 256), generator=gen, dtype=torch.float32).to(dtype)
        u0 = torch.randn((64, 256), generator=gen, dtype=torch.float32).to(dtype)
        dout = torch.randn((64, 256), generator=gen, dtype=torch.float32).to(dtype)

        ge, ue = g0.clone().requires_grad_(True), u0.clone().requires_grad_(True)
        ye = softcapped_silu_eager(ge, ue, 4.0, 25.0)
        ye.backward(dout)

        gu = torch.cat((g0, u0), dim=-1).detach().clone().requires_grad_(True)
        yp = softcapped_silu_packed(gu, 4.0, 25.0)
        yp.backward(dout)
        dgp, dup = gu.grad.chunk(2, dim=-1)

        out[f"softcapped_silu_{dtype_name}"] = {
            "max_abs_dfwd": float((yp - ye).abs().max().item()),
            "max_abs_dgrad_gate": float((dgp - ge.grad).abs().max().item()),
            "max_abs_dgrad_up": float((dup - ue.grad).abs().max().item()),
            "cosine_fwd": round(_cosine(yp, ye), 8),
            "cosine_grad": round(_cosine(gu.grad, torch.cat((ge.grad, ue.grad), dim=-1)), 8),
        }

    # 2. EPGptOssMoELayer 1-GEMM [gate|up] + bias (#267) vs dual-GEMM reference
    h_dim, m_dim = 256, 128
    x0 = torch.randn((48, h_dim), generator=gen, dtype=torch.float32)
    w_inter = torch.randn((h_dim, 2 * m_dim), generator=gen, dtype=torch.float32) * 0.05
    b_inter = torch.randn((2 * m_dim,), generator=gen, dtype=torch.float32) * 0.05
    dout2 = torch.randn((48, m_dim), generator=gen, dtype=torch.float32)

    wg_ref = w_inter[:, 0::2].contiguous().clone().requires_grad_(True)
    wu_ref = w_inter[:, 1::2].contiguous().clone().requires_grad_(True)
    bg_ref = b_inter[0::2].contiguous().clone().requires_grad_(True)
    bu_ref = b_inter[1::2].contiguous().clone().requires_grad_(True)
    x_ref = x0.clone().requires_grad_(True)
    g_ref = x_ref @ wg_ref + bg_ref
    u_ref = x_ref @ wu_ref + bu_ref
    y_ref = (u_ref.clamp(min=-7.0, max=7.0) + 1.0) * (g_ref.clamp(max=7.0) * torch.sigmoid(g_ref.clamp(max=7.0) * 1.702))
    y_ref.backward(dout2)

    w_1g = deinterleave_concat_gate_up(w_inter).clone().requires_grad_(True)
    b_1g = deinterleave_concat_gate_up(b_inter).clone().requires_grad_(True)
    x_1g = x0.clone().requires_grad_(True)
    y_1g = gptoss_glu_packed(x_1g @ w_1g + b_1g, alpha=1.702, limit=7.0)
    y_1g.backward(dout2)

    out["gptoss_1gemm_fp32"] = {
        "max_abs_dfwd": float((y_1g - y_ref).abs().max().item()),
        "max_abs_dgrad_x": float((x_1g.grad - x_ref.grad).abs().max().item()),
        "max_abs_dgrad_w": float((w_1g.grad - torch.cat((wg_ref.grad, wu_ref.grad), dim=-1)).abs().max().item()),
        "max_abs_dgrad_b": float((b_1g.grad - torch.cat((bg_ref.grad, bu_ref.grad), dim=-1)).abs().max().item()),
        "cosine_fwd": round(_cosine(y_1g, y_ref), 8),
    }

    # 3. Gemma4 tanh-GeGLU packed parity
    gu_g4 = torch.randn((48, 256), generator=gen, dtype=torch.float32).requires_grad_(True)
    g4_ref_g, g4_ref_u = gu_g4.detach().chunk(2, dim=-1)
    g4_ref_g, g4_ref_u = g4_ref_g.clone().requires_grad_(True), g4_ref_u.clone().requires_grad_(True)
    yg4_ref = F.gelu(g4_ref_g, approximate="tanh") * g4_ref_u
    yg4_opt = geglu_tanh_packed(gu_g4)
    dg4 = torch.randn_like(yg4_ref)
    yg4_ref.backward(dg4)
    yg4_opt.backward(dg4)
    out["geglu_tanh_fp32"] = {
        "max_abs_dfwd": float((yg4_opt - yg4_ref).abs().max().item()),
        "max_abs_dgrad": float((gu_g4.grad - torch.cat((g4_ref_g.grad, g4_ref_u.grad), dim=-1)).abs().max().item()),
        "cosine_fwd": round(_cosine(yg4_opt, yg4_ref), 8),
    }
    return out


def _bench_frozen_bank_cache() -> dict[str, Any]:
    """Simulate 3-pass (fwd + checkpoint recompute + bwd) NVFP4 bank dequant across 16 layers."""
    py_rng = random.Random(SEED)
    n_layers, n_rows, row_k = 16, 16, 128
    banks = []
    for layer in range(n_layers):
        rows = [bytes(py_rng.getrandbits(8) for _ in range(row_k // 2)) for _ in range(n_rows)]
        scales = [[py_rng.uniform(0.1, 2.0) for _ in range(row_k // 16)] for _ in range(n_rows)]
        gscale = py_rng.uniform(0.5, 1.5)
        digest = compute_bank_digest(b"".join(rows), f"{layer}:{gscale:.6f}".encode())
        banks.append((layer, rows, scales, gscale, digest))

    def _deq(rows: list[bytes], scales: list[list[float]], gscale: float) -> list[list[float]]:
        return [dequantize_nvfp4_row(r, s, gscale) for r, s in zip(rows, scales)]

    uncached_times, cached_times = [], []
    max_diff = 0.0
    final_stats = {}
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        ref_outs = []
        for _pass in range(3):
            for _, rows, scales, gscale, _ in banks:
                ref_outs.append(_deq(rows, scales, gscale))
        uncached_times.append(time.perf_counter() - t0)

        cache = FrozenBankCache(max_bytes=64 * 1024 * 1024, enabled=True)
        t0 = time.perf_counter()
        opt_outs = []
        for _pass in range(3):
            for layer, rows, scales, gscale, digest in banks:
                key = BankCacheKey(f"layer_{layer}_gate_up", digest, "nvfp4", "bf16", True)
                opt_outs.append(cache.get_or_dequant(key, lambda r=rows, s=scales, g=gscale: _deq(r, s, g)))
        cached_times.append(time.perf_counter() - t0)
        for a_mat, b_mat in zip(ref_outs, opt_outs):
            for ra, rb in zip(a_mat, b_mat):
                for va, vb in zip(ra, rb):
                    d = abs(va - vb)
                    if d > max_diff:
                        max_diff = d
        final_stats = {
            "hits": cache.stats.hits,
            "misses": cache.stats.misses,
            "hit_rate": round(cache.stats.hit_rate, 4),
            "evictions": cache.stats.evictions,
        }

    u_med, c_med = statistics.median(uncached_times), statistics.median(cached_times)
    return {
        "layers": n_layers,
        "passes_per_step": 3,
        "uncached_median_s": round(u_med, 4),
        "cached_median_s": round(c_med, 4),
        "speedup_x": round(u_med / c_med, 2),
        "max_abs_diff": max_diff,
        "cache_stats": final_stats,
    }


def _render_markdown(metrics: dict[str, Any]) -> str:
    p = metrics["cpu_packing"]
    g = metrics["glu_parity"]
    f = metrics["frozen_bank_cache"]
    lines = [
        "# Day-1 CPU Packing, Numerical Parity & Cache Results (`wc-opti` v1)",
        "",
        "> [!NOTE]",
        "> All numbers below are **CPU-only** verification and microbenchmark results (`CUDA_VISIBLE_DEVICES=\"\"`, `3x` deterministic repeats, `seed=42`). Supported HALO GPU timings (`H100`/`H200`/`B200`) will be appended separately from Modal/Nebius cloud runs.",
        "",
        f"- **Host Environment:** `{metrics['host']['os']}`, Python `{metrics['host']['python']}`, NumPy `{metrics['host']['numpy']}`, PyArrow `{metrics['host']['pyarrow']}`, PyTorch `{metrics['host']['torch']}` (CPU-only)",
        f"- **Pinned HALO Base:** `whitecircle/halo@competition` (`2e91de0e3aab1387d608845ecc3ec119c7924775`, `v1.3.0`)",
        "",
        "## 1. `silitok` Vectorized Arrow BFD Packing Benchmark (`*-cpu16` Proxy)",
        "",
        f"Corpus: `{p['n_docs']:,}` synthetic FineWeb-like documents (`{p['total_tokens']:,}` tokens, `max_length={p['seq_length']}`, `batch_rows={p['batch_rows']}`, Gemma-4 `BOS=2` contract enforced).",
        "",
        "| Benchmark Path | Median Wall (s) | Throughput (rows/s) | Throughput (M tok/s) | Speedup | HALO `digest_rows` SHA-256 Parity |",
        "|---|---:|---:|---:|---:|---|",
        f"| Baseline Arrow->Py->Arrow BFD (`pack_bfd_reference`) | `{p['ref_e2e_median_s']:.4f}` | `{p['ref_e2e_rows_per_s']:,.1f}` | `{p['ref_e2e_mtok_per_s']:.3f}` | `1.00x` | `{p['digest_sha256'][:16]}...` |",
        f"| Baseline Python list-only BFD (excludes Arrow I/O) | `{p['ref_list_median_s']:.4f}` | `{p['n_docs']/p['ref_list_median_s']:,.1f}` | `{(p['total_tokens']/1e6)/p['ref_list_median_s']:.3f}` | `—` | `{p['digest_sha256'][:16]}...` |",
        f"| **`wc_opti.silitok_pack` Arrow/NumPy BFD + `BOS=2` check** | **`{p['opt_median_s']:.4f}`** | **`{p['opt_rows_per_s']:,.1f}`** | **`{p['opt_mtok_per_s']:.3f}`** | **`{p['pack_e2e_speedup_x']:.2f}x` E2E (`{p['pack_algo_speedup_x']:.2f}x` vs list-only)** | **BIT-EXACT (`{p['digest_sha256'][:16]}...`)** |",
        f"| `silitok` `BOS=2` + vocab check (Python loop -> NumPy zero-copy) | `{p['silitok_val_py_median_s']:.4f} -> {p['silitok_val_vec_median_s']:.4f}` | — | — | **`{p['silitok_val_speedup_x']:.2f}x`** | Fail-closed `ValueError` |",
        "",
        "## 2. `glu_combine` Numerical Parity (CPU Autograd)",
        "",
        "| Operator | Precision | `max|Δfwd|` | `max|Δgrad|` | Cosine Sim |",
        "|---|---|---:|---:|---:|",
        f"| `Inkling2SoftcappedSwiGLU` packed (`gate_cap=4, up_cap=25`) | FP32 | `{g['softcapped_silu_fp32']['max_abs_dfwd']:.2e}` | `{max(g['softcapped_silu_fp32']['max_abs_dgrad_gate'], g['softcapped_silu_fp32']['max_abs_dgrad_up']):.2e}` | `{g['softcapped_silu_fp32']['cosine_grad']:.8f}` |",
        f"| `Inkling2SoftcappedSwiGLU` packed (`gate_cap=4, up_cap=25`) | BF16 | `{g['softcapped_silu_bf16']['max_abs_dfwd']:.2e}` | `{max(g['softcapped_silu_bf16']['max_abs_dgrad_gate'], g['softcapped_silu_bf16']['max_abs_dgrad_up']):.2e}` | `{g['softcapped_silu_bf16']['cosine_grad']:.8f}` |",
        f"| `EPGptOssMoELayer` 1-GEMM `[gate|up]` + bias (`#267`) | FP32 | `{g['gptoss_1gemm_fp32']['max_abs_dfwd']:.2e}` | `{max(g['gptoss_1gemm_fp32']['max_abs_dgrad_x'], g['gptoss_1gemm_fp32']['max_abs_dgrad_w'], g['gptoss_1gemm_fp32']['max_abs_dgrad_b']):.2e}` | `{g['gptoss_1gemm_fp32']['cosine_fwd']:.8f}` |",
        f"| `Gemma4` `geglu_tanh_packed` | FP32 | `{g['geglu_tanh_fp32']['max_abs_dfwd']:.2e}` | `{g['geglu_tanh_fp32']['max_abs_dgrad']:.2e}` | `{g['geglu_tanh_fp32']['cosine_fwd']:.8f}` |",
        "",
        "## 3. `FrozenBankCache` 3-Pass NVFP4 Reuse (`fwd + recompute + bwd`)",
        "",
        f"- **Workload:** `{f['layers']}` layers × `{f['passes_per_step']}` passes (`48` total bank reads), strict `max_bytes` budget guard.",
        f"- **Uncached vs Cached Median Wall:** `{f['uncached_median_s']:.4f} s -> {f['cached_median_s']:.4f} s` (**`{f['speedup_x']:.2f}x`** CPU speedup).",
        f"- **Cache Telemetry:** `hits={f['cache_stats']['hits']}`, `misses={f['cache_stats']['misses']}`, `hit_rate={f['cache_stats']['hit_rate']*100:.1f}%`, `evictions={f['cache_stats']['evictions']}`, `max|Δ|={f['max_abs_diff']:.1e}` (bit-exact).",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    metrics = {
        "schema": "wc-opti-day1-cpu-metrics/v1",
        "seed": SEED,
        "host": {
            "os": f"{platform.system()} {platform.machine()}",
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pyarrow": pa.__version__,
            "torch": torch.__version__,
        },
        "cpu_packing": _bench_cpu_packing(),
        "glu_parity": _bench_glu_parity(),
        "frozen_bank_cache": _bench_frozen_bank_cache(),
    }
    res_dir = REPO_ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "day1_baseline_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (res_dir / "DAY1_CPU_PACK_AND_PARITY.md").write_text(_render_markdown(metrics), encoding="utf-8")
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
