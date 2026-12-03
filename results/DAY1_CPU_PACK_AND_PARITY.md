# Day-1 CPU Packing, Numerical Parity & Cache Results (`wc-opti` v1)

> [!NOTE]
> All numbers below are **CPU-only** verification and microbenchmark results (`CUDA_VISIBLE_DEVICES=""`, `3x` deterministic repeats, `seed=42`). Supported HALO GPU timings (`H100`/`H200`/`B200`) will be appended separately from Modal/Nebius cloud runs.

- **Host Environment:** `Linux x86_64`, Python `3.12.16`, NumPy `2.5.5`, PyArrow `26.0.1`, PyTorch `2.15.0+cpu` (CPU-only)
- **Pinned HALO Base:** `whitecircle/halo@competition` (`2e91de0e3aab1387d608845ecc3ec119c7924775`, `v1.3.0`)

## 1. `silitok` Vectorized Arrow BFD Packing Benchmark (`*-cpu16` Proxy)

Corpus: `20,000` synthetic FineWeb-like documents (`17,033,889` tokens, `max_length=4096`, `batch_rows=1000`, Gemma-4 `BOS=2` contract enforced).

| Benchmark Path | Median Wall (s) | Throughput (rows/s) | Throughput (M tok/s) | Speedup | HALO `digest_rows` SHA-256 Parity |
|---|---:|---:|---:|---:|---|
| Baseline Arrow->Py->Arrow BFD (`pack_bfd_reference`) | `1.9964` | `10,018.2` | `8.532` | `1.00x` | `d4d0761650913fdf...` |
| Baseline Python list-only BFD (excludes Arrow I/O) | `0.8157` | `24,518.8` | `20.883` | `—` | `d4d0761650913fdf...` |
| **`wc_opti.silitok_pack` Arrow/NumPy BFD + `BOS=2` check** | **`0.1371`** | **`145,895.0`** | **`124.258`** | **`14.56x` E2E (`5.95x` vs list-only)** | **BIT-EXACT (`d4d0761650913fdf...`)** |
| `silitok` `BOS=2` + vocab check (Python loop -> NumPy zero-copy) | `0.5745 -> 0.0081` | — | — | **`70.91x`** | Fail-closed `ValueError` |

## 2. `glu_combine` Numerical Parity (CPU Autograd)

| Operator | Precision | `max|Δfwd|` | `max|Δgrad|` | Cosine Sim |
|---|---|---:|---:|---:|
| `Inkling2SoftcappedSwiGLU` packed (`gate_cap=4, up_cap=25`) | FP32 | `0.00e+00` | `4.77e-07` | `1.00000000` |
| `Inkling2SoftcappedSwiGLU` packed (`gate_cap=4, up_cap=25`) | BF16 | `0.00e+00` | `2.98e-08` | `1.00000000` |
| `EPGptOssMoELayer` 1-GEMM `[gate|up]` + bias (`#267`) | FP32 | `0.00e+00` | `1.43e-06` | `1.00000000` |
| `Gemma4` `geglu_tanh_packed` | FP32 | `0.00e+00` | `0.00e+00` | `1.00000000` |

## 3. `FrozenBankCache` 3-Pass NVFP4 Reuse (`fwd + recompute + bwd`)

- **Workload:** `16` layers × `3` passes (`48` total bank reads), strict `max_bytes` budget guard.
- **Uncached vs Cached Median Wall:** `0.0070 s -> 0.0021 s` (**`3.34x`** CPU speedup).
- **Cache Telemetry:** `hits=32`, `misses=16`, `hit_rate=66.7%`, `evictions=0`, `max|Δ|=0.0e+00` (bit-exact).
