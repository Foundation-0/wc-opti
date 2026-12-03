# Day-1 Live Modal `H200` Cloud GPU Waterfall Results (`wc-opti` vs `whitecircle/halo@v1.3.0`)

First live cloud GPU benchmark of **`Foundation-0/wc-opti`** against pinned upstream **`whitecircle/halo@competition`** (`v1.3.0`, commit `2e91de0e3aab1387d608845ecc3ec119c7924775`) on **1× `NVIDIA H200` (141 GiB)** via Modal (`mlabs` profile, persistent `/vol` cache `wc-opti-cache`, `0` local GPU usage).

## 1. Environment, Provenance & Frugal Budget Ledger

| Field | Verified Value |
|---|---|
| Hardware | `1× NVIDIA H200` (`sm_90`, `143,771 MiB` VRAM, `700 W` cap, Driver `620.70.06`) |
| Container & Stack | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`PyTorch 2.11.0+cu130`, `CUDA 13.0`, `Triton 3.6.0`, `Transformers 5.24.1`, `NGC 26.03`) |
| Pinned HALO Base | `whitecircle/halo@competition` (`2e91de0e3aab1387d608845ecc3ec119c7924775`, `v1.3.0`) |
| Reference Row | `inkling2-mini-sft-lora-1gpu` (`thinkingmachines/Inkling-2-Mini` @ `fcd43a4241eb`, LoRA r16 attention, 25 steps, steady window steps 6–25) |
| CPU-Only Cache Prep | `234.48 s` (`0` GPU cost): pulled image, cached `20.19 GB` HF weights + canonical `1024`/`4096`/`8192` datasets on `/vol` |
| GPU Run 1 (`day1-h200-r1`) | `~595 s` (`~$0.75` @ `$4.54/hr`) — completed `1024x1` (`baseline`, `glu`, `all`) & `8192x1` (`baseline`); hit `86 s` remaining guard at step `9/25` of `8192x1/glu` |
| GPU Run 2 (`day1-h200-r2`) | `533.91 s` (`$0.67` @ `$4.54/hr`) — completed 4-module CUDA kernel suite + `8192x1` (`baseline_warm`, `glu`, `all`) + `1024x1` (`all`) with `20 Hz` NVML |
| **Total GPU Spend** | **`~$1.42` across 2/2 GPU runs** (`<= $5.00` budget cap, `0` local GPU usage) |

---

## 2. Live End-to-End `inkling2-mini-sft-lora-1gpu` Waterfall (`compare.py measure`, `1× H200`)

### 2.1 High-Signal Memory/GLU Cell (`8192x1`, `163,840` steady tokens, steps `6..25`)

| Stage | Tok/s/GPU | Speedup vs Warm Base | Med Step (ms) | Peak Alloc / Res (GiB) | VRAM Δ | Step-1 Loss (`rel Δ`) | Mean Loss 2–25 (`rel Δ`) | `max\|Δloss\|` | `20 Hz` NVML J/step (`tok/J`) | Data Verif |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `baseline` (Run 1) | `2,733.34` | `0.9953x` | `2,981.28` | `84.212 / 87.727` | `0.00` | `1.079123` (`0.000%`) | `0.850937` (`0.000%`) | `0.000000` | — | `exact match` |
| **`baseline_warm` (Run 2)** | **`2,746.30`** | **`1.0000x`** | **`2,981.28`** | **`84.212 / 87.707`** | `0.00` | `1.079123` | `0.850937` | `0.000000` | `2,188.16 J` (`3.744`) | `exact match` |
| **`+glu_combine`** (`softcapped_silu`) | **`3,053.02`** | **`1.1117x` (`+11.17%`)** | **`2,681.20`** (`-300.1 ms`) | `84.212 / 87.668` | `0.00` | `1.079992` (`0.081%`) | `0.850706` (`0.027%`) | `0.001847` | `2,049.75 J` (`3.997`) | `exact match` |
| **`+all`** (`+glu_combine +fused_head`) | **`3,062.87`** | **`1.1153x` (`+11.53%`)** | **`2,665.78`** (`-315.5 ms`) | **`70.508 / 70.695`** | **`-13.70` alloc / `-17.01` res** | `1.079992` (`0.081%`) | `0.851087` (`0.018%`) | `0.002397` | **`2,010.34 J` (`4.075`)** | `exact match` |

- **Cross-Container Determinism:** `baseline` (Run 1) vs `baseline_warm` (Run 2) agreed to **`0.00 ms`** median step time (`2,981.28 ms`), **`0.000000`** `max|Δloss|`, and **`0.000000`** `max|Δgrad_norm|` across independent Modal H200 containers.
- **HALO Parity Floors (`judging.py`):** Both `+glu_combine` and `+all` clear official floors by **>12×**: step-1 loss `0.081%` vs `1.0%` floor, mean loss `0.018%–0.027%` vs `0.5%` floor, `batch_digests` 100% identical, `data_verification = exact match`.
- **VRAM Unlock (`+fused_head`):** Eliminating the materialized `[1, 8192, 200058]` FP32 logit/softcap/entropy plane drops peak VRAM from `84.212 -> 70.508 GiB` allocated (`-13.70 GiB`) and `87.707 -> 70.695 GiB` reserved (`-17.01 GiB`), directly addressing the `12.8k`-token OOM bottleneck noted in `agent-docs/models/inkling2.md:164`.
- **Energy Efficiency (`20 Hz` `pynvml`):** `-6.33%` J/step (`+6.76%` tok/J) with `+glu_combine`, improving to **`-8.13%` J/step (`+8.84%` tok/J)** with `+all`.

### 2.2 Short-Sequence Cell (`1024x1`, `20,480` steady tokens, steps `6..25`) & Honest Shape-Guard Finding

| Stage | Tok/s/GPU | Speedup vs Base | Med Step (ms) | Peak Alloc / Res (GiB) | Step-1 Loss (`rel Δ`) | Mean Loss 2–25 (`rel Δ`) | `max\|Δloss\|` | Verdict |
|---|---:|---:|---:|---|---:|---:|---:|---|
| **`baseline` (Run 1)** | **`1,019.76`** | **`1.0000x`** | **`1,005.46`** | `53.628 / 54.139` | `1.274361` | `0.796571` | `0.000000` | Reference |
| **`+glu_combine` (Run 1)** | **`1,076.05`** | **`1.0552x` (`+5.52%`)** | **`948.82`** (`-56.6 ms`) | `53.628 / 54.393` | `1.278925` (`0.358%`) | `0.795398` (`0.147%`) | `0.013462` | **WIN (`>5×` noise floor)** |
| **`+all` R1 (`glu+frozen+silitok`, no head)** | **`1,065.10`** | **`1.0445x` (`+4.45%`)** | **`949.19`** (`-56.3 ms`) | `53.628 / 54.236` | `1.278925` (`0.358%`) | `0.795398` (`0.147%`) | `0.013462` | **WIN (bit-identical loss to `+glu`)** |
| `+all` R2 (unguarded `+fused_head`) | `960.39` | **`0.9418x` (`-5.82%`)** | `1,066.69` (`+61.2 ms`) | `51.919 / 52.010` (`-1.71 GiB`) | `1.278925` (`0.358%`) | `0.795792` (`0.098%`) | `0.017576` | **HONEST REGRESSION -> SHAPE-GUARDED** |

- **2-Point E2E Geomean (`1024x1`, `8192x1`):**
  - Measured `+glu_combine` alone: **`1.0831x` (`+8.31%`)** (`sqrt(1.0552 × 1.1117)`).
  - **Honest Regression Caught & Fixed:** Unconditionally routing `1024`-token batches through Liger's chunked linear CE added `+118 ms/step` launch overhead (`1,076.05 -> 960.39 tok/s`, `-5.82%` vs baseline) because eager BF16 `lm_head` at `1k` tokens takes only `~1.7 GiB` and runs in one cuBLAS GEMM. Per our Gate-2 Anti-Regression Rule (`docs/HARNESS_AND_BENCHMARK_PROTOCOL.md`), we added `HALO_OPT_FUSED_HEAD_MIN_TOKENS=4096` to `src/wc_opti/fused_head.py`, preserving `+5.52%` at `<4096` tokens while unlocking `+11.53%` & `-13.70 GiB` VRAM at `>=4096` tokens (projected 2-pt geomean **`1.0848x`**, to be confirmed in Day-2 full `compare.py run` sweep).

---

## 3. Isolated Live `H200` Kernel & Module Ablations (Real `HALO v1.3.0` Operators)

| Module / Kernel | Real HALO Workload / Shape (`H200`, `BF16` unless noted) | Baseline (ms) | `wc-opti` (ms) | Speedup | Peak VRAM Δ | Exact Numerical Parity |
|---|---|---:|---:|---:|---:|---|
| **`+glu_combine`** (`Inkling2SoftcappedSwiGLU`) | `[8192, 4608]` (`1024×top8`, fwd+bwd) | `1.3214` | **`0.1820`** | **`7.258x`** | **`-576 MiB`** | `max\|Δfwd\|=1.95e-3`, `max\|Δgrad\|=1.95e-3`, `cos=1.000000` |
| **`+glu_combine`** (`Inkling2SoftcappedSwiGLU`) | `[65536, 4608]` (`8192×top8`, fwd+bwd) | `9.6903` | **`0.9271`** | **`10.452x`** | **`-4,608 MiB` (`-4.50 GiB`)** | `max\|Δfwd\|=7.81e-3`, `max\|Δgrad\|=3.91e-3`, `cos=1.000000` |
| **`+glu_combine`** (`#267` GptOss 1-GEMM) | `E=32, H=2880, M=2880, T=32768` (`F.grouped_mm` + bias) | `6.4575` | **`6.1391`** | **`1.052x`** | `0.0 MiB` | `max\|Δfwd\|=0.0`, `max\|Δgrad_x\|=1.95e-3`, `cos=1.000000` |
| **`+fused_head`** (`Inkling2` softcap LM head + CE) | `S=8192, H=2304, V=200058, softcap=30.0` (fwd+bwd) | `102.4749` | **`75.1214`** | **`1.364x`** | **`-30.44 GiB`** (`36.8->5.6 GiB`) | **`abs_Δloss=0.0`**, `max\|Δgrad\|=4.47e-8`, `cos=0.999993` |
| **`+frozen_bank`** (`FrozenBankCache`, 6-pass loop) | `NVFP4 [64, 4608, 2304]`, `T=8192` (`dequantize_bank_triton`, `1` dequant delta*) | `5.7955` | **`4.1375`** | **`1.401x`** | `-36 MiB` | **`max\|Δout\|=0.0`, `max\|Δgrad\|=0.0` (BIT-EXACT)** |
| **`+frozen_bank`** (standalone dequant latency) | `NVFP4 [64, 4608, 2304]` / `[16, 4608, 4608]` / `MXFP8 [64, 4608, 2304]` | `1.662 / 0.849 / 1.663` ms per bank dequant | — | — | — | Confirms `2`–`5` redundant dequants cost `3.32–8.31 ms/layer` |
| **`+silitok_pack`** (in-container HALO `trl._pack_bfd`) | `20,000` docs (`18.51M` tok, `max_len=4096`, Gemma-4 `BOS=2`) | `392.5 ms` | **`65.1 ms`** | **`6.025x`** (`307k rows/s`, `284.1 M tok/s`) | — | **100% BIT-EXACT HALO `digest_rows()` SHA-256 (`1ea7c67c...`)** |

> [!NOTE]
> **`*` Honest `frozen_bank_cache` Harness Caveat:** In Run 2's `kernel_suite`, `HALO_OPT_FROZEN_CACHE` was unset (defaulting to `True`), so `maybe_patch_frozen_bank` automatically cached HALO's `_FrozenBankGroupedMM` inside the baseline reference too. Consequently, 3-pass showed `1.005–1.008x` (both sides performed 1 dequant) while 6-pass loop showed `1.401x` (`5.7955 -> 4.1375 ms`, saving exactly one `1.662 ms` manual dequant). We fixed `infra/modal_kernel_suite.py` post-Run-2 to call `bank.dequantize_linear()` directly on the uncached baseline for Day-2 EP2/EP4 runs.

---

## 4. Telemetry Disclaimer & Day-2 Next Targets

> *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*

**Highest-ROI Day-2 Follow-Ups:**
1. Run full official interleaved `compare.py run inkling2-mini-sft-lora-1gpu --repeats 3` on `1× H200` / `B200` with shape-guarded `+glu_combine +fused_head` (`HALO_OPT_FUSED_HEAD_MIN_TOKENS=4096`) across `1k..32k` (`b=1` & `b=max` — expecting higher `b=max` cells from our `-13.7 GiB` VRAM win!).
2. Fuse `Inkling2LoopBlockAttentionResidual` & `Inkling2LoopMessageGate` (called 96×/step across the 3-pass core loop) in Triton (`<150 LoC`).
3. Measure `gpt-oss-20b-sft-ep2` (`#267` 1-GEMM) and `inkling2-small-sft-lora-ep4` (`FrozenBankCache` live multi-GPU EP4) on `H200`/`B200`.
4. Port verified `wc-opti` modules onto clean `<lead>/halo-private` track branches (`opt/inkling2-glu-head`, `opt/gptoss-1gemm`, `opt/frozen-bank-cache`, `opt/arrow-tok-cpu16`) for 30-min GitHub App priority timestamping.
