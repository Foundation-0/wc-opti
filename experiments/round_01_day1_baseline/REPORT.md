# Round 01 Report: Day-1 Live Modal `1x H200` Baseline Waterfall (`+glu_combine` + `+fused_head`)

First live cloud GPU benchmark of **`Foundation-0/wc-opti`** (`main@9d77c37b3e39`) against pinned upstream **`whitecircle/halo@competition`** (`v1.3.0`, commit `2e91de0e3aab1387d608845ecc3ec119c7924775`), backfilled cleanly into the structured experiment ledger from `results/DAY1_MODAL_GPU_BENCH.md` and `results/day1_modal_gpu_metrics.json`.

## 1. Environment, Provenance & Exact Cost Ledger

| Field | Verified Value |
|---|---|
| Provider & Volume | Modal (`mlabs` profile), persistent volume `wc-opti-cache` (`/vol`, `0` local GPU usage) |
| Container Image | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`PyTorch 2.11.0+cu130`, `CUDA 13.0`, `Triton 3.6.0`, `Transformers 5.24.1`, `NGC 26.03`) |
| GPU Hardware | `1x NVIDIA H200` (`sm_90`, `143,771 MiB` VRAM, `700.00 W` cap, Driver `620.70.06`, `$4.54/hr`) |
| Reference Row & Model | `inkling2-mini-sft-lora-1gpu` (`thinkingmachines/Inkling-2-Mini` @ `fcd43a4241eb`, `25` steps, steady `6..25`) |
| CPU-Only Cache Prep | `234.48 s` (`0` GPU cost): pulled image, cached `20.19 GB` HF weights + canonical `1024`/`4096`/`8192` datasets on `/vol` |
| GPU Run 1 (`day1-h200-r1`) | `595.0 s` (`$0.7504` est.) — completed `1024x1` (`baseline`, `glu_combine`, `all_r1`) & `8192x1` (`baseline_r1`) |
| GPU Run 2 (`day1-h200-r2`) | `533.913 s` (`$0.6733` est.) — completed 4-module CUDA kernel suite + `8192x1` (`baseline_warm_r2`, `glu_combine`, `all`) + `1024x1` (`all_r2` unguarded) w/ `20 Hz` NVML |
| **Total Round 01 Spend** | **`$1.4237`** (`28.5%` of `$5.00` cap, `2/2` GPU runs, `1,128.913 s` GPU wall) |

---

## 2. Arm A: Live E2E `inkling2-mini-sft-lora-1gpu` Waterfall (`1x H200`)

### 2.1 Primary Memory/GLU Cell (`8192x1`, `163,840` steady tokens, steps `6..25`)

| Stage | Tok/s/GPU | Speedup vs Warm Base | Med Step (ms) | Peak Alloc / Res (GiB) | VRAM Δ (GiB) | Step-1 Loss (`rel Δ`) | Mean Loss 2–25 (`rel Δ`) | `max\|Δloss\|` | `20 Hz` NVML J/step (`tok/J`) | Data Verif |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `baseline_r1` (Run 1) | `2,733.34` | `0.9953x` | `2,981.28` | `84.212 / 87.727` | `0.000 / +0.020` | `1.079123` (`0.000%`) | `0.850937` (`0.000%`) | `0.000000` | — | `exact match` |
| **`baseline_warm_r2`** (Run 2) | `2,746.30` | `1.0000x` | `2,981.28` | `84.212 / 87.707` | `0.000 / 0.000` | `1.079123` (`0.000%`) | `0.850937` (`0.000%`) | `0.000000` | `2,188.16 J` (`3.744`) | `exact match` |
| **`glu_combine`** (`softcapped_silu`) | `3,053.02` | `1.1117x` (`+11.17%`) | `2,681.20` | `84.212 / 87.668` | `0.000 / -0.039` | `1.079992` (`0.081%`) | `0.850706` (`0.027%`) | `0.001847` | `2,049.75 J` (`-6.33%`, `3.997`) | `exact match` |
| **`all_glu_plus_fused_head`** | **`3,062.87`** | **`1.1153x` (`+11.53%`)** | **`2,665.78`** | **`70.508 / 70.695`** | **`-13.704 / -17.012`** | `1.079992` (`0.081%`) | `0.851087` (`0.018%`) | `0.002397` | **`2,010.34 J` (`-8.13%`, `4.075`)** | `exact match` |

- **Cross-Container Determinism:** `baseline_r1` vs `baseline_warm_r2` matched to `0.00 ms` median step time (`2,981.28 ms`) and `0.000000` `max|Δloss|`.
- **HALO Judging Floors:** `step1_loss` `0.081% <= 1.0%`, `mean_loss` `0.018% <= 0.5%`, `batch_digests` 100% identical, `data_verification = exact match`.

### 2.2 Short-Sequence Cell (`1024x1`, `20,480` steady tokens) & Honest `1k` Head Catch

| Stage | Tok/s/GPU | Speedup vs Base | Med Step (ms) | Peak Alloc / Res (GiB) | Step-1 Loss (`rel Δ`) | Mean Loss 2–25 (`rel Δ`) | Verdict |
|---|---:|---:|---:|---|---:|---:|---|
| **`baseline`** (Run 1) | `1,019.76` | `1.0000x` | `1,005.46` | `53.628 / 54.139` | `1.274361` (`0.000%`) | `0.796571` (`0.000%`) | Reference |
| **`glu_combine`** (Run 1) | **`1,076.05`** | **`1.0552x` (`+5.52%`)** | **`948.82`** | `53.628 / 54.393` | `1.278925` (`0.358%`) | `0.795398` (`0.147%`) | **WIN** |
| `all_r1_no_fused_head` | `1,065.10` | `1.0445x` (`+4.45%`) | `949.19` | `53.628 / 54.236` | `1.278925` (`0.358%`) | `0.795398` (`0.147%`) | **WIN** |
| `all_r2_unguarded_fused_head` | `960.39` | **`0.9418x` (`-5.82%`)** | `1,066.69` | `51.919 / 52.010` | `1.278925` (`0.358%`) | `0.795792` (`0.098%`) | **REGRESSION CAUGHT -> `MIN_TOKENS=4096`** |

- **Honest Regression Catch & Cure:** Unguarded `fused_head` at `1024x1` regressed `-5.82%` (`1,019.76 -> 960.39 tok/s`) due to chunked CE launch overhead when eager logits fit in `~1.7 GiB`. Added `HALO_OPT_FUSED_HEAD_MIN_TOKENS=4096` to `src/wc_opti/fused_head.py` (subsequently verified cured in Round 02).
- **2-Point E2E Geomean (`1024x1`, `8192x1`):** Measured `+glu_combine` = **`1.0831x`** (`+8.31%`); shape-guarded `+glu+head` projected = **`1.0848x`**.

---

## 3. Arm B: Isolated Live `H200` Kernel & `silitok` Ablations

| Kernel / Module | Shape / Workload | Baseline (ms) | `wc-opti` (ms) | Speedup | Peak VRAM Δ | Exact Parity |
|---|---|---:|---:|---:|---:|---|
| `glu_combine` (`Inkling2SoftcappedSwiGLU`) | `[8192, 4608]` (fwd+bwd) | `1.3214` | `0.1820` | **`7.258x`** | `-576.0 MiB` | `cos=1.000000` |
| `glu_combine` (`Inkling2SoftcappedSwiGLU`) | `[65536, 4608]` (fwd+bwd) | `9.6903` | `0.9271` | **`10.452x`** | `-4,608.0 MiB` | `cos=1.000000` |
| `gptoss_1gemm` (`#267`) | `E=32, H=2880, M=2880, T=32768` | `6.4575` | `6.1391` | **`1.052x`** | `0.0 MiB` | `max\|Δfwd\|=0.0` |
| `fused_head_softcap` | `S=8192, H=2304, V=200058, cap=30.0` | `102.4749` | `75.1214` | **`1.364x`** | **`-30.44 GiB`** | `abs_Δloss=0.0`, `max\|Δgrad\|=4.47e-8` |
| `frozen_bank_cache` (6-pass loop*) | `NVFP4 [64, 4608, 2304]`, `T=8192` | `5.7955` | `4.1375` | **`1.401x`** | `-36.0 MiB` | `0.0 / 0.0` bit-exact (`1.662 ms`/dequant) |
| `silitok_pack` (in-container HALO BFD) | `20,000` docs (`18.51M` tok, `BOS=2`) | `392.5` | `65.1` | **`6.025x`** | — | Bit-exact SHA-256 (`1ea7c67c...`, `307k rows/s`) |

- **`*` Honest Harness Caveat:** In Run 2's `kernel_suite`, `HALO_OPT_FROZEN_CACHE` defaulted `True`, caching `_FrozenBankGroupedMM` inside the baseline too; fixed post-Run-2 and fully measured uncached in Round 02 (`6.011x` steady).

---

## 4. Energy Disclaimer & Deterministic Local Verification

> *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_01_day1_baseline/verify.py
```
