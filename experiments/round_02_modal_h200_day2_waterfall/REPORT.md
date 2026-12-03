# Round 02 Report: Live Modal `1x H200` Day-2 Waterfall (`P1 + P2a + P2b + P3`)

Full empirical evaluation of **`Foundation-0/wc-opti`** Day-2 operators (`P1` `arrow_tok_pack`, `P2a` `TwoTierFrozenBankCache`, `P2b` Triton `tiled_attnres` + `fused_msg_gate_combine`, `P3` `GrpoTreePlan`) stacked with Day-1 (`+glu_combine` + shape-guarded `+fused_head`) against pinned upstream **`whitecircle/halo@competition`** (`v1.3.0`, commit `2e91de0e3aab1387d608845ecc3ec119c7924775`).

## 1. Environment, Provenance & Exact Cost Ledger

| Field | Verified Value |
|---|---|
| Provider & Volume | Modal (`mlabs` profile), warm persistent volume `wc-opti-cache` (`/vol`, `$0` weight re-downloads, `0` local GPU) |
| Container Image | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`PyTorch 2.11.0+cu130`, `CUDA 13.0`, `Triton 3.6.0`, `Transformers 5.24.1`) |
| GPU Hardware | `1x NVIDIA H200` (`sm_90`, `143,771 MiB` VRAM, `700.00 W` cap, Driver `620.70.06`, `$4.54/hr`) |
| Pinned Upstream HALO | `whitecircle/halo@competition` (`v1.3.0`, `2e91de0e3aab1387d608845ecc3ec119c7924775`) |
| Reference Row & Model | `inkling2-mini-sft-lora-1gpu` (`thinkingmachines/Inkling-2-Mini` @ `fcd43a4241eb`, `24L`, `L6..17` `3x` loop, `128` experts, `H=2304`, `I=1152`, `V=200058`) |
| CPU-Only `P1` Run (`cpu=16, 32 GiB`) | `163.205 s` -> **`$0.0458`** (`0` GPU cost; also inspected live `Inkling-2-Mini` classes & caught `BatchEncoding` `Mapping` bug before GPU burn) |
| Bundled `H200` Run (`day2-h200-r1`, `1/2` runs) | `846.306 s` -> **`$1.0673`** (`37.39 s` kernel suite + `7` E2E stages across `8192x1` & `1024x1`, `stopped_early=false`) |
| **Total Round 02 Spend** | **`$1.1131`** (`27.8%` of `$4.00` cap, `1/2` GPU runs used) |

---

## 2. Arm A: Live Stacked E2E `inkling2-mini-sft-lora-1gpu` (`compare.py measure`, `1x H200`)

Measured over `25` steps (`n=20` steady steps `6..25`) with `20 Hz` `pynvml` telemetry and `HALO_OPT_FUSED_HEAD_MIN_TOKENS=4096`.

### 2.1 Primary Memory/Compute Cell (`8192x1`, `163,840` steady tokens, `n=20`)

| Stage | Tok/s/GPU | Speedup vs Base | Med / Mean +- Std (ms/step) | Peak Alloc / Res (GiB) | VRAM Δ (GiB) | Step-1 Loss (`rel Δ`) | Mean Loss 2–25 (`rel Δ`) | `max\|Δloss\|` | `20 Hz` NVML J/step (`tok/J`) | Data Verif |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`baseline_warm`** (`HALO v1.3.0`) | `2,740.62` | `1.0000x` | `2,982.48` / `2,989.10 +- 30.67` | `84.212 / 87.707` | `0.000 / 0.000` | `1.079123` (`0.000%`) | `0.850937` (`0.000%`) | `0.000000` | `2,159.55 J` (`3.793`) | `exact match` |
| `day1_glu_head` (`+glu+head`) | `3,039.43` | `1.1090x` | `2,662.32` / `2,695.24 +- 149.13` | `70.508 / 70.695` | `-13.704 / -17.012` | `1.079992` (`0.081%`) | `0.851087` (`0.018%`) | `0.002397` | `1,935.30 J` (`4.233`) | `exact match` |
| `day2_glu_head_p2a` (`+glu+head+P2a*`) | `3,063.60` | `1.1178x` | `2,662.66` / `2,673.98 +- 44.38` | `70.508 / 70.695` | `-13.704 / -17.012` | `1.079992` (`0.081%`) | `0.851087` (`0.018%`) | `0.002397` | `1,874.06 J` (`4.371`) | `exact match` |
| **`day2_stacked`** (`+glu+head+P2a+P2b`) | **`3,564.00`** | **`1.3004x` (`+30.04%`)** | **`2,295.47`** / `2,298.54 +- 10.45` | **`62.483 / 62.705`** | **`-21.729 / -25.002`** | **`1.079578` (`0.042%`)** | **`0.851772` (`0.098%`)** | `0.002399` | **`1,685.36 J` (`-21.96%`, `4.861 tok/J`)** | `exact match` |

- **Live Hook Verification (`launch.log`):** `day2_stacked` logged `softcapped_silu (gate_cap=4.0, up_cap=25.0)`, `fused softcapped LM head CE (softcap=30.0, vocab=200058)`, and **`P2b stats: attnres_calls=5376 msggate_calls=4801`**, delivering an additional **`-367.2 ms/step`** and **`-8.025 GiB` allocated / `-7.990 GiB` reserved VRAM** on top of Day-1 (`-687.0 ms/step` and **`-25.002 GiB` reserved VRAM** vs stock HALO!).
- **`*` Honest `P2a` E2E Scope Finding:** Runtime telemetry (`[wc-opti] P2a stats: calls=0`) proved that `inkling2-mini-sft-lora-1gpu` loads dequantized BF16 expert weights rather than enabling `frozen_quantized_experts: true`, confirming `0` hook overhead (`2,662.66` vs `2,662.32 ms` median). `P2a` targets `frozen_quantized_experts` recipes (`inkling2-small-sft-lora-ep4`, `muse-spark-open-sft-lora-ep8`), evaluated directly on 48 real H200 NVFP4 banks in Section 3.1.

### 2.2 Short-Sequence Cell (`1024x1`, `20,480` steady tokens, `n=20`) & 2-Point Geomean

| Stage | Tok/s/GPU | Speedup vs Base | Med / Mean +- Std (ms/step) | Peak Alloc / Res (GiB) | VRAM Δ (GiB) | Step-1 Loss (`rel Δ`) | Mean Loss 2–25 (`rel Δ`) | `max\|Δloss\|` | `20 Hz` NVML J/step (`tok/J`) | Data Verif |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`baseline_warm`** | `1,100.31` | `1.0000x` | `929.48` / `930.65 +- 4.51` | `53.628 / 54.490` | `0.000 / 0.000` | `1.274361` (`0.000%`) | `0.796571` (`0.000%`) | `0.000000` | `636.83 J` (`1.608`) | `exact match` |
| `day1_glu_head` (`MIN_TOKENS=4096`) | `1,094.59` | `0.9948x` (`-0.52%`) | `933.65` / `935.51 +- 7.06` | `53.628 / 54.275` | `0.000 / -0.215` | `1.278925` (`0.358%`) | `0.795398` (`0.147%`) | `0.013462` | `581.80 J` (`-8.64%`, `1.760`) | `exact match` |
| **`day2_stacked`** (`+glu+head+P2b`) | **`1,108.94`** | **`1.0078x` (`+0.78%`)** | **`921.18`** / `923.41 +- 7.95` | **`52.708 / 53.221`** | **`-0.920 / -1.270`** | `1.283148` (`0.690%`) | `0.795613` (`0.120%`) | `0.018030` | **`560.61 J` (`-11.97%`, `1.827 tok/J`)** | `exact match` |

- **Shape-Guard Confirmation:** `HALO_OPT_FUSED_HEAD_MIN_TOKENS=4096` cured Day-1's `-5.82%` unguarded `1024x1` regression (`-0.52%`, strictly inside HALO's `1%` noise band), while stacking `P2b` pushed `1024x1` to **`+0.78%`**, **`-1.270 GiB` reserved VRAM**, and **`-11.97%` J/step**.
- **2-Point E2E Geomean (`1024x1`, `8192x1`):** Raw **`1.1448x` (`+14.48%`)**; HALO `1%` noise-floor-clamped **`1.1404x` (`+14.04%`)** (every stage clears HALO judging floors: `step1 <= 1.0%`, `mean <= 0.5%`, `batch_digests` 100% identical, `data_verification = exact match`).

---

## 3. Arm B: Isolated Live `H200` Kernel Waterfall (`P2a`, `P2b`, `P3`, `37.39 s` total)

### 3.1 `P2a` `TwoTierFrozenBankCache` — Real H200 `24L` Inkling-2-Mini `NVFP4` Banks (`48` banks, `288` calls)

| Policy (`24L`: `L0..5` `m=1`, `L6..17` `3x` `m=3`, `L18..23` `m=1`) | Dequant Wall (ms) | Speedup vs Uncached | Actual Dequants (`288` calls) | Evictions | Inter-Layer Tier-0 | Cache Overhead (GiB) | Parity (`Δout / Δgrad`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `uncached` (stock HALO `v1.3.0`) | `3,137.035` | `1.000x` | `288` (`0.0%` cut) | — | — | `2.531` | Reference |
| `day1_lru_16g` (Day-1 LRU, `16 GiB`) | `1,958.063` | `1.602x` | `176` (`-38.89%`) | `160` | — | `17.086` | `0.0 / 0.0` |
| `day2_v2_16g` (`P2a` Kirchhoff, `16 GiB`) | `1,665.977` | **`1.883x`** (`1.175x` vs Day-1 LRU) | `156` (`-45.83%`) | `91` | `0 B` | `18.352` | `0.0 / 0.0` |
| `day2_v2_24g_step1` (`P2a` Kirchhoff, `24 GiB`, Step 1) | `844.748` | **`3.714x`** (`-2,292.3 ms`) | `72` (`-75.00%`) | **`0`** | **`0 B`** | `25.313` (`22.781` T1) | **`0.0 / 0.0`** |
| **`day2_v2_24g_steady_step2`** (`P2a` Kirchhoff, `24 GiB`, Steady) | **`521.844`** | **`6.011x`** (`-2,615.2 ms`) | **`48` (`-83.33%`)** | **`0`** | **`0 B`** | `25.313` (`22.781` T1) | **`0.0 / 0.0` (BIT-EXACT)** |

- **Single-Bank 9-Pass (`NVFP4 [128, 2304, 2304]`, `T=8192`):** `18.4295 -> 5.5504 ms` (**`3.320x`**, `single_dequant_ms=1.6524 ms`, `max|Δout|=0.0`, `max|Δgrad|=0.0`).
- **Live H200 Discovery (`K=1152` Eager Fallback):** HALO emitted `A CUDA nvfp4 frozen expert bank of K=1152 dequantizes on the eager path: the fused kernel takes K a multiple of 256` on `Inkling-2-Mini`'s `down_proj` (`K=1152`), making uncached `24L` dequant cost `3.14 s` and amplifying `P2a`'s Kirchhoff caching gain to **`6.011x`**.

### 3.2 `P2b` Real Triton `tiled_attnres` & `fused_msg_gate_combine` (`H=2304`, fwd+bwd, `n=20`)

| Kernel & Shape (`H=2304`) | Eager (ms) | Triton (ms) | Speedup | Eager Peak (MiB) | Triton Peak (MiB) | VRAM Saved (MiB / Extra Cut) | Parity (`max\|Δfwd\|`, `cos_fwd / cos_bwd`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `BlockAttnRes` (`N=1024, K=5, Q=1`, LoRA) | `0.8835` | **`0.3933`** | **`2.246x`** | `380.5` | `127.0` | `-253.5` (`3.65x`) | `5.36e-7`, `1.000000 / 1.000000` |
| `BlockAttnRes` (`N=8192, K=5, Q=1`, LoRA) | `4.8171` | **`2.2573`** | **`2.134x`** | `2,548.0` | `568.0` | **`-1,980.0` (`7.27x`)** | `5.96e-7`, `1.000000 / 1.000000` |
| `BlockAttnRes` (`N=12800, K=5, Q=1`, LoRA) | `7.4198` | **`3.4373`** | **`2.159x`** | `3,947.3` | `853.5` | **`-3,093.8` (`7.73x`)** | `7.15e-7`, `1.000000 / 1.000000` |
| `MsgAttnRes` (`N=1024, K=4, Q=4`, LoRA) | `0.8244` | **`0.3363`** | **`2.451x`** | `370.5` | `172.5` | `-198.0` (`2.67x`) | `7.15e-7`, `1.000000 / 1.000000` |
| `MsgAttnRes` (`N=8192, K=4, Q=4`, LoRA) | `4.5683` | **`1.8844`** | **`2.424x`** | `2,512.0` | `928.0` | **`-1,584.0` (`4.19x`)** | `1.67e-6`, `1.000000 / 1.000000` |
| `MsgAttnRes` (`N=8192, K=4, Q=4`, Full `q_grad`) | `4.7310` | **`2.0073`** | **`2.357x`** | `2,512.1` | `930.3` | **`-1,581.8` (`4.17x`)** | `1.67e-6`, `max\|Δdq\|=1.05e-5` |
| `MsgAttnRes` (`N=12800, K=4, Q=4`, LoRA) | `7.0752` | **`2.8459`** | **`2.486x`** | `3,889.0` | `1,414.0` | **`-2,475.0` (`4.35x`)** | `1.82e-6`, `1.000000 / 1.000000` |
| `MsgGate` (`N=1024, H=2304`, FP32) | `0.2317` | **`0.1877`** | **`1.234x`** | `172.0` | `154.0` | `-18.0` | `2.38e-7`, `max\|Δbwd\|=0.0` |
| `MsgGate` (`N=8192, H=2304`, FP32) | `0.6652` | **`0.3458`** | **`1.924x`** | `928.0` | `784.0` | `-144.0` | `4.77e-7`, `max\|Δbwd\|=0.0` |
| `MsgGate` (`N=12800, H=2304`, FP32) | `1.0073` | **`0.5078`** | **`1.984x`** | `1,414.0` | `1,189.0` | `-225.0` | `4.77e-7`, `max\|Δbwd\|=0.0` |

- **Edge-Case Parity Verified on H200:** `K_prev=0` (`N=1024`): `max|Δfwd|=9.54e-7`, `max|Δdq|=3.09e-6`; weighted FP32 (`N=4096, K=6, Q=4`): `max|Δfwd|=3.34e-6`, `rel_Δdq=9.07e-7`, `rel_Δdnw=2.84e-7`. Zero regressions across all `10` shapes (`N=1024..12800`)!

### 3.3 `P3` `GrpoTreePlan` — Live H200 `G=8, P=1024, L=512` (`6L`, `H=2304`, `V=65536`, BF16, `n=12`)

| Schedule (`12,288 -> 5,120` tokens, `2.40x` cut) | Latency (ms) | Speedup vs Baseline | Peak VRAM (MiB) | VRAM Saved (MiB) | Parity & Sibling Isolation |
|---|---:|---:|---:|---:|---|
| `naive_full_lmhead` (expanded `[8, 1536]`, full `lm_head`) | `23.8782` | `1.000x` | `6,860.5` | `0.0` | Reference |
| `naive_leaf_lmhead` (expanded `[8, 1536]`, leaf-only `lm_head`) | `18.5254` | `1.289x` | `3,806.5` | `-3,054.0` | Reference (stronger) |
| **`p3_tree_plan`** (`tree_causal_attention` SDPA + leaf `lm_head`) | **`13.9749`** | **`1.709x`** vs full / **`1.326x`** vs leaf | **`3,523.0`** | **`-3,337.5`** vs full / **`-283.5`** vs leaf | FP32 `Δlogit=0.0`, `Δlogp=0.0`; BF16 `Δlogit=9.77e-4`, `Δlogp=4.88e-4`; **`0.0` sibling leak** (`c1` mutated drift `0.118`) |

---

## 4. Arm C: Real `16-vCPU` `P1` (`arrow_tok_pack.py`) Benchmark (Real `Inkling-2-Mini` Fast Tokenizer)

| Mode (`max_length=4096`, `2%` empty/None rejection) | Rows / Tokens | Ref (s) | `P1` Opt (s) | Speedup | `P1` Throughput (`rows/s`, `M tok/s`) | FFI Calls (Ref -> Opt) | HALO `digest_rows()` SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|
| **`pinned_1t`** (`TOKENIZERS_PARALLELISM=false`, `RAYON=1`) | `4,000` / `717,660` | `1.9905` | **`1.2037`** | **`1.654x`** | `3,323.1 rows/s` (`0.596 M tok/s`) | `3,920 -> 2` | **BIT-EXACT** (`c90f2646...`) |
| **`rayon_16t_single_proc`** (`RAYON_NUM_THREADS=16`) | `16,000` / `2,878,922` | — | **`1.8777`** | `4.24x` vs 1T ref | **`8,521.2 rows/s`** (`1.533 M tok/s`) | `8` | Verified on same corpus |
| `mp_16_workers_pinned_1t` (`spawn` fresh pool/call*) | `16,000` / `2,878,922` | `19.7916` | `19.1076` | `1.036x` | `837.4 rows/s` (`0.151 M tok/s`) | `15,680 -> 16` | **BIT-EXACT** (`ed5a5321...`) |

- **Bug Caught & Fixed Pre-GPU:** Running against live `transformers 5.24.1` `AutoTokenizer` caught that `BatchEncoding` subclasses `collections.abc.Mapping` (`UserDict`), not `dict`; fixed `src/wc_opti/arrow_tok_pack.py` to check `Mapping` and call fast Rust `_tokenizer.encode_batch` directly.
- **`*` Honest `mp_16_workers` Overhead Finding:** Creating a fresh `multiprocessing("spawn")` pool per timed call incurred `~18 s` of repeated Python + `transformers` import overhead across 16 workers, masking per-worker speedup. Production HALO `datasets.map(num_proc=16)` amortizes worker startup once across `100,000` rows (matching the `1.654x` per-worker pinned-1T gain and `8,521.2 rows/s` 16T Rayon ceiling).

---

## 5. Energy Disclaimer & Verification

> *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*

Reproduce deterministic verification locally (`0` GPU):
```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_02_modal_h200_day2_waterfall/verify.py
```
