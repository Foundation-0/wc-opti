# Round 03 Report: Live Modal `1x H200` NVFP4 Multi-Track Stacked Waterfall & Full `16`-Track `*-cpu16` Sweep (`Big Run 1`)

Full empirical evaluation of **`Foundation-0/wc-opti`** Round-03 optimizations stacking **`P2a` `TwoTierFrozenBankCache` + cured `K % 128 == 0` fused Triton NVFP4/MXFP8 dequantizer (`frozen_bank_k128.py`) + live `quant_row0_audit.py` + `P2b` Triton `AttnRes`/`MsgGate` + Day-1 `+glu_combine` & shape-guarded `+fused_head` (`MIN_TOKENS=4096`) + `P3` `GrpoTreePlan` + `P1` Rust `arrow_tok_pack`** against pinned untouched **`whitecircle/halo@competition`** (`v1.3.0`, commit `2e91de0e3aab1387d608845ecc3ec119c7924775`).

---

## 1. Environment, Provenance, Honest Scope & Exact Cost Ledger

| Field | Verified Value |
|---|---|
| Provider & Volume | Modal (`mlabs` profile), persistent volume `wc-opti-cache` (`/vol`, `0` local GPU usage) |
| Container Image | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`PyTorch 2.11.0+cu130`, `CUDA 13.0`, `Triton 3.6.0`, `Transformers 5.24.1`) |
| GPU Hardware | `1x NVIDIA H200` (`sm_90`, `143,771 MiB` VRAM, `700.00 W` cap, Driver `620.70.06`, `$4.54/hr`) |
| CPU Hardware | Modal `cpu=16` requested, `32 GiB` RAM (host reports `cpu_count=32`, `sched_affinity=32` SMT logical CPUs; Rayon sweep capped to `n_threads=min(16, 32)=16`, `$1.0103/hr`, `CUDA_VISIBLE_DEVICES=""`) |
| Pinned Upstream HALO | `whitecircle/halo@competition` (`v1.3.0`, `2e91de0e3aab1387d608845ecc3ec119c7924775`) |
| Novelty & Oracle Scope | **`N0`** (`anchor`: live `compare.py measure` on `Inkling-2-Mini`; `exact-nvfp4`: `8`-expert CPU-ref row-0/boundary probe + full `128`-expert GPU `torch.equal` `Δ=0.0` on `3` `nvfp4` banks; `exact-standalone`: `16/16` `*-cpu16` SHA-256 `digest_rows()` vs 3-pass ref; `sampled`: 36-layer `Qwen3-4B` `P3` BF16 scoring) |
| **`1x H200` Cumulative Spend** | **`$2.6463`** (`<= $3.00` GPU cap: `r1` `18.0 s` `$0.0227` R5 broadcast fix + `r2` `1,692.147 s` [`28.2 min`, HALO `<30 min` compliant, `+3.2 min` over prereg `<=25 min`; launcher `2160 s` / inner `1860 s`] `$2.1340` core waterfall/audit/P3 + `r3` `388.224 s` `$0.4896` `16384x1` headroom) |
| **`CPU16` Cumulative Spend** | **`$0.5465`** across 5 runs (`+$0.0465` over `$0.50` soft sub-cap: `r1` `$0.0965` caught live Gemma-4 missing `BOS=2`; `r2` `1,226.0 s` `$0.3441` under earlier `~1200 s` cache-warming timeout committing 8 tokenizers + `274 MiB` FineWeb-Edu + `Qwen3-4B` before `R3_CPU16_TIMEOUT_S` was pinned to `240 s`; `r3`/`r4` `$0.0744` tuning; clean `16/16` sweep `r5` `112.209 s` = **`$0.0315`**) |
| **Total Round 03 Modal Spend** | **`$3.1928`** (**`91.2%`** of **`$3.50`** total cap; `0` local GPU usage) |

- **Honest `EP=1` NVFP4 Scope Disclosure:** Stock HALO `v1.3.0` gates `frozen_quantized_experts` to `ep_size >= 2` and loads `thinkingmachines/Inkling-2-Mini` at `EP=1` as dequantized BF16 (`87.668 GiB` @ `8192x1`, `125.992 GiB` @ `16384x1`). Round 03 enables `EP=1` frozen NVFP4/MXFP8 banks via the toggleable overlay hook (`HALO_OPT_EP1_FROZEN_NVFP4=1` in `src/wc_opti/round3_hooks.py`) and reports exact apples-to-apples speedups, VRAM deltas, loss parity, and `20 Hz` NVML energy against **BOTH** untouched stock HALO BF16 (`bf16_stock_halo`) and stock HALO NVFP4 frozen-bank baseline (`nvfp4_baseline`).
- **Real Checkpoint Format Discovery:** Inspecting all 24 layers of `thinkingmachines/Inkling-2-Mini` revealed **mixed `NVFP4` (`20` layers) + `MXFP8` (`4` layers)** (`14.594 GiB` packed across 48 banks), where **both** `NVFP4` and `MXFP8` `down_proj` banks have `K=1152 = 9 * 128` (`k1152_eager_warnings=2` on stock HALO -> **`0`** with `frozen_bank_k128.py`).
- **Unmeasured Preregistration Kill Gates (`signals` & `PINNED_CPU_LIMIT`):** Two fail-closed preregistration gates were **not** instrumented/logged in Round 03 artifacts and remain open: (1) HALO `judging.py` `signals <= 1.25%` (`results.json` verifies `step1_loss_rel_diff <= 1.0%`, `mean_loss_rel_diff <= 0.5%`, `batch_digests = exact match`, and `data_verification = exact match`, without extracting `signals`), and (2) `PINNED_CPU_LIMIT <= 1.05` OS CPU-time/wall ratio (`pinned_worker_env()` enforces `TOKENIZERS_PARALLELISM=false`, `RAYON_NUM_THREADS=1`, and Rayon caps `n_threads=16` on `cpu_count=32` / `sched_affinity=32`, without measuring process CPU utilization).
- **Deferred / Unexecuted Preregistration Scope (`Big Run 1` `$3.50` Cap):** Under the `$3.50` Big-Run-1 cap, Round 03 executed `1x H200` (`1024x1`, `8192x1`, `16384x1`, single 25-step `b=1` runs), `Qwen3-4B` `P3` (`1x H200`), `24L` real NVFP4/MXFP8 lifecycle, and the standalone direct-kernel `CPU16` sweep. The following preregistered arms/gates remain **deferred**: (1) **Arm A1** `inkling2-small-sft-lora-ep4` (`4x H200`/`4x B300`), (2) **Arm A3** `muse-spark-open-nvfp4-ep4-lora` / `ep8` (`4x`/`8x H200` or `B300`), (3) **Arm A4** `gpt-oss-20b` & `gemma4-26b-a4b` GPU E2E (`sft-ep2` / `offline-grpo-ep8`), (4) full `inkling2-mini-sft-lora-1gpu` grid cells `32k`, `b=max`, `--repeats 3`, and the `0.99x` repeat-median anti-regression gate (single-run `1024x1` vs BF16 is `0.9972x >= 0.99x`), and (5) **Arm B** live HALO `datasets.map(num_proc=16)` worker-pool execution.

---

## 2. Arm A: Live `1x H200` E2E NVFP4 Stacked Waterfall (`inkling2-mini-sft-lora-1gpu`, `compare.py measure`)

Measured over `25` steps (`n=20` steady steps `6..25` for throughput/latency) with **whole-subprocess-wall** `20 Hz` `pynvml` telemetry (`load + compile + 5 warmup + 25 steps`) and `HALO_OPT_FUSED_HEAD_MIN_TOKENS=4096`. Every stage achieved **`batch_digests = 100% exact match`** and **`data_verification = exact match`** (`signals <= 1.25%` not extracted in this round; see §1).

### 2.1 Primary Ablation Waterfall (`8192x1`, `163,840` steady tokens, `n=20`)

| Stage | Tok/s/GPU | vs NVFP4 Base | vs BF16 Stock | Med / Mean +- Std (ms) | Peak Alloc / Res (GiB) | Res Δ vs BF16 | Step-1 / Mean Loss Δ vs BF16 | `20 Hz` NVML Whole-Run (`W` / `J/step [÷25]` / `tok/J` / `Wh`) | Hooks (`P2a[ev]` / `P2b` / `K1152w`) |
|---|---:|---:|---:|---|---:|---:|---|---|---|
| **`bf16_stock_halo`** (`HALO v1.3.0`) | `2,725.14` | `1.9654x` | `1.0000x` | `2,987.32` / `3,006.09 +- 84.71` | `84.212 / 87.668` | `0.000` | `0.000%` / `0.000%` | `342.81 W` / `2,208.42 J` / `3.709` / `15.336 Wh` | `0[0]` / `0/0` / `0` |
| **`nvfp4_baseline`** (stock NVFP4) | `1,386.55` | `1.0000x` | `0.5088x` | `5,908.35` / `5,908.18 +- 3.09` | `53.244 / 56.631` | `-31.037` | `0.047%` / `0.029%` | `421.04 W` / `3,480.10 J` / `2.354` / `24.167 Wh` | `0[0]` / `0/0` / `2` |
| `nvfp4_glu_head` (`+glu+head`) | `1,458.77` | `1.0521x` | `0.5353x` | `5,573.02` / `5,615.71 +- 194.72` | `40.067 / 40.615` | `-47.053` | `0.124%` / `0.056%` | `415.46 W` / `3,276.84 J` / `2.500` / `22.756 Wh` | `0[0]` / `0/0` / `2` |
| `nvfp4_glu_head_p2b` (`+P2b`) | `1,567.18` | `1.1303x` | `0.5751x` | `5,227.46` / `5,227.22 +- 2.37` | **`32.042 / 33.055`** | **`-54.613`** | `0.065%` / `0.024%` | `337.55 W` / `3,329.31 J` / `2.461` / `23.120 Wh` | `0[0]` / `5376/4801` / `2` |
| `nvfp4_glu_head_p2a` (`+P2a+K128`) | `2,989.70` | `2.1562x` | `1.0971x` | `2,739.85` / `2,740.07 +- 3.66` | `63.443 / 63.684` | `-23.984` | `0.124%` / `0.056%` | `392.62 W` / `1,883.12 J` / `4.350` / `13.077 Wh` | `7392[0]` / `0/0` / **`0`** |
| **`nvfp4_full_stack`** (**ALL FOUR ENABLED**) | **`3,443.67`** | **`2.4836x`** | **`1.2637x`** | **`2,379.15`** / `2,378.86 +- 4.22` | **`55.348 / 55.594`** | **`-32.074`** | **`0.065%` / `0.024%`** (`0.018%`/`0.006%` vs NVFP4) | **`377.85 W` / `1,642.08 J` (`-52.82%` vs NVFP4, `-25.64%` vs BF16) / `4.989 tok/J` / `11.403 Wh`** | **`7392[0]`** (`t1=5330, t0=696`) / **`5376/4801`** / **`0`** |

- **Zero-Drift Proof of `P2a + K128` Over 25 Live Steps:** Comparing `nvfp4_glu_head` vs `nvfp4_glu_head_p2a` yields **identical** 6-decimal losses (`step1=1.077782`, `mean=0.850464`), and comparing `nvfp4_glu_head_p2b` vs `nvfp4_full_stack` likewise yields **identical** 6-decimal losses (`step1=1.079826`, `mean=0.850737`) — confirming `P2a` Kirchhoff caching and IEEE `_mul_rn` `K=1152` Triton dequantization preserve exact numerics across live training.
- **Whole-Subprocess NVML Window & Integrator Disclosure:** E2E `20 Hz` `pynvml` telemetry wraps the **entire `compare.py measure` subprocess wall** (model load + compile + 5 warmup + 25 steps; `wall_s`) and divides `energy_joules / 25` (and `25 * seq_len * batch` for `tok/J`), whereas throughput/latency reflect steady steps `6..25` (`n=20`). For example, `8192x1` `nvfp4_full_stack` spans `wall_s=108.645 s` vs `sum(raw_step_times_s)=66.297 s`, and `nvfp4_glu_head_p2b`'s `76.381432 s` step-1 compile spike (`wall_s=246.576 s`) pushes its whole-run `3,329.31 J/step` above `nvfp4_glu_head` (`3,276.84 J/step`) despite faster steady step time (`5,227.46` vs `5,573.02 ms`). Cross-stage `J/step` deltas (`-52.82%` / `-25.64%`) therefore include one-time startup/compile energy (steady-window NVML slicing is deferred to the next GPU pass). Additionally, `nvml_harness._integrate_joules` integrates trapezoidally over `[first_ts, last_ts]` (dropping `<= ~50 ms` boundary intervals) while `mean_watts = energy_joules / wall_s`.
- **Hook Counter Scope Note:** `_parse_hook_telemetry` logs explicit firing counters for `P2a` (`7392[0]`), `P2b` (`5376/4801`), and `K1152` (`0` warnings), whereas `+glu_combine` and `+fused_head` (`MIN_TOKENS=4096`) have no dedicated firing counter in `hook_telemetry` and are corroborated by the `nvfp4_glu_head` ablation step (`-47.053 GiB` vs BF16 / `-16.016 GiB` vs `nvfp4_baseline`, `+5.21%` speedup).

### 2.2 Short-Sequence Cell (`1024x1`), Long-Sequence Headroom Unlock (`16384x1`) & Multi-Point Geomeans

| Cell & Stage | Tok/s/GPU | vs NVFP4 Base | vs BF16 Stock | Med Step (ms) | Peak Alloc / Res (GiB) | Res Δ vs BF16 | Fits `80G` / `94G`? | Step-1 / Mean Loss Δ vs BF16 | `20 Hz` NVML Whole-Run (`W` / `J/step [÷25]` / `tok/J` / `Wh`) |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| `1024x1` `bf16_stock_halo` | `1,112.41` | `3.7715x` | `1.0000x` | `920.88` | `53.628 / 54.490` | `0.000` | Yes / Yes | `0.000%` / `0.000%` | `183.59 W` / `668.55 J` / `1.532` / `4.643 Wh` |
| `1024x1` `nvfp4_baseline` | `294.95` | `1.0000x` | `0.2651x` | `3,471.76` | `22.660 / 23.123` | `-31.367` | Yes / Yes | `0.579%` / `0.022%` | `340.41 W` / `1,925.82 J` / `0.532` / `13.374 Wh` |
| **`1024x1` `nvfp4_full_stack`** | **`1,109.30`** | **`3.7610x`** | `0.9972x` | **`910.95`** | **`44.521 / 44.979`** | **`-9.511`** | Yes / Yes | `0.525%` / `0.072%` (`0.054%`/`0.050%` vs NVFP4) | `187.59 W` / **`570.75 J`** (`-70.36%` vs NVFP4, `-14.63%` vs BF16) / `1.794` / `3.964 Wh` |
| `16384x1` `bf16_stock_halo` | `2,617.91` | — | `1.0000x` | `6,256.38` | `119.165 / 125.992` | `0.000` | **NO / NO (OOM)** | `0.000%` / `0.000%` | `410.88 W` / `4,240.54 J` / `3.864` / `29.448 Wh` |
| **`16384x1` `nvfp4_full_stack`** | **`3,287.45`** | — | **`1.2558x`** | **`4,984.80`** | **`67.725 / 68.270`** | **`-57.722`** | **YES / YES** | **`0.082%` / `0.010%`** | `409.06 W` / **`3,113.36 J`** (`-26.58%`) / **`5.262 tok/J`** / `21.621 Wh` |
| **`16384x1` `nvfp4_full_stack_tier0`** | **`3,138.81`** | — | **`1.1990x`** | `5,218.73` | **`45.861 / 46.297`** | **`-79.695`** | **YES (`<48G`!) / YES** | **`0.082%` / `0.010%`** | `424.47 W` / **`3,204.93 J`** (`-24.42%`) / `5.112 tok/J` / `22.256 Wh` |

- **Multi-Point E2E Geomeans (`nvfp4_full_stack`):**
  - **2-Point Geomean (`1024x1`, `8192x1`) vs `nvfp4_baseline`:** **`3.0563x` (`+205.63%`)**.
  - **3-Point Geomean (`1024x1`, `8192x1`, `16384x1`) vs untouched `bf16_stock_halo`:** **`1.1653x`** raw / **`1.1664x` (`+16.64%`)** HALO `1%` noise-floor-clamped, while unlocking **`16384x1` fit under `80 GiB` H100 & `94 GiB` cap** (`125.992 -> 68.270 GiB` full stack, **`46.297 GiB`** Tier-0 LIFO `0 B` cross-layer, `t0_hits=2,496`, `evict=0`).

---

## 3. Arm B: Live `1x H200` `quant_row0_audit`, `K=1152` Fused Triton Cure, Real `24L` `P2a` & Real `Qwen3-4B` `P3`

### 3.1 Live `quant_row0_audit.py` & `K=1152` Cure on Real `Inkling-2-Mini` Checkpoint Banks (`31.38 s`)

- **Real Checkpoint Row-0 & Boundary-Tile Audits (`NVFP4`: `8`-Expert CPU-Ref Probes + Full `128`-Expert GPU `torch.equal` `Δ=0.0` vs Stock HALO):**
  - `layer0_gate_up_k2304` (`nvfp4`, `[128, 2304, 2304]`, `tile_k=256`): **PASS** (`row0_ref_max_abs=0.0`, `boundary_tile_max_abs=0.0` on `bank.data[:8]`; `full_128e_bit_exact_vs_stock_halo=true` across all `128` experts).
  - `layer0_down_k1152` (`nvfp4`, `[128, 2304, 1152]`, `tile_k=128`): **PASS** (`row0_ref_max_abs=0.0`, `boundary_tile_max_abs=0.0` on `bank.data[:8]`; `full_128e_bit_exact_vs_stock_halo=true` across all `128` experts).
  - `layer6_down_k1152` (`nvfp4`, `[128, 2304, 1152]`, `tile_k=128`): **PASS** (`row0_ref_max_abs=0.0`, `boundary_tile_max_abs=0.0` on `bank.data[:8]`; `full_128e_bit_exact_vs_stock_halo=true` across all `128` experts).
  - **Audit Scope Disclosure (`8`-Expert Probe & `MXFP8` Banks):** `audit_nvfp4_bank_row0` probed the first `8` of `128` experts (`bank.data[:8]`) against CPU reference, while the separate `torch.equal(w_stock, w_k128)` parity check spanned all `128` experts (`Δ=0.0`). All `3` `row0_audits` and `k1152_single_dequant` entries are strictly `quant_format="nvfp4"`; the checkpoint's `8` `mxfp8` banks (`4` `dn:mxfp8:K1152`, `4` `gu:mxfp8:K2304`) were exercised live across the 24L lifecycle and E2E training (`0` eager warnings, 6-decimal loss identity) plus CPU `mxfp8` `K=1152` subnormal unit tests (`tests/test_opti_r3.py`), while dedicated GPU `mxfp8` row-0/single-dequant entries are deferred to the next GPU pass.
  - **Live GPU R5 Fault-Injection Controls:** **`6 / 6` (`100%`) CAUGHT** (`ROW0_SCALE_PARITY_FAIL`, `BOUNDARY_TILE_PARITY_FAIL`, `ROW0_BATCH_DRIFT`, `ROW0_SINGLETON_DRIFT`, `NON_DETERMINISTIC`, `NON_FINITE_OUTPUT`).
- **Single-Bank `K=1152` Dequant (`[128, 2304, 1152]` `nvfp4`):** Stock HALO eager **`20.0918 ms`** (`1` warning, `3.197 J/call`, `sample_count=6`) -> `frozen_bank_k128` **`1.6841 ms`** (`0` warnings, `0.440 J/call`, `sample_count=1` over `~42 ms < 50 ms` 20 Hz period) = **`11.930x` speedup**, bit-exact `Δ=0.0` (`k2304` Triton ref `1.6525 ms`).

| Real `24L` `Inkling-2-Mini` NVFP4/MXFP8 Lifecycle (`48` real banks, `14.594 GiB` packed, `288` calls) | Dequant Wall (ms) | Speedup vs Stock | Actual Dequants (`288`) | Peak Alloc (GiB) | Evicts / Inter-Layer T0 |
|---|---:|---:|---:|---:|---|
| `stock_uncached_k256_eager` (stock HALO `v1.3.0`) | `4,451.511` | `1.000x` | `288` (`0.0%` cut) | `17.157` | — / — |
| `uncached_k128_only` (`frozen_bank_k128` only) | `467.196` | **`9.528x`** | `288` (`0.0%` cut) | `17.157` | — / — |
| `p2a_tier0_0b_crosslayer_k128` (Tier-0 LIFO `0 B` + `K128`) | `311.715` | **`14.281x`** | `192` (`-33.33%`) | `17.157` | `0` / `0 B` |
| `p2a_kirchhoff_24g_k128_step1` (Kirchhoff `24 GiB` + `K128`, Step 1) | `118.156` | **`37.675x`** | `72` (`-75.00%`) | `39.938` | `0` / `0 B` |
| **`p2a_kirchhoff_24g_k128_steady`** (Kirchhoff `24 GiB` + `K128`, Steady) | **`77.794`** | **`57.222x`** | **`48` (`-83.33%`)** | `39.938` | **`0` / `0 B`** |

- **Microbench Telemetry & Cache-Stats Notes:** In `results.json`, `24L` `steady`/`step1`/`tier0` NVML records have sparse `sample_count = 2/3/7` and pass synthetic `total_tokens=8192` for a dequant-only microbench. Furthermore, `p2a_kirchhoff_24g_k128_step1` and `p2a_kirchhoff_24g_k128_steady` shared cache instance `c_24g`, so `steady`'s stored `tier1_hits=408`, `tier0_hits=48`, and `misses=120` (`576 = 2 × 288` calls) are cumulative across Step 1 + Steady, while `actual_dequants=48` (`-83.33%`) and `dequant_wall_ms=77.794` are strictly per-run.

### 3.2 Second Official GPU Track (`opt-hf`): Live Real `Qwen/Qwen3-4B-Instruct-2507` (`36L`, `V=151,936`) `P3` `GrpoTreePlan` (`46.91 s`)

| Shape (`G=8`, full 36L fwd+bwd, grad ckpt) | Token Cut | Flat (ms) | `P3` Tree (ms) | Speedup | VRAM Δ (MiB) | `20 Hz` NVML (`J/step`: Flat -> Tree, `tok/J`) | Sibling Leak (`c0` / `c1` mut) | BF16 `mean / max\|Δlogp\|`* |
|---|---:|---:|---:|---:|---:|---|---|---|
| `G=8, P=512, L=328` (`6,720 -> 3,136`) | `2.143x` | `555.935` | **`357.237`** | **`1.556x`** | `+25.7` | `383.22 -> 246.70 J` (`-35.6%`, `17.54 -> 27.24`) | **`0.0`** / `12.6137` | `0.016689` / `0.199385` |
| `G=8, P=1024, L=512` (`12,288 -> 5,120`) | `2.400x` | `1,000.217` | **`641.082`** | **`1.560x`** | **`-927.3`** | `675.18 -> 446.88 J` (`-33.8%`, `18.20 -> 27.50`) | **`0.0`** / `10.7046` | `0.016508` / `0.212984` |

- `*` **Honest Parity Disclosure (`Qwen3-4B` `36L` BF16):** Flat scoring dispatches PyTorch FlashAttention (`is_causal=True`), whereas the explicit 4D additive tree mask dispatches SDPA's math/mem-efficient kernel with distinct BF16 reduction order across 36 QK-Norm layers (`mean |Δlogp|=0.0165`, `max=0.2130`; exact `0.0` FP32 parity was verified in Round 02 and sibling cross-talk is strictly **`0.0`**). Replacing the 4D float mask with HALO's FlexAttention/tree block-mask is the clean next step to tighten 36L BF16 `max|Δlogp| <= 5e-4`.

---

## 4. Arm C: Standalone Direct-Kernel `16`-Track `*-cpu16` Sweep (`P1` `arrow_tok_pack.py` on Real `FineWeb-Edu`, `cpu=16` / `32` Logical CPUs)

Evaluated via standalone in-process direct-kernel sweep (`_run_direct_p1_sweep`: `tokenize_and_pack_arrow` vs `reference_three_pass_tokenize_pack`, `250` docs `pinned_1t`, plus one `16T` Rayon subprocess on `1,500` docs, `n_threads=16` on `cpu_count=32` / `sched_affinity=32`) across **ALL `16` official `rows.yaml` `*-cpu16` tracks** (`14` primary + `2` Muse Spark extended) on real `HuggingFaceFW/fineweb-edu` (`sample/10BT/000_00000.parquet`, `max_length=4096`, `append_eos=true`, `add_special_tokens=false`, `pack_batch_rows=1000`, `~1,000` tokens/doc). This did **not** invoke HALO's live `datasets.map(num_proc=16)` worker pool.

| Official `rows.yaml` Row ID | Track | `pinned_1t` Ref -> Opt (s) | `1T` Speedup | `1T` Mtok/s | `16T` Rayon (s) | `16T` vs `1T` Ref | `16T` Mtok/s | `digest_rows()` SHA-256 (`1T` / `16T`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `gpt-oss-20b-tokenization-cpu16` | `opt-gpt-oss` | `0.4837 -> 0.4067` | `1.189x` | `0.498` | `0.6588` | `4.405x` | `2.013` | `6f02f82f0e8e` (**EXACT / EXACT**) |
| `gpt-oss-20b-data-processing-cpu16` | `opt-gpt-oss` | `0.5764 -> 0.4241` | `1.359x` | `0.478` | `0.5826` | `5.935x` | `2.276` | `c855f56cb43f` (**EXACT / EXACT**) |
| `gemma4-26b-a4b-tokenization-cpu16` | `opt-gemma` | `0.4813 -> 0.4845` | `0.994x` | `0.431` | `0.5766` | `5.008x` | `2.362` | `436f382c9f58` (**EXACT / EXACT**) |
| `gemma4-26b-a4b-data-processing-cpu16` | `opt-gemma` | `0.5916 -> 0.4758` | `1.243x` | `0.439` | `0.5684` | `6.245x` | `2.396` | `671c5e8a9438` (**EXACT / EXACT**) |
| `mistral-small-4-tokenization-cpu16` | `opt-mistral` | `0.4523 -> 0.3974` | `1.138x` | `0.529` | `0.6261` | `4.334x` | `2.190` | `b8a81e841734` (**EXACT / EXACT**) |
| `mistral-small-4-data-processing-cpu16` | `opt-mistral` | `0.5449 -> 0.4087` | `1.333x` | `0.515` | `0.6493` | `5.035x` | `2.112` | `d9a84a353b34` (**EXACT / EXACT**) |
| `nemotron-3.5-lightning-tokenization-cpu16` | `opt-nemotron` | `0.4591 -> 0.4018` | `1.143x` | `0.523` | `0.5574` | `4.942x` | `2.460` | `74f630db86d6` (**EXACT / EXACT**) |
| `nemotron-3.5-lightning-data-processing-cpu16` | `opt-nemotron` | `0.5387 -> 0.4576` | `1.177x` | `0.460` | `0.5950` | `5.432x` | `2.305` | `d04368b97001` (**EXACT / EXACT**) |
| `inkling2-small-tokenization-cpu16` | `opt-inkling` | `0.6533 -> 0.5223` | `1.251x` | `0.425` | `0.6563` | `5.973x` | `2.192` | `83458ce25903` (**EXACT / EXACT**) |
| `inkling2-small-data-processing-cpu16` | `opt-inkling` | `0.6738 -> 0.5023` | `1.342x` | `0.442` | `0.6039` | `6.695x` | `2.382` | `f3aed51cec3e` (**EXACT / EXACT**) |
| `qwen3-4b-tokenization-cpu16` | `opt-hf` | `0.7563 -> 0.5894` | `1.283x` | `0.355` | `0.6695` | `6.777x` | `2.036` | `d9b5bec243ad` (**EXACT / EXACT**) |
| `qwen3-4b-data-processing-cpu16` | `opt-hf` | `0.7008 -> 0.5292` | `1.324x` | `0.395` | `0.6737` | `6.242x` | `2.024` | `c093d769ba80` (**EXACT / EXACT**) |
| `muse-glimmer-30b-tokenization-cpu16` | `opt-meta` | `0.5300 -> 0.4816` | `1.101x` | `0.422` | `0.5272` | `6.032x` | `2.521` | `42ca96cff340` (**EXACT / EXACT**) |
| `muse-glimmer-30b-data-processing-cpu16` | `opt-meta` | `0.6516 -> 0.4858` | `1.341x` | `0.419` | `0.5705` | `6.852x` | `2.329` | `9362d7139505` (**EXACT / EXACT**) |
| `muse-spark-open-tokenization-cpu16`* | `opt-meta` | `0.5137 -> 0.4432` | `1.159x` | `0.459` | `0.5756` | `5.355x` | `2.309` | `42ca96cff340` (**EXACT / EXACT**) |
| `muse-spark-open-data-processing-cpu16`* | `opt-meta` | `0.5814 -> 0.4484` | `1.297x` | `0.454` | `0.5691` | `6.129x` | `2.335` | `9362d7139505` (**EXACT / EXACT**) |

- **Honest Hypothesis B1 Miss & Scope Disclosure:** Preregistered Hypothesis B1 (`>= 1.50x` geomean by amortizing worker startup inside HALO's `datasets.map(num_proc=16)`) was **NOT met** here: `_run_direct_p1_sweep` replaced `datasets.map(num_proc=16)` with an in-process direct-kernel sweep, achieving a **`pinned_1t` geomean of `1.2252x` (`< 1.50x`)** (`1.2251x` primary-14; **`1.3007x`** `data-processing`; `1.1542x` `tokenization`, including a noise-floor `0.994x` on `gemma4-26b-a4b-tokenization-cpu16`). In contrast, the `16T` Rayon subprocess achieved **`5.6567x`** geomean vs `1T` reference (`2.01–2.52 M tok/s`). Live HALO `datasets.map(num_proc=16)` pool measurement and runtime `PINNED_CPU_LIMIT <= 1.05` CPU-utilization telemetry remain deferred.
- **Parity & Gemma-4 Contract Scope (`16 / 16` Bit-Exact vs 3-Pass Reference):** **`16 / 16` (`100%`) bit-exact `digest_rows()` SHA-256** against `reference_three_pass_tokenize_pack` (not live HALO `preparation.py`; independently confirming `muse-glimmer-30b` and `muse-spark-open` share identical hashes `42ca96cff340` / `9362d7139505`). Timed `cpu16` rows pass `add_special_tokens=False`; on a separate 32-doc probe of real `google/gemma-4-26B-A4B-it`, `tokenizer(text, add_special_tokens=True)` omitted `BOS=2` (emitted first token `818`), which `validate_docs_contract(..., GEMMA4_CONTRACT)` caught fail-closed, and prepending explicit `BOS=2` passed (`7,402` validated tokens).

---

## 5. Rounding Provenance, Energy Disclaimer & Deterministic Verification

- **Rounding Provenance:** Stored summary values in `results.json` were computed at float64 precision during live Modal execution prior to serializing inputs at 4–6 dp (`1024x1 bf16_stock_halo` `1,112.41` vs `1,112.40499` from 6-dp `raw_step_times_s`; loss diffs `0.0652/0.0179/0.0504` vs `0.0651/0.0180/0.0505`; `gemma4-26b-a4b-tokenization-cpu16` `0.994x` vs `0.4813/0.4845 = 0.9934`; `cpu16` tokenization geomean `1.1542x` from 3-dp `speedup_x` vs `1.1540x` from 4-dp `ref_s/opt_s`).

> *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*

Reproduce deterministic verification and R5 negative-control self-tests locally (`0` GPU):
```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_03_nvfp4_multitrack/verify.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/round_03_nvfp4_multitrack/verify.py --test
```
