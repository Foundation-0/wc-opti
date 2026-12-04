# ALETHEION SURGE Strike 2 — 2026 Three-Architecture Frontier Blackwell `B200` Study (`SiliQuant` Free-Gauge + `116`-Layer Cross-Architecture Spectral Tomography)

- **Study ID:** `EXP-B200-FRONTIER-2026-3ARCH` (`ALETHEION SURGE Strike 2`, R1 Offline Hardening Closure)
- **Date (UTC):** `2026-12-03`
- **Study Directory:** `$HOME/Projects/expedition/studies/nebius_b300_70b/`
- **Immutable Raw B200 Receipt SHA-256:** `6438975bae5c9f7f356a4b42fdbe61f77c73aa2d86245ad7b9907fc2591ea710` (`raw_b200_frontier_2026.json`, untouched original `1× NVIDIA B200` capture; `$0.00` marginal GPU spend in R1 hardening)
- **Canonical Verdict SHA-256:** `b66bb57202d1b822b9436ff5d09b3a5f659235192cd2bb08f46cba730f6e6348` (`STAGE1_VERDICT.json`, `payload_sha256: 218f324801a2463882c7978dc5bf6c6f747fe8f166d1187aecbd7152933f327d`)
- **Law-4 Novelty Classification:** **`N1`** (first live single-chip `NVIDIA B200` empirical measurement & cross-architecture classification of exact zero-runtime-op free-gauge groups, newly identified 2026 architectural obstructions & symmetries — `GptOss` live attention-sink invariance + clamped-biased `+1` SwiGLU obstruction, `Nemotron-3.5-Lightning` Mamba-2 Post-Norm `D^*` + gated-RMSNorm/SSM `GL` obstruction + degree-2 homogeneous `ReLU^2` quadratic gauge $W_{\mathrm{up}}\mapsto D^{-1}W_{\mathrm{up}},\; W_{\mathrm{down}}\mapsto W_{\mathrm{down}}D^2$ — and first `116`-layer cross-architecture `PR` / `G10_BBP` / `Krein` spectral tomography comparing Dense Transformer vs Sparse MoE vs Hybrid Mamba-2 SSM / `ReLU^2` MoE / Attention).
- **Overall Verdict:** **`PARTIAL_ARCHITECTURE_DEPENDENT`** (`engineering_integrity_passed = true`, `overall_pass = false`: **`3/6` strict cross-architecture gates `PASS`** [`G1`, `G5`, `G6`]; **`3/6` strict 3/3 gates `PARTIAL/FAIL`** [`G2` full-model BF16 fold drift `+0.02823` on `Nemotron-3.5`, `G3` `1/156` A1 `r5_shuffled_d_star` exception on `Ministral-3 L2 down_proj`, `G4` `Ministral-3` NVFP4 E2E regression & confounded `r5_shuffled_d_star`]; **`moe_hybrid_subset_pass = true`** across both `gpt-oss-20b-BF16` and `Nemotron-3.5-Lightning-30B-A3B`).

---

## 1. Provider Auth Audit, Approved Pivot & Compute Accounting (`0` Local GPU, `0` Secrets)

### 1.1 Nebius AI Cloud Auth-Scope Verification (`NEBIUS_SPENT = $0.00`, `NEBIUS_INSTANCES = 0`)
- Read-only live REST verification of `$HOME/Documents/aletheia/setup/chabi/nebius.txt` (and identical `nebius.odt`, read strictly in-memory via `utf-8-sig`, `0` secrets printed or stored) confirmed it is strictly a **Nebius AI Studio / Token Factory API key** scoped to an `aiproject-*` container (`eu-north1`), NOT a Nebius AI Cloud Compute credential (`project-*`):
  - `GET https://api.nebius.cloud/iam/v1/profiles` -> `HTTP 200` (`Service account for AI Studio API key`, `parentId: aiproject-*`).
  - `GET https://api.nebius.cloud/iam/v1/tenants` -> `HTTP 200 {}` (`0` AI Cloud tenants accessible).
  - `GET https://api.nebius.cloud/iam/v1/projects?parent_id=<aiproject>` & `/compute/v1/images` -> `HTTP 403 PermissionDenied`.
  - `GET https://api.nebius.cloud/compute/v1/{instances,platforms}?parent_id=<aiproject>` -> `HTTP 400 BadRequest` (`expected id type "project", got "aiproject"`).
  - **Future-Use Capability Confirmed (`$0.00` spent):** `api.tokenfactory.nebius.com/v1/{models,fine_tuning/jobs,batches,files}` all return `HTTP 200 OK` (`25` models).
- **Provider Accounting Scope Disclosure:** Inside `raw_b200_frontier_2026.json`, `provider="modal"`, `nebius_spent_usd=0.0`, and `nebius_instances=0` are **declared script metadata** (`provider_accounting_scope: declared_script_metadata_plus_wall_clock_arithmetic`), paired with the independent read-only REST auth audit above and exact wall-clock billing arithmetic (`536.45 / 3600 * 6.25 = $0.9313`).

### 1.2 Approved Blackwell `B200` Pivot, Exact Peak VRAM & Teardown (`ACTIVE_CONTAINERS = 0`)
- Under coordinator approvals `#6102` and `#6108`, Strike 2 ran on **Modal (`ahraz-arifuddin` profile, hard cap `<= $10.00`)** on **`1× NVIDIA B200` (`178.36 GiB` PyTorch / `179.06 GiB` NVML HBM3e, `sm_100`, `148` SMs, `torch 2.15.0+cu132`, `CUDA 13.2`, `transformers 5.25.1`, `safetensors 0.8.0`)** targeting **3 brand-new 2026 open-weight frontier architectures** (`0` legacy `Qwen2.5` models):
  1. **Dense 2026 Transformer:** `mistralai/Ministral-3-14B-Instruct-2512-BF16` (`13.5B`, `40L`, `H=5120`, `I=16384`, `32Q/8KV`, `d_h=128`, `25.98 GiB` alloc / `33.523 GiB` NVML)
  2. **Pure Sparse MoE + Attention Sinks + Clamped-Biased SwiGLU:** `unsloth/gpt-oss-20b-BF16` (`20.9B`, `24L` = `12` sliding + `12` full, `H=2880`, `64Q/8KV`, `d_h=64`, `32` routed experts/layer, `38.96 GiB` alloc / `53.615 GiB` NVML, `attn_implementation="eager"` preserving live sinks)
  3. **Hybrid Mamba-2 SSM + Attention + `ReLU^2` Gateless MoE:** `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`31.6B`, `52L` = `23` Mamba-2 + `23` `ReLU^2` MoE [`128` routed + `1` shared experts] + `6` Attention, `H=2688`, `I=1856`, `32Q/2KV`, `d_h=128`, `58.84 GiB` alloc / `104.471 GiB` NVML)
- **Exact Compute Spend, Allocator-vs-NVML Peak VRAM & Teardown Residuals:**
  - **Final Verified 3-Architecture `B200` Capture (`ap-fZliEOqmybVUIarzj7ICfL`, preserved raw receipt `6438975b...`):** `total_wall_s = 536.45 s` (`8.94 min`) @ `$6.25/hr` = **`$0.9313`** (`<= $10.00` cap).
  - **Dual Peak VRAM Accounting:** PyTorch allocator peak (`allocated_peak_vram_gib` = `torch.cuda.max_memory_allocated()`) is **`74.683 GiB`**, while peak NVML physical GPU memory occupancy (`nvml_peak_used_gib` on `Nemotron-3.5-Lightning-30B`) is **`104.471 GiB`** (`+29.788 GiB` CUDA context / caching allocator / kernel workspace overhead). Both are tracked separately in `STAGE1_VERDICT.json`.
  - **Honest Teardown Memory Accounting:** Per-model in-frame teardown residuals grew monotonically across the three models inside the original capture (`1,497.853 MiB` [`5.63%`] -> `3,412.808 MiB` [`8.55%`] -> `5,367.186 MiB` [`8.91%`] of loaded VRAM; verifier cap tightened to `<= 10%` with explicit `in_frame_residual_monotonic_growth: true`), while **`post_process_teardown_vram_mib = 0.0 MiB`** occurred after `del u64_f32, u128_f32; gc.collect(); torch.cuda.empty_cache()` at process exit. Explicit local-ref clearing (`ly2 = ly1 = ly_m = ly_e = ly_a = ly = None`) has been added to `modal_b200_frontier_2026.py` for any future GPU run.
  - **All-In Session Modal Spend (including pre-flights & cancelled pre-pivot run):** `~$1.48` (`$0.9313` final + `~$0.066` pre-flights + `~$0.312` cancelled pre-`#6108` run + `~$0.165` initial run + `~$0.001` CPU metadata probes), strictly `<= $10.00` cap; **`$0.00`** spent in R1 offline closure.
  - **Zero Orphaned Resources Verified:** `ACTIVE_CONTAINERS = 0`, `NEBIUS_SPENT = $0.00`, `NEBIUS_INSTANCES = 0`, `0` local GPU usage.

---

## 2. Arm A — `Moissanite-Labs/SiliQuant` 2026 Three-Architecture Free-Gauge Proof & Honest Boundaries

### 2.1 Arm A0: FP64 Sliced-Block Algebraic Proofs (`<= 1e-12`, `0` Ops) vs Full-Model BF16 Fold Drift

> **Scope Disclosure (`FP64 Sliced Proxy` vs `Live Full-Model BF16`):** Arm A0 `<= 1e-12` checks evaluate exact FP64 matrix identities on **truncated real-weight slices** (`d_sl=512` on `Ministral-3 L2`; `d_sl=256`, `4/32` experts on `gpt-oss L1`; `d_sl=256` on `Nemotron-3.5 L0/L1/L5`) inside standalone FP64 block forward functions — NOT on full `model(...)` BF16 execution. In the preserved raw B200 capture (`6438975b...`), Nemotron's Mamba-2 A0 function used a linear shift proxy (`y_raw + 0.3 * roll`) so its `0.876` obstruction specifically tested `F.silu(z_gate) * RMSNormGated` rather than `conv1d/SSM`, and Nemotron's attention A0 check reused the RoPE dense wrapper with spliced shared-expert weights (whereas `NemotronHAttention` uses no RoPE). Both A0 harnesses have been hardened offline in `modal_b200_frontier_2026.py` (real causal depthwise `F.conv1d(k=4) + diagonal SSM` + dedicated RoPE-free `verify_fp64_nemotron_attention_block`, verified `<= 3.28e-15` in `--cpu-selftest`); raw receipt values below remain untouched from the B200 run.

| 2026 Frontier Model | FP64 Sliced Algebraic Gauge Verified on Real Weights | FP64 `max_abs_diff` (`0` ops) | Obstruction / R5 Control (`FP64 max_abs_diff`) | Live Full-Model Pre-Quant BF16 Fold `ΔNLL` (`Strict <= 0.005`?) |
|---|---|---:|---|---:|
| **`Ministral-3-14B`** (`L2`, `d_sl=512`) | `Pre-LN D^*` + GQA `V->O GL(128)` + SwiGLU `up->down` | **`4.44e-16`** | `r5_wrong_inv` (`1.89e-2`) / `r5_silu_obstruction` (`2.55e-4`) | `-0.00128` (`PASS`, `4.0%` of NVFP4 Δ) |
| **`gpt-oss-20b-BF16`** (`L1`, `d_sl=256`, `4/32` exp.) | GQA `V->O GL(64)` (`W_V, b_V, W_O`) w/ live `sinks` + router-aware `Pre-LN D^*` | **`1.51e-14`** | Clamped `+1` SwiGLU (`1.050`) / `r5_wrong_inv_vo` (`5.670`) | `+0.00021` (`PASS`, `0.3%` of NVFP4 Δ) |
| **`Nemotron-3.5-Lightning`** (`L0/L1/L5`, `d_sl=256`) | **(a)** Attn `16:1` GQA `GL(128)`; **(b)** Mamba-2 `Pre-LN` + `Post-Norm D^*`; **(c)** Degree-2 `ReLU^2` (`up/d, down*d^2`) | **`4.44e-16`** / **`5.55e-16`** / **`2.22e-16`** | Mamba-2 gated-RMSNorm/SSM `GL` (`0.876`) / wrong degree-1 `ReLU^2` (`9.57e-3`) | **`+0.02823` (`FAIL > 0.005`**, `+0.8922` PPL, **`37.55%` of NVFP4 Δ!**) |

- **Root-Cause Diagnosis of `Nemotron-3.5` `+0.02823` Full-Model BF16 Fold Drift (`G2 FAIL`):**
  1. Inspecting `transformers` `NemotronHTopkRouter` confirms `router.weight` is natively **`torch.float32`**, yet the original B200 capture cast `ly.mixer.gate.weight.data.copy_(wgate.to(torch.bfloat16))`, truncating the `128`-expert FP32 router to 7-bit BF16 mantissa after multiplying by `d_in`.
  2. Simultaneously, `Nemotron-3.5` exhibits extreme input condition numbers (`in_mamba_out` median `κ_σ = 8.82e10`, `in_sh_down` median `κ_σ = 2.94e13`, max `2.25e16@L51`), driving `_geomean_norm_f32` to the full `[1e-2, 1e2]` (`10^4×`) dynamic range across `52` layers (`23` Mamba-2 + `23` `128`-expert MoE + `6` Attn) where `ReLU(z/d_quad)^2` squares BF16 rounding error and perturbs top-k routing boundaries.
  3. Consequently, **`G2` fails closed (`pass = false`)** on the saved B200 receipt (`fp64_sliced_algebra_pass = true`, `bf16_full_model_fold_parity_5e3_pass = false`). `modal_b200_frontier_2026.py` has been updated offline to preserve native router/norm dtypes (`wgate.to(ly.mixer.gate.weight.dtype)`) for any future GPU run.

### 2.2 Arm A1: Real Layerwise Projection SQNR (`78` Real 2026 Projections; Disjoint `16` Cal / `8` Eval Prompts)

> **Scope & Rate-Adjustment Disclosure:** Arm A1 evaluates per-matrix **`U_64` block rotation** (`D^*+U_64` and `D^*+SIH-Col(k=1,4)` with `u64_f32` active); this `U_64` operator is **NOT deployed in Arm A2 E2E** (which applies only zero-op diagonal `D^*` + `V->O GL(d_h)`). Net SQNR applies the analytical `6.0206 dB/bit` rate-distortion slope (`raw_sqnr - 6.0206 * (bpw - ref_bpw)`), with every `bpw` exact-recomputed from projection shapes via `compute_sih_col_bpw`. All deltas below are computed from **unrounded** projection means (`STAGE1_VERDICT.json`).

| Model (`Projs`) | Quant Format | `Id` (dB) | `S14+U_64` (dB) | `D^*+Id` (dB) | `D^*+U_64` (dB, Exact Δ vs Id, Win Cnt) | `D^*+SIH-Col(k=1)` Net (dB) | `D^*+SIH-Col(k=4)` Net (dB, Win vs D*+U64) | `R5` Wrong-Inv (dB, `<D*+U64-8 dB`) | `R5` Shuffled `D^*` (dB, Degrade Cnt) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Ministral-3-14B` (`35`)** | `NVFP4_g16` | `25.09` | `26.79` | `26.58` | `26.92` (`+1.83`, `34/35` win) | `27.61` (`+2.52`) | **`28.35` (`+3.26`, `18/35` vs D*+U64)** | `2.82` (`35/35`, max `15.12`) | `22.05` (`34/35`, **1 exc.**) |
| **`Ministral-3-14B` (`35`)** | `INT4_g64` | `23.45` | `26.82` | `25.00` | `27.09` (`+3.64`, `35/35` win) | `27.18` (`+3.73`) | **`27.60` (`+4.15`, `20/35` vs D*+U64)** | `2.78` (`35/35`, max `13.81`) | `21.32` (`35/35`) |
| **`gpt-oss-20b-BF16` (`20`)** | `NVFP4_g16` | `21.71` | `23.60` | `24.66` | `24.59` (`+2.87`, `16/20` win) | `24.65` (`+2.93`) | **`24.68` (`+2.97`, `11/20` vs D*+U64)** | `1.48` (`20/20`, max `3.89`) | `15.30` (`20/20`) |
| **`gpt-oss-20b-BF16` (`20`)** | `INT4_g64` | `16.86` | `22.88` | `22.48` | `23.72` (`+6.86`, `20/20` win) | `23.75` (`+6.89`) | **`23.77` (`+6.91`, `12/20` vs D*+U64)** | `1.47` (`20/20`, max `3.91`) | `15.40` (`20/20`) |
| **`Nemotron-3.5-30B` (`23`)** | `NVFP4_g16` | `24.67` | `24.65` | `26.13` | `24.82` (`+0.15`, `21/23` win) | **`24.96` (`+0.28`)** | `24.92` (`+0.24`, `13/23` vs D*+U64) | `1.58` (`23/23`, max `5.67`) | `18.47` (`23/23`) |
| **`Nemotron-3.5-30B` (`23`)** | `INT4_g64` | `22.39` | `24.00` | `23.65` | `24.05` (`+1.66`, `21/23` win) | `24.11` (`+1.72`) | **`24.12` (`+1.72`, `15/23` vs D*+U64)** | `1.58` (`23/23`, max `5.74`) | `17.76` (`23/23`) |

- **Dipole Smearing, `SIH-Col` Recovery & Honest `G3` `R5` Exception:**
  1. On **`Ministral-3-14B L2_dense_attn_mlp.down_proj`** (`[5120×16384]`, `κ_σ = 2.19e8`, `top1_sigma_share = 0.671`): `Id = 31.64 dB` -> `D^*+U_64` drops to **`24.35 dB` (`-7.29 dB` dipole smearing)** -> `D^*+SIH-Col(k=1)` (`4.5010 bpw`) jumps to **`41.38 dB` net (`+17.03 dB` over `D^*+U_64`)**, and `D^*+SIH-Col(k=4)` (`4.5039 bpw`) hits **`58.97 dB` net (`+34.62 dB` over `D^*+U_64`)**. On that same extreme outlier projection, `r5_shuffled_d_star` scores `25.81 dB > 24.35 dB` (`34/35` degrade), causing strict **`G3` to fail closed (`r5_shuffled_all_degraded = false`, `155/156`)**; and `r5_wrong_inv` drops by `-9.23 dB` relative to `D^*+U_64` (to `15.12 dB`, passing the relative `-8.0 dB` rule, surfaced explicitly via `r5_wrong_inv_max_raw_sqnr_db`).
  2. On **`Nemotron-3.5 L42_full_attention k_proj`** (`top1_sigma_share = 0.697`): `Id = 25.44 dB` -> `D^*+U_64 = 32.26 dB` -> `D^*+SIH-Col(k=4) = 35.25 dB` net (`+2.98 dB` over `D^*+U_64`).

### 2.3 Arm A2: Full-Model End-to-End Held-Out NLL & Perplexity (`Simulated Fake-Quant`, `0` Extra Runtime Ops)

> **Critical Implementation & Scope Disclosures:**
> 1. **Simulated BF16 Fake-Quant Storage:** All Arm A2 quantized weights are **simulated fake-quant** dequantized and stored back in `torch.bfloat16` (zero packed 4-bit kernels or 4-bit VRAM compression; Arm A3 compares `BF16` vs `BF16` throughput).
> 2. **No `U_64` Rotation in A2:** Unlike Arm A1, Arm A2 `full_free_gauge` deploys only diagonal `D^*` + attention `V->O GL(d_h)` (`a2_uses_u64_rotation: false`); `full_free_gauge_sih_top` explicitly disables `U_64` (`u64_f32=None`) and underperforms `full_free_gauge` on `5/6` model×format pairs.
> 3. **Exact `quantized_subset_bpw` vs Full-Model BPW:** `quantized_subset_bpw` (`4.50` / `4.25`, stored as `model_avg_bpw` in the immutable raw JSON) averages strictly over quantized linear + 3D expert layers (`12.163B/13.5B = 90.1%` on `Ministral-3`, `19.747B/20.9B = 94.5%` on `gpt-oss`, `30.864B/31.6B = 97.7%` on `Nemotron-3.5`), excluding BF16/FP32 `embed_tokens`, `lm_head`, norms, biases, routers, sinks, and Mamba `conv1d`/`A_log`/`D`/`dt_bias`. Including the unquantized remainder at 16-bit yields estimated full-model bitrates of `~5.64 / ~5.41` (`Ministral-3`), `~5.13 / ~4.90` (`gpt-oss`), and `~4.77 / ~4.52 bpw` (`Nemotron-3.5`).

| Model (`Quantized Subset`) | BF16 Exact `NLL` (`PPL`) | Pre-Quant Folded-FG `ΔNLL` | Format (`quantized_subset_bpw` / Est. Full) | `Id` `ΔNLL` (`PPL`) | `QuaRot R_2` `ΔNLL` (`PPL`) | **`Full Free-Gauge` (`0` ops) `ΔNLL` (`PPL`)** | `Full FG + SIH-Top` `ΔNLL` (`subset bpw`) | `R5` Wrong-Inv `ΔNLL` (`PPL`) | `R5` Shuffled `D^*` `ΔNLL` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`gpt-oss-20b-BF16` (`24L`, `768` exp.)** | `3.8858` (`48.71`) | `+0.00021` (`0.3%` of NVFP4 Δ) | `NVFP4_g16` (`4.50` sub / `~5.13` full) | `+0.1613` (`57.23`) | `+0.2011` (`59.56`) | **`+0.0727` (`52.38`, `-54.9%` vs Id / `-63.8%` vs R2)** | `+0.0773` (`4.5001`) | `+3.8904` (`2383.2`) | `+0.2321` |
| **`gpt-oss-20b-BF16` (`24L`, `768` exp.)** | `3.8858` (`48.71`) | `+0.00021` (`0.3%` of NVFP4 Δ) | `INT4_g64` (`4.25` sub / `~4.90` full) | `+0.2491` (`62.49`) | `+0.1403` (`56.04`) | **`+0.0717` (`52.33`, `-71.2%` vs Id / `-48.9%` vs R2)** | `+0.0719` (`4.2501`) | — | — |
| **`Nemotron-3.5-30B` (`52L`, `2944` exp.)** | `3.4392` (`31.16`) | **`+0.02823` (`37.5%` of NVFP4 Δ)** | `NVFP4_g16` (`4.50` sub / `~4.77` full) | `+0.1517` (`36.27`) | `+0.1693` (`36.91`) | **`+0.0752` (`33.59`, `-50.4%` vs Id / `-55.6%` vs R2)** | `+0.0853` (`4.5001`) | `+0.2714` (`40.9`) | `+0.3782` |
| **`Nemotron-3.5-30B` (`52L`, `2944` exp.)** | `3.4392` (`31.16`) | **`+0.02823` (`37.5%` of NVFP4 Δ)** | `INT4_g64` (`4.25` sub / `~4.52` full) | `+0.2520` (`40.09`) | `+0.2499` (`40.01`) | **`+0.0949` (`34.26`, `-62.3%` vs Id / `-62.0%` vs R2)** | `+0.1029` (`4.2501`) | — | — |
| **`Ministral-3-14B` (`40L` Dense)** | `3.4276` (`30.80`) | `-0.00128` (`4.0%` of NVFP4 Δ) | `NVFP4_g16` (`4.50` sub / `~5.64` full) | `+0.0214` (`31.47`) | **`+0.0119` (`31.17`, `-44.2%`)** | `+0.0320` (`31.80`, **`+49.6%` regression vs Id**) | `+0.0309` (`4.5016`) | `+6.0201` (`12678.9`) | **`+0.0071` (`< FG`!)** |
| **`Ministral-3-14B` (`40L` Dense)** | `3.4276` (`30.80`) | `-0.00128` (`4.0%` of NVFP4 Δ) | `INT4_g64` (`4.25` sub / `~5.41` full) | `+0.0527` (`32.47`) | **`+0.0155` (`31.29`, `-70.6%`)** | `+0.0456` (`32.24`, `-13.5%` vs Id / `+193.8%` vs R2) | `+0.0474` (`4.2516`) | — | — |

- **Architecture-Dependent Finding (`moe_hybrid_subset_pass = true`, `G4` Strict 3/3 = `FAIL`):**
  1. **MoE & Hybrid Win (`gpt-oss-20b` & `Nemotron-3.5-30B`):** Under simulated fake-quant, `Full Free-Gauge` (`0` extra ops) cuts `NVFP4_g16` E2E ΔNLL by **`-50.4%` to `-54.9%`** vs `Id` (`-55.6%` to `-63.8%` vs `QuaRot R_2`) and `INT4_g64` ΔNLL by **`-62.3%` to `-71.2%`** — even with Nemotron's `+0.02823` pre-quant BF16 fold drift still included inside its `+0.0752` NVFP4 ΔNLL! Note also on `Nemotron-3.5` that `nvfp4_g16_r5_wrong_inv_vo` (`+0.2714`, `PPL 40.9`) degrades `+0.196` beyond `Full FG` but only `+0.0194` beyond `int4_g64_id` (`+0.2520`, `PPL 40.09`) because `use_fg=False` isolates the wrong-inverse corruption to only `6/52` attention layers.
  2. **Honest `Ministral-3-14B` Falsification & Confounded `r5_shuffled_d_star` (`+0.0071 < +0.0320`):** On `Ministral-3-14B`, **`r5_shuffled_d_star` (`+0.0071` ΔNLL, `PPL 31.02`) outperformed `Id` (`+0.0214`), `QuaRot R_2` (`+0.0119`), and `Full FG` (`+0.0320`)**, triggering a fail-closed flag in `G4` (`r5_shuffled_degrades_fg_all3 = false`). Two coupled mechanisms explain this honestly: (a) in the raw capture, `r5_shuffled_d_star` set `use_r2=False` (omitting `U_{d_h}` on `V->O`, confounding two variables — fixed offline in `modal_b200_frontier_2026.py` by adding `"r5_shuffled_d_star"` to `use_r2`), AND (b) `Ministral-3-14B` sits in an extreme low-PR / high-BBP dense bottleneck regime (`PR = 2.46`, `BBP = 347.57`, `L1/L2 κ_σ = 6.34e14`), where unregularized `[1e-2, 1e2]` diagonal `D^*` over-amplifies outliers and regresses NVFP4 E2E (`+0.0320 > +0.0214`), whereas orthogonal `QuaRot R_2` (`+0.0119`) and rotated `SIH-Col` (`+34.62 dB` net on `L2 down_proj`) win cleanly. Thus `Full FG` without per-layer selector gating is **architecture-dependent (`PARTIAL`)**, NOT universally superior on extreme dense bottlenecks.

### 2.4 Arm A3: Real Single-Chip `NVIDIA B200` `20 Hz NVML` Throughput, Power, Temp & `0x4 SwPowerCap` Disclosure (`6/6` `telemetry_complete = True`)

> *Energy Disclaimer:* Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits). All 6 runs compare `BF16` baseline vs `BF16` folded `Full Free-Gauge` (`0` extra ops). **`3/6` runs hit `throttle_mask_hex = 0x4` (`nvmlClocksEventReasonSwPowerCap`)**, disclosed explicitly below and verified in `G5` (`sw_power_cap_0x4_count = 3`, `unthrottled_all_runs = false`, `0` thermal/HW throttle bits).

| 2026 Model (`bs=4, seq=128`, `>=1.5s`, `30` polls, `0` fails) | Baseline BF16 `tok/s` (`tok/J`, Avg `W`, Peak `C`, Throttle) | Folded `Full Free-Gauge` (`0` ops) `tok/s` (`tok/J`, Avg `W`, Peak `C`, Throttle) | Throughput Ratio (`FG / Base`) | Energy Eff. Ratio (`FG / Base`) |
|---|---:|---:|---:|---:|
| **`Ministral-3-14B`** (`25.98 GiB` alloc, `33.523 GiB` NVML) | `32,762.5` (`44.38 tok/J`, `738.3 W`, `46.0 C`, `0x4` SwPowerCap) | `33,560.2` (`42.43 tok/J`, `790.9 W`, `45.0 C`, `0x4` SwPowerCap) | `1.0243×` | `0.9562×` |
| **`gpt-oss-20b-BF16`** (`38.96 GiB` alloc, `53.615 GiB` NVML) | `26,608.8` (`43.38 tok/J`, `613.3 W`, `41.0 C`, `0x0`) | `26,532.1` (`38.19 tok/J`, `694.8 W`, `40.0 C`, `0x4` SwPowerCap) | `0.9971×` | `0.8803×` |
| **`Nemotron-3.5-Lightning-30B`** (`58.84 GiB` alloc, `104.471 GiB` NVML) | `17,626.3` (`27.40 tok/J`, `643.4 W`, `40.0 C`, `0x0`) | `18,389.6` (`28.76 tok/J`, `639.5 W`, `40.0 C`, `0x0`) | `1.0433×` | `1.0496×` |

---

## 3. Arm B — First-Ever `116`-Layer Cross-Architecture Spectral Tomography (`transverse-interp` + `G10_BBP` + `Krein`)

*(All `by_block_type` metrics and per-block-type extrema below are re-derived programmatically from all `116` raw layers in `verify_b200_frontier_2026.py`. Note on `Nemotron-3.5`: `Full Attn` own extrema are `PR_min = 1.376@L12` and `κ_64_max = 1,648@L12`, while Nemotron's global extrema `PR_min = 1.359@L13` and `κ_64_max = 1,820@L13` occur on `ReLU^2 MoE` layer `L13`.)*

| Architecture / Block Type (`116` Live 2026 Layers + Prior `14B–31B` Anchors) | Layers | Mean `PR` (`Block Min@L`) | Mean Stable Rank | Median `κ_64` (`Block Max@L`) | Median Max `κ_σ` (`Block Max@L`) | Mean Weight `G10_BBP` Edge Ratio | Mean Weight Kurtosis | Mean `Krein` Asym `η` | Mean `Krein` Non-Normality `ν_comm` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dense 2026: `Ministral-3-14B`** | `40` | `2.46` (`1.001@L2`) | `1.41` | `7,189.2` (`575,222@L2`) | `2.40e+04` (`6.34e+14@L1`) | `347.57` | `1.13` | `+0.050` | `0.090` |
| **MoE 2026: `gpt-oss-20b` (`Full Attn`)** | `12` | `32.19` (`1.033@L7`) | `6.99` | `41.8` (`18,888@L7`) | `4.38e+04` (`1.10e+05@L11`) | `116.93` | `684.08` | `+0.335` | `0.111` |
| **MoE 2026: `gpt-oss-20b` (`Sliding Attn`)** | `12` | `27.04` (`1.023@L6`) | `6.13` | `424.7` (`25,943@L6`) | `1.25e+04` (`6.78e+07@L0`) | `106.21` | `405.26` | `+0.414` | `0.121` |
| **Hybrid 2026: `Nemotron-3.5` (`Full Attn`)** | `6` | `13.56` (`1.376@L12`) | `3.35` | `390.5` (`1,648@L12`) | `1.25e+08` (`8.63e+11@L5`) | `35.27` | `14.12` | `-0.493` | `0.088` |
| **Hybrid 2026: `Nemotron-3.5` (`Mamba-2 SSM`)** | `23` | `48.17` (`1.367@L11`) | `10.04` | `48.3` (`1,673@L11`) | `8.82e+10` (`1.74e+13@L23`) | `16.62` | `3.73` | `+0.019` | `0.112` |
| **Hybrid 2026: `Nemotron-3.5` (`ReLU^2 MoE`)** | `23` | `61.61` (`1.359@L13`) | `12.53` | `42.8` (`1,820@L13`) | `2.94e+13` (`2.25e+16@L51`) | `35.09` | `2.03` | `-0.032` | `0.168` |
| *Prior Anchor: `Qwen3-14B` (Dense)* | *40* | *12.59 (`1.00@L6`)* | *—* | *77,087.7 (`370,283@L6`)* | *`8.19e6@L2`* | *—* | *—* | *—* | *—* |
| *Prior Anchor: `Gemma-4-26B-A4B` (MoE)* | *30* | *33.90 (`6.64@L0`)* | *—* | *54.6 (`253.6@L29`)* | *—* | *—* | *—* | *—* | *—* |
| *Prior Anchor: `Gemma-4-31B` (Dense)* | *60* | *49.34 (`3.09@L0`)* | *—* | *49.5 (`520.6@L0`)* | *—* | *—* | *—* | *—* | *—* |

**Key Cross-Architecture Spectral Findings:**
1. **Attention-vs-SSM Spectral Separation (Within One `52L` Model):** Inside `Nemotron-3.5-Lightning`, `Full Attention` collapses mean residual dimensionality (`PR = 13.56`, `κ_64 = 390.5`, own min `1.376@L12`) with strongly **negative** `V->O` Krein inertia (`η = -0.493`), whereas interleaved **`Mamba-2 SSM`** layers expand mean `PR` `3.55×` (`48.17`) with the cleanest near-MP weight bulk (`G10_BBP edge ratio = 16.62` — `21×` lower than Dense `Ministral-3`'s `347.57`) and neutral Krein balance (`η = +0.019`), and **`ReLU^2 MoE`** layers expand mean `PR` `4.54×` (`61.61`, though `L13` immediately post-`L12` attention carries Nemotron's global min `1.359@L13` / `1,820@L13`) with highest commutator non-normality (`ν_comm = 0.168`) and late-depth activation sparsity (`κ_σ = 2.25e+16@L51`).
2. **Opposite-Sign `Krein` Polarity & Extreme Weight Kurtosis in `gpt-oss-20b`:** `gpt-oss-20b` exhibits `405–684×` excess weight kurtosis and strongly **positive** `V->O` Krein inertia (`η = +0.335..+0.414`, opposite sign to Nemotron's `-0.493`), while its `12` sliding-window attention layers have `10.2×` higher median `κ_64` (`424.7` vs `41.8`) than its `12` full-attention layers.
3. **Dense Early-Depth Rank-1 Collapse (`Qwen3-14B` & `Ministral-3-14B`):** Both dense `14B` models without learned residual layer scalars collapse to `PR ≈ 1.00` in early depth (`L2` in `Ministral-3-14B`, `L6` in `Qwen3-14B`) with `κ_64 > 3.7e5`, explaining why unregularized diagonal `D^*` regresses on `Ministral-3` while `QuaRot R_2` and rotated `SIH-Col` succeed.

---

## 4. Verification Gates & Artifact Checksums (`0` Local GPU, `$0.00` R1 Spend)

- **Fail-Closed Deterministic Re-Derivation & Report Parity (`verify_b200_frontier_2026.py --check --report ...`, `3x -I -B`):** Bit-identical PASS under `-I -B`, `-I -O -B`, and `-I -B -W error` (`payload_sha256: 218f324801a2463882c7978dc5bf6c6f747fe8f166d1187aecbd7152933f327d`, `engineering_integrity_passed = true`, `overall_pass = false`, `verdict_label = PARTIAL_ARCHITECTURE_DEPENDENT`, `0` hardcoded `True` gates).
- **Unit, Real-Receipt, Boundary & R5 Tamper-Detection Suite (`test_b200_frontier_2026.py`, `3x -I -B`):** `9/9` test suites PASS identically (`0` bare `assert`s, `0` host paths, `0` warnings under `-W error`, covering real B200 receipts, all strict JSON/type/bound/A0/A1/A2/A3/Arm-B/report-parity/CLI guards).
- **Mutation Testing (`aletheia mutate` on `verify_b200_frontier_2026.py`, `--max-mutants 0`):** **`122/122 (100.0%)` killed, `0` survivors** (default AND `--guards require_ok`; **`152/152 (100.0%)` killed, `0` survivors** with `--guards require_ok _require_close`).
- **Hardened Offline CPU Self-Test (`modal_b200_frontier_2026.py --cpu-selftest`, `3x -I -B`, `CUDA_VISIBLE_DEVICES=""`):** `3/3` `CPU_SELFTEST_PASS` (real causal depthwise `F.conv1d + diagonal SSM` Mamba-2 check `8.88e-16` vs `2.25`, pure RoPE-free `NemotronHAttention` check `3.28e-15` vs `1.18`, `GptOss` sinks+MoE `3.11e-15`, Dense `2.66e-15`, `mp_median(1.0)=0.652776`, mock NVML complete).
- **`aletheia audit-check --safety-scan --include-host-hygiene`:** **`PASS` (`0` findings**, study dir & report, `PYCACHE=0`, `WEIGHTS=0`, `leak_count=0`, `path_findings_count=0`).
- **Study `SHA256SUMS` (`sha256sum -c SHA256SUMS` = `5/5 OK`, `SHA256SUMS` sha256 `70371c62d233e4b766412894f87f0d9162f8cb2af27f4c02e0671b0fdf8191ec`):**
  - `STAGE1_VERDICT.json`: `b66bb57202d1b822b9436ff5d09b3a5f659235192cd2bb08f46cba730f6e6348`
  - `raw_b200_frontier_2026.json`: `6438975bae5c9f7f356a4b42fdbe61f77c73aa2d86245ad7b9907fc2591ea710` (immutable original B200 capture)
  - `modal_b200_frontier_2026.py`: `1e4703d6bac0056308799bddc4da3e09e1f71f08f2c06383dcfc927666afa382` (hardened offline for future GPU runs)
  - `verify_b200_frontier_2026.py`: `f542aaf732d13032ebc49149b310f2ef13125d018dd9e8df3de51b51cce55438`
  - `test_b200_frontier_2026.py`: `4b4dfb0f25ae6e68e7afb7a59925eb3f36ebcf4c648bd8deb3f75bb0e4e2b571`
