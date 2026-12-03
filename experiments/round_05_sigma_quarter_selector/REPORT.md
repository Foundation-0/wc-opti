# Round 05 Report: `D^* = Σ^{1/4}|W|^{-1/2}`, Calibration-Frozen Per-Projection Selector, and FP32-Exact Fused Triton `D^* ⊗ U_64` / `Had.16.3` (vs `GSR-64` / `Block-H16`) with Thue-Morse (`ABBABAAB`) Co-Timing on Live `1x H200`

> **`[PRE-AUDIT / TEAM-OPEN]`** — Live Modal **`1x NVIDIA H200`** (`sm_90`, `139.81 GiB` HBM3e, `PyTorch 2.11.0+cu130`, `CUDA 13.0`, `Triton 3.6.0`), **`0` local GPU launches**, **`$0` weight pull** from read-only `wc-spec-scale-cache` (`HF_HUB_OFFLINE=1`). Total GPU wall **`184.48 s`** (**`$0.2326 <= $2.00`** cap), final GPU teardown allocated VRAM **`32.00 MiB`** (`33,554,432 B < 50 MiB`).
>
> - **Locked Preregistration SHA-256:** `11ca81691611acaa30969982c27b6897b28960924d1f631cbf149492c83289ad`
> - **Immutable Raw Modal JSON SHA-256:** `e7ecaba5daa11f507b2b15442508f7fb4d8a48907141f4aa29d38b2c31f93727`
> - **Overall Preregistered Kill-Gate Score:** **`4/7 PROMOTE`** (`G1, G3, G4, G7`) / **`3/7` honest `FALSIFIED`** (`G2, G5, G6`) — zero goal-post moves, zero waivers.

---

## 0. Executive Summary & Preregistered Kill-Gate Scorecard

Round 05 tests three convergent breakthroughs directly on **`63` real frontier LLM projections** (`Qwen/Qwen3-14B`, `google/gemma-4-26B-A4B-it`, `google/gemma-4-31B-it`; `21` projections/model across early/mid/late `q/k/v/o/gate/up/down_proj`) and live H200 Hopper silicon:

1. **Exact Lagrange Optimum `D^* = Σ^{1/4}|W|^{-1/2}` Wins `27/27` (`100%`) Real LLM Cells (`G1 PROMOTE`):** Incorporating per-channel weight RMS (`mean w_rms_cv = 9.4%–13.4%`, `corr(log σ, log w^2)` spanning `-0.895` to `+0.928`) beats `Σ^{1/4}` on **every single model, rotation, and quantizer (`27/27`)**, cutting held-out L2 error by `-12.4%` to `-44.2%` vs `Id` for `D^*+U_64` (`-7.8%` to `-44.2%` across all `27` `D^*` cells: `Qwen3-14B` `-12.4%..-23.8%`, `Gemma-4-26B-A4B` `-25.0%..-44.2%`, `Gemma-4-31B` `-20.7%..-34.2%`) while `Σ^{1/2}` (`s12_u64`) overshoots `Σ^{1/4}` on **`9/9`** cells.
2. **Calibration-Frozen Per-Projection Selector Fixes `@43therean`'s `L2_gate_proj` Dipole with Zero Eval Leakage (`G3` & `G4 PROMOTE`):** Selecting per projection strictly on `cal_prompts` achieves **`189/189` (`100%`)** per-projection wins over `Id` and **`171/189` (`90.5%`)** over fixed `S14+U_64` on strictly disjoint `eval_prompts`, matching the eval-oracle choice on **`174/189` (`92.1%`)** projections (generalization gap `<= 0.000041` L2). On **`Qwen3-14B L2_gate_proj` (`NVFP4_g16`)**, the selector autonomously picks **`s14_id`**, jumping from `37.71 dB` (`Id`) / `37.85 dB` (`S14+U_64`) / Round 04's `31.60 dB` (`W_white_zca64_opt+U_64`) to **`43.62 dB` (`+5.77 dB` vs `S14+U_64`, `+12.02 dB` vs Round 04's ZCA+U_64 collapse)**.
3. **Honest Falsification of `G2` Reveals Real-LLM Inter-Block Dominance:** Contrary to our intra-block subgaussian prediction for `NVFP4_g16`, `U_64` beats `Had.16.3` on **`3/3` models** not only on `NVFP4_g64`/`INT4_g64` but **also on `NVFP4_g16`** (`D^*+U_64 < D^*+Id < D^*+Had.16.3`). This directly manifests `EXP-SIGMA-QUARTER`'s inter-block scale-cancellation theorem (`PhiBlock16(sb, ub) = const`): real LLM activation heterogeneity crosses 16-channel boundaries, so `Had.16.3` cannot equalize inter-block scales while still smearing intra-block spikes. The real-LLM Pareto pair for `NVFP4_g16` is **`{D^*+U_64, D^*+Id}`**.
4. **FP32-Exact (`ieee`) Fused Triton `D^* ⊗ U_64` & `D^* ⊗ Had.16.3` (vs Preregistered Unfused `scale + GSR-64` / `scale + Block-H16`) Smash `<= 1e-5` Parity & Deliver `3.1712x` / `3.1014x` (`1.3884x` / `1.3835x` BF16-IO) Combined Structural + Fusion Thue-Morse Speedups (`G7 PROMOTE`, `G5`/`G6` honest `FALSIFIED` on edge sub-clauses):** All `6/6` FP32-exact (`ieee`) parity checks hit **`0.0` (`Had.16.3`) and `1.91e-6` (`U_64`)** (via the new `ieee` FP32-output kernel, vs `0.015526` BF16-IO drift in Round 04 and `0.018466` like-for-like BF16-IO `u64` drift in Round 05) with exact `0.0` BF16 orthogonality, **`2,128.58 GB/s` (BF16) / `2,393.98 GB/s` (FP32)** on `8192x14336`, and **`1.7548x`–`4.1781x` `tok/J`** across all `16` pairs (**`1.9034x`–`4.1781x`** on `8192x14336`) over **`32/32`** steady `20 Hz` NVML records (`10/32` FP32 records hit `throttle_mask_or = 4` `SW_POWER_CAP` at `636.20–699.01 W`; `0/16` BF16 records throttled; `0/32` HW/thermal throttles). Because the preregistered Arm C baselines use dense Haar `GSR-64` and Walsh `Block-H16` rather than same-operator unfused `U_64`, Table 6 reports **combined operator-structure + pass-fusion speedup** without isolating pass-fusion alone. Two strict edge clauses honestly falsified: `had163_bf16io_vs_f32 = 0.021408 > 0.020` (`G5`, 1 BF16 ULP on Gaussian tail) and `2048x5120` BF16 `0.9758x < 1.0x` (`G6`, because `20.97 MB` fits inside H200's `50 MB` L2 cache under single-call synced CUDA-event timing; pipelined `128`-call batch NVML amortizes launch/sync overhead to `1.7548x` `tok/J`).

### Table 0 — Preregistered Kill-Gate Scorecard (`G1..G7`)

| Gate | Arm | Verdict | Measured Evidence |
|---|---|---|---|
| `G1_dstar_and_s12_overshoot` | Arm A (`D^*` & `Σ^{1/2}`) | **`PROMOTE`** | D*+U_64 beats S14+U_64 on 3/3 models across NVFP4_g64 & INT4_g64 (and 27/27 all rotation/quantizer cells); S12+U_64 overshoots 9/9; R5 wrong-inv collapses 9/9 (0.685-0.764 L2 / 2.52-3.40 dB). |
| `G2_had163_vs_u64_block_split` | Arm A (`Had.16.3` vs `U_64`) | **`FALSIFIED`** | U_64 beats Had.16.3 on 3/3 models on NVFP4_g64 & INT4_g64, AND also beats Had.16.3 on 3/3 models on NVFP4_g16 due to inter-block activation heterogeneity (confirming EXP-SIGMA-QUARTER inter-block scale-cancellation law!). |
| `G3_cal_frozen_selector` | Arm B (Cal Selector) | **`PROMOTE`** | Calibration-frozen selector beats BOTH Id (189/189 wins across all 3 quantizers) AND fixed S14+U_64 on 3/3 models x NVFP4_g16 & NVFP4_g64 (6/6 cells) with zero eval leakage. |
| `G4_l2_gate_dipole_and_controls` | Arm B (`L2_gate` & Controls) | **`PROMOTE`** | Qwen3-14B L2_gate_proj NVFP4_g16 chooses s14_id (exact oracle match): 43.62 dB (+5.77 dB vs S14+U_64, +5.91 dB vs Id); 100-perm shuffled null degrades on all 8/8 non-degenerate cells; oracle <= cal_selected 9/9 (174/189 = 92.1% exact agreement). |
| `G5_triton_fp32_exact_parity` | Arm C (Triton Parity) | **`FALSIFIED`** | All 6/6 FP32-exact (`ieee`) checks pass <= 1e-5 (U_64 1.91e-6, Had.16.3 0.000000 exact, roundtrip <= 1.97e-6) & BF16 ortho == 0.0; BF16-IO Had.16.3 vs FP32 = 0.021408 misses 0.020000 threshold by 0.001408 (1 BF16 ULP on |y|~6 tail). |
| `G6_thue_morse_fused_speedup` | Arm C (Thue-Morse Speed) | **`FALSIFIED`** | All 4 geomeans clear >= 1.25x combined structural+fusion speedup vs preregistered unfused baselines (BF16 D*⊗U_64 vs scale+GSR-64 1.3884x, BF16 D*⊗Had.16.3 vs scale+Block-H16 1.3835x, FP32 U_64 vs GSR-64 3.1712x, FP32 Had.16.3 vs Block-H16 3.1014x; 8192x14336 2,128.58 GB/s); smallest shape 2048x5120 BF16 (20.97 MB < 50 MB H200 L2) = 0.9758x misses > 1.0x all-shape clause. |
| `G7_steady_nvml_and_budget` | Arm C & Global (NVML/Cost) | **`PROMOTE`** | 32/32 steady 20 Hz NVML records pass (n=37..40, 0 poll/thr query fails, 419.43-699.01 W; 10/32 FP32 records throttle_mask_or=4 SW_POWER_CAP, 0/16 BF16 throttled, 0 thermal/HW throttles), 8192x14336 fused D*⊗U_64 vs scale+GSR-64 tok/J 1.9034x (BF16) / 4.1781x (FP32), teardown 32.00 MiB < 50 MiB, $0.2326 <= $2.00, 184.48 s <= 1200 s. |

---

## 1. Arm A — Real `14B / 26B-A4B / 31B` Held-Out Layer-Output MSE (`63` Projections)

All `63` stratified projections (`q/k/v/o/gate/up/down_proj` across early/mid/late layers) were evaluated with IEEE FP32 matmuls (`allow_tf32=False`) and FP64 error accumulation on strictly disjoint `cal_prompts` (`16 x 128 = 2,048` tokens, `sha256: 5b875524...`) and `eval_prompts` (`8 x 128 = 1,024` tokens, `sha256: 7d5dc03d...`, `0` overlap).

> **Preregistration Erratum (`P2-1`):** Locked `PREREGISTRATION.md` §3 (`L62`) contains an inverted parenthetical for `d_star_u64_wrong_inv_r5` (`"applies U_64 instead of U_64^T as inverse"`). Consistent with locked `PREREGISTRATION.md` §2.1 (`L38`) and `modal_round5_h200.py:620-622`, valid `d_star_u64` reconstructs with `U_64`, whereas the intentional `R5` bug-trap `d_star_u64_wrong_inv_r5` applies `U_64^T` instead of `U_64` as inverse (yielding the `0.685-0.764` L2 / `2.52-3.40 dB` collapse).

### Table 1 — Arm A Mean Held-Out `rel_out_l2` & `SQNR (dB)` Across All `3` Models × `9` Operators × `3` Quantizers

| Model | Operator | `NVFP4_g16` L2 | `NVFP4_g16` SQNR (dB) | `NVFP4_g64` L2 | `NVFP4_g64` SQNR (dB) | `INT4_g64` L2 | `INT4_g64` SQNR (dB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen3_14b` | `id` | `0.064050` | `24.56` | `0.073487` | `23.36` | `0.081167` | `22.64` |
| `qwen3_14b` | `s14_id` | `0.057091` | `25.93` | `0.067869` | `24.33` | `0.076019` | `23.38` |
| `qwen3_14b` | `d_star_id` | `0.056784` | `25.94` | `0.067247` | `24.40` | `0.074841` | `23.56` |
| `qwen3_14b` | `s14_had163` | `0.057832` | `25.50` | `0.063869` | `24.69` | `0.063256` | `25.11` |
| `qwen3_14b` | `d_star_had163` | `0.057432` | `25.54` | `0.063391` | `24.76` | `0.062662` | `25.19` |
| `qwen3_14b` | `s14_u64` | `0.056339` | `25.80` | `0.062880` | `24.82` | `0.061988` | `25.22` |
| `qwen3_14b` | `d_star_u64` | `0.056079` | `25.79` | `0.062563` | `24.82` | `0.061828` | `25.07` |
| `qwen3_14b` | `s12_u64` | `0.073106` | `23.49` | `0.080170` | `22.69` | `0.071068` | `23.97` |
| `qwen3_14b` | `d_star_u64_wrong_inv_r5` | `0.762831` | `2.53` | `0.763128` | `2.52` | `0.763662` | `2.52` |
| `gemma4_26b_a4b` | `id` | `0.061482` | `24.42` | `0.072562` | `23.01` | `0.090665` | `21.15` |
| `gemma4_26b_a4b` | `s14_id` | `0.047574` | `26.67` | `0.058098` | `24.91` | `0.065398` | `23.90` |
| `gemma4_26b_a4b` | `d_star_id` | `0.046867` | `26.79` | `0.057621` | `24.99` | `0.065257` | `23.92` |
| `gemma4_26b_a4b` | `s14_had163` | `0.048057` | `26.57` | `0.053008` | `25.73` | `0.052570` | `25.83` |
| `gemma4_26b_a4b` | `d_star_had163` | `0.047204` | `26.72` | `0.052303` | `25.84` | `0.051576` | `25.98` |
| `gemma4_26b_a4b` | `s14_u64` | `0.046758` | `26.83` | `0.052339` | `25.85` | `0.051603` | `26.00` |
| `gemma4_26b_a4b` | `d_star_u64` | `0.046084` | `26.95` | `0.051388` | `26.00` | `0.050631` | `26.15` |
| `gemma4_26b_a4b` | `s12_u64` | `0.063958` | `24.12` | `0.070087` | `23.33` | `0.060491` | `24.61` |
| `gemma4_26b_a4b` | `d_star_u64_wrong_inv_r5` | `0.729403` | `2.79` | `0.729884` | `2.79` | `0.729289` | `2.80` |
| `gemma4_31b` | `id` | `0.050506` | `26.40` | `0.058166` | `25.17` | `0.066616` | `24.11` |
| `gemma4_31b` | `s14_id` | `0.041382` | `28.46` | `0.049730` | `26.75` | `0.054812` | `25.91` |
| `gemma4_31b` | `d_star_id` | `0.041111` | `28.53` | `0.049304` | `26.82` | `0.054160` | `26.04` |
| `gemma4_31b` | `s14_had163` | `0.041950` | `28.27` | `0.046268` | `27.46` | `0.045066` | `27.92` |
| `gemma4_31b` | `d_star_had163` | `0.041577` | `28.36` | `0.045877` | `27.54` | `0.044696` | `28.00` |
| `gemma4_31b` | `s14_u64` | `0.040491` | `28.74` | `0.045374` | `27.71` | `0.044251` | `28.14` |
| `gemma4_31b` | `d_star_u64` | `0.040065` | `28.85` | `0.044908` | `27.82` | `0.043823` | `28.23` |
| `gemma4_31b` | `s12_u64` | `0.053982` | `25.71` | `0.059165` | `24.94` | `0.051481` | `26.34` |
| `gemma4_31b` | `d_star_u64_wrong_inv_r5` | `0.685919` | `3.38` | `0.686454` | `3.38` | `0.685121` | `3.40` |

### Table 2 — Per-Model Weight/Activation Heterogeneity & Exact `D^*+U_64 - S14+U_64` L2 Deltas

| Model | Mean `corr(log σ, log w^2)` | Mean `w_rms_cv` | Mean `sigma_cv` | `ΔL2 NVFP4_g16` | `ΔL2 NVFP4_g64` | `ΔL2 INT4_g64` |
|---|---:|---:|---:|---:|---:|---:|
| `qwen3_14b` | `+0.1523` | `0.1344` | `7.2355` | `-0.000260` | `-0.000317` | `-0.000160` |
| `gemma4_26b_a4b` | `-0.3260` | `0.1283` | `11.2055` | `-0.000674` | `-0.000951` | `-0.000972` |
| `gemma4_31b` | `+0.0716` | `0.0943` | `11.2589` | `-0.000426` | `-0.000466` | `-0.000428` |

---

## 2. Arm B — Calibration-Frozen Per-Projection Selector & `L2_gate_proj` Dipole Resolution

For each `(model, quantizer)` cell independently, `cal_selected_map` chooses the argmin operator from `{id, s14_id, d_star_id, s14_had163, d_star_had163, s14_u64, d_star_u64}` using **ONLY `cal_prompts`**, freezes the map, and evaluates on strictly held-out `eval_prompts`. The **`oracle_upper_bound`** (`CEILING_LEAKAGE_DIAGNOSTIC_ONLY`) selects on `eval_prompts` solely to quantify the generalization gap (`<= 0.000041` across all `9/9` cells). The `100`-permutation shuffled null (`seed = 20260501 + model_idx*100 + q_idx*10` with 1-step rotation on exact identity draws; min non-degenerate margin `0.000047` on `gemma4_31b int4_g64`, `>25x` above max identity-draw shift) strictly degrades on all `8/8` non-degenerate cells.

### Table 3 — Arm B Selector vs Fixed Baselines, `100`-Permutation Shuffled Null, and Oracle Ceiling

| Model | Quantizer | `Id` L2 | `S14+U_64` L2 | `Cal-Sel` L2 | `Cal-Sel` SQNR (dB) | `Shuffled-Null` L2 | `Oracle` L2 (`CEILING`) | Wins (`vs Id / vs S14+U_64`) | Oracle Agree |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `qwen3_14b` | `nvfp4_g16` | `0.064050` | `0.056339` | `0.055624` | `26.14` | `0.056353` | `0.055610` | `21/21` / `19/21` | `19/21` |
| `qwen3_14b` | `nvfp4_g64` | `0.073487` | `0.062880` | `0.062104` | `25.13` | `0.062884` | `0.062087` | `21/21` / `19/21` | `19/21` |
| `qwen3_14b` | `int4_g64` | `0.081167` | `0.061988` | `0.061510` | `25.36` | `0.062007` | `0.061470` | `21/21` / `15/21` | `17/21` |
| `gemma4_26b_a4b` | `nvfp4_g16` | `0.061482` | `0.046758` | `0.046031` | `26.96` | `0.046195` | `0.046029` | `21/21` / `21/21` | `20/21` |
| `gemma4_26b_a4b` | `nvfp4_g64` | `0.072562` | `0.052339` | `0.051354` | `26.00` | `0.051505` | `0.051354` | `21/21` / `20/21` | `20/21` |
| `gemma4_26b_a4b` | `int4_g64` | `0.090665` | `0.051603` | `0.050631` | `26.15` | `0.050631` | `0.050631` | `21/21` / `21/21` | `21/21` |
| `gemma4_31b` | `nvfp4_g16` | `0.050506` | `0.040491` | `0.039909` | `28.90` | `0.040365` | `0.039882` | `21/21` / `19/21` | `19/21` |
| `gemma4_31b` | `nvfp4_g64` | `0.058166` | `0.045374` | `0.044820` | `27.85` | `0.045207` | `0.044817` | `21/21` / `19/21` | `19/21` |
| `gemma4_31b` | `int4_g64` | `0.066616` | `0.044251` | `0.043814` | `28.23` | `0.043861` | `0.043814` | `21/21` / `18/21` | `20/21` |

### Table 4 — `Qwen3-14B` `L2_gate_proj` & `L2_down_proj` Dipole Protection Spotlight

| Projection | Quantizer | `Cal-Selected Op` | `Oracle Op` | `Id` SQNR (dB) | `S14+U_64` SQNR (dB) | `Cal-Sel` SQNR (dB) | `ΔSQNR vs S14+U_64` (dB) |
|---|---|---|---|---:|---:|---:|---:|
| `L2_gate_proj` | `nvfp4_g16` | `s14_id` | `s14_id` | `37.71` | `37.85` | `43.62` | `+5.77` |
| `L2_gate_proj` | `nvfp4_g64` | `s14_id` | `s14_id` | `36.72` | `36.26` | `41.33` | `+5.08` |
| `L2_gate_proj` | `int4_g64` | `d_star_had163` | `d_star_had163` | `37.66` | `42.01` | `43.78` | `+1.76` |
| `L2_down_proj` | `nvfp4_g16` | `d_star_u64` | `s14_u64` | `22.94` | `23.90` | `23.87` | `-0.03` |
| `L2_down_proj` | `nvfp4_g64` | `d_star_u64` | `s14_u64` | `21.09` | `23.11` | `23.07` | `-0.04` |
| `L2_down_proj` | `int4_g64` | `d_star_u64` | `s14_u64` | `21.36` | `23.98` | `23.89` | `-0.09` |

---

## 3. Arm C — FP32-Exact & BF16-IO Fused Triton `D^* ⊗ U_64` / `Had.16.3` vs Unfused `scale + GSR-64` / `Block-H16` with Thue-Morse (`ABBABAAB`) Co-Timing & Steady `20 Hz` NVML

Single-pass 2D-grid `(K // 64, cdiv(M, BLOCK_M))` Triton kernels broadcast-load `d` once per 64-channel column block into registers, multiply `x * d` in FP32, execute `16x16` `Had.16.3` dots (`input_precision='ieee'` for FP32-exact mode; BF16 Tensor Cores w/ FP32 accumulation for BF16-IO mode) plus register-only FP32 `H_4` butterfly (for `U_64`), and store once (`4 B/elem` BF16 vs `8 B/elem` nominal two-pass unfused; `6 B/elem` BF16->FP32 vs `14 B/elem` nominal two-pass unfused — note eager PyTorch `x_b.to(f32) * d_f + matmul` materializes an extra FP32 cast buffer for `22 B/elem` actual traffic unless fused). Per locked `PREREGISTRATION.md` §3, the paired unfused baselines are `scale + cuBLAS GSR-64` (for `*_dstar_u64`) and `scale + Block-H16` (for `*_dstar_had163`), so reported speedups measure **combined operator-structure + pass-fusion speedup** (`D^* ⊗ U_64` vs dense `GSR-64`, `D^* ⊗ Had.16.3` vs Walsh `Block-H16`) without isolating same-operator unfused `U_64`. Every paired latency comparison runs under exact **`ABBABAAB` Thue-Morse co-timing** (`linear moment diff = 0`, `quadratic moment diff = 0`, annihilating linear and quadratic GPU thermal drift identically) followed by sustained `>= 2.15 s` `20 Hz` steady-window NVML (`32/32` complete; `n = 37..40`, `419.43–699.01 W`).

- **Thue-Morse Geomean Speedups (`4` shapes, fused `D^*⊗U_64`/`Had.16.3` vs unfused `scale+GSR-64`/`Block-H16`):** `bf16_dstar_u64` **`1.3884x`** | `bf16_dstar_had163` **`1.3835x`** | `f32_dstar_u64` **`3.1712x`** | `f32_dstar_had163` **`3.1014x`**.
- **NVML Telemetry Scope & Throttle Disclosure (`P2-2` / `P2-3`):** `round5_modal_raw.json` persists integrated trapezoidal totals without raw `(t, W)` time-series samples, so `verify.py` validates internal arithmetic consistency (`energy_joules ≈ nvml_avg_power_w * wall_s`, `tok_per_j ≈ total_tokens / energy_joules`, `joules_per_step ≈ energy_joules / steps`, `gb_per_j`) and rejects any thermal/HW throttle bits. Across `32/32` records, `poll_fail == 0` and `thr_fail == 0`; `10/32` FP32 records (`2048x14336`, `8192x5120`, `8192x14336` at `636.20–699.01 W`) logged `throttle_mask_or = 4` (`NVML SW_POWER_CAP`), while `16/16` BF16 records (incl. `G7`-gated `8192x14336 bf16_dstar_u64` at `625.18 W`) logged `throttle_mask_or = 0`, and `0/32` logged thermal or hardware throttling.
- **Micro-Benchmark Accounting Hygiene (`P2-4` / `P2-5`):** `verify.py` verifies both fused and unfused Arm C byte/bandwidth/delta fields (`rw_bytes_unfused`, `unfused_gb_per_s`, `tm_delta_ms`) against `slot_median_ms`. On the frozen H200 run (kept immutable), unfused `torch.matmul` baselines allocated fresh output tensors vs pre-allocated `out=` on fused kernels and `geomean_speedup_x` aggregated 4-decimal rounded `speedup_x` (`< 1e-4` diff vs unrounded `a_tm_ms / b_tm_ms`, e.g. `1.388383 -> 1.3884`); `modal_round5_h200.py` has been updated to pre-allocate unfused `out=` buffers and aggregate unrounded ratios on future runs.

### Table 5 — Fused Triton Numerical Parity (`512x1024`) & Exact BF16 Matrix Orthogonality

| Metric | Measured Error | Threshold / Note |
|---|---:|---|
| `u64_f32in_to_f32_max_abs_err` | `0.00000191` | `<= 1e-5` (`PASS`, `ieee` FP32) |
| `u64_bf16in_to_f32_max_abs_err` | `0.00000191` | `<= 1e-5` (`PASS`, `ieee` FP32) |
| `u64_f32_roundtrip_max_abs_err` | `0.00000197` | `<= 1e-5` (`PASS`, exact `U_64^T` inv) |
| `had163_f32in_to_f32_max_abs_err` | `0.00000000` | `<= 1e-5` (`PASS`, exact `0.0`) |
| `had163_bf16in_to_f32_max_abs_err` | `0.00000000` | `<= 1e-5` (`PASS`, exact `0.0`) |
| `had163_f32_roundtrip_max_abs_err` | `0.00000125` | `<= 1e-5` (`PASS`, exact `Had.16.3^T` inv) |
| `u64_bf16io_vs_f32_max_abs_err` | `0.018466` | `<= 2e-2` (`PASS`) |
| `had163_bf16io_vs_f32_max_abs_err` | `0.021408` | `<= 2e-2` (`MISS +0.001408` -> honest `G5 FALSIFIED`) |
| `bf16_ortho_u64` | `0.00000000` | `== 0.0` (`PASS`, dyadic `±2^-3`) |
| `bf16_ortho_had163` | `0.00000000` | `== 0.0` (`PASS`, dyadic `±2^-2`) |
| `bf16_ortho_gsr64` | `0.01944521` | Reference dense Haar baseline (`> 1e-3`) |

### Table 6 — Thue-Morse (`ABBABAAB`) Co-Timed H200 Combined Speedup (`D^*⊗U_64`/`Had.16.3` vs Unfused `scale+GSR-64`/`Block-H16`), Bandwidth & Steady `20 Hz` NVML (`32/32` Complete)

| Shape | Pair | Unfused `GSR-64`/`H16` TM (ms) | Fused `U_64`/`Had.16.3` TM (ms) | Combined Speedup | Fused BW (GB/s) | Fused Power (W) | Fused `tok/J` | `tok/J` Ratio | NVML `n` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2048x5120` | `bf16_dstar_u64` | `0.04911` | `0.05033` | `0.9758x` | `833.36` | `422.32` | `189477.089` | `1.7548x` | `37` |
| `2048x5120` | `bf16_dstar_had163` | `0.04739` | `0.04877` | `0.9719x` | `860.06` | `419.43` | `195741.295` | `1.7581x` | `39` |
| `2048x5120` | `f32_dstar_u64` | `0.12568` | `0.05275` | `2.3823x` | `1192.58` | `622.13` | `116354.171` | `3.6990x` | `38` |
| `2048x5120` | `f32_dstar_had163` | `0.12266` | `0.05712` | `2.1475x` | `1101.49` | `610.61` | `118100.266` | `3.5545x` | `37` |
| `2048x14336` | `bf16_dstar_u64` | `0.11249` | `0.08210` | `1.3701x` | `1430.41` | `548.80` | `69386.847` | `1.9607x` | `40` |
| `2048x14336` | `bf16_dstar_had163` | `0.10886` | `0.07815` | `1.3930x` | `1502.76` | `556.75` | `71657.519` | `1.9101x` | `38` |
| `2048x14336` | `f32_dstar_u64` | `0.30528` | `0.09544` | `3.1987x` | `1845.78` | `694.73` | `41790.667` | `3.9303x` | `38` |
| `2048x14336` | `f32_dstar_had163` | `0.30469` | `0.09678` | `3.1483x` | `1820.22` | `679.85` | `43055.196` | `3.9818x` | `39` |
| `8192x5120` | `bf16_dstar_u64` | `0.15447` | `0.10295` | `1.5005x` | `1629.65` | `569.55` | `194036.116` | `1.9555x` | `38` |
| `8192x5120` | `bf16_dstar_had163` | `0.15026` | `0.09868` | `1.5227x` | `1700.21` | `576.76` | `203527.437` | `2.0901x` | `38` |
| `8192x5120` | `f32_dstar_u64` | `0.42715` | `0.12589` | `3.3930x` | `1998.99` | `697.26` | `118564.191` | `4.0252x` | `39` |
| `8192x5120` | `f32_dstar_had163` | `0.43037` | `0.12522` | `3.4370x` | `2009.77` | `682.56` | `122416.539` | `4.0527x` | `38` |
| `8192x14336` | `bf16_dstar_u64` | `0.40876` | `0.22069` | `1.8522x` | `2128.58` | `625.18` | `67266.695` | `1.9034x` | `38` |
| `8192x14336` | `bf16_dstar_had163` | `0.39623` | `0.22296` | `1.7771x` | `2106.89` | `609.54` | `68979.498` | `2.0600x` | `39` |
| `8192x14336` | `f32_dstar_u64` | `1.15132` | `0.29434` | `3.9115x` | `2393.98` | `699.01` | `42880.571` | `4.1781x` | `38` |
| `8192x14336` | `f32_dstar_had163` | `1.17285` | `0.29458` | `3.9814x` | `2392.01` | `690.99` | `44069.116` | `4.0727x` | `38` |

---

## 4. Resource Hygiene, Verification & Mandatory Energy Disclaimer

- **Hardware & Spend:** `1x NVIDIA H200` (`139.81 GiB`, `sm_90`), GPU wall **`184.48 s`** (`<= 1,200 s`), Modal spend **`$0.2326`** (`<= $2.00`), final GPU allocated VRAM **`32.00 MiB`** (`33554432` B `< 50 MiB`), `local_gpu_used = False`.
- **Reproducibility & Integrity:** Run `CUDA_VISIBLE_DEVICES="" python3 -I -B experiments/round_05_sigma_quarter_selector/verify.py --test --require-top-docs` (`3x -I -B` bit-identical, `50/50` in-repo / `44/44` standalone R5 negative controls, pure stdlib), `pytest experiments/round_05_sigma_quarter_selector/test_round5.py`, and `CUDA_VISIBLE_DEVICES="" python3 -I -B experiments/round_05_sigma_quarter_selector/modal_round5_h200.py --cpu-selftest`.
- **Mandatory Energy Disclaimer:** *Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits).*
