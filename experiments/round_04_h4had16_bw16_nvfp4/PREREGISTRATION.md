# Preregistration: Round 04 — `(1/2) H_4 ⊗ Had.16.3`, `BW_16^int`, and `W_white` on Real `14B–31B` Weights, NVFP4, and `mxfp8` Backlog Closure

> **Status:** SHA-256 locked **BEFORE** any Modal H200 GPU launch. Zero post-hoc edits to hypotheses, layer selection, operators, or kill-gate thresholds permitted. Any falsified gate MUST be reported honestly as `FALSIFIED` with zero waivers or goal-post moves.

---

## 1. Scope, Provenance & Resource Envelope

| Field | Locked Specification |
|---|---|
| Repository | `Foundation-0/wc-opti` (`isPrivate = true`, `experiments/round_01..03/` strictly read-only) |
| Experiment Directory | `experiments/round_04_h4had16_bw16_nvfp4/` |
| Pinned Upstream HALO | `whitecircle/halo@competition` (`v1.3.0`, commit `2e91de0e3aab1387d608845ecc3ec119c7924775`) |
| Container Image | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`PyTorch 2.11.0+cu130`, `CUDA 13.0`, `Triton 3.6.0`, `Transformers 5.24.1`) |
| Cloud GPU Target | Single `1x NVIDIA H200` (`sm_90`, `141 GiB` HBM3e, `$4.54/hr`) on Modal |
| Local GPU Policy | **`0` local GPU launches** (`CUDA_VISIBLE_DEVICES=""` for all local CPU preflight, verification, and mutation tests) |
| Weight Cache Reuse | Modal volume `wc-spec-scale-cache` mounted **READ-ONLY** at `/cache` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `$0` re-download for `Qwen/Qwen3-14B`, `google/gemma-4-26B-A4B-it`, `google/gemma-4-31B-it`) + `wc-opti-cache` at `/vol` (`thinkingmachines/Inkling-2-Mini` & `/vol/halo-src`) |
| Hard Spend & Wall Cap | **`<= $2.50` USD total** and **`<= 1,500 s` (`25 min`)** GPU container wall time |
| Telemetry Policy | Thread-safe `20 Hz` `pynvml` monitoring (`poll_fail == 0`, `thr_fail == 0`, `telemetry_complete == true`), steady-state window `>= 2.0 s` (`sample_count >= 35`), verbatim energy variance disclaimer |

---

## 2. Exact Mathematical Operators & Stratified Model Design

### 2.1 Exact Algebraic Operators (`D = 64` & `D = 16`)
1. **`H_4` (`4x4` Walsh-Hadamard):** `H_4[r, c] = (-1)^popcount(r & c)`, normalized `(1/2) H_4` (`±2^-1`, exact in BF16, symmetric, involutive).
2. **`H_16` (`16x16` Walsh-Hadamard):** `Q_16 = (1/4) H_16` (`±2^-2`, exact in BF16, symmetric, involutive).
3. **`H_64` (`64x64` Walsh-Hadamard):** `(1/8)(H_4 ⊗ H_16)` (`±2^-3`, exact in BF16, symmetric, involutive).
4. **`Had.16.3` (`16x16` Sloane / Hall Class-III):** Exact row negative-entry bitmasks:
   `(0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696, 0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E)`.
   Normalized `(1/4) Had.16.3` (`±2^-2`, exact in BF16, orthogonal, **non-involutive**).
5. **`U_64 = (1/2) H_4 ⊗ (1/4) Had.16.3 = (1/8)(H_4 ⊗ Had.16.3)`:** Entries `±1/8 = ±2^-3` (`BF16 ||U_64 U_64^T - I_64||_F == 0.0`), **non-involutive** (`U_64 @ U_64 != I_64`), exact inverse is **`U_64^T`**.
6. **`GSR-64`:** Deterministic Haar-random `64x64` orthogonal matrix (`seed = 20260401`, QR with positive diagonal sign correction) as dense-rotation accuracy ceiling.
7. **`BW_16^int = 2 D_16 + RM(1,4)` vs `Lambda_A(RM(1,4)) = 2 Z^16 + RM(1,4)`:** Exact 32-codeword Reed-Muller `RM(1,4)` coset decoders with Conway-Sloane `D_16` parity-flip CVP (`det(BW_16^int) = 2^12`, `vol^{1/16} = 2^{3/4}`) vs `Z^16` rounding (`det(2Z^16 + RM(1,4)) = 2^11`, `vol^{1/16} = 2^{11/16}`).

### 2.2 Deterministic Stratified Frontier Models & Layers (Locked Before Run)
- **`Qwen/Qwen3-14B`** (`40` layers, `H = 5120`): layers **`[2, 20, 37]`** (early / mid / late)
- **`google/gemma-4-26B-A4B-it`** (`30` layers, `H = 2816`): layers **`[2, 14, 27]`** (early / mid / late, sliding attention so all 7 projections exist)
- **`google/gemma-4-31B-it`** (`60` layers, `H = 5376`): layers **`[2, 30, 57]`** (early / mid / late, sliding attention so all 7 projections exist)
- **Projections (`7` per layer = `21` per model = `63` real weight matrices):** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.

---

## 3. Four Experimental Arms, Controls & Matched Nulls

### Arm A — Real `14B / 26B-A4B / 31B` Weight Rotation × NVFP4 & INT4 + H200 Kernel Throughput
- **Quantizers (`3`):**
  1. `NVFP4_g16`: FP4 E2M1 codebook `{-6,-4,-3,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,3,4,6}` with two-level hardware-faithful scaling (per-row FP32 global scale `amax / (6 * 448)` + per-16-element micro-block FP8 E4M3 scale via `torch.float8_e4m3fn`).
  2. `NVFP4_g64`: Same FP4 E2M1 codebook + FP8 E4M3 scaling with `block_size = 64` (aligned to 64D rotation block).
  3. `INT4_g64`: Symmetric INT4 `[-7, 7]` with per-64-element FP16 scale.
- **Operators (`7` + `2` controls = `9`):** `Identity`, `Block-H4`, `Block-H16`, `Block-H64`, `Had.16.3`, **`U_64` (`U_64^T` inv)**, `GSR-64` ceiling, plus **R5 Bug-Trap `U_64_wrong_inv`** (applying `U_64` instead of `U_64^T` as inverse) and **Matched Null `U_64_shuffled_null`** (deterministic channel permutation `P^T U_64^T Q(U_64 P W)`).
- **Metrics (all computed in FP64):** `sqnr_db`, `rel_frob_err`, `cov_spectral_drift` (`||Σ_q - Σ||_2 / ||Σ||_2` over exact `64x64` block covariance), `cr_peak` (`max|Y| / rms(Y)` of rotated tensor), excess `kurtosis`, `bf16_ortho_err` (`||Q_bf16 Q_bf16^T - I_64||_F` & BF16 weight roundtrip error).
- **Real H200 Throughput (`ms`, `GB/s`, steady-window NVML `W` & `GB/J`):** Benchmark fused Kronecker Triton `U_64` (`(1/2) H_4 ⊗ (1/4) Had.16.3`), PyTorch factored `U_64`, Triton/PyTorch `Block-H16`, `Block-H64`, `Had.16.3`, and dense `64x64` `GSR-64` GEMM on real frontier shapes `[5120, 5120]`, `[17408, 5120]`, and `[5376, 21504]` (BF16).

### Arm B — `BW_16^int` vs `2Z^16 + RM(1,4)` vs `NVFP4` Lattice Quantization + `Q_16` Automorphism Test
- **Sampled Real Weights:** `32,768` deterministic stratified 16-blocks per model (`Qwen3-14B` & `Gemma-4-31B-it`, drawn equally across layers × `{q_proj, o_proj, gate_proj, down_proj}`).
- **Rate-Matched Unclipped L2-Normalized Regime (Exact FP64):** Normalize each 16-block by its `Q_16`-invariant RMS `r = ||w||_2 / 4`, set unit-covolume scale `α_Λ = r / (c_rate * vol(Λ)^{1/16})` (`c_rate = 4.0`), and evaluate exact CVP for `BW_16^int`, `2Z^16 + RM(1,4)`, and `Z^16`. Also report finite-radius 4-bit clipped comparison against `NVFP4_g16`.
- **Exact `Q_16 = (1/4) H_16` Automorphism Invariance Test:** Evaluate every quantizer on both `W` and `Q_16 W = W @ Q_16^T` in FP64 and measure `|SQNR(W) - SQNR(Q_16 W)|` and block-wise `max/mean |err_norm(w) - err_norm(Q_16 w)|`.

### Arm C — `W_white ⊗ U_64` Activation-Aware Layer-Output Test (Strictly Disjoint Cal/Test Splits)
- **Models & Projections:** `Qwen/Qwen3-14B` (layers `[2, 20, 37]`) and `google/gemma-4-31B-it` (layers `[2, 30, 57]`, `BOS = 2` contract enforced), `4` projections per layer (`q_proj`, `o_proj`, `gate_proj`, `down_proj`) = `12` projections per model (`24` total).
- **Disjoint Real Text Prompts:** `16` calibration prompts (`2,048` content tokens) and `8` strictly disjoint held-out test prompts (`1,024` content tokens), fixed `128` content tokens per prompt, `BF16` forward pass reference.
- **Methods (`9` + `2` controls):** `Identity`, `Block-H16`, `U_64`, `W_white_diag` (`diag(Σ)^{1/2}`), `W_white_diag + U_64`, `W_white_diag_half + U_64` (`diag(Σ)^{1/4}`), `W_white_zca64` (`Σ_b^{1/2}`), `W_white_zca64 + U_64`, `W_white_zca64_opt` (`Σ_b^{1/4}`, Cauchy-Schwarz optimal ZCA scaling), **`W_white_zca64_opt + U_64`** (primary candidate), plus **R5 Bug-Trap `W_white_zca64_opt + U_64_wrong_inv`** and **Matched Null `W_white_diag_shuffled_null`** (randomly permuted diagonal channel scales).
- **Metric:** Held-out relative layer-output L2 error `||W_eff X_test^T - W X_test^T||_F / ||W X_test^T||_F` (and output SQNR dB) under both `NVFP4_g16` and `NVFP4_g64`.

### Arm D — `wc-opti` R03 `mxfp8` Row-0 / `K=1152` & Steady-Window NVML Backlog Closure
- **Real `Inkling-2-Mini` `MXFP8` Banks (`8` total: `4` `dn:mxfp8:K1152`, `4` `gu:mxfp8:K2304`, `128` experts each):**
  1. Run `audit_nvfp4_bank_row0(..., quant_format="mxfp8", atol=0.0, rtol=0.0)` on all `8` banks (first `8` experts vs exact CPU ref + full `128`-expert GPU `torch.equal(w_stock, w_k128)` `Δ = 0.0`).
  2. Run live GPU `6/6` R5 fault-injection controls on a real `mxfp8 K=1152` bank (`ROW0_SCALE_PARITY_FAIL`, `BOUNDARY_TILE_PARITY_FAIL`, `ROW0_BATCH_DRIFT`, `ROW0_SINGLETON_DRIFT`, `NON_DETERMINISTIC`, `NON_FINITE_OUTPUT`).
  3. Benchmark real `mxfp8 K=1152` single-bank dequant: Stock HALO eager fallback vs `frozen_bank_k128` fused Triton (`BLOCK_K=128`, `0` eager warnings, bit-exact `Δ = 0.0`) with sustained **`>= 2.0 s` steady-window `20 Hz` NVML**.
  4. Re-measure real `24L` `Inkling-2-Mini` (`48` banks: `40` `nvfp4` + `8` `mxfp8`) dequant lifecycle (`stock_uncached`, `k128_only`, `p2a_kirchhoff_24g_k128_steady`) using **fresh independent cache instances** and sustained **`>= 2.0 s` steady-window `20 Hz` NVML** (`sample_count >= 35`, `nvml_avg_power_w`, `J/step`, `tok/J` at `8192` tok/step equivalent).

---

## 4. Quantitative Preregistered Kill Gates (`G1..G7`)

| Gate | Arm | Exact Pass (`PROMOTE`) Criterion (Fail-Closed; Else `FALSIFIED`) |
|---|---|---|
| **`G1`** | Arm A (Accuracy) | Across all `63` real `14B–31B` matrices: under `INT4_g64` and `NVFP4_g64`, `U_64` achieves strictly higher mean SQNR (`> 0.0 dB` delta) and strictly lower `cr_peak` than `Identity`, `Block-H4`, `Block-H16`, and `Had.16.3` on **`3/3` models** and strictly lower `cov_spectral_drift` than `Identity` on **`3/3` models**; under `NVFP4_g16`, `U_64` achieves `>= 0.0 dB` mean SQNR delta vs `Identity` on **`3/3` models** while maintaining `bf16_ortho_err == 0.0`. |
| **`G2`** | Arm A (Controls) | `bf16_ortho_err == 0.0` for `Identity`, `Block-H4`, `Block-H16`, `Block-H64`, `Had.16.3`, and `U_64` vs `> 1e-3` for Haar `GSR-64`; R5 bug-trap `U_64_wrong_inv` collapses mean SQNR by **`>= 15.0 dB`** (to `< 5.0 dB`) on **`3/3` models** and all `3` quantizers; `U_64_shuffled_null` recorded on all `63` matrices. |
| **`G3`** | Arm A (H200 Speed) | Fused Kronecker Triton `U_64` matches dense `U_64` (`max_abs_err <= 2e-2` BF16 / `<= 1e-5` FP32, `0` non-finite), achieves **`>= 1.25x` geomean speedup** over dense `64x64` `GSR-64` GEMM across `[5120,5120]`, `[17408,5120]`, `[5376,21504]`, stays within `<= 1.35x` latency of `Block-H16`, and exceeds `1,000 GB/s` on `[5376,21504]`. |
| **`G4`** | Arm B (Lattice Gain) | On `32,768` real 16-blocks per model (`Qwen3-14B` & `Gemma-4-31B-it`, unit-covolume `c_rate=4.0`, FP64): `BW_16^int` beats `2Z^16 + RM(1,4)` by **`>= +0.030 dB`** SQNR (asymptotic Voronoi NSM ceiling `+0.0546 dB`, paired block `z >= 5.0`) and beats `Z^16` by **`>= +0.70 dB`** (asymptotic ceiling `+0.8649 dB`) on **`2/2` models** with `100%` verified lattice membership. |
| **`G5`** | Arm B (`Q_16` Symmetry) | On the same `32,768` real 16-blocks per model (FP64, scale-invariant relative block error `rel_err(w) = ||w - w_hat||_2 / ||w||_2`): `BW_16^int` satisfies `|SQNR(W) - SQNR(Q_16 W)| <= 1e-9 dB`, `max |Δrel_err| <= 1e-9`, and `broken_block_fraction (|Δrel_err| > 1e-6) == 0.0` on **`2/2` models**; `2Z^16 + RM(1,4)` breaks `Q_16` invariance with `mean |Δrel_err| >= 1e-3`, `broken_block_fraction >= 0.50` (index-2 odd-parity coset ~66%), and `|SQNR(W) - SQNR(Q_16 W)| > 1e-6 dB` on **`2/2` models**. |
| **`G6`** | Arm C (`W_white ⊗ U_64`) | On strictly disjoint held-out test activations (`12` projections/model × `2` models): primary `W_white_zca64_opt + U_64` (`Σ_b^{1/4} ⊗ U_64`, alongside full `Σ_b^{1/2}` reported transparently) achieves strictly lower mean relative layer-output L2 error than `U_64` alone, `W_white_zca64_opt` alone, and `Block-H16` under **both** `NVFP4_g16` and `NVFP4_g64` on **`2/2` models** (with `>= 5.0%` relative L2 error cut vs `Block-H16` on `Qwen3-14B`); R5 `W_white_zca64_opt + U_64_wrong_inv` yields rel L2 `> 0.50`, and `W_white_diag_shuffled_null` degrades vs `W_white_diag_half + U_64`. |
| **`G7`** | Arm D (`mxfp8` + NVML) | **`8/8`** real `Inkling-2-Mini` `mxfp8` banks pass row-0/boundary audit (`Δ = 0.0`, full 128-expert `torch.equal`); **`6/6`** live GPU `mxfp8` R5 faults caught; `mxfp8 K=1152` Triton achieves **`>= 2.5x` speedup** (`0` warnings, `Δ = 0.0`); every steady-window NVML record has `sample_count >= 35`, `wall_s >= 1.9 s`, `poll_fail == 0`, `thr_fail == 0`, `telemetry_complete == true`, `nvml_avg_power_w > 50.0 W`; Modal spend **`<= $2.50`** and GPU wall **`<= 1,500 s`**. |

---

## 5. Verification, Determinism & Mandatory Energy Disclaimer
- Standalone offline verifier `verify.py` + `test_round4.py` MUST enforce strict JSON parsing (LF-only UTF-8, duplicate-key rejection, finite non-underflowing floats, `type(x) is int`, zero bare `assert`s), re-derive every aggregate, speedup, symmetry delta, kill gate (`G1..G7`), and `REPORT.md` table directly from raw fields, pass **`>= 15` R5 adversarial negative controls**, achieve **`3x -I -B` bit-identical** output (`-I -B`, `-I -O -B`, `-I -B -W error`), pass `aletheia mutate` (`100%` kill rate target on `verify.py`), and pass `aletheia audit-check --safety-scan --prereg-check` (`0` findings, `WEIGHTS = 0`).
- Every report and JSON artifact MUST include the verbatim energy variance disclaimer:
  > *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*
