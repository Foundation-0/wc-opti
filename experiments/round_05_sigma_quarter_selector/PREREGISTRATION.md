# Preregistration: Round 05 — `D^* = Σ^{1/4}|W|^{-1/2}`, Calibration-Frozen Per-Projection Selector, and FP32-Exact Fused Triton `D^* ⊗ U_64` / `Had.16.3` with Thue-Morse (`ABBABAAB`) Co-Timing on Live `1x H200`

> **Status:** SHA-256 locked and committed to git **BEFORE** any Modal H200 GPU launch. Zero post-hoc edits to hypotheses, layer selection, operators, prompt splits, or kill-gate thresholds permitted. Any falsified gate MUST be reported honestly as `FALSIFIED` with zero waivers or goal-post moves.

---

## 1. Scope, Provenance & Resource Envelope

| Field | Locked Specification |
|---|---|
| Repository | `Foundation-0/wc-opti` (`isPrivate = true`, `experiments/round_01..04/` strictly read-only) |
| Experiment Directory | `experiments/round_05_sigma_quarter_selector/` |
| Pinned Upstream HALO | `whitecircle/halo@competition` (`v1.3.0`, commit `2e91de0e3aab1387d608845ecc3ec119c7924775`) |
| Container Image | `public.ecr.aws/whitecircle/halo:hopper-1.3.0` (`PyTorch 2.11.0+cu130`, `CUDA 13.0`, `Triton 3.6.0`, `Transformers 5.24.1`) |
| Cloud GPU Target | Single `1x NVIDIA H200` (`sm_90`, `141 GiB` HBM3e, `$4.54/hr`) on Modal |
| Local GPU Policy | **`0` local GPU launches** (`CUDA_VISIBLE_DEVICES=""` for all local CPU preflight, verification, pytest, and mutation runs) |
| Weight Cache Reuse | Modal volume `wc-spec-scale-cache` mounted **READ-ONLY** at `/cache` (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `$0` re-download for `Qwen/Qwen3-14B`, `google/gemma-4-26B-A4B-it`, `google/gemma-4-31B-it`) + `wc-opti-cache` at `/vol` |
| Hard Spend & Wall Cap | **`<= $2.00` USD total** and **`<= 1,200 s` (`20 min`)** GPU container wall time; post-teardown allocated GPU VRAM **`< 50 MiB`** (`52,428,800` bytes) |
| Telemetry Policy | Thread-safe `20 Hz` `pynvml` monitoring (`poll_fail == 0`, `thr_fail == 0`, `telemetry_complete == true`), steady-state window `>= 2.0 s` (`sample_count >= 35`, `wall_s >= 1.9 s`), verbatim energy variance disclaimer |

---

## 2. Exact Mathematical Operators, Stratified Models & Disjoint Prompts

### 2.1 Exact Algebraic & Scaling Operators
For a linear projection weight matrix $W \in \mathbb{R}^{M \times K}$ ($K$ divisible by $64$) and strictly calibration-only input activations $X_{\text{cal}} \in \mathbb{R}^{N_{\text{cal}} \times K}$:
1. **Per-channel calibration second moment:** $\sigma_j = \frac{1}{N_{\text{cal}}}\sum_{t=1}^{N_{\text{cal}}} (X_{\text{cal}})_{t,j}^2 + \lambda_\sigma$, where $\lambda_\sigma = 10^{-4}\max(\operatorname{mean}_j \frac{1}{N_{\text{cal}}}\sum_t (X_{\text{cal}})_{t,j}^2, 10^{-12})$ (computed in FP64).
2. **Per-channel weight RMS:** $w_j = \sqrt{\frac{1}{M}\sum_{i=1}^{M} W_{i,j}^2 + \lambda_w}$, where $\lambda_w = 10^{-4}\max(\operatorname{mean}_j \frac{1}{M}\sum_i W_{i,j}^2, 10^{-12})$ (computed in FP64).
3. **Diagonal preconditioners** (all normalized by their positive geometric mean $\exp(\frac{1}{K}\sum_j \ln d_j)$ so scale dynamic range stays $O(1)$ while preserving exact scale-invariance of per-row/per-block quantizers):
   - **`Id`:** $d_j = 1$.
   - **`S14` ($\Sigma^{1/4}$):** $d_j \propto \sigma_j^{1/4}$.
   - **`D_star` ($D^* = \Sigma^{1/4}|W|^{-1/2}$):** Exact Cauchy-Schwarz / Lagrange optimum $d_j^* \propto \sigma_j^{1/4} w_j^{-1/2}$.
   - **`S12` ($\Sigma^{1/2}$ overshoot check):** $d_j \propto \sigma_j^{1/2}$.
4. **Exact dyadic orthogonal rotations** (`bf16_ortho_err == 0.0` identically):
   - **`Had.16.3` (`16x16` Sloane / Hall Class-III):** Normalized $(1/4)\,\text{Had.16.3}$ ($\pm 2^{-2}$) with canonical row negative-entry bitmasks `(0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696, 0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E)`. Non-involutive; exact inverse is $\text{Had.16.3}^T$.
   - **`U_64 = (1/2) H_4 ⊗ (1/4) Had.16.3` (`64x64`):** Entries $\pm 2^{-3}$, non-involutive; exact inverse is $U_{64}^T$.
   - **Haar `GSR-64` (`seed = 20260401`) & Walsh `Block-H16`:** Unfused two-pass dense/block baselines for Arm C kernel benchmarking.
5. **Quantization Pipeline:** For operator $(D, R)$, transformed weight is $\tilde{W} = (W \operatorname{diag}(d)) R^T$, quantized as $\tilde{W}_q = Q(\tilde{W})$, and reconstructed as $W_{\text{eff}} = (\tilde{W}_q R)\operatorname{diag}(d^{-1})$. Exact IEEE FP32 matrix products (`allow_tf32 = False`) and FP64 error accumulation are used for all accuracy metrics:
   - Relative held-out layer-output L2 error: $\text{rel\_out\_l2} = \|X_{\text{eval}} W_{\text{eff}}^T - X_{\text{eval}} W^T\|_F / \|X_{\text{eval}} W^T\|_F$.
   - Output SQNR (dB): $\text{out\_sqnr\_db} = 10 \log_{10}(\|X_{\text{eval}} W^T\|_F^2 / \max(\|X_{\text{eval}} W_{\text{eff}}^T - X_{\text{eval}} W^T\|_F^2, 10^{-30}))$.

### 2.2 Locked Stratified Frontier Models, Layers & Disjoint Prompt Corpus
- **`qwen3_14b`** (`Qwen/Qwen3-14B`, `40` layers, `H = 5120`, `has_bos = False`): layers **`[2, 20, 37]`** (explicitly includes `L2_gate_proj` & `L2_down_proj`).
- **`gemma4_26b_a4b`** (`google/gemma-4-26B-A4B-it`, `30` layers, `H = 2816`, `has_bos = True`, `bos_token_id = 2`): layers **`[2, 14, 27]`**.
- **`gemma4_31b`** (`google/gemma-4-31B-it`, `60` layers, `H = 5376`, `has_bos = True`, `bos_token_id = 2`): layers **`[2, 30, 57]`**.
- **Projections (`7` per layer = `21` per model = `63` real frontier projections):** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`.
- **Strictly Disjoint Real Text Splits (`128` content tokens/prompt, BOS stripped before activation capture when `has_bos = True`):**
  - `cal_prompts`: `16` prompts (`2,048` content tokens), SHA-256 `5b87552468e3874353612a3019e8e0a5d7daa12aadceb3253fe2c27c2d22b9dd`.
  - `eval_prompts`: `8` strictly disjoint prompts (`1,024` content tokens), SHA-256 `7d5dc03d355677a821c1339bb1bf7362a42812a6e90da0c52f2f92da90535793`.
  - Disjointness asserted by empty intersection of per-prompt SHA-256 digests (`set(cal_item_sha256s) & set(eval_item_sha256s) == set()`).

---

## 3. Three Experimental Arms, Controls & Matched Nulls

### Arm A — `D^* = Σ^{1/4}|W|^{-1/2}` vs `Σ^{1/4}` vs `Id` vs `Σ^{1/2}` × `Had.16.3` vs `U_64` on Real `14B / 26B-A4B / 31B` Held-Out Layer-Output MSE
- **Quantizers (`3`):**
  1. `nvfp4_g16`: Two-level hardware-faithful NVFP4 (FP4 E2M1 + per-16 FP8 E4M3 micro-block scale + per-row FP32 global scale).
  2. `nvfp4_g64`: Same two-level NVFP4 with `group_size = 64`.
  3. `int4_g64`: Symmetric INT4 `[-7, 7]` with per-64 FP16 scale.
- **Operators (`8` + `1` R5 bug-trap = `9`):**
  `id`, `s14_id`, `d_star_id`, `s14_had163`, `d_star_had163`, `s14_u64`, `d_star_u64`, `s12_u64` (overshoot check), plus **`d_star_u64_wrong_inv_r5`** (applies `U_64` instead of `U_64^T` as inverse).
- **Diagnostics:** Per-projection `cal_rel_out_l2`, `eval_rel_out_l2`, `eval_out_sqnr_db`, channel-RMS coefficient of variation, and Pearson correlation `corr(log(sigma), log(w_sq))`.

### Arm B — Calibration-Frozen Per-Projection Selector (Zero Eval Leakage!)
- **Candidate Pool (`7` operators):** `("id", "s14_id", "d_star_id", "s14_had163", "d_star_had163", "s14_u64", "d_star_u64")`.
- **Protocol (per model × quantizer, across all `3` models × `3` quantizers = `9` cells):**
  1. Freeze `cal_selected_map[proj] = argmin_{op in pool} cal_rel_out_l2(proj, op)` using **ONLY `cal_prompts`**.
  2. Evaluate frozen `cal_selected_map` on strictly held-out `eval_prompts`: mean `rel_out_l2`, mean `out_sqnr_db`, per-layer win count vs `id` and vs fixed `s14_u64` (and vs `d_star_u64`), plus dedicated readout of `qwen3_14b L2_gate_proj` & `L2_down_proj`.
  3. **Shuffled-Selector Matched Null (`shuffled_null`):** Evaluate both a primary deterministic permutation (`seed = 20260501 + cell_idx`) AND exact mean across `100` deterministic permutations of `cal_selected_map` across the `21` projections.
  4. **Oracle Eval-Selected Upper Bound (`oracle_upper_bound`, explicitly labeled `CEILING_LEAKAGE_DIAGNOSTIC_ONLY`):** `oracle_map[proj] = argmin_{op in pool} eval_rel_out_l2(proj, op)`. Quantify exact generalization gap `cal_selected_mean_rel_l2 - oracle_mean_rel_l2` and exact selector agreement fraction.

### Arm C — FP32-Exact Fused Triton `D^* ⊗ U_64` & `D^* ⊗ Had.16.3` + Thue-Morse (`ABBABAAB`) Co-Timing + Steady-Window `20 Hz` NVML
- **Kernels (`2` fused Triton operators × `2` precision modes):**
  1. **FP32-Exact Fused (`input_precision="ieee"`, `OUT_FP32=True`):** Single-pass 2D-grid `(cdiv(M, BLOCK_M), K // 64)` Triton kernels loading `d` once per 64-channel column block into registers, multiplying `x * d` in FP32, computing exact IEEE FP32 `16x16` dots (`Had.16.3^T`) + register-only FP32 `H_4` butterfly (for `U_64`), storing FP32 output. Verified against FP32 reference `(x * d) @ R^T` on both FP32 and BF16 inputs + roundtrip (`max_abs_err <= 1e-5`).
  2. **BF16-IO Fused (`OUT_FP32=False`):** Single-pass 2D-grid Triton kernels performing `x_bf16.float() * d_f32` in registers, FP32-accumulated Tensor-Core `16x16` dot + FP32 `H_4` butterfly, storing BF16 once (`4 B/elem` vs `8 B/elem` unfused two-pass).
- **Shapes (`4` realistic `14B / 31B` activation/weight shapes):** `(2048, 5120)`, `(2048, 14336)`, `(8192, 5120)`, `(8192, 14336)`.
- **Thue-Morse (`ABBABAAB`) Palindromic Co-Timing (`4` paired comparisons × `4` shapes = `16` schedules):**
  - Exact 8-slot schedule `A, B, B, A, B, A, A, B` (`A` = unfused two-pass baseline, `B` = fused Triton), after prior warmup and autotuning:
    - Linear moment cancellation: $\sum_{t \in A} t - \sum_{t \in B} t = 14 - 14 = 0$.
    - Quadratic moment cancellation: $\sum_{t \in A} t^2 - \sum_{t \in B} t^2 = 70 - 70 = 0$.
  - Pairs:
    1. `bf16_dstar_u64`: Fused Triton BF16-IO `D^* ⊗ U_64` vs unfused two-pass BF16 (`scale` + `cuBLAS GSR-64`).
    2. `bf16_dstar_had163`: Fused Triton BF16-IO `D^* ⊗ Had.16.3` vs unfused two-pass BF16 (`scale` + Triton `Block-H16`).
    3. `f32_dstar_u64`: Fused Triton FP32-Exact `D^* ⊗ U_64` (`BF16 in -> FP32 out`) vs unfused two-pass FP32 (`scale` + `cuBLAS GSR-64`, `allow_tf32=False`).
    4. `f32_dstar_had163`: Fused Triton FP32-Exact `D^* ⊗ Had.16.3` (`BF16 in -> FP32 out`) vs unfused two-pass FP32 (`scale` + `cuBLAS Block-H16`, `allow_tf32=False`).
- **Steady-Window `20 Hz` NVML (`32` steady records = `4` shapes × `4` pairs × `2` sides):** Sustained `>= 2.1 s` continuous GPU window per record (`sample_count >= 35`, `poll_fail == 0`, `thr_fail == 0`, `telemetry_complete == true`), reporting `nvml_avg_power_w`, `energy_joules`, `tok_per_j` (`M` tokens/call), `gb_per_j`, `peak_temp_c`, and `throttle_mask_or`.

---

## 4. Quantitative Preregistered Kill Gates (`G1..G7`)

| Gate | Arm | Exact Pass (`PROMOTE`) Criterion (Fail-Closed; Else `FALSIFIED`) |
|---|---|---|
| **`G1`** | Arm A (`D^*` & `Σ^{1/2}` Overshoot) | On strictly held-out `eval_prompts` across all `63` real projections (`3` models): (a) `d_star_u64` achieves strictly lower mean `rel_out_l2` than `s14_u64` on **`>= 2/3` models** under both `nvfp4_g64` and `int4_g64`, AND strictly lower mean `rel_out_l2` than `id` on **`3/3` models** under both `nvfp4_g64` and `int4_g64`; (b) `s12_u64` (`Σ^{1/2}` overshoot) has strictly higher (worse) mean `rel_out_l2` than `s14_u64` across **`9/9`** `(model, quantizer)` cells; (c) R5 bug-trap `d_star_u64_wrong_inv_r5` yields mean `rel_out_l2 > 0.50` (`out_sqnr_db < 6.0 dB`) across **`9/9`** cells. |
| **`G2`** | Arm A (`Had.16.3` vs `U_64` Split) | On held-out `eval_prompts` across `63` real projections: (a) under `nvfp4_g16`, block-16 `d_star_had163` has strictly lower mean `rel_out_l2` than `d_star_u64` AND `s14_had163` has strictly lower mean `rel_out_l2` than `s14_u64` on **`3/3` models**; (b) under both `nvfp4_g64` and `int4_g64`, block-64 `d_star_u64` has strictly lower mean `rel_out_l2` than `d_star_had163` AND `s14_u64` has strictly lower mean `rel_out_l2` than `s14_had163` on **`3/3` models**. |
| **`G3`** | Arm B (Cal-Frozen Selector) | Using `cal_selected_map` frozen strictly on `cal_prompts` and evaluated on disjoint `eval_prompts`: `cal_selected` achieves strictly lower mean `rel_out_l2` AND strictly higher mean `out_sqnr_db` than **both** `id` AND fixed `s14_u64` across **`3/3` models** on **both `nvfp4_g16` and `nvfp4_g64`** (`6/6` cells). |
| **`G4`** | Arm B (`L2_gate_proj` & Controls) | (a) On `qwen3_14b L2_gate_proj` under `nvfp4_g16`, `cal_selected` achieves `out_sqnr_db >= id_sqnr_db - 0.50 dB` AND beats fixed `s14_u64` by `>= +2.0 dB` (`rel_out_l2 < s14_u64`); (b) `100`-permutation `shuffled_null` mean `rel_out_l2` strictly degrades (higher error than `cal_selected`) on every `(model, quantizer)` cell with `>= 2` distinct selected operators; (c) `oracle_upper_bound` satisfies `oracle_mean_rel_l2 <= cal_selected_mean_rel_l2` on all `9/9` cells. |
| **`G5`** | Arm C (FP32-Exact Parity & Ortho) | (a) FP32-exact (`ieee`) fused Triton `D^* ⊗ U_64` and `D^* ⊗ Had.16.3` achieve **`max_abs_err <= 1e-5`** vs FP32 reference on both FP32-in and BF16-in (`-> FP32 out`) plus exact roundtrip `max_abs_err <= 1e-5` and `all_finite == true`; (b) BF16-IO fused Triton achieves `max_abs_err <= 2e-2` vs FP32 reference and `all_finite == true`; (c) exact dyadic `bf16_ortho_err == 0.0` for both `U_64` and `Had.16.3`. |
| **`G6`** | Arm C (Thue-Morse Speedup) | Under verified Thue-Morse `ABBABAAB` co-timing (`linear_diff == 0`, `quad_diff == 0`) across all `4` shapes `(2048,5120)`, `(2048,14336)`, `(8192,5120)`, `(8192,14336)`: (a) BF16-IO fused `D^* ⊗ U_64` achieves **`>= 1.25x` geomean speedup** vs unfused two-pass (`scale + cuBLAS GSR-64`), `> 1.0x` on `4/4` shapes, and `>= 1,500 GB/s` effective HBM bandwidth on `8192x14336`; (b) BF16-IO fused `D^* ⊗ Had.16.3` achieves **`>= 1.25x` geomean speedup** vs unfused (`scale + Block-H16`); (c) FP32-exact fused `D^* ⊗ U_64` and `D^* ⊗ Had.16.3` each achieve **`>= 1.25x` geomean speedup** vs unfused two-pass FP32. |
| **`G7`** | Arm C & Global (NVML & Budget) | All `32/32` steady-window `20 Hz` NVML records satisfy `sample_count >= 35`, `wall_s >= 1.9 s`, `poll_fail == 0`, `thr_fail == 0`, `telemetry_complete == true`, `nvml_avg_power_w > 50.0 W`, and `tok_per_j > 0.0`; fused `bf16_dstar_u64` achieves strictly higher `tok_per_j` than unfused on `8192x14336`; final GPU teardown allocated VRAM **`< 50 MiB`** (`52,428,800` bytes); Modal spend **`<= $2.00`**, GPU wall **`<= 1,200 s`**, and `local_gpu_used == false`. |

---

## 5. Verification, Determinism & Mandatory Energy Disclaimer
- Standalone offline verifier `verify.py` + `test_round5.py` MUST enforce strict JSON parsing (LF-only UTF-8, duplicate-key rejection, finite non-underflowing floats, `-0.0` rejection, `type(x) is int`, zero bare `assert`s), single-thread BLAS, RSS/wall telemetry to `stderr`, re-derive every aggregate, per-layer win count, `L2_gate_proj` readout, Thue-Morse moment check, NVML physics, kill gate (`G1..G7`), and `REPORT.md` Table `0..6` & prose numbers directly from raw fields, pass **`>= 18` R5 adversarial negative controls**, achieve **`3x -I -B` bit-identical** output (`-I -B`, `-I -O -B`, `-I -B -W error`), target `100%` kill rate on `verify.py` under `aletheia mutate --max-mutants 0`, and pass `aletheia audit-check --safety-scan --include-host-hygiene --prereg-check` (`0` findings, `WEIGHTS = 0`, `PYCACHE = 0`).
- Every report and JSON artifact MUST include the verbatim energy variance disclaimer:
  > *"Energy readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits)."*
