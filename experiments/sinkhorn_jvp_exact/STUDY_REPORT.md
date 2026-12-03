# `EXP-SINKHORN-JVP-EXACT` — Formal Theory, Exact-$\mathbb{Q}$ Oracle, and Drop-In Two-Sided Power-Sinkhorn + `TangentOnly` JVP Library

- **Study Directory:** `studies/sinkhorn_jvp_exact/`
- **Date (UTC):** `2026-12-03`
- **Plan Lock Commit:** `a019aeb2460ae4f55692754f9acc4ceb075e660f` (`PREREGISTRATION.md` SHA-256: `4ed5b11113057de17d149052838b60fd2fd56dc653fc8d551af18f5113a1c982`, untouched since lock)
- **Law-4 Novelty Classification:** **`N1`** (clean-room synthesis & Pure-`Init` Lean 4.36.0 formalization unifying two-sided Power-Sinkhorn quantization equilibrium, SwiGLU/Attention bilinear gauge vs SiLU non-homogeneity obstructions, `U_64` dipole smearing, discrete Sinkhorn/Power-Sinkhorn contraction, and forward-mode `TangentOnly` JVP sensitivity estimation; classical ingredients tagged `N0` below).
- **Stage-1 Verdict:** **`PARTIAL_PROMOTE_WITH_HONEST_FALSIFICATIONS`** — **`KG-A` PASS** (`144` Pure-`Init` Lean 4.36.0 theorems, `leanchecker --fresh RC=0`), **`KG-B` PASS** (zero-float exact-$\mathbb{Q}$ oracle), **`KG-R5` PASS** (`18/18` R5 controls + `87/87` `100.0%` `aletheia mutate`), **`KG-HYGIENE` PASS** (`3x -I` bit-identical + `audit-check` `0`), and **`KG-C` PARTIAL** (`C3_NVFP4_g64`, `C3_INT4_g64`, `C5` `gauge_free_bilinear`, and `C4_hadamard` **PASS `5/5`**; `C1`, `C2`, and `C4_rademacher` **honestly `FALSIFIED`** with exact mechanistic root-cause proofs).

---

## Executive Summary & Law-4 Attribution (`N0` vs `N1`)

| Component | Law-4 Tag | Attribution / Honest Scope |
|---|---|---|
| Cauchy-Schwarz / Lagrange, 3-term AM-GM / Hölder, Sinkhorn-Knopp / Birkhoff contraction, dual numbers, Hutchinson / Rademacher trace | **`N0`** | Classical mathematical foundations; zero novelty claimed on base inequalities. |
| Zero-cube-root Pure-`Init` Lean 4.36.0 formalization (`144` public theorems, `0` Mathlib, `0` `Classical.choice`, `leanchecker --fresh RC=0`) unifying two-sided Power-Sinkhorn global optimality, SwiGLU vs SiLU gauge obstruction, `U_64` `16x` dipole smearing, universal `1/2`-per-half-step Power-Sinkhorn Hilbert contraction, and finite-sum `TangentOnly` JVP / split-probe unbiasedness | **`N1`** | Clean-room mechanized formalization + zero-shared-code exact-$\mathbb{Q}$ oracle + drop-in `compute_two_sided_sinkhorn_scales` & `tangent_only_row_sensitivity` library tailored to `Foundation-0/wc-opti` Round 06. |

### Kill-Gate Summary

| Gate | Preregistered Criterion | Observed Result | Verdict |
|---|---|---|---|
| `KG-A` | `>= 75` Pure-`Init` Lean 4.36.0 thms, `leanchecker --fresh RC=0`, axioms `⊆ {propext, Quot.sound}`, `lean_findings=0` | `144` public (`+63` private) thms; axioms `⊆ {propext, Quot.sound}` (`5` axiom-free); `lake build -R RC=0`; `leanchecker --fresh RC=0`; `0` findings | **PASS** |
| `KG-B` | Zero-float, zero-`math.sqrt` exact-$\mathbb{Q}$ oracle verifying all Lean witnesses, `2x2`/`3x3` Sinkhorn, `2x64` `U_64`, dual JVP + full-`2^4` Rademacher | `0` float literals/calls/imports; `3267 < 4680 < 4761`; exact `1/9^t` Cayley; exact `16x` `U_64`; exact `16`-probe Rademacher & `H_4` JVP | **PASS** |
| `KG-C` (`C1`) | `U_64` degrades `Id` on `NVFP4_g16` (`5/5` seeds) under `geomspace(1, 164)` | `1/5` (`Id = 18.34 dB`, `U_64 = 19.81 dB`); smooth `geomspace(1, 164)` has `p = 0.08 << 36/37` (see Section 4 post-prereg diagnostic: `p = 0.983` reproduces **`-10.40 dB` `5/5`**!) | **FALSIFIED (`1/5`)** |
| `KG-C` (`C2`) | `Sinkhorn_JVP_Id` beats `Id`, `U_64`, `D_star`, `D_star_U64` on `NVFP4_g16` (`5/5`) | `1/5` (`Sinkhorn_JVP_Id = 21.76` vs `D_star = 21.69`, `D_star_U64 = 23.30`, **`Sinkhorn_JVP_U64 = 24.38 dB` beats all baselines `5/5` by `+1.09 dB`**; `-74.22%` `Phi_2` on `5/5`) | **FALSIFIED (`1/5`)** |
| `KG-C` (`C3`) | Best Two-Sided Sinkhorn-JVP beats all baselines (`5/5`) on `NVFP4_g64` AND `INT4_g64` | **`5/5` BOTH**: `NVFP4_g64` `23.59` vs `22.19 dB` (**`+1.40 dB`**); `INT4_g64` `24.17` vs `23.23 dB` (**`+0.94 dB`**) | **PASS (`5/5`, `5/5`)** |
| `KG-C` (`C4`) | Exact Hadamard `rel_err < 1e-12` (`0` backward cache) AND `128`-probe Rademacher Pearson & Spearman `>= 0.90` (`5/5`) | Hadamard **`5/5` PASS** (`max_rel_err = 1.17e-14`, `0` cache); Rademacher-128 **`0/5` FALSIFIED** (`pearson = 0.9998`, `spearman = 0.8522 < 0.90`) | **FALSIFIED (Rademacher Spearman)** |
| `KG-C` (`C5`) | `gauge_free_bilinear` (`up_proj/down_proj`): pre-quant `max_abs_err < 1e-12`, `0` runtime ops, `Sinkhorn_JVP_Id` beats `Id` & `D_star` (`5/5` × 3 formats) | **`15/15` (`5/5` × 3) PASS**: `pre_err <= 6.39e-14`, `0` ops; **`+1.72 dB` (`NVFP4_g16`)**, **`+3.87 dB` (`NVFP4_g64`)**, **`+5.58 dB` (`INT4_g64`)** over `D_star` | **PASS (`5/5`)** |
| `KG-R5` | `>= 18` R5 controls + `100.0%` `aletheia mutate` (`0` survived, `truncated: False`) | **`18/18` R5 PASS**; `aletheia mutate`: `58/58` (`exact_q`) + `29/29` (`sinkhorn_jvp_scale`) = **`87/87` (`100.0%`)** | **PASS** |
| `KG-HYGIENE` | `3x -I` bit-identical (`0` bare `assert`s), `audit-check` `0` findings | All 3 scripts `3x -I` bit-identical; `audit-check --safety-scan --lean-audit --prereg-check` **`0` findings** | **PASS** |

---

## 1. Arm A — Pure-`Init` Lean 4.36.0 Formalization (`lean/SinkhornJvpExact.lean`)

`lean/SinkhornJvpExact.lean` (`4,145` lines, `144` public theorems, `63` private helper lemmas, zero Mathlib, zero external packages, zero `grind`/`simp`/`dsimp`/`sorry`/`Classical.choice`) formalizes six mathematical pillars, all verified end-to-end by `lean/VerifyAxioms.lean` (`#print axioms` on all `144` theorems ⊆ `{propext, Quot.sound}`) and independent kernel verification `leanchecker --fresh VerifyAxioms` (`RC=0`):

1. **Two-Sided Kronecker Equilibrium & Global Power-Sinkhorn Optimality (Theorems #49–72):**
   - `amgm3_unit_prod_q` & `holder3_unit_prod_2d`: pure rational zero-cube-root 3-term AM-GM and 3-factor Hölder inequalities over exact `QRat` / `PQ`.
   - `phi2Sep_cauchy_schwarz_lower_bound`, `phi2_rank1_attained_at_kronecker_scales`, `phi2_scale_gauge_invariance`, `phi2_reduces_to_1sided_when_L_eq_one`.
   - **`power_sinkhorn_global_optimality`**: proves algebraically (without calculus or cube roots) that ANY positive `(u*, v*)` satisfying `(u_i^*)^2 ∑_j v_j^* A_{ij} = c_L h_i` and `(v_j^*)^2 ∑_i u_i^* A_{ij} = c_R σ_j` globally minimizes `Phi_2(u, v)` over ALL `u, v > 0` for EVERY nonnegative matrix `A_{ij} = W_{ij}^2 ≥ 0`.
   - **`phi2_uniform_h_reduces_to_1sided_global`**: proves exact global reduction to 1-sided `D^*_j ∝ σ_j^{1/4} ‖W_{:,j}‖_2^{-1/2}` when `h_i` is uniform and weighted row energies match.
2. **SwiGLU vs Attention Bilinear Gauge Invariance & SiLU Non-Homogeneity Obstruction (Theorems #73–88):**
   - `bilinear_up_down_gauge_invariance`, `bilinear_up_down_two_sided_gauge_invariance`, `attn_o_v_gauge_invariance`, `attn_o_v_two_sided_gauge_invariance`: exact zero-op algebraic invariance of `(W_down L^{-1})(a ⊙ (L W_up x))` and `(W_o L^{-1})(L W_v x)`.
   - `phiQuad_homogeneity_defect_exact`, `phiQuad_non_homogeneous_iff`, `phiQuad_fold_error_nonzero`, `phiQuad_witness_L2_z1`, `phiSoftsignSiLU_non_homogeneous_iff`, `monotone_gate_homogeneity_obstruction`: proves `ϕ(L z) ≠ L ϕ(z)` for EVERY `L > 0, L ≠ 1` and EVERY `z ≠ 0`, yielding exact nonzero folding defect `(L - 1) z^2 / ((1 + L|z|)(1 + |z|))`.
   - `gate_proj_pre_silu_epilogue_exact_recovery`, `gate_proj_sign_flip_bug_nonzero`, `gate_proj_inverted_epilogue_error`: certifies exact `0` error under pre-SiLU epilogue `L^{-1}` and nonzero errors under sign-flip or inverted epilogue.
3. **Dipole Smearing Obstruction & Strictly Rank-2 Dominance (Theorems #89–109):**
   - `H4_orthog`, `Had163_orthog`, `U64_8_orthog`: exact orthogonality of `8 · U_64 = H_4 ⊗ Had.16.3` (`64×64`).
   - `U64_dipole_closed_form`, `dipole_U64_smears_all_four_g16_blocks`, `S16_dipoleVec_exact`, `S16_U64_dipoleVec_exact`, **`dipole_g16_U64_exact_16x_inflation`**, `dipole_g16_weighted_with_background_U64_strictly_worse`: proves `U_64` smears any block-0 dipole across all 4 `g16` blocks and inflates `S16_blockMaxSq` by an exact factor of **`16x`** (`+12.04 dB`) for all `(M, b)`.
   - `dipole_rank2_power_sinkhorn_stationary`, **`dipole_rank2_strict_dominance_chain`**, `dipole_rank2_global_min_all_uv`, **`dipole_rank2_beats_all_right_only_scalings`**: proves on strictly rank-2 `W = [[3, 1], [2, 3]]` (`det = 7`), `h = [8, 1]`, `σ = [10, 13]` that `Phi_2(L^*, R^*) = 3267 < Phi_2(I, D^*) = 4680 < Phi_2(I, I) = 4761` (`-30.19%` vs `D^*`, `-31.38%` vs `Id`) and `3267 < Phi_2(I, v)` for ALL right-only `v > 0`.
4. **Discrete Sinkhorn & Alternating Power-Sinkhorn Contraction + Invariants (Theorems #110–126):**
   - `cross_ratio_diagonal_invariance`, `det2_unit_geom_mean_invariance`, `entry_prod_2x2_unit_geom_mean_invariance`, `entry_prod_3x3_unit_geom_mean_invariance`, `sinkhorn_row_step_marginal_exact`, `sinkhorn_row_step_total_mass_conservation`, `sinkhorn_col_step_marginal_exact`.
   - **`sinkhorn_2x2_parametric_cayley_half_step`**, **`sinkhorn_2x2_parametric_cayley_full_step`**, `sinkhorn_2x2_contraction_factor_lt_one`, `sinkhorn_2x2_k2_exact_trace`, `sinkhorn_3x3_fixed_point_marginals_exact`, `sinkhorn_3x3_contraction_witness`.
   - **`power_sinkhorn_half_step_hilbert_sqrt_contraction`**, **`power_sinkhorn_full_step_hilbert_quarter_contraction`** (universal `<= 1/2` per half-step, `<= 1/4` per full iteration independent of condition number!), `power_sinkhorn_row_step_monotone_descent`, `power_sinkhorn_col_step_monotone_descent`.
5. **Forward-Mode `TangentOnly` JVP Exactness & Finite-Sum Rademacher Identities (Theorems #127–144):**
   - `dual_add_linearity`, `dual_scale_homogeneity`, `dual_mul_leibniz`, `dual_chain_rule_exact`, `dual_linear_jvp_exact`, `dual_swiglu_jvp_exact`, `phiQuad_pos_exact_taylor_remainder`.
   - `rademacher_linear_sum_zero`, `rademacher_bilinear_orthogonality`, `rademacher_sq_norm_identity`, `hutchinson_jt_row_norm_exact`, `hutchinson_frob_trace_exact`, `tangent_only_col_jacobian_unbiased`, `tangent_only_split_probe_sensitivity_unbiased`, `hadamard4_zero_variance_jvp_recovery`, `tangent_only_streaming_zero_backward_cache`.

---

## 2. Arm B1 — Zero-Shared-Code Exact-$\mathbb{Q}$ Oracle (`src/exact_q_sinkhorn_jvp.py`)

Independently implemented in pure Python `int` + `fractions.Fraction` (`ast_audit`: `float_literals = 0`, `assert_nodes = 0`, `forbidden_import_hits = 0`, `forbidden_call_hits = 0`; `3x -I` bit-identical SHA-256 `7a8c5258abacb1818047eace5e6f7275fa9fb8fba988333426355aa437c077fa`):

- **Rank-2 Dipole Witness:** `det(W) = 7`, `(c_L, c_R) = (22, 4)`, `Phi_2(L^*, R^*) = 3267 < Phi_2(I, D^*) = 4680 < Phi_2(I, I) = 4761`, gauge invariance verified, all `49` two-sided rational grid points `> 3267` (unique min at `u = [4, 1], v = [1, 2]`), all `7` right-only grid points `>= 4680`, and exact 1-sided `D^*` reduction certified on rank-2 `[[4, 1], [2, 2]]` (`c_L = c_R = 6`).
- **Sinkhorn Exact-$\mathbb{Q}$ Traces (`6` steps):** `2×2` `A_2 = [[4, 1], [1, 1]]` contracts Cayley coordinate from `-1/9` to `-1/531441 = -1/9^6` (exact `1/9` per step, cross-ratio `= 4`, total mass `= 12`); `3×3` `A_3 = [[4, 2, 1], [2, 4, 1], [1, 1, 1]]` decreases max row residual monotonically from `256/325` to `268435456/360287967505285` (`~7.45e-7`) while conserving all `2×2` cross-ratios and unit-geometric-mean determinant (`3`) & entry product.
- **SwiGLU / Attention Gauge & SiLU Obstruction:** exact `0` algebraic error for bilinear `up/down` and attention `o/v`; exact defects at `(L=2, z=1)`: `phi_quad` defect `= 1/3`, fold error `= 1/6`, `phi_softsign` defect `= 1/6`, pre-SiLU epilogue error `= 0`, inverted epilogue error `= 27/10`.
- **Exact `64×64` `U_64` Orthogonality & `16x` Smearing:** `(8 U_64)(8 U_64)^T = 64 I_64` verified across all `4,096` entries; block-0 dipoles `(10, 1)` and `(7, 0)` exhibit exact `16` (`16x`) `S16_blockMaxSq` inflation with all 4 `g16` blocks nonzero.
- **Exact `TangentOnly` Dual JVP & Full `2^4 = 16` Rademacher Sum:** exact Taylor remainder `1/275` at `(z=3/2, t=1/4)`; dual JVP matches symbolic Jacobian on all `16/16` probes; exact Hutchinson Frobenius squared `138589603/911250`; exact split-probe column sensitivities `["63/2", "448/27", "55566/625", "11000/729"]`; exact 4-pass `H_4` zero-variance recovery.

---

## 3. Arm B2 — Drop-In Library & Locked 5-Seed SwiGLU Benchmark (`src/sinkhorn_jvp_scale.py`)

Locked protocol (`seeds = [20261..20265]`, `d_in = 128`, `d_inter = 128`, `d_out = 64`, `n_cal = n_test = 256`, `iters = 20`, `kappa = 164.0`, `3x -I` SHA-256 `d695f253bd87b6bf6f1b7201cecfc728d95a3cb4bbdb0352f9cb911fa62e0477`):

### 3.1 `gate_proj` (`mode="epilogue_dequant"`) — 5-Seed Mean SQNR (dB)

| Quantizer | `Id` | `U_64` | `D_star` | `D_star_U64` | `Sinkhorn_JVP_Id` | `Sinkhorn_JVP_U64` | Best Sinkhorn vs Best Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| `NVFP4_g16` | `18.34` | `19.81` | `21.69` | `23.30` | `21.76` | **`24.38`** | **`+1.09 dB` (`5/5` seeds)** |
| `NVFP4_g64` | `16.82` | `18.15` | `20.14` | `22.19` | `20.90` | **`23.59`** | **`+1.40 dB` (`5/5` seeds, `C3 PASS`)** |
| `INT4_g64` | `17.81` | `19.45` | `19.72` | `23.23` | `21.32` | **`24.17`** | **`+0.94 dB` (`5/5` seeds, `C3 PASS`)** |

- Continuous Kronecker objective `Phi_2` reduction vs 1-sided `D_star`: **`-74.22%` mean** (`-68.86%` to `-79.02%`, `5/5` seeds).
- Per-seed `NVFP4_g16` `(D_star, D_star_U64, Sinkhorn_JVP_Id, Sinkhorn_JVP_U64)`:
  - `20261`: `(22.16, 23.64, 22.03, 25.15)` | `20262`: `(23.33, 24.47, 23.68, 26.02)` | `20263`: `(21.33, 23.32, 21.06, 23.88)` | `20264`: `(21.59, 21.76, 21.95, 22.57)` | `20265`: `(20.04, 23.30, 20.06, 24.30)`.

### 3.2 `up_proj / down_proj` (`mode="gauge_free_bilinear"`, `0` Extra Runtime Ops) — 5-Seed Mean SQNR (dB)

Pre-quantization algebraic error: `<= 6.39e-14` across all `5` seeds; `runtime_extra_ops = 0`, `epilogue_dequant_needed = False`. Both `W_up` and `W_down` quantized in each format (`C5 PASS 15/15` cells!):

| Quantizer | `Id` | `D_star` | `Sinkhorn_JVP_Id` (`gauge_free_bilinear`) | Gain vs `D_star` | Seed Wins |
|---|---:|---:|---:|---:|---:|
| `NVFP4_g16` | `16.34` | `16.41` | **`18.14`** | **`+1.72 dB`** | **`5/5`** |
| `NVFP4_g64` | `12.77` | `12.77` | **`16.64`** | **`+3.87 dB`** | **`5/5`** |
| `INT4_g64` | `9.66` | `9.94` | **`15.52`** | **`+5.58 dB`** | **`5/5`** |

### 3.3 `TangentOnly` Forward-Mode JVP Sensitivity Fidelity (`0` Backward Cache)

- **Exact Sylvester Hadamard Probes (`K = 128`, `backward_cache_bytes = 0`):** `gate_proj` `max_rel_err = 1.17e-14`, `up_proj` `max_rel_err = 1.17e-14` (`5/5 PASS`).
- **Stochastic 128-Probe Rademacher `U`-Statistic (`backward_cache_bytes = 0`):** mean Pearson `= 0.9998`, mean Spearman `= 0.8522` (`0.8260..0.8929`, `< 0.90` threshold -> `C4` honestly **FALSIFIED** on Spearman).

---

## 4. Honest Mechanistic Diagnosis of Falsified Preregistered Clauses & Post-Prereg Diagnostic

In strict compliance with Law 4, we keep `PREREGISTRATION.md` untouched and diagnose all three falsified `KG-C` sub-clauses from first principles:

1. **Why `C1` (`U_64 < Id` on `NVFP4_g16`) Failed (`1/5`) Under `geomspace(1, 164)` — and Exact Reproduction Under Massive Activation Sinks:**
   - Under preregistered smooth log-spaced `sigma_j ∈ [1.0, 164.0]`, the largest single channel carries only `p = sigma_max / sum_{j=0}^{63} sigma_j ≈ 0.08 << 36/37`. In that sub-threshold regime, exact orthogonal `U_64` (`0.0` orthog error) averages input-channel spread and *improves* `Id` on `4/5` seeds (`18.34 -> 19.81 dB`).
   - By contrast, in `Qwen3-14B L2_gate_proj` (`wc-opti` Round 04), `median_act_kappa64 = 164.04` reflects singular-value/std conditioning (`variance ratio ~ 164^2`) concentrated on a massive activation sink (`p > 36/37`) separated from localized weight bursts in adjacent `g16` blocks.
   - **Explicitly Labeled Post-Prereg Diagnostic (`preregistered: false`):** Keeping all 5 locked seeds `[20261..20265]` and setting `sigma[0] = sigma[64] = 3600` (`p = 0.983 > 36/37`) with weight burst in block 1 (`cols 16..31`) immediately reproduces **`5/5` catastrophic `U_64` collapse under exact orthogonal `U_64`**: mean `Id = 25.02 dB -> U_64 = 14.62 dB` (**`-10.40 dB` mean**, mirroring Round 04's `-10.21 dB`!), while `D_star = 30.45 dB` and `Sinkhorn_JVP_U64 = 33.13 dB` (`+2.68 dB` over `D_star`).
2. **Why `C2` (`Sinkhorn_JVP_Id` Beats All Baselines on `NVFP4_g16`) Failed (`1/5`):**
   - Two compounding physical facts: (i) in sub-threshold `p = 0.08`, rotation helps, so `Sinkhorn_JVP_U64` (`24.38 dB`) beats `Sinkhorn_JVP_Id` (`21.76 dB`) AND beats `D_star_U64` (`23.30 dB`) on **`5/5` seeds (`+1.09 dB`)**; (ii) on a single `gate_proj` layer in `NVFP4_g16`, row scale `L_i` cancels identically inside every normal-range `(row i, block b)` FP8 E4M3 scale, so `Sinkhorn_JVP_Id` differs from `D_star` only through sensitivity-weighted `R^*` (`+0.07 dB` mean, `3/5` vs `D_star`, despite `-74.22%` `Phi_2`). By contrast, in `gauge_free_bilinear` (`C5`), `L^{-1}` folds onto `W_down`'s **columns** (which NEVER cancel!), yielding `+1.72..+5.58 dB` on **`15/15` cells**!
3. **Why `C4` Stochastic Rademacher-128 Spearman Was `0.8522 < 0.90`:**
   - Even for the variance-optimal unbiased `U`-statistic over all `K(K-1) = 16,256` ordered pairs, the bulk-channel standard deviation obeys `Std(h_U[bulk]) = sqrt(2) (sum_j h_j) / (K sqrt(N))`. When `4` dipole channels carry `~65x` sensitivity (`~68%` of total energy), `Std(h_U[bulk])` perturbs low-energy bulk rankings (`spearman = 0.8522`) even while recovering dominant channels accurately (`pearson = 0.9998`). Exact block-Hadamard `TangentOnly` eliminates this floor completely (`max_rel_err = 1.17e-14`, `0` backward cache).

---

## 5. R5 Controls (`18/18`), Mutation (`87/87` `100.0%`), & Audit Hygiene

- **`18/18` R5 Adversarial Negative Controls:** All preregistered controls (`R5-01..R5-18`) hit exact refusal codes/signals (`verification/AUDIT_LOG.md` Section 4). Notably, silently folding `gate_proj` `L^{-1}` across SiLU (`R5-04`) creates `rel_mse = 0.0325` *before quantization*; inverting the pre-SiLU epilogue (`R5-02`) blows up `rel_mse` by `94,132x` (`613.46`); permuting `h_out` (`R5-01`) degrades quantized MSE by `+66.6%`.
- **Mutation Testing:** `aletheia mutate --max-mutants 0` achieved **`58/58` (`100.0%`)** on `src/exact_q_sinkhorn_jvp.py` and **`29/29` (`100.0%`)** on `src/sinkhorn_jvp_scale.py` (`87/87`, `0` survived, `null_mutant: passed`, `truncated: False`).
- **`3x -I` Parity:** Bit-identical across `-I -B`, `-I -O -B`, and `-I -B -W error` on all 3 scripts, `0` bare `assert`s, `0` `__pycache__`.

---

## 6. Drop-In `Foundation-0/wc-opti` Round 06 Integration Hook (H200 / B300)

Copy `src/sinkhorn_jvp_scale.py` (CPU calibration path or trivial PyTorch/CuPy tensor port of the 12-line Power-Sinkhorn loop) into `wc-opti` Round 06:

1. **PROMOTE IMMEDIATELY — `gauge_free_bilinear` on `(up_proj, down_proj)` & `(v_proj, o_proj)` (`0` extra runtime ops):**
   ```python
   # Calibrate h_up via 1-pass forward TangentOnly JVP (0 backward cache):
   sens = tangent_only_row_sensitivity(swiglu_up_jvp_forward, params, x_cal, H_probes)
   sc = compute_two_sided_sinkhorn_scales(W_up, sigma_in, sens["h_out"], mode="gauge_free_bilinear", iters=20)
   # Fold L^{-1} into W_down offline (EXACT algebra, 0 runtime ops!):
   W_up_to_quant = sc["W_scaled"]               # quantize & apply R_inv on input
   W_down_to_quant = W_down * sc["L_inv"][None, :]
   ```
   Expected Round 06 impact: **`+1.7` to `+5.6 dB` SQNR** on quantized SwiGLU/Attention bilinear pairs with **zero extra kernel ops**.
2. **PROMOTE — `Sinkhorn_JVP_U64` on non-spiky (`p << 36/37`) layers across `NVFP4_g16` / `NVFP4_g64` / `INT4_g64`:** `+0.94..+1.40 dB` over `D^* + U_64` (`15/15` cells).
3. **HOLD / POLICY — `gate_proj` on spiky massive-sink layers (`Qwen3-14B L2_gate_proj`, `p > 36/37`):**
   - **Never** fold `L^{-1}` across SiLU (algebraic obstruction proved in Lean `monotone_gate_homogeneity_obstruction` and verified in `R5-04`).
   - Under `NVFP4_g16`, prefer calibration-frozen `D^* + Id` (skipping `U_64` and avoiding the `m`-op pre-SiLU epilogue — directly aligning with `wc-opti` Round 05's live H200 `43.62 dB` result on `L2_gate_proj`); activate `epilogue_dequant` two-sided Power-Sinkhorn on `gate_proj` when quantizing in `INT4_g64` / `NVFP4_g64` or when FP8 E4M3 subnormal underflow occurs.
