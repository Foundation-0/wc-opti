# Study Report: `EXP-SIGMA-QUARTER-OPTIMALITY`

**Exact Pure-`Init` Lean 4.36.0 & Exact-$\mathbb{Q}$ Theory of the `Sigma^{1/4}` Minimax Quantization Law & Block-Commensurability Duality**

- **Study ID:** `EXP-SIGMA-QUARTER-OPTIMALITY`
- **Directory:** `studies/sigma_quarter_commensurability/`
- **Date (UTC):** `2026-12-03`
- **Law-4 Novelty Classification:** **`N1`** (clean-room Pure-`Init` Lean 4.36.0 formalization of `157` theorems with zero external packages + exact-$\mathbb{Q}$ verifier + 5-seed deterministic simulation unifying `Foundation-0/wc-opti` Round 04 `@f2e79f536443` live `1x H200` phenomena and generating falsifiable Round 05 predictions; classical foundations from Cauchy-Schwarz/Lagrange sum-of-squares, Chebyshev's sum inequality, Sloane Class-III `Had.16.3`, and activation-weight diagonal balancing).
- **Preregistration Lock:** `PREREGISTRATION.md` (`sha256: 1a4720d19cdb4cdc1d6af86c4fa87a1380f7ad2ff08b61fb4d9b3740cebfa5d3`), git plan commit `a2b225cd0272253b1ed53a0d7fc3c87b153ec5aa` (strictly preceding all Lean proofs, Python scripts, and `verification/AUDIT_LOG.md`).
- **Execution Hygiene:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0` GPU launches), single-thread BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `PYTHONHASHSEED=0`), bounded RAM (`max_rss_kb <= 83,212 KB`), `0` bare `assert`s, strict `type(x) is int`, strict JSON.

---

## 1. Executive Summary & Kill-Gate Verdict

| Kill Gate | Requirement | Verdict | Receipt |
|---|---|---|---|
| **`KG-A`** | Pure-`Init` Lean 4.36.0 Part A (`31` thms + `68` core) + exact-$\mathbb{Q}$ | **PASS** | `lake build -R`, `lean -DwarningAsError`, `leanchecker --fresh VerifyAxioms` `RC=0`; `0` `Classical.choice`/`sorryAx`/`ofReduceBool`; exact Lagrange, Chebyshev, `121/202` (`-40.099%`), and `alpha^*=1/4` uniqueness/symmetry/unimodality |
| **`KG-B-EXACT`** | Pure-`Init` Lean 4.36.0 Part B (`58` thms) + exact-$\mathbb{Q}$ | **PASS** | `H_4 ⊗ Had.16.3` orthogonality, Kronecker factorization, `2x` Walsh cross-coherence (`<= 8` / `<= 32`), all `64` single spikes (`1/8` peak/RMS), parametric `xParam(M, b)` simultaneous `g=16` dilution vs `g=64` compression, and inter-block `B_16` scale-cancellation (`32/57`) |
| **`KG-B-SIM`** | 5-seed deterministic simulation (`[1001..1005]`, `N=2048`) across 4 locked regimes | **PASS** | `5/5` seeds on every preregistered clause: `S14+Had.16.3` wins `INT4_g16` (`regime_intra_heavy`) & `NVFP4_g16` (`regime_intra_subgauss`); `S14+Id` wins `NVFP4_g16` (`regime_intra_heavy`, reproducing `Qwen3-14B` Round 04); `S14+U_64` wins `NVFP4_g64`/`INT4_g64` (`regime_intra_heavy`) AND all 4 quantizers (`regime_inter_het`, `-46.1%` vs `B_16` `+0.9%`); strict 4-way chain `D^*+U_64 < S14+U_64 < Id < S12+U_64` on `regime_corr_overshoot` |
| **`KG-R5`** | `18/18` domain-valid R5 negative controls + `100.0%` `aletheia mutate` | **PASS** | `18/18` exact refusal codes (`R5-01..R5-18`); `aletheia mutate`: **`87/87` (`100.0%`) killed, `0` survived, `null_mutant: passed`, `truncated: False`** |
| **`KG-HYGIENE`** | `3x -I -B` bit-identical parity + `aletheia audit-check` (`0` findings) | **PASS** | `results.json` `sha256: db4c3c861de35e809c5a6241bb1d3feba21a04190ebea0e7c8ae0516fead2650` identical across `-I -B`, `-I -O -B`, `-I -B -W error`; `test_sigma_quarter.py` `sha256: 9191f1823ffde5e3e327172988ed217f914638460fbcf88a259ff9cbdcea91ff` identical; `audit-check` `0` findings |

---

## 2. Pure-`Init` Lean 4.36.0 Verification Receipt (`157` Public Theorems)

- **Toolchain:** `leanprover/lean4:v4.36.0` (`lakefile.toml` with `0` external dependencies; `lake-manifest.json` `"packages": []`).
- **Build & Independent Kernel Check:**
  - `lake build -R`: `RC=0` (`7/7` jobs, `0` errors, `0` warnings).
  - `lean -DwarningAsError=true Spec.lean`: `RC=0`.
  - `lean -DwarningAsError=true VerifyAxioms.lean`: `RC=0`.
  - `leanchecker --fresh VerifyAxioms`: `RC=0`.
  - `aletheia audit-check --lean-audit --allow-project-import Spec`: `lean_files_checked: 2`, `lean_findings_count: 0`, `lean_notices_count: 0`.
- **Exhaustive `#print axioms` Census (`VerifyAxioms.lean`, `157/157` public theorems):**
  - `[]` (axiom-free): `7` theorems
  - `[propext]`: `17` theorems
  - `[propext, Quot.sound]`: `133` theorems
  - Forbidden axioms (`Classical.choice`, `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`): **`0`**

### Theorem Inventory by Section (`Spec.lean`)

| Section | Count | Key Headline Theorems |
|---|---:|---|
| Core `Int` / `QRat` / `PQ` Foundations | `68` | `sq_nonneg`, `intPow_lt_of_lt_pos`, `qEq_trans`, `qMul_add`, `sumQ_eq_zero_iff_of_nonneg`, `sumPairs_pos_of_nonneg_exists_pos` |
| **Part A.1** Universal `Sigma^{1/4} |W|^{-1/2}` Minimax Law | `11` | `phi_sub_minBound_eq_lagrangeResid`, `phi_ge_minBound`, `phi_eq_minBound_iff`, `phi_attained_at_sigma_quarter_weight_aware`, `phi_attained_at_sigma_quarter_isotropic`, `phi_gt_minBound_of_nonprop` |
| **Part A.2** `Sigma^{1/2}` Overshoot, 2-Scale & Chebyshev | `15` | `phi_iso_sigma_half_eq_identity`, `phi_iso_sigma_quarter_lt_identity_of_nonconst`, `twoScale_kappa100_exact_ratio` (`121/202`), `qChebyshev_identity`, `phi_sigma_half_sub_identity_chebyshev`, `phi_sigma_half_gt_identity_of_comonotone`, `witness_corr_strict_overshoot_chain` (`441 < 451 < 505 < 802`) |
| **Part A.3** Optimal Exponent `alpha^* = 1/4` | `5` | `phiPow_reflection_symmetry`, `phiPow_half_eq_zero`, `phiPow_unique_quarter_iff`, `phiPow_strict_unimodal`, `phiPow_strict_gt_identity_outside` |
| **Part B.1** `H_4 ⊗ Had.16.3` Structure & `2x` Walsh Coherence | `24` | `H4_orthog_right/left`, `Had163_orthog_right/left`, `Had163_not_symm`, `Had163_not_involutive`, `U64_orthog_right/left`, `B16_orthog_right/left`, `U64_kronecker_factorization`, `Had163_walsh_coherence_half`, `U64_walsh_coherence_half` |
| **Part B.2** Single-Spike Leakage & `g=64` Compression | `22` | `S16_le_S64`, `B16_spike_zero_leakage`, `spike_S16_tie`, `spike_S64_U64_eq`, `spike_S64_B16_eq`, `spike_S64_I64_eq`, `spike_S64_strict_compression`, `H4mix_postB16_spike_leakage` |
| **Part B.3** Parametric Simultaneous `xParam(M, b)` Separation | `9` | `B16_xParam_eval`, `U64_xParam_eval`, `xParam_S16_strict_dilution`, `xParam_S64_strict_compression`, `xParam_simultaneous_commensurability_separation` |
| **Part B.4** Inter-Block `B_16` Scale-Cancellation Obstruction | `3` | `phiBlock16_scale_cancellation`, `phiBlock64_sigma_quarter_lt_decoupled`, `witness_blkhet_scale_cancellation` (`65536 < 116736`, ratio `32/57`) |
| **Total** | **`157`** | **100% Pure-`Init` verified (`RC=0`)** |

---

## 3. Part A Exact-$\mathbb{Q}$ Results (`Sigma^{1/4}` Optimality & `Sigma^{1/2}` Overshoot)

### 3.1 Exact 2-Scale Isotropic Battery (`s = [1, r]`, `kappa = r^2`, `w = [1, 1]`)

| `r = sqrt(kappa)` | `kappa` | `Phi(I) = Phi(Sigma^{1/2})` | `Phi(Sigma^{1/4})` | Exact Ratio `(1+r)^2 / (2(1+r^2))` | Exact Reduction | Reduction (%) |
|---:|---:|---:|---:|---:|---:|---:|
| `2` | `4` | `10` | `9` | `9/10` | `1/10` | `-10.000%` |
| `4` | `16` | `34` | `25` | `25/34` | `9/34` | `-26.471%` |
| **`10`** | **`100`** | **`202`** | **`121`** | **`121/202`** | **`81/202`** | **`-40.099%`** |
| `100` | `10000` | `20002` | `10201` | `10201/20002` | `9801/20002` | `-49.000%` |

> **Law-4 Exact Correction Disclosure:** For `kappa = 100` (`r = 10`), the exact rational ratio is `121/202` (MSE reduction `81/202 = -40.099010%`), not the approximate `121/200 = -39.5%`. Control `R5-09` explicitly rejects `121/200` with `SIGMA_TWO_SCALE_RATIO_MISMATCH`. Live `Foundation-0/wc-opti` Round 04 `Gemma-4-31B-it` observed `-36.2% / -35.6%`, within ~4 pp of the `kappa = 100` exact minimax curve.

### 3.2 Correlated-Weight Chebyshev Overshoot & `alpha^* = 1/4` Symmetry/Unimodality

- **Correlated 2-Channel Witness (`w = [1, 2], s = [1, 10]`):**
  - `Phi(D^*) = 441 < Phi(Sigma^{1/4}) = 451 < Phi(I) = 505 < Phi(Sigma^{1/2}) = 802` (exact Chebyshev gap `Phi(Sigma^{1/2}) - Phi(I) = (1 - 4)(1 - 100) = +297`, i.e., `+58.8%` degradation relative to unscaled `Identity`).
- **4-Channel Weight-Aware Attainment (`w = [1, 3/2, 2, 5/2], s = [1, 2, 5, 10], u = [1, 4/3, 5/2, 4]`):**
  - `E_W = 39`, `E_X = 39`, `Phi = 1521 = (sum w_i s_i)^2`, `lagrange_resid = 0`.
- **Power-Family Exact Reflection Symmetry & Strict Unimodality (`t = [1, 2, 3, 5]`, `q = 8`, `sigma_i = t_i^{16}`):**
  - `Phi(1/4) = 157,960,938,249` (unique global minimum).
  - `Phi(1/8) = Phi(3/8) = 176,900,865,849` (exact symmetry at `delta = 1/8`).
  - `Phi(0) = Phi(1/2) = 610,524,011,532` (exact symmetry at `delta = 1/4`; `Sigma^{1/2}` gives zero gain over `Identity`).
  - `Phi(-1/4) = Phi(3/4) = 13,088,538,088,484,043,489,555,617,281 / 218,700,000,000` (exact symmetry at `delta = 1/2`, strictly worse than `Identity`).
  - Strict unimodality away from `1/4`: `Phi(2/8) < Phi(3/8) < Phi(4/8) < Phi(6/8)`.

---

## 4. Part B Exact-$\mathbb{Q}$ & 5-Seed Deterministic Simulation Results

### 4.1 Exact-$\mathbb{Q}$ Block-Commensurability & Scale-Cancellation Battery

- **Exact Orthogonality & Kronecker Factorization:** `H4 H4^T = 4 I_4`, `Had163 Had163^T = 16 I_16`, `B16_8 B16_8^T = 64 I_64`, `U64_8 U64_8^T = 64 I_64`, and `(H_4 ⊗ I_16) · B16_8 = 2 U64_8`.
- **Non-Symmetry & Non-Involutivity of `Had.16.3`:** `Had163[9, 1] = 1 != -1 = Had163[1, 9]`, and `(Had163^2)[1, 1] = 8 != 16` (so inverse rotation MUST use `U_64^T`, enforced by `R5-15`).
- **`2x` Tighter Walsh Cross-Coherence:** `max_{r >= 9, c} |matMul Had163 H16^T r c| = 8` (exact bound; Sylvester `H_16` peaks at `16`, rejected by `R5-12`).
- **All 64 Single Spikes (`M = 8`):** `S16(B16_8 e_k) = S16(U64_8 e_k) = 256` (exact tie under `g=16`), while under `g=64`: `S64(U64_8 e_k) = 256 < S64(B16_8 e_k) = 1024 < S64(I64_8 e_k) = 16384` (`4x` tighter than `B_16`, `64x` tighter than `I_64`).
- **Parametric `xParam(M, b)` Simultaneous Separation (`S16(B16) < S16(U64)` AND `S64(U64) < S64(B16)`):**

| `(M, b)` | `S16(B16_8)` | `S16(U64_8)` | `g=16` Dilution Gap (`U64 - B16`) | `S64(B16_8)` | `S64(U64_8)` | `g=64` Compression Gap (`B16 - U64`) |
|---:|---:|---:|---:|---:|---:|---:|
| `(8, 1)` | `28,672` | `65,536` | `+36,864` | `102,400` | `65,536` | `+36,864` |
| `(16, 1)` | `86,016` | `147,456` | `+61,440` | `331,776` | `147,456` | `+184,320` |
| `(32, 1)` | `299,008` | `409,600` | `+110,592` | `1,183,744` | `409,600` | `+774,144` |
| `(64, 3)` | `1,282,048` | `1,982,464` | `+700,416` | `5,017,600` | `1,982,464` | `+3,035,136` |

- **Inter-Block Scale-Cancellation Witness (`sb = [10, 3, 2, 1]`):**
  - `PhiBlock16(sb, sb) = PhiBlock16(sb, 1) = 29,184` (exact zero gain from `Sigma^{1/4}` inside decoupled `B_16`!).
  - Normalized decoupled `4 * PhiBlock16 = 116,736` vs coupled `PhiBlock64(sb, sb) = 65,536` (exact ratio **`32/57 = 0.5614`**, i.e., `-43.86%` exact MSE reduction!).

### 4.2 5-Seed Deterministic Quantization Simulation (`seeds = [1001..1005]`, `N = 2048 x 64`)

Mean held-out relative weighted output MSE `sum (W - W_hat)^2 sigma / sum W^2 sigma` (5-seed winner count in parentheses):

| Regime | Quantizer | `Id` | `S14_Id` | `S14_Had163` (`B_16`) | `S14_U64` (`U_64`) | `S12_U64` (`Sigma^{1/2}`) | `Dopt_U64` (`D^*`) | Winner (`5/5`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`regime_intra_heavy`** (`t_3`, intra `Sigma`) | `NVFP4_g16` | `0.00829` | **`0.00390`** (`-53.0%`) | `0.00444` (`-46.5%`) | `0.00421` (`-49.2%`) | `0.01079` (`+30.2%`) | — | **`S14_Id` (`5/5`)** |
| | `INT4_g16` | `0.01344` | `0.00554` (`-58.8%`) | **`0.00236`** (`-82.5%`) | `0.00261` (`-80.5%`) | `0.00426` (`-68.3%`) | — | **`S14_Had163` (`5/5`)** |
| | `NVFP4_g64` | `0.01690` | `0.00938` (`-44.5%`) | `0.00527` (`-68.8%`) | **`0.00501`** (`-70.4%`) | `0.01192` (`-29.5%`) | — | **`S14_U64` (`5/5`)** |
| | `INT4_g64` | `0.03485` | `0.01655` (`-52.5%`) | `0.00480` (`-86.2%`) | **`0.00414`** (`-88.1%`) | `0.00734` (`-78.9%`) | — | **`S14_U64` (`5/5`)** |
| **`regime_intra_subgauss`** (`U[-1,1]`, `[4,1..]`) | `NVFP4_g16` | `0.01008` | `0.00908` (`-9.9%`) | **`0.00832`** (`-17.5%`) | `0.00843` (`-16.4%`) | `0.00891` (`-11.6%`) | — | **`S14_Had163` (`5/5`)** |
| | `INT4_g16` | **`0.00426`** | `0.00443` (`+4.0%`) | `0.00712` (`+67.2%`) | `0.00690` (`+61.8%`) | `0.00712` (`+67.1%`) | — | `Id` (`5/5`) |
| **`regime_inter_het`** (`N(0,1)`, `[100,10,2,1]`) | `NVFP4_g16` | `0.00884` | `0.00884` (`+0.0%`) | `0.00892` (`+0.9%`) | **`0.00476`** (`-46.1%`) | `0.00885` (`+0.1%`) | — | **`S14_U64` (`5/5`)** |
| | `INT4_g16` | `0.00724` | `0.00724` (`+0.0%`) | `0.00724` (`-0.0%`) | **`0.00390`** (`-46.2%`) | `0.00727` (`+0.4%`) | — | **`S14_U64` (`5/5`)** |
| | `NVFP4_g64` | `0.01115` | `0.00978` (`-12.3%`) | `0.00986` (`-11.6%`) | **`0.00603`** (`-45.9%`) | `0.01146` (`+2.8%`) | — | **`S14_U64` (`5/5`)** |
| | `INT4_g64` | `0.01157` | `0.01027` (`-11.2%`) | `0.01031` (`-10.9%`) | **`0.00600`** (`-48.2%`) | `0.00985` (`-14.9%`) | — | **`S14_U64` (`5/5`)** |
| **`regime_corr_overshoot`** (`w = sigma^{0.15}`) | `NVFP4_g16` | `0.00868` | `0.00856` (`-1.3%`) | `0.00848` (`-2.2%`) | `0.00546` (`-37.1%`) | `0.00891` (`+2.7%`) | **`0.00531`** (`-38.8%`) | **`Dopt_U64` (`5/5`)** |
| | `INT4_g16` | `0.00700` | `0.00723` (`+3.2%`) | `0.00692` (`-1.2%`) | `0.00444` (`-36.6%`) | `0.00713` (`+1.8%`) | **`0.00432`** (`-38.3%`) | **`Dopt_U64` (`5/5`)** |
| | `NVFP4_g64` | `0.00999` | `0.01026` (`+2.7%`) | `0.01002` (`+0.3%`) | `0.00690` (`-30.9%`) | `0.01134` (`+13.5%`) | **`0.00670`** (`-32.9%`) | **`Dopt_U64` (`5/5`)** |
| | `INT4_g64` | `0.00917` | `0.01218` (`+32.9%`) | `0.01159` (`+26.5%`) | `0.00679` (`-25.9%`) | `0.01025` (`+11.8%`) | **`0.00674`** (`-26.5%`) | **`Dopt_U64` (`5/5`)** |

---

## 5. Law-4 Honest Scientific Disclosures & Falsifiable Predictions for `wc-opti` Round 05

### Honest Refinements & Boundary Conditions
1. **No Naive Universal `Had.16.3` Dominance on `NVFP4_g16`:** Unlike uniform `INT4_g16` (where block-commensurable `Sigma^{1/4} + Had.16.3` strictly beats `Sigma^{1/4} + U_64` on `5/5` seeds in `regime_intra_heavy`), **`NVFP4_g16` exhibits a clean 3-regime phase transition**:
   - **Inter-block heterogeneous `Sigma` (`Gemma-4-31B` analog):** `B_16` suffers exact per-block scale cancellation (`PhiBlock16` invariance, Theorem B.9–B.11; simulated `+0.9%` vs `Id`), so cross-block `U_64 + Sigma^{1/4}` strictly dominates (`-46.1%`, `5/5`) even at `g=16` by reallocating bits from low-`sigma` to high-`sigma` 16-blocks.
   - **Heavy-tailed weights + intra-block `Sigma` (`Qwen3-14B` analog):** Unrotated `Sigma^{1/4} + Id` wins `NVFP4_g16` (`0.00390 < 0.00421 < 0.00444`, `5/5`) because FP4 E2M1's logarithmic grid pins each 16-block maximum to `±6.0` with zero error, matching Round 04's live `Qwen3-14B NVFP4_g16` result (`0.05840` unrotated vs `0.05860` rotated).
   - **Sub-Gaussian weights + moderate intra-block `Sigma` (`Uniform[-1,1]`):** `Sigma^{1/4} + Had.16.3` strictly wins `NVFP4_g16` (`0.00832 < 0.00843 < 0.00908`, `5/5`), whereas uniform `INT4` prefers unrotated `Uniform[-1,1]` because rotating a bounded box increases its peak-to-RMS ratio toward Gaussian.
2. **Finite-Sample Extreme-Tail Sensitivity of `Student-t(df=3)`:** Because `Student-t(df=3)` has infinite fourth moment (`E[W^4] = infinity`), an alternative pure-Python MT19937 stream occasionally draws a single entry contributing `~50%` of total weighted energy (`|W| = 187`), causing `1-2/5` seed variance between `U_64` and `B_16` on `NVFP4_g64` while `INT4_g64` remains `5/5` (`S14_U64` wins) and mean MSE favors `S14_U64`.

### Falsifiable Predictions Ready for `Foundation-0/wc-opti` Round 05
1. **Weight-Aware `D^* = Sigma^{1/4} |W|^{-1/2} ⊗ U_64` Beats Isotropic `Sigma^{1/4} ⊗ U_64`:** On layers where channel weight RMS `|W_i|` correlates positively with activation scale `sigma_i`, weight-aware `D^*` (Theorem A.1) will strictly beat isotropic `Sigma^{1/4}` (which itself beats `Identity`, while `Sigma^{1/2}` strictly degrades below `Identity` by Theorem A.2 Chebyshev obstruction).
2. **`INT4_g16` vs `NVFP4_g16` Architectural Split:**
   - Under **`INT4_g16`**, block-commensurable **`Sigma^{1/4} + Had.16.3`** will beat `Sigma^{1/4} + U_64` on intra-block-dominated layers (`Qwen3-14B`), while `Sigma^{1/4} + U_64` will win on inter-block-heterogeneous layers (`Gemma-4-31B`, via Theorem B.10).
   - Under **`NVFP4_g16`**, **`Sigma^{1/4} + Had.16.3` will NOT beat `Sigma^{1/4} + U_64` on inter-block-heterogeneous layers (`Gemma-4-31B`)** — instead `U_64` beats `Had.16.3` by `> 20-40%` due to exact `B_16` scale cancellation! Conversely, on heavy-tailed intra-block layers (`Qwen3-14B`), `Sigma^{1/4} + Id` remains competitive or `#1` on `NVFP4_g16`.
   - Under **`NVFP4_g64` and `INT4_g64`**, **`D^* + U_64` / `Sigma^{1/4} + U_64`** strictly wins across all heterogeneous spectra.

---

## 6. R5 Negative Controls (`18/18`), Mutation Testing (`100.0%`), & Determinism Receipts

- **All 18 Preregistered Domain-Valid R5 Controls (`R5-01`..`R5-18`):** `18/18 PASS` inside `verify_sigma_quarter.py` and `test_sigma_quarter.py` (exact refusal codes verified: `SIGMA_NONPOSITIVE_WEIGHT`, `SIGMA_NONPOSITIVE_SCALE`, `SIGMA_NONPOSITIVE_PRECOND`, `SIGMA_EMPTY_CHANNELS`, `SIGMA_SUBOPTIMAL_PRECOND`, `SIGMA_HALF_OVERSHOOT_VIOLATION`, `SIGMA_EXPONENT_NOT_QUARTER`, `SIGMA_SYMMETRY_MISMATCH`, `SIGMA_TWO_SCALE_RATIO_MISMATCH`, `BLOCK_ORTHOGONALITY_FAILURE`, `BLOCK_FACTORIZATION_MISMATCH`, `BLOCK_WALSH_COHERENCE_EXCEEDED`, `BLOCK_G64_THRESHOLD_VIOLATED`, `BLOCK_G16_NO_STRICT_DILUTION`, `SIM_WRONG_INVERSE_ROTATION`, `BLOCK_SCALE_CANCELLATION_MISMATCH`, `STRICT_TYPE_BOOL_REJECTED`, `STRICT_JSON_NONFINITE_OR_DUPKEY`).
- **Mutation Gate (`aletheia mutate verify_sigma_quarter.py`):**
  - `status=PASS`, `null_mutant=passed`, `truncated=False`, **`87/87` (`100.0%`) killed, `0` survived**.
- **`3x -I -B` Bit-Identical Parity (`-I -B`, `-I -O -B`, `-I -B -W error`):**
  - `verify_sigma_quarter.py` stdout & `results.json`: `sha256: db4c3c861de35e809c5a6241bb1d3feba21a04190ebea0e7c8ae0516fead2650` (`3/3` identical, `r4=1/1`, wall/RSS emitted strictly to `stderr`).
  - `test_sigma_quarter.py` stdout: `sha256: 9191f1823ffde5e3e327172988ed217f914638460fbcf88a259ff9cbdcea91ff` (`3/3` identical, `r4=1/1`).
