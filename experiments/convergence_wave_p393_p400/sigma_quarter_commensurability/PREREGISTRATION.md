# Preregistration: `EXP-SIGMA-QUARTER-OPTIMALITY`

- **Study ID:** `EXP-SIGMA-QUARTER-OPTIMALITY`
- **Target Directory:** `studies/sigma_quarter_commensurability/`
- **Date (UTC):** `2026-12-03`
- **Law-4 Novelty Classification:** **`N1`** (clean-room Pure-`Init` Lean 4.36.0 formalization + exact-$\mathbb{Q}$ verifier + 5-seed deterministic block-commensurability simulation explaining `Foundation-0/wc-opti` Round 04 `@f2e79f536443` empirical phenomena and generating falsifiable Round 05 predictions; classical mathematical foundations from Cauchy-Schwarz/Lagrange sum-of-squares, Chebyshev's sum inequality, Sloane Class-III Hadamard matrix `Had.16.3`, and activation-aware quantization scaling).
- **Empirical Anchor (`Foundation-0/wc-opti` Round 04 `@f2e79f536443`, `1x H200`):**
  - **Arm C (`Sigma^{1/4}` vs `Sigma^{1/2}`):** `Sigma^{1/4} ⊗ U_64` (`w_white_zca64_opt_u64`) cut held-out layer-output L2 error by **`-36.2% / -35.6%`** on `Gemma-4-31B-it` (`0.03290 / 0.03722`, unanimous `#1`) and **`-9.8% / -9.3%`** on `Qwen3-14B` (`0.05860 / 0.06531`; diagonal `w_white_diag_half_u64` `#1` at `0.05790 / 0.06459`, `-10.9% / -10.3%`), whereas full whitening `Sigma^{1/2}` strictly degraded MSE on both models. `G6` honestly falsified on 1/16 sub-clauses (`Qwen3-14B NVFP4_g16`: `0.05860` rotated vs `0.05840` unrotated `Sigma^{1/4}`, `+0.00020`).
  - **Arm A (`U_64` Block-Commensurability):** `U_64 = (1/2) H_4 ⊗ ((1/4) Had.16.3)` beat `Identity` (`+0.434..+0.892 dB`), `Had.16.3`, and `GSR-64` on `3/3` models (`Qwen3-14B`, `Gemma-4-26B-A4B-it`, `Gemma-4-31B-it`) under `INT4_g64` and `NVFP4_g64`, while diluting on `NVFP4_g16` (`-0.047..-0.093 dB` for all rotations).
- **Execution Environment:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0` GPU launches), single-thread BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `PYTHONHASHSEED=0`), bounded RAM (`nice -n 10`).

---

## 1. Falsifiable Hypotheses

### Part A — Exact Pure-`Init` Lean 4.36.0 `Sigma^{1/4}` Minimax Optimality & `Sigma^{1/2}` Overshoot Obstruction

For `n` channels with positive weight RMS `w_i > 0`, activation covariance eigenvalues `sigma_i = s_i^2 > 0` (`s_i = sqrt(sigma_i) > 0`), and diagonal pre-conditioning `D = diag(d_i)` with squared entries `u_i = d_i^2 > 0` (`QRat` positive rationals, zero reals or `sqrt(u_i)` required), define:
- Weight energy `E_W(u) = sum_i w_i^2 * u_i`
- Inverse-scaled activation energy `E_X(u) = sum_i s_i^2 / u_i`
- Orthogonalized quantization MSE product objective `Phi(u) = E_W(u) * E_X(u)`.

- **H-A1 (Universal Global Minimax Optimum at `D^* ∝ Sigma^{1/4} |W|^{-1/2}`):**
  - Exact rational Lagrange identity: `Phi(u) - (sum_i w_i * s_i)^2 = sum_{i < j} (w_i * s_j * u_i - w_j * s_i * u_j)^2 / (u_i * u_j) >= 0`.
  - Universal lower bound: `(sum_i w_i * s_i)^2 <= Phi(u)` for ALL positive rational `w, s, u`.
  - Exact equality characterization: `Phi(u) = (sum_i w_i * s_i)^2` if and only if `w_i * u_i / s_i` is constant across all channels (`u_i = c * sqrt(sigma_i) / |w_i|`, i.e., `D^* ∝ Sigma^{1/4} |W|^{-1/2}`, reducing to `D^* ∝ Sigma^{1/4}` for isotropic weights `w_i = const`).
  - Explicit attainment at `u_i = c * s_i / w_i` for any `c > 0`, and strict inequality `(sum_i w_i * s_i)^2 < Phi(u)` whenever any two channels violate proportionality.

- **H-A2 (Exact `Sigma^{1/2}` Overshoot Degradation Theorem):**
  - **Isotropic weights (`w_i = 1`):**
    - `Phi(I) = n * sum_i s_i^2` (`alpha = 0`, `u_i = 1`).
    - `Phi(Sigma^{1/2}) = (sum_i s_i^2) * n = Phi(I)` identically (`alpha = 1/2`, `u_i = s_i^2` yields ZERO gain).
    - `Phi(Sigma^{1/4}) = (sum_i s_i)^2` (`alpha = 1/4`, `u_i = s_i`), with exact gap `Phi(I) - Phi(Sigma^{1/4}) = sum_{i < j} (s_i - s_j)^2 >= 0`, strictly positive for every non-constant spectrum `s`.
    - Exact 2-scale specialization (`s_0 = 1, s_1 = r > 1`, `kappa = r^2`): `Phi(Sigma^{1/4}) / Phi(I) = (1 + r)^2 / (2 * (1 + r^2))`, with exact reduction `(r - 1)^2 / (2 * (1 + r^2))`. At `kappa = 100` (`r = 10`), the exact rational ratio is `121 / 202` and the exact MSE reduction is `81 / 202` (`-40.099%`), matching Round 04's live `Gemma-4-31B` `-36.2% / -35.6%` drop within ~4 pp.
  - **Positively correlated weights (`w_i^2` comonotone with `sigma_i`):**
    - Exact Chebyshev identity: `Phi(Sigma^{1/2}) - Phi(I) = sum_{i < j} (w_i^2 - w_j^2) * (sigma_i - sigma_j)`.
    - Whenever `w_i^2` and `sigma_i` are comonotone with at least one strict pair, `Phi(Sigma^{1/2}) > Phi(I)` STRICTLY (full whitening strictly degrades MSE relative to Identity!).
    - Simultaneously, `Phi(Sigma^{1/2}) - Phi(Sigma^{1/4}) = sum_{i < j} (w_i^2 * s_i - w_j^2 * s_j) * (s_i - s_j) > 0` strictly.
    - Explicit witness (`w = [1, 2], s = [1, 10]`): strict 4-way chain `Phi(D^*) = 441 < Phi(Sigma^{1/4}) = 451 < Phi(I) = 505 < Phi(Sigma^{1/2}) = 802`.

- **H-A3 (Exact Optimal Exponent `alpha^* = 1/4` Uniqueness, Symmetry & Strict Unimodality):**
  - For isotropic weights `w_i = 1`, rational exponent `alpha = p / q` (`p : Int`, `q : Nat`, `q > 0`), and channel scales `sigma_i = t_i^{2q}` (`t_i > 0`, so `s_i = t_i^q` and `u_i(p, q) = d_i^2 = sigma_i^{2p/q} = t_i^{4p}`):
    1. **Exact Reflection Symmetry:** `Phi(1/4 + delta) = Phi(1/4 - delta)` identically for ALL rational `delta` (immediately recovering `Phi(1/2) = Phi(0)` at `delta = 1/4`).
    2. **Strict Global Uniqueness of `alpha^* = 1/4`:** Whenever `∃ i j, t_i ≠ t_j`, `Phi(p / q) = (sum_i t_i^q)^2` if and only if `4 * p = q` (`alpha = 1/4`).
    3. **Strict Unimodality Away from `1/4`:** For all rational `0 <= delta_1 < delta_2`, `Phi(1/4 + delta_1) < Phi(1/4 + delta_2)` strictly (hence `Phi(alpha) > Phi(I)` strictly for every `alpha > 1/2` or `alpha < 0`).

### Part B — Exact Block-Commensurability & Cross-Block Precision-Reallocation Duality (`g=16` vs `g=64`)

Let `H4` (`4x4` Sylvester), `H16` (`16x16` Sylvester), `Had163` (`16x16` Sloane Class-III `Had.16.3`), orthonormal block-16 operator `B_16 = I_4 ⊗ ((1/4) Had163)`, and orthonormal block-64 operator `U_64 = ((1/2) H_4) ⊗ ((1/4) Had163) = ((1/2) H_4 ⊗ I_16) ∘ B_16`. Cleared by factor `8` in `Int`: `I64_8 = 8 I_64`, `B16_8 = 2 (I_4 ⊗ Had163)`, `U64_8 = H_4 ⊗ Had163`. Define uniform block-scale overheads on a 64-vector `y`:
- `S_{16}(y) = sum_{b=0}^3 (max_{j=0..15} |y^{(b)}_j|)^2`
- `S_{64}(y) = 4 * (max_{j=0..63} |y_j|)^2` (same per-16-block normalization).

- **H-B1 (Exact Orthogonality, Kronecker Factorization, Single-Spike Leakage & `2x` Walsh Coherence):**
  - `Had163 · Had163^T = 16 I_16`, `U64_8 · U64_8^T = 64 I_64`, `B16_8 · B16_8^T = 64 I_64`, and exact Kronecker factorization `2 * U64_8 = (H_4 ⊗ I_16) · B16_8`.
  - Exact `2x` Walsh cross-coherence separation: for every non-RM(1,4) row `r >= 9` of `Had163`, `|matMul Had163 H16^T r c| <= 8` (half of `H16`'s peak `16`), lifting to `|matMul U64_8 H64^T r c| <= 32` (half of `H64`'s peak `64`) for every `r` with `r % 16 >= 9`.
  - Single spike `x = M * e_k` (`M > 0`, sub-block `b_0 = k / 16`):
    - `B_16` confines `100%` of energy to sub-block `b_0` (`0` leakage to the other 3 sub-blocks; `max_abs = M/4` in `b_0`, `0` elsewhere; `S_{16}(B_16 x) = M^2 / 16`, `S_{64}(B_16 x) = M^2 / 4`).
    - `U_64` leaks `±M/8` into all 4 sub-blocks (`S_{16}(U_64 x) = 4 * (M/8)^2 = M^2 / 16 = S_{16}(B_16 x)`, zero gain under `g=16`), while under `g=64` cutting peak/RMS ratio by `1/8` vs `I_64` and achieving `S_{64}(U_64 x) = M^2 / 16`, `4x` tighter than `B_16` (`M^2 / 4`) and `64x` tighter than `I_64` (`4 M^2`).
    - Post-`B_16` spike `z = (M e_0, 0, 0, 0)`: `((1/2) H_4 ⊗ I_16) z` leaks `M/2` into all 4 sub-blocks with `S_{16} = 4 * (M/2)^2 = M^2 = S_{16}(z)`.

- **H-B2 (Universal Simultaneous `g=16` Dilution vs `g=64` Compression Theorem):**
  - On the parametric family `x(M, b)` (`z = B_16 x` combining spike `M` in block 0 with `H_4`-coherent background `b` across blocks):
    - Under `g = 16`: `S_{16}(U_64 x) - S_{16}(B_16 x) = (3/4) M b + 3 b^2 > 0` strictly for ALL `M > 0, b > 0` (`B_16` strictly beats `U_64`).
    - Under `g = 64`: `S_{64}(B_16 x) - S_{64}(U_64 x) = (3/4) (M - 4 b) (M + 4 b) > 0` strictly for ALL `M > 4 b > 0` (`U_64` strictly beats `B_16`).

- **H-B3 (Inter-Block Scale-Cancellation Obstruction for Block-Diagonal `B_16`):**
  - When `Sigma` is constant within each 16-block (`sigma_b = s_b^2`) but heterogeneous across the 4 16-blocks (`∃ b1 b2, s_{b1} ≠ s_{b2}`), any block-constant diagonal scaling `d_b` cancels identically inside `B_16`'s independent per-block `Phi_{16}` (`Phi_{16}(D) = Phi_{16}(I)`, zero gain!), whereas `U_64` couples all 4 blocks and reduces the objective by `(sum_b s_b)^2 / (4 * sum_b s_b^2) < 1` strictly.

- **H-B4 (Exact-$\mathbb{Q}$ Verification & 5-Seed Quantization Phase Diagram — Falsifiable Prediction for `wc-opti` Round 05):**
  - Across `5` locked independent seeds (`1001, 1002, 1003, 1004, 1005`, `N = 2048` rows x `64` channels per seed, held-out expected output MSE `sum (W - W_hat)^2 sigma / sum W^2 sigma`) under `NVFP4_g16`, `INT4_g16`, `NVFP4_g64`, and `INT4_g64`:
    1. **`regime_intra_heavy`** (isotropic-column `Student-t(df=3)` weights + intra-block `Sigma = tile([100, 25, 9, 4, 1..1], 4)` — `Qwen3-14B` analog):
       - `INT4_g16`: **`Sigma^{1/4} + Had.16.3` wins `#1`** on `5/5` seeds (strictly beating `Sigma^{1/4} + U_64`, `Sigma^{1/4} + Id`, `Id`, and `Sigma^{1/2} + U_64`).
       - `NVFP4_g64` and `INT4_g64`: **`Sigma^{1/4} + U_64` wins `#1`** on `5/5` seeds.
       - `NVFP4_g16`: **Honest falsification boundary of naive universal `Had.16.3` dominance** — `Sigma^{1/4} + Id` (unrotated) wins `#1` on `5/5` seeds due to FP4 E2M1 logarithmic grid + block-max pinning, reproducing Round 04's `Qwen3-14B NVFP4_g16` finding.
       - `Sigma^{1/2} + U_64` strictly degrades vs `Sigma^{1/4} + U_64` on all 4 quantizers (`5/5` seeds).
    2. **`regime_intra_subgauss`** (sub-Gaussian `Uniform(-1, 1)` weights + moderate intra-block `Sigma = tile([4, 1..1], 4)`):
       - `NVFP4_g16`: **`Sigma^{1/4} + Had.16.3` wins `#1`** on `5/5` seeds (beating `Sigma^{1/4} + U_64`, `Sigma^{1/4} + Id`, `Id`, and `Sigma^{1/2} + U_64`), pinpointing the exact sub-Gaussian regime where `Had.16.3` beats both `U_64` and `Id` on `NVFP4_g16`.
    3. **`regime_inter_het`** (isotropic Gaussian weights + inter-block heterogeneous `Sigma = [100]*16 + [10]*16 + [2]*16 + [1]*16` — `Gemma-4-31B` analog):
       - **`Sigma^{1/4} + U_64` wins `#1` across ALL FOUR quantizers (`NVFP4_g16`, `INT4_g16`, `NVFP4_g64`, `INT4_g64`)** on `5/5` seeds, cutting `NVFP4_g16` MSE by `> 40%` while `Sigma^{1/4} + Had.16.3` achieves `< 2%` gain over `Id` (empirical confirmation of Theorem H-B3 scale-cancellation!).
    4. **`regime_corr_overshoot`** (positively correlated Gaussian weights `w_i = sigma_i^{0.15}`, `Sigma = geomspace(100, 1, 64)`):
       - On BOTH `NVFP4_g64` and `INT4_g64` (`5/5` seeds), the strict 4-way chain holds:
         `MSE(D^* + U_64) < MSE(Sigma^{1/4} + U_64) < MSE(Id) < MSE(Sigma^{1/2} + U_64)`,
         confirming both exact `Sigma^{1/2}` overshoot degradation vs `Identity` (H-A2) and strict superiority of weight-aware `D^* = Sigma^{1/4} |W|^{-1/2}` (H-A1).

---

## 2. Locked Parameters & Falsifiable Kill Gates

- **Evaluation Seeds (Frozen):** `[1001, 1002, 1003, 1004, 1005]` (`N = 2048` rows x `64` channels per seed).
- **Exact-$\mathbb{Q}$ Test Battery (Frozen):**
  - Part A `2`-scale `kappa in {4, 16, 100, 10000}`, 4-channel and 16-channel isotropic/correlated/general rational spectra, exponent sweep `alpha in {-1/4, 0, 1/8, 1/4, 3/8, 1/2, 3/4}`.
  - Part B exact `64x64` rational operators `I64`, `B16`, `U64`, `H64`, `H4_mix`; single-spike sweeps across all 64 basis indices `k = 0..63`; parametric `(M, b) in {(8, 1), (16, 1), (32, 1), (64, 3)}`; inter-block spectrum `[100, 10, 2, 1]`.

### Kill Gates
- **`KG-A` (Pure-`Init` Lean 4.36.0 Part A Formalization):** PASS iff all Part A Lean theorems compile cleanly under Lean `4.36.0` (`lake build` + `-DwarningAsError` + `leanchecker --fresh VerifyAxioms` `RC=0`), `#print axioms` is strictly a subset of `{propext, Quot.sound}` (`0` `Classical.choice`, `0` `sorryAx`, `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`), and all exact-$\mathbb{Q}$ Part A identities pass with `0` discrepancy.
- **`KG-B-EXACT` (Pure-`Init` Lean 4.36.0 & Exact-$\mathbb{Q}$ Part B Formalization):** PASS iff all Part B Lean theorems compile cleanly (`lake build` + `-DwarningAsError` + `leanchecker --fresh VerifyAxioms` `RC=0`, `#print axioms` strictly `Init.*`), and all exact-$\mathbb{Q}$ Part B operator, single-spike, parametric `x(M, b)`, Walsh coherence, and scale-cancellation checks pass.
- **`KG-B-SIM` (5-Seed Deterministic Simulation & Phase Diagram):** PASS iff all 4 locked regimes satisfy their preregistered `5/5`-seed strict orderings above (including honest confirmation of the `NVFP4_g16` phase transition: `Had.16.3` wins `regime_intra_subgauss` and `INT4_g16` `regime_intra_heavy`; `Sigma^{1/4} + Id` wins `NVFP4_g16` `regime_intra_heavy`; `Sigma^{1/4} + U_64` wins `NVFP4_g64`/`INT4_g64` across heavy/inter/corr regimes AND `NVFP4_g16` `regime_inter_het`; `Sigma^{1/2} + U_64` strictly degrades vs `Sigma^{1/4} + U_64` everywhere and vs `Id` on `regime_corr_overshoot`).
- **`KG-R5` (Adversarial Negative Controls & Mutation Gate):** PASS iff all `18` preregistered domain-valid R5 negative controls (`R5-01..R5-18`) hit their exact refusal codes in `verify_sigma_quarter.py`, AND `aletheia mutate` achieves `100.0%` kill rate (`0` survived, `null_mutant: passed`) on `verify_sigma_quarter.py`.
- **`KG-HYGIENE` (Determinism, Parity & Audit-Check):** PASS iff `verify_sigma_quarter.py` is `3x -I -B` bit-identical (`-I -B`, `-I -O -B`, `-I -B -W error`, `r4=1/1`, `0` bare `assert`s, strict `type(x) is int`, strict JSON, RSS/wall to `stderr`), `PREREGISTRATION.md` SHA-256 matches lock, and `aletheia audit-check --safety-scan --include-host-hygiene --prereg-check --lean-audit --allow-project-import Spec --strict-ancestors` passes with `0` findings.

---

## 3. Preregistered R5 Negative Control Registry (`18` Controls)

| Control ID | Domain | Adversarial Mutation | Expected Refusal Code |
|---|---|---|---|
| `R5-01` | Part A | Non-positive weight `w_i <= 0` in channel spec | `SIGMA_NONPOSITIVE_WEIGHT` |
| `R5-02` | Part A | Non-positive `sqrt(sigma_i)` (`s_i <= 0`) | `SIGMA_NONPOSITIVE_SCALE` |
| `R5-03` | Part A | Non-positive preconditioning `u_i = d_i^2 <= 0` | `SIGMA_NONPOSITIVE_PRECOND` |
| `R5-04` | Part A | Empty channel list `n == 0` | `SIGMA_EMPTY_CHANNELS` |
| `R5-05` | Part A | Claims optimality on non-proportional `u_i` (`Phi > min_bound`) | `SIGMA_SUBOPTIMAL_PRECOND` |
| `R5-06` | Part A | Claims `Sigma^{1/2}` beats `Identity` on positively correlated weights | `SIGMA_HALF_OVERSHOOT_VIOLATION` |
| `R5-07` | Part A | Claims `alpha = 1/3 != 1/4` attains global minimum on non-constant spectrum | `SIGMA_EXPONENT_NOT_QUARTER` |
| `R5-08` | Part A | Claims `Phi(1/4 + delta) != Phi(1/4 - delta)` via tampered asymmetric objective | `SIGMA_SYMMETRY_MISMATCH` |
| `R5-09` | Part A | Claims `kappa = 100` exact ratio equals `121/200` instead of `121/202` | `SIGMA_TWO_SCALE_RATIO_MISMATCH` |
| `R5-10` | Part B | Corrupted `Had.16.3` entry breaking orthogonality `M M^T != 16 I_16` | `BLOCK_ORTHOGONALITY_FAILURE` |
| `R5-11` | Part B | Non-matching factorization `2 * U64 != (H4 ⊗ I16) B16` (swapped factor) | `BLOCK_FACTORIZATION_MISMATCH` |
| `R5-12` | Part B | `H16` substituted for `Had.16.3` claiming Walsh cross-coherence `<= 8` on `r >= 9` | `BLOCK_WALSH_COHERENCE_EXCEEDED` |
| `R5-13` | Part B | Parametric `x(M, b)` violating `M > 4 * b` (`M = 4, b = 1`) claiming strict `g=64` win | `BLOCK_G64_THRESHOLD_VIOLATED` |
| `R5-14` | Part B | Parametric `x(M, b)` with `b = 0` claiming strict `g=16` dilution `S16(U64) > S16(B16)` | `BLOCK_G16_NO_STRICT_DILUTION` |
| `R5-15` | Part B | Wrong inverse rotation (`U_64` instead of `U_64^T` since `Had.16.3` is non-symmetric!) | `SIM_WRONG_INVERSE_ROTATION` |
| `R5-16` | Part B | Tampered inter-block `B_16` scale-cancellation check claiming `B_16` beats `U_64` on `BlkHet` | `BLOCK_SCALE_CANCELLATION_MISMATCH` |
| `R5-17` | Hygiene | Boolean disguised as int (`True` passed to strict int validator) | `STRICT_TYPE_BOOL_REJECTED` |
| `R5-18` | Hygiene | Non-finite float (`NaN` / `Inf`) or invalid JSON duplicate key | `STRICT_JSON_NONFINITE_OR_DUPKEY` |
