# Preregistration: `EXP-SINKHORN-JVP-EXACT`

- **Study ID:** `EXP-SINKHORN-JVP-EXACT`
- **Target Directory:** `studies/sinkhorn_jvp_exact/`
- **Date (UTC):** `2026-12-03`
- **Law-4 Novelty Classification:** **`N1`** (clean-room Pure-`Init` Lean 4.36.0 formalization of `>= 75` theorems + zero-shared-code exact-`Q` oracle + drop-in two-sided Power-Sinkhorn & `TangentOnly` forward-mode JVP library unifying `EXP-SIGMA-QUARTER-OPTIMALITY`, `P400` discrete Sinkhorn/Beckmann equilibration, `P399` `TangentOnly` 1-pass forward-mode JVP, and SwiGLU/Attention bilinear gauge geometry to explain and resolve `Foundation-0/wc-opti` Round 04's `Qwen3-14B L2_gate_proj` `-10.21 dB` / `+0.018186` dipole collapse; classical foundations from Cauchy-Schwarz/Lagrange, 3-term AM-GM/Holder, Sinkhorn-Knopp/Birkhoff projective contraction, dual-number forward differentiation, and Hutchinson/Rademacher trace estimation).
- **Execution Hygiene:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0` GPU launches, zero multi-GB model loads), single-thread BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `PYTHONHASHSEED=0`), `0` bare `assert`s, strict `type(x) is int`, strict JSON, zero git writes outside `studies/sinkhorn_jvp_exact/`.

---

## 1. Scientific Mandate & Falsifiable Hypotheses

Empirical baseline from read-only inspection of `wc-opti/experiments/round_04_h4had16_bw16_nvfp4/results.json`:
- `Qwen/Qwen3-14B` `L2_gate_proj` (`shape = [17408, 5120]`, Arm A `identity` `cr_peak = 26.043525`, `kurtosis = 5.97303`, Arm C `median_act_kappa64 = 164.0413`) suffered a `-10.2142 dB` held-out output SQNR collapse (`41.8150 -> 31.6007 dB`, `rel_out_l2: 0.008114 -> 0.026300`, `+0.018186`) when right-only `U_64` was applied on top of `w_white_zca64_opt` under `NVFP4_g16` (and `-6.615 dB` for bare `u64` vs `identity`, while `kurtosis` remained high at `4.739` and `nvfp4_g16 cov_spectral_drift` jumped `2.77x`).

We preregister five falsifiable theoretical and empirical claims:

1. **H1 (Two-Sided Kronecker Quantization Equilibrium & Global Power-Sinkhorn Optimality):**
   Under two-sided positive diagonal scaling `W -> L W R` (`u_i = L_i^2 > 0`, `v_j = R_j^2 > 0`) with row output sensitivity `h_i > 0` and column input variance `sigma_j > 0`, the weighted distortion functional
   `Phi_2(u, v) = (sum_{i,j} u_i v_j W_{ij}^2) * (sum_{i,j} h_i sigma_j c_{ij}^2 u_i^{-1} v_j^{-1})`
   obeys the exact Lagrange/Cauchy-Schwarz lower bound `(sum_{i,j} sqrt(h_i sigma_j) c_{ij} |W_{ij}|)^2`. For isotropic grid weights `c_{ij} = 1`, any Power-Sinkhorn equilibrium satisfying
   `(u_i^*)^2 * sum_j v_j^* W_{ij}^2 = c_L * h_i` and `(v_j^*)^2 * sum_i u_i^* W_{ij}^2 = c_R * sigma_j`
   is a **global minimizer** of `Phi_2(u, v)` over all positive `(u, v)` (proven algebraically via 3-term rational AM-GM / Holder without calculus), is unique up to independent positive global scalars `(c_1 u^*, c_2 v^*)` on positive matrices, and reduces identically to 1-sided `D^*_j prop sigma_j^{1/4} |W_{:,j}|^{-1/2}` when `L = I` (and globally when `h_i prop sum_j v_j^* W_{ij}^2`, e.g., `h_i = 1` with row-uniform norms).
2. **H2 (Exact Bilinear Gauge Invariance vs SiLU Non-Homogeneity Obstruction):**
   - For bilinear pairs `down_proj o up_proj` and `o_proj o v_proj`, `(W_down L^{-1}) (a odot (L W_up x)) = W_down (a odot W_up x)` identically for every invertible diagonal `L` (zero runtime dequant cost).
   - For gated `gate_proj` feeding non-homogeneous `phi(z) = z * g(z)` with strictly monotone `g` (instantiated in exact `Q` by both `phi(z) = z^2 / (1 + |z|)` and softsign-SiLU `phi_sig(z) = z (1 + |z| + z) / (2 (1 + |z|))`), `phi(L z) != L phi(z)` for EVERY `L > 0, L != 1` and EVERY `z != 0`; silently folding `L^{-1}` into `down_proj` produces exact nonzero error `(L - 1) z^2 / ((1 + L|z|)(1 + |z|))`, whereas an explicit pre-SiLU FP16/FP32 epilogue `L^{-1}` restores exact `0` algebraic error.
3. **H3 (Dipole Smearing Obstruction & Two-Sided Dominance):**
   - On a `2 x 64` matrix with a high-sensitivity dipole row `i_0` (`h_0 >> h_1`) carrying a localized `g16`-block spike, right-only `U_64 = (1/2) H_4 kron (1/4) Had.16.3` strictly inflates weighted `g16` block-max quantization distortion relative to `Id` (up to exact `16x` for a block-aligned dipole).
   - On the strictly rank-2 dipole witness `W = [[3, 1], [2, 3]]`, `h = [8, 1]`, `sigma = [10, 13]`, two-sided Power-Sinkhorn strictly beats both optimal 1-sided `D^*` and `Id`: `Phi_2(L^*, R^*) = 3267 < Phi_2(I, D^*) = 4680 < Phi_2(I, I) = 4761` (`-30.19%` vs `D^*`, `-31.38%` vs `Id`).
4. **H4 (Sinkhorn & Alternating Power-Sinkhorn Contraction + Invariants):**
   - Standard Sinkhorn on `2 x 2` parametric `[[k^2, 1], [1, 1]]` (`k > 1`) contracts the exact rational Cayley-Hilbert distance `(r - k)/(r + k)` by `((k - 1)/(k + 1))^2` per iteration (`1/9` for `k = 2`), conserves all `2 x 2` cross-ratios and total mass, and converges monotonically on exact-`Q` `2 x 2` and `3 x 3` witnesses while preserving entry-product / determinant invariants under unit-geometric-mean diagonal scaling.
   - Alternating Power-Sinkhorn contracts the Hilbert projective spread universally by at least `1/2` per half-step (`1/4` per full iteration) for every nonnegative matrix with positive row/col sums (independent of condition number!) and monotonically decreases `Phi_2` at every half-step.
5. **H5 (Forward-Mode `TangentOnly` JVP Exactness & Zero-Backward-Cache Sensitivity):**
   - Dual-number forward-mode JVP obeys exact linearity, product rule, chain rule, rational-SiLU Taylor identity `(z+t)^2/(1+z+t) - z^2/(1+z) - (z(z+2)/(1+z)^2) t = t^2 / ((1+z)^2 (1+z+t))`, and exact SwiGLU JVP with `0` backward activation cache.
   - Exact finite-sum Rademacher orthogonality over all `2^m` sign vectors in `{-1, +1}^m` proves `sum_v (J^T v)_i^2 = 2^m ||J_{i,.}||_2^2`, unbiased forward-mode column Jacobian recovery `sum_v v_i (J v)_r = 2^m J_{r,i}`, and unbiased split-probe forward-mode sensitivity `sum_{v1, v2} <v_{1,i} J v_1, v_{2,i} J v_2> = 4^m ||J_{.,i}||_2^2`.

---

## 2. Locked Experimental Protocol & Hyperparameters

- **Locked Simulation Seeds:** `[20261, 20262, 20263, 20264, 20265]` (`5` seeds).
- **Synthetic SwiGLU Block Dimensions (`L2_gate_proj`-calibrated dipole regime):**
  - `d_in = 128` (`2` tiles of `64`, `8` micro-blocks of `16`), `d_inter = 128`, `d_out = 64`, `n_cal_tokens = 256`, `n_test_tokens = 256` (strictly disjoint calibration vs held-out test activations).
  - Input activation covariance `sigma_j`: log-spaced heavy-tailed channel variances spanning `kappa ~ 164` (`[1.0, 164.0]`), matching Round 04 `Qwen3-14B L2_gate_proj` `median_act_kappa64 = 164.04`.
  - Dipole `W_gate`: `4` high-sensitivity dipole rows (`i in {0, 1, 2, 3}`) carrying localized `g16`-aligned block-0 outlier spikes (calibrated to Arm A `cr_peak ~ 20..30`, `kurtosis ~ 4..8`) paired with strong downstream `W_down` column norms (`h_dipole / h_bulk ~ 100x`), while remaining rows have heterogeneous bulk magnitudes; `W_up` has heterogeneous row/column scales; `W_down` has high column energy on dipole channels.
- **Quantizers Evaluated:**
  1. `NVFP4_g16`: hardware-faithful two-level NVFP4 (`FP4 E2M1` grid `[-6..6]`, per-16 `FP8 E4M3` block scale `max=448, min_normal=1/64`, global FP32 tensor scale).
  2. `NVFP4_g64`: hardware-faithful two-level NVFP4 with group size `64`.
  3. `INT4_g64`: symmetric `INT4` (`[-7..7]`) with group size `64` and global scale quantization range.
- **Methods Compared:**
  `Id`, `U_64`, `D_star` (1-sided `Sigma^{1/4} |W|^{-1/2}`), `D_star_U64`, `Sinkhorn_JVP_Id` (`L^* W R^*` + `Id`), `Sinkhorn_JVP_U64` (`L^* W R^*` + `U_64`).
- **Sinkhorn Iterations:** `iters = 20` (locked; Power-Sinkhorn converges at `<= (1/4)^t`, reaching machine precision in `< 16` steps).
- **`TangentOnly` JVP Probes:** Exact orthogonal Hadamard probes (`K = d_inter`) AND stochastic Rademacher split-half probes (`K = 64` per half = `128` forward JVP passes, `0` backward passes).

---

## 3. Falsifiable Kill Gates

- **`KG-A` (Pure-`Init` Lean 4.36.0):** `>= 75` public theorems in `lean/SinkhornJvpExact.lean`, `lake build -R` `RC=0`, `lean -DwarningAsError=true` `RC=0`, `leanchecker --fresh VerifyAxioms` `RC=0`, `#print axioms` strictly subset of `{propext, Quot.sound}` (`0` `Classical.choice`/`sorryAx`/`ofReduceBool`/`trustCompiler`), `lake-manifest.json` `"packages": []`, `audit-check --lean-audit` `0` findings.
- **`KG-B` (Exact-`Q` Oracle `src/exact_q_sinkhorn_jvp.py`):** Zero `float`, zero `math.sqrt` (AST-verified), passes all Lean witness checks, exact `2x2` & `3x3` Sinkhorn convergence checks, Power-Sinkhorn optimality checks, SiLU obstruction checks, `2x64` `U_64` dipole smearing checks, and exact `TangentOnly` dual-number vs symbolic Jacobian + full-`2^m` Rademacher sum checks.
- **`KG-C` (Drop-In Library & Synthetic SwiGLU Dipole Benchmark):**
  - `C1` (`L2_gate_proj` Dipole Reproduction): `U_64` degrades `NVFP4_g16` held-out SwiGLU output MSE vs `Id` on `5/5` seeds.
  - `C2` (`gate_proj` `epilogue_dequant` `NVFP4_g16`): `Sinkhorn_JVP_Id` strictly beats `Id`, `U_64`, `D_star`, and `D_star_U64` on `5/5` seeds.
  - `C3` (`gate_proj` `epilogue_dequant` `NVFP4_g64` & `INT4_g64`): Best Two-Sided Sinkhorn-JVP arm (`min(Sinkhorn_JVP_Id, Sinkhorn_JVP_U64)`) strictly beats `Id`, `U_64`, `D_star`, and `D_star_U64` on `5/5` seeds for BOTH `NVFP4_g64` and `INT4_g64`.
  - `C4` (`TangentOnly` JVP Fidelity): Exact Hadamard-probe `tangent_only_row_sensitivity` matches analytical Jacobian row sensitivities `h_i` to `rel_err < 1e-12` (`0` backward calls), and `128`-probe Rademacher `TangentOnly` achieves Pearson/Spearman correlation `>= 0.90` with exact `h_i` and drives `Sinkhorn_JVP_Id` to beat `D_star` on `5/5` seeds.
  - `C5` (`up_proj / down_proj` `gauge_free_bilinear`): Pre-quantization algebraic invariance `max_abs_err < 1e-12` with `0` runtime dequant ops, AND post-quantization end-to-end SwiGLU output MSE of `Sinkhorn_JVP_Id` strictly beats `Id` and `D_star` on `5/5` seeds across `NVFP4_g16`, `NVFP4_g64`, and `INT4_g64`.
- **`KG-R5` (Adversarial Negative Controls & `100%` Mutate):** `>= 18` domain-valid R5 controls hitting exact refusal codes (including permuted `h_i`, inverted `L^{-1}`, wrong-side scaling, sign-flipped / folded SiLU gauge bugs), AND `aletheia mutate` achieves `100.0%` kill rate (`0` survived, `null_mutant: passed`, `truncated: False`).
- **`KG-HYGIENE` (`3x -I` Parity & `audit-check`):** `tests/test_sinkhorn_jvp_exact.py` and `src/exact_q_sinkhorn_jvp.py` pass `3x -I` (`-I -B`, `-I -O -B`, `-I -B -W error`) bit-identically with `0` bare `assert`s; `aletheia audit-check <dir> --safety-scan --lean-audit --allow-project-import SinkhornJvpExact --prereg-check` passes with `0` findings.

---

## 4. Preregistered R5 Adversarial Control Registry

| Control ID | Domain | Adversarial Mutation | Expected Refusal / Signal |
|---|---|---|---|
| `R5-01` | Scaling | Permuted row sensitivities `h_out` | `PERMUTED_H_OUT_DEGRADATION` |
| `R5-02` | Scaling | Inverted pre-SiLU epilogue `L` instead of `L^{-1}` | `INVERTED_L_EPILOGUE` |
| `R5-03` | Scaling | Wrong-side scaling (`L` on right, `R` on left) | `WRONG_SIDE_SCALING` |
| `R5-04` | Gauge | Folding `gate_proj` `L^{-1}` across SiLU into `down_proj` | `SILU_GAUGE_FOLD_OBSTRUCTION` |
| `R5-05` | Gauge | Sign-flipped `L` gauge (`-L` on `up_proj`, `+L^{-1}` on `down_proj`) | `SILU_SIGN_FLIP_BUG` |
| `R5-06` | Input | Non-positive `h_out` entry (`<= 0`) | `NONPOSITIVE_H_OUT` |
| `R5-07` | Input | Non-positive `sigma_in` entry (`<= 0`) | `NONPOSITIVE_SIGMA_IN` |
| `R5-08` | Input | Non-finite (`NaN`/`Inf`) matrix or vector entry | `NONFINITE_INPUT` |
| `R5-09` | Input | Shape mismatch (`len(h_out) != m` or `len(sigma_in) != n`) | `SHAPE_MISMATCH` |
| `R5-10` | Input | Invalid `mode` string (not `gauge_free_bilinear`/`epilogue_dequant`) | `INVALID_SCALING_MODE` |
| `R5-11` | Input | Non-positive `iters <= 0` or `bool` passed as `int` | `INVALID_ITERS` / `STRICT_INT_BOOL_REJECTED` |
| `R5-12` | Input | Zero-energy row or column in `W` | `ZERO_ENERGY_SLICE` |
| `R5-13` | JVP | Non-Rademacher probe entry (not in `{-1, +1}`) | `INVALID_RADEMACHER_PROBE` |
| `R5-14` | JVP | Empty probe list or dimension mismatch in `tangent_only_row_sensitivity` | `INVALID_PROBE_SHAPE` |
| `R5-15` | Oracle | Float passed to exact-`Q` oracle where `Fraction`/`int` required | `EXACT_Q_FLOAT_REJECTED` |
| `R5-16` | Oracle | Claimed non-fixed-point `(u, v)` rejected by Power-Sinkhorn certifier | `SINKHORN_STATIONARITY_MISMATCH` |
| `R5-17` | Oracle | Corrupted `2x2` cross-ratio rejected by Sinkhorn invariant checker | `SINKHORN_CROSS_RATIO_MISMATCH` |
| `R5-18` | Integrity | Duplicate JSON keys or non-finite JSON rejected | `JSON_DUPLICATE_KEY` |
