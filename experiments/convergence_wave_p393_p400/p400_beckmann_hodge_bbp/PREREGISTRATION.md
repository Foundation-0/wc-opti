# Preregistration: `EXP-P400-BECKMANN-BBP-EXACT`

- **Study ID:** `EXP-P400-BECKMANN-BBP-EXACT`
- **Target Directory:** `studies/p400_beckmann_bbp_exact/`
- **Date (UTC):** `2026-12-03`
- **Law-4 Novelty Classification:** **`N1`** (clean-room Pure-`Init` Lean 4.36.0 formalization + exact-Q rational duality & BBP verifier + zero-dependency `G10_BBP` spectral early-stopping gate for `wc-spec` Round 05; classical mathematical foundations from Beckmann 1952, Kantorovich–Rubinstein, discrete Hodge decomposition, Baik–Ben Arous–Peche 2005, Gavish–Donoho 2014, Portals 399–401 `arXiv:2611.28286v1` / `arXiv:2608.01692v4` / `FlorentinCDX/Beckmann-Transport-Models` [MIT], and `FlorentinCDX/rmt-early-stopping` `arXiv:2604.18450` [MIT]).
- **Strict Licensing & Clean-Room Boundary (`Clean-Room Policy`):** Zero bytes reused from `FlorentinCDX/BTM-website` or any `license: null` quarantined repository. All Lean 4.36.0 proofs and Python modules are derived 100% clean-room from first principles.
- **Execution Environment:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0` GPU launches), single-thread BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `PYTHONHASHSEED=0`), bounded RAM (`nice -n 10`).

---

## 1. Falsifiable Hypotheses

### Part A — Exact Discrete Beckmann–Kantorovich–Hodge–Farkas Duality
- **H-A1 (Discrete Adjoint & Conservation Obstruction):** On any finite vertex set `V : List Nat` with `Nodup V` and any finite directed flow `F : List FlowEdge` supported on `V`, outward divergence `divAt F v` and discrete gradient `grad phi e = phi e.src - phi e.dst` satisfy exact integration by parts `sum_{v in V} phi(v) * divAt F v = sum_{e in F} (phi(e.src) - phi(e.dst)) * e.flux`. Setting `phi = 1` proves `sum_{v in V} divAt F v = 0` identically; hence any mass imbalance `sum_{v in V} mu0(v) != sum_{v in V} mu1(v)` makes Beckmann transport `divAt F = mu0 - mu1` impossible.
- **H-A2 (Discrete Hodge Orthogonality & Weighted Dirichlet Pythagoras):** For any cycle `C` (`forall v in V, divAt C v = 0`) and any potential `phi`, `<grad phi, C> = 0` identically (`grad perp ker(div)`). Moreover, for any edge conductances `nu_e`, gradient drift `grad phi`, and rotational perturbation `r` whose flux `nu_e * r_e` is divergence-free (`div(nu * r) = 0`), discrete weighted Dirichlet energy decomposes orthogonally: `sum_e nu_e (grad phi(e) + r_e)^2 = sum_e nu_e (grad phi(e))^2 + sum_e nu_e r_e^2` (exact discrete counterpart of `P400 v4` App. C `Prop 4` / `Eq. 56` and `transverse-interp` curl decomposition).
- **H-A3 (Exact Weak Duality & Complementary-Slackness Saturation `b . grad tau = -1`):** For any feasible flow `divAt F = mu0 - mu1` and any `L`-Lipschitz potential `|phi(e.src) - phi(e.dst)| <= L` (`L >= 0`, with unit specialization `L = 1` and rational cleared-denominator `L > 0`), `L * sum_e |f_e| >= sum_{v in V} phi(v) * (mu0(v) - mu1(v))`, with **exact equality if and only if** every active edge (`f_e != 0`) satisfies `phi(e.src) - phi(e.dst) = L * sign(f_e)` — equivalently, in remaining hitting-time coordinates `tau = phi`, `sign(f_e) * (tau(e.dst) - tau(e.src)) = -L` (exact discrete `b . grad tau = -1`). Zero duality gap certifies global `L^1` optimality over all feasible flows, and subtracting a sign-aligned nonzero cycle strictly reduces `L^1` Beckmann cost while preserving feasibility.
- **H-A4 (Exact-Q Multi-Cycle Strong Duality & Curl Subtraction):** Across 5 nontrivial graph topologies (`path_6`, `cycle_6`, `grid_3x3`, `bridge_two_cycles`, `prism_6`) with exact rational (`fractions.Fraction`) multi-source / multi-sink demands, primal-dual exact-Q certificates achieve `primal_L1_cost == dual_kantorovich_value` (`gap == 0`), exact divergence feasibility, `1`-Lipschitz dual feasibility, and edgewise complementary slackness on every active edge; injecting a nonzero rational cycle `c in ker(div)` preserves feasibility and Hodge orthogonality `<grad phi*, c> == 0` while strictly increasing `L^1` cost, and subtracting `c` restores optimal cost.

### Part B — Exact-Q BBP Phase-Transition Algebra & Spectral Early-Stopping Gate `G10_BBP`
- **H-B1 (Exact Cleared-Denominator BBP Algebra in Pure-`Init` Lean 4.36.0):** For `gamma = s^2` with `s > 0` and signal-to-noise ratio `theta > 0` (working in cleared-denominator integers for exact `Q` rationals):
  1. **Supercritical Separation Identity:** `(1 + theta) * (theta + s^2) - theta * (1 + s)^2 = (theta - s)^2` identically; hence `lambda_out(theta, s^2) - lambda_+(s^2) = (theta - s)^2 / theta >= 0`, and strictly `> 0` iff `theta != s`.
  2. **Supercritical Monotonicity & Exact Derivative Numerator:** For `theta2 > theta1 >= s > 0`, cleared difference `(theta2 - theta1) * (theta1 * theta2 - s^2) > 0` proves `lambda_out(theta2) > lambda_out(theta1)` strictly; the derivative `d(lambda_out)/d(theta) = 1 - s^2 / theta^2 = (theta - s) * (theta + s) / theta^2 = ((theta - s) / theta) * (1 + s / theta)` has numerator `theta^2 - s^2 > 0 <-> theta > s`.
  3. **Subcritical Sticking & Overlap Bounds/Monotonicity:** At `theta = s`, `lambda_out(s, s^2) = (1 + s)^2 = lambda_+(s^2)` and overlap vanishes; for `theta > 0, s > 0`, `1 - s^2 / theta^2 > 0 <-> theta^2 > s^2`; for `theta > s > 0`, both left overlap `(theta^2 - s^2) / (theta * (theta + s^2))` and right overlap `(theta^2 - s^2) / (theta * (theta + 1))` lie strictly in `(0, 1)`, and left overlap is strictly increasing in `theta`.
  4. **Inverse BBP Discriminant & Noise-Inflation Reabsorption:** For observed ratio `rho`, the inverse quadratic discriminant factors identically as `(rho - 1 - s^2)^2 - 4 * s^2 = (rho - (1 + s)^2) * (rho - (1 - s)^2) > 0` for `rho > (1 + s)^2`. Under fixed saturated signal power `A > 0` and growing memorization noise variance `v2 > v1 > 0` with `A > s * v2`, `lambda_out(A / v2, s^2) < lambda_out(A / v1, s^2)` strictly, and once `A <= s * v`, the outlier is reabsorbed into the Marchenko–Pastur bulk.
- **H-B2 (Exact-Q BBP Trajectory & Synthetic 149-Step LoRA Overfitting Benchmark):**
  - Modeling `wc-spec` R03's 149-step SFT overfitting (`T = 150` steps, `m = 32`, `n = 64`, `gamma = 1/2`, true task rank `r = 3`), a zero-dependency `G10_BBP` monitor (`bbp_early_stop.py`) using Gavish–Donoho exact MP median bulk estimation (`sigma2_hat = median(lambda) / mu_MP(gamma)`), Tracy–Widom finite-sample bulk-edge threshold `tau_edge = lambda_plus_hat + z_tw * sigma_tw`, supercritical signal fraction `f_sig = sum_{lambda_i > tau_edge} (lambda_i - lambda_plus_hat) / sum_i lambda_i`, and bulk-edge ratio `rho_edge = lambda_1 / lambda_plus_hat` detects the overfitting crossover while training loss continues dropping monotonically.

---

## 2. Locked Hyperparameters & Gate Thresholds

### `G10_BBP` Gate Parameters (Frozen Prior to Implementation)
- `z_tw = 3.5` (Tracy–Widom `beta = 1` edge safety multiplier)
- `arm_min_signal_fraction = 0.08`
- `arm_min_bulk_edge_ratio = 1.25`
- `arm_patience = 2` consecutive checkpoints
- `stop_rel_drop = 0.08` (`8%` drop from peak `f_sig`)
- `stop_patience = 3` consecutive checkpoints satisfying `f_sig <= (1 - stop_rel_drop) * f_sig_peak`, `rho_edge < rho_peak`, and `sigma2_hat > sigma2_at_peak`

### Benchmark Arms (`T = 150` steps, `m = 32`, `n = 64`, `gamma = 1/2`)
1. `lora_overfit_gaussian` (seed `40001`): rank-3 low-rank signal saturating (`tau_sig = 18`) + growing isotropic Gaussian memorization noise.
2. `lora_overfit_heavy_tail` (seed `40002`): rank-3 low-rank signal saturating (`tau_sig = 18`) + growing variance-normalized Student-`t` (`df = 6`) heavy-tailed memorization noise.
3. `null_pure_mp_gaussian` (3 independent seeds `40101`, `40102`, `40103`): rank-0 pure MP Gaussian matrices.
4. `null_shuffled_spectrum` (seed `40201`): deterministic entrywise Fisher–Yates permutation of `lora_overfit_gaussian` `DeltaW_t` at every step (preserving entrywise distribution and Frobenius norm, destroying low-rank singular structure).
5. `null_rank0_memorization` (seed `40301`): rank-0 growing memorization noise with training loss monotonically decreasing to `<= 0.08` at step `149`.
6. `exact_q_trajectory`: exact `fractions.Fraction` BBP analytical trajectory (`gamma = 1/4`, `s = 1/2`, `T = 150`) verifying exact rational emergence, peak, monotonic noise-inflation decay, and exact bulk reabsorption crossing `theta(t) <= s`.

---

## 3. Falsifiable Kill Gates

- **`KG-A` (Part A Formal & Exact-Q Duality):**
  - PASS iff all Part A Lean theorems compile cleanly under Lean `4.36.0` (`lake build` + `leanchecker` `RC=0`), `#print axioms` contains zero `Classical.choice`/`sorryAx`/`Lean.ofReduceBool`/`Lean.trustCompiler` (strictly subset of `{propext, Quot.sound}`), all 5 rational graph instances achieve exact `primal_cost == dual_value` (`gap == 0`) with `div == mu0 - mu1`, `1`-Lipschitz potential, and active-edge complementary slackness, AND all 4 cyclic graphs exhibit `<grad phi*, c> == 0` and strict `L^1` cost drop under exact cycle subtraction.
- **`KG-B` (Part B Formal Algebra, Overfitting Detection & Zero-False-Trigger Nulls):**
  - PASS iff:
    1. All Part B Lean theorems compile cleanly under Lean `4.36.0` (`lake build` + `leanchecker` `RC=0`, `#print axioms` strictly subset of `{propext, Quot.sound}`).
    2. `exact_q_trajectory` verifies all exact-Q BBP identities at all 150 steps, identifies the exact rational peak, and detects the exact reabsorption step where `theta(t) <= s`.
    3. On BOTH `lora_overfit_gaussian` and `lora_overfit_heavy_tail`:
       - Training loss decreases monotonically (`loss(149) < loss(1)` and `loss(149) <= 0.08`), confirming naive training-loss stopping fails.
       - `G10_BBP` arms and fires `STOP` at step `t_stop < 120`.
       - Recommended checkpoint `t_peak` achieves validation error `val_err(t_peak) < 0.50 * val_err(149)` and `|t_peak - t_val_opt| <= 25`.
    4. On ALL 3 matched null regimes (`null_pure_mp_gaussian` x3 seeds, `null_shuffled_spectrum`, `null_rank0_memorization`):
       - `0` false `STOP` triggers AND `0` false arms!
- **`KG-R5` (Adversarial Negative Controls & Mutation Kill Rate):**
  - PASS iff `>= 18` domain-valid R5 negative controls (`R5-01`..`R5-18`) hit their exact expected refusal codes in `verify_p400.py`, AND `aletheia mutate` achieves `100.0%` mutant kill rate on `verify_p400.py`.
- **`KG-HYGIENE` (Reproducibility, Parity & Audit-Check):**
  - PASS iff `verify_p400.py` is `3x -I -B` bit-identical (`-I -B`, `-I -O -B`, `-I -B -W error`, `r4=1/1`, `0` bare `assert`s, strict `type(x) is int`, strict JSON, RSS/wall to `stderr`), `PREREGISTRATION.md` SHA-256 matches lock, and `aletheia audit-check --safety-scan --prereg-check --lean-audit --allow-project-import Spec` passes with `0` findings.

---

## 4. Preregistered R5 Negative Control Registry (`18` Controls)

| Control ID | Domain | Adversarial Mutation | Expected Refusal Code |
|---|---|---|---|
| `R5-01` | Part A | Unbalanced mass `sum(mu0) != sum(mu1)` | `BECKMANN_MASS_IMBALANCE` |
| `R5-02` | Part A | Flow violating `div(f) = mu0 - mu1` | `BECKMANN_DIV_MISMATCH` |
| `R5-03` | Part A | Potential violating `|phi_u - phi_v| <= 1` | `BECKMANN_LIPSCHITZ_VIOLATION` |
| `R5-04` | Part A | Active edge failing `phi_u - phi_v = sign(f_e)` | `BECKMANN_SLACKNESS_VIOLATION` |
| `R5-05` | Part A | Suboptimal feasible flow with `primal > dual` | `BECKMANN_DUALITY_GAP_NONZERO` |
| `R5-06` | Part A | Non-cycle (`div(c) != 0`) passed as Hodge cycle | `HODGE_NOT_A_CYCLE` |
| `R5-07` | Part A | Cycle subtraction failing strict `L^1` cost drop | `BECKMANN_CYCLE_NO_IMPROVEMENT` |
| `R5-08` | Part B | Non-positive `s <= 0` or `theta <= 0` | `BBP_NONPOSITIVE_PARAM` |
| `R5-09` | Part B | Subcritical `theta <= s` claimed supercritical | `BBP_NOT_SUPERCRITICAL` |
| `R5-10` | Part B | Invalid matrix dimensions `m <= 0` or `n < m` | `BBP_INVALID_SHAPE` |
| `R5-11` | Part B | Negative or non-finite eigenvalue in spectrum | `BBP_INVALID_SPECTRUM` |
| `R5-12` | Part B | Unsorted spectrum rejected when strict order required | `BBP_UNSORTED_SPECTRUM` |
| `R5-13` | Part B | Boolean passed where strict `int` required | `STRICT_INT_BOOL_REJECTED` |
| `R5-14` | Part B | Invalid `G10_BBP` config (`z_tw < 0` or `stop_rel_drop` out of `(0,1)`) | `BBP_INVALID_GATE_CONFIG` |
| `R5-15` | Integrity | Duplicate keys in JSON input | `JSON_DUPLICATE_KEY` |
| `R5-16` | Integrity | Non-finite `NaN`/`Infinity` in JSON input | `JSON_NONFINITE_FLOAT` |
| `R5-17` | Integrity | Corrupted `PREREGISTRATION.md` SHA-256 | `PREREG_SHA_MISMATCH` |
| `R5-18` | Integrity | Lean axiom output containing `Classical.choice` or `sorryAx` | `LEAN_FORBIDDEN_AXIOM` |
