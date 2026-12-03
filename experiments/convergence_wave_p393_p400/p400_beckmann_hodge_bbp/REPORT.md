# `EXP-P400-BECKMANN-BBP-EXACT` — Discrete Beckmann–Hodge–Farkas Duality & Exact BBP Spectral Overfitting Gate (`G10_BBP`)

- **Study Directory:** `studies/p400_beckmann_bbp_exact/`
- **Date (UTC):** `2026-12-03`
- **Law-4 Novelty Classification:** **`N1`** (clean-room Pure-`Init` Lean 4.36.0 formalization + exact-$\mathbb{Q}$ primal-dual / Hodge / BBP verifier + zero-dependency `G10_BBP` early-stopping module for `wc-spec` Round 05; built on classical Beckmann 1952, Kantorovich–Rubinstein, discrete Hodge decomposition, Baik–Ben Arous–Péché 2005, Gavish–Donoho 2014, Portals 399–401 `arXiv:2611.28286v1` / `arXiv:2608.01692v4` / `FlorentinCDX/Beckmann-Transport-Models` [MIT], and `FlorentinCDX/rmt-early-stopping` `arXiv:2604.18450` [MIT]).
- **Preregistration Lock (`PREREGISTRATION.md`):**
  - `sha256`: `e7883c8cf8ef60a9d8cb1435dd5126a6bc326aa24169c1e836fce1da9fb6a249` (repo-hygiene sanitized copy; canonical upstream `3f4f2169efdedb8ce0cae5752ffdebe993560f1f13ba4e3f672794e5bb3f5cb6`)
  - Git Plan Commit: `e03438a24ef888f8caddae66a5587794f363ff4a` (committed strictly prior to all Lean code, Python scripts, and outputs)
- **Strict Clean-Room Licensing (`Clean-Room Policy`):** Zero bytes reused from `FlorentinCDX/BTM-website` or any `license: null` repository. All Lean proofs and Python modules are authored 100% clean-room from first principles.
- **Execution Envelope:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0` GPU launches), single-thread BLAS, bounded RAM (`max_rss_kb <= 65 MB`), zero third-party Python dependencies.

---

## 1. Executive Verdict

| Kill Gate | Scope | Status | Primary Evidence |
|---|---|---|---|
| **`KG-A`** | Part A Pure-`Init` Lean + Exact-$\mathbb{Q}$ Beckmann–Hodge–Farkas | **PASS** | `30` Part A Lean theorems + `31` core sum/order lemmas (`lake build` & `leanchecker --fresh` `RC=0`); `5/5` exact-$\mathbb{Q}$ multi-cycle graphs with `gap == 0`, `b · grad tau = -1`, `4/4` cyclic `<grad phi, c> = 0`, strict `L^1` curl cost drop & exact weighted Dirichlet Pythagoras |
| **`KG-B`** | Part B Pure-`Init` Lean + Exact-$\mathbb{Q}$ Trajectory + `G10_BBP` 149-Step LoRA Benchmark | **PASS** | `21` Part B cleared-denominator integer & rational Lean theorems; `150/150` exact-$\mathbb{Q}$ steps (`peak=9`, `reabsorb=82`); `G10_BBP` stops both Gaussian (`t_stop=40`, `t_peak=35`, `45.6x` lower val MSE vs step 149) and heavy-tailed Student-`t` (`t_stop=40`, `t_peak=35`, `46.4x` lower val MSE) with **`0/5` false arms / `0/5` false stops** across all 5 matched nulls |
| **`KG-R5`** | Adversarial Negative Controls & Mutation Testing | **PASS** | `24/24` R5 controls (`18/18` preregistered + `6/6` extended) hit exact refusal codes; `aletheia mutate` achieves **`90/90` (`100.0%`)** on `verify_p400.py` AND **`59/59` (`100.0%`)** on `bbp_early_stop.py` (`0` survived, `truncated=False`) |
| **`KG-HYGIENE`** | Reproducibility, Parity & Audit-Check | **PASS** | `3x -I -B` bit-identical (`r4=1/1`, `0` bare `assert`s, strict `type(x) is int`, strict JSON, RSS/wall to `stderr`); `82/82` Lean theorems strictly `<= {propext, Quot.sound}` (`0` `Classical.choice`/`sorryAx`/`ofReduceBool`/`trustCompiler`); `aletheia audit-check` `0` findings |

---

## 2. Pure-`Init` Lean 4.36.0 Formalization (`Spec.lean`, `VerifyAxioms.lean`)

- **Toolchain & Dependency Footprint:** `leanprover/lean4:v4.36.0`, `lakefile.toml` with `0` external packages (`lake-manifest.json` `"packages": []`), `0` Mathlib, `0` `Std` imports.
- **Kernel & Independent Checker Verification:**
  - `lake build` -> `RC=0` (`0` warnings, `0` errors)
  - `lake env leanchecker --fresh Spec` -> `RC=0`
  - `lake env leanchecker --fresh VerifyAxioms` -> `RC=0`
  - `#print axioms` across all **`82 / 82`** theorems in `Spec.lean` (`31` core + `30` Part A + `21` Part B):
    - `11` theorems depend on **zero axioms** (`does not depend on any axioms`)
    - `5` theorems depend only on `[propext]`
    - `66` theorems depend only on `[propext, Quot.sound]`
    - **`0`** `Classical.choice`, **`0`** `sorryAx`, **`0`** `Lean.ofReduceBool`, **`0`** `Lean.trustCompiler`.

### 2.1 Part A Universal Theorems (Discrete Beckmann–Kantorovich–Hodge–Farkas)
Proven universally over arbitrary duplicate-free finite vertex lists `V : List Nat` (`Nodup V`) and arbitrary finite directed edge flows `F : List FlowEdge` (`0` finite-instance hacks):
1. **Discrete Incidence Adjoint (`edge_adjoint_eq`, `beckmann_adjoint_eq`, `beckmann_adjoint_fwd`):**
   $\sum_{v \in V} \phi(v)\,\mathrm{div}(F)_v = \sum_{e \in F} (\phi(e.\mathrm{src}) - \phi(e.\mathrm{dst})) f_e = -\sum_{e \in F} (\phi(e.\mathrm{dst}) - \phi(e.\mathrm{src})) f_e$.
2. **Exact Conservation Obstruction (`div_sum_zero`, `beckmann_impossibility_of_mass_mismatch`):**
   $\sum_{v \in V} \mathrm{div}(F)_v = 0$ identically; hence $\sum_{v \in V} \mu_0(v) \ne \sum_{v \in V} \mu_1(v) \implies \neg\exists F,\; \mathrm{IsFeasible}(V, \mu_0, \mu_1, F)$.
3. **Exact Discrete Hodge Orthogonality & Weighted Dirichlet Pythagoras (`hodge_orthogonality_grad_ker_div`, `beckmann_flow_add_cycle_feasible`, `hodge_dirichlet_pythagoras`, `hodge_dirichlet_min_of_nonneg`):**
   For any cycle $C \in \ker(\mathrm{div})$ and any potential $\phi$, $\langle \nabla\phi, C\rangle = 0$ identically. For edge conductances $\nu_e$ and rotational perturbation $r$ with $\nu \cdot r \in \ker(\mathrm{div})$,
   $\sum_e \nu_e(\nabla\phi(e) + r_e)^2 = \sum_e \nu_e(\nabla\phi(e))^2 + \sum_e \nu_e r_e^2$,
   establishing exact discrete `P400 v4` App. C `Prop 4` / `Eq. 56` Dirichlet minimality when $\nu_e \ge 0$ (`transverse-interp` curl bridge).
4. **Exact Weak Duality & Complementary-Slackness Tightness (`beckmann_duality_gap_eq_totalSlack`, `beckmann_weak_duality_scaled`, `beckmann_weak_duality_unit`, `beckmann_complementary_slackness_scaled_iff`, `beckmann_complementary_slackness_unit_iff`, `beckmann_hitting_time_saturation_iff`):**
   For any feasible flow $\mathrm{div}(F) = \mu_0 - \mu_1$ and any $L$-Lipschitz potential $|\phi_u - \phi_v| \le L$ ($L \ge 0$, covering arbitrary rational potentials via cleared denominators and unit specialization $L = 1$):
   $$L \sum_{e \in F} |f_e| \ge \sum_{v \in V} \phi(v)(\mu_0(v) - \mu_1(v)),$$
   with **exact equality if and only if** every active edge ($f_e \ne 0$) saturates $\phi(e.\mathrm{src}) - \phi(e.\mathrm{dst}) = L \cdot \mathrm{sign}(f_e)$ — equivalently, in remaining hitting-time coordinates $\tau = \phi$ at $L = 1$, $\mathrm{sign}(f_e)(\tau(e.\mathrm{dst}) - \tau(e.\mathrm{src})) = -1$ (exact discrete `b · grad tau = -1`, `P400 v4` App. B).
5. **Global Optimality & Bounded Sign-Aligned Cycle Subtraction (`beckmann_optimal_of_tight_dual`, `beckmann_optimal_on_graph_of_tight_dual`, `intAbs_sub_lt_of_sign_aligned_lt_twice`, `intAbs_sub_lt_of_bounded_sign_aligned_ne_zero`, `intAbs_sub_le_of_bounded_sign_aligned`, `beckmann_cycle_subtraction_strict_improvement`, `witness_cycle4_strong_duality`, `witness_cycle4_curl_suboptimal`, `witness_bridge_two_cycles_strong_duality`):**
   Zero duality gap certifies `L^1` optimality against any feasible flow `F'` on which `phi` is `1`-Lipschitz, and—via `beckmann_optimal_on_graph_of_tight_dual`—global `L^1` optimality over **all** feasible flows supported on the graph edge set `E` once `phi` is `1`-Lipschitz on `E`. Subtracting any nonzero bounded sign-aligned cycle (`c_e = 0` or `sign(c_e) = sign(f_e)` with `|c_e| <= |f_e|`, derived via sharp scalar contraction `|c_e| < 2|f_e|`) preserves `div = mu0 - mu1` while genuinely deriving strict `L^1` Beckmann cost reduction.

### 2.2 Part B Universal Theorems (Exact-$\mathbb{Q}$ BBP Phase-Transition Algebra)
Proven in cleared-denominator integers AND arbitrary rational form ($\theta = p/q > 0$, $s = a/b > 0$, $\gamma = s^2$):
1. **Supercritical Separation Identity (`bbp_supercritical_gap_identity`, `bbp_supercritical_gap_pos_iff`, `bbp_rat_supercritical_gap_identity`, `bbp_rat_supercritical_gap_pos_iff`):**
   $$(1 + \theta)(\theta + s^2) - \theta(1 + s)^2 = (\theta - s)^2, \qquad (q + p)(p b^2 + q a^2) - p q (b + a)^2 = (p b - a q)^2.$$
   *First-principles algebraic precision note:* Dividing by $\theta > 0$ gives the exact gap $\lambda_{\mathrm{out}}(\theta, s^2) - \lambda_+(s^2) = (\theta - s)^2 / \theta$ (strictly $> 0 \iff \theta \ne s$), whereas the factor $(1 + s/\theta)$ appears in the exact derivative / overlap numerator $\frac{d\lambda_{\mathrm{out}}}{d\theta} = 1 - \frac{s^2}{\theta^2} = \frac{\theta - s}{\theta}\left(1 + \frac{s}{\theta}\right) = \frac{(\theta - s)(\theta + s)}{\theta^2}$.
2. **Subcritical Sticking & Supercritical Monotonicity (`bbp_subcritical_sticking_boundary`, `bbp_monotone_difference_identity`, `bbp_monotone_supercritical`, `bbp_rat_monotone_identity`, `bbp_rat_monotone_supercritical`):**
   Continuous sticking at $\theta = s$, and strictly increasing outlier $\lambda_{\mathrm{out}}(\theta_2, s^2) > \lambda_{\mathrm{out}}(\theta_1, s^2)$ for all supercritical rationals $\theta_2 > \theta_1 \ge s > 0$.
3. **Overlap Positivity, `(0, 1)` Bounds & Monotonicity (`bbp_derivative_num_factor`, `bbp_derivative_num_pos_iff`, `bbp_overlap_pos_iff`, `bbp_rat_overlap_pos_iff`, `bbp_left_overlap_bounds`, `bbp_right_overlap_bounds`, `bbp_left_overlap_monotone_identity`, `bbp_left_overlap_monotone`):**
   $1 - \gamma/\theta^2 > 0 \iff \theta^2 > \gamma$; both left overlap $\frac{\theta^2 - s^2}{\theta(\theta + s^2)}$ and right overlap $\frac{\theta^2 - s^2}{\theta(\theta + 1)}$ lie strictly in $(0, 1)$ for $\theta > s > 0$, with left overlap strictly increasing in $\theta$.
4. **Inverse Quadratic Discriminant & Noise-Inflation Supercritical Decay (`bbp_inverse_discriminant_factor`, `bbp_inverse_discriminant_pos_of_supercritical`, `bbp_noise_inflation_reabsorption`):**
   $(\rho - 1 - s^2)^2 - 4 s^2 = (\rho - (1+s)^2)(\rho - (1-s)^2) > 0$ for $\rho > \lambda_+(s^2)$; at fixed saturated task signal power $A > 0$, inflating memorization noise variance $v_2 > v_1 > 0$ while at or above the BBP threshold ($A/v_2 \ge s$, i.e. $\theta \ge s$) strictly lowers $\lambda_{\mathrm{out}}(A/v_2, s^2) < \lambda_{\mathrm{out}}(A/v_1, s^2)$ toward the bulk edge, paired with exact boundary continuity at $\theta = s$ (`bbp_subcritical_sticking_boundary`), while subcritical bulk sticking ($\theta < s$, $\lambda_1 = \lambda_+$) is verified computationally across all 69 subcritical steps of `exact_q_trajectory` (`G10_BBP` theoretical foundation).

---

## 3. Part A Exact-$\mathbb{Q}$ Computational Verification (`verify_p400.py`)

All arithmetic in Part A uses pure `fractions.Fraction` (`0` floating-point numbers):

| Graph Instance | `|V|` | `|E|` | Active Edges | Total Mass | Primal `L^1` Cost | Dual Kantorovich Value | Duality Gap | `<grad phi, c>` | Curl Cost `->` Opt Cost (Drop) | Weighted Dirichlet Pythagoras (`E_grad + E_rot = E_tot`) |
|---|---|---|---|---|---|---|---|---|---|---|
| `path_6` | `6` | `5` | `5` | `7/6` | `25/6` | `25/6` | **`0`** | N/A (acyclic) | N/A | N/A |
| `cycle_6` | `6` | `6` | `6` | `3/2` | `15/4` | `15/4` | **`0`** | **`0`** | `25/4 -> 15/4` (`-5/2`) | `13 + 29/10 = 159/10` |
| `grid_3x3` | `9` | `12` | `12` | `2` | `32/5` | `32/5` | **`0`** | **`0`** | `37/5 -> 32/5` (`-1`) | `12 + 9/4 = 57/4` |
| `bridge_two_cycles` | `8` | `9` | `9` | `2` | `55/6` | `55/6` | **`0`** | **`0`** | `23/2 -> 55/6` (`-7/3`) | `21 + 14/3 = 77/3` |
| `prism_6` | `6` | `9` | `7` | `2` | `23/6` | `23/6` | **`0`** | **`0`** | `29/6 -> 23/6` (`-1`) | `21/2 + 50/27 = 667/54` |

Every active edge across all 5 instances satisfies exact complementary slackness (`phi[u] - phi[v] == sign(f_e)`, i.e. `b · grad tau = -1`).

---

## 4. Part B Exact-$\mathbb{Q}$ BBP Trajectory & Synthetic 149-Step LoRA Benchmark (`G10_BBP`)

### 4.1 Exact-$\mathbb{Q}$ Analytical Trajectory (`T = 150`, `s = 1/2`, `gamma = 1/4`, `lambda_+ = 9/4`)
- Exact gap identity `lambda_out - lambda_+ == (theta - s)^2 / theta`: **exact on `150 / 150` steps**.
- Supercritical left & right overlaps strictly in `(0, 1)`: **exact on all `81 / 81` supercritical steps**.
- Exact rational SNR peak: **step `9`** (`theta = 300/77`, `lambda_bbp = 481429/92400`).
- Exact bulk reabsorption threshold (`theta(t) <= 1/2`): **step `82`** (`81` supercritical steps, `69` subcritical steps).

### 4.2 Synthetic 149-Step LoRA Weight-Delta Overfitting Benchmark (`m = 32, n = 64, gamma = 1/2, r = 3`)
Modeling `wc-spec` R03's 149-step SFT overfitting (where training loss drops monotonically toward `~0.06` while memorization degrades generalization) using zero-dependency `bbp_early_stop.py` (`z_tw=3.5`, `arm_min_signal_fraction=0.08`, `arm_min_bulk_edge_ratio=1.25`, `arm_patience=2`, `stop_rel_drop=0.08`, `stop_patience=3`):

| Benchmark Arm | Seed | Train Loss (`t=1 -> 149`) | `G10_BBP` Armed / Stopped | `t_stop` | `t_peak` (Oracle `t_val*`) | `val_err(t_peak)` vs `val_err(149)` | Peak / Step-149 MSE Ratio | Max `r_BBP` |
|---|---|---|---|---|---|---|---|---|
| `lora_overfit_gaussian` | `40001` | `0.9738 -> 0.0602` (strictly dec.) | **True / True** | **`40`** | **`35`** (`30`) | `0.258010` vs `11.755098` (**`45.6x`** lower) | **`0.021949`** (`< 0.50`) | `3` |
| `lora_overfit_heavy_tail` (`t_6`) | `40002` | `0.9738 -> 0.0602` (strictly dec.) | **True / True** | **`40`** | **`35`** (`29`) | `0.258717` vs `12.005688` (**`46.4x`** lower) | **`0.021550`** (`< 0.50`) | `3` |
| `null_pure_mp_seed1` | `40101` | `0.9738 -> 0.0602` | **False / False** | `None` | `None` (`127`) | N/A | N/A | `0` |
| `null_pure_mp_seed2` | `40102` | `0.9738 -> 0.0602` | **False / False** | `None` | `None` (`107`) | N/A | N/A | `1` |
| `null_pure_mp_seed3` | `40103` | `0.9738 -> 0.0602` | **False / False** | `None` | `None` (`57`) | N/A | N/A | `0` |
| `null_shuffled_spectrum` | `40201` | `0.9738 -> 0.0602` | **False / False** | `None` | `None` (`1`) | N/A | N/A | `1` |
| `null_rank0_memorization` | `40301` | `0.9738 -> 0.0602` | **False / False** | `None` | `None` (`1`) | N/A | N/A | `0` |

### 4.3 Honest Scope Disclosure (`Law 4`) & `wc-spec` Round 05 Integration Readiness
- **Scope Boundary:** The LoRA benchmark above is a **deterministic synthetic rank-3 matrix simulation** (CPU-only, zero GPU runs), designed to validate `G10_BBP` cleanly before live H200 SFT runs. Live `wc-spec` Round 05 deployment should log `torch.linalg.svdvals(delta_W)` per adapter layer into `BBPEarlyStoppingGate.update_from_singular_values(step, svs, m, n)` and verify calibration against real Qwen/LoRA spectra before enabling autonomous halting.
- **Zero-Dependency Export:** `bbp_early_stop.py` imports only Python stdlib (`dataclasses`, `fractions`, `math`, `typing`) and exposes `BBPGateConfig`, `BBPEarlyStoppingGate`, `analyze_spectrum`, `mp_median`, `bbp_exact_q`, `bbp_exact_q_supercritical`, and `bbp_inverse_snr`.

---

## 5. R5 Controls, Mutation Kill Rate & Reproducibility Receipts

- **R5 Adversarial Negative Controls (`24/24` PASS):** All `18/18` preregistered controls (`R5-01`..`R5-18`) plus `6/6` extended controls (`R5-19`..`R5-24` covering Hodge non-orthogonality, Dirichlet Pythagoras failure, exact-Q BBP gap/overlap gate failures, `1e999` JSON float overflow, and non-positive conductance `nu <= 0`) fail closed with their exact expected refusal codes.
- **Mutation Testing (`aletheia mutate` via `test_p400.py`):** `verify_p400.py` **`90/90` killed (`100.0%`)** and `bbp_early_stop.py` **`59/59` killed (`100.0%`)** (`0` survived, `truncated=False`, `null_mutant=passed` on both modules).
- **`3x -I -B` Bit-Identical Parity (`verify_p400.py`):** `-I -B`, `-I -O -B`, and `-I -B -W error` all emit bit-identical canonical JSON (`sha256:0ce66e5bae5a42d8c70a27abac89d61ec3e5c62d993f3cff2ea87dd4ccfa3e24`; host-dependent `wall_s ~18–20s` static / `~116s` with `--live-lean` `--fresh`, `max_rss_kb <= 65 MB` emitted strictly to `stderr`; `--check-report REPORT.md` `PASS`).
- **Live-Lean `results.json` SHA-256:** `9b9721bc640731a25100f03ed0a7c3ee5cfd0239738dcd1b0bf304540c59fbcf` (`KG_A_EXACT_Q=True`, `KG_B_EXACT_Q=True`, `KG_B_BENCHMARK=True`, `KG_R5_CONTROLS=True`, `KG_LEAN_LIVE=True`, `overall_pass=True`).
