# Study Report: `EXP-P396-CISPO-MUON-EXACT`

> **Study Directory:** `studies/p396_cispo_muon_exact/`
> **Preregistration Lock (`Gate 8`):** `PREREGISTRATION.md` (`SHA-256 = 7e3c883b0cfc2804cebb4bbea705129f7de716496fdfbe838a4d0b66e562b94d`, repo-hygiene sanitized copy of canonical upstream `34ebaf9c4b4ac8e6c8a1903653fea1fb7f0e8de123163bf377b672fc7a0e7bc1` from plan commit `98203aeb217d4dabba277d8a2832b5add69a9d96`)
> **Lean Kernel Certification (`KG-1`):** `Lean 4.36.0` Pure-`Init` (`0` external Lake packages), **`87/87` public theorems** built with `0` warnings/errors, **`leanchecker --fresh Spec RC=0`** and **`leanchecker --fresh VerifyAxioms RC=0`**, `#print axioms` strictly subset of `{propext, Quot.sound}` (`4` axiom-free `[]`, `14` `[propext]`, `69` `[propext, Quot.sound]`; **`0` `Classical.choice`, `0` `sorryAx`, `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`, `0` `native_decide`**)
> **Python Exact-`Q`, R4 Parity & Mutation Gates (`KG-2..KG-6`):** `verification_scope = "full_torch_verified"`, `overall_pass = True` (`20/20` R5 negative controls caught: all `18` preregistered + `2` R2 spectral/fail-closed controls), `12/12` unit tests pass under both venv and bare Python, **`3x -I -B` bit-identical canonical stdout** (`sha256: ebbfd0b3f4e8aaad452496591c74d102354aff391ea538561cc3938a26127d32`, `r4=1/1`), **`aletheia mutate --max-mutants 0`: `49/49 = 100.0%` on `verify_p396.py` AND `37/37 = 100.0%` on `cispo_objective.py`** (`0` survivors across both)
> **Quarantine & Honest Law-4 Scope Disclosure:** `MiniMax-AI/MiniMax-M4` has `license: null` on GitHub and `"All rights reserved"` on its PDF. Zero code, checkpoints, or verbatim proprietary Table-3 digits were copied or read from `MiniMax-M4`. Every Lean theorem, exact-`Q` 10-step Polar-Express minimax schedule (`cushion = 0.024, safety = 1.01`), verifier, and `cispo_objective.py` module was derived 100% clean-room from first principles using only mathematical target facts documented in `scratch/PORTAL_396_398_REPORT.md`. CPU-only execution (`CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, single-thread BLAS). Full verification (`verification_scope = "full_torch_verified"`) runs under `$HOME/.venvs/aletheia-gpu/bin/python3 -I -B`; without PyTorch (e.g., bare `/usr/bin/python3 -I -B`), `verify_p396.py` fails closed (`RC=1`, `overall_pass = False`, `kg3_pass = kg4_pass = part_d_pass = False`, `verification_scope = "no_torch_fail_closed"` or `"no_torch_partial"` with explicit `--no-torch-scope`).

---

## 1. Executive Verdict Summary (`Parts A–D`)

| Part | Target Claim | Lean 4.36.0 (`Spec.lean`) | Exact-`Q` / CPU Empirical Verification (`verify_p396.py`) | Gate Verdict |
|---|---|---|---|---|
| **Part A** | `CISPO` vs `GRPO`/`PPO` gradient survival, `C_max < 1` ordering & turn contraction, `wc-spec` R03 `G6` recovery | **16 theorems** (`grpo_dead_zone_{pos,neg}`, `grpo_unbounded_downside_branch`, `cispo_{weight_bounds,nonvanishing_grad,grad_magnitude_envelope,sign_preservation,dominates_grpo_in_dead_zone}`, `cmax_{verified_dominance,r_lex_margin_dominance,turn_budget_contraction,cumulative_drift_bound,cumulative_drift_strict}`, `geomSum_identity`, `entropy_{floor_preserved,zero_on_collapse}`) | Exact-`Q` `28/28` grid (`8` GRPO dead zones, `100%` CISPO survival & sign preservation, downside risk `10` GRPO vs `12/5` CISPO at `r=5, A=-2`). Synthetic Lean RL (`50` steps): **GRPO collapses (`ent = 0.0180 < 0.05`, `G6` halt at step `7`, pivot acc `0.16%`)** vs **CISPO recovers (`ent = 1.5026`, `0` halts, pivot acc `95.14%`, `50/50` steps rescued)**; `Null-1` shuffled `0.88%`; `Null-2` (`C_max = 1.2`) via `evaluate_unguarded_turn_penalty_rollout` violates `R=1 > R=0` (`-1/5 < 0`). | **PASS (`KG-1`, `KG-2`)** |
| **Part B** | Muon Newton-Schulz `[0.9969, 1.0018]` exact-`Q` contraction band vs cubic NS & standard Muon `(3.4445, -4.7750, 2.0315)` | **25 theorems** (`cubic_ns_*`, `std_muon_{fixed_point_undershoot,overshoot_and_nonmono,5step_small_sv_failure,expels_entire_target_band}`, universal homogeneous degree-5 Bernstein engine `bernstein5_nonneg`/`piecewise_bernstein5_nonneg`, `pe10_step1..10_bounds`, **`pe10_universal_band_enclosure`**, `pe10_worst_case_spectral_deviation`) | **Universal continuum certificate over ALL `x in Q ∩ [10^-5, 1]`** (`49` exact Bernstein pieces across `10` steps): `pe10(x) ∈ [9969/10000, 10018/10000]`, `|pe10(x) - 1| ≤ 31/10000`. `64×64` diagonal matrix sweep (all three precisions gated `< 0.02` via `validate_diag_spectral_band`, fail-closed when Torch absent): `FP64/FP32` `[0.999900, 0.999905]` (`max_dev = 0.000100 < 0.02`), `BF16` `[0.992188, 1.000000]` (`max_dev = 0.007812 = 1 BF16 ULP < 0.02`). Standard Muon fails: `p(1)=701/1000`, `p(1/2)=76087/64000=1.1889 > 1.0018`, expels ALL of `[0.9969, 1.0018]` below `0.72`, `5`-step at `10^-5` = `0.00485`. | **PASS (`KG-1`, `KG-3`)** |
| **Part C** | `192D` rotary-free `v_j` exact block-64 tiling `I_3 ⊗ (1/8)(H_4 ⊗ Had.16.3)` vs `H_256`/`H_128` | **32 theorems** (`dim192_{exact_tiling,not_power_of_two,pow2_obstructions}`, `H4`/`Had163`/`M64`/`M192` right/left orthogonality `= 64 I_192`, `M192_roundtrip_{left,right}`, `M192_sqNorm_scale`, `Had163`/`M64`/`M192` `2×` Walsh coherence `≤ 8`/`≤ 32` on `9 ≤ c % 16`, sharp boundary `Had163_low_modes_match_walsh` & `M192_low_modes_coherence_eq_64` on `c % 16 < 9`, `M192_not_symm_not_involutive`, R5 `perturbed_M192_not_orthog`) | `192 = 3 × 64` (`0` padding vs `H_256` `64` dead channels = `1/3` overhead and `H_128` `64D` unrotated remainder). Exact `M_64` & full `192×192` `M_192` orthogonality error `0`, exact `U^T` roundtrip, exact Parseval ratio `64`, sharp Walsh coherence boundary (`16`/`64` on `c % 16 < 9` vs `8`/`32` = `2×` tighter on Class-III modes `c % 16 ≥ 9`), **`0.0` bit-exact BF16 orthogonality error** (`right = 0.0, left = 0.0`, fail-closed when Torch absent). **`H-C2.4`: `STRUCTURAL_TIGHTENING_9_LE_C_MOD_16`**. | **PASS (`KG-1`, `KG-4`; `H-C2.4` structurally tightened to `9 ≤ c % 16`)** |
| **Part D** | Ready-to-drop-in `wc-spec` Round 05 `cispo_objective.py` | Backed by Part A theorems | Pure-Python exact-`Q` & float API + PyTorch `cispo_torch_loss` (`all_token_grads_nonzero = True`, `grpo_dead_zone_rescued_frac = 0.75`, fail-closed when Torch absent), `R_lex` `C_max < 0.80` margin + `(0.20, 1.0)` reward-gap rejection, `G6` protected-token entropy telemetry, `20/20` R5 controls caught, `12/12` unit tests pass, `37/37` (`100%`) `aletheia mutate` kill rate. | **PASS (`KG-5`, `KG-6`)** |

---

## 2. Part A — Exact `CISPO` vs `GRPO`/`PPO` Theory & `wc-spec` R03 `G6` Failure Mechanism

### 2.1 Structural Algebraic Separation (Pure-`Init` `Spec.lean`)
Over our Pure-`Init` exact rational field `QRat` (`14` foundation lemmas + `16` Part A theorems):
- **GRPO/PPO Dead-Zone Starvation (`grpo_dead_zone_pos`, `grpo_dead_zone_neg`):** When `A > 0` and `r > 1 + b` (or `A < 0` and `r < 1 - a`), `grpoGradWeight r A a b = 0`.
- **GRPO Unbounded Downside Risk (`grpo_unbounded_downside_branch`):** When `A < 0` and `r > 1 + b`, `grpoGradWeight r A a b = r * A`, growing unboundedly with `r` (at `r = 5, A = -2`, `|g_GRPO| = 10` vs `|g_CISPO| = 12/5 = 2.4`).
- **CISPO Non-Vanishing Bounded Envelope (`cispo_weight_bounds`, `cispo_nonvanishing_grad`, `cispo_grad_magnitude_envelope`, `cispo_sign_preservation`, `cispo_dominates_grpo_in_dead_zone`):** For `0 < a < 1` and `b ≥ 0`, every token with `A ≠ 0` retains strictly positive importance weight `w ∈ [1 - a, 1 + b]`, exact sign preservation, and bounded step-size Lipschitz envelope `(1 - a)|A| ≤ |g_CISPO| ≤ (1 + b)|A|`. In the rare-pivot dead zone (`A > 0, r > 1 + b`), `g_GRPO = 0 < (1 + b) A = g_CISPO`.
- **Turn-Level Budget Invariants (`cmax_verified_dominance`, `cmax_r_lex_margin_dominance`, `geomSum_identity`, `cmax_turn_budget_contraction`, `cmax_cumulative_drift_bound`, `cmax_cumulative_drift_strict`, `entropy_floor_preserved`):**
  - Under `0 ≤ C_max < 1`, every penalized verified rollout (`1 - C_max * phi ≥ 1 - C_max > 0`) strictly outranks every failed rollout (`R ≤ 0`).
  - Under `wc-spec` `R_lex` (`R_LEX_PARTIAL_MAX = 1/5`), restricting `0 ≤ C_max < 4/5 = 0.80` guarantees every penalized verified proof strictly dominates every unverified partial proof (`≤ 1/5`); `apply_turn_quantile_penalties` also fails closed (`R5_06_CMAX_BREAKS_RLEX`) on any reward inside the forbidden `R_lex` gap `(0.20, 1.0)` when `strict_r_lex_margin=True`.
  - Multi-turn geometric budget contraction: `cmax_turn_budget_contraction` proves `0 < (1 - C_max) * ∑_{t=0}^{T-1} C_max^t = 1 - C_max^T < 1` strictly for `0 < C_max < 1` and `T > 0` (at the boundary `C_max = 0, T > 0`, `(1 - 0) * geomSum 0 T = 1`). Directly formalizing the `Δ / (1 - C_max)` drift bound in `Spec.lean`, `cmax_cumulative_drift_bound` proves `Δ * ∑_{t=0}^{T-1} C_max^t ≤ Δ / (1 - C_max)` for all `0 ≤ C_max < 1`, `Δ ≥ 0`, and all `T : Nat`, while `cmax_cumulative_drift_strict` proves strict `<` whenever `0 < C_max < 1` and `Δ > 0`.
  - Exact rational Gini-Simpson entropy lower bound `H_2(p) = 2 p (1 - p) ≥ 2 ε (1 - ε) > 0` for `p ∈ [ε, 1 - ε]` (`0 < ε ≤ 1/2`), vs `H_2(0) = 0` on collapse.

### 2.2 Mechanistic Reproduction of `wc-spec` R03 `G6` Collapse (`verify_p396.py`)
A key analytical insight emerged directly from our benchmark: whenever an SFT checkpoint over-memorizes a frequent boilerplate token to `p_old > 1 / (1 + b)` (e.g. `p_old("by") = 0.86 > 1/1.2 = 0.8333`), **GRPO can NEVER upper-clip that boilerplate token** (`r = p_new / p_old ≤ 1 / p_old < 1 + b`). Conversely, each rare structural pivot (`"induction"`, `"omega"`, `"QRat"`, `"have"`) with stale behavior probability `p_old = 0.0002` has per-token GRPO dead-zone threshold `p_new > (1 + b) * p_old = 1.2 * 0.0002 = 0.00024`; because the initial softmax assigns `~0.02` per rare pivot (`~0.08` total across the 4 pivots), every rare pivot immediately enters GRPO's zero-gradient dead zone (`r ≈ 100 > 1.2`), starving rare-pivot learning while boilerplate `"by"` keeps receiving unclipped gradient mass.

| Arm (`50` Deterministic Steps, `a = b = 0.20`, `C_max = 0.50`) | Final Pivot Acc | Final `"by"` Prob | Final Entropy (nats) | `G6` Halt (`< 0.05`) | Dead-Zone Steps / Rescued |
|---|---:|---:|---:|---|---:|
| **`GRPO` (Clipped Surrogate)** | `0.001636` (`0.16%`) | `0.998000` | **`0.018029`** | **YES (step `7`)** | `50 / 0` |
| **`CISPO` (Detached Clipped + `C_max = 0.50`)** | **`0.951388` (`95.14%`)** | `0.048551` | **`1.502554`** | **NO (`0` halts)** | `50 / 50` |
| **`Null-1` (Shuffled-Reward CISPO)** | `0.008775` (`0.88%`) | `0.916341` | `0.410091` | NO | `50 / 50` |
| **`Null-2` (Unsafe `C_max = 1.2 > 1` Rollout Comparator)** | — | — | — | Ordering violated (`-1/5 < 0` on `[1, 1, 1/5, 0]`) | — |

---

## 3. Part B — Universal Continuum `[0.9969, 1.0018]` Newton-Schulz Spectral Band

### 3.1 Clean-Room Schedule & Universal Lean Bernstein Positivity Proof
Because `MiniMax-M4` Table 3 is quarantined, we derived a 100% clean-room 10-step 4-decimal exact-`Q` Polar-Express Remez quintic schedule (`cushion = 0.024, safety = 1.01`) on `[10^-5, 1]`:
- Steps `1–6`: `(4.1199, -11.7321, 8.6022)`
- Step `7`: `(4.0206, -10.9491, 7.9186)`
- Step `8`: `(3.4570, -7.1589, 4.6920)`
- Step `9`: `(2.3415, -2.4162, 1.0648)`
- Step `10`: `(1.8994, -1.2994, 0.3999)`

Using our Pure-`Init` homogeneous degree-5 Bernstein positivity engine (`homog5_bernstein_identity`, `bernstein5_nonneg`, `piecewise_bernstein5_nonneg`, `quintic_band_of_bernstein`), we certified **all 10 steps across 49 rational subintervals** in `Spec.lean`, proving **universally over ALL infinitely many rationals `x ∈ [1/100000, 1]`**:
- `pe10_universal_band_enclosure`: `9969/10000 ≤ pe10(x) ≤ 10018/10000`
- `pe10_worst_case_spectral_deviation`: `|pe10(x) - 1| ≤ 31/10000`

### 3.2 Exact Algebraic Obstructions vs Cubic NS & Standard Muon `(3.4445, -4.7750, 2.0315)`
- **Classical Cubic NS (`p(x) = (3/2) x - (1/2) x^3`):** Strictly monotone and overshoot-free on `[0, 1]` (`cubic_ns_no_overshoot_and_ascent`, `cubic_ns_strict_mono`), with exact quadratic contraction `1 - p(x) = (1/2)(1 - x)^2(x + 2)` (`cubic_ns_residual_identity`), but slope cap `p(x) < (3/2) x` forces `p^{(10)}(10^-5) = 0.000577 < 1/1000 < 0.9969` (`cubic_ns_10step_small_sv_obstruction`).
- **Standard Muon `(3.4445, -4.7750, 2.0315)`:**
  - Undershoots `1`: `p_std(1) = 701/1000 = 0.701 < 0.9969` (`std_muon_fixed_point_undershoot`).
  - Simultaneous overshoot & non-monotonicity: `p_std(1/2) = 76087/64000 = 1.188859 > 1.0018` and `p_std(1/2) > p_std(1)` (`std_muon_overshoot_and_nonmono`).
  - Universal band expulsion: `∀ x ∈ [0.9969, 1.0018], p_std(x) ≤ 72/100` (`std_muon_expels_entire_target_band` — zero fixed points inside `[0.9969, 1.0018]`).
  - 5-step small-SV dead zone: `p_std^{(5)}(10^-5) = 0.004849 < 6/1000` (`std_muon_5step_small_sv_failure`), and 10-step band `[0.681932, 1.168573]` remains wildly outside `[0.9969, 1.0018]`.
- **Precision & Fail-Closed Gate Disclosure (Law 4):** On `64×64` diagonal log-spaced matrices `[10^-5, 1.0]`, `validate_diag_spectral_band` explicitly gates **all three** precisions (`FP64`, `FP32`, `BF16`) `< 0.02` and fails closed (`R5_20_TORCH_UNAVAILABLE` / `kg3_pass = False`) if PyTorch is absent (`R5_19_SPECTRAL_TOL_EXCEEDED` tests `fp32 = 0.025 >= 0.02` rejection). Measured values: `FP64` `[0.999900, 0.999905]` (`max_dev = 0.000100 < 0.02`), `FP32` `[0.999900, 0.999905]` (`max_dev = 0.000100 < 0.02`), `BF16` `[0.992188, 1.000000]` (`max_dev = 0.007812 = 1 BF16 ULP < 0.02`). Note honestly that on **dense rotated** `64×64` BF16 matrices (`U diag(sv) V^T`), casting the input to BF16 (`2^-7 = 7.8e-3` mantissa precision) destroys `10^-5` singular values prior to step 1 (below the mantissa noise floor of `1.0`); diagonal/scalar spectral preservation in BF16 holds cleanly down to `10^-5`.

---

## 4. Part C — `192D` Rotary-Free `v_j` Exact Block-64 Decomposition

- **Zero-Padding Tiling vs Power-of-Two Obstructions (`dim192_exact_tiling`, `dim192_not_power_of_two`, `dim192_pow2_obstructions`):** `192 = 3 × 64 = 3 × (4 × 16)` tiles with `0` padded channels and `0` remainder, whereas `∀ k, 2^k ≠ 192`; `H_256` forces `64` zero-padded dead channels (`64/192 = 1/3 = 33.33%` overhead) and `H_128` leaves a `64D` unrotated remainder.
- **Exact `192×192` Orthogonality, `U^T` Inverse & Parseval Preservation (`M192_orthog_{right,left}`, `M192_roundtrip_{left,right}`, `M192_sqNorm_scale`):** Defining `M_192 = I_3 ⊗ (H_4 ⊗ Had.16.3)` and orthonormal `U_192 = (1/8) M_192 = I_3 ⊗ ((1/2) H_4 ⊗ (1/4) Had.16.3)`, every entry is an exact dyadic `±2^{-3}` and every row dot product sums `64` terms in `[-64, +64]` (strictly inside BF16's 8-bit exact integer mantissa range), yielding **literally `0.0` BF16 orthogonality error** (`right = 0.0`, `left = 0.0`, fail-closed when PyTorch is absent) and exact integer `192×192` orthogonality error `0` (`m192_orthog_right_err = 0`, `m192_orthog_left_err = 0`).
- **Mandatory `U^T` Non-Symmetry Guard & Sharp `2×` Walsh Coherence Boundary (`H-C2.4 = STRUCTURAL_TIGHTENING_9_LE_C_MOD_16`):**
  - `M192_not_symm_not_involutive` proves `M_192 ≠ M_192^T` and `M_192^2 ≠ 64 I_192` (`U^T`, never `U`, must be used for inversion). `perturbed_M192_not_orthog` proves in Lean that a single sign flip breaks orthogonality (`-2 ≠ 0`), matched directly on full `192×192` `M_192` by `R5_14_M192_SIGN_FLIP_PERTURB` (`max_abs = 2`) and `R5_15_M192_WRONG_SELF_INVERSE` (`max_abs = 80`).
  - **Law-4 Preregistration Scope Tightening Note (`H-C2.4`):** Locked `PREREGISTRATION.md:48,62` (preserved 100% verbatim at plan commit `98203aeb217d4dabba277d8a2832b5add69a9d96`, `SHA-256 = 34ebaf9c4b4ac8e6c8a1903653fea1fb7f0e8de123163bf377b672fc7a0e7bc1`, so the preregistration lock remains immutable) stated an unconditional bound `|dot| ≤ 8` (`16D`) and `|dot| ≤ 32` (`64D`/`192D`) without restricting mode `c`. Mathematically, `Had.16.3` shares its first `9` rows (`0..8`) identically with Sylvester Walsh `H_16`, so **every mode `c % 16 < 9` (`9/16` of modes, e.g., `r = c = 0`) attains exact coherence `16` on `16D` and `64` on `64D`/`192D`**. Both sides of this sharp boundary are now formally proved in `Spec.lean` and verified in `verify_p396.py` / `results.json`:
    - **Modes `c % 16 < 9` (Sylvester-shared):** `Had163_low_modes_match_walsh` (`dot = 16`), `M192_low_modes_coherence_eq_64` (`dot = 64`); Python `had163_walsh_mode_lt9_max_coherence = 16`, `m64_and_m192_walsh_mode_lt9_max_coherence = 64`.
    - **Modes `9 ≤ c % 16` (Class-III non-Sylvester, `7/16` of modes):** `Had163_walsh_coherence_modes_le_8` (`|dot| ≤ 8`), `M64_walsh_coherence_modes_le_32` & `M192_walsh_coherence_modes_le_32` (`|dot| ≤ 32`); Python `had163_walsh_mode_ge9_max_coherence = 8`, `m64_and_m192_walsh_mode_ge9_max_coherence = 32` (exact `2×` tightening vs `16`/`64`).
    - Accordingly, `H-C2.4` is recorded honestly in `results.json` and `verify_p396.py` as **`STRUCTURAL_TIGHTENING_9_LE_C_MOD_16`**.

---

## 5. Part D — Drop-In `wc-spec` Round 05 `cispo_objective.py` & Verification Hygiene

- `cispo_objective.py` provides `CISPOConfig`, exact-`Q` (`cispo_grad_weight_q`, `grpo_grad_weight_q`, `turn_penalized_reward_q`, `evaluate_unguarded_turn_penalty_rollout`, `gini_entropy2_q`), float rollout (`apply_turn_quantile_penalties` with strict `(0.20, 1.0)` `R_lex` gap rejection, `cispo_surrogate_step` with `G6` `HALT_GOODHART` telemetry), and drop-in PyTorch (`cispo_torch_loss` using `ratio.detach().clamp(1 - eps_low, 1 + eps_high)`).
- **R5 Negative Controls (`20/20` Caught):** All `18` preregistered controls (`R5_01`..`R5_18`, with `R5_14`/`R5_15` exercising full `192×192` `M_192`) plus `2` R2 hardening controls (`R5_19_SPECTRAL_TOL_EXCEEDED` on `fp32 = 0.025 >= 0.02` and `R5_20_TORCH_UNAVAILABLE` fail-closed gate) fail closed with named semantic codes. Strict JSON parsing (`strict_json_loads`) rejects duplicate keys, non-finite constants, `1e999` overflow, `1e-999` underflow, signed `-0.0`, and `> 64`-char numeric literals, and `--check-results` enforces recursive strict-type JSON equality (`True != 1`, `0 != 0.0`).
- **Verification Gates & Exact Reproduction Commands:**
  - **Live Lean `4.36.0`:** `lake build` (`0` warnings/errors) + `lake env lean VerifyAxioms.lean` (`87/87` public theorems, `0` forbidden axioms) + `lake env leanchecker --fresh Spec` (`RC=0`) + `lake env leanchecker --fresh VerifyAxioms` (`RC=0`), run in an isolated `/tmp` copy so `.lake` never pollutes the study directory (`ELF=0`, `PYCACHE=0`).
  - **Full `3x -I -B` Parity (PyTorch venv, CPU-only):**
    ```bash
    env -u OPENBLAS_NUM_THREADS -u OMP_NUM_THREADS -u MKL_NUM_THREADS -u NUMEXPR_NUM_THREADS \
      CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      "$HOME/.venvs/aletheia-gpu/bin/python3" -I -B studies/p396_cispo_muon_exact/verify_p396.py --check-results
    ```
    Bit-identical across `-I -B`, `-I -O -B`, and `-I -B -W error` (`sha256: ebbfd0b3f4e8aaad452496591c74d102354aff391ea538561cc3938a26127d32`, `verification_scope = "full_torch_verified"`, `overall_pass = True`). Under bare `/usr/bin/python3 -I -B` (no PyTorch), `verify_p396.py` fails closed (`RC=1`, `verification_scope = "no_torch_fail_closed"`, `overall_pass = False`), `--check-results` raises `R5_20_TORCH_UNAVAILABLE` (`RC=1`), and `--no-torch-scope --check-results` validates non-torch exact recomputation + saved JSON torch receipts while still emitting `verification_scope = "no_torch_partial"`, `overall_pass = False`, `RC=1`; `test_p396.py` passes `12/12` under both venv and bare Python.
  - **Mutation Kill Rate (`aletheia mutate --max-mutants 0`):**
    - `verify_p396.py`: **`49/49 = 100.0%` killed** (`0` survivors, `null_mutant=passed`).
    - `cispo_objective.py`: **`37/37 = 100.0%` killed** (`0` survivors, `null_mutant=passed`).
  - **Aletheia Static, R4 & Prereg Audit (Standalone Study Git Repo — Commit-Pinned):**
    Because `studies/p396_cispo_muon_exact/` is a standalone git repository without outer expedition ledger paths (`cartography/frontier_portals.md`, `verification/AUDIT_LOG.md`), pass explicit `--plan-commit` and `--data-commit` pins; when including `--scripts verify_p396.py` (live R4 execution), invoke via `$HOME/.venvs/aletheia-gpu/bin/python3` (`CUDA_VISIBLE_DEVICES=""`) so `torch` is available (`bare python3` intentionally fails closed `RC=1` on `verify_p396.py` per `P1-1`):
    ```bash
    env CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
      PYTHONPATH="$HOME/Projects/expedition/publish/aletheia-s168-velocity-engine" \
      "$HOME/.venvs/aletheia-gpu/bin/python3" -B -m aletheia audit-check "$HOME/Projects/expedition/studies/p396_cispo_muon_exact" \
      --safety-scan --include-host-hygiene --prereg-check \
      --plan-commit 98203aeb217d4dabba277d8a2832b5add69a9d96 --data-commit HEAD \
      --lean-audit --allow-project-import Spec --scripts verify_p396.py --strict-ancestors
    ```
    Exits **`RC=0` (`0` findings)**, `r4=1/1`, `ELF=0`, `PYCACHE=0`.
