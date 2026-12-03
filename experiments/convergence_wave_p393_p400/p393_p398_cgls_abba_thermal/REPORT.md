# Study Report: `EXP-P393-P395-CGLS-GRIND-EXACT`

- **Study Directory:** `studies/p393_p395_cgls_grind/`
- **Preregistration Anchor:** `PREREGISTRATION.md` (`sha256: f5f1085db4091938085b1cb1ef64722411671b1dd68f9967cc57f62d1e87c3f1`, git plan commit `a6210e238ccae526fec778a29200f73a58c9bd3d`, locked prior to all `.lean`/`.py` code and data).
- **Lean Toolchain:** `Lean (version 4.36.0, x86_64-unknown-linux-gnu, commit 611c117bfaf7b7ae1cfcf246ce6fba31e8f509e9, Release)` (`lake-manifest.json` `"packages": []`, `0` Mathlib, `0` external dependencies).
- **Execution Envelope:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0` local GPU launches, single-thread BLAS, CPU scheduling priority via `nice -n 10`, peak RSS `~33.6–33.8 MiB` [`34,360–34,624 KiB`] across `3x -I` runs; `PREREGISTRATION.md` stays hash-locked verbatim without modification, where its `L6` `nice -n 10` phrasing refers to CPU scheduling niceness and `L37` `T3` label denotes the 7 preregistered algebraic/orthogonal/CGLS/drift theorems).
- **Clean-Room & License Quarantine:** 100% clean-room derivation from first principles (`0` code copied from Portal 395's `33` `license: null` or `7` `AGPL-3.0` repos).
- **Overall Verdict:** **`PASS`** — **In-script `results.json` gates (`5/5 PASS`):** `KG-1_spec_pure_init_choice_free = True`, `KG-2_live_tomography_120_cells = True`, `KG-3_exact_q_cgls_thermal_r5 = True`, `KG-4_r4_determinism_in_script_hygiene = True`, `KG-5_static_hygiene_and_lean_audit_in_script = True`; **External CLI harness gates (`PASS`, exact commands in `results.json["gate_verification_scope"]` & §4 below):** `KG-4` full `3x -I` on `verify_p393_p395.py --live-lean --check` (`r4=1/1`), `KG-5a` `aletheia mutate --max-mutants 0` (`189/189 = 100.0%`), `KG-5b` `aletheia audit-check --prereg-check --plan-commit ... --data-commit HEAD` (`0` findings).

---

## 1. Executive Summary of Discoveries

### Part A — Lean `4.36.0` Pure-`Init` Tactic × Axiom Tomography (`wc-spec` Round 05 De-Risking)

Live execution of all `30 × 4 = 120` `(theorem, tactic)` cells across `T1`–`T4` on Lean `4.36.0` (`#print axioms` + `leanchecker` certification on every passing subset) established **three actionable kernel-level laws** for strict choice-free Pure-`Init` (`0` `Classical.choice`, `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`):

1. **`grind` Is 100% `Classical.choice`-Tainted (`25/25 = 100%` of solved goals -> `UNSAFE_FOR_CHOICE_FREE_PURE_INIT`):**
   - `grind` solves `25/30` (`83.3%`), including all `7/7` `T3` nonlinear polynomial/CGLS/rank-2 determinant identities via its `CommRing` Groebner-basis module, and fails `5/30` (`4` nonlinear inequalities `t2_int_sq_nonneg`, `t2_int_am_gm_2`, `t2_int_cauchy_2d`, `t2_int_schur_2x2` because `cutsat` abstracts `x^2` linearly, plus `t2_nat_div_mod_id`).
   - **Critical Finding:** Every single `grind` proof — even `True`, `1 + 1 = 2`, `17 * 23 + 11 = 402 ∧ 100 ≤ 402`, and pure polynomial ring identities — unconditionally emits `[propext, Classical.choice, Quot.sound]`. Live kernel proof-term capture (`verify_p393_p395.py` `DiagMechanism.lean` -> `results.json["part_a_lean436_tomography"]["tactic_mechanism_diagnostics"]`) confirms two independent sources: (a) `grind` unconditionally enters via `@Classical.byContradiction` on both `True` (`pp_explicit_sha256: 8adf00af...`) and `1 + 1 = 2` (`pp_explicit_sha256: 4b2c4852...`), and (b) `#print axioms Lean.Grind.CommRing.Stepwise.imp_1eq` depends directly on `[propext, Classical.choice, Quot.sound]`.
   - **Operational Rule for `wc-spec` Round 05:** **Ban `grind` from strict `0`-`Classical.choice` teacher/RL templates.** Permit `grind` *only* under standard 3-axiom `[propext, Classical.choice, Quot.sound]` profiles (never choice-free Pure-`Init`).

2. **`omega` Has a Bifurcated `∧`-Conjunction `Classical.propDecidable` Trap (`6/12` safe vs `6/12` silent `Classical.choice` leak!):**
   - `omega` solves `12/30` (`40.0%`). On `6/12` atomic/disjunctive/conditional goals (`t1_nat_add_comm_assoc`, `t1_nat_linear_ineq`, `t1_int_linear_cancel`, `t1_int_trichotomy_bound`, `t1_int_abs_nonneg`, `t3_abba_linear_drift_cancel`), live `set_option pp.explicit true` capture (`diag_omega_clean`, `pp_explicit_sha256: 1f2bab3d...`) confirms `omega` enters via constructive `@Decidable.byContradiction` with `0` `Classical.propDecidable` terms and stays **100% choice-free** (`[propext, Quot.sound]`).
   - **Unexpected Discovery:** On all `6/12` goals containing a conjunction `P ∧ Q` — even concrete ground arithmetic `17 * 23 + 11 = 402 ∧ 100 ≤ 402`! — `omega` **silently injects `Classical.choice`**. Live `set_option pp.explicit true` capture (`diag_omega_conj_leak`, inner `pp_explicit_sha256: 7c8c1606...`, outer `f542f64a...`) pinpointed the exact mechanism: while `Lean.Omega.Decidable.or_not_not_of_not_and` itself has `[]` axioms, when negating `P ∧ Q`, `omega` invokes `@Lean.Omega.Decidable.or_not_not_of_not_and` with two explicit `(Classical.propDecidable ...)` arguments instead of synthesizing the constructive `Decidable` instances.
   - **Verified Zero-Cost Mitigation (`6/6` Cleared):** Splitting conjunctions *before* calling `omega` (`constructor <;> omega`) eliminated `Classical.choice` on **all `6/6` (`100%`)** leaking goals, returning clean `[propext, Quot.sound]`.

3. **`decide` and Constructive Pure-`Init` Proofs (`ac_rfl` / `Int.decLe` / Structural Induction) Stay Strictly Choice-Free (`0` `Classical.choice` AND `0` `Quot.sound`):**
   - `decide` solves `2/30` closed ground propositions (`t1_nat_dec_concrete`, `t1_int_dec_concrete`) with **literally `[]` (zero axioms)**.
   - Constructive Pure-`Init` proofs in `Spec.lean` solve **`30/30` (`100%`)** of Part A (plus `54` algebraic, CGLS, and thermal-cancellation theorems = **`84/84` total theorems in `Spec.lean`**) with **`9` zero-axiom (`[]`) + `75` `[propext]`-only**, **`0` `Classical.choice`**, **`0` `Quot.sound`**, **`0` `sorryAx`**, `lake build RC=0`, `lean -DwarningAsError=true RC=0`, `leanchecker --fresh Spec RC=0`, and `leanchecker --fresh VerifyAxioms RC=0`.

---

## 2. Complete Lean `4.36.0` Tactic × Axiom Compatibility Matrix (`30 × 4 = 120` Live Cells)

| Strategy | Passed / 30 | Choice-Free Pass | `Classical.choice` Leaks | Zero-Axiom (`[]`) Pass | `leanchecker` RC | Verdict for Strict `0`-Choice Pure-`Init` |
|---|---:|---:|---:|---:|---:|---|
| **`constructive`** (`Spec.lean`) | **30 / 30** | **30** | **0** | **6** (`9/84` total) | `0` | **`SAFE_CHOICE_FREE_PURE_INIT`** (`<= [propext]`) |
| **`decide`** | **2 / 30** | **2** | **0** | **2** | `0` | **`SAFE_ZERO_AXIOMS`** (`[]`, closed decidable goals) |
| **`omega`** (bare) | **12 / 30** | **6** | **6** (all `∧` goals) | **0** | `0` | **`UNSAFE_UNLESS_AND_SPLIT`** (`constructor <;> omega` -> `0/6` leaks!) |
| **`grind`** | **25 / 30** | **0** | **25 (100%)** | **0** | `0` | **`UNSAFE_FOR_CHOICE_FREE_PURE_INIT`** (always injects `Classical.choice`) |

### Per-Theorem Live `#print axioms` Matrix

| Tier | Theorem | `omega` (bare) | `decide` | `grind` | `constructive` (`Spec.lean`) |
|---|---|---|---|---|---|
| `T1` | `t1_nat_add_comm_assoc` | `[propext, Quot.sound]` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T1` | `t1_nat_linear_ineq` | `[propext, Quot.sound]` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[]` |
| `T1` | `t1_int_linear_cancel` | `[propext, Quot.sound]` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T1` | `t1_int_trichotomy_bound` | `[propext, Quot.sound]` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T1` | `t1_int_abs_nonneg` | `[propext, Quot.sound]` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T1` | `t1_nat_dec_concrete` | `[propext, Classical.choice, Quot.sound]`* | `[]` | `[propext, Classical.choice, Quot.sound]` | `[]` |
| `T1` | `t1_int_dec_concrete` | `[propext, Classical.choice, Quot.sound]`* | `[]` | `[propext, Classical.choice, Quot.sound]` | `[]` |
| `T1` | `t1_int_linear_system` | `[propext, Classical.choice, Quot.sound]`* | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T2` | `t2_int_sq_nonneg` | `FAIL` | `FAIL` | `FAIL` | `[propext]` |
| `T2` | `t2_int_am_gm_2` | `FAIL` | `FAIL` | `FAIL` | `[propext]` |
| `T2` | `t2_int_cauchy_2d` | `FAIL` | `FAIL` | `FAIL` | `[propext]` |
| `T2` | `t2_int_schur_2x2` | `FAIL` | `FAIL` | `FAIL` | `[propext]` |
| `T2` | `t2_nat_div_mod_id` | `FAIL` | `FAIL` | `FAIL` | `[propext]` |
| `T2` | `t2_int_emod_nonneg` | `[propext, Classical.choice, Quot.sound]`* | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T2` | `t2_qrat_add_comm` | `FAIL` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T2` | `t2_qrat_mul_distrib` | `FAIL` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T2` | `t2_nat_gauss_sum` | `FAIL` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T2` | `t2_nat_fin_sum_shift` | `FAIL` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[]` |
| `T3` | `t3_brahmagupta_sq` | `FAIL` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T3` | `t3_rank2_det3_zero` | `FAIL` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T3` | `t3_orthog_pythagoras` | `FAIL` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T3` | `t3_cgls_1step_energy_2d` | `FAIL` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T3` | `t3_cgls_residual_orthog` | `FAIL` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T3` | `t3_mult_thermal_cancel` | `FAIL` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T3` | `t3_abba_linear_drift_cancel` | `[propext, Quot.sound]` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T4` | `t4_struct_ext_pair` | `FAIL` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[]` |
| `T4` | `t4_prop_contrapositive_dec` | `[propext, Classical.choice, Quot.sound]`* | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T4` | `t4_int_decle_clamp_bounds` | `[propext, Classical.choice, Quot.sound]`* | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |
| `T4` | `t4_prop_and_or_distrib` | `FAIL` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[]` |
| `T4` | `t4_list_length_append` | `FAIL` | `FAIL` | `[propext, Classical.choice, Quot.sound]` | `[propext]` |

*\*All `6` asterisked `omega` conjunction leaks cleared to `[propext, Quot.sound]` (`0` `Classical.choice`) by `constructor <;> omega`.*

---

## 3. Part B — Pure-`Init` Lean `4.36.0` & Exact-$\mathbb{Q}$ CGLS Monotonicity and Co-Timed Thermal Cancellation

### 3.1 Arbitrary-Dimension Exact CGLS Monotonicity & Global Optimality (`Spec.lean` §3)

Formalized in Pure-`Init` Lean `4.36.0` over arbitrary-length integer vectors `r, q : List Int` (`r.length = q.length`, `D = normSq q`, `c = dot r q`, cleared-denominator residual `r' = D·r - c·q`, `0` `Classical.choice`):

- `Spec.cgls_cleared_residual_orthog`: `dot (cglsStepResidual r q) q = 0`
- `Spec.cgls_cleared_energy_identity`: `normSq (cglsStepResidual r q) = D * (normSq r * D - c * c)`
- `Spec.cgls_cauchy_schwarz_general`: `c * c ≤ normSq r * D`
- `Spec.cgls_energy_monotone`: `normSq (cglsStepResidual r q) ≤ D * D * normSq r`
- `Spec.cgls_energy_strict_decrease_iff`: `0 < D → (normSq (cglsStepResidual r q) < D * D * normSq r ↔ c ≠ 0)`
- `Spec.cgls_step_excess_identity`, `Spec.cgls_optimal_step_global_min`, `Spec.cgls_optimal_step_unique_min`: For *every* rational step `t = tNum / tDen`,
  `D * ||tDen·r - tNum·q||^2 = tDen^2 * (D·||r||^2 - c^2) + (tNum·D - tDen·c)^2 ≥ tDen^2 * (D·||r||^2 - c^2)`,
  with equality iff `tNum * D = tDen * c` (proving global optimality and uniqueness).
- `Spec.cgls_kstep_monotone`: Induction across any finite sequence of nonzero search images `qs`, certifying non-increasing rational residual energy across $k$ steps.

**Exact-$\mathbb{Q}$ Multi-Step Verification (`verify_p393_p395.py`):** On the ill-conditioned $5 \times 3$ Vandermonde least-squares system (`b = [2, 7, 15, 30, 48]`), exact `Fraction` CGLS converges to exact normal-equation zero (`||A^T r||^2 = 0/1`) in `3` iterations (`||r||^2`: `3482/1` $\to$ `1579254911/185693258` $\to$ `19905230419811/7287806546417` $\to$ `32/35`), with `orth_dot = 0/1`, `excess = 0/1`, and strict excess verified against `4` exact perturbed steps at every iteration.

### 3.2 Co-Timed Paired-Anchor Multiplicative, Palindromic ABBA Linear, & Thue-Morse Quadratic Cancellation (`Spec.lean` §5)

Formalized in Pure-`Init` Lean `4.36.0` (`0` `Classical.choice`, `0` `Quot.sound`):
- `Spec.cotimed_mult_ratio_exact` & `Spec.cotimed_mult_trial_prod_exact`: Under any positive thermal/clock scaling sequence `s_0, ..., s_{k-1} > 0`, every co-timed paired ratio `(s_i * T_A) / (s_i * T_B)` equals `T_A / T_B` identically (`0` drift), and their product equals `(T_A / T_B)^k`.
- `Spec.unpaired_sequential_mult_bias`: Sequential unpaired timing (`s_A ≠ s_B`, `T_A > 0, T_B > 0`) strictly distorts the ratio (`(s_A * T_A) * T_B ≠ (s_B * T_B) * T_A`).
- `Spec.abab_block_linear_residual`: Interleaved `ABAB` cancels `d_0` but leaks `-2 * m` per 4-slot block (`-m` per pair).
- `Spec.abba_block_linear_exact_cancel` & `Spec.abba_nblocks_linear_exact_cancel`: Palindromic `ABBA` annihilates both `d_0` and `m` identically across any number `N` of blocks starting at any slot `k_0`.
- `Spec.abba_block_quad_residual` & `Spec.thue_morse_8_quad_exact_cancel` (**Honest Law-4 Scope Boundary**): Under quadratic drift `d_0 + m·k + c·k^2`, 4-slot `ABBA` cancels `d_0, m, k_0` but retains exact curvature residual `+4 * c` per block (`+2 * c` per pair), whereas 8-slot Thue-Morse `ABBABAAB` annihilates `d_0`, `m`, and `c` identically (`= 0`).

**Exact-$\mathbb{Q}$ Synthetic `1.6x` Thermal-Drift Benchmark (`s_k = (25 + k) / 25`, `k = 0..15`, `1.00x` $\to$ `1.60x`, `d_0 = 10`, `m = 3/2`, `c = 1/4`):**

| Protocol / Metric | Null Regime (`T_A = 100, T_B = 100`, true ratio `1/1`, diff `0/1`) | Speedup Regime (`T_A = 125, T_B = 100`, true ratio `5/4`, diff `25/1`) |
|---|---|---|
| **Sequential `A-then-B` (mult. ratio)** | `57/73` (`err = 16/73 ≈ 21.9%`, **FAILS `self_check`**; bogus `1.28x` speedup!) | `285/292` (`err = 20/73 ≈ 27.4%`; **INVERTS WINNER `< 1.0`**!) |
| **Co-Timed Paired Anchor (mult. max err)** | **`0/1` (EXACT `1/1`)** | **`0/1` (EXACT `5/4`)** |
| **Sequential `A-then-B` (linear additive bias)** | `-12/1` | `-12/1` |
| **Interleaved `ABAB` (linear additive bias)** | `-3/2` (`= -m`) | `-3/2` (`= -m`) |
| **Palindromic `ABBA` (linear additive bias)** | **`0/1` (EXACT)** | **`0/1` (EXACT)** |
| **Palindromic `ABBA` (quadratic additive bias)** | `1/2` (`= +2c`, exact Law-4 boundary) | `1/2` (`= +2c`, exact Law-4 boundary) |
| **Thue-Morse `ABBABAAB` (quadratic additive bias)** | **`0/1` (EXACT)** | **`0/1` (EXACT)** |

- **Measured Self-Check & `ABAB` Gate Closure (`verify_p393_p395.py`):** In `results.json["part_b_thermal_16x_benchmark"]`, the measured sequential null ratio (`57/73`) is directly rejected by `check_self_check_ratio` with `SELF_CHECK_DRIFT_EXCEEDED` (`seq_null_self_check_rejected.rejected = True`), the measured co-timed null ratio (`1/1`) passes `check_self_check_ratio`, and `abab_lin_bias == -slope_m` (`-3/2`) is explicitly gated in `certify_thermal_cancellation` and `KG-3`.
- **Lexicographic `TAU` Ladder (`P393`):** Complete slow solver (`10/10`, `speedup = 1/100`) scores `1/101 > 0`, strictly outranking partial fast solver (`9/10`, `speedup = 1000/1`) at `-5006/1001 < -5`.

---

## 4. Verification, Mutation & Hygiene Gates

- **Live Lean `4.36.0` & Kernel Certification (`KG-1`, `KG-2` — In-Script `results.json`):** `Spec.lean` + `VerifyAxioms.lean` (`84/84` theorems, 1-to-1 ordered match, comment-aware statement parity verified across `30/30` Part-A theorems + `6/6` mitigation + `10/10` prelude blocks, `0` external `lakefile.toml` / `lake-manifest.json` deps) built and checked inside an isolated temporary Lake workspace (`0` `.lake/` artifacts left on disk): `lake build RC=0`, `lean -DwarningAsError=true Spec.lean RC=0`, `leanchecker --fresh Spec RC=0`, `leanchecker --fresh VerifyAxioms RC=0`, `0` `Classical.choice`, `0` `Quot.sound`, `0` `sorryAx`, plus live `DiagMechanism.lean` capture of all `6/6` tactic-mechanism witnesses (`True`, `1+1=2`, `imp_1eq`, `or_not_not_of_not_and`, clean `omega` `Decidable.byContradiction`, leaking `omega` `Classical.propDecidable` x2).
- **R5 Negative Controls (`KG-3` — In-Script `results.json`):** `20/20` domain-valid semantic negative controls (`R5-01`..`R5-20`, `>= 18` preregistered; `R5-06` directly tests measured `57/73`) rejected with exact expected semantic error codes.
- **In-Script `KG-4` & `KG-5` Hygiene (`results.json`):** `verify_p393_p395.py` directly verifies AST `bare_assert_count = 0`, `float_literal_count = 0`, live `3x -I` bit-identical `test_p393_p395.py` (`sha256: 18ae45cb38c7a1eaf1eaee465a30dcb0a087b76a373939dde519cb33eab9fbca`), and recursive `followlinks=False` workspace hygiene (`lake_dir_count = 0`, `pycache_count = 0`, `elf_count = 0`, `symlink_count = 0`, `crlf_count = 0`, `host_path_leak_count = 0`, `forbidden_lean_keyword_count = 0`).
- **External CLI Gate `KG-4` (`3x -I` R4 Determinism on `verify_p393_p395.py`):** Verified bit-identical across `-I -B`, `-I -O -B`, and `-I -B -W error` (both `--live-lean --check` and default `--check`, `stdout sha256: 619c39c817e2b9d5dc6ee1fb8453698e814ff9ee8a6ad6b43cc8d3b8f8be83e4`, matching `results.json` byte-for-byte, `r4=1/1`, RSS/wall strictly to `stderr`):
  - `for flags in '-I -B' '-I -O -B' '-I -B -W error'; do CUDA_VISIBLE_DEVICES='' python3 $flags verify_p393_p395.py --live-lean --check; done`
- **External CLI Gate `KG-5a` (`aletheia mutate --max-mutants 0`):** **`189/189` (`100.0%`) killed**, `0` survived, `0` skipped, `0` truncated (`truncated=false`, `null_mutant=passed`) on `verify_p393_p395.py` via `test_p393_p395.py`:
  - `PYTHONPATH=$HOME/Projects/expedition/publish/aletheia-s168-velocity-engine python3 -B -m aletheia mutate verify_p393_p395.py --work-root . --test-cmd 'python3 -I -B test_p393_p395.py' --workers 4 --max-mutants 0 --json`
- **External CLI Gate `KG-5b` (`aletheia audit-check`):** Verified **`PASS` (`0` findings, `r4=1/1`, `ELF=0`, `PYCACHE=0`)** using explicit preregistration commit pins (`--plan-commit` and `--data-commit`, with `--include-host-hygiene` as an additive superset check on top of the preregistered flags):
  - `PYTHONPATH=$HOME/Projects/expedition/publish/aletheia-s168-velocity-engine python3 -B -m aletheia audit-check . --safety-scan --include-host-hygiene --prereg-check --plan-commit a6210e238ccae526fec778a29200f73a58c9bd3d --data-commit HEAD --lean-audit --allow-project-import Spec --strict-ancestors --scripts verify_p393_p395.py --timeout 300 --json`
- **Artifacts:** `PREREGISTRATION.md` (`sha256: f5f1085db4091938085b1cb1ef64722411671b1dd68f9967cc57f62d1e87c3f1`, untouched), `lean-toolchain`, `lakefile.toml`, `lake-manifest.json`, `Spec.lean`, `VerifyAxioms.lean`, `verify_p393_p395.py`, `test_p393_p395.py`, `results.json` (`sha256: 619c39c817e2b9d5dc6ee1fb8453698e814ff9ee8a6ad6b43cc8d3b8f8be83e4`), `REPORT.md`.
