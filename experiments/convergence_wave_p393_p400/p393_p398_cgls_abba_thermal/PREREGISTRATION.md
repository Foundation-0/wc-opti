# Preregistration: `EXP-P393-P395-CGLS-GRIND-EXACT`

- **Study ID:** `EXP-P393-P395-CGLS-GRIND-EXACT`
- **Directory:** `studies/p393_p395_cgls_grind/`
- **Date (UTC):** `2026-12-03`
- **Execution Envelope:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0` local GPU launches, single-thread BLAS, bounded RAM via `nice -n 10`).
- **Clean-Room & License Quarantine Invariant:** 100% clean-room derivation from first principles. Zero code copied from any of Portal 395's `33` `license: null` repos or `7` `AGPL-3.0` repos, and zero Mathlib imports (`lake-manifest.json` `"packages": []`).

---

## 1. Research Questions & Falsifiable Hypotheses

### Part A — Live Lean `4.36.0` `grind` vs `omega` vs `decide` vs Constructive Pure-`Init` Axiom Tomography (`wc-spec` Round 05 De-Risking)

- **Question:** Under Lean `4.36.0` Pure-`Init` (`0` Mathlib, `0` external packages), which proof tactics among `{omega, decide, grind, constructive}` remain strictly choice-free (`0` `Classical.choice`, `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`, `0` `sorryAx`), and where precisely do axiom leaks (`Classical.choice`, `propext`, `Quot.sound`, etc.) arise across decidable `Nat`/`Int`/`QRat`/algebraic/inductive/structural goals?
- **Preregistered 30-Theorem Diagnostic Suite (`T1`–`T4`):**
  - **`T1` (`Nat`/`Int` Linear & Order — 8 theorems):**
    1. `t1_nat_add_comm_assoc`: `∀ a b c : Nat, a + b + c = c + a + b`
    2. `t1_nat_linear_ineq`: `∀ a b : Nat, a ≤ b → 2 * a + 3 ≤ 2 * b + 5`
    3. `t1_int_linear_cancel`: `∀ x y z : Int, x + y = z → z - y = x`
    4. `t1_int_trichotomy_bound`: `∀ x : Int, 0 ≤ x ∨ x < 0`
    5. `t1_int_abs_nonneg`: `∀ x : Int, 0 ≤ (if x ≥ 0 then x else -x)`
    6. `t1_nat_dec_concrete`: `17 * 23 + 11 = 402 ∧ 100 ≤ 402`
    7. `t1_int_dec_concrete`: `(-13 : Int) * 7 + 100 = 9 ∧ (0 : Int) < 9`
    8. `t1_int_linear_system`: `∀ x y : Int, x + y = 10 → x - y = 4 → x = 7 ∧ y = 3`
  - **`T2` (`QRat` Field/Order, Quadratics, `Div`/`Mod`, Induction, Finite Sums — 10 theorems):**
    9. `t2_int_sq_nonneg`: `∀ x : Int, 0 ≤ x * x`
    10. `t2_int_am_gm_2`: `∀ x y : Int, 2 * x * y ≤ x * x + y * y`
    11. `t2_int_cauchy_2d`: `∀ a b c d : Int, (a * c + b * d) * (a * c + b * d) ≤ (a * a + b * b) * (c * c + d * d)`
    12. `t2_int_schur_2x2`: `∀ a b c x y : Int, 0 < a → 0 ≤ a * c - b * b → 0 ≤ a * (a * x * x + 2 * b * x * y + c * y * y)`
    13. `t2_nat_div_mod_id`: `∀ n d : Nat, d > 0 → d * (n / d) + n % d = n`
    14. `t2_int_emod_nonneg`: `∀ a : Int, 0 ≤ a % 4 ∧ a % 4 < 4`
    15. `t2_qrat_add_comm`: `∀ p q : QRat, qratEq (qratAdd p q) (qratAdd q p)`
    16. `t2_qrat_mul_distrib`: `∀ p q r : QRat, qratEq (qratMul p (qratAdd q r)) (qratAdd (qratMul p q) (qratMul p r))`
    17. `t2_nat_gauss_sum`: `∀ n : Nat, 2 * gaussSum n = n * (n + 1)`
    18. `t2_nat_fin_sum_shift`: `∀ n : Nat, finSum (fun k => k + 1) n = finSum (fun k => k) n + n`
  - **`T3` (Riccati / Algebraic / Orthogonal / CGLS & Drift Identities — 7 theorems):**
    19. `t3_brahmagupta_sq`: `∀ a b c d : Int, (a * a + b * b) * (c * c + d * d) = (a * c - b * d) * (a * c - b * d) + (a * d + b * c) * (a * d + b * c)`
    20. `t3_rank2_det3_zero`: `∀ c1 c2 u1 u2 u3 v1 v2 v3 : Int, det3Rank2 c1 c2 u1 u2 u3 v1 v2 v3 = 0`
    21. `t3_orthog_pythagoras`: `∀ x1 x2 y1 y2 : Int, x1 * y1 + x2 * y2 = 0 → (x1 + y1)*(x1 + y1) + (x2 + y2)*(x2 + y2) = (x1*x1 + x2*x2) + (y1*y1 + y2*y2)`
    22. `t3_cgls_1step_energy_2d`: `∀ r1 r2 q1 q2 : Int, (q1*q1 + q2*q2) * ((r1*r1 + r2*r2) * (q1*q1 + q2*q2) - (r1*q1 + r2*q2)*(r1*q1 + r2*q2)) = ((q1*q1 + q2*q2)*r1 - (r1*q1 + r2*q2)*q1)*((q1*q1 + q2*q2)*r1 - (r1*q1 + r2*q2)*q1) + ((q1*q1 + q2*q2)*r2 - (r1*q1 + r2*q2)*q2)*((q1*q1 + q2*q2)*r2 - (r1*q1 + r2*q2)*q2)`
    23. `t3_cgls_residual_orthog`: `∀ r1 r2 q1 q2 : Int, ((q1*q1 + q2*q2)*r1 - (r1*q1 + r2*q2)*q1)*q1 + ((q1*q1 + q2*q2)*r2 - (r1*q1 + r2*q2)*q2)*q2 = 0`
    24. `t3_mult_thermal_cancel`: `∀ s tA tB : Int, 0 < s → (s * tA) * tB = (s * tB) * tA`
    25. `t3_abba_linear_drift_cancel`: `∀ tA tB d0 m : Int, ((tA + d0) - (tB + (d0 + m))) + ((tA + (d0 + 3 * m)) - (tB + (d0 + 2 * m))) = 2 * (tA - tB)`
  - **`T4` (Structures, Propositions, `Int.decLe` Branching & List Induction — 5 theorems):**
    26. `t4_struct_ext_pair`: `∀ p q : IntPair, p.fst = q.fst → p.snd = q.snd → p = q`
    27. `t4_prop_contrapositive_dec`: `∀ a b : Int, (a ≤ b → a ≤ b + 1) ∧ (¬ (a ≤ b) → b < a)`
    28. `t4_int_decle_clamp_bounds`: `∀ x lo hi : Int, lo ≤ hi → lo ≤ clampDec x lo hi ∧ clampDec x lo hi ≤ hi`
    29. `t4_prop_and_or_distrib`: `∀ P Q R : Prop, P ∧ (Q ∨ R) ↔ (P ∧ Q) ∨ (P ∧ R)`
    30. `t4_list_length_append`: `∀ xs ys : List Int, (xs ++ ys).length = xs.length + ys.length`
- **4 Tested Strategies:** `omega`, `decide`, `grind`, and `constructive` (explicit structural/algebraic/calc/`Int.decLe` proofs).
- **Falsifiable Prediction (`H-A1`):** Every `(theorem, strategy)` cell is evaluated live under Lean `4.36.0`; we measure whether `grind` injects `Classical.choice` on any subset of `T1`–`T4` (either uniformly across all `grind`-solved theorems or selectively on non-ground/classical goals). We commit to reporting the exact empirical matrix without hiding or reclassifying leaks.

### Part B — Pure-`Init` Lean `4.36.0` & Exact-$\mathbb{Q}$ CGLS Residual Monotonicity + Co-Timed Paired-Anchor Thermal Cancellation

- **Hypothesis `H-B1` (Arbitrary-Dimension Exact 1-Step CGLS Monotonicity & Global Optimality):**
  - Over arbitrary-length integer/rational vectors `r, q : List Int` (`r.length = q.length`, `D = normSq q > 0`, `c = dot r q`), the cleared-denominator optimal step `r' = D * r - c * q` satisfies:
    1. Exact orthogonality: `dot r' q = 0`.
    2. Exact cleared-denominator energy drop: `normSq r' = D * (normSq r * D - c * c)`.
    3. General Cauchy-Schwarz: `c * c ≤ normSq r * D`.
    4. Monotonicity: `normSq r' ≤ D * D * normSq r`, with strict decrease `<` iff `c ≠ 0`.
    5. Global optimality over all rational steps `t = t_num / t_den` (`t_den > 0`): `D * normSq (t_den * r - t_num * q) = t_den^2 * (normSq r * D - c^2) + (t_num * D - t_den * c)^2 ≥ t_den^2 * (normSq r * D - c^2)`.
- **Hypothesis `H-B2` (Co-Timed Paired-Anchor Multiplicative & Palindromic ABBA Linear Drift Cancellation):**
  - Under multiplicative thermal scaling `s_k > 0` (`t_A(k) = s_k * T_A`, `t_B(k) = s_k * T_B`, modeling `P398`'s `1.6x` thermal spread):
    1. Co-timed ratio `t_A(k) / t_B(k) = T_A / T_B` is exact-invariant (`0` drift) for every `k` and across multi-trial products.
    2. Sequential unpaired timing with `s_A ≠ s_B` introduces exact distortion factor `s_A / s_B` (falsely reporting up to `1.6x` speedup on an identical `1.0x` kernel).
  - Under additive linear drift `d(k) = d_0 + m * k`:
    1. Interleaved `ABAB` cancels `d_0` but retains residual `-2 * m` per 4-slot block (`-m` per pair).
    2. Palindromic `ABBA` annihilates BOTH `d_0` AND `m` identically (`= 0`) for any number `N` of blocks.
    3. Honest scope boundary: under quadratic drift `d(k) = d_0 + m * k + c * k^2`, 4-slot `ABBA` has exact residual `+4 * c` per block, whereas 8-slot Thue-Morse `ABBABAAB` cancels `d_0`, `m`, and `c` identically (`= 0`).
- **Hypothesis `H-B3` (Exact-$\mathbb{Q}$ Synthetic `1.6x` Thermal Benchmark & `TAU` Ladder):**
  - Using exact `fractions.Fraction` (`0` floats in trust path) across `1.6x` thermal ramps (`s = 1` to `s = 8/5`) in both null (`T_A / T_B = 1`) and true-speedup (`T_A / T_B = 5/4`) regimes:
    - Sequential `A-then-B` violates `self_check` (`|ratio - 1| > 1/20`) on the `1.0x` null regime.
    - Interleaved `ABAB` yields nonzero additive bias under linear drift.
    - Co-timed multiplicative pairing recovers exact `1` and `5/4` (`0` error); palindromic `ABBA` recovers exact additive gap `T_A - T_B` (`0` error) under linear drift.
    - Exact multi-step rational CGLS satisfies orthogonality, energy identity, strict decrease, and global optimality at every step.

---

## 2. Preregistered Kill Gates & Verification Thresholds

1. **`KG-1` (`Spec.lean` Pure-`Init` Axiom Cleanliness):** `lake build` + `lake env lean VerifyAxioms.lean` + `lake env leanchecker --fresh Spec` + `lake env leanchecker --fresh VerifyAxioms` ALL return `RC=0` on Lean `4.36.0` with `0` packages in `lake-manifest.json`, `0` `Classical.choice`, `0` `sorryAx`, `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler` (allowed axioms strictly subset of `{propext, Quot.sound}` — ideally empty `[]`).
2. **`KG-2` (Complete Live `30 × 4 = 120` Tomography Matrix):** All `120` `(theorem, tactic)` probes executed live on Lean `4.36.0` in an isolated quarantined temp workspace (`Spec.lean` remains unpolluted), with exact `#print axioms` and `leanchecker` classification recorded in `results.json`.
3. **`KG-3` (Exact-$\mathbb{Q}$ CGLS & `1.6x` Thermal Benchmark Parity):** Zero floating-point arithmetic in verification logic (`fractions.Fraction` / `int` only), exact `0` residual on all proved identities, and `>= 18` domain-valid R5 negative controls hitting named semantic error codes.
4. **`KG-4` (`3x` R4 Determinism):** `verify_p393_p395.py` produces bit-identical `stdout` and `results.json` across `-I -B`, `-I -O -B`, and `-I -B -W error` (with wall/RSS metrics printed strictly to `stderr`), `0` bare `assert`s, strict JSON (`allow_nan=False`, duplicate-key rejection, `type(x) is int`).
5. **`KG-5` (Mutation & Static Audit Gates):** `aletheia mutate` achieves `100%` kill rate (`0` survived, `0` skipped) on `verify_p393_p395.py` via `test_p393_p395.py`; `aletheia audit-check` passes with `0` findings (`--safety-scan --prereg-check --lean-audit --allow-project-import Spec --strict-ancestors`, `.lake` and `__pycache__` cleaned).
