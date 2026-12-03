# Preregistration: `EXP-P396-CISPO-MUON-EXACT`

> **Study Directory:** `studies/p396_cispo_muon_exact/`
> **Toolchain Pin:** `leanprover/lean4:v4.36.0` (Pure-`Init`, `0` external Lake packages), CPU-only (`CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, single-thread BLAS).
> **Quarantine & Clean-Room Declaration (`Law 3` / `Clean-Room Policy`):** `MiniMax-AI/MiniMax-M4` has `license: null` on GitHub and `"All rights reserved"` on its PDF. Zero source code, checkpoints, or verbatim proprietary tables from `MiniMax-M4` are copied or read. All mathematical facts cited from Portal 396 come strictly from `scratch/PORTAL_396_398_REPORT.md` (target spectral band `[0.9969, 1.0018]` on `[10^-5, 1.0]`, `CISPO` detached clipped ratio + `C_max < 1` turn/token quantile penalty, `192D` rotary-free value dimension `v_j`), and every Lean theorem, exact-`Q` polynomial schedule, and Python verifier is derived 100% clean-room from first principles (including our clean-room 10-step Polar-Express Remez quintic schedule on `[10^-5, 1.0]`).

---

## 1. Falsifiable Hypotheses & Pre-Committed Quantitative Claims

### Part A — Exact `CISPO` vs `GRPO`/`PPO` Gradient-Survival & Anti-Collapse Theory
- **H-A1 (GRPO/PPO Rare-Token Dead-Zone & Downside Risk):** Formalize exact rational surrogate gradient weights `grpoGradWeight(r, A, a, b)` and `cispoGradWeight(r, A, a, b)` over Pure-`Init` `QRat`. Prove universally:
  1. For `A > 0` and `r > 1 + b`, `grpoGradWeight = 0` (starving rare structural proof tokens).
  2. For `A < 0` and `r < 1 - a`, `grpoGradWeight = 0`.
  3. For `A < 0` and `r > 1 + b`, `|grpoGradWeight| = r * |A|` is unbounded in `r`.
- **H-A2 (CISPO Non-Vanishing Bounded-Gradient Envelope):** For `0 < a < 1` and `b >= 0`, prove universally that `1 - a <= cispoWeight(r, a, b) <= 1 + b`, `cispoWeight > 0`, `A != 0 -> cispoGradWeight != 0`, `(1 - a)|A| <= |cispoGradWeight| <= (1 + b)|A|`, sign preservation, and strict dominance over GRPO in the rare-pivot dead zone (`grpoGradWeight = 0 < (1 + b) * A = cispoGradWeight`).
- **H-A3 (Turn-Level Budget Contraction & `C_max < 1` Ordering Invariant):**
  1. Prove universally that for `0 <= C_max < 1` and excess fraction `phi in [0, 1]`, any verified rollout (`R = 1`) retains penalized reward `1 - C_max * phi >= 1 - C_max > 0`, strictly dominating every failed rollout (`R <= 0`).
  2. Prove `wc-spec` `R_lex` compatibility: for `0 <= C_max < 4/5`, every penalized verified rollout strictly dominates every partial unverified rollout (`R_partial <= 1/5`).
  3. Prove exact finite geometric multi-turn contraction: `(1 - C_max) * sum_{t=0}^{T-1} C_max^t = 1 - C_max^T < 1`, bounding cumulative `T`-turn drift by `Delta / (1 - C_max)`.
  4. Prove exact rational Gini-Simpson entropy-floor preservation `H_2(p) = 2 p (1 - p) >= 2 eps (1 - eps) > 0` for `p in [eps, 1 - eps]`.
- **H-A4 (Deterministic Synthetic Lean-Proof Toy RL Benchmark — `wc-spec` R03 `G6` Mode):**
  - On a fixed-seed deterministic `8`-token Lean-proof vocabulary (`4` rare structural pivots `{"induction", "omega", "QRat", "have"}` initialized at low post-SFT mass `~0.08`, `4` boilerplate tokens `{"by", "simp", "rfl", "exact"}` at `~0.92`) in an off-policy stale-rollout regime (`r_rare > 1 + eps_high`, `r_boiler ~ 1.0`, `50` steps):
    - `GRPO` (`eps_low = eps_high = 0.2`) collapses protected-token entropy below the `wc-spec` `G6` floor (`< 0.05` nats) and fails to recover rare pivot probability (`< 0.15`).
    - `CISPO` (`a = b = 0.2`, `C_max = 0.5 < 1`) preserves protected-token entropy strictly above the `G6` floor (`>= 0.25` nats, `0` `G6` halts) and recovers rare pivot accuracy (`>= 0.85`).
    - Matched `Null-1` (shuffled/zero-signal rewards under CISPO) fails to recover rare pivot accuracy (`<= 0.25`), confirming reward dependence.
    - Negative control `Null-2` (`C_max = 1.2 > 1`) violates verified-over-failed ordering (`R_ver_penalized < 0 = R_fail`).

### Part B — Muon Newton-Schulz Spectral Contraction Band (`[0.9969, 1.0018]` Exact-`Q` Certificate)
- **H-B1 (Cubic NS Monotonicity & Small-SV Obstruction):** Prove universally in Pure-`Init` Lean 4.36.0 over `QRat` that `p_cubic(x) = (3/2) x - (1/2) x^3` satisfies `1 - p_cubic(x) = (1/2)(1 - x)^2 (x + 2)`, `x <= p_cubic(x) <= 1` on `[0, 1]`, strict monotonicity on `[0, 1]`, and `p_cubic(x) < (3/2) x` on `(0, 1]`, implying `p_cubic^{(10)}(1/100000) < 1/1000 < 9969/10000`.
- **H-B2 (Standard Muon `(3.4445, -4.7750, 2.0315)` Overshoot, Non-Monotonicity & Band-Expulsion Obstruction):** Prove universally in Pure-`Init` Lean 4.36.0:
  1. `p_std(1) = 701/1000 < 9969/10000` (fixed-point failure at `1`).
  2. `p_std(1/2) = 76087/64000 > 10018/10000` and `p_std(1/2) > p_std(1)` (simultaneous spectral overshoot and non-monotonicity obstruction).
  3. `p_std^{(5)}(1/100000) < 6/1000 < 9969/10000` (small-SV dead zone after 5 steps).
  4. Universal band expulsion: `∀ x : QRat, 9969/10000 <= x <= 10018/10000 -> p_std(x) <= 72/100 < 9969/10000` (zero fixed points in `[0.9969, 1.0018]`).
- **H-B3 (Universal Continuum 10-Step Clean-Room Polar-Express Band Certificate):** Prove a generic Pure-`Init` Lean 4.36.0 degree-5 Bernstein positivity engine (`bernstein5_nonneg`, `piecewise_bernstein5_bounds`) and apply it across all 10 steps of our clean-room 4-decimal Polar-Express schedule (`cushion = 0.024, safety = 1.01`) to prove universally over ALL rationals `x in [1/100000, 1]`:
  `9969/10000 <= pe10(x) <= 10018/10000` (worst-case spectral deviation `|pe10(x) - 1| <= 31/10000`), and cross-check `64x64` diagonal FP64/FP32/BF16 spectral error `< 0.02` in Python (with explicit Law-4 disclosure of dense-matrix BF16 mantissa-floor interaction at `10^-5`).

### Part C — `192D` Rotary-Free `v_j` Exact Block-64 Decomposition (`I_3 ⊗ (1/8)(H_4 ⊗ Had.16.3)`)
- **H-C1 (Zero-Padding Exact Tiling & Power-of-Two Obstruction):** Prove in Pure-`Init` Lean 4.36.0:
  1. `192 = 3 * 64`, `192 % 64 = 0`, `192 = 3 * (4 * 16)`.
  2. `∀ k : Nat, 2 ^ k != 192` (no single power-of-two Hadamard `H_{2^k}` fits `192D`).
  3. `H_256` forces `256 - 192 = 64` dead padded channels (`64/192 = 1/3 = 33.33%` overhead); `H_128` leaves `192 - 128 = 64` unrotated remainder channels.
- **H-C2 (Exact `192x192` Orthogonality, `U^T` Inverse, Parseval Norm & `2x` Walsh Coherence):** Prove in Pure-`Init` Lean 4.36.0 for `M_192 = I_3 ⊗ (H_4 ⊗ Had.16.3)` (orthonormal `U_192 = (1/8) M_192 = I_3 ⊗ ((1/2) H_4 ⊗ (1/4) Had.16.3)`):
  1. `M_192 M_192^T = 64 I_192` and `M_192^T M_192 = 64 I_192`.
  2. Exact `U^T` roundtrip on arbitrary `x : Fin 192 -> Int` (`M_192^T (M_192 x) = 64 x` and `M_192 (M_192^T x) = 64 x`) and exact Parseval norm scaling `sqNorm (M_192 x) = 64 * sqNorm x`.
  3. Exact non-symmetry & non-involutivity (`M_192 != M_192^T`, `M_192^2 != 64 I_192`), proving `U^T` (not `U`) is mandatory for exact inversion.
  4. Exact `2x` tighter Walsh cross-coherence: `|dot (Had.16.3 r) (H_16 c)| <= 8` (vs `16`), `|dot (M_64 r) (H_64 c)| <= 32` (vs `64`), and `|dot (M_192 r) ((I_3 ⊗ H_64) c)| <= 32` (vs `64`).
  5. Exact Python BF16 matrix verification: `max |U_192 U_192^T - I_192| == 0.0` and `max |U_192^T U_192 - I_192| == 0.0` (exact dyadic `±1/8` entries with partial sums in `[-64, 64]`).

### Part D — Ready-to-Drop-In `wc-spec` Round 05 `cispo_objective.py`
- **H-D1:** Deliver a standalone, zero-mandatory-dependency, PyTorch-compatible `cispo_objective.py` implementing `CISPOConfig`, exact-`Q` & float/PyTorch CISPO surrogate losses, P396 turn+token quantile penalties (`C_max < 1` and `R_lex` `< 0.80` margin guard), and `G6` protected-token entropy telemetry, verified by `test_p396.py` and `verify_p396.py`.

---

## 2. Pre-Committed Kill Gates & Verification Thresholds

The study **FAILS (KILL)** if ANY of the following gates fails:
1. **KG-1 (Pure-`Init` Lean 4.36.0 Kernel & Axiom Purity):** `lake build` and `leanchecker --fresh` MUST exit `RC=0` with `0` packages in `lakefile.toml`/`lake-manifest.json`; `#print axioms` for EVERY public theorem in `Spec.lean` MUST be strictly a subset of `{propext, Quot.sound}` (`0` `sorryAx`, `0` `Classical.choice`, `0` `Lean.ofReduceBool`, `0` `Lean.trustCompiler`).
2. **KG-2 (Part A CISPO vs GRPO Separation):** `grpo_final_entropy < 0.05`, `cispo_final_entropy >= 0.25`, `cispo_final_pivot_acc >= 0.85`, `grpo_final_pivot_acc < 0.15`, `null1_shuffled_pivot_acc <= 0.25`, `null2_cmax_gt_1_ordering_violated == True`, and `100%` exact-`Q` gradient-envelope & `C_max` checks pass.
3. **KG-3 (Part B Exact-`Q` & BF16 Spectral Band):** Universal Lean enclosure `pe10([10^-5, 1]) subset [0.9969, 1.0018]` passes; Python exact-`Q` Bernstein certificate check passes on all 10 steps; `64x64` diagonal `FP64`, `FP32`, and `BF16` max spectral error `< 0.02`; standard Muon `(3.4445, -4.7750, 2.0315)` exhibits verified overshoot `> 1.18`, non-monotonicity, and `5`-step small-SV failure `< 0.01`.
4. **KG-4 (Part C `192D` Exact Orthogonality & `2x` Coherence):** Lean `M_192` orthogonality, roundtrip, Parseval, `2x` Walsh coherence, and `H_256`/`H_128` obstruction theorems pass; Python exact-`Q` and BF16 orthogonality error equals `0.0` exactly (`0` ULP).
5. **KG-5 (R4 Determinism, R5 Negative Controls & Mutation Kill Rate):**
   - `3x -I -B` (`-I -B`, `-I -O -B`, `-I -B -W error`) bit-identical canonical JSON stdout on `verify_p396.py` (`r4=1/1`), single-thread BLAS, RSS/wall to `stderr`, `0` bare `assert`s, strict `type(x) is int`, `allow_nan=False`, `object_pairs_hook`.
   - `>= 15` (target `18`) domain-valid R5 negative controls all rejected with named semantic error codes (covering Part A CISPO/GRPO/C_max/entropy guards, Part B NS/Bernstein guards, Part C `192D`/Had.16.3 perturbation guards, Part D `cispo_objective.py` guards, and strict JSON/prereg guards).
   - `aletheia mutate` achieves `100.0%` kill rate on `verify_p396.py` (`0` surviving mutants).
6. **KG-6 (Aletheia Static Audit & Hygiene):** `aletheia audit-check` with `--safety-scan --prereg-check --lean-audit --allow-project-import Spec --scripts verify_p396.py --strict-ancestors` exits `RC=0` with `0` findings (`ELF=0`, `PYCACHE=0`, `.lake` cleaned post-verification).

---

## 3. Pre-Committed R5 Negative Control Registry (18 Controls)

1. `R5_01_CISPO_A_ZERO`: Reject `a = 0` (`a` must satisfy `0 < a < 1`).
2. `R5_02_CISPO_A_ONE`: Reject `a = 1` (would allow zero weight `1 - a = 0`, reopening dead zone).
3. `R5_03_CISPO_B_NEG`: Reject `b < 0` (`b` must satisfy `b >= 0`).
4. `R5_04_CISPO_NONPOS_RATIO`: Reject `ratio <= 0` in exact-`Q` CISPO/GRPO evaluation.
5. `R5_05_CMAX_GE_ONE`: Reject `C_max >= 1` (`C_max = 1` or `1.2` breaks verified-over-failed dominance).
6. `R5_06_CMAX_BREAKS_RLEX`: Reject `C_max >= 0.80` when `strict_r_lex_margin=True` (`1 - C_max <= 0.20` breaks `R_lex` dominance).
7. `R5_07_TURN_EXCESS_OUT_OF_RANGE`: Reject excess fraction `phi < 0` or `phi > 1`.
8. `R5_08_G6_ENTROPY_COLLAPSE`: Detect `protected_token_entropy < 0.05` triggering `HALT_GOODHART` alarm in `cispo_objective.py`.
9. `R5_09_NONFINITE_LOGP`: Reject `NaN`/`Inf` in `cispo_surrogate_step` log-probabilities or advantages.
10. `R5_10_BOOL_AS_INT_STEPS`: Reject `bool` (`True`/`False`) passed for integer step/turn parameters (`type(x) is int`).
11. `R5_11_NS_BERNSTEIN_FAKE_BAND`: Reject an invalid narrower target band `[0.99995, 1.00005]` where Bernstein positivity fails (`min(beta) < 0`).
12. `R5_12_NS_STD_MUON_REJECTED`: Reject standard Muon `(3.4445, -4.7750, 2.0315)` against the `[0.9969, 1.0018]` band gate.
13. `R5_13_NS_LO_GE_HI`: Reject inverted interval `lo >= hi` in Bernstein verifier.
14. `R5_14_M192_SIGN_FLIP_PERTURB`: Reject single-entry sign flip in `M_192` (orthogonality error `!= 0`).
15. `R5_15_M192_WRONG_SELF_INVERSE`: Reject using `M_192 @ M_192` instead of `M_192 @ M_192^T` (non-symmetric obstruction).
16. `R5_16_DIM_NOT_MULT_64`: Reject rotary-free dimension `d_N = 190` (`190 % 64 != 0`, fails exact block-64 tiling).
17. `R5_17_DUP_JSON_KEY`: Reject duplicate JSON object key via strict `object_pairs_hook`.
18. `R5_18_PREREG_HASH_MISMATCH`: Reject mismatched `PREREGISTRATION.md` SHA-256 lock.
