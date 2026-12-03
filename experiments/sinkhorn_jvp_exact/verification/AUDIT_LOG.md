# Verification & Audit Log: `EXP-SINKHORN-JVP-EXACT`

- **Study Directory:** `studies/sinkhorn_jvp_exact/`
- **Date (UTC):** `2026-12-03`
- **Plan Commit (Preregistration Lock):** `a019aeb2460ae4f55692754f9acc4ceb075e660f` (`PREREGISTRATION.md` SHA-256: `4ed5b11113057de17d149052838b60fd2fd56dc653fc8d551af18f5113a1c982`)
- **Hardware / Execution Policy:** CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0` local GPU calls, `0` PyTorch/CUDA imports, single-thread BLAS `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`). Zero git write operations in `$HOME/Projects/wc-opti` or `$HOME/Projects/wc-spec`.

---

## 1. Arm A — Pure-`Init` Lean 4.36.0 & `leanchecker --fresh` Audit

- **Toolchain (`lean-toolchain`):** `leanprover/lean4:v4.36.0`
- **Dependencies (`lake-manifest.json`):** `"packages": []` (zero Mathlib, zero external packages)
- **Public Theorem Count (`lean/SinkhornJvpExact.lean`):** `144` public theorems (`>= 75` required; plus `63` private helper lemmas = `207` total theorems, `4,145` lines).
- **Commands & Exit Codes:**
  1. `lake build -R` -> **`RC=0`** (`Build completed successfully (7 jobs)`, `0` errors, `0` warnings).
  2. `lake env lean -DwarningAsError=true lean/SinkhornJvpExact.lean` -> **`RC=0`** (`0` errors, `0` warnings).
  3. `lake env lean -DwarningAsError=true lean/VerifyAxioms.lean` -> **`RC=0`**:
     - Audited `#print axioms` lines: **`144/144`** public theorems.
     - Axiom-free theorems: **`5`** (`qEq_refl`, `qEq_symm`, etc.).
     - Unique axioms across all 144 theorems: **`['Quot.sound', 'propext']`**.
     - Disallowed axioms (`Classical.choice`, `sorryAx`, `Lean.ofReduceBool`, `Lean.trustCompiler`): **`0`**.
  4. `lake env leanchecker --fresh VerifyAxioms` -> **`RC=0`**.
  5. `aletheia audit-check . --lean-audit --allow-project-import SinkhornJvpExact --json` -> **`PASS`** (`lean_files_checked: 2`, `lean_findings_count: 0`, `lean_notices_count: 0`, `clean: true`).

---

## 2. Arm B & C — `3x -I` Bit-Identical Parity & Zero-Float Oracle Audit

All three Python scripts executed under strict isolated-mode triad (`-I -B`, `-I -O -B`, `-I -B -W error`) with `CUDA_VISIBLE_DEVICES=""` and verified bit-identical via `cmp` and `sha256sum`:

| Script | `-I -B` / `-I -O -B` / `-I -B -W error` Output SHA-256 | Parity | Bare `assert` |
|---|---|---|---|
| `src/exact_q_sinkhorn_jvp.py` | `7a8c5258abacb1818047eace5e6f7275fa9fb8fba988333426355aa437c077fa` | **BIT-IDENTICAL** | `0` |
| `src/sinkhorn_jvp_scale.py` | `d695f253bd87b6bf6f1b7201cecfc728d95a3cb4bbdb0352f9cb911fa62e0477` | **BIT-IDENTICAL** | `0` |
| `tests/test_sinkhorn_jvp_exact.py` | `828ccf6212dc9124eef3aba5513701547ecc71c43aee315a78c8e8aa28c0dd22` | **BIT-IDENTICAL** | `0` |

- **Exact-`Q` AST Self-Audit (`src/exact_q_sinkhorn_jvp.py`):** `float_literals = 0`, `assert_nodes = 0`, `forbidden_import_hits = 0`, `forbidden_call_hits = 0`.
- **Exact `U_64` Orthogonality (`build_u64_block_rotation(128)`):** `max |U_64 U_64^T - I| = 0.0` (matches Lean `U64_8_orthog` & `wc-opti` Sloane Class-III `Had.16.3`).

---

## 3. Mutation Testing (`aletheia mutate`, `--max-mutants 0`)

Test command: `$HOME/.venvs/aletheia-gpu/bin/python3 -I -B tests/test_sinkhorn_jvp_exact.py` (`--workers 6`, `--timeout 30`, `--max-mutants 0`).

| Target Module | Null Mutant | Truncated | Total Mutants | Killed | Survived | Kill Rate |
|---|---|---|---:|---:|---:|---:|
| `src/exact_q_sinkhorn_jvp.py` | `passed` | `False` | `58` | `58` | `0` | **`100.0%`** |
| `src/sinkhorn_jvp_scale.py` | `passed` | `False` | `29` | `29` | `0` | **`100.0%`** |
| **Combined Total** | **`passed`** | **`False`** | **`87`** | **`87`** | **`0`** | **`100.0%`** |

---

## 4. R5 Adversarial Negative Controls (`18/18` Verified)

| ID | Trigger / Adversarial Perturbation | Observed Refusal Code / Signal | Status |
|---|---|---|---|
| `R5-01` | Permuted `h_out` (`np.roll(h_gate, 64)`) on `INT4_g64` | `PERMUTED_H_OUT_DEGRADATION` (`rel_mse`: `0.006517 -> 0.010856`, `+66.6%`) | PASS |
| `R5-02` | Inverted pre-SiLU epilogue (`L` instead of `L^{-1}`) | `INVERTED_L_EPILOGUE` (`rel_mse`: `0.006517 -> 613.46`, `94,132x`) | PASS |
| `R5-03` | Wrong-side scaling (`R` on left, `L` on right) | `WRONG_SIDE_SCALING` (`rel_mse`: `0.006517 -> 0.034063`, `5.23x`) | PASS |
| `R5-04` | Folding `gate_proj` `L^{-1}` across SiLU into `W_down` | `SILU_GAUGE_FOLD_OBSTRUCTION` (`rel_mse = 0.032485` pre-quant!) | PASS |
| `R5-05` | Sign-flipped gauge (`-L` on `W_up`, `+L^{-1}` on `W_down`) | `SILU_SIGN_FLIP_BUG` (`rel_mse = 4.000000`) | PASS |
| `R5-06` | Non-positive `h_out` (`[0.0, 1.0]`) | `NONPOSITIVE_H_OUT` | PASS |
| `R5-07` | Non-positive `sigma_in` (`[0.0, 1.0]`) | `NONPOSITIVE_SIGMA_IN` | PASS |
| `R5-08` | Non-finite (`NaN`/`Inf`) input in `W`, `sigma_in`, `probes` | `NONFINITE_INPUT` | PASS |
| `R5-09` | Shape mismatch (`W` 1D, `len(sigma_in) != n`, `n % g != 0`) | `SHAPE_MISMATCH` | PASS |
| `R5-10` | Invalid `mode="bad_mode"` | `INVALID_SCALING_MODE` | PASS |
| `R5-11` | `iters=0` and `iters=True` (`bool` as `int`) | `INVALID_ITERS` / `STRICT_INT_BOOL_REJECTED` | PASS |
| `R5-12` | Zero-energy row or column in `W` | `ZERO_ENERGY_SLICE` | PASS |
| `R5-13` | Non-Rademacher probe entry (`0.5` not in `{-1, +1}`) | `INVALID_RADEMACHER_PROBE` | PASS |
| `R5-14` | Empty / 1D / mismatched-token / `K=1` probes | `INVALID_PROBE_SHAPE` | PASS |
| `R5-15` | `float` (`1.5`) passed to exact-`Q` oracle | `EXACT_Q_FLOAT_REJECTED` | PASS |
| `R5-16` | Non-stationary `(u, v)` passed to exact-`Q` certifier (row-only & col-only) | `SINKHORN_STATIONARITY_MISMATCH` | PASS |
| `R5-17` | Corrupted `2x2` cross-ratio (`[[4,1],[1,1]]` vs `[[3,1],[1,1]]`) | `SINKHORN_CROSS_RATIO_MISMATCH` | PASS |
| `R5-18` | Duplicate JSON keys (`{"a":1,"a":2}`) & non-finite JSON (`NaN`/`Infinity`) | `JSON_DUPLICATE_KEY` / `JSON_NONFINITE` | PASS |

---

## 5. Artifact SHA-256 Manifest

| File | SHA-256 |
|---|---|
| `PREREGISTRATION.md` | `4ed5b11113057de17d149052838b60fd2fd56dc653fc8d551af18f5113a1c982` |
| `lean-toolchain` | `582a63f8f9c5128067b688778c1051cf1464c3ca9d57b9325025c051c29b774a` |
| `lakefile.toml` | `3fb7ea616c71846cab72ae15da677b43dc8b26618e46344a0cc6c9855141bc62` |
| `lake-manifest.json` | `bba5bf67ce7cd51f8bf4450509066fff4c8f9815518eaf96e2ba2b0956e252d2` |
| `lean/SinkhornJvpExact.lean` | `9074a36b390a4da7d8e4040dce09a48972356ffa6c2fe83590c733b0e21b7581` |
| `lean/VerifyAxioms.lean` | `5c52b6d9314a7a196e120d63616982c35583bec76c4c92bd7a7cb71b55b328ce` |
| `src/exact_q_sinkhorn_jvp.py` | `ae6c7a47e8091be7242e6d464507f4d58e4ac5b8ece453da03b35e0387c27252` |
| `src/sinkhorn_jvp_scale.py` | `f23ceb73fa6d934814933e32bb557f1361ade165faa69bb0f9143ea067f44615` |
| `tests/test_sinkhorn_jvp_exact.py` | `ddedf12593b60120b01e8bd47e037cd601999373c399e77869fff45f55cbcb88` |
