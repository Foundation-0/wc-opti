# Convergence Wave (`P393–P400`): Polar-Express Bernstein Proof, `192D`, `CGLS`/`ABBA`/`Thue-Morse`, & Beckmann–Hodge–BBP

> **Status:** **`[PUSH-FIRST TEAM COLLAB | BLINDED R2 AUDITS CONCURRENT]`** — CPU-only / exact-$\mathbb{Q}$ / Pure-`Init` Lean `4.36.0` formalization (`253` theorems across 3 studies: `84 + 87 + 82`, `0` `Classical.choice`, `0` `sorryAx`, `0` external Lake packages). `p400` already passed Blinded R2 (`0 P0 | 0 P1 | 4 P2`); `p393_p395` (`432637d`) and `p396` (`ef16aab`) have all R1 findings closed and are queued for blinded R2 co-audit.
> **Round 04 & Live Lean Link:** Builds directly on verified Round 04 (`ec0ba764`: `BW_16^int` `10.1–14.2σ`, exact `Q_16` `0.000 dB`, `U_64` `3/3 g64`, `Σ^{1/4} ⊗ U_64` `-36.2%` `31B` MSE, `mxfp8` `8/8` row-0 & `2.280x` `K=1152`). Note that `EXP-SIGMA-QUARTER` Lean formalization is running live concurrently right now.

---

## Studies Included

| Subdirectory | Upstream Source (`HEAD`) | Pure-`Init` Lean `4.36.0` | Key Result for `wc-opti` | Audit Status |
|---|---|---|---|---|
| [`p396_polar_express_192d/`](p396_polar_express_192d/) | `p396_cispo_muon_exact` (`ef16aab`) | **`87/87`** (`4 []`, `14 [propext]`, `69 [propext, Quot.sound]`) | **49-piece universal homogeneous degree-5 Bernstein Lean proof** certifying clean-room 10-step Polar-Express `[0.9969, 1.0018]` over ALL `x in Q ∩ [10^-5, 1]` (`64×64` diag `FP64/FP32` `[0.999900, 0.999905]`, `BF16` `[0.992188, 1.000000]` vs std Muon overshoot `1.1889` / `< 0.72` expulsion) + **`192D = 3 × 64` `I_3 ⊗ (H_4 ⊗ Had.16.3)`** (`0` padding vs `H_256` `64` dead / `H_128` `64D` rem, **`0.0` bit-exact BF16 orthogonality err**, `U^T` inverse, sharp `9 <= c % 16` `2×` Walsh coherence `8/32` vs `16/64`); `20/20` R5, `49/49` + `37/37` (`100%`) mutate | R1 remediated (`ef16aab`), R2 concurrent |
| [`p393_p398_cgls_abba_thermal/`](p393_p398_cgls_abba_thermal/) | `p393_p395_cgls_grind` (`432637d`) | **`84/84`** (`9 []`, `75 [propext]`) | Arbitrary-dimension Pure-`Init` CGLS orthogonality, Cauchy-Schwarz, strict energy descent, unique global min, and $k$-step monotonicity (`5×3` exact-$\mathbb{Q}$ Vandermonde converges in `3` iters `3482/1 -> 32/35`, `orth=0/1`, `normal_eq=0/1`) + **`1.6x` GPU thermal-drift cancellation**: sequential drifts (`57/73` on `1x` null, inverts `1.25x` to `285/292`), co-timed `err=0/1`, `ABAB` linear `-3/2`, **`ABBA` linear `0/1`** (quadratic `+1/2`), **Thue-Morse `ABBABAAB` quadratic `0/1`**; `20/20` R5, `189/189` (`100%`) mutate | R1 remediated (`432637d`), R2 concurrent |
| [`p400_beckmann_hodge_bbp/`](p400_beckmann_hodge_bbp/) | `p400_beckmann_bbp_exact` (`9e961d4`) | **`82/82`** (`11 []`, `5 [propext]`, `66 [propext, Quot.sound]`) | Universal discrete **Beckmann–Hodge–Farkas duality** over arbitrary `Nodup` graphs & directed flows: exact incidence adjoint, conservation impossibility, Hodge `<grad phi, C> = 0` & weighted Dirichlet Pythagoras, complementary slackness (`b · grad tau = -1`), global graph optimality, bounded sign-aligned cycle subtraction (`5/5` exact-$\mathbb{Q}$ graphs, `gap=0`, `4/4` curl drops) + **[`bbp_early_stop.py`](p400_beckmann_hodge_bbp/bbp_early_stop.py)** (`45.6x/46.4x` val MSE cut vs step `149`); `24/24` R5, `90/90` + `59/59` (`100%`) mutate | **Blinded R2 PASS** (`0 P0 \| 0 P1 \| 4 P2`) |

*(Repo-hygiene note: `p396` and `p400` `PREREGISTRATION.md` had their single internal policy tag scrubbed for `scripts/check_submission_readiness.py` compliance, with both the sanitized SHA-256 and canonical upstream pre-sanitization SHA-256 documented in each study's `REPORT.md`.)*

---

## Local CPU Verification Commands

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/convergence_wave_p393_p400/p396_polar_express_192d/verify_p396.py --check-results
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/convergence_wave_p393_p400/p396_polar_express_192d/test_p396.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/convergence_wave_p393_p400/p393_p398_cgls_abba_thermal/verify_p393_p395.py --check
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/convergence_wave_p393_p400/p393_p398_cgls_abba_thermal/test_p393_p395.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/convergence_wave_p393_p400/p400_beckmann_hodge_bbp/verify_p400.py --check-report experiments/convergence_wave_p393_p400/p400_beckmann_hodge_bbp/REPORT.md
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/convergence_wave_p393_p400/p400_beckmann_hodge_bbp/test_p400.py
```
