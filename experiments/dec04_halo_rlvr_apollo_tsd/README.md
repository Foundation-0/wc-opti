# Dec-04 HALO Dec-13 RLVR Stability Cure & Apollo `DetReduce-TSD` Zero-Drift Bridge

> **Status:** `[PRE-AUDIT / TEAM-OPEN]` — Independent CPU & exact-`Fraction` (`0`-float) verification of `arXiv:2612.04323v1` + `ApolloResearch/rl-dynamics` (`MIT` license verified; `8/14` non-licensed sibling repos strictly zero-copy quarantined) bridged into the HALO Dec-13 RLVR stack (`J_q-CISPO` + `AdamW-JerkBrake` + `Plant 2-Count+Ca2+` + `gVisor Oracle-Lock` + `DetReduce-Core` Fix A).

## Key Verified Findings (`verify_apollo_rl_dynamics.py`, `3x -I` bit-exact `a3bcd24dcee42ac6`)
- **Apollo `DetReduce-TSD` Zero-Drift Bridge:**
  - Exact-`Fraction` verification (`diff=0`) of sampled sum rule, exhaustive `3^G` `1/(G-1)` unbiasedness (`G=2,3,4`), legacy `-3.125%` `1/G` training attenuation, `+6.7%..+13.85%` shared-rollout bias, token-1 `(L-1)/L` KL leak (`99.9%` at `L=1000`), and `101x` fixed-preconditioner counterfactual error.
  - Replacing mismatched `vLLM`/trainer dynamic quantization (`cap=10` IS: `-56.5%` bias, `8.47%` ESS at `L=2048`; `No-IS` `-75.7%`) with **`DetReduce-Core` Fix A `0`-ULP parity** cuts TSD bias **`117x–157x`**, cuts RMSE **`6.83x–8.47x`**, and restores **`100%` ESS**.
- **HALO Dec-13 RLVR Stability Cure:**
  - **`Plant 2-Count+Ca2+` + `AdamW-JerkBrake`** eliminates **`100%`** of Tsallis `J_q`-GARL spike bursts (`0.01536 -> 0.00000`, cures **`10/10 -> 0/10`** collapses).
  - **`gVisor Oracle-Lock`** suppresses steady direct-selection reward hacking (**`A3 -> A4`: `0.1651 -> 0.0032`, `-98.06%`**; **`A1 -> A4` steady hack vs Raw GARL: `0.7396 -> 0.0032`, `-99.57%`**; **`A1 -> A4` hack+bloat vs Raw GARL: `0.7786 -> 0.0052`, `-99.33%`**).
  - Multi-trait Hodge curl detects **`91.20%` conformal curl (`z=+2,952 sigma`)** and **`67.46%` OOD symplectic curl (`z=+2,230 sigma`)**, with exact Fisher gauge invariance (`<3e-16`).

## Local CPU Verification (`3x -I`)
```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B experiments/dec04_halo_rlvr_apollo_tsd/verify_apollo_rl_dynamics.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B experiments/dec04_halo_rlvr_apollo_tsd/verify_apollo_rl_dynamics.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error experiments/dec04_halo_rlvr_apollo_tsd/verify_apollo_rl_dynamics.py
```

*(Repo-hygiene provenance: `verify_apollo_rl_dynamics.py` (`cc7f73157ddf59ab3f50d071f7a2b516df89710b04ee62a12054e158f2b96569`) gates optional `"env"` runtime metadata behind `--include-env` so default `3x -I` runs produce bit-identical raw stdout (`e403963046d278ac...`) while preserving identical `canonical_payload_sha256` (`a3bcd24dcee42ac6eb1fb9e7cbc8ac4bc5e1b2abc9fcd2cbe4e19c4680f4c450`), and syncs the `part2b` docstring to `sigma_tok=0.015/0.045, L=2048`. Exact digests are pinned in `SHA256SUMS`.)*
